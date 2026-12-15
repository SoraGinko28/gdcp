"""File IO backends for the safetensors / distcp sessions.

The sessions own format and offset logic. Backends own exact byte IO, file
identity, staging, publication, and handle cleanup. This module is not public
core API.
"""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from itertools import repeat
from math import prod
from pathlib import Path
from typing import Callable, Dict, List, Optional, Protocol, Tuple, TypeVar

import numpy as np

from .file_cache import pwrite_all

MiB = 1 << 20
T = TypeVar("T")


@dataclass(frozen=True)
class IoRecord:
    rank: int
    op: str  # "pwrite" | "pread"
    path: str
    offset: int
    size: int
    t: float


class IoTracer:
    """Count bytes and operations, with optional per-operation records."""

    def __init__(self, record_events: bool = False) -> None:
        self.record_events = record_events
        self._lock = threading.Lock()
        self.records: List[IoRecord] = []
        self.counters: Dict[str, int] = defaultdict(int)
        self.op_counts: Dict[str, int] = defaultdict(int)

    def add(self, rec: IoRecord) -> None:
        if not self.record_events:
            self._count(rec.op, rec.size)
            return
        with self._lock:
            self.records.append(rec)
            self.counters[f"{rec.op}_bytes"] += rec.size
            self.op_counts[rec.op] += 1

    def _count(self, op: str, size: int, operations: int = 1) -> None:
        with self._lock:
            self.counters[f"{op}_bytes"] += size
            self.op_counts[op] += operations

    def _track(self, rank, op, path, offset, size) -> None:
        if self.record_events:
            self.add(IoRecord(rank, op, path, offset, size, time.perf_counter()))
        else:
            self._count(op, size)


@dataclass
class _FdEntry:
    fd: int
    leases: int = 0
    pending_close: bool = False
    end: int | None = None
    sequential: bool = False

    def observe(self, mode, span):
        if mode != "r":
            return
        if self.leases:
            span = None
        # Advice affects the entire open file description. Require consecutive
        # forward payload reads and withdraw the hint on random/shared access.
        forward = span is not None and self.end is not None and span[0] >= self.end
        self.end = None if span is None else span[1]
        if forward == self.sequential:
            return
        with suppress(OSError, AttributeError):
            name = "POSIX_FADV_SEQUENTIAL" if forward else "POSIX_FADV_NORMAL"
            getattr(os, "posix_fadvise")(self.fd, 0, 0, getattr(os, name))
            self.sequential = forward


class FdPool:
    """Per-rank file descriptors, kept alive by leases for in-flight IO."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._fds: Dict[Tuple[int, str, str], _FdEntry] = {}

    @contextmanager
    def lease(self, rank: int, path: str, mode: str, *, span=None):
        key = (rank, path, mode)
        with self._lock:
            entry = self._get_unlocked(key)
            entry.observe(mode, span)
            entry.leases += 1
        try:
            yield entry.fd
        finally:
            self._release(entry, mode)

    def _get_unlocked(self, key):
        entry = self._fds.get(key)
        if entry is None:
            _, path, mode = key
            entry = self._fds[key] = _FdEntry(_open_fd(path, mode))
        return entry

    def _release(self, entry, mode):
        with self._lock:
            entry.leases -= 1
            close = entry.pending_close and entry.leases == 0
        if not close:
            return
        err = _close_fd(entry.fd, mode)
        if err is not None:
            raise err

    def _close(self, keys):
        err: Optional[BaseException] = None
        for key in keys:
            entry = self._fds.pop(key)
            entry.pending_close = True
            exc = None if entry.leases else _close_fd(entry.fd, key[2])
            err = exc if err is None else err
        if err is not None:
            raise err

    def close_rank(self, rank: int, prefix: Optional[str] = None) -> None:
        with self._lock:
            keys = [
                k
                for k in self._fds
                if k[0] == rank and (prefix is None or k[1].startswith(prefix))
            ]
            self._close(keys)

    def close_path(self, path: str) -> None:
        with self._lock:
            self._close([k for k in self._fds if k[1] == path])


def _close_fd(fd: int, mode: str) -> Optional[BaseException]:
    err: Optional[BaseException] = None
    try:
        if mode == "w":
            os.fsync(fd)
    except BaseException as exc:
        err = exc
    try:
        os.close(fd)
    except BaseException as exc:
        if err is None:
            err = exc
    return err


def _ensure_staging_size(fd: int, size: int) -> None:
    if os.fstat(fd).st_size != size:
        os.ftruncate(fd, size)
        os.fsync(fd)


def _open_fd(path, mode):
    if mode == "w":
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        # Use O_WRONLY (not O_RDWR) so Linux NFSv4.1 clients never perform
        # 4 KiB read-modify-write page flushes that clobber sibling hosts.
        return os.open(path, os.O_WRONLY | os.O_CREAT, 0o644)
    return os.open(path, os.O_RDONLY)


def _pread_all(fd, offset, size):
    first = os.pread(fd, size, offset)
    if not first or len(first) == size:
        return first
    out = bytearray(first)
    while len(out) < size:
        chunk = os.pread(fd, size - len(out), offset + len(out))
        if not chunk:
            break
        out += chunk
    return bytes(out)


_POSIX_PREAD_ALL = _pread_all
_SPLIT_READ_BYTES = 2 * MiB
_MAX_COALESCED_READ_SPAN = 32 << 20
_MAX_COALESCED_READ_RATIO = 8


def _preadv_into(preadv, fd, offset, buffer):
    mv = memoryview(buffer).cast("B")
    got = 0
    while got < len(mv):
        try:
            n = preadv(fd, [mv[got:]], offset + got)
        except InterruptedError:
            continue
        if n <= 0:
            break
        got += n
    return got


def _can_coalesce_read(width, counts, strides):
    if (
        not counts
        or width <= 0
        or any(c <= 0 for c in counts)
        or any(s < 0 for s in strides)
    ):
        return None
    total = width * prod(counts)
    span = width + sum((c - 1) * s for c, s in zip(counts, strides))
    if span <= _MAX_COALESCED_READ_SPAN and span <= total * _MAX_COALESCED_READ_RATIO:
        return span
    return None


def _try_coalesced_read(tracer, fd, path, base, width, counts, strides, buffer):
    span = _can_coalesce_read(width, counts, strides)
    if span is None:
        return False
    raw = _POSIX_PREAD_ALL(fd, base, span)
    if len(raw) != span:
        return False
    src = np.ndarray(
        (*counts, width),
        dtype=np.uint8,
        buffer=memoryview(raw),
        strides=(*strides, 1),
    )
    dst = np.frombuffer(buffer, dtype=np.uint8).reshape(*counts, width)
    np.copyto(dst, src)
    tracer._count("pread", width * prod(counts), prod(counts))
    return True


def _strided_offsets(base, counts, strides):
    if not counts:
        yield base
        return
    step = strides[0]
    offsets = (
        range(base, base + counts[0] * step, step) if step else repeat(base, counts[0])
    )
    if len(counts) == 1:
        yield from offsets
        return
    for offset in offsets:
        yield from _strided_offsets(offset, counts[1:], strides[1:])


def _coalesced(width, counts, strides):
    remaining = len(counts)
    while remaining:
        count, stride = counts[remaining - 1], strides[remaining - 1]
        if count > 1 and stride != width:
            break
        width *= count
        remaining -= 1
    return width, counts[:remaining], strides[:remaining]


def _check_read_size(path, offset, size, actual):
    if actual != size:
        raise IOError(f"short read {path}@{offset}: {actual} of {size} bytes")


def _file_identity(path, fd=None):
    path = os.path.realpath(path)
    stat = os.stat(path)
    identity = (
        path,
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )
    if fd is not None:
        opened = os.fstat(fd)
        actual = (
            opened.st_dev,
            opened.st_ino,
            opened.st_size,
            opened.st_mtime_ns,
            opened.st_ctime_ns,
        )
        if identity[1:] != actual:
            raise OSError("source path was replaced; open a new load session")
    return identity


class FileSystemClient(Protocol):
    """Synchronous range-IO client used by SdkFileIO."""

    def metadata(self, key: str) -> Tuple[int, str]: ...

    def read_range(self, key: str, offset: int, size: int, version: str) -> bytes: ...

    def create_staging(self, key: str, size: int) -> None: ...

    def write_range(self, key: str, offset: int, data: memoryview) -> Optional[int]: ...

    def sync(self, key: str) -> None: ...

    def publish(self, temporary_key: str, final_key: str) -> None: ...

    def discard(self, key: str) -> None: ...

    def close_rank(self, rank: int, prefix: Optional[str] = None) -> None: ...


class FileIO:
    """Traced pwrite / pread against a local directory acting as the store."""

    def __init__(self, tracer: Optional[IoTracer] = None) -> None:
        self.tracer = tracer or IoTracer()
        self.fds = FdPool()
        self._reader = ThreadPoolExecutor(max_workers=1)
        self._available = threading.Lock()

    def close_rank(self, rank: int, prefix: Optional[str] = None) -> None:
        self.fds.close_rank(rank, prefix)

    def create_staging(self, path: str, size: int) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o644)
        try:
            _ensure_staging_size(fd, size)
        finally:
            os.close(fd)

    def sync(self, path: str) -> None:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def publish(self, temporary_path: str, final_path: str) -> None:
        os.replace(temporary_path, final_path)

    def discard(self, path: str) -> None:
        Path(path).unlink(missing_ok=True)

    def read_all(self, rank: int, path: str) -> bytes:
        return Path(path).read_bytes()

    def write_all(self, rank: int, path: str, data: bytes) -> None:
        with open(path, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())

    def identity(self, rank: int, path: str, check_open: bool) -> tuple:
        if not check_open:
            return _file_identity(path)
        with self.fds.lease(rank, path, "r") as fd:
            return _file_identity(path, fd)

    def pwrite(self, rank: int, path: str, offset: int, data) -> None:
        view = memoryview(data)
        with self.fds.lease(rank, path, "w") as fd:
            pwrite_all(fd, view, offset)
            self.tracer._track(rank, "pwrite", path, offset, len(view))

    def pread(self, rank: int, path: str, offset: int, size: int) -> bytes:
        if size == 0:
            return b""
        with self.fds.lease(rank, path, "r") as fd:
            out = _pread_all(fd, offset, size)
            self.tracer._track(rank, "pread", path, offset, len(out))
            _check_read_size(path, offset, size, len(out))
        return out

    def _pwrite_strided(self, rank, path, base, width, counts, strides, data):
        if width == 0 or not all(counts):
            return
        if getattr(self.pwrite, "__func__", None) is not _POSIX_PWRITE:
            _external_write(self, rank, path, base, width, counts, strides, data)
            return
        assert len(data) == width * prod(counts)
        width, counts, strides = _coalesced(width, counts, strides)
        with self.fds.lease(rank, path, "w") as fd:
            _write_fd_tile(
                self.tracer, fd, rank, path, base, width, counts, strides, data
            )

    def _pread_strided(self, rank, path, base, width, counts, strides, buffer):
        if width == 0 or not all(counts):
            return
        if getattr(self.pread, "__func__", None) is not _POSIX_PREAD:
            _external_read(self, rank, path, base, width, counts, strides, buffer)
            return
        assert len(buffer) == width * prod(counts)
        width, counts, strides = _coalesced(width, counts, strides)
        preadv = getattr(os, "preadv", None)
        if (
            not counts
            and width >= _SPLIT_READ_BYTES
            and preadv is not None
            and _pread_all is _POSIX_PREAD_ALL
            and self._available.acquire(False)
        ):
            self._split_read(preadv, rank, path, base, width, buffer)
            return
        with self.fds.lease(rank, path, "r") as fd:
            _read_fd_tile(
                self.tracer, fd, rank, path, base, width, counts, strides, buffer
            )

    def _split_read(self, preadv, rank, path, base, width, buffer):
        try:
            _read_halves(self, preadv, rank, path, base, width, buffer)
        finally:
            self._available.release()


def _read_halves(io, preadv, rank, path, base, width, buffer):
    view = memoryview(buffer).cast("B")
    mid = width // 2
    with io.fds.lease(rank, path, "r", span=(base, base + width)) as fd:
        tail = io._reader.submit(_preadv_into, preadv, fd, base + mid, view[mid:])
        try:
            head = _preadv_into(preadv, fd, base, view[:mid])
        finally:
            tail.exception()  # Drain without masking a caller-side error.
        got = head + tail.result()
        io.tracer._track(rank, "pread", path, base, got)
        _check_read_size(path, base, width, got)


_POSIX_PWRITE = FileIO.pwrite
_POSIX_PREAD = FileIO.pread


def _write_fd_tile(tracer, fd, rank, path, base, width, counts, strides, data):
    event = tracer._track if tracer.record_events else None
    packed = 0
    try:
        for offset in _strided_offsets(base, counts, strides):
            pwrite_all(fd, data[packed : packed + width], offset)
            packed += width
            event and event(rank, "pwrite", path, offset, width)
    finally:
        if event is None and packed:
            tracer._count("pwrite", packed, packed // width)


def _read_fd_tile(tracer, fd, rank, path, base, width, counts, strides, buffer):
    preadv = getattr(os, "preadv", None)
    if not counts and _pread_all is _POSIX_PREAD_ALL and preadv is not None:
        got = _preadv_into(preadv, fd, base, buffer)
        if tracer.record_events:
            tracer._track(rank, "pread", path, base, got)
        else:
            tracer._count("pread", got, 1)
        _check_read_size(path, base, width, got)
        return
    if counts and not tracer.record_events and _pread_all is _POSIX_PREAD_ALL:
        if _try_coalesced_read(tracer, fd, path, base, width, counts, strides, buffer):
            return
    event = tracer._track if tracer.record_events else None
    packed, operations = 0, 0
    try:
        for offset in _strided_offsets(base, counts, strides):
            chunk = _pread_all(fd, offset, width)
            size = len(chunk)
            buffer[packed : packed + size] = chunk
            packed += size
            operations += 1
            event and event(rank, "pread", path, offset, size)
            _check_read_size(path, offset, width, size)
    finally:
        if event is None and operations:
            tracer._count("pread", packed, operations)


def _external_write(io, rank, path, base, width, counts, strides, data):
    for index, offset in enumerate(_strided_offsets(base, counts, strides)):
        start = index * width
        io.pwrite(rank, path, offset, bytearray(data[start : start + width]))


def _external_read(io, rank, path, base, width, counts, strides, buffer):
    for index, offset in enumerate(_strided_offsets(base, counts, strides)):
        start = index * width
        chunk = io.pread(rank, path, offset, width)
        _check_read_size(path, offset, width, len(chunk))
        buffer[start : start + width] = chunk


class SdkFileIO(FileIO):
    """FileIO backend for a synchronous, versioned range-IO SDK client."""

    def __init__(self, client: FileSystemClient, tracer: Optional[IoTracer] = None):
        super().__init__(tracer)
        self.client = client
        self._versions: Dict[Tuple[int, str], Tuple[int, str]] = {}
        self._version_lock = threading.Lock()

    def _call(self, call: Callable[[], T]) -> T:
        try:
            return call()
        except OSError:
            raise
        except Exception as exc:
            raise OSError(str(exc)) from exc

    def _metadata(self, path: str) -> Tuple[int, str]:
        size, version = self._call(lambda: self.client.metadata(path))
        if (
            type(size) is not int
            or size < 0
            or not isinstance(version, str)
            or not version
        ):
            raise OSError(f"invalid SDK metadata for {path}: {(size, version)!r}")
        return size, version

    def _check_current(self, rank: int, path: str, current: Tuple[int, str]) -> None:
        key = (rank, path)
        with self._version_lock:
            pinned = self._versions.setdefault(key, current)
        if pinned != current:
            raise OSError("source path was replaced; open a new load session")

    def _pinned(self, rank: int, path: str) -> Tuple[int, str]:
        key = (rank, path)
        with self._version_lock:
            current = self._versions.get(key)
        if current is not None:
            return current
        current = self._metadata(path)
        self._check_current(rank, path, current)
        return current

    def close_rank(self, rank: int, prefix: Optional[str] = None) -> None:
        with self._version_lock:
            self._versions = {
                key: value
                for key, value in self._versions.items()
                if key[0] != rank
                or (prefix is not None and not key[1].startswith(prefix))
            }
        self._call(lambda: self.client.close_rank(rank, prefix))

    def create_staging(self, path: str, size: int) -> None:
        self._call(lambda: self.client.create_staging(path, size))

    def sync(self, path: str) -> None:
        self._call(lambda: self.client.sync(path))

    def publish(self, temporary_path: str, final_path: str) -> None:
        self._call(lambda: self.client.publish(temporary_path, final_path))

    def discard(self, path: str) -> None:
        self._call(lambda: self.client.discard(path))

    def _read(self, rank: int, path: str, offset: int, size: int, version: str):
        out = self._call(lambda: self.client.read_range(path, offset, size, version))
        self.tracer._track(rank, "pread", path, offset, len(out))
        _check_read_size(path, offset, size, len(out))
        return out

    def read_all(self, rank: int, path: str) -> bytes:
        size, version = self._metadata(path)
        return self._read(rank, path, 0, size, version) if size else b""

    def _write_count(self, path: str, written, size: int) -> int:
        if written is None:
            return size
        if type(written) is not int or not 0 < written <= size:
            raise IOError(f"invalid SDK write count for {path}: {written!r}")
        return written

    def _write(self, path: str, offset: int, data) -> None:
        view = memoryview(data)
        while view:
            written = self._call(lambda: self.client.write_range(path, offset, view))
            written = self._write_count(path, written, len(view))
            offset += written
            view = view[written:]

    def write_all(self, rank: int, path: str, data: bytes) -> None:
        self.create_staging(path, len(data))
        self._write(path, 0, data)
        self.sync(path)

    def identity(self, rank: int, path: str, check_open: bool) -> tuple:
        current = self._metadata(path)
        if check_open:
            self._check_current(rank, path, current)
        return (path, *current)

    def pwrite(self, rank: int, path: str, offset: int, data) -> None:
        size = len(memoryview(data))
        self._write(path, offset, data)
        self.tracer._track(rank, "pwrite", path, offset, size)

    def pread(self, rank: int, path: str, offset: int, size: int) -> bytes:
        if size == 0:
            return b""
        _, version = self._pinned(rank, path)
        return self._read(rank, path, offset, size, version)
