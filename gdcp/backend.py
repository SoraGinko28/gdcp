"""Connector-backed storage views; file formats remain in gdtensor_conn."""

import json
import struct
from bisect import bisect_left
from dataclasses import dataclass, replace
from functools import partial
from operator import attrgetter

from gdtensor import Result
from gdtensor.builder import Err, GDTensorIOError, Ok, StorageDTensorsView
from gdtensor.session import StorageSaveSession
from gdtensor_conn._layout import build_payload_index
from gdtensor_conn._result import catch, invalid, io_error
from gdtensor_conn.access import StorageDataAccessor
from gdtensor_conn.formats import (
    SafeTensorsLoadSession,
    SafeTensorsSaveSession,
    _safetensors_slot_offset,
    safetensors_header,
)
from gdtensor_conn.iobackend import FileIO

from .desc import _unique_mapping


class _InterruptIO(FileIO):
    """Remember interrupts that connector commit converts to an error Result."""

    def __init__(self, delegate):
        self.interrupt: BaseException | None = None
        self.tracer = delegate.tracer
        self.fds = delegate.fds
        # Payload access stays bound directly to the original/custom backend.
        self.pwrite = delegate.pwrite
        self.pread = delegate.pread
        self.identity = delegate.identity
        self.read_all = delegate.read_all
        self.create_staging = delegate.create_staging
        self.close_rank = delegate.close_rank
        self.discard = delegate.discard
        self.sync = delegate.sync
        self.publish = delegate.publish
        self.write_all = delegate.write_all


def _remember_io_interrupt(io: FileIO, exc: BaseException) -> None:
    if isinstance(exc, Exception):
        return
    assert isinstance(io, _InterruptIO)
    if io.interrupt is None:
        io.interrupt = exc


def _raise_io_interrupt(storage):
    io = getattr(storage.data_accessor, "io", None)
    if isinstance(io, _InterruptIO) and io.interrupt is not None:
        raise io.interrupt


class _LocalSafeTensorsLoadSession(SafeTensorsLoadSession):
    """Validate selected offsets, then seal the session before payload reads."""

    def __init__(self, *args, packed_sizes=None, **kwargs):
        self.packed_sizes = packed_sizes
        self._preflight_slots = None
        self._sealed = False
        super().__init__(*args, **kwargs)

    def admit_packed(self, assigned, local):
        """Admit v2 offsets under the enclosing all-rank preflight vote.

        Each assigned file is exhaustively checked against its packed column.
        Other ranks can then address that file using the agreed byte inventory,
        including replica reads, without parsing its header again.
        """
        for path in assigned:
            self._read_file_offsets(path)
        self.offsets.clear()
        for pos in local:
            path, slot = self.index.slots[pos]
            start = self.packed_sizes[path] - self.index.files[path].size
            if start < 8:
                raise invalid("file_offset", f"{path}: invalid packed file size")
            self.offsets[pos] = start + slot.contiguous_payload_offset
        self._sealed = True

    def _prepare_offsets(self, positions):
        self._preflight_slots = {}
        for pos in positions:
            path, slot = self.index.slots[pos]
            self._preflight_slots.setdefault(path, []).append(slot)

    def _read_file_offsets(self, path):
        if self._sealed:
            raise invalid(
                "file_offset", f"{path}: offset was not admitted by preflight"
            )
        full = self.abspath(path)
        try:
            length = struct.unpack("<Q", self.io.pread(self.rank, full, 0, 8))[0]
            if self.packed_sizes is not None and (
                8 + length + self.index.files[path].size != self.packed_sizes[path]
            ):
                raise invalid(
                    "file_offset", f"{path}: header length differs from packed size"
                )
            data = self.io.pread(self.rank, full, 8, length)
            # The native v2 writer is deterministic. Exact equality verifies
            # all names, types, shapes and offsets without a parsed JSON tree.
            # Other valid encodings still take the semantic validation path.
            if (
                self.packed_sizes is not None
                and data == safetensors_header(self.table, self.index, path)[8:]
            ):
                return
            header = json.loads(data, object_pairs_hook=_unique_mapping)
        except OSError as exc:
            raise io_error("read", str(exc), full) from None
        file = self.index.files[path]
        slots = (
            file.slots
            if self._preflight_slots is None
            else self._preflight_slots.get(path, ())
        )
        if self.packed_sizes is not None and len(header) - (
            "__metadata__" in header
        ) != len(slots):
            raise invalid("file_offset", f"{path}: header does not match packed slots")
        first = {}
        for slot in slots:
            # Whole-tensor keys address the first slot of a row, even when
            # only a later slot was selected. File slots are in row order.
            order = slot.tensor_order
            if (
                not self.index.per_rank
                and slot.pos.tensor_id in header
                and order not in first
            ):
                start = bisect_left(file.slots, order, key=attrgetter("tensor_order"))
                first[order] = file.slots[start].contiguous_payload_offset
            offset = _safetensors_slot_offset(
                self.table, slot, header, first, path, full
            )
            if self.packed_sizes is not None:
                if slot.pos.tensor_id in header and (
                    header[slot.pos.tensor_id]["data_offsets"][1] - offset
                    != slot.nbytes
                ):
                    raise invalid(
                        "file_offset", f"{path}: whole tensor exceeds packed slot"
                    )
                if offset != slot.contiguous_payload_offset:
                    raise invalid("file_offset", f"{path}: noncanonical packed offset")
                continue
            if offset + slot.nbytes > file.size:
                raise io_error(
                    "read",
                    f"{path}: offset outside payload for {slot.pos.tensor_id}",
                    full,
                )
            self.offsets[slot.pos] = 8 + length + offset

    def _finish_preflight(self, positions):
        self.offsets = {pos: self.offsets[pos] for pos in positions}
        self._preflight_slots = None
        self._sealed = True


class _CoordinatedSaveSession(SafeTensorsSaveSession):
    def _attempt(self, action):
        try:
            action()
        except BaseException as exc:
            _remember_io_interrupt(self.io, exc)
            return exc
        return None

    def _close(self):
        self.io.close_rank(self.rank, self.root)

    @catch
    def commit(self):
        if self.state != "open":
            raise invalid("session", f"commit on {self.state} session")
        error = self._attempt(self._close)
        if not self._vote(error is None):
            self.state = "aborted"
            self._discard()
            raise io_error("commit", str(error or "another rank aborted"))
        self.state = "committing"
        error = self._attempt(self._publish)
        published = self._vote(error is None)
        if published:
            error = self._attempt(self._after_barrier)
        if not self._vote(published and error is None):
            self.state = "unknown"
            raise io_error(
                "commit",
                f"commit outcome unknown: {error or 'another rank failed to publish'}",
            )
        self.state = "committed"

    @catch
    def abort(self):
        if self.state in ("committed", "aborted"):
            raise invalid("session", f"abort on {self.state} session")
        error = self._attempt(self._close)
        if self.state != "unknown":
            self._vote(False)
            self._discard()
        self.state = "aborted"
        if error is not None:
            raise io_error("abort", str(error))


def _open_error(message):
    return Err(GDTensorIOError(operation="begin_save", msg=message))


def _abort_opened(result: Result[StorageSaveSession], coordinator):
    if type(result) is Ok:
        session = result.value
        assert session is not None
        session.abort()
    else:
        coordinator.vote(False)


def _collective_begin(begin, coordinator):
    def wrapped(view, rank):
        interrupt = None
        try:
            result = begin(view, rank)
        except BaseException as exc:
            result = _open_error(str(exc))
            interrupt = exc if not isinstance(exc, Exception) else None
        if coordinator.vote(type(result) is Ok):
            return result
        _abort_opened(result, coordinator)
        if interrupt is not None:
            raise interrupt
        return result if type(result) is Err else _open_error("another rank failed")

    return wrapped


@catch
def _begin_session(session_type, root, index, io, view, rank, **options):
    try:
        return session_type(
            rank, root, view.d_tensor_table, view.physical_layout, index, io, **options
        )
    except BaseException:
        io.close_rank(rank, root)
        raise


@dataclass
class SafeTensorsBackend:
    """Thin POSIX safetensors backend, with an optional connector FileIO."""

    io: FileIO | None = None
    format: str = "safetensors"

    def open(self, root, storage_table, layout, coordinator=None, *, packed_sizes=None):
        if layout.container_format != self.format:
            raise ValueError(f"unsupported format {layout.container_format!r}")
        ids = [named.global_tensor_id for named in storage_table.named_d_tensors]
        io = _InterruptIO(self.io or FileIO())
        index = build_payload_index(storage_table, layout)
        begin_save = partial(
            _begin_session,
            _CoordinatedSaveSession,
            str(root),
            index,
            io,
            coord=coordinator,
        )
        return StorageDTensorsView(
            ids,
            storage_table,
            StorageDataAccessor(index, io),
            layout,
            _collective_begin(begin_save, coordinator) if coordinator else begin_save,
            partial(
                _begin_session,
                _LocalSafeTensorsLoadSession,
                str(root),
                index,
                io,
                eager_headers=False,
                packed_sizes=packed_sizes,
            ),
        )
