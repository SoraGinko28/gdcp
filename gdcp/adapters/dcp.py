"""Native, deterministic per-rank DCP records filled by GDTensor byte I/O.

Each tensor chunk is a standard ``torch.save`` ZIP record. ``skip_data`` creates
only its small envelope; GDTensor writes the payload directly into the reserved
record. Fake tensors avoid allocating either the local or global tensor here.
"""

import io
import mmap
import os
import pickle
import struct
import zipfile
from bisect import bisect_right
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields as dataclass_fields, is_dataclass, replace
from functools import lru_cache, partial
from itertools import accumulate
from math import prod
from contextlib import ExitStack
from pathlib import Path
from typing import TypeVar, IO, Callable, NoReturn, cast

import numpy as np
import torch
from torch.distributed.checkpoint._nested_dict import (
    flatten_state_dict,
    unflatten_state_dict,
)
from torch.distributed.checkpoint.filesystem import _StorageInfo
from torch.distributed.checkpoint.metadata import (
    BytesStorageMetadata,
    ChunkStorageMetadata,
    Metadata,
    MetadataIndex,
    TensorProperties,
    TensorStorageMetadata,
)
from torch._subclasses.fake_tensor import FakeTensorMode

from gdtensor.access import DTensorDataAccessor
from gdtensor.builder import (
    ComputeDTensorsView,
    DTensorTable,
    Err,
    GlobalTensorMeta,
    NaiveDTensor,
    NamedDTensor,
    Replicate,
    Shard,
    Slice,
    SlicedMesh,
    StorageDTensorsView,
    global_tensor_meta_of,
)
from gdtensor.session import StorageLoadSession, StorageSaveSession
from gdtensor_conn._geometry import owned_box
from gdtensor_conn._layout import build_payload_index
from gdtensor_conn._result import catch, invalid, io_error
from gdtensor_conn.access import StorageDataAccessor, call_buffer_callback
from gdtensor_conn.iobackend import FileIO
from gdtensor_conn.models import build_layout

from .. import _dcp_metadata, core, desc
from ..backend import _collective_begin
from ..policy import _storage_table, storage_mesh

_DTYPES = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "U16": torch.uint16,
    "U32": torch.uint32,
    "U64": torch.uint64,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}
_CODES = {value: key for key, value in _DTYPES.items()}


class _Envelope:
    """Sparse seekable stream storing only the torch ZIP envelope in memory."""

    def __init__(self):
        self.position = 0
        self.length = 0
        self.pieces = []

    def write(self, value):
        self.pieces.append((self.position, bytes(value)))
        self.position += len(value)
        self.length = max(self.length, self.position)
        return len(value)

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        origin = (0, self.position, self.length)[whence]
        self.position = origin + offset
        self.length = max(self.length, self.position)
        return self.position

    def flush(self):
        pass

    def read(self, size=-1):
        size = (
            min(size, self.length - self.position)
            if size >= 0
            else self.length - self.position
        )
        data = bytearray(size)
        for start, value in self.pieces:
            _copy_intersection(data, self.position, start, value)
        self.position += size
        return bytes(data)


def _copy_intersection(data, position, start, value):
    lo, hi = max(position, start), min(position + len(data), start + len(value))
    if lo < hi:
        data[lo - position : hi - position] = value[lo - start : hi - start]


def _coalesce_pieces(pieces):
    """Preserve write order, including seeks, overwrites and storage holes."""
    runs = []
    for offset, data in pieces:
        if runs and offset == runs[-1][0] + len(runs[-1][1]):
            runs[-1][1].extend(data)
        else:
            runs.append((offset, bytearray(data)))
    return tuple((offset, bytes(data)) for offset, data in runs)


@lru_cache(maxsize=512)
def _envelope(shape, dtype):
    stream = _Envelope()
    with FakeTensorMode():
        tensor = torch.empty(shape, dtype=dtype)
        with torch.serialization.skip_data(materialize_fake_tensors=True):
            torch.save(tensor, cast(IO[bytes], stream))
    offset, size = _payload_record(stream)
    return stream.length, _coalesce_pieces(stream.pieces), offset, size


def _payload_record(stream):
    with zipfile.ZipFile(cast(IO[bytes], stream)) as archive:
        entries = archive.infolist()
        records = [entry for entry in entries if "/data/" in entry.filename]
        directory = archive.start_dir
    if len(records) != 1 or records[0].compress_type != zipfile.ZIP_STORED:
        raise ValueError("DCP tensor record must have one uncompressed storage")
    entry = records[0]
    limit = min(
        (e.header_offset for e in entries if e.header_offset > entry.header_offset),
        default=directory,
    )
    stream.seek(entry.header_offset)
    header = stream.read(_ZIP_LOCAL.size)
    payload = _local_payload(
        header, entry.header_offset, entry.file_size, min(limit, directory)
    )
    if payload is None or entry.compress_size != entry.file_size:
        raise ValueError("invalid DCP local header or payload bounds")
    name = stream.read(int.from_bytes(header[26:28], "little"))
    if name != entry.orig_filename.encode(
        "utf-8" if entry.flag_bits & 0x800 else "cp437"
    ):
        raise ValueError("DCP local filename differs from directory")
    return payload, entry.file_size


def _local_payload(header, offset, nbytes, limit):
    if offset < 0 or len(header) < _ZIP_LOCAL.size or header[:4] != b"PK\x03\x04":
        return None
    nlen, xlen = struct.unpack_from("<HH", header, 26)
    start = offset + _ZIP_LOCAL.size + nlen + xlen
    return start if start + nbytes <= limit else None


_ZIP_EOCD_TAIL = 4096
_ZIP_EOCD_FMT = struct.Struct("<4s4H2LH")
_ZIP64_END = struct.Struct("<4sQ4x2I4Q")
_ZIP64_LOCATOR = struct.Struct("<4sIQI")
_ZIP_CD_FMT = struct.Struct("<4s4x2H4x3I4H6xI")
_ZIP_LOCAL = struct.Struct("<4s2x2H4x3I2H")
_ZIP_U32_MAX = 0xFFFFFFFF


def _standard_zip64_tail(tail, cd_end, entries, cd_size, cd_offset):
    pos = len(tail) - _ZIP_EOCD_FMT.size - _ZIP64_END.size - _ZIP64_LOCATOR.size
    if pos < 0:
        return False
    record = _ZIP64_END.unpack_from(tail, pos)
    locator = _ZIP64_LOCATOR.unpack_from(tail, pos + _ZIP64_END.size)
    return record == (
        b"PK\x06\x06",
        44,
        0,
        0,
        entries,
        entries,
        cd_size,
        cd_offset,
    ) and locator == (b"PK\x06\x07", 0, cd_end, 1)


def _parse_eocd(tail, length):
    (
        sig,
        disk,
        cd_disk,
        entries_disk,
        entries_total,
        cd_size,
        cd_offset,
        comment_len,
    ) = _ZIP_EOCD_FMT.unpack_from(tail, len(tail) - _ZIP_EOCD_FMT.size)
    if sig != b"PK\x05\x06" or comment_len != 0 or disk != 0 or cd_disk != 0:
        return None
    if entries_disk != entries_total or entries_total == 0 or entries_total == 0xFFFF:
        return None
    if cd_size == _ZIP_U32_MAX or cd_offset == _ZIP_U32_MAX:
        return None
    cd_end = cd_offset + cd_size
    gap = length - _ZIP_EOCD_FMT.size - cd_end
    if gap != 0 and (
        gap != _ZIP64_END.size + _ZIP64_LOCATOR.size
        or not _standard_zip64_tail(tail, cd_end, entries_total, cd_size, cd_offset)
    ):
        return None
    return entries_total, cd_size, cd_offset


def _read_central_dir(fd, start, tail, length, cd_size, cd_offset):
    offset = cd_offset - (length - len(tail))
    if offset >= 0:
        return memoryview(tail)[offset : offset + cd_size]
    if cd_size > 4 << 20:
        return None
    cd = os.pread(fd, cd_size, start + cd_offset)
    return cd if len(cd) == cd_size else None


def _scan_central_dir(cd, entries_total, cd_offset):
    cursor = 0
    total_len = len(cd)
    matched = None
    offsets = []
    for _ in range(entries_total):
        if cursor + _ZIP_CD_FMT.size > total_len:
            return None
        sig, flags, method, crc, csize, fsize, nlen, xlen, klen, disk, lho = (
            _ZIP_CD_FMT.unpack_from(cd, cursor)
        )
        name_start = cursor + _ZIP_CD_FMT.size
        next_cursor = name_start + nlen + xlen + klen
        if (
            sig != b"PK\x01\x02"
            or next_cursor > total_len
            or disk
            or klen
            or flags & ~0x808
            or method != zipfile.ZIP_STORED
            or csize != fsize
            or _ZIP_U32_MAX in (csize, lho)
        ):
            return None
        offsets.append(lho)
        name = bytes(cd[name_start : name_start + nlen])
        if b"/data/" in name and matched is not None:
            return None
        if b"/data/" in name:
            matched = (lho, name, flags, crc, fsize)
        cursor = next_cursor
    if matched is None or cursor != total_len:
        return None
    limit = min((pos for pos in offsets if pos > matched[0]), default=cd_offset)
    return *matched, min(limit, cd_offset)


def _record_slice(fd, start, length, tail, offset, size):
    # The EOCD read usually contains the data descriptor and, for small
    # tensors, the local header too. Keep the exact same validation below.
    relative = offset - (length - len(tail))
    if relative >= 0:
        return tail[relative : relative + size]
    return os.pread(fd, size, start + offset)


def _fast_payload_record(fd, start, length):
    """Parse one uncompressed ``torch.save`` data entry via ``os.pread``, or None."""
    if length < _ZIP_EOCD_FMT.size:
        return None
    tail_len = min(length, _ZIP_EOCD_TAIL)
    tail = os.pread(fd, tail_len, start + length - tail_len)
    if len(tail) != tail_len:
        return None
    eocd = _parse_eocd(tail, length)
    if eocd is None:
        return None
    entries_total, cd_size, cd_offset = eocd
    cd = _read_central_dir(fd, start, tail, length, cd_size, cd_offset)
    if cd is None:
        return None
    match = _scan_central_dir(cd, entries_total, cd_offset)
    if match is None:
        return None
    header_offset, name, flags, crc, file_size, limit = match
    if header_offset + _ZIP_LOCAL.size + len(name) > cd_offset:
        return None
    local = _record_slice(
        fd, start, length, tail, header_offset, _ZIP_LOCAL.size + len(name)
    )
    if len(local) != _ZIP_LOCAL.size + len(name) or local[_ZIP_LOCAL.size :] != name:
        return None
    _, local_flags, method, local_crc, packed, size, nlen, _ = _ZIP_LOCAL.unpack_from(
        local
    )
    if local_flags != flags or method or nlen != len(name):
        return None
    sizes = local_crc, packed, size
    if sizes != (crc, file_size, file_size) and not (flags & 8 and sizes == (0, 0, 0)):
        return None
    payload_offset = _local_payload(local, header_offset, file_size, limit)
    if payload_offset is None:
        return None
    end = payload_offset + file_size
    if flags & 8:
        # PyTorch writes a signed, 32-bit data descriptor for its stored entry.
        descriptor = struct.pack("<4s3I", b"PK\x07\x08", crc, file_size, file_size)
        if (
            end + len(descriptor) > limit
            or _record_slice(fd, start, length, tail, end, len(descriptor))
            != descriptor
        ):
            return None
    return payload_offset, file_size


class _Window:
    """Read a bounded ZIP subarchive without reading the .distcp file."""

    def __init__(self, handle, start, length):
        self.handle, self.start, self.length = handle, start, length
        self.position = 0

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.length)[whence] + offset
        return self.position

    def seekable(self):
        return True

    def read(self, size=-1):
        size = (
            min(size, self.length - self.position)
            if size >= 0
            else self.length - self.position
        )
        value = os.pread(self.handle.fileno(), size, self.start + self.position)
        self.position += len(value)
        return value


class DcpPolicy:
    def plan(self, component, world_size):
        table = _storage_table(component, world_size)
        layout = build_layout(
            table, world_size, "distcp", lambda order, rank, named: f"__{rank}_0.distcp"
        )
        return table, layout


def _logical_shape(component, named):
    return component.logical_shapes.get(
        named.global_tensor_id, list(global_tensor_meta_of(named).global_shape)
    )


def _slot_geometry(component, named, pos, slot):
    lo, hi = _slot_box(named, pos, slot)
    if _logical_shape(component, named) == []:
        return (), ()
    return tuple(lo), tuple(right - left for left, right in zip(lo, hi))


def _planner_path(component, tensor_id):
    if component.name != "optimizer" or not tensor_id.startswith("state."):
        return (tensor_id,)
    schema = component.objects.get("_gdcp_optimizer", {})
    for name, fields in schema.get("fields", {}).items():
        prefix = f"state.{name}."
        if tensor_id.startswith(prefix) and tensor_id[len(prefix) :] in fields:
            return "state", name, tensor_id[len(prefix) :]
    fqn, field = tensor_id[6:].rsplit(".", 1)
    return "state", fqn, field


def _objects(component):
    values = {
        key: value for key, value in component.objects.items() if key != "aliases"
    }
    if (
        component.name == "optimizer"
        and "param_groups" in values
        and not component.table.named_d_tensors
        and not any(key.startswith("state.") for key in values)
    ):
        values["state"] = {}
    return flatten_state_dict(values)


@dataclass
class _Plan:
    offsets: dict
    records: dict
    sizes: dict
    metadata: Metadata | None


T = TypeVar("T")


def _admit_plan(action: Callable[[], T], coordinator, message) -> T:
    value, error = None, None
    try:
        value = action()
    except BaseException as exc:
        error = exc
    succeeded = error is None
    if coordinator is not None:
        succeeded = coordinator.vote(succeeded)
    if not succeeded:
        _commit_failure(error, message)
    return cast(T, value)


def _validate_slot_size(component, named, pos, slot):
    # Preserve nonlocal size admission without constructing a ZIP envelope.
    _, shape = _slot_geometry(component, named, pos, slot)
    dtype = _DTYPES[global_tensor_meta_of(named).dtype]
    if prod(shape) * dtype.itemsize != slot.nbytes:
        raise ValueError(f"{pos.tensor_id}: DCP envelope payload size mismatch")


def _prepare_plan(component, table, index, rank, named):
    for item in table.named_d_tensors:
        named.setdefault(item.global_tensor_id, item)
    # Preserve payload-index order, including ranks of uneven shards. Only
    # the coordinator needs a global tensor-to-slot inventory.
    slots = defaultdict(list) if rank in (None, 0) else None
    paths = set()
    for pos, (path, slot) in index.slots.items():
        if slots is not None:
            slots[pos.tensor_id].append((pos, path, slot))
        else:
            _validate_slot_size(component, named[pos.tensor_id], pos, slot)
        if rank is None or pos.rank == rank:
            paths.add(path)
    value = _global_plan(component, table, slots, paths) if slots is not None else None
    return value, paths


def _plan(
    component, table, layout, index, *, rank=None, coordinator=None, named=None
) -> _Plan:
    named = {} if named is None else named
    prepare = partial(_prepare_plan, component, table, index, rank, named)

    if rank is None:
        plan, _ = prepare()
        assert plan is not None
        return plan
    # Schema, coverage, one-copy and digest admission still happen in GDCP's
    # earlier preflight. Admit the complete native inventory before any rank
    # constructs its local records, and local construction before file I/O.
    plan, paths = _admit_plan(
        prepare,
        coordinator,
        "DCP global record preparation failed",
    )

    def prepare_local():
        if rank == 0:
            assert plan is not None
            return plan
        return _local_plan(component, table, index, paths, named)

    return _admit_plan(
        prepare_local,
        coordinator,
        "DCP local record preparation failed",
    )


def _global_plan(component, table, slots, paths) -> _Plan:
    offsets, records, sizes, tensors, storage, planner = {}, {}, {}, {}, {}, {}
    storage_keys = defaultdict(dict)
    for named in table.named_d_tensors:
        _plan_tensor(
            component,
            named,
            slots.get(named.global_tensor_id, ()),
            offsets,
            records,
            sizes,
            tensors,
            storage,
            planner,
            storage_keys,
            paths,
        )
    _plan_objects(component, records, sizes, tensors, storage, planner)
    metadata = Metadata(tensors, planner_data=planner, storage_data=storage)
    return _Plan(offsets, records, sizes, metadata)


def _named_index(table):
    named = {}
    for item in table.named_d_tensors:
        named.setdefault(item.global_tensor_id, item)
    return named


def _local_plan(component, table, index, paths, named=None) -> _Plan:
    offsets, records, sizes = {}, {}, {}
    named = _named_index(table) if named is None else named
    for path in sorted(paths):
        for slot in index.files[path].slots:
            _plan_chunk(
                component,
                named[slot.pos.tensor_id],
                slot.pos,
                path,
                slot,
                offsets,
                records,
                sizes,
                None,
            )
    return _Plan(offsets, records, sizes, None)


_NATIVE_METADATA_TYPES = frozenset(
    (
        Metadata,
        MetadataIndex,
        TensorStorageMetadata,
        ChunkStorageMetadata,
        TensorProperties,
        BytesStorageMetadata,
        _StorageInfo,
    )
)


@lru_cache(maxsize=None)
def _metadata_fields(kind):
    return tuple(field.name for field in dataclass_fields(kind) if field.init)


def _canonical_metadata(value, strings):
    """Normalize value-equal metadata independently of Python object sharing.

    Restoring JSON schemas creates distinct copies of strings which optimizer
    constructors often share. Pickle otherwise records those identities, making
    an unchanged checkpoint's metadata differ after load and save.
    """
    kind = type(value)
    if kind is str:
        return strings.setdefault(value, value)
    if value is None or kind in (int, float, bool):
        return value
    if kind is ChunkStorageMetadata:
        return ChunkStorageMetadata(torch.Size(value.offsets), torch.Size(value.sizes))
    if kind is MetadataIndex:
        return MetadataIndex(
            _canonical_metadata(value.fqn, strings),
            _canonical_metadata(value.offset, strings),
            _canonical_metadata(value.index, strings),
        )
    if kind is torch.Size:
        return torch.Size(value)
    if isinstance(value, dict):
        return {
            _canonical_metadata(key, strings): _canonical_metadata(item, strings)
            for key, item in sorted(value.items(), key=lambda pair: repr(pair[0]))
        }
    if isinstance(value, tuple):
        return tuple(_canonical_metadata(item, strings) for item in value)
    if isinstance(value, list):
        return [_canonical_metadata(item, strings) for item in value]
    if kind in _NATIVE_METADATA_TYPES:
        # These native classes have no InitVars or non-init constructor state.
        # Build the same fresh canonical graph without per-record dataclass
        # inspection and replace validation. Do not memoize objects: pickle's
        # sharing and dictionary order are part of the unchanged v1 bytes.
        return kind(
            **{
                name: _canonical_metadata(getattr(value, name), strings)
                for name in _metadata_fields(kind)
            }
        )
    if is_dataclass(value) and not isinstance(value, type):
        return replace(
            value,
            **{
                field.name: _canonical_metadata(getattr(value, field.name), strings)
                for field in dataclass_fields(value)
                if field.init
            },
        )
    return value


def _metadata_bytes(metadata):
    return pickle.dumps(_canonical_metadata(metadata, {}), protocol=4)


def _plan_tensor(
    component,
    named,
    slots,
    offsets,
    records,
    sizes,
    tensors,
    storage,
    planner,
    storage_keys,
    paths,
):
    tensor_id = named.global_tensor_id
    meta = global_tensor_meta_of(named)
    chunks = []
    for pos, path, slot in slots:
        chunk = _plan_chunk(
            component,
            named,
            pos,
            path,
            slot,
            offsets,
            records,
            sizes,
            storage,
            storage_keys=storage_keys,
            keep_record=path in paths,
        )
        assert chunk is not None
        chunks.append(chunk)
    properties = TensorProperties(dtype=_DTYPES[meta.dtype])
    tensors[tensor_id] = TensorStorageMetadata(
        properties, torch.Size(_logical_shape(component, named)), chunks
    )
    planner[tensor_id] = _planner_path(component, tensor_id)
    _plan_aliases(named, tensors, storage, planner, storage_keys)


def _chunk_envelope(component, named, pos, slot):
    chunk_offset, chunk_shape = _slot_geometry(component, named, pos, slot)
    meta = global_tensor_meta_of(named)
    length, pieces, raw_offset, nbytes = _envelope(chunk_shape, _DTYPES[meta.dtype])
    if nbytes != slot.nbytes:
        raise ValueError(f"{pos.tensor_id}: DCP envelope payload size mismatch")
    return chunk_offset, chunk_shape, length, pieces, raw_offset


def _plan_chunk(
    component,
    named,
    pos,
    path,
    slot,
    offsets,
    records,
    sizes,
    storage,
    *,
    storage_keys=None,
    keep_record=True,
):
    chunk_offset, chunk_shape, length, pieces, raw_offset = _chunk_envelope(
        component, named, pos, slot
    )
    start = sizes.get(path, 0)
    if keep_record:
        records.setdefault(path, []).extend(
            (start + offset, data) for offset, data in pieces
        )
        offsets[pos] = start + raw_offset
    sizes[path] = start + length
    if storage is None:
        return None
    index = MetadataIndex(pos.tensor_id, torch.Size(chunk_offset))
    storage[index] = _StorageInfo(path, start, length)
    if storage_keys is not None:
        storage_keys[pos.tensor_id][index] = None
    return ChunkStorageMetadata(torch.Size(chunk_offset), torch.Size(chunk_shape))


def _plan_aliases(named, tensors, storage, planner, storage_keys):
    for alias in named.alias:
        tensors[alias] = tensors[named.global_tensor_id]
        planner[alias] = (alias,)
        copies = [
            (MetadataIndex(alias, index.offset), storage[index])
            for index in storage_keys[named.global_tensor_id]
        ]
        storage.update(copies)
        for index, _ in copies:
            storage_keys[alias][index] = None


def _plan_objects(component, records, sizes, tensors, storage, planner):
    values, paths = _objects(component)
    for key, value in sorted(values.items()):
        buffer = io.BytesIO()
        torch.save(value, buffer)
        path, start = "__0_0.distcp", sizes.get("__0_0.distcp", 0)
        raw = buffer.getvalue()
        records.setdefault(path, []).append((start, raw))
        sizes[path] = start + len(raw)
        tensors[key] = BytesStorageMetadata()
        storage[MetadataIndex(key)] = _StorageInfo(path, start, len(raw))
        planner[key] = paths[key]


class _Session:
    def __init__(self, rank, root, table, layout, index, io_backend):
        self.rank, self.root, self.table, self.layout = rank, str(root), table, layout
        self.index, self.io, self.state = index, io_backend, "open"
        self.offsets = {}

    def abspath(self, relative):
        return os.path.join(self.root, relative)

    def my_files(self):
        return sorted(
            {
                path
                for pos, (path, slot) in self.index.slots.items()
                if pos.rank == self.rank
            }
        )

    @catch
    def get_file_offset(self, pos):
        if pos not in self.offsets:
            raise invalid(
                "file_offset", f"{pos.tensor_id}:{pos.rank}: DCP payload is absent"
            )
        return self.offsets[pos]

    @catch
    def init_data_accessor(self):
        return StorageDataAccessor(self.index, self.io, session=self)


def _commit_failure(error, message) -> NoReturn:
    if error is not None and not isinstance(error, Exception):
        raise error
    raise ValueError(f"{message}: {error or 'another rank failed'}")


class _SaveSession(_Session, StorageSaveSession):
    def __init__(self, *args, component, coordinator=None):
        super().__init__(*args)
        self.coordinator = coordinator
        self.component = component
        self._named = {}
        self._record_starts = {}
        self.plan = _plan(
            component,
            self.table,
            self.layout,
            self.index,
            rank=self.rank,
            coordinator=coordinator,
            named=self._named,
        )
        if self.rank == 0:
            (Path(self.root) / ".metadata").unlink(missing_ok=True)
        self.offsets = self.plan.offsets
        self._create_records()

    def abspath(self, relative):
        return os.path.join(self.root, relative + ".tmp")

    def my_files(self):
        return sorted(self.plan.records)

    @catch
    def get_file_offset(self, pos):
        if pos in self.offsets:
            return self.offsets[pos]
        self.offsets[pos] = self._resolve_offset(pos)
        return self.offsets[pos]

    def _resolve_offset(self, pos):
        hit = self.index.slots.get(pos)
        if hit is None:
            raise invalid(
                "file_offset", f"{pos.tensor_id}:{pos.rank}: DCP payload is absent"
            )
        path, slot = hit
        file = self.index.files[path]
        order = bisect_right(file.starts, slot.contiguous_payload_offset) - 1
        starts = self._record_starts.setdefault(path, [0])
        # Compute writers can target other logical ranks' files. Advance
        # compact prefixes only for touched files; retain no remote records.
        while len(starts) <= order:
            previous = file.slots[len(starts) - 1]
            _, _, length, _, _ = _chunk_envelope(
                self.component,
                self._named[previous.pos.tensor_id],
                previous.pos,
                previous,
            )
            starts.append(starts[-1] + length)
        _, _, length, _, raw_offset = _chunk_envelope(
            self.component, self._named[pos.tensor_id], pos, slot
        )
        if len(starts) == order + 1:
            starts.append(starts[-1] + length)
        return starts[order] + raw_offset

    def _create_records(self):
        for path in self.my_files():
            self._create_record_file(path)

    def _create_record_file(self, path):
        self.io.create_staging(self.abspath(path), self.plan.sizes[path])
        for offset, data in self.plan.records[path]:
            self.io.pwrite(self.rank, self.abspath(path), offset, data)

    def _vote(self, ok):
        return ok if self.coordinator is None else self.coordinator.vote(ok)

    def _publish(self):
        for path in self.my_files():
            self.io.sync(self.abspath(path))
            self.io.publish(self.abspath(path), os.path.join(self.root, path))

    @catch
    def commit(self):
        error = self._close_checked()
        if not self._vote(error is None):
            _commit_failure(error, "DCP payload writes aborted")
        error = self._publish_checked()
        if not self._vote(error is None):
            self.state = "unknown"
            _commit_failure(error, "DCP payload publication failed")
        error = self._metadata_checked()
        if not self._vote(error is None):
            self.state = "unknown"
            _commit_failure(error, "DCP metadata publication failed")
        self.state = "committed"

    def _close_checked(self):
        try:
            self.io.close_rank(self.rank, self.root)
        except BaseException as exc:
            return exc
        return None

    def _publish_checked(self):
        try:
            self._publish()
        except BaseException as exc:
            return exc
        return None

    def _metadata_checked(self):
        if self.rank != 0:
            return None
        try:
            desc.atomic_write(
                Path(self.root) / ".metadata",
                _metadata_bytes(self.plan.metadata),
            )
        except BaseException as exc:
            return exc
        return None

    @catch
    def abort(self):
        self._vote(False)
        self.io.close_rank(self.rank, self.root)
        for path in self.my_files():
            self.io.discard(self.abspath(path))
        self.state = "aborted"


class _LoadMetadataIndex:
    """Normalize names and chunk geometry once for one load admission."""

    def __init__(self, table, metadata):
        self.named, self.chunks, self.scalars = {}, {}, set()
        self.records = metadata.storage_data
        if self.records is None:
            raise ValueError("native DCP .metadata has no storage_data")
        for named in table.named_d_tensors:
            self._add_tensor(named, metadata)

    def _add_tensor(self, named, metadata):
        tensor_id = named.global_tensor_id
        if tensor_id in self.named:
            return
        item = _tensor_metadata(metadata, tensor_id)
        meta = global_tensor_meta_of(named)
        if (list(item.size) or [1]) != list(meta.global_shape):
            raise ValueError(f"{tensor_id}: DCP shape mismatch")
        if _CODES.get(item.properties.dtype) != meta.dtype:
            raise ValueError(f"{tensor_id}: DCP dtype mismatch")
        self.named[tensor_id] = named
        self.chunks[tensor_id] = _chunk_geometries(tensor_id, item.chunks)
        if len(item.size) == 0:
            self.scalars.add(tensor_id)


def _chunk_geometries(tensor_id, chunks):
    geometry = set()
    for chunk in chunks:
        key = (chunk.offsets, chunk.sizes)
        if key in geometry:
            raise ValueError(f"{tensor_id}: duplicate DCP chunk geometry")
        geometry.add(key)
    return geometry


class _LoadSession(_Session, StorageLoadSession):
    def __init__(self, *args, native_ranges=None):
        super().__init__(*args)
        self.native_ranges = native_ranges
        self._sealed = False
        self._preflight_handles = {}
        self._preflight_errors = {}
        self._metadata_index = (
            _LoadMetadataIndex(self.table, read_metadata(self.root))
            if native_ranges is None
            else None
        )

    def _open_preflight_handle(self, path):
        handle = self._preflight_handles.get(path)
        if handle is None:
            handle = open(Path(self.root) / path, "rb")
            self._preflight_handles[path] = handle
        return handle

    def _close_preflight_handles(self):
        for handle in self._preflight_handles.values():
            handle.close()
        self._preflight_handles.clear()
        self._preflight_errors.clear()

    def _prepare_offsets(self, positions):
        if self.native_ranges is not None or not positions:
            return
        by_path = _group_preflight_slots(self.offsets, self.index.slots, positions)
        if not by_path:
            return
        for resolved, errors in _run_prepare_files(
            self.root, self._metadata_index, by_path
        ):
            self.offsets.update(resolved)
            self._preflight_errors.update(errors)

    @catch
    def get_file_offset(self, pos):
        if pos in self.offsets:
            return self.offsets[pos]
        self.offsets[pos] = self._resolve_offset(pos)
        return self.offsets[pos]

    def _resolve_offset(self, pos):
        if self._sealed:
            raise invalid(
                "file_offset",
                f"{pos.tensor_id}:{pos.rank}: offset was not admitted by preflight",
            )
        err = self._preflight_errors.pop(pos, None)
        if err is not None:
            raise err
        hit = self.index.slots.get(pos)
        if hit is None:
            raise invalid(
                "file_offset", f"{pos.tensor_id}:{pos.rank}: DCP payload is absent"
            )
        path, slot = hit
        if self.native_ranges is not None:
            return slot.contiguous_payload_offset
        handle = (
            self._open_preflight_handle(path)
            if _record_payload is _DEFAULT_RECORD_PAYLOAD
            else None
        )
        return _find_offset(
            self.root, self._metadata_index, pos, path, slot, handle=handle
        )

    def _finish_preflight(self, positions):
        self.offsets = {pos: self.offsets[pos] for pos in positions}
        self._metadata_index = None
        self._sealed = True
        self._close_preflight_handles()

    @catch
    def init_data_accessor(self):
        if self.native_ranges is not None:
            return _NativeAccessor(self, self.native_ranges)
        return StorageDataAccessor(self.index, self.io, session=self)

    @catch
    def finish(self):
        self._close_preflight_handles()
        self.io.close_rank(self.rank, self.root)
        self.state = "finished"


def _slot_box(named, pos, slot):
    slot_box = getattr(slot, "box", None)
    if slot_box is not None:
        _, lo, hi = slot_box
        return lo, hi
    box = owned_box(named, "storage", pos.rank)
    if box is None:
        raise ValueError("DCP slot is outside its storage mesh")
    return box


def _find_offset(root, index, pos, path, slot, handle=None):
    lo, hi = _slot_box(index.named[pos.tensor_id], pos, slot)
    scalar = pos.tensor_id in index.scalars
    offsets = () if scalar else tuple(lo)
    sizes = () if scalar else tuple(right - left for left, right in zip(lo, hi))
    if (offsets, sizes) not in index.chunks[pos.tensor_id]:
        raise ValueError(
            f"{pos.tensor_id}: DCP chunk geometry cannot represent storage slot {pos.rank}"
        )
    record = index.records.get(MetadataIndex(pos.tensor_id, torch.Size(offsets)))
    if record is None or record.relative_path != path:
        raise ValueError(f"{pos.tensor_id}: DCP storage record does not match {path}")
    if handle is None or _record_payload is not _DEFAULT_RECORD_PAYLOAD:
        return _record_payload(root, record, slot.nbytes, pos.tensor_id)
    return _record_payload_from_handle(handle, record, slot.nbytes, pos.tensor_id)


def _group_preflight_slots(offsets, slots, positions):
    by_path = defaultdict(list)
    for pos in positions:
        if pos not in offsets and pos in slots:
            path, slot = slots[pos]
            by_path[path].append((pos, slot))
    return by_path


def _prepare_file_slot(root, index, pos, path, slot, handle):
    try:
        return True, _find_offset(root, index, pos, path, slot, handle=handle)
    except Exception as exc:
        return False, exc


def _prepare_file_with_handle(root, index, path, items, handle):
    resolved, errors = {}, {}
    for pos, slot in items:
        ok, value = _prepare_file_slot(root, index, pos, path, slot, handle)
        (resolved if ok else errors)[pos] = value
    return resolved, errors


def _prepare_file_offsets(root, index, path, items):
    if _record_payload is not _DEFAULT_RECORD_PAYLOAD:
        return _prepare_file_with_handle(root, index, path, items, None)
    try:
        with open(Path(root) / path, "rb") as handle:
            return _prepare_file_with_handle(root, index, path, items, handle)
    except OSError:
        return _prepare_file_with_handle(root, index, path, items, None)


def _run_prepare_files(root, index, by_path):
    items = list(by_path.items())
    if len(items) <= 1 or _record_payload is not _DEFAULT_RECORD_PAYLOAD:
        return [
            _prepare_file_offsets(root, index, path, slots) for path, slots in items
        ]
    workers = min(4, len(items))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [
            pool.submit(_prepare_file_offsets, root, index, path, slots)
            for path, slots in items
        ]
        return [fut.result() for fut in futs]


def _record_payload_from_handle(handle, record, expected, tensor_id):
    parsed = None
    try:
        fd = handle.fileno()
    except (AttributeError, io.UnsupportedOperation):
        fd = None
    if fd is not None:
        parsed = _fast_payload_record(fd, record.offset, record.length)
    offset, nbytes = (
        parsed
        if parsed is not None
        else _payload_record(_Window(handle, record.offset, record.length))
    )
    if nbytes != expected:
        raise ValueError(
            f"{tensor_id}: DCP payload has {nbytes} bytes, expected {expected}"
        )
    return record.offset + offset


def _record_payload(root, record, expected, tensor_id):
    path = record.relative_path
    with open(Path(root) / path, "rb") as handle:
        return _record_payload_from_handle(handle, record, expected, tensor_id)


_DEFAULT_RECORD_PAYLOAD = _record_payload


@dataclass(frozen=True)
class _NativeBox:
    start: int
    end: int
    run_bytes: int
    global_strides: tuple[int, ...]


def _native_box(shape, chunk, itemsize):
    strides = tuple(prod(shape[i + 1 :]) * itemsize for i in range(len(shape)))
    start = sum(lo * stride for lo, stride in zip(chunk.offsets, strides, strict=True))
    extent = sum(
        (n - 1) * stride for n, stride in zip(chunk.sizes, strides, strict=True)
    )
    run = itemsize
    for length, full in reversed(list(zip(chunk.sizes, shape, strict=True))):
        run *= length
        if length != full:
            break
    return _NativeBox(start, start + extent + itemsize, run, strides)


def _local_range(chunk, offset):
    """Packed byte offset and contiguous length, or None for a gap between rows."""
    box = chunk.box
    relative = offset - box.start
    if not 0 <= relative < box.end - box.start:
        return None
    if box.run_bytes == box.end - box.start:
        return relative, box.run_bytes - relative
    element = 0
    for length, stride in zip(chunk.shape, box.global_strides, strict=True):
        coordinate, relative = divmod(relative, stride)
        if coordinate >= length:
            return None
        element = element * length + coordinate
    local = element * chunk.itemsize + relative
    return local, box.run_bytes - local % box.run_bytes


@dataclass(frozen=True)
class _NativePayload:
    box: _NativeBox
    path: str
    offset: int
    shape: tuple[int, ...]
    itemsize: int
    strides: tuple[int, ...] | None
    span: int
    tensor_id: str
    dtype: torch.dtype
    negative: bool
    conjugate: bool

    def resolve_view(self, data):
        if not (self.negative or self.conjugate):
            return data
        try:
            source = torch.frombuffer(data, dtype=self.dtype)
            source = source.conj() if self.conjugate else source
            source = torch._neg_view(source) if self.negative else source
            # Match FileSystemReader's same-dtype copy of the logical view.
            return torch.empty_like(source).copy_(source).view(torch.uint8).numpy()
        except RuntimeError as exc:
            raise ValueError(
                f"{self.tensor_id}: cannot apply DCP tensor view: {exc}"
            ) from exc


def _native_payload(root, tensor_id, box, shape, dtype, record):
    path = os.path.join(root, record.relative_path)
    try:
        with open(path, "rb") as handle, FakeTensorMode():
            window = _Window(handle, record.offset, record.length)
            offset, nbytes = _payload_record(window)
            window.seek(0)
            # torch.save records the tensor's strides and lazy view flags.
            tensor = torch.load(
                cast(IO[bytes], window), map_location="cpu", weights_only=True
            )
    except (RuntimeError, pickle.UnpicklingError) as exc:
        raise ValueError(
            f"{tensor_id}: cannot decode DCP tensor record: {exc}"
        ) from exc
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.layout != torch.strided
        or tensor.shape != shape
        or tensor.dtype != dtype
    ):
        raise ValueError(f"{tensor_id}: DCP tensor record does not match its metadata")
    itemsize = dtype.itemsize
    storage_offset = tensor.storage_offset() * itemsize
    strides = tuple(stride * itemsize for stride in tensor.stride())
    span = itemsize + sum((dim - 1) * stride for dim, stride in zip(shape, strides))
    if (
        storage_offset < 0
        or any(s < 0 for s in strides)
        or storage_offset + span > nbytes
    ):
        raise ValueError(f"{tensor_id}: DCP tensor view exceeds its serialized storage")
    chunk = _NativePayload(
        box,
        path,
        record.offset + offset + storage_offset,
        tuple(shape),
        itemsize,
        None if tensor.is_contiguous() else strides,
        span,
        tensor_id,
        dtype,
        tensor.is_neg(),
        tensor.is_conj(),
    )
    if chunk.negative or chunk.conjugate:
        chunk.resolve_view(bytearray(itemsize))
    return chunk


def _read_strided(chunk, start, end):
    prefix = chunk.offset % mmap.ALLOCATIONGRANULARITY
    with (
        open(chunk.path, "rb") as handle,
        mmap.mmap(
            handle.fileno(),
            prefix + chunk.span,
            access=mmap.ACCESS_READ,
            offset=chunk.offset - prefix,
        ) as storage,
    ):
        # Treat each element as opaque bytes, including dtypes NumPy cannot represent.
        view = np.ndarray(
            chunk.shape,
            dtype=f"V{chunk.itemsize}",
            buffer=storage,
            offset=prefix,
            strides=chunk.strides,
        )
        return view.flat[start // chunk.itemsize : end // chunk.itemsize].view(np.uint8)


class _NativeChunks:
    """Index rectangular records by bounding byte range without expanding rows."""

    def __init__(self, chunks):
        self.chunks = sorted(chunks, key=lambda chunk: chunk.box.start)
        self.starts = [chunk.box.start for chunk in self.chunks]
        self.ends = list(accumulate((chunk.box.end for chunk in self.chunks), max))


def _locate_chunk(index, offset):
    for i in range(
        bisect_right(index.ends, offset), bisect_right(index.starts, offset)
    ):
        chunk = index.chunks[i]
        local = _local_range(chunk, offset)
        if local is not None:
            return chunk, *local
    raise ValueError(f"native DCP byte offset {offset} has no backing record")


class _NativeAccessor(DTensorDataAccessor):
    """Read each virtual tensor file across its native DCP payload ranges."""

    def __init__(self, session, ranges):
        self.session = session
        self.ranges = ranges

    @catch
    def read_to_buffer(self, global_range, read_to_buffer):
        start = global_range.contiguous_payload_offset
        end = start + global_range.size
        chunks = self.ranges[global_range.file_path]
        while start < end:
            chunk, local, available = _locate_chunk(chunks, start)
            size = min(end - start, available)
            self._read_chunk(chunk, local, local + size, read_to_buffer)
            start += size

    def _read_chunk(self, chunk, start, end, callback):
        try:
            data = self._read_payload(chunk, start, end)
        except OSError as exc:
            raise io_error("read", str(exc), chunk.path) from None
        call_buffer_callback(callback, chunk.resolve_view(data))

    def _read_payload(self, chunk, start, end):
        if chunk.strides is not None:
            return _read_strided(chunk, start, end)
        return bytearray(
            self.session.io.pread(
                self.session.rank, chunk.path, chunk.offset + start, end - start
            )
        )

    def write_from_buffer(self, global_range, write_from_buffer):
        raise NotImplementedError("native DCP load accessor is read-only")


@dataclass
class DcpBackend:
    components: dict | None = None
    io: FileIO | None = None
    format: str = "distcp"

    def open(
        self, root, storage_table, layout, coordinator=None, *, native_records=None
    ):
        if layout.container_format != "distcp":
            raise ValueError(f"unsupported DCP format {layout.container_format!r}")
        index = build_payload_index(storage_table, layout)
        io_backend = self.io or FileIO()
        native_ranges = None
        if native_records is not None:
            native_ranges = {
                path: _NativeChunks(
                    _native_payload(root, *record) for record in records
                )
                for path, records in native_records.items()
            }

        @catch
        def begin_save(view, rank):
            assert self.components is not None
            component = self.components[Path(root).name]
            return _SaveSession(
                rank,
                root,
                storage_table,
                layout,
                index,
                io_backend,
                component=component,
                coordinator=coordinator,
            )

        @catch
        def begin_load(view, rank):
            return _LoadSession(
                rank,
                root,
                storage_table,
                layout,
                index,
                io_backend,
                native_ranges=native_ranges,
            )

        begin = (
            _collective_begin(begin_save, coordinator) if coordinator else begin_save
        )
        ids = [named.global_tensor_id for named in storage_table.named_d_tensors]
        return StorageDTensorsView(
            ids,
            storage_table,
            StorageDataAccessor(index, io_backend),
            layout,
            begin,
            begin_load,
        )


def read_metadata(root):
    """Read a trusted checkpoint explicitly selected for loading, as PyTorch does."""
    with open(Path(root) / ".metadata", "rb") as handle:
        metadata = pickle.load(handle)
    if not isinstance(metadata, Metadata):
        raise ValueError("invalid native DCP .metadata object")
    if metadata.storage_data is None:
        raise ValueError("native DCP .metadata has no storage_data")
    return metadata


def _metadata_size(record):
    if (
        type(record) is not _dcp_metadata._Record
        or record.kind != _dcp_metadata._Global("torch", "Size")
        or len(record.args) != 1
        or type(record.args[0]) is not tuple
        or any(type(dim) is not int for dim in record.args[0])
    ):
        raise ValueError("invalid native DCP tensor size or offset")
    return torch.Size(record.args[0])


def _metadata_chunk(record):
    state = _dcp_metadata._state(
        record, _dcp_metadata._METADATA, "ChunkStorageMetadata"
    )
    return ChunkStorageMetadata(
        _metadata_size(state["offsets"]), _metadata_size(state["sizes"])
    )


def _metadata_item(key, record):
    module = _dcp_metadata._METADATA
    if type(record) is _dcp_metadata._Record and record.kind == _dcp_metadata._Global(
        module, "BytesStorageMetadata"
    ):
        return BytesStorageMetadata()
    state = _dcp_metadata._state(record, module, "TensorStorageMetadata")
    properties = state["properties"]
    if (
        type(properties) is not _dcp_metadata._Record
        or properties.kind != _dcp_metadata._Global(module, "TensorProperties")
        or type(properties.state) is not tuple
        or not properties.state
    ):
        raise ValueError(f"{key}: invalid native DCP tensor properties")
    dtype = properties.state[0]
    if type(dtype) is not _dcp_metadata._Global or dtype.module != "torch":
        raise ValueError(f"{key}: invalid native DCP dtype")
    value = getattr(torch, dtype.name, None)
    if not isinstance(value, torch.dtype):
        raise ValueError(f"{key}: unsupported native DCP dtype torch.{dtype.name}")
    return TensorStorageMetadata(
        TensorProperties(dtype=value),
        _metadata_size(state["size"]),
        [_metadata_chunk(chunk) for chunk in state["chunks"]],
    )


def _metadata_index(record):
    state = _dcp_metadata._state(record, _dcp_metadata._METADATA, "MetadataIndex")
    offset = state.get("offset")
    return MetadataIndex(
        state["fqn"], None if offset is None else _metadata_size(offset)
    )


def _read_native_metadata(root):
    # Project only the fields needed for loading from symbolic pickle records.
    state = _dcp_metadata._read_metadata_state(Path(root))
    return Metadata(
        {
            key: _metadata_item(key, item)
            for key, item in state["state_dict_metadata"].items()
        },
        planner_data=state.get("planner_data"),
        storage_data={
            _metadata_index(index): _StorageInfo(*_dcp_metadata._storage_record(record))
            for index, record in state["storage_data"].items()
        },
    )


def save(path, state, ctx):
    agreed = core._agree_save(path, state, ctx, lambda: {"format": DcpBackend.format})
    if type(agreed) is Err:
        return agreed
    return _save_agreed(path, agreed.value)


def _save_agreed(path, agreement):
    backend = core._collective(
        agreement.ctx,
        "prepare DCP save",
        lambda: DcpBackend(
            {component.name: component for component in agreement.state.components}
        ),
    )
    if type(backend) is Err:
        return backend
    return core._save_agreed(path, agreement, policy=DcpPolicy(), backend=backend.value)


def _native_tensor(tensor_id, item, count, world):
    shape = list(item.size) or [1]
    count = max(count, 1)
    mesh = storage_mesh(world, range(world))
    if count != world:
        mesh = SlicedMesh(mesh, [Slice(0, count)])
    placement = Replicate() if count == 1 else Shard(0)
    dtype = _CODES.get(item.properties.dtype)
    if dtype is None:
        raise ValueError(
            f"{tensor_id}: unsupported native DCP dtype {item.properties.dtype}"
        )
    meta = GlobalTensorMeta(
        shape, dtype, torch.empty((), dtype=item.properties.dtype).element_size()
    )
    return NamedDTensor(tensor_id, NaiveDTensor(meta, [placement], mesh))


def _native_chunks(tensor_id, item):
    shape = item.size
    error = ValueError(f"{tensor_id}: DCP chunk geometry cannot be represented")
    if not shape:
        if len(item.chunks) != 1 or item.chunks[0].offsets or item.chunks[0].sizes:
            raise error
        return item.chunks
    nonempty, active = [], []
    covered = 0
    for chunk in sorted(item.chunks, key=lambda c: tuple(c.offsets)):
        if len(chunk.offsets) != len(shape) or len(chunk.sizes) != len(shape):
            raise error
        bounds = tuple(zip(chunk.offsets, chunk.sizes, shape, strict=True))
        # A padded rank can report an empty extent past the last element.
        if any(lo < 0 or n < 0 or (n > 0 and lo + n > full) for lo, n, full in bounds):
            raise error
        volume = prod(chunk.sizes)
        if not volume:
            continue
        # A disjoint collection of in-bounds boxes covers the tensor exactly
        # when their volumes sum to its volume. Sweep axis 0 to retire old boxes.
        lo = chunk.offsets
        hi = tuple(start + n for start, n, _ in bounds)
        active = [(left, right) for left, right in active if right[0] > lo[0]]
        if any(_boxes_overlap(lo, hi, left, right) for left, right in active):
            raise error
        active.append((lo, hi))
        nonempty.append(chunk)
        covered += volume
    if covered != prod(shape):
        raise error
    return nonempty


def _boxes_overlap(lo, hi, left, right):
    return all(a < d and c < b for a, b, c, d in zip(lo, hi, left, right, strict=True))


def _native_objects(root, metadata, component, flat=None):
    assert metadata.storage_data is not None
    flat = {} if flat is None else flat
    for key, item in metadata.state_dict_metadata.items():
        if isinstance(item, BytesStorageMetadata) and key not in flat:
            flat[key] = _read_object(root, metadata.storage_data[MetadataIndex(key)])
    if not flat:
        return {
            key: value for key, value in component.objects.items() if key == "aliases"
        }
    tree = unflatten_state_dict(flat, {key: metadata.planner_data[key] for key in flat})
    objects = {key: value for key, value in tree.items() if key != "state"}
    for fqn, fields in tree.get("state", {}).items():
        objects.update(
            {f"state.{fqn}.{field}": value for field, value in fields.items()}
        )
    return objects


def _read_object(root, record, *, weights_only=False):
    desc._safe_relative(record.relative_path)
    if record.length > 16 * 1024**2:
        raise ValueError("DCP non-tensor record exceeds the 16 MiB safety bound")
    with open(Path(root) / record.relative_path, "rb") as handle:
        return torch.load(
            cast(IO[bytes], _Window(handle, record.offset, record.length)),
            weights_only=weights_only,
            map_location="cpu",
        )


def _tensor_metadata(metadata, key):
    item = metadata.state_dict_metadata[key]
    if not isinstance(item, TensorStorageMetadata):
        raise ValueError(f"{key}: native DCP tensor key contains non-tensor metadata")
    return item


def _validate_native_keys(metadata, wanted):
    assert metadata.storage_data is not None
    owners = {key: key for key in wanted}
    owners.update(
        {alias: key for key, named in wanted.items() for alias in named.alias}
    )
    tensor_keys = {
        key
        for key, item in metadata.state_dict_metadata.items()
        if isinstance(item, TensorStorageMetadata)
    }
    unexpected = tensor_keys - owners.keys()
    if unexpected:
        raise ValueError(f"native DCP unexpected key {sorted(unexpected)[0]}")
    records = defaultdict(list)
    for index, record in metadata.storage_data.items():
        if index.fqn in tensor_keys:
            records[index.fqn].append(
                (
                    tuple(index.offset),
                    record.relative_path,
                    record.offset,
                    record.length,
                )
            )
    aliases = {}
    for key in sorted(tensor_keys):
        _validate_native_alias(metadata, key, owners[key], records[key], aliases)


def _validate_native_alias(metadata, key, owner, records, aliases):
    item = _tensor_metadata(metadata, key)
    canonical = _tensor_metadata(metadata, owner)
    if (
        item.size != canonical.size
        or item.properties.dtype != canonical.properties.dtype
    ):
        raise ValueError(f"native DCP tied parameter alias {key} differs from {owner}")
    # GDCP-native aliases point to the same records. Other DCP writers may
    # serialize tied names independently, with no explicit alias information.
    if records and aliases.setdefault(tuple(sorted(records)), owner) != owner:
        raise ValueError(f"native DCP tied parameter aliases differ for {key}")


def read_component(root, component, *, metadata=None):
    """Build the storage table from native metadata, without a GDCP manifest."""
    if metadata is None:
        metadata = _read_native_metadata(root)
    wanted = {
        named.global_tensor_id: named for named in component.table.named_d_tensors
    }
    items = [
        (key, _tensor_metadata(metadata, key))
        for key in wanted
        if key in metadata.state_dict_metadata
    ]
    if len(items) != len(wanted):
        raise ValueError(
            f"{component.name}: native DCP is missing keys {sorted(wanted.keys() - metadata.state_dict_metadata.keys())}"
        )
    _validate_native_keys(metadata, wanted)
    chunks = {key: _native_chunks(key, item) for key, item in items}
    world = max([len(parts) for parts in chunks.values()] + [1])
    table = DTensorTable(
        [
            replace(
                _native_tensor(key, item, len(chunks[key]), world),
                alias=wanted[key].alias,
            )
            for key, item in items
        ]
    )
    # GDTensor plans over regular slots. One virtual file per tensor puts those
    # slots in row order so byte ranges can cross the actual DCP record boundaries.
    paths = {key: f"tensor-{order}.distcp" for order, (key, _) in enumerate(items)}
    layout = build_layout(
        table,
        world,
        "distcp",
        lambda order, rank, named: paths[named.global_tensor_id],
    )
    records = {
        paths[key]: _native_records(metadata, key, item, chunks[key])
        for key, item in items
    }
    logical = {key: [] for key, item in items if len(item.size) == 0}
    return table, layout, logical, world, records


def _native_records(metadata, key, item, chunks):
    assert metadata.storage_data is not None
    records = []
    for chunk in chunks:
        record = metadata.storage_data[MetadataIndex(key, chunk.offsets)]
        desc._safe_relative(record.relative_path)
        box = _native_box(item.size, chunk, item.properties.dtype.itemsize)
        records.append((key, box, chunk.sizes, item.properties.dtype, record))
    return records


def _native_membership_path(path):
    # Torch can store the whole group list or flatten each group's fields.
    return path[0] == "param_groups" and (len(path) < 3 or path[2] == "params")


def _read_native_objects(root, metadata, component):
    sidecar = root / "objects.json"
    if sidecar.exists():
        return desc.read_objects(sidecar)
    return _native_objects(root, metadata, component)


def _native_optimizer_objects(root, metadata, component, validate_groups, combined):
    sidecar = root / "objects.json"
    keys = metadata.state_dict_metadata.keys()
    tensors: dict = {
        key: {"shape": list(item.size), "dtype": str(item.properties.dtype)}
        for key, item in metadata.state_dict_metadata.items()
        if isinstance(item, TensorStorageMetadata)
    }
    tensors["__native__"] = True
    if not combined and sidecar.exists():
        objects = desc.read_objects(sidecar)
        core._validate_load_call(
            lambda: validate_groups(
                objects.get("param_groups"), keys | objects.keys(), objects, tensors
            )
        )
        return lambda: objects

    assert metadata.storage_data is not None
    paths = {
        key: metadata.planner_data[key]
        for key, item in metadata.state_dict_metadata.items()
        if isinstance(item, BytesStorageMetadata)
        and _native_membership_path(metadata.planner_data[key])
    }
    flat = {
        key: _read_object(
            root, metadata.storage_data[MetadataIndex(key)], weights_only=True
        )
        for key in paths
    }
    groups = unflatten_state_dict(flat, paths).get("param_groups")
    component = core._validate_load_call(
        lambda: validate_groups(groups, keys, {"param_groups": groups}, tensors)
    )
    return partial(_native_objects, root, metadata, component, flat)


def _component_metadata(metadata, name):
    # PyTorch's planner paths distinguish a nested component from a literal
    # dot in a parameter name. Keep file locations and chunk offsets intact.
    keys = {}
    paths = {}
    for key, path in metadata.planner_data.items():
        if len(path) < 2 or path[0] != name:
            continue
        if not key.startswith(name + "."):
            raise ValueError(f"inconsistent DCP planner path for {key}")
        local = key[len(name) + 1 :]
        keys[key] = local
        paths[local] = path[1:]
    if not keys:
        raise ValueError(f"missing native DCP component {name}")
    assert metadata.storage_data is not None
    return Metadata(
        {local: metadata.state_dict_metadata[key] for key, local in keys.items()},
        planner_data=paths,
        storage_data={
            MetadataIndex(keys[index.fqn], index.offset, index.index): record
            for index, record in metadata.storage_data.items()
            if index.fqn in keys
        },
    )


def _prepare_native(path, state, ctx, validate_groups):
    core._validate_context(ctx)
    core._validate_state(state)
    root = Path(path)
    combined = (root / ".metadata").is_file()
    if combined:
        bundle = _read_native_metadata(root)
        metadata = {
            c.name: _component_metadata(bundle, c.name) for c in state.components
        }
    else:
        metadata = {
            c.name: _read_native_metadata(root / c.name) for c in state.components
        }
    optimizer_objects = None
    if validate_groups is not None:
        optimizer = next(c for c in state.components if c.name == "optimizer")
        optimizer_objects = _native_optimizer_objects(
            root if combined else root / optimizer.name,
            metadata[optimizer.name],
            optimizer,
            validate_groups,
            combined,
        )
    prepared = []
    for component in state.components:
        name = component.name
        directory = root if combined else root / name
        objects = optimizer_objects if name == "optimizer" else None
        if combined and objects is None:
            objects = partial(_native_objects, directory, metadata[name], component)
        prepared.append(
            _prepare_native_component(
                directory, component, ctx, metadata[name], objects
            )
        )
    return prepared


def _prepare_native_component(root, component, ctx, metadata, load_objects):
    table, layout, logical, world, records = read_component(
        root, component, metadata=metadata
    )
    core._strict_tensors(component, table, logical, False)
    compute = ComputeDTensorsView(
        [named.global_tensor_id for named in component.table.named_d_tensors],
        component.table,
        component.accessor,
    )
    core._require(compute.check_constraints())

    def prepare_storage():
        storage = DcpBackend().open(
            root, table, layout, ctx.coordinator, native_records=records
        )
        core._require(storage.check_constraints())
        return storage

    if load_objects is None:
        load_objects = partial(_read_native_objects, root, metadata, component)
    return component, compute, prepare_storage, load_objects


def _has_manifest(path):
    core._require_not_pending(path)
    return (Path(path) / desc.MANIFEST_NAME).is_file()


def _load_storage_format(path):
    return "distcp" if _has_manifest(path) else "native DCP"


def load(path, state, ctx, *, _preflight=None, _validate_groups=None):
    with ExitStack() as stack:
        agreed = core._read_agreement(
            stack,
            path,
            state,
            ctx,
            lambda local: core._load_options(
                _load_storage_format(local),
                _preflight,
                _validate_groups,
            ),
        )
        if type(agreed) is Err:
            return agreed
        assert agreed.value is not None
        local, options = agreed.value
        return _load_agreed(
            local,
            state,
            ctx,
            options["format"],
            preflight=_preflight,
            validate_groups=_validate_groups,
        )


def _load_agreed(path, state, ctx, storage_format, *, preflight, validate_groups):
    if storage_format == "distcp":
        return core._load_agreed(
            path,
            state,
            ctx,
            backend=DcpBackend(),
            preflight=preflight,
            validate_groups=validate_groups,
        )
    unsupported = core._error(
        "validate native DCP rank state",
        ValueError("native DCP has no GDCP per-rank extra_state"),
    )
    rank_state = core._collective(
        ctx,
        "validate native DCP rank state",
        lambda: unsupported if state.rank_state else None,
    )
    if type(rank_state) is Err:
        return unsupported
    metadata = core._collective(
        ctx,
        "validate native DCP metadata",
        lambda: _prepare_native(path, state, ctx, validate_groups),
    )
    if type(metadata) is Err:
        return metadata
    components = metadata.value
    assert components is not None
    # Check backing records only after every rank validates membership and keys.
    records = core._collective(
        ctx,
        "validate native DCP tensor records",
        lambda: [
            (component, compute, prepare_storage(), load_objects)
            for component, compute, prepare_storage, load_objects in components
        ],
    )
    if type(records) is Err:
        return records
    validated = records.value
    assert validated is not None
    prepared = core._collective(
        ctx,
        "load native DCP objects",
        lambda: [
            (component, compute, storage, load_objects())
            for component, compute, storage, load_objects in validated
        ],
    )
    if type(prepared) is Err:
        return prepared
    return core._load_components(prepared.value, ctx, state, dict, preflight)
