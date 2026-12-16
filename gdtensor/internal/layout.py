"""Physical model (design B.2.2.2 / B.2.2.3) and payload maps (internal).

Terms:
* cell (t, w): slot of tensor row ``t`` (DTensorTable order) and content
  column ``w`` (global rank). It is non-empty when ``w`` is on the tensor's
  SingleTensorStorageMesh and the column owns > 0 elements.
* A file payload is the concatenation of its non-empty cells, ordered by
  tensor row (header order), then by column. Empty cells use 0 bytes.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np

from ._metadata import MetadataSnapshot
from ._strided import Box
from .builder_mixin import field_hash, make_builder_mixin
from .dtensor import (
    DTensorTable,
    _TensorIndex,
    box_to_intervals,
    global_tensor_meta_of,
    itemsize_of,
    storage_columns,
)
from .mesh import is_multi_tensors_storage_mesh, storage_mesh_cells
from .result import catch, invalid, not_found


def _cc(self):
    from .constraints import check_constraints

    return check_constraints(self)


ContainerFormat = str  # "safetensors" / "distcp"

TensorComponentPosBuilderMixin = make_builder_mixin(
    "TensorComponentPos", [("tensor_id", "scalar"), ("rank", "scalar")]
)
DisjointStorageMeshListBuilderMixin = make_builder_mixin(
    "DisjointStorageMeshList",
    [("disjoint_storage_mesh_list", "list"), ("tensor_ids", "list")],
)
PhysicalLayoutTableBuilderMixin = make_builder_mixin(
    "PhysicalLayoutTable",
    [
        ("container_format", "scalar"),
        ("tensor_entries", "dict"),
        ("file_paths", "dict"),
    ],
)


@dataclass(eq=True, slots=True)
class TensorComponentPos(TensorComponentPosBuilderMixin):
    tensor_id: str = ""
    rank: int = 0

    def __hash__(self):
        # Both fields are scalars. Read them afresh because builders are mutable.
        return hash((type(self), self.tensor_id, self.rank))

    def check_constraints(self):
        return _cc(self)


def pos_key(pos: TensorComponentPos) -> Tuple[str, int]:
    return (pos.tensor_id, pos.rank)


@dataclass(eq=True)
class DisjointStorageMeshList(DisjointStorageMeshListBuilderMixin):
    disjoint_storage_mesh_list: List[Any] = field(default_factory=list)
    tensor_ids: List[str] = field(default_factory=list)
    __hash__ = field_hash

    def __post_init__(self) -> None:
        self.disjoint_storage_mesh_list = list(self.disjoint_storage_mesh_list)
        self.tensor_ids = list(self.tensor_ids)

    def check_constraints(self):
        return _cc(self)


def _validate_label_values(labels):
    if any(not isinstance(label, str) or not label for label in labels):
        raise invalid("tensor_ids", "labels must be non-empty strings")


def _labeled_mesh_cells(lst):
    by_mesh, rows = [], set()
    for mesh in lst.disjoint_storage_mesh_list:
        if not is_multi_tensors_storage_mesh(mesh):
            raise invalid(
                "disjoint_storage_mesh_list", "list holds MultiTensorsStorageMesh only"
            )
        cells = storage_mesh_cells(mesh)
        by_mesh.append(cells)
        rows.update(t for t, _ in cells)
    for t in rows:
        if t >= len(lst.tensor_ids):
            raise invalid("tensor_ids", f"row {t} has no label")
    _validate_label_values(lst.tensor_ids)
    if len(set(lst.tensor_ids)) != len(lst.tensor_ids):
        raise invalid("tensor_ids", "labels must be unique")
    return by_mesh


def disjoint_cells(by_mesh):
    out: set = set()
    for cells in by_mesh:
        if out & cells:
            raise invalid(
                "disjoint_storage_mesh_list", "meshes inside one list overlap"
            )
        out.update(cells)
    return out


def list_cells(lst: DisjointStorageMeshList) -> List[Tuple[int, int]]:
    """Sorted (row, column) cells of a list; meshes must be multi-tensor and disjoint."""
    from ._native import bind_core_types

    cpp = bind_core_types()
    if cpp is not None:
        res = cpp.list_cells(lst)
        if res is not NotImplemented:
            return res
    return sorted(disjoint_cells(_labeled_mesh_cells(lst)))


def leader_from_cell(lst: DisjointStorageMeshList, cell) -> TensorComponentPos:
    if cell is None:
        raise invalid(
            "disjoint_storage_meshes", "empty DisjointStorageMeshList has no leader"
        )
    t, w = cell
    if t >= len(lst.tensor_ids):
        raise invalid(
            "tensor_ids",
            f"row {t} has no tensor_ids label (got {len(lst.tensor_ids)})",
        )
    return TensorComponentPos(lst.tensor_ids[t], w)


def leader_tensor_component_pos_of(
    disjoint_storage_meshes: DisjointStorageMeshList,
) -> TensorComponentPos:
    """Canonical key: the smallest (row, column) cell in table order."""
    from ._native import bind_core_types

    cpp = bind_core_types()
    if cpp is not None:
        res = cpp.leader_pos(disjoint_storage_meshes)
        if res is not NotImplemented:
            return res
    cells = disjoint_cells(_labeled_mesh_cells(disjoint_storage_meshes))
    return leader_from_cell(disjoint_storage_meshes, min(cells, default=None))


@dataclass(eq=True)
class PhysicalLayoutTable(PhysicalLayoutTableBuilderMixin):
    container_format: ContainerFormat = ""
    tensor_entries: MutableMapping[TensorComponentPos, DisjointStorageMeshList] = field(
        default_factory=dict
    )
    file_paths: Dict[TensorComponentPos, str] = field(default_factory=dict)
    __hash__ = field_hash

    def check_constraints(self):
        return _cc(self)


@catch
def file_path_of(
    physical_layout: PhysicalLayoutTable,
    pos: TensorComponentPos,
) -> str:
    """tensor_entries[pos] -> list -> that list's unique file path.

    A standalone lookup reads the current layout and honors the first
    value-equal file key even before the layout has been validated.
    """
    lst = physical_layout.tensor_entries.get(pos)
    if lst is None:
        raise not_found(
            "tensor_entries", pos_key(pos), f"{pos_key(pos)} has no physical file"
        )
    for key, path in physical_layout.file_paths.items():
        entry = physical_layout.tensor_entries.get(key)
        if entry is lst or entry == lst:
            return path
    raise not_found("file_paths", pos_key(pos), f"{pos_key(pos)} list has no file path")


# ------------------------------------------------------------- payload maps (internal)


class _WeakRefable:
    # dataclass(weakref_slot=True) requires Python 3.11.
    __slots__ = ("__weakref__",)


@dataclass(slots=True)
class SlotPayload(_WeakRefable):
    pos: TensorComponentPos
    tensor_order: int
    box: Box | None
    _intervals: np.ndarray | None
    itemsize: int
    contiguous_payload_offset: int  # bytes, inside its file
    nbytes: int

    @property
    def numel(self) -> int:
        return self.nbytes // self.itemsize

    @property
    def intervals(self) -> np.ndarray:
        if self._intervals is None:
            assert self.box is not None
            self._intervals = box_to_intervals(self.box.shape, self.box.lo, self.box.hi)
        return self._intervals


@dataclass(slots=True)
class FilePayload:
    path: str
    leader: TensorComponentPos
    slots: Sequence[SlotPayload] = field(default_factory=list)
    size: int = 0
    _starts: list[int] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def column_records(self):
        """Yield (row, box, begin, end) for a one-column file in payload order."""
        return self.slots.records()

    def slot_at(self, start):
        """Find a slot by payload address without scanning a remote replica file."""
        if self._starts is None and hasattr(self.slots, "singleton_at"):
            slot = self.slots.singleton_at(start)
            if slot is not None:
                return slot
        k = bisect_right(self.starts, start) - 1
        return self.slots[k] if k >= 0 else None

    @property
    def payload_size(self) -> int:
        return self.size

    @property
    def starts(self) -> list[int]:
        if self._starts is None:
            self._starts = (
                self.slots.starts()
                if hasattr(self.slots, "starts")
                else [slot.contiguous_payload_offset for slot in self.slots]
            )
        return self._starts


@dataclass(slots=True)
class PayloadIndex(_WeakRefable):
    """Derived, deterministic view of a layout: file -> ordered slots."""

    files: Dict[str, FilePayload]
    slots: Mapping[TensorComponentPos, Tuple[str, SlotPayload]]
    disjoint_tensors: set[str]
    _snapshot: MetadataSnapshot | None = field(default=None, repr=False, compare=False)
    _slots_by_tensor: Mapping[str, list[TensorComponentPos]] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def slots_by_tensor(self) -> Mapping[str, list[TensorComponentPos]]:
        if self._slots_by_tensor is None:
            if hasattr(self.slots, "by_tensor"):
                self._slots_by_tensor = self.slots.by_tensor()
            else:
                groups = {}
                for pos in self.slots:
                    groups.setdefault(pos.tensor_id, []).append(pos)
                for positions in groups.values():
                    positions.sort(key=lambda pos: pos.rank)
                self._slots_by_tensor = groups
        return self._slots_by_tensor

    @property
    def per_rank(self):
        from ._columns import RankSlots

        return isinstance(self.slots, RankSlots)


_ListGroup = Tuple[DisjointStorageMeshList, List[TensorComponentPos]]


def grouped_lists(layout: PhysicalLayoutTable, table_ids=None) -> List[_ListGroup]:
    """Physical lists of a layout with the positions that point at each.

    Lists group by value, so equal but distinct lists (a deep copy) are one
    physical file. Entries normally share one list object per file, and
    hashing a list walks every mesh in it. Each distinct object is therefore
    hashed once per call: an identity map sends later entries of the same
    object straight to its group.

    The identity map lives only for this call. Builders are mutable, so no
    hash is kept on a list or across calls; nothing here can mutate a list
    while the call runs.
    """
    from ._native import bind_core_types

    cpp = bind_core_types()
    if cpp is not None and type(layout.tensor_entries) is dict and table_ids is None:
        return cpp.grouped_lists(layout)
    by_identity: Dict[int, _ListGroup] = {}
    by_value: Dict[DisjointStorageMeshList, _ListGroup] = {}
    for pos, lst in layout.tensor_entries.items():
        group = by_identity.get(id(lst))
        if group is None:
            _validate_label_values(lst.tensor_ids)
            if table_ids is not None and list(lst.tensor_ids) != table_ids:
                raise invalid("tensor_ids", "labels order != DTensorTable header order")
            group = by_value.setdefault(lst, (lst, []))
            by_identity[id(lst)] = group
        group[1].append(pos)
    return list(by_value.values())


def unique_lists(
    layout: PhysicalLayoutTable,
    table: DTensorTable,
) -> Dict[TensorComponentPos, DisjointStorageMeshList]:
    """leader -> list, ordered by (DTensorTable header row, rank).

    Entries pointing at value-equal lists (deepcopy) are the same physical file.
    The leader of a list is its smallest actual ``tensor_entries`` key once
    keys are ordered by DTensorTable header row of their tensor_id, then by
    rank. This is independent of dict insertion order or file row order.
    """
    from ._native import bind_core_types

    cpp = bind_core_types()
    if cpp is not None and type(layout.tensor_entries) is dict:
        leaders = cpp.unique_lists(layout, table)
        ids = [nd.global_tensor_id for nd in table.named_d_tensors]
        for group in leaders.values():
            if list(group.tensor_ids) != ids:
                raise invalid("tensor_ids", "labels order != DTensorTable header order")
        return leaders
    leaders: Dict[TensorComponentPos, DisjointStorageMeshList] = {}
    tensors = _TensorIndex(table)
    ids = [nd.global_tensor_id for nd in table.named_d_tensors]
    for lst, positions in grouped_lists(layout, ids):
        leader = min(positions, key=lambda p: (tensors.order(p.tensor_id), p.rank))
        if leader in leaders and leaders[leader] != lst:
            raise invalid("tensor_entries", "different physical lists share a leader")
        leaders[leader] = lst
    return dict(sorted(leaders.items(), key=lambda kv: pos_key(kv[0])))


def _nonempty_cells(lst, columns):
    for tensor, rank in list_cells(lst):
        owned = columns[tensor].get(rank)
        if owned is not None:
            yield tensor, rank, owned


def grouped_file_paths(layout: PhysicalLayoutTable):
    """Index the first file key for each value-equal physical list."""
    paths, seen = {}, set()
    for pos, path in layout.file_paths.items():
        lst = layout.tensor_entries.get(pos)
        key = id(lst)
        if key in seen:
            continue
        if lst is not None:
            _validate_label_values(lst.tensor_ids)
        paths.setdefault(lst, (pos, path))
        seen.add(key)
    return paths


def _path_record(paths, lst):
    record = paths.get(lst)
    if record is not None:
        return record
    raise not_found("file_paths", "leader", "physical list has no file path")


def build_payload_index(
    table: DTensorTable, layout: PhysicalLayoutTable, *, require_complete=False
) -> PayloadIndex:
    from ._columns import PackedSlots, rank_index
    from ._per_rank import matches_rows, rank_entries

    files: Dict[str, FilePayload] = {}

    columns_cache = {}
    cols_by_row, itemsizes = [], []
    disjoint_tensors = set()
    for nd in table.named_d_tensors:
        columns, disjoint = storage_columns(nd, columns_cache)
        cols_by_row.append(columns)
        itemsizes.append(itemsize_of(global_tensor_meta_of(nd)))
        if disjoint:
            disjoint_tensors.add(nd.global_tensor_id)
    table_ids = [n.global_tensor_id for n in table.named_d_tensors]
    if len(set(table_ids)) != len(table_ids):
        # Repeated names can mix storage geometry from different rows.
        disjoint_tensors.clear()
    entries = rank_entries(layout)
    if entries is not None and matches_rows(table, entries, cols_by_row):
        return rank_index(entries, layout, cols_by_row, itemsizes, disjoint_tensors)
    slots = PackedSlots(table_ids, cols_by_row, itemsizes)
    lists = unique_lists(layout, table)
    paths = grouped_file_paths(layout)
    records = [
        (leader, lst, *_path_record(paths, lst)) for leader, lst in lists.items()
    ]
    from ._native import bind_core_types

    cpp = bind_core_types() if type(layout.tensor_entries) is dict else None
    entry_matches = {}
    for leader, lst, fp_key, path in sorted(records, key=lambda record: record[3]):
        if fp_key != leader:
            raise invalid(
                "file_paths",
                f"file_paths key {pos_key(fp_key)} is not the leader {pos_key(leader)}",
            )
        # Never alias mutable layout keys, even for a standalone index.
        fp = FilePayload(path, TensorComponentPos(leader.tensor_id, leader.rank))
        fp.slots = slots.begin(path)
        off = NotImplemented
        if cpp is not None:
            off = cpp.build_payload_index(
                lst, layout.tensor_entries, table_ids, cols_by_row, itemsizes,
                slots.add, require_complete,
            )
        if off is NotImplemented:
            off = 0
            for t, w, owned in _nonempty_cells(lst, cols_by_row):
                pos = TensorComponentPos(table_ids[t], w)
                entry = layout.tensor_entries.get(pos)
                if require_complete and entry is None:
                    raise not_found(
                        "tensor_entries",
                        pos_key(pos),
                        f"{pos_key(pos)} has no physical file",
                    )
                if not _entry_matches(entry, lst, entry_matches):
                    raise invalid(
                        "tensor_entries",
                        f"nonempty slot {pos_key(pos)} has no matching entry",
                    )
                slots.add(t, w, off)
                off += owned.numel * itemsizes[t]
        if path in files:
            raise invalid("file_paths", f"two lists map to one path {path}")
        fp.size = off
        files[path] = fp
    # A file mesh can omit an entire column. Check the common complete case
    # by cardinality, only searching for the missing position on an error.
    if require_complete and len(slots) != sum(map(len, cols_by_row)):
        for tid, columns in zip(table_ids, cols_by_row):
            for rank in columns:
                pos = TensorComponentPos(tid, rank)
                if pos not in slots:
                    raise not_found(
                        "tensor_entries",
                        pos_key(pos),
                        f"{pos_key(pos)} has no physical file",
                    )
    return PayloadIndex(files, slots, disjoint_tensors)


def prepare_storage_layout(table, layout, *, require_complete=False) -> PayloadIndex:
    snapshot = MetadataSnapshot.capture(table, layout)
    index = build_payload_index(table, layout, require_complete=require_complete)
    index._snapshot = snapshot
    return index


def _entry_matches(entry, meshes, entry_matches):
    if entry is meshes:
        return True
    key = (id(entry), id(meshes))
    if key not in entry_matches:
        entry_matches[key] = entry == meshes
    return entry_matches[key]
