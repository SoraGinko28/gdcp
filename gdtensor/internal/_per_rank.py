"""Factored per-column layouts. Public builders remain mutable."""

from collections.abc import MutableMapping

from ..tag import TensorCount, WorldSize
from ._metadata import MetadataSnapshot
from .dtensor import storage_columns
from .layout import (
    DisjointStorageMeshList,
    PhysicalLayoutTable,
    TensorComponentPos,
    _validate_label_values,
)
from .mesh import ArrangedMesh, Slice, SlicedMesh, SlotOuterProductMesh
from .result import invalid


class RankEntries(MutableMapping):
    """One ownership pattern reference per row and one rectangle per file.

    A lookup exposes only that column's mutable group. Iteration exposes mutable
    position keys, so promote to a regular dictionary then. Snapshots taken
    before either operation must distinguish reads from subsequent mutations.
    """

    def __init__(self, ids, patterns, spans, world):
        self.ids = ids
        self.patterns = patterns
        self.spans = spans
        self.world = world
        self._count = sum(map(len, patterns))
        self._order = dict(zip(ids, range(len(ids))))
        self._groups = {}
        self._expanded = None
        self._original = None

    def __len__(self):
        return self._count if self._expanded is None else len(self._expanded)

    def _group(self, rank):
        if rank not in self._groups:
            first, last = self.spans[rank]
            base = SlotOuterProductMesh(
                ArrangedMesh(TensorCount(len(self.ids))),
                ArrangedMesh(WorldSize(self.world)),
            )
            rect = SlicedMesh(base, [Slice(first, last + 1), Slice(rank, rank + 1)])
            group = DisjointStorageMeshList([rect], self.ids)
            self._groups[rank] = group, MetadataSnapshot.capture(group)
        return self._groups[rank][0]

    def __getitem__(self, pos):
        if self._expanded is not None:
            return self._expanded[pos]
        if type(pos) is not TensorComponentPos:
            raise KeyError(pos)
        row = self._order.get(pos.tensor_id)
        if row is None or pos.rank not in self.patterns[row]:
            raise KeyError(pos)
        return self._group(pos.rank)

    def as_dict(self):
        if self._expanded is None:
            entries = {}
            for rank, (first, last) in self.spans.items():
                group = self._group(rank)
                for row in range(first, last + 1):
                    if rank in self.patterns[row]:
                        entries[TensorComponentPos(self.ids[row], rank)] = group
            self._original = MetadataSnapshot.capture(entries)
            self._expanded = entries
        return self._expanded

    def pristine(self):
        return (
            self._expanded is None
            or (self._original is not None and self._original.matches(self._expanded))
        ) and all(snapshot.matches(group) for group, snapshot in self._groups.values())

    def items(self):
        return self.as_dict().items()

    def values(self):
        return self.as_dict().values()

    def __iter__(self):
        return iter(self.as_dict())

    def __setitem__(self, key, value):
        self.as_dict()[key] = value

    def __delitem__(self, key):
        del self.as_dict()[key]

    def __reversed__(self):
        return reversed(self.as_dict())

    def popitem(self):
        return self.as_dict().popitem()

    def copy(self):
        return self.as_dict().copy()


def rank_entries(layout):
    entries = layout.tensor_entries
    if type(entries) is RankEntries and entries.pristine():
        return entries
    return None


def rank_layout_world(table, layout):
    """Recognize the lossless per-rank recipe, including its original leaders."""
    entries = rank_entries(layout)
    if entries is None or len(layout.file_paths) != len(entries.spans):
        return None
    if any(
        TensorComponentPos(entries.ids[first], rank) not in layout.file_paths
        for rank, (first, _) in entries.spans.items()
    ):
        return None
    if not matches_rows(table, entries):
        return None
    return entries.world


def matches_rows(table, entries, columns=None):
    if tuple(nd.global_tensor_id for nd in table.named_d_tensors) != entries.ids:
        return False
    cache, checked = {}, set()
    for i, nd in enumerate(table.named_d_tensors):
        cols = storage_columns(nd, cache)[0] if columns is None else columns[i]
        pattern = entries.patterns[i]
        key = id(cols), id(pattern)
        if key not in checked:
            if cols.keys() != pattern:
                return False
            checked.add(key)
    return True


def per_rank_layout(table, world_size, container_format, file_of_rank):
    ids = tuple(nd.global_tensor_id for nd in table.named_d_tensors)
    partitions, bounds = {}, {}
    patterns = []
    for row, nd in enumerate(table.named_d_tensors):
        columns, _ = storage_columns(nd, partitions)
        key = id(columns)
        if key not in bounds:
            ranks = frozenset(columns)
            for rank in columns:
                if not 0 <= rank < world_size:
                    raise invalid(
                        "world_size",
                        f"{nd.global_tensor_id}: column {rank} outside world {world_size}",
                    )
            bounds[key] = [ranks, row, row]
        bounds[key][2] = row
        patterns.append(bounds[key][0])

    spans = {}
    for ranks, first, last in bounds.values():
        for rank in ranks:
            lo, hi = spans.get(rank, (first, last))
            spans[rank] = min(lo, first), max(hi, last)
    paths = {}
    for rank in spans:
        path = file_of_rank(rank)
        if path in paths:
            raise invalid("file_paths", f"two ranks map to one path {path}")
        paths[path] = rank
    if spans:
        _validate_label_values(ids)
        if len(set(ids)) != len(ids):
            raise invalid("tensor_ids", "labels must be unique")
    ordered = {rank: spans[rank] for _, rank in sorted(paths.items())}
    leaders = {
        TensorComponentPos(ids[spans[r][0]], r): p for p, r in sorted(paths.items())
    }
    return PhysicalLayoutTable(
        container_format,
        RankEntries(ids, tuple(patterns), ordered, world_size),
        leaders,
    )
