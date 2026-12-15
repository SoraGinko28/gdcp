"""Read-only payload views. Only the current slot needs a Python object."""

from array import array
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from weakref import WeakValueDictionary

import numpy as np

from .layout import FilePayload, PayloadIndex, SlotPayload, TensorComponentPos
from .result import invalid


class _ByTensor(Mapping):
    def __init__(self, slots):
        self.slots = slots

    def __len__(self):
        return len(self.slots.first)

    def __iter__(self):
        return iter(self.slots.first)

    def __getitem__(self, name):
        row = self.slots.first[name]
        return [
            TensorComponentPos(name, rank)
            for rank in self.slots.columns[row]
            if self.slots.contains(row, rank)
        ]


class _SlotFactory:
    """File sequences retain the data they need without cycling back to the index."""

    def __init__(self, ids, columns, itemsizes):
        self.ids = ids
        self.columns = columns
        self.itemsizes = itemsizes
        self._live = WeakValueDictionary()

    def __call__(self, row, rank, offset):
        # Preserve identity while a caller holds the public mutable view.
        key = row, rank
        slot = self._live.get(key)
        if slot is not None:
            return slot
        owned = self.columns[row][rank]
        size = self.itemsizes[row]
        slot = self._live[key] = SlotPayload(
            TensorComponentPos(self.ids[row], rank),
            row,
            owned.box,
            owned.runs,
            size,
            offset,
            size * owned.numel,
        )
        return slot


class _Slots(Mapping):
    def __init__(self, ids, columns, itemsizes):
        self.ids = ids
        self.order = dict(zip(ids, range(len(ids))))
        self.columns = columns
        self.itemsizes = itemsizes
        self.first = {}
        self.count = 0
        self.sequences = {}
        self.slot = _SlotFactory(ids, columns, itemsizes)

    def __len__(self):
        return self.count

    def __iter__(self):
        for sequence in self.sequences.values():
            for slot in sequence:
                yield slot.pos

    def __getitem__(self, pos):
        if type(pos) is not TensorComponentPos:
            raise KeyError(pos)
        row = self.order.get(pos.tensor_id)
        if row is None or pos.rank not in self.columns[row]:
            raise KeyError(pos)
        return self.lookup(row, pos.rank)

    def by_tensor(self):
        return _ByTensor(self)


class _FileSlots(Sequence):
    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self.at(k) for k in range(*i.indices(len(self)))]
        return self.at(i)

    def __eq__(self, other):
        return (
            isinstance(other, Sequence)
            and len(self) == len(other)
            and all(a == b for a, b in zip(self, other))
        )


class _Column(_FileSlots):
    """A shared dense prefix plus this writer's sparse single-owner rows."""

    def __init__(self, slots, rank, prefix, rows, offsets):
        self.slot = slots.slot
        self.rank = rank
        self.prefix = prefix
        self.sparse = rows
        self.offsets = offsets
        self._rows = None
        self._single_offsets = None

    def records(self):
        """Sequential row geometry and byte bounds, without position lookups."""
        columns = self.slot.columns
        sizes = self.slot.itemsizes
        live = self.slot._live
        begin = 0
        for i in self.rows:
            row = int(i)
            owned = columns[row][self.rank]
            end = begin + owned.numel * sizes[row]
            slot = live.get((row, self.rank)) if live else None
            yield row, owned.box if slot is None else slot.box, begin, end
            begin = end

    def singleton_at(self, start):
        # An exact replica read should never instantiate a peer file's starts.
        if self._single_offsets is None:
            self._single_offsets = {
                int(self.prefix[row]) + delta: row
                for row, delta in zip(self.sparse, self.offsets)
            }
        row = self._single_offsets.get(start)
        return None if row is None else self.slot(row, self.rank, start)

    @property
    def rows(self):
        if self._rows is None:
            active = self.prefix[1:] != self.prefix[:-1]
            if self.sparse:
                active[self.sparse] = True
            self._rows = np.flatnonzero(active)
        return self._rows

    def __len__(self):
        return len(self.rows)

    def offset(self, row):
        return int(self.prefix[row]) + self.offsets[bisect_left(self.sparse, row)]

    def starts(self):
        return [self.offset(int(row)) for row in self.rows]

    def at(self, i):
        row = int(self.rows[i])
        return self.slot(row, self.rank, self.offset(row))


class RankSlots(_Slots):
    """Factor repeated byte distributions independently of row geometry.

    Identically sized shard columns share their prefix. A rotated replica only
    adds one sparse event, so even reading every replica requires no peer scans.
    """

    def __init__(self, ids, columns, itemsizes, paths):
        super().__init__(ids, columns, itemsizes)
        self.paths = paths
        self.count = sum(map(len, columns))
        sparse = {rank: ([], [0]) for rank in paths}
        groups, sizes = {}, [None]
        codes = np.zeros(len(ids), dtype=np.intp)
        first = {rank: [] for rank in paths}
        priority = {rank: i for i, rank in enumerate(paths)}
        for i, (cols, size) in enumerate(zip(columns, itemsizes)):
            if not cols:
                continue
            if len(cols) == 1:
                rank = next(iter(cols))
                rows, offsets = sparse[rank]
                rows.append(i)
                offsets.append(offsets[-1] + cols[rank].numel * size)
            else:
                key = id(cols), size
                if key not in groups:
                    groups[key] = len(sizes), min(cols, key=priority.get)
                    sizes.append({r: own.numel * size for r, own in cols.items()})
                codes[i], rank = groups[key]
            first[rank].append(i)
        prefixes = {}
        for rank, path in paths.items():
            self.first.update((ids[i], i) for i in first[rank])
            profile = (0, *(values.get(rank, 0) for values in sizes[1:]))
            if profile not in prefixes:
                prefix = np.zeros(len(ids) + 1, dtype=np.int64)
                np.cumsum(np.asarray(profile, dtype=np.int64)[codes], out=prefix[1:])
                if prefix[-1] < 0 or np.any(prefix[1:] < prefix[:-1]):
                    raise invalid(
                        "file_paths", "file payload exceeds signed 64-bit offsets"
                    )
                prefixes[profile] = prefix
            self.sequences[path] = _Column(self, rank, prefixes[profile], *sparse[rank])

    def contains(self, row, rank):
        return rank in self.columns[row]

    def lookup(self, row, rank):
        path = self.paths[rank]
        return path, self.slot(row, rank, self.sequences[path].offset(row))


def rank_index(entries, layout, columns, itemsizes, disjoint):
    paths = {}
    for leader, path in sorted(layout.file_paths.items(), key=lambda pair: pair[1]):
        span = entries.spans.get(leader.rank)
        if span is None or leader.tensor_id != entries.ids[span[0]]:
            raise invalid("file_paths", f"file_paths key {leader} is not the leader")
        if leader.rank in paths:
            raise invalid("file_paths", "duplicate file leader")
        paths[leader.rank] = path
    if paths.keys() != entries.spans.keys():
        raise invalid("file_paths", "physical list has no file path")
    if len(set(paths.values())) != len(paths):
        raise invalid("file_paths", "two lists map to one path")
    slots = RankSlots(entries.ids, columns, itemsizes, paths)
    files = {}
    for rank, path in paths.items():
        leader = TensorComponentPos(entries.ids[entries.spans[rank][0]], rank)
        seq = slots.sequences[path]
        files[path] = FilePayload(path, leader, seq, seq.offset(len(entries.ids)))
    return PayloadIndex(files, slots, disjoint)


class _PackedFile(_FileSlots):
    def __init__(self, slots):
        self.slot = slots.slot
        self.rows = array("I")
        self.ranks = array("I")
        self.offsets = array("Q")

    def __len__(self):
        return len(self.rows)

    def starts(self):
        return self.offsets.tolist()

    def at(self, i):
        return self.slot(self.rows[i], self.ranks[i], self.offsets[i])


class PackedSlots(_Slots):
    """Arbitrary files use row/rank/offset columns and a compact reverse map."""

    def __init__(self, ids, columns, itemsizes):
        super().__init__(ids, columns, itemsizes)
        self.paths = []
        self.base = []
        self.indices = {}
        total = 0
        for cols in columns:
            self.base.append(total)
            total += len(cols)
            if id(cols) not in self.indices:
                self.indices[id(cols)] = {rank: j for j, rank in enumerate(cols)}
        self.locations = np.full((total, 2), -1, dtype=np.int32)

    def begin(self, path):
        self.paths.append(path)
        self.sequences[path] = _PackedFile(self)
        return self.sequences[path]

    def location(self, row, rank):
        return self.base[row] + self.indices[id(self.columns[row])][rank]

    def add(self, row, rank, offset):
        loc = self.location(row, rank)
        if self.locations[loc, 0] != -1:
            raise invalid(
                "tensor_entries",
                f"nonempty slot {(self.ids[row], rank)} is covered twice",
            )
        seq = self.sequences[self.paths[-1]]
        self.locations[loc] = len(self.paths) - 1, len(seq)
        seq.rows.append(row)
        seq.ranks.append(rank)
        seq.offsets.append(offset)
        self.first.setdefault(self.ids[row], row)
        self.count += 1

    def contains(self, row, rank):
        return self.locations[self.location(row, rank), 0] >= 0

    def lookup(self, row, rank):
        file, i = self.locations[self.location(row, rank)]
        if file < 0:
            raise KeyError(TensorComponentPos(self.ids[row], rank))
        path = self.paths[file]
        return path, self.sequences[path][int(i)]
