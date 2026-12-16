"""Shallow mutation checks for the mutable payload-index inputs."""

from dataclasses import fields, is_dataclass
from functools import lru_cache
from itertools import chain
from operator import attrgetter, is_

from ..tag import Box
from .dtensor import NaiveDTensor


class _UntrackedMetadata(Exception):
    pass


@lru_cache(maxsize=None)
def _field_values(cls):
    if cls is NaiveDTensor:
        # The planner uses geometry independently of the live tensor binding.
        return attrgetter("global_tensor_meta", "placements", "mesh")
    names = tuple(field.name for field in fields(cls))
    if not names:
        return lambda obj: ()
    getter = attrgetter(*names)
    if len(names) == 1:
        return lambda obj: (getter(obj),)
    return getter


class MetadataSnapshot:
    """Check each shared node once using shallow identity comparisons.

    Containers are compared in iteration order. Their children are checked
    independently, including mutable dictionary keys and the payloads of
    scalar tags. Unknown objects make the input uncacheable.
    """

    def __init__(self, *roots):
        from .layout import TensorComponentPos

        self.roots = roots
        self._positions = []
        self._deferred = []
        self._seen = set()
        self._lists = []
        self._dicts = []
        self._products = {}
        self._tags = {}
        todo = list(roots)
        while todo:
            obj = todo.pop()
            # Millions of position keys have only immutable scalar children.
            # Save their fields directly without a visited-set entry per key.
            if (
                type(obj) is TensorComponentPos
                and type(obj.tensor_id) is str
                and type(obj.rank) is int
            ):
                self._positions.extend((obj, obj.tensor_id, obj.rank))
            else:
                todo.extend(self._remember(obj))
        self._seen.clear()

    def _remember(self, obj):
        key = id(obj)
        if key in self._seen:
            return ()
        self._seen.add(key)
        cls = type(obj)
        if cls in (str, int, bool, bytes, float, type(None)):
            return ()
        if cls is tuple:
            return obj
        if cls is list:
            self._lists.extend((obj, len(obj)))
            self._lists.extend(obj)
            return obj
        if cls is dict:
            values = tuple(chain.from_iterable(obj.items()))
            self._dicts.extend((obj, len(obj)))
            self._dicts.extend(values)
            return values
        if isinstance(obj, Box) and cls.__module__ == "gdtensor.tag":
            self._tags.setdefault(cls, []).extend((obj, obj.value))
            return (obj.value,)
        if cls.__module__.startswith("gdtensor.internal.") and is_dataclass(cls):
            getter = _field_values(cls)
            values = getter(obj)
            nodes = self._products.setdefault(cls, [])
            nodes.append(obj)
            nodes.extend(values)
            return values
        from ._per_rank import RankEntries

        if cls is RankEntries:
            if obj.pristine():
                self._deferred.append(obj)
                return ()
            return (obj.as_dict(),)
        raise _UntrackedMetadata

    @classmethod
    def capture(cls, *roots):
        from ._native import bind_core_types

        cpp = bind_core_types()
        # RankEntries tracks deferred mutable groups without expanding them.
        if cpp is not None and all(
            type(getattr(root, "tensor_entries", None)) in (dict, type(None))
            for root in roots
        ):
            snapshot = cpp.capture_snapshot(*roots)
            if snapshot is not None:
                return snapshot
        try:
            return cls(*roots)
        except (_UntrackedMetadata, AttributeError):
            return None

    def matches(self, *roots):
        try:
            return self._matches(roots)
        except AttributeError:
            return False

    def _matches(self, roots):
        return (
            len(roots) == len(self.roots)
            and all(map(is_, self.roots, roots))
            and _containers_match(self._lists, False)
            and _containers_match(self._dicts, True)
            and _positions_match(self._positions)
            and all(entries.pristine() for entries in self._deferred)
            and all(
                _products_match(cls, nodes) for cls, nodes in self._products.items()
            )
            and all(_tags_match(cls, nodes) for cls, nodes in self._tags.items())
        )


# Each flat sequence holds strong references. After checking a node's length
# or exact class, consume exactly its children from the same iterator.
def _containers_match(nodes, mapping):
    saved = iter(nodes)
    for obj in saved:
        if len(obj) != next(saved):
            return False
        values = chain.from_iterable(obj.items()) if mapping else obj
        if not all(map(is_, values, saved)):
            return False
    return True


def _positions_match(nodes):
    from .layout import TensorComponentPos

    saved = iter(nodes)
    for pos in saved:
        if (
            type(pos) is not TensorComponentPos
            or pos.tensor_id is not next(saved)
            or pos.rank is not next(saved)
        ):
            return False
    return True


def _products_match(cls, nodes):
    get = _field_values(cls)
    saved = iter(nodes)
    return all(type(obj) is cls and all(map(is_, get(obj), saved)) for obj in saved)


def _tags_match(cls, nodes):
    saved = iter(nodes)
    return all(type(obj) is cls and obj.value is next(saved) for obj in saved)
