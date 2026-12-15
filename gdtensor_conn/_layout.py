"""File offsets shared with the rank planner."""

from gdtensor.builder import Err
from gdtensor.layout import (
    FilePayload,
    PayloadIndex,
    SlotPayload,
    prepare_storage_layout,
)

from ._result import Fail

__all__ = [
    "FilePayload",
    "PayloadIndex",
    "SlotPayload",
    "build_payload_index",
    "pos_key",
]


def pos_key(pos):
    return pos.tensor_id, pos.rank


def build_payload_index(table, layout) -> PayloadIndex:
    result = prepare_storage_layout(table, layout)
    if type(result) is Err:
        raise Fail(result.value)
    return result.value
