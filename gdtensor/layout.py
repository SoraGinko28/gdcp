"""Storage layout preparation for file backends."""

from . import Result
from .internal.dtensor import DTensorTable
from .internal.layout import (
    FilePayload,
    PayloadIndex,
    PhysicalLayoutTable,
    SlotPayload,
)
from .internal.layout import prepare_storage_layout as _prepare_storage_layout
from .internal._per_rank import per_rank_layout, rank_layout_world
from .internal.result import catch

__all__ = [
    "per_rank_layout",
    "rank_layout_world",
    "FilePayload",
    "PayloadIndex",
    "SlotPayload",
    "prepare_storage_layout",
]


@catch
def prepare_storage_layout(
    table: DTensorTable, layout: PhysicalLayoutTable
) -> Result[PayloadIndex]:
    """Build file offsets and a mutation snapshot for this table and layout.

    Treat the returned index as read-only. Expose it on the storage accessor
    as ``prepared_storage_layout`` to share it with rank planning. The planner
    verifies the metadata before each reuse.
    """
    return _prepare_storage_layout(table, layout, require_complete=True)
