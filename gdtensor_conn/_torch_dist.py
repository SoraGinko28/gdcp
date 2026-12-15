"""Look up collectives on the public, patchable torch.distributed module."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # PyTorch conditionally re-exports these declarations in its public module.
    import torch.distributed.distributed_c10d as dist
else:
    import torch.distributed as dist

__all__ = ["dist"]
