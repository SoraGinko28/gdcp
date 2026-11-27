"""Framework-neutral GDTensor checkpoints with FSDP2 and Megatron facades."""

from .access import DataAccessorRequest
from .checkpointer import FSDP2Checkpointer, MegatronCheckpointer
from .core import inspect, load, save


def save_hf(
    path,
    model_or_state,
    dtype="fp32",
    max_shard_size=None,
    *,
    allow_divergent_model_replicas=False,
):
    """Export HF weights; fp32 exports master weights when optimizer is supplied.

    Set ``allow_divergent_model_replicas=True`` to save one rank's copy of each
    plain model tensor without checking that its replicas agree.
    """
    from .adapters.hf import save_hf as implementation

    return implementation(
        path,
        model_or_state,
        dtype=dtype,
        max_shard_size=max_shard_size,
        allow_divergent_model_replicas=allow_divergent_model_replicas,
    )


def load_hf(path, model_or_state, **kwargs):
    """Load single-file or indexed HF weights directly into local tensor shards."""
    from .adapters.hf import load_hf as implementation

    return implementation(path, model_or_state, **kwargs)


__all__ = [
    "DataAccessorRequest",
    "FSDP2Checkpointer",
    "MegatronCheckpointer",
    "inspect",
    "load",
    "save",
    "save_hf",
    "load_hf",
]
