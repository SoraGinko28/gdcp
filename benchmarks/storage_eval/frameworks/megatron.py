"""Reserved integration point for the Megatron checkpoint driver."""

from benchmarks.storage_eval.frameworks.base import Capabilities, TopologySpec


def _pending(*args, **kwargs):
    raise NotImplementedError("MegatronCheckpointer integration is not yet implemented")


class MegatronDriver:
    capabilities = Capabilities(
        ("safetensors", "dcp", "hf"),
        pipeline_parallel=True,
        expert_parallel=True,
        implemented=False,
    )

    def validate_topology(self, topology: TopologySpec, world_size: int):
        dimensions = (
            topology.dp_replicate,
            topology.dp_shard,
            topology.tp,
            topology.pp,
            topology.ep,
        )
        if min(dimensions) < 1 or topology.world_size != world_size:
            raise ValueError(
                "Megatron dp/tp/pp/ep dimensions must be positive and match world size"
            )

    build = tensors = apply_cpu_pattern = save = load = _pending

    def profiler_patch_specs(self):
        return ()
