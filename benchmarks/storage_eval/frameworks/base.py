"""Outer benchmark interface shared by checkpoint framework integrations."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class Capabilities:
    formats: tuple[str, ...]
    meta_device: bool = True
    tensor_parallel: bool = True
    pipeline_parallel: bool = False
    expert_parallel: bool = False
    implemented: bool = True


@dataclass(frozen=True)
class TopologySpec:
    framework: str
    dp_replicate: int
    dp_shard: int
    tp: int
    pp: int = 1
    ep: int = 1
    tp_style: str | None = None
    placement_policy: str = "default"

    @property
    def world_size(self):
        return self.dp_replicate * self.dp_shard * self.tp * self.pp * self.ep


def topology_for(framework, parallel):
    return TopologySpec(
        framework,
        parallel.dp_replicate,
        parallel.dp_shard,
        parallel.tp,
        tp_style=parallel.tp_style,
        placement_policy=parallel.placement_policy,
    )


@dataclass
class BuiltState:
    model: Any
    optimizer: Any
    checkpoint_state: dict
    topology: TopologySpec


class FrameworkDriver(Protocol):
    capabilities: Capabilities

    def validate_topology(self, topology: TopologySpec, world_size: int) -> None: ...
    def build(
        self, *, model_spec, parallel_spec, device, state, extra_state=None
    ) -> BuiltState: ...
    def tensors(self, built: BuiltState) -> dict: ...
    def apply_cpu_pattern(
        self, built: BuiltState, rank, world, pattern, *, check=False
    ): ...
    def save(
        self,
        path: Path,
        built: BuiltState,
        *,
        checkpoint_format,
        max_shard_size=None,
        **kwargs,
    ): ...
    def load(self, path: Path, built: BuiltState, **kwargs): ...
    def profiler_patch_specs(self) -> tuple: ...
