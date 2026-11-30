"""FSDP2 model fixture and checkpoint driver."""

from typing import Any

import torch
import torch.distributed as _dist

dist: Any = _dist
from gdcp import FSDP2Checkpointer
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    RowwiseParallel,
    parallelize_module,
)

from benchmarks.storage_eval.frameworks import _gdcp_private
from benchmarks.storage_eval.frameworks.base import (
    BuiltState,
    Capabilities,
    topology_for,
)
from benchmarks.storage_eval.models import load_model_config
from benchmarks.storage_eval.patterns import fill_prng
from benchmarks.storage_eval.meta_io import pattern_blocks
from benchmarks.storage_eval.model_builder import DTYPES, model_from_config


def _tp_plan(model: torch.nn.Module, tp_size: int, style: str) -> dict:
    """Build a safe PyTorch TP plan skipping tied weights and non-divisible dims."""
    aliases: dict[int, list[str]] = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        aliases.setdefault(id(parameter), []).append(name)
    tied = {name for names in aliases.values() if len(names) > 1 for name in names}
    plan: dict[str, Any] = {}
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if f"{name}.weight" in tied:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if style == "rowwise":
            use_rowwise = True
        elif style == "mixed":
            use_rowwise = leaf in ("o_proj", "down_proj")
        else:
            use_rowwise = False
        if use_rowwise:
            if module.in_features % tp_size == 0:
                plan[name] = RowwiseParallel()
        else:
            if module.out_features % tp_size == 0:
                plan[name] = ColwiseParallel()
    return plan


def _placement_fn(model: torch.nn.Module, policy: str, dp_shard: int):
    if policy == "default":
        return None
    if policy == "shard1":

        def placement(parameter):
            if parameter.ndim > 1 and parameter.shape[1] % dp_shard == 0:
                return Shard(1)
            return None

        return placement
    if policy == "mixed-o-proj":
        o_proj_ids = {
            id(param)
            for name, param in model.named_parameters()
            if name.endswith("o_proj.weight")
        }

        def placement(parameter):
            if (
                id(parameter) in o_proj_ids
                and parameter.ndim > 1
                and parameter.shape[1] % dp_shard == 0
            ):
                return Shard(1)
            return None

        return placement
    raise ValueError(f"Unknown placement policy: {policy!r}")


def _build_model(model_spec, pspec, device, state):
    """Build only local real storage; all mesh metadata is created on CPU.

    TP uses PyTorch's column/row parallel parameter transformations before FSDP2.
    A checkpoint fixture performs no forward, backward, or optimizer step.
    """
    configuration = load_model_config(model_spec)
    world = pspec.world_size

    with torch.device("meta"):
        model = model_from_config(configuration, DTYPES[model_spec.dtype])
    model.eval()

    mesh = DeviceMesh(
        "cpu",
        torch.arange(world).reshape(pspec.mesh_shape),
        mesh_dim_names=pspec.mesh_dim_names,
    )
    if pspec.tp > 1:
        plan = _tp_plan(model, pspec.tp, pspec.tp_style or "colwise")
        if plan:
            parallelize_module(model, mesh["tp"], plan)
        dp_mesh = mesh["replica", "dp"] if pspec.dp_replicate > 1 else mesh["dp"]
    else:
        dp_mesh = mesh

    placement = _placement_fn(model, pspec.placement_policy, pspec.dp_shard)
    fully_shard(model, mesh=dp_mesh, shard_placement_fn=placement)

    if device == "cpu":
        model.to_empty(device="cpu")
    optimizer = None
    if state != "model":
        optimizer = (
            torch.optim.AdamW(model.parameters(), lr=0.001)
            if state in ("adamw", "adamw-master")
            else torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
        )
        for parameter in model.parameters():
            if state == "adamw":
                optimizer.state[parameter] = {
                    "step": torch.tensor(7.0, device="cpu"),
                    "exp_avg": torch.empty_like(parameter, dtype=torch.float32),
                    "exp_avg_sq": torch.empty_like(parameter, dtype=torch.float32),
                }
            elif state == "adamw-master":
                optimizer.state[parameter] = {
                    "step": torch.tensor(7.0, device="cpu"),
                    "master_param": torch.empty_like(parameter, dtype=torch.float32),
                    "exp_avg": torch.empty_like(parameter, dtype=torch.float32),
                    "exp_avg_sq": torch.empty_like(parameter, dtype=torch.float32),
                }
            else:
                value = torch.empty_like(parameter)
                optimizer.state[parameter] = {
                    "momentum_buffer": value.flatten() if state == "flat" else value
                }
    return model, optimizer


def checkpoint_state(model, optimizer, *, extra_state=None):
    state = {"model": model}
    if optimizer is not None:
        state["optimizer"] = optimizer
    if extra_state is not None:
        state["extra_state"] = extra_state
    return state


def real_pattern(tensors, component, rank, world, pattern, *, check=False):
    """Use the independent sharding pattern oracle in every owned global byte run."""
    request = _gdcp_private.component_request(component, tensors, rank, world)
    scratch = bytearray(8 << 20) if pattern == "prng" and check else None
    for key, tensor in tensors.items():
        local = tensor.to_local() if isinstance(tensor, DTensor) else tensor
        if local.ndim == 0:
            continue
        flat = local.detach().reshape(-1)
        width = local.element_size()
        for start, end in request.ownership[key]:
            offset = request.local_offset(key, start, end - start) // width
            count = (end - start) // width
            if pattern == "prng":
                actual = flat[offset : offset + count].view(torch.uint8).numpy()
                if check:
                    assert scratch is not None
                    with (
                        memoryview(scratch) as buffer,
                        memoryview(actual) as actual_view,
                    ):
                        for relative in range(0, len(actual), len(buffer)):
                            length = min(len(buffer), len(actual) - relative)
                            expected = buffer[:length]
                            fill_prng(expected, key, start + relative)
                            if actual_view[relative : relative + length] != expected:
                                raise ValueError(
                                    f"pattern mismatch: {key} at {start + relative}"
                                )
                else:
                    fill_prng(actual, key, start)
                continue
            if pattern == "zero":
                actual = flat[offset : offset + count]
                if check:
                    if torch.count_nonzero(actual).item():
                        raise ValueError(f"nonzero checkpoint value: {key}")
                else:
                    actual.zero_()
                continue
            for base, values in pattern_blocks(
                (count,),
                (start // width,),
                (tensor.numel(),),
                key,
                tensor.dtype,
                mode=pattern,
            ):
                actual = flat[offset + base : offset + base + values.numel()]
                if check:
                    if not torch.equal(actual, values):
                        raise ValueError(
                            f"pattern mismatch: {key} at {start + base * width}"
                        )
                else:
                    actual.copy_(values)


def state_tensors(model, optimizer):
    return _gdcp_private.state_tensors(
        model,
        optimizer,
        checkpoint_state(model, optimizer),
        dist.get_rank(),
        dist.get_world_size(),
    )


class FSDP2Driver:
    capabilities = Capabilities(("safetensors", "dcp", "hf"))

    def validate_topology(self, topology, world_size):
        if topology.pp != 1 or topology.ep != 1 or topology.world_size != world_size:
            raise ValueError("FSDP2 requires pp=ep=1 and dp × tp matching world size")

    def build(self, *, model_spec, parallel_spec, device, state, extra_state=None):
        topology = topology_for("fsdp2", parallel_spec)
        self.validate_topology(topology, parallel_spec.world_size)
        model, optimizer = _build_model(model_spec, parallel_spec, device, state)
        return BuiltState(
            model,
            optimizer,
            checkpoint_state(model, optimizer, extra_state=extra_state),
            topology,
        )

    def tensors(self, built):
        return _gdcp_private.state_tensors(
            built.model,
            built.optimizer,
            built.checkpoint_state,
            dist.get_rank(),
            dist.get_world_size(),
        )

    def apply_cpu_pattern(self, built, rank, world, pattern, *, check=False):
        for component, tensors in self.tensors(built).items():
            real_pattern(tensors, component, rank, world, pattern, check=check)

    def save(self, path, built, *, checkpoint_format, max_shard_size=None, **kwargs):
        if max_shard_size is not None:
            kwargs["max_shard_size"] = max_shard_size
        return FSDP2Checkpointer.save(
            path, built.checkpoint_state, checkpoint_format=checkpoint_format, **kwargs
        )

    def load(self, path, built, **kwargs):
        return FSDP2Checkpointer.load(path, built.checkpoint_state, **kwargs)

    def profiler_patch_specs(self):
        from importlib.util import find_spec

        # Keep runtime hook probes optional when _torch_runtime is absent.
        if find_spec("gdcp.adapters._torch_runtime"):
            module = "gdcp.adapters._torch_runtime"
            return (
                (module, "build_component", "mapping", "mapping", True),
                (
                    module,
                    "_select_submesh_writers",
                    "rank-agreement-digests",
                    None,
                    True,
                ),
                (module, "_verify_replicas", "rank-agreement-digests", None, True),
                (module, "_finish", "publish-finish", None, True),
            )
        module = "gdcp.adapters.fsdp2"
        return (
            (module, "_component", "mapping", "mapping", False),
            (module, "_select_submesh_writers", "rank-agreement-digests", None, False),
            (
                module,
                "_verify_optimizer_replicas",
                "rank-agreement-digests",
                None,
                False,
            ),
            (module, "_finish", "publish-finish", None, False),
        )
