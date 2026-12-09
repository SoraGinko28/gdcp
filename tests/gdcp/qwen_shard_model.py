"""Qwen architecture fixtures and an index oracle obtained from PyTorch."""

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

import torch
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import (
    DTensor,
    Placement,
    Replicate,
    Shard,
    distribute_tensor,
)
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    ParallelStyle,
    RowwiseParallel,
    parallelize_module,
)
from transformers import AutoConfig, AutoModelForCausalLM

from tests.support.gdcp_v2_models import MasterAdamW, fill, local, pattern

CONFIGS = Path(__file__).resolve().parents[1] / "fixtures/qwen-shards"
ROWS = ("self_attn.o_proj", "mlp.down_proj")
COLS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "mlp.up_proj",
    "mlp.gate_proj",
)
WORLDS = {"dp1": 1, "dp3": 3, "dp4": 4, "col": 4, "tp": 4, "hsdp": 8}


def architecture(key, tiny, tied=False):
    directory = CONFIGS / key
    assert (
        hashlib.sha256((directory / "config.json").read_bytes()).hexdigest()
        == json.loads((directory / "provenance.json").read_text())["sha256"]
    )
    config = AutoConfig.from_pretrained(directory, local_files_only=True)
    if tiny:
        ratio = config.num_attention_heads // config.num_key_value_heads
        config.num_key_value_heads = 2
        config.num_attention_heads = ratio * 2
        config.head_dim = 4
        config.hidden_size = config.num_attention_heads * config.head_dim
        config.intermediate_size = config.hidden_size * 2
        config.num_hidden_layers = 2
        config.layer_types = config.layer_types[:2]
        config.vocab_size = 67
        config.max_position_embeddings = 128
    if tied:
        config.tie_word_embeddings = True
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
        model.register_buffer("replica_probe", torch.empty(3))
    model.tie_weights()
    return model


def sharded(key, layout, tiny, *, meta=False, tied=False):
    model = architecture(key, tiny, tied)
    shape, axes = (WORLDS[layout],), ("dp",)
    if layout == "tp":
        shape, axes = (2, 2), ("dp", "tp")
    if layout == "hsdp":
        shape, axes = (2, 2, 2), ("replica", "dp", "tp")
    mesh = init_device_mesh("cpu", shape, mesh_dim_names=axes)
    dp = mesh
    if "tp" in axes:
        dp = mesh["replica", "dp"] if layout == "hsdp" else mesh["dp"]
        for layer in model.model.layers:
            plan: dict[str, ParallelStyle] = {
                **{n: ColwiseParallel() for n in COLS},
                **{n: RowwiseParallel() for n in ROWS},
            }
            parallelize_module(layer, mesh["tp"], plan, src_data_rank=None)

    columns = {
        p for n, p in model.named_parameters() if group_name(n) == "self_attn.o_proj"
    }

    def placement(p):
        return Shard(1) if layout == "col" and p in columns else Shard(0)

    for layer in model.model.layers:
        fully_shard(layer, mesh=dp, shard_placement_fn=placement)
    fully_shard(model, mesh=dp, shard_placement_fn=placement)
    if not meta:
        model.to_empty(device="cpu")
        model.replica_probe.copy_(torch.arange(3))
    assert (
        model.lm_head.weight is model.model.embed_tokens.weight
    ) == model.config.tie_word_embeddings
    return model


def group_name(name):
    return name.rsplit(".", 1)[0].split("layers.")[-1].partition(".")[2]


def check_placements(model, layout):
    counts = {}
    for name, p in model.named_parameters():
        expected = expected_placements(name, layout)
        assert p.placements == expected, (name, expected, p.placements)
        label = repr(expected)
        counts[label] = counts.get(label, 0) + 1
    return counts


@lru_cache(maxsize=48)
def geometry(shape, mesh, placements):
    # Cache by topology and shape, never by a GDCP descriptor. Compact the
    # pattern index after extracting the exact (non-periodic) held intervals.
    index = torch.arange(math.prod(shape), dtype=torch.int64).reshape(shape)
    if mesh is not None:
        index = distribute_tensor(
            index, mesh, placements, src_data_rank=None
        ).to_local()
    index = index.reshape(-1)
    cuts = (index[1:] != index[:-1] + 1).nonzero().flatten().tolist()
    ends = [i + 1 for i in cuts] + [index.numel()]
    runs = tuple(
        (int(index[a]), int(index[b - 1]) + 1)
        for a, b in zip([0, *ends], ends)
        if a < b
    )
    return runs, (index % 257).to(torch.int16)


def coordinates(t):
    mesh, places = (
        (t.device_mesh, t.placements) if isinstance(t, DTensor) else (None, ())
    )
    return geometry(tuple(t.shape), cast(Any, mesh), places)


def values(tensor, table, *, compare=False, key=""):
    _, ids = coordinates(tensor)
    target = local(tensor)
    flat = target.reshape(-1)
    for start in range(0, flat.numel(), 2**20):
        view = flat[start : start + 2**20]
        expected = table[ids[start : start + view.numel()].long()].to(view.dtype)
        if compare:
            assert torch.equal(view.view(torch.uint8), expected.view(torch.uint8)), (
                key,
                start,
                view[:8],
                expected[:8],
            )
        else:
            view.copy_(expected)
    if not compare and not target.is_contiguous():
        target.copy_(flat.reshape(target.shape))


@lru_cache(maxsize=2048)
def reference(name, stepped):
    # The fixture repeats every 257 global indices. Independently step each
    # residue once on an ordinary CPU FP32 AdamW parameter (no DTensor/GDCP).
    master = pattern(name + ".master_param", 257, 0, "cpu") + 2**-19
    # Run the same optimizer on an unsharded parameter. Native fused AdamW
    # rounds some FP32 updates differently from this fp32-master optimizer.
    model = torch.nn.Linear(257, 1, bias=False, dtype=torch.bfloat16)
    p = model.weight
    opt = MasterAdamW(model, 0, 1)
    avg = pattern(name + ".exp_avg", 257, 0, "cpu")
    square = pattern(name + ".exp_avg_sq", 257, 0, "cpu").abs() + 0.25
    flat = pattern(name + ".flat", 257, 0, "cpu")
    grad = pattern(name + ".gradient", 257, 0, "cpu").to(torch.bfloat16).float()
    opt.state[p].update(
        step=torch.tensor(3.0),
        master_param=master.view_as(p),
        exp_avg=avg.view_as(p),
        exp_avg_sq=square.view_as(p),
    )
    if stepped:
        p.grad = grad.bfloat16().view_as(p)
        opt.step()
        flat = flat * 0.5 + grad
    return {
        "weight": master.bfloat16(),
        "master_param": master,
        "exp_avg": avg,
        "exp_avg_sq": square,
        "flat": flat,
        "gradient": grad,
    }


def flat_state(value):
    # Torch requires even shards for view(-1). On uneven plain FSDP ranks
    # the destination requests a 1-D row shard of the same logical field.
    if (
        isinstance(value, DTensor)
        and value.device_mesh.ndim == 1
        and value.shape[0] % value.device_mesh.size()
    ):
        mesh = value.device_mesh
        flat = value.redistribute(mesh, [Replicate()]).flatten()
        assert isinstance(flat, DTensor)
        return flat.redistribute(mesh, [Shard(0)])
    return value.flatten()


class QwenAdamW(MasterAdamW):
    @torch.no_grad()
    def _initialize(self, name, param, poison):
        if not isinstance(param, DTensor):
            super()._initialize(name, param, poison)
            initialize_dense_flat(self, name, param)
            return
        fields = self.state[param]
        fields["step"] = torch.tensor(77.0 if poison else 3.0)
        for field in ("master_param", "exp_avg", "exp_avg_sq"):
            fields[field] = torch.empty_like(param, dtype=torch.float32)
        if isinstance(self, FlatStatsAdamW) and group_name(name) in ROWS:
            fields["flat"] = flat_state(torch.empty_like(param, dtype=torch.float32))
        for field, t in [("weight", param), *fields.items()]:
            initialize_field(field, t, name, poison)


class FlatStatsAdamW(QwenAdamW):
    def _step_parameter(self, param, group, synthetic_step):
        super()._step_parameter(param, group, synthetic_step)
        if "flat" in self.state[param] and param.grad is not None:
            self.state[param]["flat"].mul_(0.5).add_(flat_state(param.grad.float()))


@lru_cache(maxsize=512)
def stock_reference(name, stepped):
    fields = {
        k: v.bfloat16().clone()
        for k, v in reference(name, False).items()
        if k in ("weight", "exp_avg", "exp_avg_sq", "gradient")
    }
    p = torch.nn.Parameter(fields["weight"])
    optimizer = torch.optim.AdamW([p], foreach=False)
    optimizer.state[p].update(
        step=torch.tensor(3.0),
        exp_avg=fields["exp_avg"],
        exp_avg_sq=fields["exp_avg_sq"],
    )
    if stepped:
        p.grad = fields["gradient"]
        optimizer.step()
    return fields


@torch.no_grad()
def stock_optimizer(model, poison):
    optimizer = torch.optim.AdamW(model.named_parameters(), foreach=False)
    for name, p in model.named_parameters():
        initialize_stock_parameter(optimizer, name, p, poison)
    return optimizer


@torch.no_grad()
def verify_training(model, optimizer):
    stock = type(optimizer) is torch.optim.AdamW
    oracle = stock_reference if stock else reference
    assert (
        model.lm_head.weight is model.model.embed_tokens.weight
    ) == model.config.tie_word_embeddings
    (group,) = optimizer.param_groups
    assert (group["lr"], group["betas"], group["eps"], group["weight_decay"]) == (
        (0.001, (0.9, 0.999), 1e-8, 0.01)
        if stock
        else (0.03125, (0.5, 0.75), 0.125, 0.0625)
    )
    for stepped in (False, True):
        for name, p in model.named_parameters():
            verify_training_parameter(optimizer, name, p, stock, oracle, stepped)
        if not stepped:
            optimizer.step()


@lru_cache(maxsize=48)
def axis_intervals(shape, mesh, placements):
    """Project PyTorch-sharded axis coordinates into row-major intervals on meta."""
    import numpy as np

    axes = []
    for dim, n in enumerate(shape):
        proj = axis_placements(dim, placements)
        axes.append(
            distribute_tensor(torch.arange(n), mesh, proj, src_data_rank=None)
            .to_local()
            .numpy()
        )
    rows = axes[0]
    if not len(rows):
        return np.empty((0, 2), dtype=np.int64)
    if len(shape) == 1 or len(axes[1]) == shape[1]:
        cuts = np.where(np.diff(rows) != 1)[0]
        stride = math.prod(shape[1:])
        return (
            np.column_stack(
                (rows[np.r_[0, cuts + 1]], rows[np.r_[cuts, len(rows) - 1]] + 1)
            )
            * stride
        )
    cols = axes[1]
    assert len(cols) > 0 and np.all(np.diff(cols) == 1)
    return np.column_stack((rows * shape[1] + cols[0], rows * shape[1] + cols[-1] + 1))


def verify_meta(model, mapping=None):
    from tests.gdcp.qwen_shard_maps import compute_entry
    import numpy as np
    from gdcp.adapters.fsdp2 import _context, _describe_tensor
    from gdtensor.builder import NamedDTensor
    from gdtensor_conn._geometry import owned_intervals

    ctx = _context()
    total = 0
    for name, p in model.named_parameters():
        actual = owned_intervals(
            NamedDTensor(name, _describe_tensor(name, p, ctx)), "compute", ctx.rank
        )
        expected = axis_intervals(tuple(p.shape), p.device_mesh, p.placements)
        if mapping is not None:
            compute_entry(mapping, "model." + name, p, expected)
        assert np.array_equal(actual, expected), (name, actual[:3], expected[:3])
        elements = int(np.sum(expected[:, 1] - expected[:, 0]))
        assert elements == local(p).numel()
        total += elements
        if len(p.placements) >= 2 and p.placements[-2:] == (Shard(0), Shard(1)):
            verify_flat_meta(name, p, ctx, expected, elements, mapping)

    return total


def expected_placements(name, layout):
    from torch.distributed.tensor.placement_types import _StridedShard

    module = group_name(name)
    expected = (Shard(0),)
    if layout == "col" and module == "self_attn.o_proj":
        expected = (Shard(1),)
    elif layout in ("tp", "hsdp"):
        if module in ROWS:
            expected = (Shard(0), Shard(1))
        elif module in COLS:
            expected = (_StridedShard(0, split_factor=2), Shard(0))
        if layout == "hsdp":
            expected = (Replicate(), *expected)
    return expected


def initialize_dense_flat(optimizer, name, param):
    if not isinstance(optimizer, FlatStatsAdamW) or group_name(name) not in ROWS:
        return
    flat = torch.empty_like(param, dtype=torch.float32).flatten()
    fill(flat, name + ".flat", 0, 1)
    optimizer.state[param]["flat"] = flat


def initialize_field(field, t, name, poison):
    if field == "step":
        return
    if poison:
        local(t).fill_(77)
    else:
        values(t, reference(name, False)[field])


def initialize_stock_parameter(optimizer, name, p, poison):
    fields = optimizer.state[p]
    fields.update(
        step=torch.tensor(77.0 if poison else 3.0),
        exp_avg=torch.empty_like(p),
        exp_avg_sq=torch.empty_like(p),
    )
    for field, value in (
        ("weight", p),
        ("exp_avg", fields["exp_avg"]),
        ("exp_avg_sq", fields["exp_avg_sq"]),
    ):
        if poison:
            local(value).fill_(77)
        else:
            values(value, stock_reference(name, False)[field])


def verify_training_parameter(optimizer, name, p, stock, oracle, stepped):
    fields = optimizer.state[p]
    names = {"step", "exp_avg", "exp_avg_sq"}
    if not stock:
        names.add("master_param")
    if isinstance(optimizer, FlatStatsAdamW) and group_name(name) in ROWS:
        names.add("flat")
    assert fields.keys() == names, (name, fields.keys(), names)
    assert fields["step"].shape == () and fields["step"].dtype == torch.float32
    assert fields["step"].item() == 3 + int(stepped)
    for field, t in [("weight", p), *fields.items()]:
        if field == "step":
            continue
        expected_shape = (p.numel(),) if field == "flat" else p.shape
        assert (
            t.shape == expected_shape and t.dtype == oracle(name, stepped)[field].dtype
        ), (name, field, t.shape, t.dtype)
        values(
            t,
            oracle(name, stepped)[field],
            compare=True,
            key=(name, field, stepped),
        )
    if not stepped:
        p.grad = torch.empty_like(p)
        values(p.grad, oracle(name, False)["gradient"])


def axis_placements(dim, placements):
    from torch.distributed.tensor.placement_types import _StridedShard

    proj: list[Placement] = []
    for p in placements:
        if isinstance(p, Replicate) or p.dim != dim:
            proj.append(Replicate())
        elif isinstance(p, _StridedShard):
            proj.append(_StridedShard(0, split_factor=p.split_factor))
        else:
            proj.append(Shard(0))
    return proj


def verify_flat_meta(name, p, ctx, expected, elements, mapping):
    from tests.gdcp.qwen_shard_maps import compute_entry
    import numpy as np
    from gdcp.adapters.fsdp2 import _describe_tensor
    from gdtensor.builder import NamedDTensor
    from gdtensor_conn._geometry import owned_intervals

    # Flatten preserves these same row-major indices in one dimension.
    flat = torch.empty_like(p, dtype=torch.float32).flatten()
    field = f"optimizer.state.{name}.flat"
    actual_flat = owned_intervals(
        NamedDTensor(field, _describe_tensor(field, flat, ctx)),
        "compute",
        ctx.rank,
    )
    assert np.array_equal(actual_flat, expected), (
        field,
        actual_flat[:3],
        expected[:3],
    )
    assert local(flat).numel() == elements
    if mapping is not None:
        compute_entry(mapping, field, flat, expected)
