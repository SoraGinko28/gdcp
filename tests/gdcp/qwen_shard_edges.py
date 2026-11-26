"""Qwen negative inputs and the two section-six boundary probes."""

import shutil
from pathlib import Path
from typing import Any

import torch
from torch.distributed import barrier, all_gather_object, get_rank, get_world_size
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Partial, Replicate, _StridedShard
from torch.distributed.tensor.parallel import ColwiseParallel, parallelize_module

from gdcp import FSDP2Checkpointer
from tests.gdcp.qwen_shard_model import architecture, local, sharded
from tests.support.gdcp_v2_models import pattern


def rejected(root, key, fmt, tiny):
    # Keep invalid inputs on the real FSDP2 model. No initialized training
    # state is required to exercise rejection during descriptor construction.
    model = sharded(key, "dp4", tiny)
    state = {"model": model}
    p = next(model.parameters())
    mesh = p.device_mesh
    four = init_device_mesh("cpu", (1, 1, 1, get_world_size()))
    cases = {
        "partial": (
            DTensor.from_local(torch.ones(1), mesh, [Partial()]),
            "unsupported placement",
        ),
        "four_axes": (
            DTensor.from_local(torch.ones(1), four, [Replicate()] * 4),
            "one to three axes",
        ),
        "float8": (torch.empty(1, dtype=torch.float8_e4m3fn), "unsupported real dtype"),
        "complex": (torch.ones(1, dtype=torch.complex64), "unsupported real dtype"),
        "nested": (None, "nested optimizer state"),
    }
    errors = {}
    for name, (invalid, reason) in cases.items():
        if invalid is None:
            opt = torch.optim.AdamW(model.parameters())
            opt.state[p]["nested"] = {"x": torch.ones(1)}
            state["optimizer"] = opt
        else:
            model.register_buffer("invalid", invalid)
        path = root / f"rejected-{key}-{fmt}-{name}"
        try:
            FSDP2Checkpointer.save(path, state, checkpoint_format=fmt)
        except (ValueError, NotImplementedError, RuntimeError) as exc:
            assert reason in str(exc), (name, str(exc))
            errors[name] = str(exc)
        else:
            raise AssertionError(f"accepted {name}")
        assert not path.exists(), name
        if invalid is not None:
            delattr(model, "invalid")
    return {"rejections": errors}


def plain(root, key, fmt, tiny):
    # Extract a real architectural module and checkpoint a divergent plain
    # buffer next to its sharded weight. Each rank can identify its own copy.
    layer = (
        architecture(key, tiny).model.layers[0].input_layernorm.to_empty(device="cpu")
    )
    layer.weight.data.fill_(1)
    layer.register_buffer("local_only", torch.full((2,), get_rank(), dtype=torch.int32))
    fully_shard(layer, mesh=init_device_mesh("cpu", (get_world_size(),)))
    path = root / f"plain-{key}-{fmt}"
    try:
        FSDP2Checkpointer.save(path, {"model": layer}, checkpoint_format=fmt)
    except ValueError as exc:
        assert "local_only: plain model tensor differs across ranks" in str(exc)
    else:
        raise AssertionError("accepted divergent plain buffer")
    assert not path.exists()
    FSDP2Checkpointer.save(
        path,
        {"model": layer},
        checkpoint_format=fmt,
        allow_divergent_model_replicas=True,
    )
    layer.local_only.fill_(-1)
    FSDP2Checkpointer.load(path, {"model": layer})

    actual = [None] * get_world_size()
    all_gather_object(actual, layer.local_only.tolist())
    assert all(v == actual[0] for v in actual) and actual[0] in [
        [r, r] for r in range(get_world_size())
    ], actual
    cleanup(path)
    return {
        "input": [[r, r] for r in range(get_world_size())],
        "restored": actual,
        "default_rejected": True,
        "matches_rank_input": False,
    }


def qkv(key, tiny):
    attn = architecture(key, tiny).model.layers[0].self_attn
    pieces = []
    for field in ("q_proj", "k_proj", "v_proj"):
        layer = getattr(attn, field).to_empty(device="cpu")
        layer.weight.data.copy_(
            pattern(field, layer.weight.numel(), 0, "cpu").reshape_as(layer.weight)
        )
        pieces.append(layer.weight.detach())
    return torch.cat(pieces, dim=0), [p.size(0) for p in pieces]


@torch.no_grad()
def fused(root, key, fmt, tiny, mode):
    dense, rows = qkv(key, tiny)
    model = torch.nn.Linear(dense.size(1), dense.size(0), bias=False, dtype=dense.dtype)
    model.weight.data.copy_(dense)
    mesh = init_device_mesh("cpu", (1, get_world_size()), mesh_dim_names=("dp", "tp"))
    parallelize_module(model, mesh["tp"], ColwiseParallel(), src_data_rank=None)
    fully_shard(model, mesh=mesh["dp"])
    packed = mode.startswith("packed")
    path = root / f"{'packed' if packed else 'fused'}-{key}-{fmt}"
    local_shard = local(model.weight)
    expected = dense.chunk(get_world_size(), dim=0)[get_rank()]
    if packed:
        expected = torch.cat(
            [
                piece.chunk(get_world_size(), dim=0)[get_rank()]
                for piece in dense.split(rows, dim=0)
            ]
        )
    if mode.endswith("save"):
        if packed:
            local_shard.copy_(expected)
        else:
            torch.testing.assert_close(local_shard, expected, rtol=0, atol=0)
        FSDP2Checkpointer.save(path, {"model": model}, checkpoint_format=fmt)
    else:
        local_shard.fill_(-99)
        FSDP2Checkpointer.load(path, {"model": model})
        local_shard = local(model.weight)
    result: dict[str, Any] = {"qkv_rows": rows, "tp": get_world_size()}
    if mode == "packedload":
        mismatch = local_shard != expected
        first = mismatch.nonzero()
        sample = {}
        if first.numel():
            row, col = first[0].tolist()
            sample = {
                "local_row": row,
                "column": col,
                "expected": float(expected[row, col]),
                "actual": float(local_shard[row, col]),
            }
        reports: list[Any] = [None] * get_world_size()
        all_gather_object(
            reports,
            {"rank": get_rank(), "different_elements": int(mismatch.sum()), **sample},
        )
        assert any(isinstance(r, dict) and r["different_elements"] for r in reports)
        result.update(
            unsupported_layout="rank-local unequal segments declared as Shard",
            matches_logical_order=False,
            rank_mismatches=reports,
        )
    else:
        torch.testing.assert_close(local_shard, expected, rtol=0, atol=0)
    if mode.endswith("load"):
        cleanup(path)
    return result


def strided(root, key, fmt, mode):
    # Three equal segments with distinct rows. Pack a slice of each segment
    # on every rank, independent of DTensor's own placement implementation.
    dense = torch.arange(24 * 4, dtype=torch.float32).reshape(24, 4)
    expected = torch.cat(
        [piece.chunk(get_world_size())[get_rank()] for piece in dense.chunk(3)]
    )
    mesh = init_device_mesh("cpu", (1, get_world_size()), mesh_dim_names=("dp", "tp"))
    shard = expected.clone() if mode == "stridedsave" else torch.full_like(expected, -1)
    weight = DTensor.from_local(
        shard,
        mesh["tp"],
        [_StridedShard(0, split_factor=3)],
        shape=dense.shape,
        stride=dense.stride(),
    )
    model = torch.nn.Linear(4, 24, bias=False, device="meta")
    model.weight = torch.nn.Parameter(weight)
    fully_shard(model, mesh=mesh["dp"])
    path = root / f"strided-{key}-{fmt}"
    if mode == "stridedsave":
        FSDP2Checkpointer.save(path, {"model": model}, checkpoint_format=fmt)
    else:
        FSDP2Checkpointer.load(path, {"model": model})
        torch.testing.assert_close(local(model.weight), expected, rtol=0, atol=0)
        cleanup(path)
    return {"tp": get_world_size(), "segments": 3}


def cleanup(path):
    barrier()
    if get_rank() == 0:
        shutil.rmtree(path)
    barrier()


def edges(args, job):
    key, layout, source, fmt, mode = job
    tiny = not args.full
    if mode == "rejected":
        return rejected(args.root, key, fmt, tiny)
    if mode == "plain":
        return plain(args.root, key, fmt, tiny)
    if mode.startswith("strided"):
        return strided(args.root, key, fmt, mode)
    return fused(Path(args.root), key, fmt, tiny, mode)
