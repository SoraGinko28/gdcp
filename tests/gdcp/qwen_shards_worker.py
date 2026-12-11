"""Rank worker for the Qwen storage, ownership, and training-state checks."""

import argparse
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import traceback

import torch
from torch.distributed import (
    all_gather_object,
    broadcast_object_list,
    destroy_process_group,
    get_rank,
    get_world_size,
    init_process_group,
)
from safetensors import safe_open

from tests.gdcp.qwen_shard_maps import compute_entry, header_offsets, write_map
from tests.support.gdcp_launch import finish_gloo_work

from gdcp import FSDP2Checkpointer
from gdcp.adapters.torch_access import TorchAccessor
from gdcp.adapters.fsdp2 import FSDP2Adapter, _context
from tests.gdcp.qwen_shard_model import (
    FlatStatsAdamW,
    QwenAdamW,
    ROWS,
    WORLDS,
    architecture,
    axis_intervals,
    check_placements,
    coordinates,
    geometry,
    group_name,
    local,
    reference,
    sharded,
    stock_optimizer,
    verify_training,
)


def record(root, **row):
    if get_rank() == 0:
        with (root / "results.jsonl").open("a") as out:
            print(json.dumps(row), file=out, flush=True)
        print("QWEN", row, flush=True)


def ownership(state, capture):
    table = {"layouts": {}, "tensors": {}}
    adapter = FSDP2Adapter()
    description = adapter.describe(state, _context())
    for component in description.components:
        request = component.data_request
        assert request is not None and isinstance(component.accessor, TorchAccessor)
        for key, t in request.tensors.items():
            verify_tensor_ownership(table, component, request, key, t, capture)
        component.accessor.finish()
    return table


def inventory(model, optimizer):
    result = {n: (p, n, "weight") for n, p in model.named_parameters()}
    result["replica_probe"] = (model.replica_probe, "", "buffer")
    for n, p in model.named_parameters():
        for f, t in optimizer.state[p].items():
            result[f"optimizer.state.{n}.{f}"] = (t, n, f)
    return result


def verify_payload(tensor, item, offset, key, axis=0):
    target, name, field = item
    assert tensor.dtype == target.dtype, key
    flat = tensor.reshape(-1)
    if field == "step":
        assert flat.tolist() == [3.0], key
        return
    if field == "buffer":
        assert flat.tolist() == [0.0, 1.0, 2.0], key
        return
    table = reference(name, False)[field].to(target.dtype)
    for i in range(0, flat.numel(), 2**20):
        chunk = flat[i : i + 2**20]
        indices = torch.arange(chunk.numel()) + i
        if axis:
            packed = math.prod(tensor.shape[axis:])
            stride = math.prod(target.shape[axis:])
            indices = (indices // packed) * stride + indices % packed
        expected = table[(indices + offset) % 257]
        assert torch.equal(chunk.view(torch.uint8), expected.view(torch.uint8)), (
            key,
            offset + i,
        )


def storage_axis(t):
    from torch.distributed.tensor import DTensor, Replicate, Shard

    shards = (
        [p for p in t.placements if not isinstance(p, Replicate)]
        if isinstance(t, DTensor)
        else []
    )
    axes = {p.dim for p in shards if type(p) is Shard}
    return axes.pop() if len(axes) == 1 and all(type(p) is Shard for p in shards) else 0


def expected_slots(t, world, axis=None):
    from torch.distributed.tensor import DTensor, Replicate

    axis = storage_axis(t) if axis is None else axis
    rows = t.size(axis) if t.ndim else 1
    if not isinstance(t, DTensor) or all(
        isinstance(p, Replicate) for p in t.placements
    ):
        return [(0, rows)]
    chunk = math.ceil(rows / world)
    return [(r, min(r + chunk, rows)) for r in range(0, rows, chunk)]


def disk(path, fmt, model, optimizer, world, ranks=None):
    physical = {}
    items = inventory(model, optimizer)
    all_files = [p for p in path.rglob("*") if p.is_file()]
    seen = {k: [] for k in items}
    # PerRankPolicy rotates replicated entities by component table order.
    # Derive that order from PyTorch, before looking at any file metadata.
    model_names = [n for n in model.state_dict() if n in items]
    optimizer_names = [n for n in items if n.startswith("optimizer.")]
    owners = {
        n: i % world
        for names in (model_names, optimizer_names)
        for i, n in enumerate(names)
    }

    extras = sorted((path / "extra_state").glob("extra_state_rank_*.pt"))
    assert len(extras) == world
    for r in range(world):
        assert torch.load(
            path / "extra_state" / f"extra_state_rank_{r}.pt", weights_only=False
        ) == {"rank": r}
    if model.config.tie_word_embeddings and fmt == "safetensors":
        manifest = json.loads((path / "gdcp_manifest.json").read_text())
        table = manifest["storage_view"]["model"]["d_tensor_table"]
        embed = next(
            row
            for row in table["named_d_tensors"]
            if row["global_tensor_id"] == "model.embed_tokens.weight"
        )
        assert embed["alias"] == ["lm_head.weight"]
    if fmt == "dcp":
        for component in ("model", "optimizer"):
            verify_dcp_component(
                path, component, model, items, owners, ranks, physical, seen
            )
    else:
        for file in (f for f in all_files if f.suffix == ".safetensors"):
            verify_safetensors_file(
                path, file, fmt, items, world, owners, physical, seen, ranks
            )
    for k, t in items.items():
        spans = (
            [(0, t[0].shape[0] if t[0].ndim else 1)]
            if fmt == "hf"
            else expected_slots(t[0], world)
        )
        assert sorted(seen[k]) == spans, (k, spans, seen[k])
    if fmt == "hf":
        if model.config.tie_word_embeddings:
            objects = dict(
                json.loads((path / "optimizer.json").read_text())["value"]["dict"]
            )
            aliases = dict(dict(objects["model"]["dict"])["aliases"]["dict"])
            assert aliases == {"lm_head.weight": "model.embed_tokens.weight"}
        from transformers import AutoModelForCausalLM, GenerationConfig

        dense = AutoModelForCausalLM.from_pretrained(
            path,
            config=model.config,
            generation_config=GenerationConfig.from_model_config(model.config),
            local_files_only=True,
            dtype=torch.bfloat16,
        )
        for name, p in dense.named_parameters():
            verify_payload(p.detach(), items[name], 0, name)
    if ranks is not None:
        write_map(path.name, ranks, physical)
    return dict(
        slots=sum(len(expected_slots(t, world)) for t, _, _ in items.values()),
        entries=sum(map(len, seen.values())),
        tensors=len(items),
        files=len(all_files),
        payload_files=sum(f.suffix in (".distcp", ".safetensors") for f in all_files),
    )


def run(args, job):
    key, layout, source, fmt, mode = job
    if mode in (
        "plain",
        "rejected",
        "fusedsave",
        "fusedload",
        "packedsave",
        "packedload",
        "stridedsave",
        "stridedload",
    ):
        from tests.gdcp.qwen_shard_edges import edges

        return edges(args, job)
    tiny = not args.full
    if mode == "dense":
        model = architecture(key, tiny).to_empty(device="cpu")
        model.tie_weights()
        optimizer = FlatStatsAdamW(model, 0, 1)
        verify_training(model, optimizer)
        return dict(
            layout="dense",
            source="dense",
            parameters=sum(p.numel() for p in model.parameters()),
        )
    tied = mode.endswith("tied")
    model = sharded(key, layout, tiny, tied=tied, meta=mode == "meta")
    counts = check_placements(model, layout)
    stats: dict[str, Any] = {"placements": counts}
    if mode == "meta":
        return verify_meta_layout(model, key, layout, stats)
    flat = "flat" in mode
    save = mode.startswith("save")
    kind = "stock" if "stock" in mode else "flat" if flat else "adam"
    optimizer = (
        stock_optimizer(model, not save)
        if kind == "stock"
        else (FlatStatsAdamW if flat else QwenAdamW)(
            model, get_rank(), get_world_size(), poison=not save
        )
    )
    if flat and layout in ("tp", "hsdp"):
        verify_flat_placements(model, optimizer)
    state = {
        "model": model,
        "optimizer": optimizer,
        "extra_state": {"rank": get_rank() if save else -1},
    }
    path = args.root / f"{key}-{source}-{fmt}-{kind}{'-tied' if tied else ''}"
    if save:
        save_checkpoint(path, state, fmt, model, optimizer, stats)
    else:
        model.replica_probe.fill_(77)
        FSDP2Checkpointer.load(path, state)
        assert check_placements(model, layout) == counts
        assert state["extra_state"] == {
            "rank": get_rank() if get_rank() < WORLDS[source] else 0
        }
        assert model.replica_probe.tolist() == [0, 1, 2]
        verify_training(model, optimizer)
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "jobs", help="semicolon-separated model,layout,source,format,mode"
    )
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    init_process_group("gloo")
    try:
        run_jobs(args)
        axis_intervals.cache_clear()
        finish_gloo_work()
    finally:
        destroy_process_group()


def verify_tensor_ownership(table, component, request, key, t, capture):
    width = t.element_size()
    runs, _ = coordinates(t)
    if capture:
        compute_entry(table, component.name + "." + key, t, runs)
    expected = tuple((a * width, b * width) for a, b in runs)
    assert request.ownership[key] == expected, (
        key,
        expected[:5],
        request.ownership[key][:5],
    )
    flat = local(t).reshape(-1).view(torch.uint8)
    offset = 0
    for a, b in expected:
        rng = SimpleNamespace(global_tensor_id=key, global_tensor_offset=a, size=b - a)
        assert request.local_offset(key, a, b - a) == offset
        # Use the actual adapter accessor, including any CPU staging.
        data = component.accessor._buffer(rng, "read")
        assert torch.equal(data, flat[offset : offset + b - a]), (key, a, b)
        offset += b - a
    assert offset == flat.numel()


def verify_alias_chunks(metadata, name, spec):
    from torch.distributed.checkpoint.metadata import MetadataIndex

    for chunk in spec.chunks:
        canonical = MetadataIndex("model.embed_tokens.weight", chunk.offsets)
        alias = MetadataIndex(name, chunk.offsets)
        assert metadata.storage_data[canonical] == metadata.storage_data[alias]


def verify_dcp_chunks(
    metadata, name, spec, target, component, key, owners, ranks, physical, seen
):
    from torch.distributed.checkpoint.metadata import MetadataIndex

    axis = storage_axis(target)
    for i, chunk in enumerate(spec.chunks):
        lo = chunk.offsets[axis] if chunk.offsets else 0
        hi = lo + (chunk.sizes[axis] if chunk.sizes else 1)
        assert all(
            size == target.size(dim) and chunk.offsets[dim] == 0
            for dim, size in enumerate(chunk.sizes)
            if dim != axis
        )
        record = metadata.storage_data[MetadataIndex(name, chunk.offsets)]
        if ranks is not None:
            physical.setdefault(key, []).append(
                [
                    lo,
                    hi,
                    component + "/" + record.relative_path,
                    record.offset,
                    record.length,
                    axis,
                ]
            )
        owner = i if target.ndim and name != "replica_probe" else owners[key]
        assert record.relative_path == f"__{owner}_0.distcp", (key, record)

        seen[key].append((lo, hi))


def verify_dcp_component(path, component, model, items, owners, ranks, physical, seen):
    import torch.distributed.checkpoint as dcp

    prefix = "" if component == "model" else "optimizer."
    reader = dcp.FileSystemReader(path / component)
    metadata = reader.read_metadata()
    state = {}
    for name, spec in metadata.state_dict_metadata.items():
        if not isinstance(spec, dcp.TensorStorageMetadata):
            continue
        if (
            component == "model"
            and model.config.tie_word_embeddings
            and name == "lm_head.weight"
        ):
            verify_alias_chunks(metadata, name, spec)
            continue
        key = prefix + name
        target = items[key][0]
        assert tuple(spec.size) == tuple(target.shape), key
        state[name] = torch.empty(target.shape, dtype=target.dtype)
        verify_dcp_chunks(
            metadata, name, spec, target, component, key, owners, ranks, physical, seen
        )
    dcp.load(state, storage_reader=reader, no_dist=True)
    for name, tensor in state.items():
        verify_payload(tensor, items[prefix + name], 0, name)
    del state


def verify_safetensors_entry(
    reader, entry, path, file, fmt, items, world, owners, offsets, physical, seen, ranks
):
    name, sep, slot = entry.rpartition("/slot")
    key = name if sep else entry
    if fmt == "safetensors" and file.parent.name == "optimizer":
        key = "optimizer." + key
    t = items[key][0]
    axis = 0 if fmt == "hf" else storage_axis(t)
    spans = expected_slots(t, world, axis)
    if fmt == "safetensors":
        owner = (
            int(slot)
            if sep
            else owners[key]
            if not t.ndim or key == "replica_probe"
            else 0
        )
        assert file.name == f"__{owner}_0.safetensors", (file, entry)

    lo, hi = (
        spans[int(slot)]
        if sep and len(spans) > 1
        else (0, t.shape[axis] if t.ndim else 1)
    )
    if ranks is not None:
        width = math.prod(t.shape[:axis] + t.shape[axis + 1 :]) * t.element_size()
        for start, end in spans if fmt == "hf" else [(lo, hi)]:
            physical.setdefault(key, []).append(
                [
                    start,
                    end,
                    str(file.relative_to(path)),
                    offsets[entry] + (start - lo) * width,
                    (end - start) * width,
                    axis,
                ]
            )
    actual = reader.get_tensor(entry)
    expected_shape = list(t.shape)
    if t.ndim:
        expected_shape[axis] = hi - lo
    elif fmt != "hf":
        expected_shape = [1]
    assert list(actual.shape) == expected_shape, (
        key,
        actual.shape,
        expected_shape,
    )
    verify_payload(actual, items[key], lo * math.prod(t.shape[axis + 1 :]), key, axis)
    seen[key].append((lo, hi))


def verify_safetensors_file(
    path, file, fmt, items, world, owners, physical, seen, ranks
):
    offsets = header_offsets(file) if ranks is not None else {}
    with safe_open(str(file), framework="pt") as reader:
        for entry in reader.keys():
            verify_safetensors_entry(
                reader,
                entry,
                path,
                file,
                fmt,
                items,
                world,
                owners,
                offsets,
                physical,
                seen,
                ranks,
            )


def verify_meta_layout(model, key, layout, stats):
    from tests.gdcp.qwen_shard_model import verify_meta

    mapping = (
        {"layouts": {}, "tensors": {}} if os.environ.get("QWEN_SHARD_MAPS") else None
    )
    stats["local_elements"] = verify_meta(model, mapping)
    if mapping is not None:
        maps: list[Any] = [None] * get_world_size()
        all_gather_object(maps, mapping)
        if get_rank() == 0:
            write_map(f"{key}-{layout}-meta", maps, {})

    assert all(p.device.type == "meta" for p in model.parameters())
    return dict(stats, parameters=sum(p.numel() for p in model.parameters()))


def verify_flat_placements(model, optimizer):
    from torch.distributed.tensor import Shard
    from torch.distributed.tensor.placement_types import _StridedShard

    for n, p in model.named_parameters():
        if group_name(n) in ROWS:
            t = optimizer.state[p]["flat"]
            assert (
                t.placements[:-1] == p.placements[:-1]
                and t.placements[-2] == Shard(0)
                and isinstance(t.placements[-1], _StridedShard)
                and t.placements[-1].dim == 0
                and t.placements[-1].split_factor == p.shape[0] // 2
            ), (n, t.placements)
            assert len(coordinates(t)[0]) > 1


def save_checkpoint(path, state, fmt, model, optimizer, stats):
    capture = bool(os.environ.get("QWEN_SHARD_MAPS"))
    mapping = ownership(state, capture)
    ranks: list[Any] | None = None
    if capture:
        ranks = [None] * get_world_size()
        all_gather_object(ranks, mapping)
    FSDP2Checkpointer.save(path, state, checkpoint_format=fmt)
    # Keep rank-zero independent readers outside distributed collectives.
    result: list[Any] = [None]
    if get_rank() == 0:
        try:
            result[0] = disk(path, fmt, model, optimizer, get_world_size(), ranks)
        except Exception:
            result[0] = traceback.format_exc()
    broadcast_object_list(result)
    assert isinstance(result[0], dict), result[0]
    stats.update(result[0])


def run_jobs(args):
    failed = False
    for entry in args.jobs.split(";"):
        job = entry.split(",")
        row = dict(
            zip(("model", "layout", "source", "format", "mode"), job, strict=True)
        )
        error = None
        try:
            row.update(run(args, job))
        except Exception:
            error = traceback.format_exc()
        finally:
            geometry.cache_clear()
        errors: list[str | None] = [None] * get_world_size()
        all_gather_object(errors, error)
        first = next((e for e in errors if e), None)
        if first:
            failed = True
            row["error"] = first
        record(
            args.root,
            **row,
            size="full" if args.full else "tiny",
            status="fail" if first else "pass",
        )
    if failed:
        raise AssertionError("one or more Qwen cells failed, see results.jsonl")


if __name__ == "__main__":
    main()
