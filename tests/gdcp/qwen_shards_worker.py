"""Rank worker for the Qwen storage, ownership, and training-state checks."""

import argparse
import json
from itertools import product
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


def verify_payload(tensor, item, key, offsets=()):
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
        if offsets:
            indices = sum(
                (start + index) * math.prod(target.shape[dim + 1 :])
                for dim, (start, index) in enumerate(
                    zip(
                        offsets, torch.unravel_index(indices, tensor.shape), strict=True
                    )
                )
            )
        expected = table[indices % 257]
        assert torch.equal(chunk.view(torch.uint8), expected.view(torch.uint8)), (
            key,
            offsets,
            i,
        )


def storage_splits(t, world, hf):
    from torch.distributed.tensor import DTensor, Replicate, Shard

    if not isinstance(t, DTensor):
        return []
    shards = [
        (p, n)
        for p, n in zip(t.placements, t.device_mesh.shape, strict=True)
        if not isinstance(p, Replicate)
    ]
    if not shards:
        return []
    ordinary = [(p.dim, n) for p, n in shards if type(p) is Shard]
    if hf or len(ordinary) != len(shards):
        return [(0, world)]
    axes = {axis for axis, _ in ordinary}
    if len(axes) > 1 and math.prod(n for _, n in ordinary) == world:
        return ordinary
    return [(max(axes), world)]


def expected_slots(t, world, *, hf=False):
    """Derive each file's rectangle from PyTorch, including uneven tail chunks."""
    splits = storage_splits(t, world, hf)
    boxes = {}
    for rank, coords in enumerate(product(*(range(n) for _, n in splits))):
        offsets, sizes = [0] * t.ndim, list(t.shape)
        for (axis, n), coord in zip(splits, coords):
            width = math.ceil(sizes[axis] / n)
            offsets[axis] += coord * width
            sizes[axis] = max(0, min(width, sizes[axis] - coord * width))
        if all(sizes):
            boxes[rank] = (tuple(offsets), tuple(sizes))
    return boxes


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
        boxes = expected_slots(t[0], 1 if fmt == "hf" else world, hf=fmt == "hf")
        assert sorted(seen[k]) == sorted(boxes.items()), (k, boxes, seen[k])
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
            verify_payload(p.detach(), items[name], name)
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

    slots = iter(expected_slots(target, get_world_size()))
    for chunk in spec.chunks:
        rank = next(slots)
        box = tuple(chunk.offsets), tuple(chunk.sizes)
        record = metadata.storage_data[MetadataIndex(name, chunk.offsets)]
        if ranks is not None:
            physical.setdefault(key, []).append(
                [
                    *box,
                    component + "/" + record.relative_path,
                    record.offset,
                    record.length,
                ]
            )
        owner = rank if target.ndim and name != "replica_probe" else owners[key]
        assert record.relative_path == f"__{owner}_0.distcp", (key, record)
        seen[key].append((rank, box))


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
        verify_payload(tensor, items[prefix + name], name)
    del state


def verify_safetensors_entry(
    reader, entry, path, file, fmt, items, world, owners, offsets, physical, seen, ranks
):
    name, sep, slot = entry.rpartition("/slot")
    key = name if sep else entry
    if fmt == "safetensors" and file.parent.name == "optimizer":
        key = "optimizer." + key
    t = items[key][0]
    rank = int(slot) if sep else 0
    boxes = expected_slots(t, world, hf=fmt == "hf")
    start, shape = boxes[rank] if sep else ((0,) * t.ndim, tuple(t.shape))
    if fmt == "safetensors":
        owner = owners[key] if not t.ndim or key == "replica_probe" else rank
        assert file.name == f"__{owner}_0.safetensors", (file, entry)
    if ranks is not None:
        offset = offsets[entry]
        for lo, sizes in boxes.values() if fmt == "hf" else [(start, shape)]:
            length = math.prod(sizes) * t.element_size()
            physical.setdefault(key, []).append(
                [lo, sizes, str(file.relative_to(path)), offset, length]
            )
            offset += length
    actual = reader.get_tensor(entry)
    expected_shape = shape if t.ndim or fmt == "hf" else (1,)
    assert tuple(actual.shape) == expected_shape, (key, actual.shape, expected_shape)
    verify_payload(actual, items[key], key, start if sep else ())
    seen[key].append((rank, (start, shape)))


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
