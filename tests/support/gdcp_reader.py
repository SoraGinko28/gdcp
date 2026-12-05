"""Checkpoint reader using only JSON, stdlib and the safetensors library."""

import json
from itertools import product
from math import prod
from pathlib import Path

import safetensors

_DTYPES = {
    "BOOL": "bool",
    "U8": "uint8",
    "I8": "int8",
    "I16": "int16",
    "I32": "int32",
    "I64": "int64",
    "F16": "float16",
    "BF16": "bfloat16",
    "F32": "float32",
    "F64": "float64",
}


def independent_reader(root):
    """Reassemble logical tensor shape, dtype and every byte without GDCP/torch."""
    root = Path(root)
    manifest = json.loads((root / "gdcp_manifest.json").read_text())
    result, counts = {}, {}
    objects = (
        json.loads((root / manifest["objects"]).read_bytes())
        if manifest["objects"]
        else {}
    )
    for name, component in manifest["storage_view"].items():
        logical = objects.get("logical_shapes", {}).get(name, {})
        result[name], counts[name] = _read_component(root / name, component, logical)
    return result, counts, manifest


def _tensor_specs(component):
    for row in component["d_tensor_table"]["named_d_tensors"]:
        tensor = row["d_tensor"]
        if "reshaped" in tensor:
            naive = tensor["reshaped"]["underlying_d_tensor"]
            shape = tensor["reshaped"]["shape"]
        else:
            naive = tensor["naive"]
            shape = naive["global_tensor_meta"]["global_shape"]
        yield row["global_tensor_id"], naive, shape


def tensor_metadata(component):
    return {
        key: dict(naive["global_tensor_meta"], global_shape=shape)
        for key, naive, shape in _tensor_specs(component)
    }


def _read_component(root, component, logical):
    tensors = {
        key: dict(
            naive["global_tensor_meta"],
            shape=shape,
            placements=naive["placements"],
            mesh=naive["mesh"],
            logical_shape=logical.get(key, shape),
        )
        for key, naive, shape in _tensor_specs(component)
    }
    result = {
        key: bytearray(prod(spec["shape"]) * spec["itemsize"])
        for key, spec in tensors.items()
    }
    counts = {key: bytearray(len(data)) for key, data in result.items()}
    for file in component["physical_layout"]["files"]:
        entries = dict(safetensors.deserialize((root / file["path"]).read_bytes()))
        _copy_entries(entries, tensors, result, counts)
    assert all(all(value == 1 for value in coverage) for coverage in counts.values())
    records = {key: _logical_record(spec, result[key]) for key, spec in tensors.items()}
    return records, counts


def _logical_record(spec, data):
    shape = spec.get("logical_shape", spec["shape"])
    assert prod(shape) == prod(spec["shape"])
    return {"data": data.hex(), "shape": shape, "dtype": _DTYPES[spec["dtype"]]}


def _copy_entries(entries, tensors, result, counts):
    for entry, payload in entries.items():
        key, separator, slot = entry.rpartition("/slot")
        if entry in tensors:
            key, separator = entry, ""
        spec = tensors[key]
        data = bytes(payload["data"])
        if separator:
            start, shape = _slot_box(spec, int(slot))
            spans = _byte_spans(spec["global_shape"], start, shape, spec["itemsize"])
        else:
            shape, spans = spec["shape"], [(0, len(data))]
        assert payload["shape"] == shape, (entry, payload["shape"], shape)
        assert payload["dtype"] == spec["dtype"]
        assert len(data) == prod(shape) * spec["itemsize"]
        cursor = 0
        for offset, length in spans:
            end = offset + length
            assert 0 <= offset <= end <= len(result[key]), entry
            assert not any(counts[key][offset:end]), entry
            result[key][offset:end] = data[cursor : cursor + length]
            counts[key][offset:end] = bytes([1]) * length
            cursor += length
        assert cursor == len(data)


def _flat_index(coords, shape):
    index = 0
    for coordinate, size in zip(coords, shape):
        index = index * size + coordinate
    return index


def _rank_grid(mesh):
    tag, node = next(iter(mesh.items()))
    if tag == "slot_outer_product":
        content, slots = next(iter(node["content_slots"].items()))
        if content == "arranged":
            world = slots["size"]["world_size"]
            return [1, world], list(range(world))
        ranks = set(slots["ranks"])
        world = slots["max"]["world_size"]
        return [1, world], [r if r in ranks else None for r in range(world)]
    dims, ranks = _rank_grid(node["underlying_mesh"])
    if tag == "reshaped":
        assert prod(node["shape"]) == len(ranks)
        return node["shape"], ranks
    axes = [
        range(dim)
        if part is None
        else range(dim)[slice(part["start"], part["stop"], part["step"])]
        for dim, part in zip(dims, node["slices"])
    ]
    return [len(a) for a in axes], [
        ranks[_flat_index(pos, dims)] for pos in product(*axes)
    ]


def _slot_box(spec, rank):
    dims, ranks = _rank_grid(spec["mesh"])
    flat = ranks.index(rank)
    starts = [0] * len(spec["global_shape"])
    sizes = list(spec["global_shape"])
    for dim, placement in enumerate(spec["placements"]):
        if "replicate" in placement:
            continue
        axis = placement["shard"]["axis"]
        coord = flat // prod(dims[dim + 1 :]) % dims[dim]
        chunk = -(-sizes[axis] // dims[dim])
        offset = min(chunk * coord, sizes[axis])
        starts[axis] += offset
        sizes[axis] = min(chunk, sizes[axis] - offset)
    return starts, sizes


def _byte_spans(shape, starts, sizes, itemsize):
    axes = [range(start, start + size) for start, size in zip(starts[:-1], sizes[:-1])]
    for prefix in product(*axes):
        yield _flat_index((*prefix, starts[-1]), shape) * itemsize, sizes[-1] * itemsize
