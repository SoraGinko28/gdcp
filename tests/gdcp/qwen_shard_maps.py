"""Optional compact evidence for inspecting any rank, tensor, or file offset."""

import gzip
import json
import os
import struct
from pathlib import Path

import numpy as np


def compressed_runs(runs):
    """Each record is [first element, width, distance between starts, count]."""
    if len(runs) == 0:
        return []
    intervals = np.asarray(runs, dtype=np.int64)
    starts, ends = intervals.T
    width = ends - starts
    stride = np.diff(starts, append=starts[-1])
    changes = np.flatnonzero((np.diff(width) != 0) | (np.diff(stride) != 0)) + 1
    bounds = [0, *changes.tolist(), len(starts)]
    return [
        [int(starts[a]), int(width[a]), int(stride[a]), b - a]
        for a, b in zip(bounds, bounds[1:])
    ]


def compute_entry(table, key, tensor, runs):
    from torch.distributed.tensor import DTensor

    if isinstance(tensor, DTensor):
        mesh = tensor.device_mesh.mesh.tolist()
        placements = list(map(repr, tensor.placements))
    else:
        mesh, placements = None, ["Replicate()"]
    spec = [list(tensor.shape), mesh, placements]
    signature = json.dumps(spec, separators=(",", ":"))
    if signature not in table["layouts"]:
        table["layouts"][signature] = compressed_runs(runs)
    table["tensors"][key] = {"layout": signature, "dtype": str(tensor.dtype)}


def header_offsets(path):
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
    return {
        key: 8 + size + entry["data_offsets"][0]
        for key, entry in header.items()
        if key != "__metadata__"
    }


def write_map(label, ranks, physical):
    root = Path(os.environ["QWEN_SHARD_MAPS"])
    root.mkdir(parents=True, exist_ok=True)
    with gzip.open(root / (label + ".json.gz"), "wt") as out:
        json.dump(
            {"compute_by_rank": ranks, "storage_by_tensor": physical},
            out,
            separators=(",", ":"),
        )
