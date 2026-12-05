"""Checkpoint metadata semantics, deterministic encoding and strict admission."""

import json

import pytest

import gdtensor.builder as gb
from gdtensor.tag import ConstantOne, TensorCount, WorldSize
from gdcp import _ownership, core, desc
from gdcp.policy import PerRankPolicy
from tests.support.gdcp import assert_ok, collective, numpy_checkpoint


def test_manifest_roundtrip_rebuilds_equal_storage_semantics(tmp_path):
    fixture = numpy_checkpoint(2, initialized=True)
    table, layout = PerRankPolicy().plan(fixture.states[0].components[0], 2)
    view = desc.describe_component(table, layout)
    assert desc.rebuild_component(view, 2) == (table, layout)
    manifest = {
        "gdcp_version": 1,
        "storage_view": {"model": view},
        "session_configure": None,
        "objects": None,
    }
    desc.write_manifest(tmp_path, manifest)
    original = (tmp_path / desc.MANIFEST_NAME).read_bytes()
    saved = desc.read_manifest(tmp_path)
    assert saved.to_dict() == manifest
    assert saved.world_size == 2
    desc.write_manifest(tmp_path, saved)
    assert (tmp_path / desc.MANIFEST_NAME).read_bytes() == original


def test_nested_storage_view_roundtrip():
    world = WorldSize(4)
    base = gb.SlotOuterProductMesh(
        gb.ArrangedMesh(ConstantOne(1)), gb.LiteralMesh([0, 1, 2, 3], world)
    )
    mesh = gb.SlicedMesh(
        gb.ReshapedMesh(base, [2, 2]), [None, gb.Slice(None, None, -1)]
    )
    naive = gb.NaiveDTensor(
        gb.GlobalTensorMeta([4, 6], "F32", 4), [gb.Replicate(), gb.Shard(1)], mesh
    )
    table = gb.DTensorTable(
        [
            gb.NamedDTensor("z", gb.ReshapedDTensor(naive, [3, 8]), ["tied"]),
            gb.NamedDTensor("a", naive),
        ]
    )
    outer = gb.SlotOuterProductMesh(
        gb.ArrangedMesh(TensorCount(2)), gb.ArrangedMesh(world)
    )
    groups, paths = {}, {}
    for rank in reversed(range(4)):
        selected = gb.SlicedMesh(outer, [None, gb.Slice(rank, rank + 1, 1)])
        group = gb.DisjointStorageMeshList([gb.ReshapedMesh(selected, [2])], ["z", "a"])
        for key in ["a", "z"]:
            groups[gb.TensorComponentPos(key, rank)] = group
        paths[gb.TensorComponentPos("z", rank)] = f"file-{rank}"
    layout = gb.PhysicalLayoutTable("distcp", groups, paths)
    view = desc.describe_component(table, layout)
    for file in view["physical_layout"]["files"]:
        file["entries"].reverse()
    restored_table, restored_layout = desc.rebuild_component(view, 4)
    assert (restored_table, restored_layout) == (table, layout)
    assert [(p.tensor_id, p.rank) for p in restored_layout.tensor_entries] == [
        (key, rank) for key in ["z", "a"] for rank in range(4)
    ]


@pytest.mark.parametrize(
    "damage",
    [
        "unknown",
        "flat",
        "version",
        "nested",
        "path",
        "duplicate",
        "rank",
        "mesh",
        "missing objects",
        "broken objects",
        "object encoding",
        "missing slot",
        "file size",
        "truncated",
    ],
)
def test_reject_invalid_checkpoint(tmp_path, damage):
    fixture = numpy_checkpoint(2, initialized=True)
    assert_ok(collective(core.save, tmp_path, fixture))
    path = tmp_path / desc.MANIFEST_NAME
    manifest = json.loads(path.read_bytes())
    component = manifest["storage_view"]["model"]
    file = component["physical_layout"]["files"][0]
    objects = tmp_path / desc.OBJECTS_NAME
    if damage == "unknown":
        manifest["unknown"] = None
    elif damage == "flat":
        manifest = {"gdcp_version": 1, "components": {}, "world_size": 2}
    elif damage == "version":
        manifest["gdcp_version"] = True
    elif damage == "nested":
        component["d_tensor_table"]["named_d_tensors"][0]["d_tensor"]["naive"][
            "extra"
        ] = 1
    elif damage == "path":
        file["path"] = "../checkpoint"
    elif damage == "duplicate":
        file["entries"] += file["entries"][:1]
    elif damage == "rank":
        file["entries"][0]["rank"] = 2
    elif damage == "mesh":
        file["meshes"][0]["sliced"]["slices"][1]["stop"] = 3
    elif damage == "missing objects":
        objects.unlink()
    elif damage == "broken objects":
        objects.write_bytes(b"{")
    elif damage == "object encoding":
        data = json.loads(objects.read_bytes())
        data["components"]["model"] = {"dict": ["ab"]}
        objects.write_bytes(desc.json_bytes(data))
    elif damage == "missing slot":
        file["entries"].pop()
    elif damage == "file size":
        data = json.loads(objects.read_bytes())
        data["file_bytes"]["model"][file["path"]] = 0
        objects.write_bytes(desc.json_bytes(data))
    else:
        (tmp_path / "model" / file["path"]).write_bytes(b"")
    path.write_bytes(desc.json_bytes(manifest))
    assert not _ownership.complete(tmp_path)
    if damage in ("file size", "truncated"):
        assert all(
            isinstance(result, gb.Err) and "file size mismatch" in result.value.msg
            for result in collective(core.load, tmp_path, fixture)
        )
    else:
        assert isinstance(core.inspect(tmp_path), gb.Err)
