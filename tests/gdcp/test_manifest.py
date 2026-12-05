"""Validate published checkpoint metadata against the checked-in schema."""

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

import gdtensor.builder as gb
from gdcp import core, desc
from gdcp.state import RankContext
from tests.support.gdcp import numpy_checkpoint


@pytest.mark.parametrize("fmt", ["safetensors", "distcp"])
def test_saved_manifest_validates_and_restores_empty_optimizer(tmp_path, fmt):
    fixture = numpy_checkpoint(1, initialized=True, names=("model", "optimizer"))
    state = fixture.states[0]
    optimizer = state.components[1]
    optimizer.table = gb.DTensorTable([])
    optimizer.logical_shapes.clear()
    state.global_steps = 17
    optimizer.objects["param_groups"][0]["betas"] = (0.9, 0.99)
    options = {}
    if fmt == "distcp":
        pytest.importorskip("torch")
        from gdcp.adapters.dcp import DcpBackend, DcpPolicy

        options = dict(
            policy=DcpPolicy(),
            backend=DcpBackend({c.name: c for c in state.components}),
        )

    ctx = RankContext(0, 1)
    assert isinstance(core.save(tmp_path, state, ctx, **options), gb.Ok)
    manifest = json.loads((tmp_path / desc.MANIFEST_NAME).read_bytes())
    schema = json.loads(
        (Path(desc.__file__).parent / "schema/gdcp_manifest.schema.json").read_bytes()
    )
    Draft202012Validator.check_schema(schema)
    assert list(Draft202012Validator(schema).iter_errors(manifest)) == []
    assert (
        manifest["storage_view"]["model"]["physical_layout"]["container_format"] == fmt
    )
    assert (
        manifest["storage_view"]["optimizer"]["d_tensor_table"]["named_d_tensors"] == []
    )
    objects = json.loads((tmp_path / manifest["objects"]).read_bytes())
    assert objects["logical_shapes"] == {"model": {"step": []}}
    assert objects["global_steps"] == 17
    assert objects["gdcp_objects_version"] == objects["world_size"] == 1
    assert objects["framework"] == state.framework
    for name, sizes in objects["file_bytes"].items():
        assert sizes == {
            path.name: path.stat().st_size
            for path in (tmp_path / name).glob(f"*.{fmt}")
        }
    assert not list(tmp_path.glob("*/objects.json"))
    optimizer.objects["param_groups"] = []
    result = core.load(tmp_path, state, ctx, backend=options.get("backend"))
    assert isinstance(result, gb.Ok), result
    assert optimizer.objects["param_groups"][0]["betas"] == (0.9, 0.99)


def test_reshaped_column_shards_restore_from_published_view(tmp_path):
    from gdtensor.tag import WorldSize, ConstantOne
    from gdtensor_conn.models import build_layout
    from tests.support.gdcp import assert_ok, collective
    from tests.support.gdcp_reader import independent_reader

    class ColumnPolicy:
        def plan(self, component, world):
            source = component.table.named_d_tensors[0]
            meta = source.d_tensor.global_tensor_meta
            outer = gb.SlotOuterProductMesh(
                gb.ArrangedMesh(ConstantOne(1)),
                gb.LiteralMesh(list(range(world)), WorldSize(world)),
            )
            mesh = gb.SlicedMesh(
                gb.ReshapedMesh(outer, [world, 1]), [gb.Slice(None, None, -1), None]
            )
            naive = gb.NaiveDTensor(
                gb.GlobalTensorMeta(
                    list(reversed(meta.global_shape)), meta.dtype, meta.itemsize
                ),
                [gb.Shard(1), gb.Replicate()],
                mesh,
            )
            table = gb.DTensorTable(
                [
                    gb.NamedDTensor(
                        source.global_tensor_id,
                        gb.ReshapedDTensor(naive, meta.global_shape),
                    )
                ]
            )
            return table, build_layout(
                table,
                world,
                "safetensors",
                lambda row, rank, named: f"{rank}.safetensors",
            )

    def save_custom(path, state, ctx, **kwargs):
        return core.save(path, state, ctx, policy=ColumnPolicy(), **kwargs)

    source, target = [
        numpy_checkpoint(2, initialized=initialized) for initialized in (True, False)
    ]
    for fixture in [source, target]:
        fixture.table.named_d_tensors = [
            row
            for row in fixture.table.named_d_tensors
            if row.global_tensor_id == "weight"
        ]
    assert_ok(collective(save_custom, tmp_path, source))
    records, _, _ = independent_reader(tmp_path)
    assert (
        records["model"]["weight"]["data"]
        == source.values["model"]["weight"].tobytes().hex()
    )
    assert_ok(collective(core.load, tmp_path, target))
    for rank in range(2):
        assert (
            source.fabrics["model"].buffers[rank]["weight"]
            == target.fabrics["model"].buffers[rank]["weight"]
        ).all()
