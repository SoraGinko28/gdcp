"""Mesh reuse must preserve object identity, root locality and candidate order."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from gdcp.adapters import optimizer_state as opt


class Mesh:
    device_type = "cpu"

    def __init__(self, cells, names, root=None):
        self.mesh = torch.tensor(cells)
        self.mesh_dim_names = names
        self.root = self if root is None else root
        self._flatten_mapping = {}
        self.slices = {}
        self.slice_calls = 0

    def _get_root_mesh(self):
        return self.root

    def __getitem__(self, names):
        self.slice_calls += 1
        return self.slices[names]


def lookup(parameter, target, cache):
    return opt._matching_parameter_mesh(
        target.mesh.reshape(-1).tolist(),
        target.mesh.shape,
        target.mesh_dim_names,
        target.device_type,
        parameter,
        cache,
    )


def test_first_matching_mesh_order_and_named_slice_fallback(monkeypatch):
    root = Mesh([[0, 1], [2, 3]], ("dp", "tp"))
    other_root = Mesh([[0, 1], [2, 3]], ("dp", "tp"))
    parameter = Mesh([0, 1], ("tp",), root)
    first = Mesh([0, 2], ("dp",), root)
    second = Mesh([0, 2], ("dp",), root)
    unrelated = Mesh([0, 2], ("dp",), other_root)
    monkeypatch.setattr(opt, "DTensor", SimpleNamespace)
    cache = {
        "parameter_mesh_index": opt._parameter_mesh_index(
            SimpleNamespace(device_mesh=m) for m in (unrelated, first, second)
        )
    }
    assert lookup(parameter, parameter, cache) is parameter
    assert lookup(parameter, root, cache) is root
    assert lookup(parameter, first, cache) is first
    root._flatten_mapping["flat"] = second
    assert lookup(parameter, first, cache) is second
    assert lookup(first, first, cache) is first
    assert lookup(other_root, first, cache) is unrelated
    # Same names but different ordered ranks require a different slice.
    reversed_dp = Mesh([2, 0], ("dp",), root)
    root.slices[("dp",)] = reversed_dp
    assert lookup(parameter, reversed_dp, cache) is reversed_dp
    root.slices.clear()
    assert lookup(parameter, reversed_dp, cache) is reversed_dp
    assert root.slice_calls == 1
    assert lookup(parameter, Mesh([1, 3], ("dp",)), cache) is None
    assert lookup(parameter, Mesh([0, 2], None), cache) is None


@pytest.mark.parametrize("count", [64, 4096])
def test_mesh_lookup_cost_is_linear_in_populated_slots(monkeypatch, count):
    root = Mesh([[0, 1], [2, 3]], ("dp", "tp"))
    parameter = Mesh([0, 1], ("tp",), root)
    slot = Mesh([0, 2], ("dp",), root)
    tensors = [SimpleNamespace(device_mesh=m) for m in (parameter, slot, slot, slot)]
    monkeypatch.setattr(opt, "DTensor", SimpleNamespace)
    calls = 0
    signature = opt._mesh_signature

    def counted(mesh):
        nonlocal calls
        calls += 1
        return signature(mesh)

    monkeypatch.setattr(opt, "_mesh_signature", counted)
    cache = {"parameter_mesh_index": opt._parameter_mesh_index(tensors * count)}
    assert calls == 2
    for _ in range(3 * count):
        assert lookup(parameter, slot, cache) is slot
    assert calls <= 2 + 6 * count


@pytest.mark.parametrize("shape", [(2,), (1, 2)])
def test_independent_mesh_unwraps_new_groups(tmp_path, shape):
    torch.multiprocessing.spawn(_rebuild_wrapped_mesh, args=(tmp_path, shape), nprocs=2)


def _rebuild_wrapped_mesh(rank, tmp_path, shape):
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh

    dist.init_process_group(
        "gloo", init_method=(tmp_path / "store").as_uri(), rank=rank, world_size=2
    )
    try:
        root = DeviceMesh("cpu", [0, 1], mesh_dim_names=("parameter",))
        new_group = dist.new_group
        get_ranks = dist.get_process_group_ranks

        class Wrapper(dist.ProcessGroup):
            def __init__(self, group):
                super().__init__(group.rank(), group.size())
                self.group = group

            @property
            def group_name(self):
                raise RuntimeError("unnamed wrapper")

        def wrapped_group(**kwargs):
            group = new_group(**kwargs)
            return (
                Wrapper(Wrapper(group))
                if isinstance(group, dist.ProcessGroup)
                else group
            )

        def ranks(group):
            while isinstance(group, Wrapper):
                group = group.group
            return get_ranks(group)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(dist, "new_group", wrapped_group)
            mp.setattr(dist, "get_process_group_ranks", ranks)
            names = tuple(f"slot{i}" for i in range(len(shape)))
            layout = dict(mesh_ranks=[0, 1], mesh_shape=shape, mesh_dim_names=names)
            mesh = opt._independent_mesh(layout, root, None)
            assert mesh.mesh_dim_names == names and tuple(mesh.shape) == shape
            for axis, size in enumerate(shape):
                pg = mesh.get_group(axis)
                assert not isinstance(pg, Wrapper)
                assert get_ranks(pg) == ([rank] if size == 1 else [0, 1])
    finally:
        dist.destroy_process_group()
