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
