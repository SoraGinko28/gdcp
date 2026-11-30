"""Resolve GDCP adapter internals used by the independent CPU pattern oracle."""

from importlib import import_module

from gdcp.state import RankContext


def _symbol(module, name):
    try:
        return getattr(import_module(module), name)
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            f"GDCP CPU fixture requires {module}.{name}; check GDCP revision"
        ) from exc


def component_request(component, tensors, rank, world):
    adapter = "gdcp.adapters.fsdp2"
    build = _symbol(adapter, "_component")
    return build(component, tensors, {}, RankContext(rank, world)).data_request


def state_tensors(model, optimizer, state, rank, world):
    adapter = "gdcp.adapters.fsdp2"
    result = {"model": _symbol(adapter, "_model_values")(model)}
    if optimizer is not None:
        instance = _symbol(adapter, "FSDP2Adapter")()
        describe = getattr(instance, "describe", None)
        if describe is None:
            raise RuntimeError(
                f"GDCP CPU fixture requires {adapter}.FSDP2Adapter.describe"
            )
        describe(state, RankContext(rank, world))
        result["optimizer"] = _symbol(adapter, "_optimizer_values")(
            instance.optimizer_state
        )[0]
    return result
