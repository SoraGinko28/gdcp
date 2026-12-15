"""Real FSDP2 state dictionaries and per-rank torch serialization."""

from collections import defaultdict
from collections.abc import Callable, Mapping
from functools import partial
from math import prod
from typing import TypeVar, cast

import torch
from torch.distributed.checkpoint.state_dict import (
    get_optimizer_state_dict,
)
from torch.distributed.tensor import (
    DTensor,
    Replicate as TorchReplicate,
    Shard as TorchShard,
)

try:
    from torch.distributed.fsdp import FSDPModule
except ImportError:  # PyTorch 2.5
    from torch.distributed._composable.fsdp import FSDPModule

from gdtensor.builder import (
    ArrangedMesh,
    GlobalTensorMeta,
    NaiveDTensor,
    Replicate,
    Shard,
    StridedShard,
)
from gdtensor.tag import WorldSize

from ..state import CheckpointState
from . import _torch_runtime, optimizer_state as _optim
from ._torch_runtime import (
    TorchAccessor as TorchAccessor,
    _DTYPES as _DTYPES,
    _compute_mesh as _compute_mesh,
    _context as _context,
    _finish as _finish,
    _latest_step as _latest_step,
    _load_agreement_options as _load_agreement_options,
    _load_format as _load_format,
    _local_mesh as _local_mesh,
    _prepare_accessor as _prepare_accessor,
    _require_readable_storage as _require_readable_storage,
    _save_agreement_options as _save_agreement_options,
    _unwrap as _unwrap,
)
from .torch_placements import is_strided, strided_parts

_NO_EXTRA_STATE = object()


T = TypeVar("T")


def _collective(ctx, action: Callable[[], T]) -> T:
    return _torch_runtime._collective(ctx, action, label="FSDP2 state preparation")


def _validate_state(state, *, common_only):
    if not isinstance(state, dict):
        raise TypeError("checkpoint_state must be a dict")
    unknown = state.keys() - {"model", "optimizer", "extra_state"}
    if unknown:
        raise NotImplementedError(f"checkpoint_state key {sorted(unknown)[0]}")
    extra = state.get("extra_state")
    if isinstance(extra, dict) and "loader_ckpt" in extra:
        raise NotImplementedError("loader_ckpt")
    if common_only:
        return
    if "optimizer" in state and "model" not in state:
        raise ValueError("optimizer requires model for parameter names")
    if "model" in state and not isinstance(state["model"], FSDPModule):
        raise TypeError("model must be one FSDP2 fully_shard module")
    if "optimizer" in state and not isinstance(
        state["optimizer"], torch.optim.Optimizer
    ):
        raise TypeError("optimizer must be a torch.optim.Optimizer")


def _describe_tensor(key, tensor, ctx, replicated_mesh=None, *, templates=None):
    if tensor.dtype not in _DTYPES:
        raise NotImplementedError(f"{key}: unsupported real dtype {tensor.dtype}")
    meta = GlobalTensorMeta(
        list(tensor.shape) or [1], _DTYPES[tensor.dtype], tensor.element_size()
    )
    if templates is None:
        templates = {}
    distributed = isinstance(tensor, DTensor)
    device_mesh = tensor.device_mesh if distributed else replicated_mesh
    mesh_key = id(device_mesh)
    if mesh_key not in templates:
        if device_mesh is None:
            mesh = ArrangedMesh(WorldSize(ctx.world_size))
        else:
            if device_mesh.ndim not in (1, 2, 3):
                raise NotImplementedError(
                    f"{key}: expected a device mesh with one to three axes"
                )
            ranks = device_mesh.mesh
            mesh = _compute_mesh(key, ranks.reshape(-1).tolist(), ranks.shape, ctx)
        templates[mesh_key] = mesh
    mesh = templates[mesh_key]
    if not distributed:
        # CPU AdamW steps use the parameter's replica topology for I/O.
        ndim = device_mesh.ndim if device_mesh is not None else 1
        if ("replica", ndim) not in templates:
            templates["replica", ndim] = (Replicate(),) * ndim
        return NaiveDTensor(meta, templates["replica", ndim], mesh)

    # PyTorch versions differ in equality between Shard and _StridedShard.
    # Include the concrete type, split factor and validation dimensionality.
    signature = tuple(
        (type(p), *strided_parts(p))
        if is_strided(p)
        else (type(p), p.dim)
        if type(p) is TorchShard
        else type(p)
        for p in tensor.placements
    )
    placement_key = tensor.ndim, signature
    if placement_key not in templates:
        templates[placement_key] = tuple(
            _torch_placement(key, p, tensor.ndim) for p in tensor.placements
        )
    # The constructor copies the list. Each row owns its layout, so submesh
    # writer selection can replace its mesh without modifying shared nodes.
    return NaiveDTensor(meta, templates[placement_key], mesh, torch_d_tensor=tensor)


def _torch_placement(key, placement, ndim):
    if isinstance(placement, TorchReplicate):
        return Replicate()
    if is_strided(placement):
        dim, factor = strided_parts(placement)
        if 0 <= dim < ndim and factor >= 1:
            return StridedShard(dim, factor)
    if type(placement) is TorchShard and 0 <= placement.dim < ndim:
        return Shard(placement.dim)
    raise NotImplementedError(f"{key}: unsupported placement {placement!r}")


def _select_submesh_writers(state, ctx):
    return _torch_runtime._select_submesh_writers(
        state, ctx, metadata_hook=_optimizer_submesh_metadata, collective_fn=_collective
    )


def _optimizer_submesh_metadata(state, key, reports, ctx):
    component_name, tensor_id = key
    if component_name != "optimizer":
        return
    component = next(
        component for component in state.components if component.name == component_name
    )
    schema = component.objects.get(_optim.SCHEMA_KEY)
    if schema is None:
        return
    fields = schema["fields"]
    names = sorted(fields, key=len, reverse=True)
    name = next(
        (name for name in names if tensor_id.startswith(f"state.{name}.")), None
    )
    if name is None:
        raise ValueError(f"optimizer state has no model parameter for {tensor_id}")
    field = tensor_id[len(name) + 7 :]
    record = fields[name][field]["layout"]
    if record["kind"] == "independent":
        record["checkpoint_ranks"] = list(ctx.global_ranks or range(ctx.world_size))
        record["mesh_groups"] = sorted(
            {
                tuple(
                    (ctx.global_ranks or tuple(range(ctx.world_size)))[rank]
                    for rank in ranks
                )
                for report in reports
                for ranks, _ in [report[key]]
            }
        )


def _component(
    name,
    tensors,
    objects,
    ctx,
    scalar_meshes=None,
    *,
    data_accessor=None,
    loading=False,
):
    return _torch_runtime.build_component(
        name,
        tensors,
        objects,
        ctx,
        scalar_meshes,
        describe=partial(_describe_tensor, templates={}),
        aliases=objects.get("aliases", {}) if name == "model" else {},
        data_accessor=data_accessor,
        loading=loading,
    )


def _optimizer_values(state):
    tensors, objects, paths = {}, {"param_groups": state["param_groups"]}, {}
    if _optim.SCHEMA_KEY in state:
        objects[_optim.SCHEMA_KEY] = state[_optim.SCHEMA_KEY]
    for fqn, fields in state["state"].items():
        _optimizer_fields(fqn, fields, tensors, objects, paths)
    return tensors, objects, paths


def _optimizer_fields(fqn, fields, tensors, objects, paths):
    for field, value in fields.items():
        key = f"state.{fqn}.{field}"
        if key in paths:
            raise ValueError(
                f"optimizer state key collision for {key!r}: {paths[key]!r} and {(fqn, field)!r}"
            )
        paths[key] = fqn, field
        target = tensors if isinstance(value, torch.Tensor) else objects
        target[key] = value


def _model_aliases(model):
    canonical, aliases = {}, {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        first = canonical.setdefault(id(parameter), name)
        if name != first:
            aliases[name] = first
    return aliases


def _model_values(model):
    state = model.state_dict()
    if any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise NotImplementedError("model state_dict contains non-tensor values")
    aliases = _model_aliases(model)
    return {key: tensor for key, tensor in state.items() if key not in aliases}


def _optimizer_tensor(fqn, field, tensor, parameter):
    if isinstance(tensor, DTensor):
        if tensor.ndim == 0 and not all(
            isinstance(p, TorchReplicate) for p in tensor.placements
        ):
            raise ValueError(f"state.{fqn}.{field}: scalar state must be replicated")
        return tensor
    if tensor.ndim == 0:
        return tensor
    if isinstance(parameter, DTensor) and tensor.shape == parameter.to_local().shape:
        return DTensor.from_local(
            tensor,
            parameter.device_mesh,
            parameter.placements,
            run_check=False,
            shape=parameter.shape,
            stride=parameter.stride(),
        )
    return tensor


def _validate_optimizer_tensors(model, state, ctx=None):
    parameters = dict(model.named_parameters())
    for fqn, fields in state["state"].items():
        if fqn not in parameters:
            raise ValueError(f"optimizer state has no model parameter {fqn}")
        state["state"][fqn] = _validate_optimizer_fields(fqn, fields, parameters[fqn])


def _validate_optimizer_fields(fqn, fields, parameter):
    if not isinstance(fields, Mapping):
        raise NotImplementedError(
            f"state.{fqn}: nested optimizer state; expected a flat mapping"
        )
    fields = dict(fields)
    if len({str(field) for field in fields}) != len(fields):
        raise ValueError(f"state.{fqn}: optimizer state key collision")
    for field, value in fields.items():
        if not isinstance(field, str):
            raise TypeError(
                f"state.{fqn}.{field}: optimizer field name must be a string"
            )
        if isinstance(value, torch.Tensor):
            fields[field] = _optimizer_tensor(fqn, field, value, parameter)
        elif not isinstance(value, _optim.SCALARS):
            raise NotImplementedError(f"state.{fqn}.{field}: nested optimizer state")
    return fields


def _restore_objects(state, paths, objects):
    state["param_groups"] = objects["param_groups"]
    for key, value in objects.items():
        if key not in {"param_groups", _optim.SCHEMA_KEY}:
            fqn, field = paths[key]
            state["state"][fqn][field] = value


def _validate_adamw_step(fqn, fields):
    step = fields.get("step")
    if not fields or isinstance(step, torch.Tensor):
        return
    try:
        float(step)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"optimizer state for {fqn} has an invalid step") from exc


def _prepare_optimizer_state(model, optimizer, state, objects, paths):
    """Prepare FSDP2's FQN state without casting or duplicating its tensors.

    Unlike FSDP1, FSDP2 retains the original Parameter objects, so the FQN map
    directly identifies optimizer slots. The normal optimizer loader would
    allocate bf16 copies of every fp32 master and moment before installing
    them, both losing precision and exceeding large-checkpoint memory bounds.
    """
    expected = {"param_groups"} | {
        key
        for key, (fqn, field) in paths.items()
        if not isinstance(state["state"][fqn][field], torch.Tensor)
    }
    if _optim.SCHEMA_KEY in state:
        expected.add(_optim.SCHEMA_KEY)
    if objects.keys() != expected:
        key = sorted(objects.keys() ^ expected)[0]
        raise ValueError(f"optimizer: objects key mismatch for {key}")
    for key in expected - {"param_groups", _optim.SCHEMA_KEY}:
        if not isinstance(objects[key], (bool, int, float, str, type(None))):
            raise ValueError(f"optimizer: unsupported non-tensor object {key}")

    parameters = dict(model.named_parameters())
    groups = _optimizer_groups(
        objects["param_groups"], state["param_groups"], parameters
    )
    _restore_objects(state, paths, objects)
    return _optimizer_installation(optimizer, state, groups, parameters)


def _optimizer_installation(optimizer, state, groups, parameters):
    if type(optimizer).__setstate__ is torch.optim.AdamW.__setstate__:
        for fqn, fields in state["state"].items():
            _validate_adamw_step(fqn, fields)
    slots = defaultdict(
        dict,
        {parameters[fqn]: dict(fields) for fqn, fields in state["state"].items()},
    )
    return {"state": slots, "param_groups": groups}


def _optimizer_group_key(group):
    if not isinstance(group, dict) or not isinstance(group.get("params"), list):
        raise ValueError("optimizer parameter group must contain a params list")
    names = group["params"]
    if any(not isinstance(name, str) for name in names):
        raise ValueError("optimizer parameter group must contain parameter names")
    return tuple(sorted(names))


def _validate_optimizer_groups(saved, current):
    if not isinstance(saved, list):
        raise ValueError("optimizer param_groups must be a list")
    if len(saved) != len(current):
        raise ValueError("optimizer parameter group count does not match")
    saved_keys = {_optimizer_group_key(group) for group in saved}
    current_keys = {_optimizer_group_key(group) for group in current}
    if len(saved_keys) != len(saved) or len(current_keys) != len(current):
        raise ValueError(
            "optimizer parameter group matching is ambiguous: duplicate membership"
        )
    if saved_keys != current_keys:
        raise ValueError("optimizer parameter group members do not match")


def _optimizer_groups(saved, current, parameters):
    _validate_optimizer_groups(saved, current)
    return [
        dict(
            group,
            params=[parameters[name] for name in group["params"]],
            param_names=list(group["params"]),
        )
        for group in saved
    ]


def _named_optimizer_groups(optimizer, names):
    return [
        dict(group, params=[names[parameter] for parameter in group["params"]])
        for group in optimizer.param_groups
    ]


def _install_optimizer_state(model, optimizer, state):
    """Install a state dictionary read by PyTorch's native DCP loader."""
    parameters = dict(model.named_parameters())
    names = {parameter: name for name, parameter in parameters.items()}
    current = _named_optimizer_groups(optimizer, names)
    groups = _optimizer_groups(state["param_groups"], current, parameters)
    _set_optimizer_state(
        optimizer, _optimizer_installation(optimizer, state, groups, parameters)
    )


def _set_optimizer_state(optimizer, state):
    # __setstate__ initializes optimizer internals and may impose class defaults
    # (AdamW forces decoupled_weight_decay). Saved group options are authoritative.
    groups = [dict(settings) for settings in state["param_groups"]]
    optimizer.__setstate__(state)
    optimizer.param_groups = groups


def _optimizer_field_schema(key, value, parameter, ctx):
    if not isinstance(value, torch.Tensor):
        return {"kind": "scalar"}
    try:
        layout = _optim._layout(value, parameter)
    except NotImplementedError as exc:
        raise NotImplementedError(f"{key}: {exc}") from exc
    if layout["kind"] == "independent":
        layout["checkpoint_ranks"] = list(ctx.global_ranks or range(ctx.world_size))
    return {
        "kind": "tensor",
        "shape": list(value.shape),
        "dtype": str(value.dtype).removeprefix("torch."),
        # A distributed state's restoration device follows its mesh. Local
        # storage may be supplied by an accessor independently of that mesh.
        "device": value.device_mesh.device_type
        if isinstance(value, DTensor)
        else value.device.type,
        "layout": layout,
    }


def _optimizer_schema(model, state, optimizer_class, ctx):
    parameters = dict(model.named_parameters())
    fields = {
        name: {
            str(field): _optimizer_field_schema(
                f"state.{name}.{field}", value, parameters[name], ctx
            )
            for field, value in values.items()
        }
        for name, values in state["state"].items()
    }
    return {"version": 1, "class": optimizer_class, "fields": fields}


def _expected_optimizer_fields(optimizer, group):
    if isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)):
        fields = {"step", "exp_avg", "exp_avg_sq"}
        if group.get("amsgrad"):
            fields.add("max_exp_avg_sq")
        return fields
    if isinstance(optimizer, torch.optim.SGD):
        return {"momentum_buffer"} if group.get("momentum", 0) else set()
    if isinstance(optimizer, torch.optim.Adagrad):
        return {"step", "sum"}
    if isinstance(optimizer, torch.optim.RMSprop):
        fields = {"step", "square_avg"}
        if group.get("momentum", 0):
            fields.add("momentum_buffer")
        if group.get("centered"):
            fields.add("grad_avg")
        return fields
    return None


def _validate_optimizer_class(optimizer, current, groups, schema):
    if schema.get("version") != 1 or not isinstance(schema.get("fields"), dict):
        raise ValueError("invalid optimizer layout metadata")
    saved_class, target_class = schema.get("class"), _optim.class_name(optimizer)
    if saved_class == target_class:
        return
    targets = {_optimizer_group_key(g): g for g in current["param_groups"]}
    compatible = all(
        _optimizer_class_group_matches(
            optimizer,
            current,
            saved_group,
            targets[_optimizer_group_key(saved_group)],
            schema,
        )
        for saved_group in groups
    )
    if not compatible:
        raise ValueError(
            f"optimizer class mismatch: saved {saved_class}, target {target_class}; field sets or group option keys differ"
        )


def _optimizer_class_group_matches(optimizer, current, saved, target, schema):
    if saved.keys() - {"param_names"} != target.keys() - {"param_names"}:
        return False
    expected = _expected_optimizer_fields(optimizer, target)
    for name in saved["params"]:
        target_fields = current["state"].get(name)
        saved_fields = set(schema["fields"].get(name, {}))
        wanted = (
            set(target_fields)
            if target_fields
            else (expected if saved_fields else set())
        )
        if wanted is None or saved_fields != wanted:
            return False
    return True


def _native_optimizer_schema(
    parameters, groups, field_keys, tensors, objects, optimizer, *, saved_class=None
):
    # Native DCP has tensor metadata but no GDCP layout recipes. A native
    # parameter-shaped slot follows its parameter; differently shaped native
    # slots need an existing destination DTensor to prescribe a new layout.
    names = sorted(parameters, key=len, reverse=True)
    fields = {}
    for key in field_keys:
        if not key.startswith("state."):
            continue
        name = next((name for name in names if key.startswith(f"state.{name}.")), None)
        if name is None:
            raise ValueError(f"optimizer state has no model parameter for {key}")
        field = key[len(name) + 7 :]
        record = (
            _native_optimizer_tensor_schema(tensors[key], parameters[name])
            if key in tensors
            else {"kind": "scalar"}
        )
        fields.setdefault(name, {})[field] = record
    if saved_class is not None:
        return {"version": 1, "class": saved_class, "fields": fields}
    for saved_group in groups:
        _validate_native_optimizer_fields(optimizer, saved_group, fields)
    # Native checkpoints do not record a class. Group option keys still catch
    # SGD/Adam incompatibility before any destination buffers are touched.
    target_groups = optimizer.param_groups
    if (
        groups
        and target_groups
        and groups[0].keys() - {"params", "param_names"}
        and groups[0].keys() - {"params", "param_names"}
        != target_groups[0].keys() - {"params", "param_names"}
    ):
        raise ValueError(
            f"optimizer class mismatch: saved native optimizer (group keys {sorted(groups[0].keys())}), target {_optim.class_name(optimizer)}"
        )
    return {"version": 1, "class": _optim.class_name(optimizer), "fields": fields}


def _native_optimizer_tensor_schema(info, parameter):
    shape = info.get("logical_shape", info["shape"])
    dtype = info["dtype"]
    dtype = next(
        (str(t).removeprefix("torch.") for t, code in _DTYPES.items() if code == dtype),
        dtype.removeprefix("torch."),
    )
    layout = (
        {"kind": "parameter"}
        if list(parameter.shape) == shape
        else {"kind": "replicate"}
    )
    if shape and prod(shape) == parameter.numel():
        layout = {"kind": "reshape"}
    return {
        "kind": "tensor",
        "shape": shape,
        "dtype": dtype,
        "layout": layout,
        "device": "cpu" if not shape else parameter.device.type,
    }


def _validate_native_optimizer_fields(optimizer, group, fields):
    expected = _expected_optimizer_fields(optimizer, group)
    if expected is None:
        return
    for name in group["params"]:
        missing = expected - fields[name].keys() if name in fields else set()
        if missing:
            raise ValueError(
                f"native DCP missing keys: state.{name}.{sorted(missing)[0]}"
            )


def _validate_native_current_fields(current, field_keys, saved_fields):
    # Entirely absent parameter state is a valid lazy checkpoint and replaces
    # any warmed destination slots. A saved parameter must still contain every
    # destination field, including custom fields unknown to the optimizer class.
    wanted = {
        f"state.{name}.{field}"
        for name, fields in current["state"].items()
        if name in saved_fields
        for field in fields
    }
    missing = wanted - field_keys
    if missing:
        raise ValueError(f"native DCP missing keys: {sorted(missing)[0]}")


def _fresh_adamw_slots(parameter, group, *, amsgrad):
    scalar_dtype = torch.get_default_dtype()
    if group["fused"] or scalar_dtype != torch.float64:
        scalar_dtype = torch.float32
    device = parameter.device if group["capturable"] or group["fused"] else "cpu"
    slots = {
        "step": torch.empty((), dtype=scalar_dtype, device=device),
        "exp_avg": torch.empty_like(parameter),
        "exp_avg_sq": torch.empty_like(parameter),
    }
    if amsgrad:
        slots["max_exp_avg_sq"] = torch.empty_like(parameter)
    return slots


def _load_adamw_slots(parameters, target, groups, field_keys):
    current = target["state"]
    target_groups = {
        _optimizer_group_key(group): group for group in target["param_groups"]
    }
    # Only a parameter with saved state should acquire AdamW slots. Keep
    # all expected fields on active parameters so incomplete records fail.
    active = {
        key[6:].rsplit(".", 1)[0] for key in field_keys if key.startswith("state.")
    }
    # Subclasses can have additional field names containing dots. The
    # live schema supplies their exact parameter/field boundary.
    active.update(
        name
        for name, fields in current.items()
        if any(f"state.{name}.{field}" in field_keys for field in fields)
    )
    slots = {}
    for saved_group in groups:
        settings = {
            **target_groups[_optimizer_group_key(saved_group)],
            **saved_group,
        }
        for name in (p for p in saved_group["params"] if p in active):
            fields = current.get(name)
            slots[name] = (
                dict(fields)
                if fields
                else _fresh_adamw_slots(
                    parameters[name],
                    settings,
                    amsgrad=saved_group.get(
                        "amsgrad", f"state.{name}.max_exp_avg_sq" in field_keys
                    ),
                )
            )
    return slots


class FSDP2Adapter:
    def __init__(self, *, loading=False, common_only=False, data_accessor=None):
        self.loading, self.common_only = loading, common_only
        self.data_accessor = data_accessor
        self.model_state: dict | None = None
        self.optimizer_state: dict | None = None
        self.optimizer_paths = {}
        self.model_aliases = {}
        self.loaded_optimizer = None
        self.loaded_model = None
        self.loaded_extra = _NO_EXTRA_STATE

    def describe(self, checkpoint_state, ctx):
        _validate_state(checkpoint_state, common_only=self.common_only)
        state = CheckpointState()
        if not self.common_only:
            self._components(checkpoint_state, state, ctx)
        if "extra_state" in checkpoint_state or self.common_only:
            state.rank_state["extra_state"] = self._extra(checkpoint_state)
        return state

    def _components(self, checkpoint_state, state, ctx):
        if "model" in checkpoint_state:
            self.model_aliases = _model_aliases(checkpoint_state["model"])
            self.model_state = _model_values(checkpoint_state["model"])
            objects = {"aliases": self.model_aliases} if self.model_aliases else {}
            state.components.append(
                _component(
                    "model",
                    self.model_state,
                    objects,
                    ctx,
                    data_accessor=self.data_accessor,
                    loading=self.loading,
                )
            )
        if "optimizer" in checkpoint_state:
            self._optimizer(checkpoint_state, state, ctx)
        if self.loading:
            state.components.sort(key=lambda component: component.name != "optimizer")

    def _optimizer(self, checkpoint_state, state, ctx):
        model, optimizer = checkpoint_state["model"], checkpoint_state["optimizer"]
        self.optimizer_class = _optim.class_name(optimizer)
        if optimizer.state:
            values = cast(dict, get_optimizer_state_dict(model, optimizer))
            values = {
                **values,
                "state": {
                    name: dict(fields) for name, fields in values["state"].items()
                },
            }
        else:
            # PyTorch materializes an empty optimizer by calling step(). A
            # checkpoint must preserve lazy state and never advance training.
            names = {p: name for name, p in model.named_parameters()}
            values = {
                "state": {},
                "param_groups": _named_optimizer_groups(optimizer, names),
            }
        self.optimizer_state = values
        if self.loading:
            _validate_optimizer_tensors(model, values)
        # Load buffers depend on which parameters had state when saved.
        component = (
            _component("optimizer", {}, {}, ctx)
            if self.loading
            else self._optimizer_component(model, ctx)
        )
        state.components.append(component)

    def optimizer_validator(self, checkpoint_state, state, ctx):
        if self.optimizer_state is None:
            return None
        return partial(self.prepare_optimizer, checkpoint_state, state, ctx)

    def prepare_optimizer(
        self,
        checkpoint_state,
        state,
        ctx,
        groups,
        field_keys,
        objects=None,
        tensor_schema=None,
    ):
        assert self.optimizer_state is not None
        _validate_optimizer_groups(groups, self.optimizer_state["param_groups"])
        model = checkpoint_state["model"]
        parameters = dict(model.named_parameters())
        objects = objects or {}
        schema = objects.get(_optim.SCHEMA_KEY)
        optimizer = checkpoint_state["optimizer"]
        if (
            schema is None
            and tensor_schema is not None
            and tensor_schema.get("__native__")
        ):
            schema = _native_optimizer_schema(
                parameters, groups, field_keys, tensor_schema, objects, optimizer
            )
            _validate_native_current_fields(
                self.optimizer_state, field_keys, schema["fields"]
            )
        if (
            schema is None
            and tensor_schema is not None
            and not isinstance(optimizer, torch.optim.AdamW)
        ):
            schema = _native_optimizer_schema(
                parameters,
                groups,
                field_keys,
                tensor_schema,
                objects,
                optimizer,
                saved_class="torch.optim.adamw.AdamW",
            )
        if schema is not None:
            _validate_optimizer_class(
                checkpoint_state["optimizer"], self.optimizer_state, groups, schema
            )
            slots = _optim.load_slots(
                parameters, self.optimizer_state, schema, objects, ctx
            )
        elif isinstance(optimizer, torch.optim.AdamW):
            slots = _load_adamw_slots(
                parameters, self.optimizer_state, groups, field_keys
            )
        else:
            raise ValueError(
                "optimizer class mismatch: saved torch.optim.AdamW (legacy), "
                f"target {_optim.class_name(optimizer)}; legacy checkpoint lacks a generic field schema"
            )
        self.optimizer_state = {"param_groups": groups, "state": slots}
        if _optim.SCHEMA_KEY in objects:
            self.optimizer_state[_optim.SCHEMA_KEY] = schema
        component = self._optimizer_component(model, ctx)
        # Loading always orders the optimizer first.
        state.components[0] = component
        return component

    def _optimizer_component(self, model, ctx):
        assert self.optimizer_state is not None
        _validate_optimizer_tensors(model, self.optimizer_state, ctx)
        if not self.loading:
            self.optimizer_state[_optim.SCHEMA_KEY] = _optimizer_schema(
                model, self.optimizer_state, self.optimizer_class, ctx
            )
        tensors, objects, self.optimizer_paths = _optimizer_values(self.optimizer_state)
        parameters = dict(model.named_parameters())
        scalar_meshes = {
            key: p.device_mesh
            for key, value in tensors.items()
            if value.ndim == 0
            and isinstance(p := parameters[self.optimizer_paths[key][0]], DTensor)
            and p.device_mesh.size() < ctx.world_size
        }
        component = _component(
            "optimizer",
            tensors,
            objects,
            ctx,
            scalar_meshes,
            data_accessor=self.data_accessor,
            loading=self.loading,
        )
        return component

    def _extra(self, checkpoint_state):
        if self.loading:
            return b""
        return _torch_runtime.encode_extra_state(checkpoint_state["extra_state"])

    def prepare_restore(self, checkpoint_state, objects):
        if self.model_state is not None:
            self._prepare_model(objects.get("model", {}))
        if self.optimizer_state is not None:
            self.loaded_optimizer = _prepare_optimizer_state(
                checkpoint_state["model"],
                checkpoint_state["optimizer"],
                self.optimizer_state,
                objects.get("optimizer", {}),
                self.optimizer_paths,
            )

    def prepare_rank_state(self, blobs):
        if "extra_state" in blobs:
            self.loaded_extra = _torch_runtime.decode_extra_state(blobs["extra_state"])

    def _prepare_model(self, objects):
        assert self.model_state is not None
        complete = dict(self.model_state)
        if objects.keys() - {"aliases"}:
            raise ValueError("model: unexpected checkpoint objects")
        aliases = objects.get("aliases", self.model_aliases)
        if aliases != self.model_aliases:
            raise ValueError("model tied parameter aliases do not match the checkpoint")
        complete.update({alias: complete[name] for alias, name in aliases.items()})
        self.loaded_model = complete

    def restore(self, checkpoint_state, _loaded):
        if self.loaded_optimizer is not None:
            _set_optimizer_state(checkpoint_state["optimizer"], self.loaded_optimizer)
        if self.loaded_model is not None:
            checkpoint_state["model"].load_state_dict(self.loaded_model, strict=True)
        if self.loaded_extra is not _NO_EXTRA_STATE:
            checkpoint_state["extra_state"] = self.loaded_extra


def _verify_model_replicas(components, ctx):
    _torch_runtime._verify_replicas(
        components,
        ctx,
        component_name="model",
        is_ambiguous=lambda _key, value: not isinstance(value, DTensor),
        mismatch_message=(
            "plain model tensor differs across ranks; use a DTensor with a real "
            "placement, store per-rank values in extra_state, or save with "
            "allow_divergent_model_replicas=True"
        ),
        collective_fn=_collective,
    )


def _verify_optimizer_replicas(state, ctx):
    _torch_runtime._verify_replicas(
        state.components,
        ctx,
        component_name="optimizer",
        is_ambiguous=lambda _key, value: (
            bool(value.ndim) and not isinstance(value, DTensor)
        ),
        mismatch_message="plain optimizer state differs across ranks; state needs to be a DTensor",
        collective_fn=_collective,
    )


def _prepare_save_state(
    checkpoint_state, ctx, route, dtype, data_accessor, check_model
):
    if route == "HF weights":
        from .hf import _prepare_save

        return _prepare_save(checkpoint_state, dtype, ctx, check_model=check_model)
    return (
        FSDP2Adapter(data_accessor=data_accessor).describe(checkpoint_state, ctx),
        None,
        None,
    )


def save_checkpoint(
    path,
    checkpoint_state,
    global_steps=None,
    *,
    checkpoint_format="safetensors",
    hf_dtype=None,
    max_shard_size=None,
    process_group=None,
    data_accessor=None,
    allow_divergent_model_replicas=False,
    _preflight=None,
):
    return _torch_runtime.save_checkpoint(
        path,
        checkpoint_state,
        global_steps,
        checkpoint_format=checkpoint_format,
        hf_dtype=hf_dtype,
        max_shard_size=max_shard_size,
        process_group=process_group,
        data_accessor=data_accessor,
        allow_divergent_model_replicas=allow_divergent_model_replicas,
        _preflight=_preflight,
        context_fn=_context,
        prepare_save_state=_prepare_save_state,
        collective_fn=_collective,
        verify_model_replicas=_verify_model_replicas,
        verify_optimizer_replicas=_verify_optimizer_replicas,
        select_submesh_writers=_select_submesh_writers,
        finish_fn=_finish,
    )


def load_checkpoint(
    path,
    checkpoint_state,
    common_only=False,
    *,
    process_group=None,
    data_accessor=None,
    _preflight=None,
):
    return _torch_runtime.load_checkpoint(
        path,
        checkpoint_state,
        common_only,
        process_group=process_group,
        data_accessor=data_accessor,
        _preflight=_preflight,
        context_fn=_context,
        adapter_factory=FSDP2Adapter,
        collective_fn=_collective,
        finish_fn=_finish,
    )
