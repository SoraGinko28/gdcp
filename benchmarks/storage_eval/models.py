"""Model preset catalog, parametric overrides, and meta-device size estimation.

Supports offline dense models (tiny, 1b, 3b, 7b, 8b, 14b, 32b, 70b) and MoE
models (kimi-k2-tiny, kimi-k2-2l, kimi-k2-4l, kimi-k2), plus parametric layer,
hidden, expert, and tied-embedding overrides without downloading weights.
"""

from __future__ import annotations

import importlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch

from benchmarks.storage_eval.kimi_k2 import parameter_specs as kimi_parameter_specs
from benchmarks.storage_eval.model_builder import DTYPES, model_from_config

PACKAGE_ROOT = Path(__file__).resolve().parent
CONFIGS_DIR = PACKAGE_ROOT / "configs"

# Known GDCP safetensors plain-tensor boundary (~2-3 GiB triggers PyBytes error).
PLAIN_TENSOR_WARNING_BYTES = 2 << 30
# High tensor-count threshold where coordinator metadata RSS grows significantly.
HIGH_TENSOR_COUNT_WARNING = 50_000

MODEL_PRESETS: dict[str, dict[str, str]] = {
    "tiny": {
        "path": "configs/tiny",
        "family": "dense-qwen2-gqa-tied",
        "tier": "smoke",
        "description": "2L Qwen2 GQA tied smoke/reshard model",
    },
    "1b": {
        "path": "configs/1b",
        "family": "dense-llama-gqa-untied",
        "tier": "small",
        "description": "Llama-1B dense untied GQA",
    },
    "3b": {
        "path": "configs/3b",
        "family": "dense-qwen2-gqa-tied",
        "tier": "small",
        "description": "Qwen2.5-3B dense tied GQA",
    },
    "7b": {
        "path": "configs/7b",
        "family": "dense-qwen2-gqa-untied",
        "tier": "medium",
        "description": "Qwen2.5-7B dense untied GQA",
    },
    "8b": {
        "path": "configs/8b",
        "family": "dense-llama-gqa-untied",
        "tier": "medium",
        "description": "Llama3-8B dense untied GQA",
    },
    "14b": {
        "path": "configs/14b",
        "family": "dense-qwen2-gqa-untied",
        "tier": "large",
        "description": "Qwen2.5-14B dense untied GQA",
    },
    "32b": {
        "path": "configs/32b",
        "family": "dense-qwen2-gqa-untied",
        "tier": "large",
        "description": "Qwen2.5-32B dense untied GQA",
    },
    "70b": {
        "path": "configs/70b",
        "family": "dense-llama-gqa-untied",
        "tier": "xlarge",
        "description": "Llama3-70B dense untied GQA",
    },
    "110b": {
        "path": "configs/110b",
        "family": "dense-qwen2-gqa-untied",
        "tier": "xlarge",
        "description": "Qwen2-110B dense untied GQA (matches SharedFS 1.45 TiB full-state tier)",
    },
    "kimi-k2-tiny": {
        "path": "configs/kimi-k2-tiny",
        "family": "moe-kimi-k2",
        "tier": "smoke",
        "description": "2L Kimi-K2 MoE tiny (64 experts, 221 tensors)",
    },
    "kimi-k2-2l": {
        "path": "configs/kimi-k2-2l",
        "family": "moe-kimi-k2",
        "tier": "medium-moe",
        "description": "2L Kimi-K2 MoE (384 experts, 1,181 tensors)",
    },
    "kimi-k2-4l": {
        "path": "configs/kimi-k2-4l",
        "family": "moe-kimi-k2",
        "tier": "large-moe",
        "description": "4L Kimi-K2 MoE (384 experts, 3,513 tensors)",
    },
    "kimi-k2": {
        "path": "configs/kimi-k2",
        "family": "moe-kimi-k2",
        "tier": "xlarge-moe",
        "description": "61L Kimi-K2 MoE 1T-class (384 experts, 69,975 tensors)",
    },
}


@dataclass(frozen=True)
class ModelSpec:
    """Offline model configuration plus optional parametric scaling overrides."""

    config: str
    dtype: str = "bf16"
    num_layers: int | None = None
    hidden_size: int | None = None
    intermediate_size: int | None = None
    num_experts: int | None = None
    tie_word_embeddings: bool | None = None


def resolve_config_path(config: str | Path) -> Path:
    """Resolve a preset name or filesystem path to an offline config file/dir."""
    text = str(config)
    if text in MODEL_PRESETS:
        return (PACKAGE_ROOT / MODEL_PRESETS[text]["path"]).resolve()
    candidate = Path(text)
    if candidate.exists():
        return candidate.resolve()
    under_configs = CONFIGS_DIR / text
    if under_configs.exists():
        return under_configs.resolve()
    raise FileNotFoundError(
        f"Unknown model preset or missing config path: {config!r}. "
        f"Available presets: {', '.join(MODEL_PRESETS)}"
    )


def _load_raw_config(path: Path) -> dict:
    config_file = path if path.is_file() else path / "config.json"
    if not config_file.is_file():
        raise FileNotFoundError(f"Expected config.json at {config_file}")
    return json.loads(config_file.read_text())


def _apply_overrides(raw: dict, spec: ModelSpec) -> dict:
    updated = dict(raw)
    if spec.num_layers is not None:
        if spec.num_layers < 1:
            raise ValueError("num_layers must be positive")
        updated["num_hidden_layers"] = spec.num_layers
        if "layer_types" in updated and isinstance(updated["layer_types"], list):
            updated["layer_types"] = ["full_attention"] * spec.num_layers
        if "max_window_layers" in updated:
            updated["max_window_layers"] = spec.num_layers
    if spec.hidden_size is not None:
        if spec.hidden_size < 1:
            raise ValueError("hidden_size must be positive")
        updated["hidden_size"] = spec.hidden_size
        heads = updated.get("num_attention_heads")
        if heads and spec.hidden_size % heads != 0:
            raise ValueError(
                f"hidden_size ({spec.hidden_size}) must be divisible by "
                f"num_attention_heads ({heads})"
            )
    if spec.intermediate_size is not None:
        if spec.intermediate_size < 1:
            raise ValueError("intermediate_size must be positive")
        updated["intermediate_size"] = spec.intermediate_size
    if spec.num_experts is not None:
        if spec.num_experts < 1:
            raise ValueError("num_experts must be positive")
        if "n_routed_experts" not in updated:
            raise ValueError("num_experts override is only valid for MoE configs")
        updated["n_routed_experts"] = spec.num_experts
        if "num_experts_per_tok" in updated:
            updated["num_experts_per_tok"] = min(
                int(updated["num_experts_per_tok"]), spec.num_experts
            )
    if spec.tie_word_embeddings is not None:
        if updated.get("model_type") == "kimi_k2" and spec.tie_word_embeddings:
            raise ValueError(
                "Kimi K2 checkpoint fixture only supports untied embeddings"
            )
        updated["tie_word_embeddings"] = spec.tie_word_embeddings
    return updated


def resolved_model_config(spec: ModelSpec) -> dict:
    return _apply_overrides(_load_raw_config(resolve_config_path(spec.config)), spec)


def load_model_config(spec: ModelSpec):
    """Build an offline model config object with any parametric overrides.

    Native Llama, Qwen2, and Kimi-K2 presets use lightweight pure-Python
    configs so the suite runs without `transformers`. Other `model_type`
    entries fall back to `transformers.AutoConfig` when installed.
    """
    path = resolve_config_path(spec.config)
    raw = _apply_overrides(_load_raw_config(path), spec)
    kind = raw.get("model_type")
    if kind in ("llama", "qwen2", "kimi_k2"):
        return SimpleNamespace(**raw)
    transformers = importlib.import_module("transformers")
    kind_str = raw.pop("model_type")
    return transformers.AutoConfig.for_model(kind_str, **raw)


def _optimizer_multiplier(state: str, dtype_bytes: int) -> tuple[int, int]:
    """Return (extra_bytes_per_param, extra_tensors_per_param) for optimizer state."""
    if state == "model":
        return 0, 0
    if state == "adamw":
        # exp_avg (fp32) + exp_avg_sq (fp32) + scalar step
        return 8, 3
    if state == "adamw-master":
        # master_param (fp32) + exp_avg (fp32) + exp_avg_sq (fp32) + scalar step
        return 12, 4
    if state in ("sgd", "flat"):
        # momentum_buffer in parameter dtype
        return dtype_bytes, 1
    raise ValueError(f"Unknown checkpoint state: {state!r}")


def estimate_checkpoint(
    spec: ModelSpec,
    *,
    state: str = "model",
    checkpoint_format: str = "safetensors",
    world_size: int = 1,
    dp_replicate: int = 1,
    dp_shard: int | None = None,
    tp: int = 1,
    tp_style: str | None = None,
    placement_policy: str = "default",
) -> dict:
    """Estimate parameter counts, tensor counts, bytes, and risk warnings on meta."""
    if world_size < 1 or min(dp_replicate, tp) < 1:
        raise ValueError("World size and mesh dimensions must be positive")
    shard_count = (
        dp_shard if dp_shard is not None else world_size // (dp_replicate * tp)
    )
    if shard_count < 1 or dp_replicate * shard_count * tp != world_size:
        raise ValueError("Estimator mesh must match world size")
    if checkpoint_format not in ("hf", "dcp", "safetensors"):
        raise ValueError(f"Unknown checkpoint format {checkpoint_format!r}")
    if spec.dtype not in DTYPES:
        raise ValueError(f"Unknown dtype: {spec.dtype!r}")
    dtype = DTYPES[spec.dtype]
    dtype_bytes = torch.empty((), dtype=dtype).element_size()
    configuration = load_model_config(spec)

    if configuration.model_type == "kimi_k2":
        entries = [
            (name, shape) for name, shape, _ in kimi_parameter_specs(configuration)
        ]
    else:
        with torch.device("meta"):
            model = model_from_config(configuration, dtype)
        entries = [
            (name, tuple(param.shape)) for name, param in model.named_parameters()
        ]

    param_count = 0
    max_tensor_bytes = 0
    max_tensor_name = None
    max_entry_bytes = 0
    max_entry_name = None
    max_local_entry_bytes = 0
    has_empty_shards = False
    # Optimizer scalar entries are CPU fp32. Bulk moments and master weights
    # share the parameter geometry, with independently selected element widths.
    fields = [("", dtype_bytes)]
    if state in ("adamw", "adamw-master"):
        fields.extend([("exp_avg", 4), ("exp_avg_sq", 4)])
    if state == "adamw-master":
        fields.append(("master_param", 4))
    if state in ("sgd", "flat"):
        fields.append(("momentum_buffer", dtype_bytes))
    for name, shape in entries:
        numel = math.prod(shape)
        nbytes = numel * dtype_bytes
        param_count += numel
        if nbytes > max_tensor_bytes:
            max_tensor_bytes = nbytes
            max_tensor_name = name
        local_shape = list(shape)
        projection = name.removesuffix(".weight").rsplit(".", 1)[-1]
        # TP only transforms eligible Linear weights. Untransformed shapes
        # conservatively bound the largest entry for all other tensor types.
        if (
            tp > 1
            and len(shape) == 2
            and name.endswith(".weight")
            and projection.endswith("_proj")
        ):
            rowwise = tp_style == "rowwise" or (
                tp_style == "mixed" and projection in ("o_proj", "down_proj")
            )
            axis = int(rowwise)
            if shape[axis] % tp == 0:
                local_shape[axis] //= tp
        if shape:
            column = (
                len(shape) > 1
                and local_shape[1] % shard_count == 0
                and (
                    placement_policy == "shard1"
                    or (placement_policy == "mixed-o-proj" and projection == "o_proj")
                )
            )
            axis = int(column)
            length = local_shape[axis]
            chunk = (length + shard_count - 1) // shard_count
            has_empty_shards |= length <= chunk * (shard_count - 1)
            local_shape[axis] = chunk
        local_numel = math.prod(local_shape)
        for suffix, width in fields:
            local_bytes = local_numel * width
            max_local_entry_bytes = max(max_local_entry_bytes, local_bytes)
            entry_bytes = numel * width if checkpoint_format == "hf" else local_bytes
            if entry_bytes > max_entry_bytes:
                max_entry_bytes = entry_bytes
                max_entry_name = f"{name}.{suffix}" if suffix else name

    model_tensors = len(entries)
    model_bytes = param_count * dtype_bytes
    opt_bpp, opt_tensors_per_param = _optimizer_multiplier(state, dtype_bytes)
    optimizer_bytes = param_count * opt_bpp
    total_tensors = model_tensors * (1 + opt_tensors_per_param)
    total_bytes = model_bytes + optimizer_bytes

    warnings = []
    if max_entry_bytes >= PLAIN_TENSOR_WARNING_BYTES:
        warnings.append(
            f"Largest {checkpoint_format} entry {max_entry_name} is "
            f"{max_entry_bytes / (1 << 30):.2f} GiB at W={world_size}; "
            "verify multi-GiB entry handling before running"
        )
    if total_tensors >= HIGH_TENSOR_COUNT_WARNING:
        warnings.append(
            f"High tensor count ({total_tensors:,} tensors across model+optimizer); "
            "monitor coordinator RSS (61L Kimi-K2 W64 extrapolates to ~21 GiB RSS)"
        )

    return {
        "model": spec.config,
        "model_type": configuration.model_type,
        "dtype": spec.dtype,
        "state": state,
        "checkpoint_format": checkpoint_format,
        "world_size": world_size,
        "parameter_count": param_count,
        "model_tensor_count": model_tensors,
        "total_tensor_count": total_tensors,
        "model_bytes": model_bytes,
        "optimizer_bytes": optimizer_bytes,
        "total_logical_bytes": total_bytes,
        "max_single_tensor_name": max_tensor_name,
        "max_single_tensor_bytes": max_tensor_bytes,
        "max_entry_bytes": max_entry_bytes,
        "max_entry_name": max_entry_name,
        "max_local_entry_bytes": max_local_entry_bytes,
        "has_empty_shards": has_empty_shards,
        "dp_replicate": dp_replicate,
        "warnings": warnings,
    }


def estimate_vm_admission(est, world_size, ranks_per_vm, max_vm_pss_gib=80.0):
    """Screen uniform VM placement with a conservative planning estimate.

    Budget one GiB of baseline process memory per rank, two peak local entries
    per rank, and a coordinator metadata estimate scaled by tensor/rank count.
    Runtime node agents independently enforce observed PSS and MemAvailable.
    """
    if min(world_size, ranks_per_vm, max_vm_pss_gib) <= 0:
        raise ValueError("World size, ranks per VM, and memory cap must be positive")
    gib = 1 << 30
    entry = est.get("max_local_entry_bytes", est.get("max_entry_bytes", 0))
    coordinator = est["total_tensor_count"] * (640 + 1024 * world_size)
    estimated = ranks_per_vm * (gib + 2 * entry + (32 << 20)) + coordinator
    uniform = world_size % ranks_per_vm == 0
    warnings = []
    if not uniform:
        warnings.append(
            "World size requires uneven ranks per VM; choose a divisor of world size"
        )
    if estimated > max_vm_pss_gib * gib:
        warnings.append(
            f"Estimated VM PSS {estimated / gib:.2f} GiB exceeds {max_vm_pss_gib:g} GiB"
        )
    return {
        "admitted": not warnings,
        "uniform_ranks": uniform,
        "ranks_per_vm": ranks_per_vm,
        "node_count": (world_size + ranks_per_vm - 1) // ranks_per_vm,
        "estimated_vm_pss_gib": estimated / gib,
        "max_vm_pss_gib": max_vm_pss_gib,
        "warnings": warnings,
    }
