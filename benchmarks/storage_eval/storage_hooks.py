"""Versioned lifecycle interface for filesystem-specific storage telemetry."""

from __future__ import annotations

import asyncio
import importlib
import inspect
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class StorageHookContext:
    run_id: str
    checkpoint_dir: Path
    output_dir: Path
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    node_rank: int = 0
    nnodes: int = 1
    hostname: str = ""
    is_node_leader: bool = True
    checkpoint_format: str = ""
    model: str = ""
    layout: str = ""
    state: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    case_id: str | None = None
    step: str | None = None
    phase_key: str | None = None
    repeat_index: int = 1
    role: str = "node"
    node_hosts: list[str] = field(default_factory=list)
    mount_point: str | None = None
    fs_type: str | None = None
    checkpoint_rel_path: str | None = None
    source_topology: dict | None = None
    target_topology: dict | None = None
    source_run_id: str | None = None
    expected_bytes: int | None = None
    file_inventory: dict = field(default_factory=dict)
    writer_ranks: list[int] = field(default_factory=list)
    clock_anchor: dict | None = None
    window: dict | None = None


def _publish_result(fn, args, kwargs, result=None, error=None):
    ctx = next(
        (
            arg
            for arg in (*args, *kwargs.values())
            if isinstance(arg, StorageHookContext)
        ),
        None,
    )
    name = getattr(
        getattr(fn, "__self__", None), "name", getattr(fn, "__name__", "hook")
    )
    envelope = {
        "schema_version": 1,
        "hook": name,
        "scope": ctx.role if ctx else "cluster",
        "status": "todo",
        "window": ctx.window if ctx else None,
        "metrics": {},
    }
    if error is not None:
        envelope.update(status="error", error=f"{type(error).__name__}: {error}")
    elif result is not None:
        if not isinstance(result, dict):
            raise TypeError("storage hooks must return a dictionary or None")
        envelope["status"] = "ok"
        envelope.update(result)
        envelope["schema_version"] = 1
        if envelope["status"] not in {"todo", "ok", "error", "fail"}:
            raise ValueError("invalid storage hook status")
        if not isinstance(envelope["metrics"], dict):
            raise TypeError("storage hook metrics must be a dictionary")
        json.dumps(envelope, allow_nan=False)
    return envelope


async def safe_hook_call_async(fn, *args, **kwargs):
    try:
        result = fn(*args, **kwargs)
        if inspect.isawaitable(result):
            result = await result
        return _publish_result(fn, args, kwargs, result)
    except Exception as exc:
        return _publish_result(fn, args, kwargs, error=exc)


def safe_hook_call(fn, *args, **kwargs):
    try:
        result = fn(*args, **kwargs)
        if inspect.isawaitable(result):

            async def wait():
                return await result

            result = asyncio.run(wait())
        return _publish_result(fn, args, kwargs, result)
    except Exception as exc:
        return _publish_result(fn, args, kwargs, error=exc)


class StorageMetricsHook:
    """Override lifecycle methods to supply storage metrics or veto in preflight."""

    name = "base"

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = dict(config or {})

    def _todo(self, context):
        return _publish_result(self._todo, (context,), {})

    preflight = on_case_start = on_case_end = on_step_start = on_step_end = _todo
    evict_cache = on_checkpoint_published = _todo
    before_delete = after_delete = on_abort = _todo

    def start_sampler(self, context: StorageHookContext) -> Any:
        return self._todo(context)

    def stop_sampler(self, context: StorageHookContext) -> Any:
        return self._todo(context)

    def before_phase(self, phase, context):
        return self._todo(context)

    def after_phase(self, phase, context, phase_report):
        return self._todo(context)

    def finalize(self, context, report):
        return self._todo(context)

    def merge(self, node_results):
        result = _publish_result(self.merge, (), {})
        result["metrics"]["nodes"] = node_results
        statuses = {node["status"] for node in node_results}
        for status in ("fail", "error", "ok"):
            if status in statuses:
                result["status"] = status
                break
        return result


class NoOpStorageHook(StorageMetricsHook):
    name = "todo-noop"

    def merge(self, node_results):
        result = super().merge(node_results)
        result["status"] = "todo"
        return result


def load_storage_hook(spec=None, config_path=None):
    config = (
        json.loads(Path(config_path).read_text()) if config_path is not None else {}
    )
    if not spec or spec in ("none", "noop", "todo"):
        return NoOpStorageHook(config=config)
    if ":" not in spec:
        raise ValueError(
            f"Invalid storage hook {spec!r}; expected 'module.path:ClassName'"
        )
    module_name, class_name = spec.split(":", 1)
    cls = getattr(importlib.import_module(module_name), class_name)
    instance = cls(config=config)
    if not isinstance(instance, StorageMetricsHook):
        raise TypeError(f"{spec!r} must inherit from StorageMetricsHook")
    return instance


def open_storage_hook(spec=None, config_path=None):
    """Return a fallback and startup evidence even if hook import/configuration fails."""
    try:
        return load_storage_hook(spec, config_path), None
    except Exception as exc:
        return NoOpStorageHook(), _publish_result(load_storage_hook, (), {}, error=exc)
