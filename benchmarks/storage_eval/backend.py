"""GDCP checkpoint benchmark with parameterized FSDP2/HSDP/TP layouts, reshard, and multi-node."""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import shutil
import socket
import subprocess
import sys
import time
import uuid
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import Any, cast

import torch
import torch.distributed as _dist

dist: Any = _dist

from benchmarks.storage_eval.frameworks import FRAMEWORKS, get_driver
from benchmarks.storage_eval.frameworks.base import topology_for
from benchmarks.storage_eval.accessor import MetaAccessor, scalar_record
from benchmarks.storage_eval.models import ModelSpec
from benchmarks.storage_eval.stages import stage_buckets
from benchmarks.storage_eval.model_builder import DTYPES
from benchmarks.storage_eval.storage_hooks import (
    StorageHookContext,
    open_storage_hook,
    safe_hook_call,
)

LAYOUTS = (
    "fsdp",
    "hsdp",
    "dp-tp-same",
    "dp-tp-different",
    "dp-tp-mixed",
    "hsdp-tp",
    "hsdp-tp-mixed",
    "placement",
)
STATES = ("model", "adamw", "adamw-master", "sgd", "flat")
FORMATS = ("safetensors", "dcp", "hf")
VALID_PHASES = ("save", "cold-load", "warm-load", "load")
TP_STYLES = ("auto", "colwise", "rowwise", "mixed")
PLACEMENT_POLICIES = ("auto", "default", "shard1", "mixed-o-proj")
GIB = 1024**3


@dataclass(frozen=True)
class ParallelSpec:
    """Resolved 1D/2D/3D mesh dimensions and sharding policies."""

    layout: str
    world_size: int
    dp_replicate: int
    dp_shard: int
    tp: int
    tp_style: str | None
    placement_policy: str

    @property
    def mesh_shape(self) -> tuple[int, ...]:
        dims = []
        if self.dp_replicate > 1:
            dims.append(self.dp_replicate)
        dims.append(self.dp_shard)
        if self.tp > 1:
            dims.append(self.tp)
        return tuple(dims)

    @property
    def mesh_dim_names(self) -> tuple[str, ...]:
        names = []
        if self.dp_replicate > 1:
            names.append("replica")
        names.append("dp")
        if self.tp > 1:
            names.append("tp")
        return tuple(names)


def parse_mesh_arg(text: str) -> tuple[int | None, int | None, int | None]:
    """Parse `--mesh` in `RxDxT`, `DxT`, or `dp_replicate=R,dp_shard=D,tp=T` form."""
    raw = text.strip()
    if "=" in raw:
        dp_rep = dp_shd = tp = None
        for part in raw.split(","):
            key, _, val = part.partition("=")
            key, val = key.strip().lower(), val.strip()
            if not val:
                raise ValueError(f"Invalid --mesh segment: {part!r}")
            num = int(val)
            if key in ("r", "rep", "replica", "dp_replicate"):
                dp_rep = num
            elif key in ("d", "dp", "shard", "dp_shard"):
                dp_shd = num
            elif key in ("t", "tp"):
                tp = num
            else:
                raise ValueError(f"Unknown --mesh dimension name: {key!r}")
        return dp_rep, dp_shd, tp
    parts = [
        int(p.strip()) for p in raw.lower().replace(",", "x").split("x") if p.strip()
    ]
    if len(parts) == 1:
        return 1, parts[0], 1
    if len(parts) == 2:
        return 1, parts[0], parts[1]
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    raise ValueError(
        f"Invalid --mesh value {text!r}; expected 1 to 3 integer dimensions"
    )


def resolve_parallel_spec(
    layout: str,
    world: int,
    *,
    dp_replicate: int | None = None,
    dp_shard: int | None = None,
    tp: int | None = None,
    mesh: str | None = None,
    tp_style: str = "auto",
    placement_policy: str = "auto",
) -> ParallelSpec:
    """Resolve explicit or layout-default mesh dimensions and validate divisibility."""
    if world < 1:
        raise ValueError("ranks/world_size must be positive")
    if mesh:
        m_rep, m_dp, m_tp = parse_mesh_arg(mesh)
        if dp_replicate is None:
            dp_replicate = m_rep
        if dp_shard is None:
            dp_shard = m_dp
        if tp is None:
            tp = m_tp

    if any(value is not None and value < 1 for value in (dp_replicate, dp_shard, tp)):
        raise ValueError("Mesh dimensions must be positive")
    explicit = any(v is not None for v in (dp_replicate, dp_shard, tp))
    if not explicit:
        if layout in ("fsdp", "placement"):
            r, d, t = 1, world, 1
        elif layout == "hsdp":
            if world % 2:
                raise ValueError(
                    "hsdp requires an even rank count (or specify --dp-replicate)"
                )
            r, d, t = 2, world // 2, 1
        elif layout in ("dp-tp-same", "dp-tp-different", "dp-tp-mixed"):
            if world % 2:
                raise ValueError(
                    f"{layout} requires ranks divisible by 2 (or specify --tp)"
                )
            r, d, t = 1, world // 2, 2
        elif layout in ("hsdp-tp", "hsdp-tp-mixed"):
            if world % 4:
                raise ValueError(
                    f"{layout} requires ranks divisible by 4 (or specify --dp-replicate/--tp)"
                )
            r, d, t = 2, world // 4, 2
        else:
            raise ValueError(f"Unknown layout: {layout!r}")
    else:
        default_rep = 2 if layout in ("hsdp", "hsdp-tp", "hsdp-tp-mixed") else 1
        default_tp = (
            2
            if layout
            in (
                "dp-tp-same",
                "dp-tp-different",
                "dp-tp-mixed",
                "hsdp-tp",
                "hsdp-tp-mixed",
            )
            else 1
        )
        r = dp_replicate if dp_replicate is not None else default_rep
        t = tp if tp is not None else default_tp
        if dp_shard is not None:
            d = dp_shard
            if dp_replicate is None and tp is None and r * d * t != world:
                if world % d == 0:
                    r, t = 1, world // d if default_tp > 1 else 1
                    if r * d * t != world:
                        r, t = world // d, 1
        else:
            if world % (r * t) != 0:
                raise ValueError(
                    f"world_size ({world}) is not divisible by dp_replicate ({r}) * tp ({t})"
                )
            d = world // (r * t)

    if r < 1 or d < 1 or t < 1:
        raise ValueError(
            f"Mesh dimensions must be positive: (replica={r}, dp={d}, tp={t})"
        )
    if r * d * t != world:
        raise ValueError(
            f"Mesh product dp_replicate({r}) * dp_shard({d}) * tp({t}) = {r * d * t} "
            f"does not match world_size ({world})"
        )

    if tp_style == "auto":
        if t == 1:
            resolved_tp_style = None
        elif layout == "dp-tp-different":
            resolved_tp_style = "rowwise"
        elif layout in ("dp-tp-mixed", "hsdp-tp-mixed"):
            resolved_tp_style = "mixed"
        else:
            resolved_tp_style = "colwise"
    else:
        resolved_tp_style = tp_style if t > 1 else None

    if placement_policy == "auto":
        resolved_placement = "shard1" if layout == "placement" else "default"
    else:
        resolved_placement = placement_policy

    return ParallelSpec(
        layout=layout,
        world_size=world,
        dp_replicate=r,
        dp_shard=d,
        tp=t,
        tp_style=resolved_tp_style,
        placement_policy=resolved_placement,
    )


def build_checkpoint(
    config,
    layout,
    world,
    rank,
    device,
    dtype="bf16",
    state="model",
    *,
    model_spec: ModelSpec | None = None,
    parallel_spec: ParallelSpec | None = None,
):
    """Compatibility entry point for the FSDP2 benchmark fixture."""
    built = get_driver("fsdp2").build(
        model_spec=model_spec or ModelSpec(config=str(config), dtype=dtype),
        parallel_spec=parallel_spec or resolve_parallel_spec(layout, world),
        device=device,
        state=state,
    )
    return built.model, built.optimizer


def checkpoint_state(model, optimizer, *, extra_state=None):
    from benchmarks.storage_eval.frameworks.fsdp2 import (
        checkpoint_state as fsdp2_checkpoint_state,
    )

    return fsdp2_checkpoint_state(model, optimizer, extra_state=extra_state)


def real_pattern(tensors, component, rank, world, pattern, *, check=False):
    from benchmarks.storage_eval.frameworks.fsdp2 import (
        real_pattern as fsdp2_real_pattern,
    )

    return fsdp2_real_pattern(tensors, component, rank, world, pattern, check=check)


def state_tensors(model, optimizer):
    from benchmarks.storage_eval.frameworks.fsdp2 import (
        state_tensors as fsdp2_state_tensors,
    )

    return fsdp2_state_tensors(model, optimizer)


def _rss():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


def measure(call):
    if sys.platform == "linux":
        from benchmarks.storage_eval.cache_control import measure_call

        return measure_call(call)[1]
    started = time.perf_counter()
    call()
    return {
        "seconds": time.perf_counter() - started,
        "process_high_water_rss_bytes": _rss(),
        "sampled_peak_rss_bytes": _rss(),
        "rss_method": "getrusage process high water",
    }


def _measure_phase(action) -> tuple[dict[str, Any], dict[str, int]]:
    interval = {}

    def timed_action():
        interval["start_ns"] = time.perf_counter_ns()
        try:
            action()
        finally:
            interval["end_ns"] = time.perf_counter_ns()

    return measure(timed_action), interval


def _parse_phases(options) -> list[str]:
    if options.save_only and options.load_only:
        raise ValueError("--save-only and --load-only are mutually exclusive")
    if options.save_only:
        phases = ["save"]
    elif options.load_only:
        phases = ["cold-load", "warm-load"]
    else:
        phases = [p.strip() for p in options.phases.split(",") if p.strip()]
    if not phases:
        raise ValueError("At least one phase is required")
    if len(set(phases)) != len(phases):
        raise ValueError("Phases must be unique")
    unknown = [p for p in phases if p not in VALID_PHASES]
    if unknown:
        raise ValueError(f"Unknown phases {unknown}; valid choices: {VALID_PHASES}")
    return phases


def _expand_phase_schedule(phases: list[str], repeats: int) -> list[tuple[str, str]]:
    """Return list of (report_key, base_phase) entries."""
    if repeats < 1:
        raise ValueError("--repeats must be >= 1")
    schedule = []
    for rep in range(1, repeats + 1):
        for phase in phases:
            key = phase if rep == 1 else f"{phase}#r{rep}"
            schedule.append((key, phase))
    return schedule


def _invalidate_nfs_dir_cache(directory: Path) -> None:
    """Force Linux NFSv4.1 client to refresh a directory's negative dentry cache."""
    probe = directory / f".gdcp-nfs-reval-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    try:
        fd = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(fd)
    except OSError:
        return
    try:
        os.unlink(probe)
    except OSError:
        pass


def _wait_checkpoint_visible(checkpoint: Path, timeout_seconds: float = 65.0) -> None:
    """Force NFS/shared-FS directory revalidation until a completion marker is visible."""
    markers = ("gdcp_manifest.json", ".gdtensor_committed", ".metadata")
    deadline = time.monotonic() + timeout_seconds
    revalidated_parent = False
    revalidated_grandparent = False
    while True:
        try:
            if checkpoint.parent.exists():
                os.listdir(checkpoint.parent)
            if checkpoint.is_dir():
                entries = set(os.listdir(checkpoint))
                if ".gdcp_pending" not in entries:
                    if any(marker in entries for marker in markers):
                        return
                    for sub in ("model", "optimizer"):
                        sub_dir = checkpoint / sub
                        if sub_dir.is_dir() and ".metadata" in os.listdir(sub_dir):
                            return
            elif not revalidated_parent and checkpoint.parent.is_dir():
                _invalidate_nfs_dir_cache(checkpoint.parent)
                revalidated_parent = True
                continue
            elif not revalidated_grandparent and checkpoint.parent.parent.is_dir():
                _invalidate_nfs_dir_cache(checkpoint.parent.parent)
                revalidated_grandparent = True
                continue
        except OSError:
            pass
        if time.monotonic() >= deadline:
            return
        if not revalidated_parent and checkpoint.parent.is_dir():
            _invalidate_nfs_dir_cache(checkpoint.parent)
            revalidated_parent = True
        time.sleep(0.05)


def _evict_local_cache(checkpoint: Path, cache_drop_cmd: str | None) -> dict:
    if cache_drop_cmd:
        started = time.perf_counter()
        completed = subprocess.run(
            cache_drop_cmd, shell=True, capture_output=True, text=True, timeout=120
        )
        cache: dict = {
            "method": "custom-command",
            "command": cache_drop_cmd,
            "returncode": completed.returncode,
            "seconds": time.perf_counter() - started,
            "guaranteed_cold": completed.returncode == 0,
        }
        if completed.returncode != 0:
            cache["stderr"] = completed.stderr.strip()
        if sys.platform == "linux":
            from benchmarks.storage_eval.cache_control import checkpoint_residency

            cache["residency"] = checkpoint_residency(checkpoint)
        return cache
    if hasattr(os, "posix_fadvise"):
        from benchmarks.storage_eval.cache_control import checkpoint_residency
        from benchmarks.storage_eval.cache_control import advise_evict_checkpoint

        cache = advise_evict_checkpoint(checkpoint)
        cache["residency"] = checkpoint_residency(checkpoint)
        return cache
    return {"method": "unavailable", "guaranteed_cold": False}


def _distribution(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    n = len(ordered)
    return {
        "min": ordered[0],
        "p50": ordered[(n - 1) // 2],
        "p95": ordered[int((n - 1) * 0.95)],
        "max": ordered[-1],
        "mean": sum(ordered) / n,
    }


def _inventory_files(checkpoint: Path) -> dict[str, int]:
    if not checkpoint.exists():
        return {}
    return {
        p.relative_to(checkpoint).as_posix(): p.stat().st_size
        for p in sorted(checkpoint.rglob("*"))
        if p.is_file() and p.name != "expected_scalars.json"
    }


def _model_spec_from_options(options) -> ModelSpec:
    tied = None
    if options.tied and options.untied:
        raise ValueError("--tied and --untied are mutually exclusive")
    if options.tied:
        tied = True
    elif options.untied:
        tied = False
    return ModelSpec(
        config=str(options.config),
        dtype=options.dtype,
        num_layers=options.num_layers,
        hidden_size=options.hidden_size,
        intermediate_size=options.intermediate_size,
        num_experts=options.num_experts,
        tie_word_embeddings=tied,
    )


def _atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def _checkpoint_for_repeat(options, has_save, repeat):
    if has_save and options.repeats > 1:
        return options.checkpoint / f"r{repeat}"
    return options.checkpoint


def _clock_anchor():
    return {"realtime_ns": time.time_ns(), "perf_counter_ns": time.perf_counter_ns()}


def _mount_info(path):
    if sys.platform != "linux":
        return None, None, None
    try:
        matches = [
            (Path(mount.replace(r"\040", " ")), fs_type)
            for _, mount, fs_type, *_ in (
                line.split() for line in Path("/proc/mounts").read_text().splitlines()
            )
            if path.is_relative_to(Path(mount.replace(r"\040", " ")))
        ]
        mount, fs_type = max(matches, key=lambda item: len(item[0].parts))
        return str(mount), fs_type, str(path.relative_to(mount))
    except (OSError, ValueError):
        return None, None, None


def _save_scalar_records(
    local_records,
    rank,
    world_size,
    checkpoint,
    output,
    repeat,
    run_id,
    writers,
    topology,
):
    gathered: list[Any] | None = [None] * world_size if rank == 0 else None
    dist.gather_object(local_records, gathered, dst=0)
    result: list[Any] = [None]
    if rank == 0 and gathered is not None:
        try:
            merged = {}
            for records in gathered:
                for component, values in records.items():
                    component_records = merged.setdefault(component, {})
                    for key, value in values.items():
                        if component_records.setdefault(key, value) != value:
                            raise ValueError(
                                f"Conflicting CPU scalar {component}.{key} across ranks"
                            )
            payload = {
                "schema_version": 1,
                "run_id": run_id,
                "scalars": merged,
                "writer_ranks": writers,
                "topology": topology,
            }
            _atomic_json(checkpoint / "expected_scalars.json", payload)
            _atomic_json(output / "expected_scalars.json", payload)
            if repeat > 1:
                _atomic_json(output / f"expected_scalars-r{repeat}.json", payload)
        except Exception as exc:
            result[0] = str(exc)
    dist.broadcast_object_list(result, src=0)
    if result[0] is not None:
        raise RuntimeError(f"Could not record expected scalars: {result[0]}")


def _load_scalar_records(path, explicit, rank):
    result: list[Any] = [None]
    if rank == 0:
        try:
            data = json.loads(path.read_text()) if explicit or path.is_file() else None
            if data is not None and (
                not isinstance(data, dict)
                or data.get("schema_version") != 1
                or not isinstance(data.get("scalars"), dict)
            ):
                raise ValueError("Expected schema_version 1 and a scalars object")
            result[0] = (data or {}, None)
        except Exception as exc:
            result[0] = (None, str(exc))
    dist.broadcast_object_list(result, src=0)
    data, error = result[0]
    if error:
        raise RuntimeError(f"Could not load expected scalars from {path}: {error}")
    return data


def _cpu_scalars(driver, built):
    return {
        component: {
            key: scalar_record(tensor)
            for key, tensor in tensors.items()
            if tensor.device.type == "cpu" and tensor.ndim == 0
        }
        for component, tensors in driver.tensors(built).items()
    }


def _cache_evidence(checkpoint) -> dict[str, Any]:
    if sys.platform == "linux":
        from benchmarks.storage_eval.cache_control import checkpoint_residency

        try:
            return checkpoint_residency(checkpoint)
        except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as exc:
            return {"error": str(exc)}
    return {}


def _phase_summary(rows, base_phase, checkpoint_bytes, options):
    critical = max(rows, key=lambda row: row["seconds"])
    wall = critical["seconds"]
    stat = "generated_bytes" if base_phase == "save" else "loaded_bytes"
    moved = sum(accessor[stat] for row in rows for accessor in row["accessors"])
    if options.device == "cpu":
        moved = checkpoint_bytes
    rate = moved / wall / GIB if wall else 0.0
    summary = {
        "seconds": wall,
        "rank_seconds": _distribution([row["seconds"] for row in rows]),
        "peak_rss_bytes": [row["sampled_peak_rss_bytes"] for row in rows],
        "window": {
            "start_ns": min(row["window"]["start_ns"] for row in rows),
            "end_ns": max(row["window"]["end_ns"] for row in rows),
        },
        "critical_rank": critical["rank"],
        "throughput_gib_s": rate,
        "end_to_end_gib_s": rate,
        "storage_payload_gib_s": None,
        "moved_bytes": moved,
        "checkpoint_bytes": checkpoint_bytes,
    }
    if options.stage_profile:
        buckets = critical["stage_buckets"]
        payload = buckets["payload-io"]
        summary.update(
            stage_buckets=buckets,
            unattributed_warning=bool(wall and buckets["unattributed"] / wall > 0.05),
            storage_payload_gib_s=moved / payload / GIB if payload else None,
        )
    return summary


def _run_rank(
    rank: int,
    local_rank: int,
    world_size: int,
    node_rank: int,
    nnodes: int,
    options,
    init_method: str,
):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=options.dist_timeout),
    )
    hostname = socket.gethostname()
    is_node_leader = local_rank == 0
    options.output.mkdir(parents=True, exist_ok=True)
    phases = _parse_phases(options)
    schedule = _expand_phase_schedule(phases, options.repeats)
    has_save = "save" in phases

    model_spec = _model_spec_from_options(options)
    parallel_spec = resolve_parallel_spec(
        options.layout,
        world_size,
        dp_replicate=options.dp_replicate,
        dp_shard=options.dp_shard,
        tp=options.tp,
        mesh=options.mesh,
        tp_style=options.tp_style,
        placement_policy=options.placement_policy,
    )
    driver = get_driver(options.framework)
    target = topology_for(options.framework, parallel_spec)
    driver.validate_topology(target, world_size)
    hook, hook_error = open_storage_hook(
        options.storage_hook, options.storage_hook_config
    )
    run_id = [options.run_id or os.environ.get("GDCP_EVAL_RUN_ID") or uuid.uuid4().hex]
    dist.broadcast_object_list(run_id, src=0)
    options.run_id = run_id[0]
    hosts: list[Any] = [None] * world_size
    dist.all_gather_object(hosts, (node_rank, hostname))
    host_pairs = cast(list[tuple[int, str]], hosts)
    node_hosts = [host for _, host in sorted(dict(host_pairs).items())]
    mount_point, fs_type, rel_path = _mount_info(options.checkpoint)
    anchor = _clock_anchor()
    hook_ctx = StorageHookContext(
        run_id=options.run_id,
        case_id=options.case_id,
        step=options.step_name,
        checkpoint_dir=options.checkpoint,
        output_dir=options.output,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        node_rank=node_rank,
        nnodes=nnodes,
        hostname=hostname,
        is_node_leader=is_node_leader,
        checkpoint_format=options.checkpoint_format,
        model=str(options.config),
        layout=options.layout,
        state=options.state,
        extra={"parallel": asdict(parallel_spec)},
        node_hosts=node_hosts,
        mount_point=mount_point,
        fs_type=fs_type,
        checkpoint_rel_path=rel_path,
        source_topology=options.source_topology_json,
        target_topology=asdict(target),
        clock_anchor=anchor,
        expected_bytes=options.expected_bytes,
    )

    accessors = []
    profiler = None
    if options.stage_profile:
        from benchmarks.storage_eval.profile import StageProfiler

        profiler = StageProfiler(
            rank,
            interval=options.profile_interval,
            object_sizes=rank in options.profile_object_ranks,
            output=options.output,
            patch_specs=driver.profiler_patch_specs(),
        )
    profile_context = profiler if profiler is not None else nullcontext()
    profile_context.__enter__()
    built = None
    action = None
    try:
        preflight_hook = None
        if is_node_leader:
            preflight_hook = hook_error or safe_hook_call(hook.preflight, hook_ctx)
        preflight_results = [None] * world_size
        dist.all_gather_object(preflight_results, preflight_hook)
        if any(item and item["status"] == "fail" for item in preflight_results):
            raise RuntimeError(f"Storage preflight veto: {preflight_results}")
        extra_state = None
        if options.extra_state_bytes > 0:
            extra_state = {
                "rank": rank,
                "world_size": world_size,
                "payload": b"\x5a" * options.extra_state_bytes,
            }
        with profiler.phase("model-build") if profiler is not None else nullcontext():
            with (
                profiler.stage("model-build") if profiler is not None else nullcontext()
            ):
                built = driver.build(
                    model_spec=model_spec,
                    parallel_spec=parallel_spec,
                    device=options.device,
                    state=options.state,
                    extra_state=extra_state,
                )
        scalars = {}
        scalar_sources = {}

        def factory(request):
            accessor = MetaAccessor(
                request,
                pattern=options.pattern,
                sink=options.sink,
                block_bytes=options.block_bytes,
                ring_bytes=options.ring_bytes,
                scalar_values=scalars.get(request.component, scalars),
            )
            accessors.append(accessor)
            return accessor

        if options.device == "cpu" and has_save:
            driver.apply_cpu_pattern(built, rank, world_size, options.pattern)
        kwargs = {"data_accessor": factory} if options.device == "meta" else {}
        reports = {}
        inventories = {}
        for phase_key, base_phase in schedule:
            repeat = int(phase_key.partition("#r")[2] or "1")
            checkpoint = _checkpoint_for_repeat(options, has_save, repeat)
            source_metadata = {}
            if base_phase != "save":
                if is_node_leader:
                    _wait_checkpoint_visible(checkpoint)
                dist.barrier()
                path = (
                    options.expected_scalars_file
                    or checkpoint / "expected_scalars.json"
                )
                if path not in scalar_sources:
                    scalar_sources[path] = _load_scalar_records(
                        path, options.expected_scalars_file is not None, rank
                    )
                source_metadata = scalar_sources[path]
                scalars = source_metadata.get("scalars", {})
                if is_node_leader and checkpoint not in inventories:
                    inventories[checkpoint] = _inventory_files(checkpoint)
            ctx = replace(
                hook_ctx,
                checkpoint_dir=checkpoint,
                phase_key=phase_key,
                repeat_index=repeat,
                checkpoint_rel_path=(
                    str(checkpoint.relative_to(mount_point)) if mount_point else None
                ),
                source_run_id=source_metadata.get(
                    "run_id", options.run_id if has_save else None
                ),
                source_topology=options.source_topology_json
                or source_metadata.get("topology"),
                file_inventory=inventories.get(checkpoint, {}),
                writer_ranks=source_metadata.get("writer_ranks", []),
            )
            local_cache: dict[str, Any] | None = None
            if base_phase == "cold-load" and is_node_leader:
                hook_evict = safe_hook_call(hook.evict_cache, ctx)
                if hook_evict["status"] == "ok":
                    local_cache = dict(hook_evict)
                else:
                    try:
                        local_cache = _evict_local_cache(
                            checkpoint, options.cache_drop_cmd
                        )
                    except (
                        OSError,
                        subprocess.SubprocessError,
                        ValueError,
                        RuntimeError,
                    ) as exc:
                        local_cache = {"error": str(exc)}
                    local_cache["storage_hook"] = hook_evict
                if sys.platform == "linux" and "residency" not in local_cache:
                    local_cache["residency"] = _cache_evidence(checkpoint)
                # Verify custom eviction independently from the hook's claimed metrics.
                if sys.platform == "linux" and hook_evict["status"] == "ok":
                    local_cache["residency"] = _cache_evidence(checkpoint)
                residency = local_cache.get("residency")
                residency_dict = residency if isinstance(residency, dict) else {}
                verified = (
                    sys.platform == "linux"
                    and residency_dict.get("method") == "fincore/mincore"
                    and residency_dict.get("near_zero_data_residency") is True
                )
                local_cache.update(
                    hostname=hostname,
                    node_rank=node_rank,
                    cold_scope="client",
                    client_cold_verified=verified,
                    guaranteed_cold=verified,
                )
            elif (
                base_phase == "warm-load" and is_node_leader and sys.platform == "linux"
            ):
                local_cache = _cache_evidence(checkpoint)
                local_cache.update(hostname=hostname, node_rank=node_rank)
            if base_phase in ("warm-load", "cold-load"):
                caches: list[Any] | None = [None] * world_size if rank == 0 else None
                dist.gather_object(local_cache, caches, dst=0)
                if rank == 0 and caches is not None:
                    node_caches = [item for item in caches if item is not None]
                    if node_caches:
                        cache_payload = dict(node_caches[0])
                        if len(node_caches) > 1:
                            cache_payload["nodes"] = node_caches
                        if base_phase == "cold-load":
                            cache_payload["client_cold_verified"] = all(
                                item["client_cold_verified"] for item in node_caches
                            )
                            cache_payload["guaranteed_cold"] = cache_payload[
                                "client_cold_verified"
                            ]
                        temp = base_phase.split("-")[0]
                        suffix = "" if repeat == 1 else f"-{phase_key}"
                        _atomic_json(
                            options.output / f"{temp}-cache{suffix}.json", cache_payload
                        )

            before_hook = (
                safe_hook_call(hook.before_phase, phase_key, ctx)
                if is_node_leader
                else None
            )
            dist.barrier()
            if base_phase == "save":
                action = partial(
                    driver.save,
                    checkpoint,
                    built,
                    checkpoint_format=options.checkpoint_format,
                    max_shard_size=options.max_shard_size,
                    **kwargs,
                )
            else:
                action = partial(driver.load, checkpoint, built, **kwargs)

            before = len(accessors)
            with profiler.phase(phase_key) if profiler is not None else nullcontext():
                report, interval = _measure_phase(action)
            current_accessors = accessors[before:]
            report["accessors"] = [accessor.report() for accessor in current_accessors]
            report["clock_anchor"] = anchor
            report["perf_counter_window"] = interval
            report["window"] = {
                label: anchor["realtime_ns"] + value - anchor["perf_counter_ns"]
                for label, value in interval.items()
            }
            if profiler is not None:
                report["stage_profile"] = profiler.report(phase_key)
                report["stage_buckets"] = stage_buckets(
                    report["seconds"],
                    report["stage_profile"]["stages"],
                    sum(a.accessor_gen_seconds for a in current_accessors),
                    sum(a.accessor_check_seconds for a in current_accessors),
                )
            report.update(
                rank=rank, local_rank=local_rank, node_rank=node_rank, hostname=hostname
            )
            if local_cache is not None:
                report["cache_evidence"] = local_cache
            ctx = replace(ctx, window=report["window"])
            dist.barrier()
            if is_node_leader:
                report["storage_metrics_before"] = before_hook
                report["storage_metrics"] = safe_hook_call(
                    hook.after_phase, phase_key, ctx, report
                )
            reports[phase_key] = report

            if base_phase == "save":
                if options.device == "meta":
                    local_records = {
                        a.request.component: a.observed_scalars
                        for a in current_accessors
                    }
                else:
                    local_records = _cpu_scalars(driver, built)
                rank_moved = [None] * world_size
                dist.all_gather_object(
                    rank_moved, sum(a.generated_bytes for a in current_accessors)
                )
                writers = [i for i, moved in enumerate(rank_moved) if moved]
                _save_scalar_records(
                    local_records,
                    rank,
                    world_size,
                    checkpoint,
                    options.output,
                    repeat,
                    options.run_id,
                    writers,
                    asdict(built.topology),
                )
                if is_node_leader:
                    inventories[checkpoint] = _inventory_files(checkpoint)
                    published = replace(
                        ctx,
                        writer_ranks=writers,
                        file_inventory=inventories[checkpoint],
                    )
                    report["checkpoint_published"] = safe_hook_call(
                        hook.on_checkpoint_published, published
                    )
            elif options.device == "cpu" and options.check:
                driver.apply_cpu_pattern(
                    built, rank, world_size, options.pattern, check=True
                )
                for component, values in _cpu_scalars(driver, built).items():
                    for key, value in values.items():
                        expected = scalars.get(component, {}).get(key)
                        if expected is not None and expected != value:
                            raise ValueError(
                                f"{component}.{key}: CPU scalar byte mismatch"
                            )
            if rank == 0 and checkpoint not in inventories:
                inventories[checkpoint] = _inventory_files(checkpoint)
            for accessor in current_accessors:
                accessor.close()
            gc.collect()

        (options.output / f"rank-{rank:03d}.json").write_text(
            json.dumps(reports, indent=2)
        )

        gathered_reports: list[Any] | None = [None] * world_size if rank == 0 else None
        dist.gather_object(reports, gathered_reports, dst=0)
        if rank == 0 and gathered_reports is not None:
            rank_reports = cast(list[dict[str, Any]], gathered_reports)
            files = _inventory_files(options.checkpoint)
            total_bytes = sum(files.values())
            phase_summaries = {}
            for phase_key, base_phase in schedule:
                rows = [row[phase_key] for row in rank_reports]
                repeat = int(phase_key.partition("#r")[2] or "1")
                checkpoint = _checkpoint_for_repeat(options, has_save, repeat)
                checkpoint_bytes = sum(inventories[checkpoint].values())
                summary = _phase_summary(rows, base_phase, checkpoint_bytes, options)
                if base_phase == "cold-load":
                    evidence = [
                        row["cache_evidence"] for row in rows if "cache_evidence" in row
                    ]
                    summary.update(
                        cold_scope="client",
                        client_cold_verified=(
                            len(evidence) == nnodes
                            and all(node["client_cold_verified"] for node in evidence)
                        ),
                    )
                phase_summaries[phase_key] = summary
            final_report: dict[str, Any] = {
                "arguments": {
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(options).items()
                },
                "parallel": asdict(parallel_spec),
                "framework": options.framework,
                "topology": asdict(built.topology),
                "source_topology": options.source_topology_json,
                "run_id": options.run_id,
                "clock_anchors": [
                    row[schedule[0][0]]["clock_anchor"] for row in rank_reports
                ],
                "checkpoint_bytes": total_bytes,
                "delete_seconds": None,
                "cluster": {
                    "world_size": world_size,
                    "nnodes": nnodes,
                    "hosts": sorted(
                        {
                            row[schedule[0][0]]["hostname"]
                            for row in rank_reports
                            if schedule and schedule[0][0] in row
                        }
                    ),
                },
                "files": files,
                "file_count": len(files),
                "bytes": total_bytes,
                "ranks": rank_reports,
                "phases": phase_summaries,
                "storage_metrics": {
                    "preflight": preflight_hook,
                    "summary": None,
                    "phases": {},
                    "merged_preflight": safe_hook_call(
                        hook.merge,
                        [item for item in preflight_results if item is not None],
                    ),
                },
            }
            for phase_key, _ in schedule:
                node_results = [
                    row[phase_key]["storage_metrics"]
                    for row in rank_reports
                    if "storage_metrics" in row[phase_key]
                ]
                final_report["storage_metrics"]["phases"][phase_key] = safe_hook_call(
                    hook.merge, node_results
                )
            final_report["storage_metrics"]["summary"] = safe_hook_call(
                hook.finalize, replace(hook_ctx, role="cluster"), final_report
            )
            (options.output / "report.json").write_text(
                json.dumps(final_report, indent=2) + "\n"
            )
            print(
                json.dumps(
                    {
                        "output": str(options.output),
                        "bytes": final_report["bytes"],
                        "file_count": final_report["file_count"],
                        "parallel": final_report["parallel"],
                        "phases": final_report["phases"],
                    }
                ),
                flush=True,
            )
        dist.barrier()
    except BaseException:
        if is_node_leader:
            safe_hook_call(hook.on_abort, hook_ctx)
        raise
    finally:
        for accessor in accessors:
            accessor.close()
        del built, action
        gc.collect()
        profile_context.__exit__(None, None, None)
        if dist.is_initialized():
            dist.destroy_process_group()


def _spawn_worker(
    local_rank, options, init_method, world_size, node_rank, nnodes, local_ranks
):
    global_rank = node_rank * local_ranks + local_rank
    _run_rank(
        global_rank, local_rank, world_size, node_rank, nnodes, options, init_method
    )


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--implementation", choices=("gdcp",), default="gdcp")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/1b"),
        help=(
            "Offline model config path or preset name "
            "(tiny, 1b, 3b, 7b, 8b, 14b, 32b, 70b, 110b, kimi-k2*)"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path)
    parser.add_argument("--ranks", type=int, default=2)
    parser.add_argument("--layout", choices=LAYOUTS, default="fsdp")
    parser.add_argument("--dp-replicate", type=int, default=None)
    parser.add_argument("--dp-shard", type=int, default=None)
    parser.add_argument("--tp", type=int, default=None)
    parser.add_argument(
        "--mesh",
        type=str,
        default=None,
        help="Explicit mesh shape, e.g. 2x4x2 or dp_replicate=2,dp_shard=4,tp=2",
    )
    parser.add_argument("--tp-style", choices=TP_STYLES, default="auto")
    parser.add_argument(
        "--placement-policy", choices=PLACEMENT_POLICIES, default="auto"
    )
    parser.add_argument("--device", choices=("meta", "cpu"), default="meta")
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="bf16")
    parser.add_argument("--state", choices=STATES, default="model")
    parser.add_argument("--extra-state-bytes", type=int, default=0)
    parser.add_argument("--checkpoint-format", choices=FORMATS, default="safetensors")
    parser.add_argument("--framework", choices=FRAMEWORKS, default="fsdp2")
    parser.add_argument(
        "--max-shard-size", type=lambda size: int(size) if size.isdigit() else size
    )
    parser.add_argument("--run-id")
    parser.add_argument("--case-id")
    parser.add_argument("--step-name")
    parser.add_argument("--source-topology-json", type=json.loads)
    parser.add_argument("--expected-scalars-file", type=Path)
    parser.add_argument("--expected-bytes", type=int)
    parser.add_argument(
        "--pattern", choices=("zero", "position", "arange", "prng"), default="position"
    )
    parser.add_argument("--sink", choices=("ring", "check"), default="ring")
    parser.add_argument("--block-bytes", type=int, default=8 << 20)
    parser.add_argument("--ring-bytes", type=int, default=8 << 20)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--keep", action="store_true")
    # Model parametric scaling overrides
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--hidden-size", type=int, default=None)
    parser.add_argument("--intermediate-size", type=int, default=None)
    parser.add_argument("--num-experts", type=int, default=None)
    parser.add_argument("--tied", action="store_true")
    parser.add_argument("--untied", action="store_true")
    # Phase & repeat controls (enables reshard and read-only replays)
    parser.add_argument("--phases", type=str, default="save,cold-load,warm-load")
    parser.add_argument("--save-only", action="store_true")
    parser.add_argument("--load-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--cache-drop-cmd",
        type=str,
        default=None,
        help="Optional command run on each node leader before cold-load",
    )
    # Cluster / multi-node controls
    parser.add_argument("--launcher", choices=("auto", "spawn", "env"), default="auto")
    parser.add_argument("--nnodes", type=int, default=1)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--nproc-per-node", type=int, default=None)
    parser.add_argument("--master-addr", type=str, default=None)
    parser.add_argument("--master-port", type=int, default=29500)
    parser.add_argument("--dist-timeout", type=int, default=1800)
    # Stage profiler
    parser.add_argument(
        "--stage-profile",
        action="store_true",
        help="observe GDCP stages without modifying GDCP",
    )
    parser.add_argument("--profile-interval", type=float, default=0.02)
    parser.add_argument("--profile-object-ranks", type=int, nargs="*", default=[])
    # Pluggable storage metrics hook (TODO for storage team)
    parser.add_argument("--storage-hook", type=str, default="todo")
    parser.add_argument("--storage-hook-config", type=Path, default=None)
    return parser


def _resolve_launcher(options) -> str:
    if options.launcher != "auto":
        return options.launcher
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        return "env"
    return "spawn"


def _delete_checkpoint(options):
    hook, _ = open_storage_hook(options.storage_hook, options.storage_hook_config)
    mount, fs_type, rel = _mount_info(options.checkpoint)
    ctx = StorageHookContext(
        options.run_id,
        options.checkpoint,
        options.output,
        role="cluster",
        case_id=options.case_id,
        step=options.step_name,
        world_size=options.ranks,
        checkpoint_format=options.checkpoint_format,
        model=str(options.config),
        state=options.state,
        mount_point=mount,
        fs_type=fs_type,
        checkpoint_rel_path=rel,
        clock_anchor=_clock_anchor(),
    )
    before = safe_hook_call(hook.before_delete, ctx)
    started = time.perf_counter()
    ctx.window = {"start_ns": time.time_ns(), "end_ns": None}
    try:
        shutil.rmtree(options.checkpoint)
    finally:
        seconds = time.perf_counter() - started
        ctx.window["end_ns"] = time.time_ns()
        after = safe_hook_call(hook.after_delete, ctx)
        path = options.output / "report.json"
        if path.is_file():
            report = json.loads(path.read_text())
            if report["run_id"] == options.run_id:
                report["delete_seconds"] = seconds
                report["storage_metrics"]["before_delete"] = before
                report["storage_metrics"]["after_delete"] = after
                _atomic_json(path, report)


def main(argv=None):
    options = build_parser().parse_args(argv)
    phases = _parse_phases(options)
    if not get_driver(options.framework).capabilities.implemented:
        cast(Any, get_driver(options.framework)).build()
    if options.max_shard_size is not None and options.checkpoint_format != "hf":
        raise ValueError("--max-shard-size requires --checkpoint-format hf")
    has_save = "save" in phases
    options.run_id = (
        options.run_id or os.environ.get("GDCP_EVAL_RUN_ID") or uuid.uuid4().hex
    )
    launcher = _resolve_launcher(options)
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    if launcher == "env":
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        node_rank = int(os.environ.get("GROUP_RANK", os.environ.get("NODE_RANK", "0")))
        nnodes = int(os.environ.get("GROUP_WORLD_SIZE", os.environ.get("NNODES", "1")))
        options.ranks = world_size
        options.output = options.output.resolve()
        if rank == 0:
            options.output.mkdir(parents=True, exist_ok=True)
        options.checkpoint = (
            options.checkpoint_root or options.output / "checkpoint"
        ).resolve()
        if rank == 0:
            if has_save and options.checkpoint.exists():
                raise ValueError(
                    "checkpoint-root must be a fresh path when save phase is enabled"
                )
            if not has_save and not options.checkpoint.exists():
                if nnodes > 1:
                    _wait_checkpoint_visible(options.checkpoint)
                if not options.checkpoint.exists():
                    raise FileNotFoundError(
                        f"checkpoint-root does not exist for load-only run: {options.checkpoint}"
                    )
        try:
            _run_rank(
                rank, local_rank, world_size, node_rank, nnodes, options, "env://"
            )
        finally:
            if (
                rank == 0
                and has_save
                and not options.keep
                and options.checkpoint.exists()
            ):
                _delete_checkpoint(options)
        return

    # spawn launcher (single-node file:// rendezvous or multi-node tcp:// rendezvous)
    if options.nnodes < 1 or not (0 <= options.node_rank < options.nnodes):
        raise ValueError("nnodes must be >= 1 and 0 <= node-rank < nnodes")
    if options.nproc_per_node is not None:
        local_ranks = options.nproc_per_node
        if local_ranks < 1:
            raise ValueError("--nproc-per-node must be positive")
        world_size = options.nnodes * local_ranks
        options.ranks = world_size
    else:
        if options.ranks < 1:
            raise ValueError("ranks must be positive")
        if options.ranks % options.nnodes != 0:
            raise ValueError("ranks must be divisible by nnodes")
        world_size = options.ranks
        local_ranks = world_size // options.nnodes

    # Validate parallel spec up front before spawning processes.
    resolve_parallel_spec(
        options.layout,
        world_size,
        dp_replicate=options.dp_replicate,
        dp_shard=options.dp_shard,
        tp=options.tp,
        mesh=options.mesh,
        tp_style=options.tp_style,
        placement_policy=options.placement_policy,
    )

    options.output = options.output.resolve()
    options.output.mkdir(parents=True, exist_ok=True)
    options.checkpoint = (
        options.checkpoint_root or options.output / "checkpoint"
    ).resolve()
    if has_save:
        if options.node_rank == 0 and options.checkpoint.exists():
            raise ValueError("checkpoint-root must be a fresh path")
    else:
        if not options.checkpoint.exists() and options.nnodes > 1:
            _wait_checkpoint_visible(options.checkpoint)
        if not options.checkpoint.exists():
            raise FileNotFoundError(
                f"checkpoint-root does not exist for load-only run: {options.checkpoint}"
            )

    if options.nnodes == 1:
        os.environ.setdefault(
            "GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo"
        )
        rendezvous = options.output / f"rendezvous-{uuid.uuid4().hex}"
        init_method = f"file://{rendezvous}"
    else:
        if not options.master_addr:
            raise ValueError("multi-node spawn mode requires --master-addr")
        init_method = f"tcp://{options.master_addr}:{options.master_port}"

    try:
        torch.multiprocessing.spawn(
            _spawn_worker,
            args=(
                options,
                init_method,
                world_size,
                options.node_rank,
                options.nnodes,
                local_ranks,
            ),
            nprocs=local_ranks,
            join=True,
        )
    finally:
        if (
            options.node_rank == 0
            and has_save
            and not options.keep
            and options.checkpoint.exists()
        ):
            _delete_checkpoint(options)


if __name__ == "__main__":
    main()
