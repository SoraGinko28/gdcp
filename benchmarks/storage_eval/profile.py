"""Opt-in benchmark observers; checkpoint implementations are never modified.

Times are nested inclusive and exclusive wall seconds. Memory is absolute process
RSS/PSS sampled while a stage is active, including phase-boundary observations; it is
not an allocation attribution. The graph census runs after timed calls and is
reported separately. Default benchmark runs do not import or install observers.
"""

import os
import resource
import sys
import threading
import time
import types
import warnings
from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import wraps
from importlib import import_module
from pathlib import Path


def _memory():
    if sys.platform == "linux":
        rss = None
        pss = None
        statm = Path("/proc/self/statm")
        if statm.is_file():
            rss = int(statm.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        rollup = Path("/proc/self/smaps_rollup")
        if rollup.is_file():
            for line in rollup.read_text().splitlines():
                if line.startswith("Pss:"):
                    pss = int(line.split()[1]) * 1024
                    break
        return {"rss": rss, "pss": pss}
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"rss": rss, "pss": None}


def graph_bytes(root):
    """Deduplicated Python graph size, including NumPy buffers, excluding code.

    This is retained object size, not allocator/RSS size. Tensor payload storage,
    interpreter class objects, functions and module globals are excluded.
    """
    seen, stack, total = set(), [root], 0
    classes, class_bytes = Counter(), Counter()
    while stack:
        value = stack.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        size = sys.getsizeof(value)
        total += size
        kind = f"{type(value).__module__}.{type(value).__qualname__}"
        classes[kind] += 1
        class_bytes[kind] += size
        if (
            type(value).__module__ == "numpy"
            and getattr(value, "base", None) is not None
        ):
            stack.append(value.base)
        if isinstance(value, dict):
            stack.extend(value.keys())
            stack.extend(value.values())
        elif isinstance(value, (list, tuple, set, frozenset)):
            stack.extend(value)
        elif not isinstance(value, (types.ModuleType, type)) and hasattr(
            value, "__dict__"
        ):
            module = type(value).__module__
            if module.startswith(("gdcp", "gdtensor", "torch.distributed.checkpoint")):
                stack.append(vars(value))
    return {
        "bytes": total,
        "objects": len(seen),
        "classes": {
            kind: {"objects": count, "shallow_bytes": class_bytes[kind]}
            for kind, count in sorted(classes.items())
        },
    }


def _count_metadata(metadata):
    tensors = getattr(metadata, "state_dict_metadata", {})
    return {
        "metadata_keys": len(tensors),
        "saved_chunk_descriptors": sum(
            len(getattr(item, "chunks", ())) for item in tensors.values()
        ),
        "storage_records": len(getattr(metadata, "storage_data", {}) or {}),
        "planner_records": len(getattr(metadata, "planner_data", {}) or {}),
    }


def _result(value):
    return value.value if type(value).__name__ == "Ok" else value


class StageProfiler:
    """Install bounded observers in one rank, restoring all symbols on exit."""

    def __init__(
        self, rank, *, interval=0.02, object_sizes=False, output=None, patch_specs=None
    ):
        self.rank, self.interval, self.object_sizes = rank, interval, object_sizes
        self.patch_specs = patch_specs
        self.warnings = []
        self.output = Path(output) if output else None
        self.phase_name = "startup"
        self.rows = defaultdict(dict)
        self.counts = defaultdict(dict)
        self.sizes = defaultdict(dict)
        self.stack = []
        self.patches = []
        self.stop = threading.Event()
        self.lock = threading.RLock()
        self.observer_seconds = defaultdict(float)
        self.last_memory: dict[str, int | None] = {"rss": 0, "pss": None}

    def _row(self, phase, stage):
        return self.rows[phase].setdefault(
            stage,
            {
                "calls": 0,
                "seconds": 0.0,
                "inclusive_seconds": 0.0,
                "peak_rss_bytes": 0,
                "peak_pss_bytes": None,
            },
        )

    def _sample(self):
        values = _memory()
        with self.lock:
            self.last_memory = values
            phase = self.phase_name
            stages = {item[0] for item in self.stack} or {"other"}
            for stage in stages:
                row = self._row(phase, stage)
                rss = values["rss"] or 0
                row["peak_rss_bytes"] = max(row["peak_rss_bytes"], rss)
                pss = values.get("pss")
                if pss is not None:
                    row["peak_pss_bytes"] = max(row["peak_pss_bytes"] or 0, pss)
        return values

    def _sample_loop(self):
        while not self.stop.wait(self.interval):
            self._sample()

    @contextmanager
    def stage(self, name):
        started = time.perf_counter()
        with self.lock:
            frame = [name, started, 0.0]
            self.stack.append(frame)
            row = self._row(self.phase_name, name)
            last_rss = self.last_memory["rss"] or 0
            row["peak_rss_bytes"] = max(row["peak_rss_bytes"], last_rss)
            last_pss = self.last_memory.get("pss")
            if last_pss is not None:
                row["peak_pss_bytes"] = max(row["peak_pss_bytes"] or 0, last_pss)
        try:
            yield
        finally:
            ended = time.perf_counter()
            with self.lock:
                self.stack.pop()
                elapsed = ended - started
                row = self._row(self.phase_name, name)
                row["calls"] += 1
                row["inclusive_seconds"] += elapsed
                row["seconds"] += elapsed - frame[2]
                if self.stack:
                    self.stack[-1][2] += elapsed

    @contextmanager
    def phase(self, name):
        self.phase_name = name
        self._sample()
        started = time.perf_counter()
        try:
            yield
        finally:
            values = self._sample()
            elapsed = time.perf_counter() - started
            rows = self.rows[name]
            accounted = sum(
                row["seconds"] for key, row in rows.items() if key != "other"
            )
            other = self._row(name, "other")
            other["seconds"] = elapsed - accounted
            other["inclusive_seconds"] = other["seconds"]
            result = self.report(name)
            result.update(
                seconds=elapsed,
                end_rss_bytes=values["rss"],
                end_pss_bytes=values.get("pss"),
            )
            if self.output:
                # Flush every phase so an interrupted large cell still leaves evidence.
                target = self.output / f"profile-rank-{self.rank:03d}-{name}.json"
                import json

                target.write_text(json.dumps(result, indent=2) + "\n")

    def report(self, name):
        return {
            "stages": self.rows[name],
            "warnings": self.warnings,
            "counts": self.counts[name],
            "object_graphs": self.sizes[name],
            "observer_seconds": self.observer_seconds[name],
            "sample_interval_seconds": self.interval,
            "pss_available": sys.platform == "linux",
            "memory_semantics": (
                "absolute process bytes; short-stage fallback uses latest sample; "
                "retained memory is shared across stages"
            ),
        }

    def _observe(self, label, args, result):
        value = _result(result)
        counts, graph = {}, None
        if label == "mapping":
            table = getattr(value, "table", None)
            if table is not None:
                counts["tensor_rows"] = len(table.named_d_tensors)
                request = getattr(value, "data_request", None)
                if request:
                    counts["ownership_runs"] = sum(
                        len(runs) for runs in request.ownership.values()
                    )
                graph = table
        elif label in ("storage-policy", "rebuild-storage") and isinstance(
            value, tuple
        ):
            table, layout = value
            counts = {
                "tensor_rows": len(table.named_d_tensors),
                "layout_entries": len(layout.tensor_entries),
                "files": len(layout.file_paths),
                "distinct_mesh_lists": len(
                    {id(item) for item in layout.tensor_entries.values()}
                ),
            }
            graph = value
        elif label == "payload-index" and hasattr(value, "slots"):
            counts = {
                "slots": len(value.slots),
                "files": len(value.files),
                "intervals": sum(
                    len(slot.intervals) for _, slot in value.slots.values()
                ),
            }
            graph = value
        elif label.startswith("plan-") and isinstance(value, list):
            counts = {
                "plan_entries": len(value),
                "range_objects": 2 * len(value),
                "copy_bytes": sum(src.size for src, _ in value),
                "maximum_range_bytes": max((src.size for src, _ in value), default=0),
            }
            graph = value
        elif label == "dcp-session-plan" and hasattr(value, "metadata"):
            counts = {
                **_count_metadata(value.metadata),
                "offsets": len(value.offsets),
                "record_fragments": sum(len(items) for items in value.records.values()),
                "record_fragment_bytes": sum(
                    len(raw) for items in value.records.values() for _, raw in items
                ),
            }
            graph = value
        elif label in ("dcp-load-session", "safetensors-offsets") and args:
            session = args[0]
            counts = {
                "offsets": len(session.offsets),
                "slots": len(session.index.slots),
            }
            graph = {"offsets": session.offsets, "index": session.index}
        elif label in ("dcp-metadata", "native-metadata") and hasattr(
            value, "state_dict_metadata"
        ):
            counts = _count_metadata(value)
            graph = value
        elif label == "component-description" and isinstance(value, dict):
            counts = {
                "tensor_records": len(value["tensors"]),
                "file_records": len(value["files"]),
            }
            graph = value
        elif label in ("manifest", "tensor-schema"):
            if label == "manifest":
                components = value.components
                counts = {
                    "components": len(components),
                    "tensor_records": sum(
                        len(item["tensors"]) for item in components.values()
                    ),
                    "file_records": sum(
                        len(item["files"]) for item in components.values()
                    ),
                }
            elif isinstance(value, dict):
                counts = {
                    "components": len(value.get("components", ())),
                    "meshes": len(value.get("meshes", ())),
                }
            graph = value
        elif label == "serialized-metadata" and isinstance(value, bytes):
            counts = {"serialized_bytes": len(value)}
        if counts:
            # Preserve component calls separately; there are at most model/optimizer calls.
            self.counts[self.phase_name].setdefault(label, []).append(counts)
        if graph is not None and self.object_sizes:
            self.sizes[self.phase_name].setdefault(label, []).append(graph_bytes(graph))

    def _wrap(self, function, stage, label=None):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with self.stage(stage):
                value = function(*args, **kwargs)
            if label is not None:
                started = time.perf_counter()
                with self.stage("observer"):
                    self._observe(label, args, value)
                self.observer_seconds[self.phase_name] += time.perf_counter() - started
            return value

        return wrapped

    def __enter__(self):
        specs = {
            "gdcp.core": {
                "_agree": ("rank-agreement-digests", None),
                "_tensor_schema": ("tensor-schema", "tensor-schema"),
                "_publish": ("publish-finish", None),
                "_planned_files": ("inventory", None),
                "_file_writers": ("inventory", None),
            },
            "gdcp.desc": {
                "rebuild_component": ("storage-layout", "rebuild-storage"),
                "read_manifest": ("metadata-read-decode", "manifest"),
                "write_manifest": ("publish-finish", None),
                "describe_component": ("inventory", "component-description"),
            },
            "gdcp.adapters.dcp": {
                "_plan": ("dcp-session-planning", "dcp-session-plan"),
                "read_metadata": ("metadata-read-decode", "dcp-metadata"),
                "_read_native_metadata": ("metadata-read-decode", "native-metadata"),
                "_metadata_bytes": ("publish-finish", "serialized-metadata"),
            },
            "gdcp.hf": {
                "_combined": ("mapping", None),
                "read_headers": ("metadata-read-decode", None),
                "_finalize": ("publish-finish", None),
            },
            "gdtensor.internal.plan": {
                "d_tensors_view_rank_plan_save": ("gdtensor-planning", "plan-save"),
                "d_tensors_view_rank_plan_load": ("gdtensor-planning", "plan-load"),
                "rank_load_files": ("gdtensor-planning", None),
                "validate_rank_save": ("gdtensor-validation", None),
                "validate_rank_load": ("gdtensor-validation", None),
            },
            "gdtensor.internal.constraints": {
                "check_constraints": ("gdtensor-validation", None)
            },
            "gdtensor.internal.layout": {
                "build_payload_index": ("storage-layout", "payload-index")
            },
            "gdtensor_conn._layout": {
                "build_payload_index": ("storage-layout", "payload-index")
            },
            "gdtensor.internal.api": {"_copy": ("payload-io", None)},
            "gdtensor_conn.formats": {"safetensors_header": ("storage-layout", None)},
        }
        if self.patch_specs is None:
            from benchmarks.storage_eval.frameworks import get_driver

            driver_specs = get_driver("fsdp2").profiler_patch_specs()
        else:
            driver_specs = self.patch_specs
        common_specs = [
            (module, name, stage, label, True)
            for module, entries in specs.items()
            for name, (stage, label) in entries.items()
        ]
        originals = {}
        for module_name, name, stage, label, optional in (*common_specs, *driver_specs):
            try:
                function = getattr(import_module(module_name), name)
            except (ImportError, AttributeError):
                self._missing(f"{module_name}.{name}", optional)
                continue
            originals[id(function)] = (function, self._wrap(function, stage, label))
        # Imported aliases must be replaced as well as defining-module symbols.
        for module_name, module in list(sys.modules.items()):
            if module is None or not module_name.startswith(("gdcp", "gdtensor")):
                continue
            for name, value in list(vars(module).items()):
                item = originals.get(id(value))
                if item is not None and item[0] is value:
                    self.patches.append((module, name, value))
                    setattr(module, name, item[1])
        class_specs = [
            (
                "gdcp.policy",
                "PerRankPolicy",
                "plan",
                "storage-layout",
                "storage-policy",
            ),
            (
                "gdcp.adapters.dcp",
                "DcpPolicy",
                "plan",
                "storage-layout",
                "storage-policy",
            ),
            (
                "gdcp.adapters.dcp",
                "_LoadSession",
                "__init__",
                "dcp-load-offsets",
                "dcp-load-session",
            ),
            ("gdcp.adapters.dcp", "_SaveSession", "commit", "publish-finish", None),
            (
                "gdcp.backend",
                "_CoordinatedSaveSession",
                "commit",
                "publish-finish",
                None,
            ),
            (
                "gdtensor_conn.formats",
                "LoadSessionBase",
                "finish",
                "publish-finish",
                None,
            ),
            (
                "gdtensor_conn.formats",
                "SafeTensorsLoadSession",
                "_read_file_offsets",
                "metadata-read-decode",
                "safetensors-offsets",
            ),
            (
                "gdcp._transaction",
                "DirectoryTransaction",
                "publish",
                "publish-finish",
                None,
            ),
        ]
        for module_name, cls_name, name, stage, label in class_specs:
            try:
                cls = getattr(import_module(module_name), cls_name)
                function = getattr(cls, name)
            except (ImportError, AttributeError):
                self._missing(f"{module_name}.{cls_name}.{name}", True)
                continue
            self.patches.append((cls, name, function))
            setattr(cls, name, self._wrap(function, stage, label))
        self.thread = threading.Thread(target=self._sample_loop, daemon=True)
        self.thread.start()
        return self

    def _missing(self, symbol, optional):
        message = f"GDCP profiler symbol unavailable: {symbol}"
        if not optional:
            raise RuntimeError(message)
        self.warnings.append(message)
        warnings.warn(message, RuntimeWarning, stacklevel=3)

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        for owner, name, value in reversed(self.patches):
            setattr(owner, name, value)
