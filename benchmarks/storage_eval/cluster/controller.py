"""Supervise a SharedFS evaluation from the entry host using a steps.jsonl plan."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import re
import shlex
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.storage_eval.cluster.guards import (
    assert_allowed_efs_path,
    atomic_json,
    clock_anchor,
    run_with_timeout,
    timeout_command,
)
from benchmarks.storage_eval.cluster.transport import (
    host_to_vm_ssh_prefix,
    load_inventory,
)
from benchmarks.storage_eval.reporting import write_outputs
from benchmarks.storage_eval.storage_hooks import (
    StorageHookContext,
    open_storage_hook,
    safe_hook_call,
)


def step_hash(step):
    value = {key: val for key, val in step.items() if key != "step_hash"}
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _expected_phases(step):
    return {
        phase if repeat == 1 else f"{phase}#r{repeat}"
        for repeat in range(1, step["repeats"] + 1)
        for phase in step["phases"]
    }


def validate_report(report, step):
    if not isinstance(report, dict):
        raise ValueError("Invalid report.json: expected an object")
    phases, arguments = report.get("phases"), report.get("arguments")
    cluster = report.get("cluster")
    if (
        not isinstance(phases, dict)
        or set(phases) != _expected_phases(step)
        or type(report.get("bytes")) is not int
        or report["bytes"] <= 0
        or report.get("run_id") != step["run_id"]
        or not isinstance(arguments, dict)
        or arguments.get("case_id") != step["case_id"]
        or arguments.get("step_name") != step["name"]
        or not isinstance(cluster, dict)
        or cluster.get("world_size") != step["ranks"]
        or report.get("framework") != step["framework"]
    ):
        raise ValueError("Invalid report.json for this run, step, or topology")
    for phase, row in phases.items():
        window = row.get("window") if isinstance(row, dict) else None
        if (
            not isinstance(row, dict)
            or type(row.get("seconds")) not in (int, float)
            or not 0 < row["seconds"] < float("inf")
            or type(row.get("moved_bytes")) is not int
            or row["moved_bytes"] < 0
            or not isinstance(window, dict)
            or type(window.get("start_ns")) is not int
            or type(window.get("end_ns")) is not int
            or not 0 < window["start_ns"] <= window["end_ns"]
        ):
            raise ValueError(f"Invalid report.json phase {phase}")
    return report


def select_nodes(inventory, ranks):
    nodes = inventory["nodes"]
    for count in range(min(ranks, len(nodes)), 0, -1):
        if ranks % count == 0 and all(
            ranks // count <= n["local_ranks"] for n in nodes[:count]
        ):
            return nodes[:count]
    raise ValueError(
        f"W={ranks} cannot use equal ranks per node within the inventory limits"
    )


class SSH:
    def __init__(self, inventory, remote_root, control_root):
        self.repo = Path(remote_root) / "gdcp"
        Path(control_root).mkdir(parents=True, exist_ok=True)
        self.prefix = [
            *host_to_vm_ssh_prefix(inventory["ssh_config"]),
            "-o",
            "ControlMaster=auto",
            "-o",
            "ControlPersist=60",
            "-o",
            f"ControlPath={Path(control_root) / '%C'}",
        ]

    def call(self, node, command, *, seconds=15, data=None, missing_ok=False):
        remote = shlex.join(timeout_command(command, seconds, kill=10))
        proc = run_with_timeout(
            [*self.prefix, node["ssh_target"], remote],
            seconds + 12,
            input=data,
            capture_output=True,
            text=True,
        )
        if missing_ok and proc.returncode == 44:
            return None
        if proc.returncode != 0:
            detail = proc.stderr.strip()[-500:]
            raise RuntimeError(
                f"{node['ssh_target']} returned {proc.returncode}: {detail}"
            )
        return proc.stdout

    def agent(self, node, command, **kwargs):
        return self.call(
            node,
            [
                "env",
                f"PYTHONPATH={self.repo}",
                node.get("python", "python3"),
                "-m",
                "benchmarks.storage_eval.cluster.node_agent",
                *command,
            ],
            **kwargs,
        )

    def launch(self, node, spec):
        self.agent(node, ["launch"], data=json.dumps(spec))

    def read_json(self, node, path, *, missing_ok=False):
        raw = self.call(
            node,
            [
                "sh",
                "-c",
                'test -f "$1" || exit 44; exec cat -- "$1"',
                "read-json",
                path,
            ],
            missing_ok=True,
        )
        if raw is None:
            if missing_ok:
                return None
            raise FileNotFoundError(f"{node['ssh_target']}: missing {path}")
        return json.loads(raw)

    def abort(self, node, node_dir):
        self.call(
            node,
            ["sh", "-c", 'mkdir -p -- "$1" && touch -- "$1/ABORT"', "abort", node_dir],
        )

    def port(self, node):
        source = "import socket,sys;s=socket.socket();s.bind((sys.argv[1],0));print(s.getsockname()[1])"
        raw = self.call(
            node, [node.get("python", "python3"), "-c", source, node["address"]]
        )
        assert raw is not None
        return int(raw)

    def delete(self, node, step, mount, seconds):
        raw = self.agent(
            node,
            [
                "delete",
                "--path",
                step["checkpoint"],
                "--mount",
                mount,
                "--run-id",
                step["run_id"],
                "--seconds",
                seconds,
            ],
            seconds=seconds + 12,
        )
        assert raw is not None
        return json.loads(raw)["delete_seconds"]

    def check_fresh_checkpoint(self, node, step, mount):
        self.agent(
            node,
            [
                "check-fresh",
                "--path",
                step["checkpoint"],
                "--mount",
                mount,
                "--run-id",
                step["run_id"],
            ],
        )

    def orphans(self, node, run_id, *, reap=False):
        action = "reap" if reap else "orphans"
        raw = self.agent(node, [action, run_id])
        assert raw is not None
        return json.loads(raw)


def _fanout(items, fn):
    with ThreadPoolExecutor(max_workers=len(items)) as pool:
        jobs = [pool.submit(fn, *item) for item in items]
        results = []
        for job in jobs:
            try:
                results.append(job.result())
            except Exception as exc:
                results.append(exc)
    return results


class Controller:
    def __init__(
        self,
        steps,
        inventory,
        run_dir,
        *,
        manifest=None,
        transport=None,
        interval=3,
        heartbeat_timeout=45,
        delete_timeout=120,
    ):
        self.steps = steps
        self.inventory = inventory
        self.run_dir = Path(run_dir)
        self.interval = interval
        self.heartbeat_timeout = heartbeat_timeout
        self.delete_timeout = delete_timeout
        self.remote: Any = transport
        self.mount = inventory["mount"]
        self.run_id = steps[0]["run_id"]
        self.ports = set()
        self.attempt = uuid.uuid4().hex[:12]
        self.case_errors: dict[str, Any] = {}
        self.case_deletes: dict[str, Any] = {}
        self.status: dict[str, Any] = {
            "run_id": self.run_id,
            "manifest": manifest,
            "state": "starting",
            "heartbeat_at": None,
            "current": None,
            "progress": {"completed": 0, "total": len(steps)},
            "nodes": {},
            "guards": inventory.get("guards", {}),
            "storage": {},
            "last_error": None,
        }
        self._validate_plan()

    def _validate_plan(self):
        seen = set()
        root = self.steps[0]["remote_root"]
        if not re.fullmatch(r"/root/gdcp-eval-[A-Za-z0-9._-]+", root):
            raise ValueError("Remote root must be /root/gdcp-eval-<tag>")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", self.run_id):
            raise ValueError("Invalid run ID")
        for step in self.steps:
            if (
                step["schema_version"] != 1
                or step["run_id"] != self.run_id
                or step["remote_root"] != root
                or step["step_hash"] != step_hash(step)
                or step["step_hash"] in seen
            ):
                raise ValueError(
                    "Mixed run IDs, duplicate steps, or incorrect step hash"
                )
            if any(
                not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", step[field])
                for field in ("case_id", "name")
            ):
                raise ValueError("Case and step names must be path components")
            seen.add(step["step_hash"])
            path = assert_allowed_efs_path(step["checkpoint"], self.mount)
            expected = Path(self.mount) / f"gdcp-eval-{self.run_id}" / step["case_id"]
            if path != expected:
                raise ValueError("Checkpoint path must match this run and case ID")
            selected = select_nodes(self.inventory, step["ranks"])
            if step["node_ids"] != [node["id"] for node in selected]:
                raise ValueError(
                    "Plan node allocation differs from the current inventory"
                )
            phases = step["phases"]
            if (
                not phases
                or not set(phases) <= {"save", "load", "cold-load", "warm-load"}
                or len(set(phases)) != len(phases)
                or step["repeats"] < 1
                or step["timeout"] <= 0
            ):
                raise ValueError("Invalid phase schedule, repeat count or timeout")
            argv = step["python_args"]
            if (
                argv[:2] != ["-m", "benchmarks.storage_eval.run"]
                or argv.count("--checkpoint-root") != 1
                or argv[argv.index("--checkpoint-root") + 1] != step["checkpoint"]
                or any(arg.startswith("--checkpoint-root=") for arg in argv)
                or "--keep" not in argv
            ):
                raise ValueError(
                    "Plan command must use the guarded checkpoint with --keep"
                )

    def _publish(self):
        self.status["heartbeat_at"] = time.time()
        atomic_json(self.run_dir / "status.json", self.status)

    def _event(self, event, **data):
        with (self.run_dir / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(event=event, at=time.time(), **data)) + "\n")

    def _stop_requested(self):
        return (self.run_dir / "STOP").exists()

    def _groups(self):
        groups = {}
        for step in self.steps:
            groups.setdefault(step["case_id"], []).append(step)
        return groups.values()

    def step_context(self, step, nodes):
        return StorageHookContext(
            run_id=self.run_id,
            case_id=step["case_id"],
            step=step["name"],
            role="cluster",
            node_hosts=[node["ssh_target"] for node in nodes],
            checkpoint_dir=Path(step["checkpoint"]),
            output_dir=self.run_dir,
            nnodes=len(nodes),
            world_size=step["ranks"],
            mount_point=self.mount,
            checkpoint_rel_path=str(Path(step["checkpoint"]).relative_to(self.mount)),
            source_topology=step.get("source_topology"),
            target_topology=step["topology"],
            source_run_id=self.run_id if step.get("source_topology") else None,
            fs_type=self.inventory.get("protocol"),
            expected_bytes=step.get("expected_bytes"),
            checkpoint_format=step["format"],
            model=step["model"],
            state=step["state"],
            layout=step["topology"]["layout"],
            clock_anchor=clock_anchor(),
        )

    def _preflight(self, step):
        nodes = select_nodes(self.inventory, step["ranks"])
        hook, error = open_storage_hook(
            step.get("storage_hook"), step.get("storage_hook_config")
        )
        ctx = self.step_context(step, nodes)
        return nodes, hook, ctx, error or safe_hook_call(hook.preflight, ctx)

    def _node_spec(self, step, node, index, nodes, port, ctx):
        node_dir = (
            Path(step["remote_root"])
            / "runs"
            / self.run_id
            / "nodes"
            / self.attempt
            / step["case_id"]
            / step["name"]
            / str(node["id"])
        )
        output = node_dir / "output"
        repo = Path(step["remote_root"]) / "gdcp"
        env = {
            "PYTHONPATH": f"{step['remote_root']}/gdcp:{repo}",
            "OMP_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "GLOO_SOCKET_IFNAME": node["interface"],
        }
        argv = [
            node["python"],
            *step["python_args"],
            "--output",
            str(output),
            "--launcher",
            "spawn",
            "--nnodes",
            str(len(nodes)),
            "--node-rank",
            str(index),
            "--nproc-per-node",
            str(step["ranks"] // len(nodes)),
            "--master-addr",
            nodes[0]["address"],
            "--master-port",
            str(port),
        ]
        guards = self.inventory.get("guards", {})
        keys = (
            "case_id",
            "step",
            "node_hosts",
            "mount_point",
            "fs_type",
            "checkpoint_rel_path",
            "source_topology",
            "target_topology",
            "source_run_id",
            "expected_bytes",
            "checkpoint_format",
            "model",
            "state",
            "layout",
        )
        return {
            "node_dir": str(node_dir),
            "output": str(output),
            "checkpoint": step["checkpoint"],
            "mount": self.mount,
            "run_id": self.run_id,
            "cwd": str(repo),
            "command": argv,
            "env": env,
            "node_rank": index,
            "nnodes": len(nodes),
            "ranks": step["ranks"],
            "timeout": step["timeout"],
            "storage_hook": step.get("storage_hook"),
            "storage_hook_config": step.get("storage_hook_config"),
            "max_pss_gib": guards.get("max_vm_pss_gib", 100),
            "min_mem_available_gib": guards.get("min_vm_mem_available_gib", 8),
            "warn_pss_gib": guards.get("warn_vm_pss_gib", 85),
            "warn_mem_available_gib": guards.get("warn_vm_mem_available_gib", 12),
            "hook_context": {key: getattr(ctx, key) for key in keys},
        }

    def _abort_and_drain(self, pairs):
        sent = _fanout(
            pairs, lambda node, spec: self.remote.abort(node, spec["node_dir"])
        )
        deadline = time.monotonic() + self.heartbeat_timeout
        reap_after = time.monotonic() + min(7, self.heartbeat_timeout / 2)
        while True:
            states = _fanout(
                pairs,
                lambda node, spec: self.remote.read_json(
                    node,
                    str(Path(spec["node_dir"]) / "node-status.json"),
                    missing_ok=True,
                ),
            )
            terminal = all(
                isinstance(row, dict)
                and row.get("state") in {"passed", "failed", "aborted"}
                and not row.get("procs")
                for row in states
            )
            if terminal or time.monotonic() >= reap_after:
                results = _fanout(
                    pairs,
                    lambda node, spec, reap=not terminal: self.remote.orphans(
                        node, self.run_id, reap=reap
                    ),
                )
                if all(isinstance(row, list) and not row for row in results) and (
                    terminal or all(not isinstance(row, Exception) for row in sent)
                ):
                    return
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"Could not verify process drain on all nodes: {results}"
                    )
            time.sleep(self.interval)

    def _execute(self, step, nodes, ctx):
        for _ in range(20):
            port = self.remote.port(nodes[0])
            if port not in self.ports:
                self.ports.add(port)
                break
        else:
            raise RuntimeError("Could not allocate a fresh rendezvous port")
        pairs = [
            (node, self._node_spec(step, node, index, nodes, port, ctx))
            for index, node in enumerate(nodes)
        ]
        self.status["current"]["port"] = port
        self._publish()
        try:
            if self._stop_requested():
                raise InterruptedError("STOP requested")
            results = _fanout(pairs, self.remote.launch)
            if any(isinstance(row, Exception) for row in results):
                raise RuntimeError(f"Node launch failed: {results}")
            deadline = time.monotonic() + step["timeout"] + self.heartbeat_timeout
            grace = time.monotonic() + self.heartbeat_timeout
            while True:
                if self._stop_requested():
                    raise InterruptedError("STOP requested")
                results = _fanout(
                    pairs,
                    lambda node, spec: self.remote.read_json(
                        node,
                        str(Path(spec["node_dir"]) / "node-status.json"),
                        missing_ok=True,
                    ),
                )
                for (node, _), result in zip(pairs, results):  # noqa: B905
                    if isinstance(result, Exception):
                        raise RuntimeError(
                            f"Node {node['id']} status check failed: {result}"
                        )
                    if result is None:
                        if time.monotonic() > grace:
                            raise RuntimeError(
                                f"Node {node['id']} missed its first heartbeat"
                            )
                        continue
                    self.status["nodes"][str(node["id"])] = result
                    self._publish()
                    if result["state"] in ("failed", "aborted") or result.get("breach"):
                        raise RuntimeError(f"Node {node['id']} failed: {result}")
                    if (
                        result["state"] != "passed"
                        and time.time() - result["heartbeat_at"]
                        > self.heartbeat_timeout
                    ):
                        raise RuntimeError(f"Node {node['id']} heartbeat stalled")
                if all(
                    result
                    and result["state"] == "passed"
                    and result["returncode"] == 0
                    and not result["procs"]
                    for result in results
                ):
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError("Step timed out while polling node agents")
                time.sleep(self.interval)
            report = self.remote.read_json(
                nodes[0], str(Path(pairs[0][1]["output"]) / "report.json")
            )
            return validate_report(report, step)
        except BaseException:
            self._event("abort-broadcast", step_hash=step["step_hash"])
            try:
                self._abort_and_drain(pairs)
            except Exception:
                self.status["storage"]["drain_unverified"] = True
                raise
            raise

    def _cleanup(self, step, node, hook, ctx):
        if self.status["storage"].get("drain_unverified"):
            raise RuntimeError(
                "Checkpoint retained because process drain could not be verified"
            )
        window: dict[str, Any] = {"start_ns": time.time_ns(), "end_ns": None}
        ctx.window = window
        self.status["storage"]["before_delete"] = safe_hook_call(
            hook.before_delete, ctx
        )
        try:
            seconds = self.remote.delete(node, step, self.mount, self.delete_timeout)
            self.status["storage"]["delete_seconds"] = seconds
            self.case_deletes[step["case_id"]] = seconds
            self._event(
                "checkpoint-deleted",
                checkpoint=step["checkpoint"],
                delete_seconds=seconds,
            )
            return seconds
        finally:
            window["end_ns"] = time.time_ns()
            self.status["storage"]["after_delete"] = safe_hook_call(
                hook.after_delete, ctx
            )

    def _run_group(self, group):
        first = group[0]
        first_nodes = select_nodes(self.inventory, first["ranks"])
        case_ctx = self.step_context(first, first_nodes)
        case_hook, _ = open_storage_hook(
            first.get("storage_hook"), first.get("storage_hook_config")
        )
        storage: dict[str, Any] = {
            "case_start": safe_hook_call(case_hook.on_case_start, case_ctx),
        }
        self.status["storage"] = storage
        active = first
        error = None
        owns_checkpoint = False
        try:
            if "save" in first["phases"]:
                self.remote.check_fresh_checkpoint(first_nodes[0], first, self.mount)
            owns_checkpoint = True
            for active in group:
                if self._stop_requested():
                    raise InterruptedError("STOP requested")
                self.status["current"] = {
                    "case_id": active["case_id"],
                    "step": active["name"],
                    "step_hash": active["step_hash"],
                }
                self.status["nodes"] = {}
                self._publish()
                nodes, hook, ctx, preflight = self._preflight(active)
                storage["preflight"] = preflight
                if preflight["status"] == "fail":
                    raise RuntimeError(f"Storage preflight veto: {preflight}")
                storage["step_start"] = safe_hook_call(hook.on_step_start, ctx)
                self._event("step-started", **self.status["current"])
                try:
                    report = self._execute(active, nodes, ctx)
                    ctx.file_inventory = report.get("files", {})
                    ctx.window = {
                        f"{edge}_ns": select(
                            row["window"][f"{edge}_ns"]
                            for row in report["phases"].values()
                        )
                        for edge, select in (("start", min), ("end", max))
                    }
                    if "save" in active["phases"]:
                        storage["published"] = safe_hook_call(
                            hook.on_checkpoint_published, ctx
                        )
                    storage["merged"] = safe_hook_call(
                        hook.merge,
                        [
                            row["storage"]["stop_sampler"]
                            for row in self.status["nodes"].values()
                            if "stop_sampler" in row.get("storage", {})
                        ],
                    )
                    if not active["keep"]:
                        report["delete_seconds"] = self._cleanup(
                            active, nodes[0], hook, ctx
                        )
                    else:
                        report["delete_seconds"] = None
                    destination = self.run_dir / "reports" / active["case_id"]
                    destination.mkdir(parents=True, exist_ok=True)
                    report["step_hash"] = active["step_hash"]
                    atomic_json(destination / f"{active['name']}.json", report)
                    self.status["progress"]["completed"] += 1
                    self._event("step-passed", step_hash=active["step_hash"])
                finally:
                    storage["step_end"] = safe_hook_call(hook.on_step_end, ctx)
            self._event(
                "case-passed",
                case_id=first["case_id"],
                hashes=[step["step_hash"] for step in group],
            )
        except BaseException as exc:
            error = exc
            self.case_errors[first["case_id"]] = str(exc)
            storage["abort"] = safe_hook_call(case_hook.on_abort, case_ctx)
            if owns_checkpoint:
                try:
                    self._cleanup(active, first_nodes[0], case_hook, case_ctx)
                except Exception as cleanup_error:
                    storage["cleanup_error"] = str(cleanup_error)
            raise
        finally:
            storage["case_end"] = safe_hook_call(case_hook.on_case_end, case_ctx)
            if error:
                self._event("case-failed", case_id=first["case_id"], error=str(error))

    def _resume_groups(self):
        path = self.run_dir / "events.jsonl"
        completed = {}
        started = set()
        if path.exists():
            for line in path.read_text().splitlines():
                event = json.loads(line)
                if event["event"] == "step-started":
                    started.add(event["case_id"])
                if event["event"] == "case-passed":
                    completed[event["case_id"]] = event["hashes"]
        return started, completed

    def _report_path(self, step):
        return self.run_dir / "reports" / step["case_id"] / f"{step['name']}.json"

    def _reports_present(self, group):
        try:
            return all(
                validate_report(
                    json.loads(self._report_path(step).read_text()), step
                ).get("step_hash")
                == step["step_hash"]
                for step in group
            )
        except (OSError, ValueError):
            return False

    def _write_results(self, started):
        records = []
        for group in self._groups():
            first = group[0]
            case_id = first["case_id"]
            reports = []
            for step in group:
                path = self._report_path(step)
                if not path.is_file():
                    continue
                report = json.loads(path.read_text())
                if report.get("step_hash") == step["step_hash"]:
                    reports.append(
                        {
                            "name": step["name"],
                            "ranks": step["ranks"],
                            "layout": step["topology"]["layout"],
                            "bytes": report["bytes"],
                            "file_count": report.get(
                                "file_count", len(report.get("files", {}))
                            ),
                            "phases": report["phases"],
                            "delete_seconds": report["delete_seconds"],
                        }
                    )
            if reports or case_id in self.case_errors:
                records.append(
                    {
                        "case_id": case_id,
                        "category": first.get("category", "sharedfs"),
                        "model": first["model"],
                        "ranks": first["ranks"],
                        "state": first["state"],
                        "layout": first["topology"]["layout"],
                        "framework": first["framework"],
                        "checkpoint_format": first["format"],
                        "steps": reports,
                        "status": (
                            "pass"
                            if case_id not in self.case_errors
                            and len(reports) == len(group)
                            else "fail"
                        ),
                        "error": self.case_errors.get(case_id),
                        "delete_seconds": self.case_deletes.get(
                            case_id, reports[-1]["delete_seconds"] if reports else None
                        ),
                    }
                )
        write_outputs(self.run_dir, {}, records, time.monotonic() - started)

    def run(self, *, resume=False, dry_run=False):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with (self.run_dir / "controller.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if dry_run:
                self.status["state"] = "dry-run"
                self.status["planned"] = [
                    {
                        key: step[key]
                        for key in ("case_id", "name", "step_hash", "node_ids")
                    }
                    for step in self.steps
                ]
                self._publish()
                return self.status
            if self.remote is None:
                self.remote = SSH(
                    self.inventory,
                    self.steps[0]["remote_root"],
                    Path(self.steps[0]["remote_root"]) / "ssh",
                )
            events = self.run_dir / "events.jsonl"
            if events.exists() and not resume:
                raise ValueError(
                    "Run already has events; use --resume or a fresh run ID"
                )
            started, completed = self._resume_groups() if resume else (set(), {})
            started_at = time.monotonic()
            self.status["state"] = "running"
            self._publish()
            try:
                for group in self._groups():
                    first = group[0]
                    case_id = first["case_id"]
                    if self._stop_requested():
                        raise InterruptedError("STOP requested")
                    if completed.get(case_id) == [
                        step["step_hash"] for step in group
                    ] and self._reports_present(group):
                        self.status["progress"]["completed"] += len(group)
                        self._event(
                            "case-skipped",
                            case_id=case_id,
                            reason="matching step hashes",
                        )
                        self._publish()
                        continue
                    if case_id in started:
                        nodes, hook, ctx, _ = self._preflight(first)
                        all_nodes = self.inventory["nodes"]
                        results = _fanout(
                            [(node,) for node in all_nodes],
                            lambda node: self.remote.orphans(
                                node, self.run_id, reap=True
                            ),
                        )
                        if any(
                            not isinstance(result, list) or result for result in results
                        ):
                            raise RuntimeError(
                                f"Cannot resume until earlier ranks drain: {results}"
                            )
                        self._cleanup(first, nodes[0], hook, ctx)
                        for step in group:
                            self._report_path(step).unlink(missing_ok=True)
                    self._run_group(group)
                self.status.update(state="passed", current=None)
            except (InterruptedError, KeyboardInterrupt) as exc:
                self.status.update(
                    state="aborted", last_error=str(exc) or "interrupted"
                )
            except Exception as exc:
                self.status.update(state="failed", last_error=str(exc))
            self._event(
                "run-ended", state=self.status["state"], error=self.status["last_error"]
            )
            self._publish()
            self._write_results(started_at)
            return self.status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    run.add_argument("--steps", type=Path, required=True)
    run.add_argument("--inventory", type=Path)
    run.add_argument("--output", type=Path)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--dry-run", action="store_true")
    stop = sub.add_parser("stop")
    stop.add_argument("--run-id", required=True)
    stop.add_argument(
        "--remote-root", type=Path, default=Path(__file__).resolve().parents[3]
    )
    args = parser.parse_args(argv)
    if args.action == "stop":
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.run_id):
            parser.error("Invalid run ID")
        directory = args.remote_root / "runs" / args.run_id
        if not directory.is_dir() or directory.is_symlink():
            parser.error(f"Run directory missing or unsafe: {directory}")
        sentinel = directory / "STOP"
        if sentinel.is_symlink():
            parser.error(f"STOP sentinel is a symlink: {sentinel}")
        sentinel.touch()
        return
    steps = [
        json.loads(line) for line in args.steps.read_text().splitlines() if line.strip()
    ]
    if not steps:
        parser.error("steps.jsonl is empty")
    root = Path(steps[0]["remote_root"])
    manifest = root / "MANIFEST.json"
    if not args.dry_run and not manifest.is_file():
        parser.error(f"Sync the source bundle first; missing {manifest}")
    if not args.dry_run and args.output is not None:
        parser.error(
            "--output is for local dry-run; live status uses <remote-root>/runs/<run-id>"
        )
    if args.dry_run and args.output is None:
        parser.error("--dry-run requires a local --output")
    controller = Controller(
        steps,
        load_inventory(args.inventory),
        args.output or root / "runs" / steps[0]["run_id"],
        manifest=json.loads(manifest.read_text()) if manifest.is_file() else None,
    )
    result = controller.run(resume=args.resume, dry_run=args.dry_run)
    print(json.dumps(result, indent=2))
    if result["state"] in ("failed", "aborted"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
