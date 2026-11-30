"""Run and supervise one VM's ranks using only the Python standard library."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.storage_eval.cluster.guards import (
    GIB,
    assert_allowed_efs_path,
    atomic_json,
    clock_anchor,
    find_orphans,
    group_processes,
    read_mem_available,
    read_process_group_pss,
    run_with_timeout,
    timeout_command,
)
from benchmarks.storage_eval.storage_hooks import (
    StorageHookContext,
    open_storage_hook,
    safe_hook_call_async,
)


def _signal_group(group, signum):
    try:
        os.killpg(group, signum)
    except ProcessLookupError:
        pass


def _rank_command(spec):
    executable = shutil.which("timeout") or shutil.which("gtimeout")
    if executable:
        command = timeout_command(spec["command"], spec["timeout"], foreground=True)
        command[0] = executable
        return command
    return spec["command"]


def _validate_spec(spec):
    if not re.fullmatch(r"[A-Za-z0-9._-]+", spec["run_id"]):
        raise ValueError("Invalid run ID")
    if spec["timeout"] <= 0 or spec.get("sample_interval", 1) <= 0:
        raise ValueError("Timeout and sample interval must be positive")
    if spec.get("mount"):
        checkpoint = assert_allowed_efs_path(spec["checkpoint"], spec["mount"])
        if (
            checkpoint.relative_to(spec["mount"]).parts[0]
            != f"gdcp-eval-{spec['run_id']}"
        ):
            raise ValueError("Checkpoint directory belongs to a different run ID")


async def _run(spec):
    _validate_spec(spec)
    directory = Path(spec["node_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    output = Path(spec["output"])
    output.mkdir(parents=True, exist_ok=True)
    for child in ("tmp", "cache"):
        (directory / child).mkdir(exist_ok=True)
    hook, hook_error = open_storage_hook(
        spec.get("storage_hook"), spec.get("storage_hook_config")
    )
    ctx = StorageHookContext(
        run_id=spec["run_id"],
        checkpoint_dir=Path(spec["checkpoint"]),
        output_dir=output,
        node_rank=spec.get("node_rank", 0),
        hostname=socket.gethostname(),
        world_size=spec.get("ranks", 1),
        nnodes=spec.get("nnodes", 1),
        role="node",
        clock_anchor=clock_anchor(),
        **spec.get("hook_context", {}),
    )
    status_path = directory / "node-status.json"
    status: dict[str, Any] = {
        "state": "starting",
        "pss_gib": None,
        "pss_peak_gib": None,
        "mem_avail_gib": None,
        "mem_avail_min_gib": None,
        "procs": [],
        "heartbeat_at": time.time(),
        "breach": None,
        "returncode": None,
        "storage": {"load_hook": hook_error},
    }

    def publish():
        status["heartbeat_at"] = time.time()
        atomic_json(status_path, status)

    event_loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        event_loop.add_signal_handler(signum, stop.set)

    async def call_hook(fn, *args):
        try:
            return await asyncio.wait_for(
                safe_hook_call_async(fn, *args), timeout=spec.get("hook_timeout", 10)
            )
        except (TimeoutError, asyncio.TimeoutError):  # noqa: UP041
            return {
                "schema_version": 1,
                "hook": hook.name,
                "scope": "node",
                "status": "error",
                "window": ctx.window,
                "metrics": {},
                "error": "hook timed out",
            }

    child = None
    started = time.monotonic()
    ctx.window = {"start_ns": time.time_ns(), "end_ns": None}
    publish()
    try:
        if (directory / "ABORT").exists():
            status.update(state="aborted", breach="ABORT", returncode=125)
        else:
            status["storage"]["start_sampler"] = await call_hook(
                hook.start_sampler, ctx
            )
        if stop.is_set() or (directory / "ABORT").exists():
            status.update(state="aborted", breach="ABORT", returncode=125)
        if not status["breach"]:
            env = dict(os.environ, **spec.get("env", {}))
            env.update(
                GDCP_EVAL_RUN_ID=spec["run_id"],
                TMPDIR=str(directory / "tmp"),
                XDG_CACHE_HOME=str(directory / "cache"),
                GDTENSOR_CACHE_DIR=str(directory / "cache" / "gdtensor"),
                HF_HOME=str(directory / "cache" / "hf"),
            )
            with (directory / "ranks.log").open("ab", buffering=0) as log:
                child = subprocess.Popen(
                    _rank_command(spec),
                    cwd=spec.get("cwd"),
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            status.update(state="running", process_group=child.pid)
            publish()
        while child is not None and child.poll() is None:
            pss, pids = read_process_group_pss(child.pid)
            available = read_mem_available()
            pss_gib = pss / GIB if pss is not None else None
            available_gib = available / GIB if available is not None else None
            status.update(pss_gib=pss_gib, mem_avail_gib=available_gib, procs=pids)
            warnings = []
            if pss_gib is not None:
                status["pss_peak_gib"] = max(status["pss_peak_gib"] or 0, pss_gib)
                if pss_gib > spec.get("warn_pss_gib", 85):
                    warnings.append("process-group PSS above warning threshold")
            if available_gib is not None:
                previous = status["mem_avail_min_gib"]
                status["mem_avail_min_gib"] = (
                    min(previous, available_gib)
                    if previous is not None
                    else available_gib
                )
                if available_gib < spec.get("warn_mem_available_gib", 12):
                    warnings.append("MemAvailable below warning threshold")
            status["warnings"] = warnings
            if stop.is_set() or (directory / "ABORT").exists():
                status["breach"] = "ABORT"
            elif pss_gib is not None and pss_gib > spec.get("max_pss_gib", 100):
                status["breach"] = "PSS"
            elif available_gib is not None and available_gib < spec.get(
                "min_mem_available_gib", 8
            ):
                status["breach"] = "MemAvailable"
            elif time.monotonic() - started >= spec["timeout"]:
                status["breach"] = "timeout"
            heartbeat = spec.get("workload_heartbeat")
            if heartbeat and not status["breach"]:
                path = Path(heartbeat)
                age = (
                    time.time() - path.stat().st_mtime
                    if path.exists()
                    else time.monotonic() - started
                )
                if age > spec.get("heartbeat_timeout", 30):
                    status["breach"] = "heartbeat stall"
            publish()
            if status["breach"]:
                break
            await asyncio.sleep(spec.get("sample_interval", 1))
    except Exception as exc:
        status["breach"] = f"agent: {type(exc).__name__}: {exc}"
    finally:
        if child is not None:
            if child.poll() is None or group_processes(child.pid):
                status["state"] = "draining"
                publish()
                _signal_group(child.pid, signal.SIGTERM)
                deadline = time.monotonic() + spec.get("termination_grace", 5)
                while time.monotonic() < deadline and (
                    child.poll() is None or group_processes(child.pid)
                ):
                    await asyncio.sleep(0.05)
                _signal_group(child.pid, signal.SIGKILL)
                try:
                    child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    status["breach"] = "process group failed to drain"
            status["procs"] = group_processes(child.pid)
            status["returncode"] = child.poll()
            if status["returncode"] == 124 and not status["breach"]:
                status["breach"] = "timeout"
            if status["procs"]:
                status["breach"] = "process group failed to drain"
        ctx.window["end_ns"] = time.time_ns()
        if status["breach"]:
            status["storage"]["on_abort"] = await call_hook(hook.on_abort, ctx)
        status["storage"]["stop_sampler"] = await call_hook(hook.stop_sampler, ctx)
        if status["breach"] == "ABORT":
            status["state"] = "aborted"
        elif status["breach"] or status["returncode"] != 0:
            status["state"] = "failed"
        else:
            status["state"] = "passed"
        publish()
        for signum in (signal.SIGTERM, signal.SIGINT):
            event_loop.remove_signal_handler(signum)
    return status


def run_node(spec):
    return asyncio.run(_run(spec))


def _run_checkpoint(path, mount, run_id):
    target = assert_allowed_efs_path(path, mount)
    parts = target.relative_to(mount).parts
    if len(parts) < 2 or parts[0] != f"gdcp-eval-{run_id}":
        raise ValueError("Expected a checkpoint subdirectory of this run")
    return target


def _delete(path, mount, seconds, run_id):
    target = _run_checkpoint(path, mount, run_id)
    started = time.perf_counter()
    run_with_timeout(["rm", "-rf", "--", target], seconds, kill=10, check=True)
    return {"delete_seconds": time.perf_counter() - started}


def main(argv=None):
    import sys

    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("run")
    launch = sub.add_parser("launch")
    launch.add_argument("--python", default=sys.executable)
    for action in ("delete", "check-fresh"):
        checkpoint = sub.add_parser(action)
        for name in ("path", "mount", "run-id"):
            checkpoint.add_argument(f"--{name}", required=True)
        if action == "delete":
            checkpoint.add_argument("--seconds", type=int, default=120)
    for action in ("orphans", "reap"):
        sub.add_parser(action).add_argument("run_id")
    args = cli.parse_args(argv)
    if args.action == "check-fresh":
        target = _run_checkpoint(args.path, args.mount, args.run_id)
        if target.exists():
            raise FileExistsError(f"Existing checkpoint path: {target}")
        return
    if args.action == "delete":
        print(json.dumps(_delete(args.path, args.mount, args.seconds, args.run_id)))
        return
    if args.action in ("orphans", "reap"):
        if args.action == "reap":
            for signum in (signal.SIGTERM, signal.SIGKILL):
                pids = find_orphans(args.run_id)
                if not pids:
                    break
                for pid in pids:
                    if pid in (os.getpid(), os.getppid()):
                        continue
                    try:
                        os.kill(pid, signum)
                    except ProcessLookupError:
                        pass
                time.sleep(1)
        print(json.dumps(find_orphans(args.run_id)))
        return
    if args.action == "launch":
        import sys

        spec = json.load(sys.stdin)
        _validate_spec(spec)
        node_dir = Path(spec["node_dir"])
        node_dir.mkdir(parents=True, exist_ok=True)
        (node_dir / "node-status.json").unlink(missing_ok=True)
        spec_path = node_dir / "agent-spec.json"
        atomic_json(spec_path, spec)
        command = timeout_command(
            [args.python, "-m", "benchmarks.storage_eval.cluster.node_agent", "run"],
            spec["timeout"] + 90,
        )
        with spec_path.open() as data, (node_dir / "agent.log").open("ab") as log:
            subprocess.Popen(
                command,
                stdin=data,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=dict(os.environ, GDCP_EVAL_RUN_ID=spec["run_id"]),
            )
        return
    import sys

    result = run_node(json.load(sys.stdin))
    raise SystemExit(0 if result["state"] == "passed" else 1)


if __name__ == "__main__":
    main()
