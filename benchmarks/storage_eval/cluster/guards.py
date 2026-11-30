"""Path, subprocess and Linux process guards for SharedFS orchestration."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

EFS_MOUNT = "/mnt/shared-fs"
GIB = 1 << 30


def assert_allowed_efs_path(path, mount=EFS_MOUNT):
    """Return a checked path inside a gdcp-eval run, rejecting symlink traversal."""
    raw = os.fspath(path)
    mount = Path(mount)
    candidate = Path(raw)
    if ".." in raw.split("/") or not re.fullmatch(
        rf"{re.escape(str(mount))}/gdcp-eval-[A-Za-z0-9._-]+(/.*)?", raw
    ):
        raise ValueError(f"Unsafe EFS path: {raw}")
    try:
        parts = candidate.relative_to(mount).parts
    except ValueError as exc:
        raise ValueError(f"EFS path outside mount {mount}: {raw}") from exc
    if not parts or not re.fullmatch(r"gdcp-eval-[A-Za-z0-9._-]+", parts[0]):
        raise ValueError(f"EFS path outside a GDCP evaluation run: {raw}")
    for entry in (candidate, *candidate.parents):
        if entry.is_symlink():
            raise ValueError(f"Symlink in EFS path: {entry}")
    return candidate


def timeout_command(command, seconds, kill=10, *, foreground=False):
    if seconds <= 0 or kill <= 0:
        raise ValueError("Timeout and kill grace must be positive")
    flag = ["--foreground"] if foreground else []
    return ["timeout", *flag, "-k", str(kill), str(seconds), *map(str, command)]


def run_with_timeout(command, seconds, *, kill=10, **kwargs):
    """Use GNU timeout when available and retain a local subprocess deadline."""
    timeout_bin = shutil.which("timeout") or shutil.which("gtimeout")
    if timeout_bin:
        args = timeout_command(command, seconds, kill)
        args[0] = timeout_bin
        return subprocess.run(args, timeout=seconds + kill + 2, **kwargs)
    return subprocess.run(command, timeout=seconds, **kwargs)


def _kib_value(path, key):
    try:
        with path.open() as handle:
            for line in handle:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) * 1024
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        pass
    return None


def _processes(proc):
    for entry in Path(proc).iterdir() if Path(proc).is_dir() else ():
        if entry.name.isdecimal():
            yield entry


def group_processes(group, proc="/proc"):
    """Return live group members, including children whose parent already exited."""
    processes = []
    for entry in _processes(proc):
        try:
            stat = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            if stat[0] != "Z" and int(stat[2]) == group:
                processes.append(int(entry.name))
        except (OSError, IndexError, ValueError):
            continue
    return sorted(processes)


def read_process_group_pss(group, proc="/proc"):
    pids = group_processes(group, proc)
    values = [_kib_value(Path(proc) / str(pid) / "smaps_rollup", "Pss") for pid in pids]
    observed = [value for value in values if value is not None]
    return (sum(observed) if observed else None), pids


def read_mem_available(proc="/proc"):
    return _kib_value(Path(proc) / "meminfo", "MemAvailable")


def find_orphans(run_id, proc="/proc"):
    if not re.fullmatch(r"[A-Za-z0-9._-]+", run_id):
        raise ValueError("Invalid run ID")
    item = f"GDCP_EVAL_RUN_ID={run_id}".encode()
    pids = []
    for entry in _processes(proc):
        try:
            if item in (entry / "environ").read_bytes().split(b"\0"):
                pids.append(int(entry.name))
        except OSError:
            continue
    return sorted(pids)


def atomic_json(path, data):
    path = Path(path)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def clock_anchor():
    return {"realtime_ns": time.time_ns(), "perf_counter_ns": time.perf_counter_ns()}
