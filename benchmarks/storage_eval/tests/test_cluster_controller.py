"""Local and mock-SSH coverage for the stdlib-only SharedFS controller."""

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path
from threading import Thread

import pytest

from benchmarks.storage_eval.cluster import node_agent
from benchmarks.storage_eval.cluster.controller import (
    SSH,
    Controller,
    select_nodes,
    step_hash,
)
from benchmarks.storage_eval.cluster.guards import (
    GIB,
    assert_allowed_efs_path,
    find_orphans,
    read_process_group_pss,
)
from benchmarks.storage_eval.storage_hooks import (
    NoOpStorageHook,
    StorageHookContext,
    StorageMetricsHook,
    safe_hook_call,
)


def test_efs_allowlist_rejects_traversal_siblings_and_symlink(tmp_path):
    mount = tmp_path / "efs"
    run = mount / "gdcp-eval-owned"
    run.mkdir(parents=True)
    assert assert_allowed_efs_path(run / "case", mount) == run / "case"
    link = run / "link"
    link.symlink_to(tmp_path)
    for path in (
        mount,
        mount / "checkpoints",
        mount / "other-project-owned",
        link / "case",
        run / ".." / "checkpoints",
        tmp_path / "efs-other" / "gdcp-eval-owned",
        Path("relative"),
    ):
        with pytest.raises(ValueError):
            assert_allowed_efs_path(path, mount)


def test_proc_guards_parse_pss_and_exact_run_id(tmp_path):
    child = tmp_path / "123"
    child.mkdir()
    (child / "stat").write_text("123 (a process) S 1 77 77")
    (child / "smaps_rollup").write_text("Pss: 512 kB\n")
    (child / "environ").write_bytes(b"OTHER=hi\0GDCP_EVAL_RUN_ID=owned\0")
    assert read_process_group_pss(77, tmp_path) == (512 << 10, [123])
    assert find_orphans("owned", tmp_path) == [123]
    assert find_orphans("own", tmp_path) == []


class _AsyncSampler(StorageMetricsHook):
    name = "async-test"

    async def start_sampler(self, context):
        self.task = asyncio.create_task(asyncio.sleep(60))
        return {"status": "ok"}

    async def stop_sampler(self, context):
        task = self.task
        assert task.get_loop() is asyncio.get_running_loop()
        task.cancel()
        return {"status": "ok", "metrics": {"stopped": True}}


def _node_spec(tmp_path, source):
    return {
        "node_dir": str(tmp_path / "node"),
        "output": str(tmp_path / "node" / "output"),
        "run_id": "test-agent",
        "checkpoint": str(tmp_path / "checkpoint"),
        "command": [sys.executable, "-c", source],
        "timeout": 5,
        "sample_interval": 0.02,
        "termination_grace": 0.1,
    }


def test_node_local_lifecycle_and_async_sampler(tmp_path, monkeypatch):
    monkeypatch.setattr(node_agent, "read_mem_available", lambda: 13 * GIB)
    spec = _node_spec(tmp_path, "import os;print(os.environ['GDCP_EVAL_RUN_ID'])")
    spec["storage_hook"] = f"{__name__}:_AsyncSampler"
    result = node_agent.run_node(spec)
    directory = Path(spec["node_dir"])
    assert result["state"] == "passed" and result["returncode"] == 0
    assert result["mem_avail_min_gib"] == 13
    assert result["storage"]["stop_sampler"]["metrics"] == {"stopped": True}
    assert "test-agent" in (directory / "ranks.log").read_text()
    assert json.loads((directory / "node-status.json").read_text()) == result


@pytest.mark.parametrize("breach", ["PSS", "ABORT", "heartbeat stall"])
def test_node_terminates_on_guard_breach(tmp_path, monkeypatch, breach):
    source = "import time;time.sleep(60)"
    spec = _node_spec(tmp_path, source)
    abort = None
    if breach == "PSS":
        monkeypatch.setattr(
            node_agent, "read_process_group_pss", lambda pid: (101 * GIB, [pid])
        )
    if breach == "ABORT":

        def stop():
            path = Path(spec["node_dir"]) / "node-status.json"
            while not path.exists():
                time.sleep(0.01)
            (path.parent / "ABORT").touch()

        abort = Thread(target=stop, daemon=True)
        abort.start()
    if breach == "heartbeat stall":
        spec.update(workload_heartbeat=str(tmp_path / "never"), heartbeat_timeout=0.05)
    monkeypatch.setattr(node_agent, "read_mem_available", lambda: 13 * GIB)
    result = node_agent.run_node(spec)
    if abort:
        abort.join(timeout=1)
    assert result["breach"] == breach
    assert result["state"] == ("aborted" if breach == "ABORT" else "failed")
    assert result["returncode"] != 0 and result["procs"] == []


def _inventory(tmp_path):
    return {
        "mount": str(tmp_path / "efs"),
        "ssh_config": "/config",
        "guards": {"max_vm_pss_gib": 100},
        "nodes": [
            {
                "id": i,
                "ssh_target": f"test-{i}",
                "address": f"10.0.0.{i}",
                "local_ranks": 2,
                "interface": "eth1",
                "python": "/vm/python",
            }
            for i in (1, 2)
        ],
    }


def _step(inventory, name="main", *, keep=False, phases=("save", "load")):
    path = f"{inventory['mount']}/gdcp-eval-owned/case-one"
    value = {
        "schema_version": 1,
        "run_id": "owned",
        "case_id": "case-one",
        "name": name,
        "checkpoint": path,
        "remote_root": "/root/gdcp-eval-test",
        "ranks": 2,
        "node_ids": [1, 2],
        "phases": list(phases),
        "repeats": 1,
        "timeout": 20,
        "framework": "fsdp2",
        "format": "dcp",
        "model": "tiny",
        "state": "model",
        "topology": {"layout": "fsdp"},
        "keep": keep,
        "python_args": [
            "-m",
            "benchmarks.storage_eval.run",
            "--checkpoint-root",
            path,
            "--keep",
        ],
    }
    return dict(value, step_hash=step_hash(value))


class _MockSSH:
    def __init__(self, step, mode):
        self.step, self.mode = step, mode
        self.aborted = []
        self.deleted = []
        self.started = []
        self.ports = 29000

    def port(self, _):
        self.ports += 1
        return self.ports

    def check_fresh_checkpoint(self, node, step, mount):
        if self.mode == "existing":
            raise FileExistsError("Existing checkpoint path")

    def launch(self, node, spec):
        self.started.append(node["id"])

    def abort(self, node, directory):
        self.aborted.append(node["id"])

    def orphans(self, node, run_id, *, reap=False):
        assert run_id == "owned"
        return []

    def read_json(self, node, path, *, missing_ok=False):
        if path.endswith("node-status.json"):
            failed = self.mode == "node" and node["id"] == 1
            return dict(
                state="failed" if failed else "passed",
                breach="PSS" if failed else None,
                heartbeat_at=time.time(),
                returncode=1 if failed else 0,
                procs=[],
            )
        if self.mode == "missing":
            raise FileNotFoundError("report.json")
        if self.mode == "invalid":
            return {}
        name = Path(path).parts[-4]
        return {
            "run_id": "owned",
            "bytes": 32,
            "framework": "fsdp2",
            "files": {"x": 32},
            "arguments": {"case_id": "case-one", "step_name": name},
            "cluster": {"world_size": 2},
            "phases": {
                phase: {
                    "seconds": 1,
                    "moved_bytes": 32,
                    "window": {"start_ns": 1, "end_ns": 2},
                }
                for phase in self.step["phases"]
            },
        }

    def delete(self, node, step, mount, seconds):
        assert_allowed_efs_path(step["checkpoint"], mount)
        self.deleted.append((node["id"], seconds, step["name"]))
        return 0.125


def test_controller_dry_run_uses_no_transport(tmp_path):
    inv = _inventory(tmp_path)
    step = _step(inv)
    out = tmp_path / "dry"
    status = Controller([step], inv, out, transport=object()).run(dry_run=True)
    assert status["state"] == "dry-run"
    assert status["planned"][0]["step_hash"] == step["step_hash"]
    assert json.loads((out / "status.json").read_text()) == status
    with pytest.raises(ValueError, match="equal ranks"):
        select_nodes(inv, 3)


@pytest.mark.parametrize("mode", ["ok", "node", "missing", "invalid"])
def test_controller_status_failure_and_timed_cleanup(tmp_path, mode):
    inv = _inventory(tmp_path)
    step = _step(inv)
    transport = _MockSSH(step, mode)
    out = tmp_path / "run"
    status = Controller([step], inv, out, transport=transport, interval=0.01).run()
    assert status["state"] == ("passed" if mode == "ok" else "failed")
    assert json.loads((out / "status.json").read_text()) == status
    assert transport.deleted == [(1, 120, "main")]
    events = [
        json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()
    ]
    assert (
        next(e for e in events if e["event"] == "checkpoint-deleted")["delete_seconds"]
        == 0.125
    )
    if mode != "ok":
        assert sorted(transport.aborted) == [1, 2]
        assert status["last_error"]
    else:
        report = json.loads((out / "reports/case-one/main.json").read_text())
        assert report["delete_seconds"] == 0.125
        resumed = Controller([step], inv, out, transport=object()).run(resume=True)
        assert resumed["progress"]["completed"] == 1


def test_ssh_cleanup_is_bounded_and_validated(tmp_path, monkeypatch):
    inventory = _inventory(tmp_path)
    calls = []

    def run(argv, seconds, **kwargs):
        calls.append((argv, seconds))
        return subprocess.CompletedProcess(argv, 0, '{"delete_seconds": 0.5}', "")

    monkeypatch.setattr(
        "benchmarks.storage_eval.cluster.controller.run_with_timeout", run
    )
    remote = SSH(inventory, "/root/gdcp-eval-test", tmp_path / "ssh")
    assert (
        remote.delete(inventory["nodes"][0], _step(inventory), inventory["mount"], 20)
        == 0.5
    )
    argv, seconds = calls[0]
    assert "-F" in argv and "ControlMaster=auto" in argv
    assert argv[-1].startswith("timeout -k 10 ")
    assert "--seconds 20" in argv[-1] and seconds > 20


def test_storage_hook_v2_envelope_isolation_and_merge(tmp_path):
    ctx = StorageHookContext(
        "r", tmp_path, tmp_path, role="node", window={"start_ns": 1}
    )
    hook = NoOpStorageHook()

    def fails(context):
        raise RuntimeError("node hook exploded")

    wrapped = safe_hook_call(fails, ctx)
    assert wrapped["status"] == "error" and wrapped["schema_version"] == 1
    assert wrapped["window"] == ctx.window and wrapped["scope"] == "node"
    merged = safe_hook_call(StorageMetricsHook().merge, [hook.preflight(ctx), wrapped])
    assert safe_hook_call(hook.merge, [wrapped])["status"] == "todo"
    assert merged["status"] == "error" and len(merged["metrics"]["nodes"]) == 2
