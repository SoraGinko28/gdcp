#!/usr/bin/env python3
"""SharedFS cluster connection, preflight probe, and clean-root sync helper.

Implements the two-hop SharedFS connection workflow:
  1. Mac -> Entry Host (`root@entry-01.example.internal` or `entry-02.example.internal`) via Kerberos SSH
     (with optional ControlPath reuse, BatchMode=yes, bounded timeouts).
  2. Entry Host -> 8 VMs (`node-a-01..04`, `node-b-01..04`) via the
     existing host-to-VM SSH config (`/etc/ssh/cluster_ssh_config`).

Standing SharedFS guardrails enforced here:
  - Every remote command runs under `timeout`.
  - Never runs bare `df`/`du` on shared filesystem mounts.
  - Never overwrites existing runtime roots (`/root/gdcp-eval-<tag>` must be fresh).
  - Never installs packages or modifies existing node Python environments.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import inspect
import io
import json
import os
import re
import secrets
import shlex
import subprocess
import tarfile
from datetime import datetime, timezone  # noqa: UP017
from pathlib import Path
from typing import Any

if __package__:
    from .guards import assert_allowed_efs_path, run_with_timeout
else:
    from guards import assert_allowed_efs_path, run_with_timeout

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
DEFAULT_INVENTORY = HERE / "inventory_example_8node.json"
EXCLUDED_SYNC_PARTS = {
    ".git",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "runs",
    "bundles",
    "validation",
    "checkpoints",
    "log",
    ".DS_Store",
}


def load_inventory(path: str | Path | None = None) -> dict[str, Any]:
    inv_path = Path(path or DEFAULT_INVENTORY)
    data = json.loads(inv_path.read_text())
    nodes = data.get("nodes", [])
    if [n["id"] for n in nodes] != list(range(1, len(nodes) + 1)):
        raise ValueError(f"{inv_path}: node ids must be consecutive 1..N")
    if len({n["ssh_target"] for n in nodes}) != len(nodes):
        raise ValueError(f"{inv_path}: duplicate ssh_target")
    if len({n["address"] for n in nodes}) != len(nodes):
        raise ValueError(f"{inv_path}: duplicate private address")
    return data


def check_kerberos() -> dict[str, Any]:
    """Check whether a live Kerberos ticket exists on this Mac (`TZ=UTC klist`)."""
    env = dict(os.environ, TZ="UTC")
    proc = run_with_timeout(["klist"], 10, env=env, capture_output=True, text=True)
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def mac_ssh_command(
    entry_host: str,
    remote_cmd: str,
    *,
    user: str = "root",
    control_socket: Path | None = None,
    connect_timeout: int = 10,
) -> list[str]:
    """Build bounded Mac -> SharedFS entry-host SSH command."""
    cmd = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={connect_timeout}",
        "-o",
        "ConnectionAttempts=1",
        "-o",
        "GSSAPIAuthentication=yes",
        "-o",
        "GSSAPIDelegateCredentials=no",
    ]
    if control_socket is not None and control_socket.exists():
        cmd += ["-o", f"ControlPath={control_socket}"]
    else:
        cmd += ["-o", "ControlPath=none"]
    cmd += [f"{user}@{entry_host}", remote_cmd]
    return cmd


def host_to_vm_ssh_prefix(ssh_config: str, *, connect_timeout: int = 10) -> list[str]:
    """Build bounded Entry Host -> VM SSH prefix using host-to-VM keys."""
    return [
        "ssh",
        "-F",
        ssh_config,
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={connect_timeout}",
        "-o",
        "ForwardAgent=no",
        "-o",
        "GSSAPIAuthentication=no",
    ]


def _pack_source_bundle(repo_dir: Path) -> tuple[bytes, str]:
    """Pack the GDCP repository into an in-memory reproducible tar.gz bundle."""
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, filename="") as gz:
        with tarfile.open(fileobj=gz, mode="w|") as tar:
            root = repo_dir.resolve()
            if not root.is_dir():
                raise FileNotFoundError(f"Source directory not found: {root}")
            for path in sorted(root.rglob("*")):
                rel = path.relative_to(root)
                if any(part in EXCLUDED_SYNC_PARTS for part in rel.parts):
                    continue
                if not path.is_file() or path.is_symlink():
                    continue
                info = tarfile.TarInfo(name=f"gdcp/{rel.as_posix()}")
                data = path.read_bytes()
                info.size = len(data)
                info.mode = path.stat().st_mode & 0o777
                info.uid = info.gid = info.mtime = 0
                tar.addfile(info, io.BytesIO(data))
    blob = buf.getvalue()
    return blob, hashlib.sha256(blob).hexdigest()


def _probe_vm(mount, prefix, node_id, python):
    import os
    import socket
    from pathlib import Path

    entries = [line.split() for line in Path("/proc/mounts").read_text().splitlines()]
    fs_type = next((row[2] for row in entries if row[1] == mount), None)
    if fs_type is None:
        raise RuntimeError(f"{mount} is not a mount in /proc/mounts")
    probe_dir = assert_allowed_efs_path(Path(mount) / prefix / f"vm-{node_id}", mount)
    probe_dir.mkdir(parents=True)
    target = probe_dir / "payload"
    try:
        target = assert_allowed_efs_path(target, mount)
        payload = os.urandom(1 << 20)
        with target.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if target.read_bytes() != payload:
            raise RuntimeError("1 MiB probe read-back differs")
    finally:
        if target.exists():
            assert_allowed_efs_path(target, mount).unlink()
        assert_allowed_efs_path(probe_dir, mount).rmdir()
        try:
            assert_allowed_efs_path(probe_dir.parent, mount).rmdir()
        except OSError:
            # Other probes may be using the shared parent.
            pass
    command = (
        "import importlib.metadata as m,json;"
        "print(json.dumps({n:m.version(n) for n in ('torch','safetensors','numpy')}))"
    )
    versions = subprocess.run(
        ["timeout", "-k", "2", "8", python, "-c", command],
        capture_output=True,
        text=True,
        timeout=12,
        check=True,
    )
    available = None
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            available = int(line.split()[1])
            break
    pss = observed = 0
    for path in Path("/proc").glob("[0-9]*/smaps_rollup"):
        try:
            with path.open() as handle:
                for line in handle:
                    if line.startswith("Pss:"):
                        pss += int(line.split()[1])
                        observed += 1
                        break
        except OSError:
            continue
    return {
        "hostname": socket.gethostname(),
        "fs_type": fs_type,
        "mount": mount,
        "write_read_delete_bytes": len(payload),
        "mem_available_kib": available,
        "baseline_pss_kib": pss,
        "baseline_pss_processes": observed,
        "versions": json.loads(versions.stdout),
    }


def _probe_tcp(role, own_ip, peer_ip, port, token):
    import socket
    import time

    token = token.encode()
    if role == "listen":
        with socket.socket() as srv:
            srv.settimeout(12)
            srv.bind((own_ip, port))
            srv.listen(1)
            conn, addr = srv.accept()
            with conn:
                conn.settimeout(3)
                if addr[0] != peer_ip:
                    raise RuntimeError(f"TCP probe expected {peer_ip}, got {addr[0]}")
                conn.sendall(token)
        return
    deadline = time.monotonic() + 10
    while True:
        try:
            with socket.create_connection((peer_ip, port), 1, (own_ip, 0)) as conn:
                with conn.makefile("rb") as stream:
                    if stream.read(len(token)) != token:
                        raise RuntimeError("TCP probe token mismatch")
                return
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.2)


def _probe_entry(nodes, prefix, ssh, vm_source, tcp_source, token, ports):
    import concurrent.futures
    import json
    import shlex

    def run(node, command, seconds):
        remote = shlex.join(["timeout", "-k", "3", str(seconds), *command])
        return subprocess.run(
            ["timeout", "-k", "3", str(seconds + 3), *ssh, node["ssh_target"], remote],
            capture_output=True,
            text=True,
            timeout=seconds + 8,
        )

    def check(node):
        args = (node["mount"], prefix, node["id"], node["python"])
        command = vm_source + "\nprint(json.dumps(_probe_vm(*" + repr(args) + ")))"
        try:
            proc = run(node, ["python3", "-B", "-c", command], 20)
            detail = json.loads(proc.stdout) if proc.returncode == 0 else {}
            return {
                "id": node["id"],
                "rc": proc.returncode,
                "stderr": proc.stderr.strip()[-500:],
                **detail,
            }
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            return {"id": node["id"], "rc": 1, "stderr": str(exc)}

    left = next((node for node in nodes if node["address"] == "10.0.0.1"), None)
    right = next((node for node in nodes if node["address"] == "10.0.1.1"), None)

    def tcp(node, role, peer, port):
        args = (role, node["address"], peer["address"], port, token)
        try:
            out = run(
                node,
                [
                    "python3",
                    "-B",
                    "-c",
                    tcp_source + "\n_probe_tcp(*" + repr(args) + ")",
                ],
                18,
            )
            return {
                "node": node["address"],
                "peer": peer["address"],
                "role": role,
                "rc": out.returncode,
                "stderr": out.stderr.strip()[-500:],
            }
        except (OSError, subprocess.SubprocessError) as exc:
            return {
                "node": node["address"],
                "peer": peer["address"],
                "role": role,
                "rc": 1,
                "stderr": str(exc),
            }

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes) + 4) as pool:
        jobs = [pool.submit(check, node) for node in nodes]
        links = []
        if left and right:
            for first, second, port in (
                (left, right, ports[0]),
                (right, left, ports[1]),
            ):
                links.append(pool.submit(tcp, first, "listen", second, port))
                links.append(pool.submit(tcp, second, "connect", first, port))
        return {
            "nodes": [job.result() for job in jobs],
            "eth1": [link.result() for link in links],
        }


def probe_cluster(
    inv: dict[str, Any],
    *,
    entry_host: str | None = None,
    control_socket: Path | None = None,
    timeout: int = 45,
) -> dict[str, Any]:
    """Check authentication, VM connectivity, disk, network and offline dependencies."""
    krb = check_kerberos()
    host = entry_host or inv.get("default_entry_host")
    if not host:
        raise ValueError(
            "This inventory has no entry_host; probe direct SSH hosts instead"
        )
    result = {"kerberos": krb, "entry_host": host, "ok": False}
    if not krb["ok"]:
        return result
    token = secrets.token_hex(8)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")  # noqa: UP017
    prefix = f"gdcp-eval-probe-{stamp}-{token}"
    vm_source = (
        "import json, os, re, subprocess; from pathlib import Path\n"
        + inspect.getsource(assert_allowed_efs_path).replace("mount=EFS_MOUNT", "mount")
        + inspect.getsource(_probe_vm)
    )
    args = (
        inv["nodes"],
        prefix,
        host_to_vm_ssh_prefix(inv["ssh_config"], connect_timeout=5),
        vm_source,
        inspect.getsource(_probe_tcp),
        token,
        (32768 + secrets.randbelow(8000), 42000 + secrets.randbelow(8000)),
    )
    remote_py = (
        "import json, subprocess\n"
        + inspect.getsource(_probe_entry)
        + "\nprint(json.dumps(_probe_entry(*"
        + repr(args)
        + ")))"
    )
    cmd = mac_ssh_command(
        host,
        f"timeout -k 5 {timeout - 5} python3 -B -c {shlex.quote(remote_py)}",
        user=inv.get("entry_user", "root"),
        control_socket=control_socket,
    )
    proc = run_with_timeout(cmd, timeout, capture_output=True, text=True)
    result["ssh_returncode"] = proc.returncode
    if proc.returncode == 0:
        cluster = json.loads(proc.stdout)
        result["cluster"] = dict(entry_host=host, **cluster)
        result["ok"] = (
            len(cluster["nodes"]) == len(inv["nodes"])
            and all(n["rc"] == 0 for n in cluster["nodes"])
            and len(cluster["eth1"]) == 4
            and all(row["rc"] == 0 for row in cluster["eth1"])
        )
    else:
        result["stderr"] = proc.stderr.strip()
    return result


def _git_identity(path):
    def git(*args):
        return run_with_timeout(
            ["git", "-C", path, *args],
            15,
            check=True,
            capture_output=True,
            text=True,
            env=dict(os.environ, GIT_OPTIONAL_LOCKS="0"),
        ).stdout.strip()

    return {
        "sha": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
    }


def sync_to_fresh_root(
    inv: dict[str, Any],
    *,
    remote_root: str,
    repo_dir: Path = REPO_ROOT,
    entry_host: str | None = None,
    control_socket: Path | None = None,
    timeout: int = 300,
) -> dict[str, Any]:
    """Upload the GDCP repository once to the entry host and fan out to a fresh root on all nodes."""
    if not re.fullmatch(r"/root/gdcp-eval-[A-Za-z0-9._-]+", remote_root):
        raise ValueError(
            "remote_root must match /root/gdcp-eval-<tag> so existing runtime roots "
            "can never be touched"
        )
    host = entry_host or inv["default_entry_host"]
    repos = {"gdcp": _git_identity(repo_dir)}
    blob, digest = _pack_source_bundle(repo_dir)
    manifest = {
        "schema_version": 1,
        "repositories": repos,
        "bundle_sha256": digest,
        "created_at": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
    }
    ssh_cfg = inv["ssh_config"]
    nodes = inv["nodes"]
    unpack_py = f"""
import hashlib, io, json, sys, tarfile
from pathlib import Path, PurePosixPath
root = Path({remote_root!r})
assert not root.exists() and not root.is_symlink(), f'refusing existing root: {{root}}'
blob = sys.stdin.buffer.read()
assert hashlib.sha256(blob).hexdigest() == {digest!r}, 'sha256 mismatch'
root.mkdir(parents=True)
for sub in ('tmp', 'cache/gdtensor', 'runs'):
    (root / sub).mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(blob), mode='r:gz') as tar:
    for m in tar.getmembers():
        p = PurePosixPath(m.name)
        assert not p.is_absolute() and '..' not in p.parts and m.isfile()
        dst = root / m.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(tar.extractfile(m).read())
        dst.chmod(m.mode)
(root / 'MANIFEST.json').write_text(json.dumps({manifest!r}, indent=2) + "\\n")
print(json.dumps({{'root': str(root), 'sha256': {digest!r}}}))
"""
    host_py = f"""
import concurrent.futures, json, shlex, subprocess, sys
blob = sys.stdin.buffer.read()
unpack_py = {unpack_py!r}
ssh_cfg = {ssh_cfg!r}
nodes = {nodes!r}
local = subprocess.run(['timeout', '-k', '5', '60', 'python3', '-B', '-c', unpack_py],
                       input=blob, capture_output=True, timeout=70)
assert local.returncode == 0, local.stderr.decode()
def fan(n):
    cmd = [
        'timeout', '-k', '5', '120',
        'ssh', '-F', ssh_cfg, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
        '-o', 'ForwardAgent=no', '-o', 'GSSAPIAuthentication=no',
        n['ssh_target'], 'timeout -k 5 100 python3 -B -c ' + shlex.quote(unpack_py),
    ]
    q = subprocess.run(cmd, input=blob, capture_output=True, timeout=130)
    return {{'id': n['id'], 'ssh_target': n['ssh_target'], 'rc': q.returncode,
            'stderr': q.stderr.decode()[-400:]}}
with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes)) as pool:
    rows = list(pool.map(fan, nodes))
print(json.dumps({{'entry_host': {host!r}, 'root': {remote_root!r}, 'nodes': rows,
                   'manifest': {manifest!r}}}))
assert all(r['rc'] == 0 for r in rows), 'partial sync failure'
"""
    cmd = mac_ssh_command(
        host,
        f"timeout -k 10 {timeout - 10} python3 -B -c {shlex.quote(host_py)}",
        user=inv.get("entry_user", "root"),
        control_socket=control_socket,
    )
    proc = run_with_timeout(cmd, timeout, input=blob, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"sync failed (rc={proc.returncode}): {proc.stderr.decode()[-1500:]}"
        )
    return json.loads(proc.stdout.decode())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    p_krb = sub.add_parser("klist", help="Check local Kerberos ticket expiry (UTC)")
    p_krb.set_defaults(action="klist")

    p_probe = sub.add_parser(
        "probe", help="Check entry host + all VMs connectivity & mount"
    )
    p_probe.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    p_probe.add_argument("--entry-host", type=str, default=None)
    p_probe.add_argument("--control-socket", type=Path, default=None)

    p_sync = sub.add_parser(
        "sync", help="Sync repository to a fresh /root/gdcp-eval-* root"
    )
    p_sync.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    p_sync.add_argument("--remote-root", type=str, required=True)
    p_sync.add_argument("--entry-host", type=str, default=None)
    p_sync.add_argument("--repo-dir", type=Path, default=REPO_ROOT)
    p_sync.add_argument("--control-socket", type=Path, default=None)

    p_inv = sub.add_parser("show", help="Print cluster inventory summary")
    p_inv.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)

    args = parser.parse_args(argv)
    if args.action == "klist":
        print(json.dumps(check_kerberos(), indent=2))
        return
    inv = load_inventory(args.inventory)
    if args.action == "show":
        print(json.dumps(inv, indent=2))
        return
    if args.action == "probe":
        res = probe_cluster(
            inv, entry_host=args.entry_host, control_socket=args.control_socket
        )
        print(json.dumps(res, indent=2))
        if not res["ok"]:
            raise SystemExit(1)
        return
    if args.action == "sync":
        res = sync_to_fresh_root(
            inv,
            remote_root=args.remote_root,
            repo_dir=args.repo_dir,
            entry_host=args.entry_host,
            control_socket=args.control_socket,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
