# Multi-Node SSH Cluster Orchestrator

Stdlib-only control plane for running multi-node GDCP storage evaluations over SSH without requiring PyTorch on the entry/controller host.

## Components

- `controller.py`: Reads compiled `steps.jsonl`, allocates rendezvous ports, dispatches per-node specs over multiplexed SSH, validates rank-0 reports, enforces bounded cleanup, and supports `stop` / `--resume`.
- `node_agent.py`: Runs on each worker node, isolates `TMPDIR`/`GDTENSOR_CACHE_DIR`/logs on local disk, monitors process-group PSS, `MemAvailable`, and heartbeats, and tears down cleanly on guard breach or `ABORT`.
- `guards.py`: Strict checkpoint path allowlist (prevents traversal, symlink escapes, and deleting unrelated directories) plus `/proc` PSS and orphan-process inspection.
- `transport.py`: `probe` (connectivity, mount verification, bidirectional data-network TCP check, 1 MiB write/read/delete probe, memory baseline, Python env versions) and `sync` (clean repo bundle upload with `MANIFEST.json`).
- `inventory_example_4node.json` / `inventory_example_8node.json`: Sanitized example cluster inventories. Copy and edit hostnames, private IPs, mount path, interface name, and Python path for your cluster.

## Workflow

1. Copy one of the `inventory_example_*.json` files and fill in your cluster's SSH targets, private IPs, mount point, and venv path.
2. Emit steps offline from a machine with PyTorch:
   ```bash
   python -m benchmarks.storage_eval.run_eval \
     --suite-file benchmarks/storage_eval/configs/suites/01_L0_smoke.json \
     --inventory /path/to/my_inventory.json \
     --run-id smoke-01 --efs-budget-gib 1 --stage-profile \
     --emit-steps runs/smoke-01/steps.jsonl
   ```
3. Probe nodes and sync the repository from your workstation or entry host:
   ```bash
   python3 -m benchmarks.storage_eval.cluster.transport probe --inventory /path/to/my_inventory.json
   python3 -m benchmarks.storage_eval.cluster.transport sync \
     --inventory /path/to/my_inventory.json \
     --repo-dir . --remote-root /root/gdcp-eval-smoke-01
   ```
4. Execute on the entry host:
   ```bash
   python3 -m benchmarks.storage_eval.cluster.controller run \
     --inventory /path/to/my_inventory.json \
     --steps steps.jsonl
   ```
