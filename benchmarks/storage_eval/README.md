# GDCP Meta-Device Storage Evaluation Suite

Train-free, zero-weight-download checkpoint I/O benchmark and correctness suite for `gdcp` / `gdtensor`. Models are constructed on PyTorch's `meta` device (no model weight allocation or `transformers` dependency required for built-in dense Llama/Qwen2 and Kimi-K2 MoE presets), while `MetaAccessor` generates deterministic incompressible PRNG payloads on the fly and exercises identical file I/O patterns (`safetensors`, `dcp`, `hf`) against any local or shared filesystem.

## Layout

- `run_eval.py` / `suite.py`: Suite planner, disk/memory admission estimator, local runner, and offline step emitter (`steps.jsonl`).
- `run.py` / `backend.py`: Distributed meta-device runner (`spawn` or `torchrun` `env://`) across 1D FSDP, 2D HSDP, 2D DP×TP, 3D HSDP+TP, and per-parameter placement policies.
- `models.py` / `model_builder.py` / `kimi_k2.py` / `configs/`: 13 offline model configs (`tiny`..`110b` dense + `kimi-k2-tiny`..`kimi-k2` 61L MoE) and 6 declarative suites (`01_L0_smoke.json`..`05_reshard.json`, `example_custom_suite.json`).
- `accessor.py` / `patterns.py` / `meta_io.py`: Bounded-memory PRNG/position generator and byte-level verifier (`--sink check` / `--sink ring`).
- `profile.py` / `stages.py` / `cache_control.py` / `reporting.py`: Exclusive wall-time stage attribution, Linux page-cache eviction & `fincore` residency evidence, and `results.json` / `results.csv` / `report.md` aggregation.
- `storage_hooks.py`: Pluggable `StorageMetricsHook` interface for filesystem/server-side telemetry.
- `cluster/`: Stdlib-only multi-node SSH controller, node agent (PSS/MemAvailable/heartbeat/orphan guards), transport sync/probe, and sanitized 4-node/8-node inventory templates.
- `launchers/`: Ready-to-adapt single-node, `torchrun`, multi-VM SSH, Slurm, and Kubernetes `PyTorchJob` templates.
- `docs/`: Detailed design notes ([DESIGN.md](docs/DESIGN.md)) and operator guide ([GUIDE.md](docs/GUIDE.md)).

## Quick Start

```bash
# List built-in offline models and suites
python -m benchmarks.storage_eval.run_eval --list-models
python -m benchmarks.storage_eval.run_eval --list-suites

# Dry-run capacity & admission preflight (no I/O)
python -m benchmarks.storage_eval.run_eval \
  --suite model-scale --ranks 64 \
  --checkpoint-root /mnt/shared-fs/gdcp-eval \
  --output runs/plan --plan-only

# Fast local smoke (all 3 formats + dense/MoE + reshard + byte verification)
python -m benchmarks.storage_eval.run_eval \
  --suite smoke --verify \
  --checkpoint-root /tmp/gdcp-smoke-ckpt \
  --output runs/smoke
```

## Running Tests

```bash
# Pure stdlib controller & guard tests (no torch required)
pytest benchmarks/storage_eval/tests/test_cluster_controller.py

# Full storage evaluation suite tests (requires torch)
pytest benchmarks/storage_eval/tests
```
