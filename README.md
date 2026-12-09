# GDCP — Grouped Distributed Checkpointing

GDCP saves and restores distributed training checkpoints for PyTorch FSDP2 and Megatron-Core. To resume on a different number of ranks or a different supported parallel layout, construct the target model and optimizer on the new topology and call `load`. GDCP maps saved tensor ranges to the shards each rank now owns.

## Installation

The `v0.2.0` release requires Python 3.10+. For checkpointing, install PyTorch 2.5+ for your platform, then install the release. The distribution is named `gdtensor` and includes the `gdcp` import package.

```sh
pip install "gdtensor @ git+https://github.com/SoraGinko28/gdcp.git@v0.2.0"
```

For HDFS, use `gdtensor[hdfs]` in the same command with Python 3.11+. For checkpoint benchmarks, IOBench's GDCP extra installs the pinned runtime. [IOBench](https://github.com/SoraGinko28/IOBench)

```sh
pip install "asb-ckpt[gdcp] @ git+https://github.com/SoraGinko28/IOBench.git"
asb-ckpt bench --engine gdcp --target-root ./checkpoints --output-dir ./results
```

## Quickstart

In an FSDP2 training job, call `save` on every rank in the checkpoint group. Here, `model` is already wrapped with `fully_shard` and `optimizer` is its AdamW optimizer. Use a checkpoint directory visible to all participating ranks.

```python
from gdcp import FSDP2Checkpointer

state = {"model": model, "optimizer": optimizer, "extra_state": {"step": 100}}
FSDP2Checkpointer.save("checkpoints/run", state, global_steps=100)
```

On restart, initialize the process group and build the target model and optimizer first. Loading the run directory selects the highest completed `global_step_N`. Pass `"checkpoints/run/global_step_100"` to select that step explicitly.

```python
from gdcp import FSDP2Checkpointer

state = {"model": model, "optimizer": optimizer, "extra_state": {}}
FSDP2Checkpointer.load("checkpoints/run", state)
step = state["extra_state"]["step"]
```

Load restores the model and optimizer in place. Tensor state can be resharded. Pickled `extra_state` follows the checkpoint-group rank, with saved rank zero supplying the value for new ranks beyond the saved world size. Load pickled state only from trusted checkpoints.

## Frameworks and formats

- **FSDP2** — `FSDP2Checkpointer` handles DTensor placements for 1D FSDP, 2D HSDP or DP × TP, and 3D HSDP + TP, including supported strided shards. It saves flat PyTorch optimizer state, including AdamW moments and explicit master-weight fields. Pass `process_group=` on save and load to use a subgroup.
- **Megatron-Core** — `MegatronCheckpointer` uses the same save/load pattern with one model or a sequence of local virtual-pipeline chunks. The adapter targets Megatron-Core 0.20.1 and supports tensor, pipeline, data, context and expert parallelism, including expert tensor and expert data parallelism. Supported Megatron optimizer wrappers include `DistributedOptimizer`, `Float16OptimizerWithFloat16Params`, `FP32Optimizer` and compatible `ChainedOptimizer` configurations for Adam state. The guide details supported model layers, optimizer modes and layout changes. [GDCP guide](docs/GDCP.md)

Choose the on-disk layout with `checkpoint_format` on save. Load detects the format.

| Value | Checkpoint layout and use |
| --- | --- |
| `safetensors` (default) | Sharded safetensors for model and optimizer components, with GDCP metadata for training resume. |
| `dcp` | PyTorch Distributed Checkpoint files. GDCP writes native DCP component directories. FSDP2 can also restore compatible native PyTorch DCP checkpoints by explicit path. |
| `hf` | Hugging Face sharded safetensors layout with a `model.safetensors.index.json` weight map and sidecars for GDCP training state. Megatron tensors retain their Megatron names and layout, so loading them in Transformers requires weight conversion. |

For a weights-only FSDP2 export or import, use `gdcp.save_hf` or `gdcp.load_hf`. An FP32 export can use the optimizer's `master_param` values when supplied.

## Repository and runtime

`main` contains the development tree, tests, specifications and formal proofs. The [fsdp2-perf branch](https://github.com/SoraGinko28/gdcp/tree/fsdp2-perf) carries the slim, sanitized runtime distribution. The [v0.2.0 tag](https://github.com/SoraGinko28/gdcp/tree/v0.2.0) pins all three runtime packages, including the Megatron adapter. The tensor core and connectors incorporate upstream changes through [cklxx/gdtensor PR #19](https://github.com/cklxx/gdtensor/pull/19).

| Package or namespace | Responsibility |
| --- | --- |
| [gdcp/](gdcp/) | Public checkpointers, framework adapters, checkpoint formats, state validation and checkpoint publication. |
| [gdtensor/](gdtensor/) | Compute and storage views, tensor layouts, copy planning and validation. |
| `gdtensor.io` | `rank_save`, `validate_single_writer_save`, `prepare_rank_load`, `PreparedRankLoad`, `rank_load_files`, `rank_load`, `chain_load`, `chain_save`, `chain_stat_mem_overhead`, `chain_stat_outbound_traffic`, `chain_stat_inbound_traffic` |
| [gdtensor_conn/](gdtensor_conn/) | POSIX and SDK-backed file I/O, safetensors and DCP storage sessions, and Gloo coordination. |

### Planning and streaming I/O

- During setup, the planner indexes layout metadata (phase 1) and represents shard intersections as compact strided tiles (phase 2). It can validate and copy repeated ranges without building a separate plan entry for each tensor element.
- FSDP2 optimizer restore indexes parameter meshes by root identity and layout signature. Matching a known signature takes an average O(1) dictionary lookup.
- `prepare_rank_load` returns the required files and, when the metadata supports reuse, a `PreparedRankLoad` handle. Preflight and execution can reuse that validated plan for the same rank and views within a load transaction.
- The DCP connector's zero-copy reader streams eligible contiguous, uncompressed records directly into buffers and falls back to PyTorch DCP for other layouts. Its parallel writer streams each rank's owned bytes into checkpoint shards without assembling a full tensor on rank zero.
- Supply a `data_accessor` factory returning a `DTensorDataAccessor` to provide or consume tensor byte ranges independently of model storage. This enables meta-device models and streaming evaluation with a bounded working set. At the filesystem layer, `SdkFileIO` accepts a synchronous, versioned range-I/O client implementing the `FileSystemClient` protocol.

## Development and verification

From a checkout of `main`, install the locked development dependencies and run the API conformance, formatting and lint checks.

```sh
uv sync --locked
uv run --locked pytest -q tests/core/test_api_conformance.py
uv run --locked ruff format --check gdtensor gdtensor_conn gdcp tests
uv run --locked ruff check gdtensor gdtensor_conn gdcp tests
```

For CPU integration tests and type checks, use the development tree's Torch extra (PyTorch 2.12+) and model-test dependencies. Run the following from the repository root.

```sh
uv sync --locked --extra torch-cpu --group model-tests
GDTENSOR_TORCH_TESTS=1 uv run --no-sync pytest -m 'not cuda and not large_scratch'
uv run --no-sync ty check --error-on-warning
uv run --no-sync pyrefly check --min-severity=warn
```

With elan and Java installed, run `bash scripts/formal_gate.sh` to verify the runtime source pins, compile the pinned Lean proofs and run the TLC model checks. The [CI workflow](.github/workflows/ci.yml) lists the test suites, mutation checks and tool invocations.

[GDCP API and format guide](docs/GDCP.md) · [DTensorsView design](docs/DTensorsView-design.md) · [Specification traceability](SPEC_TRACEABILITY.md) · [Upstream gdtensor](https://github.com/cklxx/gdtensor)
