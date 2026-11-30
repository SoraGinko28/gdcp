# GDCP Meta-Device 存储评估集使用手册

面向存储团队的 **Train-Free FSDP2 GDCP Checkpoint I/O 评估集**。所有模型均在 PyTorch `meta` device 上构建，不下载权重、不占用真实模型参数显存/内存，但通过 `GDCP + GDTensor + MetaAccessor` 对待测文件系统发出与真实训练完全一致的文件读写 I/O（支持 `safetensors`、`dcp`、`hf` 三种格式）。

> **存储侧观测指标（TODO）**：文件系统 / 服务端侧的细粒度观测指标（如 NFS/EFS `mountstats`、GPFS/Lustre/VepFS 计数器、块设备/服务端带宽与 RPC 延迟等）已预留标准化插件接口 [storage_hooks.py](../storage_hooks.py)，默认输出 `status: "todo"`，供负责存储观测的同事后续无缝接入。

---

## 一、三维度可扩展能力总览

| 维度 | 支持能力 | 核心入口 / 参数 |
|---|---|---|
| **1. 模型层面** | 稠密全档位离线配置：`tiny` / `1b` / `3b` / `7b` / `8b` / `14b` / `32b` / `70b` / `110b`（覆盖 Llama / Qwen2 GQA、tied / untied）；MoE 全档位：`kimi-k2-tiny` / `kimi-k2-2l` / `kimi-k2-4l` / `kimi-k2`（61L, 384 experts, 69,975 tensors）<br>支持参数化动态缩放（免改配置文件）：`--num-layers`、`--hidden-size`、`--intermediate-size`、`--num-experts`、`--tied` / `--untied` | [models.py](../models.py)<br>`configs/*` |
| **2. 集群层面** | 单机多 rank 模拟（`--launcher spawn`，适合单机大内存节点跑 1–64 ranks）<br>多机原生编排：`--launcher env`（兼容 `torchrun` / Slurm / K8s PyTorchJob）及多机 `--launcher spawn --nnodes N --node-rank i --master-addr IP`（兼容 SharedFS SSH VM 集群）<br>本地日志/缓存目录与共享待测文件系统严格分离，通过 Gloo `gather_object` 在 rank 0 汇总报告，不污染待测文件系统 | [backend.py](../backend.py)<br>[launchers/](../launchers/) |
| **3. 并行与 Reshard 层面** | 全参数化 1D/2D/3D Mesh（`--mesh RxDxT` 或 `--dp-replicate/--dp-shard/--tp`）：1D FSDP、2D HSDP、2D DP×TP（同维 `dp-tp-same` / 异维 `dp-tp-different` / 真实混合 `dp-tp-mixed`）、3D HSDP+TP（`hsdp-tp` / `hsdp-tp-mixed`）、per-parameter `placement`（`shard1` / `mixed-o-proj`）<br>全训练状态：`model`、`sgd`、`adamw`、`adamw-master`（14 B/param 混合精度全量状态）、`flat`（`_StridedShard`）及可选 `--extra-state-bytes`<br>**核心 Reshard 评测**：支持跨 world size（含非整除如 `4->3` / `8->6` / `64->48`）与跨并行拓扑（1D FSDP → 2D HSDP / 2D DP×TP / 3D HSDP+TP、TP=2 → TP=4）加载 | [suite.py](../suite.py)<br>[run_eval.py](../run_eval.py) |

---

## 二、环境准备

每个节点准备相同的本地路径（**切勿把代码、venv、日志或 `TMPDIR` 放在待测共享文件系统上**）：

```bash
export PYTHONPATH=/path/to/gdcp
export OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

# 查看内置模型档位与套件
python -m benchmarks.storage_eval.run_eval --list-models
python -m benchmarks.storage_eval.run_eval --list-suites
```

---

## 三、快速上手

### 1. 先做 Dry-Run 计划与空间/风险预检（不写任何数据）

```bash
python benchmarks/storage_eval/run_eval.py \
  --suite model-scale --ranks 64 \
  --checkpoint-root /mnt/nas/gdcp-eval \
  --output runs/plan-model-scale \
  --plan-only
```

该命令会在 `meta` device 上精确计算每个用例的参数量、tensor 总数、逻辑字节数与磁盘 1.5× 空间裕量，输出 `plan.json` 并在终端打印矩阵表（同时提示已知边界，如 Kimi-K2 61L 高 tensor 数带来的 coordinator RSS 风险）。

### 2. 单机快速冒烟（全三格式 + 稠密/MoE + Reshard + 逐字节校验）

```bash
python benchmarks/storage_eval/run_eval.py \
  --suite smoke --verify \
  --checkpoint-root /mnt/test-fs/gdcp-smoke \
  --output runs/smoke
```

### 3. 运行核心三维评估套件

| 套件名 | 覆盖内容 | 典型用法 |
|---|---|---|
| `smoke` | 快速端到端验证（`tiny` + `kimi-k2-tiny`，三格式，3D HSDP+TP，非整除 & 跨拓扑 reshard） | `--suite smoke --verify` |
| `model-scale` | 全模型档位 `1b → 3b → 7b → 8b → 14b → 32b → 70b → 110b` + `kimi-k2-tiny/2l/4l/61l` × 三格式 | `--suite model-scale --ranks 8` |
| `parallel-scale` | 1D/2D/3D 全并行拓扑 + per-param placement + 全 5 种 optimizer 状态 × 三格式 | `--suite parallel-scale --models 8b --ranks 8` |
| `reshard` | 核心跨 world size（缩容、非整除）与跨布局（FSDP ↔ HSDP ↔ DP×TP ↔ HSDP+TP，TP 2→4）× 稠密/MoE × 三格式 | `--suite reshard --models 7b kimi-k2-2l --ranks 8` |
| `cluster-scale` | World size 梯度（默认 `1,2,4,8,16,32,64`，可通过 `--rank-ladder` / `--max-ranks` 定制）× 三格式 | `--suite cluster-scale --rank-ladder 2,4,8,16` |
| `efs-4vm` | 适配 SharedFS 4-VM 功能集群（4 × 7.5 GiB RAM，W=4，`1b/3b/7b/kimi-k2-tiny` + reshard） | 见下方 SharedFS 章节 |
| `efs-8vm` | 适配 SharedFS 8-VM 规模集群（8 × 125 GiB RAM，W=64，`8b/32b/70b/110b/kimi-k2-4l/61l` + 3D + reshard） | 见下方 SharedFS 章节 |
| `full` | 合并正交矩阵、文件布局扫描和空 shard 用例，按配置 hash 去重 | `--suite full --ranks 8` |

版本化的 JSON 套件位于 [configs/suites/](../configs/suites/)。

| 文件 | 覆盖范围 |
|---|---|
| `01_L0_smoke.json` | Tiny 稠密与 MoE，三种格式，逐字节校验与基本 Reshard |
| `02_L1_functional.json` | 低 rank 功能检查、跨布局和 W4→W3、不同 optimizer 状态 |
| `03_L2_benchmark.json` | 模型、集群和布局正交扫描，HF 单文件与 1GB 分片，空 shard 用例 |
| `04_L3_extreme.json` | 110B 和 Kimi K2 61L |
| `05_reshard.json` | W64→48/32、W8→6、W4→3、跨布局和 TP2→TP4 |

支持自定义 JSON 矩阵（参考 [example_custom_suite.json](../configs/suites/example_custom_suite.json)）：

```bash
python benchmarks/storage_eval/run_eval.py \
  --suite-file benchmarks/storage_eval/configs/suites/example_custom_suite.json \
  --checkpoint-root /mnt/test-fs/gdcp-custom \
  --output runs/custom
```

常用过滤与控制参数：
- `--models 7b 32b kimi-k2-4l` / `--formats dcp safetensors hf` / `--max-ranks 16` / `--case-filter reshard`
- `--stage-profile` 记录最慢 rank 的阶段耗时拆分和 payload 吞吐量。
- `--pattern position` 选择可定位的旧模式。套件默认 `prng`。
- `--efs-budget-gib` 限制计划的估算 checkpoint 占用，适用于 EFS 报告超大名义容量的情况。
- `--resume`：断点续跑（跳过已完成用例）；`--continue-on-error`：单用例失败继续跑其余用例
- `--keep-checkpoints`：保留落盘 checkpoint（默认测完自动清理）

---

## 四、多机集群运行（含 SharedFS 集群模板）

所有启动模板均位于 [launchers/](../launchers/)：

### 1. SharedFS 8-VM 控制器

在有 Torch 的开发机上离线导出步骤。替换下面的 run ID 和空间预算以适配实际运行。

```bash
RUN_ID=smoke-20261126
python benchmarks/storage_eval/run_eval.py \
  --suite-file benchmarks/storage_eval/configs/suites/01_L0_smoke.json \
  --run-id "$RUN_ID" --efs-budget-gib 1 --stage-profile \
  --emit-steps "runs/$RUN_ID/steps.jsonl" --print-commands

python3 -m benchmarks.storage_eval.cluster.controller run \
  --steps "runs/$RUN_ID/steps.jsonl" --dry-run --output "runs/$RUN_ID/dry-run"
```

计划默认使用 `/root/gdcp-eval-<run-id>` 作为本地部署根目录，并使用
`/mnt/shared-fs/gdcp-eval-<run-id>` 作为共享 checkpoint 根目录。
`--print-commands` 显示逐 VM 的命令，`MASTER_PORT` 由控制器在运行时分配。

Step 1 先通过 [transport.py](../cluster/transport.py) 的 `probe` 验证环境，再用
`sync --repo-dir <gdcp-checkout> --remote-root /root/gdcp-eval-<run-id>` 部署源码。
将已导出的 `steps.jsonl` 放在 entry host 部署目录后，在 entry host 的 tmux 中运行：

```bash
cd "/root/gdcp-eval-$RUN_ID/gdcp"
python3 -m benchmarks.storage_eval.cluster.controller run --steps ../steps.jsonl
```

Entry host 本地的 `../runs/<run-id>/status.json` 提供实时状态，`events.jsonl`
记录历史。停止时运行 `python3 -m benchmarks.storage_eval.cluster.controller stop --run-id <run-id>`。
恢复时先确认上次停止的原因已解决并移除该运行的 `STOP` 文件，然后给 `run`
加上 `--resume`。旧版 suite 的 `--cluster-mode ssh` 会提示使用导出和控制器流程。

### 2. 其他集群形态模板
- 单机模拟：[run_single_node.sh](../launchers/run_single_node.sh)
- 通用多机 `torchrun`（`env://`）：[run_torchrun_multinode.sh](../launchers/run_torchrun_multinode.sh)
- Slurm 集群：[run_slurm.sbatch](../launchers/run_slurm.sbatch)
- Kubernetes `PyTorchJob`：[run_k8s_pytorchjob.yaml](../launchers/run_k8s_pytorchjob.yaml)

---

## 五、标准化产出文件

本地 suite 写到 `--output`，SharedFS controller 写到 entry host 本地运行目录。
- `plan.json` 或 `steps.jsonl` 包含评估矩阵、拓扑、预估与预检信息。
- `results.json`：所有用例及每阶段汇总（端到端耗时、rank 间 `min/p50/p95/max` 延迟、聚合逻辑吞吐 GiB/s、文件数/字节数、每 rank 峰值 RSS、阶段耗时拆分及 `storage_metrics`）
- `results.csv` 和 `report.md` 包含 `framework`、`moved_bytes`、`storage_payload_gib_s`、`stage_buckets` 和 `delete_seconds`。未启用 profiler 时，拆分和 storage payload 吞吐量为空。
- 每步保留 `report.json`、rank 报告和 cache evidence。SharedFS controller 从首个 VM 拉取并验证报告，详细节点日志保存在各 VM 本地。Linux 客户端驻留接近零时才标记 `client_cold_verified`。
- 保存生成 `expected_scalars.json` 供 Reshard 校验。独立 load 可自动读取 checkpoint 内的副本，或指定 `--expected-scalars-file`。保存重复次数大于 1 时，每次使用独立的 `rN` 子目录。

---

## 六、接入存储侧观测指标（TODO 扩展点）

继承 [StorageMetricsHook](../storage_hooks.py) 并通过 `--storage-hook module:Class` 接入数据采集。
Hook 的结果包含 `schema_version: 1`、`hook`、`scope`、`status`、`window` 和 `metrics`。
`preflight` 返回 `fail` 会中止评测，异常以 `error` 记录。Node agent 支持异步
`start_sampler` 和 `stop_sampler`，使用同一事件循环。

```python
from benchmarks.storage_eval.storage_hooks import StorageHookContext, StorageMetricsHook


class MyFilesystemHook(StorageMetricsHook):
    name = "efs-mountstats"

    def preflight(self, context: StorageHookContext) -> dict:
        # TODO: 检查挂载参数、缓存模式、客户端健康状态
        return {"status": "ok"}

    def before_phase(self, phase: str, context: StorageHookContext):
        # TODO: 记录阶段前文件系统计数器快照 / 启动采样
        pass

    def evict_cache(self, context: StorageHookContext) -> dict | None:
        # TODO: 返回 None 使用默认 posix_fadvise；或执行自定义清缓存命令并返回证据字典
        return None

    def after_phase(
        self, phase: str, context: StorageHookContext, phase_report: dict
    ) -> dict:
        # TODO: 计算本阶段增量指标（IOPS、读写字节、RPC 延迟分布、服务端队列等）
        return {"status": "ok", "phase": phase}

    def finalize(self, context: StorageHookContext, report: dict) -> dict:
        # TODO: 汇总跨阶段/跨节点存储指标写入 report.json
        return {"status": "ok"}
```

通过命令行挂载即可生效：

```bash
python benchmarks/storage_eval/run_eval.py --suite smoke \
  --storage-hook my_telemetry.efs:MyFilesystemHook \
  --storage-hook-config /path/to/hook-config.json \
  --checkpoint-root /mnt/nas/gdcp-eval --output runs/smoke-obs
```

---

## 七、已知 GDCP 约束（只读依赖边界）

- **单 plain tensor 接近 3 GiB**：`gdcp` 在 2-rank CPU `safetensors` 保存单个 3 GiB 未切分 plain tensor 时存在已知异常（`Negative size passed to PyBytes_FromStringAndSize`）；`plan-only` 对所有 world size 中达到 2 GiB 的最大 entry 告警。110B 的 FP32 HF embedding entry 约 4.64 GiB。
- **超大规模 MoE 元数据内存**：`kimi-k2`（61L, 69,975 模型 tensor / 349,875 全状态 tensor）在 W=64 下外推 coordinator 峰值 RSS 约 `~20.9 GiB`；建议先在 4L 或 125 GiB+ 内存节点（如 SharedFS 8-VM 节点）测试。
- 如在更高 scale 中发现 `gdcp/` 侧问题，请保留最小复现参数并反馈给 `gdcp` 维护线程，勿直接修改 `gdcp/`。
