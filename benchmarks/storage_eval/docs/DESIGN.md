# GDCP Meta-Device 存储评估集设计方案与待办记录

> 状态：**Step 0 本地实现**  
> 目标：基于现有 FSDP2 GDCP + `meta` device 能力，交付一套存储团队可直接运行的、在 **模型 / 集群 / 并行与 Reshard** 三个维度均可扩展的 checkpoint I/O 评估集。  
> 依赖边界：评估集作为独立模块位于 `benchmarks/storage_eval/`，通过 `gdcp` 公开接口与框架适配器驱动测试，不引入额外的重型依赖（无需下载模型权重或安装 `transformers`）。

---

## 一、已确认的四大核心设计原则

### 1. 评估矩阵设计：四类存储压力画像 + 正交轴扫描 + 分层分级
避免无意义的全局笛卡尔积爆炸，围绕存储系统的四类核心 I/O 压力画像，采用 **“基准锚点 + 单维正交扫描 + 极限压力点”** 设计，每条轴均完整覆盖 `safetensors`、`dcp`、`hf` 三种格式：

1. **大文件顺序高吞吐**：稠密模型 `1B → 3B → 7B/8B → 14B → 32B → 70B → 110B`（含 GQA、tied/untied），1D FSDP，对比每 rank 独立文件 vs HF / 共享文件的并发写入竞争。
2. **高元数据与小 Tensor 压力**：MoE `kimi-k2-tiny → kimi-k2-2l → kimi-k2-4l → kimi-k2 (61L)`（221 到 69,975 模型 tensor / 349,875 全状态 tensor），压测 `.metadata` / header / manifest 读写、文件 open/close 与 fsync 尾延迟。
3. **跨文件随机/跨步局部读与扇入竞争（Reshard，核心必测）**：
   - 跨 world size 扩缩容与非整除切分（如 `64→48`、`64→32`、`8→6`、`4→3`）；
   - 跨并行拓扑切换（`1D FSDP ↔ 2D HSDP ↔ 2D DP×TP ↔ 3D HSDP+TP`、`TP 2→4`）；
   - 覆盖稠密与 MoE 两种架构及全部三种格式。
4. **写者偏斜与不对称负载**：2D HSDP（多副本去重导致写者子集化）、per-parameter placement（`Shard(0)/Shard(1)` 混合如 `mixed-o-proj`）、全 5 种训练状态（`model` / `sgd` / `adamw` / `adamw-master` 14 B/param / `flat` `_StridedShard`）。

**分层执行档位**：
- `L0-smoke`（分钟级）：环境自检 + 三格式 + 稠密/MoE + 基础 Reshard + 逐字节校验；
- `L1-functional`（十分钟级）：适配 SharedFS 4-VM 等小内存集群，覆盖全部核心功能与跨拓扑 Reshard；
- `L2-benchmark`（小时级）：围绕锚点沿 Model / Cluster / Parallelism / Reshard 四条正交轴完整扫参；
- `L3-extreme`（极限压测）：`110B`（~1.45 TiB 全状态）与 `kimi-k2 61L`（高 tensor 数元数据压测）等超大点。

---

### 2. 数据模式与阶段计量

- 套件默认使用 `prng`。每个进程使用一个固定种子的 PCG64 字池，每个 tensor key 派生独立 salt，每个 4 KiB 块派生独立的 XOR mask。生成器按照逻辑字节偏移直接写入复用的 ring，任何分片布局读取同一区间都会得到相同字节。直接调用 GDCP runner 时保留 `position` 默认值。
- 保存时记录 CPU scalar 的 dtype、shape 和字节表示。每个 checkpoint 和 step 输出目录都包含 `expected_scalars.json`。Reshard 加载可从 checkpoint 读取该文件，也可通过 `--expected-scalars-file` 显式提供。
- 阶段性能按照最慢 rank 的 wall time 报告。开启 `--stage-profile` 后将该 rank 的 exclusive time 归入 `cpu-plan`、`collective`、`metadata-io`、`payload-io`、`accessor`、`commit` 和 `unattributed`。Payload 计时扣除 accessor 内部生成与校验耗时，剩余时间超过 wall 的 5% 时报告告警。
- `moved_bytes` 汇总各 rank accessor 实际移动的字节。CPU 路径以 checkpoint 文件大小作为估值。报告分别提供 `checkpoint_bytes`、`end_to_end_gib_s` 和 `storage_payload_gib_s`。原有 `throughput_gib_s` 为端到端吞吐量的别名。
- 各 rank 保留 realtime 与 monotonic 对照锚点和独立阶段窗口。聚合窗口使用最早的 start 与最晚的 end，跨 VM 对齐依赖系统时钟。客户端冷读需要所有参与 VM 的 Linux `fincore` 验证，cache evidence 标记为 `cold_scope: client`。

### 3. Driver 和评估矩阵

- `FrameworkDriver` 持有模型、优化器、保存与加载入口以及 GDCP profiler patch specs。FSDP2 driver 支持 HF 的 `max_shard_size` 和可选的 `_torch_runtime` 观察点。Megatron driver 预留 PP 和 EP 的拓扑字段，checkpoint 接入由 Phase 2 实现。
- `benchmarks/storage_eval/configs/suites/01..05` 提供 L0 到 L3 矩阵和独立 reshard 矩阵。`full` 根据配置、并行形状与运行选项的 hash 去重。Reshard 包含 `64→48`、`64→32`、`8→6` 和 `4→3`。
- Estimator 对各 world size 计算最大模型或 optimizer entry。HF 按完整逻辑 tensor，safetensors 和 DCP 按最大本地 entry。任何大于等于 2 GiB 的 entry 都会显示告警。VM admission 是规划估算，运行时依据实测 PSS 和 MemAvailable 中止。
- `--efs-budget-gib` 限制计划的估算峰值。保留 checkpoint 时，使用全部保留用例的累计估算。Suite 记录清理耗时；同一用例内的重复保存使用 `checkpoint/r1`、`checkpoint/r2` 等独立路径。

### 4. SharedFS 控制面

1. 在开发机用 Torch 离线构建估算并导出 `steps.jsonl`。每条记录固定 run ID、case ID、框架、拓扑、VM 分配、checkpoint 路径、命令参数、保留策略及 step hash。
2. Entry host `entry-01.example.internal` 上的 stdlib-only controller 使用 inventory、SSH config 和多路复用连接。Controller 为每步分配 rendezvous 端口、收集 rank 0 的 `report.json`，并校验身份、world size 和阶段报告。Status 和 events 保存在 entry host 本地磁盘。
3. VM node agent 管理独立 rank 进程组和本地 TMP、cache、输出目录。默认每秒采样 PSS 与 MemAvailable，85 GiB / 12 GiB 告警，100 GiB / 8 GiB 中止。Controller 监控 agent 的 heartbeat。STOP、运行失败和越线都会广播 ABORT 并等待进程退出。
4. 删除专属 checkpoint 前，VM agent 检查 EFS 路径前缀、run ID、路径遍历及 symlink，并通过有超时的命令清理。保存结果保留到最后一个 reshard load 完成。确认进程退出后才会清理失败用例。Resume 跳过报告和 step hash 匹配的完整用例，中途停止的用例从保存重新执行。
5. Transport sync 将 `gdcp` 源码 checkout 同步到新建的本地部署根目录，在 `MANIFEST.json` 记录 git SHA、dirty 标记及 bundle hash。Probe 验证入口和 VM 连接、共享文件系统 mount、集群内网双向 TCP、1 MiB 写读删、内存基线及 venv 版本。

### 5. 存储侧观测扩展

`StorageMetricsHook` v2 支持 cluster、node 生命周期、异步 node sampler、阶段窗口、checkpoint 发布、清理、中止及汇总。所有结果经过 `schema_version: 1` envelope 封装。异常转为 `status: error`；预检可通过 `status: fail` 拒绝运行。默认 NoOp hook 报告 `status: todo`。实际文件系统和服务端计数器由后续插件提供。

Step 0 的验证范围为 Mac 本地 GDCP 测试、两套依赖的兼容性检查、controller 模拟测试以及离线计划。真实 EFS probe、缓存观测和多 VM 测试进入 Step 1。
