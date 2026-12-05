# GDCP v1 checkpoints

`gdcp.FSDP2Checkpointer` saves one FSDP2 module, its PyTorch optimizer, and
arbitrary picklable per-rank extra state. All members of the checkpoint process group call save/load with the same
path and compatible state. The group can use Gloo, NCCL, or
both. For pure NCCL, bind each process to its assigned CUDA device before
checkpointing (for example, `torch.cuda.set_device(local_rank)`). The v1
acceptance suite uses CPU tensors and world sizes 1–4.

```python
from gdcp import FSDP2Checkpointer, inspect

# model has already been fully_shard-ed on a one-dimensional FSDP or two-dimensional HSDP mesh.
checkpoint_state = {
    "model": model,
    "optimizer": optimizer,
    "extra_state": {"step": 100, "rng": rng_state},
}
FSDP2Checkpointer.save("/checkpoints/run", checkpoint_state, global_steps=100)
FSDP2Checkpointer.load("/checkpoints/run", checkpoint_state)
# model and optimizer are restored in place; extra_state is replaced.
description = inspect("/checkpoints/run/global_step_100")  # GDTensor Result
```

Pass the same explicit PyTorch group to each participating member, for example
`FSDP2Checkpointer.save(path, state, process_group=dp_group)` and
`FSDP2Checkpointer.load(path, state, process_group=dp_group)`. Omitting it uses
the default group. The group may contain nonconsecutive global ranks. Its
local rank zero publishes the checkpoint, filenames and extra state use
group-local rank numbers, and tensor shards follow their device-mesh
coordinates. A subsequent group may have different members or size. Each
DTensor's mesh must be contained in the current checkpoint group. Independent
groups can checkpoint to separate directories. Only
members should call the API for a given group.

Pass the run directory to `FSDP2Checkpointer.load` to resume the highest
numeric `global_step_N` with a GDCP completion marker. Discovery reads only
immediate child directories, skips pending saves and symlinks, and works with
existing checkpoints on read-only storage. All ranks must select the same
generation. A load error in that generation is reported to the caller.
Pass a checkpoint path such as `/checkpoints/run/global_step_100` to select
a specific step. If the supplied directory itself is a checkpoint, it takes
precedence. Native HF and DCP checkpoints without GDCP markers can be loaded
by their explicit paths.

The loading world size may differ from the saving world size. GDTensor moves
the intersections of saved storage shards and live compute shards directly;
GDCP never assembles full tensors during save or load. Supported placements
are `Shard(dim)` and `Replicate` on a one-dimensional mesh. A two-dimensional
HSDP mesh can replicate on one axis and shard any single tensor dimension on the other. A fully replicated tensor is also supported. For example, use
`init_device_mesh("cuda", (2, 2), mesh_dim_names=("replicate", "shard"))`
when calling `fully_shard`. GDCP reads the layout from each DTensor. The
checkpoint stores each logical tensor once. A load can switch between 1D
FSDP and 2D HSDP or change the number of replicas and shards.

On a two-dimensional DP × TP mesh, apply PyTorch tensor parallelism to the
layer on the TP submesh, then call `fully_shard` on the DP submesh. GDCP
supports sharding a weight and optimizer tensors along two different tensor
dimensions. When FSDP2 subdivides existing TP shards along the same dimension,
GDCP maps `(_StridedShard(dim, split_factor=tp_size), Shard(dim))` in TP-first
order. General `_StridedShard` placements also work: a single strided axis,
`(Shard(d), _StridedShard(d, split_factor=k))`, and placements produced by
DTensor flatten/view on meshes with one to three axes. Split factors may differ
from the sizes of other mesh axes, and uneven and empty shards are supported.
Either layout can be restored into 1D FSDP and vice versa.

For HSDP + TP, apply tensor parallelism on `mesh["tp"]` and call
`fully_shard` on `mesh["replica", "dp"]`. GDCP reads
`(Replicate(), _StridedShard(dim, split_factor=tp_size), Shard(dim))`
in TP-first shard order while retaining the replica coordinates. Sharding
different tensor dimensions on DP and TP also works. The storage layout keeps
one logical copy, and checkpoints can move between 3D HSDP + TP, 2D DP + TP
and 1D FSDP.

A DTensor's placements must describe where each local row belongs in the
logical tensor. A rank-local stack of its Q, K and V shards does not form a
contiguous row range in a globally fused Q/K/V tensor. Declaring that stack as
a plain `Shard` gives GDCP the wrong row mapping, and GDCP cannot detect the
violation. Fuse Q, K and V globally before sharding, or keep Q, K and V as
separate DTensors. For equal-size segments, PyTorch's
`_StridedShard(dim, split_factor=n)` describes a rank-local stack of slices
from `n` equal segments along `dim`. For example, with three eight-row
segments, each rank holds four rows per segment at TP=2 and two rows per
segment after restoring at TP=4. This placement requires equal-size segments.

Configure per-parameter placement in PyTorch's `fully_shard(..., shard_placement_fn=...)`.
Return `Shard(dim)` to change the tensor dimension or `ShardPlacementResult` to
choose a parameter-specific mesh. PyTorch requires a nonzero sharding dimension
to divide evenly by the shard group size. GDCP maps each global byte range into
the packed local shard, including column slices and slices on higher axes.
With multiple save ranks, every plain model tensor, including a scalar buffer,
must have identical bytes, shape and dtype on all ranks. GDCP checks this before
writing safetensors, DCP, HF training checkpoints, or HF weights. Use a DTensor
with placements that express its layout, or store rank-specific values in
`extra_state` for a training checkpoint. Set `allow_divergent_model_replicas=True` on
`FSDP2Checkpointer.save` or `gdcp.save_hf` to skip this check and store one
rank's copy. Optimizer replica validation still runs for training checkpoints.
Archives saved before this check may contain only one rank's copy of a
rank-specific plain buffer.

Each optimizer DTensor follows its own global shape, mesh and placements.
Flattened parameter views, per-row or per-column statistics, and unrelated
replicated tensors therefore retain their own geometry. Plain scalar tensors
are replicated. A plain tensor shaped like its parameter's local shard follows
that shard. For other plain tensors, all checkpoint ranks must have identical
shape, dtype and bytes; GDCP checks this collectively before opening any files.
Different values fail with the key and a request to use a DTensor.

GDTensor's generic `StridedShard(axis, split_factor)` describes the interleaved
ownership as contiguous runs. The accessor maps each global byte range into
the packed local buffer. Storage remains a single logical copy in global order
with the existing row-sharded disk layout. Ownership work scales with runs,
rather than enumerating every element. Private PyTorch placement access is
isolated in `gdcp/adapters/torch_placements.py`.

## Megatron-Core checkpoints

`gdcp.MegatronCheckpointer.save(path, state)` and `.load(path, state)` support
tensor (TP), pipeline (PP), data (DP), context (CP), and expert parallelism
(EP, expert tensor parallelism or ETP, and expert data parallelism or EDP) on
`megatron-core==0.20.1`. Pass one model or a list or tuple of local model
chunks for virtual pipeline parallelism (VPP). For training-state
checkpoints, every PP stage supplies a `DistributedOptimizer`,
`Float16OptimizerWithFloat16Params`, `FP32Optimizer`, or a
`ChainedOptimizer` wrapping these optimizers. Active children can use PyTorch
Adam, AdamW, or supported TransformerEngine FusedAdam modes. A chain uses
either distributed children or replicated children throughout. Use WORLD-aligned
Megatron parameter groups across the checkpoint group, including empty local
groups on stages without expert parameters.
Pass picklable per-rank state in `extra_state`. Every rank in the checkpoint
group participates.

The adapter unwraps each `DDP(Float16Module(GPTModel))` chunk and synchronizes
pending distributed-optimizer parameter gathers on its outer DDP wrapper.
It uses each transformer
layer's global number for parameters and buffers, so the same model can be
restored in place across different PP and VPP layouts, including uneven
stages. Dense parameters use the PP × TP × (DP × CP) grid. Routed experts use
a separate PP × EP × ETP × EDP grid. EDP includes the replicas that dense TP
and CP contribute to the expert grid.

GQA and MQA support query-group counts below the TP size. The attention
head count must be divisible by both TP and the query-group count, and either
the query-group count or TP must divide the other. Fused QKV uses contiguous
TP shards, including when attention output gating is enabled.
SwiGLU checkpoint tensors preserve the separate gate and value slices of the
first MLP projection across TP sizes.

The adapter supports `SequentialMLP` and `TEGroupedMLP` routed experts,
`SharedExpertMLP` including its optional gate, and `TopKRouter` parameters and
persistent buffers. Routed
experts are checkpointed by global expert index, using ETP for their weight
and bias layouts and EDP for replicas. Shared experts and routers retain
dense TP and DP × CP ownership. Keep the global expert count and model
configuration compatible when changing EP or ETP. Megatron-Core 0.20.1
permits MoE linear bias at ETP=1 and requires `add_bias_linear=False`
when using shared experts.

The same checkpoint can restore model and Adam state across EP=1, EP=2, and
EP=4. Mixed PP stages can have an empty local expert optimizer child. At EP=1
with ETP=TP, Megatron can put routed experts in the dense optimizer child.
GDCP uses canonical parameter names to split or merge children on restore
and keeps the target's expert routing flags. Saved groups that feed the
same target group must agree on training options. Saved children that feed
the same target child must agree on optimizer class, grad scaler state, and
Adam step.

### TransformerEngine support

The adapter loads TransformerEngine only when it needs to identify a TE
`FusedAdam` instance. Importing `gdcp` and using it with PyTorch optimizers
requires neither TransformerEngine nor CUDA. The CUDA test matrix targets
Megatron-Core 0.20.1 and TransformerEngine 2.17 on four GPUs.

| Component | Supported checkpoint state |
| --- | --- |
| `TELayerNormColumnParallelLinear`, `TERowParallelLinear`, `TELinear`, `TENorm` | Ordinary model parameters. Fused layer norm weights and biases are replicated across TP. |
| `TEDotProductAttention` | Vanilla softmax. |
| `TEGroupedMLP` | Separate `weight{i}` and optional `bias{i}` tensors. Each expert uses the same canonical name as its `SequentialMLP` counterpart. The first SwiGLU projection saves strided gate and value slices along ETP. |
| Standard TE `FusedAdam` | FP32 masters and moments with `DistributedOptimizer`, `Float16OptimizerWithFloat16Params`, or `FP32Optimizer`. |
| Precision-aware TE `FusedAdam` | `DistributedOptimizer` with TE-owned FP32 masters, FP32 or BF16 moments, and optional native I16 remainders for BF16 model parameters. FP32 model parameters still use an FP32 master when remainders are enabled. |

The model inventory keeps raw names for ordinary TE layers. A checkpoint
requires compatible canonical parameter and buffer names on both sides.
For precision-aware training, set `use_precision_aware_optimizer=True`, use
the Megatron path with `use_precision_aware_optimizer_no_fp8_or_ds_fp8=True`,
and configure `main_params_dtype=torch.float32`. Keep the optimizer's master
and moment encoding settings consistent across restore. GDCP stores FP32
masters as `main_param` and I16 remainders as `main_param_remainder`. It streams
native optimizer bytes in dtype-homogeneous windows using the same global
collective order. A meta `data_accessor` receives the same field names and
native dtypes without invoking TE kernels.

PyTorch Adam and AdamW use optimizer schema version 1. TE FusedAdam uses
optimizer schema version 2 with class `TEFusedAdam` or `TEFusedAdamW`,
native encoding, and a clock per logical parameter group. The group clock
and the presence of per-parameter moments are independent. Restore sets
the saved clock on empty local groups as well. Restore requires the same
optimizer class and TE Adam update mode.

TE `._extra_state` entries live in `model.objects["te_extra_state"]` for
`safetensors`, `dcp`, and `hf`. An empty entry (`None`, an empty one-dimensional
`uint8` tensor, or an empty `io.BytesIO`) uses no checkpoint space. Active
entries preserve their carrier type; for TE modules, GDCP decodes payloads with
an exact-class restricted unpickler, validates their FP8 structure before tensor
writes, and compares replicas semantically (device-independently). If every
owning replica has semantically identical state and carrier type, GDCP elects
one writer's validated payload so the entry can follow its layer or expert to
any compatible topology. Divergent entries retain their dense
`(TP, DP × CP)` or expert `(ETP, EDP)` coordinates and require the same grid
dimensions at restore. PP placement and expert ownership can change if
those dimensions still match. A replica group must agree on whether its
state is active. Restore checks saved keys, decoded TE payload structure, the
target's active histories, and grouped expert slot completeness before copying
tensor payloads, then applies the metadata after tensor loading. Grouped
linears split and merge their payloads in local expert slot order using the TE
checkpoint codec.

Unsupported TE modes include quantized or grouped parameter tensors,
`fp8_param_gather`, non-vanilla attention softmax, the TE op fuser, GLU
interleave, and grouped experts with a single packed weight or bias.
The optimizer rejects Apex FusedAdam, capturable TE FusedAdam, TE AMSGrad
(PyTorch Adam/AdamW AMSGrad is supported), CPU offload,
`HybridDeviceOptimizer`, layer-wise optimizers, and precision-aware encodings
with FP16 or FP8 moments or non-FP32 masters.

Distributed optimizers support `num_distributed_optimizer_instances > 1`.
Megatron must divide each participating DP × CP or EDP group into equal,
ordered, contiguous intra-instance groups. If EDP equals the instance count, each
instance has a full copy of its local experts. GDCP checks the optimizer
copies across instances and uses the same global tensors for every instance
count. A checkpoint can move in either direction between instance counts or
between distributed and replicated optimizers, including when TP, PP, EP,
ETP, or DP changes (moving between `DistributedOptimizer` and `FP32Optimizer`
requires `grad_scaler=None` on both sides). The target grad scaler must have a compatible structure.
For `ConstantGradScaler`, configure the same fixed loss scale on both sides.
Megatron-Core's constant scaler exposes an empty state dictionary.

A GPT tied embedding uses the same checkpoint key on PP=1 and on the first
and last stages of PP>1. The adapter checks the endpoint copies and their
optimizer shards on save, including when Megatron packs those shards at
different bucket offsets. Untied output weights have their own key.
Parameter aliases must match on save and load.

### Vocabulary padding across TP sizes

The default `unpadded_vocab_size=None` uses the existing Megatron model
schema (version 1) and requires the same padded vocabulary size on save and
load. Pass the positive, unpadded vocabulary size on both calls to enable
schema version 2. Every rank in the checkpoint group must pass the same
value, including pipeline stages that hold no vocabulary parameters.

```python
MegatronCheckpointer.save(path, source_state, unpadded_vocab_size=53)
MegatronCheckpointer.load(path, target_state, unpadded_vocab_size=53)
```

| Saved model | Load option | Result |
| --- | --- | --- |
| Version 1 | `None` | Loads with the original padded vocabulary size. |
| Version 1 | An integer | Rejected. |
| Version 2 with size `V` | The same `V` | Loads with any supported TP layout whose padded vocabulary size is at least `V`. |
| Version 2 with size `V` | `None` or a different integer | Rejected. |

The vocabulary table covers `embedding.word_embeddings.weight`, untied
`output_layer.weight`, and `output_layer.bias` when present. These dense
tensors must use stride-1 row sharding, or may be replicated with TP=1.
They must have the same physical padded row count within each model. Position
embeddings keep their original checkpoint layout. Setting `V` equal to the
padded row count is valid and still produces version 2. Common-state-only
loads can read either version and require `unpadded_vocab_size=None`.

GDCP saves rows `[0, V)` of the vocabulary tensors and their optimizer
fields. Replica checks compare those rows. A native load restores those rows
and zeros the physical padding in model parameters and optimizer slots,
including ranks that hold only padding. For FP32 masters that share model
storage, GDCP verifies the canonical master bytes before applying model or
optimizer writes. During that verification, other model weights are staged
in preallocated temporary files (honoring `GDCP_MEGATRON_SPOOL_DIR`) and
mutable optimizer writes are spooled.

With a custom `data_accessor`, GDCP presents vocabulary model entries as
meta tensors with the canonical TP-local row count, which can be zero. The
request's ownership ranges address the unpadded global tensor. Distributed
optimizer entries use the same canonical vocabulary with the additional
intra-instance DP shard. The external accessor owns the bytes and handles
any redistribution into physical storage and padding initialization.

A change in padded vocabulary size can change cross-entropy when padded
logits participate in the softmax denominator. For continuation comparisons,
use a reference on the same target topology and with the same padding, or
mask padded logits consistently.

Set `checkpoint_format` to `safetensors` (default), `dcp`, or `hf`. All three
are GDCP checkpoint formats. `hf` uses safetensors and preserves Megatron's
parameter layout and fully qualified names. Load these training checkpoints
with `MegatronCheckpointer` using the GDCP completion marker.
Hugging Face Transformers requires a separate weight conversion.
`global_steps=N` saves to `global_step_N` unless
`ignore_append_global_steps_to_folder=True`. Loading the run directory selects
the latest committed step. `allow_divergent_model_replicas=True` skips model
replica checks on save while retaining optimizer replica checks. HDFS saves
require a single writer per physical file. A PP layout that routes shards
from multiple stages into one file is rejected before upload. After a
model-only load with an active mixed-precision optimizer, call
`optimizer.reload_model_params()` before training to refresh the FP32 masters
of BF16 or FP16 parameters.

For training-state saves and loads with a `data_accessor` factory, every
optimizer master and moment tensor must be on the meta device. Duck-typed
stand-ins can expose the same optimizer and group attributes as the
Megatron wrappers using a supported inner optimizer class and consistent
`config.use_distributed_optimizer` across non-nested children. A
stand-in for `FP32Optimizer` omits `grad_scaler` and uses its model parameters
as the masters in its inner Adam groups. A stand-in for
`Float16OptimizerWithFloat16Params` also provides `float16_groups`,
`fp32_from_float16_groups`, and `fp32_from_fp32_groups`. A stand-in for
`DistributedOptimizer` provides `gbuf_ranges`, `model_param_gbuf_map`,
`model_param_group_index_map`, `_get_main_param_and_optimizer_states`,
`_set_main_param_and_optimizer_states`, `data_parallel_group`, and `optimizer`. The factory
receives model and optimizer requests and supplies the payload bytes in
the requests' packed local order. Every rank sees the global tensor
inventory. Keys owned by other PP stages or EP coordinates have zero-element
meta placeholders and empty ownership. Distributed optimizer requests use
canonical intra-instance DP × CP or EDP shards, which can differ from the
live Megatron shards. Replicated optimizer requests use the full TP-local or
ETP-local tensors on each owning rank. GDCP
rejects CPU and CUDA optimizer tensors before invoking the factory. Save requires
concrete step and grad scaler values. Loading into a meta optimizer restores
its metadata, including PyTorch step scalars on CPU or TE group clocks as
Python integers, while the factory receives the tensor bytes.

Distributed optimizer I/O exchanges bounded windows of canonical shards on
the dense or expert intra-instance communicator for each owner. Its temporary host
payload memory is `O(W + largest_single_shard)`, with a
256 MiB window budget `W`, plus up to `2 * W` of transport send/receive scratch
on the exchange device (GPU for NCCL, host for Gloo; CUDA's caching allocator
may retain previously reserved blocks across domain switches). GDTensor also copies one
plan range at a time into Python bytes.
Including that copy, the host bound is `O(W + largest_piece)` (plus `2 * W`
under Gloo), where `largest_piece` is the larger of the largest local canonical
shard and the largest plan range.
Replicated optimizer I/O accesses contiguous CPU tensors directly and stages
CUDA tensors and FP32 alias comparisons in slices bounded by the range and
the same 256 MiB budget. Save-time replica verification hashes each replicated
optimizer field in 256 MiB slices (or 64 MiB chunks through a custom
`data_accessor`) across every participating rank.
Wait for the save to complete before calling `optimizer.step()`.

With the built-in optimizer accessors, schema v1 load writes the model first
and validates FP32 masters that alias model parameters across all pipeline
stages before updating optimizer slots on any stage; if an aliased master
disagrees under schema v1, the model contains the loaded values while the
optimizer slots, groups, and scaler retain their previous state. Under
vocabulary schema v2 with an aliased master, GDCP stages model weights and
commits them only after the alias verdict succeeds, leaving both the live model
and optimizer unchanged on mismatch. When a custom `data_accessor` is supplied,
the external provider receives model and optimizer writes directly and is
responsible for any alias protection on shared backing storage. A later I/O
failure can leave partial tensor updates. Schema version 1 remains supported.
Older checkpoints with interleaved FP32 masters and moments spool mutable
windows or ranges to a local temporary file (`GDCP_MEGATRON_SPOOL_DIR`,
defaulting to `TMPDIR`; ensure it points to disk rather than RAM-backed `tmpfs`
for large models) until validation passes. A crash or interrupt inside an
in-flight collective relies on process-group timeouts to release peer ranks.

Rank `extra_state` blobs are addressed by global checkpoint rank rather than
`(PP, TP, DP)` coordinates; when topology or world size changes, ranks beyond
the saved world size receive rank 0's blob. Changing same-shape conventions not
captured in model metadata (such as `layernorm_zero_centered_gamma`) is the
caller's responsibility.

Unsupported features include VPP with PP=1, Multi-Token Prediction (MTP),
Mamba / GatedDeltaNet / Hybrid packed projections (`partition_sizes`), fused
MLA (`linear_qkv_down_proj`), position embedding groups larger than one rank,
hierarchical CP, and dense and expert GTP rematerialization. Grouped expert
implementations (`GroupedMLP` and `InferenceGroupedMLP`) and MoE latent
projections are not yet supported. The adapter also rejects Megatron FSDP,
missing optimizers on training-state saves and loads, `hf_dtype`, native HF/DCP,
and Megatron's native `dist_ckpt` format.

## Custom tensor data access

`FSDP2Checkpointer.save` and `.load` accept `data_accessor=None`. The default
uses `TorchAccessor` with the existing checkpoint bytes and file I/O behavior.
It requires readable tensor storage for any tensor with non-empty owned bytes:
a meta tensor with local ownership fails during preparation, before any file is
written, with its key and a request for `data_accessor` (zero-ownership meta
placeholders are permitted).

Supply a factory to provide or receive tensor bytes independently of the
model's storage:

```python
from gdcp import DataAccessorRequest, FSDP2Checkpointer
from gdtensor.access import DTensorDataAccessor


def make_accessor(request: DataAccessorRequest) -> DTensorDataAccessor:
    return MyAccessor(request)  # Your DTensorDataAccessor implementation.


FSDP2Checkpointer.save(path, state, data_accessor=make_accessor)
FSDP2Checkpointer.load(path, state, data_accessor=make_accessor)
```

`DataAccessorRequest` is a frozen dataclass. GDCP calls the factory for each
component and operation. Its fields are:

| Field | Meaning |
| --- | --- |
| `component` | `"model"` or `"optimizer"`. |
| `mode` | `"save"` or `"load"`. |
| `tensors` | Checkpoint key to this rank's tensor, either DTensor or plain, on any device. |
| `ownership` | Checkpoint key to owned global byte intervals `(start, end)`, in packed local order. |
| `local_offset` | Call `local_offset(key, global_offset, size)` to translate a contained global byte range to its packed local byte offset. |

The returned object implements GDTensor's public `DTensorDataAccessor` interface.
Its `read_to_buffer` and `write_from_buffer` methods receive a global range and a
callback taking a buffer address and byte length, and return GDTensor `Result`
values. Supply the requested bytes on save and receive them on load. GDCP also
uses `read_to_buffer` to compare the SHA-256 digests of plain model replicas,
plain optimizer-state replicas and corresponding shards on parameter submeshes.
The accessor supplies the bytes used by both validation and checkpoint I/O.

All participating ranks must agree on whether they supply a custom factory.
HF full-state saves work with custom accessors. Combining a custom factory with
`hf_dtype` weights-only conversion, including fp32 master-weight export, fails
before writing. Optimizer layout handling and lazy initialization are unchanged;
GDCP never calls `step()` to create state, and restored slots reuse their
parameter's mesh.

The [GDCP v1 optimizer and strided evidence](../../docs/gdcp/review-fixes-evidence/optimizers-strided/REPORT.md)
records actual PyTorch element ownership, verification counts and unavailable
gates separately.

A checkpoint key identifies one logical tensor. If several disjoint parameter
meshes supply the same key, saving compares corresponding local shard digests
across those meshes and selects one complete mesh to write. These meshes must
have matching layout and cover the checkpoint group. Conflicting copies fail
before publication. Distinct expert weights require distinct checkpoint keys.

GDCP and native PyTorch DCP exchange model and optimizer state through the
`model/` and `optimizer/` component directories. GDCP can also load a native
PyTorch DCP directory created with a single
`dcp.save({"model": model_state, "optimizer": optimizer_state}, checkpoint_id=path)`.
Pass that directory directly to `FSDP2Checkpointer.load` and request either the
model alone or both components. The optimizer uses model parameter names, as
returned by PyTorch's `get_state_dict`. Native DCP loads support
non-overlapping rectangular chunks on any tensor dimensions, including uneven
chunks and empty shards. GDCP validates complete coverage before loading. It
honors the saved local strides, including transposed shards, when restoring at
the same or a different world size. GDCP applies serialized tensor-view flags
such as lazy negation with PyTorch's copy semantics. An unsupported flag or
dtype, such as a conjugate view of a complex tensor, produces an error naming
the tensor.

DCP saves construct complete native `.metadata` only on the coordinator.
Each rank prepares the ZIP envelopes for the files it creates and publishes,
and resolves offsets for every payload range it writes, including ranges in
other ranks' logical files under HSDP. Global record preparation and local
envelope preparation each complete a success vote before record files are
created. Every rank also checks all saved slots' geometry and payload sizes
without constructing remote envelopes. Tensor coverage, one-copy ownership, schema and replica checks remain
in their existing admission phases. The v1 checkpoint bytes are unchanged.

Load preflight validates offsets for the saved slots intersecting each rank's
validated load plan. On a local filesystem, the coordinator also validates
every saved slot, including nonlocal DCP records and safetensors headers.
The collective preflight completes for all requested components before any
target tensor is modified. Sessions then retain only admitted local offsets
and cannot read another header or record during payload copying. This removes
ordinary ranks' nonlocal preflight reads; payload I/O and published bytes stay
unchanged. DCP metadata is still decoded on every rank, and the core and
connector still retain global storage indexes. HDFS retains its existing
selective download and fetched-file validation scope.
When ranks use different rank-local checkpoint copies, complete preflight
covers the coordinator's copy and each other rank's read slots. Unread slots
in another rank's private copy are not inspected there.

All three formats support empty checkpoints, extra-state-only checkpoints,
and model checkpoints with or without optimizer or extra state. Pass the keys
you want to restore to `load`. Optimizer state needs the accompanying model to
establish parameter names. With `load_common_state_only=True`, `load` reads
only rank state and adds `extra_state` to the caller's dict if the checkpoint
contains it. A declared rank-state file that is missing still causes an error.
All ranks must use the same FSDP2 save format and agree on whether an HF save
exports weights only or full state. All three formats require the same ordered
component list on every rank during load and before staging a save.

Coordinated saves and loads compare the live world size, ordered component
names, rank-state keys, and built-in format options, including FSDP2 dispatch
and whether a custom data accessor is supplied.
Saves also compare the resolved target and each component's ordered tensor
schema (names, aliases, global and logical shapes, dtype, item size, mesh and
placements) before opening the checkpoint transaction. Loads compare the
requested state and can read rank-local copies at different paths.

Each rank hashes its canonical description with SHA-256. Preparation,
broadcast of rank 0's 64-bit digest, and comparison take 66 votes regardless
of tensor count or world size. The low-level save includes the schema in
its existing digest. The schema and canonical JSON are released before the
digest votes; debug logging retains only diagnostic text. Load admission
reuses each validated manifest layout once and releases the manifest before
payload copying. FSDP2 checks the request before extracting optimizer
state, so disagreement on the target, components or format leaves a fresh
optimizer at its initial step. For coordinated saves with model or optimizer
components, FSDP2 then checks the extracted tensor schema in a second digest.
On disagreement, ranks report the compared fields and log their own
description at debug level.

The FSDP2 adapter rejects
optimizer parameter and field names that produce the same flattened checkpoint
key. The exception includes both source paths.

Agreement does not write any files. Loads can read from a read-only checkpoint
and parent. Independent jobs can load the same checkpoint or checkpoints in
the same parent concurrently. Independent saves to different targets in one
parent do not share agreement state; each still needs a writable location for
its own checkpoint transaction.

### HDFS checkpoints

Add `--extra hdfs` to the project's usual `uv sync --locked` command on
each training host, or install `hdfs-native>=0.15.1,<0.16` in its existing environment. Supply the NameNode RPC address or a
nameservice configured for the client in `HADOOP_CONF_DIR`. Pass the URI as a
string so its scheme and authority are preserved.

```python
run = "hdfs://nameservice1/checkpoints/run"
FSDP2Checkpointer.save(run, checkpoint_state, global_steps=100)
FSDP2Checkpointer.load(run, checkpoint_state)  # latest published step
FSDP2Checkpointer.load(run + "/global_step_100", checkpoint_state)
```

The three checkpoint formats use synchronous transfer. On save, GDCP first
creates the checkpoint in a private POSIX staging directory. Single-host jobs
use the system temporary directory by default. For multi-host jobs set
`GDCP_HDFS_STAGING_DIR` to a writable POSIX directory shared by all saving
ranks. Allow space for the complete checkpoint there. Rank zero streams the
finished files to HDFS. HDFS saves require one writer per payload file. Multiple
ranks may save separate files in the same checkpoint. A layout that assigns
one file to several writing ranks fails before payload I/O, including HF shards
that span writers. Reducing the HF shard size does not split a sharded tensor
by rank. Use the per-rank safetensors or DCP format for these saves.
Existing shared-file checkpoints remain readable. During restore, each rank reads the metadata and downloads
only the whole payload files in its GDTensor load plan into a private temporary
directory. Model-only loads skip optimizer payloads. An extra-state-only load
reads its declared rank file (or the saved rank-zero fallback) without downloading
tensor shards. Temporary space depends on the selected files. Shared files can
be needed by several ranks, and a single-file HF model may be needed in full
by every rank. An HDFS load only needs read access remotely.

New GDCP HF revisions on HDFS include a small safetensors header catalog. Readers
check downloaded files against it before copying tensors. For earlier revisions,
readers obtain the headers from the remote shards and download only the required
payload files. The HF file layout and public save/load signatures are unchanged.

Each checkpoint directory contains immutable `.gdcp-revision-…` directories
and a small `.gdcp-current` file naming the published revision. A single HDFS
rename publishes the pointer after all payload files have closed. Readers pin
that revision for the entire load. Published revisions are retained on
same-path overwrites so active readers can finish. An interruption can also
leave an unpublished revision. Retire whole checkpoint directories according
to the training job's retention policy after readers finish. The selected
revision contains the usual safetensors, DCP or HF directory layout; the HDFS
URI loader expects this GDCP publication structure. For manifest-based
formats `gdcp.inspect` fetches the manifest and its referenced root `objects.json`.

Weights-only HF saves apply `fp32` or `bf16` conversion to floating-point tensors.
Integer and boolean buffers round-trip bit for bit into targets of the same dtype.
This includes `uint16`, `uint32`, and `uint64` buffers and `int16` buffers sharded
with `Shard(0)`.
See [GDCP v2 formats](GDCP-V2.md) for `save_hf` and `load_hf` options.

GDCP writes `gdcp_manifest.json` as the checkpoint commit marker for per-rank
safetensors and DCP after every rank commits its components and extra-state
files. Per-rank safetensors component directories also have their own
`.gdtensor_committed` files. HF uses a root `.gdtensor_committed` file as its
checkpoint commit marker. A load with both regular root marker files fails
format detection. Saves reserve both root marker names and reject a foreign
entry at either name before publication.

Every save is built in `.NAME.gdcp-stage` beside the resolved real target.
A symlink to a directory keeps its original link text and inode; dangling links
and links to files are errors. The filesystem root and mount-point targets
(including Linux bind mounts) are rejected before payload writes. Pass a
subdirectory of the mount. Rank 0 checks that target and staging parent share a
device, performs recovery and checks collisions inside the collective initialize
step; every rank must pass that step before writing payload.

Ownership comes from the GDCP manifest and its checkpoint objects (component
files and exact rank-state files), native HF index/recorded shard names, or native DCP metadata,
plus the format's fixed metadata/configuration names. Arbitrary filename patterns
never establish ownership. With no recognizable checkpoint, every existing entry
is foreign. Foreign files, directories (including nested checkpoints) and symlinks
are carried to the same relative names with their original inodes and contents.
This includes foreign descendants of checkpoint component directories. Preflight
rejects an existing foreign name that conflicts with a planned checkpoint file or
directory before any payload write. Old owned files that the new
checkpoint omits disappear on success. Legacy HF exports that did not record rank
state cannot establish ownership of those files: they are preserved as foreign,
and an attempt to rewrite their names is rejected. New HF completion markers
record the exact rank-state mapping.

Save preflight and recovery read native DCP `.metadata` as data without invoking
pickle constructors or importing modules named by the file. Unreadable,
unsupported, or malformed native metadata, including a truncated pickle frame,
establishes no ownership, so every entry in that candidate checkpoint is foreign.
Recovery leaves a backup in place when that metadata is needed to verify it.
`inspect` reads the manifest and its referenced JSON metadata. Native DCP loads also decode `.metadata`
as data. They can use pickle
for non-tensor objects after collective validation of metadata and tensor
records. Manifest-backed DCP loads use pickle for component metadata. Only load
DCP checkpoints you trust.

The old checkpoint receives no payload writes. After every rank completes the
new generation, rank 0 syncs its directories and rescans the old target against
the entries it identified as owned at preflight. A foreign name that now
conflicts with the new checkpoint aborts publication and leaves the old target
intact. Rank 0 updates and syncs `.gdcp_transaction` with the directory and entry
device and inode identities, then moves the foreign entries into the stage by
rename and publishes. Foreign directories move as whole trees. Linux filesystems
supporting `renameat2(RENAME_EXCHANGE)` atomically exchange complete checkpoint
directories; otherwise GDCP uses old-to-backup, then stage-to-target renames.
Publication is followed by parent-directory fsync and a collective success vote.
Before accepted success, a caught failure or `BaseException` (including
`KeyboardInterrupt` and `SystemExit`) rolls back and restores the foreign entries;
interrupts propagate after cleanup. If a carried entry's original name has been
recreated, rollback leaves the replacement in the old target and the carried entry
in the stage. It logs the retained stage and the blocked name, and the original
interrupt still propagates. A failed first save leaves the target absent, or leaves
its original foreign entries intact when the directory already existed. An
overwrite needs space for old and new generations together.

An entry created in the old directory between the final publication scan and
the exchange (or the old-to-backup rename on the portable path) stays with the
old directory through publication. Entries created while the scan is in progress
can also be missed if their directory was already enumerated. After acceptance,
cleanup scans the old sibling and moves the entry to the new target when an
exclusive rename is available and the name is free and unreserved. Reservations
include format-specific names such as `model.safetensors.index.json` for an HF
single-file save, where an index would take precedence during load. A collision,
reserved name, or failed move leaves the entry in the sibling and logs a warning
naming the sibling and entry. The save returns success with the new checkpoint.

Cleanup renames each deletion candidate into a private workspace in the stage
sibling and verifies its identity there before deleting it. Cleanup recreates
the stage sibling for this purpose after the stage has been published. A captured
replacement goes back to its original name if available. If that name has been
recreated, both entries are retained and the warning identifies the temporary
path. Directory removal
requires an empty directory, so arrivals during deletion can also leave the
obsolete sibling in place with a warning. The published journal stays until the
sibling is removed. Its cleanup uses the identity recorded when the journal was
written, preserving a foreign replacement at the journal name.

Hard termination has these exact namespace windows:

| Step | Checkpoint and foreign entries |
| --- | --- |
| Stage initialization and payload writes | Target retains old checkpoint and all foreign entries; stage is pending/incomplete. |
| New generation complete, before foreign moves | Target retains old checkpoint and all foreign entries; stage is complete. |
| During foreign moves, before exchange/first portable rename | Old checkpoint remains complete at target. Each entry recorded by the final scan is at its original target name or the same relative name in stage, as recorded in the durable journal. Later arrivals can still be in the target. |
| After Linux exchange | Target contains the complete new checkpoint and the carried entries. Stage contains the old checkpoint and any arrivals missed by the final scan. |
| Portable old-to-backup, before stage-to-target | Target is absent. Backup contains the complete old checkpoint and any arrivals missed by the final scan. Stage contains the complete new checkpoint and the carried entries. |
| After stage-to-target, before acceptance | Target contains the complete new checkpoint and the carried entries. Backup contains the old checkpoint and any arrivals missed by the final scan. |
| Accepted cleanup | Uncontested late entries move to the new target. An interrupted or blocked cleanup can retain the obsolete sibling and a claim in the stage sibling. After successful obsolete-generation cleanup, the journal is claimed in the stage sibling and removed. |

A first save has no old-generation rename: before stage-to-target the target is
absent; afterwards it contains the new checkpoint. Recovery does not infer a
complete generation from payload filename patterns, and reads metadata/stat sizes
rather than scanning tensor bytes.

At the next save, recovery follows these rules, assuming **no other save to this
path is running**. Concurrent saves and loads during overwrite remain unsupported.

| Target / stage / backup | Next save |
| --- | --- |
| No reserved siblings | Proceed; remove a leftover published journal only after verifying the target is complete, its new-generation identity matches and all recorded foreign entries are there. |
| Target present, backup present | Refuse and describe all three paths. Never automatically delete a backup. |
| Target absent, complete backup present | Rename backup back to target and log a warning, then apply the stage rules. This restores the old checkpoint; a valid stage journal restores its foreign entries too. |
| Target absent, incomplete/unrecognized backup | Refuse; retain everything for inspection. |
| Empty stage while a journal exists at target | Validate the published generation and its journal first. Keep the stage for inspection if it identifies the old directory left by exchange. Otherwise remove the empty cleanup stage and the verified journal. |
| Nonempty stage without its own journal while a journal exists at target | Retain the stage and refuse recovery because it may be the old generation. |
| Empty stage, or only the initializing pending-marker temporary file | Remove the provably unpublished initialization with a warning and proceed. |
| Pending stage without a journal (legacy attempt) | Remove with a warning and proceed. Legacy pending stages could only contain unpublished checkpoint output. |
| Valid journal, target still has its recorded pre-save identity, stage pending or provably incomplete | Return each moved foreign entry to target, remove stage with a warning, then proceed. A journal created before the pending marker is also recoverable. |
| Stage looks complete without pending marker | Retain and refuse. A valid journal first returns any carried foreign entries to the verified old target; checkpoint payload files are left untouched. |
| Stage without pending marker/provenance, mismatched identity, symlink sibling, or invalid journal | Refuse; inspect the states named in the error. |

A complete stage is retained even if it might be the desired new generation.
Inspect target/stage/backup, restore the desired complete generation and its
foreign entries, then remove only verified obsolete siblings before retrying.
The portable absent-target window restores a complete backup automatically but
still refuses a complete stage after returning foreign entries. After exchange,
a retained old stage is refused; after portable publication, a retained backup is
refused. Recoverable cleanup failures log a warning and return success with the
new checkpoint complete. If an error escapes transaction cleanup after acceptance,
every rank reports a cleanup failure and the new checkpoint is already committed.
An interrupt during cleanup also leaves the accepted new generation. If staging
holds a claim that could not be restored or a hard termination leaves it in
place, inspect the stage before removing it and retrying.
Process death, failed coordination, power/device loss,
or a filesystem that refuses rollback cannot promise a collective error return or
restoration at the original pathname. Data and directory fsyncs retain their
existing durability assumptions.

Each component has one `__{rank}_0.safetensors` file per nonempty storage
rank. Replicated buffers and optimizer steps are stored once. Zero-size
tensors are described in the manifest and need no payload slot. Scalars use
physical shape `[1]` because GDTensor requires nonempty shape metadata. The
root `objects.json` records their logical shape as `[]`. The manifest's
`storage_view` records each component's tensor table, storage meshes, file
paths and ordered slots. See the [manifest schema](../gdcp/schema/gdcp_manifest.schema.json).

Rank zero writes `objects.json` before publishing the manifest. It records
component objects, framework, world size, global step, rank-state inventory,
logical shapes and payload file sizes. JSON tags preserve container types. Extra state is stored with `torch.save`
in `extra_state/extra_state_rank_{rank}.pt` and loaded with pickle enabled;
only load trusted checkpoints. GDCP writes each rank's snapshot of its rank
state and checks the rank configuration, component sequence, and key sets
between save phases using coordinator votes alone.
A detected change returns the same error on every rank, even if a callback
restores the original value. GDCP also checks that every declared file exists
before publication. A failed check preserves any previous checkpoint.
If different names resolve to the same directory on the checkpoint filesystem,
the save fails on every rank before any tensor or rank-state payload is written.
The GDCP root `objects.json` or HF completion marker lists the files saved for each key.
A missing declared file fails the load on every rank. When loading with a
larger world size, only ranks outside the saved world warn and load rank 0's
file. Values inside that fallback object are not resharded.

Before writing into the target model, optimizer, or caller's checkpoint dict,
all ranks must pass validation of the requested tensor keys, shapes, dtypes,
recorded tied-parameter aliases, optimizer objects and group membership, storage
metadata, and requested rank state. A failed validation leaves those targets
unchanged. Missing and unexpected keys in requested components are errors.
Unrequested components in a full checkpoint are allowed. HF loads use the
optimizer tensor inventory in `optimizer.json` to distinguish optimizer slots
from model weights, even when a model key starts with `optimizer.`. For older
full-state HF checkpoints without this inventory, GDCP matches requested keys
and aliases first. It classifies the remaining tensors using the saved parameter
groups and the `optimizer.state.<fqn>.<field>` layout. A model-only load skips
these optimizer slots and still rejects unexpected model keys such as
`optimizer.bias`. An optimizer-only load skips tensors identified as model
weights. Generic legacy optimizer sidecars without parameter groups use the
`optimizer.` prefix for unmatched keys.
Optimizer restoration precedes model restoration.

Any `torch.optim.Optimizer` is accepted when each parameter's state is a flat
mapping from field names to tensors or `bool`, `int`, `float`, `str`, and `None`.
Nested state is rejected with its checkpoint key. The GDCP v1 tests cover SGD
with and without momentum, Adam, AdamW with AMSGrad, Adagrad, RMSprop, and a
custom optimizer with additional tensor and scalar fields.

Saving a fresh optimizer preserves its empty state. A versioned optimizer
schema records the class, exact field names, tensor shapes and dtypes, and each
field's layout relative to its parameter. Restoring creates slots only for
parameters with saved state, without calling `step()` or changing gradients.
Parameter-shaped, reshape, projected-dimension and replicated recipes follow
the new parameter layout. Independent layouts preserve their saved mesh topology
and map checkpoint-local coordinates into a new group of the same size. To
change their topology or world size, supply a destination state DTensor.
An initialized destination field always supplies its own
requested layout. Checkpoints written before this schema remain readable using
the legacy AdamW buffer construction.

A different optimizer class is accepted only when state field sets and group
option keys match exactly. Otherwise validation names both classes and fails
before modifying state. Native PyTorch DCP does not record an optimizer class;
its field inventory and group options supply the compatibility checks. Native
SGD and Adam optimizer directories are supported.

Optimizer groups are matched by their model parameter names. The target may
reorder groups or parameters within a group. Load restores the saved group
options and order, and fills each group's `param_names` with the corresponding
fully qualified model names in `params` order. This also applies to unnamed
optimizers, and a subsequent save records the restored names. Optimizer fields
follow their recorded layouts. Per-rank safetensors, DCP, and HF report
incompatible or ambiguous groups before checking requested tensor keys or
reading tensor and extra-state payloads. For Torch-written native DCP, GDCP
decodes membership with a restricted loader. Every rank must pass the group and
tensor inventory checks, then validate the backing tensor records with a
restricted loader, before GDCP reads scalar optimizer state or separately
stored group options.

Tensor payloads are streamed into the target. An I/O error during those reads
can leave tensors partially updated, and copied bytes are retained if a
framework load hook fails during installation.

The facade preserves the reference checkpointer's parameter names, order, and
defaults. `io_metrics_on` and `barrier_rpc_tag_suffix` are ignored. Nondefault
unsupported options and unknown keywords raise `NotImplementedError` naming
the option. The reference's metrics default depends on its environment; GDCP
uses the plan's `False`.

The neutral `gdcp.state`, `policy`, `desc`, `backend`, and `core` modules import
no torch. Applications can provide their own components/accessors, storage
policy, backend, and connector coordinator. The default backend delegates
formats and byte I/O to `gdtensor_conn`. V1's checkpoint metadata and commit
operations use POSIX paths; remote checkpoint metadata is future work.

Core selects a default save policy or a default save or load backend only when
the corresponding option is `None`. An exception during option preparation
returns an error on every rank.

The test runner is `scripts/gdcp_h20_pytest.sh`. Use it inside the CPU-only
`iobench-gdcp-v1` container after synchronizing the local source. The H20
environment and exact verification commands are recorded in the task report.

## Known limitations

- Optimizer state must be flat. `Partial` placements, meshes with more than
  three axes, invalid dimensions, meta tensors and unsupported dtypes are
  rejected before payload writes. When an independent optimizer mesh changes
  topology or world size, a destination DTensor must specify the new layout.
- The process group or coordinator must supply unique rank IDs, including
  rank 0. GDCP agrees on world size but does not census rank IDs.
- Concurrent writers to the checkpoint target during a save are unsupported. If
  a second process creates, replaces, or swaps an entry in the target or its
  obsolete sibling during publication or cleanup, that entry can be lost or
  the checkpoint can become unreadable.
- GDCP compares reserved checkpoint file names case-sensitively. On a
  case-insensitive filesystem, a foreign file whose name differs only in case
  from a GDCP marker can make the checkpoint unloadable.
- If another process truncates a payload file while it is memory-mapped for a
  native DCP read, the reading process can terminate.
- A legacy HF-layout checkpoint without an optimizer tensor inventory can fail
  a model-only restore if its optimizer sidecar lists parameter IDs as integers
  and the checkpoint contains optimizer tensors. The neutral HF loader can
  restore model and optimizer together when both tensor inventories match.
  FSDP2 requires named optimizer groups. For that path, use a reader that can
  restore the original checkpoint and re-save it with the current version.
- Without an optimizer tensor inventory, the HF loader can classify an
  unmatched model tensor named `optimizer.state.<parameter name>.<field>` as
  optimizer state if the legacy sidecar lists that parameter by name. The
  loader matches requested model keys and aliases before applying this rule.
- The native DCP reader does not support lazily negated tensors whose serialized
  byte order differs from the host's. Such a load can terminate the process.
  PyTorch's own DCP reader handles the byte-order conversion.
- Save agreement is checked at phase boundaries and at selected accessor hooks.
  A rank's rank-state keys or world size can change and change back between two
  tensor reads without detection if neither check observes the change.
