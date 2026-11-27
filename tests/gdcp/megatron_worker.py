"""Multi-rank Megatron checkpoint workers for Gloo and CUDA/NCCL."""

import os
import sys
from pathlib import Path
from importlib import import_module
from itertools import product
from typing import Any
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.distributed.distributed_c10d import (
    destroy_process_group,
    get_rank,
    get_world_size,
    init_process_group,
    new_group,
)
from torch import nn

from gdcp import MegatronCheckpointer


def rank_group(rows, rank):
    mine = None
    for members in rows:
        group = new_group(members)
        if rank in members:
            mine = group
    assert mine is not None
    return mine


def parallel_groups(tp):
    dp = get_world_size() // tp
    rank = get_rank()
    groups = {}
    for axis, rows in (
        ("tp", [list(range(d, tp * dp, dp)) for d in range(dp)]),
        ("dp", [list(range(t * dp, (t + 1) * dp)) for t in range(tp)]),
    ):
        groups[axis] = rank_group(rows, rank)
    return SimpleNamespace(**groups)


class VocabParallelEmbedding(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = weight


class DDP(nn.Module):
    def __init__(self, module, pg_collection):
        super().__init__()
        self.module = module
        self.pg_collection = pg_collection
        self.ddp_config = SimpleNamespace()
        self.synced = False
        self.sync_reset = False

    def start_param_sync(self, *, force_sync):
        assert force_sync
        self.synced = True

    def reset_param_sync_dispatch_state(self):
        assert self.synced
        self.sync_reset = True


def values(shape, offset):
    return (torch.arange(torch.Size(shape).numel()).reshape(shape) + offset) / 8


def tp_local(tensor, dim, stride, tp, rank):
    if dim is None:
        return tensor.clone()
    return torch.cat(
        [part.chunk(tp, dim)[rank] for part in tensor.chunk(stride, dim)], dim
    )


def model(groups, offset):
    tp = get_world_size(groups.tp)
    rank = get_rank(groups.tp)

    def parameter(shape, dim=None, stride=1, dtype=torch.float32, frozen=False):
        local = tp_local(values(shape, offset), dim, stride, tp, rank)
        result = nn.Parameter(local.to(dtype), requires_grad=not frozen)
        if dim is not None:
            setattr(result, "tensor_model_parallel", True)
            setattr(result, "partition_dim", dim)
            setattr(
                result, "partition_stride", 1
            )  # SwiGLU must infer the stride from config.
        return result

    inner: Any = nn.Module()
    mlp: Any = nn.Module()
    setattr(mlp, "config", SimpleNamespace(gated_linear_unit=True))
    fc1: Any = nn.Module()
    fc1.weight = parameter((16, 3), 0, 2, torch.bfloat16)
    fc1.bias = parameter((16,), 0, 2)
    mlp.linear_fc1 = fc1
    inner.mlp = mlp
    inner.row = parameter((3, 8), 1)
    inner.norm = parameter((1,))
    inner.scalar = parameter(())
    inner.frozen = parameter((2,), frozen=True)
    attention: Any = nn.Module()
    setattr(attention, "config", SimpleNamespace(num_query_groups=4))
    qkv: Any = nn.Module()
    qkv.weight = parameter((16, 2), 0)
    attention.linear_qkv = qkv
    inner.attn = attention
    inner.embedding = VocabParallelEmbedding(parameter((8, 2), 0))
    inner.tied = nn.Module()
    inner.tied.weight = inner.embedding.weight
    inner.register_buffer("counter", torch.tensor(offset))
    return DDP(inner, groups)


class GradScaler:
    def __init__(self, scale):
        self.scale = torch.tensor([scale], dtype=torch.float32)

    def state_dict(self):
        return {"scale": self.scale}

    def load_state_dict(self, state):
        assert isinstance(state["scale"], torch.Tensor)
        assert state["scale"].shape == (1,)
        self.scale.copy_(state["scale"])


def _fake_group(owner, index, parameters, shards, dp, rank, alias_fp32):
    params = []
    for parameter in parameters:
        # Shift flat shard boundaries away from canonical row boundaries.
        n = parameter.numel()
        start = max(0, (n + 1) * rank // dp - 1)
        end = max(0, (n + 1) * (rank + 1) // dp - 1)
        owner.model_param_gbuf_map[parameter] = (0, torch.float32, 0)
        if start == end:
            continue
        master = parameter.detach().view(-1)[start:end].float()
        if parameter.dtype == torch.bfloat16:
            master.add_(0.03125)
        elif not alias_fp32:
            master = master.clone()
        shards[parameter] = {"param": SimpleNamespace(start=start, end=end)}
        owner.model_param_group_index_map[parameter] = (index, len(params))
        params.append(master)
    return params


def _initialize_fake_slots(optimizer):
    for group in optimizer.param_groups:
        for master in group["params"]:
            optimizer.state[master] = {
                "step": torch.tensor(7.0, dtype=torch.float32),
                "exp_avg": master + 1,
                "exp_avg_sq": master + 2,
                **({"max_exp_avg_sq": master + 3} if group["amsgrad"] else {}),
            }


class DistributedOptimizer:
    def __init__(self, param_groups, group, *, initialized, lr, alias_fp32=True):
        self.data_parallel_group = self.data_parallel_group_gloo = group
        self.grad_scaler = GradScaler(16.0 if lr == 0.01 else 2.0)
        self.model_param_gbuf_map = {}
        self.model_param_group_index_map = {}
        shards, groups = {}, []
        dp, rank = get_world_size(group), get_rank(group)
        for index, (parameters, options) in enumerate(param_groups):
            params = _fake_group(self, index, parameters, shards, dp, rank, alias_fp32)
            groups.append({"params": params, "lr": lr, **options})
        self.gbuf_ranges = [{torch.float32: [{"param_map": shards}]}]
        self.optimizer = torch.optim.AdamW(groups, amsgrad=True)
        if initialized:
            _initialize_fake_slots(self.optimizer)

    def _get_main_param_and_optimizer_states(self, parameter):
        group, idx = self.model_param_group_index_map[parameter]
        master = self.optimizer.param_groups[group]["params"][idx]
        return {"param": master, **self.optimizer.state.get(master, {})}

    def _set_main_param_and_optimizer_states(self, parameter, tensors):
        fields = self._get_main_param_and_optimizer_states(parameter)
        fields.pop("step", None)
        for key, tensor in fields.items():
            tensor.copy_(tensors[key])


def optimizer(model, initialized, lr, *, alias_fp32=True):
    params = [p for p in model.module.parameters() if p.requires_grad]
    return SimpleNamespace(
        chained_optimizers=[
            DistributedOptimizer(
                [(group, {})],
                model.pg_collection.dp,
                initialized=initialized,
                lr=lr,
                alias_fp32=alias_fp32,
            )
            for group in (params[::2], params[1::2])
        ]
    )


def run_matrix(root, groups):
    for fmt, initialized in product(("safetensors", "dcp", "hf"), (True, False)):
        path = root / f"{fmt}-{initialized}"
        source = model(groups[2], 0)
        MegatronCheckpointer.save(
            path,
            {
                "model": [source],
                "optimizer": optimizer(source, initialized, 0.01),
                "extra_state": {"rank": get_rank()},
            },
            checkpoint_format=fmt,
        )
        assert source.synced and source.sync_reset
        for tp in (2, 1, 4):
            _check_matrix_target(path, groups[tp], tp, initialized)


def _check_matrix_target(path, groups, tp, initialized):
    target = model(groups, 16)
    opt = optimizer(target, not initialized or tp == 1, 0.2)
    slots = [
        {master: dict(state) for master, state in child.optimizer.state.items()}
        for child in opt.chained_optimizers
    ]
    refs = dict(target.module.named_parameters())
    pointers = {key: tensor.data_ptr() for key, tensor in refs.items()}
    state = {"model": target, "optimizer": opt, "extra_state": None}
    MegatronCheckpointer.load(path, state)
    assert state["extra_state"] == {"rank": get_rank()}
    expected = model(groups, 0)
    expected_optimizer = optimizer(expected, initialized, 0.01)
    for name, param in refs.items():
        assert param.data_ptr() == pointers[name]
        torch.testing.assert_close(
            param,
            dict(expected.module.named_parameters())[name],
            atol=0,
            rtol=0,
        )
    for child, expected_child, original_slots in zip(
        opt.chained_optimizers,
        expected_optimizer.chained_optimizers,
        slots,
        strict=True,
    ):
        _check_fake_child(child, expected_child, original_slots, initialized)


def _check_fake_child(child, expected_child, original_slots, initialized):
    slots = original_slots if initialized else {}
    for master, fields in slots.items():
        for key, tensor in fields.items():
            assert child.optimizer.state[master][key] is tensor
    assert child.optimizer.param_groups[0]["lr"] == 0.01
    torch.testing.assert_close(
        child.grad_scaler.scale, expected_child.grad_scaler.scale
    )
    assert child.grad_scaler.scale.shape == (1,)
    assert (
        child.optimizer.state_dict()["state"].keys()
        == expected_child.optimizer.state_dict()["state"].keys()
    )
    for given, wanted in zip(
        child.optimizer.param_groups[0]["params"],
        expected_child.optimizer.param_groups[0]["params"],
        strict=True,
    ):
        torch.testing.assert_close(given, wanted, atol=0, rtol=0)
        if initialized:
            torch.testing.assert_close(
                child.optimizer.state[given],
                expected_child.optimizer.state[wanted],
                atol=0,
                rtol=0,
            )


def _corrupt_moments(optimizer):
    for child in optimizer.chained_optimizers:
        entry = next(
            (entry for param, entry in child.optimizer.state.items() if param.numel()),
            None,
        )
        if entry is not None:
            entry["exp_avg"] = torch.empty(0)


def _local_optimizer_fields(optimizer, parameter):
    return next(
        (
            child._get_main_param_and_optimizer_states(parameter)
            for child in optimizer.chained_optimizers
            if parameter in child.model_param_group_index_map
        ),
        None,
    )


def run_rejections(root, groups):
    rank = get_rank()
    source = model(groups[2], 0)
    source.module.counter.add_(rank)
    with pytest.raises(ValueError, match="model replica"):
        MegatronCheckpointer.save(root / "buffer", {"model": source})
    MegatronCheckpointer.save(
        root / "allowed", {"model": source}, allow_divergent_model_replicas=True
    )
    source.module.counter.zero_()
    if rank == 0:
        source.module.row.detach().add_(1)
    with pytest.raises(ValueError, match="model replica"):
        MegatronCheckpointer.save(root / "tp-model", {"model": source})
    if rank == 0:
        source.module.row.detach().sub_(1)
    opt = optimizer(source, True, 0.01)
    if rank == 0:
        _corrupt_moments(opt)
    with pytest.raises((RuntimeError, ValueError), match="optimizer"):
        MegatronCheckpointer.save(
            root / "local-error", {"model": source, "optimizer": opt}
        )
    opt = optimizer(source, True, 0.01)
    if rank == 1:
        fields = _local_optimizer_fields(opt, source.module.norm)
        if fields is not None:
            fields["exp_avg"].add_(1)
    with pytest.raises(ValueError, match="optimizer replica"):
        MegatronCheckpointer.save(
            root / "tp-optimizer",
            {"model": source, "optimizer": opt},
            allow_divergent_model_replicas=True,
        )
    source = model(groups[4], 0)
    for count in (2, 6):
        source.module.attn.config.num_query_groups = count
        with pytest.raises(NotImplementedError, match=f"num_query_groups={count}"):
            MegatronCheckpointer.save(root / "gqa", {"model": source})


def run_foreign_and_vocab(root, groups):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from gdcp import FSDP2Checkpointer

    mesh = init_device_mesh("cpu", (get_world_size(),))
    plain = nn.Linear(2, 2)
    with torch.no_grad():
        for parameter in plain.parameters():
            parameter.zero_()
    foreign = fully_shard(plain, mesh=mesh)
    target = nn.Linear(2, 2)
    setattr(target, "pg_collection", groups[1])
    for fmt in ("safetensors", "dcp", "hf"):
        path = root / f"fsdp2-{fmt}"
        FSDP2Checkpointer.save(path, {"model": foreign}, checkpoint_format=fmt)
        with pytest.raises(
            (RuntimeError, ValueError),
            match="Megatron model schema|objects key mismatch",
        ):
            MegatronCheckpointer.load(path, {"model": target})

        source = model(groups[2], 0)
        path = root / f"vocab-{fmt}"
        MegatronCheckpointer.save(path, {"model": source}, checkpoint_format=fmt)
        destination = model(groups[4], 16)
        weight = nn.Parameter(torch.zeros((3, 2)))
        setattr(weight, "tensor_model_parallel", True)
        destination.module.embedding.weight = destination.module.tied.weight = weight
        with pytest.raises(ValueError, match="padded vocabulary size changed"):
            MegatronCheckpointer.load(path, {"model": destination})


def run_two_rank_regressions(root, groups):
    from gdcp import _hdfs
    from gdcp.adapters import _torch_runtime as runtime, megatron

    rank = get_rank()
    source = model(groups, 0)
    checkpoint = root / "model-only"
    MegatronCheckpointer.save(checkpoint, {"model": source})
    if rank == 0:
        error, message = NotImplementedError, "cp_size"
    else:
        error, message = RuntimeError, "another rank failed during state preparation"
    with pytest.raises(error, match=message):
        MegatronCheckpointer.load(
            checkpoint, {"model": model(groups, 8)}, cp_size=2 if rank == 0 else 1
        )

    def require_client():
        if rank == 0:
            raise ImportError("missing rank-local HDFS client")

    error = ImportError if rank == 0 else RuntimeError
    message = (
        "rank-local HDFS client"
        if rank == 0
        else "another rank failed during state preparation"
    )
    with (
        patch.object(_hdfs, "require_client", require_client),
        pytest.raises(error, match=message),
    ):
        MegatronCheckpointer.save("hdfs://example/unused", {"model": source})

    dense = DDP(nn.Linear(2, 2), groups)
    opt = DistributedOptimizer(
        [(list(dense.parameters()), {})], groups.dp, initialized=True, lr=0.01
    )
    ctx = runtime._context()
    state = megatron.MegatronAdapter().describe({"model": dense, "optimizer": opt}, ctx)
    with (
        patch.object(megatron, "gather", side_effect=AssertionError("replica gather")),
        patch.object(
            megatron, "owned_digest", side_effect=AssertionError("replica digest")
        ),
    ):
        megatron._verify_replicas(state.components, ctx, "optimizer")

    opt = optimizer(source, True, 0.01, alias_fp32=False)
    for child in opt.chained_optimizers:
        if rank == 0 and source.module.row in child.model_param_group_index_map:
            master = child._get_main_param_and_optimizer_states(source.module.row)[
                "param"
            ]
            master[0] = -0.0  # The model contains +0.0 in the same position.
    checkpoint = root / "inconsistent-master"
    MegatronCheckpointer.save(checkpoint, {"model": source, "optimizer": opt})

    target = model(groups, 8)
    opt = optimizer(target, True, 0.2)
    before = [
        {
            "state": {
                key: {field: tensor.clone() for field, tensor in entry.items()}
                for key, entry in child.optimizer.state_dict()["state"].items()
            },
            "param_groups": child.optimizer.state_dict()["param_groups"],
        }
        for child in opt.chained_optimizers
    ]
    low_precision_param = target.module.mlp.linear_fc1.weight
    master = next(
        child._get_main_param_and_optimizer_states(low_precision_param)["param"]
        for child in opt.chained_optimizers
        if low_precision_param in child.model_param_group_index_map
    )
    master_before = master.clone()
    row_pointer = target.module.row.data_ptr()
    error = ValueError if rank == 0 else RuntimeError
    message = (
        "row: checkpoint FP32 model and optimizer main_param disagree"
        if rank == 0
        else "FP32 main_param validation"
    )
    with pytest.raises(error, match=message):
        MegatronCheckpointer.load(checkpoint, {"model": target, "optimizer": opt})
    assert target.module.row.data_ptr() == row_pointer
    assert not torch.signbit(target.module.row[0, 0])
    torch.testing.assert_close(
        target.module.state_dict(), source.module.state_dict(), atol=0, rtol=0
    )
    for child, expected in zip(opt.chained_optimizers, before, strict=True):
        torch.testing.assert_close(
            child.optimizer.state_dict(), expected, atol=0, rtol=0
        )
        assert child.grad_scaler.scale.item() == 2.0
    torch.testing.assert_close(master, master_before, atol=0, rtol=0)

    opt = _multi_group(source)
    checkpoint = root / "group-order"
    MegatronCheckpointer.save(checkpoint, {"model": source, "optimizer": opt})
    target = model(groups, 8)
    reordered = _multi_group(target, reverse=True)
    if rank == 0:
        assert all(
            not child.optimizer.param_groups[1]["params"]
            for child in reordered.chained_optimizers
        )
    default_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        MegatronCheckpointer.load(checkpoint, {"model": target, "optimizer": reordered})
    finally:
        torch.set_default_dtype(default_dtype)
    for saved_child, loaded_child in zip(
        opt.chained_optimizers, reordered.chained_optimizers, strict=True
    ):
        _check_reordered_groups(saved_child, loaded_child)


def _multi_group(wrapper, *, reverse=False):
    model = wrapper.module
    children = []
    for index, parameters in enumerate(
        ((model.norm, model.row), (model.scalar, model.mlp.linear_fc1.weight))
    ):
        groups_to_build = [
            (
                [parameters[0]],
                {"lr": 0.01 + 0.1 * index, "amsgrad": True, "fused": True},
            ),
            (
                [parameters[1]],
                {"lr": 0.02 + 0.1 * index, "amsgrad": False, "fused": False},
            ),
        ]
        if reverse:
            groups_to_build = [
                (
                    params,
                    {"amsgrad": not opts["amsgrad"], "fused": not opts["fused"]},
                )
                for params, opts in reversed(groups_to_build)
            ]
        children.append(
            DistributedOptimizer(
                groups_to_build,
                wrapper.pg_collection.dp,
                initialized=not reverse,
                lr=0.2 if reverse else 0.01,
            )
        )
    return SimpleNamespace(chained_optimizers=children)


def _check_reordered_groups(saved_child, loaded_child):
    for saved, loaded in zip(
        saved_child.optimizer.param_groups,
        reversed(loaded_child.optimizer.param_groups),
        strict=True,
    ):
        torch.testing.assert_close(loaded["lr"], saved["lr"], atol=0, rtol=0)
        assert loaded["amsgrad"] == saved["amsgrad"]
        assert loaded["fused"] == saved["fused"]
        for saved_master, loaded_master in zip(
            saved["params"], loaded["params"], strict=True
        ):
            torch.testing.assert_close(loaded_master, saved_master, atol=0, rtol=0)
            expected = dict(saved_child.optimizer.state[saved_master])
            step_dtype = torch.float32 if saved["fused"] else torch.float64
            expected["step"] = expected["step"].to(step_dtype)
            torch.testing.assert_close(
                loaded_child.optimizer.state[loaded_master],
                expected,
                atol=0,
                rtol=0,
            )


def run_real(root):
    from importlib.metadata import version

    from safetensors.torch import load_file

    from gdcp import hf
    from gdcp.desc import read_manifest

    assert version("megatron-core") == "0.20.1"
    mcore_optimizer = import_module("megatron.core.optimizer")
    DynamicGradScaler = import_module(
        "megatron.core.optimizer.grad_scaler"
    ).DynamicGradScaler
    parallel_state = import_module("megatron.core.parallel_state")
    ddp = import_module("megatron.core.distributed")
    GPTModel = import_module("megatron.core.models.gpt").GPTModel
    get_gpt_layer_local_spec = import_module(
        "megatron.core.models.gpt.gpt_layer_specs"
    ).get_gpt_layer_local_spec
    model_parallel_cuda_manual_seed = import_module(
        "megatron.core.tensor_parallel"
    ).model_parallel_cuda_manual_seed
    TransformerConfig = import_module("megatron.core.transformer").TransformerConfig
    Float16Module = import_module("megatron.core.transformer.module").Float16Module

    device = torch.device("cuda", torch.cuda.current_device())

    def topology(tp):
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=tp, expert_tensor_parallel_size=1
        )
        model_parallel_cuda_manual_seed(425)

    def make(tp, lr, query_groups, *, fp16=False):
        seed = 425 if lr == 0.001 else 913
        torch.manual_seed(seed)
        model_parallel_cuda_manual_seed(seed)
        dtype = torch.float16 if fp16 else torch.bfloat16
        config = TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=8,
            num_query_groups=query_groups,
            tensor_model_parallel_size=tp,
            expert_tensor_parallel_size=1,
            ffn_hidden_size=64,
            hidden_dropout=0,
            attention_dropout=0,
            normalization="RMSNorm",
            gated_linear_unit=True,
            activation_func=torch.nn.functional.silu,
            bias_activation_fusion=False,
            masked_softmax_fusion=False,
            bf16=not fp16,
            fp16=fp16,
            params_dtype=dtype,
        )
        inner = GPTModel(
            config,
            get_gpt_layer_local_spec(normalization="RMSNorm"),
            vocab_size=64,
            max_sequence_length=8,
            share_embeddings_and_output_weights=True,
        ).to(device=device)
        model = ddp.DistributedDataParallel(
            config,
            ddp.DistributedDataParallelConfig(
                use_distributed_optimizer=True, grad_reduce_in_fp32=True
            ),
            Float16Module(config, inner),
        )
        opt = mcore_optimizer.get_megatron_optimizer(
            mcore_optimizer.OptimizerConfig(
                lr=lr,
                bf16=not fp16,
                fp16=fp16,
                params_dtype=dtype,
                use_distributed_optimizer=True,
                clip_grad=0.0,
                loss_scale=None,
                initial_loss_scale=16.0 if lr == 0.001 else 2.0,
                loss_scale_window=2,
            ),
            [model],
            use_gloo_process_groups=False,
        )
        return {"model": model, "optimizer": opt}

    def step(state, *, gather_logits=False):
        model, opt = state["model"], state["optimizer"]
        opt.zero_grad()
        model.zero_grad_buffer()
        tokens = torch.arange(8, device=device).reshape(1, -1)
        mask = torch.ones(8, 8, dtype=torch.bool, device=device).triu(1)[None, None]
        if gather_logits:
            logits = model(tokens, tokens, mask, runtime_gather_output=True)
            loss = torch.nn.functional.cross_entropy(
                logits.float().flatten(0, 1), (tokens + 1).flatten()
            )
        else:
            loss = model(tokens, tokens, mask, labels=(tokens + 1)).mean()
        opt.scale_loss(loss).backward()
        ddp.finalize_model_grads([model])
        assert opt.step()[0]
        return loss.detach()

    def parameters(state):
        return dict(state["model"].module.module.named_parameters())

    def children(state):
        optimizer = state["optimizer"]
        return getattr(optimizer, "chained_optimizers", (optimizer,))

    def main_states(state):
        params = parameters(state)
        return {
            name: {
                key: value.detach().clone()
                for key, value in child._get_main_param_and_optimizer_states(
                    param
                ).items()
            }
            for child in children(state)
            for name, param in params.items()
            if param in child.model_param_group_index_map
        }

    def scaler_states(state, *, fp16):
        if not fp16:
            return []
        scalers = []
        for child in children(state):
            scaler = child.grad_scaler
            assert isinstance(scaler, DynamicGradScaler)
            assert scaler.scale.shape == (1,)
            scalers.append({**scaler.state_dict(), "scale": scaler.scale.clone()})
        return scalers

    def bits(tensor):
        dtype = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[
            tensor.element_size()
        ]
        return tensor.detach().contiguous().view(dtype)

    def snapshot(state, *, fp16):
        return (
            {name: bits(param).clone() for name, param in parameters(state).items()},
            {
                name: {key: bits(tensor) for key, tensor in fields.items()}
                for name, fields in main_states(state).items()
            },
            scaler_states(state, fp16=fp16),
        )

    def load_preserving_buffers(path, target):
        pointers = {key: param.data_ptr() for key, param in parameters(target).items()}
        MegatronCheckpointer.load(path, target)
        assert pointers == {
            key: param.data_ptr() for key, param in parameters(target).items()
        }

    @torch.no_grad()
    def make_fp16_forward_exact(state):
        # Keep one attention/MLP block active so switching TP only adds zero
        # to the row-parallel projections, avoiding FP16 reduction roundoff.
        layer = state["model"].module.module.decoder.layers[0]
        attention, mlp = layer.self_attention, layer.mlp
        for param in attention.linear_qkv.parameters():
            param.chunk(2, dim=0)[1].zero_()
        attention.linear_proj.weight.chunk(2, dim=1)[1].zero_()
        for param in mlp.linear_fc1.parameters():
            gate, value = param.chunk(2, dim=0)
            gate.chunk(2, dim=0)[1].zero_()
            value.chunk(2, dim=0)[1].zero_()
        mlp.linear_fc2.weight.chunk(2, dim=1)[1].zero_()
        state["optimizer"].reload_model_params()

    def check_embedding_shape(path, fmt):
        if get_rank() != 0:
            return
        embedding = "embedding.word_embeddings.weight"
        if fmt == "hf":
            shape = hf.read_headers(path)[embedding]["shape"]
        else:
            tensors = read_manifest(path).components["model"]["tensors"]
            shape = next(
                entry["shape"] for entry in tensors if entry["id"] == embedding
            )
        assert shape == [64, 32]

    def compare_hf(actual, expected, fmt):
        if fmt != "hf" or get_rank() != 0:
            return
        actual_tensors = load_file(actual / "model.safetensors")
        expected_tensors = load_file(expected / "model.safetensors")
        torch.testing.assert_close(
            {key: bits(tensor) for key, tensor in actual_tensors.items()},
            {key: bits(tensor) for key, tensor in expected_tensors.items()},
            atol=0,
            rtol=0,
        )

    def roundtrip_two_gpu(*, fp16):
        modes = ("hf",) if fp16 else ("safetensors", "dcp", "hf")
        checkpoint = root / ("fp16" if fp16 else "bf16")
        paths = {fmt: checkpoint / f"first-{fmt}" for fmt in modes}

        topology(1)
        source = make(1, 0.001, 2, fp16=fp16)
        if fp16:
            make_fp16_forward_exact(source)
        step(source, gather_logits=fp16)
        initial = snapshot(source, fp16=fp16)
        for fmt, path in paths.items():
            MegatronCheckpointer.save(path, source, checkpoint_format=fmt)
            check_embedding_shape(path, fmt)
        expected_loss = step(source, gather_logits=fp16)
        after_step = snapshot(source, fp16=fp16)
        for path in paths.values():
            target = make(1, 0.05, 2, fp16=fp16)
            load_preserving_buffers(path, target)
            torch.testing.assert_close(
                snapshot(target, fp16=fp16), initial, atol=0, rtol=0
            )
            torch.testing.assert_close(
                step(target, gather_logits=fp16), expected_loss, atol=0, rtol=0
            )
            torch.testing.assert_close(
                snapshot(target, fp16=fp16), after_step, atol=0, rtol=0
            )
        parallel_state.destroy_model_parallel()

        topology(2)
        for fmt, path in paths.items():
            target = make(2, 0.05, 2, fp16=fp16)
            load_preserving_buffers(path, target)
            torch.testing.assert_close(
                scaler_states(target, fp16=fp16), initial[2], atol=0, rtol=0
            )
            resharded = checkpoint / f"resharded-{fmt}"
            MegatronCheckpointer.save(resharded, target, checkpoint_format=fmt)
            compare_hf(resharded, path, fmt)
            torch.testing.assert_close(
                step(target, gather_logits=fp16),
                expected_loss,
                atol=0 if fp16 else 0.035,
                rtol=0 if fp16 else 0.015,
            )
        parallel_state.destroy_model_parallel()

        topology(1)
        for fmt in modes:
            target = make(1, 0.05, 2, fp16=fp16)
            load_preserving_buffers(checkpoint / f"resharded-{fmt}", target)
            torch.testing.assert_close(
                snapshot(target, fp16=fp16), initial, atol=0, rtol=0
            )
            torch.testing.assert_close(
                step(target, gather_logits=fp16), expected_loss, atol=0, rtol=0
            )
            torch.testing.assert_close(
                snapshot(target, fp16=fp16), after_step, atol=0, rtol=0
            )
        parallel_state.destroy_model_parallel()

    def check_original_layout(tp, target, initial_params, initial_states):
        if tp != 2:
            return
        torch.testing.assert_close(parameters(target), initial_params, atol=0, rtol=0)
        torch.testing.assert_close(main_states(target), initial_states, atol=0, rtol=0)

    def roundtrip(query_groups, targets):
        checkpoint = root / f"gqa-{query_groups}"
        topology(2)
        source = make(2, 0.001, query_groups)
        step(source)
        MegatronCheckpointer.save(checkpoint / "first", source, checkpoint_format="hf")
        initial_params = {
            name: param.detach().clone() for name, param in parameters(source).items()
        }
        initial_states = main_states(source)
        loss = step(source)
        MegatronCheckpointer.save(checkpoint / "next", source)
        parallel_state.destroy_model_parallel()

        for tp in targets:
            topology(tp)
            target = make(tp, 0.05, query_groups)
            load_preserving_buffers(checkpoint / "first", target)
            check_original_layout(tp, target, initial_params, initial_states)
            roundtrip = checkpoint / f"tp{tp}"
            MegatronCheckpointer.save(roundtrip, target, checkpoint_format="hf")
            compare_hf(roundtrip, checkpoint / "first", "hf")
            # Compare the next update to the TP=2 training continuation on this layout.
            torch.testing.assert_close(step(target), loss, atol=0.035, rtol=0.015)
            expected = make(tp, 0.05, query_groups)
            MegatronCheckpointer.load(checkpoint / "next", expected)
            torch.testing.assert_close(
                parameters(target), parameters(expected), atol=0.002, rtol=0.08
            )
            torch.testing.assert_close(
                main_states(target), main_states(expected), atol=0.002, rtol=0.1
            )
            parallel_state.destroy_model_parallel()

    if get_world_size() == 2:
        roundtrip_two_gpu(fp16=False)
        roundtrip_two_gpu(fp16=True)
    else:
        roundtrip(2, (2, 1))
        roundtrip(4, (4,))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if sys.argv[2] == "real":
        torch.cuda.set_device(rank)
        backend = "nccl"
    else:
        backend = "gloo"
    init_process_group(
        backend, init_method=(root / "store").as_uri(), rank=rank, world_size=world_size
    )
    try:
        if backend == "nccl":
            run_real(root)
        elif world_size == 2:
            run_two_rank_regressions(root, parallel_groups(1))
        else:
            groups = {tp: parallel_groups(tp) for tp in (1, 2, 4)}
            run_matrix(root, groups)
            run_rejections(root, groups)
            run_foreign_and_vocab(root, groups)
    finally:
        destroy_process_group()
