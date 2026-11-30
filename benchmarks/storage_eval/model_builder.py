"""Offline meta-device model builders for Llama, Qwen2, and Kimi-K2 architectures.

Builds exact HuggingFace-compatible parameter trees directly in PyTorch without
requiring `transformers` or downloading weights. If `transformers` is installed
and an unsupported `model_type` is supplied, falls back to `AutoModelForCausalLM`.
"""

from __future__ import annotations

import importlib
from typing import Any

import torch
from torch import nn

DTYPES: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


class _RMSNorm(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(hidden_size))


class _GQAAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        qkv_bias: bool,
        o_bias: bool,
    ) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=qkv_bias)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=o_bias)


class _SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)


class _DecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        qkv_bias: bool,
        o_bias: bool,
    ) -> None:
        super().__init__()
        self.self_attn = _GQAAttention(
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            qkv_bias=qkv_bias,
            o_bias=o_bias,
        )
        self.mlp = _SwiGLUMLP(hidden_size, intermediate_size)
        self.input_layernorm = _RMSNorm(hidden_size)
        self.post_attention_layernorm = _RMSNorm(hidden_size)


class _DenseBackbone(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        hidden = int(config.hidden_size)
        inter = int(config.intermediate_size)
        layers = int(config.num_hidden_layers)
        heads = int(config.num_attention_heads)
        kv_heads = int(getattr(config, "num_key_value_heads", heads) or heads)
        head_dim = int(getattr(config, "head_dim", None) or (hidden // heads))
        model_type = str(getattr(config, "model_type", "llama"))
        if model_type == "qwen2":
            qkv_bias = True
            o_bias = False
        else:
            qkv_bias = bool(getattr(config, "attention_bias", False))
            o_bias = qkv_bias
        self.embed_tokens = nn.Embedding(int(config.vocab_size), hidden)
        self.layers = nn.ModuleList(
            [
                _DecoderLayer(
                    hidden,
                    inter,
                    heads,
                    kv_heads,
                    head_dim,
                    qkv_bias=qkv_bias,
                    o_bias=o_bias,
                )
                for _ in range(layers)
            ]
        )
        self.norm = _RMSNorm(hidden)


class _DenseCausalLM(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        self.config = config
        self.model = _DenseBackbone(config)
        self.lm_head = nn.Linear(
            int(config.hidden_size), int(config.vocab_size), bias=False
        )
        if bool(getattr(config, "tie_word_embeddings", False)):
            self.lm_head.weight = self.model.embed_tokens.weight


def model_from_config(configuration: Any, dtype: torch.dtype) -> nn.Module:
    """Instantiate a meta/CPU model with exact HF parameter names and shapes."""
    model_type = getattr(configuration, "model_type", None)
    if model_type == "kimi_k2":
        from benchmarks.storage_eval.kimi_k2 import build_model as build_kimi_model

        return build_kimi_model(configuration, dtype)
    if model_type in ("llama", "qwen2"):
        return _DenseCausalLM(configuration).to(dtype=dtype)
    transformers = importlib.import_module("transformers")
    return transformers.AutoModelForCausalLM.from_config(configuration, dtype=dtype)
