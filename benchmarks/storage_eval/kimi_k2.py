"""Offline, shape-only Kimi K2 checkpoint skeleton (Modified MIT upstream).

Parameter names/shapes follow moonshotai/Kimi-K2-Instruct at
fd1984e2b7a3350dbf7305fe73a4ede25c14de50, verified against every published
safetensors header. FP8 scale tensors and nonpersistent RoPE decode caches
are not architecture parameters. This checkpoint fixture has no forward pass.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any


def parameter_specs(config: Any) -> Iterator[tuple[str, tuple[int, ...], bool]]:
    """Yield (published name, logical shape, trainable) without allocation."""

    def get(key: str) -> Any:
        return config.get(key) if isinstance(config, dict) else getattr(config, key)

    hidden: int = int(get("hidden_size"))

    def norm(prefix, width):
        yield prefix + ".weight", (width,), True

    def linear(prefix, out_width, in_width, bias=False):
        yield prefix + ".weight", (out_width, in_width), True
        if bias:
            yield prefix + ".bias", (out_width,), True

    def mlp(prefix, inter):
        yield from linear(prefix + ".gate_proj", inter, hidden)
        yield from linear(prefix + ".up_proj", inter, hidden)
        yield from linear(prefix + ".down_proj", hidden, inter)

    yield "model.embed_tokens.weight", (get("vocab_size"), hidden), True
    for layer in range(get("num_hidden_layers")):
        prefix = f"model.layers.{layer}"
        attn = prefix + ".self_attn"
        heads = get("num_attention_heads")
        query = get("q_lora_rank")
        nope, rope, value = (
            get("qk_nope_head_dim"),
            get("qk_rope_head_dim"),
            get("v_head_dim"),
        )
        bias = get("attention_bias")
        if query is None:
            yield from linear(attn + ".q_proj", heads * (nope + rope), hidden)
        else:
            yield from linear(attn + ".q_a_proj", query, hidden, bias)
            yield from norm(attn + ".q_a_layernorm", query)
            yield from linear(attn + ".q_b_proj", heads * (nope + rope), query)
        kv = get("kv_lora_rank")
        yield from linear(attn + ".kv_a_proj_with_mqa", kv + rope, hidden, bias)
        yield from norm(attn + ".kv_a_layernorm", kv)
        yield from linear(attn + ".kv_b_proj", heads * (nope + value), kv)
        yield from linear(attn + ".o_proj", hidden, heads * value, bias)
        moe = (
            get("n_routed_experts") is not None
            and layer >= get("first_k_dense_replace")
            and layer % get("moe_layer_freq") == 0
        )
        if moe:
            inter = get("moe_intermediate_size")
            for expert in range(get("n_routed_experts")):
                yield from mlp(prefix + f".mlp.experts.{expert}", inter)
            yield from linear(prefix + ".mlp.gate", get("n_routed_experts"), hidden)
            if get("topk_method") == "noaux_tc":
                yield (
                    prefix + ".mlp.gate.e_score_correction_bias",
                    (get("n_routed_experts"),),
                    True,
                )
            if get("n_shared_experts") is not None:
                yield from mlp(
                    prefix + ".mlp.shared_experts", inter * get("n_shared_experts")
                )
        else:
            yield from mlp(prefix + ".mlp", get("intermediate_size"))
        yield from norm(prefix + ".input_layernorm", hidden)
        yield from norm(prefix + ".post_attention_layernorm", hidden)
    yield from norm("model.norm", hidden)
    assert not get("tie_word_embeddings"), "Kimi K2 release uses an untied LM head"
    yield from linear("lm_head", get("vocab_size"), hidden)


def build_model(config, dtype):
    import torch
    from torch import nn

    class _ShapeLinear(nn.Linear):
        """Fast shape-only Linear compatible with PyTorch TP without init math."""

        def reset_parameters(self):
            return

    specs = list(parameter_specs(config))
    grouped = {}
    order = []
    for name, shape, trainable in specs:
        path, _, leaf = name.rpartition(".")
        if path not in grouped:
            grouped[path] = []
            order.append(path)
        grouped[path].append((leaf, shape, trainable))

    class KimiK2ForCausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = config
            for path in order:
                items = grouped[path]
                by_leaf = {leaf: (shape, trainable) for leaf, shape, trainable in items}
                is_linear = (
                    path != "model.embed_tokens"
                    and "weight" in by_leaf
                    and len(by_leaf["weight"][0]) == 2
                )
                parts = path.split(".") if path else []
                parent: nn.Module = self
                for part in parts[:-1]:
                    if part not in parent._modules or parent._modules[part] is None:
                        parent.add_module(part, nn.Module())
                    child = parent._modules[part]
                    assert child is not None
                    parent = child
                if is_linear and parts:
                    out_features, in_features = by_leaf["weight"][0]
                    has_bias = "bias" in by_leaf
                    linear_mod = _ShapeLinear(
                        in_features, out_features, bias=has_bias, dtype=dtype
                    )
                    linear_mod.weight.requires_grad_(by_leaf["weight"][1])
                    if has_bias:
                        linear_mod.bias.requires_grad_(by_leaf["bias"][1])
                    for leaf, shape, trainable in items:
                        if leaf in ("weight", "bias"):
                            continue
                        linear_mod.register_parameter(
                            leaf,
                            nn.Parameter(
                                torch.empty(shape, dtype=dtype), requires_grad=trainable
                            ),
                        )
                    parent.add_module(parts[-1], linear_mod)
                else:
                    module: nn.Module = parent
                    if parts:
                        if (
                            parts[-1] not in module._modules
                            or module._modules[parts[-1]] is None
                        ):
                            module.add_module(parts[-1], nn.Module())
                        leaf_mod = module._modules[parts[-1]]
                        assert leaf_mod is not None
                        module = leaf_mod
                    for leaf, shape, trainable in items:
                        module.register_parameter(
                            leaf,
                            nn.Parameter(
                                torch.empty(shape, dtype=dtype), requires_grad=trainable
                            ),
                        )

        def forward(self, *args, **kwargs):
            raise NotImplementedError("Shape-only checkpoint fixture")

    return KimiK2ForCausalLM()
