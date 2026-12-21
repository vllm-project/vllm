# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight binding helpers for the Qwen3 ROCm specialized decode."""

from __future__ import annotations

from dataclasses import dataclass

import torch


def _head_dim(config) -> int:
    return getattr(config, "head_dim", None) or (
        config.hidden_size // config.num_attention_heads
    )


def _require_bias_free(name: str, module) -> None:
    if getattr(module, "bias", None) is not None:
        raise ValueError(f"{name} bias is not supported")


@dataclass(frozen=True, slots=True)
class LayerBinding:
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    o: torch.Tensor
    gate: torch.Tensor
    up: torch.Tensor
    down: torch.Tensor
    attn_norm: torch.Tensor
    ffn_norm: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor


def _row_major_bf16(
    name: str,
    tensor: torch.Tensor,
    expected_shape: tuple[int, int],
    keep: list[torch.Tensor],
) -> torch.Tensor:
    if tensor.dtype != torch.bfloat16:
        raise ValueError(f"{name} dtype {tensor.dtype} is not BF16")
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(
            f"{name} shape {tuple(tensor.shape)} does not match {expected_shape}"
        )
    if tensor.stride(1) != 1:
        raise ValueError(f"{name} columns must be contiguous")
    if tensor.stride(0) < tensor.shape[1]:
        raise ValueError(f"{name} row stride {tensor.stride(0)} is invalid")
    if tensor.data_ptr() % 16 != 0:
        raise ValueError(f"{name} data pointer is not 16-byte aligned")
    if tensor.stride(0) % 8 != 0:
        raise ValueError(
            f"{name} row stride {tensor.stride(0)} is not 8-element aligned"
        )
    return tensor


def build_layer_bindings(owner, qk_norm: bool, keep: list[torch.Tensor]):
    model = owner.model
    config = owner.config
    hidden_size = config.hidden_size
    intermediate_size = config.intermediate_size
    head_dim = _head_dim(config)
    q = config.num_attention_heads * head_dim
    kv = config.num_key_value_heads * head_dim

    layers: list[LayerBinding] = []
    for layer in model.layers:
        _require_bias_free("qkv_proj", layer.self_attn.qkv_proj)
        _require_bias_free("o_proj", layer.self_attn.o_proj)
        _require_bias_free("gate_up_proj", layer.mlp.gate_up_proj)
        _require_bias_free("down_proj", layer.mlp.down_proj)
        qkv = _row_major_bf16(
            "qkv_proj.weight",
            layer.self_attn.qkv_proj.weight,
            (q + 2 * kv, hidden_size),
            keep,
        )
        gate_up = _row_major_bf16(
            "gate_up_proj.weight",
            layer.mlp.gate_up_proj.weight,
            (2 * intermediate_size, hidden_size),
            keep,
        )
        o_proj = _row_major_bf16(
            "o_proj.weight",
            layer.self_attn.o_proj.weight,
            (hidden_size, hidden_size),
            keep,
        )
        down_proj = _row_major_bf16(
            "down_proj.weight",
            layer.mlp.down_proj.weight,
            (hidden_size, intermediate_size),
            keep,
        )
        attn_norm = layer.input_layernorm.weight.float().contiguous()
        ffn_norm = layer.post_attention_layernorm.weight.float().contiguous()
        keep.extend([attn_norm, ffn_norm])
        q_norm = k_norm = None
        if qk_norm:
            q_norm = layer.self_attn.q_norm.weight.float().contiguous()
            k_norm = layer.self_attn.k_norm.weight.float().contiguous()
            keep.extend([q_norm, k_norm])
        if q_norm is None or k_norm is None:
            raise ValueError("Qwen3 RDNA dense specialized decode requires qk_norm")
        layers.append(
            LayerBinding(
                q=qkv[:q],
                k=qkv[q : q + kv],
                v=qkv[q + kv : q + 2 * kv],
                o=o_proj,
                gate=gate_up[:intermediate_size],
                up=gate_up[intermediate_size : 2 * intermediate_size],
                down=down_proj,
                attn_norm=attn_norm,
                ffn_norm=ffn_norm,
                q_norm=q_norm,
                k_norm=k_norm,
            )
        )
    return layers


def final_norm(owner, keep: list[torch.Tensor]) -> torch.Tensor:
    out = owner.model.norm.weight.float().contiguous()
    keep.append(out)
    return out


def rope_cache(owner, keep: list[torch.Tensor]) -> torch.Tensor:
    rope = owner.model.layers[0].self_attn.rotary_emb
    if not rope.is_neox_style or rope.rotary_dim != _head_dim(owner.config):
        raise ValueError("Qwen3 MonoKernel requires full NeoX rotary embeddings")
    cache = rope.cos_sin_cache
    if cache.dtype != torch.bfloat16 or not cache.is_contiguous():
        cache = cache.to(torch.bfloat16).contiguous()
        keep.append(cache)
    return cache
