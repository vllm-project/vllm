# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Use the ordinary path's loaded FP8 tensors without requantization."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _check_fp8_codes(data, invalid, size, block: tl.constexpr):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    values = tl.load(data + offsets, offsets < size, other=0)
    if tl.max(((values & 0x7F) == 0x7F).to(tl.int32), axis=0):
        tl.atomic_or(invalid, 1, sem="relaxed")


def check_finite_fp8(weights: list[torch.Tensor]) -> None:
    """The native FP8 expansion assumes E4M3FN has no NaN encodings."""
    invalid = torch.zeros((), dtype=torch.int32, device=weights[0].device)
    block = 4096
    for weight in weights:
        if weight.dtype != torch.float8_e4m3fn:
            continue
        storage = weight if weight.is_contiguous() else weight.transpose(-1, -2)
        if not storage.is_contiguous():
            raise ValueError("MiniCPM5 mono requires dense FP8 weight storage")
        data = storage.view(torch.uint8)
        _check_fp8_codes[(triton.cdiv(data.numel(), block),)](
            data, invalid, data.numel(), block
        )
    if invalid.item():
        raise ValueError("MiniCPM5 mono FP8 weights contain a NaN encoding")


def layer_weights(layer):
    attn, mlp = layer.self_attn, layer.mlp
    prefix = [
        layer.input_layernorm.weight,
        layer.post_attention_layernorm.weight,
        attn.qkv_proj.weight,
        attn.qkv_proj.weight_scale,
        attn.o_proj.weight,
        attn.o_proj.weight_scale,
    ]
    if hasattr(mlp, "experts"):
        routed = mlp.experts.routed_experts
        shared = mlp.shared_experts
        # The native mono ABI stores the router in activation dtype and
        # accumulates FP32 logits. Keep the ordinary GateLinear weight in FP32.
        router = mlp.gate.weight.detach().to(prefix[0].dtype)
        return prefix + [
            router,
            mlp.gate.e_score_correction_bias,
            routed.w13_weight,
            routed.w13_weight_scale,
            routed.w2_weight,
            routed.w2_weight_scale,
            shared.gate_up_proj.weight,
            shared.gate_up_proj.weight_scale,
            shared.down_proj.weight,
            shared.down_proj.weight_scale,
        ]
    empty = prefix[0].new_empty(0, dtype=torch.float32)
    return prefix + [
        empty,
        empty,
        mlp.gate_up_proj.weight,
        mlp.gate_up_proj.weight_scale,
        mlp.down_proj.weight,
        mlp.down_proj.weight_scale,
        empty,
        empty,
        empty,
        empty,
    ]


def cache_tensor(layer):
    cache = layer.self_attn.attn.kv_cache
    return cache[0] if isinstance(cache, (tuple, list)) else cache


def tiled_qkv_weight(weight):
    """Reorder raw FP8 bytes into contiguous 16-output by 16-K tiles."""
    rows, columns = weight.t().shape
    raw = weight.t().view(torch.uint8)
    tiled = raw.reshape(rows // 16, 16, columns // 16, 16).permute(0, 2, 1, 3)
    return tiled.contiguous().reshape(rows, columns).view(weight.dtype).t()


def tiled_qkv_supported(ops, tp):
    version = getattr(ops, "qkv_layout_version", None)
    supports_tp1 = getattr(ops, "tiled_qkv_supports_tp1", None)
    return (
        version is not None
        and version() == 1
        and (tp == 2 or (tp == 1 and supports_tp1 is not None and supports_tp1()))
    )
