# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM side of AITER's gfx1250 fused QKV chain
(`mxfp8_qkv_norm_rope_nvfp4_insert`, ROCm/aiter#8432).

A sparse-attention layer on the AITER NVFP4 K/V path runs `qkv_proj`'s MXFP8
GEMM, then the fused Gemma QK norms + partial RoPE + NVFP4 K / V / index-K
inserts. The chain runs both in one launch from the layer's MXFP8 input and
writes the same q, index-q and cache rows; nothing after it changes. It is not
collective: each rank launches on its own operands.

Differences from the stock pair: the chain sums K in its own order (AITER
measured about 1e-4 of the bf16 values one ulp off), and a zero code in an
all-tiny K / V group keeps x's sign (-0); both dequantize alike.
"""

from __future__ import annotations

import inspect

import torch

from .launches import ROWS

HIDDEN, HEADS, KV_HEADS, IDX_HEADS, HEAD_DIM, ROT, BLOCK = 6144, 16, 1, 1, 128, 64, 128
N_OUT = (HEADS + 2 * KV_HEADS + IDX_HEADS + 1) * HEAD_DIM  # [q | k | v | iq | ik]
DATA, SCALE = HEAD_DIM // 2, HEAD_DIM // 16  # bytes a token of an NVFP4 row


def _api():
    import aiter.ops.flydsl.mxfp8_qkv_rope_nvfp4_gfx1250 as mod

    return mod


def chain_views(kv_cache: torch.Tensor, index_cache: torch.Tensor):
    """The NVFP4 planes of the caches: `kv_cache` uint8 [blocks, 2, 128, 72]
    and `index_cache` uint8 [blocks, 128, 72] (a block side: 128 x 64 B of
    codes, then 128 x 8 B of E4M3 scales).
    Returns (k, k_scale, v, v_scale, index, index_scale)."""
    from vllm.utils.torch_utils import nvfp4_split_data_scale

    (k, k_scale), (v, v_scale) = (
        nvfp4_split_data_scale(side) for side in kv_cache.split(KV_HEADS, dim=1)
    )
    index, index_scale = (
        side.squeeze(1) for side in nvfp4_split_data_scale(index_cache.unsqueeze(1))
    )
    return k, k_scale, v, v_scale, index, index_scale


def refusal(attn) -> str | None:
    """Why the chain cannot serve this attention layer, or None. Structure only."""
    from vllm.model_executor.kernels.linear.mxfp8.aiter import (
        AiterFlyDSLMxfp8LinearKernel,
    )

    from ..model import _mxfp8_linear_kernel

    if not getattr(attn, "nvfp4_kv_aiter", False):
        return "the attention is not on the AITER NVFP4 K/V cache path"
    if attn.skip_index_topk or attn.indexer is None:
        return "the layer reuses another layer's top-k"
    shape = (
        attn.num_heads,
        attn.num_kv_heads,
        attn.num_idx_heads,
        attn.head_dim,
        attn.idx_head_dim,
        attn.hidden_size,
        attn.rotary_emb.rotary_dim,
    )
    if shape != (HEADS, KV_HEADS, IDX_HEADS, HEAD_DIM, HEAD_DIM, HIDDEN, ROT):
        return f"head shape {shape} is not the TP4 one"
    lin = attn.qkv_proj
    w, s = getattr(lin, "weight", None), getattr(lin, "weight_scale", None)
    if not (
        isinstance(_mxfp8_linear_kernel(lin), AiterFlyDSLMxfp8LinearKernel)
        and w is not None
        and s is not None
        and tuple(w.shape) == (N_OUT, HIDDEN)
        and w.dtype == torch.float8_e4m3fn
        and w.is_contiguous()
        and tuple(s.shape) == (N_OUT, HIDDEN // 32)
        and s.element_size() == 1
        and s.is_contiguous()
    ):
        return "qkv_proj is not AITER's FlyDSL MXFP8 [2560, 6144]"
    for norm in (attn.q_norm, attn.k_norm, attn.index_q_norm, attn.index_k_norm):
        nw = norm.weight
        if nw.dtype != torch.bfloat16 or tuple(nw.shape) != (HEAD_DIM,):
            return "a QK norm weight is not bf16 [128]"
    cs = attn.rotary_emb.cos_sin_cache
    if cs.dtype != torch.bfloat16 or cs.dim() != 2 or cs.shape[1] != ROT:
        return "the RoPE cache is not bf16 [positions, 64]"
    if not float(attn.q_norm.variance_epsilon) >= 2.0**-126:
        return "norm eps below the kernel's rsqrt range"
    if not _api().mxfp8_qkv_chain_supported(
        ROWS, HEADS, KV_HEADS, HEAD_DIM, ROT, HIDDEN, num_index_heads=IDX_HEADS
    ):
        return f"AITER has no chain config for {ROWS} rows"
    return None


def takes(launches, attn, hidden_states) -> bool:
    """Whether this call runs the chain. Shapes only, so every rank agrees."""
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    if not isinstance(hidden_states, QuantizedActivation):
        return False  # a bf16 input keeps the linear's own quant + GEMM
    x, xs = hidden_states.data, hidden_states.scale
    if (
        hidden_states.quant_key != kMxfp8Dynamic
        or hidden_states.orig_dtype != torch.bfloat16
        or tuple(x.shape) != (ROWS, HIDDEN)
        or x.dtype != torch.float8_e4m3fn
        or x.stride(1) != 1
        or x.stride(0) % 16
        or tuple(xs.shape) != (ROWS, HIDDEN // 32)
        or xs.element_size() != 1
        or not xs.is_contiguous()
    ):
        return False
    key = id(attn)
    if key not in launches.qkv_layers:
        why = launches.qkv_layers[key] = refusal(attn)
        if why is None:
            launches.log_once(
                "qkv",
                "MiniMax-M3 gfx1250 QKV chain: one launch for the QKV GEMM + QK "
                "norms + RoPE + NVFP4 inserts at %d rows",
                ROWS,
            )
        else:
            launches.log_once(why, "MiniMax-M3 gfx1250 QKV chain: stock path (%s)", why)
    return launches.qkv_layers[key] is None


def run(launches, attn, positions: torch.Tensor, hidden_states):
    """(q, index_q) with the layer's K / V / index-K rows inserted, or None when
    this forward has no caches to write (the stock path then runs)."""
    from vllm.forward_context import get_forward_context

    slots = get_forward_context().slot_mapping
    index_cache = attn.indexer.index_cache
    if not isinstance(slots, dict) or attn.layer_name not in slots:
        return None  # memory-profiling run: caches not bound
    slot, islot = slots[attn.layer_name], slots.get(index_cache.prefix)
    kv, ic = attn.kv_cache, index_cache.kv_cache
    if not (
        islot is not None
        and all(
            t.dtype == torch.int64 and t.dim() == 1 and t.is_contiguous()
            for t in (positions, slot, islot)
        )
        and min(positions.shape[0], slot.shape[0], islot.shape[0]) >= ROWS
        and kv.dtype == torch.uint8
        and kv.dim() == 4
        and tuple(kv.shape[1:]) == (2 * KV_HEADS, BLOCK, DATA + SCALE)
        and ic.dtype == torch.uint8
        and ic.dim() == 3
        and tuple(ic.shape[1:]) == (BLOCK, DATA + SCALE)
    ):
        launches.log_once(
            "qkv-operands",
            "MiniMax-M3 gfx1250 QKV chain: stock path for a call whose slot "
            "mappings or caches are not int64 / the 72-byte NVFP4 blocks",
        )
        return None
    x = hidden_states.data
    q = x.new_empty((ROWS, attn.q_size), dtype=torch.bfloat16)
    index_q = x.new_empty((ROWS, attn.index_q_size), dtype=torch.bfloat16)
    mod = _api()
    # ROCm/aiter#8432 takes the head shape; ATOM's AITER branch fixes it
    shape_args = (
        "num_heads"
        in inspect.signature(mod.mxfp8_qkv_norm_rope_nvfp4_insert).parameters
    )
    k, k_scale, v, v_scale, index, index_scale = chain_views(kv, ic)
    lin = attn.qkv_proj
    mod.mxfp8_qkv_norm_rope_nvfp4_insert(
        x,
        hidden_states.scale,
        lin.weight,
        lin.weight_scale,
        attn.q_norm.weight,
        attn.k_norm.weight,
        attn.index_q_norm.weight,
        attn.index_k_norm.weight,
        attn.rotary_emb.cos_sin_cache,
        positions,
        slot,
        islot,
        k,
        v,
        k_scale,
        v_scale,
        index,
        index_scale,
        q,
        index_q,
        *((HEADS, KV_HEADS, ROT) if shape_args else ()),
        float(attn.q_norm.variance_epsilon),
        num_index_heads=IDX_HEADS,
    )
    return q, index_q
