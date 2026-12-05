# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark draft's context step and glue with fewer launches (`dspark.py`
calls it).

Per draft step the three draft layers write the step's context rows (the
target's last verify rows) into their SWA caches: each layer projects the same
`main_x` with its `fused_wqa_wkv` (the q half of the output is discarded),
norms the kv half, and inserts it with RoPE and quantization. Run layer by
layer, with `main_proj` and `main_norm` before, that is about 22 launches. Here

* `main_norm` and the MXFP8 quantization of `main_x` are one kernel
  (`norm_quant`) in the FULL graph's context step, whose output the layers'
  GEMMs read as a `QuantizedActivation` (the quantization is that of
  `mxfp8_e4m3_quantize` on the normed rows; the normed rows can differ from
  `main_norm`'s in a rare last bf16 bit of the fp32 sum order); elsewhere
  `main_x` is quantized once for the three layers (`shared_mxfp8_input`: the
  same function on the same input);
* the layers' kv columns are one GEMM on their weights' kv rows stacked
  (`stacked_kv`; the layers' GEMM shape and config, so the same bits);
* the per-layer insert is vLLM's own `_insert_context_kv`
  (`fused_deepseek_v4_kv_rope_insert`, the KV half of the fused op);
* on per-tensor fp8_e4m3 caches (`--kv-cache-dtype fp8_e4m3`) the kv_norm, RoPE
  and insert of the three layers are one launch, `finish_plain`: the norm and
  the RoPE keep the rounding points of the kernels they replace (bf16 norm
  output, unrotated-pair fp32 RoPE with the insert op's multiply-adds,
  unit-scale saturating e4m3), and the cache bytes agree but for a rare last
  bit of the norm's fp32 sum order. fp8_ds_mla caches keep the per-layer path.

After the last draft layer, the mHC post block, the hc collapse and the final
RMSNorm are the one kernel `mhc_post_collapse_rms_norm_triton` that vLLM's own
seam runs (about 7 launches of torch ops and a GEMM before). It keeps the
expression order of aiter's fused post-pre kernel, so the head hidden can
differ from the unfused chain in a last bf16 bit.

The embedding of the block's tokens is `draft_embed.py`; `embed` here is its
fallback: one lookup kernel (this rank's vocab shard, zeros for the others) and
the TP all-reduce.
"""

import os

import torch
import torch.nn as nn

from vllm.logger import init_logger
from vllm.model_executor.kernels.mhc.triton import mhc_post_collapse_rms_norm_triton
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.deepseek_v4.amd.model import takes_rocm_mxfp8_input
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

# Off with VLLM_DSV41_MONO_DRAFT_GLUE=0 (an A/B switch, not a tuning knob).
ENABLED = os.environ.get("VLLM_DSV41_MONO_DRAFT_GLUE", "1") != "0"


def shared_mxfp8_input(
    linears: list[nn.Module],
    x: torch.Tensor,
    quantized: QuantizedActivation | None = None,
) -> torch.Tensor | QuantizedActivation:
    """`x` quantized to MXFP8 once for `linears`, which all project it, when
    each of them reads a quantized input as is; else `x` itself. `quantized`:
    that quantization of `x` where the caller has it (`norm_quant`)."""
    if (
        not ENABLED
        or not x.is_contiguous()
        or x.dim() != 2
        or not all(map(takes_rocm_mxfp8_input, linears))
    ):
        return x
    if quantized is not None and quantized.orig_shape == x.shape:
        return quantized
    values, scales = mxfp8_e4m3_quantize(x)
    return QuantizedActivation(values, scales, x.dtype, x.shape, kMxfp8Dynamic)


@triton.jit
def _embed_lookup_kernel(
    ids_ptr, weight_ptr, out_ptr, start, end, hidden, BLOCK: tl.constexpr
):
    t = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(ids_ptr + t).to(tl.int64)
    inside = (token >= start) & (token < end)
    row = tl.load(
        weight_ptr + (token - start) * hidden + cols,
        mask=(cols < hidden) & inside,
        other=0.0,
    )
    tl.store(out_ptr + t * hidden + cols, row, mask=cols < hidden)


def embed(embed_tokens: nn.Module, input_ids: torch.Tensor) -> torch.Tensor | None:
    """`embed_tokens(input_ids)` of a vocab-parallel embedding in one lookup
    kernel and the TP all-reduce, or None where this does not apply (a
    quantized or extended embedding)."""
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    idx = embed_tokens.shard_indices
    weight = embed_tokens.weight
    if (
        embed_tokens.tp_size == 1
        or input_ids.dim() != 1
        or not isinstance(embed_tokens.quant_method, UnquantizedEmbeddingMethod)
        or idx.added_vocab_end_index != idx.added_vocab_start_index
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
    ):
        return None
    hidden = weight.shape[1]
    out = torch.empty(
        input_ids.shape[0], hidden, dtype=weight.dtype, device=weight.device
    )
    block = 1024
    _embed_lookup_kernel[(input_ids.shape[0], triton.cdiv(hidden, block))](
        input_ids,
        weight,
        out,
        idx.org_vocab_start_index,
        idx.org_vocab_end_index,
        hidden,
        BLOCK=block,
        num_warps=4,
    )
    if embed_tokens.reduce_results:
        group = embed_tokens.parallel_group
        out = (
            group.all_reduce(out)
            if group is not None
            else tensor_model_parallel_all_reduce(out)
        )
    return out


def tail(
    norm: nn.Module,
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    res_mix: torch.Tensor,
    pre_mix: torch.Tensor,
) -> torch.Tensor:
    """The head hidden after the last draft layer: its mHC post block applied
    to `residual`, the streams collapsed with `pre_mix` and `norm` applied,
    in one kernel."""
    _, normed = mhc_post_collapse_rms_norm_triton(
        residual, x, post_mix, res_mix, pre_mix, norm.weight, norm.variance_epsilon
    )
    return normed


# ------------------------------------------------ norm + RoPE + insert, 3 layers
KV_DIM, NOPE = 512, 448


@triton.jit
def _finish_row(
    row, qkv, qkv_stride, koff, norm_w, cache, page, slots, pos_ptr, cos_sin,
    block, eps,
):  # fmt: skip
    """One context row of one layer: kv_norm (bf16), then RoPE of the last 64
    columns in fp32 (GPT-J pairs, no bf16 rounding of the rotated pair) and the
    unit-scale saturating e4m3 cast, stored as the row of the layer's plain
    fp8_e4m3 SWA cache at its slot. The rounding points of the kernels it
    replaces: vLLM's RMSNorm (bf16 out) and `fused_deepseek_v4_kv_rope_insert`
    (the rotation's multiply-adds contracted as there)."""
    slot = tl.load(slots + row)
    pair = tl.arange(0, 256)
    col = pair * 2
    xa = tl.load(qkv + row * qkv_stride + koff + col).to(tl.float32)
    xb = tl.load(qkv + row * qkv_stride + koff + col + 1).to(tl.float32)
    ss = tl.sum(xa * xa + xb * xb, axis=0)
    rk = tl.math.rsqrt(ss * (1.0 / 512) + eps)
    a = ((xa * rk) * tl.load(norm_w + col).to(tl.float32)).to(tl.bfloat16)
    b = ((xb * rk) * tl.load(norm_w + col + 1).to(tl.float32)).to(tl.bfloat16)
    a, b = a.to(tl.float32), b.to(tl.float32)
    jj = pair - 224
    rope = jj >= 0
    pos = tl.load(pos_ptr + row)
    cs = tl.load(cos_sin + pos * 64 + jj, mask=rope, other=1.0)
    sn = tl.load(cos_sin + pos * 64 + 32 + jj, mask=rope, other=0.0)
    q0 = tl.fma(a, cs, b * sn * -1.0)
    q1 = tl.fma(b, cs, a * sn)
    q0 = tl.minimum(tl.maximum(q0, -448.0), 448.0).to(tl.float8e4nv)
    q1 = tl.minimum(tl.maximum(q1, -448.0), 448.0).to(tl.float8e4nv)
    dst = cache + (slot // block) * page + (slot % block) * 512 + col
    tl.store(dst, q0, mask=slot >= 0)
    tl.store(dst + 1, q1, mask=slot >= 0)


@triton.jit
def _finish_plain_kernel(
    qkv0, qkv1, qkv2, qkv_stride0, qkv_stride1, qkv_stride2, koff0, koff1, koff2,
    w0, w1, w2, cache0, cache1, cache2, page0, page1, page2,
    slots0, slots1, slots2, pos_ptr, cs0, cs1, cs2, block, eps,
):  # fmt: skip
    row = tl.program_id(0)
    layer = tl.program_id(1)
    if layer == 0:
        _finish_row(
            row, qkv0, qkv_stride0, koff0, w0, cache0, page0, slots0, pos_ptr, cs0,
            block, eps,
        )  # fmt: skip
    elif layer == 1:
        _finish_row(
            row, qkv1, qkv_stride1, koff1, w1, cache1, page1, slots1, pos_ptr, cs1,
            block, eps,
        )  # fmt: skip
    else:
        _finish_row(
            row, qkv2, qkv_stride2, koff2, w2, cache2, page2, slots2, pos_ptr, cs2,
            block, eps,
        )  # fmt: skip


_PLAIN_CHECKED: dict[int, bool] = {}


def _plain_layer(attn: nn.Module) -> bool:
    """Whether `attn`'s SWA cache and KV norm are what `finish_plain` writes:
    per-tensor fp8_e4m3 rows at unit scale."""
    key = id(attn)
    if key not in _PLAIN_CHECKED:
        if torch.cuda.is_current_stream_capturing():
            return False
        cache = attn.swa_cache_layer.kv_cache
        _PLAIN_CHECKED[key] = bool(
            cache.dtype == torch.float8_e4m3fn
            and cache.shape[-1] == KV_DIM
            and attn.head_dim == KV_DIM
            and attn.kv_norm.weight.dtype == torch.bfloat16
            and attn.rotary_emb.cos_sin_cache.dtype == torch.float32
            and attn.rotary_emb.cos_sin_cache.shape[-1] == 64
            and float(attn._flashinfer_fp8_kv_scale) == 1.0
        )
    return _PLAIN_CHECKED[key]


def finish_plain(
    attns: list[nn.Module],
    qr_kvs: list[torch.Tensor],
    positions: torch.Tensor,
    slot_mappings: list[torch.Tensor],
    koffs: list[int] | None = None,
) -> bool:
    """The kv_norm + RoPE + e4m3 insert of the context rows of three draft
    layers in one launch (the module docstring's kernel). `qr_kvs[i]` is layer
    i's `fused_wqa_wkv` output, kv in its last 512 columns (or from column
    `koffs[i]`). False, having done nothing, where the layers are not three
    per-tensor fp8_e4m3 layers."""
    if len(attns) != 3 or not all(_plain_layer(a) for a in attns):
        return False
    n = slot_mappings[0].shape[0]
    caches = [
        a.swa_cache_layer.kv_cache.view(-1, a.swa_cache_layer.block_size, KV_DIM)
        for a in attns
    ]
    blocks = {a.swa_cache_layer.block_size for a in attns}
    eps = {a.kv_norm.variance_epsilon for a in attns}
    if (
        len(blocks) != 1
        or len(eps) != 1
        or any(s.shape[0] != n for s in slot_mappings)
        or positions.shape[0] < n
        or any(q.stride(-1) != 1 or q.dtype != torch.bfloat16 for q in qr_kvs)
    ):
        return False
    logger.info_once("DSpark draft context: kv_norm + RoPE + insert in one launch")
    if n:
        _finish_plain_kernel[(n, 3)](
            *qr_kvs,
            *(q.stride(0) for q in qr_kvs),
            *(koffs or [q.shape[-1] - KV_DIM for q in qr_kvs]),
            *(a.kv_norm.weight for a in attns),
            *caches,
            *(c.stride(0) for c in caches),
            *slot_mappings,
            positions,
            *(a.rotary_emb.cos_sin_cache for a in attns),
            blocks.pop(),
            eps.pop(),
            num_warps=4,
        )
    return True


# ------------------------------------------------ main_norm + quantization
@triton.jit
def _norm_quant_kernel(
    x_ptr, w_ptr, h_ptr, xq_ptr, s_ptr, eps, TINY, FP8_MAX,
    K: tl.constexpr, GP: tl.constexpr,
):  # fmt: skip
    """One row: RMSNorm (bf16 out, one rounding as the aiter kernel) into `h`,
    then `_mxfp8_quant_triton_kernel`'s quantization of that bf16 row (the
    scale of a 32-group puts its amax at the top of the e4m3 range)."""
    row = tl.program_id(0)
    g = tl.arange(0, GP)[:, None]
    offs = g * 32 + tl.arange(0, 32)[None, :]
    live = g < K // 32
    x = tl.load(x_ptr + row * K + offs, mask=live, other=0.0).to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(tl.sum(x * x, axis=1), axis=0) / K + eps)
    w = tl.load(w_ptr + offs, mask=live, other=0.0).to(tl.float32)
    y = ((x * rstd) * w).to(tl.bfloat16)
    tl.store(h_ptr + row * K + offs, y, mask=live)
    y = y.to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(y), axis=1), TINY)
    sb = tl.minimum(tl.maximum(tl.ceil(tl.log2(amax / FP8_MAX)) + 127.0, 0.0), 254.0)
    xq = (y * tl.exp2(127.0 - sb)[:, None]).to(xq_ptr.dtype.element_ty)
    tl.store(xq_ptr + row * K + offs, xq, mask=live)
    gs = tl.arange(0, GP)
    tl.store(s_ptr + row * (K // 32) + gs, sb.to(tl.uint8), mask=gs < K // 32)


def norm_quant(
    norm: nn.Module, x: torch.Tensor, out: torch.Tensor
) -> QuantizedActivation | None:
    """`out = norm(x)` and the MXFP8 quantization of `out` (the same bytes
    `mxfp8_e4m3_quantize(out)` makes) in one kernel; None, having done nothing,
    where this does not apply. `out` can differ from `norm(x)` in a rare last
    bf16 bit (the order of the fp32 sum of squares); it feeds only the draft's
    context KV."""
    k = x.shape[-1]
    if (
        not ENABLED
        or x.dim() != 2
        or x.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or x.stride() != (k, 1)
        or out.stride() != (k, 1)
        or out.shape != x.shape
        or k % 32
        or norm.weight.dtype != torch.bfloat16
        or not norm.weight.is_contiguous()
        or getattr(norm, "has_weight", True) is False
    ):
        return None
    logger.info_once("DSpark draft context: main_norm + MXFP8 quantization, one launch")
    n = x.shape[0]
    xq = torch.empty(n, k, dtype=torch.float8_e4m3fn, device=x.device)
    xs = torch.empty(n, k // 32, dtype=torch.uint8, device=x.device)
    _norm_quant_kernel[(n,)](
        x,
        norm.weight,
        out,
        xq,
        xs,
        norm.variance_epsilon,
        float(torch.finfo(torch.float32).tiny),
        float(torch.finfo(torch.float8_e4m3fn).max),
        K=k,
        GP=triton.next_power_of_2(k // 32),
        num_warps=8,
    )
    return QuantizedActivation(xq, xs, x.dtype, x.shape, kMxfp8Dynamic)


# ------------------------------------------------ the layers' wkv as one GEMM
_STACKS: dict[int, tuple] = {}


def plain_layers(attns: list[nn.Module]) -> bool:
    """Whether `finish_plain` takes these layers (three per-tensor fp8_e4m3)."""
    return len(attns) == 3 and all(_plain_layer(a) for a in attns)


def _kv_stack(linears: list[nn.Module]):
    """The kv rows of the layers' fused wq_a|wkv weights and scales stacked
    into one [N, K] weight, N the layers' own: 3 * 512 kv rows, then the first
    layer's first rows as padding, so the GEMM is the shape AITER has tuned rows
    for. None where the layers are not 32x32 block-scaled MXFP8 linears on
    AITER's preshuffled-weight GEMM (`RocmDotScaledMxfp8LinearKernel`). The
    (16, 16)-shuffled weight is [N / 16, 16 * K] row groups and the scales
    [N / 32, K / 32] row blocks, so whole groups cut and stack as they are; built
    at the first call outside a graph capture, rebuilt when a weight moved."""
    key = tuple(
        (m.weight_preshuffled.data_ptr(), m.weight_scale.data_ptr())
        if getattr(m, "weight_preshuffled", None) is not None
        else None
        for m in linears
    )
    cached = _STACKS.get(id(linears[0]))
    if cached is not None and cached[0] == key:
        return cached[1]
    if torch.cuda.is_current_stream_capturing():
        return None
    stack = None
    if None not in key:
        n, k = linears[0].weight_preshuffled.shape
        q_lora_rank, pad = n - KV_DIM, n - 3 * KV_DIM
        ok = pad >= 0 and q_lora_rank % 32 == 0 and pad % 32 == 0 and k % 32 == 0
        ok = ok and all(
            type(getattr(getattr(m, "quant_method", None), "kernel", None)).__name__
            == "RocmDotScaledMxfp8LinearKernel"
            and m.weight_preshuffled.dtype == torch.float8_e4m3fn
            and m.weight_preshuffled.shape == (n, k)
            and m.weight_preshuffled.is_contiguous()
            and m.weight_scale.shape == (n // 32, k // 32)
            and m.weight_scale.dtype == linears[0].weight_scale.dtype
            and m.weight_scale.is_contiguous()
            for m in linears
        )
        if ok:
            w = [m.weight_preshuffled.data.view(n // 16, 16 * k) for m in linears]
            ws = [m.weight_scale.data for m in linears]
            stack = (
                torch.cat(
                    [x[q_lora_rank // 16 :] for x in w] + [w[0][: pad // 16]]
                ).view(n, k),
                torch.cat([x[q_lora_rank // 32 :] for x in ws] + [ws[0][: pad // 32]]),
            )
    if stack is None:
        logger.info_once("DSpark draft context: the layers' wkv stay separate GEMMs")
    _STACKS[id(linears[0])] = (key, stack)
    return stack


def stacked_kv(linears: list[nn.Module], x: QuantizedActivation) -> torch.Tensor | None:
    """The kv columns of the layers' fused wq_a|wkv GEMMs for the quantized
    input `x` as one GEMM: [rows, N], layer i's kv at columns 512 i, then
    padding (the same GEMM as one layer's own, so the same bits); None where
    the weights are not stackable."""
    from vllm.model_executor.kernels.linear.mxfp8.rocm_block32_gemm import (
        rocm_mxfp8_block32_gemm,
    )

    if not ENABLED:
        return None
    stack = _kv_stack(linears)
    if stack is None:
        return None
    logger.info_once("DSpark draft context: the layers' wkv as one GEMM")
    return rocm_mxfp8_block32_gemm(
        x.data.reshape(-1, x.orig_shape[-1]),
        x.scale,
        stack[0],
        stack[1],
        x.orig_dtype,
        stack[0],
    )
