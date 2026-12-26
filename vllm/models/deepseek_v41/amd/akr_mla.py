# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routes `sparse_mla`, `wo_a` and `wo_b` of DeepSeek-V4.1's attention on
amd_kernels.

sparse_mla: the decode rows of the AITER sparse MLA call (plain per-tensor fp8
    KV, attention sink, ragged SWA list plus the ragged top-512 list), with the
    inverse RoPE and MXFP8 epilogue into the buffer wo_a reads
    (`attention.sparse_mla_decode`).
wo_a: the grouped MXFP8 wo_a GEMM with an MXFP8 epilogue, so wo_b (stock, or
    the mHC post-mix chain) reads its codes without a quantize launch
    (`gemm.prepare_mxfp8_grouped_gemm` on the AITER-preshuffled weight the
    stock linear keeps, no copy). One split-K workspace per device: default
    stream only.
wo_b: at the rows where the dense entry on wo_a's bf16 output (quantizer launch
    + GEMM) beats AITER's wo_b on the epilogue's codes, wo_a writes bf16 and the
    entry runs wo_b (`gemm.prepare_mxfp8_linear`).
"""

import torch

from vllm.logger import init_logger
from vllm.model_executor.amd_kernels_routes import covered
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.models.deepseek_v41.amd.akr_routes import (
    ROUTES,
    apply_lora_if_wrapped,
    decode_rows,
    mxfp8_linear,
    prepared,
    quant_activation,
)

logger = init_logger(__name__)

# Rows from which wo_a's bf16 output + the dense entry beats wo_a's MXFP8
# epilogue + AITER's wo_b on its codes (the entry's own rows compare against
# the stock wo_b on bf16 input, which is not the pair this route replaces).
WO_B_MIN_ROWS = 769


def _cache_ok(cache: torch.Tensor) -> bool:
    """An fp8 cache `[blocks, block, 512]` with a power-of-two block and
    512-byte rows, the geometry the kernel reads."""
    if cache.dim() != 3 or cache.dtype not in (torch.float8_e4m3fn, torch.uint8):
        return False
    _, block, dim = cache.shape
    return (
        block & (block - 1) == 0
        and cache.stride(2) == 1
        and cache.stride(1) == dim
        and cache.stride(0) % dim == 0
    )


def sparse_mla_decode(
    layer,
    q: torch.Tensor,
    positions: torch.Tensor,
    swa_cache: torch.Tensor,
    swa_indptr: torch.Tensor,
    swa_indices: torch.Tensor,
    extra_cache: torch.Tensor | None,
    extra_indptr: torch.Tensor | None,
    extra_indices: torch.Tensor | None,
    output_mxfp8: tuple[torch.Tensor, torch.Tensor],
) -> bool:
    """True if the kernel wrote this call's MXFP8 output."""
    from amd_kernels.attention import sparse_mla_decode, sparse_mla_decode_blocker

    st = layer.akr
    if not st.sparse_mla or not decode_rows(q.shape[0]):
        return False
    if st.mla_caches_ok is None:
        # the caches are bound once; checked on the first (eager) call
        st.mla_caches_ok = _cache_ok(swa_cache) and (
            extra_cache is None or _cache_ok(extra_cache)
        )
    cos_sin = layer.rotary_emb.cos_sin_cache
    lists = (swa_indptr, swa_indices, extra_indptr, extra_indices)
    if (
        not st.mla_caches_ok
        or cos_sin.dtype != torch.float32
        or any(
            t is not None and (t.dtype != torch.int32 or not t.is_contiguous())
            for t in lists
        )
    ):
        return False
    args = (
        q,
        swa_cache,
        swa_indptr,
        swa_indices,
        extra_cache,
        extra_indptr,
        extra_indices,
        layer.attn_sink,
        layer.scale,
        layer._flashinfer_fp8_q_scale,
        layer._flashinfer_fp8_kv_scale,
        positions,
        cos_sin,
        *output_mxfp8,
    )
    if not covered("sparse_mla_decode", sparse_mla_decode_blocker(*args)):
        return False
    sparse_mla_decode(*args)
    return True


def wo_a_serves(layer, attn_out: QuantizedActivation) -> bool:
    gemm = layer.akr.wo_a
    return (
        gemm is not None
        and decode_rows(attn_out.data.shape[0])
        and covered(gemm.op, gemm.blocker(attn_out.data, attn_out.scale))
    )


def wo_a_rows_ok(layer, m: int) -> bool:
    """Whether `wo_a` serves a call of `m` rows (decided before any work)."""
    gemm = layer.akr.wo_a
    if gemm is None or not decode_rows(m):
        return False
    k = gemm.weight.shape[1] * layer.n_local_groups
    x = torch.empty(m, k, dtype=torch.float8_e4m3fn, device="meta")
    x_scale = torch.empty(m, k // 32, dtype=torch.uint8, device="meta")
    return covered(gemm.op, gemm.blocker(x, x_scale))


def wo_a(layer, attn_out: QuantizedActivation) -> QuantizedActivation | None:
    """wo_a's MXFP8 output for wo_b, or None, having launched nothing."""
    from vllm.models.deepseek_v4.amd.model import takes_rocm_mxfp8_input

    if not wo_a_serves(layer, attn_out) or (
        not layer.akr.want_codes and not takes_rocm_mxfp8_input(layer.wo_b)
    ):
        return None
    codes, scale = layer.akr.wo_a(attn_out.data, attn_out.scale)
    return quant_activation(codes, scale, attn_out.orig_dtype)


def wo_a_wo_b(layer, attn_out: QuantizedActivation) -> torch.Tensor | None:
    """wo_b(wo_a(attn_out)) with wo_a's bf16 output through the dense entry
    (its quantizer launch + GEMM), where that beats wo_a's MXFP8 epilogue +
    AITER's wo_b on the codes; None, having launched nothing, elsewhere."""
    st = layer.akr
    if (
        st.wo_b is None
        or st.want_codes
        or layer.gemm_rs is not None
        or attn_out.data.shape[0] < WO_B_MIN_ROWS
        or not wo_a_serves(layer, attn_out)
    ):
        return None
    # the entry decides on the row count, which wo_a's bf16 output shares
    if not covered(st.wo_b.op, st.wo_b.blocker(attn_out.data)):
        return None
    z_bf16 = st.wo_a_bf16(attn_out.data, attn_out.scale)
    return apply_lora_if_wrapped(layer.wo_b, z_bf16, st.wo_b(z_bf16))


def post_load(model, draft: bool) -> None:
    from amd_kernels.gemm import prepare_mxfp8_grouped_gemm

    from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention

    states = []
    for layer in model.modules():
        if not isinstance(layer, DeepseekV41ROCMAiterMLAAttention) or layer.akr is None:
            continue
        st = layer.akr
        st.sparse_mla = (
            ROUTES.on("sparse_mla")
            and layer._plain_fp8_kv
            and layer._use_aiter_sparse_mla
        )
        # Leave grouped wo_a on stock when LoRA-wrapped (no silent LoRA bypass).
        wo_a_has_lora = hasattr(layer.wo_a, "base_layer")
        w = getattr(layer.wo_a, "weight_preshuffled", None)
        scale = getattr(layer.wo_a, "weight_scale", None)
        if (
            ROUTES.on("wo_a")
            and not wo_a_has_lora
            and w is not None
            and scale is not None
        ):
            st.wo_a = prepared(
                "wo_a",
                prepare_mxfp8_grouped_gemm(w, scale, layer.n_local_groups),
            )
        wo_b_base = getattr(layer.wo_b, "base_layer", layer.wo_b)
        if (
            ROUTES.on("wo_b")
            and st.wo_a is not None
            and getattr(wo_b_base, "tp_size", 1) == 1
        ):
            st.wo_b = prepared("wo_b", mxfp8_linear(layer.wo_b))
            if st.wo_b is not None:
                st.wo_a_bf16 = prepare_mxfp8_grouped_gemm(
                    w, scale, layer.n_local_groups, mxfp8_out=False
                )
        states.append(st)
    logger.info(
        "amd_kernels attention: sparse_mla on %d, wo_a on %d of %d layers",
        sum(bool(st.sparse_mla) for st in states),
        sum(st.wo_a is not None for st in states),
        len(states),
    )
