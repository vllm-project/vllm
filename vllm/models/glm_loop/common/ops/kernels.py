# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSA attention kernels specialized for GLM-5.4."""

import torch

from vllm.models.deepseek_v32.common.kernels import (
    _INDEXER_CACHE_BLOCK_TILE,
    _INDEXER_CACHE_HEAD_TILE_BYTES,
    _fp8_quant_and_cache_write,
    _get_cos_sin,
    _rms_norm,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, tldevice, triton
from vllm.utils.deep_gemm import mqa_logits_use_mx_scales


@triton.jit
def _packed_ue8m0_quant(x, GROUPS: tl.constexpr):
    """Per-128 FP8 E4M3 codes of `x` `[GROUPS, 128]` and packed UE8M0 words.

    Matches `per_token_group_quant_fp8_packed_for_deepgemm` bit-exactly.
    """
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-10)
    bits = tl.maximum(amax / 448.0, 1e-10).to(tl.uint32, bitcast=True)
    exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.uint32)
    inv_scale = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    codes = tl.clamp(x * inv_scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
    shifts = (tl.arange(0, 4) * 8).to(tl.uint32)
    words = tl.sum(tl.reshape(exponent, (GROUPS // 4, 4)) << shifts[None, :], 1)
    return codes, words.to(tl.int32)


@triton.jit
def _mx_quant(x):
    """MXFP8 E4M3 codes of `x` `[GROUPS, 32]` and their UE8M0 exponents.

    Matches `mxfp8_e4m3_quantize` bit-exactly: amax's exponent minus 8, plus
    one when its mantissa exceeds 448's (1.75).
    """
    bits = tl.max(tl.abs(x), axis=1).to(tl.uint32, bitcast=True)
    biased = (bits >> 23).to(tl.int32)
    up = ((bits & 0x7FFFFF) > 0x600000).to(tl.int32)
    exponent = tl.where(biased != 0, tl.minimum(tl.maximum(biased - 8 + up, 0), 254), 0)
    inv_scale = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    codes = tl.clamp(x * inv_scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
    return codes, exponent.to(tl.uint8)


@triton.jit
def _mx_swizzled_offsets(token, group):
    """Byte offsets of the UE8M0 scales of `token` (< 128) and 32-blocks
    `group` in the F8_128x4 layout."""
    return (group // 4) * 512 + (token % 32) * 16 + (token // 32) * 4 + group % 4


# The step's token count and the scale-row pitch are only compared and
# multiplied: specializing them (== 1, % 16) would compile a variant at serving
# time for every eager step size warmup did not share.
@triton.jit(do_not_specialize=["num_tokens", "q_scale_mn"])
def _norm_rope_kernel(
    num_tokens,
    pos_ptr,
    # q_a RMSNorm -> FP8 q_c
    q_c_ptr,
    q_c_stride,
    q_rms_norm_w_ptr,
    q_rms_eps,
    q_out_ptr,
    q_scale_ptr,
    q_scale_mn,
    Q_DIM: tl.constexpr,
    # kv_a RMSNorm + k_pe RoPE
    kv_ptr,
    kv_stride,
    kv_rms_norm_w_ptr,
    kv_rms_eps,
    kv_out_ptr,
    kv_out_stride,
    kpe_ptr,
    kpe_stride,
    kpe_rope_cos_sin_cache_ptr,
    kpe_rope_cos_sin_cache_stride,
    kpe_out_ptr,
    kpe_out_stride,
    KV_DIM: tl.constexpr,
    KPE_HALF_ROT_DIM: tl.constexpr,
    # Index K LayerNorm + RoPE
    index_k_ptr,
    index_k_stride,
    index_k_layer_norm_w_ptr,
    index_k_layer_norm_bias_ptr,
    index_k_layer_norm_eps,
    index_k_rope_cos_sin_cache_ptr,
    index_k_rope_cos_sin_cache_stride,
    index_k_out_ptr,
    index_k_out_stride,
    INDEX_K_DIM: tl.constexpr,
    INDEX_K_HALF_ROT_DIM: tl.constexpr,
    # Caches
    slot_mapping_ptr,
    indexer_slot_mapping_ptr,
    indexer_cache_ptr,
    indexer_cache_scale_ptr,
    indexer_cache_block_size,
    indexer_cache_stride,
    INDEXER_CACHE_SHUFFLE: tl.constexpr,
    INDEXER_CACHE_BLOCK_TILE: tl.constexpr,
    INDEXER_CACHE_HEAD_TILE: tl.constexpr,
    INDEXER_CACHE_MX_SCALE: tl.constexpr,
    mla_cache_ptr,
    mla_cache_scale_ptr,
    mla_cache_rope_ptr,
    mla_cache_block_stride,
    mla_cache_entry_stride,
    MLA_CACHE_BLOCK_SIZE: tl.constexpr,
    KV_SCALE_IS_POW2: tl.constexpr,
    MLA_CACHE_NVFP4: tl.constexpr,
    MLA_CACHE_FP8_E4M3: tl.constexpr,
    mla_k_scale_ptr,
    # Top-K
    topk_indices_ptr,
    topk_indices_stride,
    TOPK: tl.constexpr,
    HAS_INDEXER: tl.constexpr,
    INDEX_ROPE_INTERLEAVE: tl.constexpr,
    USE_PDL: tl.constexpr,
    PID_OFFSET: tl.constexpr = 0,
    Q_BF16: tl.constexpr = False,
    Q_MX: tl.constexpr = False,
):
    tok_idx = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1) + PID_OFFSET
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    if pid == 2:
        groups: tl.constexpr = Q_DIM // 128
        words = tl.arange(0, groups // 4)
        if tok_idx >= num_tokens:
            # TMA padding rows of the packed scales; the last word row ends at
            # the last token.
            if not Q_BF16 and not Q_MX:
                tl.store(
                    q_scale_ptr + words * q_scale_mn + tok_idx,
                    0,
                    mask=words < groups // 4 - 1,
                )
            return
        # fused_norm_rope's RMSNorm on its 1-D load layout, so the reduction
        # (and every rounding of q_c) matches. The codes are stored through
        # 2-D offsets: a shared 1-D range would give the load the FP8 store's
        # wider layout and reorder the reduction.
        q_block = tl.arange(0, Q_DIM)
        q_mask = q_block < Q_DIM
        q_c = tl.load(q_c_ptr + tok_idx * q_c_stride + q_block, mask=q_mask, other=0.0)
        q_c_w = tl.load(q_rms_norm_w_ptr + q_block, mask=q_mask)
        # The unfused path rounds the normalized q_c to BF16 before its quant.
        q_c = _rms_norm(q_c, q_c_w, q_rms_eps, Q_DIM).to(tl.bfloat16)
        if Q_BF16:
            tl.store(q_out_ptr + tok_idx * Q_DIM + q_block, q_c)
        elif Q_MX:
            # MXFP8 with F8_128x4 scales (the low-latency GEMM's operand).
            mx_groups: tl.constexpr = Q_DIM // 32
            codes, exponents = _mx_quant(
                tl.reshape(q_c.to(tl.float32), (mx_groups, 32))
            )
            group = tl.arange(0, mx_groups)
            q_off = group[:, None] * 32 + tl.arange(0, 32)[None, :]
            tl.store(q_out_ptr + tok_idx * Q_DIM + q_off, codes)
            tl.store(q_scale_ptr + _mx_swizzled_offsets(tok_idx, group), exponents)
        else:
            codes, packed = _packed_ue8m0_quant(
                tl.reshape(q_c.to(tl.float32), (groups, 128)), groups
            )
            q_off = tl.arange(0, groups)[:, None] * 128 + tl.arange(0, 128)[None, :]
            tl.store(q_out_ptr + tok_idx * Q_DIM + q_off, codes)
            tl.store(q_scale_ptr + words * q_scale_mn + tok_idx, packed)
        return
    if tok_idx >= num_tokens:
        return

    if pid == 3:
        if not HAS_INDEXER:
            return
        offset = tl.arange(0, TOPK)
        tl.store(topk_indices_ptr + tok_idx * topk_indices_stride + offset, -1)
        return

    slot_idx = -1
    if slot_mapping_ptr is not None:
        slot_idx = tl.load(slot_mapping_ptr + tok_idx)

    if pid == 1:
        kv_block = tl.arange(0, KV_DIM)
        kv_c = tl.load(kv_ptr + tok_idx * kv_stride + kv_block)
        kv_c_w = tl.load(kv_rms_norm_w_ptr + kv_block)
        kv_c = _rms_norm(kv_c, kv_c_w, kv_rms_eps, KV_DIM)

        pos = tl.load(pos_ptr + tok_idx)
        cos, sin = _get_cos_sin(
            kpe_rope_cos_sin_cache_ptr,
            kpe_rope_cos_sin_cache_stride,
            pos,
            KPE_HALF_ROT_DIM,
        )
        dim_off = tl.arange(0, KPE_HALF_ROT_DIM)
        kpe_base = kpe_ptr + tok_idx * kpe_stride
        x1 = tl.load(kpe_base + dim_off * 2).to(tl.float32)
        x2 = tl.load(kpe_base + dim_off * 2 + 1).to(tl.float32)
        r1 = x1 * cos - x2 * sin
        r2 = x2 * cos + x1 * sin

        # The sparse MHA prefill reads the normalized latent and roped k_pe.
        tl.store(kv_out_ptr + tok_idx * kv_out_stride + kv_block, kv_c)
        kpe_out = kpe_out_ptr + tok_idx * kpe_out_stride
        tl.store(kpe_out + dim_off * 2, r1.to(kpe_out_ptr.dtype.element_ty))
        tl.store(kpe_out + dim_off * 2 + 1, r2.to(kpe_out_ptr.dtype.element_ty))

        if slot_idx < 0:
            return
        byte_base = (
            slot_idx // MLA_CACHE_BLOCK_SIZE * mla_cache_block_stride
            + slot_idx % MLA_CACHE_BLOCK_SIZE * mla_cache_entry_stride
        )
        if MLA_CACHE_NVFP4:
            # nvfp4_ds_mla (352 B/token): [256 e2m1x2 NoPE | 64 e4m3 RoPE |
            # 32 permuted e4m3 scales].
            kv_2d = tl.reshape(kv_c.to(tl.float32), (KV_DIM // 16, 16))
            amax = tl.max(tl.abs(kv_2d), axis=1, keep_dims=True)
            sf8 = tl.maximum(amax * (1.0 / 6.0), 0.001953125).to(tl.float8e4nv)
            q = kv_2d * (1.0 / sf8.to(tl.float32))
            even, odd = tl.split(tl.reshape(q, (KV_DIM // 2, 2)))
            packed = tl.inline_asm_elementwise(
                "{ .reg .b8 t; .reg .b32 w;"
                " cvt.rn.satfinite.e2m1x2.f32 t, $2, $1;"
                " mov.b32 w, {t, t, t, t}; and.b32 $0, w, 255; }",
                "=r,f,f",
                [even, odd],
                dtype=tl.int32,
                is_pure=True,
                pack=1,
            ).to(tl.uint8)
            tl.store(
                mla_cache_ptr + byte_base + tl.arange(0, KV_DIM // 2),
                packed.to(tl.float8e4nv, bitcast=True),
            )
            rope_base = mla_cache_ptr + byte_base + KV_DIM // 2
            tl.store(rope_base + dim_off * 2, r1.to(tl.float8e4nv))
            tl.store(rope_base + dim_off * 2 + 1, r2.to(tl.float8e4nv))
            sf_tile = tl.arange(0, KV_DIM // 16)
            sf_perm = 8 * (sf_tile % 4) + (sf_tile // 4)
            tl.store(
                mla_cache_ptr + byte_base + (KV_DIM // 2 + 64) + sf_perm,
                tl.reshape(sf8, (KV_DIM // 16,)),
            )
            return
        if MLA_CACHE_FP8_E4M3:
            # Uniform fp8_e4m3: [512 e4m3 NoPE | 64 e4m3 RoPE] scaled by k_scale.
            inv_scale = 1.0 / tl.load(mla_k_scale_ptr)
            tl.store(
                mla_cache_ptr + byte_base + kv_block,
                (kv_c.to(tl.float32) * inv_scale).to(tl.float8e4nv),
            )
            rope_base = mla_cache_ptr + byte_base + KV_DIM
            tl.store(rope_base + dim_off * 2, (r1 * inv_scale).to(tl.float8e4nv))
            tl.store(rope_base + dim_off * 2 + 1, (r2 * inv_scale).to(tl.float8e4nv))
            return
        # fp8_ds_mla: [512 fp8 NoPE | 4 fp32 pow2 scales | 64 bf16 RoPE].
        kv_2d = tl.reshape(kv_c, (KV_DIM // 128, 128))
        tile_amax = tl.max(tl.abs(kv_2d), axis=1, keep_dims=True)
        if KV_SCALE_IS_POW2:
            tile_scale = tl.maximum(tile_amax * (1.0 / 448.0), 1e-4)
            tile_scale = tl.math.exp2(tl.math.ceil(tl.math.log2(tile_scale)))
            quant = kv_2d / tile_scale
        else:
            tile_scale = tile_amax / 448.0
            inv_scale = 1.0 / tl.where(tile_scale > 0.0, tile_scale, 1.0)
            quant = tl.clamp(kv_2d * inv_scale, -448.0, 448.0)
        kv_c_fp8 = tl.reshape(quant.to(tl.float8e4nv), (KV_DIM,))
        tl.store(mla_cache_ptr + byte_base + kv_block, kv_c_fp8)
        tl.store(
            mla_cache_scale_ptr
            + byte_base // 4
            + KV_DIM // 4
            + tl.arange(0, KV_DIM // 128),
            tl.reshape(tile_scale, (KV_DIM // 128,)),
        )
        rope_dst = mla_cache_rope_ptr + byte_base // 2 + (KV_DIM // 2 + 8)
        tl.store(rope_dst + dim_off * 2, r1.to(tl.bfloat16))
        tl.store(rope_dst + dim_off * 2 + 1, r2.to(tl.bfloat16))
        return

    # pid == 0: index K LayerNorm + RoPE (+ optional materialized output / cache write).
    if not HAS_INDEXER or (slot_idx < 0 and index_k_out_ptr is None):
        return
    index_k_block = tl.arange(0, INDEX_K_DIM)
    index_k = tl.load(index_k_ptr + tok_idx * index_k_stride + index_k_block).to(
        tl.float32
    )
    index_k_w = tl.load(index_k_layer_norm_w_ptr + index_k_block).to(tl.float32)
    index_k_b = tl.load(index_k_layer_norm_bias_ptr + index_k_block).to(tl.float32)
    mean = tl.sum(index_k, axis=0) / INDEX_K_DIM
    diff = index_k - mean
    var = tl.sum(diff * diff, axis=0) / INDEX_K_DIM
    rstd = tl.rsqrt(var + index_k_layer_norm_eps)
    normed = (index_k - mean) * rstd * index_k_w + index_k_b

    pos = tl.load(pos_ptr + tok_idx)
    in_rope = index_k_block < 2 * INDEX_K_HALF_ROT_DIM
    if INDEX_ROPE_INTERLEAVE:
        cos_idx = index_k_block // 2
        partner_offs = tl.where(in_rope, index_k_block ^ 1, index_k_block)
        sign = tl.where(index_k_block % 2 == 0, -1.0, 1.0)
    else:
        cos_idx = index_k_block % INDEX_K_HALF_ROT_DIM
        partner_offs = tl.where(
            in_rope, index_k_block ^ INDEX_K_HALF_ROT_DIM, index_k_block
        )
        sign = tl.where(index_k_block < INDEX_K_HALF_ROT_DIM, -1.0, 1.0)
    rope_row = index_k_rope_cos_sin_cache_ptr + pos * index_k_rope_cos_sin_cache_stride
    cos_full = tl.load(rope_row + cos_idx, mask=in_rope, other=1.0).to(tl.float32)
    sin_full = tl.load(
        rope_row + INDEX_K_HALF_ROT_DIM + cos_idx, mask=in_rope, other=0.0
    ).to(tl.float32)
    raw_partner = tl.load(index_k_ptr + tok_idx * index_k_stride + partner_offs).to(
        tl.float32
    )
    w_partner = tl.load(index_k_layer_norm_w_ptr + partner_offs).to(tl.float32)
    b_partner = tl.load(index_k_layer_norm_bias_ptr + partner_offs).to(tl.float32)
    normed_partner = (raw_partner - mean) * rstd * w_partner + b_partner
    roped = normed * cos_full + sign * normed_partner * sin_full
    result = tl.where(in_rope, roped, normed)

    if index_k_out_ptr is not None:
        tl.store(
            index_k_out_ptr + tok_idx * index_k_out_stride + index_k_block,
            result.to(index_k_out_ptr.dtype.element_ty),
        )
    if slot_idx < 0:
        return

    index_slot = tl.load(indexer_slot_mapping_ptr + tok_idx)
    _fp8_quant_and_cache_write(
        result,
        index_k_block < INDEX_K_DIM,
        index_slot,
        indexer_cache_ptr,
        indexer_cache_scale_ptr,
        indexer_cache_block_size,
        indexer_cache_stride,
        index_k_block,
        INDEX_K_DIM,
        INDEXER_CACHE_SHUFFLE,
        INDEXER_CACHE_BLOCK_TILE,
        INDEXER_CACHE_HEAD_TILE,
        INDEXER_CACHE_MX_SCALE,
        448.0,
        False,
    )


def norm_rope_quant(
    positions: torch.Tensor,
    q_c: torch.Tensor,
    q_rms_norm_w: torch.Tensor,
    q_rms_eps: float,
    kv_c: torch.Tensor,
    kv_rms_norm_w: torch.Tensor,
    kv_rms_eps: float,
    k_pe: torch.Tensor,
    k_rope_cos_sin_cache: torch.Tensor,
    topk_indices_buffer: torch.Tensor,
    kv_c_out: torch.Tensor,
    k_pe_out: torch.Tensor,
    mla_kv_cache: torch.Tensor | None,
    slot_mapping: torch.Tensor | None,
    index_k: torch.Tensor | None = None,
    index_k_layer_norm_w: torch.Tensor | None = None,
    index_k_layer_norm_bias: torch.Tensor | None = None,
    index_k_layer_norm_eps: float = 1e-6,
    index_k_rope_cos_sin_cache: torch.Tensor | None = None,
    indexer_k_cache: torch.Tensor | None = None,
    indexer_slot_mapping: torch.Tensor | None = None,
    indexer_cache_shuffled: bool = False,
    index_rope_interleave: bool = False,
    mla_kv_cache_dtype: str = "fp8_ds_mla",
    mla_k_scale: torch.Tensor | None = None,
    part: str = "all",
    index_k_out: torch.Tensor | None = None,
    *,
    kv_scale_is_pow2: bool = True,
    q_bf16: bool = False,
    q_mx: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`fused_norm_rope` for a quantized MLA cache.

    `part` "q" runs only the `q_c` normalization and quantization (and the
    Top-K reset), "kv" only the rest, so the two can run on separate streams.

    Returns the normalized `q_c` already quantized for DeepGEMM: FP8 codes
    and packed UE8M0 per-128 scales, as `q_b_proj` and the indexer's
    `wq_b` would have computed from the BF16 `q_c`. With `q_bf16`, return
    the normalized BF16 rows and empty scales for shared MXFP8 quantization.
    With `q_mx` (at most 128 tokens), return MXFP8 codes and F8_128x4 UE8M0
    scales (uint8, padding rows unwritten), as
    `mxfp8_e4m3_quantize(..., is_sf_swizzled_layout=True)` of the BF16 rows.
    Everything else is written as `fused_norm_rope` writes it.
    """
    num_tokens, q_dim = q_c.shape
    kv_dim = kv_c.shape[-1]
    assert q_dim % 512 == 0 and kv_dim == 512
    device = q_c.device
    scale_mn = (num_tokens + 3) // 4 * 4
    q_out = torch.empty(
        (num_tokens, q_dim),
        dtype=torch.bfloat16 if q_bf16 else torch.float8_e4m3fn,
        device=device,
    )
    assert not (q_bf16 and q_mx) and (not q_mx or num_tokens <= 128)
    q_scale = (
        torch.empty(0, dtype=torch.int32, device=device)
        if q_bf16
        else torch.empty(128 * q_dim // 32, dtype=torch.uint8, device=device)
        if q_mx
        else torch.empty_strided(
            (num_tokens, q_dim // 512), (1, scale_mn), dtype=torch.int32, device=device
        )
    )
    if scale_mn == 0:
        return q_out, q_scale

    if mla_kv_cache is None:
        slot_mapping = None
    is_fp8_e4m3 = mla_kv_cache is not None and mla_kv_cache_dtype in ("fp8", "fp8_e4m3")
    if is_fp8_e4m3:
        assert mla_k_scale is not None
    if mla_kv_cache is not None:
        u8_cache = mla_kv_cache.view(torch.uint8)
        mla_block_size = u8_cache.shape[1]
        mla_block_stride = u8_cache.stride(0)
        mla_entry_stride = u8_cache.stride(1)
    else:
        u8_cache = torch.empty(0, dtype=torch.uint8, device=device)
        mla_block_size, mla_block_stride, mla_entry_stride = 1, 0, 0

    if indexer_k_cache is not None and slot_mapping is not None:
        if indexer_slot_mapping is None:
            indexer_slot_mapping = slot_mapping
        idx_mx_scale = mqa_logits_use_mx_scales()
        idx_scale_view = indexer_k_cache.view(torch.uint8).view(
            torch.int32 if idx_mx_scale else torch.float32
        )
        idx_block_size = indexer_k_cache.shape[1]
        idx_stride = indexer_k_cache.stride(0)
        idx_cache = indexer_k_cache.view(torch.float8_e4m3fn)
        idx_head_tile = _INDEXER_CACHE_HEAD_TILE_BYTES // idx_cache.element_size()
    else:
        assert index_k is None or slot_mapping is None
        idx_cache = u8_cache.view(torch.float8_e4m3fn)
        idx_scale_view = u8_cache.view(torch.float32)
        # Never read: index K is written only for tokens with a cache slot.
        indexer_slot_mapping = positions
        idx_mx_scale, idx_block_size, idx_stride = False, 1, 0
        idx_head_tile = _INDEXER_CACHE_HEAD_TILE_BYTES
    write_topk = index_k is not None
    if index_k is None:
        index_k = k_pe
        index_k_layer_norm_w = index_k_layer_norm_bias = kv_rms_norm_w
        index_k_rope_cos_sin_cache = k_rope_cos_sin_cache
    assert index_k_rope_cos_sin_cache is not None
    topk = topk_indices_buffer.shape[-1]
    index_k_dim = index_k.shape[-1]
    assert topk & (topk - 1) == 0 and index_k_dim & (index_k_dim - 1) == 0

    use_pdl = current_platform.is_arch_support_pdl()
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
    programs, offset = {"all": (4, 0), "q": (2, 2), "kv": (2, 0)}[part]
    _norm_rope_kernel[(scale_mn, programs)](
        num_tokens,
        positions,
        q_c,
        q_c.stride(0),
        q_rms_norm_w,
        q_rms_eps,
        q_out,
        q_scale,
        scale_mn,
        q_dim,
        kv_c,
        kv_c.stride(0),
        kv_rms_norm_w,
        kv_rms_eps,
        kv_c_out,
        kv_c_out.stride(0),
        k_pe,
        k_pe.stride(0),
        k_rope_cos_sin_cache,
        k_rope_cos_sin_cache.stride(0),
        k_pe_out,
        k_pe_out.stride(0),
        kv_dim,
        k_rope_cos_sin_cache.shape[-1] // 2,
        index_k,
        index_k.stride(0),
        index_k_layer_norm_w,
        index_k_layer_norm_bias,
        index_k_layer_norm_eps,
        index_k_rope_cos_sin_cache,
        index_k_rope_cos_sin_cache.stride(0),
        index_k_out,
        index_k_out.stride(0) if index_k_out is not None else 0,
        index_k_dim,
        index_k_rope_cos_sin_cache.shape[-1] // 2,
        slot_mapping,
        indexer_slot_mapping,
        idx_cache,
        idx_scale_view,
        idx_block_size,
        idx_stride,
        indexer_cache_shuffled,
        _INDEXER_CACHE_BLOCK_TILE,
        idx_head_tile,
        idx_mx_scale,
        u8_cache.view(torch.float8_e4m3fn),
        u8_cache.view(torch.float32),
        u8_cache.view(torch.bfloat16),
        mla_block_stride,
        mla_entry_stride,
        mla_block_size,
        kv_scale_is_pow2,
        mla_kv_cache_dtype == "nvfp4_ds_mla",
        is_fp8_e4m3,
        mla_k_scale if mla_k_scale is not None else u8_cache.view(torch.float32),
        topk_indices_buffer,
        topk_indices_buffer.stride(0),
        topk,
        HAS_INDEXER=write_topk,
        INDEX_ROPE_INTERLEAVE=index_rope_interleave,
        USE_PDL=use_pdl,
        PID_OFFSET=offset,
        Q_BF16=q_bf16,
        Q_MX=q_mx,
        # fused_norm_rope's warp count, so the RMSNorm reductions round alike.
        num_warps=4,
        **pdl_kwargs,
    )
    return q_out, q_scale


def fused_q_into(
    positions: torch.Tensor,
    q_pe: torch.Tensor,
    rope_cache: torch.Tensor,
    query: torch.Tensor,
    index_q: torch.Tensor | None,
    index_rope_cache: torch.Tensor | None,
    index_weights: torch.Tensor | None,
    index_weights_scale: float,
    index_rope_interleave: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """`fused_q` for a BF16 MLA query, writing RoPE'd `q_pe` into `query`.

    `query` is the `[tokens, heads, rope_dim]` RoPE slice of the padded
    MLA query. Returns the indexer's FP8 query and weights, or `None`s.
    """
    from vllm.models.deepseek_v32.nvidia.ops.fused_q_cutedsl import (
        fused_q_cutedsl,
    )

    has_indexer = index_q is not None
    if has_indexer:
        index_q_fp8 = torch.empty_like(index_q, dtype=torch.float8_e4m3fn)
        index_weights_out = torch.empty_like(index_weights, dtype=torch.float32)
    else:
        index_q = index_q_fp8 = index_weights = index_weights_out = q_pe
        index_rope_cache = rope_cache
    fused_q_cutedsl(
        positions,
        q_pe,
        rope_cache,
        q_pe,
        q_pe,
        query,
        index_q,
        index_rope_cache,
        index_weights,
        index_weights_scale,
        1.0,
        index_q_fp8,
        index_weights_out,
        has_indexer=has_indexer,
        index_rope_interleave=index_rope_interleave,
        quantize_mqa=False,
    )
    if not has_indexer:
        return None, None
    return index_q_fp8, index_weights_out


@triton.jit
def _merge_banks_kernel(
    out_ptr,
    a_ptr,
    a_lse_ptr,
    b_ptr,
    b_lse_ptr,
    a_token_stride,
    a_head_stride,
    a_lse_token_stride,
    a_lse_head_stride,
    b_token_stride,
    b_head_stride,
    b_lse_token_stride,
    b_lse_head_stride,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    cols = tl.arange(0, DIM)
    a_lse = tl.load(a_lse_ptr + token * a_lse_token_stride + head * a_lse_head_stride)
    b_lse = tl.load(b_lse_ptr + token * b_lse_token_stride + head * b_lse_head_stride)
    a = tl.load(a_ptr + token * a_token_stride + head * a_head_stride + cols)
    b = tl.load(b_ptr + token * b_token_stride + head * b_head_stride + cols)
    # Either kernel marks an empty bank with an infinite LSE.
    a_lse = tl.where(a_lse == float("inf"), float("-inf"), a_lse)
    b_lse = tl.where(b_lse == float("inf"), float("-inf"), b_lse)
    m = tl.maximum(a_lse, b_lse)
    if m == float("-inf"):
        merged = a.to(tl.float32)
    else:
        a_se = tldevice.exp(a_lse - m)
        b_se = tldevice.exp(b_lse - m)
        se = a_se + b_se
        merged = a.to(tl.float32) * tl.math.div_rn(a_se, se) + b.to(
            tl.float32
        ) * tl.math.div_rn(b_se, se)
    tl.store(out_ptr + (token * HEADS + head) * DIM + cols, merged.to(tl.bfloat16))


def merge_banks(
    a: torch.Tensor, a_lse: torch.Tensor, b: torch.Tensor, b_lse: torch.Tensor
) -> torch.Tensor:
    """Softmax merge of two attention banks by their LSE, as
    `merge_attn_states`, reading strided (e.g. head-sliced) inputs.

    `a`/`b` are `[tokens, heads, dim]` with a unit last stride and
    `a_lse`/`b_lse` `[tokens, heads]`. Returns a contiguous
    `[tokens, heads, dim]` BF16 tensor.
    """
    tokens, heads, dim = a.shape
    assert b.shape == a.shape and a.stride(-1) == b.stride(-1) == 1
    out = torch.empty((tokens, heads, dim), dtype=torch.bfloat16, device=a.device)
    if tokens:
        _merge_banks_kernel[(tokens, heads)](
            out,
            a,
            a_lse,
            b,
            b_lse,
            a.stride(0),
            a.stride(1),
            *a_lse.stride(),
            b.stride(0),
            b.stride(1),
            *b_lse.stride(),
            HEADS=heads,
            DIM=dim,
            num_warps=2,
        )
    return out


@triton.jit(do_not_specialize=["rows"])
def _pack_union_kernel(
    indices_ptr,
    union_ptr,
    mask_ptr,
    length_ptr,
    keys_ptr,
    rows,
    indices_stride,
    width,
    union_stride,
    GROUP: tl.constexpr,
    LANES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    group = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, LANES)
    slot = lane // width
    row = group * GROUP + slot
    valid_lane = (slot < GROUP) & (row < rows)
    index = tl.load(
        indices_ptr + row * indices_stride + lane % width,
        mask=valid_lane,
        other=-1,
    )
    # (index, slot) keys sort each index's tokens next to each other; empty
    # lanes sort last.
    keys = tl.where(index >= 0, (index << 2) | slot, 0x7FFFFFFF)
    keys = tl.sort(keys)
    scratch = keys_ptr + group * (LANES + 4)
    tl.store(scratch + lane, keys)
    tl.store(scratch + LANES + tl.arange(0, 4), 0x7FFFFFFF)
    tl.debug_barrier()
    value = keys >> 2
    previous = tl.load(scratch + lane - 1, mask=lane > 0, other=-1) >> 2
    starts = (keys != 0x7FFFFFFF) & (value != previous)
    SPAN: tl.constexpr = 4 // GROUP
    bits = ((1 << SPAN) - 1) << ((keys & 3) * SPAN)
    for step in tl.static_range(1, GROUP):
        nxt = tl.load(scratch + lane + step)
        bits |= tl.where(
            (nxt >> 2) == value, ((1 << SPAN) - 1) << ((nxt & 3) * SPAN), 0
        )
    position = tl.cumsum(starts.to(tl.int32), 0) - 1
    length = tl.sum(starts.to(tl.int32), 0)
    tl.store(union_ptr + group * union_stride + position, value, mask=starts)
    tl.store(mask_ptr + group * union_stride + position, bits.to(tl.uint8), mask=starts)
    tail = length + tl.arange(0, BLOCK)
    padded = (length + BLOCK - 1) // BLOCK * BLOCK
    tl.store(union_ptr + group * union_stride + tail, -1, mask=tail < padded)
    tl.store(mask_ptr + group * union_stride + tail, 0, mask=tail < padded)
    tl.store(length_ptr + group, length)


# Rows of bitmap scratch per group slot above which pack_union sorts instead.
_UNION_BITMAP_BYTES = 256 << 20


def pack_union(
    indices: torch.Tensor, group: int = 4, block: int = 64, rows: int | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sorted union of the top-k rows of every `group` consecutive tokens.

    `indices` is `[tokens, width]` int32 with -1 for empty lanes and no
    repeats within a row. Returns `union [groups, U]` int32 (-1 past each
    group's length, rounded up to `block`), `mask [groups, U]` uint8 whose
    four bits split a packed query row's heads in quarters, so token
    `group * g + s` (`group` 2 or 4) owns the `4 // group` bits from
    `s * 4 // group`, and the lengths `[groups]` int32. `U` is
    `group * width` rounded up to `block`.

    With `rows` (an exclusive bound on the indices), each token's indices are
    set in a bitmap and every group's bitmaps are compacted in order: linear in
    the indices' range, against the sort's `n log^2 n`.
    """
    tokens, width = indices.shape
    groups = triton.cdiv(tokens, group)
    lanes = triton.next_power_of_2(group * width)
    columns = triton.cdiv(group * width, block) * block
    union = indices.new_empty((groups, columns))
    mask = torch.empty((groups, columns), dtype=torch.uint8, device=indices.device)
    length = indices.new_empty((groups,))
    words = triton.cdiv(rows, 32) if rows is not None else 0
    if rows is not None and groups * group * words * 4 <= _UNION_BITMAP_BYTES:
        bits = indices.new_zeros((groups * group, words))
        bounds = indices.new_empty((groups, 2))
        _union_bits_kernel[(groups,)](
            indices, bits, bounds, tokens, indices.stride(0), width, words,
            GROUP=group, LANES=lanes, num_warps=16,
        )  # fmt: skip
        _union_compact_kernel[(groups,)](
            bits, bounds, union, mask, length, words, columns,
            GROUP=group, CHUNK=1024, BLOCK=block, num_warps=4,
        )  # fmt: skip
        return union, mask, length
    keys = indices.new_empty((groups, lanes + 4))
    _pack_union_kernel[(groups,)](
        indices,
        union,
        mask,
        length,
        keys,
        tokens,
        indices.stride(0),
        width,
        columns,
        GROUP=group,
        LANES=lanes,
        BLOCK=block,
        num_warps=16,
    )
    return union, mask, length


@triton.jit
def _quant_moe_input_kernel(
    x_ptr,
    codes_ptr,
    scale_ptr,
    words_ptr,
    tokens,
    words_mn,
    WORDS: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    w = tl.program_id(1)
    lanes = tl.arange(0, 512)
    offset = token * WORDS * 512 + w * 512
    x = tl.reshape(tl.load(x_ptr + offset + lanes).to(tl.float32), (4, 128))
    codes, word = _packed_ue8m0_quant(x, 4)
    tl.store(codes_ptr + offset + lanes, tl.reshape(codes, (512,)))
    tl.store(words_ptr + w * words_mn + token + tl.arange(0, 1), word)
    exponent = (tl.reshape(word, (1,)) >> (tl.arange(0, 4) * 8)) & 0xFF
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    tl.store(scale_ptr + (w * 4 + tl.arange(0, 4)) * tokens + token, scale)


def quant_moe_input(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-128 UE8M0 FP8 codes of `x` `[tokens, hidden]` with both scale
    layouts its consumers take: FP32 `[hidden / 128, tokens]` for the
    TRTLLM-Gen MoE and DeepGEMM's packed words for the shared expert.

    The codes and scales equal `per_token_group_quant_fp8(column_major_scales,
    use_ue8m0)` and `per_token_group_quant_fp8_packed_for_deepgemm`.
    """
    tokens, hidden = x.shape
    groups = hidden // 128
    assert hidden % 512 == 0 and x.is_contiguous()
    codes = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scale = torch.empty((groups, tokens), dtype=torch.float32, device=x.device)
    words_mn = (tokens + 3) // 4 * 4
    words = torch.empty_strided(
        (tokens, groups // 4), (1, words_mn), dtype=torch.int32, device=x.device
    )
    if tokens:
        _quant_moe_input_kernel[(tokens, groups // 4)](
            x, codes, scale, words, tokens, words_mn, WORDS=groups // 4, num_warps=4
        )
    return codes, scale, words


@triton.jit
def _finalize_routes_kernel(
    out_ptr,
    rows_ptr,
    permute_ptr,
    weights_ptr,
    shared_ptr,
    hidden,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
    SPLIT: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    shared = tl.load(shared_ptr + token * hidden + cols).to(tl.float32)
    if SPLIT == 0:
        acc = shared
        for k in tl.static_range(TOP_K):
            row = tl.load(permute_ptr + token * TOP_K + k).to(tl.int64)
            weight = tl.load(weights_ptr + token * TOP_K + k).to(tl.float32)
            acc += weight * tl.load(rows_ptr + row * hidden + cols).to(tl.float32)
    else:
        # Group g sums k = g, g + SPLIT, ...; the partials add in group order.
        acc = tl.zeros([BLOCK], tl.float32)
        for g in tl.static_range(SPLIT):
            part = tl.zeros([BLOCK], tl.float32)
            for k in tl.static_range(g, TOP_K, SPLIT):
                row = tl.load(permute_ptr + token * TOP_K + k).to(tl.int64)
                weight = tl.load(weights_ptr + token * TOP_K + k).to(tl.float32)
                part += weight * tl.load(rows_ptr + row * hidden + cols).to(tl.float32)
            if g == 0:
                acc = part
            else:
                acc += part
        acc = acc.to(tl.bfloat16).to(tl.float32) + shared
    tl.store(out_ptr + token * hidden + cols, acc.to(tl.bfloat16))


def finalize_routes(
    rows: torch.Tensor,
    permute: torch.Tensor,
    weights: torch.Tensor,
    shared: torch.Tensor,
    out: torch.Tensor | None = None,
    stock_order: bool = False,
) -> torch.Tensor:
    """`shared + sum_k weights[t, k] * rows[permute[t, k]]` summed in FP32 and
    rounded once: TRTLLM-Gen's unfinalized GEMM2 rows plus the shared expert.

    With `stock_order`, bit for bit what TRTLLM-Gen's small-batch finalize
    followed by a BF16 `+ shared` makes: k summed in `ceil(top_k / 4)`
    (rounded up to a power of two) strided groups whose partials add in group
    order, rounded to BF16 before the shared output is added. TRTLLM-Gen
    finalizes so while `ceil(hidden / 256) * tokens < 1184` (top-k 5-64).
    """
    tokens, hidden = shared.shape
    top_k = weights.shape[-1]
    if out is None:
        out = torch.empty_like(shared)
    block = 1024
    assert hidden % block == 0
    split = 0
    if stock_order:
        split = 1
        while split * 4 < top_k:
            split *= 2
    if tokens:
        _finalize_routes_kernel[(tokens, hidden // block)](
            out, rows, permute, weights, shared, hidden,
            TOP_K=top_k, BLOCK=block, SPLIT=split, num_warps=4,
        )  # fmt: skip
    return out


@triton.jit(do_not_specialize=["rows", "words"])
def _union_bits_kernel(
    indices_ptr,
    bits_ptr,
    range_ptr,
    rows,
    indices_stride,
    width,
    words,
    GROUP: tl.constexpr,
    LANES: tl.constexpr,
):
    group = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, LANES)
    slot = lane // width
    row = group * GROUP + slot
    index = tl.load(
        indices_ptr + row * indices_stride + lane % width,
        mask=(slot < GROUP) & (row < rows),
        other=-1,
    )
    valid = index >= 0
    plane = bits_ptr + (group * GROUP + slot) * words
    tl.atomic_or(plane + index // 32, 1 << (index % 32), mask=valid, sem="relaxed")
    tl.store(range_ptr + group * 2, tl.min(tl.where(valid, index, 0x7FFFFFFF), 0))
    tl.store(range_ptr + group * 2 + 1, tl.max(tl.where(valid, index, -1), 0))


@triton.jit(do_not_specialize=["words"])
def _union_compact_kernel(
    bits_ptr,
    range_ptr,
    union_ptr,
    mask_ptr,
    length_ptr,
    words,
    union_stride,
    GROUP: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    group = tl.program_id(0).to(tl.int64)
    first = tl.load(range_ptr + group * 2)
    last = tl.load(range_ptr + group * 2 + 1)
    bit = tl.arange(0, 32)
    word = tl.arange(0, CHUNK // 32)
    length = tl.full((), 0, tl.int32)
    SPAN: tl.constexpr = 4 // GROUP
    if last >= 0:
        for start in range(first // 32 * 32, last + 1, CHUNK):
            w = start // 32 + word
            members = tl.zeros((CHUNK // 32, 32), dtype=tl.int32)
            for s in tl.static_range(GROUP):
                plane = tl.load(
                    bits_ptr + (group * GROUP + s) * words + w,
                    mask=w < words,
                    other=0,
                )
                members |= ((plane[:, None] >> bit[None, :]) & 1) * (
                    ((1 << SPAN) - 1) << (s * SPAN)
                )
            members = tl.reshape(members, (CHUNK,))
            present = members != 0
            position = length + tl.cumsum(present.to(tl.int32), 0) - 1
            out = group * union_stride + position
            tl.store(union_ptr + out, start + tl.arange(0, CHUNK), mask=present)
            tl.store(mask_ptr + out, members.to(tl.uint8), mask=present)
            length += tl.sum(present.to(tl.int32), 0)
    tail = length + tl.arange(0, BLOCK)
    padded = (length + BLOCK - 1) // BLOCK * BLOCK
    tl.store(union_ptr + group * union_stride + tail, -1, mask=tail < padded)
    tl.store(mask_ptr + group * union_stride + tail, 0, mask=tail < padded)
    tl.store(length_ptr + group, length)


@triton.jit
def _route_padding_kernel(
    logits_ptr,
    order_ptr,
    rows,
    padding,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    CHUNK: tl.constexpr,
):
    # Row indices only over all rows; the logits move CHUNK rows at a time, so
    # the registers (and local memory) do not grow with the row count.
    index = tl.arange(0, BLOCK)
    valid = index < rows
    first = tl.load(logits_ptr + index * WIDTH, mask=valid, other=padding)
    real = valid & (first != padding)
    count = tl.sum(real.to(tl.int32))
    tl.store(order_ptr + tl.cumsum(real.to(tl.int32), 0) - 1, index, mask=real)
    pad = valid & ~real & (count > 0)
    turn = (tl.cumsum(pad.to(tl.int32), 0) - 1) % tl.maximum(count, 1)
    tl.store(order_ptr + BLOCK + index, turn, mask=pad)
    tl.debug_barrier()
    columns = tl.arange(0, WIDTH)
    for start in range(0, BLOCK, CHUNK):
        row = start + tl.arange(0, CHUNK)
        head = tl.load(logits_ptr + row * WIDTH, mask=row < rows, other=padding)
        moved = (row < rows) & (head == padding) & (count > 0)
        turn_row = tl.load(order_ptr + BLOCK + row, mask=moved, other=0)
        source = tl.load(order_ptr + turn_row, mask=moved, other=0)
        values = tl.load(
            logits_ptr + source[:, None] * WIDTH + columns[None, :],
            mask=moved[:, None],
        )
        tl.store(
            logits_ptr + row[:, None] * WIDTH + columns[None, :],
            values,
            mask=moved[:, None],
        )


def route_padding_like_real_rows(logits: torch.Tensor, padding: float) -> None:
    """Give rows of `logits` marked `padding` (column 0) the logits of real
    rows, in turn, in place; unchanged when no row is real."""
    rows, width = logits.shape
    assert logits.is_contiguous() and width & (width - 1) == 0
    block = triton.next_power_of_2(rows)
    order = torch.empty(2 * block, dtype=torch.int32, device=logits.device)
    _route_padding_kernel[(1,)](
        logits, order, rows, padding, WIDTH=width, BLOCK=block,
        CHUNK=min(block, 16), num_warps=8,
    )  # fmt: skip


_side_streams: dict[int, torch.cuda.Stream] = {}
_pcp_comm_streams: dict[int, torch.cuda.Stream] = {}


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    """The device's one side stream for work overlapping the main stream."""
    index = (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    if index not in _side_streams:
        _side_streams[index] = torch.cuda.Stream(device=index)
    return _side_streams[index]


def _pcp_comm_stream(device: torch.device) -> torch.cuda.Stream:
    """Dedicated stream for overlapping PCP KV all-gathers with Q projections."""
    index = (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    if index not in _pcp_comm_streams:
        _pcp_comm_streams[index] = torch.cuda.Stream(device=index)
    return _pcp_comm_streams[index]
