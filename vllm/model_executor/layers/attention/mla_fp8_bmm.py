# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM100/SM103 FP8-weight MLA BMM kernels with fused epilogues.

Preserves 128x128 block-quantized FP8 ``kv_b_proj`` weights as zero-copy FP8
views (eliminating 2.53 GiB/GPU of BF16 ``W_UK_T`` + ``W_UV`` copies across 81
layers on GLM-5.3) and fuses downstream quantization directly into register
epilogues:

1. ``mla_fp8_w_uv_bmm_fused_ue8m0``:
   ``attn_out [M, H, L] (BF16) @ W_UV_fp8 [H, V, L]^T (FP8 128x128)``
   with fused 128-element UE8M0 FP8 quantization packed in DeepGEMM's
   MN-major, TMA-aligned ``int32`` layout for ``apply_prequantized_fp8_ue8m0``
   on ``o_proj``. Since ``V = 128`` is exactly one quantization group of
   ``o_proj`` (``K = H * V = 16384 = 128 * 128``), head ``h`` maps 1-to-1 to
   quant group ``g = h``, eliminating all 81 critical-path
   ``_per_token_group_quant_fp8_packed`` launches and BF16 output round-trips.

2. ``mla_fp8_w_uk_bmm``:
   ``q_nope [M, H, P] (BF16) @ W_UK_fp8 [H, P, L] (FP8 128x128)``
   with optional fused scalar-scaled FP8 epilogue writing directly into
   ``mqa_q[:, :, :L]`` (strided by ``L + R = 576``), eliminating BF16
   ``ql_nope`` allocation/write/re-read in ``fused_q``.
"""

from __future__ import annotations

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.quant_utils import get_fp8_min_max
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

_BLOCK_SIZE = 128
_HALF_BLOCK = 64


def _upcast_e8m0_u8_to_fp32(scale: torch.Tensor) -> torch.Tensor:
    exp_bits = scale.view(torch.uint8).to(torch.int32)
    return (exp_bits << 23).view(torch.float32).contiguous()


def _unpack_fp8_block_scales_to_f32(
    ws: torch.Tensor,
    n_rows: int,
    k_cols: int,
) -> torch.Tensor | None:
    """Unpack 128x128 block weight scales into contiguous FP32 ``[nb_m, nb_k]``.

    Handles:
      - Plain FP32 block scales ``(nb_m, nb_k)`` or row-expanded ``(n_rows, nb_k)``
      - Raw E8M0 / uint8 block scales ``(nb_m, nb_k)`` or ``(n_rows, nb_k)``
      - DeepGEMM SM100+ int32-packed UE8M0 scales ``(n_rows, ceil(nb_k / 4))``
        or ``(nb_m, ceil(nb_k / 4))``
    """
    nb_m = n_rows // _BLOCK_SIZE
    nb_k = k_cols // _BLOCK_SIZE
    nb_k_packed = (nb_k + 3) // 4

    if ws.ndim != 2:
        return None

    if ws.dtype == torch.float32:
        if ws.shape == (nb_m, nb_k):
            return ws.contiguous()
        if ws.shape == (n_rows, nb_k):
            return ws[::_BLOCK_SIZE, :].contiguous()
        return None

    if ws.dtype in (torch.float8_e8m0fnu, torch.uint8):
        if ws.shape == (nb_m, nb_k):
            return _upcast_e8m0_u8_to_fp32(ws)
        if ws.shape == (n_rows, nb_k):
            return _upcast_e8m0_u8_to_fp32(ws[::_BLOCK_SIZE, :])
        return None

    if ws.dtype == torch.int32:
        if ws.shape == (n_rows, nb_k_packed):
            packed = ws[::_BLOCK_SIZE, :].contiguous()
        elif ws.shape == (nb_m, nb_k_packed):
            packed = ws.contiguous()
        else:
            return None
        unpacked = torch.empty(
            (nb_m, nb_k_packed, 4), dtype=torch.int32, device=ws.device
        )
        for i in range(4):
            unpacked[:, :, i] = ((packed >> (i * 8)) & 0xFF) << 23
        return (
            unpacked.reshape(nb_m, nb_k_packed * 4)[:, :nb_k]
            .view(torch.float32)
            .contiguous()
        )

    return None


def extract_fp8_block_mla_weights(
    kv_b_proj: torch.nn.Module,
    num_heads: int,
    qk_nope_head_dim: int,
    v_head_dim: int,
    kv_lora_rank: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Extract zero-copy FP8 ``(W_UK_fp8, W_UK_scale, W_UV_fp8, W_UV_scale)``.

    Returns ``None`` if ``kv_b_proj`` is not a compatible 128x128 block-FP8
    linear layer or ``VLLM_MLA_FP8_BMM_FUSED`` is disabled.

    Supports both 128-row-aligned heads (e.g. DeepSeek-V3: ``H=128, P=128, V=128``)
    and 64-row half-block-aligned heads (e.g. GLM-5.3: ``H=64, P=192, V=256``),
    expanding block scales along the row axis by 2x into exact 64-row half-block
    scales (~4 KB/layer) with zero weight copy.

    Shapes returned (zero-copy views into ``kv_b_proj.weight``):
      - ``W_UK_fp8``:   ``[N, P, L]`` FP8 E4M3FN, strides ``((P+V)*L, L, 1)``
      - ``W_UK_scale``: ``[N, P // 64, L // 128]`` FP32 contiguous
      - ``W_UV_fp8``:   ``[N, V, L]`` FP8 E4M3FN, strides ``((P+V)*L, L, 1)``
      - ``W_UV_scale``: ``[N, V // 64, L // 128]`` FP32 contiguous
    """
    if not envs.VLLM_MLA_FP8_BMM_FUSED or not current_platform.is_cuda():
        return None
    n_rows = num_heads * (qk_nope_head_dim + v_head_dim)
    if (
        qk_nope_head_dim % _HALF_BLOCK != 0
        or v_head_dim % _HALF_BLOCK != 0
        or kv_lora_rank % _BLOCK_SIZE != 0
        or n_rows % _BLOCK_SIZE != 0
    ):
        return None
    # Skip LoRA-wrapped kv_b_proj so LoRA adapters remain intact on BF16 path.
    if hasattr(kv_b_proj, "base_layer"):
        return None

    weight = getattr(kv_b_proj, "weight", None)
    if (
        not isinstance(weight, torch.Tensor)
        or weight.dtype != torch.float8_e4m3fn
        or not weight.is_cuda
        or not weight.is_contiguous()
    ):
        return None

    k_cols = kv_lora_rank
    if weight.shape != (n_rows, k_cols):
        return None

    block_size = getattr(kv_b_proj, "weight_block_size", None)
    if block_size is None:
        qm = getattr(kv_b_proj, "quant_method", None)
        block_size = getattr(qm, "weight_block_size", None) if qm is not None else None
    if block_size is None or tuple(int(x) for x in block_size) != (
        _BLOCK_SIZE,
        _BLOCK_SIZE,
    ):
        return None

    ws = getattr(kv_b_proj, "weight_scale_inv", None)
    if ws is None:
        ws = getattr(kv_b_proj, "weight_scale", None)
    if not isinstance(ws, torch.Tensor) or not ws.is_cuda:
        return None

    ws_f32 = _unpack_fp8_block_scales_to_f32(ws, n_rows, k_cols)
    if ws_f32 is None:
        return None

    p_half_blocks = qk_nope_head_dim // _HALF_BLOCK
    v_half_blocks = v_head_dim // _HALF_BLOCK
    l_blocks = kv_lora_rank // _BLOCK_SIZE

    raw_3d = weight.view(num_heads, qk_nope_head_dim + v_head_dim, kv_lora_rank)
    w_uk_fp8 = raw_3d[:, :qk_nope_head_dim, :]
    w_uv_fp8 = raw_3d[:, qk_nope_head_dim:, :]

    # Expand 128-row block scales to exact 64-row half-block scales so odd heads
    # (e.g. GLM-5.3 head stride 192+256=448 = 7*64) map losslessly to their
    # exact parent 128x128 block scale.
    ws_3d = ws_f32.repeat_interleave(2, dim=0).view(
        num_heads, p_half_blocks + v_half_blocks, l_blocks
    )
    w_uk_scale = ws_3d[:, :p_half_blocks, :].contiguous()
    w_uv_scale = ws_3d[:, p_half_blocks:, :].contiguous()
    return w_uk_fp8, w_uk_scale, w_uv_fp8, w_uv_scale


def _select_block_m(m: int) -> tuple[int, int, int]:
    """Return ``(BLOCK_M, num_warps, num_stages)`` tuned for SM100/SM103."""
    if m <= 16:
        return 16, 4, 2
    if m <= 32:
        return 32, 4, 2
    return 64, 4, 3


def _select_block_m_w_uv(m: int, is_bf16: bool) -> tuple[int, int, int, bool]:
    """Return ``(BLOCK_M, num_warps, num_stages, pre_scale_w)`` for ``W_UV``."""
    if m <= 16:
        return 16, 4, 2, False
    if m <= 32:
        return 32, 4, 2, False
    if m <= 128 or not is_bf16:
        return 64, 4, 3, False
    return 128, 8, 3, True


@triton.jit
def _mla_fp8_w_uv_bmm_kernel(
    a_ptr,
    w_ptr,
    ws_ptr,
    out_ptr,
    out_s_u8_ptr,
    M,
    tma_stride_m,
    a_stride_m,
    a_stride_h,
    w_stride_h,
    w_stride_v,
    ws_stride_h,
    ws_stride_v,
    ws_stride_k,
    out_stride_m,
    out_stride_g,
    eps,
    fp8_min: tl.constexpr,
    fp8_max: tl.constexpr,
    V_BLOCKS: tl.constexpr,
    L_BLOCKS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    V_GROUP: tl.constexpr,
    PRE_SCALE_W: tl.constexpr,
    FUSE_FP8_UE8M0: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """FP8-weight ``W_UV`` BMM with optional fused 128-group UE8M0 FP8 epilogue."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    pid_m = tl.program_id(0)
    pid_g = tl.program_id(1)
    h = pid_g // V_BLOCKS
    vb = pid_g % V_BLOCKS

    rows = pid_m.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < M
    v_offs = tl.arange(0, V_GROUP)
    v_global = (vb * V_GROUP + v_offs).to(tl.int64)
    k_sub_offs = tl.arange(0, BLOCK_K)

    a_base = a_ptr + rows[:, None] * a_stride_m + h.to(tl.int64) * a_stride_h
    w_base = w_ptr + h.to(tl.int64) * w_stride_h + v_global[:, None] * w_stride_v
    ws_head_base = ws_ptr + h.to(tl.int64) * ws_stride_h

    acc = tl.zeros((BLOCK_M, V_GROUP), dtype=tl.float32)
    SUB_STEPS: tl.constexpr = 128 // BLOCK_K
    for kb in tl.static_range(L_BLOCKS):
        if V_GROUP == 128:
            # Each 128-wide V group covers two 64-row half-blocks whose parent
            # 128-row scales may differ on half-block-aligned models (GLM-5.3).
            ws_top = tl.load(
                ws_head_base + (2 * vb).to(tl.int64) * ws_stride_v + kb * ws_stride_k
            ).to(tl.float32)
            ws_bot = tl.load(
                ws_head_base
                + (2 * vb + 1).to(tl.int64) * ws_stride_v
                + kb * ws_stride_k
            ).to(tl.float32)
            w_scale = tl.where(v_offs < 64, ws_top, ws_bot)
        else:
            w_scale = tl.load(
                ws_head_base + vb.to(tl.int64) * ws_stride_v + kb * ws_stride_k
            ).to(tl.float32)

        if PRE_SCALE_W:
            # Single-accumulator BF16 path for large M (BLOCK_M=128): scaling
            # FP8 weights into BF16 before tl.dot halves accumulator register
            # pressure so 128x128 tiles stay spill-free with zero weight copy.
            for sub in tl.static_range(SUB_STEPS):
                k_start = kb * 128 + sub * BLOCK_K
                a = tl.load(
                    a_base + k_start + k_sub_offs[None, :],
                    mask=row_mask[:, None],
                    other=0.0,
                )
                w_fp8 = tl.load(w_base + k_start + k_sub_offs[None, :])
                if V_GROUP == 128:
                    w = (w_fp8.to(tl.float32) * w_scale[:, None]).to(a.dtype)
                else:
                    w = (w_fp8.to(tl.float32) * w_scale).to(a.dtype)
                acc = tl.dot(a, tl.trans(w), acc)
        else:
            acc_blk = tl.zeros((BLOCK_M, V_GROUP), dtype=tl.float32)
            for sub in tl.static_range(SUB_STEPS):
                k_start = kb * 128 + sub * BLOCK_K
                a = tl.load(
                    a_base + k_start + k_sub_offs[None, :],
                    mask=row_mask[:, None],
                    other=0.0,
                )
                w_fp8 = tl.load(w_base + k_start + k_sub_offs[None, :])
                w = w_fp8.to(a.dtype)
                acc_blk = tl.dot(a, tl.trans(w), acc_blk)
            if V_GROUP == 128:
                acc += acc_blk * w_scale[None, :]
            else:
                acc += acc_blk * w_scale

    out_row_base = (
        out_ptr
        + rows[:, None] * out_stride_m
        + pid_g.to(tl.int64) * out_stride_g
        + v_offs[None, :]
    )
    if FUSE_FP8_UE8M0:
        # Exact UE8M0 quantization matching _per_token_group_quant_fp8_packed.
        absmax = tl.maximum(tl.max(tl.abs(acc), axis=1), eps)
        scale_raw = tl.maximum(tl.math.div_rn(absmax, fp8_max), 1e-10)
        bits = scale_raw.to(tl.int32, bitcast=True)
        exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        exponent = tl.minimum(exponent, 254)
        y_s = (exponent << 23).to(tl.float32, bitcast=True)
        y_q = tl.clamp(acc * (1.0 / y_s)[:, None], fp8_min, fp8_max).to(
            out_ptr.dtype.element_ty
        )
        tl.store(out_row_base, y_q, mask=row_mask[:, None])

        # Store 1-byte UE8M0 exponent into DeepGEMM's MN-major TMA-aligned
        # int32 scale tensor via little-endian byte lane (pid_g & 3).
        pack_col = (pid_g // 4).to(tl.int64)
        byte_lane = (pid_g & 3).to(tl.int64)
        exp_u8 = tl.where(row_mask, exponent, 0).to(tl.uint8)
        tl.store(
            out_s_u8_ptr + (pack_col * tma_stride_m + rows) * 4 + byte_lane,
            exp_u8,
            mask=rows < tma_stride_m,
        )
    else:
        tl.store(
            out_row_base,
            acc.to(out_ptr.dtype.element_ty),
            mask=row_mask[:, None],
        )


def mla_fp8_w_uv_bmm_fused_ue8m0(
    attn_out: torch.Tensor,
    w_uv_fp8: torch.Tensor,
    w_uv_scale: torch.Tensor,
    *,
    out_fp8: torch.Tensor | None = None,
    out_scale_backing: torch.Tensor | None = None,
    eps: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``W_UV`` BMM and fuse 128-group UE8M0 FP8 quant for ``o_proj``.

    Args:
        attn_out: ``[M, H, L]`` BF16/FP16 attention latent output (``stride(-1) == 1``).
        w_uv_fp8: ``[H, V, L]`` FP8 E4M3FN weights (``stride(-1) == 1``).
        w_uv_scale: ``[H, V // 64, L // 128]`` FP32 half-block scales.
        out_fp8: Optional pre-allocated ``[M, H * V]`` FP8 output buffer.
        out_scale_backing: Optional pre-allocated ``[K_PACKS, tma_m]`` int32
            backing buffer where ``o_in_scale = out_scale_backing.T[:M_total, :]``.
        eps: Floor epsilon matching ``_per_token_group_quant_fp8_packed``.

    Returns:
        ``(o_in_fp8, o_in_scale)`` ready for ``apply_prequantized_fp8_ue8m0``.

    """
    assert attn_out.ndim == 3 and attn_out.stride(-1) == 1
    assert w_uv_fp8.ndim == 3 and w_uv_fp8.stride(-1) == 1
    m, num_heads, kv_lora_rank = attn_out.shape
    h_w, v_head_dim, l_w = w_uv_fp8.shape
    assert h_w == num_heads and l_w == kv_lora_rank
    assert v_head_dim % _BLOCK_SIZE == 0 and kv_lora_rank % _BLOCK_SIZE == 0
    assert w_uv_scale.shape == (
        num_heads,
        v_head_dim // _HALF_BLOCK,
        kv_lora_rank // _BLOCK_SIZE,
    )

    v_blocks = v_head_dim // _BLOCK_SIZE
    l_blocks = kv_lora_rank // _BLOCK_SIZE
    num_groups = num_heads * v_blocks
    k_packs = (num_groups + 3) // 4
    fp8_dtype = current_platform.fp8_dtype()
    fp8_min, fp8_max = get_fp8_min_max()

    if out_fp8 is None:
        out_fp8 = torch.empty(
            (m, num_heads * v_head_dim), dtype=fp8_dtype, device=attn_out.device
        )
    else:
        assert out_fp8.shape == (m, num_heads * v_head_dim)
        assert out_fp8.dtype == fp8_dtype and out_fp8.stride(-1) == 1

    if out_scale_backing is None:
        tma_stride_m = ((m + 3) // 4) * 4
        out_scale_backing = torch.empty(
            (k_packs, tma_stride_m), dtype=torch.int32, device=attn_out.device
        )
    else:
        assert out_scale_backing.ndim == 2
        assert out_scale_backing.shape[0] == k_packs
        assert out_scale_backing.dtype == torch.int32
        assert out_scale_backing.is_contiguous()
        tma_stride_m = out_scale_backing.shape[1]
        assert tma_stride_m >= ((m + 3) // 4) * 4

    if num_groups % 4 != 0:
        out_scale_backing[-1].zero_()

    o_in_scale = out_scale_backing.T[:m, :]
    if m == 0:
        return out_fp8, o_in_scale

    block_m, num_warps, num_stages, pre_scale_w = _select_block_m_w_uv(
        m, attn_out.dtype == torch.bfloat16
    )
    use_pdl = current_platform.is_arch_support_pdl()
    grid = (triton.cdiv(m, block_m), num_groups)

    _mla_fp8_w_uv_bmm_kernel[grid](
        attn_out,
        w_uv_fp8,
        w_uv_scale,
        out_fp8,
        out_scale_backing.view(torch.uint8),
        m,
        tma_stride_m,
        attn_out.stride(0),
        attn_out.stride(1),
        w_uv_fp8.stride(0),
        w_uv_fp8.stride(1),
        w_uv_scale.stride(0),
        w_uv_scale.stride(1),
        w_uv_scale.stride(2),
        out_fp8.stride(0),
        _BLOCK_SIZE,
        eps,
        fp8_min=fp8_min,
        fp8_max=fp8_max,
        V_BLOCKS=v_blocks,
        L_BLOCKS=l_blocks,
        BLOCK_M=block_m,
        BLOCK_K=64,
        V_GROUP=_BLOCK_SIZE,
        PRE_SCALE_W=pre_scale_w,
        FUSE_FP8_UE8M0=True,
        USE_PDL=use_pdl,
        launch_pdl=use_pdl,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out_fp8, o_in_scale


def mla_fp8_w_uv_bmm(
    attn_out: torch.Tensor,
    w_uv_fp8: torch.Tensor,
    w_uv_scale: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``W_UV`` FP8-weight BMM returning BF16/FP16 ``[M, H, V]``."""
    assert attn_out.ndim == 3 and attn_out.stride(-1) == 1
    assert w_uv_fp8.ndim == 3 and w_uv_fp8.stride(-1) == 1
    m, num_heads, kv_lora_rank = attn_out.shape
    h_w, v_head_dim, l_w = w_uv_fp8.shape
    assert h_w == num_heads and l_w == kv_lora_rank
    assert v_head_dim % _HALF_BLOCK == 0 and kv_lora_rank % _BLOCK_SIZE == 0
    assert w_uv_scale.shape == (
        num_heads,
        v_head_dim // _HALF_BLOCK,
        kv_lora_rank // _BLOCK_SIZE,
    )

    v_group = _BLOCK_SIZE if v_head_dim % _BLOCK_SIZE == 0 else _HALF_BLOCK
    v_blocks = v_head_dim // v_group
    l_blocks = kv_lora_rank // _BLOCK_SIZE

    if out is None:
        out = torch.empty(
            (m, num_heads, v_head_dim), dtype=attn_out.dtype, device=attn_out.device
        )
    out_3d = out.view(m, num_heads, v_head_dim)
    assert out_3d.stride(-1) == 1
    if v_blocks == 1:
        out_stride_g = out_3d.stride(1)
    else:
        assert out_3d.stride(1) == v_head_dim
        out_stride_g = v_group

    if m == 0:
        return out

    block_m, num_warps, num_stages, pre_scale_w = _select_block_m_w_uv(
        m, attn_out.dtype == torch.bfloat16
    )
    use_pdl = current_platform.is_arch_support_pdl()
    grid = (triton.cdiv(m, block_m), num_heads * v_blocks)

    _mla_fp8_w_uv_bmm_kernel[grid](
        attn_out,
        w_uv_fp8,
        w_uv_scale,
        out_3d,
        out_3d,  # unused when FUSE_FP8_UE8M0=False
        m,
        0,
        attn_out.stride(0),
        attn_out.stride(1),
        w_uv_fp8.stride(0),
        w_uv_fp8.stride(1),
        w_uv_scale.stride(0),
        w_uv_scale.stride(1),
        w_uv_scale.stride(2),
        out_3d.stride(0),
        out_stride_g,
        1e-10,
        fp8_min=-448.0,
        fp8_max=448.0,
        V_BLOCKS=v_blocks,
        L_BLOCKS=l_blocks,
        BLOCK_M=block_m,
        BLOCK_K=64,
        V_GROUP=v_group,
        PRE_SCALE_W=pre_scale_w,
        FUSE_FP8_UE8M0=False,
        USE_PDL=use_pdl,
        launch_pdl=use_pdl,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


@triton.jit
def _mla_fp8_w_uk_bmm_kernel(
    q_ptr,
    w_ptr,
    ws_ptr,
    out_ptr,
    q_scale_ptr,
    M,
    q_stride_m,
    q_stride_h,
    w_stride_h,
    w_stride_p,
    ws_stride_h,
    ws_stride_p,
    ws_stride_l,
    out_stride_m,
    out_stride_h,
    fp8_min: tl.constexpr,
    fp8_max: tl.constexpr,
    P_HALF_BLOCKS: tl.constexpr,
    L_BLOCKS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_P: tl.constexpr,
    L_GROUP: tl.constexpr,
    OUTPUT_FP8: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """FP8-weight ``W_UK_T`` BMM with optional fused scalar-FP8 ``mqa_q`` epilogue."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    pid_m = tl.program_id(0)
    pid_hl = tl.program_id(1)
    h = pid_hl // L_BLOCKS
    lb = pid_hl % L_BLOCKS

    rows = pid_m.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < M
    l_offs = (lb * L_GROUP + tl.arange(0, L_GROUP)).to(tl.int64)
    p_sub_offs = tl.arange(0, BLOCK_P)

    q_base = q_ptr + rows[:, None] * q_stride_m + h.to(tl.int64) * q_stride_h
    w_base = w_ptr + h.to(tl.int64) * w_stride_h
    ws_base = ws_ptr + h.to(tl.int64) * ws_stride_h + lb.to(tl.int64) * ws_stride_l

    acc = tl.zeros((BLOCK_M, L_GROUP), dtype=tl.float32)
    for phb in tl.static_range(P_HALF_BLOCKS):
        p_start = phb * BLOCK_P
        q_tile = tl.load(
            q_base + p_start + p_sub_offs[None, :],
            mask=row_mask[:, None],
            other=0.0,
        )
        w_fp8 = tl.load(
            w_base
            + (p_start + p_sub_offs[:, None]).to(tl.int64) * w_stride_p
            + l_offs[None, :]
        )
        w_tile = w_fp8.to(q_tile.dtype)
        acc_blk = tl.dot(q_tile, w_tile, out_dtype=tl.float32)
        w_scale = tl.load(ws_base + phb * ws_stride_p).to(tl.float32)
        acc += acc_blk * w_scale

    out_base = (
        out_ptr
        + rows[:, None] * out_stride_m
        + h.to(tl.int64) * out_stride_h
        + l_offs[None, :]
    )
    if OUTPUT_FP8:
        inv_q_scale = 1.0 / tl.load(q_scale_ptr).to(tl.float32)
        out_val = tl.clamp(acc * inv_q_scale, fp8_min, fp8_max).to(
            out_ptr.dtype.element_ty
        )
    else:
        out_val = acc.to(out_ptr.dtype.element_ty)
    tl.store(out_base, out_val, mask=row_mask[:, None])


def mla_fp8_w_uk_bmm(
    q_nope: torch.Tensor,
    w_uk_fp8: torch.Tensor,
    w_uk_scale: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    q_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``W_UK_T`` FP8-weight BMM, optionally quantizing directly to FP8.

    Args:
        q_nope: ``[M, H, P]`` BF16/FP16 query NoPE (may be strided in ``M, H``;
            requires ``stride(-1) == 1``).
        w_uk_fp8: ``[H, P, L]`` FP8 E4M3FN weights (``stride(-1) == 1``).
        w_uk_scale: ``[H, P // 64, L // 128]`` FP32 half-block scales.
        out: Optional output buffer ``[M, H, L]`` (e.g. ``mqa_q[:, :, :L]``
            in FP8 when ``q_scale`` is passed, or BF16/FP16 otherwise).
        q_scale: Optional scalar FP32 tensor (``_q_scale``); when provided,
            fuses ``clamp(acc / q_scale, fp8_min, fp8_max).to(fp8)`` directly
            into ``out``.

    """
    assert q_nope.ndim == 3 and q_nope.stride(-1) == 1
    assert w_uk_fp8.ndim == 3 and w_uk_fp8.stride(-1) == 1
    m, num_heads, qk_nope_dim = q_nope.shape
    h_w, p_w, kv_lora_rank = w_uk_fp8.shape
    assert h_w == num_heads and p_w == qk_nope_dim
    assert qk_nope_dim % _HALF_BLOCK == 0 and kv_lora_rank % _BLOCK_SIZE == 0
    assert w_uk_scale.shape == (
        num_heads,
        qk_nope_dim // _HALF_BLOCK,
        kv_lora_rank // _BLOCK_SIZE,
    )

    output_fp8 = q_scale is not None
    fp8_dtype = current_platform.fp8_dtype()
    fp8_min, fp8_max = get_fp8_min_max()

    if out is None:
        out_dtype = fp8_dtype if output_fp8 else q_nope.dtype
        out = torch.empty(
            (m, num_heads, kv_lora_rank), dtype=out_dtype, device=q_nope.device
        )
    else:
        assert out.shape == (m, num_heads, kv_lora_rank) and out.stride(-1) == 1
        if output_fp8:
            assert out.dtype == fp8_dtype

    if m == 0:
        return out

    p_half_blocks = qk_nope_dim // _HALF_BLOCK
    l_blocks = kv_lora_rank // _BLOCK_SIZE
    block_m, num_warps, num_stages = _select_block_m(m)
    use_pdl = current_platform.is_arch_support_pdl()
    grid = (triton.cdiv(m, block_m), num_heads * l_blocks)

    _mla_fp8_w_uk_bmm_kernel[grid](
        q_nope,
        w_uk_fp8,
        w_uk_scale,
        out,
        q_scale if q_scale is not None else w_uk_scale,
        m,
        q_nope.stride(0),
        q_nope.stride(1),
        w_uk_fp8.stride(0),
        w_uk_fp8.stride(1),
        w_uk_scale.stride(0),
        w_uk_scale.stride(1),
        w_uk_scale.stride(2),
        out.stride(0),
        out.stride(1),
        fp8_min=fp8_min,
        fp8_max=fp8_max,
        P_HALF_BLOCKS=p_half_blocks,
        L_BLOCKS=l_blocks,
        BLOCK_M=block_m,
        BLOCK_P=_HALF_BLOCK,
        L_GROUP=_BLOCK_SIZE,
        OUTPUT_FP8=output_fp8,
        USE_PDL=use_pdl,
        launch_pdl=use_pdl,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out
