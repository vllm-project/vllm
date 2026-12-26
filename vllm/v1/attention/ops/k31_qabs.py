# SPDX-License-Identifier: Apache-2.0
"""PF-K3 (opt-in K31_PF_QABS=1): the MLA q-absorb + fp8 quant + head padding with TMA loads / stores and a pipelined
latent loop, for prefill rows (>= K31_PF_QABS_MIN, default 512).

Same contract and the same bits as `mla_q_absorb_quant_pad` (mla_fused_q_gate.py): head n of `q_nope` [T, N, P]
times `w_uk_t[n]` [P, L], fp32 accumulation rounded to the input dtype, then `[ql_nope | q_pe]` quantized to fp8 with
the static per-tensor `scale` into a new `[T, padded_heads, L + R]` buffer whose heads past N are zero.

Why: the stock Triton kernel stages its tl.dot operands LDG -> STS -> BAR -> tcgen05 for each of its 8 latent blocks
in an unrolled loop, so it waits on loads (ncu: issue 33 %, DRAM 38 %, stalls long-scoreboard 38 % / barrier 20 % /
MIO 14 %): 286 us and 299-313 mJ per 8192-token call at the 1400 W cap (372 pJ per byte moved, twice the byte cost of
the HBM-bound prefill ops). Here the q tile, the W latent blocks and the fp8 output tiles move by TMA (host tensor
descriptors) and the latent loop is a pipelined tl.range.

Exactness (Q1): every element is the same tl.dot(q[128, 128], w[128, BLOCK_L], fp32) over the whole K = P = 128
(tcgen05, K-steps in order) followed by the same elementwise epilogue; PF-K3's sweeps of the stock kernel (72 tile /
warp configs) and of this kernel (24 configs, 8192 / 2048 / 1111 / 37 tokens, plain / wide / outlier inputs) are all
bitwise equal to the stock output (cluster/pfk3/qabs_tma.py, results/pfk3/qabstma.jsonl).
"""
import os

import torch

from vllm.triton_utils import tl, triton

# int-39 (integration-9, lead 21:36): default ON for prefill pools (vllm/k31_pool.py); K31_PF_QABS=0 off.
from vllm.k31_pool import prefill_default as _k31_prefill_default  # noqa: E402

ENABLED = _k31_prefill_default("K31_PF_QABS")
MIN_TOKENS = int(os.environ.get("K31_PF_QABS_MIN", "512"))
BLOCK_T, BLOCK_L, NUM_WARPS, NUM_STAGES = 128, 64, 8, 2


@triton.jit
def _div_rn(x, y):
    return tl.inline_asm_elementwise("div.rn.f32 $0, $1, $2;", "=f,f,f", [x, y], dtype=tl.float32,
                                     is_pure=True, pack=1)


@triton.jit
def _k31_qabs_tma_kernel(
    q_desc, w_desc, out_desc, pe_ptr, out_ptr, scale_ptr,
    num_tokens, pe_stride_t, pe_stride_h, num_heads, padded_heads,
    FP8_MAX: tl.constexpr, QK_NOPE_DIM: tl.constexpr, NOPE_DIM: tl.constexpr, ROPE_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr, BLOCK_L: tl.constexpr, NUM_STAGES: tl.constexpr,
):
    tb = tl.program_id(0)
    head = tl.program_id(1)
    t0 = tb * BLOCK_T
    rows = t0 + tl.arange(0, BLOCK_T)
    row_ok = rows < num_tokens
    rows64 = rows.to(tl.int64)
    rope_cols = tl.arange(0, ROPE_DIM)
    out_rows = out_ptr + (rows64 * padded_heads + head)[:, None] * (NOPE_DIM + ROPE_DIM)
    if head >= num_heads:
        # Padding head: fp8 zeros (TMA stores clip rows past num_tokens).
        zero = tl.zeros((BLOCK_T, 1, BLOCK_L), dtype=out_ptr.dtype.element_ty)
        for l0 in tl.static_range(0, NOPE_DIM, BLOCK_L):
            out_desc.store([t0, head, l0], zero)
        tl.store(out_rows + NOPE_DIM + rope_cols[None, :],
                 tl.zeros((BLOCK_T, ROPE_DIM), dtype=out_ptr.dtype.element_ty), mask=row_ok[:, None])
        return
    scale = tl.load(scale_ptr + tl.zeros([1, 1], dtype=tl.int32))
    inv_scale = tl.where(scale == 0.0, 0.0, _div_rn(tl.full([1, 1], 1.0, tl.float32), scale))
    q = q_desc.load([t0, head, 0]).reshape(BLOCK_T, QK_NOPE_DIM)
    for l0 in tl.range(0, NOPE_DIM, BLOCK_L, num_stages=NUM_STAGES):
        w = w_desc.load([head, 0, l0]).reshape(QK_NOPE_DIM, BLOCK_L)
        acc = tl.dot(q, w, out_dtype=tl.float32)
        # The absorbed NoPE query as the bf16 bmm writes it, then the quant (stock order).
        ql = acc.to(tl.bfloat16).to(tl.float32)
        ql = tl.minimum(tl.maximum(ql * inv_scale, -FP8_MAX), FP8_MAX)
        out_desc.store([t0, head, l0], ql.to(out_ptr.dtype.element_ty).reshape(BLOCK_T, 1, BLOCK_L))
    rope = tl.load(pe_ptr + rows64[:, None] * pe_stride_t + head * pe_stride_h + rope_cols[None, :],
                   mask=row_ok[:, None], other=0.0).to(tl.float32)
    rope = tl.minimum(tl.maximum(rope * inv_scale, -FP8_MAX), FP8_MAX)
    tl.store(out_rows + NOPE_DIM + rope_cols[None, :], rope.to(out_ptr.dtype.element_ty), mask=row_ok[:, None])


def _aligned(t: torch.Tensor) -> bool:
    return t.data_ptr() % 16 == 0 and all((s * t.element_size()) % 16 == 0 for s in t.stride()[:-1])


def supported(q_nope: torch.Tensor, q_pe: torch.Tensor, w_uk_t: torch.Tensor) -> bool:
    try:
        from triton.tools.tensor_descriptor import TensorDescriptor  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return (q_nope.is_cuda and q_nope.dtype == torch.bfloat16 and w_uk_t.dtype == torch.bfloat16
            and q_pe.dtype == torch.bfloat16 and q_nope.dim() == 3 and w_uk_t.dim() == 3
            and q_nope.stride(-1) == 1 and q_pe.stride(-1) == 1 and w_uk_t.stride(-1) == 1
            and q_nope.shape[2] == w_uk_t.shape[1] == 128 and w_uk_t.shape[0] == q_nope.shape[1]
            and w_uk_t.shape[2] % BLOCK_L == 0 and q_pe.shape[:2] == q_nope.shape[:2]
            and triton.next_power_of_2(q_pe.shape[-1]) == q_pe.shape[-1]
            and _aligned(q_nope) and _aligned(w_uk_t))


def mla_q_absorb_quant_pad(q_nope, q_pe, w_uk_t, scale, padded_heads):
    from triton.tools.tensor_descriptor import TensorDescriptor

    from vllm.platforms import current_platform

    num_tokens, num_heads, qk_nope_dim = q_nope.shape
    nope_dim, rope_dim = w_uk_t.shape[2], q_pe.shape[-1]
    assert padded_heads >= num_heads and scale.numel() == 1 and scale.dtype == torch.float32
    fp8_dtype = current_platform.fp8_dtype()
    out = q_nope.new_empty((num_tokens, padded_heads, nope_dim + rope_dim), dtype=fp8_dtype)
    if num_tokens == 0:
        return out
    qd = TensorDescriptor(q_nope, list(q_nope.shape), list(q_nope.stride()), [BLOCK_T, 1, qk_nope_dim])
    wd = TensorDescriptor(w_uk_t, list(w_uk_t.shape), list(w_uk_t.stride()), [1, qk_nope_dim, BLOCK_L])
    ov = out[:, :, :nope_dim]
    od = TensorDescriptor(ov, list(ov.shape), list(ov.stride()), [BLOCK_T, 1, BLOCK_L])
    _k31_qabs_tma_kernel[(triton.cdiv(num_tokens, BLOCK_T), padded_heads)](
        qd, wd, od, q_pe, out, scale, num_tokens, q_pe.stride(0), q_pe.stride(1), num_heads, padded_heads,
        FP8_MAX=torch.finfo(fp8_dtype).max, QK_NOPE_DIM=qk_nope_dim, NOPE_DIM=nope_dim, ROPE_DIM=rope_dim,
        BLOCK_T=BLOCK_T, BLOCK_L=BLOCK_L, NUM_STAGES=NUM_STAGES, num_warps=NUM_WARPS,
    )
    return out
