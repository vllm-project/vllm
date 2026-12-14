# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused per-head q/k RMSNorm + interleaved RoPE, in place on `qkv`.

XPU replacement for the CUDA op `fused_qk_norm_rope` that
`nvidia/attention.py` calls with `is_neox=False`, fp32 norm weights and,
on the global (NoPE) layers, no cos/sin cache and no positions. The
vllm-xpu-kernels `fused_qk_norm_rope` does not cover this: its schema has no
optional cos/sin cache and it requires `qkv.dtype == q_weight.dtype`.

Adapted from the XPU Flint kernel `vllm/models/flint/xpu/ops/qk_norm_rope.py`
of https://github.com/vllm-project/vllm/pull/70983 at `806b781f8b`: pairs
`(x[2i], x[2i + 1])` instead of NeoX halves, q and k written back in place
instead of to `q_out` and the KV cache, and a descriptor path.

Each program normalizes a `[BLOCK_T, D]` tile of one q or k head and, on the
local layers, rotates its pairs `(x[2i], x[2i + 1])`: `x * (rsqrt(mean(x^2) +
eps) * w)` and the rotation are computed in fp32 and rounded to the qkv dtype
once, as in the CUDA op. v and the KV cache are not touched.

The tensor-descriptor path (`USE_TD`, RFC
https://github.com/vllm-project/vllm/issues/42545) loads and stores the head
tiles through descriptors; the cos/sin gather stays a pointer access (rows
indexed per token). Both paths compute the same values in the same order.
"""

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from .platform import use_kernel_td

_BLOCK_T = 16
_NUM_WARPS = 4


@triton.jit(do_not_specialize=["num_tokens"])
def _qk_norm_rope_kernel(
    qkv_ptr,
    qkv_stride,
    positions_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    cos_sin_stride,
    num_tokens,
    eps,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    USE_TD: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Tokens `[pid0 * BLOCK_T, pid0 * BLOCK_T + BLOCK_T)` of head `pid1`
    (q heads, then k heads)."""
    head = tl.program_id(1)
    half: tl.constexpr = HEAD_DIM // 2
    WIDTH: tl.constexpr = (NUM_Q_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM
    t0 = tl.program_id(0) * BLOCK_T
    tokens = t0 + tl.arange(0, BLOCK_T)
    dims = tl.arange(0, HEAD_DIM)
    t_mask = (tokens < num_tokens)[:, None]
    col = head * HEAD_DIM
    ptrs = qkv_ptr + tokens.to(tl.int64)[:, None] * qkv_stride + col + dims[None, :]
    if USE_TD:
        qkv_desc = tl.make_tensor_descriptor(
            qkv_ptr,
            shape=[num_tokens, WIDTH],
            strides=[qkv_stride, 1],
            block_shape=[BLOCK_T, HEAD_DIM],
        )
        x = qkv_desc.load([t0, col]).to(tl.float32)
    else:
        x = tl.load(ptrs, mask=t_mask, other=0.0).to(tl.float32)

    w_ptr = tl.where(head < NUM_Q_HEADS, q_weight_ptr, k_weight_ptr)
    w = tl.load(w_ptr + dims).to(tl.float32)
    var = tl.sum(x * x, axis=1) / HEAD_DIM
    rs = tl.math.rsqrt(var + eps)[:, None]
    x = x * (rs * w[None, :])
    if APPLY_ROPE:
        even, odd = tl.split(tl.reshape(x, (BLOCK_T, half, 2)))
        pos = tl.load(positions_ptr + tokens, mask=tokens < num_tokens, other=0)
        cs = cos_sin_ptr + pos.to(tl.int64)[:, None] * cos_sin_stride
        pairs = tl.arange(0, half)[None, :]
        cos = tl.load(cs + pairs, mask=t_mask, other=0.0).to(tl.float32)
        sin = tl.load(cs + half + pairs, mask=t_mask, other=0.0).to(tl.float32)
        x = tl.reshape(
            tl.join(even * cos - odd * sin, even * sin + odd * cos),
            (BLOCK_T, HEAD_DIM),
        )
    y = x.to(qkv_ptr.dtype.element_ty)
    if USE_TD:
        qkv_desc.store([t0, col], y)
    else:
        tl.store(ptrs, y, mask=t_mask)


def _launch(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    use_td: bool,
) -> None:
    num_tokens = qkv.shape[0]
    if num_tokens == 0:
        return
    assert qkv.stride(-1) == 1
    assert qkv.shape[-1] == (num_q_heads + 2 * num_kv_heads) * head_dim
    if cos_sin_cache is not None:
        assert cos_sin_cache.shape[-1] == head_dim, "partial rotary unsupported"
        assert cos_sin_cache.stride(-1) == 1
    grid = (triton.cdiv(num_tokens, _BLOCK_T), num_q_heads + num_kv_heads)
    _qk_norm_rope_kernel[grid](
        qkv,
        qkv.stride(0),
        positions,
        q_weight,
        k_weight,
        qkv if cos_sin_cache is None else cos_sin_cache,
        0 if cos_sin_cache is None else cos_sin_cache.stride(0),
        num_tokens,
        eps,
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        APPLY_ROPE=cos_sin_cache is not None,
        USE_TD=use_td,
        BLOCK_T=_BLOCK_T,
        num_warps=_NUM_WARPS,
    )


def _qk_norm_rope_impl(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> None:
    _launch(
        qkv,
        positions,
        q_weight,
        k_weight,
        cos_sin_cache,
        eps,
        num_q_heads,
        num_kv_heads,
        head_dim,
        use_kernel_td(qkv),
    )


def _qk_norm_rope_fake(*args, **kwargs) -> None:
    return None


direct_register_custom_op(
    op_name="ergo_xpu_qk_norm_rope",
    op_func=_qk_norm_rope_impl,
    mutates_args=["qkv"],
    fake_impl=_qk_norm_rope_fake,
)


def qk_norm_rope(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    use_td: bool | None = None,
) -> None:
    """RMS-normalize every q and k head of `qkv` and, with a cos/sin cache,
    rotate them with interleaved RoPE, in place.

    Args:
        qkv: [T, (Hq + 2 * Hkv) * D]; q and k are overwritten, v is untouched.
        positions: [T] token positions (ignored without `cos_sin_cache`).
        q_weight: [D] q RMSNorm weight (any float dtype, read as fp32).
        k_weight: [D] k RMSNorm weight.
        cos_sin_cache: [max_pos, D] (cos | sin), or None for no RoPE.
        eps: RMSNorm epsilon.
        num_q_heads: Hq.
        num_kv_heads: Hkv.
        head_dim: D.
        use_td: Override the descriptor / pointer path choice (tests only).

    """
    if use_td is None:
        torch.ops.vllm.ergo_xpu_qk_norm_rope(
            qkv,
            positions,
            q_weight,
            k_weight,
            cos_sin_cache,
            eps,
            num_q_heads,
            num_kv_heads,
            head_dim,
        )
    else:
        _launch(
            qkv,
            positions,
            q_weight,
            k_weight,
            cos_sin_cache,
            eps,
            num_q_heads,
            num_kv_heads,
            head_dim,
            use_td,
        )
