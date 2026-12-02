# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# XPU copy of vllm/models/mistral/nvidia/ops/ssmax.py (2cbf899168).
"""SSMax query scaling `q *= s * log(pos + 1) + b`, alone or fused with RoPE.

bf16 only. Every kernel reproduces the unfused rounding: the scale is computed
in bf16 (product and sum each rounded), and RoPE output is rounded to bf16
before it is scaled.

Adapted for XPU: both kernels have a tensor-descriptor path (`USE_TD`, RFC
https://github.com/vllm-project/vllm/issues/42545) next to the pointer path,
computing the same values in the same order; the `[heads, dims]` tiles of `q`
(and the rope key row) go through descriptors, the cos/sin rows and SSMax
parameters stay pointer loads (gathered per position / head). The plain
SSMax kernel runs `[heads, dims]` tiles per token (the source runs flat
1024-element blocks) so that a token's heads form a descriptor tile. The warp
count is autotuned (`autotune.autotune_warps`), the source's first.
"""

import torch

from vllm.triton_utils import tl, triton

from .autotune import autotune_warps, token_bucket
from .platform import launch_path, td_opt_in


@triton.jit
def _round_bf16(x):
    """Round fp32 to the nearest-even bf16 value, kept in fp32.

    Done on the bits: Triton may narrow fp32 math followed by a bf16 cast into
    native bf16 instructions, which do not match torch on ties.
    """
    bits = x.to(tl.uint32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _ssmax_scale(log_pos_ptr, s_ptr, b_ptr, token, head, mask):
    """bf16 `log_pos * s + b` (each op rounded), returned in fp32.

    Inputs may be fp32 or bf16 (SSMax parameters load in the model dtype).
    """
    log_pos = _round_bf16(tl.load(log_pos_ptr + token, mask=mask).to(tl.float32))
    s = _round_bf16(tl.load(s_ptr + head, mask=mask).to(tl.float32))
    b = _round_bf16(tl.load(b_ptr + head, mask=mask).to(tl.float32))
    return _round_bf16(_round_bf16(log_pos * s) + b)


@triton.jit(do_not_specialize=["token_bucket"])
def _ssmax_scaling_kernel(
    q_ptr,
    log_pos_ptr,
    s_ptr,
    b_ptr,
    out_ptr,
    q_token_stride,
    q_head_stride,
    token_bucket,
    num_heads: tl.constexpr,
    in_dim: tl.constexpr,
    out_dim: tl.constexpr,
    heads_per_program: tl.constexpr,
    out_block: tl.constexpr,
    USE_TD: tl.constexpr,
):
    # Program (token, head block): a [heads_per_program, out_block] tile.
    token = tl.program_id(0).to(tl.int64)
    head0 = tl.program_id(1) * heads_per_program
    heads = head0 + tl.arange(0, heads_per_program)
    head_mask = heads < num_heads
    dims = tl.arange(0, out_block)[None, :]
    scale = _ssmax_scale(
        log_pos_ptr, s_ptr, b_ptr, token + heads * 0, heads, head_mask
    )[:, None]
    q_row = q_ptr + token * q_token_stride
    out_row = out_ptr + token * (num_heads * out_dim)
    if USE_TD:
        # Columns past in_dim read 0: the padding of NoPE heads.
        q_desc = tl.make_tensor_descriptor(
            q_row,
            shape=[num_heads, in_dim],
            strides=[q_head_stride, 1],
            block_shape=[heads_per_program, out_block],
        )
        out_desc = tl.make_tensor_descriptor(
            out_row,
            shape=[num_heads, out_dim],
            strides=[out_dim, 1],
            block_shape=[heads_per_program, out_block],
        )
        q = q_desc.load([head0, 0]).to(tl.float32)
        out_desc.store([head0, 0], _round_bf16(q * scale).to(tl.bfloat16))
    else:
        q = tl.load(
            q_row + heads[:, None] * q_head_stride + dims,
            mask=head_mask[:, None] & (dims < in_dim),
            other=0.0,
        ).to(tl.float32)
        tl.store(
            out_row + heads[:, None] * out_dim + dims,
            _round_bf16(q * scale).to(tl.bfloat16),
            mask=head_mask[:, None] & (dims < out_dim),
        )


_ssmax_scaling_kernel_tuned = autotune_warps(
    4, (8, 2), key=["num_heads", "in_dim", "out_dim", "USE_TD"]
)(_ssmax_scaling_kernel)


def fused_ssmax_scaling(
    q: torch.Tensor,
    log_positions: torch.Tensor,
    s: torch.Tensor,
    b: torch.Tensor,
    out_head_dim: int | None = None,
    use_td: bool | None = None,
) -> torch.Tensor:
    """Return `F.pad(q, (0, out_head_dim - D)) * (log_positions * s + b)`.

    `q` is `[T, H, D]` with contiguous head dims; the padding (NoPE layers'
    zero rope dims) is fused into the same launch. `use_td` pins the path and
    the fixed launch config (tests, benchmarks; see `platform.launch_path`).
    """
    num_tokens, num_heads, in_dim = q.shape
    out_dim = out_head_dim or in_dim
    assert out_dim >= in_dim and q.stride(-1) == 1 and q.dtype == torch.bfloat16
    assert log_positions.shape == (num_tokens,)
    assert s.shape == b.shape == (num_heads,)
    out = torch.empty((num_tokens, num_heads, out_dim), dtype=q.dtype, device=q.device)
    if out.numel() == 0:
        return out
    out_block = triton.next_power_of_2(out_dim)
    # About the source's 1024 elements per program.
    heads_per_program = min(
        max(1024 // out_block, 1), triton.next_power_of_2(num_heads)
    )
    td, tuned = launch_path(use_td, q, out)
    if num_heads >= 64 and num_tokens == 1:
        # FIXME(triton-xpu): single-token decode with 64 heads measured 1.50x
        # slower on the descriptor path than on the pointer path (both
        # autotuned) on an Arc Pro B70; opt-in there until it is no slower.
        td = td_opt_in(td, use_td)
    grid = (num_tokens, triton.cdiv(num_heads, heads_per_program))
    args = (
        q,
        log_positions,
        s,
        b,
        out,
        q.stride(0),
        q.stride(1),
        token_bucket(num_tokens),
    )
    meta = dict(
        num_heads=num_heads,
        in_dim=in_dim,
        out_dim=out_dim,
        heads_per_program=heads_per_program,
        out_block=out_block,
        USE_TD=td,
    )
    if tuned:
        _ssmax_scaling_kernel_tuned[grid](*args, **meta)
    else:
        _ssmax_scaling_kernel[grid](*args, **meta, num_warps=4)
    return out


@triton.jit
def _split_pairs(x, rows: tl.constexpr, half: tl.constexpr):
    """`(even, odd)` elements of the interleaved RoPE pairs of the
    `[rows, 2 * half]` tile `x` (`rows=0`: a `[2 * half]` vector)."""
    if rows == 0:  # noqa: SIM108 (a static constexpr branch per rank)
        x = tl.reshape(x, [half, 2])
    else:
        x = tl.reshape(x, [rows, half, 2])
    return tl.split(x)


@triton.jit
def _join_pairs(even, odd, rows: tl.constexpr, half: tl.constexpr):
    """Inverse of `_split_pairs`."""
    x = tl.join(even, odd)
    # One return: Triton also compiles the code after a returning branch.
    if rows == 0:  # noqa: SIM108 (a static constexpr branch per rank)
        out = tl.reshape(x, [2 * half])
    else:
        out = tl.reshape(x, [rows, 2 * half])
    return out


@triton.jit(do_not_specialize=["num_tokens", "token_bucket"])
def _rope_ssmax_scaling_kernel(
    q_ptr,
    k_ptr,
    positions_ptr,
    cos_sin_cache_ptr,
    log_pos_ptr,
    s_ptr,
    b_ptr,
    num_tokens,
    q_token_stride,
    q_head_stride,
    k_token_stride,
    cache_stride,
    token_bucket,
    num_heads: tl.constexpr,
    head_block: tl.constexpr,
    nope_dim: tl.constexpr,
    nope_block: tl.constexpr,
    half_rope_dim: tl.constexpr,
    rope_block: tl.constexpr,
    is_neox_style: tl.constexpr,
    USE_TD: tl.constexpr,
):
    # One program per token, covering all heads.
    pid = tl.program_id(0)  # int32 descriptor coordinate
    token = pid.to(tl.int64)
    heads = tl.arange(0, head_block)
    head_mask = heads < num_heads
    scale = _ssmax_scale(
        log_pos_ptr, s_ptr, b_ptr, token + heads * 0, heads, head_mask
    )[:, None]
    q_base = q_ptr + token * q_token_stride + heads[:, None] * q_head_stride

    offs = tl.arange(0, rope_block)
    rope_mask = offs < half_rope_dim
    pos = tl.load(positions_ptr + token)
    cache_row = cos_sin_cache_ptr + pos * cache_stride
    cos = tl.load(cache_row + offs, mask=rope_mask).to(tl.float32)
    sin = tl.load(cache_row + half_rope_dim + offs, mask=rope_mask).to(tl.float32)

    if USE_TD:
        # The launcher checks nope_block == nope_dim, rope_block ==
        # half_rope_dim (the tiles cover the head exactly) and interleaved
        # pairs.
        head_dim: tl.constexpr = nope_dim + 2 * half_rope_dim
        q_row = q_ptr + token * q_token_stride
        nope_desc = tl.make_tensor_descriptor(
            q_row,
            shape=[num_heads, head_dim],
            strides=[q_head_stride, 1],
            block_shape=[head_block, nope_block],
        )
        rope_desc = tl.make_tensor_descriptor(
            q_row,
            shape=[num_heads, head_dim],
            strides=[q_head_stride, 1],
            block_shape=[head_block, 2 * rope_block],
        )
        k_desc = tl.make_tensor_descriptor(
            k_ptr,
            shape=[num_tokens, 2 * half_rope_dim],
            strides=[k_token_stride, 1],
            block_shape=[1, 2 * rope_block],
        )
        q_nope = nope_desc.load([0, 0]).to(tl.float32)
        nope_desc.store([0, 0], _round_bf16(q_nope * scale).to(tl.bfloat16))
        q0, q1 = _split_pairs(
            rope_desc.load([0, nope_dim]).to(tl.float32),
            head_block,
            rope_block,
        )
        k0, k1 = _split_pairs(
            tl.reshape(k_desc.load([pid, 0]), [2 * rope_block]).to(tl.float32),
            0,
            rope_block,
        )
    else:
        nope = tl.arange(0, nope_block)[None, :]
        nope_mask = head_mask[:, None] & (nope < nope_dim)
        q_nope = tl.load(q_base + nope, mask=nope_mask).to(tl.float32)
        tl.store(
            q_base + nope, _round_bf16(q_nope * scale).to(tl.bfloat16), mask=nope_mask
        )
        if is_neox_style:
            first = offs
            second = half_rope_dim + offs
        else:
            first = offs * 2
            second = offs * 2 + 1
        q_mask = head_mask[:, None] & rope_mask[None, :]
        q_first = q_base + nope_dim + first[None, :]
        q_second = q_base + nope_dim + second[None, :]
        q0 = tl.load(q_first, mask=q_mask).to(tl.float32)
        q1 = tl.load(q_second, mask=q_mask).to(tl.float32)
        k_base = k_ptr + token * k_token_stride
        k0 = tl.load(k_base + first, mask=rope_mask).to(tl.float32)
        k1 = tl.load(k_base + second, mask=rope_mask).to(tl.float32)

    # Explicit fma order: matches the FlashInfer RoPE of the unfused path.
    r0 = _round_bf16(tl.fma(q0, cos[None, :], -(q1 * sin[None, :])))
    r1 = _round_bf16(tl.fma(q1, cos[None, :], q0 * sin[None, :]))
    q0_out = _round_bf16(r0 * scale).to(tl.bfloat16)
    q1_out = _round_bf16(r1 * scale).to(tl.bfloat16)
    k0_rot = _round_bf16(tl.fma(k0, cos, -(k1 * sin))).to(tl.bfloat16)
    k1_rot = _round_bf16(tl.fma(k1, cos, k0 * sin)).to(tl.bfloat16)

    if USE_TD:
        rope_desc.store(
            [0, nope_dim],
            _join_pairs(q0_out, q1_out, head_block, rope_block),
        )
        k_rot = _join_pairs(k0_rot, k1_rot, 0, rope_block)
        k_desc.store([pid, 0], tl.reshape(k_rot, [1, 2 * rope_block]))
    else:
        tl.store(q_first, q0_out, mask=q_mask)
        tl.store(q_second, q1_out, mask=q_mask)
        tl.store(k_base + first, k0_rot, mask=rope_mask)
        tl.store(k_base + second, k1_rot, mask=rope_mask)


# In place: autotuning restores q and k after each timed config.
_rope_ssmax_scaling_kernel_tuned = autotune_warps(
    4,
    (8, 2),
    key=["num_heads", "nope_dim", "half_rope_dim", "is_neox_style", "USE_TD"],
    restore_value=["q_ptr", "k_ptr"],
)(_rope_ssmax_scaling_kernel)


def fused_rope_ssmax_scaling_(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    log_positions: torch.Tensor,
    s: torch.Tensor,
    b: torch.Tensor,
    nope_dim: int,
    is_neox_style: bool,
    use_td: bool | None = None,
) -> None:
    """In place: RoPE on `q[..., nope_dim:]` and `k`, then SSMax on `q`.

    `q` is `[T, H, nope_dim + rope_dim]`, `k` is `[T, 1, rope_dim]`
    (the shared MLA rope key); token strides are free. `use_td` pins the path
    and the fixed launch config (tests, benchmarks; see
    `platform.launch_path`).
    """
    num_tokens, num_heads, head_dim = q.shape
    rope_dim = head_dim - nope_dim
    assert nope_dim > 0 and rope_dim > 0 and rope_dim % 2 == 0
    assert cos_sin_cache.shape[1] == rope_dim
    assert k.shape == (num_tokens, 1, rope_dim)
    assert q.dtype == k.dtype == torch.bfloat16
    assert q.stride(-1) == 1 and k.stride(-1) == 1
    assert positions.shape == log_positions.shape == (num_tokens,)
    assert s.shape == b.shape == (num_heads,)
    if num_tokens == 0:
        return
    nope_block = triton.next_power_of_2(nope_dim)
    rope_block = triton.next_power_of_2(rope_dim // 2)
    # Descriptor tiles must cover the nope and rope dims exactly; the
    # descriptor path takes interleaved pairs (Mistral's RoPE).
    exact = nope_block == nope_dim and rope_block == rope_dim // 2 and not is_neox_style
    assert exact or not use_td
    td, tuned = launch_path(use_td, q, k[:, 0])
    td = td and exact
    if num_heads <= 16 and num_tokens <= 64:
        # FIXME(triton-xpu): with 16 heads and up to 64 tokens the descriptor
        # path measured 1.05-1.22x slower than the pointer path on an Arc Pro
        # B70; opt-in there until it is no slower.
        td = td_opt_in(td, use_td)
    args = (
        q,
        k,
        positions,
        cos_sin_cache,
        log_positions,
        s,
        b,
        num_tokens,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        cos_sin_cache.stride(0),
        token_bucket(num_tokens),
    )
    meta = dict(
        num_heads=num_heads,
        head_block=triton.next_power_of_2(num_heads),
        nope_dim=nope_dim,
        nope_block=nope_block,
        half_rope_dim=rope_dim // 2,
        rope_block=rope_block,
        is_neox_style=is_neox_style,
        USE_TD=td,
    )
    if tuned:
        _rope_ssmax_scaling_kernel_tuned[(num_tokens,)](*args, **meta)
    else:
        _rope_ssmax_scaling_kernel[(num_tokens,)](*args, **meta, num_warps=4)
