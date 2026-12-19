# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HyperConnection site in two Triton kernels for RDNA4 decode and verify batches.

1. `_hc_down_kernel`: residual combine and the merged down/inject projection of
   the normalized input, split over (weight-row tile, stream x K split). RMSNorm
   scales a whole stream by one rrms per token, so a program projects
   `c * (1 + w)` for its K chunk and stores the chunk's sum of squares next to
   the partial sums. The last program to finish a tile (a completion counter it
   resets to zero) sums the partials in a fixed order with each stream's rrms,
   rounds to bf16 like the GEMM output, and writes the silu'd low-rank
   activation, the injection logits and the rrms.
2. `_hc_up_mix_kernel`: up projection, sigmoid gate and the mean over the HC
   streams, rebuilding the bf16 normalized input from the combined state and the
   rrms.

The combined state equals the unfused chain's. The down projection rounds its
input to bf16 before the rrms scale instead of after it, so it and the outputs
built from it differ from the chain's by bf16 rounding of the summands, which
cancellation can make large relative to the result.
"""

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.workspace import current_workspace_manager

# The only shape the kernels are tuned and tested for: (hidden, hc_count, hc_lowrank).
HC_RDNA4_SHAPE = (2048, 4, 256)
# Token counts that take the fused kernels; larger batches keep the GEMM chain.
HC_RDNA4_MAX_TOKENS = 32
# Merged down/inject rows of that shape, padded to 16.
_MAX_DOWN_ROWS = 272

_KSPLIT = 8
_MIN_BLOCK_N = 8
_UP_BLOCK_J, _UP_BLOCK_R, _UP_WARPS = 16, 256, 4


def _down_config(num_tokens: int) -> tuple[int, int, int]:
    """(BLOCK_N, BLOCK_K, num_warps) of the down kernel."""
    if num_tokens > 16:
        return 16, 64, 4
    block_n = 16 if 4 <= num_tokens < 8 else _MIN_BLOCK_N
    return block_n, 128 if num_tokens == 1 else 64, 1


def hc_rdna4_counters() -> torch.Tensor:
    """The down kernel's tile completion counters, zero between calls.

    Sites run one after another on one stream, so they share one set per
    workspace slot. `GatedResidual` reserves it at init, before the workspace is
    locked.
    """
    return current_workspace_manager().get_persistent(
        "qwen4_exp_hc_rdna4_counters",
        (triton.cdiv(_MAX_DOWN_ROWS, _MIN_BLOCK_N),),
        torch.int32,
        zero_init=True,
    )


@triton.jit
def _hc_down_kernel(
    res_ptr,
    blk_ptr,
    inj_ptr,
    nw_ptr,
    w_ptr,
    out_ptr,
    part_ptr,
    sq_ptr,
    rrms_ptr,
    lr_ptr,
    inj_out_ptr,
    counter_ptr,
    M,
    stride_res,
    stride_blk,
    stride_inj,
    stride_out,
    stride_w,
    stride_inj_out,
    H: tl.constexpr,
    HC: tl.constexpr,
    R: tl.constexpr,
    N_ROWS: tl.constexpr,
    EPS: tl.constexpr,
    HAS_COMBINE: tl.constexpr,
    W_SHARED: tl.constexpr,
    KSPLIT: tl.constexpr,
    USE_DOT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
) -> None:
    N_TILES: tl.constexpr = (N_ROWS + BLOCK_N - 1) // BLOCK_N
    N_PAD: tl.constexpr = N_TILES * BLOCK_N
    K_CHUNK: tl.constexpr = H // KSPLIT
    NUM_PARTS: tl.constexpr = HC * KSPLIT

    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    stream = pid_k // KSPLIT
    split = pid_k % KSPLIT

    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    rows = offs_m.to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N_ROWS

    # Activations are read transposed, [BLOCK_K, BLOCK_M].
    res_cols = res_ptr + rows[None, :] * stride_res + stream * H
    blk_cols = blk_ptr + rows[None, :] * stride_blk
    out_cols = out_ptr + rows[None, :] * stride_out + stream * H
    if HAS_COMBINE:
        inj = tl.load(inj_ptr + rows * stride_inj + stream, mask=mask_m, other=0.0)
        inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
    nw_base = nw_ptr if W_SHARED else nw_ptr + stream * H
    w_rows = w_ptr + offs_n.to(tl.int64)[:, None] * stride_w + stream * H

    acc = tl.zeros([BLOCK_N, BLOCK_M], dtype=tl.float32)
    sum_sq = tl.zeros([BLOCK_M], dtype=tl.float32)
    for k0 in tl.range(0, K_CHUNK, BLOCK_K):
        offs_k = split * K_CHUNK + k0 + tl.arange(0, BLOCK_K)
        w = tl.load(w_rows + offs_k[None, :], mask=mask_n[:, None], other=0.0)
        x = tl.load(res_cols + offs_k[:, None], mask=mask_m[None, :], other=0.0)
        if HAS_COMBINE:
            b = tl.load(blk_cols + offs_k[:, None], mask=mask_m[None, :], other=0.0)
            # Round the combine before the norm, as the unfused path does.
            x = (x.to(tl.float32) + b.to(tl.float32) * inj[None, :]).to(
                out_ptr.dtype.element_ty
            )
            if pid_n == 0:
                tl.store(out_cols + offs_k[:, None], x, mask=mask_m[None, :])
        x = x.to(tl.float32)
        sum_sq += tl.sum(x * x, axis=0)
        nw = tl.load(nw_base + offs_k).to(tl.float32)
        # The GEMM operand is bf16, as in the unfused path.
        a = (x + x * nw[:, None]).to(w_ptr.dtype.element_ty)
        if USE_DOT:
            acc = tl.dot(w, a, acc)
        else:
            acc += tl.sum(
                w.to(tl.float32)[:, :, None] * a.to(tl.float32)[None, :, :], axis=1
            )

    tl.store(
        part_ptr + (pid_k * N_PAD + offs_n[:, None]) * M + rows[None, :],
        acc,
        mask=mask_m[None, :],
    )
    tl.store(sq_ptr + (pid_n * NUM_PARTS + pid_k) * M + rows, sum_sq, mask=mask_m)

    # The last of the NUM_PARTS programs of this tile reduces the partials.
    # The barrier orders every wave's partial stores before the release.
    tl.debug_barrier()
    count = tl.atomic_add(counter_ptr + pid_n, 1, sem="acq_rel", scope="gpu")
    if count == NUM_PARTS - 1:
        offs_p = tl.arange(0, NUM_PARTS)
        # Volatile loads bypass the CU caches, which may hold stale lines of
        # the partials buffer.
        parts = tl.load(
            part_ptr
            + (offs_p[:, None, None] * N_PAD + offs_n[None, :, None]) * M
            + rows[None, None, :],
            mask=mask_m[None, None, :],
            other=0.0,
            volatile=True,
        )
        sqs = tl.load(
            sq_ptr + (pid_n * NUM_PARTS + offs_p[:, None]) * M + rows[None, :],
            mask=mask_m[None, :],
            other=0.0,
            volatile=True,
        )
        parts = tl.sum(tl.reshape(parts, (HC, KSPLIT, BLOCK_N, BLOCK_M)), axis=1)
        sqs = tl.sum(tl.reshape(sqs, (HC, KSPLIT, BLOCK_M)), axis=1)
        rrms = tl.rsqrt(sqs / H + EPS)
        down = tl.sum(parts * rrms[:, None, :], axis=0)
        if pid_n == 0:
            offs_s = tl.arange(0, HC)
            tl.store(
                rrms_ptr + rows[None, :] * HC + offs_s[:, None],
                rrms,
                mask=mask_m[None, :],
            )
        # Round like the GEMM output, then the unfused silu kernel.
        down = down.to(lr_ptr.dtype.element_ty)
        x = down.to(tl.float32) / HC
        lr = x * tl.sigmoid(x)
        tl.store(
            lr_ptr + rows[None, :] * R + offs_n[:, None],
            lr.to(lr_ptr.dtype.element_ty),
            mask=mask_m[None, :] & (offs_n[:, None] < R),
        )
        if N_ROWS > R:
            mask_inj = (offs_n[:, None] >= R) & (offs_n[:, None] < R + HC)
            tl.store(
                inj_out_ptr + rows[None, :] * stride_inj_out + (offs_n[:, None] - R),
                down,
                mask=mask_m[None, :] & mask_inj,
            )
        tl.atomic_xchg(counter_ptr + pid_n, 0, sem="relaxed", scope="gpu")


@triton.jit
def _hc_up_mix_kernel(
    lr_ptr,
    w_ptr,
    x_ptr,
    rrms_ptr,
    nw_ptr,
    y_ptr,
    M,
    stride_x,
    stride_w,
    stride_y,
    H: tl.constexpr,
    HC: tl.constexpr,
    R: tl.constexpr,
    W_SHARED: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
) -> None:
    pid_j = tl.program_id(0)

    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    rows = offs_m.to(tl.int64)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    # The HC gate columns of this output tile, stream-major: [HC * BLOCK_J].
    streams = tl.reshape(
        tl.broadcast_to(tl.arange(0, HC)[:, None], (HC, BLOCK_J)), (HC * BLOCK_J,)
    )
    cols = tl.reshape(tl.arange(0, HC)[:, None] * H + offs_j[None, :], (HC * BLOCK_J,))

    w_rows = w_ptr + cols.to(tl.int64)[:, None] * stride_w
    acc = tl.zeros([HC * BLOCK_J, BLOCK_M], dtype=tl.float32)
    for r0 in tl.range(0, R, BLOCK_R):
        offs_r = r0 + tl.arange(0, BLOCK_R)
        w = tl.load(w_rows + offs_r[None, :])
        a = tl.load(
            lr_ptr + rows[None, :] * R + offs_r[:, None],
            mask=mask_m[None, :],
            other=0.0,
        )
        acc = tl.dot(w, a, acc)
    # The unfused up GEMM writes the gate in bf16.
    gate = acc.to(y_ptr.dtype.element_ty).to(tl.float32)

    # Rebuild the bf16 normalized input from the combined state.
    rrms = tl.load(
        rrms_ptr + rows[None, :] * HC + streams[:, None],
        mask=mask_m[None, :],
        other=0.0,
    )
    x = tl.load(
        x_ptr + rows[None, :] * stride_x + cols[:, None],
        mask=mask_m[None, :],
        other=0.0,
    )
    nw = tl.load(nw_ptr + (cols % H if W_SHARED else cols)).to(tl.float32)
    y = x.to(tl.float32) * rrms
    y += y * nw[:, None]
    xn = y.to(y_ptr.dtype.element_ty).to(tl.float32)

    mixed = tl.reshape(tl.sigmoid(gate) * xn, (HC, BLOCK_J, BLOCK_M))
    out = tl.sum(mixed, axis=0) / HC
    tl.store(
        y_ptr + rows[None, :] * stride_y + offs_j[:, None],
        out.to(y_ptr.dtype.element_ty),
        mask=mask_m[None, :],
    )


def hc_rdna4_mix(
    residual: torch.Tensor,
    block_output: torch.Tensor | None,
    injection: torch.Tensor | None,
    norm_weight: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    eps: float,
    hc_count: int,
    hc_lowrank: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run one site of 1 to `HC_RDNA4_MAX_TOKENS` tokens.

    Returns (combined state, block input, injection logits). Without
    `block_output` it is a plain mix and the state is `residual`. The injection
    is a column slice of a `[tokens, down rows]` buffer, as the chain's GEMM
    output is, and None when `w_down` has no inject rows.
    """
    num_tokens, dim = residual.shape
    hidden = dim // hc_count
    down_rows = w_down.shape[0]
    assert dim == hidden * hc_count
    assert (hidden, hc_count, hc_lowrank) == HC_RDNA4_SHAPE
    assert 1 <= num_tokens <= HC_RDNA4_MAX_TOKENS
    assert w_down.shape in ((hc_lowrank, dim), (_MAX_DOWN_ROWS, dim))
    assert w_up.shape == (dim, hc_lowrank)
    assert residual.stride(1) == w_down.stride(1) == w_up.stride(1) == 1
    assert norm_weight.is_contiguous() and norm_weight.numel() in (hidden, dim)
    if block_output is not None:
        assert injection is not None and injection.shape == (num_tokens, hc_count)
        assert block_output.shape == (num_tokens, hidden)
        assert block_output.stride(1) == injection.stride(1) == 1
    block_n, block_k, num_warps = _down_config(num_tokens)
    n_tiles = triton.cdiv(down_rows, block_n)
    num_parts = hc_count * _KSPLIT

    out = residual if block_output is None else residual.new_empty(residual.shape)
    partials = residual.new_empty(
        (num_parts, n_tiles * block_n, num_tokens), dtype=torch.float32
    )
    sum_sq = residual.new_empty((n_tiles, num_parts, num_tokens), dtype=torch.float32)
    rrms = residual.new_empty((num_tokens, hc_count), dtype=torch.float32)
    lowrank = residual.new_empty((num_tokens, hc_lowrank))
    injection_out = None
    if down_rows > hc_lowrank:
        injection_out = residual.new_empty((num_tokens, down_rows))[
            :, hc_lowrank : hc_lowrank + hc_count
        ]
    block_input = residual.new_empty((num_tokens, hidden))

    block_m = triton.next_power_of_2(num_tokens)
    _hc_down_kernel[(n_tiles, num_parts)](
        residual,
        residual if block_output is None else block_output,
        residual if injection is None else injection,
        norm_weight,
        w_down,
        out,
        partials,
        sum_sq,
        rrms,
        lowrank,
        lowrank if injection_out is None else injection_out,
        hc_rdna4_counters(),
        num_tokens,
        residual.stride(0),
        0 if block_output is None else block_output.stride(0),
        0 if injection is None else injection.stride(0),
        out.stride(0),
        w_down.stride(0),
        0 if injection_out is None else injection_out.stride(0),
        H=hidden,
        HC=hc_count,
        R=hc_lowrank,
        N_ROWS=down_rows,
        EPS=eps,
        HAS_COMBINE=block_output is not None,
        W_SHARED=norm_weight.numel() == hidden,
        KSPLIT=_KSPLIT,
        USE_DOT=num_tokens >= 4,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=num_warps,
    )
    _hc_up_mix_kernel[(hidden // _UP_BLOCK_J,)](
        lowrank,
        w_up,
        out,
        rrms,
        norm_weight,
        block_input,
        num_tokens,
        out.stride(0),
        w_up.stride(0),
        block_input.stride(0),
        H=hidden,
        HC=hc_count,
        R=hc_lowrank,
        W_SHARED=norm_weight.numel() == hidden,
        # The up kernel always uses tl.dot, whose token block is at least 16.
        BLOCK_M=max(block_m, 16),
        BLOCK_J=_UP_BLOCK_J,
        BLOCK_R=_UP_BLOCK_R,
        num_warps=_UP_WARPS,
    )
    return out, block_input, injection_out
