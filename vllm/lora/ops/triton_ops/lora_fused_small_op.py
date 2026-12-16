# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-kernel LoRA (shrink + expand) for small batches.

The default path launches a shrink and an expand kernel per LoRA linear, both
launch bound at decode batch sizes. This kernel computes
`y (+)= (x @ A[slot].T * scale) @ B[slot].T` for up to three slices in one
launch: every program recomputes the rank-r shrink of its token block for each
adapter slot present in the block, masks the rows of other slots and applies
its tile of B. Rows whose slot is -1 are left untouched, as in `lora_expand`.
"""

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

# Largest token count the fused path takes; larger batches use shrink + expand.
FUSED_LORA_MAX_TOKENS = 64


@triton.jit(do_not_specialize=["M"])
def _lora_fused_small_kernel(
    x_ptr,
    out_ptr,
    mapping_ptr,
    a0,
    a1,
    a2,
    b0,
    b1,
    b2,
    n0,
    n1,
    n2,
    c0,
    c1,
    c2,
    M,
    K: tl.constexpr,
    x_stride_m,
    out_stride_m,
    a_stride_slot,
    a_stride_r,
    scale,
    R: tl.constexpr,
    MAX_LORAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ADD_INPUTS: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    sl = tl.program_id(2)
    if sl == 0:
        a_base = a0
        b_base = b0
        n_size = n0
        col0 = c0
    elif sl == 1:
        a_base = a1
        b_base = b1
        n_size = n1
        col0 = c1
    else:
        a_base = a2
        b_base = b2
        n_size = n2
        col0 = c2
    if pid_n * BLOCK_N >= n_size:
        return
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    ids = tl.load(mapping_ptr + offs_m, mask=m_mask, other=-1)
    if tl.max(ids, axis=0) < 0:
        return
    offs_r = tl.arange(0, R)
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < n_size
    x_rows = x_ptr + offs_m.to(tl.int64)[:, None] * x_stride_m
    acc_out = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for s in tl.static_range(MAX_LORAS):
        in_slot = ids == s
        if tl.sum(in_slot.to(tl.int32), axis=0) > 0:
            a_rows = a_base + s * a_stride_slot + offs_r[:, None] * a_stride_r
            acc = tl.zeros((BLOCK_M, R), dtype=tl.float32)
            for k0 in range(0, K, BLOCK_K):
                kk = k0 + offs_k
                k_mask = kk < K
                xt = tl.load(
                    x_rows + kk[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                at = tl.load(a_rows + kk[None, :], mask=k_mask[None, :], other=0.0)
                acc += tl.dot(xt, tl.trans(at))
            acc = tl.where(in_slot[:, None], acc * scale, 0.0)
            bt = tl.load(
                b_base
                + s * n_size * R
                + offs_n[None, :].to(tl.int64) * R
                + offs_r[:, None],
                mask=n_mask[None, :],
                other=0.0,
            )
            acc_out += tl.dot(acc.to(bt.dtype), bt)
    out_ptrs = (
        out_ptr + offs_m.to(tl.int64)[:, None] * out_stride_m + col0 + offs_n[None, :]
    )
    o_mask = (m_mask & (ids >= 0))[:, None] & n_mask[None, :]
    if ADD_INPUTS:
        acc_out += tl.load(out_ptrs, mask=o_mask, other=0.0).to(tl.float32)
    tl.store(out_ptrs, acc_out.to(out_ptr.dtype.element_ty), mask=o_mask)


def lora_fused_small_supported(
    y: torch.Tensor,
    x: torch.Tensor,
    lora_a_stacked: tuple[torch.Tensor, ...],
    lora_b_stacked: tuple[torch.Tensor, ...],
    output_slices: tuple[int, ...],
) -> bool:
    if x.size(0) > FUSED_LORA_MAX_TOKENS or not 1 <= len(lora_a_stacked) <= 3:
        return False
    a, b = lora_a_stacked[0], lora_b_stacked[0]
    r = a.size(-2)
    return (
        x.ndim == 2
        and x.stride(-1) == 1
        and y.is_contiguous()
        and x.dtype == a.dtype == b.dtype
        and x.dtype in (torch.float16, torch.bfloat16)
        and r >= 16
        and (r & (r - 1)) == 0
        and b.size(-1) == r
        and all(t.is_contiguous() for t in lora_a_stacked + lora_b_stacked)
        and all(t.shape[:-2] == a.shape[:-2] for t in lora_a_stacked)
        and all(t.shape[-2:] == a.shape[-2:] for t in lora_a_stacked)
        and all(t.size(-1) == r for t in lora_b_stacked)
        and all(t.size(-2) == n for t, n in zip(lora_b_stacked, output_slices))
    )


def _lora_fused_small(
    y: torch.Tensor,
    x: torch.Tensor,
    lora_a_stacked: list[torch.Tensor],
    lora_b_stacked: list[torch.Tensor],
    token_lora_mapping: torch.Tensor,
    no_lora_flag_cpu: torch.Tensor,
    scale: float,
    add_inputs: bool = True,
) -> None:
    """`y[:, slice_i] (+)= (x @ A_i[slot].T * scale) @ B_i[slot].T` per token.

    Shapes: `lora_a_stacked[i]` is `[max_loras, 1, r, K]`, `lora_b_stacked[i]`
    is `[max_loras, 1, N_i, r]` and `token_lora_mapping` is `[M]`, the slot of
    each token or -1 for none.
    """
    M, K = x.shape
    if M == 0 or no_lora_flag_cpu.item():
        return
    y = y.view(-1, y.shape[-1])
    assert y.stride(-1) == 1 and x.stride(-1) == 1
    n = len(lora_a_stacked)
    a = [t.view(t.size(0), t.size(-2), t.size(-1)) for t in lora_a_stacked]
    b = [t.view(t.size(0), t.size(-2), t.size(-1)) for t in lora_b_stacked]
    sizes = [t.size(1) for t in b]
    cols, c = [], 0
    for s in sizes:
        cols.append(c)
        c += s
    while len(a) < 3:
        a.append(a[0])
        b.append(b[0])
        sizes.append(0)
        cols.append(0)
    max_loras, r = a[0].size(0), a[0].size(1)
    block_m = 16 if M <= 16 else (32 if M <= 32 else 64)
    block_n = 128
    grid = (triton.cdiv(max(sizes), block_n), triton.cdiv(M, block_m), n)
    _lora_fused_small_kernel[grid](
        x,
        y,
        token_lora_mapping,
        a[0],
        a[1],
        a[2],
        b[0],
        b[1],
        b[2],
        sizes[0],
        sizes[1],
        sizes[2],
        cols[0],
        cols[1],
        cols[2],
        M,
        K,
        x.stride(0),
        y.stride(0),
        a[0].stride(0),
        a[0].stride(1),
        scale,
        R=r,
        MAX_LORAS=max_loras,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=128,
        ADD_INPUTS=add_inputs,
        num_warps=4,
    )


try:
    direct_register_custom_op(
        op_name="lora_fused_small",
        op_func=_lora_fused_small,
        mutates_args=["y"],
    )
    lora_fused_small = torch.ops.vllm.lora_fused_small
except AttributeError:
    lora_fused_small = _lora_fused_small
