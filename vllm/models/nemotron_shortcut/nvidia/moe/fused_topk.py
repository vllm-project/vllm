# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The logit-space router's top-k in one kernel.

`NemotronShortcutMoE.route_logit_space` runs as a chain of torch ops:
`topk(logits + bias, sorted=False)` (radix-select gatherTopK), `gather`,
`sigmoid`, `sum`, `+ 1e-20`, `/`, `* routed_scaling_factor` and the router's
int32 cast, nine kernels per MoE layer. `fused_logit_bias_topk` runs them as
one launch, one warp per row, with the same results:
- Selection: torch.topk's order on float32 (its radix keys: NaN above
  everything, +0.0 above -0.0); among equal keys the lower index wins, as in
  gatherTopK's prefix-scan fill.
- Order of the ids: torch.topk(sorted=False)'s: the ids whose key is strictly
  above the k-th key in ascending id order, then the ids equal to the k-th
  key in ascending id order.
- Weights: torch's float32 sigmoid `1 / (1 + expf(-x))` (libdevice expf, IEEE
  division) of the unbiased score; the renormalizing sum in the order of
  torch's reduction of a contiguous row of k <= 32 floats (block_width =
  last_pow2(k) lanes, lane x adds slots x and x + block_width, then halving:
  lane x adds lane x + block_width / 2, ..., then lane x + 1; for k = 6:
  (a0 + a2) + (a1 + a3), a_x = s_x + s_x+4), `+ eps`, an IEEE division and the
  scaling factor. With FTZ libdevice math the results differ from torch's
  only where a sigmoid or a weight is a float32 denormal (scores below about
  -87).
vLLM's fused routers select on `sigmoid(logits) + bias`, a different
selection, so they cannot serve this router.
"""

import torch

from vllm.triton_utils import tl, tldevice, triton

# The largest top-k the kernel takes.
_MAX_TOP_K = 31
_EPS = 1e-20
# Signed int32 radix keys: INT32_MIN is no float's key (it marks padding and
# taken lanes), INT32_MAX is NaN's.
_KEY_MIN = tl.constexpr(-2147483648)
_KEY_MAX = tl.constexpr(2147483647)


@triton.jit
def _torch_sigmoid(x):
    den = 1.0 + tldevice.exp(-x)
    return tldevice.div_rn(tl.full(den.shape, 1.0, tl.float32), den)


@triton.jit
def _halving_tree_sum(a, N: tl.constexpr):
    # shfl_down with offsets N / 2, ..., 2, 1: element i + N / 2 onto element i
    if N == 32:
        a = tl.sum(tl.reshape(a, (2, 16)), axis=0)
        a = tl.sum(tl.reshape(a, (2, 8)), axis=0)
        a = tl.sum(tl.reshape(a, (2, 4)), axis=0)
        a = tl.sum(tl.reshape(a, (2, 2)), axis=0)
    elif N == 16:
        a = tl.sum(tl.reshape(a, (2, 8)), axis=0)
        a = tl.sum(tl.reshape(a, (2, 4)), axis=0)
        a = tl.sum(tl.reshape(a, (2, 2)), axis=0)
    elif N == 8:
        a = tl.sum(tl.reshape(a, (2, 4)), axis=0)
        a = tl.sum(tl.reshape(a, (2, 2)), axis=0)
    elif N == 4:
        a = tl.sum(tl.reshape(a, (2, 2)), axis=0)
    return tl.sum(a, axis=0)


@triton.jit
def _row_sum(s, BLOCK_K: tl.constexpr):
    """Sum of the valid slots of s ([BLOCK_K], zeros past top_k; BLOCK_K = 2 x
    last_pow2(top_k)) in torch's order. Adding a zero slot is exact."""
    BW: tl.constexpr = BLOCK_K // 2
    # torch: lane x holds slot x + slot x + BW, then shfl_down BW / 2, ..., 1
    a = tl.sum(tl.reshape(s, (2, BW)), axis=0)
    return _halving_tree_sum(a, BW)


@triton.jit
def _fused_logit_bias_topk_kernel(
    scores_ptr,
    bias_ptr,
    weights_ptr,
    ids_ptr,
    pad_ptr,
    stride_row,
    routed_scaling_factor,
    eps,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    HAS_PAD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_ptr = scores_ptr + row * stride_row
    offs = tl.arange(0, BLOCK_E)
    emask = offs < E
    x = tl.load(row_ptr + offs, mask=emask, other=0.0)
    x = x + tl.load(bias_ptr + offs, mask=emask, other=0.0)

    # torch.topk's radix key (TopKTypeConfig<float>), as a signed int32 with
    # the same order: NaN largest, then +inf, ..., +0.0, -0.0, ..., -inf.
    bits = x.to(tl.int32, bitcast=True)
    key = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    key = tl.where(x != x, _KEY_MAX, key)
    key = tl.where(emask, key, _KEY_MIN)

    kslot = tl.arange(0, BLOCK_K)
    valid = kslot < K
    sel_id = tl.zeros([BLOCK_K], dtype=tl.int32)
    sel_key = tl.full([BLOCK_K], _KEY_MAX, dtype=tl.int32)
    for j in tl.static_range(K):
        m = tl.max(key, axis=0)
        idx = tl.min(tl.where(key == m, offs, BLOCK_E), axis=0)
        sel_id = tl.where(kslot == j, idx, sel_id)
        sel_key = tl.where(kslot == j, m, sel_key)
        key = tl.where(offs == idx, _KEY_MIN, key)

    # torch.topk(sorted=False): keys above the k-th first, then keys equal
    # to it, each group in ascending id order.
    kth = tl.min(sel_key, axis=0)
    grp = (sel_key == kth).to(tl.int32)
    c = tl.where(valid, grp * BLOCK_E + sel_id, 2 * BLOCK_E + kslot)
    pos = tl.sum((c[None, :] < c[:, None]).to(tl.int32), axis=1)
    out_id = tl.sum(
        tl.where(pos[None, :] == kslot[:, None], sel_id[None, :], 0), axis=1
    )

    # the unbiased score of each selected id (the row is in L1)
    sx = tl.load(row_ptr + out_id, mask=valid, other=0.0)
    s = tl.where(valid, _torch_sigmoid(sx), 0.0)
    if RENORMALIZE:
        total = _row_sum(s, BLOCK_K) + eps
        den = tl.full([BLOCK_K], 0.0, tl.float32) + total
        w = tldevice.div_rn(s, den)
    else:
        w = s
    w = w * routed_scaling_factor

    if HAS_PAD:
        # a padding row: id -1 (no rank's expert), weight 0
        pad = tl.load(pad_ptr + row) != 0
        out_id = tl.where(pad, -1, out_id)
        w = tl.where(pad, 0.0, w)

    out = row * K + kslot
    tl.store(weights_ptr + out, w, mask=valid)
    tl.store(ids_ptr + out, out_id.to(ids_ptr.dtype.element_ty), mask=valid)


def fused_topk_supported(top_k: int, num_experts: int) -> bool:
    """Whether `fused_logit_bias_topk` takes `top_k` of `num_experts`."""
    return 0 < top_k <= min(num_experts, _MAX_TOP_K)


def fused_logit_bias_topk(
    scores: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    *,
    renormalize: bool,
    routed_scaling_factor: float,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-`top_k` of `scores + bias` per row, weighted by the unbiased
    sigmoid scores (`NemotronShortcutMoE.route_logit_space`).

    Returns (weights float32 [T, top_k], ids int32 [T, top_k]): the sigmoid of
    each selected id's score in `scores` (float32 [T, E]), divided by the
    row's sum plus 1e-20 if `renormalize`, times `routed_scaling_factor`.
    `is_padding` (bool `[T]`): its rows get id -1 and weight 0; every other
    row is unchanged.
    """
    assert scores.dim() == 2 and scores.dtype == torch.float32, scores.dtype
    if scores.stride(-1) != 1:
        scores = scores.contiguous()
    num_tokens, num_experts = scores.shape
    assert fused_topk_supported(top_k, num_experts), (top_k, num_experts)
    assert bias.dtype == torch.float32 and bias.shape == (num_experts,)
    bias = bias.contiguous()
    weights = torch.empty(
        (num_tokens, top_k), dtype=torch.float32, device=scores.device
    )
    ids = torch.empty((num_tokens, top_k), dtype=torch.int32, device=scores.device)
    if num_tokens == 0:
        return weights, ids
    if is_padding is not None:
        assert is_padding.dtype == torch.bool and is_padding.shape == (num_tokens,)
        assert is_padding.is_contiguous() and is_padding.device == scores.device
    # 2 x last_pow2(top_k): the renormalizing sum pairs slot x with x + BLOCK_K / 2
    block_k = 2 * (1 << (top_k.bit_length() - 1))
    _fused_logit_bias_topk_kernel[(num_tokens,)](
        scores,
        bias,
        weights,
        ids,
        is_padding if is_padding is not None else scores,
        scores.stride(0),
        float(routed_scaling_factor),
        _EPS,
        E=num_experts,
        BLOCK_E=triton.next_power_of_2(num_experts),
        K=top_k,
        BLOCK_K=block_k,
        RENORMALIZE=renormalize,
        HAS_PAD=is_padding is not None,
        num_warps=1,
    )
    return weights, ids
