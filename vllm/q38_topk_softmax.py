"""Q38 P14: decode-size top-k softmax routing (Triton): one single-warp CTA per token.

Replaces torch.ops._moe_C.topk_softmax for small M (the stock launcher runs one
32-thread CTA for the whole batch: ~5 us at M=4 / E=512 / k=10). Same contract:
softmax over E logits in fp32, top-k by probability (ties -> lower expert id),
optional renormalization over the selected k, padded rows get expert id -1 and weight
0, token_expert_indices[r, k] = k * M + r.  Selection uses one packed (prob bits,
~index) max-reduction per k.
"""

import os

import triton
import triton.language as tl

_PDL = os.environ.get("Q38_TOPK_PDL", "0") == "1"


@triton.jit
def _topk_softmax_kernel(
    logits_ptr,
    w_ptr,
    ids_ptr,
    src_ptr,
    pad_ptr,
    M,
    stride_l,
    stride_w,
    stride_i,
    stride_s,
    E: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    RENORM: tl.constexpr,
    HAS_PAD: tl.constexpr,
    launch_pdl: tl.constexpr = False,
):
    row = tl.program_id(0)
    offs = tl.arange(0, E)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    x = tl.load(logits_ptr + row * stride_l + offs).to(tl.float32)
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    p = e / tl.sum(e, 0)
    # p >= 0: its IEEE bits order like the value; low word = E-1-idx so ties pick the
    # lower expert id
    key = (p.to(tl.int32, bitcast=True).to(tl.int64) << 32) | (E - 1 - offs).to(
        tl.int64
    )
    ko = tl.arange(0, KP)
    vals = tl.zeros([KP], dtype=tl.float32)
    idxs = tl.zeros([KP], dtype=tl.int32)
    for k in tl.static_range(K):
        best = tl.max(key, 0)
        i = (E - 1 - (best & 0xFFFFFFFF)).to(tl.int32)
        v = (best >> 32).to(tl.int32).to(tl.float32, bitcast=True)
        vals = tl.where(ko == k, v, vals)
        idxs = tl.where(ko == k, i, idxs)
        key = tl.where(offs == i, -1, key)
    km = ko < K
    if RENORM:
        vals = vals / tl.sum(tl.where(km, vals, 0.0), 0)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    if HAS_PAD:
        pad = tl.load(pad_ptr + row).to(tl.int1)
        idxs = tl.where(pad, -1, idxs)
        vals = tl.where(pad, 0.0, vals)
    tl.store(w_ptr + row * stride_w + ko, vals, mask=km)
    tl.store(ids_ptr + row * stride_i + ko, idxs.to(ids_ptr.dtype.element_ty), mask=km)
    tl.store(src_ptr + row * stride_s + ko, ko * M + row, mask=km)


def topk_softmax(
    topk_weights,
    topk_ids,
    token_expert_indices,
    gating_output,
    renormalize,
    is_padding=None,
):
    M, E = gating_output.shape
    K = topk_ids.shape[1]
    assert E & (E - 1) == 0 and gating_output.stride(1) == 1
    _topk_softmax_kernel[(M,)](
        gating_output,
        topk_weights,
        topk_ids,
        token_expert_indices,
        is_padding if is_padding is not None else gating_output,
        M,
        gating_output.stride(0),
        topk_weights.stride(0),
        topk_ids.stride(0),
        token_expert_indices.stride(0),
        E=E,
        K=K,
        KP=triton.next_power_of_2(K),
        RENORM=bool(renormalize),
        HAS_PAD=is_padding is not None,
        num_warps=1,
        **({"launch_pdl": True} if _PDL else {}),
    )
