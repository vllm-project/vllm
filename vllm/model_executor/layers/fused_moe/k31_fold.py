# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fold launches of the NVFP4 MegaMoE for the TP8 x DCP8 hybrid decode (opt-in; the caller decides).

In a TP group of 8 consecutive EP ranks every rank holds all group rows after the attention all-reduce. A fold
launch takes this rank's latent column slice (hidden/8 columns) of every group row instead of its own rows' full
latent:
  - `quantize_slice` stages the slice packed flat into this rank's symmetric x / x_sf buffers (group row r at bytes
    r * hidden/16 and scale words r * hidden/512; the arithmetic of prepare_megamoe's NVFP4 activation stage with the
    static input scale, so the bytes equal the stock staging's bytes of those columns), and the per-expert L1/L2
    alphas as that stage does;
  - the fold MegaMoE kernel (header from cmake/patches/deepgemm_nvfp4_mega_moe_fold_k31.patch, launch pre-dispatched by k31_predispatch fold=True) pulls
    each row's 8 slices from the group, and returns this rank's column slice of the routed latent for every group
    row, bitwise equal to those columns of the stock output.
Routing (router, top-k, EPLB, slots) stays with each row's owner, as in the stock launch.
"""

import os

import torch

from vllm.triton_utils import tl, triton

FOLD_TP = 8
# K31_PX=1: pre-dispatch and stage a fold launch with one early kernel (experts.k31_px)
_PX = os.environ.get("K31_PX", "0") == "1"


@triton.jit
def _pack_bytes(values, NUM_BYTES: tl.constexpr):
    offsets = tl.arange(0, NUM_BYTES)
    return tl.sum(values.to(tl.uint32) << (offsets * 8), axis=-1).to(tl.int32)


@triton.jit(do_not_specialize=["num_rows", "static_x_scale"])
def _fold_slice_kernel(
    xk,
    x_out,
    x_sf,
    x_scales,
    w2_global_scale,
    l2_alpha,
    a2_scales,
    l1_global_scale,
    l1_alpha_out,
    xk_stride_m,
    num_rows,
    static_x_scale,
    slice_idx,
    SLICE: tl.constexpr,
    num_local_experts: tl.constexpr,
    BLOCK_E: tl.constexpr,
    HAS_A2: tl.constexpr,
):
    # Grid (row, 64-column word of the slice). Same per-16 arithmetic as _prepare_megamoe_nvfp4_inputs_kernel
    # (STATIC_X): divide by the static scale, E4M3 block scale = max|v| / 6 clamped to [2^-9, 448], E2M1 codes by
    # round-to-nearest-even thresholds.
    row = tl.program_id(0)
    word = tl.program_id(1)
    if (row == 0) & (word == 0):
        experts = tl.arange(0, BLOCK_E)
        expert_mask = experts < num_local_experts
        alpha = tl.load(w2_global_scale + experts, mask=expert_mask)
        if HAS_A2:
            a2 = tl.load(a2_scales + experts, mask=expert_mask, other=1.0)
            tl.store(l2_alpha + experts, alpha * a2, mask=expert_mask)
            tl.store(x_scales + experts, a2, mask=expert_mask)
        else:
            tl.store(l2_alpha + experts, alpha * 1.0, mask=expert_mask)
        g1 = tl.load(l1_global_scale + experts, mask=expert_mask)
        g1 = g1 * static_x_scale
        tl.store(l1_alpha_out + experts, g1, mask=expert_mask)
    if row >= num_rows:
        return
    cols = word * 64 + tl.arange(0, 64)
    hidden = tl.load(xk + row.to(tl.int64) * xk_stride_m + cols)
    values = tl.reshape(tl.div_rn(hidden.to(tl.float32), static_x_scale), [4, 16])
    block_scale = tl.max(tl.abs(values), axis=1) * (1.0 / 6.0)
    block_scale = tl.minimum(tl.maximum(block_scale, 2.0**-9), 448.0)
    block_scale = block_scale.to(tl.float8e4nv)
    values = tl.div_rn(values, block_scale.to(tl.float32)[:, None])
    magnitude = tl.abs(values)
    code = (
        (magnitude > 0.25).to(tl.int32)
        + (magnitude >= 0.75).to(tl.int32)
        + (magnitude > 1.25).to(tl.int32)
        + (magnitude >= 1.75).to(tl.int32)
        + (magnitude > 2.5).to(tl.int32)
        + (magnitude >= 3.5).to(tl.int32)
        + (magnitude > 5.0).to(tl.int32)
    )
    code = tl.where((values < 0) & (code != 0), code | 8, code)
    low, high = tl.split(tl.reshape(code, [32, 2]))
    byte_ids = row.to(tl.int64) * (SLICE // 2) + word * 32 + tl.arange(0, 32)
    tl.store(x_out + byte_ids, (low | (high << 4)).to(tl.uint8))
    sf_bytes = tl.reshape(block_scale.to(tl.uint8, bitcast=True), [1, 4])
    sf_word = tl.reshape(_pack_bytes(sf_bytes, 4), [1])
    sf_ids = row.to(tl.int64) * (SLICE // 64) + word + tl.arange(0, 1)
    tl.store(x_sf + sf_ids, sf_word)


def quantize_slice(
    xk,
    x,
    x_sf,
    x_scales,
    slice_idx,
    static_x_scale,
    w2_global_scale,
    l2_alpha,
    a2_scales,
    l1_global_scale,
    l1_alpha_out,
):
    """Stage `xk` ([rows, hidden/8] BF16, this rank's slice of each group row) packed flat into x / x_sf (rows /
    8 full rows' bytes). `slice_idx` is not part of the address (each rank packs its own slice)."""
    rows, sl = xk.shape
    assert (
        xk.dtype == torch.bfloat16
        and xk.stride(1) == 1
        and sl % 64 == 0
        and rows % FOLD_TP == 0
    )
    assert (
        x.shape[1] * 2 == sl * FOLD_TP
        and x_sf.shape[1] * 64 == sl * FOLD_TP
        and x.shape[0] * FOLD_TP >= rows
    )
    assert x.is_contiguous() and x_sf.is_contiguous()
    n = l2_alpha.numel()
    _fold_slice_kernel[(max(rows, 1), sl // 64)](
        xk,
        x.view(torch.uint8),
        x_sf,
        x_scales,
        w2_global_scale,
        l2_alpha,
        a2_scales,
        l1_global_scale,
        l1_alpha_out,
        xk.stride(0),
        rows,
        float(static_x_scale),
        int(slice_idx),
        SLICE=sl,
        num_local_experts=n,
        BLOCK_E=triton.next_power_of_2(max(n, 1)),
        HAS_A2=a2_scales is not None,
        num_warps=1,
    )


def tp_groups_are_ep_blocks(symm_group, tp: int) -> bool:
    """Whether this rank's TP group is the EP block base .. base + tp - 1 of the MegaMoE group, in TP rank order."""
    import torch.distributed as dist

    from vllm.distributed import get_tp_group

    ep_ranks = list(dist.get_process_group_ranks(symm_group))
    tp_ranks = list(get_tp_group().ranks)
    if len(tp_ranks) != tp or any(r not in ep_ranks for r in tp_ranks):
        return False
    pos = [ep_ranks.index(r) for r in tp_ranks]
    return pos[0] % tp == 0 and pos == list(range(pos[0], pos[0] + tp))


def inline_norm_level(layers, device) -> int:
    """Return 0 for fallback, 1 for shared B10, or 2 for B10 plus register B11."""
    import math
    from pathlib import Path

    from vllm.utils.deep_gemm import _import_deep_gemm

    if len(layers) != 92 or os.getenv("DG_K31_M1_WIDE") != "1":
        return 0
    # K9 chooses a different JIT header without the inline implementation.
    if any(
        os.getenv(key, "0") != "0"
        for key in (
            "DG_K9B_PACKED",
            "DG_K9D_QWG",
            "DG_K9_EPI_THREADS",
            "DG_K31_K9_HEADER",
        )
    ):
        return 0
    if torch.cuda.get_device_properties(device).multi_processor_count != 152:
        return 0
    dg = _import_deep_gemm()
    if dg is None:
        return 0
    # A header-only overlay may be older than the installed wrapper.
    header = (
        Path(dg.__file__).parent / "include" / "deep_gemm" / "impls"
        / "sm100_nvfp4_mega_moe.cuh"
    )
    try:
        text = header.read_text()
        if "DG_K31_FOLD_NORM_SUPPORTED" not in text:
            return 0
    except OSError:
        return 0
    register = "DG_K31_FOLD_REG_SUPPORTED" in text
    for layer in layers:
        ex, fold = layer.moe.experts, layer.fold
        kernel = getattr(dg, ex.weight_format.kernel, None)
        if not (
            ex.weight_format.name == "nvfp4"
            and getattr(kernel, "k31_fold_norm", False)
            and (ex.num_local_experts, ex.hidden_size, ex.intermediate_size)
            == (19, 3584, 3072)
            and ex.fast_math
            and ex.ckpt_scales
            and not ex.has_fused_shared_experts
            and fold is not None
            and fold.tags is not None
            and fold.hidden == 3584
            and fold.gamma.shape == (448,)
            and fold.gamma.dtype in (torch.bfloat16, torch.float32)
            and math.isfinite(fold.eps)
            and fold.eps > 0
        ):
            return 0
        register = register and getattr(kernel, "k31_fold_reg", ()) == (88,)
        alpha = ex._l2_alpha
        if not (
            alpha.shape == (19,)
            and alpha.dtype == torch.float32
            and alpha.is_cuda
            and alpha.is_contiguous()
            and alpha.device == fold.gamma.device
        ):
            return 0
    return 2 if register else 1


@torch.no_grad()
def pack_norm(experts, fold) -> tuple[torch.Tensor, int, float]:
    """Share the first 19 scales with staging, which refreshes them each step."""
    alpha = experts._l2_alpha
    buf = alpha.new_empty(468)
    buf[:19].copy_(alpha)
    buf[19] = fold.eps
    buf[20:].copy_(fold.gamma)
    experts._l2_alpha = buf[:19]
    return buf, fold.gamma.data_ptr(), fold.eps


def fold_forward(
    experts,
    xk: torch.Tensor,
    topk_weights=None,
    topk_ids=None,
    tp: int = FOLD_TP,
    want_sumsq: bool = False,
    *,
    compressed: bool = False,
    prefetch: bool = False,
    peer_scales: bool = False,
    small_fold: bool = False,
    cohort: bool = False,
    fold_payload: torch.Tensor | None = None,
):
    """Fold forward of a DeepGemmMegaMoEExperts layer (pre-dispatch M1, checkpoint scales).

    `xk`: [8 * chunk, hidden/8] BF16, this TP rank's latent column slice of every group row (TP rank p's rows at
    p * chunk). The launch is pre-dispatched with fold=True: either earlier on a side stream
    (experts.k31_predispatch(weights, ids, fold=True), which leaves the event this call waits for), or here on the
    current stream from `topk_weights` / `topk_ids` (this rank's own chunk rows). Returns y [8 * chunk, hidden/8]
    BF16, this rank's column slice of the routed latent (top-k weighted sum) of every group row; with `want_sumsq`,
    (y, sumsq) where sumsq [8 * chunk] FP32 is the per-row sum of squares of the BF16 routed latent over all hidden
    columns (each slice's sum in a fixed lane order, the 8 slice sums added in slice order); with want_sumsq="tags",
    (y, None) and no sum kernel (the caller waits on experts.k31_fold_sumsq_tags() itself)."""
    from vllm.utils.deep_gemm import _import_deep_gemm

    deep_gemm = _import_deep_gemm()
    rows, sl = xk.shape
    assert tp == FOLD_TP
    assert (
        rows % FOLD_TP == 0
        and sl * FOLD_TP == experts.hidden_size
        and rows // FOLD_TP <= experts.max_num_tokens
    )
    assert (
        experts.weight_format.uses_nvfp4_api
        and experts.ckpt_scales
        and not experts.has_fused_shared_experts
    )
    pre_event = getattr(experts, "_k31_pre_event", None)
    experts._k31_pre_event = None
    # K31_PX=2: front() launched this launch's routing (pre stream) and staging (down projection stream)
    staged = getattr(experts, "_k31_px_split", False)
    experts._k31_px_split = False
    if pre_event is None:
        assert (
            topk_weights is not None
            and topk_ids is not None
            and topk_ids.shape[0] * FOLD_TP == rows
        ), (
            "a fold launch is pre-dispatched: pass this rank's top-k or call k31_predispatch(..., fold=True)"
        )
        staged = _PX and experts.k31_px(topk_weights, topk_ids, xk)
        if not staged:
            experts.k31_predispatch(topk_weights, topk_ids, fold=True)
    symm_buffer = experts.get_symm_buffer()
    slice_idx = symm_buffer.group.rank() % FOLD_TP
    if not staged:
        quantize_slice(
            xk,
            symm_buffer.x,
            symm_buffer.x_sf,
            symm_buffer.x_scales,
            slice_idx,
            experts.x_static_scale or 1.0,
            experts.w2_weight_scale_2,
            experts._l2_alpha,
            experts._k31_a2_scales,
            experts.w13_weight_scale_2[0],
            experts._l1_alpha_ckpt,
        )
    kwargs = dict(experts._kernel_kwargs)
    kwargs.update(
        l1_alpha=experts._l1_alpha_ckpt,
        l2_alpha=experts._l2_alpha,
        l2_activation_scale=1.0,
        use_x_scales=False,
    )
    if (
        cohort
        and staged
        and pre_event is not None
        and want_sumsq == "tags"
        and rows == 128
        and compressed
        and not (small_fold or prefetch or peer_scales)
        and fold_payload is None
        and symm_buffer.num_experts == 912
        and symm_buffer.num_max_tokens_per_rank == 1920
        and symm_buffer.group.size() == 48
    ):
        from vllm.model_executor.layers.fused_moe import k31_predispatch

        if k31_predispatch.header_supports_ep48_cohort():
            kwargs["l2_activation_scale"] = 37634.5
    elif small_fold:
        # Select by the logical graph decision. Several k5 and k7 batches
        # share a padded chunk size. Static scales come from the expert buffer.
        assert staged and pre_event is not None and rows <= 5 * FOLD_TP
        assert not (prefetch or peer_scales or fold_payload is not None)
        kwargs["l2_activation_scale"] = 37629.5
    elif (
        (prefetch or peer_scales)
        and compressed
        and staged
        and pre_event is not None
        and not experts.has_fused_shared_experts
    ):
        # With static per-expert scales this scalar is unused by the math.
        # Select independent DeepGEMM JIT keys for scale expansion and FC1 prefetch.
        if peer_scales:
            kwargs["l2_activation_scale"] = 37633.5 if prefetch else 37631.5
        elif rows in (56, 64):
            # Two experts and no empty-slot wait before first use of FC2.
            kwargs["l2_activation_scale"] = 37632.5
        else:
            kwargs["l2_activation_scale"] = 37630.5
    if fold_payload is not None:
        assert staged and pre_event is not None and want_sumsq == "tags"
        assert compressed and prefetch
        if peer_scales:
            assert rows == 80 and kwargs["l2_activation_scale"] == 37633.5
        else:
            assert rows == 88
            assert kwargs["l2_activation_scale"] == 37630.5
        assert fold_payload.shape == (468,) and fold_payload.is_contiguous()
        assert fold_payload.data_ptr() == experts._l2_alpha.data_ptr()
        kwargs["l2_alpha"] = fold_payload
    # The kernel's own-token count is the chunk (BLOCK_M and dispatch shapes as the stock launch); its fold combine
    # writes 8 * chunk rows of hidden/8 columns into the same bytes as a [chunk, hidden] output
    y = torch.empty(
        rows // FOLD_TP, experts.hidden_size, device=xk.device, dtype=torch.bfloat16
    )
    if pre_event is not None:
        torch.cuda.current_stream().wait_event(pre_event)
    getattr(deep_gemm, experts.weight_format.kernel)(
        y,
        experts._k31_fold_weights("w13", compressed),
        experts._k31_fold_weights("w2", compressed),
        symm_buffer,
        fast_math=experts.fast_math,
        **kwargs,
    )
    y = y.view(rows, sl)
    if not want_sumsq:
        return y
    from vllm.model_executor.layers.fused_moe import k31_predispatch

    if want_sumsq == "tags" or not k31_predispatch.fold_sumsq_ok(
        symm_buffer, rows // FOLD_TP
    ):
        # "tags": the caller waits on the tagged words itself (experts.k31_fold_sumsq_tags()); no room for the
        # tagged words at this chunk (k31_fold_sumsq_ok False): the caller sums itself
        return y, None
    return y, k31_predispatch.fold_sumsq(symm_buffer, rows)
