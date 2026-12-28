# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode.tree_core import MAX_TREE_DRAFTS

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator

# The feature is a log-odds, log(q / (1 - q)), which a row carrying all of its
# mass on one token sends to infinity. Clamp it symmetrically.
_MAX_LOG_ODDS = 40.0

# Cold-start coefficients: the median slope and intercept fitted online across
# DeepSeek-V4-Flash, Muse-Glimmer-30B, MiMo-V2.5-Pro, Inkling and Kimi-K2.5.
# Log-loss is flat near the optimum, so one starting point serves all of them
# and a real fit replaces it within a refit or two.
_INIT_SLOPE = 0.5
_INIT_BIAS = -0.2


@triton.jit
def _irls_weight_resid(pred, label, observed):
    w = tl.where(observed, tl.maximum(pred * (1.0 - pred), 1.0e-4), 0.0)
    return w, tl.where(observed, label - pred, 0.0)


@triton.jit
def _accum_cell_stats(info_ptr, grad_ptr, counts_ptr, cell, a, b, c, g0, g1, cnt):
    tl.store(info_ptr + cell * 3 + 0, tl.load(info_ptr + cell * 3 + 0) + a)
    tl.store(info_ptr + cell * 3 + 1, tl.load(info_ptr + cell * 3 + 1) + b)
    tl.store(info_ptr + cell * 3 + 2, tl.load(info_ptr + cell * 3 + 2) + c)
    tl.store(grad_ptr + cell * 2 + 0, tl.load(grad_ptr + cell * 2 + 0) + g0)
    tl.store(grad_ptr + cell * 2 + 1, tl.load(grad_ptr + cell * 2 + 1) + g1)
    tl.store(counts_ptr + cell, tl.load(counts_ptr + cell) + cnt)


@triton.jit(do_not_specialize=["num_reqs"])
def _accumulate_kernel(
    info_ptr,
    grad_ptr,
    idx_mapping_ptr,
    num_sampled_ptr,
    num_rejected_ptr,
    features_ptr,
    features_stride,
    pred_ptr,
    pred_stride,
    valid_ptr,
    valid_stride,
    cell_ids_ptr,
    cell_ids_stride,
    counts_ptr,
    num_reqs,
    NUM_SPECULATIVE_STEPS: tl.constexpr,
    NUM_BANKS: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    cell = tl.program_id(0).to(tl.int64)
    step = cell % NUM_SPECULATIVE_STEPS if NUM_BANKS > 1 else cell
    req_block = tl.arange(0, BLOCK_R)
    req_mask = req_block < num_reqs
    req_state_block = tl.load(idx_mapping_ptr + req_block, mask=req_mask, other=-1).to(
        tl.int64
    )
    req_mask = req_mask & (req_state_block >= 0)
    safe_req_state = tl.maximum(req_state_block, 0)

    num_sampled = tl.load(num_sampled_ptr + req_block, mask=req_mask, other=0).to(
        tl.int64
    )
    # Subtract bonus token.
    num_accepted = tl.maximum(num_sampled - 1, 0)
    num_rejected = tl.load(num_rejected_ptr + req_block, mask=req_mask, other=0).to(
        tl.int64
    )
    num_admitted = num_accepted + num_rejected

    feature = tl.load(
        features_ptr + safe_req_state * features_stride + step,
        mask=req_mask,
        other=0.0,
    ).to(tl.float32)
    pred = tl.load(
        pred_ptr + safe_req_state * pred_stride + step,
        mask=req_mask,
        other=0.0,
    ).to(tl.float32)
    valid = tl.load(
        valid_ptr + safe_req_state * valid_stride + step,
        mask=req_mask,
        other=False,
    )

    # The accepted tokens and the first rejected draft token (if one exists) are
    # "observed" and given labels. Floor Fisher curvature at 1e-4 so FP32
    # sigmoid saturation (pred == 1.0f -> w == 0) cannot inject uncurbed steps.
    observed = req_mask & valid & (step <= num_accepted) & (step < num_admitted)
    if NUM_BANKS > 1:
        c_id = tl.load(
            cell_ids_ptr + safe_req_state * cell_ids_stride + step,
            mask=req_mask,
            other=-1,
        ).to(tl.int64)
        observed = observed & (c_id == cell)
    w, resid = _irls_weight_resid(
        pred, tl.where(step < num_accepted, 1.0, 0.0), observed
    )

    # This block's contribution to the normal equations for design row
    # x = [feature, eₖ]: the XᵀWX entries aₖ, bₖ, cₖ and the Xᵀr entries g₀ₖ, g₁ₖ.
    _accum_cell_stats(
        info_ptr,
        grad_ptr,
        counts_ptr,
        cell,
        tl.sum(w * feature * feature, axis=0),
        tl.sum(w * feature, axis=0),
        tl.sum(w, axis=0),
        tl.sum(resid * feature, axis=0),
        tl.sum(resid, axis=0),
        tl.sum(tl.where(observed, 1.0, 0.0), axis=0),
    )


@triton.jit
def _refit_kernel(
    slope_ptr,
    intercepts_ptr,
    info_ptr,
    info_row_stride,
    grad_ptr,
    grad_row_stride,
    counts_ptr,
    NUM_SPECULATIVE_STEPS: tl.constexpr,
    L2: tl.constexpr,
    DAMPING: tl.constexpr,
    MAX_LOGIT_STEP: tl.constexpr,
    MAX_LOG_ODDS: tl.constexpr,
    MAX_SLOPE_STEP: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_TRUST_REGION: tl.constexpr = False,
):
    bank = tl.program_id(0)
    base_cell = bank * NUM_SPECULATIVE_STEPS
    k = tl.arange(0, BLOCK)
    mask = k < NUM_SPECULATIVE_STEPS
    cell = base_cell + k

    # Load the stats accumulated over this round to solve (XᵀWX + λI) Δθ = Xᵀr.
    a_k = tl.load(info_ptr + cell * info_row_stride + 0, mask=mask, other=0.0)
    b_k = tl.load(info_ptr + cell * info_row_stride + 1, mask=mask, other=0.0)
    c_k = tl.load(info_ptr + cell * info_row_stride + 2, mask=mask, other=0.0) + L2
    a = tl.sum(a_k, axis=0) + L2
    g0_k = tl.load(grad_ptr + cell * grad_row_stride + 0, mask=mask, other=0.0)
    g1_k = tl.load(grad_ptr + cell * grad_row_stride + 1, mask=mask, other=0.0)
    g0 = tl.sum(g0_k, axis=0)
    n = tl.load(counts_ptr + cell, mask=mask, other=0.0)

    # Load the current bank slope and per-position intercepts.
    w = tl.load(slope_ptr + bank)
    bias = tl.load(intercepts_ptr + cell, mask=mask, other=0.0)

    # Solve for the shared slope delta, Δω, in the following arrowhead system:
    #   ⎡ a+λ   b₀     b₁    …  bₙ₋₁    ⎤ ⎡  Δω   ⎤   ⎡  g₀   ⎤
    #   ⎢ b₀    c₀+λ                    ⎥ ⎢  Δβ₀  ⎥   ⎢  g₁₀  ⎥
    #   ⎢ b₁           c₁+λ             ⎥ ⎢  Δβ₁  ⎥ = ⎢  g₁₁  ⎥
    #   ⎢ ⋮                  ⋱          ⎥ ⎢  ⋮    ⎥   ⎢  ⋮    ⎥
    #   ⎣ bₙ₋₁                  cₙ₋₁+λ   ⎦ ⎣ Δβₙ₋₁ ⎦   ⎣ g₁ₙ₋₁ ⎦
    #               XᵀWX + λI                Δθ        Xᵀ(Y-P)
    shrink = b_k * b_k / c_k
    coupling = b_k * g1_k / c_k
    step_w = (g0 - tl.sum(coupling, axis=0)) / (a - tl.sum(shrink, axis=0))

    # The slope learns from every position, so it is damped by the round's
    # total sample count.
    total_n = tl.sum(n, axis=0)
    step_w *= total_n / (total_n + DAMPING)
    # Mask out non-finite steps first, as the clamp below would turn ±inf into
    # its bound. Bound the slope step once before the trust/plain split so
    # dual linear CHAIN cannot overshoot extreme log-odds features (`|f| <= 40`).
    step_w = tl.where(tl.abs(step_w) < float("inf"), step_w, 0.0)
    step_w = tl.clamp(step_w, -MAX_SLOPE_STEP, MAX_SLOPE_STEP)
    if USE_TRUST_REGION:
        new_w = tl.minimum(tl.maximum(w + step_w, 0.05), 4.0)
        step_w = new_w - w
    else:
        # Mask out steps that would drive the slope negative.
        step_w = tl.where(w + step_w >= 0.0, step_w, 0.0)
        new_w = w + step_w

    # Solve for the per-position intercept deltas, Δβₖ, in the same system.
    step_bias = (g1_k - b_k * step_w) / c_k
    # Damp by the position's sample count.
    step_bias *= n / (n + DAMPING)
    # Mask out non-finite steps.
    step_bias = tl.where(tl.abs(step_bias) < float("inf"), step_bias, 0.0)
    # Update the per-position intercepts.
    if USE_TRUST_REGION:
        step_bias = tl.minimum(tl.maximum(step_bias, -1.0), 1.0)
        new_bias = tl.minimum(tl.maximum(bias + step_bias, -6.0), 4.0)
        # Gently relax censored tree cells (n == 0) toward 0.0 only on banks
        # that actually received observations in this refit round (total_n > 0),
        # preventing an active T=0 bank from silently decaying idle T>0 cells.
        new_bias = tl.where((n == 0.0) & (total_n > 0.0), bias * 0.98, new_bias)
    else:
        # The intercepts get whatever the slope left of the logit budget.
        max_step_bias = MAX_LOGIT_STEP - tl.abs(step_w) * MAX_LOG_ODDS
        step_bias = tl.clamp(step_bias, -max_step_bias, max_step_bias)
        new_bias = bias + step_bias

    tl.store(slope_ptr + bank, new_w)
    tl.store(intercepts_ptr + cell, new_bias, mask=mask)

    # Start the round clean by clearing the per-round statistics.
    tl.store(info_ptr + cell * info_row_stride + 0, 0.0, mask=mask)
    tl.store(info_ptr + cell * info_row_stride + 1, 0.0, mask=mask)
    tl.store(info_ptr + cell * info_row_stride + 2, 0.0, mask=mask)
    tl.store(grad_ptr + cell * grad_row_stride + 0, 0.0, mask=mask)
    tl.store(grad_ptr + cell * grad_row_stride + 1, 0.0, mask=mask)
    tl.store(counts_ptr + cell, 0.0, mask=mask)


@triton.jit
def _max_with_nan(a, b):
    # tl.max takes no propagate_nan and drops NaN, which could hide a NaN logit.
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _max_and_excl_sumexp(logits):
    """Block max, and its sumexp with one copy of that max left out.

    The excluding sum is what keeps the feature accurate. Forming the full sum
    and subtracting the max's own e^(m-m) = 1 term afterwards is catastrophic
    cancellation: the complement mass is the whole quantity of interest, and it
    is gone as soon as it falls below an fp32 ulp of 1.0 (~6e-8), which a
    confident drafter reaches routinely.
    """
    block_max = tl.reduce(logits, 0, _max_with_nan)
    # Excluding by value zeroes every entry tied for the max, so add back all
    # but one: the others are distinct tokens and belong to the complement.
    is_max = logits == block_max
    excl_sumexp = tl.sum(tl.where(is_max, 0.0, tl.exp(logits - block_max)), axis=0)
    excl_sumexp += tl.sum(is_max.to(tl.float32), axis=0) - 1.0
    # An all--inf block (vocab padding) ties with itself throughout, leaving a
    # spurious BLOCK_SIZE - 1 above; it holds no tokens, so it contributes none.
    return block_max, tl.where(block_max > float("-inf"), excl_sumexp, 0.0)


@triton.jit
def _reduce_excl_sumexp(maxes, excl_sumexps, blocks, blocks_mask):
    """Reduce per-block `(max, excl_sumexp)` partials without FP32 cancellation."""
    global_max, best_block = tl.max(maxes, axis=0, return_indices=True)
    finite = global_max > float("-inf")
    safe_max = tl.where(finite, global_max, 0.0)
    scale = tl.where(blocks_mask, tl.exp(maxes - safe_max), 0.0)
    complement_sumexp = tl.sum(
        excl_sumexps * scale + tl.where(blocks == best_block, 0.0, scale), axis=0
    )
    return safe_max, complement_sumexp, finite


@triton.jit(do_not_specialize=["num_tokens"])
def _local_max_sumexp_kernel(
    local_max_ptr,
    local_max_stride,
    local_excl_sumexp_ptr,
    local_excl_sumexp_stride,
    logits_ptr,
    logits_stride,
    logits_stride_v,
    idx_mapping_ptr,
    idx_mapping_stride,
    temperature_ptr,
    num_tokens,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    HAS_TEMP: tl.constexpr = True,
):
    token_idx = tl.program_id(0).to(tl.int64)
    if token_idx >= num_tokens:
        return

    block_idx = tl.program_id(1)
    if HAS_TEMP:
        req_state_idx = tl.load(idx_mapping_ptr + token_idx * idx_mapping_stride).to(
            tl.int64
        )
        if req_state_idx < 0:
            tl.store(
                local_max_ptr + token_idx * local_max_stride + block_idx, float("-inf")
            )
            tl.store(
                local_excl_sumexp_ptr
                + token_idx * local_excl_sumexp_stride
                + block_idx,
                0.0,
            )
            return
        temp = tl.load(temperature_ptr + req_state_idx).to(tl.float32)
        temp = tl.where(temp > 0.0, temp, 1.0)
    else:
        temp = 1.0

    offsets = (block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)).to(tl.int64)
    logits = tl.load(
        logits_ptr + token_idx * logits_stride + offsets * logits_stride_v,
        mask=offsets < vocab_size,
        other=float("-inf"),
    ).to(tl.float32)
    if HAS_TEMP:
        logits = logits / temp
    block_max, block_excl_sumexp = _max_and_excl_sumexp(logits)
    tl.store(local_max_ptr + token_idx * local_max_stride + block_idx, block_max)
    tl.store(
        local_excl_sumexp_ptr + token_idx * local_excl_sumexp_stride + block_idx,
        block_excl_sumexp,
    )


@triton.jit(do_not_specialize=["num_tokens"])
def _predict_kernel(
    features_ptr,
    features_stride,
    pred_ptr,
    pred_stride,
    valid_ptr,
    valid_stride,
    cell_ids_ptr,
    cell_ids_stride,
    conf_ptr,
    conf_stride,
    slope_ptr,
    intercepts_ptr,
    local_max_ptr,
    local_max_stride,
    local_excl_sumexp_ptr,
    local_excl_sumexp_stride,
    idx_mapping_ptr,
    idx_mapping_stride,
    temperature_ptr,
    step_ptr,
    num_tokens,
    vocab_num_blocks,
    per_token_step: tl.constexpr,
    NUM_SPECULATIVE_STEPS: tl.constexpr,
    NUM_BANKS: tl.constexpr,
    MAX_LOG_ODDS: tl.constexpr,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    if token_idx >= num_tokens:
        return

    req_state_idx = tl.load(idx_mapping_ptr + token_idx * idx_mapping_stride).to(
        tl.int64
    )
    if req_state_idx < 0:
        # Cudagraph-padded requests carry -1. Skip them so that they don't
        # scatter garbage over a live request's features.
        return

    # A per-row step means the speculator sampled the whole block in one pass, so
    # each request owns NUM_SPECULATIVE_STEPS consecutive rows; a step shared by
    # every row means one row per request. Batch position, unlike req_state_idx,
    # is only meaningful for the step that computed it, and is what adaptive
    # verification indexes by.
    if per_token_step:
        step = tl.load(step_ptr + token_idx).to(tl.int64)
        batch_idx = token_idx // NUM_SPECULATIVE_STEPS
    else:
        step = tl.load(step_ptr).to(tl.int64)
        batch_idx = token_idx

    blocks = tl.arange(0, PADDED_VOCAB_NUM_BLOCKS)
    blocks_mask = blocks < vocab_num_blocks
    maxes = tl.load(
        local_max_ptr + token_idx * local_max_stride + blocks,
        mask=blocks_mask,
        other=float("-inf"),
    )
    excl_sumexps = tl.load(
        local_excl_sumexp_ptr + token_idx * local_excl_sumexp_stride + blocks,
        mask=blocks_mask,
        other=0.0,
    )

    # The feature, logit(q(m*)) for the row's max draft logit, m*, is:
    #   q(x) = e^(x - m*) / Σ_z e^(z - m*)
    #   logit(q(m*)) = log(q(m*) / (1 - q(m*)))
    #                = -log(Σ_{z≠m*} e^(z - m*)).
    # It scores the draft distribution, not the token drawn from it, so it is
    # a function of the prefix alone. Trimming a draft therefore never
    # conditions on the token being trimmed, and rejection sampling stays
    # lossless. Scoring the drawn token instead would select on the proposal
    # and bias the emitted distribution toward the drafter's confident modes.

    # Rescale each block's partial to the global max and sum. Every block but
    # the one holding the global max has to put its own local max back, since
    # that is a different token and so is genuinely part of the complement; it
    # re-enters as e^(m_i - m*), the scale itself. A block that merely ties the
    # global max is one of those, and contributes in full.
    #
    # Every term is added, never subtracted, and none exceeds the total, so the
    # complement keeps fp32 relative accuracy however small it is -- which is
    # the point, since the feature is its logarithm and is read down to e^-40.
    _, complement_sumexp, finite = _reduce_excl_sumexp(
        maxes, excl_sumexps, blocks, blocks_mask
    )
    # Invalid for a NaN logit, a +inf max, or an all -inf row.
    valid = finite & (complement_sumexp < float("inf"))

    # Shifted by m*, the numerator is e^(m* - m*) = 1, so the feature is just the
    # negated complement log-sum-exponential. A genuinely one-hot row sends it to
    # infinity, so clamp to the min/max log-odds.
    # Invalid rows use a finite fallback and do not contribute to the next fit.
    feature = -tl.log(tl.where(valid, complement_sumexp, 1.0))
    feature = tl.minimum(tl.maximum(feature, -MAX_LOG_ODDS), MAX_LOG_ODDS)
    tl.store(features_ptr + req_state_idx * features_stride + step, feature)
    tl.store(valid_ptr + req_state_idx * valid_stride + step, valid)

    # Predict the acceptance probability from the feature and current coefficients.
    if NUM_BANKS > 1:
        temp = tl.load(temperature_ptr + req_state_idx).to(tl.float32)
        bank = tl.where(temp > 0.0, 1, 0).to(tl.int64)
        cell = bank * NUM_SPECULATIVE_STEPS + step
        weight = tl.load(slope_ptr + bank)
        bias = tl.load(intercepts_ptr + cell)
        tl.store(
            cell_ids_ptr + req_state_idx * cell_ids_stride + step,
            tl.where(valid, cell.to(tl.int32), -1),
        )
    else:
        weight = tl.load(slope_ptr)
        bias = tl.load(intercepts_ptr + step)
    prob = tl.sigmoid(weight * feature + bias)
    # Zero confidence ranks invalid drafts last.
    prob = tl.where(valid, prob, 0.0)
    tl.store(pred_ptr + req_state_idx * pred_stride + step, prob)
    tl.store(conf_ptr + batch_idx * conf_stride + step, prob)


@triton.jit(do_not_specialize=["num_reqs"])
def _predict_from_probs_kernel(
    features_ptr,
    features_stride,
    pred_ptr,
    pred_stride,
    valid_ptr,
    valid_stride,
    cell_ids_ptr,
    cell_ids_stride,
    conf_ptr,
    conf_stride,
    cumprod_ptr,
    cumprod_stride,
    slope_ptr,
    intercepts_ptr,
    probs_ptr,
    probs_stride,
    idx_mapping_ptr,
    idx_mapping_stride,
    temperature_ptr,
    num_reqs,
    NUM_SPECULATIVE_STEPS: tl.constexpr,
    NUM_BANKS: tl.constexpr,
    MAX_LOG_ODDS: tl.constexpr,
    HAS_TEMP: tl.constexpr,
    WRITE_CUMPROD: tl.constexpr = False,
):
    """Calibrate per-step conditional head probabilities via 2-bank log-odds IRLS.

    With identity initialization (`slope=1, bias=0`), `sigmoid(logit(p)) == p`
    on cold start; subsequent online refits remove systematic head bias across
    both greedy (`T == 0`) and stochastic (`T > 0`) banks without a vocab scan.
    When `WRITE_CUMPROD` is enabled, also writes cumulative survival products
    into `cumprod_ptr` in the same launch.
    """
    batch_idx = tl.program_id(0).to(tl.int64)
    if batch_idx >= num_reqs:
        return

    req_state_idx = tl.load(idx_mapping_ptr + batch_idx * idx_mapping_stride).to(
        tl.int64
    )
    if req_state_idx < 0:
        return

    if NUM_BANKS > 1:
        if HAS_TEMP:
            temp = tl.load(temperature_ptr + req_state_idx).to(tl.float32)
            bank = tl.where(temp > 0.0, 1, 0).to(tl.int64)
        else:
            bank = tl.full((), 0, tl.int64)
        weight = tl.load(slope_ptr + bank)
    else:
        bank = tl.full((), 0, tl.int64)
        weight = tl.load(slope_ptr)

    running_surv = tl.full((), 1.0, tl.float32)
    for step in tl.static_range(NUM_SPECULATIVE_STEPS):
        raw_p = tl.load(probs_ptr + batch_idx * probs_stride + step).to(tl.float32)
        valid = (raw_p == raw_p) & (raw_p >= 0.0) & (raw_p <= 1.0)
        clamped = tl.minimum(
            tl.maximum(tl.where(valid, raw_p, 0.5), 1.0e-7), 1.0 - 1.0e-7
        )
        feature = tl.log(clamped / (1.0 - clamped))
        feature = tl.minimum(tl.maximum(feature, -MAX_LOG_ODDS), MAX_LOG_ODDS)

        tl.store(features_ptr + req_state_idx * features_stride + step, feature)
        tl.store(valid_ptr + req_state_idx * valid_stride + step, valid)

        if NUM_BANKS > 1:
            cell = bank * NUM_SPECULATIVE_STEPS + step
            bias = tl.load(intercepts_ptr + cell)
            tl.store(
                cell_ids_ptr + req_state_idx * cell_ids_stride + step,
                tl.where(valid, cell.to(tl.int32), -1),
            )
        else:
            bias = tl.load(intercepts_ptr + step)

        prob = tl.sigmoid(weight * feature + bias)
        prob = tl.where(valid, prob, 0.0)
        tl.store(pred_ptr + req_state_idx * pred_stride + step, prob)
        tl.store(conf_ptr + batch_idx * conf_stride + step, prob)
        if WRITE_CUMPROD:
            running_surv = running_surv * prob
            tl.store(cumprod_ptr + batch_idx * cumprod_stride + step, running_surv)


@triton.jit(do_not_specialize=["num_reqs"])
def _accumulate_tree_kernel(
    info_ptr,
    grad_ptr,
    idx_mapping_ptr,
    cu_num_logits_ptr,
    parents_ptr,
    parents_stride,
    path_ptr,
    path_stride,
    path_len_ptr,
    positions_ptr,
    logits_indices_ptr,
    prefill_len_ptr,
    features_ptr,
    features_stride,
    pred_ptr,
    pred_stride,
    cells_ptr,
    cells_stride,
    counts_ptr,
    num_reqs,
    MAX_DRAFTS: tl.constexpr,
    MAX_PATH_LEN: tl.constexpr,
    DEPTH_PAD: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Accumulate unbiased on-path conditional observations for tree IRLS.

    Every draft node j whose parent par[j] lies on the accepted path (including
    rejected siblings hanging off accepted nodes) yields an unbiased Bernoulli
    observation under the target distribution. Off-path descendants whose parent
    was never reached are masked out to prevent covariate shift.
    """
    cell = tl.program_id(0).to(tl.int32)
    a_g = 0.0
    b_g = 0.0
    c_g = 0.0
    g0_g = 0.0
    g1_g = 0.0
    cnt_g = 0.0

    d_offs = tl.arange(0, DEPTH_PAD)[None, :]
    one64 = tl.full((), 1, dtype=tl.int64)
    zeros_d = tl.zeros((BLOCK_R, DEPTH_PAD), dtype=tl.int64)

    for req_start in range(0, num_reqs, BLOCK_R):
        req_block = req_start + tl.arange(0, BLOCK_R)
        req_mask = req_block < num_reqs

        req_state = tl.load(idx_mapping_ptr + req_block, mask=req_mask, other=-1).to(
            tl.int64
        )
        safe_req_state = tl.maximum(req_state, 0)
        start = tl.load(cu_num_logits_ptr + req_block, mask=req_mask, other=0).to(
            tl.int64
        )
        end = tl.load(cu_num_logits_ptr + req_block + 1, mask=req_mask, other=0).to(
            tl.int64
        )
        n_rows = (end - start).to(tl.int32)
        has_rows = req_mask & (req_state >= 0) & (n_rows > 1)

        root_tok = tl.load(logits_indices_ptr + start, mask=has_rows, other=0).to(
            tl.int64
        )
        root_pos = tl.load(positions_ptr + root_tok, mask=has_rows, other=0).to(
            tl.int64
        )
        pref_len = tl.load(prefill_len_ptr + safe_req_state, mask=has_rows, other=0).to(
            tl.int64
        )
        is_decode = has_rows & (root_pos >= pref_len)

        p_len = tl.load(path_len_ptr + req_block, mask=is_decode, other=1).to(tl.int32)
        d_ok = (
            is_decode[:, None]
            & (d_offs >= 1)
            & (d_offs < p_len[:, None])
            & (d_offs < MAX_PATH_LEN)
        )
        p_nodes = tl.load(
            path_ptr + req_block[:, None] * path_stride + d_offs,
            mask=d_ok,
            other=0,
        ).to(tl.int64)
        valid_node = d_ok & (p_nodes > 0) & (p_nodes <= 62)
        p_nodes_safe = tl.where(valid_node, p_nodes, 0)
        on_path_mask = tl.full((BLOCK_R,), 1, dtype=tl.int64) | tl.sum(
            tl.where(valid_node, one64 << p_nodes_safe, zeros_d), axis=1
        )

        # Dual-tiled over (BLOCK_R, BLOCK_K) so wide trees up to M=62 stay bounded.
        for k_start in range(0, MAX_DRAFTS, BLOCK_K):
            k_offs = (k_start + tl.arange(0, BLOCK_K))[None, :]
            j_offs = k_offs + 1
            valid_2d = (
                is_decode[:, None] & (k_offs < MAX_DRAFTS) & (j_offs < n_rows[:, None])
            )
            c_id = tl.load(
                cells_ptr + safe_req_state[:, None] * cells_stride + k_offs,
                mask=valid_2d,
                other=-1,
            ).to(tl.int32)
            par = tl.load(
                parents_ptr + req_block[:, None] * parents_stride + j_offs,
                mask=valid_2d,
                other=-1,
            ).to(tl.int64)
            par_valid = (par >= 0) & (par <= 62)
            par_safe = tl.where(par_valid, par, 0)
            j_safe = tl.minimum(j_offs.to(tl.int64), 62)
            par_on = par_valid & (((on_path_mask[:, None] >> par_safe) & 1) != 0)
            j_on = ((on_path_mask[:, None] >> j_safe) & 1) != 0
            obs = valid_2d & (c_id == cell) & par_on
            label = tl.where(j_on, 1.0, 0.0)

            feat = tl.load(
                features_ptr + safe_req_state[:, None] * features_stride + k_offs,
                mask=obs,
                other=0.0,
            ).to(tl.float32)
            pred = tl.load(
                pred_ptr + safe_req_state[:, None] * pred_stride + k_offs,
                mask=obs,
                other=0.5,
            ).to(tl.float32)
            w, resid = _irls_weight_resid(pred, label, obs)
            a_g += tl.sum(w * feat * feat)
            b_g += tl.sum(w * feat)
            c_g += tl.sum(w)
            g0_g += tl.sum(resid * feat)
            g1_g += tl.sum(resid)
            cnt_g += tl.sum(tl.where(obs, 1.0, 0.0))

    _accum_cell_stats(
        info_ptr,
        grad_ptr,
        counts_ptr,
        cell.to(tl.int64),
        a_g,
        b_g,
        c_g,
        g0_g,
        g1_g,
        cnt_g,
    )


class OnlineAcceptanceEstimator:
    """Predicts per-position acceptance, and calibrates itself while serving.

    Lifecycle per step, driven by `DraftModelSpeculator`:

    1. `step` folds the previous step's drafts, now graded by the target,
       into the IRLS accumulators, and periodically solves for new coefficients,
       independently but identically on every rank.
    2. `predict` runs inside the captured draft graph, turning this step's
       draft logits into acceptance probabilities for adaptive verification.

    Trimming starts immediately: survival is a running product of sigmoids, so it
    decreases with draft position whatever the coefficients are, and an unfitted
    estimator degrades to uniform-depth truncation rather than to anything harmful.
    """

    # Refit every this many steps, accumulating samples in between.
    REFIT_INTERVAL = 100
    WARMUP_REFIT_INTERVAL = 20
    WARMUP_REFITS = 3
    OBS_REFIT_BUDGET = 256
    OBS_REFIT_BUDGET_STEADY = 2048
    MIN_OBS_REFIT_STEPS = 8
    _TREE_ACCUM_BLOCK_R = 32
    _TREE_ACCUM_BLOCK_K = 16
    # Newton steps are damped by n / (n + DAMPING_OBSERVATIONS), so a round
    # carrying this many observations moves a parameter half of a full step. It
    # replaces a hard minimum-sample gate: a data-poor position keeps learning,
    # just slowly, instead of freezing until it crosses a threshold. Lower values
    # track a drifting workload faster, higher ones are steadier on thin data.
    DAMPING_OBSERVATIONS = 50.0
    # Levenberg-Marquardt damping on the Newton step Δθ: unbiased at the
    # stationary point g = 0 while preventing sparse deep tree cells from
    # oscillating under finite-sample mini-batch noise.
    L2 = 1e-3
    TREE_L2 = 1.0
    # Trust region on a refit: the most any prediction's logit can move. A
    # saturated prediction contributes a residual but no curvature, p(1-p) = 0,
    # so without this only L2 bounds the step, and a round of them can throw the
    # coefficients out by ~1e5. Bounds above 4 let the clamped Newton iteration
    # 2-cycle around the optimum instead of converging.
    MAX_LOGIT_STEP = 2.0

    def __init__(
        self,
        max_num_reqs: int,
        num_speculative_steps: int,
        device: torch.device,
        *,
        num_cells: int | None = None,
        num_banks: int = 1,
        max_path_len: int = 8,
        identity_init: bool | None = None,
        is_tree: bool | None = None,
        use_trust_region: bool | None = None,
    ):
        self.num_speculative_steps = self.max_drafts = num_speculative_steps
        self.is_tree = (num_cells is not None) if is_tree is None else bool(is_tree)
        self.use_trust_region = (
            self.is_tree if use_trust_region is None else bool(use_trust_region)
        )
        self.num_banks = int(num_banks)
        self.num_cells = (
            self.num_banks * num_speculative_steps
            if num_cells is None
            else int(num_cells)
        )
        if self.is_tree and not (1 <= self.max_drafts <= MAX_TREE_DRAFTS):
            raise ValueError(
                f"Tree estimator max_drafts ({self.max_drafts}) must be in "
                f"[1, {MAX_TREE_DRAFTS}]"
            )
        if (
            self.num_cells < 1
            or self.num_banks < 1
            or self.num_cells % self.num_banks != 0
        ):
            raise ValueError(
                f"Invalid estimator shape: num_cells={self.num_cells}, "
                f"num_banks={self.num_banks}"
            )
        if not self.is_tree:
            if self.num_banks not in (1, 2):
                raise ValueError(
                    f"Linear estimator requires num_banks in (1, 2), got "
                    f"{self.num_banks}"
                )
            expected_cells = self.num_banks * self.num_speculative_steps
            if self.num_cells != expected_cells:
                raise ValueError(
                    f"Linear estimator requires num_cells == num_banks * "
                    f"num_speculative_steps ({expected_cells}), got {self.num_cells}"
                )
        self.cells_per_bank = self.num_cells // self.num_banks
        if max_path_len < 2:
            raise ValueError(f"max_path_len must be >= 2, got {max_path_len}")
        self.max_path_len = int(max_path_len)
        self._identity_init = (
            self.is_tree if identity_init is None else bool(identity_init)
        )
        self.device = torch.device(device)
        self._steps_since_refit = 0
        self._obs_since_refit = 0
        self._refits = 0
        self._bank_steps_since_refit = [0] * self.num_banks
        self._bank_obs_since_refit = [0] * self.num_banks
        self._bank_refits = [0] * self.num_banks
        self._accumulate_block_r = max(256, triton.next_power_of_2(max_num_reqs))

        # Pack [slopes..., intercepts...] in one contiguous persistent tensor so
        # TP broadcasts update all views in place without changing addresses.
        self._params = torch.empty(
            self.num_banks + self.num_cells, dtype=torch.float32, device=self.device
        )
        self.slope = self._params[: self.num_banks]
        self.intercepts = self._params[self.num_banks :]
        # Holds logit(max q), which is used as the feature for the logistic.
        # Stored in stable slots keyed by persistent request-state index.
        self.features = torch.empty(
            max_num_reqs, num_speculative_steps, dtype=torch.float32, device=self.device
        )
        # Holds the acceptance predictions made at draft time, computed as:
        #   p = σ(ω * f + βₖ)
        # where f is feature (logit(max q)) at draft position / tree cell k.
        self.predictions = torch.empty(
            (max_num_reqs, num_speculative_steps),
            dtype=torch.float32,
            device=self.device,
        )
        self.cell_ids = (
            torch.empty(
                (max_num_reqs, num_speculative_steps),
                dtype=torch.int32,
                device=self.device,
            )
            if (self.is_tree or self.num_banks > 1)
            else None
        )
        # Invalid draft distributions must not train the logistic model.
        self.valid = torch.zeros_like(self.features, dtype=torch.bool)

        # Per-round Newton-IRLS statistics, cleared after each refit.
        self.info = torch.empty(
            self.num_cells, 3, dtype=torch.float32, device=self.device
        )
        self.grad = torch.empty(
            self.num_cells, 2, dtype=torch.float32, device=self.device
        )
        self.counts = torch.empty(
            self.num_cells, dtype=torch.float32, device=self.device
        )
        self.reset_state()

    def step(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        *,
        tp_group: "GroupCoordinator | None" = None,
        use_warmup: bool = False,
        num_eligible_reqs: int | None = None,
        force_probe_refit: bool = False,
        bank_obs_counts: tuple[int, ...] | None = None,
    ) -> bool:
        # Accumulate the previous step's graded drafts into the IRLS statistics.
        is_rank_0 = tp_group is None or tp_group.rank_in_group == 0
        num_reqs = int(idx_mapping.shape[0])
        if is_rank_0 and num_reqs > 0:
            cell_ids_arg = self.cell_ids if self.cell_ids is not None else self.valid
            _accumulate_kernel[(self.num_cells,)](
                self.info,
                self.grad,
                idx_mapping,
                num_sampled,
                num_rejected,
                self.features,
                self.features.stride(0),
                self.predictions,
                self.predictions.stride(0),
                self.valid,
                self.valid.stride(0),
                cell_ids_arg,
                cell_ids_arg.stride(0),
                self.counts,
                num_reqs,
                NUM_SPECULATIVE_STEPS=self.num_speculative_steps,
                NUM_BANKS=self.num_banks,
                BLOCK_R=self._accumulate_block_r,
                num_warps=1 if self._accumulate_block_r <= 256 else 4,
            )
        obs_reqs = num_reqs if num_eligible_reqs is None else num_eligible_reqs
        return self._maybe_refit(
            use_warmup=use_warmup,
            tp_group=tp_group,
            num_reqs=obs_reqs,
            force_probe_refit=force_probe_refit,
            bank_obs_counts=bank_obs_counts,
        )

    def warmup(self) -> None:
        """Drop warmup statistics and compile accumulation/refit kernels.

        Running accumulation on an inert `-1` slot and refit on zeroed
        statistics compiles every Triton specialization before strict JIT
        monitoring activates while leaving coefficients unchanged.
        """
        if self.is_tree:
            assert self.cell_ids is not None
            inert_idx = torch.tensor([-1], dtype=torch.int64, device=self.device)
            cu_logits = torch.tensor([0, 1], dtype=torch.int32, device=self.device)
            parents = torch.full(
                (1, self.max_drafts + 1), -1, dtype=torch.int32, device=self.device
            )
            path = torch.zeros(
                (1, self.max_path_len), dtype=torch.int32, device=self.device
            )
            path_len = torch.zeros(1, dtype=torch.int32, device=self.device)
            zeros = torch.zeros(1, dtype=torch.int32, device=self.device)
            _accumulate_tree_kernel[(self.num_cells,)](
                self.info,
                self.grad,
                inert_idx,
                cu_logits,
                parents,
                parents.stride(0),
                path,
                path.stride(0),
                path_len,
                zeros,
                zeros,
                zeros,
                self.features,
                self.features.stride(0),
                self.predictions,
                self.predictions.stride(0),
                self.cell_ids,
                self.cell_ids.stride(0),
                self.counts,
                1,
                MAX_DRAFTS=self.max_drafts,
                MAX_PATH_LEN=self.max_path_len,
                DEPTH_PAD=max(8, triton.next_power_of_2(self.max_path_len)),
                BLOCK_R=self._TREE_ACCUM_BLOCK_R,
                BLOCK_K=min(
                    self._TREE_ACCUM_BLOCK_K,
                    triton.next_power_of_2(self.max_drafts),
                ),
            )
        elif not self.is_tree and self.num_banks > 1:
            inert_idx = torch.tensor([-1], dtype=torch.int64, device=self.device)
            zeros = torch.zeros(1, dtype=torch.int32, device=self.device)
            dummy_probs = torch.full(
                (1, self.num_speculative_steps),
                0.5,
                dtype=torch.float32,
                device=self.device,
            )
            dummy_out = torch.empty_like(dummy_probs)
            dummy_temp = torch.zeros(1, dtype=torch.float32, device=self.device)
            assert self.cell_ids is not None
            for has_temp in (True, False):
                for write_cumprod in (False, True):
                    _predict_from_probs_kernel[(1,)](
                        self.features,
                        self.features.stride(0),
                        self.predictions,
                        self.predictions.stride(0),
                        self.valid,
                        self.valid.stride(0),
                        self.cell_ids,
                        self.cell_ids.stride(0),
                        dummy_out,
                        dummy_out.stride(0),
                        dummy_out,
                        dummy_out.stride(0),
                        self.slope,
                        self.intercepts,
                        dummy_probs,
                        dummy_probs.stride(0),
                        inert_idx,
                        inert_idx.stride(0),
                        dummy_temp,
                        1,
                        NUM_SPECULATIVE_STEPS=self.num_speculative_steps,
                        NUM_BANKS=self.num_banks,
                        MAX_LOG_ODDS=_MAX_LOG_ODDS,
                        HAS_TEMP=has_temp,
                        WRITE_CUMPROD=write_cumprod,
                    )
            _accumulate_kernel[(self.num_cells,)](
                self.info,
                self.grad,
                inert_idx,
                zeros,
                zeros,
                self.features,
                self.features.stride(0),
                self.predictions,
                self.predictions.stride(0),
                self.valid,
                self.valid.stride(0),
                self.cell_ids,
                self.cell_ids.stride(0),
                self.counts,
                1,
                NUM_SPECULATIVE_STEPS=self.num_speculative_steps,
                NUM_BANKS=self.num_banks,
                BLOCK_R=self._accumulate_block_r,
                num_warps=1 if self._accumulate_block_r <= 256 else 4,
            )
        self.info.zero_()
        self.grad.zero_()
        self.counts.zero_()
        self._steps_since_refit = 0
        self._obs_since_refit = 0
        self._refit()

    def clear_slot(self, req_idx: int) -> None:
        """Invalidate per-request staged features on slot reuse/preemption."""
        if 0 <= req_idx < self.features.shape[0]:
            self.features[req_idx].zero_()
            self.predictions[req_idx].fill_(0.5 if self.is_tree else 0.0)
            self.valid[req_idx].zero_()
            if self.cell_ids is not None:
                self.cell_ids[req_idx].fill_(-1)

    def reset_state(self) -> None:
        """Restore initial weights and clear all buffers in place (graph-safe)."""
        init_slope = 1.0 if self._identity_init else _INIT_SLOPE
        init_bias = 0.0 if self._identity_init else _INIT_BIAS
        self.slope.fill_(init_slope)
        self.intercepts.fill_(init_bias)
        self.info.zero_()
        self.grad.zero_()
        self.counts.zero_()
        self.features.zero_()
        self.predictions.fill_(0.5 if self.is_tree else 0.0)
        self.valid.zero_()
        if self.cell_ids is not None:
            self.cell_ids.fill_(-1)
        self._steps_since_refit = 0
        self._obs_since_refit = 0
        self._refits = 0
        self._bank_steps_since_refit = [0] * self.num_banks
        self._bank_obs_since_refit = [0] * self.num_banks
        self._bank_refits = [0] * self.num_banks

    def _maybe_refit(
        self,
        *,
        use_warmup: bool = False,
        tp_group: "GroupCoordinator | None" = None,
        num_reqs: int = 0,
        force_probe_refit: bool = False,
        bank_obs_counts: tuple[int, ...] | None = None,
    ) -> bool:
        self._steps_since_refit += 1
        self._obs_since_refit += max(0, int(num_reqs))
        if bank_obs_counts is not None and self.num_banks > 1:
            triggered_banks: list[bool] = [False] * self.num_banks
            for b in range(self.num_banks):
                cnt_b = (
                    max(0, int(bank_obs_counts[b])) if b < len(bank_obs_counts) else 0
                )
                if cnt_b <= 0:
                    continue
                self._bank_steps_since_refit[b] += 1
                self._bank_obs_since_refit[b] += cnt_b
                in_warmup_b = use_warmup and self._bank_refits[b] < self.WARMUP_REFITS
                interval_b = (
                    self.WARMUP_REFIT_INTERVAL if in_warmup_b else self.REFIT_INTERVAL
                )
                obs_budget_b = (
                    self.OBS_REFIT_BUDGET
                    if in_warmup_b
                    else self.OBS_REFIT_BUDGET_STEADY
                )
                first_bank_ready = (
                    in_warmup_b
                    and self._bank_refits[b] == 0
                    and (
                        not self.is_tree
                        or self._bank_obs_since_refit[b] >= self.MIN_OBS_REFIT_STEPS
                    )
                )
                obs_ready_b = (
                    use_warmup
                    and self._bank_steps_since_refit[b] >= self.MIN_OBS_REFIT_STEPS
                    and self._bank_obs_since_refit[b] >= obs_budget_b
                )
                if (
                    force_probe_refit
                    or first_bank_ready
                    or self._bank_steps_since_refit[b] >= interval_b
                    or obs_ready_b
                ):
                    triggered_banks[b] = True
            if not any(triggered_banks):
                return False
            self._steps_since_refit = 0
            self._obs_since_refit = 0
            if tp_group is None or tp_group.rank_in_group == 0:
                self._refit()
            if tp_group is not None and tp_group.world_size > 1:
                tp_group.broadcast(self._params, src=0)
            for b in range(self.num_banks):
                if self._bank_obs_since_refit[b] > 0:
                    if triggered_banks[b] or (
                        self._bank_obs_since_refit[b] >= self.MIN_OBS_REFIT_STEPS
                    ):
                        self._bank_refits[b] += 1
                    self._bank_steps_since_refit[b] = 0
                    self._bank_obs_since_refit[b] = 0
            self._refits += 1
            return True

        in_warmup = use_warmup and self._refits < self.WARMUP_REFITS
        interval = self.WARMUP_REFIT_INTERVAL if in_warmup else self.REFIT_INTERVAL
        obs_budget = (
            self.OBS_REFIT_BUDGET if in_warmup else self.OBS_REFIT_BUDGET_STEADY
        )
        obs_ready = (
            use_warmup
            and self._steps_since_refit >= self.MIN_OBS_REFIT_STEPS
            and self._obs_since_refit >= obs_budget
        )
        # Trigger one damped MAP refit immediately on an explicit calibration
        # probe verification (both TREE and CHAIN symmetrically) or on the
        # first positive batch of a 2-bank dual-mode linear CHAIN estimator.
        if force_probe_refit and num_reqs > 0:
            pass
        elif (
            in_warmup and not self.is_tree and self.num_banks == 2 and self._refits == 0
        ):
            if num_reqs <= 0:
                return False
        elif self._steps_since_refit < interval and not obs_ready:
            return False
        self._steps_since_refit = 0
        self._obs_since_refit = 0
        if tp_group is None or tp_group.rank_in_group == 0:
            self._refit()
        if tp_group is not None and tp_group.world_size > 1:
            tp_group.broadcast(self._params, src=0)
        if self.num_banks > 1:
            for b in range(self.num_banks):
                if self._bank_obs_since_refit[b] >= self.MIN_OBS_REFIT_STEPS or (
                    force_probe_refit and self._bank_obs_since_refit[b] > 0
                ):
                    self._bank_refits[b] += 1
                self._bank_steps_since_refit[b] = 0
                self._bank_obs_since_refit[b] = 0
        self._refits += 1
        return True

    def _refit(self) -> None:
        l2 = self.TREE_L2 if self.use_trust_region else self.L2
        max_slope_step = (
            0.5
            if (self.use_trust_region and self.is_tree)
            else self.MAX_LOGIT_STEP / (2.0 * _MAX_LOG_ODDS)
        )
        _refit_kernel[(self.num_banks,)](
            self.slope,
            self.intercepts,
            self.info,
            self.info.stride(0),
            self.grad,
            self.grad.stride(0),
            self.counts,
            NUM_SPECULATIVE_STEPS=self.cells_per_bank,
            L2=l2,
            DAMPING=self.DAMPING_OBSERVATIONS,
            MAX_LOGIT_STEP=self.MAX_LOGIT_STEP,
            MAX_LOG_ODDS=_MAX_LOG_ODDS,
            MAX_SLOPE_STEP=max_slope_step,
            BLOCK=triton.next_power_of_2(self.cells_per_bank),
            USE_TRUST_REGION=self.use_trust_region,
        )

    def step_tree(
        self,
        idx_mapping: torch.Tensor,
        cu_num_logits: torch.Tensor,
        parents: torch.Tensor,
        path: torch.Tensor,
        path_len: torch.Tensor,
        positions: torch.Tensor,
        logits_indices: torch.Tensor,
        prefill_len: torch.Tensor,
        *,
        tp_group: "GroupCoordinator | None" = None,
        num_eligible_reqs: int | None = None,
        force_probe_refit: bool = False,
        bank_obs_counts: tuple[int, ...] | None = None,
    ) -> bool:
        """Fold one verified tree step into IRLS stats and refit/broadcast on ticks.

        Only TP rank 0 accumulates and solves the arrowhead system; on every
        deterministic refit boundary, rank 0 broadcasts the contiguous
        `(slope, intercepts)` vector in place across target TP ranks.
        """
        assert self.cell_ids is not None
        is_rank_0 = tp_group is None or tp_group.rank_in_group == 0
        num_reqs = int(idx_mapping.shape[0])
        if is_rank_0 and num_reqs > 0:
            _accumulate_tree_kernel[(self.num_cells,)](
                self.info,
                self.grad,
                idx_mapping,
                cu_num_logits,
                parents,
                parents.stride(0),
                path,
                path.stride(0),
                path_len,
                positions,
                logits_indices,
                prefill_len,
                self.features,
                self.features.stride(0),
                self.predictions,
                self.predictions.stride(0),
                self.cell_ids,
                self.cell_ids.stride(0),
                self.counts,
                num_reqs,
                MAX_DRAFTS=self.max_drafts,
                MAX_PATH_LEN=self.max_path_len,
                DEPTH_PAD=max(8, triton.next_power_of_2(self.max_path_len)),
                BLOCK_R=self._TREE_ACCUM_BLOCK_R,
                BLOCK_K=min(
                    self._TREE_ACCUM_BLOCK_K,
                    triton.next_power_of_2(self.max_drafts),
                ),
                num_warps=1,
            )
        obs_reqs = num_reqs if num_eligible_reqs is None else num_eligible_reqs
        return self._maybe_refit(
            use_warmup=True,
            tp_group=tp_group,
            num_reqs=obs_reqs,
            force_probe_refit=force_probe_refit,
            bank_obs_counts=bank_obs_counts,
        )

    def predict(
        self,
        logits: torch.Tensor,
        idx_mapping: torch.Tensor,
        draft_step: torch.Tensor,
        confidence_probs: torch.Tensor,
        temperature: torch.Tensor,
        *,
        apply_temperature: bool = True,
    ) -> None:
        num_tokens, vocab_size = logits.shape
        VOCAB_BLOCK_SIZE = 4096
        num_blocks = triton.cdiv(vocab_size, VOCAB_BLOCK_SIZE)
        local_max = torch.empty(
            num_tokens, num_blocks, dtype=torch.float32, device=self.device
        )
        local_excl_sumexp = torch.empty_like(local_max)
        _local_max_sumexp_kernel[(num_tokens, num_blocks)](
            local_max,
            local_max.stride(0),
            local_excl_sumexp,
            local_excl_sumexp.stride(0),
            logits,
            logits.stride(0),
            logits.stride(1),
            idx_mapping,
            idx_mapping.stride(0),
            temperature,
            num_tokens,
            vocab_size,
            BLOCK_SIZE=VOCAB_BLOCK_SIZE,
            HAS_TEMP=apply_temperature,
        )
        cell_ids_arg = self.cell_ids if self.cell_ids is not None else self.valid
        _predict_kernel[(num_tokens,)](
            self.features,
            self.features.stride(0),
            self.predictions,
            self.predictions.stride(0),
            self.valid,
            self.valid.stride(0),
            cell_ids_arg,
            cell_ids_arg.stride(0),
            confidence_probs,
            confidence_probs.stride(0),
            self.slope,
            self.intercepts,
            local_max,
            local_max.stride(0),
            local_excl_sumexp,
            local_excl_sumexp.stride(0),
            idx_mapping,
            idx_mapping.stride(0),
            temperature,
            draft_step,
            num_tokens,
            num_blocks,
            per_token_step=draft_step.dim() > 0,
            NUM_SPECULATIVE_STEPS=self.num_speculative_steps,
            NUM_BANKS=self.num_banks,
            MAX_LOG_ODDS=_MAX_LOG_ODDS,
            PADDED_VOCAB_NUM_BLOCKS=triton.next_power_of_2(num_blocks),
        )

    def predict_from_probs(
        self,
        probs: torch.Tensor,
        idx_mapping: torch.Tensor,
        confidence_probs: torch.Tensor,
        temperature: torch.Tensor | None = None,
        *,
        cumprod_out: torch.Tensor | None = None,
    ) -> None:
        """Calibrate `[num_reqs, num_speculative_steps]` head probabilities online."""
        num_reqs = int(probs.shape[0])
        if num_reqs <= 0 or self.num_speculative_steps <= 0:
            return
        cell_ids_arg = self.cell_ids if self.cell_ids is not None else self.valid
        has_temp = temperature is not None
        temp_arg = temperature if temperature is not None else confidence_probs
        write_cumprod = cumprod_out is not None
        cumprod_arg = cumprod_out if cumprod_out is not None else confidence_probs
        _predict_from_probs_kernel[(num_reqs,)](
            self.features,
            self.features.stride(0),
            self.predictions,
            self.predictions.stride(0),
            self.valid,
            self.valid.stride(0),
            cell_ids_arg,
            cell_ids_arg.stride(0),
            confidence_probs,
            confidence_probs.stride(0),
            cumprod_arg,
            cumprod_arg.stride(0),
            self.slope,
            self.intercepts,
            probs,
            probs.stride(0),
            idx_mapping,
            idx_mapping.stride(0),
            temp_arg,
            num_reqs,
            NUM_SPECULATIVE_STEPS=self.num_speculative_steps,
            NUM_BANKS=self.num_banks,
            MAX_LOG_ODDS=_MAX_LOG_ODDS,
            HAS_TEMP=has_temp,
            WRITE_CUMPROD=write_cumprod,
        )
