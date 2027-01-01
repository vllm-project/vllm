# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Project and sample grammar candidates without expanding them to the vocabulary."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import is_uva_available
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.sample.gumbel import (
    apply_temperature,
    gumbel_noised_argmax,
    gumbel_sample,
)
from vllm.v1.worker.gpu.sample.min_p import apply_min_p
from vllm.v1.worker.gpu.sample.penalties import apply_penalties
from vllm.v1.worker.gpu.sample.topk_topp_sampler import (
    apply_top_k_top_p,
    flashinfer_sample,
)

logger = init_logger(__name__)


@dataclass
class WhitespaceCandidates:
    mask: torch.Tensor
    ids: torch.Tensor
    words: np.ndarray
    bits: np.ndarray

    @classmethod
    def from_vocab(cls, decoded_vocab, weight, vocab_size):
        ids = np.array(
            [
                i
                for i, token in enumerate(decoded_vocab[:vocab_size])
                if token and not token.strip(b" \t\r\n")
            ],
            dtype=np.int64,
        )
        if not len(ids):
            return None
        mask = np.zeros((vocab_size + 31) // 32, dtype=np.uint32)
        np.bitwise_or.at(mask, ids // 32, np.left_shift(np.uint32(1), ids % 32))
        packed = mask.view(np.uint64) if len(mask) % 2 == 0 else mask
        words = np.flatnonzero(packed)
        return cls(
            async_tensor_h2d(mask.view(np.int32), device=weight.device),
            async_tensor_h2d(ids, device=weight.device),
            words,
            packed[words],
        )


@triton.jit
def _popcount(value):
    return tl.inline_asm_elementwise(
        "popc.b32 $0, $1;",
        constraints="=r,r",
        args=[value],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _extract_candidates_kernel(
    Masks,
    Mapping,
    Ids,
    Counts,
    Rows,
    Whitespace,
    V: tl.constexpr,
    WORDS: tl.constexpr,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
    FACTOR_WHITESPACE: tl.constexpr,
):
    row = tl.program_id(0)
    source = row if Mapping is None else tl.load(Mapping + row)
    word = tl.arange(0, BLOCK)
    values = tl.load(
        Masks + source.to(tl.int64) * WORDS + word,
        mask=(source >= 0) & (word < WORDS),
        other=0,
    ).to(tl.uint32)
    if V % 32:
        values = tl.where(word == WORDS - 1, values & ((1 << (V % 32)) - 1), values)
    counts = _popcount(values)
    count = tl.sum(counts, 0)
    if FACTOR_WHITESPACE:  # noqa: SIM102 - discard the optional pointer at compile time.
        if count > C:
            fixed = tl.load(Whitespace + word, word < WORDS, other=0).to(tl.uint32)
            whitespace_count = tl.sum(_popcount(values & fixed), 0)
            remaining = count - whitespace_count
            if remaining <= C:
                values &= ~fixed
                counts = _popcount(values)
                # Negative counts distinguish factored rows, including zero residuals.
                count = -remaining - 1
    if Counts is None:
        tl.store(Rows + row, row)
    else:
        tl.store(Counts + row, tl.where(source >= 0, count, 0))
    used = tl.where(count < 0, -count - 1, tl.where(count <= C, count, 0))
    slot = tl.arange(0, triton.next_power_of_2(C))
    tl.store(Ids + row * C + slot, -1, (slot >= used) & (slot < C))
    if used > 0:
        offsets = tl.cumsum(counts, 0) - counts
        # Each occupied word emits one bit per iteration into disjoint slots.
        # Bound the loop once using the most populated word.
        for _ in range(tl.max(counts, 0)):
            lowest = values & (0 - values)
            bit = _popcount(lowest - 1)
            tl.store(Ids + row * C + offsets, word * 32 + bit, mask=values != 0)
            offsets += (values != 0).to(tl.int32)
            values &= values - 1


@triton.jit(do_not_specialize=["N"])
def _partition(Counts, Rows, N, C: tl.constexpr, B: tl.constexpr):
    # Pack in this order: factored whitespace, ordinary sparse, dense.
    row = tl.arange(0, B)
    count = tl.load(Counts + row, row < N, 0)
    factored = (count < 0).to(tl.int32)
    sparse = ((count != 0) & (count <= C)).to(tl.int32)
    nf = tl.sum(factored, 0)
    ns = tl.sum(sparse, 0)
    f = tl.cumsum(factored, 0)
    s = tl.cumsum(sparse, 0)
    slot = tl.where(
        count < 0, f - 1, tl.where(sparse != 0, nf + s - f - 1, ns + row - s)
    )
    tl.store(Rows + slot, row, row < N)


def _partition_rows(masks, mapping, n, vocab, limit, whitespace, ns, nf):
    ids = masks.new_empty((n, limit))
    # A single sparse group already has the required row order.
    ordered = ns == n and nf in (0, n)
    counts = None if ordered else masks.new_empty(n)
    rows = masks.new_empty(n, dtype=torch.int64)
    words = masks.shape[1]
    _extract_candidates_kernel[(n,)](
        masks,
        mapping,
        ids,
        counts,
        rows,
        None if whitespace is None else whitespace.mask,
        vocab,
        words,
        limit,
        triton.next_power_of_2(words),
        whitespace is not None,
        num_warps=8,
    )
    if not ordered:
        _partition[(1,)](counts, rows, n, limit, triton.next_power_of_2(n))
    # Only the slice bounds come from the host mask. GPU results stay on device.
    return ids, rows[:ns], rows[ns:]


def _group_sizes(
    bitmask, mapping, vocab, limit, whitespace, *, start=0, stop_at_sparse=False
):
    from vllm.v1.worker.gpu.sample.grammar_mask import classify_masks

    dtype = np.uint64 if bitmask.shape[1] % 2 == 0 else np.uint32
    return classify_masks(
        bitmask.view(dtype),
        mapping,
        (-vocab) % 32,
        limit,
        None if whitespace is None else whitespace.words,
        None if whitespace is None else whitespace.bits,
        start,
        stop_at_sparse,
    )


@triton.jit
def _project(
    H,
    W,
    Rows,
    Ids,
    Scores,
    H_STRIDE,
    W_STRIDE,
    D: tl.constexpr,
    C: tl.constexpr,
    BD: tl.constexpr,
):
    i = tl.program_id(0)
    row = tl.load(Rows + i)
    slot = tl.program_id(1) * 4 + tl.arange(0, 4)
    token = tl.load(Ids + row * C + slot, slot < C, -1).to(tl.int64)
    if tl.sum((token >= 0).to(tl.int32), 0) == 0:
        return
    d = tl.arange(0, BD)
    h = tl.load(H + row * H_STRIDE + d, d < D, 0).to(tl.float32)
    w = tl.load(
        W + token[:, None] * W_STRIDE + d[None, :],
        (token[:, None] >= 0) & (d[None, :] < D),
        0,
    ).to(tl.float32)
    tl.store(Scores + i * C + slot, tl.sum(h[None, :] * w, 1), token >= 0)


@triton.jit
def _allowed(Masks, source, token, valid, V: tl.constexpr):
    word = tl.load(
        Masks + source.to(tl.int64) * tl.cdiv(V, 32) + token // 32, valid, 0
    ).to(tl.uint32)
    return valid & (((word >> (token % 32)) & 1) != 0)


@triton.jit
def _mask_dense(Logits, Masks, Mapping, Rows, V: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)
    row = i if Rows is None else tl.load(Rows + i)
    source = row if Mapping is None else tl.load(Mapping + row)
    if source >= 0:
        token = tl.program_id(1) * B + tl.arange(0, B)
        legal = _allowed(Masks, source, token, token < V, V)
        tl.store(Logits + i * V + token, -float("inf"), (token < V) & ~legal)


@dataclass
class SamplingOptions:
    """All tensors use request-state indices, not positions in the current batch."""

    top_k: torch.Tensor | None = None
    top_k_max: int = 0
    top_p: torch.Tensor | None = None
    min_p: torch.Tensor | None = None
    # Repetition, frequency, presence, packed prompt membership, output counts.
    penalties: tuple[torch.Tensor, ...] | None = None
    # Number of entries per request, token IDs and additive biases.
    bias: tuple[torch.Tensor, ...] | None = None
    use_flashinfer: bool = False

    @classmethod
    def from_sampler(cls, sampler, idx):
        """Reuse vLLM's staged state. None requests the original sampler."""
        if len(sampler.logits_processors) != 3:
            return None
        if not np.any(sampler.needs_logits_processing[idx]):
            return cls()
        bias, penalties, bad_words = sampler.logits_processors
        budget = sampler.thinking_budget_state
        if (
            np.any(bias.num_allowed_token_ids.np[idx])
            or np.any(bias.num_stop_token_ids.np[idx])
            or np.any(bad_words.num_bad_words.np[idx])
            or (budget.enabled and np.any(budget.use_thinking_budget[idx]))
        ):
            return None

        states = sampler.sampling_states
        opts = cls()
        if np.any(states.top_k.np[idx] != states.vocab_size):
            opts.top_k = states.top_k.gpu
            opts.top_k_max = int(np.max(states.top_k.np[idx]))
        if np.any(states.top_p.np[idx] != 1):
            opts.top_p = states.top_p.gpu
        if np.any(states.min_p.np[idx] != 0):
            opts.min_p = states.min_p.gpu
        opts.use_flashinfer = (
            sampler.use_flashinfer
            and (opts.top_k is not None or opts.top_p is not None)
            and not states.any_greedy(idx)
            and not states.any_explicit_seed(idx)
        )
        if np.any(penalties.use_penalty[idx]):
            opts.penalties = (
                penalties.repetition_penalty.gpu,
                penalties.frequency_penalty.gpu,
                penalties.presence_penalty.gpu,
                penalties.prompt_bin_mask,
                penalties.output_bin_counts,
            )
        if np.any(bias.num_logit_bias.np[idx]):
            opts.bias = (
                bias.num_logit_bias.gpu,
                bias.logit_bias_token_ids.gpu,
                bias.logit_bias.gpu,
            )
        return opts


@dataclass
class HeadLogits:
    """The sampler consumes these buffers without modifying or expanding them."""

    vocab: int
    dense: torch.Tensor | None
    dense_rows: torch.Tensor | None = None
    sparse_rows: torch.Tensor | None = None
    ids: torch.Tensor | None = None
    scores: torch.Tensor | None = None
    ws_ids: torch.Tensor | None = None
    ws_scores: torch.Tensor | None = None
    masks: torch.Tensor | None = None
    mapping: torch.Tensor | None = None


def project_head(
    hidden,
    weight,
    bitmask,
    mapping,
    max_candidates,
    whitespace,
    *,
    sparse=True,
    mask_pool=None,
):
    """Upload masks, plan rows and project. A mapping entry of -1 is unconstrained."""
    n, d = hidden.shape
    v = weight.shape[0]
    if not 1 <= max_candidates <= 1024:
        raise ValueError("max_candidates must be in [1, 1024]")
    bitmask = np.ascontiguousarray(bitmask, dtype=np.int32)
    if mask_pool is None:
        masks = async_tensor_h2d(bitmask, device=hidden.device)
    elif sparse and is_uva_available():
        masks = None
    else:
        masks = mask_pool.copy_to_uva(bitmask)
    if sparse:
        args = bitmask, mapping, v, max_candidates, whitespace
        ns, nf, start = _group_sizes(*args, stop_at_sparse=masks is None)
        if ns and masks is None:
            # Overlap the upload with classification of the remaining rows.
            assert mask_pool is not None
            masks = mask_pool.copy_to_gpu(bitmask)
            if start < n:
                rest, factored, _ = _group_sizes(*args, start=start)
                ns += rest
                nf += factored
    if mapping is not None:
        mapping = async_tensor_h2d(mapping, device=hidden.device, dtype=torch.int32)

    def project_dense(rows=None):
        states = hidden if rows is None else hidden.index_select(0, rows)
        logits = F.linear(states, weight)
        # For an all-dense batch, stage the mask while the GEMM runs.
        mask = masks
        if mask is None:
            assert mask_pool is not None
            mask = mask_pool.copy_to_uva(bitmask)
        _mask_dense[(len(logits), triton.cdiv(v, 1024))](
            logits, mask, mapping, rows, v, 1024
        )
        return logits

    if not sparse or not ns:
        return HeadLogits(v, project_dense())

    ids, rows, dense = _partition_rows(
        masks, mapping, n, v, max_candidates, whitespace, ns, nf
    )
    scores = hidden.new_empty((len(rows), max_candidates))
    bd = triton.next_power_of_2(d)
    _project[(len(rows), triton.cdiv(max_candidates, 4))](
        hidden,
        weight,
        rows,
        ids,
        scores,
        hidden.stride(0),
        weight.stride(0),
        d,
        max_candidates,
        bd,
        num_warps=max(4, bd // 1024),
    )
    result = HeadLogits(
        v, project_dense(dense) if len(dense) else None, dense, rows, ids, scores
    )
    if nf:
        result.ws_ids = whitespace.ids
        result.ws_scores = F.linear(
            hidden.index_select(0, rows[:nf]), weight.index_select(0, whitespace.ids)
        )
        result.masks, result.mapping = masks, mapping
    return result


@triton.jit
def _rank_candidates(scores, tokens, V: tl.constexpr, TOP_K_WIDTH: tl.constexpr):
    # One sort for top-k and top-p. The low word breaks ties by lower vocab ID.
    bits = tl.where(scores == 0, 0.0, scores).to(tl.int32, bitcast=True)
    order = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    key = (order.to(tl.int64) << 32) | (V - tokens).to(tl.int64)
    if TOP_K_WIDTH > 0 and scores.numel > TOP_K_WIDTH:
        ranked = tl.topk(key, TOP_K_WIDTH)
    else:
        ranked = tl.sort(key, descending=True)
    order = (ranked >> 32).to(tl.int32)
    bits = order ^ ((order >> 31) & 0x7FFFFFFF)
    return bits.to(tl.float32, bitcast=True), V - ranked.to(tl.int32)


@triton.jit
def _penalize(
    score, token, req, valid, Penalties, V: tl.constexpr, DENSE: tl.constexpr
):
    if Penalties is not None:
        rep, freq, pres, prompt, output = Penalties
        count = tl.load(output + req * V + token, valid, 0)
        seen = _allowed(prompt, req, token, valid, V) | (count > 0)
        scale = tl.where(seen, tl.load(rep + req), 1.0)
        score *= tl.where(score > 0, 1.0 / scale, scale)
        if DENSE:
            # Match the native penalties kernel's FP32 rounding order.
            score = tl.fma(-tl.load(freq + req), count.to(tl.float32), score)
        else:
            score -= tl.load(freq + req) * count
        score -= tl.load(pres + req) * (count > 0)

    return score


@triton.jit
def _prepare_dense_kernel(
    Input,
    Rows,
    Requests,
    Positions,
    Temps,
    Penalties,
    TopK,
    TopP,
    Output,
    Req,
    Pos,
    K,
    P,
    V: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1)
    row = tl.load(Rows + i)
    req = tl.load(Requests + row).to(tl.int64)
    # Each dense row needs one copy of its sampling metadata.
    if j == 0:
        tl.store(Req + i, req)
        tl.store(Pos + i, tl.load(Positions + row))
        if K is not None:
            tl.store(K + i, tl.load(TopK + req))
        if P is not None:
            tl.store(P + i, tl.load(TopP + req))
    token = j * B + tl.arange(0, B)
    valid = token < V
    offset = i * V + token
    score = tl.load(Input + offset, valid, 0).to(tl.float32)
    score = _penalize(score, token, req, valid, Penalties, V, True)
    temp = tl.load(Temps + req).to(tl.float32)
    if temp != 0.0 and temp != 1.0:
        score = score / temp
    tl.store(Output + offset, score, valid)


@triton.jit
def _sample_candidates(
    Rows,
    Ids,
    Scores,
    WSIds,
    WSScores,
    Masks,
    Mapping,
    Requests,
    Temps,
    Seeds,
    Positions,
    TopK,
    TopP,
    MinP,
    Penalties,
    Bias,
    Out,
    DenseRows,
    DenseOutput,
    NS,
    V: tl.constexpr,
    C: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    FP64: tl.constexpr,
    TOP_K_WIDTH: tl.constexpr,
):
    i = tl.program_id(0)
    # Extra programs scatter dense samples without an index_copy_ launch.
    if DenseOutput is not None and i >= NS:
        j = i - NS
        tl.store(Out + tl.load(DenseRows + j), tl.load(DenseOutput + j))
        return
    row = tl.load(Rows + i)
    req = tl.load(Requests + row).to(tl.int64)
    slot = tl.arange(0, B)
    token = tl.load(Ids + row * C + slot, slot < C, -1)
    valid = token >= 0
    score = tl.load(Scores + i * C + slot, valid, -float("inf")).to(tl.float32)
    if K > 0:
        # Whitespace and ordinary tokens must share one normalization and cutoff.
        j = slot - C
        ws = tl.load(WSIds + j, (j >= 0) & (j < K), 0).to(tl.int32)
        source = row if Mapping is None else tl.load(Mapping + row)
        legal = _allowed(Masks, source, ws, (j >= 0) & (j < K), V)
        extra = tl.load(WSScores + i * K + j, legal, -float("inf")).to(tl.float32)
        score = tl.where(legal, extra, score)
        token = tl.where(legal, ws, token)
        valid = valid | legal

    if Bias is not None:
        counts, ids, values, stride = Bias
        for b in range(tl.load(counts + req)):
            addr = req * stride + b
            score += tl.where(token == tl.load(ids + addr), tl.load(values + addr), 0.0)
    score = _penalize(score, token, req, valid, Penalties, V, False)
    temp = tl.load(Temps + req)
    if temp == 0.0:
        winner = tl.min(tl.where(valid & (score == tl.max(score, 0)), token, V), 0)
        tl.store(Out + row, winner)
        return
    score = score / temp
    if MinP is not None:
        threshold = tl.max(score, 0) + tl.log(tl.load(MinP + req))
        score = tl.where(score < threshold, -float("inf"), score)
    if TopK is not None or TopP is not None:
        score, token = _rank_candidates(score, token, V, TOP_K_WIDTH)
        slot = tl.arange(0, score.numel)
        if TopK is not None:
            k = tl.load(TopK + req)
            score = tl.where((k <= 0) | (slot < k), score, -float("inf"))
        if TopP is not None:
            p = tl.load(TopP + req)
            if p < 1.0:
                mass = tl.exp(score - tl.max(score, 0))
                # Keep the token crossing p; restrict the denominator to top-k.
                before = tl.cumsum(mass, 0) - mass
                keep = (slot == 0) | (before < p * tl.sum(mass, 0))
                score = tl.where(keep, score, -float("inf"))

    _, index = gumbel_noised_argmax(
        score,
        token,
        score > -float("inf"),
        tl.load(Seeds + req),
        tl.load(Positions + row),
        temp,
        IS_DRAFTING=False,
        USE_FP64=FP64,
        APPLY_TEMPERATURE=False,
    )
    tl.store(Out + row, tl.sum(tl.where(slot == index, token, 0), 0))


@triton.jit
def _dense_bias(Logits, Requests, Counts, Tokens, Values, Stride, V, B: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    req = tl.load(Requests + row)
    j = tl.arange(0, B)
    valid = j < tl.load(Counts + req)
    addr = req * Stride + j
    token = tl.load(Tokens + addr, valid, 0)
    valid = valid & (token >= 0) & (token < V)
    ptr = Logits + row * V + token
    tl.store(ptr, tl.load(ptr, valid, 0.0) + tl.load(Values + addr, valid, 0.0), valid)


def _sample_dense(logits, requests, temps, seeds, pos, opts, fp64, rows=None):
    # Native vLLM ops mutate their FP32 scratch. Keep the projection reusable.
    process = any(
        x is not None
        for x in (opts.bias, opts.penalties, opts.min_p, opts.top_k, opts.top_p)
    )
    # Only mixed batches need a gather. Bias must precede penalties.
    fused = rows is not None and process and opts.bias is None
    if rows is not None and not fused:
        requests = requests.index_select(0, rows)
        pos = pos.index_select(0, rows)
    if fused:
        n, v = logits.shape
        scratch = torch.empty_like(logits, dtype=torch.float32)
        req = requests.new_empty(n)
        positions = pos.new_empty(n)
        k = None if opts.top_k is None else opts.top_k.new_empty(n)
        p = None if opts.top_p is None else opts.top_p.new_empty(n)
        block = 2048
        _prepare_dense_kernel[(n, triton.cdiv(v, block))](
            logits,
            rows,
            requests,
            pos,
            temps,
            opts.penalties,
            opts.top_k,
            opts.top_p,
            scratch,
            req,
            positions,
            k,
            p,
            v,
            block,
        )
        logits, requests, pos = scratch, req, positions
    elif process:
        logits = logits.to(torch.float32, copy=True)
        if opts.bias is not None:
            width = opts.bias[1].shape[1]
            _dense_bias[(len(logits),)](
                logits,
                requests,
                *opts.bias,
                width,
                logits.shape[1],
                triton.next_power_of_2(width),
            )
        if opts.penalties is not None:
            # No draft positions: token_ids are not read by apply_penalties.
            apply_penalties(
                logits, requests, pos, torch.zeros_like(requests), *opts.penalties
            )
        apply_temperature(logits, requests, temps)
    if process:
        if opts.min_p is not None:
            apply_min_p(logits, requests, opts.min_p)
        if opts.top_k is not None or opts.top_p is not None:
            if not fused:
                k = None if opts.top_k is None else opts.top_k[requests]
                p = None if opts.top_p is None else opts.top_p[requests]
            if opts.use_flashinfer:
                return flashinfer_sample(logits, k, p).to(torch.int64)
            logits = apply_top_k_top_p(logits, k, p)
    return gumbel_sample(
        logits,
        requests,
        temps,
        seeds,
        pos,
        apply_temperature=not process,
        is_drafting=False,
        use_fp64=fp64,
    )


def sample_logits(
    projected,
    idx_mapping,
    temperature,
    seeds,
    positions,
    *,
    params=None,
    use_fp64=False,
):
    """Sample a projected batch, using original vocabulary IDs as RNG offsets."""
    opts = params if params is not None else SamplingOptions()
    x = projected
    if x.sparse_rows is None:
        return _sample_dense(
            x.dense, idx_mapping, temperature, seeds, positions, opts, use_fp64
        )
    out = idx_mapping.new_empty(len(idx_mapping), dtype=torch.int64)
    sampled = None
    if x.dense is not None:
        sampled = _sample_dense(
            x.dense,
            idx_mapping,
            temperature,
            seeds,
            positions,
            opts,
            use_fp64,
            rows=x.dense_rows,
        )
    nf = len(x.ws_scores) if x.ws_scores is not None else 0
    c = x.ids.shape[1]
    bias = None if opts.bias is None else (*opts.bias, opts.bias[1].shape[1])
    # Do not pad ordinary rows to the full whitespace vocabulary width.
    for start, end, k in (
        (0, nf, len(x.ws_ids) if nf else 0),
        (nf, len(x.sparse_rows), 0),
    ):
        if start == end:
            continue
        block = max(2, triton.next_power_of_2(c + k))
        top_k_width = (
            min(block, max(2, triton.next_power_of_2(opts.top_k_max)))
            if opts.top_k is not None and opts.top_k_max > 0
            else 0
        )
        dense_output = sampled if not start else None
        count = end - start
        grid = count if dense_output is None else count + len(dense_output)
        _sample_candidates[(grid,)](
            x.sparse_rows if not start else x.sparse_rows[start:],
            x.ids,
            x.scores if not start else x.scores[start:],
            x.ws_ids if k else None,
            x.ws_scores if k else None,
            x.masks if k else None,
            x.mapping if k else None,
            idx_mapping,
            temperature,
            seeds,
            positions,
            opts.top_k,
            opts.top_p,
            opts.min_p,
            opts.penalties,
            bias,
            out,
            x.dense_rows,
            dense_output,
            count,
            x.vocab,
            c,
            k,
            block,
            use_fp64,
            top_k_width,
            num_warps=1 if block <= 64 else 4,
        )
    return out


def sample_head(
    hidden,
    weight,
    bitmask,
    mapping,
    max_candidates,
    whitespace,
    idx_mapping,
    temperature,
    seeds,
    positions,
    *,
    sparse=True,
    mask_pool=None,
    params=None,
    use_fp64=False,
):
    logits = project_head(
        hidden,
        weight,
        bitmask,
        mapping,
        max_candidates,
        whitespace,
        sparse=sparse,
        mask_pool=mask_pool,
    )
    return sample_logits(
        logits,
        idx_mapping,
        temperature,
        seeds,
        positions,
        params=params,
        use_fp64=use_fp64,
    )


class GrammarSparseHead:
    """Opt in only for supported logits processors and one sample per request."""

    def __init__(self, config, mask_pool):
        import vllm.envs as envs
        from vllm.utils.platform_utils import is_pin_memory_available

        self.logged_sparse = False
        self.mask_pool = mask_pool
        self.config = config.model_config
        self.limit = envs.VLLM_GRAMMAR_SPARSE_HEAD_MAX_CANDIDATES
        if not 1 <= self.limit <= 1024:
            raise ValueError(
                "VLLM_GRAMMAR_SPARSE_HEAD_MAX_CANDIDATES must be in [1, 1024]"
            )
        self.enabled = not (
            not is_pin_memory_available()
            or torch.version.hip
            or config.parallel_config.tensor_parallel_size != 1
            or config.lora_config
            or self.config.logits_processors
            or envs.VLLM_BATCH_INVARIANT
            or config.speculative_config is not None
            or getattr(self.config, "masked_token_ids", None)
        )
        self.load_whitespace = True
        self.whitespace = None

    def _load_whitespace(self, weight):
        import xgrammar as xgr

        from vllm.tokenizers import cached_tokenizer_from_config

        tokenizer = cached_tokenizer_from_config(self.config)
        if tokenizer is not None:
            init = getattr(tokenizer, "init_xgrammar", None)
            info = (
                init()[0]
                if callable(init)
                else xgr.TokenizerInfo.from_huggingface(
                    tokenizer, vocab_size=len(weight)
                )
            )
            self.whitespace = WhitespaceCandidates.from_vocab(
                info.decoded_vocab, weight, len(weight)
            )
        self.load_whitespace = False

    def try_sample(self, model, hidden, batch, grammar, sampler):
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
        from vllm.model_executor.layers.logits_processor import LogitsProcessor
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            UnquantizedEmbeddingMethod,
        )
        from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
        from vllm.v1.worker.gpu.sample.output import SamplerOutput
        from vllm.v1.worker.gpu.sample.sampler import Sampler

        idx = batch.idx_mapping_np
        requests = grammar.structured_output_request_ids
        if (
            not self.enabled
            or type(sampler) is not Sampler
            or not requests
            or not len(hidden)
            or len(hidden) != batch.num_reqs
            or batch.num_draft_tokens
            or not hidden.is_cuda
            or hidden.ndim != 2
            or hidden.stride(1) != 1
            or hidden.shape[1] > 16384
            or hidden.dtype not in (torch.float16, torch.bfloat16)
            or sampler.compute_nans
            or sampler.return_sampling_mask
            or sampler.trace_replay_state is not None
            or np.any(idx < 0)
            or sampler.get_logprobs_dims(idx) is not None
        ):
            return None
        # Do not bypass arbitrary model-specific compute_logits implementations.
        if type(model).__module__ not in {
            "vllm.model_executor.models.llama",
            "vllm.model_executor.models.qwen3",
            "vllm.model_executor.models.qwen3_5",
            "vllm.model_executor.models.qwen3_moe",
            "vllm.model_executor.models.qwen3_next",
            "vllm.model_executor.models.qwen3_vl",
            "vllm.models.qwen3_5.nvidia.model",
        }:
            return None
        model = getattr(model, "language_model", model)
        processor = getattr(model, "logits_processor", None)
        head = getattr(model, "lm_head", None)
        if (
            type(processor) is not LogitsProcessor
            or processor.scale != 1
            or processor.soft_cap is not None
            or processor.logits_as_input
            or processor.head_dtype not in (None, hidden.dtype)
            or head is None
            or type(getattr(head, "quant_method", None))
            not in (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
            or head.num_added_embeddings
            or head.tp_size != 1
            or head.weight.dtype != hidden.dtype
            or head.weight.device != hidden.device
            or head.weight.stride(1) != 1
            or head.weight.shape[1] != hidden.shape[1]
            or processor.org_vocab_size > head.org_vocab_size
            or processor.org_vocab_size != sampler.sampling_states.vocab_size
        ):
            return None
        params = SamplingOptions.from_sampler(sampler, idx)
        if params is None:
            return None
        weight = head.weight[: processor.org_vocab_size]
        masks = grammar.grammar_bitmask
        if masks.shape != (len(requests), (len(weight) + 31) // 32):
            return None
        mapping = None
        if requests != batch.req_ids:
            lookup = {req: i for i, req in enumerate(requests)}
            mapping = np.array(
                [lookup.get(req, -1) for req in batch.req_ids], dtype=np.int32
            )
        if self.load_whitespace:
            self._load_whitespace(weight)
        states = sampler.sampling_states
        projected = project_head(
            hidden,
            weight,
            masks,
            mapping,
            self.limit,
            self.whitespace,
            mask_pool=self.mask_pool,
        )
        if not self.logged_sparse and projected.sparse_rows is not None:
            logger.info("Grammar sparse projection active (limit=%d)", self.limit)
            self.logged_sparse = True
        sampled = sample_logits(
            projected,
            batch.expanded_idx_mapping,
            states.temperature.gpu,
            states.seeds.gpu,
            batch.positions[batch.logits_indices],
            params=params,
            use_fp64=sampler.use_fp64_gumbel,
        )
        num_sampled, rejected = get_num_sampled_and_rejected(
            batch.seq_lens.new_empty(batch.num_reqs),
            batch.seq_lens,
            batch.cu_num_logits,
            batch.idx_mapping,
            sampler.req_states.prefill_len.gpu,
            single_token=True,
        )
        return SamplerOutput(sampled.view(-1, 1), None, None, num_sampled, rejected)
