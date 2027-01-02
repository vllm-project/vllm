# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Vocab-sharded verification against the gathered path.

The ranks of a tensor-parallel group are emulated on one device: each rank
builds its records from its column slice of the full logits, and the
all-gather is a concatenation. The gathered path is the sampler's temperature,
min_p, top-k and top-p on the full rows, then `rejection_sample`. Both draw the same
uniforms and Gumbel noise, so for the same logits they agree trial by trial
except where FP32 rounding decides: a log-sum-exp summed in another order flips a
comparison, or a residual max(p - q, 0) holds no more mass than rounding moves.
"""

import collections
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.config import VllmConfig
from vllm.sampling_params import _MAX_TEMP
from vllm.v1.worker.gpu.metrics.logits import get_num_nans
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature
from vllm.v1.worker.gpu.sample.min_p import apply_min_p
from vllm.v1.worker.gpu.sample.topk_topp_sampler import apply_top_k_top_p
from vllm.v1.worker.gpu.spec_decode import vocab_sharded_verify as vsv
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

if not torch.cuda.is_available():
    pytest.skip("GPU required", allow_module_level=True)

DEVICE = "cuda"
NUM_SPEC = 7
ROWS = NUM_SPEC + 1
VOCAB = 20011

# (temperature, top_k[, top_p, min_p]) per request.
BATCHES = {
    "temperature_top_k": ([1.0] * 8, [64] * 8),
    "mixed": (
        [1.0, 0.7, 0.0, 1.3, 1.0, 0.0, 0.5, 1.0],
        [64, 20, 64, 1, 128, 5, 64, 33],
    ),
    "top_p_min_p": (
        [1.0, 0.7, 0.0, 1.3, 1.0, 2.0, 0.5, 1.0],
        [64, 20, 64, 128, 128, 33, 64, 20],
        [0.9, 0.95, 0.5, 1.0, 0.3, 0.8, 1.0, 0.6],
        [0.0, 0.05, 0.1, 0.2, 0.0, 0.01, 0.3, 0.02],
    ),
    "greedy": ([0.0] * 6, [64] * 6),
    "one_request": ([1.0], [64]),
}
# Logits rows per request where they differ: one row samples without a draft (a
# prefill), the others verify fewer drafts than the full batch.
ROW_COUNTS = {"mixed": [ROWS, ROWS, ROWS, 1, ROWS, 3, ROWS, 5]}
# Draft logits cache: over the full vocabulary, over a prefix of it, or none
# (one-hot drafts).
DRAFTS = {"full": VOCAB, "short_vocab": VOCAB - 3000, "one_hot": None}
# draft_temperature_scale: the draft's temperature is the target's times this
# (0: greedy drafting, which caches no draft logits).
DRAFT_SCALES = [
    pytest.param(draft, scale, id=f"{draft}-scale{scale}")
    for draft in DRAFTS
    for scale in (1.0, 0.6, 0.0)
    if scale != 0.0 or DRAFTS[draft] is None
]


def _case(
    gen: torch.Generator,
    vocab: int,
    temps: list[float],
    top_ks: list[int],
    draft_noise: float,
    rule: str,
    draft_vocab: int | None = VOCAB,
    draft_scale: float = 1.0,
    top_ps: list[float] | None = None,
    min_ps: list[float] | None = None,
    row_counts: list[int] | None = None,
) -> dict:
    num_reqs = len(temps)
    num_logits = num_reqs * ROWS
    # bf16 logits through a tanh soft cap: many exactly equal values, so
    # top-k ties are common.
    base = torch.randn(num_logits, vocab, generator=gen, device=DEVICE) * 2.0
    hot = torch.randint(0, vocab, (num_logits, 40), generator=gen, device=DEVICE)
    base.scatter_add_(
        1, hot, torch.rand(num_logits, 40, generator=gen, device=DEVICE) * 6.0
    )
    target = 20.0 * torch.tanh(base.to(torch.bfloat16).float() * 0.05) * 6.0
    dv = draft_vocab or vocab
    draft = (
        target.view(num_reqs, ROWS, vocab)[:, :NUM_SPEC, :dv]
        + torch.randn(num_reqs, NUM_SPEC, dv, generator=gen, device=DEVICE)
        * draft_noise
    ).to(torch.bfloat16)
    cache = None
    if draft_vocab is not None:
        cache = DraftLogitsCache(
            num_reqs, NUM_SPEC, dv, dtype=torch.bfloat16, fill=0.0, device=DEVICE
        )
        cache.values.copy_(draft)
    temp = torch.tensor(temps, dtype=torch.float32, device=DEVICE)
    # As SamplingStates sets the draft temperature.
    draft_temp = (
        torch.where(temp != 0.0, (temp * draft_scale).clamp(min=_MAX_TEMP), 0.0)
        if draft_scale != 0.0
        else torch.zeros_like(temp)
    )
    if draft_scale == 0.0:
        drafts = draft.float().view(-1, dv).argmax(dim=-1, keepdim=True)
    else:
        probs = torch.softmax(
            draft.float() / draft_temp.clamp(min=1e-3).view(num_reqs, 1, 1), dim=-1
        )
        drafts = torch.multinomial(probs.view(-1, dv), 1, generator=gen)
    draft_sampled = torch.zeros(num_reqs, ROWS, dtype=torch.int64, device=DEVICE)
    draft_sampled[:, 1:] = drafts.view(num_reqs, NUM_SPEC)
    if num_reqs > 2:
        # A placeholder draft ends verification at its position.
        draft_sampled[2, 4] = -1
    idx = torch.arange(num_reqs, dtype=torch.int32, device=DEVICE)
    pos = torch.randint(10, 10**5, (num_reqs, 1), generator=gen, device=DEVICE)
    counts = torch.tensor(row_counts or [ROWS] * num_reqs, device=DEVICE)
    # The first counts[i] of each request's ROWS rows.
    kept = (torch.arange(ROWS, device=DEVICE) < counts.unsqueeze(1)).view(-1)
    return dict(
        target=target[kept],
        cache=cache,
        temp=temp,
        draft_temp=draft_temp,
        seeds=torch.randint(0, 2**62, (num_reqs,), generator=gen, device=DEVICE),
        top_k=torch.tensor(top_ks, dtype=torch.int32, device=DEVICE),
        top_p=torch.tensor(top_ps or [1.0] * num_reqs, device=DEVICE),
        min_p=torch.tensor(min_ps or [0.0] * num_reqs, device=DEVICE),
        draft_sampled=draft_sampled.view(-1)[kept],
        cu=torch.nn.functional.pad(counts.cumsum(0), (1, 0)).to(torch.int32),
        idx=idx,
        exp_idx=idx.repeat_interleave(ROWS)[kept],
        exp_pos=torch.arange(ROWS, dtype=torch.int32, device=DEVICE).repeat(num_reqs)[
            kept
        ],
        pos=(pos + torch.arange(ROWS, device=DEVICE)).view(-1)[kept],
        block=rule == "block",
        rates=(
            torch.tensor([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3], device=DEVICE)
            if rule == "synthetic"
            else None
        ),
    )


def _target_logits(c: dict) -> torch.Tensor:
    """The sampler's processed target logits: temperature, min_p, top-k, top-p."""
    logits = c["target"].clone()
    apply_temperature(logits, c["exp_idx"], c["temp"])
    apply_min_p(logits, c["exp_idx"], c["min_p"])
    sampled_rows = c["temp"][c["exp_idx"].long()] != 0.0
    # The sampler applies top-k to sampled rows only.
    k = torch.where(sampled_rows, c["top_k"][c["exp_idx"].long()], logits.shape[-1]).to(
        torch.int32
    )
    return apply_top_k_top_p(logits, k, c["top_p"][c["exp_idx"].long()])


def _gathered(
    c: dict, logits: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    return rejection_sample(
        _target_logits(c) if logits is None else logits,
        c["cache"],
        c["draft_sampled"],
        c["cu"],
        c["pos"],
        c["idx"],
        c["exp_idx"],
        c["exp_pos"],
        c["temp"],
        c["seeds"],
        NUM_SPEC,
        c["rates"],
        use_block_verification=c["block"],
        draft_temperature=c["draft_temp"],
    )


def _sharded_records(
    c: dict,
    tp_size: int,
    max_top_k: int,
    padding: int = 64,
    masked_token_ids: list[int] | None = None,
) -> torch.Tensor:
    """The ranks' records, rank-major as the all-gather returns them."""
    vocab = c["target"].shape[1]
    # The lm_head's local width: the padded vocabulary split evenly.
    width = -(-vocab // (tp_size * padding)) * padding
    k = vsv.records_k(max_top_k)
    records = []
    for rank in range(tp_size):
        start, end = rank * width, min(vocab, (rank + 1) * width)
        # Padding columns hold NaN: they must never be read.
        local = torch.full((c["target"].shape[0], width), float("nan"), device=DEVICE)
        local[:, : end - start] = c["target"][:, start:end]
        if masked_token_ids:
            # As the verifier masks this rank's columns of masked_token_ids.
            columns = vsv.shard_columns(masked_token_ids, start, end - start, DEVICE)
            local.index_fill_(-1, columns, float("-inf"))
        records.append(
            vsv.shard_records(
                local,
                start,
                end - start,
                c["cache"],
                c["draft_sampled"],
                c["exp_idx"],
                c["exp_pos"],
                c["temp"],
                c["draft_temp"],
                k,
                count_nans=True,
            )
        )
    return torch.cat(records)


def _sharded(c: dict, tp_size: int, max_top_k: int, **kwargs):
    return vsv.verify_from_records(
        _sharded_records(c, tp_size, max_top_k, **kwargs),
        tp_size,
        vsv.records_k(max_top_k),
        c["cache"] is not None,
        c["draft_sampled"],
        c["cu"],
        c["pos"],
        c["idx"],
        c["exp_idx"],
        c["exp_pos"],
        c["temp"],
        c["draft_temp"],
        c["seeds"],
        c["top_k"],
        c["top_p"],
        c["min_p"],
        NUM_SPEC,
        c["rates"],
        c["block"],
    )


def _same(sampled_g, num_g, sampled_s, num_s) -> bool:
    return torch.equal(num_g, num_s) and all(
        torch.equal(sampled_g[i, : num_g[i]], sampled_s[i, : num_s[i]])
        for i in range(num_g.shape[0])
    )


def _accepted_ratio(c, logits, req, num_accepted) -> float:
    """Block verification scales the target by the joint ratio of the accepted
    prefix; 1 for the other rules."""
    start = int(c["cu"][req])
    log_ratio = 0.0
    for i in range(num_accepted if c["block"] else 0):
        token = int(c["draft_sampled"][start + i + 1])
        x = torch.log_softmax(logits[start + i].double(), dim=-1)
        d = c["cache"].values[req, i].double() / c["draft_temp"][req].item()
        d = torch.log_softmax(d, dim=-1)
        log_ratio = min(log_ratio + float(x[token] - d[token]), 0.0)
    return math.exp(log_ratio)


def _rounding_decides(c, logits, req, sampled_g, num_g, sampled_s, num_s) -> bool:
    """Whether the request's outputs differ only in the token resampled after a
    rejection from a residual max(p - q, 0) whose FP64 mass is under 100x the
    mass that FP32 rounding of the log-probs can move, so that rounding decides
    the draw with a probability above 1% (e.g. a synthetic rejection of a draft
    that matches a peaked target). Each log-prob is a difference of FP32 values
    up to the row's largest magnitude and carries a few ulps of it, so p - q of
    a token is uncertain by err * (p + q)."""
    n = int(num_g[req])
    start, end = c["cu"][req : req + 2].tolist()
    if (
        n != int(num_s[req])
        or n == end - start  # the bonus token
        or c["cache"] is None
        or c["temp"][req] == 0.0
        or int(c["draft_sampled"][start + n]) < 0
        or not torch.equal(sampled_g[req, : n - 1], sampled_s[req, : n - 1])
    ):
        return False
    x = logits[start + n - 1].double()
    d = c["cache"].values[req, n - 1].double() / c["draft_temp"][req].item()
    p = torch.softmax(x, dim=-1) * _accepted_ratio(c, logits, req, n - 1)
    q = torch.zeros_like(p)
    q[: d.shape[0]] = torch.softmax(d, dim=-1)
    magnitude = max(x[x.isfinite()].abs().max().item(), d.abs().max().item(), 1.0)
    err = 8 * magnitude * torch.finfo(torch.float32).eps * (p + q)
    movable = err[p - q > -err].sum()
    return bool((p - q).clamp(min=0).sum() < 100 * movable)


@pytest.mark.parametrize("tp_size", [2, 3])
@pytest.mark.parametrize("batch", list(BATCHES))
@pytest.mark.parametrize(("draft", "draft_scale"), DRAFT_SCALES)
@pytest.mark.parametrize("rule", ["standard", "synthetic", "block"])
@pytest.mark.parametrize("draft_noise", [0.05, 0.7])
def test_matches_gathered_verification(
    tp_size, batch, draft, draft_scale, rule, draft_noise
):
    """Accepted lengths and sampled tokens match the gathered path trial by
    trial, and their distribution matches across trials."""
    temps, top_ks, *top_ps_min_ps = BATCHES[batch]
    max_top_k = max([k for k, t in zip(top_ks, temps) if t != 0.0] or [1])
    gen = torch.Generator(device=DEVICE)
    trials, differ = 40, []
    hist: dict[str, collections.Counter] = {
        "gathered": collections.Counter(),
        "sharded": collections.Counter(),
    }
    for trial in range(trials):
        gen.manual_seed(7919 * trial + tp_size)
        c = _case(
            gen,
            VOCAB,
            temps,
            top_ks,
            draft_noise,
            rule,
            DRAFTS[draft],
            draft_scale,
            *top_ps_min_ps,
            row_counts=ROW_COUNTS.get(batch),
        )
        logits = _target_logits(c)
        sampled_g, num_g = _gathered(c, logits)
        sampled_s, num_s = _sharded(c, tp_size, max_top_k)
        for i in range(num_g.shape[0]):
            if not _same(
                sampled_g[i : i + 1],
                num_g[i : i + 1],
                sampled_s[i : i + 1],
                num_s[i : i + 1],
            ) and not _rounding_decides(
                c, logits, i, sampled_g, num_g, sampled_s, num_s
            ):
                differ.append((trial, i))
        hist["gathered"].update(num_g.tolist())
        hist["sharded"].update(num_s.tolist())
    # One trial may still flip an acceptance or top-p comparison by rounding.
    assert len({trial for trial, _ in differ}) <= 1, differ
    for n in set(hist["gathered"]) | set(hist["sharded"]):
        assert abs(hist["gathered"][n] - hist["sharded"][n]) <= len(temps), (n, hist)


@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize("rule", ["standard", "block"])
def test_rows_with_many_equal_logits(tp_size, rule):
    """Rows where far more tokens than the candidate buffer tie at the top
    still match the gathered path."""
    gen = torch.Generator(device=DEVICE)
    agree = 0
    for trial in range(10):
        gen.manual_seed(trial)
        c = _case(
            gen,
            VOCAB,
            [1.0, 0.0, 1.0, 1.0],
            [64, 64, 7, 64],
            0.3,
            rule,
            top_ps=[1.0, 1.0, 1.0, 0.5],
            min_ps=[0.0, 0.0, 0.0, 0.1],
        )
        # Three distinct values per row: thousands of tokens tie at the max.
        c["target"] = torch.randint(
            0, 3, c["target"].shape, generator=gen, device=DEVICE
        ).float()
        sampled_g, num_g = _gathered(c)
        sampled_s, num_s = _sharded(c, tp_size, 64)
        agree += _same(sampled_g, num_g, sampled_s, num_s)
    assert agree >= 9


@pytest.mark.parametrize("tp_size", [2, 3])
def test_masked_tokens_and_nan_counts(tp_size):
    """masked_token_ids (-inf before verification) match the gathered path,
    and the records' NaN counts sum to the requests' counts after masking."""
    gen = torch.Generator(device=DEVICE)
    agree, trials = 0, 10
    for trial in range(trials):
        gen.manual_seed(100 + trial)
        c = _case(gen, VOCAB, [1.0, 0.0, 0.7, 1.0], [64, 64, 20, 5], 0.3, "standard")
        # The rows' best tokens, so that masking them changes every row.
        masked = sorted(set(c["target"].argmax(dim=-1)[::3].tolist()))
        sampled_s, num_s = _sharded(c, tp_size, 64, masked_token_ids=masked)
        c["target"][:, masked] = float("-inf")
        sampled_g, num_g = _gathered(c)
        agree += _same(sampled_g, num_g, sampled_s, num_s)
    assert agree >= trials - 1, agree

    # NaN logits, also in a masked column, which the gathered path masks
    # before it counts.
    nan_columns = torch.randint(0, VOCAB, (50,), generator=gen, device=DEVICE)
    c["target"][1::2, nan_columns] = float("nan")
    c["target"][::3, masked[0]] = float("nan")
    gathered = _sharded_records(c, tp_size, 64, masked_token_ids=masked)
    reference = c["target"].clone()
    reference[:, masked] = float("-inf")
    assert torch.equal(
        vsv.num_nans_from_records(gathered, tp_size, vsv.records_k(64), c["cu"]),
        get_num_nans(reference, c["cu"]),
    )


# The whole row, one logit, and all columns of the first rank.
@pytest.mark.parametrize("nan_columns", [slice(None), slice(5, 6), slice(6000)])
@pytest.mark.parametrize("rule", ["standard", "block"])
def test_nan_draft_logits(nan_columns, rule):
    """A draft row with NaN logits is rejected and its token drawn from the
    target, as the gathered path does."""
    gen = torch.Generator(device=DEVICE)
    agree, trials = 0, 20
    for trial in range(trials):
        gen.manual_seed(200 + trial)
        c = _case(gen, VOCAB, [1.0, 0.7, 1.0, 1.3], [64, 20, 1, 128], 0.3, rule)
        c["cache"].values[:, 2, nan_columns] = float("nan")
        sampled_g, num_g = _gathered(c)
        sampled_s, num_s = _sharded(c, 4, 128)
        assert (num_s <= 3).all()
        agree += _same(sampled_g, num_g, sampled_s, num_s)
    assert agree >= trials - 1, agree


@pytest.mark.parametrize("fill", [float("nan"), float("-inf")])
@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_rows_without_finite_logits(fill, temperature):
    """Rows whose target logits are all NaN or all -inf yield in-range tokens.
    Greedy rows match the gathered path with NaN read as -inf (token 0)."""
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(11)
    c = _case(gen, VOCAB, [temperature] * 2, [64] * 2, 0.3, "standard")
    # The first request's rows; the second request keeps finite logits.
    c["target"][:ROWS] = fill
    sampled_s, num_s = _sharded(c, 4, 64)
    if temperature == 0.0:
        c["target"][:ROWS] = float("-inf")
        assert _same(*_gathered(c), sampled_s, num_s)
    valid = torch.arange(ROWS, device=DEVICE) < num_s.unsqueeze(1)
    assert ((num_s >= 1) & (num_s <= ROWS)).all()
    assert ((sampled_s[valid] >= 0) & (sampled_s[valid] < VOCAB)).all()


@pytest.mark.parametrize("pp_size", [1, 2])
@pytest.mark.parametrize("depth", [2, 3])
def test_min_tokens_with_rejected_drafts_in_flight(monkeypatch, pp_size, depth):
    """A request keeps to the gathered path, which masks its stop tokens, while
    it may be below min_tokens: the scheduler counts the drafts of every step in
    flight as computed, and all of them may have been rejected."""
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size),
        scheduler_config=SimpleNamespace(
            async_scheduling=True, async_scheduling_depth=depth
        ),
    )
    config.max_concurrent_batches = VllmConfig.max_concurrent_batches.fget(config)
    min_len = 120

    def per_request(value):
        return SimpleNamespace(np=np.array([value]))

    sampler = SimpleNamespace(
        sampling_states=SimpleNamespace(
            temperature=per_request(1.0), top_k=per_request(64)
        ),
        get_logprobs_dims=lambda idx: None,
        uses_logits_processors=np.array([False]),
        logit_bias_state=SimpleNamespace(
            num_allowed_token_ids=per_request(0),
            num_logit_bias=per_request(0),
            num_stop_token_ids=per_request(1),
            min_lens=per_request(min_len),
        ),
    )
    monkeypatch.setattr(vsv, "get_tp_group", lambda: SimpleNamespace(world_size=2))
    verifier = vsv.VocabShardedVerifier(
        SimpleNamespace(vllm_config=config),
        sampler,
        SimpleNamespace(num_speculative_steps=NUM_SPEC),
        vocab_start=0,
        vocab_local=VOCAB // 2,
        vocab_size=VOCAB,
    )

    def reason(num_computed_tokens):
        batch = SimpleNamespace(
            num_draft_tokens=NUM_SPEC,
            idx_mapping_np=np.array([0]),
            num_computed_tokens_np=np.array([num_computed_tokens]),
        )
        return verifier.unsupported_reason(batch, None)

    # The last position whose stop tokens are masked is min_len - 2. A request
    # is scheduled every pp_size steps.
    in_flight = (config.max_concurrent_batches - 1) // pp_size
    assert reason(min_len - 2 + in_flight * NUM_SPEC) == "min_tokens"
    assert reason(min_len + config.max_concurrent_batches * NUM_SPEC) is None
