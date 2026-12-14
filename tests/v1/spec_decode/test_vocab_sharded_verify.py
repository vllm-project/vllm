# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Vocab-sharded verification against the gathered path.

The ranks of a tensor-parallel group are emulated on one device: each rank
builds its records from its column slice of the full logits, and the
all-gather is a concatenation. The gathered path is the sampler's temperature
and top-k on the full rows, then `rejection_sample`. Both draw the same
uniforms and Gumbel noise, so for the same logits they agree trial by trial
except where a log-sum-exp summed in another order flips a comparison.
"""

import collections

import numpy as np
import pytest
import torch

from vllm.sampling_params import _MAX_TEMP
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature
from vllm.v1.worker.gpu.spec_decode import vocab_sharded_verify as vsv
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

if not torch.cuda.is_available():
    pytest.skip("GPU required", allow_module_level=True)

DEVICE = "cuda"
NUM_SPEC = 7
ROWS = NUM_SPEC + 1
VOCAB = 20011

# (temperature, top_k) per request.
BATCHES = {
    "temperature_top_k": ([1.0] * 8, [64] * 8),
    "mixed": (
        [1.0, 0.7, 0.0, 1.3, 1.0, 0.0, 0.5, 1.0],
        [64, 20, 64, 1, 128, 5, 64, 33],
    ),
    "greedy": ([0.0] * 6, [64] * 6),
    "one_request": ([1.0], [64]),
}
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
    synthetic: bool,
    draft_vocab: int | None = VOCAB,
    draft_scale: float = 1.0,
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
    return dict(
        target=target,
        cache=cache,
        temp=temp,
        draft_temp=draft_temp,
        seeds=torch.randint(0, 2**62, (num_reqs,), generator=gen, device=DEVICE),
        top_k=torch.tensor(top_ks, dtype=torch.int32, device=DEVICE),
        draft_sampled=draft_sampled.view(-1),
        cu=torch.arange(num_reqs + 1, dtype=torch.int32, device=DEVICE) * ROWS,
        idx=idx,
        exp_idx=idx.repeat_interleave(ROWS),
        exp_pos=torch.arange(ROWS, dtype=torch.int32, device=DEVICE).repeat(num_reqs),
        pos=(pos + torch.arange(ROWS, device=DEVICE)).view(-1),
        rates=(
            torch.tensor([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3], device=DEVICE)
            if synthetic
            else None
        ),
    )


def _gathered(c: dict) -> tuple[torch.Tensor, torch.Tensor]:
    logits = c["target"].clone()
    apply_temperature(logits, c["exp_idx"], c["temp"])
    sampled_rows = c["temp"][c["exp_idx"].long()] != 0.0
    # The sampler applies top-k to sampled rows only.
    k = torch.where(sampled_rows, c["top_k"][c["exp_idx"].long()], logits.shape[-1]).to(
        torch.int32
    )
    logits = apply_top_k_top_p(logits, k, None)
    return rejection_sample(
        logits,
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
        draft_temperature=c["draft_temp"],
    )


def _sharded(c: dict, tp_size: int, max_top_k: int, padding: int = 64):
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
            )
        )
    return vsv.verify_from_records(
        torch.cat(records),
        tp_size,
        k,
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
        NUM_SPEC,
        c["rates"],
    )


def _same(sampled_g, num_g, sampled_s, num_s) -> bool:
    return torch.equal(num_g, num_s) and all(
        torch.equal(sampled_g[i, : num_g[i]], sampled_s[i, : num_s[i]])
        for i in range(num_g.shape[0])
    )


@pytest.mark.parametrize("tp_size", [2, 4, 8])
@pytest.mark.parametrize("batch", list(BATCHES))
@pytest.mark.parametrize(("draft", "draft_scale"), DRAFT_SCALES)
@pytest.mark.parametrize("synthetic", [False, True])
@pytest.mark.parametrize("draft_noise", [0.05, 0.7])
def test_matches_gathered_verification(
    tp_size, batch, draft, draft_scale, synthetic, draft_noise
):
    """Accepted lengths and sampled tokens match the gathered path trial by
    trial, and their distribution matches across trials."""
    temps, top_ks = BATCHES[batch]
    max_top_k = max([k for k, t in zip(top_ks, temps) if t != 0.0] or [1])
    gen = torch.Generator(device=DEVICE)
    trials, agree = 40, 0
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
            synthetic,
            DRAFTS[draft],
            draft_scale,
        )
        sampled_g, num_g = _gathered(c)
        sampled_s, num_s = _sharded(c, tp_size, max_top_k)
        agree += _same(sampled_g, num_g, sampled_s, num_s)
        hist["gathered"].update(num_g.tolist())
        hist["sharded"].update(num_s.tolist())
    # A draft close to the target with forced (synthetic) rejections resamples
    # from max(p - q, 0) with a total mass near fp32 resolution, where the
    # normalizers' summation order decides the draw.
    close = synthetic and draft_noise < 0.1 and draft != "one_hot"
    assert agree >= (int(0.9 * trials) if close else trials - 1), (agree, trials)
    for n in set(hist["gathered"]) | set(hist["sharded"]):
        assert abs(hist["gathered"][n] - hist["sharded"][n]) <= len(temps), (n, hist)


@pytest.mark.parametrize("draft", ["full", "one_hot"])
def test_resampled_token_distribution(draft):
    """With one fixed set of logits, the token drawn after a rejection has
    the same distribution on both paths over many seeds."""
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(3)
    # A high temperature spreads the resampled token over the top-k.
    c = _case(gen, 4099, [8.0], [16], 1.5, False, 4099 if draft == "full" else None)
    # The first draft is the target's least likely token: always rejected.
    c["draft_sampled"][1] = int(c["target"][0].argmin())
    counts: dict[str, collections.Counter] = {
        "gathered": collections.Counter(),
        "sharded": collections.Counter(),
    }
    for seed in range(3000):
        c["seeds"].fill_(seed * 2654435761 % 2**61)
        counts["gathered"][int(_gathered(c)[0][0, 0])] += 1
        counts["sharded"][int(_sharded(c, 4, 16)[0][0, 0])] += 1
    tokens = sorted(set(counts["gathered"]) | set(counts["sharded"]))
    g = np.array([counts["gathered"][t] for t in tokens], dtype=float)
    s = np.array([counts["sharded"][t] for t in tokens], dtype=float)
    # Total variation distance between the empirical distributions.
    assert 0.5 * np.abs(g - s).sum() / 3000 < 0.02


@pytest.mark.parametrize("tp_size", [2, 4])
def test_rows_with_many_equal_logits(tp_size):
    """Rows where far more tokens than the candidate buffer tie at the top
    still match the gathered path."""
    gen = torch.Generator(device=DEVICE)
    agree = 0
    for trial in range(10):
        gen.manual_seed(trial)
        c = _case(gen, VOCAB, [1.0, 0.0, 1.0], [64, 64, 7], 0.3, False)
        # Three distinct values per row: thousands of tokens tie at the max.
        c["target"] = torch.randint(
            0, 3, c["target"].shape, generator=gen, device=DEVICE
        ).float()
        sampled_g, num_g = _gathered(c)
        sampled_s, num_s = _sharded(c, tp_size, 64)
        agree += _same(sampled_g, num_g, sampled_s, num_s)
    assert agree >= 9
