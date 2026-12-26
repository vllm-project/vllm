#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Logprob drift evaluation for a vLLM serve endpoint.

Scores fixed passages by teacher forcing through the `prompt_logprobs` field of
`/v1/completions`, one request at a time. `record` runs on the reference build
and saves each position's own-token logprob and top-k logprobs; `compare` runs
on the candidate build and reports how far its logprobs moved from the
reference. No engine change is needed.

When the reference's own servers disagree, `compare` exits 3. `compare-restarts`
then compares the recordings of several freshly started servers of each build,
with a permutation test over the servers. `record --generation` adds greedy
decode and batched traffic to the recordings for it.

`compare` and `compare-restarts` read files written by `record` (with
`--append`); files edited by hand are out of scope. A function's Raises
section, where it has one, lists only the errors the function checks for
itself. A malformed file or server response can also raise others, such as
KeyError, IndexError, TypeError or OverflowError; the command line reports
these as exit 2.

Usage (from the repository root):
    vllm serve <model> --port 8000 --enforce-eager   # reference build
    python -m tests.evals.logprob_drift.logprob_drift_eval record \
        --port 8000 --output reference.json
    # restart the reference build with empty caches, then add its recording;
    # repeat for a third server (see "Server restarts" in the README)
    python -m tests.evals.logprob_drift.logprob_drift_eval record \
        --port 8000 --output reference.json --append
    # stop that server, then start the candidate build on the same GPU type
    vllm serve <model> --port 8000 --enforce-eager
    python -m tests.evals.logprob_drift.logprob_drift_eval compare \
        --port 8000 --reference reference.json
    # on exit 3: record the candidate's servers into candidate.json the same
    # way, then
    python -m tests.evals.logprob_drift.logprob_drift_eval compare-restarts \
        --reference reference.json --candidate candidate.json
"""

import argparse
import asyncio
import hashlib
import itertools
import json
import math
import os
import random
import secrets
import shlex
import sys
import time
from collections.abc import Iterable

import aiohttp
import numpy as np
import requests

from tests.evals.gsm8k.gsm8k_eval import load_gsm8k_data

# Floor for estimated probabilities, so that a log of zero never occurs.
MIN_PROB = 1e-12
# Rounding slack: the largest value accepted as a logprob, and how far the
# returned probabilities may sum above 1.
MAX_LOGPROB = 1e-4
# `compare` may fail a build identical to the reference with chance at most 1
# in this many, over all gates. A chosen risk, not a measured value.
NOISY_BAR_FALSE_ALARM_ONE_IN = 20

# The greedy generation that `record --generation` adds, as in #69278. Decode
# continues each passage's first half for DECODE_TOKENS tokens. Traffic is
# NUM_QUESTIONS GSM8K questions behind a shared NUM_SHOTS-shot prefix.
DECODE_TOKENS = 128
NUM_QUESTIONS = 250
NUM_SHOTS = 5
TRAFFIC_TOKENS = 256
# Stop strings of the traffic.
TRAFFIC_STOP = ["Question", "Assistant:", "<|separator|>"]
# `compare-restarts`: reference and candidate servers after which a stage
# decides (see "Comparing over restarts" in the README).
STAGES = ((2, 1), (4, 2), (5, 4))
# How often `compare-restarts` may read a candidate the same as the reference
# as changed. A chosen risk, as NOISY_BAR_FALSE_ALARM_ONE_IN is.
CHANCE = 1e-2
# Floor for the tail masses of `bucketed_kl`, so that a log of zero never
# occurs.
TAIL_FLOOR = 1e-9


class RestartNoiseError(ValueError):
    """Raised by `compare`, before scoring, when the reference's fresh servers
    disagree: the gates cannot then tell a candidate's own change from the
    noise between server starts."""


def load_passages(num_passages: int) -> list[str]:
    """GSM8K test questions with their worked answers, from the dataset the
    gsm8k eval downloads.

    Raises:
        ValueError: if more passages are requested than the test split has.

    """
    _, test_data = load_gsm8k_data()
    if num_passages > len(test_data):
        raise ValueError(
            f"{num_passages} passages requested, {len(test_data)} available"
        )
    return [
        f"Question: {item['question']}\nAnswer: {item['answer']}"
        for item in test_data[:num_passages]
    ]


def passages_sha256(passages: list[str]) -> str:
    return hashlib.sha256("\x00".join(passages).encode()).hexdigest()


def parse_prompt_logprobs(
    token_ids: list[int], prompt_logprobs: list[dict | None], top_k: int
) -> list[dict]:
    """Per scored position (every prompt token after the first): the token's
    own logprob and the top-k `[token_id, logprob]` pairs, highest first.

    Raises:
        ValueError: if the entry count differs from the token count, or a
            position lacks the own-token logprob, a rank or `top_k` logprobs,
            or its values are not logprobs.

    """
    if len(prompt_logprobs) != len(token_ids):
        raise ValueError(
            f"{len(prompt_logprobs)} prompt_logprobs entries for "
            f"{len(token_ids)} prompt tokens"
        )
    positions = []
    for pos in range(1, len(token_ids)):
        entry = prompt_logprobs[pos]
        if not entry:
            raise ValueError(f"position {pos}: the server returned no logprobs")
        logprobs = {int(tok): float(val["logprob"]) for tok, val in entry.items()}
        if not all(math.isfinite(lp) for lp in logprobs.values()):
            raise ValueError(
                f"position {pos}: the server returned a non-finite logprob"
            )
        if max(logprobs.values()) > MAX_LOGPROB:
            raise ValueError(
                f"position {pos}: the server returned values above {MAX_LOGPROB}, "
                "which are not logprobs; serve with the default --logprobs-mode"
            )
        if sum(math.exp(lp) for lp in logprobs.values()) > 1.0 + MAX_LOGPROB:
            raise ValueError(
                f"position {pos}: the returned values sum to more than probability "
                "1, so they are not logprobs; serve with the default --logprobs-mode"
            )
        own_token = token_ids[pos]
        if own_token not in logprobs:
            raise ValueError(
                f"position {pos}: the server returned no logprob for the prompt "
                f"token {own_token}, so the passage's NLL cannot be computed"
            )
        # The server returns its top-k plus the prompt token. A prompt token
        # outside the top-k that ties the k-th logprob has a rank above k, so
        # filtering on rank keeps the server's own k-th token.
        ranks = {}
        for tok, val in entry.items():
            if val.get("rank") is None:
                raise ValueError(f"position {pos}: a logprob entry has no rank")
            ranks[int(tok)] = int(val["rank"])
        top = sorted(
            ((tok, lp) for tok, lp in logprobs.items() if ranks[tok] <= top_k),
            key=lambda kv: (-kv[1], ranks[kv[0]]),
        )[:top_k]
        if len(top) < top_k:
            raise ValueError(
                f"position {pos}: {len(top)} logprobs returned for top-k "
                f"{top_k}; lower --top-k or raise the server's --max-logprobs"
            )
        positions.append({"own": logprobs[own_token], "top": [list(t) for t in top]})
    return positions


def score_passages(
    base_url: str, model: str, passages: list[str], top_k: int, timeout: float
) -> list[dict]:
    """Teacher-forced scores of each passage, one request at a time.

    Raises:
        ValueError: if the server answers with an error, or with no
            `prompt_token_ids` or `prompt_logprobs`.

    """
    scored = []
    for text in passages:
        response = requests.post(
            f"{base_url}/v1/completions",
            json={
                "model": model,
                "prompt": text,
                "max_tokens": 1,
                "temperature": 0.0,
                "prompt_logprobs": top_k,
                "return_token_ids": True,
            },
            timeout=timeout,
        )
        if not response.ok:
            raise ValueError(
                f"the server answered {response.status_code}: {response.text[:500]}"
            )
        choice = response.json()["choices"][0]
        token_ids = choice.get("prompt_token_ids")
        prompt_logprobs = choice.get("prompt_logprobs")
        if not token_ids or prompt_logprobs is None:
            raise ValueError(
                "the server returned no prompt_token_ids or prompt_logprobs; it "
                "needs the `return_token_ids` and `prompt_logprobs` fields"
            )
        positions = parse_prompt_logprobs(token_ids, prompt_logprobs, top_k)
        scored.append({"token_ids": token_ids, "positions": positions})
    return scored


def traffic_prompts() -> list[str]:
    """Few-shot GSM8K prompts that share a prefix for the prefix cache to
    reuse. The format is this eval's own; a recording stores their SHA-256."""
    train, test = load_gsm8k_data()
    shots = "".join(
        f"Question: {q['question']}\nAnswer: {q['answer']}\n\n"
        for q in train[:NUM_SHOTS]
    )
    return [f"{shots}Question: {q['question']}\nAnswer:" for q in test[:NUM_QUESTIONS]]


def _by_rank(pair: list) -> tuple:
    """Sort key of a `[token_id, logprob]` pair: highest logprob first, equal
    logprobs in token-id order."""
    return -pair[1], pair[0]


def parse_generation(choice: dict, top_k: int) -> dict:
    """One greedy output: its token ids, its text, and each position's top-k
    `[token_id, logprob]` pairs, highest first and equal logprobs in token-id
    order. A logprob above 0 (rounding) is read as 0.

    Raises:
        ValueError: if the server returned no token ids or logprobs, or a
            different number of each. Also if a position has fewer than
            `top_k` logprobs or values that are not logprobs.

    """
    token_ids = choice.get("token_ids")
    logprobs = choice.get("logprobs")
    if token_ids is None or not logprobs:
        raise ValueError(
            "the server returned no token_ids or logprobs for an output; it "
            "needs the `return_token_ids` and `logprobs` fields"
        )
    tops = logprobs["top_logprobs"]
    if len(tops) != len(token_ids):
        raise ValueError(
            f"the server returned {len(tops)} logprobs for {len(token_ids)} "
            "generated tokens"
        )
    top_lists = []
    for pos, entry in enumerate(tops):
        # Keys are "token_id:<id>" with `return_tokens_as_token_ids`.
        row = {int(k.removeprefix("token_id:")): float(v) for k, v in entry.items()}
        if not all(math.isfinite(lp) and lp <= MAX_LOGPROB for lp in row.values()):
            raise ValueError(
                f"generated position {pos}: a logprob is not finite or above "
                f"{MAX_LOGPROB}"
            )
        if sum(math.exp(lp) for lp in row.values()) > 1.0 + MAX_LOGPROB:
            raise ValueError(
                f"generated position {pos}: the returned values sum to more "
                "than probability 1, so they are not logprobs"
            )
        if len(row) < top_k:
            raise ValueError(
                f"generated position {pos}: {len(row)} logprobs returned for "
                f"top-k {top_k}"
            )
        top = sorted(([tok, min(lp, 0.0)] for tok, lp in row.items()), key=_by_rank)
        top_lists.append(top[:top_k])
    return {"token_ids": token_ids, "text": choice["text"], "top": top_lists}


async def _complete_all(
    base_url: str, bodies: list[dict], seed: int, timeout: float
) -> list[dict]:
    """The first choice of each body's completion. The bodies are sent all at
    once, in an order shuffled by `seed`, and the choices are returned in the
    bodies' order.

    Raises:
        ValueError: if the server answers a request with an error.

    """
    order = list(range(len(bodies)))
    random.Random(seed).shuffle(order)
    # Each request has its own connection, so that none is sent on a kept-alive
    # one the server may be closing.
    connector = aiohttp.TCPConnector(limit=0, force_close=True)
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=timeout), connector=connector
    ) as session:

        async def complete(body: dict) -> dict:
            async with session.post(f"{base_url}/v1/completions", json=body) as r:
                if not r.ok:
                    text = await r.text()
                    raise ValueError(f"the server answered {r.status}: {text[:500]}")
                return (await r.json())["choices"][0]

        sent = await asyncio.gather(*(complete(bodies[i]) for i in order))
    by_body = dict(zip(order, sent))
    return [by_body[i] for i in range(len(bodies))]


def generate(
    base_url: str,
    model: str,
    scored: list[dict],
    prompts: list[str],
    top_k: int,
    seed: int,
    timeout: float,
) -> dict:
    """Greedy outputs for `compare-restarts`, after the passages are scored.

    Decode continues the first half of each scored passage's tokens for
    DECODE_TOKENS tokens. It sends one request at a time, so that decode
    kernels run without batching. Traffic sends `prompts` all at once, in an
    order shuffled by `seed`, so that they are batched together. Prompt
    logprobs, scored one at a time, are not batched.

    Raises:
        ValueError: if the server answers a decode request with an error.

    """
    fields = {
        "model": model,
        "temperature": 0.0,
        "logprobs": top_k,
        "return_tokens_as_token_ids": True,
        "return_token_ids": True,
    }
    decode = []
    for passage in scored:
        ids = passage["token_ids"]
        response = requests.post(
            f"{base_url}/v1/completions",
            json=fields | {"prompt": ids[: len(ids) // 2], "max_tokens": DECODE_TOKENS},
            timeout=timeout,
        )
        if not response.ok:
            raise ValueError(
                f"the server answered {response.status_code}: {response.text[:500]}"
            )
        decode.append(parse_generation(response.json()["choices"][0], top_k))
    bodies = [
        fields | {"prompt": p, "max_tokens": TRAFFIC_TOKENS, "stop": TRAFFIC_STOP}
        for p in prompts
    ]
    choices = asyncio.run(_complete_all(base_url, bodies, seed, timeout))
    return {
        "decode": decode,
        "traffic": [parse_generation(c, top_k) for c in choices],
    }


def kl_estimate(ref_top: list[list], cand_top: list[list]) -> float:
    """Estimated KL(reference || candidate) in nats, over the reference's top-k
    tokens plus one bucket for the rest of the vocabulary.

    A reference token missing from the candidate's top-k gets an equal share
    of the candidate's remaining mass (1 minus its top-k probabilities), split
    with one more share for the rest of the vocabulary and capped at the
    candidate's k-th probability. The tail bucket is then 1 minus the
    candidate's probabilities of the reference's top-k. The share is a guess, so
    the result is neither an upper nor a lower bound on the full-vocabulary KL.
    It can even be negative.

    A missing token's share or the tail below `MIN_PROB` is raised to it, as
    when the candidate's top-k holds all its mass. Each such term then adds at
    most -log(MIN_PROB) = 27.6 nats times its reference probability.
    """
    # The floor below would make equal lists read as a tiny nonzero KL.
    if ref_top == cand_top:
        return 0.0
    cand = {tok: lp for tok, lp in cand_top}
    missing = [tok for tok, _ in ref_top if tok not in cand]
    missing_logprob = 0.0
    if missing:
        cand_rest = max(1.0 - sum(math.exp(lp) for _, lp in cand_top), 0.0)
        share = min(math.exp(cand_top[-1][1]), cand_rest / (len(missing) + 1))
        missing_logprob = math.log(max(share, MIN_PROB))
    kl = ref_mass = cand_mass = 0.0
    for tok, ref_lp in ref_top:
        cand_lp = cand.get(tok, missing_logprob)
        kl += math.exp(ref_lp) * (ref_lp - cand_lp)
        ref_mass += math.exp(ref_lp)
        cand_mass += math.exp(cand_lp)
    ref_tail = 1.0 - ref_mass
    if ref_tail > 0.0:
        cand_tail = max(1.0 - cand_mass, MIN_PROB)
        kl += ref_tail * (math.log(ref_tail) - math.log(cand_tail))
    return kl


def _at_most_zero(position: dict) -> dict:
    """The position with each logprob above 0 (rounding) read as 0, and
    tokens with equal logprobs in token-id order, since a server's order of
    ties is not fixed."""
    top = [[tok, min(lp, 0.0)] for tok, lp in position["top"]]
    return {
        "own": min(position["own"], 0.0),
        "top": sorted(top, key=lambda t: (-t[1], t[0])),
    }


def compare_passages(reference: list[dict], candidate: list[dict]) -> dict:
    """Drift of `candidate` from `reference`, both from `score_passages`.

    Raises:
        ValueError: if the passages differ in count, tokens or positions; a
            top-k is empty, or the reference's is unsorted or shorter than the
            candidate's; a logprob is not finite or above `MAX_LOGPROB`; or
            there is nothing to compare (no positions, or a reference NLL of
            0).

    """
    if len(reference) != len(candidate):
        raise ValueError(
            f"{len(reference)} reference passages, {len(candidate)} candidate"
        )
    num = identical = 0
    ref_nll = cand_nll = top1 = overlap = kl = 0.0
    for ref, cand in zip(reference, candidate):
        if ref["token_ids"] != cand["token_ids"]:
            raise ValueError(
                "the passages tokenize differently: compare the same model and "
                "tokenizer"
            )
        if len(ref["positions"]) != len(cand["positions"]):
            raise ValueError(
                f"{len(ref['positions'])} reference positions, "
                f"{len(cand['positions'])} candidate"
            )
        for ref_pos, cand_pos in zip(ref["positions"], cand["positions"]):
            ref_top, cand_top = ref_pos["top"], cand_pos["top"]
            if not ref_top or not cand_top:
                raise ValueError(f"position {num}: an empty top-k")
            if len(ref_top) < len(cand_top):
                raise ValueError(
                    f"position {num}: {len(ref_top)} reference top-k logprobs, "
                    f"{len(cand_top)} candidate"
                )
            if any(a[1] < b[1] for a, b in zip(ref_top, ref_top[1:])):
                raise ValueError(f"position {num}: the reference top-k is not sorted")
            # Check both sides: the reference file may hold any number (json.load
            # accepts NaN), and every value must be a finite logprob of at most
            # MAX_LOGPROB.
            values = [ref_pos["own"], cand_pos["own"]]
            values += [lp for _, lp in ref_top] + [lp for _, lp in cand_top]
            if not all(math.isfinite(v) and v <= MAX_LOGPROB for v in values):
                raise ValueError(
                    f"position {num}: a logprob is not finite or above {MAX_LOGPROB}"
                )
            # Rounding can leave an almost-certain token just above 0. Read it as
            # 0 on both sides, so an NLL is never negative and a reference
            # recorded either way compares equal.
            ref_pos, cand_pos = _at_most_zero(ref_pos), _at_most_zero(cand_pos)
            ref_top, cand_top = ref_pos["top"], cand_pos["top"]
            num += 1
            identical += ref_pos == cand_pos
            ref_nll -= ref_pos["own"]
            cand_nll -= cand_pos["own"]
            # Agreement when a token tied for first in the reference is also
            # tied for first in the candidate.
            ref_first = {tok for tok, lp in ref_top if lp == ref_top[0][1]}
            cand_first = {tok for tok, lp in cand_top if lp == cand_top[0][1]}
            top1 += bool(ref_first & cand_first)
            ref_ids = {tok for tok, _ in ref_top}
            overlap += len(ref_ids & {tok for tok, _ in cand_top}) / len(ref_ids)
            kl += kl_estimate(ref_top, cand_top)
    if num == 0:
        raise ValueError("no scored positions")
    if ref_nll == 0:
        raise ValueError("the reference's total NLL is 0; nothing to compare against")
    return {
        "positions": num,
        "identical_positions": identical,
        "mean_nll_reference": ref_nll / num,
        "mean_nll_candidate": cand_nll / num,
        "nll_rel_change": (cand_nll - ref_nll) / ref_nll,
        "top1_agreement": top1 / num,
        "topk_overlap": overlap / num,
        "kl_estimate": kl / num,
    }


def rerun_noise(runs: Iterable[list[dict]]) -> dict:
    """The worst drift between the first scoring pass and each later one: the
    largest absolute NLL change and KL estimate, and the lowest top-1
    agreement. `identical` is true when every later pass matched the first.
    Later passes are read one at a time, so `runs` can be a generator.

    Raises:
        ValueError: if fewer than 2 passes are given.

    """
    runs = iter(runs)
    first = next(runs, None)
    drifts = [] if first is None else [compare_passages(first, run) for run in runs]
    if not drifts:
        raise ValueError("rerun noise needs at least 2 scoring passes")
    return {
        "num_runs": len(drifts) + 1,
        "identical": all(d["identical_positions"] == d["positions"] for d in drifts),
        "max_abs_nll_rel_change": max(abs(d["nll_rel_change"]) for d in drifts),
        "min_top1_agreement": min(d["top1_agreement"] for d in drifts),
        "max_kl_estimate": max(abs(d["kl_estimate"]) for d in drifts),
    }


def check_noise_sample(
    noise: dict,
    max_nll_rel_change: float = 0.0,
    min_top1_agreement: float = 1.0,
    max_kl_estimate: float = 0.0,
) -> None:
    """Refuse a bar taken from too few noisy reruns.

    A gate whose tolerance is not looser than the measured noise takes its bar
    from the largest of the `num_runs - 1` rerun drifts. A candidate that
    scores like one more rerun adds one more draw of the same distribution.
    Each of the `num_runs` draws is then the largest with chance 1 / num_runs,
    whatever the distribution. Over `g` such gates, a failure has chance at most
    g / num_runs. So `num_runs` must be at least
    g * NOISY_BAR_FALSE_ALARM_ONE_IN: 20 for one gate, 60 for all three.

    A reference whose passes all agree sets no bar from the noise, so this
    check does not apply to it. That holds also when the server's passes
    differ only sometimes and happened to agree.

    Raises:
        ValueError: if a noise value is not finite, or the reference has
            fewer passes than the gates whose bar comes from the noise need.

    """
    values = [
        noise["max_abs_nll_rel_change"],
        noise["min_top1_agreement"],
        noise["max_kl_estimate"],
    ]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("the reference's rerun noise has a non-finite value")
    # A tolerance equal to a nonzero noise value is a bar set by the noise too.
    nll, top1, kl = values
    noisy_gates = (
        (nll > 0.0 and nll >= max_nll_rel_change)
        + (top1 < 1.0 and top1 <= min_top1_agreement)
        + (kl > 0.0 and kl >= max_kl_estimate)
    )
    needed = noisy_gates * NOISY_BAR_FALSE_ALARM_ONE_IN
    if noise["num_runs"] < needed:
        chance = min(1.0, noisy_gates / max(noise["num_runs"], 1))
        raise ValueError(
            f"the reference's {noise['num_runs']} passes differ from each other, "
            f"and {noisy_gates} gate(s) would take their bar from the worst of "
            "their drifts; a candidate identical to the reference would fail "
            f"with chance up to {chance:.1%}. Record with "
            f"--num-runs {needed} or more, or give each such gate a looser "
            "tolerance than the measured noise: above it for the NLL change and "
            "KL estimate, below it for top-1 agreement"
        )


def check_gates(
    drift: dict,
    noise: dict,
    max_nll_rel_change: float = 0.0,
    min_top1_agreement: float = 1.0,
    max_kl_estimate: float = 0.0,
) -> list[str]:
    """Failed gates, empty when the candidate passes.

    Each bar is the looser of the given tolerance and the reference's own rerun
    noise: the larger for the absolute NLL change and KL estimate, the smaller
    for top-1 agreement. Each check is negated, as in `not value <= bar`, so a NaN
    drift fails it. A NaN noise value does not; `check_noise_sample` rejects it.
    """
    failures = []
    nll_bar = max(max_nll_rel_change, noise["max_abs_nll_rel_change"])
    if not abs(drift["nll_rel_change"]) <= nll_bar:
        failures.append(
            f"mean NLL changed by {drift['nll_rel_change']:+.4%}, bar {nll_bar:.4%}"
        )
    top1_bar = min(min_top1_agreement, noise["min_top1_agreement"])
    if not drift["top1_agreement"] >= top1_bar:
        failures.append(
            f"top-1 agreement {drift['top1_agreement']:.4%}, bar {top1_bar:.4%}"
        )
    kl_bar = max(max_kl_estimate, noise["max_kl_estimate"])
    if not abs(drift["kl_estimate"]) <= kl_bar:
        failures.append(
            f"estimated KL {drift['kl_estimate']:.3g} nats, bar {kl_bar:.3g}"
        )
    return failures


def server_recordings(reference: dict) -> list[list[dict]]:
    """The reference's recordings, one per server: the first server's, then the
    servers `record --append` added. A reference from one server has one."""
    return [reference["passages"]] + [
        s["passages"] for s in reference.get("other_servers", [])
    ]


def worst_rerun_noise(
    reference: dict,
    max_nll_rel_change: float = 0.0,
    min_top1_agreement: float = 1.0,
    max_kl_estimate: float = 0.0,
) -> dict:
    """The rerun noise the gates use: per value, the worst over the
    reference's servers (largest NLL change and KL, lowest top-1).

    A server holds a bar when it has the worst value of a gate whose bar
    comes from the noise under these tolerances (as in `check_noise_sample`).
    `num_runs` is the fewest passes among those servers, because a bar from
    noise is only as reliable as the server that measured it. This assumes
    the servers of one state share a rerun-noise distribution; nothing here
    checks that.

    Raises:
        ValueError: if any server's rerun noise has a non-finite value.

    """
    noises = [reference["rerun_noise"]] + [
        s["rerun_noise"] for s in reference.get("other_servers", [])
    ]
    # max and min drop a NaN that is not the first element, so check each
    # server before aggregating.
    for n in noises:
        values = (
            n["max_abs_nll_rel_change"],
            n["min_top1_agreement"],
            n["max_kl_estimate"],
        )
        if not all(math.isfinite(v) for v in values):
            raise ValueError("the reference's rerun noise has a non-finite value")
    worst = {
        "max_abs_nll_rel_change": max(n["max_abs_nll_rel_change"] for n in noises),
        "min_top1_agreement": min(n["min_top1_agreement"] for n in noises),
        "max_kl_estimate": max(n["max_kl_estimate"] for n in noises),
    }
    sets_bar = {
        "max_abs_nll_rel_change": worst["max_abs_nll_rel_change"] > 0.0
        and worst["max_abs_nll_rel_change"] >= max_nll_rel_change,
        "min_top1_agreement": worst["min_top1_agreement"] < 1.0
        and worst["min_top1_agreement"] <= min_top1_agreement,
        "max_kl_estimate": worst["max_kl_estimate"] > 0.0
        and worst["max_kl_estimate"] >= max_kl_estimate,
    }
    holders = [
        n for n in noises if any(sets_bar[k] and n[k] == worst[k] for k in worst)
    ] or noises
    return {
        "num_runs": min(n["num_runs"] for n in holders),
        "identical": all(n["identical"] for n in noises),
        **worst,
    }


def restart_states(reference: dict) -> list[list[int]]:
    """Group the reference's servers (numbered from 1) into states: servers
    whose recordings are identical at every position (a logprob above 0 read
    as 0) share a state."""
    states: list[tuple[list[dict], list[int]]] = []
    for i, recording in enumerate(server_recordings(reference), start=1):
        for first, members in states:
            drift = compare_passages(first, recording)
            if drift["identical_positions"] == drift["positions"]:
                members.append(i)
                break
        else:
            states.append((recording, [i]))
    return [members for _, members in states]


def append_recording(reference: dict, new: dict) -> dict:
    """Add another server's recording (a `record` result) to a reference.

    Raises:
        ValueError: if the new recording is not of the same model, vLLM
            version, server arguments, passages, top-k and generation
            settings and traffic prompts.

    """
    ref, add = reference["metadata"], new["metadata"]
    for key in (
        "model",
        "vllm_version",
        "num_passages",
        "passages_sha256",
        "top_k",
        "generation",
    ):
        if ref.get(key) != add.get(key):
            raise ValueError(
                f"cannot append: {key} is {add.get(key)!r}, the reference's is "
                f"{ref.get(key)!r}; every server of a reference runs the same build "
                "and settings"
            )
    if shlex.split(ref.get("server_args") or "") != shlex.split(
        add.get("server_args") or ""
    ):
        raise ValueError("cannot append: the --server-args differ from the reference's")
    others = reference.get("other_servers", [])
    server = {
        key: new[key]
        for key in ("metadata", "rerun_noise", "passages", "decode", "traffic")
        if key in new
    }
    return reference | {"other_servers": others + [server]}


def server_info(base_url: str, model: str | None, timeout: float) -> dict:
    """The served model (the first one when `model` is None) and vLLM version."""
    if model is None:
        models = requests.get(f"{base_url}/v1/models", timeout=timeout)
        models.raise_for_status()
        model = models.json()["data"][0]["id"]
    version = requests.get(f"{base_url}/version", timeout=timeout)
    version.raise_for_status()
    return {"model": model, "vllm_version": version.json().get("version")}


def record(
    base_url: str,
    model: str | None = None,
    num_passages: int = 64,
    top_k: int = 20,
    num_runs: int = 2,
    server_args: str | None = None,
    timeout: float = 600,
    generation: bool = False,
) -> dict:
    """Score the passages `num_runs` times; keep the first pass as the
    reference and, as the rerun noise, the worst drift of any later pass from
    it. With `generation`, then add the greedy outputs of `generate` and the
    seed of their order.

    Raises:
        ValueError: if `num_runs` is below 2, or `num_passages` or `top_k`
            below 1.

    """
    if num_runs < 2:
        raise ValueError("num_runs must be at least 2 to measure rerun noise")
    if num_passages < 1 or top_k < 1:
        raise ValueError("num_passages and top_k must be at least 1")
    info = server_info(base_url, model, timeout)
    passages = load_passages(num_passages)
    tic = time.perf_counter()

    def score() -> list[dict]:
        return score_passages(base_url, info["model"], passages, top_k, timeout)

    # Keep only the first pass; each later one is compared and dropped.
    first = score()
    noise = rerun_noise(
        itertools.chain([first], (score() for _ in range(num_runs - 1)))
    )
    result: dict = {
        "metadata": info
        | {
            "server_args": server_args,
            "num_passages": num_passages,
            "passages_sha256": passages_sha256(passages),
            "top_k": top_k,
            "positions": sum(len(p["positions"]) for p in first),
            "latency": time.perf_counter() - tic,
        },
        "rerun_noise": noise,
        "passages": first,
    }
    if generation:
        seed = secrets.randbelow(2**31)
        prompts = traffic_prompts()
        result |= generate(
            base_url, info["model"], first, prompts, top_k, seed, timeout
        )
        result["metadata"] |= {
            "generation": {
                "decode_tokens": DECODE_TOKENS,
                "num_questions": len(prompts),
                "num_shots": NUM_SHOTS,
                "traffic_tokens": TRAFFIC_TOKENS,
                "traffic_stop": TRAFFIC_STOP,
                # The dataset could change; the settings above would not show it.
                "traffic_sha256": passages_sha256(prompts),
            },
            "seed": seed,
        }
    return result


def compare(
    base_url: str,
    reference: dict,
    model: str | None = None,
    server_args: str | None = None,
    timeout: float = 600,
    **gates: float,
) -> dict:
    """Score the reference's passages on the candidate server and gate the
    drift. `reference` is the content of a file written by `record`.
    `gates` are the tolerances of `check_gates`.

    Raises:
        ValueError: if a tolerance is out of range, or the server arguments,
            model or dataset differ from the reference's.
        RestartNoiseError: if the reference's servers are not identical
            (checked before scoring).

    """
    gates = {
        "max_nll_rel_change": 0.0,
        "min_top1_agreement": 1.0,
        "max_kl_estimate": 0.0,
    } | gates
    if not 0.0 <= gates["min_top1_agreement"] <= 1.0:
        raise ValueError("min_top1_agreement must be between 0 and 1")
    for name in ("max_nll_rel_change", "max_kl_estimate"):
        if not gates[name] >= 0.0:
            raise ValueError(f"{name} must not be negative")
    ref_meta = reference["metadata"]
    # An empty string is the same as no arguments.
    ref_args = ref_meta.get("server_args") or None
    server_args = server_args or None
    if (ref_args is None) != (server_args is None) or (
        ref_args is not None and shlex.split(ref_args) != shlex.split(server_args)
    ):
        raise ValueError(
            f"the candidate's --server-args ({server_args!r}) differ from the "
            f"reference's ({ref_args!r}); give the same arguments to both, or to "
            "neither"
        )
    # A reference that is wrong for this run is an input error, not restart
    # noise, so these checks come first.
    passages = load_passages(ref_meta["num_passages"])
    if passages_sha256(passages) != ref_meta["passages_sha256"]:
        raise ValueError("the dataset differs from the one the reference scored")
    info = server_info(base_url, model, timeout)
    if info["model"] != ref_meta["model"]:
        raise ValueError(
            f"the candidate serves {info['model']}, the reference was recorded "
            f"on {ref_meta['model']}"
        )
    noise = worst_rerun_noise(reference, **gates)
    states = restart_states(reference)
    if len(states) > 1:
        reruns = (
            "; some servers' own passes differ too, so rerun noise may account "
            "for part of this"
            if not noise["identical"]
            else ""
        )
        raise RestartNoiseError(
            f"the reference's {sum(map(len, states))} fresh servers fall into "
            f"{len(states)} states ({'; '.join(map(str, states))}): its own "
            "restarts differ, so a candidate would fail the gates without any "
            "change of its own. Telling a change from this noise needs "
            "recordings of several freshly started servers of each build, "
            'compared with compare-restarts; see "Server restarts" in the '
            f"README{reruns}"
        )
    check_noise_sample(noise, **gates)
    scored = score_passages(
        base_url, info["model"], passages, ref_meta["top_k"], timeout
    )
    drift = compare_passages(reference["passages"], scored)
    failures = check_gates(drift, noise, **gates)
    return {
        "reference": ref_meta,
        "candidate": info | {"server_args": server_args},
        "rerun_noise": noise,
        "reference_servers": len(states[0]),
        "drift": drift,
        "gates": gates,
        "failures": failures,
        "passed": not failures,
    }


# The comparison over repeated server starts. Its statistics are those of
# #69278: a permutation test over the servers, on KL ratios.


def bucketed_kl(
    ids_a: np.ndarray, lp_a: np.ndarray, ids_b: np.ndarray, lp_b: np.ndarray
) -> np.ndarray:
    """KL(a || b) per top-k list on the last axis, a lower bound on the true KL
    except where a tail mass is below TAIL_FLOOR.

    Ids both lists hold count one by one. The rest of the vocab falls in two
    buckets: the ids only a lists, and the ids a doesn't list. Merging ids
    never raises KL. b's mass on the first bucket is unknown. Each of its ids
    has at most b's smallest listed probability, and the bound takes the mass
    in that range that gives the least KL. Padding has id -1 and logprob -inf;
    each list holds at least one listed id.
    A tail mass below TAIL_FLOOR counts as TAIL_FLOOR. That can put a result
    up to about TAIL_FLOOR above the true KL, or slightly below 0. A result
    below 0 is read as 0, since the true KL is not negative.
    """
    lp_a, lp_b = lp_a.astype(np.float64), lp_b.astype(np.float64)
    pa, pb = np.exp(lp_a), np.exp(lp_b)
    # By logprob, not probability: exp underflows to 0 below about -745.
    listed = lp_a > -np.inf
    match = (ids_a[..., :, None] == ids_b[..., None, :]) & listed[..., None]
    shared = match.any(axis=-1)
    pb_shared = (match * pb[..., None, :]).sum(axis=-1)
    lpb_shared = np.where(match, lp_b[..., None, :], 0.0).sum(axis=-1)
    only_a = listed & ~shared
    a_only = np.where(only_a, pa, 0.0).sum(axis=-1)
    a_shared = np.where(shared, pa, 0.0).sum(axis=-1)
    # Floored alike, so that identical lists give exactly 0.
    a_rest = np.maximum(1 - a_shared - a_only, TAIL_FLOOR)
    b_off = np.maximum(1 - pb_shared.sum(axis=-1), TAIL_FLOOR)  # off shared ids
    # b's mass on the ids only a lists. The KL falls until that mass reaches
    # its share of b_off in proportion to a's. b can't give it more than this.
    b_min = np.where(lp_b > -np.inf, pb, np.inf).min(axis=-1)  # not padding
    b_only_max = np.minimum(only_a.sum(axis=-1) * b_min, 1 - pb.sum(axis=-1))
    with np.errstate(divide="ignore", invalid="ignore"):
        # In logs: b_off * a_only can underflow to 0 for a finite logprob.
        log_b_only = np.minimum(
            np.log(b_off)
            + np.log(a_only)
            - np.log(np.maximum(a_only + a_rest, TAIL_FLOOR)),
            np.log(np.maximum(b_only_max, TAIL_FLOOR)),
        )
        b_rest = np.maximum(b_off - np.exp(log_b_only), TAIL_FLOOR)
        terms = np.where(shared, pa * (lp_a - lpb_shared), 0.0)
        only = np.where(a_only > 0, a_only * (np.log(a_only) - log_b_only), 0.0)
        rest = a_rest * np.log(a_rest / b_rest)
    return np.maximum(terms.sum(axis=-1) + only + rest, 0.0)


def _top_arrays(tops: list[list], top_k: int) -> tuple[np.ndarray, np.ndarray]:
    """Ids and logprobs of top-k lists, as arrays `[lists, top_k]`.

    Raises:
        ValueError: if a list is shorter than `top_k`, or a logprob is not
            finite or above `MAX_LOGPROB`.

    """
    ids = np.full((len(tops), top_k), -1, np.int64)
    lp = np.full((len(tops), top_k), -np.inf)
    for i, top in enumerate(tops):
        if len(top) < top_k:
            raise ValueError(
                f"a recorded top-k list has {len(top)} entries, fewer than the "
                f"top-k {top_k}"
            )
        for k, (tok, val) in enumerate(top[:top_k]):
            if not (math.isfinite(val) and val <= MAX_LOGPROB):
                raise ValueError(
                    f"a recorded logprob is not finite or above {MAX_LOGPROB}"
                )
            # As in compare_passages, a logprob above 0 (rounding) is read as 0.
            ids[i, k], lp[i, k] = tok, min(val, 0.0)
    return ids, lp


def server_arrays(server: dict, top_k: int) -> dict:
    """One server's recordings as arrays. Passages: per passage, top-k ids and
    logprobs `[positions, top_k]`. Decode and traffic, when recorded: per
    output, tokens padded with -1 `[outputs, length]`, top-k ids and logprobs
    `[outputs, length, top_k]`, lengths and texts.

    Raises:
        ValueError: unless a passage has one position per token after the
            first and an output one top-k list per token.

    """
    for p in server["passages"]:
        if len(p["positions"]) != len(p["token_ids"]) - 1:
            raise ValueError(
                f"a passage has {len(p['positions'])} positions for "
                f"{len(p['token_ids'])} tokens"
            )
    passages = [
        _top_arrays([pos["top"] for pos in p["positions"]], top_k)
        for p in server["passages"]
    ]
    arrays = {
        "passages": {"ids": [a[0] for a in passages], "lp": [a[1] for a in passages]}
    }
    for part in ("decode", "traffic"):
        if part not in server:
            continue
        outputs = server[part]
        # Every server's outputs of a part get the same width, its max_tokens.
        length = server["metadata"]["generation"][f"{part}_tokens"]
        tokens = np.full((len(outputs), length), -1, np.int64)
        ids = np.full((len(outputs), length, top_k), -1, np.int64)
        lp = np.full((len(outputs), length, top_k), -np.inf)
        for i, out in enumerate(outputs):
            n = len(out["token_ids"])
            if len(out["top"]) != n:
                raise ValueError(
                    f"a {part} output has {len(out['top'])} top-k lists for {n} tokens"
                )
            tokens[i, :n] = out["token_ids"]
            if n:
                ids[i, :n], lp[i, :n] = _top_arrays(out["top"], top_k)
        arrays[part] = {
            "tokens": tokens,
            "ids": ids,
            "lp": lp,
            "lengths": np.array([len(o["token_ids"]) for o in outputs]),
            "text": [o["text"] for o in outputs],
        }
    return arrays


def passage_kls(a: dict, b: dict) -> np.ndarray:
    """Each passage's mean KL over its positions."""
    return np.array(
        [
            bucketed_kl(ids_a, lp_a, ids_b, lp_b).mean()
            for ids_a, lp_a, ids_b, lp_b in zip(a["ids"], a["lp"], b["ids"], b["lp"])
        ]
    )


def generated_kls(a: dict, b: dict) -> np.ndarray:
    """Each output's mean KL over the positions both servers condition alike:
    up to and including the first differing token, or the shorter output's
    end. An output with no such position counts as 0."""
    n = np.minimum(a["lengths"], b["lengths"])
    differ = a["tokens"] != b["tokens"]
    before = np.cumsum(differ, axis=1) - differ
    compared = (before == 0) & (np.arange(differ.shape[1]) < n[:, None])
    kl = np.zeros(compared.shape)
    kl[compared] = bucketed_kl(
        a["ids"][compared], a["lp"][compared], b["ids"][compared], b["lp"][compared]
    )
    return kl.sum(axis=1) / np.maximum(compared.sum(axis=1), 1)


def mean(values: np.ndarray) -> float:
    """The mean, independent of the values' order, so that splits with the same
    KLs tie exactly."""
    return math.fsum(values.ravel().tolist()) / values.size


def split_score(matrix: np.ndarray, part: str, ref: tuple[int, ...]) -> float:
    """Mean KL across the groups over the mean KL between restarts.

    Passage and decode restarts are often bit-identical, so their noise is
    pooled from both groups. Traffic noise comes from the reference group
    alone. Random KV-cache corruption can make a candidate's servers disagree
    with each other, and pooling would count that as noise.
    """
    cand = tuple(i for i in range(len(matrix)) if i not in ref)
    groups = (ref, cand) if part != "traffic" else (ref,)
    between = mean(matrix[np.ix_(ref, cand)])  # KL(reference || candidate)
    noise = mean(
        np.concatenate(
            [matrix[np.ix_(g, g)][~np.eye(len(g), dtype=bool)] for g in groups]
        )
    )
    if noise == 0:  # bit-identical restarts: any difference is beyond noise
        return 0.0 if between == 0 else math.inf
    return between / noise


def decide(matrices: dict[str, np.ndarray], n: int) -> dict:
    """The verdict from each part's KL matrix between servers, the reference's
    n servers first: `[i][j]` is KL(server i || server j).

    A split of the servers into two groups scores the largest of its parts'
    ratios, each about 1 when nothing changed. The builds separate when the
    real split scores above every other split. Builds that are the same do so
    1 time in the number of splits. The verdict is "same" when they do not
    separate. It is "changed" when they do and that chance is at most CHANCE,
    and "more" when they do with fewer splits.
    """
    total = len(next(iter(matrices.values())))
    real = tuple(range(n))
    others = (s for s in itertools.combinations(range(total), n) if s != real)
    ratios = np.array(
        [
            [split_score(m, part, ref) for part, m in matrices.items()]
            for ref in (real, *others)
        ]
    )
    scores = ratios.max(axis=1)
    needed = float(scores[1:].max())  # the real split must beat every other
    if scores[0] <= needed:
        verdict = "same"
    elif 1 / len(scores) <= CHANCE:
        verdict = "changed"
    else:
        verdict = "more"
    return {
        "ratios": dict(zip(matrices, ratios[0].tolist())),
        "score": float(scores[0]),
        "needed": needed,
        "p": int((scores >= scores[0]).sum()) / len(scores),
        "splits": len(scores),
        "servers": (n, total - n),
        "verdict": verdict,
    }


def all_servers(recording: dict) -> list[dict]:
    """Each server of a `record` file, the first server first, with its own
    `metadata`, `rerun_noise` and `passages` (and `decode` and `traffic`
    from `--generation`)."""
    first = {k: v for k, v in recording.items() if k != "other_servers"}
    return [first, *recording.get("other_servers", [])]


def check_restart_sides(refs: list[dict], cands: list[dict]) -> None:
    """Raise ValueError unless the servers of the two sides can be compared."""
    # Were there as many candidate servers as reference servers, all
    # bit-identical within their build, a change would score infinite for the
    # reversed split too. No split would then be alone on top.
    most = STAGES[-1][0]
    if not 1 <= len(cands) < len(refs) <= most:
        raise ValueError(
            f"{len(refs)} reference and {len(cands)} candidate servers: "
            f"compare-restarts takes 2 to {most} reference servers and fewer "
            "candidate servers"
        )
    for side, servers in (("reference", refs), ("candidate", cands)):
        versions = {s["metadata"].get("vllm_version") for s in servers}
        if len(versions) > 1:
            raise ValueError(
                f"the {side} servers come from vLLM {sorted(map(str, versions))}: "
                "give the servers of one build per side"
            )
    first = refs[0]
    for server in refs + cands:
        meta = server["metadata"]
        for key in ("model", "num_passages", "passages_sha256", "top_k", "generation"):
            if meta.get(key) != first["metadata"].get(key):
                raise ValueError(
                    f"the servers differ in {key}: record every server with the "
                    "same model, settings and passages, all with or all without "
                    "--generation"
                )
        if shlex.split(meta.get("server_args") or "") != shlex.split(
            first["metadata"].get("server_args") or ""
        ):
            raise ValueError("the servers' --server-args differ")
        tokens = [p["token_ids"] for p in server["passages"]]
        if tokens != [p["token_ids"] for p in first["passages"]]:
            raise ValueError(
                "the passages tokenize differently: compare the same model and "
                "tokenizer"
            )
        passages = server["passages"]
        if not passages or not all(p["positions"] for p in passages):
            raise ValueError(
                "a server has no passages or a passage with no positions; record "
                "it again"
            )
        generation = meta.get("generation")
        decode, traffic = server.get("decode", []), server.get("traffic", [])
        if generation and (
            len(decode) != len(passages)
            or len(traffic) != generation["num_questions"]
            or not traffic
        ):
            raise ValueError(
                f"a server has {len(decode)} decode outputs for "
                f"{len(server['passages'])} passages and {len(traffic)} traffic "
                f"outputs for {generation['num_questions']} questions; record "
                "it again"
            )
    seeds = [s["metadata"]["seed"] for s in refs + cands if "seed" in s["metadata"]]
    if len(set(seeds)) < len(seeds):
        raise ValueError("two servers share a seed: the same recording was given twice")


def where(kls: np.ndarray, part: str, n: int, ref: dict, cand: dict) -> list[str]:
    """Where the builds differ most in a part, for a reader about to debug it.

    It names the item that differs most across builds beyond its restarts,
    and how the first server of each build reads it. `kls` holds the
    reference's n servers first; `ref` and `cand` are `server_arrays`.
    """
    across = kls[:n, n:].mean(axis=(0, 1))
    within = kls[:n, :n][~np.eye(n, dtype=bool)].max(axis=0)
    item = int(np.argmax(across - within))
    unit = "passages" if part == "passages" else "outputs"
    head = (
        f"Where: {part}, {int((across > within).sum())} of {len(across)} {unit} "
        "differ more across builds than between the reference's restarts; most, "
        f"{unit[:-1]} {item}"
    )
    if part == "passages":
        a, b = (
            (s["passages"]["ids"][item], s["passages"]["lp"][item]) for s in (ref, cand)
        )
        t = int(np.argmax(bucketed_kl(*a, *b)))
        tops = [
            ", ".join(f"{i} ({math.exp(x):.3f})" for i, x in zip(ids[t, :3], lp[t, :3]))
            for ids, lp in (a, b)
        ]
        return [
            f"{head}, at position {t} (token ids, probabilities)",
            f"  reference: {tops[0]}",
            f"  candidate: {tops[1]}",
        ]
    a, b = (s[part]["text"][item] for s in (ref, cand))
    same = len(os.path.commonprefix([a, b]))
    start = max(0, same - 40)
    return [
        f"{head}, whose first servers' outputs agree for {same} characters",
        f"  reference: {'…' * (start > 0)}{a[start : same + 60]!r}",
        f"  candidate: {'…' * (start > 0)}{b[start : same + 60]!r}",
    ]


def compare_restarts(reference: dict, candidate: dict) -> dict:
    """Whether the candidate build differs from the reference build by more
    than freshly started servers of the reference differ from each other.

    Both are the contents of files written by `record` (with `--append`)
    on freshly started servers, one recording per server. Each part
    (passages, and decode and traffic when recorded) gives a matrix of KLs
    between the servers, and `decide` makes the verdict.
    """
    refs, cands = all_servers(reference), all_servers(candidate)
    check_restart_sides(refs, cands)
    top_k = refs[0]["metadata"]["top_k"]
    arrays = [server_arrays(s, top_k) for s in refs + cands]
    kl_of = {"passages": passage_kls, "decode": generated_kls, "traffic": generated_kls}
    parts = [p for p in kl_of if p in arrays[0]]
    # [i][j][item] is KL(server i || server j) on one passage or output.
    items = {
        part: np.array(
            [[kl_of[part](a[part], b[part]) for b in arrays] for a in arrays]
        )
        for part in parts
    }
    matrices = {part: kls.mean(axis=-1) for part, kls in items.items()}
    result = decide(matrices, len(refs))
    part = max(result["ratios"], key=result["ratios"].get)
    first = compare_passages(refs[0]["passages"], cands[0]["passages"])
    if "traffic" in arrays[0]:
        ref_out, cand_out = refs[0]["traffic"], cands[0]["traffic"]
        first["traffic_outputs_differ"] = sum(
            a["token_ids"] != b["token_ids"] for a, b in zip(ref_out, cand_out)
        ) / len(ref_out)
    return {
        "first_servers": first,
        **result,
        "where": where(items[part], part, len(refs), arrays[0], arrays[len(refs)]),
        # Enough to redo the verdict without the recordings.
        "matrices": {part: m.tolist() for part, m in matrices.items()},
    }


def render_restarts(result: dict) -> str:
    """The report of `compare_restarts`."""

    def times(x: float) -> str:
        return f"{x:,.2f}×" if math.isfinite(x) else "∞×"

    first, (n, m) = result["first_servers"], result["servers"]
    got, needed = times(result["score"]), times(result["needed"])
    parts = ", ".join(f"{part} {times(x)}" for part, x in result["ratios"].items())
    odds = f"builds that are the same read this way 1 in {result['splits']:,} times"
    if result["verdict"] == "same":
        verdict = (
            f"Verdict: same within restart noise, {got} is not above the {needed} "
            f"needed (p = {result['p']:.4f} over {result['splits']:,} splits)"
        )
    elif result["verdict"] == "changed":
        verdict = f"Verdict: CHANGED, {got} is above the {needed} needed; {odds}"
    else:
        refs, cands = next(
            (s for s in STAGES if s[1] > m or (s[1] == m and s[0] > n)), STAGES[-1]
        )
        verdict = (
            f"Undecided: the builds differ, {got} against the {needed} needed, "
            f"but {odds}. The next stage takes {max(n, refs)} reference and "
            f"{cands} candidate servers: add them with record --append"
        )
    line = (
        f"First servers: mean NLL change {first['nll_rel_change']:+.4%}, "
        f"top-1 agreement {first['top1_agreement']:.4%}, "
        f"KL estimate {first['kl_estimate']:.4g} nats"
    )
    if "traffic_outputs_differ" in first:
        line += f", {first['traffic_outputs_differ']:.1%} of traffic outputs differ"
    noise = (
        f"Across builds over restart noise, {n} reference and {m} candidate "
        f"servers: {parts}"
    )
    located = result["where"] if result["verdict"] != "same" else []
    return "\n".join([line, noise, verdict, *located])


def jsonable(x: object) -> object:
    """The value with infinite floats as strings, which JSON lacks."""
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return str(x) if isinstance(x, float) and not math.isfinite(x) else x


def compare_restarts_main(args: argparse.Namespace) -> int:
    """`compare-restarts`: exit 0 for same, 1 for changed, 2 on an error and
    3 when the next stage's servers are needed."""
    try:
        with open(args.reference) as f:
            reference = json.load(f)
        with open(args.candidate) as f:
            candidate = json.load(f)
        result = compare_restarts(reference, candidate)
    except (
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        OverflowError,
        OSError,
    ) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    print(render_restarts(result))
    if args.save_results:
        try:
            with open(args.save_results, "w") as f:
                json.dump(jsonable(result), f, indent=2)
        except OSError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 2
        print(f"Results saved to {args.save_results}")
    return {"same": 0, "changed": 1, "more": 3}[result["verdict"]]


def main() -> int:
    parser = argparse.ArgumentParser(description="Logprob drift eval for vLLM serve")
    subparsers = parser.add_subparsers(dest="mode", required=True)
    record_parser = subparsers.add_parser(
        "record", help="Score the passages on the reference server"
    )
    compare_parser = subparsers.add_parser(
        "compare", help="Score them on the candidate server and gate the drift"
    )
    for sub in (record_parser, compare_parser):
        sub.add_argument("--host", type=str, default="http://127.0.0.1")
        sub.add_argument("--port", type=int, default=8000)
        sub.add_argument(
            "--model", type=str, help="Served model name (default: the first one)"
        )
        sub.add_argument(
            "--server-args",
            type=str,
            help=(
                "The server's `vllm serve` arguments as you typed them; record "
                "stores them and compare requires the same ones. They are not "
                "read from the server"
            ),
        )
        sub.add_argument("--request-timeout-seconds", type=float, default=600)
    record_parser.add_argument("--num-passages", type=int, default=64)
    record_parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="Logprobs per position; at most the server's --max-logprobs",
    )
    record_parser.add_argument(
        "--num-runs",
        type=int,
        default=2,
        help=(
            "Scoring passes; the drift between them is the rerun noise. If the "
            f"passes differ, compare needs {NOISY_BAR_FALSE_ALARM_ONE_IN} for "
            "each gate whose bar the noise sets (up to 3 gates)"
        ),
    )
    record_parser.add_argument("--output", type=str, required=True)
    record_parser.add_argument(
        "--append",
        action="store_true",
        help=(
            "Add this server's recording to the reference already in --output "
            "instead of writing a new one. Use it on freshly started servers of "
            "the same build, with empty caches"
        ),
    )
    record_parser.add_argument(
        "--generation",
        action="store_true",
        help=(
            "Also record greedy decode, one request at a time, and batched "
            "traffic, for compare-restarts. Every server of a file must be "
            "recorded with it, or none"
        ),
    )
    restarts_parser = subparsers.add_parser(
        "compare-restarts",
        help=(
            "Compare the freshly started servers of two record files with a "
            "permutation test, when compare exits 3"
        ),
    )
    restarts_parser.add_argument("--reference", type=str, required=True)
    restarts_parser.add_argument(
        "--candidate",
        type=str,
        required=True,
        help="A record file of the candidate build, with fewer servers",
    )
    restarts_parser.add_argument("--save-results", type=str)
    compare_parser.add_argument("--reference", type=str, required=True)
    compare_parser.add_argument(
        "--max-nll-rel-change",
        type=float,
        default=0.0,
        help="Allowed absolute relative change of the mean NLL, when above the "
        "rerun noise",
    )
    compare_parser.add_argument(
        "--min-top1-agreement",
        type=float,
        default=1.0,
        help="Lowest allowed top-1 agreement, when below the rerun noise's",
    )
    compare_parser.add_argument(
        "--max-kl-estimate",
        type=float,
        default=0.0,
        help="Allowed estimated KL in nats per position, when above the rerun noise",
    )
    compare_parser.add_argument("--save-results", type=str)
    args = parser.parse_args()
    if args.mode == "compare-restarts":
        return compare_restarts_main(args)
    base_url = f"{args.host}:{args.port}"

    try:
        if args.mode == "record":
            result = record(
                base_url,
                model=args.model,
                num_passages=args.num_passages,
                top_k=args.top_k,
                num_runs=args.num_runs,
                server_args=args.server_args,
                timeout=args.request_timeout_seconds,
                generation=args.generation,
            )
            # This server's own noise, before appending to the reference.
            server_noise = result["rerun_noise"]
            if args.append:
                with open(args.output) as f:
                    result = append_recording(json.load(f), result)
            servers = len(server_recordings(result))
            states = restart_states(result)
            # Raises ValueError if any server's rerun noise is not finite;
            # main then exits 2 and nothing is saved.
            noise = worst_rerun_noise(result)
            # A partial write would lose the servers already in the reference.
            tmp = f"{args.output}.tmp"
            try:
                with open(tmp, "w") as f:
                    json.dump(result, f)
                os.replace(tmp, args.output)
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)
            print(f"Positions: {result['metadata']['positions']}")
            print(
                f"Servers in the reference: {servers}, in {len(states)} state(s)"
                + ("" if len(states) == 1 else f": {states}")
            )
            print(f"This server's rerun noise: {json.dumps(server_noise)}")
            print(f"Reference saved to {args.output}")
            try:
                check_noise_sample(noise)
            except ValueError as e:
                print(f"Warning: with the default tolerances, {e}", file=sys.stderr)
            if servers == 1:
                print(
                    "Note: one server; record on 2 more freshly started servers "
                    "with --append to check restart noise",
                    file=sys.stderr,
                )
            if len(states) > 1:
                # The recordings are kept for compare-restarts; compare
                # refuses this reference (exit 3).
                print(
                    f"Restart noise: the reference's servers are in {len(states)} "
                    "states; compare would stop with exit 3, and compare-restarts "
                    "compares such files",
                    file=sys.stderr,
                )
                return 3
            return 0

        with open(args.reference) as f:
            reference = json.load(f)
        result = compare(
            base_url,
            reference,
            model=args.model,
            server_args=args.server_args,
            timeout=args.request_timeout_seconds,
            max_nll_rel_change=args.max_nll_rel_change,
            min_top1_agreement=args.min_top1_agreement,
            max_kl_estimate=args.max_kl_estimate,
        )
    except (
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        OverflowError,
        OSError,
        requests.RequestException,
        aiohttp.ClientError,
    ) as e:
        if isinstance(e, RestartNoiseError):
            print(f"Restart noise: {e}", file=sys.stderr)
            return 3
        print(f"Error: {e}", file=sys.stderr)
        return 2

    drift = result["drift"]
    print("\nResults:")
    for side in ("reference", "candidate"):
        meta = result[side]
        print(f"{side.capitalize()}: {meta['model']}, vLLM {meta.get('vllm_version')}")
    print(f"Positions: {drift['positions']}")
    print(f"Identical positions: {drift['identical_positions']}")
    print(f"Mean NLL change: {drift['nll_rel_change']:+.4%}")
    print(f"Top-1 agreement: {drift['top1_agreement']:.4%}")
    print(f"Top-k overlap: {drift['topk_overlap']:.4f}")
    print(f"KL estimate (not a bound): {drift['kl_estimate']:.4g} nats")
    print(
        "  A reference token outside the candidate's top-k gets a share of the "
        f"candidate's remaining mass, at least {MIN_PROB:g}; it adds at most "
        f"{-math.log(MIN_PROB):.1f} nats times its reference probability"
    )
    print(f"Reference servers in agreement: {result['reference_servers']}")
    if result["reference_servers"] == 1:
        print(
            "  Restart noise unchecked: the reference comes from one server "
            "(record --append adds more)"
        )
    for failure in result["failures"]:
        print(f"FAILED: {failure}")
    if result["failures"]:
        print(
            "  One failing server can be a rare restart state: start the "
            "candidate again with empty caches and compare once more. A second "
            "failure makes a change likely but does not rule out restart noise"
        )
    if args.save_results:
        try:
            with open(args.save_results, "w") as f:
                json.dump(result, f, indent=2)
        except OSError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 2
        print(f"Results saved to {args.save_results}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
