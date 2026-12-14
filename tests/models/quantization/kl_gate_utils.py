# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prompt-logprob KL gate: score a model against a stored BF16 reference.

The reference stores, for every scored prompt row, the BF16 top-k token ids
and their log-probabilities. A candidate is scored at exactly those ids plus
the true next token (`prompt_logprob_token_ids`), so the per-row KL is
computed over the reference top-k plus one tail bucket holding the remaining
probability mass on each side.

The candidate is only scored at the reference top-k ids, so its full-vocabulary
top-1 is not known. `top1_flip_within_ref_topk` therefore counts a flip only
when the candidate reorders the reference top-k so that a different reference
id comes first; a candidate whose top-1 lies outside the reference top-k shows
up in the tail term of the KL instead.
"""

import math
from pathlib import Path

import numpy as np

from vllm import SamplingParams
from vllm.inputs import TokensPrompt

SIGNALS = ("kl", "dnll", "top1_flip_within_ref_topk", "kl_p99")
_EPS = 1e-9


def load_reference(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as ref:
        return {k: ref[k] for k in ref.files}


def split_chunks(ref: dict[str, np.ndarray]) -> list[list[int]]:
    """Return the prompt token ids of each chunk."""
    ends = np.cumsum(ref["chunk_lens"])
    return [
        ref["token_ids"][end - n : end].tolist()
        for n, end in zip(ref["chunk_lens"], ends)
    ]


def score_reference(llm, chunks: list[list[int]], k: int) -> dict[str, np.ndarray]:
    """Top-k prompt logprobs of every row (row i predicts token i + 1)."""
    outs = llm.generate(
        [TokensPrompt(prompt_token_ids=c) for c in chunks],
        SamplingParams(max_tokens=1, prompt_logprobs=k),
        use_tqdm=False,
    )
    ids, lps, tgt = [], [], []
    for chunk, out in zip(chunks, outs):
        for pos, row in enumerate(out.prompt_logprobs[1:], start=1):
            top = sorted(row.items(), key=lambda kv: kv[1].rank)[:k]
            ids.append([t for t, _ in top])
            lps.append([lp.logprob for _, lp in top])
            tgt.append(row[chunk[pos]].logprob)
    return {
        "token_ids": np.concatenate(chunks).astype(np.int32),
        "chunk_lens": np.array([len(c) for c in chunks], dtype=np.int32),
        "topk_ids": np.array(ids, dtype=np.int32),
        "topk_logprobs": np.array(lps, dtype=np.float32),
        "target_logprobs": np.array(tgt, dtype=np.float32),
    }


def score_candidate(
    llm, ref: dict[str, np.ndarray], order: list[int] | None = None
) -> np.ndarray:
    """Candidate logprobs at the reference top-k ids and the true next token.

    Returns a [rows, k + 1] array aligned with the reference rows. `order`
    permutes the submission order of the chunks (results are re-aligned).
    """
    chunks = split_chunks(ref)
    targets = np.concatenate([np.asarray(c[1:]) for c in chunks])
    ids = np.concatenate([ref["topk_ids"], targets[:, None]], axis=1).astype(np.int32)
    row_ends = np.cumsum([len(c) - 1 for c in chunks])
    row_ids = np.split(ids, row_ends[:-1])
    order = list(range(len(chunks))) if order is None else order
    outs = llm.generate(
        [TokensPrompt(prompt_token_ids=chunks[i]) for i in order],
        [
            SamplingParams(max_tokens=1, prompt_logprob_token_ids=row_ids[i])
            for i in order
        ],
        use_tqdm=False,
    )
    by_chunk = dict(zip(order, (o.prompt_token_id_logprobs for o in outs)))
    return np.concatenate([by_chunk[i] for i in range(len(chunks))]).astype(np.float32)


def row_metrics(
    ref: dict[str, np.ndarray], cand: np.ndarray, k: int | None = None
) -> dict[str, np.ndarray]:
    """Per-row KL(ref || cand) over top-k + tail, dNLL and top-1 flips.

    A top-1 flip is measured within the reference top-k only (see the module
    docstring).
    """
    k = ref["topk_ids"].shape[1] if k is None else k
    q_lp = ref["topk_logprobs"][:, :k].astype(np.float64)
    p_lp = cand[:, :k].astype(np.float64)
    q_tail = np.clip(1.0 - np.exp(q_lp).sum(1), _EPS, None)
    p_tail = np.clip(1.0 - np.exp(p_lp).sum(1), _EPS, None)
    kl = (np.exp(q_lp) * (q_lp - p_lp)).sum(1) + q_tail * np.log(q_tail / p_tail)
    return {
        "kl": kl,
        "dnll": ref["target_logprobs"].astype(np.float64) - cand[:, -1],
        "top1_flip_within_ref_topk": (p_lp.argmax(1) != 0).astype(np.float64),
    }


def gate_failures(got: dict, band: dict) -> dict[str, tuple[float, float, float]]:
    """Signals outside their band, as (got, expected, band).

    Compares the unrounded values. A non-finite signal always fails: NaN
    compares false against any band, so it would otherwise pass silently.
    """
    failed = {}
    for s in SIGNALS:
        exp, thr = band["expected"][s], band["threshold"][s]
        if not math.isfinite(got[s]) or abs(got[s] - exp) > thr:
            failed[s] = (got[s], exp, thr)
    return failed


def summarize(rows: dict[str, np.ndarray], chunk_rows: np.ndarray) -> dict:
    """Gate signals plus per-chunk means (used for paired standard errors)."""
    ends = np.cumsum(chunk_rows)[:-1]
    per_chunk = {s: np.array([c.mean() for c in np.split(rows[s], ends)]) for s in rows}
    out = {s: float(rows[s].mean()) for s in rows}
    out["kl_p99"] = float(np.quantile(rows["kl"], 0.99))
    out["per_chunk"] = per_chunk
    return out


def paired_delta(
    a_rows: dict[str, np.ndarray],
    b_rows: dict[str, np.ndarray],
    chunk_rows: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, tuple[float, float]]:
    """(delta, paired chunk-bootstrap SE) of every signal, a minus b."""
    ends = np.cumsum(chunk_rows)[:-1]
    n = len(chunk_rows)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    out = {}
    for s in ("kl", "dnll", "top1_flip_within_ref_topk"):
        d = np.array([x.mean() for x in np.split(a_rows[s] - b_rows[s], ends)])
        w = chunk_rows.astype(np.float64)
        delta = float((d * w).sum() / w.sum())
        boots = (d[idx] * w[idx]).sum(1) / w[idx].sum(1)
        out[s] = (delta, float(boots.std(ddof=1)))
    a_ch, b_ch = np.split(a_rows["kl"], ends), np.split(b_rows["kl"], ends)

    def p99(ch, sel):
        return np.quantile(np.concatenate([ch[i] for i in sel]), 0.99)

    delta = float(p99(a_ch, range(n)) - p99(b_ch, range(n)))
    boots = [p99(a_ch, sel) - p99(b_ch, sel) for sel in idx[:400]]
    out["kl_p99"] = (delta, float(np.std(boots, ddof=1)))
    return out


def gate_threshold(known_good: list[dict[str, tuple[float, float]]]) -> dict:
    """max(3 x median paired SE, 1.5 x largest |delta|) over known-good pairs.

    Bit-identical pairs (SE 0) are left out of the median.
    """
    moved = [kg for kg in known_good if any(se > 0 for _, se in kg.values())]
    return {
        s: max(
            3.0 * float(np.median([kg[s][1] for kg in moved])) if moved else 0.0,
            1.5 * max(abs(kg[s][0]) for kg in known_good),
        )
        for s in SIGNALS
    }
