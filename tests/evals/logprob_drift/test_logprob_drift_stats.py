# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""compare-restarts on fake servers built from full logits, so every KL has a
known source. CPU only. Adapted from the tests of #69278."""

import itertools
import json
import math

import numpy as np
import pytest

from . import logprob_drift_eval as drift

TOP_K = 4
# The generation settings of the fake servers: decode continues the 16
# positions of a passage, traffic has 6 positions.
GENERATION = {
    "decode_tokens": 16,
    "num_questions": 8,
    "num_shots": 5,
    "traffic_tokens": 6,
}


def top4(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lp = logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))
    top = np.argsort(-lp, axis=-1)[..., :TOP_K]
    return lp, top, np.take_along_axis(lp, top, axis=-1)


def pairs(ids: np.ndarray, lp: np.ndarray) -> list[list]:
    return [[int(i), float(x)] for i, x in zip(ids, lp)]


def passage(logits: np.ndarray) -> dict:
    """A scored passage from full logits [positions, vocab]; its own token
    is token 0 at every position."""
    lp, ids, top_lp = top4(logits)
    return {
        "token_ids": [0] * (len(logits) + 1),
        "positions": [
            {"own": float(lp[t, 0]), "top": pairs(ids[t], top_lp[t])}
            for t in range(len(logits))
        ],
    }


def outputs(logits: np.ndarray) -> list[dict]:
    """Greedy outputs from full logits [outputs, positions, vocab]."""
    _, ids, lp = top4(logits)
    return [
        {
            "token_ids": ids[i, :, 0].tolist(),
            "text": " ".join(map(str, ids[i, :, 0])),
            "top": [pairs(ids[i, t], lp[i, t]) for t in range(logits.shape[1])],
        }
        for i in range(len(logits))
    ]


def fake_server(passages: np.ndarray, traffic: np.ndarray, seed: int) -> dict:
    """One server's recording from full logits [passages or prompts,
    positions, vocab]. Decode is made from the passages (reversed), so it
    changes with them."""
    return {
        "metadata": {
            "model": "m",
            "vllm_version": "0",
            "server_args": None,
            "num_passages": len(passages),
            "passages_sha256": "unused",
            "top_k": TOP_K,
            "generation": GENERATION,
            "seed": seed,
        },
        "passages": [passage(p) for p in passages],
        "decode": outputs(passages[:, ::-1]),
        "traffic": outputs(traffic),
    }


def restarts(rng, passages, traffic, seeds, passage_noise=0.01, traffic_noise=0.01):
    return [
        fake_server(
            passages + passage_noise * rng.normal(size=passages.shape),
            traffic + traffic_noise * rng.normal(size=traffic.shape),
            s,
        )
        for s in seeds
    ]


def world(rng) -> tuple[np.ndarray, np.ndarray]:
    """Passage and traffic logits for one model."""
    return rng.normal(size=(8, 16, 32)), rng.normal(size=(8, 6, 32))


def compare(refs: list[dict], cands: list[dict]) -> dict:
    """compare_restarts on two record files holding these servers."""

    def recording(servers: list[dict]) -> dict:
        return servers[0] | {"other_servers": servers[1:]}

    return drift.compare_restarts(recording(refs), recording(cands))


REF, CAND = range(5), range(5, 9)


def test_a_consistent_shift_is_flagged_by_the_passages():
    rng = np.random.default_rng(1)
    passages, traffic = world(rng)
    shifted = passages + 0.1 * rng.normal(size=passages.shape)
    shifted[..., 0] -= 0.5  # the passages' own tokens get less likely
    refs = restarts(rng, passages, traffic, REF)
    cands = restarts(rng, shifted, traffic, CAND)
    result = compare(refs, cands)
    assert (result["verdict"], result["splits"]) == ("changed", math.comb(9, 4))
    assert result["ratios"]["passages"] > 10 and result["score"] > result["needed"]
    first = result["first_servers"]
    assert first["top1_agreement"] < 1 and first["nll_rel_change"] > 0.01
    text = drift.render_restarts(result)
    assert "Verdict: CHANGED" in text and "1 in 126" in text
    assert "mean NLL change +" in text
    # Fewer servers see the change too, but have too few splits to rule out
    # chance at 1 in 100.
    for n, m in (*drift.STAGES[:-1], (5, 3)):
        assert compare(refs[:n], cands[:m])["verdict"] == "more"
    assert "next stage takes 4 reference and 2 candidate" in drift.render_restarts(
        compare(refs[:2], cands[:1])
    )
    again = restarts(rng, passages, traffic, range(20, 24))
    assert "Verdict: same within restart noise" in drift.render_restarts(
        compare(refs, again)
    )


def test_servers_that_disagree_are_flagged_by_the_traffic():
    # Random KV corruption: every candidate server goes wrong in its own way.
    rng = np.random.default_rng(2)
    passages, traffic = world(rng)
    result = compare(
        restarts(rng, passages, traffic, REF),
        restarts(rng, passages, traffic, CAND, traffic_noise=0.3),
    )
    assert result["verdict"] == "changed"
    assert result["ratios"]["traffic"] > 3
    assert result["ratios"]["passages"] < 2


def test_bit_identical_restarts_read_same_until_anything_differs():
    rng = np.random.default_rng(5)
    passages, traffic = world(rng)
    refs = [fake_server(passages, traffic, s) for s in REF]
    result = compare(refs, [fake_server(passages, traffic, s) for s in CAND])
    assert result["ratios"] == {"passages": 0.0, "decode": 0.0, "traffic": 0.0}
    assert result["verdict"] == "same"
    assert result["first_servers"]["kl_estimate"] == 0

    shifted = passages + 1e-3 * rng.normal(size=passages.shape)
    result = compare(refs, [fake_server(shifted, traffic, s) for s in CAND])
    assert (result["ratios"]["passages"], result["verdict"]) == (math.inf, "changed")
    assert json.loads(json.dumps(drift.jsonable(result)))["score"] == "inf"


def test_at_most_one_of_the_splits_of_any_servers_separates():
    # The test's guarantee, checked exactly. Take each of the 56 splits of the
    # same 5 + 3 servers in turn as the real one: at most 1 of them does not
    # read same. Passage restarts land in one of a few bit-identical states,
    # as real ones do.
    rng = np.random.default_rng(11)
    passages, traffic = world(rng)
    states = [passages + 0.01 * rng.normal(size=passages.shape) for _ in range(3)]
    servers = [
        fake_server(
            states[rng.choice(3, p=[0.6, 0.3, 0.1])],
            traffic + 0.01 * rng.normal(size=traffic.shape),
            s,
        )
        for s in range(8)
    ]
    result = compare(servers[:5], servers[5:])
    matrices = {part: np.array(m) for part, m in result["matrices"].items()}
    changed = 0
    for ref in itertools.combinations(range(8), 5):
        order = [*ref, *(i for i in range(8) if i not in ref)]
        relabeled = {k: m[np.ix_(order, order)] for k, m in matrices.items()}
        changed += drift.decide(relabeled, 5)["verdict"] != "same"
    assert changed <= 1


def test_compare_restarts_refuses_servers_it_cannot_compare():
    rng = np.random.default_rng(10)
    passages, traffic = world(rng)
    refs = restarts(rng, passages, traffic, REF)
    cands = restarts(rng, passages, traffic, CAND)

    def with_meta(server: dict, **changes) -> dict:
        return server | {"metadata": server["metadata"] | changes}

    def with_nan(server: dict) -> dict:
        decode = json.loads(json.dumps(server["decode"]))
        decode[0]["top"][0][0][1] = math.nan
        return server | {"decode": decode}

    def with_empty_top(server: dict) -> dict:
        passages = json.loads(json.dumps(server["passages"]))
        passages[0]["positions"][0]["top"] = []
        return server | {"passages": passages}

    def no_positions(server: dict) -> dict:
        passages = json.loads(json.dumps(server["passages"]))
        passages[1]["positions"] = []
        return server | {"passages": passages}

    def cut(server: dict, part: str) -> dict:
        items = json.loads(json.dumps(server[part]))
        key = "positions" if part == "passages" else "top"
        items[1][key] = items[1][key][:1]
        return server | {part: items}

    def no_traffic(server: dict) -> dict:
        generation = GENERATION | {"num_questions": 0}
        return with_meta(server, generation=generation) | {"traffic": []}

    # Each call changes one thing of a comparison that works.
    assert compare(refs, cands)["verdict"] == "same"
    bad = [
        (refs[:4], cands),  # as many candidate servers as reference servers
        ([*refs, *restarts(rng, passages, traffic, [20])], cands),  # 6 > 5
        (refs, [*cands[:3], with_meta(cands[3], vllm_version="1")]),
        (refs, [*cands[:3], with_meta(cands[3], server_args="--enforce-eager")]),
        (refs, [*cands[:3], with_meta(cands[3], generation=None)]),
        (refs, [*cands[:3], cands[3] | {"traffic": []}]),  # outputs missing
        (refs, [*cands[:3], cands[3] | {"decode": cands[3]["decode"][1:]}]),
        # Other traffic prompts (another dataset version).
        (
            refs,
            [
                *cands[:3],
                with_meta(cands[3], generation=GENERATION | {"traffic_sha256": "x"}),
            ],
        ),
        (refs, [*cands[:3], refs[0]]),  # the same recording twice
        (refs, [*cands[:3], with_nan(cands[3])]),  # a NaN a file can hold
        (refs, [*cands[:3], with_empty_top(cands[3])]),
        # Nothing to compare in a part, on every server alike.
        ([no_positions(s) for s in refs], [no_positions(s) for s in cands]),
        ([no_traffic(s) for s in refs], [no_traffic(s) for s in cands]),
        # Fewer positions or top-k lists than tokens, on one server.
        *((refs, [*cands[:3], cut(cands[3], p)]) for p in ("passages", "traffic")),
    ]
    for bad_refs, bad_cands in bad:
        with pytest.raises(ValueError):
            compare(bad_refs, bad_cands)


def test_bucketed_kl_is_exact_when_k_covers_the_vocab_and_a_lower_bound_when_not():
    rng = np.random.default_rng(6)
    lp_a = np.log(rng.dirichlet(np.ones(6), size=(2, 5)))
    lp_b = np.log(rng.dirichlet(np.ones(6), size=(2, 5)))
    exact = (np.exp(lp_a) * (lp_a - lp_b)).sum(axis=-1)
    ids = np.broadcast_to(np.arange(6), lp_a.shape)
    np.testing.assert_allclose(
        drift.bucketed_kl(ids, lp_a, ids, lp_b), exact, rtol=1e-6
    )
    # A logprob whose probability underflows to 0 in float64 still counts.
    half = np.log([0.5, 0.5])
    far = drift.bucketed_kl(np.arange(2), half, np.arange(2), np.array([0.0, -1000.0]))
    assert far == pytest.approx(0.5 * (half[0] - 0.0) + 0.5 * (half[1] + 1000.0))
    # A tiny listed probability whose share of b's floored rest underflows
    # still gives a finite KL.
    for tiny in (-730.0, -744.0):
        kl = drift.bucketed_kl(
            np.array([0, 1]),
            np.array([0.0, tiny]),
            np.array([0, 2]),
            np.array([0.0, -30.0]),
        )
        assert kl == pytest.approx(0.0, abs=1e-12)

    # Peaked and flat distributions over 40 ids, near each other or not.
    p = rng.dirichlet(np.full(40, 0.1), size=3000)
    q = np.where(
        rng.random((3000, 1)) < 0.5,
        rng.dirichlet(np.full(40, 0.1), size=3000),
        p * np.exp(rng.normal(0, 0.5, size=p.shape)),
    )
    p, q = np.log(p + 1e-12), np.log(q + 1e-12)
    p, q = (x - np.log(np.exp(x).sum(axis=-1, keepdims=True)) for x in (p, q))
    exact = (np.exp(p) * (p - q)).sum(axis=-1)
    top_p, top_q = (np.argsort(-x, axis=-1)[:, :5] for x in (p, q))
    bucketed = drift.bucketed_kl(
        top_p,
        np.take_along_axis(p, top_p, -1),
        top_q,
        np.take_along_axis(q, top_q, -1),
    )
    assert np.all(bucketed <= exact + 1e-9)
    assert np.all(bucketed >= 0)


def test_bucketed_kl_of_identical_lists_is_exactly_zero():
    # Peaked rows, whose top 20 leave less than the floor for the rest.
    rng = np.random.default_rng(13)
    logits = 30 * rng.normal(size=(500, 1000))
    lp = logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))
    top = np.argsort(-lp, axis=-1)[:, :20]
    top_lp = np.take_along_axis(lp, top, -1).astype(np.float32)
    assert np.all(drift.bucketed_kl(top, top_lp, top, top_lp) == 0)


def test_bucketed_kl_sees_lists_that_share_no_ids():
    # b leaves a's tokens off its list, so it gives each at most e^-3.
    kl = drift.bucketed_kl(
        np.array([1, 2]),
        np.array([-0.1, -3.0]),
        np.array([3, 4]),
        np.array([-0.1, -3.0]),
    )
    assert kl > 2


def test_generated_kl_matches_an_output_by_output_loop():
    rng = np.random.default_rng(7)
    num_outputs, length, vocab = 40, 12, 16

    def output() -> dict:
        _, ids, lp = top4(rng.normal(size=(num_outputs, length, vocab)))
        lengths = rng.integers(0, length + 1, size=num_outputs)
        tokens = np.where(
            np.arange(length) < lengths[:, None],
            rng.integers(0, 3, size=(num_outputs, length)),
            -1,
        )
        return {"tokens": tokens, "ids": ids, "lp": lp, "lengths": lengths}

    a, b = output(), output()
    b["tokens"][0], b["lengths"][0] = a["tokens"][0], a["lengths"][0]
    b["tokens"][1, 5:], b["lengths"][1] = -1, min(a["lengths"][1], 5)
    b["tokens"][1, :5] = a["tokens"][1, :5]

    def slow(a: dict, b: dict) -> float:
        kls = []
        for i in range(num_outputs):
            n = min(a["lengths"][i], b["lengths"][i])
            differ = np.nonzero(a["tokens"][i, :n] != b["tokens"][i, :n])[0]
            stop = differ[0] + 1 if len(differ) else n
            kls.append(
                drift.bucketed_kl(
                    a["ids"][i, :stop],
                    a["lp"][i, :stop],
                    b["ids"][i, :stop],
                    b["lp"][i, :stop],
                ).mean()
                if stop
                else 0.0
            )
        return float(np.mean(kls))

    for x, y in ((a, b), (b, a)):
        fast = drift.generated_kls(x, y).mean()
        assert fast == pytest.approx(slow(x, y), rel=1e-12)


def test_server_responses_become_arrays():
    choice = {
        "token_ids": [7, 3],
        "text": " seven three",
        "logprobs": {
            "top_logprobs": [
                {"token_id:7": -0.1, "token_id:9": -2.5},
                # More tokens listed than the top-k: the lowest is dropped.
                {"token_id:5": -4.0, "token_id:3": -0.3, "token_id:7": -2.0},
            ]
        },
    }
    parsed = drift.parse_generation(choice, top_k=2)
    assert parsed["top"] == [[[7, -0.1], [9, -2.5]], [[3, -0.3], [7, -2.0]]]
    empty = {"token_ids": [], "text": "", "logprobs": {"top_logprobs": []}}
    server = {
        "metadata": {"generation": {"traffic_tokens": 3}},
        "passages": [],
        "traffic": [parsed, drift.parse_generation(empty, top_k=2)],
    }
    arrays = drift.server_arrays(server, top_k=2)["traffic"]
    assert arrays["lengths"].tolist() == [2, 0]
    assert arrays["text"] == [" seven three", ""]
    assert arrays["tokens"][0].tolist() == [7, 3, -1]
    assert arrays["ids"][0, 1].tolist() == [3, 7]
    assert arrays["lp"][0, 2].tolist() == [-math.inf, -math.inf]

    # One logprob list for two tokens, fewer logprobs than the top-k, and
    # values whose probabilities sum to more than 1.
    for top_logprobs, token_ids in (
        ([{"token_id:1": 0.0, "token_id:2": -1.0}], [1, 2]),
        ([{"token_id:1": 0.0}], [1]),
        ([{"token_id:1": -0.1, "token_id:2": -0.2}], [1]),
    ):
        logprobs = {"top_logprobs": top_logprobs}
        bad = {"token_ids": token_ids, "text": "", "logprobs": logprobs}
        with pytest.raises(ValueError):
            drift.parse_generation(bad, top_k=2)


def test_a_change_is_located():
    rng = np.random.default_rng(17)
    passages, traffic = world(rng)
    refs = restarts(rng, passages, traffic, REF)
    # One prompt's traffic goes wrong in the candidate.
    wrong = traffic.copy()
    wrong[3] = rng.normal(size=traffic[3].shape)
    result = compare(refs, restarts(rng, passages, wrong, CAND))
    assert result["verdict"] == "changed"
    where = drift.render_restarts(result).splitlines()[3:]
    assert "Where: traffic" in where[0] and "most, output 3, whose" in where[0]
    assert where[1].startswith("  reference: ") and where[1][13:] != where[2][13:]
    # A shift in the passages is located by passage and position.
    shifted = passages.copy()
    shifted[2, 5] += 3 * rng.normal(size=passages.shape[-1])
    cands = restarts(rng, shifted, traffic, CAND)
    arrays = [drift.server_arrays(s, TOP_K) for s in refs + cands]
    kls = np.array(
        [
            [drift.passage_kls(a["passages"], b["passages"]) for b in arrays]
            for a in arrays
        ]
    )
    where = drift.where(kls, "passages", len(refs), arrays[0], arrays[len(refs)])
    assert "1 of 8 passages" in where[0]
    assert "most, passage 2, at position 5" in where[0]
