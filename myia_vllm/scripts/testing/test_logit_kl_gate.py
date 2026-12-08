"""Tests for logit_kl_gate.py (pure functions; no server needed).

Run: python -m pytest myia_vllm/scripts/testing/test_logit_kl_gate.py -q -p no:cacheprovider
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import logit_kl_gate as g  # noqa: E402


def _lp(probs: dict[str, float]) -> dict[str, float]:
    return {k: math.log(v) for k, v in probs.items()}


def test_kl_identical_is_zero():
    pa = _lp({"a": 0.7, "b": 0.2, "c": 0.1})
    kl, miss = g.kl_top(pa, dict(pa))
    assert kl == pytest.approx(0.0, abs=1e-12)
    assert miss == 0


def test_kl_matches_closed_form():
    pa = _lp({"a": 0.5, "b": 0.5})
    pb = _lp({"a": 0.9, "b": 0.1})
    want = 0.5 * math.log(0.5 / 0.9) + 0.5 * math.log(0.5 / 0.1)
    kl, _ = g.kl_top(pa, pb)
    assert kl == pytest.approx(want, rel=1e-9)


def test_kl_renormalises_both_sides_on_a_set():
    # b carries extra mass on a token outside a's set: it is dropped, and the
    # remaining two are renormalised, which makes b equal to a on that set.
    pa = _lp({"a": 0.6, "b": 0.4})
    pb = _lp({"a": 0.3, "b": 0.2, "z": 0.5})
    kl, miss = g.kl_top(pa, pb)
    assert kl == pytest.approx(0.0, abs=1e-12)
    assert miss == 0


def test_kl_missing_token_gets_b_floor():
    pa = _lp({"a": 0.6, "b": 0.3, "c": 0.1})
    pb = _lp({"a": 0.6, "b": 0.3, "d": 0.05})  # "c" absent from b's top
    kl, miss = g.kl_top(pa, pb)
    assert miss == 1
    # "c" takes b's smallest logprob (0.05), then both sides renormalise on {a,b,c}
    qa = [0.6, 0.3, 0.1]
    qb = [0.6, 0.3, 0.05]
    sb = sum(qb)
    want = sum(x * math.log(x / (y / sb)) for x, y in zip(qa, qb))
    assert kl == pytest.approx(want, rel=1e-9)


def test_kl_non_finite_and_empty():
    pa = {"a": 0.0, "b": float("-inf")}
    pb = {"a": 0.0, "b": float("-inf")}
    kl, _ = g.kl_top(pa, pb)
    assert math.isfinite(kl) and kl == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError):
        g.kl_top({}, pb)
    with pytest.raises(ValueError):
        g.kl_top(pa, {})


def _run(prompts):
    return {"meta": {}, "prompts": prompts}


def _prompt(pid, tokens, tops):
    return {"id": pid, "tokens": tokens, "top": tops}


def test_compare_stops_after_first_divergence_inclusive():
    t_same = _lp({"x": 0.8, "y": 0.2})
    t_flip_a = _lp({"x": 0.51, "y": 0.49})
    t_flip_b = _lp({"y": 0.51, "x": 0.49})
    a = _run([_prompt("p", ["x", "x", "x", "x"], [t_same, t_flip_a, t_same, t_same])])
    b = _run([_prompt("p", ["x", "y", "z", "z"], [t_same, t_flip_b, t_same, t_same])])
    c = g.compare_runs(a, b)
    assert c["compared"] == 2  # position 0, then the divergent position 1, nothing after
    assert c["divergences"] == 1
    assert c["per_prompt"][0]["diverged_at"] == 1
    assert c["top1_agree"] == pytest.approx(0.5)
    assert c["kl_mean"] > 0


def test_compare_identical_runs():
    t = _lp({"x": 0.8, "y": 0.2})
    a = _run([_prompt("p", ["x"] * 5, [t] * 5), _prompt("q", ["y"] * 3, [t] * 3)])
    c = g.compare_runs(a, json.loads(json.dumps(a)))
    assert c["compared"] == 8
    assert c["divergences"] == 0
    assert c["kl_mean"] == pytest.approx(0.0, abs=1e-12)
    assert c["top1_agree"] == 1.0


def test_compare_prompt_absent_from_b():
    t = _lp({"x": 1.0})
    a = _run([_prompt("p", ["x"], [t]), _prompt("only-a", ["x"], [t])])
    b = _run([_prompt("p", ["x"], [t])])
    c = g.compare_runs(a, b)
    assert c["compared"] == 1
    assert any(p.get("note") == "absent from b" for p in c["per_prompt"])


def _cmp(n, kl):
    return {"compared": n, "kl_mean": kl}


def test_gate_pass_fail_inconclusive():
    floor = _cmp(500, 1e-4)
    assert g.gate_verdict(floor, _cmp(500, 2.9e-4), 3.0, 300, 1e-5)["verdict"] == "PASS"
    assert g.gate_verdict(floor, _cmp(500, 3.1e-4), 3.0, 300, 1e-5)["verdict"] == "FAIL"
    assert g.gate_verdict(floor, _cmp(100, 1e-6), 3.0, 300, 1e-5)["verdict"] == "INCONCLUSIVE"
    assert g.gate_verdict(_cmp(100, 1e-4), _cmp(500, 1e-6), 3.0, 300, 1e-5)["verdict"] == "INCONCLUSIVE"


def test_gate_abs_floor_protects_bitwise_identical_floor():
    # A floor of exactly 0 (bitwise-identical reruns) would make any non-zero
    # candidate fail; the absolute floor bounds it from below.
    v = g.gate_verdict(_cmp(500, 0.0), _cmp(500, 2e-5), 3.0, 300, 1e-5)
    assert v["verdict"] == "PASS"
    v = g.gate_verdict(_cmp(500, 0.0), _cmp(500, 4e-5), 3.0, 300, 1e-5)
    assert v["verdict"] == "FAIL"


def test_gate_cli_exit_codes(tmp_path):
    t1 = _lp({"x": 0.8, "y": 0.2})
    t2 = _lp({"x": 0.79, "y": 0.21})
    t3 = _lp({"x": 0.55, "y": 0.45})
    base = _run([_prompt(f"p{i}", ["x"] * 50, [t1] * 50) for i in range(8)])
    rerun = _run([_prompt(f"p{i}", ["x"] * 50, [t2] * 50) for i in range(8)])
    bad = _run([_prompt(f"p{i}", ["x"] * 50, [t3] * 50) for i in range(8)])
    paths = {}
    for name, obj in (("base", base), ("rerun", rerun), ("bad", bad)):
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(obj), encoding="utf-8")
    ok = g.main(["gate", "--floor", str(paths["base"]), str(paths["rerun"]),
                 "--cand", str(paths["base"]), str(paths["rerun"])])
    assert ok == 0
    out = tmp_path / "v.json"
    ko = g.main(["gate", "--floor", str(paths["base"]), str(paths["rerun"]),
                 "--cand", str(paths["base"]), str(paths["bad"]), "--out", str(out)])
    assert ko == 1
    assert json.loads(out.read_text(encoding="utf-8"))["verdict"]["verdict"] == "FAIL"
    few = g.main(["gate", "--floor", str(paths["base"]), str(paths["rerun"]),
                  "--cand", str(paths["base"]), str(paths["rerun"]), "--min-positions", "1000"])
    assert few == 2
    missing = g.main(["gate", "--floor", str(tmp_path / "nope.json"), str(paths["rerun"]),
                      "--cand", str(paths["base"]), str(paths["rerun"])])
    assert missing == 3


def test_condition_mismatch_makes_gate_inconclusive(tmp_path):
    t1 = _lp({"x": 0.8, "y": 0.2})
    t2 = _lp({"x": 0.79, "y": 0.21})

    def run(top, conc):
        return {"meta": {"concurrency": conc, "max_tokens": 50, "top": 20, "thinking": False},
                "prompts": [_prompt(f"p{i}", ["x"] * 50, [top] * 50) for i in range(8)]}

    files = {"b1": run(t1, 1), "b2": run(t2, 1), "c8": run(t2, 8)}
    for k, v in files.items():
        (tmp_path / f"{k}.json").write_text(json.dumps(v), encoding="utf-8")
    p = {k: str(tmp_path / f"{k}.json") for k in files}
    out = tmp_path / "v.json"
    rc = g.main(["gate", "--floor", p["b1"], p["b2"], "--cand", p["b1"], p["c8"], "--out", str(out)])
    assert rc == 2
    v = json.loads(out.read_text(encoding="utf-8"))["verdict"]
    assert v["verdict"] == "INCONCLUSIVE" and "concurrency" in v["reason"]
    rc = g.main(["gate", "--floor", p["b1"], p["b2"], "--cand", p["b1"], p["c8"], "--allow-mismatch"])
    assert rc == 0


def test_prompt_text_mismatch_is_counted_and_blocks_the_verdict():
    t = _lp({"x": 0.8, "y": 0.2})
    a = _run([dict(_prompt("p", ["x"] * 3, [t] * 3), prompt_sha="aaa")])
    b = _run([dict(_prompt("p", ["x"] * 3, [t] * 3), prompt_sha="bbb")])
    c = g.compare_runs(a, b)
    assert c["prompt_mismatch"] == 1
    same = g.compare_runs(a, a)
    assert same["prompt_mismatch"] == 0
    v = g.gate_verdict(dict(same, compared=500), dict(c, compared=500), 3.0, 300, 1e-5)
    assert v["verdict"] == "INCONCLUSIVE" and "prompt" in v["reason"]


def test_condition_mismatches_lists_differing_keys():
    m = [{"concurrency": 1, "top": 20}, {"concurrency": 8, "top": 20}]
    out = g.condition_mismatches(m)
    assert len(out) == 1 and out[0].startswith("concurrency")
    assert g.condition_mismatches([{"concurrency": 1}, {"concurrency": 1}]) == []


def test_read_key_from_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("KL_GATE_TEST_KEY", raising=False)
    f = tmp_path / ".env"
    f.write_text("OTHER=1\nKL_GATE_TEST_KEY=\"abc\"\n", encoding="utf-8")
    assert g._read_key("KL_GATE_TEST_KEY", str(f)) == "abc"
    monkeypatch.setenv("KL_GATE_TEST_KEY", "from-env")
    assert g._read_key("KL_GATE_TEST_KEY", str(f)) == "from-env"
    assert g._read_key(None, None) is None
