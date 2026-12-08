#!/usr/bin/env python3
"""Logit-KL gate for maintenance-window A/Bs (stdlib only).

Question answered: does a candidate build change the model's next-token
distribution more than the engine's own run-to-run noise does?

Before this tool, a window A/B could only compare greedy text. On 2026-11-09
(MTP k=3), spec-on and spec-off text diverged at char 81 (similarity 0.94), and
nothing stronger could be said. This gate compares logits against a noise floor
measured on the same build.

Method: taken from uraniumchonk/llm-engine-qwen-optimization,
`skills/measurement/references/validation.md` (Apache-2.0). This file is our own
implementation of that method; no code was copied.

  gen   greedy chat generation, top-K (default 20) logprobs on every generated
        token -- the DECODE path, the one a decode-batch kernel or a spec-dec
        verify changes. Teacher-forced prompt logprobs would exercise only the
        prefill path.
  cmp   two runs of the same prompts, compared token by token up to AND
        including the first generated token that differs. After a divergence
        the two contexts differ, so later positions are not comparable.
        Per position: KL(P_a || P_b) over a's top-K tokens, both sides
        renormalised on that set. A token absent from b's top-K gets b's K-th
        logprob, which bounds it from above, so such positions understate the
        KL. Their share is reported as `missing_frac`.
  gate  verdict on a candidate pair (baseline vs candidate) against a floor pair
        (baseline vs baseline rerun, the same build). PASS if the candidate's
        mean KL is <= factor x the floor's; FAIL above that; INCONCLUSIVE if
        either pair compared too few positions.

Default factor 3.0: in the source's table (validation.md, 0.33 production code),
the adopted patches sit 2.4-2.7x their one-extra-request floor. This is a
starting convention, not a measured threshold for our host.

Measured on our prod, 2026-11-28 ~16:35-16:45Z (Swift-1.5-27B, v0.34.0
fsadmit overlay, NVFP4 KV, 8 built-in prompts x 128 tokens, 842 positions,
live traffic at 4 running):
  serial vs serial (same build)        KL 7.1e-5 / 7.9e-5 / 8.4e-5, 0 divergences
  serial vs 8-in-flight (same build)   KL 5.7e-4 / 6.0e-4, 2-3 divergences
  8-in-flight vs 8-in-flight           KL 5.3e-4, 3 divergences
So batch composition alone moves the mean KL about 8x: the floor pair and the
candidate pair MUST be generated at the same `--concurrency` (the gate returns
INCONCLUSIVE otherwise), and the background traffic is part of the noise.
The source's floor (same build + 1 concurrent request) was 1.72e-4.
Note: a trailing space on the prompt is not a perturbation, because the chat
template trims message content (measured: identical tokens, KL at the floor).

This is a RELATIVE check between two builds of the same model. It is not an
absolute KLD against a higher-precision reference model.

Usage (window A/B; the key is read from the environment or an env file, never printed):
  python logit_kl_gate.py gen --base http://127.0.0.1:5002/v1 --model swift-1.5-27b \
      --key-env VLLM_API_KEY_MEDIUM --env-file myia_vllm/.env --out base1.json
  python logit_kl_gate.py gen ... --out base2.json          # same build: the floor
  python logit_kl_gate.py gen ... --out cand.json           # candidate build
  python logit_kl_gate.py gate --floor base1.json base2.json --cand base1.json cand.json

Exit codes (gate): 0 PASS, 1 FAIL, 2 INCONCLUSIVE, 3 usage or I/O error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

#: Floor applied to non-finite logprobs (a masked token can come back as -inf).
LOGPROB_FLOOR = -1.0e4

#: Built-in prompts: short, mixed language and genre, deterministic. A window
#: A/B should pass the same list to both sides (`--prompts` or these defaults).
DEFAULT_PROMPTS = [
    {"id": "fr-explain", "prompt": "Explique en cinq phrases pourquoi le ciel est bleu."},
    {"id": "en-story", "prompt": "Write a short paragraph about a lighthouse keeper who finds a letter."},
    {"id": "code-py", "prompt": "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring."},
    {"id": "math", "prompt": "A train leaves at 9:40 and arrives at 13:05. How long is the trip? Show the steps."},
    {"id": "list", "prompt": "List ten countries of Europe with their capitals, one per line."},
    {"id": "code-rust", "prompt": "Write a Rust function that checks whether a string is a palindrome, ignoring case."},
    {"id": "fr-summary", "prompt": "Résume en quatre phrases le principe du chiffrement à clé publique."},
    {"id": "json", "prompt": "Return a JSON object describing a book with title, author, year and three tags."},
]


# ----------------------------------------------------------------------------- math

def _finite(x: float) -> float:
    return x if math.isfinite(x) else LOGPROB_FLOOR


def _logsumexp(xs: list[float]) -> float:
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def kl_top(pa: dict[str, float], pb: dict[str, float]) -> tuple[float, int]:
    """KL(P_a || P_b) over a's top-K tokens, both renormalised on that set.

    Returns (kl, missing): `missing` counts the tokens of a's set absent from
    b's top-K. Each one gets b's K-th (smallest) logprob, an upper bound on its
    true value, so a position with missing tokens understates the KL.
    """
    if not pa:
        raise ValueError("empty top-K on side a")
    if not pb:
        raise ValueError("empty top-K on side b")
    keys = list(pa)
    floor_b = min(_finite(v) for v in pb.values())
    la = [_finite(pa[k]) for k in keys]
    lb = [_finite(pb[k]) if k in pb else floor_b for k in keys]
    missing = sum(1 for k in keys if k not in pb)
    za, zb = _logsumexp(la), _logsumexp(lb)
    kl = sum(math.exp(x - za) * ((x - za) - (y - zb)) for x, y in zip(la, lb))
    return max(kl, 0.0), missing  # clamp the -1e-17 rounding residue


def _argmax(d: dict[str, float]) -> str:
    return max(d, key=lambda k: _finite(d[k]))


def _quantile(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    i = min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))
    return s[i]


def compare_runs(a: dict, b: dict) -> dict:
    """Token-by-token comparison of two `gen` outputs (see module docstring)."""
    pb_by_id = {p["id"]: p for p in b["prompts"]}
    kls: list[float] = []
    top1 = missing = slots = prompt_mismatch = 0
    per_prompt = []
    for pa in a["prompts"]:
        pbp = pb_by_id.get(pa["id"])
        if pbp is None:
            per_prompt.append({"id": pa["id"], "compared": 0, "note": "absent from b"})
            continue
        if pa.get("prompt_sha") and pbp.get("prompt_sha") and pa["prompt_sha"] != pbp["prompt_sha"]:
            prompt_mismatch += 1  # same id, different text: not an A/B of builds
        n = min(len(pa["tokens"]), len(pbp["tokens"]))
        compared, diverged_at = 0, None
        for i in range(n):
            kl, miss = kl_top(pa["top"][i], pbp["top"][i])
            kls.append(kl)
            missing += miss
            slots += len(pa["top"][i])
            top1 += _argmax(pa["top"][i]) == _argmax(pbp["top"][i])
            compared += 1
            if pa["tokens"][i] != pbp["tokens"][i]:
                diverged_at = i  # this position counts, the next ones do not
                break
        per_prompt.append({"id": pa["id"], "compared": compared, "diverged_at": diverged_at,
                           "len_a": len(pa["tokens"]), "len_b": len(pbp["tokens"])})
    n = len(kls)
    return {
        "compared": n,
        "prompts": len(per_prompt),
        "divergences": sum(1 for p in per_prompt if p.get("diverged_at") is not None),
        "top1_agree": (top1 / n) if n else float("nan"),
        "kl_mean": (sum(kls) / n) if n else float("nan"),
        "kl_p50": _quantile(kls, 0.50),
        "kl_p99": _quantile(kls, 0.99),
        "kl_max": max(kls) if kls else float("nan"),
        "missing_frac": (missing / slots) if slots else float("nan"),
        "prompt_mismatch": prompt_mismatch,
        "per_prompt": per_prompt,
    }


#: Run conditions that must match across the four files of a gate. Concurrency
#: is the one that bites: on 2026-11-28, on prod, the same build gave a mean KL
#: of 7.1e-5 between two serial runs and 5.3e-4 to 6.0e-4 between serial and
#: 8-in-flight runs (about 8x), because batch composition changes the kernels'
#: numerics.
CONDITION_KEYS = ("concurrency", "max_tokens", "top", "thinking")


def condition_mismatches(metas: list[dict]) -> list[str]:
    """Condition keys whose value differs across the given `gen` metas."""
    out = []
    for k in CONDITION_KEYS:
        vals = {json.dumps(m.get(k)) for m in metas}
        if len(vals) > 1:
            out.append(f"{k}: {sorted(vals)}")
    return out


def gate_verdict(floor: dict, cand: dict, factor: float, min_positions: int,
                 abs_floor: float, mismatches: list[str] | None = None) -> dict:
    """PASS / FAIL / INCONCLUSIVE from two `compare_runs` results.

    `mismatches`: run conditions that differ across the files (see
    CONDITION_KEYS) or prompts whose text differs; any entry makes the verdict
    INCONCLUSIVE, because the floor no longer measures the candidate's noise.
    """
    mismatches = list(mismatches or [])
    for name, c in (("floor", floor), ("candidate", cand)):
        if c.get("prompt_mismatch"):
            mismatches.append(f"{name} pair: {c['prompt_mismatch']} prompt(s) with different text")
    ref = max(floor["kl_mean"], abs_floor)
    limit = factor * ref
    if mismatches:
        verdict = "INCONCLUSIVE"
        reason = "run conditions differ: " + "; ".join(mismatches)
    elif floor["compared"] < min_positions or cand["compared"] < min_positions:
        verdict = "INCONCLUSIVE"
        reason = (f"compared positions below {min_positions} "
                  f"(floor {floor['compared']}, candidate {cand['compared']})")
    elif cand["kl_mean"] <= limit:
        verdict = "PASS"
        reason = f"candidate KL {cand['kl_mean']:.3e} <= {factor} x floor {ref:.3e}"
    else:
        verdict = "FAIL"
        reason = f"candidate KL {cand['kl_mean']:.3e} > {factor} x floor {ref:.3e}"
    ratio = cand["kl_mean"] / ref if ref > 0 else float("inf")
    return {"verdict": verdict, "reason": reason, "factor": factor, "limit": limit,
            "ratio_to_floor": ratio, "abs_floor": abs_floor, "min_positions": min_positions}


# ----------------------------------------------------------------------------- I/O

def _read_key(key_env: str | None, env_file: str | None) -> str | None:
    if not key_env:
        return None
    val = os.environ.get(key_env)
    if val:
        return val
    if env_file:
        for line in Path(env_file).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith(f"{key_env}="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise ValueError(f"key variable {key_env} not found in the environment or {env_file}")


def _post(url: str, body: dict, key: str | None, timeout: float) -> dict:
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _load_prompts(path: str | None) -> list[dict]:
    if not path:
        return list(DEFAULT_PROMPTS)
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            out.append({"id": str(item["id"]), "prompt": item["prompt"]})
    return out


def _one(args, key: str | None, p: dict) -> dict:
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": p["prompt"]}],
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "seed": 0,
        "logprobs": True,
        "top_logprobs": args.top,
        # token ids as keys: two ids that decode to the same string stay distinct
        "return_tokens_as_token_ids": True,
        "chat_template_kwargs": {"enable_thinking": bool(args.thinking)},
    }
    t0 = time.time()
    r = _post(args.base.rstrip("/") + "/chat/completions", body, key, args.timeout)
    ch = r["choices"][0]
    content = (ch.get("logprobs") or {}).get("content") or []
    tokens = [c["token"] for c in content]
    top = [{t["token"]: t["logprob"] for t in (c.get("top_logprobs") or [])} for c in content]
    empty = sum(1 for t in top if not t)
    if empty or not content:
        raise ValueError(f"prompt {p['id']}: {empty} of {len(content)} positions without top "
                         "logprobs (no logprobs returned, or server --max-logprobs below --top?)")
    return {"id": p["id"],
            "prompt_sha": hashlib.sha256(p["prompt"].encode("utf-8")).hexdigest()[:12],
            "tokens": tokens, "top": top,
            "finish_reason": ch.get("finish_reason"),
            "completion_tokens": (r.get("usage") or {}).get("completion_tokens"),
            "elapsed_s": round(time.time() - t0, 2)}


def cmd_gen(args) -> int:
    key = _read_key(args.key_env, args.env_file)
    prompts = _load_prompts(args.prompts)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        results = list(ex.map(lambda p: _one(args, key, p), prompts))
    out = {"meta": {"base": args.base, "model": args.model, "max_tokens": args.max_tokens,
                    "top": args.top, "thinking": bool(args.thinking),
                    "concurrency": args.concurrency, "started": started,
                    "label": args.label},
           "prompts": results}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    tot = sum(len(r["tokens"]) for r in results)
    print(json.dumps({"out": args.out, "prompts": len(results), "tokens": tot,
                      "elapsed_s": [r["elapsed_s"] for r in results]}))
    return 0


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _summary(c: dict) -> dict:
    return {k: v for k, v in c.items() if k != "per_prompt"}


def cmd_cmp(args) -> int:
    c = compare_runs(_load(args.a), _load(args.b))
    print(json.dumps(c if args.full else _summary(c), indent=1))
    return 0


def cmd_gate(args) -> int:
    runs = {p: _load(p) for p in (*args.floor, *args.cand)}
    floor = compare_runs(runs[args.floor[0]], runs[args.floor[1]])
    cand = compare_runs(runs[args.cand[0]], runs[args.cand[1]])
    mismatches = [] if args.allow_mismatch else condition_mismatches(
        [r.get("meta", {}) for r in runs.values()])
    if args.allow_mismatch:
        floor["prompt_mismatch"] = cand["prompt_mismatch"] = 0
    v = gate_verdict(floor, cand, args.factor, args.min_positions, args.abs_floor, mismatches)
    report = {"verdict": v, "floor": _summary(floor), "candidate": _summary(cand),
              "files": {"floor": args.floor, "candidate": args.cand},
              "conditions": {k: runs[args.cand[1]].get("meta", {}).get(k) for k in CONDITION_KEYS}}
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}[v["verdict"]]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen", help="greedy generation with top-K logprobs (decode path)")
    g.add_argument("--base", required=True, help="OpenAI base URL, e.g. http://127.0.0.1:5002/v1")
    g.add_argument("--model", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--prompts", help="JSONL with {id, prompt}; default: the built-in list")
    g.add_argument("--max-tokens", type=int, default=128)
    g.add_argument("--top", type=int, default=20, help="top-K logprobs (server --max-logprobs caps it)")
    g.add_argument("--thinking", action="store_true", help="enable_thinking=true (default false)")
    g.add_argument("--concurrency", type=int, default=1,
                   help="prompts in flight at once; batch composition is part of the noise")
    g.add_argument("--key-env", help="name of the variable that holds the API key")
    g.add_argument("--env-file", help="KEY=VALUE file read when --key-env is not set in the environment")
    g.add_argument("--timeout", type=float, default=300.0)
    g.add_argument("--label", default="")
    g.set_defaults(func=cmd_gen)

    c = sub.add_parser("cmp", help="compare two gen outputs")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--full", action="store_true", help="include the per-prompt table")
    c.set_defaults(func=cmd_cmp)

    t = sub.add_parser("gate", help="candidate pair against a same-build floor pair")
    t.add_argument("--floor", nargs=2, required=True, metavar=("BASE1", "BASE2"))
    t.add_argument("--cand", nargs=2, required=True, metavar=("BASE1", "CAND"))
    t.add_argument("--factor", type=float, default=3.0)
    t.add_argument("--min-positions", type=int, default=300)
    t.add_argument("--abs-floor", type=float, default=1e-5,
                   help="lower bound on the floor, so a bitwise-identical floor (KL 0) does not "
                        "make every candidate fail")
    t.add_argument("--allow-mismatch", action="store_true",
                   help="give a verdict even if run conditions or prompt texts differ across files")
    t.add_argument("--out", help="write the verdict JSON here")
    t.set_defaults(func=cmd_gate)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (OSError, urllib.error.URLError, json.JSONDecodeError, KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
