#!/usr/bin/env python3
"""Tool-calling bench on TWO paths: OpenAI /v1/chat/completions and
Anthropic /v1/messages. 16 scenarios x 2 paths = 32 records.

Score: correct call (name + valid expected JSON args), or justified refusal
when no call is expected ('none'), or 'any' (either acceptable).
"""
import argparse
import concurrent.futures
import json
import os
import time
import urllib.request
from pathlib import Path

ROOT = Path(
    os.environ.get("CAPABILITY_BENCH_ROOT")
    or Path(__file__).resolve().parent
)
ITEMS = ROOT / "items"


def read_api_key(env_file, var):
    if not env_file:
        return os.environ.get(var, "dummy")
    with open(env_file, encoding="utf-8") as f:
        for line in f:
            if line.startswith(var + "="):
                return line.split("=", 1)[1].strip().strip("\r")
    return os.environ.get(var, "dummy")


def load_done(out_file):
    done = {}
    if out_file.exists():
        for line in open(out_file, encoding="utf-8"):
            try:
                r = json.loads(line)
                done[r["id"]] = r
            except Exception:
                pass
    return done


def to_anthropic_tools(openai_tools):
    out = []
    for t in openai_tools:
        f = t["function"]
        out.append({"name": f["name"], "description": f["description"], "input_schema": f["parameters"]})
    return out


def score_call(expect, calls, text):
    """calls = list of {name, args(dict)}. text = plain text response."""
    name_exp = expect["name"]
    if name_exp == "none":
        # justified refusal = no tool call made
        return len(calls) == 0
    if name_exp == "any":
        return True
    # a specific call expected
    for c in calls:
        if c["name"] != name_exp:
            continue
        req = expect.get("required_args", {})
        args = c.get("args", {}) or {}
        ok = True
        for k, v in req.items():
            if k not in args:
                ok = False
                break
            if v.lower() not in str(args[k]).lower():
                ok = False
                break
        if ok:
            return True
    return False


def run_openai(base_url, key, model, item, max_tokens):
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": item["messages"],
        "tools": item["tools"],
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        d = json.load(resp)
    c = d["choices"][0]
    msg = c["message"]
    calls = []
    for tc in (msg.get("tool_calls") or []):
        try:
            args = json.loads(tc["function"]["arguments"])
        except Exception:
            args = {}
        calls.append({"name": tc["function"]["name"], "args": args})
    text = msg.get("content") or ""
    reasoning = msg.get("reasoning") or ""
    raw = json.dumps(msg)[:4000]
    return {
        "finish_reason": c.get("finish_reason"),
        "calls": calls,
        "response": raw,
        "prompt_tokens": d.get("usage", {}).get("prompt_tokens"),
        "completion_tokens": d.get("usage", {}).get("completion_tokens"),
    }


def run_anthropic(base_url, key, model, item, max_tokens):
    url = base_url.rstrip("/").replace("/v1", "") + "/v1/messages"
    body = {
        "model": model,
        "messages": item["messages"],
        "tools": to_anthropic_tools(item["tools"]),
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                          "anthropic-version": "2023-06-01"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        d = json.load(resp)
    calls = []
    text_parts = []
    for blk in d.get("content", []):
        if blk.get("type") == "tool_use":
            calls.append({"name": blk["name"], "args": blk.get("input", {})})
        elif blk.get("type") == "text":
            text_parts.append(blk.get("text", ""))
    stop = d.get("stop_reason")
    return {
        "finish_reason": stop,
        "calls": calls,
        "response": json.dumps(d.get("content", []))[:4000],
        "prompt_tokens": d.get("usage", {}).get("input_tokens"),
        "completion_tokens": d.get("usage", {}).get("output_tokens"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key-env", default="VLLM_API_KEY_MEDIUM")
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "results" / args.side
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "tools.jsonl"

    items = [json.loads(l) for l in open(ITEMS / "tools.jsonl", encoding="utf-8")]
    key = read_api_key(args.env_file, args.api_key_env)
    done = load_done(out_file)

    # build the 32 (item, path) tasks
    tasks = []
    for it in items:
        for path in ("openai", "anthropic"):
            rid = f"{it['id']}::{path}"
            if rid not in done:
                tasks.append((it, path, rid))
    print(f"[tools] {len(done)} done, {len(tasks)} todo -> {out_file}", flush=True)

    def do_one(task):
        it, path, rid = task
        t0 = time.time()
        rec = {"id": rid, "bench": "tools", "path": path, "model": args.model,
               "ok": False, "finish_reason": None, "prompt_tokens": None,
               "completion_tokens": None, "latency_s": None, "response": ""}
        try:
            fn = run_openai if path == "openai" else run_anthropic
            res = fn(args.base_url, key, args.model, it, args.max_tokens)
            rec.update({k: res[k] for k in ("finish_reason", "prompt_tokens", "completion_tokens", "response")})
            rec["calls"] = res["calls"]
            rec["ok"] = score_call(it["expect"], res["calls"], res["response"])
        except Exception as e:
            rec["error"] = str(e)[:300]
        rec["latency_s"] = round(time.time() - t0, 2)
        return rec

    completed = dict(done)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(do_one, t) for t in tasks]
        for n, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rec = fut.result()
            completed[rec["id"]] = rec
            with open(out_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if n % 8 == 0 or n == len(tasks):
                oks = sum(1 for r in completed.values() if r.get("ok"))
                print(f"[tools] {len(completed)} done ok={oks}", flush=True)
    print(f"[tools] DONE -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
