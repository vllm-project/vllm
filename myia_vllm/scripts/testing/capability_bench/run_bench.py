#!/usr/bin/env python3
"""Paired capability harness: run the 4 benches against one server.

Per-item JSONL: id, bench, model, ok, finish_reason, prompt_tokens,
completion_tokens, latency_s, response (raw, truncated to 4000 chars).
Resumable: an item id already present in the output file is skipped.

Usage (from capability_bench/), one side = one server:
  python -I run_bench.py --bench mmlu_pro --side reference \
      --base-url http://localhost:5002/v1 --model <served-name> \
      --api-key-env VLLM_API_KEY_MEDIUM --env-file myia_vllm/.env
  python -I run_bench.py --bench lcb --side candidate \
      --base-url http://localhost:5023/v1 --model <served-name>
"""
import argparse
import concurrent.futures
import importlib.util
import json
import os
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(
    os.environ.get("CAPABILITY_BENCH_ROOT")
    or Path(__file__).resolve().parent
)
ITEMS = ROOT / "items"

# ---- load the EXISTING IFEval verifier (reuse, don't rewrite) ----
def _load_ifeval_checker():
    # resolved from this file, not from CAPABILITY_BENCH_ROOT: the items root is a scratch
    # directory outside the repo (e.g. .tmp/inkling_bench), the checker always ships with us
    path = Path(__file__).resolve().parents[3] / "qwen3_benchmark" / "benchmarks" / "lmms_quality.py"
    spec = importlib.util.spec_from_file_location("lmms_quality", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.check_ifeval_instruction

check_ifeval_instruction = _load_ifeval_checker()

from openai import OpenAI  # noqa: E402


# ---------- shared helpers ----------
_print_lock = threading.Lock()


def log(msg):
    with _print_lock:
        print(msg, flush=True)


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


def num_requests_waiting(base_url):
    """Read num_requests_waiting from /metrics; None if unreadable."""
    try:
        url = base_url.replace("/v1", "").rstrip("/") + "/metrics"
        with urllib.request.urlopen(url, timeout=5) as resp:
            txt = resp.read().decode("utf-8", "replace")
        m = re.search(r"num_requests_waiting\{[^}]*\}\s+([0-9.]+)", txt)
        if m:
            return float(m.group(1))
        m = re.search(r"num_requests_waiting\s+([0-9.]+)", txt)
        if m:
            return float(m.group(1))
        m = re.search(r"vllm:num_requests_waiting\{[^}]*\}\s+([0-9.]+)", txt)
        if m:
            return float(m.group(1))
    except Exception:
        return None
    return None


# ---------- response extraction ----------
def extract_letter(text):
    """Extract an A-J answer letter from a model response."""
    if not text:
        return None
    # common "final answer" patterns
    pats = [
        r"answer\s*(?:is|:)?\s*\(?([A-J])\b",
        r"\\boxed\{\(?([A-J])\)?\}",
        r"\*\*\(?([A-J])\)?\*\*",
        r"^\s*\(?([A-J])\)?\s*$",
    ]
    for p in pats:
        m = re.findall(p, text, re.IGNORECASE | re.MULTILINE)
        if m:
            return m[-1].upper()
    # fallback: last standalone A-J
    m = re.findall(r"\b([A-J])\b", text)
    return m[-1].upper() if m else None


def build_mmlu_prompt(item):
    letters = "ABCDEFGHIJ"
    lines = [item["question"], ""]
    for i, opt in enumerate(item["options"]):
        lines.append(f"{letters[i]}. {opt}")
    lines.append("")
    lines.append('Respond with only the letter of the correct option, then "Answer: X".')
    return "\n".join(lines)


# ---------- per-item workers ----------
def call_chat(client, model, messages, max_tokens, extra=None):
    """One chat completion. Returns (message, finish_reason, usage)."""
    kwargs = dict(model=model, messages=messages, max_tokens=max_tokens, timeout=600)
    if extra:
        kwargs.update(extra)
    r = client.chat.completions.create(**kwargs)
    c = r.choices[0]
    return c.message, c.finish_reason, r.usage


def run_mmlu_pro(client, model, item, max_tokens):
    t0 = time.time()
    rec = base_record(item, model)
    try:
        prompt = build_mmlu_prompt(item)
        msg, fr, usage = call_chat(client, model, [{"role": "user", "content": prompt}], max_tokens)
        text = (msg.content or "")
        reasoning = getattr(msg, "reasoning", None) or ""
        rec["finish_reason"] = fr
        rec["response"] = ((reasoning + "\n" + text) if reasoning else text)[:4000]
        rec["prompt_tokens"] = usage.prompt_tokens if usage else None
        rec["completion_tokens"] = usage.completion_tokens if usage else None
        pred = extract_letter(text)
        rec["predicted"] = pred
        rec["ok"] = (fr != "length") and (pred == item["answer"])
    except Exception as e:
        rec["error"] = str(e)[:300]
        rec["ok"] = False
    rec["latency_s"] = round(time.time() - t0, 2)
    return rec


def run_ifeval(client, model, item, max_tokens):
    t0 = time.time()
    rec = base_record(item, model)
    try:
        msg, fr, usage = call_chat(client, model, [{"role": "user", "content": item["prompt"]}], max_tokens)
        text = msg.content or ""
        reasoning = getattr(msg, "reasoning", None) or ""
        rec["finish_reason"] = fr
        rec["response"] = ((reasoning + "\n" + text) if reasoning else text)[:4000]
        rec["prompt_tokens"] = usage.prompt_tokens if usage else None
        rec["completion_tokens"] = usage.completion_tokens if usage else None
        checks = [
            check_ifeval_instruction(text, iid, kw)
            for iid, kw in zip(item["instruction_id_list"], item["kwargs"])
        ]
        rec["instruction_results"] = checks
        rec["ok"] = (fr != "length") and all(checks) if checks else (fr != "length")
    except Exception as e:
        rec["error"] = str(e)[:300]
        rec["ok"] = False
    rec["latency_s"] = round(time.time() - t0, 2)
    return rec


def extract_code(text):
    """Pull a python code block out of a model response."""
    if not text:
        return ""
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m[-1]
    return text


def run_lcb(client, model, item, max_tokens, sandbox_runner):
    """Generate code, then execute all tests in a no-network container."""
    t0 = time.time()
    rec = base_record(item, model)
    try:
        prompt = item["question_content"]
        if item.get("starter_code"):
            prompt += "\n\nComplete the following code:\n" + item["starter_code"]
        prompt += "\n\nWrite a complete Python 3 solution. Respond with only a python code block."
        msg, fr, usage = call_chat(client, model, [{"role": "user", "content": prompt}], max_tokens)
        text = msg.content or ""
        reasoning = getattr(msg, "reasoning", None) or ""
        rec["finish_reason"] = fr
        rec["response"] = ((reasoning + "\n" + text) if reasoning else text)[:4000]
        rec["prompt_tokens"] = usage.prompt_tokens if usage else None
        rec["completion_tokens"] = usage.completion_tokens if usage else None
        if fr == "length":
            rec["ok"] = False
            rec["sandbox"] = "truncated"
        else:
            code = extract_code(text)
            tests = item["public_test_cases"] + item["private_test_cases"]
            passed, detail = sandbox_runner.run(code, item, tests)
            rec["ok"] = passed
            rec["sandbox"] = detail
    except Exception as e:
        rec["error"] = str(e)[:300]
        rec["ok"] = False
    rec["latency_s"] = round(time.time() - t0, 2)
    return rec


def base_record(item, model):
    return {"id": item["id"], "bench": item["bench"], "model": model,
            "ok": False, "finish_reason": None, "prompt_tokens": None,
            "completion_tokens": None, "latency_s": None, "response": ""}


# ---------- sandbox (LCB) ----------
class DockerSandbox:
    """Execute generated code in a throwaway no-network container."""

    def __init__(self, workdir, image="python:3.12-slim", timeout=30):
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.image = image
        self.timeout = timeout

    def _write_case(self, item, code, tests, case_dir):
        case_dir.mkdir(parents=True, exist_ok=True)
        (case_dir / "solution.py").write_text(code, encoding="utf-8")
        (case_dir / "tests.json").write_text(json.dumps(tests), encoding="utf-8")
        (case_dir / "meta.json").write_text(json.dumps(
            {"func_name": item.get("func_name"), "starter_code": item.get("starter_code", "")}), encoding="utf-8")
        # the in-container runner
        runner = _CONTAINER_RUNNER
        (case_dir / "run_tests.py").write_text(runner, encoding="utf-8")

    def run(self, code, item, tests):
        import subprocess
        import uuid
        cid = uuid.uuid4().hex[:12]
        case_dir = self.workdir / cid
        self._write_case(item, code, tests, case_dir)
        try:
            cmd = [
                "docker", "run", "--rm", "--network", "none",
                "--memory", "1g", "--cpus", "1",
                "-v", f"{case_dir}:/work:ro",
                "-w", "/work",
                self.image, "python", "run_tests.py",
            ]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout * (len(tests) + 2) + 60)
            out = p.stdout.strip()
            try:
                res = json.loads(out.splitlines()[-1]) if out else {"passed": False, "reason": "no-output " + p.stderr[-300:]}
            except Exception:
                res = {"passed": False, "reason": "bad-json", "stdout": out[-300:], "stderr": p.stderr[-300:]}
            return res.get("passed", False), json.dumps(res)[:1500]
        except subprocess.TimeoutExpired:
            return False, "host-timeout"
        except Exception as e:
            return False, f"sandbox-error: {str(e)[:200]}"
        finally:
            # best-effort cleanup (named dir, no rm -rf of anything broad)
            try:
                import shutil
                shutil.rmtree(case_dir, ignore_errors=True)
            except Exception:
                pass


# code that runs INSIDE the container (no network, stdlib only)
_CONTAINER_RUNNER = r'''
import json, subprocess, sys, tempfile, os

def norm(s):
    return (s or "").strip()

def run_stdin(code, inp, timeout):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code); path=f.name
    try:
        p=subprocess.run([sys.executable,path], input=inp, capture_output=True,
                         text=True, timeout=timeout)
        return p.stdout, p.returncode
    except subprocess.TimeoutExpired:
        return None, "timeout"
    finally:
        os.unlink(path)

def run_functional(code, func_name, inp, timeout):
    # inp is already-decoded python object (list/dict/scalar)
    call_target = f"Solution().{func_name}" if "class Solution" in code else func_name
    harness = code + "\n\nimport json as _j\n"
    harness += "_inp = _j.loads(" + json.dumps(json.dumps(inp)) + ")\n"
    harness += "try:\n"
    harness += f"    _r = {call_target}(**_inp) if isinstance(_inp, dict) else ({call_target}(*_inp) if isinstance(_inp, list) else {call_target}(_inp))\n"
    harness += "    print('__RESULT__'+_j.dumps(_r))\n"
    harness += "except Exception as e:\n"
    harness += "    import traceback; print('__ERROR__'+str(e)+' '+traceback.format_exc()[-300:])\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(harness); path=f.name
    try:
        p=subprocess.run([sys.executable,path], capture_output=True, text=True, timeout=timeout)
        for line in p.stdout.splitlines():
            if line.startswith("__RESULT__"):
                return json.loads(line[len("__RESULT__"):]), 0
            if line.startswith("__ERROR__"):
                return line, 1
        return (p.stdout + p.stderr), p.returncode
    except subprocess.TimeoutExpired:
        return None, "timeout"
    except Exception as e:
        return str(e), 1
    finally:
        os.unlink(path)

def main():
    tests=json.load(open("tests.json"))
    meta=json.load(open("meta.json"))
    code=open("solution.py").read()
    func_name=meta.get("func_name")
    passed=0; failed=0; first_fail=None
    for t in tests:
        tt=t.get("testtype")
        inp=t["input"]; exp=t["output"]
        try:
            if tt=="stdin":
                out,rc=run_stdin(code, inp if isinstance(inp,str) else str(inp), 15)
                ok = rc==0 and norm(out)==norm(exp if isinstance(exp,str) else str(exp))
            else:
                args = inp if not isinstance(inp,str) else json.loads(inp)
                res,rc=run_functional(code, func_name, args, 15)
                expv = exp if not isinstance(exp,str) else json.loads(exp)
                ok = rc==0 and res==expv
        except Exception as e:
            ok=False
        if ok: passed+=1
        else:
            failed+=1
            if first_fail is None:
                first_fail={"input":str(inp)[:200],"expected":str(exp)[:200]}
    print(json.dumps({"passed": failed==0, "npass":passed,"nfail":failed,"first_fail":first_fail}))

main()
'''


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=["mmlu_pro", "ifeval", "lcb"])
    ap.add_argument("--side", required=True)  # swift | inkling
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key-env", default="VLLM_API_KEY_MEDIUM")
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "results" / args.side
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.bench}.jsonl"

    items = [json.loads(l) for l in open(ITEMS / f"{args.bench}.jsonl", encoding="utf-8")]
    done = load_done(out_file)
    todo = [it for it in items if it["id"] not in done]
    log(f"[{args.bench}] {len(done)} done, {len(todo)} todo -> {out_file}")

    key = read_api_key(args.env_file, args.api_key_env)
    client = OpenAI(base_url=args.base_url, api_key=key, timeout=600)
    sandbox = DockerSandbox(ROOT / "sandbox") if args.bench == "lcb" else None

    worker = {"mmlu_pro": run_mmlu_pro, "ifeval": run_ifeval}[args.bench] if args.bench != "lcb" else None

    t_start = time.time()
    completed = dict(done)

    def do_one(item):
        # backpressure: pause if the prod queue is backed up (only meaningful on :5002)
        if "5002" in args.base_url:
            for _ in range(60):
                w = num_requests_waiting(args.base_url)
                if w is None or w <= 2:
                    break
                time.sleep(5)
        if args.bench == "lcb":
            return run_lcb(client, args.model, item, args.max_tokens, sandbox)
        return worker(client, args.model, item, args.max_tokens)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(do_one, it): it for it in todo}
        for n, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rec = fut.result()
            completed[rec["id"]] = rec
            with open(out_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if n % 10 == 0 or n == len(todo):
                oks = sum(1 for r in completed.values() if r.get("ok"))
                trunc = sum(1 for r in completed.values() if r.get("finish_reason") == "length")
                log(f"[{args.bench}] {len(completed)}/{len(items)} ok={oks} trunc={trunc} elapsed={time.time()-t_start:.0f}s")

    log(f"[{args.bench}] DONE in {time.time()-t_start:.0f}s -> {out_file}")


if __name__ == "__main__":
    main()
