# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Example real 5-shot GSM8K eval plugin over OpenAI `/v1/completions`."""

from __future__ import annotations

import concurrent.futures
import functools
import hashlib
import http.client
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from tools.byog.interfaces import (
    EvalRecordWriter,
    EvalRunner,
    PointResult,
    ServerRunContext,
    WorkloadPoint,
)
from tools.byog.schemas.execution import ErrorKind, ExecutionStatus

GSM8K_STOP = ["Question", "Assistant:", "<|separator|>"]
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class DatasetIntegrityError(ValueError):
    """Raised when a pinned dataset fails SHA256 verification."""


def _require_int(params: dict[str, Any], key: str, default: int, min_val: int) -> int:
    val = params.get(key, default)
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise ValueError(f"'{key}' must be an integer >= {min_val}, got {val!r}.")
    return val


def _require_pos_float(params: dict[str, Any], key: str, default: float) -> float:
    val = params.get(key, default)
    if (
        isinstance(val, bool)
        or not isinstance(val, (int, float))
        or not math.isfinite(val)
        or val <= 0
    ):
        raise ValueError(f"'{key}' must be a finite number > 0, got {val!r}.")
    return float(val)


@functools.lru_cache(maxsize=16)
def _load_jsonl_cached(
    source: str, expected_sha256: str, cache_dir: str, timeout_s: float = 60.0
) -> tuple[dict[str, Any], ...]:
    cached = Path(cache_dir) / f"{expected_sha256}.jsonl" if cache_dir else None
    if cached is not None and cached.is_file():
        raw = cached.read_bytes()
    elif source.startswith(("http://", "https://")):
        with urllib.request.urlopen(source, timeout=timeout_s) as resp:
            raw = resp.read()
    else:
        raw = Path(source).read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_sha256:
        raise DatasetIntegrityError(
            f"SHA256 mismatch for '{source}': expected {expected_sha256}, got {actual}."
        )
    return tuple(
        json.loads(ln) for ln in raw.decode("utf-8").splitlines() if ln.strip()
    )


def _load_jsonl(
    source: str, expected_sha256: str, timeout_s: float = 60.0
) -> list[dict[str, Any]]:
    cache_dir = os.environ.get("BYOG_DATASET_DIR", "")
    return list(_load_jsonl_cached(source, expected_sha256, cache_dir, timeout_s))


def _parse_num(token: str) -> str | None:
    s = token.strip()
    if "\\boxed{" in s:
        s = s.split("\\boxed{", 1)[1]
        if "}" in s:
            s = s.split("}", 1)[0]
    s = s.strip("()[]{}$").rstrip(".,;:!?%").replace(",", "")
    if not s:
        return None
    sign = "-" if s[0] == "-" else ""
    body = s[1:] if s[0] in ("+", "-") else s
    if not body or body == "." or body.count(".") > 1:
        return None
    if not all(ch.isdigit() or ch == "." for ch in body):
        return None
    val = float(sign + body)
    return str(int(val)) if val.is_integer() else f"{val:g}"


def extract_gsm8k_answer(text: str) -> str | None:
    """Extract final numeric answer from GSM8K reference or model response."""
    idx = text.rfind("####")
    if idx != -1:
        # Once `####` is present, parse only the final field; never fall back to
        # earlier numbers in the reasoning trace.
        for tok in text[idx + 4 :].split():
            if (num := _parse_num(tok)) is not None:
                return num
        return None

    low_idx = text.lower().rfind("the answer is")
    if low_idx != -1:
        for tok in text[low_idx + len("the answer is") :].split():
            if (num := _parse_num(tok)) is not None:
                return num

    last: str | None = None
    for tok in text.split():
        if (num := _parse_num(tok)) is not None:
            last = num
    return last


class GSM8KEvalRunner(EvalRunner):
    """5-shot GSM8K evaluator emitting deduplicated per-question JSONL records."""

    def points(self, params: dict[str, Any]) -> list[WorkloadPoint]:
        _require_int(params, "num_questions", 20, 1)
        _require_int(params, "num_shots", 5, 0)
        _require_int(params, "repeats", 1, 1)
        _require_int(params, "max_tokens", 256, 1)
        _require_pos_float(params, "request_timeout_s", 60.0)
        concs = params.get("concurrency", [1])
        if isinstance(concs, int) and not isinstance(concs, bool):
            concs = [concs]
        if (
            not isinstance(concs, list)
            or not concs
            or any(
                isinstance(c, bool) or not isinstance(c, int) or c < 1 for c in concs
            )
        ):
            raise ValueError(
                f"'concurrency' must be a non-empty list of ints >= 1, got {concs!r}."
            )
        return [WorkloadPoint(f"c{c}", {**params, "concurrency": c}) for c in concs]

    def run_point(
        self,
        point: WorkloadPoint,
        ctx: ServerRunContext,
        record_writer: EvalRecordWriter,
    ) -> PointResult:
        p = point.params
        conc = _require_int(p, "concurrency", 1, 1)
        repeats = _require_int(p, "repeats", 1, 1)
        shots = _require_int(p, "num_shots", 5, 0)
        n_q = _require_int(p, "num_questions", 20, 1)
        max_toks = _require_int(p, "max_tokens", 256, 1)
        req_timeout_s = _require_pos_float(p, "request_timeout_s", 60.0)
        temp = float(p.get("temperature", 0.0))

        train_src = str(p["train_source"])
        test_src = str(p["test_source"])
        train_sha = str(p["train_sha256"])
        test_sha = str(p["test_sha256"])
        ds_rev = str(p.get("dataset_revision", "vllm-ci-gsm8k-v1"))
        all_train = _load_jsonl(train_src, train_sha)
        all_test = _load_jsonl(test_src, test_sha)
        if shots > len(all_train):
            raise ValueError(
                f"num_shots={shots} exceeds GSM8K train set size ({len(all_train)})."
            )
        if n_q > len(all_test):
            raise ValueError(
                f"num_questions={n_q} exceeds GSM8K test set size ({len(all_test)})."
            )
        train_rows = all_train[:shots]
        test_rows = all_test[:n_q]
        prefix = "\n\n".join(
            f"Question: {str(r['question']).strip()}\n"
            f"Answer: {str(r['answer']).strip()}"
            for r in train_rows
        )
        deadline = time.monotonic() + max(0.05, float(ctx.timeout_s))
        is_loopback = urllib.parse.urlsplit(ctx.base_url).hostname in _LOOPBACK_HOSTS
        opener = _LOOPBACK_OPENER.open if is_loopback else urllib.request.urlopen
        tasks = [
            (q_idx, rep, row)
            for rep in range(repeats)
            for q_idx, row in enumerate(test_rows)
        ]

        def _eval_one(task: tuple[int, int, dict[str, Any]]) -> dict[str, Any] | None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            q_idx, rep, row = task
            q = str(row["question"])
            ref = extract_gsm8k_answer(str(row["answer"])) or ""
            prompt = f"{prefix}\n\nQuestion: {q.strip()}\nAnswer:"
            body = json.dumps(
                {
                    "model": ctx.model,
                    "prompt": prompt,
                    "temperature": temp,
                    "max_tokens": max_toks,
                    "stop": GSM8K_STOP,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{ctx.base_url}/v1/completions",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            base = {
                "sample_id": f"gsm8k-{q_idx:04d}",
                "repeat": rep,
                "question": q,
                "reference_answer": ref,
                "rendered_input": prompt,
                "timed_out": False,
            }
            t0 = time.monotonic()
            try:
                timeout = min(req_timeout_s, max(0.05, remaining))
                with opener(req, timeout=timeout) as resp:
                    parsed = json.loads(resp.read().decode("utf-8"))
                text = str(parsed["choices"][0]["text"])
                pred = extract_gsm8k_answer(text)
                ok = pred is not None and pred == ref
                return {
                    **base,
                    "model_response": text,
                    "extracted_answer": pred,
                    "score": 1.0 if ok else 0.0,
                    "correct": ok,
                    "error_kind": ErrorKind.NONE,
                    "error_message": None,
                    "latency_s": time.monotonic() - t0,
                }
            except urllib.error.HTTPError as err:
                # 401/403/404/429 (e.g. wrong model name, auth, rate-limit) are infra.
                ek = ErrorKind.MODEL if err.code in (400, 422) else ErrorKind.INFRA
                return {
                    **base,
                    "model_response": "",
                    "extracted_answer": None,
                    "score": None,
                    "correct": None,
                    "error_kind": ek,
                    "error_message": f"HTTP {err.code}: {err.reason}",
                    "latency_s": time.monotonic() - t0,
                }
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                TimeoutError,
                OSError,
            ) as err:
                is_to = isinstance(err, TimeoutError) or (
                    isinstance(err, urllib.error.URLError)
                    and isinstance(err.reason, TimeoutError)
                )
                return {
                    **base,
                    "model_response": "",
                    "extracted_answer": None,
                    "score": None,
                    "correct": None,
                    "error_kind": ErrorKind.INFRA,
                    "error_message": str(err) or type(err).__name__,
                    "latency_s": time.monotonic() - t0,
                    "timed_out": is_to and time.monotonic() >= deadline,
                }
            except (ValueError, KeyError, IndexError, TypeError) as err:
                return {
                    **base,
                    "model_response": "",
                    "extracted_answer": None,
                    "score": None,
                    "correct": None,
                    "error_kind": ErrorKind.MODEL,
                    "error_message": str(err) or type(err).__name__,
                    "latency_s": time.monotonic() - t0,
                }

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, conc)) as pool:
            raw_rows = list(pool.map(_eval_one, tasks))

        rows = [r for r in raw_rows if r is not None]
        timed_out = len(rows) < len(tasks) or any(r["timed_out"] for r in rows)

        completed = correct = invalid = m_err = i_err = 0
        for item in rows:
            ek: ErrorKind = item["error_kind"]
            if ek == ErrorKind.NONE:
                completed += 1
                correct += int(bool(item["correct"]))
                invalid += int(item["extracted_answer"] is None)
            elif ek == ErrorKind.MODEL:
                m_err += 1
            else:
                i_err += 1
            record_writer.write_response(
                dataset_id="gsm8k_test",
                dataset_revision=ds_rev,
                sample_id=item["sample_id"],
                question=item["question"],
                reference_answer=item["reference_answer"],
                rendered_input=item["rendered_input"],
                point_id=point.point_id,
                repeat=item["repeat"],
                concurrency=conc,
                model_response=item["model_response"],
                extracted_answer=item["extracted_answer"],
                score=item["score"],
                correct=item["correct"],
                error_kind=ek,
                error_message=item["error_message"],
                latency_s=item["latency_s"],
            )

        denom = completed + m_err
        if timed_out:
            status = ExecutionStatus.TIMED_OUT
            err_msg: str | None = (
                f"Point deadline reached after {len(rows)}/{len(tasks)} request(s)."
            )
        elif completed > 0 and i_err == 0:
            status = ExecutionStatus.COMPLETED
            err_msg = None
        else:
            status = ExecutionStatus.FAILED
            err_msg = (
                f"{i_err} infra error(s)"
                if i_err
                else f"0/{len(rows)} completed ({m_err} model error(s))"
            )
        return PointResult(
            status=status,
            metrics={
                "accuracy": (correct / denom) if denom else None,
                "invalid_rate": (invalid / completed) if completed else None,
            },
            attempted=len(rows),
            completed=completed,
            scoring_denominator=denom,
            model_errors=m_err,
            infra_errors=i_err,
            error_message=err_msg,
        )
