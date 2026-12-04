#!/usr/bin/env python3
"""Download all benchmark datasets into the untrusted data/ dir.

Run with -I from outside data/. Datasets are written as local parquet/jsonl so
no script later needs network or HF cache access.
"""
import json
import os
import sys
from pathlib import Path

DATA = Path(
    os.environ.get("CAPABILITY_BENCH_DATA")
    or Path(__file__).resolve().parent / "data"
)
DATA.mkdir(parents=True, exist_ok=True)

# Force HF to land inside data/ only
os.environ["HF_HOME"] = str(DATA / "hf_cache")
os.environ["HF_DATASETS_CACHE"] = str(DATA / "hf_cache" / "datasets")
os.environ["HF_HUB_DISABLE_XET"] = "1"  # known trap on this host

from datasets import load_dataset  # noqa: E402


def dump_jsonl(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  wrote {len(rows)} rows -> {path}")


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"

    if which in ("all", "mmlu_pro"):
        print("== MMLU-Pro ==")
        ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        rows = []
        for i, r in enumerate(ds):
            rows.append({
                "idx": i,
                "question_id": r["question_id"],
                "category": r["category"],
                "question": r["question"],
                "options": r["options"],
                "answer": r["answer"],
                "answer_index": r["answer_index"],
                "src": r.get("src"),
            })
        dump_jsonl(rows, DATA / "mmlu_pro_test.jsonl")

    if which in ("all", "ifeval"):
        print("== IFEval ==")
        ds = load_dataset("google/IFEval", split="train")
        rows = []
        for i, r in enumerate(ds):
            rows.append({
                "idx": i,
                "key": r["key"],
                "prompt": r["prompt"],
                "instruction_id_list": r["instruction_id_list"],
                "kwargs": r["kwargs"],
            })
        dump_jsonl(rows, DATA / "ifeval_train.jsonl")

    if which in ("all", "lcb"):
        print("== LiveCodeBench code_generation_lite ==")
        # version_tag "release_v6" covers up to ~2025-05; default has all.
        ds = load_dataset("livecodebench/code_generation_lite", split="test", version_tag="release_v6", trust_remote_code=True)
        rows = []
        for i, r in enumerate(ds):
            rows.append({
                "idx": i,
                "question_title": r["question_title"],
                "question_content": r["question_content"],
                "platform": r["platform"],
                "question_id": r["question_id"],
                "contest_id": r["contest_id"],
                "contest_date": r["contest_date"],
                "difficulty": r["difficulty"],
                "starter_code": r.get("starter_code", ""),
                "public_test_cases": r["public_test_cases"],
                "private_test_cases": r["private_test_cases"],
                "metadata": r.get("metadata", ""),
            })
        dump_jsonl(rows, DATA / "lcb_release_v6.jsonl")


if __name__ == "__main__":
    main()
