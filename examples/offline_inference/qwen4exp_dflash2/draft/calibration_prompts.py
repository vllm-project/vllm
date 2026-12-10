# SPDX-License-Identifier: Apache-2.0
"""Reconstruct the original 440 calibration prompts from their published revisions."""

import argparse
import hashlib
import json
import random
from pathlib import Path

# The files also work from an offline mirror laid out as raw_dir/local_dir/file.
SOURCES = {
    "alpaca": (
        "tatsu-lab/alpaca",
        "dce01c9b08f87459cf36a430d809084718273017",
        "tatsu-lab_alpaca",
        "data/train-00000-of-00001-a09b74b3ef9c3b56.parquet",
    ),
    "codealpaca": (
        "sahil2801/CodeAlpaca-20k",
        "152bb5e9a29651266b018106053980070a0521a1",
        "sahil2801_CodeAlpaca-20k",
        "code_alpaca_20k.json",
    ),
    "alpaca_zh": (
        "shibing624/alpaca-zh",
        "f39db019a94f8dbea48ab30d2bdc090703284559",
        "shibing624_alpaca-zh",
        "alpaca_gpt4_data_zh.json",
    ),
    "gsm8k_train": (
        "openai/gsm8k",
        "740312add88f781978c0658806c59bc2815b9866",
        "gsm8k",
        "main/train-00000-of-00001.parquet",
    ),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", type=Path, help="Use an existing local source mirror")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    import pyarrow.parquet as pq

    paths = {}
    for name, (repo, revision, directory, filename) in SOURCES.items():
        if args.raw_dir:
            paths[name] = args.raw_dir / directory / filename
        else:
            from huggingface_hub import hf_hub_download

            paths[name] = Path(
                hf_hub_download(
                    repo_id=repo,
                    revision=revision,
                    filename=filename,
                    repo_type="dataset",
                )
            )
    rng = random.Random(7)
    items = []
    for name, count in (
        ("alpaca", 160),
        ("codealpaca", 120),
        ("alpaca_zh", 80),
        ("gsm8k_train", 80),
    ):
        path = paths[name]
        if name == "gsm8k_train":
            questions = pq.read_table(path, columns=["question"])[
                "question"
            ].to_pylist()
            instruction = (
                "\nPlease reason step by step, and put your final answer "
                "within \\boxed{}."
            )
            prompts = [q + instruction for q in questions]
        else:
            corpus = (
                pq.read_table(path, columns=["instruction", "input"]).to_pylist()
                if name == "alpaca"
                else json.loads(path.read_text())
            )
            prompts = [
                r["instruction"] + ("\n\n" + r["input"] if r.get("input") else "")
                for r in corpus
            ]
        items.extend((name, prompt) for prompt in rng.sample(prompts, count))
    rng.shuffle(items)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        for i, (category, prompt) in enumerate(items):
            f.write(
                json.dumps(
                    {"id": i, "category": category, "prompt": prompt},
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(len(items), hashlib.sha256(args.output.read_bytes()).hexdigest(), args.output)


if __name__ == "__main__":
    main()
