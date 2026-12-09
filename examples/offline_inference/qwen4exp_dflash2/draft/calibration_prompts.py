# SPDX-License-Identifier: Apache-2.0
"""Sample calibration prompts from public dataset revisions."""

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
    p.add_argument("--dataset", choices=SOURCES, default="gsm8k_train")
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--raw-dir", type=Path, help="Use an existing local source mirror")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    repo, revision, directory, filename = SOURCES[args.dataset]
    if args.raw_dir:
        path = args.raw_dir / directory / filename
    else:
        from huggingface_hub import hf_hub_download

        path = Path(
            hf_hub_download(repo, filename, revision=revision, repo_type="dataset")
        )
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        columns = (
            ["question"] if args.dataset == "gsm8k_train" else ["instruction", "input"]
        )
        rows = pq.read_table(path, columns=columns).to_pylist()
    else:
        rows = json.loads(path.read_text())

    if not 1 <= args.count <= len(rows):
        p.error(f"--count must be between 1 and {len(rows)}")
    selected = random.Random(args.seed).sample(rows, args.count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        for i, row in enumerate(selected):
            if args.dataset == "gsm8k_train":
                prompt = row["question"]
            else:
                prompt = row["instruction"]
                if row.get("input"):
                    prompt += "\n\n" + row["input"]
            f.write(
                json.dumps(
                    {"id": i, "source": repo, "prompt": prompt},
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(
        len(selected), hashlib.sha256(args.output.read_bytes()).hexdigest(), args.output
    )


if __name__ == "__main__":
    main()
