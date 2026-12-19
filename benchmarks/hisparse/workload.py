# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reconstruct the mixed-length QSA workload from a pinned vLLM corpus."""

import io
import json
import random
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CORPUS_REVISION = "8fd55d77fceec38d4d3367dbfca98f33733f88fc"
LENGTHS = (4096, 8192, 16384, 32768)
QUESTIONS = (
    "Summarize the main design decisions and explain two tradeoffs.",
    "Explain how the implementation behaves under resource pressure.",
    "Describe failure cases and the associated correctness guarantees.",
    "Give a detailed walkthrough of the important implementation paths.",
)


def digest(token_ids):
    return sha256(json.dumps(list(token_ids)).encode()).hexdigest()


def resolve_corpus_revision(revision):
    result = subprocess.run(
        [
            "git",
            "-C",
            str(REPO),
            "rev-parse",
            "--verify",
            "--end-of-options",
            f"{revision}^{{commit}}",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise ValueError(
            f"Corpus commit {revision} is missing. Fetch it in the vLLM checkout "
            "or pass a local commit with --corpus-revision."
        )
    return result.stdout.strip()


def make_workload(tokenizer, revision, multiplier=1):
    archive = subprocess.check_output(
        [
            "git",
            "-C",
            str(REPO),
            "archive",
            "--format=tar",
            revision,
            "--",
            "docs/design",
            "docs/features",
            "docs/usage",
        ]
    )
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        docs = sorted(
            (entry for entry in tar if entry.isfile() and entry.name.endswith(".md")),
            key=lambda entry: Path(entry.name),
        )
        random.Random(7518).shuffle(docs)
        corpus = []
        for entry in docs:
            text = tar.extractfile(entry)
            assert text is not None
            with io.TextIOWrapper(text, encoding="utf-8") as document:
                corpus.extend(
                    tokenizer.encode("\n\n" + document.read(), add_special_tokens=False)
                )
    if len(corpus) < max(LENGTHS):
        raise ValueError("The selected corpus is too short for the 32K input bucket.")

    def suffix(question):
        return tokenizer.encode(
            "\n\nQuestion: " + question + "<|im_end|>\n<|im_start|>assistant\n",
            add_special_tokens=False,
        )

    suffixes = [suffix(question) for question in QUESTIONS]
    warm_suffix = tokenizer.encode(
        "\n\nWhat is the document about?<|im_end|>\n<|im_start|>assistant\n",
        add_special_tokens=False,
    )
    requests, warmups = [], []
    for bucket, length in enumerate(LENGTHS):
        # Each set has two four-way prefix groups and eight independent requests.
        for group in range(10 * multiplier):
            document = bucket * 10 * multiplier + group + 1
            opening = tokenizer.encode(
                "<|im_start|>system\nAnswer based on the supplied engineering notes.\n"
                "<|im_end|>\n<|im_start|>user\n"
                f"Reference document {document:03d}\n\n",
                add_special_tokens=False,
            )
            offset = (document * 10333) % len(corpus)
            end = offset + length - 64 - len(opening)
            prefix = opening + corpus[offset:end] + corpus[: max(0, end - len(corpus))]
            shared = group % 10 < 2
            if shared:
                warmups.append(prefix + warm_suffix)
            for question in range(4 if shared else 1):
                tokens = prefix + suffixes[question if shared else document % 4]
                requests.append(
                    {
                        "name": f"doc-{document:03d}-q{question}",
                        "bucket": length,
                        "prefix_group": document if shared else None,
                        "input_ids": tokens,
                        "prompt_sha256": digest(tokens),
                    }
                )
    random.Random(56070).shuffle(requests)
    return {"requests": requests, "warmups": warmups}
