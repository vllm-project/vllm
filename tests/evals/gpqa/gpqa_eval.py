#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPQA Diamond evaluation for a vLLM chat completions endpoint.

Uses the simple-evals prompt and dataset: 198 graduate-level four-choice
questions, each asked `num_repeats` times with freshly shuffled choices.
The GPQA authors ask that examples not be published online, so this script
never prints or saves question text.
"""

import argparse
import asyncio
import csv
import json
import os
import random
import tempfile
import time

import aiohttp
import numpy as np
import regex as re
import requests
from tqdm.asyncio import tqdm

GPQA_URL = "https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv"

QUERY_TEMPLATE = (
    "Answer the following multiple choice question. The last line of your "
    "response should be of the following format: 'Answer: $LETTER' (without "
    "quotes) where LETTER is one of ABCD. Think step by step before answering."
    "\n\n{Question}\n\nA) {A}\nB) {B}\nC) {C}\nD) {D}"
)

# Answer declarations, most explicit first; models that ignore the requested
# format still often match a later one. The last match of the first pattern
# that matches wins, since models state their final answer last.
_ANSWER_PATTERNS = [
    # "Answer: C", "**Final answer:** (C)", "the answer is C", "Answer: Option D"
    re.compile(r"(?i)\banswers?\b(?:\s+is)?[\s*_:\-–(]*(?:option[\s*_:(]*)?([ABCD])\b"),
    # \boxed{C}, \boxed{\text{C}}, \boxed{\textbf{(C)}}
    re.compile(r"\\boxed\{(?:\\text(?:bf)?\{)?\s*\(?([ABCD])\b"),
    # "The correct option is **(B)**", "Option: C", "choice is D"
    re.compile(r"(?i)\b(?:option|choice)\b(?:\s+is|\s*:)[\s*_(]*([ABCD])\b"),
    # A line holding only the letter: "C", "**C**", "(C).", "C)"
    re.compile(r"(?m)^[\s*_(\[]*([ABCD])[\s*_)\].:]*$"),
    # A bold letter: "**(B)**", "**C**"
    re.compile(r"\*\*\(?([ABCD])\)?\*\*"),
]


def extract_answer(text: str) -> str | None:
    """Return the declared choice letter, or None if there is none."""
    for pattern in _ANSWER_PATTERNS:
        if matches := pattern.findall(text):
            return matches[-1]
    return None


def load_gpqa_questions() -> list[dict[str, str]]:
    """Download (once) and parse the GPQA Diamond CSV."""
    path = os.path.join(tempfile.gettempdir(), "gpqa_diamond.csv")
    if not os.path.exists(path):
        response = requests.get(GPQA_URL, timeout=60)
        response.raise_for_status()
        with open(path, "wb") as f:
            f.write(response.content)
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_samples(
    num_repeats: int, num_questions: int | None
) -> list[tuple[int, str, str]]:
    """(question index, prompt, correct letter) for every repeat, with the
    choices shuffled the same way as simple-evals."""
    rows = load_gpqa_questions()[:num_questions]
    rng = random.Random(0)
    samples = []
    for _ in range(num_repeats):
        for index, row in enumerate(rows):
            choices = [
                row["Correct Answer"],
                row["Incorrect Answer 1"],
                row["Incorrect Answer 2"],
                row["Incorrect Answer 3"],
            ]
            choices = [choices[i] for i in rng.sample(range(4), 4)]
            prompt = QUERY_TEMPLATE.format(
                Question=row["Question"], **dict(zip("ABCD", choices))
            )
            correct = "ABCD"[choices.index(row["Correct Answer"])]
            samples.append((index, prompt, correct))
    return samples


async def call_chat(
    session: aiohttp.ClientSession, url: str, data: dict
) -> tuple[str, int, str | None]:
    """Return (answer content, completion tokens, finish reason). A failed
    request returns empty content and is scored as invalid."""
    try:
        async with session.post(f"{url}/v1/chat/completions", json=data) as response:
            response.raise_for_status()
            result = await response.json()
    except Exception as e:
        print(f"Error calling vLLM chat API ({type(e).__name__}): {e}")
        return "", 0, None
    choice = result["choices"][0]
    tokens = result.get("usage", {}).get("completion_tokens", 0)
    return choice["message"]["content"] or "", tokens, choice.get("finish_reason")


def evaluate_gpqa(
    num_repeats: int = 8,
    num_questions: int | None = None,
    max_tokens: int = 16384,
    model: str | None = None,
    host: str = "http://127.0.0.1",
    port: int = 8000,
    seed: int | None = None,
    request_params: dict[str, object] | None = None,
    max_concurrency: int | None = None,
) -> dict:
    """Evaluate GPQA Diamond accuracy on a vLLM serve endpoint.

    Thinking is disabled by default (`enable_thinking: false`, ignored by
    templates without it). `request_params` (e.g. `temperature`, `top_p`,
    `top_k`, `presence_penalty`, `chat_template_kwargs`) is merged into every
    chat completions request; fields left out take the server's defaults,
    i.e. the model's generation config. With `seed`, sample `i` uses seed
    `seed + i`. All requests are sent at once, without a client timeout.

    Returns a dict with the accuracy, its standard error across repeats,
    per-repeat accuracies, the invalid, truncated and failed request rates,
    and per-sample results.
    """
    samples = build_samples(num_repeats, num_questions)
    base_url = f"{host}:{port}"
    request = {
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        **(request_params or {}),
    }
    if model is not None:
        request["model"] = model

    async def run() -> list[tuple[str, int, str | None]]:
        timeout = aiohttp.ClientTimeout(total=None)
        connector = aiohttp.TCPConnector(limit=max_concurrency or 0)
        async with aiohttp.ClientSession(
            timeout=timeout, connector=connector
        ) as session:
            tasks = []
            for i, (_, prompt, _) in enumerate(samples):
                data = request | {"messages": [{"role": "user", "content": prompt}]}
                if seed is not None:
                    data["seed"] = seed + i
                tasks.append(call_chat(session, base_url, data))
            return await tqdm.gather(*tasks, desc="Evaluating GPQA")

    num_unique = len(samples) // num_repeats
    print(f"Running GPQA Diamond: {num_unique} questions x {num_repeats} repeats")
    tic = time.perf_counter()
    responses = asyncio.run(run())
    latency = time.perf_counter() - tic

    # Only finished responses are scored: a truncated one may still contain
    # letters from unfinished reasoning.
    preds = [
        extract_answer(text) if reason == "stop" else None
        for text, _, reason in responses
    ]
    scores = np.array(
        [pred == correct for pred, (_, _, correct) in zip(preds, samples)], float
    ).reshape(num_repeats, num_unique)
    repeat_accuracies = scores.mean(axis=1)
    total_output_tokens = sum(tokens for _, tokens, _ in responses)
    return {
        "accuracy": float(scores.mean()),
        # Sampling noise: how much a rerun on the same questions varies.
        "stderr": float(repeat_accuracies.std(ddof=1) / np.sqrt(num_repeats))
        if num_repeats > 1
        else float("nan"),
        "repeat_accuracies": repeat_accuracies.tolist(),
        "invalid_rate": float(np.mean([pred is None for pred in preds])),
        "truncated_rate": float(
            np.mean([reason == "length" for _, _, reason in responses])
        ),
        "failed_rate": float(np.mean([reason is None for _, _, reason in responses])),
        "num_questions": num_unique,
        "num_repeats": num_repeats,
        "latency": latency,
        "total_output_tokens": total_output_tokens,
        "tokens_per_second": total_output_tokens / latency if latency > 0 else 0.0,
        "samples": [
            {
                "question": index,
                "correct": correct,
                "predicted": pred,
                "finish_reason": reason,
                "output_tokens": tokens,
            }
            for (index, _, correct), pred, (_, tokens, reason) in zip(
                samples, preds, responses
            )
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="GPQA Diamond eval for vLLM serve")
    parser.add_argument("--host", type=str, default="http://127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--model", type=str, help="Model name (default: the server's served model)"
    )
    parser.add_argument(
        "--num-repeats",
        type=int,
        default=8,
        help="Times each question is asked, with reshuffled choices",
    )
    parser.add_argument(
        "--num-questions", type=int, help="Use only the first N questions (debugging)"
    )
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--seed", type=int, help="Base seed; sample i uses seed + i")
    parser.add_argument(
        "--request-params",
        type=json.loads,
        help="JSON fields merged into every request (server defaults otherwise), "
        'e.g. \'{"temperature": 1.0, "top_p": 0.95, "top_k": 20}\'; '
        "pass '{\"chat_template_kwargs\": {}}' to leave thinking enabled",
    )
    parser.add_argument("--max-concurrency", type=int)
    parser.add_argument("--save-results", type=str, help="Save results to JSON file")
    args = parser.parse_args()

    result = evaluate_gpqa(
        num_repeats=args.num_repeats,
        num_questions=args.num_questions,
        max_tokens=args.max_tokens,
        model=args.model,
        host=args.host,
        port=args.port,
        seed=args.seed,
        request_params=args.request_params,
        max_concurrency=args.max_concurrency,
    )

    print("\nResults:")
    print(f"Accuracy: {result['accuracy']:.4f} +/- {result['stderr']:.4f} (stderr)")
    repeats = ", ".join(f"{a:.3f}" for a in result["repeat_accuracies"])
    print(f"Per-repeat accuracy: {repeats}")
    print(f"Invalid responses: {result['invalid_rate']:.3f}")
    print(f"Truncated responses: {result['truncated_rate']:.3f}")
    print(f"Failed requests: {result['failed_rate']:.3f}")
    print(f"Total latency: {result['latency']:.1f} s")
    print(f"Total output tokens: {result['total_output_tokens']}")
    print(f"Output tokens per second: {result['tokens_per_second']:.1f}")

    if args.save_results:
        result["args"] = vars(args)
        with open(args.save_results, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Results saved to {args.save_results}")


if __name__ == "__main__":
    main()
