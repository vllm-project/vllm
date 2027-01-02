#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generate Mistral 5 cold-expert routing counts against a running server.

Start the server with a cold_experts setting whose hot_counts path does not
exist yet and with --enforce-eager so count dumps run outside CUDA graph
capture, for example with --hf-overrides setting quantization_config to
{"quant_method": "mistral5", "mxfp8_linears": true, "cold_experts":
{"count": 224, "hot_counts": "/tmp/counts.json"}}. Run this script against
that server. Decode steps count routes and write /tmp/counts.json every 50
layer calls. Stop the server and restart it with the same setting to use the
counts.
"""

import argparse
import json
import time
import urllib.request

PROMPTS = [
    (
        "Explain how a mixture-of-experts transformer routes tokens to experts, "
        "and why load balancing matters."
    ),
    (
        "Write a Python function that parses a CSV file with a header and returns "
        "the sum of a numeric column. Explain edge cases."
    ),
    (
        "Solve: A train travels 120 km at 80 km/h and returns at 60 km/h. What is "
        "the average speed for the whole trip? Show your steps."
    ),
    "Summarize the causes of the 2008 financial crisis in five bullet points.",
    "Write a short science fiction story about a library on the Moon.",
    "What are the differences between TCP and UDP? Give examples of when each is used.",
    "A farmer has 17 sheep and all but 9 run away. How many are left? Explain briefly.",
    "Explain how rotary position embeddings work in large language models.",
    "List five common bugs in GPU kernel code and how to detect each.",
    (
        "Translate 'The quick brown fox jumps over the lazy dog' into French and "
        "explain the grammar."
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="mistralai/NemoChonk-Nano-95B-A7B-Preview")
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--target-steps", type=int, default=1200)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument(
        "--count-file",
        default="",
        help="Optional count file to print after the traffic finishes.",
    )
    args = parser.parse_args()
    steps = 0
    index = 0
    started = time.time()
    while steps < args.target_steps and index < 40:
        prompt = PROMPTS[index % len(PROMPTS)]
        if index >= len(PROMPTS):
            prompt = prompt + f" (variant {index})"
        body = {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
        }
        request = urllib.request.Request(
            args.base_url.rstrip("/") + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=600) as response:
            result = json.loads(response.read())
        usage = result.get("usage", {})
        steps += int(usage.get("completion_tokens", 0))
        print(index, "completion_tokens", usage.get("completion_tokens"), flush=True)
        index += 1
    print(
        "sent",
        index,
        "requests",
        steps,
        "completion tokens in",
        round(time.time() - started, 1),
        "s",
    )
    if args.count_file:
        with open(args.count_file, encoding="utf-8") as handle:
            payload = json.load(handle)
        print(
            "count file steps",
            payload.get("steps"),
            "layers",
            len(payload.get("layers", [])),
        )


if __name__ == "__main__":
    main()
