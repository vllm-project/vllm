# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Score generated tokens with an activation monitor.

Usage:
    python examples/features/activation_monitor.py \
        --model Qwen/Qwen3-8B --probe /path/to/probe
"""

import argparse

from vllm import LLM, SamplingParams


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--probe", required=True, help="Probe directory or HF repo")
    parser.add_argument("--probe-revision", default=None)
    args = parser.parse_args()

    llm = LLM(
        model=args.model,
        activation_monitor_config={
            "model": args.probe,
            "revision": args.probe_revision,
        },
    )
    params = SamplingParams(temperature=0, max_tokens=32, return_activation_scores=True)
    for output in llm.generate(["The capital of France is"], params):
        completion = output.outputs[0]
        assert completion.activation_scores is not None
        print(completion.text)
        tokens = llm.get_tokenizer().convert_ids_to_tokens(completion.token_ids)
        for token, scores in zip(tokens, completion.activation_scores):
            print(f"{token!r:>16}", *(f"{score:.3f}" for score in scores))


if __name__ == "__main__":
    main()
