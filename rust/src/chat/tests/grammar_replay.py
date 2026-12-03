#!/usr/bin/env -S uv run --script
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "tiktoken>=0.6.0",
#   # xgrammar imports torch unconditionally; only the CPU build is needed.
#   "torch",
#   "transformers>=5.10.4",
#   # Keep in sync with requirements/common.txt.
#   "xgrammar==0.2.9",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
#
# [tool.uv]
# # xgrammar needs triton only for its GPU bitmask kernel, which the replay never uses.
# exclude-dependencies = ["triton"]
# ///
"""Replay the grammar cases exported by the roundtrip tests through XGrammar.

Each file holds one model's distinct output grammars, each with the generations
of the fixture variants that build it. Every grammar is compiled against the
model tokenizer the same way as `vllm/v1/structured_output/backend_xgrammar.py`.
The generations of token-zero grammars are then replayed from the first
generated token: each token must be allowed by the bitmask and accepted by the
matcher, and the final stop token must terminate it.
"""

import json
import multiprocessing
import os
import sys
import time
from functools import cache
from pathlib import Path

_PROBE = os.environ.get("GRAMMAR_REPLAY_TIMING")


def probe(event: str) -> None:
    if _PROBE:
        with open(_PROBE, "a") as f:
            f.write(f"{time.time():.3f} pid={os.getpid()} {event}\n")


def _proc_start(pid: int) -> float:
    stat = Path(f"/proc/{pid}/stat").read_text()
    ticks = int(stat.rsplit(")", 1)[1].split()[19])
    lines = Path("/proc/stat").read_text().splitlines()
    boot = next(float(x.split()[1]) for x in lines if x.startswith("btime"))
    return boot + ticks / os.sysconf("SC_CLK_TCK")


probe(
    f"python start; parent {os.getppid()} started at {_proc_start(os.getppid()):.3f}, "
    f"self started at {_proc_start(os.getpid()):.3f}"
)

import xgrammar as xgr  # noqa: E402

probe("imported xgrammar")
from transformers import AutoTokenizer, TokenizersBackend  # noqa: E402

probe("imported transformers")

CASES_DIR = Path(__file__).parent / "grammar_replay"


@cache
def load_tokenizer(model_id: str, vocab_size: int):
    # Match vLLM's override for Step5's incorrect Llama tokenizer class on the Hub.
    tokenizer_cls = (
        TokenizersBackend if model_id == "stepfun-ai/Step-5-Preview" else AutoTokenizer
    )
    tokenizer = tokenizer_cls.from_pretrained(model_id, trust_remote_code=True)
    tokenizer_info = xgr.TokenizerInfo.from_huggingface(
        tokenizer, vocab_size=vocab_size
    )
    return tokenizer, xgr.GrammarCompiler(tokenizer_info)


def compile_grammar(model: dict, grammar: dict) -> xgr.CompiledGrammar:
    """Compile one output grammar of a model."""
    _, compiler = load_tokenizer(model["model_id"], model["vocab_size"])
    structural_tag = {"type": "structural_tag", "format": grammar["format"]}
    return compiler.compile_structural_tag(json.dumps(structural_tag))


def replay(
    model: dict, grammar: dict, compiled: xgr.CompiledGrammar, generation: dict
) -> str:
    """Check one generation of a grammar and return a summary of what was checked."""
    tokenizer, _ = load_tokenizer(model["model_id"], model["vocab_size"])
    token_ids = generation["generation_token_ids"]

    # The recorded token IDs come from the Rust tokenizer; the runner must load the
    # same vocabulary for the grammar to mean the same thing.
    encoded = tokenizer.encode(generation["completion"], add_special_tokens=False)
    if encoded != token_ids[:-1]:
        raise AssertionError(
            "tokenizer mismatch: the completion encodes to "
            f"{encoded}, but the generation records {token_ids[:-1]}"
        )

    if grammar["coverage"] != "from_token_zero":
        return f"compiled only ({grammar['coverage']} is gated by the engine)"

    matcher = xgr.GrammarMatcher(
        compiled, override_stop_tokens=model["all_stop_token_ids"]
    )
    bitmask = xgr.allocate_token_bitmask(1, model["vocab_size"])
    for index, token_id in enumerate(token_ids):
        matcher.fill_next_token_bitmask(bitmask)
        allowed = (bitmask[0, token_id // 32].item() >> (token_id % 32)) & 1
        if not allowed or not matcher.accept_token(token_id):
            prefix = tokenizer.decode(token_ids[:index])
            raise AssertionError(
                f"token {index} ({token_id}, {tokenizer.decode([token_id])!r}) "
                f"rejected after {prefix!r}"
            )
    if not matcher.is_terminated():
        raise AssertionError("matcher not terminated after the stop token")
    return f"replayed {len(token_ids)} tokens from token zero"


def check_model(path: Path) -> tuple[list[str], list[str]]:
    """Check every grammar of one model file and return its stdout and stderr lines."""
    model = json.loads(path.read_text())
    probe(f"start {path.name}")
    out, err = [], []
    for case in model["grammars"]:
        grammar = case["grammar"]
        coverage = grammar["coverage"]
        try:
            compiled = compile_grammar(model, grammar)
        except Exception as error:
            names = ", ".join(case["generations"])
            err.append(f"FAIL {path.name} {names} [{coverage}]: {error}")
            continue
        for name, generation in case["generations"].items():
            try:
                summary = replay(model, grammar, compiled, generation)
            except Exception as error:
                err.append(f"FAIL {path.name} {name} [{coverage}]: {error}")
            else:
                out.append(f"PASS {path.name} {name}: {summary}")
    probe(f"done {path.name}")
    return out, err


def main() -> int:
    paths = sorted(CASES_DIR.glob("*.json"))
    if not paths:
        print(f"no grammar replay cases in {CASES_DIR}", file=sys.stderr)
        return 1

    # The cost is dominated by loading each model's tokenizer, which no other model
    # shares, so check the model files in parallel. Fork after the imports above so
    # that the workers share them instead of paying for them again.
    workers = min(len(paths), os.cpu_count() or 1)
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        results = pool.map(check_model, paths, chunksize=1)

    probe("pool done")
    failures = 0
    for out, err in results:
        print("\n".join(out))
        print("\n".join(err), file=sys.stderr)
        failures += len(err)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
