#!/usr/bin/env -S uv run --script
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   # xgrammar imports torch unconditionally; only the CPU build is needed.
#   "torch",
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
# torch = { index = "pytorch-cpu", marker = "sys_platform == 'linux'" }
#
# [tool.uv]
# # xgrammar needs triton only for its GPU bitmask kernel, which this check never uses.
# exclude-dependencies = ["triton"]
# ///
"""Check Rust-built Kimi K3 output grammars with the engine's XGrammar version."""

import json
import sys

import xgrammar as xgr

TOOLS_OPEN = "<|open|>tools<|sep|>"
TOOLS_CLOSE = "<|close|>tools<|sep|>"
BEGIN = '<|open|>call tool="get_weather" index="1"<|sep|>'
ARG_BEGIN = '<|open|>argument key="value" type="string"<|sep|>'
ARG_END = "<|close|>argument<|sep|>"
END = "<|close|>call<|sep|>"
vocab = [chr(i) for i in range(32, 127)] + [
    "\n",
    "é",
    "🙂",
    "日本",
    TOOLS_OPEN,
    TOOLS_CLOSE,
    BEGIN,
    ARG_BEGIN,
    ARG_END,
    END,
    "<eos>",
]
eos = len(vocab) - 1
compiler = xgr.GrammarCompiler(
    xgr.TokenizerInfo(vocab, vocab_type=xgr.VocabType.RAW, stop_token_ids=[eos]),
    max_threads=1,
)
checks = 0
for case in json.load(sys.stdin):
    compiled = compiler.compile_structural_tag(
        json.dumps({"type": "structural_tag", "format": case["format"]})
    )
    for value, expected in case["values"]:
        matcher = xgr.GrammarMatcher(compiled, max_rollback_tokens=4)
        text = TOOLS_OPEN + BEGIN + ARG_BEGIN + value + ARG_END + END + TOOLS_CLOSE
        accepted = matcher.accept_string(text) and matcher.accept_token(eos)
        assert accepted == expected, (case["name"], repr(value), accepted, expected)
        checks += 1
    # No closure may be consumed as part of a short value to reach minLength.
    if case["name"] == "five":
        matcher = xgr.GrammarMatcher(compiled, max_rollback_tokens=4)
        assert matcher.accept_string(TOOLS_OPEN + BEGIN + ARG_BEGIN + "5")
        mask = xgr.allocate_token_bitmask(1, len(vocab))
        matcher.fill_next_token_bitmask(mask)
        arg_end_id = vocab.index(ARG_END)
        assert not (int(mask[0, arg_end_id // 32]) >> (arg_end_id % 32)) & 1
        assert not matcher.accept_token(arg_end_id)
        # Speculative decoding rollback must restore the exact same mask.
        before = mask.clone()
        assert matcher.accept_token(vocab.index("a"))
        matcher.rollback(1)
        matcher.fill_next_token_bitmask(mask)
        assert before.equal(mask)
    # The same compiled call may recur without retaining prior string parses.
    matcher = xgr.GrammarMatcher(compiled, max_rollback_tokens=4)
    valid = next(value for value, ok in case["values"] if ok)
    call_text = BEGIN + ARG_BEGIN + valid + ARG_END + END
    assert matcher.accept_string(TOOLS_OPEN + call_text)
    states = matcher._debug_print_internal_state().count("ParserState(")
    for _ in range(100):
        assert matcher.accept_string(call_text)
    assert matcher._debug_print_internal_state().count("ParserState(") == states
print(
    f"Kimi bounded strings: {checks} acceptance checks, closure masks, "
    "rollback and repeated calls passed"
)
