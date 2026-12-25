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
"""Verify normalized JSON Schema pattern grammars against XGrammar 0.2.9."""

import json
import sys

import xgrammar as xgr

TOOLS_OPEN = "<|open|>tools<|sep|>"
TOOLS_CLOSE = "<|close|>tools<|sep|>"
CALL_OPEN = '<|open|>call tool="search" index="1"<|sep|>'
ARG_OPEN = '<|open|>argument key="query" type="string"<|sep|>'
ARG_CLOSE = "<|close|>argument<|sep|>"
CALL_CLOSE = "<|close|>call<|sep|>"

vocab = [chr(i) for i in range(32, 127)] + [
    "\n",
    "消",
    "耗",
    TOOLS_OPEN,
    TOOLS_CLOSE,
    CALL_OPEN,
    ARG_OPEN,
    ARG_CLOSE,
    CALL_CLOSE,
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
    for text, expected in case["inputs"]:
        matcher = xgr.GrammarMatcher(compiled)
        accepted = matcher.accept_string(text) and matcher.accept_token(eos)
        assert accepted == expected, (case["name"], repr(text), accepted, expected)
        checks += 1
print(f"Unanchored JSON Schema patterns: {checks} XGrammar checks passed")
