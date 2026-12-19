# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.parser.engine.adapters import ParserEngineReasoningAdapter
from vllm.parser.qwen3 import THINK_END, Qwen3Parser


class Qwen3ParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = Qwen3Parser
    # Match the newline before </think> in Qwen3's chat template.
    forced_reasoning_end_str = f"\n{THINK_END}"


__all__ = ["Qwen3ParserReasoningAdapter"]
