# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Concrete adapter classes for each registered parser engine.

They are the classes `make_adapters` would build, written out as class
statements so type checkers accept them as base classes. They are
exposed as module-level names so that `ReasoningParserManager` and
`ToolParserManager` can load them lazily.
"""

from vllm.parser.deepseek_v4 import DeepSeekV4Parser
from vllm.parser.deepseek_v32 import DeepSeekV32Parser
from vllm.parser.deepseek_v41 import DeepSeekV41Parser
from vllm.parser.engine.adapters import (
    ParserEngineReasoningAdapter,
    ParserEngineToolAdapter,
)
from vllm.parser.ergo import ErgoParser
from vllm.parser.gemma4 import Gemma4Parser
from vllm.parser.glm47_moe import Glm47MoeParser
from vllm.parser.granite import GraniteParser
from vllm.parser.granite_thinking import GraniteThinkingParser
from vllm.parser.granite_toolcall import GraniteToolCallParser
from vllm.parser.inkling import InklingParser
from vllm.parser.kimi_k2 import KimiK2Parser
from vllm.parser.llama_json import LlamaJsonParser
from vllm.parser.mimo import MiMoParser
from vllm.parser.minimax_m2 import MinimaxM2Parser
from vllm.parser.minimax_m3 import MinimaxM3Parser
from vllm.parser.mistral import MistralParser
from vllm.parser.muse import MuseParser
from vllm.parser.nemotron_v3 import NemotronV3Parser
from vllm.parser.plamo3 import Plamo3Parser
from vllm.parser.qwen3 import Qwen3Parser
from vllm.parser.qwen4 import Qwen4Parser
from vllm.parser.ripple import RippleParser
from vllm.parser.seed_oss import SeedOssParser
from vllm.parser.step3p5 import Step3p5Parser
from vllm.parser.zaya import ZayaParser


class DeepSeekV32ParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = DeepSeekV32Parser


class DeepSeekV32ParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = DeepSeekV32Parser


DeepSeekV32Parser.reasoning_parser_cls = DeepSeekV32ParserReasoningAdapter
DeepSeekV32Parser.tool_parser_cls = DeepSeekV32ParserToolAdapter


class DeepSeekV4ParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = DeepSeekV4Parser


class DeepSeekV4ParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = DeepSeekV4Parser


DeepSeekV4Parser.reasoning_parser_cls = DeepSeekV4ParserReasoningAdapter
DeepSeekV4Parser.tool_parser_cls = DeepSeekV4ParserToolAdapter


class DeepSeekV41ParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = DeepSeekV41Parser


class DeepSeekV41ParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = DeepSeekV41Parser


DeepSeekV41Parser.reasoning_parser_cls = DeepSeekV41ParserReasoningAdapter
DeepSeekV41Parser.tool_parser_cls = DeepSeekV41ParserToolAdapter


class MinimaxM2ParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = MinimaxM2Parser


class MinimaxM2ParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = MinimaxM2Parser


MinimaxM2Parser.reasoning_parser_cls = MinimaxM2ParserReasoningAdapter
MinimaxM2Parser.tool_parser_cls = MinimaxM2ParserToolAdapter


class MinimaxM3ParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = MinimaxM3Parser


class MinimaxM3ParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = MinimaxM3Parser


MinimaxM3Parser.reasoning_parser_cls = MinimaxM3ParserReasoningAdapter
MinimaxM3Parser.tool_parser_cls = MinimaxM3ParserToolAdapter


class ErgoParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = ErgoParser


class ErgoParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = ErgoParser


ErgoParser.reasoning_parser_cls = ErgoParserReasoningAdapter
ErgoParser.tool_parser_cls = ErgoParserToolAdapter


class Gemma4ParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = Gemma4Parser


class Gemma4ParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = Gemma4Parser


Gemma4Parser.reasoning_parser_cls = Gemma4ParserReasoningAdapter
Gemma4Parser.tool_parser_cls = Gemma4ParserToolAdapter


class GraniteParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = GraniteParser


class GraniteParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = GraniteParser


GraniteParser.reasoning_parser_cls = GraniteParserReasoningAdapter
GraniteParser.tool_parser_cls = GraniteParserToolAdapter


class LlamaJsonParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = LlamaJsonParser


class LlamaJsonParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = LlamaJsonParser


LlamaJsonParser.reasoning_parser_cls = LlamaJsonParserReasoningAdapter
LlamaJsonParser.tool_parser_cls = LlamaJsonParserToolAdapter


class GraniteThinkingParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = GraniteThinkingParser


class GraniteThinkingParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = GraniteThinkingParser


GraniteThinkingParser.reasoning_parser_cls = GraniteThinkingParserReasoningAdapter
GraniteThinkingParser.tool_parser_cls = GraniteThinkingParserToolAdapter


class GraniteToolCallParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = GraniteToolCallParser


class GraniteToolCallParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = GraniteToolCallParser


GraniteToolCallParser.reasoning_parser_cls = GraniteToolCallParserReasoningAdapter
GraniteToolCallParser.tool_parser_cls = GraniteToolCallParserToolAdapter


class NemotronV3ParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = NemotronV3Parser


class NemotronV3ParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = NemotronV3Parser


NemotronV3Parser.reasoning_parser_cls = NemotronV3ParserReasoningAdapter
NemotronV3Parser.tool_parser_cls = NemotronV3ParserToolAdapter


class Qwen3ParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = Qwen3Parser


class Qwen3ParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = Qwen3Parser


Qwen3Parser.reasoning_parser_cls = Qwen3ParserReasoningAdapter
Qwen3Parser.tool_parser_cls = Qwen3ParserToolAdapter


class Qwen4ParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = Qwen4Parser


class Qwen4ParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = Qwen4Parser


Qwen4Parser.reasoning_parser_cls = Qwen4ParserReasoningAdapter
Qwen4Parser.tool_parser_cls = Qwen4ParserToolAdapter


class ZayaParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = ZayaParser


class ZayaParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = ZayaParser


ZayaParser.reasoning_parser_cls = ZayaParserReasoningAdapter
ZayaParser.tool_parser_cls = ZayaParserToolAdapter


class MiMoParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = MiMoParser


class MiMoParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = MiMoParser


MiMoParser.reasoning_parser_cls = MiMoParserReasoningAdapter
MiMoParser.tool_parser_cls = MiMoParserToolAdapter


class SeedOssParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = SeedOssParser


class SeedOssParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = SeedOssParser


SeedOssParser.reasoning_parser_cls = SeedOssParserReasoningAdapter
SeedOssParser.tool_parser_cls = SeedOssParserToolAdapter


class Step3p5ParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = Step3p5Parser


class Step3p5ParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = Step3p5Parser


Step3p5Parser.reasoning_parser_cls = Step3p5ParserReasoningAdapter
Step3p5Parser.tool_parser_cls = Step3p5ParserToolAdapter


class Glm47MoeParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = Glm47MoeParser


class Glm47MoeParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = Glm47MoeParser


Glm47MoeParser.reasoning_parser_cls = Glm47MoeParserReasoningAdapter
Glm47MoeParser.tool_parser_cls = Glm47MoeParserToolAdapter


class KimiK2ParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = KimiK2Parser


class KimiK2ParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = KimiK2Parser


KimiK2Parser.reasoning_parser_cls = KimiK2ParserReasoningAdapter
KimiK2Parser.tool_parser_cls = KimiK2ParserToolAdapter


class InklingParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = InklingParser


class InklingParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = InklingParser


InklingParser.reasoning_parser_cls = InklingParserReasoningAdapter
InklingParser.tool_parser_cls = InklingParserToolAdapter


class MistralParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = MistralParser


class MistralParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = MistralParser


MistralParser.reasoning_parser_cls = MistralParserReasoningAdapter
MistralParser.tool_parser_cls = MistralParserToolAdapter


class Plamo3ParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = Plamo3Parser


class Plamo3ParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = Plamo3Parser


Plamo3Parser.reasoning_parser_cls = Plamo3ParserReasoningAdapter
Plamo3Parser.tool_parser_cls = Plamo3ParserToolAdapter


class RippleParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = RippleParser


class RippleParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = RippleParser


RippleParser.reasoning_parser_cls = RippleParserReasoningAdapter
RippleParser.tool_parser_cls = RippleParserToolAdapter


class MuseParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = MuseParser


class MuseParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = MuseParser


MuseParser.reasoning_parser_cls = MuseParserReasoningAdapter
MuseParser.tool_parser_cls = MuseParserToolAdapter
