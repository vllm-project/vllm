# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Concrete adapter classes for each registered parser engine.

Exposed as module-level names so that `ReasoningParserManager` and
`ToolParserManager` can load them lazily. The classes are defined
explicitly (rather than built by `make_adapters`) so that subclasses
in `vllm/reasoning/` and `vllm/tool_parsers/` have a known base class.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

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

if TYPE_CHECKING:
    from vllm.tokenizers.ergo import ErgoTokenizer
    from vllm.tokenizers.mistral import MistralTokenizer


class DeepSeekV32ParserReasoningAdapter(
    ParserEngineReasoningAdapter[DeepSeekV32Parser]
):
    _parser_engine_cls = DeepSeekV32Parser


class DeepSeekV32ParserToolAdapter(ParserEngineToolAdapter[DeepSeekV32Parser]):
    _parser_engine_cls = DeepSeekV32Parser


class DeepSeekV4ParserReasoningAdapter(ParserEngineReasoningAdapter[DeepSeekV4Parser]):
    _parser_engine_cls = DeepSeekV4Parser


class DeepSeekV4ParserToolAdapter(ParserEngineToolAdapter[DeepSeekV4Parser]):
    _parser_engine_cls = DeepSeekV4Parser


class DeepSeekV41ParserReasoningAdapter(
    ParserEngineReasoningAdapter[DeepSeekV41Parser]
):
    _parser_engine_cls = DeepSeekV41Parser


class DeepSeekV41ParserToolAdapter(ParserEngineToolAdapter[DeepSeekV41Parser]):
    _parser_engine_cls = DeepSeekV41Parser


class MinimaxM2ParserReasoningAdapter(ParserEngineReasoningAdapter[MinimaxM2Parser]):
    _parser_engine_cls = MinimaxM2Parser


class MinimaxM2ParserToolAdapter(ParserEngineToolAdapter[MinimaxM2Parser]):
    _parser_engine_cls = MinimaxM2Parser


class MinimaxM3ParserReasoningAdapter(ParserEngineReasoningAdapter[MinimaxM3Parser]):
    _parser_engine_cls = MinimaxM3Parser


class MinimaxM3ParserToolAdapter(ParserEngineToolAdapter[MinimaxM3Parser]):
    _parser_engine_cls = MinimaxM3Parser


class ErgoParserReasoningAdapter(ParserEngineReasoningAdapter[ErgoParser]):
    _parser_engine_cls = ErgoParser


class ErgoParserToolAdapter(ParserEngineToolAdapter[ErgoParser]):
    _parser_engine_cls = ErgoParser
    # Ergo tool parsing reads CONTROL ids off the Ergo tokenizer.
    model_tokenizer: ErgoTokenizer


class Gemma4ParserReasoningAdapter(ParserEngineReasoningAdapter[Gemma4Parser]):
    _parser_engine_cls = Gemma4Parser


class Gemma4ParserToolAdapter(ParserEngineToolAdapter[Gemma4Parser]):
    _parser_engine_cls = Gemma4Parser


class GraniteParserReasoningAdapter(ParserEngineReasoningAdapter[GraniteParser]):
    _parser_engine_cls = GraniteParser


class GraniteParserToolAdapter(ParserEngineToolAdapter[GraniteParser]):
    _parser_engine_cls = GraniteParser


class LlamaJsonParserReasoningAdapter(ParserEngineReasoningAdapter[LlamaJsonParser]):
    _parser_engine_cls = LlamaJsonParser


class LlamaJsonParserToolAdapter(ParserEngineToolAdapter[LlamaJsonParser]):
    _parser_engine_cls = LlamaJsonParser


class GraniteThinkingParserReasoningAdapter(
    ParserEngineReasoningAdapter[GraniteThinkingParser]
):
    _parser_engine_cls = GraniteThinkingParser


class GraniteThinkingParserToolAdapter(ParserEngineToolAdapter[GraniteThinkingParser]):
    _parser_engine_cls = GraniteThinkingParser


class GraniteToolCallParserReasoningAdapter(
    ParserEngineReasoningAdapter[GraniteToolCallParser]
):
    _parser_engine_cls = GraniteToolCallParser


class GraniteToolCallParserToolAdapter(ParserEngineToolAdapter[GraniteToolCallParser]):
    _parser_engine_cls = GraniteToolCallParser


class NemotronV3ParserReasoningAdapter(ParserEngineReasoningAdapter[NemotronV3Parser]):
    _parser_engine_cls = NemotronV3Parser


class NemotronV3ParserToolAdapter(ParserEngineToolAdapter[NemotronV3Parser]):
    _parser_engine_cls = NemotronV3Parser


class Qwen3ParserReasoningAdapter(ParserEngineReasoningAdapter[Qwen3Parser]):
    _parser_engine_cls = Qwen3Parser


class Qwen3ParserToolAdapter(ParserEngineToolAdapter[Qwen3Parser]):
    _parser_engine_cls = Qwen3Parser


class Qwen4ParserReasoningAdapter(ParserEngineReasoningAdapter[Qwen4Parser]):
    _parser_engine_cls = Qwen4Parser


class Qwen4ParserToolAdapter(ParserEngineToolAdapter[Qwen4Parser]):
    _parser_engine_cls = Qwen4Parser


class ZayaParserReasoningAdapter(ParserEngineReasoningAdapter[ZayaParser]):
    _parser_engine_cls = ZayaParser


class ZayaParserToolAdapter(ParserEngineToolAdapter[ZayaParser]):
    _parser_engine_cls = ZayaParser


class MiMoParserReasoningAdapter(ParserEngineReasoningAdapter[MiMoParser]):
    _parser_engine_cls = MiMoParser


class MiMoParserToolAdapter(ParserEngineToolAdapter[MiMoParser]):
    _parser_engine_cls = MiMoParser


class SeedOssParserReasoningAdapter(ParserEngineReasoningAdapter[SeedOssParser]):
    _parser_engine_cls = SeedOssParser


class SeedOssParserToolAdapter(ParserEngineToolAdapter[SeedOssParser]):
    _parser_engine_cls = SeedOssParser


class Step3p5ParserReasoningAdapter(ParserEngineReasoningAdapter[Step3p5Parser]):
    _parser_engine_cls = Step3p5Parser


class Step3p5ParserToolAdapter(ParserEngineToolAdapter[Step3p5Parser]):
    _parser_engine_cls = Step3p5Parser


class Glm47MoeParserReasoningAdapter(ParserEngineReasoningAdapter[Glm47MoeParser]):
    _parser_engine_cls = Glm47MoeParser


class Glm47MoeParserToolAdapter(ParserEngineToolAdapter[Glm47MoeParser]):
    _parser_engine_cls = Glm47MoeParser


class KimiK2ParserReasoningAdapter(ParserEngineReasoningAdapter[KimiK2Parser]):
    _parser_engine_cls = KimiK2Parser


class KimiK2ParserToolAdapter(ParserEngineToolAdapter[KimiK2Parser]):
    _parser_engine_cls = KimiK2Parser


class InklingParserReasoningAdapter(ParserEngineReasoningAdapter[InklingParser]):
    _parser_engine_cls = InklingParser


class InklingParserToolAdapter(ParserEngineToolAdapter[InklingParser]):
    _parser_engine_cls = InklingParser


class MistralParserReasoningAdapter(ParserEngineReasoningAdapter[MistralParser]):
    _parser_engine_cls = MistralParser


class MistralParserToolAdapter(ParserEngineToolAdapter[MistralParser]):
    _parser_engine_cls = MistralParser
    # Mistral tool parsing reads grammar_factory off the Mistral tokenizer.
    model_tokenizer: MistralTokenizer


class Plamo3ParserReasoningAdapter(ParserEngineReasoningAdapter[Plamo3Parser]):
    _parser_engine_cls = Plamo3Parser


class Plamo3ParserToolAdapter(ParserEngineToolAdapter[Plamo3Parser]):
    _parser_engine_cls = Plamo3Parser


class RippleParserReasoningAdapter(ParserEngineReasoningAdapter[RippleParser]):
    _parser_engine_cls = RippleParser


class RippleParserToolAdapter(ParserEngineToolAdapter[RippleParser]):
    _parser_engine_cls = RippleParser


class MuseParserReasoningAdapter(ParserEngineReasoningAdapter[MuseParser]):
    _parser_engine_cls = MuseParser


class MuseParserToolAdapter(ParserEngineToolAdapter[MuseParser]):
    _parser_engine_cls = MuseParser


# Let the serving layer find the adapters and call adjust_request(),
# which sets skip_special_tokens=False for the detokenizer.
for _parser_cls, _reasoning_adapter_cls, _tool_adapter_cls in (
    (
        DeepSeekV32Parser,
        DeepSeekV32ParserReasoningAdapter,
        DeepSeekV32ParserToolAdapter,
    ),
    (DeepSeekV4Parser, DeepSeekV4ParserReasoningAdapter, DeepSeekV4ParserToolAdapter),
    (
        DeepSeekV41Parser,
        DeepSeekV41ParserReasoningAdapter,
        DeepSeekV41ParserToolAdapter,
    ),
    (MinimaxM2Parser, MinimaxM2ParserReasoningAdapter, MinimaxM2ParserToolAdapter),
    (MinimaxM3Parser, MinimaxM3ParserReasoningAdapter, MinimaxM3ParserToolAdapter),
    (ErgoParser, ErgoParserReasoningAdapter, ErgoParserToolAdapter),
    (Gemma4Parser, Gemma4ParserReasoningAdapter, Gemma4ParserToolAdapter),
    (GraniteParser, GraniteParserReasoningAdapter, GraniteParserToolAdapter),
    (LlamaJsonParser, LlamaJsonParserReasoningAdapter, LlamaJsonParserToolAdapter),
    (
        GraniteThinkingParser,
        GraniteThinkingParserReasoningAdapter,
        GraniteThinkingParserToolAdapter,
    ),
    (
        GraniteToolCallParser,
        GraniteToolCallParserReasoningAdapter,
        GraniteToolCallParserToolAdapter,
    ),
    (NemotronV3Parser, NemotronV3ParserReasoningAdapter, NemotronV3ParserToolAdapter),
    (Qwen3Parser, Qwen3ParserReasoningAdapter, Qwen3ParserToolAdapter),
    (Qwen4Parser, Qwen4ParserReasoningAdapter, Qwen4ParserToolAdapter),
    (ZayaParser, ZayaParserReasoningAdapter, ZayaParserToolAdapter),
    (MiMoParser, MiMoParserReasoningAdapter, MiMoParserToolAdapter),
    (SeedOssParser, SeedOssParserReasoningAdapter, SeedOssParserToolAdapter),
    (Step3p5Parser, Step3p5ParserReasoningAdapter, Step3p5ParserToolAdapter),
    (Glm47MoeParser, Glm47MoeParserReasoningAdapter, Glm47MoeParserToolAdapter),
    (KimiK2Parser, KimiK2ParserReasoningAdapter, KimiK2ParserToolAdapter),
    (InklingParser, InklingParserReasoningAdapter, InklingParserToolAdapter),
    (MistralParser, MistralParserReasoningAdapter, MistralParserToolAdapter),
    (Plamo3Parser, Plamo3ParserReasoningAdapter, Plamo3ParserToolAdapter),
    (RippleParser, RippleParserReasoningAdapter, RippleParserToolAdapter),
    (MuseParser, MuseParserReasoningAdapter, MuseParserToolAdapter),
):
    _parser_cls.reasoning_parser_cls = _reasoning_adapter_cls
    _parser_cls.tool_parser_cls = _tool_adapter_cls
del _parser_cls, _reasoning_adapter_cls, _tool_adapter_cls
