# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Concrete adapter classes for each registered parser engine.

These are created via `make_adapters` and exposed as module-level
names so that `ReasoningParserManager` and
`ToolParserManager` can load them lazily.
"""

from vllm.parser.deepseek_v4 import DeepSeekV4Parser
from vllm.parser.deepseek_v32 import DeepSeekV32Parser
from vllm.parser.deepseek_v41 import DeepSeekV41Parser
from vllm.parser.engine.adapters import make_adapters
from vllm.parser.ergo import ErgoParser
from vllm.parser.gemma4 import Gemma4Parser
from vllm.parser.glm47_moe import Glm47MoeParser
from vllm.parser.granite import GraniteParser
from vllm.parser.granite_thinking import GraniteThinkingParser
from vllm.parser.granite_toolcall import GraniteToolCallParser
from vllm.parser.hermes import HermesParser
from vllm.parser.inkling import InklingParser
from vllm.parser.kimi_k2 import KimiK2Parser
from vllm.parser.llama_json import LlamaJsonParser
from vllm.parser.longcat import LongcatParser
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

(
    DeepSeekV32ParserReasoningAdapter,
    DeepSeekV32ParserToolAdapter,
) = make_adapters(DeepSeekV32Parser)

(
    DeepSeekV4ParserReasoningAdapter,
    DeepSeekV4ParserToolAdapter,
) = make_adapters(DeepSeekV4Parser)

(
    DeepSeekV41ParserReasoningAdapter,
    DeepSeekV41ParserToolAdapter,
) = make_adapters(DeepSeekV41Parser)

(
    MinimaxM2ParserReasoningAdapter,
    MinimaxM2ParserToolAdapter,
) = make_adapters(MinimaxM2Parser)

(
    MinimaxM3ParserReasoningAdapter,
    MinimaxM3ParserToolAdapter,
) = make_adapters(MinimaxM3Parser)

(
    ErgoParserReasoningAdapter,
    ErgoParserToolAdapter,
) = make_adapters(ErgoParser)

(
    Gemma4ParserReasoningAdapter,
    Gemma4ParserToolAdapter,
) = make_adapters(Gemma4Parser)

(
    GraniteParserReasoningAdapter,
    GraniteParserToolAdapter,
) = make_adapters(GraniteParser)

(
    LlamaJsonParserReasoningAdapter,
    LlamaJsonParserToolAdapter,
) = make_adapters(LlamaJsonParser)

(
    GraniteThinkingParserReasoningAdapter,
    GraniteThinkingParserToolAdapter,
) = make_adapters(GraniteThinkingParser)

(
    GraniteToolCallParserReasoningAdapter,
    GraniteToolCallParserToolAdapter,
) = make_adapters(GraniteToolCallParser)

(
    NemotronV3ParserReasoningAdapter,
    NemotronV3ParserToolAdapter,
) = make_adapters(NemotronV3Parser)

(
    Qwen3ParserReasoningAdapter,
    Qwen3ParserToolAdapter,
) = make_adapters(Qwen3Parser)

(
    Qwen4ParserReasoningAdapter,
    Qwen4ParserToolAdapter,
) = make_adapters(Qwen4Parser)

(
    ZayaParserReasoningAdapter,
    ZayaParserToolAdapter,
) = make_adapters(ZayaParser)

(
    MiMoParserReasoningAdapter,
    MiMoParserToolAdapter,
) = make_adapters(MiMoParser)

(
    SeedOssParserReasoningAdapter,
    SeedOssParserToolAdapter,
) = make_adapters(SeedOssParser)

(
    Step3p5ParserReasoningAdapter,
    Step3p5ParserToolAdapter,
) = make_adapters(Step3p5Parser)

(
    Glm47MoeParserReasoningAdapter,
    Glm47MoeParserToolAdapter,
) = make_adapters(Glm47MoeParser)

(
    KimiK2ParserReasoningAdapter,
    KimiK2ParserToolAdapter,
) = make_adapters(KimiK2Parser)

(
    InklingParserReasoningAdapter,
    InklingParserToolAdapter,
) = make_adapters(InklingParser)

(
    MistralParserReasoningAdapter,
    MistralParserToolAdapter,
) = make_adapters(MistralParser)

(
    Plamo3ParserReasoningAdapter,
    Plamo3ParserToolAdapter,
) = make_adapters(Plamo3Parser)

(
    RippleParserReasoningAdapter,
    RippleParserToolAdapter,
) = make_adapters(RippleParser)

(
    MuseParserReasoningAdapter,
    MuseParserToolAdapter,
) = make_adapters(MuseParser)

(
    HermesParserReasoningAdapter,
    HermesParserToolAdapter,
) = make_adapters(HermesParser)

(
    LongcatParserReasoningAdapter,
    LongcatParserToolAdapter,
) = make_adapters(LongcatParser)
