# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.reasoning.abs_reasoning_parsers import ReasoningParser, ReasoningParserManager

__all__ = [
    "ReasoningParser",
    "ReasoningParserManager",
]
"""
Register a lazy module mapping.

Example:
    ReasoningParserManager.register_lazy_module(
        name="qwen3",
        module_path="vllm.reasoning.qwen3_engine_reasoning_parser",
        class_name="Qwen3ParserReasoningAdapter",
    )
"""


_REASONING_PARSERS_TO_REGISTER = {
    "deepseek_r1": (  # name
        "deepseek_r1_reasoning_parser",  # filename
        "DeepSeekR1ReasoningParser",  # class_name
    ),
    "deepseek_v3": (
        "deepseek_v3_reasoning_parser",
        "DeepSeekV3ReasoningParser",
    ),
    "deepseek_v4": (
        "deepseek_v4_engine_reasoning_parser",
        "DeepSeekV4ParserReasoningAdapter",
    ),
    "deepseek_v41": (
        "deepseek_v41_engine_reasoning_parser",
        "DeepSeekV41ParserReasoningAdapter",
    ),
    "ergo": (
        "ergo_engine_reasoning_parser",
        "ErgoParserReasoningAdapter",
    ),
    "poolside_v1": (
        "poolside_v1_reasoning_parser",
        "PoolsideV1ReasoningParser",
    ),
    "cohere_command3": (
        "cohere_command_reasoning_parser",
        "CohereCommand3ReasoningParser",
    ),
    "cohere_command4": (
        "cohere_command_reasoning_parser",
        "CohereCommand4ReasoningParser",
    ),
    "ernie45": (
        "ernie45_reasoning_parser",
        "Ernie45ReasoningParser",
    ),
    "gemma4": (
        "gemma4_engine_reasoning_parser",
        "Gemma4ParserReasoningAdapter",
    ),
    "glm45": (
        "glm47_moe_reasoning_parser",
        "Glm47MoeParserReasoningAdapter",
    ),
    "glm47": (
        "glm47_moe_reasoning_parser",
        "Glm47MoeParserReasoningAdapter",
    ),
    "ling3": (
        "ling3_reasoning_parser",
        "Ling3ParserReasoningAdapter",
    ),
    "openai_gptoss": (
        "gptoss_reasoning_parser",
        "GptOssReasoningParser",
    ),
    "granite": (
        "granite_reasoning_parser",
        "GraniteReasoningParser",
    ),
    "granite_thinking_parser": (
        "granite_thinking_engine_reasoning_parser",
        "GraniteThinkingParserReasoningAdapter",
    ),
    "hf": (
        "response_template_reasoning_parser",
        "ResponseTemplateReasoningParser",
    ),
    "beam": (
        "beam_reasoning_parser",
        "BeamReasoningParser",
    ),
    "holo2": (
        "deepseek_v3_reasoning_parser",
        "DeepSeekV3ReasoningWithThinkingParser",
    ),
    "hunyuan_a13b": (
        "hunyuan_a13b_reasoning_parser",
        "HunyuanA13BReasoningParser",
    ),
    "hy_v3": (
        "hy_v3_reasoning_parser",
        "HYV3ReasoningParser",
    ),
    "hy_v4": (
        "hy_v4_reasoning_parser",
        "HYV4ReasoningParser",
    ),
    "hyperclovax_seed_think_14b": (
        "hyperclovax_seed_think_14b_reasoning_parser",
        "HyperCLOVAXSeedThink14BReasoningParser",
    ),
    "kimi_k2": (
        "kimi_k2_reasoning_parser",
        "KimiK2ReasoningParser",
    ),
    "kimi_k3": (
        "kimi_k3_reasoning_parser",
        "KimiK3ReasoningParser",
    ),
    "k2_horizon": (
        "k2_horizon_reasoning_parser",
        "K2HorizonReasoningParser",
    ),
    "mimo": (
        "mimo_engine_reasoning_parser",
        "MiMoParserReasoningAdapter",
    ),
    "minicpmv": (
        "minicpmv_reasoning_parser",
        "MiniCPMVParserReasoningAdapter",
    ),
    "minimax_m2": (
        "minimax_m2_reasoning_parser",
        "MiniMaxM2ReasoningParser",
    ),
    "minimax_m2_append_think": (
        "minimax_m2_reasoning_parser",
        "MiniMaxM2AppendThinkReasoningParser",
    ),
    "minimax_m3": (
        "minimax_m3_reasoning_parser",
        "MiniMaxM3ReasoningParser",
    ),
    "mistral": (
        "mistral_reasoning_parser",
        "MistralParserReasoningAdapter",
    ),
    "nemotron_v3": (
        "nemotron_v3_engine_reasoning_parser",
        "NemotronV3ParserReasoningAdapter",
    ),
    "olmo3": (
        "olmo3_reasoning_parser",
        "Olmo3ReasoningParser",
    ),
    "plamo3": (
        "plamo3_engine_reasoning_parser",
        "Plamo3ParserReasoningAdapter",
    ),
    "muse": (
        "muse_engine_reasoning_parser",
        "MuseEngineReasoningParser",
    ),
    "muse_glimmer": (
        "muse_glimmer_reasoning_parser",
        "MuseGlimmerReasoningParser",
    ),
    # Alias of "muse".
    "musespark": (
        "muse_engine_reasoning_parser",
        "MuseEngineReasoningParser",
    ),
    "qwen3": (
        "qwen3_engine_reasoning_parser",
        "Qwen3ParserReasoningAdapter",
    ),
    "qwen4": (
        "qwen4_engine_reasoning_parser",
        "Qwen4ParserReasoningAdapter",
    ),
    "ripple": (
        "ripple_engine_reasoning_parser",
        "RippleParserReasoningAdapter",
    ),
    "seed_oss": (
        "seed_oss_engine_reasoning_parser",
        "SeedOssParserReasoningAdapter",
    ),
    "step3": (
        "step3_reasoning_parser",
        "Step3ReasoningParser",
    ),
    "step3p5": (
        "step3p5_engine_reasoning_parser",
        "Step3p5ParserReasoningAdapter",
    ),
    "step5": (
        "deepseek_r1_reasoning_parser",
        "DeepSeekR1ReasoningParser",
    ),
    "inkling": (
        "inkling_reasoning_parser",
        "InklingParserReasoningAdapter",
    ),
    "intellect4": (
        "intellect4_reasoning_parser",
        "Intellect4ReasoningParser",
    ),
    "zaya": (
        "zaya_engine_reasoning_parser",
        "ZayaParserReasoningAdapter",
    ),
}


def register_lazy_reasoning_parsers():
    for name, (file_name, class_name) in _REASONING_PARSERS_TO_REGISTER.items():
        module_path = f"vllm.reasoning.{file_name}"
        ReasoningParserManager.register_lazy_module(name, module_path, class_name)


register_lazy_reasoning_parsers()
