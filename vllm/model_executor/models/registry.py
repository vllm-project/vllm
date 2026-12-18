# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Whenever you add an architecture to this page, please also update
`tests/models/registry.py` with example HuggingFace models for it.

Each entry is `architecture: (module, class, ModelInfo)`, or a dict of
platform -> ModelInfo where the family loads another class there; the
declaration says what the class supports and `test_registry_imports` checks it.
"""

import importlib
from abc import ABC, abstractmethod
from collections.abc import Set
from dataclasses import dataclass, field
from functools import lru_cache

import torch.nn as nn
import transformers
from transformers.models.auto.modeling_auto import MODEL_MAPPING_NAMES

from vllm.config import (
    ModelConfig,
    iter_architecture_defaults,
    try_match_architecture_defaults,
)
from vllm.logger import init_logger
from vllm.models.model_info import ModelInfo
from vllm.transformers_utils.dynamic_module import try_get_class_from_dynamic_module

logger = init_logger(__name__)

_TEXT_GENERATION_MODELS = {
    # [Decoder-only]
    "AfmoeForCausalLM": (
        "afmoe",
        "AfmoeForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "AliceAIForCausalLM": (
        "alice_ai",
        "AliceAIForCausalLM",
        ModelInfo(features={"eplb", "lora"}, kind="hybrid", has_inner_state=True),
    ),
    "ApertusForCausalLM": (
        "apertus",
        "ApertusForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "BailingMoeForCausalLM": (
        "bailing_moe",
        "BailingMoeForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "BailingMoeV2ForCausalLM": (
        "bailing_moe",
        "BailingMoeV2ForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "BailingMoeV2_5ForCausalLM": (
        "bailing_moe_linear",
        "BailingMoeV25ForCausalLM",
        ModelInfo(features={"pp"}, kind="hybrid", has_inner_state=True),
    ),
    "BailingMoeV3ForCausalLM": (
        "bailing_moe_v3",
        "BailingMoeV3ForCausalLM",
        ModelInfo(features={"pp"}, kind="hybrid", has_inner_state=True),
    ),
    "BeamForCausalLM": (
        "vllm.models.beam",
        "BeamForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "BloomForCausalLM": ("bloom", "BloomForCausalLM", ModelInfo(features={"pp"})),
    "ChatGLMModel": (
        "chatglm",
        "ChatGLMForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "ChatGLMForConditionalGeneration": (
        "chatglm",
        "ChatGLMForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "CohereForCausalLM": (
        "commandr",
        "CohereForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "Cohere2ForCausalLM": (
        "commandr",
        "CohereForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "Cohere2MoeForCausalLM": (
        "cohere2_moe",
        "Cohere2MoeForCausalLM",
        ModelInfo(features={"pp"}),
    ),
    "DeciLMForCausalLM": (
        "nemotron_nas",
        "DeciLMForCausalLM",
        ModelInfo(features={"lora", "pp"}, has_noops=True),
    ),
    "DeepseekForCausalLM": (
        "deepseek_v2",
        "DeepseekForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "DeepseekV2ForCausalLM": (
        "deepseek_v2",
        "DeepseekV2ForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "DeepseekV3ForCausalLM": (
        "deepseek_v2",
        "DeepseekV3ForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "DeepseekV32ForCausalLM": (
        "vllm.models.deepseek_v32",
        "DeepseekV32ForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}, indexer_kv_dtype="fp8"),
    ),
    "DeepseekV4ForCausalLM": (
        "vllm.models.deepseek_v4",
        "DeepseekV4ForCausalLM",
        {
            "cuda": ModelInfo(
                features={"eplb", "lora", "pp"},
                indexer_kv_dtype="fp8",
                inputs={"raw_tokens"},
            ),
            "rocm": ModelInfo(features={"pp"}, indexer_kv_dtype="fp8"),
            "xpu": ModelInfo(features={"lora", "pp"}, indexer_kv_dtype="fp8"),
            "cpu": ModelInfo(features={"pp"}, indexer_kv_dtype="fp8"),
        },
    ),
    "DomynEdgeForCausalLM": ("domyn_edge", "DomynEdgeForCausalLM", ModelInfo()),
    "DoryForCausalLM": ("dory", "DoryForCausalLM", ModelInfo()),
    "ErgoForCausalLM": (
        "vllm.models.ergo",
        "ErgoForCausalLM",
        ModelInfo(features={"eplb"}),
    ),
    "Ernie4_5_MoeForCausalLM": (
        "ernie45_moe",
        "Ernie4_5_MoeForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "Exaone4ForCausalLM": (
        "exaone4",
        "Exaone4ForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "ExaoneMoeForCausalLM": (
        "exaone_moe",
        "ExaoneMoeForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "ExaoneMoEForCausalLM": (
        "exaone_moe",
        "ExaoneMoeForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "FalconForCausalLM": ("falcon", "FalconForCausalLM", ModelInfo(features={"pp"})),
    "FalconH1ForCausalLM": (
        "falcon_h1",
        "FalconH1ForCausalLM",
        ModelInfo(features={"lora", "pp"}, kind="hybrid", has_inner_state=True),
    ),
    "FlintForCausalLM": (
        "vllm.models.flint",
        "FlintForCausalLM",
        ModelInfo(features={"pp"}),
    ),
    "Gemma2ForCausalLM": (
        "gemma2",
        "Gemma2ForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "Gemma3ForCausalLM": (
        "gemma3",
        "Gemma3ForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "Rnj1ForCausalLM": ("rnj1", "Rnj1ForCausalLM", ModelInfo(features={"lora", "pp"})),
    "Gemma3nForCausalLM": ("gemma3n", "Gemma3nForCausalLM", ModelInfo()),
    "Gemma4ForCausalLM": (
        "gemma4",
        "Gemma4ForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "Qwen3NextForCausalLM": (
        "qwen3_next",
        "Qwen3NextForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}, kind="hybrid", has_inner_state=True),
    ),
    "Qwen4ExpForCausalLM": (
        "vllm.models.qwen4_exp",
        "Qwen4ExpForCausalLM",
        {
            "cuda": ModelInfo(
                features={"eplb", "hc_sp", "lora", "pp", "replayssm"},
                kind="hybrid",
                has_inner_state=True,
                indexer_kv_dtype="bf16",
                inputs={"raw_tokens"},
            ),
            "cpu": ModelInfo(
                features={"eplb", "pp"},
                kind="hybrid",
                has_inner_state=True,
                indexer_kv_dtype="bf16",
                inputs={"raw_tokens"},
            ),
        },
    ),
    "Glm4ForCausalLM": ("glm4", "Glm4ForCausalLM", ModelInfo(features={"lora", "pp"})),
    "Glm4MoeForCausalLM": (
        "glm4_moe",
        "Glm4MoeForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "Glm4MoeLiteForCausalLM": (
        "glm4_moe_lite",
        "Glm4MoeLiteForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "GlmMoeDsaForCausalLM": (
        "vllm.models.deepseek_v32",
        "GlmMoeDsaForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}, indexer_kv_dtype="fp8"),
    ),
    "Glm5NextForCausalLM": (
        "vllm.models.glm5next",
        "Glm5NextForCausalLM",
        ModelInfo(
            features={"eplb", "pp"},
            kind="hybrid",
            has_inner_state=True,
            indexer_kv_dtype="fp8",
        ),
    ),
    "GptOssForCausalLM": (
        "gpt_oss",
        "GptOssForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "GPT2LMHeadModel": ("gpt2", "GPT2LMHeadModel", ModelInfo(features={"pp"})),
    "GraniteForCausalLM": (
        "granite",
        "GraniteForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "GraniteMoeForCausalLM": (
        "granitemoe",
        "GraniteMoeForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "GraniteMoeHybridForCausalLM": (
        "granitemoehybrid",
        "GraniteMoeHybridForCausalLM",
        ModelInfo(features={"lora", "pp"}, kind="hybrid", has_inner_state=True),
    ),
    "GraniteMoeSharedForCausalLM": (
        "granitemoeshared",
        "GraniteMoeSharedForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "GraniteMoeSWAForCausalLM": (
        "granitemoeshared",
        "GraniteMoeSharedForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "GraniteSWAForCausalLM": (
        "granite",
        "GraniteForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "HrmTextForCausalLM": ("hrm_text", "HrmTextForCausalLM", ModelInfo()),
    "HYV3ForCausalLM": ("hy_v3", "HYV3ForCausalLM", ModelInfo(features={"lora", "pp"})),
    "HYV4ForCausalLM": (
        "vllm.models.hy_v4",
        "HYV4ForCausalLM",
        ModelInfo(features={"lora", "pp"}, indexer_kv_dtype="fp8"),
    ),
    "HYV4FlashForCausalLM": (
        "vllm.models.hy_v4_flash",
        "HYV4FlashForCausalLM",
        ModelInfo(features={"lora", "pp"}, inputs={"raw_tokens"}),
    ),
    "HCXVisionV2ForCausalLM": (
        "hyperclovax_vision_v2",
        "HCXVisionV2ForCausalLM",
        ModelInfo(features={"multimodal", "pp"}),
    ),
    "HyperCLOVAXForCausalLM": (
        "hyperclovax",
        "HyperCLOVAXForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "InternLM2ForCausalLM": (
        "internlm2",
        "InternLM2ForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "IQuestLoopCoderForCausalLM": (
        "iquest_loopcoder",
        "IQuestLoopCoderForCausalLM",
        ModelInfo(),
    ),
    "K2HorizonForCausalLM": (
        "k2_horizon",
        "K2HorizonForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "KimiLinearForCausalLM": (
        "vllm.models.kimi_k3",
        "KimiLinearForCausalLM",
        {
            "cuda": ModelInfo(
                features={"eplb", "pp", "replayssm"},
                kind="hybrid",
                has_inner_state=True,
            ),
            "rocm": ModelInfo(
                features={"eplb", "pp"}, kind="hybrid", has_inner_state=True
            ),
            "xpu": ModelInfo(
                features={"eplb", "pp"}, kind="hybrid", has_inner_state=True
            ),
        },
    ),
    "Lfm2ForCausalLM": (
        "lfm2",
        "Lfm2ForCausalLM",
        ModelInfo(features={"lora", "pp"}, kind="hybrid", has_inner_state=True),
    ),
    "Lfm2MoeForCausalLM": (
        "lfm2_moe",
        "Lfm2MoeForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}, kind="hybrid", has_inner_state=True),
    ),
    "Lfm3ForCausalLM": (
        "lfm3",
        "Lfm3ForCausalLM",
        ModelInfo(features={"lora", "pp"}, kind="hybrid", has_inner_state=True),
    ),
    "LagunaForCausalLM": (
        "laguna",
        "LagunaForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "Llama4ForCausalLM": (
        "llama4",
        "Llama4ForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "LongcatFlashForCausalLM": (
        "longcat_flash",
        "LongcatFlashForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "LongcatFlashNgramForCausalLM": (
        "longcat_flash_ngram",
        "LongcatFlashNgramForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "Mamba2ForCausalLM": (
        "mamba2",
        "Mamba2ForCausalLM",
        ModelInfo(kind="attention_free", has_inner_state=True),
    ),
    "MiniCPM5MoEForCausalLM": (
        "vllm.models.minicpm5_moe",
        "MiniCPM5MoEForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "MiniCPMForCausalLM": (
        "minicpm",
        "MiniCPMForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "MiniCPM3ForCausalLM": (
        "minicpm3",
        "MiniCPM3ForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "MiniMaxM2ForCausalLM": (
        "minimax_m2",
        "MiniMaxM2ForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "MiniMaxM3SparseForCausalLM": (
        "vllm.models.minimax_m3",
        "MiniMaxM3SparseForCausalLM",
        ModelInfo(features={"pp"}, indexer_kv_dtype="bf16"),
    ),
    "InklingForCausalLM": (
        "vllm.models.inkling",
        "InklingForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "InklingForConditionalGeneration": (
        "vllm.models.inkling",
        "InklingForConditionalGeneration",
        ModelInfo(features={"lora", "multimodal", "pp"}),
    ),
    "Ministral3ForCausalLM": (
        "mistral",
        "MistralForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "MistralForCausalLM": (
        "mistral",
        "MistralForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "MistralLarge3ForCausalLM": (
        "mistral_large_3",
        "MistralLarge3ForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "MistralLarge4ForCausalLM": (
        "vllm.models.mistral.mistral_large4",
        "MistralLarge4ForCausalLM",
        ModelInfo(indexer_kv_dtype="fp8"),
    ),
    "MistralLarge5ForCausalLM": (
        "vllm.models.mistral.mistral_large5",
        "MistralLarge5ForCausalLM",
        ModelInfo(
            features={"eplb", "pp"},
            kind="hybrid",
            has_inner_state=True,
            indexer_kv_dtype="fp8",
        ),
    ),
    "MistralLarge5MTP": (
        "vllm.models.mistral.mistral_large5",
        "MistralLarge5MTP",
        ModelInfo(),
    ),
    "MixtralForCausalLM": (
        "mixtral",
        "MixtralForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "MiMoForCausalLM": ("mimo", "MiMoForCausalLM", ModelInfo(features={"lora", "pp"})),
    "MiMoV2FlashForCausalLM": (
        "mimo_v2",
        "MiMoV2FlashForCausalLM",
        ModelInfo(features={"eplb", "pp"}),
    ),
    "MiMoV2ForCausalLM": (
        "mimo_v2",
        "MiMoV2ForCausalLM",
        ModelInfo(features={"eplb", "pp"}),
    ),
    "NemotronForCausalLM": (
        "nemotron",
        "NemotronForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "NemotronForDecision": (
        "nemotron_decision",
        "NemotronForDecision",
        ModelInfo(features={"lora", "pp"}),
    ),
    "NemotronHForCausalLM": (
        "vllm.models.nemotron_h",
        "NemotronHForCausalLM",
        ModelInfo(
            features={"eplb", "lora", "pp", "replayssm"},
            kind="hybrid",
            has_inner_state=True,
        ),
    ),
    "NemotronHPuzzleForCausalLM": (
        "vllm.models.nemotron_h",
        "NemotronHForCausalLM",
        ModelInfo(
            features={"eplb", "lora", "pp", "replayssm"},
            kind="hybrid",
            has_inner_state=True,
        ),
    ),
    "NemotronLabsDiffusionForCausalLM": (
        "nemotron_dllm",
        "NemotronLabsDiffusionForBlockDiffusion",
        ModelInfo(features={"pp"}),
    ),
    "NemotronLabsDiffusionModel": (
        "nemotron_dllm",
        "NemotronLabsDiffusionForBlockDiffusion",
        ModelInfo(features={"pp"}),
    ),
    "MuseGlimmerForCausalLM": (
        "muse_glimmer",
        "MuseGlimmerForCausalLM",
        ModelInfo(features={"lora", "multimodal", "pp"}),
    ),
    "OlmoHybridForCausalLM": (
        "olmo_hybrid",
        "OlmoHybridForCausalLM",
        ModelInfo(features={"lora", "pp"}, kind="hybrid", has_inner_state=True),
    ),
    "OPTForCausalLM": ("opt", "OPTForCausalLM", ModelInfo(features={"lora", "pp"})),
    "OrionForCausalLM": ("orion", "OrionForCausalLM", ModelInfo(features={"pp"})),
    "PanguEmbeddedForCausalLM": (
        "openpangu",
        "PanguEmbeddedForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "PanguProMoEV2ForCausalLM": (
        "openpangu",
        "PanguProMoEV2ForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "PanguUltraMoEForCausalLM": (
        "openpangu",
        "PanguUltraMoEForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "PhiMoEForCausalLM": (
        "phimoe",
        "PhiMoEForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "Plamo3ForCausalLM": (
        "plamo3",
        "Plamo3ForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "Qwen3ForCausalLM": (
        "qwen3",
        "Qwen3ForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "Qwen3MoeForCausalLM": (
        "qwen3_moe",
        "Qwen3MoeForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "Qwen3_5ForCausalLM": (
        "vllm.models.qwen3_5",
        "Qwen3_5ForCausalLM",
        {
            "cuda": ModelInfo(
                features={"lora", "pp", "replayssm"},
                kind="hybrid",
                has_inner_state=True,
            ),
            "xpu": ModelInfo(
                features={"lora", "pp"}, kind="hybrid", has_inner_state=True
            ),
        },
    ),
    "Qwen3_5MoeForCausalLM": (
        "vllm.models.qwen3_5",
        "Qwen3_5MoeForCausalLM",
        {
            "cuda": ModelInfo(
                features={"eplb", "lora", "pp", "replayssm"},
                kind="hybrid",
                has_inner_state=True,
            ),
            "xpu": ModelInfo(
                features={"eplb", "lora", "pp"}, kind="hybrid", has_inner_state=True
            ),
        },
    ),
    "RicursiveForCausalLM": (
        "ricursive",
        "RicursiveForCausalLM",
        ModelInfo(features={"pp"}),
    ),
    "Step1ForCausalLM": ("step1", "Step1ForCausalLM", ModelInfo(features={"pp"})),
    "Step3TextForCausalLM": (
        "step3_text",
        "Step3TextForCausalLM",
        ModelInfo(features={"pp"}),
    ),
    "Step3p5ForCausalLM": (
        "step3p5",
        "Step3p5ForCausalLM",
        ModelInfo(features={"eplb", "pp"}),
    ),
    "Step5ForCausalLM": (
        "vllm.models.step5",
        "Step5ForCausalLM",
        {
            "cuda": ModelInfo(features={"eplb", "lora", "pp"}),
            "rocm": ModelInfo(features={"eplb", "pp"}),
        },
    ),
    "SolarForCausalLM": (
        "solar",
        "SolarForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "UnlimitedOCR2TextForCausalLM": (
        "unlimited_ocr",
        "UnlimitedOCR2TextForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "Zamba2ForCausalLM": (
        "zamba2",
        "Zamba2ForCausalLM",
        ModelInfo(kind="hybrid", has_inner_state=True),
    ),
    "ZayaForCausalLM": (
        "vllm.models.zaya",
        "ZayaForCausalLM",
        ModelInfo(kind="hybrid", has_inner_state=True),
    ),
}

_EMBEDDING_MODELS = {
    # [Text-only]
    "BertModel": (
        "bert",
        "BertEmbeddingModel",
        ModelInfo(features={"lora"}, tasks={"pooling"}, seq_pooling="CLS"),
    ),
    "BertForMaskedLM": (
        "bert",
        "BertForMaskedLM",
        ModelInfo(tasks={"pooling"}, attn_type="encoder_only"),
    ),
    "BertSpladeSparseEmbeddingModel": (
        "bert",
        "BertSpladeSparseEmbeddingModel",
        ModelInfo(features={"lora"}, tasks={"pooling"}, seq_pooling="CLS"),
    ),
    "BgeM3EmbeddingModel": (
        "roberta",
        "BgeM3EmbeddingModel",
        ModelInfo(features={"lora"}, tasks={"pooling"}, seq_pooling="CLS"),
    ),
    "DeciLMForCausalLM": (
        "nemotron_nas",
        "DeciLMForCausalLM",
        ModelInfo(features={"lora", "pp"}, has_noops=True),
    ),
    "DeepseekV3BidirectionalModel": (
        "deepseek_v2",
        "DeepseekV3ForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "Gemma2Model": ("gemma2", "Gemma2ForCausalLM", ModelInfo(features={"lora", "pp"})),
    "Gemma3TextModel": ("gemma3", "Gemma3Model", ModelInfo(tasks=set())),
    "GteNewModel": (
        "bert_with_rope",
        "GteNewModel",
        ModelInfo(features={"lora"}, tasks=set(), seq_pooling="CLS"),
    ),
    "Lfm2BidirectionalModel": (
        "lfm2",
        "Lfm2BidirectionalModel",
        ModelInfo(tasks={"pooling"}, seq_pooling="CLS", attn_type="encoder_only"),
    ),
    "LlamaBidirectionalModel": (
        "llama",
        "LlamaBidirectionalModel",
        ModelInfo(features={"lora", "pp"}, tasks={"generate", "pooling"}),
    ),
    "ModernBertModel": (
        "modernbert",
        "ModernBertModel",
        ModelInfo(features={"lora"}, tasks=set(), seq_pooling="CLS"),
    ),
    "NomicBertModel": (
        "bert_with_rope",
        "NomicBertModel",
        ModelInfo(features={"lora"}, tasks=set(), seq_pooling="CLS"),
    ),
    "RobertaForMaskedLM": (
        "roberta",
        "RobertaEmbeddingModel",
        ModelInfo(features={"lora"}, tasks={"pooling"}, seq_pooling="CLS"),
    ),
    "RobertaModel": (
        "roberta",
        "RobertaEmbeddingModel",
        ModelInfo(features={"lora"}, tasks={"pooling"}, seq_pooling="CLS"),
    ),
    "VoyageQwen3BidirectionalEmbedModel": (
        "voyage",
        "VoyageQwen3BidirectionalEmbedModel",
        ModelInfo(features={"lora"}, tasks=set()),
    ),
    "XLMRobertaModel": (
        "roberta",
        "RobertaEmbeddingModel",
        ModelInfo(features={"lora"}, tasks={"pooling"}, seq_pooling="CLS"),
    ),
    # [Multimodal]
    "CLIPModel": (
        "clip",
        "CLIPEmbeddingModel",
        ModelInfo(features={"mm_device_normalize", "multimodal"}, tasks={"pooling"}),
    ),
    "ColPaliForRetrieval": (
        "colpali",
        "ColPaliModel",
        ModelInfo(
            features={"lora", "multimodal", "pp"},
            tasks={"generate", "pooling"},
            score_type="late-interaction",
            seq_pooling="CLS",
        ),
    ),
    "EmbeddingGemma2Model": (
        "embedding_gemma2",
        "EmbeddingGemma2Model",
        ModelInfo(
            features={"mm_device_normalize", "multimodal"},
            tasks={"pooling"},
            seq_pooling="MEAN",
        ),
    ),
    "KananaVDecideModel": (
        "kanana_v_decide",
        "KananaVDecideModel",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            },
            tasks={"generate", "pooling"},
            video_pruning_methods=(
                "evs",
                "vidcom2",
            ),
        ),
    ),
    "LlamaNemotronVLModel": (
        "nemotron_vl",
        "LlamaNemotronVLForEmbedding",
        ModelInfo(
            features={"lora", "mm_device_normalize", "multimodal", "pp"},
            tasks={"generate", "pooling"},
        ),
    ),
    "LlavaNextForConditionalGeneration": (
        "llava_next",
        "LlavaNextForConditionalGeneration",
        ModelInfo(features={"lora", "mm_device_normalize", "multimodal", "pp"}),
    ),
    "MistralContrastiveModel": (
        "vllm.models.mistral.clipstral",
        "MistralContrastiveEmbeddingModel",
        ModelInfo(features={"multimodal"}, tasks={"pooling"}),
    ),
    "Phi3VForCausalLM": (
        "phi3v",
        "Phi3VForCausalLM",
        ModelInfo(features={"multimodal", "pp"}),
    ),
    "Qwen2VLForConditionalGeneration": (
        "qwen2_vl",
        "Qwen2VLForConditionalGeneration",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            }
        ),
    ),
    "SiglipModel": (
        "siglip",
        "SiglipEmbeddingModel",
        ModelInfo(
            features={"mm_device_normalize", "multimodal"},
            tasks={"pooling"},
            seq_pooling="CLS",
        ),
    ),
    "Siglip2Model": (
        "siglip2",
        "Siglip2EmbeddingModel",
        ModelInfo(features={"multimodal"}, tasks={"pooling"}, seq_pooling="CLS"),
    ),
    # Technically Terratorch models work on images, both in
    # input and output. I am adding it here because it piggy-backs on embedding
    # models for the time being.
    "Terratorch": (
        "terratorch",
        "Terratorch",
        ModelInfo(
            features={"multimodal"},
            tasks={"pooling"},
            kind="attention_free",
            inputs={"mm_raw_only"},
        ),
    ),
}

_LATE_INTERACTION_MODELS = {
    # [Text-only]
    "HF_ColBERT": (
        "colbert",
        "ColBERTModel",
        ModelInfo(
            features={"lora"},
            tasks={"pooling"},
            score_type="late-interaction",
            seq_pooling="CLS",
        ),
    ),
    "ColBERTModernBertModel": (
        "colbert",
        "ColBERTModernBertModel",
        ModelInfo(tasks={"pooling"}, score_type="late-interaction", seq_pooling="CLS"),
    ),
    "ColBERTJinaRobertaModel": (
        "colbert",
        "ColBERTJinaRobertaModel",
        ModelInfo(tasks={"pooling"}, score_type="late-interaction", seq_pooling="CLS"),
    ),
    "ColBERTLfm2Model": (
        "colbert",
        "ColBERTLfm2Model",
        ModelInfo(
            tasks={"pooling"},
            score_type="late-interaction",
            seq_pooling="CLS",
            kind="hybrid",
            has_inner_state=True,
        ),
    ),
    "JinaForRanking": (
        "jina",
        "JinaForRanking",
        ModelInfo(tasks={"pooling"}, score_type="late-interaction"),
    ),
    # [Multimodal]
    "ColModernVBertForRetrieval": (
        "colmodernvbert",
        "ColModernVBertForRetrieval",
        ModelInfo(
            features={"multimodal"},
            tasks={"pooling"},
            score_type="late-interaction",
            seq_pooling="CLS",
        ),
    ),
    "ColUltraVBertForRetrieval": (
        "colultravbert",
        "ColUltraVBertForRetrieval",
        ModelInfo(
            features={"multimodal"},
            tasks={"pooling"},
            score_type="late-interaction",
            seq_pooling="CLS",
        ),
    ),
    "ColPaliForRetrieval": (
        "colpali",
        "ColPaliModel",
        ModelInfo(
            features={"lora", "multimodal", "pp"},
            tasks={"generate", "pooling"},
            score_type="late-interaction",
            seq_pooling="CLS",
        ),
    ),
    # Inferred by Transformers for ModernVBERT checkpoints without `architectures`
    "ModernVBertModel": (
        "colmodernvbert",
        "ColModernVBertForRetrieval",
        ModelInfo(
            features={"multimodal"},
            tasks={"pooling"},
            score_type="late-interaction",
            seq_pooling="CLS",
        ),
    ),
    # Declared by ColUltraVBERT checkpoints since native Transformers support
    "UltraVBertModel": (
        "colultravbert",
        "ColUltraVBertForRetrieval",
        ModelInfo(
            features={"multimodal"},
            tasks={"pooling"},
            score_type="late-interaction",
            seq_pooling="CLS",
        ),
    ),
    "ColQwen3": (
        "colqwen3",
        "ColQwen3Model",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            },
            tasks={"generate", "pooling"},
            score_type="late-interaction",
            seq_pooling="CLS",
            video_pruning_methods=(
                "evs",
                "vidcom2",
            ),
        ),
    ),
    "OpsColQwen3Model": (
        "colqwen3",
        "ColQwen3Model",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            },
            tasks={"generate", "pooling"},
            score_type="late-interaction",
            seq_pooling="CLS",
            video_pruning_methods=(
                "evs",
                "vidcom2",
            ),
        ),
    ),
    "ColQwen3_5": (
        "colqwen3_5",
        "ColQwen3_5Model",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
                "replayssm",
            },
            tasks={"generate", "pooling"},
            score_type="late-interaction",
            seq_pooling="CLS",
            kind="hybrid",
            video_pruning_methods=(
                "evs",
                "vidcom2",
            ),
        ),
    ),
    "OmniEVIEBackbone": (
        "omnievie",
        "OmniEVIEBackbone",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
                "replayssm",
            },
            tasks={"generate", "pooling"},
            score_type="late-interaction",
            seq_pooling="CLS",
            kind="hybrid",
            video_pruning_methods=(
                "evs",
                "vidcom2",
            ),
        ),
    ),
    "Qwen3VLNemotronEmbedModel": (
        "colqwen3",
        "ColQwen3Model",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            },
            tasks={"generate", "pooling"},
            score_type="late-interaction",
            seq_pooling="CLS",
            video_pruning_methods=(
                "evs",
                "vidcom2",
            ),
        ),
    ),
}

_REWARD_MODELS = {
    "InternLM2ForRewardModel": (
        "internlm2",
        "InternLM2ForRewardModel",
        ModelInfo(features={"lora", "pp"}, tasks={"generate", "pooling"}),
    ),
    "Qwen2ForRewardModel": (
        "qwen2_rm",
        "Qwen2ForRewardModel",
        ModelInfo(features={"lora", "pp"}, tasks={"pooling"}),
    ),
    "Qwen2ForProcessRewardModel": (
        "qwen2_rm",
        "Qwen2ForProcessRewardModel",
        ModelInfo(features={"lora", "pp"}, tasks={"pooling"}, tok_pooling="STEP"),
    ),
}

_TOKEN_CLASSIFICATION_MODELS = {
    "BertForTokenClassification": (
        "bert",
        "BertForTokenClassification",
        ModelInfo(features={"lora"}, tasks={"pooling"}, attn_type="encoder_only"),
    ),
    "ClefFlashForJointSchema": (
        "clef_flash",
        "ClefFlashForJointSchema",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
                "replayssm",
            },
            tasks={"generate", "pooling"},
            kind="hybrid",
            video_pruning_methods=(
                "evs",
                "vidcom2",
            ),
        ),
    ),
    "ClefOmniForJointSchema": (
        "clef_omni",
        "ClefOmniForJointSchema",
        ModelInfo(
            features={"lora", "mm_device_normalize", "multimodal", "pp"},
            tasks={"generate", "pooling", "transcription"},
        ),
    ),
    "ModernBertForTokenClassification": (
        "modernbert",
        "ModernBertForTokenClassification",
        ModelInfo(tasks={"pooling"}, attn_type="encoder_only"),
    ),
    "OpenAIPrivacyFilterForTokenClassification": (
        "openai_privacy_filter",
        "OpenAIPrivacyFilterForTokenClassification",
        ModelInfo(tasks={"pooling"}, attn_type="encoder_only"),
    ),
    "Qwen3ASRForcedAlignerForTokenClassification": (
        "qwen3_asr_forced_aligner",
        "Qwen3ASRForcedAlignerForTokenClassification",
        ModelInfo(
            features={"lora", "multimodal", "pp"},
            tasks={"generate", "pooling", "transcription"},
        ),
    ),
    "RobertaForTokenClassification": (
        "roberta",
        "RobertaForTokenClassification",
        ModelInfo(tasks={"pooling"}, attn_type="encoder_only"),
    ),
    "XLMRobertaForTokenClassification": (
        "roberta",
        "RobertaForTokenClassification",
        ModelInfo(tasks={"pooling"}, attn_type="encoder_only"),
    ),
}

_SEQUENCE_CLASSIFICATION_MODELS = {
    "BertForSequenceClassification": (
        "bert",
        "BertForSequenceClassification",
        ModelInfo(
            features={"lora"},
            tasks={"pooling"},
            score_type="cross-encoder",
            seq_pooling="CLS",
        ),
    ),
    "GPT2ForSequenceClassification": (
        "gpt2",
        "GPT2ForSequenceClassification",
        ModelInfo(tasks={"pooling"}, score_type="cross-encoder"),
    ),
    "GteForSequenceClassification": (
        "bert_with_rope",
        "GteForSequenceClassification",
        ModelInfo(
            features={"lora"},
            tasks={"pooling"},
            score_type="cross-encoder",
            seq_pooling="CLS",
        ),
    ),
    "GteNewForSequenceClassification": (
        "bert_with_rope",
        "GteNewForSequenceClassification",
        ModelInfo(
            features={"lora"},
            tasks={"pooling"},
            score_type="cross-encoder",
            seq_pooling="CLS",
        ),
    ),
    "LlamaBidirectionalForSequenceClassification": (
        "llama",
        "LlamaBidirectionalForSequenceClassification",
        ModelInfo(
            features={"lora", "pp"},
            tasks={"generate", "pooling"},
            score_type="cross-encoder",
        ),
    ),
    "ModernBertForSequenceClassification": (
        "modernbert",
        "ModernBertForSequenceClassification",
        ModelInfo(tasks={"pooling"}, score_type="cross-encoder", seq_pooling="CLS"),
    ),
    "RobertaForSequenceClassification": (
        "roberta",
        "RobertaForSequenceClassification",
        ModelInfo(
            features={"lora"},
            tasks={"pooling"},
            score_type="cross-encoder",
            seq_pooling="CLS",
        ),
    ),
    "XLMRobertaForSequenceClassification": (
        "roberta",
        "RobertaForSequenceClassification",
        ModelInfo(
            features={"lora"},
            tasks={"pooling"},
            score_type="cross-encoder",
            seq_pooling="CLS",
        ),
    ),
    # [Multimodal]
    "D3ForSequenceClassification": (
        "d3",
        "D3ForSequenceClassification",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
                "replayssm",
            },
            tasks={"generate", "pooling"},
            score_type="cross-encoder",
            kind="hybrid",
            video_pruning_methods=(
                "evs",
                "vidcom2",
            ),
        ),
    ),
    "JinaVLForRanking": (
        "jina_vl",
        "JinaVLForSequenceClassification",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            },
            tasks={"generate", "pooling"},
            score_type="cross-encoder",
        ),
    ),
    "LlamaNemotronVLForSequenceClassification": (
        "nemotron_vl",
        "LlamaNemotronVLForSequenceClassification",
        ModelInfo(
            features={"lora", "mm_device_normalize", "multimodal", "pp"},
            tasks={"generate", "pooling"},
            score_type="cross-encoder",
        ),
    ),
    "ShieldGemma2ForImageClassification": (
        "shieldgemma2",
        "ShieldGemma2ForImageClassification",
        ModelInfo(
            features={"lora", "mm_device_normalize", "multimodal", "pp"},
            tasks={"generate", "pooling"},
            score_type="cross-encoder",
        ),
    ),
}

_MULTIMODAL_MODELS = {
    # [Decoder-only]
    "Alpamayo2Edge": (
        "alpamayo2_edge",
        "Alpamayo2EdgeForConditionalGeneration",
        ModelInfo(features={"mm_encoder_tp_data", "multimodal", "pp"}),
    ),
    "Alpamayo2Super": (
        "alpamayo2_super",
        "Alpamayo2SuperForConditionalGeneration",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            },
            video_pruning_methods=(
                "evs",
                "vidcom2",
            ),
        ),
    ),
    "AudioFlamingo3ForConditionalGeneration": (
        "audioflamingo3",
        "AudioFlamingo3ForConditionalGeneration",
        ModelInfo(features={"lora", "multimodal", "pp"}),
    ),
    "BagelForConditionalGeneration": (
        "bagel",
        "BagelForConditionalGeneration",
        ModelInfo(features={"lora", "multimodal", "pp"}),
    ),
    "BailingMoeV3VLForConditionalGeneration": (
        "bailing_moe_v3_vl",
        "BailingMoeV3VLForConditionalGeneration",
        ModelInfo(
            features={"mm_encoder_tp_data", "multimodal", "pp"},
            kind="hybrid",
            has_inner_state=True,
        ),
    ),
    "BeeForConditionalGeneration": (
        "bee",
        "BeeForConditionalGeneration",
        ModelInfo(features={"mm_device_normalize", "multimodal", "pp"}),
    ),
    "Blip2ForConditionalGeneration": (
        "blip2",
        "Blip2ForConditionalGeneration",
        ModelInfo(features={"lora", "multimodal", "pp"}),
    ),
    "Cohere2VisionForConditionalGeneration": (
        "cohere2_vision",
        "Cohere2VisionForConditionalGeneration",
        ModelInfo(features={"multimodal", "pp"}),
    ),
    "CohereCompassForConditionalGeneration": (
        "cohere_compass",
        "CohereCompassForConditionalGeneration",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            },
            video_pruning_methods=("evs",),
        ),
    ),
    "Cosmos3ForConditionalGeneration": (
        "cosmos3",
        "Cosmos3ForConditionalGeneration",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            },
            video_pruning_methods=(
                "evs",
                "vidcom2",
            ),
        ),
    ),
    "Cosmos3EdgeForConditionalGeneration": (
        "cosmos3_edge",
        "Cosmos3EdgeForConditionalGeneration",
        ModelInfo(
            features={"mm_device_normalize", "mm_encoder_tp_data", "multimodal", "pp"}
        ),
    ),
    "DeepseekVLV2ForCausalLM": (
        "deepseek_vl2",
        "DeepseekVLV2ForCausalLM",
        ModelInfo(features={"eplb", "mm_device_normalize", "multimodal", "pp"}),
    ),
    "DeepseekOCRForCausalLM": (
        "deepseek_ocr",
        "DeepseekOCRForCausalLM",
        ModelInfo(features={"eplb", "lora", "mm_device_normalize", "multimodal", "pp"}),
    ),
    "DeepseekOCR2ForCausalLM": (
        "deepseek_ocr2",
        "DeepseekOCR2ForCausalLM",
        ModelInfo(features={"eplb", "lora", "multimodal", "pp"}),
    ),
    "DeepseekV4ForConditionalGeneration": (
        "vllm.models.deepseek_v4",
        "DeepseekV4ForConditionalGeneration",
        {
            "cuda": ModelInfo(
                features={"eplb", "lora", "mm_device_normalize", "multimodal", "pp"},
                indexer_kv_dtype="fp8",
                inputs={"raw_tokens"},
            ),
            "xpu": ModelInfo(tasks=set()),
            "cpu": ModelInfo(tasks=set()),
        },
    ),
    "DeepseekV41ForCausalLM": (
        "vllm.models.deepseek_v41",
        "DeepseekV41ForCausalLM",
        {
            "cuda": ModelInfo(
                features={
                    "eplb",
                    "lora",
                    "mm_device_normalize",
                    "mm_encoder_tp_data",
                    "multimodal",
                    "pp",
                },
                indexer_kv_dtype="fp8",
                inputs={"raw_tokens"},
            ),
            "rocm": ModelInfo(
                features={
                    "eplb",
                    "mm_device_normalize",
                    "mm_encoder_tp_data",
                    "multimodal",
                    "pp",
                },
                indexer_kv_dtype="fp8",
                inputs={"raw_tokens"},
            ),
        },
    ),
    "Dots3NoteForCausalLM": (
        "vllm.models.dots3_note",
        "Dots3NoteForCausalLM",
        ModelInfo(features={"eplb", "mm_encoder_tp_data", "multimodal", "pp"}),
    ),
    "UnlimitedOCRForCausalLM": (
        "unlimited_ocr",
        "UnlimitedOCRForCausalLM",
        ModelInfo(
            features={"eplb", "lora", "mm_device_normalize", "multimodal", "pp"},
            inputs={"raw_tokens"},
        ),
    ),
    "DotsOCRForCausalLM": (
        "dots_ocr",
        "DotsOCRForCausalLM",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            }
        ),
    ),
    "Eagle2_5_VLForConditionalGeneration": (
        "eagle2_5_vl",
        "Eagle2_5_VLForConditionalGeneration",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            }
        ),
    ),
    "Ernie4_5_VLMoeForConditionalGeneration": (
        "ernie45_vl",
        "Ernie4_5_VLMoeForConditionalGeneration",
        ModelInfo(features={"lora", "mm_device_normalize", "multimodal", "pp"}),
    ),
    "Exaone4_5_ForConditionalGeneration": (
        "exaone4_5",
        "Exaone4_5_ForConditionalGeneration",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            },
            video_pruning_methods=("evs",),
        ),
    ),  # noqa: E501
    "FireRedASR2ForConditionalGeneration": (
        "fireredasr2",
        "FireRedASR2ForConditionalGeneration",
        ModelInfo(
            features={"multimodal"},
            tasks={"generate", "transcription", "transcription_only"},
        ),
    ),
    "FunASRForConditionalGeneration": (
        "funasr",
        "FunASRForConditionalGeneration",
        ModelInfo(
            features={"multimodal"},
            tasks={"generate", "transcription", "transcription_only"},
        ),
    ),
    "FunAudioChatForConditionalGeneration": (
        "funaudiochat",
        "FunAudioChatForConditionalGeneration",
        ModelInfo(features={"multimodal", "pp"}),
    ),
    "Gemma3ForConditionalGeneration": (
        "gemma3_mm",
        "Gemma3ForConditionalGeneration",
        ModelInfo(features={"lora", "mm_device_normalize", "multimodal", "pp"}),
    ),
    "Gemma3nForConditionalGeneration": (
        "gemma3n_mm",
        "Gemma3nForConditionalGeneration",
        ModelInfo(features={"multimodal"}, tasks={"generate", "transcription"}),
    ),
    "DiffusionGemmaForBlockDiffusion": (
        "diffusion_gemma",
        "DiffusionGemmaForConditionalGeneration",
        ModelInfo(features={"mm_device_normalize", "multimodal"}),
    ),
    "Gemma4ForConditionalGeneration": (
        "gemma4_mm",
        "Gemma4ForConditionalGeneration",
        ModelInfo(
            features={
                "eplb",
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            }
        ),
    ),
    "Gemma4ForSlotDecision": (
        "gemma4_slot",
        "Gemma4ForSlotDecision",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            }
        ),
    ),
    "Gemma4UnifiedForConditionalGeneration": (
        "gemma4_unified",
        "Gemma4UnifiedForConditionalGeneration",
        ModelInfo(
            features={
                "eplb",
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            }
        ),
    ),
    "GlmAsrForConditionalGeneration": (
        "glmasr",
        "GlmAsrForConditionalGeneration",
        ModelInfo(
            features={"lora", "multimodal", "pp"}, tasks={"generate", "transcription"}
        ),
    ),
    "GLM4VForCausalLM": (
        "glm4v",
        "GLM4VForCausalLM",
        ModelInfo(features={"lora", "multimodal", "pp"}),
    ),
    "Glm4vForConditionalGeneration": (
        "glm4_1v",
        "Glm4vForConditionalGeneration",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            }
        ),
    ),
    "Glm4vMoeForConditionalGeneration": (
        "glm4_1v",
        "Glm4vMoeForConditionalGeneration",
        ModelInfo(
            features={
                "eplb",
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            }
        ),
    ),
    "GlmOcrForConditionalGeneration": (
        "glm_ocr",
        "GlmOcrForConditionalGeneration",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            }
        ),
    ),
    "Glm5NextForConditionalGeneration": (
        "vllm.models.glm5next",
        "Glm5NextForConditionalGeneration",
        ModelInfo(
            features={"eplb", "lora", "mm_encoder_tp_data", "multimodal", "pp"},
            kind="hybrid",
            has_inner_state=True,
            indexer_kv_dtype="fp8",
        ),
    ),
    "GraniteSpeechForConditionalGeneration": (
        "granite_speech",
        "GraniteSpeechForConditionalGeneration",
        ModelInfo(
            features={"lora", "multimodal", "pp"}, tasks={"generate", "transcription"}
        ),
    ),
    "GraniteSpeechPlusForConditionalGeneration": (
        "granite_speech_plus",
        "GraniteSpeechPlusForConditionalGeneration",
        ModelInfo(
            features={"lora", "multimodal", "pp"}, tasks={"generate", "transcription"}
        ),
    ),
    "Granite4VisionForConditionalGeneration": (
        "granite4_vision",
        "Granite4VisionForConditionalGeneration",
        ModelInfo(features={"lora", "mm_device_normalize", "multimodal", "pp"}),
    ),
    "H2OVLChatModel": (
        "h2ovl",
        "H2OVLChatModel",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            }
        ),
    ),
    "HYV4VLForConditionalGeneration": (
        "vllm.models.hy_v4",
        "HYV4VLForConditionalGeneration",
        {
            "cuda": ModelInfo(
                features={
                    "mm_device_normalize",
                    "mm_encoder_tp_data",
                    "multimodal",
                    "pp",
                },
                indexer_kv_dtype="fp8",
            ),
            "cpu": ModelInfo(tasks=set()),
        },
    ),
    "HYV4FlashVLForConditionalGeneration": (
        "vllm.models.hy_v4_flash",
        "HYV4FlashVLForConditionalGeneration",
        ModelInfo(
            features={"mm_device_normalize", "mm_encoder_tp_data", "multimodal", "pp"},
            inputs={"raw_tokens"},
        ),
    ),
    "InternVLChatModel": (
        "internvl",
        "InternVLChatModel",
        ModelInfo(
            features={
                "eplb",
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            }
        ),
    ),
    "InternS1ForConditionalGeneration": (
        "interns1",
        "InternS1ForConditionalGeneration",
        ModelInfo(features={"eplb", "lora", "mm_device_normalize", "multimodal", "pp"}),
    ),
    "InternVLForConditionalGeneration": (
        "interns1",
        "InternS1ForConditionalGeneration",
        ModelInfo(features={"lora", "mm_device_normalize", "multimodal", "pp"}),
    ),
    "InternS1ProForConditionalGeneration": (
        "interns1_pro",
        "InternS1ProForConditionalGeneration",
        ModelInfo(
            features={
                "eplb",
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            },
            video_pruning_methods=(
                "evs",
                "vidcom2",
            ),
        ),
    ),
    "InternS2MobiusForConditionalGeneration": (
        "interns2_mobius",
        "InternS2MobiusForConditionalGeneration",
        ModelInfo(
            features={
                "eplb",
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
                "replayssm",
            },
            kind="hybrid",
            video_pruning_methods=(
                "evs",
                "vidcom2",
            ),
        ),
    ),
    "InternS2PreviewForConditionalGeneration": (
        "interns2_preview",
        "InternS2PreviewForConditionalGeneration",
        ModelInfo(
            features={
                "eplb",
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
                "replayssm",
            },
            kind="hybrid",
            video_pruning_methods=(
                "evs",
                "vidcom2",
            ),
        ),
    ),
    "Idefics3ForConditionalGeneration": (
        "idefics3",
        "Idefics3ForConditionalGeneration",
        ModelInfo(features={"lora", "mm_device_normalize", "multimodal"}),
    ),
    "IsaacForConditionalGeneration": (
        "isaac",
        "IsaacForConditionalGeneration",
        ModelInfo(features={"lora", "mm_encoder_tp_data", "multimodal", "pp"}),
    ),
    "KananaVForConditionalGeneration": (
        "kanana_v",
        "KananaVForConditionalGeneration",
        ModelInfo(features={"multimodal", "pp"}),
    ),
    "KimiVLForConditionalGeneration": (
        "kimi_vl",
        "KimiVLForConditionalGeneration",
        ModelInfo(features={"eplb", "mm_encoder_tp_data", "multimodal", "pp"}),
    ),
    "KimiK25ForConditionalGeneration": (
        "kimi_k25",
        "KimiK25ForConditionalGeneration",
        ModelInfo(
            features={
                "eplb",
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            }
        ),
    ),
    "KimiK3ForConditionalGeneration": (
        "vllm.models.kimi_k3",
        "KimiK3ForConditionalGeneration",
        {
            "cuda": ModelInfo(
                features={
                    "eplb",
                    "kv_cache_grouping",
                    "mm_device_normalize",
                    "mm_encoder_tp_data",
                    "multimodal",
                    "pp",
                    "replayssm",
                },
                kind="hybrid",
                has_inner_state=True,
                indexer_kv_dtype="fp8",
            ),
            "rocm": ModelInfo(
                features={
                    "eplb",
                    "mm_device_normalize",
                    "mm_encoder_tp_data",
                    "multimodal",
                    "pp",
                },
                kind="hybrid",
                has_inner_state=True,
                indexer_kv_dtype="fp8",
            ),
        },
    ),
    "Inkling2LoopForConditionalGeneration": (
        "vllm.models.inkling2",
        "Inkling2LoopForConditionalGeneration",
        {
            "cuda": ModelInfo(features={"lora", "multimodal"}),
            "rocm": ModelInfo(features={"multimodal"}),
        },
    ),
    "Inkling2ForConditionalGeneration": (
        "vllm.models.inkling2",
        "Inkling2ForConditionalGeneration",
        {
            "cuda": ModelInfo(features={"lora", "multimodal"}),
            "rocm": ModelInfo(features={"multimodal"}),
        },
    ),
    "KimiK31ForConditionalGeneration": (
        "vllm.models.kimi_k3",
        "KimiK3ForConditionalGeneration",
        {
            "cuda": ModelInfo(
                features={
                    "eplb",
                    "kv_cache_grouping",
                    "mm_device_normalize",
                    "mm_encoder_tp_data",
                    "multimodal",
                    "pp",
                    "replayssm",
                },
                kind="hybrid",
                has_inner_state=True,
                indexer_kv_dtype="fp8",
            ),
            "rocm": ModelInfo(
                features={
                    "eplb",
                    "mm_device_normalize",
                    "mm_encoder_tp_data",
                    "multimodal",
                    "pp",
                },
                kind="hybrid",
                has_inner_state=True,
                indexer_kv_dtype="fp8",
            ),
        },
    ),
    "MoonshotKimiaForCausalLM": (
        "kimi_audio",
        "KimiAudioForConditionalGeneration",
        ModelInfo(features={"multimodal", "pp"}, tasks={"generate", "transcription"}),
    ),
    "MossTranscribeDiarizeForConditionalGeneration": (
        "moss_transcribe_diarize",
        "MossTranscribeDiarizeForConditionalGeneration",
        ModelInfo(
            features={"multimodal", "pp"},
            tasks={"generate", "transcription", "transcription_only"},
        ),
    ),
    "LightOnOCRForConditionalGeneration": (
        "lightonocr",
        "LightOnOCRForConditionalGeneration",
        ModelInfo(features={"lora", "multimodal", "pp"}),
    ),
    "Lfm2VlForConditionalGeneration": (
        "lfm2_vl",
        "Lfm2VLForConditionalGeneration",
        ModelInfo(
            features={"lora", "mm_device_normalize", "multimodal", "pp"}, kind="hybrid"
        ),
    ),
    "Lfm3AudioForConditionalGeneration": (
        "lfm3_audio",
        "Lfm3AudioForConditionalGeneration",
        ModelInfo(features={"multimodal", "pp"}, kind="hybrid", has_inner_state=True),
    ),
    "Lfm3OmniForConditionalGeneration": (
        "lfm3_omni",
        "Lfm3OmniForConditionalGeneration",
        ModelInfo(
            features={"lora", "mm_device_normalize", "multimodal", "pp"},
            kind="hybrid",
            has_inner_state=True,
        ),
    ),
    "Lfm3VlForConditionalGeneration": (
        "lfm3_vl",
        "Lfm3VlForConditionalGeneration",
        ModelInfo(
            features={"lora", "mm_device_normalize", "multimodal", "pp"},
            kind="hybrid",
            has_inner_state=True,
        ),
    ),
    "Llama4ForConditionalGeneration": (
        "mllama4",
        "Llama4ForConditionalGeneration",
        ModelInfo(
            features={
                "eplb",
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            }
        ),
    ),
    "Llama_Nemotron_Nano_VL": (
        "nemotron_vl",
        "LlamaNemotronVLChatModel",
        ModelInfo(features={"lora", "mm_device_normalize", "multimodal", "pp"}),
    ),
    "LlavaForConditionalGeneration": (
        "llava",
        "LlavaForConditionalGeneration",
        ModelInfo(features={"lora", "mm_device_normalize", "multimodal", "pp"}),
    ),
    "LlavaNextForConditionalGeneration": (
        "llava_next",
        "LlavaNextForConditionalGeneration",
        ModelInfo(features={"lora", "mm_device_normalize", "multimodal", "pp"}),
    ),
    "LlavaNextVideoForConditionalGeneration": (
        "llava_next_video",
        "LlavaNextVideoForConditionalGeneration",
        ModelInfo(features={"lora", "mm_device_normalize", "multimodal", "pp"}),
    ),
    "LlavaOnevisionForConditionalGeneration": (
        "llava_onevision",
        "LlavaOnevisionForConditionalGeneration",
        ModelInfo(features={"mm_device_normalize", "multimodal", "pp"}),
    ),
    "LlavaOnevision2ForConditionalGeneration": (
        "llava_onevision2",
        "LlavaOnevision2ForConditionalGeneration",
        ModelInfo(features={"mm_device_normalize", "multimodal", "pp"}),
    ),
    "MiDashengLMModel": (
        "midashenglm",
        "MiDashengLMModel",
        ModelInfo(features={"multimodal", "pp"}),
    ),
    "MiMoV2OmniForCausalLM": (
        "mimo_v2_omni",
        "MiMoV2OmniForCausalLM",
        ModelInfo(features={"eplb", "mm_encoder_tp_data", "multimodal", "pp"}),
    ),
    "MingV3ASRForConditionalGeneration": (
        "ming_v3_asr",
        "MingV3ASRForConditionalGeneration",
        ModelInfo(
            features={"multimodal", "pp"},
            tasks={"generate", "transcription", "transcription_only"},
            kind="hybrid",
            has_inner_state=True,
        ),
    ),
    "MiniMaxM3SparseForConditionalGeneration": (
        "vllm.models.minimax_m3",
        "MiniMaxM3SparseForConditionalGeneration",
        ModelInfo(
            features={"mm_encoder_tp_data", "multimodal", "pp"}, indexer_kv_dtype="bf16"
        ),
    ),
    "MiniCPMO": (
        "minicpmo",
        "MiniCPMO",
        ModelInfo(features={"lora", "mm_encoder_tp_data", "multimodal", "pp"}),
    ),
    "MiniCPMOcrForConditionalGeneration": (
        "minicpm_ocr",
        "MiniCPMOcrForConditionalGeneration",
        ModelInfo(
            features={"lora", "mm_encoder_tp_data", "multimodal", "pp"},
            kind="hybrid",
            has_inner_state=True,
        ),
    ),
    "MiniCPMV": (
        "minicpmv",
        "MiniCPMV",
        ModelInfo(features={"lora", "mm_encoder_tp_data", "multimodal", "pp"}),
    ),
    "MiniCPMV4_6ForConditionalGeneration": (
        "minicpmv4_6",
        "MiniCPMV4_6ForConditionalGeneration",
        ModelInfo(
            features={"lora", "mm_encoder_tp_data", "multimodal", "pp"},
            kind="hybrid",
            has_inner_state=True,
        ),
    ),
    "MiniCPMV4_7ForConditionalGeneration": (
        "minicpmv4_7",
        "MiniCPMV4_7ForConditionalGeneration",
        ModelInfo(
            features={"lora", "mm_encoder_tp_data", "multimodal", "pp"},
            kind="hybrid",
            has_inner_state=True,
        ),
    ),
    "Mistral3ForConditionalGeneration": (
        "mistral3",
        "Mistral3ForConditionalGeneration",
        ModelInfo(features={"lora", "mm_device_normalize", "multimodal", "pp"}),
    ),
    "MolmoForCausalLM": (
        "molmo",
        "MolmoForCausalLM",
        ModelInfo(features={"lora", "multimodal", "pp"}),
    ),
    "MistralLarge5ForConditionalGeneration": (
        "vllm.models.mistral.mistral_large5",
        "MistralLarge5ForConditionalGeneration",
        ModelInfo(
            features={"eplb", "lora", "multimodal", "pp"},
            kind="hybrid",
            has_inner_state=True,
            indexer_kv_dtype="fp8",
        ),
    ),
    "Molmo2ForConditionalGeneration": (
        "molmo2",
        "Molmo2ForConditionalGeneration",
        ModelInfo(features={"lora", "multimodal", "pp"}),
    ),
    "Molmo3ForConditionalGeneration": (
        "molmo3",
        "Molmo3ForConditionalGeneration",
        ModelInfo(features={"lora", "multimodal", "pp"}),
    ),
    "Moondream3ForCausalLM": (
        "moondream3",
        "Moondream3ForCausalLM",
        ModelInfo(features={"multimodal", "pp"}),
    ),
    "MossAudioModel": (
        "moss_audio",
        "MossAudioModel",
        ModelInfo(features={"lora", "multimodal", "pp"}),
    ),
    "HfMoondream": (
        "moondream3",
        "Moondream3ForCausalLM",
        ModelInfo(features={"multimodal", "pp"}),
    ),
    "NemotronH_Nano_VL_V2": (
        "nano_nemotron_vl",
        "NemotronH_Nano_VL_V2",
        ModelInfo(
            features={"lora", "mm_device_normalize", "multimodal", "replayssm"},
            kind="hybrid",
            has_inner_state=True,
            video_pruning_methods=("evs",),
        ),
    ),
    "NemotronH_Nano_Omni_Reasoning_V3": (
        "nano_nemotron_vl",
        "NemotronH_Nano_VL_V2",
        ModelInfo(
            features={"eplb", "lora", "mm_device_normalize", "multimodal", "replayssm"},
            kind="hybrid",
            has_inner_state=True,
            video_pruning_methods=("evs",),
        ),
    ),
    "NemotronH_Super_Omni_Reasoning_V3": (
        "nano_nemotron_vl",
        "NemotronH_Nano_VL_V2",
        ModelInfo(
            features={"eplb", "lora", "mm_device_normalize", "multimodal", "replayssm"},
            kind="hybrid",
            has_inner_state=True,
            video_pruning_methods=("evs",),
        ),
    ),
    "NemotronH_Omni_Reasoning_V3": (
        "nano_nemotron_vl",
        "NemotronH_Nano_VL_V2",
        ModelInfo(
            features={"eplb", "lora", "mm_device_normalize", "multimodal", "replayssm"},
            kind="hybrid",
            has_inner_state=True,
            video_pruning_methods=("evs",),
        ),
    ),
    "Nemotron3_5TranscribeForConditionalGeneration": (
        "nemotron3_5_transcribe",
        "Nemotron3_5TranscribeForConditionalGeneration",
        ModelInfo(
            features={"multimodal", "pp", "replayssm"},
            tasks={"generate", "transcription"},
            kind="hybrid",
        ),
    ),
    "Nemotron4ForConditionalGeneration": (
        "vllm.models.nemotron_shortcut",
        "NemotronShortcutForConditionalGeneration",
        ModelInfo(
            features={"lora", "multimodal", "pp"},
            kind="hybrid",
            video_pruning_methods=("evs",),
        ),
    ),
    "NVLM_D": (
        "nvlm_d",
        "NVLM_D_Model",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            }
        ),
    ),
    "MuseGlimmerForConditionalGeneration": (
        "muse_glimmer",
        "MuseGlimmerForCausalLM",
        ModelInfo(features={"lora", "multimodal", "pp"}),
    ),
    "MuseSparkForConditionalGeneration": (
        "vllm.models.muse_spark",
        "MuseSparkForConditionalGeneration",
        ModelInfo(features={"eplb", "lora", "mm_encoder_tp_data", "multimodal", "pp"}),
    ),
    "OpenCUAForConditionalGeneration": (
        "opencua",
        "OpenCUAForConditionalGeneration",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            },
            video_pruning_methods=("evs",),
        ),
    ),
    "OpenVLAForActionPrediction": (
        "openvla",
        "OpenVLAForActionPrediction",
        ModelInfo(features={"multimodal", "pp"}),
    ),
    "Ovis": ("ovis", "Ovis", ModelInfo(features={"multimodal", "pp"})),
    "Ovis2_5": ("ovis2_5", "Ovis2_5", ModelInfo(features={"multimodal", "pp"})),
    "Ovis2_6ForCausalLM": (
        "ovis2_5",
        "Ovis2_5",
        ModelInfo(features={"multimodal", "pp"}),
    ),
    "Ovis2_6_MoeForCausalLM": (
        "ovis2_5",
        "Ovis2_5",
        ModelInfo(features={"eplb", "multimodal", "pp"}),
    ),
    "PaddleOCRVLForConditionalGeneration": (
        "paddleocr_vl",
        "PaddleOCRVLForConditionalGeneration",
        ModelInfo(features={"lora", "multimodal"}),
    ),
    "PaliGemmaForConditionalGeneration": (
        "paligemma",
        "PaliGemmaForConditionalGeneration",
        ModelInfo(features={"lora", "multimodal", "pp"}),
    ),
    "Phi3VForCausalLM": (
        "phi3v",
        "Phi3VForCausalLM",
        ModelInfo(features={"multimodal", "pp"}),
    ),
    "Phi4ForCausalLMV": (
        "phi4siglip",
        "Phi4ForCausalLMV",
        ModelInfo(features={"mm_device_normalize", "multimodal", "pp"}),
    ),
    "Phi4MMForCausalLM": (
        "phi4mm",
        "Phi4MMForCausalLM",
        ModelInfo(features={"lora", "multimodal"}),
    ),
    "PixtralForConditionalGeneration": (
        "pixtral",
        "PixtralForConditionalGeneration",
        ModelInfo(features={"lora", "multimodal", "pp"}),
    ),
    "QianfanOCRForConditionalGeneration": (
        "qianfan_ocr",
        "QianfanOCRForConditionalGeneration",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            }
        ),
    ),
    "Qwen2VLForConditionalGeneration": (
        "qwen2_vl",
        "Qwen2VLForConditionalGeneration",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            }
        ),
    ),
    "Qwen2_5_VLForConditionalGeneration": (
        "qwen2_5_vl",
        "Qwen2_5_VLForConditionalGeneration",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            },
            video_pruning_methods=("evs",),
        ),
    ),
    "Qwen2AudioForConditionalGeneration": (
        "qwen2_audio",
        "Qwen2AudioForConditionalGeneration",
        ModelInfo(features={"multimodal", "pp"}),
    ),
    "Qwen2_5OmniThinkerForConditionalGeneration": (
        "qwen2_5_omni_thinker",
        "Qwen2_5OmniThinkerForConditionalGeneration",
        ModelInfo(features={"lora", "mm_device_normalize", "multimodal", "pp"}),
    ),
    "Qwen3OmniMoeThinkerForConditionalGeneration": (
        "qwen3_omni_moe_thinker",
        "Qwen3OmniMoeThinkerForConditionalGeneration",
        ModelInfo(
            features={"eplb", "lora", "mm_device_normalize", "multimodal", "pp"},
            tasks={"generate", "transcription"},
        ),
    ),
    "Qwen3ASRForConditionalGeneration": (
        "qwen3_asr",
        "Qwen3ASRForConditionalGeneration",
        ModelInfo(
            features={"lora", "multimodal", "pp"}, tasks={"generate", "transcription"}
        ),
    ),
    "Qwen3ASRRealtimeGeneration": (
        "qwen3_asr_realtime",
        "Qwen3ASRRealtimeGeneration",
        ModelInfo(
            features={"lora", "multimodal", "pp"}, tasks={"generate", "transcription"}
        ),
    ),
    "Qwen3VLForConditionalGeneration": (
        "qwen3_vl",
        "Qwen3VLForConditionalGeneration",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            },
            video_pruning_methods=(
                "evs",
                "vidcom2",
            ),
        ),
    ),
    "Qwen3VLMoeForConditionalGeneration": (
        "qwen3_vl_moe",
        "Qwen3VLMoeForConditionalGeneration",
        ModelInfo(
            features={
                "eplb",
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
            },
            video_pruning_methods=(
                "evs",
                "vidcom2",
            ),
        ),
    ),
    "Qwen3_5ForConditionalGeneration": (
        "vllm.models.qwen3_5",
        "Qwen3_5ForConditionalGeneration",
        {
            "cuda": ModelInfo(
                features={
                    "lora",
                    "mm_device_normalize",
                    "mm_encoder_tp_data",
                    "multimodal",
                    "pp",
                    "replayssm",
                },
                kind="hybrid",
                video_pruning_methods=(
                    "evs",
                    "vidcom2",
                ),
            ),
            "xpu": ModelInfo(
                features={
                    "lora",
                    "mm_device_normalize",
                    "mm_encoder_tp_data",
                    "multimodal",
                    "pp",
                },
                kind="hybrid",
                video_pruning_methods=(
                    "evs",
                    "vidcom2",
                ),
            ),
        },
    ),
    "Qwen3_5ForSlotDecision": (
        "qwen3_5_slot",
        "Qwen3_5ForSlotDecision",
        ModelInfo(
            features={
                "lora",
                "mm_device_normalize",
                "mm_encoder_tp_data",
                "multimodal",
                "pp",
                "replayssm",
            },
            kind="hybrid",
            video_pruning_methods=(
                "evs",
                "vidcom2",
            ),
        ),
    ),
    "Qwen3_5MoeForConditionalGeneration": (
        "vllm.models.qwen3_5",
        "Qwen3_5MoeForConditionalGeneration",
        {
            "cuda": ModelInfo(
                features={
                    "eplb",
                    "lora",
                    "mm_device_normalize",
                    "mm_encoder_tp_data",
                    "multimodal",
                    "pp",
                    "replayssm",
                },
                kind="hybrid",
                video_pruning_methods=(
                    "evs",
                    "vidcom2",
                ),
            ),
            "xpu": ModelInfo(
                features={
                    "eplb",
                    "lora",
                    "mm_device_normalize",
                    "mm_encoder_tp_data",
                    "multimodal",
                    "pp",
                },
                kind="hybrid",
                video_pruning_methods=(
                    "evs",
                    "vidcom2",
                ),
            ),
        },
    ),
    "Qwen4ExpForConditionalGeneration": (
        "vllm.models.qwen4_exp",
        "Qwen4ExpForConditionalGeneration",
        {
            "cuda": ModelInfo(
                features={
                    "eplb",
                    "hc_sp",
                    "lora",
                    "mm_device_normalize",
                    "mm_encoder_tp_data",
                    "multimodal",
                    "pp",
                    "replayssm",
                },
                kind="hybrid",
                has_inner_state=True,
                indexer_kv_dtype="bf16",
                inputs={"raw_tokens"},
                video_pruning_methods=(
                    "evs",
                    "vidcom2",
                ),
            ),
            "cpu": ModelInfo(
                features={
                    "eplb",
                    "lora",
                    "mm_device_normalize",
                    "mm_encoder_tp_data",
                    "multimodal",
                    "pp",
                },
                kind="hybrid",
                has_inner_state=True,
                indexer_kv_dtype="bf16",
                inputs={"raw_tokens"},
                video_pruning_methods=(
                    "evs",
                    "vidcom2",
                ),
            ),
        },
    ),
    "Qwen4MoeForConditionalGeneration": (
        "vllm.models.qwen4_exp",
        "Qwen4ExpForConditionalGeneration",
        {
            "cuda": ModelInfo(
                features={
                    "eplb",
                    "hc_sp",
                    "lora",
                    "mm_device_normalize",
                    "mm_encoder_tp_data",
                    "multimodal",
                    "pp",
                    "replayssm",
                },
                kind="hybrid",
                has_inner_state=True,
                indexer_kv_dtype="bf16",
                inputs={"raw_tokens"},
                video_pruning_methods=(
                    "evs",
                    "vidcom2",
                ),
            ),
            "cpu": ModelInfo(
                features={
                    "eplb",
                    "lora",
                    "mm_device_normalize",
                    "mm_encoder_tp_data",
                    "multimodal",
                    "pp",
                },
                kind="hybrid",
                has_inner_state=True,
                indexer_kv_dtype="bf16",
                inputs={"raw_tokens"},
                video_pruning_methods=(
                    "evs",
                    "vidcom2",
                ),
            ),
        },
    ),
    "RForConditionalGeneration": (
        "rvl",
        "RForConditionalGeneration",
        ModelInfo(features={"mm_device_normalize", "multimodal", "pp"}),
    ),
    "SkyworkR1VChatModel": (
        "skyworkr1v",
        "SkyworkR1VChatModel",
        ModelInfo(features={"mm_device_normalize", "multimodal", "pp"}),
    ),
    "SmolVLMForConditionalGeneration": (
        "smolvlm",
        "SmolVLMForConditionalGeneration",
        ModelInfo(features={"lora", "mm_device_normalize", "multimodal"}),
    ),
    "StepVLForConditionalGeneration": (
        "step_vl",
        "StepVLForConditionalGeneration",
        ModelInfo(
            features={"mm_device_normalize", "mm_encoder_tp_data", "multimodal", "pp"}
        ),
    ),
    "Step3VLForConditionalGeneration": (
        "step3_vl",
        "Step3VLForConditionalGeneration",
        ModelInfo(
            features={"mm_device_normalize", "mm_encoder_tp_data", "multimodal", "pp"}
        ),
    ),
    "Step3p7ForConditionalGeneration": (
        "step3p7",
        "Step3p7ForConditionalGeneration",
        ModelInfo(
            features={"mm_device_normalize", "mm_encoder_tp_data", "multimodal", "pp"}
        ),
    ),
    "Step5ForConditionalGeneration": (
        "vllm.models.step5",
        "Step5ForConditionalGeneration",
        {
            "cuda": ModelInfo(
                features={
                    "eplb",
                    "lora",
                    "mm_device_normalize",
                    "mm_encoder_tp_data",
                    "multimodal",
                    "pp",
                }
            ),
            "rocm": ModelInfo(
                features={
                    "eplb",
                    "mm_device_normalize",
                    "mm_encoder_tp_data",
                    "multimodal",
                    "pp",
                }
            ),
        },
    ),
    "UltravoxModel": (
        "ultravox",
        "UltravoxModel",
        ModelInfo(features={"lora", "multimodal", "pp"}),
    ),
    "VoxtralForConditionalGeneration": (
        "voxtral",
        "VoxtralForConditionalGeneration",
        ModelInfo(
            features={"lora", "multimodal", "pp"}, tasks={"generate", "transcription"}
        ),
    ),
    "VoxtralRealtimeGeneration": (
        "voxtral_realtime",
        "VoxtralRealtimeGeneration",
        ModelInfo(
            features={"lora", "multimodal", "pp"},
            tasks={"generate", "transcription"},
            inputs={"raw_tokens"},
        ),
    ),
    # [Encoder-decoder]
    "CanaryForConditionalGeneration": (
        "canary",
        "CanaryForConditionalGeneration",
        ModelInfo(
            features={"multimodal"},
            tasks={"generate", "transcription", "transcription_only"},
        ),
    ),
    "CohereAsrForConditionalGeneration": (
        "cohere_asr",
        "CohereAsrForConditionalGeneration",
        ModelInfo(
            features={"multimodal"},
            tasks={"generate", "transcription", "transcription_only"},
        ),
    ),
    "CohereAsrV2ForConditionalGeneration": (
        "cohere_asr",
        "CohereAsrForConditionalGeneration",
        ModelInfo(
            features={"multimodal"},
            tasks={"generate", "transcription", "transcription_only"},
        ),
    ),
    "HybridAsrForConditionalGeneration": (
        "cohere_asr",
        "HybridAsrForConditionalGeneration",
        ModelInfo(
            features={"multimodal"},
            tasks={"generate", "transcription", "transcription_only"},
        ),
    ),
    "NemotronParseForConditionalGeneration": (
        "nemotron_parse",
        "NemotronParseForConditionalGeneration",
        ModelInfo(features={"mm_device_normalize", "multimodal"}),
    ),
    "RadioMBartPrefixForCausalLM": (
        "nemotron_parse3_5",
        "RadioMBartPrefixForCausalLM",
        ModelInfo(features={"multimodal"}),
    ),
    "WhisperForConditionalGeneration": (
        "whisper",
        "WhisperForConditionalGeneration",
        ModelInfo(
            features={"lora", "multimodal"},
            tasks={"generate", "transcription", "transcription_only"},
        ),
    ),
}

_SPECULATIVE_DECODING_MODELS = {
    "ExtractHiddenStatesModel": (
        "extract_hidden_states",
        "ExtractHiddenStatesModel",
        ModelInfo(tasks=set()),
    ),
    "MiMoMTPModel": ("mimo_mtp", "MiMoMTP", ModelInfo()),
    "MiMoV2MTPModel": ("mimo_v2_mtp", "MiMoV2MTP", ModelInfo()),
    "MiMoV2OmniMTPModel": (
        "mimo_v2_mtp",
        "MiMoV2OmniMTP",
        ModelInfo(features={"multimodal"}),
    ),
    "EagleCohereForCausalLM": (
        "cohere_eagle",
        "EagleCohereForCausalLM",
        ModelInfo(features={"lora"}),
    ),
    "EagleLlamaForCausalLM": (
        "llama_eagle",
        "EagleLlamaForCausalLM",
        ModelInfo(features={"lora"}),
    ),
    "EagleLlama4ForCausalLM": (
        "llama4_eagle",
        "EagleLlama4ForCausalLM",
        ModelInfo(features={"eplb", "lora"}),
    ),
    "EagleMiniCPMForCausalLM": (
        "minicpm_eagle",
        "EagleMiniCPMForCausalLM",
        ModelInfo(features={"lora"}),
    ),
    "DFlashDraftModel": (
        "qwen3_dflash",
        "DFlashQwen3ForCausalLM",
        ModelInfo(
            features={"lora"},
            speculator_config_class="vllm.v1.worker.gpu.spec_decode.dflash.config.DFlashSpeculatorConfig",
        ),
    ),
    "LiLiCorrDraftModel": (
        "lilicorr",
        "LiLiCorrForCausalLM",
        ModelInfo(
            features={"lora"},
            speculator_config_class="vllm.v1.worker.gpu.spec_decode.lilicorr.config.LiLiCorrSpeculatorConfig",
        ),
    ),
    "DFlash2DraftModel": (
        "qwen3_dflash2",
        "DFlash2Qwen3ForCausalLM",
        ModelInfo(
            features={"lora"},
            speculator_config_class="vllm.v1.worker.gpu.spec_decode.dflash2.config.DFlash2SpeculatorConfig",
        ),
    ),
    "DFlash2BeamDraftModel": (
        "vllm.models.beam",
        "DFlash2BeamForCausalLM",
        ModelInfo(
            speculator_config_class="vllm.v1.worker.gpu.spec_decode.dflash2.config.DFlash2SpeculatorConfig"
        ),
    ),
    "DFlash2RicursiveDraftModel": (
        "ricursive_dflash2",
        "RicursiveDFlash2ForCausalLM",
        ModelInfo(
            features={"lora"},
            speculator_config_class="vllm.v1.worker.gpu.spec_decode.dflash2.config.DFlash2SpeculatorConfig",
        ),
    ),
    "DSpineDraftModel": (
        "qwen3_dspine",
        "DSpineQwen3ForCausalLM",
        ModelInfo(
            features={"lora"},
            speculator_config_class="vllm.v1.worker.gpu.spec_decode.dspine.config.DSpineSpeculatorConfig",
        ),
    ),
    # Muse Glimmer's DFlash draft head, reusing the generic qwen3_dflash
    # implementation. EAGLEConfig rewrites a dflash draft's architecture to
    # DFlash{arch} unless it already starts or ends with "DFlash" (see
    # transformers_utils/configs/eagle.py), so the name the registry is asked
    # for is DFlashMuseGlimmerAssistantModel -- same convention as
    # DFlashLagunaForCausalLM. The bare name is kept as a defensive alias.
    "MuseGlimmerAssistantModel": (
        "qwen3_dflash",
        "DFlashQwen3ForCausalLM",
        ModelInfo(
            features={"lora"},
            speculator_config_class="vllm.v1.worker.gpu.spec_decode.dflash.config.DFlashSpeculatorConfig",
        ),
    ),
    "DFlashMuseGlimmerAssistantModel": (
        "qwen3_dflash",
        "DFlashQwen3ForCausalLM",
        ModelInfo(
            features={"lora"},
            speculator_config_class="vllm.v1.worker.gpu.spec_decode.dflash.config.DFlashSpeculatorConfig",
        ),
    ),
    "DSparkDraftModel": (
        "vllm.models.deepseek_v4",
        "DSparkDeepseekV4ForCausalLM",
        {
            "cuda": ModelInfo(features={"eplb"}),
            "rocm": ModelInfo(),
            "xpu": ModelInfo(),
            "cpu": ModelInfo(tasks=set()),
        },
    ),
    "DSparkV41DraftModel": (
        "vllm.models.deepseek_v41",
        "DSparkDeepseekV4ForCausalLM",
        ModelInfo(features={"eplb"}),
    ),
    "DSparkMiniMaxDraftModel": (
        "vllm.models.minimax_m3.common.dspark",
        "MiniMaxM3DSparkForCausalLM",
        ModelInfo(
            features={"lora"},
            speculator_config_class="vllm.v1.worker.gpu.spec_decode.dspark.config.DSparkSpeculatorConfig",
        ),
    ),
    "Qwen3DSparkModel": (
        "qwen3_dspark",
        "Qwen3DSparkForCausalLM",
        ModelInfo(
            features={"lora"},
            speculator_config_class="vllm.v1.worker.gpu.spec_decode.dspark.config.DSparkSpeculatorConfig",
        ),
    ),
    "CohereDSparkModel": (
        "cohere_dspark",
        "CohereDSparkModel",
        ModelInfo(
            features={"lora"},
            speculator_config_class="vllm.v1.worker.gpu.spec_decode.dspark.cohere_config.CohereDSparkSpeculatorConfig",
        ),
    ),
    "Qwen3OmniDSparkModel": (
        "qwen3_dspark",
        "Qwen3DSparkForCausalLM",
        ModelInfo(
            features={"lora"},
            speculator_config_class="vllm.v1.worker.gpu.spec_decode.dspark.config.DSparkSpeculatorConfig",
        ),
    ),
    # Serving under method="dflash" means EAGLEConfig rewrites the draft
    # architecture to DFlash{arch}, so that is the name the registry is asked
    # for. The bare name is kept as a defensive alias, as for MuseGlimmer.
    "Qwen3XPressModel": (
        "qwen3_xpress",
        "Qwen3XPressForCausalLM",
        ModelInfo(
            features={"lora"},
            speculator_config_class="vllm.v1.worker.gpu.spec_decode.xpress.config.XPressSpeculatorConfig",
        ),
    ),
    "DFlashQwen3XPressModel": (
        "qwen3_xpress",
        "Qwen3XPressForCausalLM",
        ModelInfo(
            features={"lora"},
            speculator_config_class="vllm.v1.worker.gpu.spec_decode.xpress.config.XPressSpeculatorConfig",
        ),
    ),
    "K3DSparkModel": (
        "vllm.models.kimi_k3.nvidia.dspark_mla",
        "K3DSparkForCausalLM",
        ModelInfo(
            speculator_config_class="vllm.v1.worker.gpu.spec_decode.dspark.config.DSparkSpeculatorConfig"
        ),
    ),
    "Inkling2DSparkModel": (
        "vllm.models.inkling2",
        "Inkling2DSparkModel",
        ModelInfo(
            tasks=set(),
            speculator_config_class="vllm.models.inkling2.speculator_config.Inkling2DSparkSpeculatorConfig",
        ),
    ),
    "MuseSparkDSparkModel": (
        "vllm.models.muse_spark",
        "MuseSparkDSparkForCausalLM",
        ModelInfo(
            features={"lora"},
            speculator_config_class="vllm.v1.worker.gpu.spec_decode.dspark.config.DSparkSpeculatorConfig",
        ),
    ),
    "MistralLarge4DSparkModel": (
        "vllm.models.mistral.mistral_large4",
        "MistralLarge4DSparkForCausalLM",
        ModelInfo(
            speculator_config_class="vllm.v1.worker.gpu.spec_decode.dspark.config.DSparkSpeculatorConfig"
        ),
    ),
    "DFlashLagunaForCausalLM": (
        "laguna_dflash",
        "DFlashLagunaForCausalLM",
        ModelInfo(
            speculator_config_class="vllm.v1.worker.gpu.spec_decode.dflash.config.DFlashSpeculatorConfig"
        ),
    ),
    "Gemma4DSparkModel": (
        "gemma4_dspark",
        "Gemma4DSparkForCausalLM",
        ModelInfo(
            features={"lora"},
            speculator_config_class="vllm.v1.worker.gpu.spec_decode.dspark.config.DSparkSpeculatorConfig",
        ),
    ),
    "Eagle3LlamaForCausalLM": (
        "llama_eagle3",
        "Eagle3LlamaForCausalLM",
        ModelInfo(features={"lora"}),
    ),
    "Eagle3MiniMaxM2ForCausalLM": (
        "llama_eagle3",
        "Eagle3LlamaForCausalLM",
        ModelInfo(features={"lora"}),
    ),
    "LlamaForCausalLMEagle3": (
        "llama_eagle3",
        "Eagle3LlamaForCausalLM",
        ModelInfo(features={"lora"}),
    ),
    "Eagle3Qwen2_5vlForCausalLM": (
        "llama_eagle3",
        "Eagle3LlamaForCausalLM",
        ModelInfo(features={"lora"}),
    ),
    "Eagle3Qwen3vlForCausalLM": (
        "llama_eagle3",
        "Eagle3LlamaForCausalLM",
        ModelInfo(features={"lora"}),
    ),
    "Eagle3Qwen3ForCausalLM": (
        "qwen3_eagle3",
        "Eagle3Qwen3ForCausalLM",
        ModelInfo(features={"lora"}),
    ),
    "EagleMistralForCausalLM": (
        "mistral_eagle",
        "EagleMistralForCausalLM",
        ModelInfo(features={"lora"}),
    ),
    "EagleMistralLarge3ForCausalLM": (
        "mistral_large_3_eagle",
        "EagleMistralLarge3ForCausalLM",
        ModelInfo(features={"eplb", "lora"}),
    ),
    "Eagle3DeepseekV2ForCausalLM": (
        "deepseek_eagle3",
        "Eagle3DeepseekV2ForCausalLM",
        ModelInfo(features={"eplb", "lora"}),
    ),
    "Eagle3DeepseekV3ForCausalLM": (
        "deepseek_eagle3",
        "Eagle3DeepseekV2ForCausalLM",
        ModelInfo(features={"eplb", "lora"}),
    ),
    "EagleDeepSeekMTPModel": (
        "deepseek_eagle",
        "EagleDeepseekV3ForCausalLM",
        ModelInfo(features={"eplb", "lora"}),
    ),
    "DeepSeekMTPModel": (
        "deepseek_mtp",
        "DeepSeekMTP",
        ModelInfo(features={"eplb", "pp"}),
    ),
    "DeepseekV32MTPModel": (
        "vllm.models.deepseek_v32",
        "DeepseekV32MTP",
        ModelInfo(features={"eplb", "pp"}),
    ),
    "Dots3NoteMTPModel": (
        "vllm.models.dots3_note",
        "Dots3NoteMTP",
        ModelInfo(features={"eplb", "pp"}),
    ),
    "DeepSeekV4MTPModel": (
        "vllm.models.deepseek_v4",
        "DeepSeekV4MTP",
        {"cuda": ModelInfo(), "cpu": ModelInfo(tasks=set())},
    ),
    "BailingMoeV3MTPModel": (
        "bailing_moe_v3_mtp",
        "BailingMoeV3MTPModel",
        ModelInfo(features={"pp"}),
    ),
    "MiniMaxM3MTP": ("vllm.models.minimax_m3", "MiniMaxM3MTP", ModelInfo()),
    "BailingMoeV25MTPModel": ("bailing_moe_mtp", "BailingMoeV25MTPModel", ModelInfo()),
    "InklingMTPModel": ("vllm.models.inkling", "InklingMTP", ModelInfo()),
    "Gemma4MTPModel": (
        "gemma4_mtp",
        "Gemma4MTP",
        ModelInfo(
            speculator_config_class="vllm.v1.worker.gpu.spec_decode.gemma4.config.Gemma4MTPSpeculatorConfig"
        ),
    ),
    "ErnieMTPModel": ("ernie_mtp", "ErnieMTP", ModelInfo()),
    "ExaoneMoeMTP": ("exaone_moe_mtp", "ExaoneMoeMTP", ModelInfo(tasks=set())),
    "Exaone4_5_MTP": (
        "exaone4_5_mtp",
        "Exaone4_5_MTP",
        ModelInfo(features={"multimodal"}),
    ),
    "NemotronHMTPModel": (
        "vllm.models.nemotron_h",
        "NemotronHMTP",
        ModelInfo(features={"pp"}),
    ),
    "Nemotron3_5TranscribeMTPModel": (
        "nemotron3_5_transcribe",
        "Nemotron3_5TranscribeMTP",
        ModelInfo(features={"pp"}),
    ),
    "NemotronShortcutMTPModel": (
        "vllm.models.nemotron_shortcut",
        "NemotronShortcutMTP",
        ModelInfo(features={"pp"}),
    ),
    "LongCatFlashMTPModel": (
        "longcat_flash_mtp",
        "LongCatFlashMTP",
        ModelInfo(tasks=set()),
    ),
    "Glm4MoeMTPModel": ("glm4_moe_mtp", "Glm4MoeMTP", ModelInfo(features={"eplb"})),
    "Glm4MoeLiteMTPModel": (
        "glm4_moe_lite_mtp",
        "Glm4MoeLiteMTP",
        ModelInfo(features={"eplb", "pp"}),
    ),
    "GlmOcrMTPModel": ("glm_ocr_mtp", "GlmOcrMTP", ModelInfo(features={"pp"})),
    "Glm5NextMTPModel": (
        "vllm.models.glm5next",
        "Glm5NextMTP",
        ModelInfo(features={"eplb"}),
    ),
    "OpenPanguMTPModel": ("openpangu_mtp", "OpenPanguMTP", ModelInfo()),
    "ParseAuxMTPModel": ("nemotron_parse3_5_mtp", "ParseAuxMTPModel", ModelInfo()),
    "Qwen3NextMTP": ("qwen3_next_mtp", "Qwen3NextMTP", ModelInfo(features={"eplb"})),
    "Step5MTP": (
        "vllm.models.step5",
        "Step5MTP",
        {
            "cuda": ModelInfo(features={"eplb", "multimodal"}),
            "rocm": ModelInfo(features={"multimodal"}),
        },
    ),
    "Qwen4ExpMTP": (
        "vllm.models.qwen4_exp",
        "Qwen4ExpMTP",
        {
            "cuda": ModelInfo(features={"eplb", "hc_sp", "pp", "replayssm"}),
            "xpu": ModelInfo(features={"eplb", "hc_sp", "pp"}),
            "cpu": ModelInfo(features={"eplb", "pp"}),
        },
    ),
    "Step3p5MTP": ("step3p5_mtp", "Step3p5MTP", ModelInfo()),
    "Qwen3_5MTP": (
        "vllm.models.qwen3_5",
        "Qwen3_5MTP",
        ModelInfo(features={"multimodal", "pp"}),
    ),
    "Qwen3_5MoeMTP": (
        "vllm.models.qwen3_5",
        "Qwen3_5MoeMTP",
        ModelInfo(features={"eplb", "multimodal", "pp"}),
    ),
    "InternS2MobiusMTP": (
        "interns2_mobius",
        "InternS2MobiusMTP",
        ModelInfo(features={"eplb", "multimodal", "pp"}),
    ),
    "HYV3MTPModel": ("hy_v3_mtp", "HYV3MTP", ModelInfo(tasks=set())),
    "HYV4MTPModel": ("vllm.models.hy_v4", "HYV4MTP", ModelInfo(tasks=set())),
    "HYV4DFlyModel": (
        "vllm.models.hy_v4",
        "HYV4DFlyForCausalLM",
        ModelInfo(
            speculator_config_class="vllm.models.hy_v4.dfly_config.HYV4DFlySpeculatorConfig"
        ),
    ),
    "KimiK3MTPModel": ("vllm.models.kimi_k3", "KimiK3MTP", ModelInfo()),
}

_TRANSFORMERS_SUPPORTED_MODELS = {
    # Text generation models
    "AXK1ForCausalLM": (
        "transformers",
        "TransformersMoEForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "ArceeForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "CwmForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "Ernie4_5ForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "ExaoneForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "FlexOlmoForCausalLM": (
        "transformers",
        "TransformersMoEForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "GemmaForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "GlmForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "GPTBigCodeForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "GPTJForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "GPTNeoXForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "HunYuanDenseV1ForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "HunYuanMoEV1ForCausalLM": (
        "transformers",
        "TransformersMoEForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "InternLM3ForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "IQuestCoderForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "Jais2ForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "Kolibri1ForCausalLM": (
        "transformers",
        "TransformersMoEForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "LlamaForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "MellumForCausalLM": (
        "transformers",
        "TransformersMoEForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "ModernBertDecoderForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "NanbeigeForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "OlmoForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "Olmo2ForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "Olmo3ForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "OlmoeForCausalLM": (
        "transformers",
        "TransformersMoEForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "Param2MoEForCausalLM": (
        "transformers",
        "TransformersMoEForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "PhiForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "Phi3ForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "Qwen2ForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "Qwen2MoeForCausalLM": (
        "transformers",
        "TransformersMoEForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "SarvamMLAForCausalLM": (
        "transformers",
        "TransformersMoEForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "SarvamMoEForCausalLM": (
        "transformers",
        "TransformersMoEForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    "SeedOssForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "SmolLM3ForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "StableLmForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "Starcoder2ForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "VaultGemmaForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "YoutuForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    # Embedding models
    "GteModel": (
        "transformers",
        "TransformersEmbeddingModel",
        ModelInfo(features={"lora", "pp"}, tasks={"pooling"}, seq_pooling="CLS"),
    ),
    "JinaEmbeddingsV3Model": (
        "transformers",
        "TransformersEmbeddingModel",
        ModelInfo(features={"lora", "pp"}, tasks={"pooling"}, seq_pooling="CLS"),
    ),
    "LlamaModel": (
        "transformers",
        "TransformersEmbeddingModel",
        ModelInfo(features={"lora", "pp"}, tasks={"pooling"}, seq_pooling="CLS"),
    ),
    "MistralModel": (
        "transformers",
        "TransformersEmbeddingModel",
        ModelInfo(features={"lora", "pp"}, tasks={"pooling"}, seq_pooling="CLS"),
    ),
    "Qwen2Model": (
        "transformers",
        "TransformersEmbeddingModel",
        ModelInfo(features={"lora", "pp"}, tasks={"pooling"}, seq_pooling="CLS"),
    ),
    # Multimodal models
    "AriaForConditionalGeneration": (
        "transformers",
        "TransformersMultiModalMoEForCausalLM",
        ModelInfo(features={"eplb", "lora", "multimodal", "pp"}),
    ),
    "Emu3ForConditionalGeneration": (
        "transformers",
        "TransformersMultiModalForCausalLM",
        ModelInfo(features={"lora", "multimodal", "pp"}),
    ),
    "GraniteDoclingForConditionalGeneration": (
        "transformers",
        "TransformersMultiModalForCausalLM",
        ModelInfo(features={"lora", "multimodal", "pp"}),
    ),
    "HunYuanVLForConditionalGeneration": (
        "transformers",
        "TransformersMultiModalForCausalLM",
        ModelInfo(features={"lora", "multimodal", "pp"}),
    ),
    "OmniASRForConditionalGeneration": (
        "transformers",
        "TransformersMultiModalForTranscription",
        ModelInfo(
            features={"lora", "multimodal", "pp"}, tasks={"generate", "transcription"}
        ),
    ),
    "VibeVoiceAsrForConditionalGeneration": (
        "transformers",
        "TransformersMultiModalForTranscription",
        ModelInfo(
            features={"lora", "multimodal", "pp"}, tasks={"generate", "transcription"}
        ),
    ),
}

_TRANSFORMERS_BACKEND_MODELS = {
    # Text generation models
    "TransformersForCausalLM": (
        "transformers",
        "TransformersForCausalLM",
        ModelInfo(features={"lora", "pp"}),
    ),
    "TransformersMoEForCausalLM": (
        "transformers",
        "TransformersMoEForCausalLM",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    # Multi-token prediction draft models
    "TransformersForMTP": (
        "transformers",
        "TransformersForMTP",
        ModelInfo(features={"lora", "pp"}),
    ),
    "TransformersMoEForMTP": (
        "transformers",
        "TransformersMoEForMTP",
        ModelInfo(features={"eplb", "lora", "pp"}),
    ),
    # Multimodal models
    "TransformersMultiModalForCausalLM": (
        "transformers",
        "TransformersMultiModalForCausalLM",
        ModelInfo(features={"lora", "multimodal", "pp"}),
    ),
    "TransformersMultiModalForTranscription": (
        "transformers",
        "TransformersMultiModalForTranscription",
        ModelInfo(
            features={"lora", "multimodal", "pp"}, tasks={"generate", "transcription"}
        ),
    ),
    "TransformersMultiModalMoEForCausalLM": (
        "transformers",
        "TransformersMultiModalMoEForCausalLM",
        ModelInfo(features={"eplb", "lora", "multimodal", "pp"}),
    ),
    # Embedding models
    "TransformersEmbeddingModel": (
        "transformers",
        "TransformersEmbeddingModel",
        ModelInfo(features={"lora", "pp"}, tasks={"pooling"}, seq_pooling="CLS"),
    ),
    "TransformersMoEEmbeddingModel": (
        "transformers",
        "TransformersMoEEmbeddingModel",
        ModelInfo(
            features={"eplb", "lora", "pp"}, tasks={"pooling"}, seq_pooling="CLS"
        ),
    ),
    "TransformersMultiModalEmbeddingModel": (
        "transformers",
        "TransformersMultiModalEmbeddingModel",
        ModelInfo(
            features={"lora", "multimodal", "pp"}, tasks={"pooling"}, seq_pooling="CLS"
        ),
    ),
    # Sequence classification models
    "TransformersForSequenceClassification": (
        "transformers",
        "TransformersForSequenceClassification",
        ModelInfo(
            features={"lora", "pp"},
            tasks={"pooling"},
            score_type="cross-encoder",
            seq_pooling="CLS",
        ),
    ),
    "TransformersMoEForSequenceClassification": (
        "transformers",
        "TransformersMoEForSequenceClassification",
        ModelInfo(
            features={"eplb", "lora", "pp"},
            tasks={"pooling"},
            score_type="cross-encoder",
            seq_pooling="CLS",
        ),
    ),
    "TransformersMultiModalForSequenceClassification": (
        "transformers",
        "TransformersMultiModalForSequenceClassification",
        ModelInfo(
            features={"lora", "multimodal", "pp"},
            tasks={"pooling"},
            score_type="cross-encoder",
            seq_pooling="CLS",
        ),
    ),
}

_VLLM_MODELS = {
    **_TEXT_GENERATION_MODELS,
    **_EMBEDDING_MODELS,
    **_LATE_INTERACTION_MODELS,
    **_REWARD_MODELS,
    **_TOKEN_CLASSIFICATION_MODELS,
    **_SEQUENCE_CLASSIFICATION_MODELS,
    **_MULTIMODAL_MODELS,
    **_SPECULATIVE_DECODING_MODELS,
    **_TRANSFORMERS_SUPPORTED_MODELS,
    **_TRANSFORMERS_BACKEND_MODELS,
}

_PREVIOUSLY_SUPPORTED_MODELS = {
    "Phi3SmallForCausalLM": "0.9.2",
    # encoder-decoder models except whisper
    # have been removed for V0 deprecation.
    "DonutForConditionalGeneration": "0.10.2",
    "MllamaForConditionalGeneration": "0.10.2",
    "MotifForCausalLM": "0.10.2",
    "Phi4FlashForCausalLM": "0.10.2",
    "Phi4MultimodalForCausalLM": "0.12.0",
    "JAISLMHeadModel": "0.22.0",
    "BaiChuanForCausalLM": "0.23.0",
    "BaichuanForCausalLM": "0.23.0",
    "BambaForCausalLM": "0.23.0",
    "Dots1ForCausalLM": "0.23.0",
    "ErnieForSequenceClassification": "0.23.0",
    "ErnieForTokenClassification": "0.23.0",
    "ErnieModel": "0.23.0",
    "InternLM2VEForCausalLM": "0.23.0",
    "InternLMForCausalLM": "0.23.0",
    "MiniMaxForCausalLM": "0.23.0",
    "MiniMaxM1ForCausalLM": "0.23.0",
    "MiniMaxText01ForCausalLM": "0.23.0",
    "MiniMaxVL01ForConditionalGeneration": "0.23.0",
    "QWenLMHeadModel": "0.23.0",
    "QwenVLForConditionalGeneration": "0.23.0",
    "XverseForCausalLM": "0.23.0",
    # Last version with Transformers v4
    "OpenPanguVLForConditionalGeneration": "0.23.0",
    "Tarsier2ForConditionalGeneration": "0.23.0",
    "AquilaForCausalLM": "0.24.0",
    "AquilaModel": "0.24.0",
    "AyaVisionForConditionalGeneration": "0.24.0",
    "Grok1ForCausalLM": "0.24.0",
    "Grok1ModelForCausalLM": "0.24.0",
    "MantisForConditionalGeneration": "0.24.0",
    "MusicFlamingoForConditionalGeneration": "0.24.0",
    "TarsierForConditionalGeneration": "0.24.0",
    "FuyuForCausalLM": "0.25.0",
    "PersimmonForCausalLM": "0.25.0",
    "TeleChatForCausalLM": "0.25.0",
    "OuroForCausalLM": "0.26.0",
    "Plamo2ForCausalLM": "0.26.0",
    "ArcticForCausalLM": "0.28.0",
    "ChameleonForConditionalGeneration": "0.28.0",
    "Cheers": "0.28.0",
    "CheersForConditionalGeneration": "0.28.0",
    "Fairseq2LlamaForCausalLM": "0.28.0",
    "FireRedLIDForConditionalGeneration": "0.28.0",
    "GritLM": "0.28.0",
    "HCXVisionForCausalLM": "0.28.0",
    "MPTForCausalLM": "0.28.0",
    "MptForCausalLM": "0.28.0",
    # Superseded by the generic "Terratorch" architecture
    "PrithviGeoSpatialMAE": "0.28.0",
    "RWForCausalLM": "0.28.0",
    "StableLMEpochForCausalLM": "0.28.0",
    "KeyeForConditionalGeneration": "0.33.0",
    "KeyeVL1_5ForConditionalGeneration": "0.33.0",
    "TeleChat2ForCausalLM": "0.34.0",
    "TeleChat3ForCausalLM": "0.34.0",
    "FalconMambaForCausalLM": "0.34.0",
    "JambaForCausalLM": "0.34.0",
    "JambaForSequenceClassification": "0.34.0",
    "MambaForCausalLM": "0.34.0",
    "TeleFLMForCausalLM": "0.34.0",
    "DbrxForCausalLM": "0.34.0",
}

_OOT_SUPPORTED_MODELS = {
    "BartModel": "https://github.com/vllm-project/bart-plugin",
    "BartForConditionalGeneration": "https://github.com/vllm-project/bart-plugin",
    "Florence2ForConditionalGeneration": "https://github.com/vllm-project/bart-plugin",
    "MBartForConditionalGeneration": "https://github.com/vllm-project/bart-plugin",
    "Nemotron3_5AsrForRNNT": "https://github.com/Sohaib-Ahmed21/vllm-nemotron-asr-plugin",
}


class _BaseRegisteredModel(ABC):
    @abstractmethod
    def load_model_cls(self) -> type[nn.Module]:
        raise NotImplementedError


@dataclass(frozen=True)
class _RegisteredModel(_BaseRegisteredModel):
    """Represents a model that has already been imported in the main process."""

    model_cls: type[nn.Module]
    info: ModelInfo = field(compare=False)

    def load_model_cls(self) -> type[nn.Module]:
        return self.model_cls


@dataclass(frozen=True)
class _LazyRegisteredModel(_BaseRegisteredModel):
    """Represents a model that has not been imported in the main process."""

    module_name: str
    class_name: str
    # None: inferred from the class on first lookup (imports it).
    info: ModelInfo | None = field(default=None, compare=False)
    # Platform -> declaration, where the family loads another class there.
    platform_info: dict[str, ModelInfo] = field(default_factory=dict, compare=False)

    def load_model_cls(self) -> type[nn.Module]:
        mod = importlib.import_module(self.module_name)
        return getattr(mod, self.class_name)


def _supports_eplb(model_cls: type) -> bool:
    """Implements `MixtureOfExperts`, or its language model class does, and
    doesn't opt out with `supports_eplb = False`."""
    from vllm.model_executor.models.interfaces import MixtureOfExperts

    inner = getattr(model_cls, "language_model_cls", None)
    return bool(getattr(model_cls, "supports_eplb", True)) and any(
        isinstance(c, type) and MixtureOfExperts in c.__mro__
        for c in (model_cls, inner)
    )


def infer_model_info(model_cls: type[nn.Module]) -> ModelInfo:
    """What a model class's interfaces and attributes say it supports; used for
    classes registered without a declaration."""
    from vllm.model_executor.models import interfaces as i
    from vllm.model_executor.models import interfaces_base as b

    flags = {
        "lora": i.supports_lora,
        "eplb": _supports_eplb,
        "multimodal": i.supports_multimodal,
        "pp": i.supports_pp,
        "hc_sp": i.supports_hc_sp,
        "replayssm": i.supports_replayssm,
        "kv_cache_grouping": i.supports_kv_cache_grouping,
        "multi_kv_head_dcp": lambda m: getattr(m, "supports_multi_kv_head_dcp", False),
        "mm_encoder_tp_data": i.supports_multimodal_encoder_tp_data,
        "mm_device_normalize": lambda m: getattr(
            m, "supports_mm_device_do_normalize", False
        ),
    }
    transcription = i.supports_transcription(model_cls)
    tasks = {
        "generate": b.is_text_generation_model(model_cls),
        "pooling": b.is_pooling_model(model_cls),
        "transcription": transcription,
        "transcription_only": transcription and model_cls.supports_transcription_only,
    }
    kind = (
        "hybrid"
        if i.is_hybrid(model_cls)
        else "attention_free"
        if i.is_attention_free(model_cls)
        else "default"
    )
    inputs = {
        "raw_tokens": i.requires_raw_input_tokens(model_cls),
        "mm_raw_only": i.supports_multimodal_raw_input_only(model_cls),
    }
    config_cls = getattr(model_cls, "speculator_config_class", None)
    return ModelInfo(
        features={f for f, check in flags.items() if check(model_cls)},
        tasks={t for t, ok in tasks.items() if ok},
        score_type=b.get_score_type(model_cls),
        seq_pooling=b.get_default_seq_pooling_type(model_cls),
        tok_pooling=b.get_default_tok_pooling_type(model_cls),
        attn_type=b.get_attn_type(model_cls),
        kind=kind,
        has_inner_state=i.has_inner_state(model_cls),
        has_noops=i.has_noops(model_cls),
        inputs={n for n, ok in inputs.items() if ok},
        speculator_config_class=(
            f"{config_cls.__module__}.{config_cls.__qualname__}" if config_cls else None
        ),
        video_pruning_methods=tuple(
            getattr(model_cls, "supported_video_pruning_methods", ())
        ),
    )


@lru_cache(maxsize=128)
def _infer_lazy(model_arch: str, model: _BaseRegisteredModel) -> ModelInfo | None:
    model_cls = _try_load_model_cls(model_arch, model)
    if model_cls is None:
        return None
    try:
        return infer_model_info(model_cls)
    except Exception:
        logger.exception("Error in inspecting model architecture '%s'", model_arch)
        return None


@lru_cache(maxsize=128)
def _try_load_model_cls(
    model_arch: str,
    model: _BaseRegisteredModel,
) -> type[nn.Module] | None:
    from vllm.platforms import current_platform

    current_platform.verify_model_arch(model_arch)
    try:
        return model.load_model_cls()
    except Exception:
        logger.exception("Error in loading model architecture '%s'", model_arch)
        return None


@dataclass
class _ModelRegistry:
    # Keyed by model_arch
    models: dict[str, _BaseRegisteredModel] = field(default_factory=dict)

    def get_supported_archs(self) -> Set[str]:
        return self.models.keys()

    def register_model(
        self,
        model_arch: str,
        model_cls: type[nn.Module] | str,
        model_info: ModelInfo | None = None,
    ) -> None:
        """Register an external model to be used in vLLM.

        `model_cls` can be either:

        - A [`torch.nn.Module`][] class directly referencing the model.
        - A string in the format `<module>:<class>` which can be used to
          lazily import the model. This is useful to avoid initializing CUDA
          when importing the model and thus the related error
          `RuntimeError: Cannot re-initialize CUDA in forked subprocess`.

        `model_info` declares what the model supports (see
        `vllm.models.model_info.ModelInfo`). Without it, a class is inspected
        here, and a lazy `<module>:<class>` is imported on first lookup.
        """
        if not isinstance(model_arch, str):
            msg = f"`model_arch` should be a string, not a {type(model_arch)}"
            raise TypeError(msg)

        if model_arch in self.models:
            logger.debug(
                "Model architecture %s is already registered, and will be "
                "overwritten by the new model class %s.",
                model_arch,
                model_cls,
            )

        if model_info is None and isinstance(model_cls, str):
            logger.warning(
                "register_model(%r, %r) has no model_info: the class will be "
                "imported in this process to read what it supports, so it must "
                "not initialize CUDA on import. Pass model_info=ModelInfo(...) "
                "to keep it lazy.",
                model_arch,
                model_cls,
            )

        model: _BaseRegisteredModel
        if isinstance(model_cls, str):
            split_str = model_cls.split(":")
            if len(split_str) != 2:
                msg = "Expected a string in the format `<module>:<class>`"
                raise ValueError(msg)

            model = _LazyRegisteredModel(*split_str, info=model_info)
        elif isinstance(model_cls, type) and issubclass(model_cls, nn.Module):
            info = model_info or infer_model_info(model_cls)
            model = _RegisteredModel(model_cls, info=info)
        else:
            msg = (
                "`model_cls` should be a string or PyTorch model class, "
                f"not a {type(model_cls)}"
            )
            raise TypeError(msg)

        self.models[model_arch] = model

    def _raise_for_unsupported(self, architectures: list[str]):
        all_supported_archs = self.get_supported_archs()

        if any(arch in all_supported_archs for arch in architectures):
            raise ValueError(
                f"Model architectures {architectures} failed "
                "to be inspected. Please check the logs for more details."
            )

        for arch in architectures:
            if arch in _PREVIOUSLY_SUPPORTED_MODELS:
                previous_version = _PREVIOUSLY_SUPPORTED_MODELS[arch]

                raise ValueError(
                    f"Model architecture {arch} was supported in vLLM until "
                    f"v{previous_version}, and is not supported anymore. "
                    "Please use an older version of vLLM if you want to "
                    "use this model architecture."
                )
            if arch in _OOT_SUPPORTED_MODELS:
                plugin_url = _OOT_SUPPORTED_MODELS[arch]

                raise ValueError(
                    f"Model architecture {arch} is not supported in-tree anymore. "
                    f"Please install the plugin at {plugin_url} if you want to "
                    "use this model architecture."
                )

        raise ValueError(
            f"Model architectures {architectures} are not supported for now. "
            f"Supported architectures: {all_supported_archs}"
        )

    def _try_load_model_cls(self, model_arch: str) -> type[nn.Module] | None:
        if model_arch not in self.models:
            return None

        return _try_load_model_cls(model_arch, self.models[model_arch])

    def _try_inspect_model_cls(self, model_arch: str) -> ModelInfo | None:
        if model_arch not in self.models:
            return None
        model = self.models[model_arch]
        if not isinstance(model, _LazyRegisteredModel):
            assert isinstance(model, _RegisteredModel)
            return model.info
        if model.platform_info:
            return model.platform_info.get(_platform_key(), model.info)
        return model.info or _infer_lazy(model_arch, model)

    def class_name(self, architecture: str, model_config: ModelConfig) -> str:
        """The name of the class registered for `architecture`."""
        model = self.models.get(self._normalize_arch(architecture, model_config))
        if isinstance(model, _LazyRegisteredModel):
            return model.class_name
        return architecture if model is None else model.load_model_cls().__name__

    def _try_resolve_transformers(
        self,
        architecture: str,
        model_config: ModelConfig,
    ) -> str | None:
        if architecture in _TRANSFORMERS_BACKEND_MODELS:
            return architecture
        if supported := _TRANSFORMERS_SUPPORTED_MODELS.get(architecture):
            return supported[1]

        if not model_config.trust_remote_code:
            # `architectures` may name a class that Transformers doesn't have, so use
            # the class `AutoModel` builds for the config instead.
            model_type = model_config.hf_config.model_type
            if name := MODEL_MAPPING_NAMES.get(model_type):
                architecture = name[0] if isinstance(name, tuple) else name

        auto_map: dict[str, str] = (
            getattr(model_config.hf_config, "auto_map", None) or dict()
        )

        # Make sure that config class is always initialized before model class,
        # otherwise the model class won't be able to access the config class,
        # the expected auto_map should have correct order like:
        # "auto_map": {
        #     "AutoConfig": "<your-repo-name>--<config-name>",
        #     "AutoModel": "<your-repo-name>--<config-name>",
        #     "AutoModelFor<Task>": "<your-repo-name>--<config-name>",
        # },
        for prefix in ("AutoConfig", "AutoModel"):
            for name, module in auto_map.items():
                if name.startswith(prefix):
                    try_get_class_from_dynamic_module(
                        module,
                        model_config.model,
                        revision=model_config.revision,
                        code_revision=model_config.code_revision,
                        trust_remote_code=model_config.trust_remote_code,
                        warn_on_fail=False,
                    )

        model_module = getattr(transformers, architecture, None)

        if model_module is None:
            for name, module in auto_map.items():
                if name.startswith("AutoModel"):
                    model_module = try_get_class_from_dynamic_module(
                        module,
                        model_config.model,
                        revision=model_config.revision,
                        code_revision=model_config.code_revision,
                        trust_remote_code=model_config.trust_remote_code,
                        warn_on_fail=True,
                    )
                    if model_module is not None:
                        break
            else:
                if model_config.model_impl != "transformers":
                    return None

                raise ValueError(
                    f"Cannot find model module. {architecture!r} is not a "
                    "registered model in the Transformers library (only "
                    "relevant if the model is meant to be in Transformers) "
                    "and 'AutoModel' is not present in the model config's "
                    "'auto_map' (relevant if the model is custom)."
                )

        if not issubclass(model_module, transformers.PreTrainedModel):
            if model_config.model_impl != "transformers":
                return None

            msg = f"{model_module.__name__!r} is not a Transformers `PreTrainedModel`."
            raise ValueError(msg)

        transformers_model_cls: type[transformers.PreTrainedModel] = model_module
        if not (
            transformers_model_cls.is_backend_compatible()
            or transformers_model_cls._can_set_attn_implementation()
        ):
            if model_config.model_impl != "transformers":
                return None

            raise ValueError(
                f"The Transformers implementation of {architecture!r} "
                "is not compatible with vLLM."
            )

        return model_config._get_transformers_backend_cls()

    def _normalize_arch(
        self,
        architecture: str,
        model_config: ModelConfig,
    ) -> str:
        if architecture in self.models:
            return architecture

        # This may be called in order to resolve runner_type and convert_type
        # in the first place, in which case we consider the default match
        match = try_match_architecture_defaults(
            architecture,
            runner_type=getattr(model_config, "runner_type", None),
            convert_type=getattr(model_config, "convert_type", None),
        )
        if match:
            suffix, _ = match

            # Get the name of the base model to convert
            for repl_suffix, _ in iter_architecture_defaults():
                base_arch = architecture.replace(suffix, repl_suffix)
                if base_arch in self.models:
                    return base_arch

        return architecture

    def inspect_model_cls(
        self,
        architectures: str | list[str],
        model_config: ModelConfig,
    ) -> tuple[ModelInfo, str]:
        if isinstance(architectures, str):
            architectures = [architectures]
        if not architectures:
            raise ValueError("No model architectures are specified")

        # Require transformers impl
        if model_config.model_impl == "transformers":
            arch = self._try_resolve_transformers(architectures[0], model_config)
            if arch is not None:
                model_info = self._try_inspect_model_cls(arch)
                if model_info is not None:
                    return (model_info, arch)
        elif model_config.model_impl == "terratorch":
            model_info = self._try_inspect_model_cls("Terratorch")
            assert model_info is not None
            return (model_info, "Terratorch")

        # Fallback to transformers impl (after resolving convert_type)
        if (
            all(arch not in self.models for arch in architectures)
            and model_config.model_impl == "auto"
            and getattr(model_config, "convert_type", "none") == "none"
        ):
            arch = self._try_resolve_transformers(architectures[0], model_config)
            if arch is not None:
                model_info = self._try_inspect_model_cls(arch)
                if model_info is not None:
                    return (model_info, arch)

        for arch in architectures:
            normalized_arch = self._normalize_arch(arch, model_config)
            model_info = self._try_inspect_model_cls(normalized_arch)
            if model_info is not None:
                return (model_info, arch)

        # Fallback to transformers impl (before resolving runner_type)
        if (
            all(arch not in self.models for arch in architectures)
            and model_config.model_impl == "auto"
        ):
            arch = self._try_resolve_transformers(architectures[0], model_config)
            if arch is not None:
                model_info = self._try_inspect_model_cls(arch)
                if model_info is not None:
                    return (model_info, arch)

        return self._raise_for_unsupported(architectures)

    def resolve_model_cls(
        self,
        architectures: str | list[str],
        model_config: ModelConfig,
    ) -> tuple[type[nn.Module], str]:
        if isinstance(architectures, str):
            architectures = [architectures]
        if not architectures:
            raise ValueError("No model architectures are specified")

        # Require transformers impl
        if model_config.model_impl == "transformers":
            arch = self._try_resolve_transformers(architectures[0], model_config)
            if arch is not None:
                model_cls = self._try_load_model_cls(arch)
                if model_cls is not None:
                    return (model_cls, arch)
        elif model_config.model_impl == "terratorch":
            arch = "Terratorch"
            model_cls = self._try_load_model_cls(arch)
            if model_cls is not None:
                return (model_cls, arch)

        # Fallback to transformers impl (after resolving convert_type)
        if (
            all(arch not in self.models for arch in architectures)
            and model_config.model_impl == "auto"
            and getattr(model_config, "convert_type", "none") == "none"
        ):
            arch = self._try_resolve_transformers(architectures[0], model_config)
            if arch is not None:
                model_cls = self._try_load_model_cls(arch)
                if model_cls is not None:
                    return (model_cls, arch)

        for arch in architectures:
            normalized_arch = self._normalize_arch(arch, model_config)
            model_cls = self._try_load_model_cls(normalized_arch)
            if model_cls is not None:
                return (model_cls, arch)

        # Fallback to transformers impl (before resolving runner_type)
        if (
            all(arch not in self.models for arch in architectures)
            and model_config.model_impl == "auto"
        ):
            arch = self._try_resolve_transformers(architectures[0], model_config)
            if arch is not None:
                model_cls = self._try_load_model_cls(arch)
                if model_cls is not None:
                    return (model_cls, arch)

        return self._raise_for_unsupported(architectures)

    def is_text_generation_model(
        self,
        architectures: str | list[str],
        model_config: ModelConfig,
    ) -> bool:
        model_info, _ = self.inspect_model_cls(architectures, model_config)
        return "generate" in model_info.tasks

    def is_pooling_model(
        self,
        architectures: str | list[str],
        model_config: ModelConfig,
    ) -> bool:
        model_info, _ = self.inspect_model_cls(architectures, model_config)
        return "pooling" in model_info.tasks

    def is_multimodal_model(
        self,
        architectures: str | list[str],
        model_config: ModelConfig,
    ) -> bool:
        model_info, _ = self.inspect_model_cls(architectures, model_config)
        return "multimodal" in model_info.features

    def is_pp_supported_model(
        self,
        architectures: str | list[str],
        model_config: ModelConfig,
    ) -> bool:
        model_info, _ = self.inspect_model_cls(architectures, model_config)
        return "pp" in model_info.features

    def is_hc_sp_supported_model(
        self,
        architectures: str | list[str],
        model_config: ModelConfig,
    ) -> bool:
        """Check support for HC SP without changing MoE parallelism."""
        model_info, _ = self.inspect_model_cls(architectures, model_config)
        return "hc_sp" in model_info.features


def _resolve_module_name(mod_relname: str) -> str:
    # Allow registry entries to point at fully-qualified module paths (e.g.
    # ``vllm.models.deepseek_v4``) for models that live outside the legacy
    # ``vllm.model_executor.models`` flat layout.
    if mod_relname.startswith("vllm."):
        return mod_relname
    return f"vllm.model_executor.models.{mod_relname}"


def _platform_key() -> str:
    from vllm.platforms import current_platform

    if current_platform.is_rocm():
        return "rocm"
    if current_platform.is_xpu():
        return "xpu"
    return "cpu" if current_platform.is_cpu() else "cuda"


ModelRegistry = _ModelRegistry(
    {
        model_arch: _LazyRegisteredModel(
            module_name=_resolve_module_name(mod_relname),
            class_name=cls_name,
            # "cuda" is also the declaration for platforms a dict doesn't name.
            info=info["cuda"] if isinstance(info, dict) else info,
            platform_info=info if isinstance(info, dict) else {},
        )
        for model_arch, (mod_relname, cls_name, info) in _VLLM_MODELS.items()
    }
)
