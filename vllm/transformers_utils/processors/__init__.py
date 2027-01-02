# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multi-modal processors may be defined in this directory for the following
reasons:

- There is no processing file defined by HF Hub or Transformers library.
- There is a need to override the existing processor to support vLLM.
"""

import importlib

__all__ = [
    "BagelProcessor",
    "BailingMM2ImageProcessor",
    "BailingMM2Processor",
    "CohereASRProcessor",
    "DeepseekVLV2Processor",
    "FireRedASR2Processor",
    "FunASRProcessor",
    "GLM4VProcessor",
    "H2OVLProcessor",
    "HYV4VLProcessor",
    "Moondream3Processor",
    "IsaacProcessor",
    "KimiAudioProcessor",
    "KimiK25Processor",
    "KimiK3Processor",
    "Lfm3AudioProcessor",
    "Lfm3OmniProcessor",
    "Lfm3VlProcessor",
    "MiMoOmniProcessor",
    "MingASRFeatureExtractor",
    "MiniCPMOProcessor",
    "MiniCPMVProcessor",
    "MiniMaxM3VLImageProcessor",
    "MiniMaxM3VLVideoProcessor",
    "MiniMaxVLProcessor",
    "MistralCommonPixtralProcessor",
    "MistralCommonVoxtralProcessor",
    "MistralContrastiveImageProcessor",
    "MistralContrastiveProcessor",
    "MistralContrastiveVideoProcessor",
    "Molmo3Processor",
    "NanoNemotronVLProcessor",
    "NemotronVLProcessor",
    "LlamaNemotronVLEmbedProcessor",
    "NVLMProcessor",
    "OpenVLAProcessor",
    "OvisProcessor",
    "Ovis2_5Processor",
    "Step3VLProcessor",
]

_CLASS_TO_MODULE: dict[str, str] = {
    "BagelProcessor": "vllm.transformers_utils.processors.bagel",
    "BailingMM2ImageProcessor": "vllm.transformers_utils.processors.bailing_moe_v3_vl",
    "BailingMM2Processor": "vllm.transformers_utils.processors.bailing_moe_v3_vl",
    "CohereASRProcessor": "vllm.transformers_utils.processors.cohere_asr",
    "DeepseekVLV2Processor": "vllm.transformers_utils.processors.deepseek_vl2",
    "FireRedASR2Processor": "vllm.transformers_utils.processors.fireredasr2",
    "FunASRProcessor": "vllm.transformers_utils.processors.funasr",
    "GLM4VProcessor": "vllm.transformers_utils.processors.glm4v",
    "H2OVLProcessor": "vllm.transformers_utils.processors.h2ovl",
    "HYV4VLProcessor": "vllm.transformers_utils.processors.hy_v4",
    "IsaacProcessor": "vllm.transformers_utils.processors.isaac",
    "KimiAudioProcessor": "vllm.transformers_utils.processors.kimi_audio",
    "KimiK25Processor": "vllm.transformers_utils.processors.kimi_k25",
    "KimiK3Processor": "vllm.transformers_utils.processors.kimi_k3",
    "Lfm3AudioProcessor": "vllm.transformers_utils.processors.lfm3_audio",
    "Lfm3OmniProcessor": "vllm.transformers_utils.processors.lfm3_omni",
    "Lfm3VlProcessor": "vllm.transformers_utils.processors.lfm3_vl",
    "MiMoOmniProcessor": "vllm.transformers_utils.processors.mimo_v2_omni",
    "MingASRFeatureExtractor": "vllm.transformers_utils.processors.ming_audio",
    "MiniCPMOProcessor": "vllm.transformers_utils.processors.minicpmo",
    "MiniCPMVProcessor": "vllm.transformers_utils.processors.minicpmv",
    "MiniMaxM3VLImageProcessor": "vllm.transformers_utils.processors.minimax_m3",
    "MiniMaxM3VLVideoProcessor": "vllm.transformers_utils.processors.minimax_m3",
    "MiniMaxVLProcessor": "vllm.transformers_utils.processors.minimax_m3",
    "MistralCommonPixtralProcessor": "vllm.transformers_utils.processors.pixtral",
    "MistralCommonVoxtralProcessor": "vllm.transformers_utils.processors.voxtral",
    "MistralContrastiveImageProcessor": "vllm.models.mistral.clipstral.processing",
    "MistralContrastiveProcessor": "vllm.models.mistral.clipstral.processing",
    "MistralContrastiveVideoProcessor": "vllm.models.mistral.clipstral.processing",
    "Molmo3Processor": "vllm.transformers_utils.processors.molmo3",
    "Moondream3Processor": "vllm.transformers_utils.processors.moondream3",
    "NanoNemotronVLProcessor": "vllm.transformers_utils.processors.nano_nemotron_vl",
    "NemotronVLProcessor": "vllm.transformers_utils.processors.nemotron_vl",
    "LlamaNemotronVLEmbedProcessor": "vllm.transformers_utils.processors.nemotron_vl",
    "NVLMProcessor": "vllm.transformers_utils.processors.nvlm_d",
    "OpenVLAProcessor": "vllm.transformers_utils.processors.openvla",
    "OvisProcessor": "vllm.transformers_utils.processors.ovis",
    "Ovis2_5Processor": "vllm.transformers_utils.processors.ovis2_5",
    "Step3VLProcessor": "vllm.transformers_utils.processors.step3_vl",
}


def __getattr__(name: str):
    if name in _CLASS_TO_MODULE:
        module_name = _CLASS_TO_MODULE[name]
        module = importlib.import_module(module_name)
        return getattr(module, name)

    raise AttributeError(f"module 'processors' has no attribute '{name}'")


def __dir__():
    return sorted(list(__all__))
