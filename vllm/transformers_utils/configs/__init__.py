# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model configs may be defined in this directory for the following reasons:

- There is no configuration file defined by HF Hub or Transformers library.
- There is a need to override the existing config to support vLLM.
- The HF model_type isn't recognized by the Transformers library but can
  be mapped to an existing Transformers config, such as
  deepseek-ai/DeepSeek-V3.2-Exp.
"""

from __future__ import annotations

import importlib

_CLASS_TO_MODULE: dict[str, str] = {
    "Alpamayo2EdgeConfig": "vllm.transformers_utils.configs.alpamayo2_edge",
    "Alpamayo2SuperConfig": "vllm.transformers_utils.configs.alpamayo2_super",
    "BagelConfig": "vllm.transformers_utils.configs.bagel",
    "BailingMoeV3TextConfig": "vllm.transformers_utils.configs.bailing_moe_v3_vl",
    "BailingMoeV3VisionConfig": "vllm.transformers_utils.configs.bailing_moe_v3_vl",
    "BailingMoeV3VLConfig": "vllm.transformers_utils.configs.bailing_moe_v3_vl",
    "BeamConfig": "vllm.transformers_utils.configs.beam",
    "ChatGLMConfig": "vllm.transformers_utils.configs.chatglm",
    "CohereAsrV2Config": "vllm.transformers_utils.configs.cohere_asr_v2",
    "CohereDSparkConfig": "vllm.transformers_utils.configs.cohere_dspark",
    "ColUltraVBertConfig": "vllm.transformers_utils.configs.colultravbert",
    "ColQwen3Config": "vllm.transformers_utils.configs.colqwen3",
    "OpsColQwen3Config": "vllm.transformers_utils.configs.colqwen3",
    "Qwen3VLNemotronEmbedConfig": "vllm.transformers_utils.configs.colqwen3",
    "DeepseekVLV2Config": "vllm.transformers_utils.configs.deepseek_vl2",
    "DeepseekV41Config": "vllm.transformers_utils.configs.deepseek_v41",
    "DoryConfig": "vllm.transformers_utils.configs.dory",
    "Dots3NoteConfig": "vllm.transformers_utils.configs.dots3_note",
    "K3DSparkConfig": "vllm.transformers_utils.configs.k3_dspark",
    "DotsOCRConfig": "vllm.transformers_utils.configs.dotsocr",
    "EAGLEConfig": "vllm.transformers_utils.configs.eagle",
    "ErgoConfig": "vllm.models.ergo.configs",
    "FunAudioChatConfig": "vllm.transformers_utils.configs.funaudiochat",
    "FunAudioChatAudioEncoderConfig": "vllm.transformers_utils.configs.funaudiochat",
    "HYV4Config": "vllm.transformers_utils.configs.hy_v4",
    "HYV4FlashConfig": "vllm.models.hy_v4_flash.configs",
    "HYV4FlashVLConfig": "vllm.models.hy_v4_flash.configs",
    "HYV4VLConfig": "vllm.transformers_utils.configs.hy_v4",
    "HYV4VLVisionConfig": "vllm.transformers_utils.configs.hy_v4",
    "IsaacConfig": "vllm.transformers_utils.configs.isaac",
    "MiDashengLMConfig": "vllm.transformers_utils.configs.midashenglm",
    "MiniCPM5MoEConfig": "vllm.transformers_utils.configs.minicpm5_moe",
    "MingV3ASRConfig": "vllm.transformers_utils.configs.ming_v3_asr",
    "MiniMaxM3MTPConfig": "vllm.transformers_utils.configs.minimax_m3",
    "MistralContrastiveConfig": "vllm.models.mistral.clipstral.configs",
    "MistralContrastiveTextConfig": "vllm.models.mistral.clipstral.configs",
    "Molmo3Config": "vllm.transformers_utils.configs.molmo3",
    "Moondream3Config": "vllm.transformers_utils.configs.moondream3",
    "Moondream3TextConfig": "vllm.transformers_utils.configs.moondream3",
    "Moondream3VisionConfig": "vllm.transformers_utils.configs.moondream3",
    "Nemotron3_5TranscribeConfig": (
        "vllm.transformers_utils.configs.nemotron3_5_transcribe"
    ),
    "MoonViTConfig": "vllm.transformers_utils.configs.moonvit",
    "KimiLinearConfig": "vllm.transformers_utils.configs.kimi_linear",
    "KimiVLConfig": "vllm.transformers_utils.configs.kimi_vl",
    "Lfm3Config": "vllm.transformers_utils.configs.lfm3",
    "Lfm3AudioConfig": "vllm.transformers_utils.configs.lfm3_audio",
    "Lfm3OmniConfig": "vllm.transformers_utils.configs.lfm3_omni",
    "Lfm3VlConfig": "vllm.transformers_utils.configs.lfm3_vl",
    "Lfm3VlVisionConfig": "vllm.transformers_utils.configs.lfm3_vl",
    "MuseSparkTextConfig": "vllm.transformers_utils.configs.muse_spark",
    "MuseSparkVisionConfig": "vllm.transformers_utils.configs.muse_spark",
    "MuseSparkAudioConfig": "vllm.transformers_utils.configs.muse_spark",
    "MuseSparkDSparkConfig": "vllm.transformers_utils.configs.muse_spark",
    "MuseSparkConfig": "vllm.transformers_utils.configs.muse_spark",
    "KimiK3Config": "vllm.transformers_utils.configs.kimi_k3",
    "KimiK3VisionConfig": "vllm.transformers_utils.configs.kimi_k3",
    "NemotronLabsDiffusionConfig": (
        "vllm.transformers_utils.configs.nemotron_labs_diffusion"
    ),
    "OpenVLAConfig": "vllm.transformers_utils.configs.openvla",
    "OvisConfig": "vllm.transformers_utils.configs.ovis",
    "Param2EmbeddingConfig": "vllm.transformers_utils.configs.param2_embedding",
    "PixelShuffleSiglip2VisionConfig": "vllm.transformers_utils.configs.isaac",
    "RicursiveConfig": "vllm.transformers_utils.configs.ricursive",
    "SpeculatorsConfig": "vllm.transformers_utils.configs.speculators",
    "UltravoxConfig": "vllm.transformers_utils.configs.ultravox",
    "UnlimitedOCRConfig": "vllm.transformers_utils.configs.unlimited_ocr",
    "Step3VLConfig": "vllm.transformers_utils.configs.step3_vl",
    "Step3VisionEncoderConfig": "vllm.transformers_utils.configs.step3_vl",
    "Step3TextConfig": "vllm.transformers_utils.configs.step3_vl",
    "PerceptionEncoderConfig": "vllm.transformers_utils.configs.step5",
    "Step5Config": "vllm.transformers_utils.configs.step5",
    "Step5VLConfig": "vllm.transformers_utils.configs.step5",
    "FlintConfig": "vllm.models.flint.configs",
    "Inkling2ModelConfig": "vllm.models.inkling2.configs",
    "Inkling2MMConfig": "vllm.models.inkling2.configs",
    "Inkling2LoopMMConfig": "vllm.models.inkling2.configs",
    # Upstream Transformers classes registered in _CONFIG_REGISTRY
    "DeepseekV3Config": "transformers",
    "HyperCLOVAXConfig": "transformers",
    "Kimi_K25Config": "transformers",
    "MiniMaxM3VLConfig": "transformers",
    "Step3p7TextConfig": "transformers",
}

__all__ = [
    "Alpamayo2EdgeConfig",
    "Alpamayo2SuperConfig",
    "BagelConfig",
    "BailingMoeV3TextConfig",
    "BailingMoeV3VisionConfig",
    "BailingMoeV3VLConfig",
    "BeamConfig",
    "ChatGLMConfig",
    "CohereAsrV2Config",
    "CohereDSparkConfig",
    "ColUltraVBertConfig",
    "ColQwen3Config",
    "OpsColQwen3Config",
    "Qwen3VLNemotronEmbedConfig",
    "DeepseekVLV2Config",
    "DeepseekV3Config",
    "DoryConfig",
    "Dots3NoteConfig",
    "K3DSparkConfig",
    "DotsOCRConfig",
    "EAGLEConfig",
    "ErgoConfig",
    "FunAudioChatConfig",
    "FunAudioChatAudioEncoderConfig",
    "HYV4Config",
    "HyperCLOVAXConfig",
    "IsaacConfig",
    "MiDashengLMConfig",
    "MiniCPM5MoEConfig",
    "MingV3ASRConfig",
    "MiniMaxM3MTPConfig",
    "MiniMaxM3VLConfig",
    "MistralContrastiveConfig",
    "MistralContrastiveTextConfig",
    "Molmo3Config",
    "NemotronLabsDiffusionConfig",
    "Moondream3Config",
    "Moondream3TextConfig",
    "Moondream3VisionConfig",
    "Nemotron3_5TranscribeConfig",
    "MoonViTConfig",
    "KimiLinearConfig",
    "KimiVLConfig",
    "Kimi_K25Config",
    "Lfm3Config",
    "Lfm3AudioConfig",
    "Lfm3OmniConfig",
    "Lfm3VlConfig",
    "Lfm3VlVisionConfig",
    "MuseSparkTextConfig",
    "MuseSparkVisionConfig",
    "MuseSparkAudioConfig",
    "MuseSparkDSparkConfig",
    "MuseSparkConfig",
    "KimiK3Config",
    "KimiK3VisionConfig",
    "OpenVLAConfig",
    "OvisConfig",
    "Param2EmbeddingConfig",
    "PixelShuffleSiglip2VisionConfig",
    "RicursiveConfig",
    "SpeculatorsConfig",
    "UltravoxConfig",
    "UnlimitedOCRConfig",
    "Step3VLConfig",
    "Step3VisionEncoderConfig",
    "Step3TextConfig",
    "Step3p7TextConfig",
    "PerceptionEncoderConfig",
    "Step5Config",
    "Step5VLConfig",
    "FlintConfig",
    "Inkling2ModelConfig",
    "Inkling2MMConfig",
    "Inkling2LoopMMConfig",
]


def __getattr__(name: str):
    if name in _CLASS_TO_MODULE:
        module_name = _CLASS_TO_MODULE[name]
        module = importlib.import_module(module_name)
        return getattr(module, name)

    raise AttributeError(f"module 'configs' has no attribute '{name}'")


def __dir__():
    return sorted(list(__all__))
