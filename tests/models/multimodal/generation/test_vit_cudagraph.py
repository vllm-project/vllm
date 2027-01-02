# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from dataclasses import dataclass, field
from functools import partial

import pytest
from mistral_common.protocol.instruct.chunk import ImageChunk, TextChunk
from mistral_common.protocol.instruct.messages import AssistantMessage, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from transformers import (
    Glm4vConfig,
    Kimi_K25Config,
    Qwen2_5_VLConfig,
    Qwen2VLConfig,
    Qwen3VLConfig,
)

from vllm.multimodal.video import sample_frames_from_video
from vllm.platforms import current_platform
from vllm.tokenizers.mistral import MistralTokenizer
from vllm.transformers_utils.configs.kimi_k3 import KimiK3Config
from vllm.transformers_utils.configs.kimi_vl import KimiVLConfig

from ....config_utils import create_test_vllm_config
from ....conftest import IMAGE_ASSETS, VIDEO_ASSETS
from ...utils import dummy_hf_overrides
from .vlm_utils.builders import sample_frames_with_video_metadata


@dataclass(slots=True)
class VitCudagraphTestConfig:
    model: str
    modalities: list[str] = field(default_factory=lambda: ["image", "video"])
    image_prompt: str | None = None
    video_prompt: str | None = None
    dtype: str = "bfloat16"
    max_model_len: int = 4096
    max_tokens: int = 64
    max_num_seqs: int = 2
    num_video_frames: int = 16
    needs_video_metadata: bool = False
    vllm_runner_kwargs: dict = field(default_factory=dict)
    compilation_config_overrides: dict = field(default_factory=dict)
    # Mistral-format models need the image token grid inserted by the
    # tokenizer's chat encoding, so `image_prompt` is used as the text chunk.
    mistral_chat_prompt: bool = False
    marks: list = field(default_factory=list)
    skip: bool = False


def params_with_marks(
    configs: dict[str, VitCudagraphTestConfig],
) -> list[object]:
    return [
        pytest.param(model_id, marks=cfg.marks) for model_id, cfg in configs.items()
    ]


def qwen_vl_chat_template(content: str) -> str:
    return f"<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n"


def internvl_chat_template(content: str) -> str:
    return f"<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n"


def kimi_vl_chat_template(content: str) -> str:
    return (
        f"<|im_user|>user<|im_middle|>{content}<|im_end|>"
        "<|im_assistant|>assistant<|im_middle|>"
    )


def deepseek_v41_chat_template(content: str) -> str:
    return f"<｜begin▁of▁sentence｜><｜User｜>{content}<｜Assistant｜></think>"


def step3_vl_chat_template(content: str) -> str:
    return (
        "<｜begin▁of▁sentence｜> You are a helpful assistant.<|BOT|>user\n "
        f"<im_patch>{content} <|EOT|><|BOT|>assistant\n"
    )


def gemma3_chat_template(content: str) -> str:
    return f"<bos><start_of_turn>user\n{content}<end_of_turn>\n<start_of_turn>model\n"


def deepseek_vl2_chat_template(content: str) -> str:
    return f"<|User|>: {content}\n\n<|Assistant|>:"


def ernie45_vl_chat_template(content: str) -> str:
    return (
        f"<|begin_of_sentence|>User: {content}"
        "Picture 1:<|IMAGE_START|><|image@placeholder|><|IMAGE_END|>\n"
        "Assistant: <think></think>"
    )


def minicpmv_25_chat_template(content: str) -> str:
    """Llama3-style chat template used by MiniCPM-V 2.5."""
    return (
        f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
        f"{content}"
        f"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def minicpmv_chat_template(content: str) -> str:
    """ChatML template used by MiniCPM-V 2.6 / 4.0 / 4.5."""
    return f"<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n"


def nemotron_vl_chat_template(content: str) -> str:
    return (
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
        f"{content}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def lfm3_vl_chat_template(content: str) -> str:
    """ChatML template used by LFM3-VL."""
    return (
        f"<|startoftext|><|im_start|>user\n{content}<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )


def _granite4_vision_dummy_hf_overrides(hf_config):
    """Shrink Granite 4 Vision while keeping valid deepstack/spatial maps."""
    hf_config = dummy_hf_overrides(
        hf_config,
        model_arch="Granite4VisionForConditionalGeneration",
        num_hidden_layers=8,
    )
    if hasattr(hf_config, "vision_config"):
        hf_config.vision_config.update({"num_layers": 4, "num_hidden_layers": 4})
    hf_config.deepstack_layer_map = [[-4, 0], [-3, 1], [-2, 2], [-1, 3]]
    hf_config.spatial_target_layers = [4, 5, 6, 7]
    return hf_config


def _lfm3_vl_dummy_hf_overrides(hf_config):
    """Shrink LFM3-VL for dummy tests while keeping conv and attention layers."""
    # `dummy_hf_overrides` sets num_hidden_layers=1 and slices vision
    # layer_types[:1] (`["conv"]`), so restore both conv and full_attention.
    hf_config = dummy_hf_overrides(
        hf_config,
        model_arch="Lfm3VlForConditionalGeneration",
        num_hidden_layers=3,
    )
    if hasattr(hf_config, "vision_config"):
        hf_config.vision_config.update(
            {
                "num_layers": 2,
                "num_hidden_layers": 2,
                "layer_types": ["conv", "full_attention"],
            }
        )
    return hf_config


def _phi4siglip_dummy_hf_overrides(hf_config):
    """Shrink Phi4ForCausalLMV while keeping at least one vision encoder layer."""
    # Phi4ForCausalLMV slices vision layers with layer_idx=-2 (leaving
    # num_hidden_layers - 1 layers), so keep num_hidden_layers=2 in vision_config.
    hf_config = dummy_hf_overrides(
        hf_config,
        model_arch="Phi4ForCausalLMV",
    )
    if hasattr(hf_config, "vision_config"):
        hf_config.vision_config.update(
            {
                "num_layers": 2,
                "num_hidden_layers": 2,
            }
        )
    return hf_config


def _llava_next_dummy_hf_overrides(hf_config):
    """Shrink LLaVA-NeXT while keeping at least one vision encoder layer."""
    # LLaVA-NeXT selects vision_feature_layer=-2 (leaving num_hidden_layers - 1
    # layers), so keep num_hidden_layers=2 in vision_config.
    hf_config = dummy_hf_overrides(
        hf_config,
        model_arch="LlavaNextForConditionalGeneration",
    )
    if hasattr(hf_config, "vision_config"):
        hf_config.vision_config.update(
            {
                "num_layers": 2,
                "num_hidden_layers": 2,
            }
        )
    return hf_config


MODEL_CONFIGS: dict[str, VitCudagraphTestConfig] = {
    "pixtral": VitCudagraphTestConfig(
        model="mistralai/Ministral-3-3B-Instruct-2512",
        modalities=["image"],
        image_prompt="What is in this image?",
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [1024, 4096],
        },
        vllm_runner_kwargs={
            "load_format": "dummy",
            "tokenizer_mode": "mistral",
            "config_format": "mistral",
        },
        mistral_chat_prompt=True,
        marks=[pytest.mark.core_model],
    ),
    "mistral3": VitCudagraphTestConfig(
        model="mistralai/Mistral-Small-3.1-24B-Instruct-2503",
        modalities=["image"],
        image_prompt="<s>[INST][IMG]What is in this image?[/INST]",
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [1024, 4096],
        },
        vllm_runner_kwargs={
            "load_format": "dummy",
            # The repo also ships a Mistral-format config, which resolves to
            # PixtralForConditionalGeneration.
            "config_format": "hf",
            "tokenizer_mode": "hf",
            "hf_overrides": partial(
                dummy_hf_overrides,
                model_arch="Mistral3ForConditionalGeneration",
            ),
        },
        marks=[pytest.mark.core_model],
    ),
    "gemma3": VitCudagraphTestConfig(
        model="google/gemma-3-4b-it",
        modalities=["image"],
        image_prompt=gemma3_chat_template("<start_of_image>What is in this image?"),
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [512],
        },
        dtype="bfloat16",
        max_model_len=4096,
    ),
    "llama4": VitCudagraphTestConfig(
        model="meta-llama/Llama-4-Scout-17B-16E-Instruct",
        modalities=["image"],
        image_prompt=(
            "<|begin_of_text|><|header_start|>user<|header_end|>\n\n"
            "<|image|>What is in this image?<|eot|>"
            "<|header_start|>assistant<|header_end|>\n\n"
        ),
        max_model_len=4096,
        max_tokens=32,
        max_num_seqs=2,
        vllm_runner_kwargs={
            "load_format": "dummy",
            "hf_overrides": partial(
                dummy_hf_overrides,
                model_arch="Llama4ForConditionalGeneration",
            ),
        },
        marks=[pytest.mark.core_model],
    ),
    "qwen2_vl": VitCudagraphTestConfig(
        model="Qwen/Qwen2-VL-2B-Instruct",
        image_prompt=qwen_vl_chat_template(
            "<|vision_start|><|image_pad|><|vision_end|>What is in this image?"
        ),
        video_prompt=qwen_vl_chat_template(
            "<|vision_start|><|video_pad|><|vision_end|>"
            "Describe this video in one sentence."
        ),
        needs_video_metadata=False,
        # Captured as one row, 5120 tokens would exceed the rotary table.
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [2048, 5120],
        },
        marks=[pytest.mark.core_model],
    ),
    "qwen2_5_vl": VitCudagraphTestConfig(
        model="Qwen/Qwen2.5-VL-3B-Instruct",
        image_prompt=qwen_vl_chat_template(
            "<|vision_start|><|image_pad|><|vision_end|>What is in this image?"
        ),
        video_prompt=qwen_vl_chat_template(
            "<|vision_start|><|video_pad|><|vision_end|>"
            "Describe this video in one sentence."
        ),
        needs_video_metadata=True,
        marks=[pytest.mark.core_model],
    ),
    "kimi_vl": VitCudagraphTestConfig(
        model="moonshotai/Kimi-VL-A3B-Instruct",
        modalities=["image"],
        image_prompt=kimi_vl_chat_template(
            "<|media_start|>image<|media_content|><|media_pad|><|media_end|>"
            "What is in this image?"
        ),
        needs_video_metadata=False,
        # Single bucket sized to cover the test images' output tokens.
        # The default auto-inferred range fans out into multiple power-of-2
        # buckets, each holding a full ViT capture pool.
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [1024],
        },
        # Shrink to 1 text + 1 vision layer with random weights so the
        # test runs on any CI GPU (incl. L4) and skips the multi-GiB
        # weight download. The test only validates that encoder CG
        # capture/replay functions correctly, not output quality.
        vllm_runner_kwargs={
            "trust_remote_code": True,
            "load_format": "dummy",
            "hf_overrides": partial(
                dummy_hf_overrides,
                model_arch="KimiVLForConditionalGeneration",
            ),
        },
        marks=[pytest.mark.core_model],
    ),
    "kimi_k3": VitCudagraphTestConfig(
        model="moonshotai/Kimi-K3",
        modalities=["image"],
        image_prompt="<|kimi_image_placeholder|>What is in this image?",
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [512],
        },
        # 1 text + 1 vision layer with random weights, as for kimi_vl.
        vllm_runner_kwargs={
            "trust_remote_code": True,
            "enable_chunked_prefill": True,
            "load_format": "dummy",
            "hf_overrides": partial(
                dummy_hf_overrides,
                model_arch="KimiK3ForConditionalGeneration",
            ),
        },
        marks=[pytest.mark.core_model],
    ),
    "minimax_m3": VitCudagraphTestConfig(
        model="MiniMaxAI/MiniMax-M3",
        modalities=["image"],
        image_prompt=("]~b]user\n]<]image[>[What is in this image?[e~[\n]~b]ai\n"),
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [512],
        },
        vllm_runner_kwargs={
            "trust_remote_code": True,
            "load_format": "dummy",
            "hf_overrides": partial(
                dummy_hf_overrides,
                model_arch="MiniMaxM3SparseForConditionalGeneration",
            ),
            "mm_processor_kwargs": {"max_long_side_pixel": 336},
        },
        marks=[pytest.mark.core_model],
    ),
    "qwen3_vl": VitCudagraphTestConfig(
        model="Qwen/Qwen3-VL-2B-Instruct",
        image_prompt=qwen_vl_chat_template(
            "<|vision_start|><|image_pad|><|vision_end|>What is in this image?"
        ),
        video_prompt=qwen_vl_chat_template(
            "<|vision_start|><|video_pad|><|vision_end|>"
            "Describe this video in one sentence."
        ),
        needs_video_metadata=True,
        marks=[pytest.mark.core_model],
    ),
    "qwen3_5": VitCudagraphTestConfig(
        model="Qwen/Qwen3.5-0.8B",
        image_prompt=qwen_vl_chat_template(
            "<|vision_start|><|image_pad|><|vision_end|>What is in this image?"
        ),
        video_prompt=qwen_vl_chat_template(
            "<|vision_start|><|video_pad|><|vision_end|>"
            "Describe this video in one sentence."
        ),
        needs_video_metadata=True,
        vllm_runner_kwargs={"enable_chunked_prefill": True},
        marks=[pytest.mark.core_model],
    ),
    "internvl": VitCudagraphTestConfig(
        model="OpenGVLab/InternVL3-1B",
        num_video_frames=8,
        image_prompt=internvl_chat_template("<image>\nWhat is in this image?"),
        video_prompt=internvl_chat_template(
            "<video>\nDescribe this video in one sentence."
        ),
        needs_video_metadata=False,
        vllm_runner_kwargs={"trust_remote_code": True},
        marks=[pytest.mark.core_model],
    ),
    "interns1": VitCudagraphTestConfig(
        model="internlm/Intern-S1-mini",
        num_video_frames=8,
        image_prompt=internvl_chat_template("<IMG_CONTEXT>\nWhat is in this image?"),
        video_prompt=internvl_chat_template(
            "<video>\nDescribe this video in one sentence."
        ),
        needs_video_metadata=False,
        marks=[pytest.mark.core_model],
        vllm_runner_kwargs={
            "trust_remote_code": True,
            "load_format": "dummy",
            "hf_overrides": partial(
                dummy_hf_overrides,
                model_arch="InternS1ForConditionalGeneration",
            ),
        },
    ),
    "llava_onevision": VitCudagraphTestConfig(
        model="llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
        image_prompt=(
            "<|im_start|>user\n<image>\nWhat is in this image?"
            "<|im_end|>\n<|im_start|>assistant\n"
        ),
        video_prompt=(
            "<|im_start|>user\n<video>\nDescribe this video in one sentence."
            "<|im_end|>\n<|im_start|>assistant\n"
        ),
        num_video_frames=4,
        needs_video_metadata=False,
        max_model_len=16384,
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [8192],
            "encoder_cudagraph_max_frames_per_batch": 4,
        },
        marks=[pytest.mark.core_model],
    ),
    "command_a_vision": VitCudagraphTestConfig(
        model="CohereLabs/command-a-vision-07-2025",
        modalities=["image"],
        image_prompt=(
            "<|START_OF_TURN_TOKEN|><|USER_TOKEN|><|IMG_PATCH|>"
            "What is in this image?<|END_OF_TURN_TOKEN|>"
            "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>"
        ),
        max_model_len=4096,
        # Up to 12 crop tiles + 1 thumbnail = 13 patches * 256 tokens/patch.
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [3328],
            "encoder_cudagraph_max_vision_items_per_batch": 2,
        },
        vllm_runner_kwargs={
            "load_format": "dummy",
            "hf_overrides": partial(
                dummy_hf_overrides,
                model_arch="Cohere2VisionForConditionalGeneration",
            ),
        },
        marks=[pytest.mark.core_model],
    ),
    "granite4_vision": VitCudagraphTestConfig(
        model="ibm-granite/granite-vision-4.1-4b",
        modalities=["image"],
        image_prompt="<|user|>\n<image>\nWhat is in this image?\n<|assistant|>\n",
        max_model_len=4096,
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [3168],
            "encoder_cudagraph_max_vision_items_per_batch": 2,
        },
        vllm_runner_kwargs={
            "load_format": "dummy",
            "hf_overrides": _granite4_vision_dummy_hf_overrides,
        },
        marks=[pytest.mark.core_model],
    ),
    "nemotron_vl": VitCudagraphTestConfig(
        model="nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1",
        modalities=["image"],
        image_prompt=nemotron_vl_chat_template("<image>\nWhat is in this image?"),
        # 13 tiles of 256 tokens: the largest tiling of one image.
        compilation_config_overrides={"encoder_cudagraph_token_budgets": [3328]},
        vllm_runner_kwargs={
            "load_format": "dummy",
            "trust_remote_code": True,
            "hf_overrides": partial(
                dummy_hf_overrides, model_arch="Llama_Nemotron_Nano_VL"
            ),
            "gpu_memory_utilization": 0.80,
        },
        marks=[pytest.mark.core_model],
    ),
    "idefics3": VitCudagraphTestConfig(
        model="HuggingFaceTB/SmolVLM-256M-Instruct",
        modalities=["image"],
        image_prompt=(
            "<|begin_of_text|>User:<image>What is in this image?"
            "<end_of_utterance>\nAssistant:"
        ),
        max_model_len=4096,
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [4096],
        },
        vllm_runner_kwargs={"gpu_memory_utilization": 0.80},
        marks=[pytest.mark.core_model],
    ),
    "deepseek_v41": VitCudagraphTestConfig(
        model="deepseek-ai/DeepSeek-V4.1-Flash",
        modalities=["image"],
        image_prompt=deepseek_v41_chat_template(
            "<｜deepseek_image｜>\n\nWhat is in this image?"
        ),
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [1024],
        },
        vllm_runner_kwargs={
            "load_format": "dummy",
            "attention_backend": (
                "ROCM_FLASHMLA_SPARSE_DSV41"
                if current_platform.is_rocm()
                else "FLASHMLA_SPARSE_DSV41"
            ),
            "hf_overrides": partial(
                dummy_hf_overrides,
                model_arch="DeepseekV41ForCausalLM",
                exist_overrides={"vision_n_layers": 1},
            ),
        },
    ),
    "step3_vl": VitCudagraphTestConfig(
        model="stepfun-ai/Step3-VL-10B",
        modalities=["image"],
        image_prompt=step3_vl_chat_template("What is in this image?"),
        # Single bucket sized to cover the largest test image's output
        # tokens (1152 > 1141 for cherry_blossom). The default auto-
        # inferred range fans out into multiple power-of-2 buckets, each
        # holding a full ViT capture pool.
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [1152],
        },
        # Shrink to 1 text + 1 vision layer with random weights so the
        # test runs on any CI GPU (incl. L4) and skips the 20 GiB weight
        # download. The test only validates that encoder CG capture/
        # replay functions correctly, not output quality.
        vllm_runner_kwargs={
            "trust_remote_code": True,
            "load_format": "dummy",
            "hf_overrides": partial(
                dummy_hf_overrides,
                model_arch="StepVLForConditionalGeneration",
            ),
        },
    ),
    "ernie45_vl": VitCudagraphTestConfig(
        model="baidu/ERNIE-4.5-VL-28B-A3B-PT",
        # Image only: Ernie's resampler applies a temporal conv for video
        # that changes the output token count, so video uses the eager path.
        modalities=["image"],
        image_prompt=ernie45_vl_chat_template("What is in this image?"),
        # Ernie4_5_VLMoeModel is deliberately not torch-compiled, since its
        # split of text and vision experts breaks compilation, so piecewise
        # cudagraphs have nothing to partition. Only the encoder graphs this
        # test covers are captured.
        compilation_config_overrides={
            "cudagraph_mode": 2,
        },
        # Shrink to 1 text + 1 vision layer with random weights so the test
        # runs on any CI GPU and skips the ~56 GiB weight download. The test
        # only validates encoder CG capture/replay, not output quality.
        vllm_runner_kwargs={
            "load_format": "dummy",
            "trust_remote_code": True,
            "revision": "refs/pr/17",
            "hf_overrides": partial(
                dummy_hf_overrides,
                model_arch="Ernie4_5_VLMoeForConditionalGeneration",
            ),
        },
    ),
    "glm4_1v": VitCudagraphTestConfig(
        model="zai-org/GLM-4.1V-9B-Thinking",
        image_prompt=(
            "[gMASK]<sop><|system|>\nYou are a helpful assistant.<|user|>\n"
            "<|begin_of_image|><|image|><|end_of_image|>"
            "What is in this image?<|assistant|>assistant\n"
        ),
        video_prompt=(
            "[gMASK]<sop><|system|>\nYou are a helpful assistant.<|user|>\n"
            "<|begin_of_video|><|video|><|end_of_video|>"
            "Describe this video in one sentence<|assistant|>assistant\n"
        ),
        needs_video_metadata=True,
        marks=[pytest.mark.core_model],
        vllm_runner_kwargs={
            "load_format": "dummy",
            "hf_overrides": partial(
                dummy_hf_overrides,
                model_arch="Glm4vForConditionalGeneration",
            ),
        },
    ),
    "deepseek_ocr": VitCudagraphTestConfig(
        model="deepseek-ai/DeepSeek-OCR",
        modalities=["image"],
        image_prompt="<image>\nWhat is in this image?",
        marks=[pytest.mark.core_model],
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [272],
            "mode": 0,
            "cudagraph_mode": 2,
        },
        vllm_runner_kwargs={
            "load_format": "dummy",
            "hf_overrides": partial(
                dummy_hf_overrides,
                model_arch="DeepseekOCRForCausalLM",
            ),
        },
        skip=True,  # TODO: Re-enable this once OOM issues are resolved on CI.
    ),
    "deepseek_ocr2": VitCudagraphTestConfig(
        model=os.environ.get("DEEPSEEK_OCR2_TEST_MODEL", "deepseek-ai/DeepSeek-OCR-2"),
        modalities=["image"],
        image_prompt="<image>\nFree OCR.",
        marks=[pytest.mark.core_model],
        max_model_len=2048,
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [288],
            "mode": 0,
            "cudagraph_mode": 0,
        },
        vllm_runner_kwargs={
            "load_format": "dummy",
            "gpu_memory_utilization": 0.7,
        },
    ),
    "deepseek_vl2": VitCudagraphTestConfig(
        model="deepseek-ai/deepseek-vl2-tiny",
        modalities=["image"],
        image_prompt=deepseek_vl2_chat_template("<image>\nWhat is in this image?"),
        vllm_runner_kwargs={
            "hf_overrides": {"architectures": ["DeepseekVLV2ForCausalLM"]},
        },
        marks=[pytest.mark.core_model],
    ),
    "dots_ocr": VitCudagraphTestConfig(
        model="rednote-hilab/dots.ocr",
        modalities=["image"],
        image_prompt=(
            "<|user|><|img|><|imgpad|><|endofimg|>"
            "What is in this image?<|endofuser|><|assistant|>"
        ),
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [4096],
        },
        vllm_runner_kwargs={"trust_remote_code": True},
        marks=[pytest.mark.core_model],
    ),
    "gemma4": VitCudagraphTestConfig(
        model="google/gemma-4-E2B-it",
        image_prompt=(
            "<bos><start_of_turn>user\n<|image|>\nWhat is in this image?<end_of_turn>\n"
            "<start_of_turn>model\n"
        ),
        video_prompt=(
            "<bos><start_of_turn>user\n<|video|>\nDescribe this video in one sentence."
            "<end_of_turn>\n<start_of_turn>model\n"
        ),
        # The 16-frame test video produces 1056 vision tokens. Capture only
        # the smallest supported bucket that covers it instead of all default
        # buckets through max_model_len, which adds unrelated memory pressure.
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [1120],
        },
        needs_video_metadata=True,
        marks=[pytest.mark.core_model],
    ),
    "minicpmv_25": VitCudagraphTestConfig(
        model="openbmb/MiniCPM-Llama3-V-2_5",
        modalities=["image"],
        image_prompt=minicpmv_25_chat_template(
            "(<image>./</image>)\nWhat is in this image?"
        ),
        # CI runs on 35GB MIG slices: every budget captures one graph per
        # patch-grid bucket, so the default budgets through max_model_len
        # OOM there. A small budget set covers the test images (each item
        # is at most (max_slice_num + 1) * query_num = 640 tokens).
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [64, 1024],
        },
        vllm_runner_kwargs={"trust_remote_code": True},
        marks=[pytest.mark.core_model],
    ),
    "minicpmv_26": VitCudagraphTestConfig(
        model="openbmb/MiniCPM-V-2_6",
        image_prompt=minicpmv_chat_template(
            "(<image>./</image>)\nWhat is in this image?"
        ),
        video_prompt=minicpmv_chat_template(
            "(<video>./</video>)\nDescribe this video in one sentence."
        ),
        max_model_len=2048,
        # Fewer frames keep the video item within the 1024 budget.
        num_video_frames=4,
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [64, 1024],
            "encoder_cudagraph_max_frames_per_batch": 4,
        },
        vllm_runner_kwargs={"trust_remote_code": True},
        marks=[pytest.mark.core_model],
    ),
    "minicpmv_40": VitCudagraphTestConfig(
        model="openbmb/MiniCPM-V-4",
        image_prompt=minicpmv_chat_template(
            "(<image>./</image>)\nWhat is in this image?"
        ),
        video_prompt=minicpmv_chat_template(
            "(<video>./</video>)\nDescribe this video in one sentence."
        ),
        max_model_len=2048,
        num_video_frames=4,
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [64, 1024],
            "encoder_cudagraph_max_frames_per_batch": 4,
        },
        vllm_runner_kwargs={"trust_remote_code": True},
        marks=[pytest.mark.core_model],
    ),
    "lfm3_vl": VitCudagraphTestConfig(
        model="LiquidAI/LFM3-VL-2B",
        image_prompt=lfm3_vl_chat_template(
            "<|vision_start|><|image|><|vision_end|>What is in this image?"
        ),
        video_prompt=lfm3_vl_chat_template(
            "<|vision_start|><|video|><|vision_end|>"
            "Describe this video in one sentence."
        ),
        needs_video_metadata=True,
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [1152, 2048],
        },
        vllm_runner_kwargs={
            "load_format": "dummy",
            "hf_overrides": _lfm3_vl_dummy_hf_overrides,
            "enable_chunked_prefill": True,
            "gpu_memory_utilization": 0.80,
        },
        marks=[pytest.mark.core_model],
    ),
    "phi4siglip": VitCudagraphTestConfig(
        model="microsoft/Phi-4-reasoning-vision-15B",
        modalities=["image"],
        image_prompt=(
            "<|user|>\n<image>\nWhat is in this image?<|end|>\n<|assistant|>\n"
        ),
        max_model_len=8192,
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [3600, 7200],
            "encoder_cudagraph_max_vision_items_per_batch": 2,
        },
        vllm_runner_kwargs={
            "trust_remote_code": True,
            "revision": "refs/pr/8",
            "load_format": "dummy",
            "hf_overrides": _phi4siglip_dummy_hf_overrides,
        },
        marks=[pytest.mark.core_model],
    ),
    "isaac": VitCudagraphTestConfig(
        model="PerceptronAI/Isaac-0.2-2B-Preview",
        modalities=["image"],
        image_prompt=qwen_vl_chat_template("<image>What is in this image?"),
        max_model_len=4096,
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [256, 1536],
            "encoder_cudagraph_max_vision_items_per_batch": 2,
        },
        vllm_runner_kwargs={
            "load_format": "dummy",
            "hf_overrides": partial(
                dummy_hf_overrides,
                model_arch="IsaacForConditionalGeneration",
            ),
        },
        marks=[pytest.mark.core_model],
    ),
    "molmo2": VitCudagraphTestConfig(
        model="allenai/Molmo2-4B",
        # Image only: video falls back to the eager path.
        modalities=["image"],
        image_prompt="<|image|>What is in this image?",
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [1536],
        },
        vllm_runner_kwargs={
            "trust_remote_code": True,
            "load_format": "dummy",
            "hf_overrides": partial(
                dummy_hf_overrides,
                model_arch="Molmo2ForConditionalGeneration",
            ),
        },
        marks=[pytest.mark.core_model],
    ),
    "paddleocr_vl": VitCudagraphTestConfig(
        model="PaddlePaddle/PaddleOCR-VL",
        modalities=["image"],
        image_prompt=(
            "USER: <|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>"
            "What is in this image?\nASSISTANT:"
        ),
        max_model_len=8192,
        # Single bucket above the largest test image to limit capture count.
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [4096],
        },
        vllm_runner_kwargs={
            "load_format": "dummy",
            "hf_overrides": partial(
                dummy_hf_overrides,
                model_arch="PaddleOCRVLForConditionalGeneration",
            ),
        },
        marks=[pytest.mark.core_model],
    ),
    "llava_next": VitCudagraphTestConfig(
        model="llava-hf/llava-v1.6-mistral-7b-hf",
        modalities=["image"],
        image_prompt="[INST] <image>\nWhat is in this image? [/INST]",
        max_model_len=4096,
        compilation_config_overrides={
            "encoder_cudagraph_token_budgets": [2880],
            "encoder_cudagraph_max_vision_items_per_batch": 2,
        },
        vllm_runner_kwargs={
            "load_format": "dummy",
            "hf_overrides": _llava_next_dummy_hf_overrides,
        },
        marks=[pytest.mark.core_model],
    ),
}


def get_compilation_config(config: VitCudagraphTestConfig):
    return {
        "cudagraph_mm_encoder": True,
        "encoder_cudagraph_max_vision_items_per_batch": 1,
        "encoder_cudagraph_max_frames_per_batch": 16,
        **config.compilation_config_overrides,
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_id", params_with_marks(MODEL_CONFIGS))
@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="Skip if not cuda, rocm or xpu",
)
def test_vit_cudagraph_image(model_id, vllm_runner, image_assets):
    config = MODEL_CONFIGS[model_id]

    if config.skip:
        pytest.skip(f"{model_id} is marked to be skipped.")

    if "image" not in config.modalities:
        pytest.skip(f"{model_id} does not support the image modality.")

    images = [[asset.pil_image] for asset in image_assets]

    with vllm_runner(
        config.model,
        dtype=config.dtype,
        max_model_len=config.max_model_len,
        max_num_seqs=config.max_num_seqs,
        limit_mm_per_prompt={"image": 1},
        compilation_config=get_compilation_config(config),
        **config.vllm_runner_kwargs,
    ) as vllm_model:
        if config.mistral_chat_prompt:
            assert config.image_prompt is not None
            tokenizer = vllm_model.llm.get_tokenizer()
            assert isinstance(tokenizer, MistralTokenizer)
            image_prompts = [
                tokenizer.mistral.encode_chat_completion(
                    ChatCompletionRequest(
                        messages=[
                            UserMessage(
                                content=[
                                    ImageChunk(image=asset.pil_image),
                                    TextChunk(text=config.image_prompt),
                                ]
                            ),
                            # Dummy weights tend to repeat the last prompt token;
                            # end on text rather than the [/INST] control token
                            # so the output does not detokenize to "".
                            AssistantMessage(content="The image shows", prefix=True),
                        ]
                    )
                ).tokens
                for asset in image_assets
            ]
        else:
            image_prompts = IMAGE_ASSETS.prompts(
                {
                    "stop_sign": config.image_prompt,  # type: ignore[typeddict-item]
                    "cherry_blossom": config.image_prompt,  # type: ignore[typeddict-item]
                }
            )
        outputs = vllm_model.generate_greedy(
            image_prompts, config.max_tokens, images=images
        )

        # Basic validation that we got a response
        assert len(outputs) == 2
        output_ids, output_text = outputs[0]

        # Ensure we got some output
        assert len(output_ids) > 0
        assert len(output_text) > 0

        # Ensure the output is a string
        assert isinstance(output_text, str)


@pytest.mark.parametrize("model_id", params_with_marks(MODEL_CONFIGS))
@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="Skip if not cuda, rocm or xpu",
)
def test_vit_cudagraph_video(model_id, vllm_runner, video_assets):
    config = MODEL_CONFIGS[model_id]

    if config.skip:
        pytest.skip(f"{model_id} is marked to be skipped.")

    if "video" not in config.modalities:
        pytest.skip(f"{model_id} does not support the video modality")

    video_prompts = VIDEO_ASSETS.prompts(
        {
            "baby_reading": config.video_prompt,  # type: ignore[typeddict-item]
        }
    )
    sampled_vids: list
    if config.needs_video_metadata:
        sampled_vids = [
            sample_frames_with_video_metadata(
                (asset.np_ndarrays, asset.metadata), config.num_video_frames
            )
            for asset in video_assets
        ]
    else:
        sampled_vids = [
            sample_frames_from_video(asset.np_ndarrays, config.num_video_frames)
            for asset in video_assets
        ]
    videos = [sampled_vids[0]]

    with vllm_runner(
        config.model,
        dtype=config.dtype,
        max_model_len=config.max_model_len,
        max_num_seqs=config.max_num_seqs,
        limit_mm_per_prompt={"video": 1},
        compilation_config=get_compilation_config(config),
        **config.vllm_runner_kwargs,
    ) as vllm_model:
        outputs = vllm_model.generate_greedy(
            video_prompts, config.max_tokens, videos=videos
        )

        # Basic validation that we got a response
        assert len(outputs) == 1
        output_ids, output_text = outputs[0]

        # Ensure we got some output
        assert len(output_ids) > 0
        assert len(output_text) > 0

        # Ensure the output is a string
        assert isinstance(output_text, str)


def _check_eonly_encoder_outputs(worker, batches):
    """Compare real E-only replay with eager, retaining outputs across replay."""
    import torch

    from vllm.v1.worker.mm_encoder_model_runner import MMEncoderModelRunner

    runner = worker.model_runner
    assert isinstance(runner, MMEncoderModelRunner)
    manager = runner.model_state.encoder_runner.cudagraph_manager
    assert manager is not None and manager.is_captured()
    retained: list[tuple[torch.Tensor, torch.Tensor]] = []
    max_error = 0.0
    stats = []
    with torch.inference_mode():
        for batch in batches:
            kwargs = {key: value.to(runner.device) for key, value in batch.items()}
            actual = manager.execute(kwargs)
            expected = runner.model.embed_multimodal(**kwargs)
            assert len(actual) == len(expected)
            for output, reference in zip(actual, expected):
                assert torch.isfinite(output).all()
                # Two BF16 ulps at unit scale, fixed before model validation.
                torch.testing.assert_close(output, reference, rtol=0.016, atol=0.016)
                max_error = max(max_error, (output - reference).abs().max().item())
            for output, snapshot in retained:
                torch.testing.assert_close(output, snapshot, rtol=0, atol=0)
            retained.extend((output, output.clone()) for output in actual)
            stats.append(manager.get_cumulative_stats())
    assert stats[0]["graph_hits"] > 0
    assert stats[1]["graph_hits"] > stats[0]["graph_hits"]
    assert stats[2]["graph_misses"] > stats[1]["graph_misses"]
    assert stats[3]["graph_hits"] > stats[2]["graph_hits"]
    assert stats[4]["graph_hits"] > stats[3]["graph_hits"]
    assert stats[5]["graph_hits"] > stats[4]["graph_hits"]
    assert stats[6]["graph_hits"] > stats[5]["graph_hits"]
    return {"max_abs_error": max_error, "stats": stats}


def _check_deepseek_ocr2_encoder_outputs(worker, batches):
    import torch

    from vllm.v1.worker.mm_encoder_model_runner import MMEncoderModelRunner

    runner = worker.model_runner
    assert isinstance(runner, MMEncoderModelRunner)
    manager = runner.model_state.encoder_runner.cudagraph_manager
    assert manager is not None and manager.is_captured()
    assert manager.path_token_budgets == {
        "global": [256],
        "local": [0, 144, 288],
    }

    pixel_dtype = runner.model.input_norm.input_dtype or runner.dtype
    hits = [manager.get_cumulative_stats()["graph_hits"]]
    with torch.inference_mode():
        for batch in batches:
            kwargs = {
                key: value.to(
                    device=runner.device,
                    dtype=pixel_dtype
                    if key in ("pixel_values", "images_crop")
                    else value.dtype,
                )
                for key, value in batch.items()
            }
            actual = manager.execute(kwargs)
            reference = runner.model.embed_multimodal(**kwargs)
            assert len(actual) == len(reference) == 1
            assert actual[0].shape == reference[0].shape
            torch.testing.assert_close(actual[0], reference[0], rtol=0.016, atol=0.016)
            hits.append(manager.get_cumulative_stats()["graph_hits"])

    assert [b - a for a, b in zip(hits[:-1], hits[1:])] == [1, 2, 1, 2]


@pytest.mark.core_model
@pytest.mark.skipif(
    not (current_platform.is_cuda() or current_platform.is_xpu()),
    reason="Requires CUDA or XPU graphs",
)
def test_deepseek_ocr2_encoder_cudagraph_paths(vllm_runner, monkeypatch):
    """Match eager embeddings for untiled, tiled, and local-fallback images."""
    from PIL import Image
    from transformers import AutoTokenizer

    from vllm.transformers_utils.processors.deepseek_ocr import DeepseekOCRProcessor

    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    model_name = os.environ.get(
        "DEEPSEEK_OCR2_TEST_MODEL", "deepseek-ai/DeepSeek-OCR-2"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    processor = DeepseekOCRProcessor(
        tokenizer=tokenizer, image_size=768, base_size=1024, strategy="v2"
    )
    sizes = [(600, 600), (1200, 600), (1200, 1200), (1200, 600)]
    batches = []
    for i, size in enumerate(sizes):
        image = Image.new("RGB", size, color=(20 + i * 40, 80, 160))
        processed = processor(
            prompt="<image>\nFree OCR.",
            images=[image],
            do_rescale=False,
            do_normalize=False,
        )
        batches.append(
            {
                key: processed[key]
                for key in ("pixel_values", "images_crop", "images_spatial_crop")
            }
        )
    batches[1]["images_crop"].zero_()

    with vllm_runner(
        model_name,
        mm_encoder_only=True,
        dtype="bfloat16",
        max_model_len=4096,
        max_num_seqs=1,
        limit_mm_per_prompt={"image": 1},
        compilation_config={
            "cudagraph_mode": "NONE",
            "cudagraph_mm_encoder": True,
            "encoder_cudagraph_token_budgets": [288],
            "encoder_cudagraph_max_vision_items_per_batch": 1,
        },
    ) as model:
        model.llm.collective_rpc(
            partial(_check_deepseek_ocr2_encoder_outputs, batches=batches)
        )


def _check_interns1_encoder_outputs(worker, batches):
    """Compare graph replay with eager on the same random tiles."""
    import torch

    from vllm.v1.worker.mm_encoder_model_runner import MMEncoderModelRunner

    runner = worker.model_runner
    assert isinstance(runner, MMEncoderModelRunner)
    manager = runner.model_state.encoder_runner.cudagraph_manager
    assert manager is not None and manager.is_captured()
    # Each tile or video frame is 256 tokens, so the budgets are whole tiles.
    assert manager.path_token_budgets == {"default": [256, 512, 768, 1024]}

    with torch.inference_mode():
        for modality, tiles, (new_hits, new_misses) in batches:
            gen = torch.Generator().manual_seed(len(tiles) * 100 + sum(tiles))
            # The input norm takes raw 8-bit pixels.
            pixels = torch.randint(
                0, 256, (sum(tiles), 3, 448, 448), generator=gen, dtype=torch.uint8
            )
            pixels_key = (
                "pixel_values" if modality == "image" else "pixel_values_videos"
            )
            kwargs = {
                pixels_key: pixels.to(device=runner.device),
                f"{modality}_num_patches": torch.tensor(tiles),
                f"{modality}_token_id": torch.tensor(0),
            }
            before = manager.get_cumulative_stats()
            actual = [output.clone() for output in manager.execute(kwargs)]
            after = manager.get_cumulative_stats()
            expected = runner.model.embed_multimodal(**kwargs)
            assert len(actual) == len(expected) == len(tiles)
            for output, reference, num_tiles in zip(actual, expected, tiles):
                assert output.shape == (num_tiles * 256, reference.shape[-1])
                torch.testing.assert_close(output, reference, rtol=0.016, atol=0.016)
            # Hits and misses count items, not replays.
            assert after["graph_hits"] - before["graph_hits"] == new_hits
            assert after["graph_misses"] - before["graph_misses"] == new_misses


@pytest.mark.core_model
@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA graphs")
def test_interns1_encoder_cudagraph_matches_eager(vllm_runner, monkeypatch):
    """Replay equals eager on whole-tile budgets; oversized input runs eager."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    config = MODEL_CONFIGS["interns1"]
    # (modality, tiles per item, expected new (hits, misses))
    batches = [
        ("image", [1], (1, 0)),
        ("image", [3], (1, 0)),
        ("image", [2, 1], (2, 0)),
        ("video", [4], (1, 0)),
        ("image", [5], (0, 1)),
    ]
    with vllm_runner(
        config.model,
        mm_encoder_only=True,
        dtype="bfloat16",
        max_model_len=4096,
        max_num_seqs=1,
        limit_mm_per_prompt={"image": 2, "video": 1},
        compilation_config={
            "cudagraph_mode": "NONE",
            "cudagraph_mm_encoder": True,
            "encoder_cudagraph_token_budgets": [1024],
            "encoder_cudagraph_max_vision_items_per_batch": 2,
            "encoder_cudagraph_max_frames_per_batch": 4,
        },
        **config.vllm_runner_kwargs,
    ) as model:
        model.llm.collective_rpc(
            partial(_check_interns1_encoder_outputs, batches=batches)
        )


@pytest.mark.parametrize(
    "model_id",
    params_with_marks(
        {key: MODEL_CONFIGS[key] for key in ("qwen3_vl", "qwen3_5", "glm4_1v")}
    ),
)
@pytest.mark.skipif(
    not (current_platform.is_cuda() or current_platform.is_xpu()),
    reason="Requires CUDA or XPU graphs",
)
def test_eonly_vit_cudagraph_outputs(
    model_id, vllm_runner, image_assets, video_assets, monkeypatch
):
    """Exercise startup capture, image/video replay, fallback and output ownership."""
    import numpy as np
    from PIL import Image
    from transformers import AutoProcessor

    # collective_rpc below sends a `partial` function, which needs pickle
    # fallback since msgpack can't serialize it.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    config = MODEL_CONFIGS[model_id]
    token_budgets = [64, 256, 2048]
    processor = AutoProcessor.from_pretrained(config.model)
    first, second = [asset.pil_image for asset in image_assets]
    batches = [
        [first.resize((224, 224))],
        [second.resize((448, 224)), first.resize((224, 224))],
        [second.resize((1792, 1792))],
        [second.resize((224, 224))],
        [first.resize((1280, 720))],
        [first.resize((224, 224))],
    ]
    frames = sample_frames_from_video(video_assets[0].np_ndarrays, 2)
    video = np.stack(
        [np.asarray(Image.fromarray(frame).resize((224, 224))) for frame in frames]
    )
    with vllm_runner(
        config.model,
        dtype=config.dtype,
        mm_encoder_only=True,
        enable_prefix_caching=False,
        max_model_len=4096,
        max_num_seqs=2,
        limit_mm_per_prompt={"image": 2, "video": 1},
        compilation_config={
            "cudagraph_mode": "NONE",
            "cudagraph_mm_encoder": True,
            "encoder_cudagraph_token_budgets": token_budgets,
            "encoder_cudagraph_max_vision_items_per_batch": 2,
            "encoder_cudagraph_max_frames_per_batch": 2,
        },
    ) as model:
        mm_config = model.llm.llm_engine.vllm_config.model_config.multimodal_config
        processor_kwargs = mm_config.merge_mm_processor_kwargs({})
        inputs = [
            dict(
                processor.image_processor(
                    images=images, return_tensors="pt", **processor_kwargs
                )
            )
            for images in batches
        ]
        inputs.append(
            dict(
                processor.video_processor(
                    videos=[video],
                    do_sample_frames=False,
                    return_tensors="pt",
                    **processor_kwargs,
                )
            )
        )
        results = model.llm.collective_rpc(
            partial(_check_eonly_encoder_outputs, batches=inputs)
        )
        for result in results:
            assert result["stats"][0]["token_budgets"] == token_budgets
        print(f"E-only {model_id}: {results}")


def _check_nemotron_vl_encoder_outputs(worker, batches):
    """Compare replay with eager per image, retaining outputs across replays."""
    import torch

    from vllm.v1.worker.mm_encoder_model_runner import MMEncoderModelRunner

    runner = worker.model_runner
    assert isinstance(runner, MMEncoderModelRunner)
    manager = runner.model_state.encoder_runner.cudagraph_manager
    assert manager is not None and manager.is_captured()
    # Dummy weights leave C-RADIO's normalization buffers near zero; graphs read
    # them by address, so this affects replay and eager alike.
    conditioner = runner.model.vision_model.input_conditioner
    retained: list[tuple[torch.Tensor, torch.Tensor]] = []
    stats = []
    with torch.inference_mode():
        conditioner.norm_mean.fill_(0.5)
        conditioner.norm_std.fill_(0.25)
        for batch in batches:
            kwargs = {key: value.to(runner.device) for key, value in batch.items()}
            actual = manager.execute(kwargs)
            sizes = [
                n * runner.model.num_image_token
                for n in batch["image_num_patches"].tolist()
            ]
            features = runner.model.extract_feature(kwargs["pixel_values_flat"])
            expected = features.flatten(0, 1).split(sizes)
            assert len(actual) == len(expected)
            for output, reference in zip(actual, expected):
                # Dummy-weight outputs are tiny, so compare at unit scale.
                scale = reference.abs().max()
                assert torch.isfinite(output).all() and scale > 0
                torch.testing.assert_close(
                    output / scale, reference / scale, rtol=0.016, atol=0.016
                )
            for output, snapshot in retained:
                torch.testing.assert_close(output, snapshot, rtol=0, atol=0)
            retained.extend((output, output.clone()) for output in actual)
            stats.append(manager.get_cumulative_stats())
    assert stats[0]["graph_hits"] > 0
    assert stats[1]["graph_hits"] > stats[0]["graph_hits"]
    assert stats[2]["graph_misses"] > stats[1]["graph_misses"]
    assert stats[3]["graph_hits"] > stats[2]["graph_hits"]
    return {"stats": stats}


@pytest.mark.core_model
@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA graphs")
def test_nemotron_vl_eonly_cudagraph_outputs(vllm_runner, image_assets, monkeypatch):
    """Replay matches eager for one tile, mixed tilings and an over-budget batch."""
    from vllm.transformers_utils.processors.nemotron_vl import (
        LlamaNemotronNanoVLImageProcessor,
    )

    # collective_rpc sends a `partial`, which needs pickle fallback.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    config = MODEL_CONFIGS["nemotron_vl"]
    token_budgets = [512, 1536]
    processor = LlamaNemotronNanoVLImageProcessor(
        image_size=512,
        min_dynamic_patch=1,
        max_dynamic_patch=12,
        dynamic_image_size=True,
        use_thumbnail=True,
    )
    first, second = [asset.pil_image for asset in image_assets]
    batches = [
        [first.resize((256, 256))],
        [second.resize((512, 256)), first.resize((256, 256))],
        [second.resize((1024, 768))],
        [second.resize((256, 256))],
    ]
    inputs = [dict(processor(images, return_tensors="pt")) for images in batches]
    assert 256 * inputs[1]["image_num_patches"].sum() <= token_budgets[-1]
    assert 256 * inputs[2]["image_num_patches"].sum() > token_budgets[-1]
    with vllm_runner(
        config.model,
        dtype=config.dtype,
        mm_encoder_only=True,
        enable_prefix_caching=False,
        max_model_len=4096,
        max_num_seqs=2,
        limit_mm_per_prompt={"image": 2},
        compilation_config={
            "cudagraph_mode": "NONE",
            "cudagraph_mm_encoder": True,
            "encoder_cudagraph_token_budgets": token_budgets,
            "encoder_cudagraph_max_vision_items_per_batch": 2,
        },
        **config.vllm_runner_kwargs,
    ) as model:
        results = model.llm.collective_rpc(
            partial(_check_nemotron_vl_encoder_outputs, batches=inputs)
        )
    for result in results:
        assert result["stats"][0]["token_budgets"] == token_budgets


def _check_k3_replay_and_threshold(worker, grids, hits, misses):
    """Run one image batch through the real manager; compare with eager.

    Args:
        grids: grid_thw of each image in the batch.
        hits: expected graph hits for the batch.
        misses: expected eager fallbacks for the batch.

    """
    import torch

    from vllm.utils.torch_utils import set_random_seed

    runner = worker.model_runner
    manager = runner.model_state.encoder_runner.cudagraph_manager
    assert manager is not None and manager.is_captured()
    model = runner.model
    patch = runner.model_config.hf_config.vision_config.patch_size
    set_random_seed(0)
    with torch.inference_mode():
        num_patches = sum(t * h * w for t, h, w in grids)
        kwargs = {
            # The input norm takes raw 8-bit pixels.
            "pixel_values": torch.randint(
                0,
                256,
                (num_patches, 3, patch, patch),
                device=runner.device,
                dtype=torch.uint8,
            ),
            "grid_thws": grids,
        }
        before = manager.get_cumulative_stats()
        actual = torch.cat(manager.execute(kwargs))
        after = manager.get_cumulative_stats()
        assert after["graph_hits"] - before["graph_hits"] == hits
        assert after["graph_misses"] - before["graph_misses"] == misses
        expected = model.encoder_eager_forward(kwargs)
        assert actual.shape == expected.shape
        assert torch.isfinite(actual).all() and expected.abs().max() > 0
        # Two bf16 ulps at the output scale: replay runs padded GEMMs.
        bound = 2 * expected.abs().max().item() * 2**-7
        diff = (actual.float() - expected.float()).abs().max().item()
        assert diff <= bound, f"max abs diff {diff} > {bound}"
    return manager.token_budgets


@pytest.mark.core_model
@pytest.mark.skipif(not current_platform.is_rocm(), reason="AMD Kimi-K3 encoder graphs")
@pytest.mark.parametrize(
    ("grids", "hits", "misses"),
    [
        pytest.param([[1, 16, 16]], 1, 0, id="fills_smallest_budget_64"),
        pytest.param([[1, 28, 28]], 1, 0, id="padded_budget_196"),
        pytest.param([[1, 32, 64]], 1, 0, id="fills_largest_budget_512"),
        pytest.param([[1, 34, 64]], 0, 1, id="above_largest_budget_544"),
        pytest.param([[1, 28, 28]] * 2, 2, 0, id="two_images_share_replay"),
        pytest.param(
            [[1, 28, 28], [1, 34, 64]], 0, 2, id="batch_over_budget_all_eager"
        ),
    ],
)
def test_kimi_k3_vit_cudagraph_replay_and_threshold(
    grids, hits, misses, vllm_runner, monkeypatch
):
    """Replay matches eager; a batch whose total output tokens fit the largest
    budget (512 by default) replays once, and a larger batch runs eagerly."""
    # collective_rpc below sends a `partial` function, which needs pickle
    # fallback since msgpack can't serialize it.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    config = MODEL_CONFIGS["kimi_k3"]
    compilation_config = get_compilation_config(config)
    compilation_config.pop("encoder_cudagraph_token_budgets")
    compilation_config["encoder_cudagraph_max_vision_items_per_batch"] = 2
    with vllm_runner(
        config.model,
        dtype=config.dtype,
        max_model_len=config.max_model_len,
        max_num_seqs=config.max_num_seqs,
        limit_mm_per_prompt={"image": 1},
        compilation_config=compilation_config,
        **config.vllm_runner_kwargs,
    ) as vllm_model:
        results = vllm_model.llm.collective_rpc(
            partial(
                _check_k3_replay_and_threshold,
                grids=grids,
                hits=hits,
                misses=misses,
            )
        )
    for token_budgets in results:
        assert token_budgets[-1] == 512


def _check_dots_ocr_replay_and_threshold(worker, grids, hits, misses):
    """Run one image batch through the real manager; compare with eager.

    Args:
        grids: grid_thw of each image in the batch.
        hits: expected graph hits for the batch.
        misses: expected eager fallbacks for the batch.

    """
    import torch

    from vllm.utils.torch_utils import set_random_seed

    runner = worker.model_runner
    manager = runner.model_state.encoder_runner.cudagraph_manager
    assert manager is not None and manager.is_captured()
    model = runner.model
    vision_config = runner.model_config.hf_config.vision_config
    patch_dim = (
        vision_config.num_channels
        * vision_config.temporal_patch_size
        * vision_config.patch_size**2
    )
    set_random_seed(0)
    with torch.inference_mode():
        num_patches = sum(t * h * w for t, h, w in grids)
        kwargs = {
            "pixel_values": torch.randn(
                num_patches, patch_dim, device=runner.device, dtype=torch.bfloat16
            ),
            "image_grid_thw": grids,
        }
        before = manager.get_cumulative_stats()
        actual = torch.cat(manager.execute(kwargs))
        after = manager.get_cumulative_stats()
        assert after["graph_hits"] - before["graph_hits"] == hits
        assert after["graph_misses"] - before["graph_misses"] == misses
        expected = model.encoder_eager_forward(kwargs)
        assert actual.shape == expected.shape
        assert torch.isfinite(actual).all() and expected.abs().max() > 0
        # Two bf16 ulps at the output scale: replay runs padded GEMMs.
        bound = 2 * expected.abs().max().item() * 2**-7
        diff = (actual.float() - expected.float()).abs().max().item()
        assert diff <= bound, f"max abs diff {diff} > {bound}"
    return manager.token_budgets


@pytest.mark.core_model
@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA graphs")
@pytest.mark.parametrize(
    ("grids", "hits", "misses"),
    [
        pytest.param([[1, 16, 16]], 1, 0, id="fills_smallest_budget_64"),
        pytest.param([[1, 28, 28]], 1, 0, id="padded_budget_196"),
        pytest.param([[1, 64, 64]], 1, 0, id="fills_largest_budget_1024"),
        pytest.param([[1, 66, 64]], 0, 1, id="above_largest_budget_1056"),
        pytest.param([[1, 28, 28]] * 2, 2, 0, id="two_images_share_replay"),
        pytest.param(
            [[1, 28, 28], [1, 66, 64]], 0, 2, id="batch_over_budget_all_eager"
        ),
    ],
)
def test_dots_ocr_vit_cudagraph_replay_and_threshold(
    grids, hits, misses, vllm_runner, monkeypatch
):
    """Replay matches eager, and `encoder_cudagraph_max_token_budget` sets the
    largest captured budget: a batch within it replays once, a larger batch
    runs eagerly."""
    # collective_rpc below sends a `partial` function, which needs pickle
    # fallback since msgpack can't serialize it.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    config = MODEL_CONFIGS["dots_ocr"]
    with vllm_runner(
        config.model,
        dtype=config.dtype,
        max_model_len=config.max_model_len,
        max_num_seqs=config.max_num_seqs,
        limit_mm_per_prompt={"image": 1},
        compilation_config={
            "cudagraph_mm_encoder": True,
            "encoder_cudagraph_max_token_budget": 1024,
            "encoder_cudagraph_max_vision_items_per_batch": 2,
        },
        # 1 text + 1 vision layer with random weights, as for kimi_k3.
        load_format="dummy",
        hf_overrides=partial(dummy_hf_overrides, model_arch="DotsOCRForCausalLM"),
        **config.vllm_runner_kwargs,
    ) as vllm_model:
        results = vllm_model.llm.collective_rpc(
            partial(
                _check_dots_ocr_replay_and_threshold,
                grids=grids,
                hits=hits,
                misses=misses,
            )
        )
    for token_budgets in results:
        assert token_budgets[-1] == 1024


@pytest.mark.core_model
@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="Skip if not cuda, rocm or xpu",
)
def test_lfm3_vl_conv2d_gather_isolates_frames_and_tail_padding(dist_init):
    """Verify `conv_indices` gather kernels match eager and ignore NaN tails."""
    import torch

    from vllm.model_executor.models.lfm3_vl import (
        Lfm3VlVisionConv2d,
        Lfm3VlVisionModel,
        _native_conv2d_gather,
        _triton_conv2d_gather,
    )
    from vllm.transformers_utils.configs.lfm3_vl import Lfm3VlVisionConfig
    from vllm.triton_utils import HAS_TRITON
    from vllm.utils.torch_utils import set_default_torch_dtype

    with torch.inference_mode():
        torch.manual_seed(0)
        device = torch.device(current_platform.device_type, 0)
        cfg = Lfm3VlVisionConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            layer_types=["conv", "full_attention"],
        )
        with set_default_torch_dtype(torch.bfloat16):
            vision = Lfm3VlVisionModel(cfg).to(device).eval()
        conv = vision.layers[0].conv
        assert isinstance(conv, Lfm3VlVisionConv2d)
        for param in conv.parameters():
            param.normal_(std=0.05)

        grid_thw = [[1, 16, 32], [2, 8, 8]]
        frame_shapes = [(h, w) for t, h, w in grid_thw for _ in range(t)]
        n_valid = sum(h * w for h, w in frame_shapes)
        n_buf = n_valid + 128

        x = torch.randn(n_valid, cfg.hidden_size, device=device, dtype=torch.bfloat16)
        eager = conv(x, frame_shapes=frame_shapes)

        conv_indices = vision._build_conv_indices(grid_thw, device=device)
        padded_idx = torch.zeros(
            n_buf, cfg.conv_kernel_size**2, device=device, dtype=torch.int64
        )
        padded_idx[:n_valid].copy_(conv_indices)

        padded_x = torch.full(
            (n_buf, cfg.hidden_size),
            float("nan"),
            device=device,
            dtype=torch.bfloat16,
        )
        padded_x[:n_valid].copy_(x)

        # Exercise both Triton and PyTorch fallback paths directly under NaN tails.
        bcx, _ = conv.in_proj(x)
        b_gate, c_gate, x_in = bcx.chunk(3, dim=-1)
        padded_gated = torch.full(
            (n_buf, b_gate.shape[1]),
            float("nan"),
            device=device,
            dtype=torch.bfloat16,
        )
        padded_gated[:n_valid].copy_(b_gate * x_in)

        native_conv = _native_conv2d_gather(
            padded_gated, conv.spatial_conv.weight, padded_idx
        )
        native_out, _ = conv.out_proj(c_gate * native_conv[:n_valid])
        assert torch.isfinite(native_out).all()
        torch.testing.assert_close(native_out, eager, rtol=1e-3, atol=1e-3)

        if HAS_TRITON:
            triton_conv = _triton_conv2d_gather(
                padded_gated, conv.spatial_conv.weight, padded_idx
            )
            triton_out, _ = conv.out_proj(c_gate * triton_conv[:n_valid])
            assert torch.isfinite(triton_out).all()
            torch.testing.assert_close(triton_out, eager, rtol=1e-3, atol=1e-3)

        graph_out = conv(padded_x, conv_indices=padded_idx)[:n_valid]
        assert torch.isfinite(graph_out).all()
        torch.testing.assert_close(graph_out, eager, rtol=1e-3, atol=1e-3)

        swapped_grid = [[1, 32, 16], [2, 8, 8]]
        padded_idx[:n_valid].copy_(
            vision._build_conv_indices(swapped_grid, device=device)
        )
        swapped_eager = conv(x, frame_shapes=[(32, 16), (8, 8), (8, 8)])
        swapped_out = conv(padded_x, conv_indices=padded_idx)[:n_valid]
        torch.testing.assert_close(swapped_out, swapped_eager, rtol=1e-3, atol=1e-3)
        assert not torch.allclose(swapped_out, eager, rtol=1e-2, atol=1e-2)


@pytest.mark.core_model
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Skip if not cuda or rocm"
)
def test_cohere2_vision_encoder_cudagraph(dist_init, tmp_path):
    """Verify Cohere2VisionForConditionalGeneration encoder graph capture,
    variable-patch reordering/scatter-back, buffer isolation, eager fallback,
    and safety guards."""
    import json

    import torch

    from vllm.config import CompilationConfig, ModelConfig, VllmConfig
    from vllm.distributed.parallel_state import graph_capture
    from vllm.model_executor.model_loader.utils import initialize_model
    from vllm.model_executor.models.cohere2_vision import (
        Cohere2VisionForConditionalGeneration,
    )
    from vllm.model_executor.models.interfaces import supports_encoder_cudagraph
    from vllm.model_executor.models.utils import StageMissingLayer
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

    cfg_dir = tmp_path / "cohere2_vision_tiny"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "cohere2_vision",
                "architectures": ["Cohere2VisionForConditionalGeneration"],
                "downsample_factor": 2,
                "alignment_intermediate_size": 512,
                "image_token_id": 255036,
                "text_config": {
                    "model_type": "cohere2",
                    "vocab_size": 256000,
                    "hidden_size": 256,
                    "intermediate_size": 512,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 4,
                    "max_position_embeddings": 2048,
                },
                "vision_config": {
                    "model_type": "siglip_vision_model",
                    "hidden_size": 256,
                    "intermediate_size": 512,
                    "num_attention_heads": 4,
                    "num_hidden_layers": 2,
                    "image_size": 64,
                    "patch_size": 16,
                    "num_channels": 3,
                },
            }
        )
    )

    device = torch.device(current_platform.device_type, 0)
    dtype = torch.bfloat16

    # patches_per_side = 64 // 16 = 4; downsample_factor = 2 -> 4 tokens/patch.
    # budget = 36 covers up to 9 patches across up to 3 images.
    vllm_cfg = VllmConfig(
        model_config=ModelConfig(
            str(cfg_dir),
            dtype="bfloat16",
            max_model_len=2048,
            skip_tokenizer_init=True,
        ),
        compilation_config=CompilationConfig(
            cudagraph_mm_encoder=True,
            encoder_cudagraph_token_budgets=[36],
            encoder_cudagraph_max_vision_items_per_batch=3,
        ),
    )
    with set_default_torch_dtype(dtype):
        model = initialize_model(vllm_cfg)
        assert isinstance(model, Cohere2VisionForConditionalGeneration)
        assert supports_encoder_cudagraph(model)
        model = model.to(device).eval()

    torch.manual_seed(0)
    for name, param in model.named_parameters():
        if "norm" in name and param.ndim == 1:
            param.data.zero_() if "bias" in name else param.data.fill_(1.0)
        else:
            param.data.normal_(std=0.05)

    cg_cfg = model.get_encoder_cudagraph_config()
    assert cg_cfg.modalities == ["image"]
    assert cg_cfg.buffer_keys == ["pixel_values"]
    assert cg_cfg.out_hidden_size == 256
    assert cg_cfg.paths["default"].min_token_budget == 4
    assert cg_cfg.eager_fallback_fast_path is True
    assert cg_cfg.max_frames_per_video == 0
    min_b, max_b = model.get_encoder_cudagraph_budget_range(vllm_cfg)
    assert min_b == 4
    assert max_b >= min_b

    mgr = EncoderCudaGraphManager(
        vllm_config=vllm_cfg, device=device, dtype=dtype, model=model
    )
    assert mgr.path_token_budgets["default"] == [4 * i for i in range(1, 10)]

    with graph_capture(device=device):
        mgr.capture(graph_pool=current_platform.graph_pool_handle())
        torch.accelerator.synchronize()

    def make_patches(num_patches: int, seed: int) -> torch.Tensor:
        gen = torch.Generator(device=device).manual_seed(seed)
        return torch.randn(
            (num_patches, 3, 64, 64), generator=gen, device=device, dtype=dtype
        )

    with torch.inference_mode():
        # Variable-patch multi-image batch ordered smallest-first [1, 3, 5] = 9
        # patches (36 tokens) to exercise largest-first sorting & scatter-back.
        var_batch = {
            "pixel_values": make_patches(9, seed=11),
            "num_patches": torch.tensor([1, 3, 5], dtype=torch.int64),
        }
        specs = model.get_encoder_cudagraph_item_specs(var_batch)
        assert [(s.input_size, s.output_tokens) for s in specs] == [
            (1, 4),
            (3, 12),
            (5, 20),
        ]

        # Exercise select_encoder_cudagraph_items: empty, identity, and subset.
        empty_sel = model.select_encoder_cudagraph_items(var_batch, [])
        assert empty_sel["pixel_values"].shape[0] == 0
        assert empty_sel["num_patches"].numel() == 0
        assert (
            model.select_encoder_cudagraph_items(var_batch, [0, 1, 2])["pixel_values"]
            is var_batch["pixel_values"]
        )
        subset = model.select_encoder_cudagraph_items(var_batch, [2, 0])
        assert subset["num_patches"].tolist() == [5, 1]
        torch.testing.assert_close(
            subset["pixel_values"][:5], var_batch["pixel_values"][4:9]
        )
        torch.testing.assert_close(
            subset["pixel_values"][5:6], var_batch["pixel_values"][0:1]
        )

        eager_var = model.embed_multimodal(**var_batch)
        before = mgr.get_cumulative_stats()
        cg_var = mgr.execute(var_batch)
        after = mgr.get_cumulative_stats()
        assert after["graph_hits"] - before["graph_hits"] == 3
        assert after["graph_misses"] - before["graph_misses"] == 0
        for spec, actual, ref in zip(specs, cg_var, eager_var):
            assert actual.shape == (spec.output_tokens, 256)
            torch.testing.assert_close(actual, ref, rtol=0.016, atol=0.016)
        saved_var = [t.clone() for t in cg_var]

        # Second batch (2 images: [2, 4] = 6 patches -> budget 24).
        batch_2 = {
            "pixel_values": make_patches(6, seed=29),
            "num_patches": torch.tensor([2, 4], dtype=torch.int64),
        }
        eager_2 = model.embed_multimodal(**batch_2)
        before = mgr.get_cumulative_stats()
        cg_2 = mgr.execute(batch_2)
        after = mgr.get_cumulative_stats()
        assert after["graph_hits"] - before["graph_hits"] == 2
        assert after["graph_misses"] - before["graph_misses"] == 0
        for actual, ref in zip(cg_2, eager_2):
            torch.testing.assert_close(actual, ref, rtol=0.016, atol=0.016)

        # Replay of batch_2 must not mutate previously returned var_batch outputs.
        for prev, snap in zip(cg_var, saved_var):
            torch.testing.assert_close(prev, snap, rtol=0.0, atol=0.0)

        # Budget-overflow eager fallback (2 images: [5, 5] = 10 patches > 9).
        overflow_batch = {
            "pixel_values": make_patches(10, seed=43),
            "num_patches": torch.tensor([5, 5], dtype=torch.int64),
        }
        eager_overflow = model.embed_multimodal(**overflow_batch)
        before = mgr.get_cumulative_stats()
        fallback_out = mgr.execute(overflow_batch)
        after = mgr.get_cumulative_stats()
        assert after["graph_hits"] - before["graph_hits"] == 0
        assert after["graph_misses"] - before["graph_misses"] == 2
        for actual, ref in zip(fallback_out, eager_overflow):
            torch.testing.assert_close(actual, ref, rtol=0.016, atol=0.016)

    # Dynamic FP8 encoder attention must disable CUDA graph capture.
    attn_layer = model.vision_tower.vision_model.encoder.layers[0].self_attn.attn
    attn_layer._fp8_dynamic_scale = True
    try:
        assert model.get_encoder_cudagraph_config().modalities == []
    finally:
        attn_layer._fp8_dynamic_scale = False
    assert model.get_encoder_cudagraph_config().modalities == ["image"]

    # Missing vision/projector pipeline stage must disable CUDA graph capture.
    orig_proj = model.multi_modal_projector
    model.multi_modal_projector = StageMissingLayer("vision")  # type: ignore[assignment]
    try:
        assert model.get_encoder_cudagraph_config().modalities == []
    finally:
        model.multi_modal_projector = orig_proj

    # CPU-offloaded encoder/projector weights must disable CUDA graph capture.
    with gpu_sync_allowed():
        model.multi_modal_projector.linear_1.to("cpu")
    assert model.get_encoder_cudagraph_config().modalities == []


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Skip if not cuda or rocm"
)
def test_granite4_vision_encoder_cudagraph(dist_init, tmp_path):
    """Verify Granite4Vision encoder graph replay, NaN stripping, and guards."""
    import json

    import torch

    from vllm.config import (
        CompilationConfig,
        ModelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed.parallel_state import graph_capture
    from vllm.model_executor.models.granite4_vision import (
        Granite4VisionForConditionalGeneration,
    )
    from vllm.model_executor.models.utils import StageMissingLayer
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

    cfg_dir = tmp_path / "granite4_vision_tiny"
    cfg_dir.mkdir()
    tiny_cfg = {
        "model_type": "granite4_vision",
        "architectures": ["Granite4VisionForConditionalGeneration"],
        "image_token_index": 32000,
        "vision_feature_select_strategy": "full",
        "downsample_rate": "2/4",
        "projector_dropout": 0.0,
        "deepstack_layer_map": [[-4, 0], [-3, 1], [-2, 2], [-1, 3]],
        "spatial_vision_layer": -1,
        "spatial_target_layers": [4, 5, 6, 7],
        "image_grid_pinpoints": [[64, 64], [64, 128], [128, 64], [128, 128]],
        "text_config": {
            "model_type": "granite",
            "vocab_size": 32064,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 8,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 2048,
        },
        "vision_config": {
            "model_type": "siglip_vision_model",
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_attention_heads": 2,
            "num_hidden_layers": 4,
            "image_size": 64,
            "patch_size": 8,
        },
    }
    (cfg_dir / "config.json").write_text(json.dumps(tiny_cfg))
    device = torch.device(current_platform.device_type, 0)
    use_bf16 = current_platform.is_rocm() or current_platform.has_device_capability(80)
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    # downsampled_side = (64 // 8) * (2/4) = 4 -> 16 tokens/tile; max 10 tiles.
    vllm_cfg = VllmConfig(
        model_config=ModelConfig(
            str(cfg_dir),
            dtype="bfloat16" if use_bf16 else "float16",
            max_model_len=2048,
            skip_tokenizer_init=True,
        ),
        compilation_config=CompilationConfig(
            cudagraph_mm_encoder=True,
            encoder_cudagraph_token_budgets=[160],
            encoder_cudagraph_max_vision_items_per_batch=3,
        ),
    )
    with set_current_vllm_config(vllm_cfg), set_default_torch_dtype(dtype):
        model = (
            Granite4VisionForConditionalGeneration(  # ty: ignore[abstract-class-instantiation]
                vllm_config=vllm_cfg
            )
            .to(device)
            .eval()
        )
    torch.manual_seed(0)
    for name, param in model.named_parameters():
        if "norm" in name.lower() and param.ndim == 1:
            param.data.zero_() if "bias" in name else param.data.fill_(1.0)
        else:
            param.data.normal_(std=0.05)

    cg_cfg = model.get_encoder_cudagraph_config()
    assert cg_cfg.modalities == ["image"] and cg_cfg.out_hidden_size == 128 * 8
    assert cg_cfg.paths["default"].min_token_budget == 16
    mgr = EncoderCudaGraphManager(
        vllm_config=vllm_cfg, device=device, dtype=dtype, model=model
    )
    assert mgr.path_token_budgets["default"] == [16 * i for i in range(1, 11)]
    with graph_capture(device=device):
        mgr.capture(graph_pool=current_platform.graph_pool_handle())

    def make_padded_tiles(valid: int, padded: int, seed: int) -> torch.Tensor:
        gen = torch.Generator(device=device).manual_seed(seed)
        t = torch.full((padded, 3, 64, 64), float("nan"), device=device, dtype=dtype)
        t[:valid] = torch.randn(
            (valid, 3, 64, 64), generator=gen, device=device, dtype=dtype
        )
        return t

    def run_and_check(batch, hits: int, misses: int):
        eager = model.embed_multimodal(**batch)
        before = mgr.get_cumulative_stats()
        actual = mgr.execute(batch)
        after = mgr.get_cumulative_stats()
        assert after["graph_hits"] - before["graph_hits"] == hits
        assert after["graph_misses"] - before["graph_misses"] == misses
        assert len(actual) == len(eager)
        for out, ref in zip(actual, eager):
            assert out.shape == ref.shape and torch.isfinite(out).all()
            torch.testing.assert_close(out, ref, rtol=0.016, atol=0.016)
        return actual

    with torch.inference_mode():
        # Ragged list[Tensor]: 2 + 3 + 5 = 10 valid tiles (exact budget 160),
        # exercising [2, 0, 1] reordering and NaN padding stripping on item 1.
        list_batch = {
            "pixel_values": [
                make_padded_tiles(2, 2, 11),
                make_padded_tiles(3, 5, 23),
                make_padded_tiles(5, 5, 37),
            ],
            "image_sizes": torch.tensor([[64, 64], [20, 128], [128, 128]]),
        }
        specs = model.get_encoder_cudagraph_item_specs(list_batch)
        assert [s.input_size for s in specs] == [2, 3, 5]
        assert [s.get_path_output_tokens("default") for s in specs] == [32, 48, 80]
        assert [s.output_tokens for s in specs] == [36, 34, 88]
        empty = model.select_encoder_cudagraph_items(list_batch, [])
        assert model.get_encoder_cudagraph_item_specs(empty) == []
        cg_list = run_and_check(list_batch, 3, 0)
        saved_first = [t.clone() for t in cg_list]

        # Stacked 5D padded batch: 2 + 3 = 5 valid tiles (exact 5-tile
        # budget 80), exercising [1, 0] reordering and NaN tail stripping.
        stacked_batch = {
            "pixel_values": torch.stack(
                [make_padded_tiles(2, 5, 41), make_padded_tiles(3, 5, 53)]
            ),
            "image_sizes": torch.tensor([[64, 64], [128, 64]]),
        }
        run_and_check(stacked_batch, 2, 0)
        for prev, snap in zip(cg_list, saved_first):
            torch.testing.assert_close(prev, snap, rtol=0.0, atol=0.0)

        # Budget-overflow eager fallback (3 x 5 = 15 tiles > 10).
        overflow_batch = {
            "pixel_values": torch.stack(
                [
                    make_padded_tiles(5, 5, 61),
                    make_padded_tiles(5, 5, 73),
                    make_padded_tiles(5, 5, 89),
                ]
            ),
            "image_sizes": torch.tensor([[128, 128]] * 3),
        }
        run_and_check(overflow_batch, 0, 3)

    saved_vt = model.vision_tower
    model.vision_tower = StageMissingLayer("image_tower", saved_vt)
    assert model.get_encoder_cudagraph_config().modalities == []
    model.vision_tower = saved_vt

    with gpu_sync_allowed():
        model.spatial_projectors[0].out_linear.to("cpu")
    assert model.get_encoder_cudagraph_config().modalities == []


@pytest.mark.core_model
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Skip if not cuda or rocm"
)
def test_phi4siglip_encoder_cudagraph(dist_init, tmp_path):
    """Verify Phi4ForCausalLMV encoder graph replay, NaN isolation, and fallbacks."""
    import json

    import torch

    from vllm.config import (
        CompilationConfig,
        ModelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed.parallel_state import graph_capture
    from vllm.model_executor.models.phi4siglip import Phi4ForCausalLMV
    from vllm.triton_utils import HAS_TRITON
    from vllm.utils.flashinfer import has_flashinfer
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

    cfg_dir = tmp_path / "phi4_tiny"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "phi3",
                "architectures": ["Phi4ForCausalLMV"],
                "vocab_size": 100352,
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "mm_hidden_size": 256,
                "min_num_patches": 64,
                "max_num_patches": 256,
                "vision_config": {
                    "model_type": "siglip2_vision_model",
                    "hidden_size": 256,
                    "intermediate_size": 512,
                    "num_attention_heads": 4,
                    "num_hidden_layers": 3,
                    "patch_size": 16,
                    "num_patches": 64,
                },
            }
        )
    )
    device = torch.device(current_platform.device_type, 0)
    dtype = torch.bfloat16

    def build(attn_backend: str):
        vllm_cfg = VllmConfig(
            model_config=ModelConfig(
                str(cfg_dir),
                dtype="bfloat16",
                max_model_len=1024,
                skip_tokenizer_init=True,
                mm_encoder_attn_backend=attn_backend,
            ),
            compilation_config=CompilationConfig(
                cudagraph_mm_encoder=True,
                encoder_cudagraph_token_budgets=[64, 160],
                encoder_cudagraph_max_vision_items_per_batch=3,
            ),
        )
        with set_current_vllm_config(vllm_cfg), set_default_torch_dtype(dtype):
            m = Phi4ForCausalLMV(vllm_config=vllm_cfg).to(device).eval()
        torch.manual_seed(0)
        for name, param in m.named_parameters():
            if "norm" in name and param.ndim == 1:
                param.data.zero_() if "bias" in name else param.data.fill_(1.0)
            else:
                param.data.normal_(std=0.05)
        return m, vllm_cfg

    def make_img(hw: tuple[int, int], pad_len: int, seed: int):
        valid = hw[0] * hw[1]
        gen = torch.Generator(device=device).manual_seed(seed)
        pv = torch.full((pad_len, 768), float("nan"), device=device, dtype=dtype)
        pv[:valid] = torch.randn(
            (valid, 768), generator=gen, device=device, dtype=dtype
        )
        mask = torch.zeros((pad_len,), device=device, dtype=torch.int32)
        mask[:valid] = 1
        return pv, mask, torch.tensor(hw, dtype=torch.int64)

    with torch.inference_mode():
        # Smallest first (48, 80 tokens) to exercise [1, 0] reorder & scatter-back.
        pv0_64, mask0_64, shape0 = make_img((6, 8), 64, seed=11)
        pv1_96, mask1_96, shape1 = make_img((8, 10), 96, seed=29)
        pv0_96, mask0_96, _ = make_img((6, 8), 96, seed=11)
        stacked_pv = torch.stack([pv0_96, pv1_96], dim=0)
        stacked_mask = torch.stack([mask0_96, mask1_96], dim=0)
        list_pv, list_mask = [pv0_64, pv1_96], [mask0_64, mask1_96]
        spatial_2 = torch.stack([shape0, shape1], dim=0)

        sdpa_m, _ = build("TORCH_SDPA")
        assert sdpa_m.get_encoder_cudagraph_config().modalities == []
        ref0 = sdpa_m.embed_multimodal(
            pixel_values=pv0_64[:48].unsqueeze(0),
            pixel_attention_mask=mask0_64[:48].unsqueeze(0),
            spatial_shapes=shape0.unsqueeze(0),
        )[0]
        ref1 = sdpa_m.embed_multimodal(
            pixel_values=pv1_96[:80].unsqueeze(0),
            pixel_attention_mask=mask1_96[:80].unsqueeze(0),
            spatial_shapes=shape1.unsqueeze(0),
        )[0]
        for actual, ref in zip(
            sdpa_m.embed_multimodal(
                pixel_values=list_pv,
                pixel_attention_mask=list_mask,
                spatial_shapes=spatial_2,
            ),
            (ref0, ref1),
        ):
            torch.testing.assert_close(actual, ref, rtol=0.016, atol=0.016)

        supported = current_platform.get_supported_vit_attn_backends()
        default_backend = current_platform.get_vit_attn_backend(
            head_size=64, dtype=dtype
        )
        backends: list[str] = []
        if default_backend != AttentionBackendEnum.TORCH_SDPA:
            backends.append(default_backend.name)
        elif HAS_TRITON and AttentionBackendEnum.TRITON_ATTN in supported:
            backends.append(AttentionBackendEnum.TRITON_ATTN.name)
        if (
            current_platform.is_cuda()
            and has_flashinfer()
            and AttentionBackendEnum.FLASHINFER in supported
            and AttentionBackendEnum.FLASHINFER.name not in backends
        ):
            backends.append(AttentionBackendEnum.FLASHINFER.name)

        last_model = None
        for backend in backends:
            m, vllm_cfg = build(backend)
            last_model = m
            cg_cfg = m.get_encoder_cudagraph_config()
            assert cg_cfg.modalities == ["image"]
            if backend == "FLASHINFER":
                assert "sequence_lengths" in cg_cfg.buffer_keys

            mgr = EncoderCudaGraphManager(
                vllm_config=vllm_cfg, device=device, dtype=dtype, model=m
            )
            with graph_capture(device=device):
                mgr.capture(graph_pool=current_platform.graph_pool_handle())

            for pv, mask in ((stacked_pv, stacked_mask), (list_pv, list_mask)):
                eager_out = m.embed_multimodal(
                    pixel_values=pv, pixel_attention_mask=mask, spatial_shapes=spatial_2
                )
                before = mgr.get_cumulative_stats()
                cg_out = mgr.execute({"pixel_values": pv, "spatial_shapes": spatial_2})
                after = mgr.get_cumulative_stats()
                assert after["graph_hits"] - before["graph_hits"] == 2
                assert after["graph_misses"] - before["graph_misses"] == 0
                for out in (eager_out, cg_out):
                    for actual, ref in zip(out, (ref0, ref1)):
                        assert actual.device == device and torch.isfinite(actual).all()
                        torch.testing.assert_close(actual, ref, rtol=0.016, atol=0.016)

        if last_model is not None:
            with gpu_sync_allowed():
                last_model.multi_modal_projector.linear_1.to("cpu")
            assert last_model.get_encoder_cudagraph_config().modalities == []


@pytest.mark.core_model
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Skip if not cuda or rocm"
)
def test_isaac_encoder_cudagraph(dist_init, tmp_path):
    """Verify IsaacForConditionalGeneration encoder graph capture, replay,
    pixel-shuffle gather parity, replay isolation, and eager fallbacks."""
    import json

    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    from vllm.config import CompilationConfig, ModelConfig, VllmConfig
    from vllm.distributed.parallel_state import graph_capture
    from vllm.model_executor.model_loader.utils import initialize_model
    from vllm.model_executor.models.isaac import IsaacForConditionalGeneration
    from vllm.triton_utils import HAS_TRITON
    from vllm.utils.flashinfer import has_flashinfer
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

    cfg_dir = tmp_path / "isaac_tiny"
    cfg_dir.mkdir()
    tok = Tokenizer(WordLevel({"<unk>": 0, "<image>": 1, "<|image_pad|>": 2}, "<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(cfg_dir / "tokenizer.json"))
    (cfg_dir / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"})
    )
    (cfg_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "isaac",
                "architectures": ["IsaacForConditionalGeneration"],
                "vocab_size": 1024,
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "pixel_shuffle_scale": 2,
                "vision_min_num_patches": 64,
                "vision_max_num_patches": 256,
                "vision_patch_size": 16,
                "vision_token": "<image>",
                "vision_config": {
                    "model_type": "isaac_vision",
                    "hidden_size": 256,
                    "intermediate_size": 512,
                    "num_attention_heads": 4,
                    "num_hidden_layers": 2,
                    "patch_size": 16,
                    "num_channels": 3,
                    "num_patches": 64,
                    "pixel_shuffle_scale_factor": 2,
                },
            }
        )
    )
    device = torch.device(current_platform.device_type, 0)
    dtype = torch.bfloat16

    def build(attn_backend: str):
        vllm_cfg = VllmConfig(
            model_config=ModelConfig(
                str(cfg_dir),
                dtype="bfloat16",
                max_model_len=1024,
                mm_encoder_attn_backend=attn_backend,
            ),
            compilation_config=CompilationConfig(
                cudagraph_mm_encoder=True,
                encoder_cudagraph_token_budgets=[16, 40],
                encoder_cudagraph_max_vision_items_per_batch=3,
            ),
        )
        with set_default_torch_dtype(dtype):
            m = initialize_model(vllm_cfg).to(device).eval()
        assert isinstance(m, IsaacForConditionalGeneration)

        torch.manual_seed(0)
        for name, param in m.named_parameters():
            if "norm" in name and param.ndim == 1:
                param.data.zero_() if "bias" in name else param.data.fill_(1.0)
            else:
                param.data.normal_(std=0.02)
        return m, vllm_cfg

    def make_img(hw: tuple[int, int], seed: int):
        h, w = hw
        gen = torch.Generator(device=device).manual_seed(seed)
        pv = torch.randn((h * w, 768), generator=gen, device=device, dtype=dtype)
        grid = torch.tensor([1, h, w], dtype=torch.int64)
        return pv, grid

    with torch.inference_mode():
        # Non-square aspect ratios, smallest first (48 -> 12 out, 80 -> 20 out)
        # to exercise descending [1, 0] reorder, pixel-shuffle gather, and scatter.
        pv0, grid0 = make_img((6, 8), seed=11)
        pv1, grid1 = make_img((8, 10), seed=29)
        pv_single, grid_single = make_img((4, 8), seed=37)
        pv_alt, grid_alt = make_img((8, 6), seed=53)
        pv_overflow, grid_overflow = make_img((14, 14), seed=71)  # 49 out > 40

        pv_pair = torch.cat([pv0, pv1], dim=0)
        grid_pair = torch.stack([grid0, grid1], dim=0)

        sdpa_m, _ = build("TORCH_SDPA")
        assert sdpa_m.get_encoder_cudagraph_config().modalities == []
        assert (
            sdpa_m.embed_multimodal(pixel_values=pv0[:0], image_grid_thw=grid_pair[:0])
            == ()
        )
        # Use the legacy per-image path so eager and graph cannot share a
        # pixel-shuffle indexing error with the reference.
        with gpu_sync_allowed():
            grids = grid_pair[:, 1:].to(device=device, dtype=torch.int32)
            ref0 = sdpa_m.vision_embedding((pv0, grids[:1]))
            ref1 = sdpa_m.vision_embedding((pv1, grids[1:]))
        assert ref0.shape == (12, 256)
        assert ref1.shape == (20, 256)
        for actual, ref in zip(
            sdpa_m.embed_multimodal(pixel_values=pv_pair, image_grid_thw=grid_pair),
            (ref0, ref1),
            strict=True,
        ):
            torch.testing.assert_close(actual, ref, rtol=0.016, atol=0.016)

        supported = current_platform.get_supported_vit_attn_backends()
        default_backend = current_platform.get_vit_attn_backend(
            head_size=64, dtype=dtype
        )
        backends: list[str] = []
        if default_backend != AttentionBackendEnum.TORCH_SDPA:
            backends.append(default_backend.name)
        elif HAS_TRITON and AttentionBackendEnum.TRITON_ATTN in supported:
            backends.append(AttentionBackendEnum.TRITON_ATTN.name)
        if (
            current_platform.is_cuda()
            and has_flashinfer()
            and AttentionBackendEnum.FLASHINFER in supported
            and AttentionBackendEnum.FLASHINFER.name not in backends
        ):
            backends.append(AttentionBackendEnum.FLASHINFER.name)

        last_model = None
        for backend in backends:
            m, vllm_cfg = build(backend)
            last_model = m
            cg_cfg = m.get_encoder_cudagraph_config()
            assert cg_cfg.modalities == ["image"]
            assert "gather_idx" in cg_cfg.buffer_keys
            if backend == "FLASHINFER":
                assert "sequence_lengths" in cg_cfg.buffer_keys

            mgr = EncoderCudaGraphManager(
                vllm_config=vllm_cfg, device=device, dtype=dtype, model=m
            )
            with graph_capture(device=device):
                mgr.capture(graph_pool=current_platform.graph_pool_handle())

            # 1. Single image replay (8 output tokens -> padded into budget 16).
            eager_single = m.embed_multimodal(
                pixel_values=pv_single, image_grid_thw=grid_single.unsqueeze(0)
            )[0]
            cg_single = mgr.execute(
                {"pixel_values": pv_single, "image_grid_thw": grid_single.unsqueeze(0)}
            )[0]
            assert cg_single.shape == (8, 256)
            torch.testing.assert_close(cg_single, eager_single, rtol=0.016, atol=0.016)
            cg_single_snapshot = cg_single.clone()

            # 2. Multi-image mixed-aspect replay (12 + 20 = 32 -> budget 40).
            eager_pair = m.embed_multimodal(
                pixel_values=pv_pair, image_grid_thw=grid_pair
            )
            before = mgr.get_cumulative_stats()
            cg_pair = mgr.execute(
                {"pixel_values": pv_pair, "image_grid_thw": grid_pair}
            )
            after = mgr.get_cumulative_stats()
            assert after["graph_hits"] - before["graph_hits"] == 2
            assert after["graph_misses"] - before["graph_misses"] == 0
            for out in (eager_pair, cg_pair):
                for actual, ref in zip(out, (ref0, ref1), strict=True):
                    assert actual.device == device and torch.isfinite(actual).all()
                    torch.testing.assert_close(actual, ref, rtol=0.016, atol=0.016)
            cg_pair_snapshots = [t.clone() for t in cg_pair]

            # 3. Consecutive replay with different shape/values must not pollute
            # previously returned outputs.
            eager_alt = m.embed_multimodal(
                pixel_values=pv_alt, image_grid_thw=grid_alt.unsqueeze(0)
            )[0]
            cg_alt = mgr.execute(
                {"pixel_values": pv_alt, "image_grid_thw": grid_alt.unsqueeze(0)}
            )[0]
            torch.testing.assert_close(cg_alt, eager_alt, rtol=0.016, atol=0.016)
            torch.testing.assert_close(cg_single, cg_single_snapshot, rtol=0, atol=0)
            for orig, snap in zip(cg_pair, cg_pair_snapshots):
                torch.testing.assert_close(orig, snap, rtol=0, atol=0)

            # 4. Budget overflow falls back to eager cleanly.
            eager_ovf = m.embed_multimodal(
                pixel_values=pv_overflow, image_grid_thw=grid_overflow.unsqueeze(0)
            )[0]
            before = mgr.get_cumulative_stats()
            cg_ovf = mgr.execute(
                {
                    "pixel_values": pv_overflow,
                    "image_grid_thw": grid_overflow.unsqueeze(0),
                }
            )[0]
            after = mgr.get_cumulative_stats()
            assert after["graph_misses"] - before["graph_misses"] == 1
            assert cg_ovf.shape == (49, 256)
            torch.testing.assert_close(cg_ovf, eager_ovf, rtol=0.016, atol=0.016)

        if last_model is not None:
            with gpu_sync_allowed():
                last_model.vision_embedding.linear_fc1.to("cpu")
            assert last_model.get_encoder_cudagraph_config().modalities == []


@pytest.mark.core_model
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Skip if not cuda or rocm"
)
def test_eagle2_5_vl_encoder_cudagraph(dist_init, tmp_path):
    """Verify Eagle2.5-VL encoder graph capture, replay parity, and fallbacks."""
    import json

    import torch

    from vllm.config import (
        CompilationConfig,
        ModelConfig,
        VllmConfig,
    )
    from vllm.distributed.parallel_state import graph_capture
    from vllm.model_executor.model_loader.utils import initialize_model
    from vllm.model_executor.models.eagle2_5_vl import (
        Eagle2_5_VLForConditionalGeneration,
    )
    from vllm.triton_utils import HAS_TRITON
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

    cfg_dir = tmp_path / "eagle25_tiny"
    cfg_dir.mkdir()
    (cfg_dir / "configuration_eagle25_tiny.py").write_text(
        "from transformers import PreTrainedConfig, Qwen2Config, SiglipVisionConfig\n"
        "class Eagle25TinyConfig(PreTrainedConfig):\n"
        "    model_type = 'eagle_2_5_vl'\n"
        "    def __init__(self, vision_config=None, text_config=None, **kwargs):\n"
        "        super().__init__(**kwargs)\n"
        "        self.vision_config = SiglipVisionConfig(**(vision_config or {}))\n"
        "        self.text_config = Qwen2Config(**(text_config or {}))\n"
        "        self.force_image_size = kwargs.get('force_image_size', 64)\n"
        "        self.downsample_ratio = kwargs.get('downsample_ratio', 0.5)\n"
        "        self.select_layer = kwargs.get('select_layer', -1)\n"
        "        self.min_dynamic_patch = kwargs.get('min_dynamic_patch', 1)\n"
        "        self.max_dynamic_patch = kwargs.get('max_dynamic_patch', 4)\n"
        "        self.dynamic_image_size = kwargs.get('dynamic_image_size', True)\n"
        "        self.use_thumbnail = kwargs.get('use_thumbnail', True)\n"
    )
    # image_size=64, patch_size=16, ratio=0.5 -> (64//16)^2 * 0.25 = 4 tokens/tile.
    (cfg_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "eagle_2_5_vl",
                "architectures": ["Eagle2_5_VLForConditionalGeneration"],
                "auto_map": {
                    "AutoConfig": "configuration_eagle25_tiny.Eagle25TinyConfig"
                },
                "force_image_size": 64,
                "downsample_ratio": 0.5,
                "select_layer": -1,
                "vision_config": {
                    "hidden_size": 128,
                    "intermediate_size": 256,
                    "num_attention_heads": 2,
                    "num_hidden_layers": 2,
                    "image_size": 64,
                    "patch_size": 16,
                },
                "text_config": {
                    "vocab_size": 1024,
                    "hidden_size": 128,
                    "intermediate_size": 256,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                },
            }
        )
    )

    device = torch.device(current_platform.device_type, 0)
    dtype = torch.bfloat16

    def build(attn_backend: str):
        vllm_cfg = VllmConfig(
            model_config=ModelConfig(
                str(cfg_dir),
                trust_remote_code=True,
                dtype="bfloat16",
                max_model_len=512,
                skip_tokenizer_init=True,
                mm_encoder_attn_backend=attn_backend,
            ),
            compilation_config=CompilationConfig(
                cudagraph_mm_encoder=True,
                # 4 tokens/tile -> default path expands to exact tile multiples
                # [4, 8, 12, 16] up to max budget 16.
                encoder_cudagraph_token_budgets=[16],
                encoder_cudagraph_max_vision_items_per_batch=3,
            ),
        )
        with set_default_torch_dtype(dtype):
            m = initialize_model(vllm_cfg)
            assert isinstance(m, Eagle2_5_VLForConditionalGeneration)
            m = m.to(device).eval()
        torch.manual_seed(0)
        for name, param in m.named_parameters():
            if "norm" in name and param.ndim == 1:
                param.data.zero_() if "bias" in name else param.data.fill_(1.0)
            else:
                param.data.normal_(std=0.05)
        return m, vllm_cfg

    supported = current_platform.get_supported_vit_attn_backends()
    default_backend = current_platform.get_vit_attn_backend(head_size=64, dtype=dtype)
    backends: list[str] = [default_backend.name]
    if (
        HAS_TRITON
        and AttentionBackendEnum.TRITON_ATTN in supported
        and default_backend != AttentionBackendEnum.TRITON_ATTN
    ):
        backends.append(AttentionBackendEnum.TRITON_ATTN.name)

    with torch.inference_mode():
        last_model = None
        for backend in backends:
            m, vllm_cfg = build(backend)
            last_model = m
            assert m.num_image_token == 4
            cg_cfg = m.get_encoder_cudagraph_config()
            assert cg_cfg.modalities == ["image"]
            assert cg_cfg.paths["default"].min_token_budget == m.num_image_token

            input_dtype = m.vision_model.vision_model.input_norm.input_dtype or dtype
            gen = torch.Generator(device=device).manual_seed(42)

            def make_tiles(
                n_tiles: int,
                *,
                tile_dtype: torch.dtype = input_dtype,
                tile_gen: torch.Generator = gen,
            ) -> torch.Tensor:
                shape = (n_tiles, 3, 64, 64)
                if tile_dtype == torch.uint8:
                    return torch.randint(
                        0,
                        256,
                        shape,
                        generator=tile_gen,
                        device=device,
                        dtype=torch.uint8,
                    )
                return torch.randn(
                    shape, generator=tile_gen, device=device, dtype=tile_dtype
                )

            pv_1tile = make_tiles(1)
            pv_3tile = make_tiles(3)
            pv_5tile = make_tiles(5)

            mgr = EncoderCudaGraphManager(
                vllm_config=vllm_cfg, device=device, dtype=dtype, model=m
            )
            assert mgr.path_token_budgets == {"default": [4, 8, 12, 16]}
            with graph_capture(device=device):
                mgr.capture(graph_pool=current_platform.graph_pool_handle())

            # `image_embeds` must bypass encoder CUDA graphs.
            assert not mgr.supports_batch(
                "image",
                {"image_embeds": torch.zeros((1, 4, 128), device=device, dtype=dtype)},
            )

            # 1) Multi-image batch with unequal tile counts [1, 3] (16 tokens)
            # exercises greedy packing / reorder and scatter-back.
            batch_2img = {
                "pixel_values_flat": torch.cat([pv_1tile, pv_3tile], dim=0),
                "image_num_patches": torch.tensor([1, 3], dtype=torch.long),
            }
            eager_2img = m.embed_multimodal(**dict(batch_2img))
            before = mgr.get_cumulative_stats()
            cg_2img = mgr.execute(batch_2img)
            after = mgr.get_cumulative_stats()
            assert after["graph_hits"] - before["graph_hits"] == 2
            assert after["graph_misses"] - before["graph_misses"] == 0
            for actual, ref in zip(cg_2img, eager_2img):
                assert actual.shape == ref.shape and torch.isfinite(actual).all()
                torch.testing.assert_close(actual, ref, rtol=0.016, atol=0.016)
            retained_first = cg_2img[0].clone()

            # 2) Larger batch followed immediately by smaller 1-tile batch
            # verifies shared prefix buffers do not leak stale tail tiles.
            batch_small = {
                "pixel_values_flat": pv_1tile,
                "image_num_patches": torch.tensor([1], dtype=torch.long),
            }
            eager_small = m.embed_multimodal(**dict(batch_small))
            before = mgr.get_cumulative_stats()
            cg_small = mgr.execute(batch_small)
            after = mgr.get_cumulative_stats()
            assert after["graph_hits"] - before["graph_hits"] == 1
            assert after["graph_misses"] - before["graph_misses"] == 0
            torch.testing.assert_close(
                cg_small[0], eager_small[0], rtol=0.016, atol=0.016
            )
            torch.testing.assert_close(cg_2img[0], retained_first, rtol=0, atol=0)

            # 3) Oversized 5-tile image (20 > max budget 16) falls back to eager.
            batch_over = {
                "pixel_values_flat": pv_5tile,
                "image_num_patches": torch.tensor([5], dtype=torch.long),
            }
            eager_over = m.embed_multimodal(**dict(batch_over))
            before = mgr.get_cumulative_stats()
            cg_over = mgr.execute(batch_over)
            after = mgr.get_cumulative_stats()
            assert after["graph_hits"] - before["graph_hits"] == 0
            assert after["graph_misses"] - before["graph_misses"] == 1
            torch.testing.assert_close(
                cg_over[0], eager_over[0], rtol=0.016, atol=0.016
            )

        if last_model is not None:
            with gpu_sync_allowed():
                last_model.mlp1[1].to("cpu")
            assert last_model.get_encoder_cudagraph_config().modalities == []


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Skip if not cuda or rocm"
)
def test_llava_next_encoder_cudagraph(dist_init, tmp_path):
    """Verify LlavaNextForConditionalGeneration encoder graph capture, replay,
    spatial_unpad postprocessing, buffer isolation, and eager fallback."""
    import json

    import torch

    from vllm.config import (
        CompilationConfig,
        ModelConfig,
        VllmConfig,
    )
    from vllm.distributed.parallel_state import graph_capture
    from vllm.model_executor.model_loader.utils import initialize_model
    from vllm.model_executor.models.llava_next import (
        LlavaNextForConditionalGeneration,
    )
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

    cfg_dir = tmp_path / "llava_next_tiny"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llava_next",
                "architectures": ["LlavaNextForConditionalGeneration"],
                "image_token_index": 32000,
                "vision_feature_layer": -2,
                "vision_feature_select_strategy": "default",
                "projector_hidden_act": "gelu",
                "image_grid_pinpoints": [[64, 128], [128, 64], [128, 128]],
                "text_config": {
                    "model_type": "llama",
                    "vocab_size": 32064,
                    "hidden_size": 256,
                    "intermediate_size": 512,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 4,
                    "max_position_embeddings": 2048,
                },
                "vision_config": {
                    "model_type": "clip_vision_model",
                    "hidden_size": 256,
                    "intermediate_size": 512,
                    "num_attention_heads": 4,
                    "num_hidden_layers": 2,
                    "image_size": 64,
                    "patch_size": 16,
                    "num_channels": 3,
                },
            }
        )
    )
    device = torch.device(current_platform.device_type, 0)
    dtype = torch.bfloat16

    # tokens_per_tile = (64 // 16) ** 2 = 16; budget=144 covers up to 9 tiles.
    vllm_cfg = VllmConfig(
        model_config=ModelConfig(
            str(cfg_dir),
            dtype="bfloat16",
            max_model_len=2048,
            skip_tokenizer_init=True,
        ),
        compilation_config=CompilationConfig(
            cudagraph_mm_encoder=True,
            encoder_cudagraph_token_budgets=[144],
            encoder_cudagraph_max_vision_items_per_batch=3,
        ),
    )
    with set_default_torch_dtype(dtype):
        model = initialize_model(vllm_cfg)
        assert isinstance(model, LlavaNextForConditionalGeneration)
        model = model.to(device).eval()

    torch.manual_seed(0)
    for name, param in model.named_parameters():
        if "norm" in name and param.ndim == 1:
            param.data.zero_() if "bias" in name else param.data.fill_(1.0)
        else:
            param.data.normal_(std=0.05)

    cg_cfg = model.get_encoder_cudagraph_config()
    assert cg_cfg.modalities == ["image"]
    assert cg_cfg.paths["default"].min_token_budget == 16

    mgr = EncoderCudaGraphManager(
        vllm_config=vllm_cfg, device=device, dtype=dtype, model=model
    )
    assert mgr.path_token_budgets["default"] == [16 * i for i in range(1, 10)]

    with graph_capture(device=device):
        mgr.capture(graph_pool=current_platform.graph_pool_handle())

    def make_tiles(num_tiles: int, seed: int) -> torch.Tensor:
        gen = torch.Generator(device=device).manual_seed(seed)
        return torch.randn(
            (num_tiles, 3, 64, 64), generator=gen, device=device, dtype=dtype
        )

    with torch.inference_mode():
        # Variable-tile batch (list[Tensor]) ordered smallest-first to exercise
        # reordering & scatter-back, including:
        # - single tile (1 tile -> base + newline = 17 tokens)
        # - wide extreme aspect ratio (3 tiles = 48 path tokens, unpads to < 48)
        # - 2x2 AnyRes grid (5 tiles = 80 path tokens)
        # Total = 9 tiles -> exact fit on budget 144.
        list_batch = {
            "pixel_values": [make_tiles(1, 11), make_tiles(3, 23), make_tiles(5, 37)],
            "image_sizes": torch.tensor([[64, 64], [20, 128], [128, 128]]),
        }
        specs = model.get_encoder_cudagraph_item_specs(list_batch)
        assert [s.input_size for s in specs] == [1, 3, 5]
        assert [s.get_path_output_tokens("default") for s in specs] == [16, 48, 80]

        eager_list = model.embed_multimodal(**list_batch)
        before = mgr.get_cumulative_stats()
        cg_list = mgr.execute(list_batch)
        after = mgr.get_cumulative_stats()
        assert after["graph_hits"] - before["graph_hits"] == 3
        assert after["graph_misses"] - before["graph_misses"] == 0
        for spec, actual, ref in zip(specs, cg_list, eager_list):
            assert actual.shape[0] == spec.output_tokens
            torch.testing.assert_close(actual, ref, rtol=0.016, atol=0.016)
        saved_first = [t.clone() for t in cg_list]

        # Stacked 5D tensor batch (2 images x 3 tiles = 6 tiles -> budget 96).
        stacked_batch = {
            "pixel_values": torch.stack([make_tiles(3, 41), make_tiles(3, 53)], dim=0),
            "image_sizes": torch.tensor([[64, 128], [128, 64]]),
        }
        eager_stacked = model.embed_multimodal(**stacked_batch)
        before = mgr.get_cumulative_stats()
        cg_stacked = mgr.execute(stacked_batch)
        after = mgr.get_cumulative_stats()
        assert after["graph_hits"] - before["graph_hits"] == 2
        assert after["graph_misses"] - before["graph_misses"] == 0
        for actual, ref in zip(cg_stacked, eager_stacked):
            torch.testing.assert_close(actual, ref, rtol=0.016, atol=0.016)

        # Replay of stacked_batch must not mutate outputs from list_batch.
        for prev, snap in zip(cg_list, saved_first):
            torch.testing.assert_close(prev, snap, rtol=0.0, atol=0.0)

        # Stacked 5D tensor batch with do_pad=True trailing zero tiles:
        # [128, 128] (5 real tiles) + [64, 64] (3 real tiles + 2 zero-padded tiles)
        # = 10 padded tiles (> budget 9), but only 8 real tiles -> hits graph (128).
        img_5 = make_tiles(5, 81)
        img_3_padded = torch.cat(
            [
                make_tiles(3, 83),
                torch.zeros((2, 3, 64, 64), device=device, dtype=dtype),
            ],
            dim=0,
        )
        padded_batch = {
            "pixel_values": torch.stack([img_5, img_3_padded], dim=0),
            "image_sizes": torch.tensor([[128, 128], [64, 64]]),
        }
        padded_specs = model.get_encoder_cudagraph_item_specs(padded_batch)
        assert [s.input_size for s in padded_specs] == [5, 3]
        assert [s.get_path_output_tokens("default") for s in padded_specs] == [80, 48]
        eager_padded = model.embed_multimodal(**padded_batch)
        before = mgr.get_cumulative_stats()
        cg_padded = mgr.execute(padded_batch)
        after = mgr.get_cumulative_stats()
        assert after["graph_hits"] - before["graph_hits"] == 2
        assert after["graph_misses"] - before["graph_misses"] == 0
        for actual, ref in zip(cg_padded, eager_padded):
            torch.testing.assert_close(actual, ref, rtol=0.016, atol=0.016)

        # Budget-overflow eager fallback (2 images x 5 real tiles = 10 tiles > 9).
        overflow_batch = {
            "pixel_values": torch.stack([make_tiles(5, 61), make_tiles(5, 73)], dim=0),
            "image_sizes": torch.tensor([[128, 128], [128, 128]]),
        }
        eager_overflow = model.embed_multimodal(**overflow_batch)
        before = mgr.get_cumulative_stats()
        fallback_out = mgr.execute(overflow_batch)
        after = mgr.get_cumulative_stats()
        assert after["graph_hits"] - before["graph_hits"] == 0
        assert after["graph_misses"] - before["graph_misses"] == 2
        for actual, ref in zip(fallback_out, eager_overflow):
            torch.testing.assert_close(actual, ref, rtol=0.016, atol=0.016)

    # Dynamic FP8 encoder attention must disable CUDA graph capture.
    attn_layer = model.vision_tower.vision_model.encoder.layers[0].self_attn.attn
    attn_layer._fp8_dynamic_scale = True
    try:
        assert model.get_encoder_cudagraph_config().modalities == []
    finally:
        attn_layer._fp8_dynamic_scale = False
    assert model.get_encoder_cudagraph_config().modalities == ["image"]

    with gpu_sync_allowed():
        model.multi_modal_projector.linear_1.to("cpu")
    assert model.get_encoder_cudagraph_config().modalities == []


@pytest.mark.core_model
def test_molmo2_encoder_cudagraph_budgets(dist_init):
    import torch

    from vllm.config import ModelConfig, VllmConfig
    from vllm.model_executor.model_loader.utils import initialize_model
    from vllm.model_executor.models.molmo2 import Molmo2ForConditionalGeneration

    config = VllmConfig(
        model_config=ModelConfig(
            MODEL_CONFIGS["molmo2"].model, trust_remote_code=True, max_model_len=4096
        )
    )
    with torch.device("meta"):
        model = initialize_model(config)
    assert isinstance(model, Molmo2ForConditionalGeneration)

    def capacity(budget, batch_size=64):
        inputs = model.prepare_encoder_cudagraph_capture_inputs(
            budget, batch_size, 0, torch.device("meta"), torch.bfloat16
        )
        return inputs.values["pixel_values"].shape[0]

    # The smallest image has an overview and one tile. The densest
    # layout packs an overview and eight tiles into 1189 tokens.
    minimum, _ = model.get_encoder_cudagraph_budget_range(config)
    assert minimum == 410
    assert capacity(minimum) == capacity(512) == 2
    assert capacity(768) == 5
    assert capacity(1024) == 7
    assert capacity(1189) == 9
    # Two 2x2 images need ten crops at exactly 2 * 752 tokens.
    assert capacity(1504, batch_size=2) == 10
    assert capacity(4096, batch_size=1) == 9


@pytest.mark.core_model
@pytest.mark.parametrize(
    "config_cls", [Qwen2VLConfig, Qwen2_5_VLConfig, Qwen3VLConfig, Glm4vConfig]
)
@pytest.mark.parametrize(
    ("token_budget", "max_batch_size", "max_frames_per_batch", "grid_thw"),
    [
        # A video with more frames than there are rows.
        (80, 8, 48, [[40, 2, 4]]),
        # Tiny images next to a long one need more windows than there are rows.
        (160, 64, 0, [[1, 2, 2]] * 63 + [[1, 2, 194]]),
        # One row of 10240 patches would exceed the rotary table.
        (5120, 1, 0, [[1, 128, 160]]),
    ],
)
def test_capture_matches_budget(
    dist_init,
    config_cls,
    token_budget,
    max_batch_size,
    max_frames_per_batch,
    grid_thw,
):
    """Capture holds exactly the budget, and a batch that fills it replays."""
    import torch

    from vllm.model_executor.model_loader.utils import initialize_model
    from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

    config = config_cls(
        architectures=[
            config_cls.__name__.replace("Config", "ForConditionalGeneration")
        ],
        text_config=dict(
            hidden_size=64,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
        ),
        vision_config=dict(
            depth=1,
            embed_dim=64,
            hidden_size=64,
            intermediate_size=64,
            num_heads=2,
            out_hidden_size=64,
            patch_size=14,
        ),
    )
    device = torch.device(current_platform.device_type)
    model = initialize_model(create_test_vllm_config(config)).to(device)
    captured = model.prepare_encoder_cudagraph_capture_inputs(
        token_budget,
        max_batch_size,
        max_frames_per_batch,
        device,
        torch.float32,
    ).values
    assert captured["pixel_values"].shape == (token_budget * 4, 3 * 2 * 14 * 14)
    # Baked into the graph, so it must cover one item using the full budget.
    if config_cls is Qwen2_5_VLConfig:
        assert captured["max_seqlen_full"] == token_budget * 4
        assert captured["max_seqlen_window"] == 64  # One window of 8x8 patches.
    else:
        assert captured["max_seqlen"] == token_budget * 4

    modality = "video" if max_frames_per_batch else "image"
    pixels = "pixel_values_videos" if modality == "video" else "pixel_values"
    replay = model.prepare_encoder_cudagraph_replay_buffers(
        {
            pixels: torch.zeros_like(captured["pixel_values"]),
            f"{modality}_grid_thw": grid_thw,
        },
        max_batch_size,
        max_frames_per_batch,
    ).values
    assert not EncoderCudaGraphManager._replay_exceeds_capture(captured, replay)


@pytest.mark.core_model
@pytest.mark.parametrize("config_cls", [KimiVLConfig, Kimi_K25Config, KimiK3Config])
@pytest.mark.parametrize(
    ("token_budget", "max_batch_size", "grid_hw"),
    [
        (160, 64, (20, 32)),
        # More rows than items, so the replay has to pad cu_seqlens.
        (5120, 1, (128, 160)),
    ],
)
def test_kimi_capture_matches_budget(
    dist_init, config_cls, token_budget, max_batch_size, grid_hw
):
    """Capture holds exactly the budget, and an image that fills it replays."""
    import torch

    from vllm.model_executor.model_loader.utils import initialize_model
    from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

    prefix = "vt_" if config_cls is KimiK3Config else ""
    config = config_cls(
        architectures=[
            {
                KimiVLConfig: "KimiVLForConditionalGeneration",
                Kimi_K25Config: "KimiK25ForConditionalGeneration",
                KimiK3Config: "KimiK3ForConditionalGeneration",
            }[config_cls]
        ],
        text_config=dict(hidden_size=64, num_hidden_layers=0),
        vision_config={
            f"{prefix}hidden_size": 64,
            f"{prefix}intermediate_size": 64,
            f"{prefix}num_hidden_layers": 1,
            f"{prefix}num_attention_heads": 2,
        },
    )
    device = torch.device(current_platform.device_type)
    model = initialize_model(create_test_vllm_config(config)).to(device)
    captured = model.prepare_encoder_cudagraph_capture_inputs(
        token_budget, max_batch_size, 0, device, torch.float32
    ).values
    assert captured["pixel_values"].shape == (token_budget * 4, 3, 14, 14)
    # Baked into the graph, so it must cover one item using the full budget.
    assert captured["max_seqlen"] == token_budget * 4

    replay = model.prepare_encoder_cudagraph_replay_buffers(
        {
            "pixel_values": torch.zeros_like(captured["pixel_values"]),
            "image_grid_hws": [grid_hw],
            "grid_thws": torch.tensor([[1, *grid_hw]]),
        },
        max_batch_size,
        0,
    ).values
    assert not EncoderCudaGraphManager._replay_exceeds_capture(captured, replay)


@pytest.mark.core_model
def test_phi3v_token_count_formula() -> None:
    """Processed Phi-3.5-Vision image sizes map to the expected token counts."""
    from vllm.model_executor.models.phi3v import (
        _phi3v_crop_count,
        _phi3v_max_crops,
        _phi3v_num_output_tokens,
    )

    expected = {
        (336, 336): (2, 313),
        (336, 672): (3, 457),
        (672, 336): (3, 469),
        (672, 672): (5, 757),
    }
    # A 1x6 local grid needs 7 crops and exactly 1033 tokens.
    assert _phi3v_max_crops(1024) == _phi3v_max_crops(1032) == 6
    assert _phi3v_max_crops(1033) == 7
    assert _phi3v_max_crops(457 + 469) >= 6
    for (height, width), (crops, tokens) in expected.items():
        assert _phi3v_max_crops(tokens) == crops
        assert _phi3v_crop_count(height, width) == crops
        assert _phi3v_num_output_tokens(height, width) == tokens
        # One global view plus one crop per 336x336 cell, at least 144 output
        # tokens per crop, so budget // 144 bounds the crops in a batch.
        assert 144 * crops <= tokens


@pytest.mark.core_model
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Skip if not cuda or rocm"
)
def test_phi3v_encoder_cudagraph(dist_init, tmp_path):
    """Verify Phi3V vision-tower encoder graph capture, replay parity,
    outside-the-graph HD transform, fallbacks, and buffer isolation."""
    import json

    import torch

    from vllm.config import (
        CompilationConfig,
        ModelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed.parallel_state import graph_capture
    from vllm.model_executor.models.phi3v import (
        Phi3HDImageEmbedding,
        Phi3VForCausalLM,
        _phi3v_crop_count,
    )
    from vllm.triton_utils import HAS_TRITON
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

    cfg_dir = tmp_path / "phi3v_tiny"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "phi3",
                "architectures": ["Phi3VForCausalLM"],
                "vocab_size": 1024,
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "max_position_embeddings": 4096,
                # layer_idx=0 keeps a single CLIP layer; shapes and the HD
                # transform stay identical to the full 23-layer tower.
                "img_processor": {
                    "image_dim_out": 1024,
                    "model_name": "openai/clip-vit-large-patch14-336",
                    "num_img_tokens": 144,
                    "layer_idx": 0,
                },
                "embd_layer": {
                    "hd_transform_order": "sub_glb",
                    "use_hd_transform": True,
                    "with_learnable_separator": True,
                },
            }
        )
    )
    hidden_size = 256
    device = torch.device(current_platform.device_type, 0)
    dtype = torch.bfloat16
    budgets = [512, 757, 1024]

    def build(attn_backend: str):
        vllm_cfg = VllmConfig(
            model_config=ModelConfig(
                str(cfg_dir),
                dtype="bfloat16",
                max_model_len=4096,
                skip_tokenizer_init=True,
                mm_encoder_attn_backend=attn_backend,
            ),
            compilation_config=CompilationConfig(
                cudagraph_mm_encoder=True,
                encoder_cudagraph_token_budgets=budgets,
                encoder_cudagraph_max_vision_items_per_batch=2,
            ),
        )
        with set_current_vllm_config(vllm_cfg), set_default_torch_dtype(dtype):
            m = Phi3VForCausalLM(vllm_config=vllm_cfg).to(device).eval()
        torch.manual_seed(0)
        for name, param in m.named_parameters():
            if "norm" in name and param.ndim == 1:
                param.data.zero_() if "bias" in name else param.data.fill_(1.0)
            else:
                param.data.normal_(std=0.02)
        return m, vllm_cfg

    def make_batch(sizes: list[tuple[int, int]], seed: int) -> dict:
        """Build padded pixel_values like the HF processor, NaN in padding."""
        crops = [_phi3v_crop_count(h, w) for h, w in sizes]
        max_crops = max(crops)
        gen = torch.Generator(device=device).manual_seed(seed)
        pixel_values = torch.randn(
            (len(sizes), max_crops, 3, 336, 336),
            generator=gen,
            device=device,
            dtype=dtype,
        )
        for i, num_crops in enumerate(crops):
            if num_crops < max_crops:
                # Padded crop slots must never reach the graph or the output.
                pixel_values[i, num_crops:] = float("nan")
        # image_sizes stays on CPU, matching keep_on_cpu in the processor.
        image_sizes = torch.tensor(sizes, dtype=torch.int64)
        return {"pixel_values": pixel_values, "image_sizes": image_sizes}

    backends = ["TORCH_SDPA"]
    default_backend = current_platform.get_vit_attn_backend(head_size=64, dtype=dtype)
    if default_backend != AttentionBackendEnum.TORCH_SDPA:
        backends.append(default_backend.name)
    if HAS_TRITON and AttentionBackendEnum.TRITON_ATTN.name not in backends:
        supported = current_platform.get_supported_vit_attn_backends()
        if AttentionBackendEnum.TRITON_ATTN in supported:
            backends.append(AttentionBackendEnum.TRITON_ATTN.name)

    with torch.inference_mode():
        # Eager shapes: 336x672 -> 457 rows, 672x336 -> 469 rows.
        sdpa_m, _ = build("TORCH_SDPA")
        eager = sdpa_m.embed_multimodal(**make_batch([(336, 672), (672, 336)], 7))
        assert [tuple(t.shape) for t in eager] == [
            (457, hidden_size),
            (469, hidden_size),
        ]
        assert sdpa_m.get_max_frames_per_video() == 0
        cfg = sdpa_m.get_encoder_cudagraph_config()
        assert cfg.modalities == ["image"]
        assert cfg.buffer_keys == ["pixel_values"]
        assert cfg.out_hidden_size == hidden_size
        assert cfg.max_frames_per_video == 0

        last_model = None
        max_error = 0.0
        for backend in backends:
            m, vllm_cfg = build(backend)
            last_model = m
            assert m.get_encoder_cudagraph_config().modalities == ["image"]
            mgr = EncoderCudaGraphManager(
                vllm_config=vllm_cfg, device=device, dtype=dtype, model=m
            )
            assert mgr.token_budgets == budgets
            assert mgr.max_batch_size == 2
            assert mgr.get_num_graphs_to_capture() == len(budgets)
            assert mgr.supports_modality("image")
            assert not mgr.supports_modality("video")
            assert not mgr.supports_batch("image", {"image_embeds": torch.empty(0)})
            with graph_capture(device=device):
                mgr.capture(graph_pool=current_platform.graph_pool_handle())
            assert mgr.is_captured()
            assert sorted(mgr.budget_graphs["default"]) == budgets

            retained: list[tuple[torch.Tensor, torch.Tensor]] = []

            def check(
                kwargs: dict,
                *,
                hits: int,
                misses: int,
                expected_tokens: list[int],
                mgr=mgr,
                m=m,
                retained=retained,
            ) -> list[torch.Tensor]:
                nonlocal max_error
                before = mgr.get_cumulative_stats()
                actual = mgr.execute(kwargs)
                after = mgr.get_cumulative_stats()
                assert after["graph_hits"] - before["graph_hits"] == hits, (
                    expected_tokens,
                    after,
                )
                assert after["graph_misses"] - before["graph_misses"] == misses, (
                    expected_tokens,
                    after,
                )
                eager_kwargs = dict(kwargs)
                if not isinstance(eager_kwargs["image_sizes"], torch.Tensor):
                    eager_kwargs["image_sizes"] = torch.tensor(
                        eager_kwargs["image_sizes"], dtype=torch.int64
                    )
                reference = m.embed_multimodal(**eager_kwargs)
                assert len(actual) == len(reference) == len(expected_tokens)
                for out, ref, tokens in zip(
                    actual, reference, expected_tokens, strict=True
                ):
                    assert out.shape == ref.shape == (tokens, hidden_size)
                    assert torch.isfinite(out).all()
                    assert ref.abs().max() > 0
                    error = (out - ref).abs().max().item()
                    max_error = max(max_error, error)
                    torch.testing.assert_close(out, ref, rtol=0.016, atol=0.016)
                # Earlier outputs must not alias the shared graph buffers.
                for out, snapshot in retained:
                    torch.testing.assert_close(out, snapshot, rtol=0, atol=0)
                retained.extend((out, out.clone()) for out in actual)
                return actual

            # 1) Single image: 3 crops, 457 tokens -> budget 512 (3 crop slots).
            out_1x2 = check(
                make_batch([(336, 672)], 11),
                hits=1,
                misses=0,
                expected_tokens=[457],
            )

            # 2) Batch [336x672, 672x336]: 457 + 469 = 926 <= 1024, 2 items.
            #    The manager reorders descending (469 first) and scatters back.
            check(
                make_batch([(336, 672), (672, 336)], 23),
                hits=2,
                misses=0,
                expected_tokens=[457, 469],
            )

            # 3) Padded graph replay: 313 + 457 = 770 <= 1024; the NaN padded
            #    crops are dropped before replay, same as in eager fallback.
            check(
                make_batch([(336, 336), (336, 672)], 29),
                hits=2,
                misses=0,
                expected_tokens=[313, 457],
            )

            # 4) [336x336, 672x672]: 313 + 757 = 1070 > 1024 -> eager fallback
            #    per item; the padded NaN crops of image 0 are dropped.
            check(
                make_batch([(336, 336), (672, 672)], 37),
                hits=0,
                misses=2,
                expected_tokens=[313, 757],
            )

            # 5) Three 336x336 images: 939 tokens <= 1024 but item count 3 > 2.
            check(
                make_batch([(336, 336)] * 3, 41),
                hits=0,
                misses=3,
                expected_tokens=[313, 313, 313],
            )

            # 6) Recovery and shared-buffer tail isolation: exact 757-token graph
            #    (5 crops), then a small image in the 3-crop budget graph.
            out_big = check(
                make_batch([(672, 672)], 53),
                hits=1,
                misses=0,
                expected_tokens=[757],
            )
            out_small = check(
                make_batch([(336, 336)], 59),
                hits=1,
                misses=0,
                expected_tokens=[313],
            )

            # 7) Same 3-crop bucket as step 1 with fresh pixels: replay copies
            #    the new input and does not mutate step 1's output.
            out_1x2_new = check(
                make_batch([(336, 672)], 61),
                hits=1,
                misses=0,
                expected_tokens=[457],
            )
            assert not torch.allclose(
                out_1x2_new[0].float(), out_1x2[0].float(), atol=1e-2
            )
            assert not torch.allclose(
                out_small[0].float(), out_big[0].float()[:313], atol=1e-2
            )

            # 8) image_sizes as a Python list (pre-batching form) hits the graph
            #    and also exercises the eager fallback.
            list_single = make_batch([(336, 336)], 67)
            check(
                {
                    "pixel_values": list_single["pixel_values"],
                    "image_sizes": [[336, 336]],
                },
                hits=1,
                misses=0,
                expected_tokens=[313],
            )
            list_over = make_batch([(336, 336)] * 3, 71)
            check(
                {
                    "pixel_values": list_over["pixel_values"],
                    "image_sizes": [[336, 336]] * 3,
                },
                hits=0,
                misses=3,
                expected_tokens=[313, 313, 313],
            )

            # 9) Precomputed embeddings and empty input bypass the encoder.
            embeds = torch.randn((1, 5, hidden_size), device=device, dtype=dtype)
            bypass = m.embed_multimodal(image_embeds=embeds)
            assert torch.equal(bypass[0], embeds[0])
            assert len(m.embed_multimodal()) == 0

            # 10) pack_valid_crops drops padded slots exactly.
            padded = make_batch([(336, 336), (672, 672)], 73)
            packed = Phi3HDImageEmbedding.pack_valid_crops(
                padded["pixel_values"], padded["image_sizes"]
            )
            assert packed.shape == (2 + 5, 3, 336, 336)
            assert torch.isfinite(packed).all()

        # Non-UVA CPU-offloaded tower weights are not graph-safe.
        if last_model is not None:
            with gpu_sync_allowed():
                tower = last_model.vision_embed_tokens.img_processor.vision_model
                tower.encoder.layers[0].to("cpu")
            assert last_model.get_encoder_cudagraph_config().modalities == []


def _check_phi3v_encoder_outputs(worker, image_sizes):
    """Run processed images through the real Phi3V encoder graph manager."""
    import torch
    from PIL import Image

    from vllm.multimodal import MULTIMODAL_REGISTRY

    runner = worker.model_runner
    manager = runner.model_state.encoder_runner.cudagraph_manager
    assert manager is not None and manager.is_captured()
    assert list(manager.token_budgets) == [512, 1024]
    assert manager.max_batch_size == 2

    processor = MULTIMODAL_REGISTRY.create_processor(runner.model_config)
    prompt = (
        "<|user|>\n<|image_1|>\n<|image_2|>\n"
        "What is in this image?<|end|>\n<|assistant|>\n"
    )
    images = [
        Image.new("RGB", (width, height), color=(30 + 40 * i, 90, 180))
        for i, (width, height) in enumerate(image_sizes)
    ]
    processed = processor(
        prompt,
        mm_items=processor.info.parse_mm_data({"image": images}),
        hf_processor_mm_kwargs={},
    )
    kwargs = processed["mm_kwargs"].get_data(device=runner.device)
    assert kwargs["image_sizes"].shape == (2, 2)
    assert kwargs["pixel_values"].shape == (2, 5, 3, 336, 336)

    with torch.inference_mode():
        before = manager.get_cumulative_stats()
        actual = manager.execute(kwargs)
        after = manager.get_cumulative_stats()
        reference = runner.model.embed_multimodal(**kwargs)
    assert after["graph_hits"] - before["graph_hits"] == 2
    assert after["graph_misses"] - before["graph_misses"] == 0

    max_error = 0.0
    for out, ref in zip(actual, reference, strict=True):
        assert out.shape == ref.shape and torch.isfinite(out).all()
        max_error = max(max_error, (out.float() - ref.float()).abs().max().item())
        torch.testing.assert_close(out, ref, rtol=0.016, atol=0.016)
    return {
        "rows": [tuple(t.shape) for t in actual],
        "max_error": max_error,
        "stats": after,
    }


@pytest.mark.core_model
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Skip if not cuda or rocm"
)
def test_phi3v_encoder_cudagraph_outputs(vllm_runner, monkeypatch):
    """Real Phi-3.5-Vision config and processor: the HD transform runs
    outside the graph and both processed images replay vs. eager parity."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    with vllm_runner(
        "microsoft/Phi-3.5-vision-instruct",
        mm_encoder_only=True,
        trust_remote_code=True,
        load_format="dummy",
        dtype="float16",
        max_model_len=4096,
        max_num_seqs=1,
        enable_prefix_caching=False,
        limit_mm_per_prompt={"image": 2},
        compilation_config={
            "cudagraph_mode": "NONE",
            "cudagraph_mm_encoder": True,
            "encoder_cudagraph_token_budgets": [512, 1024],
            "encoder_cudagraph_max_vision_items_per_batch": 2,
        },
    ) as model:
        results = model.llm.collective_rpc(
            partial(
                _check_phi3v_encoder_outputs,
                image_sizes=[(672, 336), (336, 672)],
            )
        )
    for result in results:
        # Processed sizes are [336, 672] -> 457 rows and [672, 336] -> 469 rows.
        assert result["rows"] == [(457, 3072), (469, 3072)]
        assert result["stats"]["graph_hits"] == 2
        assert result["stats"]["graph_misses"] == 0
