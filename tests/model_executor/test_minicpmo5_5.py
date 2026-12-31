# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest
import regex as re
from PIL import Image

from tests.models.registry import HF_EXAMPLE_MODELS
from vllm.assets.audio import AudioAsset
from vllm.model_executor.models.minicpmo5_5 import MiniCPMO5_5
from vllm.multimodal.utils import encode_audio_url
from vllm.sampling_params import SamplingParams
from vllm.transformers_utils.utils import maybe_model_redirect


def _resolve_model(model_id: str) -> str:
    resolved = maybe_model_redirect(model_id)
    if resolved == model_id:
        HF_EXAMPLE_MODELS.find_hf_info(model_id).check_available_online(on_fail="skip")
    return resolved


def test_minicpmo_version_dispatch():
    """A shared HF architecture must not share model capabilities across versions."""
    from transformers import Qwen3_5MoeTextConfig

    from tests.config_utils import create_test_model_config
    from vllm.model_executor.model_loader.utils import get_model_cls
    from vllm.model_executor.models.minicpmo import MiniCPMO

    backbone = Qwen3_5MoeTextConfig(architectures=["MiniCPMO"])
    for overrides, expected in (
        ({}, MiniCPMO),
        ({"version": "4.5"}, MiniCPMO),
        ({"text_model_type": backbone.model_type}, MiniCPMO5_5),
        ({"version": "2.6"}, MiniCPMO),
    ):
        config = create_test_model_config(
            backbone, hf_overrides={"model_type": "minicpmo", **overrides}
        )
        assert config.architecture == expected.__name__
        assert config.is_hybrid is (expected is MiniCPMO5_5)
        assert get_model_cls(config) is expected


@pytest.mark.parametrize("model_id", ["openbmb/MiniCPM-o-4_5", "openbmb/MiniCPM-o-5_5"])
def test_minicpmo_audio_prompt(model_id):
    """Non-streaming chat wraps a multi-second clip in one pair of markers."""
    from vllm.config import ModelConfig
    from vllm.multimodal import MULTIMODAL_REGISTRY

    config = ModelConfig(model=_resolve_model(model_id), trust_remote_code=True)
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    audio = np.zeros(33600, dtype=np.float32)  # 2.1 seconds at 16 kHz
    result = processor(
        "(<audio>./</audio>)",
        mm_items=processor.info.parse_mm_data({"audio": [audio]}),
        hf_processor_mm_kwargs={},
    )
    tokenizer = processor.info.get_tokenizer()
    expected = "<|audio_start|>" + "<unk>" * 21 + "<|audio_end|>"
    assert result["prompt_token_ids"] == tokenizer.encode(
        expected, add_special_tokens=False
    )


def test_minicpmo5_5_chat_video():
    """Render video inline without passing a video part to the HF template."""
    from vllm.config import DeviceConfig, ModelConfig, VllmConfig
    from vllm.multimodal.utils import encode_video_url
    from vllm.renderers.params import ChatParams
    from vllm.renderers.registry import renderer_from_config

    model = ModelConfig(
        model=_resolve_model("openbmb/MiniCPM-o-5_5"),
        trust_remote_code=True,
        enforce_eager=True,
    )
    config = VllmConfig(model_config=model, device_config=DeviceConfig(device="cpu"))
    renderer = renderer_from_config(config)
    url = encode_video_url(np.zeros((3, 224, 224, 3), dtype=np.uint8))
    try:
        _, prompt = renderer.render_messages(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Before"},
                        {"type": "video_url", "video_url": {"url": url}},
                        {"type": "text", "text": "After"},
                    ],
                }
            ],
            ChatParams(chat_template_kwargs={"tokenize": False}),
        )
        assert "Before\n<|video_pad|>\nAfter" in prompt["prompt"]
    finally:
        renderer.shutdown()


def test_minicpmo5_5_weight_mapping():
    """Load the vision merger outside the tower and skip the TTS weights."""
    mapper = MiniCPMO5_5.hf_to_vllm_mapper
    assert mapper.apply_list(
        [
            "llm.model.layers.0.mlp.experts.gate_up_proj",
            "resampler.mlp.0.linear_2.weight",
            "vpm.vit_merger.linear_1.weight",
            "vpm.vit_merger.self_attn.qkv_proj.weight",
            "vpm.encoder.layers.0.layer_norm1.weight",
            "audio_projection_layer.linear1.weight",
            "tts.emb_text.weight",
        ]
    ) == [
        "language_model.model.layers.0.mlp.experts.gate_up_proj",
        "merger.mlp.0.linear_2.weight",
        "vit_merger.linear_1.weight",
        "vit_merger.self_attn.qkv_proj.weight",
        "vpm.encoder.layers.0.layer_norm1.weight",
        "audio_projection_layer.linear1.weight",
    ]


def test_minicpmo5_5_mixed_audio_image(vllm_runner):
    """Audio before an image must not displace the visual embeddings."""
    model = _resolve_model("openbmb/MiniCPM-o-5_5")
    audio = AudioAsset("mary_had_lamb").audio_and_sample_rate
    image = Image.new("RGB", (448, 448), color="red")
    question = "What color is the image? Reply with one English word."
    with vllm_runner(
        model,
        trust_remote_code=True,
        enforce_eager=True,
        moe_backend="triton",
        enable_chunked_prefill=True,
        max_model_len=4096,
        max_num_seqs=2,
        gpu_memory_utilization=0.94,
        limit_mm_per_prompt={"image": 1, "audio": 1, "video": 0},
    ) as runner:
        outputs = runner.llm.generate(
            {
                "prompt": (
                    "<|im_start|>user\n(<audio>./</audio>)\n"
                    f"{question}\n<|image_pad|>"
                    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                ),
                "multi_modal_data": {"audio": audio, "image": image},
                "mm_processor_kwargs": {"downsample_mode": "4x"},
            },
            SamplingParams(temperature=0, max_tokens=16),
        )
        content = [
            {"type": "audio_url", "audio_url": {"url": encode_audio_url(*audio)}},
            {"type": "text", "text": question},
            {"type": "image_pil", "image_pil": image},
        ]
        chat = runner.llm.chat(
            [{"role": "user", "content": content}],
            mm_processor_kwargs={"downsample_mode": "4x"},
            sampling_params=SamplingParams(temperature=0, max_tokens=1),
        )
        assert chat[0].prompt_token_ids == outputs[0].prompt_token_ids
        transcript = runner.llm.generate(
            {
                "prompt": (
                    "<|im_start|>user\n(<audio>./</audio>)\n"
                    "Transcribe the audio in English."
                    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                ),
                "multi_modal_data": {"audio": audio},
            },
            SamplingParams(temperature=0, max_tokens=64),
        )
        tokenizer = runner.llm.get_tokenizer()
        prompt_ids = transcript[0].prompt_token_ids
        assert prompt_ids is not None
        for marker in ("<|audio_start|>", "<|audio_end|>"):
            marker_id = tokenizer.convert_tokens_to_ids(marker)
            assert prompt_ids.count(marker_id) == 1
    assert re.search(r"\bred\b", outputs[0].outputs[0].text.lower())
    assert "little lamb" in transcript[0].outputs[0].text.lower()


def test_minicpmo5_5_image_and_video_normalization():
    """Images and video frames must reach the vision tower normalized."""
    import torch

    from vllm.config import ModelConfig
    from vllm.multimodal import MULTIMODAL_REGISTRY

    config = ModelConfig(
        model=_resolve_model("openbmb/MiniCPM-o-5_5"), trust_remote_code=True
    )
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    image = Image.new("RGB", (448, 448), color="red")
    media = {"image": [image], "video": [np.stack([image, image])]}
    result = processor(
        "<|image_pad|><|video_pad|>", mm_items=processor.info.parse_mm_data(media)
    )
    outputs = result["mm_kwargs"].get_data()
    for key in ("pixel_values", "video_pixel_values"):
        pixels = outputs[key][0]
        assert isinstance(pixels, torch.Tensor)
        assert pixels[0, :, 0, 0].tolist() == [1.0, -1.0, -1.0]


def test_minicpmo5_5_4x_resize_uses_four_patch_alignment():
    """4x changes embedding count but keeps the same resized pixels as 16x."""
    from vllm.model_executor.models.minicpmo5_5 import MiniCPMO5_5ImageProcessor

    processor = MiniCPMO5_5ImageProcessor(patch_size=14, scale_resolution=448)
    image = Image.new("RGB", (104, 27))
    for mode in ("4x", "16x"):
        out = processor([image], downsample_mode=mode, return_tensors="pt")
        assert out["target_sizes"].tolist() == [[16, 64]]


@pytest.mark.parametrize("num_frames", [4, 1])
def test_minicpmo5_5_video_metadata_only_matches_raw_prompt(num_frames):
    """EC consumers must accept metadata-only video parts with frame dims intact."""
    from vllm.config import ModelConfig
    from vllm.multimodal import MULTIMODAL_REGISTRY
    from vllm.renderers.chat_utils import parse_chat_messages

    model_id = _resolve_model("openbmb/MiniCPM-o-5_5")
    e_config = ModelConfig(
        model=model_id,
        trust_remote_code=True,
        limit_mm_per_prompt={"video": 1},
    )
    e_processor = MULTIMODAL_REGISTRY.create_processor(e_config)
    frames = np.zeros((num_frames, 480, 640, 3), dtype=np.uint8)
    prompt = e_processor.dummy_inputs.get_dummy_text({"video": 1})
    raw = e_processor(
        prompt, mm_items=e_processor.info.parse_mm_data({"video": [frames]})
    )
    video_sizes = raw["mm_kwargs"]["video"][0]["video_image_sizes"].data.tolist()

    c_config = ModelConfig(
        model=model_id,
        trust_remote_code=True,
        limit_mm_per_prompt={"video": 1},
        enable_mm_embeds=True,
    )
    c_config.multimodal_config.allow_missing_mm_embeddings = True
    c_processor = MULTIMODAL_REGISTRY.create_processor(c_config)
    assert c_processor.info.get_data_parser().allow_missing_mm_embeddings is True

    _, mm_data, _ = parse_chat_messages(
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video_embeds",
                        "video_embeds": {"video_image_sizes": video_sizes},
                    }
                ],
            }
        ],
        c_config,
        "string",
        mm_processor=c_processor,
    )
    rebuilt = c_processor(prompt, mm_items=c_processor.info.parse_mm_data(mm_data))
    assert rebuilt["prompt_token_ids"] == raw["prompt_token_ids"]
