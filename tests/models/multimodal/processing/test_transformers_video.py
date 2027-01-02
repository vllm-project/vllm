# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import numpy as np
import pytest
import torch
import transformers
from packaging.version import Version
from PIL import Image
from transformers import Qwen3VLVideoProcessor

from vllm.config import ModelConfig
from vllm.exceptions import VLLMValidationError
from vllm.model_executor.models.transformers.multimodal import (
    MultiModalProcessingInfo,
    MultiModalProcessor,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import MultiModalProcessorOnlyCache

VIDEO_MODEL_SETTINGS = {
    "Qwen/Qwen3-VL-2B-Instruct": {
        "prompt": (
            "<|im_start|>user\n"
            "<|vision_start|><|video_pad|><|vision_end|>"
            "Describe this video.<|im_end|>\n"
            "<|im_start|>assistant\n"
        ),
    },
    "llava-hf/llava-onevision-qwen2-0.5b-ov-hf": {
        "prompt": (
            "<|im_start|>user <video>\nDescribe this video.<|im_end|>"
            "<|im_start|>assistant\n"
        ),
    },
    "CohereLabs/North-Micro-Vision-Instruct": {
        "prompt": (
            "<BOS_TOKEN><|START_OF_TURN_TOKEN|><|USER_TOKEN|>"
            "<|VISION_START|><|VIDEO_PAD|><|VISION_END|>Describe this video."
            "<|END_OF_TURN_TOKEN|><|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>"
        ),
    },
    "Qwen/Qwen2.5-VL-3B-Instruct": {
        "prompt": (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n"
            "<|vision_start|><|video_pad|><|vision_end|>"
            "Describe this video.<|im_end|>\n"
            "<|im_start|>assistant\n"
        ),
    },
}


def _video(
    num_frames: int = 8,
    seed: int = 0,
    fps: float = 1.0,
    do_sample_frames: bool = False,
) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    frames = rng.integers(256, size=(num_frames, 64, 64, 3), dtype=np.uint8)
    metadata = {
        "fps": fps,
        "total_num_frames": num_frames,
        "frames_indices": list(range(num_frames)),
        "do_sample_frames": do_sample_frames,
    }
    return frames, metadata


def _hf_video_kwargs(*videos):
    return {
        "videos": [frames for frames, _ in videos],
        "video_metadata": [
            {k: v for k, v in metadata.items() if k != "do_sample_frames"}
            for _, metadata in videos
        ],
        "do_sample_frames": videos[0][1]["do_sample_frames"],
    }


@pytest.mark.parametrize("model_id", list(VIDEO_MODEL_SETTINGS))
def test_video_multimodal_processor(model_id):
    mm_processor = MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(model=model_id, model_impl="transformers")
    )
    hf_processor = mm_processor.info.get_hf_processor()

    video = _video()
    frames, _ = video
    result = mm_processor(
        prompt=VIDEO_MODEL_SETTINGS[model_id]["prompt"],
        mm_items=mm_processor.info.parse_mm_data({"video": video}),
        hf_processor_mm_kwargs={},
    )

    hf_inputs = hf_processor(
        text=VIDEO_MODEL_SETTINGS[model_id]["prompt"],
        **_hf_video_kwargs(video),
        return_mm_token_type_ids=True,
        return_tensors="pt",
    )
    assert result["prompt_token_ids"] == hf_inputs["input_ids"][0].tolist()

    (placeholder,) = result["mm_placeholders"]["video"]
    (num_video_tokens,) = hf_processor._get_num_multimodal_tokens(
        video_sizes=[frames.shape[:3]]
    )["num_video_tokens"]
    assert placeholder.get_num_embeds() == num_video_tokens
    assert placeholder.get_num_embeds() == int(
        (hf_inputs["mm_token_type_ids"] == 2).sum()
    )

    (item,) = result["mm_kwargs"]["video"]
    assert item is not None
    if "second_per_grid_ts" in hf_inputs:
        assert torch.allclose(
            item["second_per_grid_ts"].data.float(),
            hf_inputs["second_per_grid_ts"].float(),
        )
    pixel_values_videos = item["pixel_values_videos"].data
    assert isinstance(pixel_values_videos, torch.Tensor)
    rows = pixel_values_videos.shape[0]
    if "video_grid_thw" in item:
        num_video_patches = item["num_video_patches"].data
        assert isinstance(num_video_patches, torch.Tensor)
        assert rows == int(num_video_patches)
    else:
        assert rows == len(frames)


@pytest.mark.parametrize("model_id", list(VIDEO_MODEL_SETTINGS))
def test_video_multiple_inputs(model_id):
    """Multiple videos per prompt are each detected as a separate placeholder
    and multi-modal item by the Transformers modeling backend."""
    mm_processor = MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(model=model_id, model_impl="transformers")
    )
    hf_processor = mm_processor.info.get_hf_processor()

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video"},
                {"type": "video"},
                {"type": "text", "text": "Compare these videos."},
            ],
        }
    ]
    prompt = hf_processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    videos = [_video(8, seed=0), _video(8, seed=1)]
    result = mm_processor(
        prompt=prompt,
        mm_items=mm_processor.info.parse_mm_data({"video": videos}),
        hf_processor_mm_kwargs={},
    )

    assert len(result["mm_placeholders"]["video"]) == 2
    assert len(result["mm_kwargs"]["video"]) == 2
    hf_inputs = hf_processor(
        text=prompt, **_hf_video_kwargs(*videos), return_tensors="pt"
    )
    assert result["prompt_token_ids"] == hf_inputs["input_ids"][0].tolist()


def test_video_fields_not_claimed_by_image():
    """A prompt holding an image and a video keeps the fields of each on its own
    modality, so the image branch does not claim the video processor's outputs."""
    model_id = "Qwen/Qwen3-VL-2B-Instruct"
    mm_processor = MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(model=model_id, model_impl="transformers")
    )

    result = mm_processor(
        prompt=(
            "<|vision_start|><|image_pad|><|vision_end|> and "
            "<|vision_start|><|video_pad|><|vision_end|> What do these show?"
        ),
        mm_items=mm_processor.info.parse_mm_data(
            {"image": _video()[0][0], "video": _video()}
        ),
        hf_processor_mm_kwargs={},
    )

    (image_item,) = result["mm_kwargs"]["image"]
    (video_item,) = result["mm_kwargs"]["video"]
    assert image_item is not None
    assert video_item is not None
    assert {"pixel_values", "image_grid_thw"} <= set(image_item.keys())
    assert {"pixel_values_videos", "video_grid_thw"} <= set(video_item.keys())
    assert len(result["mm_placeholders"]["image"]) == 1
    assert len(result["mm_placeholders"]["video"]) == 1


def test_repeated_video_hits_the_processor_cache():
    """Check that mm caching is actually working."""
    model_config = ModelConfig(
        model="Qwen/Qwen3-VL-2B-Instruct", model_impl="transformers"
    )
    assert model_config.multimodal_config is not None
    model_config.multimodal_config.mm_processor_cache_gb = 4
    mm_processor = MULTIMODAL_REGISTRY.create_processor(model_config)
    cache = MultiModalProcessorOnlyCache(model_config)
    video = _video()

    def process():
        return mm_processor(
            prompt=VIDEO_MODEL_SETTINGS["Qwen/Qwen3-VL-2B-Instruct"]["prompt"],
            mm_items=mm_processor.info.parse_mm_data({"video": video}),
            hf_processor_mm_kwargs={},
            cache=cache,
        )

    first, second = process(), process()

    assert cache.make_stats().hits > 0
    assert first["prompt_token_ids"] == second["prompt_token_ids"]
    assert first["mm_hashes"] == second["mm_hashes"]


def test_video_unsupported_when_processor_cannot_count_tokens(monkeypatch):
    """A processor that cannot count video tokens is served as image-only."""
    monkeypatch.delattr(Qwen3VLVideoProcessor, "get_num_of_video_patches")
    mm_processor = MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(model="Qwen/Qwen3-VL-2B-Instruct", model_impl="transformers")
    )

    assert "video" not in mm_processor.info.get_supported_mm_limits()


def test_merged_token_fields_split_per_video():
    """VideoLLaMA3's compression mask has one row per merged token, not per patch."""
    mm_processor = MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(model="vllm/VideoLLaMA3-2B-Image-HF", model_impl="transformers")
    )

    result = mm_processor(
        prompt="<|im_start|>user\n<|video_pad|>\n<|video_pad|>\nDescribe.<|im_end|>\n",
        mm_items=mm_processor.info.parse_mm_data({"video": [_video(8), _video(4)]}),
        hf_processor_mm_kwargs={},
    )

    items = result["mm_kwargs"]["video"]
    assert all(item is not None for item in items)
    assert [
        len(item["video_compression_mask"].data) for item in items if item is not None
    ] == [
        128,
        64,
    ]


def test_video_sampled_by_processor():
    """Frames left for the processor to sample yield the tokens HF does."""
    model_id = "Qwen/Qwen3-VL-2B-Instruct"
    mm_processor = MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(model=model_id, model_impl="transformers")
    )
    hf_processor = mm_processor.info.get_hf_processor()
    prompt = VIDEO_MODEL_SETTINGS[model_id]["prompt"]
    video = _video(64, fps=30.0, do_sample_frames=True)

    result = mm_processor(
        prompt=prompt,
        mm_items=mm_processor.info.parse_mm_data({"video": video}),
        hf_processor_mm_kwargs={},
    )
    hf_inputs = hf_processor(
        text=prompt,
        **_hf_video_kwargs(video),
        return_mm_token_type_ids=True,
        return_tensors="pt",
    )

    assert result["prompt_token_ids"] == hf_inputs["input_ids"][0].tolist()
    (placeholder,) = result["mm_placeholders"]["video"]
    assert placeholder.get_num_embeds() == int(
        (hf_inputs["mm_token_type_ids"] == 2).sum()
    )


@pytest.mark.parametrize("model_id", list(VIDEO_MODEL_SETTINGS))
def test_dummy_video_has_the_most_tokens(model_id):
    """Profiling must build a dummy video with exactly the most tokens a video
    can produce, or memory is under- or over-reserved."""
    mm_processor = MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(model=model_id, model_impl="transformers")
    )
    info = mm_processor.info
    assert isinstance(info, MultiModalProcessingInfo)
    seq_len = info.ctx.model_config.max_model_len

    result = mm_processor.get_dummy_mm_inputs({"video": 1})

    (placeholder,) = result["mm_placeholders"]["video"]
    max_tokens = info.get_max_video_tokens(seq_len, {"video": 1})
    assert placeholder.get_num_embeds() == max_tokens
    # Shrinking the dummy frames must never cost tokens
    num_frames = info.get_num_frames_with_most_features(seq_len, 1)
    (huge_frame_tokens,) = info.get_hf_processor()._get_num_multimodal_tokens(
        video_sizes=[[num_frames, 10_000, 10_000]]
    )["num_video_tokens"]
    assert max_tokens >= huge_frame_tokens


IMAGE = Image.new("RGB", (896, 896))
# Qwen2.5-VL counts 256 tokens for `IMAGE` with this `size`, 1024 by default
SMALL_SIZE = {"size": {"shortest_edge": 3136, "longest_edge": 200704}}


@pytest.mark.skipif(
    Version(transformers.__version__) < Version("5.25.0.dev0"),
    reason="The check needs Transformers 5.25 (huggingface/transformers#50706)",
)
@pytest.mark.parametrize(
    "model_id, modality, item, max_model_len, server_kwargs, request_kwargs",
    [
        # 1569 tokens per video
        ("llava-hf/llava-onevision-qwen2-0.5b-ov-hf", "video", _video(), 2000, {}, {}),
        # The processor keeps 8 of the 32 frames: 16 tokens, where all would count 64
        (
            "Qwen/Qwen3-VL-2B-Instruct",
            "video",
            _video(32, fps=8.0, do_sample_frames=True),
            24,
            {},
            {},
        ),
        ("Qwen/Qwen2.5-VL-3B-Instruct", "image", IMAGE, 400, SMALL_SIZE, {}),
        ("Qwen/Qwen2.5-VL-3B-Instruct", "image", IMAGE, 400, {}, SMALL_SIZE),
    ],
    ids=["video", "sampled_video", "server_kwargs", "request_kwargs"],
)
def test_media_over_max_model_len_rejected(
    model_id, modality, item, max_model_len, server_kwargs, request_kwargs
):
    """One item fits `max_model_len` and two are rejected by their count, except when
    profiling."""
    mm_processor = MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(
            model=model_id,
            model_impl="transformers",
            max_model_len=max_model_len,
            mm_processor_kwargs=server_kwargs,
        )
    )

    def process(num_items):
        mm_processor(
            prompt=mm_processor.dummy_inputs.get_dummy_text({modality: num_items}),
            mm_items=mm_processor.info.parse_mm_data({modality: [item] * num_items}),
            hf_processor_mm_kwargs=request_kwargs,
        )

    process(1)
    with pytest.raises(VLLMValidationError, match="images and videos alone need"):
        process(2)
    mm_processor.get_dummy_mm_inputs({modality: 2})


def test_processor_that_cannot_count_is_not_rejected(monkeypatch):
    """MiniCPM-V 4.6's processor has no `_get_num_multimodal_tokens`."""
    mm_processor = MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(model="Qwen/Qwen2.5-VL-3B-Instruct", model_impl="transformers")
    )
    assert isinstance(mm_processor, MultiModalProcessor)
    monkeypatch.setattr(mm_processor.info, "get_hf_processor", lambda **_: object())
    mm_processor._validate_num_mm_tokens({"images": [IMAGE]}, {})
