# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import numpy as np
import pytest

from vllm.model_executor.models.wemm_video import (
    audio_timestamp_groups,
    get_wemm_mrope_input_positions,
    soundtrack_group_sizes,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import LruKeyReplicatedSenderCache
from vllm.multimodal.inputs import MultiModalFeatureSpec

from ....multimodal.utils import random_audio, random_video
from ...utils import build_model_context

MODEL = "tencent/WeMM-Video-2B"


@pytest.mark.parametrize(
    ("duration", "sizes", "stamps"),
    [
        # 34 tokens carry audio over 4 stamps; the padding goes to the last
        (3.3125, [8, 9, 8, 9 + 266], [0.0, 1.0, 2.0, 3.0]),
        (30.0, [10] * 30, [float(i) for i in range(30)]),
        # clips shorter than 1 s are padded to 1 s and get one stamp
        (0.5, [300], [0.0]),
    ],
)
def test_audio_timestamp_groups(duration, sizes, stamps):
    assert audio_timestamp_groups(300, 0.1, duration) == (sizes, stamps)


@pytest.mark.parametrize(
    ("num_tokens", "duration", "sizes"),
    [
        (40, 4.0, [10, 10, 10, 10]),
        # the silence padding the soundtrack's last segment goes last
        (100, 4.0, [10, 10, 10, 70]),
        # frames spread over a longer soundtrack take more tokens each
        (60, 6.0, [15, 15, 15, 15]),
    ],
)
def test_soundtrack_group_sizes(num_tokens, duration, sizes):
    assert (
        soundtrack_group_sizes(
            num_tokens,
            num_groups=4,
            num_frames=8,
            duration=duration,
            temporal_patch_size=2,
            window=0.1,
        )
        == sizes
    )


def _soundtrack_data(num_videos: int) -> dict[str, list]:
    rng = np.random.RandomState(0)
    data: dict[str, list] = {"video": [], "audio": []}
    for _ in range(num_videos):
        video = random_video(rng, min_frames=8, max_frames=9, min_wh=64, max_wh=65)
        metadata = {
            "total_num_frames": len(video),
            "fps": 2.0,
            "duration": len(video) / 2.0,
            "video_backend": "opencv",
            "frames_indices": list(range(len(video))),
            "do_sample_frames": False,
        }
        data["video"].append((video, metadata))
        data["audio"].append(random_audio(rng, min_len=64000, max_len=64001, sr=16000))
    return data


def test_audio_prompt():
    ctx = build_model_context(MODEL, limit_mm_per_prompt={"audio": 1})
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    tokenizer = processor.info.get_tokenizer()
    audio_token_id = processor.info.get_hf_config().audio_token_id
    # 31 s: two 30 s segments, one stamp per started second (0 to 30)
    audio = random_audio(np.random.RandomState(0), 31 * 16000, 31 * 16000 + 1, 16000)
    mm_items = processor.info.parse_mm_data({"audio": [audio]})
    prompt = tokenizer.encode("<|audio_start|><|audio_pad|><|audio_end|>")
    out = processor(prompt, mm_items=mm_items, hf_processor_mm_kwargs={})
    ids = out["prompt_token_ids"]
    assert ids.count(audio_token_id) == 600
    text = tokenizer.decode(ids)
    assert text.startswith("<|audio_start|><0.0 seconds><|audio_pad|>")
    assert "<30.0 seconds>" in text and "<31.0 seconds>" not in text
    assert text.endswith("<|audio_pad|><|audio_end|>")
    (placeholder,) = out["mm_placeholders"]["audio"]
    assert placeholder.get_num_embeds() == 600


@pytest.mark.parametrize("num_videos", [1, 2])
@pytest.mark.parametrize("standalone_clip", [False, True])
def test_soundtrack_without_placeholder(num_videos, standalone_clip):
    """With `use_audio_in_video` the chat parser adds each video's soundtrack
    as the audio item right after it, and the openai content format puts no
    placeholder for it in the prompt. The processor adds one after each video;
    a standalone clip keeps its own placeholder."""
    num_audios = num_videos + standalone_clip
    ctx = build_model_context(
        MODEL,
        limit_mm_per_prompt={"image": 0, "video": num_videos, "audio": num_audios},
        mm_processor_cache_gb=1,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    tokenizer = processor.info.get_tokenizer()
    config = processor.info.get_hf_config()
    video, audio = config.video_token_id, config.audio_token_id
    data = _soundtrack_data(num_videos)
    if standalone_clip:
        data["audio"].append(random_audio(np.random.RandomState(1), 8000, 8001, 16000))
    mm_items = processor.info.parse_mm_data(data)

    def run(prompt: str, cache=None):
        return processor(
            tokenizer.encode(prompt),
            mm_items=mm_items,
            hf_processor_mm_kwargs={"use_audio_in_video": True},
            cache=cache,
        )

    video_placeholder = "<|vision_start|><|video_pad|><|vision_end|>"
    audio_placeholder = "<|audio_start|><|audio_pad|><|audio_end|>"
    explicit = (video_placeholder + audio_placeholder) * num_videos
    explicit += audio_placeholder * standalone_clip
    out = run(explicit)
    expected = out["prompt_token_ids"]
    # each soundtrack sits inside its video's frame groups, with the tokens of
    # its whole 30 s segment
    spans = [(p.offset, p.offset + p.length) for p in out["mm_placeholders"]["video"]]
    assert len(spans) == num_videos
    for start, end in spans:
        assert expected[start:end].count(audio) == 300
        assert expected[start:end].count(video) > 0
    # a standalone clip keeps its own span after the videos
    assert (audio in expected[spans[-1][1] :]) == standalone_clip
    audio_spans = out["mm_placeholders"]["audio"]
    assert [p.get_num_embeds() for p in audio_spans[:num_videos]] == [300] * num_videos

    cache = LruKeyReplicatedSenderCache(ctx.model_config)
    chat_prompt = video_placeholder * num_videos
    chat_prompt += audio_placeholder * standalone_clip
    for _ in range(2):  # cache miss, then cache hit
        assert run(chat_prompt, cache)["prompt_token_ids"] == expected


def test_mrope_positions_with_soundtrack():
    """Each frame group is a grid at its first video token; its soundtrack
    tokens take text positions from the grid's start plus its larger side."""
    ctx = build_model_context(MODEL, limit_mm_per_prompt={"video": 1, "audio": 1})
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    tokenizer = processor.info.get_tokenizer()
    config = processor.info.get_hf_config()
    out = processor(
        tokenizer.encode("<|vision_start|><|video_pad|><|vision_end|>"),
        mm_items=processor.info.parse_mm_data(_soundtrack_data(1)),
        hf_processor_mm_kwargs={"use_audio_in_video": True},
    )
    ids = out["prompt_token_ids"]
    features = [
        MultiModalFeatureSpec(
            data=out["mm_kwargs"][modality][0],
            modality=modality,
            identifier=modality,
            mm_position=placeholders[0],
        )
        for modality, placeholders in out["mm_placeholders"].items()
    ]
    positions, _ = get_wemm_mrope_input_positions(ids, features, config)
    _, h, w = (out["mm_kwargs"]["video"][0]["video_grid_thw"].data // 2).tolist()
    first_video = ids.index(config.video_token_id)
    first_audio = ids.index(config.audio_token_id)
    assert first_audio == first_video + h * w
    start = positions[0, first_video].item()
    assert positions[:, first_video + h * w - 1].tolist() == [
        start,
        start + h - 1,
        start + w - 1,
    ]
    assert positions[:, first_audio].tolist() == [start + max(h, w)] * 3
