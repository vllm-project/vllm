# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from http import HTTPStatus
from io import BytesIO

import pytest
import requests
import torch

import vllm.envs as envs
from tests.multimodal.utils import create_long_gop_video
from vllm.config import ModelConfig
from vllm.connections import MediaFetchDeadlineExceededError
from vllm.entrypoints.serve.exception_handling.error_response import (
    create_error_response,
)
from vllm.exceptions import VLLMUnprocessableEntityError, VLLMValidationError
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.media.connector import MediaConnector
from vllm.multimodal.processing import BaseProcessingInfo, context
from vllm.renderers.chat_utils import parse_chat_messages
from vllm.renderers.chat_utils.types import (
    ChatCompletionContentPartAudioParam,
    ChatCompletionContentPartVideoParam,
)
from vllm.utils.serial_utils import tensor2base64

from .utils import assert_mm_data_inputs, media_part

QWEN25OMNI_MODEL_ID = "Qwen/Qwen2.5-Omni-7B"


def test_parse_chat_messages_checks_video_audio_limit_before_url_loading(
    parse_messages,
):
    model_config = ModelConfig(
        QWEN25OMNI_MODEL_ID,
        runner="generate",
        limit_mm_per_prompt={"video": 1, "audio": 0},
        allowed_media_domains=["allowed.example"],
    )
    # This URL cannot reach the network even if the connector is called.
    video = media_part("video_url", {"url": "https://other.example/video.mp4"})

    with pytest.raises(VLLMValidationError, match="At most 0 audio"):
        parse_messages(
            [{"role": "user", "content": [video]}],
            model_config,
            mm_processor_kwargs={"load_audio_from_video": True},
        )


@pytest.fixture(scope="function")
def qwen25omni_model_config_image_embeds():
    return ModelConfig(
        QWEN25OMNI_MODEL_ID,
        runner="generate",
        limit_mm_per_prompt={"image": 2},
        enable_mm_embeds=True,
    )


@pytest.fixture(scope="function")
def qwen25omni_model_config_video_embeds():
    return ModelConfig(
        QWEN25OMNI_MODEL_ID,
        runner="generate",
        limit_mm_per_prompt={"video": 2},
        enable_mm_embeds=True,
    )


@pytest.fixture(scope="function")
def qwen25omni_model_config_mm_interleaved():
    return ModelConfig(
        QWEN25OMNI_MODEL_ID,
        runner="generate",
        interleave_mm_strings=True,
        limit_mm_per_prompt={
            "image": 2,
            "audio": 1,
            "video": 1,
        },
    )


@pytest.mark.parametrize(
    ("parameter", "load_audio_from_video"),
    [("audio_url", False), ("video_url", False), ("video_url", True)],
    ids=["audio", "video", "video-soundtrack"],
)
def test_parse_chat_messages_media_deadline_reports_url_field(
    qwen25omni_model_config_mm_interleaved: ModelConfig,
    monkeypatch: pytest.MonkeyPatch,
    parameter: str,
    load_audio_from_video: bool,
) -> None:
    part: ChatCompletionContentPartAudioParam | ChatCompletionContentPartVideoParam
    if parameter == "audio_url":
        part = {
            "type": "audio_url",
            "audio_url": {"url": "https://media.invalid/audio"},
        }
    else:
        part = {
            "type": "video_url",
            "video_url": {"url": "https://media.invalid/video"},
        }

    video_response = None
    if load_audio_from_video:
        # Decode a valid video first, then time out fetching its soundtrack.
        video_response = requests.Response()
        video_response.status_code = HTTPStatus.OK
        video_response.raw = BytesIO(create_long_gop_video(num_frames=2))

    def fetch(*args: object, **kwargs: object) -> requests.Response:
        nonlocal video_response
        if video_response is not None:
            response, video_response = video_response, None
            return response
        raise MediaFetchDeadlineExceededError("Media fetch exceeded its time limit")

    monkeypatch.setattr(envs, "VLLM_MEDIA_CACHE", "")
    monkeypatch.setattr(requests.Session, "send", fetch)

    with pytest.raises(VLLMUnprocessableEntityError) as exc_info:
        parse_chat_messages(
            [{"role": "user", "content": [part]}],
            qwen25omni_model_config_mm_interleaved,
            content_format="string",
            mm_processor_kwargs={"load_audio_from_video": load_audio_from_video},
            mm_processor=MULTIMODAL_REGISTRY.create_processor(
                qwen25omni_model_config_mm_interleaved
            ),
        )

    error = create_error_response(exc_info.value).error
    assert error.code == HTTPStatus.UNPROCESSABLE_ENTITY
    assert error.param == parameter
    assert "Media fetch exceeded its time limit" in error.message


def test_parse_chat_messages_empty_video_embeds_with_uuid(
    qwen25omni_model_config_video_embeds,
    parse_messages,
):
    """Test video_embeds with UUID (no actual embeds data)."""
    content = [
        {"type": "text", "text": "Describe this video"},
        media_part("video_embeds", None, "video_123"),
    ]

    _, mm_data, mm_uuids = parse_messages(
        [{"role": "user", "content": content}], qwen25omni_model_config_video_embeds
    )

    assert mm_data == {"video": [None]}
    assert mm_uuids == {"video": ["video_123"]}


def test_parse_chat_messages_video_embeds_with_string(
    qwen25omni_model_config_video_embeds, parse_messages
):
    """Test video_embeds with base64 string embedding data."""
    hidden_size = qwen25omni_model_config_video_embeds.get_inputs_embeds_size()
    video_embeds = torch.randn(1, 128, hidden_size)
    content = [
        {"type": "text", "text": "Describe this video"},
        media_part("video_embeds", tensor2base64(video_embeds)),
    ]

    _, mm_data, mm_uuids = parse_messages(
        [{"role": "user", "content": content}], qwen25omni_model_config_video_embeds
    )

    assert torch.equal(mm_data["video"], video_embeds)
    assert mm_uuids == {"video": [None]}


def test_parse_chat_messages_video_and_video_embeds_mixed(
    qwen25omni_model_config_video_embeds, parse_messages, video_url
):
    """Test that mixing raw video and video_embeds is rejected."""
    content = [
        media_part("video_url", {"url": video_url}),
        media_part("video_embeds", None, "x"),
    ]

    with pytest.raises(VLLMValidationError, match="Mixing raw video"):
        parse_messages(
            [{"role": "user", "content": content}], qwen25omni_model_config_video_embeds
        )


@pytest.mark.parametrize("count", [0, 1])
def test_parse_chat_messages_video_embeds_disabled_modality(parse_messages, count):
    model_config = ModelConfig(
        QWEN25OMNI_MODEL_ID,
        runner="generate",
        limit_mm_per_prompt={"video": {"count": count, "allow_embeds": False}},
        enable_mm_embeds=True,
    )
    content = [media_part("video_embeds", None, "x")]

    with pytest.raises(VLLMValidationError, match="`video_embeds` inputs are disabled"):
        parse_messages([{"role": "user", "content": content}], model_config)


@pytest.mark.parametrize(
    "encode_grid", [tensor2base64, torch.Tensor.tolist], ids=["base64", "json"]
)
def test_parse_chat_messages_multiple_dict_image_embeds(
    qwen25omni_model_config_image_embeds, parse_messages, encode_grid
):
    """Test that multiple dictionaries for image_embeds is handled without errors."""
    hidden_size = qwen25omni_model_config_image_embeds.get_inputs_embeds_size()
    image_embeds = torch.randn(2 * 220, hidden_size)
    image_grid_thw = torch.tensor([[1, 22, 40], [1, 22, 40]])
    images = [
        media_part(
            "image_embeds",
            {
                "image_embeds": tensor2base64(embeds),
                "image_grid_thw": encode_grid(grid_thw),
            },
        )
        for embeds, grid_thw in zip(image_embeds.chunk(2), image_grid_thw)
    ]
    content = [*images, {"type": "text", "text": "Describe these two images."}]

    conversation, mm_data, mm_uuids = parse_messages(
        [{"role": "user", "content": content}], qwen25omni_model_config_image_embeds
    )

    assert conversation == [
        {
            "role": "user",
            "content": "<|vision_start|><|IMAGE|><|vision_end|>\n"
            "<|vision_start|><|IMAGE|><|vision_end|>\nDescribe these two images.",
        }
    ]
    assert mm_data["image"].keys() == {"image_embeds", "image_grid_thw"}
    assert torch.equal(mm_data["image"]["image_embeds"], image_embeds)
    assert torch.equal(mm_data["image"]["image_grid_thw"], image_grid_thw)
    assert mm_uuids == {"image": [None, None]}


def _interleaved_messages(image, audio, video, uuids):
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What's on this image?"},
                media_part("image_url", image, uuids["image"][0]),
                {"type": "text", "text": "Now listen to this audio"},
                media_part("audio_url", audio, uuids["audio"][0]),
            ],
        },
        {"role": "assistant", "content": "Some stuff."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What's on this image?"},
                media_part("image_url", image, uuids["image"][1]),
                {"type": "text", "text": "And what's in the video?"},
                media_part("video_url", video, uuids["video"][0]),
            ],
        },
    ]


INTERLEAVED_CONVERSATION = [
    {
        "role": "user",
        "content": "What's on this image?\n<|vision_start|><|IMAGE|><|vision_end|>"
        "\nNow listen to this audio\nAudio 1: <|audio_bos|><|AUDIO|><|audio_eos|>",
    },
    {"role": "assistant", "content": "Some stuff."},
    {
        "role": "user",
        "content": "What's on this image?\n<|vision_start|><|IMAGE|><|vision_end|>"
        "\nAnd what's in the video?\n<|vision_start|><|VIDEO|><|vision_end|>",
    },
]


@pytest.mark.parametrize(
    "uuids",
    [
        {"image": [None, None], "audio": [None], "video": [None]},
        {"image": ["image_123"] * 2, "audio": ["audio_123"], "video": ["video_123"]},
        {"image": ["image_123", None], "audio": [None], "video": ["video_123"]},
    ],
    ids=["no-uuids", "all-uuids", "partial-uuids"],
)
def test_parse_chat_messages_multiple_modals_multiple_messages_interleave(
    qwen25omni_model_config_mm_interleaved,
    parse_messages,
    image_url,
    audio_url,
    video_url,
    uuids,
):
    messages = _interleaved_messages(
        {"url": image_url}, {"url": audio_url}, {"url": video_url}, uuids
    )

    conversation, mm_data, mm_uuids = parse_messages(
        messages, qwen25omni_model_config_mm_interleaved
    )

    assert conversation == INTERLEAVED_CONVERSATION
    assert_mm_data_inputs(mm_data, {"image": 2, "audio": 1, "video": 1})
    assert mm_uuids == uuids


def test_parse_chat_messages_multiple_modals_multiple_messages_interleave_uuid_only(
    qwen25omni_model_config_mm_interleaved, parse_messages
):
    uuids = {"image": ["image_123"] * 2, "audio": ["audio_123"], "video": ["video_123"]}

    conversation, mm_data, mm_uuids = parse_messages(
        _interleaved_messages(image=None, audio=None, video=None, uuids=uuids),
        qwen25omni_model_config_mm_interleaved,
    )

    assert conversation == INTERLEAVED_CONVERSATION
    assert mm_data == {"image": [None, None], "audio": [None], "video": [None]}
    assert mm_uuids == uuids


def test_parse_chat_messages_without_video_never_builds_the_hf_processor(
    parse_messages, image_url, monkeypatch
):
    monkeypatch.setattr(
        context,
        "cached_processor_from_config",
        lambda *args, **kwargs: pytest.fail("Built the HF processor"),
    )
    model_config = ModelConfig(
        "Qwen/Qwen3-VL-4B-Instruct",
        runner="generate",
        limit_mm_per_prompt={"image": 2, "video": 1},
    )
    image = media_part("image_url", {"url": image_url})
    content = [image, image, {"type": "text", "text": "Describe both."}]

    _, mm_data, _ = parse_messages([{"role": "user", "content": content}], model_config)

    assert_mm_data_inputs(mm_data, {"image": 2})


def test_parse_chat_messages_video_passes_the_frame_caps_once(
    parse_messages, image_url, monkeypatch
):
    get_video_frame_limits = BaseProcessingInfo.get_video_frame_limits
    limits = []
    seen = []

    def counting_get_video_frame_limits(self):
        limits.append(get_video_frame_limits(self))
        return limits[-1]

    def fetch_video(self, video_url, **kwargs):
        seen.append(kwargs["video_io_defaults"])
        return "video"

    async def fetch_video_async(self, video_url, **kwargs):
        return fetch_video(self, video_url, **kwargs)

    monkeypatch.setattr(
        BaseProcessingInfo, "get_video_frame_limits", counting_get_video_frame_limits
    )
    monkeypatch.setattr(MediaConnector, "fetch_video", fetch_video)
    monkeypatch.setattr(MediaConnector, "fetch_video_async", fetch_video_async)

    model_config = ModelConfig(
        QWEN25OMNI_MODEL_ID,
        runner="generate",
        limit_mm_per_prompt={"image": 2, "video": 2},
    )
    image = media_part("image_url", {"url": image_url})
    video = media_part("video_url", {"url": "https://media.invalid/video"})
    messages = [
        {
            "role": "user",
            "content": [image, video, image, {"type": "text", "text": "Describe."}],
        },
        {"role": "assistant", "content": "Some stuff."},
        {"role": "user", "content": [video, {"type": "text", "text": "And this?"}]},
    ]

    _, mm_data, _ = parse_messages(messages, model_config)

    assert_mm_data_inputs(mm_data, {"image": 2, "video": 2})
    assert len(limits) == 1 and limits[0]["max_frames"] > 0
    assert seen == limits * 2
