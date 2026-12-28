# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio

import pytest

from vllm.assets.audio import AudioAsset
from vllm.assets.image import ImageAsset
from vllm.assets.video import VideoAsset
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.utils import encode_audio_url, encode_image_url, encode_video_url
from vllm.renderers.chat_utils import parse_chat_messages, parse_chat_messages_async


@pytest.fixture(scope="module")
def image_url():
    image = ImageAsset("cherry_blossom")
    return encode_image_url(image.pil_image)


@pytest.fixture(scope="module")
def video_url():
    video = VideoAsset("baby_reading", 1)
    return encode_video_url(video.np_ndarrays)


@pytest.fixture(scope="module")
def audio_url():
    audio = AudioAsset("mary_had_lamb")
    return encode_audio_url(*audio.audio_and_sample_rate)


@pytest.fixture
def should_do_global_cleanup_after_test() -> bool:
    # These tests touch no distributed or device state.
    return False


@pytest.fixture(params=["sync", "async"])
def parse_messages(request):
    """Parse chat messages with a multi-modal processor, as the renderers do."""

    def parse(messages, model_config, content_format="string", **kwargs):
        kwargs["mm_processor"] = MULTIMODAL_REGISTRY.create_processor(model_config)
        if request.param == "sync":
            return parse_chat_messages(messages, model_config, content_format, **kwargs)
        return asyncio.run(
            parse_chat_messages_async(messages, model_config, content_format, **kwargs)
        )

    return parse
