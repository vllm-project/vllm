# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio

import pytest

from vllm.assets.video import VideoAsset
from vllm.config import ModelConfig, VllmConfig
from vllm.multimodal.utils import encode_video_url
from vllm.renderers.chat_utils import ChatCompletionMessageParam
from vllm.renderers.hf import HfRenderer
from vllm.renderers.params import ChatParams, RawMMParams
from vllm.tokenizers.registry import cached_tokenizer_from_config

pytestmark = pytest.mark.cpu_test


# =========================================================================
# Video rendering helpers
# =========================================================================
@pytest.fixture(scope="module")
def video_data_url() -> str:
    return encode_video_url(VideoAsset("baby_reading").np_ndarrays)


@pytest.fixture
def video_renderer():
    model_config = ModelConfig(
        model="llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
        max_model_len=4096,
        mm_processor_cache_gb=4.0,
    )

    renderer = HfRenderer(
        VllmConfig(model_config=model_config),
        cached_tokenizer_from_config(model_config),
    )
    try:
        yield renderer
    finally:
        renderer.shutdown()


def _make_messages(
    video_data_url: str, client_uuid: str
) -> list[ChatCompletionMessageParam]:
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "video_url",
                    "video_url": {"url": video_data_url},
                    "uuid": client_uuid,
                },
                {"type": "text", "text": "Describe the video."},
            ],
        }
    ]


def _call_video_hash(
    renderer: HfRenderer,
    video_data_url: str,
    *,
    uuid: str = "shared-video-uuid",
    num_frames: int = 32,
    do_resize: bool | None = None,
    is_async: bool = False,
) -> str:
    messages = _make_messages(video_data_url, uuid)
    params = RawMMParams(
        media_io_kwargs={"video": {"num_frames": num_frames}},
        mm_processor_kwargs=(
            {"videos_kwargs": {"do_resize": do_resize}}
            if do_resize is not None
            else None
        ),
    )
    if is_async:
        _, inputs = asyncio.run(
            renderer.render_chat_async([messages], ChatParams(), mm_params=params)
        )
    else:
        _, inputs = renderer.render_chat([messages], ChatParams(), mm_params=params)
    return inputs[0]["mm_hashes"]["video"][0]


# =========================================================================
# UUID-backed video cache keys
# =========================================================================
class TestVideoCacheKey:
    """A video UUID, sampling options and processor settings all affect the key."""

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    def test_same_uuid_different_frame_counts_change_hash(
        self, video_renderer, video_data_url, is_async
    ):
        first = _call_video_hash(
            video_renderer, video_data_url, num_frames=8, is_async=is_async
        )
        second = _call_video_hash(
            video_renderer, video_data_url, num_frames=16, is_async=is_async
        )
        assert first != second

    def test_different_uuids_change_hash(self, video_renderer, video_data_url):
        first = _call_video_hash(video_renderer, video_data_url)
        second = _call_video_hash(video_renderer, video_data_url, uuid="other-video")
        assert first != second

    def test_explicit_false_changes_hash(self, video_renderer, video_data_url):
        default = _call_video_hash(video_renderer, video_data_url)
        enabled = _call_video_hash(video_renderer, video_data_url, do_resize=True)
        disabled = _call_video_hash(video_renderer, video_data_url, do_resize=False)
        assert disabled != enabled
        assert disabled != default
