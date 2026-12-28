# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.config import ModelConfig
from vllm.renderers.hf import rebuild_mm_uuids_from_mm_data

from .utils import assert_mm_data_inputs, media_part

PLACEHOLDERS = {
    "image": "<|media_begin|>image<|media_content|><|media_pad|><|media_end|>",
    "video": "<|kimi_k25_video_placeholder|>",
}


@pytest.fixture(scope="function")
def kimi_k2_5_model_config():
    return ModelConfig(
        "moonshotai/Kimi-K2.5", runner="generate", limit_mm_per_prompt={"image": 2}
    )


@pytest.mark.parametrize("with_uuids", [False, True], ids=["no-uuids", "uuids"])
@pytest.mark.parametrize(
    "modalities", [["image"], ["video"], ["image", "video"]], ids="-".join
)
def test_parse_chat_messages_vision_chunk(
    kimi_k2_5_model_config, parse_messages, image_url, video_url, modalities, with_uuids
):
    urls = {"image": {"url": image_url}, "video": {"url": video_url}}
    uuids = [f"{m}_123" if with_uuids else None for m in modalities]
    media = [
        media_part(f"{m}_url", urls[m], uuid) for m, uuid in zip(modalities, uuids)
    ]
    messages = [{"role": "user", "content": [{"type": "text", "text": "Hi"}, *media]}]

    conversation, mm_data, mm_uuids = parse_messages(messages, kimi_k2_5_model_config)

    content = "\n".join([*(PLACEHOLDERS[m] for m in modalities), "Hi"])
    assert conversation == [{"role": "user", "content": content}]
    assert_mm_data_inputs(mm_data, {"vision_chunk": len(media)})
    assert mm_uuids == {"vision_chunk": uuids}


def test_rebuild_vision_chunk_uuids_keeps_missing_uuids(
    kimi_k2_5_model_config, parse_messages, image_url
):
    uuids = ["image_123", None]
    content = [media_part("image_url", {"url": image_url}, uuid) for uuid in uuids]
    _, mm_data, mm_uuids = parse_messages(
        [{"role": "user", "content": content}], kimi_k2_5_model_config
    )
    assert mm_data is not None and mm_uuids is not None

    mm_uuids = rebuild_mm_uuids_from_mm_data(mm_uuids, mm_data)

    assert_mm_data_inputs(mm_data, {"vision_chunk": 2})
    assert mm_uuids == {"vision_chunk": uuids}
