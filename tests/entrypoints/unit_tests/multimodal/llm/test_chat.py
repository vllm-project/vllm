# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import weakref
from typing import Any

import pytest
import requests
from PIL import Image

from tests.conftest import VllmRunner
from tests.entrypoints.unit_tests.multimodal.conftest import TEST_IMAGE_ASSETS
from vllm import SamplingParams
from vllm.connections import MediaFetchDeadlineExceededError
from vllm.exceptions import VLLMUnprocessableEntityError
from vllm.models.inkling2.processing import IMAGE_MARKER_ID, IMAGE_PAD_ID


@pytest.fixture(scope="function")
def vision_llm(vllm_runner):
    with vllm_runner(
        "microsoft/Phi-3.5-vision-instruct",
        max_model_len=4096,
        max_num_seqs=5,
        enforce_eager=True,
        trust_remote_code=True,
        limit_mm_per_prompt={"image": 2},
        seed=0,
    ) as runner:
        # pytest caches yielded fixtures until after teardown, so use a proxy to
        # avoid retaining the LLM while VllmRunner.__exit__ releases ROCm memory.
        yield weakref.proxy(runner.llm)


@pytest.mark.parametrize(
    "image_urls", [[TEST_IMAGE_ASSETS[0], TEST_IMAGE_ASSETS[1]]], indirect=True
)
def test_chat_multi_image(vision_llm, image_urls: list[str]):
    messages = [
        {
            "role": "user",
            "content": [
                *(
                    {"type": "image_url", "image_url": {"url": image_url}}
                    for image_url in image_urls
                ),
                {"type": "text", "text": "What's in this image?"},
            ],
        }
    ]
    outputs = vision_llm.chat(messages)
    assert len(outputs) >= 0


def test_inkling2_chat_mixed_image_order(vllm_runner: type[VllmRunner]) -> None:
    # Inkling 2 emits one pad per 40x40 patch, so swapping the images is observable.
    large = {"type": "image_pil", "image_pil": Image.new("RGB", (100, 50), "red")}
    small = {"image_pil": Image.new("RGB", (40, 40), "blue")}
    separator = {"type": "text", "text": "between"}
    sampling = SamplingParams(temperature=0, max_tokens=1)

    with vllm_runner(
        "thinkingmachines/Inkling-2-Mini",
        enforce_eager=True,
        max_model_len=256,
        enable_chunked_prefill=True,
        max_num_batched_tokens=256,
        max_num_seqs=1,
        limit_mm_per_prompt={"image": {"count": 2, "width": 100, "height": 50}},
        enable_prefix_caching=False,
        mm_processor_cache_gb=0,
    ) as runner:

        def prompt_ids(left, right):
            messages = [{"role": "user", "content": [left, separator, right]}]
            (output,) = runner.llm.chat(messages, sampling, use_tqdm=False)
            return output.prompt_token_ids

        for left, right, pads in ((large, small, (6, 1)), (small, large, (1, 6))):
            typed = prompt_ids(
                {**left, "type": "image_pil"}, {**right, "type": "image_pil"}
            )
            ids = prompt_ids(left, right)
            assert ids is not None and ids == typed
            markers = [i for i, token in enumerate(ids) if token == IMAGE_MARKER_ID]
            assert len(markers) == 2
            assert ids.count(IMAGE_PAD_ID) == sum(pads)
            for pos, count in zip(markers, pads, strict=True):
                assert ids[pos + 1 : pos + 1 + count] == [IMAGE_PAD_ID] * count
            gap = ids[markers[0] + 1 + pads[0] : markers[1]]
            assert "between" in runner.llm.get_tokenizer().decode(gap)


def test_chat_video_deadline_reports_video_url(
    vllm_runner: type[VllmRunner], monkeypatch: pytest.MonkeyPatch
) -> None:
    url = "https://media.invalid/clip.mp4"
    messages = [
        {
            "role": "user",
            "content": [{"type": "video_url", "video_url": {"url": url}}],
        }
    ]
    send = requests.Session.send

    def expire_video_fetch(
        session: requests.Session, request: requests.PreparedRequest, **kwargs: Any
    ) -> requests.Response:
        if request.url == url:
            raise MediaFetchDeadlineExceededError("Media fetch exceeded its time limit")
        return send(session, request, **kwargs)

    with (
        vllm_runner(
            "llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
            dtype="half",
            enforce_eager=True,
            max_model_len=2048,
            max_num_seqs=1,
            limit_mm_per_prompt={"video": 1},
        ) as runner,
        monkeypatch.context() as patch,
    ):
        patch.setattr(requests.Session, "send", expire_video_fetch)
        with pytest.raises(
            VLLMUnprocessableEntityError, match="exceeded its time limit"
        ) as exc_info:
            runner.llm.chat(messages)

    assert exc_info.value.parameter == "video_url"
