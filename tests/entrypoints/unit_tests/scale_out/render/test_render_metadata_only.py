# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""In-process /render tests for the Qwen-VL metadata-only fast path."""

import pytest
import torch
from PIL import Image

from vllm.config import ModelConfig, VllmConfig
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.entrypoints.openai.models.serving import OpenAIModelRegistry
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.scale_out.render.serving import ServingRender
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.multimodal.utils import encode_image_url
from vllm.renderers import renderer_from_config
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.utils.serial_utils import tensor2base64

QWEN2_VL_MODEL = "Qwen/Qwen2-VL-2B-Instruct"


@pytest.fixture(scope="module")
def qwen2_vl_serving_render() -> ServingRender:
    model_config = ModelConfig(
        QWEN2_VL_MODEL, limit_mm_per_prompt={"image": 1}, enable_prompt_embeds=True
    )
    online_renderer = OnlineRenderer(
        model_config=model_config,
        renderer=renderer_from_config(VllmConfig(model_config=model_config)),
        request_logger=None,
    )
    models = OpenAIModelRegistry(
        model_config=model_config,
        base_model_paths=[
            BaseModelPath(name=QWEN2_VL_MODEL, model_path=QWEN2_VL_MODEL)
        ],
    )
    return ServingRender(models, online_renderer)


def _spy_image_transform(
    monkeypatch: pytest.MonkeyPatch, serving: ServingRender
) -> list[tuple[int, int]]:
    image_processor = (
        serving.online_renderer.renderer.get_mm_processor().info.get_image_processor()
    )
    seen_sizes: list[tuple[int, int]] = []
    preprocess = image_processor.preprocess

    def spy(images, *args, **kwargs):
        image_list = images if isinstance(images, list) else [images]
        seen_sizes.extend(image.size for image in image_list)
        return preprocess(images, *args, **kwargs)

    monkeypatch.setattr(image_processor, "preprocess", spy)
    return seen_sizes


@pytest.mark.asyncio
@pytest.mark.parametrize("mm_payload", ["tensors", "none"])
async def test_render_with_prompt_embeds_transforms_images_only_for_tensors(
    monkeypatch: pytest.MonkeyPatch,
    qwen2_vl_serving_render: ServingRender,
    mm_payload: str,
):
    """A chat mixing prompt embeds with an image follows the same rule.

    Prompt embeds have no metadata, so "metadata" is rejected and not tested here.
    """
    serving = qwen2_vl_serving_render
    seen_sizes = _spy_image_transform(monkeypatch, serving)
    hidden_size = serving.online_renderer.model_config.get_hidden_size()
    embeds = tensor2base64(torch.zeros(3, hidden_size, dtype=torch.bfloat16))
    image = Image.new("RGB", (452, 341), color=(len(mm_payload), 7, 59))

    response = await serving.render_chat_request(
        ChatCompletionRequest(
            model=QWEN2_VL_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "prompt_embeds", "data": embeds},
                        {
                            "type": "image_url",
                            "image_url": {"url": encode_image_url(image)},
                        },
                    ],
                }
            ],
            mm_payload=mm_payload,
        )
    )

    assert not isinstance(response, ErrorResponse), response
    assert ((452, 341) in seen_sizes) is (mm_payload == "tensors")


@pytest.mark.asyncio
@pytest.mark.parametrize("mm_payload", ["tensors", "metadata", "none"])
@pytest.mark.parametrize("endpoint", ["chat", "responses"])
async def test_render_transforms_input_images_only_for_tensors(
    monkeypatch: pytest.MonkeyPatch,
    qwen2_vl_serving_render: ServingRender,
    endpoint: str,
    mm_payload: str,
):
    """The input image reaches the HF transform only when tensors are requested."""
    serving = qwen2_vl_serving_render
    seen_sizes = _spy_image_transform(monkeypatch, serving)
    # A color per case, so the processor cache cannot serve an earlier case.
    color = (len(endpoint), len(mm_payload), 59)
    image = Image.new("RGB", (452, 341), color=color)
    url = encode_image_url(image)
    if endpoint == "chat":
        response = await serving.render_chat_request(
            ChatCompletionRequest(
                model=QWEN2_VL_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": {"url": url}}],
                    }
                ],
                mm_payload=mm_payload,
            )
        )
    else:
        response = await serving.render_responses_request(
            ResponsesRequest(
                model=QWEN2_VL_MODEL,
                input=[
                    {
                        "role": "user",
                        "content": [{"type": "input_image", "image_url": url}],
                    }
                ],
                mm_payload=mm_payload,
            )
        )

    assert not isinstance(response, ErrorResponse), response
    assert ((452, 341) in seen_sizes) is (mm_payload == "tensors")
