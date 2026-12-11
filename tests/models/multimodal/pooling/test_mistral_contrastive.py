# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from vllm.inputs import TokensPrompt

from ....conftest import IMAGE_ASSETS, HfRunner, VllmRunner
from ...utils import check_embeddings_close

MODEL = "mistralai/Mistral-Multimodal-Embed-1B"

TEXT_PROMPTS = ["a photo of a stop sign", "a photo of a cherry blossom"]
IMAGE_PROMPTS = IMAGE_ASSETS.prompts({"stop_sign": "", "cherry_blossom": ""})
LONG_TEXT = " ".join(f"Sentence {i} is about the Jura watchmakers." for i in range(16))


def _hf_text_embeddings(hf_model: HfRunner, texts: list[str]) -> list[list[float]]:
    embeddings = []
    for text in texts:
        input_ids = hf_model.tokenizer(text, return_tensors="pt").input_ids
        with torch.no_grad():
            output = hf_model.model.get_text_features(hf_model.wrap_device(input_ids))
        embeddings.append(output[0].tolist())
    return embeddings


def _hf_image_embeddings(
    hf_model: HfRunner, images: list[Image.Image]
) -> list[list[float]]:
    pixel_values = hf_model.processor(images)["pixel_values"]
    with torch.no_grad():
        output = hf_model.model.get_image_features(
            [hf_model.wrap_device(p).to(hf_model.dtype) for p in pixel_values]
        )
    return output.tolist()


def _hf_runner(hf_runner: type[HfRunner], dtype: str) -> HfRunner:
    processor = AutoImageProcessor.from_pretrained(MODEL, trust_remote_code=True)
    return hf_runner(
        MODEL,
        dtype=dtype,
        auto_cls=AutoModel,
        trust_remote_code=True,
        processor=processor,
    )


@pytest.mark.parametrize("dtype", ["float"])
def test_models(
    hf_runner: type[HfRunner],
    vllm_runner: type[VllmRunner],
    image_assets,
    dtype: str,
) -> None:
    """Text, image (native and extreme aspect ratios) and mixed batches match
    the reference, with the in-tree config (no remote code)."""
    images = [asset.pil_image for asset in image_assets]
    # Native aspect ratio: these become (3, 448, 28) and (3, 28, 448)
    images += [images[0].resize((30, 900)), images[1].resize((900, 30))]

    with vllm_runner(
        MODEL, runner="pooling", dtype=dtype, enforce_eager=True, max_model_len=128
    ) as vllm_model:
        vllm_text = vllm_model.embed(TEXT_PROMPTS)
        vllm_images = vllm_model.embed([""] * len(images), images=images)
        vllm_mixed = vllm_model.embed(
            [TEXT_PROMPTS[0], IMAGE_PROMPTS[0]], images=[None, images[0]]
        )

        with pytest.raises(ValueError, match="not both"):
            vllm_model.embed([TEXT_PROMPTS[0]], images=[images[0]])

    with _hf_runner(hf_runner, dtype) as hf_model:
        hf_text = _hf_text_embeddings(hf_model, TEXT_PROMPTS)
        hf_images = _hf_image_embeddings(hf_model, images)

    check_embeddings_close(
        embeddings_0_lst=hf_text + hf_images + [hf_text[0], hf_images[0]],
        embeddings_1_lst=vllm_text + vllm_images + vllm_mixed,
        name_0="hf",
        name_1="vllm",
    )


@pytest.mark.parametrize("dtype", ["float"])
def test_long_text(
    hf_runner: type[HfRunner],
    vllm_runner: type[VllmRunner],
    dtype: str,
) -> None:
    """The EOS (pooled token) survives chunked prefill, prefix caching and
    truncation."""
    with vllm_runner(
        MODEL,
        runner="pooling",
        dtype=dtype,
        enforce_eager=True,
        max_model_len=256,
        max_num_batched_tokens=64,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
    ) as vllm_model:
        tokenizer = vllm_model.llm.get_tokenizer()
        token_ids = tokenizer(LONG_TEXT).input_ids
        assert 64 < len(token_ids) <= 256

        # The second request hits the prefix cache of the first one
        vllm_long = vllm_model.embed([LONG_TEXT]) + vllm_model.embed([LONG_TEXT])
        vllm_truncated = [
            vllm_model.embed([LONG_TEXT], tokenization_kwargs=kwargs)[0]
            for kwargs in (
                {"truncate_prompt_tokens": 32},
                {"truncate_prompt_tokens": 32, "truncation_side": "right"},
            )
        ]
        truncated_ids = tokenizer(LONG_TEXT, truncation=True, max_length=32).input_ids
        vllm_tokens = vllm_model.embed([TokensPrompt(prompt_token_ids=truncated_ids)])

    with _hf_runner(hf_runner, dtype) as hf_model:
        hf_long = _hf_text_embeddings(hf_model, [LONG_TEXT])
        input_ids = torch.tensor([truncated_ids])
        with torch.no_grad():
            output = hf_model.model.get_text_features(hf_model.wrap_device(input_ids))
        hf_truncated = output[0].tolist()

    check_embeddings_close(
        embeddings_0_lst=hf_long * 2 + [hf_truncated] * 3,
        embeddings_1_lst=vllm_long + vllm_truncated + vllm_tokens,
        name_0="hf",
        name_1="vllm",
    )
