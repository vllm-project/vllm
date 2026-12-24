# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import pytest
import torch
from transformers import AutoModel

from vllm.multimodal import MULTIMODAL_REGISTRY

from ....conftest import IMAGE_ASSETS, HfRunner, PromptImageInput, VllmRunner
from ...utils import build_model_context, check_embeddings_close

HF_TEXT_PROMPTS = [
    "a photo of a stop sign",
    "a photo of a cherry blossom",
]

HF_IMAGE_PROMPTS = IMAGE_ASSETS.prompts(
    {
        "stop_sign": "",
        "cherry_blossom": "",
    }
)

MODELS = [
    "google/siglip-base-patch16-224",
    "google/siglip2-base-patch16-224",
    # Different image embedding dim than text_config.hidden_size
    "google/siglip2-giant-opt-patch16-384",
    "google/siglip2-base-patch16-naflex",
]


def test_naflex_preserves_hf_patches(image_assets):
    ctx = build_model_context(
        "google/siglip2-base-patch16-naflex",
        runner="pooling",
        dtype="float",
        model_config_kwargs={"mm_device_do_normalize": False},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    image = image_assets[0].pil_image
    expected = processor.info.get_hf_processor()(images=[image], return_tensors="pt")
    result = processor([], mm_items=processor.info.parse_mm_data({"image": [image]}))
    actual = result["mm_kwargs"].get_data()
    for key in ("pixel_values", "spatial_shapes"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


def _run_test(
    hf_runner: type[HfRunner],
    vllm_runner: type[VllmRunner],
    input_cases: list[tuple[list[str], PromptImageInput, dict[str, Any]]],
    model: str,
    *,
    dtype: str,
    mm_device_do_normalize: bool,
) -> None:
    with vllm_runner(
        model,
        runner="pooling",
        dtype=dtype,
        enforce_eager=True,
        max_model_len=64,
        gpu_memory_utilization=0.7,
        mm_device_do_normalize=mm_device_do_normalize,
    ) as vllm_model:
        mm_config = vllm_model.llm.llm_engine.model_config.multimodal_config
        assert mm_config.mm_device_do_normalize == mm_device_do_normalize

        vllm_outputs_per_case = [
            vllm_model.embed(
                input_texts,
                images=input_images,
                tokenization_kwargs=tokenization_kwargs,
            )
            for input_texts, input_images, tokenization_kwargs in input_cases
        ]

        texts = [HF_TEXT_PROMPTS[0]]
        images = [input_cases[1][1][0]]
        with pytest.raises(ValueError, match="not both"):
            vllm_model.embed(texts, images=images)

        vllm_model.embed(texts)
        vllm_model.embed([""], images=images)

        mixed_outputs = vllm_outputs_per_case[2]
        check_embeddings_close(
            embeddings_0_lst=[vllm_outputs_per_case[0][0]],
            embeddings_1_lst=[mixed_outputs[0]],
            name_0="text_only",
            name_1="mixed_text",
        )
        check_embeddings_close(
            embeddings_0_lst=[vllm_outputs_per_case[1][0]],
            embeddings_1_lst=[mixed_outputs[1]],
            name_0="image_only",
            name_1="mixed_image",
        )

    with hf_runner(model, dtype=dtype, auto_cls=AutoModel) as hf_model:
        hf_outputs_per_case = []
        for input_texts, input_images, tokenization_kwargs in input_cases:
            all_inputs = hf_model.get_inputs(
                input_texts,
                images=input_images,
                tokenization_kwargs=tokenization_kwargs,
            )

            hf_outputs = []
            for inputs in all_inputs:
                inputs = hf_model.wrap_device(inputs)

                if "pixel_values" in inputs:
                    inputs.pop("input_ids", None)
                    pooled_output = hf_model.model.get_image_features(**inputs)
                else:
                    pooled_output = hf_model.model.get_text_features(
                        input_ids=inputs.input_ids,
                    )

                if not isinstance(pooled_output, torch.Tensor):
                    pooled_output = pooled_output.pooler_output
                pooled_output = pooled_output.squeeze(0)
                hf_outputs.append(pooled_output.tolist())

            hf_outputs_per_case.append(hf_outputs)

    for hf_outputs, vllm_outputs in zip(hf_outputs_per_case, vllm_outputs_per_case):
        check_embeddings_close(
            embeddings_0_lst=hf_outputs,
            embeddings_1_lst=vllm_outputs,
            name_0="hf",
            name_1="vllm",
        )


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("dtype", ["float"])
@pytest.mark.parametrize("mm_device_do_normalize", [True, False])
def test_models(
    hf_runner,
    vllm_runner,
    image_assets,
    model: str,
    dtype: str,
    mm_device_do_normalize: bool,
) -> None:
    text_images = [None] * len(HF_TEXT_PROMPTS)
    images = [asset.pil_image for asset in image_assets]
    input_cases = [
        (
            HF_TEXT_PROMPTS,
            text_images,
            {
                "padding": "max_length",
                "max_length": 64,
            },
        ),
        (HF_IMAGE_PROMPTS, images, {}),
        (
            [HF_TEXT_PROMPTS[0], HF_IMAGE_PROMPTS[0]],
            [None, images[0]],
            {
                "padding": "max_length",
                "max_length": 64,
            },
        ),
    ]

    _run_test(
        hf_runner,
        vllm_runner,
        input_cases,
        model,
        dtype=dtype,
        mm_device_do_normalize=mm_device_do_normalize,
    )
