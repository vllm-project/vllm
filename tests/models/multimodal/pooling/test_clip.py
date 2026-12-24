# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from transformers import BatchFeature, CLIPModel, CLIPVisionConfig, SiglipVisionConfig

from vllm.model_executor.models.clip import CLIPVisionEmbeddings
from vllm.model_executor.models.siglip import (
    SiglipVisionEmbeddings,
    SiglipVisionTransformer,
)
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.transformers_utils.processors.patch_embedding import (
    patchify_inputs,
    patchify_pixels,
)

from ....conftest import IMAGE_ASSETS, HfRunner, PromptImageInput, VllmRunner
from ...utils import check_embeddings_close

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

MODELS = ["openai/clip-vit-base-patch32"]


@pytest.mark.parametrize("flat_weight", [False, True])
@pytest.mark.parametrize(
    ("config_cls", "embeddings_cls", "size"),
    [
        (CLIPVisionConfig, CLIPVisionEmbeddings, 4),
        (SiglipVisionConfig, SiglipVisionEmbeddings, 5),
    ],
)
def test_patch_projection_matches_conv2d(config_cls, embeddings_cls, size, flat_weight):
    config = config_cls(image_size=size, patch_size=2, hidden_size=8)
    embeddings = embeddings_cls(config)
    # A non-square projection exposes transposed weights.
    kernel = torch.arange(96, dtype=torch.float32).reshape(8, 3, 2, 2)
    weights = {"patch_embedding.weight": kernel.flatten(1) if flat_weight else kernel}
    bias = None
    if config_cls is SiglipVisionConfig:
        bias = torch.arange(8, dtype=torch.float32)
        weights["patch_embedding.bias"] = bias
    AutoWeightsLoader(embeddings).load_weights(weights.items())

    pixels = torch.arange(6 * size**2, dtype=torch.float32).reshape(2, 3, size, size)
    expected = torch.nn.functional.conv2d(pixels, kernel, bias, stride=2)
    expected = expected.flatten(2).transpose(1, 2)
    if config_cls is CLIPVisionConfig:
        cls = embeddings.class_embedding.expand(len(pixels), 1, -1)
        expected = torch.cat([cls, expected], dim=1)
    expected = expected + embeddings.position_embedding.weight
    for inputs in (pixels, patchify_pixels(pixels, config.patch_size)):
        torch.testing.assert_close(embeddings(inputs), expected, rtol=0, atol=0)


def test_siglip_rounds_projection_before_bias():
    config = SiglipVisionConfig(image_size=1, patch_size=1, hidden_size=1)
    embeddings = SiglipVisionEmbeddings(config).bfloat16()
    weights = {
        "patch_embedding.weight": torch.ones(1, 3, 1, 1),
        "patch_embedding.bias": torch.tensor([-1.0]),
        "position_embedding.weight": torch.zeros(1, 1),
    }
    AutoWeightsLoader(embeddings).load_weights(weights.items())
    # BF16 rounds 1 + 2**-9 to 1. A fused bias would leave 2**-9.
    patches = torch.tensor([[[1.0, 2**-9, 0.0]]], dtype=torch.bfloat16)
    assert embeddings(patches).item() == 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_siglip_casts_patch_inputs(default_vllm_config, dtype):
    config = SiglipVisionConfig(
        image_size=4, patch_size=2, hidden_size=12, num_hidden_layers=0
    )
    tower = SiglipVisionTransformer(config, require_post_norm=False).to(dtype)
    kernel = torch.eye(12).reshape(12, 3, 2, 2)
    weights = {
        "embeddings.patch_embedding.weight": kernel,
        "embeddings.patch_embedding.bias": torch.zeros(12),
    }
    tower.load_weights(weights.items())
    pixels = torch.arange(48, dtype=torch.float32).reshape(1, 3, 4, 4)
    patches = patchify_pixels(pixels, config.patch_size)
    expected = patches.to(dtype) + tower.embeddings.position_embedding.weight
    for inputs in (pixels, patches):
        torch.testing.assert_close(tower(inputs), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "key", ["pixel_values", "pixel_values_flat", "pixel_values_videos"]
)
def test_patchify_inputs_respects_image_size_override(key):
    config = SiglipVisionConfig(image_size=8, patch_size=2)
    pixels = torch.arange(48, dtype=torch.float32).reshape(1, 3, 4, 4)
    data = BatchFeature({key: pixels})
    assert patchify_inputs(data, config)[key] is pixels
    packed = patchify_inputs(data, config, image_size=4)
    expected = torch.nn.functional.unfold(pixels, 2, stride=2).transpose(1, 2)
    torch.testing.assert_close(packed[key], expected, rtol=0, atol=0)


def test_patchify_pixels_rejects_wrong_model_input_size():
    with pytest.raises(ValueError, match="Expected 8x8"):
        patchify_pixels(torch.empty(1, 3, 4, 4), 2, image_size=8)


def _run_test(
    hf_runner: type[HfRunner],
    vllm_runner: type[VllmRunner],
    input_cases: list[tuple[list[str], PromptImageInput]],
    model: str,
    *,
    dtype: str,
    mm_device_do_normalize: bool,
) -> None:
    # NOTE: take care of the order. run vLLM first, and then run HF.
    # vLLM needs a fresh new process without cuda initialization.
    # if we run HF first, the cuda initialization will be done and it
    # will hurt multiprocessing backend with fork method (the default method).
    with vllm_runner(
        model,
        runner="pooling",
        dtype=dtype,
        enforce_eager=True,
        max_model_len=77,
        mm_device_do_normalize=mm_device_do_normalize,
    ) as vllm_model:
        mm_config = vllm_model.llm.llm_engine.model_config.multimodal_config
        assert mm_config.mm_device_do_normalize == mm_device_do_normalize

        vllm_outputs_per_case = [
            vllm_model.embed(input_texts, images=input_images)
            for input_texts, input_images in input_cases
        ]

        texts = [HF_TEXT_PROMPTS[0]]
        images = [input_cases[1][1][0]]
        with pytest.raises(ValueError, match="not both"):
            vllm_model.embed(texts, images=images)

        # Should still be able to run subsequent requests
        vllm_model.embed(texts)
        vllm_model.embed([""], images=images)

        # Mixed image+text batch must not skip the text encoder (#53091).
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
        empty_text = vllm_model.embed([""])
        empty_sim = torch.nn.functional.cosine_similarity(
            torch.tensor(mixed_outputs[0]),
            torch.tensor(empty_text[0]),
            dim=0,
        )
        assert empty_sim < 0.99, (
            "Mixed-batch text embedding collapsed to the empty-string vector "
            f"(cosine={empty_sim:.4f})"
        )

    with hf_runner(model, dtype=dtype, auto_cls=CLIPModel) as hf_model:
        hf_outputs_per_case = []
        for input_texts, input_images in input_cases:
            all_inputs = hf_model.get_inputs(input_texts, images=input_images)

            hf_outputs = []
            for inputs in all_inputs:
                inputs = hf_model.wrap_device(inputs)

                if "pixel_values" in inputs:
                    pooled_output = hf_model.model.get_image_features(
                        pixel_values=inputs.pixel_values,
                    )
                else:
                    pooled_output = hf_model.model.get_text_features(
                        input_ids=inputs.input_ids,
                        attention_mask=inputs.attention_mask,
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
        (HF_TEXT_PROMPTS, text_images),
        (HF_IMAGE_PROMPTS, images),
        ([HF_TEXT_PROMPTS[0], HF_IMAGE_PROMPTS[0]], [None, images[0]]),
    ]

    _run_test(
        hf_runner,
        vllm_runner,
        input_cases,
        model,
        dtype=dtype,
        mm_device_do_normalize=mm_device_do_normalize,
    )
