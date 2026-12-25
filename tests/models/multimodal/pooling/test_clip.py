# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from transformers import CLIPModel, CLIPVisionConfig, SiglipVisionConfig

from vllm.model_executor.layers.fusion.mm_input_norm import FusedMMInputNorm
from vllm.model_executor.models.clip import CLIPVisionEmbeddings
from vllm.model_executor.models.siglip import SiglipVisionModel, SiglipVisionTransformer
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.model_executor.models.vision import PatchProjection
from vllm.platforms import current_platform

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
@pytest.mark.parametrize("config_cls", [CLIPVisionConfig, SiglipVisionConfig])
def test_patch_projection_matches_conv2d(default_vllm_config, config_cls, flat_weight):
    config = config_cls(image_size=4, patch_size=2, hidden_size=8, num_hidden_layers=0)
    kernel = torch.arange(96, dtype=torch.float32).reshape(8, 3, 2, 2)
    weights = {"patch_embedding.weight": kernel.flatten(1) if flat_weight else kernel}
    if config_cls is CLIPVisionConfig:
        embeddings = CLIPVisionEmbeddings(config)
        projection = embeddings.patch_embedding
        bias = None
    else:
        tower = SiglipVisionModel(config, require_post_norm=False)
        embeddings = tower.vision_model.embeddings
        projection = tower.get_input_embeddings()
        bias = torch.arange(8, dtype=torch.float32)
        weights["patch_embedding.bias"] = bias

    AutoWeightsLoader(embeddings).load_weights(weights.items())
    stored = embeddings.state_dict()["patch_embedding.weight"]
    torch.testing.assert_close(stored, kernel, rtol=0, atol=0)

    # Non-square images with partial edge patches still produce a BCHW grid.
    pixels = torch.arange(2 * 3 * 5 * 7, dtype=torch.float32).reshape(2, 3, 5, 7)
    grid = torch.nn.functional.conv2d(pixels, kernel, bias, stride=config.patch_size)
    torch.testing.assert_close(projection(pixels), grid, rtol=0, atol=0)

    size = config.image_size
    pixels = pixels[:, :, :size, :size]
    n = size // config.patch_size
    expected = grid[:, :, :n, :n].flatten(2).transpose(1, 2)
    if config_cls is CLIPVisionConfig:
        cls = embeddings.class_embedding.expand(len(pixels), 1, -1)
        expected = torch.cat([cls, expected], dim=1)
    expected = expected + embeddings.position_embedding.weight
    torch.testing.assert_close(embeddings(pixels), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_siglip_casts_patch_inputs(default_vllm_config, dtype):
    config = SiglipVisionConfig(
        image_size=4, patch_size=2, hidden_size=12, num_hidden_layers=0
    )
    tower = SiglipVisionTransformer(config, require_post_norm=False).to(dtype)
    pixels = torch.arange(48, dtype=torch.float32).reshape(1, 3, 4, 4)
    expected = tower.embeddings(pixels.to(dtype))
    torch.testing.assert_close(tower.embeddings(pixels), expected, rtol=0, atol=0)
    torch.testing.assert_close(tower(pixels), expected, rtol=0, atol=0)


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


@torch.no_grad()
def test_normalizes_one_row_per_patch(default_vllm_config):
    device = current_platform.device_type
    config = CLIPVisionConfig(image_size=28, patch_size=14, hidden_size=8)
    projection = PatchProjection(config, bias=False).to(device, dtype=torch.float32)
    # Small integer weights and binary fractions keep both FP32 paths exact.
    weights = torch.arange(projection.weight.numel(), device=device) % 11 - 5
    projection.weight.copy_(weights.view_as(projection.weight))
    mean = [0.25, 0.5, 0.75]
    std = [0.5, 0.25, 1.0]
    norm = FusedMMInputNorm(mean, std, 1 / 256).to(device)
    shapes = []
    norm.register_forward_pre_hook(lambda _, args: shapes.append(args[0].shape))

    offset = torch.tensor(mean, device=device).view(3, 1, 1)
    scale = torch.tensor(std, device=device).view(3, 1, 1)
    for width in (28, 43):
        pixels = torch.arange(2 * 3 * 28 * width, device=device)
        pixels = pixels.byte().view(2, 3, 28, width)
        output = projection(pixels, input_norm=norm)
        normalized = (pixels.float() / 256 - offset) / scale
        expected = torch.nn.functional.conv2d(
            normalized, projection.weight, stride=config.patch_size
        )
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
    assert shapes == [(8, 3 * 14**2), (12, 3 * 14**2)]
