# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from functools import partial

import pytest
import torch
from transformers import AutoProcessor

from vllm.utils.gpu_sync_debug import gpu_sync_allowed

from ....conftest import ImageTestAssets, VllmRunner
from ...utils import dummy_hf_overrides

MODEL = "meta-llama/Llama-4-Scout-17B-16E-Instruct"
PROMPT = (
    "<|begin_of_text|><|header_start|>user<|header_end|>\n\n"
    "<|image|>What is in this image?<|eot|>"
    "<|header_start|>assistant<|header_end|>\n\n"
)


def _record_vision_inputs(model):
    model = getattr(model, "module", model)
    model._vision_inputs = []

    def record(module, args):
        # Capturing the tiles for comparison is a deliberate D2H.
        with gpu_sync_allowed():
            model._vision_inputs.append(args[0].float().cpu())

    model.vision_model.patch_embedding.register_forward_pre_hook(record)


def _pop_vision_inputs(model):
    model = getattr(model, "module", model)
    inputs, model._vision_inputs = model._vision_inputs, []
    return torch.cat(inputs)


@pytest.mark.core_model
@pytest.mark.usefixtures("enable_pickle")
@pytest.mark.parametrize("mm_device_do_normalize", [True, False])
def test_vision_input_matches_hf(
    vllm_runner: type[VllmRunner],
    image_assets: ImageTestAssets,
    mm_device_do_normalize: bool,
):
    """The vision tower must receive the tiles the HF processor produces."""
    image_processor = AutoProcessor.from_pretrained(MODEL).image_processor
    expected = [
        image_processor(asset.pil_image, return_tensors="pt")["pixel_values"].float()
        for asset in image_assets
    ]

    with vllm_runner(
        MODEL,
        load_format="dummy",
        hf_overrides=partial(
            dummy_hf_overrides, model_arch="Llama4ForConditionalGeneration"
        ),
        max_model_len=4096,
        max_num_seqs=1,
        enforce_eager=True,
        mm_device_do_normalize=mm_device_do_normalize,
    ) as vllm_model:
        mm_config = vllm_model.llm.llm_engine.model_config.multimodal_config
        vllm_model.apply_model(_record_vision_inputs)
        actual = []
        for asset in image_assets:
            vllm_model.generate_greedy([PROMPT], 1, images=[asset.pil_image])
            actual.extend(vllm_model.apply_model(_pop_vision_inputs))

    assert mm_config.mm_device_do_normalize == mm_device_do_normalize
    # HF rescales and normalizes in bf16, under 2**-8 from the fused norm.
    for tiles, hf_tiles in zip(actual, expected, strict=True):
        torch.testing.assert_close(
            tiles, hf_tiles, rtol=0, atol=2**-8 if mm_device_do_normalize else 0
        )
