# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from transformers import AutoConfig, AutoProcessor

from tests.models.utils import GenerateModelInfo
from vllm.model_executor.models.cohere2_vision import (
    Cohere2VisionForConditionalGeneration,
)

from .ppl_utils import vqa_ppl_test

MODEL = GenerateModelInfo(
    "hf-tiny-v2/tiny-random-Cohere2VisionForConditionalGeneration",
    revision="ca5be3c9df07de3d3df3b5b016e11ee5f03e3591",
    hf_overrides={"text_config": {"max_position_embeddings": 1280}},
    ignore_token_ids=[255033, 255034, 255035],
    max_model_len=1280,
)


@pytest.mark.parametrize(
    "weight_name",
    [
        "model.vision_tower.embeddings.patch_embedding.weight",
        "model.vision_tower.vision_model.embeddings.patch_embedding.weight",
    ],
)
def test_vision_tower_weight_mapping(weight_name: str):
    mapped_name = Cohere2VisionForConditionalGeneration.hf_to_vllm_mapper.map_name(
        weight_name
    )
    assert mapped_name == "vision_tower.vision_model.embeddings.patch_embedding.weight"


@pytest.mark.parametrize("mm_device_do_normalize", [True, False])
def test_ppl(hf_runner, vllm_runner, mm_device_do_normalize: bool):
    processor = AutoProcessor.from_pretrained(MODEL.name, revision=MODEL.revision)
    config = AutoConfig.from_pretrained(MODEL.name, revision=MODEL.revision)
    processor.patch_size = config.vision_config.image_size // (
        config.vision_config.patch_size * config.downsample_factor
    )
    config.image_token_id = processor.image_token_id
    config.text_config.max_position_embeddings = MODEL.max_model_len

    vqa_ppl_test(
        hf_runner,
        vllm_runner,
        MODEL,
        processor=processor,
        hf_model_kwargs={"config": config},
        vllm_extra_kwargs={"mm_device_do_normalize": mm_device_do_normalize},
    )
