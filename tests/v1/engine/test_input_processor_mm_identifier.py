# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`InputProcessor` keys encoder outputs by LoRA adapter only when the adapter
can change them, i.e. with `enable_tower_connector_lora`."""

import pytest

from vllm import SamplingParams
from vllm.config.utils import hash_factors
from vllm.engine.arg_utils import EngineArgs
from vllm.inputs.engine import mm_input
from vllm.lora.request import LoRARequest
from vllm.multimodal.inputs import PlaceholderRange
from vllm.v1.engine.input_processor import InputProcessor

LORA_FACTORS = {"lora_name": "adapter", "lora_path": "/adapter"}


@pytest.mark.parametrize(
    ("enable_tower_connector_lora", "lora_version", "expected"),
    [
        (False, "1", "image-hash"),
        (True, None, f"{hash_factors(LORA_FACTORS)}:image-hash"),
        (
            True,
            "1",
            f"{hash_factors({**LORA_FACTORS, 'lora_version': '1'})}:image-hash",
        ),
    ],
)
def test_mm_identifier_includes_lora_version(
    enable_tower_connector_lora, lora_version, expected
):
    config = EngineArgs(
        model="llava-hf/llava-1.5-7b-hf",
        max_model_len=2048,
        enable_lora=True,
        enable_tower_connector_lora=enable_tower_connector_lora,
    ).create_engine_config()
    prompt = mm_input(
        prompt_token_ids=[0] * 600,
        mm_kwargs={"image": [None]},
        mm_hashes={"image": ["image-hash"]},
        mm_placeholders={"image": [PlaceholderRange(offset=0, length=576)]},
    )

    request = InputProcessor(config).process_inputs(
        "req",
        prompt,
        SamplingParams(),
        ("generate",),
        lora_request=LoRARequest("adapter", 1, "/adapter", lora_version=lora_version),
    )

    assert request.mm_features is not None
    (feature,) = request.mm_features
    assert feature.identifier == expected
    assert feature.mm_hash == "image-hash"
