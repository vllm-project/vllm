# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from huggingface_hub import snapshot_download
from PIL import Image

from vllm.config import DeviceConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.encoder_budget import MultiModalBudget


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("model", "revision", "wide_size", "expected_tokens"),
    [
        (
            "moonshotai/Kimi-VL-A3B-Instruct",
            "398eede0903cd983a2bfa0cc634e9ac1d843f375",
            (6748, 153),
            1338,
        ),
        (
            "moonshotai/Kimi-VL-A3B-Thinking-2506",
            "aa1730989e7558695b44ee493623e03bd325a994",
            (7083, 489),
            4464,
        ),
    ],
)
def test_kimi_vl_profile_covers_elongated_images(
    model, revision, wide_size, expected_tokens
):
    local_model = snapshot_download(
        model, revision=revision, allow_patterns=["*.json", "*.py", "tiktoken.model"]
    )
    config = VllmConfig(
        model_config=ModelConfig(
            local_model,
            trust_remote_code=True,
            dtype="float32",
            limit_mm_per_prompt={"image": 1},
            max_model_len=8192,
        ),
        scheduler_config=SchedulerConfig(
            max_model_len=8192,
            max_num_batched_tokens=2048,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
        ),
        device_config=DeviceConfig(device="cpu"),
    )
    budget = MultiModalBudget(config, MULTIMODAL_REGISTRY, enable_cache=False)
    processor = budget.processor
    dummy = processor.get_dummy_mm_inputs({"image": 1})
    (profiled,) = dummy["mm_placeholders"]["image"]
    for size in (wide_size, wide_size[::-1]):
        inputs = processor(
            processor.dummy_inputs.get_dummy_text({"image": 1}),
            processor.info.parse_mm_data({"image": Image.new("RGB", size)}),
        )
        (actual,) = inputs["mm_placeholders"]["image"]
        assert actual.get_num_embeds() == expected_tokens
        assert profiled.get_num_embeds() >= actual.get_num_embeds()
        assert budget.encoder_cache_size >= actual.get_num_embeds()
