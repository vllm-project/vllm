# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.config import DeviceConfig, SchedulerConfig, VllmConfig
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.encoder_budget import MultiModalBudget

from ..models.utils import build_model_context

pytestmark = pytest.mark.cpu_test

MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"


@pytest.mark.parametrize(
    ("image_limit", "max_num_seqs", "num_profile_items"),
    [
        ({"count": 1, "width": 540, "height": 960}, 256, 25),
        ({"count": 1, "width": 540, "height": 960}, 1, 1),
        (1, 256, 1),
    ],
)
def test_profile_items_follow_processed_dummy(
    image_limit: dict[str, int] | int, max_num_seqs: int, num_profile_items: int
):
    ctx = build_model_context(
        MODEL,
        model_config_kwargs={"max_model_len": 32768},
        limit_mm_per_prompt={"image": image_limit, "video": 0},
    )
    vllm_config = VllmConfig(
        model_config=ctx.model_config,
        scheduler_config=SchedulerConfig(
            max_num_batched_tokens=8192,
            max_num_seqs=max_num_seqs,
            max_model_len=32768,
            is_encoder_decoder=False,
        ),
        device_config=DeviceConfig(device="cpu"),
    )
    budget = MultiModalBudget(vllm_config, MULTIMODAL_REGISTRY, enable_cache=False)

    assert budget.mm_max_toks_per_item["image"] == 16384
    assert len(budget.get_dummy_encoder_profile_inputs()) == num_profile_items


def test_analytical_video_chunk_cap_real_model():
    model_context = build_model_context(
        MODEL,
        model_config_kwargs={
            "max_model_len": 32768,
            "mm_encoder_max_patches_per_chunk": 4096,
        },
        limit_mm_per_prompt={"image": 0, "video": 1},
    )

    def make_budget(
        enable_chunked_prefill: bool = True,
        encoder_cache_size: int | None = None,
    ):
        return MultiModalBudget(
            VllmConfig(
                model_config=model_context.model_config,
                scheduler_config=SchedulerConfig(
                    max_num_batched_tokens=8192 if enable_chunked_prefill else 32768,
                    max_num_seqs=2,
                    max_model_len=32768,
                    is_encoder_decoder=False,
                    enable_chunked_prefill=enable_chunked_prefill,
                    encoder_cache_size=encoder_cache_size,
                ),
                device_config=DeviceConfig(device="cpu"),
            ),
            MULTIMODAL_REGISTRY,
            enable_cache=False,
        )

    budget_no_chunked_prefill = make_budget(False)
    for encoder_cache_size in (None, 24576):
        budget = make_budget(True, encoder_cache_size)
        assert (
            budget.mm_max_toks_per_item["video"]
            < budget_no_chunked_prefill.mm_max_toks_per_item["video"]
        )
        assert budget.encoder_compute_budget == budget.mm_max_toks_per_item["video"]
        assert budget.encoder_cache_size == (
            encoder_cache_size or budget.mm_max_toks_per_item["video"]
        )
        assert len(budget.get_dummy_encoder_profile_inputs("video")) >= 1
