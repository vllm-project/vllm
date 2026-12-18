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


def test_measured_budget_ignores_profiling_size_hints():
    """Profiling size hints in limit_mm_per_prompt are not enforced on
    requests, so they must not shrink the budget sized from max_num_frames."""

    def budget(video_limit: dict[str, int] | int) -> tuple[int, int]:
        ctx = build_model_context(
            MODEL,
            model_config_kwargs={
                "max_model_len": 32768,
                "media_io_kwargs": {"video": {"num_frames": -1, "max_num_frames": 128}},
            },
            limit_mm_per_prompt={"image": 0, "video": video_limit},
        )
        vllm_config = VllmConfig(
            model_config=ctx.model_config,
            scheduler_config=SchedulerConfig(
                max_num_batched_tokens=4096,
                max_model_len=32768,
                is_encoder_decoder=False,
            ),
            device_config=DeviceConfig(device="cpu"),
        )
        mm_budget = MultiModalBudget(
            vllm_config, MULTIMODAL_REGISTRY, enable_cache=False
        )
        return mm_budget.encoder_compute_budget, mm_budget.encoder_cache_size

    hinted = budget({"count": 1, "width": 224, "height": 224, "num_frames": 2})

    assert hinted == budget(1)
    # A 64-frame 448x448 video, within the frame limit, has 8192 embeddings.
    assert min(hinted) >= 8192
