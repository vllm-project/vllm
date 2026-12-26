# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path

import pytest

from tests.utils import single_gpu_only
from vllm import SamplingParams
from vllm.platforms import current_platform

from ...utils import copy_checkpoint_without
from .._correctness import check_mtp_correctness


@pytest.mark.parametrize(
    ["model_setup", "mm_enabled", "expected_accuracy_threshold"],
    [
        pytest.param(
            ("mtp", "vllm/DeepSeek-V3-4layers-MTP-FP8", 1, None),
            False,
            0.0,
            marks=pytest.mark.skipif(
                current_platform.is_device_capability_family(100),
                reason="DeepSeek MTP: TRTLLM MoE top_k check fails on Blackwell",
            ),
        ),  # dummy model
    ],
    ids=["deepseek"],
)
@single_gpu_only
def test_mtp_correctness(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
    model_setup: tuple[str, str, int, str | None],
    mm_enabled: bool,
    expected_accuracy_threshold: float,
    vllm_runner,
):
    check_mtp_correctness(
        monkeypatch,
        sampling_config,
        model_setup,
        mm_enabled,
        expected_accuracy_threshold,
        vllm_runner,
    )


@single_gpu_only
def test_mtp_without_mtp_weights_fails_to_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, vllm_runner
):
    """A quantized checkpoint whose MTP layer was dropped must fail to load
    instead of drafting with uninitialized weights."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    model = copy_checkpoint_without(
        "vllm/DeepSeek-V3-4layers-MTP-FP8", tmp_path, "model.layers.4."
    )
    with (
        pytest.raises(ValueError, match="not initialized from checkpoint"),
        vllm_runner(
            str(model),
            max_model_len=2048,
            speculative_config={"method": "mtp", "num_speculative_tokens": 1},
        ),
    ):
        pass
