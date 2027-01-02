# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests verifying EncoderRunner casts outputs to model dtype."""

from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.v1.worker.cpu.encoder_cache import EncoderCache as CPUEncoderCache
from vllm.v1.worker.cpu.encoder_runner import EncoderRunner as CPUEncoderRunner
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache as GPUEncoderCache
from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner as GPUEncoderRunner


@pytest.mark.parametrize(
    "input_dtype",
    [torch.float32, torch.float16, torch.bfloat16],
)
def test_gpu_encoder_runner_casts_outputs_to_model_dtype(input_dtype: torch.dtype):
    target_dtype = torch.bfloat16
    raw = torch.ones((2, 4), dtype=input_dtype)
    model = MagicMock()
    model.embed_multimodal.return_value = [raw]
    runner = GPUEncoderRunner(
        model=model,
        max_num_tokens=16,
        hidden_size=4,
        encoder_cache=GPUEncoderCache(),
        dtype=target_dtype,
        device=torch.device("cpu"),
    )

    with patch(
        "vllm.v1.worker.gpu.mm.encoder_runner.group_and_batch_mm_kwargs",
        return_value=[("image", 1, {"image_embeds": raw})],
    ):
        outputs = runner.execute_mm_encoder([("image", MagicMock())])

    assert len(outputs) == 1
    assert outputs[0].dtype == target_dtype
    if input_dtype == target_dtype:
        assert outputs[0] is raw


@pytest.mark.parametrize(
    "input_dtype",
    [torch.float32, torch.float16, torch.bfloat16],
)
def test_cpu_encoder_runner_casts_outputs_to_model_dtype(input_dtype: torch.dtype):
    target_dtype = torch.bfloat16
    raw = torch.ones((2, 4), dtype=input_dtype)
    model = MagicMock()
    model.embed_multimodal.return_value = [raw]
    runner = CPUEncoderRunner(
        model=model,
        max_num_tokens=16,
        hidden_size=4,
        encoder_cache=CPUEncoderCache(),
        dtype=target_dtype,
        device=torch.device("cpu"),
    )

    with patch(
        "vllm.v1.worker.cpu.encoder_runner.group_and_batch_mm_kwargs",
        return_value=[("image", 1, {"image_embeds": raw})],
    ):
        outputs = runner.execute_mm_encoder([("image", MagicMock())])

    assert len(outputs) == 1
    assert outputs[0].dtype == target_dtype
    if input_dtype == target_dtype:
        assert outputs[0] is raw
