# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.config.watermarking import WatermarkConfig
from vllm.model_executor.warmup.watermark_sample_warmup import watermark_sample_warmup
from vllm.platforms import current_platform
from vllm.v1.watermarking.factory import create_watermarker
from vllm.v1.watermarking.gpu_sampler import GPUWatermarkSampler
from vllm.v1.watermarking.spec_decode import create_speculative_target_watermarker
from vllm.v1.watermarking.watermarker import RandomSampler


def make_warmup_worker(config, *, speculative=False, use_fp64=False, device="cpu"):
    watermarker = create_watermarker(config)
    if speculative:
        watermarker = create_speculative_target_watermarker(watermarker)
    sampler = Mock(
        spec=GPUWatermarkSampler, watermarker=watermarker, use_fp64_gumbel=use_fp64
    )
    return SimpleNamespace(
        device=torch.device(device),
        model_runner=SimpleNamespace(sampler=sampler),
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(
                get_vocab_size=lambda: 128, dtype=torch.bfloat16
            ),
            watermark_config=config,
        ),
    )


@pytest.mark.parametrize(
    ("algorithm", "speculative", "use_fp64"),
    [
        ("gumbel", False, False),
        ("dual_key_gumbel", False, True),
        ("dual_key_gumbel", True, True),
        ("synthid_text", False, True),
    ],
)
def test_warms_runner_watermarker(
    monkeypatch, caplog_vllm, algorithm, speculative, use_fp64
):
    config = WatermarkConfig(key=42, algorithm=algorithm, context_width=3)
    worker = make_warmup_worker(config, speculative=speculative, use_fp64=use_fp64)
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(
        RandomSampler, "__call__", lambda self, logits: logits.argmax(-1)
    )
    watermarker = worker.model_runner.sampler.watermarker
    sample = watermarker.sample
    completed = []

    def record_sample(logits, contexts, random_sampler=None, skip_mask=None):
        result = sample(
            logits, contexts, random_sampler=random_sampler, skip_mask=skip_mask
        )
        completed.append((logits, contexts, random_sampler, skip_mask))
        return result

    monkeypatch.setattr(watermarker, "sample", record_sample)

    watermark_sample_warmup(worker)

    assert "Skipping watermark sampler warmup." not in caplog_vllm.text
    dtypes = []
    for logits, contexts, random_sampler, skip_mask in completed:
        dtypes.append(logits.dtype)
        assert logits.shape == (1, 128)
        assert contexts.shape == (1, 3) and contexts.dtype == torch.int32
        assert skip_mask.dtype == torch.bool and not skip_mask.item()
        assert random_sampler.expanded_idx_mapping.dtype == torch.int64
        assert random_sampler.temperatures.dtype == torch.float32
        assert random_sampler.temperatures.item() == 1
        assert random_sampler.seeds.dtype == torch.int64
        assert random_sampler.positions.dtype == torch.int64
        assert random_sampler.use_fp64 is use_fp64
    assert len(dtypes) == 2 and set(dtypes) == {torch.bfloat16, torch.float32}


@pytest.mark.parametrize("guard", ["no_config", "no_sampler", "off_cuda"])
def test_warmup_guards(monkeypatch, caplog_vllm, guard):
    worker = make_warmup_worker(WatermarkConfig(key=42))
    sample = Mock()
    monkeypatch.setattr(worker.model_runner.sampler.watermarker, "sample", sample)
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: guard != "off_cuda")
    if guard == "no_config":
        worker.vllm_config.watermark_config = None
    if guard == "no_sampler":
        worker.model_runner.sampler = None

    watermark_sample_warmup(worker)

    sample.assert_not_called()
    assert "Skipping watermark sampler warmup." not in caplog_vllm.text


def test_warmup_failure_does_not_abort_startup(monkeypatch, caplog_vllm):
    worker = make_warmup_worker(WatermarkConfig(key=42))
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(
        worker.model_runner.sampler.watermarker,
        "sample",
        Mock(side_effect=RuntimeError("no triton")),
    )

    watermark_sample_warmup(worker)

    assert "Skipping watermark sampler warmup." in caplog_vllm.text
