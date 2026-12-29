# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import partial
from unittest.mock import MagicMock, Mock

import pytest
import torch

from benchmarks.kernels import benchmark_moe
from vllm.platforms.cpu import CpuPlatform


@pytest.fixture
def tune(monkeypatch):
    # Run the actor method locally without starting Ray or allocating a GPU.
    monkeypatch.setattr("vllm.platforms.current_platform", CpuPlatform())
    monkeypatch.setattr(benchmark_moe, "clear_triton_cache", lambda: None)
    return partial(
        benchmark_moe.BenchmarkWorker.tune,
        num_tokens=65,
        num_experts=8,
        shard_intermediate_size=512,
        hidden_size=512,
        topk=2,
        dtype=torch.bfloat16,
        use_fp8_w8a8=False,
        use_int8_w8a16=False,
        use_int4_w4a16=True,
        block_quant_shape=[0, 128],
        use_deep_gemm=False,
    )


@pytest.mark.parametrize("fail", [False, True], ids=["success", "exception"])
def test_tune_closes_progress_bar(monkeypatch, tune, fail):
    configs = [{"BLOCK_SIZE_M": 16}, {"BLOCK_SIZE_M": 32}]
    pbar = MagicMock(spec=benchmark_moe.tqdm)
    pbar.__iter__.return_value = configs
    timings = [ValueError("tuning failed")] if fail else [2.0, 1.0]
    monkeypatch.setattr(benchmark_moe, "tqdm", lambda _: pbar)
    monkeypatch.setattr(benchmark_moe, "benchmark_config", Mock(side_effect=timings))

    if fail:
        with pytest.raises(ValueError, match="tuning failed"):
            tune(search_space=configs)
    else:
        assert tune(search_space=configs) == configs[1]
    pbar.close.assert_called_once_with()
