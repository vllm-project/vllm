# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from dataclasses import replace
from itertools import product

import pytest
import torch

from vllm.config import CacheConfig
from vllm.distributed.parallel_state import get_world_group
from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.model_executor.layers.mamba.ops import ssu_tuning
from vllm.model_executor.layers.mamba.ops.mamba_ssm import (
    _get_default_ssm_launch_config,
    _try_get_optimal_ssm_config_cached,
    get_ssm_config_file_name,
    get_ssm_configs,
    get_ssm_device_name,
    save_ssm_configs,
    try_get_optimal_ssm_config,
)
from vllm.model_executor.layers.mamba.ops.ssu_tuning import (
    NUM_WARPS_CHOICES,
    SSUShape,
    SSUTuningCase,
    block_size_m_choices,
    tune_ssu_case,
    validate_ssu_config,
)
from vllm.model_executor.warmup import mamba_ssu_autotune
from vllm.model_executor.warmup.triton_autotune import (
    run_config_tuning,
    triton_autotune,
)
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.shutdown import free_before_shutdown

pytestmark = pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="GPU")

SHAPE = SSUShape(
    headdim=64,
    dstate=16,
    nheads=8,
    ngroups=1,
    dtype=torch.bfloat16,
    state_dtype=torch.float32,
)

CASE = SSUTuningCase(SHAPE, batch=4, device=torch.device(current_platform.device_type))


def test_request_batches_are_clipped_and_include_the_max():
    assert SHAPE.request_batches(20) == [1, 8, 16, 20]
    assert SHAPE.request_batches(16) == [1, 8, 16]
    assert replace(SHAPE, nheads=256).request_batches(2048)[-1] == 1024
    assert replace(SHAPE, ngroups=3).request_batches(20) == []


def test_ssu_inputs_match_indexed_mamba2_decode():
    state, _, inputs = ssu_tuning.make_ssu_inputs(CASE)
    assert inputs["A"].stride()[-2:] == (0, 0)
    for name in ("dt", "dt_bias", "D"):
        assert inputs[name].stride(-1) == 0
    assert inputs["state_batch_indices"].tolist() == list(range(1, CASE.batch + 1))
    assert state.shape[0] == CASE.batch + 1
    assert ssu_tuning.ssu_scratch_bytes(CASE) == 2 * state.nbytes


def test_tuned_config_is_a_candidate_and_matches_the_default_output():
    config = tune_ssu_case(CASE, num_iters=3, num_warmup=1)
    assert config is not None
    assert config["BLOCK_SIZE_M"] in block_size_m_choices(SHAPE.headdim)
    assert config["num_warps"] in NUM_WARPS_CHOICES
    assert validate_ssu_config(CASE, config["BLOCK_SIZE_M"], config["num_warps"])


@pytest.mark.parametrize(
    ("default_times", "keeps_default"),
    [
        ([9.0], True),  # The default wins the sweep; no retiming needed.
        ([11.0, None, None], True),
        ([10.1, 10.1, 10.1], True),
        ([11.0, 11.0, 11.0], False),
    ],
)
def test_winner_must_beat_the_default_by_a_margin(
    monkeypatch, default_times, keeps_default
):
    default = _get_default_ssm_launch_config(SHAPE.dstate, CASE.is_blackwell)
    timings = iter(default_times)
    candidates = product(block_size_m_choices(SHAPE.headdim), NUM_WARPS_CHOICES)
    winner = next(c for c in candidates if c != default)

    def fake_benchmark(case, block_size_m, num_warps, **kwargs):
        config = (block_size_m, num_warps)
        if config == default:
            return next(timings)
        return 10.0 if config == winner else 99.0

    monkeypatch.setattr(ssu_tuning, "benchmark_ssu_config", fake_benchmark)
    monkeypatch.setattr(ssu_tuning, "validate_ssu_config", lambda *a, **kw: True)
    chosen = default if keeps_default else winner
    assert tune_ssu_case(CASE) == {"BLOCK_SIZE_M": chosen[0], "num_warps": chosen[1]}


@pytest.fixture
def worker(gpu_model_runner_for_requests):
    from vllm.v1.worker.gpu_worker import Worker

    runner = gpu_model_runner_for_requests
    runner.model = MambaMixer2(
        hidden_size=256,
        ssm_state_size=16,
        conv_kernel_size=4,
        intermediate_size=512,
        use_conv_bias=True,
        use_bias=False,
        num_heads=8,
        head_dim=64,
        model_config=runner.model_config,
        cache_config=CacheConfig(mamba_ssm_cache_dtype="float32"),
    )
    worker = Worker(runner.vllm_config, 0, 0, "env://")
    worker.model_runner = runner
    return worker


@pytest.fixture
def ssu_table(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_TRITON_AUTOTUNE_CACHE_DIR", str(tmp_path / "autotune"))
    get_ssm_configs.cache_clear()
    _try_get_optimal_ssm_config_cached.cache_clear()
    yield mamba_ssu_autotune.MambaSSUConfigTable()
    get_ssm_configs.cache_clear()
    _try_get_optimal_ssm_config_cached.cache_clear()


def test_table_fills_missing_configs_then_has_nothing_left(ssu_table, worker):
    assert mamba_ssu_autotune.discover_ssu_shapes(worker) == {
        replace(SHAPE, dtype=worker.model_config.dtype)
    }
    worker.scheduler_config.max_num_seqs = 8
    results = run_config_tuning([ssu_table], worker, get_world_group())
    assert len(results) == 2  # request batches 1 and 8
    assert set(get_ssm_configs(64, 16, "float32")) == {8, 64}  # batch * nheads
    assert ssu_table.pending_items(worker) == []
    # A later server with more requests only tunes the new request batches.
    worker.scheduler_config.max_num_seqs = 64
    pending = ssu_table.pending_items(worker)
    assert sorted(item.bucket for item in pending) == [16, 32, 64]


def test_worker_shutdown_disables_tuned_lookups(ssu_table, worker):
    worker.vllm_config.kernel_config.enable_triton_autotune = True
    worker.scheduler_config.max_num_seqs = 1
    save_ssm_configs(64, 16, "float32", {8: {"BLOCK_SIZE_M": 16, "num_warps": 2}})
    args = (64, 16, 1, 8, "float32", False)
    try:
        triton_autotune(worker)
        assert try_get_optimal_ssm_config(*args) == (16, 2)
    finally:
        free_before_shutdown(worker.vllm_config)
    assert try_get_optimal_ssm_config(*args) == _get_default_ssm_launch_config(
        16, False
    )


def test_user_table_covers_the_whole_shape(ssu_table, worker, monkeypatch, tmp_path):
    name = get_ssm_config_file_name(64, 16, "float32", get_ssm_device_name())
    config = {"8": {"BLOCK_SIZE_M": 16, "num_warps": 4}}
    (tmp_path / name).write_text(json.dumps(config))
    monkeypatch.setenv("VLLM_TUNED_CONFIG_FOLDER", str(tmp_path))
    worker.scheduler_config.max_num_seqs = 1024
    assert ssu_table.pending_items(worker) == []
