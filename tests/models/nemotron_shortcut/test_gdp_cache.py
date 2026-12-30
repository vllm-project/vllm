# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.v1.core.test_prefix_caching import (
    _make_hybrid_kv_cache_config,
    make_kv_cache_manager,
    make_request,
)
from vllm.models.nemotron_shortcut.nvidia.gdp import GDPStateManager
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("interval", [12, 16.0, "16"])
def test_invalid_gdp_prompt_refresh_interval(interval):
    with pytest.raises(ValueError, match="gdp_prompt_refresh_interval"):
        GDPStateManager.config(prompt_refresh_interval=interval)


@pytest.mark.parametrize(
    ("status", "steps", "length", "interval", "expected"),
    [
        (RequestStatus.FINISHED_STOPPED, 4, 751, None, (704, 512)),
        (RequestStatus.FINISHED_ABORTED, 4, 751, None, (0, 0)),
        (RequestStatus.RUNNING, 15, 751, None, (0, 0)),
        (RequestStatus.RUNNING, 16, 751, None, (704, 512)),
        (RequestStatus.RUNNING, 8, 751, 8, (704, 512)),
        (RequestStatus.RUNNING, 16, 751, 32, (0, 0)),
        (RequestStatus.RUNNING, 32, 751, 32, (704, 512)),
        (RequestStatus.FINISHED_STOPPED, 4, 1265, None, (1024, 1024)),
        (RequestStatus.RUNNING, 16, 1265, None, (1024, 1024)),
    ],
)
def test_gdp_prompt_reuse_under_pressure(status, steps, length, interval, expected):
    _check_prompt_reuse(status, steps, length, interval, expected)


@pytest.mark.parametrize(
    ("status", "steps"),
    [(RequestStatus.FINISHED_STOPPED, 4), (RequestStatus.RUNNING, 16)],
)
def test_gdp_prompt_reuse_with_checkpoint_backoff(status, steps):
    _check_prompt_reuse(status, steps, 1265, None, (1152, 1152), backoff=80)


def _check_prompt_reuse(status, steps, length, interval, expected, backoff=0):
    init_none_hash(sha256)
    config = _make_hybrid_kv_cache_config(512, 96, ["full", "mamba"])
    policy = GDPStateManager.config(
        enable_prefix_caching=True,
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=64,
    )
    if interval is not None:
        policy = policy.replace_params(prompt_refresh_interval=interval)
    config.kv_cache_groups[1].manager_config = policy
    cache = make_kv_cache_manager(
        config,
        max_model_len=4096,
        enable_caching=True,
        hash_block_size=64,
        retention_interval=0,
        mamba_prompt_checkpoint_backoff=backoff,
    )
    pool = cache.block_pool

    sampling = SamplingParams(max_tokens=steps)
    active = make_request("active", [0] * length, 64, sha256, sampling_params=sampling)
    for size in (512, length - 512):
        cache.new_step_starts()
        assert cache.allocate_slots(active, size)
        active.num_computed_tokens += size

    for step in range(3, steps + 1):
        cache.new_step_starts()
        active.append_output_token_ids(step)
        assert cache.allocate_slots(active, 1)
        active.num_computed_tokens += 1
        if step == 4:
            other = make_request("other", [1] * 1024, 64, sha256)
            assert cache.allocate_slots(other, other.num_tokens)
            cache.free(other)

    active.status = status
    # Evict during decode or after completion, leaving two of the original free blocks.
    reclaim = pool.get_num_free_blocks() - 2
    if active.is_finished():
        cache.free(active)
    pressure = pool.get_new_blocks(reclaim)
    if not active.is_finished():
        cache.free(active)
    cache.new_step_starts()

    def hit(length):
        reader = make_request("reader", [0] * length + [1], 64, sha256)
        return cache.get_computed_blocks(reader)[1]

    assert (hit(length), hit(length - 96)) == expected
    cache.free_blocks(pressure)
    assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1


@pytest.mark.parametrize(
    ("backoff", "edited", "expected"),
    [(0, 1, 1024), (0, 70, 1024), (80, 1, 1216), (80, 70, 1216), (80, 100, 0)],
)
def test_gdp_prompt_checkpoint_backoff(backoff, edited, expected):
    """A backoff keeps the prompt state just before an edited tail, where the
    default falls back to the last whole block."""
    init_none_hash(sha256)
    config = _make_hybrid_kv_cache_config(512, 96, ["full", "mamba"])
    config.kv_cache_groups[1].manager_config = GDPStateManager.config(
        enable_prefix_caching=True,
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=64,
    )
    cache = make_kv_cache_manager(
        config,
        max_model_len=4096,
        enable_caching=True,
        hash_block_size=64,
        retention_interval=0,
        mamba_prompt_checkpoint_backoff=backoff,
    )
    prompt = [0] * 1300
    first = make_request("first", prompt, 64, sha256)
    for size in (512, 788):
        cache.new_step_starts()
        assert cache.allocate_slots(first, size)
        first.num_computed_tokens += size
    cache.new_step_starts()
    first.append_output_token_ids(1)
    assert cache.allocate_slots(first, 1)
    first.num_computed_tokens += 1
    first.status = RequestStatus.FINISHED_STOPPED
    cache.free(first)
    cache.new_step_starts()

    reader = make_request("reader", prompt[:-edited] + [1] * 200, 64, sha256)
    assert cache.get_computed_blocks(reader)[1] == expected
