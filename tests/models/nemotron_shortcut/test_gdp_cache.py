# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.v1.core.test_prefix_caching import (
    _make_hybrid_kv_cache_config,
    _run_mamba_finished_request,
    make_kv_cache_manager,
    make_request,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.request import RequestStatus


def check_prompt_retention(manager: type[MambaManager]) -> None:
    init_none_hash(sha256)
    config = _make_hybrid_kv_cache_config(16, 32, ["full", "mamba"])
    config.kv_cache_groups[1].manager_config = manager.config(
        enable_prefix_caching=True,
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=4,
    )
    cache = make_kv_cache_manager(
        config, max_model_len=128, hash_block_size=4, retention_interval=0
    )
    prompt = list(range(21))
    active = make_request("active", prompt, 4, sha256)
    assert cache.allocate_slots(active, len(prompt))
    active.status = RequestStatus.RUNNING
    active.num_computed_tokens = len(prompt)

    other = make_request("other", [99] * 16, 4, sha256)
    _run_mamba_finished_request(cache, other, [16])
    for token in range(16):
        cache.new_step_starts()
        active.append_output_token_ids(token)
        assert cache.allocate_slots(active, 1)
        active.num_computed_tokens += 1

    reader = make_request("reader", prompt, 4, sha256)
    _, before, _ = cache.get_computed_blocks(reader)
    assert before > 0, "The active prompt must be reusable before eviction"

    pool = cache.block_pool
    uncached = pool.get_num_uncached_free_blocks(pool.num_gpu_blocks)
    pool.get_new_blocks(uncached + 1)
    _, after, _ = cache.get_computed_blocks(reader)
    if after < before:
        pytest.fail("Eviction shortened the reusable prefix of the active prompt")


@pytest.mark.cpu_test
def test_gdp_keeps_prompt_during_decode():
    from vllm.models.nemotron_shortcut.nvidia.gdp import GDPStateManager

    check_prompt_retention(GDPStateManager)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("status", "steps", "length", "expected"),
    [
        (RequestStatus.FINISHED_STOPPED, 4, 751, (704, 512)),
        (RequestStatus.FINISHED_ABORTED, 4, 751, (0, 0)),
        (RequestStatus.RUNNING, 15, 751, (0, 0)),
        (RequestStatus.RUNNING, 16, 751, (704, 512)),
        (RequestStatus.FINISHED_STOPPED, 4, 1265, (1024, 1024)),
        (RequestStatus.RUNNING, 16, 1265, (1024, 1024)),
    ],
)
def test_gdp_prompt_reuse_under_pressure(status, steps, length, expected):
    from vllm.models.nemotron_shortcut.nvidia.gdp import GDPStateManager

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
    )
    pool = cache.block_pool

    def prefill(name, token):
        req = make_request(name, [token] * length, 64, sha256)
        for size in (512, length - 512):
            assert cache.allocate_slots(req, size)
            _, detached = cache.take_mamba_prefill_checkpoints()
            pool.free_blocks(detached)
            req.num_computed_tokens += size
            cache.new_step_starts()
        return req

    active = prefill("active", 0)
    active.append_output_token_ids(42)
    assert cache.allocate_slots(active, 1)
    active.num_computed_tokens += 1
    cache.free(prefill("other", 1))
    for token in range(4, steps):
        cache.new_step_starts()
        active.append_output_token_ids(token)
        assert cache.allocate_slots(active, 1)
        active.num_computed_tokens += 1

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
