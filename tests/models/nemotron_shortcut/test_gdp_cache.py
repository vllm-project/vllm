# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.config_utils import create_test_model_config
from tests.v1.core.test_prefix_caching import (
    _make_hybrid_kv_cache_config,
    make_kv_cache_manager,
    make_request,
)
from vllm.config import SpeculativeConfig, VllmConfig
from vllm.models.nemotron_shortcut.nvidia.gdp import (
    GDPStateManager,
    attention_config,
    prompt_lookback,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import KVCacheLayerConfig
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("interval", [12, 16.0, "16"])
def test_invalid_gdp_prompt_refresh_interval(interval):
    with pytest.raises(ValueError, match="gdp_prompt_refresh_interval"):
        GDPStateManager.config(prompt_refresh_interval=interval)


@pytest.mark.parametrize("tokens", [-1, True, 16.5, "16", None])
def test_invalid_gdp_tail_lookback(tokens):
    config = VllmConfig(additional_config={"gdp_tail_lookback_tokens": tokens})
    with pytest.raises(ValueError, match="gdp_tail_lookback_tokens"):
        prompt_lookback(config)


def test_gdp_tail_lookback_with_external_draft():
    target = create_test_model_config()
    config = VllmConfig()
    config.speculative_config = SpeculativeConfig(
        method="eagle3",
        model=target.model,
        target_model_config=target,
        target_parallel_config=config.parallel_config,
        num_speculative_tokens=2,
    )
    assert prompt_lookback(config) == 0
    config.additional_config = {"gdp_tail_lookback_tokens": 0}
    assert prompt_lookback(config) == 0
    config.additional_config = {"gdp_tail_lookback_tokens": 128}
    with pytest.raises(ValueError, match="separate draft model"):
        prompt_lookback(config)


@pytest.mark.parametrize(
    ("status", "steps", "length", "interval", "expected"),
    [
        (RequestStatus.FINISHED_STOPPED, 4, 751, None, (576, 576)),
        (RequestStatus.FINISHED_ABORTED, 4, 751, None, None),
        (RequestStatus.RUNNING, 15, 751, None, None),
        (RequestStatus.RUNNING, 16, 751, None, (576, 576)),
        (RequestStatus.RUNNING, 8, 751, 8, (576, 576)),
        (RequestStatus.RUNNING, 16, 751, 32, None),
        (RequestStatus.RUNNING, 32, 751, 32, (576, 576)),
        (RequestStatus.FINISHED_STOPPED, 4, 1265, None, (1088, 1088)),
        (RequestStatus.RUNNING, 16, 1265, None, (1088, 1088)),
    ],
)
def test_gdp_prompt_reuse_under_pressure(status, steps, length, interval, expected):
    if expected is None:
        # Before a refresh, eviction is up to the core policy.
        expected = prompt_hits(MambaManager, status, steps, length)
    assert prompt_hits(GDPStateManager, status, steps, length, interval) == expected


@pytest.mark.parametrize(
    "lookback,expected", [(0, (1472, 0)), (None, (1344, 1344)), (64, (1408, 1408))]
)
def test_gdp_tail_edit_after_page_fills(lookback, expected):
    # Decode crosses 1536. A 96-token edit invalidates the state at 1472.
    hits = prompt_hits(
        GDPStateManager, RequestStatus.RUNNING, 32, 1519, lookback=lookback
    )
    assert hits == expected


@pytest.mark.parametrize("lookback", [None, 0])
@pytest.mark.parametrize(
    "prompt_len,output_len,end", [(1500, 0, 512), (257, 260, 512), (257, 128, 384)]
)
def test_gdp_resume_after_copy(prompt_len, output_len, end, lookback):
    """A resume past the prompt must keep both hits even on a partially filled page."""
    cache = prompt_cache(GDPStateManager, lookback=lookback)
    original_pages: set[int] = set()
    for length in (257, 321):
        req = make_request(str(length), [0] * length, 64, sha256)
        assert cache.allocate_slots(req, length)
        req.num_computed_tokens = length
        original_pages.update(cache.get_block_ids(req.request_id)[0])
        cache.free_blocks(cache.take_mamba_prefill_checkpoints()[1])
        cache.free(req)
        cache.new_step_starts()

    active = make_request(
        "active",
        [0] * prompt_len,
        64,
        sha256,
        sampling_params=SamplingParams(max_tokens=512),
    )
    if output_len:
        active.append_output_token_ids([0] * output_len)
        active.status = RequestStatus.PREEMPTED
        active.num_preemptions = 1
    blocks, hit, _ = cache.get_computed_blocks(active)
    assert hit == 320
    assert cache.allocate_slots(active, end - hit, hit, blocks)
    active.num_computed_tokens = end
    cache.free_blocks(cache.take_kv_cache_block_copies()[1])
    cache.new_step_starts()
    cache.evict_blocks(original_pages)

    reader = make_request("reader", [0] * 330, 64, sha256)
    assert cache.get_computed_blocks(reader)[1] == hit
    if output_len:
        replay = make_request("replay", [0] * prompt_len, 64, sha256)
        assert cache.get_computed_blocks(replay)[1] == 256
    cache.free(active)


def prompt_cache(manager, interval=None, lookback=None):
    init_none_hash(sha256)
    config = _make_hybrid_kv_cache_config(512, 96, ["full", "mamba"])
    policy = manager.config(
        enable_prefix_caching=True,
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=64,
    )
    if interval is not None:
        policy = policy.replace_params(prompt_refresh_interval=interval)
    if lookback is not None:
        policy = policy.replace_params(tail_lookback_tokens=lookback)
    if manager is GDPStateManager:
        group = config.kv_cache_groups[0]
        layer = KVCacheLayerConfig(
            group.manager_config, next(iter(group.kv_cache_specs.values()))
        )
        extra = {} if lookback is None else {"gdp_tail_lookback_tokens": lookback}
        group.manager_config = attention_config(
            layer, VllmConfig(additional_config=extra)
        ).manager_config
    config.kv_cache_groups[1].manager_config = policy
    return make_kv_cache_manager(
        config,
        max_model_len=4096,
        enable_caching=True,
        hash_block_size=64,
        retention_interval=0,
        enable_snapshot_cache=False,
    )


def prompt_hits(manager, status, steps, length, interval=None, lookback=None):
    cache = prompt_cache(manager, interval, lookback)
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

    hits = hit(length), hit(length - 96)
    cache.free_blocks(pressure)
    assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1
    return hits
