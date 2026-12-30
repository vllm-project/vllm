# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.v1.core.test_prefix_caching import (
    _make_hybrid_kv_cache_config,
    make_kv_cache_manager,
    make_request,
)
from vllm.config import CacheConfig, VllmConfig
from vllm.models.nemotron_shortcut.nvidia.prompt_cache import (
    GDPStateManager,
    ShortcutAttentionManager,
    prompt_lookback,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test

# These fixtures explicitly exercise local partial checkpoints.
LOCAL_CACHE = (
    {"enable_snapshot_cache": False}
    if hasattr(CacheConfig(), "enable_snapshot_cache")
    else {}
)


@pytest.mark.parametrize("interval", [12, 16.0, "16"])
def test_invalid_gdp_prompt_refresh_interval(interval):
    with pytest.raises(ValueError, match="gdp_prompt_refresh_interval"):
        GDPStateManager.config(prompt_refresh_interval=interval)


@pytest.mark.parametrize("tokens", [-1, True, 16.5, "16", None])
def test_invalid_gdp_tail_lookback(tokens):
    config = VllmConfig(additional_config={"gdp_tail_lookback_tokens": tokens})
    with pytest.raises(ValueError, match="gdp_tail_lookback_tokens"):
        prompt_lookback(config)


@pytest.mark.parametrize(
    ("status", "steps", "length", "interval", "lookback", "expected"),
    [
        (RequestStatus.FINISHED_STOPPED, 4, 751, None, None, (704, 512)),
        (RequestStatus.FINISHED_ABORTED, 4, 751, None, None, None),
        (RequestStatus.RUNNING, 15, 751, None, None, None),
        (RequestStatus.RUNNING, 16, 751, None, None, (704, 512)),
        (RequestStatus.RUNNING, 8, 751, 8, None, (704, 512)),
        (RequestStatus.RUNNING, 16, 751, 32, None, None),
        (RequestStatus.RUNNING, 32, 751, 32, None, (704, 512)),
        (RequestStatus.FINISHED_STOPPED, 4, 1265, None, None, (1024, 1024)),
        (RequestStatus.RUNNING, 16, 1265, None, None, (1024, 1024)),
        # The latest reusable position is 1472. A 96-token edit crosses it.
        (RequestStatus.FINISHED_STOPPED, 4, 1519, None, 0, (1472, 0)),
        (RequestStatus.FINISHED_STOPPED, 4, 1519, None, 65, (1344, 1344)),
        (RequestStatus.FINISHED_STOPPED, 4, 1519, None, 384, (1088, 1088)),
        (RequestStatus.FINISHED_STOPPED, 4, 1265, None, 384, (1024, 1024)),
        # Decode fills the partial page before the prompt is reused.
        (RequestStatus.RUNNING, 32, 1519, None, 384, (1088, 1088)),
    ],
)
def test_gdp_prompt_reuse_under_pressure(
    status, steps, length, interval, lookback, expected
):
    if expected is None:
        # Before refresh or after an abort, retention is up to the core policy.
        expected = prompt_hits(MambaManager, status, steps, length)
    assert (
        prompt_hits(GDPStateManager, status, steps, length, interval, lookback)
        == expected
    )


def prompt_hits(manager, status, steps, length, interval=None, lookback=None):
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
        if lookback:
            config.kv_cache_groups[0].manager_config = ShortcutAttentionManager.config(
                tail_lookback_tokens=lookback
            )
    config.kv_cache_groups[1].manager_config = policy
    cache = make_kv_cache_manager(
        config,
        max_model_len=4096,
        enable_caching=True,
        hash_block_size=64,
        retention_interval=0,
        **LOCAL_CACHE,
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

    hits = hit(length), hit(length - 96)
    cache.free_blocks(pressure)
    assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1
    return hits


@pytest.mark.parametrize(
    "first,second,expected,backup",
    [
        (3201, 3970, 3840, 3200),
        (3329, 7357, 7216, 3328),
        (7800, 9000, 8864, 7664),
        (7800, 11200, 11056, 7664),
    ],
)
@pytest.mark.parametrize("decode_steps", [256, 4096])
def test_gdp_resume_after_tail_edit(first, second, expected, backup, decode_steps):
    """Keep both the new checkpoint and the incoming hit through cache pressure."""
    init_none_hash(sha256)
    page, unit = 3456, 16
    config = _make_hybrid_kv_cache_config(page, 40, ["full", "mamba"])
    config.kv_cache_groups[0].manager_config = ShortcutAttentionManager.config(
        tail_lookback_tokens=128
    )
    config.kv_cache_groups[1].manager_config = GDPStateManager.config(
        enable_prefix_caching=True,
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=unit,
        tail_lookback_tokens=128,
    )
    cache = make_kv_cache_manager(
        config,
        max_model_len=16384,
        enable_caching=True,
        hash_block_size=unit,
        retention_interval=0,
        **LOCAL_CACHE,
        num_hash_lookahead_tokens=1,
    )
    pool = cache.block_pool

    def request(name, tokens):
        return make_request(name, tokens, unit, sha256, num_hash_lookahead_tokens=1)

    def advance(req, end, hit=0, blocks=None):
        cache.new_step_starts()
        assert cache.allocate_slots(
            req,
            end - req.num_computed_tokens - hit,
            num_new_computed_tokens=hit,
            new_computed_blocks=blocks,
        )
        _, copies = cache.take_kv_cache_block_copies()
        _, states = cache.take_mamba_prefill_checkpoints()
        pool.free_blocks(copies)
        pool.free_blocks(states)
        req.num_computed_tokens = end

    a = request("a", [1] * first)
    if first > page:
        advance(a, page)
    advance(a, first)
    a.status = RequestStatus.FINISHED_STOPPED
    cache.free(a)

    tokens = [1] * first + [2] * (second - first)
    b = request("b", tokens)
    cache.new_step_starts()
    blocks, hit, _ = cache.get_computed_blocks(b)
    assert hit == backup
    advance(b, second, hit, blocks)
    for step in range(decode_steps):
        b.append_output_token_ids(3)
        advance(b, second + step + 1)
        if step % (decode_steps // 32) == 0:
            rival = request(f"other-{step}", [step + 10] * 512)
            advance(rival, 512)
            rival.status = RequestStatus.FINISHED_STOPPED
            cache.free(rival)
    b.status = RequestStatus.FINISHED_STOPPED
    cache.free(b)
    cache.new_step_starts()
    for edit, reused in ((32, expected), (256, backup), (0, expected)):
        c = request("c", tokens[: second - edit] + [4] * 300)
        assert cache.get_computed_blocks(c)[1] == reused
    assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1
