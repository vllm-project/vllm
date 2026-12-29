# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.test_config import (
    _make_mamba_hybrid_kv_cache_config,
    _make_vllm_config,
)
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    MockOffloadingSpec,
    make_kv_cache_group,
)
from tests.v1.kv_connector.unit.utils import as_single_stage, create_request
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import (
    RequestOffloadState,
    SchedulerOffloadConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.boundary import (  # noqa: E501
    collect_finished_decode_states,
    resolve_cached_decode_states,
)
from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec
from vllm.v1.kv_offload.base import RequestOffloadingContext
from vllm.v1.request import RequestStatus


def _hybrid_scheduler_config(
    *,
    attn_block_size: int,
    mamba_block_size: int,
    dcp: int,
    num_speculative_tokens: int = 0,
) -> SchedulerOffloadConfig:
    vllm_config = _make_vllm_config(
        extra_config={"offload_prompt_only": False},
        decode_context_parallel_size=dcp,
        tensor_parallel_size=max(dcp, 1),
    )
    vllm_config.cache_config.block_size = attn_block_size
    vllm_config.cache_config.prefix_cache_retention_interval = 0
    vllm_config.num_hash_lookahead_tokens = num_speculative_tokens
    mamba_spec = MambaSpec(
        block_size=mamba_block_size,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
    )
    kv_cache_config = _make_mamba_hybrid_kv_cache_config()
    kv_cache_config.kv_cache_groups[1] = make_kv_cache_group(
        ["mamba_layer"],
        mamba_spec,
        MambaManager,
        MambaManager.config(
            enable_prefix_caching=True,
            num_speculative_blocks=1 if num_speculative_tokens else 0,
        ),
    )
    kv_cache_config.kv_cache_groups[0] = make_kv_cache_group(
        ["full_layer"],
        AttentionSpec(
            block_size=attn_block_size,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
        ),
    )
    kv_cache_config = as_single_stage(kv_cache_config)
    offloading_config = build_offloading_config(vllm_config, kv_cache_config)
    return SchedulerOffloadConfig.from_spec(
        MockOffloadingSpec(offloading_config), vllm_config, kv_cache_config
    )


def _finish_request(
    request, *, computed_tokens: int, tokens_per_hash: int, lookahead: int = 0
) -> None:
    while len(request.all_token_ids) < computed_tokens:
        request.append_output_token_ids(1)
    request.num_computed_tokens = computed_tokens
    request.block_hashes = [
        BlockHash(bytes(f"h{i}", "ascii"))
        for i in range(max(0, computed_tokens - lookahead) // tokens_per_hash)
    ]


def _req_status(config: SchedulerOffloadConfig, request) -> RequestOffloadState:
    return RequestOffloadState(
        config=config,
        req=request,
        offloading_context=RequestOffloadingContext(),
    )


@pytest.mark.cpu_test
def test_collect_finished_decode_states_uses_common_grid_384_768():
    """Finish offload aligns with Core sparse retention at lcm(384, 768)."""
    config = _hybrid_scheduler_config(attn_block_size=384, mamba_block_size=384, dcp=2)
    assert config.scheduler_block_size == 768

    prompt_tokens = 48
    computed_tokens = 2784
    request = create_request(
        num_tokens=prompt_tokens, block_size=config.tokens_per_hash
    )
    _finish_request(
        request,
        computed_tokens=computed_tokens,
        tokens_per_hash=config.tokens_per_hash,
    )
    request.status = RequestStatus.FINISHED_STOPPED
    mamba_block_idx = 2304 // config.kv_group_configs[1].tokens_per_block - 1
    block_ids = (
        [list(range(10))],
        [0] * mamba_block_idx + [42],
    )

    states = collect_finished_decode_states(
        config, _req_status(config, request), block_ids, lambda *_: None
    )
    assert states == [(1, 42, 2304)]
    assert all(boundary != 2688 for _, _, boundary in states)


@pytest.mark.cpu_test
def test_collect_finished_decode_states_equal_block_sizes():
    """When lcm equals the Mamba block, behavior matches the prior per-group rule."""
    block_size = 16
    config = _hybrid_scheduler_config(
        attn_block_size=block_size, mamba_block_size=block_size, dcp=1
    )
    assert config.scheduler_block_size == block_size

    prompt_tokens = 48
    computed_tokens = 107
    request = create_request(
        num_tokens=prompt_tokens, block_size=config.tokens_per_hash
    )
    _finish_request(
        request,
        computed_tokens=computed_tokens,
        tokens_per_hash=config.tokens_per_hash,
    )
    request.status = RequestStatus.FINISHED_STOPPED
    mamba_block_idx = 96 // block_size - 1
    block_ids = ([list(range(10))], [0] * mamba_block_idx + [7])

    states = collect_finished_decode_states(
        config, _req_status(config, request), block_ids, lambda *_: None
    )
    assert states == [(1, 7, 96)]


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    (
        "attn_block_size",
        "mamba_block_size",
        "dcp",
        "prompt_tokens",
        "computed_tokens",
        "in_flight_tokens",
        "num_speculative_tokens",
    ),
    [
        # Equal block sizes: the common grid is the Mamba block.
        (16, 16, 1, 48, 107, 0, 0),
        # lcm(384 * 2, 384): the retained boundary is the common grid, not the
        # Mamba block that `num_computed_tokens` alone would pick.
        (384, 384, 2, 48, 2784, 0, 0),
        # Async scheduling: the last 5 tokens are still in flight, so the
        # confirmed boundary is 96 (not the 112 `num_computed_tokens` gives).
        (16, 16, 1, 48, 112, 5, 0),
        # The last common boundary is still inside the prompt: Core keeps no
        # decode state, so no checkpoint may be stored.
        (16, 16, 1, 112, 115, 0, 0),
        # Async MTP: lookahead=1 with confirmed=107 keeps the boundary at 96.
        (16, 16, 1, 48, 112, 5, 1),
        # Lookahead=1 lags at exact boundary 96 (80 hashed): neither Core nor
        # the connector stores 96.
        (16, 16, 1, 48, 96, 0, 1),
    ],
)
@pytest.mark.parametrize("num_preemptions", [0, 1])
@pytest.mark.parametrize("resumable", [False, True])
def test_decode_state_sources_match_core_decode_resume_idx(
    attn_block_size: int,
    mamba_block_size: int,
    dcp: int,
    prompt_tokens: int,
    computed_tokens: int,
    in_flight_tokens: int,
    num_speculative_tokens: int,
    num_preemptions: int,
    resumable: bool,
):
    """The finish-time and preemption stores pick the block Core keeps as its
    resume state."""
    config = _hybrid_scheduler_config(
        attn_block_size=attn_block_size,
        mamba_block_size=mamba_block_size,
        dcp=dcp,
        num_speculative_tokens=num_speculative_tokens,
    )
    request = create_request(
        num_tokens=prompt_tokens, block_size=config.tokens_per_hash
    )
    _finish_request(
        request,
        computed_tokens=computed_tokens,
        tokens_per_hash=config.tokens_per_hash,
        lookahead=num_speculative_tokens,
    )
    request.status = RequestStatus.FINISHED_STOPPED
    request.num_in_flight_tokens = in_flight_tokens
    request.num_preemptions = num_preemptions
    request.resumable = resumable

    # The Mamba group of a real Core manager, on the same common grid.
    num_mamba_blocks = cdiv(computed_tokens, mamba_block_size)
    block_pool = BlockPool(
        num_gpu_blocks=num_mamba_blocks + 1,
        enable_caching=True,
        hash_block_size=config.tokens_per_hash,
        num_hash_lookahead_tokens=num_speculative_tokens,
    )
    manager = MambaManager(
        make_kv_cache_group(
            ["mamba_layer"],
            MambaSpec(
                block_size=mamba_block_size, shapes=((1, 1),), dtypes=(torch.float32,)
            ),
            MambaManager,
            MambaManager.config(
                enable_prefix_caching=True,
                num_speculative_blocks=1 if num_speculative_tokens else 0,
            ),
        ),
        block_pool=block_pool,
        enable_caching=True,
        kv_cache_group_id=1,
        scheduler_block_size=config.scheduler_block_size,
        retention_interval=0,
    )
    blocks = block_pool.get_new_blocks(num_mamba_blocks)
    manager.req_to_blocks[request.request_id] = blocks

    confirmed_tokens = max(0, computed_tokens - in_flight_tokens)
    core_idx = manager._decode_resume_block_idx(
        request.request_id, confirmed_tokens, request.num_prompt_tokens
    )
    manager.cache_blocks_on_free(request)
    cached_by_core = (
        core_idx is not None
        and core_idx < len(blocks)
        and not blocks[core_idx].is_null
        and blocks[core_idx].block_hash is not None
    )
    block_ids = ([], [block.block_id for block in blocks])
    req_status = _req_status(config, request)

    def cached_block_ids(block_hash, group_ids):
        cached = block_pool.get_cached_block(block_hash, group_ids)
        if not cached or any(map(block_pool.is_block_unmaterialized, cached)):
            return None
        return [block.block_id for block in cached]

    states = collect_finished_decode_states(
        config, req_status, block_ids, cached_block_ids
    )
    cached_states = resolve_cached_decode_states(
        config, req_status, cached_block_ids, confirmed_tokens
    )
    assert cached_states == states

    if not cached_by_core:
        assert states == []
        return
    assert core_idx is not None
    boundary = (core_idx + 1) * mamba_block_size
    assert boundary == round_down(confirmed_tokens, config.scheduler_block_size)
    assert states == [(1, blocks[core_idx].block_id, boundary)]


@pytest.mark.cpu_test
def test_resumable_finish_keeps_rewound_decode_boundary():
    """A finished resumable request has already dropped stale in-flight tokens.

    Core rewinds `num_computed_tokens` to 96 and leaves the later decode marked
    stale. Collect must keep `state@96` instead of subtracting that token again.
    """
    config = _hybrid_scheduler_config(attn_block_size=16, mamba_block_size=16, dcp=1)
    request = create_request(num_tokens=48, block_size=config.tokens_per_hash)
    _finish_request(request, computed_tokens=96, tokens_per_hash=config.tokens_per_hash)
    request.status = RequestStatus.FINISHED_STOPPED
    request.resumable = True
    request.num_in_flight_tokens = 1
    request.num_stale_output_tokens = 1
    mamba_block_idx = 96 // 16 - 1
    block_ids = ([list(range(10))], [0] * mamba_block_idx + [7])

    states = collect_finished_decode_states(
        config, _req_status(config, request), block_ids, lambda *_: None
    )
    assert states == [(1, 7, 96)]


@pytest.mark.cpu_test
def test_recovered_decode_state_missing_from_core_cache():
    """A cache miss must not fall back to the recovered request's block table."""
    config = _hybrid_scheduler_config(attn_block_size=16, mamba_block_size=16, dcp=1)
    request = create_request(num_tokens=48, block_size=config.tokens_per_hash)
    _finish_request(
        request, computed_tokens=107, tokens_per_hash=config.tokens_per_hash
    )
    request.status = RequestStatus.FINISHED_STOPPED
    request.num_preemptions = 1
    assert (
        collect_finished_decode_states(
            config,
            _req_status(config, request),
            ([], [1, 2, 3, 4, 5, 6]),
            lambda *_: None,
        )
        == []
    )
