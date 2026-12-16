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
)
from vllm.utils.math_utils import cdiv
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
@pytest.mark.parametrize(
    "block_size,dcp,prompt_tokens,computed_tokens,in_flight,lookahead,boundary",
    [
        (16, 1, 48, 107, 0, 0, 96),
        # The common boundary is a multiple of 768 even with 384-token states.
        (384, 2, 48, 2784, 0, 0, 2304),
        # The state at 112 is still in flight.
        (16, 1, 48, 112, 5, 0, 96),
        # No completed boundary beyond the prompt.
        (16, 1, 112, 115, 0, 0, None),
        # Async MTP confirms 107 tokens, enough to hash the state at 96.
        (16, 1, 48, 112, 5, 1, 96),
        # At exactly 96, lookahead leaves the last block unhashed.
        (16, 1, 48, 96, 0, 1, None),
    ],
)
def test_collect_finished_decode_states(
    block_size, dcp, prompt_tokens, computed_tokens, in_flight, lookahead, boundary
):
    config = _hybrid_scheduler_config(
        attn_block_size=block_size,
        mamba_block_size=block_size,
        dcp=dcp,
        num_speculative_tokens=lookahead,
    )
    request = create_request(
        num_tokens=prompt_tokens, block_size=config.tokens_per_hash
    )
    _finish_request(
        request,
        computed_tokens=computed_tokens,
        tokens_per_hash=config.tokens_per_hash,
        lookahead=lookahead,
    )
    request.status = RequestStatus.FINISHED_STOPPED
    request.num_in_flight_tokens = in_flight

    blocks = list(range(1, cdiv(computed_tokens, block_size) + 1))
    states = collect_finished_decode_states(
        config, _req_status(config, request), ([], blocks)
    )
    if boundary is None:
        assert states == []
    else:
        assert states == [(1, blocks[boundary // block_size - 1], boundary)]


@pytest.mark.cpu_test
def test_finished_decode_state_released_by_request():
    """Only a completed, still cached state can replace an empty request slot."""
    config = _hybrid_scheduler_config(attn_block_size=16, mamba_block_size=16, dcp=1)
    request = create_request(num_tokens=48, block_size=16)
    _finish_request(request, computed_tokens=107, tokens_per_hash=16)
    request.status = RequestStatus.FINISHED_STOPPED
    status = _req_status(config, request)
    pool = BlockPool(num_gpu_blocks=7, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(6)
    pool.cache_full_blocks(request, blocks, 5, 6, block_size=16, kv_cache_group_id=1)
    block_ids = ([], [0] * 7)
    assert collect_finished_decode_states(config, status, block_ids, pool) == []

    pool.new_step_starts()
    pool.free_blocks(blocks)
    assert collect_finished_decode_states(config, status, block_ids, pool) == [
        (1, blocks[5].block_id, 96)
    ]

    pool.evict_blocks({blocks[5].block_id})
    assert collect_finished_decode_states(config, status, block_ids, pool) == []
