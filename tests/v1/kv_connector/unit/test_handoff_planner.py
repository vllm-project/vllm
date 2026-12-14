# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Core's side of a P/D handoff (`HandoffPlanner`): which blocks of each KV
cache group a handoff carries, and when a handoff connector loads and offers
a request's KV."""

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.handoff.interface import (
    GPUBlocks,
    GroupBlocks,
    IncomingTransfer,
    KVHandoffConnector,
    OutgoingTransfer,
    RequestInfo,
)
from vllm.distributed.kv_transfer.kv_connector.handoff.planner import HandoffPlanner
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import (
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MambaSpec
from vllm.v1.request import RequestStatus

from .utils import (
    as_single_stage,
    create_request,
    create_vllm_config,
    make_kv_cache_group,
)

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 16


class _Connector(KVHandoffConnector):
    """Offers `offer` for every request and records what core asks."""

    def __init__(self, offer: IncomingTransfer | None = None):
        self.offer = offer
        self.loads: list[tuple[str, int, GPUBlocks]] = []
        self.outgoing_calls: list[tuple[str, int, GPUBlocks]] = []

    def incoming(self, request: RequestInfo) -> IncomingTransfer | None:
        return self.offer

    def load(self, request: RequestInfo, num_tokens: int, blocks: GPUBlocks) -> None:
        self.loads.append((request.request_id, num_tokens, blocks))

    def outgoing(
        self, request: RequestInfo, num_tokens: int, blocks: GPUBlocks
    ) -> OutgoingTransfer | None:
        self.outgoing_calls.append((request.request_id, num_tokens, blocks))
        return OutgoingTransfer({"remote_num_tokens": num_tokens})


def _attention() -> AttentionSpec:
    return AttentionSpec(
        block_size=BLOCK_SIZE, num_kv_heads=4, head_size=16, dtype=torch.float16
    )


def _config(window: int | None = None, spec_blocks: int | None = None):
    """Full attention, plus a sliding-window group and a Mamba group with
    `spec_blocks` speculative slots if given."""
    groups = [make_kv_cache_group(["attn"], _attention())]
    if window is not None:
        groups.append(
            make_kv_cache_group(
                ["swa"],
                _attention(),
                SlidingWindowManager,
                SlidingWindowManager.config(sliding_window=window),
            )
        )
    if spec_blocks is not None:
        groups.append(
            make_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=BLOCK_SIZE,
                    shapes=((16,), (16,)),
                    dtypes=(torch.float16,),
                ),
                MambaManager,
                MambaManager.config(num_speculative_blocks=spec_blocks),
            )
        )
    config = as_single_stage(
        KVCacheConfig(num_blocks=100, kv_cache_tensors=[], kv_cache_groups=groups)
    )
    config.hash_block_size = BLOCK_SIZE
    return config


def _planner(
    kv_cache_config: KVCacheConfig,
    connector: KVHandoffConnector | None = None,
    hybrid: bool = True,
) -> HandoffPlanner:
    vllm_config = create_vllm_config(
        block_size=BLOCK_SIZE, disable_hybrid_kv_cache_manager=not hybrid
    )
    return HandoffPlanner(vllm_config, kv_cache_config, connector or _Connector())


def test_transfer_blocks_are_the_blocks_a_peer_reads():
    """A sliding-window group keeps the blocks its window reaches and a Mamba
    group its running-state slot, each at its position in the request; a
    full-attention group keeps every block."""
    planner = _planner(_config(window=32, spec_blocks=2))

    # The window reaches 3 blocks. The Mamba list holds null placeholders,
    # the state block and 2 speculative slots.
    assert planner.transfer_blocks(
        ([1, 2, 3, 4], [11, 12, 13, 14, 15], [0, 0, 7, 8, 9])
    ) == (
        GroupBlocks(0, 0, [1, 2, 3, 4]),
        GroupBlocks(1, 2, [13, 14, 15]),
        GroupBlocks(2, 2, [7]),
    )
    # Lists that start past the request's first block keep their offsets.
    assert planner.transfer_blocks(
        ([4], [14, 15], [7, 8, 9]), first_blocks=[3, 3, 0]
    ) == (GroupBlocks(0, 3, [4]), GroupBlocks(1, 3, [14, 15]), GroupBlocks(2, 0, [7]))
    # Still holding the previous step's state block, freed a step later.
    assert planner.transfer_blocks(([1], [11], [0, 6, 7, 8, 9]))[2] == GroupBlocks(
        2, 2, [7]
    )
    # Scratch slots not allocated yet: the state slot survives.
    assert planner.transfer_blocks(([1], [11], [5]))[2] == GroupBlocks(2, 0, [5])
    # Per-step lists of new blocks are not state + scratch slots.
    assert planner.transfer_blocks(([1], [11], [7, 8]), clip_state=False)[
        2
    ] == GroupBlocks(2, 0, [7, 8])
    assert planner.transfer_blocks(()) == ()


def test_transfer_blocks_without_the_hybrid_manager_keep_every_block():
    """Without the hybrid KV cache manager a sliding-window layer is laid out
    as full attention, so every block is transferred."""
    planner = _planner(_config(window=32), hybrid=False)

    assert planner.transfer_blocks(([1, 2], [11, 12, 13, 14, 15])) == (
        GroupBlocks(0, 0, [1, 2]),
        GroupBlocks(1, 0, [11, 12, 13, 14, 15]),
    )


def test_a_prefilled_request_loads_past_its_local_hit_once():
    """A request a peer prefilled loads the peer's tokens past its local
    prefix hit into its new blocks, once: after a preemption it recomputes."""
    connector = _Connector(IncomingTransfer())
    planner = _planner(_config(), connector)
    request = create_request(
        num_tokens=4 * BLOCK_SIZE, block_size=BLOCK_SIZE, do_remote_prefill=True
    )
    planner.on_new_request(request)

    # One block is a local prefix hit.
    assert planner.get_num_new_matched_tokens(request, BLOCK_SIZE) == (
        3 * BLOCK_SIZE,
        True,
    )
    blocks = KVCacheBlocks(
        ([KVCacheBlock(0, block_hash=object())] + [KVCacheBlock(i) for i in (1, 2, 3)],)
    )
    planner.update_state_after_alloc(request, blocks, 3 * BLOCK_SIZE)

    assert connector.loads == [
        (request.request_id, 3 * BLOCK_SIZE, (GroupBlocks(0, 1, [1, 2, 3]),))
    ]
    assert request.kv_transfer_params is not None
    assert request.kv_transfer_params["do_remote_prefill"] is False
    assert planner.get_num_new_matched_tokens(request, 0) == (0, False)


def test_a_load_needs_min_tokens_past_the_local_hit():
    """An offer that leaves fewer than `min_tokens` past the local hit is not
    worth its transfer latency: the request computes them."""
    planner = _planner(
        _config(), _Connector(IncomingTransfer(num_tokens=40, min_tokens=32))
    )
    # A prefill reading its decoder's KV of an earlier turn.
    request = create_request(num_tokens=64, do_remote_decode=True)
    planner.on_new_request(request)

    assert planner.get_num_new_matched_tokens(request, 16) == (0, False)
    assert planner.get_num_new_matched_tokens(request, 0) == (40, True)


def test_a_request_finished_before_its_load_releases_the_peer():
    """A request that finishes before its load is planned (e.g. aborted while
    waiting) still loads nothing, so the connector can release the peer's
    KV, and offers nothing."""
    connector = _Connector(IncomingTransfer())
    planner = _planner(_config(), connector)
    request = create_request(do_remote_prefill=True)
    planner.on_new_request(request)
    request.status = RequestStatus.FINISHED_ABORTED

    assert planner.request_finished(request, ([],)) == (False, None)
    assert connector.loads == [(request.request_id, 0, ())]
    assert connector.outgoing_calls == []


@pytest.mark.parametrize(
    "status,offered",
    [
        (RequestStatus.FINISHED_LENGTH_CAPPED, True),
        (RequestStatus.FINISHED_STOPPED, True),
        (RequestStatus.FINISHED_ABORTED, False),
    ],
)
def test_a_finished_prefill_offers_the_blocks_a_peer_reads(status, offered):
    """A request that finishes with its KV complete offers the blocks a peer
    reads, which stay allocated for the peer; an aborted one offers none."""
    connector = _Connector()
    planner = _planner(_config(window=32), connector)
    request = create_request(num_tokens=64, do_remote_decode=True)
    planner.on_new_request(request)
    request.num_computed_tokens = 64
    request.status = status

    result = planner.request_finished(request, ([1, 2, 3, 4], [11, 12, 13, 14]))

    if not offered:
        assert result == (False, None)
        assert connector.outgoing_calls == []
        return
    assert result == (True, {"remote_num_tokens": 64})
    assert connector.outgoing_calls == [
        (
            request.request_id,
            64,
            (GroupBlocks(0, 0, [1, 2, 3, 4]), GroupBlocks(1, 1, [12, 13, 14])),
        )
    ]
