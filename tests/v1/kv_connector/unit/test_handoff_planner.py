# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Core's side of a P/D handoff (`HandoffPlanner`): which blocks of each KV
cache group a handoff carries, and when a handoff connector loads and offers
a request's KV."""

from collections.abc import Sequence

import pytest

from vllm.distributed.kv_transfer.kv_connector.handoff.interface import (
    GPUBlocks,
    GroupBlocks,
    HandoffBackend,
    IncomingTransfer,
    KVEvent,
    OutgoingTransfer,
    RequestFinished,
    RequestInfo,
)
from vllm.distributed.kv_transfer.kv_connector.handoff.planner import HandoffPlanner
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.request import RequestStatus

from .utils import create_request, create_vllm_config, make_kv_cache_config

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 16


class _Connector(HandoffBackend):
    """Offers `offer` for every request and records what core asks, in
    order."""

    def __init__(self, offer: IncomingTransfer | None = None):
        self.offer = offer
        self.calls: list[tuple[str, str, int, GPUBlocks] | KVEvent] = []

    def incoming(self, request: RequestInfo) -> IncomingTransfer | None:
        return self.offer

    def load(self, request: RequestInfo, num_tokens: int, blocks: GPUBlocks) -> None:
        self.calls.append(("load", request.request_id, num_tokens, blocks))

    def outgoing(
        self, request: RequestInfo, num_tokens: int, blocks: GPUBlocks
    ) -> OutgoingTransfer | None:
        self.calls.append(("outgoing", request.request_id, num_tokens, blocks))
        return OutgoingTransfer({"remote_num_tokens": num_tokens})

    def on_events(self, events: Sequence[KVEvent]) -> None:
        self.calls.extend(events)


def _planner(
    connector: HandoffBackend | None = None, hybrid: bool = True, **config
) -> HandoffPlanner:
    """A planner over full attention plus the groups `make_kv_cache_config`
    adds for `config`."""
    vllm_config = create_vllm_config(
        block_size=BLOCK_SIZE, disable_hybrid_kv_cache_manager=not hybrid
    )
    kv_cache_config = make_kv_cache_config(BLOCK_SIZE, **config)
    kv_cache_config.hash_block_size = BLOCK_SIZE
    return HandoffPlanner(
        vllm_config,
        kv_cache_config,
        connector or _Connector(),
    )


def test_transfer_blocks_are_the_blocks_a_peer_reads():
    """A sliding-window group keeps the blocks its window reaches and a Mamba
    group its running-state slot, each at its position in the request; a
    full-attention group keeps every block."""
    planner = _planner(
        swa_enabled=True, sw_size=32, mamba_enabled=True, num_speculative_blocks=2
    )

    # The window reaches 3 blocks. The Mamba list holds null placeholders,
    # the state block and 2 speculative slots.
    assert planner.transfer_blocks(
        ([1, 2, 3, 4], [11, 12, 13, 14, 15], [0, 0, 7, 8, 9])
    ).groups == (
        GroupBlocks(0, 0, [1, 2, 3, 4]),
        GroupBlocks(1, 2, [13, 14, 15]),
        GroupBlocks(2, 2, [7]),
    )
    # Lists that start past the request's first block keep their offsets.
    assert planner.transfer_blocks(
        ([4], [14, 15], [7, 8, 9]), first_blocks=[3, 3, 0]
    ).groups == (
        GroupBlocks(0, 3, [4]),
        GroupBlocks(1, 3, [14, 15]),
        GroupBlocks(2, 0, [7]),
    )
    # Still holding the previous step's state block, freed a step later.
    blocks = planner.transfer_blocks(([1], [11], [0, 6, 7, 8, 9]))
    assert blocks.groups[2] == GroupBlocks(2, 2, [7])
    # Scratch slots not allocated yet: the state slot survives.
    blocks = planner.transfer_blocks(([1], [11], [5]))
    assert blocks.groups[2] == GroupBlocks(2, 0, [5])
    # Per-step lists of new blocks are not state + scratch slots.
    blocks = planner.transfer_blocks(([1], [11], [7, 8]), clip_state=False)
    assert blocks.groups[2] == GroupBlocks(2, 0, [7, 8])
    assert planner.transfer_blocks(()) == GPUBlocks()


def test_transfer_blocks_without_the_hybrid_manager_keep_every_block():
    """Without the hybrid KV cache manager a sliding-window layer is laid out
    as full attention, so every block is transferred."""
    planner = _planner(hybrid=False, swa_enabled=True, sw_size=32)

    assert planner.transfer_blocks(([1, 2], [11, 12, 13, 14, 15])).groups == (
        GroupBlocks(0, 0, [1, 2]),
        GroupBlocks(1, 0, [11, 12, 13, 14, 15]),
    )


def test_transfer_blocks_strips_leading_nulls_in_sliding_window():
    """Sliding-window groups strip null-block placeholders freed by
    remove_skipped_blocks and advance `first_block` past them."""
    # sw_size=32, block_size=16 -> window reaches 3 blocks.
    planner = _planner(swa_enabled=True, sw_size=32)

    # 3 blocks total, 1 skipped (0) + 2 active -> strip leading 0.
    assert planner.transfer_blocks(([1, 2, 3], [0, 5, 6])).groups == (
        GroupBlocks(0, 0, [1, 2, 3]),
        GroupBlocks(1, 1, [5, 6]),
    )
    # 5 blocks total, 3 skipped + 2 active -> [-3:] has a leading 0 to strip.
    assert planner.transfer_blocks(([1, 2], [0, 0, 0, 10, 11])).groups == (
        GroupBlocks(0, 0, [1, 2]),
        GroupBlocks(1, 3, [10, 11]),
    )
    # 6 blocks total, 3 skipped + 3 active -> [-3:] has no leading 0.
    assert planner.transfer_blocks(([1, 2], [0, 0, 0, 10, 11, 12])).groups == (
        GroupBlocks(0, 0, [1, 2]),
        GroupBlocks(1, 3, [10, 11, 12]),
    )
    # All-null window yields an empty list instead of sending block 0.
    assert planner.transfer_blocks(([1], [0, 0])).groups == (
        GroupBlocks(0, 0, [1]),
        GroupBlocks(1, 2, []),
    )


def test_a_prefilled_request_loads_past_its_local_hit_once():
    """A request a peer prefilled loads the peer's tokens past its local
    prefix hit into its new blocks, once: after a preemption it recomputes."""
    connector = _Connector(IncomingTransfer())
    planner = _planner(connector)
    request = create_request(
        num_tokens=4 * BLOCK_SIZE, block_size=BLOCK_SIZE, do_remote_prefill=True
    )
    planner.on_new_request(request)
    assert planner.has_offer(request)

    # One block is a local prefix hit.
    assert planner.get_num_new_matched_tokens(request, BLOCK_SIZE) == (
        3 * BLOCK_SIZE,
        True,
    )
    blocks = KVCacheBlocks(
        ([KVCacheBlock(0, block_hash=object())] + [KVCacheBlock(i) for i in (1, 2, 3)],)
    )
    assert planner.update_state_after_alloc(request, blocks, 3 * BLOCK_SIZE)

    loaded = GPUBlocks((GroupBlocks(0, 1, [1, 2, 3]),))
    assert connector.calls == [("load", request.request_id, 3 * BLOCK_SIZE, loaded)]
    assert not planner.has_offer(request)
    assert planner.get_num_new_matched_tokens(request, 0) == (0, False)


def test_a_declined_offer_prefills_locally():
    """A request whose offer the connector declines (e.g. the peer's address
    is missing) prefills locally: nothing makes it wait on a remote load."""
    planner = _planner(_Connector(None))
    request = create_request(do_remote_prefill=True)
    planner.on_new_request(request)

    assert not planner.has_offer(request)
    assert planner.get_num_new_matched_tokens(request, 0) == (0, False)


def test_tokens_another_source_loads_release_the_peer():
    """When the peer's offer does not pay off and the V1 connector loads the
    request's tokens instead, the handoff loads nothing, so the peer can
    release its KV."""
    connector = _Connector(IncomingTransfer(num_tokens=40, min_tokens=32))
    planner = _planner(connector)
    request = create_request(num_tokens=64, do_remote_decode=True)
    planner.on_new_request(request)
    assert planner.get_num_new_matched_tokens(request, 16) == (0, False)

    blocks = KVCacheBlocks(([KVCacheBlock(i) for i in range(4)],))
    assert not planner.update_state_after_alloc(request, blocks, 48)
    assert connector.calls == [("load", request.request_id, 0, GPUBlocks())]


def test_a_load_needs_min_tokens_past_the_local_hit():
    """An offer that leaves fewer than `min_tokens` past the local hit is not
    worth its transfer latency: the request computes them."""
    planner = _planner(_Connector(IncomingTransfer(num_tokens=40, min_tokens=32)))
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
    planner = _planner(connector)
    request = create_request(do_remote_prefill=True)
    planner.on_new_request(request)
    request.status = RequestStatus.FINISHED_ABORTED

    assert planner.request_finished(request, ([],)) == (False, None)
    assert connector.calls == [
        ("load", request.request_id, 0, GPUBlocks()),
        RequestFinished(request.request_id),
    ]


@pytest.mark.parametrize(
    "role,status,last_call",
    [
        ("decode", RequestStatus.FINISHED_ABORTED, "load"),
        ("prefill", RequestStatus.FINISHED_STOPPED, "outgoing"),
        ("prefill", RequestStatus.FINISHED_ABORTED, None),
    ],
)
def test_a_finished_request_ends_with_request_finished(role, status, last_call):
    """The connector learns that each request it saw finished, after the
    request's last load or offer, so it can drop what it tracks for it."""
    decode = role == "decode"
    connector = _Connector(IncomingTransfer() if decode else None)
    planner = _planner(connector)
    request = create_request(
        num_tokens=32, do_remote_prefill=decode, do_remote_decode=not decode
    )
    planner.on_new_request(request)
    request.status = status

    planner.request_finished(request, ([1, 2],))

    calls = [c if isinstance(c, RequestFinished) else c[0] for c in connector.calls]
    finished = RequestFinished(request.request_id)
    assert calls == ([last_call, finished] if last_call else [finished])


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
    planner = _planner(connector, swa_enabled=True, sw_size=32)
    request = create_request(num_tokens=64, do_remote_decode=True)
    planner.on_new_request(request)
    request.num_computed_tokens = 64
    request.status = status

    result = planner.request_finished(request, ([1, 2, 3, 4], [11, 12, 13, 14]))

    finished = RequestFinished(request.request_id)
    if not offered:
        assert result == (False, None)
        assert connector.calls == [finished]
        return
    assert result == (True, {"remote_num_tokens": 64})
    offered_blocks = GPUBlocks(
        (GroupBlocks(0, 0, [1, 2, 3, 4]), GroupBlocks(1, 1, [12, 13, 14]))
    )
    assert connector.calls == [
        ("outgoing", request.request_id, 64, offered_blocks),
        finished,
    ]
