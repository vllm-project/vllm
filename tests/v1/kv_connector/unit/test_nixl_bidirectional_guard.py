# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the NIXL decode-pull bidirectional guard (vllm#76626).

get_num_new_matched_tokens must not count a decode pull when bidirectional
KV transfer is disabled: the receive registration in update_state_after_alloc
requires the flag, so counting without it strands the request in
WAITING_FOR_REMOTE_KVS with no read to complete it.
"""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_scheduler import (
    NixlPullConnectorScheduler,
)


def _make_scheduler(bidirectional: bool) -> NixlPullConnectorScheduler:
    scheduler = NixlPullConnectorScheduler.__new__(NixlPullConnectorScheduler)
    scheduler.is_bidirectional_kv_xfer_enabled = bidirectional
    scheduler.use_host_buffer = False
    scheduler.kv_recompute_threshold = 0
    scheduler._reqs_in_batch = set()
    scheduler._reqs_need_recv = {}
    scheduler._reqs_need_save = {}
    scheduler.get_exchange_clipped_blocks = lambda ids: ids
    return scheduler


def _make_request() -> SimpleNamespace:
    params = dict(
        do_remote_decode=True,
        do_remote_prefill=False,
        remote_block_ids=[list(range(268))],
        remote_num_tokens=4288,
        remote_engine_id="D",
        remote_request_id="r1",
        remote_host="127.0.0.1",
        remote_port=5555,
    )
    return SimpleNamespace(
        request_id="r2",
        num_prompt_tokens=4416,
        kv_transfer_params=params,
    )


def test_decode_pull_without_bidirectional_is_not_counted():
    """With the flag off, the scheduler must not request an external token
    count: no read will ever be registered for it."""
    scheduler = _make_scheduler(bidirectional=False)
    request = _make_request()
    tokens, wait_for_remote = scheduler.get_num_new_matched_tokens(request, 0)
    assert tokens == 0
    assert wait_for_remote is False


def test_decode_pull_with_bidirectional_still_counts():
    """With the flag on, the decode pull keeps counting tokens and
    update_state_after_alloc still registers the receive."""
    scheduler = _make_scheduler(bidirectional=True)
    request = _make_request()
    tokens, wait_for_remote = scheduler.get_num_new_matched_tokens(request, 0)
    assert tokens == 4288
    assert wait_for_remote is True
    blocks = MagicMock()
    blocks.get_unhashed_block_ids_all_groups.return_value = ([*range(268)],)
    blocks.get_num_hashed_blocks_per_group.return_value = (0,)
    scheduler.update_state_after_alloc(request, blocks, tokens)
    assert request.request_id in scheduler._reqs_need_recv


def test_decode_pull_after_blocks_processed_is_not_counted():
    """After the first admission set _remote_blocks_processed (one
    transfer per request), a preemption + cache eviction re-admission
    must not count a decode pull: update_state_after_alloc will not
    register a read for it, so counting would strand the request in
    WAITING_FOR_REMOTE_KVS with an empty reqs_to_recv (reviewer
    reproduction: (96, True) counted, nothing registered)."""
    scheduler = _make_scheduler(bidirectional=True)
    request = _make_request()
    request.kv_transfer_params["_remote_blocks_processed"] = True
    tokens, wait_for_remote = scheduler.get_num_new_matched_tokens(request, 0)
    assert tokens == 0
    assert wait_for_remote is False
    blocks = MagicMock()
    scheduler.update_state_after_alloc(request, blocks, 0)
    assert request.request_id not in scheduler._reqs_need_recv
