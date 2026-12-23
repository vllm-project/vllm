# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression test for storing offload chunks that contain a null page.

A chunk is stored under its normal key, so it is loaded wholesale by any other
request whose sliding window overlaps it. A reader with a shorter prefix has a
window that starts earlier and can still need a page that this request has
already evicted (a null page). Storing such a chunk lets that reader read a
block no request ever wrote, which silently produces wrong output (#77321).

The fix keeps a chunk only when every page in it is live, regardless of the
reachability mask of the request that stores it.
"""

from types import SimpleNamespace

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.candidates import (
    iter_store_chunks,
)


class _FakeManager:

    @staticmethod
    def reachable_block_mask(**kwargs):
        # Window of the storing request starts at block 1, so page 0 is outside
        # its reachable window (a placeholder). The mask must not let a chunk
        # with a null page through.
        return [False, True, True, True, True, True, True, True, True]


@pytest.fixture
def _stubs():
    config = SimpleNamespace(
        blocks_per_chunk=3,
        alignment_tokens=1,
        retention_interval=1,
        dcp_world_size=1,
    )
    group_config = SimpleNamespace(
        manager_config=SimpleNamespace(params=SimpleNamespace()),
        block_size=64,
        manager_cls=_FakeManager,
    )
    # Page 0 is null (evicted by the storing request), pages 1-8 are live.
    group_state = SimpleNamespace(block_ids=[0, 5, 6, 7, 8, 9, 10, 11, 12])
    return config, group_config, group_state


def test_chunk_with_null_page_is_skipped(_stubs):
    """A chunk containing a null page is not stored, even when the storing
    request's window marks that page unreachable."""
    config, group_config, group_state = _stubs
    chunks = list(
        iter_store_chunks(
            config,
            group_config,
            group_state,
            0,
            3,
            final_segment_end_chunk_idx=None,
            reachable_boundaries=(),
        )
    )
    # chunk 0 holds the null page and must be dropped; chunks 1 and 2 are live.
    assert chunks == [1, 2]


def test_all_live_chunks_are_kept(_stubs):
    """A chunk with every page live is still stored."""
    config, group_config, group_state = _stubs
    group_state.block_ids = [5, 6, 7, 8, 9, 10, 11, 12, 13]
    chunks = list(
        iter_store_chunks(
            config,
            group_config,
            group_state,
            0,
            3,
            final_segment_end_chunk_idx=None,
            reachable_boundaries=(),
        )
    )
    assert chunks == [0, 1, 2]
