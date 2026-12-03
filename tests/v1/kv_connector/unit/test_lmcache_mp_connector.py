# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Builtin LMCache MP ranges under lookahead block hashes."""

import pytest

pytest.importorskip("lmcache")

from vllm import SamplingParams  # noqa: E402
from vllm.distributed.kv_transfer.kv_connector.v1.base import (  # noqa: E402
    KVConnectorRole,
)
from vllm.distributed.kv_transfer.kv_connector.v1.lmcache_mp_connector import (  # noqa: E402
    _LMCACHE_PACKS_TOKEN_IDS,
    LMCacheMPConnectorUpstream,
    LMCacheMPRequestMetadata,
    LMCacheMPRequestState,
    LMCacheMPRequestTracker,
    _pack_token_ids,
)
from vllm.utils.hashing import sha256  # noqa: E402
from vllm.v1.core.kv_cache_utils import (  # noqa: E402
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.request import Request  # noqa: E402
from vllm.v1.token_buffer import TokenBuffer  # noqa: E402

BLOCK_SIZE = 16
BLOCKS_IN_CHUNK = 2
NUM_TOKENS = 4 * BLOCK_SIZE


def _tracker(lookahead: int) -> LMCacheMPRequestTracker:
    """A chunk-aligned prompt whose last block waits for a lookahead token."""
    init_none_hash(sha256)
    request = Request(
        "r",
        list(range(NUM_TOKENS)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256, lookahead),
    )
    assert len(request.block_hashes) == 4 - lookahead
    tracker = LMCacheMPRequestTracker(request)
    tracker.append_block_ids(list(range(4)))
    return tracker


@pytest.mark.parametrize("lookahead", [0, 1])
def test_retrieve_range_follows_tokens(lookahead):
    tracker = _tracker(lookahead)
    tracker.num_lmcache_hit_blocks = 4
    tracker.state = LMCacheMPRequestState.WAITING_FOR_LOAD

    meta = LMCacheMPRequestMetadata.GetRetrieveMetadata(
        tracker, BLOCKS_IN_CHUNK, BLOCK_SIZE
    )

    assert meta is not None
    assert (meta.op.start, meta.op.end) == (0, NUM_TOKENS)


@pytest.mark.parametrize("lookahead", [0, 1])
def test_store_range_follows_tokens(lookahead):
    tracker = _tracker(lookahead)
    tracker.increase_num_scheduled_tokens(NUM_TOKENS)

    meta = LMCacheMPRequestMetadata.GetStoreMetadata(
        tracker, BLOCKS_IN_CHUNK, BLOCK_SIZE
    )

    assert meta is not None
    assert (meta.op.start, meta.op.end) == (0, NUM_TOKENS)


@pytest.mark.skipif(
    not _LMCACHE_PACKS_TOKEN_IDS, reason="LMCache predates packed token IDs"
)
def test_packed_token_ids_match_lmcache_codec():
    from lmcache.v1.multiprocess.token_codec import pack_token_ids

    token_ids = [0, 1, 255, 256, 151_643, 2**31 - 1]
    assert _pack_token_ids(TokenBuffer(token_ids)) == pack_token_ids(token_ids)
    assert _pack_token_ids(token_ids) == pack_token_ids(token_ids)


class _FakeSchedulerAdapter:
    """Holds stored chunks the way an LMCache server would."""

    def __init__(self) -> None:
        self.stored = {"req": 2}

    def lookup(self, request_id: str) -> int:
        return self.stored.get(request_id, 0)


class _ResettableSchedulerAdapter(_FakeSchedulerAdapter):
    def reset_cache(self) -> bool:
        self.stored.clear()
        return True


@pytest.mark.parametrize(
    "adapter_cls, expected, chunks_after_reset",
    [(_ResettableSchedulerAdapter, True, 0), (_FakeSchedulerAdapter, False, 2)],
    ids=["adapter-reset", "adapter-without-reset"],
)
def test_reset_cache(adapter_cls, expected, chunks_after_reset):
    connector = LMCacheMPConnectorUpstream.__new__(LMCacheMPConnectorUpstream)
    connector._role = KVConnectorRole.SCHEDULER
    connector.scheduler_adapter = adapter_cls()
    assert connector.reset_cache() is expected
    assert connector.scheduler_adapter.lookup("req") == chunks_after_reset
