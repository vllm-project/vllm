# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Builtin LMCache MP ranges under lookahead block hashes."""

from types import SimpleNamespace

import pytest

pytest.importorskip("lmcache")

from tests.config_utils import create_test_vllm_config  # noqa: E402
from vllm import SamplingParams  # noqa: E402
from vllm.config import CacheConfig, DeviceConfig, KVTransferConfig  # noqa: E402
from vllm.distributed.kv_transfer.kv_connector.v1 import (  # noqa: E402
    lmcache_mp_connector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (  # noqa: E402
    KVConnectorRole,
)
from vllm.distributed.kv_transfer.kv_connector.v1.lmcache_mp_connector import (  # noqa: E402
    LMCacheMPConnectorUpstream,
    LMCacheMPRequestMetadata,
    LMCacheMPRequestState,
    LMCacheMPRequestTracker,
    get_dcp_decorated_model_name,
)
from vllm.utils.hashing import sha256  # noqa: E402
from vllm.v1.core.kv_cache_utils import (  # noqa: E402
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.request import Request, RequestStatus  # noqa: E402

BLOCK_SIZE = 16
TOKENS_PER_CHUNK = 2 * BLOCK_SIZE
NUM_TOKENS = 4 * BLOCK_SIZE


def _request(lookahead: int = 0, stats: bool = False) -> Request:
    init_none_hash(sha256)
    extra = {"kv_transfer_params": {"cached_token_stats": True}} if stats else None
    return Request(
        "r",
        list(range(NUM_TOKENS)),
        SamplingParams(max_tokens=1, extra_args=extra),
        None,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256, lookahead),
    )


def _tracker(lookahead: int) -> LMCacheMPRequestTracker:
    """A chunk-aligned prompt whose last block waits for a lookahead token."""
    request = _request(lookahead)
    assert len(request.block_hashes) == 4 - lookahead
    tracker = LMCacheMPRequestTracker(request)
    tracker.append_block_ids((list(range(4)),))
    return tracker


@pytest.mark.parametrize("lookahead", [0, 1])
def test_retrieve_range_follows_tokens(lookahead):
    tracker = _tracker(lookahead)
    tracker.num_lmcache_hit_tokens = NUM_TOKENS
    tracker.state = LMCacheMPRequestState.WAITING_FOR_LOAD

    meta = LMCacheMPRequestMetadata.GetRetrieveMetadata(
        tracker, TOKENS_PER_CHUNK, [BLOCK_SIZE]
    )

    assert meta is not None
    assert (meta.op.start, meta.op.end) == (0, NUM_TOKENS)


@pytest.mark.parametrize("lookahead", [0, 1])
def test_store_range_follows_tokens(lookahead):
    tracker = _tracker(lookahead)
    tracker.increase_num_scheduled_tokens(NUM_TOKENS)

    meta = LMCacheMPRequestMetadata.GetStoreMetadata(
        tracker, TOKENS_PER_CHUNK, [BLOCK_SIZE]
    )

    assert meta is not None
    assert (meta.op.start, meta.op.end) == (0, NUM_TOKENS)


def test_dcp_model_name_uses_the_interleave_vllm_resolves():
    """The name carries the interleave vLLM resolves; its config is restored."""
    groups = [object()]
    parallel_config = SimpleNamespace(
        decode_context_parallel_size=2, cp_kv_cache_interleave_size=1
    )

    def adjust(kv_cache_groups):
        assert kv_cache_groups is groups
        parallel_config.cp_kv_cache_interleave_size = BLOCK_SIZE

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(model="m"),
        parallel_config=parallel_config,
        adjust_dcp_kv_cache_interleave_size=adjust,
    )

    name = get_dcp_decorated_model_name(
        vllm_config, SimpleNamespace(kv_cache_groups=groups)
    )

    assert name.endswith(f"d2-interleave{BLOCK_SIZE}")
    assert parallel_config.cp_kv_cache_interleave_size == 1


class _FakeSchedulerAdapter:
    lmcache_tokens_per_chunk = TOKENS_PER_CHUNK

    def __init__(self, *args, **kwargs):
        pass

    def cleanup_lookup_result(self, request_id: str) -> None:
        pass

    def end_session(self, request_id: str) -> None:
        pass


def _make_scheduler_connector(monkeypatch) -> LMCacheMPConnectorUpstream:
    monkeypatch.setattr(
        lmcache_mp_connector, "LMCacheMPSchedulerAdapter", _FakeSchedulerAdapter
    )
    vllm_config = create_test_vllm_config(
        cache_config=CacheConfig(block_size=BLOCK_SIZE),
        device_config=DeviceConfig("cpu"),
        kv_transfer_config=KVTransferConfig(
            kv_connector="LMCacheMPConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"lmcache.mp.use_vmm_api": False},
        ),
    )
    return LMCacheMPConnectorUpstream(vllm_config, KVConnectorRole.SCHEDULER)


@pytest.mark.parametrize(
    ("status", "use_hma", "expect_warning"),
    [
        (RequestStatus.FINISHED_ABORTED, False, False),
        (RequestStatus.FINISHED_STOPPED, False, True),
        (RequestStatus.FINISHED_ABORTED, True, False),
    ],
)
def test_request_finished_cached_token_stats_untracked(
    monkeypatch, caplog_vllm, status, use_hma, expect_warning
):
    connector = _make_scheduler_connector(monkeypatch)
    request = _request(stats=True)
    request.status = status
    caplog_vllm.clear()
    delay_free, return_params = (
        connector.request_finished_all_groups(request, ([], []))
        if use_hma
        else connector.request_finished(request, [])
    )
    assert not delay_free and not connector.request_trackers
    assert return_params == {
        "cached_token_stats": {
            "num_vllm_cached_tokens": 0,
            "num_lmcache_cached_tokens": 0,
            "num_lmcache_extra_cached_tokens": 0,
        }
    }
    assert [r.levelname for r in caplog_vllm.records] == (
        ["WARNING"] if expect_warning else []
    )
    assert (status.name in caplog_vllm.text) == expect_warning


def test_request_finished_cached_token_stats_tracked(monkeypatch, caplog_vllm):
    connector = _make_scheduler_connector(monkeypatch)
    request = _request(stats=True)
    request.status = RequestStatus.FINISHED_STOPPED
    tracker = LMCacheMPRequestTracker(request)
    tracker.num_vllm_hit_tokens = BLOCK_SIZE
    tracker.num_lmcache_hit_tokens = TOKENS_PER_CHUNK
    connector.request_trackers[request.request_id] = tracker
    caplog_vllm.clear()
    delay_free, return_params = connector.request_finished(request, [0, 1])
    assert not delay_free and not connector.request_trackers and not caplog_vllm.records
    assert return_params == {
        "cached_token_stats": {
            "num_vllm_cached_tokens": BLOCK_SIZE,
            "num_lmcache_cached_tokens": TOKENS_PER_CHUNK,
            "num_lmcache_extra_cached_tokens": TOKENS_PER_CHUNK - BLOCK_SIZE,
        }
    }
