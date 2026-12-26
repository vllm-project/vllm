# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace
from types import SimpleNamespace

import msgspec
import pytest

from tests.config_utils import create_test_vllm_config
from tests.v1.core.utils import (
    new_kv_cache_group,
    new_kv_cache_layer,
    new_kv_cache_spec,
    new_mamba_layer,
)
from vllm.config import CacheConfig, KVEventsConfig, KVTransferConfig, SpeculativeConfig
from vllm.v1.core.sched.prefix_lm_scheduler import PrefixLMScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    SlidingWindowManager,
)
from vllm.v1.engine import KVCacheGroupMetadata, PrefixHashConfig
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.engine.kv_routing import _group_capability, get_kv_routing_capabilities
from vllm.v1.engine.utils import EngineZmqAddresses
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.structured_output import StructuredOutputManager

pytestmark = pytest.mark.cpu_test


@pytest.fixture(params=["full", "hybrid"])
def routing_engine(request, monkeypatch):
    monkeypatch.setenv("VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES", "0")
    transfer = None
    if request.param in ("skip", "skip_ngram", "multi_module"):
        transfer = KVTransferConfig(
            kv_connector="MooncakeConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={"mamba_checkpoint_backoff": True},
        )
    config = create_test_vllm_config(
        model_config_kwargs={"served_model_name": "served"},
        kv_transfer_config=transfer,
        cache_config=CacheConfig(
            block_size=16,
            enable_prefix_caching=True,
            prefix_caching_hash_algo="sha256_cbor",
        ),
        kv_events_config=KVEventsConfig(
            enable_kv_cache_events=True,
            endpoint="inproc://kv-routing",
            replay_endpoint="inproc://kv-replay",
            topic="worker",
        ),
    )
    if request.param in ("ngram", "skip_ngram"):
        config.speculative_config = SpeculativeConfig(
            model="ngram",
            num_speculative_tokens=3,
            prefill_skip_draft_verification=request.param == "skip_ngram",
        )
    if request.param in ("mtp", "skip", "multi_module"):
        from tests.v1.kv_connector.unit.utils import set_mtp_config

        set_mtp_config(config, num_lookahead=1 if request.param == "skip" else 3)
        assert config.speculative_config is not None
        if request.param == "skip":
            # One MTP module reused across three draft steps.
            config.speculative_config.num_speculative_tokens = 3
            config.speculative_config.prefill_skip_draft_verification = True
    config.cache_config.num_gpu_blocks = 128
    groups = [new_kv_cache_group(["attn"], new_kv_cache_layer())]
    if request.param in ("hybrid", "skip"):
        mamba = new_mamba_layer(enable_prefix_caching=True, num_speculative_blocks=0)
        groups.append(new_kv_cache_group(["state"], mamba))
    scheduler_cls = PrefixLMScheduler if request.param == "prefix_lm" else Scheduler
    scheduler = scheduler_cls(
        vllm_config=config,
        kv_cache_config=KVCacheConfig(
            num_blocks=128,
            kv_cache_tensors=[],
            kv_cache_groups=groups,
            hash_block_size=16,
        ),
        structured_output_manager=StructuredOutputManager(config),
        block_size=16,
    )
    core = object.__new__(EngineCoreProc)
    core.scheduler = scheduler
    core.vllm_config = config
    core.engine_index = 1
    core._pooler_config_logged = False
    core.frontend_stats_publish_address = None
    core.addresses = EngineZmqAddresses(inputs=[], outputs=[])
    core.model_executor = SimpleNamespace(supported_tasks=("generate",))
    core.prefix_hash_config = PrefixHashConfig(
        "sha256_cbor", 16, bytes(range(32)), config.num_hash_lookahead_tokens
    )
    try:
        yield core._make_ready_response(), scheduler
    finally:
        scheduler.shutdown()


def test_kv_routing_ready_wire_format(routing_engine):
    ready, scheduler = routing_engine
    wire = msgspec.msgpack.decode(msgspec.msgpack.encode(ready))
    report = wire["kv_routing_capabilities"]
    assert report["rank"] == 1
    assert report["model"] == "served"
    assert report["publisher_topic"] == "worker"
    assert report["root_hash"] == bytes(range(32)).hex()
    assert report["hash_block_size"] == 16
    assert report["partial_hash_hits"] == (
        scheduler.kv_cache_manager.enable_partial_hash_hits
    )
    assert report["declared_groups"] == len(ready.kv_cache_groups)
    assert report["groups"][0]["spec_type"] == "FullAttentionSpec"
    if len(ready.kv_cache_groups) == 2:
        assert report["groups"][1]["mamba_cache_mode"] == "align"
    assert "vllm_config" not in report
    assert "endpoint" not in report


@pytest.mark.parametrize(
    "routing_engine,lookahead,scheduled,backoff",
    [
        ("ngram", 0, 3, None),
        ("mtp", 3, 3, None),
        ("skip", 1, 0, (1, 16)),
        ("skip_ngram", 0, 0, (0, None)),
        ("multi_module", 3, 3, (2, None)),
    ],
    indirect=["routing_engine"],
)
def test_kv_routing_speculative_policy(routing_engine, lookahead, scheduled, backoff):
    ready, scheduler = routing_engine
    report = ready.kv_routing_capabilities
    assert report["tail_drop_groups"] == []
    assert report["speculative_tokens"] == (3 if lookahead else scheduled)
    assert report["hash_lookahead_tokens"] == lookahead
    assert scheduler.num_spec_tokens == scheduled
    assert report.get("prefill_skip_draft_verification", False) == (scheduled == 0)
    if backoff is not None:
        assert report["prefill_backoff"] == {
            "min_tokens": backoff[0],
            "checkpoint_alignment_tokens": backoff[1],
        }
    else:
        assert "prefill_backoff" not in report
    mismatched = replace(ready.prefix_hash_config, num_lookahead_tokens=7)
    mismatch = replace(ready, prefix_hash_config=mismatched)
    assert get_kv_routing_capabilities(mismatch, scheduler) is None


def test_kv_routing_requires_a_reproducible_hit_limit(routing_engine, monkeypatch):
    ready, scheduler = routing_engine
    with monkeypatch.context() as m:
        m.setattr(scheduler, "prefill_chunk_alignment", 64)
        assert get_kv_routing_capabilities(ready, scheduler) is None
    monkeypatch.setattr(scheduler, "aux_output_connector", object())
    assert get_kv_routing_capabilities(ready, scheduler) is None


@pytest.mark.parametrize(
    "manager,window,extra,expected",
    [
        (SlidingWindowManager, 17, 0, "SlidingWindowSpec"),
        (SlidingWindowManager, 17, 1, None),
        (SlidingWindowManager, 32, 1, "SlidingWindowSpec"),
        (SlidingWindowManager, 32, 2, None),
        (DFlashSlidingWindowManager, 32, 0, "DFlashSlidingWindowSpec"),
        (DFlashSlidingWindowManager, 32, 1, None),
    ],
)
def test_kv_routing_window_policy(manager, window, extra, expected):
    group = new_kv_cache_group(
        ["layer"],
        new_kv_cache_spec(),
        manager.config(sliding_window=window, extra_retained_tokens=extra),
    )
    metadata = KVCacheGroupMetadata(1, "sliding_window", 16, window)
    entry = _group_capability(metadata, group)
    if expected is None:
        assert entry is None
    else:
        assert entry is not None
        assert entry["spec_type"] == expected
        assert entry["sliding_window"] == window
        expected_role = "dflash" if manager is DFlashSlidingWindowManager else None
        assert entry.get("cache_role") == expected_role


@pytest.mark.parametrize("routing_engine", ["prefix_lm"], indirect=True)
def test_kv_routing_omits_scheduler_with_custom_cache_salt(routing_engine):
    ready, _ = routing_engine
    assert ready.kv_routing_capabilities is None


def test_kv_routing_omits_incomplete_rank(routing_engine, monkeypatch):
    ready, scheduler = routing_engine
    groups = [*ready.kv_cache_groups]
    groups[-1] = replace(groups[-1], kind="unknown")
    for unsupported in (
        replace(ready, kv_cache_groups=groups),
        replace(ready, kv_events_config=None),
        replace(
            ready,
            kv_events_config=replace(ready.kv_events_config, replay_endpoint=None),
        ),
        replace(ready, prefix_hash_config=None),
        replace(ready, prefix_hash_config=PrefixHashConfig("sha256", 16, bytes(32))),
        replace(ready, supports_lora=True),
        replace(ready, kv_connectors=["NixlConnector"]),
        # The scheduler has no such connector, despite its reported name.
        replace(ready, kv_connectors=["MooncakeStoreConnector"]),
        replace(ready, weight_transfer_backend="nccl"),
    ):
        assert get_kv_routing_capabilities(unsupported, scheduler) is None

    monkeypatch.setenv("VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES", "1")
    assert get_kv_routing_capabilities(ready, scheduler) is None
