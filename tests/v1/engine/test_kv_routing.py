# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace

import msgspec
import pytest

from tests.config_utils import create_test_vllm_config
from tests.v1.core.utils import new_kv_cache_group, new_kv_cache_layer, new_mamba_layer
from vllm.config import CacheConfig, KVEventsConfig
from vllm.v1.core.sched.prefix_lm_scheduler import PrefixLMScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import (
    EngineCoreReadyResponse,
    KVCacheGroupMetadata,
    PrefixHashConfig,
)
from vllm.v1.engine.kv_routing import _group_capability, get_kv_routing_capabilities
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.structured_output import StructuredOutputManager

pytestmark = pytest.mark.cpu_test


def test_sliding_layout_requires_the_reported_window_to_cover_retained_tokens():
    group = new_kv_cache_group(["attn"], new_kv_cache_layer(sliding_window=17))
    metadata = KVCacheGroupMetadata(0, "sliding_window", 16, 17)
    entry = _group_capability(metadata, group)
    assert entry is not None and entry["sliding_window"] == 17
    config = group.manager_config
    extended = replace(config, params=replace(config.params, extra_retained_tokens=16))
    assert _group_capability(metadata, replace(group, manager_config=extended)) is None


@pytest.fixture(params=["full", "hybrid"])
def routing_engine(request, monkeypatch):
    monkeypatch.setenv("VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES", "0")
    config = create_test_vllm_config(
        model_config_kwargs={"served_model_name": "served"},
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
    config.cache_config.num_gpu_blocks = 128
    groups = [new_kv_cache_group(["attn"], new_kv_cache_layer())]
    metadata = [KVCacheGroupMetadata(0, "full_attention", 16)]
    if request.param == "hybrid":
        mamba = new_mamba_layer(enable_prefix_caching=True, num_speculative_blocks=0)
        groups.append(new_kv_cache_group(["state"], mamba))
        metadata.append(KVCacheGroupMetadata(1, "mamba", 16))
    scheduler_cls = PrefixLMScheduler if request.param == "prefix_lm" else Scheduler
    scheduler = scheduler_cls(
        vllm_config=config,
        kv_cache_config=KVCacheConfig(
            num_blocks=128, kv_cache_tensors=[], kv_cache_groups=groups
        ),
        structured_output_manager=StructuredOutputManager(config),
        block_size=16,
    )
    ready = EngineCoreReadyResponse(
        max_model_len=2048,
        num_gpu_blocks=128,
        block_size=16,
        dp_stats_address=None,
        dtype="float16",
        vllm_version="test",
        world_size=1,
        data_parallel_size=2,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        decode_context_parallel_size=1,
        data_parallel_rank=1,
        max_num_seqs=16,
        max_num_batched_tokens=2048,
        instance_id="worker",
        supports_lora=False,
        max_loras=0,
        kv_events_config=scheduler.get_kv_event_publisher_config(),
        prefix_hash_config=PrefixHashConfig("sha256_cbor", 16, bytes(range(32))),
        kv_cache_groups=metadata,
        vllm_config={"secret": "private"},
    )
    try:
        yield ready, scheduler
    finally:
        scheduler.shutdown()


def test_kv_routing_ready_wire_format(routing_engine):
    ready, scheduler = routing_engine
    ready.kv_routing_capabilities = get_kv_routing_capabilities(ready, scheduler)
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
    assert b"private" not in msgspec.msgpack.encode(report)
    assert "endpoint" not in report


@pytest.mark.parametrize("routing_engine", ["prefix_lm"], indirect=True)
def test_kv_routing_omits_scheduler_with_custom_cache_salt(routing_engine):
    ready, scheduler = routing_engine
    assert get_kv_routing_capabilities(ready, scheduler) is None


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
