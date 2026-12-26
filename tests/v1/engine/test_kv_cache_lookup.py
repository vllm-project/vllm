# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace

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
from vllm.v1.engine import PrefixHashConfig
from vllm.v1.engine.kv_cache_lookup import get_kv_cache_lookup
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.structured_output import StructuredOutputManager

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    "mode,lookahead,scheduled",
    [
        ("full", 0, 0),
        ("custom", 0, 0),
        ("window", 0, 0),
        ("draft", 0, 0),
        ("ngram", 0, 3),
        ("mtp", 3, 3),
        ("skip", 1, 0),
        ("skip_ngram", 0, 0),
    ],
)
def test_kv_cache_lookup(mode, lookahead, scheduled, monkeypatch):
    monkeypatch.setenv("VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES", "0")
    skip = mode.startswith("skip")
    transfer = None
    if skip:
        transfer = KVTransferConfig(
            kv_connector="MooncakeConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={"mamba_checkpoint_backoff": True},
        )
    config = create_test_vllm_config(
        kv_transfer_config=transfer,
        cache_config=CacheConfig(
            block_size=16,
            enable_prefix_caching=True,
            prefix_caching_hash_algo="sha256_cbor",
        ),
        kv_events_config=KVEventsConfig(
            enable_kv_cache_events=True,
            endpoint="inproc://kv-lookup",
            replay_endpoint="inproc://kv-replay",
            topic="worker",
        ),
    )
    groups = [new_kv_cache_group(["attn"], new_kv_cache_layer())]
    if mode in ("window", "draft"):
        cls = DFlashSlidingWindowManager if mode == "draft" else SlidingWindowManager
        groups.append(
            new_kv_cache_group(
                ["tail"], new_kv_cache_spec(), cls.config(sliding_window=32)
            )
        )
    if mode.endswith("ngram"):
        config.speculative_config = SpeculativeConfig(
            model="ngram",
            num_speculative_tokens=3,
            prefill_skip_draft_verification=skip,
        )
    if mode in ("mtp", "skip"):
        from tests.v1.kv_connector.unit.utils import set_mtp_config

        set_mtp_config(config, num_lookahead=lookahead)
        if skip:
            assert config.speculative_config is not None
            config.speculative_config.num_speculative_tokens = 3
            config.speculative_config.prefill_skip_draft_verification = True
            mamba = new_mamba_layer(
                enable_prefix_caching=True, num_speculative_blocks=0
            )
            groups.append(new_kv_cache_group(["state"], mamba))
    config.cache_config.num_gpu_blocks = 128
    cls_scheduler = PrefixLMScheduler if mode == "custom" else Scheduler
    scheduler = cls_scheduler(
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
    try:
        prefix = PrefixHashConfig("sha256_cbor", 16, bytes(32), lookahead)
        lookup = get_kv_cache_lookup(scheduler, prefix)
        if mode == "custom":
            assert lookup is None
            return
        assert lookup is not None
        assert lookup["scheduled_spec_tokens"] == scheduled
        assert lookup["draft_window_groups"] == ([1] if mode == "draft" else [])
        if mode in ("window", "draft"):
            assert lookup["window_reaches"] == [None, 31]
        if skip:
            assert lookup["connector_metadata"]["prefill_backoff"] == {
                "min_tokens": lookahead,
                "checkpoint_alignment_tokens": 16 if lookahead else None,
            }
        else:
            assert lookup["connector_metadata"] is None
        assert (
            get_kv_cache_lookup(scheduler, replace(prefix, num_lookahead_tokens=7))
            is None
        )
        monkeypatch.setenv("VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES", "1")
        assert get_kv_cache_lookup(scheduler, prefix) is None
    finally:
        scheduler.shutdown()
