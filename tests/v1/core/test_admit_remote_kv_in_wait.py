# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Scheduler.admit_one_waiting_remote_kv()."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm.config import (
    CacheConfig,
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

BLOCK_SIZE = 16


class _StubAsyncConnector:
    supports_divergent_local_hybrid_hits = False

    def __init__(self, ext_tokens: int = 32) -> None:
        self.ext_tokens = ext_tokens
        self.updated: list[tuple[str, int]] = []

    def on_new_request(self, req):
        return None

    def get_num_new_matched_tokens(self, req, local_tokens):
        return self.ext_tokens, True

    def get_loaded_kv_cache_group_ids_for_prefix(self, req, num_computed_tokens):
        return (0,)

    def update_state_after_alloc(self, req, blocks, ext_tokens):
        self.updated.append((req.request_id, ext_tokens))

    def get_external_cache_hit_sources(self, req, hits):
        return None

    def build_connector_meta(self, scheduler_output):
        return None

    def get_finished_count(self):
        return None

    def get_block_ids_with_load_errors(self):
        return set()

    def take_events(self):
        return []


def _create_kv_consumer_scheduler(num_blocks: int = 16) -> Scheduler:
    scheduler_config = SchedulerConfig(
        max_num_seqs=8,
        max_num_batched_tokens=256,
        max_model_len=256,
        enable_chunked_prefill=True,
        is_encoder_decoder=False,
        disable_hybrid_kv_cache_manager=True,
        watermark=0.0,
    )
    model_config = ModelConfig(
        model="facebook/opt-125m",
        task="generate",
        tokenizer="facebook/opt-125m",
        tokenizer_mode="auto",
        trust_remote_code=False,
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
    )
    cache_config = CacheConfig(
        block_size=BLOCK_SIZE,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=True,
    )
    cache_config.num_gpu_blocks = num_blocks
    vllm_config = VllmConfig(
        model_config=model_config,
        scheduler_config=scheduler_config,
        cache_config=cache_config,
        parallel_config=ParallelConfig(),
        kv_transfer_config=KVTransferConfig(
            kv_connector="ExampleConnector",
            kv_role="kv_consumer",
        ),
    )
    register_all_kvcache_specs(vllm_config)
    kv_spec = FullAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer"], kv_spec)],
    )
    sched = Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=BLOCK_SIZE,
        log_stats=False,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )
    sched.connector = _StubAsyncConnector(ext_tokens=32)
    return sched


def _make_remote_req(req_id: str, num_tokens: int = 32) -> Request:
    req = Request(
        request_id=req_id,
        prompt_token_ids=[1] * num_tokens,
        sampling_params=SamplingParams(ignore_eos=True, max_tokens=8),
        pooling_params=None,
    )
    req.kv_transfer_params = {"do_remote_prefill": True}
    return req


def test_can_admit_remote_kv_in_wait_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", None, raising=False)
    init_none_hash(sha256)
    sched = _create_kv_consumer_scheduler()
    assert sched.can_admit_remote_kv_in_wait() is True

    sched.cache_aware_window = 4
    assert sched.can_admit_remote_kv_in_wait() is False
    sched.cache_aware_window = 0

    sched.policy = SchedulingPolicy.PRIORITY
    assert sched.can_admit_remote_kv_in_wait() is False
    sched.policy = SchedulingPolicy.FCFS

    offload_conn = object.__new__(OffloadingConnector)
    sched.connector = offload_conn
    assert sched.can_admit_remote_kv_in_wait() is False

    sched.connector = SimpleNamespace(
        sub_connectors=[_StubAsyncConnector(), offload_conn]
    )
    assert sched.can_admit_remote_kv_in_wait() is False


def test_admit_one_waiting_remote_kv_and_decode_headroom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", None, raising=False)
    init_none_hash(sha256)

    sched = _create_kv_consumer_scheduler(num_blocks=6)
    req1 = _make_remote_req("r1", num_tokens=32)
    req2 = _make_remote_req("r2", num_tokens=32)
    sched.add_request(req1)
    sched.add_request(req2)

    assert sched.admit_one_waiting_remote_kv() is True
    assert req1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert req1 in sched.deferred_waiting
    assert list(sched.kv_holding_waiting) == [req1]

    # Simulate 3 running decode requests needing 1 block each on the next step:
    # only 4 free blocks remain, so admitting a 2-block request must back out
    # rather than consuming the 3-block decode headroom.
    sched.running.extend(SimpleNamespace(request_id=f"run-{i}") for i in range(3))
    assert sched.admit_one_waiting_remote_kv() is False
    assert req2.status == RequestStatus.WAITING

    sched.running.clear()
    assert sched.admit_one_waiting_remote_kv() is True
    assert list(sched.kv_holding_waiting) == [req1, req2]
    sched_out = sched.schedule()
    assert sched_out.total_num_scheduled_tokens == 0
