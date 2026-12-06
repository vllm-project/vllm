# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Functional tests for token-aware DP load balancing (`prefill_tokens`)."""

import asyncio
import queue
import time
import uuid
from collections import Counter, defaultdict
from types import SimpleNamespace

import torch

from vllm import SamplingParams
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutputs, EngineCoreRequest
from vllm.v1.engine.coordinator import EngineState
from vllm.v1.engine.core import DPEngineCoreProc
from vllm.v1.engine.core_client import DPLBAsyncMPClient


def _make_client(
    num_engines: int = 2, client_count: int = 1, mode: str = "prefill_tokens"
) -> DPLBAsyncMPClient:
    client = object.__new__(DPLBAsyncMPClient)
    client.client_count = client_count
    client.reqs_in_flight = {}
    client.streaming_reqs = set()
    client.engine_inflight = Counter()
    client.engine_inflight_tokens = defaultdict(dict)
    client._optimistic_lb_entries = {}
    client.core_engines = [bytes([i, 0]) for i in range(num_engines)]
    client.lb_engines = [[0, 0, 0.0, 0] for _ in range(num_engines)]
    client.eng_start_index = 0
    client._kv_event_sources = {}
    client.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_lb_mode=mode)
    )
    return client


def _make_req(
    n_tokens: int | None, *, prompt_embeds: torch.Tensor | None = None
) -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id=f"req-{uuid.uuid4().hex[:8]}",
        prompt_token_ids=None if n_tokens is None else [1] * n_tokens,
        prompt_embeds=prompt_embeds,
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        arrival_time=time.time(),
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


def test_prefill_tokens_mixed_length_and_finish_cleanup():
    """Routes short prompts away from a 64K prompt and cleans up on finish."""
    client = _make_client(num_engines=2)
    r_long = _make_req(65536)
    e0 = client.get_core_engine_for_request(r_long)
    assert e0 == client.core_engines[0]
    for _ in range(4):
        assert (
            client.get_core_engine_for_request(_make_req(2048))
            == client.core_engines[1]
        )
    assert client.lb_engines[0][3] == 65536
    assert client.lb_engines[1][3] == 8192

    # prompt_embeds length is accounted and cleaned up on finish.
    r_emb = _make_req(None, prompt_embeds=torch.zeros((16384, 4)))
    assert client.get_core_engine_for_request(r_emb) == client.core_engines[1]
    assert (
        client.engine_inflight_tokens[client.core_engines[1]][r_emb.request_id] == 16384
    )

    outputs = EngineCoreOutputs(finished_requests={r_long.request_id, r_emb.request_id})
    asyncio.run(DPLBAsyncMPClient.process_engine_outputs(client, outputs))
    assert r_long.request_id not in client.engine_inflight_tokens[e0]
    assert r_emb.request_id not in client.engine_inflight_tokens[client.core_engines[1]]


def test_prefill_tokens_drain_progress_and_multi_client():
    """Follows scheduler-reported drain progress and avoids double-counting."""
    client = _make_client(num_engines=2, client_count=8)
    # Another API server loaded engine 0 with 100K uncomputed tokens.
    client.lb_engines = [[0, 1, 0.1, 100_000], [0, 0, 0.0, 0]]
    assert (
        client.get_core_engine_for_request(_make_req(32_000)) == client.core_engines[1]
    )

    # Snapshot now reflects our 32K req on engine 1 while engine 0 drained to 40K.
    # Must not double-count engine 1 to 64K.
    client.lb_engines = [[0, 1, 0.1, 40_000], [0, 1, 0.1, 32_000]]
    assert client.get_core_engine_for_request(_make_req(4096)) == client.core_engines[1]

    # Once engine 0 drains to 8K remaining, new prompts switch to engine 0.
    client.lb_engines = [[0, 1, 0.1, 8_192], [0, 2, 0.1, 36_096]]
    assert (
        client.get_core_engine_for_request(_make_req(16_384)) == client.core_engines[0]
    )


def test_prefill_tokens_stale_snapshot_rebind():
    """Stale snapshot rebinds neither collapse bursts nor double-count routes."""
    k = 1024
    client = _make_client(num_engines=2)
    assert (
        client.get_core_engine_for_request(_make_req(64 * k)) == client.core_engines[0]
    )
    assert (
        client.get_core_engine_for_request(_make_req(8 * k)) == client.core_engines[1]
    )

    # Stale snapshot misses both in-flight requests.
    client.lb_engines = [[0, 0, 0.0, 0], [0, 0, 0.0, 0]]
    assert (
        client.get_core_engine_for_request(_make_req(40 * k)) == client.core_engines[1]
    )
    # Next route before snapshot sees e1 = 40K optimistic + 8K in-transit = 48K < 64K.
    assert (
        client.get_core_engine_for_request(_make_req(16 * k)) == client.core_engines[1]
    )
    # Now e0 = 64K, e1 = 64K (56K optimistic + 8K in-transit); req tie-break picks e0.
    assert (
        client.get_core_engine_for_request(_make_req(2 * k)) == client.core_engines[0]
    )


def test_prefill_tokens_kv_pressure_and_decode_tiebreak():
    """Applies KV pressure to waiting tokens and falls back to req_score on decode."""
    client = _make_client(num_engines=2)
    # 10K waiting at 100% KV -> 10K + 3*10K = 40K > 25K.
    client.lb_engines = [[2, 1, 1.0, 10_000], [0, 2, 0.2, 25_000]]
    assert client.get_core_engine_for_request(_make_req(1024)) == client.core_engines[1]

    # Pure decode (0 uncomputed tokens everywhere): tie-breaks on req_score.
    client = _make_client(num_engines=2)
    client.lb_engines = [[0, 10, 0.3, 0], [0, 2, 0.3, 0]]
    assert client.get_core_engine_for_request(_make_req(1024)) == client.core_engines[1]


def test_scheduler_and_dp_core_uncomputed_token_publish():
    """Scheduler sums positive remaining prompt tokens; DP core gates publish."""
    sched = object.__new__(Scheduler)
    sched.running = [
        SimpleNamespace(num_prompt_tokens=1000, num_computed_tokens=400),
        SimpleNamespace(num_prompt_tokens=500, num_computed_tokens=512),
    ]
    sched.waiting = [SimpleNamespace(num_prompt_tokens=2000, num_computed_tokens=0)]
    sched.kv_holding_waiting = [
        SimpleNamespace(num_prompt_tokens=800, num_computed_tokens=200)
    ]
    sched.async_kv_waiting = [
        SimpleNamespace(num_prompt_tokens=300, num_computed_tokens=0)
    ]
    assert sched.get_num_uncomputed_prompt_tokens() == 3500
    assert EngineState().request_counts == [0, 0, 0.0, 0]

    for pub_tok, expect_second in ((False, False), (True, True)):
        proc = object.__new__(DPEngineCoreProc)
        proc.publish_dp_lb_stats = True
        proc.publish_dp_lb_uncomputed_tokens = pub_tok
        proc.last_counts = (0, 0, 0)
        proc.step_counter = 1
        proc.current_wave = 0
        proc.output_queue = queue.Queue()
        rem = [16000]
        proc.scheduler = SimpleNamespace(
            get_request_counts=lambda: (1, 0),
            get_kv_cache_usage=lambda: 0.25,
            get_num_uncomputed_prompt_tokens=lambda rem=rem: rem[0],
        )
        proc._maybe_publish_request_counts()
        _, out1 = proc.output_queue.get_nowait()
        assert out1.scheduler_stats.num_uncomputed_prompt_tokens == (
            16000 if pub_tok else 0
        )

        rem[0] = 8000
        proc.step_counter = 2
        proc._maybe_publish_request_counts()
        assert proc.output_queue.qsize() == (1 if expect_second else 0)
        if expect_second:
            _, out2 = proc.output_queue.get_nowait()
            assert out2.scheduler_stats.num_uncomputed_prompt_tokens == 8000
