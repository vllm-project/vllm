# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import importlib
import inspect
import os
import random
import signal
import time
import uuid
from collections import Counter
from concurrent.futures import Future
from dataclasses import dataclass
from threading import Thread
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
from transformers import AutoTokenizer

from tests.utils import multi_gpu_test
from vllm import SamplingParams
from vllm.distributed.kv_events import BlockStored, KVEventBatch, ZmqEventPublisher
from vllm.engine.arg_utils import EngineArgs
from vllm.platforms import current_platform
from vllm.pooling_params import LateInteractionParams, PoolingParams
from vllm.usage.usage_lib import UsageContext
from vllm.utils.torch_utils import set_default_torch_num_threads
from vllm.v1.engine import (
    EngineCoreOutputs,
    EngineCoreReadyResponse,
    EngineCoreRequest,
)
from vllm.v1.engine.core import EngineCore
from vllm.v1.engine.core_client import (
    AsyncMPClient,
    DPLBAsyncMPClient,
    EngineCoreClient,
    MPClient,
    SyncMPClient,
)
from vllm.v1.engine.dplb_prefill_tokens import (
    PrefillTokenDPLB,
    SharedPrefillTokenState,
)
from vllm.v1.engine.utils import CoreEngineProcManager
from vllm.v1.executor.abstract import Executor
from vllm.v1.pool.late_interaction import (
    LATE_INTERACTION_MODE_CACHE_QUERY,
    LATE_INTERACTION_MODE_SCORE_DOC,
)

from ...distributed.conftest import MockSubscriber
from ...utils import create_new_process_for_each_test

if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
    pytest.skip(
        reason="V1 currently only supported on CUDA-alike and XPU platforms",
        allow_module_level=True,
    )

MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"
TOKENIZER = AutoTokenizer.from_pretrained(MODEL_NAME)
PROMPT = "Hello my name is Robert and I love quantization kernels"
PROMPT_TOKENS = TOKENIZER(PROMPT).input_ids
TEST_MODULE = "tests.v1.engine.test_engine_core_client"

_REQUEST_COUNTER = 0


def make_request(
    params: SamplingParams, prompt_tokens_ids: list[int] | None = None
) -> EngineCoreRequest:
    if not prompt_tokens_ids:
        prompt_tokens_ids = PROMPT_TOKENS

    global _REQUEST_COUNTER
    _REQUEST_COUNTER += 1
    request_id = f"request-{_REQUEST_COUNTER}"
    return EngineCoreRequest(
        request_id=request_id,
        external_req_id=f"{request_id}-{uuid.uuid4()}",
        prompt_token_ids=prompt_tokens_ids,
        mm_features=None,
        sampling_params=params,
        pooling_params=None,
        arrival_time=time.time(),
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


def _reload_envs_module():
    import vllm.envs as envs_mod

    cache_clear = getattr(getattr(envs_mod, "__getattr__", None), "cache_clear", None)
    if cache_clear is not None:
        cache_clear()
    return importlib.reload(envs_mod)


def _reload_core_client_module():
    module = importlib.import_module("vllm.v1.engine.core_client")
    return importlib.reload(module)


def test_mp_client_uses_env_timeout(monkeypatch: pytest.MonkeyPatch):
    timeout_value = 654
    monkeypatch.setenv("VLLM_ENGINE_READY_TIMEOUT_S", str(timeout_value))

    # Ensure that the environment variable is loaded if caching is enabled
    _reload_envs_module()
    core_client_mod = _reload_core_client_module()

    poll_timeouts: list[int] = []

    class ShadowSocket:
        def poll(self, timeout: int) -> int:
            # Capture the timeout value for each poll call
            poll_timeouts.append(timeout)
            return 1

        def recv_multipart(self):
            return (b"\x00\x00", b"")

    class DummySocket:
        def send_multipart(self, _msg, *, copy: bool = False, track: bool = False):
            if track:
                return SimpleNamespace(done=True)

        def recv_multipart(self, *, copy: bool = False):
            return (b"", b"")

        def close(self, *, linger: int = 0):
            pass

        def bind(self, _address):
            pass

        def connect(self, _address):
            pass

        def setsockopt(self, *_args, **_kwargs):
            pass

        def getsockopt_string(self, _option):
            return "inproc://dummy"

    monkeypatch.setattr(core_client_mod.zmq.Socket, "shadow", lambda *_: ShadowSocket())
    monkeypatch.setattr(
        core_client_mod, "make_zmq_socket", lambda *_, **__: DummySocket()
    )

    parallel_config = SimpleNamespace(
        data_parallel_size=1,
        data_parallel_rank=0,
        data_parallel_index=0,
        data_parallel_size_local=1,
        data_parallel_rank_local=None,
        data_parallel_hybrid_lb=False,
        data_parallel_external_lb=False,
        local_engines_only=False,
        enable_elastic_ep=False,
    )
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        cache_config=SimpleNamespace(effective_attention_block_size=None),
    )

    client = core_client_mod.MPClient(
        asyncio_mode=False,
        vllm_config=vllm_config,
        executor_class=object,
        collect_stats=False,
        client_addresses={
            "input_address": "inproc://input",
            "output_address": "inproc://output",
        },
    )
    try:
        # timeout_value is in seconds, but poll receives milliseconds
        assert poll_timeouts == [timeout_value * 1000]
    finally:
        client.shutdown()


def _make_pooling_request(
    request_id: str, *, mode: str | None = None, query_key: str | None = None
) -> EngineCoreRequest:
    late_interaction_params = None
    if mode is not None and query_key is not None:
        late_interaction_params = LateInteractionParams(
            mode=mode,
            query_key=query_key,
        )

    return EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        sampling_params=None,
        pooling_params=PoolingParams(
            task="token_embed",
            late_interaction_params=late_interaction_params,
        ),
        arrival_time=time.time(),
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


def _make_dplb_client(
    num_engines: int = 3, client_count: int = 1, lb_mode: str = "req_count"
) -> DPLBAsyncMPClient:
    client = object.__new__(DPLBAsyncMPClient)
    client.client_count = client_count
    client.reqs_in_flight = {}
    client.streaming_reqs = set()
    client.engine_inflight = Counter()
    client._prefill_token_lb = (
        PrefillTokenDPLB(client_count) if lb_mode == "prefill_tokens" else None
    )
    client.core_engines = [bytes([i, 0]) for i in range(num_engines)]
    client.lb_engines = [[0, 0, 0.0, 0] for _ in range(num_engines)]
    client.eng_start_index = 0
    client._kv_event_sources = {}
    client.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            all2all_backend="allgather_reducescatter",
            data_parallel_lb_mode=lb_mode,
        ),
    )
    return client


def test_dplb_weight_checksums_gather_every_engine():
    """call_utility_async on a DPLB client would keep only the first engine."""
    client = _make_dplb_client(num_engines=2)

    async def call_utility(method, *args, engine):
        assert (method, args) == ("compute_weight_checksums", ())
        return [{f"dp{engine[0]}:tp{tp}:w": "x"} for tp in (0, 1)]

    client._call_utility_async = call_utility  # type: ignore[method-assign]
    workers = asyncio.run(client.compute_weight_checksums_async())
    assert [key for worker in workers for key in worker] == [
        "dp0:tp0:w",
        "dp0:tp1:w",
        "dp1:tp0:w",
        "dp1:tp1:w",
    ]


def test_dplb_late_interaction_sticky_routing():
    client = _make_dplb_client()

    query_key = "rerank-abc-query-0"
    query_request = _make_pooling_request(
        "query-req", mode=LATE_INTERACTION_MODE_CACHE_QUERY, query_key=query_key
    )
    doc_request = _make_pooling_request(
        "doc-req", mode=LATE_INTERACTION_MODE_SCORE_DOC, query_key=query_key
    )

    query_engine = client.get_core_engine_for_request(query_request)
    doc_engine = client.get_core_engine_for_request(doc_request)

    assert query_engine == doc_engine
    assert client.reqs_in_flight["query-req"] == query_engine
    assert client.reqs_in_flight["doc-req"] == doc_engine


def test_dplb_non_late_interaction_still_uses_lb():
    client = _make_dplb_client()
    client.lb_engines = [[2, 1, 0.0], [0, 0, 0.0], [1, 0, 0.0]]

    request = make_request(SamplingParams(max_tokens=1))
    chosen_engine = client.get_core_engine_for_request(request)

    assert chosen_engine == client.core_engines[1]
    assert client.lb_engines[1][0] == 1


def test_dplb_in_flight_request_stays_on_same_engine():
    client = _make_dplb_client()
    request = make_request(SamplingParams(max_tokens=1))
    engine = client.core_engines[2]
    client.reqs_in_flight[request.request_id] = engine
    client.engine_inflight[engine] = 1

    chosen_engine = client.get_core_engine_for_request(request)

    assert chosen_engine == engine
    assert client.engine_inflight[engine] == 1


def test_dplb_burst_round_robins_despite_snapshot_rebinds():
    """A stats snapshot rebind wipes the optimistic lb_engines increments;
    the exact in-flight floor must keep a burst spreading round-robin."""
    client = _make_dplb_client(num_engines=4)

    for _ in range(4):
        client.get_core_engine_for_request(make_request(SamplingParams(max_tokens=1)))
    # Coordinator snapshot arrives, not yet reflecting the 4 routed requests.
    client.lb_engines = [[0, 0, 0.0] for _ in range(4)]
    for _ in range(4):
        client.get_core_engine_for_request(make_request(SamplingParams(max_tokens=1)))

    assert sorted(client.engine_inflight.values()) == [2, 2, 2, 2]


@pytest.mark.asyncio
async def test_dplb_scale_down_routes_after_stale_stats_snapshot():
    """A coordinator snapshot during scale-down must only route to survivors."""
    import msgspec
    import zmq.asyncio

    client = _make_dplb_client(num_engines=4)
    client.engine_ranks_managed = list(range(4))
    client.engines_running = True
    client.current_wave = 0
    client.resources = SimpleNamespace(stats_update_task=None)
    client.stats_update_address = "inproc://scale-down-stats"
    client.scale_sock_addr = "inproc://scale-down-notify"
    pause_started = asyncio.Event()

    async def pause_scheduler(*args, **kwargs):
        pause_started.set()
        await asyncio.Future()

    client._call_utility_async = pause_scheduler  # type: ignore[method-assign]

    with (
        zmq.asyncio.Context() as ctx,
        ctx.socket(zmq.XPUB) as coordinator,
        ctx.socket(zmq.PAIR) as scale_socket,
    ):
        client.ctx = ctx
        coordinator.bind(client.stats_update_address)
        scale_socket.bind(client.scale_sock_addr)
        client._ensure_stats_update_task()
        scale_task = None
        try:
            # Wait for subscription so the snapshot cannot be dropped.
            await asyncio.wait_for(coordinator.recv(), timeout=5)
            scale_task = asyncio.create_task(client._commit_scale_down_elastic_ep(2))
            await asyncio.wait_for(pause_started.wait(), timeout=5)

            # The coordinator still knows about all four engines while the
            # client has already stopped routing to the two removed engines.
            counts = [[0, 0, 0.0], [0, 0, 0.0], [1, 0, 0.0], [1, 0, 0.0]]
            await coordinator.send(msgspec.msgpack.encode((counts, 1, True)))

            async def wait_for_snapshot():
                while client.current_wave != 1:
                    await asyncio.sleep(0)

            await asyncio.wait_for(wait_for_snapshot(), timeout=5)
            chosen = client.get_core_engine_for_request(
                _make_pooling_request("scale-down-request")
            )
            assert chosen == client.core_engines[0]
        finally:
            stats_update_task = client.resources.stats_update_task
            assert stats_update_task is not None
            tasks = [stats_update_task]
            if scale_task is not None:
                tasks.append(scale_task)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def test_dplb_snapshot_backpressure_overrides_inflight():
    """An engine reported heavily loaded by the coordinator is avoided even
    when this client has routed nothing to it."""
    client = _make_dplb_client(num_engines=2)
    client.lb_engines = [[5, 10, 0.0], [0, 0, 0.0]]

    chosen = client.get_core_engine_for_request(
        make_request(SamplingParams(max_tokens=1))
    )

    assert chosen == client.core_engines[1]


def test_dplb_kv_pressure_amplifies_waiting_penalty():
    """A waiting queue on a KV-bound engine (slow drain) is penalized, while
    the same queue with low KV usage is not (e.g. transient burst)."""
    client = _make_dplb_client(num_engines=2)
    # Engine 0 has a smaller total but is KV-bound with a queue.
    client.lb_engines = [[5, 10, 1.0], [0, 20, 0.2]]

    chosen = client.get_core_engine_for_request(
        make_request(SamplingParams(max_tokens=1))
    )
    assert chosen == client.core_engines[1]

    # Same counts without KV pressure: the smaller total wins.
    client = _make_dplb_client(num_engines=2)
    client.lb_engines = [[5, 10, 0.2], [0, 20, 0.2]]

    chosen = client.get_core_engine_for_request(
        make_request(SamplingParams(max_tokens=1))
    )
    assert chosen == client.core_engines[0]


def test_dplb_finished_requests_release_inflight():
    client = _make_dplb_client(num_engines=2)

    req = make_request(SamplingParams(max_tokens=1))
    engine = client.get_core_engine_for_request(req)
    assert client.engine_inflight[engine] == 1

    outputs = EngineCoreOutputs(finished_requests={req.request_id})
    asyncio.run(DPLBAsyncMPClient.process_engine_outputs(client, outputs))

    assert client.engine_inflight[engine] == 0
    assert req.request_id not in client.reqs_in_flight


def test_dplb_prefill_tokens_routes_by_uncomputed_tokens():
    """In prefill_tokens mode, the engine with fewer uncomputed prompt tokens
    wins even when it has more requests; req_count still picks fewer requests."""
    req = make_request(SamplingParams(max_tokens=1), prompt_tokens_ids=[1] * 2_000)

    tok_client = _make_dplb_client(num_engines=2, lb_mode="prefill_tokens")
    tok_client.lb_engines = [[0, 1, 0.1, 64_000], [0, 3, 0.1, 4_000]]
    assert tok_client.get_core_engine_for_request(req) == tok_client.core_engines[1]
    assert tok_client.lb_engines[1][3] == 6_000

    req_client = _make_dplb_client(num_engines=2, lb_mode="req_count")
    req_client.lb_engines = [[0, 1, 0.1, 64_000], [0, 3, 0.1, 4_000]]
    assert req_client.get_core_engine_for_request(req) == req_client.core_engines[0]


def test_dplb_prefill_tokens_burst_rebind_and_release():
    """Optimistic token bumps spread heterogeneous bursts; a stale snapshot
    rebind restores unreflected in-transit tokens until completion releases them."""
    client = _make_dplb_client(num_engines=2, lb_mode="prefill_tokens")
    long_req = make_request(
        SamplingParams(max_tokens=1), prompt_tokens_ids=[1] * 64_000
    )
    short_a = make_request(SamplingParams(max_tokens=1), prompt_tokens_ids=[2] * 4_000)
    short_b = make_request(SamplingParams(max_tokens=1), prompt_tokens_ids=[3] * 4_000)

    e_long = client.get_core_engine_for_request(long_req)
    assert e_long == client.core_engines[0]
    assert client.get_core_engine_for_request(short_a) == client.core_engines[1]
    # Rebind stale empty snapshot before either request is reflected.
    client.lb_engines = [[0, 0, 0.0, 0], [0, 0, 0.0, 0]]
    # Engine 0 still owes 64K in transit vs engine 1's 4K.
    assert client.get_core_engine_for_request(short_b) == client.core_engines[1]

    # Finishing the long request releases its in-transit token tracking.
    outputs = EngineCoreOutputs(finished_requests={long_req.request_id})
    asyncio.run(DPLBAsyncMPClient.process_engine_outputs(client, outputs))
    client.lb_engines = [[0, 0, 0.0, 0], [0, 0, 0.0, 0]]
    short_c = make_request(SamplingParams(max_tokens=1), prompt_tokens_ids=[4] * 4_000)
    assert client.get_core_engine_for_request(short_c) == client.core_engines[0]


def test_dplb_prefill_tokens_multi_client_in_transit():
    """With multiple API servers, another server's single running request must
    not cancel this client's unreflected long prompt after a snapshot rebind,
    while already-reflected global load must not double-count local tokens."""
    lb = PrefillTokenDPLB(client_count=8, rng=random.Random(0))
    engines = [bytes([0, 0]), bytes([1, 0])]
    inflight: Counter[bytes] = Counter()

    # Dispatch a 64K prompt from this server to engine 1.
    req1 = make_request(SamplingParams(max_tokens=1), prompt_tokens_ids=[1] * 64_000)
    counts = [[0, 1, 0.1, 16_000], [0, 0, 0.0, 0]]
    assert lb._token_score(counts[0], engines[0], 0) == 16_000.0
    assert lb._token_score(counts[1], engines[1], 0) == 0.0
    inflight[engines[1]] += 1
    lb.on_request_dispatched(engines[1], req1)

    # Snapshot rebinds: engine 1 shows another server's 1 running decode req
    # ([0, 1, 0.1, 0]) and does not yet reflect our 64K prompt.
    rebound = [[0, 1, 0.1, 16_000], [0, 1, 0.1, 0]]
    assert lb._token_score(rebound[0], engines[0], inflight[engines[0]]) == 16_000.0
    assert lb._token_score(rebound[1], engines[1], inflight[engines[1]]) == 64_000.0

    # Once all 8 servers' requests are reflected (waiting+running == 8),
    # our inflight=1 is accounted for and must not be double-counted even
    # after an additional optimistic pick on the same snapshot entry.
    full_snap = [[0, 8, 0.2, 260_000], [0, 8, 0.2, 256_000]]
    assert lb._token_score(full_snap[1], engines[1], inflight[engines[1]]) == 256_000.0
    req3 = make_request(SamplingParams(max_tokens=1), prompt_tokens_ids=[3] * 10_000)
    chosen = lb.select_engine_index(full_snap, engines, inflight, 0, req3)
    inflight[engines[chosen]] += 1
    lb.on_request_dispatched(engines[chosen], req3)
    # Neither engine may double-count req1's 64K tokens after the optimistic bump.
    expected_eng1 = 266_000.0 if chosen == 1 else 256_000.0
    assert lb._token_score(full_snap[1], engines[1], inflight[engines[1]]) == (
        expected_eng1
    )

    # Removing engine 1 drops its tracked in-transit tokens.
    lb.on_engines_removed([engines[1]])
    after_remove = [[0, 1, 0.1, 16_000], [0, 1, 0.1, 0]]
    assert lb._token_score(after_remove[1], engines[1], inflight[engines[1]]) == 0.0


def test_dplb_prefill_tokens_multi_client_soft_argmin_anti_herding():
    """With multiple API servers, Boltzmann soft-argmin spreads picks across
    similarly loaded ranks instead of herding onto one rank, avoids heavily
    loaded or KV-pressured ranks, and preserves deterministic argmin for exact
    ties and single-client deployments."""
    engines = [bytes([i, 0]) for i in range(4)]
    inflight: Counter[bytes] = Counter()
    req = make_request(SamplingParams(max_tokens=1), prompt_tokens_ids=[1] * 4_000)

    # 8 independent API servers seeing the same snapshot with 3 near-tied light
    # ranks and 1 overloaded rank must spread across the light ranks.
    counts_spread: Counter[int] = Counter()
    for trial in range(40):
        lb = PrefillTokenDPLB(
            client_count=8,
            max_num_batched_tokens=8192,
            rng=random.Random(trial),
        )
        snap = [
            [0, 1, 0.1, 20_000],
            [0, 1, 0.1, 22_000],
            [0, 1, 0.1, 24_000],
            [0, 4, 0.2, 200_000],
        ]
        counts_spread[lb.select_engine_index(snap, engines, inflight, 0, req)] += 1
    assert len({r for r in (0, 1, 2) if counts_spread[r] > 0}) == 3
    assert counts_spread[3] == 0

    # Exact token ties (decode-only or equal backlog) fall back to req_score
    # deterministically even with client_count > 1.
    two_engines = engines[:2]
    for seed in range(20):
        lb = PrefillTokenDPLB(
            client_count=8,
            max_num_batched_tokens=8192,
            rng=random.Random(seed),
        )
        dec_snap = [[0, 10, 0.2, 0], [0, 2, 0.2, 0]]
        assert lb.select_engine_index(dec_snap, two_engines, inflight, 0, req) == 1
        tie_snap = [[0, 5, 0.2, 64_000], [0, 1, 0.2, 64_000]]
        assert lb.select_engine_index(tie_snap, two_engines, inflight, 0, req) == 1

    # Single API server stays strictly deterministic even on a 1-token gap.
    for seed in range(20):
        lb_single = PrefillTokenDPLB(
            client_count=1,
            max_num_batched_tokens=8192,
            rng=random.Random(seed),
        )
        near_snap = [[0, 1, 0.1, 20_000], [0, 1, 0.1, 20_001]]
        assert (
            lb_single.select_engine_index(near_snap, two_engines, inflight, 0, req) == 0
        )

    # Multi-client KV-pressure penalty (80K vs 20K) avoids the pressured rank.
    kv_picks: Counter[int] = Counter()
    for seed in range(40):
        lb_kv = PrefillTokenDPLB(
            client_count=8,
            max_num_batched_tokens=8192,
            rng=random.Random(seed),
        )
        kv_snap = [[2, 1, 1.0, 20_000], [0, 1, 0.2, 20_000]]
        kv_picks[lb_kv.select_engine_index(kv_snap, two_engines, inflight, 0, req)] += 1
    assert kv_picks[1] >= 36


def test_dplb_prefill_tokens_kv_pressure_and_decode_tiebreak():
    """High KV usage amplifies token backlog when requests wait; zero-prefill
    ties fall back to req_count scoring."""
    lb = PrefillTokenDPLB(client_count=1)
    engines = [bytes([0, 0]), bytes([1, 0])]
    inflight: Counter[bytes] = Counter()
    req = make_request(SamplingParams(max_tokens=1), prompt_tokens_ids=[1] * 1_000)

    # Engine 0 has fewer raw tokens (10K) but waits at 100% KV -> 40K score > 20K.
    counts_kv = [[2, 1, 1.0, 10_000], [0, 1, 0.2, 20_000]]
    assert lb.select_engine_index(counts_kv, engines, inflight, 0, req) == 1

    # Both engines have 0 uncomputed tokens -> tie-breaks on req_score.
    counts_dec = [[0, 10, 0.2, 0], [0, 2, 0.2, 0]]
    assert lb.select_engine_index(counts_dec, engines, inflight, 0, req) == 1


def test_dplb_prefill_tokens_shm_conservation_and_zero_collision():
    """Co-located multi-server SHM routing spreads equal-length bursts 1:1 with
    zero collisions, preserves exact conservation across coordinator snapshot
    updates without double-counting, and handles mixed lengths and decode ties."""
    import threading

    num_engines = 8
    cap = 64
    counters = [0] * (3 * cap + 1)
    lock = threading.Lock()
    now_ms = [10_000]

    def make_lb() -> PrefillTokenDPLB:
        return PrefillTokenDPLB(
            client_count=8,
            max_num_batched_tokens=8192,
            shared_state=SharedPrefillTokenState(counters, lock, cap),
            clock_ms=lambda: now_ms[0],
            idle_heal_ms=2_000,
        )

    lbs = [make_lb() for _ in range(8)]
    engines = [bytes([i, 0]) for i in range(num_engines)]
    inflight: Counter[bytes] = Counter()

    # 1. C1 equal-length burst (8 x 64K) across 8 independent API servers seeing
    # the same stale all-zero snapshot -> exact 1:1 zero-collision spread!
    stale_zero = [[0, 0, 0.0, 0, 0, 0] for _ in range(num_engines)]
    picks = []
    for lb in lbs:
        req = make_request(
            SamplingParams(max_tokens=1),
            prompt_tokens_ids=[1] * 65_536,
        )
        idx = lb.select_engine_index(stale_zero, engines, inflight, 0, req)
        lb.on_request_dispatched(engines[idx], req, eng_index=idx)
        picks.append(idx)
    assert sorted(picks) == list(range(num_engines))
    # Snapshot entries must NOT be mutated on the SHM path.
    assert all(entry == [0, 0, 0.0, 0, 0, 0] for entry in stale_zero)
    assert counters[:num_engines] == [65_536] * num_engines

    # 2. Coordinator snapshot arrives: rank 0 has already computed 32K (32K left),
    # rank 1 has 64K left, ranks 2..7 have 64K left; all admitted 64K.
    # Exact conservation -> no double counting; next request must go to rank 0!
    snap_mid = [
        [0, 1, 0.1, 32_768 if r == 0 else 65_536, 1, 65_536] for r in range(num_engines)
    ]
    req_short = make_request(
        SamplingParams(max_tokens=1),
        prompt_tokens_ids=[1] * 4_096,
    )
    idx_short = lbs[3].select_engine_index(snap_mid, engines, inflight, 0, req_short)
    lbs[3].on_request_dispatched(engines[idx_short], req_short, eng_index=idx_short)
    assert idx_short == 0
    assert counters[0] == 65_536 + 4_096

    # 3. Explicitly pinned request on rank 1 (bypassing select_engine_index)
    # must still increment SHM so conservation stays exact.
    req_pin = make_request(
        SamplingParams(max_tokens=1),
        prompt_tokens_ids=[1] * 8_192,
    )
    lbs[2].on_request_dispatched(engines[1], req_pin, eng_index=1)
    assert counters[1] == 65_536 + 8_192

    # 4. Dispatch failure rollback cleanly decrements SHM.
    lbs[2].on_request_dispatch_failed(engines[1], req_pin, eng_index=1)
    assert counters[1] == 65_536

    # 5. Pure decode / zero-prefill tie-break uses shared in-transit reqs.
    decode_snap = [
        [0, 10 if r != 4 else 2, 0.2, 0, counters[cap + r], counters[r]]
        for r in range(num_engines)
    ]
    req_dec = make_request(
        SamplingParams(max_tokens=1),
        prompt_tokens_ids=[1] * 0,
    )
    assert lbs[0].select_engine_index(decode_snap, engines, inflight, 0, req_dec) == 4

    # 6. External non-SHM client catch-up & idle self-healing after idle_heal_ms.
    counters[2] = 100_000  # Simulate a leaked 34,464-token counter on idle rank 2.
    counters[2 * cap + 2] = 10_000
    now_ms[0] = 12_500  # >= 2,000 ms idle.
    heal_snap = [
        [0, 1, 0.1, 50_000, 1, 65_536] if r != 2 else [0, 0, 0.0, 0, 1, 65_536]
        for r in range(num_engines)
    ]
    # Rank 3 also gets external client traffic (admitted > dispatched).
    heal_snap[3][5] = 200_000
    req_heal = make_request(
        SamplingParams(max_tokens=1),
        prompt_tokens_ids=[1] * 1_024,
    )
    idx_heal = lbs[5].select_engine_index(heal_snap, engines, inflight, 0, req_heal)
    assert idx_heal == 2
    assert counters[2] == 65_536 + 1_024
    assert counters[3] == 200_000


@pytest.mark.parametrize("final_sent", [False, True])
def test_dplb_streaming_session_abort_goes_to_all_engines(final_sent: bool):
    """A streaming-input chunk in flight when its session finished may
    re-create it on any engine, so an open session's abort reaches every
    engine. Other aborts go only to the routed engine."""
    client = _make_dplb_client(num_engines=3)
    client.resources = SimpleNamespace(engine_dead=False)
    sent: dict[bytes, list[str]] = {}

    async def abort_requests(request_ids, engine):
        sent[engine] = request_ids

    client._abort_requests = abort_requests  # type: ignore[method-assign]

    chunk = make_request(SamplingParams(max_tokens=1))
    chunk.resumable = True
    client.get_core_engine_for_request(chunk)
    if final_sent:
        chunk.resumable = False
        client.get_core_engine_for_request(chunk)
    # The engine finished the session, dropping its routing entry.
    outputs = EngineCoreOutputs(finished_requests={chunk.request_id})
    asyncio.run(DPLBAsyncMPClient.process_engine_outputs(client, outputs))
    client.reqs_in_flight["live"] = client.core_engines[1]

    asyncio.run(client.abort_requests_async([chunk.request_id, "live"]))

    if final_sent:
        expected = {client.core_engines[1]: ["live"]}
    else:
        expected = {engine: [chunk.request_id] for engine in client.core_engines}
        expected[client.core_engines[1]].append("live")
    assert sent == expected
    assert not client.streaming_reqs


@pytest.mark.parametrize(
    ("effective_size", "other_size"),
    [(None, None), (4224, 4224), (4224, 1056), (4224, None)],
)
def test_apply_ready_response_syncs_engine_metadata(effective_size, other_size):
    import msgspec

    client = object.__new__(MPClient)
    client._effective_attention_block_sizes = set()
    client.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=16, num_gpu_blocks=0),
        model_config=SimpleNamespace(max_model_len=8192),
        parallel_config=SimpleNamespace(_coord_store_port=0),
    )
    client.stats_update_address = None
    client.coordinator_input_address = None
    client.coordinator_output_address = None

    payload = msgspec.msgpack.encode(
        EngineCoreReadyResponse(
            max_model_len=8192,
            num_gpu_blocks=100,
            block_size=1056,
            dp_stats_address=None,
            dtype="bfloat16",
            vllm_version="test",
            world_size=1,
            data_parallel_size=1,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_rank=0,
            max_num_seqs=256,
            max_num_batched_tokens=8192,
            instance_id="test-instance",
            supports_lora=False,
            max_loras=0,
            coord_store_port=1234,
            coordinator_input_address="tcp://127.0.0.1:1235",
            coordinator_output_address="tcp://127.0.0.1:1236",
        )
    )
    fields = msgspec.msgpack.decode(payload)
    if effective_size is None:
        del fields["effective_attention_block_size"]
    else:
        fields["effective_attention_block_size"] = effective_size
    client._apply_ready_response(msgspec.msgpack.encode(fields))
    assert client.vllm_config.cache_config.block_size == 1056
    cache_config = client.vllm_config.cache_config
    assert cache_config.effective_attention_block_size == effective_size

    fields["effective_attention_block_size"] = other_size
    client._apply_ready_response(msgspec.msgpack.encode(fields))
    assert cache_config.effective_attention_block_size == (
        effective_size if effective_size == other_size else None
    )

    client._apply_ready_response(b"")
    assert cache_config.effective_attention_block_size is None
    assert client.vllm_config.parallel_config._coord_store_port == 1234
    assert client.coordinator_input_address == "tcp://127.0.0.1:1235"
    assert client.coordinator_output_address == "tcp://127.0.0.1:1236"


def test_apply_ready_response_syncs_mamba_block_size():
    import msgspec

    client = object.__new__(MPClient)
    client._effective_attention_block_sizes = set()
    client.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=16, num_gpu_blocks=0),
        model_config=SimpleNamespace(max_model_len=8192),
        parallel_config=SimpleNamespace(_coord_store_port=0),
    )
    client.stats_update_address = None

    payload = msgspec.msgpack.encode(
        EngineCoreReadyResponse(
            max_model_len=8192,
            num_gpu_blocks=100,
            block_size=1056,
            dp_stats_address=None,
            dtype="bfloat16",
            vllm_version="test",
            world_size=1,
            data_parallel_size=1,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_rank=0,
            max_num_seqs=256,
            max_num_batched_tokens=8192,
            instance_id="test-instance",
            supports_lora=False,
            max_loras=0,
            mamba_block_size=1056,
        )
    )
    client._apply_ready_response(payload)
    assert client.vllm_config.cache_config.mamba_block_size == 1056


def loop_until_done(client: EngineCoreClient, outputs: dict):
    while True:
        engine_core_outputs = client.get_output().outputs

        if len(engine_core_outputs) == 0:
            continue

        all_finished = True
        for out in engine_core_outputs:
            outputs[out.request_id].append(out)
            if not out.finished:
                all_finished = False

        if all_finished:
            break


async def loop_until_done_async(client: EngineCoreClient, outputs: dict):
    while True:
        engine_core_outputs = (await client.get_output_async()).outputs

        if len(engine_core_outputs) == 0:
            continue

        all_finished = True
        for out in engine_core_outputs:
            outputs[out.request_id].append(out)
            if not out.finished:
                all_finished = False

        if all_finished:
            break


async def loop_until_fully_done_async(client: EngineCoreClient, outputs: dict):
    while True:
        engine_core_outputs = (await client.get_output_async()).outputs

        if len(engine_core_outputs) == 0:
            continue

        # Add outputs to the dict
        for out in engine_core_outputs:
            outputs[out.request_id].append(out)

        # Check if all request IDs in outputs have finished
        if all(outs and outs[-1].finished for outs in outputs.values()):
            break

        await asyncio.sleep(0.1)


# Dummy utility function to monkey-patch into engine core.
def echo(self, msg: str, err_msg: str | None = None, sleep: float | None = None) -> str:
    print(f"echo util function called: {msg}, {err_msg}")
    if sleep is not None:
        time.sleep(sleep)
    if err_msg is not None:
        raise ValueError(err_msg)
    return msg


@dataclass(slots=True)
class TestMessage:
    """Test dataclass for verifying custom type serialization."""

    message: str


# Dummy utility function to monkey-patch into engine core.
def echo_dc(
    self,
    msg: str,
    return_list: bool = False,
) -> TestMessage | list[TestMessage]:
    print(f"echo dc util function called: {msg}")
    val = None if msg is None else TestMessage(msg)
    # Return dataclass to verify support for returning custom types
    # (for which there is special handling to make it work with msgspec).
    return [val for _ in range(3)] if return_list else val


# Dummy utility function to test dict serialization with custom types.
def echo_dc_dict(
    self,
    msg: str,
    return_dict: bool = False,
) -> TestMessage | dict[str, TestMessage]:
    print(f"echo dc dict util function called: {msg}")
    val = None if msg is None else TestMessage(msg)
    # Return dict of dataclasses to verify support for returning dicts
    # with custom value types.
    if return_dict:
        return {"key1": val, "key2": val, "key3": val}
    else:
        return val


# Dummy utility function to test nested structures with custom types.
def echo_dc_nested(
    self,
    msg: str,
    structure_type: str = "list_of_dicts",
) -> Any:
    print(f"echo dc nested util function called: {msg}, structure: {structure_type}")
    val = None if msg is None else TestMessage(msg)

    structures = {
        "list_of_dicts": [{"a": val, "b": val}, {"c": val, "d": val}],
        "dict_of_lists": {"list1": [val, val], "list2": [val, val]},
        "deep_nested": {"outer": [{"inner": [val, val]}, {"inner": [val]}]},
    }
    return structures.get(structure_type, val)


def future_echo(self, value: Any, num_wait_loops: int = 2) -> Future:
    """Utility that returns a Future completed once the engine is idle
    (tests deferred utility path).
    """
    future: Future = Future()

    def idle(engine: EngineCore):
        future.set_result(value)

    self._idle_state_callbacks.append(idle)
    return future


# --- Fixtures for subprocess patching ---
# These create sitecustomize.py files that patch EngineCore in spawned
# subprocesses. This is necessary because ROCm requires 'spawn' multiprocessing
# start method, which creates fresh Python interpreters that don't inherit
# monkey-patches from the parent process.


@pytest.fixture
def subprocess_echo_patch(monkeypatch, tmp_path):
    """Create sitecustomize.py so spawned subprocesses have echo method.

    This is needed because ROCm uses 'spawn' multiprocessing start method,
    which creates a fresh Python interpreter that doesn't inherit monkey-patches.
    By using sitecustomize.py, we ensure the patch is applied when Python starts.
    """
    sc = tmp_path / "sitecustomize.py"
    sc.write_text(
        "\n".join(
            [
                "import time",
                "from vllm.v1.engine.core import EngineCore",
                inspect.getsource(echo),
                "EngineCore.echo = echo",
            ]
        )
    )
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(filter(None, [str(tmp_path), os.getenv("PYTHONPATH")])),
    )


@pytest.fixture
def subprocess_echo_dc_patch(monkeypatch, tmp_path):
    """Create sitecustomize.py so spawned subprocesses have echo_dc method."""
    sc = tmp_path / "sitecustomize.py"
    sc.write_text(
        "\n".join(
            [
                "from dataclasses import dataclass",
                "",
                inspect.getsource(TestMessage),
                f"TestMessage.__module__ = '{TEST_MODULE}'",
                "",
                "from vllm.v1.engine.core import EngineCore",
                inspect.getsource(echo_dc),
                "EngineCore.echo_dc = echo_dc",
            ]
        )
    )
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(filter(None, [str(tmp_path), os.getenv("PYTHONPATH")])),
    )


@pytest.fixture
def subprocess_echo_dc_dict_patch(monkeypatch, tmp_path):
    """Create sitecustomize.py so spawned subprocesses have echo_dc_dict method."""
    sc = tmp_path / "sitecustomize.py"
    sc.write_text(
        "\n".join(
            [
                "from dataclasses import dataclass",
                "",
                inspect.getsource(TestMessage),
                f"TestMessage.__module__ = '{TEST_MODULE}'",
                "",
                "from vllm.v1.engine.core import EngineCore",
                inspect.getsource(echo_dc_dict),
                "EngineCore.echo_dc_dict = echo_dc_dict",
            ]
        )
    )
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(filter(None, [str(tmp_path), os.getenv("PYTHONPATH")])),
    )


@pytest.fixture
def subprocess_echo_dc_nested_patch(monkeypatch, tmp_path):
    """Create sitecustomize.py so spawned subprocesses have echo_dc_nested method."""
    sc = tmp_path / "sitecustomize.py"
    sc.write_text(
        "\n".join(
            [
                "from dataclasses import dataclass",
                "from typing import Any",
                "",
                inspect.getsource(TestMessage),
                f"TestMessage.__module__ = '{TEST_MODULE}'",
                "",
                "from vllm.v1.engine.core import EngineCore",
                inspect.getsource(echo_dc_nested),
                "EngineCore.echo_dc_nested = echo_dc_nested",
            ]
        )
    )
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(filter(None, [str(tmp_path), os.getenv("PYTHONPATH")])),
    )


@pytest.fixture
def subprocess_future_echo_patch(monkeypatch, tmp_path):
    """Create sitecustomize.py so spawned subprocesses have future_echo method."""
    sc = tmp_path / "sitecustomize.py"
    sc.write_text(
        "\n".join(
            [
                "from concurrent.futures import Future",
                "from typing import Any",
                "",
                "from vllm.v1.engine.core import EngineCore",
                inspect.getsource(future_echo),
                "EngineCore.future_echo = future_echo",
            ]
        )
    )
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(filter(None, [str(tmp_path), os.getenv("PYTHONPATH")])),
    )


@create_new_process_for_each_test()
@pytest.mark.parametrize("multiprocessing_mode", [True, False])
def test_engine_core_client(
    monkeypatch: pytest.MonkeyPatch,
    multiprocessing_mode: bool,
    subprocess_echo_patch,
):
    with monkeypatch.context() as m:
        # Monkey-patch core engine utility function to test.
        m.setattr(EngineCore, "echo", echo, raising=False)

        engine_args = EngineArgs(model=MODEL_NAME, enforce_eager=True)
        vllm_config = engine_args.create_engine_config(UsageContext.UNKNOWN_CONTEXT)
        executor_class = Executor.get_class(vllm_config)

        with set_default_torch_num_threads(1):
            client = EngineCoreClient.make_client(
                multiprocess_mode=multiprocessing_mode,
                asyncio_mode=False,
                vllm_config=vllm_config,
                executor_class=executor_class,
                collect_stats=False,
            )

        MAX_TOKENS = 20
        params = SamplingParams(max_tokens=MAX_TOKENS)
        """Normal Request Cycle."""
        requests = [make_request(params) for _ in range(10)]
        request_ids = [req.request_id for req in requests]

        # Add requests to the engine.
        for request in requests:
            client.add_request(request)
            time.sleep(0.01)

        outputs: dict[str, list] = {req_id: [] for req_id in request_ids}
        loop_until_done(client, outputs)

        for req_id in request_ids:
            assert len(outputs[req_id]) == MAX_TOKENS, (
                f"{outputs[req_id]=}, {MAX_TOKENS=}"
            )
        """Abort Request Cycle."""

        # Note: this code pathway will only work for multiprocessing
        # since we have to call get_output() explicitly

        # Add requests to the engine.
        for idx, request in enumerate(requests):
            client.add_request(request)
            time.sleep(0.01)
            if idx % 2 == 0:
                client.abort_requests([request.request_id])

        outputs = {req_id: [] for req_id in request_ids}
        loop_until_done(client, outputs)

        for idx, req_id in enumerate(request_ids):
            if idx % 2 == 0:
                assert len(outputs[req_id]) < MAX_TOKENS, (
                    f"{len(outputs[req_id])=}, {MAX_TOKENS=}"
                )
            else:
                assert len(outputs[req_id]) == MAX_TOKENS, (
                    f"{len(outputs[req_id])=}, {MAX_TOKENS=}"
                )
        """Abort after request is finished."""

        # Note: this code pathway will only work for multiprocessing
        # since we have to call get_output() explicitly

        request = requests[0]
        client.add_request(request)
        time.sleep(10.0)

        client.abort_requests([request.request_id])

        if multiprocessing_mode:
            """Utility method invocation"""

            core_client: SyncMPClient = client

            result = core_client.call_utility("echo", "testarg")
            assert result == "testarg"

            with pytest.raises(Exception) as e_info:
                core_client.call_utility("echo", None, "help!")

            assert str(e_info.value) == "Call to echo method failed: help!"


@pytest.mark.asyncio(loop_scope="function")
async def test_engine_core_client_asyncio(
    monkeypatch: pytest.MonkeyPatch,
    subprocess_echo_patch,
):
    with monkeypatch.context() as m:
        # Monkey-patch core engine utility function to test.
        m.setattr(EngineCore, "echo", echo, raising=False)

        engine_args = EngineArgs(model=MODEL_NAME, enforce_eager=True)
        vllm_config = engine_args.create_engine_config(
            usage_context=UsageContext.UNKNOWN_CONTEXT
        )
        executor_class = Executor.get_class(vllm_config)

        with set_default_torch_num_threads(1):
            client = EngineCoreClient.make_client(
                multiprocess_mode=True,
                asyncio_mode=True,
                vllm_config=vllm_config,
                executor_class=executor_class,
                collect_stats=True,
            )

        try:
            MAX_TOKENS = 20
            params = SamplingParams(max_tokens=MAX_TOKENS)
            """Normal Request Cycle."""

            requests = [make_request(params) for _ in range(10)]
            request_ids = [req.request_id for req in requests]

            # Add requests to the engine.
            for request in requests:
                await client.add_request_async(request)
                await asyncio.sleep(0.01)

            outputs: dict[str, list] = {req_id: [] for req_id in request_ids}
            await loop_until_done_async(client, outputs)

            for req_id in request_ids:
                assert len(outputs[req_id]) == MAX_TOKENS, (
                    f"{outputs[req_id]=}, {MAX_TOKENS=}"
                )
            """Abort Request Cycle."""

            # Add requests to the engine.
            for idx, request in enumerate(requests):
                await client.add_request_async(request)
                await asyncio.sleep(0.01)
                if idx % 2 == 0:
                    await client.abort_requests_async([request.request_id])

            outputs = {req_id: [] for req_id in request_ids}
            await loop_until_done_async(client, outputs)

            for idx, req_id in enumerate(request_ids):
                if idx % 2 == 0:
                    assert len(outputs[req_id]) < MAX_TOKENS, (
                        f"{len(outputs[req_id])=}, {MAX_TOKENS=}"
                    )
                else:
                    assert len(outputs[req_id]) == MAX_TOKENS, (
                        f"{len(outputs[req_id])=}, {MAX_TOKENS=}"
                    )
            """Utility method invocation"""

            core_client: AsyncMPClient = client

            result = await core_client.call_utility_async("echo", "testarg")
            assert result == "testarg"

            with pytest.raises(Exception) as e_info:
                await core_client.call_utility_async("echo", None, "help!")

            assert str(e_info.value) == "Call to echo method failed: help!"

            # Test that cancelling the utility call doesn't destabilize the
            # engine.
            util_task = asyncio.create_task(
                core_client.call_utility_async("echo", "testarg2", None, 0.5)
            )  # sleep for 0.5 sec
            await asyncio.sleep(0.05)
            cancelled = util_task.cancel()
            assert cancelled

            # Ensure client is still functional. The engine runs utility
            # methods in a single thread so this request won't be processed
            # until the cancelled sleeping one is complete.
            result = await asyncio.wait_for(
                core_client.call_utility_async("echo", "testarg3"), timeout=1.0
            )
            assert result == "testarg3"
        finally:
            client.shutdown()


@pytest.mark.asyncio(loop_scope="function")
async def test_engine_core_client_util_method_custom_return(
    monkeypatch: pytest.MonkeyPatch,
    subprocess_echo_dc_patch,
):
    with monkeypatch.context() as m:
        # Must set insecure serialization to allow returning custom types.
        m.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

        # Monkey-patch core engine utility function to test.
        m.setattr(EngineCore, "echo_dc", echo_dc, raising=False)

        engine_args = EngineArgs(model=MODEL_NAME, enforce_eager=True)
        vllm_config = engine_args.create_engine_config(
            usage_context=UsageContext.UNKNOWN_CONTEXT
        )
        executor_class = Executor.get_class(vllm_config)

        with set_default_torch_num_threads(1):
            client = EngineCoreClient.make_client(
                multiprocess_mode=True,
                asyncio_mode=True,
                vllm_config=vllm_config,
                executor_class=executor_class,
                collect_stats=True,
            )

        try:
            # Test utility method returning custom / non-native data type.
            core_client: AsyncMPClient = client

            result = await core_client.call_utility_async("echo_dc", "testarg2", False)
            assert isinstance(result, TestMessage) and result.message == "testarg2"
            result = await core_client.call_utility_async("echo_dc", "testarg2", True)
            assert isinstance(result, list) and all(
                isinstance(r, TestMessage) and r.message == "testarg2" for r in result
            )

            # Test returning None and list of Nones
            result = await core_client.call_utility_async("echo_dc", None, False)
            assert result is None
            result = await core_client.call_utility_async("echo_dc", None, True)
            assert isinstance(result, list) and all(r is None for r in result)

        finally:
            client.shutdown()


@pytest.mark.asyncio(loop_scope="function")
async def test_engine_core_client_util_method_custom_dict_return(
    monkeypatch: pytest.MonkeyPatch,
    subprocess_echo_dc_dict_patch,
):
    with monkeypatch.context() as m:
        # Must set insecure serialization to allow returning custom types.
        m.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

        # Monkey-patch core engine utility function to test.
        m.setattr(EngineCore, "echo_dc_dict", echo_dc_dict, raising=False)

        engine_args = EngineArgs(model=MODEL_NAME, enforce_eager=True)
        vllm_config = engine_args.create_engine_config(
            usage_context=UsageContext.UNKNOWN_CONTEXT
        )
        executor_class = Executor.get_class(vllm_config)

        with set_default_torch_num_threads(1):
            client = EngineCoreClient.make_client(
                multiprocess_mode=True,
                asyncio_mode=True,
                vllm_config=vllm_config,
                executor_class=executor_class,
                collect_stats=True,
            )

        try:
            # Test utility method returning custom / non-native data type.
            core_client: AsyncMPClient = client

            # Test single object return
            result = await core_client.call_utility_async(
                "echo_dc_dict", "testarg3", False
            )
            assert isinstance(result, TestMessage) and result.message == "testarg3"

            # Test dict return with custom value types
            result = await core_client.call_utility_async(
                "echo_dc_dict", "testarg3", True
            )
            assert isinstance(result, dict) and len(result) == 3
            for key, val in result.items():
                assert key in ["key1", "key2", "key3"]
                assert isinstance(val, TestMessage) and val.message == "testarg3"

            # Test returning dict with None values
            result = await core_client.call_utility_async("echo_dc_dict", None, True)
            assert isinstance(result, dict) and len(result) == 3
            for key, val in result.items():
                assert key in ["key1", "key2", "key3"]
                assert val is None

        finally:
            client.shutdown()


@pytest.mark.asyncio(loop_scope="function")
async def test_engine_core_client_util_method_nested_structures(
    monkeypatch: pytest.MonkeyPatch,
    subprocess_echo_dc_nested_patch,
):
    with monkeypatch.context() as m:
        # Must set insecure serialization to allow returning custom types.
        m.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

        # Monkey-patch core engine utility function to test.
        m.setattr(EngineCore, "echo_dc_nested", echo_dc_nested, raising=False)

        engine_args = EngineArgs(model=MODEL_NAME, enforce_eager=True)
        vllm_config = engine_args.create_engine_config(
            usage_context=UsageContext.UNKNOWN_CONTEXT
        )
        executor_class = Executor.get_class(vllm_config)

        with set_default_torch_num_threads(1):
            client = EngineCoreClient.make_client(
                multiprocess_mode=True,
                asyncio_mode=True,
                vllm_config=vllm_config,
                executor_class=executor_class,
                collect_stats=True,
            )

        try:
            core_client: AsyncMPClient = client

            # Test list of dicts: [{"a": val, "b": val}, {"c": val, "d": val}]
            result = await core_client.call_utility_async(
                "echo_dc_nested", "nested1", "list_of_dicts"
            )
            assert isinstance(result, list) and len(result) == 2
            for i, item in enumerate(result):
                assert isinstance(item, dict)
                if i == 0:
                    assert "a" in item and "b" in item
                    assert (
                        isinstance(item["a"], TestMessage)
                        and item["a"].message == "nested1"
                    )
                    assert (
                        isinstance(item["b"], TestMessage)
                        and item["b"].message == "nested1"
                    )
                else:
                    assert "c" in item and "d" in item
                    assert (
                        isinstance(item["c"], TestMessage)
                        and item["c"].message == "nested1"
                    )
                    assert (
                        isinstance(item["d"], TestMessage)
                        and item["d"].message == "nested1"
                    )

            # Test dict of lists: {"list1": [val, val], "list2": [val, val]}
            result = await core_client.call_utility_async(
                "echo_dc_nested", "nested2", "dict_of_lists"
            )
            assert isinstance(result, dict) and len(result) == 2
            assert "list1" in result and "list2" in result
            for lst in result.values():
                assert isinstance(lst, list) and len(lst) == 2
                for item in lst:
                    assert isinstance(item, TestMessage) and item.message == "nested2"

            # Test deeply nested: {"outer": [{"inner": [val, val]},
            # {"inner": [val]}]}
            result = await core_client.call_utility_async(
                "echo_dc_nested", "nested3", "deep_nested"
            )
            assert isinstance(result, dict) and "outer" in result
            outer_list = result["outer"]
            assert isinstance(outer_list, list) and len(outer_list) == 2

            # First dict in outer list should have "inner" with 2 items
            inner_dict1 = outer_list[0]
            assert isinstance(inner_dict1, dict) and "inner" in inner_dict1
            inner_list1 = inner_dict1["inner"]
            assert isinstance(inner_list1, list) and len(inner_list1) == 2
            for item in inner_list1:
                assert isinstance(item, TestMessage) and item.message == "nested3"

            # Second dict in outer list should have "inner" with 1 item
            inner_dict2 = outer_list[1]
            assert isinstance(inner_dict2, dict) and "inner" in inner_dict2
            inner_list2 = inner_dict2["inner"]
            assert isinstance(inner_list2, list) and len(inner_list2) == 1
            assert (
                isinstance(inner_list2[0], TestMessage)
                and inner_list2[0].message == "nested3"
            )

            # Test with None values in nested structures
            result = await core_client.call_utility_async(
                "echo_dc_nested", None, "list_of_dicts"
            )
            assert isinstance(result, list) and len(result) == 2
            for item in result:
                assert isinstance(item, dict)
                for val in item.values():
                    assert val is None

        finally:
            client.shutdown()


@pytest.mark.asyncio(loop_scope="function")
async def test_engine_core_client_future_utility_async(
    monkeypatch: pytest.MonkeyPatch,
    subprocess_future_echo_patch,
):
    """Test that a utility returning a Future completes when the future is done
    (engine uses add_done_callback).
    """
    with monkeypatch.context() as m:
        m.setattr(EngineCore, "future_echo", future_echo, raising=False)

        engine_args = EngineArgs(model=MODEL_NAME, enforce_eager=True)
        vllm_config = engine_args.create_engine_config(
            usage_context=UsageContext.UNKNOWN_CONTEXT
        )
        executor_class = Executor.get_class(vllm_config)

        with set_default_torch_num_threads(1):
            client = EngineCoreClient.make_client(
                multiprocess_mode=True,
                asyncio_mode=True,
                vllm_config=vllm_config,
                executor_class=executor_class,
                collect_stats=True,
            )

        try:
            core_client: AsyncMPClient = client

            # Completes after 2 engine steps (num_wait_loops=2)
            result = await core_client.call_utility_async(
                "future_echo", "future_result", 2
            )
            assert result == "future_result"

            # None is a valid result (num_wait_loops=0 → completes on first step)
            result = await core_client.call_utility_async("future_echo", None, 0)
            assert result is None
        finally:
            client.shutdown()


@pytest.mark.parametrize(
    "model_name,num_groups",
    [
        ("meta-llama/Llama-3.2-1B-Instruct", 1),
        ("google/gemma-3-1b-it", 7),
    ],
)
@pytest.mark.parametrize(
    "multiprocessing_mode,publisher_config",
    [(True, "tcp"), (False, "inproc")],
    indirect=["publisher_config"],
)
def test_kv_cache_events(
    multiprocessing_mode: bool,
    publisher_config,
    model_name: str,
    num_groups: int,
):
    block_size = 16
    num_blocks = 2

    engine_args = EngineArgs(
        model=model_name,
        enforce_eager=True,
        enable_prefix_caching=True,
        prefix_cache_retention_interval=None,
        block_size=block_size,
    )
    engine_args.kv_events_config = publisher_config

    vllm_config = engine_args.create_engine_config(UsageContext.UNKNOWN_CONTEXT)

    executor_class = Executor.get_class(vllm_config)
    with set_default_torch_num_threads(1):
        client = EngineCoreClient.make_client(
            multiprocess_mode=multiprocessing_mode,
            asyncio_mode=False,
            vllm_config=vllm_config,
            executor_class=executor_class,
            collect_stats=False,
        )
    endpoint = publisher_config.endpoint.replace("*", "127.0.0.1")
    subscriber = MockSubscriber(
        endpoint, topic=publisher_config.topic, decode_type=KVEventBatch
    )

    try:
        custom_tokens = list(range(num_blocks * block_size))
        sampling_params = SamplingParams(max_tokens=1)
        request = make_request(sampling_params, custom_tokens)
        client.add_request(request)

        outputs: dict[str, list] = {request.request_id: []}
        loop_until_done(client, outputs)

        result = subscriber.receive_one(timeout=1000)
        assert result is not None, "No message received"

        seq, received = result
        assert seq == 0, "Sequence number mismatch"
        assert len(received.events) == num_groups, (
            f"Expected {num_groups} BlockStored event(s), got {len(received.events)}"
        )

        for index, event in enumerate(received.events):
            assert isinstance(event, BlockStored), "We should have a BlockStored event"
            assert len(event.block_hashes) == num_blocks, (
                "We should have a BlockStored event with 2 block_hashes"
            )
            assert event.block_size == block_size, (
                "Block size should be the same as the block size"
            )
            assert event.parent_block_hash is None, "Parent block hash should be None"
            assert event.lora_id is None, "Lora id should be None"
            assert event.lora_name is None, "Lora name should be None"
            assert len(event.token_ids) == num_blocks * block_size, (
                "Token ids should be the same as the custom tokens"
            )
            assert event.token_ids == custom_tokens, (
                "Token ids should be the same as the custom tokens"
            )
            assert event.group_idx == index
    finally:
        client.shutdown()
        subscriber.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "multiprocessing_mode,publisher_config",
    [(True, "tcp")],
    indirect=["publisher_config"],
)
@multi_gpu_test(num_gpus=4)
async def test_kv_cache_events_dp(
    multiprocessing_mode: bool,
    publisher_config,
):
    block_size = 16
    num_blocks = 2
    dp_size = 2
    tp_size = 2

    engine_args = EngineArgs(
        model=MODEL_NAME,
        enforce_eager=True,
        enable_prefix_caching=True,
        data_parallel_size=dp_size,
        tensor_parallel_size=tp_size,
        block_size=block_size,
    )
    engine_args.kv_events_config = publisher_config

    vllm_config = engine_args.create_engine_config(UsageContext.UNKNOWN_CONTEXT)

    executor_class = Executor.get_class(vllm_config)
    with set_default_torch_num_threads(1):
        client = EngineCoreClient.make_client(
            multiprocess_mode=multiprocessing_mode,
            asyncio_mode=True,
            vllm_config=vllm_config,
            executor_class=executor_class,
            collect_stats=False,
        )
    await asyncio.sleep(1)

    # Build endpoints for all DP ranks
    base_endpoint = publisher_config.endpoint.replace("*", "127.0.0.1")
    endpoints = []
    for i in range(dp_size):
        offset_endpoint = ZmqEventPublisher.offset_endpoint_port(base_endpoint, i)
        endpoints.append(offset_endpoint)

    subscriber = MockSubscriber(
        endpoints, topic=publisher_config.topic, decode_type=KVEventBatch
    )

    try:
        custom_tokens = list(range(num_blocks * block_size))
        sampling_params = SamplingParams(max_tokens=1)
        all_request_ids = []

        # Create and add 25 requests
        # NOTE: attempts to force routing to both dp groups but can be flaky
        for _ in range(25):
            await asyncio.sleep(0.01)
            request = make_request(sampling_params, custom_tokens)
            await client.add_request_async(request)
            all_request_ids.append(request.request_id)

        await asyncio.sleep(0.1)

        # Initialize outputs dict for all requests
        outputs: dict[str, list] = {req_id: [] for req_id in all_request_ids}

        print("processing requests...")
        await asyncio.wait_for(
            loop_until_fully_done_async(client, outputs), timeout=20.0
        )

        # Receive from subscriber until no more messages
        print("collecting results...")
        results = []
        while True:
            result = subscriber.receive_one(timeout=1)
            print(result)
            if result is None:
                break
            results.append(result)

        # Collect all events and data_parallel_ranks from all results
        all_dp_ranks = [received.data_parallel_rank for (_, received) in results]
        unique_dps = set(all_dp_ranks)
        assert len(unique_dps) == 2, (
            f"Expected 2 unique data_parallel_ranks, got {len(unique_dps)}"
        )

    finally:
        client.shutdown()
        subscriber.close()


@pytest.mark.timeout(20)
def test_startup_failure(monkeypatch: pytest.MonkeyPatch):
    with monkeypatch.context() as m, pytest.raises(Exception) as e_info:
        # Monkey-patch to extract core process pid while it's starting.
        core_proc_pid = [None]
        cepm_ctor = CoreEngineProcManager.__init__

        def patched_cepm_ctor(self: CoreEngineProcManager, *args, **kwargs):
            cepm_ctor(self, *args, **kwargs)
            core_proc_pid[0] = self.processes[0].pid

        m.setattr(CoreEngineProcManager, "__init__", patched_cepm_ctor)

        t = time.time()
        engine_args = EngineArgs(model=MODEL_NAME)
        vllm_config = engine_args.create_engine_config(
            usage_context=UsageContext.UNKNOWN_CONTEXT
        )
        executor_class = Executor.get_class(vllm_config)
        print(f"VllmConfig creation took {time.time() - t:.2f} seconds.")

        # Start another thread to wait for engine core process to start
        # and kill it - simulate fatal uncaught process exit.

        def kill_first_child():
            while (child_pid := core_proc_pid[0]) is None:
                time.sleep(0.5)
            print(f"Killing child core process {child_pid}")
            assert isinstance(child_pid, int)
            os.kill(child_pid, signal.SIGKILL)

        Thread(target=kill_first_child, daemon=True).start()

        _core_client = EngineCoreClient.make_client(
            multiprocess_mode=True,
            asyncio_mode=True,
            vllm_config=vllm_config,
            executor_class=executor_class,
            collect_stats=True,
        )

    assert "Engine core initialization failed" in str(e_info.value)


@create_new_process_for_each_test()
def test_engine_core_proc_instantiation_cuda_empty(monkeypatch: pytest.MonkeyPatch):
    """Test that EngineCoreProc can be instantiated when CUDA_VISIBLE_DEVICES
    is empty. This ensures the engine frontend does not need access to GPUs.
    """
    from vllm.v1.engine.core import EngineCoreProc
    from vllm.v1.executor.abstract import Executor

    # Create a simple mock executor instead of a complex custom class
    mock_executor_class = MagicMock(spec=Executor)

    def create_mock_executor(vllm_config):
        mock_executor = MagicMock()

        # Only implement the methods that are actually called during init
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
        from vllm.v1.kv_cache_interface import AttentionSpec

        mock_layer = FullAttentionManager.layer_config(
            AttentionSpec(
                block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16
            )
        )

        mock_executor.get_kv_cache_layer_configs.return_value = [
            {"default": mock_layer}
        ]
        mock_executor.get_supported_kv_cache_layouts.return_value = [["LBNHC"]]
        mock_executor.determine_available_memory.return_value = [1024 * 1024 * 1024]
        mock_executor.initialize_from_config.return_value = None
        mock_executor.supports_draft_weight_updates.return_value = False

        return mock_executor

    mock_executor_class.side_effect = create_mock_executor

    with monkeypatch.context() as m:
        m.setenv(current_platform.device_control_env_var, "")  # No CUDA devices

        from vllm.v1.engine.utils import EngineZmqAddresses

        def mock_startup_handshake(
            self, handshake_socket, local_client, headless, parallel_config
        ):
            return EngineZmqAddresses(
                inputs=["tcp://127.0.0.1:5555"],
                outputs=["tcp://127.0.0.1:5556"],
                coordinator_input=None,
                coordinator_output=None,
            )

        # Background processes are not important here
        m.setattr(EngineCoreProc, "startup_handshake", mock_startup_handshake)

        vllm_config = EngineArgs(
            model="deepseek-ai/DeepSeek-V2-Lite"
        ).create_engine_config()
        engine_core_proc = EngineCoreProc(
            vllm_config=vllm_config,
            local_client=True,
            handshake_address="tcp://127.0.0.1:12345",
            executor_class=mock_executor_class,
            collect_stats=False,
            engine_index=0,
        )

        engine_core_proc.shutdown()


def _ready_response_with_weight_transfer(weight_transfer_config):
    """Build a ready response against a mock executor."""
    from vllm.v1.engine.core import EngineCoreProc

    executor = MagicMock()
    executor.supports_draft_weight_updates.return_value = True

    proc = MagicMock()
    proc.model_executor = executor
    proc.vllm_config = MagicMock()
    proc.vllm_config.weight_transfer_config = weight_transfer_config
    proc.vllm_config.lora_config = None
    proc.vllm_config.model_config.enable_sleep_mode = False
    proc.scheduler = MagicMock()

    response = EngineCoreProc._make_ready_response(proc)
    return response, executor


def test_ready_response_skips_draft_rpc_without_weight_transfer():
    """No weight-transfer config: the executor must not be consulted."""
    response, executor = _ready_response_with_weight_transfer(None)

    executor.supports_draft_weight_updates.assert_not_called()
    assert response.supports_draft_weight_updates is False


def test_ready_response_queries_executor_with_weight_transfer():
    """Weight transfer configured: the executor is still consulted."""
    weight_transfer_config = MagicMock()
    weight_transfer_config.backend = "nixl"

    response, executor = _ready_response_with_weight_transfer(weight_transfer_config)

    executor.supports_draft_weight_updates.assert_called_once()
    assert response.supports_draft_weight_updates is True


def test_apply_ready_response_retains_kv_event_sources():
    """Each engine's resolved publisher config is kept by DP rank; engines
    without KV events contribute nothing."""
    import msgspec

    from vllm.config.kv_events import KVEventsConfig

    client = object.__new__(MPClient)
    client._effective_attention_block_sizes = set()
    client._kv_event_sources = {}
    client.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=16, num_gpu_blocks=0),
        model_config=SimpleNamespace(max_model_len=8192),
        parallel_config=SimpleNamespace(_coord_store_port=0),
    )

    def ready(rank: int, config: KVEventsConfig | None) -> bytes:
        return msgspec.msgpack.encode(
            EngineCoreReadyResponse(
                max_model_len=8192,
                num_gpu_blocks=100,
                block_size=16,
                dp_stats_address=None,
                dtype="bfloat16",
                vllm_version="test",
                world_size=2,
                data_parallel_size=2,
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                decode_context_parallel_size=1,
                data_parallel_rank=rank,
                max_num_seqs=256,
                max_num_batched_tokens=8192,
                instance_id="test-instance",
                supports_lora=False,
                max_loras=0,
                kv_events_config=config,
            )
        )

    rank1 = KVEventsConfig(
        enable_kv_cache_events=True, publisher="zmq", endpoint="tcp://10.0.0.2:41233"
    )
    client._apply_ready_response(ready(1, rank1))
    client._apply_ready_response(ready(0, None))
    assert client.get_kv_event_sources() == {1: rank1}

    # A rank that comes back (elastic re-add) reports its new port.
    rank1_again = KVEventsConfig(
        enable_kv_cache_events=True, publisher="zmq", endpoint="tcp://10.0.0.2:47001"
    )
    client._apply_ready_response(ready(1, rank1_again))
    assert client.get_kv_event_sources() == {1: rank1_again}
