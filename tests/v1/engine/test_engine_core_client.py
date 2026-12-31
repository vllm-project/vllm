# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import inspect
import multiprocessing
import os
import signal
import sys
import time
import uuid
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache, partial
from queue import Queue
from threading import Barrier, Thread
from typing import Any
from unittest.mock import MagicMock

import msgspec
import pytest
import torch
import zmq.asyncio
from transformers import AutoTokenizer, OPTConfig

from tests.utils import multi_gpu_test
from vllm import SamplingParams
from vllm.config import ModelConfig, ParallelConfig, VllmConfig
from vllm.config.parallel import DataParallelLBMode
from vllm.distributed.kv_events import BlockStored, KVEventBatch, ZmqEventPublisher
from vllm.engine.arg_utils import EngineArgs
from vllm.exceptions import VLLMValidationError
from vllm.multimodal.cache import MultiModalCacheMissError
from vllm.platforms import current_platform
from vllm.pooling_params import LateInteractionParams, PoolingParams
from vllm.usage.usage_lib import UsageContext
from vllm.utils.network_utils import get_open_zmq_inproc_path
from vllm.utils.torch_utils import set_default_torch_num_threads
from vllm.v1.engine import (
    EngineCoreOutputs,
    EngineCoreReadyResponse,
    EngineCoreRequest,
    EngineCoreRequestType,
    FinishReason,
    KVCacheGroupMetadata,
    UtilityOutput,
    UtilityResult,
)
from vllm.v1.engine.core import EngineCore, EngineCoreProc, EngineShutdownState
from vllm.v1.engine.core_client import (
    AsyncMPClient,
    DPLBAsyncMPClient,
    EngineCoreClient,
    SyncMPClient,
)
from vllm.v1.engine.dplb_prefill_stats import PrefillRequest, PrefillStatsPublisher
from vllm.v1.engine.dplb_prefill_tokens import SharedPrefillTokenState
from vllm.v1.engine.utils import CoreEngineProcManager
from vllm.v1.executor.abstract import Executor
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT
from vllm.v1.pool.late_interaction import (
    LATE_INTERACTION_MODE_CACHE_QUERY,
    LATE_INTERACTION_MODE_SCORE_DOC,
)
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

from ...distributed.conftest import MockSubscriber
from ...utils import create_new_process_for_each_test

requires_accelerator = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="Engine integration tests require CUDA-alike or XPU platforms",
)

MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"
PROMPT = "Hello my name is Robert and I love quantization kernels"
TEST_MODULE = "tests.v1.engine.test_engine_core_client"

_REQUEST_COUNTER = 0


@cache
def _prompt_tokens() -> list[int]:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    assert tokenizer is not None
    return tokenizer(PROMPT).input_ids


def make_request(
    params: SamplingParams, prompt_tokens_ids: list[int] | None = None
) -> EngineCoreRequest:
    if not prompt_tokens_ids:
        prompt_tokens_ids = _prompt_tokens()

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


@pytest.fixture
def make_client(request, tmp_path, monkeypatch):
    """Connect a real client to local DEALER peers without starting engines."""
    # Inproc DEALER and ROUTER sockets must use the same real ZMQ context.
    context = zmq.Context()
    request.addfinalizer(lambda: context.destroy(linger=0))
    ctx = zmq.asyncio.Context(context)

    def create(
        num_engines: int = 3,
        client_count: int = 1,
        lb_mode: DataParallelLBMode = "req_count",
        shared_state: SharedPrefillTokenState | None = None,
        *,
        ready: bytes = b"",
        client_index: int = 0,
        peers: list[zmq.asyncio.Socket] | None = None,
    ) -> AsyncMPClient:
        from vllm.v1.engine import core_client

        config = VllmConfig(
            parallel_config=ParallelConfig(
                distributed_executor_backend="mp",
                data_parallel_size=num_engines,
                data_parallel_lb_mode=lb_mode,
                _data_parallel_master_port_list=[12345],
            ),
        )
        if ready:
            OPTConfig(architectures=["OPTForCausalLM"]).save_pretrained(tmp_path)
            config.model_config = ModelConfig(
                model=str(tmp_path), skip_tokenizer_init=True
            )

        addresses: dict[str, Any] = {
            "input_address": get_open_zmq_inproc_path(),
            "output_address": get_open_zmq_inproc_path(),
            "stats_update_address": get_open_zmq_inproc_path(),
        }
        if shared_state is not None:
            addresses[SharedPrefillTokenState.CONFIG_KEY] = shared_state

        for rank in range(num_engines):
            peer = ctx.socket(zmq.DEALER)
            peer.linger = 0
            request.addfinalizer(peer.close)
            peer.identity = rank.to_bytes(2, "little")
            peer.connect(addresses["input_address"])
            zmq.Socket.shadow(peer).send(ready)
            if peers is not None:
                peers.append(peer)

        # Leave pyzmq's zero-copy garbage collector its own context.
        with monkeypatch.context() as patch:
            patch.setattr(zmq, "Context", lambda **kwargs: context)
            client = core_client.EngineCoreClient.make_async_mp_client(
                config, Executor, False, addresses, client_count, client_index
            )
        request.addfinalizer(client.shutdown)
        return client

    return create


# The launcher aborts startup if an engine exits, so engine startup has no
# deadline unless VLLM_ENGINE_READY_TIMEOUT_S is set.
@pytest.mark.parametrize(
    ("timeout_value", "expected_poll_timeout"), [(654, 654_000), (None, None)]
)
def test_mp_client_uses_env_timeout(
    monkeypatch: pytest.MonkeyPatch, make_client, timeout_value, expected_poll_timeout
):
    import vllm.envs as envs_mod

    if timeout_value is None:
        monkeypatch.delenv("VLLM_ENGINE_READY_TIMEOUT_S", raising=False)
    else:
        monkeypatch.setenv("VLLM_ENGINE_READY_TIMEOUT_S", str(timeout_value))
    envs_mod.disable_envs_cache()
    # Re-import with the test timeout without replacing existing client classes.
    monkeypatch.delitem(sys.modules, "vllm.v1.engine.core_client")
    monkeypatch.delattr("vllm.v1.engine.core_client")

    poll_timeouts: list[int | None] = []
    poll = zmq.Socket.poll

    def record_poll(socket, timeout):
        poll_timeouts.append(timeout)
        return poll(socket, timeout)

    monkeypatch.setattr(zmq.Socket, "poll", record_poll)
    make_client(num_engines=1)
    assert poll_timeouts == [expected_poll_timeout]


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


@pytest.mark.asyncio
async def test_dplb_weight_checksums_gather_every_engine(make_client):
    """call_utility_async on a DPLB client would keep only the first engine."""
    peers = []
    client = make_client(num_engines=2, peers=peers)
    with client.ctx.socket(zmq.PUSH) as output:
        output.connect(client.output_address)
        task = asyncio.create_task(client.compute_weight_checksums_async("both"))
        for rank, peer in enumerate(peers):
            kind, payload = await asyncio.wait_for(peer.recv_multipart(), timeout=5)
            assert kind == EngineCoreRequestType.UTILITY.value
            _, call_id, method, args = msgspec.msgpack.decode(payload)
            assert (method, args) == ("compute_weight_checksums", ["both"])
            result = [{f"dp{rank}:tp{tp}:w": "x"} for tp in (0, 1)]
            reply = UtilityOutput(call_id, result=UtilityResult(result))
            await output.send_multipart(
                client.encoder.encode(EngineCoreOutputs(utility_output=reply))
            )
        workers = await asyncio.wait_for(task, timeout=5)
    assert [key for worker in workers for key in worker] == [
        "dp0:tp0:w",
        "dp0:tp1:w",
        "dp1:tp0:w",
        "dp1:tp1:w",
    ]


def test_dplb_collective_rpc_gathers_every_engine(make_client):
    client = make_client(num_engines=2)

    async def call_utility(method, *args, engine):
        assert (method, args) == (
            "collective_rpc",
            ("weight_checker_conflict", None, ("both", True), None),
        )
        return [None] if engine == client.core_engines[0] else ["conflict"]

    client._call_utility_async = call_utility  # type: ignore[method-assign]
    results = asyncio.run(
        client.collective_rpc_async("weight_checker_conflict", args=("both", True))
    )
    assert results == [None, "conflict"]


@pytest.mark.parametrize("mode", ["req_count", "prefill_tokens"])
def test_dplb_late_interaction_sticky_routing(make_client, mode):
    client = make_client(lb_mode=mode)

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


def test_dplb_non_late_interaction_still_uses_lb(make_client):
    client = make_client()
    client.lb_engines = [[2, 1, 0.0], [0, 0, 0.0], [1, 0, 0.0]]

    request = make_request(SamplingParams(max_tokens=1), [1])
    chosen_engine = client.get_core_engine_for_request(request)

    assert chosen_engine == client.core_engines[1]
    assert client.lb_engines[1][0] == 1


def test_dplb_in_flight_request_stays_on_same_engine(make_client):
    client = make_client()
    request = make_request(SamplingParams(max_tokens=1), [1])
    request.data_parallel_rank = 2
    engine = client.get_core_engine_for_request(request)
    request.data_parallel_rank = None

    chosen_engine = client.get_core_engine_for_request(request)

    assert chosen_engine == engine
    assert client.engine_inflight[engine] == 1


def test_dplb_burst_round_robins_despite_snapshot_rebinds(make_client):
    """A stats snapshot rebind wipes the optimistic lb_engines increments;
    the exact in-flight floor must keep a burst spreading round-robin."""
    client = make_client(num_engines=4)
    assert type(client) is DPLBAsyncMPClient
    assert client.lb_engines == [[0, 0, 0.0] for _ in range(4)]

    for _ in range(4):
        client.get_core_engine_for_request(
            make_request(SamplingParams(max_tokens=1), [1])
        )
    # Coordinator snapshot arrives, not yet reflecting the 4 routed requests.
    client.lb_engines = [[0, 0, 0.0] for _ in range(4)]
    for _ in range(4):
        client.get_core_engine_for_request(
            make_request(SamplingParams(max_tokens=1), [1])
        )

    assert sorted(client.engine_inflight.values()) == [2, 2, 2, 2]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["req_count", "prefill_tokens"])
async def test_dplb_scale_down_routes_after_stale_stats_snapshot(make_client, mode):
    """A coordinator snapshot during scale-down must only route to survivors."""
    peers = []
    client = make_client(num_engines=4, lb_mode=mode, peers=peers)

    with client.ctx.socket(zmq.XPUB) as coordinator:
        coordinator.bind(client.stats_update_address)
        # Wait for subscription so the snapshot cannot be dropped.
        await asyncio.wait_for(coordinator.recv(), timeout=5)
        scale_task = asyncio.create_task(client._commit_scale_down_elastic_ep(2))
        try:
            # Withhold the engine response to pause scale-down mid-flight.
            _, payload = await asyncio.wait_for(peers[0].recv_multipart(), timeout=5)
            assert msgspec.msgpack.decode(payload)[2] == "pause_scheduler"

            # The coordinator still knows about all four engines while the
            # client has already stopped routing to the two removed engines.
            counts = [[0, 0, 0.0], [0, 0, 0.0], [1, 0, 0.0], [1, 0, 0.0]]
            if mode == "prefill_tokens":
                counts = [row + [0, 0, 0] for row in counts]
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
            scale_task.cancel()
            await asyncio.gather(scale_task, return_exceptions=True)


def test_dplb_snapshot_backpressure_overrides_inflight(make_client):
    """An engine reported heavily loaded by the coordinator is avoided even
    when this client has routed nothing to it."""
    client = make_client(num_engines=2)
    client.lb_engines = [[5, 10, 0.0], [0, 0, 0.0]]

    chosen = client.get_core_engine_for_request(
        make_request(SamplingParams(max_tokens=1), [1])
    )

    assert chosen == client.core_engines[1]


def test_dplb_kv_pressure_amplifies_waiting_penalty(make_client):
    """A waiting queue on a KV-bound engine (slow drain) is penalized, while
    the same queue with low KV usage is not (e.g. transient burst)."""
    client = make_client(num_engines=2)
    # Engine 0 has a smaller total but is KV-bound with a queue.
    client.lb_engines = [[5, 10, 1.0], [0, 20, 0.2]]

    chosen = client.get_core_engine_for_request(
        make_request(SamplingParams(max_tokens=1), [1])
    )
    assert chosen == client.core_engines[1]

    # Same counts without KV pressure: the smaller total wins.
    client = make_client(num_engines=2)
    client.lb_engines = [[5, 10, 0.2], [0, 20, 0.2]]

    chosen = client.get_core_engine_for_request(
        make_request(SamplingParams(max_tokens=1), [1])
    )
    assert chosen == client.core_engines[0]


def test_dplb_finished_requests_release_inflight(make_client):
    client = make_client(num_engines=2)

    req = make_request(SamplingParams(max_tokens=1), [1])
    engine = client.get_core_engine_for_request(req)
    assert client.engine_inflight[engine] == 1

    outputs = EngineCoreOutputs(finished_requests={req.request_id})
    asyncio.run(type(client).process_engine_outputs(client, outputs))

    assert client.engine_inflight[engine] == 0
    assert req.request_id not in client.reqs_in_flight


@pytest.mark.parametrize(
    "lb_mode,counts,expected_idx",
    [
        ("req_count", [[0, 1, 0.1], [0, 3, 0.1]], 0),
        ("prefill_tokens", [[0, 1, 0.1, 64_000, 0, 0], [0, 3, 0.1, 4_000, 0, 0]], 1),
        ("prefill_tokens", [[2, 1, 1.0, 10_000, 0, 0], [0, 1, 0.2, 20_000, 0, 0]], 1),
        ("prefill_tokens", [[0, 10, 0.2, 0, 0, 0], [0, 2, 0.2, 0, 0, 0]], 1),
    ],
    ids=["req_count", "uncomputed_tokens", "kv_pressure", "zero_backlog_tiebreak"],
)
def test_dplb_prefill_tokens_routing_scores(make_client, lb_mode, counts, expected_idx):
    client = make_client(num_engines=2, lb_mode=lb_mode)
    client.lb_engines = counts
    req = make_request(SamplingParams(max_tokens=1), prompt_tokens_ids=[1] * 2_000)
    assert client.get_core_engine_for_request(req) == client.core_engines[expected_idx]


def test_dplb_prefill_tokens_multi_client_rebind_and_release(make_client):
    client = make_client(num_engines=2, client_count=8, lb_mode="prefill_tokens")
    long_req = make_request(
        SamplingParams(max_tokens=1), prompt_tokens_ids=[1] * 64_000
    )
    short_a = make_request(SamplingParams(max_tokens=1), prompt_tokens_ids=[2] * 4_000)
    short_b = make_request(SamplingParams(max_tokens=1), prompt_tokens_ids=[3] * 4_000)

    client.lb_engines = [[0, 1, 0.1, 16_000, 0, 0], [0, 0, 0.0, 0, 0, 0]]
    assert client.get_core_engine_for_request(long_req) == client.core_engines[1]
    # Rebound snapshot shows another client's running request on rank 1 (0
    # backlog); our unreflected 64K prompt must still steer short_a to rank 0.
    client.lb_engines = [[0, 1, 0.1, 16_000, 0, 0], [0, 1, 0.1, 0, 0, 0]]
    assert client.get_core_engine_for_request(short_a) == client.core_engines[0]

    outputs = EngineCoreOutputs(finished_requests={long_req.request_id})
    asyncio.run(type(client).process_engine_outputs(client, outputs))
    client.lb_engines = [[0, 0, 0.0, 0, 0, 0], [0, 0, 0.0, 0, 0, 0]]
    assert client.get_core_engine_for_request(short_b) == client.core_engines[1]


def test_dplb_prefill_tokens_no_shm_unique_minimum(make_client):
    """Opposite scan starts only break ties, so both clients pick rank 0."""
    for index in range(2):
        client = make_client(2, 2, "prefill_tokens", client_index=index)
        client.lb_engines = [[0, 0, 0.0, 0, 0, 0], [0, 1, 0.1, 64, 0, 0]]
        req = make_request(SamplingParams(max_tokens=1), [1])
        assert client.get_core_engine_for_request(req) == client.core_engines[0]


def test_dplb_prefill_tokens_shm_conservation(make_client):
    num_engines = 8
    shared = SharedPrefillTokenState.create(
        multiprocessing.get_context("spawn"), num_engines
    )
    clients = [make_client(num_engines, 8, "prefill_tokens", shared) for _ in range(8)]
    counters = shared.counters
    barrier = Barrier(len(clients), timeout=5)

    def dispatch(client, req):
        # Each client receives its own stale snapshot before every burst.
        client.lb_engines = [[0, 0, 0.0, 0, 0, 0] for _ in range(num_engines)]
        barrier.wait()
        engine = client.get_core_engine_for_request(req)
        assert all(row == [0, 0, 0.0, 0, 0, 0] for row in client.lb_engines)
        return client.core_engines.index(engine)

    with ThreadPoolExecutor(max_workers=len(clients)) as pool:
        for burst in (1, 2):
            requests = [
                make_request(SamplingParams(max_tokens=1), [1] * 65_536)
                for _ in clients
            ]
            picks = pool.map(dispatch, clients, requests)
            assert sorted(picks) == list(range(num_engines))
            assert counters[:num_engines] == [burst * 65_536] * num_engines
            assert counters[num_engines : 2 * num_engines] == [burst] * num_engines

    # Only rank 1 reports both admissions, with 32K tokens still to prefill.
    snap = [[0, 0, 0.0, 0, 0, 0] for _ in range(num_engines)]
    snap[1] = [0, 1, 0.1, 32_768, 2, 131_072]
    clients[3].lb_engines = snap
    short = make_request(SamplingParams(max_tokens=1), [1] * 4_096)
    assert clients[3].get_core_engine_for_request(short) == clients[3].core_engines[1]
    assert counters[1] == 131_072 + 4_096

    pinned = make_request(SamplingParams(max_tokens=1), [1] * 8_192)
    pinned.data_parallel_rank = 2
    assert clients[2].get_core_engine_for_request(pinned) == clients[2].core_engines[2]
    assert counters[2] == 131_072 + 8_192


def test_dplb_prefill_tokens_resize_preserves_survivors(make_client):
    shared = SharedPrefillTokenState.create(multiprocessing.get_context("spawn"), 3)
    client = make_client(3, 2, "prefill_tokens", shared)
    # The new rank is ready, but the coordinator still reports the old size.
    client.lb_engines = [[0, 0, 0.0, 0, 0, 0]]
    for rank in (0, 2):
        req = make_request(SamplingParams(max_tokens=1), [1, 2])
        req.data_parallel_rank = rank
        assert client.get_core_engine_for_request(req) == client.core_engines[rank]
    assert shared.counters[:6] == [2, 0, 2, 1, 0, 1]
    shared.reset_removed(2)
    assert shared.counters[:6] == [2, 0, 0, 1, 0, 0]
    # A stale admission total from before the reset cannot recreate a charge.
    stale = [[1, 0, 0.0, 10, 0, 0]] * 2 + [[0, 0, 0.0, 0, 1, 2]]
    assert shared.reserve(stale, 7, None) == 2
    shared.rollback(2, 7)
    with pytest.raises(ValueError, match="exceeds shared prefill capacity"):
        shared.reserve([[0, 0, 0.0, 0, 0, 0]] * 4, 1, 3)
    assert shared.counters[:6] == [2, 0, 0, 1, 0, 0]


class _RoutingCore(EngineCoreProc):
    """Exercise ADD/rejection handlers without workers or IO threads."""

    def __init__(self, prefill: bool = True):
        from tests.config_utils import create_test_model_config
        from tests.v1.core.utils import create_scheduler
        from vllm.v1.core.sched.scheduler import Scheduler

        self.scheduler = create_scheduler(
            model=create_test_model_config().model,
            skip_tokenizer_init=True,
            scheduler_cls=partial(Scheduler, include_finished_set=True),
        )
        self.vllm_config = self.scheduler.vllm_config
        self.output_queue = Queue()
        self.engine_index = 0
        self.shutdown_state = EngineShutdownState.RUNNING
        self.reject_new_requests = False
        self.mm_receiver_cache = self.prefix_hash_config = self.request_block_hasher = (
            None
        )
        if prefill:
            PrefillStatsPublisher.bind(self)

    def admissions(self) -> tuple[int, int]:
        self._maybe_publish_request_counts()
        stats = self.output_queue.get_nowait()[1].scheduler_stats
        return stats.admitted_requests, stats.admitted_tokens

    def reject(self, req: EngineCoreRequest, reason: str):
        if reason == "mm":
            self._handle_mm_cache_miss(req, MultiModalCacheMissError(["missing"]))
        elif reason == "validation":
            self._handle_request_validation_error(req, VLLMValidationError("bad"))
        elif reason == "preproc":
            self._handle_request_preproc_error(req)
        else:
            self.reject_new_requests = True
            if reason == "shutdown":
                self.shutdown_state = EngineShutdownState.SHUTTING_DOWN
            self._handle_client_request(
                EngineCoreRequestType.ADD, self.preprocess_add_request(req)
            )
        error = self.output_queue.get_nowait()[1]
        assert error.outputs[0].finish_reason == FinishReason.ERROR
        return MsgpackEncoder().encode(error)


async def _dispatch(client, peer, req):
    await client.add_request_async(req)
    kind, *frames = await asyncio.wait_for(peer.recv_multipart(), 5)
    assert kind == EngineCoreRequestType.ADD.value
    return MsgpackDecoder(PrefillRequest).decode(frames)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_shm", [False, True], ids=["local", "shm"])
@pytest.mark.parametrize(
    "reason", ["mm", "validation", "preproc", "paused", "shutdown", "kv"]
)
async def test_dplb_rejected_dispatch_retry(make_client, use_shm, reason):
    shared = (
        SharedPrefillTokenState.create(multiprocessing.get_context("spawn"), 2)
        if use_shm
        else None
    )
    peers = []
    client = make_client(2, 2, "prefill_tokens", shared, peers=peers)
    core = _RoutingCore()
    params = SamplingParams(max_tokens=1)
    if reason == "kv":
        params.extra_args = {"kv_transfer_params": {"do_remote_prefill": True}}
    req = make_request(params, [1] * 131_072)
    req.data_parallel_rank = 0
    reply = core.reject(await _dispatch(client, peers[0], req), reason)
    with client.ctx.socket(zmq.PUSH) as out:
        out.connect(client.output_address)
        await out.send_multipart(reply)
        assert (
            await asyncio.wait_for(client.get_output_async(), 5)
        ).finished_requests == {req.request_id}
    admitted = int(reason == "kv")
    assert not client.reqs_in_flight
    if shared:
        assert shared.counters[:4] == [131_072 * admitted, 0, admitted, 0]
    else:
        assert client.local.score(peers[0].identity, client.lb_engines[0]) == (0, 0)

    # Retry before any new coordinator snapshot; rank 0 returns to its original score.
    if not admitted:
        req.data_parallel_rank = None
        client.lb_engines[1][3] = 1
    retry = await _dispatch(client, peers[0], req)
    handle = type(client).process_engine_outputs
    if admitted:
        sched = core.scheduler
        await handle(
            client,
            sched.update_from_output(sched.schedule(), EMPTY_MODEL_RUNNER_OUTPUT)[0],
        )
    # A duplicate rejection must not double-rollback or clear the retry.
    await handle(client, client.decoder.decode(reply))
    assert client.engine_inflight[peers[0].identity] == 1
    if shared:
        assert shared.counters[:4] == [131_072 * (1 + admitted), 0, 1 + admitted, 0]
    core.reject_new_requests = False
    core.shutdown_state = EngineShutdownState.RUNNING
    core._handle_client_request(
        EngineCoreRequestType.ADD, core.preprocess_add_request(retry)
    )
    assert core.admissions() == (1 + admitted, 131_072 * (1 + admitted))


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["mm", "validation", "preproc"])
@pytest.mark.parametrize("first", ["queued", "admitted", "rejected", "final"])
async def test_dplb_streaming_rejection(make_client, first, reason):
    shared = SharedPrefillTokenState.create(multiprocessing.get_context("spawn"), 2)
    peers = []
    client = make_client(2, 2, "prefill_tokens", shared, peers=peers)
    core = _RoutingCore()
    req = make_request(SamplingParams(max_tokens=1), [1] * 10)
    req.resumable = True
    one = await _dispatch(client, peers[0], req)
    req.prompt_token_ids, req.resumable = [2], first != "final"
    two = await _dispatch(client, peers[0], req)
    if first == "rejected":
        await type(client).process_engine_outputs(
            client, client.decoder.decode(core.reject(one, reason))
        )
        core._handle_client_request(
            EngineCoreRequestType.ADD, core.preprocess_add_request(two)
        )
        assert not core.scheduler.has_request(req.request_id)
        assert shared.counters[:4] == [0, 0, 0, 0]
        return

    add = core.preprocess_add_request(one)
    if first != "queued":
        core._handle_client_request(EngineCoreRequestType.ADD, add)
    await type(client).process_engine_outputs(
        client, client.decoder.decode(core.reject(two, reason))
    )
    assert shared.counters[:4] == [10, 0, 1, 0]
    assert client.reqs_in_flight[req.request_id] == peers[0].identity
    if first == "final":
        kind, payload = await asyncio.wait_for(peers[0].recv_multipart(), 5)
        assert (kind, msgspec.msgpack.decode(payload)) == (
            EngineCoreRequestType.ABORT.value,
            [req.request_id],
        )
    if first == "queued":
        core.abort_requests([req.request_id])
        core._handle_client_request(EngineCoreRequestType.ADD, add)
    core._handle_client_request(EngineCoreRequestType.ABORT, [req.request_id])
    assert core.admissions() == (1, 10)
    sched = core.scheduler
    await type(client).process_engine_outputs(
        client, sched.update_from_output(sched.schedule(), EMPTY_MODEL_RUNNER_OUTPUT)[0]
    )
    assert not client.reqs_in_flight and shared.counters[:4] == [10, 0, 1, 0]


def test_dplb_req_count_rejection_wire_format():
    core = _RoutingCore(prefill=False)
    req = make_request(SamplingParams(max_tokens=1), [1])
    reply = core.reject(req, "mm")
    assert len(msgspec.msgpack.decode(reply[0])) == len(
        EngineCoreOutputs.__struct_fields__
    )
    out = MsgpackDecoder(EngineCoreOutputs).decode(reply)
    assert out.finished_requests == {req.request_id}
    assert out.outputs[0].mm_cache_miss_hashes == ["missing"]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_shm", [False, True], ids=["local", "shm"])
@pytest.mark.parametrize("chunk", ["first", "continuation", "final"])
async def test_dplb_failed_send_preserves_prior_load(make_client, use_shm, chunk):
    shared = (
        SharedPrefillTokenState.create(multiprocessing.get_context("spawn"), 2)
        if use_shm
        else None
    )
    client = make_client(2, 2, "prefill_tokens", shared)
    client.lb_engines[1] = [0, 1, 0.0, 50, 0, 0]
    req = make_request(SamplingParams(max_tokens=1), [1] * 100)
    req.resumable = True
    if chunk != "first":
        await client.add_request_async(req)
        req.prompt_token_ids = [2] * 20
        req.resumable = chunk != "final"

    prior = [row.copy() for row in client.lb_engines]
    reserved = shared.counters[:4] if shared else None
    client.input_socket.close(linger=0)
    with pytest.raises(zmq.ZMQError):
        await client.add_request_async(req)
    assert client.lb_engines == prior
    if shared:
        assert shared.counters[:4] == reserved
    assert client.reqs_in_flight == (
        {} if chunk == "first" else {req.request_id: client.core_engines[0]}
    )
    assert client.engine_inflight == Counter(client.reqs_in_flight.values())
    assert client.streaming_reqs == set(client.reqs_in_flight)
    # Rank 1's 50 tokens win only if rank 0 still owes the original 100.
    next_req = make_request(SamplingParams(max_tokens=1), [1])
    expected = 0 if chunk == "first" else 1
    assert client.get_core_engine_for_request(next_req) == client.core_engines[expected]


@pytest.mark.asyncio
@pytest.mark.parametrize("final_sent", [False, True])
async def test_dplb_streaming_session_abort_goes_to_all_engines(
    make_client, final_sent
):
    """A streaming-input chunk in flight when its session finished may
    re-create it on any engine, so an open session's abort reaches every
    engine. Other aborts go only to the routed engine."""
    peers = []
    client = make_client(num_engines=3, peers=peers)
    chunk = make_request(SamplingParams(max_tokens=1), [1])
    chunk.resumable = True
    client.get_core_engine_for_request(chunk)
    if final_sent:
        chunk.resumable = False
        client.get_core_engine_for_request(chunk)
    # The engine finished the session, dropping its routing entry.
    outputs = EngineCoreOutputs(finished_requests={chunk.request_id})
    await type(client).process_engine_outputs(client, outputs)

    # One live request per rank guarantees an observable reply on every socket.
    live_ids = []
    for rank in range(len(peers)):
        live = _make_pooling_request(f"live-{rank}")
        live.data_parallel_rank = rank
        client.get_core_engine_for_request(live)
        live_ids.append(live.request_id)

    await client.abort_requests_async([chunk.request_id, *live_ids])
    for rank, peer in enumerate(peers):
        kind, payload = await asyncio.wait_for(peer.recv_multipart(), timeout=5)
        assert kind == EngineCoreRequestType.ABORT.value
        expected = [] if final_sent else [chunk.request_id]
        assert msgspec.msgpack.decode(payload) == [*expected, live_ids[rank]]
    assert not client.streaming_reqs


@pytest.mark.parametrize(
    ("effective_size", "other_size"),
    [(None, None), (4224, 4224), (4224, 1056), (4224, None)],
)
def test_apply_ready_response_syncs_engine_metadata(
    make_client, effective_size, other_size
):
    groups = [
        KVCacheGroupMetadata(group_idx=0, kind="full_attention", block_size=4224),
        KVCacheGroupMetadata(
            group_idx=1, kind="sliding_window", block_size=1056, sliding_window=4096
        ),
    ]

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
            kv_cache_groups=groups,
        )
    )
    fields = msgspec.msgpack.decode(payload)
    if effective_size is None:
        del fields["effective_attention_block_size"]
    else:
        fields["effective_attention_block_size"] = effective_size
    client = make_client(num_engines=1, ready=msgspec.msgpack.encode(fields))
    assert client.vllm_config.cache_config.block_size == 1056
    assert client.get_kv_cache_group_metadata() == groups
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

    # DP engines must agree on the group layout.
    fields["kv_cache_groups"] = fields["kv_cache_groups"][:1]
    with pytest.raises(AssertionError, match="different KV cache groups"):
        client._apply_ready_response(msgspec.msgpack.encode(fields))


def test_apply_ready_response_syncs_mamba_block_size(make_client):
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
    client = make_client(num_engines=1, ready=payload)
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

    __test__ = False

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
@requires_accelerator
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
@requires_accelerator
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
@requires_accelerator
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
@requires_accelerator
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
@requires_accelerator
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
@requires_accelerator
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
@requires_accelerator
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
@requires_accelerator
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
@requires_accelerator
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
@requires_accelerator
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
        mock_executor.supported_tasks = ("generate",)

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


def test_apply_ready_response_retains_kv_event_sources(make_client):
    """Each engine's resolved publisher config is kept by DP rank; engines
    without KV events contribute nothing."""
    from vllm.config.kv_events import KVEventsConfig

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
    client = make_client(num_engines=1, ready=ready(1, rank1))
    client._apply_ready_response(ready(0, None))
    assert client.get_kv_event_sources() == {1: rank1}

    # A rank that comes back (elastic re-add) reports its new port.
    rank1_again = KVEventsConfig(
        enable_kv_cache_events=True, publisher="zmq", endpoint="tcp://10.0.0.2:47001"
    )
    client._apply_ready_response(ready(1, rank1_again))
    assert client.get_kv_event_sources() == {1: rank1_again}
