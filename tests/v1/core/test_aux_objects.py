# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import queue
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
import pytest
import regex as re
import torch
from safetensors.numpy import save

from tests.config_utils import create_test_model_config, create_test_vllm_config
from tests.distributed.aux_output_connector.utils import fake_store, wait_for_writer
from tests.v1.core.test_async_scheduler import PipelinedEngine
from tests.v1.core.utils import (
    EOS_TOKEN_ID,
    create_scheduler,
    mock_kv,
)
from tests.v1.kv_connector.unit.utils import MockKVConfig
from vllm.config import AuxOutputConfig, CacheConfig, KVTransferConfig, ParallelConfig
from vllm.distributed.aux_output_connector import worker as aux_worker
from vllm.distributed.aux_output_connector.connector import (
    AuxOutputConnectorMetadata,
    InlineAuxOutputSchedulerConnector,
    ObjectAuxOutputSchedulerConnector,
    create_aux_output_scheduler_connector,
    send_listed_abort_outputs,
)
from vllm.distributed.aux_output_connector.object_store import (
    AuxObjectWriter,
    aux_object_cache_salt,
    aux_salt_dir,
    aux_salt_prefix,
    client_cache_salt,
    read_aux_rows,
    read_aux_tensors,
    verify_aux_rows,
)
from vllm.distributed.aux_output_connector.params import (
    aux_output_window,
    prepare_object_request,
)
from vllm.distributed.aux_output_connector.routed_experts import RoutedExpertsBuffer
from vllm.distributed.aux_output_connector.store import BlockObjectStore
from vllm.distributed.aux_output_connector.worker import (
    InlineAuxOutputWorkerConnector,
    ObjectAuxOutputWorkerConnector,
    PendingAuxOutput,
    _ObjectRun,
)
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.engine import (
    CheckpointState,
    EngineCoreRequest,
    FinishReason,
    PrefixHashConfig,
)
from vllm.v1.engine.core import EngineCore, EngineCoreProc
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from vllm.v1.worker.worker_base import WorkerBase

pytestmark = pytest.mark.cpu_test

_BLOCK = 16
_PREFIX = "job"
_SALT = "g/1"


def _requests(
    request_ids,
    num_tokens,
    max_tokens,
    *,
    prompt=None,
    prompt_start=0,
    lookahead=0,
    token=0,
    cache_salt=_SALT,
    aux_output_start=None,
    aux_output_end=None,
):
    init_none_hash(sha256)
    prompt = prompt or [token] * num_tokens
    out = []
    for request_id in request_ids:
        params = SamplingParams(
            max_tokens=max_tokens,
            ignore_eos=True,
            routed_experts_prompt_start=prompt_start,
            aux_output_start=aux_output_start,
            aux_output_end=aux_output_end,
        )
        params.update_from_generation_config({}, EOS_TOKEN_ID)
        out.append(
            Request(
                request_id=request_id,
                prompt_token_ids=prompt,
                sampling_params=params,
                pooling_params=None,
                cache_salt=aux_object_cache_salt(
                    _PREFIX if params.aux_output_end is None else f"{_PREFIX}/windowed",
                    cache_salt,
                ),
                block_hasher=get_request_block_hasher(_BLOCK, sha256, lookahead),
            )
        )
    return out


def _worker(store):
    worker = ObjectAuxOutputWorkerConnector(
        vllm_config=create_test_vllm_config(
            parallel_config=ParallelConfig(
                pipeline_parallel_size=2,
                distributed_executor_backend="mp",
            ),
        ),
        model=torch.nn.Module(),
    )
    worker._capturer = Mock()
    worker._writer = AuxObjectWriter(store, timeout_s=600.0)
    return worker


def _input_batch(request_ids, starts, counts):
    total = int(sum(counts))
    return SimpleNamespace(
        req_ids=request_ids,
        num_computed_tokens_np=np.array(starts),
        query_start_loc_np=np.cumsum([0, *counts]),
        input_ids=torch.arange(total, dtype=torch.int32),
    )


def _async_output(
    model_runner_output: ModelRunnerOutput, pending: PendingAuxOutput
) -> ModelRunnerOutput:
    out = object.__new__(AsyncOutput)
    out.copy_event = Mock()
    out.take_kv_transfer_results = None
    rows = model_runner_output.sampled_token_ids
    width = max((len(r) for r in rows), default=0)
    out.sampled_token_ids = np.array(
        [r + [0] * (width - len(r)) for r in rows], dtype=np.int64
    ).reshape(len(rows), width)
    out.num_sampled_tokens_np = np.array([len(r) for r in rows], dtype=np.int32)
    out.model_runner_output = model_runner_output
    out.num_drafted_tokens_per_req_np = None
    out.num_verified_tokens_per_req_np = None
    out.sampling_mask_tensors = None
    out.num_nans = None
    out.logprobs_tensors = None
    out.prompt_logprobs_dict = model_runner_output.prompt_logprobs_dict
    out.prompt_token_id_logprobs_dict = (
        model_runner_output.prompt_token_id_logprobs_dict
    )
    out.pending_aux_output = pending
    out._has_fault = None
    return out.get_output()


def _model_output(
    scheduler_output: SchedulerOutput, sampled: dict[str, list[int]]
) -> ModelRunnerOutput:
    request_ids = list(scheduler_output.num_scheduled_tokens)
    return ModelRunnerOutput(
        req_ids=request_ids,
        sampled_token_ids=[sampled.get(r, []) for r in request_ids],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


class _Engine:
    """Minimal harness pairing real Scheduler + ObjectAuxOutputSchedulerConnector
    + ObjectAuxOutputWorkerConnector + FakeMooncake store."""

    def __init__(self, scheduler: Scheduler | None = None, **kwargs: Any) -> None:
        if scheduler is None:
            scheduler = create_scheduler(enable_prefix_caching=True, **kwargs)
        self.scheduler = scheduler
        manager = scheduler.kv_cache_manager
        self.connector = ObjectAuxOutputSchedulerConnector(manager, _PREFIX)
        scheduler.aux_output_connector = self.connector
        self.client, self.store = fake_store()
        self.worker = _worker(self.store)
        self.version = 0
        self.num_hits = 0
        self.hits: dict[str, int] = {}
        self.requests: dict[str, Request] = {}
        self.finals: list[tuple[Request, Any, int, bool]] = []
        self.listings: dict[str, Any] = {}
        self._in_flight: dict[
            int, tuple[PendingAuxOutput | None, dict[str, Request]]
        ] = {}
        self._schedule = scheduler.schedule
        self._update = scheduler.update_from_output
        scheduler.schedule = self.schedule  # type: ignore[method-assign]
        scheduler.update_from_output = self.update_from_output  # type: ignore[method-assign]

    def schedule(self):
        out = self._schedule()
        meta = out.aux_output_connector_metadata
        self.worker.begin_step(meta)
        scheduled, ids, starts, counts, rows = {}, [], [], [], []
        for req_id, count in out.num_scheduled_tokens.items():
            req = self.scheduler.requests[req_id]
            self.requests[req_id] = req
            start = req.num_computed_tokens - count
            if meta is not None and req_id in (meta.object_runs or {}):
                self.hits[req_id] = start
                self.num_hits += start > 0
            step_rows = np.zeros((count, 3, 2), dtype=np.uint8)
            for offset, pos in enumerate(range(start, start + count)):
                step_rows[offset, 0] = [pos, self.version % 256]
            scheduled[req_id] = req
            ids.append(req_id)
            starts.append(start)
            counts.append(count)
            rows.append(step_rows)
        pending = None
        if ids:
            self.worker._capturer.snapshot_routing_data.return_value = torch.from_numpy(
                np.concatenate(rows)
            )
            pending = self.worker.prepare_output(_input_batch(ids, starts, counts))
            for i, req_id in enumerate(ids):
                window = aux_output_window(scheduled[req_id].sampling_params)
                if window is not None and window[1] <= window[0]:
                    assert pending.copy_slices is not None
                    lo, hi = pending.query_start_loc[i : i + 2]
                    assert all(
                        s.stop <= lo or s.start >= hi for s in pending.copy_slices
                    )
        self._in_flight[id(out)] = (pending, scheduled)
        return out

    def update_from_output(self, scheduler_output, model_runner_output):
        pending, scheduled = self._in_flight.pop(id(scheduler_output))
        if pending is not None:
            sampled = dict(
                zip(model_runner_output.req_ids, model_runner_output.sampled_token_ids)
            )
            tokens = [sampled.get(r, []) for r in pending.request_ids]
            pending.enqueue_cpu_copy(
                np.array([len(t) for t in tokens]),
                np.zeros(len(tokens), dtype=np.int64),
            )
            model_runner_output = _async_output(model_runner_output, pending)
        outputs = self._update(scheduler_output, model_runner_output)
        for client_out in outputs.values():
            for output in client_out.outputs:
                req = (
                    scheduled.get(output.request_id) or self.requests[output.request_id]
                )
                if output.finish_reason in (FinishReason.STOP, FinishReason.LENGTH):
                    self.finals.append((req, output.aux_objects, req.num_tokens, False))
                    self.listings[req.request_id] = output.aux_objects
        return outputs

    def step(self, scheduler_output, sampled=None):
        outputs = self.update_from_output(
            scheduler_output, _model_output(scheduler_output, sampled or {})
        )
        return {o.request_id: o for co in outputs.values() for o in co.outputs}

    def complete(self, scheduler_output):
        reqs = self.scheduler.requests
        return {
            r: [0]
            for r in scheduler_output.num_scheduled_tokens
            if r in reqs and reqs[r].num_computed_tokens >= reqs[r].num_tokens
        }

    def run(self):
        for _ in range(1000):
            if not self.scheduler.has_requests():
                return
            out = self.schedule()
            self.step(out, self.complete(out))
        raise AssertionError("the engine did not converge")

    def pause(self):
        self.worker.begin_step(self.connector.flush_metadata())
        wait_for_writer(self.worker._writer, 0.005)

    def rows(self, key):
        return read_aux_rows(self.store, [key], "routed_experts", timeout_s=0)

    def close(self):
        assert not self._in_flight
        self.run()
        self.pause()
        self.worker.close()
        _check(self)


def _check(engine: _Engine):
    for req, objects, num_tokens, aborted in engine.finals:
        salt_dir = aux_salt_dir(client_cache_salt(req.cache_salt))
        if aborted and objects is None:
            continue
        assert objects is not None
        assert req.sampling_params is not None
        start = req.sampling_params.aux_output_start
        if start is None:
            start = req.sampling_params.routed_experts_prompt_start
        window = aux_output_window(req.sampling_params)
        if window is not None:
            start, stop = window
            first, end = start, min(stop, num_tokens - 1)
        else:
            first, end = start - start % engine.connector._object_size, num_tokens - 1
        assert len({k for k, _, _ in objects}) == len(objects)
        tail_re = re.compile(rf"{_PREFIX}/{re.escape(salt_dir)}/tail-[0-9a-f]{{32}}")
        cursor = first
        for key, s, e in objects:
            assert s == cursor and s < e
            rows = engine.rows(key)
            assert rows[: e - s, 0, 0].tolist() == list(range(s, e))
            if not tail_re.fullmatch(key):
                size = engine.connector._object_size
                bh = req.block_hashes[(s + size) // _BLOCK - 1]
                assert key == f"{_PREFIX}/{salt_dir}/{bh.hex()}" and s % size == 0
            cursor = e
        if aborted:
            assert cursor <= end
        else:
            assert cursor == (end if start < end else first)


def _spans(objects):
    return [(s, e) for _, s, e in objects]


def _keys(engine, req_id):
    return [k for k, _, _ in engine.listings[req_id]]


def _block_keys(req: Request, n: int | None = None) -> list[str]:
    return [f"{aux_salt_prefix(_PREFIX, _SALT)}{h.hex()}" for h in req.block_hashes[:n]]


def _versions(engine: _Engine, objects) -> list[int]:
    return [
        int(v) for k, s, e in objects for v in engine.rows(k)[: e - s, 0, 1].tolist()
    ]


def _add(engine: _Engine, req_id: str, n: int, max_tokens: int, **kw: Any) -> Request:
    (req,) = _requests([req_id], n, max_tokens, **kw)
    engine.scheduler.add_request(req)
    return req


def _turn(engine, req_id, n, max_tokens=1, *, version=None, **kw):
    if version is not None:
        engine.version = version
    _add(engine, req_id, n, max_tokens, **kw)
    engine.run()


def _abort(engine: _Engine, req_id: str):
    core = object.__new__(EngineCoreProc)
    core.vllm_config = SimpleNamespace(
        aux_output_config=AuxOutputConfig(enable_return_routed_experts=True)
    )
    core.scheduler = engine.scheduler
    core.output_queue = queue.Queue()
    (req,) = engine.scheduler.finish_requests(req_id, RequestStatus.FINISHED_ABORTED)
    core._send_abort_outputs([req])
    ((_, outputs),) = core.output_queue.queue
    (output,) = outputs.outputs
    engine.finals.append((req, output.aux_objects, req.num_tokens, True))
    engine.listings[req.request_id] = output.aux_objects
    return output


def _engine_core(engine: _Engine):
    worker = object.__new__(WorkerBase)
    worker.model_runner = SimpleNamespace(aux_output_connector=engine.worker)
    core = object.__new__(EngineCore)
    core.vllm_config = SimpleNamespace(
        aux_output_config=AuxOutputConfig(enable_return_routed_experts=True)
    )
    core.scheduler = engine.scheduler
    core.model_executor = Mock()
    core.mm_receiver_cache = None
    core._kv_cache_reclaimable = False
    core._checkpoint_state = CheckpointState.RUNNING
    core.deferred_step = None
    core.collective_rpc = lambda method, args=(): [getattr(worker, method)(*args)]  # type: ignore[method-assign, misc]
    return core


@pytest.mark.parametrize(
    "async_scheduling,queue_size,lookahead",
    [(False, 1, 0), (True, 2, 0), (True, 2, 1)],
    ids=["sync", "async", "async-lookahead"],
)
def test_listings_resolve_under_preemption_and_weight_updates(
    async_scheduling, queue_size, lookahead
):
    engine = _Engine(
        async_scheduling=async_scheduling, num_blocks=20, max_num_batched_tokens=64
    )
    scheduler = engine.scheduler
    pending = [
        *_requests([f"0-{i}" for i in range(5)], 70, 27, lookahead=lookahead),
        *_requests([f"1-{i}" for i in range(3)], 102, 27, lookahead=lookahead),
    ]
    req_ids = {r.request_id for r in pending}
    preempted: list[str] = []
    orig_preempt = scheduler._preempt_request

    def preempt(req, ts, **kw):
        preempted.append(req.request_id)
        return orig_preempt(req, ts, **kw)

    scheduler._preempt_request = preempt  # type: ignore[method-assign]

    def before_step(step, _):
        engine.version = step // 4
        if "0-3" in engine.requests and "0-3" in scheduler.requests:
            scheduler.finish_requests("0-3", RequestStatus.FINISHED_ABORTED)
        if step % 2 == 0 and pending:
            scheduler.add_request(pending.pop(0))

    scheduler.add_request(pending.pop(0))
    PipelinedEngine(scheduler, queue_size=queue_size).run(before_step=before_step)
    engine.close()
    assert {r.request_id for r, *_ in engine.finals} == req_ids - {"0-3"}
    assert preempted and engine.num_hits


def test_siblings_admitted_in_one_step_share_the_prompt():
    engine = _Engine()
    for req in _requests(["first", "second"], 40, 1):
        engine.scheduler.add_request(req)
    out = engine.schedule()
    assert out.num_scheduled_tokens == {"first": 40, "second": 8}
    engine.step(out, {"first": [1], "second": [2]})
    engine.close()
    first, second = _keys(engine, "first"), _keys(engine, "second")
    assert len(first) == len(second) == 3
    assert first[:2] == second[:2] and first[2] != second[2]


@pytest.mark.parametrize(
    "first_salt,second_salt,expected",
    [(_SALT, _SALT, 8), (_SALT, "g", 40), (_SALT, None, 40), (None, None, 8)],
    ids=["same-salt", "salt-prefix", "no-salt", "both-without-salt"],
)
def test_only_requests_of_a_cache_salt_hit_its_blocks(
    first_salt, second_salt, expected
):
    engine = _Engine()
    _turn(engine, "first", 40, cache_salt=first_salt)
    _add(engine, "second", 40, 1, cache_salt=second_salt)
    out = engine.schedule()
    assert out.num_scheduled_tokens == {"second": expected}
    engine.step(out, {"second": [0]})
    engine.close()
    first, second = _keys(engine, "first"), _keys(engine, "second")
    dirs = {aux_salt_dir(first_salt), aux_salt_dir(second_salt)}
    assert {k.split("/")[1] for k in first + second} == dirs
    assert (first[:2] == second[:2]) == (first_salt == second_salt)


@pytest.mark.parametrize(
    "prompt,max_tokens,prompt_start,hit,expected",
    [
        ([0] * 72, 1, 0, 32, [(0, 16), (16, 32), (32, 48), (48, 64), (64, 72)]),
        ([0] * 72, 1, 40, 32, [(32, 48), (48, 64), (64, 72)]),
        ([0] * 72, 1, 72, 32, []),
        ([0] * 72, 9, 72, 32, [(64, 80)]),
    ],
    ids=["hit-blocks", "mid-block", "prompt-length", "prompt-length-then-decode"],
)
def test_listing_covers_the_positions_from_the_prompt_start(
    prompt, max_tokens, prompt_start, hit, expected
):
    engine = _Engine()
    _turn(engine, "first", 40, version=1)
    _turn(
        engine,
        "second",
        len(prompt),
        max_tokens,
        version=2,
        prompt=prompt,
        prompt_start=prompt_start,
    )
    engine.close()
    assert engine.hits["second"] == hit
    assert _spans(engine.listings["second"]) == expected


@pytest.mark.parametrize(
    "num_tokens,block_written",
    [(40, False), (47, True)],
    ids=["tail-settled", "block-in-flight"],
)
def test_aborted_request_lists_its_settled_positions(num_tokens, block_written):
    engine = _Engine(async_scheduling=True)
    req = _add(engine, "r", num_tokens, 8)
    prefill, decode = engine.schedule(), engine.schedule()
    engine.step(prefill, {"r": [0]})
    in_flight = engine.schedule()
    output = _abort(engine, "r")
    engine.step(decode, {"r": [0]})
    engine.step(in_flight, {"r": [0]})
    engine.pause()
    assert _spans(output.aux_objects)[-1][1] == num_tokens
    written = len(req.block_hashes) > 2 and _block_keys(req)[2] in engine.client.objects
    assert written == block_written
    _turn(engine, "next", 64, prompt_start=num_tokens)
    engine.close()


def test_prefix_cache_reset_and_pause_flush_writes():
    # Reset recomputes partial block under new version while keeping full blocks.
    engine = _Engine()
    engine.version = 1
    _add(engine, "r", 40, 6)
    for _ in range(2):
        engine.step(engine.schedule(), {"r": [0]})
    assert engine.scheduler.reset_prefix_cache(reset_running_requests=True)
    engine.version = 2
    engine.close()
    assert _spans(engine.listings["r"]) == [(0, 16), (16, 32), (32, 45)]
    assert _versions(engine, engine.listings["r"]) == [1] * 32 + [2] * 13

    # pause_scheduler drains pending writes before returning.
    engine = _Engine(async_scheduling=True)
    req = _add(engine, "r", 46, 2)
    while not req.is_finished():
        engine.step(engine.schedule(), {"r": [0]})
    entered = threading.Event()
    release = threading.Event()
    orig_put = engine.client.put_batch

    def gated_put(*args):
        entered.set()
        assert release.wait(10)
        return orig_put(*args)

    engine.client.put_batch = gated_put
    done = threading.Event()
    err: list[BaseException] = []

    def run_pause():
        try:
            _engine_core(engine).pause_scheduler(mode="keep", clear_cache=False)
        except BaseException as exc:
            err.append(exc)
        finally:
            done.set()

    t = threading.Thread(target=run_pause)
    t.start()
    try:
        assert entered.wait(2.0)
        assert not done.wait(0.05)
        release.set()
        t.join(timeout=5.0)
    finally:
        release.set()
        t.join(timeout=5.0)
    assert done.is_set() and not err
    assert set(_keys(engine, "r")) <= set(engine.client.objects)
    engine.worker.close()


def _inline_worker(manager) -> InlineAuxOutputWorkerConnector:
    block_size = manager.hash_block_size
    worker = object.__new__(InlineAuxOutputWorkerConnector)
    worker._store = BlockObjectStore(
        max_bytes=1 << 20, object_nbytes=block_size * 3 * 2
    )
    worker._buffer = RoutedExpertsBuffer(
        np.dtype("uint8"), (3, 2), block_size, 16, 16 * block_size, 2
    )
    worker._requests = {}
    worker._generation = 0
    worker._step_metadata = None
    worker._pending_outputs = []
    worker._lock = threading.Lock()
    worker._max_concurrent_batches = 2
    worker._capturer = Mock()
    return worker


def _inline_step(scheduler, worker, out, sampled):
    worker.begin_step(out.aux_output_connector_metadata)
    ids, starts, counts = [], [], []
    for request_id, num_tokens in out.num_scheduled_tokens.items():
        ids.append(request_id)
        starts.append(scheduler.requests[request_id].num_computed_tokens - num_tokens)
        counts.append(num_tokens)
    worker._capturer.snapshot_routing_data.return_value = torch.zeros(
        (sum(counts), 3, 2), dtype=torch.uint8
    )
    pending = worker.prepare_output(_input_batch(ids, starts, counts))
    assert pending is not None
    pending.enqueue_cpu_copy(
        np.array([len(sampled.get(r, [])) for r in ids]),
        np.zeros(len(ids), dtype=np.int64),
    )
    scheduler.update_from_output(
        out, _async_output(_model_output(out, sampled), pending)
    )


@pytest.mark.parametrize("entry", ["reset_prefix_cache", "pause_keep"])
def test_failed_reset_delivers_inline_terminal_events(entry):
    """A reset that fails after preempting running requests must deliver
    their terminal events before they run again, not in the same step."""
    scheduler = create_scheduler(
        model=create_test_model_config().model,
        skip_tokenizer_init=True,
        max_num_batched_tokens=512,
        enable_prefix_caching=True,
        use_kv_connector=mock_kv(matched_tokens=0, is_async=False),
    )
    manager = scheduler.kv_cache_manager
    scheduler.aux_output_connector = InlineAuxOutputSchedulerConnector(manager, 64)
    worker = _inline_worker(manager)
    core = _engine_core(SimpleNamespace(scheduler=scheduler, worker=worker))
    core.model_executor.is_sleeping = False

    (req,) = _requests(["r"], 33, 5)
    scheduler.add_request(req)
    _inline_step(scheduler, worker, scheduler.schedule(), {"r": [0]})
    _inline_step(scheduler, worker, scheduler.schedule(), {"r": [0]})

    # An async KV load holds blocks, so the reset below fails after
    # preempting the running request.
    (importer,) = _requests(["imp"], 33, 5, prompt_start=33, token=1)
    scheduler.add_request(importer)
    with patch.object(
        scheduler.connector,
        "get_num_new_matched_tokens",
        return_value=(2 * scheduler.block_size, True),
    ):
        out = scheduler.schedule()
    assert importer.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    _inline_step(scheduler, worker, out, {"r": [0]})

    if entry == "reset_prefix_cache":
        with pytest.raises(RuntimeError, match="Failed to reset KV cache"):
            core.reset_prefix_cache(reset_running_requests=True)
    else:
        with pytest.raises(RuntimeError, match="Failed to reset KV cache"):
            core.pause_scheduler(mode="keep", clear_cache=True)
        core.resume_scheduler()

    out = scheduler.schedule()
    assert req.request_id in out.num_scheduled_tokens
    worker.begin_step(out.aux_output_connector_metadata)
    worker.close()


def test_prefix_cache_reset_after_kv_load_writes_no_unheld_rows():
    """A reset that preempts a request whose KV was loaded, but which has not run
    since an earlier reset, must not write the loaded positions: the worker holds
    no rows for them."""
    engine = _Engine(
        use_kv_connector=mock_kv(matched_tokens=0, is_async=False),
        max_num_batched_tokens=_BLOCK,
    )
    scheduler = engine.scheduler
    req = _add(engine, "r", 4 * _BLOCK, 1)
    engine.step(engine.schedule())
    assert req.num_computed_tokens == _BLOCK
    assert scheduler.reset_prefix_cache(reset_running_requests=True)

    # The connector now holds more of the prompt than the request computed.
    scheduler.connector.config = mock_kv(matched_tokens=3 * _BLOCK, is_async=True)
    out = engine.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    loaded = _model_output(out, {})
    loaded.kv_connector_output = KVConnectorOutput(finished_recving={"r"})
    engine.update_from_output(out, loaded)
    assert scheduler.reset_prefix_cache(reset_running_requests=True)

    scheduler.connector.config = mock_kv(matched_tokens=0, is_async=False)
    engine.close()
    assert _spans(engine.listings["r"]) == [
        (0, 16),
        (16, 32),
        (32, 48),
        (48, 64),
    ]


def test_dropped_object_recomputes_through_worker_and_scheduler_output():
    engine = _Engine(max_num_batched_tokens=16)
    (probe,) = _requests(["probe"], 40, 1)
    key0, key1 = _block_keys(probe, 2)
    drop_once = [True]
    dropped, in_rewrite, release = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    orig_put = engine.client.put_batch

    def scripted_put(keys, values, config):
        if keys == [key1]:
            if drop_once[0]:
                drop_once[0] = False
                return -900
            in_rewrite.set()
            release.wait(10)
            return orig_put(keys, values, config)
        rc = orig_put(keys, values, config)
        if keys == [f"{key1}.dropped"]:
            dropped.set()
        return rc

    engine.client.put_batch = scripted_put
    _add(engine, "first", 40, 1)
    engine.step(engine.schedule(), {})
    engine.step(engine.schedule(), {})
    last_step = engine.schedule()
    assert dropped.wait(5)
    engine.step(last_step, {"first": [0]})
    engine.run()
    wait_for_writer(engine.worker._writer, 0.005)
    assert key0 in engine.client.objects and f"{key1}.dropped" in engine.client.objects

    _add(engine, "second", 40, 1)
    s_recompute = engine.schedule()
    assert engine.hits["second"] == 16 and s_recompute.num_scheduled_tokens == {
        "second": 16
    }
    engine.step(s_recompute, {})
    s_tail = engine.schedule()
    assert in_rewrite.wait(5) and f"{key1}.dropped" not in engine.client.objects
    timer = threading.Timer(0.15, release.set)
    timer.start()
    engine.step(s_tail, {"second": [0]})
    engine.run()
    assert (
        len(read_aux_rows(engine.store, _keys(engine, "second"), "routed_experts", 5.0))
        == 40
    )
    timer.cancel()
    engine.close()
    assert (
        key1 in engine.client.objects and f"{key1}.dropped" not in engine.client.objects
    )


@pytest.mark.parametrize("rows_first", [False, True], ids=["on-output", "on-step"])
def test_object_run_and_worker_step_batching(rows_first):
    # _ObjectRun writes rows in position order and keeps taken objects immutable.
    rows = np.arange(48 * 6, dtype=np.uint8).reshape(48, 3, 2)
    tids = np.arange(48, dtype=np.int32)
    run = _ObjectRun(_BLOCK)
    run.add(0, {"routed_experts": rows[:40], "token_ids": tids[:40]})
    for pos in range(40, 47):
        run.add(
            pos,
            {"routed_experts": rows[pos : pos + 1], "token_ids": tids[pos : pos + 1]},
        )
    run.writes = [("b0", 0, 16), ("b1", 16, 32), ("t", 32, 47)]
    objs = run.take_ready()
    run.add(47, {"routed_experts": rows[47:], "token_ids": tids[47:]})
    run.writes = [("b2", 32, 48)]
    objs += run.take_ready()
    spans = [("b0", 0, 16), ("b1", 16, 32), ("t", 32, 47), ("b2", 32, 48)]
    assert [(k, save(f), m) for k, f, m in objs] == [
        (
            k,
            save({"routed_experts": rows[s:e], "token_ids": tids[s:e]}),
            {"start": str(s)},
        )
        for k, s, e in spans
    ]
    saved_b2 = objs[-1][1]["routed_experts"].copy()
    run.add(
        16,
        {
            "routed_experts": np.full((24, 3, 2), 255, dtype=np.uint8),
            "token_ids": np.zeros(24, dtype=np.int32),
        },
    )
    np.testing.assert_array_equal(objs[-1][1]["routed_experts"], saved_b2)

    # Worker batches all ready objects of a step into one writer.put call.
    client, store = fake_store()
    worker = _worker(store)
    puts: list[list[str]] = []
    orig_put = worker._writer.put

    def _record_put(o, **kw):
        puts.append([k for k, *_ in o])
        return orig_put(o, **kw)

    worker._writer.put = _record_put
    worker.begin_step(
        AuxOutputConnectorMetadata(
            0, {}, {}, (), object_runs=["r", "s"], object_block_size=_BLOCK
        )
    )
    worker._capturer.snapshot_routing_data.return_value = torch.zeros(
        (32, 3, 2), dtype=torch.uint8
    )
    pending = worker.prepare_output(_input_batch(["r", "s"], [0, 0], [16, 16]))
    meta = AuxOutputConnectorMetadata(
        0,
        {},
        {},
        (),
        object_writes={"r": [("job/g/1/a", 0, 16)], "s": [("job/g/2/b", 0, 16)]},
    )
    pending.enqueue_cpu_copy(np.array([1, 1]), np.array([0, 0]))
    if rows_first:
        pending.process_output()
        worker.begin_step(meta)
    else:
        worker.begin_step(meta)
        pending.process_output()
    worker.close()
    assert puts == [["job/g/1/a", "job/g/2/b"]]
    assert sorted(client.objects) == ["job/g/1/a", "job/g/2/b"]


@pytest.mark.parametrize(
    "key_prefix,types,bs,partial,replay,caching,expected",
    [
        (
            "job",
            (SlidingWindowManager, FullAttentionManager),
            (16, 32),
            False,
            0,
            True,
            (1, 32),
        ),
        ("job", (FullAttentionManager,), (32,), True, 0, True, (0, 16)),
        (None, (FullAttentionManager,), (32,), False, 64, False, (0, 32)),
        (
            "job",
            (FullAttentionManager,),
            (32,),
            False,
            64,
            True,
            "--no-swa-bounded-replay",
        ),
        (
            "job",
            (FullAttentionManager,),
            (32,),
            False,
            0,
            False,
            "needs prefix caching",
        ),
    ],
    ids=["swa-alongside", "partial-hash", "no-prefix", "prefix-replay", "no-caching"],
)
def test_scheduler_connector_config_validation(
    key_prefix, types, bs, partial, replay, caching, expected
):
    kv = SimpleNamespace(
        enable_caching=caching,
        group_block_sizes=bs,
        hash_block_size=_BLOCK,
        enable_partial_hash_hits=partial,
        kv_cache_config=SimpleNamespace(
            num_blocks=4,
            kv_cache_groups=[
                SimpleNamespace(manager_cls=t, prefix_replay_tokens=replay)
                for t in types
            ],
        ),
    )
    if key_prefix is None:
        inline_conn = InlineAuxOutputSchedulerConnector(kv, 4)
        assert (inline_conn._group_id, inline_conn._block_size) == expected
    elif isinstance(expected, tuple):
        obj_conn = ObjectAuxOutputSchedulerConnector(kv, key_prefix)
        assert (obj_conn._group_id, obj_conn._object_size) == expected
    else:
        with pytest.raises(ValueError, match=re.escape(expected)):
            ObjectAuxOutputSchedulerConnector(kv, key_prefix)


def test_inline_instance_runs_no_object_code():
    # Without a key prefix every request returns inline rows, even one that
    # carries a cache salt: no run, write or object size, nothing to flush.
    scheduler = create_scheduler(enable_prefix_caching=True)
    conn = create_aux_output_scheduler_connector(
        scheduler.vllm_config, scheduler.kv_cache_manager
    )
    assert isinstance(conn, InlineAuxOutputSchedulerConnector)
    scheduler.aux_output_connector = conn
    scheduler.add_request(_requests(["r"], 40, 2)[0])
    meta = scheduler.schedule().aux_output_connector_metadata
    assert meta is not None and meta.requests == {"r": 0}
    assert (meta.object_runs, meta.object_writes, meta.object_block_size) == (
        None,
        None,
        0,
    )
    assert conn.flush_metadata() is None


@pytest.mark.parametrize(
    "key_prefix,expected",
    [(None, InlineAuxOutputWorkerConnector), ("job", ObjectAuxOutputWorkerConnector)],
    ids=["inline", "objects"],
)
def test_worker_connector_follows_the_key_prefix(monkeypatch, key_prefix, expected):
    monkeypatch.setattr(aux_worker, "RoutedExpertsCapturer", Mock())
    monkeypatch.setattr(aux_worker, "bind_routed_experts_capturer", Mock())
    config = SimpleNamespace(
        aux_output_config=AuxOutputConfig(
            enable_return_routed_experts=True, object_key_prefix=key_prefix
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=32),
        max_concurrent_batches=2,
    )
    assert type(aux_worker.get_aux_output_connector(Mock(), config)) is expected


@pytest.mark.parametrize(
    "key_prefix,enabled,cache_salt,stop,resumable,error",
    [
        ("job", True, "user", [], False, None),
        ("job", True, None, [], False, None),
        (None, True, "user", [], False, None),
        (None, False, "user", [], False, None),
        ("job", False, "user", [], False, None),
        ("job", True, "user", ["END"], False, "stop strings"),
        ("job", True, None, [], True, "streaming input"),
    ],
    ids=[
        "objects",
        "objects-without-cache-salt",
        "inline",
        "default-disabled",
        "aux-disabled",
        "stop-strings",
        "streaming-input",
    ],
)
@pytest.mark.parametrize("window", [(None, None), (10, None), (10, 20), (None, 0)])
def test_engine_core_checks_and_salts_object_requests(
    key_prefix, enabled, cache_salt, stop, resumable, error, window
):
    # The engine core folds the salt of every request on an objects engine,
    # including one whose frontend hashed the prompt with the client's salt.
    init_none_hash(sha256)
    core = object.__new__(EngineCore)
    core.vllm_config = SimpleNamespace(
        aux_output_config=AuxOutputConfig(
            enable_return_routed_experts=enabled, object_key_prefix=key_prefix
        ),
        lora_config=None,
        watermark_config=None,
    )
    core.mm_receiver_cache = None
    core.request_block_hasher = get_request_block_hasher(_BLOCK, sha256)
    core.prefix_hash_config = PrefixHashConfig("sha256", _BLOCK, b"")
    params = SamplingParams(
        max_tokens=1, aux_output_start=window[0], aux_output_end=window[1]
    )
    params.stop = stop
    frontend_hashes = [b"frontend"] * 2
    request = EngineCoreRequest(
        request_id="r",
        prompt_token_ids=[0] * 40,
        mm_features=None,
        sampling_params=params,
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=cache_salt,
        data_parallel_rank=None,
        resumable=resumable,
        block_hashes=frontend_hashes,
    )
    if window != (None, None) and (key_prefix is None or not enabled):
        with pytest.raises(
            VLLMValidationError, match="aux_output_start/aux_output_end require"
        ):
            core.preprocess_add_request(request)
        return
    if error is not None:
        with pytest.raises(VLLMValidationError, match=error) as exc_info:
            core.preprocess_add_request(request)
        assert "object_key_prefix" in str(exc_info.value)
        return
    req, _ = core.preprocess_add_request(request)
    if key_prefix is None or not enabled:
        assert req.cache_salt == cache_salt and req.block_hashes == frontend_hashes
        return
    (expected,) = _requests(
        ["r"],
        40,
        1,
        cache_salt=cache_salt,
        aux_output_start=window[0],
        aux_output_end=window[1],
    )
    assert req.cache_salt == expected.cache_salt
    assert client_cache_salt(req.cache_salt) == cache_salt
    assert req.block_hashes == expected.block_hashes


@pytest.mark.parametrize("key_prefix", [None, "job"], ids=["inline", "objects"])
def test_frontend_rejects_parallel_sampling_on_objects_engine(key_prefix):
    # The engine core receives each of the n samples as its own request.
    processor = Mock(spec=InputProcessor)
    processor.tokenizer = None
    processor.generation_config_fields = {}
    processor.renderer = Mock()
    processor.renderer.get_eos_token_id.return_value = None
    processor.vllm_config = Mock()
    processor.vllm_config.aux_output_config = AuxOutputConfig(
        enable_return_routed_experts=True, object_key_prefix=key_prefix
    )
    prompt = {"type": "token", "prompt_token_ids": [1, 2, 3], "cache_salt": "user"}
    args = (processor, "r", prompt, SamplingParams(n=2), ("generate",))
    if key_prefix is None:
        assert InputProcessor.process_inputs(*args).cache_salt == "user"
        return
    with pytest.raises(VLLMValidationError, match="object_key_prefix .* n > 1"):
        InputProcessor.process_inputs(*args)


def test_abort_outputs_carry_listings_per_client():
    def request(request_id, client_index, listing):
        return SimpleNamespace(
            request_id=request_id, client_index=client_index, aux_objects=listing
        )

    listed = [
        request("a", 0, [("job/@none/k0", 0, 4)]),
        request("b", 1, [("job/@none/k1", 0, 2)]),
        request("c", 0, [("job/@none/k2", 4, 8)]),
    ]
    unlisted = [request("d", 0, None), request("e", 2, None)]
    output_queue: queue.Queue = queue.Queue()
    requests = [listed[0], unlisted[0], listed[1], unlisted[1], listed[2]]

    assert send_listed_abort_outputs(requests, output_queue) == unlisted

    sent = dict(output_queue.queue)
    assert {client: eco.finished_requests for client, eco in sent.items()} == {
        0: {"a", "c"},
        1: {"b"},
    }
    assert [
        (output.request_id, output.finish_reason, output.aux_objects)
        for eco in sent.values()
        for output in eco.outputs
    ] == [
        (request.request_id, FinishReason.ABORT, request.aux_objects)
        for request in (listed[0], listed[2], listed[1])
    ]


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize(
    "window",
    [
        (None, 0),
        (7, 0),
        (None, 19),
        (0, None),
        (0, 0),
        (10, 10),
        (7, 19),
        (39, 43),
        (100, None),
        (47, None),
        (7, None),
    ],
)
def test_request_window_lists_only_selected_positions(async_scheduling, window):
    """Chunked prefill and decode return only the request's absolute window."""
    engine = _Engine(async_scheduling=async_scheduling, max_num_batched_tokens=16)
    _add(
        engine,
        "window",
        40,
        8,
        prompt_start=23,
        aux_output_start=window[0],
        aux_output_end=window[1],
    )
    _add(engine, "full", 40, 8)
    PipelinedEngine(engine.scheduler, queue_size=2).run()
    engine.pause()
    listing = engine.listings["window"]
    start, stop = window
    start = start or 0
    first = start if stop is not None else start - start % _BLOCK
    expected = (
        list(range(first, min(stop if stop is not None else 47, 47)))
        if start < 47
        else []
    )
    positions = [p for _, s, e in listing for p in range(s, e)]
    assert positions == expected
    if stop is not None:
        assert all("/tail-" in key for key, _, _ in listing)
        assert engine.hits["full"] == 0
    engine.close()


def test_window_cache_hit_recomputes_rows_missing_after_opt_out():
    """Private windows cannot make a later listing reference unwritten objects."""
    engine = _Engine(max_num_batched_tokens=16)
    _turn(engine, "off", 40, aux_output_end=0)
    _turn(engine, "window", 40, aux_output_start=19, aux_output_end=25)
    _turn(engine, "full", 40)
    assert engine.hits["window"] == 16
    assert engine.hits["full"] == 0
    assert [p for _, s, e in engine.listings["window"] for p in range(s, e)] == list(
        range(19, 25)
    )
    engine.close()


def test_window_run_trims_rejected_drafts_and_releases_completed_buffer():
    """Optimistic async positions settle before applying the window and recycle pool."""
    pool = aux_worker._HostArrayPool()
    run = _ObjectRun(4, array_pool=pool, window_start=3, window_end=7)
    run.add(0, {"token_ids": np.arange(2)})
    # A scheduled start of 4 follows two rejected positions; these rows belong
    # to positions 2..6, so the retained window must contain IDs 3..6.
    run.add(4, {"token_ids": np.arange(2, 7)})
    run.writes = [("job/s/tail-0", 3, 4), ("job/s/tail-1", 4, 7)]
    recyclable: list[np.ndarray] = []
    objs = run.take_ready(recyclable=recyclable)
    assert [int(m["start"]) for _, _, m in objs] == [3, 4]
    assert objs[0][1]["token_ids"].tolist() == [3]
    assert objs[1][1]["token_ids"].tolist() == [4, 5, 6]
    assert run.blocks == {} and len(recyclable) == 2
    pool.release(recyclable)
    assert pool._cached_bytes > 0
    run.add(9, {"token_ids": np.arange(7, 10)})
    assert run.blocks == {}


@pytest.mark.parametrize("kv_connector", [None, "ExampleConnector"])
def test_windowed_kv_namespace_isolates_missing_shared_objects(kv_connector):
    """Windowed and opt-out KV cannot be loaded as full-collection KV."""
    config = create_test_vllm_config(
        kv_transfer_config=(
            KVTransferConfig(kv_connector=kv_connector, kv_role="kv_both")
            if kv_connector
            else None
        ),
        cache_config=CacheConfig(enable_prefix_caching=True),
        aux_output_config=AuxOutputConfig(
            enable_return_hidden_states=True,
            object_key_prefix=_PREFIX,
        ),
    )
    init_none_hash(sha256)
    requests = []
    for window in [(None, None), (7, 19), (None, 0), (7, None)]:
        request = EngineCoreRequest(
            request_id=str(window),
            prompt_token_ids=[0] * 40,
            mm_features=None,
            sampling_params=SamplingParams(
                max_tokens=1, aux_output_start=window[0], aux_output_end=window[1]
            ),
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=_SALT,
            data_parallel_rank=None,
            block_hashes=[b"frontend"],
        )
        prepare_object_request(config, request)
        assert request.block_hashes is None
        requests.append(
            Request.from_engine_core_request(
                request,
                get_request_block_hasher(_BLOCK, sha256),
            )
        )
    full, window, off, open_ended = requests
    assert full.block_hashes != window.block_hashes == off.block_hashes
    assert full.block_hashes == open_ended.block_hashes
    assert all(client_cache_salt(r.cache_salt) == _SALT for r in requests)


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("first,second", [("full", "open"), ("open", "full")])
def test_open_start_only_trims_the_listing(async_scheduling, first, second):
    """A start without an end stores and shares every span, as full collection."""
    engine = _Engine(async_scheduling=async_scheduling, max_num_batched_tokens=16)
    starts = {"full": None, "open": 19}
    _turn(engine, first, 72, aux_output_start=starts[first], version=1)
    _turn(engine, second, 72, aux_output_start=starts[second], version=2)
    engine.pause()
    assert engine.hits[second] == 64
    assert _keys(engine, "open")[:-1] == _keys(engine, "full")[1:-1]
    assert _versions(engine, engine.listings[second])[:48] == [1] * 48
    selected, _, positions = read_aux_tensors(
        engine.store,
        engine.listings["open"],
        "routed_experts",
        timeout_s=0,
        token_ranges=[(19, 72)],
    )
    assert selected[:, 0, 0].tolist() == list(range(19, 72))
    assert positions.tolist() == list(range(19, 72))
    engine.close()


def test_open_start_keeps_external_hits():
    """Neither open starts nor a dropped object elsewhere refuse external hits."""
    engine = _Engine(num_blocks=10, max_model_len=128)
    remote = [
        _requests([f"remote-{start}"], 72, 1, aux_output_start=start)[0]
        for start in (None, 35)
    ]
    for token in range(1, 9):
        other = _add(engine, str(token), 64, 1, token=token, aux_output_start=35)
        engine.run()
        engine.pause()
        if token == 1:
            engine.connector.objects_dropped(_block_keys(other, 1))
        hits = [engine.connector.cap_external_hit(r, 0, 64) for r in remote]
        assert hits == [64, 64]
    assert engine.connector.cap_external_hit(remote[1], 0, 63) == 0
    engine.close()


def test_window_past_the_prompt_keeps_whole_prompt_external_hits():
    """A P/D load of the whole prompt serves a window on generated rows only."""
    engine = _Engine(num_blocks=10, max_model_len=128)
    decode_only, last_prompt_row, straddling = (
        _requests([name], 64, 8, aux_output_start=start, aux_output_end=start + 8)[0]
        for name, start in (
            ("decode-only", 64),
            ("last-prompt-row", 63),
            ("straddling", 60),
        )
    )
    assert engine.connector.cap_external_hit(decode_only, 0, 64) == 64
    assert engine.connector.cap_external_hit(last_prompt_row, 0, 64) == 64
    assert engine.connector.cap_external_hit(straddling, 0, 64) == 0
    assert engine.connector.cap_external_hit(straddling, 0, 48) == 48
    engine.close()


def test_window_past_the_prompt_loads_the_whole_prompt_through_the_scheduler():
    """The decode side recomputes only the last prompt token and lists the window."""
    engine = _Engine(
        num_blocks=10,
        max_model_len=128,
        use_kv_connector=MockKVConfig(matched_tokens=64, is_async=True),
    )
    req = _add(engine, "pd", 64, 8, aux_output_start=64, aux_output_end=72)
    out = engine.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    loaded = _model_output(out, {})
    loaded.kv_connector_output = KVConnectorOutput(finished_recving={"pd"})
    engine.update_from_output(out, loaded)
    out = engine.schedule()
    assert out.num_scheduled_tokens == {"pd": 1}
    assert engine.hits["pd"] == 63
    engine.step(out, {"pd": [0]})
    engine.close()
    assert _spans(engine.listings["pd"])[0][0] == 64


def test_open_start_past_the_end_stores_every_span():
    """Spans hashed by decoded tokens are stored though none is listed."""
    engine = _Engine(async_scheduling=True, max_num_batched_tokens=16)
    _turn(engine, "open", 40, max_tokens=33, aux_output_start=100)
    _turn(engine, "full", 72)
    assert engine.listings["open"] == []
    assert engine.hits["full"] == 64
    engine.close()


@pytest.mark.parametrize("order", [("open", "full"), ("full", "open")])
def test_open_start_siblings_share_the_prompt(order):
    """Siblings admitted in one step hit each other's spans in either order."""
    engine = _Engine()
    for name in order:
        _add(engine, name, 72, 1, aux_output_start=35 if name == "open" else None)
    out = engine.schedule()
    assert engine.hits[order[1]] == 64
    engine.step(out, {"open": [0], "full": [0]})
    engine.close()


@pytest.mark.parametrize("end", [55, None])
def test_window_listings_survive_preemption(end):
    """Distinct prompts force KV pressure while window listings survive recompute."""
    engine = _Engine(
        async_scheduling=True,
        num_blocks=10,
        max_num_batched_tokens=32,
        max_model_len=128,
    )
    requests = [
        _requests([str(i)], 64, 8, token=i, aux_output_start=19, aux_output_end=end)[0]
        for i in range(6)
    ]
    for request in requests:
        engine.scheduler.add_request(request)
    PipelinedEngine(engine.scheduler, queue_size=2).run()
    assert any(request.num_preemptions for request in requests)
    assert len(engine.listings) == len(requests)
    engine.close()


def test_finite_window_chunks_to_block_size_for_partial_reads():
    """Long finite windows emit block-bounded spans for partial CP reads."""
    engine = _Engine(
        async_scheduling=True,
        num_blocks=20,
        max_num_batched_tokens=16,
        max_model_len=256,
    )
    _add(engine, "long-win", 128, 20, aux_output_start=10, aux_output_end=138)
    PipelinedEngine(engine.scheduler, queue_size=2).run()
    engine.pause()
    listing = engine.listings["long-win"]
    assert all("/tail-" in k and e - s <= _BLOCK for k, s, e in listing)
    assert _spans(listing) == [
        (10, 16),
        *[(i, i + 16) for i in range(16, 128, 16)],
        (128, 138),
    ]
    fetched: list[str] = []
    orig_get_batch = engine.store.get_batch
    engine.store.get_batch = lambda ks: (fetched.extend(ks), orig_get_batch(ks))[1]  # type: ignore[method-assign]
    rows, tokens, pos = read_aux_tensors(
        engine.store,
        listing,
        "routed_experts",
        timeout_s=0,
        token_ranges=[(16, 32), (112, 128)],
    )
    expected = [*range(16, 32), *range(112, 128)]
    assert (
        len(fetched) == 2
        and pos.tolist() == expected
        and rows[:, 0, 0].tolist() == expected
    )
    verify_aux_rows(
        np.array([p % _BLOCK for p in expected], dtype=np.int32),
        np.array(expected, dtype=np.int64),
        tokens,
        pos,
    )
    engine.close()


def test_short_finite_window_recycles_host_array_pool_and_fifo_submit():
    """Short finite windows recycle pool arrays and preserve FIFO submits."""
    engine = _Engine(max_num_batched_tokens=16)
    pool = engine.worker._array_pool
    assert pool is not None
    acquires, hits = [0], [0]
    orig_acquire = pool.acquire

    def tracking_acquire(shape, dtype):
        acquires[0] += 1
        hits[0] += bool(pool._free.get((shape, np.dtype(dtype))))
        return orig_acquire(shape, dtype)

    pool.acquire = tracking_acquire  # type: ignore[method-assign]
    for i in range(6):
        _turn(
            engine,
            f"short-{i}",
            40,
            max_tokens=2,
            aux_output_start=3,
            aux_output_end=11,
        )
        engine.pause()
    assert acquires[0] >= 6 and hits[0] >= acquires[0] - 2 and pool._cached_bytes > 0

    submitted: list[list[str]] = []
    assert engine.worker._writer is not None
    engine.worker._writer.put = lambda objs, **kw: submitted.append(
        [k for k, _, _ in objs]
    )  # type: ignore[method-assign]
    arr = np.arange(4, dtype=np.int32)
    with engine.worker._lock:
        engine.worker._submit_queue.append(
            (engine.worker._writer, [("k1", {"token_ids": arr}, {})], [])
        )
        engine.worker._submit_queue.append(
            (engine.worker._writer, [("k2", {"token_ids": arr}, {})], [arr])
        )
    engine.worker._drain_submit_queue()
    assert submitted == [["k1"], ["k2"]]
    engine.close()
