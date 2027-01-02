# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading
from contextlib import closing, nullcontext
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from tests.v1.core.utils import create_scheduler
from tests.v1.kv_connector.unit.utils import as_single_stage
from vllm import SamplingParams
from vllm.config import KVTransferConfig
from vllm.distributed.aux_output_connector import connector as connector_module
from vllm.distributed.aux_output_connector import store as store_module
from vllm.distributed.aux_output_connector import worker as worker_module
from vllm.distributed.aux_output_connector.connector import (
    AuxOutputConnectorMetadata,
    AuxRequestOutput,
    InlineAuxOutputSchedulerConnector,
    PackedBlockHashes,
    retained_objects,
)
from vllm.distributed.aux_output_connector.routed_experts import (
    RoutedExpertsBuffer,
    materialize_routed_experts,
    publish_routed_experts,
    routed_experts_keys,
)
from vllm.distributed.aux_output_connector.store import (
    BackgroundBlockObjectStore,
    BlockObject,
    BlockObjectStore,
    BlockObjectStoreError,
)
from vllm.distributed.aux_output_connector.worker import (
    InlineAuxOutputWorkerConnector,
    ObjectAuxOutputWorkerConnector,
    PendingAuxOutput,
)
from vllm.utils.hashing import sha256
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.worker.gpu import async_utils
from vllm.v1.worker.gpu.sample.output import SamplerOutput

pytestmark = pytest.mark.cpu_test

_SHAPE = (3, 2)
_DTYPE = np.dtype("uint8")
_BLOCK_SIZE = 4


def test_background_store_publishes_without_blocking_caller():
    started = threading.Event()
    release = threading.Event()
    underlying = Mock()

    def put(*_args, **_kwargs):
        started.set()
        release.wait()

    underlying.put.side_effect = put
    store = BackgroundBlockObjectStore(underlying, max_pending_batches=1)

    store.put([BlockObject("key", b"value")])
    assert started.wait(timeout=1)
    release.set()
    store.close()

    underlying.close.assert_called_once_with()


def _kv_cache_manager(
    cached: dict, hashes_per_block: int = 1, num_blocks: int = 0
) -> SimpleNamespace:
    block_size = hashes_per_block * _BLOCK_SIZE
    return SimpleNamespace(
        group_block_sizes=(block_size,),
        hash_block_size=_BLOCK_SIZE,
        enable_partial_hash_hits=False,
        has_cached_block=lambda block_hash, _: bool(cached.get(block_hash)),
        kv_cache_config=SimpleNamespace(num_blocks=num_blocks, kv_cache_groups=()),
    )


def _make_connector():
    return InlineAuxOutputSchedulerConnector(_kv_cache_manager({}), 0)


@dataclass(slots=True)
class _Execution:
    request_id: str
    token_start: int
    num_tokens: int
    emit_start: int
    block_hashes: list[bytes] | PackedBlockHashes


@dataclass(slots=True)
class _WorkerStep:
    metadata: AuxOutputConnectorMetadata
    executions: list[_Execution]


@dataclass(slots=True)
class _SchedulerRequest:
    request_id: str
    block_hashes: list[bytes]
    num_tokens: int
    num_output_tokens: int = 1
    num_computed_tokens: int = 0
    num_in_flight_tokens: int = 0
    finished: bool = False
    sampling_params: SimpleNamespace = field(
        default_factory=lambda: SimpleNamespace(routed_experts_prompt_start=0)
    )

    @property
    def num_prompt_tokens(self) -> int:
        return self.num_tokens - self.num_output_tokens

    def is_finished(self) -> bool:
        return self.finished


def _request_metadata(
    request_id: str,
    token_start: int,
    num_tokens: int,
    emit_start: int,
    block_hashes,
) -> _Execution:
    return _Execution(request_id, token_start, num_tokens, emit_start, block_hashes)


def _metadata(
    generation: int,
    requests: list[_Execution],
    finished_requests: dict[str, list[bytes] | PackedBlockHashes],
    hash_updates: dict[str, list[bytes] | PackedBlockHashes] | None = None,
) -> _WorkerStep:
    block_hashes = {
        request.request_id: request.block_hashes
        for request in requests
        if request.block_hashes
    }
    if hash_updates:
        block_hashes.update(
            (request_id, hashes)
            for request_id, hashes in hash_updates.items()
            if hashes
        )
    block_hashes.update(
        (request_id, hashes)
        for request_id, hashes in finished_requests.items()
        if hashes
    )
    return _WorkerStep(
        AuxOutputConnectorMetadata(
            generation,
            {request.request_id: request.emit_start for request in requests},
            block_hashes,
            tuple(finished_requests),
        ),
        requests,
    )


def _execution_ranges(metadata, request_ids):
    by_request = {request.request_id: request for request in metadata.executions}
    token_starts = tuple(
        by_request[request_id].token_start for request_id in request_ids
    )
    num_tokens = tuple(by_request[request_id].num_tokens for request_id in request_ids)
    return token_starts, num_tokens


def _begin_step(worker: InlineAuxOutputWorkerConnector, step: _WorkerStep) -> None:
    worker.begin_step(step.metadata)


def _make_worker(
    max_num_seqs: int,
    max_num_batched_tokens: int | None = None,
    max_concurrent_batches: int = 2,
    max_store_blocks: int | None = None,
) -> InlineAuxOutputWorkerConnector:
    object_nbytes = _BLOCK_SIZE * int(np.prod(_SHAPE))
    store = _make_store(
        max_bytes=(
            1 << 20 if max_store_blocks is None else max_store_blocks * object_nbytes
        ),
        object_nbytes=object_nbytes,
    )
    worker = object.__new__(InlineAuxOutputWorkerConnector)
    worker._store = store
    worker._buffer = RoutedExpertsBuffer(
        _DTYPE,
        _SHAPE,
        _BLOCK_SIZE,
        max_num_seqs,
        max_num_batched_tokens or max_num_seqs * _BLOCK_SIZE,
        max_concurrent_batches,
    )
    worker._requests = {}
    worker._generation = 0
    worker._step_metadata = None
    worker._pending_outputs = []
    worker._lock = threading.Lock()
    worker._max_concurrent_batches = max_concurrent_batches
    return worker


def test_worker_rejects_metadata_generation_rollback():
    worker = _make_worker(1)
    _begin_step(worker, _metadata(1, [], {}))

    with pytest.raises(AssertionError, match="generation moved backwards"):
        _begin_step(worker, _metadata(0, [], {}))

    worker.close()


def test_worker_rejects_run_and_finish_in_one_step():
    worker = _make_worker(1)
    request = _request_metadata("request", 0, 1, 0, [])
    metadata = _metadata(
        0,
        [request],
        {"request": []},
    )

    with pytest.raises(AssertionError, match="cannot run and finish"):
        _begin_step(worker, metadata)

    worker.close()


def _input_batch(request_ids, token_starts, query_start_loc):
    return SimpleNamespace(
        req_ids=request_ids,
        num_computed_tokens_np=token_starts,
        query_start_loc_np=query_start_loc,
    )


def test_non_output_rank_skips_capture_snapshot():
    worker = object.__new__(InlineAuxOutputWorkerConnector)
    worker._store = None
    worker._buffer = None
    worker._capturer = Mock()
    worker._step_metadata = Mock()
    assert worker.prepare_output(_input_batch([], np.array([]), np.array([]))) is None
    worker._capturer.snapshot_routing_data.assert_not_called()


def test_worker_skips_aux_outputs_for_internal_warmup_step():
    worker = _make_worker(1)
    worker._capturer = Mock()

    worker.begin_step(None)

    assert worker.prepare_output(_input_batch([], np.array([]), np.array([]))) is None
    worker._capturer.snapshot_routing_data.assert_not_called()
    worker.close()


@pytest.mark.parametrize("pin_available", [True, False])
def test_aux_output_copy_reuses_slot_across_devices(monkeypatch, pin_available):
    """Upgrade a pageable slot when needed and reuse it on the next copy."""
    if not pin_available:
        monkeypatch.setattr(worker_module, "is_pin_memory_available", lambda: False)
    rows = torch.arange(6, dtype=torch.int32).reshape(1, *_SHAPE)
    device = (
        torch.accelerator.current_accelerator()
        if torch.accelerator.is_available()
        else torch.device("cpu")
    )
    outputs = []
    with closing(_make_worker(1, max_concurrent_batches=1)) as worker:
        for src in (rows, (rows + 1).to(device), rows + 2):
            pending = PendingAuxOutput(
                connector=worker,
                request_ids=["request"],
                token_starts=np.array([0]),
                query_start_loc=np.array([0, 1]),
                routed_experts_gpu=src,
            )
            pending.enqueue_cpu_copy(np.array([1]), np.array([0]))
            if src.device.type != "cpu":
                torch.accelerator.synchronize()
            out = pending.routed_experts
            assert out is not None
            np.testing.assert_array_equal(out, src.cpu().numpy())
            outputs.append(out)

    first, second, third = outputs
    expect_pinned = pin_available and device.type != "cpu" and is_pin_memory_available()
    assert not first.base.is_pinned()
    assert second.base.is_pinned() == expect_pinned
    assert np.shares_memory(second, third)


def test_next_step_does_not_consume_pending_output(monkeypatch):
    """begin_step must not wait for or consume an unconsumed step output."""
    event = Mock()
    monkeypatch.setattr(torch, "Event", lambda **kwargs: event)
    monkeypatch.setattr(async_utils, "stream", lambda *args: nullcontext())
    worker = _make_worker(1)
    worker.begin_step(
        _metadata(0, [_request_metadata("request", 0, 1, 0, [])], {}).metadata
    )
    rows = torch.ones((1, *_SHAPE), dtype=torch.uint8)
    worker._capturer = Mock()
    worker._capturer.snapshot_routing_data.return_value = rows
    process_output = Mock(wraps=worker.process_output)
    monkeypatch.setattr(worker, "process_output", process_output)
    pending = worker.prepare_output(
        _input_batch(["request"], np.array([0]), np.array([0, 1]))
    )
    assert pending is not None
    output = async_utils.AsyncOutput(
        ModelRunnerOutput(["request"]),
        SamplerOutput(
            torch.tensor([[7]]), None, None, None, num_rejected=torch.tensor([0])
        ),
        torch.tensor([1]),
        Mock(),
        Mock(),
        check_ep_fault=False,
        pending_aux_output=pending,
    )
    event.record.assert_called_once()
    assert worker._pending_outputs == [pending]

    worker.begin_step(_metadata(0, [], {}).metadata)
    process_output.assert_not_called()
    assert worker._pending_outputs == [pending]

    result = output.get_output()

    assert result.sampled_token_ids == [[7]]
    assert result.aux_output_connector_output is not None
    np.testing.assert_array_equal(
        result.aux_output_connector_output["request"].rows, rows.numpy()
    )
    process_output.assert_called_once()
    assert worker._pending_outputs == []
    worker.close()


@pytest.mark.parametrize("num_pending", [1, 2])
def test_finished_request_teardown_waits_for_pending_output(num_pending):
    """Terminal cleanup waits for every outstanding output, not just the first."""
    worker = _make_worker(1)
    rows = np.arange(4 * 3 * 2, dtype=np.uint8).reshape(4, *_SHAPE)
    worker._capturer = Mock()
    worker._capturer.snapshot_routing_data.return_value = torch.from_numpy(rows)
    pending_outputs = []
    for i in range(num_pending):
        request = _request_metadata("request", 4 * i, 4, 4 * i, [bytes([i]) * 4])
        worker.begin_step(_metadata(0, [request], {}).metadata)
        pending = worker.prepare_output(
            _input_batch(["request"], np.array([4 * i]), np.array([0, 4]))
        )
        assert pending is not None
        pending.enqueue_cpu_copy(np.array([1]), np.array([0]))
        pending_outputs.append(pending)

    # The next step finishes the request while its output is unconsumed.
    worker.begin_step(_metadata(0, [], {"request": []}).metadata)
    assert "request" in worker._requests

    for i, pending in enumerate(pending_outputs):
        output = worker.process_output(pending)
        np.testing.assert_array_equal(output["request"].rows, rows)
        if i + 1 < num_pending:
            assert "request" in worker._requests
            assert isinstance(worker._store, BlockObjectStore)
            assert worker._store._references
    assert "request" not in worker._requests
    # The finished request's store keys must be released after commit.
    assert isinstance(worker._store, BlockObjectStore)
    assert not worker._store._references
    worker.close()


def test_prefix_cache_reset_drops_the_output_in_flight():
    """A reset preempts the running requests, whose step may still be in flight."""
    worker = _make_worker(1)
    rows = np.arange(4 * 3 * 2, dtype=np.uint8).reshape(4, *_SHAPE)
    worker._capturer = Mock()
    worker._capturer.snapshot_routing_data.return_value = torch.from_numpy(rows)
    request = _request_metadata("request", 0, 4, 0, [b"a" * 4])
    worker.begin_step(_metadata(0, [request], {}).metadata)
    stale = worker.prepare_output(
        _input_batch(["request"], np.array([0]), np.array([0, 4]))
    )
    stale.enqueue_cpu_copy(np.array([1]), np.array([0]))

    # The next generation's first step arrives before `stale` is consumed.
    worker.begin_step(_metadata(1, [request], {}).metadata)
    pending = worker.prepare_output(
        _input_batch(["request"], np.array([0]), np.array([0, 4]))
    )
    pending.enqueue_cpu_copy(np.array([1]), np.array([0]))
    assert worker.process_output(stale) == {}
    np.testing.assert_array_equal(worker.process_output(pending)["request"].rows, rows)
    worker.close()


def test_object_worker_takes_a_reset_with_output_in_flight():
    """An in-flight step holds its own runs, so a reset can drop the worker's."""
    worker = object.__new__(ObjectAuxOutputWorkerConnector)
    worker._generation = 0
    worker._runs = {"request": Mock()}
    worker._pending_outputs = [Mock()]

    worker._apply_metadata(AuxOutputConnectorMetadata(1, {}, {}, ()))

    assert not worker._runs
    assert worker._generation == 1
    assert len(worker._pending_outputs) == 1


def test_prefix_cache_reset_drops_output_of_a_request_preempted_before_it():
    """The worker drops every step in flight, so the scheduler must not wait for
    rows of a request that was preempted just before the reset."""
    init_none_hash(sha256)
    scheduler = create_scheduler(async_scheduling=True)
    scheduler.aux_output_connector = InlineAuxOutputSchedulerConnector(
        scheduler.kv_cache_manager, 16
    )
    scheduler.add_request(
        Request(
            request_id="request",
            prompt_token_ids=[1, 2, 3],
            sampling_params=SamplingParams(max_tokens=8),
            pooling_params=None,
            block_hasher=get_request_block_hasher(16, sha256),
        )
    )
    scheduler.schedule()
    request = scheduler.running.pop()
    scheduler._preempt_request(request, 0.0)
    assert request.num_stale_output_tokens and not request.drop_stale_output

    assert scheduler.reset_prefix_cache()
    assert request.drop_stale_output


def test_pending_outputs_bounded_by_max_concurrent_batches():
    worker = _make_worker(1, max_concurrent_batches=2)
    worker._capturer = Mock()
    worker._capturer.snapshot_routing_data.side_effect = lambda num_rows: torch.zeros(
        (num_rows, *_SHAPE), dtype=torch.uint8
    )
    metadata = _metadata(0, [_request_metadata("request", 0, 1, 0, [])], {}).metadata
    batch = _input_batch(["request"], np.array([0]), np.array([0, 1]))
    for _ in range(2):
        worker.begin_step(metadata)
        assert worker.prepare_output(batch) is not None

    worker.begin_step(metadata)
    with pytest.raises(AssertionError, match="not consumed in order"):
        worker.prepare_output(batch)

    worker.close()


def test_worker_rejects_invalid_rejected_token_count():
    worker = _make_worker(1)
    metadata = _metadata(
        0,
        [_request_metadata("request", 0, 1, 0, [])],
        {},
    )
    with pytest.raises(AssertionError, match="rejected-token count is invalid"):
        _process_output(
            worker,
            metadata,
            np.zeros((1, *_SHAPE), dtype=_DTYPE),
            ["request"],
            np.array([-1]),
            token_starts=(0,),
            num_tokens=(1,),
        )
    assert worker._pending_outputs == []

    worker.close()


def _process_output(
    worker,
    step,
    rows,
    request_ids,
    num_rejected,
    num_sampled=None,
    *,
    token_starts=None,
    num_tokens=None,
    query_start_loc=None,
):
    if num_sampled is None:
        num_sampled = np.ones(len(request_ids), dtype=np.int32)
    if token_starts is None or num_tokens is None:
        assert isinstance(step, _WorkerStep)
        token_starts, num_tokens = _execution_ranges(step, request_ids)
    worker._capturer = Mock()
    worker._capturer.snapshot_routing_data.return_value = torch.from_numpy(rows)
    metadata = step.metadata if isinstance(step, _WorkerStep) else step
    worker.begin_step(metadata)
    if query_start_loc is None:
        query_start_loc = np.concatenate(
            (np.zeros(1, dtype=np.int32), np.cumsum(num_tokens, dtype=np.int32))
        )
    pending = worker.prepare_output(
        _input_batch(request_ids, np.asarray(token_starts), query_start_loc)
    )
    assert pending is not None
    pending.enqueue_cpu_copy(num_sampled, num_rejected)
    return worker.process_output(pending)


def test_worker_ignores_cudagraph_query_padding():
    worker = _make_worker(2)
    logical = np.arange(2 * 3 * 2, dtype=np.uint8).reshape(2, 3, 2)
    metadata = _metadata(
        0,
        [
            _request_metadata("first", 0, 1, 0, []),
            _request_metadata("second", 0, 1, 0, []),
        ],
        {},
    )

    output = _process_output(
        worker,
        metadata,
        logical,
        ["first", "second"],
        np.zeros(2, dtype=np.int32),
        query_start_loc=np.array([0, 1, 2, 2], dtype=np.int32),
    )

    np.testing.assert_array_equal(output["first"].rows, logical[:1])
    np.testing.assert_array_equal(output["second"].rows, logical[1:])
    worker.close()


def test_worker_rejects_scheduler_emit_cursor_ahead():
    worker = _make_worker(1)
    _begin_step(
        worker,
        _metadata(
            0,
            [_request_metadata("request", 0, 1, 0, [])],
            {},
        ),
    )

    with pytest.raises(AssertionError, match="Scheduler emit cursor moved ahead"):
        _begin_step(
            worker,
            _metadata(
                0,
                [_request_metadata("request", 1, 1, 1, [])],
                {},
            ),
        )

    worker.close()


@pytest.mark.parametrize(
    "routing",
    [
        np.zeros((1, _SHAPE[0], _SHAPE[1] + 1), dtype=_DTYPE),
        np.zeros((1, *_SHAPE), dtype=np.int32),
    ],
    ids=["shape", "dtype"],
)
def test_worker_rejects_mismatched_capture_profile(routing):
    worker = _make_worker(1)
    metadata = _metadata(
        0,
        [_request_metadata("request", 0, 1, 0, [])],
        {},
    )

    with pytest.raises(AssertionError, match="capture profile changed"):
        _process_output(
            worker,
            metadata,
            routing,
            ["request"],
            np.array([0]),
        )
    worker.close()


@pytest.mark.parametrize(
    ("initial_start", "initial_rows", "invalid_start"),
    [
        (4, [4, 5, 6], 6),
        (0, [0], 2),
    ],
    ids=["overlap", "gap"],
)
def test_logical_buffer_rejects_noncontiguous_capture(
    initial_start, initial_rows, invalid_start
):
    buffer = RoutedExpertsBuffer(np.dtype("uint8"), (1,), 4, 1, 4, 1)
    rows = np.asarray(initial_rows, dtype=np.uint8).reshape(-1, 1)
    assert buffer.capture("request", initial_start, rows) == []

    with pytest.raises(AssertionError, match="not contiguous"):
        buffer.capture(
            "request", invalid_start, np.array([[invalid_start]], dtype=np.uint8)
        )


def test_logical_buffer_captures_one_row_per_decode_step():
    buffer = RoutedExpertsBuffer(_DTYPE, _SHAPE, _BLOCK_SIZE, 1, 8, 2)
    logical = np.arange(_BLOCK_SIZE * 3 * 2, dtype=_DTYPE).reshape(_BLOCK_SIZE, 3, 2)

    completed = []
    for step in range(_BLOCK_SIZE):
        completed += buffer.capture("request", step, logical[step : step + 1])

    assert len(completed) == 1
    np.testing.assert_array_equal(completed[0][1], logical)


def test_logical_buffer_copies_borrowed_block_when_retained():
    buffer = RoutedExpertsBuffer(_DTYPE, _SHAPE, _BLOCK_SIZE, 1, 4, 2)
    logical = np.arange(_BLOCK_SIZE * 3 * 2, dtype=_DTYPE).reshape(_BLOCK_SIZE, *_SHAPE)

    expected = logical.copy()
    completed = buffer.capture("request", 0, logical)
    retained = buffer.retain_block(completed[0][1])
    logical[:] = 0

    assert not np.shares_memory(retained, logical)
    np.testing.assert_array_equal(retained, expected)
    buffer.release_block(retained)


def _make_store(
    *,
    max_bytes: int = 1 << 20,
    object_nbytes: int = 4,
):
    return BlockObjectStore(
        max_bytes=max_bytes,
        object_nbytes=object_nbytes,
    )


def test_publish_routed_experts_publishes_full_blocks():
    store = _make_store(object_nbytes=_BLOCK_SIZE * int(np.prod(_SHAPE)))
    buffer = RoutedExpertsBuffer(_DTYPE, _SHAPE, _BLOCK_SIZE, 1, 8, 2)
    logical = np.arange(8 * 3 * 2, dtype=np.uint8).reshape(8, 3, 2)
    hashes = [b"a" * 32, b"b" * 32]
    keys = routed_experts_keys(hashes, "0")
    blocks = buffer.capture("request", 0, logical)
    publish_routed_experts(
        store,
        batches=[(keys, blocks)],
        block_size=_BLOCK_SIZE,
    )
    expected = logical.copy()
    logical[:] = 0

    np.testing.assert_array_equal(
        materialize_routed_experts(
            store,
            keys,
            shape_per_token=_SHAPE,
            dtype=_DTYPE,
        ),
        expected,
    )
    store.close()


def test_worker_data_plane_publishes_blocks_and_reuses_prefix():
    worker = _make_worker(2)

    hashes = [b"a" * 32, b"b" * 32, b"c" * 32]
    logical = np.arange(10 * 3 * 2, dtype=np.uint8).reshape(10, 3, 2)
    first = _metadata(
        generation=0,
        requests=[_request_metadata("first", 0, 8, 0, hashes)],
        finished_requests={},
    )
    output = _process_output(worker, first, logical[:8], ["first"], np.array([0]))
    assert output is not None
    np.testing.assert_array_equal(output["first"].rows, logical[:8])

    second = _metadata(
        generation=0,
        requests=[_request_metadata("second", 8, 2, 0, hashes)],
        finished_requests={"first": []},
    )
    output = _process_output(worker, second, logical[8:], ["second"], np.array([0]))
    assert output is not None
    np.testing.assert_array_equal(output["second"].rows, logical)
    worker.close()


def test_worker_matches_kv_eviction_order_after_requests_finish():
    worker = _make_worker(2, max_store_blocks=3)
    hashes = [bytes([value]) * 32 for value in range(5)]
    blocks = [
        np.full((_BLOCK_SIZE, *_SHAPE), value, dtype=_DTYPE) for value in range(5)
    ]

    def publish_and_finish(request_id, block_indexes):
        rows = np.concatenate([blocks[index] for index in block_indexes])
        step = _metadata(
            0,
            [
                _request_metadata(
                    request_id,
                    0,
                    len(rows),
                    0,
                    [hashes[index] for index in block_indexes],
                )
            ],
            {},
        )
        _process_output(worker, step, rows, [request_id], np.array([0]))
        _begin_step(worker, _metadata(0, [], {request_id: []}))

    publish_and_finish("s", [0])
    publish_and_finish("ab", [1, 2])
    publish_and_finish("c", [3])
    publish_and_finish("d", [4])

    assert worker._store is not None
    np.testing.assert_array_equal(
        materialize_routed_experts(
            worker._store,
            routed_experts_keys([hashes[1], hashes[3], hashes[4]], "0"),
            shape_per_token=_SHAPE,
            dtype=_DTYPE,
        ),
        np.concatenate([blocks[1], blocks[3], blocks[4]]),
    )
    with pytest.raises(BlockObjectStoreError, match="does not exist"):
        materialize_routed_experts(
            worker._store,
            routed_experts_keys([hashes[2]], "0"),
            shape_per_token=_SHAPE,
            dtype=_DTYPE,
        )
    worker.close()


def test_worker_rejects_unbacked_capture_gap():
    worker = _make_worker(1)
    logical = np.arange(4 * 3 * 2, dtype=np.uint8).reshape(4, 3, 2)
    first = _metadata(
        0,
        [_request_metadata("request", 0, 1, 0, [])],
        {},
    )
    _process_output(
        worker,
        first,
        logical[:1],
        ["request"],
        np.array([0]),
        np.zeros(1, dtype=np.int32),
    )
    second = _metadata(
        0,
        [_request_metadata("request", 2, 1, 0, [])],
        {},
    )

    with pytest.raises(AssertionError, match="unbacked token gap"):
        _process_output(
            worker,
            second,
            logical[2:3],
            ["request"],
            np.array([0]),
            np.zeros(1, dtype=np.int32),
        )
    worker.close()


def test_worker_replays_rejected_speculative_gap():
    worker = _make_worker(1)
    logical = np.arange(5 * 3 * 2, dtype=np.uint8).reshape(5, 3, 2)
    first = _metadata(
        0,
        [_request_metadata("request", 0, 5, 0, [])],
        {},
    )
    first_output = _process_output(
        worker, first, logical[:5], ["request"], np.array([4])
    )

    queued = _metadata(
        0,
        [_request_metadata("request", 5, 4, 0, [])],
        {},
    )
    queued_output = _process_output(
        worker,
        queued,
        logical[1:],
        ["request"],
        np.array([3]),
    )

    rolled_back = _metadata(
        0,
        [_request_metadata("request", 6, 3, 0, [b"a" * 32])],
        {},
    )

    rolled_back_output = _process_output(
        worker,
        rolled_back,
        logical[2:],
        ["request"],
        np.array([0]),
    )

    np.testing.assert_array_equal(first_output["request"].rows, logical[:1])
    assert queued_output["request"].token_start == 1
    np.testing.assert_array_equal(
        queued_output["request"].rows,
        logical[1:2],
    )
    np.testing.assert_array_equal(
        rolled_back_output["request"].rows,
        logical[2:],
    )
    assert worker._requests["request"].capture_cursor == len(logical)
    worker.close()


def test_worker_rejects_overlapping_capture_rows():
    worker = _make_worker(1)
    logical = np.arange(4 * 3 * 2, dtype=np.uint8).reshape(4, 3, 2)
    first = _metadata(
        0,
        [_request_metadata("request", 0, 3, 0, [])],
        {},
    )
    _process_output(
        worker,
        first,
        logical[:3],
        ["request"],
        np.array([0]),
        np.zeros(1, dtype=np.int32),
    )
    stale_overlap = logical[2:].copy()
    stale_overlap[0] += 100
    second = _metadata(
        0,
        [_request_metadata("request", 2, 2, 0, [b"a" * 32])],
        {},
    )
    with pytest.raises(AssertionError, match="capture moved backwards"):
        _process_output(
            worker,
            second,
            stale_overlap,
            ["request"],
            np.array([0]),
        )
    worker.close()


def test_worker_publishes_entire_batch_before_materializing_prefix():
    worker = _make_worker(2)
    hashes = [b"a" * 32, b"b" * 32]
    logical = np.arange(8 * 3 * 2, dtype=np.uint8).reshape(8, 3, 2)
    metadata = _metadata(
        generation=0,
        requests=[
            _request_metadata("consumer", 4, 4, 0, hashes),
            _request_metadata("producer", 0, 4, 0, hashes),
        ],
        finished_requests={},
    )

    output = _process_output(
        worker,
        metadata,
        np.concatenate((logical[4:], logical[:4])),
        ["consumer", "producer"],
        np.array([0, 0]),
    )

    assert output is not None
    np.testing.assert_array_equal(output["consumer"].rows, logical)
    np.testing.assert_array_equal(output["producer"].rows, logical[:4])
    worker.close()


def test_worker_defers_full_block_until_kv_hash_arrives():
    worker = _make_worker(1)
    logical = np.arange(5 * 3 * 2, dtype=np.uint8).reshape(5, 3, 2)
    first = _metadata(
        0,
        [_request_metadata("request", 0, 4, 0, [])],
        {},
    )

    output = _process_output(
        worker,
        first,
        logical[:4],
        ["request"],
        np.array([0]),
    )

    assert output is not None
    np.testing.assert_array_equal(output["request"].rows, logical[:4])
    assert worker._requests["request"].pending_blocks[0][0] == 0

    block_hash = b"a" * 32
    second = _metadata(
        0,
        [_request_metadata("request", 4, 1, 4, [block_hash])],
        {},
    )
    output = _process_output(worker, second, logical[4:], ["request"], np.array([0]))

    assert output is not None
    np.testing.assert_array_equal(output["request"].rows, logical[4:])
    assert not worker._requests["request"].pending_blocks
    assert worker._store is not None
    np.testing.assert_array_equal(
        materialize_routed_experts(
            worker._store,
            routed_experts_keys([block_hash], "0"),
            shape_per_token=_SHAPE,
            dtype=_DTYPE,
        ),
        logical[:4],
    )
    worker.close()


def test_worker_releases_newly_keyed_blocks_before_capture():
    worker = _make_worker(1, max_num_batched_tokens=16)
    connector = _make_connector()
    block_hashes = [b"a" * 32]
    request = _scheduler_request("request", block_hashes, num_tokens=100)
    logical = np.arange(52 * 3 * 2, dtype=np.uint8).reshape(52, 3, 2)

    for token_start, num_tokens in [(0, 4), (4, 16), (20, 16)]:
        request.num_computed_tokens = token_start
        metadata = connector.build_connector_meta(
            _step_output([request.request_id], [token_start], [num_tokens]),
            {request.request_id: request},
        )
        _process_output(
            worker,
            metadata,
            logical[token_start : token_start + num_tokens],
            [request.request_id],
            np.array([0]),
            token_starts=(token_start,),
            num_tokens=(num_tokens,),
        )

    block_hashes.extend(bytes([value]) * 32 for value in range(1, 5))
    request.num_computed_tokens = 36
    metadata = connector.build_connector_meta(
        _step_output([request.request_id], [36], [16]),
        {request.request_id: request},
    )
    _process_output(
        worker,
        metadata,
        logical[36:52],
        [request.request_id],
        np.array([0]),
        token_starts=(36,),
        num_tokens=(16,),
    )

    state = worker._requests[request.request_id]
    assert [start for start, _ in state.pending_blocks] == [
        20,
        24,
        28,
        32,
        36,
        40,
        44,
        48,
    ]
    worker.close()


def test_worker_does_not_pin_unscheduled_prompt_blocks():
    worker = _make_worker(2, max_num_batched_tokens=16, max_store_blocks=4)
    connector = _make_connector()
    prompt_hashes = [bytes([value]) * 32 for value in range(4)]
    logical = np.arange(16 * 3 * 2, dtype=np.uint8).reshape(16, 3, 2)

    def run(requests, token_counts, rows):
        token_starts = [request.num_computed_tokens for request in requests]
        metadata = connector.build_connector_meta(
            _step_output(
                [request.request_id for request in requests],
                token_starts,
                token_counts,
            ),
            {request.request_id: request for request in requests},
        )
        _process_output(
            worker,
            metadata,
            rows,
            [request.request_id for request in requests],
            np.zeros(len(requests), dtype=np.int32),
            token_starts=tuple(token_starts),
            num_tokens=tuple(token_counts),
        )
        for request, num_tokens in zip(requests, token_counts):
            request.num_computed_tokens += num_tokens

    first = _scheduler_request("first", prompt_hashes, num_tokens=17)
    first.num_computed_tokens = 0
    run([first], [16], logical)
    connector.request_finished(first)
    worker.begin_step(connector.build_connector_meta(_step_output([], [], []), {}))

    second = _scheduler_request("second", prompt_hashes, num_tokens=17)
    second.num_computed_tokens = 0
    other = _scheduler_request("other", [b"x" * 32], num_tokens=5)
    other.num_computed_tokens = 0
    run([second, other], [4, 4], np.concatenate((logical[:4], logical[4:8])))

    np.testing.assert_array_equal(
        materialize_routed_experts(
            worker._store,
            routed_experts_keys([b"x" * 32], "0"),
            shape_per_token=_SHAPE,
            dtype=_DTYPE,
        ),
        logical[4:8],
    )
    worker.close()


def test_worker_publishes_pending_block_without_forward():
    worker = _make_worker(1)
    _begin_step(
        worker,
        _metadata(
            0,
            [_request_metadata("request", 0, 1, 0, [])],
            {},
        ),
    )
    logical = np.arange(_BLOCK_SIZE * 3 * 2, dtype=np.uint8).reshape(_BLOCK_SIZE, 3, 2)
    assert worker._buffer is not None
    worker._requests["request"].pending_blocks = [
        (0, worker._buffer.retain_block(logical))
    ]
    block_hash = b"a" * 32

    _begin_step(worker, _metadata(0, [], {}, {"request": [block_hash]}))

    assert not worker._requests["request"].pending_blocks
    assert worker._store is not None
    np.testing.assert_array_equal(
        materialize_routed_experts(
            worker._store,
            routed_experts_keys([block_hash], "0"),
            shape_per_token=_SHAPE,
            dtype=_DTYPE,
        ),
        logical,
    )
    worker.close()


def test_worker_releases_unscheduled_request_blocks_before_capture():
    worker = _make_worker(2, 20, max_concurrent_batches=1)
    logical = np.arange(48 * 3 * 2, dtype=np.uint8).reshape(48, 3, 2)
    prompt_hashes = [b"a" * 32, b"b" * 32]
    prompt = _metadata(
        0,
        [
            _request_metadata("first", 0, 4, 0, prompt_hashes[:1]),
            _request_metadata("second", 0, 4, 0, prompt_hashes[1:]),
        ],
        {},
    )
    _process_output(
        worker,
        prompt,
        logical[:8],
        ["first", "second"],
        np.zeros(2, dtype=np.int32),
        np.zeros(2, dtype=np.int32),
    )

    first_decode = _metadata(
        0,
        [_request_metadata("first", 4, 20, 0, [])],
        {},
    )
    _process_output(
        worker,
        first_decode,
        logical[8:28],
        ["first"],
        np.zeros(1, dtype=np.int32),
        np.zeros(1, dtype=np.int32),
    )
    assert len(worker._requests["first"].pending_blocks) == 5

    first_hashes = [bytes([value]) * 32 for value in range(2, 7)]
    second_decode = _metadata(
        0,
        [_request_metadata("second", 4, 20, 0, [])],
        {},
        {"first": first_hashes},
    )
    _process_output(
        worker,
        second_decode,
        logical[28:48],
        ["second"],
        np.zeros(1, dtype=np.int32),
        np.zeros(1, dtype=np.int32),
    )

    assert not worker._requests["first"].pending_blocks
    assert len(worker._requests["second"].pending_blocks) == 5
    worker.close()


def test_worker_does_not_rematerialize_emitted_rows(monkeypatch):
    worker = _make_worker(1)
    hashes = [b"a" * 32, b"b" * 32]
    logical = np.arange(8 * 3 * 2, dtype=np.uint8).reshape(8, 3, 2)

    first = _metadata(
        0,
        [_request_metadata("request", 0, 4, 0, hashes)],
        {},
    )
    output = _process_output(worker, first, logical[:4], ["request"], np.array([0]))
    assert output is not None

    assert worker._store is not None
    get_concatenated = Mock(wraps=worker._store.get_concatenated)
    monkeypatch.setattr(worker._store, "get_concatenated", get_concatenated)
    second = _metadata(
        0,
        # Async scheduling may build this before the scheduler consumes first.
        [_request_metadata("request", 4, 4, 0, [])],
        {},
    )
    output = _process_output(worker, second, logical[4:], ["request"], np.array([0]))

    assert output is not None
    np.testing.assert_array_equal(output["request"].rows, logical[4:])
    get_concatenated.assert_not_called()
    worker.close()


def test_worker_resumes_from_scheduler_emit_boundary():
    worker = _make_worker(1)
    logical = np.arange(5 * 3 * 2, dtype=np.uint8).reshape(5, 3, 2)
    resumed = _metadata(
        0,
        [_request_metadata("request", 4, 1, 4, [b"a" * 32])],
        {},
    )

    output = _process_output(worker, resumed, logical[4:], ["request"], np.array([0]))

    assert output["request"].token_start == 4
    np.testing.assert_array_equal(output["request"].rows, logical[4:])
    assert worker._requests["request"].emit_cursor == 5
    worker.close()


def test_worker_emits_mid_block_chunked_prefill():
    worker = _make_worker(1)
    logical = np.arange(3 * 3 * 2, dtype=np.uint8).reshape(3, 3, 2)

    first = _metadata(
        0,
        [_request_metadata("request", 0, 2, 0, [])],
        {},
    )
    output = _process_output(
        worker,
        first,
        logical[:2],
        ["request"],
        np.array([0]),
        np.zeros(1, dtype=np.int32),
    )
    assert output is not None and not output

    second = _metadata(
        0,
        [_request_metadata("request", 2, 1, 0, [])],
        {},
    )
    output = _process_output(worker, second, logical[2:], ["request"], np.array([0]))

    np.testing.assert_array_equal(output["request"].rows, logical)
    worker.close()


@pytest.mark.parametrize("emit_start", [0, 5])
@pytest.mark.parametrize("token_end", [7, 8, 10])
def test_worker_emits_published_blocks_with_unkeyed_rows(token_end, emit_start):
    worker = _make_worker(1)
    logical = np.arange(token_end * 6, dtype=np.uint8).reshape(token_end, *_SHAPE)

    first = _metadata(
        0,
        [_request_metadata("request", 0, 6, emit_start, [b"a" * 32])],
        {},
    )
    output = _process_output(
        worker,
        first,
        logical[:6],
        ["request"],
        np.array([0]),
        np.zeros(1, dtype=np.int32),
    )
    assert output is not None and not output

    second = _metadata(
        0,
        [_request_metadata("request", 6, token_end - 6, emit_start, [])],
        {},
    )
    output = _process_output(worker, second, logical[6:], ["request"], np.array([0]))

    np.testing.assert_array_equal(output["request"].rows, logical[emit_start:])
    worker.close()


def test_worker_output_does_not_alias_released_tail_buffer():
    worker = _make_worker(1)
    logical = np.arange(4 * 3 * 2, dtype=np.uint8).reshape(4, 3, 2)
    first = _metadata(
        0,
        [_request_metadata("request", 0, 2, 0, [b"a" * 32])],
        {},
    )
    _process_output(
        worker,
        first,
        logical[:2],
        ["request"],
        np.array([0]),
        np.zeros(1, dtype=np.int32),
    )
    second = _metadata(
        0,
        [_request_metadata("request", 2, 2, 0, [])],
        {},
    )

    output = _process_output(worker, second, logical[2:], ["request"], np.array([0]))
    emitted = output["request"].rows
    expected = logical.copy()

    replacement = np.full_like(logical, 99)
    reuse = _metadata(
        0,
        [_request_metadata("reuse", 0, 4, 0, [b"b" * 32])],
        {},
    )
    _process_output(
        worker,
        reuse,
        replacement,
        ["reuse"],
        np.array([0]),
        np.zeros(1, dtype=np.int32),
    )

    np.testing.assert_array_equal(emitted, expected)
    worker.close()


def test_worker_merges_block_hash_deltas():
    worker = _make_worker(1)
    _begin_step(
        worker,
        _metadata(
            0,
            [_request_metadata("request", 0, 1, 0, [b"a" * 32, b"b" * 32])],
            {},
        ),
    )
    _begin_step(
        worker,
        _metadata(
            0,
            [
                _request_metadata(
                    "request",
                    1,
                    1,
                    0,
                    [b"c" * 32],
                )
            ],
            {},
        ),
    )

    assert worker._requests["request"].aux_output_keys == [
        "vllm-artifact/0/" + (b"a" * 32).hex(),
        "vllm-artifact/0/" + (b"b" * 32).hex(),
        "vllm-artifact/0/" + (b"c" * 32).hex(),
    ]
    worker.close()


def test_worker_finish_publishes_keyed_block_and_discards_request_state():
    worker = _make_worker(1)
    logical = np.arange(2 * _BLOCK_SIZE * 3 * 2, dtype=np.uint8).reshape(
        2 * _BLOCK_SIZE, 3, 2
    )
    running = _metadata(
        0,
        [_request_metadata("request", 0, len(logical), 0, [])],
        {},
    )
    _process_output(
        worker,
        running,
        logical,
        ["request"],
        np.array([0]),
        np.array([0]),
    )
    block_hash = b"a" * 32

    _begin_step(
        worker,
        _metadata(
            0,
            [],
            {"request": [block_hash]},
        ),
    )

    assert "request" not in worker._requests
    assert worker._buffer is not None
    assert "request" not in worker._buffer._requests
    assert worker._store is not None
    np.testing.assert_array_equal(
        materialize_routed_experts(
            worker._store,
            routed_experts_keys([block_hash], "0"),
            shape_per_token=_SHAPE,
            dtype=_DTYPE,
        ),
        logical[:_BLOCK_SIZE],
    )
    worker.close()


def test_worker_fails_when_cached_aux_output_is_missing():
    worker = _make_worker(1)
    worker._generation = 0
    metadata = _metadata(
        0,
        [
            _request_metadata(
                "request",
                8,
                1,
                0,
                [b"a" * 32, b"b" * 32],
            )
        ],
        {},
    )

    with pytest.raises(BlockObjectStoreError, match="does not exist"):
        _process_output(
            worker,
            metadata,
            np.zeros((1, *_SHAPE), dtype=_DTYPE),
            ["request"],
            np.array([0]),
        )
    worker.close()


def test_store_grows_with_a_warning_when_every_object_is_referenced():
    store = _make_store(max_bytes=6, object_nbytes=3)
    store.put([BlockObject("unused", b"uuu"), BlockObject("kept", b"kkk")])
    store.put([], retain_keys=["kept"])

    with patch.object(store_module.logger, "warning") as warning:
        store.put([BlockObject("first", b"111"), BlockObject("second", b"222")])

    warning.assert_called_once()
    assert store.get_concatenated(["kept", "first", "second"]) == b"kkk111222"
    with pytest.raises(BlockObjectStoreError, match="does not exist"):
        store.get_concatenated(["unused"])
    store.close()


def test_store_lru_and_immutable_put():
    store = _make_store(max_bytes=8)
    store.put([BlockObject("first", b"1111"), BlockObject("second", b"2222")])
    assert store.get_concatenated(["first"]) == b"1111"

    store.put([BlockObject("first", b"1111"), BlockObject("third", b"3333")])

    assert store.get_concatenated(["first", "third"]) == b"11113333"
    with pytest.raises(BlockObjectStoreError, match="does not exist"):
        store.get_concatenated(["second"])
    store.close()


def test_store_replaces_only_unreferenced_aux_outputs():
    store = _make_store(max_bytes=8)
    store.put([BlockObject("block", b"1111")], retain_keys=["block"])
    store.put([], release_keys=["block"])
    store.put([BlockObject("block", b"2222")], retain_keys=["block"])
    assert store.get_concatenated(["block"]) == b"2222"

    store.put([BlockObject("block", b"3333")])
    assert store.get_concatenated(["block"]) == b"2222"
    store.close()


def test_store_does_not_evict_referenced_aux_outputs():
    store = _make_store(max_bytes=8)
    store.put([BlockObject("first", b"1111"), BlockObject("second", b"2222")])
    store.put([], retain_keys=["first"])
    store.put([], retain_keys=["first"], release_keys=["first"])

    store.put([BlockObject("third", b"3333")])

    assert store.get_concatenated(["first", "third"]) == b"11113333"
    with pytest.raises(BlockObjectStoreError, match="does not exist"):
        store.get_concatenated(["second"])
    store.put([], release_keys=["first"])
    store.close()


def test_store_eviction_does_not_rescan_referenced_keys():
    hashes = 0

    class CountingKey(str):
        def __hash__(self):
            nonlocal hashes
            hashes += 1
            return super().__hash__()

    store = _make_store(max_bytes=4 * 1000)
    referenced = [CountingKey(f"referenced-{i}") for i in range(900)]
    store.put([BlockObject(key, b"rrrr") for key in referenced], retain_keys=referenced)
    old = [f"old-{i}" for i in range(100)]
    store.put([BlockObject(key, b"oooo") for key in old])
    hashes = 0

    for i in range(100):
        store.put([BlockObject(f"new-{i}", b"nnnn")])

    assert hashes < len(referenced)
    assert store.get_concatenated(referenced) == b"rrrr" * 900
    for key in old:
        with pytest.raises(BlockObjectStoreError):
            store.get_concatenated([key])
    store.close()


def test_store_terminal_put_preserves_tail_first_eviction_order():
    store = _make_store(max_bytes=8)
    keys = ["first", "second", "third"]
    store.put(
        [BlockObject("first", b"1111"), BlockObject("second", b"2222")],
        retain_keys=keys,
    )

    store.put(
        [BlockObject("third", b"3333")],
        release_keys=reversed(keys),
    )

    assert store.get_concatenated(keys[:2]) == b"11112222"
    with pytest.raises(BlockObjectStoreError, match="does not exist"):
        store.get_concatenated(["third"])
    store.close()


def test_store_terminal_put_orders_survivors_for_later_eviction():
    store = _make_store(max_bytes=12)
    keys = ["first", "second", "third"]
    store.put(
        [BlockObject("first", b"1111"), BlockObject("second", b"2222")],
        retain_keys=keys,
    )

    store.put(
        [BlockObject("third", b"3333")],
        release_keys=reversed(keys),
    )
    store.put([BlockObject("fourth", b"4444")])

    assert store.get_concatenated(["first", "second", "fourth"]) == b"111122224444"
    with pytest.raises(BlockObjectStoreError, match="does not exist"):
        store.get_concatenated(["third"])
    store.close()


def test_store_terminal_put_keeps_a_shared_incoming_key():
    store = _make_store(max_bytes=8)
    keys = ["first", "second", "third"]
    store.put(
        [BlockObject("first", b"1111"), BlockObject("second", b"2222")],
        retain_keys=(*keys, "third"),
    )

    store.put(
        [BlockObject("third", b"3333")],
        release_keys=reversed(keys),
    )

    assert store.get_concatenated(["first", "third"]) == b"11113333"
    with pytest.raises(BlockObjectStoreError, match="does not exist"):
        store.get_concatenated(["second"])
    store.put([], release_keys=["third"])
    store.close()


def test_store_rejects_access_after_close():
    store = _make_store(max_bytes=8)
    store.close()

    with pytest.raises(RuntimeError, match="closed"):
        store.put([BlockObject("first", b"1111")])
    with pytest.raises(RuntimeError, match="closed"):
        store.get_concatenated(["first"])


def test_store_reuses_evicted_slot_without_moving_live_objects():
    store = _make_store(max_bytes=12)
    store.put(
        [
            BlockObject("first", b"1111"),
            BlockObject("second", b"2222"),
            BlockObject("third", b"3333"),
        ]
    )
    assert store.get_concatenated(["second"]) == b"2222"
    store.put([BlockObject("fourth", b"4444")])

    assert store.get_concatenated(["second", "third", "fourth"]) == b"222233334444"
    store.close()


def _scheduler_request(
    request_id: str,
    block_hashes: list[bytes],
    *,
    num_tokens: int = 10,
    num_output_tokens: int = 1,
    prompt_start: int = 0,
):
    return _SchedulerRequest(
        request_id=request_id,
        block_hashes=block_hashes,
        num_tokens=num_tokens,
        num_output_tokens=num_output_tokens,
        num_computed_tokens=num_tokens,
        sampling_params=SimpleNamespace(routed_experts_prompt_start=prompt_start),
    )


def _step_output(
    request_ids: list[str], token_starts: list[int], token_counts: list[int]
) -> SchedulerOutput:
    output = SchedulerOutput.make_empty()
    output.scheduled_cached_reqs = CachedRequestData(
        req_ids=request_ids,
        new_token_ids=[[] for _ in request_ids],
        new_block_ids=[None for _ in request_ids],
        num_computed_tokens=token_starts,
        num_output_tokens=[0 for _ in request_ids],
    )
    output.num_scheduled_tokens = dict(zip(request_ids, token_counts, strict=True))
    output.total_num_scheduled_tokens = sum(token_counts)
    return output


def test_scheduler_connector_builds_worker_metadata_and_forwards_output():
    connector = _make_connector()
    request = _scheduler_request("request", [b"a" * 32], num_tokens=5)
    request.num_computed_tokens = 0
    scheduler_output = _step_output([request.request_id], [0], [4])

    metadata = connector.build_connector_meta(
        scheduler_output, {request.request_id: request}
    )

    assert metadata.generation == 0
    assert metadata.requests == {request.request_id: 4}
    assert list(metadata.block_hashes[request.request_id]) == [b"a" * 32]

    routing = np.arange(4 * 3 * 2, dtype=np.uint8).reshape(4, 3, 2)
    output = {"request": AuxRequestOutput(0, routing)}
    request.num_computed_tokens = 4
    np.testing.assert_array_equal(connector.take_output(request, output), routing)


@pytest.mark.parametrize("finish", [False, True], ids=["hash-only-update", "finish"])
def test_scheduler_connector_sends_only_computed_hashes_off_schedule(finish):
    connector = _make_connector()
    request = _scheduler_request("request", [b"a" * 32], num_tokens=9)
    request.num_computed_tokens = 0
    requests = {request.request_id: request}
    metadata = connector.build_connector_meta(
        _step_output([request.request_id], [0], [4]), requests
    )
    assert list(metadata.block_hashes[request.request_id]) == [b"a" * 32]

    request.block_hashes.append(b"b" * 32)
    request.num_computed_tokens = 7
    if finish:
        connector.request_finished(request)
    metadata = connector.build_connector_meta(_step_output([], [], []), requests)
    assert request.request_id not in metadata.block_hashes
    assert metadata.finished_requests == ((request.request_id,) if finish else ())

    if not finish:
        request.num_computed_tokens = 8
        metadata = connector.build_connector_meta(_step_output([], [], []), requests)
        assert list(metadata.block_hashes[request.request_id]) == [b"b" * 32]


def test_scheduler_starts_worker_output_at_requested_prompt_token():
    connector = _make_connector()
    request = _scheduler_request(
        "request",
        [b"a" * 32],
        num_tokens=4,
        num_output_tokens=0,
        prompt_start=2,
    )

    metadata = connector.build_connector_meta(
        _step_output([request.request_id], [0], [4]),
        {request.request_id: request},
    )

    assert metadata.requests == {request.request_id: 2}

    # A P/D prefiller cuts its prompt short of the last token, which can pass
    # the requested start; the rows then start at the end of the cut prompt.
    connector = _make_connector()
    request = _scheduler_request(
        "cut", [b"a" * 32], num_tokens=3, num_output_tokens=0, prompt_start=4
    )
    metadata = connector.build_connector_meta(
        _step_output([request.request_id], [0], [3]),
        {request.request_id: request},
    )
    assert metadata.requests == {request.request_id: 3}


def test_scheduler_connector_preserves_request_finish_order():
    connector = _make_connector()
    first = _scheduler_request("first", [b"a" * 32])
    second = _scheduler_request("second", [b"b" * 32])
    connector.build_connector_meta(
        _step_output([first.request_id, second.request_id], [0, 0], [0, 0]),
        {first.request_id: first, second.request_id: second},
    )
    connector.request_finished(second)
    connector.request_finished(first)

    metadata = connector.build_connector_meta(_step_output([], [], []), {})

    assert metadata.finished_requests == (second.request_id, first.request_id)
    assert not metadata.block_hashes


def test_worker_preemption_terminal_keeps_inflight_hashes_for_publish():
    worker = _make_worker(1)
    block_hashes = [b"a" * 32, b"b" * 32]
    logical = np.arange(2 * _BLOCK_SIZE * 3 * 2, dtype=np.uint8).reshape(
        2 * _BLOCK_SIZE, 3, 2
    )
    first = _metadata(
        0,
        [
            _request_metadata(
                "request",
                0,
                _BLOCK_SIZE,
                0,
                block_hashes[:1],
            )
        ],
        {},
    )
    _process_output(
        worker,
        first,
        logical[:_BLOCK_SIZE],
        ["request"],
        np.array([0]),
    )
    inflight = _metadata(
        0,
        [
            _request_metadata(
                "request",
                _BLOCK_SIZE,
                _BLOCK_SIZE,
                0,
                block_hashes[1:],
            )
        ],
        {},
    )
    _process_output(
        worker,
        inflight,
        logical[_BLOCK_SIZE:],
        ["request"],
        np.array([0]),
        np.zeros(1, dtype=np.int32),
        token_starts=(_BLOCK_SIZE,),
        num_tokens=(_BLOCK_SIZE,),
    )
    _begin_step(
        worker,
        _metadata(
            0,
            [],
            {"request": []},
        ),
    )

    assert worker._store is not None
    np.testing.assert_array_equal(
        materialize_routed_experts(
            worker._store,
            routed_experts_keys(block_hashes[:1], "0"),
            shape_per_token=_SHAPE,
            dtype=_DTYPE,
        ),
        logical[:_BLOCK_SIZE],
    )
    np.testing.assert_array_equal(
        materialize_routed_experts(
            worker._store,
            routed_experts_keys(block_hashes[1:], "0"),
            shape_per_token=_SHAPE,
            dtype=_DTYPE,
        ),
        logical[_BLOCK_SIZE:],
    )
    worker.close()


def test_worker_releases_terminal_pins_before_same_step_publish():
    worker = _make_worker(2, max_store_blocks=1)
    victim_hash = b"a" * 32
    producer_hash = b"b" * 32
    victim_rows = np.zeros((_BLOCK_SIZE, *_SHAPE), dtype=_DTYPE)
    producer_rows = np.ones((_BLOCK_SIZE, *_SHAPE), dtype=_DTYPE)
    running = _metadata(
        0,
        [
            _request_metadata("victim", 0, _BLOCK_SIZE, 0, [victim_hash]),
            _request_metadata("producer", 0, _BLOCK_SIZE, 0, []),
        ],
        {},
    )
    _process_output(
        worker,
        running,
        np.concatenate((victim_rows, producer_rows)),
        ["victim", "producer"],
        np.zeros(2, dtype=np.int32),
        np.zeros(2, dtype=np.int32),
    )

    _begin_step(
        worker,
        _metadata(
            0,
            [],
            {"victim": []},
            {"producer": [producer_hash]},
        ),
    )

    assert worker._store is not None
    np.testing.assert_array_equal(
        materialize_routed_experts(
            worker._store,
            routed_experts_keys([producer_hash], "0"),
            shape_per_token=_SHAPE,
            dtype=_DTYPE,
        ),
        producer_rows,
    )
    with pytest.raises(BlockObjectStoreError, match="does not exist"):
        worker._store.get_concatenated(routed_experts_keys([victim_hash], "0"))
    worker.close()


def test_terminal_request_publishes_hash_discovered_after_last_schedule():
    connector = _make_connector()
    worker = _make_worker(1)
    block_hashes: list[bytes] = []
    request = _scheduler_request("request", block_hashes, num_tokens=5)
    request.num_computed_tokens = 0
    metadata = connector.build_connector_meta(
        _step_output([request.request_id], [0], [4]),
        {request.request_id: request},
    )
    logical = np.arange(_BLOCK_SIZE * 3 * 2, dtype=np.uint8).reshape(_BLOCK_SIZE, 3, 2)

    _process_output(
        worker,
        metadata,
        logical,
        [request.request_id],
        np.array([0]),
        token_starts=(0,),
        num_tokens=(_BLOCK_SIZE,),
    )
    assert worker._requests[request.request_id].pending_blocks

    block_hash = b"a" * 32
    block_hashes.append(block_hash)
    request.num_computed_tokens = _BLOCK_SIZE
    connector.request_finished(request)
    cleanup = connector.build_connector_meta(_step_output([], [], []), {})
    worker.begin_step(cleanup)

    assert worker._store is not None
    np.testing.assert_array_equal(
        materialize_routed_experts(
            worker._store,
            routed_experts_keys([block_hash], "0"),
            shape_per_token=_SHAPE,
            dtype=_DTYPE,
        ),
        logical,
    )
    worker.close()


def test_scheduler_connector_recreates_preempted_request_state():
    connector = _make_connector()
    request = _scheduler_request("request", [b"a" * 32], num_tokens=5)
    connector.build_connector_meta(
        _step_output([request.request_id], [0], [4]),
        {request.request_id: request},
    )
    connector.request_finished(request)
    cleanup = connector.build_connector_meta(
        _step_output([], [], []),
        {request.request_id: request},
    )
    assert request.request_id in cleanup.finished_requests
    assert request.request_id not in cleanup.block_hashes

    resumed = connector.build_connector_meta(
        _step_output([request.request_id], [0], [4]),
        {request.request_id: request},
    )
    assert list(resumed.block_hashes[request.request_id]) == [b"a" * 32]


def test_scheduler_consumes_ordered_stale_aux_outputs():
    connector = _make_connector()
    request = _scheduler_request("request", [], num_tokens=6)
    connector.build_connector_meta(
        _step_output([request.request_id], [0], [4]),
        {request.request_id: request},
    )
    first_rows = np.arange(4 * 3 * 2, dtype=np.uint8).reshape(4, 3, 2)
    second_rows = np.arange(4 * 3 * 2, dtype=np.uint8).reshape(4, 3, 2) + 40
    first = {"request": AuxRequestOutput(0, first_rows)}
    second = {"request": AuxRequestOutput(4, second_rows)}
    connector.request_finished(request)

    request.num_tokens = 5
    np.testing.assert_array_equal(connector.take_output(request, first), first_rows)
    request.num_tokens = 6
    np.testing.assert_array_equal(
        connector.take_output(request, second), second_rows[:1]
    )


def test_scheduler_rejects_stale_output_without_aux_outputs():
    connector = _make_connector()
    request = _scheduler_request("request", [], num_tokens=1)
    connector.build_connector_meta(
        _step_output([request.request_id], [0], [1]),
        {request.request_id: request},
    )

    with pytest.raises(
        AssertionError, match="auxiliary output worker output is missing"
    ):
        connector.take_output(
            request,
            {},
        )


def test_scheduler_rejects_missing_accepted_aux_output_rows():
    connector = _make_connector()
    request = _scheduler_request("request", [], num_tokens=2)
    connector.build_connector_meta(
        _step_output([request.request_id], [0], [1]),
        {request.request_id: request},
    )
    output = {
        "request": AuxRequestOutput(
            0,
            np.empty((0, *_SHAPE), dtype=_DTYPE),
        )
    }

    with pytest.raises(AssertionError, match="invalid token range"):
        connector.take_output(request, output)


def test_scheduler_rejects_aux_output_past_finished_request():
    connector = _make_connector()
    request = _scheduler_request("request", [], num_tokens=1)
    request.finished = True
    connector.build_connector_meta(
        _step_output([request.request_id], [0], [1]),
        {request.request_id: request},
    )
    output = {
        "request": AuxRequestOutput(
            1,
            np.empty((0, *_SHAPE), dtype=_DTYPE),
        )
    }

    with pytest.raises(
        AssertionError, match="finished auxiliary output output has no accepted"
    ):
        connector.take_output(request, output)


@pytest.mark.parametrize("chunk_size", [2, 4])
@pytest.mark.parametrize("max_tokens", [1, 2])
def test_prompt_end_offset_through_worker_and_scheduler(chunk_size, max_tokens):
    """Omit prompt R3 without losing the empty first output or later decode rows."""
    connector = _make_connector()
    worker = _make_worker(1)
    request = _scheduler_request(
        "request", [b"a" * 32], num_tokens=4, num_output_tokens=0, prompt_start=4
    )
    rows = np.arange(5 * 3 * 2, dtype=_DTYPE).reshape(5, *_SHAPE)
    try:
        for start in range(0, 4, chunk_size):
            metadata = connector.build_connector_meta(
                _step_output([request.request_id], [start], [chunk_size]),
                {request.request_id: request},
            )
            output = _process_output(
                worker,
                metadata,
                rows[start : start + chunk_size],
                [request.request_id],
                np.array([0]),
                num_sampled=np.array([int(start + chunk_size == 4)]),
                token_starts=(start,),
                num_tokens=(chunk_size,),
            )
            if start + chunk_size < 4:
                assert output == {}
        request.num_tokens = 5
        request.num_output_tokens = 1
        request.finished = max_tokens == 1
        result = connector.take_output(request, output)
        np.testing.assert_array_equal(result, rows[:0])

        if max_tokens == 2:
            metadata = connector.build_connector_meta(
                _step_output([request.request_id], [4], [1]),
                {request.request_id: request},
            )
            output = _process_output(
                worker,
                metadata,
                rows[4:],
                [request.request_id],
                np.array([0]),
                token_starts=(4,),
                num_tokens=(1,),
            )
            request.num_tokens = 6
            request.finished = True
            np.testing.assert_array_equal(
                connector.take_output(request, output), rows[4:]
            )
    finally:
        worker.close()


@pytest.mark.parametrize("num_keys", [0, 2])
@pytest.mark.parametrize(
    "steps",
    [
        [(5, 6, 0, 1), (6, 7, 0, 1), (7, 8, 0, 1), (8, 9, 0, 1)],
        [(5, 10, 0, 1)],
        [(5, 7, 0, 0), (7, 10, 0, 1), (10, 11, 0, 1)],
        [(5, 6, 0, 0), (6, 7, 0, 0), (7, 8, 0, 1), (8, 9, 0, 1)],
        [(6, 7, 0, 0), (7, 13, 0, 1)],
        [(5, 7, 0, 0), (7, 11, 4, 0), (7, 10, 0, 1)],
    ],
    ids=["decode", "one-step", "chunked", "within-block", "past-blocks", "rejected"],
)
def test_worker_emits_initial_partial_block(steps, num_keys):
    """KV loaded up to mid-block: that block's rows go to the request alone."""
    worker = _make_worker(1)
    rows = np.arange(13 * 6, dtype=_DTYPE).reshape(13, *_SHAPE)
    keys = [bytes([index]) * 32 for index in range(num_keys)]
    emit = 6
    try:
        for start, end, rejected, sampled in steps:
            step = _metadata(
                0, [_request_metadata("request", start, end - start, emit, keys)], {}
            )
            keys = []
            output = _process_output(
                worker,
                step,
                rows[start:end],
                ["request"],
                np.array([rejected]),
                np.array([sampled], dtype=np.int32),
            )
            if not sampled:
                assert not output
                continue
            assert output["request"].token_start == emit
            np.testing.assert_array_equal(output["request"].rows, rows[emit:end])
            emit = max(emit, end)
    finally:
        worker.close()


def test_scheduler_connector_sends_each_block_hash_once():
    connector = _make_connector()
    request = _scheduler_request("request", [b"a" * 32, b"b" * 32], num_tokens=12)
    scheduler_output = _step_output([request.request_id], [0], [4])

    first = connector.build_connector_meta(
        scheduler_output, {request.request_id: request}
    )
    request.block_hashes.append(b"c" * 32)
    second = connector.build_connector_meta(
        _step_output([request.request_id], [4], [4]),
        {request.request_id: request},
    )
    third = connector.build_connector_meta(
        _step_output([request.request_id], [8], [4]),
        {request.request_id: request},
    )

    assert list(first.block_hashes[request.request_id]) == [b"a" * 32, b"b" * 32]
    assert list(second.block_hashes[request.request_id]) == [b"c" * 32]
    assert request.request_id not in third.block_hashes


def test_scheduler_connector_sends_unscheduled_hash_update():
    connector = _make_connector()
    request = _scheduler_request("request", [b"a" * 32], num_tokens=4)
    connector.build_connector_meta(
        _step_output([request.request_id], [0], [4]),
        {request.request_id: request},
    )

    request.block_hashes.append(b"b" * 32)
    request.num_tokens = 9
    request.num_computed_tokens = 8
    metadata = connector.build_connector_meta(
        _step_output([], [], []),
        {request.request_id: request},
    )

    assert not metadata.requests
    assert list(metadata.block_hashes[request.request_id]) == [b"b" * 32]


def test_scheduler_connector_reset_derives_emit_start_from_request():
    connector = _make_connector()
    request = _scheduler_request("request", [b"a" * 32], num_tokens=5)
    request.num_computed_tokens = 0
    before_reset = connector.build_connector_meta(
        _step_output([request.request_id], [0], [4]),
        {request.request_id: request},
    )
    assert list(before_reset.block_hashes[request.request_id]) == [b"a" * 32]

    connector.reset()
    empty = connector.build_connector_meta(
        _step_output([], [], []),
        {request.request_id: request},
    )
    assert not empty.block_hashes
    request.num_computed_tokens = 4
    scheduler_output = _step_output([request.request_id], [4], [1])
    metadata = connector.build_connector_meta(
        scheduler_output, {request.request_id: request}
    )

    assert metadata.generation == 1
    assert metadata.requests[request.request_id] == 4
    assert list(metadata.block_hashes[request.request_id]) == [b"a" * 32]


_HASHES = [bytes([index]) * 32 for index in range(4)]


def _kv_cache_metadata(connector: InlineAuxOutputSchedulerConnector):
    metadata = connector.build_connector_meta(_step_output([], [], []), {})
    retained, released = metadata.retained_block_hashes, metadata.released_block_hashes
    return list(retained or ()), list(released or ())


def _finished_request_with_cached_blocks(num_blocks: int = 1):
    cached = {_HASHES[1]: [Mock()], _HASHES[3]: [Mock()]}
    connector = InlineAuxOutputSchedulerConnector(
        _kv_cache_manager(cached, 2, num_blocks), 2 * num_blocks
    )
    request = _SchedulerRequest(
        "request", list(_HASHES), 17, num_output_tokens=0, num_computed_tokens=16
    )
    connector.request_finished(request)
    assert _kv_cache_metadata(connector) == (_HASHES, [])
    return cached, connector, request


def _finish_empty_request(connector: InlineAuxOutputSchedulerConnector):
    connector.request_finished(_SchedulerRequest("empty", [], 1))
    return _kv_cache_metadata(connector)


@pytest.mark.parametrize(
    "max_bytes,kv_transfer_config,expected",
    [
        (None, None, 6),
        (
            None,
            KVTransferConfig(kv_connector="ExampleConnector", kv_role="kv_both"),
            12,
        ),
        (400, object(), 5),
        (1, None, 1),
    ],
    ids=["kv-cache", "kv-connector", "max-bytes", "max-bytes-floor"],
)
def test_retained_objects_follow_max_bytes(
    monkeypatch, max_bytes, kv_transfer_config, expected
):
    monkeypatch.setattr(
        connector_module, "resolve_kv_cache_block_sizes", lambda *_: (16, 8)
    )
    monkeypatch.setattr(
        connector_module, "get_routed_experts_bytes_per_token", lambda _: 10
    )
    vllm_config = SimpleNamespace(
        aux_output_config=SimpleNamespace(max_bytes=max_bytes),
        kv_transfer_config=kv_transfer_config,
    )
    kv_cache_config = SimpleNamespace(num_blocks=3)
    assert retained_objects(vllm_config, kv_cache_config) == (expected, 8)


@pytest.fixture
def four_kib_offload_pages(monkeypatch):
    """The CPU offload budgets below are sized for 4 KiB host pages; CPU offload
    aligns chunks to `mmap.PAGESIZE`, which is 64 KiB on some aarch64 hosts."""
    from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
    from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

    for spec in (CPUOffloadingSpec, TieringOffloadingSpec):
        monkeypatch.setattr(spec, "BLOCK_SIZE_ALIGNMENT", 4096)


def _offload_test_configs(
    kv_transfer_config: KVTransferConfig,
    *,
    num_gpu_blocks: int = 4,
    bytes_per_block: int = 4096,
    block_size: int = 16,
    world_size: int = 1,
    enable_prefix_caching: bool = True,
):
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheConfig,
        KVCacheGroup,
        KVCacheTensor,
        ManagerConfig,
    )

    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.bfloat16,
    )
    group = KVCacheGroup(
        kv_cache_specs={"layer0": spec},
        manager_config=ManagerConfig(
            manager_cls=FullAttentionManager,
            params=FullAttentionManager.Params(),
        ),
        block_size=block_size,
    )
    total_gpu_bytes = num_gpu_blocks * bytes_per_block
    kv_cache_config = KVCacheConfig(
        num_blocks=num_gpu_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=total_gpu_bytes,
                layers=["layer0"],
                layer_stride=total_gpu_bytes,
                block_stride=bytes_per_block,
            )
        ],
        kv_cache_groups=[group],
    )
    vllm_config = SimpleNamespace(
        aux_output_config=SimpleNamespace(max_bytes=None),
        kv_transfer_config=kv_transfer_config,
        cache_config=SimpleNamespace(
            enable_prefix_caching=enable_prefix_caching,
            block_size=block_size,
            prefix_caching_hash_algo="sha256",
            prefix_cache_retention_interval=None,
            prefix_match_unit=None,
            cache_dtype="auto",
            kv_cache_layout="NHD",
        ),
        parallel_config=SimpleNamespace(
            world_size=world_size,
            local_world_size=world_size,
            tensor_parallel_size=world_size,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            max_dcp_size=1,
            data_parallel_index=0,
            data_parallel_size=1,
            data_parallel_rank_local=0,
            rank=0,
            distributed_executor_backend="mp",
        ),
        model_config=SimpleNamespace(
            use_mla=False,
            model="test-model",
            dtype=torch.bfloat16,
            max_model_len=1024,
        ),
        kv_events_config=None,
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    return vllm_config, as_single_stage(kv_cache_config)


@pytest.mark.parametrize(
    "extra_config,expected_objects",
    [
        # 4 GPU blocks * 2 = 8, plus 10 CPU chunks * 1 block = 18 blocks.
        ({"cpu_bytes_to_use": 10 * 4096}, 18),
        # 10 blocks fit into 5 chunks of 2 blocks each -> 8 + 10 = 18.
        ({"cpu_bytes_to_use": 10 * 4096, "blocks_per_chunk": 2}, 18),
        # TieringOffloadingSpec counts its primary CPU tier (secondary ignored).
        (
            {
                "spec_name": "TieringOffloadingSpec",
                "cpu_bytes_to_use": 10 * 4096,
                "secondary_tiers": [{"type": "fs", "root_dir": "/nonexistent"}],
            },
            18,
        ),
        # FSOffloadingSpec is a disk tier: 0 extra host objects (no RAM blowup).
        (
            {"spec_name": "FSOffloadingSpec", "root_dir": "/nonexistent"},
            8,
        ),
    ],
    ids=["cpu", "cpu-blocks-per-chunk", "tiering-cpu-primary", "fs-disk-zero"],
)
@pytest.mark.usefixtures("four_kib_offload_pages")
def test_retained_objects_size_for_offloading_connector_specs(
    extra_config, expected_objects
):
    transfer = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra_config,
    )
    vllm_config, kv_cache_config = _offload_test_configs(transfer)
    assert retained_objects(vllm_config, kv_cache_config) == (expected_objects, 16)


@pytest.mark.parametrize(
    "extra_config,world_size,enable_prefix_caching,expected_objects",
    [
        # 4 GPU * 2 = 8, plus (24 * 4096 // 2) / 4096 = 12 CPU blocks -> 20.
        ({"cpu_bytes_to_use": 24 * 4096}, 2, True, 20),
        # Per-rank override wins over server-wide budget: 8 + 6 = 14.
        (
            {
                "cpu_bytes_to_use": 24 * 4096,
                "cpu_bytes_to_use_per_rank": 6 * 4096,
            },
            2,
            True,
            14,
        ),
        # Explicit num_cpu_blocks override: 8 + 7 = 15.
        ({"cpu_bytes_to_use": 24 * 4096, "num_cpu_blocks": 7}, 2, True, 15),
        # Prefix caching disabled -> CPU offload inactive -> 8.
        ({"cpu_bytes_to_use": 24 * 4096}, 1, False, 8),
        # Disk backend must not size host RAM from disk capacity -> 8.
        (
            {
                "kv_offload_backend": "disk",
                "disk_path": "/nonexistent",
                "disk_capacity_bytes": 1000 * 4096,
            },
            1,
            True,
            8,
        ),
    ],
    ids=[
        "cpu-server-wide",
        "cpu-per-rank",
        "cpu-num-blocks",
        "prefix-cache-off",
        "disk-zero",
    ],
)
def test_retained_objects_size_for_simple_cpu_offload_connector(
    extra_config, world_size, enable_prefix_caching, expected_objects
):
    transfer = KVTransferConfig(
        kv_connector="SimpleCPUOffloadConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra_config,
    )
    vllm_config, kv_cache_config = _offload_test_configs(
        transfer,
        world_size=world_size,
        enable_prefix_caching=enable_prefix_caching,
    )
    assert retained_objects(vllm_config, kv_cache_config) == (expected_objects, 16)


@pytest.mark.usefixtures("four_kib_offload_pages")
def test_retained_objects_size_for_multi_connector():
    transfer = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "ExampleConnector", "kv_role": "kv_both"},
                {
                    "kv_connector": "OffloadingConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {"cpu_bytes_to_use": 10 * 4096},
                },
                {
                    "kv_connector": "SimpleCPUOffloadConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {"num_cpu_blocks": 5},
                },
            ]
        },
    )
    vllm_config, kv_cache_config = _offload_test_configs(transfer)
    # 4 GPU * 2 + 10 (OffloadingConnector) + 5 (SimpleCPUOffloadConnector) = 23.
    assert retained_objects(vllm_config, kv_cache_config) == (23, 16)


@pytest.mark.parametrize(
    "num_output_tokens,prompt_start",
    [(0, 17), (1, 0)],
    ids=["prompt-start", "resumed"],
)
def test_connector_hit_needs_rows_from_emit_start(num_output_tokens, prompt_start):
    connector = _make_connector()
    request = _SchedulerRequest("request", [], 17, num_output_tokens=num_output_tokens)
    request.sampling_params.routed_experts_prompt_start = prompt_start

    assert connector.max_cache_hit(request) == 16


def test_connector_forgets_loaded_blocks_once_evicted():
    cached: dict = {}
    connector = InlineAuxOutputSchedulerConnector(_kv_cache_manager(cached, 2, 1), 2)
    decode = _SchedulerRequest("decode", list(_HASHES), 17, num_output_tokens=0)
    decode.sampling_params.routed_experts_prompt_start = 16
    request = _SchedulerRequest("request", list(_HASHES), 17, num_output_tokens=0)
    blocks = {_HASHES[1]: [Mock()], _HASHES[3]: [Mock()]}

    assert connector.cap_external_hit(decode, 0, 16) == 16
    connector.request_loading(decode, 16)
    _finish_empty_request(connector)
    cached.update(blocks)
    assert connector.max_cache_hit(request) == 0

    cached.clear()
    connector.request_finished(decode)
    cached.update(blocks)
    assert connector.max_cache_hit(request) == 16


@pytest.mark.parametrize(
    "prompt_start,num_external,refused",
    [
        (0, 16, True),
        (0, 14, True),
        (16, 16, False),
        (16, 17, False),
        (15, 17, True),
        (0, 0, False),
    ],
    ids=[
        "missing-rows",
        "mid-block",
        "within-prompt-start",
        "whole-prompt-last-token",
        "whole-prompt-before-last-token",
        "no-external-hit",
    ],
)
def test_connector_warns_when_refusing_external_hit(
    prompt_start, num_external, refused
):
    connector = _make_connector()
    request = _SchedulerRequest("request", list(_HASHES), 17, num_output_tokens=0)
    request.sampling_params.routed_experts_prompt_start = prompt_start

    with patch.object(connector_module, "logger") as logger:
        num_loaded = connector.cap_external_hit(request, 0, num_external)

    assert num_loaded == (0 if refused else num_external)
    assert logger.warning_once.called == refused


def test_connector_keeps_mark_of_partly_loaded_block():
    cached = {_HASHES[0]: [Mock()], _HASHES[1]: [Mock()]}
    connector = InlineAuxOutputSchedulerConnector(_kv_cache_manager(cached), 0)
    decode = _SchedulerRequest("decode", list(_HASHES[:3]), 13, num_output_tokens=0)
    decode.sampling_params.routed_experts_prompt_start = 9
    request = _SchedulerRequest("request", list(_HASHES[:3]), 13, num_output_tokens=0)

    assert connector.cap_external_hit(decode, 8, 1) == 1
    connector.request_loading(decode, 9)
    _finish_empty_request(connector)
    cached[_HASHES[2]] = [Mock()]
    assert connector.max_cache_hit(request) == 8


def test_connector_marks_partly_computed_block_once_its_hash_exists():
    cached = {_HASHES[0]: [Mock()], _HASHES[1]: [Mock()]}
    connector = InlineAuxOutputSchedulerConnector(_kv_cache_manager(cached), 0)
    decode = _SchedulerRequest("decode", [_HASHES[0]], 7, num_computed_tokens=5)
    request = _SchedulerRequest("request", list(_HASHES[:2]), 9, num_output_tokens=0)
    connector.build_connector_meta(
        _step_output(["decode"], [5], [1]),
        {"decode": decode},  # type: ignore[dict-item]
    )
    decode.block_hashes.append(_HASHES[1])
    decode.num_tokens = 8
    rows = np.zeros((2, *_SHAPE), dtype=_DTYPE)
    connector.take_output(decode, {"decode": AuxRequestOutput(5, rows)})

    assert connector.max_cache_hit(request) == 4


def test_connector_releases_oldest_uncached_blocks_past_capacity():
    cached, connector, request = _finished_request_with_cached_blocks()
    assert _finish_empty_request(connector) == ([], [])
    assert connector.max_cache_hit(request) == 16

    del cached[_HASHES[3]]
    assert _finish_empty_request(connector) == ([], _HASHES[2:])
    assert connector.max_cache_hit(request) == 8

    del cached[_HASHES[1]]
    assert _finish_empty_request(connector) == ([], [])
    assert connector.max_cache_hit(request) == 8


def test_connector_releases_retained_blocks_on_reset():
    cached, connector, _ = _finished_request_with_cached_blocks()
    connector.reset()
    metadata = connector.build_connector_meta(_step_output([], [], []), {})
    assert metadata.generation == 1
    assert list(metadata.released_block_hashes) == _HASHES


def test_connector_keeps_pending_load_blocks_retained():
    cached, connector, request = _finished_request_with_cached_blocks()
    connector.request_loading(request, 16)
    cached.clear()
    assert _finish_empty_request(connector) == ([], [])

    connector.request_finished(request)
    assert _kv_cache_metadata(connector) == ([], _HASHES[:2])


def test_worker_retains_kv_cache_blocks_in_the_sending_generation():
    worker = _make_worker(1)
    store = worker._store
    assert isinstance(store, BlockObjectStore)
    keys = routed_experts_keys(_HASHES[:2], "0")
    step = _metadata(0, [], {})
    step.metadata.retained_block_hashes = PackedBlockHashes(b"".join(_HASHES[:2]), 32)
    _begin_step(worker, step)
    assert all(store._references[key] == 1 for key in keys)

    step = _metadata(0, [], {})
    step.metadata.released_block_hashes = PackedBlockHashes(_HASHES[0], 32)
    _begin_step(worker, step)
    assert keys[0] not in store._references

    step = _metadata(1, [], {})
    step.metadata.released_block_hashes = PackedBlockHashes(_HASHES[1], 32)
    _begin_step(worker, step)
    assert not store._references
