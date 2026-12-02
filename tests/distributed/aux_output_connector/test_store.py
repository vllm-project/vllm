# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading
from contextlib import nullcontext
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from vllm.distributed.aux_output_connector import connector as connector_module
from vllm.distributed.aux_output_connector import store as store_module
from vllm.distributed.aux_output_connector.connector import (
    AuxOutputConnectorMetadata,
    AuxOutputSchedulerConnector,
    AuxRequestOutput,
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
    AuxOutputWorkerConnector,
)
from vllm.distributed.kv_events import (
    MEDIUM_CPU,
    MEDIUM_GPU,
    BlockRemoved,
    BlockStored,
)
from vllm.v1.core.kv_cache_utils import maybe_convert_block_hash
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.outputs import ModelRunnerOutput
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
    block_pool = SimpleNamespace(
        get_cached_block=lambda block_hash, _: cached.get(block_hash),
        hash_block_size=_BLOCK_SIZE,
        kv_event_queue=[],
    )
    manager = SimpleNamespace(
        block_size=hashes_per_block * _BLOCK_SIZE, block_pool=block_pool
    )
    return SimpleNamespace(
        coordinator=SimpleNamespace(
            single_type_managers=[manager], scheduler_block_size=manager.block_size
        ),
        block_pool=block_pool,
        kv_cache_config=SimpleNamespace(num_blocks=num_blocks),
    )


def _make_connector():
    return AuxOutputSchedulerConnector(_kv_cache_manager({}), 0)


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
    aux_output_external_hit_limit: int | None = None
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


def _begin_step(worker: AuxOutputWorkerConnector, step: _WorkerStep) -> None:
    worker.begin_step(step.metadata)


def _make_worker(
    max_num_seqs: int,
    max_num_batched_tokens: int | None = None,
    max_concurrent_batches: int = 2,
    max_store_blocks: int | None = None,
) -> AuxOutputWorkerConnector:
    object_nbytes = _BLOCK_SIZE * int(np.prod(_SHAPE))
    store = _make_store(
        max_bytes=(
            1 << 20 if max_store_blocks is None else max_store_blocks * object_nbytes
        ),
        object_nbytes=object_nbytes,
    )
    worker = object.__new__(AuxOutputWorkerConnector)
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
    worker = object.__new__(AuxOutputWorkerConnector)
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


def test_next_step_does_not_consume_pending_output(monkeypatch):
    """begin_step must not wait for or consume an unconsumed step output."""
    event = Mock()
    monkeypatch.setattr(torch.cuda, "Event", lambda **kwargs: event)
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
        (None, [], 3),
    ],
    ids=["overlap", "gap", "unaligned-initial-capture"],
)
def test_logical_buffer_rejects_noncontiguous_capture(
    initial_start, initial_rows, invalid_start
):
    buffer = RoutedExpertsBuffer(np.dtype("uint8"), (1,), 4, 1, 4, 1)
    if initial_start is not None:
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
        np.zeros(2),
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
        np.zeros(1),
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
        np.zeros(1),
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


def test_worker_skips_initial_partial_block():
    worker = _make_worker(1)
    rows = np.arange(9 * 6, dtype=_DTYPE).reshape(9, *_SHAPE)
    try:
        for start in range(5, 9):
            emit = max(6, start)
            step = _metadata(0, [_request_metadata("decode", start, 1, emit, [])], {})
            output = _process_output(
                worker, step, rows[start : start + 1], ["decode"], np.array([0])
            )["decode"]
            assert output.token_start == emit
            np.testing.assert_array_equal(output.rows, rows[emit : start + 1])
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


def _kv_cache_metadata(connector: AuxOutputSchedulerConnector):
    metadata = connector.build_connector_meta(_step_output([], [], []), {})
    retained, released = metadata.retained_block_hashes, metadata.released_block_hashes
    return list(retained or ()), list(released or ())


def _finished_request_with_cached_blocks(num_blocks: int = 1):
    cached = {_HASHES[1]: [Mock()], _HASHES[3]: [Mock()]}
    connector = AuxOutputSchedulerConnector(
        _kv_cache_manager(cached, 2, num_blocks), 2 * num_blocks
    )
    request = _SchedulerRequest(
        "request", list(_HASHES), 17, num_output_tokens=0, num_computed_tokens=16
    )
    connector.request_finished(request)
    assert _kv_cache_metadata(connector) == (_HASHES, [])
    return cached, connector, request


def _finish_empty_request(connector: AuxOutputSchedulerConnector):
    connector.request_finished(_SchedulerRequest("empty", [], 1))
    return _kv_cache_metadata(connector)


@pytest.mark.parametrize(
    "max_bytes,kv_transfer_config,residency,expected,worker_expected",
    [
        (None, None, False, 6, 12),
        (None, object(), False, 12, 18),
        (400, object(), False, 5, 11),
        (1, None, False, 1, 7),
        (None, object(), True, 19, 19),
        (400, object(), True, 19, 19),
        (4000, object(), True, 50, 50),
    ],
    ids=[
        "kv-cache",
        "kv-connector",
        "max-bytes",
        "max-bytes-floor",
        "cpu-residency",
        "cpu-residency-small-max-bytes",
        "cpu-residency-large-max-bytes",
    ],
)
def test_retained_objects_follow_max_bytes(
    monkeypatch, max_bytes, kv_transfer_config, residency, expected, worker_expected
):
    """The worker's store also has room for one KV cache of rows in flight.
    With CPU residency, retention covers 2x the GPU blocks plus the CPU tier,
    and `max_bytes` can only raise it."""
    monkeypatch.setattr(
        connector_module, "resolve_kv_cache_block_sizes", lambda *_: (16, 8)
    )
    monkeypatch.setattr(
        connector_module, "get_routed_experts_bytes_per_token", lambda _: 10
    )
    monkeypatch.setattr(connector_module, "_cpu_tier_objects", lambda *_: 7)
    vllm_config = SimpleNamespace(
        aux_output_config=SimpleNamespace(max_bytes=max_bytes),
        kv_transfer_config=kv_transfer_config,
        aux_output_tracks_offload_residency=residency,
    )
    kv_cache_config = SimpleNamespace(num_blocks=3)
    assert retained_objects(vllm_config, kv_cache_config) == (expected, 8)
    assert retained_objects(vllm_config, kv_cache_config, include_active=True) == (
        worker_expected,
        8,
    )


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
    connector = AuxOutputSchedulerConnector(_kv_cache_manager(cached, 2, 1), 2)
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


def test_connector_keeps_mark_of_partly_loaded_block():
    cached = {_HASHES[0]: [Mock()], _HASHES[1]: [Mock()]}
    connector = AuxOutputSchedulerConnector(_kv_cache_manager(cached), 0)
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
    connector = AuxOutputSchedulerConnector(_kv_cache_manager(cached), 0)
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


def _event(event_type, medium, block_hash):
    block = maybe_convert_block_hash(block_hash)
    if event_type is BlockRemoved:
        return BlockRemoved([block], medium, group_idx=0)
    return BlockStored(
        block_hashes=[block],
        parent_block_hash=None,
        token_ids=[],
        block_size=_BLOCK_SIZE,
        lora_id=None,
        medium=medium,
        lora_name=None,
        group_idx=0,
    )


def _cpu_offload_case(num_blocks: int = 8):
    """A finished request whose two KV blocks of two hash blocks each are
    cached on the GPU, and stored in the CPU tier."""
    cached = {_HASHES[1]: [Mock()], _HASHES[3]: [Mock()]}
    connector = AuxOutputSchedulerConnector(
        _kv_cache_manager(cached, 2, num_blocks), 0, cpu_offload=True
    )
    request = _SchedulerRequest(
        "request", list(_HASHES), 17, num_output_tokens=0, num_computed_tokens=16
    )
    connector.request_finished(request)
    assert _kv_cache_metadata(connector) == (_HASHES, [])
    connector.update_kv_cache_events(
        [_event(BlockStored, MEDIUM_CPU, h) for h in (_HASHES[1], _HASHES[3])]
    )
    return cached, connector, request


def _evict_from_gpu(cached, connector):
    evicted = list(cached)
    cached.clear()
    connector.update_kv_cache_events(
        [_event(BlockRemoved, MEDIUM_GPU, h) for h in evicted]
    )


@pytest.mark.parametrize("release", ["cpu-eviction", "cpu-reset"])
def test_cpu_tier_keeps_routed_experts_of_gpu_evicted_blocks(release):
    cached, connector, request = _cpu_offload_case()
    _evict_from_gpu(cached, connector)
    assert _kv_cache_metadata(connector) == ([], [])
    assert connector.max_cache_hit(request) == 16

    if release == "cpu-eviction":
        connector.update_kv_cache_events(
            [_event(BlockRemoved, MEDIUM_CPU, h) for h in (_HASHES[1], _HASHES[3])]
        )
    else:
        connector.reset_connector_cache()
    assert _kv_cache_metadata(connector) == ([], _HASHES)
    assert connector.max_cache_hit(request) == 0


def test_pending_cpu_load_keeps_routed_experts_until_reset():
    cached, connector, request = _cpu_offload_case()
    connector.request_loading(request, 16)
    _evict_from_gpu(cached, connector)
    connector.update_kv_cache_events(
        [_event(BlockRemoved, MEDIUM_CPU, h) for h in (_HASHES[1], _HASHES[3])]
    )
    assert _kv_cache_metadata(connector) == ([], [])

    connector.reset()
    assert _kv_cache_metadata(connector) == ([], _HASHES)


def test_grace_queue_overflow_keeps_rows_of_a_block_held_again():
    """A GPU-evicted block waits in the grace queue for its CPU store event.
    If the GPU caches it again first, overflowing the queue keeps its rows."""
    hashes = _HASHES[:3]
    cached = {block_hash: [Mock()] for block_hash in hashes}
    connector = AuxOutputSchedulerConnector(
        _kv_cache_manager(cached, num_blocks=2), 0, cpu_offload=True
    )
    request = _SchedulerRequest(
        "request", list(hashes), 13, num_output_tokens=0, num_computed_tokens=12
    )
    connector.request_finished(request)
    assert _kv_cache_metadata(connector) == (hashes, [])

    cached.clear()
    connector.update_kv_cache_events(
        [_event(BlockRemoved, MEDIUM_GPU, h) for h in hashes[:2]]
    )
    cached[hashes[0]] = [Mock()]
    connector.update_kv_cache_events([_event(BlockRemoved, MEDIUM_GPU, hashes[2])])

    assert _kv_cache_metadata(connector) == ([], [])
    assert connector.max_cache_hit(request) == 12


def test_pending_rowless_load_keeps_its_mark_through_a_gpu_eviction():
    """A block loading from the CPU tier without rows stays marked when an
    older GPU copy of it is evicted, so it is never retained as having rows."""
    cached = {_HASHES[1]: [Mock()]}
    connector = AuxOutputSchedulerConnector(
        _kv_cache_manager(cached, 2, 8), 0, cpu_offload=True
    )
    request = _SchedulerRequest("request", list(_HASHES), 17)
    assert connector.cap_external_hit(request, 0, 16) == 16
    connector.request_loading(request, 16)

    _evict_from_gpu(cached, connector)
    cached.update({_HASHES[1]: [Mock()], _HASHES[3]: [Mock()]})
    request.num_computed_tokens = 17
    connector.request_finished(request)

    assert _kv_cache_metadata(connector) == ([], [])
    query = _SchedulerRequest("query", list(_HASHES), 17, num_output_tokens=0)
    assert connector.max_cache_hit(query) == 0


# Hash blocks of _BLOCK_SIZE tokens, two per KV block.
_TAIL_HASHES = [bytes([16 + index]) * 32 for index in range(6)]


def _cpu_residency_connector(cached):
    return AuxOutputSchedulerConnector(
        _kv_cache_manager(cached, 2, num_blocks=8), 0, cpu_offload=True
    )


def test_cpu_hit_cap_keeps_partial_tails_within_routed_experts():
    cached = {_TAIL_HASHES[1]: [Mock()], _TAIL_HASHES[3]: [Mock()]}
    connector = _cpu_residency_connector(cached)
    producer = _SchedulerRequest(
        "producer", _TAIL_HASHES[:4], 17, num_output_tokens=1, num_computed_tokens=16
    )
    connector.request_finished(producer)
    request = _SchedulerRequest("request", _TAIL_HASHES[:5], 22, num_output_tokens=0)

    request.aux_output_external_hit_limit = 16
    # A partial tail inside a KV block with routed experts is kept as planned.
    assert connector.cap_external_hit(request, 0, 12) == 12
    # A boundary inside a hash block never comes from the CPU tier.
    assert connector.cap_external_hit(request, 0, 13) == 0

    request.aux_output_external_hit_limit = 8
    # Past the routed experts a partial-tail plan is dropped; whole blocks are
    # cut short.
    assert connector.cap_external_hit(request, 0, 12) == 0
    assert connector.cap_external_hit(request, 0, 16) == 8


def test_cap_before_admission_marks_no_block():
    """Capping a hit that is not admitted yet leaves its blocks unmarked."""
    cached = {_HASHES[1]: [Mock()], _HASHES[3]: [Mock()]}
    connector = AuxOutputSchedulerConnector(_kv_cache_manager(cached, 2), 0)
    decode = _SchedulerRequest("decode", list(_HASHES), 17)
    query = _SchedulerRequest("query", list(_HASHES), 17, num_output_tokens=0)

    assert connector.cap_external_hit(decode, 0, 16, admit=False) == 16
    assert connector.max_cache_hit(query) == 16
    assert connector.cap_external_hit(decode, 0, 16) == 16
    assert connector.max_cache_hit(query) == 0


def _run_step(connector, worker, request, start, count, rows, sampled):
    request.num_computed_tokens = start
    metadata = connector.build_connector_meta(
        _step_output([request.request_id], [start], [count]),
        {request.request_id: request},
    )
    output = _process_output(
        worker,
        metadata,
        rows[start : start + count],
        [request.request_id],
        np.array([0]),
        num_sampled=np.array([sampled]),
        token_starts=(start,),
        num_tokens=(count,),
    )
    request.num_computed_tokens = start + count
    return output


@pytest.mark.parametrize("chunk", [2, 4, 10], ids=["chunk-2", "chunk-4", "one-chunk"])
def test_request_started_mid_block_never_retains_that_block_with_rows(chunk):
    """A request returning rows from position 12 starts computing inside the KV
    block [8, 16) and has no rows for [8, 12). For any chunk size, that block is
    not retained as having rows, and a request returning rows from zero stops
    before it."""
    cached = {_TAIL_HASHES[1]: [Mock()]}
    connector = _cpu_residency_connector(cached)
    worker = _make_worker(1)
    rows = np.arange(22 * 6, dtype=_DTYPE).reshape(22, *_SHAPE)
    try:
        request = _SchedulerRequest(
            "request", _TAIL_HASHES[:5], 22, num_output_tokens=0
        )
        request.sampling_params.routed_experts_prompt_start = 12
        output = {}
        for start in range(12, 22, chunk):
            count = min(chunk, 22 - start)
            sampled = int(start + count == 22)
            output = _run_step(connector, worker, request, start, count, rows, sampled)
        request.num_tokens, request.num_output_tokens = 23, 1
        np.testing.assert_array_equal(
            connector.take_output(request, output), rows[12:22]
        )

        cached[_TAIL_HASHES[3]] = [Mock()]
        connector.request_finished(request)

        assert _kv_cache_metadata(connector) == (_TAIL_HASHES[:2], [])
        query = _SchedulerRequest("query", _TAIL_HASHES[:5], 22, num_output_tokens=0)
        assert connector.max_cache_hit(query) == 8
    finally:
        worker.close()


@pytest.mark.parametrize(
    "pressure", ["cpu-evicts-complete-block", "gpu-evicts-uncopied-block"]
)
def test_cpu_partial_tail_holds_rows_of_its_kv_block(pressure):
    """The CPU tier stores a partial tail under its own last hash (the 12-token
    tail of KV block [8, 16) under `_TAIL_HASHES[2]`). That block's rows stay
    while the tail is resident, also once the block's complete copy has left
    the CPU tier or was never stored there."""
    cached = {_TAIL_HASHES[1]: [Mock()], _TAIL_HASHES[3]: [Mock()]}
    connector = AuxOutputSchedulerConnector(
        _kv_cache_manager(cached, 2, 0), 0, cpu_offload=True
    )
    producer = _SchedulerRequest(
        "producer", _TAIL_HASHES[:4], 17, num_computed_tokens=16
    )
    connector.request_finished(producer)
    assert _kv_cache_metadata(connector) == (_TAIL_HASHES[:4], [])
    stored = [_TAIL_HASHES[1], _TAIL_HASHES[2]]
    if pressure == "cpu-evicts-complete-block":
        stored.append(_TAIL_HASHES[3])
    connector.update_kv_cache_events(
        [_event(BlockStored, MEDIUM_CPU, h) for h in stored]
    )
    cached.clear()
    connector.update_kv_cache_events(
        [
            _event(BlockRemoved, MEDIUM_GPU, h)
            for h in (_TAIL_HASHES[1], _TAIL_HASHES[3])
        ]
    )
    if pressure == "cpu-evicts-complete-block":
        connector.update_kv_cache_events(
            [_event(BlockRemoved, MEDIUM_CPU, _TAIL_HASHES[3])]
        )
    assert _kv_cache_metadata(connector) == ([], [])
    request = _SchedulerRequest("request", _TAIL_HASHES[:5], 22, num_output_tokens=0)
    assert connector.max_cache_hit(request) == 16

    # Once the tail leaves the CPU tier, nothing holds the block's rows.
    connector.update_kv_cache_events(
        [_event(BlockRemoved, MEDIUM_CPU, _TAIL_HASHES[2])]
    )
    assert _kv_cache_metadata(connector) == ([], _TAIL_HASHES[2:4])
    assert connector.max_cache_hit(request) == 8


def test_cpu_partial_tail_holds_then_releases_sibling_kv_blocks():
    """Two retained KV blocks that differ only past a CPU partial tail both
    stay while the tail is resident, and both go when it leaves."""
    sibling = bytes([64]) * 32
    cached = {_TAIL_HASHES[1]: [Mock()], _TAIL_HASHES[3]: [Mock()], sibling: [Mock()]}
    connector = AuxOutputSchedulerConnector(
        _kv_cache_manager(cached, 2, 0), 0, cpu_offload=True
    )
    for name, last in (("first", _TAIL_HASHES[3]), ("second", sibling)):
        connector.request_finished(
            _SchedulerRequest(
                name, [*_TAIL_HASHES[:3], last], 17, num_computed_tokens=16
            )
        )
    _kv_cache_metadata(connector)
    connector.update_kv_cache_events(
        [_event(BlockStored, MEDIUM_CPU, h) for h in _TAIL_HASHES[1:3]]
    )
    del cached[_TAIL_HASHES[3]], cached[sibling]
    connector.update_kv_cache_events(
        [_event(BlockRemoved, MEDIUM_GPU, h) for h in (_TAIL_HASHES[3], sibling)]
    )
    assert _kv_cache_metadata(connector) == ([], [])

    connector.update_kv_cache_events(
        [_event(BlockRemoved, MEDIUM_CPU, _TAIL_HASHES[2])]
    )
    _, released = _kv_cache_metadata(connector)
    assert sorted(released) == sorted([*_TAIL_HASHES[2:4], _TAIL_HASHES[2], sibling])


def _resumed_restore(connector, request_id, hashes):
    """A request resumed after its prompt rows were returned restores CPU
    blocks without rows; admitting the hit marks them rowless."""
    connector.update_kv_cache_events(
        [_event(BlockStored, MEDIUM_CPU, h) for h in hashes]
    )
    num_hashed = len(hashes) * _BLOCK_SIZE
    request = _SchedulerRequest(request_id, list(hashes), num_hashed + 1)
    assert connector.cap_external_hit(request, 0, num_hashed) == num_hashed
    return request


@pytest.mark.parametrize("loading", [False, True], ids=["unadmitted", "loading"])
def test_cancelled_restores_leave_no_rowless_marks(loading):
    """Blocks of a restore aborted before admission or mid-load never reach
    the GPU, so no GPU removal clears their rowless marks; ending the request
    must, or they pile up until the next prefix-cache reset."""
    connector = AuxOutputSchedulerConnector(
        _kv_cache_manager({}, 1, 8), 0, cpu_offload=True
    )
    for index in range(100):
        # Distinct in the low 64 bits, which external (int) hashes keep.
        hashes = [bytes([j]) * 28 + index.to_bytes(4, "big") for j in range(2)]
        request = _resumed_restore(connector, f"request-{index}", hashes)
        if loading:
            request.num_computed_tokens = 8
            connector.request_loading(request, 8)
        request.finished = True
        connector.request_finished(request)
        assert _kv_cache_metadata(connector) == ([], [])
        connector.update_kv_cache_events(
            [_event(BlockRemoved, MEDIUM_CPU, h) for h in hashes]
        )

    assert connector._rowless == {}


def test_cancelled_restore_keeps_marks_of_blocks_another_request_loads():
    """Ending one cancelled restore keeps the marks of blocks another request
    is still loading without rows, so they are never served as having rows."""
    cached: dict[bytes, list[Mock]] = {}
    connector = AuxOutputSchedulerConnector(
        _kv_cache_manager(cached, 1, 8), 0, cpu_offload=True
    )
    hashes = _HASHES[:2]
    cancelled = _resumed_restore(connector, "cancelled", hashes)
    other = _resumed_restore(connector, "other", hashes)
    other.num_computed_tokens = 8
    connector.request_loading(other, 8)
    cancelled.finished = True
    connector.request_finished(cancelled)

    # The other load lands: its blocks are GPU-cached without rows.
    cached.update({h: [Mock()] for h in hashes})
    connector.build_connector_meta(
        _step_output(["other"], [8], [1]),
        {"other": other},  # type: ignore[dict-item]
    )
    query = _SchedulerRequest("query", list(hashes), 9, num_output_tokens=0)
    assert connector.max_cache_hit(query) == 0


def test_restore_admitted_shorter_than_planned_leaves_no_marks():
    """An earlier admission attempt planned a longer restore than the one
    admitted; aborted before computing the extra block, which never reaches
    the GPU, the request must not leave its mark behind."""
    cached: dict[bytes, list[Mock]] = {}
    connector = AuxOutputSchedulerConnector(
        _kv_cache_manager(cached, 1, 8), 0, cpu_offload=True
    )
    hashes = _HASHES[:3]
    connector.update_kv_cache_events(
        [_event(BlockStored, MEDIUM_CPU, h) for h in hashes[:2]]
    )
    request = _SchedulerRequest("request", list(hashes), 13)
    # The first attempt plans two blocks and fails to allocate; by the retry
    # the CPU tier dropped the second block.
    assert connector.cap_external_hit(request, 0, 8) == 8
    connector.update_kv_cache_events([_event(BlockRemoved, MEDIUM_CPU, hashes[1])])
    assert connector.cap_external_hit(request, 0, 4) == 4
    request.num_computed_tokens = 4
    connector.request_loading(request, 4)
    cached[hashes[0]] = [Mock()]  # Restored, cached on the GPU.
    connector.build_connector_meta(
        _step_output(["request"], [4], [2]),
        {"request": request},  # type: ignore[dict-item]
    )
    request.num_computed_tokens = 6  # Aborted inside the second block.
    request.finished = True
    connector.request_finished(request)

    # Only the restored, GPU-cached block stays marked.
    assert set(connector._rowless) == {maybe_convert_block_hash(hashes[0])}
