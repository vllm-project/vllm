# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Loads and stores through the real scheduler and OffloadingConnector while the
manager runs in a child process and answers late.

The child's manager waits in commit_hits(), prepare_store() and on_step_end() while
the test holds their gate closed, so the test decides how many steps an answer
takes. The test plays the workers.
"""

import gc
import multiprocessing
import os
import signal
import time
from collections.abc import Callable, Iterable, Iterator
from functools import partial
from multiprocessing.process import BaseProcess
from multiprocessing.synchronize import Event
from typing import ClassVar, Literal

import pytest
import torch
from typing_extensions import override

from tests.v1.core.utils import full_layer, new_kv_cache_group
from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
)
from tests.v1.kv_offload.conftest import flatten_stats
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
    TransferJob,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers import (
    on_compute,
)
from vllm.v1.engine.core import EngineCore
from vllm.v1.executor import Executor
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_offload.base import (
    CommittedHits,
    CompletedTransfer,
    LookupResult,
    OffloadingEvent,
    OffloadingManager,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    ScheduleEndContext,
    StepEndContext,
    StepResult,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu import manager_process as manager_process_module
from vllm.v1.kv_offload.cpu.async_manager import AsyncCPUOffloadingManager
from vllm.v1.kv_offload.cpu.async_spec import AsyncCPUOffloadingSpec
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec, CPUOffloadingMetrics
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.manager_process import (
    ManagerProcessClient,
    ManagerProcessError,
)
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.stats import OffloadingStats
from vllm.v1.request import Request, RequestStatus

BS = 4  # tokens per block, and per offloaded chunk
_TIMEOUT_S = 60.0
_ON_COMPUTE = StoreTrigger.ON_COMPUTE
_OTHER_KEY = make_offload_key(b"other", 0)
_STORE_FAILURES = "vllm:kv_offload_allocation_failure"
_COMPLETED_STORES = "test_completed_stores"


class _GatedManager(CPUOffloadingManager):
    """Its calls wait for a gate, and its commits report that they were reached."""

    def __init__(
        self,
        num_chunks: int,
        reached: Event,
        commit_gate: Event,
        store_gate: Event,
        step_end_gate: Event,
    ):
        super().__init__(num_chunks, enable_events=True)
        self._reached = reached
        self._commit_gate = commit_gate
        self._store_gate = store_gate
        self._step_end_gate = step_end_gate

    @override
    def commit_hits(self, *args, **kwargs) -> CommittedHits | None:
        self._reached.set()
        assert self._commit_gate.wait(_TIMEOUT_S)
        return super().commit_hits(*args, **kwargs)

    @override
    def prepare_store(self, *args, **kwargs) -> PrepareStoreOutput | None:
        assert self._store_gate.wait(_TIMEOUT_S)
        return super().prepare_store(*args, **kwargs)

    @override
    def on_step_end(self, context: StepEndContext) -> StepResult:
        assert self._step_end_gate.wait(_TIMEOUT_S)
        result = super().on_step_end(context)
        # A counter, unlike a gauge, shows a reply delivered twice.
        for transfer in context.transfers:
            if transfer.trigger is _ON_COMPUTE and transfer.success:
                assert result.stats is not None
                result.stats.increase_counter(_COMPLETED_STORES)
        return result


class _RecordingManager(AsyncCPUOffloadingManager):
    """Keeps the events that the connector received."""

    def __init__(self, client: ManagerProcessClient):
        super().__init__(client)
        self.events: list[OffloadingEvent] = []

    @override
    def on_step_end(self, context: StepEndContext) -> StepResult:
        result = super().on_step_end(context)
        self.events.extend(result.events)
        return result


class GatedProcessSpec(CPUOffloadingSpec):
    """Runs a _GatedManager in a child process."""

    client: ClassVar[ManagerProcessClient]
    manager: ClassVar[_RecordingManager]
    reached: ClassVar[Event]
    commit_gate: ClassVar[Event]
    store_gate: ClassVar[Event]
    step_end_gate: ClassVar[Event]

    @override
    def get_manager(self, offloading_parent) -> OffloadingManager:
        cls = GatedProcessSpec
        cls.client = ManagerProcessClient(
            partial(
                _GatedManager,
                self.num_chunks,
                cls.reached,
                cls.commit_gate,
                cls.store_gate,
                cls.step_end_gate,
            ),
        )
        cls.manager = _RecordingManager(cls.client)
        return cls.manager


class _Engine:
    """A real scheduler whose CPU cache holds the prompt of `request`, if any."""

    def __init__(
        self,
        num_chunks: int,
        num_free_chunks: int = 0,
        kv_hints: KvHintsEnvelope | None = None,
        access_mode: str = "read",
        num_gpu_blocks: int = 64,
        max_num_seqs: int = 16,
        max_num_batched_tokens: int = 4096,
        enable_prefix_caching: bool = True,
        spec_cls: type[CPUOffloadingSpec] = GatedProcessSpec,
        load_failure_policy: Literal["fail", "recompute"] = "fail",
    ):
        config = create_vllm_config(
            block_size=BS,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
        )
        config.scheduler_config.async_scheduling = False
        config.cache_config.enable_prefix_caching = enable_prefix_caching
        config.kv_transfer_config = KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_load_failure_policy=load_failure_policy,
            kv_connector_extra_config={
                "spec_name": spec_cls.__name__,
                "spec_module_path": spec_cls.__module__,
                "access_mode": access_mode,
                "cpu_bytes_to_use": (num_chunks + num_free_chunks)
                * SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT,
            },
        )
        layer = full_layer(
            AttentionSpec(
                block_size=BS, num_kv_heads=1, head_size=1, dtype=torch.float32
            )
        )
        self.scheduler = create_scheduler(
            config,
            kv_cache_config=KVCacheConfig(
                num_blocks=num_gpu_blocks,
                kv_cache_tensors=[],
                kv_cache_groups=[new_kv_cache_group(["layer"], layer)],
            ),
        )
        # The stores of the last step.
        self.stores: dict[int, TransferJob] = {}
        # The share of the CPU cache in use, as last reported by the engine, and all
        # the store failures it reported.
        self.cache_usage: float | None = None
        self.num_store_failures = 0
        self.completed_stores = 0
        if not num_chunks:
            return
        self.num_hit_tokens = num_chunks * BS
        self.request: Request = create_request(
            num_tokens=self.num_hit_tokens + 1, block_size=BS, max_tokens=1
        )
        self.slots = self.store(
            [make_offload_key(h, 0) for h in self.request.block_hashes[:num_chunks]]
        )
        assert len(self.slots) == num_chunks
        self.request.kv_hints = kv_hints
        self.scheduler.add_request(self.request)

    def add_request(self, num_chunks: int, common_prefix_len: int = 0) -> Request:
        """Add a request that runs for one token after a prompt of `num_chunks`."""
        request = create_request(
            num_tokens=num_chunks * BS + 1,
            common_prefix_len=common_prefix_len,
            block_size=BS,
            max_tokens=1,
        )
        self.scheduler.add_request(request)
        return request

    def store(self, keys: list[OffloadKey]) -> list[int]:
        """Store chunks past the connector; return the slots of the accepted ones."""
        slots, transfer = self.start_store(keys)
        self.finish_store(transfer)
        return slots

    def start_store(
        self, keys: list[OffloadKey]
    ) -> tuple[list[int], CompletedTransfer]:
        client = GatedProcessSpec.client
        ctx = ReqContext("other")
        future = client.submit(
            OffloadingManager.prepare_store,
            keys,
            range(BS, BS * len(keys) + 1, BS),
            ctx,
            trigger=_ON_COMPUTE,
        )
        wait_until(lambda: client.poll() or future.done())
        output = future.result()
        assert output is not None and isinstance(output.store_spec, CPULoadStoreSpec)
        stored = output.keys_to_store
        transfer = CompletedTransfer(stored, [BS] * len(stored), ctx, _ON_COMPUTE)
        return output.store_spec.chunk_ids.tolist(), transfer

    def finish_store(self, transfer: CompletedTransfer) -> None:
        GatedProcessSpec.client.submit(
            OffloadingManager.on_step_end, StepEndContext([transfer])
        )
        GatedProcessSpec.client.submit(
            OffloadingManager.on_request_finished, transfer.req_context
        )

    def stored_slots(self, request: Request) -> list[int]:
        """The slot of each chunk of the prompt, which must all be stored."""
        client = GatedProcessSpec.client
        future = client.submit(CPUOffloadingManager.get_load_spec, chunk_keys(request))
        wait_until(lambda: client.poll() or future.done())
        load_spec = future.result()
        assert load_spec is not None, "A chunk of the prompt is not stored"
        return load_spec.chunk_ids.tolist()

    def readable_keys(self, *requests: Request) -> list[OffloadKey]:
        """The requests' chunks that a lookup in the child finds, after every call
        sent before it was answered."""
        client = GatedProcessSpec.client
        keys = [key for request in requests for key in chunk_keys(request)]
        future = client.submit(OffloadingManager.lookup, keys, ReqContext("other"))
        wait_until(lambda: client.poll() or future.done())
        return [
            key
            for key, result in zip(keys, future.result(), strict=True)
            if result is LookupResult.HIT
        ]

    def step(self, complete: dict[int, TransferJob] | None = None):
        """Run one engine step in which the workers finish the `complete` jobs.

        Returns the loads the step sent, and the hit of each request it started.
        """
        scheduler = self.scheduler
        output = scheduler.schedule()
        meta = output.kv_connector_metadata
        assert isinstance(meta, OffloadingConnectorMetadata)
        self.stores = meta.store_jobs
        started = {r.req_id: r.num_computed_tokens for r in output.scheduled_new_reqs}
        complete = complete or {}
        requests = [scheduler.requests[r] for r in output.num_scheduled_tokens]
        model_output = create_model_runner_output(
            requests,
            finished_recving={
                job.req_id
                for job in complete.values()
                if isinstance(job.src_spec, CPULoadStoreSpec)
            }
            or None,
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs=dict.fromkeys(complete, 1)
            ),
        )
        # A step that ends inside the prompt samples no token.
        model_output.sampled_token_ids = [
            [0] if r.num_computed_tokens == r.num_tokens else [] for r in requests
        ]
        engine_outputs = scheduler.update_from_output(output, model_output)
        for engine_output in engine_outputs.values():
            stats = engine_output.scheduler_stats
            if stats is not None and stats.kv_connector_stats:
                values = flatten_stats(OffloadingStats(stats.kv_connector_stats))
                self.cache_usage = values.get(
                    CPUOffloadingMetrics.CPU_CACHE_USAGE_PERC, self.cache_usage
                )
                self.num_store_failures += values.get(_STORE_FAILURES, 0)
                self.completed_stores += values.get(_COMPLETED_STORES, 0)
        return meta.load_jobs, started

    def step_until_load(self) -> dict[int, TransferJob]:
        loads: dict[int, TransferJob] = {}

        def is_sent() -> bool:
            jobs, started = self.step()
            assert not started, "The prompt was recomputed instead of loaded"
            loads.update(jobs)
            return bool(loads)

        wait_until(is_sent)
        return loads

    def step_until_commit_is_reached(self) -> None:
        """Leave the child inside the request's commit, with its answer missing."""
        GatedProcessSpec.commit_gate.clear()

        def is_reached() -> bool:
            assert self.step() == ({}, {})
            return GatedProcessSpec.reached.is_set()

        wait_until(is_reached)

    def step_until_started(self) -> int:
        """Return the hit the request starts with, when no load is expected."""
        hits: list[int] = []

        def is_started() -> bool:
            jobs, started = self.step()
            assert not jobs
            hits.extend(started.values())
            return bool(hits)

        wait_until(is_started)
        return hits[0]

    def step_until_store(self) -> dict[int, TransferJob]:
        def is_sent() -> bool:
            assert self.scheduler.has_requests(), "The engine stopped too early"
            self.step()
            return bool(self.stores)

        wait_until(is_sent)
        return self.stores

    def step_until_idle(
        self, in_flight: dict[int, TransferJob] | None = None
    ) -> list[TransferJob]:
        """Step for as long as the engine loop would, with workers that finish each
        store in the next step. Return the stores it sent."""
        sent: list[TransferJob] = []
        deadline = time.monotonic() + _TIMEOUT_S
        while self.scheduler.has_requests():
            assert time.monotonic() < deadline, "Timed out"
            self.step(complete=in_flight)
            in_flight = self.stores
            sent.extend(in_flight.values())
        return sent

    def serve_request(self) -> tuple[int, list[list[int]]]:
        """Serve the only request. Return its hit and the slots of its transfers."""
        hits: list[int] = []
        slots: list[list[int]] = []
        jobs: dict[int, TransferJob] = {}
        deadline = time.monotonic() + _TIMEOUT_S
        while self.scheduler.has_requests():
            assert time.monotonic() < deadline, "Timed out"
            loads, started = self.step(complete=jobs)
            hits.extend(started.values())
            jobs = loads | self.stores
            specs = [job.src_spec for job in loads.values()]
            specs += [job.dst_spec for job in self.stores.values()]
            for spec in specs:
                assert isinstance(spec, CPULoadStoreSpec)
                slots.append(spec.chunk_ids.tolist())
        (hit,) = hits
        return hit, slots

    @property
    def holds_request(self) -> bool:
        return self.request.request_id in self.scheduler.requests


def sent_slots(jobs: Iterable[TransferJob]) -> list[int]:
    slots: list[int] = []
    for job in jobs:
        assert isinstance(job.dst_spec, CPULoadStoreSpec)
        slots.extend(job.dst_spec.chunk_ids.tolist())
    return slots


def chunk_keys(request: Request) -> list[OffloadKey]:
    return [make_offload_key(block_hash, 0) for block_hash in request.block_hashes]


def _manager_processes() -> list[BaseProcess]:
    return [
        child
        for child in multiprocessing.active_children()
        if child.name == "OffloadingManager"
    ]


def manager_process() -> BaseProcess:
    (child,) = _manager_processes()
    return child


def pause_manager_process() -> None:
    # Stop outside the fixture's gates. Killing a waiter can leave Event.set()
    # blocked in teardown.
    client = GatedProcessSpec.client
    client.wait(client.submit(OffloadingManager.config_info))
    pid = manager_process().pid
    assert pid is not None
    os.kill(pid, signal.SIGSTOP)
    assert os.WIFSTOPPED(os.waitpid(pid, os.WUNTRACED)[1])


def kill_manager_process() -> None:
    child = manager_process()
    child.kill()
    child.join(_TIMEOUT_S)


def wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + _TIMEOUT_S
    while not condition():
        assert time.monotonic() < deadline, "Timed out"
        time.sleep(0.001)


@pytest.fixture
def start_engine() -> Iterator[Callable[..., _Engine]]:
    context = multiprocessing.get_context("spawn")
    GatedProcessSpec.reached = context.Event()
    GatedProcessSpec.commit_gate = context.Event()
    GatedProcessSpec.store_gate = context.Event()
    GatedProcessSpec.step_end_gate = context.Event()
    GatedProcessSpec.commit_gate.set()
    GatedProcessSpec.store_gate.set()
    GatedProcessSpec.step_end_gate.set()
    engines: list[_Engine] = []

    def start(num_chunks: int, **kwargs) -> _Engine:
        engines.append(_Engine(num_chunks, **kwargs))
        return engines[-1]

    yield start
    GatedProcessSpec.commit_gate.set()
    GatedProcessSpec.store_gate.set()
    GatedProcessSpec.step_end_gate.set()
    for engine in engines:
        engine.scheduler.shutdown()


@pytest.fixture
def start_store_engine(start_engine) -> Callable[..., _Engine]:
    """Starts an engine that also stores, with `num_chunks` free chunks."""
    return lambda num_chunks, **kwargs: start_engine(
        0, num_free_chunks=num_chunks, access_mode="readwrite", **kwargs
    )


def test_late_lookup_and_commit_replies_preserve_the_hit(start_engine):
    engine = start_engine(3)
    # The child must finish this call before it can answer the lookup.
    GatedProcessSpec.step_end_gate.clear()
    GatedProcessSpec.client.submit(OffloadingManager.on_step_end, StepEndContext())
    for _ in range(16):
        assert engine.step() == ({}, {})
    GatedProcessSpec.step_end_gate.set()

    engine.step_until_commit_is_reached()
    for _ in range(16):
        assert engine.step() == ({}, {})
    assert engine.request.status is RequestStatus.WAITING

    GatedProcessSpec.commit_gate.set()
    loads = engine.step_until_load()
    (job,) = loads.values()
    assert isinstance(job.src_spec, CPULoadStoreSpec)
    assert job.src_spec.chunk_ids.tolist() == engine.slots
    assert engine.step(complete=loads) == ({}, {})
    _, started = engine.step()
    assert started == {engine.request.request_id: engine.num_hit_tokens}
    engine.step_until_idle()


@pytest.mark.parametrize("load_is_sent", [False, True])
def test_abort_releases_the_request_and_its_slot(start_engine, load_is_sent):
    engine = start_engine(1)
    loads: dict[int, TransferJob] = {}
    if load_is_sent:
        loads = engine.step_until_load()
    else:
        engine.step_until_commit_is_reached()
    engine.scheduler.finish_requests(
        [engine.request.request_id], RequestStatus.FINISHED_ABORTED
    )
    if load_is_sent:
        # The workers may still write the request's blocks from the slot.
        engine.step()
        assert engine.holds_request
        assert engine.store([_OTHER_KEY]) == []
        engine.step(complete=loads)
    assert not engine.holds_request

    GatedProcessSpec.commit_gate.set()
    engine.step_until_idle()
    assert engine.store([_OTHER_KEY]) == engine.slots


def test_only_slot_stays_reserved_from_the_commit_until_the_load_ends(start_engine):
    engine = start_engine(1)
    engine.step_until_commit_is_reached()
    # The child gets this step's on_schedule_end() before the competing store.
    assert engine.step() == ({}, {})
    GatedProcessSpec.commit_gate.set()
    assert engine.store([_OTHER_KEY]) == []

    loads = engine.step_until_load()
    engine.step()
    assert engine.store([_OTHER_KEY]) == []
    engine.step(complete=loads)
    _, started = engine.step()
    assert started == {engine.request.request_id: engine.num_hit_tokens}
    engine.step_until_idle()
    assert engine.store([_OTHER_KEY]) == engine.slots


def test_requests_without_a_hit_do_not_keep_going_first(start_engine):
    engine = start_engine(1, max_num_seqs=1)

    def is_load_sent() -> bool:
        # It runs for two steps, so the scheduler does not ask for the waiting
        # request on every step.
        engine.scheduler.add_request(
            create_request(num_tokens=BS - 1, block_size=BS, max_tokens=2)
        )
        loads, _ = engine.step()
        return bool(loads)

    wait_until(is_load_sent)


def test_chunk_evicted_between_lookup_and_commit_is_recomputed(start_engine):
    engine = start_engine(1)
    # The lookup is sent before the store that evicts its hit.
    assert engine.step() == ({}, {})
    assert engine.store([_OTHER_KEY]) == engine.slots
    assert engine.step_until_started() == 0
    assert GatedProcessSpec.reached.is_set(), "The lookup did not find the chunk"
    engine.step_until_idle()


def test_request_recomputes_after_repeated_evictions_before_commit(start_engine):
    engine = start_engine(1)
    key = make_offload_key(engine.request.block_hashes[0], 0)
    for evictions in range(16):
        loads, started = engine.step()
        assert not loads
        if started:
            assert evictions >= 2
            break
        assert engine.store([_OTHER_KEY]) == engine.slots
        assert engine.step() == ({}, {})
        assert engine.store([key]) == engine.slots
    assert GatedProcessSpec.reached.is_set()
    assert started == {engine.request.request_id: 0}


def test_lease_invalidated_while_waiting_for_gpu_blocks(start_engine):
    engine = start_engine(1)
    client = GatedProcessSpec.client
    key = make_offload_key(engine.request.block_hashes[0], 0)
    retain = KvHintAction("a", "cpu.retain", "1.0", {"lease_id": "l"})
    holder = ReqContext("holder", kv_hints=KvHintsEnvelope("0.1", "m", [retain]))
    client.submit(OffloadingManager.on_new_request, holder)
    client.submit(OffloadingManager.prepare_load, [key], [BS], holder)
    read = CompletedTransfer([key], [BS], holder, trigger=None)
    client.submit(OffloadingManager.on_step_end, StepEndContext([read]))
    client.submit(OffloadingManager.on_request_finished, holder)

    # The commit succeeds, but the scheduler cannot admit the load yet.
    pool = engine.scheduler.kv_cache_manager.block_pool
    held = pool.get_new_blocks(pool.get_num_free_blocks())
    engine.step_until_commit_is_reached()
    GatedProcessSpec.commit_gate.set()
    assert engine.store([_OTHER_KEY]) == []
    assert engine.step() == ({}, {})

    other = create_request(num_tokens=BS - 1, block_size=BS, max_tokens=1)
    invalidate = KvHintAction("b", "cpu.invalidate", "1.0", {"lease_id": "l"})
    other.kv_hints = KvHintsEnvelope("0.1", "n", [invalidate])
    engine.scheduler.add_request(other)
    pool.free_blocks(held)

    def recomputed() -> bool:
        loads, started = engine.step()
        assert not loads
        return started.get(engine.request.request_id) == 0

    wait_until(recomputed)
    engine.step_until_idle()
    assert engine.store([_OTHER_KEY]) == engine.slots


def test_cache_reset_drops_a_commit_that_was_not_answered(start_engine):
    engine = start_engine(1)
    engine.step_until_commit_is_reached()
    assert engine.scheduler.reset_prefix_cache(reset_connector=True)
    GatedProcessSpec.commit_gate.set()
    assert engine.step_until_started() == 0
    engine.step_until_idle()


def test_engine_steps_until_the_last_answer_is_reported(start_engine):
    engine = start_engine(1)
    loads = engine.step_until_load()
    wait_until(lambda: engine.step() and engine.cache_usage == 1)

    GatedProcessSpec.step_end_gate.clear()
    engine.step(complete=loads)
    wait_until(lambda: engine.step() and not engine.holds_request)
    for _ in range(3):
        engine.step()
        assert engine.scheduler.has_requests()
    assert engine.cache_usage == 1

    GatedProcessSpec.step_end_gate.set()
    engine.step_until_idle()
    assert engine.cache_usage == 0


def test_finished_request_retains_the_chunks_it_loaded(start_engine):
    """The manager applies a retain hint when it learns that the request finished."""
    retain = KvHintAction("a", "cpu.retain", "1.0", {"lease_id": "l", "ttl_s": 600})
    engine = start_engine(
        1, num_free_chunks=1, kv_hints=KvHintsEnvelope("0.1", "m", [retain])
    )
    engine.step(complete=engine.step_until_load())
    engine.step_until_idle()

    assert engine.cache_usage == 0, "The load still holds the chunk"
    (other_slot,) = engine.store([_OTHER_KEY])
    # The prompt's chunk is older, so only its lease keeps it.
    assert engine.store([make_offload_key(b"evicts", 0)]) == [other_slot]


def test_late_store_reply_delays_the_store_of_a_finished_request(start_store_engine):
    engine = start_store_engine(2)
    GatedProcessSpec.store_gate.clear()
    request = engine.add_request(2)
    wait_until(lambda: engine.step() and request.is_finished())
    for _ in range(3):
        # No request is left to run, but the engine keeps stepping for the answer.
        assert engine.scheduler.has_requests()
        engine.step()
        assert not engine.stores

    GatedProcessSpec.store_gate.set()
    stores = engine.step_until_store()
    (job,) = stores.values()
    assert sorted(job.dst_spec.chunk_ids.tolist()) == [0, 1]
    assert engine.readable_keys(request) == []
    engine.step(complete=stores)
    assert engine.step_until_idle() == []
    assert engine.readable_keys(request) == chunk_keys(request)


def test_reply_is_used_only_for_the_chunks_whose_source_is_left(start_store_engine):
    # One block is never allocated, so the second prompt takes two of the first
    # one's three blocks: the unfinished one and that of the last chunk.
    engine = start_store_engine(4, num_gpu_blocks=4)
    GatedProcessSpec.store_gate.clear()
    first = engine.add_request(2)
    wait_until(lambda: engine.step() and first.is_finished())
    second = engine.add_request(1)
    assert engine.step() == ({}, {})

    # Both answers arrive before the step that starts the second request.
    GatedProcessSpec.store_gate.set()
    assert engine.readable_keys(first, second) == []
    assert engine.step() == ({}, {second.request_id: 0})
    (job,) = engine.stores.values()
    assert (job.req_id, len(job.dst_spec.chunk_ids)) == (first.request_id, 1)
    engine.step_until_idle(in_flight=engine.stores)
    keys = [chunk_keys(first)[0], *chunk_keys(second)]
    assert engine.readable_keys(first, second) == keys
    # The slot of the lost chunk is free again.
    engine.store([_OTHER_KEY, make_offload_key(b"other2", 0)])
    assert engine.readable_keys(first, second) == keys


def test_reply_for_a_request_that_is_gone_gives_its_slots_back(start_store_engine):
    # The second prompt waits for the first one's blocks, and takes all of them as
    # soon as the first request finishes.
    engine = start_store_engine(4, num_gpu_blocks=4)
    GatedProcessSpec.store_gate.clear()
    first, second = engine.add_request(2), engine.add_request(2)
    wait_until(lambda: engine.step() and second.is_finished())
    assert first.request_id not in engine.scheduler.requests

    GatedProcessSpec.store_gate.set()
    assert [job.req_id for job in engine.step_until_idle()] == [second.request_id]
    engine.store([_OTHER_KEY, make_offload_key(b"other2", 0)])
    assert engine.readable_keys(first, second) == chunk_keys(second)


@pytest.mark.parametrize("is_answered", [False, True])
def test_preempted_request_stores_its_chunks_again(start_store_engine, is_answered):
    """It neither waits for its own store nor takes it for done."""
    engine = start_store_engine(8, max_num_batched_tokens=16)
    GatedProcessSpec.store_gate.clear()
    request = engine.add_request(8)
    wait_until(lambda: engine.step() and request.num_computed_tokens)
    assert engine.scheduler.reset_prefix_cache(reset_running_requests=True)
    if is_answered:
        GatedProcessSpec.store_gate.set()
        assert engine.readable_keys(request) == []
    engine.step()
    GatedProcessSpec.store_gate.set()
    jobs = engine.step_until_idle()
    assert sent_slots(jobs) == engine.stored_slots(request)


def test_paused_stream_releases_its_slots_for_a_shared_prefix(start_store_engine):
    engine = start_store_engine(2, enable_prefix_caching=False)
    shared_prefix = partial(create_request, common_prefix_len=BS, block_size=BS)
    stream = shared_prefix(request_id=1, num_tokens=2 * BS, max_tokens=1)
    stream.resumable = True
    engine.scheduler.add_request(stream)
    assert engine.step_until_started() == 0
    assert stream.status is RequestStatus.WAITING_FOR_STREAMING_REQ
    assert engine.step_until_idle() == []

    other = shared_prefix(request_id=2, num_tokens=BS + 1, max_tokens=1)
    engine.scheduler.add_request(other)
    engine.step_until_idle()
    assert other.is_finished()
    assert engine.readable_keys(stream) == chunk_keys(other)

    update = create_request(request_id=1, num_tokens=1, block_size=BS, max_tokens=2)
    update.resumable = True
    engine.scheduler.add_request(update)
    engine.step()
    # The reservation must be ready before the last token pauses the stream again.
    assert engine.readable_keys(stream) == chunk_keys(other)
    engine.step_until_idle()
    assert engine.readable_keys(stream) == chunk_keys(stream)


def test_prompt_computed_over_several_steps_is_stored_once(start_store_engine):
    """The offer grows while the answer to a shorter one is on its way."""
    engine = start_store_engine(20, max_num_batched_tokens=16)
    GatedProcessSpec.store_gate.clear()
    request = engine.add_request(20)
    wait_until(lambda: engine.step() and request.num_computed_tokens >= 32)
    GatedProcessSpec.store_gate.set()
    stores: dict[int, TransferJob] = {}
    for _ in range(2):
        # The step after an answer sends its chunks and requests those computed since.
        assert engine.readable_keys(request) == []
        engine.step()
        assert engine.stores
        stores |= engine.stores
    jobs = [*stores.values(), *engine.step_until_idle(in_flight=stores)]
    assert sent_slots(jobs) == engine.stored_slots(request)
    assert engine.num_store_failures == 0


def test_partly_accepted_store_continues_when_room_appears(start_store_engine):
    engine = start_store_engine(2)
    (other_slot,), transfer = engine.start_store([_OTHER_KEY])
    request = engine.add_request(2)
    stores = engine.step_until_store()
    (job,) = stores.values()
    assert job.dst_spec.chunk_ids.tolist() == [1 - other_slot]
    for _ in range(100):
        engine.step()
        assert not engine.stores

    engine.finish_store(transfer)
    engine.step(complete=stores)
    (job,) = engine.step_until_idle()
    assert job.dst_spec.chunk_ids.tolist() == [other_slot]
    assert engine.readable_keys(request) == chunk_keys(request)


def test_store_is_abandoned_when_nothing_can_make_room(start_store_engine):
    engine = start_store_engine(1)
    engine.start_store([_OTHER_KEY])
    request = engine.add_request(1)
    assert engine.step_until_idle() == []
    assert request.request_id not in engine.scheduler.requests
    assert engine.num_store_failures == 1


def test_drain_counts_refusals_while_other_loads_complete(
    start_store_engine, monkeypatch
):
    monkeypatch.setattr(on_compute, "_MAX_DRAIN_DECLINES", 3)
    engine = start_store_engine(7)
    readers = [engine.add_request(1) for _ in range(7)]
    keys = [chunk_keys(reader)[0] for reader in readers]
    assert len(engine.store(keys)) == len(keys)
    # A second load keeps every slot pinned as the readers finish.
    client = GatedProcessSpec.client
    hold = ReqContext("hold")
    positions = [BS] * len(keys)
    client.submit(OffloadingManager.prepare_load, keys, positions, hold)
    loads: dict[int, TransferJob] = {}

    def all_sent() -> bool:
        loads.update(engine.step()[0])
        return len(loads) == len(readers)

    wait_until(all_sent)
    writer = engine.add_request(1)
    wait_until(lambda: engine.step() and writer.is_finished())
    for job_id, job in loads.items():
        engine.step(complete={job_id: job})
        # Wait for the child's answer before completing the next load.
        assert not engine.readable_keys(writer)
        assert not engine.stores
    assert engine.num_store_failures == 1
    transfer = CompletedTransfer(keys, positions, hold, trigger=None)
    client.submit(OffloadingManager.on_step_end, StepEndContext([transfer]))
    assert not engine.step_until_idle()
    assert engine.num_store_failures == 1


def test_running_request_stores_again_after_a_cache_reset(start_store_engine):
    """The reset takes back the slots that were reserved for it."""
    engine = start_store_engine(12, max_num_batched_tokens=16)
    GatedProcessSpec.store_gate.clear()
    request = engine.add_request(12)
    wait_until(lambda: engine.step() and request.num_computed_tokens)
    assert engine.scheduler.reset_connector_cache()
    assert request.status is RequestStatus.RUNNING
    GatedProcessSpec.store_gate.set()
    jobs = engine.step_until_idle()
    assert sent_slots(jobs) == engine.stored_slots(request)


def test_last_store_reports_events_and_stats_once_before_the_engine_stops(
    start_store_engine,
):
    engine = start_store_engine(1)
    request = engine.add_request(1)
    stores = engine.step_until_store()
    GatedProcessSpec.step_end_gate.clear()
    engine.step(complete=stores)
    for _ in range(3):
        assert engine.scheduler.has_requests()
        engine.step()
    assert GatedProcessSpec.manager.events == []
    assert engine.completed_stores == 0

    GatedProcessSpec.step_end_gate.set()
    engine.step_until_idle()
    assert engine.completed_stores == 1
    engine.step()
    assert engine.completed_stores == 1
    (event,) = GatedProcessSpec.manager.events
    assert (list(event.keys), event.removed) == (chunk_keys(request), False)
    assert engine.cache_usage == 0


def test_reset_waits_until_a_deferred_load_can_be_flushed(start_engine):
    engine = start_engine(1)
    scheduler = engine.scheduler
    scheduler.defer_block_free = scheduler.defer_async_loads = True
    # Keep an earlier batch in flight so Core defers the load.
    earlier = create_request(num_tokens=BS - 1, block_size=BS, max_tokens=1)
    scheduler.add_request(earlier)
    output = scheduler.schedule()
    assert earlier.request_id in output.num_scheduled_tokens

    def is_deferred() -> bool:
        scheduler.schedule()
        return engine.request.request_id in scheduler.deferred_loads

    wait_until(is_deferred)
    assert not scheduler.reset_connector_cache()
    scheduler.update_from_output(output, create_model_runner_output([earlier]))
    # The load now has a job, but the next schedule has not sent it yet.
    assert not scheduler.reset_connector_cache()
    (job,) = engine.step_until_load().values()
    assert isinstance(job.src_spec, CPULoadStoreSpec)
    assert job.src_spec.chunk_ids.tolist() == engine.slots
    assert scheduler.reset_connector_cache()


def test_cache_reset_drops_the_events_of_earlier_steps(start_store_engine):
    """The engine publishes the reset first, so a late event would announce a chunk
    that is gone."""
    engine = start_store_engine(1)
    engine.add_request(1)
    stores = engine.step_until_store()
    GatedProcessSpec.step_end_gate.clear()
    engine.step(complete=stores)
    assert engine.scheduler.reset_prefix_cache(reset_connector=True)
    GatedProcessSpec.step_end_gate.set()
    engine.step_until_idle()
    assert GatedProcessSpec.manager.events == []
    assert engine.completed_stores == 1

    request = engine.add_request(1)
    engine.step_until_idle()
    (event,) = GatedProcessSpec.manager.events
    assert event.keys == chunk_keys(request)


@pytest.mark.parametrize("is_stuck", [False, True])
@pytest.mark.parametrize("during_reset", [False, True])
def test_engine_serves_without_offloading_once_the_manager_is_lost(
    start_engine, caplog, monkeypatch, is_stuck, during_reset
):
    engine = start_engine(1, access_mode="readwrite")
    engine.step()
    stats = engine.scheduler.connector.get_kv_connector_stats()
    assert stats is not None and flatten_stats(stats)["vllm:kv_offload_ready"] == 1
    pause_manager_process()
    # The lookup is answered, so this sends the commit.
    assert engine.step() == ({}, {})
    if during_reset:
        assert engine.scheduler.reset_connector_cache()
    if is_stuck:
        monkeypatch.setattr(manager_process_module, "_REPLY_TIMEOUT_S", 0.5)
    else:
        kill_manager_process()

    assert engine.step_until_started() == 0
    assert engine.step_until_idle() == []
    engine.add_request(1)
    assert engine.step_until_started() == 0
    assert engine.step_until_idle() == []
    stats = engine.scheduler.connector.get_kv_connector_stats()
    assert stats is not None and flatten_stats(stats)["vllm:kv_offload_ready"] == 0
    assert engine.num_store_failures == 0
    assert "cannot store chunks" not in caplog.text
    assert "abandoning its drain" not in caplog.text
    assert engine.scheduler.reset_prefix_cache(reset_connector=True)
    assert not engine.scheduler.has_requests()
    assert caplog.text.count("CPU KV offloading is off") == 1


def test_loss_during_submit_stops_reads_of_earlier_replies(start_engine, monkeypatch):
    start_engine(0, num_free_chunks=1)
    manager = GatedProcessSpec.manager
    pause_manager_process()
    monkeypatch.setattr(manager_process_module, "_MAX_CALLS", 1)
    ctx = ReqContext("lookup")
    assert manager.lookup([_OTHER_KEY], ctx) == [LookupResult.RETRY]
    manager.on_new_request(ReqContext("other"))
    assert not manager.is_available
    assert manager.lookup([_OTHER_KEY], ctx) == [LookupResult.MISS]
    offer = manager.prepare_store(
        [_OTHER_KEY], [BS], ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    assert offer is not None and not offer.keys_to_store and not offer.keys_to_retry
    assert not manager.on_schedule_end(ScheduleEndContext((), (), ()))


def test_loss_while_requesting_slots_declines_the_commit(start_engine, monkeypatch):
    engine = start_engine(1)
    manager = GatedProcessSpec.manager
    pause_manager_process()
    # The commit fits, but asking for its slots loses the connection.
    monkeypatch.setattr(manager_process_module, "_MAX_CALLS", 1)
    keys = chunk_keys(engine.request)[:1]
    hits = manager.commit_hits(keys, [BS], ReqContext("waiting"))
    assert not manager.is_available
    assert hits is None


def test_load_that_was_sent_completes_after_the_manager_is_lost(start_engine):
    engine = start_engine(1)
    loads = engine.step_until_load()
    kill_manager_process()
    assert engine.step() == ({}, {})
    engine.step(complete=loads)
    _, started = engine.step()
    assert started == {engine.request.request_id: engine.num_hit_tokens}
    engine.step_until_idle()


@pytest.mark.parametrize("policy", ["fail", "recompute"])
def test_failed_load_keeps_its_policy_when_the_manager_is_lost(start_engine, policy):
    engine = start_engine(1, load_failure_policy=policy)
    (job_id,) = engine.step_until_load()
    kill_manager_process()
    output = engine.scheduler.schedule()
    worker = OffloadingWorkerMetadata()
    worker.mark_completed(job_id, success=False)
    ids = {engine.request.request_id}
    result = create_model_runner_output(
        [], finished_recving=ids, failed_recving=ids, kv_connector_worker_meta=worker
    )
    engine.scheduler.update_from_output(output, result)
    if policy == "fail":
        assert engine.request.status is RequestStatus.FINISHED_ERROR
    else:
        assert engine.step_until_started() == 0
    engine.step_until_idle()


def test_load_that_was_accepted_can_be_sent_after_the_manager_is_lost(start_engine):
    """The scheduler can put off a load that it accepted."""
    engine = start_engine(1)
    manager = GatedProcessSpec.manager
    keys, ctx = chunk_keys(engine.request)[:1], ReqContext("deferred")

    def is_readable() -> bool:
        hits = manager.commit_hits(keys, [BS], ctx)
        manager.on_schedule_end(ScheduleEndContext((), (), {ctx.req_id}))
        return hits is not None and hits.readable

    wait_until(is_readable)
    kill_manager_process()
    assert not manager.on_schedule_end(ScheduleEndContext((), (), {ctx.req_id}))
    load_spec = manager.prepare_load(keys, [BS], ctx)
    assert isinstance(load_spec, CPULoadStoreSpec)
    assert load_spec.chunk_ids.tolist() == engine.slots


def test_store_that_was_sent_completes_after_the_manager_is_lost(start_store_engine):
    engine = start_store_engine(1)
    engine.add_request(1)
    stores = engine.step_until_store()
    kill_manager_process()
    engine.step()
    assert engine.scheduler.has_requests()
    engine.step(complete=stores)
    assert engine.step_until_idle() == []


def test_finished_request_gives_its_store_up_when_the_manager_is_lost(
    start_store_engine,
):
    engine = start_store_engine(2)
    GatedProcessSpec.store_gate.clear()
    request = engine.add_request(2)
    wait_until(lambda: engine.step() and request.is_finished())
    kill_manager_process()
    # Setting an event waits for its waiters, and this one is dead.
    GatedProcessSpec.store_gate = multiprocessing.get_context("spawn").Event()
    assert engine.step_until_idle() == []
    assert request.request_id not in engine.scheduler.requests
    assert engine.num_store_failures == 0


def test_error_raised_by_the_manager_ends_the_engine(start_engine):
    engine = start_engine(1)
    client = GatedProcessSpec.client
    client.submit(
        OffloadingManager.prepare_load, [_OTHER_KEY], [BS], ReqContext("other")
    )
    with pytest.raises(ManagerProcessError, match="not found in cache"):
        wait_until(lambda: engine.step() == ({}, {}) and False)


def test_engine_loads_what_it_stored_as_it_does_in_process(start_engine):
    def serve(spec_cls: type[CPUOffloadingSpec]) -> list[tuple[int, list[list[int]]]]:
        engine = start_engine(
            0, num_free_chunks=3, access_mode="readwrite", spec_cls=spec_cls
        )
        served = []
        for num_chunks in (2, 2, 3, 2):
            # Only the CPU cache survives this.
            assert engine.scheduler.reset_prefix_cache()
            engine.add_request(num_chunks, common_prefix_len=num_chunks * BS)
            served.append(engine.serve_request())
        engine.scheduler.shutdown()
        return served

    in_process = serve(CPUOffloadingSpec)
    assert [hit for hit, _ in in_process] == [0, 2 * BS, 2 * BS, 2 * BS]
    assert serve(AsyncCPUOffloadingSpec) == in_process


class _CacheExecutor(Executor):
    """Supply one layer's cache layout without loading a model."""

    @override
    def _init_executor(self) -> None:
        pass

    @override
    def check_health(self) -> None:
        pass

    @override
    def collective_rpc(self, method, *args, **kwargs):
        if method == "get_kv_cache_layer_configs":
            spec = AttentionSpec(
                block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16
            )
            return [{"layer": full_layer(spec)}]
        if method == "get_supported_kv_cache_layouts":
            return [["LBNHC"]]
        if method == "determine_available_memory":
            return [1 << 20]
        return []


def _start_core(spec_cls, executor=_CacheExecutor) -> EngineCore:
    config = create_vllm_config(
        max_model_len=128,
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "spec_name": spec_cls.__name__,
            "spec_module_path": spec_cls.__module__,
            "cpu_bytes_to_use": SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT,
        },
    )
    config.scheduler_config.async_scheduling = False
    config.cache_config.enable_extensible_kv_cache = False
    return EngineCore(config, executor, collect_stats=True)


def test_engine_core_owns_the_manager_process():
    for spec in (CPUOffloadingSpec, AsyncCPUOffloadingSpec, AsyncCPUOffloadingSpec):
        core = _start_core(spec)
        try:
            assert len(_manager_processes()) == int(spec is AsyncCPUOffloadingSpec)
            assert core.reset_prefix_cache(reset_connector=True)
        finally:
            core.shutdown()
        assert not _manager_processes()


def test_failed_handshake_releases_the_manager_process():
    class FailedHandshake(_CacheExecutor):
        @override
        def get_kv_connector_handshake_metadata(self):
            assert len(_manager_processes()) == 1
            raise RuntimeError("handshake failed")

    with pytest.raises(RuntimeError, match="handshake failed"):
        _start_core(AsyncCPUOffloadingSpec, FailedHandshake)
    gc.collect()
    assert not _manager_processes()
