# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Loads through the real scheduler and OffloadingConnector while the manager runs
in a child process and answers late.

The child's manager waits in commit_hits() and on_step_end() while the test holds
their gate closed, so the test decides how many steps an answer takes. The test
plays the workers.
"""

import multiprocessing
import time
from collections.abc import Callable, Iterator
from functools import partial
from multiprocessing.synchronize import Event
from typing import ClassVar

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
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_offload.base import (
    CommittedHits,
    CompletedTransfer,
    OffloadingManager,
    OffloadKey,
    ReqContext,
    StepEndContext,
    StepResult,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.async_manager import AsyncCPUOffloadingManager
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec, CPUOffloadingMetrics
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.manager_process import ManagerProcessClient
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.stats import OffloadingStats
from vllm.v1.request import Request, RequestStatus

BS = 4  # tokens per block, and per offloaded chunk
_TIMEOUT_S = 60.0
_ON_COMPUTE = StoreTrigger.ON_COMPUTE
_OTHER_KEY = make_offload_key(b"other", 0)


class _GatedManager(CPUOffloadingManager):
    """Its commits report that they were reached; they and step ends wait for a gate."""

    def __init__(
        self, num_chunks: int, reached: Event, commit_gate: Event, step_end_gate: Event
    ):
        super().__init__(num_chunks)
        self._reached = reached
        self._commit_gate = commit_gate
        self._step_end_gate = step_end_gate

    @override
    def commit_hits(self, *args, **kwargs) -> CommittedHits | None:
        self._reached.set()
        assert self._commit_gate.wait(_TIMEOUT_S)
        return super().commit_hits(*args, **kwargs)

    @override
    def on_step_end(self, context: StepEndContext) -> StepResult:
        assert self._step_end_gate.wait(_TIMEOUT_S)
        return super().on_step_end(context)


class GatedProcessSpec(CPUOffloadingSpec):
    """Runs a _GatedManager in a child process."""

    client: ClassVar[ManagerProcessClient]
    reached: ClassVar[Event]
    commit_gate: ClassVar[Event]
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
                cls.step_end_gate,
            )
        )
        return AsyncCPUOffloadingManager(cls.client)


class _Engine:
    """A real scheduler whose CPU cache holds the prompt of `request`."""

    def __init__(
        self,
        num_chunks: int,
        num_free_chunks: int = 0,
        kv_hints: KvHintsEnvelope | None = None,
        max_num_seqs: int = 16,
    ):
        config = create_vllm_config(
            block_size=BS, max_num_seqs=max_num_seqs, max_num_batched_tokens=4096
        )
        config.scheduler_config.async_scheduling = False
        config.kv_transfer_config = KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "spec_name": GatedProcessSpec.__name__,
                "spec_module_path": __name__,
                "access_mode": "read",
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
                num_blocks=64,
                kv_cache_tensors=[],
                kv_cache_groups=[new_kv_cache_group(["layer"], layer)],
            ),
        )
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
        # The share of the CPU cache in use, as last reported by the engine.
        self.cache_usage: float | None = None

    def store(self, keys: list[OffloadKey]) -> list[int]:
        """Store chunks past the connector; return the slots of the accepted ones."""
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
        client.submit(
            OffloadingManager.on_step_end,
            StepEndContext(
                [CompletedTransfer(stored, [BS] * len(stored), ctx, _ON_COMPUTE)]
            ),
        )
        client.submit(OffloadingManager.on_request_finished, ctx)
        return output.store_spec.chunk_ids.tolist()

    def step(self, complete: dict[int, TransferJob] | None = None):
        """Run one engine step in which the workers finish the `complete` loads.

        Returns the loads the step sent, and the hit of each request it started.
        """
        scheduler = self.scheduler
        output = scheduler.schedule()
        meta = output.kv_connector_metadata
        assert isinstance(meta, OffloadingConnectorMetadata) and not meta.store_jobs
        started = {r.req_id: r.num_computed_tokens for r in output.scheduled_new_reqs}
        complete = complete or {}
        engine_outputs = scheduler.update_from_output(
            output,
            create_model_runner_output(
                [scheduler.requests[r] for r in output.num_scheduled_tokens],
                finished_recving={job.req_id for job in complete.values()} or None,
                kv_connector_worker_meta=OffloadingWorkerMetadata(
                    completed_jobs=dict.fromkeys(complete, 1)
                ),
            ),
        )
        for engine_output in engine_outputs.values():
            stats = engine_output.scheduler_stats
            if stats is not None and stats.kv_connector_stats:
                gauges = flatten_stats(OffloadingStats(stats.kv_connector_stats))
                self.cache_usage = gauges.get(
                    CPUOffloadingMetrics.CPU_CACHE_USAGE_PERC, self.cache_usage
                )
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

    def step_until_idle(self) -> None:
        """Step for as long as the engine loop would."""
        deadline = time.monotonic() + _TIMEOUT_S
        while self.scheduler.has_requests():
            assert time.monotonic() < deadline, "Timed out"
            self.step()

    @property
    def holds_request(self) -> bool:
        return self.request.request_id in self.scheduler.requests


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
    GatedProcessSpec.step_end_gate = context.Event()
    GatedProcessSpec.commit_gate.set()
    GatedProcessSpec.step_end_gate.set()
    engines: list[_Engine] = []

    def start(num_chunks: int, **kwargs) -> _Engine:
        engines.append(_Engine(num_chunks, **kwargs))
        return engines[-1]

    yield start
    GatedProcessSpec.commit_gate.set()
    GatedProcessSpec.step_end_gate.set()
    for engine in engines:
        engine.scheduler.shutdown()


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
