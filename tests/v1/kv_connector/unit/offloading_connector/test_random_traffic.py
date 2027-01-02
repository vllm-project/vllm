# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Random traffic through the scheduler and the offloading connector, with a model
of the KV that every block holds.

The other tests check one mechanism at a time. This one checks what all of them are
for: each scheduled request finds the KV of its own prefix in every block it reads.
The model runs a transfer as late as the worker may. A store reads its GPU blocks when
it is reported, or before the first step that must wait for it.

Run with PYTHONHASHSEED=0 to repeat a failure exactly.
"""

import random
from collections import Counter, deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import accumulate
from typing import Any

import pytest
import torch

from tests.config_utils import create_test_vllm_config
from tests.v1.kv_connector.unit.utils import create_scheduler, make_kv_cache_group
from vllm import SamplingParams
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
    TransferJob,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.kv_offload.base import GPULoadStoreSpec, OffloadingManager
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

BLOCK_SIZE = 4
SLIDING_WINDOW = 12
NUM_REQUESTS = 100
STOP_TOKEN = 5000
MAX_STEPS = 2000

# What the slots of one KV block hold: a number that stands for the KV group and all
# tokens up to the slot's position, or None.
Slots = list[int | None]


@dataclass
class Transfer:
    job: TransferJob
    is_store: bool
    due: int  # the step whose output reports it
    copied: bool = False


@dataclass
class KVModel:
    blocks_per_chunk: int
    # The value of each token position, per request and KV group.
    values: dict[str, list[list[int]]] = field(default_factory=dict)
    gpu: dict[int, Slots] = field(default_factory=dict)
    cpu: dict[tuple[int, int], Slots] = field(default_factory=dict)
    transfers: dict[int, Transfer] = field(default_factory=dict)

    def slots(self, block_id: int) -> Slots:
        return self.gpu.setdefault(block_id, [None] * BLOCK_SIZE)

    def _blocks(self, transfer: Transfer) -> Iterator[tuple[int, int, tuple[int, int]]]:
        """Each copied GPU block with its KV group and its place in the CPU tier."""
        job = transfer.job
        gpu, cpu = job.src_spec, job.dst_spec
        if not transfer.is_store:
            gpu, cpu = cpu, gpu
        assert isinstance(gpu, GPULoadStoreSpec) and isinstance(cpu, CPULoadStoreSpec)
        block_ids, chunk_ids = iter(gpu.block_ids), iter(cpu.block_ids)
        for group_idx, (size, first) in enumerate(
            zip(gpu.group_sizes, gpu.block_indices)
        ):
            chunk_id = -1
            for idx in range(first, first + size):
                offset = idx % self.blocks_per_chunk
                if idx == first or offset == 0:
                    chunk_id = int(next(chunk_ids))
                if block_id := int(next(block_ids)):
                    yield group_idx, block_id, (chunk_id, offset)

    def copy(self, transfer: Transfer) -> None:
        if transfer.copied:
            return
        transfer.copied = True
        req_id = transfer.job.req_id
        own = [
            [values[i : i + BLOCK_SIZE] for i in range(0, len(values), BLOCK_SIZE)]
            for values in self.values[req_id]
        ]
        for group_idx, block_id, place in self._blocks(transfer):
            if transfer.is_store:
                slots = self.slots(block_id)
                assert slots in own[group_idx], (
                    f"{req_id} stores KV from block {block_id}, not its own"
                )
                self.cpu[place] = list(slots)
            else:
                slots = self.cpu[place]
                assert slots in own[group_idx], f"{req_id} loads KV that is not its own"
                self.gpu[block_id] = list(slots)


@dataclass(frozen=True)
class Setup:
    store_trigger: str
    window: bool
    async_scheduling: bool
    policy: str
    cpu_chunks: int
    blocks_per_chunk: int

    @property
    def max_in_flight(self) -> int:
        return 2 if self.async_scheduling else 1


def make_configs(
    setup: Setup, rng: random.Random, **extra_options: Any
) -> tuple[VllmConfig, KVCacheConfig]:
    options = {
        "cpu_bytes_to_use": setup.cpu_chunks * SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT,
        "blocks_per_chunk": setup.blocks_per_chunk,
        "store_trigger": setup.store_trigger,
        # A block takes 32 bytes per group, so some loads fit and others don't.
        "sync_load_budget_bytes": rng.choice([0, 128]),
        **extra_options,
    }
    if setup.store_trigger == "on_compute":
        options["offload_prompt_only"] = rng.random() < 0.5
    config = create_test_vllm_config(
        scheduler_config=SchedulerConfig(
            max_num_seqs=8,
            max_num_batched_tokens=32,
            max_model_len=96,
            is_encoder_decoder=False,
            long_prefill_token_threshold=16,
            policy=setup.policy,
            async_scheduling=setup.async_scheduling,
        ),
        cache_config=CacheConfig(block_size=BLOCK_SIZE, enable_prefix_caching=True),
        kv_transfer_config=KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config=options,
        ),
        device_config=DeviceConfig("cpu"),
    )
    # The CPU platform turns async scheduling off.
    config.scheduler_config.async_scheduling = setup.async_scheduling
    # Connectors are constructed after the layout is resolved.
    config.cache_config.kv_cache_layout = "LBNHC"
    full = AttentionSpec(
        block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    groups = [make_kv_cache_group(["full"], full)]
    if setup.window:
        layer = SlidingWindowManager.layer_config(full, sliding_window=SLIDING_WINDOW)
        groups.append(make_kv_cache_group(["window"], layer))
    # Room for the longest request alone, so that the others are often preempted.
    # With two steps in flight, the window group holds almost as many blocks as
    # the full group.
    num_blocks = 26
    if setup.window:
        num_blocks = 42 if setup.async_scheduling else 36
    return config, KVCacheConfig(
        num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups
    )


class Traffic:
    def __init__(self, setup: Setup):
        self.setup = setup
        self.rng = random.Random(repr(setup))
        self.kv = KVModel(setup.blocks_per_chunk)
        config, caches = self.make_configs()
        with set_current_vllm_config(config):
            self.scheduler = create_scheduler(
                config,
                num_blocks=caches.num_blocks,
                kv_cache_config=caches,
                hash_block_size=BLOCK_SIZE,
            )
        assert isinstance(self.scheduler, AsyncScheduler) == setup.async_scheduling
        init_none_hash(sha256)
        self.block_hasher = get_request_block_hasher(BLOCK_SIZE, sha256)
        self.prefixes = [self._tokens(8, 48) for _ in range(4)]
        self.requests: dict[str, Request] = {}
        self.outputs: dict[str, list[int]] = {}  # the tokens a request will sample
        # Scheduled steps whose output is due, with the tokens each request samples.
        self.in_flight: deque[tuple[int, SchedulerOutput, dict[str, list[int]]]] = (
            deque()
        )
        self.seen: Counter[str] = Counter()

    def make_configs(self) -> tuple[VllmConfig, KVCacheConfig]:
        return make_configs(self.setup, self.rng)

    def _tokens(self, low: int, high: int) -> list[int]:
        return [
            self.rng.randrange(1, 5000) for _ in range(self.rng.randrange(low, high))
        ]

    def add_request(self) -> None:
        rng = self.rng
        num = len(self.requests)
        if num % 12 == 0:
            self.prefixes[rng.randrange(4)] = self._tokens(8, 48)
        prefix = rng.choice(self.prefixes)
        prompt = prefix[: rng.randrange(5, len(prefix) + 1)] + self._tokens(1, 24)
        finished = [r for r in self.requests.values() if r.is_finished()][-4:]
        if finished and rng.random() < 0.4:
            # The next turn of a conversation.
            last = list(rng.choice(finished).all_token_ids)
            if len(last) < 64:
                prompt = last + self._tokens(1, 8)
        output = self._tokens(1, 14)
        max_tokens = len(output)
        if rng.random() < 0.5:
            # The scheduler learns of a stop token only after it has scheduled the
            # next step, if two steps are in flight.
            output[-1:] = [STOP_TOKEN, *self._tokens(2, 3)]
            max_tokens += 2
        params = SamplingParams(max_tokens=max_tokens, stop_token_ids=[STOP_TOKEN])
        params.update_from_generation_config({}, 50256)
        request = Request(
            request_id=f"req-{num}",
            prompt_token_ids=prompt,
            sampling_params=params,
            pooling_params=None,
            block_hasher=self.block_hasher,
            priority=rng.randrange(3),
            arrival_time=float(num),
        )
        self.requests[request.request_id] = request
        self.outputs[request.request_id] = output
        self.kv.values[request.request_id] = [
            list(
                accumulate(
                    prompt + output,
                    lambda prefix, token: hash((prefix, token)),
                    initial=group_idx,
                )
            )[1:]
            for group_idx in range(1 + self.setup.window)
        ]
        self.scheduler.add_request(request)

    def forward(self, output: SchedulerOutput) -> None:
        """Write the KV of the scheduled tokens, then check what each request reads."""
        tables = {
            req_id: self.scheduler.kv_cache_manager.get_block_ids(req_id)
            for req_id in output.num_scheduled_tokens
        }
        for req_id, num_tokens in output.num_scheduled_tokens.items():
            end = self.requests[req_id].num_computed_tokens
            for block_ids, values in zip(tables[req_id], self.kv.values[req_id]):
                for pos in range(end - num_tokens, end):
                    slots = self.kv.slots(block_ids[pos // BLOCK_SIZE])
                    slots[pos % BLOCK_SIZE] = values[pos]
        for req_id, groups in tables.items():
            end = self.requests[req_id].num_computed_tokens
            # The first scheduled token reaches back the furthest.
            first = end - output.num_scheduled_tokens[req_id]
            for group_idx, block_ids in enumerate(groups):
                values = self.kv.values[req_id][group_idx]
                start = max(0, first + 1 - SLIDING_WINDOW) if group_idx else 0
                for pos in range(start, end):
                    slots = self.kv.slots(block_ids[pos // BLOCK_SIZE])
                    assert slots[pos % BLOCK_SIZE] == values[pos], (
                        f"{req_id} reads wrong KV at token {pos} of {end}, "
                        f"group {group_idx}"
                    )

    def step(self, now: int) -> None:
        output = self.scheduler.schedule()
        meta = output.kv_connector_metadata
        assert isinstance(meta, OffloadingConnectorMetadata)
        # The worker submits ON_COMPUTE stores at the start of the next step.
        store_delay = 0 if self.setup.store_trigger == "on_preemption" else 1
        for job_id, job in meta.store_jobs.items():
            due = now + store_delay + self.rng.choice([0, 0, 1, 2, 5])
            self.kv.transfers[job_id] = Transfer(job, is_store=True, due=due)
        # The compute stream waits for these before it writes.
        for job_id in sorted(meta.jobs_to_flush or ()):
            self.kv.copy(self.kv.transfers[job_id])
        for job_id, job in meta.load_jobs.items():
            due = now if job.sync else now + self.rng.choice([0, 1, 2])
            self.kv.transfers[job_id] = Transfer(job, is_store=False, due=due)
            if job.sync:
                self.kv.copy(self.kv.transfers[job_id])
        self.forward(output)

        sampled = {}
        for req_id in output.num_scheduled_tokens:
            request = self.requests[req_id]
            next_idx = request.num_computed_tokens - request.num_prompt_tokens
            sampled[req_id] = (
                [] if request.is_prefill_chunk else [self.outputs[req_id][next_idx]]
            )
        self.in_flight.append((now, output, sampled))
        self.seen["stores"] += len(meta.store_jobs)
        self.seen["loads"] += len(meta.load_jobs)
        self.seen["preemptions"] += len(output.preempted_req_ids or ())
        if len(self.in_flight) == self.setup.max_in_flight:
            self.update()

    def update(self) -> None:
        step, output, sampled = self.in_flight.popleft()
        completed, received = {}, set()
        for job_id, transfer in list(self.kv.transfers.items()):
            if transfer.due > step:
                continue
            self.kv.copy(transfer)
            del self.kv.transfers[job_id]
            completed[job_id] = 1
            if not transfer.is_store and not transfer.job.sync:
                received.add(transfer.job.req_id)
        self.scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=list(sampled),
                sampled_token_ids=list(sampled.values()),
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=None,
                kv_connector_output=KVConnectorOutput(
                    finished_recving=received,
                    kv_connector_worker_meta=OffloadingWorkerMetadata(completed),
                ),
            ),
        )

    def interfere(self) -> None:
        """Abort a request or reset the caches now and then."""
        scheduler = self.scheduler
        if scheduler.running and self.rng.random() < 0.03:
            victim = self.rng.choice(scheduler.running)
            scheduler.finish_requests(victim.request_id, RequestStatus.FINISHED_ABORTED)
        # A reset needs every block that no running request holds.
        parked = [r for r in self.requests.values() if r not in scheduler.running]
        held = scheduler.kv_cache_manager.get_block_ids
        if (
            self.setup.max_in_flight == 1
            and self.rng.random() < 0.02
            and not any(any(held(r.request_id)) for r in parked)
        ):
            scheduler.reset_prefix_cache(
                reset_running_requests=True, reset_connector=True
            )

    def run(self) -> None:
        for now in range(MAX_STEPS):
            while len(self.scheduler.waiting) < 4 and len(self.requests) < NUM_REQUESTS:
                self.add_request()
            self.step(now)
            self.interfere()
            if not self.scheduler.requests and len(self.requests) == NUM_REQUESTS:
                break
        else:
            pytest.fail(f"{len(self.scheduler.requests)} requests are stuck")
        while not self.is_idle():
            now += 1
            assert now < 2 * MAX_STEPS, "the transfers never end"
            self.step(now)

    def is_idle(self) -> bool:
        return not self.kv.transfers

    @property
    def manager(self) -> OffloadingManager:
        connector = self.scheduler.connector
        assert isinstance(connector, OffloadingConnector)
        assert connector.connector_scheduler is not None
        return connector.connector_scheduler.manager

    @property
    def cpu_tier(self) -> OffloadingManager:
        return self.manager

    def check_nothing_is_pinned(self) -> None:
        """Once every request and transfer is done, each CPU chunk is free or
        evictable."""
        assert isinstance(self.cpu_tier, CPUOffloadingManager)
        assert self.cpu_tier.get_num_available_chunks() == self.setup.cpu_chunks


@pytest.mark.cpu_test
@pytest.mark.parametrize("blocks_per_chunk", [1, 2])
@pytest.mark.parametrize("cpu_chunks", [16, 64])
@pytest.mark.parametrize("policy", ["fcfs", "priority"])
@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("window", [False, True], ids=["full", "window"])
@pytest.mark.parametrize("store_trigger", ["on_compute", "on_preemption"])
def test_requests_read_their_own_kv(
    store_trigger, window, async_scheduling, policy, cpu_chunks, blocks_per_chunk
):
    traffic = Traffic(
        Setup(
            store_trigger,
            window,
            async_scheduling,
            policy,
            cpu_chunks,
            blocks_per_chunk,
        )
    )
    try:
        traffic.run()
        traffic.check_nothing_is_pinned()
    finally:
        traffic.scheduler.shutdown()
    assert traffic.seen["stores"] and traffic.seen["loads"], traffic.seen
    assert traffic.seen["preemptions"], traffic.seen
