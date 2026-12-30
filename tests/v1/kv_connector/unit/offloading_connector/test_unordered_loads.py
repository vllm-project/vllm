# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV offload in MultiConnector next to a peer whose loads do not follow the
compute stream. When such a load gets a block that a store still reads, the
worker has to finish the store before the loads of the step start."""

import random
from collections import deque
from dataclasses import dataclass, field

import pytest

from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_config,
)
from vllm.config import set_current_vllm_config
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiKVConnectorWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingWorkerMetadata,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.request import Request, RequestStatus

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 4
NUM_REQUESTS = 120
MAX_STEPS = 900


@dataclass
class PeerLoads(KVConnectorMetadata):
    """The GPU blocks that each load of this step may write once it starts."""

    blocks: dict[str, set[int]]
    # The offloading connector loads the other part of these prefixes.
    num_shared_loads: int


class UnorderedPeerConnector(KVConnectorBase_V1, SupportsHMA):
    """Has the first `num_peer_tokens` tokens of a prompt and, like a NIXL read,
    does not wait for the stores of the step."""

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self.group_ids = tuple(range(len(kv_cache_config.kv_cache_groups)))
        self.num_computed_tokens = 0
        self.loads: dict[str, set[int]] = {}
        self.num_shared_loads = 0
        self.served: set[str] = set()

    @property
    def has_unordered_loads(self):
        return True

    @property
    def requires_kv_delivery(self):
        return False

    @property
    def supports_load_range(self):
        return len(self.group_ids) == 1

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        self.num_computed_tokens = num_computed_tokens
        if request.kv_transfer_params is None or request.request_id in self.served:
            return 0, False
        num_peer_tokens = request.kv_transfer_params["num_peer_tokens"]
        return max(num_peer_tokens - num_computed_tokens, 0), True

    def get_loaded_kv_cache_group_ids(self, request):
        return self.group_ids

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if num_external_tokens:
            start = self.num_computed_tokens
            self._load(request, blocks, start, start + num_external_tokens)

    def update_state_after_alloc_for_range(self, request, blocks, load_range):
        self.num_shared_loads += 1
        self._load(request, blocks, load_range.start_token, load_range.end_token)

    def _load(self, request, blocks, start_token, end_token):
        first = start_token // BLOCK_SIZE
        last = cdiv(end_token, BLOCK_SIZE)
        self.loads[request.request_id] = {
            block_id
            for group_block_ids in blocks.get_block_ids()
            for block_id in group_block_ids[first:last]
            if block_id  # 0 is the null block
        }
        self.served.add(request.request_id)

    def build_connector_meta(self, scheduler_output):
        loads, self.loads = self.loads, {}
        num_shared_loads, self.num_shared_loads = self.num_shared_loads, 0
        return PeerLoads(loads, num_shared_loads)

    def request_finished_all_groups(self, request, block_ids):
        return False, None

    def start_load_kv(self, forward_context, **kwargs):
        pass

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def wait_for_save(self):
        pass


def _create_scheduler(
    rng, kind, store_trigger, async_scheduling, offload_idx, num_blocks=None
):
    offload = {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "cpu_bytes_to_use": 24 * SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT,
            "store_trigger": store_trigger,
        },
    }
    connectors = [
        {
            "kv_connector": "UnorderedPeerConnector",
            "kv_connector_module_path": __name__,
            "kv_role": "kv_consumer",
        }
    ]
    connectors.insert(offload_idx, offload)
    vllm_config = create_vllm_config(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "connectors": connectors,
            "load_policy": "range_aware"
            if kind == "full"
            else rng.choice([None, "range_aware"]),
        },
        max_num_seqs=8,
        max_num_batched_tokens=48,
        max_model_len=512,
        block_size=BLOCK_SIZE,
    )
    vllm_config.scheduler_config.async_scheduling = async_scheduling
    vllm_config.scheduler_config.long_prefill_token_threshold = 16
    vllm_config.scheduler_config.policy = rng.choice(["fcfs", "priority"])
    # Room for the longest request, and few enough blocks to preempt requests and
    # to reuse freed blocks at once.
    kv_cache_config = make_kv_cache_config(
        block_size=BLOCK_SIZE,
        num_blocks=num_blocks or {"full": 26, "sliding_window": 41, "mamba": 34}[kind],
        swa_enabled=kind == "sliding_window",
        sw_size=12,
        mamba_enabled=kind == "mamba",
        enable_prefix_caching=True,
    )
    if kind == "mamba":
        kv_cache_config.prefix_cache_retention_interval = 0
        kv_cache_config.cache_hit_alignment_tokens = BLOCK_SIZE
        vllm_config.cache_config.prefix_cache_retention_interval = 0
        vllm_config.scheduler_config.scheduler_reserve_full_isl = False
    with set_current_vllm_config(vllm_config):
        return create_scheduler(
            vllm_config,
            num_blocks=kv_cache_config.num_blocks,
            kv_cache_config=kv_cache_config,
            hash_block_size=BLOCK_SIZE,
        )


def _create_random_request(rng, request_id):
    common_prefix_len = rng.randrange(0, 41)
    num_tokens = common_prefix_len + rng.randrange(5, 25)
    request = create_request(
        request_id=request_id,
        num_tokens=num_tokens,
        common_prefix_len=common_prefix_len,
        max_tokens=rng.randrange(1, 14),
        block_size=BLOCK_SIZE,
    )
    request.priority = rng.randrange(3)
    if rng.random() < 0.6:
        num_peer_tokens = (num_tokens - 1) // BLOCK_SIZE * BLOCK_SIZE
        request.kv_transfer_params = {"num_peer_tokens": num_peer_tokens}
    return request


@dataclass
class _Transfers:
    """What the worker still has to finish, and when it does."""

    rng: random.Random
    store_blocks: dict[int, set[int]] = field(default_factory=dict)
    due_jobs: dict[int, int] = field(default_factory=dict)
    due_peer_loads: dict[str, int] = field(default_factory=dict)
    # The async loads a request waits for: offload job ids and "peer".
    open_loads: dict[str, set[int | str]] = field(default_factory=dict)

    def start(self, step, offload_meta, peer_loads):
        for job_id, job in offload_meta.store_jobs.items():
            self.store_blocks[job_id] = {b for b in job.src_spec.block_ids if b}
            self.due_jobs[job_id] = step + self.rng.choice([0, 1, 1, 2, 3, 6])
        for job_id in offload_meta.jobs_to_wait:
            # Its copy has ended, and the report can still take some steps.
            self.store_blocks.pop(job_id, None)
        for job_id, job in offload_meta.load_jobs.items():
            self.due_jobs[job_id] = step
            if not job.sync:
                self.due_jobs[job_id] += self.rng.randrange(3)
                self.open_loads.setdefault(job.req_id, set()).add(job_id)
        for request_id in peer_loads:
            self.due_peer_loads[request_id] = step + self.rng.choice([0, 1, 2, 4])
            self.open_loads.setdefault(request_id, set()).add("peer")

    def finish(self, step):
        """Return the finished offload jobs, and the requests whose loads have
        all finished."""
        jobs = {job_id for job_id, due in self.due_jobs.items() if due <= step}
        for job_id in jobs:
            del self.due_jobs[job_id]
            self.store_blocks.pop(job_id, None)
        received = set()
        for request_id, loads in list(self.open_loads.items()):
            loads -= jobs
            if self.due_peer_loads.get(request_id, MAX_STEPS) <= step:
                del self.due_peer_loads[request_id]
                loads.discard("peer")
            if not loads:
                del self.open_loads[request_id]
                received.add(request_id)
        return jobs, received


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("store_trigger", ["on_compute", "on_preemption"])
@pytest.mark.parametrize("kind", ["full", "sliding_window", "mamba"])
def test_no_store_reads_a_block_when_an_unordered_load_starts(
    kind, store_trigger, async_scheduling
):
    rng = random.Random(f"peer {kind} {store_trigger} {async_scheduling}")
    # First, so that the peer can load the rest of a prefix that CPU memory has.
    offload_idx = 0 if kind == "full" else rng.randrange(2)
    scheduler = _create_scheduler(
        rng, kind, store_trigger, async_scheduling, offload_idx
    )
    transfers = _Transfers(rng)
    outputs: deque = deque()
    num_added = num_loads_next_to_a_store = num_waits = num_shared_loads = 0
    for step in range(MAX_STEPS):
        while len(scheduler.waiting) < 4 and num_added < NUM_REQUESTS:
            num_added += 1
            scheduler.add_request(_create_random_request(rng, num_added))

        output = scheduler.schedule()
        metadata = output.kv_connector_metadata.metadata
        peer_loads = metadata[1 - offload_idx].blocks
        transfers.start(step, metadata[offload_idx], peer_loads)
        read_by_stores = set().union(*transfers.store_blocks.values())
        for request_id, blocks in peer_loads.items():
            assert blocks.isdisjoint(read_by_stores), (step, request_id)
            num_loads_next_to_a_store += bool(read_by_stores)
        num_waits += bool(metadata[offload_idx].jobs_to_wait)
        num_shared_loads += metadata[1 - offload_idx].num_shared_loads

        requests = [
            scheduler.requests[req_id] for req_id in output.num_scheduled_tokens
        ]
        outputs.append((output, [(r, r.is_prefill_chunk) for r in requests]))
        if len(outputs) > async_scheduling:
            _update(scheduler, *outputs.popleft(), transfers.finish(step), offload_idx)

        if scheduler.running and rng.random() < 0.03:
            request = rng.choice(scheduler.running)
            scheduler.finish_requests(
                request.request_id, RequestStatus.FINISHED_ABORTED
            )
        if num_added == NUM_REQUESTS and not scheduler.requests:
            break
    else:
        pytest.fail(f"{len(scheduler.requests)} requests are stuck")
    assert num_loads_next_to_a_store and num_waits
    assert bool(num_shared_loads) == (kind == "full")
    scheduler.shutdown()


def _update(
    scheduler,
    output,
    scheduled: list[tuple[Request, bool]],
    finished: tuple[set[int], set[str]],
    offload_idx: int,
):
    jobs, received = finished
    worker_meta = [None, None]
    worker_meta[offload_idx] = OffloadingWorkerMetadata(
        completed_jobs=dict.fromkeys(jobs, 1)
    )
    runner_output = create_model_runner_output(
        [request for request, _ in scheduled],
        finished_recving=received or None,
        kv_connector_worker_meta=(
            MultiKVConnectorWorkerMetadata(tuple(worker_meta)) if jobs else None
        ),
    )
    for i, (_, is_prefill_chunk) in enumerate(scheduled):
        if is_prefill_chunk:
            runner_output.sampled_token_ids[i] = []
    scheduler.update_from_output(output, runner_output)


@pytest.mark.parametrize("reset", [False, True])
@pytest.mark.parametrize("peer_load", [False, True])
def test_only_an_unordered_load_makes_the_host_wait(peer_load, reset):
    """The compute wait covers a reused block that the step computes itself."""
    scheduler = _create_scheduler(
        random.Random(0), "full", "on_compute", False, 1, num_blocks=4
    )

    def schedule(request_id, num_peer_tokens):
        request = create_request(
            request_id=request_id, num_tokens=9, max_tokens=1, block_size=BLOCK_SIZE
        )
        if num_peer_tokens:
            request.kv_transfer_params = {"num_peer_tokens": num_peer_tokens}
        scheduler.add_request(request)
        output = scheduler.schedule()
        (block_ids,) = scheduler.kv_cache_manager.get_block_ids(request.request_id)
        return output, output.kv_connector_metadata.metadata[1], set(block_ids)

    output, metadata, _ = schedule(1, 0)
    ((job_id, job),) = metadata.store_jobs.items()
    scheduler.update_from_output(output, create_model_runner_output(scheduler.running))
    if reset:
        assert scheduler.reset_prefix_cache(reset_connector=True)

    _, metadata, block_ids = schedule(2, 8 if peer_load else 0)
    assert block_ids & set(job.src_spec.block_ids)  # reused before the store ends
    assert metadata.jobs_to_flush == {job_id}
    assert metadata.jobs_to_wait == ({job_id} if peer_load else set())
    scheduler.shutdown()
