# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot prefix caching with HiSparse: attention KV lives in the host pool and
is published only after its write-back, recurrent state in the GPU pool."""

import itertools
from collections import deque
from dataclasses import replace
from typing import Any
from unittest.mock import Mock

import pytest

from tests.v1.core import test_prefix_caching, utils
from tests.v1.core.prefix_cache.snapshot_cache_utils import (
    check_cache,
    check_hit,
    multi_turn_prompts,
)
from tests.v1.core.utils import new_kv_cache_group
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
    HiSparseConnectorWorkerMetadata,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.hisparse.snapshot import HiSparseSnapshotCoordinator
from vllm.v1.outputs import DraftTokenIds, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

pytestmark = pytest.mark.cpu_test

BS = test_prefix_caching.HISPARSE_BLOCK_SIZE
_ids = itertools.count()


@pytest.fixture(autouse=True)
def _none_hash():
    init_none_hash(sha256)


class Engine:
    """A HiSparse scheduler whose write-backs finish `delay` steps later. With `mixed`,
    a turn can end inside an indexer block and a state's block, as in GLM-5.3-Flash.
    With `drafts`, decode steps verify that many drafts and accept some of them."""

    def __init__(
        self,
        mode: str,
        gpu: int,
        host: int,
        delay: int,
        layers: str = "mamba",
        detached: bool = False,
        mixed: bool = False,
        drafts: int = 0,
    ):
        self.delay = delay
        self.drafts = drafts
        self.writes: deque[dict[int, int]] = deque()
        template = utils.create_scheduler(
            enable_prefix_caching=True,
            max_model_len=512,
            max_num_batched_tokens=128,
            max_num_seqs=4,
            num_blocks=gpu,
            num_speculative_tokens=drafts or None,
        )
        config = template.vllm_config
        config.num_hash_lookahead_tokens = drafts
        config.cache_config.prefix_caching_mode = mode
        config.kv_transfer_config = KVTransferConfig(
            kv_connector="HiSparseConnector", kv_role="kv_both"
        )
        kv_cache_config = test_prefix_caching.make_hisparse_kv_cache_config(gpu, host)
        kv_cache_config.prefix_cache_retention_interval = 0
        groups = kv_cache_config.kv_cache_groups
        if mixed:
            (spec,) = groups[1].kv_cache_specs.values()
            groups[1] = new_kv_cache_group(
                ["indexer"],
                replace(spec, block_size=4 * BS),
                enable_kv_transfer=False,
                role=groups[1].role,
            )
        if "swa" in layers:
            layer = utils.sliding_window_layer(utils.new_kv_cache_spec(BS), 20)
            groups.append(new_kv_cache_group(["w"], layer))
        if "mamba" in layers:
            layer = utils.mamba_layer(
                utils.new_mamba_spec(block_size=2 * BS if mixed else BS),
                enable_prefix_caching=True,
                num_prefill_checkpoint_blocks=int(detached),
                prefill_checkpoint_alignment=BS if detached else None,
            )
            groups.append(new_kv_cache_group(["m"], layer))
        self.scheduler = Scheduler(
            vllm_config=config,
            kv_cache_config=kv_cache_config,
            block_size=4 * BS if mixed else BS,
            hash_block_size=BS,
            collect_stats=True,
            structured_output_manager=template.structured_output_manager,
        )
        self.manager = self.scheduler.kv_cache_manager
        self.coordinator: Any = self.manager.coordinator
        self.host_pool = self.coordinator.single_type_managers[0].block_pool

    @property
    def cache(self):
        assert isinstance(self.coordinator, HiSparseSnapshotCoordinator)
        return self.coordinator.snapshot_cache

    def step(self) -> None:
        output = self.scheduler.schedule()
        metadata: Any = output.kv_connector_metadata
        command = metadata.command
        transfers = command.page_transfers if command is not None else ()
        self.writes.append({t.transfer_id: 1 for t in transfers})
        done = self.writes.popleft() if len(self.writes) > self.delay else {}
        sampled = []
        for rid in output.num_scheduled_tokens:
            request = self.scheduler.requests[rid]
            ready = request.num_computed_tokens >= request.num_tokens
            accepted = 0
            if output.scheduled_spec_decode_tokens.get(rid):
                accepted = request.num_tokens % (self.drafts + 1)
            sampled.append([7] * (1 + accepted) if ready else [])
        result = ModelRunnerOutput(list(output.num_scheduled_tokens), sampled)
        result.kv_connector_output = KVConnectorOutput(
            kv_connector_worker_meta=HiSparseConnectorWorkerMetadata(done, done)
        )
        self.scheduler.update_from_output(output, result)
        if self.drafts:
            rids = [request.request_id for request in self.scheduler.running]
            drafts = [[7] * self.drafts for _ in rids]
            self.scheduler.update_draft_token_ids(DraftTokenIds(rids, drafts))
        if isinstance(self.coordinator, HiSparseSnapshotCoordinator):
            check_cache(self.cache)

    def _request(self, prompt: list[int], rid: str | None = None, **kwargs: Any):
        kwargs["num_hash_lookahead_tokens"] = self.drafts
        rid = rid or f"r{next(_ids)}"
        return test_prefix_caching.make_request(rid, prompt, BS, sha256, **kwargs)

    def add(self, prompt: list[int], max_tokens: int = 1, rid: str | None = None):
        params = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
        request = self._request(prompt, rid, sampling_params=params)
        self.scheduler.add_request(request)
        return request

    def run(self, *prompts: list[int], max_tokens: int = 1) -> list[Request]:
        requests = [self.add(prompt, max_tokens) for prompt in prompts]
        for _ in range(3000):
            if self.scheduler.requests or any(self.writes):
                self.step()
        assert not self.scheduler.requests, "stuck"
        return requests

    def hit(self, prompt: list[int]) -> int:
        probe = self._request(prompt)
        if isinstance(self.coordinator, HiSparseSnapshotCoordinator):
            end = min(len(prompt) - 1, len(probe.block_hashes) * BS)
            check_hit(self.cache, probe.block_hashes, end)
        return self.manager.get_computed_blocks(probe)[1]

    def check_idle(self) -> None:
        check_cache(self.cache, quiescent=True)
        for pool in (self.manager.block_pool, self.host_pool):
            assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1


def _reuse_all_free_blocks(pool: BlockPool) -> None:
    pool.free_blocks(pool.get_new_blocks(pool.get_num_free_blocks()))


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("delay", [0, 3])
@pytest.mark.parametrize("pages", [3, 4, 5])
def test_snapshot_waits_for_its_attention_kv(delay: int, mixed: bool, pages: int):
    """No hit before the write-back is done, and one right after it, also if the
    request is gone and others used every free GPU block meanwhile. With `mixed`, 3
    pages end inside the block of the state, and 5 inside the second indexer block."""
    engine = Engine("snapshot", gpu=128, host=64, delay=delay, mixed=mixed)
    prompt = list(range(pages * BS + 1))
    engine.add(prompt)
    engine.step()
    for _ in range(delay):
        assert engine.hit(prompt) == 0
        engine.step()
    assert engine.hit(prompt) == pages * BS
    engine.run()
    engine.check_idle()


def test_state_serves_again_when_its_attention_kv_is_back():
    """The host pool ran out, the GPU pool did not. Recomputing the KV for a longer
    prompt makes the old state reusable, without computing it again."""
    engine = Engine("snapshot", gpu=400, host=64, delay=1)
    prompt = list(range(4 * BS + 1))
    engine.run(prompt)
    _reuse_all_free_blocks(engine.host_pool)
    check_cache(engine.cache, quiescent=True)
    assert engine.hit(prompt) == 0
    engine.run(prompt + [1] * 3 * BS)
    assert engine.hit(prompt + [2]) == 4 * BS
    engine.check_idle()


def test_hit_reads_the_written_copy_of_a_page():
    """The snapshot holds the pages of the first request, whose write-backs take long.
    A second request has computed and written the same prefix meanwhile."""
    engine = Engine("snapshot", gpu=400, host=400, delay=0)
    prompt = list(range(4 * BS + 1))
    engine.add(prompt, max_tokens=40)
    engine.delay = 100
    for _ in range(3):
        engine.step()
    engine.writes.clear()
    engine.delay = 0
    engine.add(prompt, max_tokens=2)
    for _ in range(4):
        engine.step()
    assert engine.hit(prompt) == 4 * BS


def test_running_request_keeps_its_state_during_the_write_back():
    """Others use every free GPU block meanwhile."""
    engine = Engine("snapshot", gpu=128, host=64, delay=3)
    prompt = list(range(3 * BS + 1))
    engine.add(prompt, max_tokens=20)
    engine.step()
    for _ in range(3):
        pool = engine.manager.block_pool
        pool.free_blocks(pool.get_new_blocks(pool.free_block_queue.num_free_blocks))
        engine.step()
    assert engine.hit(prompt) == 3 * BS
    engine.run()
    engine.check_idle()


def test_freed_request_id_can_be_reused():
    """The first request still waits for a write-back when the second one starts with
    the same ID. Neither may build on the prefix that the other resumed from."""
    engine = Engine("snapshot", gpu=400, host=400, delay=3)
    first, second = (list(range(i, i + 6 * BS + 1)) for i in (0, 1000))
    engine.run(first[: 2 * BS + 1])
    engine.run(second[: 3 * BS + 1])
    engine.add(first, rid="same")
    for _ in range(2):
        engine.step()
    assert not engine.scheduler.requests
    assert engine.hit(first) < 6 * BS
    engine.add(second, max_tokens=30, rid="same")
    engine.run()
    assert engine.hit(first) == engine.hit(second) == 6 * BS
    engine.check_idle()


def test_request_can_end_where_its_last_hash_is_missing():
    """With drafts, a page gets its hash only once the tokens after it are known."""
    engine = Engine("snapshot", gpu=400, host=400, delay=3, drafts=2)
    prompt = list(range(3 * BS - 2))
    engine.run(prompt, max_tokens=3)
    engine.check_idle()


@pytest.mark.parametrize("fails", [False, True])
def test_remote_kv_serves_hits_once_it_has_arrived(fails: bool, monkeypatch):
    """As on a decode node: another connector fills the host pages and the states."""
    engine = Engine("snapshot", gpu=400, host=400, delay=1)
    prompt = list(range(4 * BS + 1))
    load = Mock(return_value=(4 * BS, True))
    connector = engine.scheduler.connector
    monkeypatch.setattr(connector, "get_num_new_matched_tokens", load)
    request = engine.add(prompt, max_tokens=5)
    engine.step()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert engine.hit(prompt) == 0
    load.return_value = (0, False)
    ids = {request.request_id}
    result = ModelRunnerOutput([], [])
    result.kv_connector_output = KVConnectorOutput(
        finished_recving=ids, failed_recving=ids if fails else set()
    )
    engine.scheduler.update_from_output(engine.scheduler.schedule(), result)
    check_cache(engine.cache)
    assert not fails or engine.hit(prompt) == 0
    engine.run()
    assert fails or engine.hit(prompt) == 4 * BS
    engine.check_idle()


def test_freed_request_ages_its_previous_turns_only_once():
    """Waiting for the last write-back must not count as a turn of its own: the
    previous turn stays for a rollback, the one before it goes first."""
    engine = Engine("snapshot", gpu=400, host=400, delay=3)
    prompt = list(range(2 * BS + 1))
    turns = []
    for _ in range(3):
        engine.run(prompt, max_tokens=2 * BS)
        turns.append(max(node.position for node in engine.cache.nodes.values()))
        prompt = prompt + [7] * 2 * BS + [len(turns)] * BS
    old = [node.position for node, used in engine.cache.eviction.items() if used < 0]
    assert old and max(old) <= turns[0]


@pytest.mark.parametrize("layers", ["mamba", "swa", "swa+mamba"])
def test_preemption_leaves_the_prefix_to_others_that_computed_it(layers: str):
    """The first request is preempted before its host pages are written. The second
    has pages of its own for the same prefix, so its snapshots must survive."""
    engine = Engine("snapshot", gpu=400, host=400, delay=4, layers=layers)
    prompt = list(range(3 * BS + 1))
    first = engine.add(prompt, max_tokens=30)
    engine.step()
    second = engine.add(prompt + [5] * 2 * BS, max_tokens=30)
    engine.step()
    engine.step()
    engine.scheduler.running.remove(first)
    engine.scheduler._preempt_request(first, 0.0)
    check_cache(engine.cache)
    engine.run()
    assert engine.hit(prompt) == 3 * BS
    assert engine.hit([*second.all_token_ids, 0]) >= 5 * BS
    engine.check_idle()


# Every option of the scheduler that changes which snapshots are taken or when.
SETUPS = [
    *(dict(layers=layers) for layers in ("swa", "swa+mamba", "mamba")),
    *(dict(detached=detached, drafts=2) for detached in (False, True)),
    *(dict(detached=detached, mixed=True) for detached in (False, True)),
]


@pytest.mark.parametrize(("gpu", "host"), [(40, 400), (400, 20), (40, 24)])
@pytest.mark.parametrize("options", SETUPS)
def test_pressure_leaks_nothing(options: dict, gpu: int, host: int):
    """Short pools force evictions and preemptions while writes are in flight."""
    if options.get("mixed"):
        gpu = gpu * 3 // 5  # Its indexer blocks and states cover more tokens.
    engine = Engine("snapshot", gpu=gpu, host=host, delay=2, **options)
    prompts = multi_turn_prompts(0, 24, 240)
    requests = [engine.add(prompt, max_tokens=60) for prompt in prompts]
    for i in range(500):
        engine.step()
        engine.hit(prompts[i % len(prompts)])
    assert any(request.num_preemptions for request in requests)
    engine.run()
    engine.check_idle()
    assert engine.manager.reset_prefix_cache()


@pytest.mark.parametrize("options", SETUPS[1:5])
@pytest.mark.parametrize("delay", [0, 3])
def test_hits_equal_block_mode_without_pressure(options: dict, delay: int):
    snapshot, block = (
        Engine(mode, gpu=4000, host=2000, delay=delay, **options)
        for mode in ("snapshot", "block")
    )
    for prompt in multi_turn_prompts(0, 24, 240):
        assert snapshot.hit(prompt) == block.hit(prompt)
        for engine in (snapshot, block):
            engine.run(prompt, max_tokens=20)
    snapshot.check_idle()
