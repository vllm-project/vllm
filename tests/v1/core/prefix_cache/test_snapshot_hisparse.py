# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot prefix caching with HiSparse: attention KV lives in the host pool and
is published only after its write-back, recurrent state in the GPU pool."""

import itertools
import random
from collections import deque
from collections.abc import Set
from dataclasses import replace
from typing import Any

import pytest

from tests.v1.core.prefix_cache.snapshot_cache_utils import check_cache
from tests.v1.core.test_prefix_caching import (
    HISPARSE_BLOCK_SIZE as BS,
)
from tests.v1.core.test_prefix_caching import (
    make_hisparse_kv_cache_config,
    make_request,
)
from tests.v1.core.utils import (
    create_scheduler,
    mamba_layer,
    new_kv_cache_group,
    new_mamba_spec,
)
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
    HiSparseConnectorWorkerMetadata,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.hisparse.snapshot import HiSparseSnapshotCoordinator
from vllm.v1.outputs import DraftTokenIds, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

pytestmark = pytest.mark.cpu_test

_ids = itertools.count()


@pytest.fixture(autouse=True)
def _none_hash():
    init_none_hash(sha256)


class Engine:
    """A HiSparse scheduler whose write-backs finish `delay` steps later. With
    `mixed`, the block sizes relate as in GLM-5.3-Flash: a turn can end inside an
    indexer block and inside a state's block. With `drafts`, every decode step
    verifies that many drafts, as MTP does, and accepts some of them."""

    def __init__(
        self,
        mode: str,
        gpu: int,
        host: int,
        delay: int,
        mamba: bool = True,
        detached: bool = False,
        mixed: bool = False,
        max_num_batched_tokens: int = 64,
        drafts: int = 0,
    ):
        self.delay = delay
        self.drafts = drafts
        self.writes: deque[dict[int, int]] = deque()
        template = create_scheduler(
            enable_prefix_caching=True,
            max_model_len=512,
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=4,
            num_blocks=gpu,
            num_speculative_tokens=drafts or None,
        )
        config = template.vllm_config
        config.num_hash_lookahead_tokens = int(drafts > 0)
        config.cache_config.prefix_caching_mode = mode
        config.kv_transfer_config = KVTransferConfig(
            kv_connector="HiSparseConnector", kv_role="kv_both"
        )
        kv_cache_config = make_hisparse_kv_cache_config(gpu, host)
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
        if mamba:
            layer = mamba_layer(
                new_mamba_spec(block_size=2 * BS if mixed else BS),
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

    def step(self, received: Set[str] = frozenset()) -> None:
        output = self.scheduler.schedule()
        metadata: Any = output.kv_connector_metadata
        command = metadata.command
        transfers = command.page_transfers if command is not None else ()
        self.writes.append({t.transfer_id: 1 for t in transfers})
        done = self.writes.popleft() if len(self.writes) > self.delay else {}
        ids = list(output.num_scheduled_tokens)
        sampled = []
        for rid in ids:
            request = self.scheduler.requests.get(rid)
            ready = request and request.num_computed_tokens >= request.num_tokens
            accepted = 0
            if output.scheduled_spec_decode_tokens.get(rid):
                accepted = request.num_tokens % (self.drafts + 1)
            sampled.append([7] * (1 + accepted) if ready else [])
        self.scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=ids,
                sampled_token_ids=sampled,
                kv_connector_output=KVConnectorOutput(
                    finished_recving=set(received),
                    kv_connector_worker_meta=HiSparseConnectorWorkerMetadata(
                        done, done
                    ),
                ),
            ),
        )
        if self.drafts:
            rids = [request.request_id for request in self.scheduler.running]
            drafts = [[7] * self.drafts for _ in rids]
            self.scheduler.update_draft_token_ids(DraftTokenIds(rids, drafts))
        if isinstance(self.coordinator, HiSparseSnapshotCoordinator):
            check_cache(self.cache)

    def _request(self, prompt: list[int], rid: str | None = None, **kwargs: Any):
        lookahead = self.manager.block_pool.num_hash_lookahead_tokens
        kwargs["num_hash_lookahead_tokens"] = lookahead
        return make_request(rid or f"r{next(_ids)}", prompt, BS, sha256, **kwargs)

    def add(self, prompt: list[int], max_tokens: int = 1, rid: str | None = None):
        params = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
        request = self._request(prompt, rid, sampling_params=params)
        self.scheduler.add_request(request)
        return request

    def finish(self) -> None:
        """Run until every request is done, but not every write-back."""
        for _ in range(3000):
            if not self.scheduler.requests:
                return
            self.step()
        raise AssertionError("stuck")

    def run(self, *prompts: list[int], max_tokens: int = 1) -> list[Request]:
        requests = [self.add(prompt, max_tokens) for prompt in prompts]
        self.finish()
        while any(self.writes):
            self.step()
        return requests

    def hit(self, prompt: list[int]) -> int:
        """Length of the hit. A snapshot must hold blocks of this prompt only."""
        probe = self._request(prompt)
        hit, length, _ = self.manager.get_computed_blocks(probe)
        if not isinstance(self.coordinator, HiSparseSnapshotCoordinator):
            return length
        for gid, blocks in enumerate(hit.blocks):
            manager = self.coordinator.single_type_managers[gid]
            size = manager.block_size
            for i, block in enumerate(blocks[: cdiv(length, size)]):
                if block.is_null:
                    continue
                end = min((i + 1) * size, length)
                key = make_block_hash_with_group_id(
                    probe.block_hashes[end // BS - 1], gid
                )
                assert key in manager.block_pool.block_keys(block)
        return length

    def check_idle(self) -> None:
        check_cache(self.cache, quiescent=True)
        assert not self.coordinator._checkpoints and not self.coordinator._publishing
        for pool in (self.manager.block_pool, self.host_pool):
            assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1


def _reuse_all_free_blocks(pool: BlockPool) -> None:
    pool.free_blocks(pool.get_new_blocks(pool.get_num_free_blocks()))


def _prompts(seed: int, num: int = 24) -> list[list[int]]:
    """Multi-turn conversations with forks and a shared system prompt. Follow-ups
    contain the first 20 tokens of the answer."""
    rng = random.Random(seed)
    sessions = [list(range(40))]
    prompts = [sessions[0]]
    for _ in range(num):
        base = rng.choice(sessions)
        if rng.random() < 0.3:
            base = base[: rng.randrange(len(base) + 1)]
        tail = [rng.randrange(1000, 2000) for _ in range(rng.randrange(1, 40))]
        prompts.append((base + tail)[:240])
        sessions.append(prompts[-1] + [7] * 20)
    return prompts


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("max_tokens", [1, 20])
@pytest.mark.parametrize("delay", [0, 1, 3])
@pytest.mark.parametrize("pages", [3, 4, 5])
@pytest.mark.parametrize("detached", [False, True])
def test_snapshot_waits_for_its_attention_kv(
    delay: int, max_tokens: int, mixed: bool, pages: int, detached: bool
):
    """No hit before the write-back is done, and one right after it, also if the
    request is gone and others used every free GPU block meanwhile. With `mixed`, 3
    pages end inside the block of the state, and 5 inside the second indexer block."""
    engine = Engine(
        "snapshot",
        gpu=128,
        host=64,
        delay=delay,
        mixed=mixed,
        detached=detached,
        max_num_batched_tokens=128,  # The whole prompt in one step.
    )
    prompt = list(range(pages * BS + 1))
    engine.add(prompt, max_tokens)
    engine.step()
    for _ in range(delay):
        assert engine.hit(prompt) == 0
        _reuse_all_free_blocks(engine.manager.block_pool)
        engine.step()
    assert engine.hit(prompt) == pages * BS
    assert not any(engine.coordinator._checkpoints.values()), (
        "still held after its KV is published"
    )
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


def test_new_state_serves_with_attention_kv_of_another_request():
    """The second prompt saves a state at the fork. All else that a third one needs
    there was published by the first, so it need not wait for the second."""
    engine = Engine("snapshot", gpu=400, host=400, delay=5)
    shared = list(range(3 * BS))
    engine.run(shared + [1000] * 3 * BS)
    assert engine.hit(shared + [3000]) == 0
    engine.add(shared + [2000] * 2 * BS, max_tokens=20)
    engine.step()
    engine.step()
    assert engine.hit(shared + [3000]) == 3 * BS
    engine.run()
    engine.check_idle()


@pytest.mark.parametrize("short_pool", ["gpu", "host"])
def test_new_state_serves_with_attention_kv_that_no_snapshot_holds(short_pool: str):
    """The GPU pool ran out, or the host pool lacked one page and gave up 4. Once the
    state is computed again, it need not wait until the same KV is written back."""
    engine = Engine("snapshot", gpu=400, host=400, delay=5)
    pages = 4
    prompt = list(range(pages * BS + 1))
    engine.run(prompt)
    if short_pool == "gpu":
        _reuse_all_free_blocks(engine.manager.block_pool)
    else:
        pool = engine.host_pool
        pool.free_blocks(pool.get_new_blocks(pool.free_block_queue.num_free_blocks + 1))
        pages = 3
        prompt = prompt[: pages * BS + 1]
    assert engine.hit(prompt) == 0
    engine.add(prompt, max_tokens=20)
    engine.step()
    engine.step()
    assert engine.hit(prompt) == pages * BS
    engine.run()
    engine.check_idle()


@pytest.mark.parametrize("short_pool", ["gpu", "host"])
def test_eviction_frees_a_block_in_the_short_pool(short_pool: str):
    """The oldest snapshot shares its attention KV with the next turn, so dropping it
    frees a state in the GPU pool, but nothing in the host pool."""
    engine = Engine("snapshot", gpu=400, host=400, delay=0)
    turn, other = list(range(BS + 1)), list(range(1000, 1000 + BS + 1))
    next_turn = list(range(2 * BS + 1))
    for prompt in (turn, next_turn, other, next_turn):
        engine.run(prompt)
    pool = engine.host_pool if short_pool == "host" else engine.manager.block_pool
    pool.free_blocks(pool.get_new_blocks(pool.free_block_queue.num_free_blocks + 1))
    hits = [engine.hit(prompt) // BS for prompt in (turn, next_turn, other)]
    assert hits == ([1, 2, 0] if short_pool == "host" else [0, 2, 1])
    engine.check_idle()


@pytest.mark.parametrize(("detached", "delay"), [(False, 4), (True, 1)])
def test_states_waiting_for_a_write_back_do_not_block_their_request(detached, delay):
    """They fill the rest of a GPU pool that is just large enough. Preempting the
    request would drop its write-backs, so it would never finish."""
    engine = Engine(
        "snapshot", 20, 300, delay, detached=detached, max_num_batched_tokens=200
    )
    (request,) = engine.run(list(range(100)), max_tokens=60)
    assert request.num_preemptions == 0
    engine.check_idle()


@pytest.mark.parametrize("pages", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("mixed", [False, True])
def test_load_is_a_hit_right_away(mixed: bool, pages: int):
    """Its attention KV is published before its state is cached, also if both end
    inside the first indexer block."""
    engine = Engine("snapshot", gpu=400, host=400, delay=2, mixed=mixed)
    engine.manager.can_load_recurrent_state = True
    engine.scheduler.connector.get_num_new_matched_tokens = lambda request, num: (
        pages * BS - num,
        True,
    )
    prompt = list(range(pages * BS + 1))
    request = engine.add(prompt, max_tokens=BS)
    engine.step()
    engine.step(received={request.request_id})
    engine.step()
    assert engine.hit(prompt) == pages * BS


def test_fork_shares_the_attention_kv_that_is_held():
    """The second prompt forks where no state exists yet, so it computes the shared
    part again. With a copy of its own, the snapshot at the fork would go once the
    host pool runs short, while the first one still holds the same KV."""
    engine = Engine("snapshot", gpu=400, host=64, delay=1)
    shared = list(range(4 * BS))
    engine.run(shared + [1000] * (4 * BS + 1))
    engine.run(shared + [2000] * (4 * BS + 1))
    assert engine.hit(shared + [3000]) == 4 * BS
    for pool in (engine.manager.block_pool, engine.host_pool):
        held = [block.block_hash for block in pool.blocks if block.cache_ref_cnt]
        assert len(held) == len(set(held))
    engine.check_idle()


@pytest.mark.parametrize("delay", [0, 2])
def test_next_turn_resumes_inside_an_indexer_block(delay: int):
    """A prompt of 5 pages ends inside the second indexer block (4 pages each). The
    next turn resumes there, not a turn earlier, also after the block was filled."""
    engine = Engine("snapshot", gpu=400, host=400, delay=delay, mixed=True)
    (request,) = engine.run(list(range(5 * BS + 1)), max_tokens=2 * BS)
    history = [*request.all_token_ids]
    assert engine.hit(history + [0]) == 5 * BS
    engine.run(history + [1] * 10 * BS)
    assert engine.hit(history + [0]) == 5 * BS
    engine.check_idle()


def test_freed_request_id_can_be_reused():
    """The first request still waits for a write-back when the second one starts with
    the same ID. Neither may build on the prefix that the other resumed from."""
    engine = Engine("snapshot", gpu=400, host=400, delay=3)
    first, second = (list(range(i, i + 6 * BS + 1)) for i in (0, 1000))
    engine.run(first[: 2 * BS + 1])
    engine.run(second[: 3 * BS + 1])
    engine.add(first, rid="same")
    engine.finish()
    assert engine.coordinator._publishing
    engine.add(second, max_tokens=30, rid="same")
    engine.run()
    assert engine.hit(first) == engine.hit(second) == 6 * BS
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
    old = [node.position for node in engine.cache.eviction.deprioritized]
    assert old == turns[:1]


@pytest.mark.parametrize(
    "status", [RequestStatus.FINISHED_ABORTED, RequestStatus.PREEMPTED]
)
def test_interrupted_request_leaves_nothing_behind(status: RequestStatus):
    """A preempted request does not publish what is still being copied."""
    engine = Engine("snapshot", gpu=400, host=400, delay=3)
    prompt = list(range(4 * BS + 1))
    request = engine.add(prompt, max_tokens=5)
    engine.step()
    engine.step()
    assert engine.coordinator._checkpoints
    if status == RequestStatus.PREEMPTED:
        engine.scheduler.running.remove(request)
        engine.scheduler._preempt_request(request, 0.0)
        assert (
            not engine.coordinator._checkpoints and not engine.coordinator._publishing
        )
    else:
        engine.scheduler.finish_requests(request.request_id, status)
        assert engine.coordinator._publishing
    engine.run()
    assert engine.hit(prompt) == 4 * BS
    engine.check_idle()


def test_loaded_prefix_is_committed():
    """A finished load puts attention KV in the host pool before the other groups
    cache theirs. An old state at a shorter position must not stop the commit. The
    end of the answer is kept too, although its last KV is published late."""
    engine = Engine("snapshot", gpu=400, host=64, delay=2)
    prompt = list(range(4 * BS + 1))
    engine.run(prompt[: 2 * BS + 1])
    _reuse_all_free_blocks(engine.host_pool)
    engine.manager.can_load_recurrent_state = True
    engine.scheduler.connector.get_num_new_matched_tokens = lambda request, num: (
        4 * BS - num,
        True,
    )
    request = engine.add(prompt, max_tokens=BS)
    engine.step()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    engine.step(received={request.request_id})
    engine.step()
    assert engine.hit(prompt) == 4 * BS
    assert engine.hit(prompt[: 2 * BS + 1]) == 2 * BS
    engine.run()
    assert engine.hit([*request.all_token_ids, 0]) == 5 * BS
    engine.check_idle()


@pytest.mark.parametrize("delay", [0, 2])
@pytest.mark.parametrize(
    ("seed", "detached", "drafts"),
    [(0, False, 0), (1, True, 0), (2, True, 0), (0, False, 2), (1, True, 2)],
)
def test_hits_equal_block_mode_without_pressure(
    seed: int, detached: bool, drafts: int, delay: int
):
    snapshot, block = (
        Engine(mode, gpu=2000, host=2000, delay=delay, detached=detached, drafts=drafts)
        for mode in ("snapshot", "block")
    )
    assert not isinstance(block.coordinator, HiSparseSnapshotCoordinator)
    for prompt in _prompts(seed):
        assert snapshot.hit(prompt) == block.hit(prompt)
        for engine in (snapshot, block):
            engine.run(prompt, max_tokens=20)
    snapshot.check_idle()


@pytest.mark.parametrize(("gpu", "host"), [(48, 400), (400, 20), (48, 24)])
@pytest.mark.parametrize(
    ("seed", "detached", "drafts"),
    [(0, False, 0), (1, True, 0), (2, True, 0), (0, False, 2), (1, True, 2)],
)
@pytest.mark.parametrize("mixed", [False, True])
def test_pressure_leaks_nothing(
    seed: int, detached: bool, drafts: int, gpu: int, host: int, mixed: bool
):
    """Short pools force evictions and preemptions while writes are in flight."""
    if mixed:
        gpu = gpu * 3 // 5  # Its indexer blocks and states cover more tokens.
    engine = Engine(
        "snapshot",
        gpu=gpu,
        host=host,
        delay=2,
        detached=detached,
        mixed=mixed,
        drafts=drafts,
    )
    prompts = _prompts(seed)
    requests = []
    for i in range(0, len(prompts), 3):
        requests += engine.run(*prompts[i : i + 3], max_tokens=60)
    assert any(request.num_preemptions for request in requests)
    engine.check_idle()
    assert engine.manager.reset_prefix_cache()


@pytest.mark.parametrize("mamba", [True, False])
def test_auto_uses_snapshots_only_with_recurrent_layers(mamba: bool):
    engine = Engine("auto", gpu=128, host=64, delay=0, mamba=mamba)
    assert isinstance(engine.coordinator, HiSparseSnapshotCoordinator) == mamba
