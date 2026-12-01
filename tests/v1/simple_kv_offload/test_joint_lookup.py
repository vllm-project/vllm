# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Joint GPU+CPU prefix lookup of SimpleCPUOffloadConnector (lazy mode).

The tests drive the real scheduler, KV cache manager and connector. Residency
is set up directly in the GPU and CPU prefix caches: "G" registers a block of
the request's prefix in the GPU cache, "C" in the CPU cache, "B" in both and
"-" in neither. A pattern lists the logical blocks of one group from block 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_scheduler,
    set_mtp_config,
)
from vllm import SamplingParams
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.config.kv_events import KVEventsConfig
from vllm.distributed.kv_events import BlockStored
from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (
    SimpleCPUOffloadConnector,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    KVCacheBlock,
    get_request_block_hasher,
    init_none_hash,
    make_block_hash_with_group_id,
    maybe_convert_block_hash,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheTensor,
    MambaSpec,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.simple_kv_offload.manager import SimpleCPUOffloadScheduler
from vllm.v1.simple_kv_offload.metadata import (
    SimpleCPUOffloadMetadata,
    SimpleCPUOffloadWorkerMetadata,
)
from vllm.v1.simple_kv_offload.metrics import MetricName

from tests.v1.kv_connector.unit.offloading_connector.utils import (  # isort: skip
    make_kv_cache_group,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

BLOCK_SIZE = 16
init_none_hash(sha256)

_ATTN = AttentionSpec(
    block_size=BLOCK_SIZE, num_kv_heads=1, head_size=16, dtype=torch.float16
)
# Two Mamba layouts: the first two recurrent groups share a lookup policy,
# the third has its own (like Flash-Next's GDN groups and its PLE group).
_MAMBA_A = MambaSpec(block_size=BLOCK_SIZE, shapes=((1, 1),), dtypes=(torch.float32,))
_MAMBA_B = MambaSpec(block_size=BLOCK_SIZE, shapes=((2, 1),), dtypes=(torch.float32,))


def _tensor(spec, layers: list[str], num_blocks: int) -> KVCacheTensor:
    size = spec.page_size_bytes * num_blocks
    return KVCacheTensor(
        size=size,
        layers=layers,
        layer_stride=size,
        block_stride=spec.page_size_bytes,
    )


def _make_kv_cache_config(
    num_blocks: int,
    num_mamba: int = 0,
    num_spec_blocks: int = 0,
    scratch: bool = False,
    sliding_window: bool = False,
) -> KVCacheConfig:
    """Mamba groups first, then full attention, then optional extra groups
    (Flash-Next orders its groups the same way)."""
    groups: list[KVCacheGroup] = []
    tensors: list[KVCacheTensor] = []
    for i in range(num_mamba):
        spec = _MAMBA_A if i < 2 else _MAMBA_B
        name = f"mamba_{i}"
        groups.append(
            make_kv_cache_group(
                [name],
                spec,
                manager_config=MambaManager.config(
                    enable_prefix_caching=True,
                    num_speculative_blocks=num_spec_blocks,
                ),
            )
        )
        tensors.append(_tensor(spec, [name], num_blocks))
    groups.append(make_kv_cache_group(["attn"], _ATTN))
    tensors.append(_tensor(_ATTN, ["attn"], num_blocks))
    if scratch:
        ring = AttentionSpec(
            block_size=4,
            num_kv_heads=2,
            head_size=16,
            head_size_v=0,
            dtype=torch.float16,
        )
        groups.append(make_kv_cache_group(["ring"], ring, CircularBufferManager))
        tensors.append(_tensor(ring, ["ring"], num_blocks))
    if sliding_window:
        groups.append(
            make_kv_cache_group(
                ["swa"],
                _ATTN,
                SlidingWindowManager,
                SlidingWindowManager.config(sliding_window=BLOCK_SIZE * 2),
            )
        )
        tensors.append(_tensor(_ATTN, ["swa"], num_blocks))
    config = KVCacheConfig(
        num_blocks=num_blocks, kv_cache_tensors=tensors, kv_cache_groups=groups
    )
    config.prefix_cache_retention_interval = 0
    return config


def _make_vllm_config(
    num_cpu_blocks: int, lazy: bool, joint: bool | None, kv_events: bool
) -> VllmConfig:
    extra: dict = {"num_cpu_blocks": num_cpu_blocks, "lazy_offload": lazy}
    if joint is not None:
        extra["joint_lookup"] = joint
    config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=16,
            max_num_batched_tokens=256,
            max_model_len=4096,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
        ),
        model_config=ModelConfig(model="facebook/opt-125m", dtype="float16", seed=42),
        cache_config=CacheConfig(
            block_size=BLOCK_SIZE,
            gpu_memory_utilization=0.9,
            enable_prefix_caching=True,
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="SimpleCPUOffloadConnector",
            kv_role="kv_both",
            kv_connector_extra_config=extra,
        ),
        kv_events_config=KVEventsConfig(enable_kv_cache_events=True)
        if kv_events
        else None,
        device_config=DeviceConfig("cpu"),
    )
    config.scheduler_config.async_scheduling = False
    config.cache_config.prefix_cache_retention_interval = 0
    return config


@dataclass
class Engine:
    sched: Scheduler
    conn: SimpleCPUOffloadScheduler
    gpu: BlockPool
    cpu: BlockPool
    fa: int
    mamba: list[int]
    num_lookahead: int = 0

    def request(self, num_blocks: int, extra: int = 1, rid: str = "q") -> Request:
        tokens = list(range(1000, 1000 + num_blocks * BLOCK_SIZE + extra))
        return Request(
            rid,
            tokens,
            SamplingParams(max_tokens=4),
            None,
            block_hasher=get_request_block_hasher(
                BLOCK_SIZE, sha256, self.num_lookahead
            ),
        )

    def _put(self, pool: BlockPool, req: Request, group: int, idx: int):
        block = pool.get_new_blocks(1)[0]
        pool._insert_block_hash(
            make_block_hash_with_group_id(req.block_hashes[idx], group),
            block,
            num_tokens=(idx + 1) * BLOCK_SIZE,
        )
        pool.free_blocks([block])
        return block

    def place(self, req: Request, group: int, pattern: str) -> dict:
        """Register `req`'s blocks of `group` per pattern; returns
        {idx: (gpu block | None, cpu block | None)}."""
        placed = {}
        for idx, tier in enumerate(pattern):
            gpu = self._put(self.gpu, req, group, idx) if tier in "GB" else None
            cpu = self._put(self.cpu, req, group, idx) if tier in "CB" else None
            placed[idx] = (gpu, cpu)
        return placed

    def ckpt(self, req: Request, group: int, idx: int, tier: str):
        """Register a recurrent state for the boundary after block `idx`."""
        gpu = self._put(self.gpu, req, group, idx) if tier in "GB" else None
        cpu = self._put(self.cpu, req, group, idx) if tier in "CB" else None
        return gpu, cpu

    def table(self, req: Request) -> tuple[list[int], ...]:
        return self.sched.kv_cache_manager.get_block_ids(req.request_id)

    def finish_load(self, step, req: Request) -> None:
        self.sched.update_from_output(
            step, create_model_runner_output([], finished_recving={req.request_id})
        )


def make_engine(
    num_gpu_blocks: int = 64,
    num_cpu_blocks: int = 64,
    num_mamba: int = 0,
    num_spec_blocks: int = 0,
    scratch: bool = False,
    sliding_window: bool = False,
    lazy: bool = True,
    joint: bool | None = None,
    kv_events: bool = False,
    num_lookahead: int = 0,
) -> Engine:
    config = _make_vllm_config(num_cpu_blocks, lazy, joint, kv_events)
    if num_lookahead:
        set_mtp_config(config, num_lookahead)
    kv_config = _make_kv_cache_config(
        num_gpu_blocks, num_mamba, num_spec_blocks, scratch, sliding_window
    )
    sched = create_scheduler(
        config,
        num_blocks=num_gpu_blocks,
        kv_cache_config=kv_config,
        hash_block_size=BLOCK_SIZE,
    )
    assert isinstance(sched.connector, SimpleCPUOffloadConnector)
    conn = sched.connector.scheduler_manager
    assert conn is not None
    return Engine(
        sched=sched,
        conn=conn,
        gpu=sched.kv_cache_manager.block_pool,
        cpu=conn.cpu_block_pool,
        fa=num_mamba,
        mamba=list(range(num_mamba)),
        num_lookahead=num_lookahead,
    )


def _meta(step) -> SimpleCPUOffloadMetadata:
    meta = step.kv_connector_metadata
    assert isinstance(meta, SimpleCPUOffloadMetadata)
    return meta


def simulate_store_completion(conn: SimpleCPUOffloadScheduler, event_idx: int) -> None:
    conn.update_connector_output(
        KVConnectorOutput(
            finished_recving=set(),
            kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata(
                completed_store_events={event_idx: conn._expected_worker_count},
            ),
        )
    )


def _assert_resumes_after(step, req: Request, hit: int) -> None:
    """The request computes from the hit on; a Mamba-aligned chunk may stop
    at the last block boundary before the prompt end."""
    num_scheduled = step.num_scheduled_tokens[req.request_id]
    assert 0 < num_scheduled <= req.num_tokens - hit
    assert req.num_computed_tokens == hit + num_scheduled


def _assert_no_pins(eng: Engine) -> None:
    """Every block is back to ref_cnt 0 (nothing leaked or double-freed),
    once in-flight lazy stores (which hold their GPU source) complete."""
    for event_idx in list(eng.conn._store_event_to_blocks):
        simulate_store_completion(eng.conn, event_idx)
    assert all(b.ref_cnt == 0 for b in eng.gpu.blocks if not b.is_null)
    assert all(b.ref_cnt == 0 for b in eng.cpu.blocks if not b.is_null)
    assert not eng.conn._pending_joint_hits
    assert not eng.conn._reqs_to_load


# ---------------------------------------------------------------------------
# Full attention only
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pattern",
    [
        "GGCGC",  # the task's example
        "GCGCG",  # multiple transitions
        "CGCGC",  # starts on CPU
        "CCCCC",  # all CPU
        "GGCCC",  # ordinary GPU prefix + CPU suffix
        "GBBCB",  # duplicates on both tiers: GPU copies are preferred
    ],
)
def test_interleaved_full_attention_hit(pattern: str) -> None:
    eng = make_engine()
    req = eng.request(num_blocks=6)
    placed = eng.place(req, eng.fa, pattern)
    # The scheduler's local hit is the leading run of GPU-resident blocks.
    local = len(pattern) - len(pattern.lstrip("GB"))
    eng.sched.add_request(req)
    step = eng.sched.schedule()

    hit = len(pattern) * BLOCK_SIZE
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert req.num_computed_tokens == hit
    table = eng.table(req)[eng.fa]
    assert len(table) == len(pattern)
    loads = []
    for idx, tier in enumerate(pattern):
        gpu, cpu = placed[idx]
        if tier in "GB":
            # GPU copy adopted in place, never reloaded.
            assert table[idx] == gpu.block_id
            assert gpu.ref_cnt == 1
        else:
            assert table[idx] != (gpu.block_id if gpu else None)
            loads.append((table[idx], cpu.block_id))
            # CPU source pinned for the transfer.
            assert cpu.ref_cnt == 1
    meta = _meta(step)
    assert list(zip(meta.load_gpu_blocks, meta.load_cpu_blocks)) == loads
    # Local tokens: the leading GPU run; external: the rest of the hit.
    assert req.prefill_stats is not None
    assert req.prefill_stats.num_local_cached_tokens == local * BLOCK_SIZE
    assert req.prefill_stats.num_external_cached_tokens == hit - local * BLOCK_SIZE
    num_host = pattern.count("C") * BLOCK_SIZE
    stats = eng.sched.connector_prefix_cache_stats
    assert stats is not None
    expected_sources = {
        CacheHitSource.DEVICE: hit - local * BLOCK_SIZE - num_host,
        CacheHitSource.HOST: num_host,
    }
    assert stats.hits_by_source == {k: v for k, v in expected_sources.items() if v}

    # Before the load completes nothing new is published on the GPU.
    for gpu_id, _ in loads:
        assert eng.gpu.blocks[gpu_id].block_hash is None

    eng.finish_load(step, req)
    step = eng.sched.schedule()
    assert req.status == RequestStatus.RUNNING
    assert step.num_scheduled_tokens[req.request_id] == req.num_tokens - hit
    # The loaded blocks are published under their keys, adopted ones unchanged.
    for idx in range(len(pattern)):
        block = eng.gpu.blocks[table[idx]]
        key = make_block_hash_with_group_id(req.block_hashes[idx], eng.fa)
        assert block.block_hash == key
    # CPU sources released once the load completed.
    assert all(b.ref_cnt == 0 for b in eng.cpu.blocks if not b.is_null)

    eng.sched.finish_requests(req.request_id, RequestStatus.FINISHED_ABORTED)
    _assert_no_pins(eng)


def test_cpu_block_ids_beyond_gpu_pool() -> None:
    """The CPU pool is usually larger than the GPU pool: telling the tiers
    apart must not index the GPU pool with a CPU block id."""
    eng = make_engine(num_gpu_blocks=16, num_cpu_blocks=64)
    hog = eng.cpu.get_new_blocks(40)  # place the CPU copies at ids > 40
    req = eng.request(num_blocks=6)
    placed = eng.place(req, eng.fa, "GCGC")
    assert placed[1][1].block_id >= 16 and placed[3][1].block_id >= 16
    eng.cpu.free_blocks(hog)
    eng.sched.add_request(req)
    step = eng.sched.schedule()
    assert req.num_computed_tokens == 64
    assert _meta(step).load_cpu_blocks == [placed[1][1].block_id, placed[3][1].block_id]


def test_all_gpu_needs_no_load() -> None:
    eng = make_engine()
    req = eng.request(num_blocks=6)
    eng.place(req, eng.fa, "GGGGG")
    eng.sched.add_request(req)
    step = eng.sched.schedule()
    assert req.status == RequestStatus.RUNNING
    assert step.num_scheduled_tokens[req.request_id] == req.num_tokens - 80
    assert not _meta(step).load_gpu_blocks
    assert not eng.conn._pending_joint_hits


def test_true_gap_stops_the_prefix() -> None:
    """Block 2 is in neither tier: blocks 3 and 4 must not be reused."""
    eng = make_engine()
    req = eng.request(num_blocks=6)
    eng.place(req, eng.fa, "GG-GC")
    eng.sched.add_request(req)
    step = eng.sched.schedule()
    assert req.status == RequestStatus.RUNNING
    assert step.num_scheduled_tokens[req.request_id] == req.num_tokens - 32
    assert not _meta(step).load_gpu_blocks
    assert all(b.ref_cnt == 0 for b in eng.cpu.blocks if not b.is_null)


def test_last_token_is_recomputed() -> None:
    """A prompt fully resident in the union still recomputes its last token,
    so the final block is neither adopted nor loaded."""
    eng = make_engine()
    req = eng.request(num_blocks=5, extra=0)
    placed = eng.place(req, eng.fa, "GCGGC")
    eng.sched.add_request(req)
    step = eng.sched.schedule()
    assert req.num_computed_tokens == 64
    assert _meta(step).load_cpu_blocks == [placed[1][1].block_id]
    assert placed[4][1].ref_cnt == 0


def test_lookup_retry_does_not_double_pin() -> None:
    eng = make_engine()
    req = eng.request(num_blocks=6)
    placed = eng.place(req, eng.fa, "GCGC")
    for _ in range(3):
        assert eng.conn.get_num_new_matched_tokens(req, 16) == (48, True)
    assert [placed[i][0].ref_cnt for i in (0, 2)] == [0, 1]  # block 0 is local
    assert [placed[i][1].ref_cnt for i in (1, 3)] == [1, 1]
    eng.conn.request_finished(req, [])
    _assert_no_pins(eng)


# ---------------------------------------------------------------------------
# Hybrid: full attention + recurrent groups (+ ring scratch group)
# ---------------------------------------------------------------------------


def _hybrid_case(eng: Engine, req: Request, fa: str, ckpts: dict[int, dict[int, str]]):
    """Place full-attention blocks and recurrent states {group: {idx: tier}}."""
    placed = {eng.fa: eng.place(req, eng.fa, fa)}
    for group, by_idx in ckpts.items():
        placed[group] = {idx: eng.ckpt(req, group, idx, t) for idx, t in by_idx.items()}
    return placed


def _check_hybrid_plan(eng, step, req, placed, boundary_blocks, local_blocks):
    """The table holds adopted GPU blocks in place, new blocks where CPU
    blocks load, nulls elsewhere in recurrent groups; the metadata lists
    exactly the CPU->GPU pairs of the new blocks."""
    table = eng.table(req)
    loads = []
    for idx in range(boundary_blocks):
        gpu, cpu = placed[eng.fa][idx]
        if idx < local_blocks or cpu is None or gpu is not None:
            assert table[eng.fa][idx] == gpu.block_id
        else:
            loads.append((table[eng.fa][idx], cpu.block_id))
    last = boundary_blocks - 1
    for group in eng.mamba:
        # With MTP, speculative blocks may already follow the boundary state.
        assert len(table[group]) >= boundary_blocks
        null_id = eng.gpu.null_block.block_id
        assert table[group][:last] == [null_id] * last
        gpu, cpu = placed[group][last]
        if gpu is not None:
            assert table[group][last] == gpu.block_id
        else:
            loads.append((table[group][last], cpu.block_id))
    meta = _meta(step)
    assert sorted(zip(meta.load_gpu_blocks, meta.load_cpu_blocks)) == sorted(loads)
    return loads


def test_checkpoint_only_restore() -> None:
    """All full-attention KV is on the GPU, the recurrent states at the
    boundary are only on the CPU: reuse the GPU KV in place and load only the
    states. The request must still wait for that load."""
    eng = make_engine(num_mamba=3, scratch=True)
    req = eng.request(num_blocks=6)
    ckpts = {g: {4: "C"} for g in eng.mamba}
    placed = _hybrid_case(eng, req, "GGGGG", ckpts)
    eng.sched.add_request(req)
    step = eng.sched.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert req.num_computed_tokens == 80
    loads = _check_hybrid_plan(eng, step, req, placed, 5, 0)
    assert len(loads) == 3  # one state per recurrent group, no attention KV
    # All 80 tokens' KV is GPU resident, yet it is an external hit.
    stats = eng.sched.connector_prefix_cache_stats
    assert stats is not None
    assert stats.hits_by_source == {CacheHitSource.DEVICE: 80}
    blocks_stats = eng.conn.get_stats()._values[MetricName.JOINT_HIT_BLOCKS]
    assert blocks_stats == {("gpu", "attention"): 5, ("cpu", "recurrent"): 3}
    # The ring scratch group keeps its own single block.
    assert len(eng.table(req)[eng.fa + 1]) == 1

    # Not schedulable until the load finishes.
    assert req.request_id not in eng.sched.schedule().num_scheduled_tokens
    eng.finish_load(step, req)
    step = eng.sched.schedule()
    _assert_resumes_after(step, req, 80)
    eng.sched.finish_requests(req.request_id, RequestStatus.FINISHED_ABORTED)
    _assert_no_pins(eng)


@pytest.mark.parametrize(
    "fa, ckpt_tiers",
    [
        ("GGGGG", "GCB"),  # states split across tiers, one on both
        ("GCGCG", "CGC"),  # interleaved attention + mixed states
        ("CCGGC", "GGG"),  # recurrent all GPU, attention partly CPU
    ],
)
def test_hybrid_mixed_tiers(fa: str, ckpt_tiers: str) -> None:
    eng = make_engine(num_mamba=3, scratch=True)
    req = eng.request(num_blocks=6)
    ckpts = {g: {4: ckpt_tiers[i]} for i, g in enumerate(eng.mamba)}
    placed = _hybrid_case(eng, req, fa, ckpts)
    eng.sched.add_request(req)
    step = eng.sched.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert req.num_computed_tokens == 80
    _check_hybrid_plan(eng, step, req, placed, 5, 0)
    eng.finish_load(step, req)
    step = eng.sched.schedule()
    _assert_resumes_after(step, req, 80)
    eng.sched.finish_requests(req.request_id, RequestStatus.FINISHED_ABORTED)
    _assert_no_pins(eng)


def test_hybrid_falls_back_to_previous_complete_boundary() -> None:
    """Group 2 has no state at block 4 in either tier: fall back to block 2,
    where every group has one, without needing states at blocks 0, 1, 3."""
    eng = make_engine(num_mamba=3)
    req = eng.request(num_blocks=6)
    ckpts = {0: {4: "C", 2: "G"}, 1: {4: "G", 2: "C"}, 2: {2: "C"}}
    placed = _hybrid_case(eng, req, "GCGGC", ckpts)
    eng.sched.add_request(req)
    step = eng.sched.schedule()
    assert req.num_computed_tokens == 48
    loads = _check_hybrid_plan(eng, step, req, placed, 3, 0)
    assert len(loads) == 3  # FA block 1 + states of groups 1 and 2
    # The deeper, unused candidates stay unpinned.
    assert placed[0][4][1].ref_cnt == 0 and placed[1][4][0].ref_cnt == 0
    assert placed[eng.fa][4][1].ref_cnt == 0


def test_hybrid_extends_local_hit() -> None:
    """The GPU alone hits at block 1. The joint hit extends it to block 4:
    the local state at block 1 is not kept, deeper states load from CPU."""
    eng = make_engine(num_mamba=3)
    req = eng.request(num_blocks=6)
    ckpts = {g: {1: "G", 4: "C"} for g in eng.mamba}
    placed = _hybrid_case(eng, req, "GGCGG", ckpts)
    eng.sched.add_request(req)
    step = eng.sched.schedule()
    assert req.num_computed_tokens == 80
    assert req.prefill_stats is not None
    assert req.prefill_stats.num_local_cached_tokens == 32
    assert req.prefill_stats.num_external_cached_tokens == 48
    _check_hybrid_plan(eng, step, req, placed, 5, 2)
    for group in eng.mamba:
        assert placed[group][1][0].ref_cnt == 0  # superseded local state
    eng.finish_load(step, req)
    eng.sched.schedule()
    eng.sched.finish_requests(req.request_id, RequestStatus.FINISHED_ABORTED)
    _assert_no_pins(eng)


def test_hybrid_mtp_slots() -> None:
    """With MTP the recurrent groups get their speculative blocks once the
    request runs, after the loaded boundary state."""
    eng = make_engine(num_mamba=2, num_spec_blocks=1, num_lookahead=1)
    req = eng.request(num_blocks=6)
    ckpts = {g: {4: "C"} for g in eng.mamba}
    placed = _hybrid_case(eng, req, "GCGGG", ckpts)
    eng.sched.add_request(req)
    step = eng.sched.schedule()
    assert req.num_computed_tokens == 80
    _check_hybrid_plan(eng, step, req, placed, 5, 0)
    eng.finish_load(step, req)
    step = eng.sched.schedule()
    _assert_resumes_after(step, req, 80)
    table = eng.table(req)
    for group in eng.mamba:
        # The loaded boundary state stays at block 4; the running state and
        # the speculative block follow it.
        assert len(table[group]) >= 6
        assert not eng.gpu.blocks[table[group][4]].is_null
        assert all(not eng.gpu.blocks[b].is_null for b in table[group][5:])


# ---------------------------------------------------------------------------
# Allocation pressure, cancellation, preemption
# ---------------------------------------------------------------------------


def test_allocation_failure_keeps_pins_and_retries() -> None:
    eng = make_engine(num_gpu_blocks=12)
    req = eng.request(num_blocks=6)
    placed = eng.place(req, eng.fa, "GCGC")
    # Leave 3 free blocks: the local block 0 and adopted block 2 (both
    # cached), plus one. Once block 2 is pinned, the local block plus the 2
    # load destinations do not fit.
    hog = eng.gpu.get_new_blocks(eng.gpu.get_num_free_blocks() - 3)
    eng.sched.add_request(req)
    step = eng.sched.schedule()
    assert req.status == RequestStatus.WAITING
    assert not _meta(step).load_gpu_blocks
    # Still pinned by the pending plan, not taken by the failed allocation.
    assert placed[2][0].ref_cnt == 1 and placed[1][1].ref_cnt == 1
    eng.gpu.free_blocks(hog)
    step = eng.sched.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert placed[2][0].ref_cnt == 1  # request ref only: pin released once
    assert placed[1][1].ref_cnt == 1  # transfer ref only
    assert len(_meta(step).load_gpu_blocks) == 2
    eng.finish_load(step, req)
    eng.sched.schedule()
    eng.sched.finish_requests(req.request_id, RequestStatus.FINISHED_ABORTED)
    _assert_no_pins(eng)


def test_abort_before_allocation_releases_pins() -> None:
    eng = make_engine(num_gpu_blocks=12)
    req = eng.request(num_blocks=6)
    eng.place(req, eng.fa, "GCGC")
    hog = eng.gpu.get_new_blocks(eng.gpu.get_num_free_blocks() - 3)
    eng.sched.add_request(req)
    eng.sched.schedule()
    assert eng.conn._pending_joint_hits
    eng.sched.finish_requests(req.request_id, RequestStatus.FINISHED_ABORTED)
    eng.gpu.free_blocks(hog)
    _assert_no_pins(eng)


def test_abort_during_load_does_not_publish_loaded_blocks() -> None:
    eng = make_engine(num_mamba=3)
    req = eng.request(num_blocks=6)
    ckpts = {g: {4: "C"} for g in eng.mamba}
    placed = _hybrid_case(eng, req, "GCGCG", ckpts)
    eng.sched.add_request(req)
    step = eng.sched.schedule()
    meta = _meta(step)
    eng.sched.finish_requests(req.request_id, RequestStatus.FINISHED_ABORTED)
    # Blocks stay held while the transfer may still write them.
    assert all(eng.gpu.blocks[b].ref_cnt > 0 for b in meta.load_gpu_blocks)
    eng.finish_load(step, req)
    eng.sched.schedule()
    for gpu_id in meta.load_gpu_blocks:
        assert eng.gpu.blocks[gpu_id].block_hash is None
    # Adopted GPU blocks keep their cache entries.
    assert placed[eng.fa][0][0].block_hash is not None
    _assert_no_pins(eng)


def test_preempted_request_resumes_with_fresh_lookup() -> None:
    eng = make_engine(num_mamba=2)
    req = eng.request(num_blocks=6)
    ckpts = {g: {4: "C"} for g in eng.mamba}
    _hybrid_case(eng, req, "GCGGG", ckpts)
    eng.sched.add_request(req)
    step = eng.sched.schedule()
    eng.finish_load(step, req)
    step = eng.sched.schedule()
    eng.sched.update_from_output(step, create_model_runner_output([req]))
    eng.sched.running.remove(req)
    eng.sched._preempt_request(req, 0.0)
    assert req.status == RequestStatus.PREEMPTED
    step = eng.sched.schedule()
    # Its prompt is now fully cached on the GPU (the loaded blocks were
    # published), so it resumes from a local hit with no new load.
    assert not _meta(step).load_gpu_blocks
    assert req.status == RequestStatus.RUNNING
    eng.sched.finish_requests(req.request_id, RequestStatus.FINISHED_ABORTED)
    _assert_no_pins(eng)


# ---------------------------------------------------------------------------
# KV events and fallbacks
# ---------------------------------------------------------------------------


def test_adopted_blocks_are_not_republished() -> None:
    eng = make_engine(kv_events=True)
    req = eng.request(num_blocks=6)
    placed = eng.place(req, eng.fa, "GCGC")
    eng.gpu.take_events()
    eng.sched.add_request(req)
    step = eng.sched.schedule()
    eng.finish_load(step, req)
    eng.sched.schedule()
    stored = [e for e in eng.gpu.take_events() if isinstance(e, BlockStored)]
    published = [h for e in stored for h in e.block_hashes]
    key = [maybe_convert_block_hash(h) for h in req.block_hashes]
    # Loaded blocks 1 and 3 and the newly computed 4 and 5 are published once
    # each; adopted blocks 0 and 2 were published when first cached.
    assert sorted(published, key=str) == sorted(
        [key[1], key[3], key[4], key[5]], key=str
    )
    assert stored[0].token_ids == req.all_token_ids[16:32]
    assert stored[1].token_ids == req.all_token_ids[48:64]
    del placed


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(joint=False),  # explicitly off
        dict(lazy=False),  # eager mode keeps its inclusive CPU lookup
        dict(sliding_window=True),  # unsupported group policy
    ],
)
def test_fallback_keeps_gpu_prefix_cpu_suffix_lookup(kwargs) -> None:
    eng = make_engine(**kwargs)
    assert eng.conn._joint_group_kinds is None
    req = eng.request(num_blocks=6)
    placed = eng.place(req, eng.fa, "GCGC")
    if kwargs.get("sliding_window"):
        # Make the sliding-window group hit wherever full attention does.
        eng.place(req, eng.fa + 1, "BBBB")
    eng.sched.add_request(req)
    step = eng.sched.schedule()
    # Only the GPU prefix (block 0) plus the CPU block contiguous after it.
    assert req.num_computed_tokens == 32
    assert placed[2][0].ref_cnt == 0
    assert placed[1][1].block_id in _meta(step).load_cpu_blocks


def test_flash_next_layout_enables_joint_lookup() -> None:
    """Mamba groups, full attention and a ring scratch group (Flash-Next's
    layout) take the joint path; group policies come from the managers."""
    eng = make_engine(num_mamba=4, scratch=True)
    kinds = eng.conn._joint_group_kinds
    assert kinds is not None
    assert {g: k.value for g, k in kinds.items()} == {
        0: "recurrent",
        1: "recurrent",
        2: "recurrent",
        3: "recurrent",
        4: "attention",
    }


def test_cache_full_blocks_skips_only_exactly_registered_blocks() -> None:
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=16)
    req = Request(
        "r",
        list(range(64)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=get_request_block_hasher(16, sha256),
    )
    blocks: list[KVCacheBlock] = pool.get_new_blocks(4)
    # Block 1 is adopted: already cached under its own key.
    pool._insert_block_hash(
        make_block_hash_with_group_id(req.block_hashes[1], 0), blocks[1], 32
    )
    pool.cache_full_blocks(req, blocks, 0, 4, 16, 0)
    for i, block in enumerate(blocks):
        assert block.block_hash == make_block_hash_with_group_id(req.block_hashes[i], 0)
        assert block.block_hash_num_tokens == (i + 1) * 16
