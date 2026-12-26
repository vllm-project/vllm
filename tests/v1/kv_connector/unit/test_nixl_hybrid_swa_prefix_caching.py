# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for multi-turn decoder prefix caching on hybrid full-attention +
sliding-window models with NixlConnector (issue #73007)."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from tests.v1.core.utils import create_requests
from tests.v1.kv_connector.unit.utils import create_vllm_config, make_kv_cache_group
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
    NixlConnectorWorker,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MLAAttentionSpec,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager


def _make_dsv4_like_kv_cache_config(
    num_blocks: int = 512,
    *,
    include_non_cacheable_group: bool = False,
) -> KVCacheConfig:
    """Build a hybrid config mirroring DeepSeek-V4's group sizes:
    (256, 256, 64, 4, 8) = compressed KV, indexer KV, SWA (w=128), C4 (w=8),
    C128 (w=128).
    """
    specs = [
        (
            "compressed_kv",
            MLAAttentionSpec,
            256,
            512,
            torch.float8_e4m3fn,
            FullAttentionManager.config(),
        ),
        (
            "indexer_kv",
            MLAAttentionSpec,
            256,
            128,
            torch.float8_e4m3fn,
            FullAttentionManager.config(),
        ),
        (
            "swa",
            AttentionSpec,
            64,
            128,
            torch.bfloat16,
            SlidingWindowManager.config(sliding_window=128),
        ),
        (
            "c4_state",
            MLAAttentionSpec,
            4,
            1024,
            torch.float32,
            SlidingWindowManager.config(sliding_window=8),
        ),
        (
            "c128_state",
            MLAAttentionSpec,
            8,
            512,
            torch.float32,
            SlidingWindowManager.config(sliding_window=128),
        ),
    ]
    if include_non_cacheable_group:
        specs.append(
            (
                "replayed_scratch",
                MLAAttentionSpec,
                4,
                64,
                torch.float32,
                SlidingWindowManager.config(sliding_window=8, rebuilt_by_replay=True),
            )
        )
    groups = [
        make_kv_cache_group(
            [name],
            spec_cls(block_size=bs, num_kv_heads=1, head_size=hs, dtype=dtype),
            manager_config=mgr_cfg,
        )
        for name, spec_cls, bs, hs, dtype, mgr_cfg in specs
    ]
    return KVCacheConfig(
        num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups
    )


def _make_nixl_scheduler(
    *,
    engine_id: str,
    kv_role: str = "kv_both",
    kv_connector: str = "NixlConnector",
    kv_cache_config: KVCacheConfig | None = None,
    max_model_len: int = 2048,
    num_blocks: int = 512,
    block_size: int = 256,
    hash_block_size: int = 4,
) -> Scheduler:
    if kv_cache_config is None:
        kv_cache_config = _make_dsv4_like_kv_cache_config(num_blocks=num_blocks)
    vllm_config = create_vllm_config(
        max_model_len=max_model_len,
        max_num_batched_tokens=min(max_model_len, 8192),
        max_num_seqs=8,
        block_size=block_size,
        hf_overrides={"max_position_embeddings": max_model_len},
    )
    vllm_config.model_config.max_model_len = max_model_len
    vllm_config.cache_config.enable_prefix_caching = True
    vllm_config.cache_config.num_gpu_blocks = kv_cache_config.num_blocks
    vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector=kv_connector, kv_role=kv_role, engine_id=engine_id
    )
    # Prevent starting real ZMQ listener threads in unit tests.
    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler."
        "NixlBaseConnectorScheduler.set_xfer_handshake_metadata"
    ):
        return Scheduler(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            structured_output_manager=StructuredOutputManager(vllm_config),
            block_size=block_size,
            hash_block_size=hash_block_size,
            collect_stats=True,
        )


def _make_token_request(
    req_id: str,
    token_ids: list[int],
    *,
    max_tokens: int = 16,
    kv_transfer_params: dict | None = None,
) -> Request:
    init_none_hash(sha256)
    req = Request(
        request_id=req_id,
        prompt_token_ids=list(token_ids),
        sampling_params=SamplingParams(max_tokens=max_tokens, temperature=0.0),
        pooling_params=None,
        block_hasher=get_request_block_hasher(4, sha256),
    )
    req.kv_transfer_params = kv_transfer_params
    return req


def _step_model_output(
    scheduler: Scheduler,
    sched_output,
    *,
    finished_recving: set[str] | None = None,
    finished_sending: set[str] | None = None,
    next_token_id: int = 42,
):
    req_ids = [r.req_id for r in sched_output.scheduled_new_reqs] + list(
        sched_output.scheduled_cached_reqs.req_ids
    )
    sampled_token_ids = [
        [next_token_id]
        if (
            sched_output.num_scheduled_tokens.get(rid, 0) > 0
            and (req_obj := scheduler.requests.get(rid)) is not None
            and req_obj.num_computed_tokens >= req_obj.num_prompt_tokens
        )
        else []
        for rid in req_ids
    ]
    kv_output = (
        KVConnectorOutput(
            finished_recving=finished_recving, finished_sending=finished_sending
        )
        if (finished_recving or finished_sending)
        else None
    )
    output = ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=sampled_token_ids,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[None] * len(req_ids),
        kv_connector_output=kv_output,
    )
    return scheduler.update_from_output(sched_output, output)


def _run_prefill_on_p(
    p_sched: Scheduler, req_id: str, prompt_tokens: list[int]
) -> tuple[dict, int]:
    """Run prefill on P and return (kv_transfer_params, local_hits)."""
    req = _make_token_request(
        req_id,
        prompt_tokens,
        max_tokens=1,
        kv_transfer_params={"do_remote_decode": True, "do_remote_prefill": False},
    )
    p_sched.add_request(req)
    local_hits = 0
    kv_transfer_params = None
    while kv_transfer_params is None:
        sched_out = p_sched.schedule()
        stats = p_sched.kv_cache_manager.make_prefix_cache_stats()
        if stats is not None:
            local_hits += stats.hits
        for eo in _step_model_output(p_sched, sched_out, next_token_id=77).values():
            for out in eo.outputs:
                if out.request_id == req_id and out.kv_transfer_params is not None:
                    kv_transfer_params = out.kv_transfer_params
    _step_model_output(p_sched, p_sched.schedule(), finished_sending={req_id})
    return kv_transfer_params, local_hits


def _run_decode_on_d(
    d_sched: Scheduler,
    req_id: str,
    prompt_tokens: list[int],
    p_transfer_params: dict,
    *,
    decode_tokens: int = 4,
) -> tuple[int, int, list[list[int]], list[list[int]]]:
    """Run a remote-prefill request on D.

    Returns:
        (local_prefix_hits, external_tokens_pulled, d_local_block_ids,
         p_remote_block_ids)

    """
    params = {
        **p_transfer_params,
        "do_remote_prefill": True,
        "do_remote_decode": False,
    }
    params.setdefault("remote_host", "127.0.0.1")
    params.setdefault("remote_port", 5600)
    params.setdefault("tp_size", 1)

    req = _make_token_request(
        req_id, prompt_tokens, max_tokens=decode_tokens, kv_transfer_params=params
    )
    d_sched.add_request(req)

    sched_out = d_sched.schedule()
    stats = d_sched.kv_cache_manager.make_prefix_cache_stats()
    local_hits = stats.hits if stats is not None else 0
    connector_meta = sched_out.kv_connector_metadata
    assert connector_meta is not None
    req_meta = connector_meta.reqs_to_recv[req_id]
    d_local_block_ids = [list(g) for g in req_meta.local_block_ids]
    p_remote_block_ids = [list(g) for g in req_meta.remote.block_ids]
    external_tokens = req.num_computed_tokens - local_hits

    _step_model_output(d_sched, sched_out, finished_recving={req_id})
    for step in range(decode_tokens):
        _step_model_output(d_sched, d_sched.schedule(), next_token_id=100 + step)

    return local_hits, external_tokens, d_local_block_ids, p_remote_block_ids


def _verify_worker_block_pairing(
    d_local_block_ids: list[list[int]],
    p_remote_block_ids: list[list[int]],
) -> tuple[list[list[int]], list[list[int]]]:
    """Verify NixlConnectorWorker._apply_prefix_caching pairs D and P blocks."""
    worker = object.__new__(NixlConnectorWorker)
    worker._has_mamba = False
    aligned_d, aligned_p = worker._apply_prefix_caching(
        decode_block_ids=d_local_block_ids,
        prefill_block_ids=p_remote_block_ids,
        decode_physical_per_logical=1,
        prefill_physical_per_logical=1,
    )
    assert len(aligned_d) == len(aligned_p)
    for d_grp, p_grp in zip(aligned_d, aligned_p):
        assert len(d_grp) == len(p_grp) > 0
    return aligned_d, aligned_p


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "turn1_len",
    [300, 258, 259, 256],
    ids=[
        "unaligned_300",
        "2_past_boundary_258",
        "3_past_boundary_259",
        "exact_boundary_256",
    ],
)
def test_deepseek_v4_1p1d_nixl_turn2_decoder_prefix_hit(turn1_len: int):
    """Reproduces vllm#73007 across Turn 1/2/3 on a DeepSeek-V4-like hybrid
    layout (256-token full groups + 4-token-block C4 sliding window)."""
    p_sched = _make_nixl_scheduler(engine_id="P")
    d_sched = _make_nixl_scheduler(engine_id="D")

    base_tokens = [1000 + i for i in range(1400)]
    expected_turn2_hit = (turn1_len // 256) * 256  # 256 for all 4 cases

    # Turn 1
    p_params_1, p_hits_1 = _run_prefill_on_p(p_sched, "t1", base_tokens[:turn1_len])
    assert p_hits_1 == 0
    d_hits_1, d_ext_1, d_blks_1, p_blks_1 = _run_decode_on_d(
        d_sched, "t1", base_tokens[:turn1_len], p_params_1
    )
    assert d_hits_1 == 0 and d_ext_1 == turn1_len
    _verify_worker_block_pairing(d_blks_1, p_blks_1)

    # Turn 2 (1000 tokens extending Turn 1; unaligned mod 256)
    p_params_2, p_hits_2 = _run_prefill_on_p(p_sched, "t2", base_tokens[:1000])
    assert p_hits_2 == expected_turn2_hit
    d_hits_2, d_ext_2, d_blks_2, p_blks_2 = _run_decode_on_d(
        d_sched, "t2", base_tokens[:1000], p_params_2
    )
    assert d_hits_2 == expected_turn2_hit
    assert d_ext_2 == 1000 - expected_turn2_hit
    aligned_d_2, _ = _verify_worker_block_pairing(d_blks_2, p_blks_2)
    expected_fa_pull = cdiv(1000, 256) - expected_turn2_hit // 256
    assert len(aligned_d_2[0]) == expected_fa_pull
    assert len(aligned_d_2[1]) == expected_fa_pull
    assert len(aligned_d_2[3]) == cdiv(1000, 4) - (1000 - 7) // 4

    # Turn 3 (1400 tokens extending Turn 2)
    expected_turn3_hit = (1000 // 256) * 256  # 768
    p_params_3, p_hits_3 = _run_prefill_on_p(p_sched, "t3", base_tokens)
    assert p_hits_3 == expected_turn3_hit
    d_hits_3, d_ext_3, d_blks_3, p_blks_3 = _run_decode_on_d(
        d_sched, "t3", base_tokens, p_params_3
    )
    assert d_hits_3 == expected_turn3_hit and d_ext_3 == 1400 - expected_turn3_hit
    _verify_worker_block_pairing(d_blks_3, p_blks_3)


@pytest.mark.cpu_test
def test_hybrid_swa_short_turn2_within_sliding_window():
    """Turn 2 extends the Turn-1 hit by fewer tokens than the sliding window."""
    p_sched = _make_nixl_scheduler(engine_id="P")
    d_sched = _make_nixl_scheduler(engine_id="D")

    tokens = [2000 + i for i in range(600)]
    p_params_1, _ = _run_prefill_on_p(p_sched, "t1", tokens[:300])
    _run_decode_on_d(d_sched, "t1", tokens[:300], p_params_1)

    p_params_2, _ = _run_prefill_on_p(p_sched, "t2", tokens[:264])
    d_hits_2, d_ext_2, d_blks_2, p_blks_2 = _run_decode_on_d(
        d_sched, "t2", tokens[:264], p_params_2
    )
    assert d_hits_2 == 256 and d_ext_2 == 8
    _verify_worker_block_pairing(d_blks_2, p_blks_2)


@pytest.mark.cpu_test
def test_hybrid_swa_divergent_hit_falls_back_without_external_tokens():
    """Without remote prefill (num_external == 0), divergent FA hits reconcile."""
    p_sched = _make_nixl_scheduler(engine_id="P")
    d_sched = _make_nixl_scheduler(engine_id="D")

    tokens = [3000 + i for i in range(600)]
    p_params_1, _ = _run_prefill_on_p(p_sched, "t1", tokens[:300])
    _run_decode_on_d(d_sched, "t1", tokens[:300], p_params_1)

    direct_req = _make_token_request(
        "t2-direct", tokens[:520], max_tokens=4, kv_transfer_params=None
    )
    d_sched.add_request(direct_req)
    [new_req] = d_sched.schedule().scheduled_new_reqs
    assert new_req.num_computed_tokens == 0


@pytest.mark.cpu_test
def test_hybrid_swa_multiple_fa_groups_divergence_and_eviction():
    """Covers multi-FA clamping/truncation, SWA > FA fallback, and replay groups."""
    kv_cfg = _make_dsv4_like_kv_cache_config(include_non_cacheable_group=True)
    mgr = _make_nixl_scheduler(engine_id="D", kv_cache_config=kv_cfg).kv_cache_manager

    [seed] = create_requests(
        1, 512, max_tokens=1, same_prompt=True, block_size=4, req_ids=["seed"]
    )
    assert mgr.allocate_slots(seed, 512) is not None
    fa0_ids, _, swa_ids, c4_ids, c128_ids, _ = mgr.get_block_ids("seed")
    mgr.free(seed)

    [probe] = create_requests(
        1, 600, max_tokens=1, same_prompt=True, block_size=4, req_ids=["probe"]
    )

    # Non-cacheable replay group does not trigger false hit_diverged=True.
    blocks, num_local, _, hit_diverged = mgr.get_computed_blocks_for_connector(probe)
    assert num_local == 512 and hit_diverged is False
    assert len(blocks.blocks[0]) == 2 and len(blocks.blocks[1]) == 2

    # Evict FA0's second block while SWA stays at 512 -> reconcile to 256.
    mgr.block_pool.evict_blocks({fa0_ids[1]})
    blocks2, num_local2, _, hit_diverged2 = mgr.get_computed_blocks_for_connector(probe)
    assert num_local2 == 256 and hit_diverged2 is False
    assert len(blocks2.blocks[0]) == 1 and len(blocks2.blocks[1]) == 1

    # Evict C4 and tail SWA/C128 so FA0=256, FA1=512, C4=0 -> clamp & truncate.
    mgr.block_pool.evict_blocks(
        {
            *(b for b in c4_ids if b != 0),
            *(b for b in swa_ids[4:] if b != 0),
            *(b for b in c128_ids[32:] if b != 0),
        }
    )
    blocks3, num_local3, _, hit_diverged3 = mgr.get_computed_blocks_for_connector(probe)
    assert num_local3 == 256 and hit_diverged3 is True
    assert len(blocks3.blocks[0]) == 1 and len(blocks3.blocks[1]) == 1
    assert len(blocks3.blocks[3]) == 0


@pytest.mark.cpu_test
def test_hybrid_swa_nixl_push_mode_turn2_prefix_hit():
    """Verify NixlPushConnector also reuses D's full-attention prefix cache."""
    p_sched = _make_nixl_scheduler(
        engine_id="P", kv_role="kv_producer", kv_connector="NixlPushConnector"
    )
    d_sched = _make_nixl_scheduler(
        engine_id="D", kv_role="kv_consumer", kv_connector="NixlPushConnector"
    )

    tokens = [4000 + i for i in range(800)]
    push_base = {
        "do_remote_prefill": True,
        "do_remote_decode": False,
        "remote_engine_id": "P",
        "remote_host": "127.0.0.1",
        "remote_port": 5600,
        "tp_size": 1,
    }

    req1_d = _make_token_request(
        "t1-d",
        tokens[:300],
        max_tokens=4,
        kv_transfer_params={
            **push_base,
            "transfer_id": "x1",
            "remote_request_id": "t1-p",
        },
    )
    d_sched.add_request(req1_d)
    _step_model_output(d_sched, d_sched.schedule(), finished_recving={"t1-d"})
    for s in range(4):
        _step_model_output(d_sched, d_sched.schedule(), next_token_id=200 + s)

    req2_p = _make_token_request(
        "t2-p",
        tokens[:600],
        max_tokens=1,
        kv_transfer_params={
            "do_remote_decode": True,
            "do_remote_prefill": False,
            "transfer_id": "x2",
        },
    )
    p_sched.add_request(req2_p)
    _step_model_output(p_sched, p_sched.schedule(), next_token_id=77)
    p_meta2 = p_sched.schedule().kv_connector_metadata
    assert p_meta2 is not None
    p_push_blocks = [list(g) for g in p_meta2.push_finished_blocks["t2-p"][0]]

    req2_d = _make_token_request(
        "t2-d",
        tokens[:600],
        max_tokens=4,
        kv_transfer_params={
            **push_base,
            "transfer_id": "x2",
            "remote_request_id": "t2-p",
        },
    )
    d_sched.add_request(req2_d)
    d_out2 = d_sched.schedule()
    stats2 = d_sched.kv_cache_manager.make_prefix_cache_stats()
    assert stats2 is not None and stats2.hits == 256
    assert req2_d.num_computed_tokens == 600
    assert d_out2.kv_connector_metadata is not None
    d_reg_blocks = [
        list(g)
        for g in d_out2.kv_connector_metadata.push_registrations["t2-d"][
            "local_block_ids"
        ]
    ]
    _verify_worker_block_pairing(d_reg_blocks, p_push_blocks)


@pytest.mark.cpu_test
def test_turn2_exact_same_prompt_reuses_prefix_and_pulls_tail():
    """Re-sending an unaligned prompt reuses FA hits and pulls only the tail."""
    p_sched = _make_nixl_scheduler(engine_id="P")
    d_sched = _make_nixl_scheduler(engine_id="D")

    tokens = [5000 + i for i in range(600)]
    p_params_1, _ = _run_prefill_on_p(p_sched, "t1", tokens)
    _run_decode_on_d(d_sched, "t1", tokens, p_params_1)

    p_params_2, p_hits_2 = _run_prefill_on_p(p_sched, "t2", tokens)
    assert p_hits_2 == 512
    d_hits_2, d_ext_2, d_blks_2, p_blks_2 = _run_decode_on_d(
        d_sched, "t2", tokens, p_params_2
    )
    assert d_hits_2 == 512 and d_ext_2 == 88
    aligned_d, _ = _verify_worker_block_pairing(d_blks_2, p_blks_2)
    assert len(aligned_d[0]) == 1 and len(aligned_d[1]) == 1 and len(aligned_d[3]) == 2


@pytest.mark.cpu_test
def test_lagging_nonzero_swa_hit_with_extra_retained_tokens_has_no_null_holes():
    """Clearing a lagging SWA hit avoids null holes with extra_retained_tokens."""
    kv_cfg = KVCacheConfig(
        num_blocks=512,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["fa"],
                AttentionSpec(
                    block_size=64, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
                ),
                manager_config=FullAttentionManager.config(),
            ),
            make_kv_cache_group(
                ["swa"],
                AttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
                ),
                manager_config=SlidingWindowManager.config(
                    sliding_window=32, extra_retained_tokens=48
                ),
            ),
        ],
    )
    mgr = _make_nixl_scheduler(
        engine_id="D",
        kv_role="kv_consumer",
        kv_cache_config=kv_cfg,
        max_model_len=1024,
        block_size=64,
        hash_block_size=16,
    ).kv_cache_manager

    [seed] = create_requests(
        1, 192, max_tokens=1, same_prompt=True, block_size=16, req_ids=["seed"]
    )
    assert mgr.allocate_slots(seed, 192) is not None
    _, swa_ids = mgr.get_block_ids("seed")
    mgr.free(seed)
    mgr.block_pool.evict_blocks({b for b in swa_ids[4:] if b != 0})

    [req] = create_requests(
        1, 200, max_tokens=1, same_prompt=True, block_size=16, req_ids=["probe"]
    )
    blocks, num_local, _, hit_diverged = mgr.get_computed_blocks_for_connector(req)
    assert num_local == 192 and hit_diverged is True and len(blocks.blocks[1]) == 0

    alloc = mgr.allocate_slots(
        req,
        num_new_tokens=0,
        num_new_computed_tokens=num_local,
        new_computed_blocks=blocks,
        num_external_computed_tokens=8,
        delay_cache_blocks=True,
    )
    assert alloc is not None
    swa_req_blocks = mgr.coordinator.single_type_managers[1].req_to_blocks["probe"]
    assert all(b.is_null for b in swa_req_blocks[:7])
    assert all(not b.is_null for b in swa_req_blocks[7:13])
    mgr.free(req)


@pytest.mark.cpu_test
def test_non_hybrid_pure_swa_and_chunked_local_unchanged():
    """Pure-SWA and Full+ChunkedLocalAttention stay on reconciled hits."""
    spec16 = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
    )

    pure_swa_cfg = KVCacheConfig(
        num_blocks=128,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["swa0"],
                spec16,
                manager_config=SlidingWindowManager.config(sliding_window=32),
            ),
            make_kv_cache_group(
                ["swa1"],
                spec16,
                manager_config=SlidingWindowManager.config(sliding_window=64),
            ),
        ],
    )
    pure_swa_mgr = KVCacheManager(
        pure_swa_cfg,
        max_model_len=256,
        scheduler_block_size=16,
        hash_block_size=16,
        enable_caching=True,
    )
    [r1] = create_requests(1, 64, max_tokens=1, same_prompt=True, block_size=16)
    assert pure_swa_mgr.allocate_slots(r1, 64) is not None
    pure_swa_mgr.free(r1)
    [r2] = create_requests(1, 80, max_tokens=1, same_prompt=True, block_size=16)
    _, hit, _, diverged = pure_swa_mgr.get_computed_blocks_for_connector(r2)
    assert hit == 64 and diverged is False

    cla_cfg = KVCacheConfig(
        num_blocks=128,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["fa"], spec16, manager_config=FullAttentionManager.config()
            ),
            make_kv_cache_group(
                ["cla"],
                spec16,
                manager_config=ChunkedLocalAttentionManager.config(
                    attention_chunk_size=64
                ),
            ),
        ],
    )
    cla_mgr = KVCacheManager(
        cla_cfg,
        max_model_len=256,
        scheduler_block_size=16,
        hash_block_size=16,
        enable_caching=True,
    )
    [c1] = create_requests(
        1, 96, max_tokens=1, same_prompt=True, block_size=16, req_ids=["c1"]
    )
    assert cla_mgr.allocate_slots(c1, 96) is not None
    _, cla_ids = cla_mgr.get_block_ids("c1")
    cla_mgr.free(c1)
    cla_mgr.block_pool.evict_blocks({cla_ids[-1]})
    [c2] = create_requests(
        1, 112, max_tokens=1, same_prompt=True, block_size=16, req_ids=["c2"]
    )
    _, cla_hit, _, cla_diverged = cla_mgr.get_computed_blocks_for_connector(c2)
    assert cla_hit == 80 and cla_diverged is False
