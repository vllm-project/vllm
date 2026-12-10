# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for multi-turn decoder prefix caching on hybrid full-attention +
sliding-window models (e.g. DeepSeek-V4) with NixlConnector (issue #73007)."""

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
from vllm.utils.math_utils import cdiv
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
from vllm.v1.structured_output import StructuredOutputManager


def _make_dsv4_like_kv_cache_config(
    num_blocks: int = 4096,
    *,
    c4_extra_retained: int = 0,
    include_non_cacheable_group: bool = False,
) -> KVCacheConfig:
    """Build a hybrid KV cache config mirroring DeepSeek-V4's group sizes:
    (256, 256, 64, 4, 8) = compressed KV, indexer KV, SWA (w=128), C4 (w=8),
    C128 (w=128).
    """
    groups = [
        make_kv_cache_group(
            ["compressed_kv"],
            MLAAttentionSpec(
                block_size=256,
                num_kv_heads=1,
                head_size=512,
                dtype=torch.float8_e4m3fn,
            ),
            manager_config=FullAttentionManager.config(),
        ),
        make_kv_cache_group(
            ["indexer_kv"],
            MLAAttentionSpec(
                block_size=256,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.float8_e4m3fn,
            ),
            manager_config=FullAttentionManager.config(),
        ),
        make_kv_cache_group(
            ["swa"],
            AttentionSpec(
                block_size=64,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.bfloat16,
            ),
            manager_config=SlidingWindowManager.config(sliding_window=128),
        ),
        make_kv_cache_group(
            ["c4_state"],
            MLAAttentionSpec(
                block_size=4,
                num_kv_heads=1,
                head_size=1024,
                dtype=torch.float32,
            ),
            manager_config=SlidingWindowManager.config(
                sliding_window=8, extra_retained_tokens=c4_extra_retained
            ),
        ),
        make_kv_cache_group(
            ["c128_state"],
            MLAAttentionSpec(
                block_size=8,
                num_kv_heads=1,
                head_size=512,
                dtype=torch.float32,
            ),
            manager_config=SlidingWindowManager.config(sliding_window=128),
        ),
    ]
    if include_non_cacheable_group:
        groups.append(
            make_kv_cache_group(
                ["replayed_scratch"],
                MLAAttentionSpec(
                    block_size=4,
                    num_kv_heads=1,
                    head_size=64,
                    dtype=torch.float32,
                ),
                manager_config=SlidingWindowManager.config(
                    sliding_window=8, rebuilt_by_replay=True
                ),
            )
        )
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )


def _make_nixl_scheduler(
    *,
    engine_id: str,
    kv_role: str = "kv_both",
    kv_connector: str = "NixlConnector",
    kv_cache_config: KVCacheConfig | None = None,
    max_model_len: int = 131072,
    num_blocks: int = 4096,
) -> Scheduler:
    if kv_cache_config is None:
        kv_cache_config = _make_dsv4_like_kv_cache_config(num_blocks=num_blocks)
    vllm_config = create_vllm_config(
        max_model_len=max_model_len,
        max_num_batched_tokens=min(max_model_len, 8192),
        max_num_seqs=8,
        block_size=256,
        hf_overrides={"max_position_embeddings": max_model_len},
    )
    vllm_config.model_config.max_model_len = max_model_len
    vllm_config.cache_config.enable_prefix_caching = True
    vllm_config.cache_config.num_gpu_blocks = kv_cache_config.num_blocks
    vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector=kv_connector,
        kv_role=kv_role,
        engine_id=engine_id,
    )
    # Prevent starting real ZMQ listener threads in unit tests.
    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler."
        "NixlBaseConnectorScheduler.set_xfer_handshake_metadata"
    ):
        scheduler = Scheduler(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            structured_output_manager=StructuredOutputManager(vllm_config),
            block_size=256,
            hash_block_size=4,
            collect_stats=True,
        )
    return scheduler


def _make_token_request(
    req_id: str,
    token_ids: list[int],
    *,
    max_tokens: int = 16,
    kv_transfer_params: dict | None = None,
    skip_reading_prefix_cache: bool = False,
):
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request

    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)
    req = Request(
        request_id=req_id,
        prompt_token_ids=list(token_ids),
        sampling_params=SamplingParams(
            max_tokens=max_tokens,
            temperature=0.0,
            skip_reading_prefix_cache=skip_reading_prefix_cache,
        ),
        pooling_params=None,
        block_hasher=hasher,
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
    req_id_to_index = {rid: idx for idx, rid in enumerate(req_ids)}
    sampled_token_ids = []
    for rid in req_ids:
        n_sched = sched_output.num_scheduled_tokens.get(rid, 0)
        req_obj = scheduler.requests.get(rid)
        if (
            n_sched > 0
            and req_obj is not None
            and req_obj.num_computed_tokens >= req_obj.num_prompt_tokens
        ):
            sampled_token_ids.append([next_token_id])
        else:
            sampled_token_ids.append([])
    kv_output = (
        KVConnectorOutput(
            finished_recving=finished_recving,
            finished_sending=finished_sending,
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
    """Run prefill (possibly multi-chunk) on P and return
    (kv_transfer_params, local_hits)."""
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
        engine_outputs = _step_model_output(p_sched, sched_out, next_token_id=77)
        for eo in engine_outputs.values():
            for out in eo.outputs:
                if out.request_id == req_id and out.kv_transfer_params is not None:
                    kv_transfer_params = out.kv_transfer_params
    # Release P's lease so blocks are freed back to P's prefix cache.
    sched_out2 = p_sched.schedule()
    _step_model_output(p_sched, sched_out2, finished_sending={req_id})
    return kv_transfer_params, local_hits


def _run_decode_on_d(
    d_sched: Scheduler,
    req_id: str,
    prompt_tokens: list[int],
    p_transfer_params: dict,
    *,
    decode_tokens: int = 16,
) -> tuple[int, int, list[list[int]], list[list[int]]]:
    """Run a remote-prefill request on D.

    Returns:
        (local_prefix_hits, external_tokens_pulled, d_local_block_ids,
         p_remote_block_ids)
    """
    params = dict(p_transfer_params)
    params["do_remote_prefill"] = True
    params["do_remote_decode"] = False
    params.setdefault("remote_host", "127.0.0.1")
    params.setdefault("remote_port", 5600)
    params.setdefault("tp_size", 1)

    req = _make_token_request(
        req_id,
        prompt_tokens,
        max_tokens=decode_tokens,
        kv_transfer_params=params,
    )
    d_sched.add_request(req)

    # Step 1: schedule async remote KV load.
    sched_out = d_sched.schedule()
    stats = d_sched.kv_cache_manager.make_prefix_cache_stats()
    local_hits = stats.hits if stats is not None else 0
    connector_meta = sched_out.kv_connector_metadata
    assert connector_meta is not None
    req_meta = connector_meta.reqs_to_recv[req_id]
    d_local_block_ids = [list(g) for g in req_meta.local_block_ids]
    p_remote_block_ids = [list(g) for g in req_meta.remote.block_ids]
    external_tokens = req.num_computed_tokens - local_hits

    # Complete async KV load.
    _step_model_output(d_sched, sched_out, finished_recving={req_id})

    # Step 2..decode_tokens+1: run decode steps until request finishes.
    for step in range(decode_tokens):
        step_out = d_sched.schedule()
        _step_model_output(d_sched, step_out, next_token_id=100 + step)

    return local_hits, external_tokens, d_local_block_ids, p_remote_block_ids


def _verify_worker_block_pairing(
    d_local_block_ids: list[list[int]],
    p_remote_block_ids: list[list[int]],
) -> tuple[list[list[int]], list[list[int]]]:
    """Verify NixlConnectorWorker._apply_prefix_caching pairs D's unhashed
    blocks with P's clipped remote blocks without assertion errors."""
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
        assert len(d_grp) == len(p_grp)
        assert len(d_grp) > 0
    return aligned_d, aligned_p


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "turn1_len",
    [30000, 29954, 29955, 29952],
    ids=[
        "unaligned_30000",
        "2_past_boundary_29954",
        "3_past_boundary_29955",
        "exact_boundary_29952",
    ],
)
def test_deepseek_v4_1p1d_nixl_turn2_decoder_prefix_hit(turn1_len: int):
    """Reproduces vllm#73007: in 1P1D with NixlConnector on a DeepSeek-V4-like
    hybrid KV cache (256-token full/compressed groups + 4-token-block C4
    sliding window), the decoder must reuse its Turn-1 full-attention prefix
    cache on Turn 2 and Turn 3 regardless of Turn-1 prompt alignment, pulling
    only the uncached suffix and trailing sliding windows over NIXL.
    """
    p_sched = _make_nixl_scheduler(engine_id="P", num_blocks=16384)
    d_sched = _make_nixl_scheduler(engine_id="D", num_blocks=16384)

    # Deterministic conversation tokens (no repeating periods).
    base_tokens = [1000 + i for i in range(90000)]
    turn1_tokens = base_tokens[:turn1_len]
    expected_turn2_hit = (turn1_len // 256) * 256  # 29952 for all 4 cases

    # --- Turn 1 ---
    p_params_1, p_hits_1 = _run_prefill_on_p(p_sched, "t1", turn1_tokens)
    assert p_hits_1 == 0
    d_hits_1, d_ext_1, d_blks_1, p_blks_1 = _run_decode_on_d(
        d_sched, "t1", turn1_tokens, p_params_1, decode_tokens=16
    )
    assert d_hits_1 == 0
    assert d_ext_1 == turn1_len
    _verify_worker_block_pairing(d_blks_1, p_blks_1)

    # --- Turn 2 (60,000 tokens extending Turn 1) ---
    turn2_tokens = base_tokens[:60000]
    p_params_2, p_hits_2 = _run_prefill_on_p(p_sched, "t2", turn2_tokens)
    assert p_hits_2 == expected_turn2_hit

    d_hits_2, d_ext_2, d_blks_2, p_blks_2 = _run_decode_on_d(
        d_sched, "t2", turn2_tokens, p_params_2, decode_tokens=16
    )
    assert d_hits_2 == expected_turn2_hit
    assert d_ext_2 == 60000 - expected_turn2_hit
    aligned_d_2, aligned_p_2 = _verify_worker_block_pairing(d_blks_2, p_blks_2)
    # Full/compressed 256-token groups pull only the uncached suffix blocks:
    # ceil(60000 / 256) - 29952 // 256 = 235 - 117 = 118 blocks.
    expected_fa_pull_blocks = cdiv(60000, 256) - expected_turn2_hit // 256
    assert len(aligned_d_2[0]) == expected_fa_pull_blocks
    assert len(aligned_d_2[1]) == expected_fa_pull_blocks
    # C4 (w=8, bs=4) pulls only its trailing window at token 60,000 (2 blocks).
    assert len(aligned_d_2[3]) == cdiv(60000, 4) - (60000 - 7) // 4

    # --- Turn 3 (90,000 tokens extending Turn 2) ---
    turn3_tokens = base_tokens[:90000]
    expected_turn3_hit = (60000 // 256) * 256  # 59904
    p_params_3, p_hits_3 = _run_prefill_on_p(p_sched, "t3", turn3_tokens)
    assert p_hits_3 == expected_turn3_hit

    d_hits_3, d_ext_3, d_blks_3, p_blks_3 = _run_decode_on_d(
        d_sched, "t3", turn3_tokens, p_params_3, decode_tokens=4
    )
    assert d_hits_3 == expected_turn3_hit
    assert d_ext_3 == 90000 - expected_turn3_hit
    _verify_worker_block_pairing(d_blks_3, p_blks_3)


@pytest.mark.cpu_test
def test_hybrid_swa_short_turn2_within_sliding_window():
    """Turn 2 extends the Turn-1 cached boundary by fewer tokens than the
    sliding window (e.g. +8 tokens while SWA window=128): D still pulls the
    full trailing sliding window from P and pairs blocks cleanly."""
    p_sched = _make_nixl_scheduler(engine_id="P", num_blocks=512, max_model_len=2048)
    d_sched = _make_nixl_scheduler(engine_id="D", num_blocks=512, max_model_len=2048)

    tokens = [2000 + i for i in range(600)]
    # Turn 1 = 300 tokens -> FA caches 256, C4 keeps only [292..299] -> C4 hit 0.
    p_params_1, _ = _run_prefill_on_p(p_sched, "t1", tokens[:300])
    _run_decode_on_d(d_sched, "t1", tokens[:300], p_params_1, decode_tokens=4)

    # Turn 2 = 264 tokens (only 8 tokens past 256, strictly smaller than
    # SWA window 128 and C128 window 128).
    p_params_2, _ = _run_prefill_on_p(p_sched, "t2", tokens[:264])
    d_hits_2, d_ext_2, d_blks_2, p_blks_2 = _run_decode_on_d(
        d_sched, "t2", tokens[:264], p_params_2, decode_tokens=4
    )
    assert d_hits_2 == 256
    assert d_ext_2 == 8
    _verify_worker_block_pairing(d_blks_2, p_blks_2)


@pytest.mark.cpu_test
def test_hybrid_swa_divergent_hit_falls_back_without_external_tokens():
    """When a request arrives at D WITHOUT remote prefill (num_external == 0),
    a divergent FA-only hit must fall back to the reconciled hit across all
    groups so D never runs with missing sliding-window / compressor state."""
    p_sched = _make_nixl_scheduler(engine_id="P", num_blocks=512, max_model_len=2048)
    d_sched = _make_nixl_scheduler(engine_id="D", num_blocks=512, max_model_len=2048)

    tokens = [3000 + i for i in range(600)]
    p_params_1, _ = _run_prefill_on_p(p_sched, "t1", tokens[:300])
    _run_decode_on_d(d_sched, "t1", tokens[:300], p_params_1, decode_tokens=4)

    # Turn 2 sent directly to D with no do_remote_prefill -> num_external == 0.
    direct_req = _make_token_request(
        "t2-direct", tokens[:520], max_tokens=4, kv_transfer_params=None
    )
    d_sched.add_request(direct_req)
    sched_out = d_sched.schedule()
    [new_req] = sched_out.scheduled_new_reqs
    # C4 has 0 local hit at 256, so reconciled fallback must be 0.
    assert new_req.num_computed_tokens == 0


@pytest.mark.cpu_test
def test_hybrid_swa_multiple_fa_groups_divergence_and_eviction():
    """Tests edge cases in KVCacheManager.get_computed_blocks_for_connector:
    1. Multiple FA groups where one FA group's tail block was evicted ->
       clamps num_local to min FA hit and truncates the longer FA group.
    2. An SWA group hitting deeper than FA -> falls back to reconciled hit.
    3. Non-cacheable groups (rebuilt_by_replay) do not trigger false divergence.
    """
    kv_cfg = _make_dsv4_like_kv_cache_config(
        num_blocks=512, include_non_cacheable_group=True
    )
    d_sched = _make_nixl_scheduler(
        engine_id="D", kv_cache_config=kv_cfg, max_model_len=2048
    )
    mgr = d_sched.kv_cache_manager

    # Seed a 512-token prefix locally so every cacheable group caches at 512.
    [seed] = create_requests(
        num_requests=1,
        num_tokens=512,
        max_tokens=1,
        same_prompt=True,
        block_size=4,
        req_ids=["seed"],
    )
    assert mgr.allocate_slots(seed, 512) is not None
    fa0_ids, fa1_ids, swa_ids, c4_ids, c128_ids, _ = mgr.get_block_ids("seed")
    mgr.free(seed)

    [probe] = create_requests(
        num_requests=1,
        num_tokens=600,
        max_tokens=1,
        same_prompt=True,
        block_size=4,
        req_ids=["probe"],
    )

    # Case 3: all cacheable groups hit 512; non-cacheable group 5 must NOT cause
    # false hit_diverged=True.
    blocks, num_local, _, hit_diverged = mgr.get_computed_blocks_for_connector(probe)
    assert num_local == 512
    assert hit_diverged is False
    assert len(blocks.blocks[0]) == 2
    assert len(blocks.blocks[1]) == 2

    # Case 2: evict FA0's second block (at 512) while SWA still hits 512 ->
    # SWA hits deeper than min FA (256), so must fall back to reconciled hit.
    mgr.block_pool.evict_blocks({fa0_ids[1]})
    blocks2, num_local2, _, hit_diverged2 = mgr.get_computed_blocks_for_connector(probe)
    assert num_local2 == 256
    assert hit_diverged2 is False
    assert len(blocks2.blocks[0]) == 1
    assert len(blocks2.blocks[1]) == 1

    # Case 1: now also evict C4's blocks at 256 and 512, and SWA/C128 at 512,
    # so FA0=256, FA1=512, SWA=256, C4=0, C128=256 ->
    # num_local must clamp to min(FA0, FA1) = 256, FA1 truncated to 1 block,
    # and hit_diverged = True (C4 lagged at 0).
    to_evict = {
        *(b for b in c4_ids if b != 0),
        *(b for b in swa_ids[4:] if b != 0),
        *(b for b in c128_ids[32:] if b != 0),
    }
    mgr.block_pool.evict_blocks(to_evict)
    blocks3, num_local3, _, hit_diverged3 = mgr.get_computed_blocks_for_connector(probe)
    assert num_local3 == 256
    assert hit_diverged3 is True
    assert len(blocks3.blocks[0]) == 1
    assert len(blocks3.blocks[1]) == 1
    assert len(blocks3.blocks[3]) == 0


@pytest.mark.cpu_test
def test_hybrid_swa_nixl_push_mode_turn2_prefix_hit():
    """Verify NixlPushConnector (push mode) also reuses D's full-attention
    prefix cache on Turn 2 when C4 lags at 0."""
    kv_cfg_p = _make_dsv4_like_kv_cache_config(num_blocks=512)
    kv_cfg_d = _make_dsv4_like_kv_cache_config(num_blocks=512)
    p_sched = _make_nixl_scheduler(
        engine_id="P",
        kv_role="kv_producer",
        kv_connector="NixlPushConnector",
        kv_cache_config=kv_cfg_p,
        max_model_len=2048,
    )
    d_sched = _make_nixl_scheduler(
        engine_id="D",
        kv_role="kv_consumer",
        kv_connector="NixlPushConnector",
        kv_cache_config=kv_cfg_d,
        max_model_len=2048,
    )

    tokens = [4000 + i for i in range(800)]

    # Turn 1: 300 tokens on D via push.
    req1_d = _make_token_request(
        "t1-d",
        tokens[:300],
        max_tokens=4,
        kv_transfer_params={
            "do_remote_prefill": True,
            "do_remote_decode": False,
            "transfer_id": "xfer-1",
            "remote_request_id": "t1-p",
            "remote_engine_id": "P",
            "remote_host": "127.0.0.1",
            "remote_port": 5600,
            "tp_size": 1,
        },
    )
    d_sched.add_request(req1_d)
    out1 = d_sched.schedule()
    _step_model_output(d_sched, out1, finished_recving={"t1-d"})
    for s in range(4):
        _step_model_output(d_sched, d_sched.schedule(), next_token_id=200 + s)

    # Turn 2: 600 tokens on P and D via push.
    req2_p = _make_token_request(
        "t2-p",
        tokens[:600],
        max_tokens=1,
        kv_transfer_params={
            "do_remote_decode": True,
            "do_remote_prefill": False,
            "transfer_id": "xfer-2",
        },
    )
    p_sched.add_request(req2_p)
    p_out2 = p_sched.schedule()
    _step_model_output(p_sched, p_out2, next_token_id=77)
    p_meta2 = p_sched.schedule().kv_connector_metadata
    assert p_meta2 is not None
    p_push_blocks = [list(g) for g in p_meta2.push_finished_blocks["t2-p"][0]]

    req2_d = _make_token_request(
        "t2-d",
        tokens[:600],
        max_tokens=4,
        kv_transfer_params={
            "do_remote_prefill": True,
            "do_remote_decode": False,
            "transfer_id": "xfer-2",
            "remote_request_id": "t2-p",
            "remote_engine_id": "P",
            "remote_host": "127.0.0.1",
            "remote_port": 5600,
            "tp_size": 1,
        },
    )
    d_sched.add_request(req2_d)
    d_out2 = d_sched.schedule()
    stats2 = d_sched.kv_cache_manager.make_prefix_cache_stats()
    assert stats2 is not None and stats2.hits == 256
    assert req2_d.num_computed_tokens == 600
    d_meta2 = d_out2.kv_connector_metadata
    assert d_meta2 is not None
    d_reg_blocks = [
        list(g) for g in d_meta2.push_registrations["t2-d"]["local_block_ids"]
    ]
    _verify_worker_block_pairing(d_reg_blocks, p_push_blocks)


@pytest.mark.cpu_test
def test_turn2_exact_same_prompt_reuses_prefix_and_pulls_tail():
    """Re-sending the exact same unaligned prompt (30,000 tokens) on Turn 2
    still reuses 29,952 tokens locally on D and pulls only the 48-token tail
    and trailing sliding windows over NIXL."""
    p_sched = _make_nixl_scheduler(engine_id="P", num_blocks=16384)
    d_sched = _make_nixl_scheduler(engine_id="D", num_blocks=16384)

    tokens = [5000 + i for i in range(30000)]
    p_params_1, _ = _run_prefill_on_p(p_sched, "t1", tokens)
    _run_decode_on_d(d_sched, "t1", tokens, p_params_1, decode_tokens=4)

    p_params_2, p_hits_2 = _run_prefill_on_p(p_sched, "t2", tokens)
    assert p_hits_2 == 29952
    d_hits_2, d_ext_2, d_blks_2, p_blks_2 = _run_decode_on_d(
        d_sched, "t2", tokens, p_params_2, decode_tokens=4
    )
    assert d_hits_2 == 29952
    assert d_ext_2 == 48
    aligned_d, aligned_p = _verify_worker_block_pairing(d_blks_2, p_blks_2)
    # Only the final partial 256-token block is pulled for each FA group.
    assert len(aligned_d[0]) == 1
    assert len(aligned_d[1]) == 1
    assert len(aligned_d[3]) == 2


@pytest.mark.cpu_test
def test_lagging_nonzero_swa_hit_with_extra_retained_tokens_has_no_null_holes():
    """When a sliding-window group has a lagging non-zero hit (0 < sw_hit < fa_hit)
    and extra_retained_tokens > 0, clearing its stale local blocks avoids null
    holes inside the retained window during external allocation."""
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
    vllm_config = create_vllm_config(
        max_model_len=1024,
        max_num_batched_tokens=1024,
        max_num_seqs=4,
        block_size=64,
    )
    vllm_config.cache_config.num_gpu_blocks = 512
    vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector="NixlConnector", kv_role="kv_consumer", engine_id="D"
    )
    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler."
        "NixlBaseConnectorScheduler.set_xfer_handshake_metadata"
    ):
        sched = Scheduler(
            vllm_config=vllm_config,
            kv_cache_config=kv_cfg,
            structured_output_manager=StructuredOutputManager(vllm_config),
            block_size=64,
            hash_block_size=16,
            collect_stats=True,
        )
    mgr = sched.kv_cache_manager

    # Seed 192 tokens (3 FA blocks, 12 SWA blocks).
    [seed] = create_requests(
        num_requests=1,
        num_tokens=192,
        max_tokens=1,
        same_prompt=True,
        block_size=16,
        req_ids=["seed"],
    )
    assert mgr.allocate_slots(seed, 192) is not None
    _, swa_ids = mgr.get_block_ids("seed")
    mgr.free(seed)

    # Evict SWA blocks for boundaries 128 and 192 so SWA hits 64 while FA hits 192.
    mgr.block_pool.evict_blocks({b for b in swa_ids[4:] if b != 0})

    [req] = create_requests(
        num_requests=1,
        num_tokens=200,
        max_tokens=1,
        same_prompt=True,
        block_size=16,
        req_ids=["probe"],
    )
    blocks, num_local, _, hit_diverged = mgr.get_computed_blocks_for_connector(req)
    assert num_local == 192
    assert hit_diverged is True
    assert len(blocks.blocks[1]) == 0

    # Allocate with 8 external tokens (total 200): retained window starts at
    # (200 - (31 + 48)) // 16 = 121 // 16 = 7, ending at cdiv(200, 16) = 13.
    # Every block in [7, 13) must be backed (non-null).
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
    """Verify get_computed_blocks_for_connector leaves non-hybrid, pure-SWA,
    and Full+ChunkedLocal hybrid models safely on reconciled hits."""
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    # 1. Pure SWA (no FA group)
    pure_swa_cfg = KVCacheConfig(
        num_blocks=128,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["swa0"],
                AttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
                ),
                manager_config=SlidingWindowManager.config(sliding_window=32),
            ),
            make_kv_cache_group(
                ["swa1"],
                AttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
                ),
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

    # 2. Full + ChunkedLocalAttention: lagging ChunkedLocal must reconcile
    cla_cfg = KVCacheConfig(
        num_blocks=128,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["fa"],
                AttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
                ),
                manager_config=FullAttentionManager.config(),
            ),
            make_kv_cache_group(
                ["cla"],
                AttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
                ),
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
    # Evict CLA tail block (tokens 80..95) so CLA lags behind FA (80 vs 96).
    cla_mgr.block_pool.evict_blocks({cla_ids[-1]})
    [c2] = create_requests(
        1, 112, max_tokens=1, same_prompt=True, block_size=16, req_ids=["c2"]
    )
    _, cla_hit, _, cla_diverged = cla_mgr.get_computed_blocks_for_connector(c2)
    assert cla_hit == 80 and cla_diverged is False
