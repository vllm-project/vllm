# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Sage-NCP clock arithmetic, state masking, and kernels.

Purpose and Design
------------------
Verifies invariants whose failure produces silent numerical corruption rather
than runtime exceptions:
- Concept clock index mapping and pre-first-chunk masking.
- Single-phase batch validation and rejection of mixed-phase decode steps.
- Page-addressed `ConceptState` zero-masking for positions before the first
  closed chunk and for padded rows.
- `plan_prefill` FlashAttention cumulative length rebasing and `uncached`
  cold-group detection.
- `advance` float32 chunk accumulation, NaN-safe phase-0 overwrite, and
  slot-selective updates.
- `PackedConceptHeads.fold_absorbed` numerical equivalence and fused Triton
  `mix_norm_scale_add`, `norm_add_norm`, and `concept_fusion` accuracy.
- Concept-clock GDN and `NCPConceptStore` prefill checkpoint alignment and
  `"align"`-mode metadata invariants.
- `SageNCPVLConfig` validation, YaRN RoPE parameter standardization,
  Route 1 image/video preprocessing, placeholder expansion, and multimodal
  weight routing.
"""

import json
import math
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    ensure_model_parallel_initialized,
    init_distributed_environment,
)
from vllm.model_executor.layers.fusion.mm_input_norm import FusedMMInputNorm
from vllm.model_executor.layers.mamba.abstract import (
    get_mamba_prefill_checkpoint_alignment,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.models.sage_ncp.common.clock import (
    closes,
    concept_index,
    starts,
)
from vllm.models.sage_ncp.common.concept_state import (
    ConceptState,
    StepRows,
)
from vllm.models.sage_ncp.common.config import (
    SageNCPConfig,
    SageNCPVLConfig,
)
from vllm.models.sage_ncp.common.gdn import NCPGatedDeltaNet
from vllm.models.sage_ncp.common.heads import PackedConceptHeads
from vllm.models.sage_ncp.common.image_prep import (
    Route1ImagePrepConfig,
    Route1VideoPrepConfig,
    compute_route1_geometry,
    get_route1_image_config,
    get_route1_video_config,
    preprocess_route1_images,
    preprocess_route1_videos,
)
from vllm.models.sage_ncp.common.vl import (
    SageNCPVLForConditionalGeneration,
    _replace_single_token_placeholders,
)
from vllm.models.sage_ncp.nvidia import latent_mla
from vllm.models.sage_ncp.nvidia.concept_gdn import (
    NCPConceptGDNMetadataBuilder,
)
from vllm.models.sage_ncp.nvidia.concept_store import NCPConceptStore
from vllm.models.sage_ncp.nvidia.latent_mla import Dims, plan_prefill
from vllm.models.sage_ncp.nvidia.ops.chunk_kernels import advance
from vllm.models.sage_ncp.nvidia.ops.route_kernels import (
    concept_fusion,
    mix_norm_scale_add,
    norm_add_norm,
    norm_scale_add_with_scale,
    packed_router_weights,
    router_weights,
    self_mix_norm_scale_add,
    source_scales,
)
from vllm.sampling_params import SamplingParams
from vllm.transformers_utils.config import patch_rope_parameters
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    MambaSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.worker.gpu.concept_clock_utils import one_phase

STRIDE = 4
HIDDEN, BANK, SLOTS = 8, 2, 3
LEFTOVER = 7.0


def _make_state() -> tuple[ConceptState, torch.Tensor]:
    pages = torch.arange(SLOTS, dtype=torch.long)
    store = SimpleNamespace(
        kv_cache=(
            torch.full((SLOTS, HIDDEN), LEFTOVER),
            torch.full((SLOTS, BANK, HIDDEN), LEFTOVER),
        )
    )
    state = ConceptState(
        store=store,
        stride=STRIDE,
        num_sources=2,
        hidden_size=HIDDEN,
        max_requests=SLOTS,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    return state, pages


def test_closing_position_reads_its_own_chunk():
    index, exists = concept_index(torch.arange(12), STRIDE)
    assert index[3:7].tolist() == [0, 0, 0, 0]
    assert index[7:11].tolist() == [1, 1, 1, 1]
    assert exists[3:].all()


def test_no_concept_before_the_first_chunk():
    _, exists = concept_index(torch.arange(12), STRIDE)
    assert exists[:3].tolist() == [False, False, False]


def test_one_phase_decides_the_whole_step():
    assert [starts(phase, STRIDE) for phase in range(8)] == [
        True,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
    ]
    assert [closes(phase, STRIDE) for phase in range(8)] == [
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        True,
    ]
    for phase in range(STRIDE):
        assert one_phase([phase, 4 + phase, 400 + phase], STRIDE) == phase
    assert one_phase([], STRIDE) is None


def test_mixed_phase_is_refused():
    with pytest.raises(ValueError, match="concept-clock phase"):
        one_phase([3, 4], STRIDE)


def test_a_decode_row_before_its_first_chunk_reads_nothing():
    state, pages = _make_state()
    concept, bank = state.read(
        SLOTS,
        torch.tensor([0, STRIDE, 8 * STRIDE]),
        pages,
        padding=torch.tensor([False, False, True]),
    )
    assert concept[0].count_nonzero() == 0
    assert bank[0].count_nonzero() == 0
    assert (concept[1] == LEFTOVER).all()
    assert (bank[1] == LEFTOVER).all()
    assert concept[2].count_nonzero() == 0
    assert bank[2].count_nonzero() == 0


def test_a_step_that_closes_nothing_reads_the_store_masked():
    state, pages = _make_state()
    empty_idx = torch.zeros(0, dtype=torch.long)
    rows = StepRows(
        pooled=torch.zeros((0, 2, HIDDEN)),
        pooled_positions=empty_idx,
        text_base=torch.zeros(2, dtype=torch.long),
        row_before=torch.zeros(2, dtype=torch.long),
        row_slots=torch.tensor([0, 1]),
        partial=torch.zeros((2, 2, HIDDEN)),
        prefill_last=empty_idx,
        decode_rows=empty_idx,
        decode_slots=empty_idx,
        slot_carried=torch.tensor([0, 1]),
        slot_seeded=empty_idx,
        per_concept_decode=empty_idx,
        slot_closed=empty_idx,
        request_slots=torch.tensor([0, 1]),
    )
    empty_concepts, empty_banks = state.empty_rows()
    concept, bank = state.row_concepts(
        rows, empty_concepts, empty_banks, torch.tensor([0, 1]), pages, None
    )
    assert concept.count_nonzero() == 0
    assert bank.count_nonzero() == 0

    concept, _ = state.row_concepts(
        rows,
        empty_concepts,
        empty_banks,
        torch.tensor([STRIDE - 1, STRIDE]),
        pages,
        None,
    )
    assert (concept == LEFTOVER).all()


def test_a_prefill_group_covers_its_requests():
    cases = (
        ("one cold request", [0, 1024], [1024], 32768, 1, [True]),
        (
            "four cold that fit",
            [0, 1024, 2048, 3072, 4096],
            [1024] * 4,
            32768,
            1,
            [True],
        ),
        (
            "four cached split",
            [0, 1024, 2048, 3072, 4096],
            [4096] * 4,
            8192,
            2,
            [False, False],
        ),
        ("request with no rows", [0, 8, 8, 16], [8, 12, 16], 32768, 2, [True, False]),
        (
            "request with no context",
            [0, 8, 16, 24],
            [8, 0, 16],
            32768,
            2,
            [True, False],
        ),
        ("nothing at all", [0], [], 32768, 0, []),
        ("every context zero", [0, 8, 16], [0, 0], 32768, 0, []),
    )
    for name, starts_loc, lengths, budget, expected, uncached in cases:
        groups, cu = plan_prefill(starts_loc, lengths, budget)
        assert len(groups) == expected, name
        assert [g.uncached for g in groups] == uncached, name
        for group in groups:
            count = len(group.requests) + 1
            over_query = cu[0][group.cu_at : group.cu_at + count]
            over_context = cu[1][group.cu_at : group.cu_at + count]
            assert over_query[0] == 0 and over_context[0] == 0, name
            assert over_query[-1] == group.query.stop - group.query.start, name
            assert over_context[-1] == group.context, name
            spans = [
                over_context[index + 1] - over_context[index]
                for index in range(count - 1)
            ]
            assert max(spans) == group.longest, name
            assert sum(spans) <= budget or len(group.requests) == 1, name


def test_packed_concept_heads_fold_matches_unfolded():
    config = SageNCPConfig(
        shift_tokens=3,
        hidden_size=64,
        num_codebooks=4,
        codebook_size=16,
    )
    with (
        set_current_vllm_config(VllmConfig()),
        tempfile.NamedTemporaryFile() as dist_file,
    ):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"file://{dist_file.name}",
            local_rank=0,
            backend="gloo",
        )
        try:
            ensure_model_parallel_initialized(1, 1)
            heads = PackedConceptHeads(config)
            torch.manual_seed(0)
            heads.projection.weight.data.normal_(0, 0.05)
            heads.projection.bias.data.normal_(0, 0.05)
            heads.codebooks.data.normal_(0, 0.05)
            x = torch.randn(7, 64)

            logits = heads.projection(x).view(7, 4, 16)
            expected = torch.einsum("bnk,nkd->bnd", logits, heads.codebooks).reshape(
                7, 64
            )

            heads.fold_absorbed()
            actual = heads.concept(x)
            assert torch.allclose(actual, expected, atol=1e-5)
        finally:
            cleanup_dist_env_and_memory()


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA Triton kernels"
)
def test_a_chunk_is_the_mean_of_the_steps_that_filled_it():
    stride, requests, sources, hidden = 4, 3, 5, 16
    device = torch.device("cuda")
    # Populate initial sums with NaN to verify phase-0 overwrite safety.
    sums = torch.full(
        (requests, sources, hidden),
        float("nan"),
        dtype=torch.float32,
        device=device,
    )
    pooled = torch.zeros(
        (requests, sources, hidden), dtype=torch.bfloat16, device=device
    )
    slots = torch.arange(requests, dtype=torch.long, device=device)
    steps = [
        torch.randn(requests, sources, hidden, dtype=torch.bfloat16, device=device)
        for _ in range(stride)
    ]
    for index, step in enumerate(steps):
        advance(sums, step, index == 0, pooled, stride, slots)
        upto = torch.stack(steps[: index + 1]).to(torch.float32).sum(0)
        assert not torch.isnan(sums).any(), index
        assert torch.allclose(sums, upto, atol=1e-3), index
        assert torch.allclose(pooled.to(torch.float32), upto / stride, atol=1e-2), index


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA Triton kernels"
)
def test_a_step_touches_only_the_slots_it_carries():
    stride, requests, sources, hidden = 4, 4, 2, 8
    device = torch.device("cuda")
    sums = torch.zeros((requests, sources, hidden), dtype=torch.float32, device=device)
    sums[1] = 5.0
    sums[3] = 9.0
    pooled = torch.zeros(
        (requests, sources, hidden), dtype=torch.bfloat16, device=device
    )
    step = torch.ones(2, sources, hidden, dtype=torch.bfloat16, device=device)
    slots = torch.tensor([0, 2], dtype=torch.long, device=device)
    advance(sums, step, False, pooled, stride, slots)
    assert torch.equal(sums[0], torch.ones_like(sums[0]))
    assert torch.equal(sums[2], torch.ones_like(sums[2]))
    assert torch.equal(sums[1], torch.full_like(sums[1], 5.0))
    assert torch.equal(sums[3], torch.full_like(sums[3], 9.0))


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA Triton kernels"
)
@pytest.mark.parametrize("rows", [8, 96])
def test_fused_route_and_norm_kernels_match_reference(rows: int):
    torch.manual_seed(42)
    device = torch.device("cuda")
    hidden, count, streams, eps = 128, 3, 4, 1e-6
    sources = torch.randn(rows, count, hidden, device=device, dtype=torch.bfloat16)
    weights = torch.softmax(
        torch.randn(rows, streams, count, device=device, dtype=torch.bfloat16),
        dim=-1,
    )
    src_norm = torch.randn(hidden, device=device, dtype=torch.bfloat16)
    post_norm = torch.randn(streams, hidden, device=device, dtype=torch.bfloat16)
    residual = torch.randn(streams, rows, hidden, device=device, dtype=torch.bfloat16)
    bias = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16)

    scales = source_scales(sources, eps)
    out = mix_norm_scale_add(
        sources, weights, src_norm, post_norm, residual, eps, eps, scales, bias
    )
    out_inline = mix_norm_scale_add(
        sources, weights, src_norm, post_norm, residual, eps, eps, None, bias
    )

    src_f = sources.float()
    normed_src = src_f * torch.rsqrt(src_f.pow(2).mean(-1, keepdim=True) + eps)
    mixed = torch.einsum("rsc,rch->srh", weights.float(), normed_src) * src_norm.float()
    mixed_norm = mixed * torch.rsqrt(mixed.pow(2).mean(-1, keepdim=True) + eps)
    ref = (mixed_norm * post_norm.float().unsqueeze(1) + residual.float()).to(
        torch.bfloat16
    ) + bias.unsqueeze(0)

    assert torch.allclose(out, ref, atol=3e-2, rtol=2e-2)
    assert torch.allclose(out_inline, ref, atol=3e-2, rtol=2e-2)

    x = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16)
    r = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16)
    w1 = torch.randn(hidden, device=device, dtype=torch.bfloat16)
    w2 = torch.randn(hidden, device=device, dtype=torch.bfloat16)
    h_act, n_act = norm_add_norm(x, w1, r, w2, eps)
    h_ref = F.rms_norm(x, (hidden,), w1, eps) + r
    n_ref = F.rms_norm(h_ref, (hidden,), w2, eps)
    assert torch.allclose(h_act, h_ref, atol=2e-2, rtol=2e-2)
    assert torch.allclose(n_act, n_ref, atol=2e-2, rtol=2e-2)

    alpha = torch.tensor(0.75, device=device, dtype=torch.float32)
    fused = concept_fusion(x, w1, r, w2, alpha, eps)
    fused_ref = (
        F.rms_norm(x, (hidden,), w1, eps).float()
        + alpha * F.rms_norm(r, (hidden,), w2, eps).float()
    ).to(torch.bfloat16)
    assert torch.allclose(fused, fused_ref, atol=2e-2, rtol=2e-2)


def _make_ncp_scheduler(
    block_size: int = 64,
    max_num_batched_tokens: int = 512,
    enable_prefix_caching: bool = True,
) -> Scheduler:
    from vllm.config import (
        CacheConfig,
        ModelConfig,
        ObservabilityConfig,
        ParallelConfig,
        SchedulerConfig,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        SageNCPConfig(shift_tokens=STRIDE - 1).save_pretrained(tmpdir)
        model_config = ModelConfig(
            model=tmpdir,
            dtype="bfloat16",
            seed=42,
            skip_tokenizer_init=True,
            max_model_len=2048,
        )
    assert model_config.concept_stride == STRIDE
    scheduler_config = SchedulerConfig(
        max_num_seqs=16,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=2048,
        enable_chunked_prefill=True,
        async_scheduling=False,
        is_encoder_decoder=False,
        watermark=0.0,
    )
    cache_config = CacheConfig(
        block_size=block_size,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=enable_prefix_caching,
    )
    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=ParallelConfig(),
        observability_config=ObservabilityConfig(),
    )
    cache_config.num_gpu_blocks = 256
    layer = FullAttentionManager.layer_config(
        AttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=16,
            dtype=torch.bfloat16,
        )
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=256,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup(
                dict.fromkeys(["layer"], layer.spec),
                layer.manager_config,
                layer.spec.block_size,
                layer.spec.dcp_sharded,
            )
        ],
    )
    return Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=block_size,
        collect_stats=False,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )


def _make_req(req_id: str, tokens: list[int], block_size: int = 64) -> Request:
    init_none_hash(sha256)
    hasher = get_request_block_hasher(block_size, sha256)
    params = SamplingParams(ignore_eos=True, max_tokens=32)
    params.update_from_generation_config({}, 99999)
    return Request(
        request_id=req_id,
        prompt_token_ids=tokens,
        sampling_params=params,
        pooling_params=None,
        block_hasher=hasher,
    )


def _step_and_sample(scheduler: Scheduler):
    before_computed = {
        req_id: req.num_computed_tokens for req_id, req in scheduler.requests.items()
    }
    sched_out = scheduler.schedule()
    # Every scheduled 1-token step must share a single concept-clock phase.
    single_tok_computed = []
    new_computed = {
        r.req_id: r.num_computed_tokens for r in sched_out.scheduled_new_reqs
    }
    for req_id, n_toks in sched_out.num_scheduled_tokens.items():
        comp = new_computed.get(req_id, before_computed[req_id])
        if n_toks == 1:
            single_tok_computed.append(comp)
    one_phase(single_tok_computed, STRIDE)

    req_ids = list(sched_out.num_scheduled_tokens.keys())
    sampled = []
    for req_id in req_ids:
        req = scheduler.requests[req_id]
        # Sample a token whenever the request reaches or exceeds prompt completion.
        if (
            req.num_computed_tokens + sched_out.num_scheduled_tokens[req_id]
            >= req.num_prompt_tokens
        ):
            sampled.append([11])
        else:
            sampled.append([])
    model_out = ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=sampled,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(sched_out, model_out)
    return sched_out


def test_scheduler_delays_prefix_cached_single_token_tail_to_matching_phase():
    scheduler = _make_ncp_scheduler(block_size=64, max_num_batched_tokens=512)
    req0 = _make_req("req0", [7] * 65, block_size=64)
    scheduler.add_request(req0)

    # Chunk 1 prefills the 64-token aligned prefix; subsequent steps complete
    # the 1-token tail at phase 0 and decode up to computed == 67 (phase 3).
    while req0.num_computed_tokens < 67:
        _step_and_sample(scheduler)
    assert req0.num_computed_tokens == 67

    # Advance current_step so the next schedule() executes at phase 3 (67 % 4 == 3).
    while (scheduler.current_step + 1) % STRIDE != 3:
        _step_and_sample(scheduler)
        if req0.num_computed_tokens > 67:
            break
    # Ensure req0 sits at phase 3 right before a phase-3 step.
    while req0.num_computed_tokens % STRIDE != 3:
        _step_and_sample(scheduler)
    while (scheduler.current_step + 1) % STRIDE != 3:
        scheduler.current_step += 1

    # Add req1 (identical 65-token prompt -> 64-token prefix cache hit, 1 token left
    # at phase 0) and req2 (cold 12-token prompt behind req1 in WAITING).
    req1 = _make_req("req1", [7] * 65, block_size=64)
    req2 = _make_req("req2", [9] * 12, block_size=64)
    scheduler.add_request(req1)
    scheduler.add_request(req2)

    out_phase3 = _step_and_sample(scheduler)
    assert out_phase3.num_scheduled_tokens["req0"] == 1
    assert "req1" not in out_phase3.num_scheduled_tokens
    # req2 behind req1 must not be stalled while req1 waits for phase 0.
    assert out_phase3.num_scheduled_tokens["req2"] == 12

    # Next step is phase 0: req0, req1 (prefix-cached 1-token tail at 64), and req2
    # (now decoding at 12) all share phase 0 and run together.
    out_phase0 = _step_and_sample(scheduler)
    assert out_phase0.num_scheduled_tokens["req0"] == 1
    assert out_phase0.num_scheduled_tokens["req1"] == 1
    assert out_phase0.num_scheduled_tokens["req2"] == 1

    # A 1-token cold prompt (computed == 0, phase 0) arriving before a phase-1 step
    # is likewise held until phase 0.
    req3 = _make_req("req3", [5], block_size=64)
    scheduler.add_request(req3)
    out_phase1 = _step_and_sample(scheduler)
    assert "req3" not in out_phase1.num_scheduled_tokens
    _step_and_sample(scheduler)  # phase 2
    _step_and_sample(scheduler)  # phase 3
    out_next_phase0 = _step_and_sample(scheduler)  # phase 0
    assert out_next_phase0.num_scheduled_tokens["req3"] == 1


def test_scheduler_concept_aligned_split_budget_and_resume_invariants():
    scheduler = _make_ncp_scheduler(block_size=64, max_num_batched_tokens=64)

    # 1. Intermediate prefill chunk with budget < concept_stride returns 0 rather
    # than advancing computed to an unaligned position.
    req_mid = _make_req("mid", [3] * 128, block_size=64)
    for tiny_budget in (1, 2, 3):
        assert (
            scheduler._concept_aligned_split(
                req_mid, tiny_budget, num_computed_tokens=64
            )
            == 0
        )
    assert scheduler._concept_aligned_split(req_mid, 7, num_computed_tokens=64) == 4

    # 2. Trailing < stride prompt tail (L = 67, whole = 64, remaining = 3) must not
    # be split or clipped to 1 when token_budget < 3.
    req_tail = _make_req("tail", [4] * 67, block_size=64)
    assert scheduler._concept_aligned_split(req_tail, 1, num_computed_tokens=64) == 0
    assert scheduler._concept_aligned_split(req_tail, 2, num_computed_tokens=64) == 0
    assert scheduler._concept_aligned_split(req_tail, 3, num_computed_tokens=64) == 3

    # 3. Preempted & resumed request (prompt = 5, total tokens = 15) aligns whole
    # re-prefill chunks up to 12, schedules the 3-token tail intact, and returns 1
    # during subsequent sync and async decode.
    req_resumed = _make_req("resumed", [8] * 5, block_size=64)
    for tok in range(10):
        req_resumed.append_output_token_ids(100 + tok)
    assert req_resumed.num_prompt_tokens == 5
    assert req_resumed.num_tokens == 15
    assert (
        scheduler._concept_aligned_split(req_resumed, 15, num_computed_tokens=0) == 12
    )
    assert scheduler._concept_aligned_split(req_resumed, 2, num_computed_tokens=12) == 0
    assert scheduler._concept_aligned_split(req_resumed, 3, num_computed_tokens=12) == 3

    # Async decode right after 15-token re-prefill
    # (num_tokens=15, placeholders=1, computed=15).
    req_resumed.num_computed_tokens = 15
    req_resumed.num_output_placeholders = 1
    assert scheduler._concept_aligned_split(req_resumed, 1) == 1

    # Sync decode after token 16 is appended
    # (num_tokens=16, placeholders=0, computed=15).
    req_resumed.num_output_placeholders = 0
    req_resumed.append_output_token_ids(200)
    assert req_resumed.num_tokens == 16
    assert scheduler._concept_aligned_split(req_resumed, 1) == 1


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA Triton kernels"
)
@pytest.mark.parametrize("rows", [1, 8, 32, 192])
def test_packed_and_splitk_router_kernels_match_unfolded_reference(rows: int):
    torch.manual_seed(123 + rows)
    device = torch.device("cuda")
    hidden = 4096
    eps = 1e-6
    x = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16)
    out_raw, raw_scale = norm_scale_add_with_scale(
        x,
        torch.ones(hidden, device=device, dtype=torch.bfloat16),
        torch.zeros_like(x),
        eps,
        eps,
    )
    ref_raw = F.rms_norm(
        x, (hidden,), torch.ones(hidden, device=device, dtype=torch.bfloat16), eps
    )
    ref_scale = torch.rsqrt(ref_raw.float().pow(2).mean(-1) + eps)
    assert torch.allclose(out_raw, ref_raw, atol=2e-2, rtol=2e-2)
    assert torch.allclose(raw_scale, ref_scale, atol=1e-5, rtol=1e-5)

    # Three routes mimicking a Decoder layer before an MLA layer:
    # self_route (4->3 streams, 3 sources), cross0 (4->3 streams, 3 sources),
    # cross1 (4->1 stream, 5 sources).
    configs = [
        (4, (0, 1, 3), 3),
        (4, (0, 1, 3), 3),
        (4, (3,), 5),
    ]
    w1_list, w2_list, st_list, spec, refs = [], [], [], [], []
    w_off = w2_off = st_off = out_off = 0
    slices = []
    for full_s, keep, count in configs:
        width = full_s * count
        norm_w = 1.0 + 0.1 * torch.randn(hidden, device=device, dtype=torch.bfloat16)
        w1 = 0.02 * torch.randn(width, hidden, device=device, dtype=torch.bfloat16)
        w2_full = 0.02 * torch.randn(width, width, device=device, dtype=torch.bfloat16)
        st_full = 0.05 * torch.randn(full_s, count, device=device, dtype=torch.bfloat16)
        idx = list(keep)
        w2_act = (
            w2_full.view(full_s, count, width)[idx]
            .reshape(len(idx) * count, width)
            .contiguous()
        )
        st_act = st_full[idx].contiguous()

        # Single-route split-K / fused router check with pruned w2
        single = router_weights(out_raw, norm_w, w1, w2_act, st_act, eps)
        xf = out_raw.float()
        inv = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        inner = ((xf * norm_w.float()) @ w1.float().T) * inv
        logits = (F.gelu(inner) @ w2_full.float().T).view(
            rows, full_s, count
        ) + st_full.float()
        ref = torch.softmax(logits, dim=-1)[:, idx, :].to(torch.bfloat16)
        assert torch.allclose(single, ref, atol=1.5e-2, rtol=1.5e-2)
        refs.append(ref)

        w1_fold = (w1.float() * norm_w.float().unsqueeze(0)).to(torch.bfloat16)
        w1_list.append(w1_fold)
        w2_list.append(w2_act.reshape(-1))
        st_list.append(st_act.reshape(-1))
        out_len = len(idx) * count
        spec.extend((w_off, width, len(idx), count, w2_off, st_off, out_off))
        slices.append((out_off, out_off + out_len, len(idx), count))
        w_off += width
        w2_off += w2_act.numel()
        st_off += st_act.numel()
        out_off += out_len

    w1_packed = torch.cat(w1_list, dim=0).contiguous()
    w2_packed = torch.cat(w2_list, dim=0).contiguous()
    st_packed = torch.cat(st_list, dim=0).contiguous()

    for scale_in in (raw_scale, None):
        flat = packed_router_weights(
            out_raw,
            w1_packed,
            w2_packed,
            st_packed,
            scale_in,
            3,
            out_off,
            spec,
            eps,
            eps,
            eps,
        )
        for r_idx, (o0, o1, s_cnt, c_cnt) in enumerate(slices):
            got = flat[:, o0:o1].view(rows, s_cnt, c_cnt)
            assert torch.allclose(got, refs[r_idx], atol=1.5e-2, rtol=1.5e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA Triton kernels"
)
@pytest.mark.parametrize("rows", [6, 160])
@pytest.mark.parametrize("streams", [1, 3, 4])
@pytest.mark.parametrize("count", [2, 4, 5])
def test_self_mix_norm_scale_add_and_2d_residual_match_reference(
    rows: int, streams: int, count: int
):
    torch.manual_seed(700 + rows + streams * 10 + count)
    device = torch.device("cuda")
    hidden, eps = 256, 1e-6
    src_list = [
        torch.randn(rows, hidden, device=device, dtype=torch.bfloat16)
        for _ in range(count)
    ]
    stacked = torch.stack(src_list, dim=1)
    scales_2d = source_scales(stacked, eps)
    scale_list = [scales_2d[:, i].contiguous() for i in range(count)]
    weights = torch.softmax(
        torch.randn(rows, streams, count, device=device, dtype=torch.bfloat16),
        dim=-1,
    )
    src_norm = 1.0 + 0.1 * torch.randn(hidden, device=device, dtype=torch.bfloat16)
    post_norm = 0.05 * torch.randn(streams, hidden, device=device, dtype=torch.bfloat16)

    got = self_mix_norm_scale_add(
        src_list[0],
        src_list[1],
        scale_list[0],
        scale_list[1],
        weights,
        src_norm,
        post_norm,
        eps,
        src_list[2] if count >= 3 else None,
        src_list[3] if count >= 4 else None,
        src_list[4] if count >= 5 else None,
        scale_list[2] if count >= 3 else None,
        scale_list[3] if count >= 4 else None,
        scale_list[4] if count >= 5 else None,
    )
    ref = mix_norm_scale_add(
        stacked,
        weights,
        src_norm,
        post_norm,
        src_list[-1],
        eps,
        eps,
        scales_2d,
    )
    assert torch.allclose(got, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA Triton kernels"
)
@pytest.mark.parametrize("heads", [16, 24])
@pytest.mark.parametrize("page_rows", [128, 48])
def test_latent_mla_fused_store_and_coalesced_decode_match_expanded(
    heads: int,
    page_rows: int,
):
    torch.manual_seed(900 + page_rows + heads)
    device = torch.device("cuda")
    dims = Dims(heads=heads, content=192, value=256, latent=512, pos=64)
    eps = 1e-6
    scale = (dims.content + dims.pos) ** -0.5
    row_slots = latent_mla.page_row_slots(dims.latent, dims.pos, dims.heads)
    num_blocks = 32
    cache = torch.zeros(
        (num_blocks, 1, page_rows, row_slots),
        device=device,
        dtype=torch.bfloat16,
    )

    up_weight = 0.02 * torch.randn(
        dims.heads * (dims.content + dims.value),
        dims.latent,
        device=device,
        dtype=torch.bfloat16,
    )
    k_norm_w = 1.0 + 0.1 * torch.randn(
        dims.content, device=device, dtype=torch.bfloat16
    )
    k_absorb, v_absorb, w_k_up = latent_mla.absorb(up_weight, k_norm_w, dims)

    seq_lens_list = [135, 640, 65]
    batch = len(seq_lens_list)
    max_pages = 20
    block_table = torch.zeros((batch, max_pages), device=device, dtype=torch.int32)
    # Assign shuffled non-contiguous page blocks
    perm = torch.randperm(num_blocks - 1, device=device, dtype=torch.int32) + 1
    cursor = 0
    all_latents, all_kpos, all_slots = [], [], []
    req_latents, req_kpos = [], []
    for b_idx, seq_len in enumerate(seq_lens_list):
        pages_needed = (seq_len + page_rows - 1) // page_rows
        assigned = perm[cursor : cursor + pages_needed]
        cursor += pages_needed
        block_table[b_idx, :pages_needed] = assigned
        lat = 0.2 * torch.randn(
            seq_len, dims.latent, device=device, dtype=torch.bfloat16
        )
        kp = 0.2 * torch.randn(seq_len, dims.pos, device=device, dtype=torch.bfloat16)
        req_latents.append(lat)
        req_kpos.append(kp)
        pos_idx = torch.arange(seq_len, device=device)
        slots = (
            assigned[(pos_idx // page_rows)].long() * page_rows
            + (pos_idx % page_rows).long()
        )
        all_latents.append(lat)
        all_kpos.append(kp)
        all_slots.append(slots)

    # Append a negative padded slot (-1) to verify padding safety
    cat_lat = torch.cat(
        all_latents
        + [torch.full((1, dims.latent), 99.0, device=device, dtype=torch.bfloat16)]
    )
    cat_kp = torch.cat(
        all_kpos
        + [torch.full((1, dims.pos), 99.0, device=device, dtype=torch.bfloat16)]
    )
    cat_slots = torch.cat(
        all_slots + [torch.tensor([-1], device=device, dtype=torch.long)]
    )
    pages = latent_mla._Pages(cache, dims)
    k_proj = F.linear(cat_lat, w_k_up)
    latent_mla._store_with_scales(
        pages,
        k_proj,
        cat_lat,
        cat_kp,
        cat_slots,
        dims,
        eps,
        head_stride=dims.content,
    )

    q_c = 0.2 * torch.randn(
        batch, dims.heads, dims.content, device=device, dtype=torch.bfloat16
    )
    q_p = 0.2 * torch.randn(
        batch, dims.heads, dims.pos, device=device, dtype=torch.bfloat16
    )
    step = SimpleNamespace(
        block_table=block_table,
        seq_lens=torch.tensor(seq_lens_list, device=device, dtype=torch.int32),
    )
    actual = torch.empty(
        (batch, dims.heads * dims.value), device=device, dtype=torch.bfloat16
    )
    latent_mla._decode(pages, step, q_c, q_p, k_absorb, v_absorb, scale, dims, actual)

    # Exact expanded multi-head reference
    refs = []
    for b_idx, seq_len in enumerate(seq_lens_list):
        exp_kv = F.linear(req_latents[b_idx], up_weight).view(
            seq_len, dims.heads, dims.content + dims.value
        )
        kc = F.rms_norm(exp_kv[:, :, : dims.content], (dims.content,), k_norm_w, eps)
        val = exp_kv[:, :, dims.content :]
        kp_b = req_kpos[b_idx].unsqueeze(1).expand(-1, dims.heads, -1)
        scores = (
            torch.einsum("hd,shd->hs", q_c[b_idx].float(), kc.float())
            + torch.einsum("hp,shp->hs", q_p[b_idx].float(), kp_b.float())
        ) * scale
        probs = torch.softmax(scores, dim=-1)
        out_b = torch.einsum("hs,shv->hv", probs, val.float()).reshape(-1)
        refs.append(out_b.to(torch.bfloat16))
    expected = torch.stack(refs, dim=0)
    assert torch.allclose(actual, expected, atol=2.5e-2, rtol=2e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA Triton kernels"
)
@pytest.mark.parametrize("interleaved", [False, True])
def test_latent_mla_mixed_step_routes_single_query_decode_to_absorbed_kernel(
    interleaved: bool,
):
    torch.manual_seed(911 + int(interleaved))
    device = torch.device("cuda")
    dims = Dims(heads=24, content=192, value=256, latent=512, pos=64)
    eps = 1e-6
    scale = (dims.content + dims.pos) ** -0.5
    page_rows = 64
    row_slots = latent_mla.page_row_slots(dims.latent, dims.pos, dims.heads)
    num_blocks = 24
    cache = torch.zeros(
        (num_blocks, 1, page_rows, row_slots),
        device=device,
        dtype=torch.bfloat16,
    )
    up_weight = (
        0.04
        * torch.randn(
            dims.heads * (dims.content + dims.value),
            dims.latent,
            device=device,
            dtype=torch.bfloat16,
        )
    ).contiguous()
    k_norm_w = 1.0 + 0.1 * torch.randn(
        dims.content, device=device, dtype=torch.bfloat16
    )
    k_absorb, v_absorb, w_k_up = latent_mla.absorb(up_weight, k_norm_w, dims)

    # Leading (decode_identity=True) vs interleaved (decode_identity=False) mixed batch:
    # q_lens == 1 with seq_len > 1 must use absorbed _decode_rows while
    # q_lens > 1 uses FlashAttention.
    if not interleaved:
        q_lens = [1, 1, 16]
        seq_lens_list = [130, 75, 144]
    else:
        q_lens = [1, 12, 0, 1, 8]
        seq_lens_list = [130, 80, 0, 95, 8]

    starts = [0]
    for ql in q_lens:
        starts.append(starts[-1] + ql)
    total_q = starts[-1]

    batch = len(seq_lens_list)
    max_pages = 8
    block_table = torch.zeros((batch, max_pages), device=device, dtype=torch.int32)
    cursor = 1
    pages = latent_mla._Pages(cache, dims)
    step_latents, step_kpos, step_slots = [], [], []
    full_latents, full_kpos = [], []
    for b_idx, (ql, sl) in enumerate(zip(q_lens, seq_lens_list)):
        if sl == 0:
            full_latents.append(None)
            full_kpos.append(None)
            continue
        pages_needed = (sl + page_rows - 1) // page_rows
        assigned = torch.arange(
            cursor, cursor + pages_needed, device=device, dtype=torch.int32
        )
        cursor += pages_needed
        block_table[b_idx, :pages_needed] = assigned
        lat = 0.2 * torch.randn(sl, dims.latent, device=device, dtype=torch.bfloat16)
        kp = 0.2 * torch.randn(sl, dims.pos, device=device, dtype=torch.bfloat16)
        full_latents.append(lat)
        full_kpos.append(kp)
        pos_idx = torch.arange(sl, device=device)
        slots = (
            assigned[pos_idx // page_rows].long() * page_rows
            + (pos_idx % page_rows).long()
        )
        # Pre-populate prefix (sl - ql) in cache; pass trailing ql tokens into attend()
        pre = sl - ql
        if pre > 0:
            k_proj_pre = F.linear(lat[:pre], w_k_up)
            latent_mla._store_with_scales(
                pages,
                k_proj_pre,
                lat[:pre],
                kp[:pre],
                slots[:pre],
                dims,
                eps,
                head_stride=dims.content,
            )
        if ql > 0:
            step_latents.append(lat[pre:])
            step_kpos.append(kp[pre:])
            step_slots.append(slots[pre:])

    step_lat = torch.cat(step_latents, dim=0)
    step_kp = torch.cat(step_kpos, dim=0)
    slot_mapping = torch.cat(step_slots, dim=0)
    q_c = 0.2 * torch.randn(
        total_q, dims.heads, dims.content, device=device, dtype=torch.bfloat16
    )
    q_p = 0.2 * torch.randn(
        total_q, dims.heads, dims.pos, device=device, dtype=torch.bfloat16
    )

    groups, cu, dec_reqs, dec_toks = latent_mla.plan_mixed_prefill(
        starts, seq_lens_list, budget=65536, split_single_query=True
    )
    assert len(dec_reqs) == 2
    n_dec = len(dec_reqs)
    dec_id = dec_reqs == list(range(n_dec)) and dec_toks == list(range(n_dec))
    assert dec_id is (not interleaved)
    cu_t = torch.tensor(cu, device=device, dtype=torch.int32)
    plan_fast = latent_mla.PrefillPlan(
        groups=groups,
        cu=cu_t,
        empty_rows=False,
        decode_count=n_dec,
        decode_identity=dec_id,
        decode_batch_rows=(
            None if dec_id else torch.tensor(dec_reqs, device=device, dtype=torch.int32)
        ),
        decode_token_rows=(
            None if dec_id else torch.tensor(dec_toks, device=device, dtype=torch.int32)
        ),
    )
    step_fast = SimpleNamespace(
        block_table=block_table,
        slot_mapping=slot_mapping,
        seq_lens=torch.tensor(seq_lens_list, device=device, dtype=torch.int32),
        pure_decode=False,
        query_start_loc_cpu=torch.tensor(starts, dtype=torch.int32),
        seq_lens_cpu=torch.tensor(seq_lens_list, dtype=torch.int32),
        prefill=plan_fast,
    )
    out_fast = latent_mla.attend(
        step_fast,
        cache.clone(),
        q_c,
        q_p,
        step_lat,
        step_kp,
        up_weight,
        k_norm_w,
        k_absorb,
        v_absorb,
        w_k_up,
        scale,
        eps,
        dims,
    )

    groups_ref, cu_ref = latent_mla.plan_prefill(starts, seq_lens_list, budget=65536)
    plan_ref = latent_mla.PrefillPlan(
        groups=groups_ref,
        cu=torch.tensor(cu_ref, device=device, dtype=torch.int32),
        empty_rows=False,
    )
    step_ref = SimpleNamespace(
        block_table=block_table,
        slot_mapping=slot_mapping,
        seq_lens=torch.tensor(seq_lens_list, device=device, dtype=torch.int32),
        pure_decode=False,
        query_start_loc_cpu=torch.tensor(starts, dtype=torch.int32),
        seq_lens_cpu=torch.tensor(seq_lens_list, dtype=torch.int32),
        prefill=plan_ref,
    )
    out_ref = latent_mla.attend(
        step_ref,
        cache.clone(),
        q_c,
        q_p,
        step_lat,
        step_kp,
        up_weight,
        k_norm_w,
        k_absorb,
        v_absorb,
        w_k_up,
        scale,
        eps,
        dims,
    )
    assert torch.allclose(out_fast, out_ref, atol=2.5e-2, rtol=2e-2)


def test_concept_mla_backend_requires_64_aligned_blocks():
    from vllm.models.sage_ncp.nvidia.concept_mla import (
        NCPConceptMLABackend,
    )
    from vllm.v1.attention.backend import MultipleOf

    sizes = NCPConceptMLABackend.get_supported_kernel_block_sizes()
    assert sizes == [MultipleOf(64)]
    assert NCPConceptMLABackend.supports_block_size(64)
    assert NCPConceptMLABackend.supports_block_size(768)
    assert not NCPConceptMLABackend.supports_block_size(720)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA Triton kernels"
)
@pytest.mark.parametrize("batch", [1, 5, 36])
def test_hopper_planar_mla_decode_matches_expanded(batch: int):
    torch.manual_seed(1200 + batch)
    device = torch.device("cuda")
    dims = Dims(heads=24, content=192, value=256, latent=512, pos=64)
    eps = 1e-6
    scale = (dims.content + dims.pos) ** -0.5
    page_rows = 192
    row_slots = latent_mla.page_row_slots(dims.latent, dims.pos, dims.heads)
    num_blocks = batch * 4 + 4
    cache = torch.zeros(
        (num_blocks, 1, page_rows, row_slots),
        device=device,
        dtype=torch.bfloat16,
    )
    up_weight = (
        0.02
        * torch.randn(
            dims.heads * (dims.content + dims.value),
            dims.latent,
            device=device,
            dtype=torch.bfloat16,
        )
    ).contiguous()
    k_norm_w = 1.0 + 0.1 * torch.randn(
        dims.content, device=device, dtype=torch.bfloat16
    )
    k_absorb, v_absorb, w_k_up = latent_mla.absorb(up_weight, k_norm_w, dims)

    # Mix 64-aligned, <64 tail, and multi-page sequence lengths
    # (plus 0-len padding if batch > 1)
    seq_lens_list = [
        0 if (batch > 1 and i == batch - 1) else (64 + ((i * 131 + 19) % 410))
        for i in range(batch)
    ]
    block_table = torch.zeros((batch, 4), device=device, dtype=torch.int32)
    pages = latent_mla._Pages(cache, dims)
    cursor = 1
    all_lat, all_kp, all_slots = [], [], []
    req_lat, req_kp = [], []
    for b_idx, sl in enumerate(seq_lens_list):
        if sl == 0:
            req_lat.append(None)
            req_kp.append(None)
            continue
        needed = (sl + page_rows - 1) // page_rows
        assigned = torch.arange(
            cursor, cursor + needed, device=device, dtype=torch.int32
        )
        cursor += needed
        block_table[b_idx, :needed] = assigned
        lat = 0.2 * torch.randn(sl, dims.latent, device=device, dtype=torch.bfloat16)
        kp = 0.2 * torch.randn(sl, dims.pos, device=device, dtype=torch.bfloat16)
        req_lat.append(lat)
        req_kp.append(kp)
        pos = torch.arange(sl, device=device)
        slots = assigned[pos // page_rows].long() * page_rows + (pos % page_rows).long()
        all_lat.append(lat)
        all_kp.append(kp)
        all_slots.append(slots)

    cat_lat = torch.cat(all_lat)
    cat_kp = torch.cat(all_kp)
    cat_slots = torch.cat(all_slots)
    latent_mla._store_with_scales(
        pages,
        F.linear(cat_lat, w_k_up),
        cat_lat,
        cat_kp,
        cat_slots,
        dims,
        eps,
        head_stride=dims.content,
    )

    q_c = 0.2 * torch.randn(
        batch, dims.heads, dims.content, device=device, dtype=torch.bfloat16
    )
    q_p = 0.2 * torch.randn(
        batch, dims.heads, dims.pos, device=device, dtype=torch.bfloat16
    )
    step = SimpleNamespace(
        block_table=block_table,
        seq_lens=torch.tensor(seq_lens_list, device=device, dtype=torch.int32),
    )
    actual = torch.full(
        (batch, dims.heads * dims.value),
        -7.0,
        device=device,
        dtype=torch.bfloat16,
    )
    latent_mla._decode(pages, step, q_c, q_p, k_absorb, v_absorb, scale, dims, actual)

    refs = []
    for b_idx, sl in enumerate(seq_lens_list):
        if sl == 0:
            refs.append(
                torch.zeros(
                    dims.heads * dims.value,
                    device=device,
                    dtype=torch.bfloat16,
                )
            )
            continue
        exp_kv = F.linear(req_lat[b_idx], up_weight).view(
            sl, dims.heads, dims.content + dims.value
        )
        kc = F.rms_norm(exp_kv[:, :, : dims.content], (dims.content,), k_norm_w, eps)
        val = exp_kv[:, :, dims.content :]
        kp_b = req_kp[b_idx].unsqueeze(1).expand(-1, dims.heads, -1)
        scores = (
            torch.einsum("hd,shd->hs", q_c[b_idx].float(), kc.float())
            + torch.einsum("hp,shp->hs", q_p[b_idx].float(), kp_b.float())
        ) * scale
        probs = torch.softmax(scores, dim=-1)
        out_b = torch.einsum("hs,shv->hv", probs, val.float()).reshape(-1)
        refs.append(out_b.to(torch.bfloat16))
    expected = torch.stack(refs, dim=0)
    assert torch.allclose(actual, expected, atol=2.5e-2, rtol=2e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA Triton kernels"
)
@pytest.mark.parametrize("rows", [1, 8, 32, 64])
def test_hopper_linear_and_gdn_micro_fusions_match_reference(rows: int):
    from vllm.models.sage_ncp.nvidia.ops.linear_kernels import (
        bmm_linear,
        fc1_swiglu,
        gated_rmsnorm_inplace,
        grouped_gdn_in_proj,
    )

    torch.manual_seed(1400 + rows)
    device = torch.device("cuda")

    # 1) fc1_swiglu
    x = 0.2 * torch.randn(rows, 4096, device=device, dtype=torch.bfloat16)
    w_fc1 = 0.02 * torch.randn(24576, 4096, device=device, dtype=torch.bfloat16)
    actual_fc1 = fc1_swiglu(x, w_fc1)
    proj = F.linear(x, w_fc1)
    g, u = proj[:, :12288].float(), proj[:, 12288:].float()
    ref_fc1 = (F.silu(g) * u).to(torch.bfloat16)
    assert torch.allclose(actual_fc1, ref_fc1, atol=1e-2, rtol=1e-2)

    # 2) bmm_linear
    w_fc2 = 0.02 * torch.randn(4096, 12288, device=device, dtype=torch.bfloat16)
    w_bmm_t = w_fc2.reshape(4, 1024, 12288).transpose(1, 2)
    actual_fc2 = bmm_linear(actual_fc1, w_fc2, w_bmm_t, 4, 256)
    ref_fc2 = F.linear(actual_fc1, w_fc2)
    assert torch.allclose(actual_fc2, ref_fc2, atol=1e-2, rtol=1e-2)

    # 3) grouped_gdn_in_proj (eager + CUDA Graph capture for 32 <= rows <= 64)
    streams = 0.2 * torch.randn(3, rows, 4096, device=device, dtype=torch.bfloat16)
    w_gdn = 0.02 * torch.randn(12352, 4096, device=device, dtype=torch.bfloat16)
    ref_gdn = torch.cat(
        (
            F.linear(streams[0], w_gdn[:6208]),
            F.linear(streams[1], w_gdn[6208:8256]),
            F.linear(streams[2], w_gdn[8256:]),
        ),
        dim=-1,
    )
    out_gdn = grouped_gdn_in_proj(streams, w_gdn, 6208, 8256, 12352)
    if out_gdn is not None:
        assert torch.allclose(out_gdn, ref_gdn, atol=1e-2, rtol=1e-2)
        if rows >= 32:
            # Exercise CUDA Graph TMA path
            g_cuda = torch.cuda.CUDAGraph()
            holder = {}
            grouped_gdn_in_proj(streams, w_gdn, 6208, 8256, 12352)
            torch.accelerator.synchronize()
            with torch.cuda.graph(g_cuda):
                holder["out"] = grouped_gdn_in_proj(streams, w_gdn, 6208, 8256, 12352)
            g_cuda.replay()
            torch.accelerator.synchronize()
            assert torch.allclose(holder["out"], ref_gdn, atol=1e-2, rtol=1e-2)

    # 4) gated_rmsnorm_inplace
    core = 0.5 * torch.randn(rows, 4096, device=device, dtype=torch.bfloat16)
    gate = 0.5 * torch.randn(rows, 4096, device=device, dtype=torch.bfloat16)
    nw = 1.0 + 0.1 * torch.randn(128, device=device, dtype=torch.bfloat16)
    core_ref = core.view(rows, 32, 128).float()
    rstd = torch.rsqrt(core_ref.square().mean(dim=-1, keepdim=True) + 1e-6)
    y_ref = (
        ((core_ref * rstd * nw.float()) * F.silu(gate.view(rows, 32, 128).float()))
        .reshape(rows, 4096)
        .to(torch.bfloat16)
    )
    ok = gated_rmsnorm_inplace(core, gate, nw, 1e-6, 128)
    assert ok
    assert torch.allclose(core, y_ref, atol=1e-2, rtol=1e-2)


def test_concept_clock_disables_internal_prefill_checkpoints():
    text_gdn = object.__new__(NCPGatedDeltaNet)
    text_gdn.concept_clock = False
    text_gdn._checkpoint_alignment = 64
    text_gdn.requires_grid_checkpoint_alignment = False

    concept_gdn = object.__new__(NCPGatedDeltaNet)
    concept_gdn.concept_clock = True
    concept_gdn._checkpoint_alignment = 64
    concept_gdn.requires_grid_checkpoint_alignment = False

    store = object.__new__(NCPConceptStore)

    assert text_gdn.get_cache_checkpoint_alignment() == 64
    assert concept_gdn.get_cache_checkpoint_alignment() is None
    assert store.get_cache_checkpoint_alignment() is None

    text_only_cfg = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True),
        compilation_config=SimpleNamespace(
            static_forward_context={"encoder.0": text_gdn}
        ),
    )
    assert get_mamba_prefill_checkpoint_alignment(text_only_cfg) == 64

    for layers in (
        {"encoder.0": text_gdn, "predictor.0": concept_gdn},
        {"encoder.0": text_gdn, "concept_store.0": store},
    ):
        fake_cfg = SimpleNamespace(
            cache_config=SimpleNamespace(enable_prefix_caching=True),
            compilation_config=SimpleNamespace(static_forward_context=layers),
        )
        assert get_mamba_prefill_checkpoint_alignment(fake_cfg) is None


def test_concept_gdn_builder_align_mode_invariants():
    common = SimpleNamespace(
        num_reqs=1,
        num_actual_tokens=4,
        query_start_loc_cpu=torch.tensor([0, 4], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([4], dtype=torch.int32),
        is_prefilling=torch.tensor([True]),
        block_table_tensor=torch.zeros((1, 1), dtype=torch.int32),
    )

    def _make_builder(checkpoint_alignment: int | None, indices: torch.Tensor | None):
        builder = object.__new__(NCPConceptGDNMetadataBuilder)
        builder.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(concept_stride=4),
            cache_config=SimpleNamespace(enable_prefix_caching=True),
        )
        builder.kv_cache_spec = MambaSpec(
            shapes=((4, 4),),
            dtypes=(torch.bfloat16,),
            block_size=1408,
        )
        builder.checkpoint_alignment = checkpoint_alignment
        builder.mamba_aligned_state_indices = indices
        builder._capturing = False
        builder._layers = []
        return builder

    bad_ckpt = _make_builder(
        checkpoint_alignment=1408,
        indices=torch.zeros((1, 1), dtype=torch.int32),
    )
    with pytest.raises(ValueError, match="internal prefill checkpoints"):
        bad_ckpt.build(0, common)

    missing_indices = _make_builder(checkpoint_alignment=None, indices=None)
    with pytest.raises(RuntimeError, match="mamba_aligned_state_indices"):
        missing_indices.build(0, common)


def test_ncp_vl_config_construction_and_validation():
    default_cfg = SageNCPVLConfig()
    assert default_cfg.model_type == "sage_ncp_vl"
    assert default_cfg.concept_stride == 4
    assert default_cfg.get_text_config() is default_cfg.text_config
    assert default_cfg.vision_config.deepstack_visual_indexes == []
    assert isinstance(default_cfg.to_diff_dict(), dict)

    cfg = SageNCPVLConfig(
        text_config={"hidden_size": 4096, "shift_tokens": 3},
        vision_config={
            "hidden_size": 1152,
            "out_hidden_size": 4096,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "deepstack_visual_indexes": None,
        },
        projector_config={
            "vision_hidden_size": 1152,
            "text_hidden_size": 4096,
            "spatial_merge_size": 2,
            "deepstack_visual_indexes": [],
        },
        image_token_id=248056,
        video_token_id=248057,
    )
    assert cfg.vision_config.deepstack_visual_indexes == []
    assert cfg.concept_stride == 4

    with pytest.raises(ValueError, match="deepstack_visual_indexes"):
        SageNCPVLConfig(
            text_config={"hidden_size": 4096, "shift_tokens": 3},
            vision_config={
                "out_hidden_size": 4096,
                "deepstack_visual_indexes": [8, 16, 24],
            },
        )

    with pytest.raises(ValueError, match="out_hidden_size"):
        SageNCPVLConfig(
            text_config={"hidden_size": 4096, "shift_tokens": 3},
            vision_config={"out_hidden_size": 2048, "deepstack_visual_indexes": []},
        )

    with pytest.raises(ValueError, match="projector_config"):
        SageNCPVLConfig(
            text_config={"hidden_size": 4096, "shift_tokens": 3},
            vision_config={
                "hidden_size": 1152,
                "out_hidden_size": 4096,
                "deepstack_visual_indexes": [],
            },
            projector_config={"vision_hidden_size": 512, "text_hidden_size": 4096},
        )

    with pytest.raises(ValueError, match="invalid image_token_id"):
        SageNCPVLConfig(
            text_config={"hidden_size": 4096, "shift_tokens": 3, "eos_token_id": 10},
            vision_config={"out_hidden_size": 4096, "deepstack_visual_indexes": []},
            image_token_id=10,
        )


def test_route1_geometry_and_preprocessing():
    # Native 1:1 when width * height <= max_pixels
    sw, sh, pw, ph, grid = compute_route1_geometry(50, 40, max_pixels=4096)
    assert (sw, sh, pw, ph, grid) == (50, 40, 64, 64, [1, 4, 4])

    # Proportional downscale when exceeding max_pixels
    sw, sh, pw, ph, grid = compute_route1_geometry(200, 100, max_pixels=5000)
    assert (sw, sh) == (100, 50)
    assert (pw, ph) == (128, 64)
    assert grid == [1, 4, 8]

    with pytest.raises(ValueError, match="aspect ratio"):
        compute_route1_geometry(5000, 10, max_pixels=1000000, max_aspect_ratio=200.0)

    proc = SimpleNamespace(
        patch_size=16,
        merge_size=2,
        temporal_patch_size=2,
        rescale_factor=1.0 / 255.0,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
        size={"longest_edge": 16_777_216},
    )
    img = Image.fromarray(np.full((40, 50, 3), 255, dtype=np.uint8), mode="RGB")
    img_out = preprocess_route1_images([img], proc, route1_cfg=Route1ImagePrepConfig())
    assert img_out["image_grid_thw"].tolist() == [[1, 4, 4]]
    assert img_out["pixel_values"].shape == (16, 3 * 2 * 16 * 16)
    # Bottom-right patch lies entirely in the padded region (-1/255 normalized).
    expected_pad = (-1.0 / 255.0 - 0.5) / 0.5
    assert torch.allclose(
        img_out["pixel_values"][-1],
        torch.full_like(img_out["pixel_values"][-1], expected_pad),
        atol=1e-5,
    )
    # Top-left patch lies entirely in the white content region (+1.0).
    assert torch.allclose(
        img_out["pixel_values"][0],
        torch.ones_like(img_out["pixel_values"][0]),
        atol=1e-5,
    )

    # Odd-frame video clip duplicates the final frame to fill the temporal pair.
    frames = [np.full((40, 50, 3), val, dtype=np.uint8) for val in (0, 128, 255)]
    vid_out = preprocess_route1_videos(
        [frames], proc, route1_cfg=Route1VideoPrepConfig()
    )
    assert vid_out["video_grid_thw"].tolist() == [[2, 4, 4]]
    assert vid_out["pixel_values_videos"].shape == (32, 3 * 2 * 16 * 16)
    # In temporal group 1 (frame 2 duplicated), both temporal halves match.
    second_group_patch0 = vid_out["pixel_values_videos"][16].view(3, 2, 16, 16)
    assert torch.allclose(second_group_patch0[:, 0], second_group_patch0[:, 1])

    # Device-side normalization path matches CPU float32 normalization exactly.
    with set_current_vllm_config(VllmConfig()):
        norm_op = FusedMMInputNorm(
            image_mean=proc.image_mean,
            image_std=proc.image_std,
            rescale_factor=proc.rescale_factor,
        )
    img_raw = preprocess_route1_images(
        [img], proc, route1_cfg=Route1ImagePrepConfig(), device_do_normalize=True
    )
    assert img_raw["pixel_values"].dtype == torch.int16
    img_dev_norm = norm_op.forward_native(img_raw["pixel_values"], torch.float32)
    assert torch.allclose(img_dev_norm, img_out["pixel_values"], atol=1e-6)

    vid_raw = preprocess_route1_videos(
        [frames],
        proc,
        route1_cfg=Route1VideoPrepConfig(),
        device_do_normalize=True,
    )
    assert vid_raw["pixel_values_videos"].dtype == torch.int16
    vid_dev_norm = norm_op.forward_native(vid_raw["pixel_values_videos"], torch.float32)
    assert torch.allclose(vid_dev_norm, vid_out["pixel_values_videos"], atol=1e-6)


def test_route1_config_loading_from_directory():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        proc = SimpleNamespace()
        assert get_route1_image_config(proc, tmp) is None
        assert get_route1_video_config(proc, tmp) is None

        (root / "preprocessor_config.json").write_text(
            json.dumps(
                {
                    "ncp_vl_image_prep": {
                        "mode": "right_bottom_pad",
                        "max_pixels": 1048576,
                    }
                }
            )
        )
        (root / "video_preprocessor_config.json").write_text(
            json.dumps(
                {
                    "ncp_vl_video_prep": {
                        "mode": "right_bottom_pad",
                        "total_max_pixels": 4194304,
                        "per_frame_max_pixels": 524288,
                    }
                }
            )
        )
        img_cfg = get_route1_image_config(proc, tmp)
        vid_cfg = get_route1_video_config(proc, tmp)
        assert img_cfg is not None and img_cfg.max_pixels == 1048576
        assert vid_cfg is not None and vid_cfg.frame_budget(16) == 262144
        assert vid_cfg.frame_budget(2) == 524288


def test_vl_placeholder_replacement_and_weight_routing():
    expanded = _replace_single_token_placeholders(
        [1, 100, 2, 100, 3], 100, [[100, 100], [100, 100, 100]]
    )
    assert expanded == [1, 100, 100, 2, 100, 100, 100, 3]

    with pytest.raises(ValueError, match="expected 2"):
        _replace_single_token_placeholders([1, 100, 2], 100, [[100], [100]])

    seen_text: list[str] = []
    seen_visual: list[str] = []

    class _FakeLM:
        def load_weights(self, weights):
            for name, _ in weights:
                seen_text.append(name)
            return {"embed_tokens.weight", "lm_head.weight"}

    class _FakeVisual:
        def load_weights(self, weights):
            for name, _ in weights:
                seen_visual.append(name)
            return {"patch_embed.proj.weight", "merger.linear_fc1.weight"}

    wrapper = object.__new__(SageNCPVLForConditionalGeneration)
    wrapper.language_model = _FakeLM()
    wrapper.visual = _FakeVisual()
    loaded = wrapper.load_weights(
        [
            ("model.visual.patch_embed.proj.weight", torch.zeros(1)),
            ("visual.merger.linear_fc1.weight", torch.zeros(1)),
            ("model.language_model.embed_tokens.weight", torch.zeros(1)),
            ("lm_head.weight", torch.zeros(1)),
        ]
    )
    assert seen_visual == ["patch_embed.proj.weight", "merger.linear_fc1.weight"]
    assert seen_text == ["model.embed_tokens.weight", "lm_head.weight"]
    assert loaded == {
        "language_model.embed_tokens.weight",
        "language_model.lm_head.weight",
        "visual.patch_embed.proj.weight",
        "visual.merger.linear_fc1.weight",
    }


def test_yarn_rope_parameter_standardization():
    yarn = {
        "rope_type": "yarn",
        "rope_theta": 10_000_000.0,
        "original_max_position_embeddings": 8192,
        "factor": 4.0,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "truncate": True,
        "mscale": 1.0,
        "mscale_all_dim": 0.0,
        "partial_rotary_factor": 0.25,
        "attention_factor": 1.0 + 0.1 * math.log(4.0),
    }
    vl_cfg = SageNCPVLConfig(
        text_config={
            "shift_tokens": 3,
            "max_position_embeddings": 32768,
            "rope_parameters": dict(yarn),
        },
        vision_config={"out_hidden_size": 4096, "deepstack_visual_indexes": []},
    )
    text_cfg = vl_cfg.get_text_config()
    patch_rope_parameters(text_cfg)

    assert text_cfg.original_max_position_embeddings == 8192
    assert text_cfg.rope_parameters["original_max_position_embeddings"] == 8192
    assert text_cfg.mla_rope_parameters["original_max_position_embeddings"] == 8192
    assert text_cfg.mla_rope_parameters["partial_rotary_factor"] == 1.0
    assert math.isclose(
        text_cfg.mla_rope_parameters["attention_factor"],
        1.0 + 0.1 * math.log(4.0),
        rel_tol=1e-12,
    )

    with set_current_vllm_config(VllmConfig()):
        rotary = get_rope(
            head_size=text_cfg.qk_pos_emb_head_dim,
            max_position=text_cfg.max_position_embeddings,
            is_neox_style=False,
            rope_parameters=text_cfg.mla_rope_parameters,
        )
    assert math.isclose(rotary.mscale, 1.0 + 0.1 * math.log(4.0), rel_tol=1e-12)

    plain_cfg = SageNCPConfig(shift_tokens=3, max_position_embeddings=8192)
    assert not hasattr(plain_cfg, "original_max_position_embeddings")
    assert plain_cfg.rope_parameters["rope_theta"] == 10_000_000.0
    assert plain_cfg.mla_rope_parameters["rope_theta"] == 10_000_000.0
    assert plain_cfg.mla_rope_parameters["partial_rotary_factor"] == 1.0
    patch_rope_parameters(plain_cfg)
    assert plain_cfg.rope_parameters["rope_theta"] == 10_000_000.0

    custom_base_cfg = SageNCPConfig(
        shift_tokens=3, max_position_embeddings=8192, rotary_base=500_000.0
    )
    assert custom_base_cfg.rope_parameters["rope_theta"] == 500_000.0
    assert custom_base_cfg.mla_rope_parameters["rope_theta"] == 500_000.0
    patch_rope_parameters(custom_base_cfg)
    assert custom_base_cfg.rope_parameters["rope_theta"] == 500_000.0

    explicit_theta_cfg = SageNCPConfig(
        shift_tokens=3, max_position_embeddings=8192, rope_theta=250_000.0
    )
    assert explicit_theta_cfg.rotary_base == 250_000.0
    assert explicit_theta_cfg.rope_parameters["rope_theta"] == 250_000.0
    assert explicit_theta_cfg.mla_rope_parameters["rope_theta"] == 250_000.0

    sage_cfg = SageNCPConfig(shift_tokens=3, max_position_embeddings=8192)
    assert sage_cfg.model_type == "sage_ncp"
    assert sage_cfg.architectures == ["SageNCPForCausalLM"]
    assert sage_cfg.rope_parameters["rope_theta"] == 10_000_000.0
    assert sage_cfg.mla_rope_parameters["rope_theta"] == 10_000_000.0
