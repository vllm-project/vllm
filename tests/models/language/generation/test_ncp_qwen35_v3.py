# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for NCP Qwen3.5 v3 clock arithmetic, state masking, and kernels.

Purpose and Design
------------------
Verifies invariants whose failure produces silent numerical corruption rather
than runtime exceptions:
- Concept clock index mapping and pre-first-chunk masking.
- Single-phase batch validation and rejection of mixed-phase decode steps.
- Page-addressed ``ConceptState`` zero-masking for positions before the first
  closed chunk and for padded rows.
- ``plan_prefill`` FlashAttention cumulative length rebasing and ``uncached``
  cold-group detection.
- ``advance`` float32 chunk accumulation, NaN-safe phase-0 overwrite, and
  slot-selective updates.
- ``PackedConceptHeads.fold_absorbed`` numerical equivalence and fused Triton
  ``mix_norm_scale_add``, ``norm_add_norm``, and ``concept_fusion`` accuracy.
"""

import tempfile
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    ensure_model_parallel_initialized,
    init_distributed_environment,
)

from vllm.models.ncp_qwen35_v3.common.clock import (
    closes,
    concept_index,
    starts,
)
from vllm.models.ncp_qwen35_v3.common.concept_state import (
    ConceptState,
    StepRows,
)
from vllm.models.ncp_qwen35_v3.common.config import NCPQwen35V3Config
from vllm.models.ncp_qwen35_v3.common.heads import PackedConceptHeads
from vllm.models.ncp_qwen35_v3.nvidia.latent_mla import plan_prefill
from vllm.models.ncp_qwen35_v3.nvidia.ops.chunk_kernels import advance
from vllm.models.ncp_qwen35_v3.nvidia.ops.route_kernels import (
    concept_fusion,
    mix_norm_scale_add,
    norm_add_norm,
    source_scales,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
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
        ("four cold that fit", [0, 1024, 2048, 3072, 4096], [1024] * 4, 32768, 1, [True]),
        ("four cached split", [0, 1024, 2048, 3072, 4096], [4096] * 4, 8192, 2, [False, False]),
        ("request with no rows", [0, 8, 8, 16], [8, 12, 16], 32768, 2, [True, False]),
        ("request with no context", [0, 8, 16, 24], [8, 0, 16], 32768, 2, [True, False]),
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
    config = NCPQwen35V3Config(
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
            expected = torch.einsum(
                "bck,ckd->bcd", logits, heads.codebooks
            ).reshape(7, 64)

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
        torch.randn(
            requests, sources, hidden, dtype=torch.bfloat16, device=device
        )
        for _ in range(stride)
    ]
    for index, step in enumerate(steps):
        advance(sums, step, index == 0, pooled, stride, slots)
        upto = torch.stack(steps[: index + 1]).to(torch.float32).sum(0)
        assert not torch.isnan(sums).any(), index
        assert torch.allclose(sums, upto, atol=1e-3), index
        assert torch.allclose(
            pooled.to(torch.float32), upto / stride, atol=1e-2
        ), index


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA Triton kernels"
)
def test_a_step_touches_only_the_slots_it_carries():
    stride, requests, sources, hidden = 4, 4, 2, 8
    device = torch.device("cuda")
    sums = torch.zeros(
        (requests, sources, hidden), dtype=torch.float32, device=device
    )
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
        NCPQwen35V3Config(shift_tokens=STRIDE - 1).save_pretrained(tmpdir)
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
    kv_spec = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=16,
        dtype=torch.bfloat16,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=256,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer"], kv_spec)],
    )
    register_all_kvcache_specs(vllm_config)
    return Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=block_size,
        log_stats=False,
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
        req_id: req.num_computed_tokens
        for req_id, req in scheduler.requests.items()
    }
    sched_out = scheduler.schedule()
    # Every scheduled 1-token step must share a single concept-clock phase.
    single_tok_computed = []
    new_computed = {r.req_id: r.num_computed_tokens for r in sched_out.scheduled_new_reqs}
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
        if req.num_computed_tokens + sched_out.num_scheduled_tokens[req_id] >= req.num_prompt_tokens:
            sampled.append([11])
        else:
            sampled.append([])
    model_out = ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index={rid: idx for idx, rid in enumerate(req_ids)},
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
        assert scheduler._concept_aligned_split(req_mid, tiny_budget, computed=64) == 0
    assert scheduler._concept_aligned_split(req_mid, 7, computed=64) == 4

    # 2. Trailing < stride prompt tail (L = 67, whole = 64, remaining = 3) must not
    # be split or clipped to 1 when token_budget < 3.
    req_tail = _make_req("tail", [4] * 67, block_size=64)
    assert scheduler._concept_aligned_split(req_tail, 1, computed=64) == 0
    assert scheduler._concept_aligned_split(req_tail, 2, computed=64) == 0
    assert scheduler._concept_aligned_split(req_tail, 3, computed=64) == 3

    # 3. Preempted & resumed request (prompt = 5, total tokens = 15) aligns whole
    # re-prefill chunks up to 12, schedules the 3-token tail intact, and returns 1
    # during subsequent sync and async decode.
    req_resumed = _make_req("resumed", [8] * 5, block_size=64)
    for tok in range(10):
        req_resumed.append_output_token_ids(100 + tok)
    assert req_resumed.num_prompt_tokens == 5
    assert req_resumed.num_tokens == 15
    assert scheduler._concept_aligned_split(req_resumed, 15, computed=0) == 12
    assert scheduler._concept_aligned_split(req_resumed, 2, computed=12) == 0
    assert scheduler._concept_aligned_split(req_resumed, 3, computed=12) == 3

    # Async decode right after 15-token re-prefill (num_tokens=15, placeholders=1, computed=15).
    req_resumed.num_computed_tokens = 15
    req_resumed.num_output_placeholders = 1
    assert scheduler._concept_aligned_split(req_resumed, 1) == 1

    # Sync decode after token 16 is appended (num_tokens=16, placeholders=0, computed=15).
    req_resumed.num_output_placeholders = 0
    req_resumed.append_output_token_ids(200)
    assert req_resumed.num_tokens == 16
    assert scheduler._concept_aligned_split(req_resumed, 1) == 1
