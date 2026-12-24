# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import inspect
from functools import partial
from types import SimpleNamespace

import pytest
import torch

import vllm.model_executor.layers.sparse_attn_indexer as sparse_indexer
import vllm.models.deepseek_v32.attention as deepseek_attention
from vllm.config import CUDAGraphMode
from vllm.model_executor.layers.attention.mla_attention import (
    MLAAttention,
)
from vllm.models.deepseek_v32 import attention as deepseek_v32_attention
from vllm.models.deepseek_v32.attention import DeepseekV32Attention
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadata,
    DeepseekV32IndexerPrefillChunkMetadata,
    DeepseekV32IndexerPrefillMetadata,
)
from vllm.v1.attention.backends.mla.sparse_utils import SparseMLAPrefillRoute

INDEXER_LAYER = "model.layers.0.self_attn.indexer.k_cache"
MLA_LAYER = "model.layers.0.self_attn.attn"


def test_sparse_attention_refreshes_batch_state_inside_eager_segment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata = SimpleNamespace(num_actual_tokens=1)

    class BatchStateRefreshed(Exception):
        pass

    def refresh_batch_state(attn_metadata):
        assert attn_metadata is metadata
        raise BatchStateRefreshed

    layer = SimpleNamespace(
        indexer=None,
        skip_topk=True,
        layer_name=MLA_LAYER,
        impl=SimpleNamespace(
            prepare_for_batch=refresh_batch_state,
            record_logical_topk_ready=lambda: None,
        ),
    )
    monkeypatch.setattr(
        deepseek_attention,
        "get_attention_context",
        lambda layer_name: (metadata, None, torch.empty(1), None),
    )

    with pytest.raises(BatchStateRefreshed):
        DeepseekV32Attention._sparse_indexer_and_attn(
            layer,
            torch.empty(1, dtype=torch.long),
            torch.empty(1, 1),
            torch.empty(1, 1, 1),
            torch.empty(1, 1, 1),
            None,
            None,
            None,
            None,
            None,
            torch.empty(1, 1, 1),
            torch.empty(1, 1, 1),
            torch.empty(1, 1),
            MLA_LAYER,
        )


def make_indexer_metadata(
    *,
    num_decodes: int = 0,
    num_decode_tokens: int = 0,
    num_prefills: int = 1,
    num_prefill_tokens: int = 1,
    slot_mapping: torch.Tensor | None = None,
) -> DeepseekV32IndexerMetadata:
    if slot_mapping is None:
        slot_mapping = torch.zeros(num_prefill_tokens, dtype=torch.long)
    prefill = None
    if num_prefills:
        # Dispatch tests need scoring work; empty chunks would skip workspace
        # setup before reaching the scoring sentinel.
        chunk = DeepseekV32IndexerPrefillChunkMetadata(
            block_table=torch.zeros(num_prefills, 1, dtype=torch.int32),
            cu_seqlen_ks=torch.zeros(num_prefill_tokens, dtype=torch.int32),
            cu_seqlen_ke=torch.ones(num_prefill_tokens, dtype=torch.int32),
            cu_seq_lens=torch.arange(num_prefills + 1, dtype=torch.int32),
            token_to_seq=torch.arange(num_prefill_tokens, dtype=torch.int32)
            * num_prefills
            // num_prefill_tokens,
            total_seq_lens=num_prefills,
            max_seqlen_k=1,
            token_start=num_decode_tokens,
            token_end=num_decode_tokens + num_prefill_tokens,
            num_reqs=num_prefills,
        )
        prefill = DeepseekV32IndexerPrefillMetadata(chunks=[chunk])
    return DeepseekV32IndexerMetadata(
        seq_lens=torch.empty(0, dtype=torch.int32),
        max_seq_len=2048,
        slot_mapping=slot_mapping,
        num_decodes=num_decodes,
        num_decode_tokens=num_decode_tokens,
        num_prefills=num_prefills,
        num_prefill_tokens=num_prefill_tokens,
        prefill=prefill,
    )


def make_mla_metadata(
    *,
    route: SparseMLAPrefillRoute = SparseMLAPrefillRoute.DENSE_MHA,
    num_decode_tokens: int = 0,
):
    return SimpleNamespace(
        num_decode_tokens=num_decode_tokens,
        prefill=SimpleNamespace(route=route),
        shardq=None,
    )


@pytest.mark.parametrize(
    "batch_kind",
    [
        "short",
        "threshold_mismatch",
        "force_mqa",
        "mla_decode",
        "capture",
        "full",
    ],
)
def test_short_prefill_updates_k_cache_before_scoring_decision(
    monkeypatch: pytest.MonkeyPatch,
    batch_kind: str,
):
    slot_mapping = torch.tensor([63, 64, 127, 128, -1])
    mla_num_decode_tokens = 1 if batch_kind == "mla_decode" else 0
    runtime_mode = (
        CUDAGraphMode.FULL if batch_kind == "full" else CUDAGraphMode.PIECEWISE
    )
    should_skip = batch_kind in ("short", "threshold_mismatch")
    num_decodes = int(batch_kind == "threshold_mismatch")
    num_decode_tokens = 3 if batch_kind == "threshold_mismatch" else 0
    num_prefills = 0 if batch_kind == "threshold_mismatch" else 2
    num_prefill_tokens = 0 if batch_kind == "threshold_mismatch" else 5
    if batch_kind == "threshold_mismatch":
        # With MTP=3 the indexer threshold is four. A main MLA backend whose
        # threshold is one (for example FlashMLA under DCP) still routes this
        # three-token extend through dense prefill attention.
        slot_mapping = slot_mapping[:3]
    indexer_metadata = make_indexer_metadata(
        num_decodes=num_decodes,
        num_decode_tokens=num_decode_tokens,
        num_prefills=num_prefills,
        num_prefill_tokens=num_prefill_tokens,
        slot_mapping=slot_mapping,
    )
    if indexer_metadata.num_decodes:
        indexer_metadata.decode = object()
    mla_metadata = make_mla_metadata(
        route=(
            SparseMLAPrefillRoute.SPARSE_MQA
            if batch_kind == "force_mqa"
            else SparseMLAPrefillRoute.DENSE_MHA
        ),
        num_decode_tokens=mla_num_decode_tokens,
    )

    observed: dict[str, object] = {}

    monkeypatch.setattr(
        sparse_indexer,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={
                INDEXER_LAYER: indexer_metadata,
                MLA_LAYER: mla_metadata,
            },
            cudagraph_runtime_mode=runtime_mode,
        ),
    )
    monkeypatch.setattr(
        sparse_indexer.current_platform, "fp8_dtype", lambda: torch.float16
    )
    monkeypatch.setattr(
        torch.cuda,
        "is_current_stream_capturing",
        lambda: batch_kind == "capture",
    )

    def record_cache_update(k, kv_cache, slots, block_size, scale_fmt):
        observed.update(k=k.clone(), slots=slots)

    monkeypatch.setattr(
        sparse_indexer.ops, "indexer_k_quant_and_cache", record_cache_update
    )

    class ScoringReached(Exception):
        pass

    def scoring_trigger():
        if should_skip:
            pytest.fail("short dense-MHA prefill must not enter indexer scoring")
        raise ScoringReached

    def scoring_decode(*args):
        raise ScoringReached

    monkeypatch.setattr(sparse_indexer, "current_workspace_manager", scoring_trigger)
    monkeypatch.setattr(
        sparse_indexer,
        "kv_cache_as_quant_view",
        scoring_decode,
    )

    hidden_states = torch.full((7, 1), float("inf"))
    k = torch.arange(28, dtype=torch.float32).reshape(7, 4)
    topk_indices = torch.full((7, 2048), 17, dtype=torch.int32)

    def run_indexer():
        assert DeepseekV32Attention.supports_dense_mha_prefill
        return sparse_indexer.sparse_attn_indexer(
            hidden_states,
            INDEXER_LAYER,
            torch.empty(1),
            torch.full((7, 1), float("inf")),
            None,
            k,
            torch.full((7, 1), float("inf")),
            128,
            "ue8m0",
            2048,
            4,
            4096,
            4096,
            topk_indices,
            False,
            False,
            False,
            MLA_LAYER,
        )

    if should_skip:
        assert run_indexer() is topk_indices
        assert torch.all(topk_indices == 17)
    else:
        with pytest.raises(ScoringReached):
            run_indexer()
        assert torch.all(topk_indices == -1)

    # K cache is always updated before the scoring decision.
    torch.testing.assert_close(observed["k"], k[: slot_mapping.numel()])
    assert observed["slots"] is slot_mapping


@pytest.mark.parametrize(
    "batch_kind",
    [
        "short",
        "mixed",
        "masked_mha",
        "force_mqa",
        "capture",
        "full",
        "disabled",
        "dummy",
    ],
)
def test_rocm_short_prefill_skips_indexer_q_and_scoring(
    monkeypatch: pytest.MonkeyPatch,
    batch_kind: str,
) -> None:
    from vllm.models.deepseek_v32.amd import rocm

    num_tokens, num_heads, nope_dim, rope_dim = 3, 2, 4, 2
    should_skip = batch_kind == "short"
    mla_metadata = make_mla_metadata(
        route={
            "masked_mha": SparseMLAPrefillRoute.MASKED_MHA,
            "force_mqa": SparseMLAPrefillRoute.SPARSE_MQA,
        }.get(batch_kind, SparseMLAPrefillRoute.DENSE_MHA),
        num_decode_tokens=int(batch_kind == "mixed"),
    )
    mla_metadata.num_actual_tokens = num_tokens
    indexer_slot = torch.ones(num_tokens, dtype=torch.long)
    runtime_mode = CUDAGraphMode.FULL if batch_kind == "full" else CUDAGraphMode.NONE
    monkeypatch.setattr(
        rocm,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={MLA_LAYER: None if batch_kind == "dummy" else mla_metadata},
            slot_mapping={
                MLA_LAYER: torch.zeros(num_tokens, dtype=torch.long),
                INDEXER_LAYER: indexer_slot,
            },
            cudagraph_runtime_mode=runtime_mode,
        ),
    )
    monkeypatch.setattr(
        torch.cuda,
        "is_current_stream_capturing",
        lambda: batch_kind == "capture",
    )

    observed: dict[str, dict] = {}

    def record(name, fn, result):
        signature = inspect.signature(fn)

        def wrapper(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            observed[name] = bound.arguments
            return result(bound.arguments)

        return wrapper

    monkeypatch.setattr(
        rocm,
        "fused_norm_rope",
        record("norm_rope", rocm.fused_norm_rope, lambda a: a["q_c"]),
    )
    monkeypatch.setattr(
        rocm,
        "fused_q",
        record(
            "fused_q", rocm.fused_q, lambda a: (None, None, torch.zeros_like(a["q_pe"]))
        ),
    )

    calls: list[str] = []

    def call(name, result=None):
        def fn(*args):
            calls.append(name)
            return result

        return fn

    k_cache = torch.empty(1)
    layer = SimpleNamespace(
        layer_name=MLA_LAYER,
        indexer=SimpleNamespace(
            k_norm=SimpleNamespace(weight=None, bias=None, eps=1e-6),
            k_cache=SimpleNamespace(
                kv_cache=k_cache, uses_shuffled_layout=False, prefix=INDEXER_LAYER
            ),
            softmax_scale=1.0,
            n_head=2,
            head_dim=4,
            wq_b=call("wq_b", (torch.zeros(num_tokens, 8),)),
        ),
        skip_topk=False,
        use_pcp=False,
        _dense_mha_metadata_layer_name="" if batch_kind == "disabled" else MLA_LAYER,
        _use_sparse_mha=partial(MLAAttention._use_sparse_mha, None),
        indexer_rope_emb=SimpleNamespace(cos_sin_cache=None),
        rotary_emb=SimpleNamespace(cos_sin_cache=None),
        q_a_layernorm=SimpleNamespace(weight=None, variance_epsilon=1e-6),
        kv_a_layernorm=SimpleNamespace(weight=None, variance_epsilon=1e-6),
        topk_indices_buffer=None,
        kv_cache=torch.empty(1),
        kv_cache_dtype="fp8",
        _k_scale=None,
        _k_scale_float=1.0,
        _q_scale=None,
        _fp8_kv=True,
        _fp8_kv_needs_view=False,
        _index_rope_interleave=False,
        num_local_heads=num_heads,
        qk_head_dim=nope_dim + rope_dim,
        qk_nope_head_dim=nope_dim,
        qk_rope_head_dim=rope_dim,
        q_b_proj=call(
            "q_b_proj", (torch.zeros(num_tokens, num_heads * (nope_dim + rope_dim)),)
        ),
        _compute_ql_nope=call(
            "ql_nope",
            (
                torch.zeros(num_tokens, num_heads, nope_dim),
                torch.zeros(num_tokens, num_heads, rope_dim),
            ),
        ),
        _run_indexer=call("run_indexer"),
        reserve_profile_memory=call("reserve_profile_memory"),
        forward_impl=call("dense_mha"),
        _build_q_for_attn=call("build_q"),
        _forward_sparse_mqa=call("sparse_mqa"),
        hisparse_cache=None,
        impl=SimpleNamespace(
            prepare_for_batch=lambda attn_metadata: None,
            record_logical_topk_ready=lambda: None,
        ),
        _compute_uv_out=call("uv_out"),
    )

    index_k = torch.zeros(num_tokens, 4)
    rocm.DeepseekV32MLAAttention._fused_attention(
        layer,
        torch.arange(num_tokens),
        torch.zeros(num_tokens, 8),
        torch.zeros(num_tokens, 4),
        torch.zeros(num_tokens, rope_dim),
        index_k,
        torch.zeros(num_tokens, 2),
        torch.zeros(num_tokens, num_heads * nope_dim),
    )

    # The indexer K cache is written whether or not this batch is scored.
    norm_rope = observed["norm_rope"]
    assert norm_rope["has_indexer"]
    assert norm_rope["index_k"] is index_k
    assert norm_rope["indexer_k_cache"] is (None if batch_kind == "dummy" else k_cache)
    assert norm_rope["indexer_slot_mapping"] is (
        None if batch_kind == "dummy" else indexer_slot
    )

    assert observed["fused_q"]["has_indexer"] is not should_skip
    assert (observed["fused_q"]["index_q"] is None) is should_skip
    assert calls.count("wq_b") == calls.count("run_indexer") == int(not should_skip)
    # The profile run must claim what the attention layer allocates.
    assert calls.count("reserve_profile_memory") == int(batch_kind == "dummy")


def test_skipped_k_cache_insert_accepts_no_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    indexer_metadata = make_indexer_metadata(
        num_prefills=0,
        num_prefill_tokens=0,
        slot_mapping=torch.empty(0, dtype=torch.long),
    )
    monkeypatch.setattr(
        sparse_indexer,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={INDEXER_LAYER: indexer_metadata},
            cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
        ),
    )
    monkeypatch.setattr(
        sparse_indexer.current_platform, "fp8_dtype", lambda: torch.float16
    )

    topk_indices = torch.full((1, 2048), 17, dtype=torch.int32)
    result = sparse_indexer.sparse_attn_indexer(
        torch.empty(1, 1),
        INDEXER_LAYER,
        torch.empty(1),
        torch.empty(1, 1),
        None,
        None,
        torch.empty(1, 1),
        128,
        "ue8m0",
        2048,
        4,
        4096,
        4096,
        topk_indices,
        True,
        False,
        False,
        "",
    )

    assert result is topk_indices
    assert torch.all(topk_indices == -1)


@pytest.mark.parametrize("fp8_query", [False, True])
@pytest.mark.parametrize("prepared_mha", [False, True])
def test_deepseek_v32_dispatches_selected_mha(
    monkeypatch: pytest.MonkeyPatch,
    fp8_query: bool,
    prepared_mha: bool,
) -> None:
    attn_metadata = SimpleNamespace(num_actual_tokens=2)
    kv_cache = torch.empty(1)
    monkeypatch.setattr(
        deepseek_v32_attention,
        "get_attention_context",
        lambda _: (attn_metadata, None, kv_cache, None),
    )

    observed = {}

    def record_forward_impl(*args):
        observed["args"] = args

    layer = SimpleNamespace(
        indexer=None,
        skip_topk=False,
        layer_name=MLA_LAYER,
        use_pcp=False,
        _fp8_query=fp8_query,
        _use_sparse_mha=lambda _: True,
        rotary_emb=lambda _positions, q: (q + 1, None),
        impl=SimpleNamespace(
            record_logical_topk_ready=lambda: None,
            prepare_for_batch=lambda _: None,
        ),
        forward_impl=record_forward_impl,
    )
    q_nope = torch.randn(2, 1, 2)
    q_pe = torch.randn(2, 1, 2)
    mqa_q = torch.randn(2, 1, 2)
    if fp8_query and not prepared_mha:
        mqa_q = mqa_q.to(torch.float8_e4m3fn)
    mha_q = torch.cat(
        (q_nope, q_pe + 1 if fp8_query and not prepared_mha else mqa_q), dim=-1
    )
    kv_c = torch.empty(2, 2)
    k_pe = torch.empty(2, 2)
    output = torch.empty(2, 2)

    DeepseekV32Attention._sparse_indexer_and_attn(
        layer,
        torch.arange(2),
        torch.empty(2, 2),
        q_nope,
        q_pe,
        None,
        None,
        None,
        kv_c,
        k_pe,
        torch.empty(2, 1, 2),
        mqa_q,
        output,
        MLA_LAYER,
    )

    expected_args = (
        mha_q,
        kv_c,
        kv_cache,
        attn_metadata,
        output,
    )
    actual_args = observed["args"]
    torch.testing.assert_close(actual_args[0], mha_q)
    assert actual_args[2].shape == (2, 1, 2)
    assert actual_args[2].data_ptr() == k_pe.data_ptr()
    assert all(
        actual is expected
        for actual, expected in zip(
            actual_args[1:2] + actual_args[3:],
            expected_args[1:],
        )
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_select_candidate_blocks_tolerates_empty_rows():
    """Full-cudagraph decode pads the batch with seq_len-0 rows. The newest
    block pin must not index -1 for them (device-side assert); they select
    no candidate blocks and real rows still pin their newest block."""
    block_size, topk_blocks = 8, 3
    logits = torch.zeros(3, 64, device="cuda")
    logits[0, 3] = 5.0  # block 0 scores highest for row 0
    logits[2, 9] = 5.0  # block 1 scores highest for row 2
    row_ks = torch.zeros(3, dtype=torch.int64, device="cuda")
    row_ke = torch.tensor([40, 0, 17], device="cuda")
    out = torch.empty(3, topk_blocks, dtype=torch.int32, device="cuda")

    sparse_indexer._select_candidate_blocks(
        logits, row_ks, row_ke, topk_blocks, block_size, out
    )

    assert out[1].tolist() == [-1, -1, -1]
    assert out[0, 0].item() == 4 and 0 in out[0].tolist()  # newest block pinned
    assert out[2, 0].item() == 2 and 1 in out[2].tolist()
    assert (out[0] >= 0).all() and (out[2, :2] >= 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("score", [0.0, float("nan")])
@pytest.mark.parametrize("start", [0, 3])
def test_candidate_selection_keeps_valid_blocks_with_nan_scores(score, start):
    """NaN warmup scores must not turn real blocks into repeated sparse padding."""
    logits = torch.full((3, 64), score, device="cuda")
    starts = torch.full((3,), start, device="cuda", dtype=torch.int32)
    lengths = torch.tensor([0, 17, 35], device="cuda", dtype=torch.int32)
    out = torch.empty(3, 8, device="cuda", dtype=torch.int32)

    sparse_indexer._select_candidate_blocks(logits, starts, starts + lengths, 8, 8, out)

    for row, count in enumerate([0, 3, 5]):
        valid = out[row][out[row] >= 0].sort().values
        torch.testing.assert_close(
            valid, torch.arange(count, device="cuda", dtype=torch.int32)
        )
        assert (out[row] == -1).sum().item() == 8 - count


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "width,block_size,k,decode",
    [
        (73, 8, 16, False),
        (97, 3, 7, False),
        (32768, 8, 2048, False),
        (32768, 8, 2048, True),
    ],
)
def test_candidate_kernels_preserve_packed_bounds_and_padding(
    width, block_size, k, decode
):
    """Preserve top-k ties, newest blocks, empty rows and candidate clamping."""
    from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
        apply_candidate_mask,
        select_candidate_blocks,
    )

    torch.manual_seed(42)
    rows = 6
    logits = torch.randn(rows, width * 2, device="cuda")[:, ::2]
    logits[0, :16] = 0
    logits[2, 5] = float("nan")
    starts = torch.tensor([0, 5, 3, 0, 7, 1], device="cuda", dtype=torch.int32)
    ends = torch.tensor([0, width, width - 1, 1, 11, width], device="cuda")
    repeat = 1
    if decode:
        starts = None
        ends = torch.tensor([0, 1, width], device="cuda", dtype=torch.int32)
        repeat = 2
    ks = torch.zeros(rows, device="cuda", dtype=torch.int64) if decode else starts
    ke = ends.repeat_interleave(repeat)
    cols = torch.arange(width, device="cuda")
    valid = (cols >= ks[:, None]) & (cols < ke[:, None])
    scores = logits.masked_fill(~valid, -torch.inf)
    blocks = ((cols - ks[:, None]) // block_size).clamp(min=0).long()
    nblocks = (width + block_size - 1) // block_size
    reduced = logits.new_full((rows, nblocks), -torch.inf)
    reduced.scatter_reduce_(1, blocks, scores, reduce="amax", include_self=True)
    lengths = ke - ks
    last = ((lengths - 1) // block_size).clamp(min=0).long()
    reduced.scatter_(
        1, last[:, None], torch.where(lengths > 0, torch.inf, -torch.inf)[:, None]
    )
    top = reduced.topk(min(k, nblocks), dim=-1)
    expected = torch.full((rows, k), -1, device="cuda", dtype=torch.int32)
    expected[:, : top.indices.shape[1]] = torch.where(
        top.values != -torch.inf, top.indices, -1
    ).int()
    actual = torch.empty(rows, k * 2, device="cuda", dtype=torch.int32)[:, ::2]
    select_candidate_blocks(logits, starts, ends, k, block_size, actual, repeat)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    candidates = actual.clone()
    candidates[:, 0] = nblocks + 10
    candidates[:, 1] = 0
    candidates[:, 2] = 0
    positions = ks[:, None, None] + candidates.long()[:, :, None] * block_size
    positions = positions + torch.arange(block_size, device="cuda")
    keep = torch.zeros(rows, width, device="cuda", dtype=torch.int8)
    keep.scatter_reduce_(
        1,
        positions.clamp(0, width - 1).reshape(rows, -1),
        (candidates >= 0)[:, :, None]
        .expand(-1, -1, block_size)
        .reshape(rows, -1)
        .to(torch.int8),
        reduce="amax",
        include_self=True,
    )
    reference = logits.masked_fill((keep == 0) | ~valid, -torch.inf)
    apply_candidate_mask(logits, starts, ends, candidates, block_size, repeat)
    torch.testing.assert_close(logits, reference, rtol=0, atol=0, equal_nan=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        apply_candidate_mask(logits, starts, ends, candidates, block_size, repeat)
    for block in (1, -1):
        candidates.fill_(-1)
        candidates[:, 0] = block
        logits.fill_(3.0)
        graph.replay()
        keep = valid & (block >= 0) & ((cols - ks[:, None]) // block_size == block)
        reference = torch.where(keep, 3.0, -torch.inf)
        torch.testing.assert_close(logits, reference, rtol=0, atol=0)


# --- DeepGEMM sparse-MQA indexer path (V4.1 two-level candidate filtering) ---


def _make_candidates(lens: torch.Tensor, num_candidates: int, cbk: int):
    """Production-faithful candidates: top min(avail, K) blocks per row —
    full coverage for lens <= K*cbk, a fixed-size subset beyond that."""
    avail = ((lens.cpu() + cbk - 1) // cbk).tolist()
    rows = []
    for a in avail:
        n = min(a, num_candidates)
        picks = torch.randperm(a)[:n].sort().values[:num_candidates].tolist()
        rows.append(picks + [-1] * (num_candidates - len(picks)))
    return torch.tensor(rows, dtype=torch.int32)


def _candidate_token_mask(
    candidates: torch.Tensor, cbk: int, total: int, ks: torch.Tensor | None = None
):
    """[rows, total] bool mask of the candidate-covered token positions.

    `ks` converts request-local candidate blocks to absolute positions
    (prefill's packed workspace); pass None when already request-local.
    """
    rows = candidates.shape[0]
    device = candidates.device
    # Sentinel block keeps -1 padding from scattering onto real columns.
    width = max(total, (candidates.shape[1] + 1) * cbk)
    if ks is not None:
        width += int(ks.max()) + cbk
    in_cand = torch.zeros(rows, width, dtype=torch.bool, device=device)
    block_id = torch.where(candidates >= 0, candidates.long(), candidates.shape[1])
    tok = block_id.unsqueeze(2) * cbk + torch.arange(cbk, device=device)
    if ks is not None:
        tok = tok + ks.unsqueeze(1).unsqueeze(2)
    keep = (candidates >= 0).unsqueeze(2).expand(-1, -1, cbk)
    in_cand.scatter_(1, tok.flatten(1), keep.flatten(1))
    return in_cand[:, :total]


def _reference_topk(masked: torch.Tensor, topk: int) -> torch.Tensor:
    """Plain `torch.topk` over -inf-masked logits; slots past a row's valid
    count are -1 (the indexer's "no token" sentinel)."""
    values, indices = masked.topk(topk, dim=1)
    return torch.where(values > float("-inf"), indices.int(), -1)


def _assert_same_selection(
    logits: torch.Tensor,
    got: torch.Tensor,
    expected: torch.Tensor,
    row_starts: torch.Tensor | None = None,
) -> None:
    """Both top-k index sets must pick the same multiset of logit values per
    row (-1 padding must match too). Indices themselves may differ: the
    top-k kernels break ties among equal values in nondeterministic order."""
    for r in range(logits.shape[0]):
        base = int(row_starts[r]) if row_starts is not None else 0
        g, e = got[r][got[r] >= 0], expected[r][expected[r] >= 0]
        assert g.numel() == e.numel(), f"row {r}: {g.numel()} vs {e.numel()} selected"
        vg = logits[r][(base + g).long()].sort().values
        ve = logits[r][(base + e).long()].sort().values
        assert torch.equal(vg, ve), f"row {r}: selected values differ"


def _sparse_scratch(rows: int, num_sparse: int, topk: int) -> dict:
    """Caller-owned buffers the sparse path writes into (the metadata builder
    owns these in production)."""
    i32 = dict(dtype=torch.int32, device="cuda")
    return dict(
        sparse_indices=torch.zeros(rows, num_sparse, **i32),
        end=torch.zeros(rows, **i32),
        col_indices=torch.zeros(rows, topk, **i32),
    )


def _expand_candidates_reference(
    candidates: torch.Tensor, ks: torch.Tensor, ke: torch.Tensor, cbk: int, sbk: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch reference for `candidate_blocks_to_sparse_indices`: expand
    each candidate block into `cbk // sbk` sparse blocks, keep those inside
    `[0, ke - ks)`, sort ascending, anchor at `ks // sbk`, pad by
    repeating the last valid block, and count the valid sparse columns."""
    ratio = cbk // sbk
    rows, num_candidates = candidates.shape
    num_sparse = num_candidates * ratio
    big = torch.iinfo(torch.int32).max
    offsets = torch.arange(ratio, device=candidates.device, dtype=torch.int32)
    blocks = (candidates.unsqueeze(-1) * ratio + offsets).flatten(1)
    max_block = ((ke - ks).clamp(min=0) + sbk - 1) // sbk
    valid = (blocks >= 0) & (blocks < max_block.unsqueeze(1))
    sorted_blocks, _ = torch.where(valid, blocks, big).sort(dim=1)
    n_valid = (sorted_blocks != big).sum(dim=1, dtype=torch.int32)
    base = (ks // sbk).unsqueeze(1)
    kernel_blocks = torch.where(sorted_blocks != big, sorted_blocks, 0) + base
    last_slot = (n_valid - 1).clamp(min=0).unsqueeze(1).long()
    last_block = kernel_blocks.gather(1, last_slot)
    pad = torch.arange(num_sparse, device=candidates.device) >= n_valid.unsqueeze(1)
    sparse_indices = torch.where(pad, last_block, kernel_blocks)
    last_start = last_block.squeeze(1) * sbk + ks % sbk
    last_fill = (ke - last_start).clamp(min=1, max=sbk)
    end = torch.where(n_valid > 0, (n_valid - 1) * sbk + last_fill, 0)
    return sparse_indices.int(), end.int()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel")
def test_candidate_blocks_to_sparse_indices_math():
    """Candidate->sparse-block expansion: ks anchoring, range filtering,
    repeat-last padding, and the per-row valid column count (`end`)."""
    from vllm.model_executor.kernels.attention.dsa.sparse_mqa_logits import (
        candidate_blocks_to_sparse_indices,
    )

    # Rows cover: exactly one block, an unaligned ks with a partial tail
    # block, an empty row, duplicates / -1 padding / out-of-range garbage
    # (warmup runs touch uninitialized buffers), and int32-overflow junk.
    ks = torch.tensor([64, 13, 100, 8, 0], dtype=torch.int32, device="cuda")
    ke = torch.tensor([72, 30, 100, 40, 1000], dtype=torch.int32, device="cuda")
    candidates = torch.tensor(
        [
            [0, -1, -1, -1],
            [2, 0, -1, -1],
            [3, -1, -1, -1],
            [1, 1, 7, 0],
            [2**30, -(2**30), 0, -1],
        ],
        dtype=torch.int32,
        device="cuda",
    )
    indices, end = candidate_blocks_to_sparse_indices(
        candidates, ks, ke, candidate_block_size=8, sparse_block_kv=8
    )
    assert indices.tolist() == [
        [8, 8, 8, 8],
        [1, 3, 3, 3],
        [12, 12, 12, 12],
        [1, 2, 2, 2],
        [0, 0, 0, 0],
    ]
    # end: row 1's last block covers [29, 37) but ke = 30 -> one valid token;
    # row 3 keeps the duplicated block (production candidates are unique).
    assert end.tolist() == [8, 9, 0, 24, 8]

    # Wider candidate blocks expand into multiple sparse blocks.
    idx2, end2 = candidate_blocks_to_sparse_indices(
        torch.tensor([[1, 0]], dtype=torch.int32, device="cuda"),
        torch.tensor([0], dtype=torch.int32, device="cuda"),
        torch.tensor([48], dtype=torch.int32, device="cuda"),
        candidate_block_size=16,
        sparse_block_kv=8,
    )
    assert idx2.tolist() == [[0, 1, 2, 3]]
    assert end2.tolist() == [32]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel")
@pytest.mark.parametrize("cbk,sbk", [(8, 8), (16, 8), (16, 16)])
@pytest.mark.parametrize("end_offset", [0, 1])
def test_candidate_blocks_to_sparse_indices_matches_reference(
    cbk: int, sbk: int, end_offset: int
):
    """The Triton expansion equals the PyTorch reference on production-shaped
    random inputs, including strided (column-sliced) candidate rows and
    strided output buffers."""
    from vllm.model_executor.kernels.attention.dsa.sparse_mqa_logits import (
        candidate_blocks_to_sparse_indices,
    )

    torch.manual_seed(0)
    rows, num_candidates = 41, 2048
    ratio = cbk // sbk
    lens = torch.randint(1, 40000, (rows,), dtype=torch.int32)
    lens[0], lens[1] = 1, 3
    ks = torch.zeros(rows, dtype=torch.int32)
    ks[1:] = lens.cumsum(0)[:-1]
    ks, ke = ks.cuda(), (ks + lens).cuda()
    candidates = _make_candidates(lens, num_candidates, cbk).cuda()
    # Row 2 gets out-of-range garbage past the padding, as a CUDA-graph
    # warm-up on uninitialized buffers would.
    candidates[2, -3:] = torch.tensor([2**30, -(2**29), 10**6], dtype=torch.int32)

    ref_indices, ref_end = _expand_candidates_reference(candidates, ks, ke, cbk, sbk)

    cand_buf = torch.full((rows, num_candidates + 64), -7, dtype=torch.int32).cuda()
    cand_buf[:, :num_candidates] = candidates
    si_buf = torch.zeros(rows, num_candidates * ratio + 32, dtype=torch.int32).cuda()
    end_buf = torch.zeros(rows * 2, dtype=torch.int32, device="cuda")
    ks_buf = torch.zeros(rows * 2, dtype=torch.int32, device="cuda")
    ks_buf[::2] = ks
    got_indices, got_end = candidate_blocks_to_sparse_indices(
        cand_buf[:, :num_candidates],
        ks_buf[::2],
        ke,
        cbk,
        sbk,
        out=(si_buf[:, : num_candidates * ratio], end_buf[end_offset::2]),
    )
    assert torch.equal(got_indices, ref_indices)
    assert torch.equal(got_end, ref_end)
    assert torch.equal(
        cand_buf[:, num_candidates:], torch.full_like(cand_buf[:, num_candidates:], -7)
    )
    assert not si_buf[:, num_candidates * ratio :].any()
    assert not end_buf[1 - end_offset :: 2].any()


def test_prefill_top_k_backend(monkeypatch):
    """Prefill ranks BF16 logits with DeepSelect wherever it runs (SM100/SM103)
    for 'deep_select', and for 'auto' except in batch-invariant mode; FP32
    logits, DCP and the other backends keep the FP32 per-row top-k."""
    from vllm.model_executor.kernels.attention.dsa.sparse_mqa_logits import (
        has_deep_select,
    )
    from vllm.model_executor.layers.indexer_topk import (
        _HAS_DEEP_SELECT_C,
        SparseIndexerTopk,
    )

    available = _HAS_DEEP_SELECT_C and has_deep_select()
    bf16 = torch.zeros(4, 2048, dtype=torch.bfloat16)

    def takes(backend, logits=bf16, dcp_world_size=1):
        selector = SparseIndexerTopk(backend)
        return selector.prefill_takes_bf16_logits(logits, 512, dcp_world_size)

    assert takes("auto") == available
    assert takes("deep_select") == available
    assert not takes("auto", logits=bf16.float())
    assert not takes("auto", dcp_world_size=2)
    assert not takes("persistent")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    assert not takes("auto")
    assert takes("deep_select") == available


def test_prefill_per_row_bf16_logits():
    """The CUDA per-row prefill kernel can rank BF16 logits directly instead of
    upcasting to FP32, except when DCP merges FP32 logits or topK is outside
    the kernel's supported range."""
    from vllm.model_executor.layers.indexer_topk import SparseIndexerTopk

    selector = SparseIndexerTopk("auto")
    selector._is_cuda = True
    bf16 = torch.zeros(4, 2048, dtype=torch.bfloat16)
    assert selector.prefill_per_row_takes_bf16_logits(bf16, 512, 1)
    assert selector.prefill_per_row_takes_bf16_logits(
        torch.zeros(4, 2048, dtype=torch.bfloat16)[:, ::2], 512, 1
    )
    assert not selector.prefill_per_row_takes_bf16_logits(bf16.float(), 512, 1)
    assert not selector.prefill_per_row_takes_bf16_logits(bf16, 512, 2)
    assert not selector.prefill_per_row_takes_bf16_logits(bf16, 9000, 1)
    selector._is_cuda = False
    assert not selector.prefill_per_row_takes_bf16_logits(bf16, 512, 1)


def test_varlen_decode_candidate_blocks_force_fp32(monkeypatch):
    """Candidate-filtered decode logits are upcast to FP32 before selection
    and ranking, while the dense BF16 path remains enabled."""
    from vllm.model_executor.layers import sparse_attn_indexer as si

    rows, width, topk = 4, 32, 8
    q = torch.zeros(rows, 1)
    weights = torch.zeros(rows, 1)
    kv_cache = torch.zeros(1, 16, 1)
    decode = SimpleNamespace(
        indices=torch.arange(rows, dtype=torch.int32),
        seq_lens=torch.full((rows,), 16, dtype=torch.int32),
        schedule_metadata=torch.zeros(1, dtype=torch.int32),
        block_table=torch.zeros(rows, 1, dtype=torch.int32),
    )
    bf16_logits = torch.randn(rows, width, dtype=torch.bfloat16)
    monkeypatch.setattr(si, "fp8_fp4_paged_mqa_logits", lambda *a, **k: bf16_logits)
    monkeypatch.setattr(si, "as_fp32_logits", lambda x, ends: x.float())

    seen: dict[str, object] = {}

    class Selector:
        def takes_bf16_logits(self, logits, topk_tokens, num_rows):
            return True

        def __call__(self, logits, seq_lens, next_n, out, topk_tokens, max_len):
            seen["selector_dtype"] = logits.dtype
            seen["out"] = out

    selector = Selector()
    monkeypatch.setattr(si, "get_indexer_topk", lambda backend: selector)

    def fake_select(logits, starts, ends, k, block, out, repeat=1, score_dtype=None):
        seen["select_dtype"] = logits.dtype
        seen["score_dtype"] = score_dtype

    def fake_mask(logits, starts, ends, candidates, blocksize, repeat=1):
        seen["mask_dtype"] = logits.dtype

    monkeypatch.setattr(si, "_select_candidate_blocks", fake_select)
    monkeypatch.setattr(si, "_apply_candidate_mask", fake_mask)

    topk_indices = torch.full((rows, topk), -1, dtype=torch.int32)
    candidates = torch.zeros(rows, 4, dtype=torch.int32)
    si._varlen_decode_rows(
        q,
        None,
        weights,
        kv_cache,
        decode,
        128,
        128,
        "cooperative",
        topk,
        topk_indices,
        candidates,
        16,
        True,
        torch.bfloat16,
        0,
        rows,
    )
    assert seen["select_dtype"] == torch.float32
    assert seen["score_dtype"] == torch.float32
    assert seen["selector_dtype"] == torch.float32

    seen.clear()
    si._varlen_decode_rows(
        q,
        None,
        weights,
        kv_cache,
        decode,
        128,
        128,
        "deep_select",
        topk,
        topk_indices,
        candidates,
        16,
        False,
        torch.bfloat16,
        0,
        rows,
    )
    assert seen["mask_dtype"] == torch.float32
    assert seen["selector_dtype"] == torch.float32

    seen.clear()
    si._varlen_decode_rows(
        q,
        None,
        weights,
        kv_cache,
        decode,
        128,
        128,
        "deep_select",
        topk,
        topk_indices,
        None,
        16,
        False,
        torch.bfloat16,
        0,
        rows,
    )
    assert seen["selector_dtype"] == torch.bfloat16


def test_prefill_bf16_topk_policy_candidate_filtered():
    """Candidate-filtered prefill logits stay FP32 even when DeepSelect is
    available; dense prefill retains both BF16-native paths."""

    class Selector:
        def __init__(self, deep: bool, per_row: bool):
            self.deep = deep
            self.per_row = per_row

        def prefill_takes_bf16_logits(self, logits, topk_tokens, dcp_world_size):
            return self.deep

        def prefill_per_row_takes_bf16_logits(
            self, logits, topk_tokens, dcp_world_size
        ):
            return self.per_row

    logits = torch.zeros(2, 16, dtype=torch.bfloat16)
    policy = sparse_indexer._prefill_bf16_topk_policy
    assert policy(Selector(True, True), logits, 8, 1, candidate_filtered=False) == (
        True,
        True,
    )
    assert policy(Selector(False, True), logits, 8, 1, candidate_filtered=False) == (
        False,
        True,
    )
    assert policy(Selector(False, False), logits, 8, 1, candidate_filtered=False) == (
        False,
        False,
    )
    assert policy(Selector(True, True), logits, 8, 1, candidate_filtered=True) == (
        False,
        False,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sparse_topk_remap_bounds_nan_rows():
    """DeepSelect writes an out-of-range sentinel to slot 0 of NaN rows (the
    rest is left untouched); the remap turns it into -1."""
    from vllm.model_executor.kernels.attention.dsa.sparse_mqa_logits import (
        has_deep_select,
        sparse_topk_remap,
    )

    if not has_deep_select():
        pytest.skip("DeepSelect extension (vllm._deepselect_C) required")
    rows, num_sparse, sbk, topk = 4, 128, 8, 512
    width = num_sparse * sbk
    logits = torch.randn(rows, width, dtype=torch.bfloat16, device="cuda")
    logits[1:, :16] = float("nan")
    sparse_indices = torch.arange(num_sparse, dtype=torch.int32, device="cuda")
    end = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    out = torch.empty(rows, topk, dtype=torch.int32, device="cuda")
    cols = torch.zeros_like(out)

    sparse_topk_remap(
        logits,
        sparse_indices.repeat(rows, 1),
        end,
        torch.zeros_like(end),
        sbk,
        topk,
        out,
        col_indices=cols,
    )
    assert (cols[1:, 0] >= width).all() and (out[1:, 0] == -1).all()
    assert (out[0] >= 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_deep_select_topk_bounds_nan_rows():
    """DeepSelect writes an out-of-range index to slot 0 of NaN rows (the rest
    is left untouched); `mask_out_of_range` turns it into -1."""
    from vllm.model_executor.kernels.attention.dsa.sparse_mqa_logits import (
        has_deep_select,
    )
    from vllm.model_executor.layers.indexer_topk import deep_select_topk

    if not has_deep_select():
        pytest.skip("DeepSelect extension (vllm._deepselect_C) required")
    rows, width, topk = 4, 2048, 512
    logits = torch.randn(rows, width, dtype=torch.bfloat16, device="cuda")
    logits[1:, :16] = float("nan")
    row_ends = torch.tensor(
        [width, width, width // 2, topk + 1], dtype=torch.int32, device="cuda"
    )
    out = torch.full((rows, topk), -1, dtype=torch.int32, device="cuda")

    deep_select_topk(logits, topk, end=row_ends, output_idx=out, mask_out_of_range=True)
    assert (out[1:, 0] == -1).all()
    assert (out < row_ends.unsqueeze(1)).all()
    assert (out[0] >= 0).all()


def _skip_unless_sm100_sparse_kernels():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100 required")
    deep_gemm = pytest.importorskip("vllm.third_party.deep_gemm")
    if not hasattr(deep_gemm, "fp8_fp4_sparse_mqa_logits"):
        pytest.skip("DeepGEMM >= 2.8 required for sparse MQA logits")
    from vllm.model_executor.kernels.attention.dsa.sparse_mqa_logits import (
        has_deep_select,
    )

    if not has_deep_select():
        pytest.skip("DeepSelect extension (vllm._deepselect_C) required")
    return deep_gemm


def _quant_fp4(x: torch.Tensor):
    from vllm.third_party.deep_gemm.utils import per_token_cast_to_fp4

    return per_token_cast_to_fp4(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)


def _quant_k(x: torch.Tensor, kv_dtype: str):
    """Quantize [N, D] rows as the indexer cache stores K.

    Returns (values, packed UE8M0 scales [N] int32, dequantized fp32). MXFP4
    packs D/2 bytes (viewed as int8) with one scale per 32 elements; FP8 is
    e4m3 with one power-of-two scale per row, stored as four equal UE8M0
    bytes (the SM100 FP8 indexer cache layout)."""
    if kv_dtype == "mxfp4":
        from vllm.third_party.deep_gemm.utils import cast_back_from_fp4

        fp, sf = _quant_fp4(x)
        deq = cast_back_from_fp4(fp, sf, gran_k=32, use_packed_ue8m0=True)
        return fp.view(torch.int8), sf.view(-1), deq.float()
    amax = x.float().abs().amax(dim=-1).clamp(min=1e-4)
    exp = torch.ceil(torch.log2(amax / 448.0)).to(torch.int32)
    scale = torch.exp2(exp.float())
    values = (x.float() / scale[:, None]).to(torch.float8_e4m3fn)
    ue8m0 = ((exp + 127).to(torch.int64) * 0x01010101).to(torch.int32)
    return values, ue8m0, values.float() * scale[:, None]


def _quant_q(x: torch.Tensor, kv_dtype: str):
    """Quantize [N, D] Q rows as the indexer passes them: MXFP4 like K, or
    FP8 e4m3 with unit UE8M0 scales (FP8 Q folds its scale into the weights,
    see `mqa_logits_mx_inputs`)."""
    if kv_dtype == "mxfp4":
        return _quant_k(x, kv_dtype)
    values = x.to(torch.float8_e4m3fn)
    unit = torch.full((x.shape[0],), 0x7F7F7F7F, dtype=torch.int32, device=x.device)
    return values, unit, values.float()


@pytest.mark.parametrize("kv_dtype", ["mxfp4", "fp8"])
@pytest.mark.parametrize("capture", [False, True])
def test_sparse_mqa_logits_prefill_matches_dense_masked(capture: bool, kv_dtype: str):
    """The sparse-MQA candidate path selects exactly the same logit values as
    `torch.topk` over dense bf16 logits masked to the candidates (the two
    DeepGEMM kernels agree bitwise on candidate columns), incl. under CUDA
    graph capture, and a later layer reusing the step's expansion/schedule
    selects the same values."""
    deep_gemm = _skip_unless_sm100_sparse_kernels()
    from vllm.model_executor.kernels.attention.dsa.sparse_mqa_logits import (
        sparse_mqa_logits_prefill_chunk,
    )

    torch.manual_seed(0)
    rows, num_heads, head_dim = 37, 32, 128
    cbk, topk, num_candidates = 8, 512, 2048  # V4.1-Flash production values
    lens = torch.randint(1, 30000, (rows,), dtype=torch.int32)
    lens[0], lens[1], lens[2] = 1, 5, 2048  # single token, sub-block, long
    ks = torch.zeros(rows, dtype=torch.int32)
    ks[1:] = lens.cumsum(0)[:-1]
    ks, ke, lens = ks.cuda(), (ks + lens).cuda(), lens.cuda()
    total = int(lens.sum())
    q, q_sf, _ = _quant_q(
        torch.randn(rows * num_heads, head_dim, device="cuda", dtype=torch.bfloat16),
        kv_dtype,
    )
    q, q_sf = q.view(rows, num_heads, -1), q_sf.view(rows, num_heads)
    k, k_sf, _ = _quant_k(
        torch.randn(total, head_dim, device="cuda", dtype=torch.bfloat16), kv_dtype
    )
    weights = torch.randn(rows, num_heads, device="cuda", dtype=torch.bfloat16)
    candidates = _make_candidates(lens, num_candidates, cbk).cuda()

    # Reference: dense bf16 logits masked to the candidates, then torch.topk.
    # The logits are compressed: row r starts at K position ks[r].
    max_len = int(lens.max())
    dense = deep_gemm.fp8_fp4_mqa_logits(
        (q, q_sf),
        (k, k_sf),
        weights,
        ks,
        ke,
        max_len,
        logits_dtype=torch.bfloat16,
    )
    in_range = torch.arange(max_len, device="cuda") < lens.unsqueeze(1)
    # A row's last candidate block may extend past max_len.
    in_cand = _candidate_token_mask(candidates, cbk, max_len + cbk)[:, :max_len]
    masked = dense.masked_fill(~(in_range & in_cand), float("-inf")).float()
    ref = _reference_topk(masked, topk)

    out = torch.full((rows, topk), -1, dtype=torch.int32, device="cuda")
    scratch = _sparse_scratch(rows, num_candidates, topk)

    def run_sparse(kernel_metadata=None):
        return sparse_mqa_logits_prefill_chunk(
            q,
            q_sf,
            k,
            k_sf,
            weights,
            ks,
            ke,
            candidates,
            cbk,
            cbk,
            topk,
            out,
            kernel_metadata=kernel_metadata,
            **scratch,
        )

    if capture:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run_sparse()  # warm up JIT + the DeepGEMM workspace pre-capture
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                run_sparse()
        out.fill_(-1)
        graph.replay()
    else:
        kernel_metadata = run_sparse()
        _assert_same_selection(dense, out, ref)
        out.fill_(-1)
        run_sparse(kernel_metadata)

    _assert_same_selection(dense, out, ref)


def _build_paged_cache(
    req_lens: torch.Tensor,
    page_kv: int,
    head_dim: int,
    kv_dtype: str,
    page_pad: int = 0,
):
    """MXFP4 or FP8 paged cache in DeepGEMM's fused layout: per page, all
    tokens' values first, then their packed UE8M0 scales; `page_pad` bytes
    pad each page like the other layers' pages in a packed block."""
    device = req_lens.device
    pages_per = (req_lens + page_kv - 1) // page_kv
    num_pages, max_pages = int(pages_per.sum()), int(pages_per.max())
    value_bytes = head_dim // 2 if kv_dtype == "mxfp4" else head_dim
    head_bytes = value_bytes + 4
    kv_cache = torch.zeros(
        num_pages, page_kv * head_bytes + page_pad, dtype=torch.uint8, device=device
    )[:, : page_kv * head_bytes].view(num_pages, page_kv, 1, head_bytes)
    block_table = torch.zeros(
        len(req_lens), max_pages, dtype=torch.int32, device=device
    )
    page_pool = torch.randperm(num_pages, device=device)
    offset = 0
    for b in range(len(req_lens)):
        n = int(pages_per[b])
        block_table[b, :n] = page_pool[offset : offset + n].to(torch.int32)
        offset += n
        k, k_sf, _ = _quant_k(
            torch.randn(
                int(req_lens[b]), head_dim, device=device, dtype=torch.bfloat16
            ),
            kv_dtype,
        )
        rows_b = torch.zeros(n * page_kv, head_bytes, dtype=torch.uint8, device=device)
        rows_b[: int(req_lens[b]), :value_bytes] = k.view(torch.uint8)
        rows_b[: int(req_lens[b]), value_bytes:] = k_sf.view(torch.uint8).view(-1, 4)
        by_page = rows_b.view(n, page_kv, head_bytes)
        split = torch.cat(
            [
                by_page[..., :value_bytes].reshape(n, -1),
                by_page[..., value_bytes:].reshape(n, -1),
            ],
            dim=1,
        ).view(n, page_kv, 1, head_bytes)
        kv_cache[block_table[b, :n].long()] = split
    return kv_cache, block_table


@pytest.mark.skipif(
    not sparse_indexer.current_platform.is_cuda()
    or not torch.cuda.is_available()
    or not sparse_indexer.current_platform.is_device_capability_family(90),
    reason="SM90 WGMMA required",
)
@pytest.mark.parametrize("page_size", [16, 32, 64])
def test_candidate_logits_int32_page_ids(page_size: int):
    """Preserve physical page IDs across the full supported int32 range."""
    from vllm.models.deepseek_v41.nvidia.ops.candidate_paged_logits import (
        prepare_candidate_pages,
    )

    max_page = torch.iinfo(torch.int32).max - 1
    blocks_per_page = page_size // 8
    i32 = dict(device="cuda", dtype=torch.int32)
    table = torch.tensor([[0, 1 << 25, max_page]], **i32)
    indices = torch.tensor(
        [
            [
                0,
                blocks_per_page - 1,
                blocks_per_page,
                2 * blocks_per_page,
                3 * blocks_per_page - 1,
                -1,
            ]
        ],
        **i32,
    )
    physical_blocks = torch.empty_like(indices)
    prepare_candidate_pages(
        table,
        indices,
        torch.tensor([40], **i32),
        torch.tensor([0], **i32),
        physical_blocks,
        page_size=page_size,
        sparse_block_size=8,
    )
    expected = torch.tensor([[0, 0, 1 << 25, max_page, max_page, 0]], **i32)
    torch.testing.assert_close(physical_blocks, expected, atol=0, rtol=0)


@pytest.mark.skipif(
    not sparse_indexer.current_platform.is_cuda()
    or not torch.cuda.is_available()
    or not sparse_indexer.current_platform.is_device_capability_family(90),
    reason="SM90 WGMMA required",
)
@pytest.mark.parametrize(
    "page_size,block_size,next_n,pad,offset,tile",
    [
        (32, 8, 1, 0, 0, 64),
        (64, 16, 2, 256, 0, 128),
        (32, 8, 4, 4, 4, 64),
        (16, 8, 6, 128, 16, 256),
    ],
)
def test_candidate_logits_layout_and_graph(
    page_size: int, block_size: int, next_n: int, pad: int, offset: int, tile: int
):
    """Direct paged reads preserve causal bounds, strided rows and graph replay.

    Small integer FP8 operands make every dot product and weighted sum exact,
    so the independent PyTorch reference needs no numerical tolerance.
    """
    from vllm.model_executor.kernels.attention.dsa.sparse_mqa_logits import (
        candidate_blocks_to_sparse_indices,
    )
    from vllm.models.deepseek_v41.nvidia.ops.candidate_paged_logits import (
        candidate_paged_logits,
        prepare_candidate_pages,
    )

    torch.manual_seed(42)
    batch, count = 4, 128
    rows, width = batch * next_n, count * block_size
    req_lens = torch.tensor([0, 1, 3073, 8197], device="cuda", dtype=torch.int32)
    lens = req_lens[:, None] - next_n + torch.arange(1, next_n + 1, device="cuda")
    lens = lens.clamp(min=0).to(torch.int32).flatten()
    pages_per_req = (8197 + page_size - 1) // page_size
    pages = batch * pages_per_req
    table = torch.randperm(pages, device="cuda", dtype=torch.int32).view(batch, -1)
    row_indices = torch.arange(rows, device="cuda", dtype=torch.int32) // next_n
    key = torch.randint(-4, 5, (pages, page_size, 128), device="cuda").to(
        torch.float8_e4m3fn
    )
    scales = torch.exp2(torch.randint(-4, 1, (pages, page_size), device="cuda").float())
    page_bytes = page_size * 132
    backing = torch.empty(
        pages * (page_bytes + pad) + offset, dtype=torch.uint8, device="cuda"
    )
    cache = backing.as_strided(
        (pages, page_size, 132), (page_bytes + pad, 132, 1), offset
    )
    cache.view(pages, page_bytes).copy_(
        torch.cat((key.view(torch.uint8).flatten(1), scales.view(torch.uint8)), dim=1)
    )
    q = torch.randint(-4, 5, (rows, 36, 128), device="cuda").to(torch.float8_e4m3fn)[
        :, :32
    ]
    weights = (torch.randint(-8, 9, (rows, 39), device="cuda").float() / 128)[:, :32]
    candidates = _make_candidates(lens, count, block_size).cuda()
    candidates = candidates[:, torch.randperm(count, device="cuda")]
    starts = torch.zeros_like(lens)
    si = torch.empty_like(candidates)
    physical_blocks = torch.empty_like(candidates)
    end = torch.empty_like(lens)
    out = torch.empty((rows, width + 64), device="cuda")[:, :width]

    def run():
        candidate_blocks_to_sparse_indices(
            candidates, starts, lens, block_size, block_size, out=(si, end)
        )
        prepare_candidate_pages(
            table,
            si,
            end,
            row_indices,
            physical_blocks,
            page_size=page_size,
            sparse_block_size=block_size,
        )
        candidate_paged_logits(
            q,
            cache,
            weights,
            si,
            physical_blocks,
            end,
            out,
            sparse_block_size=block_size,
            tile_tokens=tile,
        )

    def reference():
        idx, valid_end = _expand_candidates_reference(
            candidates, starts, lens, block_size, block_size
        )
        positions = (
            (idx[:, :, None] * block_size + torch.arange(block_size, device="cuda"))
            .flatten(1)
            .long()
        )
        page = table[row_indices.long()[:, None], positions // page_size].long()
        keys = key.float()[page, positions % page_size]
        scale = scales[page, positions % page_size]
        dots = torch.einsum("rhd,rcd->rhc", q.float(), keys)
        expected = (dots.relu() * weights[:, :, None]).sum(1) * scale
        return expected.masked_fill(
            torch.arange(width, device="cuda")[None] >= valid_end[:, None], -torch.inf
        )

    run()
    torch.testing.assert_close(out, reference(), atol=0, rtol=0)
    original_lens, original_candidates = lens.clone(), candidates.clone()
    lens //= 2
    candidates[:, ::3] = -1
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    out.fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(out, reference(), atol=0, rtol=0)
    # A short capture must also handle more candidates and relocated pages.
    lens.copy_(original_lens)
    candidates.copy_(original_candidates)
    table.copy_(table.roll(1, dims=1))
    out.fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(out, reference(), atol=0, rtol=0)


@pytest.mark.skipif(
    not sparse_indexer.current_platform.is_cuda()
    or not torch.cuda.is_available()
    or not sparse_indexer.current_platform.is_device_capability_family(90),
    reason="SM90 WGMMA required",
)
@pytest.mark.parametrize("large_page_stride", [False, True])
def test_candidate_logits_large_page_stride(large_page_stride: bool):
    """Both TMA and interleaved KV pools need offsets beyond int32-word range."""
    from vllm.models.deepseek_v41.nvidia.ops.candidate_paged_logits import (
        candidate_paged_logits,
    )

    page_size = 32
    stride = (1 << 33) + 256 if large_page_stride else page_size * 132
    page = (1 << 33) // stride + 1
    backing = torch.empty(
        page * stride + page_size * 132, device="cuda", dtype=torch.uint8
    )
    cache = backing.as_strided((page + 1, page_size, 132), (stride, 132, 1))
    cache[page].flatten().copy_(
        torch.cat(
            (
                torch.ones(page_size * 128, device="cuda")
                .to(torch.float8_e4m3fn)
                .view(torch.uint8),
                torch.ones(page_size, device="cuda").view(torch.uint8),
            )
        )
    )
    q = torch.ones((1, 32, 128), device="cuda").to(torch.float8_e4m3fn)
    weights = torch.ones((1, 32), device="cuda")
    indices = torch.arange(8, device="cuda", dtype=torch.int32)[None]
    physical_blocks = torch.full_like(indices, page)
    end = torch.tensor([page_size], device="cuda", dtype=torch.int32)
    out = torch.empty((1, 64), device="cuda")
    candidate_paged_logits(
        q, cache, weights, indices, physical_blocks, end, out, sparse_block_size=8
    )
    torch.testing.assert_close(
        out[:, :page_size], torch.full_like(out[:, :page_size], 4096), atol=0, rtol=0
    )
    assert torch.isneginf(out[:, page_size:]).all()


@pytest.mark.skipif(
    not sparse_indexer.current_platform.is_cuda()
    or not torch.cuda.is_available()
    or not sparse_indexer.current_platform.is_device_capability_family(90),
    reason="SM90 WGMMA required",
)
@pytest.mark.parametrize(
    "next_n,ratio,ragged", [(1, 1, False), (2, 2, True), (4, 1, False), (6, 1, True)]
)
@pytest.mark.parametrize(
    "batch_kind",
    [
        "mixed",
        "prefill",
        "decode",
        "chunked_prefill",
        "dense_prefill",
        "mixed_dense_prefill",
        "full_prefill",
    ],
)
def test_candidate_indexer_matches_dense(
    tmp_path,
    workspace_init,
    monkeypatch,
    next_n: int,
    ratio: int,
    ragged: bool,
    batch_kind: str,
):
    """Unified candidate scoring preserves dense top-k, including fallback rows."""
    from transformers import LlamaConfig

    from tests.v1.attention.utils import (
        BatchSpec,
        create_common_attn_metadata,
        create_vllm_config,
    )
    from vllm.config import SpeculativeConfig, set_current_vllm_config
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.models.deepseek_v41.attention import DeepseekV4IndexerCache
    from vllm.models.deepseek_v41.nvidia.ops.candidate_indexer import (
        CandidateIndexer,
    )

    torch.manual_seed(43)
    # Plan a large dense chunk, then exercise its budgeted fallback below.
    monkeypatch.setenv(
        "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB",
        "16" if batch_kind == "full_prefill" else "1",
    )
    LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=16384,
        index_n_heads=32,
        index_head_dim=128,
        index_topk=512,
        candidate_topk_blocks=128,
        candidate_block_size=8,
    ).save_pretrained(tmp_path)
    config = create_vllm_config(
        model_name=str(tmp_path),
        max_model_len=16384,
        block_size=64,
        max_num_seqs=4,
        max_num_batched_tokens=4096 if batch_kind == "full_prefill" else 1024,
    )
    config.attention_config.indexer_sparse_logits = True
    if next_n > 1:
        config.speculative_config = SpeculativeConfig(
            method="ngram",
            num_speculative_tokens=next_n - 1,
            enable_adaptive_verification=ragged,
        )
    batch = BatchSpec([529, 8197, 6145, 13], [1 if ragged else next_n, next_n, 13, 13])
    if batch_kind == "prefill":
        batch = BatchSpec(batch.seq_lens[2:], batch.query_lens[2:])
    elif batch_kind == "decode":
        batch = BatchSpec(batch.seq_lens[:2], batch.query_lens[:2])
    elif batch_kind == "chunked_prefill":
        batch = BatchSpec([6145, 13], [513, 13])
    elif batch_kind == "dense_prefill":
        batch = BatchSpec([529, 13], [13, 13])
    elif batch_kind == "mixed_dense_prefill":
        batch = BatchSpec([529, 8197, 529, 13], batch.query_lens)
    elif batch_kind == "full_prefill":
        batch = BatchSpec([2049, 13], [2049, 13])
    device = torch.device("cuda:0")
    common = create_common_attn_metadata(batch, 64, device)
    lens = torch.tensor(batch.seq_lens, dtype=torch.int32, device=device) // ratio
    cache, table = _build_paged_cache(lens, 64 // ratio, 128, "fp8", 256)
    # The shared helper builds SM100's packed UE8M0 scales; SM90 stores FP32.
    scale_words = cache.flatten(1)[:, (64 // ratio) * 128 :].view(torch.int32)
    scale_words.view(torch.float32).copy_(torch.exp2((scale_words & 255).float() - 127))
    common.block_table_tensor = table
    rows = batch.compute_num_tokens()
    row_lens = torch.cat(
        [
            torch.arange(
                length - q_len + 1, length + 1, device=device, dtype=torch.int32
            )
            // ratio
            for length, q_len in zip(batch.seq_lens, batch.query_lens)
        ]
    )
    candidates = _make_candidates(row_lens, 128, 8).cuda()
    out = torch.empty((rows, 512), dtype=torch.int32, device=device)
    hidden = torch.empty((rows, 128), device=device)
    q = (torch.randn(rows, 32, 128, device=device) * 16).to(torch.float8_e4m3fn)
    weights = torch.randn(rows, 32, device=device) / 16
    with set_current_vllm_config(config):
        k_cache = DeepseekV4IndexerCache(
            132, torch.uint8, INDEXER_LAYER, config.cache_config, ratio
        )
        k_cache.bind_kv_cache(cache.transpose(1, 2))
        spec = k_cache.get_kv_cache_config(config).spec
        indexer = CandidateIndexer(k_cache, 512, 128, 16384, out, candidates, 8)
        builder = k_cache.get_attn_backend().get_builder_cls()(
            spec, [INDEXER_LAYER], config, device, block_table_width=table.shape[1]
        )
        metadata = builder.build(0, common)
        context = ForwardContext(
            no_compile_layers=config.compilation_config.static_forward_context,
            attn_metadata={INDEXER_LAYER: metadata},
            slot_mapping={},
        )
        with override_forward_context(context):
            live_before_window: list[int] = []
            with monkeypatch.context() as memory_check:
                if batch_kind == "full_prefill":
                    memory_check.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "1")
                    dense_logits = sparse_indexer.fp8_fp4_mqa_logits

                    def record_live_memory(*args, **kwargs):
                        live_before_window.append(torch.accelerator.memory_allocated())
                        return dense_logits(*args, **kwargs)

                    memory_check.setattr(
                        sparse_indexer, "fp8_fp4_mqa_logits", record_live_memory
                    )
                expected = sparse_indexer.SparseAttnIndexer.forward_cuda(
                    indexer, hidden, q, None, weights
                ).clone()
            if batch_kind == "full_prefill":
                # The previous 1 MiB logits window must not survive into the next.
                assert len(live_before_window) > 1
                assert max(live_before_window) - live_before_window[0] < 512 * 1024
            actual = indexer(hidden, q, None, weights).clone()
            # A later consumer reuses the prepared pages but has different Q.
            actual_second = indexer(hidden, q.flip(0), None, weights).clone()
            expected_second = sparse_indexer.SparseAttnIndexer.forward_cuda(
                indexer, hidden, q.flip(0), None, weights
            ).clone()

        assert metadata.num_decode_tokens == (
            sum(batch.query_lens[:2])
            if batch_kind in ("mixed", "mixed_dense_prefill", "decode")
            else 0
        )
        assert metadata.num_prefill_tokens == rows - metadata.num_decode_tokens
        plan = metadata.candidate
        if batch_kind in ("dense_prefill", "mixed_dense_prefill", "full_prefill"):
            assert plan is None
        else:
            assert plan is not None and plan.prepared
            torch.testing.assert_close(plan.row_lens, row_lens)
            if batch_kind == "chunked_prefill":
                assert plan.logits.shape[0] < rows
        # The compact and dense selectors may order equal-score ties differently.
        # Compare selected scores exactly, using the real dense scorer's values.
        from vllm.utils.deep_gemm import (
            fp8_fp4_paged_mqa_logits,
            get_num_sms,
            get_paged_mqa_logits_metadata,
        )

        row_table = table.repeat_interleave(
            torch.tensor(batch.query_lens, device=device), dim=0
        )
        schedule = get_paged_mqa_logits_metadata(
            row_lens[:, None], 64 // ratio, get_num_sms()
        )
        for query, actual_topk, expected_topk in (
            (q, actual, expected),
            (q.flip(0), actual_second, expected_second),
        ):
            logits = fp8_fp4_paged_mqa_logits(
                (query[:, None], None),
                cache,
                weights,
                row_lens[:, None],
                row_table,
                schedule,
                int(lens.max()),
            )

            def selected(indices, scores):
                return (
                    scores.gather(1, indices.clamp(min=0).long())
                    .masked_fill(indices < 0, -torch.inf)
                    .sort(1)
                    .values
                )

            torch.testing.assert_close(
                selected(actual_topk, logits),
                selected(expected_topk, logits),
                atol=0,
                rtol=0,
            )
            assert ((actual_topk < row_lens[:, None]) | (actual_topk == -1)).all()
            assert torch.equal((actual_topk >= 0).sum(1), row_lens.clamp(max=512))


@pytest.mark.parametrize("kv_dtype", ["mxfp4", "fp8"])
@pytest.mark.parametrize("next_n", [1, 2])
@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("page_pad", [0, 256])
def test_sparse_mqa_logits_paged_matches_dense_masked(
    next_n: int, capture: bool, page_pad: int, kv_dtype: str
):
    """Paged sparse-MQA decode selects exactly the values `torch.topk` picks
    from the dense bf16 masked logits, incl. MTP rows (next_n > 1 flattened to
    one query row each), CUDA graph capture/replay and schedule reuse by a
    later layer."""
    deep_gemm = _skip_unless_sm100_sparse_kernels()
    from vllm.model_executor.kernels.attention.dsa.sparse_mqa_logits import (
        sparse_mqa_logits_paged_decode,
    )

    torch.manual_seed(0)
    batch, num_heads, head_dim, page_kv = 9, 32, 128, 128
    cbk, topk, num_candidates = 8, 512, 2048
    rows = batch * next_n
    req_lens = torch.randint(1, 30000, (batch,), dtype=torch.int32, device="cuda")
    req_lens[0], req_lens[1] = 1, 30000  # tiny row + a filtered (subset) row
    # Row (b, j) sees L_b - next_n + j + 1 tokens (native MTP layout).
    row_lens = (
        (req_lens.unsqueeze(1) - next_n + torch.arange(1, next_n + 1, device="cuda"))
        .clamp(min=0)
        .to(torch.int32)
    )
    kv_cache, block_table = _build_paged_cache(
        req_lens, page_kv, head_dim, kv_dtype, page_pad
    )
    assert kv_cache.stride(0) % 512 == page_pad  # padded pages are not 512B

    q_vals, q_sf, _ = _quant_q(
        torch.randn(rows * num_heads, head_dim, device="cuda", dtype=torch.bfloat16),
        kv_dtype,
    )
    q = q_vals.view(batch, next_n, num_heads, -1)
    q_scale = q_sf.view(batch, next_n, num_heads)
    weights = torch.randn(rows, num_heads, device="cuda", dtype=torch.bfloat16)
    candidates = _make_candidates(row_lens.flatten(), num_candidates, cbk).cuda()

    def reference_topk():
        # SM100 paged MQA logits take varlen rows: one Q token per row.
        context_lens_2d = row_lens.view(rows, 1)
        indices = torch.arange(batch, dtype=torch.int32, device="cuda")
        indices = indices.repeat_interleave(next_n)
        sched = deep_gemm.get_paged_mqa_logits_metadata(
            context_lens_2d, page_kv, deep_gemm.get_num_sms(), indices
        )
        logits = deep_gemm.fp8_fp4_paged_mqa_logits(
            (q.view(rows, 1, num_heads, -1), q_scale.view(rows, 1, num_heads)),
            kv_cache,
            weights,
            context_lens_2d,
            block_table.repeat_interleave(next_n, dim=0),
            sched,
            int(req_lens.max()),
            logits_dtype=torch.bfloat16,
            indices=indices,
        )
        lens_flat = row_lens.flatten()
        cols = torch.arange(logits.shape[1], device="cuda")
        masked = logits.masked_fill(
            ~(
                (cols.unsqueeze(0) < lens_flat.unsqueeze(1))
                & _candidate_token_mask(candidates, cbk, logits.shape[1])
            ),
            float("-inf"),
        ).float()
        return _reference_topk(masked, topk), logits

    expected, dense_logits = reference_topk()
    out = torch.full((rows, topk), -1, dtype=torch.int32, device="cuda")

    # The metadata builder flattens every query to one row: per-row context
    # lengths, an expanded block table and a row -> request map.
    context_lens = row_lens.flatten().contiguous()
    row_block_table = block_table.repeat_interleave(next_n, dim=0)
    row_indices = torch.arange(batch, dtype=torch.int32, device="cuda")
    row_indices = row_indices.repeat_interleave(next_n)
    row_ks = torch.zeros(rows, dtype=torch.int32, device="cuda")
    scratch = _sparse_scratch(rows, num_candidates, topk)

    def run_sparse(o: torch.Tensor, kernel_metadata=None):
        return sparse_mqa_logits_paged_decode(
            q.view(rows, 1, num_heads, -1),
            q_scale.view(rows, 1, num_heads),
            kv_cache,
            weights,
            context_lens,
            row_block_table,
            row_indices,
            candidates,
            cbk,
            cbk,
            topk,
            o,
            row_ks=row_ks,
            kernel_metadata=kernel_metadata,
            **scratch,
        )

    if capture:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run_sparse(out)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                run_sparse(out)
        out.fill_(-1)
        graph.replay()
    else:
        kernel_metadata = run_sparse(out)
        _assert_same_selection(dense_logits, out, expected)
        out.fill_(-1)
        run_sparse(out, kernel_metadata)

    _assert_same_selection(dense_logits, out, expected)


@pytest.mark.parametrize("kv_dtype", ["mxfp4", "fp8"])
def test_sparse_mqa_logits_accuracy_vs_torch(kv_dtype: str):
    """Sparse-kernel numerics vs a PyTorch fp32 reference on the dequantized
    MXFP4 / FP8 inputs."""
    _skip_unless_sm100_sparse_kernels()
    from vllm.model_executor.kernels.attention.dsa.sparse_mqa_logits import (
        candidate_blocks_to_sparse_indices,
    )
    from vllm.utils.deep_gemm import (
        fp8_fp4_sparse_mqa_logits,
        get_sparse_mqa_logits_metadata,
    )

    torch.manual_seed(0)
    rows, num_heads, head_dim = 17, 32, 128
    sbk, num_candidates = 8, 2048
    lens = torch.randint(1, 1500, (rows,), dtype=torch.int32)
    lens[0] = 1
    ks = torch.zeros(rows, dtype=torch.int32)
    ks[1:] = lens.cumsum(0)[:-1]
    ks, ke, lens = ks.cuda(), (ks + lens).cuda(), lens.cuda()
    total = int(lens.sum())
    q, q_sf, q_deq = _quant_q(
        torch.randn(rows * num_heads, head_dim, device="cuda", dtype=torch.bfloat16),
        kv_dtype,
    )
    k, k_sf, k_deq = _quant_k(
        torch.randn(total, head_dim, device="cuda", dtype=torch.bfloat16), kv_dtype
    )
    weights = torch.randn(rows, num_heads, device="cuda", dtype=torch.bfloat16)
    candidates = _make_candidates(lens, num_candidates, sbk).cuda()

    sparse_idx, end = candidate_blocks_to_sparse_indices(candidates, ks, ke, sbk, sbk)
    metadata = get_sparse_mqa_logits_metadata(ks, ke, total, sparse_idx, q.dtype, sbk)
    logits = fp8_fp4_sparse_mqa_logits(
        (q.view(rows, num_heads, -1), q_sf.view(rows, num_heads)),
        (k, k_sf),
        weights,
        metadata,
        sparse_idx.shape[1],
        sbk,
    )

    # PyTorch fp32 reference on the dequantized inputs.
    dots = torch.einsum(
        "rhd,td->rht",
        q_deq.view(rows, num_heads, head_dim).float(),
        k_deq.float(),
    )
    ref = (dots.relu() * weights.float().unsqueeze(-1)).sum(1)  # [rows, total]

    # Compare on valid sparse columns (absolute packed-workspace positions).
    width = sparse_idx.shape[1] * sbk
    cols = torch.arange(width, device="cuda")
    valid = cols.unsqueeze(0) < end.unsqueeze(1).long()
    pos = (
        sparse_idx.repeat_interleave(sbk, dim=1).long() * sbk
        + (ks % sbk).unsqueeze(1)
        + (cols % sbk).unsqueeze(0)
    ).clamp(min=0, max=total - 1)
    abs_err = (logits.float() - ref.gather(1, pos)).abs()[valid]
    row_scale = ref.abs().amax(dim=1)
    norm_err = ((logits.float() - ref.gather(1, pos)).abs() / row_scale.unsqueeze(1))[
        valid
    ]
    print(
        f"sparse vs torch fp32: max_abs={abs_err.max().item():.4f}; "
        f"rowmax-normalized p50={norm_err.median().item():.5f} "
        f"p99={norm_err.quantile(0.99).item():.5f} max={norm_err.max().item():.5f}"
    )
    # bf16-level numerics: far below the value gaps that change top-k selection.
    assert norm_err.quantile(0.99).item() < 1e-2
    assert norm_err.max().item() < 2e-2
