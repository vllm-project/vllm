# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for DeepSeek-V4.1 1M prefill KV workspace capping and
sparse/indexer bounds hardening."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

DEVICE_TYPE = current_platform.device_type

requires_accelerator = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="requires a CUDA, ROCm or XPU device",
)

INT32_MAX = (1 << 31) - 1


def test_max_prefill_kv_workspace_rows_caps_below_2gib():
    from vllm.v1.attention.backends.mla.sparse_swa import (
        max_prefill_kv_workspace_rows,
    )

    # 1M context, compress_ratio=1, window=2048, max_batched=65536, chunk=4:
    # uncapped 4 * 1_116_160 = 4_464_640 rows (> INT32_MAX elems & > 4 GiB).
    single_req_m = 1_048_576 + 2_048 + 65_536
    capped = max_prefill_kv_workspace_rows(single_req_m, 4, head_dim=512, dtype_bytes=2)
    assert capped == INT32_MAX // (512 * 2) == 2_097_151
    assert capped * 512 <= INT32_MAX
    assert capped * 512 * 2 <= INT32_MAX
    assert capped >= single_req_m

    # Small contexts remain uncapped (chunk_size * single_req_m).
    assert max_prefill_kv_workspace_rows(448, 4, head_dim=512, dtype_bytes=2) == 1792

    # A single request wider than the 2 GiB cap still reserves its own width.
    assert (
        max_prefill_kv_workspace_rows(2_500_000, 4, head_dim=512, dtype_bytes=2)
        == 2_500_000
    )


@pytest.mark.parametrize(
    ("num_reqs", "seq_len", "query_len", "expected_max_chunk_reqs"),
    [
        # 4x exact-1M LMCache SWA bounded replay (q=2048)
        (4, 1_048_575, 2_048, 1),
        # 4x exact-1M chunked prefill (q=8192)
        (4, 1_048_575, 8_192, 1),
        # 4x exact-1M minimal extend (q=1)
        (4, 1_048_575, 1, 1),
        # 5x 880K requests (q=2048)
        (5, 880_000, 2_048, 2),
        # 63x 67K requests (q=1024)
        (63, 67_000, 1_024, 29),
    ],
)
def test_prefill_chunk_plan_1m_scenarios_stay_below_2gib(
    num_reqs: int,
    seq_len: int,
    query_len: int,
    expected_max_chunk_reqs: int,
):
    from vllm.v1.attention.backends.mla.sparse_swa import (
        DeepseekSparseSWAMetadata,
        max_prefill_kv_workspace_rows,
    )

    max_model_len = 1_048_576
    window_size = 2_048
    max_num_batched_tokens = 65_536
    head_dim = 512

    metadata = DeepseekSparseSWAMetadata(
        block_table=torch.empty(0, dtype=torch.int32),
        slot_mapping=torch.empty(0, dtype=torch.int32),
        block_size=32,
        num_prefills=num_reqs,
        prefill_seq_lens_cpu=torch.full((num_reqs,), seq_len, dtype=torch.int32),
        prefill_query_lens_cpu=torch.full((num_reqs,), query_len, dtype=torch.int32),
        prefill_window_size=window_size,
        prefill_max_model_len=max_model_len,
        prefill_max_num_batched_tokens=max_num_batched_tokens,
    )

    plan = metadata.get_prefill_chunk_plan(
        compress_ratio=1,
        prefill_chunk_size=4,
        has_compressed=True,
        head_dim=head_dim,
    )
    assert plan
    reserved_rows = max_prefill_kv_workspace_rows(
        max_model_len + window_size + max_num_batched_tokens,
        4,
        head_dim=head_dim,
    )

    covered = 0
    max_chunk_reqs = 0
    for chunk_start, chunk_end, chunk_n, chunk_m in plan:
        assert chunk_start == covered
        chunk_size = chunk_end - chunk_start
        assert chunk_size >= 1
        assert chunk_n == seq_len
        max_chunk_reqs = max(max_chunk_reqs, chunk_size)

        area = chunk_size * chunk_m
        assert area <= reserved_rows
        assert area * head_dim <= INT32_MAX
        assert area * head_dim * 2 <= INT32_MAX
        covered = chunk_end

    assert covered == num_reqs
    assert max_chunk_reqs == expected_max_chunk_reqs


def test_mega_attn_reserve_prefill_workspace_caps_at_2gib(monkeypatch):
    from vllm.models.deepseek_v41.nvidia import flash_mla_mega_attn as mega_mod
    from vllm.v1.attention.backends.mla.sparse_swa import (
        max_prefill_kv_workspace_rows,
    )

    recorded_specs: list[tuple[tuple[int, ...], torch.dtype]] = []

    class _FakeWorkspaceManager:
        def get_simultaneous(self, *specs):
            recorded_specs.extend(specs)
            return tuple(None for _ in specs)

    monkeypatch.setattr(
        mega_mod, "current_workspace_manager", lambda: _FakeWorkspaceManager()
    )

    attn = object.__new__(mega_mod.DeepseekV4MegaAttnAttention)
    attn.compress_ratio = 1
    attn.max_model_len = 1_048_576
    attn.window_size = 2_048
    attn.max_num_batched_tokens = 65_536
    attn.topk_indices_buffer = torch.empty((1, 2_048), dtype=torch.int32)

    q = torch.empty((1, 16, 512), dtype=torch.bfloat16)
    attn._reserve_prefill_workspace(q)

    kv_shape, kv_dtype = recorded_specs[0]
    expected_rows = max_prefill_kv_workspace_rows(
        1_048_576 + 2_048 + 65_536, attn.PREFILL_CHUNK_SIZE, head_dim=512
    )
    assert kv_dtype == torch.bfloat16
    assert kv_shape == (expected_rows, 512)
    assert kv_shape[0] * kv_shape[1] * kv_dtype.itemsize <= INT32_MAX


def test_flashmla_warmup_workspace_caps_at_2gib(monkeypatch):
    from vllm.models.deepseek_v41.nvidia import flashmla as flashmla_mod
    from vllm.v1.attention.backends.mla.sparse_swa import (
        max_prefill_kv_workspace_rows,
    )

    recorded_specs: list[tuple[tuple[int, ...], torch.dtype]] = []

    class _FakeWorkspaceManager:
        def get_simultaneous(self, *specs):
            recorded_specs.extend(specs)
            return tuple(None for _ in specs)

    monkeypatch.setattr(
        flashmla_mod, "current_workspace_manager", lambda: _FakeWorkspaceManager()
    )
    monkeypatch.setattr(
        flashmla_mod,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=None),
    )

    attn = object.__new__(flashmla_mod.DeepseekV4FlashMLAAttention)
    attn.compress_ratio = 1
    attn.max_model_len = 1_048_576
    attn.window_size = 2_048
    attn.max_num_batched_tokens = 65_536
    attn.topk_indices_buffer = torch.empty((1, 2_048), dtype=torch.int32)

    q = torch.empty((1, 16, 512), dtype=torch.bfloat16)
    output = torch.ones((1, 16, 512), dtype=torch.bfloat16)
    attn.forward_mqa(q, torch.empty(0), torch.zeros(1, dtype=torch.int64), output)

    kv_shape, kv_dtype = recorded_specs[0]
    expected_rows = max_prefill_kv_workspace_rows(
        1_048_576 + 2_048 + 65_536, attn.PREFILL_CHUNK_SIZE, head_dim=512
    )
    assert kv_dtype == torch.bfloat16
    assert kv_shape == (expected_rows, 512)
    assert kv_shape[0] * kv_shape[1] * kv_dtype.itemsize <= INT32_MAX
    assert torch.count_nonzero(output) == 0


@pytest.mark.parametrize(
    ("num_decodes", "num_decode_tokens", "num_prefills", "num_prefill_tokens"),
    [
        # Trimmed replay batch: 1 decode entry with 0 tokens + 1 prefill
        (1, 0, 1, 2_048),
        # Trimmed prefill entry with 0 tokens + 1 decode
        (1, 4, 1, 0),
        # Both request counts non-zero, both token counts zero
        (1, 0, 1, 0),
    ],
)
def test_mega_attn_and_flashinfer_skip_zero_token_splits(
    monkeypatch,
    num_decodes: int,
    num_decode_tokens: int,
    num_prefills: int,
    num_prefill_tokens: int,
):
    from vllm.models.deepseek_v41.nvidia import flash_mla_mega_attn as mega_mod
    from vllm.models.deepseek_v41.nvidia import flashinfer_sparse as fi_mod
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

    swa_meta = DeepseekSparseSWAMetadata(
        block_table=torch.empty((0, 0), dtype=torch.int32),
        slot_mapping=torch.empty(0, dtype=torch.int64),
        block_size=32,
        num_decodes=num_decodes,
        num_prefills=num_prefills,
        num_decode_tokens=num_decode_tokens,
        num_prefill_tokens=num_prefill_tokens,
    )

    # 1. DeepseekV4MegaAttnAttention.forward_mqa
    mega_calls: list[str] = []
    mega = object.__new__(mega_mod.DeepseekV4MegaAttnAttention)
    mega.padded_heads = 16
    mega.compressed_cache_prefix = None
    mega.swa_cache_layer = SimpleNamespace(prefix="swa")
    mega._forward_prefill_mega = lambda *a, **kw: mega_calls.append("prefill")
    mega._forward_decode_mega = lambda *a, **kw: mega_calls.append("decode")

    fake_ctx = SimpleNamespace(attn_metadata={"swa": swa_meta})
    monkeypatch.setattr(mega_mod, "get_forward_context", lambda: fake_ctx)

    @dataclass
    class _FakeQuantizedActivation:
        data: torch.Tensor
        scale: torch.Tensor
        orig_shape: tuple[int, ...]

    total_tokens = num_decode_tokens + num_prefill_tokens
    q = torch.empty((total_tokens, 16, 512), dtype=torch.bfloat16)
    positions = torch.zeros(total_tokens, dtype=torch.int64)
    out_data = torch.empty((total_tokens, 16), dtype=torch.uint8)
    out = _FakeQuantizedActivation(
        data=out_data,
        scale=torch.empty((total_tokens, 16), dtype=torch.uint8),
        orig_shape=tuple(out_data.shape),
    )
    mega.forward_mqa(q, torch.empty(0), positions, out)

    expected_calls = []
    if num_prefill_tokens > 0:
        expected_calls.append("prefill")
    if num_decode_tokens > 0:
        expected_calls.append("decode")
    assert mega_calls == expected_calls

    # 2. DeepseekV4FlashInferSM120Attention._forward_sparse_impl
    fi_calls: list[str] = []
    fi = object.__new__(fi_mod.DeepseekV4FlashInferSM120Attention)
    fi._forward_prefill = lambda *a, **kw: fi_calls.append("prefill")
    fi._forward_decode = lambda *a, **kw: fi_calls.append("decode")
    fi._forward_sparse_impl(
        q=q,
        output=torch.empty_like(q),
        flashmla_metadata=None,
        swa_metadata=swa_meta,
        self_kv_cache=None,
        swa_kv_cache=torch.empty(0),
        swa_only=True,
    )
    assert fi_calls == expected_calls


def test_deep_select_topk_masks_nan_sentinel_and_full_row(monkeypatch):
    from vllm.model_executor.layers import indexer_topk

    sentinel = 0x3F3F3F3F

    def fake_deep_select(
        input_tensor,
        topk,
        begin,
        end,
        sorted_value,
        sorted_index,
        output_value,
        output_idx,
        *rest,
    ):
        # Row 0: clean row with valid indices.
        output_idx[0, :topk] = torch.tensor([3, 1, 2, 0], dtype=torch.int32)
        # Row 1: simulates DeepSelect NaN bailout — writes OOB sentinel to slot
        # 0 and leaves stale indices in slots 1..topk-1 untouched.
        output_idx[1, 0] = sentinel
        # Row 2: single negative / out-of-range index past end[2]=2.
        output_idx[2, :topk] = torch.tensor([0, 1, 5, -2], dtype=torch.int32)

    monkeypatch.setattr(
        indexer_topk, "get_deep_select_stride_requirement", lambda: (16, 16)
    )
    monkeypatch.setattr(
        torch.ops,
        "deep_select",
        SimpleNamespace(topk=fake_deep_select),
        raising=False,
    )

    logits = torch.zeros((3, 16), dtype=torch.bfloat16)
    row_ends = torch.tensor([16, 16, 2], dtype=torch.int32)
    # Pre-fill with stale indices from a prior step.
    output_idx = torch.full((3, 4), 7, dtype=torch.int32)

    indexer_topk.deep_select_topk(
        logits, 4, end=row_ends, output_idx=output_idx, mask_out_of_range=True
    )

    assert output_idx[0].tolist() == [3, 1, 2, 0]
    # Entire NaN row (including stale slots 1..3) is invalidated to -1.
    assert output_idx[1].tolist() == [-1, -1, -1, -1]
    assert output_idx[2].tolist() == [0, 1, -1, -1]


def test_sparse_indexer_topk_decode_passes_mask_out_of_range(monkeypatch):
    from vllm.model_executor.layers import indexer_topk

    captured: dict[str, object] = {}

    def spy_deep_select_topk(
        logits, topk, *, end=None, output_idx=None, mask_out_of_range=False
    ):
        captured["mask_out_of_range"] = mask_out_of_range
        captured["end"] = end
        return output_idx

    monkeypatch.setattr(indexer_topk, "deep_select_topk", spy_deep_select_topk)
    mod = indexer_topk.SparseIndexerTopk("deep_select")
    monkeypatch.setattr(mod, "resolve_backend", lambda *a, **kw: "deep_select")

    logits = torch.zeros((2, 16), dtype=torch.bfloat16)
    seq_lens = torch.tensor([8, 12], dtype=torch.int32)
    out = torch.full((2, 4), -1, dtype=torch.int32)
    mod.forward(logits, seq_lens, 1, out, 4, 16)

    assert captured["mask_out_of_range"] is True


def test_sparse_indexer_topk_torch_backend_bounds_nan_rows():
    from vllm.model_executor.layers.indexer_topk import SparseIndexerTopk

    mod = SparseIndexerTopk("torch")
    logits = torch.randn((3, 16), dtype=torch.float32)
    logits[1, :] = float("nan")
    seq_lens = torch.tensor([10, 6, 2], dtype=torch.int32)
    out = torch.full((3, 4), -99, dtype=torch.int32)

    mod.forward(logits, seq_lens, 1, out, 4, 16)
    assert (out < seq_lens.unsqueeze(1)).all()
    assert (out[2, 2:] == -1).all()


def test_engram_ngram_hash_state_handles_empty_query_start_loc():
    from vllm.models.deepseek_v41.common.engram import DEAD_ID, NgramHashState

    state = object.__new__(NgramHashState)
    torch.nn.Module.__init__(state)
    state.register_buffer("multipliers", torch.ones((2, 3), dtype=torch.int64))
    state.register_buffer("primes", torch.ones((2, 2, 4), dtype=torch.int64))

    input_ids = torch.zeros(5, dtype=torch.int64)
    positions = torch.zeros(5, dtype=torch.int64)
    query_start_loc = torch.tensor([0], dtype=torch.int32)
    dead_mask = torch.zeros(5, dtype=torch.bool)
    lookback = torch.full((1, 2), -1, dtype=torch.int64)
    lookback_dead = torch.zeros((1, 2), dtype=torch.bool)

    hashes = state.forward(
        input_ids, positions, query_start_loc, dead_mask, lookback, lookback_dead
    )
    assert hashes.shape == (5, 2, 8)
    assert hashes.dtype == torch.int32
    assert (hashes == DEAD_ID).all()


def test_dequantize_and_gather_rejects_non_unit_block_table_col_stride():
    from vllm.models.deepseek_v41.common.ops.cache_utils import (
        dequantize_and_gather_k_cache_triton,
    )

    out = torch.empty((2, 8, 512), dtype=torch.bfloat16)
    k_cache = torch.empty((4, 32, 528), dtype=torch.uint8)
    seq_lens = torch.tensor([4, 4], dtype=torch.int32)
    # Transposed view has stride(1) == 2 != 1.
    bad_bt = torch.arange(8, dtype=torch.int32).view(4, 2).t()
    assert bad_bt.stride(1) != 1

    with pytest.raises(AssertionError, match="unit column stride"):
        dequantize_and_gather_k_cache_triton(
            out, k_cache, seq_lens, None, bad_bt, 32, 0
        )


@requires_accelerator
def test_compressed_slot_mapping_skips_null_block_and_negative_pos():
    from vllm.v1.attention.backends.mla.compressor_utils import (
        get_compressed_slot_mapping,
    )

    device = torch.device(DEVICE_TYPE)

    # 1. Null block 0 must emit PAD (-1); live block 5 emits valid slots.
    query_start_loc = torch.tensor([0, 4, 8], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([4, 4], dtype=torch.int32, device=device)
    block_table = torch.tensor([[0], [5]], dtype=torch.int32, device=device)
    slot_mapping = torch.arange(8, dtype=torch.int64, device=device)
    out = get_compressed_slot_mapping(
        8,
        slot_mapping,
        query_start_loc,
        seq_lens,
        block_table,
        block_size=4,
        compress_ratio=2,
    )
    assert out[:4].tolist() == [-1, -1, -1, -1]
    assert out[4:].tolist() == [-1, 5 * 4 + 0, -1, 5 * 4 + 1]

    # 2. Negative positions (seq_len < query_len) and OOB block_ids stay PAD.
    qsl_neg = torch.tensor([0, 6], dtype=torch.int32, device=device)
    sl_neg = torch.tensor([0], dtype=torch.int32, device=device)
    bt_neg = torch.tensor([[3]], dtype=torch.int32, device=device)
    slots_neg = torch.arange(6, dtype=torch.int64, device=device)
    out_neg = get_compressed_slot_mapping(
        6, slots_neg, qsl_neg, sl_neg, bt_neg, block_size=4, compress_ratio=2
    )
    assert out_neg.tolist() == [-1] * 6


@requires_accelerator
def test_indexer_decode_metadata_handles_zero_requests():
    from vllm.v1.attention.ops.metadata import _indexer_decode_metadata_kernel

    device = torch.device(DEVICE_TYPE)
    num_reqs = 0
    num_tokens = 4
    capacity = 8
    block_cols = 4

    qsl = torch.zeros(1, dtype=torch.int32, device=device)
    seq = torch.zeros(1, dtype=torch.int32, device=device)
    bt = torch.ones((1, block_cols), dtype=torch.int32, device=device)
    out_seq = torch.full((capacity,), -99, dtype=torch.int32, device=device)
    out_bt = torch.full((capacity, block_cols), -99, dtype=torch.int32, device=device)
    decode_lens = torch.zeros(capacity, dtype=torch.int32, device=device)
    indices = torch.full((capacity,), -99, dtype=torch.int32, device=device)
    per_req = torch.zeros(1, dtype=torch.int32, device=device)

    grid = num_tokens + (capacity - num_tokens + 255) // 256
    _indexer_decode_metadata_kernel[(grid,)](
        qsl,
        seq,
        bt,
        out_seq,
        out_bt,
        decode_lens,
        indices,
        per_req,
        num_reqs,
        num_tokens,
        capacity,
        bt.stride(0),
        out_bt.stride(0),
        BLOCK_COLS=block_cols,
        num_warps=4,
    )
    assert torch.count_nonzero(out_seq) == 0
    assert torch.count_nonzero(out_bt[:num_tokens]) == 0


@requires_accelerator
def test_compute_global_topk_skips_null_block_and_packs_valid():
    from vllm.models.deepseek_v41.common.ops.cache_utils import (
        compute_global_topk_indices_and_lens,
    )

    device = torch.device(DEVICE_TYPE)
    block_size = 4
    # Block 0 is null block; block 1 maps to physical block 7.
    block_table = torch.tensor([[0, 7]], dtype=torch.int32, device=device)
    # Local indices: block 0 (null -> skip), block 1 (+2 -> 30), OOB block 5,
    # block 1 (+0 -> 28), sentinel -1.
    topk_indices = torch.tensor([[1, 6, 20, 4, -1, -1, -1, -1]], dtype=torch.int32).to(
        device
    )
    token_to_req = torch.tensor([0], dtype=torch.int32, device=device)
    is_valid = torch.tensor([True], dtype=torch.bool, device=device)

    global_idx, topk_lens = compute_global_topk_indices_and_lens(
        topk_indices, token_to_req, block_table, block_size, is_valid
    )
    assert topk_lens.tolist() == [2]
    assert global_idx[0, :2].tolist() == [7 * 4 + 2, 7 * 4 + 0]
    assert (global_idx[0, 2:] == -1).all()


@requires_accelerator
def test_compute_prefill_metadata_clamps_replay_start_inside_chunk():
    from vllm.v1.attention.backends.mla.sparse_swa import (
        _COMPUTE_PREFILL_METADATA_KERNEL,
    )

    device = torch.device(DEVICE_TYPE)
    # Req 0: prefix=16, query=24, replay_start=28 (inside chunk) -> gather=12
    # Req 1: query_len=0 -> gather=0
    seq_lens = torch.tensor([40, 10], dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, 24, 24], dtype=torch.int32, device=device)
    replay_start = torch.tensor([28, 0], dtype=torch.int32, device=device)
    gather_lens = torch.full((2,), -1, dtype=torch.int32, device=device)

    _COMPUTE_PREFILL_METADATA_KERNEL(
        gather_lens,
        seq_lens,
        query_start_loc,
        replay_start,
        num_prefills=2,
        num_decodes=0,
        window_size=8,
    )
    assert gather_lens.tolist() == [12, 0]


@requires_accelerator
def test_fused_markov_clamps_all_nan_row():
    from vllm.models.deepseek_v41.nvidia.ops.fused_markov import FusedMarkovSampler

    device = torch.device(DEVICE_TYPE)
    # Non-multiple of _BLOCK_SIZE (2048) so the last block has padded -inf lanes.
    vocab, rank, n_spec, num_reqs = 2500, 16, 2, 2
    base = torch.full((num_reqs * n_spec, vocab), float("nan"), device=device).to(
        torch.bfloat16
    )
    w1 = torch.zeros((vocab, rank), dtype=torch.bfloat16, device=device)
    w2 = torch.zeros((vocab, rank), dtype=torch.bfloat16, device=device)

    spec = SimpleNamespace(
        model=SimpleNamespace(
            model=SimpleNamespace(
                markov_head=SimpleNamespace(markov_w1=SimpleNamespace(weight=w1))
            ),
            compute_draft_logits=lambda h: base,
            markov_bias=lambda e: e @ w2.T,
        ),
        num_speculative_steps=n_spec,
        temperature=torch.zeros(num_reqs, dtype=torch.float32, device=device),
        draft_logits=SimpleNamespace(
            values=torch.zeros(
                (num_reqs, n_spec, vocab), dtype=torch.bfloat16, device=device
            )
        ),
        seeds=torch.zeros(num_reqs, dtype=torch.int64, device=device),
        sample_indices=torch.arange(num_reqs * n_spec, device=device),
        sample_idx_mapping=torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=device),
        sample_pos=torch.ones(num_reqs * n_spec, dtype=torch.int32, device=device),
        input_buffers=SimpleNamespace(
            input_ids=torch.zeros(num_reqs * n_spec, dtype=torch.int64, device=device)
        ),
        _anchor_idx=torch.tensor([0, n_spec], dtype=torch.int64, device=device),
        draft_tokens=torch.full(
            (num_reqs, n_spec), -1, dtype=torch.int64, device=device
        ),
    )

    with torch.device(device):
        sampler = FusedMarkovSampler(num_reqs, vocab, rank, torch.bfloat16)
    assert sampler(spec, num_reqs, torch.empty((num_reqs * n_spec, 1), device=device))
    assert ((spec.draft_tokens >= 0) & (spec.draft_tokens < vocab)).all()
