# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import pytest
import torch

from vllm import _cpu_ops as cpu_ops
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
from vllm.models.qwen4_exp.common import qsa_indexer
from vllm.models.qwen4_exp.cpu.ops import qsa as qsa_ops
from vllm.models.qwen4_exp.cpu.ops.qsa import (
    qsa_compress_groups_with_ratio,
    qsa_mqa_paged,
    qsa_select_paged_tokens,
    qsa_sparse_paged_attention,
    qsa_store_cache_rows,
)
from vllm.models.qwen4_exp.cpu.qsa import (
    Qwen4ExpQSACPUAttentionImpl,
    Qwen4ExpQSACPUMetadata,
)
from vllm.models.qwen4_exp.cpu.qsa_indexer import apply_qsa_rope
from vllm.models.qwen4_exp.cpu.runtime import has_active_triton_cpu_backend
from vllm.platforms import current_platform
from vllm.v1.attention.backend import CommonAttentionMetadata

pytestmark = pytest.mark.skipif(
    not current_platform.is_cpu(),
    reason="Qwen4Exp CPU QSA tests require a CPU platform",
)
requires_triton_cpu = pytest.mark.skipif(
    not has_active_triton_cpu_backend(),
    reason="Qwen4Exp sparse QSA requires an active Triton-CPU backend",
)


@pytest.mark.parametrize("has_triton", [True, False])
def test_qsa_metadata_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch,
    has_triton: bool,
) -> None:
    monkeypatch.setattr(qsa_indexer, "HAS_TRITON", has_triton)
    assert (
        qsa_indexer._select_qsa_metadata_fn(torch.device("cpu"))
        is qsa_indexer._build_qsa_metadata_torch
    )

    query_start_loc = torch.tensor([0, 2, 3], dtype=torch.int32)
    seq_lens = torch.tensor([4, 2], dtype=torch.int32)
    common = CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens=seq_lens,
        num_reqs=2,
        num_actual_tokens=4,
        max_query_len=2,
        max_seq_len=4,
        block_table_tensor=torch.tensor([[0], [1]], dtype=torch.int32),
        slot_mapping=torch.tensor([2, 3, 5, -1], dtype=torch.int64),
    )
    token_to_req, logical_positions, visible_blocks, _ = qsa_indexer.build_qsa_metadata(
        common,
        torch.full((4,), 9, dtype=torch.int32),
        torch.zeros((4,), dtype=torch.int64),
        torch.zeros((4,), dtype=torch.int32),
        torch.zeros((4,), dtype=torch.int64),
        storage_block_size=4,
        compress_ratio=2,
    )
    assert token_to_req.tolist() == [0, 0, 1, 0]
    assert logical_positions.tolist() == [2, 3, 1, -1]
    assert visible_blocks.tolist() == [1, 2, 1, 0]


@requires_triton_cpu
def test_qsa_sparse_attention_matches_native_checkpoint_shape() -> None:
    torch.manual_seed(2)
    num_query_heads, num_kv_heads, head_dim = 24, 2, 256
    page_size, topk = 128, 2048
    num_blocks = topk // page_size

    query = torch.randn(1, num_query_heads, head_dim, dtype=torch.bfloat16)
    key_cache = torch.randn(
        num_blocks, page_size, num_kv_heads, head_dim, dtype=torch.bfloat16
    )
    value_cache = torch.randn_like(key_cache)
    logical_indices = torch.arange(topk, dtype=torch.int32).view(1, -1)
    block_table = torch.arange(num_blocks, dtype=torch.int32).view(1, -1)
    token_to_req = torch.zeros(1, dtype=torch.int32)

    actual = qsa_sparse_paged_attention(
        query, key_cache, value_cache, logical_indices, block_table, token_to_req
    )

    repeat = num_query_heads // num_kv_heads
    keys = key_cache.flatten(0, 1).repeat_interleave(repeat, dim=1)
    values = value_cache.flatten(0, 1).repeat_interleave(repeat, dim=1)
    scores = torch.einsum("hd,khd->hk", query[0].float(), keys.float())
    probs = torch.softmax(scores * head_dim**-0.5, dim=-1)
    expected = torch.einsum("hk,khd->hd", probs, values.float()).bfloat16()
    torch.testing.assert_close(actual[0], expected, rtol=2e-2, atol=2e-2)


@requires_triton_cpu
def test_qsa_cpu_selection_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    head_dim = 16
    query = torch.ones(3, 2, head_dim, dtype=torch.bfloat16)
    key_cache = (
        torch.tensor([1, 3, 2, 6, 4, 5], dtype=torch.bfloat16)
        .view(3, 2, 1, 1)
        .expand(-1, -1, 1, head_dim)
        .contiguous()
    )
    page_table = torch.tensor([[0, -1, -1], [0, 1, 2]], dtype=torch.int32)
    output = torch.full((3, 5), 99, dtype=torch.int32)
    monkeypatch.setattr(qsa_ops, "_LOGITS_WORKSPACE_BYTES", 8)

    actual = qsa_select_paged_tokens(
        query,
        key_cache,
        page_table,
        torch.tensor([0, 1, -1], dtype=torch.int32),
        torch.tensor([1, 11, 7], dtype=torch.int64),
        torch.tensor([2, 12], dtype=torch.int32),
        compress_ratio=2,
        token_topk=4,
        out=output,
    )
    assert actual is output
    assert actual.tolist() == [
        [0, 1, -1, -1, -1],
        [6, 7, 10, 11, -1],
        [-1, -1, -1, -1, -1],
    ]

    # Unallocated (-1) pages must be filtered out rather than returning invalid slots.
    filtered = qsa_select_paged_tokens(
        torch.ones(1, 2, head_dim, dtype=torch.bfloat16),
        torch.ones(1, 2, 1, head_dim, dtype=torch.bfloat16),
        torch.tensor([[0, -1]], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([7], dtype=torch.int64),
        torch.tensor([8], dtype=torch.int32),
        token_topk=8,
        compress_ratio=2,
    )
    assert sorted(filtered[0, :4].tolist()) == [0, 1, 2, 3]
    assert filtered[0, 4:].tolist() == [-1, -1, -1, -1, -1]

    with pytest.raises(ValueError, match="divisible by ratio"):
        qsa_select_paged_tokens(
            query[:1],
            key_cache[:1],
            page_table[:1, :1],
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([3], dtype=torch.int64),
            torch.tensor([4], dtype=torch.int32),
            token_topk=4,
            compress_ratio=0,
        )


@requires_triton_cpu
@pytest.mark.parametrize("use_rope_cache", [False, True], ids=["1d", "mrope-ring8"])
def test_qsa_cpu_streaming_compression_and_cache_store(
    use_rope_cache: bool,
) -> None:
    ring_capacity = 8 if use_rope_cache else 4
    raw_keys = torch.arange(6 * 4, dtype=torch.bfloat16).reshape(6, 1, 4)
    state_cache = torch.zeros(1, ring_capacity, 1, 4, dtype=torch.bfloat16)
    state_cache[0, 0, 0] = -2
    state_cache[0, 1, 0] = -1
    if use_rope_cache:
        rope_cache = torch.zeros(1, ring_capacity, 1, 3, dtype=torch.int64)
        rope_cache[0, 0, 0] = torch.tensor([10, 20, 30], dtype=torch.int64)
        rope_cache[0, 1, 0] = torch.tensor([11, 21, 31], dtype=torch.int64)
        raw_positions = (
            torch.stack(
                [torch.arange(12, 18), torch.arange(22, 28), torch.arange(32, 38)],
                dim=1,
            )
            .to(torch.int64)
            .unsqueeze(1)
            .contiguous()
        )
    else:
        rope_cache = None
        raw_positions = (
            torch.arange(2, 8, dtype=torch.int64).view(6, 1, 1).expand(-1, 1, 3)
        )

    compressed_slots = torch.full((6,), -1, dtype=torch.int64)
    compressed_slots[[1, 5]] = torch.tensor([0, 1])
    pooled, first_positions = qsa_compress_groups_with_ratio(
        raw_keys,
        raw_positions,
        state_cache,
        torch.tensor([[0]], dtype=torch.int32),
        torch.zeros(6, dtype=torch.int32),
        torch.tensor([0, 6], dtype=torch.int32),
        torch.arange(2, 8, dtype=torch.int64),
        compressed_slots,
        compress_ratio=4,
        rope_cache=rope_cache,
    )

    expected_first = (
        torch.stack(
            (state_cache[0, 0, 0], state_cache[0, 1, 0], raw_keys[0, 0], raw_keys[1, 0])
        )
        .float()
        .mean(0)
    )
    torch.testing.assert_close(pooled[1, 0], expected_first.bfloat16())
    torch.testing.assert_close(
        pooled[5, 0], raw_keys[2:6, 0].float().mean(0).bfloat16()
    )

    if use_rope_cache:
        assert rope_cache is not None
        assert first_positions[1].tolist() == [10, 20, 30]
        assert first_positions[5].tolist() == [14, 24, 34]
        qsa_store_cache_rows(
            rope_cache, torch.arange(2, 8, dtype=torch.int64), raw_positions
        )
        assert rope_cache[0, 2, 0].tolist() == [12, 22, 32]
        assert rope_cache[0, 7, 0].tolist() == [17, 27, 37]
    else:
        assert first_positions[[1, 5], 0].tolist() == [0, 4]
        qsa_store_cache_rows(state_cache, torch.tensor([-1, 3, 0, 1, 2, -1]), raw_keys)
        torch.testing.assert_close(state_cache[0, 3, 0], raw_keys[1, 0])
        torch.testing.assert_close(state_cache[0, 0, 0], raw_keys[2, 0])


@pytest.mark.parametrize("mrope_interleaved", [False, True])
def test_qsa_cpu_apply_qsa_rope(
    default_vllm_config: None,
    mrope_interleaved: bool,
) -> None:
    del default_vllm_config
    torch.manual_seed(7)
    head_dim, rotary_dim = 64, 32
    mrope = MRotaryEmbedding(
        head_size=head_dim,
        rotary_dim=rotary_dim,
        max_position_embeddings=128,
        base=10000.0,
        is_neox_style=True,
        dtype=torch.bfloat16,
        mrope_section=[6, 5, 5],
        mrope_interleaved=mrope_interleaved,
        positions_factor=1,
    )
    positions = torch.tensor(
        [[0, 1, 2, 5, 6], [0, 1, 3, 5, 7], [0, 2, 4, 5, 8]], dtype=torch.int64
    )
    tensor = torch.randn(5, 4, head_dim, dtype=torch.bfloat16)

    actual = apply_qsa_rope(mrope, positions, tensor)
    expected, _ = mrope.forward_native(
        positions,
        tensor.reshape(5, -1).clone(),
        tensor[:, :1].reshape(5, -1).clone(),
    )
    torch.testing.assert_close(actual, expected.reshape_as(tensor))

    # Also verify [1, T] broadcast and 2D positions passed to 1D RotaryEmbedding.
    pos_1d = positions[0]
    torch.testing.assert_close(
        apply_qsa_rope(mrope, pos_1d.unsqueeze(0), tensor),
        apply_qsa_rope(mrope, pos_1d.unsqueeze(0).expand(3, -1), tensor),
    )
    rope_1d = RotaryEmbedding(
        head_size=head_dim,
        rotary_dim=rotary_dim,
        max_position_embeddings=128,
        base=10000.0,
        is_neox_style=True,
        dtype=torch.bfloat16,
    )
    torch.testing.assert_close(
        apply_qsa_rope(rope_1d, pos_1d.unsqueeze(0).expand(3, -1), tensor),
        apply_qsa_rope(rope_1d, pos_1d, tensor),
    )


def test_qsa_cpu_kv_cache_update_handles_padded_kv_and_negative_slots() -> None:
    impl = Qwen4ExpQSACPUAttentionImpl(
        num_heads=4,
        head_size=8,
        num_kv_heads=2,
        kv_cache_dtype="bfloat16",
    )
    kv_cache = torch.zeros(2, 2, 4, 16, dtype=torch.bfloat16)
    key = torch.arange(1, 5 * 2 * 8 + 1, dtype=torch.bfloat16).reshape(5, 2, 8)
    value = -key
    slot_mapping = torch.tensor([1, -1, 6], dtype=torch.int64)

    impl.do_kv_cache_update(torch.nn.Module(), key, value, kv_cache, slot_mapping)

    assert torch.equal(kv_cache[0, :, 1, :8], key[0])
    assert torch.equal(kv_cache[0, :, 1, 8:], value[0])
    assert torch.equal(kv_cache[1, :, 2, :8], key[2])
    assert torch.equal(kv_cache[1, :, 2, 8:], value[2])
    assert torch.count_nonzero(kv_cache[0, :, 0]) == 0
    assert torch.count_nonzero(kv_cache[1, :, 0]) == 0


requires_amx_qsa = pytest.mark.skipif(
    not (
        torch.cpu._is_amx_tile_supported()
        and hasattr(torch.ops._C, "paged_mqa_logits_cpu")
        and hasattr(torch.ops._C, "topk_transform_512_cpu")
        and hasattr(torch.ops._C, "qsa_sparse_attention_cpu")
    ),
    reason="C++ AVX-512/AMX QSA kernels are not available on this host",
)


@requires_amx_qsa
@requires_triton_cpu
@pytest.mark.parametrize(
    "indexer_dtype",
    [torch.bfloat16, torch.float8_e4m3fn],
    ids=["bf16", "fp8"],
)
def test_qsa_paged_mqa_logits_and_topk_512_cpu_parity(
    indexer_dtype: torch.dtype,
) -> None:
    torch.manual_seed(11)
    page_size = 288  # non-power-of-2 Mamba-aligned compressed page size (1152 // 4)
    compress_ratio = 4
    num_heads, head_dim = 4, 128
    seq_lens = torch.tensor([1024, 2048, 3600], dtype=torch.int32)
    max_blocks = int(seq_lens.max().item()) // compress_ratio
    pages_per_req = math.ceil(max_blocks / page_size)
    num_pages = pages_per_req * len(seq_lens) + 2

    k_cache_bf16 = torch.randn(num_pages, page_size, 1, head_dim, dtype=torch.bfloat16)
    page_table = torch.tensor(
        [
            [2, -1, -1, -1],
            [0, 3, -1, -1],
            [1, 4, 5, 6],
        ],
        dtype=torch.int32,
    )
    # Mix decode and prefill rows spanning <= 2048 and > 2048.
    token_to_req = torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32)
    query_positions = torch.tensor([1023, 2047, 500, 2048, 3599], dtype=torch.int64)
    q_bf16 = torch.randn(len(token_to_req), num_heads, head_dim, dtype=torch.bfloat16)

    q = q_bf16.to(indexer_dtype)
    k_cache = k_cache_bf16.to(indexer_dtype)

    # Verify qsa_store_cache_rows round-trips both bf16 and fp8_e4m3fn accurately.
    test_cache = torch.zeros(2, 8, 1, head_dim, dtype=indexer_dtype)
    test_rows = k_cache[0, :3]
    qsa_store_cache_rows(
        test_cache, torch.tensor([2, -1, 10], dtype=torch.int64), test_rows
    )
    assert torch.equal(
        test_cache[0, 2].view(torch.uint8), test_rows[0].view(torch.uint8)
    )
    assert torch.equal(
        test_cache[1, 2].view(torch.uint8), test_rows[2].view(torch.uint8)
    )

    # Reference operates on the exact quantized values represented in indexer_dtype.
    ref_logits, ref_vis = qsa_mqa_paged(
        q.to(torch.bfloat16),
        k_cache.to(torch.bfloat16),
        page_table,
        token_to_req,
        query_positions,
        seq_lens,
        compress_ratio,
        num_columns=max_blocks,
    )
    cpp_logits = cpu_ops.paged_mqa_logits_cpu(
        q,
        k_cache.view(num_pages, -1),
        None,
        ref_vis,
        page_table,
        page_size,
        max_blocks,
        has_k_scale=False,
        score_scale=1.0 / math.sqrt(head_dim),
        token_to_req=token_to_req,
    )
    finite = torch.isfinite(ref_logits)
    assert torch.equal(torch.isfinite(cpp_logits), finite)
    torch.testing.assert_close(
        cpp_logits[finite], ref_logits[finite], rtol=1e-3, atol=1e-3
    )

    # Verify generalized topk_transform_512_cpu (raw-only mode) on both <= 512
    # and > 512 visible blocks, plus exact ties.
    scores = ref_logits.clone()
    scores[2, :10] = 999.0  # force exact ties on row 2
    out_raw = torch.empty((len(token_to_req), 512), dtype=torch.int32)
    cpu_ops.topk_transform_512_cpu(scores, ref_vis, None, None, 0, out_raw)

    for r in range(len(token_to_req)):
        vis = int(ref_vis[r].item())
        row_scores = scores[r, :vis]
        finite_idx = torch.nonzero(torch.isfinite(row_scores), as_tuple=False).flatten()
        k = min(512, finite_idx.numel())
        if k == finite_idx.numel():
            expected_set = sorted(finite_idx.tolist())
        else:
            vals, idx = torch.topk(row_scores, k, largest=True, sorted=True)
            expected_set = sorted(idx[torch.isfinite(vals)].tolist())
        actual_valid = out_raw[r, :k].tolist()
        assert actual_valid == expected_set
        assert all(x == -1 for x in out_raw[r, k:].tolist())


@requires_amx_qsa
@pytest.mark.parametrize("group_size", [8, 12], ids=["qwen4_g8", "qwen38_g12"])
@pytest.mark.parametrize(
    "seq_len", [64, 1024, 2048, 2049, 4096], ids=lambda n: f"seq{n}"
)
def test_qsa_sparse_attention_cpu_amx_parity(group_size: int, seq_len: int) -> None:
    torch.manual_seed(17 + group_size + seq_len)
    num_kv_heads, head_dim = 2, 256
    num_heads = num_kv_heads * group_size
    block_size = 128
    compress_ratio = 4
    block_topk = 512
    num_blocks = math.ceil(seq_len / block_size)

    k_all = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16)
    v_all = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16)
    kv_cache = torch.zeros(
        num_blocks, num_kv_heads, block_size, 2 * head_dim, dtype=torch.bfloat16
    )
    impl = Qwen4ExpQSACPUAttentionImpl(num_heads, head_dim, num_kv_heads, "bfloat16")
    assert impl.use_amx(kv_cache)
    slot_mapping = torch.arange(seq_len, dtype=torch.int64)
    impl.do_kv_cache_update(torch.nn.Module(), k_all, v_all, kv_cache, slot_mapping)

    # Test mixed decode + prefill query positions including boundary positions.
    q_positions = torch.tensor(
        sorted({0, min(5, seq_len - 1), seq_len // 2, seq_len - 1}), dtype=torch.int64
    )
    num_q = q_positions.numel()
    query = torch.randn(num_q, num_heads, head_dim, dtype=torch.bfloat16)
    token_to_req = torch.zeros(num_q, dtype=torch.int32)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32)
    block_table = torch.arange(num_blocks, dtype=torch.int32).view(1, -1)

    # Construct valid block_indices per query row (select up to 512 blocks).
    block_indices = torch.full((num_q, block_topk), -1, dtype=torch.int32)
    for r, qp in enumerate(q_positions.tolist()):
        vis = (qp + 1) // compress_ratio
        if vis <= block_topk:
            block_indices[r, :vis] = torch.arange(vis, dtype=torch.int32)
        else:
            perm = torch.randperm(vis, dtype=torch.int32)[:block_topk]
            block_indices[r] = perm.sort().values

    actual = torch.empty_like(query)
    meta = Qwen4ExpQSACPUMetadata(
        num_actual_tokens=num_q,
        max_query_len=num_q,
        block_table=block_table,
        slot_mapping=slot_mapping[:num_q],
        max_seq_len=seq_len,
        seq_lens=seq_lens,
    )
    impl.forward_sparse_amx(
        torch.nn.Module(),
        query,
        kv_cache,
        meta,
        actual,
        block_indices=block_indices,
        token_to_req=token_to_req,
        query_positions=q_positions,
        seq_lens=seq_lens,
        compress_ratio=compress_ratio,
    )

    # PyTorch FP32 reference over the exact selected tokens + open-group tail.
    scale = head_dim**-0.5
    k_rep = k_all.repeat_interleave(group_size, dim=1).float()
    v_rep = v_all.repeat_interleave(group_size, dim=1).float()
    for r, qp in enumerate(q_positions.tolist()):
        toks: list[int] = []
        for blk in block_indices[r].tolist():
            if blk >= 0:
                toks.extend(range(blk * compress_ratio, (blk + 1) * compress_ratio))
        tail_start = ((qp + 1) // compress_ratio) * compress_ratio
        toks.extend(range(tail_start, qp + 1))
        idx = torch.tensor(toks, dtype=torch.long)
        scores = torch.einsum("hd,khd->hk", query[r].float(), k_rep[idx]) * scale
        probs = torch.softmax(scores, dim=-1)
        expected = torch.einsum("hk,khd->hd", probs, v_rep[idx]).bfloat16()
        torch.testing.assert_close(actual[r], expected, rtol=2e-2, atol=2e-2)


@requires_amx_qsa
def test_qsa_amx_dense_to_sparse_boundary_transition() -> None:
    """Verify seamless KV cache sharing as a request grows past token_topk=2048."""
    torch.manual_seed(42)
    num_heads, num_kv_heads, head_dim = 16, 2, 256
    group_size = num_heads // num_kv_heads
    block_size = 128
    compress_ratio = 4
    token_topk = 2048
    block_topk = token_topk // compress_ratio
    total_len = 2060
    num_blocks = math.ceil(total_len / block_size)

    k_all = torch.randn(total_len, num_kv_heads, head_dim, dtype=torch.bfloat16)
    v_all = torch.randn(total_len, num_kv_heads, head_dim, dtype=torch.bfloat16)
    kv_cache = torch.zeros(
        num_blocks, num_kv_heads, block_size, 2 * head_dim, dtype=torch.bfloat16
    )
    impl = Qwen4ExpQSACPUAttentionImpl(num_heads, head_dim, num_kv_heads, "bfloat16")
    block_table = torch.arange(num_blocks, dtype=torch.int32).view(1, -1)

    # Prefill 2040 tokens (<= 2048 -> dense AMX CPU_ATTN)
    prefill_len = 2040
    impl.do_kv_cache_update(
        torch.nn.Module(),
        k_all[:prefill_len],
        v_all[:prefill_len],
        kv_cache,
        torch.arange(prefill_len, dtype=torch.int64),
    )

    k_rep = k_all.repeat_interleave(group_size, dim=1).float()
    v_rep = v_all.repeat_interleave(group_size, dim=1).float()
    scale = head_dim**-0.5

    # Step decode from 2040 -> 2060 crossing 2048.
    for pos in range(prefill_len, total_len):
        cur_seq_len = pos + 1
        impl.do_kv_cache_update(
            torch.nn.Module(),
            k_all[pos : pos + 1],
            v_all[pos : pos + 1],
            kv_cache,
            torch.tensor([pos], dtype=torch.int64),
        )
        q = torch.randn(1, num_heads, head_dim, dtype=torch.bfloat16)
        out = torch.empty_like(q)
        seq_lens = torch.tensor([cur_seq_len], dtype=torch.int32)
        q_start = torch.tensor([0, 1], dtype=torch.int32)

        if cur_seq_len <= token_topk:
            sched = cpu_ops.cpu_attn_get_scheduler_metadata(
                num_reqs=1,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                seq_lens=seq_lens,
                dtype=torch.bfloat16,
                query_start_loc=q_start,
                causal=True,
                sliding_window_size=-1,
                isa="amx",
                enable_kv_split=True,
                dynamic_causal=None,
                kv_cache_dtype="bfloat16",
            )
            meta = Qwen4ExpQSACPUMetadata(
                num_actual_tokens=1,
                max_query_len=1,
                block_table=block_table,
                slot_mapping=torch.tensor([pos], dtype=torch.int64),
                max_seq_len=cur_seq_len,
                seq_lens=seq_lens,
                query_start_loc=q_start,
                scheduler_metadata=sched,
            )
            impl.forward_dense(torch.nn.Module(), q, kv_cache, meta, out)
            expected_idx = torch.arange(cur_seq_len, dtype=torch.long)
        else:
            vis_blocks = cur_seq_len // compress_ratio
            sel = torch.arange(vis_blocks - block_topk, vis_blocks, dtype=torch.int32)
            block_indices = sel.view(1, block_topk)
            meta = Qwen4ExpQSACPUMetadata(
                num_actual_tokens=1,
                max_query_len=1,
                block_table=block_table,
                slot_mapping=torch.tensor([pos], dtype=torch.int64),
                max_seq_len=cur_seq_len,
                seq_lens=seq_lens,
            )
            impl.forward_sparse_amx(
                torch.nn.Module(),
                q,
                kv_cache,
                meta,
                out,
                block_indices=block_indices,
                token_to_req=torch.zeros(1, dtype=torch.int32),
                query_positions=torch.tensor([pos], dtype=torch.int64),
                seq_lens=seq_lens,
                compress_ratio=compress_ratio,
            )
            toks: list[int] = []
            for b in sel.tolist():
                toks.extend(range(b * compress_ratio, (b + 1) * compress_ratio))
            tail_start = (cur_seq_len // compress_ratio) * compress_ratio
            toks.extend(range(tail_start, cur_seq_len))
            expected_idx = torch.tensor(toks, dtype=torch.long)

        scores = torch.einsum("hd,khd->hk", q[0].float(), k_rep[expected_idx]) * scale
        probs = torch.softmax(scores, dim=-1)
        expected = torch.einsum("hk,khd->hd", probs, v_rep[expected_idx]).bfloat16()
        torch.testing.assert_close(out[0], expected, rtol=2e-2, atol=2e-2)
