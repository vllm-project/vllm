# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import pytest
import torch

from vllm import _cpu_ops as cpu_ops
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
from vllm.models.qwen4_exp.common import qsa_indexer
from vllm.models.qwen4_exp.cpu.ops.qsa import (
    qsa_compress_groups_with_ratio,
    qsa_select_paged_blocks,
    qsa_store_cache_rows,
)
from vllm.models.qwen4_exp.cpu.qsa import (
    Qwen4ExpQSACPUAttentionImpl,
    Qwen4ExpQSACPUMetadata,
)
from vllm.models.qwen4_exp.cpu.qsa_indexer import apply_qsa_rope
from vllm.platforms import current_platform
from vllm.v1.attention.backend import CommonAttentionMetadata

if torch.cpu._is_amx_tile_supported():
    torch.cpu._init_amx()

pytestmark = pytest.mark.skipif(
    not current_platform.is_cpu(),
    reason="Qwen4Exp CPU QSA tests require a CPU platform",
)
requires_amx_qsa = pytest.mark.skipif(
    not (
        torch.cpu._is_amx_tile_supported()
        and hasattr(torch.ops._C, "paged_mqa_logits_cpu")
        and hasattr(torch.ops._C, "topk_transform_512_cpu")
        and hasattr(torch.ops._C, "qsa_sparse_attention_cpu")
        and hasattr(torch.ops._C, "qsa_store_cache_rows_cpu")
        and hasattr(torch.ops._C, "qsa_compress_groups_cpu")
    ),
    reason="C++ AVX-512/AMX QSA kernels are not available on this host",
)


def _qsa_mqa_paged_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    compress_ratio: int,
    max_blocks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    page_size = k_cache.shape[1]
    scale = q.shape[2] ** -0.5
    rows = q.shape[0]
    logits = torch.full((rows, max_blocks), float("-inf"), dtype=torch.float32)
    vis_out = torch.zeros(rows, dtype=torch.int32)
    qf = q.float()
    kf = k_cache[:, :, 0, :].float()
    for r in range(rows):
        req = int(token_to_req[r].item())
        if req < 0 or req >= seq_lens.shape[0]:
            continue
        vis = min(
            max_blocks,
            (int(query_positions[r].item()) + 1) // compress_ratio,
            int(seq_lens[req].item()) // compress_ratio,
        )
        vis = max(vis, 0)
        vis_out[r] = vis
        for c in range(vis):
            phys_page = int(page_table[req, c // page_size].item())
            if phys_page < 0:
                continue
            k_vec = kf[phys_page, c % page_size]
            logits[r, c] = torch.relu(qf[r] @ k_vec).sum() * scale
    return logits, vis_out


def _sparse_attn_reference(
    query_row: torch.Tensor,
    k_rep: torch.Tensor,
    v_rep: torch.Tensor,
    token_indices: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    scores = torch.einsum("hd,khd->hk", query_row.float(), k_rep[token_indices]) * scale
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("hk,khd->hd", probs, v_rep[token_indices]).bfloat16()


def test_qsa_metadata_cpu_fallback() -> None:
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


@requires_amx_qsa
@pytest.mark.parametrize(
    ("use_rope_cache", "head_dim"),
    [(False, 4), (True, 128)],
    ids=["1d-d4", "mrope-d128-packed"],
)
def test_qsa_cpu_streaming_compression_and_cache_store(
    use_rope_cache: bool,
    head_dim: int,
) -> None:
    torch.manual_seed(3 + head_dim)
    ring_capacity = 8 if use_rope_cache else 4
    raw_keys = torch.randn(6, 1, head_dim, dtype=torch.bfloat16)
    if use_rope_cache:
        # Mirror QSARawKeyCache packed layout (non-contiguous stride(1)).
        packed = torch.zeros(1, ring_capacity, 1, head_dim * 2 + 24, dtype=torch.uint8)
        state_cache = packed[..., : head_dim * 2].view(torch.bfloat16)
        rope_cache = packed[..., head_dim * 2 :].view(torch.int64)
        assert state_cache.stride(1) == head_dim + 12
        assert rope_cache.stride(1) == head_dim // 4 + 3
        rope_cache[0, 0, 0] = torch.tensor([10, 20, 30], dtype=torch.int64)
        rope_cache[0, 1, 0] = torch.tensor([11, 21, 31], dtype=torch.int64)
        raw_positions: torch.Tensor | None = (
            torch.stack(
                [torch.arange(12, 18), torch.arange(22, 28), torch.arange(32, 38)],
                dim=1,
            )
            .to(torch.int64)
            .unsqueeze(1)
            .contiguous()
        )
    else:
        state_cache = torch.zeros(1, ring_capacity, 1, head_dim, dtype=torch.bfloat16)
        rope_cache = None
        raw_positions = None
    state_cache[0, 0, 0] = -2
    state_cache[0, 1, 0] = -1

    block_table = torch.tensor([[0]], dtype=torch.int32)
    token_to_req = torch.zeros(6, dtype=torch.int32)
    query_start_loc = torch.tensor([0, 6], dtype=torch.int32)
    logical_positions = torch.arange(2, 8, dtype=torch.int64)

    # Empty completion case (all -1 compressed slots).
    empty_pooled, empty_pos, empty_slots = qsa_compress_groups_with_ratio(
        raw_keys,
        raw_positions,
        state_cache,
        block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        torch.full((6,), -1, dtype=torch.int64),
        compress_ratio=4,
        rope_cache=rope_cache,
    )
    assert empty_pooled.shape == (0, 1, head_dim)
    assert empty_pos.shape == (0, 3)
    assert empty_slots.shape == (0,)

    compressed_slots = torch.full((6,), -1, dtype=torch.int64)
    compressed_slots[[1, 5]] = torch.tensor([0, 1])
    pooled, first_positions, out_slots = qsa_compress_groups_with_ratio(
        raw_keys,
        raw_positions,
        state_cache,
        block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        compress_ratio=4,
        rope_cache=rope_cache,
    )
    assert out_slots.tolist() == [0, 1]
    assert pooled.shape == (2, 1, head_dim)
    assert first_positions.shape == (2, 3)

    expected_first = (
        torch.stack(
            (state_cache[0, 0, 0], state_cache[0, 1, 0], raw_keys[0, 0], raw_keys[1, 0])
        )
        .float()
        .mean(0)
    )
    torch.testing.assert_close(pooled[0, 0], expected_first.bfloat16())
    torch.testing.assert_close(
        pooled[1, 0], raw_keys[2:6, 0].float().mean(0).bfloat16()
    )

    if use_rope_cache:
        assert rope_cache is not None and raw_positions is not None
        assert first_positions[0].tolist() == [10, 20, 30]
        assert first_positions[1].tolist() == [14, 24, 34]
        slots = torch.arange(2, 8, dtype=torch.int64)
        qsa_store_cache_rows(state_cache, slots, raw_keys)
        qsa_store_cache_rows(rope_cache, slots, raw_positions)
        torch.testing.assert_close(state_cache[0, 2, 0], raw_keys[0, 0])
        torch.testing.assert_close(state_cache[0, 7, 0], raw_keys[5, 0])
        assert rope_cache[0, 2, 0].tolist() == [12, 22, 32]
        assert rope_cache[0, 7, 0].tolist() == [17, 27, 37]

        # Exercise parallel paths (num_rows > 256, num_valid > 64).
        n_par = 320
        rk_par = torch.randn(n_par, 1, head_dim, dtype=torch.bfloat16)
        c_slots = torch.full((n_par,), -1, dtype=torch.int64)
        c_slots[3::4] = torch.arange(n_par // 4, dtype=torch.int64)
        p_par, fp_par, s_par = qsa_compress_groups_with_ratio(
            rk_par,
            None,
            torch.zeros(1, 4, 1, head_dim, dtype=torch.bfloat16),
            block_table,
            torch.zeros(n_par, dtype=torch.int32),
            torch.tensor([0, n_par], dtype=torch.int32),
            torch.arange(n_par, dtype=torch.int64),
            c_slots,
            compress_ratio=4,
            rope_cache=None,
        )
        assert s_par.tolist() == list(range(n_par // 4))
        assert fp_par[:, 0].tolist() == list(range(0, n_par, 4))
        expected_par = rk_par.view(n_par // 4, 4, head_dim).float().mean(1).bfloat16()
        torch.testing.assert_close(p_par[:, 0], expected_par)
        dst_cache = torch.zeros(1, n_par, 1, head_dim, dtype=torch.bfloat16)
        qsa_store_cache_rows(dst_cache, torch.arange(n_par, dtype=torch.int64), rk_par)
        torch.testing.assert_close(dst_cache[0, :, 0], rk_par[:, 0])
    else:
        assert first_positions[:, 0].tolist() == [0, 4]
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


@requires_amx_qsa
def test_qsa_cpu_kv_cache_update_handles_padded_kv_and_negative_slots() -> None:
    torch.manual_seed(5)
    num_heads, num_kv_heads, head_dim, block_size = 4, 2, 32, 32
    impl = Qwen4ExpQSACPUAttentionImpl(num_heads, head_dim, num_kv_heads, "bfloat16")
    kv_cache = torch.zeros(
        2, num_kv_heads, block_size, 2 * head_dim, dtype=torch.bfloat16
    )
    key = torch.randn(5, num_kv_heads, head_dim, dtype=torch.bfloat16)
    value = torch.randn(5, num_kv_heads, head_dim, dtype=torch.bfloat16)
    # 3 slots covering padded key/value (5 rows) and a negative padding slot.
    slot_mapping = torch.tensor([0, -1, 1], dtype=torch.int64)
    impl.do_kv_cache_update(torch.nn.Module(), key, value, kv_cache, slot_mapping)

    # Read back slots 0 and 1 via dense AMX attention to verify VNNI packing.
    query = torch.randn(1, num_heads, head_dim, dtype=torch.bfloat16)
    seq_lens = torch.tensor([2], dtype=torch.int32)
    q_start = torch.tensor([0, 1], dtype=torch.int32)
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
        enable_kv_split=False,
        dynamic_causal=None,
        kv_cache_dtype="bfloat16",
    )
    out = torch.empty_like(query)
    meta = Qwen4ExpQSACPUMetadata(
        num_actual_tokens=1,
        max_query_len=1,
        block_table=torch.tensor([[0]], dtype=torch.int32),
        slot_mapping=torch.tensor([1], dtype=torch.int64),
        max_seq_len=2,
        seq_lens=seq_lens,
        query_start_loc=q_start,
        scheduler_metadata=sched,
    )
    impl.forward_dense(torch.nn.Module(), query, kv_cache, meta, out)

    k_valid = torch.stack((key[0], key[2]), dim=0).repeat_interleave(2, dim=1).float()
    v_valid = (
        torch.stack((value[0], value[2]), dim=0).repeat_interleave(2, dim=1).float()
    )
    expected = _sparse_attn_reference(
        query[0], k_valid, v_valid, torch.tensor([0, 1]), head_dim**-0.5
    )
    torch.testing.assert_close(out[0], expected, rtol=2e-2, atol=2e-2)
    assert torch.count_nonzero(kv_cache[1]) == 0


@requires_amx_qsa
@pytest.mark.parametrize(
    "indexer_dtype",
    [torch.bfloat16, torch.float8_e4m3fn],
    ids=["bf16", "fp8"],
)
def test_qsa_select_paged_blocks_cpu_parity(indexer_dtype: torch.dtype) -> None:
    torch.manual_seed(11)
    page_size = 288  # non-power-of-2 Mamba-aligned compressed page size (1152 // 4)
    compress_ratio = 4
    num_heads, head_dim = 4, 128
    seq_lens = torch.tensor([1024, 2048, 3600], dtype=torch.int32)
    max_blocks = int(seq_lens.max().item()) // compress_ratio
    pages_per_req = math.ceil(max_blocks / page_size)
    num_pages = pages_per_req * len(seq_lens) + 2

    k_cache = torch.randn(num_pages, page_size, 1, head_dim, dtype=torch.bfloat16).to(
        indexer_dtype
    )
    page_table = torch.tensor(
        [
            [2, -1, -1, -1],
            [0, 3, -1, -1],
            [1, 4, 5, 6],
        ],
        dtype=torch.int32,
    )
    token_to_req = torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32)
    query_positions = torch.tensor([1023, 2047, 500, 2048, 3599], dtype=torch.int64)
    q = torch.randn(len(token_to_req), num_heads, head_dim, dtype=torch.bfloat16).to(
        indexer_dtype
    )

    if indexer_dtype == torch.float8_e4m3fn:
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

    ref_logits, ref_vis = _qsa_mqa_paged_reference(
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        seq_lens,
        compress_ratio,
        max_blocks,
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

    # Exercise end-to-end qsa_select_paged_blocks dispatch (<=512 & >512 blocks).
    selected = qsa_select_paged_blocks(
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        seq_lens,
        token_topk=2048,
        compress_ratio=compress_ratio,
    )
    for r in range(len(token_to_req)):
        vis = int(ref_vis[r].item())
        row_scores = cpp_logits[r, :vis]
        finite_idx = torch.nonzero(torch.isfinite(row_scores), as_tuple=False).flatten()
        k = min(512, finite_idx.numel())
        if k == finite_idx.numel():
            expected_set = sorted(finite_idx.tolist())
        else:
            vals, idx = torch.topk(row_scores, k, largest=True, sorted=True)
            expected_set = sorted(idx[torch.isfinite(vals)].tolist())
        assert selected[r, :k].tolist() == expected_set
        assert all(x == -1 for x in selected[r, k:].tolist())

    # Verify exact-tie breaking in topk_transform_512_cpu raw-only mode.
    scores = ref_logits.clone()
    scores[2, :10] = 999.0
    out_raw = torch.empty((len(token_to_req), 512), dtype=torch.int32)
    cpu_ops.topk_transform_512_cpu(scores, ref_vis, None, None, 0, out_raw)
    assert out_raw[2, :10].tolist() == list(range(10))

    with pytest.raises(ValueError, match="divisible by ratio"):
        qsa_select_paged_blocks(
            q[:1],
            k_cache,
            page_table,
            token_to_req[:1],
            query_positions[:1],
            seq_lens,
            token_topk=4,
            compress_ratio=0,
        )


@requires_amx_qsa
@pytest.mark.parametrize("group_size", [8, 12], ids=["qwen4_g8", "qwen38_g12"])
@pytest.mark.parametrize("seq_len", [64, 2049], ids=lambda n: f"seq{n}")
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
    slot_mapping = torch.arange(seq_len, dtype=torch.int64)
    impl.do_kv_cache_update(torch.nn.Module(), k_all, v_all, kv_cache, slot_mapping)

    q_positions = torch.tensor(
        sorted({0, min(5, seq_len - 1), seq_len // 2, seq_len - 1}), dtype=torch.int64
    )
    num_q = q_positions.numel()
    query = torch.randn(num_q, num_heads, head_dim, dtype=torch.bfloat16)
    token_to_req = torch.zeros(num_q, dtype=torch.int32)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32)
    block_table = torch.arange(num_blocks, dtype=torch.int32).view(1, -1)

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
        expected = _sparse_attn_reference(
            query[r], k_rep, v_rep, torch.tensor(toks, dtype=torch.long), scale
        )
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
    total_len = 2053
    num_blocks = math.ceil(total_len / block_size)

    k_all = torch.randn(total_len, num_kv_heads, head_dim, dtype=torch.bfloat16)
    v_all = torch.randn(total_len, num_kv_heads, head_dim, dtype=torch.bfloat16)
    kv_cache = torch.zeros(
        num_blocks, num_kv_heads, block_size, 2 * head_dim, dtype=torch.bfloat16
    )
    impl = Qwen4ExpQSACPUAttentionImpl(num_heads, head_dim, num_kv_heads, "bfloat16")
    block_table = torch.arange(num_blocks, dtype=torch.int32).view(1, -1)

    prefill_len = 2046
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
    check_lens = {2047, 2048, 2049, 2052}

    for pos in range(prefill_len, total_len):
        cur_seq_len = pos + 1
        impl.do_kv_cache_update(
            torch.nn.Module(),
            k_all[pos : pos + 1],
            v_all[pos : pos + 1],
            kv_cache,
            torch.tensor([pos], dtype=torch.int64),
        )
        if cur_seq_len not in check_lens:
            continue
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

        expected = _sparse_attn_reference(q[0], k_rep, v_rep, expected_idx, scale)
        torch.testing.assert_close(out[0], expected, rtol=2e-2, atol=2e-2)
