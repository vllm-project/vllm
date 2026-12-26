# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for MiniMax M3 sparse prefill attention kernels."""

import sys
from functools import partial

import pytest
import torch

from tests.v1.attention.utils import dense_kv_cache_views
from vllm import _custom_ops as ops
from vllm.config import CacheConfig
from vllm.config.cache import _layout_from_name
from vllm.models.minimax_m3.common.ops.index_topk import (
    minimax_m3_index_decode,
    minimax_m3_index_score,
    minimax_m3_index_topk,
)
from vllm.models.minimax_m3.common.ops.sparse_attn import (
    _FP8_DTYPES,
    minimax_m3_sparse_attn,
    minimax_m3_sparse_attn_decode,
)
from vllm.models.minimax_m3.common.sparse_attention import (
    MiniMaxM3SparseTritonImpl,
    minimax_m3_rebase_slots_to_page16,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends.utils import record_kv_cache_layout
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayout,
    MLAAttentionSpec,
    compute_layer_kv_cache_shape_bytes,
    get_kv_quant_mode,
)

if not (current_platform.is_cuda() or current_platform.is_rocm()):
    pytest.skip(
        "MiniMax M3 attention kernels require CUDA or ROCm.",
        allow_module_level=True,
    )


PREFILL_KERNELS = [pytest.param(minimax_m3_sparse_attn, id="scalar")]
if current_platform.is_cuda() and current_platform.is_device_capability_family(90):
    from vllm.models.minimax_m3.nvidia.ops.sparse_prefill import (
        minimax_m3_sparse_attn as minimax_m3_sparse_attn_tiled,
    )

    PREFILL_KERNELS.append(pytest.param(minimax_m3_sparse_attn_tiled, id="query_tiled"))


@pytest.fixture
def kv_layout(request) -> KVCacheLayout:
    """Resolve the requested layout name (legacy NHD/HND aliases included)."""
    return _layout_from_name(request.param)


def _layer_stride_order(layout: KVCacheLayout, ndim: int) -> tuple[int, ...]:
    """Per-layer physical stride order for the given layout; the 3-dim
    indexer side cache (H=1) is contiguous, so identity."""
    if ndim == 3:
        return (0, 1, 2)
    stride_order = layout.layer_view_order
    assert len(stride_order) == ndim
    return stride_order


def _main_spec() -> AttentionSpec:
    return AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_DIM,
        head_size_v=HEAD_DIM,
        dtype=DTYPE,
    )


def _main_kv_logical_shape(num_pages: int) -> tuple[int, ...]:
    """Standardized per-layer logical shape [B, H, N, C] for the main cache,
    derived the same way the production allocator does."""
    shape_bytes = compute_layer_kv_cache_shape_bytes(_main_spec(), num_pages)
    return (*shape_bytes[:-1], shape_bytes[-1] // DTYPE.itemsize)


def _allocate_main_kv_via_contract(
    num_pages: int, layout: KVCacheLayout, device: torch.device | str = "cuda"
) -> torch.Tensor:
    """Build the main KV cache exactly as the production allocator does for the
    given layout: allocate the physical (permuted) tensor, then expose the
    inverse-permuted logical [B, H, N, C] view the backend sees."""
    logical_shape = _main_kv_logical_shape(num_pages)
    stride_order = _layer_stride_order(layout, len(logical_shape))
    physical_shape = tuple(logical_shape[i] for i in stride_order)
    inv_order = [stride_order.index(i) for i in range(len(stride_order))]
    raw = torch.randn(physical_shape, device=device, dtype=DTYPE)
    return raw.permute(*inv_order)


NUM_Q_HEADS = 32
NUM_KV_HEADS = 2
HEAD_DIM = 128
BLOCK_SIZE = 128
DTYPE = torch.bfloat16
SM_SCALE = HEAD_DIM**-0.5
TOPK = 16


@pytest.mark.parametrize(
    (
        "num_reqs",
        "head_dim",
        "query_dtype",
        "cache_dtype",
        "is_gfx950",
        "expected",
    ),
    [
        (19, 128, torch.bfloat16, torch.bfloat16, True, (16, False)),
        (20, 128, torch.bfloat16, torch.bfloat16, True, (32, True)),
        (32, 128, torch.bfloat16, torch.bfloat16, True, (32, True)),
        (33, 128, torch.bfloat16, torch.bfloat16, True, (16, True)),
        (64, 128, torch.bfloat16, torch.bfloat16, True, (16, True)),
        (65, 128, torch.bfloat16, torch.bfloat16, True, (4, False)),
        (20, 128, torch.bfloat16, torch.bfloat16, False, (16, False)),
        (20, 64, torch.bfloat16, torch.bfloat16, True, (16, False)),
        (20, 128, torch.float16, torch.bfloat16, True, (16, False)),
        (20, 128, torch.bfloat16, torch.float16, True, (16, False)),
    ],
)
def test_amd_decode_score_split_launch_policy(
    num_reqs: int,
    head_dim: int,
    query_dtype: torch.dtype,
    cache_dtype: torch.dtype,
    is_gfx950: bool,
    expected: tuple[int, bool],
):
    from vllm.models.minimax_m3.amd.ops.index_topk import (
        _decode_score_split_launch_policy,
    )

    assert (
        _decode_score_split_launch_policy(
            num_reqs,
            head_dim,
            query_dtype,
            cache_dtype,
            is_gfx950=is_gfx950,
        )
        == expected
    )


@pytest.mark.parametrize("num_reqs", range(1, 12))
def test_amd_balanced_decode_score_mapping_exact_coverage(num_reqs: int):
    from vllm.models.minimax_m3.amd.ops.index_topk import (
        _decode_score_program_budget,
    )

    budget = _decode_score_program_budget(
        num_reqs,
        128,
        torch.bfloat16,
        torch.bfloat16,
        is_gfx950=True,
    )
    assert budget is not None
    patterns = (
        (0,) * num_reqs,
        tuple((request * 7919 + 17) % 65535 for request in range(num_reqs)),
        (65534,) * num_reqs,
    )
    for request_blocks in patterns:
        width = max(1, (sum(request_blocks) + budget - 1) // budget)
        grid = budget + len(request_blocks) - 1
        intervals = []
        for request, blocks in enumerate(request_blocks):
            programs = (blocks + width - 1) // width
            for local_program in range(programs):
                begin = local_program * width
                intervals.append((request, begin, min(begin + width, blocks)))

        assert len(intervals) <= grid
        by_request: list[list[tuple[int, int]]] = [[] for _ in request_blocks]
        for request, begin, end in intervals:
            assert 0 <= request < len(request_blocks)
            assert 0 <= begin < end <= request_blocks[request]
            by_request[request].append((begin, end))
        for blocks, request_intervals in zip(
            request_blocks,
            by_request,
            strict=True,
        ):
            cursor = 0
            for begin, end in request_intervals:
                assert begin == cursor
                cursor = end
            assert cursor == blocks


@pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="MiniMax-M3 balanced decode score is ROCm-only",
)
@pytest.mark.parametrize(
    (
        "num_reqs",
        "max_block",
        "num_idx_heads",
        "decode_query_len",
        "max_decode_query_len",
        "init_blocks",
        "local_blocks",
    ),
    [
        (1, 37, 1, 1, 1, 1, 0),
        (8, 37, 1, 1, 4, 2, 1),
        (9, 37, 1, 4, 4, 0, 2),
        (11, 37, 1, 3, 5, 1, 3),
        (1, 37, 2, 1, 1, 2, 0),
        (8, 37, 2, 1, 4, 0, 1),
        (9, 37, 2, 4, 4, 1, 2),
        (11, 37, 2, 3, 5, 2, 3),
        (1, 37, 4, 1, 1, 0, 0),
        (8, 37, 4, 1, 4, 1, 1),
        (9, 37, 4, 4, 4, 2, 2),
        (11, 37, 4, 3, 5, 0, 3),
        (20, 65, 1, 4, 4, 1, 3),
        (36, 65, 1, 4, 4, 2, 2),
        (64, 65, 1, 4, 4, 0, 1),
    ],
)
def test_amd_optimized_decode_score_bitwise_and_graph_replay(
    num_reqs: int,
    max_block: int,
    num_idx_heads: int,
    decode_query_len: int,
    max_decode_query_len: int,
    init_blocks: int,
    local_blocks: int,
):
    from vllm.models.minimax_m3.amd.ops.index_topk import (
        _decode_index_score_balanced_kernel,
        _decode_index_score_kernel,
        _decode_score_program_budget,
        _decode_score_split_launch_policy,
    )

    set_random_seed(0)
    head_dim = 128
    block_size_q = 1 << (max_decode_query_len - 1).bit_length()
    score_stride = (max_block + 15) // 16 * 16
    num_pages = num_reqs * max_block
    block_table = torch.arange(
        num_pages,
        device="cuda",
        dtype=torch.int32,
    ).reshape(num_reqs, max_block)
    idx_q = torch.randn(
        (num_reqs * decode_query_len, num_idx_heads, head_dim),
        device="cuda",
        dtype=torch.bfloat16,
    )
    index_kv_cache = torch.randn(
        (num_pages, BLOCK_SIZE, head_dim),
        device="cuda",
        dtype=torch.bfloat16,
    )
    seq_lens = torch.empty(num_reqs, device="cuda", dtype=torch.int32)
    deployed_score = torch.empty(
        (num_idx_heads, num_reqs * decode_query_len, score_stride),
        device="cuda",
        dtype=torch.float32,
    )
    optimized_score = torch.empty_like(deployed_score)
    budget = _decode_score_program_budget(
        num_reqs,
        head_dim,
        idx_q.dtype,
        index_kv_cache.dtype,
        is_gfx950=True,
    )
    optimized_chunks = None
    if budget is None:
        optimized_chunks, use_high_batch_config = _decode_score_split_launch_policy(
            num_reqs,
            head_dim,
            idx_q.dtype,
            index_kv_cache.dtype,
            is_gfx950=True,
        )
        assert use_high_batch_config
    target = max(1, min(256, 512 // num_reqs))
    deployed_chunks = 1 << (target.bit_length() - 1)

    def launch_deployed() -> None:
        _decode_index_score_kernel[(num_reqs, deployed_chunks)](
            idx_q,
            index_kv_cache,
            deployed_score,
            block_table,
            seq_lens,
            seq_lens,
            num_idx_heads,
            head_dim,
            init_blocks,
            local_blocks,
            decode_query_len,
            idx_q.stride(0),
            idx_q.stride(1),
            idx_q.stride(2),
            index_kv_cache.stride(0),
            index_kv_cache.stride(1),
            index_kv_cache.stride(2),
            deployed_score.stride(0),
            deployed_score.stride(1),
            deployed_score.stride(2),
            block_table.stride(0),
            BLOCK_SIZE_K=BLOCK_SIZE,
            BLOCK_SIZE_Q=block_size_q,
            num_kv_chunks=deployed_chunks,
            USE_PDL=False,
            VARLEN=False,
        )

    def launch_optimized() -> None:
        if budget is not None:
            _decode_index_score_balanced_kernel[(budget + num_reqs - 1,)](
                idx_q,
                index_kv_cache,
                optimized_score,
                block_table,
                seq_lens,
                seq_lens,
                num_idx_heads,
                head_dim,
                init_blocks,
                local_blocks,
                num_reqs,
                budget,
                decode_query_len,
                idx_q.stride(0),
                idx_q.stride(1),
                idx_q.stride(2),
                index_kv_cache.stride(0),
                index_kv_cache.stride(1),
                index_kv_cache.stride(2),
                optimized_score.stride(0),
                optimized_score.stride(1),
                optimized_score.stride(2),
                block_table.stride(0),
                BLOCK_SIZE_K=BLOCK_SIZE,
                BLOCK_SIZE_Q=block_size_q,
                VARLEN=False,
                num_warps=2,
                num_stages=1,
            )
        else:
            assert optimized_chunks is not None
            _decode_index_score_kernel[(num_reqs, optimized_chunks)](
                idx_q,
                index_kv_cache,
                optimized_score,
                block_table,
                seq_lens,
                seq_lens,
                num_idx_heads,
                head_dim,
                init_blocks,
                local_blocks,
                decode_query_len,
                idx_q.stride(0),
                idx_q.stride(1),
                idx_q.stride(2),
                index_kv_cache.stride(0),
                index_kv_cache.stride(1),
                index_kv_cache.stride(2),
                optimized_score.stride(0),
                optimized_score.stride(1),
                optimized_score.stride(2),
                block_table.stride(0),
                BLOCK_SIZE_K=BLOCK_SIZE,
                BLOCK_SIZE_Q=block_size_q,
                num_kv_chunks=optimized_chunks,
                USE_PDL=False,
                VARLEN=False,
                num_warps=2,
                num_stages=1,
            )

    def score_masks(
        expected_seq_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query_offsets = torch.arange(decode_query_len, device="cuda")
        kv_lens = torch.clamp(
            expected_seq_lens[:, None] - decode_query_len + query_offsets + 1,
            min=0,
        )
        query_blocks = (kv_lens + BLOCK_SIZE - 1) // BLOCK_SIZE
        block_ids = torch.arange(score_stride, device="cuda")
        topk_mask = block_ids[None, :] < query_blocks.reshape(-1, 1)
        request_blocks = query_blocks.max(dim=1).values
        write_mask = (
            block_ids[None, :]
            < request_blocks.repeat_interleave(decode_query_len)[:, None]
        )
        return write_mask, topk_mask

    def packed_keys(score: torch.Tensor, live: torch.Tensor) -> torch.Tensor:
        normalized = torch.where(torch.isnan(score), -1e30, score)
        normalized = torch.where(normalized == 0.0, 0.0, normalized)
        bits = normalized.contiguous().view(torch.int32).to(torch.int64)
        bits &= 0xFFFFFFFF
        ordered = bits ^ torch.where(
            bits >> 31 != 0,
            0xFFFFFFFF,
            0x80000000,
        )
        index = torch.arange(score_stride, device="cuda") + 1
        keys = (1 << 48) | (ordered << 16) | (0xFFFF - index)
        return torch.where(live, keys, 0)

    def assert_exact(expected_seq_lens: torch.Tensor) -> None:
        write_mask, topk_mask = score_masks(expected_seq_lens)
        write_mask = write_mask.unsqueeze(0).expand_as(deployed_score)
        topk_mask = topk_mask.unsqueeze(0)
        deployed = deployed_score
        optimized = optimized_score
        assert torch.equal(
            deployed[write_mask].contiguous().view(torch.int32),
            optimized[write_mask].contiguous().view(torch.int32),
        )
        assert torch.isnan(deployed[~write_mask]).all()
        assert torch.isnan(optimized[~write_mask]).all()
        deployed_keys = packed_keys(deployed, topk_mask)
        optimized_keys = packed_keys(optimized, topk_mask)
        assert torch.equal(deployed_keys, optimized_keys)
        deployed_topk = torch.topk(deployed_keys, 16, dim=-1, sorted=True)
        optimized_topk = torch.topk(optimized_keys, 16, dim=-1, sorted=True)
        assert torch.equal(deployed_topk.values, optimized_topk.values)
        assert torch.equal(deployed_topk.indices, optimized_topk.indices)

    uniform = torch.full(
        (num_reqs,),
        max_block * BLOCK_SIZE,
        device="cuda",
        dtype=torch.int32,
    )
    one_active = torch.zeros(num_reqs, device="cuda", dtype=torch.int32)
    one_active[0] = max(1, max_block // 2) * BLOCK_SIZE
    patterns = [uniform, one_active]
    non_aligned = torch.tensor(
        [(max_block - 1) * BLOCK_SIZE + request % 3 + 1 for request in range(num_reqs)],
        device="cuda",
        dtype=torch.int32,
    )
    patterns.append(non_aligned)

    seq_lens.copy_(uniform)
    deployed_score.fill_(float("nan"))
    optimized_score.fill_(float("nan"))
    launch_deployed()
    launch_optimized()
    assert_exact(uniform)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch_optimized()
    addresses = (
        seq_lens.data_ptr(),
        optimized_score.data_ptr(),
        block_table.data_ptr(),
        index_kv_cache.data_ptr(),
    )
    for pattern in patterns:
        seq_lens.copy_(pattern)
        deployed_score.fill_(float("nan"))
        optimized_score.fill_(float("nan"))
        launch_deployed()
        graph.replay()
        assert_exact(pattern)
        assert addresses == (
            seq_lens.data_ptr(),
            optimized_score.data_ptr(),
            block_table.data_ptr(),
            index_kv_cache.data_ptr(),
        )


@pytest.mark.parametrize(
    ("kv_cache_dtype", "expected_dtype"),
    [
        ("fp8", current_platform.fp8_dtype()),
        ("fp8_e4m3", current_platform.fp8_dtype()),
        (
            "fp8_e5m2",
            torch.float8_e5m2fnuz
            if current_platform.is_fp8_fnuz()
            else torch.float8_e5m2,
        ),
    ],
)
def test_sparse_impl_uses_platform_fp8_dtype(
    kv_cache_dtype: str,
    expected_dtype: torch.dtype,
):
    impl = MiniMaxM3SparseTritonImpl(
        num_heads=NUM_Q_HEADS,
        head_size=HEAD_DIM,
        scale=SM_SCALE,
        num_kv_heads=NUM_KV_HEADS,
        kv_cache_dtype=kv_cache_dtype,
        topk_blocks=TOPK,
        sparse_block_size=BLOCK_SIZE,
    )
    assert impl.kv_cache_fp8_dtype == expected_dtype


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2,
        torch.float8_e5m2fnuz,
    ],
)
def test_sparse_kernels_recognize_fp8_dtypes(dtype: torch.dtype):
    assert dtype in _FP8_DTYPES


# Index top-k kernels.
def _reference_index_block_scores(
    idx_q: torch.Tensor,
    index_kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    q_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    init_blocks: int,
    local_blocks: int,
    sm_scale: float = 1.0,
) -> tuple[torch.Tensor, list[int]]:
    """Per-query block scores [num_idx_heads, total_q, max_blocks] (-inf past
    each query's causal range; init/local blocks forced high) and the number of
    causally visible blocks per query."""
    total_q, num_idx_heads, _ = idx_q.shape
    max_blocks = (int(seq_lens.max()) + BLOCK_SIZE - 1) // BLOCK_SIZE
    scores = torch.full(
        (num_idx_heads, total_q, max_blocks),
        -float("inf"),
        device=idx_q.device,
        dtype=torch.float32,
    )
    num_valid: list[int] = []

    q_start = 0
    for req_id, (q_len, seq_len, prefix_len) in enumerate(
        zip(q_lens.tolist(), seq_lens.tolist(), prefix_lens.tolist())
    ):
        q_end = q_start + q_len
        q = idx_q[q_start:q_end]
        num_blocks = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
        pages = block_table[req_id, :num_blocks]
        k = index_kv_cache[pages].reshape(num_blocks * BLOCK_SIZE, -1)
        score = sm_scale * torch.einsum("qhd,kd->hqk", q.float(), k.float())

        q_pos = prefix_len + torch.arange(q_len, device=idx_q.device)
        k_pos = torch.arange(k.shape[0], device=idx_q.device)
        score.masked_fill_(k_pos[None, :] > q_pos[:, None], -float("inf"))
        score = score.reshape(num_idx_heads, q_len, num_blocks, BLOCK_SIZE)
        score_tensor = score.max(dim=3).values

        valid_blocks = (q_pos + BLOCK_SIZE) // BLOCK_SIZE
        for local_q, num_valid_blocks in enumerate(valid_blocks.tolist()):
            end = min(init_blocks, num_valid_blocks)
            score_tensor[:, local_q, :end] = 1e30
            start = max(0, num_valid_blocks - local_blocks)
            score_tensor[:, local_q, start:num_valid_blocks] = 1e29
            num_valid.append(num_valid_blocks)
        scores[:, q_start:q_end, :num_blocks] = score_tensor
        q_start = q_end

    return scores, num_valid


def _reference_index_topk(
    idx_q: torch.Tensor,
    index_kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    q_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    sm_scale: float = 1.0,
) -> torch.Tensor:
    scores, num_valid = _reference_index_block_scores(
        idx_q,
        index_kv_cache,
        block_table,
        q_lens,
        seq_lens,
        prefix_lens,
        init_blocks,
        local_blocks,
        sm_scale,
    )
    num_idx_heads, total_q, _ = scores.shape
    out = torch.full(
        (num_idx_heads, total_q, topk), -1, device=idx_q.device, dtype=torch.int32
    )
    for token, num_valid_blocks in enumerate(num_valid):
        k = min(topk, num_valid_blocks)
        out[:, token, :k] = scores[:, token].topk(k, dim=1).indices
    return out


def _assert_topk_matches_reference_scores(
    actual: torch.Tensor,
    scores: torch.Tensor,
    num_valid: list[int],
    topk: int,
    atol: float = 1e-2,
    rtol: float = 1e-3,
) -> None:
    """Check each row selects a top-k of the reference block scores.

    Blocks may differ from the reference selection only when their scores tie
    the k-th best score within tolerance, since reduced-precision MFMA (e.g.
    xf32 for fp32 inputs on gfx942) can reorder near-equal blocks.
    """
    actual = actual.cpu()
    scores = scores.cpu()
    for token, num_valid_blocks in enumerate(num_valid):
        k = min(topk, num_valid_blocks)
        for h in range(scores.shape[0]):
            row = actual[h, token].tolist()
            assert row[k:] == [-1] * (topk - k), (h, token, row)
            selected = set(row[:k])
            assert len(selected) == k, (h, token, row)
            assert all(0 <= b < num_valid_blocks for b in selected), (h, token, row)
            row_scores = scores[h, token, :num_valid_blocks]
            kth = row_scores.topk(k).values[-1].item()
            tol = atol + rtol * abs(kth)
            for b in range(num_valid_blocks):
                s = row_scores[b].item()
                if b in selected:
                    assert s >= kth - tol, (h, token, b, s, kth)
                else:
                    assert s <= kth + tol, (h, token, b, s, kth)


def _assert_topk_indices_equal_unordered(
    actual: torch.Tensor,
    expected: torch.Tensor,
) -> None:
    """Compare selected sparse blocks without requiring a deterministic order."""
    assert actual.shape == expected.shape
    actual_flat = actual.cpu().reshape(-1, actual.shape[-1]).tolist()
    expected_flat = expected.cpu().reshape(-1, expected.shape[-1]).tolist()
    for actual_row, expected_row in zip(actual_flat, expected_flat):
        assert set(actual_row) == set(expected_row)


def _reference_decode_index_score(
    idx_q: torch.Tensor,
    index_kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    decode_query_len: int,
    score_block_stride: int,
) -> torch.Tensor:
    total_q, num_idx_heads, _ = idx_q.shape
    out = torch.full(
        (num_idx_heads, total_q, score_block_stride),
        -float("inf"),
        device=idx_q.device,
        dtype=torch.float32,
    )
    for req_id, seq_len in enumerate(seq_lens.tolist()):
        num_blocks = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
        token_start = req_id * decode_query_len
        q = idx_q[token_start : token_start + decode_query_len].float()
        pages = block_table[req_id, :num_blocks]
        k = index_kv_cache[pages].reshape(num_blocks * BLOCK_SIZE, -1).float()
        score = torch.einsum("qhd,kd->hqk", q, k)
        q_pos = (
            seq_len
            - decode_query_len
            + torch.arange(decode_query_len, device=idx_q.device)
        )
        k_pos = torch.arange(k.shape[0], device=idx_q.device)
        score.masked_fill_(k_pos[None, :] > q_pos[:, None], -float("inf"))
        out[:, token_start : token_start + decode_query_len, :num_blocks] = (
            score.reshape(num_idx_heads, decode_query_len, num_blocks, BLOCK_SIZE)
            .max(dim=3)
            .values
        )
    return out


# 3600: 29 blocks over 12 splits of 3, so the last busy split has 2 blocks.
@pytest.mark.parametrize("prefix_len", [1024, 3600])
@pytest.mark.parametrize("device_capability", [80, 90, 120])
def test_prefill_index_topk_correctness(monkeypatch, prefix_len, device_capability):
    monkeypatch.setattr(
        current_platform,
        "is_device_capability",
        lambda cap, *_: device_capability == cap[0] * 10 + cap[1],
    )
    monkeypatch.setattr(
        current_platform,
        "is_device_capability_family",
        lambda cap, *_: device_capability // 10 == cap // 10,
    )
    topk = 6
    init_blocks = 0
    local_blocks = 1
    num_idx_heads = 2
    head_dim = 16
    q_lens = torch.tensor((4, 3), device="cuda", dtype=torch.int32)
    prefix_lens = torch.tensor((0, prefix_len), device="cuda", dtype=torch.int32)
    seq_lens = prefix_lens + q_lens
    batch = q_lens.numel()
    max_seq_len = seq_lens.max().item()
    max_blocks = (max_seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_pages = batch * max_blocks

    cu_seqlens = torch.zeros(batch + 1, device="cuda", dtype=torch.int32)
    cu_seqlens[1:] = q_lens.cumsum(0)
    block_table = torch.randperm(num_pages, device="cuda", dtype=torch.int32).reshape(
        batch, max_blocks
    )
    idx_q = torch.ones(q_lens.sum().item(), num_idx_heads, head_dim, device="cuda")
    index_kv_cache = torch.empty(num_pages, BLOCK_SIZE, head_dim, device="cuda")
    for req_id in range(batch):
        for block_id in range(max_blocks):
            page = block_table[req_id, block_id]
            index_kv_cache[page].fill_(block_id + 1)

    score = minimax_m3_index_score(
        idx_q,
        index_kv_cache,
        block_table,
        cu_seqlens,
        seq_lens,
        prefix_lens,
        max_query_len=q_lens.max().item(),
        max_seq_len=max_seq_len,
        num_kv_heads=num_idx_heads,
    )
    actual = minimax_m3_index_topk(
        score,
        cu_seqlens,
        prefix_lens,
        max_query_len=q_lens.max().item(),
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
    )
    expected = _reference_index_topk(
        idx_q,
        index_kv_cache,
        block_table,
        q_lens,
        seq_lens,
        prefix_lens,
        topk,
        init_blocks,
        local_blocks,
    )
    _assert_topk_indices_equal_unordered(actual, expected)


# MSA indexer (SM100): fmha_sm100 OnlyScore for the per-block scores, then the
# Triton minimax_m3_index_topk for selection (no sparse_topk_select). Uses a
# deterministic construction (idx_q == 1, distinct e4m3-exact per-block values)
# so scores are strictly monotonic in the block id -> exact top-k agreement.
def _fmha_indexer_topk(
    idx_q: torch.Tensor,  # [total_q, H, 128] bf16/e4m3
    index_cache: torch.Tensor,  # [num_pages, 128, 128] bf16/e4m3
    block_table: torch.Tensor,
    q_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    sm_scale: float,
    topk: int,
) -> torch.Tensor:
    """Replicate MiniMaxM3IndexerMSAImpl's score path (single decode/prefill side)."""
    from vllm.third_party.fmha_sm100.api import _fmha_sm100, _fmha_sm100_plan

    num_idx_heads, head_dim = idx_q.shape[1], idx_q.shape[2]
    nvp = [(s + 127) // 128 for s in seq_lens.tolist()]
    kv_indices = torch.cat([block_table[r, : nvp[r]] for r in range(len(nvp))]).to(
        torch.int32
    )

    qo = q_lens.cpu().to(torch.int32)
    kv = seq_lens.cpu().to(torch.int32)
    plan = _fmha_sm100_plan(
        qo,
        kv,
        num_idx_heads,
        num_kv_heads=1,
        qo_offset=kv - qo,
        page_size=128,
        output_maxscore=True,
        causal=True,
        num_kv_splits=1,
    )
    k_pages = index_cache.view(index_cache.shape[0], 1, 128, head_dim)
    _, max_score = _fmha_sm100(
        idx_q,
        k_pages,
        k_pages,
        plan,
        kv_indices=kv_indices,
        output_o=False,
        output_maxscore=True,
        sm_scale=sm_scale,
    )

    batch = q_lens.numel()
    cu = torch.zeros(batch + 1, dtype=torch.int32, device=idx_q.device)
    cu[1:] = q_lens.to(torch.int32).cumsum(0)
    # max_score [H, k_tiles, total_q] -> transpose to [H, total_q, k_tiles].
    return minimax_m3_index_topk(
        max_score.transpose(1, 2),
        cu,
        prefix_lens.to(torch.int32),
        int(q_lens.max()),
        topk,
        0,  # init_blocks
        0,  # local_blocks
    )


# e4m3-exact, strictly-increasing per-block values: with idx_q == 1 (also exact)
# the per-block scores are exact and distinct in BOTH bf16 and e4m3, so the fp8
# score path selects the same top-k as the reference (no quantization ties).
_E4M3_EXACT_VALUES = [
    *range(1, 17),  # 1..16  (step 1)
    *range(18, 33, 2),  # 18..32 (step 2)
    *range(36, 65, 4),  # 36..64 (step 4)
    *range(72, 129, 8),  # 72..128 (step 8)
]


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="fmha_sm100 indexer requires SM100 (Blackwell).",
)
@pytest.mark.parametrize("index_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    ("q_lens", "prefix_lens"),
    [
        ((4, 3), (2048, 2560)),  # prefill: every token sees >= 16 causal blocks
        ((1, 1, 1), (2048, 3000, 4096)),  # decode: one query token per request
    ],
)
def test_fmha_sm100_indexer_matches_reference(q_lens, prefix_lens, index_dtype):
    torch.manual_seed(0)
    num_idx_heads, head_dim = 4, HEAD_DIM
    device = "cuda"

    q_lens_t = torch.tensor(q_lens, device=device, dtype=torch.int32)
    prefix_lens_t = torch.tensor(prefix_lens, device=device, dtype=torch.int32)
    seq_lens = prefix_lens_t + q_lens_t
    batch = len(q_lens)
    max_blocks = (int(seq_lens.max()) + BLOCK_SIZE - 1) // BLOCK_SIZE
    assert max_blocks <= len(_E4M3_EXACT_VALUES)
    num_pages = batch * max_blocks
    block_table = torch.randperm(num_pages, device=device, dtype=torch.int32).reshape(
        batch, max_blocks
    )

    idx_q = torch.ones(
        int(q_lens_t.sum()), num_idx_heads, head_dim, device=device, dtype=index_dtype
    )
    index_cache = torch.empty(
        num_pages, BLOCK_SIZE, head_dim, device=device, dtype=index_dtype
    )
    for r in range(batch):
        for b in range(max_blocks):
            index_cache[block_table[r, b]] = float(_E4M3_EXACT_VALUES[b])

    sm_scale = head_dim**-0.5
    actual = _fmha_indexer_topk(
        idx_q,
        index_cache,
        block_table,
        q_lens_t,
        seq_lens,
        prefix_lens_t,
        sm_scale,
        TOPK,
    )
    expected = _reference_index_topk(
        idx_q,
        index_cache,
        block_table,
        q_lens_t,
        seq_lens,
        prefix_lens_t,
        TOPK,
        init_blocks=0,
        local_blocks=0,
        sm_scale=sm_scale,
    )
    _assert_topk_indices_equal_unordered(actual, expected)


# Full impl-level parity: drive both MiniMaxM3IndexerMSAImpl (fmha/CuteDSL score
# + unified top-k) and MiniMaxM3IndexerTritonImpl through their real metadata
# builders on the SAME CommonAttentionMetadata + index cache, and assert the
# selected blocks agree. This exercises all the metadata the impl/kernels consume
# (decode/prefill split, cu_seqlens_q rebasing, prefix_lens, kv_indices gather,
# decode_pages split) -- a metadata bug on either side shifts the causal window
# or the block->page mapping and breaks the comparison.
@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="fmha_sm100 indexer requires SM100 (Blackwell).",
)
@pytest.mark.parametrize("topk", [16])
@pytest.mark.parametrize("index_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_msa_indexer_impl_matches_triton(topk, index_dtype, monkeypatch):
    import vllm.models.minimax_m3.common.indexer as indexer_mod
    from tests.v1.attention.utils import (
        BatchSpec,
        create_common_attn_metadata,
        create_vllm_config,
    )
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.models.minimax_m3.common.indexer import (
        MiniMaxM3IndexerTritonImpl,
        MiniMaxM3IndexerTritonMetadataBuilder,
    )
    from vllm.models.minimax_m3.nvidia.indexer_msa import (
        MiniMaxM3IndexerMSAImpl,
        MiniMaxM3IndexerMSAMetadataBuilder,
    )

    torch.manual_seed(0)
    device = torch.device("cuda")
    num_idx_heads, head_dim = 4, HEAD_DIM
    # TP=1: avoid requiring an initialized distributed group in a unit test.
    monkeypatch.setattr(indexer_mod, "get_tensor_model_parallel_world_size", lambda: 1)

    vllm_config = create_vllm_config(
        block_size=BLOCK_SIZE, max_model_len=8192, max_num_batched_tokens=8192
    )
    vllm_config.model_config.hf_config.index_n_heads = num_idx_heads

    # Decode-first mixed batch: 2 decode reqs (q_len 1) then 2 prefill reqs. Long
    # prefixes so every token sees > TOPK causal blocks (non-trivial selection).
    batch = BatchSpec(seq_lens=[2305, 2561, 2624, 2720], query_lens=[1, 1, 64, 96])
    common = create_common_attn_metadata(
        batch, BLOCK_SIZE, device, arange_block_indices=True
    )
    num_tokens = batch.compute_num_tokens()
    # Absolute token positions; the MSA builder derives per-token causal page
    # counts from them.
    common.positions = torch.cat(
        [
            torch.arange(s - q, s, device=device, dtype=torch.int64)
            for s, q in zip(batch.seq_lens, batch.query_lens)
        ]
    )

    # Deterministic index cache: distinct, monotonic per-logical-block values so
    # the top-k is unambiguous (both kernels pick the same blocks, no fp ties).
    block_table = common.block_table_tensor
    num_pages = int(block_table.max().item()) + 1
    index_cache = torch.zeros(
        num_pages, BLOCK_SIZE, head_dim, device=device, dtype=index_dtype
    )
    for r, seq_len in enumerate(batch.seq_lens):
        for b in range((seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE):
            index_cache[block_table[r, b]] = float(b + 1)
    index_q = torch.ones(
        num_tokens, num_idx_heads * head_dim, device=device, dtype=index_dtype
    )

    spec = MLAAttentionSpec(
        block_size=BLOCK_SIZE, num_kv_heads=1, head_size=head_dim, dtype=DTYPE
    )
    impl_kwargs = dict(
        num_kv_heads=num_idx_heads,
        scale=head_dim**-0.5,
        topk_blocks=topk,
        sparse_block_size=BLOCK_SIZE,
        num_index_heads=num_idx_heads,
        index_head_dim=head_dim,
        init_blocks=0,
        local_blocks=0,
    )

    with set_current_vllm_config(vllm_config):
        msa_impl = MiniMaxM3IndexerMSAImpl(prefix="idx_msa", **impl_kwargs)
        triton_impl = MiniMaxM3IndexerTritonImpl(prefix="idx_triton", **impl_kwargs)
        msa_builder = MiniMaxM3IndexerMSAMetadataBuilder(
            spec, [msa_impl.index_cache.prefix], vllm_config, device
        )
        triton_builder = MiniMaxM3IndexerTritonMetadataBuilder(
            spec, [triton_impl.index_cache.prefix], vllm_config, device
        )

    # Both impls score against the same index keys.
    msa_impl.index_cache.kv_cache = index_cache
    triton_impl.index_cache.kv_cache = index_cache

    # Exercise the shared persistent top-k buffer for BOTH impls: each must write
    # decode ([:nd]) and prefill ([nd:]) into its token-major buffer and (Triton
    # only) return views. Separate buffers so the two forwards don't clobber.
    nd = sum(q for q in batch.query_lens if q <= 1)
    msa_impl.topk_indices_buffer = torch.full(
        (num_tokens, num_idx_heads, topk), -2, dtype=torch.int32, device=device
    )
    triton_impl.topk_indices_buffer = torch.full(
        (num_tokens, num_idx_heads, topk), -2, dtype=torch.int32, device=device
    )

    attn_metadata = {
        msa_impl.index_cache.prefix: msa_builder.build(0, common),
        triton_impl.index_cache.prefix: triton_builder.build(0, common),
    }
    with set_forward_context(attn_metadata, vllm_config):
        msa_decode, msa_prefill = msa_impl(index_q)
        tri_decode, tri_prefill = triton_impl(index_q)

    # MSA's return is vestigial; the attend reads its buffer directly.
    assert msa_decode is None and msa_prefill is None
    assert tri_decode is not None and tri_prefill is not None
    _assert_topk_indices_equal_unordered(
        msa_impl.topk_indices_buffer[:num_tokens],
        triton_impl.topk_indices_buffer[:num_tokens],
    )
    # Triton's decode/prefill outputs are views into its persistent buffer.
    buf_htk = triton_impl.topk_indices_buffer.transpose(0, 1)
    assert tri_decode.data_ptr() == buf_htk[:, :nd, :].data_ptr()
    assert tri_prefill.data_ptr() == buf_htk[:, nd:, :].data_ptr()


def _reference_aiter_sparse_table(
    topk: torch.Tensor,
    page16_block_table: torch.Tensor,
    row_req_id: list[int],
    row_pos: list[int],
    num_kv_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Page table and context the AITER top-k emits for the sparse attend.

    One row per (token, kv head), head minor; index head `h` drives kv head
    `h`. Full blocks keep their top-k order and the query's own block goes
    last, since only it is partially visible.
    """
    pages_per_block = BLOCK_SIZE // 16
    num_tokens = topk.shape[1]
    sparse_bt = torch.zeros(
        num_tokens * num_kv_heads, TOPK * pages_per_block, dtype=torch.int32
    )
    sparse_ctx = torch.zeros(num_tokens * num_kv_heads, dtype=torch.int32)
    topk_cpu = topk.cpu().tolist()
    page16_cpu = page16_block_table.cpu().tolist()
    for n, (req_id, pos) in enumerate(zip(row_req_id, row_pos)):
        self_block = pos // BLOCK_SIZE
        for kv_head in range(num_kv_heads):
            selected = [b for b in topk_cpu[kv_head][n] if 0 <= b <= self_block]
            full = [b for b in selected if b < self_block]
            row = n * num_kv_heads + kv_head
            for slot, block in enumerate(full + [b for b in selected if b not in full]):
                base = page16_cpu[req_id][block] * pages_per_block * num_kv_heads
                for j in range(pages_per_block):
                    sparse_bt[row, slot * pages_per_block + j] = (
                        base + kv_head + j * num_kv_heads
                    )
            if len(full) < len(selected):
                sparse_ctx[row] = (
                    len(full) * BLOCK_SIZE + pos + 1 - self_block * BLOCK_SIZE
                )
            else:
                sparse_ctx[row] = min(len(selected) * BLOCK_SIZE, pos + 1)
    return sparse_bt, sparse_ctx


# ROCm counterpart of test_msa_indexer_impl_matches_triton.
@pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="The AITER MSA indexer is ROCm-only.",
)
@pytest.mark.parametrize("num_idx_heads", [1, 2])
@pytest.mark.parametrize(("init_blocks", "local_blocks"), [(0, 0), (1, 2)])
def test_aiter_indexer_impl_matches_reference(
    num_idx_heads, init_blocks, local_blocks, monkeypatch
):
    import vllm.models.minimax_m3.amd.indexer_msa as indexer_msa_mod
    import vllm.models.minimax_m3.common.indexer as indexer_mod
    from tests.v1.attention.utils import (
        BatchSpec,
        create_common_attn_metadata,
        create_vllm_config,
    )
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.models.minimax_m3.amd.indexer_msa import (
        MiniMaxM3IndexerMSAImpl,
        MiniMaxM3IndexerMSAMetadataBuilder,
    )
    from vllm.models.minimax_m3.amd.ops.sparse_pa import (
        PAGES_PER_SPARSE_BLOCK,
        minimax_m3_rebase_block_table_to_page16,
    )

    monkeypatch.setattr(
        indexer_msa_mod, "_minimax_m3_aiter_sparse_pa_requested", lambda: True
    )
    if reason := indexer_msa_mod.msa_indexer_unsupported_reason(
        topk_blocks=TOPK,
        sparse_block_size=BLOCK_SIZE,
        num_index_heads=num_idx_heads,
        index_head_dim=HEAD_DIM,
        indexer_kv_dtype="fp8",
        max_model_len=8192,
    ):
        pytest.skip(f"AITER MSA indexer unavailable: {reason}")

    set_random_seed(0)
    device = torch.device("cuda")
    monkeypatch.setattr(indexer_mod, "get_tensor_model_parallel_world_size", lambda: 1)

    vllm_config = create_vllm_config(
        block_size=BLOCK_SIZE, max_model_len=8192, max_num_batched_tokens=8192
    )
    vllm_config.model_config.hf_config.index_n_heads = num_idx_heads
    vllm_config.model_config.hf_config.index_block_size = BLOCK_SIZE

    # Decode-first mixed batch; two rows see fewer than TOPK blocks.
    batch = BatchSpec(
        seq_lens=[300, 4097, 5000, 2624, 200], query_lens=[1, 1, 1, 64, 200]
    )
    common = create_common_attn_metadata(
        batch, BLOCK_SIZE, device, arange_block_indices=True
    )
    num_tokens = batch.compute_num_tokens()
    common.positions = torch.cat(
        [
            torch.arange(s - q, s, device=device, dtype=torch.int64)
            for s, q in zip(batch.seq_lens, batch.query_lens)
        ]
    )
    index_bt = common.block_table_tensor
    num_pages = index_bt.numel()
    index_bt.copy_(
        torch.randperm(num_pages, device=device, dtype=torch.int32).view_as(index_bt)
    )
    # A distinct attend table catches a top-k resolved through the index table.
    attn_bt = torch.flip(index_bt, dims=(1,)) + num_pages
    page16_bt = minimax_m3_rebase_block_table_to_page16(attn_bt)

    # e4m3-exact, unique block scores make the fp8 top-k deterministic.
    index_cache = torch.zeros(
        num_pages, BLOCK_SIZE, HEAD_DIM, device=device, dtype=torch.float8_e4m3fn
    )
    values = torch.tensor(_E4M3_EXACT_VALUES, dtype=torch.float32)
    for r, seq_len in enumerate(batch.seq_lens):
        num_blocks = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
        assert num_blocks <= len(values)
        perm = values[torch.randperm(len(values))]
        for b in range(num_blocks):
            index_cache[index_bt[r, b]] = float(perm[b])
    head_sign = torch.tensor([(-1.0) ** h for h in range(num_idx_heads)])
    index_q = (
        head_sign.view(1, num_idx_heads, 1)
        .expand(num_tokens, num_idx_heads, HEAD_DIM)
        .to(device=device, dtype=torch.float8_e4m3fn)
    )

    spec = MLAAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=HEAD_DIM,
        dtype=torch.float8_e4m3fn,
    )
    rows = num_tokens * num_idx_heads
    topk_buf = torch.full(
        (num_idx_heads, num_tokens, TOPK), -2, dtype=torch.int32, device=device
    )
    sparse_bt = torch.full(
        (rows, TOPK * PAGES_PER_SPARSE_BLOCK), -27182, dtype=torch.int32, device=device
    )
    sparse_ctx = torch.full((rows,), -27182, dtype=torch.int32, device=device)
    with set_current_vllm_config(vllm_config):
        impl = MiniMaxM3IndexerMSAImpl(
            num_kv_heads=num_idx_heads,
            scale=HEAD_DIM**-0.5,
            topk_blocks=TOPK,
            sparse_block_size=BLOCK_SIZE,
            num_index_heads=num_idx_heads,
            index_head_dim=HEAD_DIM,
            prefix="idx_aiter",
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            indexer_kv_dtype="fp8",
            topk_indices_buffer=topk_buf,
        )
        builder = MiniMaxM3IndexerMSAMetadataBuilder(
            spec, [impl.index_cache.prefix], vllm_config, device
        )
    impl.index_cache.kv_cache = index_cache
    impl.sparse_bt_buffer = sparse_bt
    impl.sparse_ctx_buffer = sparse_ctx

    md = builder.build(0, common)
    nd = md.num_decode_tokens
    assert md.num_decodes == 3 and nd == 3
    with set_forward_context({impl.index_cache.prefix: md}, vllm_config):
        decode_topk, prefill_topk = impl(
            index_q.view(num_tokens, -1),
            decode_page16_block_table=page16_bt[: md.num_decodes],
            prefill_page16_block_table=page16_bt[md.num_decodes :],
        )
    torch.accelerator.synchronize()

    assert decode_topk is not None and prefill_topk is not None
    assert decode_topk.data_ptr() == topk_buf[:, :nd].data_ptr()
    assert prefill_topk.data_ptr() == topk_buf[:, nd:].data_ptr()

    q_lens = torch.tensor(batch.query_lens, device=device, dtype=torch.int32)
    seq_lens = torch.tensor(batch.seq_lens, device=device, dtype=torch.int32)
    expected = _reference_index_topk(
        index_q,
        index_cache,
        index_bt,
        q_lens,
        seq_lens,
        seq_lens - q_lens,
        TOPK,
        init_blocks,
        local_blocks,
    )
    _assert_topk_indices_equal_unordered(topk_buf, expected)

    row_req_id = [r for r, q in enumerate(batch.query_lens) for _ in range(q)]
    expected_bt, expected_ctx = _reference_aiter_sparse_table(
        topk_buf, page16_bt, row_req_id, common.positions.tolist(), num_idx_heads
    )
    assert torch.equal(sparse_bt.cpu(), expected_bt)
    assert torch.equal(sparse_ctx.cpu(), expected_ctx)


def _run_indexer_impl_pair(
    vllm_config, device, common, index_cache, index_q, impl_kwargs, specs
):
    """Construct, wire, and run indexer impls on the same metadata; each spec
    is (impl_cls, builder_cls, prefix, topk_indices_buffer). Returns the impls
    and their forward results, in spec order."""
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context

    kv_spec = MLAAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=impl_kwargs["index_head_dim"],
        dtype=DTYPE,
    )
    impls, builders = [], []
    with set_current_vllm_config(vllm_config):
        for impl_cls, builder_cls, prefix, _ in specs:
            impl = impl_cls(prefix=prefix, **impl_kwargs)
            impls.append(impl)
            builders.append(
                builder_cls(kv_spec, [impl.index_cache.prefix], vllm_config, device)
            )
    attn_metadata = {}
    for impl, builder, (_, _, _, buf) in zip(impls, builders, specs):
        impl.index_cache.kv_cache = index_cache
        impl.topk_indices_buffer = buf
        attn_metadata[impl.index_cache.prefix] = builder.build(0, common)
    with set_forward_context(attn_metadata, vllm_config):
        results = [impl(index_q) for impl in impls]
    return impls, results


def _has_flashinfer_msa_platform() -> bool:
    from vllm.utils.flashinfer import has_flashinfer_msa, has_flashinfer_msa_sm90

    if current_platform.is_device_capability(90):
        return has_flashinfer_msa_sm90()
    return current_platform.is_device_capability_family(120) and has_flashinfer_msa()


def _skip_if_sm90_needs_fp8(dtype: torch.dtype) -> None:
    # The SM90 kernels read fp8 E4M3 index and main caches only.
    if current_platform.is_device_capability(90) and dtype != torch.float8_e4m3fn:
        pytest.skip("FlashInfer MSA on SM90 requires an fp8 E4M3 cache.")


# The SM90 / SM120 / SM121 FlashInfer indexer must match the Triton impl when
# driven through the real metadata builders. The short decode request covers
# the -1 clamp; local_blocks=1 covers the local-window bias, with cache values
# decreasing by block id so the window never wins on score alone.
@pytest.mark.skipif(
    not _has_flashinfer_msa_platform(),
    reason="FlashInfer MSA indexer requires SM90 or SM120/SM121 and "
    "flashinfer.msa_ops.",
)
@pytest.mark.parametrize("local_blocks", [0, 1])
@pytest.mark.parametrize("index_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_flashinfer_indexer_impl_matches_triton(local_blocks, index_dtype, monkeypatch):
    _skip_if_sm90_needs_fp8(index_dtype)
    import vllm.models.minimax_m3.common.indexer as indexer_mod
    from tests.v1.attention.utils import (
        BatchSpec,
        create_common_attn_metadata,
        create_vllm_config,
    )
    from vllm.models.minimax_m3.common.indexer import (
        MiniMaxM3IndexerTritonImpl,
        MiniMaxM3IndexerTritonMetadataBuilder,
    )
    from vllm.models.minimax_m3.nvidia.indexer_flashinfer import (
        MiniMaxM3IndexerFlashInferImpl,
        MiniMaxM3IndexerFlashInferMetadataBuilder,
    )

    torch.manual_seed(0)
    device = torch.device("cuda")
    num_idx_heads, head_dim, topk = 4, HEAD_DIM, TOPK
    # TP=1: avoid requiring an initialized distributed group in a unit test.
    monkeypatch.setattr(indexer_mod, "get_tensor_model_parallel_world_size", lambda: 1)

    vllm_config = create_vllm_config(
        block_size=BLOCK_SIZE, max_model_len=8192, max_num_batched_tokens=8192
    )
    vllm_config.model_config.hf_config.index_n_heads = num_idx_heads

    # Decode-first mixed batch: one short and one long decode request, then
    # two prefill requests whose prefixes exceed topk causal blocks.
    batch = BatchSpec(seq_lens=[300, 2561, 2624, 2720], query_lens=[1, 1, 64, 96])
    common = create_common_attn_metadata(
        batch, BLOCK_SIZE, device, arange_block_indices=True
    )
    num_tokens = batch.compute_num_tokens()
    # The production model runner always provides positions; the test helper
    # does not.
    common.positions = torch.cat(
        [
            torch.arange(s - q, s, dtype=torch.int64, device=device)
            for s, q in zip(batch.seq_lens, batch.query_lens)
        ]
    )

    # Distinct e4m3-exact per-block values, decreasing with the block id.
    block_table = common.block_table_tensor
    num_pages = int(block_table.max().item()) + 1
    max_blocks = (max(batch.seq_lens) + BLOCK_SIZE - 1) // BLOCK_SIZE
    assert max_blocks <= len(_E4M3_EXACT_VALUES)
    index_cache = torch.zeros(
        num_pages, BLOCK_SIZE, head_dim, device=device, dtype=index_dtype
    )
    for r, seq_len in enumerate(batch.seq_lens):
        for b in range((seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE):
            index_cache[block_table[r, b]] = float(
                _E4M3_EXACT_VALUES[max_blocks - 1 - b]
            )
    index_q = torch.ones(
        num_tokens, num_idx_heads * head_dim, device=device, dtype=index_dtype
    )

    impl_kwargs = dict(
        num_kv_heads=num_idx_heads,
        scale=head_dim**-0.5,
        topk_blocks=topk,
        sparse_block_size=BLOCK_SIZE,
        num_index_heads=num_idx_heads,
        index_head_dim=head_dim,
        init_blocks=0,
        local_blocks=local_blocks,
    )

    (fi_impl, triton_impl), _ = _run_indexer_impl_pair(
        vllm_config,
        device,
        common,
        index_cache,
        index_q,
        impl_kwargs,
        [
            (
                MiniMaxM3IndexerFlashInferImpl,
                MiniMaxM3IndexerFlashInferMetadataBuilder,
                "idx_fi",
                torch.full(
                    (num_tokens, num_idx_heads, topk),
                    -2,
                    dtype=torch.int32,
                    device=device,
                ),
            ),
            (
                MiniMaxM3IndexerTritonImpl,
                MiniMaxM3IndexerTritonMetadataBuilder,
                "idx_triton",
                torch.full(
                    (num_tokens, num_idx_heads, topk),
                    -2,
                    dtype=torch.int32,
                    device=device,
                ),
            ),
        ],
    )

    _assert_topk_indices_equal_unordered(
        fi_impl.topk_indices_buffer, triton_impl.topk_indices_buffer
    )


# NVFP4 index cache: MSA Q8KV4 decode on packed pages, FP8 gather + Q8KV8
# prefill. SM107 decode keeps exact FP16 products; the other paths round to E4M3.
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_NVFP4_PAGE_WIDTH = HEAD_DIM // 2 + HEAD_DIM // 16
_requires_q8_indexer = pytest.mark.skipif(
    not (
        current_platform.is_device_capability(100)
        or current_platform.is_device_capability(103)
        or current_platform.is_device_capability(107)
    ),
    reason="The MSA Q8KV4/Q8KV8 indexers require SM100, SM103 or SM107.",
)


def _random_nvfp4_index_pages(
    num_pages: int, scale_max: float = 0.5, page_pad: int = 0
) -> torch.Tensor:
    """`[num_pages, 128, 72]` uint8 pages: random E2M1 codes, then E4M3 scales."""
    data_bytes = BLOCK_SIZE * HEAD_DIM // 2
    page_bytes = BLOCK_SIZE * _NVFP4_PAGE_WIDTH
    raw = torch.zeros(
        num_pages, page_bytes + page_pad, dtype=torch.uint8, device="cuda"
    )
    raw[:, :data_bytes] = torch.randint(
        0, 256, (num_pages, data_bytes), dtype=torch.uint8, device="cuda"
    )
    scale = torch.rand(num_pages, page_bytes - data_bytes, device="cuda") * scale_max
    raw[:, data_bytes:page_bytes] = scale.to(torch.float8_e4m3fn).view(torch.uint8)
    return raw[:, :page_bytes].view(num_pages, BLOCK_SIZE, _NVFP4_PAGE_WIDTH)


def _dequant_nvfp4_index_pages(
    pages: torch.Tensor, *, exact_fp16: bool = False
) -> torch.Tensor:
    """Reference keys: E4M3 by default; exact FP16 products for SM107 decode."""
    num_pages = pages.shape[0]
    flat = pages.reshape(num_pages, -1)
    data = flat[:, : BLOCK_SIZE * HEAD_DIM // 2].view(num_pages, BLOCK_SIZE, -1)
    scale = flat[:, BLOCK_SIZE * HEAD_DIM // 2 :].view(torch.float8_e4m3fn)
    codes = torch.stack((data & 0xF, data >> 4), dim=-1).reshape(
        num_pages, BLOCK_SIZE, HEAD_DIM
    )
    magnitude = torch.tensor(_E2M1_VALUES, device="cuda")[(codes & 7).long()]
    value = torch.where(codes >= 8, -magnitude, magnitude)
    value = value * scale.float().view(num_pages, BLOCK_SIZE, -1).repeat_interleave(
        16, dim=-1
    )
    if exact_fp16:
        return value.to(torch.float16)
    return value.clamp_(-448.0, 448.0).to(torch.float8_e4m3fn)


@_requires_q8_indexer
@pytest.mark.parametrize("use_qmul4", [False, True])
@pytest.mark.parametrize("scale_max", [0.5, 448.0])
def test_gather_nvfp4_index_k_fp8_bitwise(
    scale_max: float, use_qmul4: bool, monkeypatch
):
    """Each request's leading pages land at its compact offset, bit-identical
    to the reference dequant (incl. saturation), and nothing else is written,
    on both the QMUL4 and the fp32 dequant paths."""
    import vllm.models.minimax_m3.nvidia.ops.gather_nvfp4_index_k as gather_mod
    from vllm.models.minimax_m3.nvidia.ops.gather_nvfp4_index_k import (
        minimax_m3_gather_nvfp4_index_k_fp8,
    )

    if use_qmul4 and not gather_mod._qmul4_supported(0):
        pytest.skip("Triton's Blackwell ptxas emits PTX older than 9.4 (no QMUL4).")
    monkeypatch.setattr(gather_mod, "_qmul4_supported", lambda _: use_qmul4)

    torch.manual_seed(0)
    num_physical = 40
    kv = _random_nvfp4_index_pages(num_physical, scale_max, page_pad=32)
    block_table = torch.randperm(num_physical, device="cuda", dtype=torch.int32)[
        :36
    ].view(3, 12)
    num_pages = torch.tensor([5, 0, 12], dtype=torch.int32, device="cuda")
    page_offsets = torch.cumsum(num_pages, 0, dtype=torch.int32) - num_pages
    total = int(num_pages.sum())
    out = torch.full((total + 1, BLOCK_SIZE, HEAD_DIM), 1.0, device="cuda").to(
        torch.float8_e4m3fn
    )

    minimax_m3_gather_nvfp4_index_k_fp8(
        kv, block_table, num_pages, page_offsets, 12, out
    )

    expected = _dequant_nvfp4_index_pages(kv)
    for req, (count, offset) in enumerate(
        zip(num_pages.tolist(), page_offsets.tolist())
    ):
        pages = block_table[req, :count].long()
        assert torch.equal(
            out[offset : offset + count].view(torch.uint8),
            expected[pages].view(torch.uint8),
        )
    assert torch.all(out[total].float() == 1.0)


def _assert_forced_tail_topk(
    actual: torch.Tensor, scores: torch.Tensor, lengths: torch.Tensor
) -> None:
    """Check the Q8 top-k contract on `[rows, 16]` output.

    `scores[row, :lengths[row] - 1]` are the reference history-page scores.
    Rows with <= 16 candidates are `0 .. length - 1` then `-1`. Longer rows
    hold 15 distinct history pages, then the local page. The ranked pages must
    be the top 15 up to the kernel's 16-bit score-key quantization.
    """
    actual = actual.long()
    rows, max_pages = scores.shape
    cols = torch.arange(TOPK, device=actual.device)
    short = lengths <= TOPK
    expected_short = torch.where(cols < lengths[:, None], cols, -1)
    assert torch.equal(actual[short], expected_short[short])

    long_rows = (~short).nonzero().flatten()
    if long_rows.numel() == 0:
        return
    actual, scores, lengths = actual[long_rows], scores[long_rows], lengths[long_rows]
    assert torch.equal(actual[:, -1], lengths - 1)
    ranked = actual[:, :-1]
    assert torch.all((ranked >= 0) & (ranked < (lengths - 1)[:, None]))
    assert torch.all(ranked.sort(dim=1).values.diff(dim=1) > 0)
    valid = torch.arange(max_pages, device=scores.device) < (lengths - 1)[:, None]
    history = scores.masked_fill(~valid, float("-inf"))
    high = history.amax(dim=1)
    low = scores.masked_fill(~valid, float("inf")).amin(dim=1)
    tol = 1.5 * (high - low) / 65534.0 + 1e-5 * high.abs()
    threshold = history.topk(TOPK - 1, dim=1).values[:, -1]
    assert torch.all(history.gather(1, ranked) >= (threshold - tol)[:, None])
    must_pick = history > (threshold + tol)[:, None]
    picked = torch.zeros_like(must_pick).scatter_(1, ranked, True)
    assert not torch.any(must_pick & ~picked)


@_requires_q8_indexer
@pytest.mark.parametrize("num_idx_heads", [1, 2, 4])
@pytest.mark.parametrize("decode_query_len", [1, 3, 8])
def test_nvfp4_indexer_impl_matches_reference(
    num_idx_heads, decode_query_len, monkeypatch, workspace_init
):
    """Drive MiniMaxM3IndexerNvfp4Impl through its metadata builder on a mixed
    batch (short and full 8-query decodes, fresh and chunked prefills, a request
    without history pages, several gather chunks) and check every row against
    a reference computed from the dequantized NVFP4 keys."""
    import vllm.models.minimax_m3.common.indexer as indexer_mod
    from tests.v1.attention.utils import (
        BatchSpec,
        create_common_attn_metadata,
        create_vllm_config,
    )
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.models.minimax_m3.nvidia.indexer_nvfp4 import (
        MiniMaxM3IndexerNvfp4Impl,
        MiniMaxM3IndexerNvfp4MetadataBuilder,
    )

    torch.manual_seed(0)
    device = torch.device("cuda")
    monkeypatch.setattr(indexer_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    vllm_config = create_vllm_config(
        block_size=BLOCK_SIZE, max_model_len=8192, max_num_batched_tokens=8192
    )
    vllm_config.model_config.hf_config.index_n_heads = num_idx_heads

    decode_seq_lens = [2305, 2561, 9]
    prefill = [(2624, 64), (2720, 96), (100, 100), (1500, 1500)]
    batch = BatchSpec(
        seq_lens=decode_seq_lens + [s for s, _ in prefill],
        query_lens=[decode_query_len] * len(decode_seq_lens) + [q for _, q in prefill],
    )
    common = create_common_attn_metadata(batch, BLOCK_SIZE, device)
    num_blocks = common.block_table_tensor.shape[1]
    num_physical = batch.batch_size * num_blocks
    block_table = torch.randperm(num_physical, device=device, dtype=torch.int32)
    common.block_table_tensor = block_table.view(batch.batch_size, num_blocks)
    num_tokens = batch.compute_num_tokens()

    index_cache = _random_nvfp4_index_pages(num_physical)
    index_q = (
        torch.randn(num_tokens, num_idx_heads * HEAD_DIM, device=device) * 0.5
    ).to(torch.float8_e4m3fn)

    impl_kwargs = dict(
        num_kv_heads=num_idx_heads,
        scale=HEAD_DIM**-0.5,
        topk_blocks=TOPK,
        sparse_block_size=BLOCK_SIZE,
        num_index_heads=num_idx_heads,
        index_head_dim=HEAD_DIM,
        init_blocks=0,
        local_blocks=1,
        indexer_kv_dtype="nvfp4",
    )
    spec = MLAAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=_NVFP4_PAGE_WIDTH,
        dtype=torch.uint8,
    )
    with set_current_vllm_config(vllm_config):
        impl = MiniMaxM3IndexerNvfp4Impl(prefix="idx_nvfp4", **impl_kwargs)
        builder = MiniMaxM3IndexerNvfp4MetadataBuilder(
            spec, [impl.index_cache.prefix], vllm_config, device
        )
    index_spec = impl.index_cache.get_kv_cache_config(vllm_config).spec
    assert isinstance(index_spec, MLAAttentionSpec)
    assert index_spec.page_size_bytes == BLOCK_SIZE * _NVFP4_PAGE_WIDTH
    assert index_spec.dtype == torch.uint8
    # Spec decode would raise the threshold to 1 + num_speculative_tokens.
    builder.reorder_batch_threshold = decode_query_len
    # Fit the longest request's 21 history pages but not two such requests.
    builder.max_gather_pages = 30
    impl.index_cache.kv_cache = index_cache
    impl.topk_indices_buffer = torch.full(
        (num_tokens, num_idx_heads, TOPK), -2, dtype=torch.int32, device=device
    )

    # Planning reads only host-side metadata: any device sync is an error.
    torch.cuda.set_sync_debug_mode("error")
    try:
        md = builder.build(0, common)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert md.num_decode_tokens == decode_query_len * len(decode_seq_lens)
    assert len(md.prefill_chunks) == 3
    with set_forward_context({impl.index_cache.prefix: md}, vllm_config):
        assert impl(index_q) == (None, None)

    # SM107 decode preserves FP16 products; prefill gathers E4M3 keys.
    # Widen the chosen operands to FP32 for the independent dot-product oracle.
    keys = _dequant_nvfp4_index_pages(index_cache).float()
    decode_keys = _dequant_nvfp4_index_pages(
        index_cache, exact_fp16=current_platform.is_device_capability(107)
    ).float()
    q = index_q.float().view(num_tokens, num_idx_heads, HEAD_DIM)
    max_pages = num_blocks
    scores = torch.full(
        (num_tokens, num_idx_heads, max_pages), float("-inf"), device=device
    )
    lengths = torch.empty(num_tokens, dtype=torch.long, device=device)
    token = 0
    for req, (seq_len, q_len) in enumerate(zip(batch.seq_lens, batch.query_lens)):
        pages = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
        reference_keys = decode_keys if req < len(decode_seq_lens) else keys
        k = reference_keys[common.block_table_tensor[req, :pages].long()]
        rows = slice(token, token + q_len)
        scores[rows, :, :pages] = torch.einsum("nhd,pkd->nhpk", q[rows], k).amax(dim=-1)
        positions = torch.arange(seq_len - q_len, seq_len, device=device)
        lengths[rows] = positions // BLOCK_SIZE + 1
        token += q_len
    _assert_forced_tail_topk(
        impl.topk_indices_buffer.view(-1, TOPK),
        scores.view(-1, max_pages),
        lengths.repeat_interleave(num_idx_heads),
    )


@_requires_q8_indexer
@pytest.mark.parametrize("decode_query_len", [1, 3, 8])
@pytest.mark.parametrize("num_idx_heads", [1, 2, 4])
def test_nvfp4_indexer_decode_cuda_graph_replay(
    decode_query_len, num_idx_heads, monkeypatch, workspace_init
):
    """A full CUDA graph captures the decode indexer once per padded batch
    size; re-planning a later step (new lengths, pages and keys, one
    zero-length padding request) outside capture and replaying must give that
    step's top-k, which fails if any captured tensor was re-allocated. The
    decode reads index_q and writes the top-k in place, copying nothing."""
    import vllm.models.minimax_m3.common.indexer as indexer_mod
    from tests.v1.attention.utils import (
        BatchSpec,
        create_common_attn_metadata,
        create_vllm_config,
    )
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.models.minimax_m3.nvidia.indexer_nvfp4 import (
        MiniMaxM3IndexerNvfp4Impl,
        MiniMaxM3IndexerNvfp4MetadataBuilder,
    )

    torch.manual_seed(0)
    device = torch.device("cuda")
    monkeypatch.setattr(indexer_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    vllm_config = create_vllm_config(
        block_size=BLOCK_SIZE, max_model_len=8192, max_num_batched_tokens=8192
    )
    vllm_config.model_config.hf_config.index_n_heads = num_idx_heads
    num_reqs, max_blocks = 4, 24
    num_tokens = num_reqs * decode_query_len
    num_physical = num_reqs * max_blocks
    index_cache = _random_nvfp4_index_pages(num_physical)

    with set_current_vllm_config(vllm_config):
        impl = MiniMaxM3IndexerNvfp4Impl(
            prefix="idx_nvfp4_graph",
            num_kv_heads=num_idx_heads,
            scale=HEAD_DIM**-0.5,
            topk_blocks=TOPK,
            sparse_block_size=BLOCK_SIZE,
            num_index_heads=num_idx_heads,
            index_head_dim=HEAD_DIM,
            init_blocks=0,
            local_blocks=1,
            indexer_kv_dtype="nvfp4",
        )
        builder = MiniMaxM3IndexerNvfp4MetadataBuilder(
            MLAAttentionSpec(
                block_size=BLOCK_SIZE,
                num_kv_heads=1,
                head_size=_NVFP4_PAGE_WIDTH,
                dtype=torch.uint8,
            ),
            [impl.index_cache.prefix],
            vllm_config,
            device,
        )
    builder.reorder_batch_threshold = decode_query_len
    impl.index_cache.kv_cache = index_cache
    impl.topk_indices_buffer = torch.full(
        (num_tokens, num_idx_heads, TOPK), -2, dtype=torch.int32, device=device
    )
    index_q = torch.empty(num_tokens, num_idx_heads * HEAD_DIM, device=device).to(
        torch.float8_e4m3fn
    )

    def step(seq_lens, query_lens):
        common = create_common_attn_metadata(
            BatchSpec(seq_lens=seq_lens, query_lens=query_lens), BLOCK_SIZE, device
        )
        common.block_table_tensor = torch.randperm(
            num_physical, device=device, dtype=torch.int32
        )[: num_reqs * max_blocks].view(num_reqs, max_blocks)
        index_q.copy_(
            (torch.randn(num_tokens, num_idx_heads * HEAD_DIM, device=device) * 0.5).to(
                torch.float8_e4m3fn
            )
        )
        return common, builder.build(0, common)

    # Warm up (compiles), then capture the forward of a full batch.
    common, md = step([2305, 2561, 2944, 700], [decode_query_len] * num_reqs)
    with set_forward_context({impl.index_cache.prefix: md}, vllm_config):
        impl(index_q)
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as prof:
            impl(index_q)
            torch.accelerator.synchronize()
        copies = [
            e.name for e in prof.events() if "Memcpy" in e.name or "copy_" in e.name
        ]
        assert not copies, copies
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            impl(index_q)

    # A later step: the last request pads the graph batch with no tokens.
    seq_lens = [2800, 1500, 3000, 0]
    query_lens = [decode_query_len] * 3 + [0]
    common, md = step(seq_lens, query_lens)
    assert md.decode_q8kv4.num_reqs == num_reqs
    # An eager step of another batch size runs before the replay; every decode
    # wrapper shares one page-score scratch, which this one overwrites.
    other = create_common_attn_metadata(
        BatchSpec(seq_lens=[1800, 900], query_lens=[decode_query_len] * 2),
        BLOCK_SIZE,
        device,
    )
    other.block_table_tensor = common.block_table_tensor[:2].clone()
    other_md = builder.build(0, other)
    with set_forward_context({impl.index_cache.prefix: other_md}, vllm_config):
        impl(index_q[: 2 * decode_query_len])
    assert len(builder.decode_wrappers) == 2
    impl.topk_indices_buffer.fill_(-2)
    graph.replay()

    num_real = 3 * decode_query_len
    keys = _dequant_nvfp4_index_pages(
        index_cache, exact_fp16=current_platform.is_device_capability(107)
    ).float()
    q = index_q[:num_real].float().view(num_real, num_idx_heads, HEAD_DIM)
    scores = torch.full(
        (num_real, num_idx_heads, max_blocks), float("-inf"), device=device
    )
    lengths = torch.empty(num_real, dtype=torch.long, device=device)
    for req in range(3):
        pages = (seq_lens[req] + BLOCK_SIZE - 1) // BLOCK_SIZE
        k = keys[common.block_table_tensor[req, :pages].long()]
        rows = slice(req * decode_query_len, (req + 1) * decode_query_len)
        scores[rows, :, :pages] = torch.einsum("nhd,pkd->nhpk", q[rows], k).amax(dim=-1)
        positions = torch.arange(
            seq_lens[req] - decode_query_len, seq_lens[req], device=device
        )
        lengths[rows] = positions // BLOCK_SIZE + 1
    _assert_forced_tail_topk(
        impl.topk_indices_buffer[:num_real].view(-1, TOPK),
        scores.view(-1, max_blocks),
        lengths.repeat_interleave(num_idx_heads),
    )


@pytest.mark.parametrize(
    ("decode_query_len", "max_decode_query_len"),
    [
        (1, 1),
        (1, 4),
        (4, 4),
    ],
)
@pytest.mark.parametrize("num_padded_reqs", [0, 2])
def test_decode_index_topk_correctness(
    decode_query_len: int,
    max_decode_query_len: int,
    num_padded_reqs: int,
):
    # A local generator, so the inputs don't depend on the RNG state that
    # earlier tests in the shard leave behind.
    gen = torch.Generator(device="cuda").manual_seed(0)
    topk = 6
    init_blocks = 0
    local_blocks = 1
    num_idx_heads = 2
    head_dim = 16
    active_seq_lens = torch.tensor((7, 129, 1025), device="cuda", dtype=torch.int32)
    q_lens = torch.full_like(active_seq_lens, decode_query_len)
    prefix_lens = active_seq_lens - decode_query_len
    active_batch = active_seq_lens.numel()
    batch = active_batch + num_padded_reqs
    seq_lens = torch.cat(
        [
            active_seq_lens,
            torch.zeros(num_padded_reqs, device="cuda", dtype=torch.int32),
        ]
    )
    max_seq_len = active_seq_lens.max().item()
    max_blocks = (max_seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_pages = active_batch * max_blocks

    active_block_table = torch.randperm(
        num_pages, device="cuda", dtype=torch.int32, generator=gen
    ).reshape(active_batch, max_blocks)
    block_table = torch.zeros(batch, max_blocks, device="cuda", dtype=torch.int32)
    block_table[:active_batch] = active_block_table
    # bf16-representable values make the kernel's TF32 dot exact, so near-tied
    # blocks rank the same as in the FP32 reference.
    idx_q = (
        torch.randn(
            batch * decode_query_len,
            num_idx_heads,
            head_dim,
            device="cuda",
            generator=gen,
        )
        .bfloat16()
        .float()
    )
    index_kv_cache = (
        torch.randn(num_pages, BLOCK_SIZE, head_dim, device="cuda", generator=gen)
        .bfloat16()
        .float()
    )

    actual = minimax_m3_index_decode(
        idx_q,
        index_kv_cache,
        block_table,
        seq_lens,
        max_seq_len=max_seq_len,
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        num_kv_heads=num_idx_heads,
        decode_query_len=decode_query_len,
        max_decode_query_len=max_decode_query_len,
    )
    expected = torch.full_like(actual, -1)
    active_tokens = active_batch * decode_query_len
    expected[:, :active_tokens] = _reference_index_topk(
        idx_q[:active_tokens],
        index_kv_cache,
        block_table[:active_batch],
        q_lens,
        active_seq_lens,
        prefix_lens,
        topk,
        init_blocks,
        local_blocks,
    )
    _assert_topk_indices_equal_unordered(actual, expected)


@pytest.mark.parametrize(
    (
        "max_block",
        "total_q",
        "num_idx_heads",
        "topk",
        "is_gfx950",
        "expected",
    ),
    [
        (0, 24, 1, 16, True, (2, 512, 8, 2, False, False)),
        (1, 1, 1, 16, True, (1, 128, 2, 1, True, True)),
        (74, 4, 1, 16, True, (1, 128, 2, 1, True, True)),
        (128, 4, 1, 16, True, (1, 128, 2, 1, True, True)),
        (129, 4, 1, 16, True, (16, 512, 4, 2, True, True)),
        (512, 4, 1, 16, True, (16, 512, 4, 2, True, True)),
        (513, 24, 4, 16, True, (16, 512, 4, 2, True, True)),
        (2760, 5, 2, 16, True, (16, 512, 4, 2, True, True)),
        (8192, 64, 4, 16, True, (16, 512, 4, 2, True, True)),
        (8193, 4, 1, 16, True, (16, 512, 8, 2, False, False)),
        (8193, 16, 1, 16, True, (4, 512, 8, 2, False, False)),
        (65534, 64, 1, 16, True, (1, 512, 8, 2, False, False)),
        (513, 16, 1, 13, True, (4, 512, 8, 2, False, False)),
        (513, 16, 4, 16, False, (1, 512, 8, 2, False, False)),
    ],
)
def test_amd_decode_topk_launch_policy(
    max_block: int,
    total_q: int,
    num_idx_heads: int,
    topk: int,
    is_gfx950: bool,
    expected: tuple[int, int, int, int, bool, bool],
):
    """The short-context specialization has strict dispatch boundaries."""
    from vllm.models.minimax_m3.amd.ops.index_topk import (
        _decode_topk_launch_policy,
    )

    assert (
        _decode_topk_launch_policy(
            max_block,
            total_q,
            num_idx_heads,
            topk,
            is_gfx950=is_gfx950,
        )
        == expected
    )


@pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="MiniMax-M3 fused decode top-k is ROCm-only",
)
@pytest.mark.parametrize(
    (
        "num_topk_chunks",
        "single_tile_guaranteed",
        "adaptive_final_merge",
        "max_blocks",
        "block_size_k",
        "num_warps",
        "num_stages",
        "topk",
        "num_idx_heads",
    ),
    [
        (1, False, False, 65534, 512, 8, 2, 16, 1),
        (2, False, False, 8193, 512, 8, 2, 16, 1),
        (4, False, False, 8193, 512, 8, 2, 16, 1),
        (8, False, False, 8193, 512, 8, 2, 16, 1),
        (16, False, False, 8193, 512, 8, 2, 16, 1),
        (16, False, False, 65534, 512, 8, 2, 16, 1),
        (2, True, False, 513, 512, 8, 2, 13, 1),
        (4, False, True, 8192, 512, 4, 2, 16, 2),
        (16, True, True, 8192, 512, 4, 2, 16, 4),
        (1, True, True, 74, 128, 2, 1, 16, 1),
    ],
)
def test_amd_decode_fused_topk_total_order_and_replay(
    num_topk_chunks: int,
    single_tile_guaranteed: bool,
    adaptive_final_merge: bool,
    max_blocks: int,
    block_size_k: int,
    num_warps: int,
    num_stages: int,
    topk: int,
    num_idx_heads: int,
):
    """Selector specializations preserve ordering and graph state."""
    from vllm.models.minimax_m3.amd.ops.index_topk import (
        SPARSE_BLOCK_SIZE,
        _decode_topk_fused_kernel,
    )

    set_random_seed(0)
    block_size_t = 1 << (topk - 1).bit_length()
    block_counts = tuple(
        count
        for count in (
            15,
            16,
            17,
            block_size_k // 2 - 1,
            block_size_k // 2,
            block_size_k // 2 + 1,
            block_size_k - 1,
            block_size_k,
            block_size_k + 1,
        )
        if count <= max_blocks
    )
    long_seq_lens_list = [
        0,
        1,
        *(blocks * SPARSE_BLOCK_SIZE for blocks in block_counts),
        max_blocks * SPARSE_BLOCK_SIZE,
    ]
    short_seq_lens_list = [0, 1, 127, 128, 129, 0, 1, 128, 129, 0, 1, 129]
    boundary_limit = 0
    if num_topk_chunks == 16 and max_blocks >= 8192:
        boundary_limit = 15
    elif num_topk_chunks == 4 and adaptive_final_merge:
        boundary_limit = 4
    if boundary_limit:
        boundary_blocks = [
            (active_chunks - 1) * block_size_k + 1
            for active_chunks in range(3, boundary_limit + 1)
        ]
        assert [
            (num_blocks + block_size_k - 1) // block_size_k
            for num_blocks in boundary_blocks
        ] == list(range(3, boundary_limit + 1))
        long_seq_lens_list.extend(
            num_blocks * SPARSE_BLOCK_SIZE for num_blocks in boundary_blocks
        )
        short_seq_lens_list.extend(
            num_blocks * SPARSE_BLOCK_SIZE for num_blocks in reversed(boundary_blocks)
        )
    batch = len(long_seq_lens_list)
    repeats = (batch + len(short_seq_lens_list) - 1) // len(short_seq_lens_list)
    short_seq_lens_list = (short_seq_lens_list * repeats)[:batch]
    score = torch.randn((num_idx_heads, batch, max_blocks), device="cuda")
    score[:, :, 0] = float("nan")
    score[:, :, 1] = float("inf")
    score[:, :, 2] = float("-inf")
    score[:, :, 3] = 0.0
    score[:, :, 4] = -0.0
    score[:, :, 5] = 7.0
    score[:, :, 6] = -1e30
    for index in (block_size_k // 2, block_size_k):
        if index < max_blocks:
            score[:, :, index] = 7.0

    seq_lens = torch.empty(batch, device="cuda", dtype=torch.int32)
    partial = torch.full(
        (num_topk_chunks, num_idx_heads, batch, block_size_t),
        -1,
        device="cuda",
        dtype=torch.int64,
    )
    counter = torch.zeros((num_idx_heads, batch), device="cuda", dtype=torch.int32)
    actual = torch.full(
        (num_idx_heads, batch, topk), -2, device="cuda", dtype=torch.int32
    )
    dummy_block_table = torch.zeros(
        (batch, max_blocks), device="cuda", dtype=torch.int32
    )
    addresses = (partial.data_ptr(), counter.data_ptr(), actual.data_ptr())
    long_seq_lens = torch.tensor(long_seq_lens_list, device="cuda", dtype=torch.int32)
    short_seq_lens = torch.tensor(short_seq_lens_list, device="cuda", dtype=torch.int32)

    def launch() -> None:
        _decode_topk_fused_kernel[(batch, num_idx_heads, num_topk_chunks)](
            score,
            partial,
            counter,
            actual,
            seq_lens,
            dummy_block_table,
            actual,
            seq_lens,
            seq_lens,
            seq_lens,
            batch,
            1,
            score.stride(0),
            score.stride(1),
            score.stride(2),
            partial.stride(0),
            partial.stride(1),
            partial.stride(2),
            partial.stride(3),
            counter.stride(0),
            counter.stride(1),
            actual.stride(0),
            actual.stride(1),
            actual.stride(2),
            dummy_block_table.stride(0),
            actual.stride(1),
            topk=topk,
            block_size=SPARSE_BLOCK_SIZE,
            pages_per_sparse_block=8,
            block_page_stride=8,
            NUM_TOPK_CHUNKS=num_topk_chunks,
            BLOCK_SIZE_K=block_size_k,
            BLOCK_SIZE_T=block_size_t,
            EMIT_SPARSE_TABLE=False,
            SINGLE_TILE_GUARANTEED=single_tile_guaranteed,
            ADAPTIVE_FINAL_MERGE=adaptive_final_merge,
            VARLEN=False,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    score_cpu = score.cpu()

    def reference(seq_lens_list: list[int]) -> torch.Tensor:
        expected = torch.full((num_idx_heads, batch, topk), -1, dtype=torch.int32)
        for head in range(num_idx_heads):
            for row, seq_len in enumerate(seq_lens_list):
                num_blocks = (seq_len + SPARSE_BLOCK_SIZE - 1) // SPARSE_BLOCK_SIZE
                values = score_cpu[head, row, :num_blocks].tolist()
                values = [-1e30 if value != value else value for value in values]
                selected = sorted(
                    range(num_blocks),
                    key=lambda index: (-values[index], index),
                )[:topk]
                expected[head, row, : len(selected)] = torch.tensor(selected)
        return expected

    seq_lens.copy_(long_seq_lens)
    launch()
    torch.accelerator.synchronize()
    assert torch.equal(actual.cpu(), reference(long_seq_lens_list))
    assert torch.count_nonzero(counter).item() == 0

    seq_lens.copy_(short_seq_lens)
    launch()
    torch.accelerator.synchronize()
    assert torch.equal(actual.cpu(), reference(short_seq_lens_list))
    assert torch.count_nonzero(counter).item() == 0

    replay_count = 8 if max_blocks == 65534 else 128
    for replay in range(replay_count):
        seq_lens.copy_(long_seq_lens if replay % 2 == 0 else short_seq_lens)
        launch()
    seq_lens.copy_(long_seq_lens)
    launch()
    torch.accelerator.synchronize()
    assert torch.equal(actual.cpu(), reference(long_seq_lens_list))
    assert torch.count_nonzero(counter).item() == 0
    assert addresses == (partial.data_ptr(), counter.data_ptr(), actual.data_ptr())

    if (num_topk_chunks, single_tile_guaranteed, adaptive_final_merge, max_blocks) in (
        (4, False, False, 8193),
        (16, False, False, 8193),
        (4, False, True, 8192),
        (16, True, True, 8192),
        (1, True, True, 74),
    ):
        graph = torch.cuda.CUDAGraph()
        torch.accelerator.synchronize()
        with torch.cuda.graph(graph):
            launch()
        seq_lens.copy_(short_seq_lens)
        graph.replay()
        torch.accelerator.synchronize()
        assert torch.equal(actual.cpu(), reference(short_seq_lens_list))
        assert torch.count_nonzero(counter).item() == 0
        seq_lens.copy_(long_seq_lens)
        graph.replay()
        torch.accelerator.synchronize()
        assert torch.equal(actual.cpu(), reference(long_seq_lens_list))
        assert torch.count_nonzero(counter).item() == 0
        assert addresses == (partial.data_ptr(), counter.data_ptr(), actual.data_ptr())


@pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="MiniMax-M3 fused decode top-k is ROCm-only",
)
@pytest.mark.parametrize(
    ("num_idx_heads", "decode_query_len", "max_decode_query_len"),
    [(1, 1, 1), (2, 1, 4), (4, 4, 4), (4, 3, 8)],
)
def test_amd_decode_index_topk_end_to_end(
    num_idx_heads: int,
    decode_query_len: int,
    max_decode_query_len: int,
):
    """ROCm BF16 score-to-selector parity crosses the atomic boundary."""
    from vllm.models.minimax_m3.amd.ops.index_topk import (
        minimax_m3_index_decode as amd_minimax_m3_index_decode,
    )

    torch.manual_seed(0)
    topk = 16
    head_dim = 16
    seq_lens = torch.tensor([65537], device="cuda", dtype=torch.int32)
    q_lens = torch.tensor([decode_query_len], device="cuda", dtype=torch.int32)
    prefix_lens = seq_lens - q_lens
    max_seq_len = int(seq_lens.max())
    max_blocks = (max_seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    block_table = torch.randperm(
        max_blocks, device="cuda", dtype=torch.int32
    ).unsqueeze(0)
    idx_q = torch.randn(
        decode_query_len,
        num_idx_heads,
        head_dim,
        device="cuda",
        dtype=torch.bfloat16,
    )
    index_kv_cache = torch.randn(
        max_blocks,
        BLOCK_SIZE,
        head_dim,
        device="cuda",
        dtype=torch.bfloat16,
    )
    completion_counter = torch.zeros(
        (num_idx_heads, decode_query_len), device="cuda", dtype=torch.int32
    )

    actual = amd_minimax_m3_index_decode(
        idx_q,
        index_kv_cache,
        block_table,
        seq_lens,
        max_seq_len=max_seq_len,
        topk=topk,
        init_blocks=0,
        local_blocks=1,
        num_kv_heads=num_idx_heads,
        decode_query_len=decode_query_len,
        max_decode_query_len=max_decode_query_len,
        completion_counter=completion_counter,
    )
    expected = _reference_index_topk(
        idx_q,
        index_kv_cache,
        block_table,
        q_lens,
        seq_lens,
        prefix_lens,
        topk,
        0,
        1,
    )
    torch.accelerator.synchronize()

    _assert_topk_indices_equal_unordered(actual, expected)
    assert torch.count_nonzero(completion_counter).item() == 0


def _padded_ragged_decode_batch(
    active_seq_lens: torch.Tensor, active_q_lens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ragged decode metadata plus two zero-length requests and two padding
    tokens, as produced by FULL cudagraph padding."""
    pad = torch.nn.functional.pad
    seq_lens = pad(active_seq_lens, (0, 2))
    q_lens = pad(active_q_lens, (0, 2))
    query_start_loc = pad(q_lens.cumsum(0, dtype=torch.int32), (1, 0))
    req_ids = torch.arange(len(active_q_lens), device="cuda", dtype=torch.int32)
    token_to_req = pad(req_ids.repeat_interleave(active_q_lens), (0, 2))
    return seq_lens, query_start_loc, token_to_req


@pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="MiniMax M3 varlen index decode is ROCm-only",
)
@pytest.mark.parametrize(
    ("head_dim", "dtype"),
    [(16, torch.float32), (128, torch.bfloat16)],
)
# MiniMax M3 selects 16 blocks; 6 keeps the generic selector covered.
@pytest.mark.parametrize("topk", [6, 16])
# On gfx950 the bf16, head_dim 128 score launch depends on the padded request
# count (balanced kernel up to 11, high-batch split for 20-64, default split
# otherwise), and the topk=16 selector takes a single short chunk up to 128
# blocks and 16 chunks above. Two padding requests are added to each batch.
@pytest.mark.parametrize(
    ("num_active_reqs", "max_seq_len"),
    [(3, 1025), (24, 4096), (70, 2048), (2, 20000)],
    ids=["balanced", "high-batch", "default-split", "long-context"],
)
def test_decode_index_topk_varlen_with_padded_rows(
    head_dim: int,
    dtype: torch.dtype,
    topk: int,
    num_active_reqs: int,
    max_seq_len: int,
):
    from vllm.models.minimax_m3.amd.ops.index_topk import (
        minimax_m3_index_decode as minimax_m3_index_decode_varlen,
    )

    set_random_seed(0)
    init_blocks = 0
    local_blocks = 1
    num_idx_heads = 2
    # Adaptive verification gives each request 1 to 1 + K query tokens (K = 7).
    active_q_lens = torch.randint(
        1, 9, (num_active_reqs,), device="cuda", dtype=torch.int32
    )
    active_seq_lens = torch.randint(
        8, max_seq_len + 1, (num_active_reqs,), device="cuda", dtype=torch.int32
    )
    active_seq_lens[0] = max_seq_len
    prefix_lens = active_seq_lens - active_q_lens
    seq_lens, query_start_loc, token_to_req = _padded_ragged_decode_batch(
        active_seq_lens, active_q_lens
    )
    batch = seq_lens.numel()
    num_active_tokens = int(active_q_lens.sum())
    total_q = token_to_req.numel()

    max_blocks = (max_seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_pages = num_active_reqs * max_blocks
    block_table = torch.zeros(batch, max_blocks, device="cuda", dtype=torch.int32)
    block_table[:num_active_reqs] = torch.randperm(
        num_pages, device="cuda", dtype=torch.int32
    ).reshape(num_active_reqs, max_blocks)
    idx_q = torch.randn(total_q, num_idx_heads, head_dim, device="cuda", dtype=dtype)
    index_kv_cache = torch.randn(
        num_pages, BLOCK_SIZE, head_dim, device="cuda", dtype=dtype
    )

    actual = minimax_m3_index_decode_varlen(
        idx_q,
        index_kv_cache,
        block_table,
        seq_lens,
        max_seq_len=max_seq_len,
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        num_kv_heads=num_idx_heads,
        decode_query_len=0,
        max_decode_query_len=int(active_q_lens.max()),
        query_start_loc=query_start_loc,
        token_to_req_indices=token_to_req,
    )
    # Padding tokens select nothing.
    assert torch.all(actual[:, num_active_tokens:] == -1)
    scores, num_valid = _reference_index_block_scores(
        idx_q[:num_active_tokens],
        index_kv_cache,
        block_table[:num_active_reqs],
        active_q_lens,
        active_seq_lens,
        prefix_lens,
        init_blocks,
        local_blocks,
    )
    _assert_topk_matches_reference_scores(
        actual[:, :num_active_tokens], scores, num_valid, topk
    )


def _gfx942() -> bool:
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx942

        return on_gfx942()

    return False


@pytest.mark.skipif(
    not (current_platform.is_device_capability_family(100) or _gfx942()),
    reason="fp8 e4m3 indexer decode is the SM100 (MSA) or gfx942 (Triton) path.",
)
@pytest.mark.parametrize("num_idx_heads", [1, 4])
@pytest.mark.parametrize(("decode_query_len", "max_decode_query_len"), [(1, 1), (3, 8)])
def test_decode_index_topk_fp8(
    num_idx_heads: int, decode_query_len: int, max_decode_query_len: int
):
    """The standalone Triton path must score FP8 inputs in FP32 so its top-k
    matches a reference computed from the dequantized FP8 values. On gfx942
    the AMD scorer runs instead; the single-head single-query case covers its
    degenerate GEMV branch, every wider query tile the tl.dot branch with
    speculative decode's per-row causal masking."""
    torch.manual_seed(0)
    topk, init_blocks, local_blocks, head_dim = 8, 0, 1, 128
    fp8_dtype = current_platform.fp8_dtype()
    active_seq_lens = torch.tensor((129, 1025, 4097), device="cuda", dtype=torch.int32)
    q_lens = torch.full_like(active_seq_lens, decode_query_len)
    prefix_lens = active_seq_lens - decode_query_len
    batch = active_seq_lens.numel()
    max_seq_len = int(active_seq_lens.max())
    max_blocks = (max_seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_pages = batch * max_blocks
    block_table = torch.randperm(num_pages, device="cuda", dtype=torch.int32).reshape(
        batch, max_blocks
    )
    idx_q = torch.randn(
        batch * decode_query_len, num_idx_heads, head_dim, device="cuda"
    ).to(fp8_dtype)
    index_kv_cache = torch.randn(num_pages, BLOCK_SIZE, head_dim, device="cuda").to(
        fp8_dtype
    )

    if current_platform.is_rocm():
        from vllm.models.minimax_m3.amd.ops.index_topk import (
            minimax_m3_index_decode as amd_minimax_m3_index_decode,
        )

        decode = amd_minimax_m3_index_decode
    else:
        decode = minimax_m3_index_decode
    actual = decode(
        idx_q,
        index_kv_cache,
        block_table,
        active_seq_lens,
        max_seq_len=max_seq_len,
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        num_kv_heads=num_idx_heads,
        decode_query_len=decode_query_len,
        max_decode_query_len=max_decode_query_len,
    )
    # Reference from the DEQUANTIZED fp8 values (the kernel computes the fp8 QK
    # in fp32 with no scaling, so it must match an unscaled fp32 matmul of the
    # same e4m3 values).
    expected = _reference_index_topk(
        idx_q.float(),
        index_kv_cache.float(),
        block_table,
        q_lens,
        active_seq_lens,
        prefix_lens,
        topk,
        init_blocks,
        local_blocks,
    )
    _assert_topk_indices_equal_unordered(actual, expected)


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="CuteDSL index decode score requires Blackwell.",
)
@pytest.mark.parametrize(
    ("dtype", "decode_query_len", "max_decode_query_len", "concurrent_writes"),
    [
        (torch.bfloat16, 1, 1, False),
        (torch.bfloat16, 3, 8, False),
        (torch.float8_e4m3fn, 1, 1, False),
        (torch.float8_e4m3fn, 3, 8, False),
        (torch.float8_e4m3fn, 8, 8, False),
        pytest.param(torch.float8_e4m3fn, 1, 1, True, id="concurrent-writes"),
    ],
)
def test_decode_index_score_cutedsl_correctness(
    dtype: torch.dtype,
    decode_query_len: int,
    max_decode_query_len: int,
    concurrent_writes: bool,
):
    pytest.importorskip("cutlass")
    from vllm.models.minimax_m3.nvidia.ops import (
        minimax_m3_index_decode_score_cutedsl,
    )

    torch.manual_seed(0)
    init_blocks, local_blocks = 0, 0
    num_idx_heads, head_dim = 4, 128
    lengths = (131326, 131289, 131252, 131215) if concurrent_writes else (1025, 4097)
    active_seq_lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    batch = active_seq_lens.numel()
    total_q = batch * decode_query_len
    max_seq_len = int(active_seq_lens.max())
    max_blocks = (max_seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    score_block_stride = ((max_blocks + 15) // 16) * 16
    num_pages = batch * max_blocks
    block_table = torch.randperm(num_pages, device="cuda", dtype=torch.int32).reshape(
        batch, max_blocks
    )
    idx_q = torch.randn(total_q, num_idx_heads, head_dim, device="cuda").to(dtype)
    index_kv_cache = torch.randn(num_pages, BLOCK_SIZE, head_dim, device="cuda").to(
        dtype
    )
    unified_score = torch.full(
        (total_q, num_idx_heads, score_block_stride),
        -float("inf"),
        device="cuda",
        dtype=torch.float32,
    )
    score = unified_score.transpose(0, 1)

    launch = partial(
        minimax_m3_index_decode_score_cutedsl,
        idx_q,
        index_kv_cache,
        block_table,
        active_seq_lens,
        max_seq_len=max_seq_len,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        num_kv_heads=num_idx_heads,
        decode_query_len=decode_query_len,
        max_decode_query_len=max_decode_query_len,
        score_out=score,
    )
    launch()
    expected = _reference_decode_index_score(
        idx_q,
        index_kv_cache,
        block_table,
        active_seq_lens,
        decode_query_len,
        score_block_stride,
    )
    torch.testing.assert_close(score, expected)

    if concurrent_writes:
        # Concurrent stores expose shared-memory reuse before ldmatrix reads finish.
        quiet = score.clone()
        noise = torch.zeros(1 << 26, device="cuda")
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        try:
            for _ in range(20):
                with torch.cuda.stream(side):
                    for _ in range(40):
                        noise.mul_(1.0)
                launch()
                torch.testing.assert_close(score, quiet, atol=0, rtol=0)
                side.synchronize()
        finally:
            side.synchronize()


# Sparse attention kernels.
def _reference_sparse_attn(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_idx: torch.Tensor,
    block_table: torch.Tensor,
    q_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
) -> torch.Tensor:
    out = torch.empty_like(q, dtype=torch.float32)
    gqa_group_size = NUM_Q_HEADS // NUM_KV_HEADS
    q_start = 0
    for req_id, (q_len, seq_len, prefix_len) in enumerate(
        zip(q_lens.tolist(), seq_lens.tolist(), prefix_lens.tolist())
    ):
        q_end = q_start + q_len
        q_req = q[q_start:q_end]
        positions = torch.arange(seq_len, device="cuda")
        pages = block_table[req_id, positions // BLOCK_SIZE]
        rows = positions % BLOCK_SIZE
        kv_req = kv_cache[pages, :, rows]
        k_req = kv_req[..., :HEAD_DIM]
        v_req = kv_req[..., HEAD_DIM:].float()

        q_pos = prefix_len + torch.arange(q_len, device="cuda")
        key_blocks = positions // BLOCK_SIZE
        causal_mask = positions.unsqueeze(0) <= q_pos.unsqueeze(1)

        for kv_head in range(NUM_KV_HEADS):
            selected = topk_idx[kv_head, q_start:q_end]
            selected_mask = (key_blocks[None, :, None] == selected[:, None, :]).any(-1)
            mask = causal_mask & selected_mask
            head_start = kv_head * gqa_group_size
            head_end = head_start + gqa_group_size

            q_heads = q_req[:, head_start:head_end].transpose(0, 1)
            k_head = k_req[:, kv_head].T.expand(gqa_group_size, -1, -1)
            scores = torch.bmm(q_heads, k_head, out_dtype=torch.float32)
            scores = scores.transpose(0, 1) * SM_SCALE
            probs = torch.softmax(
                scores.masked_fill(~mask[:, None, :], -float("inf")), -1
            )
            out[q_start:q_end, head_start:head_end] = torch.einsum(
                "qhk,kd->qhd", probs, v_req[:, kv_head]
            )
        q_start += q_len
    return out.to(q.dtype)


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"], indirect=True)
@pytest.mark.parametrize("sparse_attn", PREFILL_KERNELS)
@pytest.mark.parametrize(
    ("q_lens", "kv_lens"),
    [
        ((129, 257), (129, 257)),
        ((65, 129, 257), (129, 257, 385)),
    ],
)
def test_prefill_sparse_attention_correctness(
    sparse_attn,
    kv_layout: KVCacheLayout,
    q_lens: tuple[int, ...],
    kv_lens: tuple[int, ...],
):
    assert len(q_lens) == len(kv_lens)
    assert all(kv_len >= q_len for q_len, kv_len in zip(q_lens, kv_lens))

    # Build paged-KV metadata, including a non-identity page order.
    batch = len(q_lens)
    pages_per_req = [(kv_len + BLOCK_SIZE - 1) // BLOCK_SIZE for kv_len in kv_lens]
    max_blocks = max(pages_per_req)
    num_pages = sum(pages_per_req)
    physical_pages = torch.randperm(num_pages, device="cuda", dtype=torch.int32)
    block_table = torch.zeros(batch, max_blocks, device="cuda", dtype=torch.int32)
    base_page = 0
    for req_id, num_req_pages in enumerate(pages_per_req):
        block_table[req_id, :num_req_pages] = physical_pages[
            base_page : base_page + num_req_pages
        ]
        base_page += num_req_pages

    q_lens_t = torch.tensor(q_lens, device="cuda", dtype=torch.int32)
    seq_lens = torch.tensor(kv_lens, device="cuda", dtype=torch.int32)
    prefix_lens = seq_lens - q_lens_t
    cu_seqlens = torch.zeros(batch + 1, device="cuda", dtype=torch.int32)
    cu_seqlens[1:] = q_lens_t.cumsum(0)
    total_q = sum(q_lens)
    max_seqlen_q = max(q_lens)

    q_shape = (total_q, NUM_Q_HEADS, HEAD_DIM)
    q = torch.randn(q_shape, device="cuda", dtype=DTYPE)
    # Allocate the main KV cache through the backend layout contract so the
    # physical storage matches the active layout (contiguous NHD or strided
    # HND), while the kernels and reference see the logical-NHD view.
    kv_cache = _allocate_main_kv_via_contract(num_pages, kv_layout)

    # Build sparse block indices with the same contract as the real M3 indexer:
    # one forced local block, then score-selected older causal blocks.
    topk_shape = (NUM_KV_HEADS, total_q, TOPK)
    topk_idx = torch.full(topk_shape, -1, device="cuda", dtype=torch.int32)
    q_start = 0
    for q_len, prefix_len in zip(q_lens_t.tolist(), prefix_lens.tolist()):
        for local_q in range(q_len):
            current_block = (prefix_len + local_q) // BLOCK_SIZE
            older_blocks = torch.randperm(
                current_block, device="cuda", dtype=torch.int32
            )
            selected = torch.cat(
                [
                    torch.tensor([current_block], device="cuda", dtype=torch.int32),
                    older_blocks[: TOPK - 1],
                ]
            )
            topk_idx[:, q_start + local_q, : selected.numel()] = selected
        q_start += q_len

    actual = torch.empty_like(q)
    sparse_attn(
        q,
        kv_cache,
        topk_idx,
        block_table,
        cu_seqlens,
        seq_lens,
        prefix_lens,
        max_seqlen_q,
        NUM_KV_HEADS,
        SM_SCALE,
        actual,
    )

    expected = _reference_sparse_attn(
        q,
        kv_cache,
        topk_idx,
        block_table,
        q_lens_t,
        seq_lens,
        prefix_lens,
    )
    torch.accelerator.synchronize()

    error = (actual.float() - expected.float()).abs()
    assert error.mean().item() < 2.5e-4
    assert error.max().item() < 1.7e-2


def _has_flashinfer_msa_packed_kv_platform() -> bool:
    if not _has_flashinfer_msa_platform():
        return False
    if current_platform.is_device_capability(90):
        return True  # SM90 reads only packed K/V
    from vllm.utils.flashinfer import has_flashinfer_msa_packed_kv

    return has_flashinfer_msa_packed_kv()


# FlashInfer attend vs the Triton kernels' reference, at the impl's call shape.
@pytest.mark.skipif(
    not _has_flashinfer_msa_packed_kv_platform(),
    reason="FlashInfer MSA attend requires SM90, or SM120/SM121 with packed-KV "
    "support.",
)
@pytest.mark.parametrize("kv_dtype", [DTYPE, torch.float8_e4m3fn])
@pytest.mark.parametrize("kv_layout", ["NHD", "HND"], indirect=True)
@pytest.mark.parametrize(
    ("q_lens", "kv_lens"),
    [
        ((129, 257), (129, 257)),
        ((65, 129, 257), (129, 257, 385)),
        ((1, 1, 1), (129, 257, 385)),  # decode path
    ],
)
def test_flashinfer_sparse_attention_matches_reference(
    kv_layout: str,
    kv_dtype: torch.dtype,
    q_lens: tuple[int, ...],
    kv_lens: tuple[int, ...],
):
    _skip_if_sm90_needs_fp8(kv_dtype)
    if current_platform.is_device_capability(90) and kv_layout != KVCacheLayout.LBHNC:
        pytest.skip("The SM90 FlashInfer backend declares the LBHNC layout only.")
    from flashinfer.msa_ops import (
        msa_sparse_attention,
        msa_sparse_decode_attention,
    )

    assert all(kv_len >= q_len for q_len, kv_len in zip(q_lens, kv_lens))
    is_decode = all(q_len == 1 for q_len in q_lens)

    batch = len(q_lens)
    pages_per_req = [(kv_len + BLOCK_SIZE - 1) // BLOCK_SIZE for kv_len in kv_lens]
    max_blocks = max(pages_per_req)
    num_pages = sum(pages_per_req)
    physical_pages = torch.randperm(num_pages, device="cuda", dtype=torch.int32)
    block_table = torch.zeros(batch, max_blocks, device="cuda", dtype=torch.int32)
    base_page = 0
    for req_id, num_req_pages in enumerate(pages_per_req):
        block_table[req_id, :num_req_pages] = physical_pages[
            base_page : base_page + num_req_pages
        ]
        base_page += num_req_pages

    q_lens_t = torch.tensor(q_lens, device="cuda", dtype=torch.int32)
    seq_lens = torch.tensor(kv_lens, device="cuda", dtype=torch.int32)
    prefix_lens = seq_lens - q_lens_t
    cu_seqlens = torch.zeros(batch + 1, device="cuda", dtype=torch.int32)
    cu_seqlens[1:] = q_lens_t.cumsum(0)
    total_q = sum(q_lens)

    q = torch.randn(total_q, NUM_Q_HEADS, HEAD_DIM, device="cuda", dtype=DTYPE)
    kv_cache = _allocate_main_kv_via_contract(num_pages, kv_layout)
    # preserve_format keeps the layout's permuted strides through the cast.
    kv_cache = kv_cache.to(kv_dtype)
    k_cache, v_cache = kv_cache.split(HEAD_DIM, dim=-1)

    topk_shape = (NUM_KV_HEADS, total_q, TOPK)
    topk_idx = torch.full(topk_shape, -1, device="cuda", dtype=torch.int32)
    q_start = 0
    for q_len, prefix_len in zip(q_lens_t.tolist(), prefix_lens.tolist()):
        for local_q in range(q_len):
            current_block = (prefix_len + local_q) // BLOCK_SIZE
            older_blocks = torch.randperm(
                current_block, device="cuda", dtype=torch.int32
            )
            selected = torch.cat(
                [
                    torch.tensor([current_block], device="cuda", dtype=torch.int32),
                    older_blocks[: TOPK - 1],
                ]
            )
            topk_idx[:, q_start + local_q, : selected.numel()] = selected
        q_start += q_len

    if is_decode:
        actual = msa_sparse_decode_attention(
            q,
            k_cache,
            v_cache,
            topk_idx,
            page_table=block_table,
            seqused_k=seq_lens,
            seqlen_q=1,
            causal=True,
            softmax_scale=SM_SCALE,
        )
    else:
        actual = msa_sparse_attention(
            q,
            k_cache,
            v_cache,
            topk_idx,
            cu_seqlens,
            causal=True,
            softmax_scale=SM_SCALE,
            page_table=block_table,
            seqused_k=seq_lens,
        )

    # The reference attends the same (dequantized) cache values.
    expected = _reference_sparse_attn(
        q,
        kv_cache.to(DTYPE),
        topk_idx,
        block_table,
        q_lens_t,
        seq_lens,
        prefix_lens,
    )
    torch.accelerator.synchronize()

    error = (actual.float() - expected.float()).abs()
    assert error.mean().item() < 2.5e-4
    assert error.max().item() < 1.7e-2


def test_main_cache_layout_contract():
    """The standardized per-layer logical shape is [B, H, N, C] with packed
    K/V content, and the legacy layout aliases resolve to the expected
    per-layer stride orders."""
    nb, bs, h, d = 7, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM
    logical = _main_kv_logical_shape(nb)
    assert logical == (nb, h, bs, 2 * d)
    # The old separate K/V-axis shape is no longer the logical shape.
    assert logical != (nb, 2, bs, h, d)

    assert KVCacheLayout.LBHNC.layer_view_order == (0, 1, 2, 3)
    assert KVCacheLayout.LBNHC.layer_view_order == (0, 2, 1, 3)

    cache_config = CacheConfig()
    record_kv_cache_layout(cache_config, "HND")
    assert cache_config.get_resolved_kv_cache_layout() is KVCacheLayout.LBHNC
    cache_config = CacheConfig()
    record_kv_cache_layout(cache_config, "NHD")
    assert cache_config.get_resolved_kv_cache_layout() is KVCacheLayout.LBNHC

    for layout in (KVCacheLayout.LBNHC, KVCacheLayout.LBHNC):
        order = layout.layer_view_order
        # Valid permutation: no duplicates, covers every axis.
        assert set(order) == set(range(len(order)))


def test_sparse_metadata_build_does_not_sync():
    """Building the prefill metadata reads only host-side lengths: it must not
    wait for queued GPU work (it runs while the previous step executes)."""
    from tests.v1.attention.utils import (
        BatchSpec,
        create_common_attn_metadata,
        create_vllm_config,
    )
    from vllm.models.minimax_m3.common.sparse_attention import (
        MiniMaxM3SparseMetadataBuilder,
    )

    device = torch.device(current_platform.device_type)
    vllm_config = create_vllm_config(
        block_size=BLOCK_SIZE, max_model_len=8192, max_num_batched_tokens=8192
    )
    spec = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_DIM,
        dtype=torch.bfloat16,
    )
    builder = MiniMaxM3SparseMetadataBuilder(spec, ["layer.0"], vllm_config, device)
    batch = BatchSpec(seq_lens=[300, 2000, 129, 4096], query_lens=[1, 1, 129, 700])
    common = create_common_attn_metadata(batch, BLOCK_SIZE, device)

    torch.cuda.set_sync_debug_mode("error")
    try:
        md = builder.build(0, common)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    assert md.num_decodes == 2 and md.num_prefills == 2
    assert md.prefill is not None
    assert md.prefill.cu_seqlens_k.tolist() == [0, 129, 129 + 4096]
    assert md.prefill.total_kv_blocks == 2 + 32


@pytest.mark.parametrize("layout", [KVCacheLayout.LHBNC, KVCacheLayout.LBHNC])
def test_aiter_sparse_pa_layout_contract(monkeypatch, layout):
    """Build the exact separate and packed page-16 views used by the model."""
    import vllm.models.minimax_m3.common.sparse_attention as sparse_attn_mod

    monkeypatch.setattr(sparse_attn_mod.rocm_aiter_ops, "is_enabled", lambda: True)
    monkeypatch.setattr(
        sparse_attn_mod.rocm_aiter_ops,
        "is_shuffle_kv_cache_enabled",
        lambda: True,
    )

    backend = sparse_attn_mod.MiniMaxM3SparseBackend
    layouts = backend.supported_kv_cache_layouts()
    assert layouts is not None
    assert KVCacheLayout.LHBNC in layouts
    assert KVCacheLayout.LBHNC in layouts

    nb, h = 3, 1
    cache_dtype = current_platform.fp8_dtype()
    spec = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=h,
        head_size=HEAD_DIM,
        dtype=cache_dtype,
        kv_quant_mode=get_kv_quant_mode("fp8"),
        num_head_slots=2,
        state_content_bytes=h * HEAD_DIM * cache_dtype.itemsize,
    )
    raw = torch.zeros(nb * spec.page_size_bytes, dtype=torch.int8)
    kv_cache = dense_kv_cache_views(raw, spec, nb, 1, layout)[0].view(cache_dtype)
    key_cache, value_cache = kv_cache.unbind(1)
    x = 16 // cache_dtype.itemsize
    pages_per_side = BLOCK_SIZE // 16
    if key_cache.is_contiguous() and value_cache.is_contiguous():
        k_src, v_src = key_cache, value_cache
        block_pages, v_page_offset = pages_per_side, 0
    else:
        assert kv_cache.is_contiguous()
        k_src = v_src = kv_cache
        block_pages, v_page_offset = 2 * pages_per_side, pages_per_side

    num_phys16 = nb * block_pages
    k_view = k_src.view(num_phys16, h, HEAD_DIM // x, 16, x)
    v_view = v_src.view(num_phys16, h, 16 // x, HEAD_DIM, x)[v_page_offset:]
    assert k_view.is_contiguous()
    assert v_view.is_contiguous()
    if layout is KVCacheLayout.LHBNC:
        assert k_view.shape == (24, 1, 8, 16, 16)
        assert v_view.shape == (24, 1, 1, 128, 16)
    else:
        assert k_view.shape == (48, 1, 8, 16, 16)
        assert v_view.shape == (40, 1, 1, 128, 16)


def test_aiter_sparse_pa_rejects_multiple_kv_heads(monkeypatch):
    """Do not pair AITER's separated cache layout with the Triton fallback."""
    import vllm.models.minimax_m3.common.sparse_attention as sparse_attn_mod

    monkeypatch.setattr(sparse_attn_mod.rocm_aiter_ops, "is_enabled", lambda: True)
    monkeypatch.setattr(
        sparse_attn_mod.rocm_aiter_ops,
        "is_shuffle_kv_cache_enabled",
        lambda: True,
    )

    with pytest.raises(ValueError, match="num_kv_heads == 1"):
        sparse_attn_mod.minimax_m3_use_aiter_sparse_pa(2)

    # An indexer that emits the attend's page table addresses every head, so
    # the pairing the check guards against does not arise.
    assert sparse_attn_mod.minimax_m3_use_aiter_sparse_pa(
        2, emits_sparse_block_table=True
    )
    # The AITER path carries its own backend: its builder is what rebases the
    # block table the indexer's top-k resolves through, so selecting the impl
    # without it would leave that field unset.
    backend, impl_cls = sparse_attn_mod.select_main_backend_and_impl_cls(
        topk_blocks=TOPK,
        kv_cache_dtype="fp8_e4m3",
        num_kv_heads=2,
        emits_sparse_block_table=True,
    )
    assert impl_cls.__name__ == "MiniMaxM3SparseAiterPAImpl"
    assert backend.__name__ == "MiniMaxM3SparseAiterPABackend"
    assert backend.get_builder_cls().__name__ == "MiniMaxM3SparseAiterPAMetadataBuilder"


_SM90_FLASHINFER_MSA_SUPPORTED = dict(
    topk_blocks=TOPK,
    kv_cache_dtype="fp8_e4m3",
    num_heads=64,
    num_kv_heads=4,
    indexer_kv_dtype="fp8",
    model_dtype=torch.bfloat16,
)


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ({}, True),
        ({"num_heads": 32}, True),  # GQA group 8
        ({"num_heads": 16}, False),  # GQA group 4
        ({"kv_cache_dtype": "auto"}, False),
        ({"indexer_kv_dtype": "bf16"}, False),
        ({"num_heads": 128, "num_kv_heads": 8}, False),  # 8 index heads
    ],
)
def test_flashinfer_msa_sm90_gate(override, expected, monkeypatch):
    """On SM90 the FlashInfer pair engages only for configurations FlashInfer
    supports; anything else keeps the Triton pair."""
    import vllm.models.minimax_m3.common.sparse_attention as sparse_attn_mod

    platform = sparse_attn_mod.current_platform
    monkeypatch.setattr(platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        platform, "is_device_capability", lambda cap, device_id=0: cap == 90
    )
    monkeypatch.setattr(sparse_attn_mod, "has_flashinfer_msa_sm90", lambda: True)
    monkeypatch.setattr(
        sparse_attn_mod, "has_flashinfer_msa_per_token_topk", lambda: True
    )

    use = sparse_attn_mod.minimax_m3_use_flashinfer_msa(
        **{**_SM90_FLASHINFER_MSA_SUPPORTED, **override}
    )
    assert use == expected


_SM12X_FLASHINFER_MSA_SUPPORTED = dict(
    topk_blocks=TOPK,
    kv_cache_dtype="auto",
    num_heads=64,
    num_kv_heads=4,
    indexer_kv_dtype="bf16",
    model_dtype=torch.bfloat16,
)


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ({}, True),
        ({"num_heads": 32}, True),  # GQA group 8
        ({"num_heads": 24}, False),  # GQA group 6: prefill tiles need 2^n
        ({"num_heads": 48}, False),  # GQA group 12
        ({"num_heads": 128}, False),  # GQA group 32: decode caps at 16
        ({"kv_cache_dtype": "fp8_e5m2"}, False),
    ],
)
def test_flashinfer_msa_sm12x_gate(override, expected, monkeypatch):
    """On SM120/SM121 the FlashInfer pair engages only for GQA groups both
    its decode and prefill kernels take; anything else keeps the Triton pair."""
    import vllm.models.minimax_m3.common.sparse_attention as sparse_attn_mod

    platform = sparse_attn_mod.current_platform
    monkeypatch.setattr(platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        platform, "is_device_capability", lambda cap, device_id=0: False
    )
    monkeypatch.setattr(
        platform, "is_device_capability_family", lambda cap, device_id=0: cap == 120
    )
    monkeypatch.setattr(sparse_attn_mod, "has_flashinfer_msa_packed_kv", lambda: True)
    monkeypatch.setattr(
        sparse_attn_mod, "has_flashinfer_msa_per_token_topk", lambda: True
    )

    use = sparse_attn_mod.minimax_m3_use_flashinfer_msa(
        **{**_SM12X_FLASHINFER_MSA_SUPPORTED, **override}
    )
    assert use == expected


def test_msa_indexer_requires_the_aiter_attend(monkeypatch):
    """The top-k emits the attend's page table, so it needs that attend.

    Selected without it, the indexer would reach its top-k with no table to
    resolve through; falling back instead surfaces the fp8 index cache as the
    configuration error it is.
    """
    import vllm.models.minimax_m3.amd.indexer_msa as indexer_msa_mod

    monkeypatch.setattr(indexer_msa_mod.current_platform, "is_rocm", lambda: True)
    kwargs = dict(
        topk_blocks=TOPK,
        sparse_block_size=BLOCK_SIZE,
        num_index_heads=1,
        index_head_dim=HEAD_DIM,
        indexer_kv_dtype="fp8_e4m3",
        max_model_len=8192,
    )

    monkeypatch.setattr(
        indexer_msa_mod, "_minimax_m3_aiter_sparse_pa_requested", lambda: False
    )
    reason = indexer_msa_mod.msa_indexer_unsupported_reason(**kwargs)
    assert reason is not None and "AITER sparse PA attend" in reason

    # With the attend asked for, the gate moves on to the kernel-contract
    # checks rather than stopping here.
    monkeypatch.setattr(
        indexer_msa_mod, "_minimax_m3_aiter_sparse_pa_requested", lambda: True
    )
    reason = indexer_msa_mod.msa_indexer_unsupported_reason(**kwargs)
    assert reason is None or "AITER sparse PA attend" not in reason


def test_aiter_consolidated_qknorm_enabled(monkeypatch):
    from vllm._aiter_ops import rocm_aiter_ops

    monkeypatch.setattr("vllm._aiter_ops.is_aiter_found_and_supported", lambda: True)
    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)

    scale = torch.tensor([0.25])
    assert rocm_aiter_ops.fused_qknorm_idxrqknorm_enabled("auto")
    assert rocm_aiter_ops.fused_qknorm_idxrqknorm_enabled("fp8", scale, scale)
    assert rocm_aiter_ops.fused_qknorm_idxrqknorm_enabled("fp8_e4m3", scale, scale)
    assert not rocm_aiter_ops.fused_qknorm_idxrqknorm_enabled("fp8")
    assert not rocm_aiter_ops.fused_qknorm_idxrqknorm_enabled("fp8", scale, None)
    assert not rocm_aiter_ops.fused_qknorm_idxrqknorm_enabled("fp8_e5m2", scale, scale)

    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", False)
    assert not rocm_aiter_ops.fused_qknorm_idxrqknorm_enabled("auto")

    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)
    monkeypatch.setattr("vllm._aiter_ops.is_aiter_found_and_supported", lambda: False)
    assert not rocm_aiter_ops.fused_qknorm_idxrqknorm_enabled("auto")


def _fake_aiter_qknorm_args(kv_cache_dtype: str = "auto") -> dict:
    tensor = torch.empty(1)
    return {
        "qkv": tensor,
        "q_norm_weight": tensor,
        "k_norm_weight": tensor,
        "cos_sin_cache": tensor,
        "positions": tensor,
        "num_heads": 16,
        "num_kv_heads": 1,
        "rotary_dim": 64,
        "eps": 1e-6,
        "slot_mapping": tensor,
        "kv_cache_k": tensor,
        "kv_cache_v": tensor,
        "q_out": tensor,
        "kv_cache_dtype": kv_cache_dtype,
    }


def _install_fake_aiter_qknorm(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Stub `aiter.fused_qknorm_idxrqknorm` so mapping tests run without AITER."""
    import sys
    import types
    from typing import Any

    calls: list[dict] = []

    def fake_op(*args, **kwargs):
        calls.append(kwargs)

    existing = sys.modules.get("aiter")
    if existing is not None:
        monkeypatch.setattr(existing, "fused_qknorm_idxrqknorm", fake_op, raising=False)
    else:
        fake_mod: Any = types.ModuleType("aiter")
        fake_mod.fused_qknorm_idxrqknorm = fake_op
        monkeypatch.setitem(sys.modules, "aiter", fake_mod)
    return calls


def test_aiter_consolidated_qknorm_packed_shuffle_unequal_spans(monkeypatch):
    from vllm._aiter_ops import rocm_aiter_ops

    calls = _install_fake_aiter_qknorm(monkeypatch)
    call_args = _fake_aiter_qknorm_args()
    call_args["kv_cache_k"] = torch.empty(2, 1)
    call_args["kv_cache_v"] = torch.empty(1, 1)

    rocm_aiter_ops.fused_qknorm_idxrqknorm(**call_args)
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("kv_cache_dtype", "aiter_dtype", "passes_scales"),
    [
        ("auto", "auto", False),
        ("fp8", "fp8_e4m3_static", True),
        ("fp8_e4m3", "fp8_e4m3_static", True),
    ],
)
def test_aiter_consolidated_qknorm_dtype_and_layout_mapping(
    monkeypatch, kv_cache_dtype, aiter_dtype, passes_scales
):
    from vllm._aiter_ops import rocm_aiter_ops

    calls = _install_fake_aiter_qknorm(monkeypatch)
    call_args = _fake_aiter_qknorm_args(kv_cache_dtype)
    k_scale = torch.tensor([0.25])
    v_scale = torch.tensor([0.5])
    call_args.update(k_scale=k_scale, v_scale=v_scale)

    rocm_aiter_ops.fused_qknorm_idxrqknorm(**call_args)
    assert len(calls) == 1
    kwargs = calls[0]
    assert kwargs["kv_cache_dtype"] == aiter_dtype
    assert kwargs["index_cache_dtype"] == "auto"
    assert kwargs["block_size"] == 16
    assert kwargs["asm_layout"] is True
    if passes_scales:
        assert kwargs["k_scale"] is k_scale
        assert kwargs["v_scale"] is v_scale
    else:
        assert kwargs["k_scale"] is None
        assert kwargs["v_scale"] is None


def test_aiter_consolidated_qknorm_fp8_index_dtype_mapping(monkeypatch):
    from vllm._aiter_ops import rocm_aiter_ops

    calls = _install_fake_aiter_qknorm(monkeypatch)
    fp8 = current_platform.fp8_dtype()
    call_args = _fake_aiter_qknorm_args("fp8")
    call_args.update(
        k_scale=torch.tensor([0.25]),
        v_scale=torch.tensor([0.5]),
        index_cache=torch.empty(1, dtype=fp8),
        index_q_out=torch.empty(1, dtype=fp8),
        num_index_heads=1,
    )

    rocm_aiter_ops.fused_qknorm_idxrqknorm(**call_args)
    assert calls[0]["index_cache_dtype"] == "fp8"
    assert calls[0]["kv_cache_dtype"] == "fp8_e4m3_static"


@pytest.mark.parametrize("skip_index_branch", [False, True])
def test_aiter_consolidated_qknorm_full_and_skip_index_args(
    monkeypatch, skip_index_branch
):
    from vllm._aiter_ops import rocm_aiter_ops

    calls = _install_fake_aiter_qknorm(monkeypatch)
    call_args = _fake_aiter_qknorm_args()
    if skip_index_branch:
        call_args.update(skip_index_branch=True)
    else:
        tensor = torch.empty(1)
        call_args.update(
            index_q_norm_weight=tensor,
            index_k_norm_weight=tensor,
            num_index_heads=1,
            index_cache=tensor,
            index_q_out=tensor,
            index_slot_mapping=tensor,
        )

    rocm_aiter_ops.fused_qknorm_idxrqknorm(**call_args)
    kwargs = calls[0]
    assert kwargs["skip_index_branch"] is skip_index_branch
    if skip_index_branch:
        assert kwargs["index_q_norm_weight"] is None
        assert kwargs["index_k_norm_weight"] is None
        assert kwargs["index_cache"] is None
        assert kwargs["index_q_out"] is None
        assert kwargs["index_slot_mapping"] is None
    else:
        assert kwargs["index_q_norm_weight"] is not None
        assert kwargs["index_k_norm_weight"] is not None
        assert kwargs["index_cache"] is not None
        assert kwargs["index_q_out"] is not None
        assert kwargs["index_slot_mapping"] is not None


def test_aiter_consolidated_qknorm_rejects_fp8_e5m2(monkeypatch):
    from vllm._aiter_ops import rocm_aiter_ops

    monkeypatch.setattr("vllm._aiter_ops.is_aiter_found_and_supported", lambda: True)
    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)
    scale = torch.tensor([0.25])
    assert not rocm_aiter_ops.fused_qknorm_idxrqknorm_enabled("fp8_e5m2", scale, scale)


def test_aiter_sparse_pa_slot_rebase_preserves_page_offsets():
    slots = torch.tensor([0, 15, 16, 127, 128, 129, -1])
    actual = minimax_m3_rebase_slots_to_page16(slots, block_size=128)
    expected = torch.tensor([0, 15, 16, 127, 256, 257, -1])
    assert torch.equal(actual, expected)


@pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="The consolidated packed-SHUFFLE AITER op is ROCm-only",
)
@pytest.mark.parametrize("skip_index_branch", [False, True])
@pytest.mark.parametrize("fp8_index", [False, True])
def test_aiter_consolidated_qknorm_real_packed_shuffle(skip_index_branch, fp8_index):
    from vllm._aiter_ops import rocm_aiter_ops

    torch.manual_seed(20260831)
    num_tokens = 4
    num_heads = 16
    num_kv_heads = 1
    num_index_heads = 1
    rotary_dim = 64
    head_dim = 128
    logical_block_size = 128
    num_blocks = 3
    fp8_dtype = current_platform.fp8_dtype()

    qkv = torch.randn(
        num_tokens,
        (num_heads + 2 * num_kv_heads + num_index_heads + 1) * head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    weights = [
        torch.randn(head_dim, dtype=torch.bfloat16, device="cuda") for _ in range(4)
    ]
    cos_sin_cache = torch.randn(16, rotary_dim, dtype=torch.bfloat16, device="cuda")
    positions = torch.arange(num_tokens, dtype=torch.int64, device="cuda")
    logical_slots = torch.tensor([0, 127, 128, -1], dtype=torch.int64, device="cuda")
    slot_mapping = minimax_m3_rebase_slots_to_page16(logical_slots, logical_block_size)
    index_slot_mapping = logical_slots.clone()

    packed = torch.zeros(
        num_blocks,
        2,
        logical_block_size,
        head_dim,
        dtype=fp8_dtype,
        device="cuda",
    )
    x = 16 // packed.element_size()
    pages_per_side = logical_block_size // 16
    num_phys16 = num_blocks * 2 * pages_per_side
    kv_cache_k = packed.view(num_phys16, num_kv_heads, head_dim // x, 16, x)
    kv_cache_v = packed.view(num_phys16, num_kv_heads, 16 // x, head_dim, x)[
        pages_per_side:
    ]
    assert kv_cache_k.shape == (48, 1, 8, 16, 16)
    assert kv_cache_v.shape == (40, 1, 1, 128, 16)

    q_out = torch.zeros(
        num_tokens, num_heads * head_dim, dtype=torch.bfloat16, device="cuda"
    )
    index_dtype = fp8_dtype if fp8_index else torch.bfloat16
    if fp8_index:
        index_q_out = torch.empty(
            (num_tokens, num_index_heads * head_dim),
            dtype=index_dtype,
            device="cuda",
        )
        index_cache = torch.empty(
            (num_blocks, logical_block_size, head_dim),
            dtype=index_dtype,
            device="cuda",
        )
        index_q_out.view(torch.uint8).fill_(7)
        index_cache.view(torch.uint8).fill_(7)
    else:
        index_q_out = torch.full(
            (num_tokens, num_index_heads * head_dim),
            7,
            dtype=torch.bfloat16,
            device="cuda",
        )
        index_cache = torch.full(
            (num_blocks, logical_block_size, head_dim),
            7,
            dtype=torch.bfloat16,
            device="cuda",
        )
    scale = torch.tensor([0.02], dtype=torch.float32, device="cuda")

    kwargs = {}
    if not skip_index_branch:
        kwargs = {
            "index_q_norm_weight": weights[2],
            "index_k_norm_weight": weights[3],
            "index_cache": index_cache,
            "index_q_out": index_q_out,
            "index_slot_mapping": index_slot_mapping,
        }
    rocm_aiter_ops.fused_qknorm_idxrqknorm(
        qkv,
        weights[0],
        weights[1],
        cos_sin_cache,
        positions,
        num_heads,
        num_kv_heads,
        rotary_dim,
        1e-6,
        slot_mapping,
        kv_cache_k,
        kv_cache_v,
        q_out,
        "fp8",
        scale,
        scale,
        num_index_heads=num_index_heads,
        skip_index_branch=skip_index_branch,
        **kwargs,
    )
    torch.accelerator.synchronize()

    assert torch.isfinite(q_out).all()
    assert torch.count_nonzero(q_out) > 0
    assert torch.count_nonzero(packed) > 0
    if fp8_index:
        index_q_untouched = torch.all(index_q_out.view(torch.uint8) == 7)
        index_cache_untouched = torch.all(index_cache.view(torch.uint8) == 7)
        index_cache_t0 = torch.all(index_cache[0, 0].view(torch.uint8) == 7)
        index_cache_t127 = torch.all(index_cache[0, 127].view(torch.uint8) == 7)
        index_cache_t128 = torch.all(index_cache[1, 0].view(torch.uint8) == 7)
    else:
        index_q_untouched = torch.all(index_q_out == 7)
        index_cache_untouched = torch.all(index_cache == 7)
        index_cache_t0 = torch.all(index_cache[0, 0] == 7)
        index_cache_t127 = torch.all(index_cache[0, 127] == 7)
        index_cache_t128 = torch.all(index_cache[1, 0] == 7)
    if skip_index_branch:
        assert index_q_untouched
        assert index_cache_untouched
    else:
        assert not index_q_untouched
        assert not index_cache_t0
        assert not index_cache_t127
        assert not index_cache_t128


def test_indexer_cache_squeezes_to_contiguous_3d():
    """The indexer side cache is standardized 4D with H=1: under both layouts
    the allocator's logical view stays contiguous and squeezes (as
    `MiniMaxM3IndexerCache.bind_kv_cache` does) to the 3-dim
    [num_blocks, block_size, head_dim] cache the kernels consume."""
    nb = 5
    ispec = MLAAttentionSpec(
        block_size=BLOCK_SIZE, num_kv_heads=1, head_size=HEAD_DIM, dtype=DTYPE
    )
    shape_bytes = compute_layer_kv_cache_shape_bytes(ispec, nb)
    assert shape_bytes == (nb, 1, BLOCK_SIZE, HEAD_DIM * DTYPE.itemsize)
    assert _layer_stride_order(KVCacheLayout.LBNHC, 3) == (0, 1, 2)

    for layout in (KVCacheLayout.LBNHC, KVCacheLayout.LBHNC):
        iraw = torch.zeros(nb * ispec.page_size_bytes, dtype=torch.int8)
        view = dense_kv_cache_views(iraw, ispec, nb, 1, layout, BLOCK_SIZE)[0]
        assert tuple(view.shape) == (nb, 1, BLOCK_SIZE, HEAD_DIM)
        indexer_cache = view.squeeze(1)
        assert tuple(indexer_cache.shape) == (nb, BLOCK_SIZE, HEAD_DIM)
        assert indexer_cache.is_contiguous()


def test_hnd_allocation_is_packed_head_major():
    """Under HND the backend-visible logical view is the packed head-major
    physical allocation."""
    nb, bs, h, d = 4, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM
    logical = _main_kv_logical_shape(nb)
    stride_order = KVCacheLayout.LBHNC.layer_view_order

    physical_shape = tuple(logical[i] for i in stride_order)
    assert physical_shape == (nb, h, bs, 2 * d)

    inv_order = [stride_order.index(i) for i in range(len(stride_order))]
    raw = torch.empty(physical_shape, device="cuda", dtype=DTYPE)
    view = raw.permute(*inv_order)
    expected = raw.view((nb, h, bs, 2 * d))

    assert view.shape == expected.shape
    assert view.stride() == expected.stride()
    assert view.storage_offset() == expected.storage_offset()

    # Negative: the NHD stride order under HND does not reproduce the
    # head-major view.
    wrong_order = (0, 2, 1, 3)
    wrong_inv = [wrong_order.index(i) for i in range(len(wrong_order))]
    wrong_view = raw.view(tuple(logical[i] for i in wrong_order)).permute(*wrong_inv)
    assert wrong_view.stride() != expected.stride()


def test_main_cache_is_block_first_and_unpadded():
    """The allocator's contiguous-view branch (not the padded-strided branch)
    is used for the main GQA cache: its spec is unpadded and the physical
    layout keeps num_blocks as the first dimension under both layouts."""
    spec = _main_spec()
    # Unpadded -> allocator uses kv_tensor.view(...) rather than as_strided().
    assert spec.page_size_padded is None

    logical = _main_kv_logical_shape(4)
    for layout in (KVCacheLayout.LBNHC, KVCacheLayout.LBHNC):
        order = layout.layer_view_order
        inv_order = [order.index(i) for i in range(len(order))]
        # Physical first dim is num_blocks (block-first); required by the
        # padded-strided branch's block-first assumption if it were ever taken.
        assert inv_order[0] == 0
        assert logical[order[0]] == logical[0]


def _build_decode_inputs(
    seq_lens_list: tuple[int, ...],
    decode_query_len: int | tuple[int, ...] = 1,
    num_padded_reqs: int = 0,
):
    """Shared decode setup: uniform (int) or per-request (tuple) query tokens, a
    non-identity block table, and topk indices selecting the current block plus
    older causal blocks for each query token. Ragged batches get one padding
    token per padded request."""
    active_batch = len(seq_lens_list)
    batch = active_batch + num_padded_reqs
    if isinstance(decode_query_len, int):
        q_lens = (decode_query_len,) * active_batch
        total_q = batch * decode_query_len
    else:
        q_lens = decode_query_len
        total_q = sum(q_lens) + num_padded_reqs
    pages_per_req = [(s + BLOCK_SIZE - 1) // BLOCK_SIZE for s in seq_lens_list]
    max_blocks = max(pages_per_req)
    num_pages = sum(pages_per_req)
    physical_pages = torch.randperm(num_pages, device="cuda", dtype=torch.int32)
    block_table = torch.zeros(batch, max_blocks, device="cuda", dtype=torch.int32)
    base_page = 0
    for req_id, num_req_pages in enumerate(pages_per_req):
        block_table[req_id, :num_req_pages] = physical_pages[
            base_page : base_page + num_req_pages
        ]
        base_page += num_req_pages

    seq_lens = torch.tensor(
        (*seq_lens_list, *([0] * num_padded_reqs)),
        device="cuda",
        dtype=torch.int32,
    )
    q = torch.randn(total_q, NUM_Q_HEADS, HEAD_DIM, device="cuda", dtype=DTYPE)

    topk_idx = torch.full(
        (NUM_KV_HEADS, total_q, TOPK),
        -1,
        device="cuda",
        dtype=torch.int32,
    )
    token_id = 0
    for seq_len, query_len in zip(seq_lens_list, q_lens):
        for local_q in range(query_len):
            query_pos = seq_len - query_len + local_q
            current_block = query_pos // BLOCK_SIZE
            older_blocks = torch.randperm(
                current_block, device="cuda", dtype=torch.int32
            )
            selected = torch.cat(
                [
                    torch.tensor([current_block], device="cuda", dtype=torch.int32),
                    older_blocks[: TOPK - 1],
                ]
            )
            topk_idx[:, token_id, : selected.numel()] = selected
            token_id += 1

    return q, block_table, seq_lens, topk_idx, num_pages


@pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="MiniMax-M3 AITER sparse PA is ROCm-only",
)
def test_aiter_sparse_block_table_handles_padded_decode_rows():
    """Zero-length padded decode rows must produce empty sparse attention."""
    from vllm.models.minimax_m3.amd.ops.sparse_pa import (
        PAGES_PER_SPARSE_BLOCK,
        minimax_m3_build_sparse_block_table,
    )

    topk_idx = torch.tensor(
        [[[1, 0, -1], [0, 1, -1]]],
        device="cuda",
        dtype=torch.int32,
    )
    block_table = torch.tensor(
        [[5, 7], [11, 13]],
        device="cuda",
        dtype=torch.int32,
    )
    seq_lens = torch.tensor([129, 0], device="cuda", dtype=torch.int32)

    sparse_bt, sparse_ctx = minimax_m3_build_sparse_block_table(
        topk_idx, block_table, seq_lens
    )
    torch.accelerator.synchronize()

    expected_bt = torch.zeros_like(sparse_bt)
    expected_ctx = torch.tensor([129, 0], device="cuda", dtype=torch.int32)

    for slot, block_id in enumerate((0, 1)):
        base_phys = int(block_table[0, block_id]) * PAGES_PER_SPARSE_BLOCK
        start = slot * PAGES_PER_SPARSE_BLOCK
        expected_bt[0, start : start + PAGES_PER_SPARSE_BLOCK] = torch.arange(
            base_phys,
            base_phys + PAGES_PER_SPARSE_BLOCK,
            device="cuda",
            dtype=torch.int32,
        )

    assert torch.equal(sparse_ctx, expected_ctx)
    assert torch.equal(sparse_bt, expected_bt)


@pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="MiniMax-M3 AITER sparse PA is ROCm-only",
)
def test_aiter_decode_sparse_block_table_supports_spec_decode():
    """AITER sparse PA needs one compact page-16 table per speculative query.

    The decode indexer flattens speculative rows as
    `req_id * decode_query_len + local_q`. This verifies that the ROCm AITER
    block-table adapter uses the same mapping before handing rows to Gluon.
    """
    from vllm.models.minimax_m3.amd.ops.sparse_pa import (
        PAGES_PER_SPARSE_BLOCK,
        minimax_m3_build_sparse_block_table_decode,
    )

    decode_query_len = 4
    seq_lens = torch.tensor([260, 132, 0], device="cuda", dtype=torch.int32)
    block_table = torch.tensor(
        [
            [5, 7, 11],
            [13, 17, 19],
            [0, 0, 0],
        ],
        device="cuda",
        dtype=torch.int32,
    )
    topk_idx = torch.tensor(
        [
            [
                [2, 0, 3, -1],
                [0, 2, 3, -1],
                [2, 1, 0, -1],
                [1, 2, 0, -1],
                [1, 0, 2, -1],
                [0, 1, 2, -1],
                [1, -1, 0, -1],
                [0, 2, 1, -1],
                [0, 1, -1, -1],
                [0, 1, -1, -1],
                [0, 1, -1, -1],
                [0, 1, -1, -1],
            ]
        ],
        device="cuda",
        dtype=torch.int32,
    )

    sparse_bt, sparse_ctx = minimax_m3_build_sparse_block_table_decode(
        topk_idx, block_table, seq_lens, decode_query_len
    )
    torch.accelerator.synchronize()

    expected_bt = torch.zeros_like(sparse_bt)
    expected_ctx = torch.empty_like(sparse_ctx)
    topk_cpu = topk_idx.cpu()[0].tolist()
    block_table_cpu = block_table.cpu()
    seq_lens_cpu = seq_lens.cpu().tolist()

    for row, selected_blocks in enumerate(topk_cpu):
        req_id = row // decode_query_len
        local_q = row - req_id * decode_query_len
        query_pos = seq_lens_cpu[req_id] - decode_query_len + local_q
        causal_len = max(query_pos + 1, 0)
        if causal_len == 0:
            expected_ctx[row] = 0
            continue
        self_block = query_pos // BLOCK_SIZE

        valid = [blk for blk in selected_blocks if 0 <= blk <= self_block]
        full_blocks = [blk for blk in valid if blk < self_block]
        tail_blocks = [blk for blk in valid if blk == self_block]
        ordered_blocks = full_blocks + tail_blocks

        for slot, block_id in enumerate(ordered_blocks):
            base_phys = int(block_table_cpu[req_id, block_id]) * PAGES_PER_SPARSE_BLOCK
            start = slot * PAGES_PER_SPARSE_BLOCK
            expected_bt[row, start : start + PAGES_PER_SPARSE_BLOCK] = torch.arange(
                base_phys,
                base_phys + PAGES_PER_SPARSE_BLOCK,
                device="cuda",
                dtype=torch.int32,
            )

        if tail_blocks:
            expected_ctx[row] = (
                len(full_blocks) * BLOCK_SIZE + causal_len - self_block * BLOCK_SIZE
            )
        else:
            expected_ctx[row] = min(len(valid) * BLOCK_SIZE, causal_len)

    assert torch.equal(sparse_ctx, expected_ctx)
    assert torch.equal(sparse_bt, expected_bt)


@pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="MiniMax-M3 fused decode top-k is ROCm-only",
)
@pytest.mark.parametrize("block_page_stride", [8, 16])
@pytest.mark.parametrize(
    "seq_lens_list",
    [
        [4097],
        [65537],
        [1, 129, 4097, 0],
        [127, 128, 129, 256, 4097, 0],
        [1, 127, 128, 129, 255, 256, 257, 4097, 0],
    ],
)
def test_amd_decode_fused_topk_emits_sparse_table(
    block_page_stride: int, seq_lens_list: list[int]
):
    """The fused selector must match top-k followed by table construction."""
    from vllm.models.minimax_m3.amd.ops.index_topk import (
        minimax_m3_index_decode as amd_minimax_m3_index_decode,
    )
    from vllm.models.minimax_m3.amd.ops.sparse_pa import (
        PAGES_PER_SPARSE_BLOCK,
        minimax_m3_build_sparse_block_table_decode,
    )

    torch.manual_seed(0)
    decode_query_len = 4
    seq_lens = torch.tensor(seq_lens_list, device="cuda", dtype=torch.int32)
    batch = seq_lens.numel()
    total_q = batch * decode_query_len
    max_seq_len = int(seq_lens.max())
    max_blocks = (max_seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE

    index_block_table = torch.zeros(
        (batch, max_blocks), device="cuda", dtype=torch.int32
    )
    for req_id, seq_len in enumerate(seq_lens.tolist()):
        num_blocks = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
        pages = torch.arange(max_blocks, device="cuda", dtype=torch.int32)
        index_block_table[req_id, :num_blocks] = torch.roll(pages, req_id)[:num_blocks]

    # The index cache and main-attention cache have independent physical page
    # mappings in production. Disjoint values make using the wrong table fail.
    attention_block_table = torch.full_like(index_block_table, -31337)
    for req_id, seq_len in enumerate(seq_lens.tolist()):
        num_blocks = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
        first_page = 10_000 + req_id * max_blocks
        attention_block_table[req_id, :num_blocks] = torch.arange(
            first_page + num_blocks - 1,
            first_page - 1,
            -1,
            device="cuda",
            dtype=torch.int32,
        )
    assert not torch.equal(index_block_table, attention_block_table)

    idx_q = torch.randn(total_q, 1, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    index_kv_cache = torch.randn(
        max_blocks,
        BLOCK_SIZE,
        HEAD_DIM,
        device="cuda",
        dtype=torch.bfloat16,
    )
    decode_kwargs = {
        "max_seq_len": max_seq_len,
        "topk": TOPK,
        "init_blocks": 0,
        "local_blocks": 1,
        "num_kv_heads": 1,
        "decode_query_len": decode_query_len,
        "max_decode_query_len": decode_query_len,
    }
    completion_counter = torch.zeros((1, total_q), device="cuda", dtype=torch.int32)

    expected_topk = amd_minimax_m3_index_decode(
        idx_q,
        index_kv_cache,
        index_block_table,
        seq_lens,
        completion_counter=completion_counter,
        **decode_kwargs,
    )
    expected_sparse_bt, expected_sparse_ctx = (
        minimax_m3_build_sparse_block_table_decode(
            expected_topk,
            attention_block_table,
            seq_lens,
            decode_query_len,
            block_page_stride,
        )
    )

    topk_out = torch.full_like(expected_topk, -27182)
    sparse_bt_out = torch.full(
        (total_q, TOPK * PAGES_PER_SPARSE_BLOCK),
        -27182,
        device="cuda",
        dtype=torch.int32,
    )
    sparse_ctx_out = torch.full((total_q,), -27182, device="cuda", dtype=torch.int32)
    actual_topk = amd_minimax_m3_index_decode(
        idx_q,
        index_kv_cache,
        index_block_table,
        seq_lens,
        out=topk_out,
        attention_block_table=attention_block_table,
        sparse_block_table_out=sparse_bt_out,
        sparse_context_lens_out=sparse_ctx_out,
        block_page_stride=block_page_stride,
        completion_counter=completion_counter,
        **decode_kwargs,
    )
    torch.accelerator.synchronize()

    assert actual_topk.data_ptr() == topk_out.data_ptr()
    assert torch.equal(actual_topk, expected_topk)
    assert torch.equal(sparse_bt_out, expected_sparse_bt)
    assert torch.equal(sparse_ctx_out, expected_sparse_ctx)
    assert torch.count_nonzero(completion_counter).item() == 0

    if seq_lens_list[-1] == 0:
        padded_rows = slice(total_q - decode_query_len, total_q)
        assert torch.all(actual_topk[:, padded_rows] == -1)
        assert torch.count_nonzero(sparse_bt_out[padded_rows]) == 0
        assert torch.count_nonzero(sparse_ctx_out[padded_rows]) == 0


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"], indirect=True)
@pytest.mark.parametrize(
    "seq_lens_list",
    [(130, 257), (129, 200, 384)],
)
@pytest.mark.parametrize("decode_query_len", [1, 4])
@pytest.mark.parametrize("num_padded_reqs", [0, 2])
def test_decode_sparse_attention_correctness(
    kv_layout: KVCacheLayout,
    seq_lens_list: tuple[int, ...],
    decode_query_len: int,
    num_padded_reqs: int,
):
    """Decode (split-K) parity under both layouts: this is the only coverage of
    the decode-site cache feed, and the strided HND case fails if the kernel
    ignores the cache strides."""
    torch.manual_seed(0)
    q, block_table, seq_lens, topk_idx, num_pages = _build_decode_inputs(
        seq_lens_list, decode_query_len, num_padded_reqs
    )
    kv_cache = _allocate_main_kv_via_contract(num_pages, kv_layout)

    actual = torch.empty_like(q)
    minimax_m3_sparse_attn_decode(
        q,
        kv_cache,
        topk_idx,
        block_table,
        seq_lens,
        NUM_KV_HEADS,
        SM_SCALE,
        actual,
        decode_query_len,
    )

    # Reuse the prefill reference: decode is a uniform query chunk ending at
    # seq_len - 1 for each request.
    active_batch = len(seq_lens_list)
    active_tokens = active_batch * decode_query_len
    q_lens_t = torch.full(
        (len(seq_lens_list),), decode_query_len, device="cuda", dtype=torch.int32
    )
    active_seq_lens = seq_lens[:active_batch]
    prefix_lens = active_seq_lens - q_lens_t
    expected = _reference_sparse_attn(
        q[:active_tokens],
        kv_cache,
        topk_idx[:, :active_tokens],
        block_table[:active_batch],
        q_lens_t,
        active_seq_lens,
        prefix_lens,
    )
    torch.accelerator.synchronize()

    error = (actual[:active_tokens].float() - expected.float()).abs()
    assert error.mean().item() < 2.5e-4
    assert error.max().item() < 1.7e-2


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"], indirect=True)
# Per-rank head counts of MiniMax-M3 (64 query / 4 KV heads) at TP1-TP8.
@pytest.mark.parametrize(
    ("num_q_heads", "num_kv_heads"),
    [(64, 4), (32, 2), (16, 1), (8, 1)],
    ids=["tp1", "tp2", "tp4", "tp8"],
)
# Adaptive verification gives each request 1 to 1 + K query tokens (K = 7).
@pytest.mark.parametrize(
    ("seq_lens_list", "q_lens_list"),
    [
        ((130, 257, 384), (1, 4, 2)),
        ((1, 129, 1025, 4096), (1, 8, 3, 1)),
        (
            tuple(128 + 61 * i for i in range(17)),
            tuple(1 + i % 8 for i in range(17)),
        ),
    ],
    ids=["3-reqs", "4-reqs-long", "17-reqs"],
)
def test_decode_sparse_attention_varlen_with_padded_rows(
    kv_layout: KVCacheLayout,
    num_q_heads: int,
    num_kv_heads: int,
    seq_lens_list: tuple[int, ...],
    q_lens_list: tuple[int, ...],
    monkeypatch: pytest.MonkeyPatch,
):
    # The shared decode helpers read the module-level head counts.
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "NUM_Q_HEADS", num_q_heads)
    monkeypatch.setattr(module, "NUM_KV_HEADS", num_kv_heads)
    set_random_seed(0)
    q, block_table, seq_lens, topk_idx, num_pages = _build_decode_inputs(
        seq_lens_list, q_lens_list, num_padded_reqs=2
    )
    active_seq_lens = seq_lens[: len(seq_lens_list)]
    active_q_lens = torch.tensor(q_lens_list, device="cuda", dtype=torch.int32)
    _, query_start_loc, token_to_req = _padded_ragged_decode_batch(
        active_seq_lens, active_q_lens
    )
    num_active_tokens = sum(q_lens_list)

    kv_cache = _allocate_main_kv_via_contract(num_pages, kv_layout)
    actual = torch.empty_like(q)
    minimax_m3_sparse_attn_decode(
        q,
        kv_cache,
        topk_idx,
        block_table,
        seq_lens,
        NUM_KV_HEADS,
        SM_SCALE,
        actual,
        decode_query_len=0,
        query_start_loc=query_start_loc,
        token_to_req_indices=token_to_req,
    )
    expected = _reference_sparse_attn(
        q[:num_active_tokens],
        kv_cache,
        topk_idx[:, :num_active_tokens],
        block_table[: len(seq_lens_list)],
        active_q_lens,
        active_seq_lens,
        active_seq_lens - active_q_lens,
    )
    torch.accelerator.synchronize()

    # Same bounds as the uniform decode parity tests. The kernel writes bf16
    # outputs; 1.7e-2 is about one bf16 ULP for magnitudes in [2, 4), and the
    # mean bound catches systematic errors that stay under one ULP.
    error = (actual[:num_active_tokens].float() - expected.float()).abs()
    assert error.mean().item() < 2.5e-4
    assert error.max().item() < 1.7e-2


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"], indirect=True)
@pytest.mark.parametrize("capture_graph", [False, True])
@pytest.mark.parametrize("num_reqs", [2, 17], ids=["split-k", "single-chunk"])
@pytest.mark.parametrize(
    "invalid_block", [-1, 1_000_000], ids=["sentinel", "out-of-range"]
)
def test_decode_sparse_attention_ignores_invalid_topk(
    kv_layout: KVCacheLayout, capture_graph: bool, num_reqs: int, invalid_block: int
):
    """Unused top-k entries must not be dereferenced as block-table indices."""
    torch.manual_seed(0)
    decode_query_len = 4
    seq_lens = torch.full(
        (num_reqs,), decode_query_len, device="cuda", dtype=torch.int32
    )
    seq_lens[1] = 4096
    q = torch.randn(
        seq_lens.numel() * decode_query_len,
        NUM_Q_HEADS,
        HEAD_DIM,
        device="cuda",
        dtype=DTYPE,
    )
    kv_cache = _allocate_main_kv_via_contract(1, kv_layout)

    # All logical blocks alias the single valid page. With a contiguous multi-row
    # table, row 1's raw pointer offset -1 resolves to the final element of row
    # 0. Poison that exact location so an unsafe load deterministically forms an
    # out-of-range KV-cache pointer.
    clean_block_table = torch.zeros(num_reqs, 32, device="cuda", dtype=torch.int32)
    block_table = clean_block_table.clone()
    block_table[0, -1] = 1_000_000
    topk_idx = torch.full(
        (NUM_KV_HEADS, q.shape[0], TOPK),
        -1,
        device="cuda",
        dtype=torch.int32,
    )
    topk_idx[..., 0] = 0
    # Request 1 has invalid entries both before and after its valid block.
    # Two requests produce empty split-K chunks; 17 put the full top-k in one
    # chunk, exercising neutral updates before and after a nonempty softmax.
    request_topk = topk_idx[:, decode_query_len : 2 * decode_query_len]
    request_topk.fill_(invalid_block)
    request_topk[..., TOPK // 2] = 0

    # A valid-only run isolates sentinel handling from BF16-vs-FP32 rounding.
    # Include block 0 exactly once; replacing sentinels with 0 would duplicate
    # its contribution. The general correctness test covers reference accuracy.
    valid_topk = torch.zeros(
        (NUM_KV_HEADS, q.shape[0], 1), device="cuda", dtype=torch.int32
    )
    expected = torch.empty_like(q)
    minimax_m3_sparse_attn_decode(
        q,
        kv_cache,
        valid_topk,
        clean_block_table,
        seq_lens,
        NUM_KV_HEADS,
        SM_SCALE,
        expected,
        decode_query_len,
    )
    actual = torch.empty_like(q)

    def run_decode() -> None:
        minimax_m3_sparse_attn_decode(
            q,
            kv_cache,
            topk_idx,
            block_table,
            seq_lens,
            NUM_KV_HEADS,
            SM_SCALE,
            actual,
            decode_query_len,
        )

    if capture_graph:
        # An unfixed kernel faults during capture and leaves the CUDA context
        # unusable. Run negative-control reproductions in a dedicated process.
        run_decode()
        current_platform.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_decode()
        for _ in range(3):
            graph.replay()
    else:
        run_decode()
    current_platform.synchronize()

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_decode_wrong_layout_breaks_parity():
    """Negative (AC-3/AC-5): consuming the physical HND buffer as if it were
    already contiguous-NHD (i.e. skipping the allocator's inverse permute)
    reorders the K/V content, so the decode output no longer matches the
    reference computed on the correct logical view. The mislabeled tensor keeps
    the same shape as the correct view, so the kernel stays in bounds."""
    torch.manual_seed(0)
    seq_lens_list = (130, 257)
    q, block_table, seq_lens, topk_idx, num_pages = _build_decode_inputs(seq_lens_list)

    # Physical HND storage [blocks, heads, block, packed_kv_dim].
    phys = torch.randn(
        (num_pages, NUM_KV_HEADS, BLOCK_SIZE, 2 * HEAD_DIM),
        device="cuda",
        dtype=DTYPE,
    )
    # Correct logical packed-HND view vs. the same bytes mislabeled as NHD
    # physical storage and then exposed as a logical cache.
    correct = phys
    wrong = phys.reshape(num_pages, BLOCK_SIZE, NUM_KV_HEADS, 2 * HEAD_DIM).permute(
        0, 2, 1, 3
    )

    q_lens_t = torch.ones(len(seq_lens_list), device="cuda", dtype=torch.int32)
    prefix_lens = seq_lens - q_lens_t
    expected = _reference_sparse_attn(
        q, correct, topk_idx, block_table, q_lens_t, seq_lens, prefix_lens
    )

    actual = torch.empty_like(q)
    minimax_m3_sparse_attn_decode(
        q, wrong, topk_idx, block_table, seq_lens, NUM_KV_HEADS, SM_SCALE, actual, 1
    )
    torch.accelerator.synchronize()
    assert (actual.float() - expected.float()).abs().max().item() > 1.7e-2


def test_main_cache_byte_identical_through_production_allocator():
    """AC-2: drive the real allocator (`create_kv_cache_views`) for the M3 main
    `AttentionSpec` under HND and assert the backend-visible view has the
    same shape, stride, and storage offset as the packed-HND allocation."""
    nb = 4
    spec = _main_spec()
    raw = torch.zeros(nb * spec.page_size_bytes, dtype=torch.int8)
    view = dense_kv_cache_views(raw, spec, nb, 1, KVCacheLayout.LBHNC, BLOCK_SIZE)[0]

    oracle = raw.view(DTYPE).view((nb, NUM_KV_HEADS, BLOCK_SIZE, 2 * HEAD_DIM))
    assert tuple(view.shape) == tuple(oracle.shape)
    assert view.stride() == oracle.stride()
    assert view.storage_offset() == oracle.storage_offset()


def test_padded_main_cache_is_flagged():
    """AC-2.1 negative: the M3 main cache relies on the allocator's
    contiguous-view branch (`page_size_padded is None`). A spec that sets
    `page_size_padded` is explicitly flagged rather than silently wrong-strided."""

    def _require_unpadded_block_first(spec, stride_order):
        inv_order = [stride_order.index(i) for i in range(len(stride_order))]
        assert spec.page_size_padded is None, (
            "main GQA cache must be unpadded to use the contiguous-view "
            "allocator branch"
        )
        assert inv_order[0] == 0, "main GQA cache must remain block-first"

    stride_order = KVCacheLayout.LBHNC.layer_view_order

    good = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_DIM,
        head_size_v=HEAD_DIM,
        dtype=DTYPE,
    )
    _require_unpadded_block_first(good, stride_order)  # passes

    padded = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_DIM,
        head_size_v=HEAD_DIM,
        dtype=DTYPE,
        page_size_padded=good.page_size_bytes + 128,
    )
    with pytest.raises(AssertionError):
        _require_unpadded_block_first(padded, stride_order)


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"], indirect=True)
def test_reshape_and_cache_flash_write_persists(kv_layout: KVCacheLayout):
    """AC-5 write path: the `reshape_and_cache_flash` write site now consumes
    packed-content K/V split views. Writing through those views must persist
    into the bound storage under both layouts."""
    torch.manual_seed(0)
    num_pages = 4
    kv_cache = _allocate_main_kv_via_contract(num_pages, kv_layout)
    with torch.no_grad():
        kv_cache.zero_()

    # Exactly the production write-site code under test.
    key_cache, value_cache = kv_cache.transpose(1, 2).split(HEAD_DIM, dim=-1)

    num_tokens = 12
    slot_mapping = torch.randperm(num_pages * BLOCK_SIZE, device="cuda")[
        :num_tokens
    ].to(torch.int64)
    key = torch.randn(num_tokens, NUM_KV_HEADS, HEAD_DIM, device="cuda", dtype=DTYPE)
    value = torch.randn(num_tokens, NUM_KV_HEADS, HEAD_DIM, device="cuda", dtype=DTYPE)
    scale = torch.ones((), device="cuda")
    ops.reshape_and_cache_flash(
        key, value, key_cache, value_cache, slot_mapping, "auto", scale, scale
    )
    torch.accelerator.synchronize()

    # Read back through the independent logical view; proves the writes landed
    # in the engine-bound storage, not a detached copy.
    for t in range(num_tokens):
        slot = int(slot_mapping[t].item())
        blk, intra = divmod(slot, BLOCK_SIZE)
        torch.testing.assert_close(kv_cache[blk, :, intra, :HEAD_DIM], key[t])
        torch.testing.assert_close(kv_cache[blk, :, intra, HEAD_DIM:], value[t])


# ---------------------------------------------------------------------------
# Query-tiled verify-decode (vllm-project/vllm#47763)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seq_lens_list", [(130, 257), (129, 200, 384)])
@pytest.mark.parametrize("decode_query_len", [1, 2, 4])
@pytest.mark.parametrize("num_padded_reqs", [0, 2])
@pytest.mark.parametrize("num_chunks", [1, 4])
def test_verify_decode_matches_per_token_decode(
    seq_lens_list: tuple[int, ...],
    decode_query_len: int,
    num_padded_reqs: int,
    num_chunks: int,
):
    """The q-tiled verify kernel must reproduce the per-token decode kernel.

    Both attend to exactly the blocks each query row selected, with the same
    causal bound, so this is an equivalence -- not a tolerance -- check up to
    fp accumulation order. `_build_decode_inputs` randomises each row's top-k
    independently, which is the adversarial case for the union path: rows share
    almost nothing, so the union is near dnum*topk.
    """
    from vllm.models.minimax_m3.common.ops.sparse_attn_verify import (
        minimax_m3_sparse_attn_verify_decode,
    )

    torch.manual_seed(0)
    q, block_table, seq_lens, topk_idx, num_pages = _build_decode_inputs(
        seq_lens_list, decode_query_len, num_padded_reqs
    )
    kv_cache = _allocate_main_kv_via_contract(num_pages, "NHD")

    expected = torch.empty_like(q)
    minimax_m3_sparse_attn_decode(
        q, kv_cache, topk_idx, block_table, seq_lens,
        NUM_KV_HEADS, SM_SCALE, expected, decode_query_len,
    )

    prefix_lens = (seq_lens - decode_query_len).clamp_min(0).to(torch.int32)
    actual = torch.empty_like(q)
    minimax_m3_sparse_attn_verify_decode(
        q, kv_cache, topk_idx, block_table, prefix_lens,
        NUM_KV_HEADS, SM_SCALE, actual, decode_query_len,
        num_chunks=num_chunks,
    )

    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("decode_query_len", [2, 4])
def test_verify_block_lists_union_and_mask(decode_query_len: int):
    """The union must be exactly the distinct ids, and bit r set iff row r
    selected that block. A wrong mask makes rows attend to blocks they never
    chose, which shows up as a silently wrong -- not crashing -- kernel."""
    from vllm.models.minimax_m3.common.ops.sparse_attn_verify import (
        build_verify_block_lists,
    )

    torch.manual_seed(0)
    num_reqs, topk = 3, 4
    topk_idx = torch.randint(
        0, 6, (NUM_KV_HEADS, num_reqs * decode_query_len, topk),
        device="cuda", dtype=torch.int32,
    )
    topk_idx[0, 0, -1] = -1  # a padded slot must be dropped, not indexed
    blocks, row_mask, union_size = build_verify_block_lists(
        topk_idx, num_reqs, decode_query_len
    )

    flat = topk_idx.view(NUM_KV_HEADS, num_reqs, decode_query_len, topk)
    for h in range(NUM_KV_HEADS):
        for b in range(num_reqs):
            rows = [set(x.item() for x in flat[h, b, r] if x >= 0)
                    for r in range(decode_query_len)]
            want = sorted(set().union(*rows))
            n = int(union_size[h, b])
            assert n == len(want), f"union size {n} != {len(want)}"
            got = [int(x) for x in blocks[h, b, :n]]
            assert got == want, f"union {got} != {want}"
            for i, blk in enumerate(got):
                for r in range(decode_query_len):
                    bit = (int(row_mask[h, b, i]) >> r) & 1
                    assert bit == (blk in rows[r]), (
                        f"block {blk} row {r}: mask bit {bit}"
                    )
