# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for the XPU Qwen4Exp QSA kernels.

The dense references come from `test_qsa_reference.py`.
"""

import itertools
import math

import pytest
import torch

from tests.models.qwen4_exp.test_qsa_reference import (
    _expand_qsa_indices_reference,
    _qsa_mqa_paged_reference,
    _qsa_select_paged_reference,
    _qsa_sparse_paged_attention_reference,
)
from vllm.models.qwen4_exp.xpu.ops import qsa as qsa_ops
from vllm.models.qwen4_exp.xpu.ops import qsa_indexer as qsa_indexer_ops
from vllm.models.qwen4_exp.xpu.ops.qsa_nvfp4 import qsa_store_nvfp4_cache
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import nvfp4_kv_cache_full_dim

pytestmark = pytest.mark.skipif(
    not current_platform.is_xpu() or not HAS_TRITON,
    reason="XPU QSA kernels require XPU and Triton",
)

DEVICE = "xpu"
FP8 = torch.float8_e4m3fn


@triton.jit
def _expand_selected_tokens_kernel(
    blocks_ptr,
    positions_ptr,
    out_ptr,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    tokens = qsa_indexer_ops.qsa_selected_tokens(
        blocks_ptr + row * BLOCK_TOPK,
        tl.load(positions_ptr + row),
        columns,
        BLOCK_TOPK,
        COMPRESS_RATIO,
    )
    tl.store(out_ptr + row * WIDTH + columns, tokens, mask=columns < WIDTH)


def _expand_selected_tokens(
    block_indices: torch.Tensor, query_positions: torch.Tensor, compress_ratio: int
) -> torch.Tensor:
    """Logical tokens the XPU attention kernel reads for each row's block IDs."""
    rows, block_topk = block_indices.shape
    width = qsa_indexer_ops.qsa_selection_width(block_topk, compress_ratio)
    out = torch.empty((rows, width), dtype=torch.int32, device=block_indices.device)
    _expand_selected_tokens_kernel[(rows,)](
        block_indices,
        query_positions,
        out,
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        WIDTH=width,
        BLOCK=triton.next_power_of_2(width),
    )
    return out


_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _nvfp4_quantize_reference(rows: torch.Tensor) -> torch.Tensor:
    """Torch twin of `_store_qat_row`: `[..., D]` -> `[..., D/2 + D/16]` uint8.

    Same fp32 ops in the same order (amax * (1/6), clamp, RTNE to e4m3, scaled
    midpoint comparisons), so the stored bytes must match bit for bit.
    """
    head_dim = rows.shape[-1]
    groups = rows.float().reshape(*rows.shape[:-1], head_dim // 16, 16)
    abs_x = groups.abs()
    amax = abs_x.amax(dim=-1)
    scale = (amax * (1.0 / 6.0)).clamp(2.0**-9, 448.0).to(FP8)
    s = scale.float().unsqueeze(-1)
    code = sum(
        cmp.to(torch.int32)
        for cmp in (
            abs_x > 0.25 * s,
            abs_x >= 0.75 * s,
            abs_x > 1.25 * s,
            abs_x >= 1.75 * s,
            abs_x > 2.5 * s,
            abs_x >= 3.5 * s,
            abs_x > 5.0 * s,
        )
    )
    nibbles = (code | (torch.signbit(groups).to(torch.int32) << 3)).flatten(-2)
    packed = (nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)).to(torch.uint8)
    return torch.cat((packed, scale.view(torch.uint8)), dim=-1)


def _nvfp4_dequant_reference(cache: torch.Tensor, head_dim: int) -> torch.Tensor:
    """`[..., D/2 + D/16]` uint8 NVFP4 rows -> `[..., D]` bf16 (exact).

    Dequantizes chunks of the leading dim into a preallocated output: the
    int64 nibble and fp32 intermediates of a whole paged cache are > 1 GiB."""
    lut = torch.tensor(
        _E2M1_VALUES + tuple(-v for v in _E2M1_VALUES), device=cache.device
    )
    out = torch.empty(
        *cache.shape[:-1], head_dim, device=cache.device, dtype=torch.bfloat16
    )
    step = max(1, (1 << 16) * cache.shape[0] // max(1, cache.shape[:-1].numel()))
    for start in range(0, cache.shape[0], step):
        chunk = cache[start : start + step]
        data = chunk[..., : head_dim // 2].long()
        scale = chunk[..., head_dim // 2 :].contiguous().view(FP8).float()
        nibbles = torch.stack((data & 0xF, data >> 4), dim=-1).flatten(-2)
        values = lut[nibbles] * scale.repeat_interleave(16, dim=-1)
        out[start : start + step] = values.to(torch.bfloat16)
    return out


def _assert_selection_matches(
    actual: torch.Tensor,
    expected: torch.Tensor,
    logits_args: tuple,
) -> None:
    """The kernel's top-k is unsorted and -1 padded, and wide rows can tie at
    the top-k boundary: compare each row's selected reference-logit multiset."""
    logits = _qsa_mqa_paged_reference(*logits_args)
    for row in range(actual.shape[0]):
        selected = actual[row][actual[row] >= 0]
        wanted = expected[row][expected[row] >= 0]
        assert selected.numel() == wanted.numel()
        assert selected.unique().numel() == selected.numel()
        torch.testing.assert_close(
            logits[row, selected.long()].sort().values,
            logits[row, wanted.long()].sort().values,
        )


@pytest.mark.parametrize(
    ("decode_query_len", "num_requests"),
    [(1, 2), (2, 2), (3, 2), (4, 2), (4, 33)],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, FP8])
def test_qsa_decode_selection_correctness(
    decode_query_len: int, num_requests: int, dtype: torch.dtype
) -> None:
    torch.manual_seed(1)
    heads, head_dim = 4, 128
    rows = num_requests * decode_query_len
    q = torch.randn(rows, heads, head_dim, device=DEVICE, dtype=torch.bfloat16).to(
        dtype
    )
    page_size, pages_per_request, max_sequence_length = (
        (16, 40, 2560) if num_requests > 32 else (4, 20, 320)
    )
    num_pages = num_requests * pages_per_request
    cache = torch.randn(
        num_pages, page_size, 1, head_dim, device=DEVICE, dtype=torch.bfloat16
    ).to(dtype)
    page_table = torch.randperm(num_pages, device=DEVICE, dtype=torch.int32).reshape(
        num_requests, pages_per_request
    )
    token_to_req = torch.repeat_interleave(
        torch.arange(num_requests, device=DEVICE, dtype=torch.int32),
        decode_query_len,
    )
    sequence_lengths = max_sequence_length - 4 * (
        torch.arange(num_requests, device=DEVICE, dtype=torch.int32) % 8
    )
    query_positions = torch.cat(
        [
            torch.arange(
                length - decode_query_len, length, device=DEVICE, dtype=torch.int32
            )
            for length in sequence_lengths.tolist()
        ]
    )
    visible_blocks = torch.minimum(
        (query_positions + 1) // 4,
        sequence_lengths.index_select(0, token_to_req.long()) // 4,
    )

    token_topk, compress_ratio = 2048, 4
    actual = torch.empty(
        (rows, token_topk // compress_ratio), device=DEVICE, dtype=torch.int32
    )
    qsa_indexer_ops.qsa_select_paged_decode(
        q,
        cache,
        page_table,
        visible_blocks,
        token_topk,
        compress_ratio,
        decode_query_len,
        actual,
    )
    expected = _qsa_select_paged_reference(
        q,
        cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        token_topk,
        compress_ratio,
    )
    _assert_selection_matches(
        actual,
        expected,
        (q, cache, page_table, token_to_req, visible_blocks),
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, FP8])
@pytest.mark.parametrize("seq_len_slack", [0, 1792])
@pytest.mark.parametrize("force_chunk", [False, True])
@pytest.mark.parametrize(
    ("query_lens", "sequence_lens"),
    [
        ([3, 33], [5120, 4224]),
        ([1030, 64], [5120, 4224]),
        ([1030, 64], [140_000, 139_264]),
    ],
    ids=["small-chunk", "large-chunk", "large-chunk-wide"],
)
def test_qsa_prefill_selection_correctness(
    monkeypatch: pytest.MonkeyPatch,
    seq_len_slack: int,
    force_chunk: bool,
    dtype: torch.dtype,
    query_lens: list[int],
    sequence_lens: list[int],
) -> None:
    # page_size=24 (does not divide the 64-aligned clipped width) and an
    # oversized page table, so the clipped logits width comes from
    # max_seq_len, not page geometry. seq_len_slack > 0 simulates the
    # spec-decode case where the bound is an over-estimate. force_chunk
    # drives the logits budget to one row per chunk.
    if force_chunk:
        monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "0")
    torch.manual_seed(2)
    rows, heads, head_dim = sum(query_lens), 4, 128
    q = torch.randn(rows, heads, head_dim, device=DEVICE, dtype=torch.bfloat16).to(
        dtype
    )
    pages_per_request = max(64, -(-max(sequence_lens) // (4 * 24)) + 1)
    num_pages = len(query_lens) * pages_per_request
    cache = torch.randn(
        num_pages, 24, 1, head_dim, device=DEVICE, dtype=torch.bfloat16
    ).to(dtype)
    page_table = torch.randperm(num_pages, device=DEVICE, dtype=torch.int32).reshape(
        len(query_lens), -1
    )
    token_to_req = torch.repeat_interleave(
        torch.arange(len(query_lens), device=DEVICE, dtype=torch.int32),
        torch.tensor(query_lens, device=DEVICE),
    )
    query_start_loc = torch.tensor(
        [0, *itertools.accumulate(query_lens)], device=DEVICE, dtype=torch.int32
    )
    sequence_lengths = torch.tensor(sequence_lens, device=DEVICE, dtype=torch.int32)
    query_positions = torch.cat(
        [
            torch.arange(length - query_len, length, device=DEVICE, dtype=torch.int32)
            for query_len, length in zip(
                query_lens, sequence_lengths.tolist(), strict=True
            )
        ]
    )
    token_topk, compress_ratio = 2048, 4
    visible_blocks = torch.minimum(
        (query_positions + 1) // compress_ratio,
        sequence_lengths.index_select(0, token_to_req.long()) // compress_ratio,
    )

    actual = torch.empty(
        (rows, token_topk // compress_ratio), device=DEVICE, dtype=torch.int32
    )
    qsa_indexer_ops.qsa_select_paged_prefill(
        q,
        cache,
        page_table,
        query_start_loc,
        visible_blocks,
        token_topk,
        compress_ratio,
        max(query_lens),
        actual,
        max_seq_len=sequence_lengths.max().item() + seq_len_slack,
    )
    expected = _qsa_select_paged_reference(
        q,
        cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        token_topk,
        compress_ratio,
    )
    _assert_selection_matches(
        actual,
        expected,
        (q, cache, page_table, token_to_req, visible_blocks),
    )


def test_qsa_block_expansion_correctness() -> None:
    """The selected-token helper the attention kernel uses matches the dense
    expansion of block IDs plus the open group's causal tail."""
    blocks = torch.tensor([[0, -1], [1, 0]], device=DEVICE, dtype=torch.int32)
    query_positions = torch.tensor([5, 10], device=DEVICE)
    sequence_lengths = torch.tensor([6, 11], device=DEVICE)
    # Row 0: 1 visible block + 2 tail; row 1: 2 blocks + 3 tail.
    actual = _expand_selected_tokens(blocks, query_positions, compress_ratio=4)
    expected = _expand_qsa_indices_reference(
        blocks, query_positions, sequence_lengths, compress_ratio=4, token_topk=8
    )

    torch.testing.assert_close(actual, expected)


_HEAD_DIM = 256
_COMPRESS_RATIO = 4
_BLOCK_TOPK = 2048 // _COMPRESS_RATIO
_NUM_SELECTED_PAGES = 64


def _attention_metadata(
    num_rows: int, num_requests: int, page_size: int
) -> tuple[torch.Tensor, ...]:
    """Block table, row requests, block IDs, positions and expanded tokens.

    Every third request is short-context (only its first few pages); the rest
    fill their cache. Adjacent rows overlap by six of each page's eight blocks.
    """
    # Keep the newest page outside the synthetic top-k as causal headroom.
    num_pages_per_request = _NUM_SELECTED_PAGES + 1
    num_cache_blocks = num_requests * num_pages_per_request
    block_table = (
        torch.randperm(num_cache_blocks, device=DEVICE)
        .reshape(num_requests, num_pages_per_request)
        .to(torch.int32)
    )
    rows_per_request = math.ceil(num_rows / num_requests)
    row_indices = torch.arange(num_rows, device=DEVICE, dtype=torch.int32)
    token_to_req = row_indices // rows_per_request
    # Uniform row split; the last request takes the remainder (possibly 0).
    request_row_counts = torch.full(
        (num_requests,), rows_per_request, device=DEVICE, dtype=torch.int32
    )
    request_row_counts[-1] = num_rows - rows_per_request * (num_requests - 1)
    context_lengths = torch.full(
        (num_requests,),
        num_pages_per_request * page_size - 1,
        device=DEVICE,
        dtype=torch.int32,
    )
    short_requests = torch.arange(num_requests, device=DEVICE) % 3 == 1
    context_lengths[short_requests] = request_row_counts[short_requests] + 8
    compressed_blocks_per_page = page_size // _COMPRESS_RATIO
    selection = torch.arange(_BLOCK_TOPK, device=DEVICE)
    selected_offsets = (
        selection // _NUM_SELECTED_PAGES + 2 * row_indices.unsqueeze(1)
    ) % compressed_blocks_per_page
    block_indices = (
        (selection % _NUM_SELECTED_PAGES) * compressed_blocks_per_page
        + selected_offsets
    ).to(torch.int32)
    query_positions = (
        context_lengths[token_to_req.long()]
        - request_row_counts[token_to_req.long()]
        + row_indices % rows_per_request
    ).to(torch.int64)
    logical_indices = _expand_selected_tokens(
        block_indices, query_positions, _COMPRESS_RATIO
    )
    return block_table, token_to_req, block_indices, query_positions, logical_indices


@pytest.mark.parametrize(
    (
        "num_rows",
        "num_query_heads",
        "num_kv_heads",
        "page_size",
        "use_prefill_config",
        "num_requests",
        "kv",
    ),
    [
        # `_select_config` split counts from the cap to the floor (rows x KV
        # heads x BLOCK_M), on production page sizes (784/800 at TP4, 1568/1600
        # at TP1/TP2, without / with MTP) and per-rank TP1/TP2/TP4 head splits.
        pytest.param(16, 12, 1, 1600, True, 3, "bf16", id="bp16_tp2_r16"),
        pytest.param(32, 6, 1, 800, True, 5, "bf16", id="bp32_tp4_r32"),
        pytest.param(64, 6, 1, 784, True, 5, "bf16", id="bp64_tp4_r64"),
        pytest.param(64, 24, 2, 1568, True, 7, "bf16", id="bp128_tp1_r64"),
        pytest.param(128, 24, 2, 1568, True, 7, "bf16", id="bp256_tp1_r128"),
        pytest.param(257, 6, 1, 800, True, 13, "bf16", id="bp257_tp4_r257"),
        pytest.param(513, 6, 1, 784, True, 17, "bf16", id="bp513_tp4_r513"),
        pytest.param(2048, 24, 2, 1600, True, 63, "bf16", id="bp4096_prefill"),
        pytest.param(2048, 24, 2, 1600, False, 63, "bf16", id="bp4096_uniform"),
        # fp8_e4m3 K/V caches (num_warps differs from bf16): decode and prefill.
        pytest.param(1, 24, 2, 1600, True, 2, "fp8", id="bp2_tp1_r1_fp8"),
        pytest.param(2048, 24, 2, 1600, True, 63, "fp8", id="bp4096_prefill_fp8"),
        # BLOCK_M 4 (fewer warps for fp8).
        pytest.param(1, 4, 1, 800, True, 2, "fp8", id="bp1_tp4_m4_r1_fp8"),
        # Large-magnitude Q (|Q| ~ 19, like RMS-normalized Q) and a few
        # dominant keys (peaky softmax).
        pytest.param(32, 6, 1, 800, True, 5, "fp8_hard", id="bp32_tp4_r32_fp8_hard"),
    ],
)
def test_qsa_sparse_paged_attention_correctness(
    num_rows: int,
    num_query_heads: int,
    num_kv_heads: int,
    page_size: int,
    use_prefill_config: bool,
    num_requests: int,
    kv: str,
) -> None:
    """QSA sparse paged attention over a BF16 or FP8 cache matches the dense
    reference. The fp8 cases cast Q and the K/V cache to e4m3 with a
    per-tensor K/V scale pair, so they also cover the host-side scale folding.
    """
    torch.manual_seed(2)
    block_table, token_to_req, block_indices, query_positions, logical_indices = (
        _attention_metadata(num_rows, num_requests, page_size)
    )
    q = torch.randn(
        num_rows, num_query_heads, _HEAD_DIM, device=DEVICE, dtype=torch.bfloat16
    )
    output_gate = torch.randn_like(q)
    kv_cache = torch.randn(
        block_table.numel(),
        page_size,
        num_kv_heads,
        2 * _HEAD_DIM,
        device=DEVICE,
        dtype=torch.bfloat16,
    )
    k_cache, v_cache = kv_cache.split(_HEAD_DIM, dim=-1)
    if kv == "bf16":
        k_scale, v_scale = 1.0, 1.0
    else:
        # A fixed non-unit pair (k != v) catches a k/v swap; stored values are
        # the scaled ones, as reshape_and_cache writes them.
        k_scale, v_scale = 0.5, 2.0
        if kv == "fp8_hard":
            q = q * 4.5
            k_cache[:, :2] = k_cache[:, :2] * 3.0
        q = q.to(FP8)
        # In place, then drop the bf16 parent: the 2048-row cases must fit 24 GB.
        k_cache = k_cache.div_(k_scale).to(FP8)
        v_cache = v_cache.div_(v_scale).to(FP8)
        del kv_cache

    # Poisoned out buffer: the assert below fails if any row is left unwritten.
    actual = torch.full(q.shape, torch.nan, device=DEVICE, dtype=torch.bfloat16)
    qsa_ops.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        block_indices,
        block_table,
        token_to_req,
        use_prefill_config=use_prefill_config,
        out=actual,
        k_scale=k_scale if kv != "bf16" else None,
        v_scale=v_scale if kv != "bf16" else None,
        output_gate=output_gate,
        positions=query_positions,
        compress_ratio=_COMPRESS_RATIO,
    )
    expected = _qsa_sparse_paged_attention_reference(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        _HEAD_DIM**-0.5,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    expected = expected * torch.sigmoid(output_gate)

    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("num_kv_heads", [1, 2])
def test_qsa_nvfp4_store_matches_reference(num_kv_heads: int) -> None:
    """The NVFP4 store writes exactly the reference E2M1 + E4M3 bytes.

    Inputs cover all code boundaries (exact midpoints), zeros with both signs,
    and groups that clamp the scale at both ends.
    """
    torch.manual_seed(3)
    head_dim, page_size, num_blocks = 256, 16, 5
    full_dim = nvfp4_kv_cache_full_dim(head_dim)
    num_rows = 50
    rows = torch.randn(num_rows, num_kv_heads, head_dim, device=DEVICE) * 3.0
    midpoints = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0], device=DEVICE
    ).repeat(2)
    rows[0, :, :16] = midpoints
    rows[1, :, :16] = -midpoints
    rows[2, :, :16] = 0.0
    rows[2, :, 16:32] = -0.0
    rows[3, :, :16] *= 1e-6  # scale clamps at 2^-9
    rows[4, :, :16] *= 1e3  # scale clamps at 448
    rows = rows.to(torch.bfloat16)
    cache = torch.zeros(
        num_blocks, page_size, num_kv_heads, full_dim, device=DEVICE, dtype=torch.uint8
    )
    # Scattered slots, plus a padded (-1) slot that must not be written.
    slots = torch.randperm(num_blocks * page_size, device=DEVICE)[:num_rows]
    slots[7] = -1
    qsa_store_nvfp4_cache(cache, slots, rows)

    expected = torch.zeros_like(cache)
    keep = slots >= 0
    flat = expected.view(-1, num_kv_heads, full_dim)
    flat[slots[keep].long()] = _nvfp4_quantize_reference(rows[keep])
    assert torch.equal(cache, expected)
    # Ties round half to even (0.25 -> 0, 0.75 -> 1, ..., 5 -> 4).
    assert torch.equal(
        _nvfp4_dequant_reference(cache.view(-1, num_kv_heads, full_dim), head_dim)[
            slots[0].long(), :, :16
        ].float(),
        torch.tensor([0.0, 1, 1, 2, 2, 4, 4, 6], device=DEVICE)
        .repeat(2)
        .expand(num_kv_heads, 16),
    )
    # The dequant reference inverts the encoding on representable values.
    representable = torch.tensor(_E2M1_VALUES, device=DEVICE)
    representable = torch.cat((representable, -representable)).repeat(16)
    representable = representable.to(torch.bfloat16).expand(2, num_kv_heads, -1)
    assert torch.equal(
        _nvfp4_dequant_reference(_nvfp4_quantize_reference(representable), head_dim),
        representable,
    )


@pytest.mark.parametrize(
    (
        "num_rows",
        "num_query_heads",
        "num_kv_heads",
        "page_size",
        "use_prefill_config",
        "num_requests",
    ),
    [
        # Shapes that fit next to a uint8 cache on a 24 GB card.
        pytest.param(1, 24, 2, 1600, True, 2, id="bp2_tp1_r1"),
        pytest.param(1, 8, 1, 1600, True, 2, id="bp1_tp2_m8_r1"),
        pytest.param(32, 6, 1, 800, True, 5, id="bp32_tp4_r32"),
        pytest.param(128, 24, 2, 1568, True, 7, id="bp256_tp1_r128"),
        pytest.param(257, 6, 1, 800, True, 13, id="bp257_tp4_r257"),
        # BLOCK_M 4 (Qwen4-35B-A3B at TP4) decodes even and odd dims separately.
        pytest.param(1, 4, 1, 800, True, 2, id="bp1_tp4_m4_r1"),
        pytest.param(64, 4, 1, 784, True, 5, id="bp64_tp4_m4_r64"),
    ],
)
def test_qsa_nvfp4_sparse_paged_attention_correctness(
    num_rows: int,
    num_query_heads: int,
    num_kv_heads: int,
    page_size: int,
    use_prefill_config: bool,
    num_requests: int,
) -> None:
    """NVFP4 K/V (written by the store kernel) matches the dense reference over
    the torch-dequantized cache, with BF16 Q and no per-tensor scales."""
    torch.manual_seed(2)
    block_table, token_to_req, block_indices, query_positions, logical_indices = (
        _attention_metadata(num_rows, num_requests, page_size)
    )
    full_dim = nvfp4_kv_cache_full_dim(_HEAD_DIM)
    q = torch.randn(
        num_rows, num_query_heads, _HEAD_DIM, device=DEVICE, dtype=torch.bfloat16
    )
    output_gate = torch.randn_like(q)
    # Combined [blocks, heads, page, 2 * full_dim] like the layer's cache, so
    # K/V are the same strided views the impl passes.
    kv_cache = torch.zeros(
        block_table.numel(),
        num_kv_heads,
        page_size,
        2 * full_dim,
        device=DEVICE,
        dtype=torch.uint8,
    )
    k_cache, v_cache = kv_cache.transpose(1, 2).split(full_dim, dim=-1)
    slots = torch.arange(block_table.numel() * page_size, device=DEVICE)
    for cache in (k_cache, v_cache):
        for start in range(0, slots.numel(), 1 << 16):
            chunk = slots[start : start + (1 << 16)]
            rows = torch.randn(
                chunk.numel(), num_kv_heads, _HEAD_DIM, device=DEVICE
            ).to(torch.bfloat16)
            qsa_store_nvfp4_cache(cache, chunk, rows)

    actual = torch.full(q.shape, torch.nan, device=DEVICE, dtype=torch.bfloat16)
    qsa_ops.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        block_indices,
        block_table,
        token_to_req,
        use_prefill_config=use_prefill_config,
        out=actual,
        output_gate=output_gate,
        positions=query_positions,
        compress_ratio=_COMPRESS_RATIO,
    )
    expected = _qsa_sparse_paged_attention_reference(
        q,
        _nvfp4_dequant_reference(k_cache, _HEAD_DIM),
        _nvfp4_dequant_reference(v_cache, _HEAD_DIM),
        logical_indices,
        block_table,
        token_to_req,
        _HEAD_DIM**-0.5,
    )
    expected = expected * torch.sigmoid(output_gate)

    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("block_topk", [8, 512])
@pytest.mark.parametrize("columns", [64, 1024])
@pytest.mark.parametrize("prefill", [False, True])
def test_xpu_qsa_selection_masks_invisible_and_pads_short_rows(
    block_topk, columns, prefill
):
    from vllm.models.qwen4_exp.xpu.ops.qsa_indexer import (
        qsa_select_paged_decode,
        qsa_select_paged_prefill,
    )

    q = torch.zeros((4, 1, 128), dtype=torch.bfloat16, device="xpu")
    q[:, :, :2] = 1
    cache = torch.zeros((columns // 16, 16, 1, 128), dtype=q.dtype, device=q.device)
    scores = torch.arange(columns, device=q.device).reshape(-1, 16)
    cache[:, :, 0, 0] = scores // 128
    cache[:, :, 0, 1] = (scores % 128) / 128
    page_table = torch.arange(columns // 16, dtype=torch.int32, device=q.device).repeat(
        4, 1
    )
    visible_counts = [0, 1, 7, columns]
    visible = torch.tensor(visible_counts, dtype=torch.int32, device=q.device)
    indices = torch.empty((4, block_topk), dtype=torch.int32, device=q.device)

    if prefill:
        query_start_loc = torch.arange(5, dtype=torch.int32, device=q.device)
        qsa_select_paged_prefill(
            q,
            cache,
            page_table,
            query_start_loc,
            visible,
            block_topk * 4,
            4,
            1,
            indices,
            columns * 4,
        )
    else:
        qsa_select_paged_decode(
            q, cache, page_table, visible, block_topk * 4, 4, 1, indices
        )

    expected = torch.full((4, block_topk), -1, dtype=torch.int32)
    for row, visible_count in enumerate(visible_counts):
        count = min(visible_count, block_topk)
        expected[row, :count] = torch.arange(
            visible_count - 1,
            visible_count - count - 1,
            -1,
            dtype=torch.int32,
        )
    actual = indices.cpu()
    torch.testing.assert_close(actual >= 0, expected >= 0, rtol=0, atol=0)
    torch.testing.assert_close(
        actual.sort(dim=-1).values, expected.sort(dim=-1).values, rtol=0, atol=0
    )
