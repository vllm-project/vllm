# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the decode top-k row->token mapping.

On non-uniform decode batches (`requires_padding` -- mixed plain-decode and
spec-verify requests, or variable MTP verify lens; taken on Hopper where the
varlen/flatten logits path is unavailable), the pool-topk rows follow the
PADDED `[batch_size, next_n]` grid: row `(b, t)` is flat decode token
`offset_b + t`. The former inline `dec_seq = positions[:n] + 1`
(`n = batch_size * next_n`) indexes the flat per-token layout with padded
coordinates, so rows after the first non-uniform request read another
request's positions and rows past the decode region read prefill tokens --
`expand_pools_and_append_tail` then anchors the tail at a foreign length.

These tests pin the defect with the exact production arithmetic and verify
the layout-aware replacement (`_decode_topk_seq_lens`), including the tail
expansion consequences via the pure-torch expand/append pair that the fused
kernel is documented to replicate.
"""

from types import ModuleType

import pytest
import torch

from vllm.platforms import current_platform

if current_platform.is_xpu():
    pytest.skip(
        "GLM-5.3-Flash does not currently support XPU.", allow_module_level=True
    )

# Bootstrap the glm5next package before importing kpool_compress directly: its
# import runs glm5next/__init__, which pulls model -> attention -> the indexer
# dispatcher (sparse_indexer) -> back into the nvidia/amd sparse_indexer
# modules. Production always enters via attention.py first.
# isort: off
import vllm.models.glm5next  # noqa: F401
from vllm.models.glm5next.nvidia.ops.kpool_compress import (  # noqa: E402
    append_tail_to_topk,
    expand_pools_to_tokens,
)
# isort: on

from vllm.models.glm5next.common.sparse_indexer import (
    _build_decode_gather_indices,
    _decode_topk_seq_lens,
    _fill_short_decode_causal_indices,
    _gather_decode_tokens_by_request,
)

indexer_mod: ModuleType
if current_platform.is_rocm():
    from vllm.models.glm5next.amd import sparse_indexer as amd_indexer_mod

    indexer_mod = amd_indexer_mod
else:
    from vllm.models.glm5next.nvidia import sparse_indexer as nvidia_indexer_mod

    indexer_mod = nvidia_indexer_mod

KPOOL = 4
TOPK_TOKENS = 16
SELECT_K = TOPK_TOKENS // KPOOL


def test_decode_gather_discards_full_graph_token_padding():
    """Adaptive verification can leave fewer live tokens than the graph size."""
    decode_lens = torch.tensor([3, 3, 0, 0], dtype=torch.int64)
    # Input graph padding exceeds the output row width and must be ignored.
    tokens = torch.arange(12, dtype=torch.int32)
    gather_indices = _build_decode_gather_indices(decode_lens, 3)

    out = _gather_decode_tokens_by_request(tokens, -1, gather_indices)

    assert out.tolist() == [
        [0, 1, 2],
        [3, 4, 5],
        [-1, -1, -1],
        [-1, -1, -1],
    ]


def test_decode_gather_without_graph_padding_is_unchanged():
    decode_lens = torch.tensor([1, 3, 2], dtype=torch.int64)
    tokens = torch.arange(6, dtype=torch.int32)
    gather_indices = _build_decode_gather_indices(decode_lens, 3)

    out = _gather_decode_tokens_by_request(tokens, -1, gather_indices)

    assert out.tolist() == [[0, -1, -1], [1, 2, 3], [4, 5, -1]]


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA")
@torch.inference_mode()
def test_decode_gather_cuda_graph_replays_with_smaller_live_budget():
    decode_lens = torch.full((4,), 3, dtype=torch.int64, device="cuda")
    tokens = torch.arange(12, dtype=torch.int32, device="cuda")

    def run_gather():
        gather_indices = _build_decode_gather_indices(decode_lens, 3)
        return _gather_decode_tokens_by_request(tokens, -1, gather_indices)

    # Warm allocation and gather kernels before capture.
    run_gather()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run_gather()

    decode_lens.copy_(torch.tensor([3, 3, 0, 0], dtype=torch.int64, device="cuda"))
    graph.replay()

    assert out.cpu().tolist() == [
        [0, 1, 2],
        [3, 4, 5],
        [-1, -1, -1],
        [-1, -1, -1],
    ]


def test_kpool_ops_dispatch_matches_platform():
    expected_backend = ".amd." if current_platform.is_rocm() else ".nvidia."
    assert expected_backend in indexer_mod.kpool_ops.__name__


def test_short_decode_fills_exact_causal_rows():
    topk = torch.full((3, 8), 99, dtype=torch.int32)
    positions = torch.tensor([0, 3, 7], dtype=torch.int64)

    assert _fill_short_decode_causal_indices(topk, positions, 3, 8, 8)
    assert topk.tolist() == [
        [0, -1, -1, -1, -1, -1, -1, -1],
        [0, 1, 2, 3, -1, -1, -1, -1],
        [0, 1, 2, 3, 4, 5, 6, 7],
    ]


def test_short_decode_leaves_buffer_unchanged_for_sparse_context():
    topk = torch.full((2, 8), 99, dtype=torch.int32)
    before = topk.clone()

    assert not _fill_short_decode_causal_indices(topk, torch.tensor([7, 8]), 2, 9, 8)
    assert torch.equal(topk, before)


def make_non_uniform_batch():
    """3 requests: plain decode (1 token), MTP verify (4), adaptive verify (3).

    Flat decode positions (production layout: decode tokens first, then any
    prefill tokens of the same batch):
      req0: [30]           (context len 30)
      req1: [100..103]     (verify at context len 100)
      req2: [7, 8, 9]      (verify at context len 7)
    Followed by 4 prefill tokens at positions 555..558 so the flat tensor is
    at least `n = 3 * 4` long, as it is in a real mixed batch.
    """
    decode_lens = torch.tensor([1, 4, 3], dtype=torch.int64)
    per_req_positions = [[30], [100, 101, 102, 103], [7, 8, 9]]
    flat_decode = [p for req in per_req_positions for p in req]
    positions = torch.tensor(flat_decode + [555, 556, 557, 558], dtype=torch.int64)
    return decode_lens, per_req_positions, positions


def expected_row_seq_lens(per_req_positions, batch_size, next_n):
    """Ground truth: row (b, t) -> pos + 1 for real rows, 0 for pad rows."""
    out = torch.zeros(batch_size * next_n, dtype=torch.int32)
    for b, req in enumerate(per_req_positions):
        for t, pos in enumerate(req):
            out[b * next_n + t] = pos + 1
    return out


def test_legacy_flat_layout_misaligns_and_bleeds():
    """The bug: `positions[:n] + 1` with padded-row coordinates reads other
    requests' positions and prefill positions."""
    decode_lens, per_req, positions = make_non_uniform_batch()
    batch_size = decode_lens.shape[0]
    next_n = int(decode_lens.max())
    n = batch_size * next_n
    assert n == 12

    legacy = positions[:n].to(torch.int32) + 1
    expected = expected_row_seq_lens(per_req, batch_size, next_n)

    # Row (1, 0): req1's first verify token (pos 100, seq 101) reads flat
    # index 4 -> req1's LAST verify token (pos 103). Its true tail token is
    # dropped and the tail anchors 3 tokens late.
    assert int(legacy[4]) == 104 and int(expected[4]) == 101

    # Rows (2, *): req2 starts at flat offset 5, but padded coordinates point
    # at flat indices 8..11 -- the batch's PREFILL positions.
    for t in range(3):
        assert int(legacy[2 * next_n + t]) >= 556, (
            "legacy row (2, t) should read prefill positions"
        )
    assert not torch.equal(legacy, expected)


def test_helper_uniform_layout_matches_flat_slice():
    """Uniform batches keep the flat shortcut (zero behavior/perf change)."""
    per_req = [[200, 201, 202, 203], [50, 51, 52, 53]]
    positions = torch.tensor([p for r in per_req for p in r], dtype=torch.int64)
    decode_lens = torch.tensor([4, 4], dtype=torch.int64)
    out = _decode_topk_seq_lens(positions, decode_lens, 8, 2, 4, requires_padding=False)
    assert torch.equal(out, positions[:8].to(torch.int32) + 1)


def test_helper_padded_layout_per_row():
    """Non-uniform batches map every padded row to its own token's position;
    pad rows get 0 (empty tail)."""
    decode_lens, per_req, positions = make_non_uniform_batch()
    out = _decode_topk_seq_lens(positions, decode_lens, 8, 3, 4, requires_padding=True)
    expected = expected_row_seq_lens(per_req, 3, 4)
    assert torch.equal(out, expected)
    # Pad rows (0, 1..3) and (2, 3) collapse to 0 -> no tail appended.
    assert out[1] == 0 and out[2] == 0 and out[3] == 0 and out[11] == 0


def expand_tail_region(dec_seq):
    """Run the production pure-torch expand + append pair (the fused kernel
    replicates it exactly on the identity path) and return each row's
    KPOOL - 1 tail columns, which follow its selected pools."""
    rows = dec_seq.shape[0]
    pool_ids = torch.arange(SELECT_K, dtype=torch.int64).expand(rows, SELECT_K)
    valid = torch.ones_like(pool_ids, dtype=torch.bool)
    expanded = expand_pools_to_tokens(pool_ids, valid, TOPK_TOKENS, KPOOL)
    seq_lens = dec_seq.to(torch.int32)
    pool_lens = (seq_lens // KPOOL).to(torch.int32)
    out = append_tail_to_topk(expanded, seq_lens, pool_lens, KPOOL)
    history_lens = (pool_lens * KPOOL).clamp(max=TOPK_TOKENS).tolist()
    return torch.stack([row[h : h + KPOOL - 1] for row, h in zip(out, history_lens)])


def test_tail_expansion_legacy_vs_fixed():
    """End-to-end tail consequence: the fixed mapping appends exactly the
    request's trailing incomplete pool; the legacy flat slice drops real tail
    tokens and emits indices far past the request's own sequence."""
    decode_lens, per_req, positions = make_non_uniform_batch()
    n = 12
    fixed = _decode_topk_seq_lens(
        positions, decode_lens, 8, 3, 4, requires_padding=True
    )
    legacy = positions[:n].to(torch.int32) + 1

    fixed_tail = expand_tail_region(fixed)
    legacy_tail = expand_tail_region(legacy)

    # Fixed: row (1, 0) (seq 101) keeps its single tail token 100; row (2, 2)
    # (seq 10) keeps its full trailing pool [8, 9].
    assert fixed_tail[4, 0].item() == 100
    assert fixed_tail[10, :2].tolist() == [8, 9]

    # Legacy: row (1, 0) loses its tail token (anchored at 104, count 0)...
    assert legacy_tail[4, 0].item() == -1
    # ...and row (2, 2) reads prefill position 557 -> tail indices 556/557,
    # way past req2's 10-token sequence -> out-of-bounds block-table reads.
    assert legacy_tail[10, :2].tolist() == [556, 557]

    assert not torch.equal(legacy_tail, fixed_tail)


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="Triton kernel")
def test_pooled_rows_keep_valid_prefix():
    """Attention backends read only the first valid-count entries of a top-k
    row (FlashAttention MLA sparse uses them as a page table). FULL CUDA graphs
    take the pooled decode path even when every pool fits, so a short row must
    not leave -1 gaps between its pools and its tail."""
    rows = [
        # (seq_len, selected pools, expected token indices)
        (3, [], [0, 1, 2]),
        (10, [0, 1], list(range(10))),
        (16, [0, 1, 2, 3], list(range(16))),
        (23, [4, 0, 2, 3], [16, 17, 18, 19, 0, 1, 2, 3, *range(8, 16), 20, 21, 22]),
    ]
    pool_ids = torch.tensor(
        [pools + [-1] * (SELECT_K - len(pools)) for _, pools, _ in rows],
        dtype=torch.int64,
        device="cuda",
    )
    seq_lens = torch.tensor([r[0] for r in rows], dtype=torch.int32, device="cuda")
    out = indexer_mod.kpool_ops.expand_pools_and_append_tail(pool_ids, seq_lens, KPOOL)
    width = TOPK_TOKENS + KPOOL - 1
    expected = [tokens + [-1] * (width - len(tokens)) for _, _, tokens in rows]
    assert out.tolist() == expected


def fwht128_quant_reference(q, fp8_dtype, fp8_max):
    """Torch reference of the indexer's query quantizer: Hadamard-128 in fp32,
    rounded to bf16, absmax-quantized at a power-of-two scale into `fp8_dtype`."""
    x = q.float()
    for stride in (1, 2, 4, 8, 16, 32, 64):
        a, b = x.view(-1, 64 // stride, 2, stride).unbind(2)
        x = torch.stack((a + b, a - b), 2).reshape(-1, 128)
    x = (x * 0.08838834764831845).to(torch.bfloat16).float()  # 1 / sqrt(128)
    absmax = x.abs().amax(1, keepdim=True).clamp(min=1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(absmax * (1.0 / fp8_max))))
    return (x / scale).clamp(-fp8_max, fp8_max).to(fp8_dtype), scale


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm query quantizer")
def test_rocm_indexer_query_is_stored_in_the_platform_fp8():
    """The ROCm query quantizer stores the platform's FP8, which its scoring
    kernels read: the bytes and scales of a torch reference in that format.
    E4M3FNUZ (gfx942) has half the range of E4M3FN and no -0, 0x80 is its NaN:
    a component that rounds to -0 is stored as +0."""
    from vllm.models.glm5next.amd.ops.kpool_compress import fwht128_quant_fp8

    fnuz = current_platform.is_fp8_fnuz()
    fp8_dtype, fp8_max = current_platform.fp8_dtype(), 224.0 if fnuz else 448.0
    # The rotation turns a quarter of the first two rows' components into
    # -d / sqrt(128). d = 1e-6 is far below half of the row's smallest FP8 step
    # and rounds to -0; d = 1e-5 is above it and stays the smallest negative
    # value (0x81). The third row's components are all 238 of its FN scale: a
    # limit of 240 instead of 224 would keep that scale and change its bytes.
    q = torch.zeros(3, 128, dtype=torch.bfloat16)
    q[:2, :2] = torch.tensor([1.0, -1.0])
    q[:2, 2] = torch.tensor([1e-6, 1e-5])
    q[2, 0] = 2.625
    expected, expected_scale = fwht128_quant_reference(q, fp8_dtype, fp8_max)
    stored, scale = fwht128_quant_fp8(q.cuda())
    assert stored.dtype == fp8_dtype
    expected, stored = expected.view(torch.uint8), stored.cpu().view(torch.uint8)

    fn, _ = fwht128_quant_reference(q, torch.float8_e4m3fn, 448.0)
    assert (fn.view(torch.uint8)[0] == 0x80).sum() == 32  # E4M3FN's -0
    assert (expected[1] == 0x81).sum() == 32
    assert (expected[2] == 0x77).all()
    assert expected_scale[2] == (2.0**-9 if fnuz else 2.0**-10)
    if fnuz:
        assert not (stored == 0x80).any()
    torch.testing.assert_close(stored, expected, rtol=0, atol=0)
    torch.testing.assert_close(scale.cpu(), expected_scale, rtol=0, atol=0)
