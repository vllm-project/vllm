# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVFP4 QSA attention over HiSparse physical rows (single GPU, SM11x-12x)."""

import pytest
import torch

from vllm.models.qwen4_exp.nvidia.ops import qsa_nvfp4 as qsa_nvfp4_ops
from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_triton import (
    qsa_nvfp4_triton,
    qsa_nvfp4_triton_physical,
)
from vllm.models.qwen4_exp.nvidia.qsa_hisparse import expand_qsa_block_indices
from vllm.platforms import current_platform

requires_triton_nvfp4 = pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform.has_device_capability(110),
    reason="the Triton NVFP4 QSA kernel runs on SM11x-12x",
)

PAGE, HEADS, CR = 16, 2, 4


def _hisparse_slab(num_blocks: int, pad_rows: int, gen: torch.Generator):
    """NVFP4 K/V in a slab whose block stride is `PAGE + pad_rows` rows, like
    the HiSparse HMA slab (whose stride is rounded up to whole hot rows). Every
    byte starts as 0xFF, i.e. NaN E4M3 scales, so any read of an unwritten or
    padding row poisons the output."""
    stride_rows = PAGE + pad_rows
    row_bytes = HEADS * 2 * 144
    raw = torch.full(
        (num_blocks * stride_rows * row_bytes,), 0xFF, dtype=torch.uint8, device="cuda"
    )
    kv = raw.as_strided(
        (num_blocks, HEADS, PAGE, 2 * 144),
        (stride_rows * row_bytes, 2 * 144, row_bytes, 1),
    )
    k, v = kv.transpose(1, 2).split(144, dim=-1)
    slots = torch.arange(num_blocks * PAGE, device="cuda")
    for cache in (k, v):
        rows = torch.randn(
            slots.numel(),
            HEADS,
            256,
            device="cuda",
            dtype=torch.bfloat16,
            generator=gen,
        )
        qsa_nvfp4_ops.qsa_store_nvfp4_cache(cache, slots, rows)
    return k, v, stride_rows


@requires_triton_nvfp4
@pytest.mark.parametrize("num_rows", [1, 8, 64, 256])
@pytest.mark.parametrize("pad_rows", [0, 3])
@pytest.mark.parametrize("exact_counts", [False, True])
def test_qsa_nvfp4_triton_physical_matches_logical(num_rows, pad_rows, exact_counts):
    """Physical-row decode reads exactly what the logical path reads: same
    output bits, no NaN from padding rows or -1 entries."""
    gen = torch.Generator(device="cuda").manual_seed(31)
    num_blocks, block_topk = 64, 64
    k, v, stride_rows = _hisparse_slab(num_blocks, pad_rows, gen)
    table = torch.randperm(num_blocks, device="cuda", generator=gen).int().view(2, 32)
    token_to_req = torch.arange(num_rows, device="cuda", dtype=torch.int32) % 2
    positions = torch.randint(300, 512, (num_rows,), device="cuda", generator=gen)
    scores = torch.rand(num_rows, 128, device="cuda", generator=gen)
    visible = torch.arange(128, device="cuda") < ((positions + 1) // CR)[:, None]
    blocks = scores.masked_fill(~visible, -1).topk(block_topk).indices.int()
    blocks[0, block_topk // 2 :] = -1
    q, gate = torch.randn(
        2, num_rows, 16, 256, device="cuda", dtype=torch.bfloat16, generator=gen
    )

    expected = torch.empty_like(q)
    qsa_nvfp4_triton(
        q, k, v, blocks, table, token_to_req, positions, CR, expected, gate
    )
    assert not expected.isnan().any()

    # HiSparse maps each logical token to a flat physical row of the hot slab.
    width = block_topk * CR + CR - 1
    logical = torch.empty((num_rows, width), dtype=torch.int32, device="cuda")
    counts = torch.empty((num_rows,), dtype=torch.int32, device="cuda")
    expand_qsa_block_indices(blocks, positions, CR, logical, valid_counts_out=counts)
    safe = logical.clamp(min=0).long()
    pages = table.long()[token_to_req.long()[:, None], safe // PAGE]
    physical = torch.where(logical >= 0, pages * stride_rows + safe % PAGE, -1).int()
    if not exact_counts:
        counts = torch.full_like(counts, width)  # -1 entries alone mask padding

    out = torch.empty_like(q)
    qsa_nvfp4_triton_physical(q, k, v, physical, counts, out, gate)
    assert not out.isnan().any()
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@requires_triton_nvfp4
def test_qsa_nvfp4_triton_physical_ignores_out_of_range_rows():
    """Entries past the slab or past valid_counts are masked, not read."""
    gen = torch.Generator(device="cuda").manual_seed(37)
    k, v, stride_rows = _hisparse_slab(4, 3, gen)
    num_physical_rows = 3 * stride_rows + PAGE
    q, gate = torch.randn(
        2, 2, 16, 256, device="cuda", dtype=torch.bfloat16, generator=gen
    )
    rows = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device="cuda")
    physical = torch.cat(
        (
            torch.cat(
                (
                    rows,
                    torch.tensor(
                        [[num_physical_rows + 5]], device="cuda", dtype=torch.int32
                    ),
                ),
                1,
            ),
            torch.cat(
                (rows, torch.tensor([[PAGE]], device="cuda", dtype=torch.int32)), 1
            ),  # padding row
        )
    )
    counts = torch.tensor([5, 4], dtype=torch.int32, device="cuda")
    out = torch.empty_like(q)
    qsa_nvfp4_triton_physical(q, k, v, physical, counts, out, gate)
    assert not out.isnan().any()
    reference = torch.empty_like(q)
    qsa_nvfp4_triton_physical(
        q, k, v, rows.expand(2, 4).contiguous(), counts.clamp(max=4), reference, gate
    )
    torch.testing.assert_close(out, reference, atol=0, rtol=0)
