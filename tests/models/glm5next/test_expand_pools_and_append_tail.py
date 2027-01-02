# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for expand_pools_and_append_tail tensor strides.

The fused GLM-5.3-Flash indexer kernel used to honor only row strides, so a
column-strided `pool_ids` view, a strided `seq_lens` vector, or a
column-strided `out` buffer silently produced wrong token indices.
"""

import pytest
import torch

from vllm.platforms import current_platform

# Bootstrap the glm5next package before importing kpool_compress directly: its
# import runs glm5next/__init__, which pulls model -> attention -> the indexer
# dispatcher (sparse_indexer) -> back into the nvidia/amd sparse_indexer
# modules. Production always enters via attention.py first.
# isort: off
import vllm.models.glm5next  # noqa: F401

if current_platform.is_rocm():
    from vllm.models.glm5next.amd.ops.kpool_compress import (  # noqa: E402
        expand_pools_and_append_tail,
    )
else:
    from vllm.models.glm5next.nvidia.ops.kpool_compress import (  # noqa: E402
        expand_pools_and_append_tail,
    )
# isort: on

ROWS, N_GROUPS, POOL_SIZE = 8, 4, 4
OUT_COLS = N_GROUPS * POOL_SIZE + POOL_SIZE - 1

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda() or current_platform.is_rocm()),
    reason="expand_pools_and_append_tail is a CUDA/ROCm Triton kernel",
)


def _reference(
    pool_ids: torch.Tensor,
    seq_lens: torch.Tensor,
    pool_size: int,
    seq_offset: int = 0,
) -> torch.Tensor:
    """Pure-torch replica of the fused identity-path expansion."""
    pool_ids = pool_ids.contiguous()
    seq_lens = seq_lens.contiguous()
    _, n_groups = pool_ids.shape
    topk = n_groups * pool_size
    out_cols = topk + pool_size - 1
    seq = seq_lens.to(torch.int32) + seq_offset
    tail_start = (seq // pool_size) * pool_size
    tail_count = seq - tail_start
    history_len = torch.minimum(tail_start, torch.full_like(tail_start, topk))

    cols = torch.arange(out_cols, device=pool_ids.device)
    group = cols // pool_size
    offset = cols % pool_size
    safe_group = group.clamp(max=n_groups - 1)
    pid = pool_ids[:, safe_group]
    hist = torch.where(pid >= 0, pid * pool_size + offset, -1)

    tail_off = cols[None, :] - history_len[:, None]
    is_history = cols[None, :] < history_len[:, None]
    is_tail = (tail_off >= 0) & (tail_off < tail_count[:, None])
    tail = tail_start[:, None] + tail_off
    out = torch.where(is_history, hist, -1)
    return torch.where(is_tail, tail.to(torch.int32), out).to(torch.int32)


def _inputs(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(0)
    pool_ids = torch.randint(
        -1, 32, (ROWS, N_GROUPS), dtype=torch.int32, device=device, generator=g
    )
    seq_lens = torch.randint(
        1, 128, (ROWS,), dtype=torch.int32, device=device, generator=g
    )
    return pool_ids, seq_lens


def test_contiguous_matches_reference():
    device = torch.device("cuda")
    pool_ids, seq_lens = _inputs(device)
    expected = _reference(pool_ids, seq_lens, POOL_SIZE)
    actual = expand_pools_and_append_tail(pool_ids, seq_lens, POOL_SIZE)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_column_strided_pool_ids_match_contiguous():
    """`base[:, ::2]` keeps the same pool ids with column stride 2."""
    device = torch.device("cuda")
    pool_ids, seq_lens = _inputs(device)
    base = torch.zeros(ROWS, N_GROUPS * 2, dtype=torch.int32, device=device)
    base[:, ::2] = pool_ids
    strided = base[:, ::2]
    assert strided.stride(1) == 2
    torch.testing.assert_close(strided, pool_ids, rtol=0, atol=0)

    expected = expand_pools_and_append_tail(pool_ids, seq_lens, POOL_SIZE)
    actual = expand_pools_and_append_tail(strided, seq_lens, POOL_SIZE)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        actual, _reference(pool_ids, seq_lens, POOL_SIZE), rtol=0, atol=0
    )


def test_row_strided_pool_ids_match_contiguous():
    device = torch.device("cuda")
    pool_ids, seq_lens = _inputs(device)
    base = torch.zeros(ROWS * 2, N_GROUPS, dtype=torch.int32, device=device)
    base[::2] = pool_ids
    strided = base[::2]
    assert strided.stride(0) == 2 * N_GROUPS
    torch.testing.assert_close(strided, pool_ids, rtol=0, atol=0)

    expected = expand_pools_and_append_tail(pool_ids, seq_lens, POOL_SIZE)
    actual = expand_pools_and_append_tail(strided, seq_lens, POOL_SIZE)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_strided_seq_lens_match_contiguous():
    """`base[::2]` is the layout of a 2-D `seq_lens[:, -1]` column slice."""
    device = torch.device("cuda")
    pool_ids, seq_lens = _inputs(device)
    base = torch.zeros(ROWS * 2, dtype=torch.int32, device=device)
    base[::2] = seq_lens
    strided = base[::2]
    assert strided.stride(0) == 2
    torch.testing.assert_close(strided, seq_lens, rtol=0, atol=0)

    expected = expand_pools_and_append_tail(pool_ids, seq_lens, POOL_SIZE)
    actual = expand_pools_and_append_tail(pool_ids, strided, POOL_SIZE)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        actual, _reference(pool_ids, seq_lens, POOL_SIZE), rtol=0, atol=0
    )


def test_column_strided_seq_lens_from_2d_slice_match_contiguous():
    device = torch.device("cuda")
    pool_ids, seq_lens = _inputs(device)
    table = torch.zeros(ROWS, 2, dtype=torch.int32, device=device)
    table[:, -1] = seq_lens
    strided = table[:, -1]
    assert strided.stride(0) == 2
    torch.testing.assert_close(strided, seq_lens, rtol=0, atol=0)

    expected = expand_pools_and_append_tail(pool_ids, seq_lens, POOL_SIZE)
    actual = expand_pools_and_append_tail(pool_ids, strided, POOL_SIZE)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_column_strided_out_matches_contiguous():
    """Writing through `out_buf[:, ::2]` must land on the logical columns."""
    device = torch.device("cuda")
    pool_ids, seq_lens = _inputs(device)
    expected = expand_pools_and_append_tail(pool_ids, seq_lens, POOL_SIZE)

    sentinel = 12345
    out_buf = torch.full(
        (ROWS, OUT_COLS * 2), sentinel, dtype=torch.int32, device=device
    )
    strided_out = out_buf[:, ::2]
    assert strided_out.stride(1) == 2
    result = expand_pools_and_append_tail(
        pool_ids, seq_lens, POOL_SIZE, out=strided_out
    )

    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(strided_out, expected, rtol=0, atol=0)
    skipped = out_buf[:, 1::2]
    assert torch.equal(skipped, torch.full_like(skipped, sentinel))


def test_combined_noncontiguous_inputs_and_out_match_reference():
    device = torch.device("cuda")
    pool_ids, seq_lens = _inputs(device)

    pool_base = torch.zeros(ROWS, N_GROUPS * 2, dtype=torch.int32, device=device)
    pool_base[:, ::2] = pool_ids
    seq_base = torch.zeros(ROWS * 2, dtype=torch.int32, device=device)
    seq_base[::2] = seq_lens
    out_buf = torch.full((ROWS, OUT_COLS * 2), -7, dtype=torch.int32, device=device)

    actual = expand_pools_and_append_tail(
        pool_base[:, ::2],
        seq_base[::2],
        POOL_SIZE,
        out=out_buf[:, ::2],
    )
    expected = _reference(pool_ids, seq_lens, POOL_SIZE)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(out_buf[:, ::2], expected, rtol=0, atol=0)
