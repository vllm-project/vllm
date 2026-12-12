# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFlash/DSpark drafter efficiency (CPU unless marked):

- window_context_rows: with sliding-window draft layers, the context rows kept
  for the fc / K/V projection are exactly those whose draft K/V can be read:
  within `span` of the chunk end, or of a prefix-cache hit point (a multiple of
  the hit alignment) inside the chunk.
- gather_aux_rows packs the kept rows as adjacent column blocks (GPU).
- _staged_in_place recognises aux outputs written into the staged rows.
- The trim is an explicit draft-model capability, off for stock models.
"""

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu.spec_decode.dflash.utils import window_context_rows

SPAN = 2048 + 3 + 1


def _qsl(qlens):
    return np.concatenate([[0], np.cumsum(qlens)]).astype(np.int32)


def _needed(qlens, seq_ends, align):
    rows, base = [], 0
    for q, end in zip(qlens, seq_ends):
        start = end - q
        hits = [end] + (
            [h for h in range(start + 1, end) if h % align == 0] if align else []
        )
        for j in range(q):
            pos = start + j
            if q <= SPAN or any(h - SPAN <= pos < h for h in hits):
                rows.append(base + j)
        base += q
    return np.array(rows, dtype=np.int64)


CASES = [
    # (qlens, seq_ends): three long chunks, a fresh 16K prompt, a mix with
    # decode-sized requests, a chunk barely above the span.
    ([5461, 5461, 5462], [83821, 83821, 83822]),
    ([16384], [16384]),
    ([4, 9000, 1, 3000], [500, 40000, 77, 5400]),
    ([2053], [9000]),
]


@pytest.mark.parametrize("qlens,seq_ends", CASES)
@pytest.mark.parametrize("align", [None, 4096, 16384])
def test_window_context_rows_exact(qlens, seq_ends, align):
    got = window_context_rows(_qsl(qlens), np.array(seq_ends), SPAN, align)
    want = _needed(qlens, seq_ends, align)
    if want.size == sum(qlens):
        assert got is None
    else:
        assert got is not None and np.array_equal(got, want)


def test_window_context_rows_keeps_all():
    qsl = _qsl([16384])
    # Hits finer than the span: every row may be read later.
    assert window_context_rows(qsl, np.array([16384]), SPAN, 1024) is None
    # Decode-sized steps never trim.
    assert window_context_rows(_qsl([4, 4]), np.array([900, 30000]), SPAN, None) is None


def test_window_context_rows_three_long_chunks():
    rows = window_context_rows(
        _qsl([5461, 5461, 5462]), np.array([83821, 83821, 83822]), SPAN, None
    )
    assert rows.size == 3 * SPAN


def test_trim_is_an_explicit_draft_model_capability():
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM
    from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkForCausalLM

    assert DFlashQwen3ForCausalLM.trims_unread_context_rows is False
    assert Qwen3DSparkForCausalLM.trims_unread_context_rows is False


def test_staged_in_place_detects_column_blocks():
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import _staged_in_place

    width, count, rows = 8, 3, 16
    staging = torch.zeros(rows, count * width)
    views = [staging[:5, i * width : (i + 1) * width] for i in range(count)]
    assert _staged_in_place(views, staging)
    # Fresh outputs, a wrong order or a partial set are not in place.
    assert not _staged_in_place([v.clone() for v in views], staging)
    assert not _staged_in_place(views[::-1], staging)
    assert not _staged_in_place(views[:2], staging)
    assert not _staged_in_place([], staging)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("n", [0, 1, 6156])
def test_gather_aux_rows_matches_index_and_is_adjacent(n):
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import gather_aux_rows

    torch.manual_seed(n)
    aux = [
        torch.randn(16384, 7168 + 64, device="cuda").bfloat16()[:, :7168]
        for _ in range(5)
    ]
    index = torch.randperm(16384, device="cuda")[:n].sort().values
    kept = gather_aux_rows(aux, index)
    for h, k in zip(aux, kept):
        assert torch.equal(k, h[index])
    if n:
        # Adjacent column blocks of one row-major buffer.
        base = kept[0].data_ptr()
        for i, k in enumerate(kept):
            assert k.data_ptr() == base + i * 7168 * k.element_size()
            assert k.stride() == (5 * 7168, 1)
        assert torch.equal(
            torch.cat(kept, dim=-1), torch.cat([h[index] for h in aux], dim=-1)
        )
