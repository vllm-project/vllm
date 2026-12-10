# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numerical parity tests for QSA prefill row slicing."""

import pytest
import torch

from vllm.platforms import current_platform


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="QSA paged selection kernels require CUDA",
)
def test_qsa_select_paged_decode_sliced_matches_full_batch():
    """Verify sliced last-token paged selection matches gathering the same
    rows from full-batch prefill selection."""
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import qsa_select_paged_decode

    torch.manual_seed(0)
    device = torch.device("cuda")
    num_reqs = 3
    seq_lens = [2560, 3072, 3584]
    num_tokens = sum(seq_lens)
    compress_ratio = 4
    token_topk = 2048
    block_topk = token_topk // compress_ratio
    num_heads = 4
    head_dim = 64
    num_blocks = 256

    q = torch.randn(
        num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    k_cache = torch.randn(
        num_blocks, 16, 1, head_dim, dtype=torch.bfloat16, device=device
    )
    block_table = torch.arange(num_reqs * 64, dtype=torch.int32, device=device).view(
        num_reqs, 64
    )

    token_to_req = torch.cat(
        [
            torch.full((s,), r, dtype=torch.int32, device=device)
            for r, s in enumerate(seq_lens)
        ]
    )
    visible_blocks = torch.cat(
        [
            (
                torch.arange(1, s + 1, dtype=torch.int32, device=device)
                + compress_ratio
                - 1
            )
            // compress_ratio
            for s in seq_lens
        ]
    )
    select_rows = torch.tensor(
        [seq_lens[0] - 1, seq_lens[0] + seq_lens[1] - 1, num_tokens - 1],
        dtype=torch.int32,
        device=device,
    )

    out_full = torch.empty(num_tokens, block_topk, dtype=torch.int32, device=device)
    full_table = block_table.index_select(0, token_to_req.long())
    qsa_select_paged_decode(
        q,
        k_cache,
        full_table,
        visible_blocks,
        token_topk,
        compress_ratio,
        1,
        out_full,
        "auto",
    )

    sel = select_rows.long()
    out_sel = torch.empty(num_reqs, block_topk, dtype=torch.int32, device=device)
    sel_table = block_table.index_select(0, token_to_req.index_select(0, sel).long())
    qsa_select_paged_decode(
        q.index_select(0, sel),
        k_cache,
        sel_table,
        visible_blocks.index_select(0, sel),
        token_topk,
        compress_ratio,
        1,
        out_sel,
        "auto",
    )

    assert torch.equal(
        out_sel.sort(dim=-1).values,
        out_full.index_select(0, sel).sort(dim=-1).values,
    )
