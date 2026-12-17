# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The block-aligned draft window of the TokenSpeed MLA decode, on CPU."""

import pytest
import torch

from vllm.v1.attention.backends.mla.tokenspeed_mla import draft_window_tables

BLOCK = 64


def test_drops_the_blocks_wholly_outside_the_window():
    table = torch.arange(8, dtype=torch.int32)[None, :]
    lens = torch.tensor([8 * BLOCK], dtype=torch.int32)
    out_table, out_lens, out_total = draft_window_tables(
        256, 8, BLOCK, 1, table, lens, lens
    )
    # start = 512 - 7 - 256 = 249 -> 3 whole blocks are skipped
    assert out_table[0, :5].tolist() == [3, 4, 5, 6, 7]
    assert out_lens.tolist() == [8 * BLOCK - 3 * BLOCK]
    assert out_total is lens  # no context parallelism: the global lengths stay


def test_short_requests_keep_everything():
    table = torch.arange(4, dtype=torch.int32)[None, :]
    lens = torch.tensor([100], dtype=torch.int32)
    out_table, out_lens, _ = draft_window_tables(1024, 8, BLOCK, 1, table, lens, None)
    assert torch.equal(out_table, table)
    assert torch.equal(out_lens, lens)


def test_context_parallel_shifts_the_global_lengths():
    cp = 4
    table = torch.arange(8, dtype=torch.int32)[None, :]
    local = torch.tensor([8 * BLOCK], dtype=torch.int32)
    total = local * cp
    _, out_lens, out_total = draft_window_tables(256, 8, BLOCK, cp, table, local, total)
    skipped = (total.item() - 7 - 256) // cp // BLOCK * BLOCK
    assert out_lens.item() == local.item() - skipped
    assert out_total.item() == total.item() - skipped * cp


@pytest.mark.parametrize("cp", [8, 16])
def test_mixed_lengths_keep_causal_positions_across_ranks(cp):
    edge = 1031 + BLOCK * cp
    total = torch.tensor([8, 1031, 1032, edge - 1, edge, 65535], dtype=torch.int32)
    table = torch.arange(128, dtype=torch.int32).expand(len(total), -1)
    for rank in range(cp):
        local = (total + cp - 1 - rank) // cp
        pages, lengths, causal = draft_window_tables(
            1024, 8, BLOCK, cp, table, local, total
        )
        assert torch.equal(lengths, (causal + cp - 1 - rank) // cp)
        assert torch.equal(total - causal, pages[:, 0] * BLOCK * cp)
        assert torch.equal(causal[:3], total[:3])
        assert causal[3:5].tolist() == [edge - 1, 1031]
        assert lengths.max() <= (1031 + cp - 1) // cp + BLOCK
        assert (causal[3:] >= 1031).all()
        assert (causal[3:] < 1031 + BLOCK * cp).all()
