# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regression test for the DSpark sharded Markov draft-head poll timeout.

Runs the real Triton `_markov_head_kernel` with the Triton interpreter and a
mailbox that never receives the peer words. A timed-out row must report the
named timeout error and write token 0, never an out-of-range payload token.
"""

import os

import pytest
import torch

from vllm.models.deepseek_v41.amd.mono import draft_head as D


@pytest.mark.parametrize(
    "word",
    [
        0,
        0x1FFFF - 42,  # payload gives token 0x1FFFF - (0x1FFFF - 42) = 42
    ],
    ids=["zero_mailbox", "stale_token_42"],
)
def test_draft_head_timeout_index_range(word: int) -> None:
    if not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("run with TRITON_INTERPRET=1 on CPU or on a GPU node")
    vocab = 16
    rows = 1
    steps = 1
    rank = 0
    tp = 4
    rank_width = 32
    tile = 16
    kc = 32
    lanes = 32
    rs = 1  # next_power_of_2(rows)
    lane_block = 16  # max(16, next_power_of_2(rows))
    mail_words = steps * tp * rs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = torch.zeros((lane_block * steps, vocab), dtype=torch.bfloat16, device=device)
    w1 = torch.zeros((vocab, rank_width), dtype=torch.bfloat16, device=device)
    w2 = torch.zeros((vocab, rank_width), dtype=torch.bfloat16, device=device)
    input_ids = torch.zeros(1, dtype=torch.int64, device=device)
    anchor = torch.zeros(rows, dtype=torch.int64, device=device)
    tokens = torch.full((rows, steps), -7, dtype=torch.int64, device=device)
    mail = torch.full((mail_words,), word, dtype=torch.int64, device=device)
    dummy = torch.zeros((mail_words,), dtype=torch.int64, device=device)
    p = [dummy.data_ptr()] * D.MAX_PEERS
    epoch = torch.zeros(1, dtype=torch.int32, device=device)
    done = torch.zeros(1, dtype=torch.int32, device=device)
    error = torch.zeros(1, dtype=torch.int32, device=device)
    best = torch.zeros((2, steps, lanes), dtype=torch.int64, device=device)
    count = torch.zeros((2, steps), dtype=torch.int32, device=device)
    D._markov_head_kernel[(1,)](
        base,
        base.stride(0),
        w1,
        w2,
        input_ids,
        anchor,
        tokens,
        tokens.stride(0),
        mail,
        *p,
        epoch,
        done,
        error,
        rank,
        0,
        vocab,
        best,
        count,
        ROWS=rows,
        STEPS=steps,
        RANK=rank_width,
        TP=tp,
        T=1,
        TILE=tile,
        SUB=1,
        RS=rs,
        L=lane_block,
        KC=kc,
        MAX_POLLS=2,
        FOLD=True,
        LANES=lanes,
        ERR_CODE=D.WAIT_ERR_DRAFT_HEAD_POLL,
        num_warps=4,
        num_stages=1,
    )
    if torch.cuda.is_available():
        torch.accelerator.synchronize()
    assert int(error.item()) == D.WAIT_ERR_DRAFT_HEAD_POLL
    assert int(tokens[0, 0].item()) == 0, (
        f"timed-out row emitted token {int(tokens[0, 0].item())}, "
        f"outside vocab 0..{vocab - 1}"
    )
