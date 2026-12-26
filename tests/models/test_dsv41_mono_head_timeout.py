# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regression test for the DeepSeek-V4.1 mono merged-head poll timeout.

Runs the real Triton final kernel with the Triton interpreter on CPU (or a GPU
when available) and checks that a timed-out row cannot emit an out-of-range
token or write outside the vocabulary in bin_counts."""

import os

import pytest
import torch

from vllm.models.deepseek_v41.amd.mono.lm_head import merged as M



@pytest.mark.parametrize(
    "word",
    [
        0,
        (((1 << 32) - 1) << 17) | (0x1FFFF - 42),
    ],
    ids=["zero_mailbox", "stale_token_42"],
)
def test_final_kernel_timeout_index_range(word: int) -> None:
    if not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("run with TRITON_INTERPRET=1 on CPU or on a GPU node")
    vocab = 129280
    guard_len = 131072
    sentinel = 12345
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bin_counts = torch.zeros(guard_len, dtype=torch.int32, device=device)
    bin_counts[vocab:] = sentinel
    mail = torch.full((1,), word, dtype=torch.int64, device=device)
    err = torch.zeros(1, dtype=torch.int32, device=device)
    sampled = torch.full((1, 1), -7, dtype=torch.int64, device=device)
    num_sampled = torch.zeros(1, dtype=torch.int32, device=device)
    num_rejected = torch.zeros(1, dtype=torch.int32, device=device)
    cu_num_logits = torch.tensor([0, 1], dtype=torch.int32, device=device)
    idx_mapping = torch.tensor([0], dtype=torch.int64, device=device)
    expanded_local_pos = torch.tensor([0], dtype=torch.int64, device=device)
    logits_indices = torch.tensor([0], dtype=torch.int64, device=device)
    input_ids = torch.tensor([0], dtype=torch.int64, device=device)
    positions = torch.tensor([0], dtype=torch.int64, device=device)
    seq_lens = torch.tensor([1], dtype=torch.int32, device=device)
    prefill_len = torch.zeros(1, dtype=torch.int32, device=device)
    seeds = torch.tensor([0], dtype=torch.int64, device=device)
    rates = torch.zeros(1, dtype=torch.bfloat16, device=device)
    num_computed = torch.zeros(1, dtype=torch.int32, device=device)
    last_sampled = torch.zeros(1, dtype=torch.int64, device=device)
    qsl = torch.tensor([0, 1], dtype=torch.int32, device=device)
    all_tok = torch.zeros(8, dtype=torch.int64, device=device)
    total_len = torch.zeros(1, dtype=torch.int64, device=device)
    draft_tokens = torch.zeros((1, 2), dtype=torch.int64, device=device)
    drafted = torch.zeros(1, dtype=torch.int64, device=device)
    verified = torch.zeros(1, dtype=torch.int64, device=device)
    M._final_kernel[(1,)](
        mail,
        err,
        1,
        sampled,
        sampled.stride(0),
        num_sampled,
        num_rejected,
        cu_num_logits,
        idx_mapping,
        expanded_local_pos,
        logits_indices,
        input_ids,
        positions,
        seq_lens,
        prefill_len,
        seeds,
        rates,
        num_computed,
        last_sampled,
        bin_counts,
        bin_counts.stride(0),
        qsl,
        all_tok,
        all_tok.stride(0),
        total_len,
        draft_tokens,
        draft_tokens.stride(0),
        drafted,
        verified,
        0,
        S=1,
        TPS=1,
        TP=1,
        QP=1,
        ROWS_CAP=1,
        SYNTHETIC=False,
        POST=True,
        BINS=True,
        COUNTS=False,
        NUM_DRAFT=2,
        DBLOCK=2,
        MAX_POLLS=4,
        ERR_CODE=M.WAIT_ERR_LM_HEAD_POLL,
        num_warps=1,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    changed = [
        vocab + i
        for i in (bin_counts[vocab:] != sentinel).nonzero().flatten().tolist()
    ]
    assert int(err.item()) == M.WAIT_ERR_LM_HEAD_POLL, (
        "error word must carry WAIT_ERR_LM_HEAD_POLL on a poll timeout"
    )
    assert int(sampled[0, 0].item()) == 0, (
        f"timed-out row emitted token {int(sampled[0, 0].item())}"
    )
    assert int(bin_counts[0].item()) == 1, "timed-out row must count token 0 once"
    assert not changed, f"wrote outside vocab 0..{vocab - 1}: {changed[:3]}"
