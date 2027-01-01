# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU regression test for the DeepSeek-V4.1 mono merged-head poll timeout.

Runs the real Triton final kernel and checks that a timed-out poll ends the process
instead of passing a token on, and that the words a launch read are cleared. The
launch runs in a child process, as a timeout takes its process down."""

import multiprocessing as mp
import signal

import pytest
import torch

from vllm.models.deepseek_v41.amd.mono.lm_head import merged as M


def _launch(word: int) -> None:
    vocab = 129280
    device = torch.device("cuda")

    bin_counts = torch.zeros(vocab, dtype=torch.int32, device=device)
    mail = torch.full((1,), word, dtype=torch.int64, device=device)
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
        num_warps=1,
    )
    torch.accelerator.synchronize()

    assert int(sampled[0, 0].item()) == 42
    assert int(mail[0].item()) == 0, "the word the row read must be cleared"


@pytest.mark.parametrize(
    "word, exitcode",
    [
        (0, -signal.SIGABRT),
        # token 42 without this launch's tag
        ((((1 << 32) - 1) << 17) | (0x1FFFF - 42), -signal.SIGABRT),
        ((1 << 49) | (0x1FFFF - 42), 0),
    ],
    ids=["zero_mailbox", "stale_token", "words_arrived"],
)
def test_final_kernel_timeout_ends_the_process(
    word: int, exitcode: int, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    monkeypatch.chdir(tmp_path)  # an abort leaves a GPU core dump
    child = mp.get_context("spawn").Process(target=_launch, args=(word,))
    child.start()
    child.join()
    assert child.exitcode == exitcode
