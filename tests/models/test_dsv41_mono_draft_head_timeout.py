# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU regression test for the DSpark sharded Markov draft-head poll timeout.

Runs the real Triton `_markov_head_kernel` with a mailbox that never receives the
peer words. A timed-out poll must end the process, not pass a token on. The launch
runs in a child process, as it takes its process down.
"""

import multiprocessing as mp
import signal

import pytest
import torch

from vllm.models.deepseek_v41.amd.mono import draft_head as D


def _launch(word: int) -> None:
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
    device = torch.device("cuda")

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
        num_warps=4,
        num_stages=1,
    )
    torch.accelerator.synchronize()

    assert int(tokens[0, 0].item()) == 5


@pytest.mark.parametrize(
    "word, exitcode",
    [
        (0, -signal.SIGABRT),
        (0x1FFFF - 5, -signal.SIGABRT),  # token 5 without this launch's tag
        ((1 << 33) | (0x1FFFF - 5), 0),
    ],
    ids=["zero_mailbox", "stale_token", "words_arrived"],
)
def test_draft_head_timeout_ends_the_process(
    word: int, exitcode: int, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    monkeypatch.chdir(tmp_path)  # an abort leaves a GPU core dump
    child = mp.get_context("spawn").Process(target=_launch, args=(word,))
    child.start()
    child.join()
    assert child.exitcode == exitcode
