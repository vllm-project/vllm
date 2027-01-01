# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark draft head of --monokernel at TP4 on CDNA4 (`ShardedMarkovHead`)
against the chain computed in torch: every token, launch after launch without a
wait between them, at changing request counts."""

import pytest
import ray
import torch
import torch.distributed as dist

from ..utils import (
    ensure_model_parallel_initialized,
    init_test_distributed_environment,
    multi_process_parallel,
)
from .test_dsv41_mono_head_merged import LOCAL, MAX_SKEW_CYCLES, TP, VOCAB, _on_cdna4

RANK, STEPS = 256, 5


def _chain(logits, w1, w2, prev):
    """`logits` [rows, STEPS, VOCAB]: each step's argmax with the bias of the
    token before it."""
    out = []
    for j in range(STEPS):
        bias = (w1[prev].float() @ w2.float().T).to(torch.bfloat16)
        total = (logits[:, j].float() + bias.float()).to(torch.bfloat16)
        prev = total.float().argmax(-1)
        out.append(prev)
    return torch.stack(out, 1)


def _check_draft_head(rank: int, tp_group, device) -> None:
    from vllm.models.deepseek_v41.amd.mono import draft_head

    g = torch.Generator().manual_seed(7)
    w1, w2 = (
        (torch.randn(VOCAB, RANK, generator=g) * 0.1).to(device, torch.bfloat16)
        for _ in range(2)
    )
    head = draft_head.ShardedMarkovHead(
        tp_group.cpu_group, rank, TP, device, rank * LOCAL, LOCAL, STEPS
    )
    counts = [n for n in (1, 2, 4, 5, 8, 16, 32) if n <= draft_head.MAX_ROWS]
    cases = []
    for n in counts * 3:
        logits = torch.randn(n, STEPS, VOCAB, generator=g).to(device, torch.bfloat16)
        ids = torch.randint(0, VOCAB, (n,), generator=g).to(device, torch.int32)
        local = logits[..., rank * LOCAL : (rank + 1) * LOCAL].reshape(-1, LOCAL)
        out = torch.full((n + 1, STEPS), -1, dtype=torch.int64, device=device)
        want = _chain(logits, w1, w2, ids.long())
        anchor = torch.arange(n, device=device)
        cases.append((local.contiguous(), ids, anchor, out, want))
    torch.accelerator.synchronize()
    dist.barrier(group=tp_group.cpu_group)
    for i, (local, ids, anchor, out, _) in enumerate(cases):
        if i % 4 == 0:
            torch.cuda._sleep((rank + i) % TP * MAX_SKEW_CYCLES // TP)
        head.launch(local, w1, w2, ids, anchor, out, len(ids))
    torch.accelerator.synchronize()

    bad = [
        (len(want), int((out[:-1] != want).sum()))
        for *_, out, want in cases
        if not torch.equal(out[:-1], want) or (out[-1] != -1).any()
    ]
    dist.barrier(group=tp_group.cpu_group)
    head.close()
    assert not bad, f"(requests, tokens that differ): {bad}"


@ray.remote(num_gpus=1, max_calls=1)
def _draft_head(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    from vllm.distributed.parallel_state import get_tp_group

    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        _check_draft_head(rank, get_tp_group(), device)


@pytest.mark.skipif(not _on_cdna4(), reason="the mono kernels target CDNA4")
def test_draft_head_matches_the_chain(monkeypatch: pytest.MonkeyPatch):
    if torch.accelerator.device_count() < TP:
        pytest.skip(f"needs {TP} GPUs")
    multi_process_parallel(monkeypatch, TP, 1, _draft_head)
