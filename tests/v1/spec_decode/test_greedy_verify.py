# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Greedy verification from the target argmax (batch-sharded sampling): the
vocab-parallel argmax and the verify kernel against the stock rejection sampler."""

import pytest
import torch

import vllm.v1.worker.gpu.sample.batch_shard as batch_shard
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import _greedy_verify_kernel
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

pytest.importorskip("triton")
if not current_platform.is_cuda_alike():
    pytest.skip("CUDA or ROCm required", allow_module_level=True)

DEVICE = torch.device(current_platform.device_type)


@pytest.mark.parametrize("seed", range(4))
def test_greedy_verify_matches_rejection_sample(seed: int):
    num_steps, vocab = 7, 50_000
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    # Requests with 1 (no drafts) to num_steps + 1 logits rows.
    rows = torch.randint(1, num_steps + 2, (37,), generator=gen).tolist()
    num_logits = sum(rows)
    logits = torch.randn(num_logits, vocab, device=DEVICE, generator=g)
    # Ties: the lowest token id wins in both paths.
    logits[::5, 123] = logits[::5, 4567] = logits[::5].max(dim=-1).values + 1
    argmax = logits.argmax(dim=-1)
    draft = torch.randint(0, vocab, (num_logits,), device=DEVICE, generator=g)
    cu = [0]
    for n in rows:
        start = cu[-1]
        accepted = int(torch.randint(0, n, (1,), generator=gen))
        # Row i verifies the draft in row i + 1.
        draft[start + 1 : start + 1 + accepted] = argmax[start : start + accepted]
        if accepted + 1 < n and accepted % 3 == 0:
            draft[start + 1 + accepted] = -1  # placeholder drafts are rejected
        cu.append(start + n)
    num_reqs = len(rows)
    cu_num_logits = torch.tensor(cu, dtype=torch.int32, device=DEVICE)
    idx_mapping = torch.arange(num_reqs, dtype=torch.int32, device=DEVICE)
    expanded_idx_mapping = idx_mapping.repeat_interleave(
        torch.tensor(rows, device=DEVICE)
    )
    expanded_local_pos = torch.cat(
        [torch.arange(n, dtype=torch.int32, device=DEVICE) for n in rows]
    )
    ref_sampled, ref_num_sampled = rejection_sample(
        target_logits=logits,
        draft_logits_cache=None,
        draft_sampled=draft,
        cu_num_logits=cu_num_logits,
        pos=torch.arange(num_logits, dtype=torch.int32, device=DEVICE),
        idx_mapping=idx_mapping,
        expanded_idx_mapping=expanded_idx_mapping,
        expanded_local_pos=expanded_local_pos,
        temperature=torch.zeros(num_reqs, dtype=torch.float32, device=DEVICE),
        seed=torch.arange(num_reqs, dtype=torch.int64, device=DEVICE),
        num_speculative_steps=num_steps,
    )

    sampled = torch.full((num_reqs, num_steps + 1), -7, device=DEVICE)
    num_sampled = torch.empty(num_reqs, dtype=torch.int32, device=DEVICE)
    _greedy_verify_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        greedy_argmax(logits),
        draft,
        cu_num_logits,
        BLOCK_SIZE=8,
    )
    assert num_sampled.tolist() == ref_num_sampled.tolist()
    for i, n in enumerate(num_sampled.tolist()):
        assert sampled[i, :n].tolist() == ref_sampled[i, :n].tolist()


@pytest.mark.parametrize("tp_size", [2, 4])
def test_tp_greedy_argmax_matches_full_rows(monkeypatch, tp_size: int):
    rows, width = 19, 5_000
    vocab = tp_size * width - 1_234  # the last shard ends in padding columns
    g = torch.Generator(device=DEVICE).manual_seed(tp_size)
    full = torch.randn(rows, tp_size * width, device=DEVICE, generator=g)
    full[:, vocab:] = 1e9  # padding columns past the vocabulary never win
    row_max = full[:, :vocab].max(dim=-1).values
    full[0, [width - 1, width]] = row_max[0] + 1  # tie across a shard boundary
    full[1, 7] = float("nan")  # NaN counts as -inf
    full[2, :vocab] = float("-inf")  # an all -inf row picks token 0
    expected = greedy_argmax(full[:, :vocab].contiguous())

    shards = list(full.split(width, dim=1))
    packed: list[torch.Tensor] = []

    def run(rank: int, gather) -> torch.Tensor:
        group = type("G", (), {"rank_in_group": rank, "world_size": tp_size})()
        monkeypatch.setattr(batch_shard, "get_tp_group", lambda: group)
        monkeypatch.setattr(batch_shard, "tensor_model_parallel_all_gather", gather)
        return batch_shard.tp_greedy_argmax(shards[rank].contiguous(), vocab)

    def collect(t: torch.Tensor, dim: int = 0) -> torch.Tensor:
        packed.append(t)
        return t.repeat(tp_size, 1)

    for rank in range(tp_size):  # collect every rank's (max, index) pairs
        run(rank, collect)
    for rank in range(tp_size):
        out = run(rank, lambda t, dim=0: torch.cat(packed, dim=0))
        assert out.tolist() == expected.tolist()
