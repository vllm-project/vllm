# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark's Markov steps on a host's vocabulary shards (K31_DRF_NODE_MARKOV) give the
replicated steps' tokens and draft logits bit for bit."""

import socket
from types import SimpleNamespace as NS

import pytest
import torch
import torch.distributed as dist

P, V, RANK, SLOTS = 4, 163840, 512, 24


def _spec(k, reqs, live, gen, device):
    """The sampling inputs of `reqs` requests, of which `live` are real."""

    def ints(low, high, shape, dtype=torch.int64):
        return torch.randint(
            low, high, shape, generator=gen, device=device, dtype=dtype
        )

    slots = torch.randperm(SLOTS, generator=gen, device=device)[:reqs]
    slots[live:] = -1
    temperature = torch.ones(SLOTS, device=device)
    temperature[::3] = 0.0
    seeds = ints(-(1 << 62), 1 << 62, (SLOTS,))
    seeds[1] = -1
    return slots[:live], NS(
        num_speculative_steps=k,
        input_buffers=NS(input_ids=ints(0, V, (SLOTS * k,), torch.int32)),
        _anchor_idx=torch.arange(SLOTS, device=device) * k,
        sample_idx_mapping=slots.repeat_interleave(k),
        sample_pos=ints(1, 1 << 20, (SLOTS * k,)),
        temperature=temperature,
        seeds=seeds,
        draft_tokens=torch.zeros(SLOTS, k, dtype=torch.int64, device=device),
        draft_logits=NS(
            values=torch.zeros(SLOTS, k, V, dtype=torch.bfloat16, device=device),
            row_mapping=None,
        ),
    )


def _member(rank, port, k):
    from vllm.models.kimi_k3.nvidia.specialized_decode.drafter.markov import (
        FusedMarkov,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.drafter.node_markov import (
        NodeMarkov,
    )

    device = torch.device("cuda", rank)
    torch.accelerator.set_device_index(device)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=P,
        device_id=device,
    )
    group = dist.new_group(list(range(P)))
    dist.all_reduce(torch.ones(1, device=device), group=group)
    same = torch.Generator(device).manual_seed(0)
    own = torch.Generator(device).manual_seed(1 + rank)
    w1, w2 = (
        torch.randn(V, RANK, generator=same, device=device).to(torch.bfloat16)
        for _ in range(2)
    )
    fused = FusedMarkov(V, RANK, SLOTS, device, False)
    node = None
    # The last rank fills every row, the others leave padding rows.
    for reqs in (1, 9, 18):
        live = reqs if rank == P - 1 else reqs * rank // P
        slots, spec = _spec(k, reqs, live, own, device)
        base = torch.randn(reqs, k, V, generator=own, device=device).to(torch.bfloat16)
        fused.run(spec, reqs, base, w1, w2)
        tokens = spec.draft_tokens[:live].clone()
        logits = spec.draft_logits.values[slots].clone()

        if node is None:
            node = NodeMarkov(
                group, device, P, rank, 18, spec.draft_logits.values, w1, w2
            )
        rows = [torch.empty_like(base) for _ in range(P)]
        dist.all_gather(rows, base, group=group)
        shard = torch.cat([r.view(-1, P, V // P)[:, rank] for r in rows])
        spec.draft_tokens.fill_(-1)
        node.values.zero_()
        dist.barrier(group)
        node.exchange(spec, reqs)
        node.run(spec, reqs, shard, w1, w2)
        torch.accelerator.synchronize()
        dist.barrier(group)
        assert torch.equal(spec.draft_tokens[:live], tokens)
        assert torch.equal(
            node.values[slots].view(torch.int16), logits.view(torch.int16)
        )
    dist.destroy_process_group()


@pytest.mark.skipif(torch.accelerator.device_count() < P, reason="needs 4 GPUs")
@pytest.mark.parametrize("k", [5, 7])
def test_node_markov_matches_replicated_steps(k):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    torch.multiprocessing.spawn(_member, args=(port, k), nprocs=P)
