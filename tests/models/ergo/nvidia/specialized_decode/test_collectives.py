# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo specialized decode collectives on 8 TP ranks (NVLink multicast)."""

import tempfile

import pytest
import torch
import torch.distributed as dist

from vllm.platforms import current_platform

TP, E, TOP_K, H = 8, 256, 8, 8192

pytestmark = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100)
    or torch.accelerator.device_count() < TP,
    reason="needs 8 SM100 GPUs",
)


def _rank(rank, store, check):
    torch.accelerator.set_device_index(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{store}", rank=rank, world_size=TP, device_id=dev
    )
    try:
        check(rank, dev)
    finally:
        dist.destroy_process_group()


def _run(check):
    with tempfile.TemporaryDirectory() as tmp:
        torch.multiprocessing.spawn(_rank, args=(f"{tmp}/store", check), nprocs=TP)


def _boundary_reference(partials, stream, w, eps, parts):
    post_w, bc, rc, next_w, scale = w
    total = partials.float().sum(0).bfloat16().float()
    branch = total[:, :H]
    if parts == 2:
        shared = total[:, H:]
        rms = torch.sqrt(shared.pow(2).mean(-1, keepdim=True) + eps)
        branch = (branch + (shared / rms * scale).bfloat16().float()).bfloat16()
        branch = branch.float()
    branch = branch * torch.rsqrt(branch.pow(2).mean(-1, keepdim=True) + eps) * post_w
    stream = bc * branch + rc * stream
    out = stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + eps) * next_w
    return stream, out.bfloat16()


def _boundary(rank, dev):
    from vllm.model_executor.layers.fused_moe.post_expert_norm import (
        fused_post_expert_finalize,
    )
    from vllm.models.ergo.nvidia.specialized_decode.boundary import FusedBoundary

    eps, expert_eps, local = 1e-12, 1e-6, E // TP
    for parts in (1, 2):
        fb = FusedBoundary(
            dist.group.WORLD, tp=TP, rank=rank, capacity=256, parts=parts, device=dev
        )
        g = torch.Generator(device=dev).manual_seed(0)
        w = [torch.rand(H, device=dev, generator=g) + 0.5 for _ in range(5)]
        scales = torch.rand(TP, local, H, device=dev, generator=g) + 0.5
        experts = (scales[rank], rank * local, expert_eps) if parts == 2 else None
        bound = fb.bind(eps, (*w[:4], w[4] if parts == 2 else None), experts)
        # Changing row counts keep the stages in step; 256 rows run in waves.
        for m in (9, 1, 16, 63, 256, 9):
            stream0 = torch.randn(m, H, device=dev, generator=g) * 3
            stream = stream0.clone()
            out = torch.empty(m, H, device=dev, dtype=torch.bfloat16)
            if parts == 1:
                partials = torch.randn(TP, m, H, device=dev, generator=g).bfloat16()
                bound.run(partials[rank].contiguous(), stream, out)
            else:
                ids = torch.stack(
                    [
                        torch.randperm(E, device=dev, generator=g)[:TOP_K]
                        for _ in range(m)
                    ]
                ).to(torch.int32)
                weights = torch.rand(m, TOP_K, device=dev, generator=g)
                shared = torch.randn(TP, m, H, device=dev, generator=g).bfloat16()
                routed = torch.empty(TP, m, H, device=dev, dtype=torch.bfloat16)
                for r in range(TP):
                    expert_map = torch.full((E,), -1, dtype=torch.int32, device=dev)
                    expert_map[r * local : (r + 1) * local] = torch.arange(
                        local, dtype=torch.int32, device=dev
                    )
                    mask = expert_map[ids] >= 0
                    n = int(mask.sum())
                    permuted = torch.full_like(ids, -1)
                    permuted[mask] = torch.randperm(n, device=dev, generator=g).int()
                    rows = torch.randn(n + 5, H, device=dev, generator=g).bfloat16()
                    fused_post_expert_finalize(
                        rows, scales[r], weights, expert_eps, 0.0, False, routed[r],
                        topk_ids=ids, expert_map=expert_map, permuted_idx=permuted,
                        round_routes=True,
                    )  # fmt: skip
                    if r == rank:
                        mine = (rows, permuted, ids, weights)
                partials = torch.cat([routed, shared], dim=-1)
                fb.mailboxes[1].publish(fb.publisher, shared[rank].contiguous())
                bound.publish(*mine)
                bound.run(None, stream, out)
            torch.accelerator.synchronize()
            ref_stream, ref_out = _boundary_reference(partials, stream0, w, eps, parts)
            err = (stream - ref_stream).abs()
            if parts == 1:
                assert err.max().item() < 1e-2
            else:  # Isolated BF16 rounding flips vs the reference's finalize.
                assert err.max().item() < 0.05 and err.mean().item() < 1e-5
            assert (out.float() - ref_out.float()).abs().max().item() < 0.05


def test_boundary():
    """The fused attention (one part) and MoE (two parts: each rank's routes
    finalized and published first, vs fused_post_expert_finalize)
    boundaries."""
    _run(_boundary)


def _markov_select(rank, dev):
    from vllm.models.ergo.nvidia.specialized_decode.drafter.comm import (
        PAIR_SENT,
        ROWS_CAP,
        LamportRows,
        compile_markov_select,
    )

    k, cap = 8, 16
    for nb in (100, 320, 512):
        select = compile_markov_select(TP, nb, cap, k, dev)
        boxes = [
            LamportRows(dist.group.WORLD, dev, (ROWS_CAP, 4 * TP), PAIR_SENT)
            for _ in range(2)
        ]
        for rows in (1, 9, 16, 3):
            g = torch.Generator(device=dev).manual_seed(rows * nb)
            # Coarse values: ties across programs and ranks.
            maxima = torch.randint(0, 20, (TP, cap, nb), generator=g, device=dev) / 2
            tokens = torch.randint(0, 1 << 20, (TP, cap, nb), generator=g, device=dev)
            prev = torch.zeros(rows, dtype=torch.int64, device=dev)
            draft = torch.zeros(rows, k, dtype=torch.int64, device=dev)
            for step in range(k):
                box, mc = boxes[step % 2].view()
                select(maxima[rank], tokens[rank], box, mc, rank, prev, draft, step)
            flat = maxima[:, :rows].permute(1, 0, 2).reshape(rows, -1)
            ref = tokens[:, :rows].permute(1, 0, 2).reshape(rows, -1)
            ref = ref.gather(1, flat.argmax(-1, keepdim=True))[:, 0]
            assert torch.equal(prev, ref)
            assert torch.equal(draft, ref[:, None].expand(-1, k))


def test_markov_select():
    """One sharded Markov step's token: the first largest maximum over
    (rank, program), as the replicated select picks it."""
    _run(_markov_select)
