# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's MNNVL all-reduce fused with its sublayer boundary."""

import pytest
import torch

from vllm.platforms import current_platform


def _worker(rank, world_size, port, hidden_size):
    import torch.distributed as dist

    from vllm.models.ergo.nvidia.ops.allreduce_norm import (
        ErgoAllReduceWorkspace,
        allreduce_residual_norm,
    )
    from vllm.models.ergo.nvidia.ops.norm import residual_norm

    torch.accelerator.set_device_index(rank)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    workspace = ErgoAllReduceWorkspace(dist.new_group(backend="gloo"), hidden_size)
    one_row = max(t for t in range(1, 512) if workspace.fits(t, 1))
    two_rows = max(t for t in range(1, 512) if workspace.fits(t, 2))
    f32 = lambda *shape: torch.rand(*shape, device="cuda") + 0.5  # noqa: E731

    def reduce(x):
        # Every rank sums the partial rows in rank order in fp32.
        rows = [torch.empty_like(x) for _ in range(world_size)]
        dist.all_gather(rows, x)
        acc = torch.zeros_like(x, dtype=torch.float32)
        for r in rows:
            acc += r.float()
        return acc.bfloat16()

    def check(result, branch, residual, weights, shared):
        post_weight, branch_coef, residual_coef, next_weight, shared_scale = weights
        expected = residual_norm(
            reduce(branch),
            residual,
            post_weight,
            branch_coef,
            residual_coef,
            next_weight,
            1e-6,
            shared=None if shared is None else reduce(shared),
            shared_scale=None if shared is None else shared_scale,
        )
        # The shared and branch sums are rounded to bf16, so a reduction
        # ordered differently from the unfused kernel flips rare ties by one
        # bf16 ulp; stale or misplaced rows would differ everywhere.
        for out, ref, tol in zip(result, expected, (1e-4, 2**-7)):
            far = (out.float() - ref.float()).abs() > tol * (1 + ref.abs())
            assert far.sum() <= out.numel() // 10_000
        for out in result:
            gathered = [torch.empty_like(out) for _ in range(world_size)]
            dist.all_gather(gathered, out)
            assert all(torch.equal(g, gathered[0]) for g in gathered)

    # Exercise Lamport generations across batch sizes and boundary kinds.
    for iteration, (tokens, with_shared) in enumerate(
        [(1, False), (1, True), (one_row, False), (two_rows, True), (3, False)]
    ):
        torch.manual_seed(iteration)
        weights = tuple(f32(hidden_size) for _ in range(5))
        residual = torch.randn(tokens, hidden_size, device="cuda")
        torch.manual_seed(1000 * iteration + rank)
        branch, shared = (
            torch.randn(tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
            for _ in range(2)
        )
        branch[:, ::7] = -0.0
        if not with_shared:
            shared = None
        args = (branch, residual, *weights[:4], 1e-6, workspace)
        kwargs = {"shared": shared, "shared_scale": weights[4] if with_shared else None}
        checked = (branch, residual, weights, shared)

        check(allreduce_residual_norm(*args, **kwargs), *checked)
        torch.accelerator.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = allreduce_residual_norm(*args, **kwargs)
        for _ in range(3):
            branch.mul_(0.5)
            graph.replay()
            check(captured, *checked)
        graph.reset()
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("hidden_size", [4096, 8192])
def test_allreduce_residual_norm_matches_unfused(world_size, hidden_size):
    from torch.multiprocessing import spawn

    from vllm.utils.network_utils import get_open_port

    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"Requires {world_size} GPUs")
    if not (
        current_platform.is_cuda() and hasattr(torch.ops._C, "ergo_allreduce_norm")
    ):
        pytest.skip("Requires the Ergo all-reduce kernel")
    spawn(_worker, args=(world_size, get_open_port(), hidden_size), nprocs=world_size)
