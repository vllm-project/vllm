# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's MNNVL all-reduce fused with its sublayer boundary."""

import pytest
import torch

from vllm.platforms import current_platform

MAX_TOKENS = 300


def _worker(rank, world_size, port, hidden_size):
    import torch.distributed as dist

    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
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
    workspace = ErgoAllReduceWorkspace(
        dist.new_group(backend="gloo"), hidden_size, MAX_TOKENS
    )
    f32 = lambda *shape: torch.rand(*shape, device="cuda") + 0.5  # noqa: E731

    def reduce(x):
        # Every rank sums the partial rows in rank order in fp32.
        rows = [torch.empty_like(x) for _ in range(world_size)]
        dist.all_gather(rows, x)
        acc = torch.zeros_like(x, dtype=torch.float32)
        for r in rows:
            acc += r.float()
        return acc.bfloat16()

    def check_mxfp8(next_input, quantized, swizzled):
        # Bit-exact with quantizing the kernel's own bf16 output.
        data, scale = mxfp8_e4m3_quantize(next_input)
        assert torch.equal(quantized.data.view(torch.uint8), data.view(torch.uint8))
        assert torch.equal(quantized.scale, scale)
        if not swizzled:
            assert quantized.scale_swizzled is None
            return
        tokens, cols = scale.shape
        t = torch.arange(tokens, device="cuda")[:, None]
        k = torch.arange(cols, device="cuda")[None]
        # FlashInfer's 128x4 layout; rows past `tokens` are padding.
        index = (
            t // 128 * 128 * cols + k // 4 * 512 + t % 32 * 16 + t % 128 // 32 * 4
        ) + k % 4
        assert torch.equal(quantized.scale_swizzled[index], scale)
        ref_swizzled = mxfp8_e4m3_quantize(next_input, True)[1]
        assert torch.equal(ref_swizzled[index], scale)

    def check(result, branch, residual, weights, shared, quant):
        *result, quantized = result
        if quant is None:
            assert quantized is None
        else:
            check_mxfp8(result[1], quantized, quant == "swizzled")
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

    # Token counts below, at and not divisible by the world size, up to the
    # workspace capacity, with and without the shared expert's rows and the
    # MXFP8 next input.
    cases = [
        (1, False, "swizzled"),
        (1, True, None),
        (world_size, True, "linear"),
        (3, False, None),
        (MAX_TOKENS - 1, True, "swizzled"),
        (MAX_TOKENS, False, "linear"),
        (2, True, "swizzled"),
    ]
    for iteration, (tokens, with_shared, quant) in enumerate(cases):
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
        kwargs = {
            "shared": shared,
            "shared_scale": weights[4] if with_shared else None,
            "mxfp8": quant is not None,
            "mxfp8_swizzled": quant == "swizzled",
        }
        checked = (branch, residual, weights, shared, quant)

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


@pytest.mark.parametrize("world_size", [2, 4, 8])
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
