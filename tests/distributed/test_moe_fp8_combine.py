# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP8 MoE combine (VLLM_MOE_AG_RS_FP8_COMBINE), for 2..8 ranks with uneven
token counts, in eager mode and replayed from a CUDA graph. Routing and
numerical error are checked separately: the exchange must give the same bits as
the same kernels with the all-to-all done by slicing, and the result must be
within the FP8 rounding bound of the exact fp32 sum. Also that it is off by
default and under VLLM_BATCH_INVARIANT."""

import os

import pytest
import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
from vllm.distributed.device_communicators.fp8_combine import (
    GROUP_SIZE,
    dequant_sum,
    quantize_rows,
)
from vllm.distributed.parallel_state import get_world_group
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_fp8_min_max,
)

from .eplb_utils import distributed_run, set_env_vars_and_device

HIDDEN = 5 * GROUP_SIZE


def _contributions(sizes: list[int], world_size: int, device) -> list[torch.Tensor]:
    """Each rank's expert outputs for all tokens, with per-row magnitudes
    spanning four orders of magnitude."""
    generator = torch.Generator().manual_seed(0)
    rows = sum(sizes)
    return [
        (
            torch.randn(rows, HIDDEN, generator=generator)
            * torch.logspace(-2, 2, rows)[torch.randperm(rows, generator=generator)][
                :, None
            ]
        )
        .to(torch.bfloat16)
        .to(device)
        for _ in range(world_size)
    ]


def _check(result, contributions, sizes, rank, reference=None):
    """Numerical error: `result` is within the FP8 rounding of the peer rows
    (half an e4m3 ulp, or half the subnormal step) plus the bf16 rounding of the
    exact fp32 sum; `reference` (a bf16 reduce-scatter) is within its own bf16
    rounding of the sum."""
    start, rows = sum(sizes[:rank]), sizes[rank]
    parts = [c[start : start + rows].float() for c in contributions]
    exact = torch.stack(parts).sum(0)
    fp8_max = get_fp8_min_max()[1]
    bound = exact.abs() * 2**-8
    for peer, part in enumerate(parts):
        if peer != rank:
            groups = part.view(rows, HIDDEN // GROUP_SIZE, GROUP_SIZE)
            scale = groups.abs().amax(-1, keepdim=True) / fp8_max
            bound += (groups.abs() * 2**-4 + scale * 2**-10).view(rows, HIDDEN)
    error = (result.float() - exact).abs()
    assert (error <= bound * 1.001 + 1e-6).all(), (error - bound).max()
    if reference is not None and rows:
        rs_bound = len(parts) * 2**-8 * torch.stack(parts).abs().sum(0)
        assert ((result.float() - reference.float()).abs() <= bound + rs_bound).all()
    if rows:
        rel = (error.norm() / exact.norm()).item()
        print(f"rank {rank} sizes {sizes}: relative error of the sum {rel:.4f}")


def _local_combine(contributions, sizes, rank):
    """What the combine returns on `rank`, with the all-to-all done by slicing:
    each peer's rows for `rank` quantized, in rank order, then summed with the
    rank's own rows. The kernels work row by row, so a correct exchange gives
    the same bits."""
    start, rows = sum(sizes[:rank]), sizes[rank]
    received = torch.cat(
        [
            quantize_rows(c[start : start + rows])
            for peer, c in enumerate(contributions)
            if peer != rank
        ]
    )
    own = contributions[rank][start : start + rows]
    return dequant_sum(own, received, len(contributions), rank)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Needs a GPU.")
@pytest.mark.parametrize("sizes", [[64, 64], [7, 0, 33], [16, 1, 0, 40], [9] * 8])
def test_dequant_sum(sizes):
    """The local math for every rank, with the all-to-all done by slicing."""
    world_size = len(sizes)
    contributions = _contributions(sizes, world_size, "cuda")
    for rank in range(world_size):
        start, rows = sum(sizes[:rank]), sizes[rank]
        c = contributions[rank]
        torch.testing.assert_close(
            quantize_rows(c, start, rows),
            torch.cat([quantize_rows(c[:start]), quantize_rows(c[start + rows :])]),
            rtol=0,
            atol=0,
        )
        _check(_local_combine(contributions, sizes, rank), contributions, sizes, rank)


def _fp8_combine_worker(env, world_size, sizes):
    set_env_vars_and_device(env)
    group = get_world_group()
    with set_current_vllm_config(VllmConfig()):
        comm = CudaCommunicator(
            group.cpu_group, group.device, group.device_group, unique_name="moe"
        )
    rank = comm.rank_in_group
    contributions = _contributions(sizes, world_size, group.device)
    hidden_states = contributions[rank].clone()

    # Off by default: the combine is the reduce-scatter, bit for bit.
    reference = comm.reduce_scatterv(hidden_states, 0, sizes)
    torch.testing.assert_close(
        comm.moe_combine(hidden_states, sizes), reference, rtol=0, atol=0
    )

    # Routing is checked exactly, so a wrong split, row or peer cannot hide
    # within the FP8 rounding; numerical error is checked on its own.
    os.environ["VLLM_MOE_AG_RS_FP8_COMBINE"] = "1"
    eager = comm.moe_combine(hidden_states, sizes)
    torch.accelerator.synchronize()
    torch.testing.assert_close(
        eager, _local_combine(contributions, sizes, rank), rtol=0, atol=0
    )
    _check(eager, contributions, sizes, rank, reference)

    # Split sizes are fixed at capture; replay with fresh inputs into a
    # preallocated output, as the MoE layer does.
    output = torch.empty_like(eager)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        comm.moe_combine(hidden_states, sizes, output)
    contributions = [c.flip(0) for c in contributions]
    hidden_states.copy_(contributions[rank])
    graph.replay()
    torch.accelerator.synchronize()
    torch.testing.assert_close(
        output, _local_combine(contributions, sizes, rank), rtol=0, atol=0
    )
    _check(output, contributions, sizes, rank)

    # Batch-invariant mode keeps its exact reduce-scatter.
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    invariant = comm.moe_combine(hidden_states, sizes)
    del os.environ["VLLM_MOE_AG_RS_FP8_COMBINE"]
    torch.testing.assert_close(
        invariant, comm.moe_combine(hidden_states, sizes), rtol=0, atol=0
    )


@pytest.mark.parametrize("sizes", [[96, 96], [5, 70], [0, 12], [16, 1, 0, 40]])
def test_fp8_combine(sizes):
    world_size = len(sizes)
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"Needs {world_size} GPUs.")
    distributed_run(_fp8_combine_worker, world_size, sizes)
