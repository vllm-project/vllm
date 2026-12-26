# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
r"""Measure BF16 MoonEP capacity and expert-segment padding separately.

torchrun --standalone --nproc-per-node=2 \
    benchmarks/kernels/benchmark_moonep_padding.py \
    --tokens 128 129 700 37,129 --alignments 128 64 32 16 --compare-tight \
    --output padding.csv

A scalar case repeats on all ranks. Comma-separated cases specify T per rank.
Paired trials reuse the exact same inputs, router decisions and expert weights.
The tight pool caps S at max(T), so unequal ranks still have some input padding.

All row counts are in top-k assignments. Grouped rows include capacity and
expert-segment padding, but exclude the unused tail of the dispatch buffer.
Time the prepare/finalize round trip, one gate projection on the dispatched
layout and the full MoE layer independently. Peak memory covers PyTorch
allocations during the full layer, excluding MoonEP's external allocations.
"""

import argparse
import csv
import math
import os
import sys
from functools import partial

import torch
import torch.distributed as dist

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.forward_context import DPMetadata, ForwardContext, override_forward_context
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.experts.moonep_experts import (
    MoonEPExperts,
    moonep_grouped_gemm,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel
from vllm.model_executor.layers.fused_moe.prepare_finalize.moonep import (
    MOONEP_DEFAULT_NUM_PREFETCH_SLOTS,
    MOONEP_DEFAULT_TOKEN_PADDING,
    MOONEP_WEIGHT_TILE,
    MoonEPBufferPool,
    MoonEPPrepareAndFinalize,
    make_moonep_weight_layout,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.utils.import_utils import check_moonep_system_support
from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager


def parse_tokens(case: str, world: int, limit: int) -> list[int]:
    sizes = [int(value) for value in case.split(",")]
    if len(sizes) == 1:
        sizes *= world
    if len(sizes) != world or min(sizes) <= 0 or max(sizes) > limit:
        raise ValueError(f"Expected one or {world} counts in [1, {limit}], got {case}")
    return sizes


def make_inputs(args, tokens, rank, device):
    gen = torch.Generator(device=device).manual_seed(args.seed)
    popularity = (
        torch.randn(args.experts, generator=gen, device=device) * args.sigma
    ).exp()
    gen.manual_seed(args.seed + 1 + rank)
    ids = torch.multinomial(
        popularity.expand(tokens, -1), args.topk, replacement=False, generator=gen
    ).int()
    weights = torch.randn(tokens, args.topk, generator=gen, device=device).softmax(-1)
    x = (
        torch.randn(
            tokens, args.hidden, generator=gen, dtype=torch.bfloat16, device=device
        )
        / 10
    )
    return x, ids, weights


def measure(fn, args):
    """Time warmed iterations, then take the slowest rank per iteration."""
    for _ in range(args.warmup):
        fn()
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(args.iters)
    ]
    torch.accelerator.synchronize()
    dist.barrier()
    for start, end in events:
        start.record()
        fn()
        end.record()
    events[-1][1].synchronize()
    us = torch.tensor(
        [start.elapsed_time(end) * 1000 for start, end in events],
        device="cuda",
        dtype=torch.float64,
    )
    dist.all_reduce(us, op=dist.ReduceOp.MAX)
    return [
        round(x, 2)
        for x in torch.quantile(
            us.cpu(), torch.tensor([0.5, 0.95], dtype=torch.float64)
        ).tolist()
    ]


def make_kernel(args, layout, pf, quant, device):
    config = FusedMoEConfig(
        num_experts=args.experts,
        experts_per_token=args.topk,
        hidden_dim=args.hidden,
        intermediate_size=args.intermediate,
        num_local_experts=args.experts,
        num_logical_experts=args.experts,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.bfloat16,
        device=device,
        routing_method=RoutingMethodType.TopK,
        max_num_tokens=pf.max_tokens_per_rank,
    )
    experts = MoonEPExperts(moe_config=config, quant_config=quant)
    layer = torch.nn.Module()
    layer._moonep_weight_layout = layout
    experts.process_weights_after_loading(layer)
    return FusedMoEKernel(prepare_finalize=pf, fused_experts=experts)


def run_case(args, sizes, limit, alignment, inputs, layout, real_counts):
    x, ids, weights = inputs
    world = dist.get_world_size()
    pool = MoonEPBufferPool(
        dict(
            H=args.hidden,
            K=args.topk,
            E=args.experts,
            B=layout.num_prefetch_slots,
            num_ep_ranks=world,
            group=dist.group.WORLD,
            token_padding=alignment,
            explicitly_destroy=True,
        ),
        max_tokens_per_rank=limit,
    )
    s = pool.capacity_for(max(sizes))
    pf = MoonEPPrepareAndFinalize(
        buffer_pool=pool,
        max_tokens_per_rank=limit,
        num_dispatchers=world,
        num_global_experts=args.experts,
    )
    quant = FusedMoEQuantConfig.make(quant_dtype=None)
    kernel = make_kernel(args, layout, pf, quant, x.device)
    out = torch.empty_like(x)
    noop = TopKWeightAndReduceNoOP()

    def prepare():
        return pf.prepare(
            x,
            weights,
            ids,
            num_experts=args.experts,
            expert_map=None,
            apply_router_weight_on_input=False,
            quant_config=quant,
        )[0]

    def round_trip():
        dispatched = prepare()
        pf.finalize(out, dispatched, weights, ids, False, noop)

    def full_moe():
        return kernel.apply(
            hidden_states=x,
            w1=layout.full_gate_weight,
            w2=layout.full_down_weight,
            topk_ids=ids,
            topk_weights=weights,
            activation=MoEActivation.SILU,
            global_num_experts=args.experts,
            expert_map=None,
            apply_router_weight_on_input=False,
        )

    try:
        # Keep the layout fixed while timing a single grouped GEMM.
        hidden = prepare()
        gate50, gate95 = measure(
            partial(
                moonep_grouped_gemm, hidden, layout.full_gate_weight, pf.cu_seqlens
            ),
            args,
        )
        plan = pf.plan
        aligned = pf.cu_seqlens[-1].long()
        extra = plan.zero_fill_ranges[:, 1].sum()
        occupied = (plan.experts_to_copy[dist.get_rank()] >= 0).sum()
        nvs = hidden.size(0)
        pf.finalize(out, hidden, weights, ids, False, noop)
        assert s * args.topk == plan.N
        del hidden, plan

        # Check the row accounting for every destination outside the timers.
        stats = torch.stack([aligned, extra, occupied])
        gathered = stats.new_empty(world, stats.numel())
        dist.all_gather_into_tensor(gathered.view(-1), stats)
        per_rank = gathered.cpu()
        assert (per_rank[:, 0] - per_rank[:, 1] == s * args.topk).all()
        assert (per_rank[:, 0] <= nvs).all()
        rows, segment_pad, slots = per_rank.sum(0).tolist()
        planned = world * s * args.topk
        pf50, pf95 = measure(round_trip, args)
        full_moe()  # allocate reusable workspaces even with zero warmup
        torch.accelerator.reset_peak_memory_stats()
        moe50, moe95 = measure(full_moe, args)
        peak = torch.tensor(torch.accelerator.max_memory_allocated(), device=x.device)
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        real = sum(sizes) * args.topk
        padded_counts = real_counts.clone()
        padded_counts[0] += planned - real

        def maxvio(counts):
            return round(
                counts.max().item() * args.experts / counts.sum().item() - 1, 4
            )

        return dict(
            tokens=":".join(map(str, sizes)),
            EP=world,
            E=args.experts,
            H=args.hidden,
            I=args.intermediate,
            seed=args.seed,
            limit=limit,
            S=s,
            K=args.topk,
            alignment=alignment,
            sigma=args.sigma,
            real_maxvio=maxvio(real_counts),
            padded_maxvio=maxvio(padded_counts),
            real_routes=real,
            capacity_pad=planned - real,
            segment_pad=segment_pad,
            grouped_rows=rows,
            rank_rows=":".join(map(str, per_rank[:, 0].tolist())),
            max_rank_rows=per_rank[:, 0].max().item(),
            unused_tail=world * nvs - rows,
            prefetch_slots=slots,
            pf_p50_us=pf50,
            pf_p95_us=pf95,
            gate_gemm_p50_us=gate50,
            gate_gemm_p95_us=gate95,
            moe_p50_us=moe50,
            moe_p95_us=moe95,
            peak_torch_mib=round(peak.item() / 2**20, 2),
        )
    finally:
        pool.destroy()


@torch.no_grad()
def run(args, device):
    rank, world = dist.get_rank(), dist.get_world_size()
    if world > 128 or args.experts % world or (3 * args.experts * world) % 4:
        raise ValueError("MoonEP requires EP <= 128, E divisible by EP, and 4 | 3*E*EP")
    if not 0 < args.topk <= min(args.experts, 32):
        raise ValueError("K must be in [1, min(E, 32)]")
    if args.hidden % MOONEP_WEIGHT_TILE or args.intermediate % MOONEP_WEIGHT_TILE:
        raise ValueError(
            f"Hidden and intermediate sizes must be multiples of {MOONEP_WEIGHT_TILE}"
        )
    cases = [parse_tokens(t, world, args.max_tokens) for t in args.tokens]
    gen = torch.Generator(device=device).manual_seed(args.seed + 10000)

    def weight(n, k):
        return torch.randn(
            args.experts, n, k, generator=gen, device=device, dtype=torch.bfloat16
        ) / math.sqrt(k)

    layout = make_moonep_weight_layout(
        weight(2 * args.intermediate, args.hidden),
        weight(args.hidden, args.intermediate),
        MOONEP_DEFAULT_NUM_PREFETCH_SLOTS,
    )
    records = []
    for sizes in cases:
        inputs = make_inputs(args, sizes[rank], rank, device)
        real_counts = torch.bincount(inputs[1].flatten().long(), minlength=args.experts)
        dist.all_reduce(real_counts)
        dp = DPMetadata(torch.tensor(sizes, dtype=torch.int32, device="cpu"))
        ctx = ForwardContext(
            no_compile_layers={}, attn_metadata={}, slot_mapping={}, dp_metadata=dp
        )
        with override_forward_context(ctx):
            for alignment in args.alignments:
                for limit in (args.max_tokens, max(sizes)):
                    # A retained large workspace would bias the peak of later trials.
                    init_workspace_manager(device)
                    try:
                        row = run_case(
                            args, sizes, limit, alignment, inputs, layout, real_counts
                        )
                        records.append(row)
                    finally:
                        reset_workspace_manager()
                    if not args.compare_tight or row["S"] == max(sizes):
                        break
    if rank == 0:

        def write(stream):
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

        if args.output:
            with open(args.output, "w", newline="", encoding="utf-8") as stream:
                write(stream)
        else:
            write(sys.stdout)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--tokens",
        nargs="+",
        default=["128", "129", "700"],
        help="Token counts per EP rank, e.g. 128 129 37,129 for two ranks",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=2048, help="Buffer pool limit per rank"
    )
    parser.add_argument(
        "--compare-tight",
        action="store_true",
        help="Repeat with S=max(T) when the default pool rounds up",
    )
    parser.add_argument("--output", help="Write CSV to this path on rank 0")
    parser.add_argument(
        "--alignments",
        nargs="+",
        type=int,
        choices=[16, 32, 64, 128],
        default=[MOONEP_DEFAULT_TOKEN_PADDING],
        help="MoonEP token_padding values for each expert segment",
    )
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--intermediate", type=int, default=768)
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--sigma", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()
    if min(args.hidden, args.intermediate, args.iters) <= 0 or args.warmup < 0:
        parser.error("Sizes and iters must be positive, warmup nonnegative")
    if not 0 <= args.sigma <= 10:
        parser.error("Use sigma in [0,10]")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.accelerator.set_device_index(device.index)
    check_moonep_system_support()
    dist.init_process_group("nccl", device_id=device)
    try:
        with set_current_vllm_config(VllmConfig()):
            run(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
