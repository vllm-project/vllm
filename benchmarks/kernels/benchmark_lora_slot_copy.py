# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare contiguous D2D copies with prepared, strided LoRA slot copies.

Run with --groups 1 for repeated access to one allocation, or --groups 64 to
rotate through a larger working set. CUDA graphs keep Python submission gaps
out of the device measurement. Bandwidth counts useful source reads and
destination writes; padding is preserved and excluded from that byte count.
"""

import argparse
import json
from dataclasses import dataclass

import torch

from vllm.lora.slot_copy import LoRASlotCopyPlan
from vllm.utils.argparse_utils import FlexibleArgumentParser

PADDING_VALUE = 19.0


@dataclass
class CopyGroup:
    sources: list[torch.Tensor]
    destinations: list[torch.Tensor]
    padding: list[torch.Tensor]


def make_groups(args: argparse.Namespace, *, contiguous: bool) -> list[CopyGroup]:
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    shapes = [
        shape
        for _ in range(args.layers)
        for inputs, outputs in (
            (args.hidden, args.q_out),
            (args.hidden, args.kv_out),
            (args.intermediate, args.hidden),
        )
        for shape in ((args.rank, inputs), (outputs, args.rank))
    ]
    if contiguous:
        shapes = [(sum(rows * cols for rows, cols in shapes), 1)]
    groups = []
    for _ in range(args.groups):
        group = CopyGroup([], [], [])
        for index, (rows, cols) in enumerate(shapes):
            source = torch.randn(
                rows, cols, dtype=torch.float16, device="cuda", generator=generator
            )
            if contiguous:
                destination = torch.empty_like(source)
            else:
                shape = (
                    (args.slot_rank, cols) if index % 2 == 0 else (rows, args.slot_rank)
                )
                storage = torch.full(
                    shape, PADDING_VALUE, dtype=torch.float16, device="cuda"
                )
                destination = storage[:rows, :cols]
                group.padding.append(
                    storage[rows:] if index % 2 == 0 else storage[:, cols:]
                )
            group.sources.append(source)
            group.destinations.append(destination)
        groups.append(group)
    return groups


def check_groups(groups: list[CopyGroup]) -> None:
    checks = []
    for group in groups:
        checks.extend(
            torch.all(destination == source)
            for destination, source in zip(
                group.destinations, group.sources, strict=True
            )
        )
        checks.extend(torch.all(padding == PADDING_VALUE) for padding in group.padding)
    if not torch.stack(checks).all().item():
        raise AssertionError("Copied values or preserved slot padding differ")


def benchmark(args: argparse.Namespace, *, contiguous: bool) -> dict:
    groups = make_groups(args, contiguous=contiguous)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        plans = (
            []
            if contiguous
            else [LoRASlotCopyPlan(g.destinations, g.sources) for g in groups]
        )

    def copy(index: int) -> None:
        if contiguous:
            groups[index].destinations[0].copy_(
                groups[index].sources[0], non_blocking=True
            )
        else:
            plans[index].copy()

    with torch.cuda.stream(stream):
        for index in range(args.warmup):
            copy(index % args.groups)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for index in range(args.steps):
            copy(index % args.groups)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(stream):
        start.record()
        graph.replay()
        end.record()
    end.synchronize()
    copies = args.steps
    latency_us = start.elapsed_time(end) * 1000 / copies
    useful_bytes = 2 * sum(
        source.numel() * source.element_size() for source in groups[0].sources
    )
    check_groups(groups[: max(args.steps, args.warmup)])
    return {
        "path": "contiguous_d2d" if contiguous else "prepared_lora_slot_copy",
        "groups": args.groups,
        "tensor_pairs_per_copy": len(groups[0].sources),
        "useful_read_write_bytes_per_copy": useful_bytes,
        "working_set_bytes": sum(
            tensor.untyped_storage().nbytes()
            for group in groups
            for tensor in group.sources + group.destinations
        ),
        "copies_measured": copies,
        "mean_us_per_copy": latency_us,
        "effective_GB_per_s": useful_bytes / latency_us / 1000,
        "correctness": "passed",
    }


def main() -> None:
    parser = FlexibleArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--layers", type=int, default=28)
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--q-out", type=int, default=2048)
    parser.add_argument("--kv-out", type=int, default=1024)
    parser.add_argument("--intermediate", type=int, default=3072)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--slot-rank", type=int, default=16)
    parser.add_argument("--groups", type=int, choices=(1, 64), default=1)
    parser.add_argument(
        "--warmup", type=int, default=10, help="Number of warmup copies"
    )
    parser.add_argument("--steps", type=int, default=100, help="Number of timed copies")
    args = parser.parse_args()
    if any(value <= 0 for key, value in vars(args).items() if key != "seed"):
        parser.error("dimensions, groups and iteration counts must be positive")
    if args.slot_rank < args.rank:
        parser.error("--slot-rank must be at least --rank")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    properties = torch.cuda.get_device_properties(
        torch.accelerator.current_device_index()
    )
    print(
        json.dumps(
            {
                "config": vars(args),
                "dtype": "float16",
                "device": properties.name,
                "l2_cache_bytes": getattr(properties, "L2_cache_size", None),
                "torch": torch.__version__,
            }
        ),
        flush=True,
    )
    with torch.inference_mode():
        for contiguous in (True, False):
            print(json.dumps(benchmark(args, contiguous=contiguous)), flush=True)


if __name__ == "__main__":
    main()
