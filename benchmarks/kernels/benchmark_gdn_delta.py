# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare fused GDN post-convolution operations, including the delta commit."""

import argparse
import gc
import json
import statistics as st
from itertools import product

import torch

from vllm import _custom_ops as ops
from vllm.v1.worker.gpu.model_states.gdn_delta import GDNDeltaState

DEVICE = torch.device("cuda:0")
I32 = torch.int32
BF = torch.bfloat16
BLOCK = 1152


def inputs(k, n, layers=1):
    width = k + 1
    count = n * width
    slots = (torch.randperm(count, dtype=I32) + 1).view(n, width)
    common = dict(
        state_indices=slots,
        cu_seqlens=torch.arange(n + 1, dtype=I32) * width,
        num_accepted_tokens=torch.ones(n, dtype=I32),
    )
    items = []
    for _ in range(layers):
        a, b = torch.randn(count, 64, dtype=BF).chunk(2, 1)
        gate = torch.randn(count, 32, 128, dtype=BF)
        state = torch.empty_strided(
            (count + 1, 32, 128, 128), (BLOCK * 512, 16384, 128, 1)
        )
        items.append(
            dict(
                mixed_qkv=torch.randn(count, 8192, dtype=BF),
                a=a,
                b=b,
                A_log=torch.randn(32),
                dt_bias=torch.randn(32, dtype=BF),
                **common,
                state=state,
                output_gate=gate,
                norm_weight=torch.randn(128, dtype=BF),
                out=torch.zeros_like(gate),
                scale=128**-0.5,
                norm_eps=1e-6,
                output_gate_activation="silu",
            )
        )
    return items


def graph_for(operation):
    stream = torch.cuda.current_stream()
    operation()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        operation()
    return graph


def measure(k, n, mode, flush, layers, pairs):
    torch.manual_seed(321)
    width = k + 1
    items = inputs(k, n, layers)
    plans = torch.zeros(layers, n, width + 1, dtype=I32)
    delta = GDNDeltaState([row["state"] for row in items], plans)
    ends = torch.full((n,), BLOCK if mode == "boundary" else 100, dtype=I32)
    lengths = torch.arange(n, dtype=I32) % width + 1
    if mode == "partial":
        lengths.fill_(1 + k // 2)
    elif mode == "first":
        lengths.fill_(1)
    elif mode == "last":
        lengths.fill_(width)
    elif mode == "low":
        lengths.fill_(1)
        lengths[::5] = 2
        lengths[::32] = 3
    items[0]["num_accepted_tokens"].copy_(lengths)
    indices = items[0]["state_indices"][torch.arange(n), lengths - 1].long()
    src = torch.randn(layers, n, 32, 128, 128)

    def reset():
        for row, source in zip(items, src):
            row["state"].index_copy_(0, indices, source)

    def baseline():
        for row in items:
            ops.fused_gdn_decode_post_conv_mtp(**row)

    def optimized():
        delta.begin(ends)
        for i, row in enumerate(items):
            ops.fused_gdn_decode_post_conv_mtp(
                **row, delta_rows=plans[i] if n >= 4 else None, block_size=BLOCK
            )
        delta.commit(lengths, n)

    reset()
    graphs = [graph_for(baseline), graph_for(optimized)]
    reset()
    graphs[0].replay()
    expected = [(x["out"].clone(), x["state"][indices]) for x in items]
    reset()
    graphs[1].replay()
    if mode == "boundary" or n < 4:
        assert not torch.count_nonzero(plans[:, :, 1:])
    if n >= 16 and mode != "boundary":
        assert torch.count_nonzero(plans[:, :, 1]) == n * layers
    for row, (out, state) in zip(items, expected):
        assert torch.equal(row["out"].view(torch.int16), out.view(torch.int16))
        assert torch.equal(row["state"][indices].view(I32), state.view(I32))
    del expected
    # Each arm reads the same FP32 inputs. Scrub L2 after the untimed reset.
    samples = [[], []]
    events = []
    for pair in range(-6, pairs):
        for arm in [0, 1] if pair % 2 == 0 else [1, 0]:
            reset()
            flush.zero_()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[arm].replay()
            end.record()
            if pair >= 0:
                events.append((arm, start, end))
    torch.accelerator.synchronize()
    for arm, start, end in events:
        samples[arm].append(start.elapsed_time(end))
    a, b = map(st.median, samples)
    print(
        json.dumps(
            dict(
                k=k,
                batch=n,
                mode=mode,
                layers=layers,
                accepted=lengths.tolist(),
                stock_ms=a,
                delta_ms=b,
                reduction_pct=(1 - b / a) * 100,
                stock_raw_ms=samples[0],
                delta_raw_ms=samples[1],
            )
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--pairs", type=int, default=30)
    parser.add_argument("--batch", nargs="+", type=int, default=[1, 4, 16, 64])
    parser.add_argument(
        "--drafts", nargs="+", type=int, choices=range(2, 16), default=[2, 4, 8, 15]
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["first", "last", "partial", "mixed", "boundary", "low"],
        default=["mixed"],
    )
    args = parser.parse_args()
    if min(args.layers, args.pairs, *args.batch) < 1:
        parser.error("layers, pairs and batch sizes must be positive")
    with DEVICE, torch.cuda.stream(torch.cuda.Stream(device=DEVICE)):
        flush = torch.empty(256 * 1024**2, dtype=torch.uint8)
        for shape in product(args.drafts, args.batch, args.modes):
            measure(*shape, flush, args.layers, args.pairs)
            gc.collect()
            torch.accelerator.empty_cache()


if __name__ == "__main__":
    main()
