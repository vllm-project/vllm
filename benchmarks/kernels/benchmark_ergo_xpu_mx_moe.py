# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tune the launches of the Ergo XPU MXFP4 / MXFP8 W16 expert GEMM
(`vllm/models/ergo/xpu/mx_moe.py`) on the current Intel GPU and write its
tuned launch files:

    python benchmarks/kernels/benchmark_ergo_xpu_mx_moe.py \\
        --dtype mxfp4 --tp-sizes 2 --save-dir vllm/models/ergo/xpu/configs

Synthetic MX weights at Ergo's expert shapes (256 experts, top-8, hidden
8192, intermediate 4096 per TP1 rank; ReLU² without gating, so w13 has N =
intermediate) and uniform random routing. For each TP width, launch (the
token counts served by one path and row block, with 1-3 tokens on their own)
and GEMM (`fc1` = w13, `fc2` = w2), every candidate tile is timed with
pointer loads and with tensor descriptors (median XPU event time per token
count). Per load, the tile with the lowest geometric mean of time over the
best time across the launch's token counts is picked; a tile without register
spills within 2 % of it wins. `USE_TD` is set where the descriptor pick is at
least 3 % faster (geometric mean) than the pointer pick.
"""

import argparse
import functools
import itertools
import json
import math
import os
import statistics
from pathlib import Path

import torch

from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.models.ergo.xpu import mx_moe
from vllm.triton_utils import triton

EXPERTS, TOP_K, HIDDEN, INTERMEDIATE = 256, 8, 8192, 4096
# Fewer routed rows than this: the 1-3 token launch.
FEW_ROWS = 32
TOKENS = [1, 2, 3, 4, 64, 256, 512, 768, 1024, 1536, 2047, 2048, 4096]
TILES = list(itertools.product((64, 128, 256), (64, 128), (4, 8, 16), (2,)))
SPILL_SLACK, TD_GAIN = 1.02, 0.97


def launch_key(tokens, packed):
    config, split = mx_moe.mx_moe_config(
        tokens, TOP_K, EXPERTS, EXPERTS, HIDDEN, packed
    )
    return split, config["BLOCK_SIZE_M"], tokens * TOP_K < FEW_ROWS


def launches(packed):
    starts, previous = {}, None
    for tokens in range(1, max(TOKENS) + 1):
        if (key := launch_key(tokens, packed)) != previous:
            starts[tokens], previous = [], key
        if tokens in TOKENS:
            starts[max(starts)].append(tokens)
    return {s: t for s, t in starts.items() if t}


def time_us(fn, budget_ms):
    fn()
    torch.xpu.synchronize()
    start, end = (torch.xpu.Event(enable_timing=True) for _ in range(2))
    start.record()
    fn()
    end.record()
    torch.xpu.synchronize()
    reps = int(max(3, min(30, budget_ms / max(start.elapsed_time(end), 1e-3))))
    events = [
        [torch.xpu.Event(enable_timing=True) for _ in range(2)] for _ in range(reps)
    ]
    for e0, e1 in events:
        e0.record()
        fn()
        e1.record()
    torch.xpu.synchronize()
    return statistics.median(e0.elapsed_time(e1) * 1e3 for e0, e1 in events)


@functools.cache
def weights(n, k, packed):
    g = torch.Generator(device="xpu").manual_seed(0)
    kb = k // 2 if packed else k
    values = torch.randint(
        0, 256, (EXPERTS, n, kb), dtype=torch.uint8, device="xpu", generator=g
    )
    if not packed:
        # finite e4m3 codes only (no NaN 0x7f/0xff)
        values = torch.where((values & 0x7F) == 0x7F, values - 1, values).view(
            torch.float8_e4m3fn
        )
    scales = torch.randint(
        118, 122, (EXPERTS, n, k // 32), dtype=torch.uint8, device="xpu", generator=g
    )
    return values, scales


def gemm(n, k, tokens, a_rows_per_slot, packed):
    g = torch.Generator(device="xpu").manual_seed(1)
    values, scales = weights(n, k, packed)
    ids = torch.rand(tokens, EXPERTS, device="xpu", generator=g).argsort(-1)
    a_rows = tokens * TOP_K // a_rows_per_slot
    a = torch.randn(a_rows, k, device="xpu", generator=g).bfloat16()
    out = torch.empty(a_rows, a_rows_per_slot, n, dtype=torch.bfloat16, device="xpu")
    config, split = mx_moe.mx_moe_config(
        tokens, TOP_K, EXPERTS, EXPERTS, HIDDEN, packed
    )
    align = moe_align_block_size(
        ids[:, :TOP_K].to(torch.int32), config["BLOCK_SIZE_M"], EXPERTS
    )[:3]

    def run(tile, use_td):
        return mx_moe.mx_moe_w16(
            a,
            values,
            scales,
            out,
            *align,
            a_rows_per_slot,
            config,
            split,
            use_td=use_td,
            tile=tile,
        )

    return run, split, config["BLOCK_SIZE_M"]


def pick(times, spills):
    tiles = set.intersection(*(set(t) for t in times.values()))

    def score(tile):
        ratios = [t[tile] / min(t.values()) for t in times.values()]
        return math.exp(statistics.mean(math.log(r) for r in ratios))

    best = min(tiles, key=score)
    clean = [
        t for t in tiles if not spills[t] and score(t) <= SPILL_SLACK * score(best)
    ]
    if spills[best] and clean:
        best = min(clean, key=score)
    geomean = math.exp(statistics.mean(math.log(t[best]) for t in times.values()))
    return best, geomean


def tune_width(intermediate, budget_ms, packed, log):
    doc = {"triton_version": triton.__version__}
    for start, token_counts in launches(packed).items():
        entry = {}
        for name, n, k, rows in (
            ("fc1", intermediate, HIDDEN, TOP_K),
            ("fc2", HIDDEN, intermediate, 1),
        ):
            picks = {}
            for use_td in (False, True):
                times, spills = {}, {}
                for tokens in token_counts:
                    run, split, block_m = gemm(n, k, tokens, rows, packed)
                    times[tokens] = {}
                    for tile in TILES:
                        if split and tile[1] < 32:
                            continue
                        try:
                            kernel = run(tile, use_td)
                            times[tokens][tile] = time_us(
                                functools.partial(run, tile, use_td), budget_ms
                            )
                        except Exception:
                            continue
                        n_spills = getattr(kernel, "n_spills", 0) or 0
                        spills[tile] = max(spills.get(tile, 0), n_spills)
                picks[use_td] = pick(times, spills)
                log.write(
                    json.dumps(
                        {
                            "N": intermediate,
                            "start": start,
                            "gemm": name,
                            "td": use_td,
                            "times": {
                                str(t): {str(k): v for k, v in d.items()}
                                for t, d in times.items()
                            },
                            "pick": [list(picks[use_td][0]), picks[use_td][1]],
                        }
                    )
                    + "\n"
                )
                log.flush()
            use_td = picks[True][1] <= TD_GAIN * picks[False][1]
            bn, bk, warps, stages = picks[use_td][0]
            entry[name] = {
                "SPLIT_DOTS": split,
                "BLOCK_SIZE_M": block_m,
                "BLOCK_SIZE_N": bn,
                "BLOCK_SIZE_K": bk,
                "num_warps": warps,
                "num_stages": stages,
                "USE_TD": use_td,
            }
            print(
                f"N={intermediate} key {start} {name}: {entry[name]} "
                f"ptr {picks[False][1]:.1f}us td {picks[True][1]:.1f}us",
                flush=True,
            )
        doc[str(start)] = entry
    return doc


def main(args):
    args.save_dir.mkdir(parents=True, exist_ok=True)
    packed = args.dtype == "mxfp4"
    for tp_size in args.tp_sizes:
        intermediate = INTERMEDIATE // tp_size
        # Per-tile timings, one JSON line per launch, GEMM and load.
        raw = args.save_dir / f"raw_{args.dtype}_N{intermediate}.jsonl"
        with open(raw if args.raw else os.devnull, "w") as log:
            doc = tune_width(intermediate, args.budget_ms, packed, log)
        # The name `mx_moe_launch` looks up on this device.
        name = mx_moe.tuned_launch_file(EXPERTS, intermediate, args.dtype).name
        path = args.save_dir / name
        path.write_text(json.dumps(doc, indent=4) + "\n")
        print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dtype", choices=["mxfp4", "mxfp8"], default="mxfp4")
    p.add_argument("--tp-sizes", type=int, nargs="+", default=[2])
    p.add_argument("--save-dir", type=Path, required=True)
    p.add_argument("--budget-ms", type=float, default=150.0)
    p.add_argument("--raw", action="store_true", help="also write the per-tile timings")
    main(p.parse_args())
