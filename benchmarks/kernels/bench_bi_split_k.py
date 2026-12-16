# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batch-invariant linear vs cuBLAS on decode-sized M, timed inside CUDA graphs.

Each timed graph cycles through enough weight copies to defeat L2, and the arms
are interleaved round-robin. The `bi_old` arm swaps in the shape's entry from
`--old-configs` (a copy of batch_invariant_configs.py from before split-K).
"""

import argparse
import importlib.util
import json
import statistics

import torch
import torch.nn.functional as F

from vllm.model_executor.determinism import batch_invariant as bi
from vllm.model_executor.determinism import batch_invariant_configs as cfg
from vllm.utils.platform_utils import num_compute_units

SHAPES = {
    "g12b_down": (3840, 15360),
    "g12b_o_full": (3840, 8192),
    "g12b_o_slide": (3840, 4096),
    "g31b_down": (5376, 21504),
    "g31b_o_full": (5376, 16384),
    "g31b_o_slide": (5376, 8192),
    "q3vl2b_down": (2048, 6144),
    "q3vl2b_o": (2048, 2048),
}
L2_DEFEAT_BYTES = 256 << 20


def graph_time_us(fn, weights, x, calls, reps):
    for w in weights:
        fn(x, w)
    torch.accelerator.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(calls):
            fn(x, weights[i % len(weights)])
    g.replay()
    torch.accelerator.synchronize()
    times = []
    for _ in range(reps):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        g.replay()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e) * 1000 / calls)
    del g
    return times


def ctas(M, N, K):
    c = cfg._get_matmul_config(M, N, K, torch.bfloat16, {})
    tiles = -(-M // c["BLOCK_SIZE_M"]) * -(-N // c["BLOCK_SIZE_N"])
    if c.get("SPLIT_K_TWO_PASS"):
        return tiles * c["SPLIT_K"], c
    return min(num_compute_units(0), tiles), c


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shapes", default=",".join(SHAPES))
    p.add_argument("--ms", default="1,2,4,8,16,32,64,128")
    p.add_argument("--arms", default="bi,bi_old,cublas")
    p.add_argument("--calls", type=int, default=50)
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--json", default=None)
    p.add_argument("--old-configs", default=None)
    args = p.parse_args()

    cfg.resolve_tuned_matmul_configs()
    assert cfg._TUNED_MATMUL_ARCH_FAMILY == "hopper", cfg._TUNED_MATMUL_ARCH_FAMILY
    table = cfg._TUNED_MATMUL_CONFIGS_FOR_DEVICE

    def bi_fn(x, w):
        return bi.linear_batch_invariant(x, w)

    old_table = {}
    if args.old_configs:
        spec = importlib.util.spec_from_file_location("old_cfg", args.old_configs)
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        for key, sc in old._BATCH_INVARIANT_MATMUL_TUNED_CONFIGS["hopper"].items():
            buckets = tuple((m, cfg._MatmulMConfig(*c)) for m, c in sc.m_buckets)
            old_table[key] = cfg._MatmulShapeConfig(sc.block_k, buckets)

    def bi_old_fn(x, w):
        key = tuple(w.shape)
        sc = table.get(key)
        table[key] = old_table[key]
        try:
            return bi_fn(x, w)
        finally:
            table[key] = sc

    def cublas_fn(x, w):
        return F.linear(x, w)

    fns = {"bi": bi_fn, "bi_old": bi_old_fn, "cublas": cublas_fn}
    arms = args.arms.split(",")
    ms = [int(m) for m in args.ms.split(",")]
    rows = []
    torch.manual_seed(0)
    print(
        f"{'shape':14s} {'N':>6s} {'K':>6s} {'M':>5s} {'ctas':>5s} "
        + " ".join(f"{a + '_us':>10s} {a + '_GB/s':>9s}" for a in arms)
        + "  "
        + " ".join(f"{a + '/cub':>7s}" for a in arms if a != "cublas")
        + "  cfg"
    )
    for name in args.shapes.split(","):
        N, K = SHAPES[name]
        wbytes = N * K * 2
        ncopy = max(2, -(-L2_DEFEAT_BYTES // wbytes))
        weights = [
            torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
            for _ in range(ncopy)
        ]
        for M in ms:
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            samples = {a: [] for a in arms}
            for _ in range(args.rounds):
                for a in arms:
                    samples[a] += graph_time_us(
                        fns[a], weights, x, args.calls, args.reps
                    )
            med = {a: statistics.median(samples[a]) for a in arms}
            n_cta, c = ctas(M, N, K)
            row = {
                "shape": name,
                "N": N,
                "K": K,
                "M": M,
                "ctas": n_cta,
                "cfg": c,
                **{f"{a}_us": med[a] for a in arms},
                **{f"{a}_min": min(samples[a]) for a in arms},
                **{f"{a}_max": max(samples[a]) for a in arms},
            }
            rows.append(row)
            ratio = " ".join(
                f"{med[a] / med['cublas']:7.3f}" for a in arms if a != "cublas"
            )
            cstr = (
                f"BM{c['BLOCK_SIZE_M']} BN{c['BLOCK_SIZE_N']} BK{c['BLOCK_SIZE_K']}"
                f" w{c['num_warps']} s{c['num_stages']} S{c.get('SPLIT_K', 1)}"
            )
            print(
                f"{name:14s} {N:6d} {K:6d} {M:5d} {n_cta:5d} "
                + " ".join(f"{med[a]:10.2f} {wbytes / med[a] / 1e3:9.0f}" for a in arms)
                + f"  {ratio}  {cstr}",
                flush=True,
            )
        del weights
        torch.accelerator.empty_cache()
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
