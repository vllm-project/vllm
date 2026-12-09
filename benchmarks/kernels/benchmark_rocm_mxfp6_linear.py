# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark the MXFP6 W6A16 linear (gfx942, gfx950) against the bf16 linear
vLLM runs on ROCm (`rocm_unquantized_gemm`).

Weights are cycled through copies larger than the last-level cache, and each
measurement replays a CUDA graph, so the numbers are cold-weight times.

With --tune, the MFMA tile config (M <= 256) is swept per shape; with
--save-configs as well, the best config per M is written to
vllm/model_executor/kernels/linear/mxfp6/configs/ for the current device,
where the kernel picks it up.

Usage:
    python benchmarks/kernels/benchmark_rocm_mxfp6_linear.py
    python benchmarks/kernels/benchmark_rocm_mxfp6_linear.py --m 1 8 32 --tune
    python benchmarks/kernels/benchmark_rocm_mxfp6_linear.py --shapes 4096,4096 \
        --tune --save-configs
"""

import argparse
import itertools
import json
import os

import torch

import vllm.model_executor.kernels.linear.mxfp6.rocm as rn
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
from vllm.triton_utils import triton

# (N, K) of Qwen3.5-9B: gate_up, linear-attn in_proj, full-attn qkv, o / out
# proj, down.
SHAPES = [(24576, 4096), (12288, 4096), (10240, 4096), (4096, 4096), (4096, 12288)]
ROTATE_BYTES = 1 << 30
MIN_GAIN = 0.03


def bench(fn, n_copies: int, iters: int = 20) -> float:
    """Mean microseconds per call of fn(i) over copies i, from a CUDA graph."""
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for i in range(n_copies):
            fn(i)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for i in range(n_copies):
                fn(i)
    torch.accelerator.synchronize()
    graph.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.accelerator.synchronize()
    return start.elapsed_time(end) * 1e3 / (iters * n_copies)


def main(args: argparse.Namespace) -> None:
    fmt = args.fmt
    shapes = [tuple(map(int, s.split(","))) for s in args.shapes] or SHAPES
    for N, K in shapes:
        tuned: dict[str, dict[str, int]] = {}
        k_pad = -(-K // rn._K_ALIGN) * rn._K_ALIGN  # the K the kernel sees
        n_copies = max(2, ROTATE_BYTES // (N * K * 2))
        weights = [
            torch.randint(0, 256, (N, K * 3 // 4), dtype=torch.uint8, device="cuda")
            for _ in range(n_copies)
        ]
        scales = [
            torch.randint(118, 126, (N, K // 32), dtype=torch.uint8, device="cuda")
            for _ in range(n_copies)
        ]
        planes = [rn.repack_mxfp6_weight(w, s) for w, s in zip(weights, scales)]
        w_bf16 = [rn._dequant(*p, N, K, fmt) for p in planes]
        del weights, scales
        for M in args.m:
            x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")

            def bf16(i, x=x, w=w_bf16):
                return rocm_unquantized_gemm_impl(x, w[i])

            def mxfp6_linear(i, x=x, p=planes, n=N):
                return rn._rocm_mxfp6_w6a16_linear_impl(x, *p[i], n, fmt)

            t_bf16 = bench(bf16, n_copies)
            t_mx = bench(mxfp6_linear, n_copies)
            line = (
                f"N={N:6d} K={K:6d} M={M:4d}  bf16 {t_bf16:7.1f} us  "
                f"mxfp6 {t_mx:7.1f} us  ({t_bf16 / t_mx:4.2f}x)"
            )
            if args.tune and rn._mfma_max_m() >= M:
                t_best, cfg = tune_mfma(mxfp6_linear, n_copies, M, N, k_pad)
                line += f"  tuned {t_best:7.1f} us {cfg}"
                tuned[str(M)] = dict(zip(("BM", "BN", "KW", "WN"), cfg))
            print(line, flush=True)
        if args.save_configs and tuned:
            save_configs(tuned, N, k_pad)
        del planes, w_bf16
        torch.accelerator.empty_cache()


def _sweep(mxfp6_linear, n_copies, cands, M, N, K) -> tuple[float, tuple]:
    """Fastest of cands, kept only if it beats the default heuristic by
    MIN_GAIN. The top configs of a short sweep are re-timed interleaved with
    the default over several rounds (median), since a single noisy timing
    would otherwise replace the default with a config that is not faster."""
    current = rn._mfma_cfg

    def time_cfg(cfg, iters):
        rn._mfma_cfg = lambda *_: cfg
        try:
            return bench(mxfp6_linear, n_copies, iters=iters)
        except triton.runtime.errors.OutOfResources:  # e.g. LDS on gfx942
            return float("inf")

    try:
        default = rn._default_mfma_cfg(M, N, K)
        times = sorted((time_cfg(c, 5), c) for c in cands)
        finalists = list(dict.fromkeys([default] + [c for _, c in times[:5]]))
        rounds = {c: [] for c in finalists}
        for _ in range(5):
            for c in finalists:
                rounds[c].append(time_cfg(c, 20))
        median = {c: sorted(t)[len(t) // 2] for c, t in rounds.items()}
        best = min(finalists, key=median.get)
        if median[best] > median[default] * (1 - MIN_GAIN):
            best = default
        return median[best], best
    finally:
        rn._mfma_cfg = current


def save_configs(tuned: dict[str, dict[str, int]], N: int, K: int) -> None:
    path = os.path.join(rn._CONFIG_DIR, rn.mfma_config_file_name(N, K))
    os.makedirs(rn._CONFIG_DIR, exist_ok=True)
    with open(path, "w") as f:
        json.dump(tuned, f, indent=4)
        f.write("\n")
    print(f"wrote {path}", flush=True)


def tune_mfma(mxfp6_linear, n_copies, M, N, K) -> tuple[float, tuple]:
    cands = [
        (bm, bn, kw, wn)
        for bm, bn, kw, wn in itertools.product(
            (16, 32), (16, 32, 64, 128, 256), (1, 2, 4, 8), (1, 2, 4, 8)
        )
        if (K // 256) % kw == 0
        and bn % (16 * wn) == 0
        and bn // wn * kw <= 256
        and kw * wn <= 16
    ]
    return _sweep(mxfp6_linear, n_copies, cands, M, N, K)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--m", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128, 256]
    )
    parser.add_argument(
        "--shapes",
        nargs="+",
        default=[],
        metavar="N,K",
        help="weight shapes to run (default: the Qwen3.5-9B linear shapes)",
    )
    parser.add_argument("--fmt", choices=["e2m3", "e3m2"], default="e2m3")
    parser.add_argument(
        "--tune", action="store_true", help="also sweep the tile configs"
    )
    parser.add_argument(
        "--save-configs",
        action="store_true",
        help="with --tune, write the best configs to the kernel's configs/ dir",
    )
    main(parser.parse_args())
