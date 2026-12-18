# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark the native MXFP6 W6A16 linear (gfx942, gfx950) against the bf16
linear vLLM runs on ROCm (`rocm_unquantized_gemm`).

Weights are cycled through copies larger than the last-level cache, and each
measurement replays a CUDA graph, so the numbers are cold-weight times.

Usage:
    python benchmarks/kernels/benchmark_rocm_mxfp6_linear.py
    python benchmarks/kernels/benchmark_rocm_mxfp6_linear.py --m 1 8 32 --tune
"""

import argparse
import itertools

import torch

import vllm.model_executor.kernels.linear.mxfp6.rocm_native as rn
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
from vllm.triton_utils import triton

# (N, K) of Qwen3.5-9B: gate_up, linear-attn in_proj, full-attn qkv, o / out
# proj, down.
SHAPES = [(24576, 4096), (12288, 4096), (10240, 4096), (4096, 4096), (4096, 12288)]
ROTATE_BYTES = 1 << 30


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
    for N, K in SHAPES:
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

            def native(i, x=x, p=planes, n=N):
                return rn._rocm_mxfp6_w6a16_linear_impl(x, *p[i], n, fmt)

            t_bf16 = bench(bf16, n_copies)
            t_mx = bench(native, n_copies)
            line = (
                f"N={N:6d} K={K:6d} M={M:4d}  bf16 {t_bf16:7.1f} us  "
                f"mxfp6 {t_mx:7.1f} us  ({t_bf16 / t_mx:4.2f}x)"
            )
            if args.tune and M <= rn._MFMA_MAX_M:
                line += "  " + tune_mfma(native, n_copies, M, N, K)
            print(line, flush=True)
        del planes, w_bf16
        torch.accelerator.empty_cache()


def _sweep(native, n_copies, name, cands) -> str:
    default = getattr(rn, name)
    best = None
    try:
        for cfg in cands:
            setattr(rn, name, lambda *_, c=cfg: c)
            try:
                t = bench(native, n_copies, iters=5)
            except triton.runtime.errors.OutOfResources:  # e.g. LDS on gfx942
                continue
            if best is None or t < best[0]:
                best = (t, cfg)
    finally:
        setattr(rn, name, default)
    return f"best {best[0]:7.1f} us {best[1]}"


def tune_mfma(native, n_copies, M, N, K) -> str:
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
    return _sweep(native, n_copies, "_mfma_cfg", cands)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--m", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128, 256]
    )
    parser.add_argument("--fmt", choices=["e2m3", "e3m2"], default="e2m3")
    parser.add_argument(
        "--tune", action="store_true", help="also sweep the tile configs"
    )
    main(parser.parse_args())
