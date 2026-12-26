# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small-M per-tensor FP8 GEMM on SM12x: skinny kernel vs. FlashInfer and CUTLASS.

Times ``ops.fp8_skinny_mm`` against ``flashinfer_scaled_fp8_mm`` (the path it
replaces for small M) and ``cutlass_scaled_mm`` on the same FP8 activation, so
activation quantization is excluded from every column. Like a decode step,
each kernel runs over the weights of 32 layers back to back in one CUDA graph
(the weights do not fit in L2); FlashInfer is autotuned for each (M, N, K)
first, as vLLM does at startup. ``used`` marks the batch sizes that
``SkinnyFp8LinearKernel`` sends to the skinny kernel.

    python benchmarks/kernels/benchmark_fp8_skinny_mm.py
    python benchmarks/kernels/benchmark_fp8_skinny_mm.py --shapes 4096x14336
"""

import argparse

import torch
from flashinfer.autotuner import autotune

from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear.fp8.skinny import _max_skinny_tokens
from vllm.platforms import current_platform
from vllm.utils.flashinfer import flashinfer_scaled_fp8_mm

# (N, K) of the FP8 linears of Qwen4-35B-A3B (GDN in_proj_qkvz, attention qkv,
# o_proj / out_proj) and of a Llama-3-8B layer (qkv, o, gate_up, down).
DEFAULT_SHAPES = [
    (12288, 2048),
    (9216, 2048),
    (2048, 4096),
    (6144, 4096),
    (4096, 4096),
    (28672, 4096),
    (4096, 14336),
]
DEFAULT_M = [1, 2, 4, 8, 12, 16]


def skinny(a, b, a_scale, b_scale):
    return ops.fp8_skinny_mm(a, b, a_scale, b_scale)


def flashinfer(a, b, a_scale, b_scale):
    return flashinfer_scaled_fp8_mm(a, b.t(), a_scale, b_scale, torch.bfloat16)


def cutlass(a, b, a_scale, b_scale):
    return ops.cutlass_scaled_mm(a, b.t(), a_scale, b_scale, torch.bfloat16)


def time_us(fn, a, weights, a_scale, b_scale, iters: int) -> float:
    """Median time per GEMM of one graph replay over all weights."""

    def step():
        for b in weights:
            fn(a, b, a_scale, b_scale)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    graph.replay()
    times = []
    for _ in range(5):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            graph.replay()
        end.record()
        torch.accelerator.synchronize()
        times.append(start.elapsed_time(end) * 1000 / iters / len(weights))
    return sorted(times)[len(times) // 2]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shapes", nargs="+", help="NxK, e.g. 12288x2048")
    parser.add_argument("--m", type=int, nargs="+", default=DEFAULT_M)
    parser.add_argument("--layers", type=int, default=32)
    parser.add_argument("--iters", type=int, default=30)
    args = parser.parse_args()
    shapes = (
        [tuple(int(v) for v in s.split("x")) for s in args.shapes]
        if args.shapes
        else DEFAULT_SHAPES
    )
    a_scale = torch.tensor([0.05], device="cuda")
    b_scale = torch.tensor([0.01], device="cuda")
    print(f"{torch.cuda.get_device_name()}, us per GEMM over {args.layers} layers")
    cols = ("N", 6), ("K", 6), ("M", 3), ("skinny", 8), ("flashinfer", 10)
    print(" ".join(f"{c:>{w}}" for c, w in (*cols, ("cutlass", 8), ("used", 5))))
    for n, k in shapes:
        torch.manual_seed(0)
        weights = [
            (torch.randn(n, k, device="cuda") * 64).to(torch.float8_e4m3fn)
            for _ in range(args.layers)
        ]
        for m in args.m:
            a = (torch.randn(m, k, device="cuda") * 8).to(torch.float8_e4m3fn)
            ref = (a.float() @ weights[0].float().t()) * (a_scale * b_scale)
            out = skinny(a, weights[0], a_scale, b_scale).float()
            torch.testing.assert_close(out, ref, atol=1e-3, rtol=2**-7)
            with torch.inference_mode(), autotune(True):
                flashinfer(a, weights[0], a_scale, b_scale)
            r = {
                fn.__name__: time_us(fn, a, weights, a_scale, b_scale, args.iters)
                for fn in (skinny, flashinfer, cutlass)
            }
            cap = _max_skinny_tokens(n, k, current_platform.is_device_capability(121))
            used = "yes" if m <= cap else "no"
            print(
                f"{n:>6} {k:>6} {m:>3} {r['skinny']:>8.2f} {r['flashinfer']:>10.2f} "
                f"{r['cutlass']:>8.2f} {used:>5}"
            )
        del weights


if __name__ == "__main__":
    main()
