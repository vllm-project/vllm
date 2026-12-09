# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small-M per-tensor FP8 GEMM on SM12x: skinny kernel vs. FlashInfer and CUTLASS.

Times ``ops.fp8_skinny_mm`` against ``flashinfer_scaled_fp8_mm`` (the path it
replaces for M <= 16) and ``cutlass_scaled_mm`` on the same FP8 activation, so
activation quantization is excluded from every column. CUPTI timing, CUDA
graph, cold L2.

    python benchmarks/kernels/benchmark_fp8_skinny_mm.py
    python benchmarks/kernels/benchmark_fp8_skinny_mm.py --shapes 4096x14336
"""

import argparse
import statistics

import torch
from flashinfer.testing import bench_gpu_time_with_cupti

from vllm import _custom_ops as ops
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


def time_us(fn, args: tuple, repeat: int) -> float:
    times = bench_gpu_time_with_cupti(
        fn,
        input_args=args,
        use_cuda_graph=True,
        cold_l2_cache=True,
        repeat_iters=repeat,
    )
    return statistics.median(times) * 1000


def skinny(a, b, a_scale, b_scale):
    return ops.fp8_skinny_mm(a, b, a_scale, b_scale)


def flashinfer(a, b, a_scale, b_scale):
    return flashinfer_scaled_fp8_mm(a, b.t(), a_scale, b_scale, torch.bfloat16)


def cutlass(a, b, a_scale, b_scale):
    return ops.cutlass_scaled_mm(a, b.t(), a_scale, b_scale, torch.bfloat16)


def bench_shape(n: int, k: int, m: int, repeat: int) -> dict[str, float]:
    torch.manual_seed(0)
    a = (torch.randn(m, k, device="cuda") * 8).to(torch.float8_e4m3fn)
    b = (torch.randn(n, k, device="cuda") * 64).to(torch.float8_e4m3fn)
    a_scale = torch.tensor([0.05], device="cuda")
    b_scale = torch.tensor([0.01], device="cuda")
    args = (a, b, a_scale, b_scale)

    ref = (a.float() @ b.float().t()) * (a_scale * b_scale)
    torch.testing.assert_close(skinny(*args).float(), ref, atol=1e-3, rtol=2**-7)
    return {
        fn.__name__: time_us(fn, args, repeat) for fn in (skinny, flashinfer, cutlass)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shapes", nargs="+", help="NxK, e.g. 12288x2048")
    parser.add_argument("--m", type=int, nargs="+", default=DEFAULT_M)
    parser.add_argument("--repeat", type=int, default=100)
    args = parser.parse_args()
    shapes = (
        [tuple(int(v) for v in s.split("x")) for s in args.shapes]
        if args.shapes
        else DEFAULT_SHAPES
    )
    print(f"{torch.cuda.get_device_name()}, latency in us, weight GB/s for skinny")
    cols = ("N", 6), ("K", 6), ("M", 3), ("skinny", 8), ("flashinfer", 10)
    print(" ".join(f"{c:>{w}}" for c, w in (*cols, ("cutlass", 8), ("GB/s", 6))))
    for n, k in shapes:
        for m in args.m:
            r = bench_shape(n, k, m, args.repeat)
            gbs = (n * k + m * k + 2 * m * n) / r["skinny"] / 1e3
            print(
                f"{n:>6} {k:>6} {m:>3} {r['skinny']:>8.2f} {r['flashinfer']:>10.2f} "
                f"{r['cutlass']:>8.2f} {gbs:>6.0f}"
            )


if __name__ == "__main__":
    main()
