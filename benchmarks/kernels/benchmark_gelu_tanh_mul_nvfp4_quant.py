# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GELU-tanh * up -> NVFP4: fused Triton kernel vs the two unfused paths.

- custom: gelu_tanh_and_mul (C++) then scaled_fp4_quant, as with custom ops on
  (CompilationMode.NONE).
- inductor: torch.compile'd native GELU-tanh * up then scaled_fp4_quant, as
  under -O3.
- fused: torch.ops.vllm.gelu_tanh_and_mul_nvfp4_quant.

CUPTI timing with cold L2 (FlashInfer). GB/s counts each byte once: the BF16
input read, the packed FP4 output and the E4M3 scales written.

    python benchmarks/kernels/benchmark_gelu_tanh_mul_nvfp4_quant.py --d 21504
"""

import argparse
import statistics

import torch
import torch.nn.functional as F
from flashinfer.testing import bench_gpu_time_with_cupti

from vllm._custom_ops import scaled_fp4_quant
from vllm.model_executor.layers.fusion.gelu_tanh_nvfp4_quant import (
    gelu_tanh_and_mul_nvfp4_dynamic,
)

WARMUP = 25
TOKENS = [1, 16, 64, 128, 256, 300, 512, 1024, 2048, 4096, 8192]


def bench_us(fn) -> float:
    for _ in range(WARMUP):
        fn()
    torch.accelerator.synchronize()
    return statistics.median(bench_gpu_time_with_cupti(fn)) * 1e3


def native_gelu_tanh_mul(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return F.gelu(x[..., :d], approximate="tanh") * x[..., d:]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--d", type=int, default=21504)
    args = parser.parse_args()
    torch.set_default_device("cuda")
    torch.manual_seed(0)
    d = args.d
    compiled = torch.compile(native_gelu_tanh_mul, dynamic=True)
    scale = torch.tensor([300.0], dtype=torch.float32)
    linear = type("Linear", (), {"input_global_scale_inv": scale})()

    print(f"d={d}  tokens  custom_us  inductor_us  fused_us  fused_GB/s  speedup")
    for m in TOKENS:
        x = torch.randn(m, 2 * d, dtype=torch.bfloat16)
        act = torch.empty(m, d, dtype=torch.bfloat16)

        def custom(x=x, act=act):
            torch.ops._C.gelu_tanh_and_mul(act, x)
            scaled_fp4_quant(act, scale)

        def inductor(x=x):
            scaled_fp4_quant(compiled(x), scale)

        def fused(x=x):
            gelu_tanh_and_mul_nvfp4_dynamic(x, linear)

        times = [bench_us(fn) for fn in (custom, inductor, fused)]
        nbytes = m * 2 * d * 2 + m * d // 2 + m * d // 16
        print(
            f"{m:>14}  {times[0]:9.2f}  {times[1]:11.2f}  {times[2]:8.2f}"
            f"  {nbytes / (times[2] * 1e3):10.0f}  {min(times[:2]) / times[2]:7.2f}x"
        )


if __name__ == "__main__":
    main()
