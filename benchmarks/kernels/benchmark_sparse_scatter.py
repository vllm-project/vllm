# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark full-box sparse scatter against the PyTorch baseline."""

import argparse

import torch

from vllm.model_executor.kernels.sparse_scatter import scatter_full_box
from vllm.triton_utils import triton


def main(args: argparse.Namespace) -> None:
    dst = torch.zeros(args.num_elements, device="cuda", dtype=args.dtype)
    indices = torch.randperm(args.num_elements, device="cuda", dtype=torch.int32)[
        : args.num_updates
    ]
    values = torch.randn(args.num_updates, device="cuda", dtype=torch.float32)

    def pytorch_scatter() -> None:
        dst.index_copy_(0, indices.long(), values.to(dst.dtype))

    def fused_scatter() -> None:
        scatter_full_box(dst, indices, values, 0)

    fused_scatter()
    torch.accelerator.synchronize()
    baseline_ms = triton.testing.do_bench(pytorch_scatter)
    fused_ms = triton.testing.do_bench(fused_scatter)
    print(f"PyTorch index_copy_: {baseline_ms:.3f} ms")
    print(f"Fused scatter:      {fused_ms:.3f} ms")
    print(f"Speedup:             {baseline_ms / fused_ms:.2f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-elements", type=int, default=1 << 24)
    parser.add_argument("--num-updates", type=int, default=1 << 20)
    parser.add_argument(
        "--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16"
    )
    args = parser.parse_args()
    args.dtype = getattr(torch, args.dtype)
    main(args)
