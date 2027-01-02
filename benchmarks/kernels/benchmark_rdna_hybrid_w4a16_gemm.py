# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark the RDNAHybridW4A16LinearKernel across decode and prefill shapes.

Usage:
    python benchmark_int4_gemm.py
    python benchmark_int4_gemm.py --models Qwen/Qwen3-4B
    python benchmark_int4_gemm.py --group-size 128
"""

import argparse
import copy
import itertools
import os

import torch

from vllm.model_executor.kernels.linear.mixed_precision.rdna_hybrid_w4a16 import (
    _to_skinny_int4,
    compute_w4_fp8_row_scales,
    pack_int4_exllama_shuffle,
    pack_scale_zp_carrier,
)
from vllm.triton_utils import triton

# ---------------------------------------------------------------------------
# Weight shapes: [K, N], TP_SPLIT_DIM
# ---------------------------------------------------------------------------
WEIGHT_SHAPES = {
    "Qwen/Qwen3-4B": [
        ([2560, 3840], 1),  # qkv_proj
        ([2560, 2560], 0),  # o_proj
        ([2560, 19456], 1),  # gate_up_proj
        ([9728, 2560], 0),  # down_proj
    ],
    "Qwen/Qwen2.5-7B-Instruct": [
        ([3584, 4608], 1),
        ([3584, 3584], 0),
        ([3584, 37888], 1),
        ([18944, 3584], 0),
    ],
    "trymirai/SmolLM2-1.7B-Instruct-AWQ": [
        ([2048, 6144], 1),  # qkv_proj
        ([2048, 2048], 0),  # o_proj
        ([2048, 16384], 1),  # gate_up_proj
        ([8192, 2048], 0),  # down_proj
    ],
    "RedHatAI/Qwen3-8B-quantized.w4a16": [
        ([4096, 6144], 1),  # qkv_proj
        ([4096, 4096], 0),  # o_proj
        ([4096, 24576], 1),  # gate_up_proj
        ([12288, 4096], 0),  # down_proj
    ],
}


# ---------------------------------------------------------------------------
# Weight packing
# ---------------------------------------------------------------------------
def prepare_hybrid_weights(K, N, group_size, dtype=torch.float16, device="cuda"):
    """Create random weights for benchmarking.

    Returns (w_q_skinny, w_s_skinny, w_fp16, w_zp). The triton path derives
    its int32 view from w_q_skinny, so no separate int32 buffer is returned.

    Weights use the production skinny layout conversion and row padding.
    """
    num_groups = K // group_size

    # Values don't matter for throughput, but the layout does.
    unpacked = torch.randint(0, 16, (N, K), dtype=torch.int32, device=device)
    w_q_skinny = _to_skinny_int4(pack_int4_exllama_shuffle(unpacked))
    del unpacked
    w_s_skinny = torch.randn(N, num_groups, dtype=dtype, device=device) * 0.01

    # Per-group zero-points for asymmetric benchmarks, in the packed layout the
    # kernels read: [N//8, num_groups] int32, row n's nibble at bits 4*(n%8).
    zp_raw = torch.randint(0, 16, (N, num_groups), dtype=torch.int32, device=device)
    shifts = (torch.arange(8, device=device, dtype=torch.int32) * 4)[:, None]
    w_zp = torch.sum(
        (zp_raw.view(N // 8, 8, num_groups) & 0xF) << shifts, dim=1, dtype=torch.int32
    ).contiguous()

    # FP16 baseline for F.linear
    w_fp16 = torch.randn(N, K, dtype=dtype, device=device) * 0.01

    return w_q_skinny, w_s_skinny, w_fp16, w_zp


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
PROVIDERS = [
    "torch-fp16",
    "hybrid-w4a16",
    "hybrid-w4a16-zp",
    "hybrid-w4a16-scale-zp",
    "hybrid-w4a16-fp8",
    "hybrid-w4a16-zp-fp8",
]


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["batch_size"],
        x_vals=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096],
        x_log=False,
        line_arg="provider",
        line_vals=PROVIDERS,
        line_names=PROVIDERS,
        ylabel="TFLOP/s (larger is better)",
        plot_name="FP16 vs Hybrid W4A16",
        args={},
    )
)
def benchmark(batch_size, provider, N, K, group_size, dtype, weights):
    """Time one GEMM.

    `do_bench` rather than `do_bench_cudagraph`: it zeroes a 256 MB buffer
    between reps, so the weight is read from DRAM as it would be in a model.
    With a cudagraph replay the weight stays resident in the 32 MB MALL, which
    flatters wide-BLOCK_N tiles and hides row-stride effects entirely.
    """
    M = batch_size
    device = "cuda"
    a = torch.randn((M, K), device=device, dtype=dtype)

    quantiles = [0.5, 0.2, 0.8]

    if provider == "torch-fp16":
        w_fp16 = weights["w_fp16"]
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: torch.nn.functional.linear(a, w_fp16),
            quantiles=quantiles,
        )
    elif provider in (
        "hybrid-w4a16",
        "hybrid-w4a16-zp",
        "hybrid-w4a16-scale-zp",
        "hybrid-w4a16-fp8",
        "hybrid-w4a16-zp-fp8",
    ):
        from vllm.model_executor.kernels.linear.mixed_precision import (
            rdna_hybrid_w4a16 as _k,
        )

        _rdna_hybrid_w4a16_apply_impl = _k._rdna_hybrid_w4a16_apply_impl
        from vllm.utils.platform_utils import num_compute_units

        w = weights
        cu_count = num_compute_units()
        use_zp = provider in (
            "hybrid-w4a16-zp",
            "hybrid-w4a16-scale-zp",
            "hybrid-w4a16-zp-fp8",
        )
        use_scale_zp_carrier = provider == "hybrid-w4a16-scale-zp"
        use_fp8 = provider in ("hybrid-w4a16-fp8", "hybrid-w4a16-zp-fp8")
        if use_scale_zp_carrier and w["w_scale_zp_carrier"] is None:
            return 0.0, 0.0, 0.0
        if use_fp8 and not _k._on_gfx12x():
            return 0.0, 0.0, 0.0
        fp8_scale, fp8_inv_scale = (
            (w["w_fp8_zp_scale"], w["w_fp8_zp_inv_scale"])
            if (use_fp8 and use_zp)
            else (w["w_fp8_scale"], w["w_fp8_inv_scale"])
            if use_fp8
            else (None, None)
        )

        def run():
            return _rdna_hybrid_w4a16_apply_impl(
                a,
                w["w_q_skinny"],
                w["w_s_skinny"],
                w["w_zp"] if use_zp else None,
                None,  # bias
                cu_count,
                group_size,
                w_scale_zp_carrier=(
                    w["w_scale_zp_carrier"] if use_scale_zp_carrier else None
                ),
                w_fp8_scale=fp8_scale,
                w_fp8_inv_scale=fp8_inv_scale,
            )

        ms, min_ms, max_ms = triton.testing.do_bench(
            run,
            quantiles=quantiles,
        )
    else:
        return 0.0, 0.0, 0.0

    to_tflops = lambda t_ms: (2 * M * N * K) * 1e-12 / (t_ms * 1e-3)
    return to_tflops(ms), to_tflops(max_ms), to_tflops(min_ms)


def prepare_shapes(args):
    KN_model_names = []
    for model, tp_size in itertools.product(args.models, args.tp_sizes):
        for KN, tp_dim in copy.deepcopy(WEIGHT_SHAPES[model]):
            KN[tp_dim] //= tp_size
            KN.append(model)
            KN_model_names.append(KN)
    return KN_model_names


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmark RDNAHybridW4A16LinearKernel"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        type=str,
        default=["Qwen/Qwen3-4B"],
        choices=list(WEIGHT_SHAPES.keys()),
    )
    parser.add_argument("--tp-sizes", nargs="+", type=int, default=[1])
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument(
        "--dtype", type=str, default="float16", choices=["float16", "bfloat16"]
    )
    parser.add_argument("--save-path", type=str, default=None)
    args = parser.parse_args()
    dtype = getattr(torch, args.dtype)

    for K, N, model in prepare_shapes(args):
        group_size = args.group_size
        print(f"\n{'=' * 70}")
        print(f"{model}, N={N} K={K}, group_size={group_size}")
        print(f"{'=' * 70}")

        w_q_skinny, w_s_skinny, w_fp16, w_zp = prepare_hybrid_weights(
            K, N, group_size, dtype
        )

        w_fp8_scale, w_fp8_inv_scale = compute_w4_fp8_row_scales(
            w_q_skinny.view(torch.int32), w_s_skinny, None, group_size
        )
        w_fp8_zp_scale, w_fp8_zp_inv_scale = compute_w4_fp8_row_scales(
            w_q_skinny.view(torch.int32), w_s_skinny, w_zp, group_size
        )

        weights = {
            "w_q_skinny": w_q_skinny,
            "w_s_skinny": w_s_skinny,
            "w_fp16": w_fp16,
            "w_zp": w_zp,
            "w_scale_zp_carrier": (
                pack_scale_zp_carrier(w_s_skinny, w_zp)
                if dtype == torch.float16
                else None
            ),
            "w_fp8_scale": w_fp8_scale,
            "w_fp8_inv_scale": w_fp8_inv_scale,
            "w_fp8_zp_scale": w_fp8_zp_scale,
            "w_fp8_zp_inv_scale": w_fp8_zp_inv_scale,
        }

        save_path = args.save_path or f"bench_int4_res_n{N}_k{K}"
        os.makedirs(save_path, exist_ok=True)
        benchmark.run(
            print_data=True,
            show_plots=False,
            save_path=save_path,
            N=N,
            K=K,
            group_size=group_size,
            dtype=dtype,
            weights=weights,
        )

    print("\nBenchmark finished!")
