# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Benchmark: fused silu_and_mul_dynamic_per_token_quant vs two-step baseline.

Compares:
  Baseline : silu_and_mul()  followed by  dynamic_scaled_fp8_quant()
             (two separate kernel launches, two global-memory round-trips)
  Fused    : silu_and_mul_dynamic_per_token_quant()
             (single kernel launch, reads gate+up once, writes FP8+scales)

Shapes cover common W8A8-FP8 MLP hidden dims used in production models:
  - LLaMA-3 / Mistral  : d = 4096, 8192
  - Qwen-2 / DeepSeek  : d = 7168, 14336
  - Llama-3.1-405B     : d = 16384
Token counts span decode (1-64) through prefill (512-4096).

Usage
-----
  python benchmarks/kernels/benchmark_silu_and_mul_dynamic_per_token_quant.py
  python benchmarks/kernels/benchmark_silu_and_mul_dynamic_per_token_quant.py \
      --dtypes bf16 fp16 --warmup 50 --runs 200

Output: console table + PNG saved to current directory.
"""

import argparse
from dataclasses import dataclass

import torch

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Benchmark fused vs two-step silu_and_mul FP8 quant"
)
parser.add_argument(
    "--dtypes",
    nargs="+",
    choices=["bf16", "fp16"],
    default=["bf16", "fp16"],
    help="Input dtypes to benchmark",
)
parser.add_argument("--warmup", type=int, default=50, help="Warmup iterations")
parser.add_argument("--runs", type=int, default=200, help="Measurement iterations")
parser.add_argument(
    "--no-plot", action="store_true", help="Skip PNG output (useful in CI)"
)
args = parser.parse_args()

DTYPE_MAP = {"bf16": torch.bfloat16, "fp16": torch.float16}
WARMUP = args.warmup
RUNS = args.runs

# ---------------------------------------------------------------------------
# Shapes to benchmark  (num_tokens, hidden_dim_d)
# d is the *output* half; input is [num_tokens, 2*d]
# ---------------------------------------------------------------------------
SHAPES = [
    # decode-range token counts
    (1, 4096),
    (8, 4096),
    (64, 4096),
    # prefill-range token counts, various model hidden sizes
    (512, 4096),
    (512, 8192),
    (512, 14336),
    (2048, 4096),
    (2048, 8192),
    (2048, 14336),
    (4096, 16384),
]

FP8_DTYPE = torch.float8_e4m3fn


# ---------------------------------------------------------------------------
# Reference: two separate ops (the current production path)
# ---------------------------------------------------------------------------
def two_step(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """silu_and_mul then dynamic_scaled_fp8_quant (separate kernels)."""
    act = torch.ops._C.silu_and_mul(x)
    out_fp8, scales = torch.ops._C.dynamic_scaled_fp8_quant(act)
    return out_fp8, scales


# ---------------------------------------------------------------------------
# Fused op
# ---------------------------------------------------------------------------
def fused(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-kernel fused SiLU + dynamic per-token FP8 quant."""
    from vllm._custom_ops import silu_and_mul_dynamic_per_token_quant
    return silu_and_mul_dynamic_per_token_quant(x, FP8_DTYPE)


# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------
def _time_kernel(fn, x: torch.Tensor, warmup: int, runs: int) -> float:
    """Return median kernel latency in microseconds."""
    for _ in range(warmup):
        fn(x)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    latencies: list[float] = []
    for _ in range(runs):
        torch.cuda.synchronize()
        start.record()
        fn(x)
        end.record()
        end.synchronize()
        latencies.append(start.elapsed_time(end) * 1_000)  # ms -> us

    latencies.sort()
    n = len(latencies)
    return (latencies[n // 2] + latencies[(n - 1) // 2]) / 2


# ---------------------------------------------------------------------------
# Memory-bandwidth helper
# ---------------------------------------------------------------------------
def _memory_bw_gb_s(num_tokens: int, d: int, dtype: torch.dtype, us: float) -> float:
    """Effective memory bandwidth of the fused op in GB/s."""
    elem_bytes = 2  # fp16/bf16
    read_bytes = num_tokens * 2 * d * elem_bytes
    write_bytes = num_tokens * d * 1 + num_tokens * 4
    total_bytes = read_bytes + write_bytes
    return total_bytes / (us * 1e-6) / 1e9


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass
class BenchResult:
    num_tokens: int
    d: int
    dtype: str
    baseline_us: float
    fused_us: float

    @property
    def speedup(self) -> float:
        return self.baseline_us / self.fused_us

    @property
    def saved_us(self) -> float:
        return self.baseline_us - self.fused_us


# ---------------------------------------------------------------------------
# Main benchmark loop
# ---------------------------------------------------------------------------
def run_benchmarks() -> list[BenchResult]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    try:
        torch.ops._C.silu_and_mul_dynamic_per_token_quant
    except AttributeError:
        raise RuntimeError(
            "silu_and_mul_dynamic_per_token_quant is not compiled into this build.\n"
            "Build vLLM with CUDA support and ensure this PR's kernel is included."
        )

    print(f"\nGPU : {torch.cuda.get_device_name()}")
    print(f"Warmup: {WARMUP} iters   Measurement: {RUNS} iters   FP8: e4m3fn\n")

    results: list[BenchResult] = []

    for dtype_name in args.dtypes:
        dtype = DTYPE_MAP[dtype_name]
        print(f"{'=' * 80}")
        print(f"Input dtype: {dtype_name.upper()}")
        print(f"{'=' * 80}")
        print(
            f"{'tokens':>8}  {'d':>6}  "
            f"{'baseline us':>12}  {'fused us':>10}  "
            f"{'speedup':>8}  {'saved us':>9}  {'BW GB/s':>9}"
        )
        print("-" * 80)

        for num_tokens, d in SHAPES:
            x = torch.randn(num_tokens, 2 * d, dtype=dtype, device="cuda")

            baseline_us = _time_kernel(two_step, x, WARMUP, RUNS)
            fused_us = _time_kernel(fused, x, WARMUP, RUNS)
            bw = _memory_bw_gb_s(num_tokens, d, dtype, fused_us)

            r = BenchResult(
                num_tokens=num_tokens,
                d=d,
                dtype=dtype_name,
                baseline_us=baseline_us,
                fused_us=fused_us,
            )
            results.append(r)

            print(
                f"{num_tokens:>8}  {d:>6}  "
                f"{baseline_us:>12.1f}  {fused_us:>10.1f}  "
                f"{r.speedup:>7.2f}x  {r.saved_us:>8.1f}  {bw:>9.1f}"
            )

        print()

    return results


# ---------------------------------------------------------------------------
# Optional PNG chart
# ---------------------------------------------------------------------------
def save_plot(results: list[BenchResult]) -> str:
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not installed -- skipping plot")
        return ""

    dtypes = list(dict.fromkeys(r.dtype for r in results))
    fig, axes = plt.subplots(
        1, len(dtypes), figsize=(7 * len(dtypes), 5), squeeze=False
    )

    for col, dtype_name in enumerate(dtypes):
        ax = axes[0][col]
        subset = [r for r in results if r.dtype == dtype_name]
        labels = [f"{r.num_tokens}t\nd={r.d // 1024}k" for r in subset]
        x = np.arange(len(subset))
        w = 0.35

        bars_b = ax.bar(
            x - w / 2,
            [r.baseline_us for r in subset],
            w,
            label="Baseline (2-step)",
            color="#4c72b0",
            alpha=0.85,
        )
        bars_f = ax.bar(
            x + w / 2,
            [r.fused_us for r in subset],
            w,
            label="Fused kernel",
            color="#55a868",
            alpha=0.85,
        )

        for bar, r in zip(bars_f, subset):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{r.speedup:.2f}x",
                ha="center",
                va="bottom",
                fontsize=7,
                fontweight="bold",
            )

        ax.set_title(f"Latency us -- {dtype_name.upper()}\n(lower is better)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_ylabel("Latency (us)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")

    plt.suptitle(
        "silu_and_mul_dynamic_per_token_quant: fused vs two-step baseline",
        fontweight="bold",
    )
    plt.tight_layout()
    fname = "benchmark_silu_and_mul_dynamic_per_token_quant.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved -> {fname}")
    return fname


# ---------------------------------------------------------------------------
# PR comment summary helper
# ---------------------------------------------------------------------------
def print_pr_summary(results: list[BenchResult]) -> None:
    """Print a markdown table ready to paste into the GitHub PR comment."""
    print("\n" + "=" * 80)
    print("PR comment (copy-paste ready markdown)")
    print("=" * 80)
    print()
    print("## Benchmark: fused vs two-step `silu_and_mul` + FP8 quant\n")
    print(f"GPU: `{torch.cuda.get_device_name()}`  ")
    print(f"FP8 dtype: `float8_e4m3fn`  ")
    print(f"Measurement: median over {RUNS} iterations\n")
    print("| dtype | tokens | d | baseline us | fused us | speedup | saved us |")
    print("|-------|-------:|--:|------------:|---------:|--------:|---------:|")
    for r in results:
        print(
            f"| {r.dtype} | {r.num_tokens} | {r.d} "
            f"| {r.baseline_us:.1f} | {r.fused_us:.1f} "
            f"| **{r.speedup:.2f}x** | {r.saved_us:.1f} |"
        )
    print()
    print(
        "> **Baseline**: `silu_and_mul()` -> `dynamic_scaled_fp8_quant()` "
        "(two kernel launches)  \n"
        "> **Fused**: `silu_and_mul_dynamic_per_token_quant()` "
        "(one kernel launch, one global-memory read of gate+up)\n"
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    results = run_benchmarks()
    print_pr_summary(results)
    if not args.no_plot:
        save_plot(results)
