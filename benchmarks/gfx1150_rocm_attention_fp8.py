#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1150 (Radeon 890M) attention comparison and FP8 config generation.

Run on real gfx1150 silicon. This script does not ship tuned kernels or
copy gfx1151 JSON onto gfx1150. Missing W8A8 block-FP8 configs keep the
explicit default in `fp8_utils.w8a8_triton_block_scaled_mm` until this
sweep writes `device_name=AMD_Radeon_890M` files.

Examples (from the repo root, with a ROCm vLLM install):

    .venv/bin/python benchmarks/gfx1150_rocm_attention_fp8.py --dry-run
    .venv/bin/python benchmarks/gfx1150_rocm_attention_fp8.py --mode attn
    .venv/bin/python benchmarks/gfx1150_rocm_attention_fp8.py
        --mode fp8 --install-configs
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ATTN_BENCH = REPO_ROOT / "benchmarks" / "attention_benchmarks" / "benchmark.py"
FP8_CONFIG_DIR = (
    REPO_ROOT
    / "vllm"
    / "model_executor"
    / "layers"
    / "quantization"
    / "utils"
    / "configs"
)

# Decode / short prefill sizes that fit a 16 CU, 48 GB UMA part.
ATTN_BATCH_SPECS = ("q512", "q2k", "8q1s1k", "16q1s2k")
FP16_ATTN_BACKENDS = ("TRITON_ATTN", "ROCM_ATTN", "ROCM_RDNA_ATTN")
# Ungated 7B-8B model so --mode attn works without a gated HF token
# (benchmark.py otherwise defaults to gated meta-llama/Meta-Llama-3-8B).
DEFAULT_FP16_MODEL = "Qwen/Qwen2.5-7B-Instruct"

# TP=1 shapes used by 7B-8B class models that fit this APU. Not DeepSeek-V3.
FP8_WEIGHT_SHAPES = (
    (4096, 4096),
    (4096, 14336),
    (14336, 4096),
    (2048, 8192),
    (8192, 2048),
)
FP8_BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)


def _gcn_arch() -> str:
    try:
        import torch
    except ImportError:
        return ""

    if not torch.cuda.is_available():
        return ""
    props = torch.cuda.get_device_properties(0)
    return str(getattr(props, "gcnArchName", "") or "")


def _require_rocm_gpu(allow_other_gpu: bool) -> str:
    arch = _gcn_arch()
    if not arch:
        raise SystemExit(
            "No ROCm GPU detected. Run this on gfx1150 hardware, or pass "
            "--dry-run to print the planned commands."
        )
    if "gfx1150" not in arch and not allow_other_gpu:
        raise SystemExit(
            f"Expected gfx1150, found {arch!r}. Pass --allow-other-gpu to "
            "run the same commands on another ROCm GPU."
        )
    return arch


def _attn_commands(
    python: str,
    output_dir: Path,
    fp16_model: str = DEFAULT_FP16_MODEL,
    fp16_backends: tuple[str, ...] = FP16_ATTN_BACKENDS,
    include_octave: bool = True,
) -> list[list[str]]:
    output_dir = output_dir.resolve()
    common = [
        python,
        str(ATTN_BENCH),
        "--batch-specs",
        *ATTN_BATCH_SPECS,
        "--output-csv",
    ]
    fp16 = [
        *common,
        str(output_dir / "attn_fp16.csv"),
        "--backends",
        *fp16_backends,
        "--head-dim",
        "128",
        "--num-q-heads",
        "32",
        "--num-kv-heads",
        "8",
        "--kv-cache-dtype",
        "auto",
        "--model",
        fp16_model,
    ]
    octave = [
        *common,
        str(output_dir / "attn_octave.csv"),
        "--backends",
        "ROCM_OCTAVE",
        "--head-dim",
        "256",
        "--num-q-heads",
        "6",
        "--num-kv-heads",
        "1",
        "--kv-cache-dtype",
        "octave_k3v4",
        "--model",
        "Qwen/Qwen3.8-27B",
    ]
    return [fp16, octave] if include_octave else [fp16]


def _run_attn(
    python: str,
    output_dir: Path,
    dry_run: bool,
    fp16_model: str = DEFAULT_FP16_MODEL,
    fp16_backends: tuple[str, ...] = FP16_ATTN_BACKENDS,
    include_octave: bool = True,
) -> None:
    output_dir = output_dir.resolve()
    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
    for cmd in _attn_commands(
        python,
        output_dir,
        fp16_model=fp16_model,
        fp16_backends=fp16_backends,
        include_octave=include_octave,
    ):
        print(" ".join(cmd))
        if dry_run:
            continue
        subprocess.run(cmd, check=True, cwd=ATTN_BENCH.parent)


def _parse_shapes(raw: list[str] | None) -> list[tuple[int, int]]:
    if not raw:
        return list(FP8_WEIGHT_SHAPES)
    shapes = []
    for item in raw:
        n_str, k_str = item.split(",", 1)
        shapes.append((int(n_str), int(k_str)))
    return shapes


def _run_fp8(
    save_path: Path,
    shapes: list[tuple[int, int]],
    install_configs: bool,
    dry_run: bool,
) -> None:
    print(
        "FP8 tune shapes (N,K):",
        ", ".join(f"{n}x{k}" for n, k in shapes),
    )
    print(f"FP8 configs will be written under {save_path}")
    print(
        "These files are valid only after this sweep runs on the GPU that "
        "will serve the model. Do not copy gfx1151 or Instinct JSON here."
    )
    if dry_run:
        return

    sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "kernels"))
    import benchmark_w8a8_block_fp8 as tuner
    import torch

    save_path.mkdir(parents=True, exist_ok=True)
    torch.cuda.init()
    search_space = tuner.get_configs_compute_bound()
    block_n = block_k = 128
    search_space = [c for c in search_space if block_k % c["BLOCK_SIZE_K"] == 0]
    out_dtype = torch.float16
    for n, k in shapes:
        print(f"Tune W8A8 block FP8 for N={n}, K={k}")
        best = {}
        for m in FP8_BATCH_SIZES:
            best[m] = tuner.tune(
                m, n, k, [block_n, block_k], out_dtype, search_space, "fp8"
            )
        tuner.save_configs(n, k, block_n, block_k, best, str(save_path), "fp8")

    if install_configs:
        FP8_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        pattern = "N=*device_name=*,dtype=fp8_w8a8,block_shape=*.json"
        for src in save_path.glob(pattern):
            dest = FP8_CONFIG_DIR / src.name
            dest.write_text(src.read_text())
            print(f"Installed {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("attn", "fp8", "all"),
        default="all",
        help="Attention comparison, FP8 tuning, or both.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("gfx1150_rocm_results"),
        help="Directory for attention CSVs and FP8 JSON.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_FP16_MODEL,
        help=(
            "Model config for the FP16 attention comparison "
            "(default: ungated Qwen2.5-7B-Instruct)."
        ),
    )
    parser.add_argument(
        "--attn-backends",
        nargs="+",
        default=list(FP16_ATTN_BACKENDS),
        help="FP16 attention backends to benchmark.",
    )
    parser.add_argument(
        "--skip-octave",
        action="store_true",
        help=(
            "Skip the ROCM_OCTAVE attention run "
            "(useful when vllm._C is not built from source)."
        ),
    )
    parser.add_argument(
        "--shapes",
        nargs="+",
        help="Optional FP8 weight shapes as N,K (overrides the default list).",
    )
    parser.add_argument(
        "--install-configs",
        action="store_true",
        help=(
            "Copy generated FP8 JSON into the in-tree configs directory. "
            "Only after a successful sweep on the target GPU."
        ),
    )
    parser.add_argument(
        "--allow-other-gpu",
        action="store_true",
        help="Allow a ROCm GPU other than gfx1150.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned commands without requiring a GPU.",
    )
    args = parser.parse_args()

    if not args.dry_run:
        arch = _require_rocm_gpu(args.allow_other_gpu)
        print(f"Using GPU arch {arch}")

    output_dir = args.output_dir.resolve()
    python = sys.executable
    if args.mode in ("attn", "all"):
        _run_attn(
            python,
            output_dir,
            args.dry_run,
            fp16_model=args.model,
            fp16_backends=tuple(args.attn_backends),
            include_octave=not args.skip_octave,
        )
    if args.mode in ("fp8", "all"):
        _run_fp8(
            output_dir / "fp8_configs",
            _parse_shapes(args.shapes),
            args.install_configs,
            args.dry_run,
        )


if __name__ == "__main__":
    main()
