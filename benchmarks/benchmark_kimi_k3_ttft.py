# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cold-prefix TTFT on two H200s with the Kimi-K3 eight-layer dummy model.

Run python -m benchmarks.benchmark_kimi_k3_ttft OUTPUT_DIR for TP2 alone.
Add --compare-pcp on a build with Kimi-K3 PCP support to compare both
layouts on the same GPUs. For a regression check against a previous run on
the same hardware, add --baseline PREVIOUS_DIR --max-regression-pct PCT.
"""

import argparse
import json
import math
from itertools import product
from pathlib import Path
from typing import Any

from vllm.benchmarks import serve
from vllm.benchmarks.sweep.server import ServerProcess
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.utils.network_utils import get_open_port

MODEL = "vllm/Kimi-K3-8L-dummy"
CASES = list(product((1024, 4096, 8192, 16384, 30720), (1, 4)))


def measure(output: Path, pcp: int) -> dict[tuple[int, int], dict[str, Any]]:
    layout = "tp2" if pcp == 1 else "pcp2"
    port = get_open_port()
    command = (
        f"vllm serve {MODEL} --host 127.0.0.1 --port {port} "
        f"--tensor-parallel-size {2 // pcp} --prefill-context-parallel-size {pcp} "
        "--trust-remote-code --language-model-only --load-format dummy "
        "--enforce-eager --disable-flashinfer-autotune --no-enable-prefix-caching "
        "--max-model-len 32768 --max-num-batched-tokens 4096 --max-num-seqs 8 "
        "--gpu-memory-utilization 0.95 --enable-per-request-metrics"
    )
    parser = FlexibleArgumentParser()
    serve.add_cli_args(parser)
    results = {}
    with ServerProcess(command.split(), [], show_stdout=True) as server:
        server.wait_until_ready(timeout=1200)
        for length, concurrency in CASES:
            label = f"{layout}-{length}-c{concurrency}"
            args = parser.parse_args(
                (
                    f"--model {MODEL} --port {port} --trust-remote-code "
                    f"--dataset-name random --random-input-len {length} "
                    f"--max-concurrency {concurrency} --random-output-len 1 "
                    "--seed 42 --ignore-eos --temperature 0 --num-warmups 3 "
                    "--num-prompts 20 --percentile-metrics ttft "
                    "--metric-percentiles 50,90,95 --save-result --save-detailed"
                ).split()
                + ["--result-dir", str(output), "--result-filename", f"{label}.json"]
            )
            result = serve.main(args)
            if (
                result["completed"] != args.num_prompts
                or result["failed"]
                or len(result["input_lens"]) != args.num_prompts
                or result["output_lens"] != [1] * args.num_prompts
                or len(result["ttfts"]) != args.num_prompts
                or not all(math.isfinite(t) and t > 0 for t in result["ttfts"])
            ):
                raise RuntimeError(f"Invalid or incomplete TTFT samples for {label}")
            results[length, concurrency] = result
            print(f"{label} median TTFT {result['median_ttft_ms']:.2f} ms")
    return results


def check_regressions(
    output: Path, baseline: Path, limit: float, compare_pcp: bool
) -> None:
    regressions = []
    layouts = ("tp2", "pcp2") if compare_pcp else ("tp2",)
    for layout, (length, concurrency) in product(layouts, CASES):
        name = f"{layout}-{length}-c{concurrency}"
        old = json.loads((baseline / f"{name}.json").read_text())
        new = json.loads((output / f"{name}.json").read_text())
        for key in ("input_lens", "output_lens", "max_concurrency", "model_id"):
            if old[key] != new[key]:
                raise ValueError(f"{name}: {key} differs from baseline")
        before = old["median_ttft_ms"]
        if not math.isfinite(before) or before <= 0 or old["failed"]:
            raise ValueError(f"Invalid baseline for {name}")
        delta = (new["median_ttft_ms"] / before - 1) * 100
        print(f"{name} vs baseline: {delta:+.2f}%")
        if new["median_ttft_ms"] > before * (1 + limit / 100):
            regressions.append(name)
    if regressions:
        raise RuntimeError(f"TTFT regression over {limit}%: {', '.join(regressions)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compare-pcp", action="store_true")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--max-regression-pct", type=float)
    args = parser.parse_args()
    limit = args.max_regression_pct
    if (args.baseline is None) != (limit is None):
        parser.error("Use --baseline and --max-regression-pct together")
    if limit is not None and (not math.isfinite(limit) or limit < 0):
        parser.error("Expected a finite non-negative regression limit")
    if args.baseline is not None and not args.baseline.is_dir():
        parser.error("Expected an existing baseline directory")
    args.output.mkdir(parents=True)
    tp = measure(args.output, 1)
    if args.compare_pcp:
        pcp = measure(args.output, 2)
        print("Input  Concurrency  TP2 (ms)  PCP2 (ms)  Median TTFT change")
        for case in CASES:
            if tp[case]["input_lens"] != pcp[case]["input_lens"]:
                raise RuntimeError(f"Input length mismatch for {case}")
            before = tp[case]["median_ttft_ms"]
            after = pcp[case]["median_ttft_ms"]
            change = (after / before - 1) * 100
            print(*case, f"{before:.2f} {after:.2f} {change:+.2f}%")
    if args.baseline is not None:
        check_regressions(args.output, args.baseline, limit, args.compare_pcp)


if __name__ == "__main__":
    main()
