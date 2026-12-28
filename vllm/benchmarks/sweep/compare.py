# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import regex as re

from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.utils.import_utils import PlaceholderModule

from .plot import _convert_inf_nan_strings, _json_load_bytes

try:
    import pandas as pd
except ImportError:
    pd = PlaceholderModule("pandas")

DEFAULT_METRICS = (
    "request_throughput",
    "output_throughput",
    "total_token_throughput",
    "median_ttft_ms",
    "p99_ttft_ms",
    "median_tpot_ms",
    "median_itl_ms",
    "p99_itl_ms",
    "median_e2el_ms",
)


def _is_missing(value: object) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _matches(value: object, target: str) -> bool:
    """Whether a sweep parameter value equals the target given on the CLI."""
    if _is_missing(value):
        return target.casefold() == "none"
    if isinstance(value, bool):
        return str(value).casefold() == target.casefold()
    if isinstance(value, (int, float)):
        try:
            return float(value) == float(target)
        except ValueError:
            return False

    return str(value) == target


def _bench_comb(summary_path: Path) -> str:
    # `sweep serve` saves runs under SERVE--<serve>-BENCH--<bench>[-WL--<workload>]
    return re.sub(r"^SERVE--.*?(?=-BENCH--|-WL--|$)", "", summary_path.parent.name)


def compare(
    experiment_dir: Path,
    *,
    compare_by: str,
    baseline: str,
    metrics: list[str],
) -> "pd.DataFrame":
    records = [
        {"bench_comb": _bench_comb(path).removeprefix("-"), "_dir": path.parent.name}
        | run_data
        for path in sorted(experiment_dir.rglob("summary.json"))
        for run_data in _json_load_bytes(path)
    ]
    if not records:
        msg = f"Did not find any parameter sweep results under {experiment_dir}"
        raise ValueError(msg)

    df = pd.DataFrame.from_records(_convert_inf_nan_strings(records))
    for col in (compare_by, *metrics):
        if col not in df.columns:
            raise ValueError(f"Cannot find {col!r} in the results")
    # Non-numeric values become NaN, which fails `--max-overhead-pct`
    df[metrics] = df[metrics].apply(pd.to_numeric, errors="coerce")

    values = df[compare_by].astype(object)
    df["_value"] = ["None" if _is_missing(v) else str(v) for v in values]
    df["_is_baseline"] = [_matches(v, baseline) for v in values]
    if df["_is_baseline"].all() or not df["_is_baseline"].any():
        raise ValueError(
            f"Need runs with {compare_by}={baseline} and runs with another value. "
            f"Found values: {sorted(set(df['_value']))}"
        )
    if (df.groupby(["bench_comb", "_value"])["_dir"].nunique() > 1).any():
        raise ValueError(f"--serve-params entries must differ only in {compare_by}")

    rows = list[dict[str, object]]()
    skipped = list[str]()
    for bench_comb, group in df.groupby("bench_comb", sort=True):
        base = group[group["_is_baseline"]]
        cands = group[~group["_is_baseline"]]
        if base.empty or cands.empty:
            missing = "baseline" if base.empty else "non-baseline"
            print(f"[SKIPPED BENCH COMBINATION] {bench_comb!r}: no {missing} runs")
            skipped.append(bench_comb)
            continue

        for value, cand in cands.groupby("_value"):
            for metric in metrics:
                b, c = base[metric].mean(), cand[metric].mean()
                delta_pct = (c - b) / b * 100 if b else math.nan
                # Lower rates and higher latencies are both positive overhead
                overhead_pct = delta_pct if metric.endswith("_ms") else 0.0 - delta_pct
                rows.append(
                    {
                        "bench_comb": bench_comb,
                        compare_by: value,
                        "metric": metric,
                        "baseline": b,
                        "value": c,
                        "delta_pct": delta_pct,
                        "overhead_pct": overhead_pct,
                        "baseline_std_pct": base[metric].std() / b * 100
                        if b
                        else math.nan,
                        "baseline_runs": int(base[metric].count()),
                        "runs": int(cand[metric].count()),
                    }
                )

    result = pd.DataFrame.from_records(rows)
    result.attrs["skipped"] = skipped
    return result


@dataclass(slots=True)
class SweepCompareArgs:
    experiment_dir: Path
    compare_by: str
    baseline: str
    metrics: list[str]
    max_overhead_pct: float | None

    parser_name: ClassVar[str] = "compare"
    parser_help: ClassVar[str] = (
        "Compare parameter sweep results against a baseline setting."
    )

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace):
        experiment_dir = Path(args.EXPERIMENT_DIR)
        if not experiment_dir.exists():
            raise ValueError(f"No parameter sweep results under {experiment_dir}")

        return cls(
            experiment_dir=experiment_dir,
            compare_by=args.compare_by,
            baseline=args.baseline,
            metrics=args.metrics.split(","),
            max_overhead_pct=args.max_overhead_pct,
        )

    @classmethod
    def add_cli_args(cls, parser: FlexibleArgumentParser) -> FlexibleArgumentParser:
        parser.add_argument(
            "EXPERIMENT_DIR",
            type=str,
            help="The directory containing the sweep results to compare.",
        )
        parser.add_argument(
            "--compare-by",
            type=str,
            required=True,
            help="The `--serve-params` parameter that differs between the runs "
            "to compare, e.g. `kv_events_config.enable_kv_cache_events`. "
            "Runs are paired by `--bench-params` combination.",
        )
        parser.add_argument(
            "--baseline",
            type=str,
            required=True,
            help="The value of `--compare-by` for the baseline runs, e.g. `false`. "
            "Use `None` for runs that do not set the parameter.",
        )
        parser.add_argument(
            "--metrics",
            type=str,
            default=",".join(DEFAULT_METRICS),
            help="Comma-separated list of metrics to compare. Metrics ending in "
            "`_ms` are latencies (lower is better); the rest are rates "
            "(higher is better).",
        )
        parser.add_argument(
            "--max-overhead-pct",
            type=float,
            default=None,
            help="If set, exit with an error when any metric is worse than the "
            "baseline by more than this percentage, or cannot be compared.",
        )

        return parser


def run_main(args: SweepCompareArgs):
    result = compare(
        args.experiment_dir,
        compare_by=args.compare_by,
        baseline=args.baseline,
        metrics=args.metrics,
    )

    if result.empty:
        msg = "No bench combination has both baseline and non-baseline runs"
        if args.max_overhead_pct is not None:
            raise SystemExit(msg)
        print(msg)
        return result

    output_path = args.experiment_dir / "compare.csv"
    result.to_csv(output_path, index=False)
    print(result.to_string(index=False))
    print(f"Comparison has been saved at: {output_path}")

    if args.max_overhead_pct is not None:
        # NaN (e.g. a zero baseline) fails the check instead of passing silently
        failed = result[~(result["overhead_pct"] <= args.max_overhead_pct)]
        errors = [] if failed.empty else [failed.to_string(index=False)]
        if skipped := result.attrs["skipped"]:
            errors.append(f"Skipped bench combinations: {skipped}")
        if errors:
            raise SystemExit(
                f"Overhead exceeds {args.max_overhead_pct}% or cannot be computed:\n"
                + "\n".join(errors)
            )

    return result


def main(args: argparse.Namespace):
    run_main(SweepCompareArgs.from_cli_args(args))


if __name__ == "__main__":
    parser = FlexibleArgumentParser(description=SweepCompareArgs.parser_help)
    SweepCompareArgs.add_cli_args(parser)

    main(parser.parse_args())
