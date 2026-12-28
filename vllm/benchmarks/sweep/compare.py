# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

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


def _overhead_pct(metric: str, delta_pct: float) -> float:
    # Throughput drops and latency rises are both reported as positive overhead
    return -delta_pct if "throughput" in metric else delta_pct


def compare(
    experiment_dir: Path,
    *,
    compare_by: str,
    baseline: str,
    group_by: list[str],
    metrics: list[str],
) -> "pd.DataFrame":
    records = [
        run_data
        for path in sorted(experiment_dir.rglob("summary.json"))
        for run_data in _json_load_bytes(path)
    ]
    if not records:
        msg = f"Did not find any parameter sweep results under {experiment_dir}"
        raise ValueError(msg)

    df = pd.DataFrame.from_records(_convert_inf_nan_strings(records))
    for col in (compare_by, *group_by, *metrics):
        if col not in df.columns:
            raise ValueError(f"Cannot find {col!r} in the results")

    df["_value"] = [
        "None" if _is_missing(v) else str(v) for v in df[compare_by].astype(object)
    ]
    df["_is_baseline"] = [_matches(v, baseline) for v in df[compare_by].astype(object)]
    if not df["_is_baseline"].any():
        raise ValueError(
            f"No run has {compare_by}={baseline}. "
            f"Found values: {sorted(set(df['_value']))}"
        )

    groups = df.groupby(group_by, dropna=False, sort=True) if group_by else [((), df)]

    rows = list[dict[str, object]]()
    for keys, group in groups:
        group_values = dict(zip(group_by, keys if isinstance(keys, tuple) else (keys,)))
        base = group[group["_is_baseline"]]
        if base.empty:
            print(f"[SKIPPED GROUP] {group_values}: no baseline run")
            continue

        base_mean = base[metrics].mean()
        for value, cand in group[~group["_is_baseline"]].groupby("_value"):
            cand_mean = cand[metrics].mean()
            for metric in metrics:
                b, c = float(base_mean[metric]), float(cand_mean[metric])
                delta_pct = (c - b) / b * 100 if b else math.nan
                rows.append(
                    {
                        **group_values,
                        compare_by: value,
                        "metric": metric,
                        "baseline": b,
                        "value": c,
                        "delta_pct": delta_pct,
                        "overhead_pct": _overhead_pct(metric, delta_pct),
                        "baseline_runs": len(base),
                        "runs": len(cand),
                    }
                )

    return pd.DataFrame.from_records(rows)


@dataclass(slots=True)
class SweepCompareArgs:
    experiment_dir: Path
    compare_by: str
    baseline: str
    group_by: list[str]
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
            group_by=[] if not args.group_by else args.group_by.split(","),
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
            help="The parameter that differs between the runs to compare, "
            "e.g. `kv_events_config.enable_kv_cache_events`.",
        )
        parser.add_argument(
            "--baseline",
            type=str,
            required=True,
            help="The value of `--compare-by` for the baseline runs, e.g. `false`. "
            "Use `None` for runs that do not set the parameter.",
        )
        parser.add_argument(
            "--group-by",
            type=str,
            default="",
            help="Comma-separated list of variables to compare within, "
            "e.g. `_benchmark_name,max_concurrency`.",
        )
        parser.add_argument(
            "--metrics",
            type=str,
            default=",".join(DEFAULT_METRICS),
            help="Comma-separated list of metrics to compare.",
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
        group_by=args.group_by,
        metrics=args.metrics,
    )

    if result.empty:
        # e.g. the server failed to start for every non-baseline setting
        msg = f"No runs with {args.compare_by} other than {args.baseline} to compare"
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
        if not failed.empty:
            raise SystemExit(
                f"Overhead exceeds {args.max_overhead_pct}% or cannot be computed:\n"
                + failed.to_string(index=False)
            )

    return result


def main(args: argparse.Namespace):
    run_main(SweepCompareArgs.from_cli_args(args))


if __name__ == "__main__":
    parser = FlexibleArgumentParser(description=SweepCompareArgs.parser_help)
    SweepCompareArgs.add_cli_args(parser)

    main(parser.parse_args())
