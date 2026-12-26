# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import json
import math
import os
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np


def redact_sensitive_namespace(
    args: argparse.Namespace, fields: tuple[str, ...]
) -> argparse.Namespace:
    """Return a copy of CLI arguments with selected values redacted."""
    redacted_args = argparse.Namespace(**vars(args))
    for field in fields:
        if getattr(redacted_args, field, None) is not None:
            setattr(redacted_args, field, "***")
    return redacted_args


def parse_request_headers(items: list[str] | None) -> dict[str, str] | None:
    if not items:
        return None

    headers = {}
    for item in items:
        key, separator, value = item.partition("=")
        if not separator:
            raise ValueError("Invalid header format. Please use KEY=VALUE format.")
        key = key.strip()
        if key.lower() == "authorization":
            key = "Authorization"
        headers[key] = value.strip()
    return headers


def extract_field(
    args: argparse.Namespace, extra_info: dict[str, Any], field_name: str
) -> str:
    if field_name in extra_info:
        return extra_info[field_name]

    v: Any = args
    # For example, args.compilation_config.mode
    for nested_field in field_name.split("."):
        if not hasattr(v, nested_field):
            return ""
        v = getattr(v, nested_field)
    return v


def use_compile(args: argparse.Namespace, extra_info: dict[str, Any]) -> bool:
    """Check if the benchmark is run with torch.compile."""
    return not (
        extract_field(args, extra_info, "compilation_config.mode") == "0"
        or "eager" in getattr(args, "output_json", "")
        or "eager" in getattr(args, "result_filename", "")
    )


def convert_to_pytorch_benchmark_format(
    args: argparse.Namespace, metrics: dict[str, list], extra_info: dict[str, Any]
) -> list:
    """Save the benchmark results in the format used by PyTorch OSS benchmark with
    on metric per record
    https://github.com/pytorch/pytorch/wiki/How-to-integrate-with-PyTorch-OSS-benchmark-database
    """
    records: list[Any] = []
    if not os.environ.get("SAVE_TO_PYTORCH_BENCHMARK_FORMAT", False):
        return records

    for name, benchmark_values in metrics.items():
        if not isinstance(benchmark_values, list):
            raise TypeError(
                f"benchmark_values for metric '{name}' must be a list, "
                f"but got {type(benchmark_values).__name__}"
            )

        record = {
            "benchmark": {
                "name": "vLLM benchmark",
                "extra_info": {
                    "args": vars(args),
                    "compilation_config.mode": extract_field(
                        args, extra_info, "compilation_config.mode"
                    ),
                    "optimization_level": extract_field(
                        args, extra_info, "optimization_level"
                    ),
                    # A boolean field used by vLLM benchmark HUD dashboard
                    "use_compile": use_compile(args, extra_info),
                },
            },
            "model": {
                "name": args.model,
            },
            "metric": {
                "name": name,
                "benchmark_values": benchmark_values,
                "extra_info": extra_info,
            },
        }

        tp = record["benchmark"]["extra_info"]["args"].get("tensor_parallel_size")
        # Save tensor_parallel_size parameter if it's part of the metadata
        if not tp and "tensor_parallel_size" in extra_info:
            record["benchmark"]["extra_info"]["args"]["tensor_parallel_size"] = (
                extra_info["tensor_parallel_size"]
            )

        records.append(record)

    return records


class InfEncoder(json.JSONEncoder):
    def clear_inf(self, o: Any):
        if isinstance(o, dict):
            return {
                str(k)
                if not isinstance(k, (str, int, float, bool, type(None)))
                else k: self.clear_inf(v)
                for k, v in o.items()
            }
        elif isinstance(o, list):
            return [self.clear_inf(v) for v in o]
        elif isinstance(o, float) and math.isinf(o):
            return "inf"
        return o

    def iterencode(self, o: Any, *args, **kwargs) -> Any:
        return super().iterencode(self.clear_inf(o), *args, **kwargs)


def write_to_json(filename: str, records: list) -> None:
    with open(filename, "w") as f:
        json.dump(
            records,
            f,
            cls=InfEncoder,
            default=lambda o: f"<{type(o).__name__} is not JSON serializable>",
        )


@dataclass(frozen=True, slots=True)
class LatencyStats:
    """Summary of a latency distribution, in milliseconds."""

    mean: float
    std: float
    median: float
    # (percentile, value) pairs in the requested order.
    percentiles: list[tuple[float, float]]


def summarize_latencies_ms(
    values_s: Sequence[float], selected_percentiles: Iterable[float]
) -> LatencyStats:
    """Summarize latencies given in seconds; an empty input yields zeros."""
    values = values_s or 0
    return LatencyStats(
        mean=np.mean(values) * 1000,
        std=np.std(values) * 1000,
        median=np.median(values) * 1000,
        percentiles=[
            (p, np.percentile(values, p) * 1000) for p in selected_percentiles
        ],
    )


def compute_tpot(latency: float, ttft: float, output_len: int) -> float | None:
    """Mean time per output token after the first; None if output_len <= 1."""
    if output_len <= 1:
        return None
    return (latency - ttft) / (output_len - 1)


@contextmanager
def default_vllm_config():
    """Set a default VllmConfig for cases that directly test CustomOps or pathways
    that use get_current_vllm_config() outside of a full engine context.
    """
    from vllm.config import VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig()):
        yield
