# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from functools import cached_property
from itertools import pairwise
from typing import Literal

from packaging.version import parse
from pydantic import Field, StrictInt, field_validator, model_validator

import vllm.envs as envs
from vllm import version
from vllm.config.utils import CompileFactors, config, get_from_deprecated_env_if_set
from vllm.logger import init_logger

logger = init_logger(__name__)

DetailedTraceModules = Literal["model", "worker", "all"]


@config
class ObservabilityConfig:
    """Configuration for observability - metrics and tracing."""

    show_hidden_metrics_for_version: str | None = None
    """Enable deprecated Prometheus metrics that have been hidden since the
    specified version. For example, if a previously deprecated metric has been
    hidden since the v0.7.0 release, you use
    `--show-hidden-metrics-for-version=0.7` as a temporary escape hatch while
    you migrate to new metrics. The metric is likely to be removed completely
    in an upcoming release."""

    @cached_property
    def show_hidden_metrics(self) -> bool:
        """Check if the hidden metrics should be shown."""
        if self.show_hidden_metrics_for_version is None:
            return False
        return version._prev_minor_version_was(self.show_hidden_metrics_for_version)

    otlp_traces_endpoint: str | None = None
    """Target URL to which OpenTelemetry traces will be sent."""

    collect_detailed_traces: list[DetailedTraceModules] | None = None
    """It makes sense to set this only if `--otlp-traces-endpoint` is set. If
    set, it will collect detailed traces for the specified modules. This
    involves use of possibly costly and or blocking operations and hence might
    have a performance impact.

    Note that collecting detailed timing information for each request can be
    expensive."""

    per_request_spec_decode_metrics: Literal["none", "summary", "detailed"] = "none"
    """Include per-request speculative-decoding acceptance metrics in the
    response under `metrics.speculative_decoding`. `none` disables; `summary` adds mean
    acceptance length, draft acceptance rate, and the step-by-draft-length
    histogram; `detailed` additionally records the ordered per-step
    accepted/proposed arrays (one entry per verify step). Only reported for
    single-sequence requests (`n == 1`), mirroring the timing metrics. No effect
    unless speculative decoding is enabled. Independent of `--disable-log-stats`.
    This is the per-request response-body counterpart of the aggregate
    `vllm:spec_decode_*` Prometheus metrics. The response field is experimental
    and its shape may change in a future release."""

    kv_cache_metrics: bool = False
    """Enable KV cache residency metrics (lifetime, idle time, reuse gaps).
    Uses sampling to minimize overhead.
    Requires log stats to be enabled (i.e., --disable-log-stats not set)."""

    kv_cache_metrics_sample: float = Field(default=0.01, gt=0, le=1)
    """Sampling rate for KV cache metrics (0.0, 1.0]. Default 0.01 = 1% of blocks."""

    custom_histogram_buckets: dict[str, list[float]] | None = None
    """Custom Prometheus histogram bucket boundaries, as a JSON mapping from
    bucket-family key to a list of strictly increasing, positive, finite
    upper bounds. When a family key is present, its list replaces the default
    buckets for every histogram in that family; families not listed keep
    their defaults. Known families: `request_latency`, `time_to_first_token`,
    `inter_token_latency`, `iteration_tokens`, `request_params_n`,
    `request_num_preemptions`, `request_tokens`, `kv_cache_residency`. Example:
    `--custom-histogram-buckets '{"request_latency": [0.01, 0.05, 0.1, 0.5]}'`.
    Note that every extra bucket adds one time series per metric and label
    set."""

    ttft_uncached_prompt_token_bounds: list[StrictInt] | None = None
    """Enable a TTFT histogram grouped by uncached prompt length. Supply
    strictly increasing, positive, inclusive token upper bounds.
    Omit to disable. Requires the Python frontend, log stats, and no KV connector.
    """

    cudagraph_metrics: bool = False
    """Log, at every stats logging interval, how the steps ran: their share per CUDA
    graph mode and batch kind, token counts and padding, and how many eager steps
    were too large for any graph. The same data is exported as Prometheus metrics
    whenever stats logging is enabled. See
    https://docs.vllm.ai/en/latest/design/cuda_graphs/#checking-cuda-graph-coverage"""

    enable_layerwise_nvtx_tracing: bool = False
    """Deprecated: per-layer tracing was only implemented by the removed Model Runner
    V1. This now only adds NVTX range markers around calls to the compiled model, and
    will be removed in a future release. It doesn't work with CUDA graphs enabled."""

    enable_mfu_metrics: bool = False
    """Enable Model FLOPs Utilization (MFU) metrics."""

    enable_mm_processor_stats: bool = False
    """Enable collection of timing statistics for multimodal processor operations.
    This is for internal use only (e.g., benchmarks) and is not exposed as a CLI
    argument."""

    enable_logging_iteration_details: bool = False
    """Enable detailed logging of iteration details.
    If set, vllm EngineCore will log iteration details
    This includes number of context/generation requests and tokens
    and, where the output worker measures it with CUDA events, the
    elapsed GPU time for the iteration.

    Stat loggers also receive two workload summaries, which are not printed
    in the log; read them in a custom stat logger. Each iteration record has
    `scheduled_workload`, a summary of the KV context lengths of the requests
    that iteration scheduled, and `SchedulerStats` has `queued_workload`, a
    summary of the requests that are still waiting.

    Stat loggers also get a `SchedulerStats` with `engine_idle` set to `True`
    when the engine has no work left and stops stepping, and one with `False`
    when it resumes.

    With `--api-server-count` above 1, the engine sends the stats of each
    step to only one of the API servers, so the stat loggers of any one
    server receive only part of the iterations."""

    jit_monitor_mode: Literal["warn", "error"] = "warn"
    """How to handle post-warmup JIT compilation events."""

    jit_monitor_verbose: bool = False
    """Log every monitored JIT compile with runtime details. This can emit many
    logs and add overhead, so it is intended for debugging."""

    log_model_inspection: bool = False
    """Log a transformers-style hierarchical view of the model structure (with
    quantization methods and attention backends) after model creation."""

    @cached_property
    def collect_model_forward_time(self) -> bool:
        """Whether to collect model forward time for the request."""
        return self.collect_detailed_traces is not None and (
            "model" in self.collect_detailed_traces
            or "all" in self.collect_detailed_traces
        )

    @cached_property
    def collect_model_execute_time(self) -> bool:
        """Whether to collect model execute time for the request."""
        return self.collect_detailed_traces is not None and (
            "worker" in self.collect_detailed_traces
            or "all" in self.collect_detailed_traces
        )

    def compile_factors(self) -> CompileFactors:
        """This config does not affect the compiled graph.

        If a field starts affecting it, return
        `get_compile_factors(self, ignored_factors)` with every other field in
        `ignored_factors`.
        """
        return {}

    @field_validator("show_hidden_metrics_for_version")
    @classmethod
    def _validate_show_hidden_metrics_for_version(cls, value: str | None) -> str | None:
        if value is not None:
            # Raises an exception if the string is not a valid version.
            parse(value)
        return value

    @field_validator("otlp_traces_endpoint")
    @classmethod
    def _validate_otlp_traces_endpoint(cls, value: str | None) -> str | None:
        if value is not None:
            from vllm.tracing import is_tracing_available, otel_import_error_traceback

            if not is_tracing_available():
                raise ValueError(
                    "OpenTelemetry is not available. Unable to configure "
                    "'otlp_traces_endpoint'. Ensure OpenTelemetry packages are "
                    f"installed. Original error:\n{otel_import_error_traceback}"
                )
        return value

    @field_validator("ttft_uncached_prompt_token_bounds")
    @classmethod
    def _validate_ttft_uncached_prompt_token_bounds(
        cls, bounds: list[int] | None
    ) -> list[int] | None:
        if bounds and (bounds[0] <= 0 or any(a >= b for a, b in pairwise(bounds))):
            raise ValueError(
                "TTFT token bounds must be positive and strictly increasing"
            )
        return bounds

    @field_validator("custom_histogram_buckets", mode="before")
    @classmethod
    def _reject_bool_histogram_bounds(cls, value: object) -> object:
        """Reject booleans before pydantic silently coerces them to floats."""
        if isinstance(value, dict):
            for family, buckets in value.items():
                if not isinstance(buckets, list):
                    continue
                for bound in buckets:
                    if isinstance(bound, bool):
                        raise ValueError(
                            f"custom_histogram_buckets[{family!r}]: bound "
                            f"{bound!r} must be a number, not a boolean"
                        )
        return value

    @field_validator("custom_histogram_buckets")
    @classmethod
    def _validate_custom_histogram_buckets(
        cls, value: dict[str, list[float]] | None
    ) -> dict[str, list[float]] | None:
        if value is None:
            return value
        from vllm.v1.metrics.buckets import BUCKET_FAMILY_KEYS

        for family, buckets in value.items():
            if family not in BUCKET_FAMILY_KEYS:
                raise ValueError(
                    f"custom_histogram_buckets: unknown bucket family "
                    f"{family!r}; known families: {sorted(BUCKET_FAMILY_KEYS)}"
                )
            if not buckets:
                raise ValueError(
                    f"custom_histogram_buckets[{family!r}]: bucket list "
                    "must not be empty"
                )
            for bound in buckets:
                if not math.isfinite(bound) or bound <= 0:
                    raise ValueError(
                        f"custom_histogram_buckets[{family!r}]: bound "
                        f"{bound!r} must be finite and greater than 0"
                    )
            if any(a >= b for a, b in pairwise(buckets)):
                raise ValueError(
                    f"custom_histogram_buckets[{family!r}]: bounds {buckets} "
                    "must be strictly increasing"
                )
        return value

    @model_validator(mode="after")
    def _validate_tracing_config(self):
        if self.collect_detailed_traces and not self.otlp_traces_endpoint:
            raise ValueError(
                "collect_detailed_traces requires `--otlp-traces-endpoint` to be set."
            )
        if self.enable_layerwise_nvtx_tracing:
            logger.warning_once(
                "enable_layerwise_nvtx_tracing is deprecated and no longer traces "
                "each layer; it only marks calls to the compiled model. It will be "
                "removed in a future release."
            )
        if (
            not self.log_model_inspection
            and get_from_deprecated_env_if_set(
                "VLLM_LOG_MODEL_INSPECTION",
                removal_version="v0.38.0",
                field_name="--log-model-inspection",
            )
            is not None
        ):
            self.log_model_inspection = envs.VLLM_LOG_MODEL_INSPECTION
        return self
