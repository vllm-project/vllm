# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import tempfile
from typing import cast

from prometheus_client import REGISTRY, CollectorRegistry, Gauge, multiprocess

from vllm.logger import init_logger
from vllm.version import __version__ as VLLM_VERSION

logger = init_logger(__name__)

# Global temporary directory for prometheus multiprocessing
_prometheus_multiproc_dir: tempfile.TemporaryDirectory | None = None

# Always-on family owned by the metrics endpoint rather than by a stat logger.
BUILD_INFO_METRIC_NAME = "vllm:build_info"

_build_info_gauge: Gauge | None = None


def setup_multiprocess_prometheus():
    """Set up prometheus multiprocessing directory if not already configured."""
    global _prometheus_multiproc_dir

    if "PROMETHEUS_MULTIPROC_DIR" not in os.environ:
        # Make TemporaryDirectory for prometheus multiprocessing
        # Note: global TemporaryDirectory will be automatically
        # cleaned up upon exit.
        _prometheus_multiproc_dir = tempfile.TemporaryDirectory()
        os.environ["PROMETHEUS_MULTIPROC_DIR"] = _prometheus_multiproc_dir.name
        logger.debug(
            "Created PROMETHEUS_MULTIPROC_DIR at %s", _prometheus_multiproc_dir.name
        )
    else:
        logger.warning(
            "Found PROMETHEUS_MULTIPROC_DIR was set by user. "
            "This directory must be wiped between vLLM runs or "
            "you will find inaccurate metrics. Unset the variable "
            "and vLLM will properly handle cleanup."
        )


def get_prometheus_registry() -> CollectorRegistry:
    """Get the appropriate prometheus registry based on multiprocessing
    configuration.

    Returns:
        Registry: A prometheus registry

    """
    if os.getenv("PROMETHEUS_MULTIPROC_DIR") is not None:
        logger.debug("Using multiprocess registry for prometheus metrics")
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
        return registry

    return REGISTRY


def register_build_info() -> None:
    """Register the always-on `vllm:build_info{version="..."} 1` metric.

    `/metrics` is mounted unconditionally, but the core engine statistics under
    `vllm:*` (request/queue/token metrics, `vllm:cache_config_info`) are created
    by `PrometheusStatLogger`, which only exists when stat logging is enabled
    (see `AsyncLLM.__init__`). With `--disable-log-stats` and no custom stat
    logger the endpoint therefore answers `200` with none of those series, which
    is indistinguishable from an idle server.

    Registering one family here keeps the endpoint identifiable in that
    configuration. It is a plain gauge set to 1 rather than
    `prometheus_client.Info` because Info is not supported in multiprocess mode
    (same workaround as `vllm:cache_config_info`). Idempotent.
    """
    global _build_info_gauge
    # Do not rely on the module-level cache alone: another path may unregister
    # the collector (tests, a future cleanup), and a stale cache would silently
    # stop exposing the metric.
    registered = REGISTRY._names_to_collectors.get(BUILD_INFO_METRIC_NAME)
    if registered is None:
        _build_info_gauge = Gauge(
            name=BUILD_INFO_METRIC_NAME,
            documentation="Build information of the vLLM server.",
            labelnames=["version"],
            multiprocess_mode="mostrecent",
        )
    else:
        _build_info_gauge = cast(Gauge, registered)
    _build_info_gauge.labels(version=VLLM_VERSION).set(1)


def unregister_vllm_metrics():
    """Unregister any existing vLLM collectors from the prometheus registry.

    This is useful for testing and CI/CD where metrics may be registered
    multiple times across test runs.

    Also, in case of multiprocess, we need to unregister the metrics from the
    global registry.

    `vllm:build_info` is registered by the metrics endpoint, not by a stat
    logger, so it is kept: stat loggers are rebuilt on elastic EP scale-up and
    the endpoint must stay identifiable afterwards.
    """
    registry = REGISTRY
    # Unregister any existing vLLM collectors
    for collector in list(registry._collector_to_names):
        name = getattr(collector, "_name", None)
        if name is None or name == BUILD_INFO_METRIC_NAME:
            continue
        if name.startswith("vllm:"):
            registry.unregister(collector)


def shutdown_prometheus():
    """Shutdown prometheus metrics."""
    path = _prometheus_multiproc_dir
    if path is None:
        return
    try:
        pid = os.getpid()
        multiprocess.mark_process_dead(pid, path)
        logger.debug("Marked Prometheus metrics for process %d as dead", pid)
    except Exception as e:
        logger.error("Error during metrics cleanup: %s", str(e))
