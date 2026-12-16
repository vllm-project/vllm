# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import tempfile
from typing import Protocol

from prometheus_client import REGISTRY, CollectorRegistry, multiprocess
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import Collector

from vllm.logger import init_logger

logger = init_logger(__name__)

# Global temporary directory for prometheus multiprocessing
_prometheus_multiproc_dir: tempfile.TemporaryDirectory | None = None

# Temporary workaround for prometheus_client multiprocess mode (see
# prometheus/client_python#720 and prometheus/client_python#916): mmap-backed
# gauges cannot drop removed label series, so evicted series linger forever.
# Collectors registered here are served from this process's in-memory state
# alongside MultiProcessCollector. Caveats: `/metrics?name[]` filtering does
# not see collectors on this sub-registry, and state is process-local (not
# preserved if a stat logger is recreated).
_process_local_registry = CollectorRegistry()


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
        registry.register(_process_local_registry)
        return registry

    return REGISTRY


def register_process_local_collector(collector: Collector) -> None:
    """Register a collector served from this process's in-memory state.

    Workaround for prometheus_client multiprocess mode not supporting series
    removal (prometheus/client_python#720, #916). When PROMETHEUS_MULTIPROC_DIR
    is set, the collector is attached to `_process_local_registry` instead of
    writing to shared mmap files, so series it stops yielding disappear from
    `/metrics`.
    """
    if os.getenv("PROMETHEUS_MULTIPROC_DIR") is not None:
        _process_local_registry.register(collector)
    else:
        REGISTRY.register(collector)


class PresenceGauge(Protocol):
    """A gauge whose series exist (value 1) only while present in the latest
    per-engine snapshot."""

    def __init__(
        self, name: str, documentation: str, labelnames: list[str]
    ) -> None: ...

    def set_series(self, engine_idx: int, series: set[tuple[str, ...]]) -> None:
        """Replace `engine_idx`'s active set of label value tuples."""
        ...


class ProcessLocalPresenceGaugeCollector(Collector):
    """In-memory gauge collector for presence series (value 1 while present).

    Registered via `register_process_local_collector` to work around
    prometheus_client multiprocess mode not dropping removed gauge series
    (prometheus/client_python#720, #916).
    """

    def __init__(self, name: str, documentation: str, labelnames: list[str]):
        self._name = name
        self._documentation = documentation
        self._labelnames = labelnames
        self._series: dict[int, set[tuple[str, ...]]] = {}
        register_process_local_collector(self)

    def set_series(self, engine_idx: int, series: set[tuple[str, ...]]) -> None:
        self._series[engine_idx] = series

    def collect(self):
        family = GaugeMetricFamily(
            self._name, self._documentation, labels=self._labelnames
        )
        for series in tuple(self._series.values()):
            for labels in sorted(series):
                family.add_metric(labels, 1)
        yield family


def unregister_vllm_metrics():
    """Unregister any existing vLLM collectors from the prometheus registry.

    This is useful for testing and CI/CD where metrics may be registered
    multiple times across test runs.

    Also, in case of multiprocess, we need to unregister the metrics from the
    global registry.
    """
    # Unregister any existing vLLM collectors
    for registry in (REGISTRY, _process_local_registry):
        for collector in list(registry._collector_to_names):
            if hasattr(collector, "_name") and collector._name.startswith("vllm:"):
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
