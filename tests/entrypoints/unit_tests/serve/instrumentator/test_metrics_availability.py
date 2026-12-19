# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`/metrics` must stay identifiable when stat logging is disabled.

In the Python frontend, `vllm serve --disable-log-stats` still mounts
`/metrics`, but no `PrometheusStatLogger` is built (see `AsyncLLM.__init__`), so
the core engine statistics it registers (request/queue/token metrics,
`vllm:cache_config_info`, ...) are never registered. The endpoint then answered
`200` with zero `vllm:*` series on a default server, which prometheus scrapers
and dashboards read as "vLLM is up and has no traffic".
"""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY, Gauge
from prometheus_client.parser import text_string_to_metric_families

from vllm.entrypoints.serve.instrumentator.metrics import attach_router
from vllm.v1.metrics.prometheus import unregister_vllm_metrics
from vllm.version import __version__

# Public metric name that scrapers will rely on; keep it pinned here instead of
# importing the implementation constant.
BUILD_INFO = "vllm:build_info"


@pytest.fixture(autouse=True)
def clean_prometheus_registry():
    # A stat logger created by another test in the same process would add the
    # engine families this file asserts on. `--disable-log-stats` means exactly
    # "no PrometheusStatLogger was ever constructed".
    unregister_vllm_metrics()
    yield
    unregister_vllm_metrics()


def _metrics_app() -> FastAPI:
    """Build the app the way the API server does, minus the engine."""
    app = FastAPI()
    attach_router(app)
    return app


def _scrape(app: FastAPI) -> str:
    response = TestClient(app).get("/metrics")
    assert response.status_code == 200
    return response.text


def _families(text: str) -> dict:
    return {family.name: family for family in text_string_to_metric_families(text)}


def test_stats_disabled_exposes_build_info():
    """The endpoint is non-empty and identifies the build it comes from."""
    families = _families(_scrape(_metrics_app()))

    assert BUILD_INFO in families
    # Filter on the version label rather than counting samples: a stale
    # `PROMETHEUS_MULTIPROC_DIR` may add series written by another process.
    samples = [
        sample
        for sample in families[BUILD_INFO].samples
        if sample.labels.get("version") == __version__
    ]
    assert samples
    assert {sample.value for sample in samples} == {1}


def test_stats_disabled_is_distinguishable_from_idle():
    """Only the always-on family survives, so scrapers can tell the difference.

    `vllm:build_info` is always exposed by the Python frontend, while
    `vllm:cache_config_info` is only registered once a `PrometheusStatLogger`
    exists. Seeing build_info without cache_config_info therefore means "stat
    logging is disabled", not "the engine is idle". No request is rendered
    here, so the lazily registered renderer family is also absent.
    """
    vllm_families = {
        name for name in _families(_scrape(_metrics_app())) if name.startswith("vllm:")
    }

    assert vllm_families == {BUILD_INFO}


def test_attach_router_is_idempotent():
    """Attaching the endpoint twice must not duplicate the always-on family."""
    _metrics_app()
    text = _scrape(_metrics_app())

    assert text.count(f"# TYPE {BUILD_INFO} gauge") == 1
    assert len([name for name in _families(text) if name.startswith("vllm:")]) == 1


def test_build_info_is_restored_after_collector_removal():
    """A collector removed by another path must come back on the next attach."""
    _metrics_app()
    # KeyError if the family is missing, which fails the test just the same.
    REGISTRY.unregister(REGISTRY._names_to_collectors[BUILD_INFO])

    assert BUILD_INFO in _families(_scrape(_metrics_app()))


def test_build_info_survives_stat_logger_rebuild():
    """Loggers rebuilt at runtime unregister `vllm:*` metrics, not this one."""
    # A real `PrometheusStatLogger` needs a full `VllmConfig`; a plain gauge
    # exercises the registry path that `unregister_vllm_metrics()` walks.
    engine_family = Gauge(
        name="vllm:test_engine_family",
        documentation="Stands in for a stat-logger family.",
        labelnames=["engine"],
    )
    engine_family.labels(engine="0").set(0)
    app = _metrics_app()
    assert "vllm:test_engine_family" in _families(_scrape(app))

    # `PrometheusStatLogger.__init__` calls `unregister_vllm_metrics()`, which
    # runs again whenever the stat loggers are rebuilt (elastic EP scale-up).
    unregister_vllm_metrics()

    families = _families(_scrape(app))
    assert "vllm:test_engine_family" not in families
    assert BUILD_INFO in families
