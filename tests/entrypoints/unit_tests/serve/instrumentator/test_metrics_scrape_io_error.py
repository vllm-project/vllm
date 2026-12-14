# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from http import HTTPStatus

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client.mmap_dict import MmapedDict

from vllm.entrypoints.serve.instrumentator.metrics import attach_router


@pytest.mark.parametrize("path", ["/metrics", "/metrics/"])
@pytest.mark.parametrize("failure", ["unreadable", "truncated"])
def test_multiprocess_scrape_reports_db_read_failure(
    tmp_path, monkeypatch, caplog, path, failure
):
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    db_path = tmp_path / "counter_123.db"
    db = MmapedDict(str(db_path))
    try:
        db.write_value('["test_counter", "test_counter_total", {}, "A counter"]', 2, 0)
    finally:
        db.close()

    app = FastAPI()
    attach_router(app)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    with TestClient(app, raise_server_exceptions=False) as client:
        good = client.get(path, follow_redirects=False)
        assert good.status_code == HTTPStatus.OK
        assert "test_counter_total 2.0" in good.text
        assert good.headers["content-type"].startswith("text/plain")

        if failure == "unreadable":
            db_path.unlink()
            db_path.mkdir()  # The real collector finds the .db but cannot read it.
        else:
            db_path.write_bytes(b"\0")

        bad = client.get(path, follow_redirects=False)
        assert bad.status_code == HTTPStatus.SERVICE_UNAVAILABLE
        assert "PROMETHEUS_MULTIPROC_DIR" in bad.text
        assert str(db_path) not in bad.text
        assert client.get("/health").json() == {"status": "ok"}

    assert "Prometheus metrics scrape failed" in caplog.text
    error_name = "IsADirectoryError" if failure == "unreadable" else "struct.error"
    assert error_name in caplog.text


def test_single_process_scrape_preserves_unexpected_collector_errors(monkeypatch):
    from prometheus_client import REGISTRY

    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)

    class FailingCollector:
        def describe(self):
            return []

        def collect(self):
            raise OSError("unrelated collector failure")

    app = FastAPI()
    attach_router(app)
    collector = FailingCollector()
    REGISTRY.register(collector)
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            assert (
                client.get("/metrics").status_code == HTTPStatus.INTERNAL_SERVER_ERROR
            )
    finally:
        REGISTRY.unregister(collector)
