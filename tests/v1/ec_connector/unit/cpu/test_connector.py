# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from unittest.mock import MagicMock

from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
from vllm.distributed.ec_transfer.ec_connector.cpu.connector import ECCPUConnector
from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory


def _cfg():
    ec = MagicMock()
    ec.is_ec_producer = True
    ec.is_ec_consumer = True
    cfg = MagicMock()
    cfg.ec_transfer_config = ec
    return cfg


def test_scheduler_role_builds_only_scheduler(monkeypatch):
    fake_sched = MagicMock()
    monkeypatch.setattr(ECCPUConnector, "_make_scheduler", lambda self, cfg: fake_sched)
    c = ECCPUConnector(_cfg(), ECConnectorRole.SCHEDULER)
    assert c.connector_scheduler is fake_sched
    assert c.connector_worker is None
    c.has_cache_item("x")
    fake_sched.has_cache_item.assert_called_once_with("x")


def test_worker_role_builds_only_worker(monkeypatch):
    fake_worker = MagicMock()
    monkeypatch.setattr(ECCPUConnector, "_make_worker", lambda self, cfg: fake_worker)
    c = ECCPUConnector(_cfg(), ECConnectorRole.WORKER)
    assert c.connector_worker is fake_worker
    assert c.connector_scheduler is None


def test_factory_registered():
    cls = ECConnectorFactory._registry["ECCPUConnector"]()
    assert cls is ECCPUConnector


def test_get_ec_connector_stats_forwards_to_worker(monkeypatch):
    fake_worker = MagicMock()
    fake_worker.get_ec_connector_stats.return_value = "stats"
    monkeypatch.setattr(ECCPUConnector, "_make_worker", lambda self, cfg: fake_worker)
    c = ECCPUConnector(_cfg(), ECConnectorRole.WORKER)

    assert c.get_ec_connector_stats() == "stats"


def test_get_ec_connector_stats_forwards_to_scheduler(monkeypatch):
    fake_sched = MagicMock()
    monkeypatch.setattr(ECCPUConnector, "_make_scheduler", lambda self, cfg: fake_sched)
    c = ECCPUConnector(_cfg(), ECConnectorRole.SCHEDULER)

    assert c.get_ec_connector_stats() is fake_sched.get_ec_connector_stats.return_value


def test_build_ec_connector_stats_returns_container():
    from vllm.distributed.ec_transfer.ec_connector.cpu.metrics import (
        ECCPUConnectorStats,
    )

    stats = ECCPUConnector.build_ec_connector_stats()

    assert isinstance(stats, ECCPUConnectorStats)
    assert stats.is_empty()


def test_build_prom_metrics_returns_prom_container():
    from unittest.mock import Mock

    from prometheus_client import Counter, Gauge, Histogram

    from vllm.distributed.ec_transfer.ec_connector.cpu.metrics import (
        ECCPUConnectorProm,
    )

    prom = ECCPUConnector.build_prom_metrics(
        vllm_config=Mock(),
        metric_types={Gauge: Mock, Counter: Mock, Histogram: Mock},
        labelnames=["model_name", "engine"],
        per_engine_labelvalues={0: ["model", "0"]},
    )

    assert isinstance(prom, ECCPUConnectorProm)


def test_request_finished_forwards_to_scheduler(monkeypatch):
    from unittest.mock import MagicMock

    import vllm.distributed.ec_transfer.ec_connector.cpu.connector as conn_mod  # noqa: F401
    from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
    from vllm.distributed.ec_transfer.ec_connector.cpu.connector import ECCPUConnector

    fake_sched = MagicMock()
    fake_sched.request_finished.return_value = (False, {"h1": {"peer_port": 1}})
    monkeypatch.setattr(ECCPUConnector, "_make_scheduler", lambda self, cfg: fake_sched)
    c = ECCPUConnector(_cfg(), ECConnectorRole.SCHEDULER)
    req = MagicMock()
    assert c.request_finished(req) == (False, {"h1": {"peer_port": 1}})
    fake_sched.request_finished.assert_called_once_with(req)


def test_set_collect_stats_forwards_to_scheduler_and_worker(monkeypatch):
    fake_sched = MagicMock()
    monkeypatch.setattr(ECCPUConnector, "_make_scheduler", lambda self, cfg: fake_sched)
    sched_conn = ECCPUConnector(_cfg(), ECConnectorRole.SCHEDULER)
    sched_conn.set_collect_stats(False)
    fake_sched.set_collect_stats.assert_called_once_with(False)

    fake_worker = MagicMock()
    monkeypatch.setattr(ECCPUConnector, "_make_worker", lambda self, cfg: fake_worker)
    worker_conn = ECCPUConnector(_cfg(), ECConnectorRole.WORKER)
    worker_conn.set_collect_stats(False)
    fake_worker.set_collect_stats.assert_called_once_with(False)


def test_bind_connector_metadata_propagates_collect_stats_to_worker(monkeypatch):
    from vllm.distributed.ec_transfer.ec_connector.cpu.metadata import (
        ECCPUConnectorMetadata,
    )

    fake_worker = MagicMock()
    monkeypatch.setattr(ECCPUConnector, "_make_worker", lambda self, cfg: fake_worker)
    worker_conn = ECCPUConnector(_cfg(), ECConnectorRole.WORKER)

    worker_conn.bind_connector_metadata(ECCPUConnectorMetadata(collect_stats=False))
    fake_worker.set_collect_stats.assert_called_once_with(False)

    worker_conn.bind_connector_metadata(ECCPUConnectorMetadata(collect_stats=True))
    assert fake_worker.set_collect_stats.call_args_list[-1].args == (True,)
