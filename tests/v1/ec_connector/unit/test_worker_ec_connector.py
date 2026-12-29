# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the GPU model runner's EC connector wrapper."""

import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.distributed.ec_transfer.ec_connector.async_loading import ECAsyncLoadWorker
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorBase,
    ECConnectorMetadata,
)
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT
from vllm.v1.worker.gpu.ec_connector import NO_OP_EC_CONNECTOR, ActiveECConnector

pytestmark = pytest.mark.cpu_test

WORKER_META = object()
CONNECTOR_STATS = object()


def _scheduler_output() -> SimpleNamespace:
    return SimpleNamespace(
        ec_connector_metadata=ECConnectorMetadata(), finished_req_ids=frozenset()
    )


def _connector(
    encoder_cache: dict | None = None,
    is_producer: bool = True,
    is_consumer: bool = False,
) -> tuple[ActiveECConnector, MagicMock]:
    fake = MagicMock(spec=ECConnectorBase)
    fake.is_producer = is_producer
    fake.is_consumer = is_consumer
    fake.get_finished.return_value = (None, None)
    fake.build_connector_worker_meta.return_value = WORKER_META
    fake.get_ec_connector_stats.return_value = CONNECTOR_STATS
    with patch("vllm.v1.worker.gpu.ec_connector.get_ec_transfer", return_value=fake):
        return ActiveECConnector(SimpleNamespace(), encoder_cache or {}), fake


@pytest.mark.parametrize(
    ("is_producer", "is_consumer"), [(True, False), (True, True), (False, True)]
)
def test_saves_newly_added_caches_for_every_producer(is_producer, is_consumer):
    """An ec_both node is also a producer: it must offload what it just computed."""
    encoder_cache = {"mm_old": None}
    connector, fake = _connector(encoder_cache, is_producer, is_consumer)

    with connector.maybe_get_output(_scheduler_output()):
        encoder_cache["mm_new"] = None

    saved = [call.kwargs["mm_hash"] for call in fake.save_caches.call_args_list]
    assert saved == (["mm_new"] if is_producer else [])
    assert fake.start_save_caches.called == is_producer
    if is_producer:
        assert fake.start_save_caches.call_args.kwargs["encoder_cache"] is encoder_cache
    assert fake.start_load_caches.called == is_consumer


def test_worker_meta_is_reported_on_context_exit():
    """Reported in the finally block, so is_empty() sees it only after the exit."""
    connector, fake = _connector()

    with connector.maybe_get_output(_scheduler_output()) as output:
        assert output is not None
        assert output.ec_connector_worker_meta is None

    assert output.ec_connector_worker_meta is WORKER_META
    assert fake.clear_connector_metadata.called


def test_connector_stats_are_reported_on_context_exit():
    """Reported in the finally block, alongside the worker meta."""
    connector, fake = _connector()

    with connector.maybe_get_output(_scheduler_output()) as output:
        assert output is not None
        assert output.ec_connector_stats is None

    assert output.ec_connector_stats is CONNECTOR_STATS


def test_no_forward_reports_without_running_the_model():
    connector, _ = _connector()

    output = connector.no_forward(_scheduler_output())

    assert output.ec_connector_output is not None
    assert output.ec_connector_output.ec_connector_worker_meta is WORKER_META

    empty = NO_OP_EC_CONNECTOR.no_forward(_scheduler_output())
    assert empty is EMPTY_MODEL_RUNNER_OUTPUT


@pytest.mark.parametrize("direct", [True, False], ids=["direct", "staged"])
def test_async_worker_publishes_only_final_outputs(direct):
    """Direct writes and staged copies share async execution and safe publication."""
    entered, finish, copied = threading.Event(), threading.Event(), threading.Event()
    caller = threading.get_ident()
    reads, copies, drains, polled = [], [], [], set()
    targets = {}
    value = torch.arange(4).reshape(2, 2)

    @dataclass
    class MemoryLoad:
        spec: str
        device: torch.device | str
        source: torch.Tensor | None = None
        output: torch.Tensor | None = None

    class MemoryLoader(ECAsyncLoadWorker):
        def prepare_load(self, spec, device):
            if spec == "rejected":
                return None
            task = MemoryLoad(spec, device)
            if direct:
                task.output = targets[spec] = torch.empty_like(value, device=device)
            return task

        def load(self, load, device):
            reads.append((load.spec, threading.get_ident()))
            entered.set()
            assert finish.wait(5)
            if load.spec == "missing":
                return False
            if direct:
                load.output.copy_(value)
            else:
                load.source = value.clone()
            return True

        def poll_load(self, load, result):
            assert threading.get_ident() == caller
            if load.output is None:
                copies.append(load.spec)
                load.output = targets[load.spec] = load.source.to(
                    load.device, copy=True
                )
            polled.add(load.spec)
            if not copied.is_set():
                return None
            if load.spec == "late-failure":
                return False
            return load.spec, load.output

        def drain_load(self, load, result):
            if load.output is not None:
                drains.append(load.output)
                assert copied.wait(5)

    loader = MemoryLoader()
    cache, published = {}, []

    def on_loaded(tensor, identifier):
        assert threading.get_ident() == caller
        published.append(identifier)
        assert torch.equal(tensor, value)

    def progress_until(condition):
        deadline = time.monotonic() + 5
        results, completed = {}, set()
        while not condition(results, completed):
            assert time.monotonic() < deadline
            read_results, copy_done = loader.progress(cache, on_loaded)
            results.update(read_results)
            completed.update(copy_done)
        return results, completed

    try:
        loader.submit("0", "a", "cpu")
        assert entered.wait(5)
        loader.submit("0", "a", "cpu")
        assert loader.progress(cache, on_loaded) == ({}, set())
        loader.submit("1", "missing", "cpu")
        loader.submit("rejected", "rejected", "cpu")
        finish.set()
        results, completed = progress_until(
            lambda results, _: (
                "1" in results and "rejected" in results and "a" in polled
            )
        )
        assert results == {"1": False, "rejected": False} and not completed
        assert copies == ([] if direct else ["a"]) and not cache and not published
        assert sorted(spec for spec, _ in reads) == ["a", "missing"]
        assert all(thread != caller for _, thread in reads)

        copied.set()
        assert loader.progress(cache, on_loaded) == ({}, {"0"})
        assert cache["a"] is targets["a"]
        assert torch.equal(cache["a"], value) and published == ["a"]
        assert loader.progress(cache, on_loaded) == ({}, set())

        loader.submit("failed", "late-failure", "cpu")
        assert progress_until(lambda results, _: "failed" in results) == (
            {"failed": False},
            set(),
        )
        assert set(cache) == {"a"} and published == ["a"]

        copied.clear()
        loader.submit("2", "b", "cpu")
        assert progress_until(lambda *_: "b" in polled) == ({}, set())
        assert copies == ([] if direct else ["a", "late-failure", "b"])
        assert "b" not in cache
        copied.set()
        loader.reset()
        assert len(drains) == 1 and torch.equal(drains[0], value)
        assert loader.progress(cache, on_loaded) == ({}, set())
        assert "b" not in cache and published == ["a"]
    finally:
        finish.set()
        copied.set()
        loader.shutdown()
    with pytest.raises(RuntimeError, match="closed"):
        loader.submit("3", "c", "cpu")
