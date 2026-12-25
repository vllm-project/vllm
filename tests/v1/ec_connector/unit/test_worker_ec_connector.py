# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the GPU model runner's EC connector wrapper."""

import threading
import time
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


def test_async_worker_reuses_background_reads_and_waits_for_copy_completion():
    """A non-Mooncake backend reuses submission, publication and draining."""
    entered, finish, copied = threading.Event(), threading.Event(), threading.Event()
    caller = threading.get_ident()
    reads, copies, drains = [], [], []
    value = torch.arange(4).reshape(2, 2)

    class MemoryLoader(ECAsyncLoadWorker[str, torch.Tensor]):
        def read(self, spec):
            reads.append((spec, threading.get_ident()))
            entered.set()
            assert finish.wait(5)
            return spec != "missing"

        def start_copy(self, spec, device):
            assert threading.get_ident() == caller
            copies.append(spec)
            return value.clone().to(device)

        def copy_completed(self, copy, *, wait=False):
            if wait:
                drains.append(copy)
                assert copied.wait(5)
            return copied.is_set()

        def get_output(self, spec, copy):
            return spec, copy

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
            read_results, copy_done = loader.progress(cache, "cpu", on_loaded)
            results.update(read_results)
            completed.update(copy_done)
        return results, completed

    try:
        loader.submit("0", "a", "cpu")
        assert entered.wait(5)
        loader.submit("0", "a", "cpu")
        assert loader.progress(cache, "cpu", on_loaded) == ({}, set())
        loader.submit("1", "missing", "cpu")
        finish.set()
        results, completed = progress_until(
            lambda results, _: "0" in results and "1" in results and len(copies) == 1
        )
        assert results == {"0": True, "1": False} and not completed
        assert copies == ["a"] and not cache and not published
        assert sorted(spec for spec, _ in reads) == ["a", "missing"]
        assert all(thread != caller for _, thread in reads)

        copied.set()
        assert loader.progress(cache, "cpu", on_loaded) == ({}, {"0"})
        assert torch.equal(cache["a"], value) and published == ["a"]
        assert loader.progress(cache, "cpu", on_loaded) == ({}, set())

        copied.clear()
        loader.submit("2", "b", "cpu")
        progress_until(lambda results, _: "2" in results and len(copies) == 2)
        assert copies == ["a", "b"] and "b" not in cache
        copied.set()
        loader.reset()
        assert len(drains) == 1 and torch.equal(drains[0], value)
        assert loader.progress(cache, "cpu", on_loaded) == ({}, set())
        assert "b" not in cache and published == ["a"]
    finally:
        finish.set()
        copied.set()
        loader.shutdown()
    with pytest.raises(RuntimeError, match="closed"):
        loader.submit("3", "c", "cpu")
