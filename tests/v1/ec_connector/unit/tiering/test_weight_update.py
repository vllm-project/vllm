# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import Mock, call

import pytest

from vllm.distributed.weight_transfer.state import WeightVersionState
from vllm.v1.engine.core import EngineCore

pytestmark = pytest.mark.cpu_test


@pytest.fixture
def core():
    engine = object.__new__(EngineCore)
    engine.scheduler = Mock()
    engine.scheduler.get_request_counts.return_value = (0, 0)
    engine.deferred_step = None
    engine.batch_queue = None
    engine._weight_version = WeightVersionState(current="old")
    events = Mock()
    engine.scheduler.get_ec_connector.return_value.select_weight_version = events.select
    engine.reset_encoder_cache = events.reset
    engine.model_executor = Mock()
    engine.model_executor.collective_rpc = events.rpc
    return engine, events


def test_finish_validates_before_worker_commit(core):
    engine, events = core
    with pytest.raises(ValueError, match="non-empty"):
        engine.finish_weight_update(" ")
    engine.scheduler.get_request_counts.return_value = (0, 1)
    with pytest.raises(RuntimeError, match="requires all requests"):
        engine.finish_weight_update("new")
    assert not events.mock_calls
    assert engine.get_weight_version() == "old"


def test_finish_selects_only_after_worker_success(core):
    engine, events = core
    events.rpc.side_effect = RuntimeError("worker failed")
    with pytest.raises(RuntimeError, match="worker failed"):
        engine.finish_weight_update("new")
    assert events.mock_calls == [
        call.reset(),
        call.rpc("finish_weight_update", None, (), None),
    ]
    assert engine.get_weight_version() == "old"

    events.reset_mock()
    events.rpc.side_effect = None
    engine.finish_weight_update("new")
    assert engine.get_weight_version() == "old"
    events.select.assert_not_called()
    engine.set_weight_version("new", from_finish=True)
    assert events.mock_calls == [
        call.reset(),
        call.rpc("finish_weight_update", None, (), None),
        call.select("new"),
    ]
    assert engine.get_weight_version() == "new"


def test_unversioned_finish_keeps_cache_private(core):
    engine, events = core
    engine.finish_weight_update(None)
    assert events.mock_calls == [
        call.reset(),
        call.rpc("finish_weight_update", None, (), None),
    ]
    assert engine.get_weight_version() == "old"


def test_finish_without_versioned_cache(core):
    engine, events = core
    engine.scheduler.get_ec_connector.return_value = None
    engine.finish_weight_update("new")
    assert engine.get_weight_version() == "old"
    events.select.assert_not_called()
    engine.set_weight_version("new", from_finish=True)
    assert events.mock_calls == [call.rpc("finish_weight_update", None, (), None)]
    assert engine.get_weight_version() == "new"


@pytest.mark.parametrize("method", ["start_weight_update", "finish_weight_update"])
def test_direct_worker_rpc_isolates_cache(core, method):
    engine, events = core
    engine.collective_rpc(method)
    assert events.mock_calls == [call.reset(), call.rpc(method, None, (), None)]


@pytest.mark.parametrize("version", [None, "new"])
@pytest.mark.parametrize("local_only", [True, False])
def test_frozen_encoder_survives_llm_update(core, version, local_only):
    engine, events = core
    engine._frozen_encoder = True
    engine._kv_cache_reclaimable = False
    if local_only:
        engine.scheduler.get_ec_connector.return_value = None
    engine.collective_rpc("start_weight_update")
    engine.scheduler.reset_prefix_cache.assert_called_once_with(False, True)
    engine.finish_weight_update(version)
    if version is not None:
        engine.set_weight_version(version, from_finish=True)
    assert engine.get_weight_version() == (version or "old")
    engine.set_weight_version("metadata")
    assert engine.get_weight_version() == "metadata"
    events.select.assert_not_called()
    events.reset.assert_not_called()


def test_frozen_encoder_requires_idle_engine_and_kv_reset(core):
    engine, events = core
    engine._frozen_encoder = True
    engine._kv_cache_reclaimable = False
    engine.scheduler.get_request_counts.return_value = (1, 0)
    with pytest.raises(RuntimeError, match="requires all requests"):
        engine.collective_rpc("start_weight_update")
    engine.scheduler.get_request_counts.return_value = (0, 0)
    engine.scheduler.reset_prefix_cache.return_value = False
    with pytest.raises(RuntimeError, match="KV cache"):
        engine.collective_rpc("start_weight_update")
    events.rpc.assert_not_called()
