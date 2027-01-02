# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for GPUWorker weight-transfer pass-through behavior.

The worker no longer contains transport, layerwise, or sparse logic: it only
delegates to the configured weight transfer engine and tracks whether an update
session is active. These tests verify that delegation and the session guard.
"""

import threading
from contextlib import ExitStack

import pytest
import torch
import torch.nn as nn

from vllm.config import ParallelConfig, VllmConfig, get_current_vllm_config
from vllm.entrypoints.rl.offline import RLOfflineMixin
from vllm.lora.layers import BaseLayerWithLoRA
from vllm.model_executor.model_loader.reload import start_reload
from vllm.model_executor.model_loader.reload.inplace import get_parameter_for_reload
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu_worker import Worker


class _RecordingEngine:
    """Minimal stand-in for a weight transfer engine."""

    def __init__(
        self,
        raise_on_update: bool = False,
        raise_on_start: bool = False,
        raise_on_finish: bool = False,
        raise_on_abort: bool = False,
    ):
        self.raise_on_update = raise_on_update
        self.raise_on_start = raise_on_start
        self.raise_on_finish = raise_on_finish
        self.raise_on_abort = raise_on_abort
        self.started = False
        self.start_count = 0
        self.finished = False
        self.closed = False
        self.reset_count = 0
        self.abort_count = 0
        self.calls: list[str] = []
        self.supports_draft_weight_update = False
        self.update_calls: list[dict] = []
        self.seen_configs: list[VllmConfig] = []

    def _record_config(self) -> None:
        self.seen_configs.append(get_current_vllm_config())

    def start_weight_update(self) -> None:
        self._record_config()
        self.calls.append("start")
        if self.raise_on_start:
            raise ValueError("boom")
        self.started = True
        self.start_count += 1

    def update_weights(self, update_info: dict) -> None:
        self._record_config()
        self.calls.append("update")
        self.update_calls.append(update_info)
        if self.raise_on_update:
            raise ValueError("boom")

    def finish_weight_update(self) -> None:
        self._record_config()
        self.calls.append("finish")
        if self.raise_on_finish:
            raise ValueError("boom")
        self.finished = True

    def abort_weight_update(self) -> None:
        self.calls.append("abort")
        self.abort_count += 1
        if self.raise_on_abort:
            raise RuntimeError("abort failed")

    def reset_weight_update_target(self) -> None:
        self.calls.append("reset")
        self.reset_count += 1

    def shutdown(self) -> None:
        self.closed = True


class _RecordingModelRunner:
    def __init__(self) -> None:
        self.seen_config: VllmConfig | None = None
        self.target_hook_calls = 0

    def reload_weights(self, *args) -> None:
        self.seen_config = get_current_vllm_config()

    def get_model(self) -> nn.Module:
        return nn.Module()

    def on_target_weights_replaced(self) -> None:
        self.target_hook_calls += 1

    def get_draft_model(self) -> nn.Module | None:
        return None


def _make_worker(engine: _RecordingEngine | None) -> Worker:
    worker = object.__new__(Worker)
    worker.vllm_config = VllmConfig()
    worker.weight_transfer_engine = engine
    worker._weight_update_active = False
    worker._weight_update_states = {}
    worker._weight_update_is_draft = False
    worker._kv_cache_reclaimable = False
    worker._weight_update_kv_cache_loan = ExitStack()
    worker._asleep_tags = set()
    worker.model_runner = _RecordingModelRunner()
    worker.device = torch.device("cpu")
    worker._staging_executor = None
    worker._staging_future = None
    return worker


class _StagingEngine(_RecordingEngine):
    supports_staging = True

    def __init__(self):
        super().__init__()
        self.release = threading.Event()
        self.staged: list[dict] = []

    def parse_update_info(self, update_info: dict) -> dict:
        return update_info

    def stage_weights(self, update_info: dict) -> None:
        assert self.release.wait(10)
        if update_info.get("fail"):
            raise ValueError("stage failed")
        if update_info.get("touch_live_model"):
            start_reload(nn.Module())
        self.staged.append(update_info)


def test_start_waits_for_staging_and_drops_a_failed_stage():
    engine = _StagingEngine()
    worker = _make_worker(engine)

    worker.stage_weights({"v": 1})
    assert worker.staging_status() == (False, None)
    engine.release.set()
    worker.start_weight_update()
    assert engine.staged == [{"v": 1}]
    worker.finish_weight_update()

    worker.stage_weights({"fail": True})
    assert (future := worker._staging_future) is not None
    future.exception(timeout=10)
    assert "stage failed" in str(worker.staging_status()[1])
    # Never raised at start: ranks whose stage succeeded would be left mid-update.
    worker.start_weight_update()
    assert worker._weight_update_active


def test_start_raises_a_failed_stage_before_any_worker_starts():
    calls = []

    class _Engine:
        def collective_rpc(self, method, kwargs=None):
            calls.append(method)
            return [(True, None), (True, "ValueError('stage failed')")]

    llm = RLOfflineMixin.__new__(RLOfflineMixin)
    llm.llm_engine = _Engine()
    with pytest.raises(RuntimeError, match="stage failed"):
        llm.start_weight_update()
    # Raising inside the collective start would leave the other ranks mid-update.
    assert calls == ["staging_status"]


def test_staging_rejected_inside_update_and_on_live_model():
    engine = _StagingEngine()
    engine.release.set()
    worker = _make_worker(engine)

    worker.start_weight_update()
    with pytest.raises(RuntimeError, match="during a weight update"):
        worker.stage_weights({"v": 1})
    worker.finish_weight_update()

    worker.stage_weights({"touch_live_model": True})
    assert (future := worker._staging_future) is not None
    future.exception(timeout=10)
    assert "cannot run in stage_weights" in str(worker.staging_status()[1])


def test_reload_weights_sets_current_config():
    worker = _make_worker(None)
    model_runner = _RecordingModelRunner()
    worker.model_runner = model_runner

    Worker.reload_weights(worker)

    assert model_runner.seen_config is worker.vllm_config


@pytest.mark.parametrize(
    "enabled,active", [(True, False), (True, True), (False, False)]
)
def test_shutdown_weight_transfer_engine_preserves_inference(enabled, active):
    engine = _RecordingEngine() if enabled else None
    worker = _make_worker(engine)
    worker._weight_update_active = active
    model_runner = worker.model_runner
    if active:
        with pytest.raises(RuntimeError, match="during a weight update"):
            worker.shutdown_weight_transfer_engine()
    else:
        worker.shutdown_weight_transfer_engine()
    if engine is not None:
        assert engine.closed is not active
    assert worker.weight_transfer_engine is engine
    assert worker.model_runner is model_runner


def test_reload_parameter_lookup_preserves_lora_module_names():
    base_layer = nn.Module()
    qweight = nn.Parameter(torch.ones(1))
    base_layer.register_parameter("qweight", qweight)
    wrapper = BaseLayerWithLoRA()
    wrapper.base_layer = base_layer
    model = nn.Module()
    model.proj = wrapper

    named_parameters = dict(model.named_parameters())
    assert set(named_parameters) == {"proj.base_layer.qweight"}
    assert named_parameters["proj.base_layer.qweight"] is qweight
    assert model.get_parameter("proj.base_layer.qweight") is qweight
    assert get_parameter_for_reload(model, "proj.qweight") is qweight


def test_start_update_finish_delegates_to_engine():
    engine = _RecordingEngine()
    worker = _make_worker(engine)

    Worker.start_weight_update(worker)
    assert engine.started is True
    assert worker._weight_update_active is True

    Worker.update_weights(worker, {"names": ["w"]})
    assert engine.update_calls == [{"names": ["w"]}]
    assert worker._weight_update_active is True

    Worker.finish_weight_update(worker)
    assert engine.finished is True
    assert engine.reset_count == 1
    assert worker._weight_update_active is False
    assert not Worker.has_incomplete_weight_update(worker)
    assert engine.seen_configs == [worker.vllm_config] * 3
    assert worker.model_runner.target_hook_calls == 1


@pytest.mark.parametrize(
    ("rank", "expected"),
    [(1, {"names": ["rank-1"]}), (2, {"names": []})],
)
def test_rank_local_update_selects_worker_payload(rank, expected):
    engine = _RecordingEngine()
    worker = _make_worker(engine)
    worker.rank = rank
    Worker.start_weight_update(worker)

    Worker.update_weights(
        worker, [{"names": ["rank-0"]}, {"names": ["rank-1"]}, {"names": []}]
    )

    assert engine.update_calls == [expected]
    assert worker._weight_update_active is True


def test_rank_local_update_uses_data_parallel_index_after_reconfigure():
    engine = _RecordingEngine()
    worker = _make_worker(engine)
    worker.rank = 0
    parallel_config = ParallelConfig(
        data_parallel_size=4,
        data_parallel_rank=2,
    )
    assert parallel_config.data_parallel_rank == 2
    assert parallel_config.data_parallel_index == 2

    parallel_config.reconfigure_for_independent_dp_rank()
    assert parallel_config.data_parallel_rank == 0
    assert parallel_config.data_parallel_index == 2

    worker.vllm_config.parallel_config = parallel_config
    Worker.start_weight_update(worker)

    Worker.update_weights(
        worker,
        [
            {"names": ["dp-0"]},
            {"names": ["dp-1"]},
            {"names": ["dp-2"]},
            {"names": ["dp-3"]},
        ],
    )

    assert engine.update_calls == [{"names": ["dp-2"]}]
    assert worker._weight_update_active is True


def test_finish_draft_session_skips_the_target_hook(monkeypatch):
    engine = _RecordingEngine()
    engine.supports_draft_weight_update = True
    worker = _make_worker(engine)
    # Stub the bound method on a hand-built worker: retargeting needs a real model.
    monkeypatch.setattr(worker, "_set_draft_weight_update_target", lambda: None)

    Worker.start_draft_weight_update(worker)
    Worker.finish_weight_update(worker)

    assert isinstance(worker.model_runner, _RecordingModelRunner)
    assert worker.model_runner.target_hook_calls == 0


def test_refused_draft_start_keeps_weights_complete(monkeypatch):
    engine = _RecordingEngine()
    engine.supports_draft_weight_update = True
    worker = _make_worker(engine)

    def refuse() -> None:
        raise RuntimeError("no draft model")

    monkeypatch.setattr(worker, "_set_draft_weight_update_target", refuse)
    with pytest.raises(RuntimeError, match="no draft model"):
        Worker.start_draft_weight_update(worker)

    assert not Worker.has_incomplete_weight_update(worker)
    assert engine.abort_count == 0


def test_draft_update_keeps_failed_base_load_poisoned(monkeypatch):
    engine = _RecordingEngine(raise_on_update=True)
    engine.supports_draft_weight_update = True
    worker = _make_worker(engine)
    monkeypatch.setattr(worker, "_set_draft_weight_update_target", lambda: None)

    Worker.start_weight_update(worker)
    with pytest.raises(ValueError, match="boom"):
        Worker.update_weights(worker, {"names": ["w"]})
    Worker.start_draft_weight_update(worker)
    Worker.finish_weight_update(worker)

    assert Worker.has_incomplete_weight_update(worker)
    assert Worker.get_weight_update_state(worker) == "poisoned"


def test_failed_draft_finish_keeps_weights_incomplete(monkeypatch):
    engine = _RecordingEngine()
    engine.supports_draft_weight_update = True
    worker = _make_worker(engine)
    draft_model = nn.Linear(1, 1)
    monkeypatch.setattr(worker, "_set_draft_weight_update_target", lambda: None)
    monkeypatch.setattr(worker, "get_draft_model", lambda: draft_model)
    monkeypatch.setattr(gpu_worker, "share_source_lm_heads", lambda model: None)

    def fail_restore(model: nn.Module, refresh: bool = True) -> None:
        raise RuntimeError("out of memory")

    monkeypatch.setattr(gpu_worker, "restore_quantized_lm_heads", fail_restore)

    Worker.start_draft_weight_update(worker)
    with pytest.raises(RuntimeError, match="out of memory"):
        Worker.finish_weight_update(worker)

    assert Worker.has_incomplete_weight_update(worker)


@pytest.mark.parametrize("received_chunk", [False, True])
def test_start_while_active_restarts_the_update(received_chunk):
    engine = _RecordingEngine()
    worker = _make_worker(engine)
    Worker.start_weight_update(worker)
    if received_chunk:
        Worker.update_weights(worker, {"names": ["w"]})

    Worker.start_weight_update(worker)
    assert engine.start_count == 2
    assert engine.reset_count == 1
    assert worker._weight_update_active is True
    assert Worker.get_weight_update_state(worker) == "incomplete"

    Worker.update_weights(worker, {"names": ["w"]})
    Worker.finish_weight_update(worker)
    assert Worker.get_weight_update_state(worker) == "committed"


def test_draft_start_abandons_an_open_target_update(monkeypatch):
    engine = _RecordingEngine()
    engine.supports_draft_weight_update = True
    worker = _make_worker(engine)
    monkeypatch.setattr(worker, "_set_draft_weight_update_target", lambda: None)

    Worker.start_weight_update(worker)
    Worker.start_draft_weight_update(worker)
    assert engine.start_count == 2
    assert engine.calls == ["start", "abort", "reset", "start"]
    assert worker._weight_update_is_draft is True
    Worker.finish_weight_update(worker)
    assert Worker.get_weight_update_state(worker) == "poisoned"


def test_update_without_start_raises():
    worker = _make_worker(_RecordingEngine())
    with pytest.raises(RuntimeError, match="start_weight_update must be called"):
        Worker.update_weights(worker, {"names": ["w"]})


def test_finish_without_start_raises():
    worker = _make_worker(_RecordingEngine())
    with pytest.raises(RuntimeError, match="without a matching"):
        Worker.finish_weight_update(worker)


def test_update_resets_active_on_error():
    engine = _RecordingEngine(raise_on_update=True)
    worker = _make_worker(engine)
    Worker.start_weight_update(worker)

    with pytest.raises(ValueError, match="boom"):
        Worker.update_weights(worker, {"names": ["w"]})

    # A failed update ends the session so the next start is clean.
    assert engine.reset_count == 1
    assert worker._weight_update_active is False


def test_update_error_lets_engine_abort_before_target_reset():
    engine = _RecordingEngine(raise_on_update=True)
    worker = _make_worker(engine)
    Worker.start_weight_update(worker)

    with pytest.raises(ValueError, match="boom"):
        Worker.update_weights(worker, {"names": ["w"]})

    # The engine restores the model while it still points at the session's
    # target, then the target is reset and the session is gone.
    assert engine.calls == ["start", "update", "abort", "reset"]
    assert worker._weight_update_active is False
    with pytest.raises(RuntimeError, match="without a matching"):
        Worker.finish_weight_update(worker)


def test_failed_kv_loan_aborts_the_started_update(monkeypatch):
    engine = _RecordingEngine()
    worker = _make_worker(engine)

    def fail(*args, **kwargs):
        raise RuntimeError("cannot lend KV cache")

    monkeypatch.setattr(gpu_worker, "kv_cache_lent_for_weight_update", fail)
    with pytest.raises(RuntimeError, match="cannot lend KV cache"):
        worker.start_weight_update()

    assert engine.calls == ["start", "abort", "reset"]
    assert worker.get_weight_update_state() == "poisoned"


def test_failed_kv_return_still_resets_draft_target(monkeypatch):
    engine = _RecordingEngine()
    engine.supports_draft_weight_update = True
    worker = _make_worker(engine)
    monkeypatch.setattr(worker, "_set_draft_weight_update_target", lambda: None)
    worker.start_draft_weight_update()

    def fail():
        raise RuntimeError("cannot return KV cache")

    worker._weight_update_kv_cache_loan.callback(fail)
    with pytest.raises(RuntimeError, match="cannot return KV cache"):
        worker.finish_weight_update()
    assert engine.calls == ["start", "finish", "reset"]
    assert worker.get_weight_update_state() == "poisoned"


def test_start_error_lets_engine_abort():
    engine = _RecordingEngine(raise_on_start=True)
    worker = _make_worker(engine)

    with pytest.raises(ValueError, match="boom"):
        Worker.start_weight_update(worker)

    assert engine.calls == ["start", "abort", "reset"]
    assert worker._weight_update_active is False
    assert worker.get_weight_update_state() == "poisoned"


def test_finish_error_lets_engine_abort_and_drops_session():
    engine = _RecordingEngine(raise_on_finish=True)
    worker = _make_worker(engine)
    Worker.start_weight_update(worker)
    Worker.update_weights(worker, {"names": ["w"]})

    with pytest.raises(ValueError, match="boom"):
        Worker.finish_weight_update(worker)

    assert engine.calls == ["start", "update", "finish", "abort", "reset"]
    assert worker._weight_update_active is False
    assert isinstance(worker.model_runner, _RecordingModelRunner)
    assert worker.model_runner.target_hook_calls == 0
    Worker.start_weight_update(worker)


def test_abort_error_does_not_hide_the_update_error():
    engine = _RecordingEngine(raise_on_update=True, raise_on_abort=True)
    worker = _make_worker(engine)
    Worker.start_weight_update(worker)

    with pytest.raises(ValueError, match="boom"):
        Worker.update_weights(worker, {"names": ["w"]})

    # The target is still reset and the session still ends.
    assert engine.calls == ["start", "update", "abort", "reset"]
    assert worker._weight_update_active is False


def test_successful_session_never_aborts():
    engine = _RecordingEngine()
    worker = _make_worker(engine)
    Worker.start_weight_update(worker)
    Worker.update_weights(worker, {"names": ["w"]})
    Worker.finish_weight_update(worker)

    assert engine.calls == ["start", "update", "finish", "reset"]
    assert engine.abort_count == 0


def test_missing_engine_raises():
    worker = _make_worker(None)
    with pytest.raises(RuntimeError, match="Weight transfer not configured"):
        Worker.start_weight_update(worker)


def test_start_update_rejected_while_weights_asleep():
    engine = _RecordingEngine()
    worker = _make_worker(engine)
    worker._asleep_tags = {"weights", "kv_cache"}
    with pytest.raises(RuntimeError, match="asleep"):
        Worker.start_weight_update(worker)
    assert engine.started is False
    assert worker._weight_update_active is False
    assert worker.get_weight_update_state() == "committed"


def test_update_rejected_while_weights_asleep_resets_session():
    engine = _RecordingEngine()
    worker = _make_worker(engine)
    Worker.start_weight_update(worker)
    # The engine went to sleep between start and the first chunk.
    worker._asleep_tags = {"weights", "kv_cache"}
    with pytest.raises(RuntimeError, match="asleep"):
        Worker.update_weights(worker, {"names": ["w"]})
    assert engine.update_calls == []
    assert worker._weight_update_active is False
    assert worker.get_weight_update_state() == "poisoned"
    assert engine.reset_count == 1


def test_update_allowed_once_weights_are_resident_again():
    engine = _RecordingEngine()
    worker = _make_worker(engine)
    worker._asleep_tags = {"kv_cache"}  # weights woken, KV cache still asleep
    Worker.start_weight_update(worker)
    Worker.update_weights(worker, {"names": ["w"]})
    Worker.finish_weight_update(worker)
    assert engine.update_calls == [{"names": ["w"]}]
    assert engine.finished is True


def test_finish_rejected_while_weights_asleep_resets_session():
    engine = _RecordingEngine()
    worker = _make_worker(engine)
    Worker.start_weight_update(worker)
    Worker.update_weights(worker, {"names": ["w"]})
    # The engine went to sleep after the last chunk and before finish.
    worker._asleep_tags = {"weights", "kv_cache"}
    with pytest.raises(RuntimeError, match="asleep"):
        Worker.finish_weight_update(worker)
    assert engine.finished is False
    assert worker._weight_update_active is False
    assert worker.get_weight_update_state() == "poisoned"
    assert engine.reset_count == 1


@pytest.mark.parametrize("finish", [False, True])
def test_sleep_takes_over_borrowed_kv_cache(monkeypatch, finish):
    from unittest.mock import Mock

    from vllm.v1.worker import extensible_kv_cache

    worker = _make_worker(_RecordingEngine())
    # A borrowed cache has already lifted its cap in release_physical().
    cache = Mock(torch_memory_limit=None)
    monkeypatch.setattr(
        worker.model_runner, "extensible_kv_cache", cache, raising=False
    )
    monkeypatch.setattr(
        extensible_kv_cache, "_release_for_weight_update", lambda *a, **k: True
    )
    monkeypatch.setattr("torch.accelerator.empty_cache", lambda: None)
    monkeypatch.setattr(Worker, "synchronize_device", lambda self: None)
    worker._sleep_mode_backend = Mock()
    worker.start_weight_update()
    worker.vllm_config.model_config = Mock(enable_nccl_comm_suspend=False)
    monkeypatch.setattr("torch.accelerator.synchronize", lambda: None)
    monkeypatch.setattr("torch.accelerator.get_memory_info", lambda: (0, 0))
    worker.sleep()
    with pytest.raises(RuntimeError, match="asleep"):
        if finish:
            worker.finish_weight_update()
        else:
            worker.update_weights({"names": ["w"]})

    cache.set_torch_memory_limit.assert_not_called()
    worker.wake_up(tags=["weights"])
    cache.recommit.assert_not_called()
    worker.wake_up(tags=["kv_cache"])
    cache.recommit.assert_called_once_with()


def test_reload_weights_rejected_while_weights_asleep():
    worker = _make_worker(None)
    worker._asleep_tags = {"weights"}
    with pytest.raises(RuntimeError, match="asleep"):
        Worker.reload_weights(worker)
    assert isinstance(worker.model_runner, _RecordingModelRunner)
    assert worker.model_runner.seen_config is None


def test_worker_tracks_asleep_tags_across_sleep_and_partial_wake(monkeypatch):
    """Weight updates stay refused until the "weights" tag itself is woken."""
    from types import SimpleNamespace

    class _Backend:
        def suspend(self, discardable=()) -> None:
            pass

        def resume(self, tags: list[str] | None = None) -> None:
            pass

        def discard(self, tags: tuple[str, ...]) -> None:
            pass

    worker = _make_worker(_RecordingEngine())
    worker._sleep_mode_backend = _Backend()
    worker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(enable_nccl_comm_suspend=False)
    )
    monkeypatch.setattr("torch.accelerator.synchronize", lambda: None)
    monkeypatch.setattr("torch.accelerator.get_memory_info", lambda: (0, 0))
    monkeypatch.setattr(Worker, "synchronize_device", lambda self: None)

    worker._require_resident_weights("update weights")  # awake: allowed

    worker.sleep(level=1)
    assert worker._asleep_tags == {"weights", "kv_cache"}
    with pytest.raises(RuntimeError, match="asleep"):
        worker._require_resident_weights("update weights")

    worker.wake_up(tags=["kv_cache"])
    assert worker._asleep_tags == {"weights"}
    with pytest.raises(RuntimeError, match="asleep"):
        worker._require_resident_weights("update weights")

    worker.wake_up(tags=["weights"])
    assert worker._asleep_tags == set()
    worker._require_resident_weights("update weights")

    worker.sleep(level=1)
    worker.wake_up()
    assert worker._asleep_tags == set()

    worker.discard(("kv_cache",))
    assert worker._asleep_tags == {"kv_cache"}
    worker._require_resident_weights("update weights")  # only the KV cache is gone


def test_weight_update_state_follows_the_session():
    worker = _make_worker(_RecordingEngine())
    assert Worker.get_weight_update_state(worker) == "committed"

    Worker.start_weight_update(worker)
    Worker.update_weights(worker, {"names": ["w"]})
    assert Worker.get_weight_update_state(worker) == "incomplete"

    Worker.finish_weight_update(worker)
    assert Worker.get_weight_update_state(worker) == "committed"


@pytest.mark.parametrize("fail_on", ["update", "finish"])
def test_failed_update_poisons_the_worker_until_an_update_finishes(fail_on):
    engine = _RecordingEngine(
        raise_on_update=fail_on == "update", raise_on_finish=fail_on == "finish"
    )
    worker = _make_worker(engine)
    Worker.start_weight_update(worker)
    with pytest.raises(ValueError, match="boom"):
        Worker.update_weights(worker, {"names": ["w"]})
        Worker.finish_weight_update(worker)

    assert worker._weight_update_active is False
    assert Worker.get_weight_update_state(worker) == "poisoned"

    engine.raise_on_update = engine.raise_on_finish = False
    Worker.start_weight_update(worker)
    assert Worker.get_weight_update_state(worker) == "incomplete"
    Worker.update_weights(worker, {"names": ["w"]})
    Worker.finish_weight_update(worker)
    assert Worker.get_weight_update_state(worker) == "committed"


def test_failed_target_refresh_poisons_the_worker(monkeypatch):
    engine = _RecordingEngine()
    worker = _make_worker(engine)

    def fail() -> None:
        raise RuntimeError("refresh failed")

    monkeypatch.setattr(worker.model_runner, "on_target_weights_replaced", fail)
    Worker.start_weight_update(worker)
    with pytest.raises(RuntimeError, match="refresh failed"):
        Worker.finish_weight_update(worker)

    assert Worker.get_weight_update_state(worker) == "poisoned"
    assert engine.calls == ["start", "finish", "reset"]
