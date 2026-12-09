# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for GPUWorker weight-transfer pass-through behavior.

The worker no longer contains transport, layerwise, or sparse logic: it only
delegates to the configured weight transfer engine and tracks whether an update
session is active. These tests verify that delegation and the session guard.
"""

from contextlib import ExitStack

import pytest
import torch
import torch.nn as nn

from vllm.config import ParallelConfig, VllmConfig, get_current_vllm_config
from vllm.lora.layers import BaseLayerWithLoRA
from vllm.model_executor.model_loader.reload.inplace import get_parameter_for_reload
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu_worker import Worker


class _RecordingEngine:
    """Minimal stand-in for a weight transfer engine."""

    def __init__(self, raise_on_update: bool = False, raise_on_finish: bool = False):
        self.raise_on_update = raise_on_update
        self.raise_on_finish = raise_on_finish
        self.started = False
        self.finished = False
        self.closed = False
        self.reset_count = 0
        self.supports_draft_weight_update = False
        self.update_calls: list[dict] = []
        self.seen_configs: list[VllmConfig] = []

    def _record_config(self) -> None:
        self.seen_configs.append(get_current_vllm_config())

    def start_weight_update(self) -> None:
        self._record_config()
        self.started = True

    def update_weights(self, update_info: dict) -> None:
        self._record_config()
        self.update_calls.append(update_info)
        if self.raise_on_update:
            raise ValueError("boom")

    def finish_weight_update(self) -> None:
        self._record_config()
        if self.raise_on_finish:
            raise ValueError("boom")
        self.finished = True

    def reset_weight_update_target(self) -> None:
        self.reset_count += 1

    def shutdown(self) -> None:
        self.closed = True


class _RecordingModelRunner:
    def __init__(self) -> None:
        self.seen_config: VllmConfig | None = None
        self.target_hook_calls = 0

    def reload_weights(self, *args) -> None:
        self.seen_config = get_current_vllm_config()

    def reload_draft_weights(self, *args) -> None:
        self.seen_config = get_current_vllm_config()
        self.draft_reload_args = args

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
    worker._incomplete_weight_updates = set()
    worker._weight_update_is_draft = False
    worker._kv_cache_reclaimable = False
    worker._weight_update_kv_cache_loan = ExitStack()
    worker.model_runner = _RecordingModelRunner()
    return worker


def test_reload_weights_sets_current_config():
    worker = _make_worker(None)
    model_runner = _RecordingModelRunner()
    worker.model_runner = model_runner

    Worker.reload_weights(worker)

    assert model_runner.seen_config is worker.vllm_config


def test_reload_draft_weights_delegates_and_guards():
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    worker = _make_worker(None)
    with pytest.raises(RuntimeError, match="no draft model is configured"):
        Worker.reload_draft_weights(worker)

    draft_model = nn.Module()
    draft_model.refresh_derived_weights = Mock()  # type: ignore[attr-defined]
    draft_cfg = SimpleNamespace(
        model="org/old-draft",
        model_weights="s3://old",
        revision="rev1",
        quantization=None,
    )
    runner = object.__new__(GPUModelRunner)
    runner.vllm_config = worker.vllm_config
    runner.speculative_config = SimpleNamespace(
        draft_model_config=draft_cfg,
        prefill_context_kv_only=False,
    )
    runner.get_draft_model = lambda: draft_model  # type: ignore[method-assign]
    runner.draft_context = nullcontext  # type: ignore[method-assign]

    seen: dict[str, object] = {}

    def _fake_reload(
        vllm_cfg,
        model,
        weights_iterator,
        weights_path,
        is_checkpoint_format,
        model_config=None,
    ):
        seen["model"] = model
        seen["weights_path"] = weights_path
        seen["is_checkpoint_format"] = is_checkpoint_format
        seen["model_config"] = model_config

    import vllm.v1.worker.gpu.model_runner as mr_mod

    orig_reload = mr_mod.reload_weights
    mr_mod.reload_weights = _fake_reload
    try:
        worker.model_runner = runner  # type: ignore[assignment]
        Worker.reload_draft_weights(
            worker, weights_path="org/new-draft", is_checkpoint_format=True
        )
    finally:
        mr_mod.reload_weights = orig_reload

    assert seen == {
        "model": draft_model,
        "weights_path": "org/new-draft",
        "is_checkpoint_format": True,
        "model_config": draft_cfg,
    }
    draft_model.refresh_derived_weights.assert_called_once()
    assert not worker.has_incomplete_weight_update()

    # A failed reload_draft_weights leaves draft marked incomplete until a
    # subsequent full draft reload succeeds.
    def _fail_reload(*args, **kwargs):
        raise RuntimeError("disk IO error")

    mr_mod.reload_weights = _fail_reload
    try:
        with pytest.raises(RuntimeError, match="disk IO error"):
            Worker.reload_draft_weights(worker)
        assert worker.has_incomplete_weight_update()
        assert worker._incomplete_weight_updates == {True}

        mr_mod.reload_weights = _fake_reload
        Worker.reload_draft_weights(worker)
        assert not worker.has_incomplete_weight_update()
    finally:
        mr_mod.reload_weights = orig_reload


def test_reload_weights_tracks_and_clears_incomplete_state():
    worker = _make_worker(None)

    def _fail(*args, **kwargs):
        raise RuntimeError("corrupted shard")

    worker.model_runner.reload_weights = _fail  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="corrupted shard"):
        Worker.reload_weights(worker)
    assert worker.has_incomplete_weight_update()
    assert worker._incomplete_weight_updates == {False}

    worker.model_runner.reload_weights = lambda *a, **kw: None  # type: ignore[method-assign]
    Worker.reload_weights(worker)
    assert not worker.has_incomplete_weight_update()


def test_reload_draft_weights_uses_draft_load_config_when_target_dummy(tmp_path):
    """When target uses load_format='dummy' and draft uses draft_load_config
    (e.g. load_format='auto'), reload_draft_weights must pass draft_load_config
    so _get_reload_loader reuses the draft's DefaultModelLoader instead of
    instantiating DummyModelLoader."""
    import json
    from contextlib import nullcontext

    from vllm.config import (
        LoadConfig,
        ModelConfig,
        ParallelConfig,
        SpeculativeConfig,
        VllmConfig,
    )
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    hf_cfg = {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "vocab_size": 256,
        "max_position_embeddings": 256,
    }
    target_dir = tmp_path / "target"
    draft_dir = tmp_path / "draft"
    target_dir.mkdir()
    draft_dir.mkdir()
    (target_dir / "config.json").write_text(json.dumps(hf_cfg))
    (draft_dir / "config.json").write_text(json.dumps(hf_cfg))

    target_model_cfg = ModelConfig(model=str(target_dir), skip_tokenizer_init=True)
    draft_model_cfg = ModelConfig(model=str(draft_dir), skip_tokenizer_init=True)
    draft_load_cfg = LoadConfig(load_format="auto")
    parallel_cfg = ParallelConfig()
    spec_cfg = SpeculativeConfig(
        model=str(draft_dir),
        num_speculative_tokens=1,
        draft_load_config=draft_load_cfg,
        target_model_config=target_model_cfg,
        target_parallel_config=parallel_cfg,
    )
    spec_cfg.draft_model_config = draft_model_cfg
    target_vllm_cfg = VllmConfig(
        model_config=target_model_cfg,
        load_config=LoadConfig(load_format="dummy"),
        parallel_config=parallel_cfg,
        speculative_config=spec_cfg,
    )

    draft_model = nn.Module()
    runner = object.__new__(GPUModelRunner)
    runner.vllm_config = target_vllm_cfg
    runner.speculative_config = spec_cfg
    runner.get_draft_model = lambda: draft_model  # type: ignore[method-assign]
    runner.draft_context = nullcontext  # type: ignore[method-assign]

    captured_load_configs: list[LoadConfig] = []

    def _capture_reload(
        vllm_cfg,
        model,
        weights_iterator,
        weights_path,
        is_checkpoint_format,
        model_config=None,
    ):
        captured_load_configs.append(vllm_cfg.load_config)

    import vllm.v1.worker.gpu.model_runner as mr_mod

    orig_reload = mr_mod.reload_weights
    mr_mod.reload_weights = _capture_reload
    try:
        runner.reload_draft_weights()
    finally:
        mr_mod.reload_weights = orig_reload

    assert captured_load_configs == [draft_load_cfg]
    assert captured_load_configs[0].load_format == "auto"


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


def test_draft_update_keeps_failed_base_load_incomplete(monkeypatch):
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


def test_double_start_raises():
    worker = _make_worker(_RecordingEngine())
    Worker.start_weight_update(worker)
    with pytest.raises(RuntimeError, match="already"):
        Worker.start_weight_update(worker)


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


def test_failed_finish_ends_session():
    engine = _RecordingEngine(raise_on_finish=True)
    worker = _make_worker(engine)
    Worker.start_weight_update(worker)

    with pytest.raises(ValueError, match="boom"):
        Worker.finish_weight_update(worker)

    # a failed finish cannot be retried, so the next start must work
    assert worker._weight_update_active is False
    assert engine.reset_count == 1


def test_missing_engine_raises():
    worker = _make_worker(None)
    with pytest.raises(RuntimeError, match="Weight transfer not configured"):
        Worker.start_weight_update(worker)
