# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

from vllm.v1.worker.gpu.spec_decode import speculator as speculator_module
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator


class _TestSpeculator(DraftModelSpeculator):
    """Concrete subclass so the warning method can be exercised without
    building the full speculator."""

    def init_cudagraph_manager(self, cudagraph_mode):
        pass

    def capture(self):
        pass

    def propose(self, *args, **kwargs):
        raise NotImplementedError

    def load_draft_model(self, target_model, target_attn_layer_names):
        return target_model


def _make_speculator(target_tp: int, draft_tp: int | None) -> _TestSpeculator:
    # Bypass __init__ and provide only the attributes the warning reads.
    speculator = object.__new__(_TestSpeculator)
    speculator.speculative_config = SimpleNamespace(
        target_parallel_config=SimpleNamespace(tensor_parallel_size=target_tp),
        draft_parallel_config=(
            None if draft_tp is None else SimpleNamespace(tensor_parallel_size=draft_tp)
        ),
    )
    return speculator


def _capture_warnings(monkeypatch) -> list[str]:
    messages: list[str] = []

    def fake_warning_once(msg: str, *args, **kwargs) -> None:
        messages.append(msg % args if args else msg)

    monkeypatch.setattr(speculator_module.logger, "warning_once", fake_warning_once)
    return messages


def test_draft_tensor_parallel_size_matching_target_does_not_warn(monkeypatch):
    messages = _capture_warnings(monkeypatch)
    speculator = _make_speculator(target_tp=4, draft_tp=4)
    speculator._warn_if_draft_tensor_parallel_size_ignored()
    assert messages == []


def test_missing_draft_parallel_config_does_not_warn(monkeypatch):
    messages = _capture_warnings(monkeypatch)
    speculator = _make_speculator(target_tp=4, draft_tp=None)
    speculator._warn_if_draft_tensor_parallel_size_ignored()
    assert messages == []


def test_draft_tensor_parallel_size_mismatch_warns(monkeypatch):
    messages = _capture_warnings(monkeypatch)
    speculator = _make_speculator(target_tp=4, draft_tp=1)
    speculator._warn_if_draft_tensor_parallel_size_ignored()
    assert len(messages) == 1
    assert "draft_tensor_parallel_size=1" in messages[0]
    assert "TP=4" in messages[0]
    assert "issues/53673" in messages[0]
