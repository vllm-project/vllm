# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for offloader handling during DraftModelSpeculator.load_model."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from vllm.model_executor.offloader import NoopOffloader, PrefetchOffloader
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator


def _make_speculator(load_draft_model):
    spec = DraftModelSpeculator.__new__(DraftModelSpeculator)
    spec.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(supports_multimodal_inputs=False),
        parallel_config=SimpleNamespace(),
    )
    spec.use_draft_logits = False
    spec.use_acceptance_estimator = False
    spec.load_draft_model = load_draft_model
    spec._validate_local_argmax_reduction = MagicMock()
    return spec


def test_load_model_disables_prefetch_offloader_for_draft_and_restores():
    prefetch = MagicMock(spec=PrefetchOffloader)
    seen_offloaders = []

    def fake_load_draft(target_model, target_attn_layer_names):
        seen_offloaders.append(current[0])
        return MagicMock()

    current = [prefetch]

    def fake_get():
        return current[0]

    def fake_set(inst):
        current[0] = inst

    spec = _make_speculator(fake_load_draft)
    with (
        patch(
            "vllm.v1.worker.gpu.spec_decode.speculator.get_offloader",
            side_effect=fake_get,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.speculator.set_offloader",
            side_effect=fake_set,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.speculator.get_layers_from_vllm_config",
            return_value={},
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.speculator.supports_multimodal_embeddings",
            return_value=False,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.speculator.only_parallel_groups_of",
            side_effect=lambda _pc: nullcontext(),
        ),
    ):
        spec.load_model(MagicMock())

    assert len(seen_offloaders) == 1
    assert isinstance(seen_offloaders[0], NoopOffloader)
    assert current[0] is prefetch


def test_load_model_restores_prefetch_offloader_on_error():
    prefetch = MagicMock(spec=PrefetchOffloader)
    current = [prefetch]

    def failing_load(target_model, target_attn_layer_names):
        raise RuntimeError("boom")

    spec = _make_speculator(failing_load)
    with (
        patch(
            "vllm.v1.worker.gpu.spec_decode.speculator.get_offloader",
            side_effect=lambda: current[0],
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.speculator.set_offloader",
            side_effect=lambda inst: current.__setitem__(0, inst),
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.speculator.get_layers_from_vllm_config",
            return_value={},
        ),
        pytest.raises(RuntimeError, match="boom"),
    ):
        spec.load_model(MagicMock())

    assert current[0] is prefetch


def test_load_model_leaves_non_prefetch_offloader_unchanged():
    other_offloader = object()
    set_mock = MagicMock()
    spec = _make_speculator(MagicMock(return_value=MagicMock()))

    with (
        patch(
            "vllm.v1.worker.gpu.spec_decode.speculator.get_offloader",
            return_value=other_offloader,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.speculator.set_offloader",
            set_mock,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.speculator.get_layers_from_vllm_config",
            return_value={},
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.speculator.supports_multimodal_embeddings",
            return_value=False,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.speculator.only_parallel_groups_of",
            side_effect=lambda _pc: nullcontext(),
        ),
    ):
        spec.load_model(MagicMock())

    set_mock.assert_not_called()
