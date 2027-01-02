# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nemotron VL load_weights must report qualified names for missing-weight checks."""

from collections.abc import Iterable

import pytest
import torch
from torch import nn

from vllm.config import LoadConfig
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.nano_nemotron_vl import NemotronH_Nano_VL_V2
from vllm.model_executor.models.parakeet import ProjectedParakeet
from vllm.model_executor.models.utils import StageMissingLayer

pytestmark = pytest.mark.cpu_test


class _LimitConfig:
    def __init__(self, limit: int) -> None:
        self.limit = limit

    def get_limit_per_prompt(self, modality: str) -> int:
        return self.limit


class _ModelConfig:
    def __init__(self, limit: int = 1) -> None:
        self.multimodal_config = _LimitConfig(limit)
        self.quantization = None


class _Tower(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2, 2))

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        params = dict(self.named_parameters())
        for name, weight in weights:
            default_weight_loader(params[name], weight)
            loaded.add(name)
        return loaded


def _sound_encoder() -> ProjectedParakeet:
    sound = ProjectedParakeet.__new__(ProjectedParakeet)
    nn.Module.__init__(sound)
    sound.projection = nn.Module()
    sound.projection.linear1 = nn.Linear(2, 2, bias=False)
    sound.projection.linear2 = nn.Linear(2, 2, bias=False)
    return sound


def _model(
    *,
    text_only: bool = False,
    with_layernorm: bool = True,
    with_sound: bool = True,
) -> NemotronH_Nano_VL_V2:
    model = NemotronH_Nano_VL_V2.__new__(NemotronH_Nano_VL_V2)
    nn.Module.__init__(model)
    model.model_config = _ModelConfig(0 if text_only else 1)
    model.language_model = _Tower()
    model.vision_model = _Tower()
    model.mlp1 = nn.Sequential(nn.Linear(2, 2, bias=False))
    model.vision_final_layernorm = nn.LayerNorm(2) if with_layernorm else None
    model.sound_encoder = _sound_encoder() if with_sound else None
    if text_only:
        # Match production: disabled towers are StageMissingLayer placeholders.
        model.vision_model = StageMissingLayer("tower", model.vision_model)
        model.mlp1 = StageMissingLayer("tower", model.mlp1)
        if model.vision_final_layernorm is not None:
            model.vision_final_layernorm = StageMissingLayer(
                "tower", model.vision_final_layernorm
            )
        if model.sound_encoder is not None:
            model.sound_encoder = StageMissingLayer("tower", model.sound_encoder)
    for param in model.parameters():
        nn.init.constant_(param, -1)
    return model


def _checkpoint(
    *,
    include_linear2: bool = True,
    include_layernorm: bool = True,
    include_sound: bool = True,
) -> list[tuple[str, torch.Tensor]]:
    weights = [
        ("language_model.weight", torch.ones(2, 2)),
        ("mlp1.0.weight", torch.full((2, 2), 2.0)),
        ("vision_model.weight", torch.full((2, 2), 3.0)),
    ]
    if include_layernorm:
        weights.extend(
            [
                (
                    "vision_projector.vision_final_layernorm.weight",
                    torch.full((2,), 4.0),
                ),
                (
                    "vision_projector.vision_final_layernorm.bias",
                    torch.full((2,), 5.0),
                ),
            ]
        )
    if include_sound:
        weights.append(("sound_projection.linear1.weight", torch.full((2, 2), 6.0)))
        if include_linear2:
            weights.append(("sound_projection.linear2.weight", torch.full((2, 2), 7.0)))
    return weights


def _track(model: nn.Module, loaded: set[str] | None) -> None:
    DefaultModelLoader(LoadConfig()).track_weights_loading(model, loaded)


def test_load_weights_reports_qualified_names_for_every_component():
    model = _model()
    loaded = model.load_weights(_checkpoint())

    assert loaded == {name for name, _ in model.named_parameters()}
    _track(model, loaded)
    assert torch.equal(model.language_model.weight, torch.ones(2, 2))
    assert torch.equal(model.mlp1[0].weight, torch.full((2, 2), 2.0))
    assert torch.equal(model.vision_model.weight, torch.full((2, 2), 3.0))
    assert torch.equal(model.vision_final_layernorm.weight, torch.full((2,), 4.0))
    projection = model.sound_encoder.projection
    assert torch.equal(projection.linear1.weight, torch.full((2, 2), 6.0))
    assert torch.equal(projection.linear2.weight, torch.full((2, 2), 7.0))


def test_missing_audio_projection_weight_is_reported():
    model = _model()
    loaded = model.load_weights(_checkpoint(include_linear2=False))

    assert loaded is not None
    assert "sound_encoder.projection.linear1.weight" in loaded
    assert "sound_encoder.projection.linear2.weight" not in loaded
    projection = model.sound_encoder.projection
    assert torch.equal(projection.linear1.weight, torch.full((2, 2), 6.0))
    assert torch.equal(projection.linear2.weight, torch.full((2, 2), -1.0))
    with pytest.raises(ValueError, match="sound_encoder.projection.linear2.weight"):
        _track(model, loaded)


def test_optional_modules_are_omitted_from_loaded_names():
    model = _model(with_layernorm=False, with_sound=False)
    loaded = model.load_weights(
        _checkpoint(include_layernorm=False, include_sound=False)
    )

    assert loaded == {name for name, _ in model.named_parameters()}
    _track(model, loaded)


def test_text_only_load_skips_multimodal_weights():
    model = _model(text_only=True)
    loaded = model.load_weights(_checkpoint())

    assert loaded == {"language_model.weight"}
    _track(model, loaded)
    assert torch.equal(model.language_model.weight, torch.ones(2, 2))
