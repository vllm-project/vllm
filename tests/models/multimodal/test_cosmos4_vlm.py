# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests of the Cosmos4 vision-language model class on a tiny random model:
checkpoint loading, audio embeddings and MRoPE positions."""

from pathlib import Path

import pytest
import torch

from vllm.config import set_current_vllm_config
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.model_executor.models.cosmos4_vlm import Cosmos4ForConditionalGeneration
from vllm.model_executor.models.cosmos4_weight_map import CHECKPOINT_PREFIXES
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.utils.torch_utils import set_default_torch_dtype

from ..cosmos4_utils import AUDIO_D_MODEL, HIDDEN_SIZE, make_cosmos4_vlm_checkpoint

pytestmark = pytest.mark.core_model


def _build(checkpoint: Path) -> Cosmos4ForConditionalGeneration:
    config = EngineArgs(
        model=str(checkpoint), dtype="bfloat16", enforce_eager=True
    ).create_engine_config()
    with (
        set_current_vllm_config(config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device(config.device_config.device_type),
    ):
        return Cosmos4ForConditionalGeneration(vllm_config=config)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_cosmos4_vlm_checkpoint(tmp_path_factory.mktemp("cosmos4"))


@pytest.fixture
def model(checkpoint: Path, dist_init) -> Cosmos4ForConditionalGeneration:
    return _build(checkpoint)


def _to_checkpoint_name(name: str) -> str:
    """The name a parameter has in a checkpoint: the split text layout and the
    prefixes of `CHECKPOINT_PREFIXES`."""
    for checkpoint_prefix, model_prefix in CHECKPOINT_PREFIXES.items():
        if name.startswith(model_prefix):
            name = checkpoint_prefix + name[len(model_prefix) :]
            break
    else:
        raise AssertionError(f"{name} has no checkpoint prefix")
    return name.replace(".self_attn.sinks", ".self_attn.sink_logit")


def test_model_has_the_vision_audio_and_language_parts(model) -> None:
    prefixes = {name.split(".")[0] for name, _ in model.named_parameters()}
    assert prefixes == {"visual", "audio_tower", "audio_projector", "language_model"}
    assert model.audio_projector.linear_fc1.in_features == AUDIO_D_MODEL
    assert model.audio_projector.linear_fc2.out_features == HIDDEN_SIZE
    mapping = model.get_mm_mapping()
    assert (
        "audio_projector" in mapping.connector and "audio_tower." in mapping.tower_model
    )


def test_config_without_audio_builds_no_audio_branch(tmp_path: Path, dist_init) -> None:
    model = _build(make_cosmos4_vlm_checkpoint(tmp_path, audio=False))
    assert model.audio_token_id is None
    assert not hasattr(model, "audio_tower")


@torch.inference_mode()
def test_weights_load_under_their_checkpoint_names(model) -> None:
    """Every tensor of the vision tower, the audio branch and the head loads from
    its checkpoint name and lands unchanged."""
    generator = torch.Generator().manual_seed(0)
    picked = {
        name: param
        for name, param in model.named_parameters()
        if not name.startswith("language_model.model.")
    }
    weights = {
        name: torch.randn(param.shape, generator=generator).to(param.dtype)
        for name, param in picked.items()
    }
    # The vision and audio weights can separate groups of language weights.
    prefix = "model.language_model.layers.1.mlp.experts"
    loaded = model.load_weights(
        [
            (f"{prefix}.gate_up_proj", torch.ones(8, 128, 64)),
            *((_to_checkpoint_name(name), tensor) for name, tensor in weights.items()),
            (f"{prefix}.down_proj", torch.ones(8, 64, 64)),
        ]
    )
    assert set(picked) <= set(loaded)
    for name, param in picked.items():
        torch.testing.assert_close(param.cpu(), weights[name], rtol=0, atol=0)


@torch.inference_mode()
def test_audio_clips_embed_to_13_tokens_per_second(
    model: Cosmos4ForConditionalGeneration,
) -> None:
    # Direct construction leaves vLLM linear weights and biases uninitialized.
    device = model.audio_tower.device
    weights = torch.Generator(device=device).manual_seed(0)
    for module in (model.audio_tower, model.audio_projector):
        for name, param in module.named_parameters():
            if param.ndim > 1:
                param.normal_(std=0.02, generator=weights)
            else:
                param.fill_(0.0 if name.endswith(".bias") else 1.0)
    process_weights_after_loading(model.audio_tower, model.model_config, device)

    lengths = torch.tensor([300, 730, 57])
    generator = torch.Generator().manual_seed(0)
    features = [torch.randn(length, 128, generator=generator) for length in lengths]
    embeddings = model.embed_multimodal(
        audio_features=features,
        audio_feature_lengths=lengths,
        audio_token_lengths=torch.tensor([39, 95, 8]),
    )
    assert embeddings is not None
    assert [e.shape for e in embeddings] == [(n, HIDDEN_SIZE) for n in (39, 95, 8)]
    assert all(torch.isfinite(e.float()).all() for e in embeddings)
    # A clip's embedding does not depend on the clips it is batched with.
    alone = model.embed_multimodal(
        audio_features=features[1:2], audio_feature_lengths=lengths[1:2]
    )
    assert alone is not None
    torch.testing.assert_close(
        alone[0].float(), embeddings[1].float(), atol=0.05, rtol=0
    )


def _feature(modality: str, offset: int, frames: int, height: int, width: int):
    grid = MultiModalFieldElem(data=torch.tensor([frames, height, width]), field=None)
    return MultiModalFeatureSpec(
        data=MultiModalKwargsItem({f"{modality}_grid_thw": grid}),
        modality=modality,
        identifier=f"{modality}-{offset}",
        mm_position=PlaceholderRange(
            offset=offset, length=frames * (height * width // 4 + 2)
        ),
    )


def test_mrope_positions_of_a_prompt_with_an_image(model) -> None:
    config = model.config
    start, pad, end = (
        config.vision_start_token_id,
        config.image_token_id,
        config.vision_end_token_id,
    )
    # An image patch grid of 8 x 12 is a merged grid of 4 x 6.
    tokens = [1, 2, start] + [pad] * 24 + [end, 3]
    positions, delta = model.get_mrope_input_positions(
        tokens, [_feature("image", 2, 1, 8, 12)]
    )
    assert positions.shape == (3, len(tokens))
    assert positions[:, :3].tolist() == [[0, 1, 2]] * 3
    block = positions[:, 3:27]
    assert block[0].tolist() == [3] * 24
    assert block[1].tolist() == [3 + index // 6 for index in range(24)]
    assert block[2].tolist() == [3 + index % 6 for index in range(24)]
    # The token after the block continues at 3 + max(4, 6).
    assert positions[:, 27:].tolist() == [[9, 10]] * 3
    assert delta == 11 - len(tokens)


def test_text_only_prompt_has_equal_position_rows(model) -> None:
    positions, delta = model.get_mrope_input_positions([5, 6, 7, 8], [])
    assert positions.tolist() == [[0, 1, 2, 3]] * 3 and delta == 0
