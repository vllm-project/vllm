# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for --mm-encoder-only safetensors shard filtering."""

import json
import os
import tempfile
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3VLConfig
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME

from tests.config_utils import create_test_model_config, create_test_vllm_config
from vllm.config import set_current_vllm_config
from vllm.config.load import LoadConfig
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.weight_utils import (
    filter_mm_encoder_only_safetensors_files,
    resolve_mm_encoder_only_lm_prefixes,
)
from vllm.model_executor.models.utils import WeightsMapper


def _write_index(folder: str, weight_map: dict[str, str]) -> None:
    with open(os.path.join(folder, SAFE_WEIGHTS_INDEX_NAME), "w") as f:
        json.dump({"weight_map": weight_map}, f)


def _qwen25_mapper() -> WeightsMapper:
    """Qwen2.5-VL dual layout mapper (nested + flat catch-all)."""
    return WeightsMapper(
        orig_to_new_prefix={
            "model.language_model.": "language_model.model.",
            "model.visual.": "visual.",
            "lm_head.": "language_model.lm_head.",
            "model.": "language_model.model.",
        }
    )


def _qwen3_mapper() -> WeightsMapper:
    return WeightsMapper(
        orig_to_new_prefix={
            "model.visual.": "visual.",
            "lm_head.": "language_model.lm_head.",
            "model.language_model.": "language_model.model.",
        }
    )


def _molmo_mapper() -> WeightsMapper:
    return WeightsMapper(
        orig_to_new_prefix={
            "model.vision_backbone.": "vision_backbone.",
            "model.transformer.blocks.": "model.layers.",
            "model.transformer.ln_f.": "model.norm.",
            "model.transformer.mlp.down_proj.": "lm_head.",
        }
    )


def test_keeps_vision_shards_drops_language_only():
    with tempfile.TemporaryDirectory() as folder:
        files = [
            os.path.join(folder, "model-00001-of-000003.safetensors"),
            os.path.join(folder, "model-00002-of-000003.safetensors"),
            os.path.join(folder, "model-00003-of-000003.safetensors"),
        ]
        for path in files:
            open(path, "wb").close()

        _write_index(
            folder,
            {
                "language_model.layers.0.weight": "model-00001-of-000003.safetensors",
                "language_model.layers.1.weight": "model-00002-of-000003.safetensors",
                "vision_tower.blocks.0.weight": "model-00003-of-000003.safetensors",
                "mm_projector.weight": "model-00003-of-000003.safetensors",
            },
        )

        kept = filter_mm_encoder_only_safetensors_files(
            files,
            folder,
            SAFE_WEIGHTS_INDEX_NAME,
            ("language_model.",),
        )
        assert kept == [files[2]]


def test_keeps_mixed_shard_with_vision_and_lm():
    with tempfile.TemporaryDirectory() as folder:
        mixed = os.path.join(folder, "model-00001-of-000001.safetensors")
        open(mixed, "wb").close()
        _write_index(
            folder,
            {
                "language_model.embed.weight": "model-00001-of-000001.safetensors",
                "vision_tower.patch.weight": "model-00001-of-000001.safetensors",
            },
        )

        kept = filter_mm_encoder_only_safetensors_files(
            [mixed],
            folder,
            SAFE_WEIGHTS_INDEX_NAME,
            ("language_model.",),
        )
        assert kept == [mixed]


def test_no_index_returns_unchanged():
    with tempfile.TemporaryDirectory() as folder:
        files = [os.path.join(folder, "model.safetensors")]
        open(files[0], "wb").close()
        kept = filter_mm_encoder_only_safetensors_files(
            files,
            folder,
            SAFE_WEIGHTS_INDEX_NAME,
            ("language_model.",),
        )
        assert kept == files


def test_resolve_returns_module_prefixes_without_hf_hardcode():
    """No global Qwen HF nest list — just vLLM module prefixes."""
    prefixes = resolve_mm_encoder_only_lm_prefixes(["language_model"])
    assert prefixes == ("language_model.",)
    assert resolve_mm_encoder_only_lm_prefixes(["model."]) == ("model.",)


def test_resolve_empty_language_model_names_fail_closed():
    """Missing/empty `_language_model_names` → None (no language_model. default)."""
    assert resolve_mm_encoder_only_lm_prefixes(None) is None
    assert resolve_mm_encoder_only_lm_prefixes([]) is None
    assert resolve_mm_encoder_only_lm_prefixes(()) is None


def test_resolve_keeps_llm_prefix_without_model_broadening():
    prefixes = resolve_mm_encoder_only_lm_prefixes(["llm"])
    assert prefixes == ("llm.",)


def test_qwen3_nested_index_skips_lm_keeps_visual():
    with tempfile.TemporaryDirectory() as folder:
        files = [
            os.path.join(folder, "model-00001-of-000002.safetensors"),
            os.path.join(folder, "model-00002-of-000002.safetensors"),
        ]
        for path in files:
            open(path, "wb").close()
        _write_index(
            folder,
            {
                "model.language_model.layers.0.weight": (
                    "model-00001-of-000002.safetensors"
                ),
                "lm_head.weight": "model-00001-of-000002.safetensors",
                "model.visual.blocks.0.weight": "model-00002-of-000002.safetensors",
            },
        )
        prefixes = resolve_mm_encoder_only_lm_prefixes(["language_model"])
        assert prefixes is not None
        kept = filter_mm_encoder_only_safetensors_files(
            files,
            folder,
            SAFE_WEIGHTS_INDEX_NAME,
            prefixes,
            weights_mapper=_qwen3_mapper(),
        )
        assert kept == [files[1]]


def test_qwen25_flat_index_skips_lm_keeps_visual():
    with tempfile.TemporaryDirectory() as folder:
        files = [
            os.path.join(folder, "model-00001-of-000002.safetensors"),
            os.path.join(folder, "model-00002-of-000002.safetensors"),
        ]
        for path in files:
            open(path, "wb").close()
        _write_index(
            folder,
            {
                "model.layers.0.self_attn.q_proj.weight": (
                    "model-00001-of-000002.safetensors"
                ),
                "model.embed_tokens.weight": "model-00001-of-000002.safetensors",
                "model.norm.weight": "model-00001-of-000002.safetensors",
                "lm_head.weight": "model-00001-of-000002.safetensors",
                "visual.blocks.0.weight": "model-00002-of-000002.safetensors",
            },
        )
        prefixes = resolve_mm_encoder_only_lm_prefixes(["language_model"])
        assert prefixes is not None
        kept = filter_mm_encoder_only_safetensors_files(
            files,
            folder,
            SAFE_WEIGHTS_INDEX_NAME,
            prefixes,
            weights_mapper=_qwen25_mapper(),
        )
        assert kept == [files[1]]


def test_molmo_shaped_index_not_filtered_for_shared_hf_root():
    """A non-LM key under the LM prefix's HF root keeps every shard."""
    with tempfile.TemporaryDirectory() as folder:
        files = [
            os.path.join(folder, "vision.safetensors"),
            os.path.join(folder, "lm.safetensors"),
        ]
        for path in files:
            open(path, "wb").close()
        _write_index(
            folder,
            {
                "model.vision_backbone.patch.weight": "vision.safetensors",
                "model.transformer.blocks.0.weight": "lm.safetensors",
            },
        )
        # Document why raw HF startswith("model.") is unsafe without fail-closed:
        # whole-shard deny would also drop vision.
        if_applied_naively = filter_mm_encoder_only_safetensors_files(
            files, folder, SAFE_WEIGHTS_INDEX_NAME, ("model.",)
        )
        assert if_applied_naively == []
        kept = filter_mm_encoder_only_safetensors_files(
            files,
            folder,
            SAFE_WEIGHTS_INDEX_NAME,
            ("model.",),
            weights_mapper=_molmo_mapper(),
        )
        assert kept == files


def test_dropped_key_under_lm_prefix_keeps_shard_filtering():
    """A key the mapper drops is not a non-LM weight, so filtering stays on."""
    mapper = WeightsMapper(orig_to_new_substr={"rotary": None})
    with tempfile.TemporaryDirectory() as folder:
        files = [
            os.path.join(folder, "lm.safetensors"),
            os.path.join(folder, "dropped.safetensors"),
            os.path.join(folder, "vision.safetensors"),
        ]
        for path in files:
            open(path, "wb").close()
        _write_index(
            folder,
            {
                "language_model.layers.0.weight": "lm.safetensors",
                "language_model.layers.0.rotary.inv_freq": "dropped.safetensors",
                "visual.blocks.0.weight": "vision.safetensors",
            },
        )
        kept = filter_mm_encoder_only_safetensors_files(
            files,
            folder,
            SAFE_WEIGHTS_INDEX_NAME,
            ("language_model.",),
            weights_mapper=mapper,
        )
        assert kept == files[1:]


def test_default_loader_passes_the_model_mapper_to_the_shard_filter():
    """The filter can only classify HF keys if it receives the model's mapper."""
    loader = DefaultModelLoader(LoadConfig())
    mapper = _molmo_mapper()
    model = SimpleNamespace(hf_to_vllm_mapper=mapper, _language_model_names=["model"])
    mm_config = SimpleNamespace(mm_encoder_only=True)
    model_config = SimpleNamespace(multimodal_config=mm_config)

    loader._init_mm_encoder_only_weight_filter(model, model_config)

    assert loader._encoder_only_lm_prefixes == ("model.",)
    assert loader._encoder_only_weights_mapper is mapper


@pytest.mark.parametrize("root_prefix", ["", "./"], ids=["relative", "dot-relative"])
def test_encoder_load_keeps_nested_shard_that_shares_a_basename(tmp_path, root_prefix):
    shard = "model-00001-of-00001.safetensors"
    nested = tmp_path / "vision"
    nested.mkdir()
    save_file({"language_model.weight": torch.tensor([1.0])}, tmp_path / shard)
    save_file({"visual.weight": torch.tensor([2.0])}, nested / shard)
    _write_index(
        str(tmp_path),
        {
            "language_model.weight": f"{root_prefix}{shard}",
            "visual.weight": f"vision/{shard}",
        },
    )

    class Encoder(torch.nn.Module):
        _language_model_names = ("language_model",)

        def load_weights(self, weights):
            self.loaded = {name: tensor.item() for name, tensor in weights}

    model_config = create_test_model_config(
        hf_config=Qwen3VLConfig(architectures=["Qwen3VLForConditionalGeneration"]),
        dtype="float32",
        max_model_len=32,
        mm_encoder_only=True,
    )
    model_config.model = str(tmp_path)
    model = Encoder()
    loader = DefaultModelLoader(LoadConfig(load_format="safetensors"))
    # The global config supplies parallel settings without starting an encoder runner.
    with set_current_vllm_config(create_test_vllm_config()):
        loader.load_weights(model, model_config)

    assert model.loaded == {"visual.weight": 2.0}
