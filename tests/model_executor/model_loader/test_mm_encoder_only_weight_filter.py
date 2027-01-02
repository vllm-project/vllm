# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for --mm-encoder-only safetensors shard filtering."""

import fnmatch
import json
import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
from transformers import Qwen3VLConfig
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME

from tests.config_utils import create_test_model_config, create_test_vllm_config
from vllm.config import set_current_vllm_config
from vllm.config.load import LoadConfig
from vllm.model_executor.model_loader import weight_utils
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


def test_encoder_hub_shard_selection_follows_revision(tmp_path, monkeypatch):
    repo_id = "test-org/encoder-revisions"
    rev_a, rev_b = "a" * 40, "b" * 40
    shard_1 = "model-00001-of-00002.safetensors"
    shard_2 = "model-00002-of-00002.safetensors"
    visual_key, language_key = "visual.weight", "language_model.weight"
    remote = tmp_path / "hub"
    cache_dir = tmp_path / "cache"
    for revision, vision_shard, language_shard, value in (
        (rev_a, shard_1, shard_2, 10.0),
        (rev_b, shard_2, shard_1, 20.0),
    ):
        folder = remote / revision
        folder.mkdir(parents=True)
        _write_index(
            str(folder), {visual_key: vision_shard, language_key: language_shard}
        )
        save_file({visual_key: torch.tensor([value])}, folder / vision_shard)
        save_file({language_key: torch.tensor([value + 1])}, folder / language_shard)

    transfers: list[tuple[str, str]] = []

    class RevisionHub:
        def ls(self, path, *, detail, revision):
            assert path.rstrip("/") == repo_id
            return [f"{repo_id}/{file.name}" for file in (remote / revision).iterdir()]

        def hf_hub_download(self, *, repo_id, filename, revision, cache_dir, **kwargs):
            return str(self.fetch(revision, filename, cache_dir))

        def snapshot_download(
            self, repo_id, *, allow_patterns, revision, cache_dir, **kwargs
        ):
            if isinstance(allow_patterns, str):
                allow_patterns = [allow_patterns]
            for file in sorted((remote / revision).iterdir()):
                if any(fnmatch.fnmatchcase(file.name, pat) for pat in allow_patterns):
                    self.fetch(revision, file.name, cache_dir)
            return str(self.snapshot(revision, cache_dir))

        def snapshot(self, revision, cache_dir):
            return Path(cache_dir) / "snapshots" / revision

        def fetch(self, revision, filename, cache_dir):
            assert Path(cache_dir) == expected_cache
            file = self.snapshot(revision, cache_dir) / filename
            if not file.exists():
                file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(remote / revision / filename, file)
                if filename.endswith(".safetensors"):
                    transfers.append((revision, filename))
            return file

    class RecordingModel(torch.nn.Module):
        _language_model_names = ("language_model",)

        def load_weights(self, weights):
            self.loaded = {name: tensor.item() for name, tensor in weights}

    expected_cache = cache_dir
    hub = RevisionHub()
    monkeypatch.setattr(weight_utils, "hf_api", lambda: hub)
    monkeypatch.setattr(weight_utils, "hf_fs", lambda: hub)
    monkeypatch.setattr(weight_utils.huggingface_hub.constants, "HF_HUB_OFFLINE", False)
    config = create_test_vllm_config()
    loader = DefaultModelLoader(
        LoadConfig(load_format="safetensors", download_dir=str(cache_dir))
    )

    def load(revision, encoder_only):
        model_config = create_test_model_config(
            hf_config=Qwen3VLConfig(architectures=["Qwen3VLForConditionalGeneration"]),
            dtype="float32",
            max_model_len=32,
            mm_encoder_only=encoder_only,
        )
        model_config.model = repo_id
        model_config.revision = revision
        model = RecordingModel()
        transfers.clear()
        with set_current_vllm_config(config):
            loader.load_weights(model, model_config)
        return model.loaded, sorted(transfers)

    results = [load(rev_a, True), load(rev_b, True), load(rev_b, False)]
    assert [weights for weights, _ in results] == [
        {visual_key: 10.0},
        {visual_key: 20.0},
        {visual_key: 20.0, language_key: 21.0},
    ]
    assert [downloads for _, downloads in results] == [
        [(rev_a, shard_1)],
        [(rev_b, shard_2)],
        [(rev_b, shard_1)],
    ]
