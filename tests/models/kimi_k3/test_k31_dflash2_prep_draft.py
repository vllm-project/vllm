# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""tools/k31_dflash2_prep_draft.py: the serving dir of the K3.1 DFlash2 draft."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_test

TOOL = Path(__file__).parents[3] / "tools" / "k31_dflash2_prep_draft.py"


def _tool():
    spec = importlib.util.spec_from_file_location("k31_dflash2_prep_draft", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _config(**overrides):
    config = {
        "model_type": "qwen3",
        "architectures": ["DFlash2DraftModel"],
        "sliding_window": 1024,
        "use_sliding_window": True,
        "rope_scaling": {},
        "dflash_config": {"attention_mode": "mla", "target_layer_ids": [1, 2]},
    }
    config.update(overrides)
    return config


def test_prepare_config_renames_and_keeps_the_window():
    config = _tool().prepare_config(_config())
    assert config["model_type"] == "k3_dflash2"
    assert config["architectures"] == ["K3DFlash2MLAModel"]
    assert "sliding_window" not in config
    assert "use_sliding_window" not in config
    assert config["dflash_config"]["swa_window_size"] == 1024


@pytest.mark.parametrize(
    "overrides",
    [
        {"architectures": ["Other"]},
        {"dflash_config": {"attention_mode": "gqa", "target_layer_ids": [1]}},
        {"dflash_config": {"attention_mode": "mla"}},
    ],
)
def test_prepare_config_rejects_other_checkpoints(overrides):
    with pytest.raises(ValueError):
        _tool().prepare_config(_config(**overrides))


def test_sharded_checkpoint_links_index_and_shards(tmp_path, monkeypatch):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(_config()))
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "s-1.safetensors", "b": "s-2.safetensors"}})
    )
    for name in ("s-1.safetensors", "s-2.safetensors"):
        (src / name).write_bytes(b"")
    monkeypatch.setattr(sys, "argv", ["prep", str(src), str(dst)])
    _tool().main()
    assert (dst / "model.safetensors.index.json").is_symlink()
    assert (dst / "s-1.safetensors").exists() and (dst / "s-2.safetensors").exists()


def test_nothing_is_written_for_an_invalid_checkpoint(tmp_path, monkeypatch):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(_config(architectures=["Other"])))
    monkeypatch.setattr(sys, "argv", ["prep", str(src), str(dst)])
    with pytest.raises(ValueError):
        _tool().main()
    assert not dst.exists()


@pytest.mark.parametrize("shard", ["../outside.safetensors", "missing.safetensors"])
def test_invalid_shard_leaves_destination_absent(tmp_path, monkeypatch, shard):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    (tmp_path / "outside.safetensors").touch()
    (src / "config.json").write_text(json.dumps(_config()))
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": shard}})
    )
    monkeypatch.setattr(sys, "argv", ["prep", str(src), str(dst)])
    with pytest.raises(ValueError, match="shards"):
        _tool().main()
    assert not dst.exists()
