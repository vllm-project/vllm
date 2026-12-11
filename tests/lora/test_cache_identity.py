# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.lora.cache_identity import compute_lora_cache_key

pytestmark = pytest.mark.skip_global_cleanup


def _write_adapter(
    d, *, config: bytes, weights: bytes, name="adapter_model.safetensors"
):
    d.mkdir(parents=True, exist_ok=True)
    (d / "adapter_config.json").write_bytes(config)
    (d / name).write_bytes(weights)
    return str(d)


def test_same_content_same_key(tmp_path):
    a = _write_adapter(tmp_path / "a", config=b'{"r":16}', weights=b"W")
    b = _write_adapter(tmp_path / "b", config=b'{"r":16}', weights=b"W")
    assert compute_lora_cache_key(a) is not None
    assert compute_lora_cache_key(a) == compute_lora_cache_key(b)


def test_changed_weights_change_key(tmp_path):
    d = tmp_path / "adapter"
    p = _write_adapter(d, config=b'{"r":16}', weights=b"WEIGHTS_A")
    key_a = compute_lora_cache_key(p)
    (d / "adapter_model.safetensors").write_bytes(b"WEIGHTS_B")
    key_b = compute_lora_cache_key(p)
    assert key_a != key_b


def test_changed_config_changes_key(tmp_path):
    a = _write_adapter(tmp_path / "a", config=b'{"r":16}', weights=b"W")
    b = _write_adapter(tmp_path / "b", config=b'{"r":32}', weights=b"W")
    assert compute_lora_cache_key(a) != compute_lora_cache_key(b)


def test_is_3d_flag_changes_key(tmp_path):
    p = _write_adapter(tmp_path / "a", config=b'{"r":16}', weights=b"W")
    assert compute_lora_cache_key(p, is_3d_lora_weight=False) != compute_lora_cache_key(
        p, is_3d_lora_weight=True
    )


def test_missing_weights_fall_back_to_path(tmp_path):
    (tmp_path / "adapter_config.json").write_text("{}")
    assert compute_lora_cache_key(str(tmp_path)) is None
    assert compute_lora_cache_key("memory://adapter@1") is None


def test_weight_source_precedence_safetensors_over_bin(tmp_path):
    d = tmp_path / "a"
    d.mkdir()
    (d / "adapter_config.json").write_bytes(b'{"r":16}')
    (d / "adapter_model.safetensors").write_bytes(b"ST")
    (d / "adapter_model.bin").write_bytes(b"BIN1")
    k1 = compute_lora_cache_key(str(d))
    (d / "adapter_model.bin").write_bytes(b"BIN2")
    assert compute_lora_cache_key(str(d)) == k1


def test_weight_source_bin_only_tracks_bin(tmp_path):
    d = tmp_path / "a"
    d.mkdir()
    (d / "adapter_config.json").write_bytes(b'{"r":16}')
    (d / "adapter_model.bin").write_bytes(b"BIN_A")
    k1 = compute_lora_cache_key(str(d))
    (d / "adapter_model.bin").write_bytes(b"BIN_B")
    assert compute_lora_cache_key(str(d)) != k1


def test_config_canonicalization_ignores_formatting(tmp_path):
    a = _write_adapter(tmp_path / "a", config=b'{"r": 16, "alpha": 32}', weights=b"W")
    b = _write_adapter(tmp_path / "b", config=b'{"alpha":32,"r":16}', weights=b"W")
    assert compute_lora_cache_key(a) == compute_lora_cache_key(b)


def test_relative_path_is_path_only(tmp_path, monkeypatch):
    # The worker may resolve a relative path from a different working directory.
    _write_adapter(tmp_path / "adapter", config=b'{"r":16}', weights=b"WEIGHTS_A")
    monkeypatch.chdir(tmp_path)
    assert compute_lora_cache_key("adapter") is None
