# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from pathlib import Path

import pytest

from vllm.model_executor.layers.mamba.ops import mamba_ssm
from vllm.utils.platform_utils import resolve_rocm_device_config_file_path


def _ssu_name(device_name: str, dtype: str = "float32") -> str:
    return f"headdim=64,dstate=128,device_name={device_name},cache_dtype={dtype}.json"


@pytest.mark.parametrize(
    ("requested", "existing"),
    [
        ("AMD_Instinct_MI350X", "AMD_Instinct_MI350_OAM"),
        ("AMD_Instinct_MI355X", "AMD_Instinct_MI355_OAM"),
    ],
)
def test_alias_used_when_exact_config_is_missing(
    tmp_path: Path, requested: str, existing: str
) -> None:
    (tmp_path / _ssu_name(existing)).write_text("{}")
    requested_path = str(tmp_path / _ssu_name(requested))

    assert resolve_rocm_device_config_file_path(requested_path) == str(
        tmp_path / _ssu_name(existing)
    )


def test_exact_config_wins_over_alias(tmp_path: Path) -> None:
    exact = tmp_path / _ssu_name("AMD_Instinct_MI350X")
    exact.write_text("exact")
    (tmp_path / _ssu_name("AMD_Instinct_MI350_OAM")).write_text("alias")

    assert resolve_rocm_device_config_file_path(str(exact)) == str(exact)


def test_other_selectors_are_preserved(tmp_path: Path) -> None:
    # Only the float16 file exists under the alias: float32 must not match it.
    (tmp_path / _ssu_name("AMD_Instinct_MI350_OAM", "float16")).write_text("{}")
    requested = str(tmp_path / _ssu_name("AMD_Instinct_MI350X", "float32"))

    assert resolve_rocm_device_config_file_path(requested) == requested


def test_unknown_device_is_unchanged(tmp_path: Path) -> None:
    (tmp_path / _ssu_name("AMD_Instinct_MI350_OAM")).write_text("{}")
    requested = str(tmp_path / _ssu_name("NVIDIA_H100_80GB_HBM3"))

    assert resolve_rocm_device_config_file_path(requested) == requested


def test_missing_everywhere_returns_requested_path(tmp_path: Path) -> None:
    requested = str(tmp_path / _ssu_name("AMD_Instinct_MI350X"))

    assert resolve_rocm_device_config_file_path(requested) == requested


def test_ssu_lookup_uses_mi350_oam_config_on_mi350x(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = {"128": {"BLOCK_SIZE_M": 16, "num_warps": 4}}
    (tmp_path / _ssu_name("AMD_Instinct_MI350_OAM")).write_text(json.dumps(table))
    monkeypatch.setattr(mamba_ssm, "_CONFIGS_DIR", str(tmp_path))
    monkeypatch.setattr(mamba_ssm, "get_ssm_device_name", lambda: "AMD_Instinct_MI350X")
    mamba_ssm.get_ssm_configs.cache_clear()
    try:
        configs = mamba_ssm.get_ssm_configs(64, 128, "float32")
        assert configs == {128: {"BLOCK_SIZE_M": 16, "num_warps": 4}}
        assert mamba_ssm.has_static_ssm_configs(64, 128, "float32")
    finally:
        mamba_ssm.get_ssm_configs.cache_clear()
