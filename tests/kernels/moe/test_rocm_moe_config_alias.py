# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for ROCm device-name fallback aliases in Triton MoE config lookup."""

import json
from pathlib import Path
from typing import Any

import pytest

import vllm.model_executor.layers.fused_moe.fused_moe as fused_moe

_SHIPPED_CONFIGS_DIR = Path(fused_moe._DEFAULT_CONFIG_FOLDER)


def _load_shipped_json(filename: str) -> dict[int, Any]:
    data = json.loads((_SHIPPED_CONFIGS_DIR / filename).read_text())
    data.pop("triton_version", None)
    return {int(k): v for k, v in data.items()}


def _write_cfg(directory: Path, filename: str, block_m: int, block_n: int = 64) -> dict:
    payload = {
        "64": {
            "BLOCK_SIZE_M": block_m,
            "BLOCK_SIZE_N": block_n,
            "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 1,
            "num_warps": 4,
            "num_stages": 2,
        }
    }
    (directory / filename).write_text(json.dumps(payload))
    return {64: payload["64"]}


@pytest.fixture(autouse=True)
def _clean_moe_config_state(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(fused_moe.envs, "VLLM_TUNED_CONFIG_FOLDER", None, raising=False)
    monkeypatch.setattr(fused_moe.envs, "VLLM_BATCH_INVARIANT", False, raising=False)
    fused_moe.get_moe_configs.cache_clear()
    yield
    fused_moe.get_moe_configs.cache_clear()


def _set_device(monkeypatch: pytest.MonkeyPatch, device_name: str) -> None:
    monkeypatch.setattr(fused_moe, "get_device_name_as_file_name", lambda: device_name)
    fused_moe.get_moe_configs.cache_clear()


# ---------------------------------------------------------------------------
# Integration tests against shipped configs
# ---------------------------------------------------------------------------


def test_mi325x_resolves_shipped_mi325_oam_fp8_block_configs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_device(monkeypatch, "AMD_Instinct_MI325X")

    # Canonical filename stays AMD_Instinct_MI325X for benchmark/tuning scripts.
    assert fused_moe.get_config_file_name(256, 512, "fp8_w8a8", [128, 128]) == (
        "E=256,N=512,device_name=AMD_Instinct_MI325X,"
        "dtype=fp8_w8a8,block_shape=[128,128].json"
    )

    expected_n512 = _load_shipped_json(
        "E=256,N=512,device_name=AMD_Instinct_MI325_OAM,"
        "dtype=fp8_w8a8,block_shape=[128,128].json"
    )
    resolved_n512 = fused_moe.get_moe_configs(256, 512, "fp8_w8a8", 128, 128)
    assert resolved_n512 == expected_n512

    # High-concurrency decode shapes (M > 64) must receive the tuned BM=16
    # config instead of falling back to the untuned BM=64 default heuristic.
    cfg_m96 = fused_moe.try_get_optimal_moe_config(
        (256, 1024, 2048),
        (256, 2048, 512),
        top_k=8,
        dtype="fp8_w8a8",
        M=96,
        block_shape=[128, 128],
    )
    assert cfg_m96 == expected_n512[96]
    assert cfg_m96["BLOCK_SIZE_M"] == 16
    assert cfg_m96["BLOCK_SIZE_N"] == 32

    cfg_m128 = fused_moe.try_get_optimal_moe_config(
        (256, 1024, 2048),
        (256, 2048, 512),
        top_k=8,
        dtype="fp8_w8a8",
        M=128,
        block_shape=[128, 128],
    )
    assert cfg_m128 == expected_n512[128]
    assert cfg_m128["BLOCK_SIZE_M"] == 16

    expected_n1024 = _load_shipped_json(
        "E=256,N=1024,device_name=AMD_Instinct_MI325_OAM,"
        "dtype=fp8_w8a8,block_shape=[128,128].json"
    )
    assert fused_moe.get_moe_configs(256, 1024, "fp8_w8a8", 128, 128) == expected_n1024


def test_shipped_exact_and_alias_integration(monkeypatch: pytest.MonkeyPatch) -> None:
    # Exact matches win when distinct shipped configs exist for MI300X vs MI325X.
    expected_mi300x = _load_shipped_json(
        "E=256,N=256,device_name=AMD_Instinct_MI300X,"
        "dtype=fp8_w8a8,block_shape=[128,128].json"
    )
    expected_mi325x = _load_shipped_json(
        "E=256,N=256,device_name=AMD_Instinct_MI325X,"
        "dtype=fp8_w8a8,block_shape=[128,128].json"
    )
    assert expected_mi300x != expected_mi325x

    _set_device(monkeypatch, "AMD_Instinct_MI300X")
    assert fused_moe.get_moe_configs(256, 256, "fp8_w8a8", 128, 128) == expected_mi300x

    _set_device(monkeypatch, "AMD_Instinct_MI325X")
    assert fused_moe.get_moe_configs(256, 256, "fp8_w8a8", 128, 128) == expected_mi325x

    # MI325_OAM prefers MI325X over MI300X when both exist (E=32,N=4096).
    expected_e32_mi325x = _load_shipped_json(
        "E=32,N=4096,device_name=AMD_Instinct_MI325X,dtype=fp8_w8a8.json"
    )
    expected_e32_mi300x = _load_shipped_json(
        "E=32,N=4096,device_name=AMD_Instinct_MI300X,dtype=fp8_w8a8.json"
    )
    assert expected_e32_mi325x != expected_e32_mi300x
    _set_device(monkeypatch, "AMD_Instinct_MI325_OAM")
    assert fused_moe.get_moe_configs(32, 4096, "fp8_w8a8") == expected_e32_mi325x

    # Reverse CDNA4 OAM -> X alias resolves shipped MI350X nvfp4_emulation file.
    expected_mi350x_nvfp4 = _load_shipped_json(
        "E=128,N=384,device_name=AMD_Instinct_MI350X,dtype=nvfp4_emulation.json"
    )
    _set_device(monkeypatch, "AMD_Instinct_MI350_OAM")
    assert fused_moe.get_moe_configs(128, 384, "nvfp4_emulation") == (
        expected_mi350x_nvfp4
    )

    # Unrelated GPUs keep their own shipped configs and H200 normalization.
    expected_mi325_n512 = _load_shipped_json(
        "E=256,N=512,device_name=AMD_Instinct_MI325_OAM,"
        "dtype=fp8_w8a8,block_shape=[128,128].json"
    )
    _set_device(monkeypatch, "AMD_Radeon_8060S")
    expected_8060s = _load_shipped_json(
        "E=256,N=512,device_name=AMD_Radeon_8060S,"
        "dtype=fp8_w8a8,block_shape=[128,128].json"
    )
    assert expected_8060s != expected_mi325_n512
    assert fused_moe.get_moe_configs(256, 512, "fp8_w8a8", 128, 128) == expected_8060s

    _set_device(monkeypatch, "NVIDIA_B200")
    expected_b200 = _load_shipped_json(
        "E=256,N=512,device_name=NVIDIA_B200,dtype=fp8_w8a8,block_shape=[128,128].json"
    )
    assert expected_b200 != expected_mi325_n512
    assert fused_moe.get_moe_configs(256, 512, "fp8_w8a8", 128, 128) == expected_b200

    _set_device(monkeypatch, "NVIDIA_H200_SXM")
    expected_h200 = _load_shipped_json(
        "E=256,N=512,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128,128].json"
    )
    expected_h200_down = _load_shipped_json(
        "E=256,N=512,device_name=NVIDIA_H200,"
        "dtype=fp8_w8a8,block_shape=[128,128]_down.json"
    )
    assert expected_h200 != expected_mi325_n512
    assert fused_moe.get_moe_configs(256, 512, "fp8_w8a8", 128, 128) == expected_h200
    assert (
        fused_moe.get_moe_configs(256, 512, "fp8_w8a8", 128, 128, down_moe=True)
        == expected_h200_down
    )


# ---------------------------------------------------------------------------
# Isolated unit tests (independent of future additions to shipped configs/)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "device_name",
    [
        "AMD_Instinct_MI325X",
        "AMD_Instinct_MI325_OAM",
        "AMD_Instinct_MI325X_VF",
        "AMD_Instinct_MI300X",
        "AMD_Instinct_MI300X_HF",
        "AMD_Instinct_MI300X_VF",
    ],
)
def test_gfx942_equivalents_resolve_isolated_mi325_oam(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    device_name: str,
) -> None:
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    monkeypatch.setattr(fused_moe, "_DEFAULT_CONFIG_FOLDER", str(bundled))
    expected = _write_cfg(
        bundled,
        "E=256,N=512,device_name=AMD_Instinct_MI325_OAM,"
        "dtype=fp8_w8a8,block_shape=[128,128].json",
        block_m=16,
        block_n=32,
    )
    _set_device(monkeypatch, device_name)
    assert fused_moe.get_moe_configs(256, 512, "fp8_w8a8", 128, 128) == expected


@pytest.mark.parametrize(
    ("primary_device", "alias_device"),
    [
        ("AMD_Instinct_MI325X", "AMD_Instinct_MI300X"),
        ("AMD_Instinct_MI300X", "AMD_Instinct_MI325X"),
        ("AMD_Instinct_MI325_OAM", "AMD_Instinct_MI325X"),
        ("AMD_Instinct_MI350X", "AMD_Instinct_MI350_OAM"),
        ("AMD_Instinct_MI350_OAM", "AMD_Instinct_MI350X"),
        ("AMD_Instinct_MI355X", "AMD_Instinct_MI355_OAM"),
        ("AMD_Instinct_MI355_OAM", "AMD_Instinct_MI355X"),
    ],
)
def test_isolated_bidirectional_rocm_aliases(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    primary_device: str,
    alias_device: str,
) -> None:
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    monkeypatch.setattr(fused_moe, "_DEFAULT_CONFIG_FOLDER", str(bundled))
    expected = _write_cfg(
        bundled,
        f"E=160,N=384,device_name={alias_device},dtype=fp8_w8a8.json",
        block_m=16,
        block_n=64,
    )
    _set_device(monkeypatch, primary_device)
    assert fused_moe.get_moe_configs(160, 384, "fp8_w8a8") == expected


@pytest.mark.parametrize(
    "device_name",
    [
        "NVIDIA_H100_80GB_HBM3",
        "NVIDIA_H200_SXM",
        "NVIDIA_B200",
        "NVIDIA_A100-SXM4-80GB",
        "AMD_Instinct_MI308X",
        "AMD_Instinct_MI300A",
        "AMD_Instinct_MI350X",
        "AMD_Instinct_MI350_OAM",
        "AMD_Instinct_MI355X",
        "AMD_Instinct_MI355_OAM",
        "AMD_Instinct_MI350P",
        "AMD_Radeon_8060S",
    ],
)
def test_unrelated_and_non_equivalent_gpus_do_not_alias_mi325_oam(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    device_name: str,
) -> None:
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    monkeypatch.setattr(fused_moe, "_DEFAULT_CONFIG_FOLDER", str(bundled))
    _write_cfg(
        bundled,
        "E=256,N=512,device_name=AMD_Instinct_MI325_OAM,"
        "dtype=fp8_w8a8,block_shape=[128,128].json",
        block_m=16,
        block_n=32,
    )
    _set_device(monkeypatch, device_name)
    assert fused_moe.get_moe_configs(256, 512, "fp8_w8a8", 128, 128) is None


def test_precedence_matrix_exact_alias_and_user_folder(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    bundled = tmp_path / "bundled"
    user_dir = tmp_path / "user"
    bundled.mkdir()
    user_dir.mkdir()
    monkeypatch.setattr(fused_moe, "_DEFAULT_CONFIG_FOLDER", str(bundled))

    fname_exact = (
        "E=256,N=512,device_name=AMD_Instinct_MI325X,"
        "dtype=fp8_w8a8,block_shape=[128,128].json"
    )
    fname_oam = (
        "E=256,N=512,device_name=AMD_Instinct_MI325_OAM,"
        "dtype=fp8_w8a8,block_shape=[128,128].json"
    )
    fname_mi300x = (
        "E=256,N=512,device_name=AMD_Instinct_MI300X,"
        "dtype=fp8_w8a8,block_shape=[128,128].json"
    )

    bundled_oam = _write_cfg(bundled, fname_oam, block_m=16, block_n=32)
    user_mi300x = _write_cfg(user_dir, fname_mi300x, block_m=16, block_n=128)

    monkeypatch.setattr(
        fused_moe.envs, "VLLM_TUNED_CONFIG_FOLDER", str(user_dir), raising=False
    )
    _set_device(monkeypatch, "AMD_Instinct_MI325X")

    # 1. Closer bundled alias (MI325_OAM) beats lower-priority SKU (MI300X)
    #    in a shared VLLM_TUNED_CONFIG_FOLDER.
    assert fused_moe.get_moe_configs(256, 512, "fp8_w8a8", 128, 128) == bundled_oam
    assert user_mi300x != bundled_oam

    # 2. User alias (MI325_OAM) beats bundled alias (MI325_OAM) when no exact
    #    MI325X file exists anywhere.
    user_oam = _write_cfg(user_dir, fname_oam, block_m=32, block_n=32)
    fused_moe.get_moe_configs.cache_clear()
    assert fused_moe.get_moe_configs(256, 512, "fp8_w8a8", 128, 128) == user_oam

    # 3. Bundled exact match (MI325X) beats user alias (MI325_OAM).
    bundled_exact = _write_cfg(bundled, fname_exact, block_m=32, block_n=64)
    fused_moe.get_moe_configs.cache_clear()
    assert fused_moe.get_moe_configs(256, 512, "fp8_w8a8", 128, 128) == bundled_exact

    # 4. User exact match (MI325X) beats bundled exact match and all aliases.
    user_exact = _write_cfg(user_dir, fname_exact, block_m=64, block_n=64)
    fused_moe.get_moe_configs.cache_clear()
    assert fused_moe.get_moe_configs(256, 512, "fp8_w8a8", 128, 128) == user_exact


def test_down_moe_alias_and_batch_invariant(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    monkeypatch.setattr(fused_moe, "_DEFAULT_CONFIG_FOLDER", str(bundled))
    expected_down = _write_cfg(
        bundled,
        "E=256,N=512,device_name=AMD_Instinct_MI325_OAM,"
        "dtype=fp8_w8a8,block_shape=[128,128]_down.json",
        block_m=16,
        block_n=64,
    )
    _set_device(monkeypatch, "AMD_Instinct_MI325X")
    assert (
        fused_moe.get_moe_configs(256, 512, "fp8_w8a8", 128, 128, down_moe=True)
        == expected_down
    )

    monkeypatch.setattr(fused_moe.envs, "VLLM_BATCH_INVARIANT", True, raising=False)
    fused_moe.get_moe_configs.cache_clear()
    assert (
        fused_moe.get_moe_configs(256, 512, "fp8_w8a8", 128, 128, down_moe=True) is None
    )
