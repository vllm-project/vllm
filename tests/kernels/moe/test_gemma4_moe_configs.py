# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Gemma 4 MoE configurations, fallbacks, and tile invariants."""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path
from unittest.mock import patch

from vllm.model_executor.layers.fused_moe.fused_moe import (
    get_candidate_device_names,
    get_config_file_name,
    get_default_config,
    get_moe_configs,
    try_get_optimal_moe_config,
)


class TestGemma4MoEConfigs:
    """Test suite for Gemma 4 26B-A4B MoE configurations and invariants."""

    def test_candidate_device_names_hierarchy(self) -> None:
        """Verify device family fallback candidates across supported families."""
        # Vera Rubin (VR200 / VR NVL72, sm_107)
        vr_nvl = get_candidate_device_names("NVIDIA_VR_NVL72")
        assert vr_nvl == ["NVIDIA_VR_NVL72"]

        vr200 = get_candidate_device_names("NVIDIA_VR200")
        assert vr200[0] == "NVIDIA_VR200"
        assert "NVIDIA_VR_NVL72" in vr200

        # Datacenter Blackwell Ultra (GB300 / B300, sm_103)
        gb300 = get_candidate_device_names("NVIDIA_GB300")
        assert gb300[0] == "NVIDIA_GB300"
        assert "NVIDIA_B300_SXM6_AC" in gb300

        b300 = get_candidate_device_names("NVIDIA_B300_SXM6_AC")
        assert b300[0] == "NVIDIA_B300_SXM6_AC"
        assert "NVIDIA_GB300" in b300

        # Datacenter Blackwell (GB200 / B200, sm_100)
        gb200 = get_candidate_device_names("NVIDIA_GB200")
        assert gb200[0] == "NVIDIA_GB200"
        assert "NVIDIA_B200" in gb200

        b200 = get_candidate_device_names("NVIDIA_B200")
        assert b200[0] == "NVIDIA_B200"
        assert "NVIDIA_GB200" in b200

        # Workstation/Server Blackwell (RTX PRO 6000 Blackwell, sm_120)
        rtx6000_ws = get_candidate_device_names(
            "NVIDIA_RTX_PRO_6000_Blackwell_Workstation_Edition"
        )
        assert rtx6000_ws[0] == "NVIDIA_RTX_PRO_6000_Blackwell_Workstation_Edition"
        assert "NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition" in rtx6000_ws

        # Hopper (H200 / H100 / H800, sm_90)
        h200_cand = get_candidate_device_names("NVIDIA_H200")
        assert h200_cand[0] == "NVIDIA_H200"
        assert "NVIDIA_H100_80GB_HBM3" in h200_cand

        h200_nvl = get_candidate_device_names("NVIDIA_H200_NVL")
        assert "NVIDIA_H200" in h200_nvl
        assert "NVIDIA_H100_80GB_HBM3" in h200_nvl

        h100_pcie = get_candidate_device_names("NVIDIA_H100_PCIe")
        assert h100_pcie[0] == "NVIDIA_H100_PCIe"
        assert "NVIDIA_H100_80GB_HBM3" in h100_pcie

        h800 = get_candidate_device_names("NVIDIA_H800")
        assert h800[0] == "NVIDIA_H800"
        assert "NVIDIA_H100_80GB_HBM3" in h800

        # Ampere (A100 / A800, sm_80)
        a100_pcie = get_candidate_device_names("NVIDIA_A100-PCIE-40GB")
        assert a100_pcie[0] == "NVIDIA_A100-PCIE-40GB"
        assert "NVIDIA_A100-SXM4-80GB" in a100_pcie

        a800 = get_candidate_device_names("NVIDIA_A800-SXM4-80GB")
        assert a800[0] == "NVIDIA_A800-SXM4-80GB"
        assert "NVIDIA_A100-SXM4-80GB" in a800

        # Untested/unbundled GPUs do not cross-family fallback
        assert get_candidate_device_names("NVIDIA_L40S") == ["NVIDIA_L40S"]
        assert get_candidate_device_names("NVIDIA_H20") == ["NVIDIA_H20"]
        assert get_candidate_device_names("AMD_Instinct_MI300X") == [
            "AMD_Instinct_MI300X"
        ]

    def test_get_config_file_name_normalization(self) -> None:
        """Verify config file naming handles device normalization."""
        fn = get_config_file_name(128, 704, "bf16", device_name="NVIDIA_H200")
        assert fn == "E=128,N=704,device_name=NVIDIA_H200,dtype=bf16.json"

        fn_h200_variant = get_config_file_name(
            128, 352, None, device_name="NVIDIA_H200_NVL"
        )
        assert fn_h200_variant == "E=128,N=352,device_name=NVIDIA_H200.json"

        fn_block = get_config_file_name(
            128,
            176,
            "fp8_w8a8",
            block_shape=[128, 128],
            device_name="NVIDIA_A100-SXM4-80GB",
        )
        expected_fn = (
            "E=128,N=176,device_name=NVIDIA_A100-SXM4-80GB,"
            "dtype=fp8_w8a8,block_shape=[128,128].json"
        )
        assert fn_block == expected_fn

    def test_get_moe_configs_lookup(self) -> None:
        """Verify get_moe_configs lookup, family fallback, and untested fallback."""
        # Direct lookup across all 5 hardware-verified architectures and family aliases
        bf16_devices = (
            "NVIDIA_A100-SXM4-80GB",
            "NVIDIA_A800-SXM4-80GB",
            "NVIDIA_H100_80GB_HBM3",
            "NVIDIA_H200",
            "NVIDIA_GB200",
            "NVIDIA_B200",
            "NVIDIA_GB300",
            "NVIDIA_B300_SXM6_AC",
            "NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition",
            "NVIDIA_RTX_PRO_6000_Blackwell_Workstation_Edition",
            "NVIDIA_VR_NVL72",
            "NVIDIA_VR200",
        )
        for device in bf16_devices:
            get_moe_configs.cache_clear()
            with patch(
                "vllm.model_executor.layers.fused_moe.fused_moe.get_device_name_as_file_name",
                return_value=device,
            ):
                for n in (704, 352, 176, 88):
                    cfg = get_moe_configs(128, n, None)
                    assert cfg is not None, (
                        f"Expected BF16 config for {device} E=128, N={n}"
                    )
                    assert 1 in cfg
                    assert 2048 in cfg
                    assert "BLOCK_SIZE_M" in cfg[1]
                    assert "BLOCK_SIZE_N" in cfg[1]
                    assert "BLOCK_SIZE_K" in cfg[1]

        fp8_devices = (
            "NVIDIA_H100_80GB_HBM3",
            "NVIDIA_H200",
            "NVIDIA_GB200",
            "NVIDIA_B200",
            "NVIDIA_GB300",
            "NVIDIA_B300_SXM6_AC",
            "NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition",
            "NVIDIA_RTX_PRO_6000_Blackwell_Workstation_Edition",
            "NVIDIA_VR_NVL72",
            "NVIDIA_VR200",
        )
        for device in fp8_devices:
            get_moe_configs.cache_clear()
            with patch(
                "vllm.model_executor.layers.fused_moe.fused_moe.get_device_name_as_file_name",
                return_value=device,
            ):
                for n in (704, 352, 176, 88):
                    cfg = get_moe_configs(128, n, "fp8_w8a8")
                    assert cfg is not None, (
                        f"Expected FP8 config for {device} E=128, N={n}"
                    )
                    assert 1 in cfg
                    assert 4096 in cfg

        # Untested GPUs (e.g. Ada / AMD ROCm) have no Gemma 4 E=128 JSONs and must
        # fall back to the E >= 64 get_default_config heuristic.
        for untested_device in ("NVIDIA_L40S", "AMD_Instinct_MI300X"):
            get_moe_configs.cache_clear()
            with patch(
                "vllm.model_executor.layers.fused_moe.fused_moe.get_device_name_as_file_name",
                return_value=untested_device,
            ):
                assert get_moe_configs(128, 704, None) is None
                optimal_cfg = try_get_optimal_moe_config(
                    w1_shape=(128, 1408, 2816),
                    w2_shape=(128, 2816, 704),
                    top_k=8,
                    dtype=None,
                    M=128,
                )
                expected_default = get_default_config(
                    M=128, E=128, N=704, K=2816, topk=8, dtype=None
                )
                assert optimal_cfg == expected_default
        get_moe_configs.cache_clear()

    def test_get_default_config_gemma4_moe(self) -> None:
        """Verify default heuristic for E=128, topk=8 across Gemma 4 shapes."""
        # TP8 N=88, M=128: must use conservative tile preventing register spills
        cfg_tp8_m128 = get_default_config(
            M=128, E=128, N=88, K=2816, topk=8, dtype=None
        )
        assert cfg_tp8_m128["BLOCK_SIZE_N"] <= 64
        assert cfg_tp8_m128["BLOCK_SIZE_K"] == 64
        assert cfg_tp8_m128["GROUP_SIZE_M"] == 1

        # M <= 256 for E=128: tokens_per_expert <= 16, must use GROUP_SIZE_M == 1
        for m in (1, 4, 16, 64, 128, 256):
            cfg = get_default_config(M=m, E=128, N=704, K=2816, topk=8, dtype=None)
            assert cfg["GROUP_SIZE_M"] == 1

        # Small expert count (E=8, topk=2) must preserve exact upstream behavior
        cfg_e8_m1 = get_default_config(M=1, E=8, N=1024, K=2048, topk=2, dtype=None)
        assert cfg_e8_m1["BLOCK_SIZE_M"] == 16
        assert cfg_e8_m1["BLOCK_SIZE_N"] == 64
        assert cfg_e8_m1["BLOCK_SIZE_K"] == 128
        assert cfg_e8_m1["GROUP_SIZE_M"] == 1

        cfg_e8_m128 = get_default_config(M=128, E=8, N=1024, K=2048, topk=2, dtype=None)
        assert cfg_e8_m128["BLOCK_SIZE_M"] == 64
        assert cfg_e8_m128["BLOCK_SIZE_N"] == 128
        assert cfg_e8_m128["BLOCK_SIZE_K"] == 64

        cfg_e8_m1024 = get_default_config(
            M=1024, E=8, N=1024, K=2048, topk=2, dtype=None
        )
        assert cfg_e8_m1024["GROUP_SIZE_M"] == 1

        # E=64, topk=16, M=128: 64x128 tile must set num_warps=8 to avoid spilling
        cfg_e64_m128 = get_default_config(
            M=128, E=64, N=704, K=2816, topk=16, dtype=None
        )
        assert cfg_e64_m128["BLOCK_SIZE_M"] == 64
        assert cfg_e64_m128["BLOCK_SIZE_N"] == 128
        assert cfg_e64_m128["num_warps"] == 8

    def test_pr3_json_invariants(self) -> None:
        """Verify tile invariants across all hardware-verified Gemma 4 JSON configs."""
        upstream_files = {
            "E=128,N=704,device_name=NVIDIA_B200,dtype=fp8_w8a8.json",
            "E=128,N=704,device_name=NVIDIA_H100_80GB_HBM3,dtype=fp8_w8a8.json",
            (
                "E=128,N=704,device_name="
                "NVIDIA_RTX_PRO_6000_Blackwell_Workstation_Edition,"
                "dtype=fp8_w8a8.json"
            ),
            "E=128,N=352,device_name=NVIDIA_H100_80GB_HBM3,dtype=fp8_w8a8.json",
        }
        verified_devices = {
            "NVIDIA_A100-SXM4-80GB",
            "NVIDIA_H100_80GB_HBM3",
            "NVIDIA_GB200",
            "NVIDIA_GB300",
            "NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition",
            "NVIDIA_VR_NVL72",
        }
        datacenter_sm10x_devices = {
            "NVIDIA_GB200",
            "NVIDIA_GB300",
            "NVIDIA_VR_NVL72",
        }

        configs_dir = (
            Path(__file__).resolve().parent.parent.parent.parent
            / "vllm/model_executor/layers/fused_moe/configs"
        )
        all_candidates = []
        for n in (704, 352, 176, 88):
            all_candidates.extend(glob.glob(str(configs_dir / f"E=128,N={n},*.json")))

        files = [
            fp for fp in all_candidates if os.path.basename(fp) not in upstream_files
        ]
        # 4 A100 + 6 new H100 + 8 GB200 + 8 GB300 + 8 RTX PRO 6000 + 8 VR200
        # = 42 new files (+ 2 modified upstream H100 FP8 = 44 verified files)
        assert len(files) == 42, (
            f"Expected 42 new hardware-verified config files, found {len(files)}"
        )
        assert not any("block_shape=[128,128]" in fp for fp in all_candidates), (
            "Unreachable block_shape=[128,128] configs should not exist for "
            "N in (704, 352, 176, 88) (not divisible by 128)"
        )

        for fp in files:
            fn = os.path.basename(fp)
            device_part = fn.split("device_name=", 1)[1].split(",", 1)[0]
            device_name = device_part.removesuffix(".json")
            assert device_name in verified_devices, (
                f"Unexpected unverified config file {fn}"
            )
            is_n88 = "N=88," in fn
            is_dc_sm10x = device_name in datacenter_sm10x_devices
            with open(fp) as f:
                data = json.load(f)

            for key, tile in data.items():
                if key == "triton_version":
                    continue
                m_val = int(key)
                # Datacenter Blackwell/Rubin (sm_100/103/107, 228 KB SMEM) supports
                # BN=256; Ampere/Hopper/sm_120 (99 KB SMEM) keep BN <= 128.
                max_bn = 256 if is_dc_sm10x else 128
                assert tile["BLOCK_SIZE_N"] <= max_bn, (
                    f"File {fn} key {key} has "
                    f"BLOCK_SIZE_N={tile['BLOCK_SIZE_N']} > {max_bn}"
                )
                # On N=88 decode (M <= 256), BLOCK_SIZE_N <= 64 avoids wasted columns
                # in GEMM1 (2*N = 176); large-M prefill can widen BN for GEMM2 (K=2816).
                if is_n88 and m_val <= 256:
                    assert tile["BLOCK_SIZE_N"] <= 64, (
                        f"File {fn} key {key} has "
                        f"BLOCK_SIZE_N={tile['BLOCK_SIZE_N']} > 64 for N=88 decode"
                    )
                # Invariant: num_stages >= 2
                assert tile["num_stages"] >= 2, (
                    f"File {fn} key {key} has num_stages={tile['num_stages']} < 2"
                )
                # Invariant: on Ampere (A100) for M="256", BLOCK_SIZE_M <= 32
                # and GROUP_SIZE_M == 1 to prevent occupancy collapse
                if key == "256" and device_name.startswith("NVIDIA_A100"):
                    assert tile["BLOCK_SIZE_M"] <= 32, (
                        f"File {fn} key {key} has "
                        f"BLOCK_SIZE_M={tile['BLOCK_SIZE_M']} > 32"
                    )
                    assert tile["GROUP_SIZE_M"] == 1, (
                        f"File {fn} key {key} has "
                        f"GROUP_SIZE_M={tile['GROUP_SIZE_M']} != 1"
                    )
                # Invariant: on Ampere/Hopper/sm_120, large tiles need num_warps >= 8
                # (Datacenter Blackwell/Rubin tcgen05 uses 4 warps on large tiles).
                if not is_dc_sm10x:
                    bm = tile["BLOCK_SIZE_M"]
                    bn = tile["BLOCK_SIZE_N"]
                    bk = tile["BLOCK_SIZE_K"]
                    if (
                        bm * bn >= 8192
                        or (bn == 128 and bk == 128)
                        or (bm == 64 and bk == 128)
                    ):
                        assert tile["num_warps"] >= 8, (
                            f"File {fn} key {key} with tile ({bm},{bn},{bk}) "
                            f"has num_warps={tile['num_warps']} < 8"
                        )
