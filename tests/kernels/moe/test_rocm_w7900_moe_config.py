# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from pathlib import Path

import pytest
import torch

import vllm.model_executor.layers.fused_moe.fused_moe as fused_moe_module
from vllm.model_executor.layers.fused_moe import override_config
from vllm.model_executor.layers.fused_moe.fused_moe import (
    fused_experts,
    get_default_config,
)
from vllm.platforms import current_platform


def _w7900_config_path() -> Path:
    cfg_name = "E=64,N=768,device_name=AMD_Radeon_Pro_W7900_Dual_Slot.json"
    cfg_path = Path(fused_moe_module.__file__).parent / "configs" / cfg_name
    if not cfg_path.is_file():
        cfg_path = (
            Path(__file__).resolve().parents[3]
            / "vllm"
            / "model_executor"
            / "layers"
            / "fused_moe"
            / "configs"
            / cfg_name
        )
    return cfg_path


@pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="ROCm W7900 FusedMoE config uses ROCm-specific waves_per_eu",
)
@torch.inference_mode()
def test_fused_moe_w7900_e64_n768_config():
    """Verify every unique tile in the W7900 E=64,N=768 BF16 config matches defaults."""
    cfg_path = _w7900_config_path()
    assert cfg_path.is_file(), f"Missing tuned config: {cfg_path}"

    raw = json.loads(cfg_path.read_text())
    assert "triton_version" in raw
    entries = {int(k): v for k, v in raw.items() if k != "triton_version"}
    assert len(entries) == 18

    # Deduplicate tile configs, keeping the smallest M key for each unique tile.
    unique_tiles: dict[tuple[tuple[str, int], ...], tuple[int, dict[str, int]]] = {}
    for m_key in sorted(entries):
        cfg = entries[m_key]
        assert "waves_per_eu" in cfg
        sig = tuple(sorted(cfg.items()))
        if sig not in unique_tiles:
            unique_tiles[sig] = (m_key, cfg)

    e, n, k, topk = 64, 768, 2048, 4
    dtype = torch.bfloat16
    torch.manual_seed(42)
    w1 = torch.randn((e, 2 * n, k), device="cuda", dtype=dtype) / 10.0
    w2 = torch.randn((e, k, n), device="cuda", dtype=dtype) / 10.0

    for m_key, cfg in unique_tiles.values():
        m = min(m_key, 256)
        x = torch.randn((m, k), device="cuda", dtype=dtype) / 10.0
        gating = torch.randn((m, e), device="cuda", dtype=torch.float32)
        topk_vals, topk_ids = torch.topk(gating, topk, dim=-1)
        topk_weights = torch.softmax(topk_vals, dim=-1)
        topk_ids = topk_ids.to(torch.int32)

        def_cfg = get_default_config(m, e, n, k, topk, None, None)
        def_cfg.pop("SPLIT_K", None)
        with override_config(def_cfg):
            ref = fused_experts(x, w1, w2, topk_weights, topk_ids)
        with override_config(cfg):
            out = fused_experts(x, w1, w2, topk_weights, topk_ids)

        assert torch.isfinite(out).all()
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
