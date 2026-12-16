# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for RDNA4 (gfx12x) MXFP4 MoE tile constraint switching."""

from __future__ import annotations

import vllm.model_executor.layers.fused_moe.experts.gpt_oss_triton_kernels_moe as mod
import vllm.platforms.rocm as rocm_plat


def test_constrain_gfx12x_tiles_switches_at_decode_threshold(monkeypatch) -> None:
    recorded: list[dict[str, int]] = []
    monkeypatch.setattr(rocm_plat, "on_gfx12x", lambda: True)
    monkeypatch.setattr(
        mod, "update_opt_flags_constraints", lambda cfg: recorded.append(dict(cfg))
    )

    mod._constrain_gfx12x_tiles(64)
    mod._constrain_gfx12x_tiles(mod._GFX12X_DECODE_MAX_ROWS)
    mod._constrain_gfx12x_tiles(mod._GFX12X_DECODE_MAX_ROWS + 1)

    assert recorded == [
        mod._GFX12X_DECODE_TILES,
        mod._GFX12X_DECODE_TILES,
        mod._GFX12X_BATCH_TILES,
    ]


def test_constrain_gfx12x_tiles_noop_off_gfx12x(monkeypatch) -> None:
    recorded: list[dict[str, int]] = []
    monkeypatch.setattr(rocm_plat, "on_gfx12x", lambda: False)
    monkeypatch.setattr(
        mod, "update_opt_flags_constraints", lambda cfg: recorded.append(dict(cfg))
    )

    mod._constrain_gfx12x_tiles(64)
    assert recorded == []
