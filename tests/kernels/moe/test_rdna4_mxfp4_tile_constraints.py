# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for RDNA4 (gfx12x) MXFP4 MoE tile constraint switching."""

from __future__ import annotations

import torch

import vllm.model_executor.layers.fused_moe.experts.gpt_oss_triton_kernels_moe as mod
import vllm.platforms.rocm as rocm_plat


def test_constrain_gfx12x_tiles_switches_at_decode_threshold(monkeypatch) -> None:
    recorded: list[dict[str, int]] = []
    monkeypatch.setattr(rocm_plat, "on_gfx12x", lambda: True)
    monkeypatch.setattr(
        mod,
        "update_opt_flags_constraints",
        lambda cfg: recorded.append(dict(cfg)),
        raising=False,
    )

    mod._constrain_gfx12x_tiles(64)
    mod._constrain_gfx12x_tiles(mod._GFX12X_DECODE_MAX_ROWS)
    mod._constrain_gfx12x_tiles(mod._GFX12X_DECODE_MAX_ROWS + 1)

    assert recorded == [
        mod._GFX12X_DECODE_TILES,
        mod._GFX12X_DECODE_TILES,
        mod._GFX12X_BATCH_TILES,
    ]


def test_constrain_gfx12x_tiles_32e_bf16_tiers_and_fallback(monkeypatch) -> None:
    recorded: list[dict[str, int]] = []
    monkeypatch.setattr(rocm_plat, "on_gfx12x", lambda: True)
    monkeypatch.setattr(
        mod,
        "update_opt_flags_constraints",
        lambda cfg: recorded.append(dict(cfg)),
        raising=False,
    )

    for tokens in (1, 128, 129, 192, 193):
        mod._constrain_gfx12x_tiles(
            tokens * 4,
            num_tokens=tokens,
            num_experts=32,
            hidden_dim=3072,
            inter_dim=3072,
            dtype=torch.bfloat16,
            has_expert_map=False,
        )

    assert recorded == [
        mod._GFX12X_32E_DECODE_TILES,
        mod._GFX12X_32E_DECODE_TILES,
        mod._GFX12X_32E_MID_TILES,
        mod._GFX12X_32E_MID_TILES,
        mod._GFX12X_BATCH_TILES,
    ]


def test_constrain_gfx12x_tiles_32e_guards_keep_generic_heuristic(monkeypatch) -> None:
    recorded: list[dict[str, int]] = []
    monkeypatch.setattr(rocm_plat, "on_gfx12x", lambda: True)
    monkeypatch.setattr(
        mod,
        "update_opt_flags_constraints",
        lambda cfg: recorded.append(dict(cfg)),
        raising=False,
    )

    # Guard cases at M=160 (640 rows > 512): each falls back to generic batch tiles.
    guard_cases = [
        {
            "num_experts": 128,
            "hidden_dim": 3072,
            "inter_dim": 3072,
            "dtype": torch.bfloat16,
            "has_expert_map": False,
        },
        {
            "num_experts": 32,
            "hidden_dim": 2880,
            "inter_dim": 3072,
            "dtype": torch.bfloat16,
            "has_expert_map": False,
        },
        {
            "num_experts": 32,
            "hidden_dim": 3072,
            "inter_dim": 3072,
            "dtype": torch.float16,
            "has_expert_map": False,
        },
        {
            "num_experts": 32,
            "hidden_dim": 3072,
            "inter_dim": 3072,
            "dtype": torch.bfloat16,
            "has_expert_map": True,
        },
    ]
    for kwargs in guard_cases:
        mod._constrain_gfx12x_tiles(160 * 4, num_tokens=160, **kwargs)

    assert recorded == [mod._GFX12X_BATCH_TILES] * len(guard_cases)


def test_constrain_gfx12x_tiles_noop_off_gfx12x(monkeypatch) -> None:
    recorded: list[dict[str, int]] = []
    monkeypatch.setattr(rocm_plat, "on_gfx12x", lambda: False)
    monkeypatch.setattr(
        mod,
        "update_opt_flags_constraints",
        lambda cfg: recorded.append(dict(cfg)),
        raising=False,
    )

    mod._constrain_gfx12x_tiles(
        64,
        num_tokens=16,
        num_experts=32,
        hidden_dim=3072,
        inter_dim=3072,
        dtype=torch.bfloat16,
        has_expert_map=False,
    )
    assert recorded == []
