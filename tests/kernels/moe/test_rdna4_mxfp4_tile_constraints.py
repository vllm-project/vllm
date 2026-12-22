# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for RDNA4 (gfx12x) MXFP4 MoE tile constraint switching."""

from __future__ import annotations

import pytest
import torch

import vllm.model_executor.layers.fused_moe.experts.gpt_oss_triton_kernels_moe as mod
import vllm.platforms.rocm as rocm_plat


@pytest.mark.parametrize(
    (
        "num_rows",
        "num_experts",
        "hidden_dim",
        "inter_dim",
        "dtype",
        "has_expert_map",
        "expected",
    ),
    [
        # Generic 128-expert decode/batch switch at 512 rows.
        (
            64,
            128,
            3072,
            3072,
            torch.bfloat16,
            False,
            {"block_m": 16, "block_n": 64, "block_k": 256, "num_warps": 4},
        ),
        (
            512,
            128,
            3072,
            3072,
            torch.bfloat16,
            False,
            {"block_m": 16, "block_n": 64, "block_k": 256, "num_warps": 4},
        ),
        (
            513,
            128,
            3072,
            3072,
            torch.bfloat16,
            False,
            {"block_m": 64, "block_n": 256, "block_k": 64, "num_warps": 8},
        ),
        # 32-expert gpt-oss-20b BF16 tiers (padded 3072 and unpadded 2880).
        (
            4,
            32,
            3072,
            3072,
            torch.bfloat16,
            False,
            {"block_m": 16, "block_n": 64, "block_k": 128, "num_warps": 4},
        ),
        (
            512,
            32,
            2880,
            2880,
            torch.bfloat16,
            False,
            {"block_m": 16, "block_n": 64, "block_k": 128, "num_warps": 4},
        ),
        (
            516,
            32,
            3072,
            3072,
            torch.bfloat16,
            False,
            {"block_m": 32, "block_n": 64, "block_k": 128, "num_warps": 4},
        ),
        (
            768,
            32,
            2880,
            2880,
            torch.bfloat16,
            False,
            {"block_m": 32, "block_n": 64, "block_k": 128, "num_warps": 4},
        ),
        (
            772,
            32,
            3072,
            3072,
            torch.bfloat16,
            False,
            {"block_m": 64, "block_n": 256, "block_k": 64, "num_warps": 8},
        ),
        # Guards: fp16, expert_map, or non-20b dims fall back to generic batch tiles.
        (
            640,
            32,
            3072,
            3072,
            torch.float16,
            False,
            {"block_m": 64, "block_n": 256, "block_k": 64, "num_warps": 8},
        ),
        (
            640,
            32,
            3072,
            3072,
            torch.bfloat16,
            True,
            {"block_m": 64, "block_n": 256, "block_k": 64, "num_warps": 8},
        ),
        (
            640,
            32,
            4096,
            3072,
            torch.bfloat16,
            False,
            {"block_m": 64, "block_n": 256, "block_k": 64, "num_warps": 8},
        ),
    ],
)
def test_select_gfx12x_tiles_table(
    num_rows: int,
    num_experts: int,
    hidden_dim: int,
    inter_dim: int,
    dtype: torch.dtype,
    has_expert_map: bool,
    expected: dict[str, int],
) -> None:
    assert (
        mod._select_gfx12x_tiles(
            num_rows,
            num_experts=num_experts,
            hidden_dim=hidden_dim,
            inter_dim=inter_dim,
            dtype=dtype,
            has_expert_map=has_expert_map,
        )
        == expected
    )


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
        num_experts=32,
        hidden_dim=3072,
        inter_dim=3072,
        dtype=torch.bfloat16,
        has_expert_map=False,
    )
    assert recorded == []


def test_monolithic_forward_preserves_expert_map_guard(monkeypatch) -> None:
    """Monolithic forward remaps expert_map early and passes expert_map=None
    downstream; tile selection must still see that an expert_map was present
    and fall back to the generic batch tiles without remapping twice."""
    import sys
    import types

    recorded: list[dict[str, int]] = []
    seen_routing_ids: list[torch.Tensor] = []

    monkeypatch.setattr(rocm_plat, "on_gfx12x", lambda: True)
    monkeypatch.setattr(mod, "triton_kernels_version", "3.8")
    monkeypatch.setattr(mod, "_constrain_cdna_tiles", lambda _rows, _e: None)
    monkeypatch.setattr(
        mod,
        "update_opt_flags_constraints",
        lambda cfg: recorded.append(dict(cfg)),
        raising=False,
    )

    class _FakeRoutingData:
        ragged = None
        gather_tok = None
        gate_scal = None

    def _fake_make_routing_data(topk_ids, topk_weights, num_experts):
        seen_routing_ids.append(topk_ids.clone())
        return _FakeRoutingData(), None, None

    def _fake_topk(logits, topk, apply_softmax=True):
        vals, indx = torch.topk(logits, k=topk, dim=-1)
        return vals, indx, None

    fake_topk_mod = types.ModuleType("triton_kernels.topk")
    fake_topk_mod.topk = _fake_topk
    monkeypatch.setitem(sys.modules, "triton_kernels.topk", fake_topk_mod)

    class _DummySwiglu:
        swiglu_fn = staticmethod(lambda x: x)

    fake_tk = types.SimpleNamespace(swiglu=_DummySwiglu())
    monkeypatch.setattr(mod, "triton_kernels", fake_tk, raising=False)
    monkeypatch.setattr(mod, "FusedActivation", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(mod, "FnSpecs", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(mod, "make_routing_data", _fake_make_routing_data)

    class _StopAfterConstraints(RuntimeError):
        pass

    def _stop_on_matmul(*_args, **_kwargs):
        raise _StopAfterConstraints()

    monkeypatch.setattr(mod, "matmul", _stop_on_matmul, raising=False)

    M, K, inter_dim, topk = 160, 3072, 3072, 4
    hidden_states = torch.zeros((M, K), dtype=torch.bfloat16)
    w1 = types.SimpleNamespace(shape=(32, K, inter_dim * 2))
    w2 = types.SimpleNamespace(shape=(32, inter_dim, K))
    quant_cfg = types.SimpleNamespace(
        w1_bias=None,
        w2_bias=None,
        w1_precision=None,
        w2_precision=None,
    )

    # Case 1: EP with 64 global experts mapped to 32 local experts (32..63 -> -1).
    expert_map = torch.full((64,), -1, dtype=torch.int32)
    expert_map[:32] = torch.arange(32, dtype=torch.int32)
    gating_ep = torch.zeros((M, 64), dtype=torch.float32)
    gating_ep[:, 32:36] = 10.0  # force global IDs 32..35 -> remapped to -1

    with pytest.raises(_StopAfterConstraints):
        mod.triton_kernel_moe_forward(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            gating_output=gating_ep,
            topk=topk,
            renormalize=False,
            quant_config=quant_cfg,
            global_num_experts=64,
            expert_map=expert_map,
        )

    assert seen_routing_ids and torch.all(seen_routing_ids[0] == -1)
    assert recorded == [mod._GFX12X_BATCH_TILES]

    # Case 2: Non-EP 32-expert monolithic call at M=160 still takes the 32E mid tier.
    recorded.clear()
    gating_no_ep = torch.zeros((M, 32), dtype=torch.float32)
    with pytest.raises(_StopAfterConstraints):
        mod.triton_kernel_moe_forward(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            gating_output=gating_no_ep,
            topk=topk,
            renormalize=False,
            quant_config=quant_cfg,
            global_num_experts=32,
            expert_map=None,
        )

    assert recorded == [mod._GFX12X_32E_MID_TILES]
