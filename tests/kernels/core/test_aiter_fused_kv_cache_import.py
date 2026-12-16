# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for AITER fused_kv_cache import path fallback."""

from __future__ import annotations

import sys
import types

import torch

from vllm._aiter_ops import rocm_aiter_ops


def _make_fake_aiter_tree(monkeypatch, use_fusions_path: bool, calls: list[str]):
    aiter_pkg = types.ModuleType("aiter")
    ops_pkg = types.ModuleType("aiter.ops")
    triton_pkg = types.ModuleType("aiter.ops.triton")
    fusions_pkg = types.ModuleType("aiter.ops.triton.fusions")
    kv_mod = types.ModuleType(
        "aiter.ops.triton.fusions.fused_kv_cache"
        if use_fusions_path
        else "aiter.ops.triton.fused_kv_cache"
    )

    def fake_kernel(*args, **kwargs):
        calls.append("fusions" if use_fusions_path else "legacy")

    kv_mod.fused_qk_rope_reshape_and_cache = fake_kernel

    monkeypatch.setitem(sys.modules, "aiter", aiter_pkg)
    monkeypatch.setitem(sys.modules, "aiter.ops", ops_pkg)
    monkeypatch.setitem(sys.modules, "aiter.ops.triton", triton_pkg)
    monkeypatch.setitem(sys.modules, "aiter.ops.triton.fusions", fusions_pkg)
    if use_fusions_path:
        monkeypatch.setitem(
            sys.modules, "aiter.ops.triton.fusions.fused_kv_cache", kv_mod
        )
        monkeypatch.setitem(sys.modules, "aiter.ops.triton.fused_kv_cache", None)
    else:
        monkeypatch.setitem(
            sys.modules, "aiter.ops.triton.fusions.fused_kv_cache", None
        )
        monkeypatch.setitem(sys.modules, "aiter.ops.triton.fused_kv_cache", kv_mod)


def _call_impl():
    t = torch.zeros((2, 4))
    rocm_aiter_ops.triton_rope_and_cache(
        query=t,
        key=t,
        value=t,
        positions=torch.zeros((2,), dtype=torch.int64),
        cos_sin_cache=torch.zeros((2, 4)),
        is_neox=True,
        key_cache=t,
        value_cache=t,
        layer_slot_mapping=torch.zeros((2,), dtype=torch.int64),
        k_scale=torch.ones((1,)),
        v_scale=torch.ones((1,)),
        flash_layout=False,
        apply_scale=False,
    )


def test_fused_qk_rope_uses_fusions_import_path(monkeypatch) -> None:
    calls: list[str] = []
    _make_fake_aiter_tree(monkeypatch, use_fusions_path=True, calls=calls)
    _call_impl()
    assert calls == ["fusions"]


def test_fused_qk_rope_falls_back_to_legacy_import_path(monkeypatch) -> None:
    calls: list[str] = []
    _make_fake_aiter_tree(monkeypatch, use_fusions_path=False, calls=calls)
    _call_impl()
    assert calls == ["legacy"]
