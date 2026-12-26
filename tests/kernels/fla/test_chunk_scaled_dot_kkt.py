# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared-memory gating of FLA chunk_scaled_dot_kkt autotune configs."""

from __future__ import annotations

import importlib.util

import pytest

from vllm.third_party.flash_linear_attention.ops import (
    chunk_scaled_dot_kkt,
)
from vllm.third_party.flash_linear_attention.ops import (
    utils as fla_utils,
)
from vllm.triton_utils import HAS_TRITON


def _load_kkt_module(
    monkeypatch: pytest.MonkeyPatch,
    *,
    has_large_smem: bool,
    is_cdna3: bool,
):
    """Evaluate chunk_scaled_dot_kkt in isolation without mutating the live module."""
    monkeypatch.setattr(
        fla_utils, "check_shared_mem", lambda *args, **kwargs: has_large_smem
    )
    monkeypatch.setattr(fla_utils, "is_cdna3", is_cdna3)
    spec = importlib.util.spec_from_file_location(
        "vllm.third_party.flash_linear_attention.ops._test_chunk_scaled_dot_kkt",
        chunk_scaled_dot_kkt.__file__,
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _autotuner_configs(mod):
    fn = mod.chunk_scaled_dot_kkt_fwd_kernel
    while not hasattr(fn, "configs"):
        fn = getattr(fn, "fn", None)
        if fn is None:
            raise AssertionError("chunk_scaled_dot_kkt_fwd_kernel has no Autotuner")
    return fn.configs


@pytest.mark.parametrize(
    ("has_large_smem", "expected_bks"),
    [
        (False, {32, 64}),
        (True, {32, 64, 128}),
    ],
)
def test_kkt_autotune_configs_gate_bk128_on_shared_mem(
    monkeypatch: pytest.MonkeyPatch,
    has_large_smem: bool,
    expected_bks: set[int],
) -> None:
    """GPUs with < 100 KB shared memory exclude BK=128; larger GPUs keep it."""
    mod = _load_kkt_module(monkeypatch, has_large_smem=has_large_smem, is_cdna3=False)
    expected_count = len(expected_bks) * 3 * 3
    assert len(mod._KKT_CONFIGS) == expected_count
    assert mod._KKT_CONFIGS == mod._KKT_STOCK
    if HAS_TRITON:
        configs = _autotuner_configs(mod)
        assert len(configs) == expected_count
        assert {c.kwargs["BK"] for c in configs} == expected_bks


@pytest.mark.parametrize("has_large_smem", [False, True])
def test_kkt_autotune_configs_preserve_cdna3(
    monkeypatch: pytest.MonkeyPatch,
    has_large_smem: bool,
) -> None:
    """CDNA3 keeps its dedicated single config regardless of check_shared_mem()."""
    mod = _load_kkt_module(monkeypatch, has_large_smem=has_large_smem, is_cdna3=True)
    assert len(mod._KKT_CONFIGS) == 1
    if HAS_TRITON:
        configs = _autotuner_configs(mod)
        assert len(configs) == 1
        cfg = configs[0]
        assert cfg.kwargs == {
            "BK": 128,
            "matrix_instr_nonkdim": 16,
            "waves_per_eu": 0,
        }
        assert cfg.num_warps == 4
        assert cfg.num_stages == 1
