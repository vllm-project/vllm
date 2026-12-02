# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`kernel_config.gemm_comm_fusion` and the Kimi K3 fused GEMM-RS/AR binding
(CPU only).

"auto" keeps each model's stock choice: Kimi K3 binds GEMM-AR on its plain-TP
layout, GEMM-RS under sequence parallelism only with `VLLM_ENABLE_GEMM_RS` or the
`sm107_specialized` prefill backend. Explicit values decide for every model."""

from types import SimpleNamespace

import pytest

from vllm import envs
from vllm.config import KernelConfig
from vllm.config.kernel import gemm_comm_fusion_enabled
from vllm.model_executor.kernels.linear.cute_dsl import gemm_rs_ar
from vllm.models.kimi_k3.nvidia import model


@pytest.mark.parametrize(
    ("mode", "rs", "ar"),
    [
        ("off", False, False),
        ("rs", True, False),
        ("ar", False, True),
        ("rs_ar", True, True),
    ],
)
@pytest.mark.parametrize("model_default", [False, True])
def test_explicit_modes_ignore_model_default(mode, rs, ar, model_default):
    assert (
        gemm_comm_fusion_enabled(mode, all_reduce=False, model_default=model_default)
        is rs
    )
    assert (
        gemm_comm_fusion_enabled(mode, all_reduce=True, model_default=model_default)
        is ar
    )


@pytest.mark.parametrize("model_default", [False, True])
@pytest.mark.parametrize("all_reduce", [False, True])
def test_auto_is_model_default(all_reduce, model_default):
    assert (
        gemm_comm_fusion_enabled(
            "auto", all_reduce=all_reduce, model_default=model_default
        )
        is model_default
    )


def test_kernel_config_default_and_normalization():
    assert KernelConfig().gemm_comm_fusion == "auto"
    assert KernelConfig(gemm_comm_fusion="RS-AR").gemm_comm_fusion == "rs_ar"
    with pytest.raises(ValueError):
        KernelConfig(gemm_comm_fusion="both")


@pytest.fixture
def init_calls(monkeypatch):
    calls = []

    def fake_init(vllm_config, *, N, all_reduce):
        calls.append((N, all_reduce))
        return True

    monkeypatch.setattr(gemm_rs_ar, "maybe_init_gemm_rs_ar", fake_init)
    return calls


def _config(mode="auto", additional_config=None, monokernel=False, hidden=7168):
    return SimpleNamespace(
        kernel_config=SimpleNamespace(gemm_comm_fusion=mode, monokernel=monokernel),
        additional_config=additional_config if additional_config is not None else {},
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(hidden_size=hidden)
        ),
    )


_SM107_PREFILL = {"prefill_backend": "sm107_specialized"}


def test_auto_stock_kimi(monkeypatch, init_calls):
    """Stock: GEMM-AR on plain TP, no GEMM-RS under SP."""
    monkeypatch.setattr(envs, "VLLM_ENABLE_GEMM_RS", False, raising=False)
    assert model.maybe_init_gemm_rs_ar(_config(), use_sequence_parallel=False)
    assert not model.maybe_init_gemm_rs_ar(_config(), use_sequence_parallel=True)
    assert init_calls == [(7168, True)]


def test_auto_legacy_rs_env(monkeypatch, init_calls):
    monkeypatch.setattr(envs, "VLLM_ENABLE_GEMM_RS", True, raising=False)
    assert model.maybe_init_gemm_rs_ar(_config(), use_sequence_parallel=True)
    assert init_calls == [(7168, False)]


def test_auto_sm107_prefill_backend_enables_rs(monkeypatch, init_calls):
    monkeypatch.setattr(envs, "VLLM_ENABLE_GEMM_RS", False, raising=False)
    assert model.maybe_init_gemm_rs_ar(
        _config(additional_config=_SM107_PREFILL), use_sequence_parallel=True
    )
    assert init_calls == [(7168, False)]


@pytest.mark.parametrize(
    ("additional_config", "monokernel"),
    [
        ({**_SM107_PREFILL, "decode_backend": "latency_specialized"}, False),
        ({**_SM107_PREFILL, "decode_backend": "sm107_specialized"}, False),
        (_SM107_PREFILL, True),
    ],
)
def test_auto_specialized_decode_keeps_unfused_rs(
    monkeypatch, init_calls, additional_config, monokernel
):
    monkeypatch.setattr(envs, "VLLM_ENABLE_GEMM_RS", False, raising=False)
    config = _config(additional_config=additional_config, monokernel=monokernel)
    assert not model.maybe_init_gemm_rs_ar(config, use_sequence_parallel=True)
    # Without SP the stock GEMM-AR default is unchanged.
    assert model.maybe_init_gemm_rs_ar(config, use_sequence_parallel=False)
    assert init_calls == [(7168, True)]


@pytest.mark.parametrize("sp", [False, True])
def test_off_disables_both(monkeypatch, init_calls, sp):
    monkeypatch.setattr(envs, "VLLM_ENABLE_GEMM_RS", True, raising=False)
    config = _config(mode="off", additional_config=_SM107_PREFILL)
    assert not model.maybe_init_gemm_rs_ar(config, use_sequence_parallel=sp)
    assert init_calls == []


@pytest.mark.parametrize(("mode", "sp"), [("rs", True), ("ar", False)])
def test_explicit_mode_binds(monkeypatch, init_calls, mode, sp):
    monkeypatch.setattr(envs, "VLLM_ENABLE_GEMM_RS", False, raising=False)
    assert model.maybe_init_gemm_rs_ar(_config(mode=mode), use_sequence_parallel=sp)
    assert init_calls == [(7168, not sp)]


def test_capability_fallback_reported(monkeypatch):
    monkeypatch.setattr(
        gemm_rs_ar, "maybe_init_gemm_rs_ar", lambda c, *, N, all_reduce: False
    )
    assert not model.maybe_init_gemm_rs_ar(
        _config(mode="rs_ar"), use_sequence_parallel=True
    )
