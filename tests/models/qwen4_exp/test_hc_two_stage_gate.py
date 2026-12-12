# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for when the AITER two-stage HyperConnection kernels are used."""

import sys
import types

import pytest

import vllm._aiter_ops as aiter_ops
from vllm._aiter_ops import rocm_aiter_ops

HC_PKG = "aiter.ops.flydsl.kernels.hyper_connection_gated_residual"


def _fake_module(
    monkeypatch: pytest.MonkeyPatch, name: str, **attrs: object
) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def _fake_aiter_hc(
    monkeypatch: pytest.MonkeyPatch, *, gfx12_support: bool, decode_max_m: int = 8
) -> None:
    for parent in (
        "aiter",
        "aiter.ops",
        "aiter.ops.flydsl",
        "aiter.ops.flydsl.kernels",
        HC_PKG,
    ):
        _fake_module(monkeypatch, parent)
    if gfx12_support:
        _fake_module(monkeypatch, f"{HC_PKG}.common", is_skinny_only_arch=lambda: True)
    else:
        # Same as the ImportError an AITER without gfx12 HC support raises.
        monkeypatch.setitem(sys.modules, f"{HC_PKG}.common", None)
    _fake_module(
        monkeypatch,
        f"{HC_PKG}.k1",
        DECODE_MAX_M=decode_max_m,
        skinny_decode_supported=lambda *args: True,
    )


def _fake_platform(
    monkeypatch: pytest.MonkeyPatch,
    *,
    arch: str,
    aiter_enabled: bool = True,
    aiter_found: bool = True,
) -> None:
    cdna = {"gfx942": 3, "gfx950": 4, "gfx90a": 2}.get(arch, 0)
    rdna4 = arch in ("gfx1200", "gfx1201")
    rdna = rdna4 or arch.startswith("gfx11")
    monkeypatch.setattr(
        aiter_ops, "current_platform", types.SimpleNamespace(is_rocm=lambda: True)
    )
    monkeypatch.setattr(aiter_ops, "IS_AITER_FOUND", aiter_found)
    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", aiter_enabled)
    # Importing the real module queries the device, which CPU-only runs lack.
    _fake_module(
        monkeypatch,
        "vllm.platforms.rocm",
        get_cdna_version=lambda: cdna,
        on_rdna=lambda: rdna,
        on_rdna4=lambda: rdna4,
    )


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
def test_rdna4_enabled_with_gfx12_aiter(
    monkeypatch: pytest.MonkeyPatch, arch: str
) -> None:
    _fake_platform(monkeypatch, arch=arch)
    _fake_aiter_hc(monkeypatch, gfx12_support=True)
    assert rocm_aiter_ops.is_hc_two_stage_enabled()
    # AITER takes 8 tokens on gfx12, but the Triton chain is faster there.
    assert rocm_aiter_ops.hc_two_stage_max_tokens(10240, 336, 4, 320) == 4


def test_rdna4_disabled_with_old_aiter(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_platform(monkeypatch, arch="gfx1201")
    _fake_aiter_hc(monkeypatch, gfx12_support=False)
    assert not rocm_aiter_ops.is_hc_two_stage_enabled()


@pytest.mark.parametrize(
    ("aiter_enabled", "aiter_found"), [(False, True), (True, False)]
)
def test_rdna4_disabled_without_aiter(
    monkeypatch: pytest.MonkeyPatch, aiter_enabled: bool, aiter_found: bool
) -> None:
    _fake_platform(
        monkeypatch,
        arch="gfx1201",
        aiter_enabled=aiter_enabled,
        aiter_found=aiter_found,
    )
    _fake_aiter_hc(monkeypatch, gfx12_support=True)
    assert not rocm_aiter_ops.is_hc_two_stage_enabled()


@pytest.mark.parametrize("arch", ["gfx1100", "gfx1151"])
def test_other_rdna_disabled(monkeypatch: pytest.MonkeyPatch, arch: str) -> None:
    _fake_platform(monkeypatch, arch=arch)
    _fake_aiter_hc(monkeypatch, gfx12_support=True)
    assert not rocm_aiter_ops.is_hc_two_stage_enabled()


@pytest.mark.parametrize(("arch", "expected"), [("gfx942", True), ("gfx950", True)])
@pytest.mark.parametrize("gfx12_support", [False, True])
def test_cdna_unchanged(
    monkeypatch: pytest.MonkeyPatch, arch: str, expected: bool, gfx12_support: bool
) -> None:
    _fake_platform(monkeypatch, arch=arch)
    _fake_aiter_hc(monkeypatch, gfx12_support=gfx12_support, decode_max_m=8)
    assert rocm_aiter_ops.is_hc_two_stage_enabled() is expected
    assert rocm_aiter_ops.hc_two_stage_max_tokens(10240, 336, 4, 320) == 4


def test_cdna_disabled_when_aiter_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_platform(monkeypatch, arch="gfx942", aiter_enabled=False)
    assert not rocm_aiter_ops.is_hc_two_stage_enabled()
