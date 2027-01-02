# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Predicate tests for the gfx110x (RDNA3) platform gate.

on_gfx110x() covers the RDNA3 parts whose wave32 WMMA the RDNA3 W4A16
HIP kernels target (gfx1100-gfx1103). on_gfx1100() keeps its exact-arch
meaning: attention tuning keyed to gfx1100 must not leak to other parts.
"""

import pytest

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("This suite only applies to ROCm", allow_module_level=True)

import vllm.platforms.rocm as rocm_platform  # noqa: E402
from vllm.platforms.rocm import _is_gfx110x, on_gfx110x, on_gfx1100  # noqa: E402

# (gcnArchName, expected _is_gfx110x)
HELPER_CASES = [
    ("gfx1100", True),
    ("gfx1101", True),
    ("gfx1102", True),
    ("gfx1103", True),
    ("gfx1150", False),
    ("gfx1151", False),
    ("gfx1201", False),
    ("gfx942", False),
    ("gfx950", False),
    ("gfx90a", False),
    ("", False),
]


@pytest.mark.parametrize(("arch", "want"), HELPER_CASES)
def test_is_gfx110x(arch, want):
    assert _is_gfx110x(arch) is want


# (arch list, expected on_gfx110x, expected on_gfx1100)
CASES = [
    (["gfx1100"], True, True),
    (["gfx1101"], True, False),
    (["gfx1102"], True, False),
    (["gfx1103"], True, False),
    (["gfx1151"], False, False),
    (["gfx942"], False, False),
    (["gfx1201"], False, False),
]


@pytest.mark.parametrize(("archs", "want_x", "want_1100"), CASES)
def test_gfx110x_predicate(monkeypatch, archs, want_x, want_1100):
    monkeypatch.setattr(rocm_platform, "_ON_GFX110X", _is_gfx110x(" ".join(archs)))
    monkeypatch.setattr(rocm_platform, "_ON_GFX1100", "gfx1100" in archs)
    assert on_gfx110x() is want_x
    assert on_gfx1100() is want_1100
