# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CuTeDSL compile events name the owner class of a bound kernel and the
after-warmup call site; the CuTe-DSL linear tactic warmup sweep covers the
tile boundaries."""

import pytest

from vllm.utils import jit_monitor as jm

pytestmark = pytest.mark.cpu_test


class _Gemm:
    def wrapper(self):
        pass


def _plain():
    pass


def test_bound_kernel_label_names_owner_class():
    label = jm._cute_kernel_label(_Gemm().wrapper)
    assert label.endswith("_Gemm.wrapper")
    assert jm._cute_kernel_label(_plain) == "_plain"
    assert jm._cute_kernel_label(None) == "<unknown>"


def test_caller_site_names_this_test():
    site = jm._caller_site()
    assert site is not None and "test_kernel_label.py" in site


def test_cute_dsl_fp4_m_sweep_covers_boundaries():
    from vllm.model_executor.warmup.kernel_warmup import _cute_dsl_fp4_m_sweep

    ms = _cute_dsl_fp4_m_sweep(8192)
    assert ms[0] == 1 and ms[-1] == 8192 and ms == sorted(set(ms))
    for tile in (64, 128, 256):
        for k in (1, 2, 3):
            assert tile * k in ms and tile * k + 1 in ms
    # Geometric grid: no gap wider than 12.5 % + 1 above 8.
    assert all(b <= a * 1.125 + 1 for a, b in zip(ms, ms[1:]) if a >= 8)
    assert len(ms) < 120
    assert _cute_dsl_fp4_m_sweep(16)[:8] == list(range(1, 9))
