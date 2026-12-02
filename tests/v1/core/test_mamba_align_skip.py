# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounds of the Mamba zero-chunk skip (`MambaAlignSkip`)."""

from unittest import mock

import pytest

from vllm.v1.core.sched import align_skip
from vllm.v1.core.sched.align_skip import MAX_AGE, MAX_SCAN, MambaAlignSkip

pytestmark = pytest.mark.cpu_test


def test_off_by_default():
    with mock.patch.object(align_skip.envs, "VLLM_MAMBA_ALIGN_SKIP", False):
        assert MambaAlignSkip.maybe_create() is None
    with mock.patch.object(align_skip.envs, "VLLM_MAMBA_ALIGN_SKIP", True):
        assert isinstance(MambaAlignSkip.maybe_create(), MambaAlignSkip)


def test_age_guard_falls_back_to_break():
    skip = MambaAlignSkip()
    for _ in range(MAX_AGE):
        assert skip.should_skip("r")
    assert not skip.should_skip("r")
    # Admission resets the age.
    skip.on_admit("r")
    assert skip.should_skip("r")


def test_scan_cap_resets_each_scan():
    skip = MambaAlignSkip()
    for i in range(MAX_SCAN):
        assert skip.should_skip(f"r{i}")
    assert not skip.should_skip("extra")
    skip.begin_scan()
    assert skip.should_skip("extra")
