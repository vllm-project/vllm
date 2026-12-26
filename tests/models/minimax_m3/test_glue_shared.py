# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MiniMax-M3.1 decode glue's fused shared expert against the installed
AITER, whose A16W4 stage wrappers drop keyword arguments they do not know."""

import pytest

pytest.importorskip("aiter.fused_moe")

from vllm.models.minimax_m3.amd.glue import shared  # noqa: E402


def test_installed_aiter_shared_expert_is_detected():
    shared.aiter_fused_shared_format.cache_clear()
    assert shared.aiter_fused_shared_format() == "mxfp8"
