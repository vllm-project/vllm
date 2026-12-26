# SPDX-License-Identifier: Apache-2.0
"""K31_M1_WIDE default (no GPU): the DG_K31_M1_WIDE header path turns on only above 32 EP ranks with pre-dispatch on; at
<= 32 ranks nothing is set, so the generated MegaMoE code is byte-identical to before. An explicit K31_M1_WIDE wins."""

import importlib
import os

import pytest


@pytest.mark.parametrize("ep,m1,env,want", [
    (8, "1", None, False), (32, "1", None, False), (48, "1", None, True), (72, "1", None, True),
    (72, "0", None, False), (72, "1", "0", False), (8, "1", "1", True)])
def test_m1_wide_default_only_above_32(monkeypatch, ep, m1, env, want):
    monkeypatch.delenv("DG_K31_M1_WIDE", raising=False)
    monkeypatch.setenv("K31_M1", m1)
    if env is None:
        monkeypatch.delenv("K31_M1_WIDE", raising=False)
    else:
        monkeypatch.setenv("K31_M1_WIDE", env)
    import vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe as mod

    mod = importlib.reload(mod)
    mod._k31_m1_wide_auto(ep)
    assert (os.environ.get("DG_K31_M1_WIDE") == "1") == want
    assert mod._K31_M1_WIDE == want
