# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pin the AITER internals the JIT monitor hooks."""

import sys

import pytest
import torch

from vllm.utils import jit_monitor

core = pytest.importorskip("aiter.jit.core")
utils = sys.modules["csrc.cpp_itfs.utils"]


def _must_not_build(*args, **kwargs):
    raise AssertionError("the JIT monitor must report before AITER builds")


@pytest.fixture(autouse=True)
def _error_mode_without_builds(monkeypatch):
    monkeypatch.setattr(core, "build_module", _must_not_build)
    monkeypatch.setattr(utils, "compile_lib", _must_not_build)
    jit_monitor.activate(mode="error")


def test_op_module_miss_is_reported_before_building(monkeypatch):
    import aiter

    def module_missing(md_name):
        raise ModuleNotFoundError(md_name)

    monkeypatch.setattr(core, "get_module", module_missing)
    x = torch.zeros(2, 8, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="AITER JIT compilation.*module_activation"):
        aiter.silu_and_mul(torch.empty_like(x[:, :4]), x)


def test_template_op_miss_is_reported_before_building():
    from jinja2 import Template

    with pytest.raises(RuntimeError, match="AITER JIT compilation.*monitor_probe"):
        utils.compile_template_op(Template(""), "probe", folder="monitor_probe")
