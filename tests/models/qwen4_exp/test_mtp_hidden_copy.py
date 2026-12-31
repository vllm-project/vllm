# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Unit tests for qwen4_exp_amd::mtp_hidden_copy custom op.
"""

import torch

from vllm.models.qwen4_exp.amd.model import _mtp_hidden_copy


def test_mtp_hidden_copy():
    buf = torch.full((8, 8), -7.0, dtype=torch.bfloat16)
    src = torch.arange(24, dtype=torch.bfloat16).reshape(3, 8)
    tail = buf[3:].clone()

    assert _mtp_hidden_copy(buf, src) is None
    assert torch.equal(buf[:3], src)
    assert torch.equal(buf[3:], tail)


def test_mtp_hidden_copy_compiled():
    def fn(buf, src):
        _mtp_hidden_copy(buf, src)
        return buf[: src.shape[0]].clone()

    compiled = torch.compile(fn, fullgraph=True, backend="aot_eager")
    buf = torch.full((8, 8), -7.0, dtype=torch.bfloat16)
    src = torch.arange(24, dtype=torch.bfloat16).reshape(3, 8)
    tail = buf[3:].clone()

    out = compiled(buf, src)
    assert torch.equal(out, src)
    assert torch.equal(buf[:3], src)
    assert torch.equal(buf[3:], tail)
