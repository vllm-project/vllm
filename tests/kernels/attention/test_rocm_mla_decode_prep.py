# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("ROCm only", allow_module_level=True)
from vllm.platforms.rocm import on_gfx942

if not on_gfx942():
    pytest.skip("gfx942 only", allow_module_level=True)

from vllm.v1.attention.backends.mla import rocm_mla_decode_prep as prep

DEV = "cuda"


def _inputs(b, h, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    ql = torch.randn(h, b, 512, device=DEV, generator=g).to(torch.bfloat16)
    q = torch.randn(b, h, 192, device=DEV, generator=g).to(torch.bfloat16)
    return ql.transpose(0, 1), q[..., 128:]


def _ref(ql, qpe, padded):
    return torch.cat((ql, qpe), dim=-1).repeat_interleave(padded // ql.shape[1], 1)


@pytest.mark.parametrize("b", [1, 2, 3, 4, 16, 33, 64, 128, 256])
@pytest.mark.parametrize("h,padded", [(8, 16), (16, 16), (4, 16), (32, 128)])
def test_bit_identical(b, h, padded, monkeypatch):
    monkeypatch.setenv("VLLM_ROCM_MLA_DECODE_PREP", "1")
    ql, qpe = _inputs(b, h, b * 131 + h)
    out = prep.try_cat_pad(ql, qpe, padded)
    assert out is not None
    assert out.shape == (b, padded, 576)
    assert torch.equal(out.view(torch.int16), _ref(ql, qpe, padded).view(torch.int16))


def test_contiguous_inputs(monkeypatch):
    monkeypatch.setenv("VLLM_ROCM_MLA_DECODE_PREP", "1")
    ql, qpe = _inputs(16, 8, 7)
    ql, qpe = ql.contiguous(), qpe.contiguous()
    out = prep.try_cat_pad(ql, qpe, 16)
    assert torch.equal(out.view(torch.int16), _ref(ql, qpe, 16).view(torch.int16))


def test_cuda_graph(monkeypatch):
    monkeypatch.setenv("VLLM_ROCM_MLA_DECODE_PREP", "1")
    ql, qpe = _inputs(4, 8, 11)
    prep.try_cat_pad(ql, qpe, 16)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = prep.try_cat_pad(ql, qpe, 16)
    ql2, qpe2 = _inputs(4, 8, 12)
    ql.copy_(ql2)
    qpe.copy_(qpe2)
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(out.view(torch.int16), _ref(ql2, qpe2, 16).view(torch.int16))


def test_out_of_scope_returns_none(monkeypatch):
    monkeypatch.setenv("VLLM_ROCM_MLA_DECODE_PREP", "1")
    ql, qpe = _inputs(4, 8, 3)
    assert prep.try_cat_pad(ql.half(), qpe.half(), 16) is None
    assert prep.try_cat_pad(ql[..., :256], qpe, 16) is None
    assert prep.try_cat_pad(ql, qpe[..., :32], 16) is None
    assert prep.try_cat_pad(ql, qpe, 12) is None
    shifted = torch.empty(4, 8, 520, dtype=torch.bfloat16, device=DEV)[..., 1:513]
    assert prep.try_cat_pad(shifted, qpe, 16) is None
    monkeypatch.setenv("VLLM_ROCM_MLA_DECODE_PREP", "0")
    assert prep.try_cat_pad(ql, qpe, 16) is None
