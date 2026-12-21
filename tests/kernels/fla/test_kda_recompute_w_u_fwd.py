# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side stride and gk=None contracts of the vendored KDA recompute_w_u_fwd.

The kernels address k / v / gk / beta / A with flat offsets, so their wrappers
must hand them contiguous tensors and must not pass a None gate pointer to the
kernel. The dispatch tests replace the kernel with a recording stand-in; the
device test checks the real kernels on the active platform.
"""

import importlib

import pytest
import torch

from vllm.platforms import current_platform

_MODULE_PATHS = [
    "vllm.models.kimi_k3.nvidia.ops.third_party.kda.chunk",
    "vllm.models.kimi_k3.amd.ops.third_party.kda.chunk",
    "vllm.models.glm5next.nvidia.ops.third_party.kda.kernels",
    "vllm.models.glm5next.amd.ops.third_party.kda.kernels",
]

_FACES = ("k", "v", "beta", "A", "gk")


class _RecordingKernel:
    """Host-side stand-in that checks the launch arguments of the kernel."""

    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def launch(**kwargs):
            self.launches.append((grid, kwargs))
            for name in (
                "k",
                "v",
                "beta",
                "A",
                "gk",
                "cu_seqlens",
                "chunk_indices",
                "w",
                "u",
            ):
                arg = kwargs[name]
                if isinstance(arg, torch.Tensor):
                    assert arg.is_contiguous(), f"{name} reached the kernel strided"
            assert kwargs["gk"] is not None, "gk=None reached the kernel"
            assert kwargs["w"].shape == kwargs["k"].shape
            assert kwargs["u"].shape == kwargs["v"].shape

        return launch


def _inputs():
    torch.manual_seed(0)
    b, t, h, k, v, bt = 1, 64, 2, 64, 64, 64
    return {
        "k": torch.randn(b, t, h, k),
        "v": torch.randn(b, t, h, v),
        "beta": torch.rand(b, t, h),
        "A": torch.randn(b, t, h, bt),
        "gk": torch.randn(b, t, h, k) * 0.1,
    }


def _strided(t):
    padded = torch.zeros(
        *t.shape[:-1], t.shape[-1] * 2, dtype=t.dtype, device=t.device
    )
    padded[..., ::2] = t
    view = padded[..., ::2]
    assert not view.is_contiguous()
    return view


def _install_kernel(monkeypatch, module_path):
    module = importlib.import_module(module_path)
    kernel = _RecordingKernel()
    monkeypatch.setattr(module, "recompute_w_u_fwd_kernel", kernel)
    return module, kernel


@pytest.mark.parametrize("module_path", _MODULE_PATHS)
@pytest.mark.parametrize("face", _FACES)
def test_strided_input_is_materialized_before_launch(monkeypatch, module_path, face):
    module, kernel = _install_kernel(monkeypatch, module_path)
    inputs = _inputs()
    strided = dict(inputs)
    strided[face] = _strided(inputs[face])

    w, u, _, kg = module.recompute_w_u_fwd(**strided)

    assert len(kernel.launches) == 1
    grid, kwargs = kernel.launches[0]
    assert grid == (1, 2)
    for name in _FACES:
        assert torch.equal(kwargs[name], inputs[name]), name
    assert kwargs["kg"] is not None and torch.equal(kwargs["kg"], kg)
    assert w.shape == inputs["k"].shape
    assert u.shape == inputs["v"].shape


@pytest.mark.parametrize("module_path", _MODULE_PATHS)
def test_gk_none_launches_with_zero_gate(monkeypatch, module_path):
    module, kernel = _install_kernel(monkeypatch, module_path)
    inputs = _inputs()

    w, u, _, kg = module.recompute_w_u_fwd(**{**inputs, "gk": None})

    assert len(kernel.launches) == 1
    grid, kwargs = kernel.launches[0]
    assert grid == (1, 2)
    assert kwargs["gk"].shape == inputs["k"].shape
    assert kwargs["gk"].dtype == inputs["k"].dtype
    assert torch.count_nonzero(kwargs["gk"]) == 0
    assert kwargs["kg"] is None
    assert kg is None
    assert w.shape == inputs["k"].shape
    assert u.shape == inputs["v"].shape


@pytest.mark.parametrize("module_path", _MODULE_PATHS)
def test_contiguous_inputs_are_not_copied(monkeypatch, module_path):
    module, kernel = _install_kernel(monkeypatch, module_path)
    inputs = _inputs()

    module.recompute_w_u_fwd(**inputs)

    assert len(kernel.launches) == 1
    grid, kwargs = kernel.launches[0]
    assert grid == (1, 2)
    for name in _FACES:
        assert kwargs[name] is inputs[name], name


@pytest.mark.parametrize("module_path", _MODULE_PATHS)
def test_strided_varlen_metadata_is_materialized(monkeypatch, module_path):
    module, kernel = _install_kernel(monkeypatch, module_path)
    inputs = _inputs()
    wide = torch.zeros(6, dtype=torch.int32)
    wide[::2] = torch.tensor([0, 32, 64], dtype=torch.int32)
    cu_seqlens = wide[::2]
    assert not cu_seqlens.is_contiguous()

    module.recompute_w_u_fwd(**inputs, cu_seqlens=cu_seqlens)

    assert len(kernel.launches) == 1
    grid, kwargs = kernel.launches[0]
    assert grid == (2, 2)
    assert kwargs["cu_seqlens"].is_contiguous()
    assert torch.equal(
        kwargs["cu_seqlens"], torch.tensor([0, 32, 64], dtype=torch.int32)
    )
    assert kwargs["chunk_indices"].is_contiguous()


def _device_module_path(family):
    platform = "amd" if current_platform.is_rocm() else "nvidia"
    if family == "kimi_k3":
        return f"vllm.models.kimi_k3.{platform}.ops.third_party.kda.chunk"
    return f"vllm.models.glm5next.{platform}.ops.third_party.kda.kernels"


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="needs a GPU")
@pytest.mark.parametrize("family", ["kimi_k3", "glm5next"])
@torch.inference_mode()
def test_device_strided_inputs_match_contiguous_control(family):
    module = importlib.import_module(_device_module_path(family))
    device = current_platform.device_type
    torch.manual_seed(0)
    b, t, h, k, v, bt = 1, 64, 2, 64, 64, 64
    inputs = {
        "k": torch.randn(b, t, h, k, device=device) * 0.3,
        "v": torch.randn(b, t, h, v, device=device) * 0.3,
        "beta": torch.rand(b, t, h, device=device) * 0.9 + 0.05,
        "A": torch.randn(b, t, h, bt, device=device) * 0.1,
        "gk": torch.randn(b, t, h, k, device=device) * 0.1,
    }

    w0, u0, _, kg0 = module.recompute_w_u_fwd(**inputs)

    for face in _FACES:
        strided = dict(inputs)
        strided[face] = _strided(inputs[face])
        w, u, _, kg = module.recompute_w_u_fwd(**strided)
        torch.testing.assert_close(w, w0, atol=0, rtol=0)
        torch.testing.assert_close(u, u0, atol=0, rtol=0)
        torch.testing.assert_close(kg, kg0, atol=0, rtol=0)

    w_none, u_none, _, kg_none = module.recompute_w_u_fwd(**{**inputs, "gk": None})
    zero_gk = torch.zeros_like(inputs["gk"])
    w_zero, u_zero, _, _ = module.recompute_w_u_fwd(**{**inputs, "gk": zero_gk})
    assert kg_none is None
    torch.testing.assert_close(w_none, w_zero, atol=0, rtol=0)
    torch.testing.assert_close(u_none, u_zero, atol=0, rtol=0)
    torch.cuda.synchronize()
