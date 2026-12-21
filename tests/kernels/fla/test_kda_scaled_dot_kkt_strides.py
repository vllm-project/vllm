# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side stride contract of the vendored KDA scaled-dot KKT chunk kernels.

The two Triton kernels address q / k / g / beta / cu_seqlens / chunk_indices
with flat offsets, so their wrappers must hand them contiguous tensors. The
dispatch tests replace the kernels with a recording stand-in; the device test
checks the real kernels on the active platform.
"""

import importlib

import pytest
import torch

from vllm.platforms import current_platform

_MODULE_PATHS = [
    "vllm.models.glm5next.nvidia.ops.third_party.kda.kernels",
    "vllm.models.glm5next.amd.ops.third_party.kda.kernels",
    "vllm.third_party.flash_linear_attention.ops.kda",
]

_KERNELS = (
    "chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_inter",
    "chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra",
)

_FACES = ("q", "k", "gk", "beta")
_KWARG = {"q": "q", "k": "k", "gk": "g", "beta": "beta"}


class _RecordingKernel:
    """Host-side stand-in that checks the launch arguments of the kernels."""

    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def launch(**kwargs):
            self.launches.append((grid, kwargs))
            for name in (
                "q",
                "k",
                "g",
                "beta",
                "cu_seqlens",
                "chunk_indices",
                "A",
                "Aqk",
            ):
                arg = kwargs[name]
                if isinstance(arg, torch.Tensor):
                    assert arg.is_contiguous(), f"{name} reached the kernel strided"
            assert kwargs["q"].shape == kwargs["k"].shape
            assert kwargs["g"].shape == kwargs["k"].shape
            assert kwargs["A"].shape == (*kwargs["k"].shape[:3], kwargs["BT"])
            assert kwargs["A"].shape == kwargs["Aqk"].shape

        return launch


def _inputs(b=1, t=64, h=2, k=64, bt=64):
    torch.manual_seed(0)
    return {
        "q": torch.randn(b, t, h, k),
        "k": torch.randn(b, t, h, k),
        "gk": torch.randn(b, t, h, k) * 0.1,
        "beta": torch.rand(b, t, h) * 0.5 + 0.25,
        "scale": 1.0,
        "chunk_size": bt,
    }


def _strided(t):
    padded = torch.zeros(
        *t.shape[:-1], t.shape[-1] * 2, dtype=t.dtype, device=t.device
    )
    padded[..., ::2] = t
    view = padded[..., ::2]
    assert not view.is_contiguous()
    return view


def _install_kernels(module, monkeypatch):
    kernels = {}
    for name in _KERNELS:
        kernel = _RecordingKernel()
        monkeypatch.setattr(module, name, kernel)
        kernels[name] = kernel
    return kernels


def _launches(kernels):
    for name in _KERNELS:
        assert len(kernels[name].launches) == 1, name
    return [kernels[name].launches[0][1] for name in _KERNELS]


@pytest.mark.parametrize("module_path", _MODULE_PATHS)
@pytest.mark.parametrize("face", _FACES)
def test_strided_input_is_materialized_before_launch(monkeypatch, module_path, face):
    module = importlib.import_module(module_path)
    kernels = _install_kernels(module, monkeypatch)
    inputs = _inputs()
    strided = dict(inputs)
    strided[face] = _strided(inputs[face])

    A, Aqk = module.chunk_kda_scaled_dot_kkt_fwd(**strided)

    assert A.shape == (1, 64, 2, 64)
    assert Aqk.shape == A.shape
    for kwargs in _launches(kernels):
        for name in _FACES:
            assert torch.equal(kwargs[_KWARG[name]], inputs[name]), name
        assert kwargs["A"] is A
        assert kwargs["Aqk"] is Aqk


@pytest.mark.parametrize("module_path", _MODULE_PATHS)
def test_strided_cu_seqlens_is_materialized(monkeypatch, module_path):
    module = importlib.import_module(module_path)
    kernels = _install_kernels(module, monkeypatch)
    inputs = _inputs()
    wide = torch.zeros(6, dtype=torch.int32)
    wide[::2] = torch.tensor([0, 32, 64], dtype=torch.int32)
    cu_seqlens = wide[::2]
    assert not cu_seqlens.is_contiguous()
    expected_indices = torch.tensor([[0, 0], [1, 0]], dtype=torch.int32)

    A, Aqk = module.chunk_kda_scaled_dot_kkt_fwd(**inputs, cu_seqlens=cu_seqlens)

    assert A.shape == (1, 64, 2, 64)
    for kwargs in _launches(kernels):
        assert torch.equal(kwargs["cu_seqlens"], torch.tensor([0, 32, 64], dtype=torch.int32))
        assert torch.equal(kwargs["chunk_indices"], expected_indices)


@pytest.mark.parametrize("module_path", _MODULE_PATHS)
def test_strided_chunk_indices_is_materialized(monkeypatch, module_path):
    module = importlib.import_module(module_path)
    kernels = _install_kernels(module, monkeypatch)
    inputs = _inputs()
    cu_seqlens = torch.tensor([0, 32, 64], dtype=torch.int32)
    wide = torch.zeros(2, 4, dtype=torch.int32)
    wide[:, ::2] = torch.tensor([[0, 0], [1, 0]], dtype=torch.int32)
    chunk_indices = wide[:, ::2]
    assert not chunk_indices.is_contiguous()

    module.chunk_kda_scaled_dot_kkt_fwd(
        **inputs, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
    )

    for kwargs in _launches(kernels):
        assert torch.equal(kwargs["chunk_indices"], chunk_indices)


@pytest.mark.parametrize("module_path", _MODULE_PATHS)
def test_contiguous_inputs_are_not_copied(monkeypatch, module_path):
    module = importlib.import_module(module_path)
    kernels = _install_kernels(module, monkeypatch)
    inputs = _inputs()

    module.chunk_kda_scaled_dot_kkt_fwd(**inputs)

    for kwargs in _launches(kernels):
        for name in _FACES:
            assert kwargs[_KWARG[name]] is inputs[name], name


def _device_module_paths():
    platform = "amd" if current_platform.is_rocm() else "nvidia"
    return [
        f"vllm.models.glm5next.{platform}.ops.third_party.kda.kernels",
        "vllm.third_party.flash_linear_attention.ops.kda",
    ]


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="needs a GPU")
@pytest.mark.parametrize("module_path", _device_module_paths())
@torch.inference_mode()
def test_device_strided_inputs_match_contiguous_control(module_path):
    module = importlib.import_module(module_path)
    device = current_platform.device_type
    torch.manual_seed(0)
    b, t, h, k, bt = 2, 64, 2, 64, 64
    inputs = {
        "q": torch.randn(b, t, h, k, dtype=torch.float16, device=device),
        "k": torch.randn(b, t, h, k, dtype=torch.float16, device=device),
        "gk": torch.randn(b, t, h, k, dtype=torch.float32, device=device),
        "beta": torch.rand(b, t, h, dtype=torch.float32, device=device) * 0.5 + 0.25,
    }

    A0, Aqk0 = module.chunk_kda_scaled_dot_kkt_fwd(
        **inputs, scale=1.0, chunk_size=bt
    )
    for face in _FACES:
        strided = dict(inputs)
        strided[face] = _strided(inputs[face])
        A, Aqk = module.chunk_kda_scaled_dot_kkt_fwd(
            **strided, scale=1.0, chunk_size=bt
        )
        torch.testing.assert_close(A, A0, atol=0, rtol=0)
        torch.testing.assert_close(Aqk, Aqk0, atol=0, rtol=0)

    b, t = 1, 128
    varlen = {
        "q": torch.randn(b, t, h, k, dtype=torch.float16, device=device),
        "k": torch.randn(b, t, h, k, dtype=torch.float16, device=device),
        "gk": torch.randn(b, t, h, k, dtype=torch.float32, device=device),
        "beta": torch.rand(b, t, h, dtype=torch.float32, device=device) * 0.5 + 0.25,
    }
    cu_seqlens = torch.tensor([0, 32, 64, 96, 128], dtype=torch.int32, device=device)
    A0, Aqk0 = module.chunk_kda_scaled_dot_kkt_fwd(
        **varlen, scale=1.0, chunk_size=bt, cu_seqlens=cu_seqlens
    )
    wide = torch.zeros(8, dtype=torch.int32, device=device)
    wide[::2] = cu_seqlens
    strided_cu = wide[::2]
    assert not strided_cu.is_contiguous()
    A, Aqk = module.chunk_kda_scaled_dot_kkt_fwd(
        **varlen, scale=1.0, chunk_size=bt, cu_seqlens=strided_cu
    )
    torch.testing.assert_close(A, A0, atol=0, rtol=0)
    torch.testing.assert_close(Aqk, Aqk0, atol=0, rtol=0)
    torch.cuda.synchronize()
