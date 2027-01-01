# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Regression tests for vLLM issue #76920.

NVFP4 MoE layers on the FlashInfer CuTeDSL backend were never
garbage-collected: every MoE parameter carries the layer's bound
``weight_loader`` (parameter -> bound method -> layer), and the quant
config stored *views of the ``nn.Parameter`` objects themselves*. A view
keeps its base parameter alive through a reference held in C++, which
Python's garbage collector does not traverse, so layer -> quant config
-> view -> (C++) parameter -> weight loader -> layer is a cycle the
collector cannot break.

The fix builds the CuTeDSL scale views from the parameter's ``.data``
tensor instead of the parameter: the view still aliases the same
storage (in-place reloads / EPLB updates stay visible), but it no
longer pins the parameter, so the layer can be collected.
"""

import gc
import importlib.machinery
import sys
import types
import weakref

import pytest
import torch

# Environment fallbacks for optional dependencies. These only kick in
# when a module is unavailable (e.g. CPU-only machines); on full GPU
# CI the real modules are used as-is.
if not hasattr(__import__("os"), "register_at_fork"):  # pragma: no cover
    import os

    os.register_at_fork = lambda **kwargs: None

if "uvloop" not in sys.modules:  # pragma: no cover
    try:
        import uvloop  # noqa: F401
    except ImportError:
        sys.modules["uvloop"] = types.ModuleType("uvloop")

import concurrent.futures

if not hasattr(concurrent.futures, "ThreadPoolExecutor"):  # pragma: no cover
    class _ThreadPoolExecutor:  # noqa: N801
        def __init__(self, *args, **kwargs):
            pass

        def submit(self, *args, **kwargs):
            raise NotImplementedError

        def shutdown(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    concurrent.futures.ThreadPoolExecutor = _ThreadPoolExecutor

try:
    import flashinfer.cute_dsl.utils  # noqa: F401
except ImportError:  # pragma: no cover

    def _stub(name):
        module = types.ModuleType(name)
        module.__spec__ = importlib.machinery.ModuleSpec(name, None)
        return module

    flashinfer = _stub("flashinfer")
    flashinfer_cute_dsl = _stub("flashinfer.cute_dsl")
    flashinfer_utils = _stub("flashinfer.cute_dsl.utils")

    def _convert_sf_to_mma_layout(scale, *, m, k, num_groups, sf_vec_size):
        # Faithful stand-in for flashinfer's convert_sf_to_mma_layout:
        # receives the (num_experts * m_padded, k_sf_padded) reshaped
        # tensor and returns a view aliasing its storage.
        _ = (m, k, sf_vec_size)
        rows, k_sf_padded = scale.shape
        m_padded = rows // num_groups
        return scale.view(num_groups, m_padded, k_sf_padded)

    flashinfer_utils.convert_sf_to_mma_layout = _convert_sf_to_mma_layout
    sys.modules["flashinfer"] = flashinfer
    sys.modules["flashinfer.cute_dsl"] = flashinfer_cute_dsl
    sys.modules["flashinfer.cute_dsl.utils"] = flashinfer_utils


class _Layer(torch.nn.Module):
    """Minimal stand-in for ``RoutedExperts``.

    Like vLLM's MoE parameters (see ``routed_experts.py``), every
    parameter carries the layer's bound weight loader, which closes the
    parameter -> layer reference the views exploit.
    """

    def __init__(self):
        super().__init__()
        self.w13_weight_scale = torch.nn.Parameter(torch.zeros(4, 8, 8))
        self.w2_weight_scale = torch.nn.Parameter(torch.zeros(4, 8, 8))
        for name in ("w13_weight_scale", "w2_weight_scale"):
            param = getattr(self, name)
            # Like routed_experts.py: the weight loader is a bound method
            # of the layer, referenced from the parameter itself.
            param.weight_loader = self.weight_loader
        self.quant_config = None

    def weight_loader(self, *args, **kwargs):
        pass


def _collected_after_drop(build):
    """Build the layer via ``build``, drop every reference to it and
    report whether it was garbage-collected."""
    layer = build()
    ref = weakref.ref(layer)
    del layer
    gc.collect()
    return ref() is None


class _ReproLayer(torch.nn.Module):
    """Single-parameter layer exactly as in the issue reproducer."""

    def __init__(self, quant_config):
        super().__init__()
        self.w_scale = torch.nn.Parameter(torch.zeros(4, 8))
        # Like routed_experts.py: the weight loader is a bound method of
        # the layer, referenced from the parameter itself.
        self.w_scale.weight_loader = self.weight_loader
        self.quant_config = quant_config

    def weight_loader(self, *args):
        pass


def _view_layer(mode: str) -> _ReproLayer:
    layer = _ReproLayer(None)
    if mode == "param":
        layer.quant_config = {"w1_scale": layer.w_scale.view(8, 4)}
    else:
        layer.quant_config = {"w1_scale": layer.w_scale.data.view(8, 4)}
    return layer


def test_view_of_parameter_leaks_layer_but_view_of_data_does_not():
    """Mechanism check (issue reproducer): a quant config holding a view
    of an ``nn.Parameter`` keeps the layer alive, while a view of
    ``param.data`` does not."""
    assert not _collected_after_drop(lambda: _view_layer("param"))
    assert _collected_after_drop(lambda: _view_layer("data"))


def test_make_nvfp4_moe_quant_config_builds_views_from_data():
    """Integration check for the fix in ``oracle/nvfp4.py``:
    ``make_nvfp4_moe_quant_config`` on the FlashInfer CuTeDSL backend
    must feed ``nvfp4_swizzled_scale_to_cutedsl_mma_view`` the
    parameters' ``.data`` tensors (not the parameters), aliasing the
    same storage so in-place updates stay visible."""
    pytest.importorskip("vllm")

    import vllm.model_executor.layers.fused_moe.oracle.nvfp4 as nvfp4_oracle

    recorded = []

    # Record the tensors the oracle feeds to the view helper.
    real_view = nvfp4_oracle.nvfp4_swizzled_scale_to_cutedsl_mma_view

    def recording_view(scale):
        recorded.append(scale)
        return real_view(scale)

    nvfp4_oracle.nvfp4_swizzled_scale_to_cutedsl_mma_view = recording_view

    layer = _Layer()
    layer.quant_config = nvfp4_oracle.make_nvfp4_moe_quant_config(
        backend=nvfp4_oracle.NvFp4MoeBackend.FLASHINFER_CUTEDSL,
        w13_scale=layer.w13_weight_scale,
        w2_scale=layer.w2_weight_scale,
        w13_scale_2=torch.ones(4),
        w2_scale_2=torch.ones(4),
        a13_scale=torch.ones(4),
        a2_scale=torch.ones(4),
        layer=layer,
    )

    # The views must be built from the parameters' data tensors, not the
    # parameters themselves (pre-fix, the parameters were passed through).
    assert len(recorded) == 2
    for scale, param in zip(
        recorded, (layer.w13_weight_scale, layer.w2_weight_scale)
    ):
        assert not isinstance(scale, torch.nn.Parameter)
        assert scale.data_ptr() == param.data_ptr()

    # The views still alias the parameters' storage, so in-place weight
    # reloads and EPLB updates stay visible to the kernel (the invariant
    # nvfp4_swizzled_scale_to_cutedsl_mma_view asserts); the mechanism
    # test above proves such .data views let the layer be collected.
