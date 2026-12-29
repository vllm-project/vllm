# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Glimmer's gate/up projection and SwiGLU in one launch, for long prefill chunks.

Off by default; `VLLM_ROCM_MUSE_GLIMMER_FUSED_SWIGLU=1` turns it on. The kernel is
`persistent_gemm.py`'s with the activation in its store phase: the result equals that
kernel followed by `silu_and_mul` bit for bit, and the [rows, 2 * intermediate] tensor
between the two is never written. Calls it does not take run the stock pair.
"""

import os

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    UnquantizedLinearMethod,
)

logger = init_logger(__name__)

ENV_GATE = "VLLM_ROCM_MUSE_GLIMMER_FUSED_SWIGLU"
# As persistent_gemm_dispatch.py: with fewer tiles the persistent grid does not pay.
MIN_TILES_PER_CU = 8

_kernel = None
_active = False
if os.environ.get(ENV_GATE, "0").strip().lower() in ("1", "true"):
    try:
        from vllm.models.muse_glimmer.amd import gateup_swiglu_kernel as _kernel
    except Exception as error:  # noqa: BLE001 -- any failure -> the stock pair
        logger.warning("%s: the kernel did not load: %s", ENV_GATE, error)


def _is_eligible(proj: torch.nn.Module, x: torch.Tensor) -> bool:
    if (
        type(proj) is not MergedColumnParallelLinear
        or type(proj.quant_method) is not UnquantizedLinearMethod
        or proj.tp_size != 1
        or x.dim() != 2
        or getattr(proj.weight, "is_shuffled", False)
        or envs.VLLM_BATCH_INVARIANT
        or x.device != proj.weight.device
        or not _kernel.supports(x, proj.weight, proj.bias)
    ):
        return False
    tile = _kernel.Tile()
    _, cus = _kernel._device_shape(x.device.index)
    tiles = -(-x.shape[0] // tile.m) * -(-(proj.weight.shape[0] // 2) // tile.n)
    return tiles >= MIN_TILES_PER_CU * cus


def try_gateup_swiglu(proj: torch.nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """`silu(gate(x)) * up(x)`, or None where the stock pair applies."""
    global _kernel, _active
    if _kernel is None or not _is_eligible(proj, x):
        return None
    if _active:
        return _kernel.gateup_swiglu_bf16(x, proj.weight)
    # Until the kernel has compiled and launched once, a failure costs the gain only.
    try:
        out = _kernel.gateup_swiglu_bf16(x, proj.weight)
    except Exception as error:  # noqa: BLE001 -- any failure -> the stock pair
        logger.warning("%s: the kernel did not run: %s", ENV_GATE, error)
        _kernel = None
        return None
    _active = True
    logger.warning("ARETE_ACTIVE gateup_swiglu_bf16-muse-glimmer-1-5-30b-r1-C7")
    return out
