# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Refusals that need the loaded model or the device, every reason at once."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm.platforms import current_platform

from .spec import GRID, arch_spec, device_arch, is_dsa, kernel_layers
from .weights import experts_backend_reason, fp8_projections

if TYPE_CHECKING:
    from torch import nn


def model_refusals(backbone: nn.Module) -> list[str]:
    """Why the loaded layers or this GPU cannot run the kernels (empty: they can)."""
    name, arch = device_arch(), arch_spec()
    reasons = []
    for idx in kernel_layers(backbone.config):
        layer = backbone.layers[idx]
        why = experts_backend_reason(layer, arch.experts)
        if why is not None:
            reasons.append(f"layer {idx}: {why}")
        if not getattr(layer, "mhc", False) or getattr(layer, "is_mtp_layer", False):
            reasons.append(f"layer {idx}: needs an mHC decoder layer")
        if getattr(layer, "is_sequence_parallel", False):
            reasons.append(f"layer {idx}: sequence-parallel layer")
        if not hasattr(layer.self_attn, "o_proj"):
            reasons.append(f"layer {idx}: needs the attention's o_proj")
        if is_dsa(layer) and getattr(layer.self_attn, "indexer", None) is None:
            reasons.append(f"layer {idx}: sparse attention without its indexer")
        if is_dsa(layer) and layer.self_attn.mla_attn.mla_attn.use_shardq:
            reasons.append(f"layer {idx}: ShardQ prefill (set -pcp.attention 1)")
        if is_dsa(layer):
            kv = layer.self_attn.mla_attn.mla_attn.kv_cache_dtype
            if kv not in arch.kv_dtypes:
                kinds = " or ".join(arch.kv_dtypes)
                reasons.append(f"layer {idx}: {kv} KV cache (needs {kinds})")
        if is_dsa(layer) and not arch.fp8_projections:
            fp8 = fp8_projections(layer)
            if fp8:
                reasons.append(
                    f"layer {idx}: FP8 attention projections {fp8} on {name} "
                    "(needs bf16)"
                )
    try:
        import flydsl  # noqa: F401
        from aiter.ops.flydsl.kernels import buffer_ops  # noqa: F401

        from vllm.models.glm5next.amd.specialized_decode.mono.arch import (
            target_arch,
        )
    except ImportError as err:
        reasons.append(f"needs FlyDSL and AITER's FlyDSL helpers ({err})")
    else:
        target = target_arch()
        if name is not None and not target.startswith(name):
            reasons.append(f"FlyDSL compiles for {target}, the device is {name}")
    cus = current_platform.num_compute_units(torch.accelerator.current_device_index())
    if cus < GRID:
        # every CTA of a launch must stay resident (a partitioned GPU has fewer)
        reasons.append(f"needs {GRID} compute units, the GPU has {cus}")
    return reasons
