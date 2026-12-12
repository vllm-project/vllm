# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared utilities for flash-maxsim kernels: padding, autotune configs,
and pruning."""

import torch

from vllm.triton_utils import triton


def _next_pow2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def _get_configs() -> list:
    """Autotune grid over (BLOCK_Q, BLOCK_D); `_prune_configs` filters by
    SMEM budget and Lq at runtime, so one list is safe across GPUs."""
    return [
        triton.Config({"BLOCK_Q": 16, "BLOCK_D": 16}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_Q": 16, "BLOCK_D": 32}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_Q": 32, "BLOCK_D": 16}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_Q": 32, "BLOCK_D": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_Q": 32, "BLOCK_D": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_Q": 32, "BLOCK_D": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_Q": 64, "BLOCK_D": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_Q": 64, "BLOCK_D": 128}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_Q": 128, "BLOCK_D": 64}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_Q": 128, "BLOCK_D": 128}, num_warps=8, num_stages=1),
    ]


def _smem_budget() -> int:
    """Per-block opt-in shared-memory budget of the active device (bytes):
    Triton driver query, else a conservative capability table."""
    try:
        driver = triton.runtime.driver.active
        props = driver.utils.get_device_properties(driver.get_current_device())
        return int(props["max_shared_mem"])
    except Exception:
        try:
            from vllm.platforms import current_platform

            cap = current_platform.get_device_capability()
            if cap is not None:
                if cap.major >= 9:
                    return 232_448  # Hopper+: 227 KB opt-in
                if cap.major == 8:
                    return 101_376  # worst sm_8x (86/89); A100 has more
        except Exception:
            pass
        return 98_304  # conservative pre-Ampere default


def _prune_configs(configs, named_args, **kwargs):
    """Reject configs that exceed the GPU's shared-memory budget.

    The kernel loads padded query and document tiles before the fp16
    dot product. Account for the source dtype of the document tile and
    the fp32 score tile. For example, d=513 pads to 1024.
    """
    Lq = named_args.get("Lq", 32)
    d_pad = named_args.get("d_pad")
    if d_pad is None:
        d_pad = _next_pow2(max(named_args.get("d", 128), 16))
    smem_limit = _smem_budget()
    docs = named_args.get("D_ptr")
    doc_bytes = docs.element_size() if docs is not None else 2

    def _est(cfg):
        bq = cfg.kwargs["BLOCK_Q"]
        bd = cfg.kwargs["BLOCK_D"]
        return (2 * bq + doc_bytes * bd) * d_pad + bq * bd * 4

    # Only short, narrow queries pass non-fp16 documents. A single query
    # block casts each tile once and avoids benchmarking on the first request.
    if docs is not None and docs.dtype != torch.float16:
        for cfg in configs:
            if (
                cfg.kwargs["BLOCK_Q"] == 32
                and cfg.kwargs["BLOCK_D"] == 64
                and _est(cfg) <= smem_limit
            ):
                return [cfg]

    pruned = []
    for cfg in configs:
        if cfg.kwargs["BLOCK_Q"] > Lq * 2:
            continue
        if _est(cfg) > smem_limit:
            continue
        pruned.append(cfg)
    if pruned:
        return pruned
    # Nothing fits the estimate (large d_pad on a small-SMEM device).
    # Return the single smallest-footprint config — a deterministic
    # least-bad launch attempt — never arbitrary rejected configs.
    return [min(configs, key=_est)]
