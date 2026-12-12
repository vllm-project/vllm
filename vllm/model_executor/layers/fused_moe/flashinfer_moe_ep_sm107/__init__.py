# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM107 (VR200) MegaMoE host runtime of ``--moe-backend flashinfer_moe_ep_cutedsl``
for SiTU models (Kimi K3; alias ``kimi_k3_mega_moe``).

The kernels are FlashInfer's SM107 CuTe DSL MegaMoE kernels with the patch series of
``tools/flashinfer/patches/kimi_k3_megamoe_sm107`` (found through
``flashinfer_moe_ep_sm107_patches``). This package drives them on torch symmetric
memory, with the extensions those models need:

- SiTU with both betas (gate tanh scale and linear tanh scale) in the FC1 epilogue;
- routing weights applied to the FC1 output before its requantization for FC2, with
  the matching NVFP4 wire scale (``config.nvfp4_fc1_norm_const``);
- BF16 combine with a separate, deterministic top-k reduce (optionally fused with the
  consumer RMSNorm);
- an MXFP8 shared expert fused into the decode buckets;
- a shape-dispatched bucket table (``experts.select_rubin_buckets``) and EP-uniform
  prefill sub-calls (``subcalls``);
- die-local expert streams and homing on two-die devices (``die_local``; the model
  registers the die topology), DWDP of the expert and non-expert weights
  (``ParallelConfig.dwdp``: ``dwdp``, ``dense_dwdp``), compact NVFP4 scale planes
  (``scale_staging``), the opt-in W4A4 prefill (``experts.megamoe_quant``), the
  opt-in served 1PnD P/D prefill-worker bucket table
  (``experts.megamoe_prefill_buckets``) and the opt-in EP-balance log
  (``ep_balance``).

Exports are lazy: importing this package does not import cutlass, cuda-python,
triton or FlashInfer.
"""

from importlib import import_module
from typing import Any

_EXPORTS = {
    # config.py (CPU-safe)
    "RubinMoeProblem": "config",
    "RubinKnobs": "config",
    "RubinBucket": "config",
    "RubinMoeConfig": "config",
    "KnobLookupError": "config",
    "RouteIdError": "config",
    "resolve_knobs": "config",
    "make_buckets": "config",
    "nvfp4_fc1_norm_const": "config",
    "SHIPPED_KNOBS": "config",
    # weights.py (CPU-safe)
    "RubinMoeWeights": "weights",
    "NonRepresentableError": "weights",
    "prepare_weights": "weights",
    # experts.py (model integration)
    "Sm107MegaMoEExperts": "experts",
    "prepare_sm107_megamoe": "experts",
    "pd_prefill_worker": "experts",
    "select_rubin_buckets": "experts",
    # subcalls.py
    "PrefillSubcallExperts": "subcalls",
    "prefill_moe_policy": "subcalls",
    # die_local.py / dwdp.py
    "register_die_topology": "die_local",
    "restrict_local_expert_ids": "experts",
    # GPU runtime
    "RubinMegaMoE": "runtime",
    "require_sm107": "arch",
    "SymmetricArena": "symm_arena",
    "stage_inputs": "staging",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"{__name__}.{module}"), name)
