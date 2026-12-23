# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layerwise weight reloading utilities for vLLM.

This module provides functionality to reload model weights layer-by-layer,
which is useful for weight updates without full model reconstruction.

Limitations:
1. Composition with CPU offloading has not been implemented
2. Tied parameters will only reflect processing from one of the parent layers (for
   example, only processing from embed_tokens will have an effect)
3. This design assumes that the number of weights loaded from disk is the same as the
   number of weights created at model init time. This is not true for quant methods
   which (1) pad weights or (2) load qkv weights into the same parameter. Both of these
   cases are non-issues for today's quant methods, but future quantizations may cause
   reloading to fail
"""

__all__ = [
    "record_metadata_for_reloading",
    "initialize_layerwise_reload",
    "finalize_layerwise_processing",
    "finalize_layerwise_reload",
    "finish_reload",
    "LoadPlan",
    "PaddingSpec",
    "SparsePlan",
    "check_plannable",
    "check_sparse_plannable",
    "fill_padding_regions",
    "get_padding_specs",
    "load_planned",
    "plan_loads",
    "set_padding_specs",
    "maybe_rewrap_lora",
    "maybe_unwrap_lora",
    "start_reload",
    "weight_update_active",
]

from .layerwise import (
    finalize_layerwise_processing,
    finalize_layerwise_reload,
    initialize_layerwise_reload,
    record_metadata_for_reloading,
)
from .lifecycle import (
    finish_reload,
    maybe_rewrap_lora,
    maybe_unwrap_lora,
    start_reload,
    weight_update_active,
)
from .padding import (
    PaddingSpec,
    fill_padding_regions,
    get_padding_specs,
    set_padding_specs,
)
from .plan import (
    LoadPlan,
    SparsePlan,
    check_plannable,
    check_sparse_plannable,
    load_planned,
    plan_loads,
)
