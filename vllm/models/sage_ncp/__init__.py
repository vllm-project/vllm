# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sage-NCP model package and attention backend registration.

Purpose and Design
------------------
Exports ``SageNCPForCausalLM`` and ``SageNCPVLForConditionalGeneration``
and registers the ``NCP_CONCEPT_MLA`` attention backend with
``AttentionBackendEnum`` on package import so the engine can resolve
concept-clock MLA layers without modifying core backend enums.

Public Exports
--------------
- ``SageNCPForCausalLM``: Causal language model combining an encoder tower
  (text clock), predictor tower (concept clock), and decoder tower (text clock).
- ``SageNCPVLForConditionalGeneration``: Vision-language model pairing the
  Qwen3.5 Vision Transformer with ``SageNCPForCausalLM`` via input-layer
  embedding fusion and 1D RoPE.

Usage
-----
::

    from vllm.models.sage_ncp import (
        SageNCPForCausalLM,
        SageNCPVLForConditionalGeneration,
    )
"""

from vllm.v1.attention.backends.registry import AttentionBackendEnum

from .common.model import SageNCPForCausalLM
from .common.vl import SageNCPVLForConditionalGeneration

AttentionBackendEnum.register(
    "NCP_CONCEPT_MLA",
    "vllm.models.sage_ncp.nvidia.concept_mla.NCPConceptMLABackend",
)

__all__ = [
    "SageNCPForCausalLM",
    "SageNCPVLForConditionalGeneration",
]
