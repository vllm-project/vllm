# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NCP Qwen3.5 v3 model package and attention backend registration.

Purpose and Design
------------------
Exports ``NCPQwen35V3ForCausalLM`` and ``NCPQwen35V3VLForConditionalGeneration``
and registers the ``NCP_CONCEPT_MLA`` attention backend with
``AttentionBackendEnum`` on package import so the engine can resolve
concept-clock MLA layers without modifying core backend enums.

Public Exports
--------------
- ``NCPQwen35V3ForCausalLM``: Causal language model combining an encoder tower
  (text clock), predictor tower (concept clock), and decoder tower (text clock).
- ``NCPQwen35V3VLForConditionalGeneration``: Vision-language model pairing the
  Qwen3.5 Vision Transformer with ``NCPQwen35V3ForCausalLM`` via input-layer
  embedding fusion and 1D RoPE.

Usage
-----
::

    from vllm.models.ncp_qwen35_v3 import (
        NCPQwen35V3ForCausalLM,
        NCPQwen35V3VLForConditionalGeneration,
    )
"""

from vllm.v1.attention.backends.registry import AttentionBackendEnum

from .common.model import NCPQwen35V3ForCausalLM
from .common.vl import NCPQwen35V3VLForConditionalGeneration

AttentionBackendEnum.register(
    "NCP_CONCEPT_MLA",
    "vllm.models.ncp_qwen35_v3.nvidia.concept_mla.NCPConceptMLABackend",
)

__all__ = [
    "NCPQwen35V3ForCausalLM",
    "NCPQwen35V3VLForConditionalGeneration",
]
