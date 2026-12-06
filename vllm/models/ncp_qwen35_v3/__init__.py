# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NCP Qwen3.5 v3: a three-tower model whose middle tower runs on a slower clock.

Importing this package registers the concept-clock attention backend by name, so
the engine resolves it without an entry of its own in the backend enum. The
recurrence's concept-clock backend needs no entry: the layer answers with the
class itself, and nothing looks that one up by name. The model class is the
package's only other export.
"""

from vllm.v1.attention.backends.registry import AttentionBackendEnum

from .common.model import NCPQwen35V3ForCausalLM

AttentionBackendEnum.register(
    "NCP_CONCEPT_MLA",
    "vllm.models.ncp_qwen35_v3.nvidia.concept_mla.NCPConceptMLABackend",
)

__all__ = ["NCPQwen35V3ForCausalLM"]
