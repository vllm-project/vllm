# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""UltraQuant target backend for DFlash/DSpark hybrid KV.

Shipping ``ULTRAQUANT`` is unchanged. This backend is the name the AgentX
DFlash/DSpark lanes select (``ULTRAQUANT_SPEC_COMPAT``): kernel blocks are 64
only, so a hybrid manager page splits at 64 instead of 16.

It keeps UltraQuant's ``UNIFORM_BATCH`` graph support. Adaptive verification
needs ``ALWAYS`` (one FULL graph replayed for any per-request verify length),
which the UltraQuant decode metadata does not provide.
"""

from __future__ import annotations

from vllm.v1.attention.backend import MultipleOf
from vllm.v1.attention.backends.ultraquant_attn import UltraQuantAttentionBackend


class UltraQuantSpecCompatAttentionBackend(UltraQuantAttentionBackend):
    """UltraQuant target that keeps hybrid draft pages on a 64-token kernel view."""

    @staticmethod
    def get_name() -> str:
        return "ULTRAQUANT_SPEC_COMPAT"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        # FlyDSL D=256 wants a 64-token view. Offering 16 lets a hybrid page
        # split down to 16 and breaks the dense 64-way kernel stride.
        return [64]
