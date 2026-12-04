# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The per-layer ReplaySSM runtime state, shared by the Mamba2 and Gated
DeltaNet ReplaySSM decodes."""

from dataclasses import dataclass


@dataclass(slots=True)
class ReplaySSMLayerState:
    """Held by a ReplaySSM layer as `ssu_state`."""

    buffer_len: int
