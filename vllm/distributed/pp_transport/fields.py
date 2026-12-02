# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Common PP field names; models may also register custom string names."""

from enum import StrEnum


class PPTransportField(StrEnum):
    HIDDEN_STATES = "hidden_states"
    RESIDUAL = "residual"
    POSITIONS = "pp_positions"
