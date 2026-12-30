# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`Inkling2ForConditionalGeneration` on the CPU ops (see `cpu.patches`)."""

from .patches import apply

apply()

from ..nvidia.model import Inkling2ForConditionalGeneration  # noqa: E402

__all__ = ["Inkling2ForConditionalGeneration"]
