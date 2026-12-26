# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`Inkling2LoopForConditionalGeneration` on the CPU ops (see `cpu.patches`)."""

from .patches import apply

apply()

from ..nvidia.loop import Inkling2LoopForConditionalGeneration  # noqa: E402

__all__ = ["Inkling2LoopForConditionalGeneration"]
