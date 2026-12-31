# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Static linear projection contract shared by weight loading and execution."""

from dataclasses import dataclass

from .amd.types import Layout, Operation


@dataclass(frozen=True, kw_only=True)
class LinearBinding:
    arch: str
    num_cu: int
    tp_size: int
    operation: Operation
    bits: int
    layout: Layout
