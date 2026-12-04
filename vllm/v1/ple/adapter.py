# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import torch

from .types import PLETableSpec

if TYPE_CHECKING:
    from vllm.config import VllmConfig


@dataclass(frozen=True)
class PLELookup:
    """CPU lookup for one immutable table. Only the provider may call load_table."""

    table: PLETableSpec
    rows_per_token: int
    # Hash the suffix tokens[start:] with its left context. Preserve row order
    # and duplicates in a contiguous, one-dimensional CPU int64 tensor.
    row_ids: Callable[[Sequence[int], int], torch.Tensor]
    load_table: Callable[[], torch.Tensor]


@dataclass(frozen=True)
class PLEStagingTarget:
    """One worker staging destination and its consumer's readiness event."""

    rows: torch.Tensor
    ready: torch.Event
    token_byte_offset: int = 0
    token_nbytes: int | None = None


@runtime_checkable
class PLEModelAdapter(Protocol):
    @classmethod
    def build_ple_lookup(cls, config: "VllmConfig") -> PLELookup:
        """Bind checkpoint metadata in EngineCore without materializing the table."""
        ...

    def get_ple_staging_targets(self) -> Sequence[PLEStagingTarget]:
        """Return this rank's ordered staging destinations."""
        ...
