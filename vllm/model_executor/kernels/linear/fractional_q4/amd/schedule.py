# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass

from .rdna3.types import Rdna3Config
from .rdna4.types import Rdna4Config

FractionalQ4GemmConfig = Rdna3Config | Rdna4Config


@dataclass(frozen=True, kw_only=True)
class FractionalQ4RowSplitConfig:
    split_row: int
    bulk: FractionalQ4GemmConfig
    tail: FractionalQ4GemmConfig

    def __post_init__(self):
        if self.split_row <= 0:
            raise ValueError("Expected a positive bulk row count")


@dataclass(frozen=True, kw_only=True)
class Schedule:
    config: FractionalQ4GemmConfig | FractionalQ4RowSplitConfig | None
    chunk_rows: int = 0
    batched: bool = False

    def __post_init__(self):
        if self.chunk_rows < 0:
            raise ValueError("Invalid chunk size")
