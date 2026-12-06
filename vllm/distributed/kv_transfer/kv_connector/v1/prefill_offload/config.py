# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration and validation for PrefillOffloadConnector (`PR-2` On-Demand Sparse
Load).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .base_config import (
    DEFAULT_DDR_CAPACITY_BYTES,
    BasePrefillOffloadConfig,
    _parse_min_int,
    _parse_optional_min_int,
    parse_base_config_kwargs,
)
from .sparse_load import _infer_default_sparse_min_history_tokens

if TYPE_CHECKING:
    from vllm.config import VllmConfig


@dataclass(frozen=True, slots=True)
class PrefillOffloadConfig(BasePrefillOffloadConfig):
    """Validated runtime settings for PrefillOffloadConnector (`PR-2` On-Demand Sparse
    Load).

    Supports TP + PP + DP/EP on NVIDIA Hopper (H), Blackwell (B), Rubin (R),
    and CPU fallback environments. Context Parallelism (PCP/DCP > 1) is
    explicitly rejected.
    """

    enable_sparse_load: bool = False
    sparse_min_history_tokens: int = 256
    sparse_lookahead_delta: int | None = None
    sparse_init_blocks: int | None = None
    sparse_local_blocks: int | None = None
    sparse_block_size: int | None = None

    def __post_init__(self) -> None:
        self._validate_base_invariants()
        for name, min_val in (
            ("sparse_min_history_tokens", 0),
            ("sparse_lookahead_delta", 0),
            ("sparse_init_blocks", 0),
            ("sparse_local_blocks", 0),
            ("sparse_block_size", 1),
        ):
            val = getattr(self, name)
            if val is not None and val < min_val:
                raise ValueError(f"{name} must be >= {min_val}, got {val!r}")

    @classmethod
    def from_vllm_config(cls, vllm_config: VllmConfig) -> PrefillOffloadConfig:
        base_kwargs, extra = parse_base_config_kwargs(
            vllm_config,
            mode_label="On-demand sparse load",
        )
        enable_sparse_load = bool(extra.get("enable_sparse_load", False))
        default_min_hist = _infer_default_sparse_min_history_tokens(vllm_config)
        sparse_min_history_tokens = _parse_min_int(
            extra, "sparse_min_history_tokens", default_min_hist, min_val=0
        )
        sparse_lookahead_delta = _parse_optional_min_int(
            extra, "sparse_lookahead_delta", min_val=0
        )
        sparse_init_blocks = _parse_optional_min_int(
            extra, "sparse_init_blocks", min_val=0
        )
        sparse_local_blocks = _parse_optional_min_int(
            extra, "sparse_local_blocks", min_val=0
        )
        sparse_block_size = _parse_optional_min_int(
            extra, "sparse_block_size", min_val=1
        )
        return cls(
            **base_kwargs,
            enable_sparse_load=enable_sparse_load,
            sparse_min_history_tokens=sparse_min_history_tokens,
            sparse_lookahead_delta=sparse_lookahead_delta,
            sparse_init_blocks=sparse_init_blocks,
            sparse_local_blocks=sparse_local_blocks,
            sparse_block_size=sparse_block_size,
        )


__all__ = [
    "DEFAULT_DDR_CAPACITY_BYTES",
    "PrefillOffloadConfig",
]
