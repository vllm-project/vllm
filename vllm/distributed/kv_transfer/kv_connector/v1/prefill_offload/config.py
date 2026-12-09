# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified configuration for PrefillOffloadConnector (`PR-3` Hybrid Confluence)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .base_config import (
    DEFAULT_DDR_CAPACITY_BYTES,
    BasePrefillOffloadConfig,
    _parse_min_int,
    _parse_optional_min_int,
    _parse_unit_float,
    parse_base_config_kwargs,
)
from .route_selector import RouteThresholdRule, parse_route_threshold_rules
from .sparse_load import _infer_default_sparse_min_history_tokens

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from .ddr_pool import OffloadGroupRole


@dataclass(frozen=True, slots=True)
class PrefillOffloadConfig(BasePrefillOffloadConfig):
    """Validated runtime settings for PrefillOffloadConnector (`PR-3` Hybrid
    Confluence).

    Supports TP + PP + DP/EP on NVIDIA Hopper (H), Blackwell (B), Rubin (R),
    and CPU fallback environments. Context Parallelism (PCP/DCP > 1) is
    explicitly rejected.
    """

    # Module 1: Layerwise Slot Reuse (`B_main`, `B_idx`, `B_swa`)
    enable_layerwise_reuse: bool = False
    num_layerwise_rooms: int = 3
    enable_indexer_layerwise_reuse: bool = False
    num_indexer_rooms: int = 3
    enable_swa_layerwise_reuse: bool = False
    num_swa_rooms: int = 3

    # Module 2: On-Demand Sparse Load
    enable_sparse_load: bool = False
    sparse_min_history_tokens: int = 256
    sparse_lookahead_delta: int | None = None
    sparse_init_blocks: int | None = None
    sparse_local_blocks: int | None = None
    sparse_block_size: int | None = None

    # Module 3: Hybrid Confluence Routing
    sparse_min_total_tokens: int = 0
    sparse_min_hit_ratio: float = 0.0
    sparse_route_rules: tuple[RouteThresholdRule, ...] = ()

    def __post_init__(self) -> None:
        self._validate_base_invariants()
        if (
            self.num_layerwise_rooms < 2
            or self.num_indexer_rooms < 2
            or self.num_swa_rooms < 2
        ):
            raise ValueError(
                "Room counts (num_layerwise_rooms, num_indexer_rooms, num_swa_rooms) "
                "must all be >= 2."
            )
        if self.any_layerwise_reuse:
            if not self.reload_chunk_history:
                raise ValueError(
                    "Layerwise room reuse requires reload_chunk_history=True "
                    "so rotated HBM rooms are restored across multi-chunk prefill "
                    "steps."
                )
            if not self.strict_admission_backpressure:
                raise ValueError(
                    "Layerwise room reuse requires strict_admission_backpressure=True "
                    "so DDR offload blocks are never dropped while HBM rooms are "
                    "reused."
                )
        if not (0.0 <= self.sparse_min_hit_ratio <= 1.0):
            raise ValueError(
                "sparse_min_hit_ratio must be in [0.0, 1.0], got "
                f"{self.sparse_min_hit_ratio!r}"
            )
        for name, min_val in (
            ("sparse_min_history_tokens", 0),
            ("sparse_min_total_tokens", 0),
            ("sparse_lookahead_delta", 0),
            ("sparse_init_blocks", 0),
            ("sparse_local_blocks", 0),
            ("sparse_block_size", 1),
        ):
            val = getattr(self, name)
            if val is not None and val < min_val:
                raise ValueError(f"{name} must be >= {min_val}, got {val!r}")

    @property
    def any_layerwise_reuse(self) -> bool:
        """Return True when any KV role (`MAIN`, `INDEXER`, `SLIDING_WINDOW`) uses
        `B`-room reuse.
        """
        return bool(
            self.enable_layerwise_reuse
            or self.enable_indexer_layerwise_reuse
            or self.enable_swa_layerwise_reuse
        )

    def rooms_for_role(self, role: OffloadGroupRole) -> int | None:
        """Return target physical HBM room count for `role`, or `None` if unrotated."""
        from .ddr_pool import OffloadGroupRole

        if role == OffloadGroupRole.MAIN and self.enable_layerwise_reuse:
            return self.num_layerwise_rooms
        if role == OffloadGroupRole.INDEXER and self.enable_indexer_layerwise_reuse:
            return self.num_indexer_rooms
        if role == OffloadGroupRole.SLIDING_WINDOW and self.enable_swa_layerwise_reuse:
            return self.num_swa_rooms
        return None

    @classmethod
    def from_vllm_config(cls, vllm_config: VllmConfig) -> PrefillOffloadConfig:
        kv_transfer_config = vllm_config.kv_transfer_config
        extra = (
            kv_transfer_config.kv_connector_extra_config
            if kv_transfer_config is not None
            else None
        ) or {}

        enable_layerwise_reuse = bool(extra.get("enable_layerwise_reuse", False))
        enable_indexer_layerwise_reuse = bool(
            extra.get("enable_indexer_layerwise_reuse", False)
        )
        enable_swa_layerwise_reuse = bool(
            extra.get("enable_swa_layerwise_reuse", False)
        )
        any_layerwise_reuse = (
            enable_layerwise_reuse
            or enable_indexer_layerwise_reuse
            or enable_swa_layerwise_reuse
        )

        num_layerwise_rooms = _parse_min_int(extra, "num_layerwise_rooms", 3, min_val=2)
        num_indexer_rooms = _parse_min_int(
            extra, "num_indexer_rooms", num_layerwise_rooms, min_val=2
        )
        num_swa_rooms = _parse_min_int(
            extra, "num_swa_rooms", num_layerwise_rooms, min_val=2
        )

        spec_cfg = getattr(vllm_config, "speculative_config", None)
        num_spec_toks = int(getattr(spec_cfg, "num_speculative_tokens", 0) or 0)
        if any_layerwise_reuse and num_spec_toks > 1:
            raise ValueError(
                "PrefillOffloadConnector layerwise room reuse is a pure "
                "Disaggregated Prefill P-node mode and does not support "
                "multi-step speculative decoding "
                f"(num_speculative_tokens={num_spec_toks} > 1)."
            )

        base_kwargs, extra = parse_base_config_kwargs(
            vllm_config,
            force_reload_chunk_history=any_layerwise_reuse,
            force_strict_backpressure=any_layerwise_reuse,
            mode_label="Layerwise room reuse",
        )

        enable_sparse_load = bool(extra.get("enable_sparse_load", False))
        default_min_hist = _infer_default_sparse_min_history_tokens(vllm_config)
        sparse_min_history_tokens = _parse_min_int(
            extra, "sparse_min_history_tokens", default_min_hist, min_val=0
        )
        sparse_min_total_tokens = _parse_min_int(
            extra, "sparse_min_total_tokens", 0, min_val=0
        )
        sparse_min_hit_ratio = _parse_unit_float(extra, "sparse_min_hit_ratio", 0.0)
        sparse_route_rules = parse_route_threshold_rules(
            extra.get("sparse_route_rules")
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
            enable_layerwise_reuse=enable_layerwise_reuse,
            num_layerwise_rooms=num_layerwise_rooms,
            enable_indexer_layerwise_reuse=enable_indexer_layerwise_reuse,
            num_indexer_rooms=num_indexer_rooms,
            enable_swa_layerwise_reuse=enable_swa_layerwise_reuse,
            num_swa_rooms=num_swa_rooms,
            enable_sparse_load=enable_sparse_load,
            sparse_min_history_tokens=sparse_min_history_tokens,
            sparse_lookahead_delta=sparse_lookahead_delta,
            sparse_init_blocks=sparse_init_blocks,
            sparse_local_blocks=sparse_local_blocks,
            sparse_block_size=sparse_block_size,
            sparse_min_total_tokens=sparse_min_total_tokens,
            sparse_min_hit_ratio=sparse_min_hit_ratio,
            sparse_route_rules=sparse_route_rules,
        )


__all__ = [
    "DEFAULT_DDR_CAPACITY_BYTES",
    "PrefillOffloadConfig",
]
