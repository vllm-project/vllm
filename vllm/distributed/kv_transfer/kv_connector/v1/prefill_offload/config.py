# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration and validation for PrefillOffloadConnector (`PR-1` Layerwise Slot
Reuse).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .base_config import (
    DEFAULT_DDR_CAPACITY_BYTES,
    BasePrefillOffloadConfig,
    _parse_min_int,
    parse_base_config_kwargs,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from .ddr_pool import OffloadGroupRole


@dataclass(frozen=True, slots=True)
class PrefillOffloadConfig(BasePrefillOffloadConfig):
    """Validated runtime settings for PrefillOffloadConnector (`PR-1` Layerwise Reuse).

    Supports TP + PP + DP/EP on NVIDIA Hopper (H), Blackwell (B), Rubin (R),
    and CPU fallback environments. Context Parallelism (PCP/DCP > 1) is
    explicitly rejected.
    """

    enable_layerwise_reuse: bool = False
    num_layerwise_rooms: int = 3
    enable_indexer_layerwise_reuse: bool = False
    num_indexer_rooms: int = 3
    enable_swa_layerwise_reuse: bool = False
    num_swa_rooms: int = 3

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

        base_kwargs, _ = parse_base_config_kwargs(
            vllm_config,
            force_reload_chunk_history=any_layerwise_reuse,
            force_strict_backpressure=any_layerwise_reuse,
            mode_label="Layerwise room reuse",
        )
        return cls(
            **base_kwargs,
            enable_layerwise_reuse=enable_layerwise_reuse,
            num_layerwise_rooms=num_layerwise_rooms,
            enable_indexer_layerwise_reuse=enable_indexer_layerwise_reuse,
            num_indexer_rooms=num_indexer_rooms,
            enable_swa_layerwise_reuse=enable_swa_layerwise_reuse,
            num_swa_rooms=num_swa_rooms,
        )


__all__ = [
    "DEFAULT_DDR_CAPACITY_BYTES",
    "PrefillOffloadConfig",
]
