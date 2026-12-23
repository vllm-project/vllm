# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-request Table-3 mixed-batch route selector (`FULL_EARLY` vs `SPARSE`)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .config import (
    OffloadGroupRole,
    RouteThresholdRule,
    parse_route_threshold_rules,
)

if TYPE_CHECKING:
    from .config import LayerwiseOffloadConfig
    from .ddr_arena import OffloadGroupLayout

__all__ = [
    "RouteSelector",
    "RouteThresholdRule",
    "parse_route_threshold_rules",
]


class RouteSelector:
    """Decides per-(request, KV group) whether H2D uses dense `FULL_EARLY` DMA
    or Top-K `SPARSE` (`SPARSE_EARLY` / `SPARSE_LATE`) scatter.
    """

    def __init__(
        self,
        config: LayerwiseOffloadConfig,
        *,
        index_topk: int | None = None,
    ) -> None:
        self.config = config
        self.index_topk = index_topk

    def should_force_full(
        self,
        grp: OffloadGroupLayout,
        *,
        history_tokens: int,
        query_tokens: int,
        added_pages: int,
        expected_pages: int,
        is_sparse_group: bool,
        materialize_for_decode: bool = False,
    ) -> bool:
        if (
            not self.config.enable_sparse_load
            or not is_sparse_group
            or grp.role != OffloadGroupRole.MAIN
            or materialize_for_decode
            or added_pages <= 0
            or added_pages != expected_pages
            or history_tokens <= 0
        ):
            return True
        if (
            self.config.sparse_auto_full_when_topk_covers_history
            and self.index_topk is not None
            and self.index_topk > 0
            and history_tokens <= self.index_topk
        ):
            return True

        total_tokens = history_tokens + max(0, query_tokens)
        hit_ratio = (history_tokens / total_tokens) if total_tokens > 0 else 0.0
        for rule in self.config.sparse_route_rules:
            if rule.matches(total_tokens, history_tokens, hit_ratio):
                return rule.force_full

        return bool(
            history_tokens < self.config.sparse_min_history_tokens
            or (
                self.config.sparse_min_total_tokens > 0
                and total_tokens < self.config.sparse_min_total_tokens
            )
            or (
                self.config.sparse_min_hit_ratio > 0.0
                and hit_ratio + 1e-12 < self.config.sparse_min_hit_ratio
            )
        )
