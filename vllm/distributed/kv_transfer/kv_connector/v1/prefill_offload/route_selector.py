# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Module 3 (`PR-3`): Heterogeneous request early/late-bus route selector.

Classifies each scheduled request in a mixed Disaggregated Prefill batch into a
deterministic transfer bus route based on total context length `(H + Q)`,
matched history length `H`, and prefix hit ratio `H / (H + Q)`:

- `NONE`: cold miss (`H == 0`) — zero H2D history pages.
- `SWA_TAIL_EARLY`: sliding-window or circular tail group — early-bus window load.
- `FULL_EARLY`: dense early-bus H2D (`force_full_load = True`), used when
  `enable_sparse_load=False`, when `H < sparse_min_history_tokens`, when
  `(H + Q) < sparse_min_total_tokens`, when `H / (H + Q) < sparse_min_hit_ratio`,
  or when an explicit operator rule in `sparse_route_rules` selects `full_early`.
- `SPARSE_AUTO`: sparse load (`force_full_load = False`), delegating each `MAIN`
  layer to its topology bus (`SPARSE_EARLY` for `Delta > 0`, `SPARSE_LATE` for
  `Delta == 0`, and `FULL_EARLY` for dense prefix / KV-sharing target layers).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from .ddr_pool import OffloadGroupRole

if TYPE_CHECKING:
    from .config import PrefillOffloadConfig


class RouteDecisionKind(StrEnum):
    """Per-request H2D bus routing classification."""

    NONE = "none"
    SWA_TAIL_EARLY = "swa_tail_early"
    FULL_EARLY = "full_early"
    SPARSE_AUTO = "sparse_auto"


@dataclass(frozen=True, slots=True)
class RouteThresholdRule:
    """First-match-wins threshold rule over `(H + Q, H, H / (H + Q))`."""

    min_total_tokens: int = 0
    max_total_tokens: int | None = None
    min_history_tokens: int = 0
    min_hit_ratio: float = 0.0
    max_hit_ratio: float = 1.0
    route: RouteDecisionKind = RouteDecisionKind.SPARSE_AUTO

    def __post_init__(self) -> None:
        if self.route not in (
            RouteDecisionKind.FULL_EARLY,
            RouteDecisionKind.SPARSE_AUTO,
        ):
            raise ValueError(
                "RouteThresholdRule.route must be FULL_EARLY or SPARSE_AUTO, got "
                f"{self.route!r}"
            )
        if self.min_total_tokens < 0:
            raise ValueError(
                f"min_total_tokens must be >= 0, got {self.min_total_tokens}"
            )
        if (
            self.max_total_tokens is not None
            and self.max_total_tokens < self.min_total_tokens
        ):
            raise ValueError(
                f"max_total_tokens ({self.max_total_tokens}) < min_total_tokens "
                f"({self.min_total_tokens})"
            )
        if self.min_history_tokens < 0:
            raise ValueError(
                f"min_history_tokens must be >= 0, got {self.min_history_tokens}"
            )
        if not (0.0 <= self.min_hit_ratio <= 1.0):
            raise ValueError(
                f"min_hit_ratio must be in [0.0, 1.0], got {self.min_hit_ratio}"
            )
        if not (0.0 <= self.max_hit_ratio <= 1.0):
            raise ValueError(
                f"max_hit_ratio must be in [0.0, 1.0], got {self.max_hit_ratio}"
            )
        if self.max_hit_ratio < self.min_hit_ratio:
            raise ValueError(
                f"max_hit_ratio ({self.max_hit_ratio}) < min_hit_ratio "
                f"({self.min_hit_ratio})"
            )

    def matches(self, total_tokens: int, history_tokens: int, hit_ratio: float) -> bool:
        if total_tokens < self.min_total_tokens:
            return False
        if self.max_total_tokens is not None and total_tokens > self.max_total_tokens:
            return False
        if history_tokens < self.min_history_tokens:
            return False
        if hit_ratio < self.min_hit_ratio - 1e-12:
            return False
        return hit_ratio <= self.max_hit_ratio + 1e-12


def parse_route_threshold_rules(
    raw_rules: Any,
) -> tuple[RouteThresholdRule, ...]:
    """Validate and parse `sparse_route_rules` from `kv_connector_extra_config`."""
    if raw_rules is None:
        return ()
    if not isinstance(raw_rules, Sequence) or isinstance(raw_rules, (str, bytes)):
        raise ValueError(
            f"sparse_route_rules must be a list of rule dicts, got {raw_rules!r}"
        )

    parsed: list[RouteThresholdRule] = []
    allowed_routes = {
        RouteDecisionKind.FULL_EARLY.value: RouteDecisionKind.FULL_EARLY,
        RouteDecisionKind.SPARSE_AUTO.value: RouteDecisionKind.SPARSE_AUTO,
        "sparse": RouteDecisionKind.SPARSE_AUTO,
        "full": RouteDecisionKind.FULL_EARLY,
    }
    allowed_keys = {
        "min_total_tokens",
        "max_total_tokens",
        "min_history_tokens",
        "min_hit_ratio",
        "max_hit_ratio",
        "route",
    }
    for idx, entry in enumerate(raw_rules):
        if not isinstance(entry, dict):
            raise ValueError(f"sparse_route_rules[{idx}] must be a dict, got {entry!r}")
        unknown_keys = set(entry.keys()) - allowed_keys
        if unknown_keys:
            raise ValueError(
                f"sparse_route_rules[{idx}] contains unknown keys "
                f"{sorted(unknown_keys)}; "
                f"allowed keys are {sorted(allowed_keys)}"
            )
        min_tot = entry.get("min_total_tokens", 0)
        max_tot = entry.get("max_total_tokens")
        min_hist = entry.get("min_history_tokens", 0)
        min_hr = entry.get("min_hit_ratio", 0.0)
        max_hr = entry.get("max_hit_ratio", 1.0)
        raw_route = str(entry.get("route", RouteDecisionKind.SPARSE_AUTO.value)).lower()

        for int_key, int_val in (
            ("min_total_tokens", min_tot),
            ("max_total_tokens", max_tot),
            ("min_history_tokens", min_hist),
        ):
            if int_val is not None and (
                isinstance(int_val, bool) or not isinstance(int_val, int)
            ):
                raise ValueError(
                    f"sparse_route_rules[{idx}].{int_key} must be int, got {int_val!r}"
                )
        for flt_key, flt_val in (
            ("min_hit_ratio", min_hr),
            ("max_hit_ratio", max_hr),
        ):
            if isinstance(flt_val, bool) or not isinstance(flt_val, (int, float)):
                raise ValueError(
                    f"sparse_route_rules[{idx}].{flt_key} must be float, got "
                    f"{flt_val!r}"
                )
        if raw_route not in allowed_routes:
            raise ValueError(
                f"sparse_route_rules[{idx}].route must be one of "
                f"{sorted(allowed_routes)}, got {raw_route!r}"
            )
        try:
            parsed.append(
                RouteThresholdRule(
                    min_total_tokens=min_tot,
                    max_total_tokens=max_tot,
                    min_history_tokens=min_hist,
                    min_hit_ratio=float(min_hr),
                    max_hit_ratio=float(max_hr),
                    route=allowed_routes[raw_route],
                )
            )
        except ValueError as e:
            raise ValueError(f"sparse_route_rules[{idx}]: {e}") from e
    return tuple(parsed)


@dataclass(frozen=True, slots=True)
class RequestRouteDecision:
    """Resolved per-request H2D transfer route."""

    kind: RouteDecisionKind
    history_tokens: int
    query_tokens: int
    total_tokens: int
    hit_ratio: float
    force_full_load: bool


class RouteSelector:
    """Evaluates per-request H2D bus routes for heterogeneous prefill batches."""

    def __init__(self, config: PrefillOffloadConfig) -> None:
        self.config = config

    def select_request_route(
        self,
        history_tokens: int,
        query_tokens: int,
        *,
        group_role: OffloadGroupRole = OffloadGroupRole.MAIN,
    ) -> RequestRouteDecision:
        h = max(0, int(history_tokens))
        q = max(0, int(query_tokens))
        tot = h + q
        hr = (h / tot) if tot > 0 else 0.0

        if h <= 0:
            return RequestRouteDecision(
                kind=RouteDecisionKind.NONE,
                history_tokens=h,
                query_tokens=q,
                total_tokens=tot,
                hit_ratio=hr,
                force_full_load=True,
            )

        if group_role == OffloadGroupRole.SLIDING_WINDOW:
            return RequestRouteDecision(
                kind=RouteDecisionKind.SWA_TAIL_EARLY,
                history_tokens=h,
                query_tokens=q,
                total_tokens=tot,
                hit_ratio=hr,
                force_full_load=True,
            )

        if group_role != OffloadGroupRole.MAIN or not self.config.enable_sparse_load:
            return RequestRouteDecision(
                kind=RouteDecisionKind.FULL_EARLY,
                history_tokens=h,
                query_tokens=q,
                total_tokens=tot,
                hit_ratio=hr,
                force_full_load=True,
            )

        if self.config.sparse_route_rules:
            for rule in self.config.sparse_route_rules:
                if rule.matches(tot, h, hr):
                    is_full = rule.route != RouteDecisionKind.SPARSE_AUTO
                    return RequestRouteDecision(
                        kind=rule.route,
                        history_tokens=h,
                        query_tokens=q,
                        total_tokens=tot,
                        hit_ratio=hr,
                        force_full_load=is_full,
                    )

        if (
            h < self.config.sparse_min_history_tokens
            or tot < self.config.sparse_min_total_tokens
            or hr < self.config.sparse_min_hit_ratio - 1e-12
        ):
            return RequestRouteDecision(
                kind=RouteDecisionKind.FULL_EARLY,
                history_tokens=h,
                query_tokens=q,
                total_tokens=tot,
                hit_ratio=hr,
                force_full_load=True,
            )

        return RequestRouteDecision(
            kind=RouteDecisionKind.SPARSE_AUTO,
            history_tokens=h,
            query_tokens=q,
            total_tokens=tot,
            hit_ratio=hr,
            force_full_load=False,
        )


__all__ = [
    "RequestRouteDecision",
    "RouteDecisionKind",
    "RouteSelector",
    "RouteThresholdRule",
    "parse_route_threshold_rules",
]
