# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime configuration for dual-clock dynamic-chunking models."""

from dataclasses import dataclass
from typing import Any

POLICIES: tuple[str, ...] = ("auto", "conditional", "periodic")


@dataclass(frozen=True, slots=True)
class DynamicChunkConfig:
    """Validated runtime settings for dual-clock dynamic-chunking execution.

    Read from `vllm_config.additional_config.get("dynamic_chunk", {})`.

    Attributes:
        policy: Execution scheduling policy (`"auto"`, `"conditional"`, or
            `"periodic"`). `"auto"` selects between GPU-autonomous conditional
            CUDA graphs and monolithic periodic macro-graphs based on empirical
            stage latency curves and live batch statistics.
        macro_horizon: Fixed local-byte ticks per macro-step (`0` = automatic).
        event_cap: Maximum global rows dispatched per fire (`0` = automatic).
        threshold_k: Boundary backlog trigger for conditional firing
            (`0` = automatic).
        max_staleness: Maximum ticks a stalled request may wait before forcing
            a global step.
        max_stretch: Maximum allowed step-stretch ratio for policy optimization.
        mono_min_batch: Minimum batch bucket eligible for static monolithic
            periodic graphs.
        chunk_clock_kv: Allocate global KV blocks per committed chunk rather
            than per byte.
        boundary_prob_hint: Initial boundary hazard estimate in `(0, 1]`.
        use_age_priority: Compact due slots in oldest-wait-age-first order.
        heterogeneous_p: Adapt periodic schedules to per-request hazard spread.

    """

    policy: str = "auto"
    macro_horizon: int = 0
    event_cap: int = 0
    threshold_k: int = 0
    max_staleness: int = 12
    max_stretch: float = 1.35
    mono_min_batch: int = 4
    chunk_clock_kv: bool = True
    boundary_prob_hint: float = 0.21
    use_age_priority: bool = True
    heterogeneous_p: bool = True

    def __post_init__(self) -> None:
        if self.policy not in POLICIES:
            raise ValueError(
                f"Unsupported dynamic_chunk policy {self.policy!r}; "
                f"expected one of {POLICIES}"
            )
        if self.macro_horizon < 0 or self.event_cap < 0 or self.threshold_k < 0:
            raise ValueError(
                "macro_horizon, event_cap, and threshold_k must be non-negative"
            )
        if self.max_staleness < 1:
            raise ValueError(f"max_staleness must be >= 1, got {self.max_staleness}")
        if self.max_stretch < 1.0:
            raise ValueError(f"max_stretch must be >= 1.0, got {self.max_stretch}")
        if not (0.0 < self.boundary_prob_hint <= 1.0):
            raise ValueError(
                f"boundary_prob_hint must lie in (0, 1], got {self.boundary_prob_hint}"
            )

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "DynamicChunkConfig":
        """Construct a validated config from a dictionary."""
        if not raw:
            return cls()
        return cls(
            policy=str(raw.get("policy", "auto")),
            macro_horizon=int(raw.get("macro_horizon", 0)),
            event_cap=int(raw.get("event_cap", 0)),
            threshold_k=int(raw.get("threshold_k", 0)),
            max_staleness=int(raw.get("max_staleness", 12)),
            max_stretch=float(raw.get("max_stretch", 1.35)),
            mono_min_batch=int(raw.get("mono_min_batch", 4)),
            chunk_clock_kv=bool(raw.get("chunk_clock_kv", True)),
            boundary_prob_hint=float(raw.get("boundary_prob_hint", 0.21)),
            use_age_priority=bool(raw.get("use_age_priority", True)),
            heterogeneous_p=bool(raw.get("heterogeneous_p", True)),
        )

    @classmethod
    def from_vllm_config(cls, vllm_config: Any) -> "DynamicChunkConfig":
        """Extract `DynamicChunkConfig` from `vllm_config.additional_config`."""
        extra = getattr(vllm_config, "additional_config", None)
        if isinstance(extra, dict):
            sub = extra.get("dynamic_chunk")
            if isinstance(sub, cls):
                return sub
            if isinstance(sub, dict):
                return cls.from_dict(sub)
        return cls()
