# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Literal

from pydantic import Field

from vllm.config.utils import config

ExpertLoadStatsMode = Literal["disabled", "legacy", "explicit"]


def resolve_expert_load_stats_mode(
    config: "ExpertLoadStatsConfig | None",
    legacy_enabled: bool,
    *,
    eplb_enabled: bool = True,
) -> ExpertLoadStatsMode:
    if config is None:
        return "legacy" if eplb_enabled and legacy_enabled else "disabled"
    return "explicit" if config.enabled else "disabled"


@config
class ExpertLoadStatsConfig:
    """Opt-in physical expert load reporting and trace export."""

    enabled: bool = False
    """Collect physical expert loads without enabling or changing EPLB."""
    log_interval: int = Field(default=1000, ge=1)
    """Scheduler steps between latest-step balancedness reports."""
    window_size: int = Field(default=100, ge=1)
    """Scheduler steps retained for each JSONL trace report."""
    trace_output_dir: str | None = None
    """Optional JSONL trace directory; requires `enabled=true`."""
