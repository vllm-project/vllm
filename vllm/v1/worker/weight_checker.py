# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-level weight checker model resolution, digests, and resets."""

from collections.abc import Callable
from typing import TYPE_CHECKING, get_args

import torch.nn as nn

from vllm.distributed.parallel_state import get_pcp_group, get_pp_group, get_tp_group
from vllm.model_executor.model_loader.weight_checksum import (
    compute_tensor_digests,
    has_weight_data,
    zero_weights,
)
from vllm.v1.engine import (
    WeightCheckerConflict,
    WeightCheckerModel,
    WeightChecksumsResult,
    WeightResetResult,
)

if TYPE_CHECKING:
    from vllm.config import ParallelConfig, SpeculativeConfig


def _conflict(error: str) -> WeightCheckerConflict:
    return {"status": "conflict", "error": error}


def _rank_prefix(parallel_config: "ParallelConfig") -> str:
    # data_parallel_rank is 0 in dense workers; only the index is unique.
    dp = parallel_config.data_parallel_index
    pp = get_pp_group().rank_in_group
    pcp = get_pcp_group().rank_in_group
    tp = get_tp_group().rank_in_group
    return f"dp{dp}:pp{pp}:pcp{pcp}:tp{tp}:"


def _resolve_models(
    model: WeightCheckerModel,
    parallel_config: "ParallelConfig",
    speculative_config: "SpeculativeConfig | None",
    get_model: Callable[[], nn.Module],
    get_draft_model: Callable[[], nn.Module | None],
) -> list[tuple[str, nn.Module]] | WeightCheckerConflict:
    if model not in get_args(WeightCheckerModel):
        return _conflict(f"Invalid Weight Checker model selection: {model!r}")

    draft: nn.Module | None = None
    if model in ("draft", "both"):
        if (
            speculative_config is None
            or speculative_config.draft_model_config is None
            or speculative_config.prefill_context_kv_only
        ):
            return _conflict(
                "Weight Checker requires a resident speculative draft model."
            )
        # The draft runs on the last PP stage, including when its own PP size is 1.
        draft = get_draft_model()
        if draft is None and get_pp_group().is_last_rank:
            return _conflict(
                f"Missing resident draft model on {_rank_prefix(parallel_config)}"
            )
        if draft is not None and not has_weight_data(draft):
            return _conflict(
                "Weight Checker requires a draft model with nonempty weights."
            )

    models: list[tuple[str, nn.Module]] = []
    if model in ("target", "both"):
        models.append(("target", get_model()))
    if draft is not None:
        models.append(("draft", draft))
    return models


def compute_worker_weight_checksums(
    model: WeightCheckerModel,
    parallel_config: "ParallelConfig",
    speculative_config: "SpeculativeConfig | None",
    get_model: Callable[[], nn.Module],
    get_draft_model: Callable[[], nn.Module | None],
    *,
    weight_update_active: bool = False,
    has_incomplete_weight_update: bool = False,
) -> WeightChecksumsResult:
    if weight_update_active or has_incomplete_weight_update:
        return _conflict(
            "Cannot compute weight checksums during an active or incomplete "
            "weight update."
        )
    resolved = _resolve_models(
        model, parallel_config, speculative_config, get_model, get_draft_model
    )
    if isinstance(resolved, dict):
        return resolved

    rank_prefix = _rank_prefix(parallel_config)
    checksums: dict[str, str] = {}
    for role, module in resolved:
        # Target keys stay unprefixed so target and both baselines share them.
        prefix = rank_prefix if role == "target" else f"{role}:{rank_prefix}"
        checksums.update(
            (prefix + key, digest)
            for key, digest in compute_tensor_digests(module).items()
        )
    return {"status": "ok", "checksums": checksums}


def reset_worker_weights(
    model: WeightCheckerModel,
    parallel_config: "ParallelConfig",
    speculative_config: "SpeculativeConfig | None",
    get_model: Callable[[], nn.Module],
    get_draft_model: Callable[[], nn.Module | None],
    supports_draft_weight_updates: Callable[[], bool],
    *,
    weight_update_active: bool = False,
    has_incomplete_weight_update: bool = False,
) -> WeightResetResult:
    """Validate the selection and zero the selected models' weights in place."""
    if weight_update_active or has_incomplete_weight_update:
        return _conflict(
            "Cannot reset weights during an active or incomplete weight update."
        )
    if model in ("draft", "both") and parallel_config.pipeline_parallel_size > 1:
        return _conflict("Cannot reset draft weights with pipeline parallelism.")

    resolved = _resolve_models(
        model, parallel_config, speculative_config, get_model, get_draft_model
    )
    if isinstance(resolved, dict):
        return resolved

    for role, module in resolved:
        if role == "target":
            continue
        # This model-specific hook only runs after target updates.
        if getattr(module, "refresh_derived_weights", None) is not None:
            return _conflict(
                "Cannot reset draft weights with model-specific derived weights "
                "that require a target update to refresh."
            )
        if not supports_draft_weight_updates():
            return _conflict(
                "Draft reset requires a backend that supports draft weight updates."
            )

    for _, module in resolved:
        zero_weights(module)
    return {"status": "ok"}
