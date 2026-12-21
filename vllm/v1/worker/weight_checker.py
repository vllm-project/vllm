# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-level weight checker model resolution, digests, and resets."""

from typing import TYPE_CHECKING, Literal

import torch.nn as nn

from vllm.distributed.parallel_state import get_pcp_group, get_pp_group, get_tp_group
from vllm.model_executor.model_loader.weight_checksum import (
    WeightCheckerConflictError,
    WeightCheckerModel,
    compute_tensor_digests,
    has_weight_data,
    zero_weights,
)

if TYPE_CHECKING:
    from vllm.config import ParallelConfig
    from vllm.v1.worker.gpu_worker import Worker


def _rank_prefix(parallel_config: "ParallelConfig") -> str:
    # data_parallel_rank is 0 in dense workers; only the index is unique.
    dp = parallel_config.data_parallel_index
    pp = get_pp_group().rank_in_group
    pcp = get_pcp_group().rank_in_group
    tp = get_tp_group().rank_in_group
    return f"dp{dp}:pp{pp}:pcp{pcp}:tp{tp}:"


def _resolve_models(
    worker: "Worker",
    action: Literal["compute weight checksums", "reset weights"],
    model: WeightCheckerModel,
) -> list[tuple[str, nn.Module]]:
    if worker._weights_asleep:
        raise WeightCheckerConflictError(
            f"Cannot {action} while weight memory is asleep."
        )
    if worker._weight_update_active or worker.has_incomplete_weight_update():
        raise WeightCheckerConflictError(
            f"Cannot {action} during an active or incomplete weight update."
        )
    if (
        action == "reset weights"
        and model in ("draft", "both")
        and worker.parallel_config.pipeline_parallel_size > 1
    ):
        raise WeightCheckerConflictError(
            "Cannot reset draft weights with pipeline parallelism."
        )

    draft: nn.Module | None = None
    if model in ("draft", "both"):
        if not worker._has_resident_draft_config():
            raise WeightCheckerConflictError(
                "Weight Checker requires a resident speculative draft model."
            )
        # The draft runs on the last PP stage, including when its own PP size is 1.
        draft = worker._resident_draft()
        if draft is None and get_pp_group().is_last_rank:
            raise WeightCheckerConflictError(
                f"Missing resident draft model on "
                f"{_rank_prefix(worker.parallel_config)}"
            )
        if draft is not None and not has_weight_data(draft):
            raise WeightCheckerConflictError(
                "Weight Checker requires a draft model with nonempty weights."
            )

    models: list[tuple[str, nn.Module]] = []
    if model in ("target", "both"):
        models.append(("target", worker.get_model()))
    if draft is not None:
        models.append(("draft", draft))
    return models


def compute_worker_weight_checksums(
    worker: "Worker",
    model: WeightCheckerModel,
) -> dict[str, str]:
    resolved = _resolve_models(worker, "compute weight checksums", model)
    rank_prefix = _rank_prefix(worker.parallel_config)
    checksums: dict[str, str] = {}
    for role, module in resolved:
        # Target keys stay unprefixed so target and both baselines share them.
        prefix = rank_prefix if role == "target" else f"{role}:{rank_prefix}"
        checksums.update(
            (prefix + key, digest)
            for key, digest in compute_tensor_digests(module).items()
        )
    return checksums


def reset_worker_weights(
    worker: "Worker",
    model: WeightCheckerModel,
) -> None:
    """Validate the selection and zero the selected models' weights in place."""
    resolved = _resolve_models(worker, "reset weights", model)

    for role, module in resolved:
        if role == "target":
            continue
        # This model-specific hook only runs after target updates.
        if getattr(module, "refresh_derived_weights", None) is not None:
            raise WeightCheckerConflictError(
                "Cannot reset draft weights with model-specific derived weights "
                "that require a target update to refresh."
            )
        if not worker.supports_draft_weight_updates():
            raise WeightCheckerConflictError(
                "Draft reset requires a backend that supports draft weight updates."
            )

    for _, module in resolved:
        zero_weights(module)
    worker.synchronize_device()
