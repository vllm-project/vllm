# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-level weight checker conflicts, digests, and resets."""

from typing import TYPE_CHECKING

import torch.nn as nn

from vllm.distributed.parallel_state import get_pcp_group, get_pp_group, get_tp_group
from vllm.model_executor.model_loader.weight_checksum import (
    WeightCheckerModel,
    compute_tensor_digests,
    zero_weights,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker


def weight_checker_conflict(
    worker: "Worker", model: WeightCheckerModel, reset: bool
) -> str | None:
    """Why the request cannot run on this worker, or None; it changes no state."""
    if model == "target":
        return None
    if not worker.has_resident_draft_config():
        return "Weight checker requires a resident speculative draft model."
    if not reset:
        return None
    if worker.parallel_config.pipeline_parallel_size > 1:
        return "Cannot reset draft weights with pipeline parallelism."
    if not worker.supports_draft_weight_updates():
        return "Draft reset requires a backend that supports draft weight updates."
    # This model-specific hook only runs after target updates.
    draft = worker.get_resident_draft_model()
    if getattr(draft, "refresh_derived_weights", None) is not None:
        return (
            "Cannot reset draft weights with model-specific derived weights "
            "that require a target update to refresh."
        )
    return None


def _models(worker: "Worker", model: WeightCheckerModel) -> list[tuple[str, nn.Module]]:
    models = []
    if model != "draft":
        models.append(("target", worker.get_model()))
    # Only the last PP stage holds the draft.
    if model != "target" and (draft := worker.get_resident_draft_model()) is not None:
        models.append(("draft", draft))
    return models


def compute_worker_weight_checksums(
    worker: "Worker", model: WeightCheckerModel, hash_algorithm: str = "sha256"
) -> dict[str, str]:
    # data_parallel_rank is 0 in dense workers; only the index is unique.
    dp = worker.parallel_config.data_parallel_index
    pp = get_pp_group().rank_in_group
    pcp = get_pcp_group().rank_in_group
    tp = get_tp_group().rank_in_group
    rank_prefix = f"dp{dp}:pp{pp}:pcp{pcp}:tp{tp}:"
    checksums: dict[str, str] = {}
    for role, module in _models(worker, model):
        # Target keys stay unprefixed so target and both baselines share them.
        prefix = rank_prefix if role == "target" else f"{role}:{rank_prefix}"
        checksums.update(
            (prefix + key, digest)
            for key, digest in compute_tensor_digests(module, hash_algorithm).items()
        )
    return checksums


def reset_worker_weights(worker: "Worker", model: WeightCheckerModel) -> None:
    for _, module in _models(worker, model):
        zero_weights(module)
    worker.synchronize_device()
