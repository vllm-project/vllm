# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Row counts for vocabulary operations outside the model's forward context."""

from typing import TYPE_CHECKING

from vllm.config import ParallelConfig, ParallelGroup

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.dp_utils import DPSyncState


def needs_extra_dp_counts(config: ParallelConfig, draft_steps: int) -> bool:
    """Use the existing request maximum for ordinary full-DP sampling."""
    group = config.lm_head_dp_size
    # A strict subgroup can have a smaller maximum. PCP can change the
    # request count between dispatch and scoring.
    return group > 1 and (
        draft_steps > 0
        or group < config.data_parallel_size
        or config.prefill_context_parallel_size > 1
    )


def embedding_capacity(
    config: ParallelConfig, sync: "DPSyncState | None", padded_tokens: int
) -> int | None:
    """Pre-forward MM/prompt lookups use unpadded, possibly empty local IDs."""
    if (
        config.tensor_parallel_group_sizes.get(ParallelGroup.EMBED_TOKENS, 1)
        <= config.tensor_parallel_size
    ):
        return None
    if sync is None or config.embedding_dp_size == 1:
        return max(1, padded_tokens)
    return sync.max_tokens(config.data_parallel_rank, config.embedding_dp_size)
