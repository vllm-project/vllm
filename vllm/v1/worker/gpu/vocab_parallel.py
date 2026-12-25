# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Row counts for vocabulary operations outside the model's forward context."""

from collections.abc import Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING

from vllm.config import ParallelConfig, ParallelGroup
from vllm.model_executor.layers.logits_processor import lmhead_step_capacity_context
from vllm.model_executor.layers.vocab_parallel_embedding import (
    embedding_step_capacity_context,
)
from vllm.model_executor.layers.vocab_parallel_exchange import vocab_graph_context

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.dp_utils import DPSyncState


def needs_extra_dp_counts(config: ParallelConfig, draft_steps: int) -> bool:
    """Use the existing request maximum for ordinary full-DP sampling."""
    if draft_steps:
        return config.has_cross_dp_tp
    group = config.lm_head_dp_size
    # A strict subgroup can have a smaller maximum. PCP can change the
    # request count between dispatch and scoring.
    return group > 1 and (
        group < config.data_parallel_size or config.prefill_context_parallel_size > 1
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


@contextmanager
def draft_vocab_context(
    config: ParallelConfig,
    sync: "DPSyncState | None",
    rows_per_request: int,
    query_len: int,
) -> Generator[None, None, None]:
    """Set the row counts for draft lookups and scoring."""
    if sync is None or not config.tensor_parallel_group_sizes:
        yield
        return
    num_reqs = sync.draft_num_reqs
    capacity = max(1, num_reqs * rows_per_request)
    # Lookups in a draft forward use its own DP metadata. A pre-forward
    # lookup must also fit a draft query on a previously idle replica.
    tokens = max(
        num_reqs * query_len,
        sync.max_tokens(config.data_parallel_rank, config.embedding_dp_size),
    )
    with vocab_capacity_context(tokens, capacity):
        yield


@contextmanager
def vocab_capacity_context(
    tokens: int, logits: int, *, graph: bool = False
) -> Generator[None, None, None]:
    """Bind eager or graph-bucket sizes, including pre/post-forward calls."""
    with (
        lmhead_step_capacity_context(logits),
        embedding_step_capacity_context(tokens),
        vocab_graph_context(graph),
    ):
        yield
