# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DCP ShardQ gathered context (see `context`). `gather` imports `cutlass`, so
the constants live here."""

from typing import TYPE_CHECKING

from vllm.utils.math_utils import cdiv

if TYPE_CHECKING:
    from vllm.config import VllmConfig

PAGE_TOKENS = 64
# Workspace block tables are padded to whole multiples of this many pages, so
# their per-request stride has one Triton specialization.
TABLE_PAGES_ALIGN = 16


def workspace_pages(vllm_config: "VllmConfig") -> int:
    """Workspace pages: `max_model_len` tokens, each request rounded up."""
    return (
        cdiv(vllm_config.model_config.max_model_len, PAGE_TOKENS)
        + vllm_config.scheduler_config.max_num_seqs
    )


def scheduler_workspace_pages(vllm_config: "VllmConfig") -> int | None:
    """The workspace pages the scheduler fits each step's prefill context in,
    or None when DCP ShardQ does not apply (no DCP, `sparse_mla_shard_q` off,
    or no sparse MLA). A step whose prefill requests overflow the workspace
    takes the DCP path, whose context-sized buffers the memory profile run
    does not reserve (`context.reserve_dcp_shardq`)."""
    model_config = vllm_config.model_config
    if (
        vllm_config.parallel_config.decode_context_parallel_size == 1
        or not vllm_config.attention_config.sparse_mla_shard_q
        or not model_config.use_mla
        or getattr(model_config.hf_text_config, "index_topk", None) is None
    ):
        return None
    return workspace_pages(vllm_config)
