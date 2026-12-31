# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.config_utils import create_test_vllm_config
from vllm.v1.attention.backends.mla.sparse_swa import (
    ComputePrefillMetadataKernel,
    DeepseekSparseSWAMetadataBuilder,
)
from vllm.v1.kv_cache_interface import MLAAttentionSpec


def _warmup_block_sizes(
    *, max_num_seqs: int, max_num_batched_tokens: int, pcp_size: int
) -> set[int]:
    vllm_config = create_test_vllm_config()
    vllm_config.parallel_config.prefill_context_parallel_size = pcp_size
    vllm_config.scheduler_config.max_num_seqs = max_num_seqs
    vllm_config.scheduler_config.max_num_batched_tokens = max_num_batched_tokens
    kernel = ComputePrefillMetadataKernel()
    return {key.block_size for key in kernel.get_warmup_keys(vllm_config)}


def test_prefill_metadata_warmup_without_pcp():
    assert _warmup_block_sizes(
        max_num_seqs=16, max_num_batched_tokens=8192, pcp_size=1
    ) == {1, 2, 4, 8, 16}


def test_prefill_metadata_warmup_covers_pcp_segments():
    # PCP splits each prefill request into two rank-local segments, so a
    # batch can hold up to 2 * max_num_seqs prefill rows.
    assert _warmup_block_sizes(
        max_num_seqs=5, max_num_batched_tokens=32768, pcp_size=8
    ) == {1, 2, 4, 8, 16}
    assert _warmup_block_sizes(
        max_num_seqs=128, max_num_batched_tokens=8192, pcp_size=2
    ) == {1, 2, 4, 8, 16, 32, 64, 128, 256}


def test_prefill_metadata_warmup_token_limit():
    assert _warmup_block_sizes(
        max_num_seqs=5, max_num_batched_tokens=8, pcp_size=4
    ) == {1, 2, 4, 8}


@pytest.mark.parametrize("pcp_size,rows", [(1, 5), (4, 10)])
def test_swa_no_replay_start_capacity(pcp_size, rows):
    config = create_test_vllm_config(
        model_config_kwargs={"hf_overrides": {"sliding_window": 8}}
    )
    config.parallel_config.prefill_context_parallel_size = pcp_size
    config.scheduler_config.max_num_seqs = 5
    spec = MLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=512, dtype=torch.bfloat16
    )
    builder = DeepseekSparseSWAMetadataBuilder(
        spec, ["layer"], config, torch.device("cpu")
    )
    assert torch.equal(
        builder.no_replay_start, torch.zeros(rows + 1, dtype=torch.int32)
    )
