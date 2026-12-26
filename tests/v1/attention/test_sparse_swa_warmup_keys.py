# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from tests.config_utils import create_test_vllm_config
from vllm.v1.attention.backends.mla.sparse_swa import (
    ComputePrefillMetadataKernel,
    DeepseekSparseSWAMetadataBuilder,
)
from vllm.v1.kv_cache_interface import MLAAttentionSpec


def _warmup_block_sizes(
    *, max_num_seqs: int, max_num_batched_tokens: int, pcp_size: int | None
) -> set[int]:
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
        ),
    )
    if pcp_size is not None:
        vllm_config.parallel_config = SimpleNamespace(
            prefill_context_parallel_size=pcp_size
        )
    kernel = ComputePrefillMetadataKernel()
    return {key.block_size for key in kernel.get_warmup_keys(vllm_config)}


@pytest.mark.parametrize("pcp_size", [None, 1])
def test_prefill_metadata_warmup_without_pcp(pcp_size):
    assert _warmup_block_sizes(
        max_num_seqs=16, max_num_batched_tokens=8192, pcp_size=pcp_size
    ) == {1, 2, 4, 8, 16}


def test_prefill_metadata_warmup_covers_pcp_segments():
    # PCP splits each prefill request into two rank-local segments, so a
    # batch can hold up to 2 * max_num_seqs prefill rows.
    assert _warmup_block_sizes(
        max_num_seqs=16, max_num_batched_tokens=32768, pcp_size=8
    ) == {1, 2, 4, 8, 16, 32}
    assert _warmup_block_sizes(
        max_num_seqs=128, max_num_batched_tokens=8192, pcp_size=2
    ) == {1, 2, 4, 8, 16, 32, 64, 128, 256}


@pytest.mark.parametrize(
    "tokens,expected", [(0, {1}), (8, {1, 2, 4, 8}), (10, {1, 2, 4, 8, 16})]
)
def test_prefill_metadata_warmup_token_limit(tokens, expected):
    assert (
        _warmup_block_sizes(max_num_seqs=5, max_num_batched_tokens=tokens, pcp_size=4)
        == expected
    )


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
