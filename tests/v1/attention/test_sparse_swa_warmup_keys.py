# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest


def _warmup_block_sizes(
    *, max_num_seqs: int, max_num_batched_tokens: int, pcp_size: int
) -> set[int]:
    pytest.importorskip("triton")
    from vllm.v1.attention.backends.mla.sparse_swa import ComputePrefillMetadataKernel

    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
        ),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp_size,
        ),
    )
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
        max_num_seqs=16, max_num_batched_tokens=32768, pcp_size=8
    ) == {1, 2, 4, 8, 16, 32}
    assert _warmup_block_sizes(
        max_num_seqs=128, max_num_batched_tokens=8192, pcp_size=2
    ) == {1, 2, 4, 8, 16, 32, 64, 128, 256}


def test_dspark_noncausal_warmup_keys_native_block_size():
    pytest.importorskip("triton")
    from vllm.v1.attention.backends.mla.sparse_swa import (
        ComputeDSparkNoncausalSWAIndicesKernel,
    )

    kernel = ComputeDSparkNoncausalSWAIndicesKernel()
    default_keys = kernel.get_warmup_keys(
        window_size=128,
        num_speculative_tokens=7,
        block_size=64,
    )
    masked_keys = kernel.get_warmup_keys(
        window_size=128,
        num_speculative_tokens=7,
        block_size=64,
        native_block_size=5,
    )
    assert len(default_keys) == 1
    assert len(masked_keys) == 1
    assert default_keys[0].native_block_size == 0
    assert masked_keys[0].native_block_size == 5
    assert default_keys[0] != masked_keys[0]
    default_inputs = kernel.warmup_inputs(default_keys[0])
    masked_inputs = kernel.warmup_inputs(masked_keys[0])
    assert default_inputs["native_block_size"] == 0
    assert default_inputs["draft_positions"] is None
    assert masked_inputs["native_block_size"] == 5
    assert masked_inputs["draft_positions"] is not None
