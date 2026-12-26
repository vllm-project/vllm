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
