# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for BaseMambaAttentionMetadataBuilder batch classification."""

from types import SimpleNamespace

import torch

from tests.v1.attention.utils import (
    BatchSpec,
    MockMambaBuilder,
    create_common_attn_metadata,
)
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.kv_cache_interface import MambaSpec


def _make_vllm_config(
    max_model_len: int,
    max_num_seqs: int,
    num_speculative_tokens: int = 0,
    block_size: int | None = None,
):
    """Create a minimal mock VllmConfig with only the fields the builder
    accesses, avoiding any model download / HF config inspection."""
    speculative_config = (
        SimpleNamespace(
            num_speculative_tokens=num_speculative_tokens,
        )
        if num_speculative_tokens > 0
        else None
    )
    return SimpleNamespace(
        use_flashinfer_replayssm=False,
        use_replayssm_trackers=False,
        cache_config=SimpleNamespace(
            block_size=block_size,
            enable_prefix_caching=False,
            use_replayssm=False,
            replayssm_buffer_len=16,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL,
            max_cudagraph_capture_size=None,
            static_forward_context={},
        ),
        speculative_config=speculative_config,
        num_spec_tokens_for_verification=num_speculative_tokens,
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        model_config=SimpleNamespace(max_model_len=max_model_len),
    )


def test_mamba_single_token_prompt_runs_as_prefill():
    seq_lens = [8, 9, 1]
    config = _make_vllm_config(256, len(seq_lens), block_size=16)
    metadata = MockMambaBuilder.build_mamba_metadata(
        config,
        seq_lens=seq_lens,
        query_lens=[1] * len(seq_lens),
        is_prefilling=[False, False, True],
    )

    assert metadata.num_decodes == 2
    assert metadata.num_prefills == 1
    assert metadata.has_initial_states_p is not None
    assert metadata.has_initial_states_p.tolist() == [False]


def test_num_single_chunk_seqs_counts_prefill_rows_with_one_chunk():
    """The host count of prefill rows with exactly one chunk, which picks the
    Mamba2 SSD kernels, against a reference from the chunk grid: a row covers
    the chunk_size-aligned chunks its new tokens touch, so a prefix-cached row
    may fit in its partial first chunk or spill into the next one."""
    chunk_size = block_size = 16
    # (seq_len, query_len, is_prefilling): two decode rows, then prefill rows.
    rows = [
        (9, 1, False),
        (5, 1, False),
        (8, 8, True),  # fresh, one chunk
        (40, 40, True),  # fresh, three chunks
        (16, 16, True),  # fresh, exactly one chunk
        (20, 4, True),  # prefix-cached on a chunk boundary, one chunk
        (13, 3, True),  # inside its partial first chunk, one chunk
        (30, 25, True),  # partial first chunk, then one more
    ]
    seq_lens, query_lens, is_prefilling = map(list, zip(*rows))
    config = _make_vllm_config(256, len(rows), block_size=block_size)
    spec = MambaSpec(
        block_size=block_size, shapes=((1,), (1,)), dtypes=(torch.float32,)
    )
    builder = MockMambaBuilder(spec, ["layer0"], config, torch.device("cpu"))
    common_attn = create_common_attn_metadata(
        BatchSpec(seq_lens=seq_lens, query_lens=query_lens),
        block_size=block_size,
        device=torch.device("cpu"),
        arange_block_indices=True,
    ).replace(is_prefilling=torch.tensor(is_prefilling, dtype=torch.bool))
    common = builder.build(0, common_attn)
    assert common.num_decodes == 2

    def num_chunks(seq_len, query_len):
        computed = seq_len - query_len
        return -(-seq_len // chunk_size) - computed // chunk_size

    reference = sum(num_chunks(s, q) == 1 for s, q, _ in rows[common.num_decodes :])
    *_, last_chunk_indices, _, num_single = builder._build_chunk_metadata_tensors(
        chunk_size, common, common_attn
    )
    assert num_single == reference == 4
    lengths = torch.diff(last_chunk_indices, prepend=torch.tensor([-1]))
    assert num_single == int((lengths == 1).sum())
