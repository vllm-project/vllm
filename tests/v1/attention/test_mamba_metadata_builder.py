# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for BaseMambaAttentionMetadataBuilder batch classification."""

from types import SimpleNamespace

import pytest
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
            max_num_new_slots_for_drafting=0,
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


@pytest.mark.parametrize("query_len", [1, 3, 5])
def test_mamba_cudagraph_capture_accepts_dynamic_spec_query_lens(query_len: int):
    """Dynamic speculative decoding (`num_speculative_tokens_per_batch_size`)
    captures full decode graphs for query lengths <= 1 + num_spec_tokens
    (not only the maximum 1 + num_spec_tokens)."""
    num_spec_tokens = 4
    num_reqs = 4
    block_size = 16
    config = _make_vllm_config(
        max_model_len=256,
        max_num_seqs=8,
        num_speculative_tokens=num_spec_tokens,
        block_size=block_size,
    )
    device = torch.device("cpu")
    mamba_spec = MambaSpec(
        block_size=block_size, shapes=((1,), (1,)), dtypes=(torch.float32,)
    )
    builder = MockMambaBuilder(mamba_spec, ["layer0"], config, device)
    batch_spec = BatchSpec(
        seq_lens=[block_size * (1 + num_spec_tokens)] * num_reqs,
        query_lens=[query_len] * num_reqs,
    )
    common_metadata = create_common_attn_metadata(
        batch_spec, block_size=block_size, device=device, arange_block_indices=True
    ).replace(is_prefilling=torch.zeros(num_reqs, dtype=torch.bool))

    metadata = builder.build_for_cudagraph_capture(common_metadata)

    assert metadata.num_decodes == num_reqs
    assert metadata.num_prefills == 0
    assert metadata.num_decode_tokens == num_reqs * query_len
    assert metadata.num_accepted_tokens is not None
    assert metadata.num_accepted_tokens.tolist() == [query_len] * num_reqs
    assert metadata.query_start_loc_d is not None
    assert metadata.query_start_loc_d.tolist() == [
        i * query_len for i in range(num_reqs + 1)
    ]
    assert metadata.state_indices_tensor_d is not None
    assert metadata.state_indices_tensor_d.shape == (num_reqs, 1 + num_spec_tokens)


@pytest.mark.parametrize("invalid_query_len", [0, 6])
def test_mamba_cudagraph_capture_rejects_out_of_range_query_len(
    invalid_query_len: int,
):
    """Capture still rejects query lengths outside [1, 1 + num_spec_tokens]."""
    num_spec_tokens = 4
    num_reqs = 2
    block_size = 16
    config = _make_vllm_config(
        max_model_len=256,
        max_num_seqs=8,
        num_speculative_tokens=num_spec_tokens,
        block_size=block_size,
    )
    device = torch.device("cpu")
    mamba_spec = MambaSpec(
        block_size=block_size, shapes=((1,), (1,)), dtypes=(torch.float32,)
    )
    builder = MockMambaBuilder(mamba_spec, ["layer0"], config, device)
    batch_spec = BatchSpec(
        seq_lens=[block_size * (1 + num_spec_tokens)] * num_reqs,
        query_lens=[max(invalid_query_len, 1)] * num_reqs,
    )
    common_metadata = create_common_attn_metadata(
        batch_spec, block_size=block_size, device=device, arange_block_indices=True
    ).replace(
        is_prefilling=torch.zeros(num_reqs, dtype=torch.bool),
        max_query_len=invalid_query_len,
    )

    with pytest.raises(AssertionError):
        builder.build_for_cudagraph_capture(common_metadata)
