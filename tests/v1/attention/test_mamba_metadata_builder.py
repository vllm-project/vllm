# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for BaseMambaAttentionMetadataBuilder batch classification."""

from types import SimpleNamespace

import pytest

from tests.v1.attention.utils import MockMambaBuilder
from vllm.config.compilation import CUDAGraphMode


def _make_vllm_config(
    max_model_len: int,
    max_num_seqs: int,
    num_speculative_tokens: int = 0,
    block_size: int | None = None,
    use_replayssm: bool = False,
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
        # Trackers (FlashInfer or spec decode in practice) skip the Triton
        # ring buffers, which need state shapes the mock spec lacks; the
        # batch classification does not depend on them.
        use_replayssm_trackers=use_replayssm,
        cache_config=SimpleNamespace(
            block_size=block_size,
            enable_prefix_caching=False,
            use_replayssm=use_replayssm,
            replayssm_buffer_len=16,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL,
            max_cudagraph_capture_size=None,
            static_forward_context={},
        ),
        speculative_config=speculative_config,
        num_speculative_tokens=num_speculative_tokens,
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


@pytest.mark.parametrize(("use_replayssm", "num_decodes"), [(False, 2), (True, 1)])
def test_replayssm_keeps_a_resumed_one_token_chunk_on_prefill(
    use_replayssm: bool, num_decodes: int
):
    """A resumed one-token prompt chunk normally takes the decode path. Under
    ReplaySSM it stays a prefill: the decode stores the state only on a flush,
    so the prompt's next chunk would prefill from a stale state."""
    seq_lens = [9, 38]
    config = _make_vllm_config(
        256, len(seq_lens), block_size=16, use_replayssm=use_replayssm
    )
    metadata = MockMambaBuilder.build_mamba_metadata(
        config,
        seq_lens=seq_lens,
        query_lens=[1, 1],
        is_prefilling=[False, True],
    )

    assert metadata.num_decodes == num_decodes
    assert metadata.num_prefills == 2 - num_decodes
