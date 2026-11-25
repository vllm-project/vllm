# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for BaseMambaAttentionMetadataBuilder batch classification."""

from types import SimpleNamespace

import torch

from tests.v1.attention.utils import (
    BatchSpec,
    MockMambaBuilder,
    create_common_attn_metadata,
    register_mamba_layers,
)
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.linear_attention.conv1d.decode.flashinfer import (
    FlashInferConv1dDecodeKernel,
)
from vllm.model_executor.layers.linear_attention.conv1d.prefill.triton import (
    TritonConv1dPrefillKernel,
    TritonConv1dPrefillMetadata,
)
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import MambaSpec

BLOCK_SIZE = 16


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
        cache_config=SimpleNamespace(
            block_size=block_size,
            enable_prefix_caching=False,
            use_replayssm=False,
            replayssm_buffer_len=16,
        ),
        mamba_config=SimpleNamespace(
            backend=None, enable_stochastic_rounding=False, ssu_algorithm=None
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL,
            max_cudagraph_capture_size=None,
            static_forward_context={},
        ),
        speculative_config=speculative_config,
        num_speculative_tokens=num_speculative_tokens,
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            pipeline_parallel_size=1,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        model_config=SimpleNamespace(max_model_len=max_model_len, dtype=None),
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


def _builder(config, *, conv_prefill_kernel=None, conv_decode_kernel=None):
    register_mamba_layers(
        config,
        ["layer0"],
        None,
        conv_prefill_kernel=conv_prefill_kernel,
        conv_decode_kernel=conv_decode_kernel,
    )
    spec = MambaSpec(
        block_size=BLOCK_SIZE, shapes=((1,), (1,)), dtypes=(torch.float32,)
    )
    return MockMambaBuilder(spec, ["layer0"], config, torch.device("cpu"))


def _common(
    seq_lens: list[int], query_lens: list[int], is_prefilling: list[bool]
) -> CommonAttentionMetadata:
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=seq_lens, query_lens=query_lens),
        block_size=BLOCK_SIZE,
        device=torch.device("cpu"),
        arange_block_indices=True,
    )
    return common.replace(is_prefilling=torch.tensor(is_prefilling, dtype=torch.bool))


# Two decodes, then a prefill resuming from a cached state and a new one.
MIXED_STEP = ([8, 9, 20, 30], [1, 1, 12, 30], [False, False, True, True])


def test_mamba_builder_prepares_conv1d_prefill():
    """The prefill kernel gets the prefill rows: their token offsets, the
    slots the SSD kernels read, and whether each has a cached state."""
    config = _make_vllm_config(256, 4, block_size=BLOCK_SIZE)
    builder = _builder(config, conv_prefill_kernel=TritonConv1dPrefillKernel)

    meta = builder.build(0, _common(*MIXED_STEP))

    conv = meta.conv1d_prefill
    assert isinstance(conv, TritonConv1dPrefillMetadata)
    assert conv.query_start_loc.tolist() == [0, 12, 42]
    assert conv.has_initial_state.tolist() == [True, False]
    assert torch.equal(conv.state_indices, meta.state_indices_tensor_p)


def test_update_block_table_refreshes_conv1d_prefill_slots():
    """A KV cache group reusing another group's metadata convolves into its
    own slots, and shares the step's chunk map instead of computing it."""
    config = _make_vllm_config(256, 4, block_size=BLOCK_SIZE)
    src, dst = (
        _builder(config, conv_prefill_kernel=TritonConv1dPrefillKernel)
        for _ in range(2)
    )
    common = _common(*MIXED_STEP)
    source = src.build(0, common)
    source_slots = source.conv1d_prefill.state_indices.clone()

    meta = dst.update_block_table(
        source, common.block_table_tensor + 100, common.slot_mapping
    )

    assert torch.equal(meta.conv1d_prefill.state_indices, meta.state_indices_tensor_p)
    assert torch.equal(meta.conv1d_prefill.state_indices, source_slots + 100)
    assert torch.equal(source.conv1d_prefill.state_indices, source_slots)
    assert meta.conv1d_prefill.nums_dict is source.conv1d_prefill.nums_dict


def test_update_block_table_rebuilds_conv1d_decode_in_own_buffers():
    """Under full CUDA graphs each KV cache group's graph reads its own decode
    slot buffer: a group reusing another's metadata writes its slots into its
    own buffer and leaves the other group's alone."""
    config = _make_vllm_config(256, 4, block_size=BLOCK_SIZE)
    src, dst = (
        _builder(config, conv_decode_kernel=FlashInferConv1dDecodeKernel)
        for _ in range(2)
    )
    common = _common([8, 9, 10], [1, 1, 1], [False, False, False])
    source = src.build(0, common)
    source_slots = source.conv1d_decode.state_indices.clone()
    other_table = common.block_table_tensor + 100

    meta = dst.update_block_table(source, other_table, common.slot_mapping)

    slots = meta.conv1d_decode.state_indices
    assert slots.data_ptr() == dst.conv_decode_buffers.data_ptr()
    assert slots.tolist() == other_table[:, 0].tolist()
    assert source.conv1d_decode.state_indices.data_ptr() == (
        src.conv_decode_buffers.data_ptr()
    )
    assert torch.equal(source.conv1d_decode.state_indices, source_slots)
