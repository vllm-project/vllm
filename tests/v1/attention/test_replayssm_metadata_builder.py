# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ReplaySSM metadata from BaseMambaAttentionMetadataBuilder.

Triton ReplaySSM plans write_pos/is_flush on the GPU (see
tests/kernels/mamba/test_replayssm_plan.py); the builder only supplies the
persistent buffers that planning fills, plus align-mode sequence lengths.
"""

from dataclasses import dataclass

import pytest
import torch

from tests.v1.attention.utils import (
    BatchSpec,
    MockMambaBuilder,
    create_common_attn_metadata,
    create_vllm_config,
    register_mamba_layers,
)
from vllm.config import SpeculativeConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.config.mamba import MambaBackendEnum
from vllm.model_executor.layers.linear_attention.mamba2.decode.replayssm_triton import (
    TritonReplaySSMBuffers,
    TritonReplaySSMDecodeMetadata,
)
from vllm.model_executor.layers.linear_attention.mamba2.decode.selector import (
    select_mamba_ssu_kernel,
)
from vllm.v1.kv_cache_interface import MambaSpec

BLOCK_SIZE = 16
DEVICE = torch.device("cpu")


@dataclass(slots=True)
class ReplaySSMBuildCase:
    seq_lens: list[int]
    query_lens: list[int]
    is_prefilling: list[bool]


def _make_mamba_spec(vllm_config) -> MambaSpec:
    base_shapes = ((1, 1), (1, 1, 1))
    kernel = select_mamba_ssu_kernel(vllm_config, None)
    shapes = (*base_shapes, *kernel.extra_state_shapes(vllm_config, base_shapes, 1))
    return MambaSpec(
        block_size=BLOCK_SIZE,
        shapes=shapes,
        dtypes=(torch.float32,) * 5,
    )


def _create_replayssm_builder(
    buffer_len: int,
    enable_prefix_caching: bool = False,
    *,
    mamba_backend: MambaBackendEnum = MambaBackendEnum.TRITON,
    num_speculative_tokens: int = 0,
) -> MockMambaBuilder:
    vllm_config = create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B", block_size=BLOCK_SIZE
    )
    # Set the flags after construction to skip validate_mamba_cached_kernel
    # (it requires a real SupportsReplaySSM model) on the mock model.
    vllm_config.cache_config.use_replayssm = True
    vllm_config.cache_config.replayssm_buffer_len = buffer_len
    vllm_config.cache_config.enable_prefix_caching = enable_prefix_caching
    vllm_config.mamba_config.backend = mamba_backend
    if num_speculative_tokens > 0:
        vllm_config.scheduler_config.async_scheduling = False
        vllm_config.speculative_config = SpeculativeConfig(
            method="ngram",
            num_speculative_tokens=num_speculative_tokens,
        )
    spec = _make_mamba_spec(vllm_config)
    register_mamba_layers(
        vllm_config,
        ["layer0"],
        None,
        ssu_kernel=select_mamba_ssu_kernel(vllm_config, spec),
    )
    return MockMambaBuilder(
        spec,
        ["layer0"],
        vllm_config,
        DEVICE,
    )


def _common(case: ReplaySSMBuildCase):
    batch = BatchSpec(seq_lens=case.seq_lens, query_lens=case.query_lens)
    return create_common_attn_metadata(batch, BLOCK_SIZE, DEVICE).replace(
        is_prefilling=torch.tensor(case.is_prefilling, dtype=torch.bool),
    )


def _build(
    builder: MockMambaBuilder,
    case: ReplaySSMBuildCase,
    num_accepted_tokens: torch.Tensor | None = None,
):
    return builder.build(0, _common(case), num_accepted_tokens=num_accepted_tokens)


@pytest.mark.parametrize(
    "enable_prefix_caching", [False, True], ids=["no_prefix_caching", "prefix_caching"]
)
def test_triton_replayssm_planning_buffers(enable_prefix_caching):
    builder = _create_replayssm_builder(16, enable_prefix_caching)
    case = ReplaySSMBuildCase(
        seq_lens=[106, 113, 140],
        query_lens=[1, 1, 34],
        is_prefilling=[False, False, True],
    )
    first = _build(builder, case)
    second = _build(builder, case)

    assert first.num_decodes == 2
    plans = []
    for meta in (first, second):
        decode = meta.ssu_decode
        assert isinstance(decode, TritonReplaySSMDecodeMetadata)
        plan = decode.ring_plan
        assert plan.write_pos.shape == (2,) and plan.is_flush.shape == (2,)
        plans.append(plan)
    first_plan, second_plan = plans
    # Persistent buffers: the planning kernel writes them in place.
    assert second_plan.write_pos.data_ptr() == first_plan.write_pos.data_ptr()
    assert second_plan.is_flush.data_ptr() == first_plan.is_flush.data_ptr()

    if enable_prefix_caching:
        assert first_plan.align_block_size == BLOCK_SIZE
        assert first_plan.seq_lens is not None
        assert first_plan.seq_lens.tolist() == case.seq_lens[:2]
    else:
        assert first_plan.align_block_size == 0
        assert first_plan.seq_lens is None


def test_update_block_table_plans_triton_replayssm_in_own_buffers():
    """Under full CUDA graphs each KV cache group's graph reads its own ring
    plan and B·C scratch: a group reusing another group's metadata plans its
    own slots into its own buffers and leaves the other group's alone."""
    src, dst = (_create_replayssm_builder(16) for _ in range(2))
    for builder in (src, dst):
        builder.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
    common = _common(
        ReplaySSMBuildCase(
            seq_lens=[106, 113], query_lens=[1, 1], is_prefilling=[False, False]
        )
    )
    source = src.build(0, common)
    other_table = common.block_table_tensor + 100

    meta = dst.update_block_table(source, other_table, common.slot_mapping)

    src_decode, dst_decode = source.ssu_decode, meta.ssu_decode
    assert isinstance(src_decode, TritonReplaySSMDecodeMetadata)
    assert isinstance(dst_decode, TritonReplaySSMDecodeMetadata)
    src_buffers, dst_buffers = src.ssu_buffers, dst.ssu_buffers
    assert isinstance(src_buffers, TritonReplaySSMBuffers)
    assert isinstance(dst_buffers, TritonReplaySSMBuffers)
    assert dst_decode.state_indices[:, 0].tolist() == other_table[:, 0].tolist()
    assert dst_decode.ring_plan.slots is dst_decode.state_indices
    assert dst_decode.ring_plan.write_pos.data_ptr() == dst_buffers.write_pos.data_ptr()
    assert dst_decode.ring_plan.is_flush.data_ptr() == dst_buffers.is_flush.data_ptr()
    assert dst_decode.bc_pre.data_ptr() == dst_buffers.bc_pre.data_ptr()
    assert src_decode.ring_plan.write_pos.data_ptr() == src_buffers.write_pos.data_ptr()
    assert src_decode.state_indices[:, 0].tolist() == (
        common.block_table_tensor[:, 0].tolist()
    )


def test_spec_decode_single_token_chunk_synthesizes_acceptance_metadata():
    builder = _create_replayssm_builder(16, num_speculative_tokens=3)
    # Single-token prefill chunk with prior state, run as a decode row.
    case = ReplaySSMBuildCase(seq_lens=[100], query_lens=[1], is_prefilling=[True])

    meta = _build(builder, case)

    assert meta.query_start_loc_d is not None
    assert meta.query_start_loc_d.tolist() == [0, 1]
    assert meta.num_accepted_tokens is not None
    assert meta.num_accepted_tokens.tolist() == [1]


@pytest.mark.parametrize(
    "mamba_backend", [MambaBackendEnum.TRITON, MambaBackendEnum.FLASHINFER]
)
def test_replayssm_tracker_state_indices_are_stable_for_full_cudagraph(
    mamba_backend,
):
    if mamba_backend == MambaBackendEnum.FLASHINFER:
        checkpointing_ssu = pytest.importorskip("flashinfer.mamba.checkpointing_ssu")
        if not hasattr(checkpointing_ssu, "allocate_checkpointing_ssu_scratch"):
            pytest.skip("requires FlashInfer ReplaySSM autotuning support")

    builder = _create_replayssm_builder(
        16,
        mamba_backend=mamba_backend,
        num_speculative_tokens=3,
    )
    builder.compilation_config.cudagraph_mode = CUDAGraphMode.FULL

    first = _build(
        builder,
        ReplaySSMBuildCase(
            seq_lens=[106, 106],
            query_lens=[1, 1],
            is_prefilling=[False, False],
        ),
    )
    assert first.ssu_decode is not None
    first_indices = first.ssu_decode.state_indices
    assert first_indices.is_contiguous()
    first_ptr = first_indices.data_ptr()

    second = _build(
        builder,
        ReplaySSMBuildCase(
            seq_lens=[122, 122],
            query_lens=[1, 1],
            is_prefilling=[False, False],
        ),
    )
    assert second.ssu_decode is not None
    second_indices = second.ssu_decode.state_indices
    assert second_indices.data_ptr() == first_ptr
    assert torch.equal(second_indices, second.state_indices_tensor_d[:, 0])
    assert not isinstance(second.ssu_decode, TritonReplaySSMDecodeMetadata)
