# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ReplaySSM metadata from BaseMambaAttentionMetadataBuilder.

Triton ReplaySSM plans write_pos/is_flush on the GPU (see
tests/kernels/mamba/test_replayssm_plan.py); the builder only supplies the
persistent buffers that planning fills, plus align-mode sequence lengths.
"""

from dataclasses import dataclass, replace

import pytest
import torch

from tests.v1.attention.utils import (
    BatchSpec,
    MockMambaBuilder,
    create_common_attn_metadata,
    create_vllm_config,
)
from vllm.config import SpeculativeConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.config.mamba import MambaBackendEnum
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import (
    FlashInferReplayWorkspace,
    TritonReplayWorkspace,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import MambaSpec

BLOCK_SIZE = 16
DEVICE = torch.device("cpu")


@dataclass(slots=True)
class ReplaySSMBuildCase:
    seq_lens: list[int]
    query_lens: list[int]
    is_prefilling: list[bool]


def _make_mamba_spec(
    buffer_len: int,
    mamba_backend: MambaBackendEnum,
    num_speculative_tokens: int = 0,
) -> MambaSpec:
    shapes = MambaStateShapeCalculator.append_replayssm_ring(
        ((1, 1), (1, 1, 1)),
        n_groups=1,
        tp_world_size=1,
        logical_window=buffer_len,
        backend=mamba_backend,
        num_speculative_tokens=num_speculative_tokens,
    )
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
    return MockMambaBuilder(
        _make_mamba_spec(buffer_len, mamba_backend, num_speculative_tokens),
        ["layer0"],
        vllm_config,
        DEVICE,
    )


def _build(
    builder: MockMambaBuilder,
    case: ReplaySSMBuildCase,
    num_accepted_tokens: torch.Tensor | None = None,
):
    batch = BatchSpec(seq_lens=case.seq_lens, query_lens=case.query_lens)
    common = create_common_attn_metadata(batch, BLOCK_SIZE, DEVICE).replace(
        is_prefilling=torch.tensor(case.is_prefilling, dtype=torch.bool),
    )
    return builder.build(0, common, num_accepted_tokens=num_accepted_tokens)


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
    pointers = []
    for current in (case, ReplaySSMBuildCase([107], [1], [False]), case):
        meta = _build(builder, current)
        size = current.is_prefilling.count(False)
        assert meta.num_decodes == size
        batch = meta.replayssm_decode
        assert (
            batch is not None
            and batch.state_batch_indices is meta.state_indices_tensor_d
        )
        assert isinstance(batch.workspace, TritonReplayWorkspace)
        scratch = batch.workspace.bc_pre
        assert scratch.shape == (size, 1, 16)
        assert scratch.device == DEVICE and scratch.dtype == torch.float32
        plan = batch.plan
        assert plan is not None
        assert plan.write_pos.shape == plan.is_flush.shape == (size,)
        assert plan.write_pos.dtype == torch.int32 and plan.is_flush.dtype == torch.int8
        pointers.append(
            (plan.write_pos.data_ptr(), plan.is_flush.data_ptr(), scratch.data_ptr())
        )
        if enable_prefix_caching:
            assert plan.align_block_size == BLOCK_SIZE
            assert plan.seq_lens is not None
            assert plan.seq_lens.tolist() == current.seq_lens
        else:
            assert plan.align_block_size == 0
            assert plan.seq_lens is None
    assert len(set(pointers)) == 1
    assert (
        _build(builder, ReplaySSMBuildCase([34], [34], [True])).replayssm_decode is None
    )


@pytest.mark.parametrize("mode", [CUDAGraphMode.NONE, CUDAGraphMode.FULL])
def test_replayssm_rebinds_group_slots_and_plan(mode):
    first, second = (_create_replayssm_builder(16) for _ in range(2))
    first.compilation_config.cudagraph_mode = mode
    second.compilation_config.cudagraph_mode = mode
    case = ReplaySSMBuildCase([8, 9], [1, 1], [False, False])
    original = _build(first, case)
    source = original.replayssm_decode
    assert source is not None and source.plan is not None
    saved = source.state_batch_indices.clone()
    slots = torch.tensor([[7], [5]], dtype=torch.int32)
    rebound = second.update_block_table(original, slots, torch.empty(0))
    target = rebound.replayssm_decode
    assert target is not None and target.plan is not None
    assert target.state_batch_indices is rebound.state_indices_tensor_d
    assert torch.equal(target.state_batch_indices, slots)
    assert torch.equal(source.state_batch_indices, saved)
    assert target.plan.write_pos.data_ptr() != source.plan.write_pos.data_ptr()
    assert isinstance(target.workspace, TritonReplayWorkspace)
    assert isinstance(second.replayssm_workspace, TritonReplayWorkspace)
    assert (
        target.workspace.bc_pre.data_ptr()
        == second.replayssm_workspace.bc_pre.data_ptr()
    )


def test_replayssm_graph_views_include_padding_after_rebind():
    builder = _create_replayssm_builder(16)
    builder.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
    meta = _build(builder, ReplaySSMBuildCase([12], [1], [False]))
    padded = builder.update_block_table(
        replace(meta, num_reqs=2),
        torch.tensor([[5]], dtype=torch.int32),
        torch.empty(0),
    )
    batch = padded.replayssm_decode
    assert batch is not None and batch.plan is not None
    assert batch.state_batch_indices.tolist() == [[5], [NULL_BLOCK_ID]]
    assert batch.plan.write_pos.shape == batch.plan.is_flush.shape == (2,)
    assert isinstance(batch.workspace, TritonReplayWorkspace)
    assert batch.workspace.bc_pre.shape == (2, 1, 16)


def test_spec_decode_single_token_chunk_synthesizes_acceptance_metadata():
    builder = _create_replayssm_builder(16, num_speculative_tokens=3)
    # Single-token prefill chunk with prior state, run as a decode row.
    case = ReplaySSMBuildCase(seq_lens=[100], query_lens=[1], is_prefilling=[True])

    meta = _build(builder, case)

    assert meta.query_start_loc_d is not None
    assert meta.query_start_loc_d.tolist() == [0, 1]
    assert meta.num_accepted_tokens is not None
    assert meta.num_accepted_tokens.tolist() == [1]
    assert not builder.supports_update_block_table
    batch = meta.replayssm_decode
    assert batch is not None and batch.verification_len == 4
    assert batch.cu_seqlens is meta.query_start_loc_d
    assert batch.workspace is batch.plan is None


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

    pointers = []
    for slots in ([1, 2], [3], [4, 5]):
        size = len(slots)
        common = create_common_attn_metadata(
            BatchSpec(seq_lens=[10] * size, query_lens=[1] * size), BLOCK_SIZE, DEVICE
        ).replace(
            is_prefilling=torch.zeros(size, dtype=torch.bool),
            block_table_tensor=torch.tensor(slots, dtype=torch.int32)[:, None],
        )
        meta = builder.build(0, common)
        batch = meta.replayssm_decode
        assert batch is not None and batch.plan is None
        indices = batch.state_batch_indices
        assert indices.is_contiguous() and indices.tolist() == slots
        assert meta.state_indices_tensor_d is not None
        assert torch.equal(indices, meta.state_indices_tensor_d[:, 0])
        pointers.append(indices.data_ptr())
        if mamba_backend == MambaBackendEnum.FLASHINFER:
            assert isinstance(batch.workspace, FlashInferReplayWorkspace)
            assert isinstance(builder.replayssm_workspace, FlashInferReplayWorkspace)
            for view, base in zip(batch.workspace, builder.replayssm_workspace):
                assert view.shape == (size, *base.shape[1:])
                assert view.stride() == base.stride()
                assert view.dtype == base.dtype and view.device == base.device
                assert view.data_ptr() == base.data_ptr()
        else:
            assert batch.workspace is None
    assert len(set(pointers)) == 1
