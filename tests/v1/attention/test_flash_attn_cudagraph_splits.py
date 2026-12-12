# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests that FA3 only caps num_splits for FULL CUDA graph batches (#73603)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadataBuilder


def _make_builder(
    *,
    use_full_cuda_graph: bool = True,
    max_cudagraph_size: int | None = 8192,
    max_num_splits: int = 32,
) -> FlashAttentionMetadataBuilder:
    builder = object.__new__(FlashAttentionMetadataBuilder)
    builder.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(use_mla=False),
        compilation_config=SimpleNamespace(),
    )
    builder.device = torch.device("cpu")
    builder.aot_schedule = False
    builder.aot_sliding_window = (-1, -1)
    builder.use_full_cuda_graph = use_full_cuda_graph
    builder.max_cudagraph_size = max_cudagraph_size
    builder.max_num_splits = max_num_splits
    builder.dcp_world_size = 1
    builder.pcp_world_size = 1
    builder.use_cascade = False
    builder.supports_mm_prefix = False
    builder.is_kv_cache_fp8 = False
    builder.kv_cache_spec = SimpleNamespace(block_size=16)
    builder.num_heads_q = 24
    builder.num_heads_kv = 4
    builder.headdim = 256
    builder.headdim_v = 256
    builder.fa_version = 3
    builder.reorder_batch_threshold = None
    builder.supports_local_attention = False
    builder.use_doc_segments = False
    builder.rswa_window = None
    builder.model_config = SimpleNamespace(use_mla=False, max_model_len=16384)
    return builder


def _make_common_metadata(
    num_tokens: int, cudagraph_mode: CUDAGraphMode | None
) -> CommonAttentionMetadata:
    return CommonAttentionMetadata(
        query_start_loc=torch.tensor([0, num_tokens], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, num_tokens], dtype=torch.int32),
        seq_lens=torch.tensor([num_tokens], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([num_tokens], dtype=torch.int32),
        num_reqs=1,
        num_actual_tokens=num_tokens,
        max_query_len=num_tokens,
        max_seq_len=num_tokens,
        block_table_tensor=torch.zeros((1, 64), dtype=torch.int32),
        slot_mapping=torch.arange(num_tokens, dtype=torch.int64),
        cudagraph_mode=cudagraph_mode,
    )


@pytest.mark.parametrize(
    ("cudagraph_mode", "num_tokens", "expected_max_num_splits"),
    [
        # FULL graph within max_cudagraph_size -> capped at max_num_splits
        (CUDAGraphMode.FULL, 16, 32),
        (CUDAGraphMode.FULL, 8192, 32),
        # FULL graph above max_cudagraph_size -> uncapped
        (CUDAGraphMode.FULL, 8193, 0),
        # PIECEWISE / NONE (eager prefill or mixed batch) -> never capped even
        # when num_actual_tokens <= max_cudagraph_size (fixes #73603)
        (CUDAGraphMode.PIECEWISE, 8192, 0),
        (CUDAGraphMode.PIECEWISE, 512, 0),
        (CUDAGraphMode.NONE, 8192, 0),
        (CUDAGraphMode.NONE, 16, 0),
        # Unspecified (None) preserves legacy fallback behavior
        (None, 512, 32),
        (None, 8193, 0),
    ],
)
def test_fa3_max_num_splits_respects_runtime_cudagraph_mode(
    cudagraph_mode: CUDAGraphMode | None,
    num_tokens: int,
    expected_max_num_splits: int,
):
    builder = _make_builder(
        use_full_cuda_graph=True,
        max_cudagraph_size=8192,
        max_num_splits=32,
    )
    common = _make_common_metadata(num_tokens, cudagraph_mode)

    with (
        patch(
            "vllm.v1.attention.backends.flash_attn.envs.VLLM_BATCH_INVARIANT",
            False,
        ),
        patch(
            "vllm.v1.attention.backends.flash_attn.FlashAttentionMetadata",
            side_effect=lambda **kwargs: SimpleNamespace(**kwargs),
        ),
    ):
        meta = builder.build(
            common_prefix_len=0,
            common_attn_metadata=common,
        )

    assert meta.max_num_splits == expected_max_num_splits


def test_fa3_max_num_splits_batch_invariant_overrides_all_modes():
    builder = _make_builder(
        use_full_cuda_graph=True,
        max_cudagraph_size=8192,
        max_num_splits=32,
    )
    for mode in (CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE, CUDAGraphMode.NONE, None):
        common = _make_common_metadata(512, mode)
        with (
            patch(
                "vllm.v1.attention.backends.flash_attn.envs.VLLM_BATCH_INVARIANT",
                True,
            ),
            patch(
                "vllm.v1.attention.backends.flash_attn.FlashAttentionMetadata",
                side_effect=lambda **kwargs: SimpleNamespace(**kwargs),
            ),
        ):
            meta = builder.build(
                common_prefix_len=0,
                common_attn_metadata=common,
            )
        assert meta.max_num_splits == 1


def test_build_attn_metadata_propagates_cudagraph_mode():
    from vllm.v1.worker.gpu.attn_utils import build_attn_metadata

    captured: list[CommonAttentionMetadata] = []

    class _DummyBuilder:
        supports_update_block_table = False

        def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
            captured.append(common_attn_metadata)
            return SimpleNamespace()

        def build_for_cudagraph_capture(self, common_attn_metadata):
            captured.append(common_attn_metadata)
            return SimpleNamespace()

    dummy_group = SimpleNamespace(
        get_metadata_builder=lambda ubatch_idx=0: _DummyBuilder(),
        build_metadata=lambda common_attn_metadata, ubatch_idx=0, **kwargs: (
            captured.append(common_attn_metadata) or SimpleNamespace()
        ),
        build_metadata_for_cudagraph_capture=lambda common_attn_metadata, ubatch_idx=0, **kwargs: (
            captured.append(common_attn_metadata) or SimpleNamespace()
        ),
        kv_cache_spec=MagicMock(),
        layer_names=["layer0"],
    )
    kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["layer0"])])

    common_kwargs = dict(
        attn_groups=[[dummy_group]],
        num_reqs=1,
        num_tokens=16,
        query_start_loc_gpu=torch.tensor([0, 16], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 16], dtype=torch.int32),
        max_query_len=16,
        seq_lens=torch.tensor([16], dtype=torch.int32),
        max_seq_len=16,
        block_tables=[torch.zeros((1, 4), dtype=torch.int32)],
        slot_mappings=[torch.arange(16, dtype=torch.int64)],
        kv_cache_config=kv_cache_config,
    )

    with patch(
        "vllm.v1.worker.gpu.attn_utils.groups_with_metadata_builders",
        side_effect=lambda g: g,
    ):
        build_attn_metadata(**common_kwargs, cudagraph_mode=CUDAGraphMode.PIECEWISE)
        build_attn_metadata(**common_kwargs, cudagraph_mode=CUDAGraphMode.FULL)
        build_attn_metadata(**common_kwargs, for_cudagraph_capture=True)

    assert [c.cudagraph_mode for c in captured] == [
        CUDAGraphMode.PIECEWISE,
        CUDAGraphMode.FULL,
        CUDAGraphMode.FULL,
    ]
