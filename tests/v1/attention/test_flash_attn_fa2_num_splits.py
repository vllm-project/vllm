# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for batch-aware FA2 split-KV sizing under FULL CUDA graphs."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadataBuilder
from vllm.v1.attention.backends.utils import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import AttentionSpec


def _make_builder(
    *,
    num_heads_q: int = 16,
    num_heads_kv: int = 2,
    head_size: int = 128,
    fa_version: int = 2,
    num_sm: int = 58,
    cudagraph_mode: CUDAGraphMode = CUDAGraphMode.FULL_AND_PIECEWISE,
    max_cudagraph_size: int = 64,
    cfg_max_splits: int = 32,
    dcp_world_size: int = 1,
    sliding_window: tuple[int, int] = (-1, -1),
    alibi_slopes: torch.Tensor | None = None,
    doc_range_segments: bool = False,
    rswa_window: int | None = None,
) -> FlashAttentionMetadataBuilder:
    kv_spec = AttentionSpec(
        block_size=16,
        num_kv_heads=num_heads_kv,
        head_size=head_size,
        dtype=torch.bfloat16,
    )
    vllm_config = MagicMock()
    vllm_config.model_config.get_num_attention_heads.return_value = num_heads_q
    vllm_config.model_config.max_model_len = 16384
    vllm_config.model_config.rswa_window = rswa_window
    vllm_config.model_config.is_mm_prefix_lm = False
    vllm_config.parallel_config.cp_kv_cache_interleave_size = 1
    vllm_config.cache_config.cache_dtype = "auto"
    vllm_config.compilation_config.cudagraph_mode = cudagraph_mode
    vllm_config.compilation_config.max_cudagraph_capture_size = max_cudagraph_size
    vllm_config.attention_config.flash_attn_max_num_splits_for_cuda_graph = (
        cfg_max_splits
    )
    vllm_config.scheduler_config.max_num_seqs = 64
    vllm_config.scheduler_config.max_num_batched_tokens = 8192
    vllm_config.kernel_config.enable_jit_warmup = False

    fake_impl = SimpleNamespace(
        vllm_flash_attn_version=fa_version,
        sliding_window=sliding_window,
        alibi_slopes=alibi_slopes,
    )
    fake_layer = SimpleNamespace(
        impl=fake_impl,
        doc_range_segments=doc_range_segments,
        replicates_q=False,
    )
    platform = MagicMock()
    platform.is_cuda.return_value = True
    platform.is_xpu.return_value = False
    props = SimpleNamespace(multi_processor_count=num_sm)

    orig_zeros = torch.zeros
    orig_tensor = torch.tensor

    def _cpu_zeros(*args, **kwargs):
        kwargs["device"] = "cpu"
        return orig_zeros(*args, **kwargs)

    def _cpu_tensor(*args, **kwargs):
        kwargs["device"] = "cpu"
        return orig_tensor(*args, **kwargs)

    mod = "vllm.v1.attention.backends.flash_attn"
    with (
        patch(f"{mod}.get_num_attention_heads_from_layers", return_value=num_heads_q),
        patch(
            f"{mod}.get_layers_from_vllm_config",
            return_value={"layer.0": fake_layer},
        ),
        patch(f"{mod}.find_attention_impl_variant", return_value=fake_impl),
        patch(f"{mod}.get_dcp_world_size_and_rank", return_value=(dcp_world_size, 0)),
        patch(f"{mod}.current_platform", platform),
        patch(f"{mod}.torch.cuda.is_available", return_value=True),
        patch(f"{mod}.torch.cuda.get_device_properties", return_value=props),
        patch(f"{mod}.torch.zeros", side_effect=_cpu_zeros),
        patch(f"{mod}.torch.tensor", side_effect=_cpu_tensor),
    ):
        return FlashAttentionMetadataBuilder(
            kv_spec, ["layer.0"], vllm_config, torch.device("cuda", 0)
        )


def _make_common_meta(
    num_reqs: int, max_query_len: int = 1, max_seq_len: int = 16384
) -> CommonAttentionMetadata:
    num_tokens = num_reqs * max_query_len
    query_start_loc = torch.arange(0, num_tokens + 1, max_query_len, dtype=torch.int32)
    seq_lens = torch.full((num_reqs,), max_seq_len, dtype=torch.int32)
    return CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens=seq_lens,
        seq_lens_cpu_upper_bound=seq_lens,
        num_reqs=num_reqs,
        num_actual_tokens=num_tokens,
        max_query_len=max_query_len,
        max_seq_len=max_seq_len,
        block_table_tensor=torch.zeros((num_reqs, 1), dtype=torch.int32),
        slot_mapping=torch.zeros((num_tokens,), dtype=torch.int64),
        causal=True,
    )


@pytest.mark.parametrize(
    "num_sm,expected",
    [
        # NVIDIA L4 (58 SMs), 2 KV heads, cap=16
        (58, {1: 16, 2: 15, 4: 7, 8: 4, 16: 2, 24: 1, 32: 1}),
        # NVIDIA A10 (72 SMs), 2 KV heads, cap=16
        (72, {1: 16, 2: 16, 4: 9, 8: 5, 16: 2, 24: 2, 32: 1}),
    ],
)
def test_fa2_batch_aware_num_splits_schedule(num_sm, expected):
    builder = _make_builder(num_sm=num_sm, num_heads_q=16, num_heads_kv=2)
    for num_reqs, exp_splits in expected.items():
        meta = builder.build(0, _make_common_meta(num_reqs=num_reqs, max_query_len=1))
        assert meta.max_num_splits == exp_splits


def test_fa2_respects_tighter_config_cap():
    builder = _make_builder(num_sm=72, cfg_max_splits=8)
    assert builder.build(0, _make_common_meta(num_reqs=1)).max_num_splits == 8
    assert builder.build(0, _make_common_meta(num_reqs=8)).max_num_splits == 5

    # Uncapped config (0) falls back to the FA2 cap (16).
    uncapped = _make_builder(num_sm=72, cfg_max_splits=0)
    assert uncapped.build(0, _make_common_meta(num_reqs=1)).max_num_splits == 16


@pytest.mark.parametrize(
    "builder_kwargs,meta_kwargs",
    [
        # Prefill / multi-token spec verify must keep num_splits=0
        ({}, {"num_reqs": 2, "max_query_len": 4}),
        # Exceeds max_cudagraph_size
        ({"max_cudagraph_size": 16}, {"num_reqs": 32, "max_query_len": 1}),
        # MHA (num_heads_q == num_heads_kv)
        ({"num_heads_q": 8, "num_heads_kv": 8}, {"num_reqs": 1}),
        # Head dim not divisible by 8
        ({"head_size": 124}, {"num_reqs": 1}),
        # Sliding-window layer
        ({"sliding_window": (127, 0)}, {"num_reqs": 1}),
        # ALiBi layer
        ({"alibi_slopes": torch.zeros(16)}, {"num_reqs": 1}),
        # Document-range segments
        ({"doc_range_segments": True}, {"num_reqs": 1}),
        # Non-FULL CUDA graph mode (PIECEWISE only)
        ({"cudagraph_mode": CUDAGraphMode.PIECEWISE}, {"num_reqs": 1}),
        # R-SWA enabled
        ({"rswa_window": 128}, {"num_reqs": 1}),
    ],
)
def test_fa2_batch_aware_num_splits_fallbacks(builder_kwargs, meta_kwargs):
    builder = _make_builder(**builder_kwargs)
    meta = builder.build(0, _make_common_meta(**meta_kwargs))
    assert meta.max_num_splits == 0


@pytest.mark.parametrize(
    "builder_kwargs",
    [
        {"fa_version": 3},
        {"dcp_world_size": 2},
    ],
)
def test_fa2_batch_aware_disabled_for_fa3_and_dcp(builder_kwargs):
    builder = _make_builder(**builder_kwargs)
    assert builder._fa2_num_sm == 0


def test_fa2_batch_invariant_overrides_to_one(monkeypatch):
    import vllm.envs as envs

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    builder = _make_builder(num_sm=72)
    meta = builder.build(0, _make_common_meta(num_reqs=1))
    assert meta.max_num_splits == 1
