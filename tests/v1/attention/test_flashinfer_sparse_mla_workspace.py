# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for FlashInfer sparse MLA backend constraints."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm.v1.attention.backends.mla import flashinfer_mla_sparse as fi
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
    _DEFAULT_WORKSPACE_BUFFER_SIZE,
    FlashInferMLASparseTRTLLMBackend,
    _required_workspace_bytes,
    compute_trtllm_sparse_mla_workspace_bytes,
)

# Reporter config from vllm#50781: GLM-5.2 (64 q heads), TP=8, DCP=8,
# max_num_batched_tokens=16384, FlashInfer 0.6.14.
_REPORTER_HEADS_PER_RANK = 64 // 8
_REPORTER_DCP = 8
_REPORTER_MAX_TOKENS = 16384
# From the reported crash: trtllm-gen requested exactly this many bytes for
# trtllm_gen_softmax_workspace after an 8 MiB counter carve had left
# 404,750,336 of the 413,138,944-byte default buffer.
_REPORTER_OBSERVED_SOFTMAX_BYTES = 1_611_661_312
_REPORTER_OBSERVED_PRECARVE_BYTES = 8_388_608


def test_reporter_softmax_carve_is_reproduced_byte_exactly():
    # The crashing step scheduled 12288 tokens (a single 12K-token request);
    # the softmax slab formula must reproduce the kernel's request exactly:
    # 8 * (8 heads/rank * 8 dcp) * 12288 tokens * 256 + 1 MiB guard.
    softmax_bytes = compute_trtllm_sparse_mla_workspace_bytes(
        base_workspace_bytes=0,
        dcp_world_size=_REPORTER_DCP,
        num_heads_per_rank=_REPORTER_HEADS_PER_RANK,
        max_num_batched_tokens=12288,
    )
    assert softmax_bytes == _REPORTER_OBSERVED_SOFTMAX_BYTES


def test_reporter_config_covers_observed_overflow():
    computed = compute_trtllm_sparse_mla_workspace_bytes(
        base_workspace_bytes=_DEFAULT_WORKSPACE_BUFFER_SIZE,
        dcp_world_size=_REPORTER_DCP,
        num_heads_per_rank=_REPORTER_HEADS_PER_RANK,
        max_num_batched_tokens=_REPORTER_MAX_TOKENS,
    )
    assert computed >= (
        _REPORTER_OBSERVED_SOFTMAX_BYTES + _REPORTER_OBSERVED_PRECARVE_BYTES
    )


def test_non_dcp_size_is_unchanged():
    computed = compute_trtllm_sparse_mla_workspace_bytes(
        base_workspace_bytes=_DEFAULT_WORKSPACE_BUFFER_SIZE,
        dcp_world_size=1,
        num_heads_per_rank=128,
        max_num_batched_tokens=65536,
    )
    assert computed == _DEFAULT_WORKSPACE_BUFFER_SIZE


def test_dcp_size_is_capped_at_one_launch():
    # Launches cover at most 65535 tokens, so larger token budgets reuse the slab.
    at_limit = compute_trtllm_sparse_mla_workspace_bytes(
        base_workspace_bytes=0,
        dcp_world_size=2,
        num_heads_per_rank=8,
        max_num_batched_tokens=65535,
    )
    above_limit = compute_trtllm_sparse_mla_workspace_bytes(
        base_workspace_bytes=0,
        dcp_world_size=2,
        num_heads_per_rank=8,
        max_num_batched_tokens=131072,
    )
    assert above_limit == at_limit


def test_combined_pcp_dcp_rejects_flashinfer_sparse():
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=4,
            decode_context_parallel_size=4,
        ),
        model_config=None,
    )
    with patch("vllm.config.get_current_vllm_config", return_value=config):
        reason = FlashInferMLASparseTRTLLMBackend.supports_combination(
            head_size=576,
            dtype=torch.bfloat16,
            kv_cache_dtype="fp8",
            block_size=64,
            use_mla=True,
            has_sink=False,
            use_sparse=True,
            use_mm_prefix=False,
            device_capability=SimpleNamespace(major=10),
        )

    assert reason is not None
    assert "use FLASHMLA_SPARSE" in reason


@pytest.mark.parametrize("pcp_size,dcp_size", [(4, 1), (1, 4)])
def test_single_context_parallel_mode_allows_flashinfer_sparse(
    pcp_size: int, dcp_size: int
):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=dcp_size,
        ),
        model_config=None,
    )
    with patch("vllm.config.get_current_vllm_config", return_value=config):
        reason = FlashInferMLASparseTRTLLMBackend.supports_combination(
            head_size=576,
            dtype=torch.bfloat16,
            kv_cache_dtype="fp8",
            block_size=64,
            use_mla=True,
            has_sink=False,
            use_sparse=True,
            use_mm_prefix=False,
            device_capability=SimpleNamespace(major=10),
        )

    assert reason is None


def test_non_mla_model_skips_checks_and_reports_non_mla():
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace()),
    )
    with patch("vllm.config.get_current_vllm_config", return_value=config):
        reason = FlashInferMLASparseTRTLLMBackend.supports_combination(
            head_size=128,
            dtype=torch.bfloat16,
            kv_cache_dtype="fp8",
            block_size=64,
            use_mla=False,
            has_sink=False,
            use_sparse=False,
            use_mm_prefix=False,
            device_capability=SimpleNamespace(major=10),
        )
        reasons = FlashInferMLASparseTRTLLMBackend.validate_configuration(
            head_size=128,
            dtype=torch.bfloat16,
            kv_cache_dtype="fp8",
            block_size=64,
            use_mla=False,
            has_sink=False,
            use_sparse=False,
            use_mm_prefix=False,
            use_per_head_quant_scales=False,
            device_capability=SimpleNamespace(major=10),
            attn_type="decoder",
        )

    assert reason is None
    assert "non-MLA not supported" in reasons


def test_default_constant_matches_envs_default(monkeypatch):
    from vllm import envs

    monkeypatch.delenv("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", raising=False)
    assert _DEFAULT_WORKSPACE_BUFFER_SIZE == envs.VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE


def test_env_unset_returns_computed(monkeypatch):
    monkeypatch.delenv("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", raising=False)
    required = _required_workspace_bytes(
        dcp_world_size=_REPORTER_DCP,
        num_heads_per_rank=_REPORTER_HEADS_PER_RANK,
        max_num_batched_tokens=_REPORTER_MAX_TOKENS,
    )
    assert required == compute_trtllm_sparse_mla_workspace_bytes(
        _DEFAULT_WORKSPACE_BUFFER_SIZE,
        _REPORTER_DCP,
        _REPORTER_HEADS_PER_RANK,
        _REPORTER_MAX_TOKENS,
    )


def test_env_override_below_computed_is_respected_with_warning(monkeypatch):
    override = 100 * 1024 * 1024
    monkeypatch.setenv("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", str(override))
    with patch(
        "vllm.v1.attention.backends.mla.flashinfer_mla_sparse.logger"
    ) as mock_logger:
        required = _required_workspace_bytes(
            dcp_world_size=_REPORTER_DCP,
            num_heads_per_rank=_REPORTER_HEADS_PER_RANK,
            max_num_batched_tokens=_REPORTER_MAX_TOKENS,
        )
    assert required == override
    mock_logger.warning_once.assert_called_once()


def test_env_override_above_computed_is_respected_without_warning(monkeypatch):
    override = 8 * 1024 * 1024 * 1024
    monkeypatch.setenv("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", str(override))
    with patch(
        "vllm.v1.attention.backends.mla.flashinfer_mla_sparse.logger"
    ) as mock_logger:
        required = _required_workspace_bytes(
            dcp_world_size=_REPORTER_DCP,
            num_heads_per_rank=_REPORTER_HEADS_PER_RANK,
            max_num_batched_tokens=_REPORTER_MAX_TOKENS,
        )
    assert required == override
    mock_logger.warning_once.assert_not_called()


def test_prims_ts_shardq_reserves_the_rank_slice():
    """A prims_ts ShardQ step attends cdiv(T, tp) + 2 * max_num_seqs tokens
    with every head; the profile reservation covers that slice, not all T
    tokens with every head."""
    impl = object.__new__(fi.FlashInferMLASparseImpl)
    impl.__dict__.update(
        use_prims_ts=True,
        use_shardq=True,
        _sparse_bank_widths=[],
        _supports_nvfp4_fa4_prefill=False,
        num_heads=12,
        dcp_world_size=1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        topk_indices_buffer=None,
        prims_ts_buckets=(1024, 2048, 4096),
    )
    scheduler = SimpleNamespace(max_num_batched_tokens=32768, max_num_seqs=64)
    reserved = []
    with (
        patch.object(
            fi,
            "get_current_vllm_config",
            return_value=SimpleNamespace(scheduler_config=scheduler),
        ),
        patch.object(fi, "get_pcp_group", return_value=SimpleNamespace(world_size=8)),
        patch.object(fi.torch, "empty", side_effect=lambda n, **_: reserved.append(n)),
    ):
        impl.reserve_workspace()

    # 96 heads in 4096-row chunks; the step output holds the rank's
    # 4096 + 2 * 64 tokens.
    shardq_peak = 4096 * 96 * (512 + 64 + 1024 + 4) + 4224 * 96 * 512 * 2
    head_sharded_peak = 4096 * 12 * (512 + 64 + 1024 + 4) + 32768 * 12 * 512 * 2
    assert reserved == [max(shardq_peak, head_sharded_peak)]
    assert reserved[0] < 4096 * 96 * 1604 + 32768 * 96 * 512 * 2
