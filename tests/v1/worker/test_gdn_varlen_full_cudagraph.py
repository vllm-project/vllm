# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Qwen GDN 1D varlen CUDAGraphMode.FULL support."""

import pytest
import torch

import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as qwen_gdn_mod
from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
)
from vllm.config import SpeculativeConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec

BLOCK_SIZE = 16
DEVICE = torch.device("cpu")


def _make_supported_vllm_config(
    *,
    cudagraph_mode: CUDAGraphMode = CUDAGraphMode.FULL,
    max_cudagraph_capture_size: int = 256,
    max_num_seqs: int = 16,
    dtype: torch.dtype = torch.bfloat16,
    spec_tokens: int = 0,
    use_replayssm: bool = False,
    use_kda_recoverssm: bool = False,
    enable_prefix_caching: bool = False,
):
    vllm_config = create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B",
        block_size=BLOCK_SIZE,
        max_num_seqs=max_num_seqs,
        dtype=dtype,
    )
    vllm_config.compilation_config.cudagraph_mode = cudagraph_mode
    vllm_config.compilation_config.max_cudagraph_capture_size = (
        max_cudagraph_capture_size
    )
    vllm_config.cache_config.use_replayssm = use_replayssm
    vllm_config.cache_config.use_kda_recoverssm = use_kda_recoverssm
    vllm_config.cache_config.enable_prefix_caching = enable_prefix_caching
    if spec_tokens > 0:
        vllm_config.speculative_config = SpeculativeConfig(
            method="ngram",
            num_speculative_tokens=spec_tokens,
        )
    return vllm_config


def _make_mamba_spec(dtype: torch.dtype = torch.bfloat16) -> MambaSpec:
    return MambaSpec(
        block_size=BLOCK_SIZE,
        shapes=((16, 64), (16, 128, 128)),
        dtypes=(dtype, torch.float32),
    )


def _patch_supported_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qwen_gdn_mod.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        qwen_gdn_mod.current_platform,
        "is_device_capability",
        lambda cap: cap == 90,
    )
    monkeypatch.setattr(
        qwen_gdn_mod.current_platform,
        "is_device_capability_family",
        lambda _cap: False,
    )
    monkeypatch.setattr(
        qwen_gdn_mod,
        "_resolve_gdn_prefill_backend",
        lambda _cfg: ("auto", "flashinfer"),
    )
    monkeypatch.setattr(qwen_gdn_mod.envs, "VLLM_BATCH_INVARIANT", False)
    if not hasattr(torch.ops._C, "gdn_prefill_conv"):
        monkeypatch.setattr(torch.ops._C, "gdn_prefill_conv", object(), raising=False)


def _create_qwen_builder(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cudagraph_mode: CUDAGraphMode = CUDAGraphMode.FULL,
    max_cudagraph_capture_size: int = 256,
    max_num_seqs: int = 16,
    enable_prefix_caching: bool = False,
) -> qwen_gdn_mod.QwenGDNAttentionMetadataBuilder:
    _patch_supported_env(monkeypatch)
    vllm_config = _make_supported_vllm_config(
        cudagraph_mode=cudagraph_mode,
        max_cudagraph_capture_size=max_cudagraph_capture_size,
        max_num_seqs=max_num_seqs,
        enable_prefix_caching=enable_prefix_caching,
    )
    return qwen_gdn_mod.QwenGDNAttentionMetadataBuilder(
        kv_cache_spec=_make_mamba_spec(),
        layer_names=["layer.0"],
        vllm_config=vllm_config,
        device=DEVICE,
    )


class _QwenGDNBuilderSubclass(qwen_gdn_mod.QwenGDNAttentionMetadataBuilder):
    pass


@pytest.mark.parametrize("arch", ["sm90", "sm100"])
def test_get_cudagraph_support_returns_always_when_supported(
    monkeypatch: pytest.MonkeyPatch, arch: str
):
    _patch_supported_env(monkeypatch)
    if arch == "sm100":
        monkeypatch.setattr(
            qwen_gdn_mod.current_platform, "is_device_capability", lambda _cap: False
        )
        monkeypatch.setattr(
            qwen_gdn_mod.current_platform,
            "is_device_capability_family",
            lambda cap: cap == 100,
        )
    vllm_config = _make_supported_vllm_config()
    spec = _make_mamba_spec()

    support = qwen_gdn_mod.QwenGDNAttentionMetadataBuilder.get_cudagraph_support(
        vllm_config, spec
    )
    assert support == AttentionCGSupport.ALWAYS
    assert qwen_gdn_mod.QwenGDNAttentionBackend.get_builder_cls() is (
        qwen_gdn_mod.QwenGDNAttentionMetadataBuilder
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "batch_invariant",
        "spec_decode",
        "use_replayssm",
        "use_kda_recoverssm",
        "non_bf16_model",
        "non_bf16_spec",
        "non_mamba_spec",
        "bad_key_head_dim",
        "bad_value_head_dim",
        "bad_conv_kernel",
        "bad_hidden_act",
        "non_flashinfer_backend",
        "non_cuda",
        "unsupported_sm80",
        "unsupported_sm120",
        "subclass",
    ],
)
def test_get_cudagraph_support_gates_fallback_to_uniform_batch(
    monkeypatch: pytest.MonkeyPatch, mutation: str
):
    _patch_supported_env(monkeypatch)
    vllm_config = _make_supported_vllm_config()
    spec = _make_mamba_spec()
    cls = qwen_gdn_mod.QwenGDNAttentionMetadataBuilder

    if mutation == "batch_invariant":
        monkeypatch.setattr(qwen_gdn_mod.envs, "VLLM_BATCH_INVARIANT", True)
    elif mutation == "spec_decode":
        vllm_config = _make_supported_vllm_config(spec_tokens=2)
    elif mutation == "use_replayssm":
        vllm_config = _make_supported_vllm_config(use_replayssm=True)
    elif mutation == "use_kda_recoverssm":
        vllm_config = _make_supported_vllm_config(use_kda_recoverssm=True)
    elif mutation == "non_bf16_model":
        vllm_config.model_config.dtype = torch.float16
    elif mutation == "non_bf16_spec":
        spec = _make_mamba_spec(dtype=torch.float16)
    elif mutation == "non_mamba_spec":
        spec = AttentionSpec(
            block_size=BLOCK_SIZE,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.bfloat16,
        )
    elif mutation == "bad_key_head_dim":
        monkeypatch.setattr(
            vllm_config.model_config.hf_text_config,
            "linear_key_head_dim",
            64,
        )
    elif mutation == "bad_value_head_dim":
        monkeypatch.setattr(
            vllm_config.model_config.hf_text_config,
            "linear_value_head_dim",
            64,
        )
    elif mutation == "bad_conv_kernel":
        monkeypatch.setattr(
            vllm_config.model_config.hf_text_config,
            "linear_conv_kernel_dim",
            3,
        )
    elif mutation == "bad_hidden_act":
        monkeypatch.setattr(
            vllm_config.model_config.hf_text_config,
            "hidden_act",
            "gelu",
        )
    elif mutation == "non_flashinfer_backend":
        monkeypatch.setattr(
            qwen_gdn_mod,
            "_resolve_gdn_prefill_backend",
            lambda _cfg: ("triton", "triton"),
        )
    elif mutation == "non_cuda":
        monkeypatch.setattr(qwen_gdn_mod.current_platform, "is_cuda", lambda: False)
    elif mutation == "unsupported_sm80":
        monkeypatch.setattr(
            qwen_gdn_mod.current_platform, "is_device_capability", lambda _cap: False
        )
        monkeypatch.setattr(
            qwen_gdn_mod.current_platform,
            "is_device_capability_family",
            lambda cap: cap == 80,
        )
    elif mutation == "unsupported_sm120":
        monkeypatch.setattr(
            qwen_gdn_mod.current_platform, "is_device_capability", lambda _cap: False
        )
        monkeypatch.setattr(
            qwen_gdn_mod.current_platform,
            "is_device_capability_family",
            lambda cap: cap == 120,
        )
    elif mutation == "subclass":
        cls = _QwenGDNBuilderSubclass

    assert cls.get_cudagraph_support(vllm_config, spec) == (
        AttentionCGSupport.UNIFORM_BATCH
    )


def test_build_unified_varlen_masks_inactive_padding_rows(
    monkeypatch: pytest.MonkeyPatch,
):
    builder = _create_qwen_builder(
        monkeypatch, max_cudagraph_capture_size=256, max_num_seqs=8
    )
    # Row 0: fresh prefill (computed=0, q=12)
    # Row 1: continuation/decode (computed=19, q=1)
    # Row 2: chunked prefill continuation (computed=16, q=8)
    # Rows 3..4: zero-length CUDA graph padding rows with non-zero stale block IDs
    batch = BatchSpec(
        seq_lens=[12, 20, 24, 16, 16],
        query_lens=[12, 1, 8, 0, 0],
    )
    common = create_common_attn_metadata(batch, BLOCK_SIZE, DEVICE)
    block_table = torch.tensor(
        [[5, 6], [7, 8], [9, 10], [11, 12], [13, 14]], dtype=torch.int32
    )
    common = common.replace(block_table_tensor=block_table)

    meta = builder.build(0, common)

    assert meta.unified_varlen_full_cg is True
    assert meta.num_prefills == 5
    assert meta.num_prefill_tokens == 21
    assert meta.num_decodes == 0
    assert meta.num_actual_tokens == 21
    assert meta.prefill_query_start_loc is not None
    assert meta.prefill_query_start_loc.tolist() == [0, 12, 13, 21, 21, 21]
    assert meta.prefill_state_indices is not None
    assert meta.prefill_state_indices.tolist() == [
        5,
        7,
        9,
        NULL_BLOCK_ID,
        NULL_BLOCK_ID,
    ]
    assert meta.non_spec_state_indices_tensor is meta.prefill_state_indices
    assert meta.prefill_has_initial_state is not None
    assert meta.prefill_has_initial_state.tolist() == [
        False,
        True,
        True,
        False,
        False,
    ]
    # Persistent buffers are reused for CUDA graph replay safety.
    assert (
        meta.prefill_query_start_loc.data_ptr()
        == builder.non_spec_query_start_loc.data_ptr()
    )
    assert (
        meta.prefill_state_indices.data_ptr()
        == builder.non_spec_state_indices_tensor.data_ptr()
    )
    assert (
        meta.prefill_has_initial_state.data_ptr()
        == builder.varlen_has_initial_state.data_ptr()
    )


@pytest.mark.parametrize(
    "reason",
    [
        "pure_decode",
        "exceeds_max_bs",
        "exceeds_max_tokens",
        "not_full_mode",
    ],
)
def test_build_unified_varlen_fallback_conditions(
    monkeypatch: pytest.MonkeyPatch, reason: str
):
    cudagraph_mode = (
        CUDAGraphMode.FULL_AND_PIECEWISE
        if reason == "not_full_mode"
        else CUDAGraphMode.FULL
    )
    builder = _create_qwen_builder(
        monkeypatch,
        cudagraph_mode=cudagraph_mode,
        max_cudagraph_capture_size=64,
        max_num_seqs=4,
    )
    if reason == "pure_decode":
        batch = BatchSpec(seq_lens=[32, 32], query_lens=[1, 1])
    elif reason == "exceeds_max_bs":
        batch = BatchSpec(seq_lens=[16] * 5, query_lens=[4] * 5)
    elif reason == "exceeds_max_tokens":
        batch = BatchSpec(seq_lens=[80], query_lens=[80])
    else:
        batch = BatchSpec(seq_lens=[32, 32], query_lens=[32, 1])

    common = create_common_attn_metadata(batch, BLOCK_SIZE, DEVICE)
    if reason == "pure_decode":
        common = common.replace(
            is_prefilling=torch.tensor([False, False], dtype=torch.bool)
        )

    meta = builder.build(0, common)
    assert meta.unified_varlen_full_cg is False
    if reason == "pure_decode":
        assert meta.num_decodes == 2
        assert meta.num_prefills == 0


def test_build_unified_varlen_exports_apc_checkpoints_in_graph(
    monkeypatch: pytest.MonkeyPatch,
):
    builder = _create_qwen_builder(
        monkeypatch,
        max_cudagraph_capture_size=256,
        max_num_seqs=4,
        enable_prefix_caching=True,
    )
    batch = BatchSpec(seq_lens=[150, 32, 0, 0], query_lens=[150, 32, 0, 0])
    common = create_common_attn_metadata(batch, BLOCK_SIZE, DEVICE).replace(
        mamba_prefill_checkpoints={0: (128, 41)}
    )

    meta = builder.build(0, common)
    assert meta.unified_varlen_full_cg is True
    assert meta.checkpoint is not None
    assert meta.flashinfer_checkpoint_plan is not None
    assert meta.flashinfer_checkpoint_plan.every_n_tokens == 64
    assert meta.flashinfer_checkpoint_plan.num_checkpoints == 1
    assert meta.flashinfer_checkpoint_plan.cu_starts.tolist() == [0, 2, 2, 2, 2]
    assert meta.flashinfer_checkpoint_plan.slots is not None
    assert meta.flashinfer_checkpoint_plan.slots.tolist() == [-1, 41]
    assert meta.checkpoint.checkpoint_offsets.tolist() == [128, 0, 0, 0]
    assert meta.checkpoint.state_indices.tolist() == [
        41,
        NULL_BLOCK_ID,
        NULL_BLOCK_ID,
        NULL_BLOCK_ID,
    ]
    assert (
        meta.flashinfer_checkpoint_plan.cu_starts.data_ptr()
        == builder.varlen_ckpt_cu_starts.data_ptr()
    )
    assert (
        meta.flashinfer_checkpoint_plan.slots.data_ptr()
        == builder.varlen_ckpt_slots.data_ptr()
    )


def test_build_unified_varlen_treats_empty_checkpoints_dict_as_no_checkpoints(
    monkeypatch: pytest.MonkeyPatch,
):
    builder = _create_qwen_builder(
        monkeypatch,
        max_cudagraph_capture_size=64,
        max_num_seqs=4,
        enable_prefix_caching=True,
    )
    batch = BatchSpec(seq_lens=[32, 32], query_lens=[32, 1])
    common = create_common_attn_metadata(batch, BLOCK_SIZE, DEVICE).replace(
        mamba_prefill_checkpoints={}
    )

    meta = builder.build(0, common)
    assert meta.unified_varlen_full_cg is True
    assert meta.flashinfer_checkpoint_plan is not None
    assert meta.flashinfer_checkpoint_plan.num_checkpoints == 0
    assert meta.flashinfer_checkpoint_plan.cu_starts.tolist() == [0, 0, 0]


@pytest.mark.parametrize("enable_prefix_caching", [False, True])
def test_update_block_table_unified_varlen_remasks_padding(
    monkeypatch: pytest.MonkeyPatch, enable_prefix_caching: bool
):
    src = _create_qwen_builder(
        monkeypatch,
        max_cudagraph_capture_size=128,
        max_num_seqs=8,
        enable_prefix_caching=enable_prefix_caching,
    )
    dst = _create_qwen_builder(
        monkeypatch,
        max_cudagraph_capture_size=128,
        max_num_seqs=8,
        enable_prefix_caching=enable_prefix_caching,
    )
    batch = BatchSpec(seq_lens=[20, 10, 16], query_lens=[20, 1, 0])
    common = create_common_attn_metadata(batch, BLOCK_SIZE, DEVICE)
    src_table = torch.tensor([[2, 3], [4, 5], [6, 7]], dtype=torch.int32)
    dst_table = torch.tensor([[22, 23], [24, 25], [26, 27]], dtype=torch.int32)
    src_meta = src.build(0, common.replace(block_table_tensor=src_table))
    assert src_meta.unified_varlen_full_cg is True

    if enable_prefix_caching:
        dst.mamba_aligned_state_indices = dst_table

    updated = dst.update_block_table(src_meta, dst_table, common.slot_mapping)

    assert updated.unified_varlen_full_cg is True
    assert updated.prefill_state_indices is not None
    assert updated.prefill_state_indices.tolist() == [22, 24, NULL_BLOCK_ID]
    assert updated.non_spec_state_indices_tensor is updated.prefill_state_indices
    assert (
        updated.prefill_state_indices.data_ptr()
        == dst.non_spec_state_indices_tensor.data_ptr()
    )
    # Source group's indices remain untouched.
    # APC with seq_len=20 selects block column 1 without a precomputed table.
    expected_src = (
        [3, 4, NULL_BLOCK_ID] if enable_prefix_caching else [2, 4, NULL_BLOCK_ID]
    )
    assert src_meta.prefill_state_indices is not None
    assert src_meta.prefill_state_indices.tolist() == expected_src


def test_build_for_cudagraph_capture_allows_tokens_above_decode_max_bs(
    monkeypatch: pytest.MonkeyPatch,
):
    builder = _create_qwen_builder(
        monkeypatch, max_cudagraph_capture_size=256, max_num_seqs=4
    )
    assert builder.decode_cudagraph_max_bs == 4

    # num_actual_tokens=128 > decode_cudagraph_max_bs=4, within max_capture=256
    batch = BatchSpec(seq_lens=[64, 64, 0, 0], query_lens=[64, 64, 0, 0])
    common = create_common_attn_metadata(batch, BLOCK_SIZE, DEVICE)
    meta = builder.build_for_cudagraph_capture(common)

    assert meta.unified_varlen_full_cg is True
    assert meta.num_prefills == 4
    assert meta.num_prefill_tokens == 128
    assert meta.prefill_state_indices is not None
    assert meta.prefill_state_indices[2:].tolist() == [
        NULL_BLOCK_ID,
        NULL_BLOCK_ID,
    ]

    # Base GDNAttentionMetadataBuilder (UNIFORM_BATCH) still enforces decode cap.
    base_builder = GDNAttentionMetadataBuilder(
        kv_cache_spec=_make_mamba_spec(),
        layer_names=["layer.0"],
        vllm_config=_make_supported_vllm_config(
            max_cudagraph_capture_size=256, max_num_seqs=4
        ),
        device=DEVICE,
    )
    with pytest.raises(AssertionError):
        base_builder.build_for_cudagraph_capture(common)
