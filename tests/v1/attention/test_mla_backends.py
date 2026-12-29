# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for v1 MLA backends without GPUModelRunner dependency.

Known Issues:
- FLASH_ATTN_MLA backend occasionally produces NaN values in
  test_backend_correctness[mixed_small] when run after
  test_backend_correctness[small_prefill], but passes when run alone.
"""

import sys
from types import MethodType, SimpleNamespace
from typing import Any, Literal

import pytest
import regex as re
import torch

from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
    try_get_attention_backend,
)
from vllm import _custom_ops as ops
from vllm.config import CUDAGraphMode
from vllm.config.vllm import VllmConfig, set_current_vllm_config
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.model_executor.layers.attention import mla_attention as mla_attention_module
from vllm.model_executor.layers.attention.mla_attention import (
    MLAAttention,
    MLACommonBaseImpl,
    MLACommonMetadataBuilder,
    QueryLenSupport,
    _DecodeConcatQuantFP8,
    build_mla_chunked_context_metadata,
)
from vllm.model_executor.layers.attention.sparse_mla_attention import _use_masked_mha
from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE, set_random_seed
from vllm.v1.attention.backend import CommonAttentionMetadata, MLAAttentionImpl
from vllm.v1.attention.backends.fa_utils import flash_attn_supports_mla
from vllm.v1.attention.backends.mla import flashmla as flashmla_module
from vllm.v1.attention.backends.mla import tokenspeed_mla as tokenspeed_mla_module
from vllm.v1.attention.backends.mla.prefill import (
    MLAPrefillBackendEnum,
    get_mla_prefill_backend,
)
from vllm.v1.attention.backends.mla.prefill.base import MLADimensions
from vllm.v1.attention.backends.mla.prefill.selector import (
    MLAPrefillSelectorConfig,
)
from vllm.v1.attention.backends.mla.prefill.trtllm_ragged import (
    is_cute_dsl_mla_prefill_supported,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.ops.flashmla import is_flashmla_dense_supported
from vllm.v1.kv_cache_interface import (
    KVQuantMode,
    MLAAttentionSpec,
    get_block_table_width,
    is_quantized_kv_cache,
)

BACKENDS_TO_TEST = [
    AttentionBackendEnum.CUTLASS_MLA,
    AttentionBackendEnum.FLASHMLA,
    AttentionBackendEnum.FLASH_ATTN_MLA,
    AttentionBackendEnum.FLASHINFER_MLA,
    AttentionBackendEnum.TRITON_MLA,
    AttentionBackendEnum.TOKENSPEED_MLA,
]

if current_platform.is_rocm():
    BACKENDS_TO_TEST += [
        AttentionBackendEnum.ROCM_AITER_MLA,
        AttentionBackendEnum.ROCM_AITER_TRITON_MLA,
    ]

DEVICE_TYPE = current_platform.device_type


@pytest.mark.parametrize(
    ("tensor_parallel_size", "query_len", "expected"),
    [
        (1, 8192, True),
        (1, 9216, False),
        (2, 20480, True),
        (2, 24576, False),
        (4, 48 * 1024, True),
        (4, 56 * 1024, False),
        (8, 112 * 1024, True),
        (8, 128 * 1024, False),
    ],
)
def test_glm5_masked_mha_pure_prefill_routing(
    tensor_parallel_size, query_len, expected
):
    assert (
        _use_masked_mha(
            backend_name="FLASHMLA_SPARSE",
            tensor_parallel_size=tensor_parallel_size,
            qk_head_dim=256,
            v_head_dim=256,
            query_len=query_len,
            seq_len=query_len,
            has_context=False,
        )
        is expected
    )


@pytest.mark.parametrize(
    ("tensor_parallel_size", "query_len", "seq_len", "expected"),
    [
        (1, 8192, 8192, False),
        (2, 4096, 6144, True),
        (2, 4096, 8192, False),
        (2, 8192, 10240, True),
        (4, 16384, 24576, True),
        (4, 16384, 32768, False),
        (4, 32768, 34 * 1024, True),
        (4, 32768, 36 * 1024, False),
        (8, 32768, 49152, True),
        (8, 32768, 65536, False),
    ],
)
def test_glm5_masked_mha_context_routing(
    tensor_parallel_size, query_len, seq_len, expected
):
    assert (
        _use_masked_mha(
            backend_name="FLASHMLA_SPARSE",
            tensor_parallel_size=tensor_parallel_size,
            qk_head_dim=256,
            v_head_dim=256,
            query_len=query_len,
            seq_len=seq_len,
            has_context=True,
        )
        is expected
    )


@pytest.mark.parametrize(
    ("tensor_parallel_size", "query_len", "seq_len", "has_context", "expected"),
    [
        (4, 36 * 1024, 36 * 1024, False, True),
        (4, 40 * 1024, 40 * 1024, False, False),
        (4, 4 * 1024, 12 * 1024, True, True),
        (4, 4 * 1024, 16 * 1024, True, False),
        (4, 24 * 1024, 28 * 1024, True, True),
        (4, 32 * 1024, 36 * 1024, True, False),
        (8, 64 * 1024, 64 * 1024, False, True),
        (8, 68 * 1024, 68 * 1024, False, False),
        (8, 4 * 1024, 20 * 1024, True, True),
        (8, 16 * 1024, 32 * 1024, True, True),
        (8, 48 * 1024, 64 * 1024, True, True),
        (8, 56 * 1024, 72 * 1024, True, True),
        (8, 63 * 1024, 79 * 1024, True, False),
    ],
)
def test_glm5_flashinfer_masked_mha_routing(
    tensor_parallel_size, query_len, seq_len, has_context, expected
):
    assert (
        _use_masked_mha(
            backend_name="FLASHINFER_MLA_SPARSE",
            tensor_parallel_size=tensor_parallel_size,
            qk_head_dim=256,
            v_head_dim=256,
            query_len=query_len,
            seq_len=seq_len,
            has_context=has_context,
        )
        is expected
    )


@pytest.mark.parametrize("qk_rope_head_dim", [64, 0], ids=["rope", "nope"])
def test_concat_k_nope_k_pe_matches_torch_cat(qk_rope_head_dim):
    """The K concat used by the MLA prefill context loop must equal torch.cat of
    k_nope with the broadcast k_pe; with no RoPE part it returns k_nope itself
    instead of allocating and copying."""
    torch.manual_seed(0)
    num_tokens, num_heads, qk_nope_head_dim = 5, 4, 256
    k_nope = torch.randn(num_tokens, num_heads, qk_nope_head_dim, dtype=torch.bfloat16)
    k_pe = torch.randn(num_tokens, 1, qk_rope_head_dim, dtype=torch.bfloat16)
    impl = SimpleNamespace(_use_flashinfer_concat_mla_k=False)

    k = MLACommonBaseImpl._concat_k_nope_k_pe(impl, k_nope, k_pe)

    expected = torch.cat([k_nope, k_pe.expand(-1, num_heads, -1)], dim=-1)
    assert k.shape == (num_tokens, num_heads, qk_nope_head_dim + qk_rope_head_dim)
    torch.testing.assert_close(k, expected, rtol=0, atol=0)
    assert (k.data_ptr() == k_nope.data_ptr()) == (qk_rope_head_dim == 0)


def test_masked_mha_routing_is_dimension_specific():
    assert _use_masked_mha(
        backend_name="FLASHMLA_SPARSE",
        tensor_parallel_size=1,
        qk_head_dim=192,
        v_head_dim=128,
        query_len=1536,
        seq_len=2048,
        has_context=True,
    )
    assert not _use_masked_mha(
        backend_name="FLASHMLA_SPARSE",
        tensor_parallel_size=1,
        qk_head_dim=128,
        v_head_dim=128,
        query_len=1536,
        seq_len=2048,
        has_context=True,
    )


@pytest.mark.parametrize(
    ("cache_dtype", "expected_quant_mode"),
    [
        ("auto", KVQuantMode.NONE),
        ("fp8_ds_mla", KVQuantMode.FP8_PER_TENSOR),
        ("nvfp4", KVQuantMode.NVFP4),
    ],
)
@pytest.mark.parametrize(
    ("sm120", "kv_lora_rank", "rope_dim", "row_bytes"),
    [
        (False, 512, 64, 656),
        (False, 512, 0, 656),
        (True, 512, 64, 656),
        (True, 512, 0, 528),
        (True, 256, 0, 656),
    ],
)
def test_mla_kv_cache_spec_uses_layer_cache_dtype(
    cache_dtype: str,
    expected_quant_mode: KVQuantMode,
    sm120: bool,
    kv_lora_rank: int,
    rope_dim: int,
    row_bytes: int,
):
    if cache_dtype == "nvfp4" and (sm120 or rope_dim != 64):
        pytest.skip("nvfp4 is dense MLA with RoPE; these rows vary sparse impls")
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import (
        FlashInferMLASparseSM120Impl,
    )
    from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseImpl

    impl: Any = object.__new__(
        FlashInferMLASparseSM120Impl if sm120 else FlashMLASparseImpl
    )
    impl.kv_lora_rank = kv_lora_rank
    impl.qk_rope_head_dim = rope_dim
    layer = SimpleNamespace(
        attn_backend=flashmla_module.FlashMLABackend,
        impl=impl,
        kv_cache_dtype=cache_dtype,
        head_size=kv_lora_rank + rope_dim,
        topk_buffer_width=None,
        indexer=None,
        sliding_window=None,
    )
    layer._uses_flat_kv_cache = MethodType(MLAAttention._uses_flat_kv_cache, layer)
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=64), model_config=None
    )

    spec = MLAAttention.get_kv_cache_config(layer, vllm_config).spec

    assert isinstance(spec, MLAAttentionSpec)
    assert spec.cache_dtype_str == cache_dtype
    assert spec.kv_quant_mode == expected_quant_mode
    if cache_dtype == "fp8_ds_mla":
        assert spec.state_content_bytes == row_bytes
        assert spec.page_size_bytes == 64 * row_bytes
    elif cache_dtype == "nvfp4":
        backend = pytest.importorskip(
            "vllm.v1.attention.backends.mla.flashinfer_mla"
        ).FlashInferMLABackend
        # 256 B FP4 NoPE + 64 B FP8 RoPE + 32 B FP8 block scales per token.
        assert backend.customize_spec(spec).page_size_bytes == 64 * 352


@pytest.mark.parametrize(
    ("kv_cache_dtype", "message"),
    [
        ("fp8", "kv_cache_dtype=fp8 (served as fp8_ds_mla)."),
        ("fp8_e4m3", "kv_cache_dtype=fp8_e4m3 (served as fp8_ds_mla)."),
        ("fp8_ds_mla", "kv_cache_dtype=fp8_ds_mla."),
        ("nvfp4_ds_mla", "kv_cache_dtype=nvfp4_ds_mla."),
    ],
)
def test_sliding_window_mla_rejects_ds_mla_kv_cache(
    dist_init, default_vllm_config, kv_cache_dtype: str, message: str
):
    """Sliding-window layers that have not opted in must not run a DS-MLA cache,
    including fp8 aliases a sparse backend would serve as fp8_ds_mla; the shared
    cache config must stay as the user set it."""
    from vllm.config import CacheConfig
    from vllm.model_executor.layers.linear import ColumnParallelLinear
    from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseBackend

    num_heads, nope, rope, v_dim, kv_lora_rank = 8, 128, 64, 128, 512
    cache_config = CacheConfig(cache_dtype=kv_cache_dtype)
    kv_b_proj = ColumnParallelLinear(
        kv_lora_rank, num_heads * (nope + v_dim), bias=False
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        MLAAttention(
            num_heads=num_heads,
            scale=1.0,
            qk_nope_head_dim=nope,
            qk_rope_head_dim=rope,
            v_head_dim=v_dim,
            q_lora_rank=512,
            kv_lora_rank=kv_lora_rank,
            kv_b_proj=kv_b_proj,
            cache_config=cache_config,
            attn_backend=FlashMLASparseBackend,
            use_sparse=True,
            sliding_window=512,
        )
    assert cache_config.cache_dtype == kv_cache_dtype


@pytest.mark.parametrize("batch_invariant", [False, True])
def test_chunked_context_splits_under_batch_invariance(monkeypatch, batch_invariant):
    """Under batch invariance, where a request's context is split must not
    depend on the requests ahead of it: merged partials round differently."""
    monkeypatch.setattr(
        mla_attention_module.envs, "VLLM_BATCH_INVARIANT", batch_invariant
    )

    def context_splits(context_lens: list[int]) -> list[list[int]]:
        metadata = build_mla_chunked_context_metadata(
            context_lens_cpu=torch.tensor(context_lens, dtype=torch.int32),
            prefill_query_start_loc_cpu=torch.arange(len(context_lens) + 1),
            chunked_prefill_workspace=torch.empty(0),
            chunked_prefill_workspace_size=256,
            block_size=64,
            align_chunk_to_block=True,
            device=torch.device("cpu"),
            dcp_world_size=1,
            dcp_local_block_size=0,
            dcp_virtual_block_size=0,
        )
        assert metadata is not None
        splits: list[list[int]] = []
        for chunk in metadata.chunks:
            for start, length in zip(chunk.starts.tolist(), chunk.seq_lens.tolist()):
                if start == 0:  # the first piece of the next request
                    splits.append([])
                splits[-1].append(length)
        return splits

    # The second request fits the workspace by itself, but not after the first.
    assert context_splits([200]) == [[200]]
    second = [200] if batch_invariant else [64, 136]
    assert context_splits([192, 200]) == [[192], second]
    # A request larger than the workspace splits where it does alone.
    assert context_splits([600]) == [[256, 256, 88]]
    second = [[256, 256, 88]] if batch_invariant else [[64, 256, 256, 24]]
    assert context_splits([192, 600])[1:] == second


@pytest.mark.cpu_test
def test_dcp_chunked_context_accepts_non_virtual_block_aligned_prefix():
    context_lens_cpu = torch.tensor([65, 96], dtype=torch.int32)
    prefill_query_start_loc_cpu = torch.tensor([0, 1, 2], dtype=torch.int32)

    metadata = build_mla_chunked_context_metadata(
        context_lens_cpu=context_lens_cpu,
        prefill_query_start_loc_cpu=prefill_query_start_loc_cpu,
        chunked_prefill_workspace=torch.empty(0),
        chunked_prefill_workspace_size=128,
        block_size=64,
        align_chunk_to_block=True,
        device=torch.device("cpu"),
        dcp_world_size=4,
        dcp_local_block_size=1,
        dcp_virtual_block_size=4,
    )

    assert metadata is not None
    assert metadata.context_lens.tolist() == [65, 96]
    assert [chunk.seq_lens.tolist() for chunk in metadata.chunks] == [[65], [96]]
    assert [chunk.starts.tolist() for chunk in metadata.chunks] == [[0], [0]]
    assert [chunk.local_context_lens_allranks for chunk in metadata.chunks] == [
        [[17, 16, 16, 16]],
        [[24, 24, 24, 24]],
    ]
    assert [chunk.padded_local_seq_lens for chunk in metadata.chunks] == [
        [17],
        [24],
    ]
    # set on every chunk when dcp_world_size > 1
    assert [chunk.padded_local_cu_seq_lens.tolist() for chunk in metadata.chunks] == [  # type: ignore[union-attr]
        [0, 17],
        [0, 24],
    ]
    assert [chunk.cu_seq_lens.tolist() for chunk in metadata.chunks] == [
        [0, 65],
        [0, 96],
    ]
    assert [chunk.num_context_tokens for chunk in metadata.chunks] == [65, 96]
    assert [chunk.num_local_context_tokens for chunk in metadata.chunks] == [17, 24]


# Remove sm100 backends from the list if not using sm100
if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).major < 10:
    BACKENDS_TO_TEST.remove(AttentionBackendEnum.CUTLASS_MLA)
    BACKENDS_TO_TEST.remove(AttentionBackendEnum.FLASHINFER_MLA)
    BACKENDS_TO_TEST.remove(AttentionBackendEnum.TOKENSPEED_MLA)

# Remove FLASH_ATTN_MLA from the list if not supported
if not flash_attn_supports_mla():
    BACKENDS_TO_TEST.remove(AttentionBackendEnum.FLASH_ATTN_MLA)

# Remove FLASHMLA from the list if not supported
if not is_flashmla_dense_supported()[0]:
    BACKENDS_TO_TEST.remove(AttentionBackendEnum.FLASHMLA)

# Remove TOKENSPEED_MLA if the optional package is not installed
if AttentionBackendEnum.TOKENSPEED_MLA in BACKENDS_TO_TEST:
    try:
        import tokenspeed_mla  # noqa: F401
    except ImportError:
        BACKENDS_TO_TEST.remove(AttentionBackendEnum.TOKENSPEED_MLA)


def _bare_mla_layer(
    monkeypatch,
    kv_b_weight: torch.Tensor,
    num_heads: int,
    qk_nope_head_dim: int,
    v_head_dim: int,
) -> MLAAttention:
    """An MLAAttention with only the state process_weights_after_loading and
    _v_up_proj use, around an unquantized kv_b_proj weight [N*(P+V), L]."""
    layer = MLAAttention.__new__(MLAAttention)
    torch.nn.Module.__init__(layer)
    layer.kv_lora_rank = kv_b_weight.shape[1]
    layer.num_heads = num_heads
    layer.qk_nope_head_dim = qk_nope_head_dim
    layer.v_head_dim = v_head_dim
    layer.kv_b_proj = torch.nn.Module()
    layer.kv_b_proj.weight = torch.nn.Parameter(kv_b_weight)
    layer.kv_b_proj.quant_method = None
    layer.is_aiter_triton_fp4_bmm_enabled = False
    layer.is_aiter_triton_fp8_bmm_enabled = False
    layer.is_aiter_triton_bf16_bmm_enabled = False
    layer.is_amx_bmm_enabled = False
    layer.dcp_q_replicate = False
    layer.dcp_manager = None
    layer.quant_config = None
    layer.layer_name = "test"
    layer.act_dtype = torch.float32
    layer.impl = SimpleNamespace(process_weights_after_loading=lambda act_dtype: None)

    monkeypatch.setattr(
        mla_attention_module, "set_default_quant_scales", lambda *_, **__: None
    )
    return layer


def test_mla_post_load_preserves_runtime_weight_addresses(monkeypatch):
    layer = _bare_mla_layer(
        monkeypatch,
        torch.arange(28.0, dtype=torch.float16).reshape(14, 2),
        num_heads=2,
        qk_nope_head_dim=3,
        v_head_dim=4,
    )

    with torch.no_grad():
        layer.process_weights_after_loading()
        assert isinstance(layer.W_UV, torch.nn.Parameter)
        assert isinstance(layer.W_UK_T, torch.nn.Parameter)
        w_uv_ptr = layer.W_UV.data_ptr()
        w_uk_t_ptr = layer.W_UK_T.data_ptr()
        old_w_uv = layer.W_UV.clone()
        old_w_uk_t = layer.W_UK_T.clone()

        layer.kv_b_proj.weight.add_(100)
        layer.process_weights_after_loading()

    assert layer.W_UV.data_ptr() == w_uv_ptr
    assert layer.W_UK_T.data_ptr() == w_uk_t_ptr
    torch.testing.assert_close(layer.W_UV, old_w_uv + 100)
    torch.testing.assert_close(layer.W_UK_T, old_w_uk_t + 100)


# Kimi-K2 MLA at TP8.
_KIMI_TP8_MLA_DIMS = dict(
    num_heads=8, kv_lora_rank=512, qk_nope_head_dim=128, qk_rope_head_dim=64
)


def _kimi_decode_query_inputs(num_tokens: int):
    """q_nope (N, B, P) and q_pe (B, N, R) as strided views of the q_b_proj
    output, and W_UK^T as split_kv_b_proj + process_weights_after_loading lay
    it out."""
    num_heads = _KIMI_TP8_MLA_DIMS["num_heads"]
    kv_lora_rank = _KIMI_TP8_MLA_DIMS["kv_lora_rank"]
    nope, rope = (
        _KIMI_TP8_MLA_DIMS["qk_nope_head_dim"],
        _KIMI_TP8_MLA_DIMS["qk_rope_head_dim"],
    )
    q = torch.randn(
        num_tokens, num_heads, nope + rope, dtype=torch.bfloat16, device="cuda"
    )
    q_nope, q_pe = q.split([nope, rope], dim=-1)
    kv_b_weight = 0.05 * torch.randn(
        num_heads * 2 * nope, kv_lora_rank, dtype=torch.bfloat16, device="cuda"
    )
    w_uk, _ = kv_b_weight.T.view(kv_lora_rank, num_heads, -1).split(
        [nope, nope], dim=-1
    )
    return q_nope.transpose(0, 1), q_pe, w_uk.permute(1, 2, 0)


def _unfused_padded_decode_query(q_nope, w_uk_t, q_pe, scale):
    """The padded fp8 query MLAAttention builds without the fused AITER kernel:
    torch.bmm into a token-major buffer, _DecodeConcatQuantFP8, then
    get_mla_padded_q."""
    from vllm.v1.attention.backends.mla.rocm_aiter_mla import AiterMLAHelper

    num_heads, num_tokens, _ = q_nope.shape
    ql_nope = q_nope.new_empty(num_tokens, num_heads, w_uk_t.shape[-1])
    torch.bmm(q_nope, w_uk_t, out=ql_nope.transpose(0, 1))
    with set_current_vllm_config(VllmConfig()):
        concat_quant = _DecodeConcatQuantFP8(
            static=True, group_shape=GroupShape.PER_TENSOR, compile_native=True
        )
    return AiterMLAHelper.get_mla_padded_q(
        num_heads, concat_quant.forward_native(ql_nope, q_pe, scale)
    )


def _assert_fused_decode_query_close(out, ref):
    assert out.shape == ref.shape and out.dtype == ref.dtype
    # A different accumulation order can flip a bf16 rounding of the BMM
    # result, which moves the fp8 value by at most one step.
    torch.testing.assert_close(out.float(), ref.float(), atol=2**-9, rtol=2**-3)
    mismatch = (out.view(torch.uint8) != ref.view(torch.uint8)).float().mean()
    assert mismatch.item() < 0.01


@pytest.mark.skipif(not current_platform.is_rocm(), reason="AITER is ROCm-only")
@pytest.mark.parametrize(
    ("num_heads", "v_head_dim", "kv_lora_rank", "num_tokens", "tuned", "gfx950_only"),
    [
        # AITER's gfx942/gfx950 N=1024, K=4096 config tunes up to 1024 tokens.
        pytest.param(4, 1024, 4096, 32, True, False, id="n1024-k4096-m32"),
        pytest.param(4, 1024, 4096, 100, True, False, id="n1024-k4096-m100"),
        pytest.param(4, 1024, 4096, 2048, False, False, id="n1024-k4096-m2048"),
        # Kimi-K2 W_UV at TP8 (B=8, N=128, K=512): tuned up to 128 tokens.
        pytest.param(8, 128, 512, 64, True, True, id="kimi-tp8-m64"),
        pytest.param(8, 128, 512, 256, False, True, id="kimi-tp8-m256"),
    ],
)
def test_mla_v_up_proj_follows_tuned_aiter_triton_bf16_bmm(
    monkeypatch, num_heads, v_head_dim, kv_lora_rank, num_tokens, tuned, gfx950_only
):
    """_v_up_proj runs AITER's Triton bf16 BMM exactly for shapes AITER has a
    tuned config for, and matches the torch.bmm path it replaces."""
    import triton

    from vllm._aiter_ops import is_aiter_found_and_supported, rocm_aiter_ops
    from vllm.platforms.rocm import on_gfx950

    if not is_aiter_found_and_supported():
        pytest.skip("AITER is not available on this platform")
    if gfx950_only and not on_gfx950():
        pytest.skip("AITER tunes this shape for gfx950 only")
    assert (
        rocm_aiter_ops.is_triton_bf16_bmm_tuned(
            num_heads, num_tokens, v_head_dim, kv_lora_rank
        )
        is tuned
    ), "AITER's tuned BATCHED_GEMM-A16W16 configs changed; update this case"

    qk_nope_head_dim = 128
    set_random_seed(0)
    kv_b_weight = 0.02 * torch.randn(
        num_heads * (qk_nope_head_dim + v_head_dim),
        kv_lora_rank,
        dtype=torch.bfloat16,
        device="cuda",
    )
    layer = _bare_mla_layer(
        monkeypatch, kv_b_weight, num_heads, qk_nope_head_dim, v_head_dim
    )
    layer.act_dtype = torch.bfloat16
    with torch.no_grad():
        layer.process_weights_after_loading()
    x = torch.randn(
        num_tokens, num_heads * kv_lora_rank, dtype=torch.bfloat16, device="cuda"
    )

    # torch.profiler on ROCm can drop kernel records that arrive after the
    # session's flush (ROCm/rocm-systems#14378), so record Triton launches.
    launched: list[str] = []
    monkeypatch.setattr(
        triton.knobs.runtime,
        "launch_enter_hook",
        lambda metadata: launched.append(metadata.get()["name"]),
    )

    outs, kernels = {}, {}
    for use_triton in (False, True):
        layer.is_aiter_triton_bf16_bmm_enabled = use_triton
        out = torch.full(
            (num_tokens, num_heads * v_head_dim),
            float("nan"),
            dtype=torch.bfloat16,
            device="cuda",
        )
        launched.clear()
        layer._v_up_proj(x, out)
        torch.accelerator.synchronize()
        kernels[use_triton] = list(launched)
        outs[use_triton] = out

    ran_triton = any("batched_gemm_bf16" in k for k in kernels[True])
    assert ran_triton is tuned, kernels[True]
    assert not any("batched_gemm_bf16" in k for k in kernels[False]), kernels[False]
    torch.testing.assert_close(outs[True], outs[False])


@pytest.mark.skipif(not current_platform.is_rocm(), reason="AITER is ROCm-only")
@pytest.mark.parametrize("num_tokens", [1, 64, 300])
@pytest.mark.parametrize("q_scale", [1.0, 0.37])
def test_aiter_fused_decode_query_matches_unfused_ops(num_tokens, q_scale):
    """The fused AITER decode query (Kimi-K2 at TP8: 8 heads, L=512, P=128) is
    the padded fp8 query MLAAttention builds otherwise: torch.bmm into a
    token-major buffer, _DecodeConcatQuantFP8, then get_mla_padded_q."""
    from vllm._aiter_ops import is_aiter_found_and_supported, rocm_aiter_ops
    from vllm.v1.attention.backends.mla.rocm_aiter_mla import AiterMLAHelper

    if not is_aiter_found_and_supported():
        pytest.skip("AITER is not available on this platform")
    if not rocm_aiter_ops.is_fused_bf16_bmm_cat_quant_pad_mla_tuned(
        _KIMI_TP8_MLA_DIMS["num_heads"],
        _KIMI_TP8_MLA_DIMS["kv_lora_rank"],
        _KIMI_TP8_MLA_DIMS["qk_nope_head_dim"],
    ):
        pytest.skip("installed AITER has no tuned fused MLA decode query kernel")

    set_random_seed(0)
    q_nope, q_pe, w_uk_t = _kimi_decode_query_inputs(num_tokens)
    scale = torch.tensor(q_scale, dtype=torch.float32, device="cuda")
    padded_heads = AiterMLAHelper.get_actual_mla_num_heads(q_nope.shape[0])

    ref = _unfused_padded_decode_query(q_nope, w_uk_t, q_pe, scale)
    out = rocm_aiter_ops.fused_bf16_bmm_cat_quant_pad_mla(
        q_nope, w_uk_t, q_pe, scale, padded_heads
    )
    _assert_fused_decode_query_close(out, ref)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="AITER is ROCm-only")
@pytest.mark.parametrize("num_tokens", [1, 64, 300])
@pytest.mark.parametrize("is_neox", [False, True])
# k_scale = 0.004 saturates the fp8 cache.
@pytest.mark.parametrize("k_scale", [1.0, 0.004])
def test_aiter_fused_rope_kv_cache_decode_query_matches_unfused_ops(
    num_tokens, is_neox, k_scale
):
    """With the RoPE and the fp8 KV-cache write folded in, the fused AITER decode
    query writes the same cache bytes as concat_and_cache_mla_rope_fused and
    builds the query the unfused ops build from its roped q_pe."""
    from vllm._aiter_ops import is_aiter_found_and_supported, rocm_aiter_ops
    from vllm.v1.attention.backends.mla.rocm_aiter_mla import AiterMLAHelper

    if not is_aiter_found_and_supported():
        pytest.skip("AITER is not available on this platform")
    kv_lora_rank = _KIMI_TP8_MLA_DIMS["kv_lora_rank"]
    rope = _KIMI_TP8_MLA_DIMS["qk_rope_head_dim"]
    if not rocm_aiter_ops.is_fused_bf16_bmm_rope_cat_quant_pad_cache_mla_tuned(
        _KIMI_TP8_MLA_DIMS["num_heads"],
        kv_lora_rank,
        _KIMI_TP8_MLA_DIMS["qk_nope_head_dim"],
    ):
        pytest.skip("installed AITER has no tuned fused RoPE + KV-cache kernel")

    set_random_seed(0)
    q_nope, q_pe, w_uk_t = _kimi_decode_query_inputs(num_tokens)
    kv_lora = torch.randn(
        num_tokens, kv_lora_rank + rope, dtype=torch.bfloat16, device="cuda"
    )
    kv_c, k_pe = kv_lora.split([kv_lora_rank, rope], dim=-1)
    max_position = 4096
    angles = torch.rand(max_position, rope // 2, dtype=torch.float32, device="cuda")
    cos_sin_cache = torch.cat([angles.cos(), angles.sin()], dim=-1).to(torch.bfloat16)
    positions = torch.randint(0, max_position, (num_tokens,), device="cuda")
    block_size = 16
    num_blocks = cdiv(num_tokens, block_size) + 2
    slot_mapping = torch.randperm(num_blocks * block_size, device="cuda")[:num_tokens]
    slot_mapping[1::5] = -1  # CUDA-graph padding tokens
    kv_cache = torch.randint(
        0,
        256,
        (num_blocks, block_size, kv_lora_rank + rope),
        dtype=torch.uint8,
        device="cuda",
    )
    q_scale = torch.tensor(0.37, dtype=torch.float32, device="cuda")
    k_scale_t = torch.tensor([k_scale], dtype=torch.float32, device="cuda")
    padded_heads = AiterMLAHelper.get_actual_mla_num_heads(q_nope.shape[0])

    ref_cache = kv_cache.clone()
    ref_q_pe = q_pe.clone()
    ops.concat_and_cache_mla_rope_fused(
        positions,
        ref_q_pe,
        k_pe.clone(),
        kv_c.contiguous(),
        cos_sin_cache,
        is_neox,
        slot_mapping,
        ref_cache,
        "fp8",
        k_scale_t,
    )
    # This AITER path excludes DCP and leaves padding queries unrotated.
    ref_q_pe = torch.where((slot_mapping < 0)[:, None, None], q_pe, ref_q_pe)
    ref = _unfused_padded_decode_query(q_nope, w_uk_t, ref_q_pe, q_scale)
    out = rocm_aiter_ops.fused_bf16_bmm_rope_cat_quant_pad_cache_mla(
        q_nope,
        w_uk_t,
        q_pe,
        q_scale,
        kv_c,
        k_pe,
        kv_cache.view(current_platform.fp8_dtype()),
        slot_mapping,
        k_scale_t,
        positions,
        cos_sin_cache,
        is_neox,
        padded_heads,
    )

    _assert_fused_decode_query_close(out, ref)
    # The roped q_pe and the cache are pure data movement: bit-exact.
    assert torch.equal(
        out[..., kv_lora_rank:].view(torch.uint8),
        ref[..., kv_lora_rank:].view(torch.uint8),
    )
    assert torch.equal(kv_cache, ref_cache)


def _deferrable_mla_layer(num_padded_heads: int | None) -> MLAAttention:
    """An MLAAttention with only the state defer_rope_kv_cache_update and
    _take_deferred_rope_kv_cache read, with the AITER rope + KV-cache decode
    query enabled and an impl that pads the query to num_padded_heads."""
    layer = MLAAttention.__new__(MLAAttention)
    torch.nn.Module.__init__(layer)
    layer.layer_name = "model.layers.0.self_attn.attn"
    layer.qk_rope_head_dim = 64
    layer.is_aiter_fused_rope_kv_cache_decode_query_enabled = True
    layer.kv_b_proj = torch.nn.Module()
    layer.impl = SimpleNamespace(
        decode_query_padded_num_heads=lambda attn_metadata: num_padded_heads
    )
    return layer


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "mode, change, deferred",
    [
        (CUDAGraphMode.NONE, None, True),
        (CUDAGraphMode.FULL, None, True),
        (CUDAGraphMode.PIECEWISE, None, False),
        (CUDAGraphMode.NONE, "ubatch", False),
        (CUDAGraphMode.NONE, "prefill", False),
        (CUDAGraphMode.NONE, "fp32_cos_sin_cache", False),
        (CUDAGraphMode.NONE, "unpadded_query", False),
        (CUDAGraphMode.NONE, "kv_b_proj_lora", False),
        (CUDAGraphMode.NONE, "disabled", False),
    ],
)
def test_defer_rope_kv_cache_update_hands_off_only_what_forward_impl_takes(
    mode, change, deferred
):
    """fused_rope_unified_mla_kv_cache_update skips concat_and_cache_mla_rope_fused
    exactly when defer_rope_kv_cache_update returns True. A True must leave a
    record in the forward context that forward_impl takes once, and every step
    the fused AITER decode query cannot serve must return False with no record."""
    layer = _deferrable_mla_layer(None if change == "unpadded_query" else 16)
    if change == "kv_b_proj_lora":
        layer.kv_b_proj.apply_mla_absorbed_kv_b_lora = lambda *args, **kwargs: None
    if change == "disabled":
        layer.is_aiter_fused_rope_kv_cache_decode_query_enabled = False
    attn_metadata = SimpleNamespace(
        num_prefills=1 if change == "prefill" else 0,
        num_decode_tokens=3 if change == "prefill" else 4,
        num_actual_tokens=4,
    )
    cos_sin_dtype = torch.float32 if change == "fp32_cos_sin_cache" else torch.bfloat16
    cos_sin_cache = torch.zeros(8, 64, dtype=cos_sin_dtype)
    positions = torch.zeros(4, dtype=torch.long)
    slot_mapping = torch.zeros(4, dtype=torch.long)
    forward_context = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        cudagraph_runtime_mode=mode,
        ubatch_slices=[] if change == "ubatch" else None,
    )

    with override_forward_context(forward_context):
        assert (
            layer.defer_rope_kv_cache_update(
                attn_metadata,
                positions,
                cos_sin_cache,
                False,
                slot_mapping,
                torch.ones(1, dtype=torch.float32),
            )
            is deferred
        )
        record = layer._take_deferred_rope_kv_cache()
        assert (record is not None) is deferred
        if record is not None:
            assert record.positions is positions
            assert record.slot_mapping is slot_mapping
            assert record.num_padded_heads == 16
        assert layer._take_deferred_rope_kv_cache() is None


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "num_heads, padded_num_heads, variant, expected",
    [
        (8, 0, None, 16),
        (8, 16, None, 16),
        (8, 32, None, 32),
        (32, 48, None, None),
        (8, 16, "dcp_segmented", None),
        (8, 16, "gluon_decode", None),
    ],
)
def test_aiter_decode_query_padded_num_heads_matches_forward_mqa(
    num_heads, padded_num_heads, variant, expected
):
    """The fused decode query is built with this head count, so it must be the
    count AiterMLAImpl._forward_mqa pads to (decode.padded_num_heads, else the
    next multiple of 16), or None when _forward_mqa reads the unpadded query or
    tiles heads instead of repeating them."""
    rocm_aiter_mla = pytest.importorskip(
        "vllm.v1.attention.backends.mla.rocm_aiter_mla"
    )
    impl = object.__new__(rocm_aiter_mla.AiterMLAImpl)
    impl.num_heads = num_heads
    impl.dcp_world_size = 1
    route = rocm_aiter_mla._DCPDecodeRoute
    decode = SimpleNamespace(
        use_gluon_decode=variant == "gluon_decode",
        use_gluon_verify=False,
        dcp_route=route.SEGMENTED if variant == "dcp_segmented" else route.PLAIN,
        padded_num_heads=padded_num_heads,
    )

    assert impl.decode_query_padded_num_heads(SimpleNamespace(decode=decode)) == (
        expected
    )


# Validate parameter combinations during collection, before GPU fixtures run.
PREFILL_BACKENDS_TO_TEST: list[MLAPrefillBackendEnum] = []
if current_platform.is_cuda():
    PREFILL_BACKENDS_TO_TEST.extend(
        [
            MLAPrefillBackendEnum.FLASH_ATTN,
            MLAPrefillBackendEnum.FLASHINFER,
            MLAPrefillBackendEnum.TRTLLM_RAGGED,
            MLAPrefillBackendEnum.TOKENSPEED_MLA,
        ]
    )
elif current_platform.is_rocm():
    PREFILL_BACKENDS_TO_TEST.extend(
        [
            MLAPrefillBackendEnum.ROCM_AITER_FA,
            MLAPrefillBackendEnum.ROCM_AITER_FLYDSL_FP8,
        ]
    )
elif current_platform.is_xpu():
    PREFILL_BACKENDS_TO_TEST.append(MLAPrefillBackendEnum.FLASH_ATTN)

MLA_DIMENSIONS_TO_TEST = [
    ("deepseek", 128, 128),
    ("glm", 192, 256),
]


def _prefill_backend_dimension_params():
    device_capability = current_platform.get_device_capability()
    params = []
    for prefill_backend in PREFILL_BACKENDS_TO_TEST:
        for dimensions_id, qk_nope_head_dim, v_head_dim in MLA_DIMENSIONS_TO_TEST:
            try:
                invalid_reasons = prefill_backend.get_class().validate_configuration(
                    device_capability,
                    MLAPrefillSelectorConfig(
                        dtype=torch.bfloat16,
                        mla_dimensions=MLADimensions(
                            qk_nope_head_dim=qk_nope_head_dim,
                            qk_rope_head_dim=64,
                            v_head_dim=v_head_dim,
                        ),
                    ),
                )
            except ImportError:
                invalid_reasons = ["ImportError"]

            marks = []
            if invalid_reasons:
                marks.append(
                    pytest.mark.skip(
                        reason=(
                            f"Prefill backend {prefill_backend.name} unavailable: "
                            f"{invalid_reasons}"
                        )
                    )
                )
            params.append(
                pytest.param(
                    prefill_backend,
                    qk_nope_head_dim,
                    v_head_dim,
                    id=f"{dimensions_id}-{prefill_backend}",
                    marks=marks,
                )
            )
    return params


SPEC_DECODE_BACKENDS = []
for backend in BACKENDS_TO_TEST:
    builder_cls, _ = try_get_attention_backend(backend)
    query_len_support = getattr(
        builder_cls, "query_len_support", QueryLenSupport.SINGLE_ONLY
    )
    if query_len_support != QueryLenSupport.SINGLE_ONLY:
        SPEC_DECODE_BACKENDS.append(backend)

# Backends whose decode pipeline replays device-trimmed verify batches.
ADAPTIVE_VARLEN_BACKENDS = [
    b for b in BACKENDS_TO_TEST if b == AttentionBackendEnum.ROCM_AITER_MLA
]

BACKEND_BLOCK_SIZES = {}
for backend in BACKENDS_TO_TEST:
    supported_sizes = backend.get_class().get_supported_kernel_block_sizes()
    if supported_sizes:
        default_size = supported_sizes[0]
        block_size = (
            default_size if isinstance(default_size, int) else default_size.base
        )
    else:
        block_size = 16
    BACKEND_BLOCK_SIZES[backend] = block_size

torch.manual_seed(42)


@pytest.fixture(autouse=True)
def _reseed_each_test():
    # Inputs must not depend on which tests ran earlier in the process: CI
    # shards this file, so the preceding tests differ per shard.
    set_random_seed(42)


def _convert_dtype_to_torch(dtype):
    """Convert ModelDType to torch.dtype."""
    if isinstance(dtype, str):
        if dtype == "auto":
            return torch.float16  # Default dtype for testing
        elif dtype in STR_DTYPE_TO_TORCH_DTYPE:
            return STR_DTYPE_TO_TORCH_DTYPE[dtype]
        else:
            raise ValueError(f"Unknown dtype: {dtype}")
    elif isinstance(dtype, torch.dtype):
        return dtype
    else:
        raise ValueError(f"Unknown dtype: {dtype}")


# Define common batch configurations
BATCH_SPECS = {
    "small_decode": BatchSpec(seq_lens=[32, 40], query_lens=[1, 1]),
    "small_prefill": BatchSpec(seq_lens=[32, 40], query_lens=[8, 8]),
    "mixed_small": BatchSpec(seq_lens=[32, 40, 48, 56], query_lens=[1, 1, 5, 5]),
    "medium_decode": BatchSpec(
        seq_lens=[128, 256, 512, 1024, 128, 256, 512, 1024],
        query_lens=[1, 1, 1, 1, 1, 1, 1, 1],
    ),
    "medium_prefill": BatchSpec(
        seq_lens=[256, 512, 1024, 2048], query_lens=[16, 16, 16, 16]
    ),
    "mixed_medium": BatchSpec(
        seq_lens=[512, 1024, 2048, 512, 1024, 2048], query_lens=[1, 1, 1, 7, 7, 7]
    ),
    "large_decode": BatchSpec(seq_lens=[2048] * 32, query_lens=[1] * 32),
    "large_prefill": BatchSpec(seq_lens=[4096] * 8, query_lens=[32] * 8),
    "single_decode": BatchSpec(seq_lens=[1024], query_lens=[1]),
    "single_prefill": BatchSpec(seq_lens=[1024], query_lens=[64]),
    "spec_decode_small": BatchSpec(
        seq_lens=[128, 256, 512, 1024], query_lens=[4, 4, 4, 4]
    ),
    # Adaptive verification: verify requests trimmed to 1..k+1 tokens on device.
    "spec_decode_ragged_small": BatchSpec(
        seq_lens=[128, 256, 512, 1024], query_lens=[8, 3, 1, 5]
    ),
    "spec_decode_medium": BatchSpec(
        seq_lens=[512, 1024, 2048, 512, 1024, 2048], query_lens=[8, 8, 8, 8, 8, 8]
    ),
    "chunked_context_prefill": BatchSpec(
        seq_lens=[1568, 520, 8, 80, 96, 8],
        query_lens=[32, 8, 8, 16, 16, 8],
    ),
    # No request has context, so ROCM_AITER_MLA would take its ASM FP8 prefill
    # unless the FlyDSL FP8 prefill backend is selected.
    "context_free_prefill": BatchSpec(
        seq_lens=[128, 300, 17], query_lens=[128, 300, 17]
    ),
}


def create_and_prepopulate_kv_cache(
    kv_c_contexts: list[torch.Tensor],
    k_pe_contexts: list[torch.Tensor],
    block_size: int,
    head_size: int,
    dtype: torch.dtype,
    device: torch.device,
    num_blocks: int,
    common_attn_metadata: CommonAttentionMetadata,
    randomize_blocks: bool = True,
    kv_cache_dtype: str | None = None,
    scale: float | torch.Tensor = 1.0,
) -> torch.Tensor:
    """Create and prepopulate an MLA KV cache with context data.

    Args:
        kv_c_contexts: List of latent KV context tensors for each sequence
        k_pe_contexts: List of key positional embedding context tensors
                       for each sequence
        block_size: Size of each block
        head_size: Size of each head (latent dimension)
        dtype: Data type for the cache
        device: Device to create the cache on
        num_blocks: Total number of blocks in the cache
        common_attn_metadata: Common attention metadata
        randomize_blocks: Whether to randomly permute blocks
                          or use sequential order
        kv_cache_dtype: Optional kv cache dtype string. For fp8 cache dtype,
                        the cache is populated via concat_and_cache_mla.
        scale: Scaling factor forwarded to concat_and_cache_mla when the
               fp8 cache layout is requested.

    Returns:
        MLA KV cache tensor

    """
    batch_size = len(kv_c_contexts)
    seq_lens = common_attn_metadata.seq_lens.cpu()
    query_lens = (
        common_attn_metadata.query_start_loc_cpu[1:]
        - common_attn_metadata.query_start_loc_cpu[:-1]
    )
    context_lens = seq_lens - query_lens
    block_table = common_attn_metadata.block_table_tensor
    slot_mapping = common_attn_metadata.slot_mapping

    use_nvfp4_ds_mla = kv_cache_dtype == "nvfp4_ds_mla"
    fp8_attention = (
        bool(kv_cache_dtype and kv_cache_dtype.startswith("fp8")) or use_nvfp4_ds_mla
    )
    use_fp8_ds_mla = kv_cache_dtype == "fp8_ds_mla"

    if fp8_attention:
        if use_fp8_ds_mla:
            kv_lora_rank = kv_c_contexts[0].shape[-1]
            # 4 * 4: 4 float32 scale values for 128-element tiles
            # 2 * 64: 16-bit RoPE values (zero-filled for NoPE models)
            kv_entry_size = kv_lora_rank + 4 * 4 + 2 * 64
        elif use_nvfp4_ds_mla:
            kv_lora_rank = kv_c_contexts[0].shape[-1]
            rope_dim = k_pe_contexts[0].shape[-1]
            # e2m1-packed NoPE + unscaled e4m3 rope + per-16 e4m3 NoPE SFs,
            # padded to 16B
            kv_entry_size = (
                cdiv(kv_lora_rank // 2 + rope_dim + kv_lora_rank // 16, 16) * 16
            )
        else:
            kv_entry_size = head_size

        kv_cache = torch.zeros(
            num_blocks, 1, block_size, kv_entry_size, dtype=torch.uint8, device=device
        )
        scale_tensor = (
            scale
            if isinstance(scale, torch.Tensor)
            else torch.tensor(scale, dtype=torch.float32, device=device)
        )
        scale_tensor = scale_tensor.to(device=device, dtype=torch.float32)
    else:
        # Create MLA KV cache: (num_blocks, num_heads=1, block_size, head_size)
        kv_cache = torch.zeros(
            num_blocks, 1, block_size, head_size, dtype=dtype, device=device
        )
        kv_cache_flat = kv_cache.view(-1, head_size)

    # Populate the cache with the context tokens
    # Start from block_id=1 since block_id=0 is considered the null block
    start_block_idx = 1
    for i in range(batch_size):
        kv_c_context, k_pe_context = kv_c_contexts[i], k_pe_contexts[i]
        context_len = kv_c_context.shape[0]
        if context_len == 0:
            start_block_idx += cdiv(int(seq_lens[i]), block_size)
            continue

        start = start_block_idx * block_size

        if fp8_attention:
            slots = torch.arange(context_len, device=device, dtype=torch.long) + start
            ops.concat_and_cache_mla(
                kv_c_context,
                k_pe_context.squeeze(1),
                kv_cache.squeeze(1),
                slots,
                kv_cache_dtype=kv_cache_dtype,
                scale=scale_tensor,
            )
        else:
            kv_context = torch.cat([kv_c_context, k_pe_context.squeeze(1)], dim=-1)
            end = start + kv_context.shape[0]
            kv_cache_flat[start:end, ...] = kv_context

        # Stay block aligned and allocate enough blocks for the new tokens
        start_block_idx += cdiv(int(seq_lens[i]), block_size)

    blocks_end = start_block_idx

    # Permute the context blocks (excluding block 0 which is null)
    if randomize_blocks:
        perm = (
            torch.randperm(blocks_end - 1) + 1
        )  # Random permutation starting from block 1
    else:
        perm = torch.arange(1, blocks_end)  # Sequential order starting from block 1

    inv_perm = torch.zeros(blocks_end, dtype=torch.long, device=device)
    inv_perm[1:] = torch.argsort(perm) + 1  # Add 1 to account for starting from block 1
    kv_cache[1:blocks_end, ...] = kv_cache[perm, ...]

    # Construct the right block table
    # Start from block_id=1 since block_id=0 is considered the null block
    start_block_idx = 1
    for i in range(batch_size):
        num_blocks_for_seq = cdiv(int(seq_lens[i]), block_size)
        start = start_block_idx
        end = start + num_blocks_for_seq
        block_table[i, :num_blocks_for_seq] = inv_perm[start:end]
        block_table[i, num_blocks_for_seq:] = 0
        start_block_idx += num_blocks_for_seq

        # Create a realistic slot mapping that corresponds to the block table
    for i in range(batch_size):
        token_offsets = torch.arange(int(query_lens[i])) + int(context_lens[i])
        block_indices = token_offsets // block_size
        token_inter_block_offsets = token_offsets % block_size
        start = common_attn_metadata.query_start_loc_cpu[i]
        end = common_attn_metadata.query_start_loc_cpu[i + 1]
        slot_mapping[start:end] = block_table[
            i, block_indices
        ] * block_size + token_inter_block_offsets.to(device)

    return kv_cache


class MockSparseMLAAttentionLayer:
    """A mock sparse MLA attention layer for testing.

    Sparse MLA implementations only support forward_mqa (decode-style attention)
    for all tokens, so this class only implements that path.

    Unlike regular MLA impls, sparse MLA impls don't have W_UK_T and W_UV
    attributes. These transformations are done by the layer (MLAAttention),
    not the impl. This mock layer accepts these weight matrices directly.
    """

    def __init__(
        self,
        impl,
        num_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        kv_lora_rank: int,
        device: torch.device,
        W_UK: torch.Tensor,
        W_UV: torch.Tensor,
        q_scale: float,
        k_scale: float,
    ):
        self.impl = impl
        self.num_heads = num_heads
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.q_lora_rank = None
        self.kv_lora_rank = kv_lora_rank

        # Compute weight matrices in the format expected by forward_impl
        # W_UK shape: (L, N, P) -> W_UK_T shape: (N, P, L)
        self.W_UK_T = W_UK.permute(1, 2, 0)
        # W_UV shape: (L, N, V) -> (N, L, V)
        self.W_UV = W_UV.transpose(0, 1)

        # Scale attributes needed by attention backends
        self._q_scale = torch.tensor(q_scale, device=device)
        self._k_scale = torch.tensor(k_scale, device=device)
        self._v_scale = torch.tensor(float("nan"), device=device)
        self._prob_scale = torch.tensor(1.0, device=device)
        self._q_scale_float = q_scale
        self._k_scale_float = k_scale
        self._v_scale_float = float("nan")

        self._decode_concat_quant_fp8_op = _DecodeConcatQuantFP8(
            static=True,
            group_shape=GroupShape.PER_TENSOR,
            compile_native=True,
        )

    def forward_impl(
        self,
        q: torch.Tensor,
        kv_c: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        """Forward for sparse MLA - uses forward_mqa for all tokens."""
        kv_cache_dtype = getattr(self.impl, "kv_cache_dtype", "auto")
        fp8_attention = is_quantized_kv_cache(kv_cache_dtype)

        # Impls see the bind-time-squeezed [B, N, C] cache; mirror bind_kv_cache.
        if kv_cache.ndim == 4:
            kv_cache = kv_cache.squeeze(1)

        # Write to KV cache
        if kv_cache.numel() > 0:
            ops.concat_and_cache_mla(
                kv_c,
                k_pe.squeeze(1),
                kv_cache,
                attn_metadata.slot_mapping.flatten(),
                kv_cache_dtype=kv_cache_dtype,
                scale=self._k_scale,
            )

        if fp8_attention and kv_cache_dtype not in ("fp8_ds_mla", "nvfp4_ds_mla"):
            kv_cache = kv_cache.view(current_platform.fp8_dtype())

        num_tokens = q.shape[0]

        # Sparse MLA uses forward_mqa for all tokens
        # Split q into nope and pe parts
        mqa_q_nope, mqa_q_pe = q.split(
            [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )

        # Convert from (B, N, P) to (N, B, P)
        mqa_q_nope = mqa_q_nope.transpose(0, 1)

        # Multiply (N, B, P) x (N, P, L) -> (N, B, L)
        mqa_ql_nope = torch.bmm(mqa_q_nope, self.W_UK_T)

        # Convert from (N, B, L) to (B, N, L)
        mqa_ql_nope = mqa_ql_nope.transpose(0, 1)

        if fp8_attention and self.impl.supports_quant_query_input:
            assert mqa_ql_nope.shape[0] == mqa_q_pe.shape[0]
            assert mqa_ql_nope.shape[1] == mqa_q_pe.shape[1]
            mqa_q = self._decode_concat_quant_fp8_op(
                mqa_ql_nope, mqa_q_pe, self._q_scale
            )
        else:
            mqa_q = (mqa_ql_nope, mqa_q_pe)

        attn_out, _ = self.impl.forward_mqa(mqa_q, kv_cache, attn_metadata, self)

        # v_up projection: multiply by W_UV
        # attn_out shape: (B, N, L) where L = kv_lora_rank
        # W_UV shape: (N, L, V)
        # output shape: (B, N, V) -> flatten to (B, N*V)
        decode_output = torch.bmm(attn_out.transpose(0, 1), self.W_UV).transpose(0, 1)
        output[:num_tokens] = decode_output.reshape(
            num_tokens, self.num_heads * self.v_head_dim
        )

        return output


class MockMLAAttentionLayer(MLAAttention):
    """A mock MLA attention layer for testing.

    This replicates the forward_impl logic from MLAAttention to allow
    testing MLA backends without the full layer infrastructure.

    Subclasses MLAAttention so that backends that filter
    `static_forward_context` by `isinstance(layer, MLAAttention)` (e.g.
    FlashInfer prefill, which reads sm_scale through that filter) see the
    mock as a real MLA layer. MLAAttention.__init__ is intentionally
    skipped — it would create its own impl/prefill_backend and self-register
    in static_forward_context, which fights what the test sets up below.
    """

    # AttentionLayerBase declares ``impl`` as the dense AttentionImpl; an MLA
    # layer holds an MLAAttentionImpl (vLLM's own MLAAttention.__init__ ignores
    # the same mismatch).
    impl: MLAAttentionImpl

    def __init__(
        self,
        impl: MLAAttentionImpl,
        kv_cache_dtype: str,
        num_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        kv_lora_rank: int,
        device: torch.device,
        kv_b_proj,
        q_scale: float,
        k_scale: float,
    ):
        torch.nn.Module.__init__(self)
        self.impl = impl
        self.kv_cache_dtype = kv_cache_dtype
        self.num_heads = num_heads
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.q_lora_rank = None
        self.kv_lora_rank = kv_lora_rank
        self.sliding_window = None

        # Compute weight matrices from kv_b_proj (like MLAAttention does)
        # This replicates MLAAttention.process_weights_after_loading logic
        kv_b_proj_weight = kv_b_proj.weight.T
        kv_b_proj_weight = kv_b_proj_weight.view(
            kv_lora_rank,
            num_heads,
            qk_nope_head_dim + v_head_dim,
        )
        W_UK, W_UV = kv_b_proj_weight.split([qk_nope_head_dim, v_head_dim], dim=-1)
        # Convert from (L, N, V) to (N, L, V)
        self.W_UV = W_UV.transpose(0, 1)
        # Convert from (L, N, P) to (N, P, L)
        self.W_UK_T = W_UK.permute(1, 2, 0)

        # Scale attributes needed by attention backends
        self._q_scale = torch.tensor(q_scale, device=device)
        self._k_scale = torch.tensor(k_scale, device=device)
        self._v_scale = torch.tensor(float("nan"), device=device)
        self._prob_scale = torch.tensor(1.0, device=device)
        self._q_scale_float = q_scale
        self._k_scale_float = k_scale
        self._v_scale_float = float("nan")

        self._decode_concat_quant_fp8_op = _DecodeConcatQuantFP8(
            static=True,
            group_shape=GroupShape.PER_TENSOR,
            compile_native=True,
        )

    def get_attn_backend(self):
        raise NotImplementedError

    def get_kv_cache_config(self, vllm_config):
        raise NotImplementedError

    # test replica takes only the arguments the test passes
    def forward_impl(  # type: ignore[override]
        self,
        q: torch.Tensor,
        kv_c: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        """Replicates MLAAttention.forward_impl logic for testing."""
        # Impls see the bind-time-squeezed [B, N, C] cache; mirror bind_kv_cache.
        if kv_cache.ndim == 4:
            kv_cache = kv_cache.squeeze(1)

        # Write to KV cache
        kv_cache_dtype = getattr(self.impl, "kv_cache_dtype", "auto")
        fp8_attention = kv_cache_dtype.startswith("fp8")
        if kv_cache.numel() > 0:
            ops.concat_and_cache_mla(
                kv_c,
                k_pe.squeeze(1),
                kv_cache,
                attn_metadata.slot_mapping.flatten(),
                kv_cache_dtype=kv_cache_dtype,
                scale=self._k_scale,
            )

        if fp8_attention and kv_cache_dtype != "fp8_ds_mla":
            kv_cache = kv_cache.view(current_platform.fp8_dtype())

        # Determine decode vs prefill split
        num_decode_tokens = attn_metadata.num_decode_tokens or 0
        has_decode = (attn_metadata.num_decodes or 0) > 0
        has_prefill = (attn_metadata.num_prefills or 0) > 0

        # Run prefill with forward_mha
        if has_prefill:
            prefill_q = q[num_decode_tokens:]
            prefill_k_pe = k_pe[num_decode_tokens:]
            prefill_k_c = kv_c[num_decode_tokens:]
            self.impl.forward_mha(
                prefill_q,
                prefill_k_c,
                prefill_k_pe,
                kv_cache,
                attn_metadata,
                self._k_scale,
                output=output[num_decode_tokens:],
            )

        # Run decode with forward_mqa
        if has_decode:
            decode_q = q[:num_decode_tokens]

            # Split q into nope and pe parts
            mqa_q_nope, mqa_q_pe = decode_q.split(
                [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
            )

            # Convert from (B, N, P) to (N, B, P)
            mqa_q_nope = mqa_q_nope.transpose(0, 1)

            # Multiply (N, B, P) x (N, P, L) -> (N, B, L)
            mqa_ql_nope = torch.bmm(mqa_q_nope, self.W_UK_T)

            # Convert from (N, B, L) to (B, N, L)
            mqa_ql_nope = mqa_ql_nope.transpose(0, 1)

            if fp8_attention and self.impl.supports_quant_query_input:
                assert mqa_ql_nope.shape[0] == mqa_q_pe.shape[0]
                assert mqa_ql_nope.shape[1] == mqa_q_pe.shape[1]
                mqa_q = self._decode_concat_quant_fp8_op(
                    mqa_ql_nope, mqa_q_pe, self._q_scale
                )
            else:
                mqa_q = (mqa_ql_nope, mqa_q_pe)
            if self.impl.dcp_world_size > 1:
                if isinstance(mqa_q, tuple):
                    mqa_q = torch.cat(mqa_q, dim=-1)
                mqa_q = mla_attention_module.get_dcp_group().all_gather(mqa_q, dim=1)

            attn_out, _ = self.impl.forward_mqa(mqa_q, kv_cache, attn_metadata, self)

            # v_up projection: multiply by W_UV
            # attn_out shape: (B, N, L) where L = kv_lora_rank
            # W_UV shape: (N, L, V)
            # output shape: (B, N, V) -> flatten to (B, N*V)
            decode_output = torch.bmm(attn_out.transpose(0, 1), self.W_UV).transpose(
                0, 1
            )
            output[:num_decode_tokens] = decode_output.reshape(
                num_decode_tokens, self.num_heads * self.v_head_dim
            )

        return output


def test_mock_mla_dcp_fp8_decode_gathers_quantized_query(
    monkeypatch, default_vllm_config
):
    if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
        pytest.skip("FP8 decode query quantization path requires a GPU device.")

    device = torch.device(f"{DEVICE_TYPE}:0")
    num_tokens = 2
    num_heads = 2
    qk_nope_head_dim = 4
    qk_rope_head_dim = 2
    v_head_dim = 3
    kv_lora_rank = 5

    class _DummyKVProj:
        def __init__(self):
            # Shape expected by MockMLAAttentionLayer.__init__
            self.weight = torch.randn(
                num_heads * (qk_nope_head_dim + v_head_dim),
                kv_lora_rank,
                device=device,
                dtype=torch.float32,
            )

    class _FakeImpl:
        def __init__(self):
            self.kv_cache_dtype = "fp8"
            self.supports_quant_query_input = True
            self.dcp_world_size = 2
            self.forward_q = None

        def forward_mha(self, *args, **kwargs):
            return None

        def forward_mqa(self, q, kv_cache, attn_metadata, layer):
            self.forward_q = q
            assert isinstance(q, torch.Tensor)
            bsz, _, _ = q.shape
            return (
                torch.zeros(
                    bsz,
                    num_heads,
                    kv_lora_rank,
                    device=q.device,
                    dtype=torch.float32,
                ),
                None,
            )

    class _FakeDCPGroup:
        def __init__(self):
            self.calls = 0
            self.input_dtype = None
            self.input_shape = None

        def all_gather(self, x, dim=1):
            self.calls += 1
            self.input_dtype = x.dtype
            self.input_shape = tuple(x.shape)
            return torch.cat([x, x], dim=dim)

    fake_group = _FakeDCPGroup()
    monkeypatch.setattr(mla_attention_module, "get_dcp_group", lambda: fake_group)

    impl = _FakeImpl()
    with set_current_vllm_config(default_vllm_config):
        layer = MockMLAAttentionLayer(
            impl=impl,
            kv_cache_dtype=impl.kv_cache_dtype,
            num_heads=num_heads,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            kv_lora_rank=kv_lora_rank,
            device=device,
            kv_b_proj=_DummyKVProj(),
            q_scale=1.0,
            k_scale=1.0,
        )

    q = torch.randn(
        num_tokens,
        num_heads,
        qk_nope_head_dim + qk_rope_head_dim,
        device=device,
        dtype=torch.float32,
    )
    kv_c = torch.randn(num_tokens, kv_lora_rank, device=device, dtype=torch.float32)
    k_pe = torch.randn(
        num_tokens, 1, qk_rope_head_dim, device=device, dtype=torch.float32
    )
    kv_cache = torch.empty(0, device=device, dtype=torch.float32)
    output = torch.empty(
        num_tokens, num_heads * v_head_dim, device=device, dtype=torch.float32
    )

    class _AttnMeta:
        num_decode_tokens = num_tokens
        num_decodes = 1
        num_prefills = 0
        slot_mapping = torch.empty(0, dtype=torch.long, device=device)

    layer.forward_impl(q, kv_c, k_pe, kv_cache, _AttnMeta(), output)

    assert fake_group.calls == 1
    assert fake_group.input_dtype == current_platform.fp8_dtype()
    assert fake_group.input_shape == (
        num_tokens,
        num_heads,
        kv_lora_rank + qk_rope_head_dim,
    )
    assert isinstance(impl.forward_q, torch.Tensor)
    assert tuple(impl.forward_q.shape) == (
        num_tokens,
        num_heads * impl.dcp_world_size,
        kv_lora_rank + qk_rope_head_dim,
    )


def test_tokenspeed_mla_noncausal_capability():
    builder = tokenspeed_mla_module.TokenspeedMLAMetadataBuilder
    assert builder.supports_non_causal_multi_token_decode
    assert builder.supports_non_causal_multi_token_dcp
    assert tokenspeed_mla_module.TokenspeedMLABackend.supports_non_causal()


def test_flashinfer_mla_dspark_dcp_supports_target_and_draft(monkeypatch):
    flashinfer_mla_module = pytest.importorskip(
        "vllm.v1.attention.backends.mla.flashinfer_mla"
    )
    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(method="dspark"),
        parallel_config=SimpleNamespace(decode_context_parallel_size=2),
        model_config=None,
    )
    monkeypatch.setattr(
        flashinfer_mla_module,
        "get_current_vllm_config",
        lambda: vllm_config,
    )

    backend = flashinfer_mla_module.FlashInferMLABackend
    builder = flashinfer_mla_module.FlashInferMLAMetadataBuilder
    reason = backend.supports_combination(
        head_size=576,
        dtype=torch.bfloat16,
        kv_cache_dtype="fp8",
        block_size=64,
        use_mla=True,
        has_sink=False,
        use_sparse=False,
        use_mm_prefix=False,
        device_capability=SimpleNamespace(),
    )

    assert reason is None
    assert backend.supports_non_causal()
    assert builder.supports_non_causal_multi_token_decode
    assert backend.supports_non_causal_dcp()


@pytest.mark.parametrize(
    ("causal", "tokens_per_decode", "dcp_world_size", "dcp_rank"),
    [
        pytest.param(True, 1, 2, 1, id="causal-dcp"),
        pytest.param(False, 3, 1, 0, id="noncausal-multi-token"),
    ],
)
@pytest.mark.parametrize("cp_interleave_size", [1, 16, 896])
@pytest.mark.parametrize("min_split_kv", [1, 8])
def test_tokenspeed_mla_decode_contract(
    monkeypatch,
    causal,
    tokens_per_decode,
    dcp_world_size,
    dcp_rank,
    cp_interleave_size,
    min_split_kv,
):
    decode_call = None
    num_decodes = 2
    num_decode_tokens = num_decodes * tokens_per_decode
    num_heads = 128
    kv_lora_rank = 512
    qk_rope_head_dim = 64
    head_size = kv_lora_rank + qk_rope_head_dim
    block_size = 64
    num_blocks = 4
    max_seq_len = 24

    def fake_decode(**kwargs):
        nonlocal decode_call
        decode_call = kwargs
        q = kwargs["query"]
        out = torch.empty(
            q.shape[0],
            q.shape[1],
            q.shape[2],
            kv_lora_rank,
            dtype=torch.bfloat16,
        )
        lse = torch.empty(q.shape[0], q.shape[1], q.shape[2], dtype=torch.float32)
        return out, lse

    monkeypatch.setitem(
        sys.modules,
        "tokenspeed_mla",
        SimpleNamespace(tokenspeed_mla_decode=fake_decode),
    )

    impl = object.__new__(tokenspeed_mla_module.TokenspeedMLAImpl)
    impl.dcp_world_size = dcp_world_size
    impl.dcp_rank = dcp_rank
    impl._parallel_config = SimpleNamespace(cp_kv_cache_interleave_size=1)
    impl.need_to_return_lse_for_decode = True
    impl.kv_lora_rank = kv_lora_rank
    impl.qk_rope_head_dim = qk_rope_head_dim
    impl.num_heads = num_heads
    impl.scale = 1.0
    impl.softmax_scale = 1.0
    impl.output_scale = 1.0
    impl._min_split_kv = min_split_kv
    impl._max_decode_tokens = num_decode_tokens
    workspace = torch.empty(1, dtype=torch.int8)
    monkeypatch.setattr(
        tokenspeed_mla_module, "_get_workspace", lambda *args: workspace
    )

    metadata = SimpleNamespace(
        num_decodes=num_decodes,
        num_decode_tokens=num_decode_tokens,
        max_seq_len=max_seq_len,
        causal=causal,
        decode=SimpleNamespace(
            block_table=torch.empty((num_decodes, 1), dtype=torch.int32),
            seq_lens=torch.tensor([16, max_seq_len], dtype=torch.int32),
            dcp_tot_seq_lens=torch.tensor([16, max_seq_len], dtype=torch.int32),
        ),
    )
    q = torch.empty(num_decode_tokens, num_heads, head_size, dtype=torch.float8_e4m3fn)
    kv_cache = torch.empty(
        num_blocks,
        block_size,
        head_size,
        dtype=torch.float8_e4m3fn,
    )

    # NIXL may resolve the interleave size after the implementation is created.
    impl._parallel_config.cp_kv_cache_interleave_size = cp_interleave_size
    out, lse = impl.forward_mqa(
        q,
        kv_cache,
        metadata,
        SimpleNamespace(_q_scale_float=2.0, _k_scale_float=3.0),
    )

    assert out.shape == (num_decode_tokens, num_heads, kv_lora_rank)
    assert lse is not None
    assert lse.shape == (num_decode_tokens, num_heads)

    assert decode_call is not None
    assert decode_call["workspace_buffer"] is workspace
    assert decode_call["min_split_kv"] == min_split_kv
    assert decode_call["query"].shape == (
        num_decodes,
        tokens_per_decode,
        num_heads,
        head_size,
    )
    torch.testing.assert_close(decode_call["seq_lens"], metadata.decode.seq_lens)
    torch.testing.assert_close(decode_call["block_tables"], metadata.decode.block_table)
    if dcp_world_size > 1:
        torch.testing.assert_close(
            decode_call["causal_seqs"], metadata.decode.dcp_tot_seq_lens
        )
    else:
        assert decode_call["causal_seqs"] is None
    assert decode_call["causal_mask"] is causal
    assert decode_call["return_lse"] is True
    assert decode_call["cp_world"] == dcp_world_size
    assert decode_call["cp_rank"] == dcp_rank
    assert decode_call.get("cp_interleave_size", 1) == cp_interleave_size


@pytest.mark.skipif(
    AttentionBackendEnum.TOKENSPEED_MLA not in BACKENDS_TO_TEST,
    reason="TokenSpeed MLA requires an SM100-family GPU and tokenspeed-mla",
)
@pytest.mark.parametrize(
    ("cp_interleave_size", "seq_len"),
    [
        pytest.param(1, 5, id="token-interleave-empty-local-ranks"),
        pytest.param(1, 8 + 17, id="token-interleave-full-cycle"),
        pytest.param(896, 5, id="block-interleave-empty-local-ranks"),
        pytest.param(896, 8 * 896 + 17, id="block-interleave-full-cycle"),
    ],
)
def test_tokenspeed_mla_dcp_matches_unsharded_decode(
    monkeypatch, cp_interleave_size, seq_len
):
    from tokenspeed_mla import tokenspeed_mla_decode

    from vllm.v1.attention.ops.dcp import (
        _lse_weighted_combine,
        mask_dcp_empty_shards_,
    )
    from vllm.v1.worker.workspace import WorkspaceManager

    torch.manual_seed(7)
    device = torch.device("cuda")
    workspace_manager = WorkspaceManager(device)
    monkeypatch.setattr(
        tokenspeed_mla_module, "current_workspace_manager", lambda: workspace_manager
    )
    dcp_world_size = 8
    kernel_block_size = 64
    num_heads = 128
    kv_lora_rank = 512
    qk_rope_head_dim = 64
    head_size = kv_lora_rank + qk_rope_head_dim

    def make_paged_cache(tokens: torch.Tensor):
        # Empty DCP ranks still have the null block in vLLM's physical cache.
        num_pages = max(1, cdiv(tokens.shape[0], kernel_block_size))
        cache = torch.zeros(
            num_pages,
            kernel_block_size,
            head_size,
            dtype=tokens.dtype,
            device=device,
        )
        cache.view(-1, head_size)[: tokens.shape[0]].copy_(tokens)
        block_table = torch.arange(
            num_pages, dtype=torch.int32, device=device
        ).unsqueeze(0)
        return cache, block_table

    # Four query positions exercise the MTP/DSpark causal-mask path.
    query = (torch.randn(1, 4, num_heads, head_size, device=device) * 0.1).to(
        torch.float8_e4m3fn
    )
    global_tokens = (torch.randn(seq_len, head_size, device=device) * 0.1).to(
        torch.float8_e4m3fn
    )
    workspace = tokenspeed_mla_module._get_workspace(
        device, num_heads, kv_lora_rank, 1, query.shape[1]
    )
    global_cache, global_block_table = make_paged_cache(global_tokens)
    global_seq_len = torch.tensor([seq_len], dtype=torch.int32, device=device)
    reference, _ = tokenspeed_mla_decode(
        query=query,
        kv_cache=global_cache,
        workspace_buffer=workspace,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        block_tables=global_block_table,
        seq_lens=global_seq_len,
        max_seq_len=seq_len,
        softmax_scale=head_size**-0.5,
        return_lse=True,
    )

    positions = torch.arange(seq_len, device=device)
    owners = positions.div(cp_interleave_size, rounding_mode="floor").remainder(
        dcp_world_size
    )
    max_local_seq_len = (
        cdiv(seq_len, dcp_world_size * cp_interleave_size) * cp_interleave_size
    )
    partial_outputs = []
    partial_lses = []
    for dcp_rank in range(dcp_world_size):
        local_tokens = global_tokens[owners == dcp_rank]
        local_cache, local_block_table = make_paged_cache(local_tokens)
        local_seq_len = torch.tensor(
            [local_tokens.shape[0]], dtype=torch.int32, device=device
        )
        impl = object.__new__(tokenspeed_mla_module.TokenspeedMLAImpl)
        impl.dcp_world_size = dcp_world_size
        impl.dcp_rank = dcp_rank
        impl._parallel_config = SimpleNamespace(
            cp_kv_cache_interleave_size=cp_interleave_size
        )
        impl.need_to_return_lse_for_decode = True
        impl.kv_lora_rank = kv_lora_rank
        impl.qk_rope_head_dim = qk_rope_head_dim
        impl.num_heads = num_heads
        impl.scale = head_size**-0.5
        impl.softmax_scale = None
        impl.output_scale = None
        impl._min_split_kv = 1
        impl._max_decode_tokens = query.shape[1]
        metadata = SimpleNamespace(
            num_decodes=1,
            num_decode_tokens=query.shape[1],
            max_seq_len=max_local_seq_len,
            causal=True,
            decode=SimpleNamespace(
                block_table=local_block_table,
                seq_lens=local_seq_len,
                dcp_tot_seq_lens=global_seq_len,
            ),
        )
        output, lse = impl.forward_mqa(
            query.view(-1, num_heads, head_size),
            local_cache,
            metadata,
            SimpleNamespace(_q_scale_float=1.0, _k_scale_float=1.0),
        )
        assert lse is not None
        # Empty-shard normalization belongs to the downstream DCP combine path.
        mask_dcp_empty_shards_(
            lse,
            local_seq_len,
            torch.tensor([0, query.shape[1]], dtype=torch.int32, device=device),
        )
        partial_outputs.append(
            output.view(query.shape[1], num_heads, kv_lora_rank).float()
        )
        partial_lses.append(lse.view(query.shape[1], num_heads).float())

    # TokenSpeed returns base-2 LSE. Merge the per-rank partial attention states
    # the same way MLADCPManager does before comparing to the unsharded result.
    merged = _lse_weighted_combine(
        torch.stack(partial_outputs), torch.stack(partial_lses), is_lse_base_on_e=False
    )
    assert not isinstance(merged, tuple)
    merged = merged.unsqueeze(0)
    # FP8 attention rounds differently when KV is partitioned across DCP ranks.
    torch.testing.assert_close(merged, reference.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("is_fp8_kvcache", [False, True], ids=["bf16", "fp8"])
def test_flashmla_dcp_decode_metadata_uses_gathered_query_heads(
    monkeypatch, is_fp8_kvcache
):
    class _FakeSchedulerMetadata:
        tile_scheduler_metadata = None
        num_splits = None

    base_call: tuple[torch.Tensor, int, int, bool] | None = None
    fp8_call: tuple[torch.Tensor, int, int] | None = None

    def fake_get_mla_metadata(
        seq_lens_device,
        num_q_tokens_per_head_k,
        num_heads_k,
        is_fp8_kvcache=False,
    ):
        nonlocal base_call
        base_call = (
            seq_lens_device,
            num_q_tokens_per_head_k,
            num_heads_k,
            is_fp8_kvcache,
        )
        return _FakeSchedulerMetadata(), None

    def fake_get_mla_metadata_dense_fp8(
        seq_lens_device, num_q_tokens_per_head_k, num_heads_k
    ):
        nonlocal fp8_call
        fp8_call = (
            seq_lens_device,
            num_q_tokens_per_head_k,
            num_heads_k,
        )
        return (
            torch.empty((0, 8), dtype=torch.int32),
            torch.empty((0,), dtype=torch.int32),
        )

    monkeypatch.setattr(flashmla_module, "get_mla_metadata", fake_get_mla_metadata)
    monkeypatch.setattr(
        flashmla_module,
        "get_mla_metadata_dense_fp8",
        fake_get_mla_metadata_dense_fp8,
    )

    builder = object.__new__(flashmla_module.FlashMLAMetadataBuilder)
    builder.num_q_heads = 4
    builder.dcp_world_size = 2
    builder.is_fp8_kvcache = is_fp8_kvcache
    builder.compilation_config = type(
        "_CompilationConfig",
        (),
        {
            "cudagraph_mode": type(
                "_CudaGraphMode",
                (),
                {"has_full_cudagraphs": lambda self: False},
            )()
        },
    )()

    seq_lens = torch.tensor([16, 24], dtype=torch.int32)
    query_start_loc = torch.tensor([0, 1, 2], dtype=torch.int32)

    metadata = builder._build_decode(
        block_table_tensor=torch.empty((2, 1), dtype=torch.int32),
        seq_lens_device=seq_lens,
        max_seq_len=24,
        query_start_loc_cpu=query_start_loc,
        query_start_loc_device=query_start_loc,
        num_decode_tokens=2,
        max_query_len=1,
        dcp_tot_seq_lens_device=None,
    )

    assert base_call is not None
    assert base_call[0] is seq_lens
    assert base_call[1:] == (8, 1, is_fp8_kvcache)
    if is_fp8_kvcache:
        assert metadata.scheduler_metadata.tile_scheduler_metadata is not None
        assert metadata.scheduler_metadata.num_splits is not None
        assert fp8_call is not None
        assert fp8_call[0] is seq_lens
        assert fp8_call[1:] == (8, 1)
    else:
        assert metadata.scheduler_metadata.tile_scheduler_metadata is None
        assert metadata.scheduler_metadata.num_splits is None
        assert fp8_call is None


@pytest.mark.skipif(
    not flash_attn_supports_mla(), reason="FlashAttention MLA is not supported"
)
@pytest.mark.parametrize(
    "cudagraph_mode", [CUDAGraphMode.FULL_AND_PIECEWISE, CUDAGraphMode.PIECEWISE]
)
def test_flash_attn_mla_eager_decode_batch_allocates_no_split_accumulator(
    dist_init, workspace_init, cudagraph_mode
):
    """Decode-path batches beyond the captured CUDA graph sizes run eagerly.
    Left to FA3, their split count sized an fp32 split-KV accumulator for a
    varlen bound that assumes one request holds every query: 2.5 GiB for these
    short prefills over a cached prefix, which OOMed an extensible KV cache."""
    from vllm.model_executor.layers.linear import ColumnParallelLinear
    from vllm.v1.attention.backends.mla.flashattn_mla import (
        FlashAttnMLAImpl,
        FlashAttnMLAMetadataBuilder,
    )

    num_heads, kv_lora_rank, qk_rope_head_dim = 16, 512, 64
    qk_nope_head_dim = v_head_dim = 128
    block_size = 64
    batch_spec = BatchSpec(seq_lens=[688] * 170, query_lens=[48] * 170)
    num_tokens = batch_spec.compute_num_tokens()
    num_blocks = batch_spec.batch_size * cdiv(max(batch_spec.seq_lens), block_size)
    vllm_config = create_vllm_config(
        model_name="deepseek-ai/DeepSeek-V2-Lite",
        max_model_len=2048,
        num_gpu_blocks=num_blocks,
        block_size=block_size,
    )
    vllm_config.compilation_config.cudagraph_mode = cudagraph_mode
    device = torch.device(f"{DEVICE_TYPE}:0")
    dtype = torch.bfloat16
    kv_cache_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=kv_lora_rank + qk_rope_head_dim,
        dtype=dtype,
        cache_dtype_str="auto",
    )
    with set_current_vllm_config(vllm_config):
        kv_b_proj = ColumnParallelLinear(
            kv_lora_rank, num_heads * (qk_nope_head_dim + v_head_dim), bias=False
        ).to(device=device, dtype=dtype)
        layer = MLAAttention(
            num_heads=num_heads,
            scale=(qk_nope_head_dim + qk_rope_head_dim) ** -0.5,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            q_lora_rank=None,
            kv_lora_rank=kv_lora_rank,
            kv_b_proj=kv_b_proj,
            cache_config=vllm_config.cache_config,
            prefix="model.layers.0.self_attn.attn",
            attn_backend=AttentionBackendEnum.FLASH_ATTN_MLA.get_class(),
        )
        builder = FlashAttnMLAMetadataBuilder(
            kv_cache_spec, [layer.layer_name], vllm_config, device
        )
    assert builder.max_cudagraph_size is not None
    assert builder.max_cudagraph_size < num_tokens
    metadata = builder.build(
        common_prefix_len=0,
        common_attn_metadata=create_common_attn_metadata(
            batch_spec, block_size, device, arange_block_indices=True
        ),
    )
    assert metadata.num_decode_tokens == num_tokens
    impl = layer.impl
    assert isinstance(impl, FlashAttnMLAImpl)

    kv_cache = torch.randn(
        num_blocks,
        block_size,
        kv_lora_rank + qk_rope_head_dim,
        dtype=dtype,
        device=device,
    )
    q = (
        torch.randn(num_tokens, num_heads, kv_lora_rank, dtype=dtype, device=device),
        torch.randn(
            num_tokens, num_heads, qk_rope_head_dim, dtype=dtype, device=device
        ),
    )
    torch.accelerator.synchronize()
    torch.accelerator.reset_peak_memory_stats(device)
    allocated = torch.accelerator.memory_allocated(device)
    out, _ = impl.forward_mqa(q, kv_cache, metadata, layer)
    torch.accelerator.synchronize()
    transient = torch.accelerator.max_memory_allocated(device) - allocated - out.nbytes
    # One split's fp32 accumulator; FA3 planned ten for this batch.
    assert transient < num_tokens * num_heads * kv_lora_rank * 4


def run_attention_backend(
    backend: AttentionBackendEnum,
    kv_cache_spec: MLAAttentionSpec,
    layer_names: list[str],
    vllm_config,
    device: torch.device,
    common_attn_metadata: CommonAttentionMetadata,
    query: torch.Tensor,
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    kv_lora_rank: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    v_head_dim: int,
    mock_kv_b_proj,
    q_scale: float,
    k_scale: float,
    kv_cache_dtype: str = "auto",
    prefill_backend: MLAPrefillBackendEnum | None = None,
    chunked_prefill_workspace_size: int | None = None,
) -> torch.Tensor:
    """Run attention computation using the specified backend's AttentionImpl."""
    builder_cls, impl_cls = try_get_attention_backend(backend)
    # Every MLA backend's impl derives from MLAAttentionImpl.
    assert issubclass(impl_cls, MLAAttentionImpl)

    # Force the prefill backend selection (None means auto-select).
    vllm_config.attention_config.mla_prefill_backend = prefill_backend
    mla_attention_module.backend_supports_prefill_query_quantization.cache_clear()

    # Set the current vllm config so that get_current_vllm_config() works
    # in the backend implementations
    with set_current_vllm_config(vllm_config):
        # Instantiate MLA implementation
        num_heads = vllm_config.model_config.get_num_attention_heads(
            vllm_config.parallel_config
        )
        num_kv_heads = vllm_config.model_config.get_num_kv_heads(
            vllm_config.parallel_config
        )
        head_size = vllm_config.model_config.get_head_size()
        # Production MLA passes 1/sqrt(qk_head_dim) (the prefill scale) to the
        # impl and forwards the same value to the prefill backend. FLASHINFER
        # prefill reads sm_scale back from impl.scale via global_hyperparameters
        # at plan() time, so impl.scale must agree with prefill_backend.scale.
        scale = (qk_nope_head_dim + qk_rope_head_dim) ** -0.5
        impl = impl_cls(
            num_heads=num_heads,
            head_size=head_size,
            scale=scale,
            num_kv_heads=num_kv_heads,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype=kv_cache_dtype,
            logits_soft_cap=None,
            attn_type="decoder",
            kv_sharing_target_layer_name=None,
            q_lora_rank=None,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            qk_head_dim=qk_nope_head_dim + qk_rope_head_dim,
            v_head_dim=v_head_dim,
            kv_b_proj=mock_kv_b_proj,
        )

        # Process weights on the impl
        act_dtype = _convert_dtype_to_torch(vllm_config.model_config.dtype)
        impl.process_weights_after_loading(act_dtype)

        # Initialize DCP attributes (normally set by MLAAttention.forward
        # before calling forward_mha, see mla_attention.py:511-512)
        if impl.dcp_world_size == -1:
            impl.dcp_world_size = 1

        # Create mock MLA layer
        mock_layer = MockMLAAttentionLayer(
            impl=impl,
            kv_cache_dtype=kv_cache_dtype,
            num_heads=num_heads,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            kv_lora_rank=kv_lora_rank,
            device=device,
            kv_b_proj=mock_kv_b_proj,
            q_scale=q_scale,
            k_scale=k_scale,
        )

        # Attach prefill backend (normally created by MLAAttention.__init__)
        prefill_scale = (qk_nope_head_dim + qk_rope_head_dim) ** -0.5
        prefill_backend_cls = get_mla_prefill_backend(vllm_config)
        mock_layer.prefill_backend = prefill_backend_cls(
            num_heads=num_heads,
            scale=prefill_scale,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            vllm_config=vllm_config,
        )

        # Populate static_forward_context with mock attention layers
        for layer_name in layer_names:
            vllm_config.compilation_config.static_forward_context[layer_name] = (
                mock_layer
            )

        # Build metadata
        builder = builder_cls(kv_cache_spec, layer_names, vllm_config, device)
        if chunked_prefill_workspace_size is not None:
            assert isinstance(builder, MLACommonMetadataBuilder)
            builder.chunked_prefill_workspace_size = chunked_prefill_workspace_size
            builder.chunked_prefill_workspace = (
                builder.chunked_prefill_workspace.new_empty(
                    chunked_prefill_workspace_size, head_size
                )
            )
        attn_metadata = builder.build(
            common_prefix_len=0,
            common_attn_metadata=common_attn_metadata,
        )

        # Create output buffer
        num_tokens = query.shape[0]
        output = torch.empty(
            num_tokens, num_heads * v_head_dim, dtype=query.dtype, device=query.device
        )

        # Run forward pass
        output = mock_layer.forward_impl(
            query, kv_c, k_pe, kv_cache, attn_metadata, output
        )

        return output


def _with_even_cpu_query_split(
    common_attn_metadata: CommonAttentionMetadata,
) -> CommonAttentionMetadata:
    """Host query lengths as adaptive verification leaves them.

    The device keeps the trimmed per-request lengths; the host sees the same
    total spread evenly, the first requests taking the remainder
    (AdaptiveVerificationManager.compact_batch).
    """
    num_reqs = common_attn_metadata.num_reqs
    total = int(common_attn_metadata.query_start_loc_cpu[num_reqs])
    cpu_lens = torch.full((num_reqs,), total // num_reqs, dtype=torch.int32)
    cpu_lens[: total % num_reqs] += 1
    query_start_loc_cpu = torch.zeros_like(common_attn_metadata.query_start_loc_cpu)
    torch.cumsum(cpu_lens, dim=0, out=query_start_loc_cpu[1 : num_reqs + 1])
    return common_attn_metadata.replace(
        query_start_loc_cpu=query_start_loc_cpu,
        max_query_len=int(
            (
                common_attn_metadata.query_start_loc[1:]
                - common_attn_metadata.query_start_loc[:-1]
            )
            .max()
            .item()
        ),
    )


def _fp8_cache_roundtrip(tensor: torch.Tensor, scale: float) -> torch.Tensor:
    """Reproduce cache storage rounding for the SDPA reference."""
    fp8_dtype = current_platform.fp8_dtype()
    limits = torch.finfo(fp8_dtype)
    quantized = (tensor.float() / scale).clamp(limits.min, limits.max).to(fp8_dtype)
    return (quantized.float() * scale).to(tensor.dtype)


def _run_backend_correctness(
    default_vllm_config,
    dist_init,
    workspace_init,
    batch_spec_name: str,
    model: str,
    tensor_parallel_size: int,
    kv_cache_dtype: str,
    q_scale: float,
    k_scale: float,
    prefill_backend: MLAPrefillBackendEnum,
    qk_nope_head_dim: int,
    v_head_dim: int,
    chunked_prefill_workspace_size: int | None = None,
    adaptive_verification: bool = False,
    trtllm_ragged_backend: Literal["trtllm-gen", "cute-dsl"] = "trtllm-gen",
    use_prefill_query_quantization: bool = False,
):
    """Test that all backends produce similar outputs to a reference implementation
    using torch.nn.functional.scaled_dot_product_attention.

    This test works by:
    1. Generating a batch of sequences with specified context and query lengths.
    2. Computing a ground-truth attention output using torch.sdpa on
       contiguous Q, K, and V tensors.
    3. Simulating vLLM's paged KV cache: It takes the context portion of the
       K/V tensors and manually places them into a paged buffer according to
       the test's (randomly generated) block table.
    4. Running each vLLM attention backend with the new queries and the
       simulated paged KV cache.
    5. Comparing the vLLM backend's output to the ground-truth SDPA output.

    Note: When tensor_parallel_size > 1, we simulate the head partitioning
    by overriding the model config to use fewer heads, without requiring
    multiple GPUs. This tests that backends work correctly with different
    head counts.
    """
    set_random_seed(42)
    # Filter backends to those that support the requested kv_cache_dtype
    backends_to_test = [
        b
        for b in BACKENDS_TO_TEST
        if kv_cache_dtype in b.get_class().supported_kv_cache_dtypes
    ]
    if (
        q_scale != 1.0 or k_scale != 1.0
    ) and AttentionBackendEnum.CUTLASS_MLA in backends_to_test:
        # CUTLASS_MLA does not support non-1 Q/K scales
        backends_to_test.remove(AttentionBackendEnum.CUTLASS_MLA)
    if adaptive_verification:
        backends_to_test = [
            b for b in backends_to_test if b in ADAPTIVE_VARLEN_BACKENDS
        ]
    if not backends_to_test:
        pytest.skip(f"No backends support kv_cache_dtype={kv_cache_dtype}")

    batch_spec = BATCH_SPECS[batch_spec_name]
    is_spec_decode_test = batch_spec_name.startswith("spec_decode")
    unique_block_sizes = sorted(set(BACKEND_BLOCK_SIZES[b] for b in backends_to_test))
    default_block_size = unique_block_sizes[0]
    required_blocks = sum(
        (seq_len + default_block_size - 1) // default_block_size
        for seq_len in batch_spec.seq_lens
    )
    # Add 1 for null block at index 0, and some buffer
    num_gpu_blocks = required_blocks + 1 + 100

    hf_config_override = None
    if tensor_parallel_size > 1:
        from vllm.config import ModelConfig

        temp_config = ModelConfig(model=model, max_model_len=1)
        original_num_heads = temp_config.hf_text_config.num_attention_heads
        original_num_kv_heads = getattr(
            temp_config.hf_text_config, "num_key_value_heads", None
        )
        hf_config_override = {
            "num_attention_heads": original_num_heads // tensor_parallel_size,
        }
        if original_num_kv_heads is not None:
            hf_config_override["num_key_value_heads"] = max(
                1, original_num_kv_heads // tensor_parallel_size
            )

    vllm_config = create_vllm_config(
        model_name=model,
        tensor_parallel_size=1,  # Always use TP=1 to avoid multi-GPU requirements
        max_model_len=max(batch_spec.seq_lens),
        num_gpu_blocks=num_gpu_blocks,
        block_size=default_block_size,
        hf_config_override=hf_config_override,
    )
    # model_arch_config is resolved before the override reaches it, so the
    # backends would otherwise see the full model's heads at every TP size.
    # Not yet on CUDA, whose backends have head-count limits of their own.
    if hf_config_override and (current_platform.is_xpu() or current_platform.is_rocm()):
        vllm_config.model_config.model_arch_config.total_num_attention_heads = (
            hf_config_override["num_attention_heads"]
        )
    vllm_config.cache_config.cache_dtype = kv_cache_dtype
    vllm_config.attention_config.trtllm_ragged_backend = trtllm_ragged_backend
    vllm_config.attention_config.use_prefill_query_quantization = (
        use_prefill_query_quantization
    )

    # For spec decode tests, add a speculative_config to set the reorder_batch_threshold
    if is_spec_decode_test:
        from vllm.config import SpeculativeConfig

        # Get the query length from the batch spec (they should all be uniform,
        # except under adaptive verification, where the longest is k+1)
        query_len = max(batch_spec.query_lens)
        # Set num_speculative_tokens to query_len - 1
        # (since threshold is 1 + num_spec_tokens)
        # Use ngram method which doesn't require a draft model
        vllm_config.speculative_config = SpeculativeConfig(
            method="ngram",
            num_speculative_tokens=query_len - 1,
            enable_adaptive_verification=adaptive_verification,
        )

    device = torch.device(f"{DEVICE_TYPE}:0")

    # 1. Setup
    batch_size = batch_spec.batch_size
    seq_lens = batch_spec.seq_lens
    query_lens = batch_spec.query_lens
    num_q_heads = vllm_config.model_config.get_num_attention_heads(
        vllm_config.parallel_config
    )
    head_size = vllm_config.model_config.get_head_size()
    dtype = _convert_dtype_to_torch(vllm_config.model_config.dtype)
    kv_lora_rank = 512
    qk_rope_head_dim = 64
    total_head_size = kv_lora_rank + qk_rope_head_dim
    assert kv_lora_rank + qk_rope_head_dim == head_size, (
        f"MLA dimensions don't match: {total_head_size} != {head_size}"
    )
    qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
    prefill_scale = qk_head_dim**-0.5
    # MLA reuses prefill_scale for the decode path: production sets
    # impl.scale = 1/sqrt(qk_head_dim) and the decode kernels apply it even
    # though the latent attention runs at head_size dimensions. Keeping the
    # reference here in sync with run_attention_backend's impl.scale.
    decode_scale = prefill_scale

    # 2. Generate data and compute SDPA reference output for MLA
    all_q_vllm, all_kv_c_vllm, all_k_pe_vllm = [], [], []
    all_sdpa_outputs: list[list[torch.Tensor]] = []
    kv_c_contexts, k_pe_contexts = [], []

    # Create shared MLA weight matrices for consistency across all sequences
    W_UK = torch.randn(
        kv_lora_rank, num_q_heads, qk_nope_head_dim, dtype=dtype, device=device
    )
    W_UV = torch.randn(
        kv_lora_rank, num_q_heads, v_head_dim, dtype=dtype, device=device
    )

    # Scale weights to produce realistic magnitude outputs.
    # Without scaling, projection output has std ~sqrt(kv_lora_rank) ≈ 22.6,
    # causing extreme attention scores and numerical instability in LSE merging.
    weight_scale = 1.0 / (kv_lora_rank**0.5)
    W_UK = W_UK * weight_scale
    W_UV = W_UV * weight_scale

    kv_b_proj_weight = torch.cat([W_UK, W_UV], dim=-1)

    for _ in backends_to_test:
        all_sdpa_outputs.append([])

    for i in range(batch_size):
        s_len = seq_lens[i]
        q_len = query_lens[i]
        context_len = s_len - q_len

        # Generate MLA tensors
        # Q has both nope and rope components:
        # [q_len, num_heads, qk_nope_head_dim + qk_rope_head_dim]
        q_c = torch.randn(
            q_len,
            num_q_heads,
            qk_nope_head_dim + qk_rope_head_dim,
            dtype=dtype,
            device=device,
        )

        # KV_C (latent K/V): [s_len, kv_lora_rank]
        kv_c_full = torch.randn(s_len, kv_lora_rank, dtype=dtype, device=device)

        # K_PE (rope component): [s_len, 1, qk_rope_head_dim]
        k_pe_full = torch.randn(s_len, 1, qk_rope_head_dim, dtype=dtype, device=device)

        kv_c_cached, k_pe_cached = kv_c_full, k_pe_full
        kv_c_prefill, k_pe_prefill = kv_c_full, k_pe_full
        if kv_cache_dtype.startswith("fp8"):
            kv_c_cached = _fp8_cache_roundtrip(kv_c_full, k_scale)
            k_pe_cached = _fp8_cache_roundtrip(k_pe_full, k_scale)
            # Prefill reads cached context and unquantized new tokens.
            kv_c_prefill = torch.cat(
                [kv_c_cached[:context_len], kv_c_full[context_len:]]
            )
            k_pe_prefill = torch.cat(
                [k_pe_cached[:context_len], k_pe_full[context_len:]]
            )

        # Determine if this sequence uses the decode pipeline or prefill
        # pipeline for each backend
        # NOTE: For spec decode tests with uniform query_len > 1, backends that
        # support spec decode (FLASH_ATTN_MLA with varlen support, FLASHMLA with
        # uniform support) will use the decode pipeline (MQA-style), while
        # backends that only support single-token queries will use the prefill
        # pipeline (MHA-style). This ensures the reference implementation
        # matches each backend's actual decode/prefill pipeline path.
        is_decode = []
        for backend in backends_to_test:
            builder_cls, _ = try_get_attention_backend(backend)
            if is_spec_decode_test:
                query_len_support = getattr(
                    builder_cls, "query_len_support", QueryLenSupport.SINGLE_ONLY
                )
                supports_spec = query_len_support != QueryLenSupport.SINGLE_ONLY
                is_decode.append(supports_spec)
            else:
                threshold = getattr(builder_cls, "reorder_batch_threshold", None)
                query_len_support = getattr(
                    builder_cls, "query_len_support", QueryLenSupport.SINGLE_ONLY
                )
                within_threshold = q_len <= threshold if threshold else False
                if (
                    within_threshold
                    and query_len_support == QueryLenSupport.UNIFORM
                    and i > 0
                ):
                    first_q_len = query_lens[0]
                    within_threshold = q_len == first_q_len
                is_decode.append(within_threshold)

        # Split q into nope and rope components
        q_nope, q_pe = q_c.split([qk_nope_head_dim, qk_rope_head_dim], dim=-1)

        #######################################################
        # Decode path: MQA-style attention in latent space
        # Transform q_nope to latent space: q_nope @ W_UK
        # q_nope: [1, num_heads, qk_nope_head_dim]
        # W_UK: [kv_lora_rank, num_heads, qk_nope_head_dim]
        ql_nope = torch.einsum(
            "qnh,lnh->qnl", q_nope, W_UK
        )  # [1, num_heads, kv_lora_rank]

        # Build MQA attention inputs
        # Q: [1, num_heads, kv_lora_rank + qk_rope_head_dim]
        q_mqa = torch.cat([ql_nope, q_pe], dim=-1)
        # K: [s_len, kv_lora_rank + qk_rope_head_dim]
        # (broadcasted to all heads)
        k_mqa = torch.cat([kv_c_cached, k_pe_cached.squeeze(1)], dim=-1)
        k_mqa = k_mqa.unsqueeze(1).expand(-1, num_q_heads, -1)
        # V: [s_len, kv_lora_rank] (broadcasted to all heads)
        v_mqa = kv_c_cached.unsqueeze(1).expand(-1, num_q_heads, -1)

        # Create custom attention mask for decode path:
        # - Query tokens can attend to all context tokens
        # - Query tokens can only attend to query tokens up to their position
        attn_mask = torch.ones(q_len, s_len, dtype=torch.bool, device=device)
        # Apply causal mask only to the query portion (context_len onwards)
        causal_mask = torch.tril(torch.ones(q_len, q_len, device=device))
        attn_mask[:, context_len:] = causal_mask

        # SDPA expects (N, H, L, D)
        q_sdpa_in = q_mqa.unsqueeze(0).transpose(1, 2)
        k_sdpa_in = k_mqa.unsqueeze(0).transpose(1, 2)
        v_sdpa_in = v_mqa.unsqueeze(0).transpose(1, 2)

        sdpa_out_i_decode = torch.nn.functional.scaled_dot_product_attention(
            q_sdpa_in, k_sdpa_in, v_sdpa_in, attn_mask=attn_mask, scale=decode_scale
        )
        sdpa_out_i_decode = sdpa_out_i_decode.transpose(1, 2).squeeze(
            0
        )  # [1, num_heads, kv_lora_rank]

        # Project back to output space: sdpa_out @ W_UV
        sdpa_out_i_decode = torch.einsum("qnl,lnv->qnv", sdpa_out_i_decode, W_UV)
        sdpa_out_i_decode = sdpa_out_i_decode.flatten(start_dim=-2)

        #######################################################
        # Prefill path: MHA-style attention with full sequence
        # Apply kv_b_proj to the full kv_c tensor
        kv_nope_full = torch.einsum("sl,lnh->snh", kv_c_prefill, kv_b_proj_weight)
        k_nope_full, v_full = kv_nope_full.split([qk_nope_head_dim, v_head_dim], dim=-1)

        # Build attention inputs for full sequence
        q_mha = torch.cat([q_nope, q_pe], dim=-1)  # [q_len, num_heads, total_dim]
        k_pe_full_expanded = k_pe_prefill.expand(-1, num_q_heads, -1)
        k_full = torch.cat([k_nope_full, k_pe_full_expanded], dim=-1)
        if use_prefill_query_quantization:
            fp8_dtype = current_platform.fp8_dtype()
            q_mha = q_mha.to(fp8_dtype).to(dtype)
            k_full = k_full.to(fp8_dtype).to(dtype)
            v_full = v_full.to(fp8_dtype).to(dtype)

        # Create custom attention mask:
        # - Query tokens can attend to all context tokens
        # - Query tokens can only attend to query tokens up to their pos
        attn_mask = torch.ones(q_len, s_len, dtype=torch.bool, device=device)
        # Apply causal mask only to the query portion (context_len onwards)
        causal_mask = torch.tril(torch.ones(q_len, q_len, device=device))
        attn_mask[:, context_len:] = causal_mask

        # SDPA expects (N, H, L, D)
        q_sdpa_in = q_mha.unsqueeze(0).transpose(1, 2)
        k_sdpa_in = k_full.unsqueeze(0).transpose(1, 2)
        v_sdpa_in = v_full.unsqueeze(0).transpose(1, 2)

        # Single attention call with custom mask
        sdpa_out_i_prefill = torch.nn.functional.scaled_dot_product_attention(
            q_sdpa_in, k_sdpa_in, v_sdpa_in, attn_mask=attn_mask, scale=prefill_scale
        )
        sdpa_out_i_prefill = sdpa_out_i_prefill.transpose(1, 2).squeeze(0)
        sdpa_out_i_prefill = sdpa_out_i_prefill.flatten(start_dim=-2)

        for backend_idx in range(len(backends_to_test)):
            if is_decode[backend_idx]:
                all_sdpa_outputs[backend_idx].append(sdpa_out_i_decode)
            else:
                all_sdpa_outputs[backend_idx].append(sdpa_out_i_prefill)

        # Inputs for vLLM MLA backends are just the new tokens
        all_q_vllm.append(q_c)
        all_kv_c_vllm.append(kv_c_full[context_len:])  # New kv_c tokens
        all_k_pe_vllm.append(k_pe_full[context_len:])  # New k_pe tokens

        # Contextual K/V data used to populate the paged cache (MLA format)
        kv_c_contexts.append(kv_c_full[:context_len])
        k_pe_contexts.append(k_pe_full[:context_len])

    # Concatenate all sequences (no reordering needed)
    query_vllm = torch.cat(all_q_vllm, dim=0)
    kv_c_vllm = torch.cat(all_kv_c_vllm, dim=0)
    k_pe_vllm = torch.cat(all_k_pe_vllm, dim=0)
    sdpa_outputs = {}
    for backend_idx, backend in enumerate(backends_to_test):
        sdpa_outputs[backend] = torch.cat(all_sdpa_outputs[backend_idx], dim=0)

    # Create mock kv_b_proj using the same weights as reference implementation
    from vllm.model_executor.layers.linear import ColumnParallelLinear

    mock_kv_b_proj = ColumnParallelLinear(
        input_size=kv_lora_rank,
        output_size=num_q_heads * (qk_nope_head_dim + v_head_dim),
        bias=False,
    ).to(device=device, dtype=dtype)

    # Set the mock weights to match our reference implementation
    # Reshape W_UK and W_UV to match the expected kv_b_proj format
    # [kv_lora_rank, num_heads, qk_nope_head_dim + v_head_dim]
    kv_b_proj_weight = kv_b_proj_weight.view(
        kv_lora_rank, num_q_heads * (qk_nope_head_dim + v_head_dim)
    )
    mock_kv_b_proj.weight = torch.nn.Parameter(kv_b_proj_weight.T, requires_grad=False)

    # 3. Create metadata and KV caches for each block size
    # Group backends by block size and test each group
    metadata_per_block_size = {}
    kv_cache_per_block_size = {}

    for block_size in unique_block_sizes:
        # Create metadata for this block size
        common_attn_metadata = create_common_attn_metadata(
            batch_spec, block_size, device
        )

        current_block_num = common_attn_metadata.block_table_tensor.shape[1]
        padded_block_num = get_block_table_width(current_block_num, block_size)
        if padding_cols := padded_block_num - current_block_num:
            padding = torch.zeros(
                (common_attn_metadata.block_table_tensor.shape[0], padding_cols),
                dtype=torch.int32,
                device=device,
            )
            common_attn_metadata.block_table_tensor = torch.cat(
                [common_attn_metadata.block_table_tensor, padding], dim=1
            )

        metadata_per_block_size[block_size] = common_attn_metadata

        # Create KV cache for this block size
        required_blocks_for_size = sum(
            (seq_len + block_size - 1) // block_size for seq_len in batch_spec.seq_lens
        )
        num_blocks_for_size = required_blocks_for_size + 1 + 100

        kv_cache = create_and_prepopulate_kv_cache(
            kv_c_contexts=kv_c_contexts,
            k_pe_contexts=k_pe_contexts,
            block_size=block_size,
            head_size=head_size,
            dtype=dtype,
            device=device,
            num_blocks=num_blocks_for_size,
            common_attn_metadata=common_attn_metadata,
            randomize_blocks=True,
            kv_cache_dtype=kv_cache_dtype,
            scale=k_scale,
        )
        kv_cache_per_block_size[block_size] = kv_cache

        if adaptive_verification:
            # Only after the cache is filled: prepopulation reads the context
            # lengths off the host query lengths.
            metadata_per_block_size[block_size] = _with_even_cpu_query_split(
                common_attn_metadata
            )

    # 4. Run vLLM backends and compare
    rtol = 1e-2
    atol = {
        "auto": 2e-2,
        "fp8": 1.5e-1,
        "fp8_e4m3": 1.5e-1,
    }[kv_cache_dtype]
    if prefill_backend == MLAPrefillBackendEnum.ROCM_AITER_FLYDSL_FP8:
        # Per-tensor e4m3 Q/K/V (3 mantissa bits): a row attending to a few
        # tokens is off by up to ~2**-4 of max|V| (~4 here).
        rtol, atol = 2**-4, 3e-1
    failures = []
    for backend_name in backends_to_test:
        # Skip backends that don't support spec decode for spec decode tests
        if is_spec_decode_test and backend_name not in SPEC_DECODE_BACKENDS:
            continue

        # Get the appropriate block_size, metadata, and cache for this backend
        block_size = BACKEND_BLOCK_SIZES[backend_name]
        common_attn_metadata = metadata_per_block_size[block_size]
        kv_cache = kv_cache_per_block_size[block_size]

        # Create kv_cache_spec with the correct block_size for this backend
        backend_kv_cache_spec = MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=vllm_config.model_config.get_num_kv_heads(
                vllm_config.parallel_config
            ),
            head_size=vllm_config.model_config.get_head_size(),
            dtype=vllm_config.model_config.dtype,
            cache_dtype_str=kv_cache_dtype,
        )

        backend_output = run_attention_backend(
            backend_name,
            backend_kv_cache_spec,
            ["placeholder"],
            vllm_config,
            device,
            common_attn_metadata,
            query_vllm,
            kv_c_vllm,
            k_pe_vllm,
            kv_cache,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            mock_kv_b_proj,
            prefill_backend=prefill_backend,
            q_scale=q_scale,
            k_scale=k_scale,
            kv_cache_dtype=kv_cache_dtype,
            chunked_prefill_workspace_size=chunked_prefill_workspace_size,
        )

        # Use backend_idx to get the correct SDPA output for this backend
        expected_output = sdpa_outputs[backend_name]

        # Check shape and dtype consistency
        try:
            assert backend_output.shape == expected_output.shape, (
                f"[{backend_name}] shape {backend_output.shape} != "
                f"SDPA shape {expected_output.shape}"
            )
            assert backend_output.dtype == expected_output.dtype, (
                f"[{backend_name}] dtype {backend_output.dtype} != "
                f"SDPA dtype {expected_output.dtype}"
            )

            assert torch.isfinite(backend_output).all(), (
                f"[{backend_name}] produced non-finite values"
            )

            max_diff = torch.max(torch.abs(backend_output - expected_output)).item()
            max_rel_diff = torch.max(
                torch.abs(backend_output - expected_output) / torch.abs(expected_output)
            ).item()
            all_close = torch.allclose(
                backend_output, expected_output, rtol=rtol, atol=atol
            )

            assert all_close, (
                f"[{backend_name}] output differs from SDPA baseline. "
                f"Max diff: {max_diff:.6f}, max rel diff: {max_rel_diff:.6f})"
            )
        except AssertionError as e:
            failures.append(str(e))

    # Report all failures at once
    if failures:
        # Create a summary for the single-line failure message
        backend_names = []
        for f in failures:
            if "[AttentionBackendEnum." in f:
                backend_name = f.split("[")[1].split("]")[0]
                backend_names.append(backend_name)

        summary = f"{len(failures)} backend(s) failed: {', '.join(backend_names)}"
        detailed_msg = "\n".join(failures)
        pytest.fail(f"{summary}\n{detailed_msg}")


@pytest.mark.parametrize(
    "batch_spec_name",
    [
        "small_decode",
        "small_prefill",
        "mixed_small",
        "medium_decode",
        "medium_prefill",
        "mixed_medium",
        "large_decode",
        "large_prefill",
        "single_decode",
        "single_prefill",
        "spec_decode_small",
        "spec_decode_medium",
    ],
)
@pytest.mark.parametrize("model", ["deepseek-ai/DeepSeek-R1"])
@pytest.mark.parametrize("tensor_parallel_size", [1, 4, 8, 16])
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8", "fp8_e4m3"])
@pytest.mark.parametrize(("q_scale", "k_scale"), [(1.0, 1.0), (2.0, 3.0)])
@pytest.mark.parametrize(
    ("prefill_backend", "qk_nope_head_dim", "v_head_dim"),
    _prefill_backend_dimension_params(),
)
def test_backend_correctness(
    default_vllm_config,
    dist_init,
    workspace_init,
    batch_spec_name: str,
    model: str,
    tensor_parallel_size: int,
    kv_cache_dtype: str,
    q_scale: float,
    k_scale: float,
    prefill_backend: MLAPrefillBackendEnum,
    qk_nope_head_dim: int,
    v_head_dim: int,
):
    _run_backend_correctness(
        default_vllm_config,
        dist_init,
        workspace_init,
        batch_spec_name,
        model,
        tensor_parallel_size,
        kv_cache_dtype,
        q_scale,
        k_scale,
        prefill_backend,
        qk_nope_head_dim,
        v_head_dim,
    )


@pytest.mark.parametrize(
    ("prefill_backend", "qk_nope_head_dim", "v_head_dim"),
    _prefill_backend_dimension_params(),
)
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
@pytest.mark.parametrize("trtllm_ragged_backend", ["trtllm-gen", "cute-dsl"])
@pytest.mark.parametrize("use_prefill_query_quantization", [False, True])
@pytest.mark.parametrize(
    "batch_spec_name", ["chunked_context_prefill", "context_free_prefill"]
)
def test_chunked_context_backend_correctness(
    default_vllm_config,
    dist_init,
    workspace_init,
    prefill_backend: MLAPrefillBackendEnum,
    qk_nope_head_dim: int,
    v_head_dim: int,
    kv_cache_dtype: str,
    trtllm_ragged_backend: Literal["trtllm-gen", "cute-dsl"],
    use_prefill_query_quantization: bool,
    batch_spec_name: str,
):
    """Split, packed, and context-free requests match the SDPA reference."""
    if prefill_backend != MLAPrefillBackendEnum.TRTLLM_RAGGED and (
        trtllm_ragged_backend == "cute-dsl" or use_prefill_query_quantization
    ):
        pytest.skip("TRTLLM ragged-specific test configuration")
    if use_prefill_query_quantization and kv_cache_dtype == "auto":
        pytest.skip("FP8 prefill queries require an FP8 KV cache")
    if trtllm_ragged_backend == "cute-dsl":
        query_dtype = (
            current_platform.fp8_dtype()
            if use_prefill_query_quantization
            else torch.bfloat16
        )
        if not is_cute_dsl_mla_prefill_supported(
            qk_nope_head_dim + 64, v_head_dim, query_dtype
        ):
            pytest.skip("Unsupported CuTe DSL prefill dimensions or query dtype")
    if (
        batch_spec_name == "context_free_prefill"
        and prefill_backend != MLAPrefillBackendEnum.ROCM_AITER_FLYDSL_FP8
    ):
        pytest.skip(
            "Covers ROCM_AITER_FLYDSL_FP8 taking over ROCM_AITER_MLA's "
            "context-free FP8 prefill"
        )
    _run_backend_correctness(
        default_vllm_config,
        dist_init,
        workspace_init,
        batch_spec_name=batch_spec_name,
        model="deepseek-ai/DeepSeek-R1",
        tensor_parallel_size=16,
        kv_cache_dtype=kv_cache_dtype,
        q_scale=1.0,
        k_scale=1.0,
        prefill_backend=prefill_backend,
        qk_nope_head_dim=qk_nope_head_dim,
        v_head_dim=v_head_dim,
        chunked_prefill_workspace_size=1024,
        trtllm_ragged_backend=trtllm_ragged_backend,
        use_prefill_query_quantization=use_prefill_query_quantization,
    )


@pytest.mark.skipif(
    not ADAPTIVE_VARLEN_BACKENDS, reason="No adaptive varlen decode backend"
)
def test_adaptive_varlen_decode_correctness(
    default_vllm_config, dist_init, workspace_init
):
    """Device query lengths 1..k+1 against an even host split, as adaptive
    verification hands them to the target model's attention. TP 8 gives 16
    heads, the padded Kimi-K3 count."""
    _run_backend_correctness(
        default_vllm_config,
        dist_init,
        workspace_init,
        "spec_decode_ragged_small",
        "deepseek-ai/DeepSeek-R1",
        8,
        "fp8",
        1.0,
        1.0,
        None,
        128,
        128,
        adaptive_verification=True,
    )
