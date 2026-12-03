# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""mxfp4_mla dtype selection, page sizing, and routing to the kernels that can
read a packed cache."""

import contextlib
import types
from typing import Any

import pytest
import torch

from vllm.v1.attention.ops.mxfp4_mla import row_bytes

# GLM-5.3's latent; the other widths check nothing is pinned to it.
LATENT = 512
ROW = row_bytes(LATENT)
LATENT_WIDTHS = [256, LATENT, 1024]


def _layer_spec(block_size: int = 64, latent: int = LATENT):
    """The spec the MLA layer publishes for a GLM-5.3 main layer."""
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention

    layer = types.SimpleNamespace(
        kv_cache_dtype="mxfp4_mla",
        head_size=latent,
        sliding_window=None,
        indexer=None,
        topk_buffer_width=None,
        non_causal_multi_token_decode=False,
        attn_backend=types.SimpleNamespace(get_name=lambda: "ROCM_AITER_MLA_SPARSE"),
        _uses_flat_kv_cache=lambda: False,
    )
    config = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(block_size=block_size),
        model_config=types.SimpleNamespace(dtype=torch.bfloat16),
    )
    return MLAAttention.get_kv_cache_config(layer, config).spec


def test_row_is_272_bytes_for_a_512_wide_latent():
    assert ROW == 272


@pytest.mark.parametrize("latent", LATENT_WIDTHS)
def test_dtype_selects_a_packed_uint8_row(latent: int):
    from vllm.config.cache import CacheConfig
    from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
        ROCMAiterMLASparseBackend,
    )

    assert CacheConfig(block_size=64, cache_dtype="mxfp4_mla").cache_dtype == (
        "mxfp4_mla"
    )
    assert STR_DTYPE_TO_TORCH_DTYPE["mxfp4_mla"] is torch.uint8
    assert "mxfp4_mla" in ROCMAiterMLASparseBackend.supported_kv_cache_dtypes

    spec = _layer_spec(latent=latent)
    assert spec.dtype is torch.uint8
    assert spec.page_size_bytes == 64 * (latent // 2 + latent // 32)


def test_hybrid_block_size_matches_the_layer_page(monkeypatch):
    """The platform sizes the hybrid block from the same row the layer uses.

    GLM-5.3-Flash at TP=4 has a 1085440-byte mamba state; the glm5_next KV
    grouping rejects the config if that exceeds the real MLA page.
    """
    import vllm.config.vllm as vllm_config_mod
    from vllm.model_executor.models import ModelRegistry
    from vllm.platforms.interface import Platform

    mamba_page = 1085440
    model_cls = types.SimpleNamespace(
        get_mamba_specs_from_config=lambda _: [
            types.SimpleNamespace(page_size_bytes=mamba_page)
        ]
    )
    monkeypatch.setattr(
        ModelRegistry, "resolve_model_cls", lambda *a, **k: (model_cls, None)
    )
    monkeypatch.setattr(
        vllm_config_mod, "set_current_vllm_config", lambda _: contextlib.nullcontext()
    )
    cache = types.SimpleNamespace(
        cache_dtype="mxfp4_mla",
        block_size=64,
        mamba_block_size=None,
        user_specified_mamba_block_size=False,
        enable_prefix_caching=False,
        mamba_page_size_padded=None,
        kv_cache_dtype_skip_layers=None,
    )
    config = types.SimpleNamespace(
        cache_config=cache,
        parallel_config=None,
        model_config=types.SimpleNamespace(
            dtype=torch.bfloat16,
            use_mla=True,
            architecture="GlmMoeDsaForCausalLM",
            get_num_kv_heads=lambda _: 1,
            get_head_size=lambda: LATENT,
        ),
    )
    backend = types.SimpleNamespace(
        get_supported_kernel_block_sizes=lambda: [64],
        customize_spec=lambda spec: spec,
    )
    monkeypatch.setattr(
        Platform, "_find_non_ssm_backends", classmethod(lambda cls, _: [backend])
    )

    Platform._align_hybrid_block_size(config, backend)

    layer_page = _layer_spec(cache.block_size).page_size_bytes
    assert layer_page >= mamba_page
    assert cache.mamba_page_size_padded == layer_page


@pytest.mark.parametrize("cache_dtype", ["int4_per_token_head", "fp8_per_token_head"])
def test_hybrid_mla_block_size_honors_backend_customize_spec(
    monkeypatch, cache_dtype: str
):
    """Hybrid MLA alignment applies backend customize_spec so per-token-head
    and backend-packed MLA rows match the layer's customized page."""
    import vllm.config.vllm as vllm_config_mod
    from vllm.model_executor.layers.attention.mla_attention import (
        MLAAttention,
        MLACommonBackend,
    )
    from vllm.model_executor.models import ModelRegistry
    from vllm.platforms.interface import Platform

    class _TestMLABackend(MLACommonBackend):
        @staticmethod
        def get_impl_cls():
            raise NotImplementedError

        @classmethod
        def get_supported_kernel_block_sizes(cls, kv_cache_spec=None):
            return [64]

    head_size = 576
    mamba_page = 1085440
    model_cls = types.SimpleNamespace(
        get_mamba_specs_from_config=lambda _: [
            types.SimpleNamespace(page_size_bytes=mamba_page)
        ]
    )
    monkeypatch.setattr(
        ModelRegistry, "resolve_model_cls", lambda *a, **k: (model_cls, None)
    )
    monkeypatch.setattr(
        vllm_config_mod, "set_current_vllm_config", lambda _: contextlib.nullcontext()
    )
    cache = types.SimpleNamespace(
        cache_dtype=cache_dtype,
        block_size=64,
        mamba_block_size=None,
        user_specified_mamba_block_size=False,
        enable_prefix_caching=False,
        mamba_page_size_padded=None,
        kv_cache_dtype_skip_layers=None,
    )
    config = types.SimpleNamespace(
        cache_config=cache,
        parallel_config=None,
        model_config=types.SimpleNamespace(
            dtype=torch.bfloat16,
            use_mla=True,
            architecture="GlmMoeDsaForCausalLM",
            get_num_kv_heads=lambda _: 1,
            get_head_size=lambda: head_size,
        ),
    )
    monkeypatch.setattr(
        Platform,
        "_find_non_ssm_backends",
        classmethod(lambda cls, _: [_TestMLABackend]),
    )

    Platform._align_hybrid_block_size(config, _TestMLABackend)

    layer = types.SimpleNamespace(
        kv_cache_dtype=cache_dtype,
        head_size=head_size,
        sliding_window=None,
        indexer=None,
        topk_buffer_width=None,
        non_causal_multi_token_decode=False,
        attn_backend=_TestMLABackend,
        _uses_flat_kv_cache=lambda: False,
    )
    raw_spec = MLAAttention.get_kv_cache_config(layer, config).spec
    layer_page = _TestMLABackend.customize_spec(raw_spec).page_size_bytes
    assert layer_page >= mamba_page
    assert cache.mamba_page_size_padded == layer_page


@pytest.mark.parametrize("latent", LATENT_WIDTHS)
def test_decode_and_prefill_take_the_triton_route(latent: int):
    """Only the Triton kernels read a packed cache; AITER's would misread it."""
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
        _use_rocm_sparse_triton,
    )

    decode = dict(num_prefills=0, num_decodes=8, num_decode_tokens=8, max_query_len=1)
    prefill = dict(
        num_prefills=2, num_decodes=0, num_decode_tokens=0, max_query_len=128
    )
    for step in (decode, prefill):
        assert _use_rocm_sparse_triton(
            kv_cache_dtype="mxfp4_mla", head_size=latent, kv_lora_rank=latent, **step
        )


@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
def test_other_dtypes_forward_skip_scale_to_the_base_update(
    monkeypatch, kv_cache_dtype
):
    """MLAAttention.update_kv_cache passes skip_scale as a 7th positional arg."""
    from vllm.v1.attention.backends.mla import rocm_aiter_mla_sparse as sparse_mod

    captured = []
    monkeypatch.setattr(
        sparse_mod.SparseMLACommonImpl,
        "do_kv_cache_update",
        lambda self, *args: captured.append(args),
    )
    impl = object.__new__(sparse_mod.ROCMAiterMLASparseImpl)
    args = (None, None, None, None, kv_cache_dtype, None, True)
    impl.do_kv_cache_update(*args)
    assert captured == [args]


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="_forward_mla imports vllm.platforms.rocm, which queries the GPU",
)
@pytest.mark.parametrize("native", [False, True])
def test_long_decode_takes_split_k_with_the_packed_cache(monkeypatch, native):
    from vllm.v1.attention.backends.mla import rocm_aiter_mla_sparse as sparse_mod

    def no_single_pass(**kwargs):
        raise AssertionError("expected the split-K decode")

    captured: dict[str, Any] = {}
    monkeypatch.setattr(sparse_mod, "rocm_sparse_decode_bf16_num_splits", lambda *a: 4)
    monkeypatch.setattr(
        sparse_mod, "rocm_sparse_decode_mxfp4_native_num_splits", lambda *a: 3
    )
    monkeypatch.setattr(sparse_mod, "rocm_sparse_attn_decode_bf16", captured.update)
    monkeypatch.setattr(sparse_mod, "rocm_sparse_attn_prefill", no_single_pass)

    impl = object.__new__(sparse_mod.ROCMAiterMLASparseImpl)
    impl.num_heads = 16
    impl.kv_lora_rank = LATENT
    impl.kv_cache_dtype = "mxfp4_mla"
    impl.native_mxfp4_decode = native
    impl.scale = LATENT**-0.5
    impl.sinks = None
    metadata = types.SimpleNamespace(
        attn_out_dtype=torch.bfloat16,
        num_prefills=0,
        num_decodes=2,
        num_decode_tokens=2,
        max_query_len=1,
        max_seq_len=8192,
        topk_tokens=2048,
        paged_kv_indices=torch.zeros(4, dtype=torch.int32),
        paged_kv_indptr=torch.tensor([0, 2, 4], dtype=torch.int32),
    )
    q = torch.zeros(2, 16, LATENT, dtype=torch.bfloat16)
    cache = torch.zeros(4, 1, ROW, dtype=torch.uint8)

    impl._forward_mla(types.SimpleNamespace(), q, cache, metadata)

    assert captured["kv_cache_dtype"] == "mxfp4_mla"
    assert captured["kv"].shape == (4, 1, ROW)
    assert captured["num_splits"] == (3 if native else 4)
    assert captured["native_mxfp4"] is native
