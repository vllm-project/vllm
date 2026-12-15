# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""mxfp4_mla dtype selection, page sizing, and routing to the kernels that can
read a packed cache."""

import types
from typing import Any

import pytest
import torch

from vllm.v1.attention.ops.mxfp4_mla import row_bytes

# GLM-5.3's latent; the other widths check nothing is pinned to it.
LATENT = 512
ROW = row_bytes(LATENT)
LATENT_WIDTHS = [256, LATENT, 1024]


def _layer_spec(block_size: int = 64, latent: int = LATENT, cache_dtype="mxfp4_mla"):
    """The spec published by the MLA layer."""
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention

    layer = types.SimpleNamespace(
        kv_cache_dtype=cache_dtype,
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


@pytest.mark.parametrize(
    "cache_dtype, latent, expected_row_bytes",
    [
        ("mxfp4_mla", LATENT, ROW),
        ("int4_per_token_head", 576, 288 + 8),
        ("fp8_per_token_head", 576, 576 + 8),
    ],
)
def test_hybrid_slab_fits_mamba_and_customized_mla_pages(
    cache_dtype, latent, expected_row_bytes
):
    """GLM-5.3-Flash at TP=4 needs a 1085440-byte Mamba state per slab."""
    from tests.v1.core.utils import full_layer, mamba_layer, plan_kv_cache
    from vllm.config import CacheConfig, ModelConfig, VllmConfig
    from vllm.model_executor.layers.attention.mla_attention import MLACommonBackend
    from vllm.v1.kv_cache_interface import MambaSpec

    config = VllmConfig(
        model_config=ModelConfig(max_model_len=4096),
        cache_config=CacheConfig(block_size=64),
    )
    config.cache_config.kv_cache_layout = "BLHNC"
    spec = MLACommonBackend.customize_spec(_layer_spec(64, latent, cache_dtype))
    mamba = MambaSpec(block_size=64, shapes=((1085440,),), dtypes=(torch.uint8,))
    layers = {"mla": full_layer(spec), "mamba": mamba_layer(mamba)}
    plan, (worker,) = plan_kv_cache(config, [layers], [2**30])

    mla_group, mamba_group = plan.kv_cache_groups
    assert mla_group.page_size_bytes == 64 * expected_row_bytes
    assert plan.max_stage_bytes_per_block >= mamba_group.blocks_per_slab * 1085440
    mla_tensor = next(t for t in worker.kv_cache_tensors if "mla" in t.layers)
    assert mla_tensor.block_stride is not None
    assert mla_tensor.block_stride >= 64 * expected_row_bytes
    assert (
        mla_tensor.block_stride * mla_group.blocks_per_slab
        == plan.max_stage_bytes_per_block
    )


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
def test_long_decode_takes_split_k_with_the_packed_cache(monkeypatch):
    from vllm.v1.attention.backends.mla import rocm_aiter_mla_sparse as sparse_mod

    def no_single_pass(**kwargs):
        raise AssertionError("expected the split-K decode")

    captured: dict[str, Any] = {}
    monkeypatch.setattr(sparse_mod, "rocm_sparse_decode_bf16_num_splits", lambda *a: 4)
    monkeypatch.setattr(sparse_mod, "rocm_sparse_attn_decode_bf16", captured.update)
    monkeypatch.setattr(sparse_mod, "rocm_sparse_attn_prefill", no_single_pass)

    impl = object.__new__(sparse_mod.ROCMAiterMLASparseImpl)
    impl.num_heads = 16
    impl.kv_lora_rank = LATENT
    impl.kv_cache_dtype = "mxfp4_mla"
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
    assert captured["num_splits"] == 4
