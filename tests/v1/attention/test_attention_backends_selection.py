# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for mamba attention backend selectors."""

from functools import partial
from types import SimpleNamespace

import pytest
import torch
from transformers import FalconH1Config, PreTrainedConfig

from tests.config_utils import create_test_vllm_config
from vllm.config import SpeculativeConfig
from vllm.config.mamba import MambaBackendEnum
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.linear.bailing_linear_attn import (
    BailingMoELinearAttention,
)
from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator
from vllm.model_executor.layers.mamba.short_conv import ShortConv
from vllm.model_executor.models.falcon_h1 import FalconH1ForCausalLM
from vllm.model_executor.models.granitemoehybrid import GraniteMoeHybridForCausalLM
from vllm.model_executor.models.zamba2 import Zamba2ForCausalLM
from vllm.v1.attention.backends.linear_attn import BailingLinearAttentionBackend
from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionBackend
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.short_conv_attn import ShortConvAttentionBackend
from vllm.v1.core.single_type_kv_cache_manager import MambaManager


@pytest.mark.parametrize(("use_replayssm", "expected_blocks"), [(False, 3), (True, 0)])
def test_replayssm_does_not_reserve_speculative_state_blocks(
    use_replayssm, expected_blocks
):
    layer = SimpleNamespace(
        get_state_shape=lambda: ((2,),),
        get_state_dtype=lambda: (torch.float32,),
        mamba_type=MambaAttentionBackendEnum.MAMBA2,
        is_kv_cache_tp_replicated=False,
        use_flashinfer_replayssm=False,
    )
    layer.get_kv_cache_spec = partial(MambaBase.get_kv_cache_spec, layer)
    layer.get_prefill_chunk_alignment = partial(
        MambaBase.get_prefill_chunk_alignment, layer
    )
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            mamba_block_size=1,
            mamba_page_size_padded=None,
            enable_prefix_caching=False,
            use_replayssm=use_replayssm,
        ),
        num_speculative_tokens=3,
        num_spec_tokens_for_verification=3,
    )

    layer_config = MambaBase.get_kv_cache_config(layer, vllm_config)

    assert layer_config is not None
    manager_config = layer_config.manager_config
    assert isinstance(manager_config.params, MambaManager.Params)
    assert manager_config.params.num_speculative_blocks == expected_blocks


@pytest.mark.parametrize("mamba_ssm_cache_dtype", ["auto", "int8"])
@pytest.mark.parametrize(
    "model_cls", [FalconH1ForCausalLM, GraniteMoeHybridForCausalLM, Zamba2ForCausalLM]
)
def test_mamba2_config_state_shape_includes_speculative_tokens(
    model_cls, mamba_ssm_cache_dtype
):
    """The config-time shape sizes the padded Mamba page, so it must match
    MambaMixer2.get_state_shape, whose conv state grows with spec tokens and
    which adds a scale page for 8-bit SSM state."""
    hf_config = SimpleNamespace(
        hidden_size=128,
        mamba_expand=2,
        mamba_d_ssm=None,
        mamba_n_groups=1,
        mamba_ngroups=1,
        mamba_n_heads=8,
        n_mamba_heads=8,
        mamba_d_head=32,
        mamba_headdim=32,
        mamba_d_state=16,
        mamba_d_conv=4,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        cache_config=SimpleNamespace(
            mamba_ssm_cache_dtype=mamba_ssm_cache_dtype, use_replayssm=False
        ),
        num_speculative_tokens=2,
    )

    assert model_cls.get_mamba_state_shape_from_config(
        vllm_config
    ) == MambaStateShapeCalculator.mamba2_state_shape(
        tp_world_size=1,
        intermediate_size=256,
        n_groups=1,
        num_heads=8,
        head_dim=32,
        state_size=16,
        conv_kernel=4,
        num_spec=2,
        mamba_ssm_cache_dtype=mamba_ssm_cache_dtype,
    )


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize(
    "backend, num_spec, ring_len",
    [
        (MambaBackendEnum.TRITON, 0, 8),
        (MambaBackendEnum.TRITON, 3, 12),
        (MambaBackendEnum.FLASHINFER, 0, 9),
    ],
)
def test_falcon_h1_replayssm_state_layout(tp, backend, num_spec, ring_len):
    config = create_test_vllm_config(
        FalconH1Config(
            architectures=["FalconH1ForCausalLM"],
            mamba_d_ssm=512,
            mamba_n_heads=8,
            mamba_n_groups=1,
            mamba_d_state=128,
        ),
        model_config_kwargs={"dtype": "bfloat16"},
    )
    assert config.model_config.supports_replayssm
    config.parallel_config.tensor_parallel_size = tp
    config.mamba_config.backend = backend
    config.cache_config.use_replayssm = True
    config.cache_config.replayssm_buffer_len = 8
    if num_spec:
        config.speculative_config = SpeculativeConfig(
            method="ngram", num_speculative_tokens=num_spec
        )
    if backend == MambaBackendEnum.FLASHINFER:
        config.cache_config.mamba_ssm_cache_dtype = "int8"

    heads = 8 // tp
    shapes = FalconH1ForCausalLM.get_mamba_state_shape_from_config(config)
    dtypes = FalconH1ForCausalLM.get_mamba_state_dtype_from_config(config)
    bf16 = torch.bfloat16
    if backend == MambaBackendEnum.FLASHINFER:
        assert shapes[1:-4] == ((heads, 64, 128), (heads, 64))
        assert dtypes[:-4] == (bf16, torch.int8, torch.float32)
    else:
        assert shapes[1:-4] == ((heads, 64, 128),)
        assert dtypes[:-4] == (bf16, bf16)
    assert shapes[-4:] == (
        (heads, ring_len, 64),
        (1, ring_len, 128),
        (heads, ring_len),
        (2,),
    )
    assert dtypes[-4:] == (bf16, bf16, torch.float32, torch.int32)


@pytest.mark.parametrize(
    "layer_class, init_kwargs, expected_backend, expected_mamba_type",
    [
        (
            MambaMixer2,
            dict(
                hidden_size=128,
                ssm_state_size=16,
                conv_kernel_size=4,
                intermediate_size=256,
                use_conv_bias=True,
                use_bias=False,
                n_groups=1,
                num_heads=8,
                head_dim=32,
            ),
            Mamba2AttentionBackend,
            MambaAttentionBackendEnum.MAMBA2,
        ),
        (
            BailingMoELinearAttention,
            dict(
                config=PreTrainedConfig(
                    hidden_size=256,
                    num_attention_heads=8,
                    head_dim=32,
                    num_hidden_layers=12,
                    max_position_embeddings=2048,
                    use_bias=False,
                    use_qkv_bias=False,
                ),
                prefix="layers.0.self_attn",
            ),
            BailingLinearAttentionBackend,
            MambaAttentionBackendEnum.LINEAR,
        ),
        (
            ShortConv,
            dict(
                config=SimpleNamespace(conv_L_cache=32, conv_bias=True),
                dim=128,
                layer_idx=0,
            ),
            ShortConvAttentionBackend,
            MambaAttentionBackendEnum.SHORT_CONV,
        ),
    ],
)
def test_mamba_layers_get_attn_backend(
    default_vllm_config,
    dist_init,
    layer_class,
    init_kwargs,
    expected_backend,
    expected_mamba_type,
):
    """Test that Mamba-like layers return the correct attention backend."""
    if layer_class is BailingMoELinearAttention:
        init_kwargs["vllm_config"] = default_vllm_config
    layer = layer_class(**init_kwargs)

    backend_class = layer.get_attn_backend()
    assert backend_class is expected_backend
    assert layer.mamba_type == expected_mamba_type


@pytest.mark.parametrize(
    "layer_class,expected_backend,expected_mamba_type",
    [
        (MambaMixer2, Mamba2AttentionBackend, MambaAttentionBackendEnum.MAMBA2),
        (
            BailingMoELinearAttention,
            BailingLinearAttentionBackend,
            MambaAttentionBackendEnum.LINEAR,
        ),
        (ShortConv, ShortConvAttentionBackend, MambaAttentionBackendEnum.SHORT_CONV),
    ],
)
def test_mamba_layers_have_unified_interface(
    layer_class, expected_backend, expected_mamba_type
):
    """Test that all Mamba layers have the unified get_attn_backend
    interface."""
    assert hasattr(layer_class, "get_attn_backend"), (
        f"{layer_class.__name__} should have get_attn_backend method"
    )
    assert hasattr(layer_class, "mamba_type"), (
        f"{layer_class.__name__} should have mamba_type property"
    )
