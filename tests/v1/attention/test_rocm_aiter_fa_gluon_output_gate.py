# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The AMD Qwen3.5 model's gated attention on ROCM_AITER_FA_GLUON matches
attention * sigmoid(gate)."""

import pytest
import torch

import vllm.config
from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    dense_kv_cache_views,
)
from vllm._aiter_ops import is_aiter_found_and_supported, rocm_aiter_ops
from vllm.config import CacheConfig, ModelConfig, VllmConfig
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import unified_kv_cache_update
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

if not is_aiter_found_and_supported():
    pytest.skip("ROCm with supported AITER is required", allow_module_level=True)

if not rocm_aiter_ops.pa_decode_gluon_supports_output_gate():
    pytest.skip("AITER pa_decode_gluon has no output_gate", allow_module_level=True)

from vllm.models.qwen3_5.amd.model import qwen3_5_gated_attention_with_output  # noqa: E402

NUM_HEADS, NUM_KV_HEADS, HEAD_SIZE, BLOCK_SIZE = 24, 4, 256, 16
LAYER_NAME = "model.layers.0.self_attn.attn"


def _build(vllm_config: VllmConfig, batch_spec: BatchSpec, device: str):
    attn = Attention(
        num_heads=NUM_HEADS,
        head_size=HEAD_SIZE,
        scale=HEAD_SIZE**-0.5,
        num_kv_heads=NUM_KV_HEADS,
        cache_config=vllm_config.cache_config,
        prefix=LAYER_NAME,
        attn_backend=AttentionBackendEnum.ROCM_AITER_FA_GLUON.get_class(),
    )
    attn._k_scale = attn._k_scale.to(device)
    attn._v_scale = attn._v_scale.to(device)
    spec = attn.attn_backend.customize_spec(
        AttentionSpec(
            block_size=BLOCK_SIZE,
            num_kv_heads=NUM_KV_HEADS,
            head_size=HEAD_SIZE,
            dtype=torch.bfloat16,
        )
    )
    common = create_common_attn_metadata(
        batch_spec, BLOCK_SIZE, torch.device(device), arange_block_indices=True
    )
    num_blocks = sum(-(-s // BLOCK_SIZE) for s in batch_spec.seq_lens)
    raw = torch.zeros(
        num_blocks * spec.page_size_bytes, dtype=torch.int8, device=device
    )
    attn.kv_cache = dense_kv_cache_views(
        raw, spec, num_blocks, num_layers=1, layout=KVCacheLayout.LBHNC
    )[0]
    builder = attn.attn_backend.get_builder_cls()(
        kv_cache_spec=spec,
        layer_names=[attn.layer_name],
        vllm_config=vllm_config,
        device=torch.device(device),
    )
    return attn, builder, common


@pytest.mark.parametrize("num_decodes", [1, 7, 64])
@pytest.mark.parametrize("seq_len", [37, 3000])
@pytest.mark.parametrize("prefill_len", [0, 5], ids=["decode", "mixed"])
def test_output_gate_matches_unfused(num_decodes, seq_len, prefill_len, monkeypatch):
    device = "cuda"
    torch.set_default_device(device)
    torch.set_default_dtype(torch.bfloat16)
    torch.manual_seed(0)
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT", "1")
    rocm_aiter_ops.refresh_env_variables()
    seq_lens = [seq_len] * num_decodes + ([prefill_len] if prefill_len else [])
    query_lens = [1] * num_decodes + ([prefill_len] if prefill_len else [])
    batch_spec = BatchSpec(seq_lens=seq_lens, query_lens=query_lens)
    num_tokens = batch_spec.compute_num_tokens()

    vllm_config = VllmConfig(
        model_config=ModelConfig(dtype=torch.bfloat16),
        cache_config=CacheConfig(block_size=BLOCK_SIZE),
    )
    with vllm.config.set_current_vllm_config(vllm_config):
        attn, builder, common = _build(vllm_config, batch_spec, device)
        if not attn.impl.fused_output_gate_supported():
            pytest.skip("gluon decode is not used on this GPU")
        q = torch.randn(num_tokens, NUM_HEADS * HEAD_SIZE)
        k = torch.randn(num_tokens, NUM_KV_HEADS * HEAD_SIZE)
        v = torch.randn(num_tokens, NUM_KV_HEADS * HEAD_SIZE)
        gate = torch.randn(num_tokens, NUM_HEADS * HEAD_SIZE)
        cache_init = torch.randn(
            attn.kv_cache.shape,
            generator=torch.Generator(device=device).manual_seed(1),
            dtype=attn.kv_cache.dtype,
        )

        def run(gated: bool):
            attn.kv_cache.copy_(cache_init)
            with set_forward_context(None, vllm_config):
                metadata = builder.build(
                    common_prefix_len=0, common_attn_metadata=common
                )
                forward_context = get_forward_context()
                forward_context.attn_metadata = {LAYER_NAME: metadata}
                forward_context.slot_mapping = {LAYER_NAME: metadata.slot_mapping}
                if not gated:
                    return attn(q.clone(), k.clone(), v.clone())
                query = q.clone().view(num_tokens, NUM_HEADS, HEAD_SIZE)
                key = k.clone().view(num_tokens, NUM_KV_HEADS, HEAD_SIZE)
                value = v.clone().view(num_tokens, NUM_KV_HEADS, HEAD_SIZE)
                unified_kv_cache_update(key, value, LAYER_NAME)
                out = torch.empty_like(query)
                qwen3_5_gated_attention_with_output(
                    query,
                    key,
                    value,
                    out,
                    LAYER_NAME,
                    gate.view(num_tokens, NUM_HEADS, HEAD_SIZE),
                )
                return out.view(num_tokens, -1)

        reference = run(gated=False) * torch.sigmoid(gate)
        gated = run(gated=True)
    torch.testing.assert_close(gated, reference, atol=2e-2, rtol=2e-2)
