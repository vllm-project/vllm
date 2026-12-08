# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MiniMax-M3.1 DSpark draft attention on the ROCm attention backends.

A draft block attends over the context K/V the backend stored and over its own
K/V, which the layer's fused kernel or the backend stores. Checked against an
fp32 reference on random weights, with an FP8 draft cache.
"""

from dataclasses import replace

import pytest
import torch

from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

HEAD_DIM = 128
BLOCK_SIZE = 128
NUM_BLOCKS = 4
CONTEXT_LEN = 247  # ends inside its second page
QUERY_LEN = 7  # the anchor and six mask tokens of a 7-token draft block
SLIDING_WINDOW = 4096

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform.is_rocm()),
    reason="needs a ROCm GPU: checks the ROCm attention backends",
)


def _fp8(x: torch.Tensor) -> torch.Tensor:
    return x.to(current_platform.fp8_dtype()).float()


def _reference(q, k, v, scale: float) -> torch.Tensor:
    """Every query row over every key: q [n, heads, d], k/v [keys, kv_heads, d]."""
    n, heads, d = q.shape
    kv_heads = k.shape[1]
    q = q.float().view(n, kv_heads, heads // kv_heads, d)
    weights = (torch.einsum("nhgd,khd->nhgk", q, k) * scale).softmax(-1)
    return torch.einsum("nhgk,khd->nhgd", weights, v).reshape(n, heads * d)


@pytest.mark.parametrize("backend", ["ROCM_ATTN", "TRITON_ATTN"])
def test_draft_block_attends_over_stored_kv(dist_init, tmp_path, backend):
    from transformers import MiniMaxM3VLConfig

    from vllm import _custom_ops as ops
    from vllm.config import (
        AttentionConfig,
        CacheConfig,
        CompilationConfig,
        CUDAGraphMode,
        ModelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.forward_context import set_forward_context
    from vllm.models.minimax_m3.common.dspark import MiniMaxM3DSparkAttention
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        compute_layer_kv_cache_shape_bytes,
    )

    MiniMaxM3VLConfig(
        architectures=["MiniMaxM3SparseForConditionalGeneration"],
        text_config={
            "hidden_size": 512,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": HEAD_DIM,
            "max_position_embeddings": 8192,
        },
    ).save_pretrained(tmp_path)
    model_config = ModelConfig(str(tmp_path), dtype="bfloat16")
    config = model_config.hf_text_config
    cache_config = CacheConfig(block_size=BLOCK_SIZE, cache_dtype="fp8")
    vllm_config = VllmConfig(
        model_config=model_config,
        cache_config=cache_config,
        attention_config=AttentionConfig(
            backend=AttentionBackendEnum[backend], use_non_causal=True
        ),
        compilation_config=CompilationConfig(cudagraph_mode=CUDAGraphMode.NONE),
    )
    torch.manual_seed(0)
    with (
        set_current_vllm_config(vllm_config),
        torch.device("cuda"),
        set_default_torch_dtype(torch.bfloat16),
    ):
        attn = MiniMaxM3DSparkAttention(
            config,
            sliding_window=SLIDING_WINDOW,
            causal=False,
            cache_config=cache_config,
            quant_config=None,
            prefix="model.layers.0.self_attn",
            # as MiniMaxM3DSparkDecoderLayer passes it for an FP8 draft cache
            query_pre_quantized=True,
        )
    for param in (
        attn.qkv_proj.weight,
        attn.q_norm.weight,
        attn.k_norm.weight,
        attn.o_proj.weight,
    ):
        param.data.normal_(std=0.05)
    layer = attn.attn
    heads, kv_heads = attn.num_heads, attn.num_kv_heads

    spec = layer.attn_backend.customize_spec(
        AttentionSpec(
            block_size=BLOCK_SIZE,
            num_kv_heads=kv_heads,
            head_size=HEAD_DIM,
            dtype=layer.kv_cache_torch_dtype,
        )
    )
    layer.kv_cache = torch.zeros(
        compute_layer_kv_cache_shape_bytes(spec, NUM_BLOCKS),
        dtype=torch.uint8,
        device="cuda",
    )

    seq_len = CONTEXT_LEN + QUERY_LEN
    # The block table is an arange: a token's slot is its position.
    positions = torch.arange(seq_len, device="cuda")
    context_slots, query_slots = positions[:CONTEXT_LEN], positions[CONTEXT_LEN:]
    hidden = torch.randn(
        QUERY_LEN, config.hidden_size, device="cuda", dtype=torch.bfloat16
    )
    context_k = torch.randn(
        CONTEXT_LEN, kv_heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16
    )
    context_v = torch.randn_like(context_k)

    with set_current_vllm_config(vllm_config):
        builder = layer.attn_backend.get_builder_cls()(
            spec, [layer.layer_name], vllm_config, torch.device("cuda")
        )
    metadata = builder.build(
        common_prefix_len=0,
        common_attn_metadata=replace(
            create_common_attn_metadata(
                BatchSpec(seq_lens=[seq_len], query_lens=[QUERY_LEN]),
                BLOCK_SIZE,
                torch.device("cuda"),
                arange_block_indices=True,
            ),
            slot_mapping=query_slots,
            causal=False,
        ),
    )

    with torch.inference_mode():
        # The context K/V, as precompute_and_store_context_kv stores them.
        layer.impl.do_kv_cache_update(
            layer, context_k, context_v, layer.kv_cache, context_slots
        )
        with set_forward_context(
            {layer.layer_name: metadata},
            vllm_config,
            slot_mapping={layer.layer_name: query_slots},
        ):
            out = attn(query_slots, hidden)

        qkv, _ = attn.qkv_proj(hidden)
        ops.fused_minimax_m3_qknorm_rope_kv_insert(
            qkv,
            attn.q_norm.weight,
            attn.k_norm.weight,
            attn.rotary_emb.cos_sin_cache,
            query_slots,
            heads,
            kv_heads,
            attn.rotary_emb.rotary_dim,
            attn.q_norm.variance_epsilon,
        )
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        keys = torch.cat([context_k, k.view(-1, kv_heads, HEAD_DIM)])
        values = torch.cat([context_v, v.view(-1, kv_heads, HEAD_DIM)])
        expected, _ = attn.o_proj(
            _reference(
                q.view(-1, heads, HEAD_DIM), _fp8(keys), _fp8(values), attn.scaling
            ).to(torch.bfloat16)
        )

    error = (out.float() - expected.float()).norm(dim=-1) / expected.float().norm(
        dim=-1
    )
    # FP8 rounding of the query and the stored K/V costs up to 0.05; a block
    # that attends over K/V other than its own is off by more than 0.15.
    assert error.max() < 0.1, (
        f"{layer.attn_backend.get_name()}: draft block attention is off the "
        f"reference by {[round(e, 3) for e in error.tolist()]} (relative, per row)"
    )
