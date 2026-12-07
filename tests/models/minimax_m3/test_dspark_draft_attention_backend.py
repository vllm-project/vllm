# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MiniMax-M3.1 DSpark draft attention on the backend selected for it.

A draft step attends, non-causally within its query block, over the context
K/V the backend's own writer stored and over the block's K/V. The layer either
stores the block's K/V with its fused QK-norm/RoPE kernel or hands them to the
backend; whichever backend is selected, the block must attend over the K/V it
produced. Checked against an fp32 reference on random weights, with an FP8
draft cache as the DSpark recipes set it.
"""

import copy
from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

HEAD_DIM = 128
BLOCK_SIZE = 128
NUM_BLOCKS = 8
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


@pytest.mark.parametrize("backend", ["auto", "ROCM_ATTN", "TRITON_ATTN"])
@pytest.mark.parametrize("context_len", [133, 247, 700])
def test_draft_block_attends_over_stored_kv(dist_init, backend, context_len):
    from transformers import MiniMaxM3VLTextConfig

    from vllm import _custom_ops as ops
    from vllm.config import (
        AttentionConfig,
        CacheConfig,
        CompilationConfig,
        CUDAGraphMode,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.forward_context import set_forward_context
    from vllm.models.minimax_m3.common.dspark import MiniMaxM3DSparkAttention
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        compute_layer_kv_cache_shape_bytes,
    )

    config = MiniMaxM3VLTextConfig(
        hidden_size=512,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=HEAD_DIM,
        max_position_embeddings=8192,
    )
    cache_config = CacheConfig(block_size=BLOCK_SIZE, cache_dtype="fp8")
    vllm_config = VllmConfig(
        cache_config=cache_config,
        attention_config=AttentionConfig(
            backend=None if backend == "auto" else AttentionBackendEnum[backend],
            use_non_causal=True,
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

    seq_len = context_len + QUERY_LEN
    # blocks in reverse order, so that a slot is not its own position
    block_table = torch.arange(NUM_BLOCKS - 1, -1, -1, device="cuda", dtype=torch.int32)
    positions = torch.arange(seq_len, device="cuda")
    slots = block_table[positions // BLOCK_SIZE].long() * BLOCK_SIZE + (
        positions % BLOCK_SIZE
    )
    context_slots, query_slots = slots[:context_len], slots[context_len:]
    query_positions = positions[context_len:]

    hidden = torch.randn(
        QUERY_LEN, config.hidden_size, device="cuda", dtype=torch.bfloat16
    )
    context_k = torch.randn(
        context_len, kv_heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16
    )
    context_v = torch.randn_like(context_k)

    query_start_loc = torch.tensor([0, QUERY_LEN], dtype=torch.int32)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32)
    # A metadata builder may size itself from the model config; this layer
    # has no model around it.
    builder_config = copy.copy(vllm_config)
    builder_config.model_config = SimpleNamespace(
        get_num_attention_heads=lambda *_: heads,
        get_num_kv_heads=lambda *_: kv_heads,
        get_head_size=lambda: HEAD_DIM,
        dtype=torch.bfloat16,
        rswa_window=None,
    )
    with set_current_vllm_config(vllm_config):
        builder = layer.attn_backend.get_builder_cls()(
            spec, [layer.layer_name], builder_config, torch.device("cuda")
        )
    metadata = builder.build(
        common_prefix_len=0,
        common_attn_metadata=CommonAttentionMetadata(
            query_start_loc=query_start_loc.cuda(),
            query_start_loc_cpu=query_start_loc,
            seq_lens=seq_lens.cuda(),
            seq_lens_cpu_upper_bound=seq_lens,
            num_reqs=1,
            num_actual_tokens=QUERY_LEN,
            max_query_len=QUERY_LEN,
            max_seq_len=seq_len,
            block_table_tensor=block_table[None, : (seq_len - 1) // BLOCK_SIZE + 1],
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
            out = attn(query_positions, hidden)

        qkv, _ = attn.qkv_proj(hidden)
        ops.fused_minimax_m3_qknorm_rope_kv_insert(
            qkv,
            attn.q_norm.weight,
            attn.k_norm.weight,
            attn.rotary_emb.cos_sin_cache,
            query_positions,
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
    # The FP8 rounding of the query and of the stored K/V puts a correct
    # backend within 0.05 of the reference. The worst row of a block that
    # attends over K/V other than its own is off by more than 0.15.
    assert error.max() < 0.1, (
        f"{layer.attn_backend.get_name()}: draft block attention is off the "
        f"reference by {[round(e, 3) for e in error.tolist()]} (relative, per row)"
    )
