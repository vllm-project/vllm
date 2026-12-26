# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checkpoint FP8 KV-cache scales must reach MiniMax-M3's sparse attention.

`MiniMaxM3SparseAttention` owns its KV cache (it is not `Attention`), so
its scales live at `<prefix>.self_attn.{k,v}_scale`.
"""

import pytest
import torch
from transformers import MiniMaxM3VLConfig

from tests.kernels.test_fused_minimax_m3_qknorm_rope_kv_insert import (
    apply_rope_neox_partial,
    assert_fp8_cache_close,
    gemma_rmsnorm,
)
from tests.quantization.utils import (
    is_quant_method_supported,
    load_model_without_vllm_runner,
)
from vllm import _custom_ops as ops
from vllm.config import AttentionConfig, CacheConfig
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader
from vllm.models.minimax_m3.nvidia.specialized_decode.stock import StockFront
from vllm.platforms import current_platform

QUANT_CONFIGS = {
    "compressed-tensors": {
        "quant_method": "compressed-tensors",
        "format": "dense",
        "config_groups": {},
        "kv_cache_scheme": {
            "num_bits": 8,
            "type": "float",
            "strategy": "tensor",
            "dynamic": False,
            "symmetric": True,
        },
    },
    "modelopt": {
        "quant_method": "modelopt",
        "quant_algo": "FP8",
        "kv_cache_quant_algo": "FP8",
        "exclude_modules": ["lm_head"],
    },
}

# How each exporter names the KV-cache scales of an attention layer.
SCALE_NAMES = {
    "compressed-tensors": ("{prefix}.k_scale", "{prefix}.v_scale"),
    "modelopt": ("{prefix}.k_proj.k_scale", "{prefix}.v_proj.v_scale"),
}


@pytest.mark.skipif(
    not is_quant_method_supported("fp8"),
    reason="FP8 is not supported on this GPU type.",
)
@pytest.mark.parametrize("fmt", ["compressed-tensors", "modelopt"])
def test_sparse_attention_loads_checkpoint_kv_scales(
    fmt, tmp_path, dist_init, workspace_init
):
    attn, _ = load_sparse_attention_with_kv_scales(tmp_path, fmt)

    assert attn._k_scale_float == 0.25
    assert attn._v_scale_float == 0.5


def load_sparse_attention_with_kv_scales(tmp_path, fmt):
    MiniMaxM3VLConfig(architectures=["MiniMaxM3SparseForCausalLM"]).save_pretrained(
        tmp_path
    )
    # Layers 0-2 use dense attention and layer 3 sparse attention.
    hf_overrides = {
        "text_config": {
            "num_hidden_layers": 4,
            "layer_types": ["full_attention"] * 3 + ["minimax_m3_sparse"],
            "mlp_layer_types": ["dense"] * 4,
            "hidden_size": 128,
            "dense_intermediate_size": 256,
            "num_attention_heads": 16,
            "num_key_value_heads": 1,
            "index_n_heads": 1,
            "max_position_embeddings": 1024,
            "vocab_size": 256,
            "bos_token_id": 1,
            "eos_token_id": 2,
        },
        "quantization_config": QUANT_CONFIGS[fmt],
    }
    model, vllm_config = load_model_without_vllm_runner(
        str(tmp_path),
        model_config_kwargs={"hf_overrides": hf_overrides, "max_model_len": 1024},
        vllm_config_kwargs={
            "cache_config": CacheConfig(cache_dtype="fp8"),
            "attention_config": AttentionConfig(indexer_kv_dtype="fp8"),
        },
        model_loader_cls=DummyModelLoader,
    )
    prefix = "model.layers.3.self_attn"
    attn = model.get_submodule(prefix)

    k_name, v_name = (n.format(prefix=prefix) for n in SCALE_NAMES[fmt])
    model.load_weights([(k_name, torch.tensor(0.25)), (v_name, torch.tensor(0.5))])
    # The model loader's post-load step for this module.
    assert isinstance(getattr(attn, "quant_method", None), BaseKVCacheMethod)
    attn.quant_method.process_weights_after_loading(attn)

    return attn, vllm_config


@pytest.mark.skipif(
    not current_platform.is_cuda() or not is_quant_method_supported("fp8"),
    reason="The MiniMax-M3 stock front needs the CUDA FP8 insert op.",
)
@pytest.mark.parametrize("rows", [8, 32])
def test_specialized_decode_stock_front_writes_scaled_kv(
    rows, tmp_path, dist_init, workspace_init
):
    attn, vllm_config = load_sparse_attention_with_kv_scales(tmp_path, "modelopt")
    index = attn.indexer.index_cache
    device, dtype = attn.q_norm.weight.device, attn.q_norm.weight.dtype
    block_size = vllm_config.cache_config.block_size
    blocks = (rows + block_size - 1) // block_size
    cache = torch.zeros(
        blocks,
        attn.num_kv_heads,
        block_size,
        2 * attn.head_dim,
        dtype=torch.uint8,
        device=device,
    )
    attn.bind_kv_cache(cache)
    index.bind_kv_cache(
        torch.zeros(
            blocks, 1, block_size, index.head_size, device=device, dtype=index.dtype
        )
    )
    slots = torch.arange(rows, device=device)
    qkv = torch.randn(
        rows,
        attn.q_size + 2 * attn.kv_size + attn.index_q_size + attn.idx_head_dim,
        dtype=dtype,
        device=device,
        generator=torch.Generator(device=device).manual_seed(0),
    )
    k, v = qkv[:, attn.q_size : attn.q_size + 2 * attn.kv_size].chunk(2, dim=-1)
    rope = attn.rotary_emb
    k = apply_rope_neox_partial(
        gemma_rmsnorm(
            k.reshape(rows, attn.num_kv_heads, attn.head_dim),
            attn.k_norm.weight,
            attn.k_norm.variance_epsilon,
        ),
        slots,
        rope.cos_sin_cache,
        rope.rotary_dim,
    )
    expected = torch.zeros_like(cache)
    k_cache, v_cache = expected.transpose(1, 2).split(attn.head_dim, dim=-1)
    ops.reshape_and_cache_flash(
        k,
        v.reshape(rows, attn.num_kv_heads, attn.head_dim),
        k_cache,
        v_cache,
        slots,
        "fp8",
        attn._k_scale,
        attn._v_scale,
    )
    with set_forward_context(
        None, vllm_config, slot_mapping={attn.layer_name: slots, index.prefix: slots}
    ):
        StockFront.run_qkv(attn, qkv, rows, dtype, slots)

    assert_fp8_cache_close(cache, expected)
