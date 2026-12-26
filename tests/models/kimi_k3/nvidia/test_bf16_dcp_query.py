# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check BF16 Kimi DCP traffic and the placement of the local FP8 conversion."""

from types import MethodType, SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.attention.mla_attention import MLAAttention


@pytest.mark.parametrize("size", [8, 16])
def test_dcp_communication_precedes_local_cast(size):
    bf16 = torch.bfloat16
    heads = 96 // size
    x = torch.zeros(2, heads, 192, dtype=bf16)
    x[0, 0, 128:136] = torch.tensor(
        [0.0, -0.0, 1.0625, 1.1875, -1.0625, -1.1875, 512.0, -512.0],
        dtype=bf16,
    )

    def exchange(q):
        assert q.dtype == bf16
        assert q.shape[1:] == (heads, 576)
        return torch.cat([q] * size, 1)

    def quantize(x, rope, scale):
        assert x.shape[1:] == (96, 576)
        assert x.dtype == bf16 and rope.shape[-1] == 0 and scale.item() == 1.0
        return x.float().clamp(-448, 448).to(torch.float8_e4m3fn)

    layer = SimpleNamespace(
        _quant_after_dcp_gather=True,
        use_shardq=True,
        use_pcp=False,
        _q_scale_float=1.0,
        _q_scale=torch.ones(1),
        dcp_manager=SimpleNamespace(query_dtype=bf16, query_gather=exchange),
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        kv_cache_dtype="fp8",
        kv_lora_rank=512,
        num_heads=heads,
        dcp_q_replicate=False,
        q_pad_num_heads=None,
        is_aiter_triton_fp4_bmm_enabled=False,
        is_aiter_triton_fp8_bmm_enabled=False,
        is_amx_bmm_enabled=False,
        _apply_lora_projection=lambda *a, **kw: None,
        W_UK_T=torch.zeros(heads, 128, 512, dtype=bf16),
        impl=SimpleNamespace(dcp_world_size=size, supports_quant_query_input=True),
        _decode_concat_quant_fp8_op=quantize,
    )
    layer._quantize_received_query = MethodType(
        MLAAttention._quantize_received_query, layer
    )
    prepare = MLAAttention._prepare_mqa_query
    # The same data is sent in BF16 through the regular DCP gather and
    # the ShardQ exchange. Only the gathered result is presented as FP8.
    shard = prepare(layer, x, qrep_decode=False, gather_query=False)
    assert isinstance(shard, torch.Tensor)
    assert shard.dtype == bf16 and torch.equal(shard[..., 512:], x[..., 128:])
    received = prepare(layer, x, qrep_decode=False)
    assert isinstance(received, torch.Tensor)
    expected = exchange(shard).float().clamp(-448, 448).to(torch.float8_e4m3fn)
    assert torch.equal(received.view(torch.uint8), expected.view(torch.uint8))
    layer.dcp_manager.query_dtype = torch.float8_e4m3fn
    with pytest.raises(RuntimeError, match="Unsupported native DCP"):
        prepare(layer, x, qrep_decode=False)
