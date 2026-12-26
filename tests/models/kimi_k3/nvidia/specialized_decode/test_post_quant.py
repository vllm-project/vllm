# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check EP48 post-attention packing and the shared-expert fallback on CPU."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest


def test_prepare_post_quant(monkeypatch):
    from vllm.model_executor.kernels.linear.mxfp8 import flashinfer
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
    from vllm.models.kimi_k3.nvidia.ops import k31_attnres_q
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import hybrid

    class Kernel:
        def input_quant_key(self):
            return kMxfp8Dynamic

    monkeypatch.setattr(flashinfer, "FlashInferCutedslMxfp8LinearKernel", Kernel)
    monkeypatch.setattr(hybrid, "_TPMOE_SIDE", True)
    monkeypatch.setattr(hybrid, "_TPMOE_CHECK", 0)
    monkeypatch.setattr(hybrid, "_fold_parallel", lambda rt: True)
    monkeypatch.setattr(hybrid, "_gb300_hybrid", lambda rt, dp: dp == (6,))
    monkeypatch.setattr(k31_attnres_q, "ready", lambda *args: True)

    def module():
        gate = NS(n=1536, k=7168, kernel=Kernel(), layer=NS())
        return NS(mx=True, tp=8, mx_gate_up=gate)

    def layer():
        norm = NS(variance_epsilon=1e-6)
        experts = NS(weight_format=NS(name="nvfp4"))
        return NS(
            is_moe_layer=True,
            mlp=NS(use_mega_moe=True, experts=experts),
            use_attn_res=True,
            is_block_write_layer=False,
            prev_valid_blocks=1,
            mlp_res_norm=norm,
            post_attention_layernorm=norm,
        )

    modules = {i: module() for i in range(92)}
    rows = tuple(range(8, 129, 8))
    rt = NS(
        q=5, device=0, layers=[layer() for _ in modules], kda_quant_rows=rows, wide=rows
    )
    prepare = hybrid._prepare_post_quant
    assert not prepare(rt, modules)
    rt.q = 8
    rt.layers[-1].mlp.experts.weight_format.name = "mxfp4"
    assert not prepare(rt, modules)
    rt.layers[-1].mlp.experts.weight_format.name = "nvfp4"
    modules[91].mx_gate_up.k = 3584
    assert not prepare(rt, modules)
    assert not hasattr(modules[0].mx_gate_up.layer, "_input_quant_key")
    modules[91].mx_gate_up.k = 7168
    expected = set(hybrid._POST_QUANT_FIRST) | set(hybrid._POST_QUANT_LAST)
    assert expected and set(prepare(rt, modules)) == expected
    assert all(
        m.mx_gate_up.layer._input_quant_key == kMxfp8Dynamic for m in modules.values()
    )

    rt.q = 6
    rt.kda_quant_rows = rt.wide = tuple(range(6, 97, 6))
    enabled = set(hybrid._POST_K5_ROWS)
    assert enabled == {72, 84, 96}
    assert set(prepare(rt, modules)) == enabled
    rt.wide = tuple(set(rt.wide) - enabled)
    assert not prepare(rt, modules)


@pytest.mark.parametrize("write_block", [False, True])
def test_post_quant_shared_input(write_block):
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import hybrid

    hidden, residual, prefix, normalized, packed = (object() for _ in range(5))
    layer = NS(
        use_attn_res=True,
        is_block_write_layer=write_block,
        mlp_res_norm=object(),
        mlp_res_proj=object(),
        post_attention_layernorm=object(),
        prev_valid_blocks=2,
        _k31_ar_fused=Mock(return_value=(normalized, packed)),
    )
    gate = Mock(return_value=object())
    module = NS(
        mx=True,
        mx_gate_up=gate,
        shared_quant_rows=(),
        act=lambda x: x,
        mx_down=lambda x: x,
    )
    assert hybrid._post_quant(layer, module, hidden, residual, None) is None
    result = hybrid._post_quant(layer, module, hidden, residual, prefix)
    if write_block:
        assert result is None
        layer._k31_ar_fused.assert_not_called()
    else:
        layer._k31_ar_fused.assert_called_once_with(
            prefix,
            hidden,
            residual,
            layer.mlp_res_norm,
            layer.mlp_res_proj,
            layer.post_attention_layernorm,
            2,
            -1,
            True,
            gate.layer,
        )
        assert result == (normalized, packed)
    hybrid.TpSharedMoe.shared(
        module, normalized, shared_input=None if result is None else result[1]
    )
    gate.assert_called_once_with(normalized if write_block else packed)


def test_k5_padded_post(monkeypatch):
    import torch

    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
    from vllm.models.kimi_k3.nvidia.ops import k31_attnres_q
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import hybrid

    norm = NS(variance_epsilon=1e-6, weight=object())
    layer = NS(
        use_attn_res=True,
        is_block_write_layer=False,
        prev_valid_blocks=2,
        mlp_res_norm=norm,
        post_attention_layernorm=norm,
        mlp_res_proj=NS(weight=Mock()),
    )
    module = NS(mx_gate_up=NS(layer=NS(_input_quant_key=kMxfp8Dynamic)))
    prefix = torch.empty((84, 7168), dtype=torch.bfloat16)
    pbuf = prefix.new_zeros((88, 7168))
    scratch = hybrid._pad5_scratch(pbuf)
    op = Mock()
    monkeypatch.setattr(torch.ops._C, "kimi_k3_attn_res_mxfp8", op, raising=False)
    monkeypatch.setattr(k31_attnres_q, "supported", lambda *args: True)
    monkeypatch.setattr(k31_attnres_q, "ready", lambda *args: False)
    args = layer, module, object(), object(), prefix, scratch
    assert hybrid._pad5_post(*args) is None
    op.assert_not_called()
    monkeypatch.setattr(k31_attnres_q, "ready", lambda *args: True)
    layer.is_block_write_layer = True
    assert hybrid._pad5_post(*args) is None
    op.assert_not_called()
    layer.is_block_write_layer = False
    out, packed = hybrid._pad5_post(*args)
    assert out.shape == prefix.shape and out.data_ptr() == pbuf.data_ptr()
    assert packed.orig_shape == packed.data.shape == pbuf.shape
    assert packed.data.data_ptr() == scratch[1].data_ptr()
    assert packed.scale is scratch[2]
    assert packed.quant_key == kMxfp8Dynamic
    assert not scratch[1][84:].any()
    assert op.call_count == 1
