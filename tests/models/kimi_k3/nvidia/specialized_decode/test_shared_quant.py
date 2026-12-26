# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check hybrid shared-expert dispatch without launching the CUDA kernel."""

from types import SimpleNamespace as NS

import pytest


@pytest.mark.parametrize("q", [6, 8])
@pytest.mark.parametrize("available", [False, True])
def test_shared_quant_dispatch(monkeypatch, q, available):
    from vllm.model_executor.kernels.linear.mxfp8 import flashinfer
    from vllm.model_executor.layers import activation
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe import shared_quant
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import hybrid

    class Gate:
        n = 1536

        def __call__(self, x):
            return x + 1

    class Activation:
        beta, linear_beta = 4.0, 25.0

        def __call__(self, x):
            return x * 2

    class Down:
        k = 768

        def __call__(self, x):
            return x + 3

    class Kernel:
        pass

    monkeypatch.setattr(flashinfer, "FlashInferCutedslMxfp8LinearKernel", Kernel)
    monkeypatch.setattr(activation, "SituAndMul", Activation)

    def pack(h):
        return h * 3 if h > 0 else None

    monkeypatch.setattr(shared_quant, "prepare", lambda: pack if available else None)
    monkeypatch.setattr(hybrid, "_fold_parallel", lambda rt: True)
    monkeypatch.setattr(hybrid, "_gb300_hybrid", lambda rt, dp: rt.dp in dp)
    experts = NS(weight_format=NS(name="nvfp4"))
    layer = NS(is_moe_layer=True, mlp=NS(use_mega_moe=True, experts=experts))
    rt = NS(q=q, wide=range(q, 17 * q, q), layers=[layer] * 92, dp=6)
    m = hybrid.TpSharedMoe.__new__(hybrid.TpSharedMoe)
    m.mx, m.tp, m.act = True, 8, Activation()
    m.mx_gate_up, m.mx_down = Gate(), Down()
    m.mx_down.kernel = Kernel()
    m.wide_px_rows = (78,)
    m.fold_query_length = q
    m.fold = NS(tags=object())
    m.wide_tag_rows = (72, 84)
    m.shared_quant_rows = ()
    m.shared_quant = None
    modules = dict.fromkeys(range(92), m)

    for obj, attr, invalid in (
        (rt, "dp", 8),
        (m.mx_down, "kernel", None),
        (m.mx_down, "k", 1536),
        (m.act, "linear_beta", 0),
        (experts.weight_format, "name", "mxfp4"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, attr, invalid)
            hybrid._prepare_shared_quant(rt, modules)
            assert not m.shared_quant_rows

    if q == 6:
        for obj, attr, value in (
            (m, "wide_px_rows", ()),
            (m, "fold_query_length", 8),
            (m.fold, "tags", None),
        ):
            with monkeypatch.context() as patch:
                patch.setattr(obj, attr, value)
                hybrid._prepare_shared_quant(rt, modules)
                assert not m.shared_quant_rows
                assert m.wide_tag_rows == (72, 84)

    hybrid._prepare_shared_quant(rt, modules)
    hybrid._prepare_shared_quant(rt, modules)
    assert m.wide_tag_rows == ((72, 84, 78) if available and q == 6 else (72, 84))
    for b in range(1, 17):
        use = available and (b == 13 if q == 6 else b in (10, 11, 12, 14, 15, 16))
        assert m.shared(1, logical=b * q) == (9 if use else 7)
        assert m.shared(-2, logical=b * q) == 1
    assert m.shared(1) == 7
