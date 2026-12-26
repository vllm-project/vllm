# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EP48 folded scale storage and cross-rank fallback, without GPU kernels."""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm.model_executor.layers.fused_moe import deep_gemm_mega_moe as mm


def experts():
    # Bypass the production constructor, which provisions GPU workspace.
    cls = mm.DeepGemmMegaMoEExperts
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.num_local_experts = 19
    layer.localized = False
    layer.ckpt_scales = False
    for name, width in (("w13", 128), ("w2", 64)):
        words = torch.arange(19 * 4 * width).byte().reshape(19, 4, width)
        scales = mm._k31_expand_wsf(words.transpose(1, 2), 2)
        for suffix, tensor in (
            ("weight", torch.arange(19).reshape(19, 1)),
            ("weight_scale", scales),
        ):
            layer.register_parameter(
                f"{name}_{suffix}", torch.nn.Parameter(tensor, requires_grad=False)
            )
    return layer


def test_ep48_scales_follow_experts_and_preserve_graph_storage():
    layer = experts()
    original = set(layer.state_dict())
    layer._k31_refresh_fold_e4()
    assert set(layer.state_dict()) == original
    views = layer.get_expert_weights()
    assert len(views) == 6
    addresses = [v.data_ptr() for v in views]

    def check():
        for key in ("w13", "w2"):
            weight, sf = layer._k31_fold_weights(key, False)
            other, codes = layer._k31_fold_weights(key, True)
            assert weight is other
            assert sf is getattr(layer, key + "_weight_scale")
            assert codes.stride(1) == 1
            assert torch.equal(mm._k31_expand_wsf(codes, 2), sf)

    check()
    for v in views:
        v.copy_(v.flip(0))
    check()
    layer.w13_weight_scale.zero_()
    layer._k31_refresh_fold_e4()
    check()
    assert addresses == [v.data_ptr() for v in layer.get_expert_weights()]
    saved = [v.clone() for v in views[-2:]]
    layer.w13_weight_scale.fill_(0x08080808)
    layer.w2_weight_scale[0, 0, 0] = 1
    with pytest.raises(ValueError):
        layer._k31_refresh_fold_e4()
    assert all(torch.equal(v, copy) for v, copy in zip(views[-2:], saved))


@pytest.mark.parametrize("failure", [None, "peer", "local", "header", "oom"])
def test_ep48_scale_agreement(monkeypatch, failure):
    from vllm import distributed
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import hybrid

    q, eligible = next(iter(hybrid._EP48_E4_ROWS.items()))
    rows = (eligible[0],)
    runtime = NS(q=q, device="cpu", wide=rows)
    group = NS(world_size=48, device_group=object())
    monkeypatch.setattr(distributed, "get_ep_group", lambda: group)
    monkeypatch.setattr(hybrid, "_PXS", True)
    monkeypatch.setattr(hybrid, "_gb300_hybrid", lambda rt, dp: True)
    monkeypatch.setattr(mm, "_k31_wsf_supported", lambda: None)
    monkeypatch.setattr(mm, "_k31_has_striped_header", lambda: failure != "header")
    voted = []

    def reduce(flag, op, group):
        voted.append(flag.item())
        assert op == torch.distributed.ReduceOp.MIN
        if failure == "peer":
            flag.zero_()

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    modules = {}
    for i in range(92):
        e = experts()
        e.weight_format = NS(name="nvfp4")
        e.shared_spec = None
        modules[i] = NS(
            mx=True, m1=True, fold=NS(part=448), moe=NS(experts=e), e4_rows=()
        )
    if failure == "local":
        modules[17].moe.experts.w2_weight_scale[0, 0, 0] = 1
    if failure == "oom":
        def fail():
            raise torch.OutOfMemoryError()

        monkeypatch.setattr(modules[17].moe.experts, "_k31_refresh_fold_e4", fail)
    hybrid._prepare_fold_scales(runtime, modules, NS(data_parallel_size=6))
    assert voted == [int(failure not in ("header", "local", "oom"))]
    for layer in modules.values():
        assert layer.e4_rows == (rows if failure is None else ())
        assert len(layer.moe.experts.get_expert_weights()) == (6 if failure is None else 4)
