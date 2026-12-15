# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP6 routed experts on aiter's FlyDSL MXFP6 MoE (gfx950).

CPU tests: scheme parsing and expert selection. GPU tests (ROCm gfx950 with an
aiter that has `flydsl_mxfp6_moe`): every weight x activation combination against
a pure-torch reference (tests/kernels/mx_reference.py).
"""

from types import SimpleNamespace

import pytest
import torch

from tests.kernels.moe.utils import make_dummy_moe_config
from tests.kernels.mx_reference import (
    dequant_weight,
    quant_dequant_act,
    random_packed_weight,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import ocp_mx_moe_quant_config
from vllm.model_executor.layers.fused_moe.experts.rocm_mxfp6_moe import (
    RocmMxfp6Experts,
    flydsl_mxfp6_moe_unavailable_reason,
)
from vllm.model_executor.layers.quantization.quark.quark_moe import (
    QuarkOCP_MX_MoEMethod,
)
from vllm.model_executor.layers.quantization.utils.ocp_mx_utils import (
    OCP_MX_FP6_MOE_SCHEMES,
    OCP_MX_Scheme,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp4Dynamic,
    kMxfp4Static,
    kMxfp6E2M3Dynamic,
    kMxfp6E2M3Static,
    kMxfp6E3M2Dynamic,
    kMxfp6E3M2Static,
    kMxfp8Dynamic,
)

W_DTYPES = {"mxfp4": "e2m1", "mxfp6_e2m3": "e2m3", "mxfp6_e3m2": "e3m2"}
A_DTYPES = {"mxfp6_e2m3": "e2m3", "mxfp6_e3m2": "e3m2", "mxfp8_e4m3": "e4m3"}

FLYDSL_UNAVAILABLE = flydsl_mxfp6_moe_unavailable_reason()
requires_flydsl = pytest.mark.skipif(
    FLYDSL_UNAVAILABLE is not None,
    reason=f"FlyDSL MXFP6 MoE unavailable: {FLYDSL_UNAVAILABLE}",
)


@pytest.mark.cpu_test
@pytest.mark.parametrize("w", list(W_DTYPES))
@pytest.mark.parametrize("a", list(A_DTYPES))
def test_scheme_parsing(w, a):
    scheme = OCP_MX_Scheme.from_quant_dtype(a, w)
    has_fp6 = w != "mxfp4" or a != "mxfp8_e4m3"
    if w == "mxfp4" and a == "mxfp8_e4m3":
        assert scheme is None  # W4A8 with MXFP8 activations: no scheme, no fp6
    else:
        assert scheme is not None
        assert has_fp6
        assert scheme in OCP_MX_FP6_MOE_SCHEMES
        assert scheme == f"{'w_' + w}_a_{a.replace('mxfp8_e4m3', 'mxfp8')}"


@pytest.mark.cpu_test
def test_existing_schemes_unchanged():
    S = OCP_MX_Scheme
    assert S.from_quant_dtype("mxfp4", "mxfp4") == S.w_mxfp4_a_mxfp4
    assert S.from_quant_dtype("fp8", "mxfp4") == S.w_mxfp4_a_fp8
    assert S.from_quant_dtype(None, "mxfp6_e2m3") == S.w_mxfp6_e2m3
    assert S.from_quant_dtype("fp8", "mxfp6_e3m2") == S.w_mxfp6_e3m2_a_fp8
    # W4A4, W4A8, weight-only and per-tensor fp8 schemes keep their own paths
    for s in (
        S.w_mxfp4,
        S.w_mxfp4_a_mxfp4,
        S.w_mxfp4_a_fp8,
        S.w_mxfp6_e2m3,
        S.w_mxfp6_e3m2_a_fp8,
    ):
        assert s not in OCP_MX_FP6_MOE_SCHEMES


@pytest.mark.cpu_test
def test_quant_scheme_truth_table():
    weights = [kMxfp4Static, kMxfp6E2M3Static, kMxfp6E3M2Static]
    acts = [kMxfp4Dynamic, kMxfp6E2M3Dynamic, kMxfp6E3M2Dynamic, kMxfp8Dynamic, None]
    supported = RocmMxfp6Experts._supports_quant_scheme
    for w in weights:
        for a in acts:
            expect = a in (kMxfp6E2M3Dynamic, kMxfp6E3M2Dynamic, kMxfp8Dynamic) and (
                w != kMxfp4Static or a != kMxfp8Dynamic
            )
            assert supported(w, a) == expect, (w, a)


def _selection_self(scheme, act_key):
    return SimpleNamespace(
        ocp_mx_scheme=OCP_MX_Scheme(scheme), activation_quant_key=act_key
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "scheme", ["w_mxfp6_e2m3", "w_mxfp6_e3m2", "w_mxfp6_e2m3_a_fp8"]
)
def test_selection_rejects_weight_only_and_per_tensor_fp8(scheme):
    moe = SimpleNamespace(moe_backend="auto")
    with pytest.raises(NotImplementedError, match="MX activation"):
        QuarkOCP_MX_MoEMethod._select_rocm_mxfp6_experts(
            _selection_self(scheme, None), moe, kMxfp6E2M3Static
        )


@pytest.mark.cpu_test
def test_selection_leaves_schemes_without_fp6_alone():
    moe = SimpleNamespace(moe_backend="auto")
    me = _selection_self("w_mxfp4_a_mxfp4", kMxfp4Dynamic)
    me.experts_cls = None
    QuarkOCP_MX_MoEMethod._select_rocm_mxfp6_experts(me, moe, kMxfp4Static)
    assert me.experts_cls is None


@pytest.mark.cpu_test
def test_selection_errors_name_the_reason(monkeypatch):
    me = _selection_self("w_mxfp4_a_mxfp6_e2m3", kMxfp6E2M3Dynamic)
    with pytest.raises(ValueError, match="moe_backend='triton'"):
        QuarkOCP_MX_MoEMethod._select_rocm_mxfp6_experts(
            me, SimpleNamespace(moe_backend="triton"), kMxfp4Static
        )
    import vllm.model_executor.layers.fused_moe.experts.rocm_mxfp6_moe as mod

    monkeypatch.setattr(
        mod, "flydsl_mxfp6_moe_unavailable_reason", lambda: "no flydsl_mxfp6_moe"
    )
    with pytest.raises(ValueError, match="no flydsl_mxfp6_moe"):
        QuarkOCP_MX_MoEMethod._select_rocm_mxfp6_experts(
            me, SimpleNamespace(moe_backend="aiter"), kMxfp4Static
        )


def _reference_moe(x, w13, w13s, w2, w2s, topk_w, topk_ids, w_fmt, a_fmt, alpha, limit):
    w13f = dequant_weight(w13, w13s, w_fmt)
    w2f = dequant_weight(w2, w2s, w_fmt)
    inter = w2f.shape[-1]
    xq = quant_dequant_act(x.float(), a_fmt)
    out = torch.zeros_like(xq)
    for t in range(x.shape[0]):
        for j in range(topk_ids.shape[1]):
            e = int(topk_ids[t, j])
            h = w13f[e] @ xq[t]
            gate, up = h[:inter].clamp(max=limit), h[inter:].clamp(-limit, limit)
            act = (up + 1.0) * gate * torch.sigmoid(alpha * gate)
            act = quant_dequant_act(act, a_fmt)
            out[t] += topk_w[t, j].float() * (w2f[e] @ act)
    return out


@requires_flydsl
@pytest.mark.parametrize("w_dtype", list(W_DTYPES))
@pytest.mark.parametrize("a_dtype", list(A_DTYPES))
@pytest.mark.parametrize("num_tokens", [1, 7, 64])
def test_flydsl_mxfp6_moe_matches_reference(w_dtype, a_dtype, num_tokens):
    if w_dtype == "mxfp4" and a_dtype == "mxfp8_e4m3":
        pytest.skip("no MXFP6 operand: not a FlyDSL MXFP6 scheme")
    torch.manual_seed(0)
    dev = "cuda"
    E, topk, H, inter = 16, 4, 512, 256
    alpha, limit = 1.702, 7.0
    w_fmt, a_fmt = W_DTYPES[w_dtype], A_DTYPES[a_dtype]
    w13, w13s = random_packed_weight((E, 2 * inter), H, w_fmt, dev)
    w2, w2s = random_packed_weight((E, H), inter, w_fmt, dev)
    x = torch.randn(num_tokens, H, dtype=torch.bfloat16, device=dev)
    topk_ids = torch.stack(
        [torch.randperm(E, device=dev)[:topk] for _ in range(num_tokens)]
    ).to(torch.int32)
    topk_w = torch.softmax(torch.randn(num_tokens, topk, device=dev), dim=-1)

    expected = _reference_moe(
        x, w13, w13s, w2, w2s, topk_w, topk_ids, w_fmt, a_fmt, alpha, limit
    )

    layer = torch.nn.Module()
    for name, t in (
        ("w13_weight", w13),
        ("w13_weight_scale", w13s),
        ("w2_weight", w2),
        ("w2_weight_scale", w2s),
    ):
        layer.register_parameter(name, torch.nn.Parameter(t, requires_grad=False))
    quant_config = ocp_mx_moe_quant_config(
        quant_dtype=a_dtype,
        weight_dtype=w_dtype,
        w1_scale=w13s,
        w2_scale=w2s,
        gemm1_alpha=alpha,
        gemm1_beta=1.0,
        gemm1_clamp_limit=limit,
    )
    moe_config = make_dummy_moe_config(
        num_experts=E,
        experts_per_token=topk,
        hidden_dim=H,
        intermediate_size=inter,
        activation=MoEActivation.SWIGLUOAI_UNINTERLEAVE,
    )
    experts = RocmMxfp6Experts(moe_config, quant_config)
    experts.process_weights_after_loading(layer)
    output = torch.empty_like(x)
    experts.apply(
        output,
        x,
        layer.w13_weight,
        layer.w2_weight,
        topk_w,
        topk_ids,
        MoEActivation.SWIGLUOAI_UNINTERLEAVE,
        E,
        None,
        None,
        None,
        None,
        None,
        None,
        False,
    )
    rel = (output.float() - expected).norm() / expected.norm()
    assert rel < 5e-2, f"relative error {rel:.4f}"


@requires_flydsl
def test_flydsl_mxfp6_moe_rejects_unsupported_calls():
    torch.manual_seed(0)
    E, H, inter = 4, 256, 128
    quant_config = ocp_mx_moe_quant_config(
        quant_dtype="mxfp6_e2m3",
        weight_dtype="mxfp6_e2m3",
        w1_scale=torch.zeros(1),
        w2_scale=torch.zeros(1),
    )
    moe_config = make_dummy_moe_config(
        num_experts=E, hidden_dim=H, intermediate_size=inter
    )
    experts = RocmMxfp6Experts(moe_config, quant_config)
    x = torch.zeros(1, H, dtype=torch.bfloat16, device="cuda")
    ids = torch.zeros(1, 1, dtype=torch.int32, device="cuda")
    w = torch.zeros(1, device="cuda")
    with pytest.raises(NotImplementedError):
        experts.apply(
            x, x, w, w, w, ids, MoEActivation.SILU, E, ids, None, None, None, None,
            None, False,
        )  # fmt: skip
