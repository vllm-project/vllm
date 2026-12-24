# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The loop's routed-expert kernel against PyTorch and the stock TRTLLM-Gen MoE,
on weights prepared like the TRTLLM-Gen FP8 MoE path prepares them."""

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform

EXPERTS, HIDDEN, INTER, TOP_K, SCALE = 256, 6144, 512, 8, 2.5
LIMIT = float("inf")
FP8 = torch.float8_e4m3fn

pytestmark = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100), reason="Requires SM100"
)


def _quant(x, reciprocal=False, ue8m0=False):
    """FP8 per 128 along the last dim with scale amax / 448; `reciprocal`
    multiplies by 1 / scale and `ue8m0` rounds the scale up to a power of
    two, like per_token_group_quant_fp8."""
    blocks = x.float().unflatten(-1, (-1, 128))
    amax = blocks.abs().amax(-1).clamp_min(1e-10)
    scale = amax / torch.full_like(amax, 448.0)
    if ue8m0:
        scale = torch.exp2(torch.ceil(torch.log2(scale.clamp_min(1e-10))))
    scaled = (
        blocks * (1 / scale[..., None]) if reciprocal else blocks / scale[..., None]
    )
    return scaled.to(FP8).flatten(-2), scale


def _dequant(q, scale):
    return (q.float().unflatten(-1, (-1, 128)) * scale[..., None]).flatten(-2)


def _weight(w, s):
    """[N, K] FP8 with [N / 128, K / 128] block scales."""
    return w.float() * s.repeat_interleave(128, 0).repeat_interleave(128, 1)


def _route(logits, bias):
    scores = logits.float().sigmoid()
    ids = (scores + bias).topk(TOP_K, dim=-1).indices
    weights = scores.gather(1, ids)
    return ids, weights / weights.sum(-1, keepdim=True) * SCALE


def _weights(g):
    """Routed experts ([up; gate] w31 and w2 with FP32 block scales) and their
    TRTLLM-Gen copies."""
    from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
        _shuffle_deepseek_fp8_moe_weights,
        swap_w13_to_w31,
    )

    def randn(*shape):
        return torch.randn(*shape, generator=g, device="cuda")

    def scales(*shape):
        return torch.rand(*shape, generator=g, device="cuda") * 0.02

    w13 = (randn(EXPERTS, 2 * INTER, HIDDEN) * 0.5).to(FP8)  # [gate; up]
    w13_s = scales(EXPERTS, 2 * INTER // 128, HIDDEN // 128)
    w2 = (randn(EXPERTS, HIDDEN, INTER) * 0.5).to(FP8)
    w2_s = scales(EXPERTS, HIDDEN // 128, INTER // 128)
    w31, w31_s = swap_w13_to_w31(w13), swap_w13_to_w31(w13_s)
    w31_trtllm, w2_trtllm = _shuffle_deepseek_fp8_moe_weights(w31, w2)
    return {
        "routed": (w31, w31_s, w2, w2_s),
        "trtllm": (w31_trtllm, w31_s, w2_trtllm, w2_s),
    }


@pytest.mark.parametrize("tokens", [1, 2])
def test_loop_mega_moe_matches_reference(tokens):
    """Routing, activation quant and both expert GEMMs against PyTorch."""
    from vllm.models.glm_loop.nvidia.ops.mega_moe import MegaExperts

    g = torch.Generator(device="cuda").manual_seed(tokens)
    w = _weights(g)
    mega = MegaExperts(*w["trtllm"], TOP_K, LIMIT, SCALE, True)
    x = torch.randn(tokens, HIDDEN, generator=g, device="cuda").bfloat16()
    logits = torch.randn(tokens, EXPERTS, generator=g, device="cuda")
    bias = torch.randn(EXPERTS, generator=g, device="cuda") * 0.1
    out, ids, weights = mega(x, logits, bias)

    ref_ids, ref_weights = _route(logits, bias)
    order, ref_order = ids.long().sort(-1), ref_ids.sort(-1)
    assert torch.equal(order.values, ref_order.values)
    torch.testing.assert_close(
        weights.gather(1, order.indices),
        ref_weights.gather(1, ref_order.indices),
        atol=0,
        rtol=1e-5,
    )

    xq = _dequant(*_quant(x, reciprocal=True, ue8m0=True))

    def expert(w31, w31_s, w2, w2_s, token: int):
        up, gate = (_weight(w31, w31_s) @ xq[token]).split(INTER)
        act = F.silu(gate.clamp(max=LIMIT)) * up.clamp(-LIMIT, LIMIT)
        return _weight(w2, w2_s) @ _dequant(*_quant(act))

    w31, w31_s, w2, w2_s = w["routed"]
    ref = torch.stack(
        [
            expert(w31[e], w31_s[e], w2[e], w2_s[e], t)
            for t in range(tokens)
            for e in ids[t].tolist()
        ]
    )
    # BF16 outputs; rare FP8 rounding flips of the hidden move a few elements.
    torch.testing.assert_close(out.float(), ref, atol=5e-3 * ref.abs().max(), rtol=0)


@pytest.mark.parametrize("tokens", [1, 2])
def test_loop_moe_finalize_sums_routes_in_fp32(tokens):
    """The routes weighted and summed with the shared expert in FP32, rounded
    once to BF16."""
    from vllm.models.glm_loop.nvidia.ops.mega_moe import finalize

    g = torch.Generator(device="cuda").manual_seed(tokens)
    rows = torch.randn(tokens * TOP_K, HIDDEN, generator=g, device="cuda").bfloat16()
    weights = torch.rand(tokens, TOP_K, generator=g, device="cuda")
    shared = torch.randn(tokens, HIDDEN, generator=g, device="cuda").bfloat16()
    out = finalize(rows, weights, shared)
    routes = rows.double().view(tokens, TOP_K, HIDDEN) * weights.double()[..., None]
    expected = routes.sum(1) + shared.double()
    # FP32 sums rounded once: within half a BF16 ulp plus FP32 noise.
    torch.testing.assert_close(out.double(), expected, rtol=2**-8, atol=1e-6)


def _errors(value, ref):
    """Median, p99 and max absolute error."""
    err = (value.double() - ref).abs().flatten()
    return [err.median().item(), err.quantile(0.99).item(), err.max().item()]


def _mlp(w31, w31_s, w2, w2_s, x):
    """FP64 expert MLP of FP8 (UE8M0) tokens with the hidden rounded to FP8 per
    128, as TRTLLM-Gen does."""
    x = _dequant(*_quant(x, ue8m0=True)).double()
    up, gate = (x @ _weight(w31, w31_s).double().t()).split(INTER, dim=-1)
    act = F.silu(gate) * up
    act = _dequant(*_quant(act)).double()
    return act @ _weight(w2, w2_s).double().t()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_loop_mega_moe_error_within_stock(seed):
    """Routed experts of two tokens: the kernel's error against FP64 (median,
    p99, max) is no larger than TRTLLM-Gen's, both summed over routes in FP32."""
    from flashinfer.fused_moe import (
        Fp8QuantizationType,
        WeightLayout,
        trtllm_fp8_block_scale_moe,
    )
    from flashinfer.fused_moe.core import RoutingMethodType

    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
    )
    from vllm.models.glm_loop.nvidia.ops.mega_moe import MegaExperts

    tokens = 2
    g = torch.Generator(device="cuda").manual_seed(100 + seed)
    w = _weights(g)
    x = torch.randn(tokens, HIDDEN, generator=g, device="cuda").bfloat16()
    logits = torch.randn(tokens, EXPERTS, generator=g, device="cuda")
    bias = torch.randn(EXPERTS, generator=g, device="cuda") * 0.1

    mega = MegaExperts(*w["trtllm"], TOP_K, LIMIT, SCALE, True)
    rows, _, weights = mega(x, logits, bias)
    ours = (rows.float().view(tokens, TOP_K, HIDDEN) * weights[..., None]).sum(1)

    q, q_scale = per_token_group_quant_fp8(
        x, 128, column_major_scales=False, use_ue8m0=True
    )
    w31, w31_s, w2, w2_s = w["trtllm"]
    stock_rows, stock_weights, permute = trtllm_fp8_block_scale_moe(
        routing_logits=logits, routing_bias=bias, hidden_states=q,
        hidden_states_scale=q_scale.t().contiguous(), gemm1_weights=w31,
        gemm1_weights_scale=w31_s, gemm2_weights=w2, gemm2_weights_scale=w2_s,
        num_experts=EXPERTS, top_k=TOP_K, n_group=1, topk_group=1,
        intermediate_size=INTER, local_expert_offset=0, local_num_experts=EXPERTS,
        routed_scaling_factor=SCALE,
        routing_method_type=RoutingMethodType.DeepSeekV3, use_shuffled_weight=True,
        weight_layout=WeightLayout.BlockMajorK,
        fp8_quantization_type=Fp8QuantizationType.DeepSeekFp8, do_finalize=False,
    )  # fmt: skip
    stock_rows = stock_rows.float()[permute.long().view(tokens, TOP_K)]
    stock = (stock_rows * stock_weights.float().view(tokens, TOP_K, 1)).sum(1)

    ids, ref_weights = _route(logits, bias)
    ref = torch.zeros(tokens, HIDDEN, dtype=torch.float64, device="cuda")
    w31, w31_s, w2, w2_s = w["routed"]
    for t in range(tokens):
        for k, e in enumerate(ids[t].tolist()):
            row = _mlp(w31[e], w31_s[e], w2[e], w2_s[e], x[t : t + 1])[0]
            ref[t] += ref_weights[t, k].double() * row
    ours_error, stock_error = _errors(ours, ref), _errors(stock, ref)
    assert all(o <= s for o, s in zip(ours_error, stock_error)), (
        ours_error,
        stock_error,
    )


@pytest.mark.parametrize("tokens", [1, 37, 300])
def test_loop_quant_moe_input_matches_both_stock_quants(tokens):
    """One quantization of the MoE input gives the codes and scales of both
    stock quantizers: the TRTLLM-Gen input's and the shared expert's."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
        per_token_group_quant_fp8_packed_for_deepgemm,
    )
    from vllm.models.glm_loop.common.ops.kernels import quant_moe_input

    g = torch.Generator(device="cuda").manual_seed(tokens)
    x = torch.randn(tokens, HIDDEN, generator=g, device="cuda") * 3
    x[0, :128] *= 1e-6  # a tiny group
    x = x.bfloat16()
    codes, scale, words = quant_moe_input(x)
    ref_codes, ref_scale = per_token_group_quant_fp8(
        x, 128, column_major_scales=True, use_ue8m0=True
    )
    packed_codes, packed_words = per_token_group_quant_fp8_packed_for_deepgemm(
        x, 128, use_ue8m0=True
    )
    assert torch.equal(codes.view(torch.uint8), ref_codes.view(torch.uint8))
    assert torch.equal(codes.view(torch.uint8), packed_codes.view(torch.uint8))
    assert torch.equal(scale, ref_scale.t())
    assert words.stride() == packed_words.stride()
    assert torch.equal(words, packed_words)


@pytest.mark.parametrize("seed", [0, 1])
def test_loop_finalize_routes_within_stock(seed):
    """Routes finalized with the shared output in FP32 and rounded once err
    against FP64 no more than TRTLLM-Gen's finalize followed by a BF16 add."""
    from flashinfer.fused_moe import (
        Fp8QuantizationType,
        WeightLayout,
        trtllm_fp8_block_scale_moe,
    )
    from flashinfer.fused_moe.core import RoutingMethodType

    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
    )
    from vllm.models.glm_loop.common.ops.kernels import finalize_routes

    tokens = 64
    g = torch.Generator(device="cuda").manual_seed(200 + seed)
    w = _weights(g)
    x = torch.randn(tokens, HIDDEN, generator=g, device="cuda").bfloat16()
    logits = torch.randn(tokens, EXPERTS, generator=g, device="cuda")
    bias = torch.randn(EXPERTS, generator=g, device="cuda") * 0.1
    shared = torch.randn(tokens, HIDDEN, generator=g, device="cuda").bfloat16()
    q, q_scale = per_token_group_quant_fp8(
        x, 128, column_major_scales=True, use_ue8m0=True
    )
    w31, w31_s, w2, w2_s = w["trtllm"]

    def moe(do_finalize):
        # The unfinalized call gets a finalized-shape output, as the loop's MoE
        # passes it (the autotuner keys tactics on its shape).
        output = torch.empty(tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")
        return trtllm_fp8_block_scale_moe(output=output,
            routing_logits=logits, routing_bias=bias, hidden_states=q,
            hidden_states_scale=q_scale.t(), gemm1_weights=w31,
            gemm1_weights_scale=w31_s, gemm2_weights=w2, gemm2_weights_scale=w2_s,
            num_experts=EXPERTS, top_k=TOP_K, n_group=1, topk_group=1,
            intermediate_size=INTER, local_expert_offset=0,
            local_num_experts=EXPERTS, routed_scaling_factor=SCALE,
            routing_method_type=RoutingMethodType.DeepSeekV3,
            use_shuffled_weight=True, weight_layout=WeightLayout.BlockMajorK,
            fp8_quantization_type=Fp8QuantizationType.DeepSeekFp8,
            do_finalize=do_finalize,
        )  # fmt: skip

    rows, weights, permute = moe(False)
    weights, permute = weights.view(tokens, TOP_K), permute.view(tokens, TOP_K)
    ours = finalize_routes(rows, permute, weights, shared)
    stock = moe(True)
    stock = (stock[0] if isinstance(stock, (list, tuple)) else stock) + shared
    picked = rows.double()[permute.long()]
    exact = (picked * weights.double()[..., None]).sum(1) + shared.double()
    ours_error, stock_error = _errors(ours, exact), _errors(stock, exact)
    assert all(o <= s for o, s in zip(ours_error, stock_error)), (
        ours_error,
        stock_error,
    )


@pytest.mark.parametrize(
    "ranks,real",
    # 64 ranks: 192 rows, several 16-row chunks.
    [(4, [0, 1, 2]), (4, [7]), (2, [0, 1, 5]), (4, []), (64, [0, 5, 100, 191])],
)
def test_loop_padding_rows_route_to_real_rows_experts(ranks, real):
    """Under expert parallelism every rank's experts run on all ranks' gathered
    rows, so a padding row (an idle rank's dummy batch, CUDA-graph padding)
    must not pick experts of its own: each costs its full weights. After the
    gather, padding rows (marked by the gate's constant logit) take real rows'
    logits in turn, so they only add rows to experts real rows load; real
    rows are untouched, and with no real row nothing changes."""
    from vllm.models.glm_loop.common.ops.kernels import route_padding_like_real_rows
    from vllm.models.glm_loop.nvidia.moe import PADDING_LOGIT

    torch.manual_seed(0)
    rows = ranks * 3
    logits = torch.randn(rows, EXPERTS, device="cuda")
    padding = torch.ones(rows, dtype=torch.bool, device="cuda")
    padding[real] = False
    logits[padding] = PADDING_LOGIT
    before = logits.clone()
    route_padding_like_real_rows(logits, PADDING_LOGIT)

    torch.testing.assert_close(logits[~padding], before[~padding], rtol=0, atol=0)
    if not real:
        torch.testing.assert_close(logits, before, rtol=0, atol=0)
        return
    sources = [real[i % len(real)] for i in range(int(padding.sum()))]
    torch.testing.assert_close(logits[padding], before[sources], rtol=0, atol=0)


def test_loop_gate_marks_padding_rows(monkeypatch):
    """The gate gives padding rows one constant logit (the marker the
    post-gather rerouting looks for) and leaves real rows exact."""
    from vllm.models.glm_loop.nvidia import moe

    torch.manual_seed(0)
    weight = torch.randn(EXPERTS, 64, device="cuda")

    class Gate(torch.nn.Module):
        def forward(self, x):
            return x @ weight.T, None

    class Moe:
        gate = Gate()
        experts = None

    is_padding = torch.tensor([False, False, True, True, True], device="cuda")
    monkeypatch.setattr(moe, "get_moe_padding_mask", lambda n: is_padding[:n])
    monkeypatch.setattr(moe, "_wrap_prepare", lambda m: True)
    moe.route_padding_rows(Moe)
    x = torch.randn(5, 64, device="cuda")
    logits, _ = Moe.gate(x)
    torch.testing.assert_close(logits[:2], x[:2] @ weight.T, rtol=0, atol=0)
    assert torch.all(logits[2:] == moe.PADDING_LOGIT)


@pytest.mark.parametrize("tokens", [1, 3, 8])
def test_loop_decode_moe_prologue_matches_stock(tokens):
    """The decode MoE prologue gives FlashInfer's MXFP8 codes and linear UE8M0
    scales bit for bit, router logits no less accurate against FP64 than the
    stock router kernel, and padding rows the padding logit."""
    from flashinfer import mxfp8_quantize

    from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import ll_bf16_gemm
    from vllm.models.glm_loop.nvidia.moe import PADDING_LOGIT
    from vllm.models.glm_loop.nvidia.ops.moe_decode import prologue

    torch.manual_seed(tokens)
    hidden = 6144
    x = (torch.randn(tokens, hidden, device="cuda") * 3).bfloat16()
    x[0, :64] = 0  # an all-zero 32-value group
    w = (torch.randn(EXPERTS, hidden, device="cuda") * 0.02).bfloat16()
    padding = torch.zeros(tokens, dtype=torch.uint8, device="cuda")
    padding[tokens // 2 :] = 1 if tokens > 1 else 0
    logits, codes, scales = prologue(x, w, padding, PADDING_LOGIT)

    ref_codes, ref_scales = mxfp8_quantize(x, is_sf_swizzled_layout=False)
    assert torch.equal(codes.view(torch.uint8), ref_codes.view(torch.uint8))
    assert torch.equal(scales.view(-1), ref_scales.view(torch.uint8).view(-1))

    real = padding == 0
    exact = x.double() @ w.double().t()
    stock = ll_bf16_gemm(x, w)
    ours_err = (logits[real].double() - exact[real]).abs()
    stock_err = (stock[real].double() - exact[real]).abs()
    assert ours_err.max() <= stock_err.max() * 1.5 + 1e-6
    assert torch.all(logits[~real] == PADDING_LOGIT)


@pytest.mark.parametrize("tokens", [1, 3, 8])
def test_loop_decode_moe_norm_prologue_matches_stock(tokens, default_vllm_config):
    """The prologue with the fused add + RMSNorm in front: the new residual is
    the stock one bit for bit, the normed x no less accurate against FP64 than
    the stock RMSNorm (its sum of squares runs in another order), and the
    router logits and MXFP8 codes are those of that x."""
    from flashinfer import mxfp8_quantize

    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.models.glm_loop.nvidia.moe import PADDING_LOGIT
    from vllm.models.glm_loop.nvidia.ops.moe_decode import norm_prologue

    torch.manual_seed(tokens)
    hidden = 6144
    attn = (torch.randn(tokens, hidden, device="cuda") * 2).bfloat16()
    residual = (torch.randn(tokens, hidden, device="cuda") * 4).bfloat16()
    norm = RMSNorm(hidden, eps=1e-5).cuda().to(torch.bfloat16)
    norm.weight.data.uniform_(0.5, 1.5)
    w = (torch.randn(EXPERTS, hidden, device="cuda") * 0.02).bfloat16()
    padding = torch.zeros(tokens, dtype=torch.uint8, device="cuda")

    z, x, logits, codes, scales = norm_prologue(
        attn, residual, norm.weight.data, 1e-5, w, padding, PADDING_LOGIT
    )
    ref_x, ref_z = norm(attn.clone(), residual.clone())
    assert torch.equal(z, ref_z)
    z64 = z.double()
    exact = z64 * torch.rsqrt(z64.pow(2).mean(-1, keepdim=True) + 1e-5)
    exact = exact * norm.weight.double()
    ours, stock = (x.double() - exact).abs(), (ref_x.double() - exact).abs()
    assert ours.mean() <= stock.mean() * 1.05 and ours.max() <= stock.max() * 1.5
    ref_codes, ref_scales = mxfp8_quantize(x, is_sf_swizzled_layout=False)
    assert torch.equal(codes.view(torch.uint8), ref_codes.view(torch.uint8))
    assert torch.equal(scales.view(-1), ref_scales.view(torch.uint8).view(-1))
    exact_logits = x.double() @ w.double().t()
    assert (
        logits.double() - exact_logits
    ).abs().max() < 1e-3 * exact_logits.abs().max()


E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]


def _dequant_fp4(codes, scales, global_scale):
    """Packed E2M1 [..., n / 2] (low nibble first) with E4M3 scales per 16 to
    FP64 [..., n] divided by the global scale."""
    table = torch.tensor(E2M1, dtype=torch.float64, device=codes.device)
    values = torch.stack([table[(codes & 0xF).long()], table[(codes >> 4).long()]], -1)
    blocks = values.flatten(-2).unflatten(-1, (-1, 16))
    sf = scales.view(torch.float8_e4m3fn).double()
    return (blocks * sf[..., None]).flatten(-2) / global_scale


def _quant_fp4(x):
    """FP64 NVFP4 round trip (scale e4m3(amax / 6), E2M1 round to nearest)."""
    table = torch.tensor(E2M1[:8], dtype=torch.float64, device=x.device)
    blocks = x.unflatten(-1, (-1, 16))
    sf = (blocks.abs().amax(-1) / 6).float().to(torch.float8_e4m3fn).double()
    scaled = (blocks / torch.where(sf == 0, 1, sf)[..., None]).clamp(-6, 6)
    nearest = (scaled.abs()[..., None] - table).abs().argmin(-1)
    return (table[nearest] * scaled.sign() * sf[..., None]).flatten(-2)


@pytest.mark.parametrize("tokens", [1, 4, 9, 16])
def test_loop_mega_moe_nvfp4_error_within_stock(tokens):
    """NVFP4 routed experts at TP4 (both the 1-4 and the 5-32 token kernels):
    the same routes as PyTorch, and an error against FP64 (median, p99, max)
    no larger than TRTLLM-Gen's on the same served weights."""
    from flashinfer.fused_moe import trtllm_fp4_block_scale_moe
    from flashinfer.fused_moe.core import RoutingMethodType
    from flashinfer.tllm_enums import SfLayout

    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.flashinfer_fp4_moe import (
        prepare_static_weights_for_trtllm_fp4_moe,
    )
    from vllm.models.glm_loop.nvidia.ops.mega_moe_nv import MegaNv

    g = torch.Generator(device="cuda").manual_seed(tokens)

    def rand(*shape, low, high):
        return torch.rand(*shape, generator=g, device="cuda") * (high - low) + low

    def randint(*shape):
        return torch.randint(0, 256, shape, generator=g, device="cuda").to(torch.uint8)

    w13 = randint(EXPERTS, 2 * INTER, HIDDEN // 2)  # [gate; up]
    w13_s = rand(EXPERTS, 2 * INTER, HIDDEN // 16, low=0.25, high=0.75).to(FP8)
    w2 = randint(EXPERTS, HIDDEN, INTER // 2)
    w2_s = rand(EXPERTS, HIDDEN, INTER // 16, low=0.25, high=0.75).to(FP8)
    w13_gs, w2_gs = rand(2, EXPERTS, low=400, high=600)
    a1_gs = torch.tensor([100.0], device="cuda")
    a2_gs = torch.tensor([50.0], device="cuda")
    bias = rand(EXPERTS, low=-0.1, high=0.1)

    def swap(w):
        return torch.cat([w[:, INTER:], w[:, :INTER]], 1).contiguous()

    w31, w31_s_served, w2_served, w2_s_served = (
        prepare_static_weights_for_trtllm_fp4_moe(
            swap(w13), w2, swap(w13_s).view(torch.uint8), w2_s.view(torch.uint8),
            HIDDEN, INTER, EXPERTS, True,
        )
    )  # fmt: skip
    gate_scale = 1 / (a1_gs * w13_gs)
    linear_scale = gate_scale * a2_gs
    out_scale = 1 / (a2_gs * w2_gs)
    mega = MegaNv(w31, w31_s_served, w2_served, w2_s_served, bias, gate_scale,
                  linear_scale, out_scale, scale=SCALE)  # fmt: skip

    x = torch.randn(tokens, HIDDEN, generator=g, device="cuda").bfloat16()
    codes, sf = ops.scaled_fp4_quant(x, a1_gs, is_sf_swizzled_layout=False)
    codes = codes[:tokens].contiguous().view(torch.uint8)
    sf = sf[:tokens].contiguous().view(torch.uint8)
    logits = torch.randn(tokens, EXPERTS, generator=g, device="cuda")

    rows, weights, _, ids = mega(codes, sf, logits)
    rows = rows.float().view(tokens, TOP_K, HIDDEN)
    ours = (rows * weights.float()[..., None]).sum(1)

    stock_rows, stock_weights, permute = trtllm_fp4_block_scale_moe(
        routing_logits=logits, routing_bias=bias, hidden_states=codes,
        hidden_states_scale=sf.view(FP8).reshape(tokens, -1),
        hidden_states_scale_layout=SfLayout.layout_linear,
        gemm1_weights=w31, gemm1_weights_scale=w31_s_served.view(FP8),
        gemm1_bias=None, gemm1_alpha=None, gemm1_beta=None,
        gemm1_clamp_limit=None, gemm2_weights=w2_served,
        gemm2_weights_scale=w2_s_served.view(FP8), gemm2_bias=None,
        output1_scale_scalar=linear_scale, output1_scale_gate_scalar=gate_scale,
        output2_scale_scalar=out_scale, num_experts=EXPERTS, top_k=TOP_K,
        n_group=0, topk_group=0, intermediate_size=INTER, local_expert_offset=0,
        local_num_experts=EXPERTS, routed_scaling_factor=SCALE,
        routing_method_type=int(RoutingMethodType.DeepSeekV3), do_finalize=False,
    )[:3]  # fmt: skip
    stock_rows = stock_rows.float()[permute.long().view(tokens, TOP_K)]
    stock = (stock_rows * stock_weights.float().view(tokens, TOP_K, 1)).sum(1)

    ref_ids, ref_weights = _route(logits, bias)
    order, ref_order = ids.long().sort(-1), ref_ids.sort(-1)
    assert torch.equal(order.values, ref_order.values)

    xd = _dequant_fp4(codes, sf, a1_gs.double())
    ref = torch.zeros(tokens, HIDDEN, dtype=torch.float64, device="cuda")
    for t in range(tokens):
        for k, e in enumerate(ref_ids[t].tolist()):
            gate, up = _dequant_fp4(w13[e], w13_s[e], w13_gs[e].double()).split(INTER)
            act = _quant_fp4(F.silu(gate @ xd[t]) * (up @ xd[t]) * a2_gs.double())
            row = _dequant_fp4(w2[e], w2_s[e], w2_gs[e].double()) @ act
            ref[t] += ref_weights[t, k].double() * row / a2_gs.double()
    ours_error, stock_error = _errors(ours, ref), _errors(stock, ref)
    assert all(o <= s for o, s in zip(ours_error, stock_error)), (
        ours_error,
        stock_error,
    )


@pytest.mark.parametrize("rows", [9, 12, 16, 17, 32, 64])
def test_loop_moe_front_matches_stock_gate_and_top8(rows):
    """The fused MoE front's top-8 ids and weights: bitwise the stock gate
    (`ll_bf16_gemm`) + `top8` where that gate runs split 6, and where it runs
    split 8 (9, 12, 16 rows) the same experts but near-ties, with weights within
    one BF16 ulp."""
    from vllm.model_executor.kernels.linear.cute_dsl import ll_bf16
    from vllm.models.glm_loop.nvidia.specialized_decode import moe_front
    from vllm.models.glm_loop.nvidia.specialized_decode.ll_moe_nvfp4 import top8

    if not current_platform.is_device_capability_family(100):
        pytest.skip("CuTe DSL kernels target SM100")
    g = torch.Generator(device="cuda").manual_seed(rows)
    x = torch.randn(rows, 6144, generator=g, device="cuda").bfloat16()
    w = (torch.randn(256, 6144, generator=g, device="cuda") * 0.02).bfloat16()
    bias = torch.randn(256, generator=g, device="cuda") * 0.1
    scale = 2.5

    ids, weights, _ = moe_front.front(w, x, bias, scale)
    logits = ll_bf16.ll_bf16_gemm(x, w)
    stock_ids, stock_weights = top8(logits.contiguous(), bias, scale)
    split = ll_bf16.ll_bf16_gemm_kernel.dispatch(M=rows, K=6144, N=256).split_k
    if split == moe_front.SPLIT_K:
        torch.testing.assert_close(ids, stock_ids, atol=0, rtol=0)
        torch.testing.assert_close(weights, stock_weights, atol=0, rtol=0)
        return
    ids, order = ids.sort(-1)
    stock_ids, stock_order = stock_ids.sort(-1)
    same = (ids == stock_ids).all(-1)
    assert same.float().mean() >= 0.9
    torch.testing.assert_close(
        weights.gather(-1, order)[same],
        stock_weights.gather(-1, stock_order)[same],
        atol=0,
        rtol=2**-7,
    )
