# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gfx950 HIP FP8 MoE against the same quantization in PyTorch: FP8 experts
with per-column scales, MXFP8 activations (E8M0 per row and 64 columns), FP32
accumulation, the routing weight applied to the down projection's output.
The FP8 MFMA's sums differ from FP32 enough to move about 0.2% of stage 1's
FP8 outputs by one step, hence a looser bound on the worst row."""

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm gfx950 only"
)

E, K = 16, 2048


def mxfp8(x: torch.Tensor) -> torch.Tensor:
    """Rounds as the kernel quantizes: E4M3 with one power-of-two scale
    per row and 64 columns, the block max landing in [256, 512)."""
    blocks = x.float().view(*x.shape[:-1], x.shape[-1] // 64, 64)
    amax = blocks.abs().amax(-1, keepdim=True)
    exponent = (torch.frexp(amax).exponent - 1 - 8).clamp(min=-127)
    exponent = torch.where(amax > 0, exponent, torch.full_like(exponent, -127))
    scale = torch.exp2(exponent.float())
    q = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (q * scale).view(x.shape)


def reference(hidden, ids, weights, w13, w2):
    from vllm.models.zaya.amd.moe_fp8 import dequantize_fragments, quantize_fragments

    w13_q = dequantize_fragments(*quantize_fragments(w13), 2 * K, K)
    w2_q = dequantize_fragments(*quantize_fragments(w2), K, K)
    x = mxfp8(hidden)
    out = torch.empty(hidden.shape, dtype=torch.float32, device=hidden.device)
    for e in range(E):
        rows = (ids == e).nonzero().squeeze(1)
        gate, up = (x[rows] @ w13_q[e].T).chunk(2, dim=-1)
        a2 = mxfp8(F.silu(gate) * up)
        out[rows] = (a2 @ w2_q[e].T) * weights[rows, None]
    return out


@pytest.fixture(scope="module")
def experts():
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("gfx950 only")
    torch.manual_seed(0)
    w13 = (torch.randn(E, 2 * K, K, device="cuda") * 0.02).bfloat16()
    w2 = (torch.randn(E, K, K, device="cuda") * 0.02).bfloat16()
    return w13, w2


def make_routing(ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """`_new_routing`'s [T, 2] column-major layout: weights, then the ids' bits."""
    columns = torch.empty(2, ids.numel(), dtype=torch.float32, device=ids.device)
    columns[0] = weights
    columns[1] = ids.int().view(torch.float32)
    return columns.T


# 16500 rows: two calls of the kernel (max_rows() is 16384)
@pytest.mark.parametrize("num_tokens", [1, 24, 768, 2048, 3000, 16500])
@pytest.mark.parametrize("skew", ["uniform", "hot", "skip"])
@torch.inference_mode()
def test_matches_reference(experts, num_tokens, skew):
    from vllm.models.zaya.amd.moe_fp8 import Fp8Experts

    w13, w2 = experts
    hidden = torch.randn(num_tokens, 2 * K, device="cuda").bfloat16()[:, :K]
    ids = torch.randint(0, E, (num_tokens,), device="cuda")
    weights = torch.rand(num_tokens, device="cuda")
    if skew == "hot":  # most rows on one expert: its blocks are split and lead
        ids = torch.where(torch.rand(num_tokens, device="cuda") < 0.8, 3, ids)
    elif skew == "skip":  # skipped rows reach the kernel as expert 0, weight 0
        skipped = torch.rand(num_tokens, device="cuda") < 0.3
        ids = torch.where(skipped, 0, ids)
        weights = torch.where(skipped, 0.0, weights)

    out = Fp8Experts(w13, w2)(hidden, make_routing(ids, weights))
    expected = reference(hidden, ids, weights, w13.float(), w2.float())
    error = (out.float() - expected).norm(dim=-1)
    relative = error / expected.norm(dim=-1).clamp(min=1e-6)
    # Typically BF16 rounding of the output; a row whose stage-1 sums land
    # across an FP8 rounding boundary differs by a step on a few elements
    assert relative.median() < 4e-3
    assert relative.max() < 3e-2
    if skew == "skip":
        assert not out[skipped].any()


@torch.inference_mode()
def test_unshuffle_inverts_aiter_shuffle(experts):
    shuffle = pytest.importorskip("aiter.ops.shuffle").shuffle_weight
    from vllm.models.zaya.amd.moe_fp8 import unshuffle

    w13, w2 = experts
    for weight in (w13[:2], w2[:2]):
        assert torch.equal(unshuffle(shuffle(weight, layout=(16, 16))), weight)


@pytest.mark.parametrize("num_tokens", [1, 2, 4])
@pytest.mark.parametrize("skip", [False, True])
@torch.inference_mode()
def test_skinny_matches_reference(experts, num_tokens, skip):
    """The few-row BF16 GEMVs over AITER-preshuffled experts against FP32 math
    with the intermediate rounded to BF16 as the kernel stores it."""
    shuffle = pytest.importorskip("aiter.ops.shuffle").shuffle_weight
    from vllm.models.zaya.amd.moe_skinny import SkinnyExperts

    w13, w2 = experts
    w13_s, w2_s = shuffle(w13, layout=(16, 16)), shuffle(w2, layout=(16, 16))
    w13_s.is_shuffled = w2_s.is_shuffled = True
    assert SkinnyExperts.supports(w13_s, w2_s)
    hidden = torch.randn(num_tokens, K, device="cuda").bfloat16()
    ids = torch.randint(0, E, (num_tokens,), device="cuda")
    weights = torch.rand(num_tokens, device="cuda")
    if skip:  # a skipped row reaches the kernel as expert 0, weight 0
        ids[0], weights[0] = 0, 0.0
    out = SkinnyExperts(w13_s, w2_s)(hidden, make_routing(ids, weights))
    expected = torch.empty(num_tokens, K, device="cuda")
    for r in range(num_tokens):
        gate, up = (hidden[r].float() @ w13[ids[r]].float().T).chunk(2)
        h = (F.silu(gate) * up).bfloat16().float()
        expected[r] = (h @ w2[ids[r]].float().T) * weights[r]
    torch.testing.assert_close(out.float(), expected, atol=2e-2, rtol=2e-2)
    if skip:
        assert not out[0].any()


@pytest.mark.parametrize("num_tokens", [1, 2])
@pytest.mark.parametrize("use_eda", [False, True])
@torch.inference_mode()
def test_skinny_router_head_matches_router(experts, num_tokens, use_eda):
    """The router's split-path head run inside the skinny experts' stage 1
    (router_tail(defer_head=True), then SkinnyExperts(..., head)) gives the
    same routing, bit for bit, and output as the router's own head launch."""
    shuffle = pytest.importorskip("aiter.ops.shuffle").shuffle_weight
    from vllm.models.zaya.amd import router_tail
    from vllm.models.zaya.amd.moe_skinny import SkinnyExperts
    from vllm.models.zaya.nvidia.routing import _new_routing

    w13, w2 = experts
    w13_s, w2_s = shuffle(w13, layout=(16, 16)), shuffle(w2, layout=(16, 16))
    w13_s.is_shuffled = w2_s.is_shuffled = True
    moe = SkinnyExperts(w13_s, w2_s)
    r, classes = router_tail.ROUTER_HIDDEN, E + 1
    g = torch.Generator(device="cuda").manual_seed(num_tokens * 7 + use_eda)

    def rand(*shape, std=1.0, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=g, device="cuda") * std).to(dtype)

    router_in = rand(num_tokens, r)
    states, scale = (rand(num_tokens, r), rand(r)) if use_eda else (None, None)
    weights = (
        1.0 + rand(r, std=0.1),
        rand(r, r, std=r**-0.5),
        rand(r, std=0.1),
        rand(r, r, std=r**-0.5),
        rand(r, std=0.1),
        rand(classes, r, std=r**-0.5),
        rand(classes, std=0.01, dtype=torch.float32),
        1e-5,
    )
    hidden = torch.randn(num_tokens, K, device="cuda").bfloat16()

    routing = _new_routing(router_in, 1)
    router_tail.router_tail(
        router_in, states, scale, *weights, routing, torch.empty_like(router_in)
    )
    out = moe(hidden, routing)

    deferred = _new_routing(router_in, 1).fill_(float("nan"))
    router_tail.router_tail(
        router_in,
        states,
        scale,
        *weights,
        deferred,
        torch.empty_like(router_in),
        defer_head=True,
    )
    _, _, _, _, b2, wo, bias, _ = weights
    head = (router_tail.split_partials(hidden.device), b2, wo, bias)
    out_deferred = moe(hidden, deferred, head)
    assert torch.equal(deferred.view(torch.int32), routing.view(torch.int32))
    assert torch.equal(out_deferred, out)
