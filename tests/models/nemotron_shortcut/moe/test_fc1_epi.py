# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The pre-FC2 GEMM1 epilogue rewrites (fc1_epi.py) give FlashInfer's bits.

The PTX steps the rewrites rely on are checked over every FP32 input (p2div,
bfch) and over random pairs (afold). On the FlashInfer build the rewrites were
written against, FlashInfer's GEMM1 with the rewritten epilogue is compared
with its own epilogue byte for byte, eager and in CUDA graph replay, and
`install` keeps every rewrite exact for the clamps it is given.
"""

import pytest
import torch

from vllm.models.nemotron_shortcut.nvidia.moe import fc1_epi
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

NUM_EXPERTS, TOP_K, HIDDEN, INTERMEDIATE, CLAMP = 64, 6, 1024, 1024, 16.0
TOKENS = [5, 160, 1200, 4096]
CLAMPS = [0.5, 4.0, 16.0, 64.0]
_BLOCK = 1024
_CHUNK = 1 << 28

needs_packed_bf16 = pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.has_device_capability(90)),
    reason="packed BF16 PTX needs SM90+",
)


def _bfch_one_lane(asm: str) -> str:
    """fc1_epi.BFCH_ASM for one value in both lanes, returning the upper lane."""
    one = asm.replace("cvt.rn.bf16x2.f32 p, $3, $2", "cvt.rn.bf16x2.f32 p, $1, $1")
    one = one.replace(
        "shl.b32 $0, p, 16; and.b32 $1, p, 0xffff0000;", "and.b32 $0, p, 0xffff0000;"
    )
    assert "$2" not in one and "$3" not in one, one
    return one


_BFCH = tl.constexpr(_bfch_one_lane(fc1_epi.BFCH_ASM))
_MUL_RN = tl.constexpr(fc1_epi.MUL_RN_ASM)
_DIV_FULL = tl.constexpr("div.full.f32 $0, $1, $2;")
# FlashInfer's steps for one value (upper lane): round to BF16 and widen, relu,
# FP32 square, round and widen.
_FLASHINFER_BFCH = tl.constexpr(
    "{ .reg .b32 p, q; .reg .f32 r, s; cvt.rn.bf16x2.f32 p, $1, $1; "
    "and.b32 r, p, 0xffff0000; max.f32 r, r, 0f00000000; mul.rn.f32 s, r, r; "
    "cvt.rn.bf16x2.f32 q, s, s; and.b32 $0, q, 0xffff0000; }"
)
_TO_BF16 = tl.constexpr(
    "{ .reg .b32 p; cvt.rn.bf16x2.f32 p, $1, $1; and.b32 $0, p, 0xffff0000; }"
)


@triton.jit
def _reciprocal(clamp_ptr, out_ptr):
    lim = tl.load(clamp_ptr + tl.arange(0, 1))
    one = tl.full([1], 1.0, tl.float32)
    inv = tl.inline_asm_elementwise(
        _DIV_FULL, "=f,f,f", [one, lim], dtype=tl.float32, is_pure=True, pack=1
    )
    tl.store(out_ptr + tl.arange(0, 1), inv)


@triton.jit
def _p2div_mismatches(base, clamp_ptr, count_ptr, BLOCK: tl.constexpr):
    # div.full(v, L) vs mul.rn(v, div.full(1, L)) for FP32 bit patterns v
    bits = (base + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.uint32)
    v = bits.to(tl.float32, bitcast=True)
    lim = tl.load(clamp_ptr + tl.zeros([BLOCK], tl.int32))
    one = tl.full([BLOCK], 1.0, tl.float32)
    inv = tl.inline_asm_elementwise(
        _DIV_FULL, "=f,f,f", [one, lim], dtype=tl.float32, is_pure=True, pack=1
    )
    quotient = tl.inline_asm_elementwise(
        _DIV_FULL, "=r,f,f", [v, lim], dtype=tl.uint32, is_pure=True, pack=1
    )
    product = tl.inline_asm_elementwise(
        _MUL_RN, "=r,f,f", [v, inv], dtype=tl.uint32, is_pure=True, pack=1
    )
    bad = (quotient != product) & (v == v)
    tl.atomic_add(count_ptr, tl.sum(bad.to(tl.int32), axis=0))


@triton.jit
def _bfch_mismatches(base, count_ptr, BLOCK: tl.constexpr):
    # FlashInfer's steps vs the packed BF16 step for FP32 bit patterns y
    bits = (base + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.uint32)
    y = bits.to(tl.float32, bitcast=True)
    ref = tl.inline_asm_elementwise(
        _FLASHINFER_BFCH, "=r,f", [y], dtype=tl.uint32, is_pure=True, pack=1
    )
    new = tl.inline_asm_elementwise(
        _BFCH, "=r,f", [y], dtype=tl.uint32, is_pure=True, pack=1
    )
    in_domain = (y == y) & (tl.abs(y) >= 8.673617379884035e-19)  # 2^-60
    tl.atomic_add(count_ptr, tl.sum(((ref != new) & in_domain).to(tl.int32), axis=0))


@triton.jit
def _afold_mismatches(
    v_ptr, alpha_ptr, clamp_ptr, lo, hi, count_ptr, BLOCK: tl.constexpr
):
    # div.full(bf16(v * alpha), L) vs bf16(v * (alpha * div.full(1, L)))
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(v_ptr + offs)
    alpha = tl.load(alpha_ptr + offs)
    lim = tl.load(clamp_ptr + tl.zeros([BLOCK], tl.int32))
    one = tl.full([BLOCK], 1.0, tl.float32)
    inv = tl.inline_asm_elementwise(
        _DIV_FULL, "=f,f,f", [one, lim], dtype=tl.float32, is_pure=True, pack=1
    )
    va = tl.inline_asm_elementwise(
        _MUL_RN, "=f,f,f", [v, alpha], dtype=tl.float32, is_pure=True, pack=1
    )
    rounded = tl.inline_asm_elementwise(
        _TO_BF16, "=f,f", [va], dtype=tl.float32, is_pure=True, pack=1
    )
    ref = tl.inline_asm_elementwise(
        _DIV_FULL, "=r,f,f", [rounded, lim], dtype=tl.uint32, is_pure=True, pack=1
    )
    folded = tl.inline_asm_elementwise(
        _MUL_RN, "=f,f,f", [alpha, inv], dtype=tl.float32, is_pure=True, pack=1
    )
    va_folded = tl.inline_asm_elementwise(
        _MUL_RN, "=f,f,f", [v, folded], dtype=tl.float32, is_pure=True, pack=1
    )
    new = tl.inline_asm_elementwise(
        _TO_BF16, "=r,f", [va_folded], dtype=tl.uint32, is_pure=True, pack=1
    )
    in_domain = (va == va) & (tl.abs(va) >= lo) & (tl.abs(va) < hi)
    tl.atomic_add(count_ptr, tl.sum(((ref != new) & in_domain).to(tl.int32), axis=0))


@needs_packed_bf16
@pytest.mark.parametrize("clamp", CLAMPS)
def test_p2div_is_exact_for_every_fp32_value(clamp):
    """For a power-of-two clamp L, div.full(1, L) is 1 / L and div.full(v, L)
    has the bits of mul.rn(v, 1 / L) for every non-NaN FP32 v."""
    lim = torch.tensor([clamp], device="cuda")
    inv = torch.empty(1, device="cuda")
    _reciprocal[(1,)](lim, inv)
    assert inv.item() == 1.0 / clamp
    count = torch.zeros(1, dtype=torch.int32, device="cuda")
    for base in range(0, 1 << 32, _CHUNK):
        _p2div_mismatches[(_CHUNK // _BLOCK,)](base, lim, count, BLOCK=_BLOCK)
    assert count.item() == 0


@needs_packed_bf16
def test_bfch_is_exact_for_every_fp32_value():
    """One BF16 rounding of the packed square gives FlashInfer's BF16 relu,
    FP32 square and rounding for every non-NaN y with |y| >= 2^-60 (the
    epilogue's values there are zero or far larger)."""
    count = torch.zeros(1, dtype=torch.int32, device="cuda")
    for base in range(0, 1 << 32, _CHUNK):
        _bfch_mismatches[(_CHUNK // _BLOCK,)](base, count, BLOCK=_BLOCK)
    assert count.item() == 0


@needs_packed_bf16
@pytest.mark.parametrize("clamp", CLAMPS)
def test_afold_is_exact_away_from_the_range_ends(clamp):
    """Folding 1 / L into alpha keeps the bits wherever 2^-124 L <=
    |v * alpha| < 2^127 min(1, L), over the whole finite range of v."""
    gen = torch.Generator(device="cuda").manual_seed(231)
    lim = torch.tensor([clamp], device="cuda")
    count = torch.zeros(1, dtype=torch.int32, device="cuda")
    n = 1 << 24
    for _ in range(8):
        # v: random sign, exponent and mantissa; alpha over 2^-40 .. 2^10
        bits = torch.randint(0, 0x7F800000, (n,), device="cuda", generator=gen)
        sign = torch.randint(0, 2, (n,), device="cuda", generator=gen) << 31
        v = (bits | sign).to(torch.int32).view(torch.float32)
        alpha = torch.exp2(
            torch.empty(n, device="cuda").uniform_(-40, 10, generator=gen)
        )
        _afold_mismatches[(n // _BLOCK,)](
            v,
            alpha,
            lim,
            2.0**-124 * clamp,
            2.0**127 * min(1.0, clamp),
            count,
            BLOCK=_BLOCK,
        )
    assert count.item() == 0


@pytest.fixture
def flashinfer_gemm1():
    """FlashInfer's GEMM1 kernel class with its own epilogue for the test, and
    whatever it had before restored after it (both with an empty compile
    cache)."""
    if not (
        current_platform.is_cuda() and current_platform.is_device_capability_family(100)
    ):
        pytest.skip("FlashInfer's CuTe-DSL GEMM1 needs SM10x")
    modules = fc1_epi.kernel_modules()
    if modules is None:
        pytest.skip("not the FlashInfer kernel module the rewrites were written for")
    kernel, wrapper = modules
    cls = kernel.BlockScaledContiguousGatherGroupedGemmKernel
    saved = cls._pre_fc2_act
    original = getattr(saved, "__wrapped__", saved)
    cls._pre_fc2_act = original
    wrapper._gather_kernel_cache.clear()
    yield cls, wrapper, original
    cls._pre_fc2_act = saved
    wrapper._gather_kernel_cache.clear()


def test_install_drops_the_rewrites_a_clamp_does_not_allow(flashinfer_gemm1):
    cls, _, original = flashinfer_gemm1
    assert fc1_epi.install(12.0) == ("pk", "bfch")
    assert cls._pre_fc2_act.__wrapped__ is original
    # Installed once per process: a power-of-two clamp keeps the exact subset.
    assert fc1_epi.install(CLAMP) == ("pk", "bfch")


def test_install_refuses_a_clamp_its_rewrites_are_not_exact_for(flashinfer_gemm1):
    assert fc1_epi.install(CLAMP) == fc1_epi.OPTIONS
    with pytest.raises(ValueError, match="not exact"):
        fc1_epi.install(12.0)


def _experts_layer(seed):
    from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout

    gen = torch.Generator(device="cuda").manual_seed(seed)
    w1 = torch.randint(
        0,
        256,
        (NUM_EXPERTS, INTERMEDIATE, HIDDEN // 2),
        dtype=torch.uint8,
        device="cuda",
        generator=gen,
    )
    sf = torch.randint(
        0x28,
        0x48,
        (NUM_EXPERTS * INTERMEDIATE, HIDDEN // 16),
        dtype=torch.uint8,
        device="cuda",
        generator=gen,
    )
    sf1 = convert_sf_to_mma_layout(
        sf.view(torch.float8_e4m3fn), INTERMEDIATE, HIDDEN, num_groups=NUM_EXPERTS
    )
    alpha1 = torch.rand(NUM_EXPERTS, device="cuda", generator=gen) * 0.02 + 0.002
    scale2 = torch.full((NUM_EXPERTS,), 0.5, device="cuda")
    clamp = torch.tensor([CLAMP], device="cuda")
    return dict(w1=w1, sf1=sf1, alpha1=alpha1, scale2=scale2, clamp=clamp)


def _routed_tokens(num_tokens, skew, seed):
    from flashinfer import fp4_quantize
    from flashinfer.fused_moe.cute_dsl.moe_utils import moe_sort

    gen = torch.Generator(device="cuda").manual_seed(seed)
    xb = torch.randn(num_tokens, HIDDEN, device="cuda", generator=gen) * 4.0
    xb[:, ::97] *= 8.0
    xb[:, 3::89] = 0.0
    x, x_sf = fp4_quantize(
        xb.bfloat16(), torch.tensor([1.0], device="cuda"), is_sf_swizzled_layout=False
    )
    x_sf = x_sf.view(torch.float8_e4m3fn).reshape(num_tokens, HIDDEN // 16)
    if skew:
        # a few very hot experts and a long tail, as real routing has
        popularity = torch.rand(NUM_EXPERTS, device="cuda", generator=gen) ** 6 + 1e-3
        hot = torch.randperm(NUM_EXPERTS, device="cuda", generator=gen)[:4]
        popularity[hot] = 50.0
        ids = torch.multinomial(
            popularity.expand(num_tokens, NUM_EXPERTS).contiguous(),
            TOP_K,
            replacement=False,
            generator=gen,
        )
    else:
        ids = torch.rand(num_tokens, NUM_EXPERTS, device="cuda", generator=gen)
        ids = ids.topk(TOP_K, dim=1).indices
    weights = torch.rand(num_tokens, TOP_K, device="cuda", generator=gen) * 0.4 + 0.01
    weights[::7, 0] = 0.0  # a zero route weight still writes the row's zeros
    ids = ids.int().contiguous()
    sort = moe_sort(
        token_selected_experts=ids,
        token_final_scales=weights,
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
        local_expert_offset=0,
        num_local_experts=NUM_EXPERTS,
        tile_tokens_dim=128,
        enable_pdl=False,
    )
    zeroed = torch.zeros(num_tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")
    return x.contiguous(), x_sf.contiguous(), weights.contiguous(), sort, zeroed


def _gemm1(wrapper, layer, tokens):
    from flashinfer.tllm_enums import ActivationType

    x, x_sf, weights, sort, zeroed = tokens
    return wrapper.blockscaled_contiguous_gather_grouped_gemm_act_fusion(
        a=x,
        b=layer["w1"],
        a_scale=x_sf.unsqueeze(-1),
        b_scale=layer["sf1"],
        alpha=layer["alpha1"],
        tile_idx_to_expert_idx=sort[0],
        tile_idx_to_mn_limit=sort[1],
        token_id_mapping=sort[3],
        num_non_exiting_tiles=sort[5],
        global_scale=layer["scale2"],
        topk=TOP_K,
        a_dtype="float4_e2m1fn",
        b_dtype="float4_e2m1fn",
        sf_dtype="float8_e4m3fn",
        c_dtype="float4_e2m1fn",
        sf_vec_size=16,
        quantize_output=True,
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=(1, 1),
        enable_pdl=False,
        activation_type=ActivationType.ClampedRelu2.value,
        gated=False,
        clamped_relu2_limit=layer["clamp"],
        routing_weights=weights.reshape(-1),
        zero_output=zeroed,
    )


def _valid_rows(out, tokens):
    """FP4 bytes and E4M3 scale bytes of the rows real routes wrote (the
    kernel leaves padding rows unwritten)."""
    q, sf = out
    rows = torch.sort(tokens[3][2].flatten().long()).values
    rows = rows[rows >= 0]
    blocks = INTERMEDIATE // 16
    tiles = (blocks + 3) // 4
    r = rows[:, None]
    b = torch.arange(blocks, device="cuda")[None, :]
    # the 128 x 4 swizzled layout of the output scales
    idx = ((r // 128) * tiles + b // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4
    idx = idx + b % 4
    return q.view(torch.uint8)[rows].clone(), sf.view(torch.uint8).flatten()[idx]


def test_gemm1_with_the_rewrites_matches_flashinfer(flashinfer_gemm1):
    """Every valid output row's FP4 bytes and scale bytes equal FlashInfer's,
    on compact (few rows) and full tiles, uniform and skewed routing, eager
    and in CUDA graph replay."""
    _, wrapper, _ = flashinfer_gemm1
    layer = _experts_layer(seed=7)
    cases = [
        _routed_tokens(num_tokens, skew, seed=7 + num_tokens + int(skew))
        for num_tokens in TOKENS
        for skew in (False, True)
    ]
    expected = [_valid_rows(_gemm1(wrapper, layer, c), c) for c in cases]
    assert fc1_epi.install(CLAMP) == fc1_epi.OPTIONS
    assert not wrapper._gather_kernel_cache
    for tokens, want in zip(cases, expected):
        got = _valid_rows(_gemm1(wrapper, layer, tokens), tokens)
        assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            _gemm1(wrapper, layer, tokens)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = _gemm1(wrapper, layer, tokens)
        graph.replay()
        replayed = _valid_rows(out, tokens)
        assert torch.equal(replayed[0], want[0]) and torch.equal(replayed[1], want[1])
