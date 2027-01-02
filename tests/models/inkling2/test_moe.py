# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 MoE kernels vs. dequantized torch references."""

from itertools import product
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch

from vllm.models.inkling2.amd import is_supported_rocm_arch
from vllm.models.inkling2.configs import Inkling2ModelConfig
from vllm.platforms import current_platform

_cuda_sm12x = (
    current_platform.is_cuda() and current_platform.is_device_capability_family(120)
)

_is_rocm = current_platform.is_rocm()
if not (
    current_platform.is_device_capability_family(100)
    or current_platform.is_device_capability(90)
    or _cuda_sm12x
    or (_is_rocm and is_supported_rocm_arch())
):
    pytest.skip(
        "Inkling2 MoE requires Hopper, Blackwell, gfx942, gfx950 or RDNA4",
        allow_module_level=True,
    )

import vllm.models.inkling2.nvidia.ops.moe_sm120 as moe_sm120  # noqa: E402
from vllm.models.inkling2.nvidia.ops import use_sm100_kernels  # noqa: E402
from vllm.models.inkling2.nvidia.ops.block_scales import (  # noqa: E402
    shuffle_rows,
    swizzle_block_scales,
)
from vllm.models.inkling2.nvidia.ops.moe_sm90 import (  # noqa: E402
    HummingExperts,
    select_experts,
)
from vllm.triton_utils import tl, tldevice, triton  # noqa: E402

if TYPE_CHECKING:
    from vllm.models.inkling2.nvidia.moe import Inkling2MoE
    from vllm.models.inkling2.nvidia.ops.trtllm_bmm import ExpertPlan

# The platform's MoE: under `amd/` on ROCm, with a Triton expert GEMM.
moe_module: ModuleType
_activation: ModuleType
route_module: ModuleType
bmm_module: ModuleType
nvfp4_bmm: ModuleType | None
nvfp4_ops: ModuleType | None
if _is_rocm:
    import vllm.models.inkling2.amd.moe as moe_module
    import vllm.models.inkling2.amd.ops.activation as _activation
    import vllm.models.inkling2.amd.ops.moe as route_module
    import vllm.models.inkling2.amd.ops.nvfp4 as nvfp4_ops
    import vllm.models.inkling2.amd.ops.nvfp4_bmm as nvfp4_bmm
    import vllm.models.inkling2.amd.ops.triton_bmm as bmm_module
    from vllm.models.inkling2.amd.ops.linear import linear_k_groups
    from vllm.models.inkling2.amd.ops.mxfp8 import mxfp8_quantize
    from vllm.models.inkling2.amd.ops.nvfp4 import nvfp4_quantize
else:
    import vllm.models.inkling2.nvidia.moe as moe_module
    import vllm.models.inkling2.nvidia.ops.activation as _activation
    import vllm.models.inkling2.nvidia.ops.moe as route_module
    import vllm.models.inkling2.nvidia.ops.trtllm_bmm as bmm_module
    from vllm.models.inkling2.nvidia.ops.linear import linear_k_groups
    from vllm.models.inkling2.nvidia.ops.mxfp8 import mxfp8_quantize
    from vllm.models.inkling2.nvidia.ops.nvfp4 import nvfp4_quantize

    nvfp4_bmm = None
    nvfp4_ops = None
_div_rn = _activation._div_rn
_sigmoid_approx = _activation._sigmoid_approx
swiglu_quantize = _activation.swiglu_quantize

# ROCm runs the experts in the checkpoint's layout (rows not shuffled, weight
# scales not swizzled), on token tiles of 16 rows or more.
FORMATS = ["nvfp4", "mxfp8"]
# ROCm's activation modes: quantized as declared, and bf16.
A16 = [False, True] if _is_rocm else [False]
MIN_TILE = 16 if _is_rocm else 8
TILES = [tile for tile in (8, 16, 32, 64, 128, 256) if tile >= MIN_TILE]
# Rows per expert; on ROCm also experts spanning several token tiles.
COUNTS = [[3, 0, 17, 1]]
if _is_rocm:
    # Larger tiles, and few rows per expert (the bf16 activations' GEMV).
    COUNTS += [[257, 0, 129, 1], [1, 0, 4, 2], [1, 0, 1, 1]]
_IS_ROCM = tl.constexpr(_is_rocm)
requires_shuffled_rows = pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="The shuffled NVFP4 rows are CUDA-only",
)

E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]


def dequant_nvfp4(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(E2M1, device=values.device)
    v = torch.stack([lut[(values & 0xF).long()], lut[(values >> 4).long()]], -1)
    return v.flatten(-2) * scales.float().repeat_interleave(16, -1)


def dequant_mxfp8(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    exp2 = torch.exp2(scales.float() - 127).repeat_interleave(32, -1)
    return values.float() * exp2


def unshuffle_rows(x: torch.Tensor) -> torch.Tensor:
    *lead, rows, cols = x.shape
    return x.reshape(-1, rows // 32, 4, 8, cols).transpose(2, 3).reshape(x.shape)


def r8c4_block_scales(scales: torch.Tensor) -> torch.Tensor:
    rows, cols = scales.shape
    tiles = scales.reshape(rows // 8, 8, cols // 4, 4).permute(0, 2, 1, 3)
    return tiles.reshape(scales.shape).contiguous()


def random_nvfp4(*shape: int) -> tuple[torch.Tensor, torch.Tensor]:
    values = torch.randint(0, 256, (*shape[:-1], shape[-1] // 2), device="cuda")
    scales = torch.rand(*shape[:-1], shape[-1] // 16, device="cuda") + 0.5
    return values.to(torch.uint8), scales.to(torch.float8_e4m3fn)


def random_mxfp8(*shape: int) -> tuple[torch.Tensor, torch.Tensor]:
    values = torch.randn(shape, device="cuda").to(torch.float8_e4m3fn)
    scales = torch.randint(120, 128, (*shape[:-1], shape[-1] // 32), device="cuda")
    return values, scales.to(torch.uint8)


def test_nvfp4_quantize_picks_better_of_four_and_six():
    """Each 16-block keeps whichever of the 6.0/4.0 scale candidates
    reconstructs it with the smaller absolute error (fouroversix_mae)."""
    torch.manual_seed(0)
    x = (torch.randn(8, 512, device="cuda") * 3).bfloat16()
    values, scales, amax = nvfp4_quantize(x)
    torch.testing.assert_close(amax, x.float().abs().amax(-1))

    blocks = x.float().view(8, 32, 16)
    outer = (amax / 1536)[:, None]
    block_max = blocks.abs().amax(-1)
    candidates = [
        (block_max * (1536 / amax[:, None]) / d).clamp(max=448).to(torch.float8_e4m3fn)
        for d in (6.0, 4.0)
    ]
    chosen = scales.float()
    assert ((chosen == candidates[0].float()) | (chosen == candidates[1].float())).all()

    recon = dequant_nvfp4(values, scales).view(8, 32, 16) * outer[..., None]
    error = (recon - blocks).abs().sum(-1)
    for cand in candidates:
        # Re-quantizing with the other candidate is never strictly better.
        q = blocks / (cand.float() * outer)[..., None]
        grid = torch.tensor(E2M1[:8], device="cuda")
        rounded = grid[(q.abs()[..., None] - grid).abs().argmin(-1)] * q.sign()
        cand_error = (rounded * cand.float()[..., None] * outer[..., None]) - blocks
        assert (error <= cand_error.abs().sum(-1) * (1 + 1e-6) + 1e-12).all()


def test_mxfp8_quantize_rounds_scale_up_to_power_of_two():
    torch.manual_seed(0)
    x = (torch.randn(8, 512, device="cuda") * 5).bfloat16()
    values, scales = mxfp8_quantize(x)
    block_amax = x.float().view(8, 16, 32).abs().amax(-1)
    expected = torch.ceil(torch.log2(block_amax / 448)) + 127
    torch.testing.assert_close(scales.float(), expected)
    torch.testing.assert_close(
        dequant_mxfp8(values, scales), x.float(), atol=0, rtol=2**-4
    )


@triton.jit
def _div_kernel(X, Out, Ref, CAP: tl.constexpr):
    offs = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    x = tl.load(X + offs)
    tl.store(Out + offs, _div_rn(x, CAP))
    tl.store(Ref + offs, tl.div_rn(x, CAP))


@pytest.mark.parametrize("cap", [4.0, 25.0])
def test_softcap_division_rounds_correctly(cap: float):
    """The softcap's division matches IEEE division bitwise on every bf16
    input (the GEMM outputs), including signed zeros and infinities."""
    x = torch.arange(1 << 16, dtype=torch.int32, device="cuda") << 16
    x = x.view(torch.float32)
    out, ref = torch.empty_like(x), torch.empty_like(x)
    _div_kernel[(x.numel() // 1024,)](x, out, ref, cap, enable_fp_fusion=False)
    assert torch.equal(out.view(torch.int32), ref.view(torch.int32))


@triton.jit
def _tanh(x):
    if _IS_ROCM:
        return tldevice.tanh(x)
    return tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _situ_reference_kernel(
    X, Gammas, Y, N: tl.constexpr, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * 128 + tl.arange(0, 128)
    gate = tl.load(X + row * 2 * N + 2 * cols).to(tl.float32)
    up = tl.load(X + row * 2 * N + 2 * cols + 1).to(tl.float32)
    gate_cap = _tanh(tl.div_rn(gate, GATE_CAP))
    up_cap = _tanh(tl.div_rn(up, UP_CAP))
    y = ((GATE_CAP * gate_cap) * _sigmoid_approx(gate)) * (UP_CAP * up_cap)
    tl.store(Y + row * N + cols, (y * tl.load(Gammas + row)).to(tl.bfloat16))


def _unswizzled_scales(scales: torch.Tensor, rows: torch.Tensor, tile: int):
    """Row-major block scales of `rows` of a layout for `tile`-row tiles."""
    cols = scales.shape[1]
    r, c = rows[:, None], torch.arange(cols, device=rows.device)[None, :]
    if tile >= 128:
        tiles = (r // 128) * (cols // 4) + c // 4
        offsets = tiles * 512 + (r % 32) * 16 + (r // 32 % 4) * 4 + c % 4
    else:
        offsets = ((r // 8) * (cols // 4) + c // 4) * 32 + (r % 8) * 4 + c % 4
    return scales.view(torch.uint8).flatten()[offsets]


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("tile", [MIN_TILE, 128])
@pytest.mark.parametrize("n", [1152, 2304])
def test_situ_quantize_matches_separate_quantization(fmt: str, tile: int, n: int):
    """The fused SiTU quantization equals quantizing the bf16 SiTU output:
    bitwise values and scales, and for NVFP4 the row amax times the weight
    scale as the down-projection row scale. MXFP8 covers both the per-column
    block (few rows) and the whole-row programs."""
    torch.manual_seed(0)
    num_rows, num_experts = 5 * tile, 4
    x = (torch.randn(num_rows, 2 * n, device="cuda") * 4).bfloat16()
    gammas = torch.rand(num_rows, device="cuda")
    routed = torch.randperm(num_rows, device="cuda")[: num_rows - 5].int()
    num_routed = torch.tensor([routed.numel()], dtype=torch.int32, device="cuda")
    cta_expert = torch.randint(0, num_experts, (5,), device="cuda").int()
    nvfp4 = fmt == "nvfp4"
    w_amax = torch.rand(num_experts, device="cuda") + 0.5 if nvfp4 else None
    w_denominator = torch.tensor([2688.0], device="cuda") if nvfp4 else None
    values, scales, row_scales = swiglu_quantize(
        x,
        gammas,
        4.0,
        25.0,
        (routed, num_routed, cta_expert),
        tile,
        w_amax,
        w_denominator,
    )

    y = torch.empty((num_rows, n), dtype=torch.bfloat16, device="cuda")
    _situ_reference_kernel[(num_rows, n // 128)](
        x, gammas, y, n, 4.0, 25.0, enable_fp_fusion=False
    )
    rows = routed.long()
    if w_amax is not None:
        ref_values, ref_scales, amax = nvfp4_quantize(y[rows])
        assert row_scales is not None
        expert = cta_expert[rows // tile].long()
        ref_row_scales = (amax * w_amax[expert]) * (1.0 / (1536.0 * 2688.0))
        torch.testing.assert_close(row_scales[rows], ref_row_scales, atol=0, rtol=0)
    else:
        ref_values, ref_scales = mxfp8_quantize(y[rows])
    assert torch.equal(values[rows].view(torch.uint8), ref_values.view(torch.uint8))
    assert scales is not None
    # ROCm's NVFP4 block scales are row-major.
    row_major = _is_rocm and nvfp4
    actual_scales = (
        scales[rows].view(torch.uint8)
        if row_major
        else _unswizzled_scales(scales, rows, tile)
    )
    assert torch.equal(actual_scales, ref_scales.view(torch.uint8))


@requires_shuffled_rows
def test_shuffle_rows_matches_flashinfer():
    from flashinfer import shuffle_matrix_a

    x = torch.randint(0, 256, (256, 64), dtype=torch.uint8, device="cuda")
    torch.testing.assert_close(shuffle_rows(x), shuffle_matrix_a(x, 128))
    torch.testing.assert_close(unshuffle_rows(shuffle_rows(x)), x)


requires_packed_experts = pytest.mark.skipif(
    not (_is_rocm or use_sm100_kernels() or _cuda_sm12x),
    reason="Packed activation expert GEMMs (SM100, SM12x or ROCm)",
)
requires_sm12x = pytest.mark.skipif(not _cuda_sm12x, reason="SM12x native MXFP8")
# Row 65 exercises the second 64-row subtile of each Mini projection.
MINI_MXFP8_CASES = [
    pytest.param(
        [65, 0, 1],
        (2304, k),
        128,
        "mxfp8",
        marks=requires_sm12x,
        id=f"sm12x-mini-{name}",
    )
    for name, k in (("w13", 2304), ("w2", 1152))
]


@requires_packed_experts
@pytest.mark.parametrize("a16", A16)
@pytest.mark.parametrize(
    "counts,shape,tile,fmt",
    [
        *product(COUNTS, [(256, 1024), (2304, 1152), (1152, 2304)], TILES, FORMATS),
        *MINI_MXFP8_CASES,
    ],
)
def test_bmm_matches_dequantized_matmul(
    fmt: str, tile: int, shape: tuple[int, int], counts: list[int], a16: bool
):
    """Expert GEMM over tile-padded expert segments equals an fp64 matmul of
    the dequantized operands, scaled per row (NVFP4) and rounded to bf16.
    With `a16` (ROCm), of bf16 activations and the dequantized weights
    scaled per expert (NVFP4)."""
    n, k = shape
    torch.manual_seed(0)
    nvfp4 = fmt == "nvfp4"
    random_q = random_nvfp4 if nvfp4 else random_mxfp8
    weight, weight_scale = random_q(len(counts), n, k)
    if a16:
        _bmm_a16_matches_reference(weight, weight_scale, tile, k, counts, nvfp4)
        return
    if _is_rocm:
        plan = bmm_module.expert_plan(sum(counts), 1, len(counts), tile)
    else:
        shapes = ((n, k), (n, k))
        plan = bmm_module.expert_plan(sum(counts), 1, len(counts), nvfp4, shapes, tile)
    act, act_scale = random_q(plan.rows, k)
    row_scale = torch.rand(plan.rows, device="cuda") if nvfp4 else None
    experts, limits, rows, start = [], [], [], 0
    for expert, count in enumerate(counts):
        for t in range(-(-count // tile)):
            experts.append(expert)
            limits.append(min(start + (t + 1) * tile, start + count))
        rows += [(start + i, expert) for i in range(count)]
        start += -(-count // tile) * tile
    num_tiles = len(experts)
    pad = [0] * (plan.max_ctas - num_tiles)
    tiles = torch.tensor(
        experts + pad + limits + pad + [num_tiles, start],
        dtype=torch.int32,
        device="cuda",
    )
    swizzle = swizzle_block_scales if tile >= 128 else r8c4_block_scales
    if _is_rocm and nvfp4:
        assert nvfp4_bmm is not None and row_scale is not None
        out = nvfp4_bmm.bmm(
            act, act_scale, row_scale, weight, weight_scale, tiles, plan
        )
    elif _is_rocm:
        out = bmm_module.bmm(act, swizzle(act_scale), weight, weight_scale, tiles, plan)
    else:
        operands = [act, swizzle(act_scale), row_scale]
        if use_sm100_kernels():
            bmm = bmm_module.bmm
            weight_in = shuffle_rows(weight)
            scale_in = swizzle_block_scales(shuffle_rows(weight_scale))
            # Backed like production's operands (see test_gemm_operands_span_128kib).
            operands = [
                x
                if x is None
                else bmm_module.operand(*x.shape, dtype=x.dtype, device="cuda").copy_(x)
                for x in operands
            ]
        else:
            bmm, weight_in, scale_in = moe_sm120.bmm, weight, weight_scale
        out = bmm(
            *operands,
            weight_in,
            scale_in,
            torch.ones(len(counts), device="cuda"),
            tiles,
            plan,
            0,
        )

    dequant = dequant_nvfp4 if nvfp4 else dequant_mxfp8
    index = torch.tensor([r for r, _ in rows], device="cuda")
    expert = torch.tensor([e for _, e in rows], device="cuda")
    a = dequant(act, act_scale).double()[index]
    w = dequant(weight, weight_scale).double()[expert]
    ref = torch.einsum("rk,rnk->rn", a, w)
    if row_scale is not None:
        ref = ref * row_scale[index, None].double()
    ref = ref.bfloat16().float()
    torch.testing.assert_close(
        out[index].float(), ref, atol=1e-3 * ref.abs().max().item(), rtol=1e-2
    )


def _bmm_a16_matches_reference(
    weight, weight_scale, tile, k, counts, nvfp4, gather: bool = True
):
    assert nvfp4_bmm is not None
    plan = bmm_module.expert_plan(sum(counts), 1, len(counts), tile)
    act = torch.randn(plan.rows, k, device="cuda").bfloat16()
    expert_scale = torch.rand(len(counts), device="cuda") + 0.5 if nvfp4 else None
    experts, limits, rows, start = [], [], [], 0
    for expert, count in enumerate(counts):
        for t in range(-(-count // tile)):
            experts.append(expert)
            limits.append(min(start + (t + 1) * tile, start + count))
        rows += [(start + i, expert) for i in range(count)]
        start += -(-count // tile) * tile
    num_tiles = len(experts)
    pad = [0] * (plan.max_ctas - num_tiles)
    tiles = torch.tensor(
        experts + pad + limits + pad + [num_tiles, start],
        dtype=torch.int32,
        device="cuda",
    )
    # Layout rows read reversed activation rows when gathering, else layout rows.
    row_index = torch.arange(plan.rows, device="cuda").flip(0).int() if gather else None
    out = nvfp4_bmm.bmm_a16(
        act,
        weight,
        weight_scale,
        expert_scale,
        tiles,
        plan,
        row_index,
        max_rows=max(counts),
    )
    dequant = dequant_nvfp4 if nvfp4 else dequant_mxfp8
    index = torch.tensor([r for r, _ in rows], device="cuda")
    expert = torch.tensor([e for _, e in rows], device="cuda")
    a = act.double()[row_index.long()[index] if row_index is not None else index]
    w = dequant(weight, weight_scale).double()[expert]
    ref = torch.einsum("rk,rnk->rn", a, w)
    if expert_scale is not None:
        ref = ref * expert_scale[expert, None].double()
    ref = ref.bfloat16().float()
    torch.testing.assert_close(
        out[index].float(), ref, atol=1e-3 * ref.abs().max().item(), rtol=1e-2
    )


@pytest.mark.skipif(
    not current_platform.is_device_capability(90), reason="Humming experts (Hopper)"
)
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("tokens", [1, 32])
def test_humming_experts_are_deterministic(fmt: str, tokens: int):
    """Repeated runs give bitwise the same rows, also for few local rows of
    large experts (EP), where Humming's default kernels would add K slices
    into the output with atomics."""
    torch.manual_seed(0)
    nvfp4 = fmt == "nvfp4"
    hidden, inter, num_experts, num_global = 4608, 2304, 96, 384
    random_q = random_nvfp4 if nvfp4 else random_mxfp8
    global_scale = torch.full((num_experts,), 1 / 64, device="cuda") if nvfp4 else None
    experts = HummingExperts(
        {
            "w13": (*random_q(num_experts, 2 * inter, hidden), global_scale),
            "w2": (*random_q(num_experts, hidden, inter), global_scale),
        },
        ((2 * inter, hidden), (hidden, inter)),
        nvfp4,
    )
    ids = torch.randint(0, num_global, (tokens, 8), device="cuda", dtype=torch.int32)
    ids = torch.where(ids < num_experts, ids, -1)
    rows = torch.arange(tokens * 8, device="cuda", dtype=torch.int32)
    src2dst = torch.where(ids.flatten() >= 0, rows, -1)
    weights = torch.rand(tokens * 8, device="cuda")
    x = torch.randn(tokens, hidden, device="cuda").bfloat16()
    local = src2dst >= 0
    assert local.any()
    outs = [
        experts(x, ids, weights, src2dst, num_global, 4.0, 25.0)[local]
        for _ in range(5)
    ]
    for out in outs[1:]:
        torch.testing.assert_close(out, outs[0], atol=0, rtol=0)


def _torch_select_experts(logits, bias, topk, route_scale):
    _, ids = torch.topk(logits.sigmoid() + bias, topk, sorted=True)
    selected = torch.nn.functional.logsigmoid(logits.gather(1, ids))
    return selected.softmax(-1) * route_scale, ids


@pytest.mark.parametrize("tokens", [5, 12, 64, 200, 2100])
def test_routing_matches_torch_and_breaks_ties_low(dist_init, tokens: int):
    """Covers the fused (few tokens), tl.topk and k-pass selections (and the
    TMA router GEMM): each (token, slot) row lands in its expert's tiles with
    its routing weight."""
    moe = _build_moe(FORMATS[0], _random_moe_weights(FORMATS[0]))
    gate = moe.gate
    # Equal rows and biases tie experts 1-3, which every token then selects.
    gate.weight.data[[2, 3]] = gate.weight.data[1].clone()
    gate.bias.data[[1, 2, 3]] = 1.0
    x = torch.randn(tokens, 512, device="cuda").bfloat16()
    plan = moe.experts.plan(tokens)
    (src2dst, gammas, _, tiles), _ = _route(moe, x, plan)
    ids = tiles[src2dst.long() // plan.tile].view(tokens, -1)
    weights = gammas[src2dst.long()].view(tokens, -1)

    logits = linear_k_groups(x, gate.weight)
    ref_weights, ref_ids = _torch_select_experts(logits, gate.bias, 8, 8.0)
    assert (ids[:, :3] == torch.tensor([1, 2, 3], device="cuda")).all()
    torch.testing.assert_close(ids[:, 3:].long(), ref_ids[:, 3:])
    torch.testing.assert_close(weights, ref_weights)


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="the Hopper router is CUDA's"
)
@pytest.mark.parametrize("tokens", [5, 12, 64, 200, 2100])
def test_select_experts_matches_torch(dist_init, tokens: int):
    """The Hopper router: each (token, slot) has its expert's index among
    the local experts (-1 if not local) and its routing weight, and only
    local slots have a row in `src2dst`."""
    moe = _build_moe("nvfp4", _random_moe_weights("nvfp4"))
    gate = moe.gate
    x = torch.randn(tokens, 512, device="cuda").bfloat16()
    bounds = torch.tensor([4, 12], dtype=torch.int32, device="cuda")
    ids, weights, src2dst = select_experts(x, gate.weight, gate.bias, 8, 8.0, bounds)

    logits = linear_k_groups(x, gate.weight)
    ref_weights, ref_ids = _torch_select_experts(logits, gate.bias, 8, 8.0)
    local = (ref_ids >= 4) & (ref_ids < 12)
    torch.testing.assert_close(ids.long(), torch.where(local, ref_ids - 4, -1))
    torch.testing.assert_close(weights.view(tokens, -1), ref_weights)
    rows = torch.arange(tokens * 8, device="cuda").view(tokens, -1)
    torch.testing.assert_close(
        src2dst.view(tokens, -1).long(), torch.where(local, rows, -1)
    )


@pytest.mark.parametrize("tokens", [5, 200, 1100])
def test_routing_is_deterministic(dist_init, monkeypatch, tokens: int):
    """Rows are placed within their experts by atomics, so their order may
    change between runs; the selected experts, routing weights and the output
    (combined in slot order) must not. The second run competes with a side
    stream for the GPU to perturb the placement order. On ROCm, routing a few
    tokens with the separate kernels instead of the fused one must not change
    them either."""
    moe = _build_moe(FORMATS[0], _random_moe_weights(FORMATS[0]))
    x = torch.randn(tokens, 512, device="cuda").bfloat16()
    plan = moe.experts.plan(tokens)

    def run():
        (src2dst, gammas, _, tiles), _ = _route(moe, x, plan)
        ids = tiles[src2dst.long() // plan.tile]
        return ids, gammas[src2dst.long()], moe(x)

    expected = run()
    side = torch.Stream("cuda")
    big = torch.randn(4096, 4096, device="cuda")
    with side:
        for _ in range(4):
            big = big @ big
            big /= big.norm()
    actual = run()
    torch.accelerator.synchronize()
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    if _is_rocm and tokens <= route_module.FUSED_ROUTING_MAX_TOKENS:
        monkeypatch.setattr(route_module, "FUSED_ROUTING_MAX_TOKENS", 0)
        for a, b in zip(run(), expected):
            torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("tokens", [5, 200, 2100])
def test_routing_quantizes_tokens_into_their_rows(dist_init, fmt: str, tokens: int):
    """Covers the fused (few tokens) and the scatter routing (single-warp
    NVFP4 rows for many tokens): each routed
    (token, slot) row holds its token quantized bitwise like `nvfp4_quantize`
    / `mxfp8_quantize`, and (NVFP4) the gate/up output scale of its
    expert."""
    moe = _build_moe(fmt, _random_moe_weights(fmt))
    x = torch.randn(tokens, 512, device="cuda").bfloat16()
    plan = moe.experts.plan(tokens)
    if _is_rocm and fmt == "nvfp4":
        # ROCm quantizes each NVFP4 token once (`nvfp4_quantize`, covered by
        # its own tests); the gate/up GEMM gathers the token of each row.
        (src2dst, _, _, tiles), quantized = _route(moe, x, plan)
        assert quantized is None
        routed = src2dst >= 0
        rows = src2dst[routed].long()
        token = torch.arange(src2dst.numel(), device="cuda")[routed] // 8
        experts = moe.experts
        _, _, amax = nvfp4_quantize(x)
        assert nvfp4_bmm is not None
        row_index, row_scale = nvfp4_bmm.layout_rows(
            src2dst, amax, tiles, *experts.scales("w13"), 8, plan
        )
        assert torch.equal(row_index[rows].long(), token)
        w_amax = experts.w13_weight_amax[tiles[rows // plan.tile].long()]
        denominator = experts.w13_weight_outer_scale_denominator.item()
        ref_row_scales = (amax[token] * w_amax) * (1.0 / (1536.0 * denominator))
        torch.testing.assert_close(row_scale[rows], ref_row_scales, atol=0, rtol=0)
        return
    (src2dst, _, _, tiles), (values, scales, *row_scales) = _route(moe, x, plan)
    routed = src2dst >= 0
    rows = src2dst[routed].long()
    token = torch.arange(src2dst.numel(), device="cuda")[routed] // 8
    if fmt == "nvfp4":
        ref_values, ref_scales, amax = nvfp4_quantize(x)
        experts = moe.experts
        w_amax = experts.w13_weight_amax[tiles[rows // plan.tile].long()]
        denominator = experts.w13_weight_outer_scale_denominator.item()
        ref_row_scales = (amax[token] * w_amax) * (1.0 / (1536.0 * denominator))
        torch.testing.assert_close(row_scales[0][rows], ref_row_scales, atol=0, rtol=0)
    else:
        ref_values, ref_scales = mxfp8_quantize(x)
    assert torch.equal(
        values[rows].view(torch.uint8), ref_values[token].view(torch.uint8)
    )
    assert torch.equal(
        _unswizzled_scales(scales, rows, plan.tile),
        ref_scales[token].view(torch.uint8),
    )


def _route(
    moe: "Inkling2MoE",
    x: torch.Tensor,
    plan: "ExpertPlan",
    is_padding: torch.Tensor | None = None,
):
    gate, experts = moe.gate, moe.experts
    if _is_rocm:
        from vllm.models.inkling2.amd.ops.moe import route as amd_route

        return amd_route(
            x,
            gate.weight,
            gate.bias,
            gate.counters,
            experts.counts,
            gate.topk,
            gate.route_scale,
            experts.expert_bounds,
            plan,
            is_padding,
            quantize=not experts.nvfp4,
        )
    from vllm.models.inkling2.nvidia.ops.moe import route as nvidia_route

    return nvidia_route(
        x,
        gate.weight,
        gate.bias,
        gate.counters,
        experts.counts,
        gate.topk,
        gate.route_scale,
        experts.expert_bounds,
        plan,
        *experts.scales("w13"),
        is_padding,
    )


@pytest.mark.parametrize("tokens", [1, 33, 4000])
@pytest.mark.parametrize("hidden", [64, 1152, 4608])
def test_linear_k_groups_fp32(tokens: int, hidden: int):
    """Covers both the split-K (few tokens) and the in-program group sum."""
    torch.manual_seed(0)
    x = torch.randn(tokens, hidden, device="cuda").bfloat16()
    w = (torch.randn(384, hidden, device="cuda") * 0.02).bfloat16()
    out = linear_k_groups(x, w)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, x.double() @ w.double().T, check_dtype=False)


@pytest.mark.skipif(_is_rocm, reason="the ROCm linear_k_groups takes no bias")
@pytest.mark.parametrize("tokens", [1, 33, 4000])
@pytest.mark.parametrize("hidden", [64, 1152, 4608])
def test_linear_k_groups_bias(tokens: int, hidden: int):
    """The bias is added in fp32, before the output is rounded to bf16."""
    from vllm.models.inkling2.nvidia.ops.linear import linear_k_groups

    torch.manual_seed(0)
    x = torch.randn(tokens, hidden, device="cuda").bfloat16()
    w = (torch.randn(384, hidden, device="cuda") * 0.02).bfloat16()
    bias = torch.randn(384, device="cuda").bfloat16()
    out = linear_k_groups(x, w, torch.bfloat16, bias)
    assert torch.equal(out, (linear_k_groups(x, w) + bias.float()).bfloat16())


def _moe_reference(
    moe: "Inkling2MoE", weights: dict[str, torch.Tensor], x: torch.Tensor, cfg
) -> torch.Tensor:
    """Per-token loop over the dequantized checkpoint `weights`, with the
    activations quantized as Blackwell and ROCm do (Hopper keeps them in
    bf16)."""
    routing_weights, ids = _torch_select_experts(
        linear_k_groups(x, moe.gate.weight),
        moe.gate.bias,
        cfg.num_experts_per_tok,
        cfg.route_scale,
    )
    exp = moe.experts
    nvfp4 = exp.nvfp4
    quantize = not exp.bf16_activations if _is_rocm else exp.sm100 or exp.sm120

    def linear(a, name, e):
        prefix = f"experts.{name}_weight"
        w, s = weights[prefix][e], weights[f"{prefix}_scale"][e]
        if nvfp4:
            w = dequant_nvfp4(w, s).double()
            amax = weights[f"{prefix}_amax"][e]
            w = w * (amax / weights[f"{prefix}_outer_scale_denominator"]).double()
            if quantize:
                av, as_, aa = nvfp4_quantize(a)
                a = dequant_nvfp4(av, as_) * (aa / 1536)[:, None]
        else:
            w = dequant_mxfp8(w, s).double()
            if quantize:
                a = dequant_mxfp8(*mxfp8_quantize(a))
        return (a.double() @ w.T).bfloat16()

    out = torch.zeros(x.shape, dtype=torch.float64, device=x.device)
    for t in range(x.shape[0]):
        for slot in range(ids.shape[1]):
            e = ids[t, slot].item()
            gate_up = linear(x[t : t + 1], "w13", e).double()
            gate, up = gate_up[:, 0::2], gate_up[:, 1::2]
            act = (
                cfg.mlp_gate_softcap
                * torch.tanh(gate / cfg.mlp_gate_softcap)
                * torch.sigmoid(gate)
                * cfg.mlp_up_softcap
                * torch.tanh(up / cfg.mlp_up_softcap)
                * routing_weights[t, slot]
            )
            out[t] += linear(act.bfloat16(), "w2", e)[0].double()
    return out.bfloat16()


MOE_CONFIG = SimpleNamespace(
    hidden_size=512,
    intermediate_size=256,
    n_routed_experts=16,
    n_shared_experts=0,
    num_experts_per_tok=8,
    route_scale=8.0,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    use_gate_bias=True,
)


def _random_moe_weights(
    fmt: str, hidden: int = 512, intermediate: int = 256
) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    random_q = random_nvfp4 if fmt == "nvfp4" else random_mxfp8
    weights = {
        "gate.weight": (torch.randn(16, hidden, device="cuda") * 0.05).bfloat16(),
        "gate.bias": torch.randn(16, device="cuda") * 0.01,
    }
    for name, n, k in (("w13", 2 * intermediate, hidden), ("w2", hidden, intermediate)):
        prefix = f"experts.{name}_weight"
        weights[prefix], weights[f"{prefix}_scale"] = random_q(16, n, k)
        if fmt == "nvfp4":
            weights[f"{prefix}_amax"] = torch.rand(16, device="cuda") * 100 + 100
            weights[f"{prefix}_outer_scale_denominator"] = torch.tensor(
                [2688.0], device="cuda"
            )
    return weights


def _build_moe(
    fmt: str,
    weights: dict[str, torch.Tensor],
    a16: bool = False,
    config: Inkling2ModelConfig | SimpleNamespace = MOE_CONFIG,
) -> "Inkling2MoE":
    """The MoE layer; on ROCm with bf16 activations (`a16`) or the quantized
    activations of the checkpoint."""
    if _is_rocm:
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
        from vllm.model_executor.layers.quantization.online.base import (
            OnlineQuantizationConfig,
        )

        act = None if a16 else ("nvfp4_per_token" if fmt == "nvfp4" else "mxfp8")
        vllm_config = VllmConfig(
            quant_config=OnlineQuantizationConfig(
                QuantizationConfigArgs(moe=QuantSpec(activation=act))
            )
        )
        with set_current_vllm_config(vllm_config), torch.device("cuda"):
            moe = moe_module.Inkling2MoE(config, fmt)
        assert moe.experts.bf16_activations == a16
    else:
        with torch.device("cuda"):
            moe = moe_module.Inkling2MoE(config, fmt)
    for name, param in moe.named_parameters():
        param.weight_loader(param, weights[name])
    # ROCm runs the experts in the checkpoint's layout.
    moe.experts.process_weights_after_loading()
    return moe


@pytest.mark.parametrize("a16", A16)
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("tokens", [3, 5, 33])
def test_moe_layer_matches_reference(dist_init, fmt: str, tokens: int, a16: bool):
    """Full layer (TP=1) vs. a per-token loop over dequantized experts, with
    fused (few tokens) and separate routing."""
    weights = _random_moe_weights(fmt)
    moe = _build_moe(fmt, weights, a16)
    x = torch.randn(tokens, 512, device="cuda").bfloat16()
    out = moe(x)
    ref = _moe_reference(moe, weights, x, MOE_CONFIG)
    scale = ref.abs().max().item()
    assert scale > 0.1
    torch.testing.assert_close(out, ref, atol=1e-2 * scale, rtol=2e-2)


@pytest.mark.skipif(
    _is_rocm or current_platform.is_device_capability_family(120),
    reason="Hopper Humming experts",
)
@pytest.mark.parametrize("fmt", FORMATS)
def test_humming_experts_reload_in_place(dist_init, monkeypatch, fmt: str):
    """A direct reload of the Humming experts keeps every tensor they read at
    its address and matches a fresh load of the new weights."""
    from vllm.model_executor.model_loader.reload.direct import (
        begin_direct_reload,
        record_checkpoint_layout,
    )

    monkeypatch.setattr(moe_module, "use_sm100_kernels", lambda: False)
    weights_a = _random_moe_weights(fmt)
    # Roll the bytes along experts: roll has no fp8 kernel.
    weights_b = {
        n: w.view(torch.uint8).roll(1, 0).view(w.dtype)
        if w.element_size() == 1
        else w.roll(1, 0)
        for n, w in weights_a.items()
    }
    with torch.device("cuda"):
        moe = moe_module.Inkling2MoE(MOE_CONFIG, fmt)
    for name, param in moe.named_parameters():
        param.weight_loader(param, weights_a[name])
    record_checkpoint_layout(moe)
    moe.experts.process_weights_after_loading()

    def kernel_tensors(experts):
        tensors = [t for ts in experts.humming.tensors.values() for t in ts.values()]
        return [*tensors, experts.humming.locks]

    before = [t.data_ptr() for t in kernel_tensors(moe.experts)]
    begin_direct_reload(moe)
    for name, param in moe.named_parameters():
        param.weight_loader(param, weights_b[name])
    moe.experts.process_weights_after_loading()
    assert [t.data_ptr() for t in kernel_tensors(moe.experts)] == before
    fresh = _build_moe(fmt, weights_b)
    for reloaded, expected in zip(
        kernel_tensors(moe.experts), kernel_tensors(fresh.experts), strict=True
    ):
        torch.testing.assert_close(reloaded, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "tokens",
    [1, 8, 33, 1024] if _cuda_sm12x else [],
)
def test_humming_nvfp4_preserves_quantized_experts(dist_init, tokens: int):
    """Repacked W4A4 experts reuse checkpoint storage and preserve graph output."""
    from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config

    config = Inkling2ModelConfig(**vars(MOE_CONFIG))
    weights = _random_moe_weights("nvfp4")
    models = []
    for backend in ("auto", "humming"):
        vllm_config = VllmConfig(kernel_config=KernelConfig(moe_backend=backend))
        with set_current_vllm_config(vllm_config), torch.device("cuda"):
            model = moe_module.Inkling2MoE(config, "nvfp4")
            for name, param in model.named_parameters():
                param.weight_loader(param, weights[name])
            model.experts.process_weights_after_loading()
        models.append(model)
    control, candidate = models
    for name in ("w13", "w2"):
        humming_weight = candidate.experts.humming.tensors[name]["weight"]
        param = getattr(candidate.experts, f"{name}_weight")
        assert humming_weight.data_ptr() == param.data_ptr()
    x = torch.randn(tokens + 3, config.hidden_size, device="cuda").bfloat16()
    padding = torch.arange(x.shape[0], device="cuda") >= tokens

    def run(model):
        plan = model.experts.plan(x.shape[0])
        routing, quantized = _route(model, x, plan, padding)
        return model.experts(x, routing, quantized, plan)

    x[tokens:] = float("nan")
    torch.testing.assert_close(run(candidate), run(control), atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run(candidate)
    for _ in range(3):
        x.copy_(torch.randn_like(x))
        x[tokens:] = float("nan")
        expected = run(control)
        graph.replay()
        torch.testing.assert_close(captured, expected, atol=0, rtol=0)
        assert (captured[tokens:] == 0).all()


@requires_packed_experts
@pytest.mark.skipif(not use_sm100_kernels(), reason="TRT-LLM-gen expert GEMMs")
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_gemm_operands_span_128kib(dist_init, monkeypatch, fmt: str):
    """The expert GEMMs' TMA accesses can reach 128 KiB past each operand's
    base however few rows are used: even a one-token layer backs every
    operand and output of both GEMMs with that much memory."""
    moe = _build_moe(fmt, _random_moe_weights(fmt))
    gemm, calls = moe_module.bmm, []

    def record(act, act_scale, row_scale, *args):
        out = gemm(act, act_scale, row_scale, *args)
        calls.append((act, act_scale, row_scale, out))
        return out

    monkeypatch.setattr(moe_module, "bmm", record)
    moe(torch.randn(1, 512, device="cuda").bfloat16())
    assert len(calls) == 2
    for tensor in (t for call in calls for t in call if t is not None):
        offset = tensor.storage_offset() * tensor.element_size()
        backed = tensor.untyped_storage().nbytes() - offset
        assert backed >= bmm_module.MIN_OPERAND_BYTES, (tensor.shape, backed)


@pytest.mark.parametrize("a16", A16)
@pytest.mark.parametrize(
    "tokens,fmt,mini",
    [
        *product([5, 64], FORMATS, [False]),
        pytest.param(5000, "mxfp8", True, marks=requires_sm12x, id="sm12x-mini"),
    ],
)
def test_token_tiles_match(
    dist_init, monkeypatch, fmt: str, tokens: int, a16: bool, mini: bool
):
    """The same tokens must give bitwise identical outputs across expert tiles."""
    config = MOE_CONFIG
    if mini:
        config = Inkling2ModelConfig(
            **{**vars(MOE_CONFIG), "hidden_size": 2304, "intermediate_size": 1152}
        )
    weights = _random_moe_weights(fmt, config.hidden_size, config.intermediate_size)
    weights["gate.bias"][:6] += 1.0
    moe = _build_moe(fmt, weights, a16, config)
    if mini:
        # Exercise all six tiles through the planner, including the 8/9 boundary.
        torch.manual_seed(1)
        x = torch.randn(tokens, config.hidden_size, device="cuda").bfloat16()
        expected = moe(x)
        for n in (8, 9, 128, 129, 385, 1024, 4096):
            torch.testing.assert_close(moe(x[:n]), expected[:n], atol=0, rtol=0)
        return

    x = torch.randn(tokens, 512, device="cuda").bfloat16()

    def run(tile: int) -> torch.Tensor:
        monkeypatch.setattr(bmm_module, "_TILES", ((1 << 31, tile),))
        bmm_module.expert_plan.cache_clear()
        return moe(x)

    expected = run(TILES[0])
    for tile in TILES[1:]:
        torch.testing.assert_close(run(tile), expected, atol=0, rtol=0)


@pytest.mark.skipif(not _is_rocm, reason="ROCm expert kernels")
@pytest.mark.parametrize("a16", A16)
@pytest.mark.parametrize("fmt", FORMATS)
def test_new_token_counts_reuse_compiled_kernels(dist_init, fmt: str, a16: bool):
    """Batches of new sizes within one token tile run the kernels compiled
    for the first: no per-batch value is a constexpr (each new size would
    compile kernels, seconds per prefill)."""
    moe = _build_moe(fmt, _random_moe_weights(fmt), a16)
    assert nvfp4_bmm is not None and nvfp4_ops is not None
    kernels = [
        route_module._fused_route_kernel,
        route_module._route_tokens_kernel,
        bmm_module._mxfp8_bmm_kernel,
        _activation._situ_quantize_kernel,
        nvfp4_ops._nvfp4_quantize_kernel,
        nvfp4_bmm._a16_gemm_kernel,
        nvfp4_bmm._a16_gemv_kernel,
        nvfp4_bmm._nvfp4_gemm_kernel,
    ]

    def compiled() -> int:
        return sum(len(cache[0]) for k in kernels for cache in k.device_caches.values())

    # Within each tile (and the decode GEMV's power-of-two rows): the fused
    # (<= 4 and 5..16 tokens) and separate routing paths.
    for sizes in (
        [3, 4],
        [7, 16],
        [24, 64, 97, 113],
        [200, 233, 301],
        [900, 1500, 2047],
    ):
        moe(torch.randn(sizes[0], 512, device="cuda").bfloat16())
        torch.accelerator.synchronize()
        before = compiled()
        for tokens in sizes[1:]:
            moe(torch.randn(tokens, 512, device="cuda").bfloat16())
        torch.accelerator.synchronize()
        assert compiled() == before, f"recompiled for token counts {sizes[1:]}"
    if fmt == "nvfp4" and not a16:
        # M=1, non-16-aligned, and 16-aligned rows share one nvfp4_quantize variant.
        nvfp4_quantize(torch.randn(1, 512, device="cuda").bfloat16())
        torch.accelerator.synchronize()
        before = compiled()
        for rows in (3, 16):
            nvfp4_quantize(torch.randn(rows, 512, device="cuda").bfloat16())
        torch.accelerator.synchronize()
        assert compiled() == before, "nvfp4_quantize recompiled across M=1/3/16"


@pytest.mark.skipif(not _is_rocm, reason="ROCm WxA16 expert kernels")
def test_bmm_a16_multi_row_and_rdna4_no_spills():
    """Multi-row GEMV (`max_rows <= 4`) and GEMM (`> 4`) `bmm_a16` match the
    fp64 reference across `GATHER=True/False`; on RDNA4, every compiled
    specialization must have zero register spills (`n_spills == 0`) to avoid
    the AMDGPU spiller hazard (llvm/llvm-project#225054)."""
    from vllm.platforms.rocm import on_rdna4

    assert nvfp4_bmm is not None
    torch.manual_seed(0)
    # (N, K, nvfp4, gather, tile, counts): covers w13 (gather) and w2 (no
    # gather) across GEMV (1/2/4) and GEMM (8/16/64).
    cases = [
        (2304, 2304, True, True, 16, [1, 1, 1, 1]),
        (2304, 2304, True, True, 16, [2, 1, 2, 1]),
        (2304, 2304, True, True, 16, [4, 2, 1, 3]),
        (2304, 2304, True, True, 16, [1, 2, 4, 8]),
        (2304, 2304, True, True, 32, [1, 4, 16, 3]),
        (2304, 2304, True, True, 64, [1, 4, 64, 2]),
        (2304, 1152, True, False, 16, [1, 1, 1, 1]),
        (2304, 1152, True, False, 16, [4, 2, 1, 3]),
        (2304, 1152, True, False, 16, [1, 2, 4, 8]),
        (2304, 1152, True, False, 64, [1, 4, 64, 2]),
        (2304, 1152, False, True, 16, [1, 1, 1, 1]),
        (2304, 1152, False, True, 16, [2, 1, 2, 1]),
        (2304, 1152, False, True, 16, [4, 2, 1, 3]),
        (2304, 1152, False, True, 16, [1, 2, 4, 8]),
        (2304, 1152, False, False, 16, [4, 2, 1, 3]),
        (2304, 1152, False, False, 64, [1, 4, 64, 2]),
    ]
    for n, k, nvfp4, gather, tile, counts in cases:
        random_q = random_nvfp4 if nvfp4 else random_mxfp8
        w, ws = random_q(len(counts), n, k)
        _bmm_a16_matches_reference(w, ws, tile, k, counts, nvfp4, gather=gather)
    torch.accelerator.synchronize()
    if on_rdna4():
        for kernel in (nvfp4_bmm._a16_gemv_kernel, nvfp4_bmm._a16_gemm_kernel):
            binaries = [
                c for cache in kernel.device_caches.values() for c in cache[0].values()
            ]
            assert binaries, f"expected compiled binaries for {kernel.__name__}"
            for binary in binaries:
                assert hasattr(binary, "n_spills")
                assert binary.n_spills == 0, (
                    f"{kernel.__name__} spilled {binary.n_spills} registers"
                )


@pytest.mark.skipif(not _is_rocm, reason="ROCm fp8_e4m3fn decode and scale checks")
def test_e4m3_decode_and_scale_edge_cases():
    """All 256 `fp8_e4m3fn` codes (including subnormals, `-0.0`, and both NaN
    codes `0x7F`/`0xFF`) decode accurately across `bmm_a16` and `bmm`, and
    large finite `expert_scale` with zero activations yields `0` (not `NaN`)."""
    assert nvfp4_bmm is not None
    n, k, tile = 256, 128, 16
    codes = torch.arange(256, dtype=torch.uint8, device="cuda").view(
        torch.float8_e4m3fn
    )
    finite_idx = [i for i in range(256) if i not in (0x7F, 0xFF)]
    expected_finite = codes.float()[finite_idx].bfloat16()

    def single_expert_tiles(count: int):
        plan = bmm_module.expert_plan(count, 1, 1, tile)
        pad = [0] * (plan.max_ctas - 1)
        tiles = torch.tensor(
            [0] + pad + [count] + pad + [1, tile], dtype=torch.int32, device="cuda"
        )
        return plan, tiles

    for count in (1, 16):
        plan, tiles = single_expert_tiles(count)
        act = torch.zeros((plan.rows, k), dtype=torch.bfloat16, device="cuda")
        act[:count, 0] = 1.0

        # NVFP4 `bmm_a16` (GEMV for count=1, GEMM for count=16) via weight_scale.
        w_nvfp4 = torch.full((1, n, k // 2), 0x22, dtype=torch.uint8, device="cuda")
        ws_nvfp4 = torch.zeros((1, n, k // 16), dtype=torch.uint8, device="cuda").view(
            torch.float8_e4m3fn
        )
        ws_nvfp4[0, :, 0] = codes
        ones_scale = torch.ones(1, dtype=torch.float32, device="cuda")
        out_nvfp4 = nvfp4_bmm.bmm_a16(
            act, w_nvfp4, ws_nvfp4, ones_scale, tiles, plan, max_rows=count
        )
        for row in range(count):
            torch.testing.assert_close(
                out_nvfp4[row, finite_idx], expected_finite, atol=0, rtol=0
            )
            assert out_nvfp4[row, 0x7F].isnan() and out_nvfp4[row, 0xFF].isnan()

        # MXFP8 `bmm_a16` (GEMV for count=1, GEMM for count=16) via weight.
        w_mxfp8 = torch.zeros((1, n, k), dtype=torch.uint8, device="cuda").view(
            torch.float8_e4m3fn
        )
        w_mxfp8[0, :, 0] = codes
        ws_mxfp8 = torch.full((1, n, k // 32), 127, dtype=torch.uint8, device="cuda")
        out_mxfp8 = nvfp4_bmm.bmm_a16(
            act, w_mxfp8, ws_mxfp8, None, tiles, plan, max_rows=count
        )
        for row in range(count):
            torch.testing.assert_close(
                out_mxfp8[row, finite_idx], expected_finite, atol=0, rtol=0
            )
            assert out_mxfp8[row, 0x7F].isnan() and out_mxfp8[row, 0xFF].isnan()

        # Average 32 unit weights so each output equals its E8M0 scale.
        scale_act = torch.zeros_like(act)
        scale_act[:count, :32] = 1 / 32
        w_mxfp8.fill_(1.0)
        ws_mxfp8[0, :, 0] = codes.view(torch.uint8)
        out = nvfp4_bmm.bmm_a16(
            scale_act, w_mxfp8, ws_mxfp8, None, tiles, plan, max_rows=count
        )
        expected = codes.view(torch.float8_e8m0fnu).float().bfloat16()
        torch.testing.assert_close(
            out[:count], expected.expand(count, -1), atol=0, rtol=0, equal_nan=True
        )

        # Large `expert_scale` (`2^110 * 2^22 > fp32 max`) with zero activations.
        zero_act = torch.zeros_like(act)
        ws_ones = torch.ones((1, n, k // 16), dtype=torch.float32, device="cuda").to(
            torch.float8_e4m3fn
        )
        huge_scale = torch.tensor([2.0**110], dtype=torch.float32, device="cuda")
        out_zero = nvfp4_bmm.bmm_a16(
            zero_act, w_nvfp4, ws_ones, huge_scale, tiles, plan, max_rows=count
        )
        assert (out_zero[:count] == 0).all()

        # Tiny activation + min-subnormal weight (`2^-10`) must not underflow in `acc`.
        tiny_act = torch.zeros_like(act)
        tiny_act[:count, 0] = (1.0 + 1.0 / 128.0) * (2.0**-115)
        w_half = torch.full((1, n, k // 2), 0x11, dtype=torch.uint8, device="cuda")
        ws_min = torch.full(
            (1, n, k // 16), 0x01, dtype=torch.uint8, device="cuda"
        ).view(torch.float8_e4m3fn)
        out_tiny = nvfp4_bmm.bmm_a16(
            tiny_act, w_half, ws_min, huge_scale, tiles, plan, max_rows=count
        )
        expected_tiny = torch.full(
            (count, n),
            (1.0 + 1.0 / 128.0) * (2.0**-15),
            dtype=torch.bfloat16,
            device="cuda",
        )
        torch.testing.assert_close(out_tiny[:count], expected_tiny, atol=0, rtol=0)

        # Large activation (`2^125`) + weight `2.0` with small or zero `expert_scale`.
        big_act = torch.zeros_like(act)
        big_act[:count, 0] = 2.0**125
        w_two = torch.full((1, n, k // 2), 0x44, dtype=torch.uint8, device="cuda")
        small_scale = torch.tensor([2.0**-10], dtype=torch.float32, device="cuda")
        out_big = nvfp4_bmm.bmm_a16(
            big_act, w_two, ws_ones, small_scale, tiles, plan, max_rows=count
        )
        expected_big = torch.full(
            (count, n), 2.0**116, dtype=torch.bfloat16, device="cuda"
        )
        torch.testing.assert_close(out_big[:count], expected_big, atol=0, rtol=0)
        zero_scale = torch.zeros(1, dtype=torch.float32, device="cuda")
        out_big_zero = nvfp4_bmm.bmm_a16(
            big_act, w_two, ws_ones, zero_scale, tiles, plan, max_rows=count
        )
        assert (out_big_zero[:count] == 0).all()

        # All 16 e2m1 codes (low and high nibbles).
        e2m1_vals = torch.tensor(E2M1, dtype=torch.bfloat16, device="cuda")
        w_e2m1 = torch.zeros((1, n, k // 2), dtype=torch.uint8, device="cuda")
        nibbles = torch.arange(16, dtype=torch.uint8, device="cuda")
        w_e2m1[0, :16, 0] = nibbles  # low nibble at k=0
        w_e2m1[0, 16:32, 0] = nibbles << 4  # high nibble at k=1
        act_e2m1 = torch.zeros_like(act)
        act_e2m1[:count, 0] = 1.0
        act_e2m1[:count, 1] = 1.0
        out_e2m1 = nvfp4_bmm.bmm_a16(
            act_e2m1, w_e2m1, ws_ones, ones_scale, tiles, plan, max_rows=count
        )
        for row in range(count):
            torch.testing.assert_close(out_e2m1[row, :16], e2m1_vals, atol=0, rtol=0)
            torch.testing.assert_close(out_e2m1[row, 16:32], e2m1_vals, atol=0, rtol=0)

    # NVFP4 `bmm` (`_nvfp4_gemm_kernel`) via `_dequant_nvfp4`.
    plan, tiles = single_expert_tiles(1)
    act_q = torch.zeros((plan.rows, k // 2), dtype=torch.uint8, device="cuda")
    act_q[0, 0] = 0x02  # low nibble = 1.0, high nibble = 0.0
    act_s = torch.ones((plan.rows, k // 16), dtype=torch.float32, device="cuda").to(
        torch.float8_e4m3fn
    )
    row_s = torch.ones(plan.rows, dtype=torch.float32, device="cuda")
    out_bmm = nvfp4_bmm.bmm(act_q, act_s, row_s, w_nvfp4, ws_nvfp4, tiles, plan)
    torch.testing.assert_close(out_bmm[0, finite_idx], expected_finite, atol=0, rtol=0)
    assert out_bmm[0, 0x7F].isnan() and out_bmm[0, 0xFF].isnan()


def _nan_filled(empty):
    def wrapper(*args, **kwargs):
        out = empty(*args, **kwargs)
        return out.fill_(float("nan")) if out.is_floating_point() else out

    return wrapper


@pytest.mark.parametrize("a16", A16)
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("tokens", [64, 4097])
def test_moe_expert_parallel_matches_single_rank(
    dist_init, monkeypatch, fmt: str, tokens: int, a16: bool
):
    """EP=4, emulated on one GPU, sums to the EP=1 output. Buffers start as
    NaN, so reading rows of experts a rank does not own would show up."""
    weights = _random_moe_weights(fmt)
    x = torch.randn(tokens, 512, device="cuda").bfloat16()
    expected = _build_moe(fmt, weights, a16)(x)

    ranks = []
    for rank in range(4):
        monkeypatch.setattr(
            moe_module, "get_tensor_model_parallel_rank", lambda r=rank: r
        )
        monkeypatch.setattr(
            moe_module, "get_tensor_model_parallel_world_size", lambda: 4
        )
        ranks.append(_build_moe(fmt, weights, a16))
    partials: list[torch.Tensor] = []

    def all_reduce(partial: torch.Tensor) -> torch.Tensor:
        partials.append(partial)
        return partial

    monkeypatch.setattr(moe_module, "tensor_model_parallel_all_reduce", all_reduce)
    monkeypatch.setattr(torch, "empty", _nan_filled(torch.empty))
    monkeypatch.setattr(torch, "empty_like", _nan_filled(torch.empty_like))
    new_empty = _nan_filled(torch.Tensor.new_empty)
    monkeypatch.setattr(torch.Tensor, "new_empty", new_empty)
    for moe in ranks:
        moe(x)

    assert all(p.dtype == torch.bfloat16 for p in partials) and len(partials) == 4
    actual = sum(p.float() for p in partials).bfloat16()
    assert not actual.isnan().any()
    scale = expected.abs().max().item()
    # Each of the 4 partials is rounded to bf16 (up to 2**-9 of the partial).
    torch.testing.assert_close(actual, expected, atol=4 * 2**-9 * scale, rtol=1e-2)


@pytest.mark.parametrize("a16", A16)
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("tokens, padded", [(5, 8), (33, 48), (200, 256), (2100, 2304)])
def test_padding_tokens_route_to_no_expert(
    dist_init, monkeypatch, fmt: str, tokens: int, padded: int, a16: bool
):
    """CUDA graph padding rows (`is_padding` of the forward context) take no
    expert rows and come out zero, even when they hold NaNs; the real rows
    match the unpadded batch bitwise. Covers the fused and scatter routing."""
    moe = _build_moe(fmt, _random_moe_weights(fmt), a16)
    x = torch.randn(padded, 512, device="cuda").bfloat16()
    x[tokens:] = float("nan")
    expected = moe(x[:tokens])

    is_padding = torch.arange(padded, device="cuda") >= tokens
    context = SimpleNamespace(is_padding=is_padding)
    monkeypatch.setattr(moe_module, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(moe_module, "get_forward_context", lambda: context)
    plan = moe.experts.plan(padded)
    (src2dst, _, _, tiles), _ = _route(moe, x, plan, is_padding)
    assert (src2dst.view(padded, -1)[tokens:] == -1).all()
    assert (src2dst[: tokens * 8] >= 0).all()
    assert tiles[2 * plan.max_ctas + 2].item() == tokens * 8

    out = moe(x)
    assert (out[tokens:] == 0).all()
    torch.testing.assert_close(out[:tokens], expected, atol=0, rtol=0)


@pytest.mark.parametrize("hidden", [512, 2304, 4608])
def test_combine_supports_mini_hidden_width(hidden):
    """Sum routed rows in slot order, including absent experts and a 256 tail."""
    combine = route_module.combine

    torch.manual_seed(42)
    down = torch.randn(16, hidden, device="cuda").bfloat16()
    rows = torch.tensor(
        [0, 3, -1, 7, 2, 15, 4, 6] * 2, device="cuda", dtype=torch.int32
    )
    ref = torch.zeros(2, hidden, device="cuda")
    for slot in range(8):
        index = rows.view(2, 8)[:, slot].long()
        ref += torch.where(index[:, None] >= 0, down[index.clamp_min(0)].float(), 0)
    torch.testing.assert_close(
        combine(down, rows, 8, torch.bfloat16), ref.bfloat16(), atol=0, rtol=0
    )


@pytest.mark.skipif(not _is_rocm, reason="ROCm activation overrides")
def test_rocm_activation_override(dist_init, monkeypatch):
    """ROCm experts read `--quantization-config` (`moe.activation` and
    per-layer `targets`) and reject unsupported activation precisions."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.models.inkling2.quant_config import Inkling2QuantConfig

    def make_vllm_config(args: QuantizationConfigArgs | None) -> VllmConfig:
        quant_config = Inkling2QuantConfig({"model": {"parameter_groups": []}})
        if args is not None:
            quant_config.online_quantization_config = OnlineQuantizationConfig(args)
        return VllmConfig(quant_config=quant_config)

    def build_a16(
        fmt: str,
        args: QuantizationConfigArgs | None = None,
        prefix: str = "model.layers.0.mlp",
    ) -> bool:
        with set_current_vllm_config(make_vllm_config(args)):
            return moe_module.Inkling2MoE(
                MOE_CONFIG, fmt, prefix=prefix
            ).experts.bf16_activations

    # GPU defaults when no override is configured.
    for is_mi3xx, expected_nvfp4, expected_mxfp8 in (
        (True, True, False),
        (False, True, True),
    ):
        monkeypatch.setattr("vllm.platforms.rocm.on_mi3xx", lambda v=is_mi3xx: v)
        assert build_a16("nvfp4") is expected_nvfp4
        assert build_a16("mxfp8") is expected_mxfp8

    # Global `moe.activation` overrides (including explicit `null` for bf16).
    monkeypatch.setattr("vllm.platforms.rocm.on_mi3xx", lambda: True)
    null_args = QuantizationConfigArgs(moe=QuantSpec(activation=None))
    assert build_a16("nvfp4", null_args) is True
    assert build_a16("mxfp8", null_args) is True

    monkeypatch.setattr("vllm.platforms.rocm.on_mi3xx", lambda: False)
    nvfp4_args = QuantizationConfigArgs(moe=QuantSpec(activation="nvfp4_per_token"))
    mxfp8_args = QuantizationConfigArgs(moe=QuantSpec(activation="mxfp8"))
    assert build_a16("nvfp4", nvfp4_args) is False
    assert build_a16("mxfp8", mxfp8_args) is False

    # Mismatched or unsupported activation keys fail loudly.
    with pytest.raises(ValueError, match="nvfp4_per_token"):
        build_a16("mxfp8", nvfp4_args, prefix="model.layers.20.mlp")
    with pytest.raises(ValueError, match="mxfp8"):
        build_a16("nvfp4", mxfp8_args, prefix="model.layers.0.mlp")
    bad_args = QuantizationConfigArgs(moe=QuantSpec(activation="fp8_per_token"))
    for fmt in ("nvfp4", "mxfp8"):
        with pytest.raises(ValueError, match="fp8_per_token"):
            build_a16(fmt, bad_args)

    # Per-layer `targets` override one format on mixed NVFP4/MXFP8 checkpoints.
    nvfp4_layers = QuantizationConfigArgs(
        targets={
            r"re:.*layers\.([0-9]|1[0-9])\.mlp\.experts": QuantSpec(
                activation="nvfp4_per_token"
            )
        }
    )
    assert build_a16("nvfp4", nvfp4_layers, prefix="model.layers.0.mlp") is False
    assert build_a16("mxfp8", nvfp4_layers, prefix="model.layers.20.mlp") is True

    monkeypatch.setattr("vllm.platforms.rocm.on_mi3xx", lambda: True)
    assert build_a16("nvfp4", nvfp4_layers, prefix="model.layers.0.mlp") is False
    assert build_a16("mxfp8", nvfp4_layers, prefix="model.layers.20.mlp") is False

    both_layers = QuantizationConfigArgs(
        targets={
            r"re:.*layers\.([0-9]|1[0-9])\.mlp\.experts": QuantSpec(
                activation="nvfp4_per_token"
            ),
            r"re:.*layers\.2[0-3]\.mlp\.experts": QuantSpec(activation=None),
        }
    )
    assert build_a16("nvfp4", both_layers, prefix="model.layers.0.mlp") is False
    assert build_a16("mxfp8", both_layers, prefix="model.layers.20.mlp") is True

    # Global `ignore` excludes layers from `moe.activation`, falling back to defaults.
    ignored_mxfp8 = QuantizationConfigArgs(
        moe=QuantSpec(activation="nvfp4_per_token"),
        ignore=[r"re:.*layers\.2[0-3]\.mlp\.experts"],
    )
    monkeypatch.setattr("vllm.platforms.rocm.on_mi3xx", lambda: False)
    assert build_a16("nvfp4", ignored_mxfp8, prefix="model.layers.0.mlp") is False
    assert build_a16("mxfp8", ignored_mxfp8, prefix="model.layers.20.mlp") is True
    monkeypatch.setattr("vllm.platforms.rocm.on_mi3xx", lambda: True)
    assert build_a16("mxfp8", ignored_mxfp8, prefix="model.layers.20.mlp") is False

    # Unsupported weight / Hadamard requests (direct or via target shorthands) fail.
    for bad_spec in (
        QuantizationConfigArgs(moe=QuantSpec(weight="mxfp4")),
        QuantizationConfigArgs(
            moe=QuantSpec(weight="mxfp4", activation="nvfp4_per_token")
        ),
        QuantizationConfigArgs(moe=QuantSpec(hadamard_size=32, activation=None)),
        QuantizationConfigArgs(targets={r"re:.*layers\.0\.mlp\.experts": "mxfp4"}),
    ):
        with pytest.raises(ValueError):
            build_a16("nvfp4", bad_spec, prefix="model.layers.0.mlp")
