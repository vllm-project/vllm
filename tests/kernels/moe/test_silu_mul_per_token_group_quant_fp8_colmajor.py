# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    _per_token_group_quant_fp8_colmajor,
    silu_mul_per_token_group_quant_fp8_colmajor,
    silu_mul_quant_fp8_packed_triton,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import get_fp8_min_max
from vllm.platforms import current_platform
from vllm.triton_utils import triton
from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used
from vllm.utils.torch_utils import set_random_seed

DEVICE = current_platform.device_type
FLOAT8_DTYPE = current_platform.fp8_dtype()
GROUP_SIZE = 128


def reference_quant(x: torch.Tensor, use_ue8m0: bool):
    """Reference triton quant kernel from,
    vllm.model_executor.layers.quantization.utils.fp8_utils
    """
    x_q = torch.empty_like(x, device=x.device, dtype=FLOAT8_DTYPE)

    # Allocate the scale tensor in column-major format.
    shape = (x.shape[-1] // GROUP_SIZE,) + x.shape[:-1]
    x_s = torch.empty(shape, device=x.device, dtype=torch.float32).permute(-1, -2)

    M = x.numel() // GROUP_SIZE
    N = GROUP_SIZE
    BLOCK = triton.next_power_of_2(N)
    # heuristics for number of warps
    num_warps = min(max(BLOCK // 256, 1), 8)
    num_stages = 1

    fp8_min, fp8_max = get_fp8_min_max()

    _per_token_group_quant_fp8_colmajor[(M,)](
        x,
        x_q,
        x_s,
        GROUP_SIZE,
        x.shape[1],
        x.stride(0),
        x_s.stride(1),
        eps=1e-10,
        fp8_min=fp8_min,
        fp8_max=fp8_max,
        use_ue8m0=use_ue8m0,
        BLOCK=BLOCK,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return x_q, x_s


def reference(x: torch.Tensor, use_ue8m0: bool) -> tuple[torch.Tensor, torch.Tensor]:
    T, N = x.size()
    ref_act_out = torch.empty((T, N // 2), dtype=torch.bfloat16, device=DEVICE)
    torch.ops._C.silu_and_mul(ref_act_out, x)
    return reference_quant(ref_act_out, use_ue8m0)


def reference_with_clamp(
    x: torch.Tensor, use_ue8m0: bool, clamp_limit: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-clamp inputs (gate from above, up symmetric) at the input dtype to
    match the C++ compute() template, then run the standard silu_and_mul +
    quant reference."""
    N_2 = x.size(1) // 2
    dtype = x.dtype
    gate = x[..., :N_2].to(torch.float32).clamp(max=clamp_limit).to(dtype)
    up = (
        x[..., N_2:]
        .to(torch.float32)
        .clamp(min=-clamp_limit, max=clamp_limit)
        .to(dtype)
    )
    return reference(torch.cat([gate, up], dim=-1), use_ue8m0)


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA/ROCm graph test")
def test_packed_quant_skips_empty_row_tiles_on_graph_replay():
    # 512 rows and group size 128 select four-row tiles.
    set_random_seed(42)
    x = torch.randn((512, 1024), device=DEVICE, dtype=torch.bfloat16)
    ids = torch.full((512,), -1, device=DEVICE, dtype=torch.int32)
    ref_q, ref_s = silu_mul_quant_fp8_packed_triton(x)
    silu_mul_quant_fp8_packed_triton(x, row_expert_ids=ids)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q, scales = silu_mul_quant_fp8_packed_triton(x, row_expert_ids=ids)

    for live_count in (0, 5):
        ids[128 : 128 + live_count] = 1
        q.view(torch.uint8).fill_(91)
        scales.fill_(-1)
        graph.replay()
        live = ids >= 0
        empty = ~live.reshape(-1, 4).any(dim=1).repeat_interleave(4)
        assert torch.equal(q.view(torch.uint8)[live], ref_q.view(torch.uint8)[live])
        assert torch.equal(scales[live], ref_s[live])
        assert (q.view(torch.uint8)[empty] == 91).all()
        assert (scales[empty] == -1).all()


@pytest.mark.parametrize("T", [0, 1, 16, 17, 128, 129, 256, 512])
@pytest.mark.parametrize("N", [128 * 2, 256 * 2, 768 * 2, 2048 * 2, 7168 * 2])
def test_silu_mul_fp8_quant_deep_gemm(T: int, N: int):
    set_random_seed(42)

    input = torch.rand((T, N), dtype=torch.bfloat16, device=DEVICE)

    use_ue8m0 = is_deep_gemm_e8m0_used()

    # Test
    output, output_scales = silu_mul_per_token_group_quant_fp8_colmajor(
        input, use_ue8m0=use_ue8m0
    )

    # Reference
    ref_output, ref_output_scales = reference(input, use_ue8m0)

    torch.testing.assert_close(output.to(torch.float32), ref_output.to(torch.float32))
    torch.testing.assert_close(output_scales, ref_output_scales)


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="Triton kernel")
def test_silu_quant_ue8m0_rounding_boundary():
    # With gate 32, the group maxima are 446, 448 and 450 around FP8 max.
    up = torch.tensor([13.9375, 14.0, 14.0625], device=DEVICE, dtype=torch.bfloat16)
    gate = torch.full_like(up, 32)
    x = torch.cat((gate, up)).repeat_interleave(GROUP_SIZE)[None, :]

    _, scales = silu_mul_quant_fp8_packed_triton(x)
    assert scales.T.view(torch.uint8)[0, :3].tolist() == [127, 127, 128]


@pytest.mark.parametrize(
    "counts", [[0, 1, 127, 128, 129, 0, 257, 13], [128] * 8, [0] * 8]
)
@pytest.mark.parametrize("group_size", [32, 128])
@pytest.mark.parametrize("scale_format", ["packed", "float32", "ceil_ue8m0"])
@pytest.mark.parametrize("hidden_size", [256, 2048])
@pytest.mark.parametrize("clamp_limit", [None, 10.0])
@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA/ROCm graph test")
def test_silu_quant_skips_expert_padding_on_graph_replay(
    counts: list[int],
    group_size: int,
    scale_format: str,
    hidden_size: int,
    clamp_limit: float | None,
):
    """Live rows match dense quantization; gaps stay untouched as counts change."""
    alignment = 128
    capacity = sum(triton.cdiv(n, alignment) * alignment for n in counts)
    # Exercise unused capacity as well as the gaps between experts.
    capacity = max(capacity, alignment)
    if counts != [128] * 8:
        capacity += alignment
    x = torch.randn((capacity, 2 * hidden_size), device=DEVICE, dtype=torch.bfloat16)
    x *= 16
    clean_x = x.clone()
    ends = torch.empty(len(counts), device=DEVICE, dtype=torch.int32)
    output_dtype = (
        torch.float8_e4m3fn
        if scale_format == "packed"
        else current_platform.fp8_dtype()
    )
    output = torch.empty((capacity, hidden_size), device=DEVICE, dtype=output_dtype)

    def set_counts(values):
        positions = []
        mask = torch.zeros(capacity, device=DEVICE, dtype=torch.bool)
        start = 0
        for count in values:
            mask[start : start + count] = True
            positions.append(start + count)
            start += triton.cdiv(count, alignment) * alignment
        ends.copy_(torch.tensor(positions, device=DEVICE, dtype=torch.int32))
        return mask

    def quantize(x, output=None, **kwargs):
        if scale_format == "packed":
            return silu_mul_quant_fp8_packed_triton(
                x,
                group_size=group_size,
                output_q=output,
                clamp_limit=clamp_limit,
                **kwargs,
            )
        return silu_mul_per_token_group_quant_fp8_colmajor(
            x,
            group_size=group_size,
            output=output,
            clamp_limit=clamp_limit,
            use_ue8m0=scale_format == "ceil_ue8m0",
            **kwargs,
        )

    def invoke():
        return quantize(
            x,
            output=output,
            expert_ends=ends,
            expert_alignment=alignment,
        )

    set_counts(counts)
    invoke()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual_q, actual_s = invoke()

    for values in (counts, counts[::-1]):
        live = set_counts(values)
        x.copy_(clean_x)
        x[~live] = float("nan")
        output.view(torch.uint8).fill_(91)
        graph.replay()
        reference_q, reference_s = quantize(x)
        assert actual_q.dtype == reference_q.dtype
        torch.testing.assert_close(
            actual_q.view(torch.uint8)[live],
            reference_q.view(torch.uint8)[live],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(actual_s[live], reference_s[live], rtol=0, atol=0)
        assert torch.all(actual_q.view(torch.uint8)[~live] == 91)


@pytest.mark.parametrize("T", [128, 256, 512])
@pytest.mark.parametrize("N", [128 * 2, 256 * 2, 768 * 2, 2048 * 2, 7168 * 2])
@pytest.mark.parametrize("clamp_limit", [7.0, 10.0])
def test_silu_mul_fp8_quant_deep_gemm_clamp(T: int, N: int, clamp_limit: float):
    set_random_seed(42)

    # Use a wide distribution so values routinely exceed both clamp limits and
    # the clamp branch is actually exercised (uniform [0, 1) inputs would never
    # trigger it).
    input = torch.randn((T, N), dtype=torch.bfloat16, device=DEVICE) * 8.0

    use_ue8m0 = is_deep_gemm_e8m0_used()

    # Test
    output, output_scales = silu_mul_per_token_group_quant_fp8_colmajor(
        input, use_ue8m0=use_ue8m0, clamp_limit=clamp_limit
    )

    # Reference
    ref_output, ref_output_scales = reference_with_clamp(input, use_ue8m0, clamp_limit)

    torch.testing.assert_close(output.to(torch.float32), ref_output.to(torch.float32))
    torch.testing.assert_close(output_scales, ref_output_scales)


def _relu2_mxfp8_reference(x: torch.Tensor, group_size: int):
    """bf16 relu(x)², then FP8 with a UE8M0 scale = amax / 448 rounded up to a
    power of two, per `group_size` columns."""
    y = torch.relu(x.float()).square().to(torch.bfloat16).float()
    blocks = y.view(y.shape[0], -1, group_size)
    amax = blocks.abs().amax(-1).clamp(min=1e-10)
    bits = (amax * (1.0 / 448.0)).view(torch.int32)
    exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).int()
    inv_scale = ((254 - exponent) << 23).view(torch.float32)
    q = (blocks * inv_scale[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.view(y.shape), exponent.to(torch.uint8)


def _unpack_ue8m0(packed: torch.Tensor, rows: int, groups: int) -> torch.Tensor:
    """[rows, groups] scale bytes from the int32 MN-major packed layout."""
    out = packed[:rows].contiguous().view(torch.uint8).view(rows, -1)
    return out[:, :groups]


@pytest.mark.parametrize("group_size", [32, 128])
@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="Triton kernel")
def test_relu2_quant_matches_ue8m0_ceil(group_size: int):
    """Non-gated ReLU²: bit-exact FP8 values and UE8M0 scales."""
    set_random_seed(0)
    M, N = 300, 4096
    x = torch.randn(M, N, device=DEVICE, dtype=torch.bfloat16) * 3

    q, s = silu_mul_quant_fp8_packed_triton(x, group_size=group_size, relu2=True)
    ref_q, ref_s = _relu2_mxfp8_reference(x, group_size)

    torch.testing.assert_close(
        q.view(torch.uint8), ref_q.view(torch.uint8), atol=0, rtol=0
    )
    scales = _unpack_ue8m0(s, M, N // group_size)
    torch.testing.assert_close(scales, ref_s, atol=0, rtol=0)
