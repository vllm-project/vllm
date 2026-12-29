# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.kernels.triton.fused_sigmoid_gate_mul import fused_sigmoid_gate_mul
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kFp8StaticTensorSym,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

DTYPES = [torch.bfloat16, torch.float16, torch.float32]
# Odd token counts, non-power-of-2 and large hidden, plus an empty batch.
SHAPES = [(1, 512), (3, 1792), (17, 4096), (128, 8192), (1023, 2048), (0, 1024)]
requires_cuda = pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="fused_sigmoid_gate_mul Triton kernel requires a CUDA/ROCm device",
)


_TOLS = {
    torch.float32: (1e-6, 1e-5),
    torch.float16: (2e-3, 2e-3),
    torch.bfloat16: (1e-2, 1e-2),
}


@requires_cuda
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_fused_sigmoid_gate_mul_correctness(shape: tuple[int, int], dtype: torch.dtype):
    """The fused kernel must match `x * torch.sigmoid(gate)` and must not
    write in place."""
    set_random_seed(13)
    num_tokens, hidden = shape
    x = torch.randn(num_tokens, hidden, dtype=dtype, device="cuda")
    # Scale the gate to exercise both tails of the sigmoid.
    gate = torch.randn(num_tokens, hidden, dtype=dtype, device="cuda") * 4

    result, scale = fused_sigmoid_gate_mul(x, gate)
    assert scale is None
    reference = x * torch.sigmoid(gate)

    if result.numel() > 0:
        assert result.data_ptr() != x.data_ptr()
    atol, rtol = _TOLS[dtype]
    torch.testing.assert_close(result, reference, atol=atol, rtol=rtol)


@requires_cuda
@torch.inference_mode()
def test_fused_sigmoid_gate_mul_offset_row_view():
    """A row-offset (contiguous but misaligned-pointer) view must compile and
    match eager -- this exercises the unaligned pointer specialization."""
    set_random_seed(13)
    base_x = torch.randn(65, 1023, dtype=torch.bfloat16, device="cuda")
    base_g = torch.randn(65, 1023, dtype=torch.bfloat16, device="cuda")
    x, gate = base_x[1:], base_g[1:]

    result, _ = fused_sigmoid_gate_mul(x, gate)
    reference = x * torch.sigmoid(gate)

    torch.testing.assert_close(result, reference, atol=1e-2, rtol=1e-2)


@torch.inference_mode()
def test_fused_sigmoid_gate_mul_fallback_noncontiguous():
    """Non-CUDA or non-contiguous inputs take the eager fallback (CPU-safe)."""
    x = torch.randn(64, 256, dtype=torch.float32).t()
    gate = torch.randn(64, 256, dtype=torch.float32).t()
    assert not x.is_contiguous()

    result, _ = fused_sigmoid_gate_mul(x, gate)
    expected = x * torch.sigmoid(gate)

    torch.testing.assert_close(result, expected, atol=0.0, rtol=0.0)


def _fp8_codes(q: torch.Tensor) -> torch.Tensor:
    """Sign-magnitude e4m3 bytes -> ordered ints (+0 == -0)."""
    b = q.view(torch.uint8).int()
    return torch.where(b >= 128, -(b & 0x7F), b)


@requires_cuda
@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(89),
    reason="FP8 (e4m3fn) output requires NVIDIA SM89+",
)
# o_proj input widths at TP1 (6144) and TP2 (3072) of a 24x256-head model.
@pytest.mark.parametrize("shape", [(1, 6144), (37, 6144), (5, 3072), (300, 4096)])
@torch.inference_mode()
def test_fused_sigmoid_gate_mul_fp8_matches_chain(shape: tuple[int, int]):
    """The FP8 output (fused o_proj input quant) equals the bf16 kernel
    followed by static scaled_fp8_quant."""
    from vllm import _custom_ops as ops

    g = torch.Generator(device="cuda").manual_seed(shape[0])
    x = torch.randn(shape, generator=g, dtype=torch.bfloat16, device="cuda") * 8
    gate = torch.randn(shape, generator=g, dtype=torch.bfloat16, device="cuda") * 4
    scale = torch.tensor([0.02], device="cuda")

    ref_q, _ = ops.scaled_fp8_quant(
        fused_sigmoid_gate_mul(x, gate)[0], scale, group_shape=(-1, -1)
    )
    q, out_scale = fused_sigmoid_gate_mul(x, gate, scale, kFp8StaticTensorSym)
    assert out_scale is scale

    assert q.dtype == torch.float8_e4m3fn
    assert ref_q.float().abs().max().item() == 448.0
    # Arch-dependent compilation flips occasional bf16 rounding boundaries;
    # codes must be within one FP8 step.
    dist = (_fp8_codes(q) - _fp8_codes(ref_q)).abs()
    assert dist.max().item() <= 1
    assert (dist > 0).float().mean().item() <= 1e-4


@requires_cuda
@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(89),
    reason="FP8 (e4m3fn) output requires NVIDIA SM89+",
)
@torch.inference_mode()
def test_fused_sigmoid_gate_mul_fp8_strided_gate_falls_back():
    """A strided gate view (num_heads == 1 per TP rank keeps the packed qkv
    row stride through reshape) cannot run the fused kernel; the FP8 path
    must quantize the eager result instead of asserting."""
    from vllm import _custom_ops as ops

    x = torch.randn(5, 128, dtype=torch.bfloat16, device="cuda")
    packed = torch.randn(5, 256, dtype=torch.bfloat16, device="cuda")
    gate = packed[:, :128].view(5, 1, 128).reshape(5, 128)
    assert not gate.is_contiguous()
    scale = torch.tensor([0.02], device="cuda")

    ref_q, _ = ops.scaled_fp8_quant(
        x * torch.sigmoid(gate), scale, group_shape=(-1, -1)
    )
    q, out_scale = fused_sigmoid_gate_mul(x, gate, scale, kFp8StaticTensorSym)
    assert out_scale is scale

    assert q.dtype == torch.float8_e4m3fn
    assert torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8))


@requires_cuda
@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(89),
    reason="FP8 (e4m3fn) output requires NVIDIA SM89+",
)
@pytest.mark.parametrize(
    "shape", [(1, 6144), (17, 6144), (5, 3072), (37, 1792), (0, 128)]
)
@pytest.mark.parametrize("strided_gate", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_fused_sigmoid_gate_mul_block_fp8_matches_chain(shape, strided_gate, dtype):
    """Block FP8 preserves the rounded gate product and CUTLASS scale layout."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
    )

    generator = torch.Generator(device="cuda").manual_seed(shape[0])
    x = torch.randn(shape, generator=generator, dtype=dtype, device="cuda")
    x[:, :128] = 0
    gate_shape = (shape[0], shape[1] * 2) if strided_gate else shape
    gate = torch.randn(gate_shape, generator=generator, dtype=dtype, device="cuda")[
        :, : shape[1]
    ]
    q, scale = fused_sigmoid_gate_mul(x, gate, key=kFp8Dynamic128Sym)
    assert q.shape == x.shape
    assert q.dtype == torch.float8_e4m3fn
    assert scale.shape == (shape[0], shape[1] // 128)
    if not q.numel():
        return
    ref_q, ref_scale = per_token_group_quant_fp8(
        fused_sigmoid_gate_mul(x, gate)[0],
        128,
        column_major_scales=True,
        use_ue8m0=False,
    )
    torch.testing.assert_close(scale, ref_scale, atol=1e-7, rtol=1e-6)
    assert scale.stride() == (1, shape[0])
    dist = (_fp8_codes(q) - _fp8_codes(ref_q)).abs()
    assert dist.max().item() <= 1
    assert (dist > 0).float().mean().item() <= 1e-4


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA-only Triton kernel")
@torch.inference_mode()
def test_minicpm5_attention_gate_reuses_kernel_across_token_counts(monkeypatch):
    """MiniCPM5's strided gate must not recompile for each new prompt length,
    which stalls the step that first sees it."""
    from triton import knobs

    from vllm.models.minicpm5_moe.nvidia.attention import apply_attention_gate

    def check(num_tokens: int) -> None:
        out = torch.randn(num_tokens, 512, dtype=torch.bfloat16, device="cuda")
        # Q and the gate are interleaved per head.
        q_gate = torch.randn(num_tokens, 4, 256, dtype=torch.bfloat16, device="cuda")
        gate = q_gate[..., 128:]
        expected = out * gate.reshape(out.shape).sigmoid()
        assert torch.equal(apply_attention_gate(out, gate), expected)

    set_random_seed(13)
    check(8)
    compiled = []
    monkeypatch.setattr(
        knobs.runtime, "jit_post_compile_hook", lambda **kw: compiled.append(kw)
    )
    for num_tokens in (1, 7, 129, 1003):
        check(num_tokens)
    assert not compiled
