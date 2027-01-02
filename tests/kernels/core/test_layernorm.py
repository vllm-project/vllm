# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.kernels.quant_utils import FP8_DTYPE
from tests.kernels.utils import fp8_allclose, fp8_ulp_distance, opcheck
from vllm import ir
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, LayerNorm, RMSNorm
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

if current_platform.is_rocm():
    from vllm.platforms.rocm import on_gfx90a

    on_mi250 = on_gfx90a()
else:
    on_mi250 = False

DTYPES = [torch.half, torch.bfloat16, torch.float]
NUM_TOKENS = [7, 83, 4096]  # Arbitrary values for testing
HIDDEN_SIZES = [8, 768, 769, 5120, 5125, 8192]  # Arbitrary values for testing
ADD_RESIDUAL = [False, True] if not on_mi250 else [True]
SEEDS = [0]
CUDA_DEVICES = [
    f"cuda:{i}" for i in range(1 if torch.accelerator.device_count() == 1 else 2)
]


def _rms_norm_tolerance(dtype: torch.dtype) -> dict[str, float]:
    return ir.ops.rms_norm.get_tolerance(dtype)


def _rms_norm_reference(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    epsilon: float,
    variance_size: int | None = None,
) -> torch.Tensor:
    orig_dtype = x.dtype
    x = x.float()
    x_var = x if variance_size is None else x[..., :variance_size]
    variance = x_var.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + epsilon)
    if weight is not None:
        x = x.to(weight.dtype) * weight
    return x.to(orig_dtype)


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("add_residual", ADD_RESIDUAL)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@pytest.mark.parametrize("strided_input", [False, True])
@torch.inference_mode()
def test_rms_norm(
    default_vllm_config,
    num_tokens: int,
    hidden_size: int,
    add_residual: bool,
    dtype: torch.dtype,
    seed: int,
    device: str,
    strided_input: bool,
) -> None:
    set_random_seed(seed)
    torch.set_default_device(device)
    layer = RMSNorm(hidden_size).to(dtype=dtype)
    layer.weight.data.normal_(mean=1.0, std=0.1)
    scale = 1 / (2 * hidden_size)
    last_dim = 2 * hidden_size if strided_input else hidden_size
    x = torch.randn(num_tokens, last_dim, dtype=dtype)
    x = x[..., :hidden_size]
    assert x.is_contiguous() != strided_input
    x *= scale
    residual = x.new_empty_strided(x.size(), x.stride()) if add_residual else None
    if residual is not None:
        residual.normal_(std=scale)

    # NOTE(woosuk): The reference implementation should be executed first
    # because the custom kernel is in-place.
    ref_out = layer.forward_native(x, residual)
    out = layer(x, residual)
    # NOTE(woosuk): LayerNorm operators (including RMS) typically have larger
    # numerical errors than other operators because they involve reductions.
    # Therefore, we use a larger tolerance.
    if add_residual:
        torch.testing.assert_close(out[0], ref_out[0], atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(out[1], ref_out[1], atol=1e-2, rtol=1e-2)
    else:
        torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)

    if residual is not None:
        opcheck(
            torch.ops._C.fused_add_rms_norm,
            (x, residual, layer.weight.data, layer.variance_epsilon),
        )
    else:
        opcheck(
            torch.ops._C.rms_norm, (out, x, layer.weight.data, layer.variance_epsilon)
        )


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("add_residual", ADD_RESIDUAL)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_rms_norm_weightless(
    default_vllm_config,
    num_tokens: int,
    hidden_size: int,
    add_residual: bool,
    dtype: torch.dtype,
    seed: int,
    device: str,
) -> None:
    set_random_seed(seed)
    torch.set_default_device(device)
    layer = RMSNorm(hidden_size, has_weight=False).to(dtype=dtype)
    x = torch.randn(num_tokens, hidden_size, dtype=dtype)
    residual = torch.randn_like(x) if add_residual else None

    ref_out = layer.forward_native(x, residual)
    out = layer(x, residual)
    tol = _rms_norm_tolerance(dtype)
    if add_residual:
        torch.testing.assert_close(out[0], ref_out[0], **tol)
        torch.testing.assert_close(out[1], ref_out[1], **tol)
    else:
        torch.testing.assert_close(out, ref_out, **tol)

    if residual is not None:
        opcheck(
            torch.ops._C.fused_add_rms_norm,
            (x, residual, None, layer.variance_epsilon),
        )
    else:
        opcheck(
            torch.ops._C.rms_norm,
            (out, x, None, layer.variance_epsilon),
        )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("has_weight", [True, False])
@torch.inference_mode()
def test_rms_norm_eager_uses_fused_cuda_kernel(
    default_vllm_config, monkeypatch, dtype, has_weight
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = CUDA_DEVICES[0]
    hidden_size = 5120
    layer = RMSNorm(hidden_size, eps=1e-5, has_weight=has_weight).to(
        device=device, dtype=dtype
    )
    if has_weight:
        layer.weight.data.normal_(mean=1.0, std=0.1)
    # Non-contiguous input exercises the layout handling of the CUDA kernel.
    x = torch.randn(7, 2 * hidden_size, dtype=dtype, device=device)[..., :hidden_size]

    calls = []
    orig_rms_norm = torch.ops._C.rms_norm

    def spy(out, inp, weight, eps):
        calls.append(tuple(inp.shape))
        return orig_rms_norm(out, inp, weight, eps)

    monkeypatch.setattr(torch.ops._C, "rms_norm", spy)
    with ir.ops.rms_norm.set_priority(["native"]):
        out = layer(x)

    assert calls == [(7, hidden_size)]
    ref = _rms_norm_reference(
        x, layer.weight.data if has_weight else None, layer.variance_epsilon
    )
    torch.testing.assert_close(out, ref, **_rms_norm_tolerance(dtype))


@pytest.mark.parametrize("case", ["weight_dtype", "variance_size", "rank"])
@torch.inference_mode()
def test_rms_norm_eager_falls_back_to_reference(
    default_vllm_config, monkeypatch, case
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = CUDA_DEVICES[0]
    hidden_size = 1024
    if case == "weight_dtype":
        layer = RMSNorm(hidden_size, dtype=torch.float32).to(device=device)
        x = torch.randn(4, hidden_size, dtype=torch.bfloat16, device=device)
    elif case == "variance_size":
        layer = RMSNorm(hidden_size, var_hidden_size=4).to(
            device=device, dtype=torch.bfloat16
        )
        x = torch.randn(4, hidden_size, dtype=torch.bfloat16, device=device)
    else:
        layer = RMSNorm(hidden_size).to(device=device, dtype=torch.bfloat16)
        x = torch.randn(2, 2, 3, 1, hidden_size, dtype=torch.bfloat16, device=device)

    def fail(*args, **kwargs):
        raise AssertionError("fused rms_norm should not run")

    monkeypatch.setattr(torch.ops._C, "rms_norm", fail)
    with ir.ops.rms_norm.set_priority(["native"]):
        out = layer(x)

    ref = _rms_norm_reference(
        x,
        layer.weight.data,
        layer.variance_epsilon,
        layer.variance_size_override,
    )
    torch.testing.assert_close(out, ref, **_rms_norm_tolerance(x.dtype))


@torch.inference_mode()
def test_rms_norm_cpu_uses_reference(default_vllm_config) -> None:
    layer = RMSNorm(64, eps=1e-5, dtype=torch.bfloat16).to(device="cpu")
    x = torch.randn(3, 64, dtype=torch.bfloat16, device="cpu")
    out = layer(x)
    ref = _rms_norm_reference(x, layer.weight.data, layer.variance_epsilon)
    torch.testing.assert_close(out, ref, **_rms_norm_tolerance(x.dtype))


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("add_residual", ADD_RESIDUAL)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("quant_scale", [0.01, 1.0, 10.0])
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@pytest.mark.parametrize("strided_input", [False, True])
def test_fused_rms_norm_quant(
    num_tokens: int,
    hidden_size: int,
    add_residual: bool,
    dtype: torch.dtype,
    quant_scale: float,
    seed: int,
    device: str,
    strided_input: bool,
) -> None:
    set_random_seed(seed)
    torch.set_default_device(device)

    weight = torch.empty(hidden_size, dtype=dtype).normal_(mean=1.0, std=0.1)
    scale = 1 / (2 * hidden_size)
    last_dim = 2 * hidden_size if strided_input else hidden_size
    x_base = torch.randn(num_tokens, last_dim, dtype=dtype)
    x = x_base[..., :hidden_size]
    assert x.is_contiguous() != strided_input

    x *= scale
    if add_residual:
        residual = torch.randn_like(x) * scale
        residual_fused = residual.clone()
    else:
        residual = residual_fused = None

    out_norm = torch.empty_like(x)
    out_quant = torch.empty_like(x, dtype=FP8_DTYPE)
    out_quant_fused = torch.empty_like(out_quant)

    quant_scale_t = torch.tensor(quant_scale, dtype=torch.float32)

    if add_residual:
        torch.ops._C.fused_add_rms_norm_static_fp8_quant(
            out_quant_fused, x, residual_fused, weight, quant_scale_t, 1e-6
        )

        # Unfused kernel is in-place so it goes second
        # Also use a separate clone of x to avoid modifying the input
        x_unfused_base = x_base.clone()
        x_unfused = x_unfused_base[..., :hidden_size]
        assert x_unfused.is_contiguous() != strided_input
        torch.ops._C.fused_add_rms_norm(x_unfused, residual, weight, 1e-6)
        torch.ops._C.static_scaled_fp8_quant(
            out_quant, x_unfused.contiguous(), quant_scale_t
        )

        torch.accelerator.synchronize()
        torch.testing.assert_close(residual_fused, residual, atol=1e-2, rtol=1e-2)
        opcheck(
            torch.ops._C.fused_add_rms_norm_static_fp8_quant,
            (out_quant_fused, x, residual_fused, weight, quant_scale_t, 1e-6),
        )
    else:
        torch.ops._C.rms_norm_static_fp8_quant(
            out_quant_fused, x, weight, quant_scale_t, 1e-6
        )

        torch.ops._C.rms_norm(out_norm, x, weight, 1e-6)
        torch.ops._C.static_scaled_fp8_quant(out_quant, out_norm, quant_scale_t)

        opcheck(
            torch.ops._C.rms_norm_static_fp8_quant,
            (out_quant_fused, x, weight, quant_scale_t, 1e-6),
        )

    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx950

        if on_gfx950() and dtype == torch.float16 and not add_residual:
            # Fusion may round normalized FP16 across an E4M3 boundary on gfx950.
            assert fp8_allclose(out_quant_fused, out_quant, rtol=0.125, atol=2e-3)
            assert int(fp8_ulp_distance(out_quant_fused, out_quant).max()) <= 1
        else:
            # Fused and unfused FP8 paths can land on opposite sides of an E4M3
            # tie; tolerate a tiny number of isolated fp8 outliers on ROCm.
            ulp = fp8_ulp_distance(out_quant, out_quant_fused)
            max_outliers = ulp.numel() // 100_000 + 8
            num_outliers = int((ulp > 0).sum().item())
            assert num_outliers <= max_outliers, (
                f"FP8 quant mismatch: {num_outliers} fp8 outliers "
                f"(allowed {max_outliers})"
            )
    else:
        torch.testing.assert_close(
            out_quant.to(dtype=torch.float32),
            out_quant_fused.to(dtype=torch.float32),
            atol=1e-3,
            rtol=1e-3,
        )


@torch.inference_mode()
def test_gemma_rms_norm_mixed_input_weight_dtype(default_vllm_config) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    device = CUDA_DEVICES[0]
    torch.set_default_device(device)

    num_tokens, hidden_size = 32, 1024
    x = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
    layer = GemmaRMSNorm(hidden_size, eps=1e-6).to(device=device)
    layer.weight.data.normal_(mean=0.0, std=0.1)

    # Gemma uses fp32 weight parameter while activations can be bf16.
    assert layer.weight.dtype == torch.float32
    out = layer(x)

    x_fp32 = x.float()
    weight_fp32 = layer.weight.data.float() + 1.0
    variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
    ref = (x_fp32 * torch.rsqrt(variance + layer.variance_epsilon) * weight_fp32).to(
        x.dtype
    )

    assert out.dtype == x.dtype
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("shape", [(0, 128), (3, 100), (2, 37, 1152), (256, 1024)])
@pytest.mark.parametrize("add_scale", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_fused_add_layer_norm(
    default_vllm_config,
    shape: tuple[int, ...],
    add_scale: bool,
    dtype: torch.dtype,
) -> None:
    set_random_seed(0)
    torch.set_default_device(CUDA_DEVICES[0])
    hidden_size = shape[-1]
    layer = LayerNorm(hidden_size, eps=1e-6, enforce_enable=True).to(dtype=dtype)
    assert layer.weight is not None and layer.bias is not None
    layer.weight.data.normal_(mean=1.0, std=0.1)
    layer.bias.data.normal_(std=0.1)
    x = torch.randn(*shape, dtype=dtype)
    residual = torch.randn_like(x)
    scale = torch.randn(hidden_size, dtype=dtype) * 0.1 + 1.0 if add_scale else None

    ref_out, ref_res = layer.forward_native(x, residual, scale)
    out, res = layer.forward_cuda(x, residual, scale)
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(res, ref_res, atol=1e-2, rtol=1e-2)
