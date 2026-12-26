# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import random
from unittest.mock import patch

import pytest
import torch

from tests.kernels.allclose_default import get_default_atol, get_default_rtol
from tests.kernels.utils import opcheck
from vllm.model_executor.layers.activation import (
    FastGELU,
    FatreluAndMul,
    GeluAndMul,
    MulAndSilu,
    NewGELU,
    QuickGELU,
    ReLUSquaredActivation,
    SiluAndMul,
    SiluAndMulWithClamp,
    SwigluOAIAndMul,
    SwigluStepAndMul,
    swiglustep_and_mul_triton,
)
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
    apply_moe_activation,
)
from vllm.model_executor.layers.fused_moe.utils import swiglu_limit_func
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

DTYPES = [torch.half, torch.bfloat16, torch.float]
NUM_TOKENS = [7, 83, 2048]  # Arbitrary values for testing
D = [512, 13824]  # Arbitrary values for testing
SEEDS = [0]
CUDA_DEVICES = [
    f"cuda:{i}" for i in range(1 if torch.accelerator.device_count() == 1 else 2)
]


def test_masked_moe_activation_rejects_unsupported_activation() -> None:
    input = torch.empty(1, 1, 2)
    output = torch.empty(1, 1, 1)
    valid_token_counts = torch.ones(1, dtype=torch.int32)

    with pytest.raises(NotImplementedError, match="relu2"):
        apply_moe_activation(
            MoEActivation.RELU2,
            output,
            input,
            valid_token_counts=valid_token_counts,
        )


def test_moe_silu_clamp_uses_native_xpu_fallback(
    default_vllm_config, monkeypatch
) -> None:
    monkeypatch.setattr(current_platform, "is_xpu", lambda: True)
    clamp_limit = 3.0
    input = torch.tensor([[12.0, -12.0, 8.0, -8.0], [-2.0, 2.0, -4.0, 4.0]])
    output = torch.empty(2, 2)

    apply_moe_activation(
        MoEActivation.SILU,
        output,
        input,
        activation_config=ApplyMoEActivationConfig(clamp_limit=clamp_limit),
    )

    expected = SiluAndMulWithClamp(clamp_limit, compile_native=False).forward_native(
        input
    )
    torch.testing.assert_close(output, expected)


def _assert_masked_moe_activation(
    activation: MoEActivation,
    activation_config: ApplyMoEActivationConfig,
    *,
    dtype: torch.dtype,
    mask_layout: str,
    d: int,
    max_num_tokens: int,
) -> None:
    device = CUDA_DEVICES[0]
    num_experts = 4
    input_dim = 2 * d if activation.is_gated else d
    if mask_layout == "flat":
        input = torch.randn(max_num_tokens, input_dim, dtype=dtype, device=device)
        valid_token_counts = torch.tensor(
            [max_num_tokens // 2], dtype=torch.int32, device=device
        )
        output = torch.full((max_num_tokens, d), 42.0, dtype=dtype, device=device)
    else:
        input = torch.randn(
            num_experts, max_num_tokens, input_dim, dtype=dtype, device=device
        )
        valid_token_counts = torch.tensor(
            [0, 1, max_num_tokens // 2, max_num_tokens],
            dtype=torch.int32,
            device=device,
        )
        output = torch.full(
            (num_experts, max_num_tokens, d), 42.0, dtype=dtype, device=device
        )

    apply_moe_activation(
        activation,
        output,
        input,
        activation_config=activation_config,
        valid_token_counts=valid_token_counts,
    )

    batched_input = input.view(-1, max_num_tokens, input_dim)
    batched_output = output.view(-1, max_num_tokens, d)
    for expert, num_tokens in enumerate(valid_token_counts.cpu().tolist()):
        if num_tokens:
            expected = torch.empty((num_tokens, d), dtype=dtype, device=device)
            apply_moe_activation(
                activation,
                expected,
                batched_input[expert, :num_tokens].clone(),
                activation_config=activation_config,
            )
            torch.testing.assert_close(
                batched_output[expert, :num_tokens],
                expected,
                atol=get_default_atol(output),
                rtol=get_default_rtol(output),
            )
        assert torch.all(batched_output[expert, num_tokens:] == 42.0)


@pytest.mark.parametrize(
    "activation",
    [
        "silu_and_mul",
        "mul_and_silu",
        "gelu",
        "gelu_tanh",
        "fatrelu",
        "swigluoai_and_mul",
        "swiglustep_and_mul",
    ],
)
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("d", D)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_act_and_mul(
    default_vllm_config,
    activation: str,
    num_tokens: int,
    d: int,
    dtype: torch.dtype,
    seed: int,
    device: str,
) -> None:
    set_random_seed(seed)
    torch.set_default_device(device)
    x = torch.randn(num_tokens, 2 * d, dtype=dtype)
    if activation == "silu_and_mul":
        layer = SiluAndMul(compile_native=False)
        fn = torch.ops._C.silu_and_mul
    if activation == "mul_and_silu":
        layer = MulAndSilu()
        fn = torch.ops._C.mul_and_silu
    elif activation == "gelu":
        layer = GeluAndMul(approximate="none")
        fn = torch.ops._C.gelu_and_mul
    elif activation == "gelu_tanh":
        layer = GeluAndMul(approximate="tanh")
        fn = torch.ops._C.gelu_tanh_and_mul
    elif activation == "fatrelu":
        threshold = random.uniform(0, 1)
        layer = FatreluAndMul(threshold)
        fn = torch.ops._C.fatrelu_and_mul
    elif activation == "swigluoai_and_mul":
        layer = SwigluOAIAndMul()
        fn = torch.ops._C.swigluoai_and_mul
    elif activation == "swiglustep_and_mul":
        layer = SwigluStepAndMul()
        fn = swiglustep_and_mul_triton
    out = layer(x)
    ref_out = layer.forward_native(x)
    if activation in ["swigluoai_and_mul", "swiglustep_and_mul"]:
        rtol = {
            # For fp16, change the relative tolerance from 1e-3 to 2e-3
            torch.float16: 2e-3,
            torch.bfloat16: 2e-2,
            torch.float: 1.3e-6,
        }

        def _get_rtol(output) -> float:
            return rtol[output.dtype]

        torch.testing.assert_close(
            out, ref_out, atol=get_default_atol(out), rtol=_get_rtol(out)
        )
    else:
        # The SiluAndMul, MulAndSilu, GELU and FatReLU implementations are
        # equivalent to the native PyTorch implementations, so we can do exact
        # comparison.
        torch.testing.assert_close(out, ref_out, atol=0.0, rtol=0.0)

    d = x.shape[-1] // 2
    output_shape = x.shape[:-1] + (d,)
    out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
    if activation == "fatrelu":
        opcheck(fn, (out, x, threshold))
    elif activation == "swigluoai_and_mul":
        opcheck(fn, (out, x, layer.alpha, layer.limit))
    elif activation != "swiglustep_and_mul":
        opcheck(fn, (out, x))


SWIGLU_LIMITS = [3.0, 7.0, 15.0]


@torch.inference_mode()
def test_swiglu_limit_func_without_routing_uses_output_buffer() -> None:
    x = torch.randn(7, 1024, dtype=torch.bfloat16, device="cuda")
    output = torch.empty(7, 512, dtype=x.dtype, device=x.device)

    swiglu_limit_func(output, x, swiglu_limit=7.0)
    gate, up = x.chunk(2, dim=-1)
    expected = torch.nn.functional.silu(gate.clamp(max=7.0)) * up.clamp(
        min=-7.0, max=7.0
    )

    torch.testing.assert_close(output, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    ("alpha", "beta"),
    [(1.0, 0.0), (1.702, 0.0), (1.0, 1.0)],
)
@pytest.mark.parametrize("swiglu_limit", SWIGLU_LIMITS)
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("d", D)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_silu_and_mul_with_clamp(
    default_vllm_config,
    alpha: float,
    beta: float,
    swiglu_limit: float,
    num_tokens: int,
    d: int,
    dtype: torch.dtype,
    seed: int,
    device: str,
) -> None:
    """SiluAndMulWithClamp: cuda kernel must match native reference."""
    set_random_seed(seed)
    torch.set_default_device(device)
    # Use large values to ensure clamping is exercised.
    x = torch.randn(num_tokens, 2 * d, dtype=dtype) * swiglu_limit * 2

    default_vllm_config.compilation_config.custom_ops = [
        "none",
        "+silu_and_mul_with_clamp",
    ]
    layer = SiluAndMulWithClamp(
        swiglu_limit,
        alpha=alpha,
        beta=beta,
        compile_native=False,
    )
    if current_platform.is_rocm():
        # forward_hip is always dispatched; the alpha/beta gate is checked
        # inside it at call time rather than picked at construction time, so
        # verify the actual routing by spying on the two candidate methods.
        assert layer._forward_method == layer.forward_hip
        with (
            patch.object(layer, "forward_cuda", wraps=layer.forward_cuda) as cuda_spy,
            patch.object(
                layer, "forward_native", wraps=layer.forward_native
            ) as native_spy,
        ):
            out = layer(x)
        if alpha == 1.0 and beta == 0.0:
            cuda_spy.assert_called_once()
            native_spy.assert_not_called()
        else:
            native_spy.assert_called_once()
            cuda_spy.assert_not_called()
    else:
        assert layer._forward_method == layer.forward_cuda
        out = layer(x)

    ref_out = layer.forward_native(x)

    rtol = {
        torch.float16: 2e-3,
        torch.bfloat16: 2e-2,
        torch.float: 1.3e-6,
    }
    torch.testing.assert_close(
        out, ref_out, atol=get_default_atol(out), rtol=rtol[out.dtype]
    )

    # Verify clamping is actually being applied: the clamped output should
    # differ from the unclamped SiluAndMul output when inputs are large.
    if alpha == 1.0 and beta == 0.0:
        unclamped_out = SiluAndMul.forward_native(x)
        assert not torch.equal(ref_out.float(), unclamped_out.float()), (
            "Input was not large enough to exercise the clamp; increase scale"
        )

    # Verify gate clamping semantics with a controlled scalar case.
    # gate=large_val is clamped to limit first, then silu(limit) * 1.0.
    x_gate = torch.tensor(
        [[swiglu_limit * 20.0, 1.0]], dtype=torch.float32, device=device
    )
    out_gate = SiluAndMulWithClamp(swiglu_limit, compile_native=False)(x_gate)
    expected_gate = torch.nn.functional.silu(
        torch.tensor(swiglu_limit, dtype=torch.float32)
    ).item()
    torch.testing.assert_close(
        out_gate,
        torch.tensor([[expected_gate]], dtype=torch.float32, device=device),
        atol=1e-3,
        rtol=1e-3,
    )

    # Verify up clamping semantics: up >> limit gets clamped to limit.
    x_up = torch.tensor(
        [[1.0, swiglu_limit * 20.0]], dtype=torch.float32, device=device
    )
    out_up = SiluAndMulWithClamp(swiglu_limit, compile_native=False)(x_up)
    silu_1 = torch.nn.functional.silu(torch.tensor(1.0)).item()
    torch.testing.assert_close(
        out_up,
        torch.tensor([[silu_1 * swiglu_limit]], dtype=torch.float32, device=device),
        atol=1e-3,
        rtol=1e-3,
    )

    # opcheck
    out_buf = torch.empty(x.shape[:-1] + (d,), dtype=dtype, device=device)
    opcheck(
        torch.ops._C.silu_and_mul_with_clamp,
        (out_buf, x, swiglu_limit, layer.alpha, layer.beta),
    )


MOE_ACTIVATION_CASES = [
    pytest.param(MoEActivation.SILU, ApplyMoEActivationConfig(), id="silu"),
    pytest.param(
        MoEActivation.SILU, ApplyMoEActivationConfig(clamp_limit=3.0), id="silu_clamp"
    ),
    pytest.param(MoEActivation.GELU, ApplyMoEActivationConfig(), id="gelu"),
    pytest.param(MoEActivation.GELU_TANH, ApplyMoEActivationConfig(), id="gelu_tanh"),
    pytest.param(
        MoEActivation.SITU,
        ApplyMoEActivationConfig(
            activation_situ_beta=1.5,
            activation_situ_linear_beta=2.0,
        ),
        id="situ",
    ),
    pytest.param(MoEActivation.SWIGLUOAI, ApplyMoEActivationConfig(), id="swigluoai"),
    pytest.param(
        MoEActivation.SWIGLUOAI_UNINTERLEAVE,
        ApplyMoEActivationConfig(clamp_limit=3.0, alpha=1.3, beta=0.5),
        id="swigluoai_uninterleave",
    ),
    pytest.param(MoEActivation.SWIGLUSTEP, ApplyMoEActivationConfig(), id="swiglustep"),
    pytest.param(
        MoEActivation.SILU_NO_MUL, ApplyMoEActivationConfig(), id="silu_no_mul"
    ),
    pytest.param(
        MoEActivation.GELU_NO_MUL, ApplyMoEActivationConfig(), id="gelu_no_mul"
    ),
    pytest.param(
        MoEActivation.GELU_TANH_NO_MUL,
        ApplyMoEActivationConfig(),
        id="gelu_tanh_no_mul",
    ),
    pytest.param(
        MoEActivation.RELU2_NO_MUL, ApplyMoEActivationConfig(), id="relu2_no_mul"
    ),
]


@pytest.mark.parametrize(("activation", "activation_config"), MOE_ACTIVATION_CASES)
@torch.inference_mode()
def test_masked_moe_activation_dispatch(
    default_vllm_config,
    activation: MoEActivation,
    activation_config: ApplyMoEActivationConfig,
) -> None:
    _assert_masked_moe_activation(
        activation,
        activation_config,
        dtype=torch.bfloat16,
        mask_layout="batched_experts",
        d=513,
        max_num_tokens=7,
    )


@pytest.mark.parametrize(
    ("activation", "activation_config", "mask_layout"),
    [
        pytest.param(
            MoEActivation.SILU,
            ApplyMoEActivationConfig(),
            "flat",
            id="flat",
        ),
        pytest.param(
            MoEActivation.SITU,
            ApplyMoEActivationConfig(
                activation_situ_beta=1.5,
                activation_situ_linear_beta=2.0,
            ),
            "batched_experts",
            id="batched-experts",
        ),
    ],
)
@torch.inference_mode()
def test_masked_moe_activation_grid_stride(
    default_vllm_config,
    activation: MoEActivation,
    activation_config: ApplyMoEActivationConfig,
    mask_layout: str,
) -> None:
    _assert_masked_moe_activation(
        activation,
        activation_config,
        dtype=torch.half,
        mask_layout=mask_layout,
        d=513,
        max_num_tokens=67,
    )


@torch.inference_mode()
def test_masked_moe_activation_opcheck(default_vllm_config) -> None:
    device = CUDA_DEVICES[0]
    input = torch.randn(2, 3, 64, dtype=torch.half, device=device)
    output = torch.empty(2, 3, 32, dtype=torch.half, device=device)
    valid_token_counts = torch.tensor([1, 3], dtype=torch.int32, device=device)
    opcheck(
        torch.ops._C.masked_moe_activation,
        (output, input, valid_token_counts, "silu", 0.0, 1.0, 0.0, 1.0, -1.0),
    )


@pytest.mark.parametrize(
    "activation",
    [
        (FastGELU, torch.ops._C.gelu_fast),
        (NewGELU, torch.ops._C.gelu_new),
        (QuickGELU, torch.ops._C.gelu_quick),
        (ReLUSquaredActivation, torch.ops._C.relu_squared),
    ],
)
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("d", D)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_activation(
    default_vllm_config,
    activation: type[torch.nn.Module],
    num_tokens: int,
    d: int,
    dtype: torch.dtype,
    seed: int,
    device: str,
) -> None:
    set_random_seed(seed)
    torch.set_default_device(device)
    x = torch.randn(num_tokens, d, dtype=dtype)
    layer = activation[0]()
    fn = activation[1]
    out = layer(x)
    ref_out = layer.forward_native(x)
    torch.testing.assert_close(
        out, ref_out, atol=get_default_atol(out), rtol=get_default_rtol(out)
    )

    out = torch.empty_like(x)
    opcheck(fn, (out, x))


HUMMING_ACTIVATION_CASES = MOE_ACTIVATION_CASES + [
    pytest.param(MoEActivation.RELU2, ApplyMoEActivationConfig(), id="relu2"),
]
HUMMING_ACTIVATION_CASES += [
    pytest.param(
        MoEActivation.SITU,
        ApplyMoEActivationConfig(
            activation_situ_beta=1.5,
            activation_situ_linear_beta=linear_beta,
        ),
        id=f"situ-linear-beta-{linear_beta}",
    )
    for linear_beta in (None, 0.0, -1.0)
]


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Humming requires CUDA")
@pytest.mark.parametrize(("activation", "activation_config"), HUMMING_ACTIVATION_CASES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(("num_tokens", "d"), [(1, 512), (7, 768), (83, 512)])
@torch.inference_mode()
def test_humming_activation_matches_framework(
    activation: MoEActivation,
    activation_config: ApplyMoEActivationConfig,
    dtype: torch.dtype,
    num_tokens: int,
    d: int,
) -> None:
    """Compare activation math/layouts without quantization or Hadamard error."""
    pytest.importorskip("humming")
    from humming.ops import process_input

    from vllm.model_executor.layers.quantization.utils.humming.activation import (
        get_humming_activation,
    )

    set_random_seed(0)
    width = d * 2 if activation.is_gated else d
    x = 4 * torch.randn(num_tokens, width, dtype=dtype, device=CUDA_DEVICES[0])
    # Exercise zero, saturation, and both sides of the clamp limits (3 and 7).
    edges = x.new_tensor([0, 0.001, 1, 2.99, 3, 3.01, 6.99, 7, 7.01, 8, 16])
    edges = torch.cat((-edges[1:].flip(0), edges))
    x[0] = edges[torch.arange(width, device=x.device) % edges.numel()]

    actual, _, _ = process_input(
        x,
        quant_mode="none",
        hadamard_block_size=0,
        **get_humming_activation(activation, activation_config),
    )
    expected = torch.empty(num_tokens, d, dtype=dtype, device=x.device)
    if activation == MoEActivation.RELU2:
        # apply_moe_activation has only the non-gated ReLU2 variant.
        gate, up = x.float().chunk(2, dim=-1)
        activated_gate = torch.empty_like(gate)
        apply_moe_activation(MoEActivation.RELU2_NO_MUL, activated_gate, gate.clone())
        expected.copy_(activated_gate * up)
    else:
        # The framework's non-gated ReLU2 path modifies its input in place.
        apply_moe_activation(
            activation, expected, x.clone(), activation_config=activation_config
        )
    torch.testing.assert_close(
        actual,
        expected,
        atol=get_default_atol(expected),
        rtol=get_default_rtol(expected),
    )


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="cuBLASLt gelubias epilogue requires NVIDIA CUDA",
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    ("shape", "out_features", "non_contiguous"),
    [
        ((1024, 1152), 4304, False),
        ((64, 4, 1152), 4304, False),
        ((256, 768), 3072, True),
    ],
)
@torch.inference_mode()
def test_fused_linear_gelu_tanh_accuracy_and_cudagraph(
    dtype: torch.dtype,
    shape: tuple[int, ...],
    out_features: int,
    non_contiguous: bool,
) -> None:
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.models.vision import (
        can_use_fused_linear_gelu_tanh,
        fused_linear_gelu_tanh,
    )

    set_random_seed(0)
    device = CUDA_DEVICES[0]
    in_features = shape[-1]
    linear = torch.nn.Linear(in_features, out_features, bias=True).to(
        device=device, dtype=dtype
    )
    linear.quant_method = UnquantizedLinearMethod()
    act_fn = torch.nn.GELU(approximate="tanh")
    assert can_use_fused_linear_gelu_tanh(linear, act_fn)

    if non_contiguous:
        x = torch.randn(*shape[:-1], in_features * 2, device=device, dtype=dtype)[
            ..., ::2
        ]
        assert not x.is_contiguous()
    else:
        x = torch.randn(*shape, device=device, dtype=dtype)

    expected = act_fn(torch.nn.functional.linear(x, linear.weight, linear.bias))
    actual = fused_linear_gelu_tanh(x, linear)
    assert actual is not None
    assert actual.shape == expected.shape
    torch.testing.assert_close(
        actual,
        expected,
        atol=get_default_atol(expected),
        rtol=get_default_rtol(expected),
    )

    # Verify CUDA graph capture & replay safety on the 2D Qwen3-VL shape.
    if len(shape) == 2 and not non_contiguous:
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device=device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                _ = fused_linear_gelu_tanh(x, linear)
        torch.cuda.current_stream(device=device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cg_out = fused_linear_gelu_tanh(x, linear)
        graph.replay()
        assert cg_out is not None
        torch.testing.assert_close(
            cg_out,
            expected,
            atol=get_default_atol(expected),
            rtol=get_default_rtol(expected),
        )


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="cuBLASLt gelubias epilogue requires NVIDIA CUDA",
)
@pytest.mark.parametrize(
    "case",
    [
        "gelu_none",
        "silu",
        "no_bias",
        "non_unquantized",
        "gather_output",
        "skip_bias_add",
        "base_layer",
        "lora_a_stacked",
        "batch_invariant",
        "explicit_linear_backend",
    ],
)
def test_can_use_fused_linear_gelu_tanh_guards(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vllm.envs as envs
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.kernel import KernelConfig
    from vllm.model_executor.layers.linear import (
        LinearMethodBase,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.models.vision import can_use_fused_linear_gelu_tanh

    class _DummyQuantMethod(LinearMethodBase):
        def create_weights(self, *args, **kwargs):
            raise NotImplementedError

        def apply(self, *args, **kwargs):
            raise NotImplementedError

    # Positive control: default unquantized CUDA linear + GELU(approximate='tanh').
    linear = torch.nn.Linear(64, 128, bias=True)
    linear.quant_method = UnquantizedLinearMethod()
    act_fn: torch.nn.Module = torch.nn.GELU(approximate="tanh")
    assert can_use_fused_linear_gelu_tanh(linear, act_fn)

    # Single-factor negative cases (each changes exactly one condition).
    if case == "gelu_none":
        act_fn = torch.nn.GELU(approximate="none")
    elif case == "silu":
        act_fn = torch.nn.SiLU()
    elif case == "no_bias":
        linear = torch.nn.Linear(64, 128, bias=False)
        linear.quant_method = UnquantizedLinearMethod()
    elif case == "non_unquantized":
        linear.quant_method = _DummyQuantMethod()
    elif case == "gather_output":
        linear.gather_output = True
    elif case == "skip_bias_add":
        linear.skip_bias_add = True
    elif case == "base_layer":
        linear.base_layer = torch.nn.Identity()
    elif case == "lora_a_stacked":
        linear.lora_a_stacked = ()
    elif case == "batch_invariant":
        envs.disable_envs_cache()
        monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
        assert "VLLM_BATCH_INVARIANT" not in envs.__dict__
    elif case == "explicit_linear_backend":
        cfg = VllmConfig(kernel_config=KernelConfig(linear_backend="flashinfer_cudnn"))
        with set_current_vllm_config(cfg):
            assert not can_use_fused_linear_gelu_tanh(linear, act_fn)
        return

    assert not can_use_fused_linear_gelu_tanh(linear, act_fn)


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="cuBLASLt gelubias epilogue requires NVIDIA CUDA",
)
@pytest.mark.parametrize(
    "case",
    [
        "cpu_input",
        "cpu_weight",
        "fp32_all",
        "dtype_mismatch_weight",
        "dtype_mismatch_bias",
        "empty_input",
        "grad_enabled",
        "post_init_base_layer",
        "post_init_lora_a_stacked",
        "forward_pre_hook",
        "forward_hook",
        "act_forward_pre_hook",
        "act_forward_hook",
    ],
)
@torch.no_grad()
def test_fused_linear_gelu_tanh_runtime_guards(case: str) -> None:
    from vllm.model_executor.models.vision import fused_linear_gelu_tanh

    device = CUDA_DEVICES[0]
    linear = torch.nn.Linear(64, 128, bias=True).to(device=device, dtype=torch.bfloat16)
    act_fn = torch.nn.GELU(approximate="tanh")
    x = torch.randn(8, 64, device=device, dtype=torch.bfloat16)

    # Positive control under @torch.no_grad(): fusion must succeed.
    assert fused_linear_gelu_tanh(x, linear, act_fn) is not None

    if case == "cpu_input":
        x = x.cpu()
    elif case == "cpu_weight":
        linear = linear.cpu()
    elif case == "fp32_all":
        linear = linear.float()
        x = x.float()
    elif case == "dtype_mismatch_weight":
        linear.weight = torch.nn.Parameter(linear.weight.half())
    elif case == "dtype_mismatch_bias":
        linear.bias = torch.nn.Parameter(linear.bias.half())
    elif case == "empty_input":
        x = torch.empty(0, 64, device=device, dtype=torch.bfloat16)
    elif case == "grad_enabled":
        with torch.enable_grad():
            assert fused_linear_gelu_tanh(x, linear, act_fn) is None
        return
    elif case == "post_init_base_layer":
        linear.base_layer = torch.nn.Identity()
    elif case == "post_init_lora_a_stacked":
        linear.lora_a_stacked = ()
    elif case == "forward_pre_hook":
        linear.register_forward_pre_hook(lambda mod, inp: None)
    elif case == "forward_hook":
        linear.register_forward_hook(lambda mod, inp, out: None)
    elif case == "act_forward_pre_hook":
        act_fn.register_forward_pre_hook(lambda mod, inp: None)
    elif case == "act_forward_hook":
        act_fn.register_forward_hook(lambda mod, inp, out: out * 0.5)

    assert fused_linear_gelu_tanh(x, linear, act_fn) is None


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="cuBLASLt gelubias epilogue requires NVIDIA CUDA",
)
@torch.inference_mode()
def test_vit_mlp_fused_linear_gelu_integration(
    default_vllm_config, dist_init, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Integration test with real Qwen3_VisionMLP and SiglipMLP modules."""
    from transformers import SiglipVisionConfig

    import vllm.envs as envs
    import vllm.model_executor.models.qwen3_vl as qwen3_vl_mod
    import vllm.model_executor.models.siglip as siglip_mod
    from vllm.model_executor.models.vision import fused_linear_gelu_tanh

    set_random_seed(0)
    device = CUDA_DEVICES[0]
    dtype = torch.bfloat16

    def _spy_fused(mod):
        hits: list[bool] = []

        def _wrapped(*args, **kwargs):
            res = fused_linear_gelu_tanh(*args, **kwargs)
            hits.append(res is not None)
            return res

        monkeypatch.setattr(mod, "fused_linear_gelu_tanh", _wrapped)
        return hits

    # 1. Qwen3_VisionMLP (return_bias=False on ColumnParallelLinear)
    qwen_hits = _spy_fused(qwen3_vl_mod)
    qwen_mlp = qwen3_vl_mod.Qwen3_VisionMLP(
        in_features=128,
        hidden_features=256,
        bias=True,
        act_fn=torch.nn.GELU(approximate="tanh"),
    ).to(device=device, dtype=dtype)
    for param in qwen_mlp.parameters():
        torch.nn.init.normal_(param, std=0.02)
    assert qwen_mlp._use_fused_fc1_gelu

    fc1_calls = {"n": 0}
    orig_fc1_fwd = qwen_mlp.linear_fc1.forward

    def _counted_fc1_fwd(*args, **kwargs):
        fc1_calls["n"] += 1
        return orig_fc1_fwd(*args, **kwargs)

    monkeypatch.setattr(qwen_mlp.linear_fc1, "forward", _counted_fc1_fwd)

    x = torch.randn(32, 1, 128, device=device, dtype=dtype)
    fused_out = qwen_mlp(x)
    assert qwen_hits == [True]
    assert fc1_calls["n"] == 0

    qwen_mlp._use_fused_fc1_gelu = False
    ref_out = qwen_mlp(x)
    assert fc1_calls["n"] == 1
    torch.testing.assert_close(
        fused_out,
        ref_out,
        atol=get_default_atol(ref_out),
        rtol=get_default_rtol(ref_out),
    )

    # Post-init activation hook modifying output must trigger fallback.
    qwen_mlp._use_fused_fc1_gelu = True
    handle = qwen_mlp.act_fn.register_forward_hook(lambda _m, _i, out: out * 0.5)
    hooked_out = qwen_mlp(x)
    assert qwen_hits[-1] is False
    assert fc1_calls["n"] == 2
    qwen_mlp._use_fused_fc1_gelu = False
    hooked_ref = qwen_mlp(x)
    torch.testing.assert_close(hooked_out, hooked_ref)
    handle.remove()

    # Post-init LoRA replacement must fall back to the wrapper's forward().
    qwen_mlp._use_fused_fc1_gelu = True
    called = {"wrapped": False}

    class _FakeLoRAWrapper(torch.nn.Module):
        def __init__(self, base: torch.nn.Module) -> None:
            super().__init__()
            self.base_layer = base

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            called["wrapped"] = True
            return self.base_layer(inp)

    qwen_mlp.linear_fc1 = _FakeLoRAWrapper(qwen_mlp.linear_fc1)
    _ = qwen_mlp(x)
    assert called["wrapped"]

    # 2. SiglipMLP (return_bias=True on ColumnParallelLinear)
    siglip_hits = _spy_fused(siglip_mod)
    siglip_cfg = SiglipVisionConfig(
        hidden_size=128,
        intermediate_size=256,
        hidden_act="gelu_pytorch_tanh",
    )
    siglip_mlp = siglip_mod.SiglipMLP(siglip_cfg).to(device=device, dtype=dtype)
    for param in siglip_mlp.parameters():
        torch.nn.init.normal_(param, std=0.02)
    assert siglip_mlp._use_fused_fc1_gelu

    sig_fc1_calls = {"n": 0}
    orig_sig_fc1 = siglip_mlp.fc1.forward

    def _counted_sig_fc1(*args, **kwargs):
        sig_fc1_calls["n"] += 1
        return orig_sig_fc1(*args, **kwargs)

    monkeypatch.setattr(siglip_mlp.fc1, "forward", _counted_sig_fc1)

    x_sig = torch.randn(32, 128, device=device, dtype=dtype)
    sig_fused = siglip_mlp(x_sig)
    assert siglip_hits == [True]
    assert sig_fc1_calls["n"] == 0

    siglip_mlp._use_fused_fc1_gelu = False
    sig_ref = siglip_mlp(x_sig)
    assert sig_fc1_calls["n"] == 1
    torch.testing.assert_close(
        sig_fused,
        sig_ref,
        atol=get_default_atol(sig_ref),
        rtol=get_default_rtol(sig_ref),
    )

    # Activation hook on SiglipMLP must also trigger fallback and preserve output.
    siglip_mlp._use_fused_fc1_gelu = True
    sig_handle = siglip_mlp.activation_fn.register_forward_hook(
        lambda _m, _i, out: out * 0.5
    )
    sig_hooked = siglip_mlp(x_sig)
    assert siglip_hits[-1] is False
    assert sig_fc1_calls["n"] == 2
    siglip_mlp._use_fused_fc1_gelu = False
    sig_hooked_ref = siglip_mlp(x_sig)
    torch.testing.assert_close(sig_hooked, sig_hooked_ref)
    sig_handle.remove()

    # 3. VLLM_BATCH_INVARIANT disables fusion without polluting vllm.envs.
    envs.disable_envs_cache()
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    assert "VLLM_BATCH_INVARIANT" not in envs.__dict__
    qwen_bi = qwen3_vl_mod.Qwen3_VisionMLP(
        in_features=128,
        hidden_features=256,
        bias=True,
        act_fn=torch.nn.GELU(approximate="tanh"),
    )
    assert not qwen_bi._use_fused_fc1_gelu
