# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MX linear kernels used under batch invariance must not depend on the
number of rows."""

import pytest
import torch
from torch.nn.parameter import Parameter
from utils import requires_mx, skip_if_not_cuda

from vllm.model_executor.kernels.linear import (
    AiterMxfp4LinearKernel,
    HummingMxFp6LinearKernel,
    HummingMxfp8LinearKernel,
    LinearLayerSpec,
    MxFp4LinearLayerConfig,
    init_linear_kernel,
)
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp4Dynamic,
    kMxfp6E2M3Static,
    kMxfp6E3M2Static,
)
from vllm.utils.import_utils import has_humming
from vllm.utils.torch_utils import set_default_torch_dtype, set_random_seed

SEED = 0

# E8M0 exponent half-width. With 4-bit operands and a narrow spread the fp32
# partial sums are exact, so a reordering of them would be invisible.
SCALE_SPREAD = 15

# AITER tunes its ASM GEMM for the N=8192 shapes.
MXFP4_CASES = [
    (4096, 2048),
    (2048, 6144),
    (4608, 7168),
    (8192, 2048),
    (8192, 1024),
    (8192, 14336),
]

MXFP8_CASES = [(4096, 2048), (2048, 6144), (1024, 768), (1536, 1024)]

# The untuned AITER MXFP4 configs switch at M = 9/33/65/129/257/513.
MXFP4_TOKEN_COUNTS = [
    1,
    2,
    8,
    9,
    16,
    32,
    33,
    64,
    65,
    128,
    129,
    256,
    257,
    512,
    513,
    1024,
    2048,
]

MXFP8_TOKEN_COUNTS = [1, 32, 64, 65, 128, 129, 256, 257, 512, 1024, 1025, 2048]

# Row 0 lands in the first tile of every decomposition, so it can stay
# invariant when the rest of the output does not.
CHECK_ROWS = [0, 1, 2, 3, 7, 15, 31]


def _probe(out: torch.Tensor) -> torch.Tensor:
    """The leading rows of an output, kept so the sweep does not hold every GEMM."""
    return out[: CHECK_ROWS[-1] + 1].clone()


def _variant_rows(probes: dict[int, torch.Tensor]) -> list[str]:
    """Rows whose contents changed with the number of rows in the launch."""
    failures = []
    for row in CHECK_ROWS:
        counts = [n for n in sorted(probes) if n > row]
        if not counts:
            continue
        reference = probes[counts[0]][row]
        variant = [n for n in counts if not torch.equal(probes[n][row], reference)]
        if variant:
            failures.append(f"row {row} changed at row counts {variant}")
    return failures


def _mxfp4_weights(n: int, k: int):
    """Packed E2M1 weights with E8M0 block scales, as the MXFP4 layer loads them."""
    weight = torch.randint(0, 255, (n, k // 2), dtype=torch.uint8, device="cuda")
    weight_scale = torch.randint(
        127 - SCALE_SPREAD,
        128 + SCALE_SPREAD,
        (n, k // 32),
        dtype=torch.uint8,
        device="cuda",
    )
    return weight, weight_scale


def _mxfp8_weights(n: int, k: int):
    """E4M3 weights with E8M0 block scales, as the MXFP8 layer stores them."""
    weight = (torch.randn(n, k, device="cuda") / 8).to(torch.float8_e4m3fn)
    weight_scale = torch.randint(
        127 - SCALE_SPREAD,
        128 + SCALE_SPREAD,
        (n, k // 32),
        dtype=torch.uint8,
        device="cuda",
    )
    return weight, weight_scale


@requires_mx
@pytest.mark.parametrize("n,k", MXFP4_CASES)
def test_mxfp4_linear_is_batch_invariant(n: int, k: int):
    """The kernel picks its GEMM per layer while loading, so
    VLLM_BATCH_INVARIANT (set by conftest) must be on before it is built."""
    pytest.importorskip("aiter")

    set_random_seed(SEED)
    with set_default_torch_dtype(torch.bfloat16):
        kernel = AiterMxfp4LinearKernel(
            MxFp4LinearLayerConfig(activation_quant_key=kMxfp4Dynamic)
        )
    weight, weight_scale = _mxfp4_weights(n, k)
    layer = torch.nn.Module()
    layer.weight = Parameter(weight, requires_grad=False)
    layer.weight_scale = Parameter(weight_scale, requires_grad=False)
    kernel.process_weights_after_loading(layer)
    x = torch.randn(max(MXFP4_TOKEN_COUNTS), k, device="cuda", dtype=torch.bfloat16)

    probes = {
        num_tokens: _probe(kernel.apply_weights(layer, x[:num_tokens]))
        for num_tokens in MXFP4_TOKEN_COUNTS
    }

    failures = _variant_rows(probes)
    assert not failures, (
        f"MXFP4 linear depends on the row count (N={n}, K={k}):\n  "
        + "\n  ".join(failures)
    )


@requires_mx
@pytest.mark.parametrize("n,k", MXFP8_CASES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mxfp8_linear_is_batch_invariant(n: int, k: int, dtype: torch.dtype):
    from vllm.model_executor.kernels.linear.mxfp8.rocm_native import (
        _mxfp8_dot_scaled_linear,
    )

    set_random_seed(SEED)
    weight, weight_scale = _mxfp8_weights(n, k)
    x = torch.randn(max(MXFP8_TOKEN_COUNTS), k, device="cuda", dtype=dtype)

    probes = {
        num_tokens: _probe(
            _mxfp8_dot_scaled_linear(x[:num_tokens], weight, weight_scale)
        )
        for num_tokens in MXFP8_TOKEN_COUNTS
    }

    failures = _variant_rows(probes)
    assert not failures, (
        f"MXFP8 linear depends on the row count (N={n}, K={k}, {dtype}):\n  "
        + "\n  ".join(failures)
    )


@skip_if_not_cuda
@pytest.mark.skipif(not has_humming(), reason="requires Humming")
@pytest.mark.parametrize("n,k", MXFP8_CASES)
def test_humming_mxfp8_linear_is_batch_invariant(
    default_vllm_config, dist_init, n: int, k: int
):
    """The layer captures Humming's compute config while loading, so
    VLLM_BATCH_INVARIANT (set by conftest) must be on before it is built."""
    default_vllm_config.kernel_config.linear_backend = "humming"
    set_random_seed(SEED)
    layer = ColumnParallelLinear(
        input_size=k,
        output_size=n,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=ModelOptMxFp8Config(
            is_checkpoint_mxfp8_serialized=True,
            kv_cache_quant_algo=None,
            exclude_modules=[],
        ),
        prefix="model.layers.0.self_attn.o_proj",
        disable_tp=True,
    ).cuda()
    assert type(layer.quant_method.kernel) is HummingMxfp8LinearKernel
    weight, weight_scale = _mxfp8_weights(n, k)
    layer.weight.data.copy_(weight)
    layer.weight_scale.data.copy_(weight_scale)
    layer.quant_method.process_weights_after_loading(layer)
    x = torch.randn(max(MXFP8_TOKEN_COUNTS), k, device="cuda", dtype=torch.bfloat16)

    probes = {
        num_tokens: _probe(layer.quant_method.apply(layer, x[:num_tokens]))
        for num_tokens in MXFP8_TOKEN_COUNTS
    }

    failures = _variant_rows(probes)
    assert not failures, (
        f"Humming MXFP8 linear depends on the row count (N={n}, K={k}):\n  "
        + "\n  ".join(failures)
    )


@skip_if_not_cuda
@pytest.mark.skipif(not has_humming(), reason="requires Humming")
@pytest.mark.parametrize("weight_key", [kMxfp6E2M3Static, kMxfp6E3M2Static])
def test_humming_mxfp6_linear_is_batch_invariant(default_vllm_config, weight_key):
    n, k = 1536, 1024
    default_vllm_config.kernel_config.linear_backend = "humming"
    set_random_seed(SEED)
    with set_default_torch_dtype(torch.bfloat16):
        kernel = init_linear_kernel(weight_key, None, LinearLayerSpec((n, k)))
    assert type(kernel) is HummingMxFp6LinearKernel
    layer = torch.nn.Module()
    weight = torch.randint(0, 256, (n, k * 6 // 8), dtype=torch.uint8, device="cuda")
    layer.weight = Parameter(weight, requires_grad=False)
    _, weight_scale = _mxfp4_weights(n, k)
    layer.weight_scale = Parameter(weight_scale, requires_grad=False)
    layer.input_size_per_partition, layer.output_partition_sizes = k, [n]
    layer.has_bias = False
    layer.params_dtype = torch.bfloat16
    kernel.process_weights_after_loading(layer)
    x = torch.randn(max(MXFP8_TOKEN_COUNTS), k, device="cuda", dtype=torch.bfloat16)

    probes = {
        num_tokens: _probe(kernel.apply_weights(layer, x[:num_tokens]))
        for num_tokens in MXFP8_TOKEN_COUNTS
    }

    failures = _variant_rows(probes)
    assert not failures, "\n  ".join(failures)
