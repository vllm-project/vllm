# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AiterPreshuffledFp8BlockScaledMMKernel.

Selection: the model must opt in, the plain AITER blockscale GEMM is preferred,
and the bpreshuffle one only takes shapes whose plain table is less tuned than
its own. That runs on any ROCm arch with aiter.

On the GPU (gfx950): the kernel shuffles the weight, quantizes the activation
with a column-major scale and runs the AITER bpreshuffle GEMM, whose output
must match a native torch reference. The GEMM itself is covered by AITER's
op_tests and by the ck_bpreshuffle rows of test_w8a8_block_fp8_aiter_matmul.
What only these tests cover is the QuantFP8 -> AITER group quant -> GEMM scale
layout and the weight shuffle, so the cases use M > 1 (one row has no layout to
get wrong)."""

import importlib.util

import pytest
import torch

from tests.kernels.quant_utils import (
    native_per_token_group_quant_fp8,
    native_w8a8_block_matmul,
)
from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.kernels.linear.scaled_mm.aiter import (
    AiterPreshuffledFp8BlockScaledMMKernel,
)
from vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel import (
    FP8ScaledMMLinearLayerConfig,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_and_maybe_dequant_weights,
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
    scaled_dequantize,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv


def _on_gfx950() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


pytestmark = [
    pytest.mark.skipif(
        not (current_platform.is_rocm() and importlib.util.find_spec("aiter")),
        reason="Requires ROCm + aiter",
    ),
    pytest.mark.usefixtures("default_vllm_config"),
]

requires_gfx950 = pytest.mark.skipif(not _on_gfx950(), reason="Requires gfx950")

BLOCK = 128
# Mean relative error of the bf16 output; the same bound as the CK rows of
# test_w8a8_block_fp8_aiter_matmul. CK split-K configs reduce partial sums
# into the bf16 output with atomics, which costs about one bf16 rounding.
REL_TOL = 5e-3


@pytest.fixture(autouse=True)
def aiter_linear_on(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    rocm_aiter_ops.refresh_env_variables()
    yield
    monkeypatch.undo()
    rocm_aiter_ops.refresh_env_variables()


def _config(n: int, k: int) -> FP8ScaledMMLinearLayerConfig:
    return FP8ScaledMMLinearLayerConfig(
        weight_quant_key=kFp8Static128BlockSym,
        activation_quant_key=kFp8Dynamic128Sym,
        input_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        weight_shape=(n, k),
    )


def _fp8_weight(n: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    fp8_dtype = current_platform.fp8_dtype()
    fp8_info = torch.finfo(fp8_dtype)
    w = ((torch.rand(n, k, device="cuda") - 0.5) * 2 * fp8_info.max).clamp(
        min=fp8_info.min, max=fp8_info.max
    )
    ws = torch.rand(cdiv(n, BLOCK), cdiv(k, BLOCK), device="cuda") * 1e-2
    return w.to(fp8_dtype), ws


def _layer(w: torch.Tensor, ws: torch.Tensor) -> torch.nn.Module:
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
    layer.weight_scale_inv = torch.nn.Parameter(ws.clone(), requires_grad=False)
    return layer


def _reference(x: torch.Tensor, w: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
    x_q, x_s = native_per_token_group_quant_fp8(x, BLOCK)
    return native_w8a8_block_matmul(x_q, w, x_s, ws, [BLOCK, BLOCK], x.dtype)


def _rel_diff(out: torch.Tensor, ref: torch.Tensor) -> float:
    out, ref = out.float(), ref.float()
    return (torch.mean(torch.abs(out - ref)) / torch.mean(torch.abs(ref))).item()


# 576 is a multiple of 16, not of 128; (16384, 1536) is DeepSeek-V4 wq_b at TP4.
@requires_gfx950
@pytest.mark.parametrize(("n", "k"), [(576, 7168), (16384, 1536)])
@pytest.mark.parametrize("m", [33, 4096])
def test_preshuffled_gemm_matches_reference(m: int, n: int, k: int) -> None:
    torch.manual_seed(0)
    w, ws = _fp8_weight(n, k)
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")

    kernel = AiterPreshuffledFp8BlockScaledMMKernel(_config(n, k))
    layer = _layer(w, ws)
    kernel.process_weights_after_loading(layer)

    assert layer.aiter_bpreshuffled
    assert not torch.equal(layer.weight.view(torch.uint8), w.view(torch.uint8))

    out = kernel.apply_weights(layer, x)

    assert out.shape == (m, n)
    assert _rel_diff(out, _reference(x, w, ws)) < REL_TOL


@requires_gfx950
def test_dequant_reads_preshuffled_weight() -> None:
    # MLA reads kv_b_proj back through get_and_maybe_dequant_weights; for a
    # preshuffled weight it runs the layer on an identity matrix.
    n, k = 2048, 4096
    torch.manual_seed(0)
    w, ws = _fp8_weight(n, k)

    kernel = AiterPreshuffledFp8BlockScaledMMKernel(_config(n, k))
    layer = _layer(w, ws)
    kernel.process_weights_after_loading(layer)
    assert layer.aiter_bpreshuffled

    method = object.__new__(Fp8LinearMethod)
    method.use_marlin = False
    method.use_deep_gemm = False
    method.block_quant = True
    method.weight_block_size = [BLOCK, BLOCK]
    method.fp8_linear = kernel
    layer.quant_method = method
    layer.weight_block_size = [BLOCK, BLOCK]
    layer.input_size_per_partition = k

    out = get_and_maybe_dequant_weights(layer, out_dtype=torch.bfloat16)
    ref = scaled_dequantize(w, ws, group_shape=[BLOCK, BLOCK], out_dtype=torch.bfloat16)

    assert out.shape == (n, k)
    assert _rel_diff(out, ref) < REL_TOL


@pytest.mark.parametrize(
    ("plain", "shuffled", "triton", "gfx950", "opted_in", "picks_bpreshuffle"),
    [
        (0, 15, False, True, True, True),  # plain table empty: bpreshuffle
        (6, 15, False, True, True, True),  # plain tuned at a few M only
        (15, 15, False, True, True, False),  # tie: keep the checkpoint layout
        (15, 6, False, True, True, False),
        (15, 0, False, True, True, False),  # bpreshuffle untuned
        (0, 0, False, True, True, False),
        (0, 15, True, True, True, False),  # the plain Triton GEMM is tuned
        (0, 15, False, False, True, False),  # gfx942 / gfx1250: never taken
        (0, 15, False, True, False, False),  # the model has not opted in
    ],
)
def test_selection_is_opt_in_and_plain_first(
    monkeypatch: pytest.MonkeyPatch,
    plain: int,
    shuffled: int,
    triton: bool,
    gfx950: bool,
    opted_in: bool,
    picks_bpreshuffle: bool,
) -> None:
    def tuned_m_count(n: int, k: int, preshuffled: bool) -> int:
        return shuffled if preshuffled else plain

    monkeypatch.setattr(
        rocm_aiter_ops, "blockscale_tuned_m_count", staticmethod(tuned_m_count)
    )
    monkeypatch.setattr(
        rocm_aiter_ops, "is_triton_gemm_w8a8_tuned", lambda n, k: triton
    )
    monkeypatch.setattr(rocm_aiter_ops, "is_linear_fp8_enabled", lambda: True)
    # The kernel is gated to gfx950; CI may run on another arch.
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx950", lambda: gfx950)
    config = FP8ScaledMMLinearLayerConfig(
        weight_quant_key=kFp8Static128BlockSym,
        activation_quant_key=kFp8Dynamic128Sym,
        input_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        weight_shape=(2048, 4096),
        allow_weight_preshuffle=opted_in,
    )

    ok, reason = AiterPreshuffledFp8BlockScaledMMKernel.can_implement(config)

    assert ok is picks_bpreshuffle, reason
