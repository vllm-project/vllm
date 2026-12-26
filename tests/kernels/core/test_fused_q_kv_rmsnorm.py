# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness + large-token-count launch tests for fused_q_kv_rmsnorm.

Before the grid-dim fix the kernel used grid `(2, num_tokens)`, which hit
CUDA's 65535 grid-y cap for `num_tokens >= 65536` and failed with
`Triton Error [CUDA]: invalid argument` at every large chunked-prefill
profile run. These tests pin the new grid layout.
"""

from __future__ import annotations

import pytest
import torch

from vllm.models.common.ops.fused_qk_rmsnorm import (
    fused_q_kv_rmsnorm,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="fused_q_kv_rmsnorm requires a CUDA/ROCm/XPU device",
)

DEVICE = current_platform.device_type


@pytest.mark.skipif(not current_platform.is_cuda(), reason="DeepGEMM requires CUDA")
@pytest.mark.parametrize("num_tokens", [0, 1, 8, 17, 129, 1024, 65536])
@pytest.mark.parametrize("q_size", [1024, 1536])
@pytest.mark.parametrize(
    "use_ue8m0,packed", [(False, False), (True, False), (True, True)]
)
def test_deepseek_v4_query_quant_matches_separate(
    num_tokens, q_size, use_ue8m0, packed
):
    """Preserve strided query input, normalization rounding and native scales."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
        per_token_group_quant_fp8_packed_for_deepgemm,
    )
    from vllm.models.deepseek_v4.common.ops.query_quant import fused_q_kv_rmsnorm_quant

    torch.manual_seed(0)
    x = torch.randn(num_tokens + 1, q_size + 512, device=DEVICE, dtype=torch.bfloat16)[
        1:
    ]
    x[:1] = 0
    x[1:2] *= 1e-20
    q, kv = x.split([q_size, 512], -1)
    qw = torch.randn(q_size, device=DEVICE, dtype=x.dtype)
    kvw = torch.randn(512, device=DEVICE, dtype=x.dtype)
    result, kv_out = fused_q_kv_rmsnorm_quant(
        q, kv, qw, kvw, 1e-6, use_ue8m0=use_ue8m0, packed=packed
    )
    assert result.orig_shape == q.shape and result.orig_dtype == q.dtype
    assert result.data.stride() == (q_size, 1)
    if not num_tokens:
        assert result.scale.numel() == kv_out.numel() == 0
        return
    q_ref, kv_ref = fused_q_kv_rmsnorm(q, kv, qw, kvw, 1e-6)
    if packed:
        q_ref, scale_ref = per_token_group_quant_fp8_packed_for_deepgemm(
            q_ref, 128, use_ue8m0=True
        )
    else:
        q_ref, scale_ref = per_token_group_quant_fp8(
            q_ref,
            128,
            use_ue8m0=use_ue8m0,
            column_major_scales=True,
            tma_aligned_scales=True,
        )
    torch.testing.assert_close(kv_out, kv_ref, rtol=0, atol=0)
    torch.testing.assert_close(result.data.float(), q_ref.float(), rtol=0, atol=0)
    torch.testing.assert_close(result.scale, scale_ref, rtol=0, atol=0)


def _ref_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    x_f32 = x.to(torch.float32)
    variance = x_f32.pow(2).mean(dim=-1, keepdim=True)
    y = x_f32 * torch.rsqrt(variance + eps) * w.to(torch.float32)
    return y.to(x.dtype)


@pytest.mark.parametrize("num_tokens", [1, 17, 1024, 8192])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fused_q_kv_rmsnorm_correctness(num_tokens: int, dtype: torch.dtype):
    torch.manual_seed(0)
    device = DEVICE
    q_size, kv_size = 192, 576
    qr = torch.randn(num_tokens, q_size, dtype=dtype, device=device)
    kv = torch.randn(num_tokens, kv_size, dtype=dtype, device=device)
    qw = torch.randn(q_size, dtype=dtype, device=device)
    kvw = torch.randn(kv_size, dtype=dtype, device=device)
    eps = 1e-6

    qr_out, kv_out = fused_q_kv_rmsnorm(qr, kv, qw, kvw, eps)

    qr_ref = _ref_rmsnorm(qr, qw, eps)
    kv_ref = _ref_rmsnorm(kv, kvw, eps)

    tol = dict(rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(qr_out, qr_ref, **tol)
    torch.testing.assert_close(kv_out, kv_ref, **tol)


@pytest.mark.parametrize("num_tokens", [1, 16])
def test_fused_q_kv_rmsnorm_outputs_are_packed(num_tokens: int):
    """Regression guard: the outputs must be packed row-major even when the
    inputs are column slices of a wider fused-projection buffer.

    empty_like preserves the strides of size-1 dims, so with num_tokens == 1
    a [1, q_size] slice of a [1, q_size + kv_size] buffer used to produce a
    qr_out with row stride q_size + kv_size. Downstream dispatchers that
    require packed row-major inputs then reject the tensor and silently fall
    back to a slower GEMM path on every decode step."""
    device = DEVICE
    dtype = torch.bfloat16
    q_size, kv_size = 192, 576
    fused = torch.randn(num_tokens, q_size + kv_size, dtype=dtype, device=device)
    qr, kv = fused.split([q_size, kv_size], dim=-1)
    qw = torch.randn(q_size, dtype=dtype, device=device)
    kvw = torch.randn(kv_size, dtype=dtype, device=device)
    eps = 1e-6

    qr_out, kv_out = fused_q_kv_rmsnorm(qr, kv, qw, kvw, eps)

    assert qr_out.stride() == (q_size, 1)
    assert kv_out.stride() == (kv_size, 1)

    qr_ref = _ref_rmsnorm(qr, qw, eps)
    kv_ref = _ref_rmsnorm(kv, kvw, eps)
    tol = dict(rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(qr_out, qr_ref, **tol)
    torch.testing.assert_close(kv_out, kv_ref, **tol)


@pytest.mark.parametrize("num_tokens", [65535, 65536, 131072])
def test_fused_q_kv_rmsnorm_launches_past_grid_y_cap(num_tokens: int):
    """Regression guard: grid used to be (2, num_tokens), hitting CUDA's
    65535 grid-y cap at num_tokens >= 65536. The new grid (num_tokens, 2)
    lifts that bound to 2**31-1."""
    device = DEVICE
    dtype = torch.bfloat16
    q_size, kv_size = 192, 576
    qr = torch.randn(num_tokens, q_size, dtype=dtype, device=device)
    kv = torch.randn(num_tokens, kv_size, dtype=dtype, device=device)
    qw = torch.randn(q_size, dtype=dtype, device=device)
    kvw = torch.randn(kv_size, dtype=dtype, device=device)

    qr_out, kv_out = fused_q_kv_rmsnorm(qr, kv, qw, kvw, 1e-6)
    # spot-check a couple of rows against the torch reference
    for row in (0, num_tokens // 2, num_tokens - 1):
        torch.testing.assert_close(
            qr_out[row],
            _ref_rmsnorm(qr[row : row + 1], qw, 1e-6)[0],
            rtol=1e-2,
            atol=1e-2,
        )
        torch.testing.assert_close(
            kv_out[row],
            _ref_rmsnorm(kv[row : row + 1], kvw, 1e-6)[0],
            rtol=1e-2,
            atol=1e-2,
        )


@pytest.mark.skipif(
    not current_platform.has_device_capability(100), reason="MXFP8 needs Blackwell"
)
@pytest.mark.parametrize("num_tokens", [0, 1, 17, 128, 129, 1024])
@pytest.mark.parametrize("q_size", [384, 1280, 1344])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fused_q_kv_rmsnorm_quant_matches_separate(num_tokens, q_size, dtype):
    """Preserve native MXFP8 rounding and all swizzled scale padding bytes."""
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    from vllm.models.deepseek_v41.common.ops.query_quant import (
        fused_q_kv_rmsnorm_quant,
    )

    torch.manual_seed(0)
    kv_size = 512
    x = torch.randn(num_tokens, q_size + kv_size, device=DEVICE, dtype=dtype)
    x[:1] = 0
    x[1:2] *= 1e-30
    qr, kv = x.split([q_size, kv_size], -1)
    qw = torch.randn(q_size, device=DEVICE, dtype=x.dtype)
    kvw = torch.randn(kv_size, device=DEVICE, dtype=x.dtype)
    eps = 1e-20
    result = fused_q_kv_rmsnorm_quant(qr, kv, qw, kvw, eps)
    assert result[0].orig_dtype == dtype
    assert result[0].orig_shape == qr.shape
    if not num_tokens:
        assert result[0].data.shape == qr.shape
        assert result[0].scale.numel() == 0
        assert result[1].shape == kv.shape
        return
    qr_ref, kv_ref = fused_q_kv_rmsnorm(qr, kv, qw, kvw, eps)
    q_ref, scale_ref = mxfp8_e4m3_quantize(qr_ref, is_sf_swizzled_layout=True)
    for replay in (False, True):
        if replay:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = fused_q_kv_rmsnorm_quant(qr, kv, qw, kvw, eps)
            graph.replay()
        torch.testing.assert_close(
            result[0].data.view(torch.uint8), q_ref.view(torch.uint8), rtol=0, atol=0
        )
        torch.testing.assert_close(result[0].scale, scale_ref, rtol=0, atol=0)
        torch.testing.assert_close(result[1], kv_ref, rtol=0, atol=0)


def tie_rope_table(q: torch.Tensor, positions: torch.Tensor, scale_inv: float):
    """A [max_pos, 64] cos || sin table (no rotation) whose rows at
    `positions` put head 0's rotated RoPE pairs within an FP32 ulp or two of
    an E4M3 rounding tie (after `scale_inv`): the even dim of even pairs, the
    odd dim of odd ones. There the CUDA kernel's FMA contraction of
    `even * cos - odd * sin` and `even * sin + odd * cos` decides the FP8
    byte, which random tables almost never expose."""
    g = torch.Generator(device=DEVICE).manual_seed(q.shape[0])
    table = torch.rand((1 << 16, 64), device=DEVICE, generator=g) * 2 - 1
    even = q[:, 0, 448::2].double()
    odd = q[:, 0, 449::2].double()
    sin = table[positions, 32:].double()
    # Midpoints of adjacent E4M3 values in [2, 4), 1/4 apart, either sign.
    steps = torch.randint(0, 8, even.shape, device=DEVICE, generator=g)
    signs = torch.randint(0, 2, even.shape, device=DEVICE, generator=g) * 2 - 1
    tie = signs * (2.125 + steps.double() / 4) / scale_inv
    tune_odd = torch.arange(32, device=DEVICE) % 2 == 1
    cos = torch.where(tune_odd, (tie - even * sin) / odd, (tie + odd * sin) / even)
    table[positions, :32] = cos.float()
    return table


@pytest.mark.skipif(
    not current_platform.has_device_capability(100), reason="MXFP8 needs Blackwell"
)
@pytest.mark.parametrize("tokens", [1, 48])
@pytest.mark.parametrize("kv_scale", [1.0, 2.5])
def test_norm_kv_insert_matches_the_kv_insert_bitwise(
    tokens: int, kv_scale: float
) -> None:
    """The Q/KV norm's cache write is `fused_deepseek_v4_kv_rope_insert` of
    the norm's KV, byte for byte, and leaves the norm's outputs as they were:
    on RoPE values at E4M3 rounding ties (`tie_rope_table`), saturated
    values, a -1 slot and tokens past the slots, as under graph padding."""
    from vllm.models.deepseek_v41.common.ops.query_quant import (
        KVCacheInsert,
        fused_q_kv_rmsnorm_quant,
    )

    g = torch.Generator(device=DEVICE).manual_seed(tokens * 13 + int(kv_scale))
    qr_kv = (torch.randn((tokens, 1792), device=DEVICE, generator=g) * 3).bfloat16()
    qr_kv[:, -64:] = qr_kv[:, -64:].abs().clamp(min=0.5)
    qr, kv = qr_kv.split([1280, 512], dim=-1)
    q_weight = (torch.rand(1280, device=DEVICE, generator=g) + 0.5).bfloat16()
    kv_weight = (torch.rand(512, device=DEVICE, generator=g) + 0.5).bfloat16()
    kv_weight[:4] = 3000.0
    stock_q, stock_kv = fused_q_kv_rmsnorm_quant(
        qr, kv, q_weight, kv_weight, 1e-6, early_trigger=True
    )
    positions = torch.randperm(1 << 16, device=DEVICE, generator=g)[:tokens]
    slots = torch.randperm(4 * 16, device=DEVICE, generator=g)[: max(tokens - 2, 1)]
    slots[1:2] = -1
    table = tie_rope_table(stock_kv.unsqueeze(1), positions, 1 / kv_scale)
    scale = torch.tensor([kv_scale], dtype=torch.float32, device=DEVICE)
    stock_cache = torch.zeros((4, 16, 512), dtype=torch.float8_e4m3fn, device=DEVICE)
    norm_cache = torch.zeros_like(stock_cache)
    torch.ops._C.fused_deepseek_v4_kv_rope_insert(
        stock_kv, stock_cache, slots, positions, table, 16, scale, False
    )
    q, norm_kv = fused_q_kv_rmsnorm_quant(
        qr,
        kv,
        q_weight,
        kv_weight,
        1e-6,
        early_trigger=True,
        kv_insert=KVCacheInsert(norm_cache, slots, positions, table, 16, scale),
    )
    torch.accelerator.synchronize()
    assert torch.equal(norm_cache.view(torch.uint8), stock_cache.view(torch.uint8))
    assert torch.equal(q.data.view(torch.uint8), stock_q.data.view(torch.uint8))
    assert torch.equal(q.scale, stock_q.scale)
    assert torch.equal(norm_kv.view(torch.int16), stock_kv.view(torch.int16))


@pytest.mark.skipif(
    not current_platform.has_device_capability(100), reason="MXFP8 needs Blackwell"
)
@pytest.mark.parametrize("backend", ["cute-dsl", "cutlass"])
@pytest.mark.parametrize("num_tokens", [1, 17, 256])
@pytest.mark.parametrize("projection", ["attention", "indexer"])
@pytest.mark.parametrize("bias", [False, True])
def test_shared_query_quant_preserves_projection(
    num_tokens, backend, projection, bias, monkeypatch
):
    """The native-checkpoint projection keeps identical GEMM outputs."""
    from dataclasses import replace
    from types import SimpleNamespace
    from typing import Any, cast

    from vllm.config import (
        CompilationConfig,
        CompilationMode,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.model_executor.kernels.linear.mxfp8 import Mxfp8LinearLayerConfig
    from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
        FlashInferCutedslMxfp8LinearKernel,
        FlashInferCutlassMxfp8LinearKernel,
    )
    from vllm.model_executor.layers.fusion.quant_activation import (
        expose_input_quant_key,
    )
    from vllm.model_executor.layers.linear import ColumnParallelLinear, ReplicatedLinear
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptLinearMethod,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Dynamic
    from vllm.models.deepseek_v41.attention import (
        DeepseekV4Attention,
        DeepseekV4Indexer,
    )
    from vllm.models.deepseek_v41.common.ops.query_quant import (
        can_fuse_query_quant,
        fused_q_kv_rmsnorm_quant,
    )
    from vllm.models.deepseek_v41.quant_config import DeepseekV4FP8Config

    cls: (
        type[FlashInferCutedslMxfp8LinearKernel]
        | type[FlashInferCutlassMxfp8LinearKernel]
    )
    if backend == "cute-dsl":
        cls = FlashInferCutedslMxfp8LinearKernel
    else:
        cls = FlashInferCutlassMxfp8LinearKernel
    supported, reason = cls.is_supported()
    if not supported:
        pytest.skip(reason)
    torch.manual_seed(0)
    with set_current_vllm_config(
        VllmConfig(compilation_config=CompilationConfig(mode=CompilationMode.NONE))
    ):
        # Match the checkpoint's TP4 attention and replicated indexer widths.
        if projection == "attention":
            linear = ColumnParallelLinear.__new__(ColumnParallelLinear)
            output_size = 8192
        else:
            linear = ReplicatedLinear.__new__(ReplicatedLinear)
            output_size = 4096
        torch.nn.Module.__init__(linear)
        linear.bias = (
            torch.nn.Parameter(
                torch.randn(output_size, device=DEVICE, dtype=torch.bfloat16)
            )
            if bias
            else None
        )
        linear.skip_bias_add = False
        linear.return_bias = projection == "indexer"
        linear.gather_output = False
        linear.params_dtype = torch.bfloat16
        linear.output_size_per_partition = output_size
        w, ws = mxfp8_e4m3_quantize(
            torch.randn(output_size, 1280, device=DEVICE, dtype=torch.bfloat16)
        )
        linear.weight = torch.nn.Parameter(w, requires_grad=False)
        linear.weight_scale = torch.nn.Parameter(ws, requires_grad=False)
        kernel = cls(Mxfp8LinearLayerConfig(weight_shape=w.shape))
        quant_config = DeepseekV4FP8Config.from_config(
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [32, 32],
                "scale_fmt": "ue8m0",
                "expert_dtype": "fp4",
            }
        )
        method = quant_config.get_quant_method(linear, "model.layers.2.attn.wq_b")
        assert type(method) is ModelOptLinearMethod
        method.out_dtype = torch.bfloat16
        method.kernel = kernel
        linear.quant_method = method
        kernel.process_weights_after_loading(linear)
        expose_input_quant_key(linear, kernel)
        assert can_fuse_query_quant([linear, linear])
        x = torch.randn(num_tokens, 1792, device=DEVICE, dtype=torch.bfloat16)
        qr, kv = x.split([1280, 512], -1)
        qw = torch.randn(1280, device=DEVICE, dtype=x.dtype)
        kvw = torch.randn(512, device=DEVICE, dtype=x.dtype)
        qr_ref, _ = fused_q_kv_rmsnorm(qr, kv, qw, kvw, 1e-20)
        q, _ = fused_q_kv_rmsnorm_quant(qr, kv, qw, kvw, 1e-20)
        owner = cast(Any, SimpleNamespace(wq_b=linear))
        project = (
            DeepseekV4Attention._wq_b_proj
            if projection == "attention"
            else DeepseekV4Indexer._wq_b_proj
        )
        expected = project(owner, qr_ref)

        def reject_requantization(*args, **kwargs):
            raise AssertionError("pre-quantized input must skip quantization")

        monkeypatch.setattr(
            "vllm.model_executor.kernels.linear.mxfp8.flashinfer.mxfp8_e4m3_quantize",
            reject_requantization,
        )
        actual = project(owner, q)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = project(owner, q)
        graph.replay()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert not can_fuse_query_quant(
            [linear, torch.nn.Linear(1280, 256, bias=False)]
        )
        reshaped = project(
            owner, replace(q, orig_shape=torch.Size((1, num_tokens, 1280)))
        )
        torch.testing.assert_close(reshaped, expected.unsqueeze(0), rtol=0, atol=0)
        with pytest.raises(AssertionError, match="consumer kernel"):
            linear(replace(q, quant_key=kNvfp4Dynamic))
