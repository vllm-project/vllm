# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block-FP8 linear/MoE layers requantized to OCP MXFP8 1x32
(VLLM_XPU_BLOCK_FP8_AS_MXFP8)."""

import pytest
import torch

from vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel import (
    FP8ScaledMMLinearLayerConfig,
)
from vllm.model_executor.kernels.linear.scaled_mm.xpu import (
    XPUFp8BlockScaledMMKernel,
    block_fp8_to_mxfp8_,
)
from vllm.model_executor.layers.fused_moe.experts.xpu_moe import (
    block_fp8_moe_to_mxfp8_,
    maybe_convert_xpu_block_fp8_moe_to_mxfp8,
)
from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
    Fp8MoeBackend,
    make_fp8_moe_quant_config,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
    scaled_dequantize,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import per_block_cast_to_fp8

needs_xpu_fp8 = pytest.mark.skipif(
    not (torch.xpu.is_available() and current_platform.supports_fp8()),
    reason="needs an XPU with native FP8 support",
)


def _e8m0_to_float(s: torch.Tensor) -> torch.Tensor:
    return torch.exp2(s.view(torch.uint8).to(torch.float32) - 127)


def _block_dequant(w: torch.Tensor, s: torch.Tensor, block: int = 128) -> torch.Tensor:
    se = s.float().repeat_interleave(block, 0).repeat_interleave(block, 1)
    return w.float() * se[: w.shape[0], : w.shape[1]]


def _mx_dequant(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return w.float() * _e8m0_to_float(s).repeat_interleave(32, -1)


def _block_fp8_weight(n: int, k: int, device: str = "cpu", use_ue8m0: bool = False):
    """A block-FP8 weight whose values span several binades within each 128x128
    block, so the 1x32 groups of a block need different scales."""
    torch.manual_seed(0)
    mult = torch.exp2(torch.randint(-4, 1, (n, k // 32)).float())
    w = torch.randn(n, k) * 0.05 * mult.repeat_interleave(32, 1)
    wq, s = per_block_cast_to_fp8(w.to(device), [128, 128], use_ue8m0=use_ue8m0)
    return wq, s.float().contiguous()


def _block_fp8_layer(n: int, k: int, device: str) -> torch.nn.Module:
    wq, s = _block_fp8_weight(n, k, device)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(wq, requires_grad=False)
    layer.weight_scale_inv = torch.nn.Parameter(s, requires_grad=False)
    layer.weight_block_size = [128, 128]
    return layer


def _kernel(n: int, k: int) -> XPUFp8BlockScaledMMKernel:
    return XPUFp8BlockScaledMMKernel(
        FP8ScaledMMLinearLayerConfig(
            weight_quant_key=kFp8Static128BlockSym,
            activation_quant_key=kFp8Dynamic128Sym,
            weight_shape=(n, k),
            input_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
        )
    )


@pytest.mark.parametrize("n,k", [(256, 512), (200, 384)])  # 200: ragged N
def test_requant_gives_each_1x32_group_a_tight_pow2_scale(n, k) -> None:
    wq, s = _block_fp8_weight(n, k)
    w_block = _block_dequant(wq, s)

    mx_scale = block_fp8_to_mxfp8_(wq, s, (128, 128))

    assert mx_scale.dtype == torch.float8_e8m0fnu and mx_scale.shape == (n, k // 32)
    # Rounded up: no group clips, and halving the scale would overflow.
    amax = wq.float().abs().view(n, k // 32, 32).amax(-1)
    assert amax.max() <= 448 and amax.min() >= 224
    rel = (_mx_dequant(wq, mx_scale) - w_block).norm() / w_block.norm()
    assert rel.item() < 0.03  # one more e4m3 rounding of each value


@pytest.mark.parametrize("scale_dtype", [torch.float32, torch.float8_e8m0fnu])
def test_requant_is_lossless_for_pow2_block_scales(scale_dtype) -> None:
    """With power-of-two block scales every 1x32 scale is the block scale
    divided by a power of two, so the e4m3 values only shift exponent."""
    wq, s = _block_fp8_weight(256, 512, use_ue8m0=True)
    w_block = _block_dequant(wq, s)
    mx_scale = block_fp8_to_mxfp8_(wq, s.to(scale_dtype), (128, 128))
    torch.testing.assert_close(_mx_dequant(wq, mx_scale), w_block, rtol=0, atol=0)


@pytest.mark.parametrize(
    "n,k,num_shards",
    [(256, 512, 1), (200, 384, 1), (400, 384, 2)],
)
def test_moe_requant_aligned_ragged_and_sharded(n, k, num_shards) -> None:
    num_experts = 2
    shard_n = n // num_shards
    w_experts, s_experts, ref_experts = [], [], []
    for _ in range(num_experts):
        w_shards, s_shards, ref_shards = [], [], []
        for _ in range(num_shards):
            wq, s = _block_fp8_weight(shard_n, k, use_ue8m0=True)
            w_shards.append(wq)
            s_shards.append(s)
            ref_shards.append(_block_dequant(wq, s))
        w_experts.append(torch.cat(w_shards, dim=0))
        s_experts.append(torch.cat(s_shards, dim=0))
        ref_experts.append(torch.cat(ref_shards, dim=0))

    w = torch.stack(w_experts, dim=0).contiguous()
    s = torch.stack(s_experts, dim=0).contiguous()
    ref = torch.stack(ref_experts, dim=0)

    mx_scale = block_fp8_moe_to_mxfp8_(w, s, (128, 128), num_shards=num_shards)

    assert mx_scale.dtype == torch.float8_e8m0fnu
    assert mx_scale.shape == (num_experts, n, k // 32)
    torch.testing.assert_close(_mx_dequant(w, mx_scale), ref, rtol=0, atol=0)


def test_maybe_convert_moe_updates_block_size_and_quant_config(monkeypatch) -> None:
    monkeypatch.setenv("VLLM_XPU_BLOCK_FP8_AS_MXFP8", "1")
    w13_e, s13_e = _block_fp8_weight(256, 512)
    w2_e, s2_e = _block_fp8_weight(512, 128)
    w13 = w13_e.unsqueeze(0).contiguous()
    w13_scale = s13_e.unsqueeze(0).contiguous()
    w2 = w2_e.unsqueeze(0).contiguous()
    w2_scale = s2_e.unsqueeze(0).contiguous()

    layer = torch.nn.Module()
    layer.weight_block_size = [128, 128]

    w13, w2, w13_scale, w2_scale = maybe_convert_xpu_block_fp8_moe_to_mxfp8(
        layer, w13, w2, w13_scale, w2_scale, None, None
    )

    assert layer.weight_block_size == [1, 32]
    assert w13_scale.dtype == torch.float8_e8m0fnu
    assert w2_scale.dtype == torch.float8_e8m0fnu
    quant_config = make_fp8_moe_quant_config(
        fp8_backend=Fp8MoeBackend.XPU,
        w1_scale=w13_scale,
        w2_scale=w2_scale,
        a1_scale=None,
        a2_scale=None,
        block_shape=[128, 128],
        layer=layer,
    )
    assert quant_config.quant_dtype == "mxfp8"
    assert quant_config.block_shape == [1, 32]


@needs_xpu_fp8
def test_bmm_layers_keep_block_fp8(default_vllm_config, monkeypatch) -> None:
    monkeypatch.setenv("VLLM_XPU_BLOCK_FP8_AS_MXFP8", "1")
    n, k = 256, 512
    layer = _block_fp8_layer(n, k, "cpu")
    layer.is_bmm = True
    layer.bmm_batch_size = 2
    weight = layer.weight.detach().clone()
    kernel = _kernel(n, k)
    kernel.process_weights_after_loading(layer)
    assert kernel.mxfp8 is None
    assert torch.equal(layer.weight.view(torch.uint8), weight.view(torch.uint8))


@needs_xpu_fp8
def test_converted_layer_is_mxfp8(default_vllm_config, monkeypatch) -> None:
    """After loading, the layer carries only MXFP8 state, which consumers that
    dequantize the weight (e.g. MLA's kv_b_proj) read through
    weight_scale and weight_block_size."""
    monkeypatch.setenv("VLLM_XPU_BLOCK_FP8_AS_MXFP8", "1")
    n, k = 512, 1024
    layer = _block_fp8_layer(n, k, "xpu")
    w_block = _block_dequant(layer.weight, layer.weight_scale_inv).cpu()
    kernel = _kernel(n, k)
    kernel.process_weights_after_loading(layer)

    assert kernel.mxfp8 is not None
    assert not hasattr(layer, "weight_scale_inv")
    assert layer.weight_scale.dtype == torch.float8_e8m0fnu
    assert layer.weight_scale.shape == (n, k // 32)
    w_mx = scaled_dequantize(
        layer.weight,
        layer.weight_scale,
        group_shape=GroupShape(*layer.weight_block_size),
    ).cpu()
    assert ((w_mx - w_block).norm() / w_block.norm()).item() < 0.03


@needs_xpu_fp8
@pytest.mark.parametrize("shape", [(1,), (4,), (2, 256)])  # leading dims of x
@pytest.mark.parametrize("with_bias", [False, True])
def test_apply_weights_matches_dequant_reference(
    default_vllm_config, monkeypatch, shape, with_bias
) -> None:
    import vllm._xpu_ops  # noqa: F401  registers torch.ops._xpu_C

    monkeypatch.setenv("VLLM_XPU_BLOCK_FP8_AS_MXFP8", "1")
    n, k = 512, 1024
    layer = _block_fp8_layer(n, k, "xpu")
    w_ref = _block_dequant(layer.weight, layer.weight_scale_inv)
    kernel = _kernel(n, k)
    kernel.process_weights_after_loading(layer)

    x = torch.randn(*shape, k, device="xpu", dtype=torch.bfloat16)
    bias = torch.randn(n, device="xpu", dtype=torch.bfloat16) if with_bias else None
    y = kernel.apply_weights(layer, x, bias)

    ref = x.float() @ w_ref.t()
    if bias is not None:
        ref = ref + bias.float()
    assert y.shape == (*shape, n) and y.dtype == torch.bfloat16
    assert ((y.float() - ref).norm() / ref.norm()).item() < 0.05
