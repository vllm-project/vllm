# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import pytest
import torch

from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.models.muse_glimmer.common.kernels import (
    apply_packed_gate,
    fused_sandwich_norm,
    fused_sandwich_norm_fp8_eager,
    fused_weightless_qk_norm_rope,
    scale_and_soft_cap,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

DTYPE = torch.bfloat16
SEED = 13


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="requires CUDA or ROCm"
)
@pytest.mark.parametrize("num_q_heads,num_kv_heads", [(32, 2), (4, 1)])
@pytest.mark.parametrize("cache_dtype", [None, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("num_tokens", [1, 19])
def test_weightless_qk_norm_rope(
    num_q_heads: int,
    num_kv_heads: int,
    cache_dtype: torch.dtype | None,
    num_tokens: int,
) -> None:
    set_random_seed(SEED)
    q_size, kv_size = 128 * num_q_heads, 128 * num_kv_heads
    # A merged output gate leaves a gap of q_size columns between QKV rows.
    width = q_size + 2 * kv_size
    stride = width + q_size if num_q_heads == 32 else width
    qkv = torch.randn(num_tokens, stride, dtype=DTYPE, device="cuda")[:, :width]
    qkv[0, :128] = 0
    positions = torch.arange(2 * num_tokens, device="cuda")[::2]
    cache = None
    if cache_dtype is not None:
        angles = torch.randn(2 * num_tokens, 64, device="cuda")
        cache = torch.cat((angles.cos(), angles.sin()), dim=-1).to(cache_dtype)
    eps, scale = 1e-5, 3.87
    actual = fused_weightless_qk_norm_rope(
        qkv, positions, cache, num_q_heads, num_kv_heads, eps, scale
    )

    for is_q, src, dst in zip(
        [True, False], qkv.split([q_size, kv_size, kv_size], dim=-1)[:2], actual
    ):
        x = src.reshape(num_tokens, -1, 128).float()
        ref = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)).to(DTYPE)
        if is_q:
            ref = ref * scale
        if cache is not None:
            cos, sin = cache[positions, None].float().chunk(2, dim=-1)
            a, b = ref.float().chunk(2, dim=-1)
            ref = torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(DTYPE)
        torch.testing.assert_close(dst, ref.flatten(1), atol=0.032, rtol=0.01)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="requires CUDA or ROCm"
)
@pytest.mark.parametrize("rows", [0, 1, 19, 512])
def test_glimmer_packed_gate(rows: int) -> None:
    set_random_seed(SEED)
    x = torch.randn(rows, 4096, device="cuda", dtype=DTYPE)
    qkvg = torch.randn(rows, 8704, device="cuda", dtype=DTYPE)
    gate = qkvg[:, -4096:]
    expected = torch.sigmoid(gate) * x
    assert torch.equal(apply_packed_gate(x, gate), expected)


@pytest.mark.parametrize("scale,cap", [(1 / math.sqrt(26), 20.0), (0.3, 25.0)])
def test_scale_and_soft_cap_all_bf16_logits(scale, cap):
    bits = torch.arange(1 << 16, dtype=torch.int32, device=current_platform.device_type)
    logits = bits.to(torch.int16).view(torch.bfloat16)
    # Cover every bit pattern and a partially filled final block.
    logits = torch.cat([logits, logits[:3]])
    expected = cap * torch.tanh((logits * scale) / cap)
    actual = scale_and_soft_cap(logits, scale, cap)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_scale_and_soft_cap_preserves_fp32_head():
    logits = torch.linspace(-40, 40, 128).view(8, 16).T
    expected = 20 * torch.tanh((logits * 0.3) / 20)
    assert torch.equal(scale_and_soft_cap(logits, 0.3, 20), expected)
    assert torch.equal(scale_and_soft_cap(logits, 0.3, None), logits * 0.3)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="requires CUDA or ROCm"
)
@pytest.mark.parametrize("rows", [0, 1, 33, 512])
def test_muse_sandwich_norm(rows: int) -> None:
    def norm(t, weight, eps):
        t = t.float()
        scale = torch.rsqrt(t.square().mean(-1, keepdim=True) + eps)
        return t * scale * (1.0 + weight.float())

    set_random_seed(1064)
    width = 6656
    # Independent row strides and storage offsets, with a dense decode case.
    pad = 7 if rows == 33 else 0
    x = torch.randn(rows, width + pad, device="cuda", dtype=DTYPE)[:, :width]
    residual = torch.randn(rows, width + 2 * pad, device="cuda", dtype=DTYPE)[
        :, -width:
    ]
    if rows > 1:
        x[0].zero_()
    post, pre = torch.randn(2, width, device="cuda", dtype=DTYPE)
    actual, out = fused_sandwich_norm(x, residual, post, pre, 1e-8, 1e-5)
    added = norm(x, post, 1e-8) + residual.float()
    expected = norm(added, pre, 1e-5)
    for a, b in ((actual, expected.bfloat16()), (out, added.bfloat16())):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert a.is_contiguous()
        assert (a.float() - b.float()).norm() <= 0.001 * b.float().norm()


def _make_online_fp8_linear(
    width: int,
    *,
    out_width: int = 64,
    custom_ops: list[str] | None = None,
    quant_method: str | None = "fp8_per_channel",
    prefix: str = "model.layers.0.mlp.gate_up_proj",
    load: bool = True,
) -> torch.nn.Module:
    from tests.config_utils import create_test_vllm_config
    from vllm.config import CompilationConfig, set_current_vllm_config
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
        QuantizationConfigArgs,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    quant_cfg = (
        OnlineQuantizationConfig(QuantizationConfigArgs(linear=quant_method))
        if quant_method is not None
        else None
    )
    comp_cfg = CompilationConfig(
        custom_ops=custom_ops if custom_ops is not None else ["all"]
    )
    cfg = create_test_vllm_config(
        model_config_kwargs={"dtype": "bfloat16"},
        compilation_config=comp_cfg,
        quant_config=quant_cfg,
    )
    with (
        set_current_vllm_config(cfg),
        set_default_torch_dtype(DTYPE),
        torch.device("cuda"),
    ):
        layer = ReplicatedLinear(
            width,
            out_width,
            bias=False,
            quant_config=quant_cfg,
            prefix=prefix,
        )
        if load and quant_cfg is not None:
            w = torch.randn(out_width, width, device="cuda", dtype=DTYPE)
            layer.weight.weight_loader(layer.weight, w)
    return layer


def _has_fp8_token_key(layer: torch.nn.Module) -> bool:
    from vllm.model_executor.layers.fusion.quant_activation import get_input_quant_key
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTokenSym,
    )

    return get_input_quant_key(layer, None) == kFp8DynamicTokenSym


@pytest.mark.skipif(not current_platform.is_rocm(), reason="requires ROCm")
@pytest.mark.parametrize("rows", [0, 1, 33, 128, 129, 512])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_muse_sandwich_norm_fp8_eager(
    dist_init, rows: int, weight_dtype: torch.dtype
) -> None:
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        get_fp8_min_max,
    )

    set_random_seed(1064)
    width = 6656
    pad = 7 if rows == 33 else 0
    x = torch.randn(rows, width + pad, device="cuda", dtype=DTYPE)[:, :width]
    residual = torch.randn(rows, width + 2 * pad, device="cuda", dtype=DTYPE)[
        :, -width:
    ]
    if rows > 1:
        x[0].zero_()
        residual[0].zero_()
    post = torch.randn(width, device="cuda", dtype=weight_dtype) * 0.1
    pre = torch.randn(width, device="cuda", dtype=weight_dtype) * 0.1

    qkv = _make_online_fp8_linear(width, prefix="model.layers.1.self_attn.qkv_proj")
    gate = _make_online_fp8_linear(
        width, prefix="model.layers.1.self_attn.output_gate_proj"
    )
    if not (_has_fp8_token_key(qkv) and _has_fp8_token_key(gate)):
        pytest.skip("selected FP8 backend does not accept pre-quantized token input")

    qa, ro = fused_sandwich_norm_fp8_eager(
        x, residual, post, pre, 1e-8, 1e-5, (qkv, gate)
    )
    ref_y, ref_ro = fused_sandwich_norm(x, residual, post, pre, 1e-8, 1e-5)

    assert isinstance(qa, QuantizedActivation)
    assert qa.data.shape == x.shape
    assert qa.data.dtype == current_platform.fp8_dtype()
    assert qa.scale.shape == (rows, 1)
    assert qa.scale.dtype == torch.float32
    assert qa.data.is_contiguous() and qa.scale.is_contiguous() and ro.is_contiguous()
    # 4-warp vs 8-warp FP32 reduction order may differ at BF16 midpoints.
    torch.testing.assert_close(ro, ref_ro, atol=0.05, rtol=0.001)

    if rows == 0:
        return

    quant_fp8 = qkv.quant_method.fp8_linear.quant_fp8
    ref_q, ref_s = quant_fp8(ref_y, None, None)
    ref_q, ref_s = ref_q[:rows], ref_s[:rows]

    assert not torch.isnan(qa.data.float()).any()
    assert not torch.isnan(qa.scale).any()
    if rocm_aiter_ops.is_linear_fp8_enabled() and quant_fp8.use_aiter:
        if rows > 1:
            assert qa.scale[0].item() == 0.0
        nz = ref_s.squeeze(-1) > 0
        if nz.any():
            torch.testing.assert_close(qa.scale[nz], ref_s[nz], atol=0.0, rtol=1e-3)
    else:
        _, fp8_max = get_fp8_min_max()
        min_scale = 1.0 / (fp8_max * 512.0)
        torch.testing.assert_close(qa.scale, ref_s, atol=0.0, rtol=1e-3)
        if rows > 1:
            torch.testing.assert_close(
                qa.scale[0],
                torch.tensor([min_scale], device=qa.scale.device, dtype=torch.float32),
                atol=0.0,
                rtol=1e-5,
            )
    if rows > 1:
        assert (qa.data[0].float() == 0).all()

    deq_actual = qa.data.float() * qa.scale
    deq_ref = ref_q.float() * ref_s
    cos = torch.nn.functional.cosine_similarity(
        deq_actual.flatten().unsqueeze(0), deq_ref.flatten().unsqueeze(0)
    ).item()
    assert cos > 0.9999, f"cosine too low: {cos}"
    row_nz = deq_ref.norm(dim=-1) > 0
    if row_nz.any():
        per_row_cos = torch.nn.functional.cosine_similarity(
            deq_actual[row_nz], deq_ref[row_nz], dim=-1
        )
        assert per_row_cos.min().item() > 0.999

    # Feed both fused QuantizedActivation and unfused BF16 into a real linear.
    # Single-row FP8 rounding ties (from reciprocal vs division) can perturb
    # the unscaled GEMM output slightly on rows of magnitude ~300, so check
    # relative L2 error (same convention as test_muse_spark_rocm_fp8_dense.py).
    got_gemm = qkv(qa)[0]
    ref_gemm = qkv(ref_y)[0]
    assert got_gemm.shape == ref_gemm.shape and got_gemm.dtype == ref_gemm.dtype
    ref_norm = ref_gemm.float().norm()
    if ref_norm > 0:
        rel_l2 = (got_gemm.float() - ref_gemm.float()).norm() / ref_norm
        assert rel_l2 < 5e-3, f"GEMM relative L2 too high: {rel_l2}"
    else:
        assert torch.equal(got_gemm, ref_gemm)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="requires ROCm")
def test_muse_sandwich_norm_fp8_eager_disabled_quant_fp8_floor(dist_init) -> None:
    """With `-quant_fp8`, QuantFP8 binds forward_native even if use_aiter=True;
    both exact-zero and sub-floor nonzero rows must use the native floor."""
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        get_fp8_min_max,
    )

    width = 128
    x = torch.zeros(2, width, device="cuda", dtype=DTYPE)
    residual = torch.zeros(2, width, device="cuda", dtype=DTYPE)
    post = torch.zeros(width, device="cuda", dtype=DTYPE)
    pre = torch.zeros(width, device="cuda", dtype=DTYPE)
    # Zero x[1] with tiny residual yields a sub-floor nonzero row (< 1/512).
    residual[1] = 2.0**-18

    consumer = _make_online_fp8_linear(width, custom_ops=["all", "-quant_fp8"])
    if not _has_fp8_token_key(consumer):
        pytest.skip("selected FP8 backend does not accept pre-quantized token input")

    qa, _ = fused_sandwich_norm_fp8_eager(
        x, residual, post, pre, 1e-8, 1e-5, (consumer,)
    )
    ref_y, _ = fused_sandwich_norm(x, residual, post, pre, 1e-8, 1e-5)
    ref_q, ref_s = consumer.quant_method.fp8_linear.quant_fp8(ref_y, None, None)
    assert 0.0 < ref_y[1].abs().max().item() < (1.0 / 512.0)

    assert isinstance(qa, QuantizedActivation)
    _, fp8_max = get_fp8_min_max()
    expected_floor = torch.tensor(
        [1.0 / (fp8_max * 512.0)], device=qa.scale.device, dtype=torch.float32
    )
    torch.testing.assert_close(qa.scale[0], expected_floor, atol=0.0, rtol=1e-5)
    torch.testing.assert_close(qa.scale[1], expected_floor, atol=0.0, rtol=1e-5)
    assert torch.equal(qa.data.view(torch.uint8), ref_q[:2].view(torch.uint8))
    torch.testing.assert_close(qa.scale, ref_s[:2], atol=0.0, rtol=1e-5)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="requires ROCm")
def test_muse_sandwich_norm_fp8_eager_preserves_fp32_residual(dist_init) -> None:
    """Norm 2 must consume the unrounded FP32 residual sum like
    fused_sandwich_norm rather than rounding residual to BF16 first."""
    width = 64
    x = torch.ones(1, width, device="cuda", dtype=DTYPE)
    residual = torch.empty(1, width, device="cuda", dtype=DTYPE)
    residual[0, 0::2] = 0.015625
    residual[0, 1::2] = 0.3515625
    post = torch.full((width,), 3.0 / 1024.0, device="cuda", dtype=torch.float32)
    pre = torch.zeros(width, device="cuda", dtype=torch.float32)
    consumer = _make_online_fp8_linear(width, custom_ops=["all", "-quant_fp8"])
    if not _has_fp8_token_key(consumer):
        pytest.skip("selected FP8 backend does not accept pre-quantized token input")

    qa, ro = fused_sandwich_norm_fp8_eager(
        x, residual, post, pre, 1e-8, 1e-5, (consumer,)
    )
    ref_y, ref_ro = fused_sandwich_norm(x, residual, post, pre, 1e-8, 1e-5)
    ref_q, ref_s = consumer.quant_method.fp8_linear.quant_fp8(ref_y, None, None)

    assert isinstance(qa, QuantizedActivation)
    assert torch.equal(ro, ref_ro)
    torch.testing.assert_close(qa.scale, ref_s[:1], atol=0.0, rtol=1e-4)
    assert torch.equal(qa.data.view(torch.uint8), ref_q[:1].view(torch.uint8))


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="requires CUDA or ROCm"
)
def test_muse_sandwich_norm_fp8_eager_fallbacks(dist_init) -> None:
    width = 64
    x = torch.randn(4, width, device="cuda", dtype=DTYPE)
    residual = torch.randn(4, width, device="cuda", dtype=DTYPE)
    post = torch.randn(width, device="cuda", dtype=DTYPE)
    pre = torch.randn(width, device="cuda", dtype=DTYPE)
    ref_y, ref_ro = fused_sandwich_norm(x, residual, post, pre, 1e-8, 1e-5)

    unquant = _make_online_fp8_linear(width, quant_method=None)
    fp8_hip = _make_online_fp8_linear(width, custom_ops=["all"])
    fp8_native = _make_online_fp8_linear(width, custom_ops=["all", "-quant_fp8"])
    fp8_lora = _make_online_fp8_linear(width, custom_ops=["all", "-quant_fp8"])
    fp8_lora.requires_unquantized_input = True
    fp8_bounded = _make_online_fp8_linear(width, custom_ops=["all", "-quant_fp8"])
    fp8_bounded.input_scale_ub = torch.tensor(1.0, device="cuda", dtype=torch.float32)

    cases = [(), (None,), (unquant,), (fp8_native, unquant), (fp8_native, fp8_lora)]
    cases += [(fp8_native, fp8_bounded)]
    if (
        _has_fp8_token_key(fp8_hip)
        and _has_fp8_token_key(fp8_native)
        and fp8_hip.quant_method.fp8_linear.quant_fp8.use_aiter
    ):
        # Distinct policy only when HIP uses AITER (different from native).
        cases.append((fp8_native, fp8_hip))

    for consumers in cases:
        y, ro = fused_sandwich_norm_fp8_eager(
            x, residual, post, pre, 1e-8, 1e-5, consumers
        )
        assert isinstance(y, torch.Tensor)
        assert torch.equal(y, ref_y) and torch.equal(ro, ref_ro)

    if current_platform.is_cuda() and _has_fp8_token_key(fp8_hip):
        # CUDA must stay on the BF16 sandwich path even for a positive key.
        y, ro = fused_sandwich_norm_fp8_eager(
            x, residual, post, pre, 1e-8, 1e-5, (fp8_hip,)
        )
        assert isinstance(y, torch.Tensor)
        assert torch.equal(y, ref_y) and torch.equal(ro, ref_ro)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="requires CUDA or ROCm"
)
def test_muse_sandwich_norm_fp8_eager_validation() -> None:
    width = 64
    x = torch.randn(4, width, device="cuda", dtype=DTYPE)
    residual = torch.randn(4, width, device="cuda", dtype=DTYPE)
    post = torch.randn(width, device="cuda", dtype=DTYPE)
    pre = torch.randn(width, device="cuda", dtype=DTYPE)

    with pytest.raises(ValueError, match="matching 2D"):
        fused_sandwich_norm_fp8_eager(
            x.unsqueeze(0), residual.unsqueeze(0), post, pre, 1e-8, 1e-5, ()
        )
    with pytest.raises(ValueError, match="matching 2D"):
        fused_sandwich_norm_fp8_eager(x, residual[:2], post, pre, 1e-8, 1e-5, ())
    with pytest.raises(AssertionError):
        fused_sandwich_norm_fp8_eager(x, residual, post[:32], pre, 1e-8, 1e-5, ())
    w_strided = torch.randn(2 * width, device="cuda", dtype=DTYPE)[::2]
    with pytest.raises(AssertionError):
        fused_sandwich_norm_fp8_eager(x, residual, w_strided, pre, 1e-8, 1e-5, ())
