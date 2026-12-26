# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_down_silu import hc_down_silu
from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_up_gate_mix_small_m import (
    hc_up_gate_mix_small_m,
)
from vllm.models.qwen4_exp.nvidia.ops.hc import (
    GatedSharedMoEOutput,
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_down_silu_fp8,
    hc_down_silu_sm100,
    hc_down_silu_triton,
    hc_gate_mix,
    hc_silu,
    hc_up_gate_mix_fp8,
    hc_up_gate_mix_tcgen05,
    hc_up_gate_mix_triton,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda() or not HAS_TRITON,
    reason="HC kernels require CUDA and Triton",
)

HC = 4
HIDDEN_SIZE = 2560
HYPER_HIDDEN_SIZE = HC * HIDDEN_SIZE
EPS = 1e-6
LORA_RANK = 320
DOWN_N = LORA_RANK + HC + 12  # merged down+inject weight, 16-row padded

requires_sm90 = pytest.mark.skipif(
    not current_platform.has_device_capability(90),
    reason="fused HC down+SiLU requires SM90+",
)
requires_tcgen05 = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100)
    or not hasattr(torch.ops._C, "qwen4_exp_hc_up_gate_mix"),
    reason="hc_up_gate_mix_tcgen05 requires an SM100-family build",
)


requires_hc_down_silu_sm100 = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100)
    or not hasattr(torch.ops._C, "qwen4_exp_hc_down_silu"),
    reason="fused HC down+SiLU SM100 requires an SM100-family build",
)


def test_grouped_gemma_rmsnorm() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, HYPER_HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(HYPER_HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")

    actual = grouped_gemma_rmsnorm(x, weight, EPS, HC)

    grouped = x.float().unflatten(-1, (HC, HIDDEN_SIZE))
    variance = grouped.square().mean(-1, keepdim=True)
    expected = grouped * torch.rsqrt(variance + EPS)
    expected = expected.flatten(-2) * (1.0 + weight.float())
    torch.testing.assert_close(actual, expected.to(torch.bfloat16))


def test_hc_gate_mix() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, HYPER_HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")
    gate = torch.randn(2, HYPER_HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")

    actual = hc_gate_mix(x, gate, HC)
    expected = (
        torch.sigmoid(gate.float().unflatten(-1, (HC, HIDDEN_SIZE)))
        * x.float().unflatten(-1, (HC, HIDDEN_SIZE))
    ).mean(-2)

    torch.testing.assert_close(actual, expected.to(torch.bfloat16))


def test_hc_combine() -> None:
    torch.manual_seed(0)
    block_output = torch.randn(2, HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")
    residual = torch.randn(2, HYPER_HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")
    injection = torch.randn(2, HC, dtype=torch.bfloat16, device="cuda")

    actual = hc_combine(residual, block_output, injection, HC)
    injection_weight = 2.0 * torch.sigmoid(injection.float() / HC)
    expected = residual.float().unflatten(-1, (HC, HIDDEN_SIZE))
    expected = expected + block_output.float().unsqueeze(
        -2
    ) * injection_weight.unsqueeze(-1)

    torch.testing.assert_close(actual, expected.flatten(-2).to(torch.bfloat16))


def test_hc_combine_unit_injection() -> None:
    torch.manual_seed(0)
    block_output = torch.randn(2, HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")
    residual = torch.randn(2, HYPER_HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")

    actual = hc_combine(residual, block_output, None, HC)
    expected = residual.unflatten(-1, (HC, HIDDEN_SIZE))
    expected = expected + block_output.unsqueeze(-2)

    assert torch.equal(actual, expected.flatten(-2))


@pytest.mark.parametrize("hidden", [2560, 2048])
# 64/65 and 128/129 straddle num_warps switches.
@pytest.mark.parametrize("num_tokens", [1, 64, 65, 129])
def test_hc_combine_norm(hidden: int, num_tokens: int) -> None:
    gen = torch.Generator(device="cuda").manual_seed(num_tokens)
    kwargs = dict(dtype=torch.bfloat16, device="cuda", generator=gen)
    block_output = torch.randn(num_tokens, hidden, **kwargs)
    residual = torch.randn(num_tokens, HC * hidden, **kwargs)
    injection = torch.randn(num_tokens, HC, **kwargs)
    weight = torch.randn(HC * hidden, **kwargs)

    actual, actual_norm = hc_combine_norm(
        residual, block_output, injection, weight, EPS, HC
    )

    injection_weight = 2.0 * torch.sigmoid(injection.float() / HC)
    expected = residual.float().unflatten(-1, (HC, hidden))
    expected = expected + block_output.float().unsqueeze(
        -2
    ) * injection_weight.unsqueeze(-1)
    expected = expected.flatten(-2).to(residual.dtype)
    grouped = expected.float().unflatten(-1, (HC, hidden))
    variance = grouped.square().mean(-1, keepdim=True)
    expected_norm = grouped * torch.rsqrt(variance + EPS)
    expected_norm = expected_norm.flatten(-2) * (1.0 + weight.float())

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_norm, expected_norm.to(torch.bfloat16))


@pytest.mark.parametrize("hidden", [2560, 2048])
def test_hc_combine_norm_batch_invariant(
    hidden: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    gen = torch.Generator(device="cuda").manual_seed(0)
    kwargs = dict(dtype=torch.bfloat16, device="cuda", generator=gen)
    block_output = torch.randn(65, hidden, **kwargs)
    residual = torch.randn(65, HC * hidden, **kwargs)
    injection = torch.randn(65, HC, **kwargs)
    weight = torch.randn(HC * hidden, **kwargs)

    full = hc_combine_norm(residual, block_output, injection, weight, EPS, HC)
    part = hc_combine_norm(
        residual[:64], block_output[:64], injection[:64], weight, EPS, HC
    )
    for f, p in zip(full, part):
        assert torch.equal(f[:64], p)


@pytest.mark.parametrize("num_tokens", [1, 17, 2048])
def test_hc_combine_norm_unit_injection(num_tokens: int) -> None:
    torch.manual_seed(0)
    embedding = torch.randn(
        num_tokens, HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda"
    )
    hidden = torch.randn(
        num_tokens, HC, HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda"
    )
    weight = torch.randn(HYPER_HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")

    actual, actual_norm = hc_combine_norm(
        hidden.flatten(1), embedding, None, weight, EPS, HC
    )

    expected = (hidden + embedding.unsqueeze(1)).flatten(1)
    expected_norm = grouped_gemma_rmsnorm(expected, weight, EPS, HC)
    assert torch.equal(actual, expected)
    torch.testing.assert_close(actual_norm, expected_norm)


@pytest.mark.parametrize("hidden", [2560, 2048])
@pytest.mark.parametrize("num_tokens", [1, 4, 33, 1025])
@pytest.mark.parametrize("with_injection", [True, False])
@pytest.mark.parametrize("fused_norm", [True, False])
def test_hc_combine_gated_shared(
    hidden: int, num_tokens: int, with_injection: bool, fused_norm: bool
) -> None:
    # The fused add skips the unfused tail's BF16 roundings, so compare within
    # BF16 tolerance.
    gen = torch.Generator(device="cuda").manual_seed(num_tokens)
    kwargs = dict(dtype=torch.bfloat16, device="cuda", generator=gen)
    routed = torch.randn(num_tokens, hidden, **kwargs)
    shared = torch.randn(num_tokens, hidden, **kwargs)
    shared_gate = torch.randn(num_tokens, 1, **kwargs) * 4
    residual = torch.randn(num_tokens, HC * hidden, **kwargs)
    injection = torch.randn(num_tokens, HC, **kwargs) if with_injection else None
    weight = torch.randn(HC * hidden, **kwargs)
    gated = GatedSharedMoEOutput(routed, shared, shared_gate)
    block_output = F.sigmoid(shared_gate) * shared + routed

    if fused_norm:
        actual = hc_combine_norm(residual, gated, injection, weight, EPS, HC)
        expected = hc_combine_norm(residual, block_output, injection, weight, EPS, HC)
    else:
        actual = (hc_combine(residual, gated, injection, HC),)
        expected = (hc_combine(residual, block_output, injection, HC),)
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e, atol=6e-2, rtol=2e-2)


@requires_sm90
@pytest.mark.parametrize("num_tokens", [1, 2, 3, 4, 5, 16, 17, 32, 33, 48])
def test_hc_down_silu_fused(num_tokens: int) -> None:
    # Compare computed columns with the unfused ll_bf16 + hc_silu reference.
    from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import ll_bf16_gemm

    torch.manual_seed(0)
    x = torch.randn(num_tokens, HYPER_HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(DOWN_N, HYPER_HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")

    lora, injection = hc_down_silu(x, weight, LORA_RANK, HC)

    down = ll_bf16_gemm(x, weight).to(torch.bfloat16)
    torch.testing.assert_close(
        lora, hc_silu(down[:, :LORA_RANK], HC), rtol=0.01, atol=0.01
    )
    torch.testing.assert_close(
        injection, down[:, LORA_RANK : LORA_RANK + HC], rtol=0.01, atol=0.01
    )


@requires_hc_down_silu_sm100
# One M per config the cost model picks on 148-152 SMs (1-SM split-K 16/8, 2-SM
# split-K 5/2/2, persistent BM 64/128 x BN 112/176), mostly with M tails.
# M = 40000 runs several tiles per CTA pair, so both TMEM accumulators get reused.
@pytest.mark.parametrize("hidden,rank", [(2560, 320), (2048, 256)])
@pytest.mark.parametrize(
    "num_tokens", [1, 129, 384, 1025, 2048, 4097, 5000, 8192, 40000]
)
def test_hc_down_silu_sm100(hidden: int, rank: int, num_tokens: int) -> None:
    hd = HC * hidden
    down_n = rank + HC + (-(rank + HC)) % 16
    gen = torch.Generator(device="cuda").manual_seed(num_tokens)
    kwargs = dict(dtype=torch.bfloat16, device="cuda", generator=gen)
    xn = torch.randn(num_tokens, hd, **kwargs)
    w_down = torch.randn(down_n, hd, **kwargs) * hd**-0.5
    # The padding rows must never contribute to the outputs.
    w_down[rank + HC :] = float("nan")

    actual_lr, actual_inj = hc_down_silu_sm100(xn, w_down)

    # fp32 reference: the kernel applies SiLU on the fp32 accumulator, before
    # the bf16 cast.
    down_ref = F.linear(xn.float(), w_down.float())
    lr_ref = down_ref[:, :rank] / HC
    expected_lr = (lr_ref * torch.sigmoid(lr_ref)).bfloat16()
    expected_inj = down_ref[:, rank : rank + HC].bfloat16()
    torch.testing.assert_close(actual_lr, expected_lr, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(actual_inj, expected_inj, atol=1e-2, rtol=1e-2)


# Every tile bucket of _hc_down_config: BLOCK_M 1-8 and 16-32, one or more M tiles.
@pytest.mark.parametrize("num_tokens", [1, 2, 3, 5, 8, 9, 17, 33, 48, 64])
def test_hc_down_silu_triton(num_tokens: int) -> None:
    gen = torch.Generator(device="cuda").manual_seed(num_tokens)
    kwargs = dict(dtype=torch.bfloat16, device="cuda", generator=gen)
    xn = torch.randn(num_tokens, HYPER_HIDDEN_SIZE + 64, **kwargs)[:, :-64]
    w_down = torch.randn(DOWN_N, HYPER_HIDDEN_SIZE, **kwargs) * HYPER_HIDDEN_SIZE**-0.5
    w_down[LORA_RANK + HC :] = float("nan")  # pad rows are never read

    lora, injection = hc_down_silu_triton(xn, w_down, LORA_RANK, HC)

    # fp32 GEMM rounded to bf16, then SiLU: the Linear + hc_silu order.
    down = F.linear(xn.float(), w_down[: LORA_RANK + HC].float()).bfloat16()
    torch.testing.assert_close(lora, hc_silu(down[:, :LORA_RANK], HC))
    torch.testing.assert_close(injection, down[:, LORA_RANK:])


# (hidden, rank, dtype): the models' shapes, and one the generic kernels also
# take (rank 96 skips the shared-memory row padding).
MODEL_SHAPES = [(2560, 320, torch.bfloat16), (2048, 256, torch.bfloat16)]
OTHER_SHAPE = (1024, 96, torch.float16)
# The serving cutoff and the Blackwell CTA-pair boundary.
LARGE_M = [1, 512, 1023, 1599, 1600, 4097]
# Each small-M row-group count (1-4), with partial and full tiles.
SMALL_M = [1, 9, 17, 32, 64]


@pytest.mark.parametrize(
    "kernel,num_tokens,shape",
    [
        pytest.param(hc_up_gate_mix_tcgen05, m, s, marks=requires_tcgen05)
        for m in LARGE_M
        for s in MODEL_SHAPES
    ]
    + [
        pytest.param(hc_up_gate_mix_triton, m, s)
        for m in LARGE_M
        for s in MODEL_SHAPES + [OTHER_SHAPE]
    ]
    + [
        pytest.param(hc_up_gate_mix_small_m, m, s)
        for m in SMALL_M
        for s in MODEL_SHAPES + [OTHER_SHAPE]
    ],
)
def test_hc_up_gate_mix(kernel, num_tokens: int, shape) -> None:
    hidden, rank, dtype = shape
    gen = torch.Generator(device="cuda").manual_seed(0)
    kwargs = dict(dtype=dtype, device="cuda", generator=gen)
    # lowrank is a column slice of the merged down+inject output, as in the model.
    lowrank = torch.randn(num_tokens, rank + 16, **kwargs)[:, :rank]
    xn = torch.randn(num_tokens, HC * hidden, **kwargs)
    w_up = torch.randn(HC * hidden, rank, **kwargs) * rank**-0.5

    actual = kernel(lowrank, xn, w_up)
    expected = hc_gate_mix(xn, F.linear(lowrank, w_up), HC)

    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


def test_hc_padding_shard_is_not_expected_from_checkpoints(dist_init) -> None:
    """Checkpoints carry only the down and block-inject rows, not the padding."""
    from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual

    hc = GatedResidual(HyperConnectionConfig())
    assert hc.pad_size > 0
    linear = hc.input_mix_weight_down_block_inject
    with torch.no_grad():
        linear.weight.fill_(1.0)
    for shard_id, rows in ((0, hc.hc_lowrank), (1, hc.hc_count)):
        weight = torch.full((rows, hc.hyper_hidden_size), 2.0)
        weight.shard_id = shard_id
        set(linear.load_weights([("weight", weight)]))
    assert (linear.weight[: hc.hc_lowrank + hc.hc_count] == 2).all()
    assert not linear.weight[hc.hc_lowrank + hc.hc_count :].any()
    assert linear.pop_missing_shards() == []


def test_hc_quantized_projections_skip_bf16_fused_kernels(dist_init) -> None:
    """Fused HC kernels read raw BF16 weights; quantized ones must not reach them."""
    from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual

    flags = (
        "_use_hc_down_silu",
        "_use_hc_down_silu_sm100",
        "_use_hc_down_silu_triton",
        "_use_hc_up_gate_mix_small_m",
        "_use_hc_up_gate_mix_tcgen05",
        "_use_hc_up_gate_mix_triton",
    )
    hc = GatedResidual(HyperConnectionConfig())
    for flag in flags:
        setattr(hc, flag, True)
    hc.process_weights_after_loading()
    assert all(getattr(hc, flag) for flag in flags)  # BF16 weights: unchanged

    up = hc.input_mix_weight_up
    up.weight = torch.nn.Parameter(
        up.weight.data.to(torch.float8_e4m3fn), requires_grad=False
    )
    hc.process_weights_after_loading()
    assert not any(getattr(hc, flag) for flag in flags)


def test_hc_packed_weight_projections_use_linear_quant_method(dist_init) -> None:
    """A quant method that stores no `weight` (like compressed-tensors WNA16
    `weight_packed`) builds and runs HC through the Linear quant method."""
    from vllm.model_executor.layers.linear import LinearBase, LinearMethodBase
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizationConfig,
    )
    from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual

    class PackedMethod(LinearMethodBase):
        def create_weights(
            self, layer, input_size_per_partition, output_partition_sizes, *a, **kw
        ):
            rows = sum(output_partition_sizes)
            packed = torch.zeros(rows, input_size_per_partition // 8, dtype=torch.int32)
            layer.weight_packed = torch.nn.Parameter(packed, requires_grad=False)

        def apply(self, layer, x, bias=None):
            rows = layer.weight_packed.shape[0]
            return x.new_ones(*x.shape[:-1], rows)

    class PackedConfig(QuantizationConfig):
        def get_name(self):
            return "packed_test"

        def get_supported_act_dtypes(self):
            return [torch.bfloat16]

        @classmethod
        def get_min_capability(cls):
            return 0

        @staticmethod
        def get_config_filenames():
            return []

        @classmethod
        def from_config(cls, config):
            return cls()

        def get_quant_method(self, layer, prefix):
            return PackedMethod() if isinstance(layer, LinearBase) else None

    config = HyperConnectionConfig()
    hc = GatedResidual(config, quant_config=PackedConfig()).cuda()
    flags = (
        "_use_hc_down_silu",
        "_use_hc_down_silu_sm100",
        "_use_hc_down_silu_triton",
        "_use_hc_up_gate_mix_small_m",
        "_use_hc_up_gate_mix_tcgen05",
        "_use_hc_up_gate_mix_triton",
    )
    assert not any(getattr(hc, flag) for flag in flags)
    hc.process_weights_after_loading()
    assert not any(getattr(hc, flag) for flag in flags)

    kwargs = dict(dtype=config.params_dtype, device="cuda")
    xn = torch.randn(4, hc.hyper_hidden_size, **kwargs)
    lowrank, injection = hc._down_and_inject(xn)
    assert lowrank.shape[-1] == hc.hc_lowrank and injection.shape[-1] == hc.hc_count
    expected = hc_gate_mix(xn, torch.ones(4, hc.hyper_hidden_size, **kwargs), HC)
    torch.testing.assert_close(hc._up_gate_mix(lowrank, xn), expected)


requires_fp8 = pytest.mark.skipif(
    not current_platform.has_device_capability(89),
    reason="FP8 HC weights require SM89+",
)


def quantize_hc_weight_fp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-row E4M3, as in a channel-wise FP8 checkpoint."""
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    w = weight.float()
    scale = (w.abs().amax(dim=1) / fp8_max).clamp(min=torch.finfo(torch.float32).tiny)
    q = (w / scale[:, None]).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.contiguous()


def _dequant(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (weight.float() * scale[:, None]).to(torch.bfloat16)


@requires_fp8
@pytest.mark.parametrize("hidden,rank", [(2560, 320), (2048, 256)])
@pytest.mark.parametrize("num_tokens", [1, 2, 7, 16, 33, 64, 65, 1000, 1025, 2048])
def test_hc_down_silu_fp8(hidden: int, rank: int, num_tokens: int) -> None:
    hd = HC * hidden
    down_n = rank + HC + (-(rank + HC)) % 16
    gen = torch.Generator(device="cuda").manual_seed(num_tokens)
    kwargs = dict(dtype=torch.bfloat16, device="cuda", generator=gen)
    xn = torch.randn(num_tokens, hd, **kwargs)
    w_down = torch.randn(down_n, hd, **kwargs) * hd**-0.5
    q, scale = quantize_hc_weight_fp8(w_down)
    # The padding rows must never contribute to the outputs.
    q[rank + HC :] = float("nan")

    actual_lr, actual_inj = hc_down_silu_fp8(xn, q, scale, rank, HC)

    w_ref = _dequant(q[: rank + HC], scale[: rank + HC])
    if num_tokens > 1024:
        # The fallback is the BF16 path on dequantized weights; cuBLAS's BF16
        # GEMM itself exceeds this tolerance against an FP32 reference.
        down_ref = F.linear(xn, w_ref)
    else:
        down_ref = F.linear(xn.float(), w_ref.float()).bfloat16()
    torch.testing.assert_close(
        actual_lr, hc_silu(down_ref[:, :rank], HC), atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(actual_inj, down_ref[:, rank:], atol=1e-2, rtol=1e-2)


@requires_fp8
@pytest.mark.parametrize("hidden,rank", [(2560, 320), (2048, 256)])
@pytest.mark.parametrize("num_tokens", [1, 9, 16, 17, 64, 65, 1000])
def test_hc_up_gate_mix_fp8(hidden: int, rank: int, num_tokens: int) -> None:
    gen = torch.Generator(device="cuda").manual_seed(0)
    kwargs = dict(dtype=torch.bfloat16, device="cuda", generator=gen)
    lowrank = torch.randn(num_tokens, rank + 16, **kwargs)[:, :rank]
    xn = torch.randn(num_tokens, HC * hidden, **kwargs)
    w_up = torch.randn(HC * hidden, rank, **kwargs) * rank**-0.5
    q, scale = quantize_hc_weight_fp8(w_up)

    actual = hc_up_gate_mix_fp8(lowrank, xn, q, scale)
    expected = hc_gate_mix(xn, F.linear(lowrank, _dequant(q, scale)), HC)

    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


def _as_checkpoint_fp8(linear: torch.nn.Module, transposed: bool) -> None:
    """Store `linear` as channel-wise FP8, laid out the way FP8 quant methods
    leave it after loading: N x K, or a (K, N) view of it."""
    q, scale = quantize_hc_weight_fp8(linear.weight.data)
    linear.weight = torch.nn.Parameter(q.t() if transposed else q, requires_grad=False)
    linear.weight_scale = torch.nn.Parameter(scale[:, None], requires_grad=False)


@pytest.mark.skipif(
    not current_platform.is_device_capability((12, 1)),
    reason="GatedResidual selects the FP8 HC kernels on SM121 only",
)
@pytest.mark.parametrize("transposed", [False, True])
def test_gated_residual_uses_fp8_kernels_for_fp8_weights(
    dist_init, transposed: bool
) -> None:
    from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual

    torch.manual_seed(0)
    hc = GatedResidual(HyperConnectionConfig(hidden_size=2048, hc_lowrank=256)).cuda()
    up, down = hc.input_mix_weight_up, hc.input_mix_weight_down_block_inject
    with torch.no_grad():
        for linear in (up, down):
            linear.weight.normal_(std=linear.weight.shape[1] ** -0.5)

    hc.process_weights_after_loading()
    assert not hc._use_hc_fp8  # BF16 weights keep the BF16 kernels

    _as_checkpoint_fp8(up, transposed)
    _as_checkpoint_fp8(down, transposed)
    hc.process_weights_after_loading()
    assert hc._use_hc_fp8
    assert not (hc._use_hc_down_silu or hc._use_hc_up_gate_mix_small_m)

    def dequant(linear: torch.nn.Module) -> torch.Tensor:
        weight = linear.weight.t() if transposed else linear.weight
        return _dequant(weight, linear.weight_scale.reshape(-1))

    rank = hc.hc_lowrank
    xn = torch.randn(5, hc.hyper_hidden_size, dtype=torch.bfloat16, device="cuda")
    lowrank, injection = hc._down_and_inject(xn)
    down_ref = F.linear(xn, dequant(down))
    torch.testing.assert_close(
        lowrank, hc_silu(down_ref[:, :rank], HC), atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(
        injection, down_ref[:, rank : rank + HC], atol=1e-2, rtol=1e-2
    )
    expected = hc_gate_mix(xn, F.linear(lowrank, dequant(up)), HC)
    torch.testing.assert_close(
        hc._up_gate_mix(lowrank, xn), expected, atol=1e-2, rtol=1e-2
    )


@pytest.mark.parametrize("transposed", [False, True])
def test_hc_channel_fp8_projections_dequantize_to_bf16(
    dist_init, transposed, monkeypatch
) -> None:
    """Channel-wise FP8 HC projections are dequantized back to BF16 at load and
    keep the fused HC kernels; padding rows stay zero."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig
    from vllm.models.qwen4_exp.nvidia import hyperconnection
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual

    # Where the FP8 HC kernels are unsupported (not SM12x).
    monkeypatch.setattr(
        hyperconnection, "hc_fp8_weights_supported", lambda *args: False
    )
    torch.manual_seed(0)
    config = HyperConnectionConfig()
    hc = GatedResidual(config).cuda()
    expected = GatedResidual(config).cuda()
    flags = (
        "_use_hc_down_silu",
        "_use_hc_down_silu_sm100",
        "_use_hc_down_silu_triton",
        "_use_hc_up_gate_mix_small_m",
        "_use_hc_up_gate_mix_tcgen05",
        "_use_hc_up_gate_mix_triton",
    )
    down, expected_down = (m.input_mix_weight_down_block_inject for m in (hc, expected))
    projections = (
        (hc.input_mix_weight_up, expected.input_mix_weight_up),
        (down, expected_down),
    )
    for linear, reference in projections:
        rows, cols = linear.weight.shape
        w = torch.randn(rows, cols, device="cuda") * cols**-0.5
        scale = w.abs().amax(dim=1) / torch.finfo(torch.float8_e4m3fn).max
        q = (w / scale[:, None]).to(torch.float8_e4m3fn)
        padding = getattr(linear, "padding_size", 0)
        if padding:
            q[-padding:] = 0
            scale[-padding:] = float("nan")  # no checkpoint scale for padding
        dq = q.float() * scale[:, None]
        if padding:
            dq[-padding:] = 0
        with torch.no_grad():
            reference.weight.copy_(dq.to(torch.bfloat16))
        linear.weight = torch.nn.Parameter(
            q.t().contiguous().t() if transposed else q, requires_grad=False
        )
        linear.weight_scale = torch.nn.Parameter(scale[:, None], requires_grad=False)

    hc.process_weights_after_loading()

    for linear, reference in projections:
        assert linear.weight.dtype == torch.bfloat16
        assert not hasattr(linear, "weight_scale")
        assert isinstance(linear.quant_method, UnquantizedLinearMethod)
        torch.testing.assert_close(linear.weight, reference.weight, atol=0, rtol=0)
    assert all(getattr(hc, f) == getattr(expected, f) for f in flags)

    hidden = torch.randn(17, hc.hyper_hidden_size, dtype=torch.bfloat16, device="cuda")
    for got, want in zip(hc.mix(hidden), expected.mix(hidden)):
        if want is not None:
            torch.testing.assert_close(got, want, atol=0, rtol=0)


_HC_QUANT_SUFFIXES = ["weight_scale", "input_scale", "input_global_scale", "qzeros"]


@pytest.mark.parametrize("suffix", ["weight", "qweight", *_HC_QUANT_SUFFIXES])
def test_hc_checkpoint_mapper_stacks_every_quantized_tensor(suffix: str) -> None:
    """Each tensor of a split HC projection loads into its fused shard."""
    from vllm.models.qwen4_exp.nvidia.model import _EXTRA_WEIGHTS_MAPPER

    prefix = "model.layers.0.attn_hyper_connection."
    mixer = f"mtp.hyper_connection_mixer.input_mix_weight_down.{suffix}"
    names = [
        f"{prefix}input_mix_weight_down.{suffix}",
        f"{prefix}block_inject_weight.{suffix}",
        mixer,
    ]
    mapped = list(_EXTRA_WEIGHTS_MAPPER.apply((n, torch.empty(1)) for n in names))
    fused = f"{prefix}input_mix_weight_down_block_inject.{suffix}"
    assert [(n, getattr(t, "shard_id", None)) for n, t in mapped] == [
        (fused, 0),
        (fused, 1),
        (mixer, None),
    ]
