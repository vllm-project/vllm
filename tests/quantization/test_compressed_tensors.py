# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test model set-up and weight loading for llmcompressor-quantized models.

Run `pytest tests/quantization/test_compressed_tensors.py`.
"""

from unittest.mock import Mock

import pytest
import torch
from compressed_tensors.quantization import (
    ActivationOrdering,
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)

from tests.models.utils import check_logprobs_close
from tests.quantization.utils import load_model_without_vllm_runner
from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.config.kernel import KernelConfig
from vllm.forward_context import set_forward_context
from vllm.model_executor.kernels.linear import (
    Fp8BlockLinearKernel,
    TorchW8A16Fp8LinearKernel,
)
from vllm.model_executor.kernels.linear.fp8 import (
    MarlinFp8LinearKernel,
)
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import set_default_quant_scales
from vllm.model_executor.layers.fused_moe import UnquantizedFusedMoEMethod
from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
    CompressedTensorsKVCacheMethod,
    CompressedTensorsLinearMethod,
    CompressedTensorsW4A4Fp4,
    CompressedTensorsW4A4Mxfp4,
    CompressedTensorsW4A8Fp8,
    CompressedTensorsW6A8Mxfp6,
    CompressedTensorsW8A8Fp8,
    CompressedTensorsW8A8Int8,
    CompressedTensorsW8A8Mxfp8,
    CompressedTensorsW8A16Fp8,
    CompressedTensorsWNA8O8Int,
    CompressedTensorsWNA16,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_fp8 import (  # noqa: E501
    CompressedTensorsW8A8Fp8MoEMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
    find_matched_target,
    should_ignore_layer,
)
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
    ScaleDesc,
    kFp8Dynamic128Sym,
    kMxfp4Dynamic,
    kMxfp8Dynamic,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.utils import WeightsMapper
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types
from vllm.utils.import_utils import has_humming
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends.fa_utils import get_flash_attn_version

# AITER only supports per-channel-per-channel INT8 gemm
# and per-tensor-per-tensor INT8 GEMM.
# It does not support mix precision MM and mix quantization scheme.
ROCM_AITER_SUPPORTED_INT8_MODEL = [
    "neuralmagic/Llama-3.2-1B-quantized.w8a8",
    "nm-testing/tinyllama-oneshot-w8a8-channel-dynamic-token-v2",
]


@pytest.fixture(scope="function", autouse=True)
def enable_pickle(monkeypatch):
    """`LLM.apply_model` requires pickling a function."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")


def _compressed_tensors_actorder_config(actorder):
    return {
        "format": "pack-quantized",
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "strategy": "group",
                    "group_size": 128,
                    "symmetric": True,
                    "dynamic": False,
                    "actorder": actorder,
                },
            }
        },
    }


@pytest.mark.parametrize(
    "actorder", [ActivationOrdering.GROUP, ActivationOrdering.DYNAMIC, True]
)
def test_compressed_tensors_rejects_runtime_activation_order(actorder):
    with pytest.raises(ValueError, match="has been removed"):
        CompressedTensorsConfig.from_config(
            _compressed_tensors_actorder_config(actorder)
        )


@pytest.mark.parametrize(
    "actorder", [ActivationOrdering.STATIC, ActivationOrdering.WEIGHT, False, None]
)
def test_compressed_tensors_accepts_preordered_weights(actorder):
    config = CompressedTensorsConfig.from_config(
        _compressed_tensors_actorder_config(actorder)
    )
    assert config.target_scheme_map["Linear"]["weights"].actorder == (
        actorder.value if isinstance(actorder, ActivationOrdering) else None
    )


@pytest.mark.parametrize(
    "model_args",
    [
        (
            "nm-testing/tinyllama-oneshot-w8w8-test-static-shape-change",
            "tensor",
            QuantizationType.INT,
            2560,
            True,
        ),
        (
            "nm-testing/asym-w8w8-int8-static-per-tensor-tiny-llama",
            "tensor",
            QuantizationType.INT,
            2560,
            False,
        ),
    ],
)
def test_compressed_tensors_w8a8_static_setup(model_args, dist_init, workspace_init):
    model_path, strategy, quant_type, shape_0, is_symmetric = model_args

    model, _ = load_model_without_vllm_runner(model_path)
    layer = model.model.layers[0]

    qkv_proj = layer.self_attn.qkv_proj
    o_proj = layer.self_attn.o_proj
    gate_up_proj = layer.mlp.gate_up_proj
    down_proj = layer.mlp.down_proj

    def zp_valid(zp: torch.Tensor | None):
        if is_symmetric:
            return zp is None

        return zp is not None and zp.dtype is torch.int32

    assert zp_valid(qkv_proj.input_zero_point)
    assert zp_valid(o_proj.input_zero_point)
    assert zp_valid(gate_up_proj.input_zero_point)
    assert zp_valid(down_proj.input_zero_point)

    assert isinstance(qkv_proj.quant_method, CompressedTensorsLinearMethod)
    assert isinstance(o_proj.quant_method, CompressedTensorsLinearMethod)
    assert isinstance(gate_up_proj.quant_method, CompressedTensorsLinearMethod)
    assert isinstance(down_proj.quant_method, CompressedTensorsLinearMethod)
    assert isinstance(qkv_proj.scheme, CompressedTensorsW8A8Int8)

    assert qkv_proj.scheme.strategy == strategy
    assert qkv_proj.scheme.is_static_input_scheme
    expected_type = torch.int8

    assert qkv_proj.weight.dtype is expected_type
    assert o_proj.weight.dtype is expected_type
    assert gate_up_proj.weight.dtype is expected_type

    if qkv_proj.scheme.strategy == "tensor":
        assert len(qkv_proj.weight_scale.shape) == 2
        assert qkv_proj.weight_scale.shape[0] == shape_0
        assert qkv_proj.weight_scale.shape[1] == 1
    assert qkv_proj.weight_scale.dtype is torch.float32
    assert qkv_proj.input_scale.dtype is torch.float32


@pytest.mark.parametrize(
    "model_path",
    [
        "neuralmagic/Llama-3.2-1B-quantized.w8a8",
    ],
)
@pytest.mark.parametrize("max_tokens", [4])
@pytest.mark.parametrize("num_logprobs", [10])
@pytest.mark.parametrize(
    "use_aiter", [True, False] if current_platform.is_rocm() else [False]
)
def test_compressed_tensors_w8a8_logprobs(
    hf_runner,
    vllm_runner,
    example_prompts,
    model_path,
    max_tokens,
    num_logprobs,
    use_aiter,
    monkeypatch,
):
    if use_aiter:
        if model_path not in ROCM_AITER_SUPPORTED_INT8_MODEL:
            pytest.skip(f"Skip model {model_path} as it is not support by aiter.")
        # this will enable VLLM_ROCM_USE_AITER_LINEAR
        monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")

    dtype = "bfloat16"

    # skip language translation prompt for the static per tensor models
    if model_path in (
        "nm-testing/Meta-Llama-3-8B-Instruct-W8A8-Static-Per-Tensor-Sym",
        "nm-testing/Meta-Llama-3-8B-Instruct-W8A8-Static-Per-Tensor-Asym",
    ):
        example_prompts = example_prompts[0:-1]

    with hf_runner(model_path, dtype=dtype) as hf_model:
        hf_outputs = hf_model.generate_greedy_logprobs_limit(
            example_prompts, max_tokens, num_logprobs
        )

    with vllm_runner(model_path, dtype=dtype, enforce_eager=True) as vllm_model:
        vllm_outputs = vllm_model.generate_greedy_logprobs(
            example_prompts, max_tokens, num_logprobs
        )

    check_logprobs_close(
        outputs_0_lst=hf_outputs,
        outputs_1_lst=vllm_outputs,
        name_0="hf",
        name_1="vllm",
    )

    if current_platform.is_rocm():
        torch.accelerator.synchronize()


def test_compressed_tensors_no_enforce_eager(vllm_runner):
    model_path = "nm-testing/tinyllama-oneshot-w8w8-test-static-shape-change"
    with vllm_runner(model_path) as llm:
        output = llm.generate_greedy("Hello my name is", max_tokens=4)
        assert output


@pytest.mark.parametrize(
    "model_args",
    [
        ("nm-testing/tinyllama-oneshot-w8a8-dynamic-token-v2", "tensor"),
        (
            "nm-testing/tinyllama-oneshot-w8a8-channel-dynamic-token-v2",
            "channel",
        ),
    ],
)
@pytest.mark.parametrize(
    "use_aiter", [True, False] if current_platform.is_rocm() else [False]
)
def test_compressed_tensors_w8a8_dynamic_per_token(
    model_args, use_aiter, monkeypatch, dist_init, workspace_init
):
    model_path, strategy = model_args

    if use_aiter:
        if model_path not in ROCM_AITER_SUPPORTED_INT8_MODEL:
            pytest.skip(f"Skip model {model_path} as it is not support by aiter.")
        # this will enable VLLM_ROCM_USE_AITER_LINEAR
        monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")

    model, _ = load_model_without_vllm_runner(model_path, dtype=torch.float16)
    qkv_proj = model.model.layers[0].self_attn.qkv_proj
    assert isinstance(qkv_proj.quant_method, CompressedTensorsLinearMethod)
    assert isinstance(qkv_proj.scheme, CompressedTensorsW8A8Int8)
    assert not qkv_proj.scheme.is_static_input_scheme
    assert qkv_proj.scheme.strategy == strategy
    assert qkv_proj.weight.dtype is torch.int8


@pytest.mark.parametrize(
    "wNa16_args",
    [
        pytest.param(
            (
                "nm-testing/tinyllama-oneshot-w4a16-channel-v2",
                "channel",
                None,
                8,
                True,
            ),
            marks=pytest.mark.xfail(
                current_platform.is_xpu(),
                reason="XPUwNa16 int4 per-channel fails on XPU: "
                "https://github.com/vllm-project/vllm/issues/72551",
                strict=True,
            ),
        ),
        (
            "nm-testing/tinyllama-oneshot-w8a16-per-channel",
            "channel",
            None,
            4,
            True,
        ),
    ],
)
@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="The tests are skipped on non-CUDA/ROCm/XPU platform.",
)
def test_compressed_tensors_wNa16(vllm_runner, wNa16_args):
    model, strategy, group, pack_factor, symmetric = wNa16_args
    with vllm_runner(model, enforce_eager=True) as llm:

        def check_model(model):
            layer = model.model.layers[0]

            qkv_proj = layer.self_attn.qkv_proj
            assert isinstance(qkv_proj.quant_method, CompressedTensorsLinearMethod)
            assert isinstance(qkv_proj.scheme, CompressedTensorsWNA16)

            assert qkv_proj.scheme.strategy == strategy
            assert qkv_proj.scheme.group_size == (-1 if group is None else group)

            assert qkv_proj.scheme.pack_factor == pack_factor
            assert qkv_proj.scheme.symmetric == symmetric

        llm.apply_model(check_model)

        output = llm.generate_greedy("Hello my name is", max_tokens=4)
        assert output


def test_compressed_tensors_fp8(monkeypatch, dist_init, workspace_init):
    model_path = "nm-testing/Meta-Llama-3-8B-FP8-compressed-tensors-test"
    model, vllm_config = load_model_without_vllm_runner(model_path)
    target_device = torch.device(current_platform.device_type)

    layer = model.model.layers[0]
    qkv_proj = layer.self_attn.qkv_proj
    assert isinstance(qkv_proj.quant_method, CompressedTensorsLinearMethod)
    assert isinstance(
        qkv_proj.scheme,
        (CompressedTensorsW8A8Fp8, CompressedTensorsW8A16Fp8),
    )
    assert qkv_proj.input_scale.dtype is torch.float32

    if isinstance(qkv_proj.scheme, CompressedTensorsW8A8Fp8):
        assert len(qkv_proj.input_scale.shape) == 0
        assert qkv_proj.weight.dtype is current_platform.fp8_dtype()
        assert qkv_proj.weight_scale.dtype is torch.float32
        assert len(qkv_proj.weight_scale.shape) == 0

    monkeypatch.setattr(Attention, "forward", lambda _, q, k, v: q.contiguous())
    input_ids = torch.tensor([1, 2, 3, 4], device=target_device)
    positions = torch.arange(input_ids.numel(), device=target_device)
    with (
        set_current_vllm_config(vllm_config),
        set_forward_context(None, vllm_config, num_tokens=input_ids.numel()),
    ):
        hidden_states = model(input_ids, positions, None)
        logits = model.compute_logits(hidden_states)
    assert torch.isfinite(logits).all()


@pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="TorchW8A16Fp8LinearKernel serves FP8 weight-only on ROCm",
)
@pytest.mark.parametrize("strategy", ["channel", "tensor"])
@pytest.mark.parametrize(
    "widths,k", [([768, 768], 1536), ([512, 256], 1024), ([1024], 384)]
)
@override_parallel_groups(SingleRankGroup())
def test_compressed_tensors_w8a16_fp8_torch_kernel(
    default_vllm_config, strategy, widths, k
):
    """FP8 weight-only checkpoints dequantize the (K, N) weight the scheme
    hands over, scaling each output channel. The square fused layer catches a
    scale applied along K, which a shape check would miss."""
    default_vllm_config.model_config = ModelConfig(dtype="bfloat16")
    n = sum(widths)
    weights = QuantizationArgs(
        num_bits=8, type="float", strategy=strategy, symmetric=True
    )
    config = CompressedTensorsConfig.from_config(
        {"format": "float-quantized", "config_groups": {}}
    )
    scheme = config._get_scheme_from_parts(weights, None)
    assert isinstance(scheme, CompressedTensorsW8A16Fp8)

    set_random_seed(0)
    layer = torch.nn.Module()
    with torch.device(current_platform.device_type):
        scheme.create_weights(
            layer,
            input_size_per_partition=k,
            output_partition_sizes=widths,
            input_size=k,
            output_size=n,
            params_dtype=torch.bfloat16,
            weight_loader=None,
        )
        if strategy == "channel":
            layer.weight_scale.copy_(torch.rand(n, 1) * 1e-2 + 1e-3)
            channel_scale = layer.weight_scale.view(-1)
        else:
            shard_scales = torch.rand(len(widths)) * 1e-2 + 1e-3
            layer.weight_scale.copy_(shard_scales)
            channel_scale = shard_scales.repeat_interleave(torch.tensor(widths))
        layer.weight.copy_(torch.randn(n, k).to(torch.float8_e4m3fn))
        x = torch.randn(16, k, dtype=torch.bfloat16)
    assert isinstance(scheme.linear_kernel, TorchW8A16Fp8LinearKernel)
    ref_weight = layer.weight.float() * channel_scale[:, None]

    scheme.process_weights_after_loading(layer)

    assert layer.weight.shape == (n, k)
    assert torch.equal(layer.weight, ref_weight.to(torch.bfloat16))
    torch.testing.assert_close(
        scheme.apply_weights(layer, x).float(),
        x.float() @ ref_weight.t(),
        atol=2e-2,
        rtol=2e-2,
    )


def test_compressed_tensors_w8a8_fp8_moe_forwards_swiglu_params():
    quant_method = object.__new__(CompressedTensorsW8A8Fp8MoEMethod)
    quant_method.input_quant = QuantizationArgs(
        num_bits=8,
        type=QuantizationType.FLOAT,
        strategy=QuantizationStrategy.TOKEN,
        dynamic=True,
        symmetric=True,
    )
    quant_method.weight_block_size = None
    quant_method.fp8_backend = Fp8MoeBackend.TRITON

    layer = Mock()
    layer.w13_weight_scale = torch.ones(2, 4, 1)
    layer.w2_weight_scale = torch.ones(2, 8, 1)
    layer.w13_input_scale = None
    layer.w2_input_scale = None
    layer.swiglu_alpha = 1.702
    layer.swiglu_beta = None
    layer.swiglu_limit = 7.0

    quant_config = quant_method.get_fused_moe_quant_config(layer)

    assert quant_config.gemm1_alpha == 1.702
    assert quant_config.gemm1_beta is None
    assert quant_config.gemm1_clamp_limit == 7.0


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="This test is skipped on non-CUDA/ROCm platform.",
)
def test_compressed_tensors_kv_cache_fp8_per_tensor(vllm_runner):
    model_path = "nm-testing/TinyLlama-1.1B-Chat-v1.0-kvcache-fp8-tensor"
    with vllm_runner(model_path) as llm:
        output = llm.generate_greedy("Hello world!", max_tokens=4)
        assert output


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="This test is skipped on non-CUDA platform."
)
def test_compressed_tensors_kv_cache_fp8_per_attn_head(vllm_runner):
    model_path = "nm-testing/TinyLlama-1.1B-Chat-v1.0-kvcache-fp8-attn_head"
    try:
        fa_version = get_flash_attn_version()
    except Exception:
        pytest.skip("This test requires FlashAttention backend.")
    if fa_version is None or fa_version < 3:
        pytest.skip("This test requires FlashAttention version >= 3.")

    with vllm_runner(model_path, attention_config={"backend": "FLASH_ATTN"}) as llm:
        output = llm.generate_greedy("Hello world!", max_tokens=4)
        assert output


@pytest.mark.parametrize(
    ("is_fnuz", "has_scheme", "has_q_scale", "kv_expected", "q_expected"),
    [
        pytest.param(True, True, True, 0.6, 0.6, id="fnuz_with_q"),
        pytest.param(True, True, False, 0.6, 1.0, id="fnuz_no_q"),
        pytest.param(False, True, True, 0.3, 0.3, id="not_fnuz"),
        pytest.param(True, False, True, 0.3, 0.3, id="fnuz_no_scheme"),
    ],
)
def test_compressed_tensors_kv_scales_fnuz_doubling(
    monkeypatch, is_fnuz, has_scheme, has_q_scale, kv_expected, q_expected
):
    """Loaded KV scales double on fnuz; a missing q_scale stays 1.0."""
    monkeypatch.setattr(current_platform, "is_fp8_fnuz", lambda: is_fnuz)
    scheme = {"type": "float", "num_bits": 8, "strategy": "tensor", "symmetric": True}
    method = CompressedTensorsKVCacheMethod(
        CompressedTensorsConfig(
            target_scheme_map={},
            ignore=[],
            quant_format="float-quantized",
            kv_cache_scheme=scheme if has_scheme else None,
        )
    )

    layer = torch.nn.Module()
    set_default_quant_scales(layer, register_buffer=True)
    layer.kv_cache_dtype = "fp8"
    layer.num_kv_heads = 1
    method.create_weights(layer)
    for name in ("k_scale", "v_scale"):
        getattr(layer, name).data.fill_(0.3)
    if has_q_scale:
        layer.q_scale.data.fill_(0.3)

    method.process_weights_after_loading(layer)
    assert layer._k_scale.item() == pytest.approx(kv_expected)
    assert layer._k_scale_float == pytest.approx(kv_expected)
    assert layer._v_scale_float == pytest.approx(kv_expected)
    assert layer._q_scale_float == pytest.approx(q_expected)
    assert layer._k_scale_cpu.item() == pytest.approx(kv_expected)

    # A second call must not compound the factor.
    ptrs = [layer._k_scale.data_ptr(), layer._q_scale.data_ptr()]
    method.process_weights_after_loading(layer)
    assert [layer._k_scale.data_ptr(), layer._q_scale.data_ptr()] == ptrs
    assert layer._k_scale_float == pytest.approx(kv_expected)
    assert layer._q_scale_float == pytest.approx(q_expected)


@pytest.mark.parametrize(
    "args",
    [
        ("nm-testing/TinyLlama-1.1B-Chat-v1.0-NVFP4A16", True),
        ("nm-testing/TinyLlama-1.1B-Chat-v1.0-NVFP4", False),
    ],
)
def test_compressed_tensors_nvfp4(args, dist_init, workspace_init):
    model_path, use_a16 = args
    is_rocm_and_unsupported = (
        model_path == "nm-testing/TinyLlama-1.1B-Chat-v1.0-NVFP4A16"
        and current_platform.is_rocm()
    )
    if is_rocm_and_unsupported:
        with pytest.raises(
            ValueError,
            match="Forced NVFP4 kernel MarlinNvFp4LinearKernel is not supported",
        ):
            load_model_without_vllm_runner(model_path)
        return

    try:
        model, _ = load_model_without_vllm_runner(model_path)
    except ValueError as exc:
        pytest.fail(f"Unexpected NVFP4 loading failure: {exc}")

    qkv_proj = model.model.layers[0].self_attn.qkv_proj
    assert isinstance(qkv_proj.quant_method, CompressedTensorsLinearMethod)
    assert isinstance(qkv_proj.scheme, CompressedTensorsW4A4Fp4)
    assert qkv_proj.scheme.use_a16 == use_a16
    assert qkv_proj.scheme.group_size == 16


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(90),
    reason="W4A8 FP8 is not yet supported on this GPU type.",
)
@pytest.mark.parametrize(
    "args",
    [("vllm/TinyLlama-1.1B-Chat-v1.0-W4A8-e2e", CompressedTensorsW4A8Fp8)],
)
def test_compressed_tensors_w4a8_fp8(vllm_runner, args):
    model, scheme = args
    with vllm_runner(model, enforce_eager=True) as llm:

        def check_model(model):
            layer = model.model.layers[0]

            qkv_proj = layer.self_attn.qkv_proj
            o_proj = layer.self_attn.o_proj
            gate_up_proj = layer.mlp.gate_up_proj
            down_proj = layer.mlp.down_proj

            for proj in (qkv_proj, o_proj, gate_up_proj, down_proj):
                assert isinstance(proj.quant_method, CompressedTensorsLinearMethod)
                assert isinstance(proj.scheme, scheme)

                assert proj.weight_packed.dtype is torch.int32
                assert proj.weight_scale.dtype is torch.float8_e4m3fn
                assert proj.weight_chan_scale.dtype is torch.float32
                assert proj.scheme.group_size == 128

        llm.apply_model(check_model)
        output = llm.generate_greedy("Hello my name is", max_tokens=4)
        print(output)
        assert output


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="This test is skipped on non-CUDA/ROCm platform.",
)
@pytest.mark.parametrize(
    "model,prompt,exp_perplexity",
    [
        (
            "nm-testing/Llama-3.2-1B-Instruct-spinquantR1R2R4-w4a16",
            "Flat is better than nested.\nSparse is better than dense.",
            150.0,
        ),
        pytest.param(
            "nm-testing/Llama-3.2-1B-Instruct-quip-w4a16",
            "Flat is better than nested.\nSparse is better than dense.",
            150.0,
            marks=pytest.mark.skipif(
                not current_platform.is_cuda(), reason="hadacore is CUDA-only"
            ),
        ),
        pytest.param(
            "nm-testing/Llama-3.2-1B-Instruct-quipv16-nvfp4",
            "Flat is better than nested.\nSparse is better than dense.",
            150.0,
            marks=pytest.mark.skipif(
                not current_platform.is_cuda(), reason="hadacore is CUDA-only"
            ),
        ),
    ],
)
def test_compressed_tensors_transforms_perplexity(
    vllm_runner, model, prompt, exp_perplexity
):
    with vllm_runner(model, enforce_eager=True) as llm:
        perplexity = llm.generate_prompt_perplexity([prompt])[0]
        print(perplexity)
        assert perplexity <= exp_perplexity


@pytest.mark.parametrize(
    "linear_backend", ["auto", "marlin"] if current_platform.is_cuda() else ["auto"]
)
def test_compressed_tensors_fp8_block_enabled(
    linear_backend, dist_init, workspace_init
):
    model_path = "RedHatAI/Qwen3-0.6B-FP8-BLOCK"
    model, _ = load_model_without_vllm_runner(
        model_path,
        vllm_config_kwargs={
            "kernel_config": KernelConfig(linear_backend=linear_backend)
        },
    )
    fp8_dtype = current_platform.fp8_dtype()
    layer = model.model.layers[0]

    qkv_proj = layer.self_attn.qkv_proj
    assert isinstance(qkv_proj.quant_method, CompressedTensorsLinearMethod)
    assert isinstance(qkv_proj.scheme, CompressedTensorsW8A8Fp8)
    if linear_backend == "marlin":
        assert isinstance(qkv_proj.scheme.fp8_linear, MarlinFp8LinearKernel)
        assert qkv_proj.weight.dtype is torch.int32
        assert qkv_proj.weight_scale.dtype is qkv_proj.orig_dtype
    else:
        assert isinstance(qkv_proj.scheme.fp8_linear, Fp8BlockLinearKernel)
        assert qkv_proj.weight.dtype is fp8_dtype
        assert qkv_proj.weight_scale.dtype is torch.float32
    assert len(qkv_proj.weight.shape) == 2
    assert len(qkv_proj.weight_scale.shape) == 2

    if linear_backend == "auto":
        input_quant_op = qkv_proj.scheme.fp8_linear.quant_fp8
        assert isinstance(input_quant_op, QuantFP8)
        assert input_quant_op._forward_method in (
            input_quant_op.forward_cuda,
            input_quant_op.forward_hip,
            input_quant_op.forward_xpu,
        )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="This test is not for non-CUDA/ROCm platforms",
)
def test_compressed_tensors_moe_ignore_with_model(vllm_runner):
    """Integration test for MoE layer ignore functionality with a real model.

    This test would verify that when loading a compressed-tensors quantized
    MoE model where some MoE layers are in the ignore list, those layers
    use UnquantizedFusedMoEMethod while non-ignored layers use the
    quantized method.

    Expected model structure:
    - Compressed-tensors quantized MoE model (e.g., Mixtral-based)
    - Config with ignore list containing specific MoE layers
    - Multiple MoE layers where some are quantized and some are not
    """
    # model_path = "nm-testing/tinysmokeqwen3moe-W4A16-first-only" # CT 12.3
    model_path = "nm-testing/tinysmokeqwen3moe-W4A16-first-only-CTstable"  # CT 12.2

    with vllm_runner(model_path, enforce_eager=True) as llm:

        def check_model(model):
            from vllm.model_executor.layers.fused_moe import MoERunner
            from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
                CompressedTensorsMoEMethod,
            )

            # Check layer 0 MoE (should be quantized)
            layer_quantized = model.model.layers[0].mlp.experts
            assert isinstance(layer_quantized, MoERunner)
            assert isinstance(layer_quantized._quant_method, CompressedTensorsMoEMethod)

            # Check layer 10 MoE (should be unquantized + ignored)
            layer_unquantized = model.model.layers[3].mlp.experts
            assert isinstance(layer_unquantized, MoERunner)
            assert isinstance(
                layer_unquantized._quant_method, UnquantizedFusedMoEMethod
            )

        llm.apply_model(check_model)

        # Verify the model can generate output
        output = llm.generate_greedy("Hello, my name is", max_tokens=4)
        assert output


def test_w4a16_moe_torch_compile(vllm_runner):
    """Regression test: MoE quant_config must be initialized inside the
    moe_forward custom op, not just in forward_native which is compiled by
    Dynamo (attribute mutations are not replayed at runtime).

    Without the fix in _moe_forward/_moe_forward_shared, this hits:
        AssertionError: Hidden size mismatch 2048 != 1024
    because use_int4_w4a16 is False (moe_quant_config stays None).
    """
    model_path = "nm-testing/tinysmokeqwen3moe-W4A16-first-only-CTstable"

    with vllm_runner(
        model_path,
        enforce_eager=False,
        max_model_len=256,
        compilation_config={
            "cudagraph_mode": "NONE",
        },
    ) as llm:
        output = llm.generate_greedy("Hi", max_tokens=1)
        assert output


def _make_ct_config(*, target: str = "Linear") -> CompressedTensorsConfig:
    """Build a minimal CompressedTensorsConfig with INT8 channel quant."""
    weight_quant = QuantizationArgs(
        num_bits=8,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.CHANNEL,
        symmetric=True,
        dynamic=False,
    )
    return CompressedTensorsConfig(
        target_scheme_map={
            target: {
                "weights": weight_quant,
                "input_activations": None,
                "format": "pack-quantized",
            }
        },
        ignore=[],
        quant_format="pack-quantized",
    )


def test_get_quant_method_returns_linear_method_for_parallel_lm_head():
    """ParallelLMHead whose name matches a target must get a quantised method."""
    config = _make_ct_config(target="re:.*lm_head")
    mock_lm_head = Mock(spec=ParallelLMHead)
    mock_lm_head.__class__ = ParallelLMHead

    method = config.get_quant_method(mock_lm_head, prefix="model.lm_head")

    assert isinstance(method, CompressedTensorsLinearMethod), (
        f"Expected CompressedTensorsLinearMethod, got {type(method).__name__}"
    )


def test_get_quant_method_returns_none_for_ignored_parallel_lm_head():
    """ParallelLMHead on the ignore list should be left unquantized (None)."""
    config = _make_ct_config(target="re:.*lm_head")
    config.ignore = ["re:.*lm_head"]
    mock_lm_head = Mock(spec=ParallelLMHead)
    mock_lm_head.__class__ = ParallelLMHead

    method = config.get_quant_method(mock_lm_head, prefix="model.lm_head")

    assert method is None, (
        f"Expected None for ignored ParallelLMHead, got {type(method).__name__}"
    )


def test_get_quant_method_returns_none_for_unmatched_parallel_lm_head():
    """ParallelLMHead with target='Linear' (typical real model) must not crash.

    Most compressed-tensors models only target 'Linear'. ParallelLMHead does
    not match that target, so get_quant_method should return None (unquantized)
    instead of raising ValueError.
    """
    config = _make_ct_config(target="Linear")
    mock_lm_head = Mock(spec=ParallelLMHead)
    mock_lm_head.__class__ = ParallelLMHead

    method = config.get_quant_method(mock_lm_head, prefix="model.lm_head")

    assert method is None, (
        f"Expected None for unmatched ParallelLMHead, got {type(method).__name__}"
    )


def test_find_matched_target_returns_none_on_no_match():
    result = find_matched_target(
        layer_name="model.layers.0.self_attn.qkv_proj",
        module=Mock(spec=torch.nn.Linear),
        targets=["no_match_target"],
    )
    assert result is None


@pytest.mark.parametrize(("up_bits", "observer"), [(4, None), (4, "minmax"), (8, None)])
def test_fused_layer_checks_resolved_shard_schemes(up_bits, observer):
    weights = {"type": "int", "strategy": "group", "group_size": 128}
    config = CompressedTensorsConfig.from_config(
        {
            "format": "pack-quantized",
            "config_groups": {
                "gate": {
                    "targets": [r"re:.*\.gate_proj$"],
                    "weights": {**weights, "num_bits": 4},
                },
                "up": {
                    "targets": [r"re:.*\.up_proj$"],
                    "weights": {**weights, "num_bits": up_bits, "observer": observer},
                    "format": "pack-quantized",
                },
            },
        }
    )
    config.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    layer = torch.nn.Linear(128, 2)
    if up_bits == 4:
        scheme = config.get_scheme_dict(layer, "mlp.gate_up_proj")
        assert scheme is not None and isinstance(scheme["weights"], QuantizationArgs)
        assert scheme["weights"].num_bits == 4
        assert scheme["format"] == "pack-quantized"
    else:
        with pytest.raises(ValueError, match=r"mlp\.gate_up_proj"):
            config.get_scheme_dict(layer, "mlp.gate_up_proj")


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("default", ["Linear", r"re:.*\.[qkv]_proj$", r"re:.*_proj$"])
def test_fused_layer_resolves_overrides_per_shard(default, reverse):
    weights = {"type": "int", "num_bits": 4, "group_size": 128}
    groups = {
        "default": {"targets": [default], "weights": weights},
        "override": {
            "targets": ["attn.k_proj"],
            "weights": {**weights, "num_bits": 8},
        },
    }
    if reverse:
        groups = dict(reversed(groups.items()))
    config = CompressedTensorsConfig.from_config(
        {"format": "pack-quantized", "config_groups": groups}
    )
    config.packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    layer = torch.nn.Linear(128, 3)
    with pytest.raises(ValueError, match=r"attn\.qkv_proj.*attn\.k_proj"):
        config.get_scheme_dict(layer, "attn.qkv_proj")


@pytest.mark.parametrize("direct", ["mlp.fused", r"re:.*\.fused$"])
def test_fused_layer_direct_target_takes_precedence(direct):
    targets = ["Linear", "re:.*", "mlp.left", "mlp.right", direct]
    assert (
        find_matched_target(
            "mlp.fused",
            torch.nn.Linear(1, 1),
            iter(targets),
            {"fused": ["left", "right"]},
        )
        == direct
    )


def test_fused_layer_requires_a_scheme_for_each_projection():
    config = _make_ct_config(target="mlp.left")
    config.packed_modules_mapping = {"fused": ["left", "right"]}
    layer = torch.nn.Linear(1, 1)
    with pytest.raises(ValueError, match=r"mlp\.fused"):
        config.get_scheme_dict(layer, "mlp.fused")
    assert config.get_scheme_dict(layer, "other.fused") is None


@pytest.mark.parametrize("explicit", ["gate_proj", "up_proj"])
@pytest.mark.parametrize(
    "extra",
    [
        {"group_size": -1},
        {"scale_dtype": "bfloat16"},
        {"scale_dtype": "float16"},
        {"zp_dtype": "uint8"},
    ],
    ids=["channel", "scale", "fp16-scale-on-bf16", "symmetric-zp"],
)
def test_fused_layer_equivalent_channel_weights(extra, explicit):
    weights = {"num_bits": 4, "type": "int", "strategy": "channel"}
    projs = ["gate_proj", "up_proj"]
    groups = {
        name: {"targets": [f"mlp.{name}"], "weights": weights.copy()} for name in projs
    }
    groups[explicit]["weights"].update(extra)
    config = CompressedTensorsConfig.from_config(
        {"format": "pack-quantized", "config_groups": groups}
    )
    config.packed_modules_mapping = {"gate_up_proj": projs}
    layer = torch.nn.Linear(128, 2, dtype=torch.bfloat16)
    scheme = config.get_scheme(layer, "mlp.gate_up_proj")
    assert isinstance(scheme, CompressedTensorsWNA16)
    assert scheme.group_size == -1
    assert scheme.num_bits == 4
    assert config.target_scheme_map["mlp.gate_proj"]["weights"].group_size == (
        groups["gate_proj"]["weights"].get("group_size")
    )


@pytest.mark.parametrize(
    "change",
    [
        {"weights": {"group_size": 64}},
        {"weights": {"symmetric": False}},
        {"weights": {"scale_dtype": "uint8"}},
        {"input_activations": {"strategy": "token", "dynamic": True}},
        {"output_activations": {"strategy": "tensor"}},
        {"format": "dense"},
    ],
)
def test_fused_layer_checks_last_qkv_shard(change):
    weights = {"num_bits": 4, "type": "int", "group_size": 128}
    config = CompressedTensorsConfig.from_config(
        {
            "format": "pack-quantized",
            "config_groups": {
                "qk": {"targets": [r"re:.*\.[qk]_proj$"], "weights": weights},
                "v": {
                    "targets": ["attn.v_proj"],
                    **change,
                    "weights": {**weights, **change.get("weights", {})},
                },
            },
        }
    )
    config.packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    layer = torch.nn.Linear(128, 3, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match=r"attn\.qkv_proj"):
        config.get_scheme_dict(layer, "attn.qkv_proj")


def _w8a8_group(target, *, dtype="int", static=False):
    return {
        "targets": [target],
        "weights": {"num_bits": 8, "type": dtype, "strategy": "channel"},
        "input_activations": {
            "num_bits": 8,
            "type": dtype,
            "strategy": "tensor" if static else "token",
            "dynamic": not static,
        },
    }


@pytest.mark.parametrize("reverse", [False, True])
def test_fused_layer_matches_runtime_class_before_base(default_vllm_config, reverse):
    from vllm.models.deepseek_v4.common.grouped_wo_a import DeepseekV4GroupedWoA

    name = "model.layers.0.attn.wo_a"
    with override_parallel_groups(SingleRankGroup()):
        layer = DeepseekV4GroupedWoA(64, 64, n_groups=2, bias=False, prefix=name)

    # The runtime class has no "Linear" in its name. It inherits LinearBase.
    assert find_matched_target(name, layer, ["Linear"]) == "Linear"
    groups = {
        "base": _w8a8_group("ColumnParallelLinear"),
        "specific": _w8a8_group("DeepseekV4GroupedWoA"),
    }
    groups["specific"]["weights"]["num_bits"] = 4
    if reverse:
        groups = dict(reversed(groups.items()))
    config = CompressedTensorsConfig.from_config(
        {"format": "int-quantized", "config_groups": groups}
    )
    scheme = config.get_scheme_dict(layer, name)
    assert scheme is not None
    weights = scheme["weights"]
    assert isinstance(weights, QuantizationArgs)
    assert weights.num_bits == 4


@pytest.mark.parametrize(
    "target", ["Embedding", "model.embed_tokens", r"re:.*\.embed_tokens$"]
)
def test_fused_layer_embedding_target_excludes_lm_head(target, default_vllm_config):
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    config = CompressedTensorsConfig.from_config(
        {
            "format": "pack-quantized",
            "config_groups": {
                "embed": {
                    "targets": [target],
                    "weights": {"type": "int", "num_bits": 4, "strategy": "channel"},
                },
            },
        }
    )
    with override_parallel_groups(SingleRankGroup()):
        embedding = VocabParallelEmbedding(
            128, 64, quant_config=config, prefix="model.embed_tokens"
        )
        head = ParallelLMHead(128, 64, quant_config=config, prefix="lm_head")
    assert embedding.weight_packed.dtype == torch.int32
    assert config.get_scheme_dict(head, "lm_head") is None


@pytest.mark.parametrize("explicit", ["gate_proj", "up_proj"])
@pytest.mark.parametrize("field", ["weights", "input_activations"])
def test_fused_layer_int8_scale_dtype_default(explicit, field):
    parts = ["gate_proj", "up_proj"]
    groups = {name: _w8a8_group(f"mlp.{name}") for name in parts}
    groups[explicit][field]["scale_dtype"] = "float32"
    config = CompressedTensorsConfig.from_config(
        {"format": "int-quantized", "config_groups": groups}
    )
    config.packed_modules_mapping = {"gate_up_proj": parts}
    scheme = config.get_scheme(torch.nn.Linear(128, 2), "mlp.gate_up_proj")
    assert isinstance(scheme, CompressedTensorsW8A8Int8)


@pytest.mark.parametrize("explicit", ["gate_proj", "up_proj"])
@pytest.mark.parametrize("field", ["weights", "input_activations"])
@pytest.mark.parametrize("static", [False, True])
def test_fused_layer_fp8_scale_dtype_default(explicit, field, static):
    parts = ["gate_proj", "up_proj"]
    groups = {
        name: _w8a8_group(f"mlp.{name}", dtype="float", static=static) for name in parts
    }
    groups[explicit][field]["scale_dtype"] = "float32"
    config = CompressedTensorsConfig.from_config(
        {"format": "float-quantized", "config_groups": groups}
    )
    config.packed_modules_mapping = {"gate_up_proj": parts}
    scheme = config.get_scheme_dict(torch.nn.Linear(128, 2), "mlp.gate_up_proj")
    assert scheme is not None and scheme["format"] == "float-quantized"
    assert (
        config.target_scheme_map[f"mlp.{explicit}"][field].scale_dtype == torch.float32
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_fused_layer_rejects_incompatible_storage_before_copy(
    default_vllm_config, dtype
):
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear
    from vllm.model_executor.layers.quantization.online.requantization import (
        skip_checkpoint_backend_selection,
    )

    config = CompressedTensorsConfig.from_config(
        {"format": "int-quantized", "config_groups": {"all": _w8a8_group("Linear")}}
    )
    with (
        override_parallel_groups(SingleRankGroup()),
        skip_checkpoint_backend_selection(),
    ):
        layer = MergedColumnParallelLinear(
            64, [32, 32], bias=False, quant_config=config, prefix="mlp.gate_up_proj"
        )
    weight = layer.weight
    weight.data.fill_(7)
    with pytest.raises(ValueError, match=r"mlp\.gate_up_proj.*int8"):
        weight.weight_loader(weight, torch.zeros(32, 64, dtype=dtype), 1)
    assert torch.all(weight == 7)


@pytest.mark.parametrize("fused", ["gate_up_proj", "qkv_proj"])
@pytest.mark.parametrize("field", ["weight", "weight_scale", "weight_packed"])
def test_fused_layer_ignored_stream_rejects_before_copy(
    default_vllm_config, fused, field
):
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        QKVParallelLinear,
    )
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
    from vllm.model_executor.models.utils import AutoWeightsLoader

    prefix = f"block.{fused}"
    config = CompressedTensorsConfig.from_config(
        {
            "format": "int-quantized",
            "config_groups": {"all": _w8a8_group("Linear")},
            "ignore": [prefix],
        }
    )
    config.packed_modules_mapping = Qwen3ForCausalLM.packed_modules_mapping
    parts = config.packed_modules_mapping[fused]
    kwargs = dict(
        bias=False, params_dtype=torch.bfloat16, quant_config=config, prefix=prefix
    )
    with override_parallel_groups(SingleRankGroup()):
        if fused == "qkv_proj":
            layer = QKVParallelLinear(64, 32, 1, **kwargs)
        else:
            layer = MergedColumnParallelLinear(64, [32, 32], **kwargs)
    model = torch.nn.Module()
    model.block = torch.nn.ModuleDict({fused: layer})
    weight = layer.get_parameter("weight")
    weight.data.fill_(7)
    mapper = Qwen3ForCausalLM.hf_to_vllm_mapper
    # The first incompatible field must fail even when scales arrive first.
    tensor = {
        "weight": torch.ones(32, 64, dtype=torch.int8),
        "weight_scale": torch.ones(32, 1),
        "weight_packed": torch.ones(32, 8, dtype=torch.int32),
    }[field]
    with pytest.raises(ValueError, match=prefix):
        AutoWeightsLoader(model).load_weights(
            [(f"block.{parts[0]}.{field}", tensor)], mapper=mapper
        )
    assert torch.all(weight == 7)
    assert not layer.loaded_shard_ids

    # Regular float casts should still work on the same unquantized layer.
    valid = [
        (f"block.{part}.weight", torch.full((32, 64), i, dtype=torch.float16))
        for i, part in enumerate(parts)
    ]
    AutoWeightsLoader(model).load_weights(reversed(valid), mapper=mapper)
    torch.testing.assert_close(weight, torch.cat([w for _, w in valid]).bfloat16())


def test_fused_layer_checks_split_weights_against_fused_target(default_vllm_config):
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear
    from vllm.model_executor.layers.quantization.online.requantization import (
        skip_checkpoint_backend_selection,
    )

    up = _w8a8_group("mlp.up_proj")
    up["weights"]["num_bits"] = 4
    config = CompressedTensorsConfig.from_config(
        {
            "format": "int-quantized",
            "config_groups": {"up": up, "fused": _w8a8_group("mlp.gate_up_proj")},
        }
    )
    config.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    with (
        override_parallel_groups(SingleRankGroup()),
        skip_checkpoint_backend_selection(),
    ):
        layer = MergedColumnParallelLinear(
            64, [32, 32], bias=False, quant_config=config, prefix="mlp.gate_up_proj"
        )
    # Both schemes store int8. Only the incoming shard distinguishes them.
    weight = layer.weight
    weight.weight_loader(weight, torch.full_like(weight, 7), None)
    with pytest.raises(ValueError, match=r"mlp\.up_proj"):
        weight.weight_loader(weight, torch.zeros(32, 64, dtype=torch.int8), 1)
    assert torch.all(weight == 7)


def test_fused_layer_partial_exclusion_matching_the_fused_name():
    config = _make_ct_config()
    config.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    config.ignore = [r"re:.*up_proj$"]
    with pytest.raises(ValueError, match="different quantization schemes"):
        config.get_scheme_dict(torch.nn.Linear(128, 2), "mlp.gate_up_proj")


@pytest.mark.parametrize("reverse", [False, True])
def test_fused_layer_path_regex_cannot_supply_class_default(reverse):
    groups = {
        "up": _w8a8_group(r"re:.*(Linear|\.up_proj)$"),
        "all": _w8a8_group("Linear"),
    }
    groups["up"]["weights"]["num_bits"] = 4
    if reverse:
        groups = dict(reversed(groups.items()))
    config = CompressedTensorsConfig.from_config(
        {"format": "int-quantized", "config_groups": groups}
    )
    config.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    with pytest.raises(ValueError, match=r"mlp\.gate_up_proj"):
        config.get_scheme_dict(torch.nn.Linear(128, 2), "mlp.gate_up_proj")


@pytest.mark.parametrize("ignore", ["mlp.up_proj", r"re:.*up_proj$", "Linear"])
def test_fused_layer_ignored_and_untargeted_shards_stay_unquantized(ignore):
    config = _make_ct_config(target="mlp.up_proj")
    config.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    config.ignore = [ignore]
    assert config.get_scheme_dict(torch.nn.Linear(128, 2), "mlp.gate_up_proj") is None


@pytest.mark.parametrize("bits", [4, 6, 8])
def test_fused_layer_mx_scale_defaults(bits):
    weights = {"type": "float", "num_bits": bits, "group_size": 32}
    groups = {
        "gate": {"targets": ["gate_proj"], "weights": weights},
        "up": {"targets": ["up_proj"], "weights": {**weights, "scale_dtype": "uint8"}},
    }
    fmt = "mxfp8-quantized" if bits == 8 else f"mxfp{bits}-pack-quantized"
    config = CompressedTensorsConfig.from_config(
        {"format": fmt, "config_groups": groups}
    )
    config.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    layer = torch.nn.Linear(128, 2)
    if bits == 8:
        with pytest.raises(ValueError, match="gate_up_proj"):
            config.get_scheme_dict(layer, "gate_up_proj")
    else:
        scheme = config.get_scheme_dict(layer, "gate_up_proj")
        assert scheme is not None
        assert scheme["weights"] is config.target_scheme_map["gate_proj"]["weights"]
        assert scheme["format"] == fmt


def test_fused_layer_matches_only_the_final_module():
    from vllm.model_executor.layers.quantization.compressed_tensors.transform.linear import (  # noqa: E501
        get_layer_partition_names,
    )

    mapping = {
        "kv_proj": ["k_proj", "v_proj"],
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    }
    name = "qkv_proj.attn.qkv_proj"
    targets = ["qkv_proj.attn." + part for part in mapping["qkv_proj"]]
    layer = torch.nn.Linear(1, 1)
    assert find_matched_target(name, layer, iter(targets), mapping) == targets[0]
    assert get_layer_partition_names(name, mapping) == targets
    assert should_ignore_layer(name, targets, mapping)
    assert (
        find_matched_target(
            "other_qkv_proj",
            layer,
            ["other_" + p for p in mapping["qkv_proj"]],
            mapping,
        )
        is None
    )


def test_get_scheme_dict_returns_none_on_no_match():
    config = _make_ct_config(target="matched_layer")
    result = config.get_scheme_dict(
        layer=Mock(spec=torch.nn.Linear),
        layer_name="model.layers.0.unmatched_layer",
    )
    assert result is None


def test_apply_vllm_mapper_rewrites_regex_literals_and_keeps_fusion():
    """Prefix, substring, and suffix rules apply to re: targets.

    Stacked q/k/v maps stay on concrete paths. Class names and kv-cache
    field names are left alone.
    """
    gate = {"weights": "gate"}
    attn = {"weights": "attn"}
    linear = {"weights": "linear"}
    config = CompressedTensorsConfig(
        target_scheme_map={
            "Linear": linear,
            r"re:^model\.layers\.\d+\.mlp\.fc1\.gate\Z": gate,
            r"re:.*self_attn\..*": attn,
            r"re:^model\.layers\.\d+\.self_attn\.q_proj\Z": {"weights": "q"},
        },
        ignore=[
            "multi_modal_projector.linear_1",
            r"re:^multi_modal_projector\.linear_\d+\Z",
            r"re:^model\.layers\.\d+\.mlp\.gate\Z",
            r"re:^model\.layers\.\d+\.ffn\.gate\.bias\Z",
            r"re:^mtp\.layers\.\d+\Z",
        ],
        quant_format="pack-quantized",
        kv_cache_scheme={
            "type": "float",
            "num_bits": 8,
            "strategy": "tensor",
            "symmetric": True,
        },
    )
    mapper = WeightsMapper(
        orig_to_new_prefix={
            "multi_modal_projector.": "vision_tower.multi_modal_projector.",
        },
        orig_to_new_substr={
            ".mlp.fc1.": ".fc1.",
            ".mlp.fc2.": ".fc2.",
            ".shared_experts.w2": ".shared_experts.down_proj",
            "mtp.": None,
        },
        orig_to_new_suffix={
            ".ffn.gate.bias": ".ffn.gate.e_score_correction_bias",
        },
        orig_to_new_stacked={
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
        },
    )
    config.apply_vllm_mapper(mapper)

    assert config.target_scheme_map["Linear"] is linear
    assert config.target_scheme_map[r"re:.*self_attn\..*"] is attn
    assert config.target_scheme_map[r"re:^model\.layers\.\d+\.fc1\.gate\Z"] is gate
    # Stacked fusion is not written into regex targets.
    assert r"re:^model\.layers\.\d+\.self_attn\.q_proj\Z" in config.target_scheme_map
    assert config.kv_cache_scheme == {
        "type": "float",
        "num_bits": 8,
        "strategy": "tensor",
        "symmetric": True,
    }
    assert "vision_tower.multi_modal_projector.linear_1" in config.ignore
    assert r"re:^vision_tower\.multi_modal_projector\.linear_\d+\Z" in config.ignore
    assert r"re:^model\.layers\.\d+\.mlp\.gate\Z" in config.ignore
    assert (
        r"re:^model\.layers\.\d+\.ffn\.gate\.e_score_correction_bias\Z" in config.ignore
    )
    assert r"re:^mtp\.layers\.\d+\Z" not in config.ignore
    assert should_ignore_layer(
        "vision_tower.multi_modal_projector.linear_3",
        ignore=config.ignore,
    )
    assert should_ignore_layer(
        "model.layers.2.ffn.gate.e_score_correction_bias",
        ignore=config.ignore,
    )
    assert not should_ignore_layer(
        "model.layers.2.ffn.gate.bias",
        ignore=config.ignore,
    )

    stacked = CompressedTensorsConfig(
        target_scheme_map={
            "model.layers.0.self_attn.q_proj": {"weights": "q"},
            r"re:^model\.layers\.\d+\.self_attn\.q_proj\Z": {"weights": "q"},
        },
        ignore=[],
        quant_format="pack-quantized",
    )
    stacked.apply_vllm_mapper(
        WeightsMapper(orig_to_new_stacked={".q_proj": (".qkv_proj", "q")})
    )
    assert "model.layers.0.self_attn.qkv_proj" in stacked.target_scheme_map
    assert r"re:^model\.layers\.\d+\.self_attn\.q_proj\Z" in stacked.target_scheme_map

    anchored = CompressedTensorsConfig(
        target_scheme_map={r"re:^layers\.\d+\.mlp\.gate\Z": {"weights": "g"}},
        ignore=["layers.1.mlp.gate"],
        quant_format="pack-quantized",
    )
    anchored.apply_vllm_mapper(WeightsMapper(orig_to_new_prefix={"": "model."}))
    assert r"re:^model\.layers\.\d+\.mlp\.gate\Z" in anchored.target_scheme_map
    assert anchored.ignore == ["model.layers.1.mlp.gate"]


def test_deepseek_v4_small_regex_matches_vllm_names():
    """Checkpoint regex from the 2-layer DeepSeek-V4 small model.

    The saved target uses the checkpoint name `w2`. vLLM's module is
    `model.layers.*.ffn.shared_experts.down_proj`. Leaving the `re:`
    target unchanged misses that module.
    """
    saved = r"re:^layers\.(?:0|1)\.ffn\.shared_experts\.w2\Z"
    runtime = "model.layers.0.ffn.shared_experts.down_proj"
    module = torch.nn.Linear(1, 1)
    assert find_matched_target(runtime, module, [saved]) is None

    config = CompressedTensorsConfig(
        target_scheme_map={saved: {"weights": "fp8"}},
        ignore=[],
        quant_format="pack-quantized",
    )
    config.apply_vllm_mapper(
        WeightsMapper(
            orig_to_new_prefix={"layers.": "model.layers."},
            orig_to_new_substr={".shared_experts.w2": ".shared_experts.down_proj"},
        )
    )
    rewritten = r"re:^model\.layers\.(?:0|1)\.ffn\.shared_experts\.down_proj\Z"
    assert rewritten in config.target_scheme_map
    assert find_matched_target(runtime, module, [rewritten]) == rewritten


# Test constants for activation quantization
_STATIC_SYM_INT8_ACT = QuantizationArgs(
    num_bits=8,
    type=QuantizationType.INT,
    strategy=QuantizationStrategy.TENSOR.value,
    symmetric=True,
    dynamic=False,
)

_STATIC_ASYM_INT8_ACT = QuantizationArgs(
    num_bits=8,
    type=QuantizationType.INT,
    strategy=QuantizationStrategy.TENSOR.value,
    symmetric=False,
    dynamic=False,
)

_DYNAMIC_INT8_ACT = QuantizationArgs(
    num_bits=8,
    type=QuantizationType.INT,
    strategy=QuantizationStrategy.TOKEN.value,
    symmetric=True,
    dynamic=True,
)


@pytest.mark.parametrize(
    "weight_bits,weight_strategy,input_act,output_act,format,expected_scheme",
    [
        # W8A8 int-quantized -> W8A8Int8 (regression test for #46389)
        pytest.param(
            8,
            QuantizationStrategy.CHANNEL.value,
            _STATIC_SYM_INT8_ACT,
            None,
            "int-quantized",
            CompressedTensorsW8A8Int8,
            id="w8a8_channel_static_sym",
        ),
        pytest.param(
            8,
            QuantizationStrategy.CHANNEL.value,
            _STATIC_ASYM_INT8_ACT,
            None,
            "int-quantized",
            CompressedTensorsW8A8Int8,
            id="w8a8_channel_static_asym",
        ),
        pytest.param(
            8,
            QuantizationStrategy.TENSOR.value,
            _STATIC_SYM_INT8_ACT,
            None,
            "int-quantized",
            CompressedTensorsW8A8Int8,
            id="w8a8_tensor_static",
        ),
        pytest.param(
            8,
            QuantizationStrategy.CHANNEL.value,
            _DYNAMIC_INT8_ACT,
            None,
            "int-quantized",
            CompressedTensorsW8A8Int8,
            id="w8a8_channel_dynamic",
        ),
        # W8A8O8 int-quantized -> WNA8O8Int (both input and output)
        pytest.param(
            8,
            QuantizationStrategy.CHANNEL.value,
            _STATIC_SYM_INT8_ACT,
            _STATIC_SYM_INT8_ACT,
            "int-quantized",
            CompressedTensorsWNA8O8Int,
            id="w8a8o8_channel",
        ),
        pytest.param(
            4,
            QuantizationStrategy.GROUP.value,
            _STATIC_SYM_INT8_ACT,
            _STATIC_SYM_INT8_ACT,
            "int-quantized",
            CompressedTensorsWNA8O8Int,
            id="w4a8o8_group",
        ),
        # Weight-only pack-quantized -> WNA16
        pytest.param(
            8,
            QuantizationStrategy.CHANNEL.value,
            None,
            None,
            "pack-quantized",
            CompressedTensorsWNA16,
            id="w8_pack",
        ),
        pytest.param(
            4,
            QuantizationStrategy.GROUP.value,
            None,
            None,
            "pack-quantized",
            CompressedTensorsWNA16,
            id="w4_pack",
        ),
        pytest.param(
            2,
            QuantizationStrategy.GROUP.value,
            None,
            None,
            "pack-quantized",
            CompressedTensorsWNA16,
            id="w2_pack",
        ),
        pytest.param(
            3,
            QuantizationStrategy.GROUP.value,
            None,
            None,
            "pack-quantized",
            CompressedTensorsWNA16,
            id="w3_pack",
        ),
        pytest.param(
            5,
            QuantizationStrategy.GROUP.value,
            None,
            None,
            "pack-quantized",
            CompressedTensorsWNA16,
            id="w5_pack",
        ),
        pytest.param(
            6,
            QuantizationStrategy.GROUP.value,
            None,
            None,
            "pack-quantized",
            CompressedTensorsWNA16,
            id="w6_pack",
        ),
        pytest.param(
            7,
            QuantizationStrategy.GROUP.value,
            None,
            None,
            "pack-quantized",
            CompressedTensorsWNA16,
            id="w7_pack",
        ),
    ],
)
def test_scheme_selection(
    weight_bits, weight_strategy, input_act, output_act, format, expected_scheme
):
    """Test that _get_scheme_from_parts selects the correct scheme.

    This parametrized test verifies scheme selection for various combinations
    of weight bits, quantization strategies, input/output activations, and
    compression formats.

    Key regression test: W8A8 int-quantized models with channel-wise weights
    should use W8A8Int8 (true int8 gemm), not WNA8O8Int (fake-quant).
    WNA8O8Int should only match when BOTH input and output activations are
    present.
    """
    weight_quant = QuantizationArgs(
        num_bits=weight_bits,
        type=QuantizationType.INT,
        strategy=weight_strategy,
        symmetric=True,
        dynamic=False,
        group_size=128 if weight_strategy == QuantizationStrategy.GROUP.value else None,
    )

    config = CompressedTensorsConfig(
        target_scheme_map={},
        ignore=[],
        quant_format=format,
    )

    scheme = config._get_scheme_from_parts(
        weight_quant=weight_quant,
        input_quant=input_act,
        output_quant=output_act,
        format=format,
    )

    assert isinstance(scheme, expected_scheme), (
        f"Expected {expected_scheme.__name__} for "
        f"W{weight_bits} {weight_strategy} + "
        f"input_act={input_act} + output_act={output_act} + "
        f"format={format}, got {type(scheme).__name__}"
    )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike()
    or not current_platform.has_device_capability(75),
    reason="MXFP8 requires Turing (sm_75+) or newer.",
)
def test_compressed_tensors_mxfp8_moe_setup(vllm_runner):
    """Verify MXFP8 scheme, dtypes, and generation for a MoE model."""
    model_path = "vllm/Qwen3-30B-A3B-MXFP8"
    with vllm_runner(
        model_path,
        enforce_eager=True,
        load_format="dummy",
        hf_overrides={"num_hidden_layers": 4},
    ) as llm:

        def check_model(model):
            from vllm.model_executor.layers.fused_moe import MoERunner
            from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_mxfp8 import (  # noqa: E501
                CompressedTensorsW8A8Mxfp8MoEMethod,
            )

            layer = model.model.layers[0]

            qkv = layer.self_attn.qkv_proj
            assert isinstance(qkv.quant_method, CompressedTensorsLinearMethod)
            assert isinstance(qkv.scheme, CompressedTensorsW8A8Mxfp8)

            experts = layer.mlp.experts
            assert isinstance(experts, MoERunner)
            assert isinstance(
                experts._quant_method, CompressedTensorsW8A8Mxfp8MoEMethod
            )

        llm.apply_model(check_model)
        output = llm.generate_greedy("Hello my name is", max_tokens=4)
        assert output


@pytest.mark.parametrize("num_bits", range(2, 9))
def test_humming_supports_compressed_tensors_wna16_quant_key(num_bits):
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingExpertsBase,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16 import (  # noqa: E501
        WNA16_SUPPORTED_TYPES_MAP,
    )

    weight_key = QuantKey(
        dtype=WNA16_SUPPORTED_TYPES_MAP[num_bits],
        scale=ScaleDesc(
            dtype=torch.float16,
            static=True,
            group_shape=GroupShape(row=1, col=128),
        ),
        symmetric=True,
    )

    assert HummingExpertsBase._supports_quant_scheme(weight_key, None)


def test_quant_key_str_supports_scalar_type_dtypes():
    quant_key = QuantKey(
        dtype=scalar_types.uint2b2,
        scale=ScaleDesc(
            dtype=torch.float16,
            static=True,
            group_shape=GroupShape(row=1, col=128),
        ),
        symmetric=True,
    )

    assert str(quant_key) == (
        "QuantKey(uint2b2,scale(f16,static,GroupShape(row=1, col=128)),symmetric)"
    )


@pytest.mark.skipif(not has_humming(), reason="MXFP6 requires humming")
def test_compressed_tensors_mxfp6(vllm_runner):
    model_path = "nm-testing/Qwen3-0.6B-MXFP6A8"
    with vllm_runner(model_path, enforce_eager=True) as llm:

        def check_model(model):
            layer = model.model.layers[0]
            for proj in (layer.self_attn.qkv_proj, layer.mlp.down_proj):
                assert isinstance(proj.scheme, CompressedTensorsW6A8Mxfp6)
                assert proj.scheme.kernel.config.activation_quant_key == kMxfp8Dynamic

        llm.apply_model(check_model)
        output = llm.generate_greedy("Hello my name is", max_tokens=4)
        assert output


@pytest.mark.skipif(
    not current_platform.is_cuda_alike()
    or not current_platform.has_device_capability(80),
    reason="MXFP4 requires ampere or newer",
)
def test_compressed_tensors_mxfp4(vllm_runner):
    model_path = "nm-testing/TinyLlama-1.1B-Chat-v1.0-MXFP4"
    with vllm_runner(model_path, enforce_eager=True) as llm:

        def check_model(model):
            layer = model.model.layers[0]

            qkv_proj = layer.self_attn.qkv_proj
            o_proj = layer.self_attn.o_proj
            gate_up_proj = layer.mlp.gate_up_proj
            down_proj = layer.mlp.down_proj

            for proj in (qkv_proj, o_proj, gate_up_proj, down_proj):
                assert isinstance(proj.quant_method, CompressedTensorsLinearMethod)
                assert isinstance(proj.scheme, CompressedTensorsW4A4Mxfp4)

                # Verify group size
                assert proj.scheme.group_size == 32

        llm.apply_model(check_model)
        output = llm.generate_greedy("Hello my name is", max_tokens=4)
        assert output


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA MXFP4")
def test_compressed_tensors_mxfp4_weight_only_moe_keeps_bf16(vllm_runner):
    """Loading a weight-only checkpoint must not introduce activation quantization."""
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    def activation_dtypes(model):
        actual = {}
        for layer in model.modules():
            if isinstance(layer, RoutedExperts):
                config = layer.quant_method.moe_quant_config
                assert config is not None
                actual[layer.layer_name] = config.quant_dtype
        return actual

    with vllm_runner(
        "nm-testing/Qwen3-30B-A3B-MXFP4A16",
        enforce_eager=True,
        max_model_len=128,
        max_num_seqs=1,
        gpu_memory_utilization=0.85,
        kernel_config={"linear_backend": "marlin"},
    ) as llm:
        for actual in llm.apply_model(activation_dtypes):
            assert actual and set(actual.values()) == {None}
        output = llm.generate_greedy("The capital of France is", max_tokens=4)
        assert output[0][0]


def _mxfp4_moe_layer(monkeypatch, input_activations):
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
    from vllm.model_executor.layers.quantization import mxfp4

    # Exercise scheme routing and allocation without selecting a GPU kernel.
    monkeypatch.setattr(
        mxfp4,
        "select_deepseek_v4_mxfp4_moe_backend",
        lambda moe: (Mxfp4MoeBackend.NONE, None),
    )
    weights = {
        "num_bits": 4,
        "type": "float",
        "strategy": "group",
        "group_size": 32,
        "symmetric": True,
        "dynamic": False,
    }
    quant_config = CompressedTensorsConfig.from_config(
        {
            "format": "mxfp4-pack-quantized",
            "config_groups": {
                "group_0": {
                    # Name targets only match if the layer's own checkpoint
                    # projection names are used for the lookup.
                    "targets": [r"re:.*experts\.\d+\.w\d+$"],
                    "weights": weights,
                    "input_activations": input_activations,
                }
            },
        }
    )
    return _make_routed_experts(quant_config)


def _make_routed_experts(quant_config, names=("w1", "w2", "w3"), *, cls=None, **kwargs):
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    moe = make_dummy_moe_config(num_experts=2, hidden_dim=64, intermediate_size=32)
    return (cls or RoutedExperts)(
        "model.layers.0.ffn.experts",
        torch.bfloat16,
        moe,
        quant_config,
        expert_map_manager=ExpertMapManager(
            max_num_batched_tokens=32,
            top_k=moe.experts_per_token,
            global_num_experts=moe.num_experts,
            num_redundant_experts=0,
            num_expert_group=None,
            moe_parallel_config=moe.moe_parallel_config,
            placement_strategy="linear",
            enable_eplb=False,
        ),
        ckpt_gate_proj_name=names[0],
        ckpt_down_proj_name=names[1],
        ckpt_up_proj_name=names[2],
        **kwargs,
    )


@pytest.mark.parametrize(
    "projection", ["0.w2", "1.w2", "1.w13", "w2", "w13", r"re:.*\.1\.w3$"]
)
def test_fused_layer_moe_override_with_class_default(projection, default_vllm_config):
    from vllm.model_executor.layers.quantization.online.requantization import (
        skip_checkpoint_backend_selection,
    )

    target = (
        projection
        if projection.startswith("re:")
        else f"model.layers.0.ffn.experts.{projection}"
    )
    weights = {"type": "int", "num_bits": 4, "group_size": 32}
    config = CompressedTensorsConfig.from_config(
        {
            "format": "pack-quantized",
            "config_groups": {
                "default": {"targets": ["Linear"], "weights": weights},
                "override": {
                    "targets": [target],
                    "weights": {**weights, "num_bits": 8},
                },
            },
        }
    )
    if projection in {"0.w2", "1.w2"} or projection.startswith("re:"):
        with pytest.raises(ValueError, match="All MoE projections"):
            _make_routed_experts(config)
        return

    # A rule for a fused alias cannot invalidate a split checkpoint.
    with skip_checkpoint_backend_selection():
        layer = _make_routed_experts(config)
    split = torch.ones(32, 8, dtype=torch.int32)
    assert list(layer.load_weights([("1.w3.weight_packed", split)])) == [
        "w13_weight_packed"
    ]
    torch.testing.assert_close(layer.w13_weight_packed[1, 32:], split)

    # The same rule must be enforced if the file actually uses the alias.
    param = layer.w2_weight_packed if projection == "w2" else layer.w13_weight_packed
    param.data.fill_(7)
    shape = {"1.w13": (64, 16), "w2": (2, 64, 8), "w13": (2, 64, 16)}[projection]
    with pytest.raises(ValueError, match="Incompatible quantization scheme"):
        list(
            layer.load_weights(
                [(f"{projection}.weight_packed", torch.zeros(shape, dtype=torch.int32))]
            )
        )
    assert torch.all(param == 7)


@pytest.mark.parametrize(
    "target,ignore",
    [
        (r"re:.*\.w\d+$", [r"re:.*\.w3$"]),
        (r"re:.*\.w[123]$", [r"re:.*\.w3$"]),
        (r"re:.*\.experts\.0\.w[123]$", []),
        (r"re:.*\.experts\.1\.w[123]$", []),
    ],
)
def test_fused_layer_moe_rejects_partial_quantization(target, ignore):
    config = CompressedTensorsConfig.from_config(
        {
            "format": "int-quantized",
            "config_groups": {"int8": _w8a8_group(target)},
            "ignore": ignore,
        }
    )
    with pytest.raises(ValueError, match="quantization scheme"):
        _make_routed_experts(config)


def test_fused_layer_moe_alias_cannot_hide_a_projection_override():
    override = _w8a8_group(r"re:.*\.w3$")
    override["weights"]["num_bits"] = 4
    config = CompressedTensorsConfig.from_config(
        {
            "format": "int-quantized",
            "config_groups": {"up": override, "all": _w8a8_group(r"re:.*\.w\d+$")},
        }
    )
    with pytest.raises(ValueError, match="quantization scheme"):
        _make_routed_experts(config)


def test_fused_layer_moe_exclusion_only_applies_to_matching_shards():
    config = CompressedTensorsConfig.from_config(
        {
            "format": "int-quantized",
            "config_groups": {"int8": _w8a8_group("Linear")},
            "ignore": [r"re:.*up_proj$", r"re:.*down_proj$"],
        }
    )
    with pytest.raises(ValueError, match="quantization scheme"):
        _make_routed_experts(config, ("gate_proj", "down_proj", "up_proj"))


@pytest.mark.parametrize("ignore", [[], [r"re:^lm_head$"]])
def test_fused_layer_moe_container_exclusion_preserves_child_rules(
    default_vllm_config, ignore
):
    from vllm.model_executor.layers.quantization.online.requantization import (
        skip_checkpoint_backend_selection,
    )

    config = CompressedTensorsConfig.from_config(
        {
            "format": "int-quantized",
            "config_groups": {"all": _w8a8_group("Linear")},
            "ignore": ["model.layers.0.ffn.experts", *ignore],
        }
    )
    with skip_checkpoint_backend_selection():
        layer = _make_routed_experts(config)
    assert layer.w13_weight.dtype == torch.int8
    assert set(config.target_scheme_map) == {"Linear"}


@pytest.mark.parametrize(
    "projection", ["1.w3.weight", "1.w13.weight", "w13.weight", "w13"]
)
def test_fused_layer_moe_checks_actual_projection_before_copy(
    default_vllm_config, projection
):
    from vllm.model_executor.layers.quantization.online.requantization import (
        skip_checkpoint_backend_selection,
    )

    if projection == "1.w3.weight":
        default = _w8a8_group("Linear")
        default["targets"].append("model.layers.0.ffn.experts.w13")
        override = _w8a8_group(r"re:.*\.w3$")
    else:
        default = _w8a8_group(r"re:.*\.w[123]$")
        override = _w8a8_group(r"re:.*\.w13$")
    override["weights"]["num_bits"] = 4
    config = CompressedTensorsConfig.from_config(
        {
            "format": "int-quantized",
            "config_groups": {"default": default, "override": override},
        }
    )
    with skip_checkpoint_backend_selection():
        layer = _make_routed_experts(config)

    layer.w13_weight.data.fill_(7)
    shape = {
        "1.w3.weight": (32, 64),
        "1.w13.weight": (64, 64),
    }.get(projection, (2, 64, 64))
    with pytest.raises(ValueError, match="Incompatible quantization scheme"):
        list(layer.load_weights([(projection, torch.zeros(shape, dtype=torch.int8))]))
    assert torch.all(layer.w13_weight == 7)

    if projection == "1.w3.weight":
        # Hand-written model loaders have already replaced the source name.
        for source in ({}, {"checkpoint_name": "experts.1.w3."}):
            with pytest.raises(ValueError, match=r"quantization scheme.*1\.w3"):
                layer.w13_weight.weight_loader(
                    layer.w13_weight,
                    torch.zeros(shape, dtype=torch.int8),
                    "model.layers.0.ffn.experts.routed_experts.w13_weight",
                    shard_id="w3",
                    expert_id=1,
                    return_success=True,
                    **source,
                )
            assert torch.all(layer.w13_weight == 7)

        # The stacked form has its own target and must not inherit the
        # conflict attached to a split w3.
        stacked = torch.ones_like(layer.w13_weight)
        list(layer.load_weights([("w13.weight", stacked)]))
        torch.testing.assert_close(layer.w13_weight, stacked)


@pytest.mark.parametrize("reverse", [False, True])
def test_fused_layer_moe_prefused_checkpoint(default_vllm_config, reverse):
    from vllm.model_executor.layers.quantization.online.requantization import (
        skip_checkpoint_backend_selection,
    )

    # The up pattern matches gate_up_proj in this checkpoint. There is no
    # individual gate_proj to match in the file.
    groups = {
        "up": _w8a8_group("re:.*up_proj$"),
        "down": _w8a8_group("re:.*down_proj$"),
    }
    if reverse:
        groups = dict(reversed(groups.items()))
    config = CompressedTensorsConfig.from_config(
        {"format": "int-quantized", "config_groups": groups}
    )
    with skip_checkpoint_backend_selection():
        layer = _make_routed_experts(config, ("gate_proj", "down_proj", "up_proj"))
    fused = torch.arange(64 * 64).view(64, 64).to(torch.int8)
    down = torch.full((64, 32), 3, dtype=torch.int8)
    weights = [("1.gate_up_proj.weight", fused), ("1.down_proj.weight", down)]
    list(layer.load_weights(reversed(weights) if reverse else weights))
    torch.testing.assert_close(layer.w13_weight[1], fused)
    torch.testing.assert_close(layer.w2_weight[1], down)


@pytest.mark.parametrize("ignored", [False, True])
def test_fused_layer_moe_loads_consistent_experts(ignored, default_vllm_config):
    from vllm.model_executor.layers.quantization.online.requantization import (
        skip_checkpoint_backend_selection,
    )

    target = r"re:.*\.w\d+$"
    config = CompressedTensorsConfig.from_config(
        {
            "format": "int-quantized",
            "config_groups": {"int8": _w8a8_group(target)},
            "ignore": [target] if ignored else [],
        }
    )
    with skip_checkpoint_backend_selection():
        layer = _make_routed_experts(config)

    dtype = torch.bfloat16 if ignored else torch.int8
    up = torch.full((32, 64), 0.5 if ignored else 7, dtype=dtype)
    assert list(layer.load_weights([("1.w3.weight", up)])) == ["w13_weight"]
    torch.testing.assert_close(layer.w13_weight[1, 32:], up, atol=0, rtol=0)


@pytest.mark.parametrize("target", ["Linear", r"re:.*\.w\d+$"])
def test_fused_layer_moe_exact_exclusions(target, default_vllm_config):
    from vllm.model_executor.layers.quantization.online.requantization import (
        skip_checkpoint_backend_selection,
    )

    # All original projections are ignored. A broad match for an unused
    # stacked name must not turn the split experts into quantized layers.
    config = CompressedTensorsConfig.from_config(
        {
            "format": "int-quantized",
            "config_groups": {"int8": _w8a8_group(target)},
            "ignore": [
                f"model.layers.0.ffn.experts.{i}.{proj}"
                for i in range(2)
                for proj in ("w1", "w2", "w3")
            ],
        }
    )
    with skip_checkpoint_backend_selection():
        layer = _make_routed_experts(config)
    assert layer.w13_weight.dtype == torch.bfloat16
    if target == "Linear":
        # Repacking the original float weights preserves their dtype.
        packed = torch.full((2, 64, 64), 0.5, dtype=torch.bfloat16)
        list(layer.load_weights([("w13.weight", packed)]))
        torch.testing.assert_close(layer.w13_weight, packed)


@pytest.mark.parametrize("projection", ["1.w3", "1.w13", "w13", "w2"])
def test_fused_layer_moe_rejects_incompatible_storage_before_copy(
    tmp_path, default_vllm_config, projection
):
    from safetensors.torch import load_file, save_file

    from vllm.model_executor.layers.quantization.online.requantization import (
        skip_checkpoint_backend_selection,
    )

    # The regex covers split w1/w3 names, but the file can contain a single w13.
    group = _w8a8_group(r"re:.*\.w[123]$")
    group["targets"].append("model.layers.0.ffn.experts.0.w13")
    config = CompressedTensorsConfig.from_config(
        {"format": "int-quantized", "config_groups": {"experts": group}}
    )
    with skip_checkpoint_backend_selection():
        layer = _make_routed_experts(config)

    shape = {
        "1.w3": (32, 64),
        "1.w13": (64, 64),
        "w13": (2, 64, 64),
        "w2": (2, 64, 32),
    }[projection]
    file = tmp_path / "model.safetensors"
    save_file(
        {f"{projection}.weight": torch.full(shape, 0.5, dtype=torch.bfloat16)}, file
    )
    param = layer.w2_weight if projection == "w2" else layer.w13_weight
    param.data.fill_(7)
    with pytest.raises(ValueError, match="bfloat16.*int8"):
        list(layer.load_weights(load_file(file).items()))
    assert torch.all(param == 7)


@pytest.mark.parametrize("fused", [True, False])
def test_fused_layer_qkv_matches_stored_projections(tmp_path, fused):
    from safetensors.torch import save_file

    # The suffix matches both qkv_proj and v_proj. Only one of them exists.
    config = _make_ct_config()
    config.ignore = [r"re:.*v_proj$"]
    parts = ["q_proj", "k_proj", "v_proj"]
    config.packed_modules_mapping = {"qkv_proj": parts}
    saved = ["qkv_proj"] if fused else parts
    save_file(
        {f"attn.{p}.weight": torch.ones(8, 8) for p in saved},
        tmp_path / "model.safetensors",
    )
    config.maybe_update_config(str(tmp_path))
    layer = torch.nn.Linear(8, 8)
    if fused:
        assert config.get_scheme_dict(layer, "attn.qkv_proj") is None
    else:
        with pytest.raises(ValueError, match="different quantization schemes"):
            config.get_scheme_dict(layer, "attn.qkv_proj")


@pytest.mark.parametrize("fused_weight", [True, False])
def test_fused_layer_scales_can_use_a_different_layout(
    tmp_path, default_vllm_config, fused_weight
):
    from safetensors.torch import load_file, save_file

    from vllm.model_executor.layers.linear import MergedColumnParallelLinear
    from vllm.model_executor.layers.quantization.online.requantization import (
        skip_checkpoint_backend_selection,
    )

    fused = "mlp.gate_up_proj"
    parts = ["mlp.gate_proj", "mlp.up_proj"]
    # The override only matches a scale. It cannot change the weight scheme.
    override = _w8a8_group(parts[1] if fused_weight else fused)
    override["weights"]["num_bits"] = 4
    config = CompressedTensorsConfig.from_config(
        {
            "format": "int-quantized",
            "config_groups": {"default": _w8a8_group("Linear"), "other": override},
        }
    )
    config.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    weight = torch.full((64, 64), 12, dtype=torch.int8)
    scale = torch.arange(1, 65, dtype=torch.float32).view(64, 1)
    tensors = {}
    for key, value in (("weight", weight), ("weight_scale", scale)):
        if (key == "weight") == fused_weight:
            tensors[f"{fused}.{key}"] = value
        else:
            for name, chunk in zip(parts, value.chunk(2)):
                tensors[f"{name}.{key}"] = chunk
    path = tmp_path / "model.safetensors"
    save_file(tensors, path)
    config.maybe_update_config(str(tmp_path))
    with (
        override_parallel_groups(SingleRankGroup()),
        skip_checkpoint_backend_selection(),
    ):
        layer = MergedColumnParallelLinear(
            64, [32, 32], bias=False, quant_config=config, prefix=fused
        )
    for name, tensor in load_file(path).items():
        prefix, _, field = name.rpartition(".")
        param = getattr(layer, field)
        shard = None if prefix == fused else parts.index(prefix)
        param.weight_loader(param, tensor, shard)
    torch.testing.assert_close(layer.weight, weight)
    torch.testing.assert_close(layer.weight_scale, scale)


def test_fused_layer_reload_releases_quantized_layer(default_vllm_config):
    import gc
    import weakref

    from vllm.model_executor.layers.linear import MergedColumnParallelLinear
    from vllm.model_executor.layers.quantization.online.requantization import (
        skip_checkpoint_backend_selection,
    )
    from vllm.model_executor.model_loader.reload import record_metadata_for_reloading

    config = CompressedTensorsConfig.from_config(
        {"format": "int-quantized", "config_groups": {"all": _w8a8_group("Linear")}}
    )
    with (
        override_parallel_groups(SingleRankGroup()),
        skip_checkpoint_backend_selection(),
    ):
        layer = MergedColumnParallelLinear(
            64, [32, 32], bias=False, quant_config=config, prefix="mlp.gate_up_proj"
        )
    record_metadata_for_reloading(layer)
    ref = weakref.ref(layer)
    del layer
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize("stacked", [False, True])
def test_fused_layer_moe_index_excludes_unused_alias(
    tmp_path, default_vllm_config, stacked
):
    import json

    from vllm.model_executor.layers.quantization.online.requantization import (
        skip_checkpoint_backend_selection,
    )

    prefix = "model.layers.0.ffn.experts"
    config = CompressedTensorsConfig.from_config(
        {
            "format": "int-quantized",
            "config_groups": {"all": _w8a8_group("Linear")},
            "ignore": [f"{prefix}.1.w3"],
        }
    )
    # Per-expert scales can accompany a single stacked weight tensor.
    paths = (
        ["w13", "w2"]
        if stacked
        else [f"{i}.{p}" for i in range(2) for p in ("w13", "w2")]
    )
    keys = [f"{prefix}.{p}.weight" for p in paths] + [f"{prefix}.1.w3.weight_scale"]
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(keys, "shard.safetensors")})
    )
    config.maybe_update_config(str(tmp_path))
    with skip_checkpoint_backend_selection():
        layer = _make_routed_experts(config)
    weights = torch.full((2, 64, 64), 6, dtype=torch.int8)
    inputs = (
        [("w13.weight", weights)]
        if stacked
        else [(f"{i}.w13.weight", w) for i, w in enumerate(weights)]
    )
    list(layer.load_weights(inputs))
    torch.testing.assert_close(layer.w13_weight, weights)


def test_fused_layer_moe_substituted_before_registration(default_vllm_config):
    from vllm.model_executor.layers.fused_moe.expert_substitution import (
        ConstantExpertSubstitution,
        SubstitutedRoutedExperts,
    )

    config = CompressedTensorsConfig.from_config(
        {"format": "fakequant", "config_groups": {}, "ignore": ["re:^lm_head$"]}
    )
    layer = _make_routed_experts(
        config,
        cls=SubstitutedRoutedExperts,
        expert_substitution=ConstantExpertSubstitution(0, 3, 2, 64, torch.bfloat16),
    )
    src = torch.ones(32, 64, dtype=torch.bfloat16)
    assert list(layer.load_weights([("1.w3.weight", src)])) == ["w13_weight"]
    torch.testing.assert_close(layer.w13_weight[1, 32:], src)


@pytest.mark.parametrize("gate,down", [("gate_up_proj", "down_proj"), ("w13", "w2")])
@pytest.mark.parametrize("stacked", [True, False])
def test_fused_layer_moe_transformers_source_names(
    default_vllm_config, gate, down, stacked
):
    from vllm.model_executor.layers.quantization.online.requantization import (
        skip_checkpoint_backend_selection,
    )
    from vllm.model_executor.models.transformers.moe import TransformersRoutedExperts

    paths = [""] if stacked else ["0.", "1."]
    config = CompressedTensorsConfig.from_config(
        {
            "format": "int-quantized",
            "config_groups": {
                f"{path}{p}": _w8a8_group(f"model.layers.0.ffn.experts.{path}{p}")
                for path in paths
                for p in (gate, down)
            },
        }
    )
    with skip_checkpoint_backend_selection():
        layer = _make_routed_experts(
            config, ("gate_proj", "down_proj", "up_proj"), cls=TransformersRoutedExperts
        )
    src = torch.arange(2 * 64 * 64).reshape(2, 64, 64).to(torch.int8)
    inputs = [
        (f"{path}{gate}.weight", src if stacked else src[i])
        for i, path in enumerate(paths)
    ]
    list(layer.load_weights(inputs))
    torch.testing.assert_close(layer.w13_weight, src)


@pytest.mark.parametrize("conflict", [True, False])
def test_fused_layer_llama4_stacked_source(tmp_path, conflict):
    from transformers import Llama4TextConfig

    from vllm.model_executor.layers.quantization.online.requantization import (
        skip_checkpoint_backend_selection,
    )
    from vllm.model_executor.models.llama4 import Llama4ForCausalLM

    hf = Llama4TextConfig(
        vocab_size=256,
        hidden_size=128,
        head_dim=32,
        intermediate_size=128,
        intermediate_size_mlp=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=1,
        num_local_experts=2,
        num_experts_per_tok=1,
        max_position_embeddings=256,
        attention_chunk_size=128,
        architectures=["Llama4ForCausalLM"],
    )
    hf.save_pretrained(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            skip_tokenizer_init=True,
            max_model_len=128,
        )
    )
    prefix = "model.layers.0.feed_forward.experts"
    default = _w8a8_group(r"re:.*\.experts\..*")
    default["targets"].append(f"{prefix}.0.gate_proj")
    # Both rules share int8 storage. Only the stacked name is in the stream.
    override = _w8a8_group(
        f"{prefix}.gate_up_proj" if conflict else f"{prefix}.0.up_proj"
    )
    override["weights"]["num_bits"] = 4
    config.quant_config = CompressedTensorsConfig.from_config(
        {
            "format": "int-quantized",
            "config_groups": {"default": default, "other": override},
        }
    )
    with (
        override_parallel_groups(SingleRankGroup()),
        set_current_vllm_config(config),
        skip_checkpoint_backend_selection(),
    ):
        model = Llama4ForCausalLM(vllm_config=config)
        layer = model.model.layers[0].feed_forward.experts.routed_experts
        layer.w13_weight.data.fill_(7)
        weight = torch.full((2, 128, 256), 12, dtype=torch.int8)
        inputs = [(f"{prefix}.gate_up_proj", weight)]
        if conflict:
            with pytest.raises(ValueError, match="quantization scheme.*gate_up_proj"):
                model.load_weights(inputs)
            assert torch.all(layer.w13_weight == 7)
        else:
            model.load_weights(inputs)
            torch.testing.assert_close(layer.w13_weight, weight.transpose(1, 2))


def test_mxfp4_moe_with_fp8_inputs_shares_native_mxfp4_method(monkeypatch):
    """MXFP4 weights with dynamic FP8 inputs load compressed-tensors names but
    otherwise behave as the native MXFP4 method, so its backends, padding and
    monolithic support are not reimplemented."""
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod

    layer = _mxfp4_moe_layer(
        monkeypatch,
        {
            "num_bits": 8,
            "type": "float",
            "strategy": "group",
            "group_size": 128,
            "symmetric": True,
            "dynamic": True,
        },
    )

    assert isinstance(layer.quant_method, Mxfp4MoEMethod)
    assert not layer.quant_method.supports_pre_processed_weights
    # The checkpoint's FP8 activations reach backends such as Humming that
    # would otherwise default to BF16 activations.
    assert layer.quant_method.activation_key == kFp8Dynamic128Sym
    assert {"w13_weight_packed", "w2_weight_packed"} <= dict(
        layer.named_parameters()
    ).keys()
    w13 = layer.w13_weight_packed

    layer.quant_method.process_weights_after_loading(layer)

    assert layer.w13_weight is w13
    assert layer.w13_weight_packed is w13


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="FP8 x MXFP4 linear kernels need CUDA"
)
def test_mxfp4_linear_with_fp8_inputs_requests_fp8_activations():
    """Dense MXFP4 layers with dynamic FP8 inputs (e.g. GLM-5.3 dense MLPs)
    must not be routed as W4A4."""
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsW4A8Mxfp4,
    )

    weights = QuantizationArgs(
        num_bits=4, type="float", strategy="group", group_size=32, symmetric=True
    )
    inputs = QuantizationArgs(
        num_bits=8,
        type="float",
        strategy="group",
        group_size=128,
        symmetric=True,
        dynamic=True,
    )
    config = CompressedTensorsConfig.from_config(
        {"format": "mxfp4-pack-quantized", "config_groups": {}}
    )
    with set_current_vllm_config(VllmConfig()):
        scheme = config._get_scheme_from_parts(weights, inputs)

    assert isinstance(scheme, CompressedTensorsW4A8Mxfp4)
    assert scheme.kernel.config.activation_quant_key == kFp8Dynamic128Sym


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm MXFP4 kernels")
def test_mxfp4_a16_linear_activations_on_rocm():
    """Weight-only MXFP4 layers keep 16-bit activations unless the GPU computes
    MXFP4 natively, where they keep the W4A4 kernel."""
    weights = QuantizationArgs(
        num_bits=4, type="float", strategy="group", group_size=32, symmetric=True
    )
    config = CompressedTensorsConfig.from_config(
        {"format": "mxfp4-pack-quantized", "config_groups": {}}
    )
    with set_current_vllm_config(VllmConfig()):
        scheme = config._get_scheme_from_parts(weights, None)

    assert isinstance(scheme, CompressedTensorsW4A4Mxfp4)
    expected = kMxfp4Dynamic if current_platform.supports_mx() else None
    assert scheme.kernel.config.activation_quant_key == expected


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA-only kernels")
@pytest.mark.usefixtures("default_vllm_config")
def test_mxfp4_a16_moe_uses_flashinfer_trtllm_with_swiglu_clamp(monkeypatch):
    """Weight-only MXFP4 MoE on SM100 keeps BF16 activations on FlashInfer
    TRTLLM instead of CUTLASS W4A4, and TRTLLM gets the SwiGLU clamp, which it
    reads only from the quant config."""
    from vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe import (
        TrtLlmMxfp4ExpertsBase,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
    from vllm.model_executor.layers.quantization.mxfp4 import PackedMxfp4MoEMethod

    monkeypatch.setattr(
        TrtLlmMxfp4ExpertsBase, "_supports_current_device", lambda: True
    )
    layer = _mxfp4_moe_layer(monkeypatch, input_activations=None)
    layer.swiglu_limit = 10.0

    method = layer.quant_method
    assert isinstance(method, PackedMxfp4MoEMethod)
    assert method.activation_key is None
    assert method.mxfp4_backend == Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_BF16
    quant_config = method.get_fused_moe_quant_config(layer)
    assert quant_config is not None
    assert quant_config.gemm1_clamp_limit == 10.0


def test_mxfp4_moe_with_mxfp4_inputs_keeps_w4a4_method(
    monkeypatch, default_vllm_config
):
    """Only FP8 inputs take the shared path; W4A4 keeps its own kernels."""
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_mxfp4 import (  # noqa: E501
        CompressedTensorsW4A4Mxfp4MoEMethod,
    )

    layer = _mxfp4_moe_layer(
        monkeypatch,
        {
            "num_bits": 4,
            "type": "float",
            "strategy": "group",
            "group_size": 32,
            "symmetric": True,
            "dynamic": True,
        },
    )

    assert isinstance(layer.quant_method, CompressedTensorsW4A4Mxfp4MoEMethod)
