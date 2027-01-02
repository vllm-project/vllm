# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests whether FP8 computation is enabled correctly.

Run `pytest tests/quantization/test_fp8.py --forked`.
"""

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.config_utils import create_test_model_config
from tests.quantization.utils import (
    is_quant_method_supported,
    load_model_without_vllm_runner,
)
from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm import _custom_ops as ops
from vllm.config import set_current_vllm_config
from vllm.config.cache import CacheConfig
from vllm.config.kernel import KernelConfig
from vllm.config.model import ModelConfig
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import (
    set_default_quant_scales,
)
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.fp8 import (
    Fp8Config,
    Fp8LinearMethod,
    Fp8MoEMethod,
)
from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod
from vllm.model_executor.layers.quantization.utils import flashinfer_utils
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
    prepare_fp8_moe_layer_for_fi,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    process_fp8_input_tensor_strategy_moe,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.mistral3 import Mistral3ForConditionalGeneration
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

DEVICE_TYPE = current_platform.device_type

MODELS = [
    "neuralmagic/Meta-Llama-3-8B-Instruct-FP8-KV",
    # The checkpoint below was removed from the HF.
    # TODO: add a small replacement checkpoint.
    pytest.param(
        "nm-testing/Qwen2-0.5B-Instruct-FP8-SkipQKV",
        marks=pytest.mark.skip(reason="Checkpoint removed from HF."),
    ),
]


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Humming requires CUDA.")
@pytest.mark.parametrize("block_quant", [False, True])
def test_humming_fp8_matches_checkpoint_forward(
    tmp_path, dist_init, workspace_init, block_quant
):
    """FP8 preprocessing must keep weights consistent with gate/up scales."""
    from transformers import LlamaConfig

    from vllm.config import VllmConfig
    from vllm.model_executor.layers.quantization.utils.humming import (
        convert_to_humming_moe_kernel_format,
    )

    LlamaConfig(
        hidden_size=256,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        architectures=["LlamaForCausalLM"],
    ).save_pretrained(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path), dtype="bfloat16", skip_tokenizer_init=True
        ),
        kernel_config=KernelConfig(moe_backend="humming"),
    )
    quant_config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic" if block_quant else "static",
        weight_block_size=[128, 128] if block_quant else None,
    )
    with set_current_vllm_config(config), torch.device(DEVICE_TYPE):

        def create(prefix):
            return FusedMoEFactory(
                num_experts=2,
                top_k=1,
                hidden_size=256,
                intermediate_size=256,
                params_dtype=torch.bfloat16,
                quant_config=quant_config,
                prefix=prefix,
            ).routed_experts

        layer = create("humming.oracle")
        reference = create("humming.checkpoint")
        for parameter in layer.parameters():
            parameter.data.fill_(1.0)
        scale_name = "weight_scale_inv" if block_quant else "weight_scale"
        scale = getattr(layer, f"w13_{scale_name}")
        scale.data.copy_(
            0.125 * 2 ** (torch.arange(scale.numel()).reshape(scale.shape) % 4)
        )
        reference.load_state_dict(layer.state_dict())
        if block_quant:
            schema: dict[str, Any] = {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
            }
        else:
            schema = {
                "quant_method": "compressed-tensors",
                "format": "float-quantized",
                "type": "float",
                "num_bits": 8,
                "symmetric": True,
                "strategy": "tensor",
            }
        convert_to_humming_moe_kernel_format(reference, quant_config=schema)
        reference.quant_method._init_moe_kernel(reference)
        layer.quant_method.process_weights_after_loading(layer)
        if block_quant:
            assert layer.w13_weight_scale_inv is layer.w13_weight_scale
            assert layer.w2_weight_scale_inv is layer.w2_weight_scale

        inputs = torch.full((8, 256), 0.01, dtype=torch.bfloat16)
        topk_weights = torch.ones((8, 1), dtype=torch.float32)
        topk_ids = torch.arange(8, dtype=torch.int32).remainder(2).view(8, 1)
        with set_forward_context(None, config, num_tokens=8):
            actual = layer.forward_modular(inputs, topk_weights, topk_ids)
            expected = reference.forward_modular(inputs, topk_weights, topk_ids)
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="DSV4.1 requires CUDA or ROCm"
)
@pytest.mark.parametrize("tp_rank", [0, 1])
@pytest.mark.parametrize("scale_dtype", [torch.uint8, torch.float8_e8m0fnu])
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_deepseek_v41_mxfp8_scale_loading(
    default_vllm_config, monkeypatch, tp_rank, scale_dtype
):
    """Expand linear scales before TP slicing, including padded shared experts."""
    from vllm.model_executor.layers import linear as linear_module
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        MergedColumnParallelLinear,
        RowParallelLinear,
    )
    from vllm.models.deepseek_v41 import quant_config as quant_module
    from vllm.models.deepseek_v41.nvidia import model as model_module

    default_vllm_config.model_config = create_test_model_config(dtype=torch.bfloat16)
    quant_config = quant_module.DeepseekV4FP8Config(
        is_checkpoint_fp8_serialized=True, weight_block_size=[32, 32]
    )
    quant_config._resolved_expert_dtype = "fp4"
    for module in (model_module, linear_module):
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(
        linear_module, "get_tensor_model_parallel_rank", lambda: tp_rank
    )
    block = torch.nn.Module()
    block.attn = torch.nn.Module()
    block.attn.wq_b = ColumnParallelLinear(
        128, 128, quant_config=quant_config, bias=False
    )
    block.attn.fused_wqa_wkv = MergedColumnParallelLinear(
        128, [128, 64], quant_config=quant_config, bias=False
    )
    block.ffn = torch.nn.Module()
    block.ffn.shared_experts = torch.nn.Module()
    block.ffn.shared_experts.gate_up_proj = MergedColumnParallelLinear(
        128, [128, 128], quant_config=quant_config, bias=False
    )
    block.ffn.shared_experts.down_proj = RowParallelLinear(
        128, 128, quant_config=quant_config, bias=False
    )
    block.ffn.experts = torch.nn.Module()
    block.ffn.experts.register_parameter(
        "weight_scale", torch.nn.Parameter(torch.empty(3, 4, dtype=torch.uint8), False)
    )
    block.engram = torch.nn.Module()
    block.engram.register_parameter(
        "weight_scale_inv",
        torch.nn.Parameter(torch.empty(3, 4, dtype=scale_dtype), False),
    )

    def load_expert_scale(param, weight, *args, **kwargs):
        param.data.copy_(weight)
        return True

    block.ffn.experts.weight_scale.weight_loader = load_expert_scale
    model = model_module.DeepseekV4Model.__new__(model_module.DeepseekV4Model)
    torch.nn.Module.__init__(model)
    model.layers = torch.nn.ModuleList([block])
    model.config = SimpleNamespace(num_attention_heads=2)
    model.quant_config = quant_config
    model.use_sequence_parallel = False
    monkeypatch.setattr(
        model,
        "get_expert_mapping",
        lambda: [("experts.weight_scale", "experts.0.w1.weight_scale", 0, "w1")],
    )

    checkpoints = [
        ("attn.wq_b", "attn.wq_b", 128, 128, 0, None),
        ("attn.wq_a", "attn.fused_wqa_wkv", 128, 128, 0, slice(0, 64)),
        ("attn.wkv", "attn.fused_wqa_wkv", 64, 128, 0, slice(64, 96)),
        (
            "ffn.shared_experts.w1",
            "ffn.shared_experts.gate_up_proj",
            96,
            128,
            0,
            slice(0, 64),
        ),
        (
            "ffn.shared_experts.w3",
            "ffn.shared_experts.gate_up_proj",
            96,
            128,
            0,
            slice(64, 128),
        ),
        (
            "ffn.shared_experts.down_proj",
            "ffn.shared_experts.down_proj",
            128,
            96,
            1,
            None,
        ),
    ]
    weights = []
    expected = []
    for source, target, n, k, axis, shard in checkpoints:
        weight = torch.randint(-4, 5, (n, k)).to(torch.float8_e4m3fn)
        scale_bytes = torch.randint(124, 131, (n // 32, k // 32), dtype=torch.uint8)
        weights.extend(
            [
                (f"layers.0.{source}.weight", weight),
                (f"layers.0.{source}.scale", scale_bytes.view(scale_dtype)),
            ]
        )
        dequant = (
            weight.float().reshape(n // 32, 32, k // 32, 32)
            * torch.exp2(scale_bytes.float() - 127)[:, None, :, None]
        ).reshape(n, k)
        if "shared_experts" in source:
            padded = torch.zeros(128, 128)
            padded[:n, :k] = dequant
            dequant = padded
        expected.append((target, shard, dequant.chunk(2, dim=axis)[tp_rank]))

    expert_scale = torch.full((3, 4), 125, dtype=torch.uint8)
    weights.append(
        ("layers.0.ffn.experts.0.w1.weight_scale", expert_scale.view(scale_dtype))
    )
    weights.append(("layers.0.engram.weight_scale_inv", expert_scale.view(scale_dtype)))
    mapper = model_module._make_deepseek_v4_weights_mapper("fp4", "weight_scale")
    loaded = model.load_weights(
        (name.removeprefix("model."), weight) for name, weight in mapper.apply(weights)
    )
    assert "layers.0.ffn.experts.weight_scale" in loaded
    assert torch.equal(block.ffn.experts.weight_scale, expert_scale)
    assert torch.equal(block.engram.weight_scale_inv.view(torch.uint8), expert_scale)
    for target, shard, reference in expected:
        linear = block.get_submodule(target)
        assert isinstance(linear.quant_method, ModelOptLinearMethod)
        assert f"layers.0.{target}.weight_scale" in loaded
        weight = linear.weight if shard is None else linear.weight[shard]
        scale = linear.weight_scale if shard is None else linear.weight_scale[shard]
        actual = (
            weight.float().unflatten(-1, (-1, 32))
            * torch.exp2(scale.float() - 127).unsqueeze(-1)
        ).flatten(-2)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="DSV4.1 requires CUDA or ROCm"
)
@pytest.mark.parametrize(
    "weight_block_size,expert_dtype,scale_name",
    [
        ([32, 32], "fp4", "weight_scale"),
        ([128, 128], "fp4", "weight_scale_inv"),
        ([32, 32], "fp8", "weight_scale_inv"),
    ],
)
def test_deepseek_v41_vl_mapper_routes_linear_scales(
    weight_block_size, expert_dtype, scale_name
):
    """The VL wrapper must map `.scale` keys to the parameter the linear
    quant method registers, as the text model does. A hardcoded
    `weight_scale_inv` raised KeyError for native MXFP8 checkpoints."""
    from vllm.models.deepseek_v41.nvidia import model as model_module
    from vllm.models.deepseek_v41.nvidia import vl_model as vl_module

    vllm_config = SimpleNamespace(
        quant_config=SimpleNamespace(weight_block_size=weight_block_size)
    )
    resolved = model_module._linear_scale_param_name(
        vllm_config,
        expert_dtype,
    )
    assert resolved == scale_name

    mapper = vl_module._make_deepseek_v4_vl_weights_mapper(expert_dtype, resolved)
    weight = torch.empty(0)
    mapped = [
        name
        for name, _ in mapper.apply(
            [("layers.0.attn.wq_a.scale", weight), ("layers.0.attn.wkv.weight", weight)]
        )
    ]
    assert mapped == [
        f"language_model.model.layers.0.attn.wq_a.{scale_name}",
        "language_model.model.layers.0.attn.wkv.weight",
    ]


def test_deepseek_v41_vl_exposes_quant_mappings_on_class():
    """`configure_quant_config` reads both mappings off the class, before
    `__init__` builds the instance mapper. Without them a Quark config's
    per-layer keys never match this wrapper's `language_model.`-rooted
    prefixes and every attention shard falls back to the global spec."""
    from vllm.models.deepseek_v41.amd.vl_model import DeepseekV41ForCausalLM

    assert "fused_wqa_wkv" in DeepseekV41ForCausalLM.packed_modules_mapping
    mapper = DeepseekV41ForCausalLM.hf_to_vllm_mapper.get_rename_mapper()
    assert mapper.apply_list(["layers.0.attn.wq_a"]) == [
        "language_model.model.layers.0.attn.wq_a"
    ]


def test_deepseek_v41_engram_scale_accepts_quark_name():
    """Quark exports name the engram scale `embed.weight_scale`; the
    `\\.scale$` rules only match a literal `.scale` suffix, so without an
    explicit rule the tensor is never routed and loading fails."""
    from vllm.models.deepseek_v41.amd import model as model_module

    mapper = model_module._make_deepseek_v4_weights_mapper("fp4", "weight_scale")
    weight = torch.empty(0)
    mapped = [
        name
        for name, _ in mapper.apply(
            [
                ("layers.1.engram.embed.weight_scale", weight),
                ("layers.1.engram.embed.scale", weight),
            ]
        )
    ]
    assert mapped == [
        "model.layers.1.engram.embed_tokens.weight_scale_inv",
        "model.layers.1.engram.embed_tokens.weight_scale_inv",
    ]


def test_deepseek_v41_declines_quark_configs():
    """`from_config` rewrites a Quark config into a single global FP8 scheme,
    which would discard the per-layer specs of a mixed-precision export (MXFP4
    experts + 2-D block MXFP8 attention in DeepSeek-V4.1-Flash). QuarkConfig
    knows how to dispatch each scheme, so it must handle every Quark export."""
    from vllm.models.deepseek_v41.quant_config import DeepseekV4FP8Config

    hf_config = SimpleNamespace(model_type="deepseek_v41")
    mxfp4_global = {
        "global_quant_config": {
            "weight": {"dtype": "fp4", "qscheme": "per_group", "group_size": 32}
        },
        "quant_method": "quark",
    }

    assert (
        DeepseekV4FP8Config.override_quantization_method(
            mxfp4_global, None, hf_config=hf_config
        )
        is None
    )

    mixed = {
        **mxfp4_global,
        "layer_quant_config": {
            "layers.0.attn.wkv": {
                "weight": {
                    "dtype": "fp8_e4m3",
                    "qscheme": "per_block",
                    "block_size": [32, 32],
                }
            }
        },
    }
    assert (
        DeepseekV4FP8Config.override_quantization_method(
            mixed, None, hf_config=hf_config
        )
        is None
    )


_DSV41_NVFP4 = {
    "moe_quant_algo": "NVFP4",
    "ignore": ["*.attn.*", "*.ffn.shared_experts.*", "head", "mtp.*"],
}
_DSV4_NVFP4_DSPARK = {
    "moe_quant_algo": "NVFP4",
    "ignore": ["*.attn.*", "*.ffn.shared_experts.*", "head"],
}


@pytest.mark.parametrize(
    ("ckpt_quant_cfg", "prefix", "expected"),
    [
        pytest.param(_DSV41_NVFP4, "model.layers.1.ffn.experts", "nvfp4", id="target"),
        pytest.param(
            _DSV41_NVFP4,
            "language_model.model.layers.0.ffn.experts",
            "nvfp4",
            id="target-vl-prefix",
        ),
        pytest.param(
            _DSV41_NVFP4, "model.layers.40.ffn.experts", "mxfp4", id="ignored-mtp0"
        ),
        pytest.param(
            _DSV41_NVFP4, "model.layers.42.ffn.experts", "mxfp4", id="ignored-mtp2"
        ),
        pytest.param(
            _DSV4_NVFP4_DSPARK,
            "model.layers.41.ffn.experts",
            "nvfp4",
            id="quantized-mtp1",
        ),
        pytest.param(
            {"moe_quant_algo": "NVFP4"},
            "model.layers.40.ffn.experts",
            "nvfp4",
            id="no-ignore-list",
        ),
        pytest.param({}, "model.layers.1.ffn.experts", "mxfp4", id="not-nvfp4"),
    ],
)
def test_deepseek_v41_nvfp4_export_keeps_ignored_experts_mxfp4(
    monkeypatch, ckpt_quant_cfg, prefix, expected
):
    """NVFP4 exports keep the routed experts they `ignore` in MXFP4, e.g. the
    bundled DSpark draft (`mtp.*`, built as `layers.{40 + k}`) of
    DeepSeek-V4.1-Flash-NVFP4. The ignore list is read from the checkpoint
    passed to `from_config`: the current hf_config below carries none."""
    import vllm.model_executor.layers.quantization.modelopt as modelopt
    import vllm.models.deepseek_v41.quant_config as dsv41_qc
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    hf_config = SimpleNamespace(
        expert_dtype="fp4",
        quantization_config={"moe_quant_algo": ckpt_quant_cfg.get("moe_quant_algo")},
    )
    model_config = SimpleNamespace(
        hf_config=hf_config, hf_text_config=SimpleNamespace(num_hidden_layers=40)
    )
    monkeypatch.setattr(
        dsv41_qc,
        "get_current_vllm_config",
        lambda: SimpleNamespace(model_config=model_config),
    )
    # The MXFP4 experts' method is built by `_mxfp4_moe_method`, which picks
    # the platform's class; stub the builder rather than one class.
    monkeypatch.setattr(dsv41_qc, "_mxfp4_moe_method", lambda moe_config: "mxfp4")
    monkeypatch.setattr(modelopt, "ModelOptNvFp4FusedMoE", lambda **kwargs: "nvfp4")

    config = dsv41_qc.DeepseekV4FP8Config.from_config(
        {"quant_method": "fp8", "activation_scheme": "dynamic", **ckpt_quant_cfg}
    )
    monkeypatch.setattr(config, "_get_nvfp4_config", lambda: None)
    layer = RoutedExperts.__new__(RoutedExperts)
    layer.moe_config = None
    assert config.get_quant_method(layer, prefix) == expected


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA E4M3 conversion")
def test_ue8m0_requantization_preserves_rounding_before_quantization():
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        requant_weight_ue8m0_inplace,
    )

    # Block 0 changes only an E4M3 code; block 1 also crosses a scale boundary.
    source = torch.zeros((128, 256), device="cuda")
    source[0, ::128] = 1
    source[0, 1::128] = 448
    source = source.to(torch.float8_e4m3fn)
    scales = torch.tensor([[1.063, 1.0001]], device="cuda", dtype=torch.float32)
    w_fp32, s_fp32 = source.clone(), scales.clone()
    w_bf16, s_bf16 = source.clone(), scales.clone()
    requant_weight_ue8m0_inplace(w_fp32, s_fp32)
    requant_weight_ue8m0_inplace(w_bf16, s_bf16, requant_input_dtype=torch.bfloat16)

    columns = [0, 1, 128, 129]
    assert w_fp32.view(torch.uint8)[0, columns].tolist() == [49, 119, 48, 118]
    assert w_bf16.view(torch.uint8)[0, columns].tolist() == [48, 119, 56, 126]
    assert s_fp32.tolist() == [[2.0, 2.0]]
    assert s_bf16.tolist() == [[2.0, 1.0]]


@pytest.mark.skipif(not current_platform.is_cuda(), reason="DeepGEMM requires CUDA")
@pytest.mark.parametrize("scale_dtype", [torch.uint8, torch.float8_e8m0fnu])
@pytest.mark.parametrize(
    "weight_shape,is_bmm",
    [
        ((129, 160), False),
        ((387, 160), True),
        ((3, 129, 160), False),
        ((3, 128, 512), False),
    ],
)
def test_deepgemm_mxfp8_preserves_weight_and_scale_values(
    scale_dtype, weight_shape, is_bmm
):
    """DeepGEMM layout conversion preserves native weights and E8M0 scales."""
    from vllm.model_executor.layers.quantization.utils import fp8_utils
    from vllm.utils.deep_gemm import is_deep_gemm_supported

    if not is_deep_gemm_supported() or not current_platform.is_device_capability_family(
        100
    ):
        pytest.skip("DeepGEMM MXFP8 requires Blackwell")

    weight = torch.randn(weight_shape, device="cuda").to(torch.float8_e4m3fn)
    scales = (
        torch.randint(
            1,
            255,
            (weight.numel() // 32 + 1,),
            device="cuda",
            dtype=torch.uint8,
        )[1:]
        .view(*weight_shape[:-1], weight_shape[-1] // 32)
        .view(scale_dtype)
    )
    original_weight = weight.view(torch.uint8).clone()
    original_scales = scales.view(torch.uint8).clone()
    processed_weight, packed = fp8_utils.deepgemm_post_process_fp8_weight_block(
        weight,
        scales,
        quant_block_shape=(1, 32),
        use_e8m0=True,
        is_bmm=is_bmm,
        bmm_batch_size=3 if is_bmm else 0,
    )
    assert packed.dtype == torch.int32
    unpacked = torch.stack(
        [(packed >> (8 * i)) & 0xFF for i in range(4)], dim=-1
    ).flatten(-2)
    unpacked = unpacked[..., : scales.shape[-1]].to(torch.uint8)
    torch.testing.assert_close(
        unpacked.reshape_as(original_scales), original_scales, rtol=0, atol=0
    )
    torch.testing.assert_close(
        processed_weight.view(torch.uint8).reshape_as(original_weight),
        original_weight,
        rtol=0,
        atol=0,
    )


def _process_deepgemm_linear(w: torch.Tensor, s: torch.Tensor, e8m0_used: bool):
    from vllm.model_executor.kernels.linear.fp8.deep_gemm import (
        DeepGemmFp8BlockLinearKernel,
    )

    kernel = object.__new__(DeepGemmFp8BlockLinearKernel)
    kernel.is_deep_gemm_supported = True
    kernel.use_deep_gemm_e8m0 = e8m0_used
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
    layer.weight_scale_inv = torch.nn.Parameter(s.clone(), requires_grad=False)
    layer.weight_block_size = [128, 128]
    kernel.process_weights_after_loading(layer)
    return layer


@pytest.mark.skipif(current_platform.is_fp8_fnuz(), reason="DeepGEMM uses OCP E4M3")
@pytest.mark.parametrize(
    ("e8m0_used", "scale_fmt", "expect_requant"),
    [
        (True, "FLOAT32_CEIL_UE8M0", False),
        (True, "UE8M0", True),
        (False, "UE8M0", False),
    ],
)
def test_deepgemm_weight_requant_gated_on_ue8m0_scale_fmt(
    monkeypatch, e8m0_used, scale_fmt, expect_requant
):
    """UE8M0 weight requantization runs only when the oracle requires packed UE8M0."""
    from vllm.model_executor.layers.quantization.utils import fp8_utils
    from vllm.utils.deep_gemm import DeepGemmQuantScaleFMT

    fmt = getattr(DeepGemmQuantScaleFMT, scale_fmt)
    calls: list[bool] = []
    monkeypatch.setattr(fp8_utils, "is_deep_gemm_e8m0_used", lambda: e8m0_used)
    monkeypatch.setattr(
        DeepGemmQuantScaleFMT, "from_oracle", classmethod(lambda _: fmt)
    )
    monkeypatch.setattr(
        fp8_utils, "transform_sf_into_required_layout", lambda sf, **_: sf
    )
    monkeypatch.setattr(
        fp8_utils,
        "requant_weight_ue8m0_inplace",
        lambda wq, ws, block_size: calls.append(True),
    )

    w = torch.zeros((2, 128, 128), dtype=torch.float8_e4m3fn)
    s = torch.full((2, 1, 1), 0.037, dtype=torch.float32)
    fp8_utils.prepare_fp8_moe_layer_for_deepgemm(w, w, s, s, (128, 128))
    assert len(calls) == (2 if expect_requant else 0)
    calls.clear()
    _process_deepgemm_linear(w[0], s[0], e8m0_used)
    assert len(calls) == (1 if expect_requant else 0)


@pytest.mark.skipif(
    not (
        current_platform.is_cuda() and current_platform.is_device_capability_family(90)
    ),
    reason="Requires Hopper SM90",
)
def test_deepgemm_sm90_preserves_fp32_block_weights():
    """SM90 DeepGEMM consumes FP32 block scales natively without UE8M0 requant."""
    from vllm.model_executor.layers.quantization.utils import fp8_utils
    from vllm.utils import deep_gemm as dg

    if not dg.is_deep_gemm_e8m0_used():
        pytest.skip("Requires DeepGEMM with VLLM_USE_DEEP_GEMM_E8M0=1")

    torch.manual_seed(0)
    w_orig, s_orig = dg.per_block_cast_to_fp8(
        torch.randn(256, 256, device="cuda") * 0.05, [128, 128], use_ue8m0=False
    )
    assert not torch.all(torch.frexp(s_orig).mantissa == 0.5)
    layer = _process_deepgemm_linear(w_orig, s_orig, e8m0_used=True)
    assert torch.equal(layer.weight.view(torch.uint8), w_orig.view(torch.uint8))
    assert torch.equal(layer.weight_scale_inv, s_orig)

    x = torch.randn(32, 256, device="cuda", dtype=torch.bfloat16)
    qx, sx = fp8_utils.per_token_group_quant_fp8(
        x, 128, column_major_scales=True, tma_aligned_scales=True
    )
    out = torch.empty(32, 256, device="cuda", dtype=torch.bfloat16)
    dg.fp8_gemm_nt((qx, sx), (layer.weight, layer.weight_scale_inv), out)
    x_dq = (qx.float().view(32, 2, 128) * sx.unsqueeze(-1)).view(32, 256)
    w_dq = fp8_utils.dequant_block_fp8(w_orig, s_orig, [128, 128], torch.float32)
    ref = x_dq @ w_dq.T
    assert (out.float() - ref).norm() / ref.norm() < 0.005

    w_e, s_e = w_orig.unsqueeze(0), s_orig.unsqueeze(0)
    w13_p, w2_p, s13_p, s2_p = fp8_utils.prepare_fp8_moe_layer_for_deepgemm(
        w_e.clone(), w_e.clone(), s_e.clone(), s_e.clone(), (128, 128)
    )
    assert torch.equal(w13_p.view(torch.uint8), w_e.view(torch.uint8))
    assert torch.equal(w2_p.view(torch.uint8), w_e.view(torch.uint8))
    assert torch.equal(s13_p, s_e) and torch.equal(s2_p, s_e)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="DeepGEMM requires CUDA")
@pytest.mark.parametrize("prequantized", [False, True])
@pytest.mark.parametrize("config_source", ["deepseek", "mxfp8"])
@pytest.mark.parametrize("num_tokens", [1, 7, 128])
def test_mxfp8_bmm_loads_and_projects_grouped_weights(
    dist_init, default_vllm_config, monkeypatch, prequantized, config_source, num_tokens
):
    """BMM metadata set after construction selects grouped weight processing."""
    from vllm.model_executor.kernels.linear.mxfp8.deep_gemm import (
        DeepGemmMxfp8BmmLinearKernel,
    )
    from vllm.model_executor.layers.linear import ColumnParallelLinear
    from vllm.model_executor.layers.quantization import get_quantization_config
    from vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant import (
        fused_inv_rope_fp8_quant,
    )
    from vllm.models.deepseek_v4.nvidia.ops.o_proj import (
        compute_fp8_einsum_recipe,
        deep_gemm_fp8_o_proj,
    )
    from vllm.models.deepseek_v41.nvidia.model import DeepseekV4Model
    from vllm.models.deepseek_v41.quant_config import DeepseekV4FP8Config
    from vllm.utils.deep_gemm import is_deep_gemm_supported

    if not is_deep_gemm_supported() or not current_platform.is_device_capability_family(
        100
    ):
        pytest.skip("DeepGEMM MXFP8 BMM requires Blackwell")

    default_vllm_config.model_config = create_test_model_config(dtype=torch.bfloat16)
    deepseek_config = DeepseekV4FP8Config(
        is_checkpoint_fp8_serialized=True, weight_block_size=[32, 32]
    )
    deepseek_config._resolved_expert_dtype = "fp4"
    quant_config: QuantizationConfig = deepseek_config
    if config_source == "mxfp8":
        quant_config = get_quantization_config("mxfp8").from_config(
            {"quant_method": "mxfp8"}
        )
    with torch.device("cuda"):
        linear = ColumnParallelLinear(
            512,
            256,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
        )
    linear.is_bmm = True
    linear.bmm_batch_size = 2
    weight = torch.randn(256, 512, device="cuda").to(torch.float8_e4m3fn)
    scales = torch.randint(124, 131, (8, 16), device="cuda", dtype=torch.uint8)
    checkpoint_scales = (
        scales.view(torch.float8_e8m0fnu)
        if config_source == "deepseek"
        else scales.repeat_interleave(32, dim=0)
    )
    model = DeepseekV4Model.__new__(DeepseekV4Model)
    torch.nn.Module.__init__(model)
    block = torch.nn.Module()
    block.attn = torch.nn.Module()
    block.attn.wo_a = linear
    model.layers = torch.nn.ModuleList([block])
    model.config = SimpleNamespace(num_attention_heads=2)
    model.quant_config = quant_config
    model.use_sequence_parallel = False
    monkeypatch.setattr(model, "get_expert_mapping", lambda: [])
    model.load_weights(
        [
            ("layers.0.attn.wo_a.weight", weight),
            ("layers.0.attn.wo_a.weight_scale", checkpoint_scales),
        ]
    )
    reference_weight = (
        weight.float().reshape(8, 32, 16, 32)
        * torch.exp2(scales.float() - 127)[:, None, :, None]
    ).reshape(2, 128, 512)
    assert isinstance(linear.quant_method, ModelOptLinearMethod)
    linear.quant_method.process_weights_after_loading(linear)
    linear.quant_method.process_weights_after_loading(linear)
    assert isinstance(linear.quant_method.kernel, DeepGemmMxfp8BmmLinearKernel)
    assert linear.weight.shape == (2, 128, 512)
    torch.testing.assert_close(
        linear.weight.view(torch.uint8).flatten(),
        weight.view(torch.uint8).flatten(),
        rtol=0,
        atol=0,
    )
    unpacked_scales = torch.stack(
        [(linear.weight_scale >> (8 * i)) & 0xFF for i in range(4)], dim=-1
    ).flatten(-2)
    torch.testing.assert_close(
        unpacked_scales.to(torch.uint8).reshape(256, 16),
        scales.repeat_interleave(32, dim=0),
        rtol=0,
        atol=0,
    )

    x = torch.randn(2, num_tokens, 512, device="cuda", dtype=torch.bfloat16)
    reference = torch.einsum("gmk,gnk->mgn", x.float(), reference_weight)
    inputs = x.transpose(0, 1)
    if prequantized:
        cache = torch.cat(
            (
                torch.ones(num_tokens, 32, device="cuda"),
                torch.zeros(num_tokens, 32, device="cuda"),
            ),
            dim=1,
        )
        inputs = fused_inv_rope_fp8_quant(
            x.permute(1, 0, 2),
            torch.arange(num_tokens, device="cuda"),
            cache,
            n_groups=2,
            heads_per_group=1,
            nope_dim=448,
            rope_dim=64,
            quant_group_size=32,
            tma_aligned_scales=current_platform.has_device_capability(100),
        )
    with torch.no_grad():
        output = linear(inputs)
    assert output.shape == reference.shape
    assert (output.float() - reference).norm() / reference.norm() < 0.06
    if prequantized:
        recipe, tma_aligned_scales = compute_fp8_einsum_recipe(block_size=32)
        projected = deep_gemm_fp8_o_proj(
            x.permute(1, 0, 2),
            torch.arange(num_tokens, device="cuda"),
            cache,
            linear,
            torch.nn.Identity(),
            n_groups=2,
            heads_per_group=1,
            nope_dim=448,
            rope_dim=64,
            o_lora_rank=128,
            einsum_recipe=recipe,
            tma_aligned_scales=tma_aligned_scales,
        )
        torch.testing.assert_close(projected, output.flatten(1), rtol=0, atol=0)
    compiled = torch.compile(linear, backend="eager", fullgraph=True)
    with torch.no_grad():
        torch.testing.assert_close(compiled(inputs), output, rtol=0, atol=0)


def test_prepare_gated_trtllm_fp8_moe_weights_pads_each_projection(monkeypatch):
    monkeypatch.setattr(
        flashinfer_utils,
        "rotate_weights_for_fi_trtllm_fp8_per_tensor_moe",
        lambda *args: None,
    )
    intermediate = 17
    padded_intermediate = 32
    hidden_size = 4
    gate = torch.ones((1, intermediate, hidden_size), dtype=torch.float8_e4m3fn)
    up = torch.full_like(gate, 2)
    w13 = torch.cat((gate, up), dim=1)
    w2 = torch.ones((1, hidden_size, intermediate), dtype=torch.float8_e4m3fn)
    layer = SimpleNamespace(
        activation=SimpleNamespace(is_gated=True),
        moe_config=SimpleNamespace(
            is_act_and_mul=True,
            intermediate_size_per_partition=intermediate,
        ),
    )

    padded_w31, _, _, _ = prepare_fp8_moe_layer_for_fi(
        layer,
        w13,
        w2,
        w13_scale=torch.ones(1),
        w13_input_scale=torch.ones(1),
        w2_scale=torch.ones(1),
        w2_input_scale=torch.ones(1),
        is_trtllm=True,
    )

    expected = w13.new_zeros((1, 2 * padded_intermediate, hidden_size))
    expected[:, :intermediate] = up
    expected[:, padded_intermediate : padded_intermediate + intermediate] = gate
    assert layer.moe_config.intermediate_size_per_partition == padded_intermediate
    assert torch.equal(padded_w31, expected)


def test_static_fp8_moe_input_scales_remain_scalar() -> None:
    a1_scale, a2_scale = process_fp8_input_tensor_strategy_moe(
        torch.tensor([0.25, 0.5]),
        torch.tensor([0.75, 0.6]),
        enable_eplb=False,
    )

    assert a1_scale.ndim == a2_scale.ndim == 0


@pytest.mark.skipif(
    not is_quant_method_supported("fp8"),
    reason="FP8 is not supported on this GPU type.",
)
@pytest.mark.parametrize("model_id", MODELS)
@pytest.mark.parametrize(
    "linear_backend",
    ["auto", "marlin", "humming"] if current_platform.is_cuda() else ["auto"],
)
@pytest.mark.parametrize(
    "use_rocm_aiter", [True, False] if current_platform.is_rocm() else [False]
)
def test_model_load_and_run(
    model_id: str,
    linear_backend: str,
    use_rocm_aiter: bool,
    monkeypatch,
    dist_init,
    workspace_init,
) -> None:
    if use_rocm_aiter:
        monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")

    kernel_config = KernelConfig(
        linear_backend=linear_backend,
        moe_backend="marlin" if linear_backend == "marlin" else "auto",
    )
    model, vllm_config = load_model_without_vllm_runner(
        model_id,
        model_config_kwargs={"hf_overrides": {"num_hidden_layers": 3}},
        vllm_config_kwargs={"kernel_config": kernel_config},
    )
    monkeypatch.setattr(Attention, "forward", lambda _, q, k, v: q.contiguous())
    input_ids = torch.tensor([1, 2, 3, 4], device=DEVICE_TYPE)
    positions = torch.arange(input_ids.numel(), device=DEVICE_TYPE)
    with (
        set_current_vllm_config(vllm_config),
        set_forward_context(None, vllm_config, num_tokens=input_ids.numel()),
    ):
        model(input_ids, positions, None)


@pytest.mark.skipif(
    not is_quant_method_supported("fp8"),
    reason="FP8 is not supported on this GPU type.",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_scaled_fp8_quant(dtype) -> None:
    def quantize_ref(tensor, inv_scale):
        # The reference implementation that fully aligns to
        # the kernel being tested.
        finfo = torch.finfo(current_platform.fp8_dtype())
        scale = inv_scale.reciprocal()
        qweight = (tensor.to(torch.float32) * scale).clamp(min=finfo.min, max=finfo.max)
        qweight = qweight.to(current_platform.fp8_dtype())
        return qweight

    def per_tensor_dequantize(tensor, inv_scale, dtype):
        fake_qweight = tensor.to(dtype)
        dq_weight = fake_qweight * inv_scale
        return dq_weight

    # Note that we use a shape % 4 != 0 to cover edge cases,
    # because scaled_fp8_quant is vectorized by 4.
    x = (torch.randn(size=(11, 11), device=DEVICE_TYPE) * 13).to(dtype)

    # Dynamic quantization
    ref_y, inv_scale = ops.scaled_fp8_quant(x, None)
    ref_y = per_tensor_dequantize(ref_y, inv_scale, dtype)

    # Reference dynamic quantization
    y = quantize_ref(x, inv_scale)
    torch.testing.assert_close(ref_y, per_tensor_dequantize(y, inv_scale, dtype))

    # Static quantization
    y, _ = ops.scaled_fp8_quant(x, inv_scale)
    torch.testing.assert_close(ref_y, per_tensor_dequantize(y, inv_scale, dtype))

    # Padding
    y, _ = ops.scaled_fp8_quant(x, inv_scale, num_token_padding=17)
    assert y.shape[0] == 17
    torch.testing.assert_close(
        ref_y,
        per_tensor_dequantize(torch.narrow(y, 0, 0, x.shape[0]), inv_scale, dtype),
    )

    # non-contiguous input with padding
    m, n, padded_stride = 975, 512, 576
    padded_tensor = (torch.randn(size=(m, padded_stride), device=DEVICE_TYPE) * 13).to(
        dtype
    )
    x_nc = padded_tensor[:, :n]  # shape (m, n) with stride (padded_stride, 1)

    assert not x_nc.is_contiguous()
    assert x_nc.stride(0) == padded_stride

    # dynamic quantization
    ref_y_nc, inv_scale_nc = ops.scaled_fp8_quant(x_nc, None)
    ref_y_nc = per_tensor_dequantize(ref_y_nc, inv_scale_nc, dtype)

    # reference dynamic quantization
    y_nc = quantize_ref(x_nc, inv_scale_nc)
    torch.testing.assert_close(
        ref_y_nc, per_tensor_dequantize(y_nc, inv_scale_nc, dtype)
    )

    # static quantization
    y_nc, _ = ops.scaled_fp8_quant(x_nc, inv_scale_nc)
    torch.testing.assert_close(
        ref_y_nc, per_tensor_dequantize(y_nc, inv_scale_nc, dtype)
    )

    # padding after non-contiguous input quantization
    y_nc_pad, _ = ops.scaled_fp8_quant(x_nc, inv_scale_nc, num_token_padding=m + 10)
    assert y_nc_pad.shape[0] == m + 10
    torch.testing.assert_close(
        ref_y_nc,
        per_tensor_dequantize(
            torch.narrow(y_nc_pad, 0, 0, x_nc.shape[0]), inv_scale_nc, dtype
        ),
    )


@pytest.mark.parametrize(
    "method_cls",
    [
        Fp8LinearMethod,
        pytest.param(
            Fp8MoEMethod,
            marks=pytest.mark.skipif(
                current_platform.is_fp8_fnuz(),
                reason="Fp8MoEMethod weight reloading is not supported on "
                "e4m3fnuz platforms",
            ),
        ),
    ],
)
# FP8 weight reloading does not support online quantization
@pytest.mark.parametrize("weight_block_size", [None, [128, 128]])
# any postprocessing that is applied to the weights such as padding and repacking
# (excluding device sharding) must also be applied to the reloaded weights
#
# this is the case for marlin as well as per-tensor Fp8MoEMethod
@pytest.mark.parametrize("use_marlin", [False])  # skip True
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_fp8_reloading(
    default_vllm_config,
    method_cls,
    weight_block_size,
    use_marlin,
    monkeypatch,
):
    # NOTE(rob): this test fails when using DeepGEMM because the
    # shapes are invalid. Previously the test was passing because
    # we set fp8_backend to None, which sidestepped the issue.
    monkeypatch.setenv("VLLM_USE_DEEP_GEMM", "0")

    if method_cls is Fp8MoEMethod and weight_block_size is None:
        pytest.skip(
            "FP8 Tensor weight reloading does not support fusing w13_weight_scale. "
            "If this is your use case, consider using a restore function like #26327"
        )

    # Set model config as model_config.dtype is required in Fp8LinearMethod.
    default_vllm_config.model_config = ModelConfig()
    default_vllm_config.kernel_config.moe_backend = "triton"
    layer_size = 128 if weight_block_size is not None else 1
    with torch.device(f"{DEVICE_TYPE}:0"):
        config = Fp8Config(
            weight_block_size=weight_block_size,
        )

        if method_cls is Fp8LinearMethod:
            layer = torch.nn.Linear(layer_size, layer_size)
            method = method_cls(config)
            method.create_weights(
                layer=layer,
                input_size_per_partition=layer_size,
                output_partition_sizes=[layer_size],
                input_size=layer_size,
                output_size=layer_size,
                params_dtype=torch.bfloat16,
                weight_loader=default_weight_loader,
            )
            method.use_marlin = use_marlin

        else:
            layer = FusedMoEFactory(
                num_experts=1,
                top_k=1,
                hidden_size=layer_size,
                intermediate_size=layer_size,
            )
            layer = layer.routed_experts
            method = method_cls(config, layer)
            method.create_weights(
                layer=layer,
                num_experts=1,
                hidden_size=layer_size,
                intermediate_size_per_partition=layer_size,
                params_dtype=torch.bfloat16,
                weight_loader=default_weight_loader,
            )

    # capture weights format during loading
    original_metadata = [
        (name, param.shape, getattr(param, "weight_loader", default_weight_loader))
        for name, param in layer.named_parameters()
    ]

    # test loading
    for name, shape, _ in original_metadata:
        param = getattr(layer, name)
        weight_loader = getattr(param, "weight_loader", default_weight_loader)
        weight_loader(param, torch.zeros(shape))  # cannot use empty

    method.process_weights_after_loading(layer)

    # test reloading works after loading
    for name, shape, _ in original_metadata:
        param = getattr(layer, name)
        weight_loader = getattr(param, "weight_loader", default_weight_loader)
        weight_loader(param, torch.zeros(shape))  # cannot use empty

    method.process_weights_after_loading(layer)


@pytest.mark.skipif(not current_platform.is_xpu(), reason="XPU block-FP8 linear.")
@pytest.mark.parametrize("batch_invariant", [False, True])
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_xpu_block_fp8_linear_activation_scale_fmt(
    default_vllm_config, batch_invariant, monkeypatch
):
    """XPU block-FP8 linears (Triton under VLLM_BATCH_INVARIANT) quantize
    activations with power-of-two scales only for `scale_fmt: "ue8m0"`."""
    from vllm.model_executor.kernels.linear.fp8.triton import (
        TritonFp8BlockLinearKernel,
    )
    from vllm.model_executor.kernels.linear.fp8.xpu import (
        XPUFp8BlockLinearKernel,
    )

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", str(int(batch_invariant)))
    # The W8A8 kernel, also on XPUs whose default is weight-only FP8.
    default_vllm_config.kernel_config.linear_backend = "xpu"
    default_vllm_config.model_config = ModelConfig()
    # Block-FP8 models enable it through has_blocked_weights().
    default_vllm_config.compilation_config.custom_ops.append("+quant_fp8")
    kernel_cls = (
        TritonFp8BlockLinearKernel if batch_invariant else XPUFp8BlockLinearKernel
    )
    torch.manual_seed(0)
    m, n, k = 8, 256, 256
    fp8_dtype = current_platform.fp8_dtype()
    fp8_max = torch.finfo(fp8_dtype).max
    x = torch.randn(m, k, dtype=torch.bfloat16, device=DEVICE_TYPE)
    weight = torch.randn(n, k, device=DEVICE_TYPE).to(fp8_dtype)
    weight_scale = torch.rand(n // 128, k // 128, device=DEVICE_TYPE) / 64
    w_dq = weight.float() * weight_scale.repeat_interleave(128, 0).repeat_interleave(
        128, 1
    )

    def expected_scale(ue8m0: bool) -> torch.Tensor:
        scale = x.float().view(m, k // 128, 128).abs().amax(dim=-1) / fp8_max
        return torch.exp2(torch.ceil(torch.log2(scale))) if ue8m0 else scale

    for scale_fmt in (None, "ue8m0"):
        quant_config = Fp8Config.from_config(
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
                "scale_fmt": scale_fmt,
            }
        )
        layer = torch.nn.Module()
        # As the model loader does, so that the linear outputs bf16.
        with set_default_torch_dtype(torch.bfloat16), torch.device(DEVICE_TYPE):
            method = Fp8LinearMethod(quant_config)
            method.create_weights(
                layer=layer,
                input_size_per_partition=k,
                output_partition_sizes=[n],
                input_size=k,
                output_size=n,
                params_dtype=torch.bfloat16,
                weight_loader=default_weight_loader,
            )
        quant_fp8 = method.fp8_linear.quant_fp8
        assert type(method.fp8_linear) is kernel_cls
        assert quant_fp8._forward_method == quant_fp8.forward_xpu
        layer.weight.data.copy_(weight)
        layer.weight_scale_inv.data.copy_(weight_scale)
        method.process_weights_after_loading(layer)

        out = method.apply(layer, x)

        # Same quantization as apply(); fp8 rounding itself is covered by
        # tests/kernels/quantization/test_fp8_quant_group.py.
        q, scale = quant_fp8(x)
        expected = expected_scale(ue8m0=scale_fmt == "ue8m0")
        torch.testing.assert_close(scale, expected, atol=0, rtol=0)
        x_dq = q.float().view(m, k // 128, 128) * expected.unsqueeze(-1)
        ref = (x_dq.view(m, k) @ w_dq.T).to(torch.bfloat16)
        # atol ~ 2 bf16 ulps of the output.
        torch.testing.assert_close(out, ref, atol=1e-3, rtol=1.6e-2)


def test_kv_cache_scale_sync_to_host_copies():
    """Test device-to-host sync of the k/v quantization scales, for both the
    checkpoint-load and runtime-calc paths that produce them.
    """
    layer = torch.nn.Module()
    set_default_quant_scales(layer, register_buffer=True)
    layer.kv_cache_dtype = "fp8"

    method = BaseKVCacheMethod(quant_config=None)
    method.create_weights(layer)
    # 0.3 stays != 1.0 even after the fp8_fnuz x2 rescale.
    checkpoint_scale = torch.tensor(0.3, dtype=torch.float32)
    layer.k_scale.weight_loader(layer.k_scale, checkpoint_scale)
    layer.v_scale.weight_loader(layer.v_scale, checkpoint_scale)
    method.process_weights_after_loading(layer)

    assert layer._k_scale_float != 1.0
    assert layer._v_scale_float != 1.0
    # Host copy must mirror both the float and the device scale tensor.
    assert layer._k_scale_cpu.item() == pytest.approx(layer._k_scale_float)
    assert layer._v_scale_cpu.item() == pytest.approx(layer._v_scale_float)
    assert layer._k_scale_cpu.item() == pytest.approx(layer._k_scale.item())
    assert layer._v_scale_cpu.item() == pytest.approx(layer._v_scale.item())


@pytest.mark.skipif(
    not is_quant_method_supported("fp8"),
    reason="FP8 is not supported on this GPU type.",
)
def test_kv_cache_dtype_skip_layers(monkeypatch, dist_init, workspace_init):
    """Test that kv_cache_dtype_skip_layers skips quantization for specified layers."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    model, _ = load_model_without_vllm_runner(
        "facebook/opt-125m",
        vllm_config_kwargs={
            "cache_config": CacheConfig(
                cache_dtype="fp8", kv_cache_dtype_skip_layers=["0", "2"]
            )
        },
    )
    for i, layer in enumerate(model.model.decoder.layers):
        expected = "auto" if str(i) in ["0", "2"] else "fp8"
        assert layer.self_attn.attn.kv_cache_dtype == expected


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="NVFP4 KV cache requires SM100.",
)
@pytest.mark.parametrize(
    ("recipe", "full_attention_dtype"),
    [("nvfp4_swa_fp8", "nvfp4"), ("nvfp4_4over6_swa_fp8", "nvfp4_4over6")],
)
@pytest.mark.parametrize(
    ("skip_layers", "sliding_window_dtype"), [([], "fp8"), (["0"], "auto")]
)
def test_kv_cache_dtype_recipe(
    recipe,
    full_attention_dtype,
    skip_layers,
    sliding_window_dtype,
    monkeypatch,
    dist_init,
    workspace_init,
):
    """A recipe stores sliding-window layers in FP8 and full-attention layers in
    its NVFP4 variant; skip layers keep the model dtype."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    model, _ = load_model_without_vllm_runner(
        "hmellor/tiny-random-LlamaForCausalLM",
        model_config_kwargs={
            "hf_overrides": {
                "layer_types": ["sliding_attention", "full_attention"],
                "sliding_window": 16,
            }
        },
        vllm_config_kwargs={
            "cache_config": CacheConfig(
                cache_dtype=recipe, kv_cache_dtype_skip_layers=skip_layers
            )
        },
    )
    sliding_layer, full_layer = (layer.self_attn.attn for layer in model.model.layers)
    assert sliding_layer.sliding_window == 16
    assert sliding_layer.kv_cache_dtype == sliding_window_dtype
    assert full_layer.sliding_window is None
    assert full_layer.kv_cache_dtype == full_attention_dtype


# HF FP8 exports of Ministral-3 and Devstral-Small-2 keep the vision tower and
# projector in BF16 and list them by module name in `modules_to_not_convert`.
MINISTRAL3_IGNORE = ["model.vision_tower", "model.multi_modal_projector", "lm_head"]


def _ignore_config(ignored_layers: list[str]) -> Fp8Config:
    config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="static",
        ignored_layers=ignored_layers,
    )
    config.packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }
    return config


def test_ignored_module_names_map_through_trailing_dot_prefix_rules():
    config = _ignore_config(MINISTRAL3_IGNORE)
    config.apply_vllm_mapper(Mistral3ForConditionalGeneration.hf_to_vllm_mapper)
    assert {"vision_tower", "multi_modal_projector", "language_model.lm_head"} <= set(
        config.ignored_layers
    )


@pytest.mark.parametrize(
    "prefix,expected",
    [
        ("vision_tower.transformer.layers.0.attention.qkv_proj", True),
        ("vision_tower.transformer.layers.0.feed_forward.down_proj", True),
        ("multi_modal_projector.linear_1", True),
        ("multi_modal_projector.patch_merger.merging_layer", True),
        ("language_model.lm_head", True),
        ("language_model.model.layers.0.self_attn.qkv_proj", False),
        ("language_model.model.layers.0.mlp.gate_up_proj", False),
        # A name that only shares a prefix with an ignored module.
        ("vision_tower_extra.linear", False),
    ],
)
def test_layers_inside_ignored_modules_stay_unquantized(prefix, expected):
    config = _ignore_config(MINISTRAL3_IGNORE)
    config.apply_vllm_mapper(Mistral3ForConditionalGeneration.hf_to_vllm_mapper)
    assert config.is_ignored(prefix) is expected


def test_ignored_full_layer_names_still_match():
    """Entries naming single layers, and fused shards, behave as before."""
    config = _ignore_config(
        [
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.self_attn.k_proj",
            "model.layers.0.self_attn.v_proj",
            "model.layers.1.mlp.down_proj",
        ]
    )
    assert config.is_ignored("model.layers.0.self_attn.qkv_proj")
    assert config.is_ignored("model.layers.1.mlp.down_proj")
    assert not config.is_ignored("model.layers.1.mlp.gate_up_proj")
    assert not config.is_ignored("model.layers.10.mlp.down_proj")
