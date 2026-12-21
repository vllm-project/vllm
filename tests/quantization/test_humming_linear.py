# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native Humming loading and execution agree with the provider's tensor API."""

import copy
import json

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.import_utils import has_humming


@pytest.fixture
def native_humming(request, monkeypatch):
    if not current_platform.is_cuda() or not has_humming():
        pytest.skip("requires humming and CUDA")
    for name in (
        "VLLM_HUMMING_ONLINE_QUANT_CONFIG",
        "VLLM_HUMMING_INPUT_QUANT_CONFIG",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", "0")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setenv("VLLM_HUMMING_USE_F16_ACCUM", "0")
    request.getfixturevalue("default_vllm_config")
    request.getfixturevalue("dist_init")
    torch.manual_seed(17)


def _load(layer, tensors):
    for name, tensor in tensors.items():
        param = getattr(layer, name)
        param.weight_loader(param, tensor)


def _reference(
    standard,
    weight_schema,
    input_schema,
    dtype,
    x,
    bias=None,
):
    from humming.forward import humming_forward
    from humming.transform import prepare_and_transform_humming_tensors

    from vllm.utils.humming import create_humming_locks

    tensors = {name: tensor.clone() for name, tensor in standard.items()}
    if bias is not None:
        tensors["bias"] = bias.clone()
    config, tensors = prepare_and_transform_humming_tensors(
        tensors=tensors,
        shape_n=256,
        shape_k=256,
        weight_schema=copy.deepcopy(weight_schema),
        input_schema=copy.deepcopy(input_schema),
        pad_n_to_multiple=256,
        pad_k_to_multiple=128,
        has_bias=bias is not None,
        torch_dtype=dtype,
        device=x.device,
    )
    static_scale = input_schema.static_tensor_scale_name
    if static_scale is not None:
        tensors[static_scale] = standard[static_scale].clone()
    return humming_forward(
        config,
        inputs=x,
        weight=tensors["weight"],
        weight_scale=tensors.get("weight_scale"),
        zero_point=tensors.get("zero_point"),
        weight_scale_2=tensors.get("weight_scale_2"),
        bias=tensors.get("bias"),
        input_scale=tensors.get("input_scale"),
        input_scale_2=tensors.get("input_scale_2"),
        locks=create_humming_locks(x.device),
        compute_config={
            "gemm_type": "dense",
            "use_batch_invariant": True,
            "use_f16_accum": False,
        },
    )


def _layer(config, dtype, bias=False):
    from vllm.model_executor.layers.linear import ReplicatedLinear

    with torch.device("cuda"):
        return ReplicatedLinear(
            256,
            256,
            bias=bias,
            params_dtype=dtype,
            quant_config=config,
            prefix="model.layers.0.mlp.up_proj",
        )


@pytest.mark.parametrize(
    "case,min_sm", [("online_bf16", 80), ("packed_fp16", 75), ("force_a8", 89)]
)
def test_native_humming_linear_real_loader_output(
    native_humming, monkeypatch, case, min_sm
):
    if not current_platform.has_device_capability(min_sm):
        pytest.skip(f"{case} requires SM{min_sm}+")

    from humming.schema.humming import HummingInputSchema, HummingWeightSchema

    from vllm.model_executor.layers.quantization.humming import HummingConfig
    from vllm.utils.humming import dtypes

    online = case == "online_bf16"
    dtype = torch.float16 if case == "packed_fp16" else torch.bfloat16
    group = 128 if online else 0
    ws = HummingWeightSchema(b_dtype="int4", weight_scale_group_size=group)
    inputs = HummingInputSchema()
    if online:
        monkeypatch.setenv(
            "VLLM_HUMMING_ONLINE_QUANT_CONFIG",
            json.dumps({"dtype": "int4", "group_size": group}),
        )
        config = HummingConfig()
    else:
        config = HummingConfig(
            full_config={
                "quant_method": "humming",
                "b_dtype": "int4",
                "weight_scale_group_size": group,
                "a_dtype": None,
            }
        )
    if case == "force_a8":
        monkeypatch.setenv(
            "VLLM_HUMMING_INPUT_QUANT_CONFIG",
            '{"dtype":"float8e4m3","input_quant_mode":"dynamic_token",'
            '"allow_fallback":false}',
        )
        inputs = HummingInputSchema(
            a_dtype="float8e4m3", input_quant_mode="dynamic_token"
        )
    weight = torch.randn(256, 256, device="cuda", dtype=dtype) * 0.125
    bias = torch.randn(256, device="cuda", dtype=dtype) if online else None
    standard = ws.quant_tensor(weight, ws, dtype)
    payload = {"weight": weight} if online else standard
    if bias is not None:
        payload = payload | {"bias": bias}
    layer = _layer(config, dtype, bias=online)
    _load(layer, payload)
    layer.quant_method.process_weights_after_loading(layer)
    kernel = layer.quant_method.kernel
    if online:
        from vllm.model_executor.kernels.linear.humming import NativeHummingLinearKernel
        from vllm.model_inspection import collect_layer_backends

        assert isinstance(kernel, NativeHummingLinearKernel)
        assert any(
            row.kind == "linear" and row.backend == NativeHummingLinearKernel.__name__
            for row in collect_layer_backends(torch.nn.Sequential(layer))
        )
    if case == "force_a8":
        assert layer.quant_method.quant_config.input_schema.a_dtype is None
        layer_config = kernel.humming.layer_config
        assert layer_config.a_dtype == dtypes.float8e4m3
        assert layer_config.input_quant_mode.value == "dynamic_token"
    x = torch.randn(16, 256, device="cuda", dtype=dtype)
    expected = _reference(standard, ws, inputs, dtype, x, bias)
    actual, output_bias = layer(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert output_bias is None


def test_inc_gptq6_real_loader_output(native_humming):
    if not current_platform.has_device_capability(80):
        pytest.skip("Humming with BF16 requires SM80+")

    from humming import ops
    from humming.schema.gptq import GPTQWeightSchema
    from humming.schema.humming import HummingInputSchema

    from vllm.model_executor.layers.quantization.inc.inc import INCConfig
    from vllm.model_executor.utils import kernel_parameters

    codes = (torch.arange(256 * 256, device="cuda").reshape(256, 256) * 13 + 7) % 64
    codes = codes.to(torch.uint8)
    scales = (0.01 + torch.arange(512, device="cuda").reshape(256, 2) % 11 / 256).to(
        torch.bfloat16
    )
    payload = {
        "qweight": ops.pack_weight(codes.clone(), 6).T.contiguous(),
        "scales": scales.T.contiguous(),
        "qzeros": torch.zeros(2, 48, device="cuda", dtype=torch.int32),
        "g_idx": torch.arange(256, device="cuda", dtype=torch.int32) // 128,
    }
    source = GPTQWeightSchema(bits=6, group_size=128, desc_act=False, sym=True)
    source.validate_tensors(payload, 256, 256, torch.bfloat16)
    kwargs = dict(
        shape_n_stacks=[256], shape_k_stacks=[256], param_dtype=torch.bfloat16
    )
    _, standard_codes = source.convert_humming(
        {name: tensor.clone() for name, tensor in payload.items()},
        convert_symmetric_integer=False,
        **kwargs,
    )
    assert torch.equal(
        ops.unpack_weight(standard_codes["weight"], 6, dtype=torch.uint8), codes
    )
    ws, standard = source.convert_humming(
        {name: tensor.clone() for name, tensor in payload.items()}, **kwargs
    )
    layer = _layer(
        INCConfig(
            weight_bits=6,
            group_size=128,
            sym=True,
            packing_format="auto_round:auto_gptq",
        ),
        torch.bfloat16,
    )
    _load(layer, payload)
    before = {
        name: (
            getattr(layer, name),
            getattr(layer, name).weight_loader,
            tuple(
                getattr(getattr(layer, name), attr, None)
                for attr in ("input_dim", "output_dim", "packed_dim")
            ),
        )
        for name in payload
    }
    layer.quant_method.process_weights_after_loading(layer)
    forward = layer.quant_method.kernel.humming
    params = dict(layer.named_parameters(remove_duplicate=False))
    for name, (param, loader, dims) in before.items():
        assert params[name] is param
        assert params[name].weight_loader is loader
        assert (
            tuple(
                getattr(params[name], attr, None)
                for attr in ("input_dim", "output_dim", "packed_dim")
            )
            == dims
        )
    assert forward.tensors["weight"] is kernel_parameters(layer)["weight"]
    assert forward.layer_config.b_dtype.num_bits == 6
    x = torch.randn(16, 256, device="cuda", dtype=torch.bfloat16)
    expected = _reference(standard, ws, HummingInputSchema(), x.dtype, x)
    actual, _ = layer(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    dequantized = (codes.float() - 32) * scales.float().repeat_interleave(128, 1)
    mathematical = x.float() @ dequantized.T
    # Humming's independent GEMM reference uses these default tolerances.
    torch.testing.assert_close(actual.float(), mathematical, rtol=0.01, atol=0.05)


@pytest.mark.parametrize("case", ["static_scales", "fallback", "strict"])
def test_native_humming_linear_scale_and_strict_contract(
    native_humming, monkeypatch, case
):
    if not current_platform.has_device_capability(89):
        pytest.skip("Humming with FP8 E4M3 requires SM89+")
    if (
        case != "static_scales"
        and current_platform.get_device_capability().to_int() not in (89, 90)
    ):
        pytest.skip("this E3M4 fallback contract targets SM89/SM90")
    from humming.schema.humming import HummingInputSchema, HummingWeightSchema

    from vllm.model_executor.layers.quantization.humming import HummingConfig
    from vllm.utils.humming import dtypes

    static = case == "static_scales"
    ws = HummingWeightSchema(
        b_dtype="int4",
        weight_scale_group_size=0,
        weight_scale_2_type="tensor" if static else "none",
    )
    config = HummingConfig(
        full_config={
            "quant_method": "humming",
            "b_dtype": "int4",
            "weight_scale_group_size": 0,
            "weight_scale_2_type": "tensor" if static else "none",
            "a_dtype": "float8e4m3" if static else "float8e3m4",
            "input_quant_mode": "static_tensor" if static else "dynamic_token",
            "allow_fallback": not static,
        }
    )
    standard = ws.quant_tensor(
        torch.randn(256, 256, device="cuda", dtype=torch.bfloat16),
        ws,
        torch.bfloat16,
    )
    if static:
        standard["weight_scale_2"] = torch.tensor(
            [0.75], device="cuda", dtype=torch.float32
        )
        standard["input_scale"] = torch.tensor(
            [0.125], device="cuda", dtype=torch.float32
        )
    layer = _layer(config, torch.bfloat16)
    _load(layer, standard)
    if case == "strict":
        monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", "1")
        with pytest.raises(ValueError, match="No compatible Humming input schema"):
            layer.quant_method.process_weights_after_loading(layer)
        return
    layer.quant_method.process_weights_after_loading(layer)
    forward = layer.quant_method.kernel.humming
    assert forward.layer_config.a_dtype == dtypes.float8e4m3
    inputs = HummingInputSchema(
        a_dtype="float8e4m3",
        input_quant_mode="static_tensor" if static else "dynamic_token",
    )
    x = torch.randn(16, 256, device="cuda", dtype=torch.bfloat16)
    expected = _reference(standard, ws, inputs, x.dtype, x)
    actual, _ = layer(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
