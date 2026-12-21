# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.import_utils import has_humming

pytestmark = pytest.mark.skipif(
    not (has_humming() and current_platform.is_cuda()),
    reason="requires humming and CUDA",
)


def test_humming_input_quant_compiles_fullgraph():
    """Humming's forward helpers look up `DeviceInfo` on every call; vLLM
    traces them with `fullgraph=True` (vllm-project/humming#147)."""
    import vllm.utils.humming as hm

    weight_schema = hm.HummingWeightSchema(b_dtype="int4", weight_scale_group_size=128)
    input_schema = hm.HummingInputSchema(a_dtype="int8")
    from humming.transform import prepare_layer_config

    config = prepare_layer_config(
        shape_n=256,
        shape_k=256,
        weight_schema=weight_schema,
        input_schema=input_schema,
        torch_dtype=torch.bfloat16,
        device=torch.device("cuda"),
    )
    x = torch.randn(16, 256, dtype=torch.bfloat16, device="cuda")

    def quant(t: torch.Tensor):
        return hm.may_process_input(config, t)

    expected = quant(x)
    actual = torch.compile(quant, fullgraph=True)(x)
    for a, e in zip(actual, expected):
        if e is None:
            assert a is None
        else:
            torch.testing.assert_close(a, e)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_humming_native_linear_compiles_fullgraph(
    default_vllm_config, dist_init, monkeypatch, dtype
):
    """Compile the actual native layer after its real online loading path."""
    min_sm = 80 if dtype == torch.bfloat16 else 75
    if not current_platform.has_device_capability(min_sm):
        pytest.skip(f"Humming with {dtype} requires SM{min_sm}+")

    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.layers.quantization.humming import HummingConfig

    monkeypatch.setenv(
        "VLLM_HUMMING_ONLINE_QUANT_CONFIG", '{"dtype":"int4","group_size":0}'
    )
    monkeypatch.delenv("VLLM_HUMMING_INPUT_QUANT_CONFIG", raising=False)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setenv("VLLM_HUMMING_USE_F16_ACCUM", "0")
    with torch.device("cuda"):
        layer = ReplicatedLinear(
            256,
            256,
            bias=False,
            params_dtype=dtype,
            quant_config=HummingConfig(),
            prefix="model.layers.0.mlp.up_proj",
            return_bias=False,
        )
        weight = torch.randn(256, 256, dtype=dtype)
        layer.weight.weight_loader(layer.weight, weight)
    layer.quant_method.process_weights_after_loading(layer)
    forward = layer.quant_method.kernel.humming
    locks_ptr = forward.locks.data_ptr()
    compiled = torch.compile(layer, fullgraph=True)
    for seed in (17, 19):
        generator = torch.Generator(device="cuda").manual_seed(seed)
        x = torch.randn(16, 256, dtype=dtype, device="cuda", generator=generator)
        expected = layer(x)
        actual = compiled(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert layer.quant_method.kernel.humming is forward
    assert forward.locks.data_ptr() == locks_ptr
