# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.kernels.linear.nvfp4.base import NvFp4LinearLayerConfig
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

if not current_platform.is_rocm():
    pytest.skip("ROCm CDNA4 kernels", allow_module_level=True)

from vllm.platforms.rocm import on_gfx950

pytestmark = pytest.mark.skipif(not on_gfx950(), reason="Requires gfx950")


def test_glimmer_modelopt_dispatch_stays_local():
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptLinearMethod,
        ModelOptMixedPrecisionConfig,
    )
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.models.muse_glimmer.amd import nvfp4 as glimmer

    prefix = "model.layers.0."
    recipes = {"mlp.down_proj": "NVFP4", "self_attn.q_proj": "W4A16_NVFP4"}
    quant = ModelOptMixedPrecisionConfig.from_config(
        {
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "kv_cache_quant_algo": None,
                "exclude_modules": [],
                "group_size": 16,
                "quantized_layers": {
                    prefix + name: {"quant_algo": kind}
                    for name, kind in recipes.items()
                },
            }
        }
    )
    online = OnlineQuantizationConfig(
        QuantizationConfigArgs(targets={"model.layers.*.mlp.*": "mxfp4"})
    )
    quant.online_quantization_config = online
    config = VllmConfig(quant_config=quant)
    local = glimmer.with_glimmer_nvfp4(config)
    assert config.quant_config is quant and local.quant_config is not quant
    assert local.quant_config.online_quantization_config is online
    layer = LinearBase(32, 32, disable_tp=True)
    for name, kind in recipes.items():
        method = local.quant_config.get_quant_method(layer, prefix + name)
        assert isinstance(method, glimmer.ModelOptGlimmerLinearMethod)
        assert (method.akey is None) == (kind == "W4A16_NVFP4")
        original = quant.get_quant_method(layer, prefix + name)
        assert type(original) is ModelOptLinearMethod

    local.kernel_config.linear_backend = "emulation"
    with set_current_vllm_config(local):
        for name in recipes:
            explicit = local.quant_config.get_quant_method(layer, prefix + name)
            assert type(explicit) is ModelOptLinearMethod


def test_glimmer_assistant_requires_matching_recipe(tmp_path):
    from transformers import MuseGlimmerConfig, Qwen3Config

    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.layers.quantization import get_quantization_config
    from vllm.models.muse_glimmer.amd.nvfp4 import with_glimmer_nvfp4

    target = tmp_path / "target"
    draft = tmp_path / "draft"
    MuseGlimmerConfig(architectures=["MuseGlimmerForCausalLM"]).save_pretrained(target)
    Qwen3Config(
        architectures=["DFlash2DraftModel"],
        dflash_config={"block_size": 16, "mask_token_id": 255, "target_layer_ids": [1]},
        quantization_config={
            "quant_method": "modelopt",
            "quant_algo": "W4A16_NVFP4",
            "group_size": 16,
            "kv_cache_quant_algo": None,
            "exclude_modules": [],
        },
    ).save_pretrained(draft)
    config = EngineArgs(
        model=str(target),
        skip_tokenizer_init=True,
        max_model_len=4096,
        speculative_config={
            "method": "dflash",
            "model": str(draft),
            "num_speculative_tokens": 15,
        },
    ).create_engine_config()
    model = config.speculative_config.draft_model_config
    hf = model.hf_config
    quant = hf.quantization_config
    hf.architectures = ["DFlashDraftModel"]
    with_glimmer_nvfp4(config)
    assert model.quantization == "modelopt_fp4"
    hf.architectures = ["DFlash2DraftModel"]
    quant["group_size"] = 32
    with_glimmer_nvfp4(config)
    assert model.quantization == "modelopt_fp4"
    quant["group_size"] = 16
    with_glimmer_nvfp4(config)
    assert model.quantization == "muse_glimmer_dflash2_nvfp4"
    cls = get_quantization_config(model.quantization)
    assert cls.override_quantization_method(quant, None) is None


def _dense_nvfp4_reference(layer, x, bias) -> torch.Tensor:
    """Decode E2M1 nibbles and both scale levels without production helpers."""
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cpu")
    packed = layer.weight.cpu()
    codes = torch.stack([packed & 15, packed >> 4], -1).flatten(1).long()
    weight = levels[codes & 7] * torch.where(codes < 8, 1, -1)
    weight *= (
        layer.weight_scale.cpu().float() * layer.weight_global_scale.cpu()
    ).repeat_interleave(16, dim=-1)
    if not hasattr(layer, "input_global_scale_inv"):
        expected = x.cpu() @ weight.to(x.dtype).T
        return expected if bias is None else expected + bias.cpu()
    blocks = x.cpu().float().reshape(x.shape[0], -1, 16)
    global_scale = layer.input_global_scale_inv.cpu()
    scales = (
        (blocks.abs().amax(-1, keepdim=True) * (1.0 / 6.0) * global_scale)
        .clamp(max=448.0)
        .to(torch.float8_e4m3fn)
        .float()
    )
    inverse = torch.where(scales == 0, 0, global_scale / scales)
    scaled = (blocks * inverse).abs().clamp(max=6.0)
    distances = (scaled.unsqueeze(-1) - levels).abs()
    # E2M1 ties round to the even significand (even encoding).
    nearest_mask = distances == distances.amin(-1, keepdim=True)
    even_mask = nearest_mask & (torch.arange(8, device="cpu") % 2 == 0)
    candidates = torch.where(even_mask.any(-1, keepdim=True), even_mask, nearest_mask)
    nearest = candidates.to(torch.int8).argmax(-1)
    activation = levels[nearest] * blocks.sign() * (scales / global_scale)
    expected = activation.reshape_as(x).to(x.dtype) @ weight.to(x.dtype).T
    if bias is not None:
        expected += bias.cpu()
    return expected


@pytest.mark.parametrize("use_a16", [True, False])
@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 32, 272),
        (7, 47, 272),
        (33, 32, 144),
        (257, 33, 64),
        (513, 31, 272),
        (16, 6656, 512),
        (128, 256, 6656),
    ],
)
def test_glimmer_nvfp4_linear(m: int, n: int, k: int, use_a16: bool):
    from vllm.models.muse_glimmer.amd.nvfp4 import _GlimmerNvFp4Kernel

    kernel = _GlimmerNvFp4Kernel(NvFp4LinearLayerConfig(act_dtype=torch.bfloat16))
    set_random_seed(92)
    layer = torch.nn.Module()
    layer.is_w4a16_nvfp4 = use_a16
    layer.weight = torch.randint(256, (n, k // 2), device="cuda", dtype=torch.uint8)
    # Include zero, subnormal and non-power-of-two E4M3 scales.
    scales = torch.arange(n * (k // 16), device="cuda").reshape(n, -1)
    layer.weight_scale = (scales % 127).byte().view(torch.float8_e4m3fn)
    layer.weight_global_scale = torch.tensor(0.00013, device="cuda")
    if not use_a16:
        layer.input_global_scale_inv = torch.tensor(173.0, device="cuda")
    kernel.process_weights_after_loading(layer)
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    x[:, :16] = 0
    y = kernel.apply_weights(layer, x)
    ref = _dense_nvfp4_reference(layer, x, None)
    # The packed path applies the global scale after FP32 accumulation.
    err = (y.cpu().float() - ref.float()).norm() / ref.float().norm()
    assert err < 0.006

    if m == 1 and use_a16:
        # At a time select one nibble from the first or last block.
        for j in (0, 1, 6, 7, 8, 15, 16, k - 1):
            x.zero_()
            x[0, j] = 1
            torch.testing.assert_close(
                kernel.apply_weights(layer, x).cpu(),
                _dense_nvfp4_reference(layer, x, None),
                atol=0,
                rtol=0,
            )
        # An odd offset cannot be reinterpreted as packed BF16 pairs.
        offset = torch.zeros(k + 1, device="cuda", dtype=x.dtype)[1:].view_as(x)
        offset.copy_(x)
        torch.testing.assert_close(
            kernel.apply_weights(layer, offset).cpu(),
            _dense_nvfp4_reference(layer, x, None),
            atol=0,
            rtol=0,
        )


@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (1, 16384, 144),  # wide output
        (1, 32, 19968),  # down projection
        (1, 32, 33280),  # assistant context projection
        (16, 64, 19968),  # split-K with a partial final block
        (32, 4608, 144),
        (128, 6144, 144),
        (256, 6656, 144),
        (256, 6144, 6656),  # assistant QKV
        (256, 6656, 4096),  # attention output
        (256, 6656, 19968),  # MLP down
        (256, 6656, 33280),  # assistant context
        (384, 32, 272),
        (385, 32, 272),
        (16, 8704, 6656),  # merged Q/K/V/gate with 13 K splits
        (48, 8704, 6656),
        (128, 8704, 6656),
        (512, 8704, 6656),
    ],
)
def test_muse_glimmer_nvfp4_tiles(m: int, n: int, k: int) -> None:
    from vllm.models.muse_glimmer.amd.nvfp4 import _linear

    # Isolate exact nibble and scale selection, including the last column
    # of a partial tile. Each row is a different set of packed weights.
    set_random_seed(17)
    packed = torch.randint(256, (n, k // 2), device="cuda", dtype=torch.uint8)
    scale = torch.randint(127, (n, k // 16), device="cuda", dtype=torch.uint8)
    scale = scale.view(torch.float8_e4m3fn)
    g = torch.tensor(0.00013, device="cuda")
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    x = torch.zeros((m, k), device="cuda", dtype=torch.bfloat16)
    if m == 256:
        # Opposite signs expose a repeated first row tile.
        x[:128, 0] = 1
        x[128:, 0] = -1
        y = _linear(x, packed, scale, g)
        torch.testing.assert_close(y[:128], -y[128:], atol=0, rtol=0)
    for col in (0, 7, 16, k - 1):
        x.zero_()
        x[:, col] = 1
        code = (packed[:, col // 2] >> (4 * (col % 2))) & 15
        value = levels[(code & 7).long()] * torch.where(code < 8, 1, -1)
        expected = (value * scale[:, col // 16].float() * g).bfloat16()
        actual = _linear(x, packed, scale, g)
        torch.testing.assert_close(actual, expected.expand_as(actual), atol=0, rtol=0)
