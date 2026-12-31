# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.config_utils import create_test_vllm_config
from vllm.model_executor.kernels.linear.nvfp4.base import NvFp4LinearLayerConfig
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

if not current_platform.is_rocm():
    pytest.skip("ROCm CDNA4 kernels", allow_module_level=True)

from vllm.platforms.rocm import on_gfx950

pytestmark = pytest.mark.skipif(not on_gfx950(), reason="Requires gfx950")


def test_glimmer_modelopt_dispatch_stays_local(dist_init, monkeypatch):
    from vllm._aiter_ops import rocm_aiter_ops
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
    others = ("lm_head", "vision_encoder.transformer.0.mlp.c_fc")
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
                }
                | {name: {"quant_algo": "W4A16_NVFP4"} for name in others},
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

    # "aiter" adds AITER's MXFP8 GEMM for long prefills of the target
    local.kernel_config.linear_backend = "auto"
    local.kernel_config.linear_backend_per_quant = {"nvfp4_w4a16": "aiter"}
    name = "self_attn.q_proj"
    try:
        with monkeypatch.context() as m, set_current_vllm_config(local):
            m.setenv("VLLM_ROCM_USE_AITER", "0")
            rocm_aiter_ops.refresh_env_variables()
            with pytest.raises(ValueError, match="requires setting"):
                local.quant_config.get_quant_method(layer, prefix + name)
            m.setenv("VLLM_ROCM_USE_AITER", "1")
            rocm_aiter_ops.refresh_env_variables()
            for name, kind in recipes.items():
                method = local.quant_config.get_quant_method(layer, prefix + name)
                assert isinstance(method, glimmer.ModelOptGlimmerLinearMethod)
                method.create_weights(
                    LinearBase(32, 32, disable_tp=True),
                    *(32, [32], 32, 32, torch.bfloat16),
                    weight_loader=None,
                )
                assert method.kernel.mxfp8_prefill == (kind == "W4A16_NVFP4")
                original = quant.get_quant_method(layer, prefix + name)
                assert not glimmer._glimmer_method(original).mxfp8_prefill
            for name in others:
                method = local.quant_config.get_quant_method(layer, name)
                assert isinstance(method, glimmer.ModelOptGlimmerLinearMethod)
                assert not method.mxfp8_prefill
    finally:
        rocm_aiter_ops.refresh_env_variables()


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
    for col in (0, 7, 16, k - 1):
        x.zero_()
        x[:, col] = 1
        code = (packed[:, col // 2] >> (4 * (col % 2))) & 15
        value = levels[(code & 7).long()] * torch.where(code < 8, 1, -1)
        expected = (value * scale[:, col // 16].float() * g).bfloat16()
        actual = _linear(x, packed, scale, g)
        torch.testing.assert_close(actual, expected.expand_as(actual), atol=0, rtol=0)


def _packed_layer(n: int, k: int, seed: int, packs: bool = True, **kernel_args):
    """A linear of random packed weights after loading, and the checkpoint's
    weight, scales and global scale."""
    from vllm.models.muse_glimmer.amd.nvfp4 import _GlimmerNvFp4Kernel

    set_random_seed(seed)
    layer = torch.nn.Module()
    layer.is_w4a16_nvfp4 = True
    w = torch.randint(256, (n, k // 2), device="cuda", dtype=torch.uint8)
    # Every finite scale, zero and subnormal ones included
    s = torch.randint(127, (n, k // 16), device="cuda", dtype=torch.uint8)
    s = s.view(torch.float8_e4m3fn)
    g = torch.tensor(0.00013, device="cuda")
    layer.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(s, requires_grad=False)
    layer.weight_global_scale = g
    config = NvFp4LinearLayerConfig(act_dtype=torch.bfloat16)
    kernel = _GlimmerNvFp4Kernel(config, **kernel_args)
    kernel.process_weights_after_loading(layer)
    assert (layer.weight_scale_packed is not None) == packs
    assert torch.equal(layer.weight, w) != packs
    return kernel, layer, (w, s, g)


@pytest.mark.parametrize(
    "n,k",
    [(39936, 6656), (6656, 19968), (8704, 6656), (6656, 4096), (202048, 6656)],
)
def test_muse_glimmer_packed_weight(n: int, k: int) -> None:
    """The target's weight shapes: the HIP kernel against the FP32 product, and
    the Triton kernels on the packed weight against the checkpoint's order."""
    from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
        dequantize_to_dtype,
    )
    from vllm.models.muse_glimmer.amd import decode_gemm
    from vllm.models.muse_glimmer.amd.nvfp4 import _linear

    kernel, layer, stock = _packed_layer(n, k, 3)
    dense = dequantize_to_dtype(*stock, torch.float32, swizzle=False)
    most = decode_gemm.SHAPES[n, k][2]
    for m in (1, 2, 13, 16, 17, 32, 33, 64, 200, 385, 513):
        # Rows of very different sizes: the kernel scales each to FP16
        size = torch.logspace(-12, 12, m, device="cuda")[:, None]
        x = (torch.randn(m, k, device="cuda", dtype=torch.float32) * size).bfloat16()
        y = kernel.apply_weights(layer, x)
        expected = _linear(x, *stock)
        if m > most:
            assert torch.equal(y, expected)
            continue
        packed = layer.weight, layer.weight_scale_packed, layer.weight_global_scale
        assert torch.equal(y, decode_gemm.decode_gemm(x, *packed))
        ref = x.float() @ dense.T
        norm = ref.norm(dim=1)
        err = (y.float() - ref).norm(dim=1) / norm
        assert (err <= 1.02 * (expected.float() - ref).norm(dim=1) / norm).all()
    # A counter that kept growing would lose count of the parts at 2^32
    space = decode_gemm._workspace(n, k, x.device)
    assert space is None or not space.arrived.any()


@pytest.mark.parametrize(
    "n,k", [(39936, 6656), (6656, 19968), (8704, 6656), (6656, 4096)]
)
def test_muse_glimmer_mxfp8_prefill(n: int, k: int) -> None:
    """Long prefills give the bits of AITER's MXFP8 GEMM on the weight that
    vLLM's quantizer makes, with no FP4 rounding of the activations before it."""
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
        dequantize_to_dtype,
    )
    from vllm.models.muse_glimmer.amd.nvfp4 import _MXFP8_ROWS, _linear

    kernel, layer, stock = _packed_layer(n, k, 5, mxfp8_prefill=True)
    dense = dequantize_to_dtype(*stock, torch.float32, swizzle=False)
    wq, ws = mxfp8_e4m3_quantize(dense.bfloat16())
    wq = rocm_aiter_ops.shuffle_weight(wq)
    e8m0 = torch.float8_e8m0fnu
    for m in (_MXFP8_ROWS, 7001):
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        xq, xs = mxfp8_e4m3_quantize(x)
        expected = rocm_aiter_ops.gemm_a8w8_blockscale_bpreshuffle(
            xq, wq, xs.view(e8m0), ws.view(e8m0), torch.bfloat16
        )
        y = kernel.apply_weights(layer, x)
        assert torch.equal(y, expected)
        ref = x.float() @ dense.T
        assert (y.float() - ref).norm() < 0.05 * ref.norm()
        layer.is_w4a16_nvfp4 = False
        assert torch.equal(kernel.apply_weights(layer, x), expected)
        layer.is_w4a16_nvfp4 = True
    kernel.mxfp8_prefill = False  # as on a server without the option
    assert torch.equal(kernel.apply_weights(layer, x), _linear(x, *stock))
    kernel.mxfp8_prefill = True
    x = x[: _MXFP8_ROWS - 1]
    assert torch.equal(kernel.apply_weights(layer, x), _linear(x, *stock))


@pytest.mark.parametrize("update", ["none", "transfer", "sleep"])
def test_muse_glimmer_weight_that_can_change_while_serving(update: str) -> None:
    """An update can leave the weight out and still run post-load processing on
    it, so the weight stays in the checkpoint's order."""
    from vllm.config import WeightTransferConfig, set_current_vllm_config

    kept = ["draft.*"] if update == "sleep" else []
    config = create_test_vllm_config(
        model_config_kwargs={"sleep_preserve_parameter_names": kept},
        weight_transfer_config=WeightTransferConfig() if update == "transfer" else None,
    )
    packs = update == "none"
    with set_current_vllm_config(config):
        kernel, layer, (w, _, _) = _packed_layer(6656, 4096, 3, packs)
    if not packs:
        kernel.process_weights_after_loading(layer)
        assert torch.equal(layer.weight, w)


@pytest.mark.parametrize("checkpoint_format", [True, False])
def test_muse_glimmer_packed_weight_reload(checkpoint_format: bool) -> None:
    """A reload writes the checkpoint's or the kernels' order into the same
    storage; captured graphs keep the addresses of all parameters."""
    kernel, layer, _ = _packed_layer(6656, 4096, 3)
    _, new, (w, s, g) = _packed_layer(6656, 4096, 4)
    held = {name: p.data_ptr() for name, p in layer.named_parameters()}
    if checkpoint_format:
        layer.weight.data.copy_(w)
        layer.weight_scale.data.copy_(s)
        kernel.process_weights_after_loading(layer)
    else:
        for name, p in new.named_parameters():
            layer.get_parameter(name).copy_(p)
    assert held == {name: p.data_ptr() for name, p in layer.named_parameters()}
    for m in (16, 48, 513):
        x = torch.randn(m, 4096, device="cuda", dtype=torch.bfloat16)
        assert torch.equal(kernel.apply_weights(layer, x), kernel.apply_weights(new, x))
