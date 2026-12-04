# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVFP4 W4A4 quantization of the Gemma 4 MTP drafter's body after loading."""

from types import SimpleNamespace

import pytest
import torch

from vllm.config.speculative import _METHOD_SPECIFIC_OPTIONS, SpeculativeConfig
from vllm.model_executor.kernels.linear.nvfp4.base import NvFp4LinearLayerConfig
from vllm.model_executor.kernels.linear.nvfp4.emulation import (
    EmulationNvFp4LinearKernel,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization.online import nvfp4 as online_nvfp4
from vllm.model_executor.layers.quantization.online.nvfp4 import (
    NVFP4_UNIT_SCALE_AMAX,
    Nvfp4LoadedLinearMethod,
    quantize_loaded_linear_nvfp4,
)
from vllm.model_executor.layers.quantization.utils import nvfp4_emulation_utils
from vllm.model_executor.models.gemma4_mtp import Gemma4MTP
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.gemma4.config import Gemma4MTPSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig

requires_sm100 = pytest.mark.skipif(
    not (
        current_platform.is_cuda() and current_platform.is_device_capability_family(100)
    ),
    reason="NVFP4 W4A4 needs an SM100 GPU",
)

# The drafter's linear shapes (input, output): q_proj on sliding layers and
# gate_up_proj, o_proj and down_proj, o_proj on the full layer, pre_projection
# and post_projection.
DRAFTER_SHAPES = [
    (1024, 8192),
    (1024, 16384),
    (8192, 1024),
    (16384, 1024),
    (10752, 1024),
    (1024, 5376),
]


def _linear(cls, input_size: int, output_size: int, device: str, seed: int = 0):
    if cls is MergedColumnParallelLinear:
        layer = cls(input_size, [output_size // 2] * 2, bias=False, disable_tp=True)
    else:
        layer = cls(input_size, output_size, bias=False, disable_tp=True)
    gen = torch.Generator().manual_seed(seed)
    weight = torch.randn(layer.weight.shape, generator=gen) * 0.02
    layer.weight.data.copy_(weight)
    return layer.to(device, torch.bfloat16)


def _rel_err(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out.float() - ref.float()).norm() / ref.float().norm()).item()


def test_option_is_gemma4_mtp_only():
    assert "draft_body_quantization" in _METHOD_SPECIFIC_OPTIONS
    assert "draft_body_quantization" in Gemma4MTPSpeculatorConfig.supported_options
    assert "draft_body_quantization" not in MTPSpeculatorConfig.supported_options
    fields = SpeculativeConfig.__dataclass_fields__
    assert fields["draft_body_quantization"].default is None


@pytest.mark.parametrize("quantization", [None, "nvfp4"])
def test_hash_factors_change_only_when_set(quantization):
    hf_config = SimpleNamespace(index_share_for_mtp_iteration=False)
    spec = SimpleNamespace(
        draft_model_config=SimpleNamespace(hf_config=hf_config),
        draft_body_quantization=quantization,
    )
    config = object.__new__(Gemma4MTPSpeculatorConfig)
    config.spec_config = spec
    factors = config.hash_factors()
    base = MTPSpeculatorConfig.hash_factors(config)
    if quantization is None:
        assert factors == base
    else:
        assert factors == [*base, ("draft_body_quantization", "nvfp4")]


def test_body_linears_are_the_predictors_linears(default_vllm_config, dist_init):
    """The heads (lm_head, centroids) sit outside `model` and stay unquantized."""
    model = torch.nn.Module()
    model.embed_tokens = torch.nn.Embedding(4, 16)
    model.pre_projection = _linear(ColumnParallelLinear, 32, 16, "cpu")
    model.layer = torch.nn.Module()
    model.layer.q_proj = _linear(ColumnParallelLinear, 16, 16, "cpu")
    model.layer.norm = torch.nn.LayerNorm(16)
    drafter = SimpleNamespace(model=model, lm_head=torch.nn.Linear(16, 4))
    assert list(Gemma4MTP.body_linears(drafter)) == ["pre_projection", "layer.q_proj"]


@pytest.mark.parametrize(
    "cls", [ColumnParallelLinear, MergedColumnParallelLinear, RowParallelLinear]
)
def test_quantize_replaces_layer_in_place(
    default_vllm_config, dist_init, monkeypatch, cls
):
    # The emulation kernel runs anywhere; SM100 picks a W4A4 GEMM.
    monkeypatch.setattr(
        online_nvfp4,
        "init_nvfp4_linear_kernel",
        lambda: EmulationNvFp4LinearKernel(NvFp4LinearLayerConfig()),
    )
    # The emulation picks its Triton path from the platform, not the tensors'
    # device; these tensors are on the CPU.
    monkeypatch.setattr(
        nvfp4_emulation_utils.current_platform, "is_cuda_alike", lambda: False
    )
    layer = _linear(cls, 256, 512, "cpu")
    x = torch.randn(8, 256, dtype=torch.bfloat16)
    ref = torch.nn.functional.linear(x, layer.weight)
    loader = layer.weight.weight_loader

    quantize_loaded_linear_nvfp4(layer, input_amax=64.0)

    assert isinstance(layer.quant_method, Nvfp4LoadedLinearMethod)
    assert loader is not None
    assert layer.weight.dtype == torch.uint8
    assert layer.weight.shape == (512, 128)
    assert layer.weight.untyped_storage().nbytes() == layer.weight.numel()
    assert layer.weight_scale.dtype == torch.float8_e4m3fn
    assert layer.weight_scale.shape == (512, 16)
    assert layer.weight_global_scale.shape == ()
    torch.testing.assert_close(
        layer.input_global_scale, torch.tensor(64.0 / NVFP4_UNIT_SCALE_AMAX)
    )
    torch.testing.assert_close(
        layer.input_global_scale_inv, 1.0 / layer.input_global_scale
    )
    torch.testing.assert_close(
        layer.alpha, layer.input_global_scale * layer.weight_global_scale
    )
    assert not any(hasattr(p, "weight_loader") for p in layer.parameters())
    out, _ = layer(x)
    assert out.shape == ref.shape
    assert _rel_err(out, ref) < 0.15

    with pytest.raises(ValueError, match="unquantized fp16/bf16 linear"):
        quantize_loaded_linear_nvfp4(layer, input_amax=64.0)


@pytest.mark.parametrize("bad_amax", [0.0, -1.0, float("nan"), float("inf")])
def test_rejects_invalid_input_amax(bad_amax):
    with pytest.raises(ValueError, match="input_amax must be positive and finite"):
        Nvfp4LoadedLinearMethod(bad_amax)


def test_rejects_unaligned_k(default_vllm_config, dist_init):
    layer = _linear(ColumnParallelLinear, 24, 32, "cpu")
    with pytest.raises(ValueError, match="divisible by 16"):
        quantize_loaded_linear_nvfp4(layer, NVFP4_UNIT_SCALE_AMAX)


def test_rejects_quantized_layer(default_vllm_config, dist_init):
    layer = _linear(ColumnParallelLinear, 64, 64, "cpu")
    layer.quant_method = SimpleNamespace()
    with pytest.raises(ValueError, match="unquantized fp16/bf16 linear"):
        quantize_loaded_linear_nvfp4(layer, NVFP4_UNIT_SCALE_AMAX)


def test_layerwise_reload_skips_quantized_layer(
    default_vllm_config, dist_init, monkeypatch
):
    """After in-place quantization, a layerwise reload round-trip restores the
    NVFP4 tensors unchanged without re-running weight processing."""
    from vllm.model_executor.model_loader.reload.layerwise import (
        finalize_layerwise_reload,
        initialize_layerwise_reload,
        max_layer_reload_bytes,
        record_metadata_for_reloading,
    )

    monkeypatch.setattr(
        online_nvfp4,
        "init_nvfp4_linear_kernel",
        lambda: EmulationNvFp4LinearKernel(NvFp4LinearLayerConfig()),
    )
    model = torch.nn.Module()
    model.proj = _linear(ColumnParallelLinear, 64, 64, "cpu")
    record_metadata_for_reloading(model)

    quantize_loaded_linear_nvfp4(model.proj, NVFP4_UNIT_SCALE_AMAX)
    before = {
        name: param.clone()
        for name, param in model.proj.named_parameters(recurse=False)
    }

    def fail(*args, **kwargs):
        raise AssertionError("quantized layer was re-processed on reload")

    monkeypatch.setattr(model.proj.quant_method, "process_weights_after_loading", fail)

    assert max_layer_reload_bytes(model) == 0
    initialize_layerwise_reload(model)
    finalize_layerwise_reload(model, None)

    after = dict(model.proj.named_parameters(recurse=False))
    assert after.keys() == before.keys()
    for name, tensor in before.items():
        assert torch.equal(after[name], tensor), name


def test_quantize_body_rejects_unknown_and_non_sm100(monkeypatch):
    from vllm.model_executor.models import gemma4_mtp

    drafter = SimpleNamespace()
    with pytest.raises(ValueError, match="Unknown draft body quantization"):
        Gemma4MTP.quantize_body(drafter, "fp8")  # type: ignore[arg-type]

    monkeypatch.setattr(gemma4_mtp.current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(
        gemma4_mtp.current_platform, "is_device_capability_family", lambda cap: True
    )
    with pytest.raises(ValueError, match="needs an SM100 GPU"):
        Gemma4MTP.quantize_body(drafter, "nvfp4")


def test_worker_rejects_draft_weight_updates_with_body_quantization():
    from contextlib import ExitStack

    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu_worker import Worker

    worker = object.__new__(Worker)
    spec = SimpleNamespace(
        draft_model_config=object(),
        draft_body_quantization="nvfp4",
    )
    worker.vllm_config = VllmConfig()
    worker.vllm_config.speculative_config = spec  # type: ignore[assignment]
    worker.speculative_config = spec  # type: ignore[assignment]
    worker.weight_transfer_engine = SimpleNamespace(
        supports_draft_weight_update=True,
    )
    worker.model_runner = SimpleNamespace(get_draft_model=lambda: object())
    worker._weight_update_active = False
    worker._incomplete_weight_updates = set()
    worker._kv_cache_reclaimable = False
    worker._weight_update_kv_cache_loan = ExitStack()

    assert worker.supports_draft_weight_updates() is False
    with pytest.raises(RuntimeError, match="draft_body_quantization"):
        worker.start_draft_weight_update()


@requires_sm100
@pytest.mark.parametrize(("input_size", "output_size"), DRAFTER_SHAPES)
@pytest.mark.parametrize("num_tokens", [1, 8])
def test_w4a4_tracks_bf16_at_drafter_shapes(
    default_vllm_config, dist_init, input_size, output_size, num_tokens
):
    layer = _linear(RowParallelLinear, input_size, output_size, "cuda")
    x = torch.randn(num_tokens, input_size, device="cuda", dtype=torch.bfloat16)
    ref = torch.nn.functional.linear(x, layer.weight)
    quantize_loaded_linear_nvfp4(layer, NVFP4_UNIT_SCALE_AMAX)
    out, _ = layer(x)
    assert out.shape == ref.shape
    assert torch.isfinite(out).all()
    # NVFP4 rounds both operands: about 10% relative error on Gaussian data.
    assert _rel_err(out, ref) < 0.16


@requires_sm100
@pytest.mark.parametrize("input_amax", [NVFP4_UNIT_SCALE_AMAX, 64.0])
def test_w4a4_matches_emulation(default_vllm_config, dist_init, input_amax):
    """The SM100 kernel computes the GEMM the emulated NVFP4 operands define."""
    layer = _linear(RowParallelLinear, 1024, 4096, "cuda")
    quantize_loaded_linear_nvfp4(layer, input_amax)
    reference = _linear(RowParallelLinear, 1024, 4096, "cuda")
    original = online_nvfp4.init_nvfp4_linear_kernel
    try:
        online_nvfp4.init_nvfp4_linear_kernel = lambda: EmulationNvFp4LinearKernel(
            NvFp4LinearLayerConfig()
        )
        quantize_loaded_linear_nvfp4(reference, input_amax)
    finally:
        online_nvfp4.init_nvfp4_linear_kernel = original
    x = torch.randn(8, 1024, device="cuda", dtype=torch.bfloat16)
    assert _rel_err(layer(x)[0], reference(x)[0]) < 0.01


@requires_sm100
def test_w4a4_replays_in_cuda_graph(default_vllm_config, dist_init):
    layer = _linear(MergedColumnParallelLinear, 1024, 16384, "cuda")
    quantize_loaded_linear_nvfp4(layer, NVFP4_UNIT_SCALE_AMAX)
    x = torch.randn(4, 1024, device="cuda", dtype=torch.bfloat16)
    layer(x)  # compiles and loads the kernel outside capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, _ = layer(x)
    for seed in range(3):
        torch.manual_seed(seed)
        x.copy_(torch.randn_like(x))
        graph.replay()
        torch.testing.assert_close(out, layer(x)[0], rtol=0, atol=0)


@requires_sm100
def test_mlp_fuses_geglu_into_down_proj_quant(default_vllm_config, dist_init):
    """The quantized down_proj advertises its NVFP4 input, so Gemma4MLP runs
    GeGLU and its quantization in one kernel, as unfused would compute."""
    from vllm.model_executor.models.gemma4 import Gemma4MLP

    torch.manual_seed(0)
    mlp = Gemma4MLP(1024, 8192, "gelu_pytorch_tanh", prefix="mlp")
    for linear in (mlp.gate_up_proj, mlp.down_proj):
        linear.weight.data.normal_(0, 0.02)
    mlp = mlp.to("cuda", torch.bfloat16)
    x = torch.randn(4, 1024, device="cuda", dtype=torch.bfloat16)
    ref = mlp(x)
    for linear in (mlp.gate_up_proj, mlp.down_proj):
        quantize_loaded_linear_nvfp4(linear, NVFP4_UNIT_SCALE_AMAX)
    assert mlp.down_proj._input_quant_key is not None
    fused = mlp(x)
    del mlp.down_proj._input_quant_key
    unfused = mlp(x)
    assert _rel_err(fused, unfused) < 0.05
    assert _rel_err(fused, ref) < 0.25
