# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for NVFP4 linear kernel selection, including
`quantization_config.linear.phase` on b12x (CPU-only)."""

import operator

import pytest
import torch

import vllm.model_executor.kernels.linear as linear_mod
from tests.kernels.utils import DEFAULT_OPCHECK_TEST_UTILS, opcheck
from tests.quantization.utils import quant_config_args, quant_spec
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.config.multimodal import MultiModalConfig
from vllm.model_executor.kernels.linear import (
    _POSSIBLE_NVFP4_KERNELS,
    B12xNvFp4W4A16LinearKernel,
    CutlassNvFp4LinearKernel,
    FlashInferB12xNvFp4LinearKernel,
    FlashInferCuteDslNvFp4W4A16LinearKernel,
    FlashInferCutlassNvFp4LinearKernel,
    MarlinNvFp4LinearKernel,
    NvFp4LinearLayerConfig,
    init_nvfp4_linear_kernel,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability, PlatformEnum

# W4A4 kernels that run on SM120/121, where the head of the list is gated to
# sm_10x and selection falls through to whatever follows.
W4A4_KERNELS_ON_SM12X = (
    FlashInferCutlassNvFp4LinearKernel,
    FlashInferB12xNvFp4LinearKernel,
    CutlassNvFp4LinearKernel,
)


@pytest.mark.parametrize("w4a4_kernel", W4A4_KERNELS_ON_SM12X)
def test_w4a16_kernel_does_not_precede_w4a4_kernels(w4a4_kernel):
    candidates = _POSSIBLE_NVFP4_KERNELS[PlatformEnum.CUDA]
    w4a16_index = candidates.index(FlashInferCuteDslNvFp4W4A16LinearKernel)
    assert candidates.index(w4a4_kernel) < w4a16_index, (
        f"{w4a4_kernel.__name__} must be preferred over "
        f"{FlashInferCuteDslNvFp4W4A16LinearKernel.__name__}"
    )


# ---- quantization_config.linear.phase ---------------------------------------

_CUTOFF = 64
_PHASE = {"prefill": "nvfp4_per_tensor_dynamic", "max_decode_tokens": _CUTOFF}


def _phase_config() -> VllmConfig:
    """A BF16 config with an NVFP4 phase at `_CUTOFF` rows, on the edges the
    phase accepts: CUDA graphs up to the cutoff and a token budget one above."""
    model_config = ModelConfig(
        "facebook/opt-125m",
        dtype="bfloat16",
        quantization_config=quant_config_args(linear={"phase": _PHASE}),
    )
    config = VllmConfig(model_config=model_config)
    config.compilation_config.cudagraph_capture_sizes = [1, 8, _CUTOFF]
    config.scheduler_config.max_num_batched_tokens = _CUTOFF + 1
    return config


def _select_as_on_cuda(monkeypatch, b12x_supported: bool) -> None:
    """Select from the CUDA kernel list as on an SM121 GPU that supports only
    the CUTLASS W4A4 and Marlin kernels, plus b12x W4A16 if `b12x_supported`."""
    monkeypatch.setattr(linear_mod.current_platform, "_enum", PlatformEnum.CUDA)
    monkeypatch.setattr(
        linear_mod.current_platform,
        "get_device_capability",
        lambda device_id=0: DeviceCapability(12, 1),
    )
    supported = {CutlassNvFp4LinearKernel, MarlinNvFp4LinearKernel}
    if b12x_supported:
        supported.add(B12xNvFp4W4A16LinearKernel)
    for kernel_cls in _POSSIBLE_NVFP4_KERNELS[PlatformEnum.CUDA]:
        result = (True, None) if kernel_cls in supported else (False, "unsupported")
        monkeypatch.setattr(
            kernel_cls,
            "is_supported",
            classmethod(lambda cls, cc=None, result=result: result),
        )


def test_w4a16_phase_selects_b12x(monkeypatch):
    """The auto backend forces Marlin for W4A16 linears on SM121, which cannot
    serve the phase, so a phase selects b12x instead."""
    unset, config = VllmConfig(), _phase_config()
    _select_as_on_cuda(monkeypatch, b12x_supported=True)
    with set_current_vllm_config(unset):
        assert type(init_nvfp4_linear_kernel(use_a16=True)) is MarlinNvFp4LinearKernel
    with set_current_vllm_config(config):
        kernel = init_nvfp4_linear_kernel(use_a16=True)
    assert type(kernel) is B12xNvFp4W4A16LinearKernel
    assert kernel.config.phase == quant_spec(phase=_PHASE).phase


def test_w4a4_keeps_its_kernel_with_a_phase(
    monkeypatch, caplog_vllm, disable_log_dedup
):
    """W4A4 layers keep their calibrated activation scales."""
    unset, config = VllmConfig(), _phase_config()
    _select_as_on_cuda(monkeypatch, b12x_supported=True)
    with set_current_vllm_config(unset):
        expected = type(init_nvfp4_linear_kernel())
    with set_current_vllm_config(config):
        kernel = init_nvfp4_linear_kernel()
    assert expected is CutlassNvFp4LinearKernel
    assert type(kernel) is expected
    assert kernel.config.phase is None
    assert "applies only to NVFP4 W4A16 linears; NVFP4 W4A4" in caplog_vllm.text


def test_marlin_can_implement_rejects_a_phase():
    """Marlin's capability check matches its constructor, so a caller that
    picks Marlin directly can skip a projection with a phase."""
    phase_config = NvFp4LinearLayerConfig(phase=quant_spec(phase=_PHASE).phase)
    ok, reason = MarlinNvFp4LinearKernel.can_implement(phase_config)
    assert not ok
    assert "cannot serve quantization_config.linear.phase" in (reason or "")
    unset = NvFp4LinearLayerConfig()
    assert MarlinNvFp4LinearKernel.can_implement(unset) == (True, None)


def test_w4a16_phase_without_b12x_fails_selection(monkeypatch):
    """Without b12x selection fails, and a kernel built outside selection
    refuses the phase instead of dropping it."""
    config = _phase_config()
    _select_as_on_cuda(monkeypatch, b12x_supported=False)
    with (
        set_current_vllm_config(config),
        pytest.raises(ValueError, match="Marlin.*cannot serve .*linear.phase"),
    ):
        init_nvfp4_linear_kernel(use_a16=True)
    layer_config = NvFp4LinearLayerConfig(phase=quant_spec(phase=_PHASE).phase)
    with pytest.raises(ValueError, match="Marlin.*cannot serve .*linear.phase"):
        MarlinNvFp4LinearKernel(layer_config)


@pytest.mark.parametrize(
    ("setting", "value", "match"),
    [
        (
            "compilation_config.cudagraph_capture_sizes",
            [1, _CUTOFF + 1],
            f"raise max_decode_tokens to at least {_CUTOFF + 1}",
        ),
        (
            "compilation_config.decoder_replay_cudagraph_capture_sizes",
            [_CUTOFF + 1],
            f"raise max_decode_tokens to at least {_CUTOFF + 1}",
        ),
        (
            "scheduler_config.max_num_batched_tokens",
            _CUTOFF,
            f"not below the scheduler's token budget {_CUTOFF}",
        ),
        ("model_config.dtype", torch.float16, "needs BF16 activations"),
        ("parallel_config.data_parallel_size", 2, "data parallelism"),
        ("parallel_config.enable_elastic_ep", True, "elastic EP"),
        ("parallel_config.prefill_context_parallel_size", 2, "prefill context"),
        ("compilation_config.cudagraph_mm_encoder", True, "encoder CUDA graphs"),
        ("model_config.enable_prompt_embeds", True, "prompt embeddings"),
        (
            "model_config.multimodal_config",
            MultiModalConfig(enable_mm_embeds=True),
            "multimodal embeddings",
        ),
        ("VLLM_BATCH_INVARIANT", "1", "VLLM_BATCH_INVARIANT"),
    ],
)
def test_w4a16_phase_rejects_config(monkeypatch, setting, value, match):
    """Calls above the cutoff share one activation scale, so selection fails
    where padding rows or client-supplied embeddings could set it. It also
    fails where no call is above the cutoff, for FP16 models and under batch
    invariance."""
    config = _phase_config()
    if setting.startswith("VLLM_"):
        monkeypatch.setenv(setting, value)
    else:
        owner, name = setting.rsplit(".", 1)
        setattr(operator.attrgetter(owner)(config), name, value)
    _select_as_on_cuda(monkeypatch, b12x_supported=True)
    with set_current_vllm_config(config), pytest.raises(ValueError, match=match):
        init_nvfp4_linear_kernel(use_a16=True)


@pytest.mark.parametrize("rows", [_CUTOFF, _CUTOFF + 1])
def test_b12x_nvfp4_phase_scale_only_above_cutoff(monkeypatch, rows):
    """b12x runs calls of up to `max_decode_tokens` rows in A16 without reading
    their activation scale, so those must not pay for its reduction."""
    scale_op = torch.ops.vllm.b12x_nvfp4_activation_global_scale
    x = torch.randn(rows, 32, device=current_platform.device_type)
    if rows > _CUTOFF:
        opcheck(scale_op, (x, _CUTOFF))
        torch.testing.assert_close(scale_op(x, _CUTOFF), 6.0 * 448.0 / x.abs().max())
        return
    # The A16 scale is uninitialized, so skip opcheck's output comparison.
    opcheck(scale_op, (x, _CUTOFF), test_utils=DEFAULT_OPCHECK_TEST_UTILS)

    def reduction(*args, **kwargs):
        pytest.fail("a call up to the cutoff computed an activation scale")

    monkeypatch.setattr(torch.linalg, "vector_norm", reduction)
    scale = scale_op(x, _CUTOFF)
    assert scale.shape == () and scale.dtype == torch.float32
