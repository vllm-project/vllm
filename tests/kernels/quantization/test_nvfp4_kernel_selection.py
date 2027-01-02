# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for NVFP4 linear kernel selection (CPU-only)."""

import json
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import pytest
import torch
from compressed_tensors.transform import TransformArgs, TransformScheme

from vllm.model_executor.kernels.linear import (
    _POSSIBLE_NVFP4_KERNELS,
    CutlassNvFp4LinearKernel,
    FlashInferB12xNvFp4LinearKernel,
    FlashInferCuteDslNvFp4W4A16LinearKernel,
    FlashInferCutlassNvFp4LinearKernel,
    HummingHadamardNvFp4LinearKernel,
    HummingNvFp4LinearKernel,
    MarlinNvFp4LinearKernel,
    init_nvfp4_linear_kernel,
)
from vllm.model_executor.kernels.linear.nvfp4 import humming as humming_module
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsW4A4Fp4,
)
from vllm.model_executor.layers.quantization.compressed_tensors.transform.schemes.linear_humming_nvfp4 import (  # noqa: E501
    is_humming_hadamard_fp4_scheme,
)
from vllm.model_executor.layers.quantization.compressed_tensors.transform.utils import (  # noqa: E501
    TransformTuple,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp8Dynamic,
    kNvfp4Dynamic,
    kNvfp4DynamicToken,
)
from vllm.platforms.interface import DeviceCapability, PlatformEnum

pytestmark = pytest.mark.cpu_test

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


@contextmanager
def _cuda_selection(capability: int = 100):
    """Select as on a CUDA GPU where only CUTLASS (W4A4) and Marlin (W4A16)
    are supported, so the requested activation scheme decides the kernel."""
    registry = [CutlassNvFp4LinearKernel, MarlinNvFp4LinearKernel]
    with (
        patch.dict(
            _POSSIBLE_NVFP4_KERNELS,
            {PlatformEnum.CUDA: [*registry, HummingNvFp4LinearKernel]},
        ),
        patch("vllm.model_executor.kernels.linear.current_platform") as platform,
        patch(
            "vllm.platforms.current_platform.get_device_capability",
            return_value=DeviceCapability(capability // 10, capability % 10),
        ),
        # Skipped by the W4A16 auto preference on SM100.
        patch.object(
            FlashInferCuteDslNvFp4W4A16LinearKernel,
            "is_supported",
            return_value=(False, "patched"),
        ),
        ExitStack() as stack,
    ):
        for kernel_cls in registry:
            stack.enter_context(
                patch.object(kernel_cls, "is_supported", return_value=(True, None))
            )
        platform._enum = PlatformEnum.CUDA
        platform.get_device_capability.return_value = DeviceCapability(
            capability // 10, capability % 10
        )
        platform.is_device_capability_family.return_value = False
        yield


@contextmanager
def _linear_activation_override(activation_key):
    """Act as if `--quantization-config.linear.activation` were set."""
    linear = "vllm.model_executor.kernels.linear"
    with (
        patch(
            f"{linear}._user_linear_activation_override", return_value=activation_key
        ),
        patch(f"{linear}._user_linear_activation_override_is_set", return_value=True),
    ):
        yield


def test_default_activation_key_selects_w4a4_kernel():
    """The default request is unchanged from the old `use_a16=False`."""
    with _cuda_selection():
        kernel = init_nvfp4_linear_kernel()
    assert isinstance(kernel, CutlassNvFp4LinearKernel)


def test_none_activation_key_selects_weight_only_kernel():
    """`None` requests weight-only (W4A16), the old `use_a16=True`."""
    with _cuda_selection():
        kernel = init_nvfp4_linear_kernel(activation_quant_key=None)
    assert isinstance(kernel, MarlinNvFp4LinearKernel)
    assert kernel.executed_activation_key(None) is None


def test_null_activation_override_selects_weight_only_kernel():
    with _linear_activation_override(None), _cuda_selection():
        kernel = init_nvfp4_linear_kernel(activation_quant_key=kNvfp4Dynamic)
    assert isinstance(kernel, MarlinNvFp4LinearKernel)


@pytest.mark.parametrize("batch_invariant", [False, True])
@pytest.mark.parametrize("override", [kMxfp8Dynamic, kNvfp4DynamicToken])
def test_unsupported_activation_override_is_rejected(override, batch_invariant):
    """No NVFP4 linear kernel runs MXFP8 or per-token FP4 activations, also
    when VLLM_BATCH_INVARIANT forces the kernel."""
    with (
        _linear_activation_override(override),
        _cuda_selection(),
        patch("vllm.envs.VLLM_BATCH_INVARIANT", batch_invariant),
        pytest.raises(ValueError, match="quantization scheme"),
    ):
        init_nvfp4_linear_kernel(activation_quant_key=kNvfp4Dynamic)


@pytest.mark.parametrize("override", [kNvfp4Dynamic, kNvfp4DynamicToken])
def test_fp4_activation_override_on_weight_only_layer_is_rejected(override):
    """A weight-only layer has no input scale for a W4A4 kernel to use."""
    with (
        _linear_activation_override(override),
        _cuda_selection(),
        pytest.raises(ValueError, match="weight-only"),
    ):
        init_nvfp4_linear_kernel(activation_quant_key=None)


@pytest.mark.parametrize("checkpoint_activation_key", [kNvfp4Dynamic, None])
def test_engine_args_per_token_override_is_rejected(
    tmp_path, checkpoint_activation_key
):
    """`nvfp4_per_token` from the CLI reaches selection and is rejected for
    both W4A4 and weight-only NVFP4 checkpoints."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.engine.arg_utils import EngineArgs

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_attention_heads": 4,
                "num_hidden_layers": 1,
                "vocab_size": 32,
                "max_position_embeddings": 32,
                "quantization_config": {
                    "quant_method": "modelopt",
                    "quant_algo": "NVFP4",
                    "group_size": 16,
                    "exclude_modules": ["lm_head"],
                },
            }
        )
    )
    model_config = EngineArgs(
        model=str(tmp_path),
        quantization_config={"linear": {"activation": "nvfp4_per_token"}},
    ).create_model_config()
    vllm_config = VllmConfig(model_config=model_config)
    with (
        set_current_vllm_config(vllm_config),
        _cuda_selection(),
        pytest.raises(ValueError, match="quantization scheme|weight-only"),
    ):
        init_nvfp4_linear_kernel(activation_quant_key=checkpoint_activation_key)


def _humming_selection(capability: int = 120):
    """Select with `--linear-backend humming`, Humming supported. The
    `humming` package is not installed on CPU, so its fallback query reports
    the requested activation key unchanged."""
    stack = ExitStack()
    stack.enter_context(_cuda_selection(capability))
    stack.enter_context(
        patch.object(
            HummingNvFp4LinearKernel, "is_supported", return_value=(True, None)
        )
    )
    stack.enter_context(
        patch.object(
            HummingNvFp4LinearKernel,
            "executed_activation_key",
            side_effect=lambda activation_key: activation_key,
        )
    )
    stack.enter_context(
        patch(
            "vllm.model_executor.kernels.linear._get_linear_backend",
            return_value="humming",
        )
    )
    return stack


def _w4a4_layer() -> torch.nn.Module:
    """A layer as a W4A4 NVFP4 checkpoint loads it, input scale included."""
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        torch.zeros(32, 16, dtype=torch.uint8), requires_grad=False
    )
    layer.weight_global_scale = torch.nn.Parameter(torch.ones(1), requires_grad=False)
    layer.input_global_scale = torch.nn.Parameter(torch.ones(1), requires_grad=False)
    return layer


@pytest.mark.parametrize(
    "override_is_set,override,expected_key",
    [(False, None, kNvfp4Dynamic), (True, None, None)],
    ids=["checkpoint", "null_override"],
)
def test_humming_follows_selected_activation_key(
    override_is_set, override, expected_key
):
    """`null` runs Humming weight-only even though a W4A4 checkpoint
    carries an input scale."""
    overrides = (
        _linear_activation_override(override) if override_is_set else ExitStack()
    )
    with overrides, _humming_selection():
        kernel = init_nvfp4_linear_kernel(activation_quant_key=kNvfp4Dynamic)
    assert isinstance(kernel, HummingNvFp4LinearKernel)
    assert kernel.config.activation_quant_key is expected_key

    seen_keys = []

    def record_key(key):
        seen_keys.append(key)
        return key

    with (
        patch.object(humming_module, "quant_key_to_input_schema", record_key),
        patch.object(humming_module, "prepare_humming_linear"),
    ):
        kernel.process_weights_after_loading(_w4a4_layer())
    assert seen_keys == [expected_key]


@pytest.mark.parametrize("override_is_set", [False, True])
def test_humming_hadamard_follows_null_override(override_is_set):
    """`null` keeps the generic transform path, so the layer runs W4A16."""
    scheme = TransformScheme(
        type="hadamard",
        head_dim=32,
        apply=[TransformArgs(targets=["Linear"], location="input")],
    )
    input_tfms = {0: TransformTuple("u", scheme, scheme.apply[0])}
    overrides = _linear_activation_override(None) if override_is_set else ExitStack()
    with (
        overrides,
        _cuda_selection(),
        patch.object(
            HummingHadamardNvFp4LinearKernel, "is_supported", return_value=(True, None)
        ),
    ):
        quant_scheme = CompressedTensorsW4A4Fp4()
        eligible = is_humming_hadamard_fp4_scheme(quant_scheme, input_tfms, {})
    assert eligible is not override_is_set


def test_batch_invariant_pre_blackwell_prefers_humming_over_emulation():
    """On pre-Blackwell CUDA GPUs (e.g. SM80 A100), VLLM_BATCH_INVARIANT=1
    should select HummingNvFp4LinearKernel rather than EmulationNvFp4LinearKernel
    when Humming is available."""
    from vllm.model_executor.kernels.linear.nvfp4.emulation import (
        EmulationNvFp4LinearKernel,
    )

    with (
        _cuda_selection(capability=80),
        patch("vllm.envs.VLLM_BATCH_INVARIANT", True),
        patch.object(
            CutlassNvFp4LinearKernel,
            "is_supported",
            return_value=(False, "requires SM100+"),
        ),
        patch.object(
            HummingNvFp4LinearKernel, "is_supported", return_value=(True, None)
        ),
        patch.object(
            HummingNvFp4LinearKernel,
            "executed_activation_key",
            return_value=None,
        ),
    ):
        kernel = init_nvfp4_linear_kernel(activation_quant_key=kNvfp4Dynamic)
    assert isinstance(kernel, HummingNvFp4LinearKernel)

    # When VLLM_STRICT_QUANT_SCHEME=1 forbids Humming W4A16 fallback for W4A4,
    # fall back to EmulationNvFp4LinearKernel.
    with (
        _cuda_selection(capability=80),
        patch("vllm.envs.VLLM_BATCH_INVARIANT", True),
        patch("vllm.envs.VLLM_STRICT_QUANT_SCHEME", True),
        patch.object(
            CutlassNvFp4LinearKernel,
            "is_supported",
            return_value=(False, "requires SM100+"),
        ),
        patch.object(
            HummingNvFp4LinearKernel, "is_supported", return_value=(True, None)
        ),
        patch.object(
            HummingNvFp4LinearKernel,
            "executed_activation_key",
            return_value=None,
        ),
    ):
        kernel = init_nvfp4_linear_kernel(activation_quant_key=kNvfp4Dynamic)
    assert isinstance(kernel, EmulationNvFp4LinearKernel)

    # When Humming is unavailable, fall back to EmulationNvFp4LinearKernel.
    with (
        _cuda_selection(capability=80),
        patch("vllm.envs.VLLM_BATCH_INVARIANT", True),
        patch.object(
            CutlassNvFp4LinearKernel,
            "is_supported",
            return_value=(False, "requires SM100+"),
        ),
        patch.object(
            HummingNvFp4LinearKernel,
            "is_supported",
            return_value=(False, "Humming is not installed"),
        ),
    ):
        kernel = init_nvfp4_linear_kernel(activation_quant_key=kNvfp4Dynamic)
    assert isinstance(kernel, EmulationNvFp4LinearKernel)


def test_humming_linear_kernels_declare_batch_invariance():
    """All Humming linear kernels run with use_batch_invariant=VLLM_BATCH_INVARIANT
    and should advertise supports_batch_invariance()."""
    from vllm.model_executor.kernels.linear.fp8.humming import HummingFp8LinearKernel
    from vllm.model_executor.kernels.linear.int8.humming import HummingInt8LinearKernel
    from vllm.model_executor.kernels.linear.mixed_precision.humming import (
        HummingLinearKernel,
    )
    from vllm.model_executor.kernels.linear.mxfp4.humming import (
        HummingMxFp4LinearKernel,
    )
    from vllm.model_executor.kernels.linear.mxfp6.humming import (
        HummingMxFp6LinearKernel,
    )
    from vllm.model_executor.kernels.linear.mxfp8.humming import (
        HummingMxfp8LinearKernel,
    )

    for kernel_cls in (
        HummingFp8LinearKernel,
        HummingInt8LinearKernel,
        HummingLinearKernel,
        HummingMxFp4LinearKernel,
        HummingMxFp6LinearKernel,
        HummingMxfp8LinearKernel,
        HummingNvFp4LinearKernel,
    ):
        assert kernel_cls.supports_batch_invariance(), (
            f"{kernel_cls.__name__} should declare supports_batch_invariance() -> True"
        )
