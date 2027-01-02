# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.config import VllmConfig, WeightTransferConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
    UnquantizedMoeBackend,
    backend_to_kernel_cls,
    select_unquantized_moe_backend,
)
from vllm.platforms import CpuArchEnum, current_platform

skipif_not_cuda_rocm = pytest.mark.skipif(
    not (current_platform.is_cuda() or current_platform.is_rocm()),
    reason="Only supported on CUDA/ROCm platforms.",
)


@pytest.mark.parametrize(
    ("amx_supported", "in_dtype", "expect_amx_kernel"),
    [
        (True, torch.bfloat16, True),
        (False, torch.bfloat16, False),
        (True, torch.float16, False),
    ],
)
def test_x86_cpu_unquantized_kernel_selection(
    amx_supported: bool,
    in_dtype: torch.dtype,
    expect_amx_kernel: bool,
):
    from vllm.model_executor.layers.fused_moe.experts.cpu_moe import (
        CPUUnquantizedExperts,
        X86CPUUnquantizedExperts,
    )

    with (
        patch.object(current_platform, "is_cpu", return_value=True),
        patch.object(
            current_platform,
            "get_cpu_architecture",
            return_value=CpuArchEnum.X86,
        ),
        patch("torch.cpu._is_amx_tile_supported", return_value=amx_supported),
    ):
        moe_config = make_dummy_moe_config(
            hidden_dim=128,
            intermediate_size=128,
            in_dtype=in_dtype,
        )
        kernel_cls = next(
            cls
            for cls in backend_to_kernel_cls(UnquantizedMoeBackend.CPU)
            if cls.is_supported_config(
                cls,
                moe_config,
                None,
                None,
                CPUUnquantizedExperts.activation_format(),
            )[0]
        )

    expected_kernel_cls = (
        X86CPUUnquantizedExperts if expect_amx_kernel else CPUUnquantizedExperts
    )
    assert kernel_cls is expected_kernel_cls


@pytest.mark.parametrize(
    ("platform", "in_dtype", "expect_arm_kernel"),
    [
        ("linux", torch.bfloat16, True),
        ("linux", torch.float16, False),
        ("darwin", torch.bfloat16, False),
    ],
)
def test_arm_cpu_unquantized_kernel_selection(
    platform: str,
    in_dtype: torch.dtype,
    expect_arm_kernel: bool,
):
    from vllm.model_executor.layers.fused_moe.experts.cpu_moe import (
        ArmCPUUnquantizedExperts,
        CPUUnquantizedExperts,
    )

    with (
        patch.object(current_platform, "is_cpu", return_value=True),
        patch.object(
            current_platform,
            "get_cpu_architecture",
            return_value=CpuArchEnum.ARM,
        ),
        patch(
            "vllm.model_executor.layers.fused_moe.experts.cpu_moe.sys.platform",
            platform,
        ),
    ):
        moe_config = make_dummy_moe_config(
            hidden_dim=128,
            intermediate_size=128,
            in_dtype=in_dtype,
        )
        kernel_cls = next(
            cls
            for cls in backend_to_kernel_cls(UnquantizedMoeBackend.CPU)
            if cls.is_supported_config(
                cls,
                moe_config,
                None,
                None,
                CPUUnquantizedExperts.activation_format(),
            )[0]
        )

    expected_kernel_cls = (
        ArmCPUUnquantizedExperts if expect_arm_kernel else CPUUnquantizedExperts
    )
    assert kernel_cls is expected_kernel_cls


@pytest.mark.parametrize(
    "platform_method,expected_backend",
    [
        ("is_cuda", UnquantizedMoeBackend.TRITON),  # Default CUDA without FlashInfer
        ("is_rocm", UnquantizedMoeBackend.TRITON),  # ROCm without AITER
        ("is_cpu", UnquantizedMoeBackend.CPU),
        ("is_xpu", UnquantizedMoeBackend.XPU),
        ("is_tpu", UnquantizedMoeBackend.TPU),
        ("is_out_of_tree", UnquantizedMoeBackend.OOT),
    ],
)
@patch(
    "vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_sm90_moe."
    "has_flashinfer_cutedsl_moe_bf16",
    return_value=False,
)
@patch(
    "vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe."
    "has_flashinfer_cutlass_fused_moe",
    return_value=False,
)
@patch(
    "vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe."
    "has_flashinfer_trtllm_fused_moe",
    return_value=False,
)
@patch(
    "vllm.model_executor.layers.fused_moe.oracle.unquantized.rocm_aiter_ops.is_fused_moe_enabled",
    return_value=False,
)
def test_select_default_backend_by_platform(
    mock_aiter_enabled,
    mock_has_flashinfer_trtllm,
    mock_has_flashinfer_cutlass,
    mock_has_flashinfer_cutedsl,
    monkeypatch,
    platform_method,
    expected_backend,
):
    """Test default backend selection per platform with all optional
    accelerators (FlashInfer, AITER) disabled.

    Patch the feature probes directly because their cached results can outlive
    changes to has_flashinfer().
    """
    with patch(
        "vllm.model_executor.layers.fused_moe.oracle.unquantized.current_platform"
    ) as mock_platform:
        # Set all platform checks to False
        mock_platform.is_cuda.return_value = False
        mock_platform.is_rocm.return_value = False
        mock_platform.is_cpu.return_value = False
        mock_platform.is_xpu.return_value = False
        mock_platform.is_tpu.return_value = False
        mock_platform.is_out_of_tree.return_value = False

        # Set only the specified platform to True
        getattr(mock_platform, platform_method).return_value = True

    with (
        patch.object(current_platform, "is_cuda", return_value=False),
        patch.object(current_platform, "is_rocm", return_value=False),
        patch.object(current_platform, "is_cpu", return_value=False),
        patch.object(current_platform, "is_xpu", return_value=False),
        patch.object(current_platform, "is_tpu", return_value=False),
        patch.object(current_platform, "is_out_of_tree", return_value=False),
        patch.object(current_platform, platform_method, return_value=True),
    ):
        # CPU's grouped-gemm kernels require hidden/intermediate sizes
        # aligned to 32; the size-1 defaults only work for backends that
        # don't check shapes at selection time.
        moe_config = (
            make_dummy_moe_config(hidden_dim=128, intermediate_size=128)
            if expected_backend == UnquantizedMoeBackend.CPU
            else make_dummy_moe_config()
        )
        selected_backend, expert_cls = select_unquantized_moe_backend(
            moe_config=moe_config
        )

        assert selected_backend == expected_backend
        if expected_backend in [
            UnquantizedMoeBackend.OOT,
            UnquantizedMoeBackend.TPU,
        ]:
            assert expert_cls is None
        else:
            assert expert_cls is not None


@patch(
    "vllm.utils.flashinfer.has_flashinfer",
    return_value=False,
)
@patch(
    "vllm.model_executor.layers.fused_moe.oracle.unquantized.rocm_aiter_ops.is_fused_moe_enabled",
    return_value=True,
)
@pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm-specific backend selection test"
)
def test_select_rocm_aiter_backend(mock_aiter_enabled, mock_has_flashinfer):
    """Test ROCm backend selection when AITER is available."""
    with patch(
        "vllm.model_executor.layers.fused_moe.oracle.unquantized.current_platform"
    ) as mock_platform:
        mock_platform.is_cuda.return_value = False
        mock_platform.is_rocm.return_value = True
        mock_platform.is_cpu.return_value = False
        mock_platform.is_xpu.return_value = False
        mock_platform.is_tpu.return_value = False
        mock_platform.is_out_of_tree.return_value = False

        moe_config = make_dummy_moe_config()
        selected_backend, expert_cls = select_unquantized_moe_backend(
            moe_config=moe_config,
        )

        assert selected_backend == UnquantizedMoeBackend.AITER
        assert expert_cls is not None


@patch(
    "vllm.utils.flashinfer.has_flashinfer",
    return_value=False,
)
@patch(
    "vllm.model_executor.layers.fused_moe.oracle.unquantized.rocm_aiter_ops."
    "is_fused_moe_enabled",
    return_value=True,
)
@patch(
    "vllm.model_executor.layers.fused_moe.oracle.unquantized.rocm_aiter_ops."
    "is_rdna_aiter_enabled",
    return_value=False,
)
@pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm-specific backend selection test"
)
def test_select_rocm_aiter_backend_non_gated_activation_falls_back(
    mock_rdna_disabled, mock_aiter_enabled, mock_has_flashinfer, monkeypatch
):
    """Test ROCm backend selection falls back (not raises) for non-gated MoE."""
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1")

    with patch(
        "vllm.model_executor.layers.fused_moe.oracle.unquantized.current_platform"
    ) as mock_platform:
        mock_platform.is_cuda.return_value = False
        mock_platform.is_rocm.return_value = True
        mock_platform.is_cpu.return_value = False
        mock_platform.is_xpu.return_value = False
        mock_platform.is_tpu.return_value = False
        mock_platform.is_out_of_tree.return_value = False

        moe_config = make_dummy_moe_config(activation=MoEActivation.SILU_NO_MUL)
        assert moe_config.is_act_and_mul is False

        selected_backend, expert_cls = select_unquantized_moe_backend(
            moe_config=moe_config,
        )

        assert selected_backend != UnquantizedMoeBackend.AITER
        assert expert_cls is not None


@pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm-specific backend selection test"
)
def test_explicit_aiter_backend_non_gated_activation_still_raises():
    """Explicit `--moe-backend aiter` still raises for non-gated MoE;
    only the env-var opt-in path falls back."""
    moe_config = make_dummy_moe_config(activation=MoEActivation.SILU_NO_MUL)
    moe_config.moe_backend = "aiter"  # explicit pin, not "auto"
    assert moe_config.is_act_and_mul is False

    with pytest.raises(ValueError):
        select_unquantized_moe_backend(moe_config=moe_config)


@patch(
    "vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe.TrtLlmBf16ExpertsMonolithic.is_supported_config",
    return_value=(True, None),
)
@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Only supported on NVIDIA platforms."
)
def test_select_cuda_flashinfer_trtllm_backend(
    mock_is_supported_trtllm_monolithic,
):
    """Test CUDA backend selection when FlashInfer TRTLLM is available and enabled."""
    with (
        patch.object(current_platform, "is_cuda", return_value=True),
        patch.object(current_platform, "is_rocm", return_value=False),
        patch.object(current_platform, "is_cpu", return_value=False),
        patch.object(current_platform, "is_xpu", return_value=False),
        patch.object(current_platform, "is_tpu", return_value=False),
        patch.object(current_platform, "is_out_of_tree", return_value=False),
        patch.object(current_platform, "has_device_capability", return_value=True),
    ):
        moe_config = make_dummy_moe_config()
        moe_config.moe_backend = "flashinfer_trtllm"
        # TRTLLM requires EP and does not support DP
        moe_config.moe_parallel_config.use_ep = True

        selected_backend, experts_cls = select_unquantized_moe_backend(
            moe_config=moe_config
        )

        assert selected_backend == UnquantizedMoeBackend.FLASHINFER_TRTLLM
        assert experts_cls is not None
        assert experts_cls.__name__ == "TrtLlmBf16ExpertsMonolithic"


@patch(
    "vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe.TrtLlmBf16ExpertsMonolithic.is_supported_config",
    return_value=(False, "monolithic unsupported"),
)
@patch(
    "vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe.TrtLlmBf16ExpertsModular.is_supported_config",
    return_value=(True, None),
)
@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Only supported on NVIDIA platforms."
)
def test_select_cuda_flashinfer_trtllm_modular_backend(
    mock_is_supported_trtllm_modular,
    mock_is_supported_trtllm_monolithic,
):
    """Test CUDA backend selection falls back to FlashInfer TRTLLM modular."""
    with (
        patch.object(current_platform, "is_cuda", return_value=True),
        patch.object(current_platform, "is_rocm", return_value=False),
        patch.object(current_platform, "is_cpu", return_value=False),
        patch.object(current_platform, "is_xpu", return_value=False),
        patch.object(current_platform, "is_tpu", return_value=False),
        patch.object(current_platform, "is_out_of_tree", return_value=False),
        patch.object(current_platform, "has_device_capability", return_value=True),
    ):
        moe_config = make_dummy_moe_config()
        moe_config.moe_backend = "flashinfer_trtllm"
        moe_config.moe_parallel_config.use_ep = True

        selected_backend, experts_cls = select_unquantized_moe_backend(
            moe_config=moe_config
        )

        assert selected_backend == UnquantizedMoeBackend.FLASHINFER_TRTLLM
        assert experts_cls is not None
        assert experts_cls.__name__ == "TrtLlmBf16ExpertsModular"


@patch(
    "vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe.TrtLlmBf16ExpertsBase._supports_current_device",
    return_value=True,
)
@pytest.mark.parametrize(
    "all2all_backend",
    [
        "mori_high_throughput",
        "mori_low_latency",
        "mori",
        "flashinfer_nvlink_two_sided",
        "flashinfer_nvlink_one_sided",
    ],
)
def test_select_cuda_flashinfer_trtllm_modular_for_standard_all2all(
    mock_supports_current_device,
    all2all_backend,
):
    """Test non-AG/RS standard-format all2all backends select modular BF16."""
    with (
        patch.object(current_platform, "is_cuda", return_value=True),
        patch.object(current_platform, "is_rocm", return_value=False),
        patch.object(current_platform, "is_cpu", return_value=False),
        patch.object(current_platform, "is_xpu", return_value=False),
        patch.object(current_platform, "is_tpu", return_value=False),
        patch.object(current_platform, "is_out_of_tree", return_value=False),
        patch.object(
            current_platform, "is_device_capability_family", return_value=False
        ),
    ):
        moe_config = make_dummy_moe_config(num_experts=4, num_local_experts=2)
        moe_config.moe_backend = "flashinfer_trtllm"
        moe_config.moe_parallel_config.use_ep = True
        moe_config.moe_parallel_config.dp_size = 2
        moe_config.moe_parallel_config.ep_size = 2
        moe_config.moe_parallel_config.all2all_backend = all2all_backend

        selected_backend, experts_cls = select_unquantized_moe_backend(
            moe_config=moe_config
        )

        assert selected_backend == UnquantizedMoeBackend.FLASHINFER_TRTLLM
        assert experts_cls is not None
        assert experts_cls.__name__ == "TrtLlmBf16ExpertsModular"


@patch(
    "vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe.TrtLlmBf16ExpertsBase._supports_current_device",
    return_value=True,
)
@pytest.mark.parametrize("require_decomposed_backend", [False, True])
def test_require_decomposed_backend_rejects_monolithic_kernels(
    mock_supports_current_device,
    require_decomposed_backend,
):
    """Route rewriting requires routing to run before the expert kernel."""
    from vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe import (
        TrtLlmBf16ExpertsMonolithic,
    )
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEActivationFormat,
    )

    moe_config = make_dummy_moe_config()
    moe_config.routing_method = RoutingMethodType.Renormalize
    moe_config.require_decomposed_backend = require_decomposed_backend

    supported, reason = TrtLlmBf16ExpertsMonolithic.is_supported_config(
        TrtLlmBf16ExpertsMonolithic,
        moe_config,
        None,
        None,
        FusedMoEActivationFormat.Standard,
    )

    assert supported != require_decomposed_backend
    assert (reason is not None and "routes adjusted" in reason) == (
        require_decomposed_backend
    )


@patch(
    "vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe.TrtLlmBf16ExpertsBase._supports_current_device",
    return_value=True,
)
def test_select_cuda_deepep_ht_falls_back_from_trtllm(
    mock_supports_current_device,
):
    """Test DeepEP HT avoids the unsupported BF16 TRTLLM modular path."""
    with (
        patch.object(current_platform, "is_cuda", return_value=True),
        patch.object(current_platform, "is_rocm", return_value=False),
        patch.object(current_platform, "is_cpu", return_value=False),
        patch.object(current_platform, "is_xpu", return_value=False),
        patch.object(current_platform, "is_tpu", return_value=False),
        patch.object(current_platform, "is_out_of_tree", return_value=False),
        patch.object(
            current_platform, "is_device_capability_family", return_value=False
        ),
    ):
        moe_config = make_dummy_moe_config(num_experts=4, num_local_experts=2)
        moe_config.moe_backend = "auto"
        moe_config.moe_parallel_config.use_ep = True
        moe_config.moe_parallel_config.dp_size = 2
        moe_config.moe_parallel_config.ep_size = 2
        moe_config.moe_parallel_config.all2all_backend = "deepep_high_throughput"

        selected_backend, experts_cls = select_unquantized_moe_backend(
            moe_config=moe_config
        )

        assert selected_backend == UnquantizedMoeBackend.TRITON
        assert experts_cls is not None
        assert experts_cls.__name__ == "TritonExperts"


@patch(
    "vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe.TrtLlmBf16ExpertsBase._supports_current_device",
    return_value=True,
)
@pytest.mark.parametrize(
    "routing_method",
    [RoutingMethodType.Renormalize, RoutingMethodType.MiniMax2],
)
@pytest.mark.parametrize("moe_backend", ["auto", "flashinfer_trtllm"])
def test_select_cuda_flashinfer_trtllm_ag_rs_uses_monolithic(
    mock_supports_current_device,
    routing_method,
    moe_backend,
):
    """Test AG/RS stays on BF16 TRTLLM monolithic when TRTLLM is supported."""
    with (
        patch.object(current_platform, "is_cuda", return_value=True),
        patch.object(current_platform, "is_rocm", return_value=False),
        patch.object(current_platform, "is_cpu", return_value=False),
        patch.object(current_platform, "is_xpu", return_value=False),
        patch.object(current_platform, "is_tpu", return_value=False),
        patch.object(current_platform, "is_out_of_tree", return_value=False),
        patch.object(
            current_platform, "is_device_capability_family", return_value=False
        ),
    ):
        moe_config = make_dummy_moe_config(num_experts=4, num_local_experts=2)
        moe_config.moe_backend = moe_backend
        moe_config.routing_method = routing_method
        moe_config.moe_parallel_config.use_ep = True
        moe_config.moe_parallel_config.dp_size = 2
        moe_config.moe_parallel_config.ep_size = 2
        moe_config.moe_parallel_config.all2all_backend = "allgather_reducescatter"

        selected_backend, experts_cls = select_unquantized_moe_backend(
            moe_config=moe_config
        )

        assert selected_backend == UnquantizedMoeBackend.FLASHINFER_TRTLLM
        assert experts_cls is not None
        assert experts_cls.__name__ == "TrtLlmBf16ExpertsMonolithic"


@patch(
    "vllm.utils.flashinfer.has_flashinfer",
    return_value=True,
)
@patch(
    "vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe.TrtLlmBf16ExpertsMonolithic.is_supported_config",
    return_value=(False, None),
)
@patch(
    "vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe.TrtLlmBf16ExpertsModular.is_supported_config",
    return_value=(False, None),
)
@patch(
    "vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe.FlashInferExperts.is_supported_config",
    return_value=(True, None),
)
@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Only supported on NVIDIA platforms."
)
def test_select_cuda_flashinfer_cutlass_backend(
    mock_is_supported_cutlass,
    mock_is_supported_trtllm_modular,
    mock_is_supported_trtllm_monolithic,
    mock_has_flashinfer,
):
    """Test CUDA backend selection when FlashInfer TRTLLM is not available
    and FlashInfer CUTLASS is available."""
    with (
        patch.object(current_platform, "is_cuda", return_value=True),
        patch.object(current_platform, "is_rocm", return_value=False),
        patch.object(current_platform, "is_cpu", return_value=False),
        patch.object(current_platform, "is_xpu", return_value=False),
        patch.object(current_platform, "is_tpu", return_value=False),
        patch.object(current_platform, "is_out_of_tree", return_value=False),
        patch.object(current_platform, "has_device_capability", return_value=True),
    ):
        moe_config = make_dummy_moe_config()
        # Select FlashInfer CUTLASS explicitly
        moe_config.moe_backend = "flashinfer_cutlass"
        # CUTLASS requires EP and does not support DP
        moe_config.moe_parallel_config.use_ep = True

        selected_backend, experts_cls = select_unquantized_moe_backend(
            moe_config=moe_config
        )

        assert selected_backend == UnquantizedMoeBackend.FLASHINFER_CUTLASS
        assert experts_cls is not None


@skipif_not_cuda_rocm
@patch(
    "vllm.model_executor.layers.fused_moe.oracle.unquantized._trtllm_bf16_lora_supported",
    return_value=False,
)
def test_select_lora_backend_prefers_triton(mock_trtllm_lora_supported):
    """LoRA-enabled unquantized MoE should select Triton backend."""
    moe_config = make_dummy_moe_config()
    moe_config.is_lora_enabled = True
    selected_backend, experts_cls = select_unquantized_moe_backend(
        moe_config=moe_config
    )

    assert selected_backend == UnquantizedMoeBackend.TRITON
    assert experts_cls is not None


@skipif_not_cuda_rocm
def test_select_lora_explicit_non_triton_backend():
    """LoRA should override explicit non-Triton backend to Triton."""
    moe_config = make_dummy_moe_config()
    moe_config.is_lora_enabled = True

    # Use string from mapping in function map_unquantized_backend()
    moe_config.moe_backend = "flashinfer_cutlass"

    selected_backend, experts_cls = select_unquantized_moe_backend(
        moe_config=moe_config
    )

    assert selected_backend == UnquantizedMoeBackend.TRITON
    assert experts_cls is not None


@pytest.mark.skipif(not current_platform.is_xpu(), reason="XPU only.")
@pytest.mark.parametrize(
    ("moe_backend", "batch_invariant", "expected_backend"),
    [
        ("auto", False, UnquantizedMoeBackend.XPU),
        ("triton", False, UnquantizedMoeBackend.TRITON),
        ("auto", True, UnquantizedMoeBackend.TRITON),
    ],
)
def test_select_xpu_lora_backend(
    monkeypatch, moe_backend, batch_invariant, expected_backend
):
    """XPU LoRA prefers the XpuFusedMoe hooks, falling back to Triton when they
    do not support the config or Triton is requested explicitly."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1" if batch_invariant else "0")
    moe_config = make_dummy_moe_config()
    moe_config.is_lora_enabled = True
    moe_config.moe_backend = moe_backend

    selected_backend, experts_cls = select_unquantized_moe_backend(
        moe_config=moe_config
    )

    assert selected_backend == expected_backend
    assert experts_cls is not None


@skipif_not_cuda_rocm
@pytest.mark.parametrize(
    ("all2all_backend", "moe_backend", "expected_format"),
    [
        ("deepep_low_latency", "auto", "batched_experts"),
        ("nixl_ep", "auto", "batched_experts"),
        ("deepep_v2", "auto", "padded_standard"),
        ("allgather_reducescatter", "batched_triton", "batched_experts"),
    ],
)
def test_lora_rejects_non_standard_activation_layout(
    all2all_backend, moe_backend, expected_format
):
    """LoRA's token-major Punica path cannot consume BatchedExperts or padded
    layouts, so backend selection must reject them with a clear error."""
    moe_config = make_dummy_moe_config()
    moe_config.is_lora_enabled = True
    moe_config.moe_backend = moe_backend
    parallel = moe_config.moe_parallel_config
    parallel.use_ep = True
    parallel.dp_size = 2
    parallel.ep_size = 2
    parallel.all2all_backend = all2all_backend
    assert moe_config.activation_format.value[0] == expected_format

    with pytest.raises(ValueError, match="requires a Standard activation layout"):
        select_unquantized_moe_backend(moe_config=moe_config)


def test_batched_experts_do_not_support_lora():
    """BatchedExperts kernels operate on [E, max_tokens, K], so they cannot
    run the token-major LoRA shrink/expand path."""
    from vllm.model_executor.layers.fused_moe.experts.fused_batched_moe import (
        BatchedTritonExperts,
    )

    assert not BatchedTritonExperts.supports_lora()


@skipif_not_cuda_rocm
@pytest.mark.parametrize("is_lora_enabled", [False, True])
def test_select_explicit_triton_backend(is_lora_enabled):
    """Explicit triton backend selection should return Triton."""
    moe_config = make_dummy_moe_config()
    moe_config.is_lora_enabled = is_lora_enabled
    moe_config.moe_backend = "triton"

    selected_backend, experts_cls = select_unquantized_moe_backend(
        moe_config=moe_config
    )

    assert selected_backend == UnquantizedMoeBackend.TRITON
    assert experts_cls is not None


@skipif_not_cuda_rocm
@pytest.mark.parametrize(
    "moe_backend", ["humming", "marlin", "rdna3", "rdna3_int4_int8"]
)
def test_quantization_only_backend_falls_back_to_auto(moe_backend):
    """A quantization-only --moe-backend also reaches the unquantized MoE
    layers of a quantized model (e.g. a BF16 MTP draft), which must use the
    auto-selected backend instead of failing."""
    moe_config = make_dummy_moe_config()
    moe_config.moe_backend = moe_backend

    assert select_unquantized_moe_backend(
        moe_config=moe_config
    ) == select_unquantized_moe_backend(moe_config=make_dummy_moe_config())


def _patch_hopper_cuda_platform(has_cutedsl_moe_bf16: bool = True):
    return (
        patch.object(current_platform, "is_cuda", return_value=True),
        patch.object(current_platform, "is_rocm", return_value=False),
        patch.object(current_platform, "is_cpu", return_value=False),
        patch.object(current_platform, "is_xpu", return_value=False),
        patch.object(current_platform, "is_tpu", return_value=False),
        patch.object(current_platform, "is_out_of_tree", return_value=False),
        patch.object(
            current_platform,
            "is_device_capability_family",
            side_effect=lambda family: family == 90,
        ),
        patch(
            "vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_sm90_moe."
            "has_flashinfer_cutedsl_moe_bf16",
            return_value=has_cutedsl_moe_bf16,
        ),
        patch(
            "vllm.model_executor.layers.fused_moe.experts.triton_moe."
            "TritonExperts._supports_current_device",
            return_value=True,
        ),
    )


@pytest.mark.parametrize(
    ("moe_backend", "in_dtype", "has_bias", "expected_backend", "error"),
    [
        ("auto", torch.bfloat16, False, UnquantizedMoeBackend.FLASHINFER_CUTEDSL, None),
        ("auto", torch.float16, False, UnquantizedMoeBackend.FLASHINFER_CUTEDSL, None),
        ("auto", torch.float32, False, UnquantizedMoeBackend.TRITON, None),
        ("auto", torch.bfloat16, True, UnquantizedMoeBackend.TRITON, None),
        (
            "flashinfer_cutedsl",
            torch.bfloat16,
            False,
            UnquantizedMoeBackend.FLASHINFER_CUTEDSL,
            None,
        ),
        ("flashinfer_cutedsl", torch.float32, False, None, "torch.float32"),
        ("flashinfer_cutedsl", torch.bfloat16, True, None, "expert bias"),
    ],
)
def test_select_flashinfer_cutedsl_sm90_backend(
    moe_backend, in_dtype, has_bias, expected_backend, error
):
    """On Hopper the SM90 CuTe-DSL experts are the default for bf16/fp16
    without expert biases; otherwise the default falls back to Triton and an
    explicit `--moe-backend flashinfer_cutedsl` raises."""
    with contextlib.ExitStack() as stack:
        for p in _patch_hopper_cuda_platform():
            stack.enter_context(p)
        moe_config = make_dummy_moe_config(
            hidden_dim=128, intermediate_size=128, in_dtype=in_dtype
        )
        moe_config.moe_backend = moe_backend
        moe_config.has_bias = has_bias
        if error is not None:
            with pytest.raises(ValueError, match=error):
                select_unquantized_moe_backend(moe_config=moe_config)
            return
        selected_backend, _ = select_unquantized_moe_backend(moe_config=moe_config)
    assert selected_backend == expected_backend


def test_flashinfer_cutlass_rejects_unquantized_expert_bias():
    """FlashInfer CUTLASS applies expert biases only on its MXFP4 path."""
    with contextlib.ExitStack() as stack:
        for p in _patch_hopper_cuda_platform():
            stack.enter_context(p)
        moe_config = make_dummy_moe_config(hidden_dim=128, intermediate_size=128)
        moe_config.moe_backend = "flashinfer_cutlass"
        moe_config.has_bias = True
        with pytest.raises(ValueError, match="expert bias only with mxfp4 weights"):
            select_unquantized_moe_backend(moe_config=moe_config)


@pytest.mark.parametrize(
    ("moe_backend", "has_cutedsl_moe_bf16", "use_ep", "placement", "expected"),
    [
        ("auto", True, True, "linear", UnquantizedMoeBackend.FLASHINFER_CUTEDSL),
        ("auto", True, False, "round_robin", UnquantizedMoeBackend.FLASHINFER_CUTEDSL),
        ("auto", True, True, "round_robin", UnquantizedMoeBackend.TRITON),
        ("auto", False, False, "linear", UnquantizedMoeBackend.TRITON),
        ("flashinfer_cutedsl", True, True, "round_robin", None),
    ],
)
def test_flashinfer_cutedsl_sm90_backend_parallel_fallback(
    moe_backend, has_cutedsl_moe_bf16, use_ep, placement, expected
):
    """The SM90 CuTe-DSL experts refuse a non-linear expert placement under
    EP, and the Hopper default then falls back to Triton, as it does when
    FlashInfer lacks the CuTe-DSL MoE."""
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(expert_placement_strategy=placement)
    )
    with contextlib.ExitStack() as stack:
        for p in _patch_hopper_cuda_platform(has_cutedsl_moe_bf16):
            stack.enter_context(p)
        stack.enter_context(
            patch(
                "vllm.model_executor.layers.fused_moe.experts."
                "flashinfer_cutedsl_sm90_moe.get_current_vllm_config_or_none",
                return_value=vllm_config,
            )
        )
        moe_config = make_dummy_moe_config(hidden_dim=128, intermediate_size=128)
        moe_config.moe_backend = moe_backend
        moe_config.moe_parallel_config.use_ep = use_ep
        if expected is None:
            with pytest.raises(ValueError, match="non-linear expert placement"):
                select_unquantized_moe_backend(moe_config=moe_config)
            return
        selected_backend, _ = select_unquantized_moe_backend(moe_config=moe_config)
    assert selected_backend == expected


@pytest.mark.parametrize(
    ("transfer_backend", "moe_backend", "is_lora_enabled", "expected"),
    [
        ("sparse_nccl", "auto", False, UnquantizedMoeBackend.TRITON),
        ("sparse_nccl", "auto", True, UnquantizedMoeBackend.TRITON),
        (
            "sparse_nccl",
            "flashinfer_cutedsl",
            False,
            UnquantizedMoeBackend.FLASHINFER_CUTEDSL,
        ),
        ("nccl", "auto", False, UnquantizedMoeBackend.FLASHINFER_CUTEDSL),
    ],
)
@patch(
    "vllm.model_executor.layers.fused_moe.oracle.unquantized._trtllm_bf16_lora_supported",
    return_value=True,
)
def test_auto_skips_repacking_backends_for_sparse_updates(
    mock_trtllm_lora_supported,
    transfer_backend,
    moe_backend,
    is_lora_enabled,
    expected,
):
    """Sparse NCCL patches expert weights in place, so auto-selection must pass
    over the backends that repack them; without LoRA, an explicit backend is
    kept, and refused when the transfer engine initializes."""
    vllm_config = VllmConfig(
        weight_transfer_config=WeightTransferConfig(backend=transfer_backend)
    )
    with contextlib.ExitStack() as stack:
        stack.enter_context(set_current_vllm_config(vllm_config))
        for p in _patch_hopper_cuda_platform():
            stack.enter_context(p)
        moe_config = make_dummy_moe_config(hidden_dim=128, intermediate_size=128)
        moe_config.moe_backend = moe_backend
        moe_config.is_lora_enabled = is_lora_enabled
        selected_backend, _ = select_unquantized_moe_backend(moe_config=moe_config)
    assert selected_backend == expected


def test_error_names_backends_skipped_for_sparse_updates():
    """The only CPU backend repacks expert weights, so sparse NCCL updates
    leave none, and the error names the one they ruled out."""
    vllm_config = VllmConfig(
        weight_transfer_config=WeightTransferConfig(backend="sparse_nccl")
    )
    with (
        set_current_vllm_config(vllm_config),
        patch.object(current_platform, "is_cuda", return_value=False),
        patch.object(current_platform, "is_rocm", return_value=False),
        patch.object(current_platform, "is_xpu", return_value=False),
        patch.object(current_platform, "is_cpu", return_value=True),
    ):
        moe_config = make_dummy_moe_config(hidden_dim=128, intermediate_size=128)
        with pytest.raises(NotImplementedError, match="sparse_nccl.*CPU"):
            select_unquantized_moe_backend(moe_config=moe_config)
