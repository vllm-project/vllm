# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for mixed-quantization MoE oracle backend fallback.

Mixed-quantization checkpoints (e.g. NVFP4 routed experts paired with BF16 or
FP8 MTP / excluded MoE layers) commonly pass ``--moe-backend flashinfer_cutedsl``
globally for NVFP4 layers. These tests verify that:
- FP8 MoE layers fall back to auto-selection (in both ``select_fp8_moe_backend``
  and ``resolve_fp8_moe_weight_block_shape``) instead of raising ``ValueError``.
- Unquantized MoE layers use ``FLASHINFER_CUTEDSL`` when supported (Hopper SM90)
  and fall back to auto-selection when unsupported (Blackwell SM100+).
- Unknown backend names still raise ``ValueError``.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.oracle import fp8 as fp8_oracle
from vllm.model_executor.layers.fused_moe.oracle import (
    unquantized as unquantized_oracle,
)


def _make_moe_cfg(
    moe_backend: str,
    *,
    tp_size: int = 1,
    ep_size: int = 1,
    hidden_dim: int = 6144,
    intermediate_size: int = 2048,
) -> SimpleNamespace:
    return SimpleNamespace(
        moe_backend=moe_backend,
        is_lora_enabled=False,
        has_bias=False,
        tp_size=tp_size,
        ep_size=ep_size,
        hidden_dim=hidden_dim,
        intermediate_size=intermediate_size,
        intermediate_size_per_partition=intermediate_size // tp_size,
        tp_shard_with_padding=False,
        activation_format=mk.FusedMoEActivationFormat.Standard,
        moe_parallel_config=SimpleNamespace(
            use_ep=ep_size > 1,
            use_all2all_kernels=False,
            use_moonep_kernels=False,
            dp_size=1,
            ep_size=ep_size,
        ),
        is_batched=False,
        is_act_and_mul=True,
    )


def test_fp8_oracle_flashinfer_cutedsl_falls_back_to_auto() -> None:
    cfg = _make_moe_cfg("flashinfer_cutedsl", ep_size=4)
    fake_cls = SimpleNamespace(
        is_supported_config=lambda cls, *args, **kwargs: (True, None)
    )
    with (
        patch.object(
            fp8_oracle.Fp8MoEKernelOracle,
            "maybe_skip_for_requantization_source",
            return_value=None,
        ),
        patch.object(
            fp8_oracle.Fp8MoEKernelOracle,
            "select_oot_backend",
            return_value=None,
        ),
        patch.object(
            fp8_oracle,
            "_get_priority_backends",
            return_value=[fp8_oracle.Fp8MoeBackend.FLASHINFER_TRTLLM],
        ),
        patch.object(
            fp8_oracle,
            "backend_to_kernel_cls",
            return_value=[fake_cls],
        ),
    ):
        backend, k_cls = fp8_oracle.select_fp8_moe_backend(
            config=cfg,  # type: ignore[arg-type]
            weight_key=None,
            activation_key=None,
            allow_vllm_cutlass=True,
        )
    assert backend == fp8_oracle.Fp8MoeBackend.FLASHINFER_TRTLLM
    assert k_cls is fake_cls


def test_fp8_oracle_resolve_block_shape_ignores_flashinfer_cutedsl() -> None:
    cfg = _make_moe_cfg("flashinfer_cutedsl", tp_size=1)
    with patch.object(
        fp8_oracle.Fp8MoEKernelOracle,
        "maybe_skip_for_requantization_source",
        return_value=None,
    ):
        block_shape, refine = fp8_oracle.resolve_fp8_moe_weight_block_shape(
            config=cfg,  # type: ignore[arg-type]
            weight_block_size=[128, 128],
            activation_key=None,  # type: ignore[arg-type]
            is_checkpoint_fp8_serialized=True,
        )
    assert block_shape == [128, 128]
    assert refine is None


def test_fp8_oracle_unknown_backend_still_raises() -> None:
    cfg = _make_moe_cfg("nonexistent_backend")
    with (
        patch.object(
            fp8_oracle.Fp8MoEKernelOracle,
            "maybe_skip_for_requantization_source",
            return_value=None,
        ),
        patch.object(
            fp8_oracle.Fp8MoEKernelOracle,
            "select_oot_backend",
            return_value=None,
        ),
        patch.object(
            fp8_oracle,
            "_get_priority_backends",
            return_value=[fp8_oracle.Fp8MoeBackend.FLASHINFER_TRTLLM],
        ),
        pytest.raises(ValueError, match="not supported for FP8 MoE"),
    ):
        fp8_oracle.select_fp8_moe_backend(
            config=cfg,  # type: ignore[arg-type]
            weight_key=None,
            activation_key=None,
        )


def test_unquantized_oracle_flashinfer_cutedsl_falls_back_when_unsupported() -> None:
    """Blackwell (SM100+): FLASHINFER_CUTEDSL is unsupported for unquantized MoE
    (NVFP4-only), so unquantized layers auto-select instead of raising."""
    cfg = _make_moe_cfg("flashinfer_cutedsl")
    fake_triton_cls = SimpleNamespace(
        is_supported_config=lambda cls, *args, **kwargs: (True, None)
    )

    def _fake_try_backend(self, backend):
        if backend == unquantized_oracle.UnquantizedMoeBackend.FLASHINFER_CUTEDSL:
            return None, [("FlashInferCuteDSLSm90Experts", "SM90 only")]
        if backend == unquantized_oracle.UnquantizedMoeBackend.TRITON:
            return fake_triton_cls, []
        return None, []

    with (
        patch.object(
            unquantized_oracle.UnquantizedMoEKernelOracle,
            "maybe_skip_for_requantization_source",
            return_value=None,
        ),
        patch.object(unquantized_oracle.current_platform, "is_tpu", return_value=False),
        patch.object(
            unquantized_oracle.current_platform, "is_out_of_tree", return_value=False
        ),
        patch.object(
            unquantized_oracle,
            "_get_priority_backends",
            return_value=[unquantized_oracle.UnquantizedMoeBackend.TRITON],
        ),
        patch.object(
            unquantized_oracle.UnquantizedMoEKernelOracle,
            "try_backend",
            _fake_try_backend,
        ),
    ):
        backend, k_cls = unquantized_oracle.select_unquantized_moe_backend(
            moe_config=cfg  # type: ignore[arg-type]
        )
    assert backend == unquantized_oracle.UnquantizedMoeBackend.TRITON
    assert k_cls is fake_triton_cls


def test_unquantized_oracle_flashinfer_cutedsl_selected_when_supported() -> None:
    """Hopper (SM90): FLASHINFER_CUTEDSL is supported for unquantized MoE and
    remains selected when explicitly requested."""
    cfg = _make_moe_cfg("flashinfer_cutedsl")
    fake_cutedsl_cls = SimpleNamespace(
        is_supported_config=lambda cls, *args, **kwargs: (True, None)
    )

    def _fake_try_backend(self, backend):
        if backend == unquantized_oracle.UnquantizedMoeBackend.FLASHINFER_CUTEDSL:
            return fake_cutedsl_cls, []
        return None, []

    with (
        patch.object(
            unquantized_oracle.UnquantizedMoEKernelOracle,
            "maybe_skip_for_requantization_source",
            return_value=None,
        ),
        patch.object(unquantized_oracle.current_platform, "is_tpu", return_value=False),
        patch.object(
            unquantized_oracle.current_platform, "is_out_of_tree", return_value=False
        ),
        patch.object(
            unquantized_oracle,
            "_get_priority_backends",
            return_value=[
                unquantized_oracle.UnquantizedMoeBackend.FLASHINFER_CUTEDSL,
                unquantized_oracle.UnquantizedMoeBackend.TRITON,
            ],
        ),
        patch.object(
            unquantized_oracle.UnquantizedMoEKernelOracle,
            "try_backend",
            _fake_try_backend,
        ),
    ):
        backend, k_cls = unquantized_oracle.select_unquantized_moe_backend(
            moe_config=cfg  # type: ignore[arg-type]
        )
    assert backend == unquantized_oracle.UnquantizedMoeBackend.FLASHINFER_CUTEDSL
    assert k_cls is fake_cutedsl_cls


def test_unquantized_oracle_unknown_backend_still_raises() -> None:
    cfg = _make_moe_cfg("nonexistent_backend")
    with (
        patch.object(
            unquantized_oracle.UnquantizedMoEKernelOracle,
            "maybe_skip_for_requantization_source",
            return_value=None,
        ),
        patch.object(unquantized_oracle.current_platform, "is_tpu", return_value=False),
        patch.object(
            unquantized_oracle.current_platform, "is_out_of_tree", return_value=False
        ),
        patch.object(
            unquantized_oracle,
            "_get_priority_backends",
            return_value=[unquantized_oracle.UnquantizedMoeBackend.TRITON],
        ),
        pytest.raises(ValueError, match="not supported for unquantized MoE"),
    ):
        unquantized_oracle.select_unquantized_moe_backend(
            moe_config=cfg  # type: ignore[arg-type]
        )
