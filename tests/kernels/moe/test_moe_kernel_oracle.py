# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the oracle helpers shared by every MoE backend: the
`MoEKernelOracle` selection helpers and `make_moe_kernel`.

Backend policy (platform gates, env vars, activation preferences) and the
explicit-backend mapping of INT8/MXFP4/MXFP8/b12x-NVFP4/AITER-unquantized are
covered in the per-oracle tests; only the uncovered cases are exercised here.
No MoE kernel is launched: kernel probing and prepare/finalize construction are
stubbed out. The NVFP4 activation-scale tests run the real weight conversion,
which needs a GPU on most backends.
"""

import dataclasses
import logging
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from tests.kernels.moe.utils import make_dummy_moe_config
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import KernelConfig, VllmConfig
from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import (
    CutlassExpertsW4A8Fp8,
)
from vllm.model_executor.layers.fused_moe.experts.fused_batched_moe import (
    BatchedTritonExperts,
)
from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    HummingGroupedExperts,
)
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
from vllm.model_executor.layers.fused_moe.experts.nvfp4_emulation_moe import (
    Nvfp4QuantizationEmulationTritonExperts,
)
from vllm.model_executor.layers.fused_moe.experts.rdna3_int4_int8_moe import (
    Rdna3Int4Int8Experts,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
    TritonExperts,
    TritonWNA16Experts,
)
from vllm.model_executor.layers.fused_moe.oracle import base as oracle_base
from vllm.model_executor.layers.fused_moe.oracle import fp8 as fp8_oracle
from vllm.model_executor.layers.fused_moe.oracle import int_wna16 as int_wna16_oracle
from vllm.model_executor.layers.fused_moe.oracle import mxfp4 as mxfp4_oracle
from vllm.model_executor.layers.fused_moe.oracle import nvfp4 as nvfp4_oracle
from vllm.model_executor.layers.fused_moe.oracle.base import make_moe_kernel
from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
    Fp8MoeBackend,
    Fp8MoEKernelOracle,
    convert_to_fp8_moe_kernel_format,
    make_fp8_moe_kernel,
    map_fp8_backend,
    resolve_fp8_moe_weight_block_shape,
    select_fp8_moe_backend,
)
from vllm.model_executor.layers.fused_moe.oracle.int8 import (
    Int8MoeBackend,
    Int8MoEKernelOracle,
    make_int8_moe_kernel,
)
from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import (
    WNA16MoEBackend,
    WNA16MoEKernelOracle,
    map_wna16_backend,
    select_wna16_moe_backend,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    Mxfp4MoEKernelOracle,
    backend_to_kernel_cls,
    convert_weight_to_mxfp4_moe_kernel_format,
    make_mxfp4_moe_kernel,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp8 import (
    _BACKEND_NAME_MAP,
    Mxfp8MoEKernelOracle,
    select_mxfp8_moe_backend,
)
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
    NvFp4MoeBackend,
    NvFp4MoEKernelOracle,
    convert_to_nvfp4_moe_kernel_format,
    make_nvfp4_moe_kernel,
    map_nvfp4_backend,
    select_nvfp4_moe_backend,
)
from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
    UnquantizedMoeBackend,
    UnquantizedMoEKernelOracle,
    make_unquantized_moe_kernel,
    map_unquantized_backend,
    select_unquantized_moe_backend,
)
from vllm.model_executor.layers.fused_moe.oracle.w4a8 import (
    W4A8MoeBackend,
    make_w4a8_moe_kernel,
)
from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import (
    W4A8Int8MoeBackend,
    W4A8Int8MoEKernelOracle,
    map_w4a8_int8_backend,
    select_w4a8_int8_moe_backend,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptFp8Config,
    ModelOptFp8MoEMethod,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockSym,
    kFp8StaticTensorSym,
    kInt4Static,
    kInt8Dynamic32Sym,
    kInt8DynamicTokenSym,
    kMxfp4Dynamic,
    kNvfp4Dynamic,
    kNvfp4Static,
)
from vllm.platforms import current_platform
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.utils.flashinfer import has_flashinfer

# oracle -> (select call, backend mapper, explicit runner backend, name used in
# the "moe_backend=... is not supported for <name> MoE" error).
SELECT_CASES = {
    "fp8": (
        lambda cfg: select_fp8_moe_backend(cfg, None, None),
        map_fp8_backend,
        "triton",
        "FP8",
    ),
    "unquantized": (
        select_unquantized_moe_backend,
        map_unquantized_backend,
        "triton",
        "unquantized",
    ),
    "nvfp4": (
        lambda cfg: select_nvfp4_moe_backend(cfg, None, None),
        map_nvfp4_backend,
        "marlin",
        "NvFP4",
    ),
    "int_wna16": (
        lambda cfg: select_wna16_moe_backend(cfg, kInt4Static, object(), False, False),
        map_wna16_backend,
        "triton",
        "WNA16",
    ),
    "mxfp8": (
        select_mxfp8_moe_backend,
        _BACKEND_NAME_MAP.__getitem__,
        "marlin",
        "MXFP8",
    ),
    "w4a8_int8": (
        lambda cfg: select_w4a8_int8_moe_backend(cfg, None, None),
        map_w4a8_int8_backend,
        "cpu",
        "W4A8 Int8",
    ),
}

ASSEMBLY_QUANT_CONFIGS = {
    # MARLIN/W4A16 builds: `make_nvfp4_moe_kernel` reads this to force A16.
    "nvfp4_marlin": SimpleNamespace(is_block_quantized=True, use_nvfp4_w4a16=True),
    "nvfp4_marlin_a16": SimpleNamespace(is_block_quantized=True, use_nvfp4_w4a16=True),
}

# oracle -> (make_*_moe_kernel call, experts class, expected prepare/finalize
# extras, expected experts kwargs, optional experts log template).
ASSEMBLY_CASES = {
    "fp8": (
        lambda quant_config, moe_config, experts_cls: make_fp8_moe_kernel(
            quant_config, moe_config, experts_cls, Fp8MoeBackend.FLASHINFER_CUTLASS
        ),
        TritonExperts,
        {"input_dtype": torch.bfloat16},
        {},
        None,
    ),
    "int8": (
        lambda quant_config, moe_config, experts_cls: make_int8_moe_kernel(
            Int8MoeBackend.TRITON, quant_config, moe_config, experts_cls
        ),
        TritonExperts,
        {},
        {},
        None,
    ),
    "mxfp4": (
        lambda quant_config, moe_config, experts_cls: make_mxfp4_moe_kernel(
            quant_config,
            moe_config,
            experts_cls,
            Mxfp4MoeBackend.CUTLASS_MXFP4_MXFP4,
        ),
        TritonExperts,
        {},
        {},
        "Using %s",
    ),
    "nvfp4": (
        lambda quant_config, moe_config, experts_cls: make_nvfp4_moe_kernel(
            quant_config,
            moe_config,
            experts_cls,
            NvFp4MoeBackend.FLASHINFER_TRTLLM,
            per_token_activation=True,
        ),
        TritonExperts,
        {"input_dtype": torch.bfloat16},
        {"per_token_activation": True},
        None,
    ),
    # MARLIN consumes A16, so `per_token_activation` must be dropped rather
    # than forwarded: MarlinExperts takes no such kwarg and the W4A16 quant
    # config already selects the A16 path.
    "nvfp4_marlin": (
        lambda quant_config, moe_config, experts_cls: make_nvfp4_moe_kernel(
            quant_config,
            moe_config,
            experts_cls,
            NvFp4MoeBackend.MARLIN,
            per_token_activation=True,
        ),
        MarlinExperts,
        {"input_dtype": None},
        {},
        None,
    ),
    # Same MARLIN build on the default (per_token_activation=False) path, where
    # forwarding the flag is an outright TypeError from MarlinExperts.
    "nvfp4_marlin_a16": (
        lambda quant_config, moe_config, experts_cls: make_nvfp4_moe_kernel(
            quant_config,
            moe_config,
            experts_cls,
            NvFp4MoeBackend.MARLIN,
        ),
        MarlinExperts,
        {"input_dtype": None},
        {},
        None,
    ),
    "unquantized": (
        lambda quant_config, moe_config, experts_cls: make_unquantized_moe_kernel(
            quant_config, moe_config, UnquantizedMoeBackend.TRITON, experts_cls
        ),
        TritonExperts,
        {},
        {},
        "Using %s MoE backend",
    ),
    "w4a8": (
        lambda quant_config, moe_config, experts_cls: make_w4a8_moe_kernel(
            W4A8MoeBackend.CUTLASS,
            quant_config,
            moe_config,
            experts_cls,
            torch.zeros(1),
            torch.zeros(1),
            128,
        ),
        CutlassExpertsW4A8Fp8,
        {},
        {"group_size": 128},
        None,
    ),
}


@pytest.mark.parametrize(
    ("supported", "reason", "available_backends", "expected_log", "expected_error"),
    [
        pytest.param(
            0,
            None,
            [Int8MoeBackend.TRITON, Int8MoeBackend.HUMMING],
            "Using TRITON Int8 MoE backend out of potential backends: "
            "['TRITON', 'HUMMING'].",
            None,
            id="first-supported-lists-candidates",
        ),
        pytest.param(
            1,
            "not for this deployment",
            None,
            "Using TRITON Int8 MoE backend.",
            None,
            id="second-supported",
        ),
        pytest.param(
            None,
            "rejected by the kernel",
            None,
            None,
            "since rejected by the kernel",
            id="unsupported-with-reason",
        ),
        pytest.param(
            None,
            None,
            None,
            None,
            "does not support the deployment configuration.",
            id="unsupported-without-reason",
        ),
    ],
)
def test_return_or_raise(
    supported, reason, available_backends, expected_log, expected_error, monkeypatch
):
    """Picks the first supported kernel class (logging the unified message) or
    raises `ValueError` with the last rejection reason."""
    logger = Mock()
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.oracle.base.logger", logger
    )
    kernel_classes = [TritonExperts, BatchedTritonExperts]
    for index, kernel_class in enumerate(kernel_classes):
        monkeypatch.setattr(
            kernel_class,
            "is_supported_config",
            staticmethod(
                lambda *_, supported_here=index == supported, why=reason: (
                    supported_here,
                    why,
                )
            ),
        )
    oracle = Int8MoEKernelOracle(make_dummy_moe_config(), None, None)

    if expected_error is not None:
        with pytest.raises(ValueError, match=expected_error):
            oracle.return_or_raise(
                Int8MoeBackend.TRITON, available_backends, kernel_classes
            )
        assert not any(
            logged.args[0].startswith("Using")
            for logged in logger.debug_once.call_args_list
        )
        return

    backend, kernel_class = oracle.return_or_raise(
        Int8MoeBackend.TRITON, available_backends, kernel_classes
    )
    assert backend is Int8MoeBackend.TRITON
    assert kernel_class is kernel_classes[supported]
    assert logger.debug_once.call_args_list[-1] == call(expected_log)


# oracle class -> a backend it maps to kernel classes for.
TRY_BACKEND_CASES = [
    pytest.param(Fp8MoEKernelOracle, Fp8MoeBackend.TRITON, id="fp8"),
    pytest.param(Int8MoEKernelOracle, Int8MoeBackend.TRITON, id="int8"),
    pytest.param(WNA16MoEKernelOracle, WNA16MoEBackend.TRITON, id="int_wna16"),
    pytest.param(Mxfp4MoEKernelOracle, Mxfp4MoeBackend.MARLIN, id="mxfp4"),
    pytest.param(NvFp4MoEKernelOracle, NvFp4MoeBackend.MARLIN, id="nvfp4"),
    pytest.param(
        UnquantizedMoEKernelOracle, UnquantizedMoeBackend.TRITON, id="unquantized"
    ),
    pytest.param(W4A8Int8MoEKernelOracle, W4A8Int8MoeBackend.CPU_INT4, id="w4a8_int8"),
    pytest.param(Mxfp8MoEKernelOracle, Fp8MoeBackend.MARLIN, id="mxfp8"),
]


@pytest.mark.parametrize(("oracle_class", "backend"), TRY_BACKEND_CASES)
def test_try_backend(oracle_class, backend, monkeypatch):
    """Each oracle class carries its own backend -> kernel-class mapping, and
    `try_backend` probes exactly that list: first supported wins and the reason
    of every rejection is returned, with an optional caller-supplied list
    (mxfp4's LoRA-aware candidates)."""
    oracle = oracle_class(make_dummy_moe_config())
    candidates = oracle.backend_to_kernel_cls(backend)
    assert candidates
    assert all(issubclass(candidate, mk.FusedMoEExperts) for candidate in candidates)

    for candidate in candidates:
        rejection = f"{candidate.__name__} rejected"
        monkeypatch.setattr(
            candidate,
            "is_supported_config",
            staticmethod(lambda *_, why=rejection: (False, why)),
        )
    assert oracle.try_backend(backend) == (
        None,
        [(candidate, f"{candidate.__name__} rejected") for candidate in candidates],
    )

    monkeypatch.setattr(
        candidates[-1], "is_supported_config", staticmethod(lambda *_: (True, None))
    )
    assert oracle.try_backend(backend) == (
        candidates[-1],
        [
            (candidate, f"{candidate.__name__} rejected")
            for candidate in candidates[:-1]
        ],
    )

    monkeypatch.setattr(
        TritonExperts, "is_supported_config", staticmethod(lambda *_: (True, None))
    )
    assert oracle.try_backend(backend, [TritonExperts]) == (TritonExperts, [])


def test_activation_format_is_derived_from_config() -> None:
    """`activation_format` predicts the prepare/finalize layout and is derived
    from the MoE config rather than stored on the oracle."""
    moe_config = make_dummy_moe_config()
    assert moe_config.activation_format == mk.FusedMoEActivationFormat.Standard

    # An explicitly requested batched_triton backend runs a batched P/F even
    # without a batched parallel config; this is what upgrades TRITON to
    # BATCHED_TRITON in select_unquantized_moe_backend.
    moe_config.moe_backend = "batched_triton"
    assert moe_config.activation_format == mk.FusedMoEActivationFormat.BatchedExperts


@pytest.mark.parametrize("unknown", [False, True], ids=["explicit", "unknown"])
@pytest.mark.parametrize("oracle", SELECT_CASES)
def test_explicit_moe_backend(oracle, unknown, monkeypatch):
    """`--moe-backend=<name>` reaches the shared selection helper with the
    mapped backend, or raises for an unknown name."""
    select, map_backend, runner_backend, oracle_name = SELECT_CASES[oracle]
    if oracle == "w4a8_int8":
        # The W4A8 INT8 oracle only exposes backends on CPU.
        monkeypatch.setattr(current_platform, "is_cpu", lambda: True)
    moe_config = make_dummy_moe_config()
    moe_config.moe_backend = "not-a-backend" if unknown else runner_backend

    if unknown:
        with pytest.raises(ValueError, match=f"not supported for {oracle_name} MoE"):
            select(moe_config)
        return

    expected_backend = map_backend(runner_backend)
    try:
        selected_backend, selected_experts_class = select(moe_config)
    except ValueError as error:
        # Unsupported on this platform: the mapped backend must be the rejected
        # one, i.e. the override was not silently dropped or remapped.
        assert f"'{expected_backend.value}'" in str(error)
    else:
        assert selected_backend is expected_backend
        assert selected_experts_class is not None


@pytest.mark.parametrize(
    ("use_aiter", "use_aiter_moe", "aiter_supported", "expected"),
    [
        pytest.param("1", None, False, Fp8MoeBackend.TRITON, id="global-falls-back"),
        pytest.param("1", None, True, Fp8MoeBackend.AITER, id="global-prefers-aiter"),
        pytest.param("1", "1", False, None, id="explicit-moe-raises"),
        pytest.param("1", "0", True, Fp8MoeBackend.TRITON, id="moe-disabled"),
        pytest.param("0", None, True, Fp8MoeBackend.TRITON, id="global-disabled"),
    ],
)
@pytest.mark.usefixtures("default_vllm_config")
def test_fp8_aiter_env_selection(
    use_aiter, use_aiter_moe, aiter_supported, expected, monkeypatch
):
    """`VLLM_ROCM_USE_AITER=1` alone only prefers AITER FP8 MoE and falls back
    when it cannot serve the layer; an explicit `VLLM_ROCM_USE_AITER_MOE=1`
    still raises, and either flag set to 0 removes AITER."""
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", use_aiter)
    if use_aiter_moe is None:
        monkeypatch.delenv("VLLM_ROCM_USE_AITER_MOE", raising=False)
    else:
        monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", use_aiter_moe)
    monkeypatch.setattr(rocm_aiter_ops, "is_rdna_aiter_enabled", lambda: False)
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.oracle.fp8._get_priority_backends",
        lambda *_: [Fp8MoeBackend.AITER, Fp8MoeBackend.TRITON],
    )
    oracle = Fp8MoEKernelOracle(make_dummy_moe_config())
    for backend, supported in [
        (Fp8MoeBackend.AITER, aiter_supported),
        (Fp8MoeBackend.TRITON, True),
    ]:
        for kernel_class in oracle.backend_to_kernel_cls(backend):
            monkeypatch.setattr(
                kernel_class,
                "is_supported_config",
                staticmethod(lambda *_, ok=supported: (ok, None if ok else "no")),
            )

    def select():
        return select_fp8_moe_backend(
            make_dummy_moe_config(), None, None, allow_vllm_cutlass=True
        )

    if expected is None:
        with pytest.raises(ValueError, match="AITER"):
            select()
        return
    assert select()[0] is expected


def _oot_experts(weight_key) -> type[TritonExperts]:
    """Experts for one weight key, storing w2 (scales) transposed (doubled)."""

    class OOTExperts(TritonExperts):
        @staticmethod
        def is_supported_config(cls, moe_config, key, act_key, act_format):
            return key == weight_key, f"supports only {weight_key}"

        @staticmethod
        def _supports_quant_scheme(key, act_key):
            return key == weight_key

        @staticmethod
        def prepare_fp8_weights(layer, w13, w2, w13_scale, w2_scale, a13, a2):
            return w13, w2.transpose(1, 2), w13_scale, w2_scale * 2

    return OOTExperts


@pytest.fixture
def oot_backends(monkeypatch):
    """Register `int4`, `foo` and `bar` backends, without in-tree FP8 kernels."""
    backends = {
        "oot_int4": _oot_experts(kInt4Static),
        "foo": _oot_experts(kFp8Static128BlockSym),
        "bar": _oot_experts(kFp8Static128BlockSym),
    }
    monkeypatch.setattr(current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(current_platform, "get_moe_backends", lambda: backends)
    monkeypatch.setattr(fp8_oracle, "backend_to_kernel_cls", lambda backend: [])
    return backends


def _select_fp8(moe_backend, weight_key=kFp8Static128BlockSym):
    config = make_dummy_moe_config()
    config.moe_backend = moe_backend
    return select_fp8_moe_backend(config, weight_key, kFp8Dynamic128Sym)


@pytest.mark.parametrize(
    ("moe_backend", "expected"), [("auto", "foo"), ("foo", "foo"), ("bar", "bar")]
)
@pytest.mark.usefixtures("default_vllm_config")
def test_fp8_selects_oot_backend(moe_backend, expected, oot_backends):
    """`auto` takes the platform's first supported backend; a name forces one."""
    backend, experts_cls = _select_fp8(moe_backend)
    assert backend is Fp8MoeBackend.OOT
    assert experts_cls is oot_backends[expected]


@pytest.mark.usefixtures("default_vllm_config")
def test_fp8_rejects_unsupported_oot_backend(oot_backends):
    with pytest.raises(ValueError, match="'oot_int4' does not support"):
        _select_fp8("oot_int4")
    with pytest.raises(ValueError, match="Expected one of .*'foo', 'bar'"):
        _select_fp8("baz")


@pytest.mark.usefixtures("default_vllm_config")
def test_fp8_without_supported_oot_backend(oot_backends):
    """Selection falls back, but the reasons are visible without debug logs,
    since the layer may be left without a kernel."""
    with patch.object(oracle_base.logger, "warning_once") as warning:
        assert _select_fp8("auto", kFp8StaticTensorSym) == (Fp8MoeBackend.NONE, None)
    message, *args = warning.call_args.args
    assert "supports only" in message % tuple(args)

    oot_backends.clear()
    assert _select_fp8("auto") == (Fp8MoeBackend.NONE, None)


def test_fp8_oot_backend_resolves_weight_block_shape(oot_backends):
    """Block-FP8 layers map an explicit backend before selecting it."""
    config = make_dummy_moe_config(hidden_dim=128, intermediate_size=128)
    config.moe_backend = "foo"
    assert resolve_fp8_moe_weight_block_shape(
        config, [128, 128], kFp8Dynamic128Sym, is_checkpoint_fp8_serialized=True
    ) == ([128, 128], None)


@pytest.mark.usefixtures("default_vllm_config")
def test_fp8_oot_backend_converts_weights(oot_backends):
    """The FP8 oracle applies the selected experts' conversion."""
    _, experts_cls = _select_fp8("foo")
    w13, w2 = torch.empty(2, 16, 4), torch.empty(2, 4, 8)
    scale = torch.ones(2)
    new_w13, new_w2, new_w13_scale, new_w2_scale = convert_to_fp8_moe_kernel_format(
        experts_cls, torch.nn.Module(), w13, w2, scale, scale, None, None
    )
    assert new_w13 is w13
    assert new_w2.shape == (2, 8, 4)
    assert new_w13_scale is scale
    torch.testing.assert_close(new_w2_scale, scale * 2, rtol=0, atol=0)


@pytest.mark.usefixtures("default_vllm_config", "dist_init")
def test_modelopt_fp8_converts_oot_weights(oot_backends):
    """Quant methods must hand their selected experts to the oracle."""
    oot_backends["baz"] = _oot_experts(kFp8StaticTensorSym)
    method = ModelOptFp8MoEMethod(
        ModelOptFp8Config("FP8", True, None, []), make_dummy_moe_config()
    )
    layer = torch.nn.Module()
    layer._expert_routing_tables = lambda: None
    method.create_weights(
        layer, 1, 4, 8, torch.bfloat16, weight_loader=lambda *args, **kwargs: None
    )
    # Not `process_weights_after_loading`: its requantization needs a CUDA op.
    method._setup_kernel(
        layer,
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale.max(dim=1).values,
        layer.w2_weight_scale,
        layer.w13_input_scale,
        layer.w2_input_scale,
    )
    assert layer.w2_weight.shape == (1, 8, 4)


def test_oot_backend_names_are_accepted_by_config(oot_backends):
    """Registered names pass the CLI and configs; unknown ones still fail."""
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    assert parser.parse_args(["--moe-backend", "foo"]).moe_backend == "foo"
    assert KernelConfig(moe_backend="bar").moe_backend == "bar"
    with pytest.raises(ValueError, match="Unknown moe_backend='baz'"):
        KernelConfig(moe_backend="baz")

    # `EngineArgs` assigns the field, which skips the field validator.
    config = VllmConfig()
    config.kernel_config.moe_backend = "baz"
    with pytest.raises(ValueError, match="Unknown moe_backend='baz'"):
        config.kernel_config.set_platform_defaults(config)


_FORMAT = mk.FusedMoEActivationFormat


@pytest.mark.parametrize(
    ("experts_format", "pf_format", "accepted"),
    [
        (_FORMAT.Standard, _FORMAT.Standard, True),
        (_FORMAT.BatchedExperts, _FORMAT.BatchedExperts, True),
        # A padding-aware experts class consumes the unpadded layout; the
        # reverse is not valid, so the check must be one-directional.
        (_FORMAT.PaddedStandard, _FORMAT.Standard, True),
        (_FORMAT.Standard, _FORMAT.PaddedStandard, False),
        (_FORMAT.Standard, _FORMAT.BatchedExperts, False),
        (_FORMAT.BatchedExperts, _FORMAT.Standard, False),
    ],
    ids=[
        "standard-standard",
        "batched-batched",
        "padded-experts-standard-pf",
        "standard-experts-padded-pf",
        "standard-experts-batched-pf",
        "batched-experts-standard-pf",
    ],
)
def test_make_moe_kernel_activation_format_superset(
    experts_format: mk.FusedMoEActivationFormat,
    pf_format: mk.FusedMoEActivationFormat,
    accepted: bool,
    monkeypatch,
) -> None:
    """The experts' format must be a superset of the prepare/finalize's rather
    than equal to it, so `PaddedStandard` experts pair with a `Standard`
    prepare/finalize but not the other way round."""
    sentinel = object()
    prepare_finalize = SimpleNamespace(
        activation_format=pf_format,
        max_num_tokens_per_rank=lambda: 64,
        num_dispatchers=lambda: 3,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.oracle.base.maybe_make_prepare_finalize",
        lambda **kwargs: prepare_finalize,
    )
    monkeypatch.setattr(mk, "FusedMoEKernel", lambda pf, experts: sentinel)
    monkeypatch.setattr(TritonExperts, "__init__", lambda self, **kwargs: None)
    monkeypatch.setattr(
        TritonExperts, "activation_format", staticmethod(lambda: experts_format)
    )

    def assemble():
        return make_moe_kernel(
            SimpleNamespace(is_block_quantized=True),
            make_dummy_moe_config(),
            TritonExperts,
        )

    if accepted:
        assert assemble() is sentinel
        return

    with pytest.raises(ValueError, match="expects .* activations"):
        assemble()


@pytest.mark.parametrize("batched", [False, True], ids=["standard", "batched"])
@pytest.mark.parametrize("mismatched", [False, True], ids=["matching", "mismatched"])
@pytest.mark.parametrize("oracle", ASSEMBLY_CASES)
def test_make_moe_kernel_assembly(oracle, mismatched, batched, monkeypatch):
    """All oracles assemble prepare/finalize + experts through the shared
    helper: same contract, per-oracle extras preserved."""
    (
        make_kernel,
        experts_cls,
        expected_prepare_finalize_kwargs,
        expected_experts_kwargs,
        experts_log,
    ) = ASSEMBLY_CASES[oracle]
    quant_config = ASSEMBLY_QUANT_CONFIGS.get(
        oracle, SimpleNamespace(is_block_quantized=True)
    )
    moe_config = make_dummy_moe_config()
    prepare_finalize_kwargs: dict = {}
    experts_kwargs: dict = {}
    sentinel = object()
    logger = Mock()
    prepare_finalize = SimpleNamespace(
        activation_format=(
            mk.FusedMoEActivationFormat.BatchedExperts
            if batched
            else mk.FusedMoEActivationFormat.Standard
        ),
        max_num_tokens_per_rank=lambda: 64,
        num_dispatchers=lambda: 3,
    )

    def fake_prepare_finalize(**kwargs):
        prepare_finalize_kwargs.update(kwargs)
        return prepare_finalize

    def record_experts_init(self, **kwargs):
        experts_kwargs.update(kwargs)

    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.oracle.base.maybe_make_prepare_finalize",
        fake_prepare_finalize,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.oracle.base.logger", logger
    )
    monkeypatch.setattr(
        mk, "FusedMoEKernel", lambda prepare_finalize, experts: sentinel
    )
    monkeypatch.setattr(experts_cls, "__init__", record_experts_init)
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.oracle.mxfp4."
        "_validate_mxfp4_experts_config",
        lambda *args, **kwargs: None,
    )
    experts_format = (
        mk.FusedMoEActivationFormat.Standard
        if batched
        else mk.FusedMoEActivationFormat.BatchedExperts
    )
    if not mismatched:
        experts_format = prepare_finalize.activation_format
    monkeypatch.setattr(
        experts_cls, "activation_format", staticmethod(lambda: experts_format)
    )

    if mismatched:
        with pytest.raises(ValueError, match="expects .* activations"):
            make_kernel(quant_config, moe_config, experts_cls)
        return

    assert make_kernel(quant_config, moe_config, experts_cls) is sentinel

    assert prepare_finalize_kwargs["moe"] is moe_config
    assert prepare_finalize_kwargs["quant_config"] is quant_config
    assert prepare_finalize_kwargs["routing_tables"] is None
    assert prepare_finalize_kwargs["allow_new_interface"] is True
    assert prepare_finalize_kwargs["use_monolithic"] is False
    assert prepare_finalize_kwargs.get("input_dtype") == (
        expected_prepare_finalize_kwargs.get("input_dtype")
    )

    actual_experts_kwargs = {
        key: value
        for key, value in experts_kwargs.items()
        if key
        not in ("moe_config", "quant_config", "max_num_tokens", "num_dispatchers")
    }
    if oracle == "w4a8":
        # The stride tensors are opaque here; only their presence matters.
        assert isinstance(actual_experts_kwargs.pop("b_strides1"), torch.Tensor)
        assert isinstance(actual_experts_kwargs.pop("b_strides2"), torch.Tensor)
    assert actual_experts_kwargs == expected_experts_kwargs
    assert experts_kwargs.get("max_num_tokens") == (64 if batched else None)
    assert experts_kwargs.get("num_dispatchers") == (3 if batched else None)

    assert logger.info_once.call_args_list == [call("Using %s", "SimpleNamespace")]
    assert logger.debug_once.call_args_list == (
        [call(experts_log, experts_cls.__name__)] if experts_log is not None else []
    )


def test_make_kernel_delegates() -> None:
    """`UnquantizedMoEKernelOracle.make_kernel` delegates to the module fn."""
    quant_config = object()
    moe_config = object()
    sentinel_kernel = object()
    with patch(
        "vllm.model_executor.layers.fused_moe.oracle.unquantized."
        "make_unquantized_moe_kernel",
        return_value=sentinel_kernel,
    ) as mocked:
        built_kernel = UnquantizedMoEKernelOracle(make_dummy_moe_config()).make_kernel(
            quant_config,
            moe_config,
            UnquantizedMoeBackend.TRITON,
            TritonExperts,
        )

    mocked.assert_called_once_with(
        quant_config,
        moe_config,
        UnquantizedMoeBackend.TRITON,
        TritonExperts,
        None,  # routing_tables default
    )
    assert built_kernel is sentinel_kernel


@pytest.mark.parametrize(
    ("strict", "expected"),
    [(False, NvFp4MoeBackend.MARLIN), (True, NvFp4MoeBackend.EMULATION)],
)
def test_strict_quant_scheme_skips_activation_fallbacks(monkeypatch, strict, expected):
    """Marlin runs NVFP4 W4A4 layers as W4A16. VLLM_STRICT_QUANT_SCHEME keeps the
    backend priority order but skips such fallbacks; emulation honors W4A4."""
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", str(int(strict)))
    kernels = {
        NvFp4MoeBackend.MARLIN: MarlinExperts,
        NvFp4MoeBackend.EMULATION: Nvfp4QuantizationEmulationTritonExperts,
    }
    for k_cls in kernels.values():
        monkeypatch.setattr(
            k_cls, "_supports_current_device", staticmethod(lambda: True)
        )
    monkeypatch.setattr(
        nvfp4_oracle,
        "backend_to_kernel_cls",
        lambda backend: [kernels[backend]] if backend in kernels else [],
    )

    backend, experts_cls = select_nvfp4_moe_backend(
        make_dummy_moe_config(hidden_dim=256, intermediate_size=256),
        weight_key=kNvfp4Static,
        activation_key=kNvfp4Dynamic,
    )
    assert (backend, experts_cls) == (expected, kernels[expected])


@pytest.mark.parametrize("strict", [False, True])
def test_fp8_marlin_moe_runs_w8a8_as_w8a16_unless_strict(monkeypatch, strict):
    """Marlin only runs unquantized activations, so the FP8 oracle must resolve
    W8A8 layers to W8A16 for it rather than lose the Marlin fallback."""
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", str(int(strict)))
    monkeypatch.setattr(
        MarlinExperts, "_supports_current_device", staticmethod(lambda: True)
    )
    config = make_dummy_moe_config(hidden_dim=256, intermediate_size=256)
    config.moe_backend = "marlin"

    if strict:
        with pytest.raises(ValueError, match="VLLM_STRICT_QUANT_SCHEME"):
            select_fp8_moe_backend(config, kFp8Static128BlockSym, kFp8Dynamic128Sym)
    else:
        assert select_fp8_moe_backend(
            config, kFp8Static128BlockSym, kFp8Dynamic128Sym
        ) == (Fp8MoeBackend.MARLIN, MarlinExperts)


@pytest.mark.parametrize("strict", [False, True])
def test_mxfp4_marlin_moe_runs_w4a4_as_w4a16_unless_strict(monkeypatch, strict):
    """The MXFP4 oracle probes each backend with its own activation key, so it
    must drop its BF16 fallback candidates itself under strict mode."""
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", str(int(strict)))
    monkeypatch.setattr(
        MarlinExperts, "_supports_current_device", staticmethod(lambda: True)
    )
    monkeypatch.setattr(mxfp4_oracle, "_user_moe_activation_override", lambda: None)
    monkeypatch.setattr(
        mxfp4_oracle, "_user_moe_activation_override_is_set", lambda: False
    )
    config = make_dummy_moe_config(hidden_dim=256, intermediate_size=256)
    config.moe_backend = "marlin"

    if strict:
        with pytest.raises(ValueError, match="VLLM_STRICT_QUANT_SCHEME"):
            mxfp4_oracle.select_mxfp4_moe_backend(config, kMxfp4Dynamic)
    else:
        assert mxfp4_oracle.select_mxfp4_moe_backend(config, kMxfp4Dynamic) == (
            Mxfp4MoeBackend.MARLIN,
            MarlinExperts,
        )


def test_rdna3_int4_int8_experts_check_the_activation_key():
    """The int8-activation experts serve only a kInt8Dynamic32Sym request,
    unlike their weight-only Triton WNA16 parent."""
    assert Rdna3Int4Int8Experts._supports_quant_scheme(kInt4Static, kInt8Dynamic32Sym)
    for key in (None, kInt8DynamicTokenSym, kFp8DynamicTokenSym):
        executed = Rdna3Int4Int8Experts.executed_activation_key(kInt4Static, key)
        assert not Rdna3Int4Int8Experts._supports_quant_scheme(kInt4Static, executed)
    assert TritonWNA16Experts.executed_activation_key(kInt4Static, None) is None


@pytest.mark.parametrize(
    ("activation", "moe_backend", "int8_kernel_built", "strict", "expected"),
    [
        pytest.param(None, "auto", True, False, "TRITON", id="default-stays-16-bit"),
        pytest.param(
            "int8_per_group_32", "auto", True, False, "RDNA3_INT4_INT8", id="int8"
        ),
        pytest.param(
            "int8_per_group_32", "auto", False, False, "TRITON", id="int8-fallback"
        ),
        pytest.param(
            "int8_per_group_32",
            "auto",
            False,
            True,
            NotImplementedError,
            id="int8-fallback-strict",
        ),
        pytest.param("fp8_per_token", "auto", True, False, "TRITON", id="fp8"),
        pytest.param(
            None, "rdna3_int4_int8", True, False, "RDNA3_INT4_INT8", id="explicit"
        ),
        pytest.param(
            "fp8_per_token",
            "rdna3_int4_int8",
            True,
            False,
            ValueError,
            id="explicit-other-activation",
        ),
        pytest.param(
            "int8_per_group_32", "triton", True, False, "TRITON", id="explicit-16-bit"
        ),
        pytest.param(
            "int8_per_group_32",
            "triton",
            True,
            True,
            ValueError,
            id="explicit-16-bit-strict",
        ),
    ],
)
def test_wna16_dispatches_on_moe_activation(
    monkeypatch, activation, moe_backend, int8_kernel_built, strict, expected
):
    """`--quantization-config.moe.activation int8_per_group_32` selects the
    RDNA3 int4 x int8 backend; without a request it is never auto-selected, and
    a request no backend runs falls back to 16-bit activations unless
    VLLM_STRICT_QUANT_SCHEME forbids it."""
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", str(int(strict)))
    moe_args = None if activation is None else QuantSpec(activation=activation)
    monkeypatch.setattr(
        int_wna16_oracle,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(
            model_config=SimpleNamespace(
                quantization_config=QuantizationConfigArgs(moe=moe_args)
            )
        ),
    )
    monkeypatch.setattr(
        int_wna16_oracle,
        "_get_priority_backends",
        lambda: [WNA16MoEBackend.RDNA3_INT4_INT8, WNA16MoEBackend.TRITON],
    )

    def is_supported_config(cls, moe_config, weight_key, activation_key, fmt):
        if cls is Rdna3Int4Int8Experts and not int8_kernel_built:
            return False, "kernel not built"
        executed = cls.executed_activation_key(weight_key, activation_key)
        if not cls._supports_quant_scheme(weight_key, executed):
            return False, f"quantization scheme {weight_key}x{executed}"
        return True, None

    for kernel_cls in (TritonWNA16Experts, Rdna3Int4Int8Experts):
        monkeypatch.setattr(
            kernel_cls, "is_supported_config", staticmethod(is_supported_config)
        )
    config = make_dummy_moe_config(hidden_dim=256, intermediate_size=256)
    config.moe_backend = moe_backend

    def select():
        return select_wna16_moe_backend(config, kInt4Static, object(), False, False)

    if not isinstance(expected, str):
        with pytest.raises(expected):
            select()
        return
    backend, experts_cls = select()
    assert backend is WNA16MoEBackend[expected]
    assert experts_cls is int_wna16_oracle.backend_to_kernel_cls(backend)[0]


def test_humming_moe_executed_activation_follows_conversion(monkeypatch):
    """Humming runs the input schema its weights are converted with: the W4A8
    oracle converts for FP8 activations, the FP8 oracle for unquantized ones."""
    monkeypatch.delenv("VLLM_HUMMING_INPUT_QUANT_CONFIG", raising=False)
    executed = HummingGroupedExperts.executed_activation_key
    assert executed(kInt4Static, kFp8DynamicTokenSym) == kFp8DynamicTokenSym
    assert executed(kFp8Static128BlockSym, kFp8Dynamic128Sym) is None


def test_hpc_clamp_rejected_during_backend_selection():
    """Exclude HPC before selection so automatic mode can use another kernel."""
    from vllm.model_executor.layers.fused_moe.hpc_moe import HPCExperts

    config = make_dummy_moe_config(hidden_dim=128, intermediate_size=128)
    config.swiglu_limit = 10.0
    supported, reason = HPCExperts.is_supported_config(
        HPCExperts,
        config,
        kFp8Static128BlockSym,
        kFp8Dynamic128Sym,
        HPCExperts.activation_format(),
    )
    assert not supported
    assert reason is not None and "SwiGLU clamp" in reason


_NVFP4_LAYER = "model.layers.0.mlp.experts"
nan, inf = float("nan"), float("inf")


def _nvfp4_routed_experts(ep_rank: int | None = None) -> RoutedExperts:
    """A 4-expert layer; with `ep_rank`, that rank of 2 EP ranks (2 experts)."""
    config = make_dummy_moe_config(num_experts=4, hidden_dim=128, intermediate_size=64)
    if ep_rank is not None:
        parallel = dataclasses.replace(
            config.moe_parallel_config, ep_size=2, ep_rank=ep_rank, use_ep=True
        )
        config = dataclasses.replace(
            config, moe_parallel_config=parallel, num_local_experts=2
        )
    expert_map_manager = ExpertMapManager(
        max_num_batched_tokens=8,
        top_k=1,
        global_num_experts=4,
        num_redundant_experts=0,
        num_expert_group=None,
        moe_parallel_config=config.moe_parallel_config,
        placement_strategy="linear",
        enable_eplb=False,
    )
    return RoutedExperts(_NVFP4_LAYER, torch.bfloat16, config, None, expert_map_manager)


def _convert_nvfp4_activation_scales(
    backend: NvFp4MoeBackend,
    a13_scale: list[list[float]],
    a2_scale: list[float],
    layer: RoutedExperts | None = None,
    use_a16: bool = False,
    is_act_and_mul: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Convert zero NVFP4 weights (hidden size 128, intermediate size 64) with
    these activation scales, one per w13 shard of each expert (gate and up when
    `is_act_and_mul`); return the activation scales the backend gets."""
    num_experts = len(a2_scale)
    w13_rows = 128 if is_act_and_mul else 64
    # FlashInfer's TRT-LLM weight shuffle takes CUDA tensors only.
    device = "cuda" if backend == NvFp4MoeBackend.FLASHINFER_TRTLLM else "cpu"
    w13 = torch.zeros(num_experts, w13_rows, 64, dtype=torch.uint8, device=device)
    w2 = torch.zeros(num_experts, 128, 32, dtype=torch.uint8, device=device)
    fp8 = torch.float8_e4m3fn
    out = convert_to_nvfp4_moe_kernel_format(
        nvfp4_backend=backend,
        layer=layer if layer is not None else _nvfp4_routed_experts(),
        w13=w13,
        w13_scale=torch.ones(num_experts, w13_rows, 8, device=device).to(fp8),
        w13_scale_2=torch.ones(num_experts),
        a13_scale=torch.tensor(a13_scale),
        w2=w2,
        w2_scale=torch.ones(num_experts, 128, 4, device=device).to(fp8),
        w2_scale_2=torch.ones(num_experts),
        a2_scale=torch.tensor(a2_scale),
        is_act_and_mul=is_act_and_mul,
        use_a16=use_a16,
    )
    return out[3], out[7]


def _nvfp4_fill_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and "uncalibrated" in r.getMessage()
    ]


# The block-scale swizzle of these backends moves the scales to the GPU.
needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the block-scale swizzle needs a GPU"
)
# The TRT-LLM weight shuffle runs FlashInfer's FP4 kernels on CUDA tensors.
requires_flashinfer_sm100 = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not has_flashinfer()
    or not current_platform.has_device_capability(100),
    reason="Requires FlashInfer and SM100 or newer",
)


@pytest.mark.parametrize("uncalibrated", [nan, 0.0, inf], ids=["nan", "zero", "inf"])
@pytest.mark.parametrize(
    "backend,expected_a13,expected_a2",
    [
        # Per-expert scales: the largest of each expert's w13 row.
        pytest.param(
            NvFp4MoeBackend.VLLM_CUTLASS,
            [2.0, 4.0, 6.0, 6.0],
            [1.0, 2.0, 3.0, 3.0],
            marks=needs_gpu,
        ),
        pytest.param(
            NvFp4MoeBackend.B12X,
            [2.0, 4.0, 6.0, 6.0],
            [1.0, 2.0, 3.0, 3.0],
            marks=needs_gpu,
        ),
        # One scale shared by the layer.
        pytest.param(
            NvFp4MoeBackend.FLASHINFER_CUTLASS, [6.0] * 4, [3.0] * 4, marks=needs_gpu
        ),
        pytest.param(
            NvFp4MoeBackend.FLASHINFER_CUTEDSL, [6.0] * 4, [3.0] * 4, marks=needs_gpu
        ),
        pytest.param(
            NvFp4MoeBackend.FLASHINFER_CUTEDSL_BATCHED,
            [6.0] * 4,
            [3.0] * 4,
            marks=needs_gpu,
        ),
        # First in the oracle's priority list: what SM100 selects.
        pytest.param(
            NvFp4MoeBackend.FLASHINFER_TRTLLM,
            [6.0] * 4,
            [3.0] * 4,
            marks=requires_flashinfer_sm100,
        ),
        # The inverse of the shared scale; converts on the CPU.
        (NvFp4MoeBackend.EMULATION, 1 / 6, 1 / 3),
    ],
    ids=[
        "vllm_cutlass",
        "b12x",
        "flashinfer_cutlass",
        "flashinfer_cutedsl",
        "flashinfer_cutedsl_batched",
        "flashinfer_trtllm",
        "emulation",
    ],
)
def test_nvfp4_uncalibrated_expert_gets_largest_activation_scale(
    default_vllm_config,
    disable_log_dedup,
    caplog_vllm,
    backend,
    expected_a13,
    expected_a2,
    uncalibrated,
):
    """An expert that calibration never routed tokens to has no activation
    scale: a ModelOpt checkpoint leaves it out (NaN), a compressed-tensors one
    can store input_global_scale 0 (inf once inverted). Expert 2 takes the
    largest calibrated scale of each tensor; the backend gets only finite,
    positive scales."""
    u = uncalibrated
    a13, a2 = _convert_nvfp4_activation_scales(
        backend, [[1.0, 2.0], [3.0, 4.0], [u, u], [5.0, 6.0]], [1.0, 2.0, u, 3.0]
    )

    for scale in (a13, a2):
        assert scale is not None and bool((scale.isfinite() & (scale > 0)).all())
    torch.testing.assert_close(a13, torch.tensor(expected_a13))
    torch.testing.assert_close(a2, torch.tensor(expected_a2))
    [warning] = _nvfp4_fill_warnings(caplog_vllm)
    assert f"'{_NVFP4_LAYER}'" in warning
    assert "w13 of expert ids [2]" in warning and "w2 of expert ids [2]" in warning


@needs_gpu
def test_nvfp4_uncalibrated_shard_takes_its_own_experts_scale(
    default_vllm_config, disable_log_dedup, caplog_vllm
):
    """Gate and up quantize the same input, so an expert with only its up
    scale missing takes its gate scale, not the largest of the layer."""
    a13, _ = _convert_nvfp4_activation_scales(
        NvFp4MoeBackend.VLLM_CUTLASS,
        [[1.0, 2.0], [3.0, nan], [5.0, 6.0], [7.0, 8.0]],
        [1.0, 2.0, 3.0, 4.0],
    )

    torch.testing.assert_close(a13, torch.tensor([2.0, 3.0, 6.0, 8.0]))
    [warning] = _nvfp4_fill_warnings(caplog_vllm)
    assert "w13 up shard of expert ids [1]" in warning


def test_nvfp4_uncalibrated_single_shard_w13_is_filled(
    default_vllm_config, disable_log_dedup, caplog_vllm
):
    """A non-gated layer has one w13 shard per expert; an uncalibrated one
    takes the largest calibrated scale of the tensor."""
    a13, _ = _convert_nvfp4_activation_scales(
        NvFp4MoeBackend.EMULATION,
        [[1.0], [nan], [3.0], [2.0]],
        [1.0, 2.0, 3.0, 4.0],
        is_act_and_mul=False,
    )

    torch.testing.assert_close(a13, torch.tensor(1 / 3))
    [warning] = _nvfp4_fill_warnings(caplog_vllm)
    assert "w13 of expert ids [1]" in warning


def test_nvfp4_uncalibrated_expert_ids_are_global_under_ep(
    default_vllm_config, disable_log_dedup, caplog_vllm
):
    """Without global input scales an EP rank holds its own experts only: the
    fill comes from them, and the warning names global expert ids."""
    a13, a2 = _convert_nvfp4_activation_scales(
        NvFp4MoeBackend.EMULATION,
        [[1.0, 2.0], [nan, nan]],
        [1.0, nan],
        layer=_nvfp4_routed_experts(ep_rank=1),
    )

    torch.testing.assert_close(a13, torch.tensor(1 / 2))
    torch.testing.assert_close(a2, torch.tensor(1.0))
    [warning] = _nvfp4_fill_warnings(caplog_vllm)
    assert "w13 of expert ids [3]" in warning and "w2 of expert ids [3]" in warning
    assert "among this rank's experts" in warning


def test_nvfp4_rank_without_calibrated_expert_raises_under_ep(default_vllm_config):
    """An EP rank whose experts are all uncalibrated has nothing to fill from;
    the error names this rank's experts, not the whole layer."""
    with pytest.raises(ValueError, match="among this rank's experts") as excinfo:
        _convert_nvfp4_activation_scales(
            NvFp4MoeBackend.EMULATION,
            [[nan, nan], [nan, nan]],
            [nan, nan],
            layer=_nvfp4_routed_experts(ep_rank=1),
        )
    assert "expert ids [2, 3]" in str(excinfo.value)


def test_nvfp4_uncalibrated_activation_scales_refused_when_strict(
    default_vllm_config, monkeypatch
):
    """VLLM_STRICT_QUANT_SCHEME refuses to fill an uncalibrated expert's
    activation scale; the error names the layer and the experts."""
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", "1")
    with pytest.raises(ValueError, match="VLLM_STRICT_QUANT_SCHEME") as excinfo:
        _convert_nvfp4_activation_scales(
            NvFp4MoeBackend.EMULATION, [[1.0, 2.0], [nan, nan]], [1.0, nan]
        )
    assert f"'{_NVFP4_LAYER}'" in str(excinfo.value)
    assert "w13 of expert ids [1]; w2 of expert ids [1]" in str(excinfo.value)
    # A fully calibrated layer still converts under strict mode.
    _convert_nvfp4_activation_scales(
        NvFp4MoeBackend.EMULATION, [[1.0, 2.0], [3.0, 4.0]], [1.0, 2.0]
    )


@pytest.mark.parametrize(
    "a13_scale,a2_scale,error",
    [
        # Nothing calibrated to fill from.
        ([[1.0, 2.0], [3.0, 4.0]], [nan, 0.0], "has no calibrated w2 activation"),
        # A negative scale is corrupt, not uncalibrated.
        ([[1.0, 2.0], [-3.0, 4.0]], [1.0, 2.0], "negative w13 activation"),
    ],
    ids=["all_uncalibrated", "negative"],
)
def test_nvfp4_activation_scales_that_cannot_be_filled_raise(
    default_vllm_config, a13_scale, a2_scale, error
):
    """The load fails, naming the layer, instead of the backend getting the
    tensor."""
    with pytest.raises(ValueError, match=error) as excinfo:
        _convert_nvfp4_activation_scales(NvFp4MoeBackend.EMULATION, a13_scale, a2_scale)
    assert f"'{_NVFP4_LAYER}'" in str(excinfo.value)
    if error.startswith("negative"):
        assert "expert ids [1]" in str(excinfo.value)


@pytest.mark.parametrize(
    "backend,use_a16,strict",
    [
        (NvFp4MoeBackend.MARLIN, False, False),
        (NvFp4MoeBackend.HUMMING, False, False),
        pytest.param(NvFp4MoeBackend.B12X, True, False, marks=needs_gpu),
        pytest.param(NvFp4MoeBackend.FLASHINFER_B12X, False, False, marks=needs_gpu),
        (NvFp4MoeBackend.FLASHINFER_MOE_EP_CUTEDSL, False, False),
        (NvFp4MoeBackend.FLASHINFER_MOE_EP_CUTEDSL, False, True),
    ],
    ids=[
        "marlin",
        "humming",
        "b12x_w4a16",
        "flashinfer_b12x",
        "moe_ep_cutedsl",
        "moe_ep_cutedsl_strict",
    ],
)
def test_nvfp4_weight_only_backends_ignore_activation_scales(
    default_vllm_config,
    disable_log_dedup,
    caplog_vllm,
    monkeypatch,
    backend,
    use_a16,
    strict,
):
    """Weight-only kernels, and kernels that quantize their activations
    themselves, do not need the checkpoint's activation scales here
    (FLASHINFER_MOE_EP_CUTEDSL checks them itself on SM107), so a layer
    without any calibrated one still loads, without a warning, and strict mode
    does not refuse it."""
    if strict:
        monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", "1")
    from vllm.model_executor.layers.quantization.utils import humming

    # The Marlin and Humming repacks need a GPU; they get the weights as given.
    monkeypatch.setattr(
        nvfp4_oracle,
        "prepare_nvfp4_moe_layer_for_marlin",
        lambda **kw: (
            tuple(kw[k] for k in ("w13", "w13_scale", "w13_scale_2", "w2", "w2_scale"))
            + (kw["w2_scale_2"],)
        ),
    )

    def convert_to_humming(layer: RoutedExperts, quant_config: dict) -> None:
        layer.w13_weight_scale = layer.w2_weight_scale = None

    monkeypatch.setattr(
        humming, "convert_to_humming_moe_kernel_format", convert_to_humming
    )

    _convert_nvfp4_activation_scales(
        backend, [[nan, nan], [nan, nan]], [nan, nan], use_a16=use_a16
    )

    assert _nvfp4_fill_warnings(caplog_vllm) == []


def test_compressed_tensors_nvfp4_zero_input_global_scale_is_filled(
    default_vllm_config, disable_log_dedup, caplog_vllm, monkeypatch
):
    """A compressed-tensors checkpoint can store input_global_scale 0 for an expert
    that calibration never routed tokens to. The MoE method inverts it to inf;
    the layer must still end up with the largest calibrated activation scale,
    1 / the smallest nonzero input_global_scale of each tensor."""
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
        compressed_tensors_moe_w4a4_nvfp4 as ct_nvfp4,
    )

    # Backend selection and kernel construction are stubbed; the scale
    # inversion and the conversion to the kernel format are the real ones.
    monkeypatch.setattr(
        ct_nvfp4,
        "select_nvfp4_moe_backend",
        lambda **kwargs: (
            NvFp4MoeBackend.EMULATION,
            Nvfp4QuantizationEmulationTritonExperts,
        ),
    )
    monkeypatch.setattr(ct_nvfp4, "make_nvfp4_moe_kernel", Mock())
    monkeypatch.setattr(
        RoutedExperts,
        "_get_quant_method",
        lambda self, *args, **kwargs: ct_nvfp4.CompressedTensorsW4A4Nvfp4MoEMethod(
            self.moe_config
        ),
    )

    layer = _nvfp4_routed_experts()
    with torch.no_grad():
        for name in ("w13_weight_packed", "w2_weight_packed"):
            getattr(layer, name).zero_()
        for name in (
            "w13_weight_scale",
            "w2_weight_scale",
            "w13_weight_global_scale",
            "w2_weight_global_scale",
        ):
            getattr(layer, name).fill_(1.0)
        # Calibration never routed tokens to expert 2.
        layer.w13_input_global_scale.copy_(
            torch.tensor([[1.0, 1.0], [0.5, 0.5], [0.0, 0.0], [0.25, 0.25]])
        )
        layer.w2_input_global_scale.copy_(torch.tensor([1.0, 0.5, 0.0, 0.2]))

    layer.quant_method.process_weights_after_loading(layer)

    # Emulation keeps the inverse of the largest activation scale of the layer;
    # without the fill that scale is inf and both of these are 0.
    torch.testing.assert_close(layer.w13_input_scale, torch.tensor(0.25))
    torch.testing.assert_close(layer.w2_input_scale, torch.tensor(0.2))
    [warning] = _nvfp4_fill_warnings(caplog_vllm)
    assert f"'{_NVFP4_LAYER}'" in warning
    assert "w13 of expert ids [2]" in warning and "w2 of expert ids [2]" in warning


@pytest.mark.parametrize("in_dtype", [torch.bfloat16, torch.float16])
def test_aiter_unquantized_clamp_requires_bf16(in_dtype):
    """AITER drops (or rejects) the clamp for unquantized fp16, so selection
    must exclude it there and leave bf16 to its other checks."""
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        AiterUnquantizedExperts,
    )

    config = make_dummy_moe_config(
        hidden_dim=128, intermediate_size=128, in_dtype=in_dtype
    )
    config.swiglu_limit = 10.0
    supported, reason = AiterUnquantizedExperts.is_supported_config(
        AiterUnquantizedExperts,
        config,
        None,
        None,
        AiterUnquantizedExperts.activation_format(),
    )
    clamp_rejected = not supported and "SwiGLU clamp" in (reason or "")
    assert clamp_rejected == (in_dtype == torch.float16)


def test_fp8_weights_without_prepare_hook_are_unchanged():
    """`prepare_fp8_weights` is optional: experts without it keep the loaded
    weights."""
    assert not hasattr(TritonExperts, "prepare_fp8_weights")
    weights = (
        torch.empty(2, 16, 4),
        torch.empty(2, 4, 8),
        torch.ones(2),
        torch.ones(2),
    )
    converted = convert_to_fp8_moe_kernel_format(
        TritonExperts, torch.nn.Module(), *weights, None, None
    )
    assert all(a is b for a, b in zip(converted, weights, strict=True))


# These consume the checkpoint layout as is.
_MXFP4_PASSTHROUGH_BACKENDS = (Mxfp4MoeBackend.XPU, Mxfp4MoeBackend.EMULATION)
# Still converted by `convert_gpt_oss_weight_to_mxfp4_moe_kernel_format`.
_MXFP4_GPT_OSS_CONVERTED_BACKENDS = (
    Mxfp4MoeBackend.AITER_MXFP4_MXFP4,
    Mxfp4MoeBackend.AITER_TRITON_MXFP4_MXFP4,
    Mxfp4MoeBackend.AITER_MXFP4_FP8,
)


@pytest.mark.parametrize(
    "backend",
    [
        b
        for b in Mxfp4MoeBackend
        if b != Mxfp4MoeBackend.NONE and b not in _MXFP4_GPT_OSS_CONVERTED_BACKENDS
    ],
    ids=lambda b: b.name,
)
def test_mxfp4_experts_define_prepare_hook(backend):
    """Weight conversion asserts `prepare_mxfp4_weights` at load time, which CPU
    CI never reaches for GPU backends, so check every experts class here."""
    for experts_cls in backend_to_kernel_cls(backend):
        assert hasattr(experts_cls, "prepare_mxfp4_weights"), experts_cls.__name__


@pytest.mark.parametrize("backend", _MXFP4_PASSTHROUGH_BACKENDS, ids=lambda b: b.name)
def test_mxfp4_passthrough_experts_keep_checkpoint_weights(backend):
    weights = (
        torch.empty(2, 16, 4, dtype=torch.uint8),
        torch.empty(2, 8, 4, dtype=torch.uint8),
        torch.empty(2, 16, 1, dtype=torch.uint8),
        torch.empty(2, 8, 1, dtype=torch.uint8),
        torch.zeros(2, 16),
        torch.zeros(2, 8),
    )
    for experts_cls in backend_to_kernel_cls(backend):
        converted = convert_weight_to_mxfp4_moe_kernel_format(
            backend, experts_cls, torch.nn.Module(), *weights
        )
        assert all(a is b for a, b in zip(converted, weights, strict=True))


@pytest.mark.parametrize("quant_method", ["compressed_tensors", "quark"])
def test_nvfp4_moe_loads_dummy_activation_scales(
    default_vllm_config, monkeypatch, quant_method
):
    """`load_format=dummy` fills most float parameters with values of both signs,
    but the conversion refuses a negative activation scale."""
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
        compressed_tensors_moe_w4a4_nvfp4 as ct_nvfp4,
    )
    from vllm.model_executor.layers.quantization.quark import quark_moe
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4Dynamic,
    )
    from vllm.model_executor.model_loader.weight_utils import (
        initialize_single_dummy_weight,
    )

    module = ct_nvfp4 if quant_method == "compressed_tensors" else quark_moe
    monkeypatch.setattr(
        module,
        "select_nvfp4_moe_backend",
        lambda **kwargs: (
            NvFp4MoeBackend.EMULATION,
            Nvfp4QuantizationEmulationTritonExperts,
        ),
    )
    monkeypatch.setattr(module, "make_nvfp4_moe_kernel", Mock())

    def make_method(self, *args, **kwargs):
        if quant_method == "compressed_tensors":
            return ct_nvfp4.CompressedTensorsW4A4Nvfp4MoEMethod(self.moe_config)
        return quark_moe.QuarkNvfp4MoEMethod(self.moe_config, Mock(), kNvfp4Dynamic)

    monkeypatch.setattr(RoutedExperts, "_get_quant_method", make_method)
    layer = _nvfp4_routed_experts()
    for name, param in layer.named_parameters():
        initialize_single_dummy_weight(param, name=name)

    layer.quant_method.process_weights_after_loading(layer)

    # Emulation keeps the inverse of the largest activation scale, 1e-2.
    names = (
        ("w13_input_scale", "w2_input_scale")
        if quant_method == "compressed_tensors"
        else ("w13_input_scale_2", "w2_input_scale_2")
    )
    for name in names:
        torch.testing.assert_close(getattr(layer, name).data, torch.tensor(1e2))
