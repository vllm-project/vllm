# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the oracle helpers shared by every MoE backend: the
`MoEKernelOracle` selection helpers and `make_moe_kernel`.

Backend policy (platform gates, env vars, activation preferences) and the
explicit-backend mapping of INT8/MXFP4/MXFP8/b12x-NVFP4/AITER-unquantized are
covered in the per-oracle tests; only the uncovered cases are exercised here.
No MoE kernel is launched and nothing is platform specific: kernel probing and
prepare/finalize construction are stubbed out, except in
`test_moe_activation_override_reaches_the_kernel`, which builds real MoE layers
on the current GPU.
"""

import enum
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from tests.kernels.moe.utils import make_dummy_moe_config
from tests.quantization.utils import _write_minimal_llama_config
from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import (
    KernelConfig,
    LoadConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.quantization import (
    QuantizationConfigArgs,
    QuantSpec,
    layer_target_spec_scope,
    quant_key_name,
)
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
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
from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info
from vllm.model_executor.model_loader.reload.meta import materialize_meta_tensor
from vllm.model_executor.model_loader.weight_utils import get_quant_config
from vllm.platforms import current_platform
from vllm.utils.argparse_utils import FlexibleArgumentParser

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
    """Register `int4`, `foo` and `bar` backends, without in-tree FP8 kernels.

    In-tree backends report no kernel classes, so selection falls through to the
    registrations. `OOT` keeps the real lookup: an OOT backend's activation key has
    to come from the class it will actually run, so anything that re-derives the
    oracle's classes for it fails here instead of only on an OOT platform.
    """
    backends = {
        "oot_int4": _oot_experts(kInt4Static),
        "foo": _oot_experts(kFp8Static128BlockSym),
        "bar": _oot_experts(kFp8Static128BlockSym),
    }
    in_tree_backend_to_kernel_cls = fp8_oracle.backend_to_kernel_cls

    def backend_to_kernel_cls(backend):
        if backend is Fp8MoeBackend.OOT:
            return in_tree_backend_to_kernel_cls(backend)
        return []

    monkeypatch.setattr(current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(current_platform, "get_moe_backends", lambda: backends)
    monkeypatch.setattr(fp8_oracle, "backend_to_kernel_cls", backend_to_kernel_cls)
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


@pytest.mark.parametrize(("oracle_class", "backend"), TRY_BACKEND_CASES)
def test_requested_activation_is_never_traded(oracle_class, backend):
    """Whatever the oracle, a requested activation is never traded for another
    one, while a key a checkpoint or the model declares may fall back."""
    oracle = oracle_class(make_dummy_moe_config())
    checkpoint_key = kFp8DynamicTokenSym

    with layer_target_spec_scope(QuantSpec(activation=checkpoint_key)):
        assert oracle.check_activation_fallback(backend, checkpoint_key, None)
    assert oracle.check_activation_fallback(backend, checkpoint_key, None) is None

    if oracle_class is UnquantizedMoEKernelOracle:
        # A request needs weight-quantized layers, so this one raises instead of
        # running the unquantized backends it knows.
        with (
            layer_target_spec_scope(QuantSpec(activation=checkpoint_key)),
            pytest.raises(NotImplementedError, match="weight-quantized MoE layers"),
        ):
            select_unquantized_moe_backend(make_dummy_moe_config())


@pytest.mark.parametrize(
    ("emulation", "strict", "expected"),
    [
        (True, False, NvFp4MoeBackend.MARLIN),
        (True, True, NvFp4MoeBackend.EMULATION),
        (False, False, NvFp4MoeBackend.MARLIN),
        (False, True, None),
    ],
)
def test_strict_quant_scheme_skips_activation_fallbacks(
    monkeypatch, emulation, strict, expected
):
    """Marlin runs NVFP4 W4A4 layers as W4A16. VLLM_STRICT_QUANT_SCHEME keeps the
    backend priority order but skips such fallbacks; emulation honors W4A4, and
    without it the strict selection raises."""
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", str(int(strict)))
    kernels = {
        NvFp4MoeBackend.MARLIN: MarlinExperts,
        NvFp4MoeBackend.EMULATION: Nvfp4QuantizationEmulationTritonExperts,
    }
    if not emulation:
        del kernels[NvFp4MoeBackend.EMULATION]
    for k_cls in kernels.values():
        monkeypatch.setattr(
            k_cls, "_supports_current_device", staticmethod(lambda: True)
        )
    monkeypatch.setattr(
        nvfp4_oracle,
        "backend_to_kernel_cls",
        lambda backend: [kernels[backend]] if backend in kernels else [],
    )

    select = lambda: select_nvfp4_moe_backend(  # noqa: E731
        make_dummy_moe_config(hidden_dim=256, intermediate_size=256),
        weight_key=kNvfp4Static,
        activation_key=kNvfp4Dynamic,
    )
    if expected is None:
        with pytest.raises(NotImplementedError, match="VLLM_STRICT_QUANT_SCHEME"):
            select()
        return
    backend, experts_cls = select()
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
            "int8_per_group_32",
            "auto",
            False,
            False,
            NotImplementedError,
            id="int8-unavailable",
        ),
        pytest.param(
            "int8_per_group_32",
            "auto",
            False,
            True,
            NotImplementedError,
            id="int8-fallback-strict",
        ),
        pytest.param(
            "fp8_per_token", "auto", True, False, NotImplementedError, id="fp8"
        ),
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
            "int8_per_group_32", "triton", True, False, ValueError, id="explicit-16-bit"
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
    a request no backend runs is an error rather than a silent 16-bit run."""
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", str(int(strict)))
    moe_args = None if activation is None else QuantSpec(activation=activation)
    # The shared resolver reads the current vLLM config lazily from `vllm.config`.
    monkeypatch.setattr(
        "vllm.config.get_current_vllm_config_or_none",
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


@pytest.mark.parametrize("on_gfx950", [True, False])
@pytest.mark.parametrize("in_dtype", [torch.bfloat16, torch.float16])
def test_aiter_unquantized_clamp_requires_bf16(in_dtype, on_gfx950, monkeypatch):
    """AITER drops (or rejects) the clamp for unquantized fp16, and for bf16
    off gfx950, so selection must exclude those and leave bf16 on gfx950 to
    its other checks."""
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        AiterUnquantizedExperts,
    )

    monkeypatch.setattr("vllm.platforms.rocm.on_gfx950", lambda: on_gfx950)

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
    assert clamp_rejected == (in_dtype == torch.float16 or not on_gfx950)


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


# `quantization_config.moe.activation` on real `FusedMoEFactory` layers: layers 0
# and 2 get the request, layer 1 is left alone, through `ignore` (with
# `quantization_config.moe`) or by matching no `quantization_config.targets`
# pattern. The checkpoint method selects a real backend and processes its
# (uninitialized) weights.
OVERRIDDEN_LAYERS = ["model.layers.0.mlp.experts", "model.layers.2.mlp.experts"]
UNTOUCHED_LAYER = "model.layers.1.mlp.experts"


def _ct(weights: dict, activations: dict | None = None) -> dict:
    """An llm-compressor config applying one scheme to all linear layers."""
    group = {"targets": ["Linear"], "weights": weights}
    if activations is not None:
        group["input_activations"] = activations
    return {
        "quant_method": "compressed-tensors",
        "format": "float-quantized" if weights["type"] == "float" else "pack-quantized",
        "config_groups": {"group_0": group},
    }


def _ct_args(type: str, num_bits: int, strategy: str, dynamic: bool, **extra):
    return dict(
        type=type,
        num_bits=num_bits,
        strategy=strategy,
        dynamic=dynamic,
        symmetric=True,
        **extra,
    )


def _quark(weight: dict, input_tensors: dict | None = None) -> dict:
    """A Quark config applying one scheme to all layers."""
    return {
        "quant_method": "quark",
        "export": {"kv_cache_group": [], "pack_method": "reorder"},
        "global_quant_config": {"weight": weight, "input_tensors": input_tensors},
        "exclude": [],
        "layer_quant_config": {},
        "layer_type_quant_config": {},
    }


def _quark_args(dtype: str, qscheme: str, is_dynamic: bool, **extra) -> dict:
    extra = {"symmetric": True, **extra}
    return dict(dtype=dtype, qscheme=qscheme, is_dynamic=is_dynamic, **extra)


def _quark_mx_args(dtype: str, is_dynamic: bool) -> dict:
    """An OCP MX tensor: blocks of 32 with an e8m0 scale."""
    mx = dict(group_size=32, scale_format="e8m0", ch_axis=-1, symmetric=None)
    return _quark_args(dtype, "per_group", is_dynamic, **mx)


# HF `quantization_config` of each model, before any override. BF16 models
# take their weight from the `moe` spec: an activation-only request on them is
# rejected by `get_quant_config`.
# fmt: off
SOURCE_MODELS: dict[str, dict | None] = {
    "bf16_online_fp8_tensor": None,
    "bf16_online_fp8_block": None,
    "bf16_online_mxfp8": None,
    "bf16_online_mxfp4": None,
    "fp8_tensor_dynamic": {"quant_method": "fp8", "activation_scheme": "dynamic"},
    "fp8_tensor_static": {"quant_method": "fp8", "activation_scheme": "static"},
    "fp8_block_dynamic": {"quant_method": "fp8", "activation_scheme": "dynamic",
                          "weight_block_size": [128, 128]},
    "modelopt_fp8_static": {"quant_method": "modelopt", "quant_algo": "FP8"},
    # llm-compressor's FP8_DYNAMIC.
    "ct_fp8_channel_token": _ct(
        _ct_args("float", 8, "channel", False), _ct_args("float", 8, "token", True)
    ),
    "ct_fp8_tensor_static": _ct(
        _ct_args("float", 8, "tensor", False), _ct_args("float", 8, "tensor", False)
    ),
    "ct_int8_channel_token": _ct(
        _ct_args("int", 8, "channel", False), _ct_args("int", 8, "token", True)
    ),
    "ct_int4_weight_only": _ct(_ct_args("int", 4, "group", False, group_size=32)),
    "ct_fp8_tensor_dynamic": _ct(
        _ct_args("float", 8, "tensor", False), _ct_args("float", 8, "tensor", True)
    ),
    "ct_nvfp4": _ct(
        _ct_args("float", 4, "tensor_group", False, group_size=16),
        _ct_args("float", 4, "tensor_group", "local", group_size=16),
    ),
    "quark_fp8_dynamic": _quark(
        _quark_args("fp8_e4m3", "per_tensor", False),
        _quark_args("fp8_e4m3", "per_tensor", True),
    ),
    "quark_fp8_static": _quark(
        _quark_args("fp8_e4m3", "per_tensor", False),
        _quark_args("fp8_e4m3", "per_tensor", False),
    ),
    "quark_int8_static": _quark(
        _quark_args("int8", "per_tensor", False),
        _quark_args("int8", "per_tensor", False),
    ),
    "quark_mxfp4": _quark(_quark_mx_args("fp4", False), _quark_mx_args("fp4", True)),
    "quark_mxfp4_weight_only": _quark(_quark_mx_args("fp4", False)),
    "quark_mxfp8": _quark(
        _quark_mx_args("fp8_e4m3", False), _quark_mx_args("fp8_e4m3", True)
    ),
    "modelopt_mxfp8": {"quant_method": "modelopt", "quant_algo": "MXFP8"},
    "modelopt_nvfp4": {"quant_method": "modelopt", "quant_algo": "NVFP4",
                       "group_size": 16},
}
# fmt: on

BF16_ONLINE_WEIGHTS = {
    "bf16_online_fp8_tensor": "fp8_per_tensor_static",
    "bf16_online_fp8_block": "fp8_per_block_static",
    "bf16_online_mxfp8": "mxfp8",
    "bf16_online_mxfp4": "mxfp4",
}


def _layer_activation(layer, executed: bool = False) -> str | None:
    """The activation the layer's `FusedMoEQuantConfig` describes or, with
    `executed`, the one its kernel runs: the config refined by what the experts
    quantize their input to themselves."""
    quant_method = layer.routed_experts.quant_method
    quant_config = quant_method.get_fused_moe_quant_config(layer.routed_experts)
    fused_experts = getattr(quant_method.moe_kernel, "fused_experts", None)
    if quant_config is None or quant_config.quant_dtype is None:
        if not executed or fused_experts is None:
            return None
        # e.g. AITER MXFP4 x MXFP8 experts take BF16 and run MXFP8.
        weight_key = getattr(quant_method, "weight_quant_key", None)
        return quant_key_name(
            type(fused_experts).executed_activation_key(weight_key, None)
        )
    if isinstance(quant_config.quant_dtype, str):  # "mxfp4", "mxfp8", "nvfp4"
        per_token = quant_config.is_per_act_token
        if executed and hasattr(fused_experts, "per_token_activation"):
            # NVFP4 per-token is a kernel kwarg, not in the config.
            per_token = fused_experts.per_token_activation
        return quant_config.quant_dtype + ("_per_token" if per_token else "")
    dtype = "int8" if quant_config.quant_dtype == torch.int8 else "fp8"
    if quant_config.is_per_act_token:
        return f"{dtype}_per_token"
    group = "per_block" if quant_config.is_block_quantized else "per_tensor"
    scale = "static" if quant_config.a1_scale is not None else "dynamic"
    return f"{dtype}_{group}_{scale}"


def _backend(quant_method) -> str | None:
    """The `*MoeBackend` member the quant method selected, e.g. `TRITON`."""
    backends = [
        value.name
        for value in vars(quant_method).values()
        if isinstance(value, enum.Enum) and type(value).__name__.endswith("Backend")
    ]
    return backends[0] if backends else None


def _describe(layer) -> tuple[str, str | None, str | None]:
    quant_method = layer.routed_experts.quant_method
    return type(quant_method).__name__, _backend(quant_method), _layer_activation(layer)


def _build_moe_layer(quantization_config, prefix: str):
    """An MoE layer as a model builds it, with its weights processed."""
    layer = FusedMoEFactory(
        num_experts=8,
        top_k=2,
        hidden_size=256,
        intermediate_size=256,
        params_dtype=torch.bfloat16,
        quant_config=quantization_config,
        prefix=prefix,
    )
    experts = layer.routed_experts
    # Online quantization creates meta weights; materialize them as the layerwise
    # loader does once a layer is loaded.
    meta = [name for name, p in experts.named_parameters(recurse=False) if p.is_meta]
    for name in meta:
        setattr(experts, name, materialize_meta_tensor(getattr(experts, name)))
    if meta:
        get_layerwise_info(experts).reset()
    experts.quant_method.process_weights_after_loading(experts)
    return layer


_BACKEND_REJECTS = "does not support the deployment configuration"
_EMULATION_REJECTS = "not yet supported on MXFP4 EMULATION"

# (source, requested activation, --moe-backend, expected error, error match).
# `--moe-backend` applies to the untouched layer too, so a BF16 model quantized
# online only uses backends the unquantized oracle knows (`triton`, `aiter`).
# Per-tensor FP8 weights run per-tensor and per-token activations, block and
# channel weights a single one, and FP8 W8A16 has no backend here.
# fmt: off
OVERRIDE_CASES = [
    ("bf16_online_fp8_tensor", "fp8_per_token", "triton", None, None),
    ("bf16_online_fp8_tensor", "fp8_per_tensor_dynamic", "triton", None, None),
    ("bf16_online_fp8_tensor", "fp8_per_tensor_dynamic", "aiter", None, None),
    ("bf16_online_fp8_tensor", None, "triton", ValueError, _BACKEND_REJECTS),
    ("bf16_online_fp8_block", "fp8_per_block_dynamic", "triton", None, None),
    ("bf16_online_fp8_block", "fp8_per_block_dynamic", "aiter", None, None),
    ("bf16_online_fp8_block", "fp8_per_token", "triton",
     ValueError, _BACKEND_REJECTS),
    ("bf16_online_mxfp8", "mxfp8", "triton", None, None),
    ("bf16_online_mxfp8", "mxfp8", "aiter", None, None),
    ("bf16_online_mxfp8", None, "triton", ValueError, _BACKEND_REJECTS),
    ("bf16_online_mxfp4", "mxfp4", "aiter", None, None),
    ("bf16_online_mxfp4", "mxfp8", "aiter", None, None),
    ("bf16_online_mxfp4", None, "aiter", None, None),
    ("bf16_online_mxfp4", "fp8_per_token", "aiter", ValueError, _BACKEND_REJECTS),
    ("fp8_tensor_dynamic", "fp8_per_token", "triton", None, None),
    ("fp8_tensor_dynamic", "fp8_per_tensor_dynamic", "triton", None, None),
    ("fp8_tensor_dynamic", "fp8_per_tensor_dynamic", "aiter", None, None),
    ("fp8_tensor_dynamic", "fp8_per_token", "aiter", ValueError, _BACKEND_REJECTS),
    ("fp8_tensor_dynamic", None, "triton", ValueError, _BACKEND_REJECTS),
    ("fp8_tensor_dynamic", "mxfp8", "triton", ValueError, _BACKEND_REJECTS),
    ("fp8_tensor_static", "fp8_per_token", "triton",
     NotImplementedError, "static activation"),
    ("fp8_tensor_static", None, "triton", NotImplementedError, "static activation"),
    ("fp8_block_dynamic", "fp8_per_block_dynamic", "aiter", None, None),
    ("fp8_block_dynamic", "fp8_per_token", "triton", ValueError, _BACKEND_REJECTS),
    ("fp8_block_dynamic", None, "triton", ValueError, _BACKEND_REJECTS),
    ("modelopt_fp8_static", "fp8_per_token", "triton",
     NotImplementedError, "static activation"),
    ("ct_fp8_channel_token", "fp8_per_token", "aiter", None, None),
    ("ct_fp8_channel_token", "fp8_per_tensor_dynamic", "triton",
     ValueError, _BACKEND_REJECTS),
    ("ct_fp8_channel_token", None, "aiter", ValueError, _BACKEND_REJECTS),
    ("ct_fp8_tensor_static", "fp8_per_tensor_dynamic", "triton",
     NotImplementedError, "static activation"),
    ("quark_fp8_dynamic", "fp8_per_token", "triton", None, None),
    ("quark_fp8_dynamic", "fp8_per_tensor_dynamic", "aiter", None, None),
    ("quark_fp8_dynamic", None, "triton",
     ValueError, "Unsupported activation quant key: None"),
    ("quark_fp8_static", "fp8_per_token", "triton",
     NotImplementedError, "static activation"),
    ("ct_fp8_tensor_dynamic", "fp8_per_token", "triton", None, None),
    ("ct_fp8_tensor_dynamic", "fp8_per_tensor_dynamic", "triton", None, None),
    ("ct_fp8_tensor_dynamic", "fp8_per_token", "aiter",
     ValueError, _BACKEND_REJECTS),
    # No INT8 activation but `int8_per_group_32` is addressable by name.
    ("ct_int8_channel_token", None, "triton", ValueError, _BACKEND_REJECTS),
    ("ct_int8_channel_token", "fp8_per_token", "triton",
     ValueError, _BACKEND_REJECTS),
    ("ct_int4_weight_only", None, "triton", None, None),
    ("ct_int4_weight_only", "int8_per_group_32", "triton",
     ValueError, _BACKEND_REJECTS),
    ("ct_int4_weight_only", "fp8_per_token", "triton", ValueError, _BACKEND_REJECTS),
    ("quark_int8_static", None, "triton", NotImplementedError, "static activation"),
    # `triton` MXFP4 only runs gpt-oss' SwiGLU, not SiLU. EMULATION runs the
    # checkpoint's OCP MX scheme, not a request (#66501).
    ("quark_mxfp4", "mxfp4", "aiter", None, None),
    ("quark_mxfp4", "mxfp8", "aiter", None, None),
    ("quark_mxfp4", None, "aiter", None, None),
    ("quark_mxfp4", "mxfp4", "emulation", None, None),
    ("quark_mxfp4", "mxfp8", "emulation", NotImplementedError, _EMULATION_REJECTS),
    ("quark_mxfp4", None, "emulation", NotImplementedError, _EMULATION_REJECTS),
    ("quark_mxfp4", None, "aiter_triton_mxfp4_bf16", None, None),
    ("quark_mxfp4", "mxfp8", "aiter_triton_mxfp4_bf16",
     ValueError, _BACKEND_REJECTS),
    ("quark_mxfp4", "fp8_per_token", "aiter", ValueError, _BACKEND_REJECTS),
    ("quark_mxfp4_weight_only", "mxfp4", "aiter", None, None),
    ("quark_mxfp4_weight_only", "mxfp8", "aiter", None, None),
    ("quark_mxfp4_weight_only", "mxfp8", "emulation",
     NotImplementedError, _EMULATION_REJECTS),
    ("quark_mxfp4_weight_only", "mxfp4", "emulation",
     NotImplementedError, _EMULATION_REJECTS),
    ("quark_mxfp4_weight_only", None, "aiter_triton_mxfp4_bf16", None, None),
    ("quark_mxfp8", "mxfp8", "aiter", None, None),
    ("quark_mxfp8", "mxfp8", "triton", None, None),
    ("quark_mxfp8", None, "triton", ValueError, _BACKEND_REJECTS),
    ("quark_mxfp8", "fp8_per_token", "triton", ValueError, _BACKEND_REJECTS),
    ("modelopt_mxfp8", "mxfp8", "aiter", None, None),
    ("modelopt_mxfp8", None, "triton", ValueError, _BACKEND_REJECTS),
    # NVFP4: emulation runs W4A4 only, W4A16 is Marlin (CUDA only).
    ("modelopt_nvfp4", "nvfp4_per_token", "emulation", None, None),
    ("modelopt_nvfp4", None, "emulation", ValueError, _BACKEND_REJECTS),
    ("modelopt_nvfp4", "mxfp8", "emulation",
     ValueError, "Unsupported ModelOpt NVFP4 MoE activation override"),
    ("ct_nvfp4", "nvfp4_per_token", "emulation", None, None),
    ("ct_nvfp4", None, "emulation", ValueError, _BACKEND_REJECTS),
]

# Quant methods that select a backend for the request but build their kernel
# from the checkpoint's scheme, as on main (#73640). Keyed by (source,
# requested activation, --moe-backend).
_CT_FP8_TENSOR_DYNAMIC = (
    "compressed-tensors maps a per-tensor dynamic input to the per-block key "
    "`fp8_per_block_dynamic`, so the layer left alone has no backend; once "
    "fixed, `per_act_token_quant` still follows `input_quant.strategy`"
)
IGNORES_OVERRIDE = {
    ("ct_fp8_tensor_dynamic", "fp8_per_token", "triton"): _CT_FP8_TENSOR_DYNAMIC,
    ("ct_fp8_tensor_dynamic", "fp8_per_tensor_dynamic", "triton"):
        _CT_FP8_TENSOR_DYNAMIC,
    ("ct_fp8_tensor_dynamic", "fp8_per_token", "aiter"): _CT_FP8_TENSOR_DYNAMIC,
    ("ct_nvfp4", "nvfp4_per_token", "emulation"):
        "compressed-tensors NVFP4 derives `per_token_activation` from the "
        "checkpoint's key, not the request: it runs per-tensor static scales",
}

# The experts run the requested activation, but `FusedMoEQuantConfig` does not
# describe it (#65760, #71895). Keyed by (source, activation, --moe-backend).
CONFIG_GAPS = {
    ("bf16_online_mxfp4", "mxfp8", "aiter"): "AITER MXFP4 x MXFP8 has a W4A16 config",
    ("quark_mxfp4", "mxfp8", "aiter"): "AITER MXFP4 x MXFP8 has a W4A16 config",
    ("quark_mxfp4_weight_only", "mxfp8", "aiter"):
        "AITER MXFP4 x MXFP8 has a W4A16 config",
    ("modelopt_nvfp4", "nvfp4_per_token", "emulation"):
        "NVFP4 per-token is a kernel kwarg, not in the config",
    ("ct_nvfp4", "nvfp4_per_token", "emulation"):
        "NVFP4 per-token is a kernel kwarg, not in the config",
}

# Readers of the request that ignore the layer's `ignore`/`targets` scope, as on
# main. Keyed by (source, requested activation, --moe-backend, use_targets).
IGNORES_LAYER_SCOPE = {
    ("quark_mxfp4_weight_only", "mxfp4", "aiter", False):
        "AITER MXFP4 resolves the global request once weights load (#71896)",
    ("modelopt_nvfp4", "mxfp8", "emulation", False):
        "ModelOpt NVFP4 applies `moe.activation` to ignored layers",
    ("modelopt_nvfp4", "mxfp8", "emulation", True):
        "ModelOpt NVFP4 does not read `targets`",
    ("modelopt_nvfp4", "nvfp4_per_token", "emulation", False):
        "ModelOpt NVFP4 applies `moe.activation` to ignored layers",
    ("modelopt_nvfp4", "nvfp4_per_token", "emulation", True):
        "ModelOpt NVFP4 does not read `targets`",
}
# fmt: on


def _platform_rejection(
    source: str,
    activation: str | None,
    moe_backend: str,
) -> tuple[str | None, str | None]:
    """Expected `ValueError` regexes when this platform/env lacks the pinned
    backend: `(reference_match, override_match)`.

    - `reference_match`: the untouched (no-override) layer itself cannot build
      on this platform/env, so the test asserts `_build_moe_layer` raises it.
    - `override_match`: the reference and untouched layers build normally, and
      only the overridden layer is rejected by the oracle on this platform/env.
    """
    from vllm.utils.import_utils import has_quark

    is_online = source in BF16_ONLINE_WEIGHTS

    if "mxfp4" in source and moe_backend == "emulation" and not has_quark():
        return "kernel requires amd-quark package", None

    if "aiter" in moe_backend:
        if not current_platform.is_rocm():
            return "does not support current device", None
        if "mxfp8" in source and not current_platform.supports_mx():
            reason = "does not support current device"
            return (None, reason) if is_online else (reason, None)
        if "mxfp4" in source:
            from vllm.platforms.rocm import on_gfx942, on_gfx950, on_gfx1250

            if not (on_gfx942() or on_gfx950() or on_gfx1250()):
                reason = "does not support current device"
                return (None, reason) if is_online else (reason, None)
            if (
                moe_backend == "aiter"
                and activation in ("mxfp4", "mxfp8")
                and not current_platform.supports_mx()
            ):
                return None, _BACKEND_REJECTS
        return None, None

    if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
        return "does not support current device", None

    if "mxfp8" in source and not (
        current_platform.is_rocm() and current_platform.supports_mx()
    ):
        reason = "does not support current device"
        return (None, reason) if is_online else (reason, None)

    if (
        "fp8" in source
        and "mxfp8" not in source
        and not current_platform.supports_fp8()
    ):
        return (None, _BACKEND_REJECTS) if is_online else (_BACKEND_REJECTS, None)

    return None, None


@pytest.mark.parametrize("use_targets", [False, True], ids=["moe+ignore", "targets"])
@pytest.mark.parametrize(
    ("source", "activation", "moe_backend", "error", "match"),
    OVERRIDE_CASES,
    ids=lambda value: getattr(value, "__name__", str(value)),
)
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_moe_activation_override_reaches_the_kernel(
    source, activation, moe_backend, error, match, use_targets, request, tmp_path
):
    """`quantization_config.moe.activation` (or a `targets` spec) is honoured end to
    end on the layers it targets, and only on those: the requested `--moe-backend`
    runs the requested activation and the kernel's `FusedMoEQuantConfig` describes
    it, or the layer is rejected, never run with another activation. The layer
    left alone is built exactly as without any `--quantization-config`."""
    case = (source, activation, moe_backend, use_targets)
    reference_match, override_match = _platform_rejection(
        source, activation, moe_backend
    )
    if reference_match is None and override_match is None:
        if case in IGNORES_LAYER_SCOPE:
            xfail = pytest.mark.xfail(reason=IGNORES_LAYER_SCOPE[case], strict=True)
            request.applymarker(xfail)
        if (reason := IGNORES_OVERRIDE.get(case[:3])) is not None:
            request.applymarker(pytest.mark.xfail(reason=reason, strict=True))
    elif override_match is not None and error is None:
        error, match = ValueError, override_match
    if "aiter" in moe_backend and current_platform.is_rocm():
        request.getfixturevalue("aiter_moe_env")

    spec = {"activation": activation}
    if source in BF16_ONLINE_WEIGHTS:
        spec["weight"] = BF16_ONLINE_WEIGHTS[source]
    if use_targets:
        targets = {prefix: QuantSpec(**spec) for prefix in OVERRIDDEN_LAYERS}
        args = QuantizationConfigArgs(targets=targets)
    else:
        args = QuantizationConfigArgs(moe=QuantSpec(**spec), ignore=[UNTOUCHED_LAYER])

    # A local model, so that `ModelConfig` does not reach the hub.
    _write_minimal_llama_config(tmp_path, SOURCE_MODELS[source])

    def vllm_config(args: QuantizationConfigArgs | None) -> VllmConfig:
        online = source in BF16_ONLINE_WEIGHTS and args is not None
        model_config = ModelConfig(
            model=str(tmp_path),
            dtype="bfloat16",
            quantization="online" if online else None,
            quantization_config=args,
        )
        kernel_config = KernelConfig(moe_backend=moe_backend)
        return VllmConfig(model_config=model_config, kernel_config=kernel_config)

    def build_quantization_config(vllm_config: VllmConfig):
        model_config = vllm_config.model_config
        if model_config.quantization is None:
            return None
        return get_quant_config(model_config, LoadConfig())

    with torch.device(current_platform.device_type):
        with set_current_vllm_config(reference_config := vllm_config(None)):
            reference = build_quantization_config(reference_config)
            if reference_match is not None:
                with pytest.raises(ValueError, match=reference_match):
                    _build_moe_layer(reference, UNTOUCHED_LAYER)
                return
            without_override = _describe(_build_moe_layer(reference, UNTOUCHED_LAYER))

        with set_current_vllm_config(config := vllm_config(args)):
            quantization_config = build_quantization_config(config)
            # Built first so that its failure is not mistaken for the rejection of
            # an overridden layer.
            untouched_layer = _build_moe_layer(quantization_config, UNTOUCHED_LAYER)
            assert _describe(untouched_layer) == without_override

            for prefix in OVERRIDDEN_LAYERS:
                if error is not None:
                    with pytest.raises(error, match=match):
                        _build_moe_layer(quantization_config, prefix)
                    continue
                layer = _build_moe_layer(quantization_config, prefix)
                quant_method = layer.routed_experts.quant_method
                # e.g. `--moe-backend aiter` selects `AITER_MXFP4_MXFP8`.
                assert moe_backend.upper() in (_backend(quant_method) or ""), prefix
                assert _layer_activation(layer, executed=True) == activation, prefix
                described = _layer_activation(layer)
                if (gap := CONFIG_GAPS.get(case[:3])) is not None:
                    # A fixed gap must be removed from `CONFIG_GAPS`.
                    assert described != activation, prefix
                    pytest.xfail(gap)
                assert described == activation, prefix
