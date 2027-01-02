# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the oracle helpers shared by every MoE backend: the
`MoEKernelOracle` selection helpers and `make_moe_kernel`.

Backend policy (platform gates, env vars, activation preferences) and the
explicit-backend mapping of INT8/MXFP4/MXFP8/b12x-NVFP4/AITER-unquantized are
covered in the per-oracle tests; only the uncovered cases are exercised here.
No MoE kernel is launched and nothing is platform specific: kernel probing and
prepare/finalize construction are stubbed out.
"""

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
    convert_to_int8_moe_kernel_format,
    make_int8_moe_kernel,
    map_int8_backend,
    select_int8_moe_backend,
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
    convert_to_unquantized_kernel_format,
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
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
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
    kInt8StaticChannelSym,
    kMxfp4Dynamic,
    kNvfp4Dynamic,
    kNvfp4Static,
)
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


def _oot_experts(
    weight_key,
    activation_format: mk.FusedMoEActivationFormat = (
        mk.FusedMoEActivationFormat.Standard
    ),
    *,
    supports_lora_flag: bool = False,
    reject_reason: str | None = None,
) -> type[TritonExperts]:
    """Experts for one weight key and activation format."""

    class OOTExperts(TritonExperts):
        @staticmethod
        def activation_format() -> mk.FusedMoEActivationFormat:
            return activation_format

        @staticmethod
        def supports_lora() -> bool:
            return supports_lora_flag

        @staticmethod
        def is_supported_config(cls, moe_config, key, act_key, act_format):
            if key != weight_key:
                return False, f"supports only {weight_key}"
            if act_format != activation_format:
                return False, f"supports only {activation_format}"
            if moe_config.is_lora_enabled and not cls.supports_lora():
                return False, "does not support LoRA"
            if reject_reason is not None:
                return False, reject_reason
            return True, None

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


@pytest.mark.usefixtures("default_vllm_config")
def test_oot_backend_multi_class_entry(monkeypatch):
    """One `--moe-backend` name may map to a priority-ordered sequence of
    experts classes across layouts and quantization schemes."""
    fp8_std = _oot_experts(kFp8Static128BlockSym, mk.FusedMoEActivationFormat.Standard)
    fp8_batched = _oot_experts(
        kFp8Static128BlockSym, mk.FusedMoEActivationFormat.BatchedExperts
    )
    int8_std = _oot_experts(kInt8StaticChannelSym, mk.FusedMoEActivationFormat.Standard)
    unquant_std = _oot_experts(None, mk.FusedMoEActivationFormat.Standard)

    backends = {
        "multi": (fp8_std, fp8_batched, int8_std, unquant_std),
    }
    monkeypatch.setattr(current_platform, "get_moe_backends", lambda: backends)

    cfg = make_dummy_moe_config()
    cfg.moe_backend = "multi"
    assert select_fp8_moe_backend(cfg, kFp8Static128BlockSym, kFp8Dynamic128Sym) == (
        Fp8MoeBackend.OOT,
        fp8_std,
    )
    assert select_int8_moe_backend(
        cfg, kInt8StaticChannelSym, kInt8DynamicTokenSym
    ) == (Int8MoeBackend.OOT, int8_std)
    assert select_unquantized_moe_backend(cfg) == (
        UnquantizedMoeBackend.OOT,
        unquant_std,
    )

    batched_cfg = make_dummy_moe_config()
    batched_cfg.moe_parallel_config.dp_size = 2
    batched_cfg.moe_parallel_config.ep_size = 2
    batched_cfg.moe_parallel_config.use_ep = True
    batched_cfg.moe_parallel_config.all2all_backend = "deepep_low_latency"
    batched_cfg.moe_backend = "multi"
    assert batched_cfg.activation_format == mk.FusedMoEActivationFormat.BatchedExperts
    assert select_fp8_moe_backend(
        batched_cfg, kFp8Static128BlockSym, kFp8Dynamic128Sym
    ) == (Fp8MoeBackend.OOT, fp8_batched)

    block_cfg = make_dummy_moe_config(hidden_dim=128, intermediate_size=128)
    block_cfg.moe_backend = "multi"
    assert resolve_fp8_moe_weight_block_shape(
        block_cfg,
        [128, 128],
        kFp8Dynamic128Sym,
        is_checkpoint_fp8_serialized=True,
    ) == ([128, 128], None)

    for bad_entry, match in (
        ([], "registered no experts classes"),
        ("not_a_sequence_of_classes", "must map to a FusedMoEExperts"),
        ([object], "invalid experts entry"),
    ):
        monkeypatch.setattr(
            current_platform, "get_moe_backends", lambda entry=bad_entry: {"bad": entry}
        )
        with pytest.raises(ValueError, match=match):
            Fp8MoEKernelOracle.get_oot_backends()


@pytest.mark.usefixtures("default_vllm_config")
def test_int8_oot_backend_selection_and_conversion(monkeypatch):
    """INT8 oracle selects registered OOT experts, distinguishes unclaimed vs.
    rejected backends, skips FP8-only backends quietly under `auto`, and
    passes weights through for `Int8MoeBackend.OOT`."""
    int8_cls = _oot_experts(kInt8StaticChannelSym)
    int8_bad_shape = _oot_experts(
        kInt8StaticChannelSym, reject_reason="hidden dim unsupported"
    )
    fp8_cls = _oot_experts(kFp8Static128BlockSym)
    unquant_cls = _oot_experts(None)
    backends = {
        "oot_fp8": fp8_cls,
        "oot_int8": int8_cls,
        "multi_bad_int8": [fp8_cls, int8_bad_shape, unquant_cls],
    }
    monkeypatch.setattr(current_platform, "get_moe_backends", lambda: backends)

    cfg = make_dummy_moe_config()
    cfg.moe_backend = "auto"
    assert select_int8_moe_backend(
        cfg, kInt8StaticChannelSym, kInt8DynamicTokenSym
    ) == (Int8MoeBackend.OOT, int8_cls)

    cfg.moe_backend = "oot_int8"
    assert map_int8_backend("oot_int8") is Int8MoeBackend.OOT
    assert select_int8_moe_backend(
        cfg, kInt8StaticChannelSym, kInt8DynamicTokenSym
    ) == (Int8MoeBackend.OOT, int8_cls)

    # Explicit FP8-only backend must explain that it registers no Int8 class.
    cfg.moe_backend = "oot_fp8"
    with pytest.raises(ValueError, match="registers no Int8-capable"):
        select_int8_moe_backend(cfg, kInt8StaticChannelSym, kInt8DynamicTokenSym)
    with pytest.raises(ValueError, match="not supported for Int8 MoE"):
        map_int8_backend("oot_fp8")

    # Multi-class backend with a failing Int8 class must report the Int8 reason,
    # not the trailing unquantized class's scheme mismatch.
    cfg.moe_backend = "multi_bad_int8"
    with pytest.raises(ValueError, match="hidden dim unsupported"):
        select_int8_moe_backend(cfg, kInt8StaticChannelSym, kInt8DynamicTokenSym)

    # Under `auto`, an FP8-only plugin emits no spurious Int8 warning.
    monkeypatch.setattr(
        current_platform, "get_moe_backends", lambda: {"oot_fp8": fp8_cls}
    )
    with (
        patch.object(oracle_base.logger, "warning_once") as warning,
        patch(
            "vllm.model_executor.layers.fused_moe.oracle.int8._get_priority_backends",
            return_value=[],
        ),
        pytest.raises(NotImplementedError),
    ):
        cfg.moe_backend = "auto"
        select_int8_moe_backend(cfg, kInt8StaticChannelSym, kInt8DynamicTokenSym)
    warning.assert_not_called()

    w13, w2 = torch.empty(2, 16, 4), torch.empty(2, 4, 8)
    assert convert_to_int8_moe_kernel_format(Int8MoeBackend.OOT, w13, w2) == (w13, w2)


@pytest.mark.usefixtures("default_vllm_config")
def test_unquantized_oot_backend_selection_and_legacy_fallback(monkeypatch):
    """Unquantized oracle picks registered OOT experts, runs setup for them,
    and preserves legacy `(OOT, None)` without warnings for FP8-only plugins."""
    fp8_cls = _oot_experts(kFp8Static128BlockSym)
    unquant_cls = _oot_experts(None)
    monkeypatch.setattr(current_platform, "is_tpu", lambda: False)
    monkeypatch.setattr(current_platform, "is_out_of_tree", lambda: True)

    # Legacy #68968 FP8-only plugin: both `--moe-backend foo` and `auto` keep
    # `(OOT, None)` with zero warnings and no kernel setup.
    monkeypatch.setattr(current_platform, "get_moe_backends", lambda: {"foo": fp8_cls})
    for backend_name in ("foo", "auto"):
        cfg = make_dummy_moe_config()
        cfg.moe_backend = backend_name
        with patch.object(oracle_base.logger, "warning_once") as warning:
            assert select_unquantized_moe_backend(cfg) == (
                UnquantizedMoeBackend.OOT,
                None,
            )
        warning.assert_not_called()

    # CUDA-compatible platform (`is_out_of_tree() == False`) with an FP8-only
    # backend falls through to in-tree auto unquantized without erroring.
    monkeypatch.setattr(current_platform, "is_out_of_tree", lambda: False)
    cfg = make_dummy_moe_config()
    cfg.moe_backend = "foo"
    with (
        patch(
            "vllm.model_executor.layers.fused_moe.oracle.unquantized."
            "map_unquantized_backend",
            side_effect=AssertionError("should not map quantization-only OOT name"),
        ),
        patch(
            "vllm.model_executor.layers.fused_moe.oracle.unquantized."
            "backend_to_kernel_cls",
            return_value=[unquant_cls],
        ),
    ):
        backend, selected_cls = select_unquantized_moe_backend(cfg)
    assert backend is not UnquantizedMoeBackend.OOT
    assert selected_cls is unquant_cls
    monkeypatch.setattr(current_platform, "is_out_of_tree", lambda: True)

    # Registered unquantized experts select `(OOT, unquant_cls)` and run setup.
    monkeypatch.setattr(
        current_platform,
        "get_moe_backends",
        lambda: {"foo": fp8_cls, "oot_unquant": unquant_cls},
    )
    assert map_unquantized_backend("oot_unquant") is UnquantizedMoeBackend.OOT
    with pytest.raises(ValueError, match="not supported for unquantized MoE"):
        map_unquantized_backend("foo")

    for backend_name in ("auto", "oot_unquant"):
        cfg = make_dummy_moe_config()
        cfg.moe_backend = backend_name
        assert select_unquantized_moe_backend(cfg) == (
            UnquantizedMoeBackend.OOT,
            unquant_cls,
        )

    w13, w2 = torch.empty(2, 16, 4), torch.empty(2, 4, 8)
    assert convert_to_unquantized_kernel_format(
        UnquantizedMoeBackend.OOT, make_dummy_moe_config(), w13, w2
    ) == (w13, w2)

    # UnquantizedFusedMoEMethod skips `_setup_kernel` only when `experts_cls`
    # is None (legacy OOT), and invokes it when an OOT experts class exists.
    for experts_cls, expect_setup in ((None, False), (unquant_cls, True)):
        method = object.__new__(UnquantizedFusedMoEMethod)
        method.unquantized_backend = UnquantizedMoeBackend.OOT
        method.experts_cls = experts_cls
        method.moe = make_dummy_moe_config()
        method._maybe_pad_weight = lambda w: w
        setup_called = False

        def _fake_setup(layer, **kwargs):
            nonlocal setup_called
            setup_called = True

        method._setup_kernel = _fake_setup
        layer = SimpleNamespace(
            w13_weight=torch.nn.Parameter(torch.empty(1, 2, 2)),
            w2_weight=torch.nn.Parameter(torch.empty(1, 2, 2)),
        )
        method.process_weights_after_loading(layer)
        assert setup_called is expect_setup


@pytest.mark.usefixtures("default_vllm_config")
def test_unquantized_oot_backend_lora_guard(monkeypatch):
    """MoE LoRA enforces Standard activation layout before selecting any
    concrete OOT experts class, and respects `supports_lora()`."""
    fp8_cls = _oot_experts(kFp8Static128BlockSym)
    unquant_lora = _oot_experts(
        None, mk.FusedMoEActivationFormat.Standard, supports_lora_flag=True
    )
    unquant_no_lora = _oot_experts(
        None, mk.FusedMoEActivationFormat.Standard, supports_lora_flag=False
    )
    unquant_batched_lora = _oot_experts(
        None, mk.FusedMoEActivationFormat.BatchedExperts, supports_lora_flag=True
    )
    monkeypatch.setattr(current_platform, "is_tpu", lambda: False)
    monkeypatch.setattr(current_platform, "is_out_of_tree", lambda: True)

    # Legacy FP8-only OOT plugin keeps `(OOT, None)` unchanged even with LoRA.
    monkeypatch.setattr(current_platform, "get_moe_backends", lambda: {"foo": fp8_cls})
    lora_cfg = make_dummy_moe_config()
    lora_cfg.is_lora_enabled = True
    lora_cfg.moe_backend = "foo"
    assert select_unquantized_moe_backend(lora_cfg) == (UnquantizedMoeBackend.OOT, None)

    # Batched layout with LoRA must raise the Punica Standard-layout error even
    # if a registered OOT class claims batched LoRA support.
    monkeypatch.setattr(
        current_platform,
        "get_moe_backends",
        lambda: {"batched_oot": unquant_batched_lora},
    )
    batched_lora_cfg = make_dummy_moe_config()
    batched_lora_cfg.is_lora_enabled = True
    batched_lora_cfg.moe_parallel_config.dp_size = 2
    batched_lora_cfg.moe_parallel_config.ep_size = 2
    batched_lora_cfg.moe_parallel_config.use_ep = True
    batched_lora_cfg.moe_parallel_config.all2all_backend = "deepep_low_latency"
    batched_lora_cfg.moe_backend = "batched_oot"
    with pytest.raises(ValueError, match="Standard activation layout"):
        select_unquantized_moe_backend(batched_lora_cfg)

    # Standard layout selects LoRA-capable OOT experts and rejects non-LoRA ones.
    monkeypatch.setattr(
        current_platform,
        "get_moe_backends",
        lambda: {"with_lora": unquant_lora, "no_lora": unquant_no_lora},
    )
    std_lora_cfg = make_dummy_moe_config()
    std_lora_cfg.is_lora_enabled = True
    std_lora_cfg.moe_backend = "with_lora"
    assert select_unquantized_moe_backend(std_lora_cfg) == (
        UnquantizedMoeBackend.OOT,
        unquant_lora,
    )
    std_lora_cfg.moe_backend = "no_lora"
    with pytest.raises(ValueError, match="LoRA"):
        select_unquantized_moe_backend(std_lora_cfg)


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
