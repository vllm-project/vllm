# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import inspect
import textwrap
import traceback
from itertools import product
from typing import Any
from unittest import mock

import pytest
import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
    AiterExperts,
    AiterFp8BlockExperts,
    AiterFp8ChannelExperts,
    AiterFp8TensorExperts,
    AiterMxfp4Experts,
    AiterUnquantizedExperts,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTensorSym,
    kFp8StaticTensorSym,
)
from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer_cutlass_fused_moe
from vllm.utils.import_utils import has_aiter, has_deep_ep, has_deep_gemm
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.worker.workspace import init_workspace_manager

from .modular_kernel_tools.common import (
    Config,
    RankTensors,
    WeightTensors,
    reference_moe_impl,
    run_modular_kernel,
)
from .modular_kernel_tools.mk_objects import (
    MK_FUSED_EXPERT_TYPES,
    MK_MULTI_GPU_PREPARE_FINALIZE_TYPES,
    MK_QUANT_CONFIGS,
    MK_SINGLE_GPU_PREPARE_FINALIZE_TYPES,
    TestMoEQuantConfig,
    expert_info,
)
from .modular_kernel_tools.parallel_utils import (
    ProcessGroupInfo,
    parallel_launch_with_config,
)
from .utils import check_accuracy

has_any_multi_gpu_package = (
    has_deep_ep() or has_deep_gemm() or has_flashinfer_cutlass_fused_moe()
)

meets_multi_gpu_requirements = pytest.mark.skipif(
    not has_any_multi_gpu_package,
    reason="Requires deep_ep or deep_gemm or flashinfer packages",
)


def format_result(verbose, msg, ex=None):
    if ex is not None:
        x = str(ex)
        newx = x.strip(" \n\t")[:16]
        if len(newx) < len(x):
            newx = newx + " ..."

        prefix = "E\t"
        print(f"{textwrap.indent(traceback.format_exc(), prefix)}")
        print(f"FAILED {msg} - {newx}\n")
    elif verbose:
        print(f"PASSED {msg}")
    else:
        print(".", end="")


def assert_aiter_quant_scheme_case(config: Config) -> None:
    """Make the AITER (weight_quant_key, activation_quant_key) pair this
    config exercises explicit, instead of AiterExperts being reached only
    indirectly through the general quant-config sweep.
    See https://github.com/vllm-project/vllm/issues/54966."""
    fe_cls = config.fused_experts_type
    if not issubclass(fe_cls, AiterExperts):
        return

    if config.weight_dtype is None:
        w_key, a_key = None, None
    elif config.weight_dtype == "mxfp4":
        w_key, a_key = config.mxfp4_quant_key_pair()
    else:
        w_key, a_key = config.fp8_quant_key_pair()

    assert fe_cls._supports_quant_scheme(w_key, a_key), (
        f"AITER case (weight_key={w_key}, activation_key={a_key}) reached "
        f"the modular-kernel harness, but {fe_cls.__name__}._supports_quant_scheme "
        "does not declare it supported."
    )
    print(f"[AITER case] weight_key={w_key}, activation_key={a_key}")


def assert_aiter_activation_case(config: Config) -> None:
    """Make the AITER activation this config exercises explicit, instead of
    AiterExperts being reached only indirectly through the general
    activation sweep. See https://github.com/vllm-project/vllm/issues/54966."""
    fe_cls = config.fused_experts_type
    if not issubclass(fe_cls, AiterExperts):
        return

    assert fe_cls._supports_activation(config.activation), (
        f"AITER case activation={config.activation} reached the "
        f"modular-kernel harness, but {fe_cls.__name__}._supports_activation "
        "does not declare it supported."
    )
    print(f"[AITER case] activation={config.activation}")


def rank_worker(
    pgi: ProcessGroupInfo,
    vllm_config: VllmConfig,
    cpu_group,
    base_config: Config,
    weights: WeightTensors,
    verbose: bool,
):
    # Initialize workspace manager in child process
    device = torch.device(f"cuda:{pgi.local_rank}")
    init_workspace_manager(device)

    set_random_seed(pgi.rank)

    # get weights to this device
    weights.to_current_device()

    Ms = base_config.Ms
    assert isinstance(Ms, list)
    TOPKs = base_config.topks
    assert isinstance(TOPKs, list)

    exceptions = []
    count = 0

    for m, topk in product(Ms, TOPKs):
        # override m and topk
        config = copy.deepcopy(base_config)
        config.Ms = m
        config.topks = topk

        try:
            print(f"Running[{pgi.rank}]: m={m}, topk={topk} ...")
            count = count + 1

            # inputs for rank
            rank_tensors = RankTensors.make(config, pgi)

            # Skip unsupported: AITER block-scaled MoE does not
            # support apply_router_weight_on_input (topk=1 path). The W4A16
            # MXFP4 AITER kernel (unquantized activation, mxfp4 weight) hits
            # this same gap -- observed to hang/fault the GPU at topk=1 on
            # gfx950 -- even though it isn't represented via
            # config.quant_block_shape. W4A4 (mxfp4 activation too) is
            # unaffected, so this is scoped to the W4A16 case specifically.
            # https://github.com/ROCm/aiter/issues/2418
            if (
                topk == 1
                and config.supports_apply_weight_on_input()
                and issubclass(config.fused_experts_type, AiterExperts)
                and (config.quant_block_shape is not None or config.is_w4a16_mxfp4)
            ):
                print(
                    f"Skipping[{pgi.rank}]: m={m}, topk={topk}"
                    " (AITER block-scaled + weight-on-input,"
                    " https://github.com/ROCm/aiter/issues/2418)"
                )
                count -= 1
                continue

            # Skip unsupported: AITER x DeepEP-HT/Mori dispatch crashes
            # with an illegal memory access at world_size>1 on gfx942.
            # https://github.com/vllm-project/vllm/issues/57029
            if (
                config.world_size > 1
                and issubclass(config.fused_experts_type, AiterExperts)
                and getattr(config.prepare_finalize_type, "__name__", "")
                in ("DeepEPHTPrepareAndFinalize", "MoriPrepareAndFinalize")
            ):
                print(
                    f"Skipping[{pgi.rank}]: m={m}, topk={topk}"
                    " (AITER x DeepEP-HT/Mori illegal memory access,"
                    " https://github.com/vllm-project/vllm/issues/57029)"
                )
                count -= 1
                continue

            assert_aiter_quant_scheme_case(config)
            assert_aiter_activation_case(config)

            # modular kernel out
            mk_out = run_modular_kernel(pgi, vllm_config, config, weights, rank_tensors)

            with set_current_vllm_config(vllm_config):
                ref_out = reference_moe_impl(config, weights, rank_tensors)

            if config.quant_dtype == "nvfp4" or config.weight_dtype == "mxfp4":
                atol = 1e-1 if config.K < 4096 else 2e-1
                rtol = 1e-1 if config.K < 4096 else 2e-1
            else:
                atol = 3e-2
                rtol = 3e-2

            # On ROCm, AITER FP8 fused MoE uses hardware FP8
            # dot-product which can produce slightly larger error
            # than dequant+f32 matmul at FP8 representable-value
            # boundaries. Allow a small percentage of elements to
            # exceed the base tolerance by a bounded margin.
            # https://github.com/ROCm/aiter/issues/2421
            from vllm.platforms import current_platform as _cp

            is_aiter_fp8 = (
                _cp.is_rocm()
                and issubclass(config.fused_experts_type, AiterExperts)
                and config.quant_config is not None
            )

            # AITER_MXFP4_BF16 silently computes the wrong thing for
            # bias-free SwiGLU-OAI (~55% sign agreement, ~5x-small magnitude
            # on hardware), instead of raising. Only smoke-test until the
            # fix in https://github.com/vllm-project/vllm/pull/59766 lands.
            # SWIGLUOAI_UNINTERLEAVE isn't exempted here: its kernel math is
            # identical to SWIGLUOAI's on this path (see reference_moe_impl),
            # and it passes the full numerical check below.
            if config.is_w4a16_mxfp4 and config.activation == MoEActivation.SWIGLUOAI:
                assert mk_out.shape == ref_out.shape, (
                    f"AiterMxfp4Experts output shape {mk_out.shape} != "
                    f"reference shape {ref_out.shape}."
                )
                assert torch.isfinite(mk_out).all(), (
                    "AiterMxfp4Experts (W4A16) produced non-finite output."
                )
            elif is_aiter_fp8:
                # MXFP4's small output magnitude lets an all-zero output pass
                # the tolerance below outright; guard against a degenerate
                # real output doing the same. Excludes topk==1, a separate,
                # pre-existing apply_router_weight_on_input/reference gap.
                if config.weight_dtype == "mxfp4" and config.topk != 1:
                    ref_scale = ref_out.abs().mean()
                    mk_scale = mk_out.abs().mean()
                    assert mk_scale > 0.5 * ref_scale, (
                        f"AITER MXFP4 output magnitude (mean "
                        f"|mk_out|={mk_scale:.6f}) looks degenerate/zeroed "
                        f"vs. reference (mean |ref_out|={ref_scale:.6f})."
                    )
                check_accuracy(ref_out, mk_out, atol=atol, rtol=rtol, percent=0.9)
            else:
                torch.testing.assert_close(ref_out, mk_out, atol=atol, rtol=rtol)
            format_result(verbose, config.describe())
        except Exception as ex:
            format_result(verbose, config.describe(), ex)
            exceptions.append(ex)

    if len(exceptions) > 0:
        raise RuntimeError(
            f"{len(exceptions)} of {count} tests failed in child process, "
            f"rank={pgi.rank}."
        )
    else:
        print(f"{count} of {count} tests passed in child process, rank={pgi.rank}.")


def run(config: Config, verbose: bool):
    assert config.is_valid()[0]
    assert not is_nyi_config(config)

    weights: WeightTensors = WeightTensors.make(config)

    vllm_config, env_dict = config.make_env_data()
    parallel_launch_with_config(
        config.world_size, rank_worker, vllm_config, env_dict, config, weights, verbose
    )


Ms = [32, 64]
# hidden sizes, making this too large will cause fp4 tests to fail.
# Also needs to be a multiple of 1024 for deep_gemm.
Ks = [2048]
Ns = [1024]
TOPKs = [4, 1]
Es = [32]
DTYPEs = [torch.bfloat16]
MK_ACTIVATIONS = [
    MoEActivation.SILU,
    MoEActivation.GELU,
    MoEActivation.SWIGLUOAI,
    MoEActivation.SWIGLUOAI_UNINTERLEAVE,
    # SITU currently generates zero test cases: is_nyi_config() below gates
    # it off entirely because the installed AITER build's kernel codegen
    # doesn't support it yet. Kept here so coverage turns on automatically
    # (no test-harness changes needed) once AITER catches up.
    MoEActivation.SITU,
]


def is_nyi_config(config: Config) -> bool:
    # We know these configs to be legitimate. but still fail.
    info = expert_info(config.fused_experts_type)
    # The triton kernels expect per-out-ch-quant weights to be paired with
    # per-act-token-quant activations.
    if (
        info.needs_matching_quant
        and config.is_per_out_ch_quant
        and not config.is_per_act_token_quant
    ):
        return True

    is_aiter = issubclass(config.fused_experts_type, AiterExperts)

    # AITER's W4A16 MXFP4 (mxfp4 weight, unquantized activation) scheme only
    # has a heuristic-dispatch kernel specialization for the SWIGLUOAI family
    # (matching gpt-oss' own usage); SWIGLUOAI_UNINTERLEAVE hits the same
    # kernel as SWIGLUOAI here since rocm_aiter_fused_experts() forces
    # gate_mode=INTERLEAVE for any W4A16 mxfp4 call regardless of activation,
    # overriding the uninterleaved hint. SILU/GELU/SITU hit "Unsupported
    # kernel config for moe heuristic dispatch" at runtime despite being
    # declared supported by AiterExperts._supports_activation().
    # https://github.com/ROCm/aiter/issues/2419
    is_w4a16_mxfp4 = is_aiter and config.is_w4a16_mxfp4
    is_swigluoai_family = config.activation in (
        MoEActivation.SWIGLUOAI,
        MoEActivation.SWIGLUOAI_UNINTERLEAVE,
    )
    if is_swigluoai_family:
        return not is_w4a16_mxfp4
    if is_w4a16_mxfp4:
        return True

    # AITER's W4A4 MXFP4 (mxfp4 weight, mxfp4 activation) path is the only
    # candidate kernel specialization for SITU (Kimi-K3 convention), but the
    # installed AITER build's heuristic dispatch routes this shape through a
    # ck2stages kernel whose JIT codegen (gen_instances.py) doesn't accept
    # the "situv2" activation (only silu/gelu/swiglu/gelutanh are valid
    # choices), so the kernel build itself fails before any numerics can be
    # compared. Mark NYI until AITER's dispatch/codegen supports it.
    if config.activation == MoEActivation.SITU:
        return True

    if config.activation != MoEActivation.SILU:
        if not issubclass(config.fused_experts_type, AiterExperts):
            return True  # AITER-only for this axis, for now
        if config.weight_dtype is not None:
            return True  # unquantized-only for this axis, for now

    return False


def generate_valid_test_cases(
    world_size: int, prepare_finalize_types
) -> list[tuple[Any, ...]]:
    cases = []
    total = 0

    for k, n, e, dtype, quant_config, activation, combination in product(
        Ks,
        Ns,
        Es,
        DTYPEs,
        MK_QUANT_CONFIGS,
        MK_ACTIVATIONS,
        product(prepare_finalize_types, MK_FUSED_EXPERT_TYPES),
    ):
        total = total + 1

        config = Config(
            Ms=Ms,
            K=k,
            N=n,
            E=e,
            topks=TOPKs,
            dtype=dtype,
            quant_config=quant_config,
            activation=activation,
            prepare_finalize_type=combination[0],
            fused_experts_type=combination[1],
            world_size=world_size,
        )

        # TODO(bnell): figure out how to get verbose flag here.
        verbose = False  # pytestconfig.getoption('verbose') > 0

        valid, reason = config.is_valid()

        if not valid:
            if verbose:
                print(f"Test config {config} is not valid: {reason}")
            continue

        if is_nyi_config(config):
            if verbose:
                print(f"Test config {config} is nyi.")
            continue

        cases.append(
            (
                k,
                n,
                e,
                dtype,
                quant_config,
                activation,
                combination[0],
                combination[1],
                world_size,
            )
        )

    print(f"{len(cases)} of {total} valid configs generated.")

    return cases


@pytest.mark.parametrize(
    "k,n,e,dtype,quant_config,activation,"
    "prepare_finalize_type,fused_experts_type,world_size",
    generate_valid_test_cases(
        world_size=2, prepare_finalize_types=MK_MULTI_GPU_PREPARE_FINALIZE_TYPES
    ),
)
@meets_multi_gpu_requirements
def test_modular_kernel_combinations_multigpu(
    k: int,
    n: int,
    e: int,
    dtype: torch.dtype,
    quant_config: TestMoEQuantConfig | None,
    activation: MoEActivation,
    prepare_finalize_type: mk.FusedMoEPrepareAndFinalize,
    fused_experts_type: mk.FusedMoEExperts,
    world_size: int,
    pytestconfig,
):
    if current_platform.device_count() < world_size:
        pytest.skip(
            f"Not enough GPUs available to run, got "
            f"{current_platform.device_count()} expected "
            f"{world_size}."
        )

    config = Config(
        Ms=Ms,
        K=k,
        N=n,
        E=e,
        topks=TOPKs,
        dtype=dtype,
        quant_config=quant_config,
        activation=activation,
        prepare_finalize_type=prepare_finalize_type,
        fused_experts_type=fused_experts_type,
        world_size=world_size,
    )
    verbosity = pytestconfig.getoption("verbose")
    run(config, verbosity > 0)


@pytest.mark.parametrize(
    "k,n,e,dtype,quant_config,activation,"
    "prepare_finalize_type,fused_experts_type,world_size",
    generate_valid_test_cases(
        world_size=1, prepare_finalize_types=MK_SINGLE_GPU_PREPARE_FINALIZE_TYPES
    ),
)
def test_modular_kernel_combinations_singlegpu(
    k: int,
    n: int,
    e: int,
    dtype: torch.dtype,
    quant_config: TestMoEQuantConfig | None,
    activation: MoEActivation,
    prepare_finalize_type: mk.FusedMoEPrepareAndFinalize,
    fused_experts_type: mk.FusedMoEExperts,
    world_size: int,
    pytestconfig,
    workspace_init,
):
    """Note: float8_e4m3fn is not supported on CUDA architecture < 89,
    and those tests will be skipped on unsupported hardware."""
    config = Config(
        Ms=Ms,
        K=k,
        N=n,
        E=e,
        topks=TOPKs,
        dtype=dtype,
        quant_config=quant_config,
        activation=activation,
        prepare_finalize_type=prepare_finalize_type,
        fused_experts_type=fused_experts_type,
        world_size=world_size,
    )

    if (
        quant_config is not None and quant_config.quant_dtype == torch.float8_e4m3fn
    ) and not current_platform.has_device_capability(89):
        pytest.skip(
            "Triton limitation: fp8e4nv data type is not supported on CUDA arch < 89"
        )
    verbosity = pytestconfig.getoption("verbose")
    run(config, verbosity > 0)


# AITER sorting-backend dispatch env-var matrix (issue #54966 step 3) -------
#
# AITER_USE_CK_MOE_SORTING / AITER_USE_FLYDSL_MOE_SORTING are aiter globals
# read once at import time, so each combo needs a fresh child process (see
# parallel_launch_with_config) rather than in-process monkeypatching.
#
# AITER_MOE_SORT_BACKEND is covered separately below (3b): it only matters
# when output_aux=True, which vLLM only sets on the MXFP4 DSV4 path.


def _aiter_sort_backend_hooks_available() -> bool:
    """Whether the installed aiter build exposes the sort-backend hooks that
    AITER_USE_CK_MOE_SORTING / AITER_USE_FLYDSL_MOE_SORTING select between.
    """
    try:
        import aiter.moev2.segments.sort as aiter_sort
    except ImportError:
        return False

    required = (
        "_moe_sorting_impl",
        "_flydsl_moe_sorting",
        "_USE_CK_MOE_SORTING",
        "_USE_FLYDSL_MOE_SORTING",
    )
    return all(hasattr(aiter_sort, name) for name in required)


# Deliberately does NOT call _aiter_sort_backend_hooks_available() here: this
# marker is evaluated at module-import time, which also happens inside each
# spawned child (to unpickle its worker) -- before that case's env vars are
# applied, permanently freezing aiter's sort-backend globals. The hooks check
# instead runs inside the test body below (parent process only).
require_aiter_moe = pytest.mark.skipif(
    not (
        current_platform.is_rocm()
        and has_aiter()
        and rocm_aiter_ops.is_fused_moe_enabled()
    ),
    reason=(
        "AITER MoE sorting-backend dispatch needs ROCm + AITER, with "
        "VLLM_ROCM_USE_AITER=1 and VLLM_ROCM_USE_AITER_MOE=1 set before "
        "the test process starts."
    ),
)

# (AITER_USE_CK_MOE_SORTING, AITER_USE_FLYDSL_MOE_SORTING, expected_backend)
AITER_SORTING_BACKEND_ENV_CASES = [
    (1, 0, "ck"),
    (1, 1, "ck"),  # CK wins over FlyDSL even when both are requested.
    (0, 1, "flydsl"),
    (0, 0, "opus"),  # default when neither flag is set.
]


def _aiter_sorting_backend_worker(
    pgi: ProcessGroupInfo,
    vllm_config: VllmConfig,
    cpu_group,
    config: Config,
    weights: WeightTensors,
    verbose: bool,
    ck: int,
    flydsl: int,
    expected_backend: str,
):
    # Imported lazily in the spawned child, after env vars are applied, so
    # aiter's import-time globals pick up this case's env.
    import aiter.moev2.segments.sort as aiter_sort

    # Assert the env vars actually stuck in aiter's import-time globals,
    # rather than inferring it indirectly from which sorting function fires.
    assert bool(ck) == aiter_sort._USE_CK_MOE_SORTING, (
        f"{aiter_sort.__name__}._USE_CK_MOE_SORTING={aiter_sort._USE_CK_MOE_SORTING} "
        f"but AITER_USE_CK_MOE_SORTING={ck} was set before this process started -- "
        "the env var never reached aiter's import-time globals."
    )
    assert bool(flydsl) == aiter_sort._USE_FLYDSL_MOE_SORTING, (
        f"{aiter_sort.__name__}._USE_FLYDSL_MOE_SORTING="
        f"{aiter_sort._USE_FLYDSL_MOE_SORTING} but AITER_USE_FLYDSL_MOE_SORTING="
        f"{flydsl} was set before this process started -- the env var never "
        "reached aiter's import-time globals."
    )

    # Captured before patching, since the patched attribute would resolve to
    # the mock's own (*args, **kwargs) signature instead of the real one.
    original_moe_sorting_impl = aiter_sort._moe_sorting_impl

    with (
        mock.patch.object(
            aiter_sort,
            "_moe_sorting_impl",
            wraps=original_moe_sorting_impl,
        ) as sorting_impl_mock,
        mock.patch.object(
            aiter_sort,
            "_flydsl_moe_sorting",
            wraps=aiter_sort._flydsl_moe_sorting,
        ) as flydsl_mock,
    ):
        # Reuses the real correctness/accuracy checking rank_worker already
        # does for every other AiterExperts combo, instead of duplicating it.
        rank_worker(pgi, vllm_config, cpu_group, config, weights, verbose)

        if expected_backend == "flydsl":
            assert flydsl_mock.call_count > 0, "Expected FlyDSL sorting to fire."
            assert sorting_impl_mock.call_count == 0, (
                "FlyDSL was requested and eligible, but the opus/CK sorting "
                "path fired instead -- a silent fallback."
            )
        else:
            assert flydsl_mock.call_count == 0, (
                f"Expected the '{expected_backend}' sorting path, but FlyDSL "
                "fired instead."
            )
            assert sorting_impl_mock.call_count > 0, (
                f"Expected the '{expected_backend}' sorting path to fire."
            )
            # Bind by signature so this works regardless of whether use_opus
            # is passed positionally or by keyword.
            call = sorting_impl_mock.call_args
            bound = inspect.signature(original_moe_sorting_impl).bind(
                *call.args, **call.kwargs
            )
            use_opus = bound.arguments["use_opus"]
            assert use_opus == (expected_backend == "opus"), (
                f"Expected use_opus={expected_backend == 'opus'} for the "
                f"'{expected_backend}' sorting path, got use_opus={use_opus}."
            )


@require_aiter_moe
@pytest.mark.parametrize("ck,flydsl,expected_backend", AITER_SORTING_BACKEND_ENV_CASES)
def test_aiter_moe_sorting_backend_dispatch_env_matrix(
    ck: int, flydsl: int, expected_backend: str
):
    """See https://github.com/vllm-project/vllm/issues/54966 ("Test AITER
    backend and dispatch settings")."""
    if not _aiter_sort_backend_hooks_available():
        pytest.skip(
            "Installed aiter build predates the sort-backend hooks "
            "(_moe_sorting_impl, _flydsl_moe_sorting, _USE_CK_MOE_SORTING, "
            "_USE_FLYDSL_MOE_SORTING)."
        )

    from vllm.model_executor.layers.fused_moe.prepare_finalize import (
        MoEPrepareAndFinalizeNoDPEPModular,
    )

    config = Config(
        Ms=[32],
        K=2048,
        N=1024,
        E=32,
        topks=[4],
        dtype=torch.bfloat16,
        quant_config=None,
        prepare_finalize_type=MoEPrepareAndFinalizeNoDPEPModular,
        fused_experts_type=AiterUnquantizedExperts,
        world_size=1,
    )
    assert config.is_valid()[0]

    weights = WeightTensors.make(config)
    vllm_config, env_dict = config.make_env_data()
    env_dict = {
        **env_dict,
        "AITER_USE_CK_MOE_SORTING": str(ck),
        "AITER_USE_FLYDSL_MOE_SORTING": str(flydsl),
    }

    parallel_launch_with_config(
        config.world_size,
        _aiter_sorting_backend_worker,
        vllm_config,
        env_dict,
        config,
        weights,
        False,
        ck,
        flydsl,
        expected_backend,
    )


def _aiter_dispatch_policy_worker(
    pgi: ProcessGroupInfo,
    vllm_config: VllmConfig,
    cpu_group,
    config: Config,
    weights: WeightTensors,
    verbose: bool,
    dispatch_policy: int,
):
    # Drives the real AiterExperts.apply() -> rocm_aiter_fused_experts() call
    # through the modular kernel, so it also catches a regression in apply()'s
    # own forwarding (unlike test_rocm_aiter_moe.py's version, which supplies
    # the policy value directly to rocm_aiter_fused_experts()).
    with mock.patch.object(
        rocm_aiter_ops, "fused_moe", wraps=rocm_aiter_ops.fused_moe
    ) as fused_moe_mock:
        rank_worker(pgi, vllm_config, cpu_group, config, weights, verbose)

    assert fused_moe_mock.call_count > 0, (
        "Expected AiterExperts.apply() to call rocm_aiter_ops.fused_moe."
    )
    for call in fused_moe_mock.call_args_list:
        forwarded = call.kwargs["moe_sorting_dispatch_policy"]
        assert forwarded == dispatch_policy, (
            f"AiterExperts.apply() forwarded moe_sorting_dispatch_policy="
            f"{forwarded}, but VLLM_ROCM_AITER_MOE_DISPATCH_POLICY="
            f"{dispatch_policy} was set before this process started."
        )


@require_aiter_moe
@pytest.mark.parametrize("dispatch_policy", [0, 1, 2])
def test_aiter_moe_dispatch_policy_forwarded_through_apply(dispatch_policy: int):
    """See https://github.com/vllm-project/vllm/issues/54966 ("Test AITER
    backend and dispatch settings").

    Complements test_aiter_moe_dispatch_policy_forwarded_to_fused_moe in
    test_rocm_aiter_moe.py by driving the real AiterExperts.apply() call
    instead of supplying moe_sorting_dispatch_policy directly.
    """
    from vllm.model_executor.layers.fused_moe.prepare_finalize import (
        MoEPrepareAndFinalizeNoDPEPModular,
    )

    config = Config(
        Ms=[32],
        K=2048,
        N=1024,
        E=32,
        topks=[4],
        dtype=torch.bfloat16,
        quant_config=None,
        prepare_finalize_type=MoEPrepareAndFinalizeNoDPEPModular,
        fused_experts_type=AiterUnquantizedExperts,
        world_size=1,
    )
    assert config.is_valid()[0]

    weights = WeightTensors.make(config)
    vllm_config, env_dict = config.make_env_data()
    env_dict = {
        **env_dict,
        "VLLM_ROCM_AITER_MOE_DISPATCH_POLICY": str(dispatch_policy),
    }

    parallel_launch_with_config(
        config.world_size,
        _aiter_dispatch_policy_worker,
        vllm_config,
        env_dict,
        config,
        weights,
        False,
        dispatch_policy,
    )


def _channel_tkw1_ownership_worker(
    pgi: ProcessGroupInfo,
    vllm_config: VllmConfig,
    cpu_group,
    config: Config,
    weights: WeightTensors,
    verbose: bool,
    apply_router_weight_on_input: bool,
):
    # AiterFp8ChannelExperts.apply should own the topk=1/
    # apply_router_weight_on_input dispatch to asm_moe_tkw1 itself, rather
    # than it being hidden inside the generic AITER expert. See
    # vllm-project/vllm#54966.
    with (
        mock.patch.object(
            rocm_aiter_ops, "asm_moe_tkw1", wraps=rocm_aiter_ops.asm_moe_tkw1
        ) as tkw1_mock,
        mock.patch.object(
            rocm_aiter_ops, "fused_moe", wraps=rocm_aiter_ops.fused_moe
        ) as fused_moe_mock,
    ):
        rank_worker(pgi, vllm_config, cpu_group, config, weights, verbose)

    if apply_router_weight_on_input:
        assert tkw1_mock.call_count > 0 and fused_moe_mock.call_count == 0, (
            "AiterFp8ChannelExperts.apply() should dispatch topk=1/"
            "apply_router_weight_on_input to rocm_aiter_ops.asm_moe_tkw1, "
            "not rocm_aiter_ops.fused_moe."
        )
    else:
        assert fused_moe_mock.call_count > 0 and tkw1_mock.call_count == 0, (
            "AiterFp8ChannelExperts.apply() should dispatch the non-tkw1 "
            "case to rocm_aiter_ops.fused_moe, not rocm_aiter_ops.asm_moe_tkw1."
        )


@require_aiter_moe
@pytest.mark.parametrize("topk", [1, 2])
def test_aiter_fp8_channel_experts_owns_tkw1_dispatch(topk: int):
    """See https://github.com/vllm-project/vllm/issues/54966 ("Split AITER
    experts by weight quantization key").
    """
    from vllm.model_executor.layers.fused_moe.prepare_finalize import (
        MoEPrepareAndFinalizeNoDPEPModular,
    )

    config = Config(
        Ms=[32],
        K=2048,
        N=1024,
        E=32,
        topks=[topk],
        dtype=torch.bfloat16,
        quant_config=MK_QUANT_CONFIGS[2],  # fp8 channel weights / per-token acts
        prepare_finalize_type=MoEPrepareAndFinalizeNoDPEPModular,
        fused_experts_type=AiterFp8ChannelExperts,
        world_size=1,
    )
    assert config.is_valid()[0]

    weights = WeightTensors.make(config)
    vllm_config, env_dict = config.make_env_data()
    apply_router_weight_on_input = topk == 1 and config.supports_apply_weight_on_input()

    parallel_launch_with_config(
        config.world_size,
        _channel_tkw1_ownership_worker,
        vllm_config,
        env_dict,
        config,
        weights,
        False,
        apply_router_weight_on_input,
    )


def _ref_mask_aiter_padded_routes(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    is_padding: torch.Tensor,
    routed_k: int,
    num_experts: int,
    fallback_offset: int = 0,
    fallback_stride: int = 1,
    fallback_span: int | None = None,
    shared_pad_id: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_rows, total_k = topk_ids.shape
    span = num_experts if fallback_span is None else max(fallback_span, 1)
    fallback_offset = fallback_offset % num_experts
    routed_k = min(routed_k, total_k)
    if num_rows == 0 or total_k == 0 or routed_k <= 0:
        return topk_weights.contiguous(), topk_ids.contiguous()
    pad_1d = is_padding[:num_rows].to(torch.bool)
    cols = torch.arange(routed_k, device=topk_ids.device, dtype=torch.int64)
    fallback = (
        (
            (fallback_offset + (cols // span) + (cols % span) * fallback_stride)
            % num_experts
        )
        .to(topk_ids.dtype)
        .unsqueeze(0)
    )
    valid_rows = (~pad_1d).nonzero(as_tuple=False)
    if valid_rows.numel() > 0:
        ref_row = topk_ids[valid_rows[0, 0], :routed_k].unsqueeze(0)
        pad_routed_ids = torch.where(
            (ref_row < 0).any(dim=1, keepdim=True), fallback, ref_row
        )
    else:
        pad_routed_ids = fallback
    pad_mask = pad_1d.unsqueeze(1)
    masked_routed_ids = torch.where(pad_mask, pad_routed_ids, topk_ids[:, :routed_k])
    if routed_k < total_k:
        trailing = topk_ids[:, routed_k:]
        if shared_pad_id >= 0:
            trailing = trailing.masked_fill(pad_mask, shared_pad_id)
        out_ids = torch.cat([masked_routed_ids, trailing], dim=1)
    else:
        out_ids = masked_routed_ids
    return topk_weights.masked_fill(pad_mask, 0.0).contiguous(), out_ids.contiguous()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA or ROCm GPU")
def test_mask_aiter_padded_routes_parity_and_sync_free_cudagraph():
    """Verify Triton padding-mask kernel parity, in-place fast path, and CUDA graphs."""
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        mask_aiter_padded_routes,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(42)

    cases = [
        (0, 2, 2, 16, 0, 1, None, -1, torch.int32, torch.float32),
        (1, 1, 1, 8, 3, 1, None, -1, torch.int32, torch.float32),
        (4, 6, 7, 16, 2, 4, 4, 17, torch.int32, torch.float32),
        (8, 6, 6, 16, 2, 4, 4, -1, torch.int32, torch.float32),
        (65, 8, 9, 64, 61, 1, None, 65, torch.int32, torch.float32),
        (131, 4, 4, 16, 12, 1, None, -1, torch.int64, torch.bfloat16),
    ]
    for (
        num_rows,
        routed_k,
        total_k,
        num_experts,
        offset,
        stride,
        span,
        shared_pad,
        id_dtype,
        w_dtype,
    ) in cases:
        raw_ids = torch.randint(
            0, num_experts, (max(num_rows, 1), total_k), device=device, dtype=id_dtype
        )[:num_rows]
        raw_w = torch.rand((max(num_rows, 1), total_k), device=device, dtype=w_dtype)[
            :num_rows
        ]
        masks = [
            torch.zeros(num_rows, dtype=torch.bool, device=device),
            torch.ones(num_rows, dtype=torch.bool, device=device),
        ]
        if num_rows >= 4:
            non_prefix = torch.ones(num_rows, dtype=torch.bool, device=device)
            non_prefix[min(66, num_rows - 2)] = False
            masks.append(non_prefix)
        for pad_mask in masks:
            in_w, in_ids = raw_w.clone(), raw_ids.clone()
            w_gpu, ids_gpu = mask_aiter_padded_routes(
                in_w,
                in_ids,
                pad_mask,
                routed_k=routed_k,
                num_experts=num_experts,
                fallback_offset=offset,
                fallback_stride=stride,
                fallback_span=span,
                shared_pad_id=shared_pad,
            )
            w_ref, ids_ref = _ref_mask_aiter_padded_routes(
                raw_w.cpu(),
                raw_ids.cpu(),
                pad_mask.cpu(),
                routed_k=routed_k,
                num_experts=num_experts,
                fallback_offset=offset,
                fallback_stride=stride,
                fallback_span=span,
                shared_pad_id=shared_pad,
            )
            if num_rows > 0:
                assert (w_gpu.data_ptr() == in_w.data_ptr()) == (routed_k == total_k)
                assert (ids_gpu.data_ptr() == in_ids.data_ptr()) == (
                    routed_k == total_k
                )
            assert torch.equal(ids_gpu.cpu(), ids_ref)
            assert torch.equal(w_gpu.cpu(), w_ref)

    big_ids = torch.randint(0, 16, (32, 3), device=device, dtype=torch.int32)
    big_ids[0, 1] = -1
    big_w = torch.ones((32, 3), dtype=torch.float32, device=device)
    big_pad_buf = torch.zeros(32, dtype=torch.bool, device=device)
    mask_aiter_padded_routes(
        big_w[:16], big_ids[:16], big_pad_buf[:16], routed_k=2, num_experts=16
    )
    torch.accelerator.synchronize()
    prev_sync_mode = torch.cuda.get_sync_debug_mode()
    graph = torch.cuda.CUDAGraph()
    try:
        torch.cuda.set_sync_debug_mode("error")
        for m in (16, 8, 1):
            mask_aiter_padded_routes(
                big_w[1 : 1 + m],
                big_ids[1 : 1 + m],
                big_pad_buf[5 : 5 + m],
                routed_k=2,
                num_experts=16,
                fallback_offset=8,
            )
        unaligned_cg_pad = big_pad_buf[7:15]
        unaligned_cg_pad.fill_(True)
        with torch.cuda.graph(graph):
            cg_w, cg_ids = mask_aiter_padded_routes(
                big_w[:8],
                big_ids[:8],
                unaligned_cg_pad,
                routed_k=2,
                num_experts=16,
                fallback_offset=10,
            )
        unaligned_cg_pad[:2].fill_(False)
        graph.replay()
    finally:
        torch.cuda.set_sync_debug_mode(prev_sync_mode)
    torch.accelerator.synchronize()
    assert torch.all(cg_w[2:] == 0.0)
    assert torch.equal(
        cg_ids[2:, :2], torch.tensor([[10, 11]] * 6, dtype=torch.int32, device=device)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA or ROCm GPU")
def test_padding_sentinels_in_physical_map_shared_experts_and_zero_experts():
    """Verify `-1` physical-ID mapping, EP shared localization, and zero experts."""
    from vllm.model_executor.layers.fused_moe.experts import (
        rocm_aiter_moe as aiter_moe_mod,
    )
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        zero_experts_compute_triton,
    )
    from vllm.model_executor.layers.fused_moe.utils import map_global_to_physical_ids

    device = torch.device("cuda:0")
    g2p = torch.tensor([0, 2, 1, 3], dtype=torch.int64, device=device)
    raw = torch.tensor([[1, 2], [-1, -1]], dtype=torch.int32, device=device)
    assert map_global_to_physical_ids(raw, g2p, dtype=torch.int64).tolist() == [
        [2, 1],
        [-1, -1],
    ]
    assert map_global_to_physical_ids(raw, None, dtype=torch.int64).dtype == torch.int64

    # Padded rows with NaN hidden states must stay exact 0.0.
    hidden = torch.ones((2, 256), dtype=torch.bfloat16, device=device)
    hidden[1].fill_(float("nan"))
    zero_out = zero_experts_compute_triton(
        expert_indices=torch.tensor([[4, 0], [4, 0]], dtype=torch.int32, device=device),
        expert_scales=torch.tensor([[0.5, 0.5], [0.5, 0.5]], device=device),
        num_experts=4,
        zero_expert_type="identity",
        hidden_states=hidden,
        is_padding=torch.tensor([False, True], device=device),
    )
    assert not torch.isnan(zero_out).any()
    assert torch.all(zero_out[0] == 0.5) and torch.all(zero_out[1] == 0.0)

    aiter_moe_mod.init_aiter_topK_meta_data.cache_clear()
    aiter_moe_mod.aiter_topK_meta_data = None
    aiter_moe_mod.aiter_topK_ep_shared_cols = 0
    try:
        aiter_moe_mod.init_aiter_topK_meta_data(
            n_routed_experts=16,
            n_shared_experts=1,
            top_k=2,
            tp_rank=0,
            tp_size=2,
            max_num_tokens=16,
            is_EP=True,
        )
        gathered_ids = torch.tensor(
            [[5, 11, 17, 17], [0, 1, 16, 17], [5, 11, 17, 17]],
            dtype=torch.int32,
            device=device,
        )
        gathered_w = torch.tensor(
            [[0.5, 0.5, 1.0, 1.0], [0.5, 0.5, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]],
            dtype=torch.float32,
            device=device,
        )
        localized = aiter_moe_mod.localize_fused_shared_expert_ids(
            gathered_ids.clone(), gathered_w
        )
        assert localized[:, -2:].tolist() == [[16, 17], [17, 17], [17, 17]]
    finally:
        aiter_moe_mod.init_aiter_topK_meta_data.cache_clear()
        aiter_moe_mod.aiter_topK_meta_data = None
        aiter_moe_mod.aiter_topK_ep_shared_cols = 0


# --- 3b: AITER_MOE_SORT_BACKEND (MXFP4 adaptive-vs-Opus aux sort) ------------
#
# Only matters when aiter's internal `output_aux` flag is set. aiter sets it
# unconditionally for a handful of MXFP4 a4w4 kernel families it ships,
# including DSV4 and Kimi-K3's SiTU path (the latter is in fact the shape
# aiter's own adaptive/Opus crossover heuristic is tuned against -- see
# `_aux_uses_opus()`'s docstring in the installed aiter). DSV4 is just the
# only one of these this test file can currently drive end-to-end: it's
# wired to a vLLM flag (VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1,
# FusedMoEConfig.__post_init__) and the modular-kernel harness already
# converts weights for it. Kimi-K3's SiTU activation is real and
# default-enabled in production (VLLM_ROCM_USE_AITER_MOE_SITUV2="auto") but
# is blanket-marked NYI by `is_nyi_config()` below pending harness support
# for its weight-shuffle conversion -- a separate, tracked follow-up, not
# this PR's scope. Despite the "a4w4" name, DSV4 runs through vLLM's W4A16
# quant pair: activations aren't pre-quantized here, AITER quantizes them to
# 4-bit internally.
#
# Shape (E=384, K=5120, N=640, topk=6, M=16) is DeepSeek-V4.1-tuned
# (dsv41_fp4_tuned_fmoe.csv) and selects block_m=16 -- the only block_m
# where aiter's _aux_uses_opus() crossover ever prefers adaptive over Opus.

MXFP4_SORT_BACKEND_ENV_CASES = ["opus", "ck", "adaptive", "auto"]


def _aiter_mxfp4_sort_backend_worker(
    pgi: ProcessGroupInfo,
    vllm_config: VllmConfig,
    cpu_group,
    config: Config,
    weights: WeightTensors,
    verbose: bool,
    backend: str,
):
    import aiter.moev2.segments.sort as aiter_sort

    # Captured before patching: a patched attribute's signature would be the
    # mock's (*args, **kwargs), not the real one.
    original_moe_sorting_impl = aiter_sort._moe_sorting_impl
    original_adaptive_sort = aiter_sort._adaptive_moe_sort

    with (
        mock.patch.object(
            aiter_sort,
            "_moe_sorting_impl",
            wraps=original_moe_sorting_impl,
        ) as sorting_impl_mock,
        mock.patch.object(
            aiter_sort,
            "_adaptive_moe_sort",
            wraps=original_adaptive_sort,
        ) as adaptive_mock,
    ):
        # Reuses the real correctness/accuracy checking rank_worker already
        # does for every other AiterExperts combo, instead of duplicating it.
        rank_worker(pgi, vllm_config, cpu_group, config, weights, verbose)

    assert sorting_impl_mock.call_count > 0, (
        "Expected AiterMxfp4Experts.apply() to reach aiter's _moe_sorting_impl."
    )
    call = sorting_impl_mock.call_args_list[0]
    bound = inspect.signature(original_moe_sorting_impl).bind(*call.args, **call.kwargs)
    bound.apply_defaults()
    output_aux = bound.arguments["output_aux"]
    assert output_aux, (
        "Expected this MXFP4 DSV4 shape to set aiter's internal output_aux "
        "flag (set automatically by aiter's _make_mxfp4_metadata for the "
        "DSV4 kernel config) -- without it, AITER_MOE_SORT_BACKEND has no "
        "effect, and this test can no longer exercise its target branch."
    )

    backend_forces_opus = backend in ("opus", "ck")
    block_size = bound.arguments["block_size"]
    num_experts = bound.arguments["num_experts"]
    routed_rows = bound.arguments["topk_ids"].numel()
    aux_uses_opus = aiter_sort._aux_uses_opus(
        output_aux, block_size, routed_rows, num_experts
    )
    # Assert (don't derive expect_adaptive from) this predicate: otherwise a
    # tuning change that flips it would silently relax the assertion below
    # instead of failing it.
    assert not aux_uses_opus, (
        f"block_size={block_size} was chosen as adaptive-eligible, but the "
        "installed aiter build's crossover now prefers Opus for it -- pick "
        "a new adaptive-eligible shape."
    )

    if backend_forces_opus:
        assert adaptive_mock.call_count == 0, (
            f"AITER_MOE_SORT_BACKEND={backend!r} unconditionally disables "
            "the adaptive sort, but the adaptive sort fired anyway."
        )
    else:
        assert adaptive_mock.call_count > 0, (
            f"AITER_MOE_SORT_BACKEND={backend!r} was requested for this "
            "adaptive-eligible shape, but the adaptive sort never fired "
            "-- a silent fallback to Opus."
        )


@require_aiter_moe
@pytest.mark.parametrize("backend", MXFP4_SORT_BACKEND_ENV_CASES)
def test_aiter_moe_sort_backend_dispatch_env_matrix_mxfp4(backend: str):
    """3b follow-up to test_aiter_moe_sorting_backend_dispatch_env_matrix: covers
    AITER_MOE_SORT_BACKEND (#54966), left uncovered by #58393. DSV4 is the only
    aiter output_aux path this harness can currently drive end-to-end (see the
    module comment above for the other known path, Kimi-K3 SiTU, and why it's
    out of scope here)."""
    if not _aiter_sort_backend_hooks_available():
        pytest.skip(
            "Installed aiter build predates the sort-backend hooks "
            "(_moe_sorting_impl, _flydsl_moe_sorting, _USE_CK_MOE_SORTING, "
            "_USE_FLYDSL_MOE_SORTING)."
        )
    import aiter.moev2.segments.sort as aiter_sort

    if not hasattr(aiter_sort, "_adaptive_moe_sort") or not hasattr(
        aiter_sort, "_aux_uses_opus"
    ):
        pytest.skip(
            "Installed aiter build lacks the MXFP4 adaptive-sort hooks "
            "(_adaptive_moe_sort, _aux_uses_opus)."
        )

    from vllm.model_executor.layers.fused_moe.prepare_finalize import (
        MoEPrepareAndFinalizeNoDPEPModular,
    )

    # W4A16: weights are mxfp4, activations are unquantized -- the DSV4 gate
    # in rocm_aiter_fused_experts() only fires for this quant scheme.
    quant_config = TestMoEQuantConfig(
        quant_dtype=None,
        weight_dtype="mxfp4",
        per_out_ch_quant=False,
        per_act_token_quant=False,
        block_shape=None,
    )
    config = Config(
        Ms=[16],
        K=5120,
        N=640,
        E=384,
        topks=[6],
        dtype=torch.bfloat16,
        quant_config=quant_config,
        prepare_finalize_type=MoEPrepareAndFinalizeNoDPEPModular,
        fused_experts_type=AiterMxfp4Experts,
        world_size=1,
        use_mxfp4_w4a4_dsv4=True,
    )
    valid, reason = config.is_valid()
    if not valid:
        # is_valid() also covers AiterMxfp4Experts's gfx950-only check; skip
        # (not fail) since e.g. the MI300 CI lane running this file isn't gfx950.
        pytest.skip(reason)

    weights = WeightTensors.make(config)
    vllm_config, env_dict = config.make_env_data()
    env_dict = {**env_dict, "AITER_MOE_SORT_BACKEND": backend}

    parallel_launch_with_config(
        config.world_size,
        _aiter_mxfp4_sort_backend_worker,
        vllm_config,
        env_dict,
        config,
        weights,
        False,
        backend,
    )


# --- 4b: hidden_dim_unpadded/intermediate_size_per_partition_unpadded matrix -

# K/N intentionally unaligned to AITER's 64/128 granularity (unlike the
# shared mk_objects.py defaults) so hidden_pad/intermediate_pad are forced.
_PADDING_E = 8
_PADDING_M = 16
_PADDING_TOPK = 2
_PADDING_K_UNPADDED = 896  # 7 * 128
_PADDING_K_PADDED = 1024  # +128
_PADDING_N_UNPADDED = 384  # 3 * 128
_PADDING_N_PADDED = 512  # +128
# hidden_pad = (K_padded - hidden_dim_unpadded) // 128 * 128 (rocm_aiter_moe.py)
_PADDING_HIDDEN_PAD_EXPECTED = 128
# intermediate_pad = (N_padded - intermediate_size_per_partition_unpadded)
#   // 64 * 64 * (2 if tp_size == 1 else 1) (rocm_aiter_moe.py); tp_size==1 here.
_PADDING_INTERMEDIATE_PAD_EXPECTED = 256

# AITER's W4A16 stage2 kernel raises NotImplementedError below a 256-wide
# physical intermediate (128 isn't enough), so MXFP4 needs its own N pair.
_PADDING_N_UNPADDED_MXFP4 = 512  # 2 * 256
_PADDING_N_PADDED_MXFP4 = 768  # +256
# Bias-less W4A16 forwards no intermediate pad (ROCm/aiter#6598); these
# weights have no bias.
_PADDING_INTERMEDIATE_PAD_EXPECTED_MXFP4_W4A16 = 0

# Both MXFP4 schemes also need a 256-wide physical hidden dim: W4A4's stage1
# GEMM silently produces NaN/Inf below it (confirmed: K=896/1152 -> NaN,
# K=768/1024 -> finite); W4A16 silently produces wrong output instead (K=896
# fails the cos_sim check below). Production enforces the same 256 floor via
# mxfp4_round_up_hidden_size_and_intermediate_size() before building weights,
# so this isn't just a test-only requirement.
_PADDING_K_UNPADDED_MXFP4 = 1024  # 4 * 256
_PADDING_K_PADDED_MXFP4 = 1280  # +256
# hidden_pad = (K_padded_mxfp4 - hidden_dim_unpadded) // 128 * 128.
_PADDING_HIDDEN_PAD_EXPECTED_MXFP4 = 256
# W4A4's SiLU path doubles intermediate_pad inside AITER, so it's forwarded undoubled.
_PADDING_INTERMEDIATE_PAD_EXPECTED_MXFP4_W4A4 = 256

# {no padding, hidden-only, intermediate-only, both} -> (pad_hidden, pad_intermediate)
_PADDING_MODES: dict[str, tuple[bool, bool]] = {
    "none": (False, False),
    "hidden": (True, False),
    "intermediate": (False, True),
    "both": (True, True),
}

# unquantized + the 4 fp8 configs AiterExperts supports (excludes MXFP4,
# covered separately by _PADDING_MXFP4_QUANT_CONFIGS below, and
# MK_QUANT_CONFIGS[1], unsupported).
_PADDING_QUANT_CONFIGS = [
    MK_QUANT_CONFIGS[0],  # unquantized
    MK_QUANT_CONFIGS[2],  # fp8 channel weights / per-token activations
    MK_QUANT_CONFIGS[3],  # fp8 per-tensor weights / per-tensor activations
    MK_QUANT_CONFIGS[4],  # fp8 per-tensor weights / per-token activations
    MK_QUANT_CONFIGS[5],  # fp8 128x128-block weights / 128-block activations
]
_PADDING_QUANT_IDS = [
    "unquantized",
    "fp8_channel_token",
    "fp8_tensor_tensor",
    "fp8_tensor_token",
    "fp8_block_token",
]


def _padding_matrix_fe_cls(
    quant_config: TestMoEQuantConfig | None,
) -> type[AiterExperts]:
    """Map a _PADDING_QUANT_CONFIGS/_PADDING_MXFP4_QUANT_CONFIGS entry to the
    AiterExperts leaf class that supports it (mirrors
    Config.fp8_quant_key_pair/mxfp4_quant_key_pair's scheme derivation)."""
    if quant_config is None:
        return AiterUnquantizedExperts
    if quant_config.weight_dtype == "mxfp4" or quant_config.quant_dtype == "mxfp4":
        return AiterMxfp4Experts
    if quant_config.block_shape is not None:
        return AiterFp8BlockExperts
    if quant_config.per_out_ch_quant:
        return AiterFp8ChannelExperts
    return AiterFp8TensorExperts


def _slice_gate_up_rows(t: torch.Tensor, real_per_half: int) -> torch.Tensor:
    """Slice a (E, 2*padded_per_half, ...) tensor's dim=1 down to the real
    gate/up halves of `real_per_half` size each."""
    padded_per_half = t.shape[1] // 2
    return torch.cat(
        [
            t[:, :real_per_half],
            t[:, padded_per_half : padded_per_half + real_per_half],
        ],
        dim=1,
    )


def _slice_unpadded_weights(
    weights: WeightTensors,
    quant_config: TestMoEQuantConfig | None,
    k_unpadded: int,
    n_unpadded: int,
) -> WeightTensors:
    """Derive the unpadded sub-block of a padded WeightTensors: same values,
    restricted to the region hidden_pad/intermediate_pad keeps.

    Scale-shape choice (per_out_ch) must match WeightTensors.make()."""
    block_shape = quant_config.block_shape if quant_config is not None else None
    per_out_ch = quant_config is not None and quant_config.per_out_ch_quant

    w1 = _slice_gate_up_rows(weights.w1[:, :, :k_unpadded], n_unpadded)
    w2 = weights.w2[:, :k_unpadded, :n_unpadded]

    if weights.w1_scale is None:
        w1_scale = w2_scale = None
    elif weights.w2_scale is None:
        raise AssertionError("w1_scale and w2_scale must both be set or both None")
    elif block_shape is not None:
        block_n, block_k = block_shape
        assert n_unpadded % block_n == 0 and k_unpadded % block_k == 0
        n_scale, k_scale = n_unpadded // block_n, k_unpadded // block_k
        w1_scale = _slice_gate_up_rows(weights.w1_scale, n_scale)[..., :k_scale]
        w2_scale = weights.w2_scale[:, :k_scale, :n_scale]
    elif per_out_ch:
        w1_scale = _slice_gate_up_rows(weights.w1_scale, n_unpadded)
        w2_scale = weights.w2_scale[:, :k_unpadded, :]
    else:
        # Per-tensor scale: shape (E, 1, 1), independent of K/N -- reuse as-is.
        w1_scale = weights.w1_scale
        w2_scale = weights.w2_scale

    return WeightTensors(w1=w1, w2=w2, w1_scale=w1_scale, w2_scale=w2_scale)


def _slice_unpadded_rank_tensors(
    rank_tensors: RankTensors, k_unpadded: int
) -> RankTensors:
    return RankTensors(
        hidden_states=rank_tensors.hidden_states[:, :k_unpadded].contiguous(),
        hidden_states_scale=rank_tensors.hidden_states_scale,
        topk_weights=rank_tensors.topk_weights,
        topk_ids=rank_tensors.topk_ids,
        expert_map=rank_tensors.expert_map,
    )


def _check_mxfp4_accuracy(
    ref_out: torch.Tensor, mk_out: torch.Tensor, fe_name: str
) -> None:
    """Shared mxfp4 accuracy check for _aiter_padding_matrix_worker and
    _aiter_token_padding_worker (callers pre-slice to the real region).

    Cosine similarity catches a sign-flipped mk_out that the magnitude
    guard can't (gfx950: 0.79-0.99 correct vs. <=0.01 corrupted); being
    scale-invariant, it in turn misses a uniform-scale error like
    rank_worker's ~5x-small AITER_MXFP4_BF16 bug, which the magnitude
    guard catches instead.
    """
    cos_sim = torch.nn.functional.cosine_similarity(
        mk_out.flatten().float(), ref_out.flatten().float(), dim=0
    )
    assert cos_sim > 0.5, (
        f"{fe_name} output (cos_sim={cos_sim:.4f} vs. reference) looks "
        "degenerate/decorrelated, not just numerically imprecise."
    )
    ref_scale = ref_out.abs().mean()
    mk_scale = mk_out.abs().mean()
    assert mk_scale > 0.5 * ref_scale, (
        f"{fe_name} output magnitude (mean |mk_out|={mk_scale:.6f}) looks "
        f"degenerate/zeroed vs. reference (mean |ref_out|={ref_scale:.6f})."
    )
    # Looser tolerance than the fp8/unquantized case: matches rank_worker's
    # main mxfp4 sweep's atol/rtol.
    check_accuracy(ref_out, mk_out, atol=1e-1, rtol=1e-1, percent=0.9)


def _aiter_padding_matrix_worker(
    pgi: ProcessGroupInfo,
    vllm_config: VllmConfig,
    cpu_group,
    padded_config: Config,
    padded_weights: WeightTensors,
    verbose: bool,
    hidden_pad_expected: int,
    intermediate_pad_expected: int,
):
    device = torch.device(f"cuda:{pgi.local_rank}")
    init_workspace_manager(device)
    set_random_seed(pgi.rank)

    weights = copy.deepcopy(padded_weights)
    weights.to_current_device()

    rank_tensors = RankTensors.make(padded_config, pgi)

    with mock.patch.object(
        rocm_aiter_ops, "fused_moe", wraps=rocm_aiter_ops.fused_moe
    ) as fused_moe_mock:
        mk_out = run_modular_kernel(
            pgi, vllm_config, padded_config, weights, rank_tensors
        )

    fe_name = padded_config.fused_experts_type.__name__
    assert fused_moe_mock.call_count > 0, (
        f"Expected {fe_name}.apply() to call rocm_aiter_ops.fused_moe."
    )
    for call in fused_moe_mock.call_args_list:
        assert call.kwargs["hidden_pad"] == hidden_pad_expected, (
            f"{fe_name}.apply() forwarded hidden_pad="
            f"{call.kwargs['hidden_pad']}, expected {hidden_pad_expected}."
        )
        assert call.kwargs["intermediate_pad"] == intermediate_pad_expected, (
            f"{fe_name}.apply() forwarded intermediate_pad="
            f"{call.kwargs['intermediate_pad']}, expected "
            f"{intermediate_pad_expected}."
        )

    k_unpadded = padded_config.hidden_dim_unpadded or padded_config.K
    n_unpadded = (
        padded_config.intermediate_size_per_partition_unpadded or padded_config.N
    )

    # AiterExperts.apply() never slices its own output -- the buffer stays
    # raw (padded) width; only the caller-sliced unpadded prefix is checked.
    assert mk_out.shape[-1] == padded_config.K, (
        f"{fe_name} output width {mk_out.shape[-1]} != raw hidden_dim "
        f"{padded_config.K}."
    )
    mk_out = mk_out[..., :k_unpadded]
    # Only the real slice is checked: beyond it is unspecified/reused memory.
    assert torch.isfinite(mk_out).all(), (
        f"{fe_name} output must not contain NaN/Inf in the real "
        "hidden_dim_unpadded-wide output slice."
    )

    is_mxfp4 = padded_config.weight_dtype == "mxfp4"
    if is_mxfp4:
        unpadded_weights = _slice_unpadded_mxfp4_weights(
            weights, k_unpadded, n_unpadded
        )
    else:
        unpadded_weights = _slice_unpadded_weights(
            weights, padded_config.quant_config, k_unpadded, n_unpadded
        )
    unpadded_rank_tensors = _slice_unpadded_rank_tensors(rank_tensors, k_unpadded)

    with set_current_vllm_config(vllm_config):
        ref_out = reference_moe_impl(
            padded_config, unpadded_weights, unpadded_rank_tensors
        )

    if (
        padded_config.is_w4a16_mxfp4
        and padded_config.activation == MoEActivation.SWIGLUOAI
    ):
        # AITER_MXFP4_BF16 silently miscomputes SWIGLUOAI; smoke test only
        # until #59766 (see rank_worker). SWIGLUOAI_UNINTERLEAVE isn't
        # exempted -- same kernel path, gets the full check below instead.
        assert mk_out.shape == ref_out.shape, (
            f"{fe_name} output shape {mk_out.shape} != reference shape {ref_out.shape}."
        )
        return

    if is_mxfp4:
        _check_mxfp4_accuracy(ref_out, mk_out, fe_name)
        return

    # ref_out's magnitude here (~1e-3-1e-2) is below atol=3e-2, so a zeroed-out
    # mk_out would still pass check_accuracy below -- guard against that.
    ref_scale = ref_out.abs().mean()
    mk_scale = mk_out.abs().mean()
    assert mk_scale > 0.5 * ref_scale, (
        f"{fe_name} output magnitude (mean |mk_out|={mk_scale:.6f}) looks "
        f"degenerate/zeroed vs. reference (mean |ref_out|={ref_scale:.6f})."
    )

    # Lenient check for every scheme, including unquantized: a strict
    # assert_close(atol=rtol=3e-2) spuriously fails ~0.1-0.2% of elements
    # on MI300 even for unquantized AiterExperts (confirmed on hardware).
    check_accuracy(ref_out, mk_out, atol=3e-2, rtol=3e-2, percent=0.9)


@require_aiter_moe
@pytest.mark.parametrize("quant_config", _PADDING_QUANT_CONFIGS, ids=_PADDING_QUANT_IDS)
@pytest.mark.parametrize("mode", list(_PADDING_MODES))
def test_aiter_moe_padding_matrix(mode: str, quant_config: TestMoEQuantConfig | None):
    """See https://github.com/vllm-project/vllm/issues/54966 ("Test padding").

    Exercises AiterExperts's hidden_pad/intermediate_pad (rocm_aiter_moe.py)
    across {no padding, hidden-only, intermediate-only, both} x the
    unquantized + 4 fp8 quant schemes it supports. Compares against an
    unpadded reference and verifies the hidden_pad/intermediate_pad
    AiterExperts.apply() forwards to rocm_aiter_ops.fused_moe.
    """
    from vllm.model_executor.layers.fused_moe.prepare_finalize import (
        MoEPrepareAndFinalizeNoDPEPModular,
    )

    pad_hidden, pad_intermediate = _PADDING_MODES[mode]

    if (
        quant_config is not None
        and quant_config.block_shape is not None
        and not pad_hidden
    ):
        pytest.skip(
            "AITER's block-quantized (128x128) CK GEMM kernel does not "
            f"support the raw (unpadded) hidden_dim={_PADDING_K_UNPADDED} "
            "shape on this hardware -- it raises 'wrong! device_gemm with "
            "the specified compilation parameters does not support this "
            "GEMM problem'. Only hidden_pad-forcing modes (raw "
            f"hidden_dim={_PADDING_K_PADDED}) are exercised for this quant "
            "scheme."
        )

    if (
        quant_config is not None
        and quant_config.block_shape is None
        and not pad_intermediate
    ):
        pytest.skip(
            "AITER v0.1.26's ck_moe_stage2 kernel doesn't support the raw "
            f"(unpadded) intermediate_size={_PADDING_N_UNPADDED} for fp8 "
            "per-channel/per-tensor schemes -- 'wrong! device_gemm ... "
            "does not support this GEMM problem'. Regressed vs v0.1.25 "
            "(https://github.com/vllm-project/vllm/pull/62486); unrelated "
            "to this test file. Only intermediate_pad-forcing modes "
            f"(intermediate_size={_PADDING_N_PADDED}) are exercised here "
            "until AITER fixes it upstream."
        )

    k = _PADDING_K_PADDED if pad_hidden else _PADDING_K_UNPADDED
    n = _PADDING_N_PADDED if pad_intermediate else _PADDING_N_UNPADDED

    config = Config(
        Ms=_PADDING_M,
        K=k,
        N=n,
        E=_PADDING_E,
        topks=_PADDING_TOPK,
        dtype=torch.bfloat16,
        quant_config=quant_config,
        prepare_finalize_type=MoEPrepareAndFinalizeNoDPEPModular,
        fused_experts_type=_padding_matrix_fe_cls(quant_config),
        world_size=1,
        hidden_dim_unpadded=_PADDING_K_UNPADDED if pad_hidden else None,
        intermediate_size_per_partition_unpadded=(
            _PADDING_N_UNPADDED if pad_intermediate else None
        ),
    )
    assert config.is_valid()[0]
    assert config.fe_supports_quant_scheme(), (
        f"AiterExperts does not support quant scheme {quant_config}."
    )

    weights = WeightTensors.make(config)
    vllm_config, env_dict = config.make_env_data()

    hidden_pad_expected = _PADDING_HIDDEN_PAD_EXPECTED if pad_hidden else 0
    intermediate_pad_expected = (
        _PADDING_INTERMEDIATE_PAD_EXPECTED if pad_intermediate else 0
    )

    parallel_launch_with_config(
        config.world_size,
        _aiter_padding_matrix_worker,
        vllm_config,
        env_dict,
        config,
        weights,
        False,
        hidden_pad_expected,
        intermediate_pad_expected,
    )


# mxfp4 weight_dtype/quant_dtype entries conditionally appended to
# MK_QUANT_CONFIGS when has_aiter() (see mk_objects.py): W4A16 (mxfp4 weight,
# unquantized activation) and W4A4 (both mxfp4).
_PADDING_MXFP4_QUANT_CONFIGS = [
    c
    for c in MK_QUANT_CONFIGS
    if c is not None and (c.weight_dtype == "mxfp4" or c.quant_dtype == "mxfp4")
]
_PADDING_MXFP4_QUANT_IDS = [
    "mxfp4_w4a4" if c.quant_dtype == "mxfp4" else "mxfp4_w4a16"
    for c in _PADDING_MXFP4_QUANT_CONFIGS
]


def _slice_unpadded_mxfp4_weights(
    weights: WeightTensors, k_unpadded: int, n_unpadded: int
) -> WeightTensors:
    """MXFP4 counterpart to _slice_unpadded_weights: slices the packed
    uint8/block-scale tensors directly so the result can feed
    reference_moe_impl like the fp8 path does.

    downcast_to_mxfp() packs 2 elements/byte along the quantized axis with
    32-wide scale blocks (MXFP_BLOCK_SIZE); this file's MXFP4 padding
    constants are multiples of both (lcm=64), so every slice lands on a
    byte/scale-block boundary. Gate/up interleave is left to
    reference_moe_impl, which expects pre-interleave row order.
    """
    assert weights.w1_scale is not None and weights.w2_scale is not None, (
        "mxfp4 weights must carry block scales"
    )
    assert k_unpadded % 64 == 0 and n_unpadded % 64 == 0

    w1 = _slice_gate_up_rows(weights.w1[:, :, : k_unpadded // 2], n_unpadded)
    w1_scale = _slice_gate_up_rows(
        weights.w1_scale[:, :, : k_unpadded // 32], n_unpadded
    )
    w2 = weights.w2[:, :k_unpadded, : n_unpadded // 2]
    w2_scale = weights.w2_scale[:, :k_unpadded, : n_unpadded // 32]

    return WeightTensors(w1=w1, w2=w2, w1_scale=w1_scale, w2_scale=w2_scale)


@require_aiter_moe
@pytest.mark.parametrize(
    "quant_config", _PADDING_MXFP4_QUANT_CONFIGS, ids=_PADDING_MXFP4_QUANT_IDS
)
@pytest.mark.parametrize("mode", list(_PADDING_MODES))
def test_aiter_moe_padding_matrix_mxfp4(mode: str, quant_config: TestMoEQuantConfig):
    """See https://github.com/vllm-project/vllm/issues/54966 ("Test padding").

    MXFP4 counterpart to test_aiter_moe_padding_matrix: W4A16 (mxfp4 weight,
    unquantized activation) and W4A4 (both mxfp4). W4A16 uses
    SWIGLUOAI_UNINTERLEAVE to dodge the AITER_MXFP4_BF16 SWIGLUOAI bug
    (#59766, see rank_worker) and get the full reference comparison like
    W4A4 (SILU) -- only possible since #62907 taught the shared
    reference/NYI infra to treat SWIGLUOAI_UNINTERLEAVE this way.
    """
    from vllm.model_executor.layers.fused_moe.prepare_finalize import (
        MoEPrepareAndFinalizeNoDPEPModular,
    )

    pad_hidden, pad_intermediate = _PADDING_MODES[mode]
    is_w4a16 = quant_config.quant_dtype is None

    k = _PADDING_K_PADDED_MXFP4 if pad_hidden else _PADDING_K_UNPADDED_MXFP4
    n = _PADDING_N_PADDED_MXFP4 if pad_intermediate else _PADDING_N_UNPADDED_MXFP4

    config = Config(
        Ms=_PADDING_M,
        K=k,
        N=n,
        E=_PADDING_E,
        topks=_PADDING_TOPK,
        dtype=torch.bfloat16,
        quant_config=quant_config,
        activation=(
            MoEActivation.SWIGLUOAI_UNINTERLEAVE if is_w4a16 else MoEActivation.SILU
        ),
        prepare_finalize_type=MoEPrepareAndFinalizeNoDPEPModular,
        fused_experts_type=_padding_matrix_fe_cls(quant_config),
        world_size=1,
        hidden_dim_unpadded=_PADDING_K_UNPADDED_MXFP4 if pad_hidden else None,
        intermediate_size_per_partition_unpadded=(
            _PADDING_N_UNPADDED_MXFP4 if pad_intermediate else None
        ),
    )
    if not config.fe_supports_quant_scheme():
        pytest.skip(
            f"AiterMxfp4Experts does not support quant scheme {quant_config} "
            "on this GPU (gfx950-only, not gfx1250)."
        )
    assert config.is_valid()[0]

    weights = WeightTensors.make(config)
    vllm_config, env_dict = config.make_env_data()

    hidden_pad_expected = _PADDING_HIDDEN_PAD_EXPECTED_MXFP4 if pad_hidden else 0
    if not pad_intermediate:
        intermediate_pad_expected = 0
    elif is_w4a16:
        intermediate_pad_expected = _PADDING_INTERMEDIATE_PAD_EXPECTED_MXFP4_W4A16
    else:
        intermediate_pad_expected = _PADDING_INTERMEDIATE_PAD_EXPECTED_MXFP4_W4A4

    parallel_launch_with_config(
        config.world_size,
        _aiter_padding_matrix_worker,
        vllm_config,
        env_dict,
        config,
        weights,
        False,
        hidden_pad_expected,
        intermediate_pad_expected,
    )


# --- 4c: HIP-graph token padding -- inf/nan garbage rows (topk_ids=-1) ------

# AiterExperts isolates garbage rows from real rows under both AITER sorting
# backends, and reference_moe_impl's dispatch (`mask = topk_ids == i`) is
# likewise row-local, so comparing real rows against it is valid. Exception:
# AiterExperts's a1 quant scale is normally fixed before garbage injection
# (computed in RankTensors.make()), but "fp8_tensor_token" computes it live
# from the (already-injected) hidden_states -- see the skip below.

# {mode name -> {row index: fill value}}. Covers multiple garbage-row counts
# and positions, and both inf and nan.
_TOKEN_PADDING_GARBAGE_MODES: dict[str, dict[int, float]] = {
    "single_inf": {3: float("inf")},
    "single_nan": {5: float("nan")},
    "multiple_mixed": {
        1: float("inf"),
        4: float("-inf"),
        7: float("nan"),
        12: float("inf"),
    },
}


def _apply_token_padding_garbage_rows(
    rank_tensors: RankTensors, garbage_rows: dict[int, float]
) -> None:
    """Simulate the HIP-graph padding-token contract in-place: garbage rows
    get inf/nan hidden_states and their routing masked to topk_ids=-1 /
    topk_weights=0, mirroring grouped_topk_router.py's `is_padding` masking.
    """
    for row, fill in garbage_rows.items():
        rank_tensors.hidden_states[row].fill_(fill)
        rank_tensors.topk_ids[row].fill_(-1)
        rank_tensors.topk_weights[row].fill_(0.0)


def _aiter_token_padding_worker(
    pgi: ProcessGroupInfo,
    vllm_config: VllmConfig,
    cpu_group,
    config: Config,
    weights: WeightTensors,
    verbose: bool,
    garbage_rows: dict[int, float],
):
    device = torch.device(f"cuda:{pgi.local_rank}")
    init_workspace_manager(device)
    set_random_seed(pgi.rank)

    weights = copy.deepcopy(weights)
    weights.to_current_device()

    rank_tensors = RankTensors.make(config, pgi)
    _apply_token_padding_garbage_rows(rank_tensors, garbage_rows)

    with set_current_vllm_config(vllm_config):
        mk_out = run_modular_kernel(pgi, vllm_config, config, weights, rank_tensors)
        ref_out = reference_moe_impl(config, weights, rank_tensors)

    real_rows = [i for i in range(config.Ms) if i not in garbage_rows]
    fe_name = config.fused_experts_type.__name__

    assert torch.isfinite(mk_out[real_rows]).all(), (
        f"Garbage (padding) token rows leaked NaN/Inf into real rows' output "
        f"through {fe_name}."
    )

    if config.is_w4a16_mxfp4 and config.activation == MoEActivation.SWIGLUOAI:
        # AITER_MXFP4_BF16 silently miscomputes SWIGLUOAI; smoke test only
        # (finite real rows, already checked) until #59766 (see rank_worker).
        # SWIGLUOAI_UNINTERLEAVE isn't exempted -- same kernel path, gets
        # the full check below instead.
        return

    if config.weight_dtype == "mxfp4":
        _check_mxfp4_accuracy(ref_out[real_rows], mk_out[real_rows], fe_name)
        return

    # ref_out's magnitude here (~1e-3-1e-2) is below atol=3e-2, so a zeroed-out
    # mk_out would still pass the checks below -- guard against that.
    ref_scale = ref_out[real_rows].abs().mean()
    mk_scale = mk_out[real_rows].abs().mean()
    assert mk_scale > 0.5 * ref_scale, (
        f"{fe_name} output magnitude (mean |mk_out|={mk_scale:.6f}) looks "
        f"degenerate/zeroed vs. reference (mean |ref_out|={ref_scale:.6f})."
    )

    if config.quant_config is not None:
        check_accuracy(
            ref_out[real_rows], mk_out[real_rows], atol=3e-2, rtol=3e-2, percent=0.9
        )
    else:
        torch.testing.assert_close(
            ref_out[real_rows], mk_out[real_rows], atol=3e-2, rtol=3e-2
        )


@require_aiter_moe
@pytest.mark.parametrize("quant_config", _PADDING_QUANT_CONFIGS, ids=_PADDING_QUANT_IDS)
@pytest.mark.parametrize("garbage_mode", list(_TOKEN_PADDING_GARBAGE_MODES))
def test_aiter_moe_token_padding_garbage_rows(
    garbage_mode: str, quant_config: TestMoEQuantConfig | None
):
    """See https://github.com/vllm-project/vllm/issues/54966 ("Test padding").

    Simulates HIP-graph token padding: a subset of rows get inf/nan
    hidden_states with topk_ids=-1 / topk_weights=0, mirroring the router's
    padding-token masking contract (grouped_topk_router.py). Verifies the
    real (non-garbage) rows' output through AiterExperts remains finite and
    matches reference_moe_impl, across multiple garbage-row counts/positions
    and both inf and nan fill values, for unquantized + the 4 fp8 quant
    schemes AiterExperts supports.
    """
    from vllm.model_executor.layers.fused_moe.prepare_finalize import (
        MoEPrepareAndFinalizeNoDPEPModular,
    )

    garbage_rows = _TOKEN_PADDING_GARBAGE_MODES[garbage_mode]

    # Reuses 4b's already-confirmed 128-aligned ("padded") K/N -- these are
    # known to work across all 5 quant schemes here, including AITER's
    # block-quant kernel (which 4b's _PADDING_K_UNPADDED/_PADDING_N_UNPADDED
    # sizes do not support). Token-padding safety doesn't depend on
    # hidden_pad/intermediate_pad, so there's no need for a separate shape.
    config = Config(
        Ms=_PADDING_M,
        K=_PADDING_K_PADDED,
        N=_PADDING_N_PADDED,
        E=_PADDING_E,
        topks=_PADDING_TOPK,
        dtype=torch.bfloat16,
        quant_config=quant_config,
        prepare_finalize_type=MoEPrepareAndFinalizeNoDPEPModular,
        fused_experts_type=_padding_matrix_fe_cls(quant_config),
        world_size=1,
    )
    assert config.is_valid()[0]
    assert config.fe_supports_quant_scheme(), (
        f"AiterExperts does not support quant scheme {quant_config}."
    )

    # This (weight, activation) pair is AiterExperts's real per-tensor
    # dynamic-activation-quant scheme -- its batch-wide max-abs scale is
    # poisoned by a real inf garbage row. Upstream bug:
    # https://github.com/ROCm/aiter/issues/6275.
    if (
        quant_config is not None
        and config.fp8_quant_key_pair() == (kFp8StaticTensorSym, kFp8DynamicTensorSym)
        and any(v in (float("inf"), float("-inf")) for v in garbage_rows.values())
    ):
        pytest.skip(
            "Batch-wide dynamic per-tensor quant scale is poisoned by a "
            "real inf garbage row. See "
            "https://github.com/ROCm/aiter/issues/6275."
        )

    if (
        quant_config is not None
        and config.fp8_quant_key_pair()[0] == kFp8StaticTensorSym
    ):
        pytest.skip(
            "AITER fused_moe_2stages allocates a2 with torch.empty and stage1 "
            "never writes the topk_ids=-1 slots, so the dynamic per-tensor a2 "
            "quant scale is taken over stale memory and can zero every real "
            "row. Remove once AITER_VERSION includes https://github.com/ROCm/aiter/pull/6568."
        )

    weights = WeightTensors.make(config)
    vllm_config, env_dict = config.make_env_data()

    parallel_launch_with_config(
        config.world_size,
        _aiter_token_padding_worker,
        vllm_config,
        env_dict,
        config,
        weights,
        False,
        garbage_rows,
    )


@require_aiter_moe
@pytest.mark.parametrize(
    "quant_config", _PADDING_MXFP4_QUANT_CONFIGS, ids=_PADDING_MXFP4_QUANT_IDS
)
@pytest.mark.parametrize("garbage_mode", list(_TOKEN_PADDING_GARBAGE_MODES))
def test_aiter_moe_token_padding_garbage_rows_mxfp4(
    garbage_mode: str, quant_config: TestMoEQuantConfig
):
    """See https://github.com/vllm-project/vllm/issues/54966 ("Test padding").

    MXFP4 counterpart to test_aiter_moe_token_padding_garbage_rows. Uses
    SWIGLUOAI_UNINTERLEAVE for W4A16 for the same reason as
    test_aiter_moe_padding_matrix_mxfp4.
    """
    from vllm.model_executor.layers.fused_moe.prepare_finalize import (
        MoEPrepareAndFinalizeNoDPEPModular,
    )

    garbage_rows = _TOKEN_PADDING_GARBAGE_MODES[garbage_mode]
    is_w4a16 = quant_config.quant_dtype is None

    # Reuses test_aiter_moe_padding_matrix_mxfp4's 256-aligned K/N (required
    # by AITER's MXFP4 kernels). Token-padding safety doesn't depend on
    # hidden_pad/intermediate_pad, so no separate shape is needed here.
    config = Config(
        Ms=_PADDING_M,
        K=_PADDING_K_PADDED_MXFP4,
        N=_PADDING_N_PADDED_MXFP4,
        E=_PADDING_E,
        topks=_PADDING_TOPK,
        dtype=torch.bfloat16,
        quant_config=quant_config,
        activation=(
            MoEActivation.SWIGLUOAI_UNINTERLEAVE if is_w4a16 else MoEActivation.SILU
        ),
        prepare_finalize_type=MoEPrepareAndFinalizeNoDPEPModular,
        fused_experts_type=_padding_matrix_fe_cls(quant_config),
        world_size=1,
    )
    if not config.fe_supports_quant_scheme():
        pytest.skip(
            f"AiterMxfp4Experts does not support quant scheme {quant_config} "
            "on this GPU (gfx950-only, not gfx1250)."
        )
    assert config.is_valid()[0]

    weights = WeightTensors.make(config)
    vllm_config, env_dict = config.make_env_data()

    parallel_launch_with_config(
        config.world_size,
        _aiter_token_padding_worker,
        vllm_config,
        env_dict,
        config,
        weights,
        False,
        garbage_rows,
    )


if __name__ == "__main__":
    # Ability to test individual PrepareAndFinalize and FusedExperts combination
    from .modular_kernel_tools.cli_args import make_config, make_config_arg_parser

    parser = make_config_arg_parser(
        description=(
            "Run single prepare-finalize & fused-experts combination test"
            "Example : python3 -m tests.kernels.moe.test_modular_kernel_combinations "
            "--pf-type DeepEPLLPrepareAndFinalize --experts-type BatchedTritonExperts"
        )
    )
    args = parser.parse_args()
    config = make_config(args)

    run(config, True)
