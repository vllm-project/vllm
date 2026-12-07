# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from inspect import signature
from typing import TYPE_CHECKING, Any

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    maybe_make_prepare_finalize,
)
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.fused_moe_modular_method import (
    FusedMoEModularMethod,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEExpertsModular,
    FusedMoEPrepareAndFinalizeModular,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner


def _make_eep_experts(
    quant_method: FusedMoEMethodBase,
    source_experts: FusedMoEExpertsModular,
    prepare_finalize: FusedMoEPrepareAndFinalizeModular,
    moe_config: FusedMoEConfig,
) -> FusedMoEExpertsModular:
    experts_cls = source_experts.__class__
    assert quant_method.moe_quant_config is not None
    experts_kwargs: dict[str, Any] = {
        "moe_config": moe_config,
        "quant_config": quant_method.moe_quant_config,
    }
    if prepare_finalize.activation_format.is_batched:
        max_num_tokens = prepare_finalize.max_num_tokens_per_rank()
        assert max_num_tokens is not None
        experts_kwargs.update(
            max_num_tokens=max_num_tokens,
            num_dispatchers=prepare_finalize.num_dispatchers(),
        )

    # Expert kernels with extra init params need explicit EEP support.
    generic_arg_names = set(signature(mk.FusedMoEExperts.__init__).parameters)
    ctor_arg_names = set(signature(experts_cls.__init__).parameters)
    if "activation_key" in ctor_arg_names:
        # Static INT8 Triton experts must be rebuilt with their activation key.
        experts_kwargs["activation_key"] = getattr(
            source_experts, "activation_key", None
        )
        generic_arg_names.add("activation_key")
    if "defer_finalize" in ctor_arg_names:
        experts_kwargs["defer_finalize"] = getattr(
            source_experts, "defer_finalize", False
        )
        generic_arg_names.add("defer_finalize")
    unsupported_args = ctor_arg_names - generic_arg_names
    missing_args = set(experts_kwargs) - ctor_arg_names
    if unsupported_args or missing_args:
        raise NotImplementedError(
            f"{experts_cls.__name__} experts do not support Elastic EP."
        )

    experts = experts_cls(**experts_kwargs)
    mxfp4_backend = getattr(quant_method, "mxfp4_backend", None)
    if mxfp4_backend is not None:
        from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
            AiterMxfp4Experts,
            aiter_mxfp4_q_dtype_a,
        )

        if isinstance(experts, AiterMxfp4Experts):
            # The rebuilt experts run the same backend as the ones they replace.
            experts.q_dtype_a = aiter_mxfp4_q_dtype_a(moe_config, mxfp4_backend)
    return experts


def make_eep_staged_quant_method(
    module: "MoERunner",
    moe_config: FusedMoEConfig,
    *,
    all2all_manager: Any,
) -> FusedMoEMethodBase | None:
    quant_method = module._quant_method
    if not quant_method.supports_internal_mk:
        return None
    if getattr(quant_method, "wraps_legacy_quant_method", False):
        return None

    old_format = module.moe_config.activation_format
    new_format = moe_config.activation_format
    assert new_format == old_format

    moe_kernel = quant_method.moe_kernel
    if moe_kernel is None:
        return None
    if moe_kernel.is_monolithic:
        raise NotImplementedError(
            "Elastic EP full modular-kernel staging is not supported for "
            "monolithic fused MoE kernels."
        )
    if quant_method.moe_quant_config is None:
        raise ValueError(
            "Elastic EP full modular-kernel staging requires initialized "
            "MoE quant config."
        )

    prepare_finalize = maybe_make_prepare_finalize(
        moe_config,
        quant_method.moe_quant_config,
        routing_tables=None,
        allow_new_interface=True,
        use_monolithic=quant_method.is_monolithic,
        all2all_manager=all2all_manager,
    )
    assert prepare_finalize is not None
    assert isinstance(prepare_finalize, FusedMoEPrepareAndFinalizeModular)

    source_experts = moe_kernel.fused_experts
    assert isinstance(source_experts, FusedMoEExpertsModular)

    experts = _make_eep_experts(
        quant_method,
        source_experts,
        prepare_finalize,
        moe_config,
    )

    if isinstance(quant_method, FusedMoEModularMethod):
        base_quant_method = quant_method.old_quant_method
    else:
        base_quant_method = quant_method

    return FusedMoEModularMethod(
        base_quant_method,
        mk.FusedMoEKernel(
            prepare_finalize,
            experts,
        ),
    )
