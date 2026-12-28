# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Forward of a MoE layer on a Hopper FlashInfer FP4 megakernel for a step
outside a CUDA graph: the kernels of `MoERunner.forward` in the same order,
without the custom op and the modular-kernel stages."""

import weakref
from typing import TYPE_CHECKING, cast

import torch

from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep import FlashInferMoeEp
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExpertsOrder,
)
from vllm.utils.torch_utils import _USE_LAYERNAME

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner


def _covers(runner: "MoERunner") -> bool:
    """Whether `eager_forward` covers the layer of this runner."""
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    adapter = runner._megakernel_adapter()
    if (
        adapter is None
        or not adapter.direct_output
        or type(runner) is not MoERunner
        or runner.gate is None
        or runner._fse_fuse_gate
        or runner.moe_config.is_sequence_parallel
        or not runner._adds_shared_output_only()
    ):
        return False
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptNvFp4FusedMoE,
    )
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
    from vllm.model_executor.layers.quantization.online.moe_base import (
        OnlineMoEMethodBase,
    )

    # These `apply` methods only hand the call to the kernel, as this forward
    # does; any class that keeps one of them is covered.
    return type(runner._quant_method).apply in (
        Mxfp4MoEMethod.apply,
        OnlineMoEMethodBase.apply,
        ModelOptNvFp4FusedMoE.apply,
    )


def eager_forward(
    runner: "MoERunner",
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor | None,
) -> torch.Tensor | None:
    """`runner.forward` for a step outside a CUDA graph, or None (nothing was
    done) when the step or the layer needs the generic path."""
    kernel = runner._quant_method.moe_kernel
    if kernel is None or torch.compiler.is_compiling():
        return None
    if runner._eager_kernel is None or runner._eager_kernel() is not kernel:
        runner._eager_kernel = weakref.ref(kernel)
        runner._eager_covers = _covers(runner)
    # Without layer names the custom op finds its layer through a counter in
    # the forward context, which only the op advances.
    if (
        not runner._eager_covers
        or torch.cuda.is_current_stream_capturing()
        or (
            not _USE_LAYERNAME
            and is_forward_context_available()
            and get_forward_context().all_moe_layers is not None
        )
    ):
        return None

    adapter = cast(FlashInferMoeEp, runner._megakernel_adapter())
    gate, shared_experts = runner.gate, runner._shared_experts
    assert gate is not None and shared_experts is not None
    runner.routed_experts._ensure_moe_quant_config_init()
    router_logits, _ = gate(hidden_states)
    with runner._sequence_parallel_context():
        shared_experts(hidden_states, SharedExpertsOrder.NO_OVERLAP)
        addend = shared_experts.output
        topk_weights, topk_ids = runner.router.select_experts(
            hidden_states=hidden_states,
            router_logits=router_logits,
            topk_indices_dtype=runner._quant_method.topk_indices_dtype,
            input_ids=input_ids,
        )
        output = torch.empty_like(hidden_states)
        if adapter.folds_shared_output:
            with adapter.folding(addend, None):
                adapter(hidden_states, topk_ids, topk_weights, output)
            return output
        adapter(hidden_states, topk_ids, topk_weights, output)
    return addend + output
