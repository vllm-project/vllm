# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext

import pytest
import torch
from torch import nn

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.fused_moe.runner.moe_sp_hook import MoESPHook
from vllm.models.common.ops.model_sp_adapter import SPRuntime


class _QuantMethod:
    def __init__(self, internal_mk: bool = False) -> None:
        self.supports_internal_mk = internal_mk
        self.supports_internal_sp_hooks = False
        self.method_name = "test-internal-mk" if internal_mk else "test-external"


class _RoutedExperts(nn.Module):
    def __init__(self, quant_method: _QuantMethod) -> None:
        super().__init__()
        self.quant_method = quant_method

    def _ensure_moe_quant_config_init(self) -> None:
        pass


class _Runner(MoERunner):
    def __init__(self, expert_output, internal_mk: bool = False) -> None:
        config = FusedMoEConfig(
            num_experts=1,
            experts_per_token=1,
            hidden_dim=2,
            intermediate_size=2,
            num_local_experts=1,
            num_logical_experts=1,
            activation=MoEActivation.SILU,
            device="cpu",
            routing_method=RoutingMethodType.Renormalize,
            moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
            in_dtype=torch.float32,
        )
        super().__init__(
            layer_name=f"test_sp_hook_{id(self)}",
            moe_config=config,
            router=nn.Module(),
            routed_experts=_RoutedExperts(_QuantMethod(internal_mk)),
        )
        self.expert_output = expert_output
        self.shared_output = None
        self.stages = []

    def _sequence_parallel_context(self):
        return nullcontext()

    def _maybe_dispatch(self, hidden_states, router_logits):
        self.stages.append("dispatch")
        return hidden_states, router_logits, None

    def _apply_quant_method(self, **kwargs):
        self.stages.append("experts")
        return self.shared_output, self.expert_output

    def _maybe_combine(self, shared_output, expert_output):
        self.stages.append("combine")
        if shared_output is not None:
            return shared_output, expert_output
        return expert_output


class _RecordingHook(MoESPHook):
    def __init__(self, stages, contexts) -> None:
        self.stages = stages
        self.contexts = contexts

    def pre_dispatch(self, runner, context, hidden_states, router_logits):
        self.stages.append("pre_dispatch")
        self.contexts.append(context)
        return hidden_states, router_logits

    def post_dispatch(self, runner, context, dispatch_result):
        self.stages.append("post_dispatch")
        assert context is self.contexts[-1]
        return dispatch_result

    def pre_combine(self, runner, context, expert_output, shared_output):
        self.stages.append("pre_combine")
        assert context is self.contexts[-1]
        return expert_output, shared_output

    def post_combine(self, runner, context, output):
        self.stages.append("post_combine")
        assert context is self.contexts[-1]
        return output


def _unfinalized_output() -> UnfinalizedMoEOutput:
    return UnfinalizedMoEOutput(
        gemm2_permuted=torch.zeros(2, 2),
        expert_weights=torch.ones(2, 1),
        expanded_idx_to_permuted_idx=torch.arange(2, dtype=torch.int32).view(2, 1),
    )


def test_moe_sp_hooks_preserve_shared_and_unfinalized_outputs(default_vllm_config):
    expert_output = _unfinalized_output()
    shared_output = torch.ones(2, 2)
    runner = _Runner(expert_output)
    runner.shared_output = shared_output
    contexts = []
    hook = _RecordingHook(runner.stages, contexts)
    SPRuntime(lambda: 8).register_moe(runner, hook=hook)

    hidden_states = torch.zeros(2, 2)
    router_logits = torch.zeros(2, 1)
    for _ in range(2):
        output = runner._forward_impl(hidden_states, router_logits, None)
        assert isinstance(output, tuple)
        assert output[0] is shared_output
        assert output[1] is expert_output

    assert runner.stages == [
        "pre_dispatch",
        "dispatch",
        "post_dispatch",
        "experts",
        "pre_combine",
        "combine",
        "post_combine",
    ] * 2
    assert len(contexts) == 2
    assert contexts[0] is not contexts[1]
    assert all(context.num_tokens == 8 for context in contexts)


def test_internal_mk_without_sp_hook_contract_fails_closed(default_vllm_config):
    runner = _Runner(torch.zeros(2, 2), internal_mk=True)
    SPRuntime(lambda: None).register_moe(runner, hook=MoESPHook())

    with pytest.raises(NotImplementedError, match="internal dispatch/combine"):
        runner._forward_impl(torch.zeros(2, 2), torch.zeros(2, 1), None)
    assert runner.stages == []
