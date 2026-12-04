# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable

import pytest
import torch
from torch import nn

from vllm.model_executor.layers import sp_hooks, sp_model_hooks
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.layers.sp_hooks import (
    FusedSPHook,
    PlainSPHook,
    SPProjectionHook,
)
from vllm.model_executor.layers.sp_model_hooks import (
    PPSPModelHook,
    SPModelHook,
    StandardSPModelHook,
)
from vllm.models.common.ops import model_sp_adapter
from vllm.models.common.ops.model_sp_adapter import (
    MODEL_SP_ADAPTERS,
    ModelSPAdapter,
    SPRuntime,
    TemplateSPAdapter,
    register_model_sp_adapter,
)
from vllm.models.common.ops.sp_linear import AGMM, MMRS
from vllm.sequence import IntermediateTensors


def _linear(column: bool) -> ColumnParallelLinear | RowParallelLinear:
    cls = ColumnParallelLinear if column else RowParallelLinear
    layer = cls(4, 4, bias=False, params_dtype=torch.float32, return_bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.arange(16, dtype=torch.float32).reshape(4, 4) / 16)
    return layer


def _input() -> torch.Tensor:
    return torch.arange(8, dtype=torch.float32).reshape(2, 4) / 8


def _gemm(layer: ColumnParallelLinear | RowParallelLinear, x: torch.Tensor):
    return x @ layer.weight.t()


class _FusionMixin:
    def __init__(self, layer, can_fuse: bool) -> None:
        super().__init__(layer)
        self.can_fuse_result = can_fuse

    def can_fuse(self, x: torch.Tensor) -> bool:
        return self.can_fuse_result

    def fused(self, x: torch.Tensor, num_tokens: int) -> torch.Tensor:
        return _gemm(self.layer, x) + 5


class _AGBoundary(_FusionMixin, AGMM):
    pass


class _MMRSBoundary(_FusionMixin, MMRS):
    pass


class _Capture:
    def post(self, layer, context, output):
        self.flags = (
            context.sp_active,
            context.skip_gemm,
            context.skip_reduce_scatter,
        )
        return super().post(layer, context, output)


class _PlainHook(_Capture, PlainSPHook):
    pass


class _FusedHook(_Capture, FusedSPHook):
    def __init__(self, can_fuse: bool = True) -> None:
        super().__init__()
        self.can_fuse = can_fuse

    def create_boundary(self, layer):
        cls = _AGBoundary if isinstance(layer, ColumnParallelLinear) else _MMRSBoundary
        return cls(layer, self.can_fuse)


def test_unregistered_linears_default_to_tp_only(dist_init, monkeypatch):
    def unexpected_collective(x):
        raise AssertionError("Unregistered linears must not run SP collectives")

    monkeypatch.setattr(sp_hooks, "sp_all_gather", unexpected_collective)
    monkeypatch.setattr(sp_hooks, "sp_reduce_scatter", unexpected_collective)
    x = _input()

    for column in (True, False):
        layer = _linear(column)
        torch.testing.assert_close(layer(x), _gemm(layer, x))


def test_registered_adapter_applies_after_model_construction(dist_init, monkeypatch):
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.qkv = _linear(True)
            self.o = _linear(False)
            self.gate_up = _linear(True)
            self.down = _linear(False)

    monkeypatch.dict(MODEL_SP_ADAPTERS, {}, clear=True)
    configured_models = []

    @register_model_sp_adapter("TestForCausalLM")
    class Adapter(ModelSPAdapter):
        def configure(self, model: nn.Module, runtime: SPRuntime) -> None:
            configured_models.append(model)
            for projection in (model.qkv, model.o, model.gate_up, model.down):
                runtime.register_projection(projection, PlainSPHook())

    def unexpected_collective(x):
        raise AssertionError("inactive SP must not run SP collectives")

    monkeypatch.setattr(sp_hooks, "sp_all_gather", unexpected_collective)
    monkeypatch.setattr(sp_hooks, "sp_reduce_scatter", unexpected_collective)
    model = Model()
    assert configured_models == []

    adapter_cls = MODEL_SP_ADAPTERS.get("TestForCausalLM")
    assert adapter_cls is Adapter
    SPRuntime(lambda: None).register_model(model, "TestForCausalLM")
    assert configured_models == [model]
    assert not model.o.reduce_results
    assert not model.down.reduce_results

    for projection in (model.qkv, model.o, model.gate_up, model.down):
        x = _input()
        torch.testing.assert_close(projection(x), _gemm(projection, x))


@pytest.mark.parametrize(
    ("hook_factory", "fused"),
    [
        (lambda: PlainSPHook(), False),
        (lambda: _FusedHook(can_fuse=False), False),
        (lambda: _FusedHook(can_fuse=True), True),
    ],
)
def test_column_sp_hook_selects_plain_fallback_or_fused(
    dist_init, monkeypatch, hook_factory: Callable[[], SPProjectionHook], fused: bool
):
    layer = _linear(True)
    x = _input()
    gathered = torch.cat((x, x + 1))
    monkeypatch.setattr(sp_hooks, "sp_all_gather", lambda _: gathered)

    def unexpected_reduce_scatter(x):
        raise AssertionError("Column SP output must not be reduce-scattered")

    monkeypatch.setattr(sp_hooks, "sp_reduce_scatter", unexpected_reduce_scatter)
    SPRuntime(lambda: 4).register_projection(layer, hook_factory())

    expected = _gemm(layer, x) + 5 if fused else _gemm(layer, gathered)
    torch.testing.assert_close(layer(x), expected)


def test_row_hooks_set_independent_gemm_and_scatter_controls(dist_init, monkeypatch):
    monkeypatch.setattr(sp_hooks, "sp_reduce_scatter", lambda output: output + 1)
    x = _input()
    cases = (
        (_PlainHook(), 1, (True, False, False)),
        (_FusedHook(), 5, (True, True, True)),
    )
    for hook, offset, expected_flags in cases:
        layer = _linear(False)
        assert layer.reduce_results
        SPRuntime(lambda: 4).register_projection(layer, hook)
        assert not layer.reduce_results
        torch.testing.assert_close(layer(x), _gemm(layer, x) + offset)
        assert hook.flags == expected_flags


def test_sp_inactive_uses_original_linear_path(dist_init, monkeypatch):
    def unexpected_collective(x):
        raise AssertionError("inactive SP must not run SP collectives")

    monkeypatch.setattr(sp_hooks, "sp_all_gather", unexpected_collective)
    monkeypatch.setattr(sp_hooks, "sp_reduce_scatter", unexpected_collective)
    runtime = SPRuntime(lambda: None)
    x = _input()

    for column in (True, False):
        layer = _linear(column)
        runtime.register_projection(layer, PlainSPHook())
        torch.testing.assert_close(layer(x), _gemm(layer, x))


def test_plain_sp_hook_respects_parent_activation(dist_init, monkeypatch):
    """A row layer must reduce-scatter full-size input when an enclosing
    hook already activated SP, instead of recomputing the shape
    heuristic and dropping the collective."""

    class Parent(nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer = layer

        def forward(self, x):
            return self.layer(x)

    def activate(module, context, args, kwargs):
        context.sp_active = True

    monkeypatch.setattr(sp_hooks, "sp_reduce_scatter", lambda output: output + 1)
    layer = _linear(False)
    parent = Parent(layer)
    runtime = SPRuntime(lambda: 4)
    runtime.register_module(parent, pre_hook=activate)
    runtime.register_projection(layer, PlainSPHook())

    x = torch.arange(16, dtype=torch.float32).reshape(4, 4) / 16
    torch.testing.assert_close(parent(x), _gemm(layer, x) + 1)


class _Attention(nn.Module):
    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor):
        return hidden_states


class _TemplateModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _Attention()
        self.o_proj = _linear(False)
        self.gate_up_proj = _linear(True)
        self.down_proj = _linear(False)


def test_template_adapter_registers_plain_sp_and_attention_gather(
    dist_init, monkeypatch
):
    gathered = torch.arange(16, dtype=torch.float32).reshape(4, 4) / 16
    monkeypatch.setattr(model_sp_adapter, "sp_all_gather", lambda _: gathered)

    monkeypatch.dict(MODEL_SP_ADAPTERS, {}, clear=True)

    @register_model_sp_adapter("TemplateForCausalLM")
    class Adapter(TemplateSPAdapter):
        pass

    model = _TemplateModel()
    SPRuntime(lambda: 4).register_model(model, "TemplateForCausalLM")

    assert not model.o_proj.reduce_results
    assert not model.down_proj.reduce_results

    # Sharded input (2 of 4 tokens) is gathered back to full tokens.
    positions = torch.arange(4)
    torch.testing.assert_close(model.self_attn(positions, _input()), gathered)


def test_template_adapter_reselection_skips_unselected_modules(dist_init):
    class Adapter(TemplateSPAdapter):
        projection_names = ("down_proj",)
        attention_names = ()

    model = _TemplateModel()
    Adapter().apply(model, SPRuntime(lambda: None))

    assert not model.down_proj.reduce_results
    assert model.o_proj.reduce_results

    # No attention hook: sharded input passes through untouched.
    positions = torch.arange(4)
    x = _input()
    torch.testing.assert_close(model.self_attn(positions, x), x)


class _ReentrantModule(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 4:
            return x + self(x[:2]).mean()
        return x + 1


@pytest.mark.parametrize("registration_method", ["register_module", "register_model"])
def test_custom_module_callbacks_use_reentrant_per_forward_contexts(
    dist_init, registration_method
):
    module = _ReentrantModule()
    contexts = []

    def pre_hook(module, context, args, kwargs):
        contexts.append(context)
        context.metadata["offset"] = 10 if args[0].shape[0] == 4 else 2

    def post_hook(module, context, output):
        contexts.append(context)
        return output + context.metadata["offset"]

    runtime = SPRuntime(lambda: None)
    getattr(runtime, registration_method)(
        module, pre_hook=pre_hook, post_hook=post_hook
    )
    x = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    inner = x[:2] + 3
    expected = x + inner.mean() + 10

    torch.testing.assert_close(module(x), expected)
    assert len(contexts) == 4
    assert len({id(context) for context in contexts}) == 2
    assert contexts[0] is contexts[-1]
    assert contexts[1] is contexts[2]


class _EmbedModel(nn.Module):
    use_sequence_parallel = True

    def __init__(self, with_aux: bool = False) -> None:
        super().__init__()
        self.with_aux = with_aux
        self.seen_inputs_embeds: torch.Tensor | None = None
        self.seen_intermediate: IntermediateTensors | None = None

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return torch.arange(16, dtype=torch.float32).reshape(4, 4) / 16 + (
            input_ids[:, None].float()
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ):
        assert input_ids is None or inputs_embeds is None
        if inputs_embeds is None:
            if intermediate_tensors is not None:
                inputs_embeds = intermediate_tensors["hidden_states"]
            else:
                inputs_embeds = self.embed_input_ids(input_ids)
        self.seen_inputs_embeds = inputs_embeds
        self.seen_intermediate = intermediate_tensors
        hidden_states = inputs_embeds + 1
        if self.with_aux:
            return hidden_states, [inputs_embeds * 3]
        return hidden_states


def _full_inputs_embeds() -> torch.Tensor:
    return (
        torch.arange(16, dtype=torch.float32).reshape(4, 4) / 16
        + torch.arange(4, dtype=torch.float32)[:, None]
    )


def _mock_sp_collectives(monkeypatch):
    # Half of a 4-token sequence on this rank, doubled back by the gather.
    monkeypatch.setattr(sp_model_hooks, "sp_shard", lambda x: x[:2])
    monkeypatch.setattr(sp_model_hooks, "sp_all_gather", lambda x: torch.cat((x, x)))


def _expected_restored(sharded: torch.Tensor) -> torch.Tensor:
    return torch.cat((sharded, sharded))


def _register_model_hook(model: nn.Module, hook: SPModelHook) -> None:
    SPRuntime(lambda: 4).register_model(model, pre_hook=hook.pre, post_hook=hook.post)


def test_standard_model_hook_shards_and_restores_model_io(dist_init, monkeypatch):
    _mock_sp_collectives(monkeypatch)
    model = _EmbedModel()
    _register_model_hook(model, StandardSPModelHook())

    full = _full_inputs_embeds()
    output = model(torch.arange(4), torch.arange(4))

    # Pre-hook embedded, sharded and injected the inputs; post-hook
    # gathered the sharded output back to the full 4 tokens.
    torch.testing.assert_close(model.seen_inputs_embeds, full[:2])
    torch.testing.assert_close(output, _expected_restored(full[:2] + 1))


def test_standard_model_hook_restores_aux_hidden_states(dist_init, monkeypatch):
    _mock_sp_collectives(monkeypatch)
    model = _EmbedModel(with_aux=True)
    _register_model_hook(model, StandardSPModelHook())

    full = _full_inputs_embeds()
    hidden_states, aux_hidden_states = model(torch.arange(4), torch.arange(4))

    # Aux states are packed into the same collective and restored
    # alongside the main hidden states.
    torch.testing.assert_close(hidden_states, _expected_restored(full[:2] + 1))
    assert len(aux_hidden_states) == 1
    torch.testing.assert_close(aux_hidden_states[0], _expected_restored(full[:2] * 3))


def test_pp_model_hook_reads_inputs_from_intermediate_tensors(dist_init, monkeypatch):
    _mock_sp_collectives(monkeypatch)
    hook = PPSPModelHook()
    hook.is_first_rank = lambda: False
    hook.is_last_rank = lambda: True
    model = _EmbedModel()
    _register_model_hook(model, hook)

    full = _full_inputs_embeds()
    output = model(
        None,
        torch.arange(4),
        intermediate_tensors=IntermediateTensors({"hidden_states": full}),
    )

    # Non-first rank takes the stage input from intermediate_tensors and
    # injects the sharded layout back into it.
    assert model.seen_intermediate is not None
    torch.testing.assert_close(model.seen_intermediate["hidden_states"], full[:2])
    torch.testing.assert_close(output, _expected_restored(full[:2] + 1))


def test_pp_model_hook_wraps_intermediate_output_for_next_stage(dist_init, monkeypatch):
    _mock_sp_collectives(monkeypatch)
    hook = PPSPModelHook()
    hook.is_first_rank = lambda: True
    hook.is_last_rank = lambda: False
    model = _EmbedModel()
    _register_model_hook(model, hook)

    full = _full_inputs_embeds()
    output = model(torch.arange(4), torch.arange(4))

    # Non-last rank still restores the full layout, then hands it to the
    # next stage wrapped in IntermediateTensors.
    assert isinstance(output, IntermediateTensors)
    torch.testing.assert_close(
        output["hidden_states"], _expected_restored(full[:2] + 1)
    )


def test_template_adapter_registers_default_model_hook(dist_init, monkeypatch):
    _mock_sp_collectives(monkeypatch)

    class Adapter(TemplateSPAdapter):
        projection_names = ()
        attention_names = ()

    model = _EmbedModel()
    Adapter().apply(model, SPRuntime(lambda: 4))

    full = _full_inputs_embeds()
    output = model(torch.arange(4), torch.arange(4))

    torch.testing.assert_close(model.seen_inputs_embeds, full[:2])
    torch.testing.assert_close(output, _expected_restored(full[:2] + 1))


def test_template_adapter_reselects_model_hook(dist_init, monkeypatch):
    def unexpected_collective(x):
        raise AssertionError("model_hook=None must not run SP collectives")

    monkeypatch.setattr(sp_model_hooks, "sp_shard", unexpected_collective)
    monkeypatch.setattr(sp_model_hooks, "sp_all_gather", unexpected_collective)

    class Adapter(TemplateSPAdapter):
        model_hook = None
        projection_names = ()
        attention_names = ()

    model = _EmbedModel()
    Adapter().apply(model, SPRuntime(lambda: 4))

    full = _full_inputs_embeds()
    output = model(torch.arange(4), torch.arange(4))

    # No model hook: the model embeds and runs on full tokens itself.
    torch.testing.assert_close(model.seen_inputs_embeds, full)
    torch.testing.assert_close(output, full + 1)
