# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Opt-in fused collective-linear (AGMM/MMRS) integration.

ColumnParallelLinear / RowParallelLinear keep their common execution entry:
`forward` dispatches through `try_fused_gemm_comm`, which returns the fused
result when the kernel bound at init accepts the forward, and falls back to
explicit communication + the ordinary QuantMethod GEMM otherwise.

The opt-in is the `fused_gemm_comms` flag the model sets:
- `fused_gemm_comms=False` (the default): the layer keeps its original
  behavior and adds no communication.
- `fused_gemm_comms=True`: the layer binds the kernel selected by
  AGMMFactory / MMRSFactory from the layer's quant method, dtype, weight
  layout and hardware; a model needing its own kernel registers it on the
  factory for its model type.
"""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm.model_executor.kernels.linear import agmm as agmm_module
from vllm.model_executor.kernels.linear import mmrs as mmrs_module
from vllm.model_executor.kernels.linear.agmm import (
    AGMMFactory,
    AGMMKernel,
    SymmMemAGMMKernel,
)
from vllm.model_executor.kernels.linear.mmrs import (
    GemmRsArMMRSKernel,
    MMRSFactory,
    MMRSKernel,
)
from vllm.model_executor.layers import linear as linear_module
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)


def _column_layer(*, factory: bool = True) -> ColumnParallelLinear:
    layer = object.__new__(ColumnParallelLinear)
    nn.Module.__init__(layer)
    layer.fused_gemm_comms = factory
    layer._agmm_kernel = None
    layer.bias = None
    layer.gather_output = False
    layer.quant_method = Mock()
    layer.return_bias = False
    layer.skip_bias_add = False
    layer.tp_size = 2
    return layer


def _row_layer(*, factory: bool = True) -> RowParallelLinear:
    layer = object.__new__(RowParallelLinear)
    nn.Module.__init__(layer)
    layer.fused_gemm_comms = factory
    layer._mmrs_kernel = None
    layer.bias = None
    layer.input_is_parallel = True
    layer.quant_method = Mock()
    layer.reduce_results = False
    layer.return_bias = False
    layer.skip_bias_add = False
    layer.tp_rank = 0
    layer.tp_size = 2
    return layer


# ---------------------------------------------------------------------------
# Enabling semantics
# ---------------------------------------------------------------------------


def test_column_without_factory_adds_no_communication(monkeypatch):
    """No factory: the layer keeps its original behavior."""
    all_gather = Mock(side_effect=AssertionError("unexpected all-gather"))
    monkeypatch.setattr(linear_module, "_sequence_parallel_all_gather", all_gather)
    layer = _column_layer(factory=False)
    x = torch.arange(4, dtype=torch.float32).view(2, 2)
    layer.quant_method.apply.return_value = x[:, :1]

    output = layer(x)

    all_gather.assert_not_called()
    layer.quant_method.apply.assert_called_once_with(layer, x, bias=None)
    torch.testing.assert_close(output, layer.quant_method.apply.return_value)


def test_row_without_factory_adds_no_communication(monkeypatch):
    all_reduce = Mock(side_effect=AssertionError("unexpected all-reduce"))
    reduce_scatter = Mock(side_effect=AssertionError("unexpected reduce-scatter"))
    monkeypatch.setattr(linear_module, "tensor_model_parallel_all_reduce", all_reduce)
    monkeypatch.setattr(
        linear_module, "_sequence_parallel_reduce_scatter", reduce_scatter
    )
    layer = _row_layer(factory=False)
    x = torch.arange(4, dtype=torch.float32).view(4, 1)
    layer.quant_method.apply.return_value = x

    output = layer(x)

    all_reduce.assert_not_called()
    reduce_scatter.assert_not_called()
    torch.testing.assert_close(output, x)


def test_column_optin_without_kernel_falls_back(monkeypatch):
    """The layer opted in (it owns the boundary) but no kernel could be
    created: the fallback still gathers explicitly."""
    local_input = torch.arange(4, dtype=torch.float32).view(2, 2)
    gathered_input = torch.cat([local_input, local_input + 4])
    output_parallel = gathered_input[:, :1]
    all_gather = Mock(return_value=gathered_input)
    monkeypatch.setattr(linear_module, "_sequence_parallel_all_gather", all_gather)
    layer = _column_layer(factory=True)
    layer.quant_method.apply.return_value = output_parallel

    output = layer(local_input)

    all_gather.assert_called_once_with(local_input)
    layer.quant_method.apply.assert_called_once_with(layer, gathered_input, bias=None)
    torch.testing.assert_close(output, output_parallel)


def test_column_bound_kernel_is_used(monkeypatch):
    """A bound kernel is used directly; kernel selection does not run
    again at forward time."""
    local_input = torch.arange(8, dtype=torch.float32).view(4, 2)
    fused_output = torch.arange(8, dtype=torch.float32).view(8, 1)
    kernel = Mock()
    kernel.should_run.return_value = True
    kernel.return_value = fused_output
    selection = Mock(side_effect=AssertionError("selection must not run again"))
    monkeypatch.setattr(AGMMFactory, "create", selection)
    layer = _column_layer(factory=False)
    layer._agmm_kernel = kernel

    output = layer(local_input)

    kernel.assert_called_once_with(local_input, layer)
    torch.testing.assert_close(output, fused_output)


def test_row_bound_kernel_is_used(monkeypatch):
    input_parallel = torch.arange(4, dtype=torch.float32).view(4, 1)
    fused_shard = torch.arange(4, dtype=torch.float32).view(2, 2)
    kernel = Mock()
    kernel.should_run.return_value = True
    kernel.return_value = fused_shard
    selection = Mock(side_effect=AssertionError("selection must not run again"))
    monkeypatch.setattr(MMRSFactory, "create", selection)
    layer = _row_layer(factory=False)
    layer._mmrs_kernel = kernel

    output = layer(input_parallel)

    kernel.assert_called_once_with(input_parallel, layer)
    torch.testing.assert_close(output, fused_shard)


# ---------------------------------------------------------------------------
# ColumnParallelLinear dispatch
# ---------------------------------------------------------------------------


def test_column_agmm_fused_path(monkeypatch):
    """The fused AGMM kernel owns the all-gather and the GEMM."""
    local_input = torch.arange(8, dtype=torch.float32).view(4, 2)
    fused_output = torch.arange(8, dtype=torch.float32).view(8, 1)
    kernel = Mock()
    kernel.should_run.return_value = True
    kernel.return_value = fused_output
    all_gather = Mock(side_effect=AssertionError("unexpected all-gather"))
    monkeypatch.setattr(linear_module, "_sequence_parallel_all_gather", all_gather)
    layer = _column_layer()
    layer._agmm_kernel = kernel

    output = layer(local_input)

    kernel.should_run.assert_called_once()
    kernel.assert_called_once_with(local_input, layer)
    # The GEMM must not run a second time through the QuantMethod.
    layer.quant_method.apply.assert_not_called()
    all_gather.assert_not_called()
    torch.testing.assert_close(output, fused_output)


def test_column_agmm_fused_adds_bias():
    local_input = torch.arange(8, dtype=torch.float32).view(4, 2)
    fused_output = torch.arange(8, dtype=torch.float32).view(8, 1)
    kernel = Mock()
    kernel.should_run.return_value = True
    kernel.return_value = fused_output
    layer = _column_layer()
    layer._agmm_kernel = kernel
    layer.bias = nn.Parameter(torch.ones(1))

    output = layer(local_input)

    torch.testing.assert_close(output, fused_output + 1)


def test_column_agmm_fused_skip_bias_add_returns_bias():
    local_input = torch.arange(8, dtype=torch.float32).view(4, 2)
    fused_output = torch.arange(8, dtype=torch.float32).view(8, 1)
    kernel = Mock()
    kernel.should_run.return_value = True
    kernel.return_value = fused_output
    layer = _column_layer()
    layer._agmm_kernel = kernel
    layer.skip_bias_add = True
    layer.return_bias = True
    layer.bias = nn.Parameter(torch.ones(1))

    output, output_bias = layer(local_input)

    torch.testing.assert_close(output, fused_output)
    assert output_bias is layer.bias


def test_column_agmm_declined_falls_back(monkeypatch):
    local_input = torch.arange(4, dtype=torch.float32).view(2, 2)
    gathered_input = torch.cat([local_input, local_input + 4])
    output_parallel = gathered_input[:, :1]
    kernel = Mock()
    kernel.should_run.return_value = False
    all_gather = Mock(return_value=gathered_input)
    monkeypatch.setattr(linear_module, "_sequence_parallel_all_gather", all_gather)
    layer = _column_layer()
    layer._agmm_kernel = kernel
    layer.quant_method.apply.return_value = output_parallel

    output = layer(local_input)

    kernel.assert_not_called()
    all_gather.assert_called_once_with(local_input)
    layer.quant_method.apply.assert_called_once_with(layer, gathered_input, bias=None)
    torch.testing.assert_close(output, output_parallel)


def test_column_common_entry_returns_none_without_kernel():
    """try_fused_gemm_comm is the common execution entry; without a bound
    kernel it returns None and forward runs the fallback."""
    layer = _column_layer()
    layer._agmm_kernel = None

    assert layer.try_fused_gemm_comm(torch.zeros(4, 2), None) is None


def test_column_bound_kernel_never_fuses_when_toggled_off():
    """fused_gemm_comms=False at forward time disables the bound kernel."""
    kernel = Mock()
    kernel.should_run.return_value = True
    layer = _column_layer()
    layer._agmm_kernel = kernel
    layer.fused_gemm_comms = False

    assert layer.try_fused_gemm_comm(torch.zeros(4, 2), None) is None
    kernel.should_run.assert_not_called()


def test_column_subclasses_share_the_common_entry():
    """Merged/QKV subclasses do not override forward, so they go through the
    same fused execution entry."""
    assert MergedColumnParallelLinear.forward is ColumnParallelLinear.forward
    assert QKVParallelLinear.forward is ColumnParallelLinear.forward


def test_column_prepare_input_skips_full_and_padded_width(monkeypatch):
    """A full-width input (num_tokens, or num_tokens padded to a TP multiple)
    is already gathered and must not be gathered again."""
    all_gather = Mock(side_effect=AssertionError("unexpected all-gather"))
    monkeypatch.setattr(linear_module, "_sequence_parallel_all_gather", all_gather)
    layer = _column_layer()
    num_tokens = 17  # not a multiple of tp_size=2
    ctx = SimpleNamespace(batch_descriptor=SimpleNamespace(num_tokens=num_tokens))
    monkeypatch.setattr(linear_module, "_current_forward_context", lambda: ctx)
    full = torch.zeros(num_tokens, 4)
    padded = torch.zeros(num_tokens + (-num_tokens) % layer.tp_size, 4)

    assert layer.prepare_input(full) is full
    assert layer.prepare_input(padded) is padded
    all_gather.assert_not_called()


def test_column_prepare_input_gathers_shard(monkeypatch):
    local_input = torch.arange(4, dtype=torch.float32).view(2, 2)
    gathered_input = torch.arange(8, dtype=torch.float32).view(4, 2)
    all_gather = Mock(return_value=gathered_input)
    monkeypatch.setattr(linear_module, "_sequence_parallel_all_gather", all_gather)
    layer = _column_layer()
    num_tokens = 4
    ctx = SimpleNamespace(batch_descriptor=SimpleNamespace(num_tokens=num_tokens))
    monkeypatch.setattr(linear_module, "_current_forward_context", lambda: ctx)

    output = layer.prepare_input(local_input)

    all_gather.assert_called_once_with(local_input)
    assert output is gathered_input


def test_column_prepare_input_without_factory_is_noop(monkeypatch):
    all_gather = Mock(side_effect=AssertionError("unexpected all-gather"))
    monkeypatch.setattr(linear_module, "_sequence_parallel_all_gather", all_gather)
    layer = _column_layer(factory=False)
    x = torch.zeros(2, 4)

    assert layer.prepare_input(x) is x
    all_gather.assert_not_called()


# ---------------------------------------------------------------------------
# RowParallelLinear dispatch
# ---------------------------------------------------------------------------


def test_row_mmrs_fused_path(monkeypatch):
    """The fused MMRS kernel owns the GEMM and the reduce-scatter."""
    input_parallel = torch.arange(4, dtype=torch.float32).view(4, 1)
    fused_shard = torch.arange(4, dtype=torch.float32).view(2, 2)
    kernel = Mock()
    kernel.should_run.return_value = True
    kernel.return_value = fused_shard
    reduce_scatter = Mock(side_effect=AssertionError("unexpected reduce-scatter"))
    all_reduce = Mock(side_effect=AssertionError("unexpected all-reduce"))
    monkeypatch.setattr(
        linear_module, "_sequence_parallel_reduce_scatter", reduce_scatter
    )
    monkeypatch.setattr(linear_module, "tensor_model_parallel_all_reduce", all_reduce)
    layer = _row_layer()
    layer._mmrs_kernel = kernel

    output = layer(input_parallel)

    kernel.should_run.assert_called_once()
    kernel.assert_called_once_with(input_parallel, layer)
    layer.quant_method.apply.assert_not_called()
    reduce_scatter.assert_not_called()
    all_reduce.assert_not_called()
    torch.testing.assert_close(output, fused_shard)


def test_row_mmrs_declined_falls_back_to_reduce_scatter(monkeypatch):
    """A declined MMRS kernel falls back to GEMM + reduce-scatter, never to
    the all-reduce path."""
    input_parallel = torch.arange(4, dtype=torch.float32).view(4, 1)
    output_parallel = torch.cat([input_parallel, input_parallel], dim=1)
    local_output = output_parallel[:2]
    kernel = Mock()
    kernel.should_run.return_value = False
    reduce_scatter = Mock(return_value=local_output)
    all_reduce = Mock(side_effect=AssertionError("unexpected all-reduce"))
    monkeypatch.setattr(
        linear_module, "_sequence_parallel_reduce_scatter", reduce_scatter
    )
    monkeypatch.setattr(linear_module, "tensor_model_parallel_all_reduce", all_reduce)
    layer = _row_layer()
    layer._mmrs_kernel = kernel
    layer.quant_method.apply.return_value = output_parallel

    output = layer(input_parallel)

    kernel.assert_not_called()
    layer.quant_method.apply.assert_called_once_with(layer, input_parallel, bias=None)
    reduce_scatter.assert_called_once_with(output_parallel)
    all_reduce.assert_not_called()
    torch.testing.assert_close(output, local_output)


def test_row_common_entry_returns_none_without_kernel():
    layer = _row_layer()
    layer._mmrs_kernel = None

    assert layer.try_fused_gemm_comm(torch.zeros(4, 1), None) is None


def test_row_bound_kernel_never_fuses_in_all_reduce_mode():
    """reduce_results=True is the runtime off-switch for the bound kernel."""
    kernel = Mock()
    kernel.should_run.return_value = True
    layer = _row_layer()
    layer._mmrs_kernel = kernel
    layer.reduce_results = True

    assert layer.try_fused_gemm_comm(torch.zeros(4, 1), None) is None
    kernel.should_run.assert_not_called()


def test_row_bound_kernel_never_fuses_when_toggled_off():
    """fused_gemm_comms=False at forward time disables the bound kernel."""
    kernel = Mock()
    kernel.should_run.return_value = True
    layer = _row_layer()
    layer._mmrs_kernel = kernel
    layer.fused_gemm_comms = False

    assert layer.try_fused_gemm_comm(torch.zeros(4, 1), None) is None
    kernel.should_run.assert_not_called()


def test_row_reduce_results_keeps_all_reduce(monkeypatch):
    """reduce_results=True always all-reduces, even when opted in."""
    output_parallel = torch.arange(4, dtype=torch.float32).view(2, 2)
    reduced = output_parallel + 1
    all_reduce = Mock(return_value=reduced)
    reduce_scatter = Mock(side_effect=AssertionError("unexpected reduce-scatter"))
    monkeypatch.setattr(linear_module, "tensor_model_parallel_all_reduce", all_reduce)
    monkeypatch.setattr(
        linear_module, "_sequence_parallel_reduce_scatter", reduce_scatter
    )
    layer = _row_layer()
    layer.reduce_results = True
    layer.quant_method.apply.return_value = output_parallel

    output = layer(torch.arange(2, dtype=torch.float32).view(2, 1))

    all_reduce.assert_called_once_with(output_parallel)
    reduce_scatter.assert_not_called()
    torch.testing.assert_close(output, reduced)


def test_row_reduce_output_without_factory_is_partial():
    layer = _row_layer(factory=False)
    output_parallel = torch.arange(4, dtype=torch.float32).view(2, 2)

    assert layer.reduce_output(output_parallel) is output_parallel


# ---------------------------------------------------------------------------
# Factory kernel selection
# ---------------------------------------------------------------------------


@pytest.fixture
def clean_factory_registrations():
    factories = (AGMMFactory, MMRSFactory)
    saved = [(list(f._registrations), f._defaults_registered) for f in factories]
    for factory in factories:
        factory._registrations = []
        # Keep the built-in backends out of these unit tests.
        factory._defaults_registered = True
    try:
        yield
    finally:
        for factory, (registrations, flag) in zip(factories, saved):
            factory._registrations = registrations
            factory._defaults_registered = flag


def _agmm_kernel_cls(*, can_implement: bool = True, initialize: bool = True):
    class _Stub(AGMMKernel):
        @classmethod
        def can_implement(cls, layer, vllm_config):
            return can_implement

        def initialize(self, layer, vllm_config):
            return initialize

        def should_run(self, x, forward_context):
            return True

        def __call__(self, x, layer):
            raise AssertionError("selection tests must not execute kernels")

    return _Stub


def _mmrs_kernel_cls(*, can_implement: bool = True, initialize: bool = True):
    class _Stub(MMRSKernel):
        @classmethod
        def can_implement(cls, layer, vllm_config):
            return can_implement

        def initialize(self, layer, vllm_config):
            return initialize

        def should_run(self, x, forward_context):
            return True

        def __call__(self, x, layer):
            raise AssertionError("selection tests must not execute kernels")

    return _Stub


def _vllm_config(model_type: str = "test_model"):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type=model_type),
        )
    )


def test_factory_selects_highest_priority(clean_factory_registrations):
    low = _agmm_kernel_cls()
    high = _agmm_kernel_cls()
    AGMMFactory.register(low, priority=0)
    AGMMFactory.register(high, priority=10)

    kernel = AGMMFactory.create(Mock(), _vllm_config())

    assert isinstance(kernel, high)


def test_factory_skips_kernels_that_cannot_implement(
    clean_factory_registrations,
):
    incapable = _agmm_kernel_cls(can_implement=False)
    capable = _agmm_kernel_cls()
    AGMMFactory.register(incapable, priority=10)
    AGMMFactory.register(capable, priority=0)

    kernel = AGMMFactory.create(Mock(), _vllm_config())

    assert isinstance(kernel, capable)


def test_factory_falls_back_when_initialize_fails(clean_factory_registrations):
    failing = _mmrs_kernel_cls(initialize=False)
    working = _mmrs_kernel_cls()
    MMRSFactory.register(failing, priority=10)
    MMRSFactory.register(working, priority=0)

    kernel = MMRSFactory.create(Mock(), _vllm_config())

    assert isinstance(kernel, working)


def test_factory_model_specific_kernel_beats_generic(clean_factory_registrations):
    generic = _mmrs_kernel_cls()
    model_specific = _mmrs_kernel_cls()
    MMRSFactory.register(generic, priority=0)
    MMRSFactory.register(model_specific, priority=0, model_types={"test_model"})

    kernel = MMRSFactory.create(Mock(), _vllm_config(model_type="test_model"))
    other = MMRSFactory.create(Mock(), _vllm_config(model_type="other_model"))

    assert isinstance(kernel, model_specific)
    assert isinstance(other, generic)


def test_factory_returns_none_without_candidates(clean_factory_registrations):
    assert MMRSFactory.create(Mock(), _vllm_config()) is None


# ---------------------------------------------------------------------------
# SymmMemAGMMKernel (generic torch symmetric-memory backend)
# ---------------------------------------------------------------------------


def _symm_mem_agmm() -> SymmMemAGMMKernel:
    return object.__new__(SymmMemAGMMKernel)


def _patch_cuda_platform(monkeypatch):
    monkeypatch.setattr(
        agmm_module, "current_platform", SimpleNamespace(is_cuda=lambda: True)
    )


def test_symm_mem_agmm_can_implement_requires_unquantized_bf16(monkeypatch):
    _patch_cuda_platform(monkeypatch)
    monkeypatch.setattr(agmm_module, "has_fused_all_gather_matmul", lambda: True)
    weight = torch.empty(4, 4, dtype=torch.bfloat16)
    unquantized = SimpleNamespace(quant_method=UnquantizedLinearMethod(), weight=weight)
    quantized = SimpleNamespace(quant_method=Mock(), weight=weight)
    non_bf16 = SimpleNamespace(
        quant_method=UnquantizedLinearMethod(),
        weight=torch.empty(4, 4, dtype=torch.float16),
    )

    assert SymmMemAGMMKernel.can_implement(unquantized, _vllm_config())
    assert not SymmMemAGMMKernel.can_implement(quantized, _vllm_config())
    assert not SymmMemAGMMKernel.can_implement(non_bf16, _vllm_config())


def test_symm_mem_agmm_can_implement_requires_symm_mem_op(monkeypatch):
    _patch_cuda_platform(monkeypatch)
    monkeypatch.setattr(agmm_module, "has_fused_all_gather_matmul", lambda: False)
    layer = SimpleNamespace(
        quant_method=UnquantizedLinearMethod(),
        weight=torch.empty(4, 4, dtype=torch.bfloat16),
    )

    assert not SymmMemAGMMKernel.can_implement(layer, _vllm_config())


def test_symm_mem_agmm_can_implement_requires_cuda(monkeypatch):
    monkeypatch.setattr(
        agmm_module, "current_platform", SimpleNamespace(is_cuda=lambda: False)
    )
    monkeypatch.setattr(agmm_module, "has_fused_all_gather_matmul", lambda: True)
    layer = SimpleNamespace(
        quant_method=UnquantizedLinearMethod(),
        weight=torch.empty(4, 4, dtype=torch.bfloat16),
    )

    assert not SymmMemAGMMKernel.can_implement(layer, _vllm_config())


def test_ctor_bypass_keeps_unfused_defaults():
    """Downstream layers that bypass __init__ (platform plugins with custom
    ctors) read the class-level defaults: no kernel, no fused path."""
    row = object.__new__(RowParallelLinear)
    assert row.fused_gemm_comms is False
    assert row._mmrs_kernel is None
    assert row.try_fused_gemm_comm(torch.zeros(4, 1), None) is None

    column = object.__new__(ColumnParallelLinear)
    assert column.fused_gemm_comms is False
    assert column._agmm_kernel is None
    assert column.try_fused_gemm_comm(torch.zeros(4, 2), None) is None


def test_symm_mem_agmm_should_run_token_threshold(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    kernel = _symm_mem_agmm()
    small = torch.zeros(
        agmm_module.FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK - 1,
        4,
        dtype=torch.bfloat16,
    )
    large = torch.zeros(
        agmm_module.FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK, 4, dtype=torch.bfloat16
    )

    assert not kernel.should_run(small, None)
    assert kernel.should_run(large, None)


def test_symm_mem_agmm_windowed_subclass(monkeypatch):
    """A model may bake its own per-rank token window into a subclass,
    mirroring the MMRS windowed subclasses."""

    class WindowedAGMM(SymmMemAGMMKernel):
        def __init__(self):
            super().__init__(min_tokens=64, max_tokens=128)

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    kernel = WindowedAGMM()
    below = torch.zeros(63, 4, dtype=torch.bfloat16)
    inside_low = torch.zeros(64, 4, dtype=torch.bfloat16)
    inside_high = torch.zeros(128, 4, dtype=torch.bfloat16)
    above = torch.zeros(129, 4, dtype=torch.bfloat16)

    assert not kernel.should_run(below, None)
    assert kernel.should_run(inside_low, None)
    assert kernel.should_run(inside_high, None)
    assert not kernel.should_run(above, None)


def test_symm_mem_agmm_should_run_skips_graph_capture(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    kernel = _symm_mem_agmm()
    x = torch.zeros(
        agmm_module.FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK, 4, dtype=torch.bfloat16
    )

    assert not kernel.should_run(x, None)


def test_symm_mem_agmm_should_run_skips_already_gathered_input(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    kernel = _symm_mem_agmm()
    # Full-width input has num_tokens rows; the shard has half. Both clear
    # the token threshold so only the already-gathered check differs.
    num_tokens = 2 * agmm_module.FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK
    forward_context = SimpleNamespace(
        batch_descriptor=SimpleNamespace(num_tokens=num_tokens)
    )
    gathered = torch.zeros(num_tokens, 4, dtype=torch.bfloat16)
    sharded = torch.zeros(num_tokens // 2, 4, dtype=torch.bfloat16)

    assert not kernel.should_run(gathered, forward_context)
    assert kernel.should_run(sharded, forward_context)


def test_symm_mem_agmm_should_run_skips_padded_full_width(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    kernel = _symm_mem_agmm()
    # num_tokens is not a multiple of tp_size=2; the gathered batch is padded
    # up to a TP multiple, and that padded width is also "already gathered".
    num_tokens = 2 * agmm_module.FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK + 1
    forward_context = SimpleNamespace(
        batch_descriptor=SimpleNamespace(num_tokens=num_tokens)
    )
    padded_full = torch.zeros(num_tokens + 1, 4, dtype=torch.bfloat16)

    assert not kernel.should_run(padded_full, forward_context)


def test_symm_mem_agmm_should_run_rejects_non_2d_and_non_bf16(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    kernel = _symm_mem_agmm()
    num_tokens = agmm_module.FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK

    assert not kernel.should_run(torch.zeros(num_tokens, 2, 2), None)
    assert not kernel.should_run(torch.zeros(num_tokens, 4, dtype=torch.float16), None)


def test_symm_mem_agmm_call_invokes_fused_op(monkeypatch):
    fused_result = torch.zeros(8, 4, dtype=torch.bfloat16)
    sp_all_gather_matmul = Mock(return_value=fused_result)
    monkeypatch.setattr(agmm_module, "sp_all_gather_matmul", sp_all_gather_matmul)
    kernel = _symm_mem_agmm()
    layer = SimpleNamespace(weight=torch.empty(4, 4, dtype=torch.bfloat16))
    x = torch.zeros(4, 4, dtype=torch.bfloat16)

    output = kernel(x, layer)

    sp_all_gather_matmul.assert_called_once_with(x, layer.weight)
    assert output is fused_result


# ---------------------------------------------------------------------------
# GemmRsArMMRSKernel (SM100 cute-dsl adapter)
# ---------------------------------------------------------------------------


def _mmrs_vllm_config(
    tp_size: int = 4,
    dtype: torch.dtype = torch.bfloat16,
    use_ubatching: bool = False,
):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            use_ubatching=use_ubatching,
        ),
        model_config=SimpleNamespace(dtype=dtype),
        lora_config=None,
    )


def _patch_sm100_platform(monkeypatch):
    monkeypatch.setattr(mmrs_module.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        mmrs_module.current_platform,
        "is_device_capability_family",
        lambda family: family == 100,
    )
    monkeypatch.setattr(mmrs_module.envs, "VLLM_ENABLE_GEMM_RS", True)


def test_gemm_rs_ar_mmrs_can_implement_static_gates(monkeypatch):
    _patch_sm100_platform(monkeypatch)
    layer = SimpleNamespace(output_size=256)

    assert GemmRsArMMRSKernel.can_implement(layer, _mmrs_vllm_config())
    # Wrong dtype, TP size, output width and ubatching all gate statically.
    assert not GemmRsArMMRSKernel.can_implement(
        layer, _mmrs_vllm_config(dtype=torch.float16)
    )
    assert not GemmRsArMMRSKernel.can_implement(layer, _mmrs_vllm_config(tp_size=3))
    assert not GemmRsArMMRSKernel.can_implement(
        layer, _mmrs_vllm_config(use_ubatching=True)
    )
    assert not GemmRsArMMRSKernel.can_implement(
        SimpleNamespace(output_size=100), _mmrs_vllm_config()
    )


def test_gemm_rs_ar_mmrs_can_implement_requires_opt_in(monkeypatch):
    _patch_sm100_platform(monkeypatch)
    layer = SimpleNamespace(output_size=256)
    monkeypatch.setattr(mmrs_module.envs, "VLLM_ENABLE_GEMM_RS", False)

    assert not GemmRsArMMRSKernel.can_implement(layer, _mmrs_vllm_config())


def test_gemm_rs_ar_mmrs_can_implement_rejects_lora(monkeypatch):
    _patch_sm100_platform(monkeypatch)
    layer = SimpleNamespace(output_size=256)
    vllm_config = _mmrs_vllm_config()
    vllm_config.lora_config = Mock()

    assert not GemmRsArMMRSKernel.can_implement(layer, vllm_config)


def test_gemm_rs_ar_mmrs_can_implement_requires_sm100_cuda(monkeypatch):
    monkeypatch.setattr(mmrs_module.current_platform, "is_cuda", lambda: False)
    layer = SimpleNamespace(output_size=256)

    assert not GemmRsArMMRSKernel.can_implement(layer, _mmrs_vllm_config())


def _fake_gemm_rs_ar_module(
    monkeypatch, *, existing=None, maybe_init: bool = True, can_run: bool = True
):
    gemm_rs_ar = Mock()
    gemm_rs_ar.can_run.return_value = can_run
    fake_module = SimpleNamespace(
        current_gemm_rs_ar=Mock(return_value=existing),
        maybe_init_gemm_rs_ar=Mock(return_value=maybe_init),
        get_gemm_rs_ar=Mock(return_value=gemm_rs_ar),
        warmup_gemm_rs_ar=Mock(),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar",
        fake_module,
    )
    return fake_module, gemm_rs_ar


def test_gemm_rs_ar_mmrs_initialize_sets_up_workspace(monkeypatch):
    fake_module, gemm_rs_ar = _fake_gemm_rs_ar_module(monkeypatch)
    vllm_config = _mmrs_vllm_config()
    layer = SimpleNamespace(output_size=256)
    kernel = GemmRsArMMRSKernel()

    assert kernel.initialize(layer, vllm_config)
    # The shared workspace is initialized in reduce-scatter mode for the
    # layer's output width.
    fake_module.maybe_init_gemm_rs_ar.assert_called_once_with(
        vllm_config, N=256, all_reduce=False
    )
    gemm_rs_ar.can_run.assert_called_once_with(layer)


def test_gemm_rs_ar_mmrs_initialize_rejects_incompatible_layer(monkeypatch):
    fake_module, gemm_rs_ar = _fake_gemm_rs_ar_module(monkeypatch, can_run=False)
    layer = SimpleNamespace(output_size=256)

    assert not GemmRsArMMRSKernel().initialize(layer, _mmrs_vllm_config())
    gemm_rs_ar.warn_incompatible_projection.assert_called_once_with()
    fake_module.maybe_init_gemm_rs_ar.assert_called_once()


def test_gemm_rs_ar_mmrs_initialize_respects_singleton_binding(monkeypatch):
    # A singleton already bound to all-reduce mode or another output width
    # cannot serve this layer, and must not be reinitialized.
    for existing in (
        SimpleNamespace(all_reduce=True, N=256),
        SimpleNamespace(all_reduce=False, N=512),
    ):
        fake_module, _ = _fake_gemm_rs_ar_module(monkeypatch, existing=existing)
        layer = SimpleNamespace(output_size=256)

        assert not GemmRsArMMRSKernel().initialize(layer, _mmrs_vllm_config())
        fake_module.maybe_init_gemm_rs_ar.assert_not_called()


def test_gemm_rs_ar_mmrs_initialize_propagates_rendezvous_failure(monkeypatch):
    fake_module, _ = _fake_gemm_rs_ar_module(monkeypatch, maybe_init=False)

    assert not GemmRsArMMRSKernel().initialize(
        SimpleNamespace(output_size=256), _mmrs_vllm_config()
    )
    fake_module.get_gemm_rs_ar.assert_not_called()


def test_gemm_rs_ar_mmrs_warmup_delegates(monkeypatch):
    fake_module, _ = _fake_gemm_rs_ar_module(monkeypatch)

    GemmRsArMMRSKernel().warmup()

    fake_module.warmup_gemm_rs_ar.assert_called_once_with()


def test_gemm_rs_ar_mmrs_should_run_delegates_token_threshold():
    kernel = object.__new__(GemmRsArMMRSKernel)
    kernel.min_tokens = None
    kernel.max_tokens = None
    kernel._gemm_rs_ar = Mock()
    kernel._gemm_rs_ar.should_run.side_effect = lambda x: x.shape[0] >= 128

    assert kernel.should_run(torch.zeros(128, 4), None)
    assert not kernel.should_run(torch.zeros(8, 4), None)
    # Only 2D inputs are supported.
    assert not kernel.should_run(torch.zeros(128, 2, 2), None)


def test_gemm_rs_ar_mmrs_should_run_token_window():
    kernel = GemmRsArMMRSKernel(min_tokens=1024, max_tokens=8192)
    kernel._gemm_rs_ar = Mock()
    kernel._gemm_rs_ar.should_run.side_effect = lambda x: x.shape[0] >= 128

    assert not kernel.should_run(torch.zeros(512, 4), None)
    assert kernel.should_run(torch.zeros(1024, 4), None)
    assert not kernel.should_run(torch.zeros(16384, 4), None)


class _WindowedGemmRsArKernel(GemmRsArMMRSKernel):
    """GemmRsAr subclass with a token window and a scheduler gate, the way a
    model like MiniMax-M3 registers its measured dispatch threshold."""

    def __init__(self) -> None:
        super().__init__(min_tokens=1024)

    @classmethod
    def can_implement(cls, layer, vllm_config):
        return super().can_implement(layer, vllm_config) and (
            vllm_config.scheduler_config.max_num_batched_tokens >= 1024
        )


def test_mmrs_factory_selects_windowed_subclass(monkeypatch, clean_factory_registrations):
    _patch_sm100_platform(monkeypatch)
    fake_module, _ = _fake_gemm_rs_ar_module(monkeypatch)
    MMRSFactory.register(_WindowedGemmRsArKernel, model_types={"test_model"})
    layer = SimpleNamespace(output_size=256)
    vllm_config = _mmrs_vllm_config()
    vllm_config.model_config.hf_text_config = SimpleNamespace(
        model_type="test_model"
    )
    vllm_config.scheduler_config = SimpleNamespace(max_num_batched_tokens=4096)

    kernel = MMRSFactory.create(layer, vllm_config)
    assert isinstance(kernel, _WindowedGemmRsArKernel)
    assert kernel.min_tokens == 1024
    fake_module.maybe_init_gemm_rs_ar.assert_called_once_with(
        vllm_config, N=256, all_reduce=False
    )

    # Below the window the kernel declines statically; no workspace init.
    fake_module.maybe_init_gemm_rs_ar.reset_mock()
    vllm_config.scheduler_config.max_num_batched_tokens = 512
    assert MMRSFactory.create(layer, vllm_config) is None
    fake_module.maybe_init_gemm_rs_ar.assert_not_called()


def test_gemm_rs_ar_mmrs_call_delegates_to_apply():
    kernel = object.__new__(GemmRsArMMRSKernel)
    kernel._gemm_rs_ar = Mock()
    shard = torch.zeros(2, 4)
    kernel._gemm_rs_ar.apply.return_value = shard
    layer = SimpleNamespace(output_size=4)
    x = torch.zeros(4, 4)

    assert kernel(x, layer) is shard
    kernel._gemm_rs_ar.apply.assert_called_once_with(x, layer)
