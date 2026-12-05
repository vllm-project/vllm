# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm.distributed import communication_op
from vllm.lora.layers.column_parallel_linear import ColumnParallelLinearWithLoRA
from vllm.lora.layers.row_parallel_linear import RowParallelLinearWithLoRA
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
from vllm.model_executor.kernels.linear.registry import LinearKernelRegistry
from vllm.model_executor.layers import linear as linear_module
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.models import utils as model_utils


def _column_layer() -> ColumnParallelLinear:
    layer = object.__new__(ColumnParallelLinear)
    nn.Module.__init__(layer)
    layer._agmm_kernel = None
    layer.bias = None
    layer.gather_output = False
    layer.quant_method = Mock()
    layer.return_bias = False
    layer.sequence_parallel = True
    layer.skip_bias_add = False
    layer.tp_size = 2
    return layer


def _row_layer() -> RowParallelLinear:
    layer = object.__new__(RowParallelLinear)
    nn.Module.__init__(layer)
    layer._mmrs_kernel = None
    layer.bias = None
    layer.input_is_parallel = True
    layer.quant_method = Mock()
    layer.reduce_results = False
    layer.return_bias = False
    layer.sequence_parallel = True
    layer.skip_bias_add = False
    layer.tp_rank = 0
    layer.tp_size = 2
    return layer


def test_column_parallel_linear_gathers_sequence_shards(monkeypatch):
    local_input = torch.arange(4, dtype=torch.float32).view(2, 2)
    gathered_input = torch.cat([local_input, local_input + 4])
    output_parallel = gathered_input[:, :1]
    all_gather = Mock(return_value=gathered_input)
    monkeypatch.setattr(linear_module, "sequence_parallel_all_gather", all_gather)
    monkeypatch.setattr(linear_module, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        linear_module,
        "get_forward_context",
        lambda: SimpleNamespace(batch_descriptor=SimpleNamespace(num_tokens=4)),
    )
    layer = _column_layer()
    layer.quant_method.apply.return_value = output_parallel

    output = layer(local_input)

    all_gather.assert_called_once_with(local_input)
    layer.quant_method.apply.assert_called_once_with(layer, gathered_input, None)
    torch.testing.assert_close(output, output_parallel)


def test_column_parallel_linear_skips_gather_for_replicated_input(monkeypatch):
    replicated_input = torch.arange(8, dtype=torch.float32).view(4, 2)
    output_parallel = replicated_input[:, :1]
    all_gather = Mock(side_effect=AssertionError("unexpected all-gather"))
    monkeypatch.setattr(linear_module, "sequence_parallel_all_gather", all_gather)
    monkeypatch.setattr(linear_module, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        linear_module,
        "get_forward_context",
        lambda: SimpleNamespace(batch_descriptor=SimpleNamespace(num_tokens=4)),
    )
    layer = _column_layer()
    layer.quant_method.apply.return_value = output_parallel

    output = layer(replicated_input)

    all_gather.assert_not_called()
    layer.quant_method.apply.assert_called_once_with(layer, replicated_input, None)
    torch.testing.assert_close(output, output_parallel)


def test_row_parallel_linear_reduce_scatters_sequence_shards(monkeypatch):
    input_parallel = torch.arange(4, dtype=torch.float32).view(4, 1)
    output_parallel = torch.cat([input_parallel, input_parallel], dim=1)
    local_output = output_parallel[:2]
    reduce_scatter = Mock(return_value=local_output)
    all_reduce = Mock(side_effect=AssertionError("unexpected all-reduce"))
    monkeypatch.setattr(
        linear_module,
        "sequence_parallel_reduce_scatter",
        reduce_scatter,
    )
    monkeypatch.setattr(
        linear_module,
        "tensor_model_parallel_all_reduce",
        all_reduce,
    )
    layer = _row_layer()
    layer.quant_method.apply.return_value = output_parallel

    output = layer(input_parallel)

    reduce_scatter.assert_called_once_with(output_parallel)
    all_reduce.assert_not_called()
    torch.testing.assert_close(output, local_output)


def test_row_parallel_linear_requires_runner_padding(monkeypatch):
    output_parallel = torch.arange(6, dtype=torch.float32).view(3, 2)
    reduce_scatter = Mock()
    monkeypatch.setattr(
        linear_module,
        "sequence_parallel_reduce_scatter",
        reduce_scatter,
    )
    layer = _row_layer()

    with pytest.raises(AssertionError, match="padded by the model runner"):
        layer.reduce_output(output_parallel)

    reduce_scatter.assert_not_called()


def test_sequence_parallel_chunk_requires_runner_padding(monkeypatch):
    monkeypatch.setattr(model_utils, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(model_utils, "get_tensor_model_parallel_rank", lambda: 0)

    with pytest.raises(AssertionError, match="padded by the model runner"):
        model_utils.sequence_parallel_chunk_impl(torch.zeros(3, 2))


def test_sequence_parallel_reduce_scatter_does_not_pad(monkeypatch):
    output_parallel = torch.arange(6, dtype=torch.float32).view(3, 2)
    local_output = output_parallel[:1]
    custom_collective = Mock(return_value=None)
    reduce_scatter = Mock(return_value=local_output)
    monkeypatch.setattr(
        communication_op,
        "_custom_sequence_parallel_collective",
        custom_collective,
    )
    monkeypatch.setattr(
        communication_op,
        "tensor_model_parallel_reduce_scatter",
        reduce_scatter,
    )

    output = communication_op.sequence_parallel_reduce_scatter(output_parallel)

    custom_collective.assert_called_once_with("custom_reduce_scatter", output_parallel)
    reduce_scatter.assert_called_once_with(output_parallel, dim=0)
    torch.testing.assert_close(output, local_output)


def test_row_parallel_linear_keeps_all_reduce_by_default(monkeypatch):
    output_parallel = torch.arange(8, dtype=torch.float32).view(4, 2)
    reduced_output = output_parallel + 1
    all_reduce = Mock(return_value=reduced_output)
    reduce_scatter = Mock(side_effect=AssertionError("unexpected reduce-scatter"))
    monkeypatch.setattr(
        linear_module,
        "tensor_model_parallel_all_reduce",
        all_reduce,
    )
    monkeypatch.setattr(
        linear_module,
        "sequence_parallel_reduce_scatter",
        reduce_scatter,
    )
    layer = _row_layer()
    layer.sequence_parallel = False
    layer.reduce_results = True

    output = layer.reduce_output(output_parallel)

    all_reduce.assert_called_once_with(output_parallel)
    reduce_scatter.assert_not_called()
    torch.testing.assert_close(output, reduced_output)


def test_column_parallel_lora_reuses_base_input_preparation():
    local_input = torch.arange(4, dtype=torch.float32).view(2, 2)
    gathered_input = torch.cat([local_input, local_input + 4])
    output_parallel = gathered_input[:, :1]
    base_layer = _column_layer()
    base_layer.prepare_input = Mock(return_value=gathered_input)
    lora_layer = object.__new__(ColumnParallelLinearWithLoRA)
    nn.Module.__init__(lora_layer)
    lora_layer.base_layer = base_layer
    lora_layer.tp_size = 2
    object.__setattr__(lora_layer, "apply", Mock(return_value=output_parallel))

    output = lora_layer(local_input)

    base_layer.prepare_input.assert_called_once_with(local_input)
    lora_layer.apply.assert_called_once_with(gathered_input, None)
    torch.testing.assert_close(output, output_parallel)


def test_row_parallel_lora_reuses_base_output_reduction():
    input_parallel = torch.arange(4, dtype=torch.float32).view(4, 1)
    output_parallel = torch.cat([input_parallel, input_parallel], dim=1)
    local_output = output_parallel[:2]
    base_layer = _row_layer()
    base_layer.reduce_output = Mock(return_value=local_output)
    lora_layer = object.__new__(RowParallelLinearWithLoRA)
    nn.Module.__init__(lora_layer)
    lora_layer.base_layer = base_layer
    lora_layer.tp_rank = 0
    lora_layer.tp_size = 2
    object.__setattr__(lora_layer, "apply", Mock(return_value=output_parallel))

    output = lora_layer(input_parallel)

    base_layer.reduce_output.assert_called_once_with(output_parallel)
    torch.testing.assert_close(output, local_output)


# ---------------------------------------------------------------------------
# AGMM / MMRS fused-kernel integration
# ---------------------------------------------------------------------------


def test_column_parallel_linear_agmm_fused_path(monkeypatch):
    """The fused AGMM kernel owns the all-gather and the GEMM."""
    local_input = torch.arange(8, dtype=torch.float32).view(4, 2)
    fused_output = torch.arange(8, dtype=torch.float32).view(8, 1)
    kernel = Mock()
    kernel.should_run.return_value = True
    kernel.return_value = fused_output
    all_gather = Mock(side_effect=AssertionError("unexpected all-gather"))
    monkeypatch.setattr(linear_module, "sequence_parallel_all_gather", all_gather)
    layer = _column_layer()
    layer._agmm_kernel = kernel

    output = layer(local_input)

    kernel.should_run.assert_called_once()
    kernel.assert_called_once_with(local_input, layer)
    # The GEMM must not run a second time through the QuantMethod.
    layer.quant_method.apply.assert_not_called()
    all_gather.assert_not_called()
    torch.testing.assert_close(output, fused_output)


def test_column_parallel_linear_agmm_fused_adds_bias():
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


def test_column_parallel_linear_agmm_fused_skip_bias_add_returns_bias():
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


def test_column_parallel_linear_agmm_fallback_when_kernel_declines(monkeypatch):
    local_input = torch.arange(4, dtype=torch.float32).view(2, 2)
    gathered_input = torch.cat([local_input, local_input + 4])
    output_parallel = gathered_input[:, :1]
    kernel = Mock()
    kernel.should_run.return_value = False
    all_gather = Mock(return_value=gathered_input)
    monkeypatch.setattr(linear_module, "sequence_parallel_all_gather", all_gather)
    layer = _column_layer()
    layer._agmm_kernel = kernel
    layer.quant_method.apply.return_value = output_parallel

    output = layer(local_input)

    kernel.assert_not_called()
    all_gather.assert_called_once_with(local_input)
    layer.quant_method.apply.assert_called_once_with(layer, gathered_input, None)
    torch.testing.assert_close(output, output_parallel)


def test_row_parallel_linear_mmrs_fused_path(monkeypatch):
    """The fused MMRS kernel owns the GEMM and the reduce-scatter."""
    input_parallel = torch.arange(4, dtype=torch.float32).view(4, 1)
    fused_shard = torch.arange(4, dtype=torch.float32).view(2, 2)
    kernel = Mock()
    kernel.should_run.return_value = True
    kernel.return_value = fused_shard
    reduce_scatter = Mock(side_effect=AssertionError("unexpected reduce-scatter"))
    all_reduce = Mock(side_effect=AssertionError("unexpected all-reduce"))
    monkeypatch.setattr(
        linear_module, "sequence_parallel_reduce_scatter", reduce_scatter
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


def test_row_parallel_linear_mmrs_fallback_reduce_scatters(monkeypatch):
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
        linear_module, "sequence_parallel_reduce_scatter", reduce_scatter
    )
    monkeypatch.setattr(linear_module, "tensor_model_parallel_all_reduce", all_reduce)
    layer = _row_layer()
    layer._mmrs_kernel = kernel
    layer.quant_method.apply.return_value = output_parallel

    output = layer(input_parallel)

    kernel.assert_not_called()
    layer.quant_method.apply.assert_called_once_with(layer, input_parallel, None)
    reduce_scatter.assert_called_once_with(output_parallel)
    all_reduce.assert_not_called()
    torch.testing.assert_close(output, local_output)


def test_row_parallel_linear_sequence_parallel_respects_reduce_results(monkeypatch):
    """sequence_parallel=True with reduce_results=True keeps the all-reduce."""
    output_parallel = torch.arange(8, dtype=torch.float32).view(4, 2)
    reduced_output = output_parallel + 1
    all_reduce = Mock(return_value=reduced_output)
    reduce_scatter = Mock(side_effect=AssertionError("unexpected reduce-scatter"))
    monkeypatch.setattr(linear_module, "tensor_model_parallel_all_reduce", all_reduce)
    monkeypatch.setattr(
        linear_module, "sequence_parallel_reduce_scatter", reduce_scatter
    )
    layer = _row_layer()
    layer.reduce_results = True

    output = layer.reduce_output(output_parallel)

    all_reduce.assert_called_once_with(output_parallel)
    reduce_scatter.assert_not_called()
    torch.testing.assert_close(output, reduced_output)


def test_column_parallel_lora_does_not_touch_base_agmm_kernel():
    local_input = torch.arange(4, dtype=torch.float32).view(2, 2)
    gathered_input = torch.cat([local_input, local_input + 4])
    output_parallel = gathered_input[:, :1]
    base_layer = _column_layer()
    base_layer._agmm_kernel = Mock()
    base_layer.prepare_input = Mock(return_value=gathered_input)
    lora_layer = object.__new__(ColumnParallelLinearWithLoRA)
    nn.Module.__init__(lora_layer)
    lora_layer.base_layer = base_layer
    lora_layer.tp_size = 2
    object.__setattr__(lora_layer, "apply", Mock(return_value=output_parallel))

    output = lora_layer(local_input)

    # The LoRA path has its own forward and never runs the fused kernel.
    base_layer._agmm_kernel.should_run.assert_not_called()
    base_layer.prepare_input.assert_called_once_with(local_input)
    torch.testing.assert_close(output, output_parallel)


def test_row_parallel_lora_does_not_touch_base_mmrs_kernel():
    input_parallel = torch.arange(4, dtype=torch.float32).view(4, 1)
    output_parallel = torch.cat([input_parallel, input_parallel], dim=1)
    local_output = output_parallel[:2]
    base_layer = _row_layer()
    base_layer._mmrs_kernel = Mock()
    base_layer.reduce_output = Mock(return_value=local_output)
    lora_layer = object.__new__(RowParallelLinearWithLoRA)
    nn.Module.__init__(lora_layer)
    lora_layer.base_layer = base_layer
    lora_layer.tp_rank = 0
    lora_layer.tp_size = 2
    object.__setattr__(lora_layer, "apply", Mock(return_value=output_parallel))

    output = lora_layer(input_parallel)

    base_layer._mmrs_kernel.should_run.assert_not_called()
    base_layer.reduce_output.assert_called_once_with(output_parallel)
    torch.testing.assert_close(output, local_output)


# ---------------------------------------------------------------------------
# LinearKernelRegistry selection
# ---------------------------------------------------------------------------


@pytest.fixture
def clean_kernel_registry():
    saved = {k: list(v) for k, v in LinearKernelRegistry._registrations.items()}
    saved_flag = LinearKernelRegistry._defaults_registered
    LinearKernelRegistry._registrations = {"agmm": [], "mmrs": []}
    # Keep the built-in backends out of these unit tests.
    LinearKernelRegistry._defaults_registered = True
    try:
        yield
    finally:
        LinearKernelRegistry._registrations = saved
        LinearKernelRegistry._defaults_registered = saved_flag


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


def test_registry_selects_highest_priority(clean_kernel_registry):
    low = _agmm_kernel_cls()
    high = _agmm_kernel_cls()
    AGMMFactory.register(low, priority=0)
    AGMMFactory.register(high, priority=10)

    kernel = AGMMFactory.create(Mock(), _vllm_config())

    assert isinstance(kernel, high)


def test_registry_skips_kernels_that_cannot_implement(clean_kernel_registry):
    incapable = _agmm_kernel_cls(can_implement=False)
    capable = _agmm_kernel_cls()
    AGMMFactory.register(incapable, priority=10)
    AGMMFactory.register(capable, priority=0)

    kernel = AGMMFactory.create(Mock(), _vllm_config())

    assert isinstance(kernel, capable)


def test_registry_falls_back_when_initialize_fails(clean_kernel_registry):
    failing = _mmrs_kernel_cls(initialize=False)
    working = _mmrs_kernel_cls()
    MMRSFactory.register(failing, priority=10)
    MMRSFactory.register(working, priority=0)

    kernel = MMRSFactory.create(Mock(), _vllm_config())

    assert isinstance(kernel, working)


def test_registry_model_specific_kernel_beats_generic(clean_kernel_registry):
    generic = _mmrs_kernel_cls()
    model_specific = _mmrs_kernel_cls()
    MMRSFactory.register(generic, priority=0)
    MMRSFactory.register(model_specific, priority=0, model_types={"test_model"})

    kernel = MMRSFactory.create(Mock(), _vllm_config(model_type="test_model"))
    other = MMRSFactory.create(Mock(), _vllm_config(model_type="other_model"))

    assert isinstance(kernel, model_specific)
    assert isinstance(other, generic)


def test_registry_returns_none_without_candidates(clean_kernel_registry):
    assert MMRSFactory.create(Mock(), _vllm_config()) is None


# ---------------------------------------------------------------------------
# SymmMemAGMMKernel (generic torch symmetric-memory backend)
# ---------------------------------------------------------------------------


def _symm_mem_agmm() -> SymmMemAGMMKernel:
    return object.__new__(SymmMemAGMMKernel)


def test_symm_mem_agmm_can_implement_requires_unquantized_bf16(monkeypatch):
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
    monkeypatch.setattr(agmm_module, "has_fused_all_gather_matmul", lambda: False)
    layer = SimpleNamespace(
        quant_method=UnquantizedLinearMethod(),
        weight=torch.empty(4, 4, dtype=torch.bfloat16),
    )

    assert not SymmMemAGMMKernel.can_implement(layer, _vllm_config())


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
    )


def _patch_sm100_platform(monkeypatch):
    monkeypatch.setattr(mmrs_module.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        mmrs_module.current_platform,
        "is_device_capability_family",
        lambda family: family == 100,
    )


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
    kernel._gemm_rs_ar = Mock()
    kernel._gemm_rs_ar.should_run.side_effect = lambda x: x.shape[0] >= 128

    assert kernel.should_run(torch.zeros(128, 4), None)
    assert not kernel.should_run(torch.zeros(8, 4), None)
    # Only 2D inputs are supported.
    assert not kernel.should_run(torch.zeros(128, 2, 2), None)


def test_gemm_rs_ar_mmrs_call_delegates_to_apply():
    kernel = object.__new__(GemmRsArMMRSKernel)
    kernel._gemm_rs_ar = Mock()
    shard = torch.zeros(2, 4)
    kernel._gemm_rs_ar.apply.return_value = shard
    layer = SimpleNamespace(output_size=4)
    x = torch.zeros(4, 4)

    assert kernel(x, layer) is shard
    kernel._gemm_rs_ar.apply.assert_called_once_with(x, layer)
