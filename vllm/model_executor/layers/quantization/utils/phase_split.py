# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Route activation rows without changing the checkpoint weight layout."""

from collections.abc import Callable

import torch

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import get_current_vllm_config
from vllm.forward_context import get_forward_context, is_forward_context_available


def run_by_phase(
    enabled: bool,
    x: torch.Tensor,
    run: Callable[[bool, torch.Tensor | None], torch.Tensor],
) -> torch.Tensor:
    """Run a row-local kernel on flat tokens. None indices select all rows."""
    if not enabled or not is_forward_context_available():
        return run(False, None)
    ctx = get_forward_context()
    count = ctx.num_prefill_rows
    order = ctx.phase_order
    if order is None:
        return run(count > 0, None)
    if order.numel() != x.shape[0]:
        raise ValueError("Activation phases require one index per input row")
    prefill = run(True, order[:count])
    decode = run(False, order[count:])
    out = prefill.new_empty((x.shape[0], prefill.shape[1]))
    out.index_copy_(0, order[:count], prefill)
    return out.index_copy_(0, order[count:], decode)


def register_phase_linear(layer):
    compilation = get_current_vllm_config().compilation_config
    compilation.static_forward_context[layer.prefix] = layer
    ops = compilation.splitting_ops
    if ops is not None and "vllm::phase_linear_out" not in ops:
        ops.append("vllm::phase_linear_out")
    layer.requires_unquantized_input = True


@torch.library.custom_op("vllm::phase_linear_out", mutates_args=("out",))
@eager_break_during_capture
def _phase_linear_out(
    x: torch.Tensor, bias: torch.Tensor | None, out: torch.Tensor, prefix: str
) -> None:
    layer = get_forward_context().no_compile_layers[prefix]
    method = layer.quant_method

    def run(prefill, indices):
        rows = x if indices is None else x.index_select(0, indices)
        kernel = method.prefill_kernel if prefill else method.kernel
        return kernel.apply_weights(layer, rows, bias)

    out.copy_(run_by_phase(True, x, run))


@_phase_linear_out.register_fake
def _phase_linear_out_fake(x, bias, out, prefix) -> None:
    pass


def apply_phase_linear(layer, x, bias):
    if not torch.compiler.is_compiling() and not is_forward_context_available():
        return layer.quant_method.kernel.apply_weights(layer, x, bias)
    width = layer.output_size_per_partition
    out = x.new_empty((*x.shape[:-1], width))
    torch.ops.vllm.phase_linear_out(
        x.reshape(-1, x.shape[-1]), bias, out.view(-1, width), layer.prefix
    )
    return out
