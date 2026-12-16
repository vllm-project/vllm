# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Route activation rows without changing the checkpoint weight layout."""

import torch

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import get_current_vllm_config
from vllm.forward_context import get_forward_context, is_forward_context_available


def register_phase_linear(layer):
    compilation = get_current_vllm_config().compilation_config
    compilation.static_forward_context[layer.prefix] = layer
    ops = compilation.splitting_ops
    if ops is not None:
        # FX sees only the outer operation for shared experts.
        for op in ("vllm::phase_linear_out", "vllm::moe_forward_out"):
            if op not in ops:
                ops.append(op)
    layer.requires_unquantized_input = True


@torch.library.custom_op("vllm::phase_linear_out", mutates_args=("out",))
@eager_break_during_capture
def _phase_linear_out(
    x: torch.Tensor, bias: torch.Tensor | None, out: torch.Tensor, prefix: str
) -> None:
    ctx = get_forward_context()
    layer = ctx.no_compile_layers[prefix]
    method = layer.quant_method
    order, count = ctx.phase_order, ctx.num_prefill_rows
    if order is None:
        kernel = method.prefill_kernel if count else method.kernel
        out.copy_(kernel.apply_weights(layer, x, bias))
        return
    if order.numel() != x.shape[0]:
        raise ValueError("Activation phases require one index per input row")
    for kernel, indices in (
        (method.prefill_kernel, order[:count]),
        (method.kernel, order[count:]),
    ):
        rows = x.index_select(0, indices)
        out.index_copy_(0, indices, kernel.apply_weights(layer, rows, bias))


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
