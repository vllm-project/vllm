# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Non-gated clamped squared-ReLU feed-forward network for Mistral 5."""

import torch
from torch import nn

from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.models.mistral.mistral5.nvidia.sp_residual import call_row_parallel
from vllm.platforms import current_platform
from vllm.triton_utils import tl, tldevice, triton
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _clamped_relu2_kernel(
    x_ptr: tl.tensor,
    out_ptr: tl.tensor,
    num_elements: tl.tensor,
    clamp_scale: tl.tensor,
    inv_clamp_scale: tl.tensor,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    clamped = clamp_scale * tldevice.tanh(x * inv_clamp_scale)
    relu = tl.maximum(0.0, clamped, tl.PropagateNan.ALL)
    tl.store(out_ptr + offsets, (relu * relu).to(out_ptr.dtype.element_ty), mask=mask)


def _clamped_relu2(hidden_states: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    """Apply `relu(scale * tanh(x.float() / scale)).square().to(x.dtype)`."""
    assert hidden_states.is_contiguous(), "The kernel indexes flat offsets"
    out = torch.empty_like(hidden_states)
    num_elements = hidden_states.numel()
    if num_elements == 0:
        return out
    # On SM103, BLOCK_SIZE=4096 with 2 pipeline stages speeds up large prefill
    # activations (1.14x-1.53x), while small decode batches keep BLOCK_SIZE=1024
    # to maintain full SM occupancy (>= 1024 CTAs at 4M elements).
    use_large_tile = (
        current_platform.is_cuda()
        and current_platform.is_device_capability(103)
        and num_elements >= 4_194_304
    )
    block_size = 4096 if use_large_tile else 1024
    launch_kwargs: dict[str, int] = {"num_stages": 2} if use_large_tile else {}
    _clamped_relu2_kernel[(triton.cdiv(num_elements, block_size),)](
        hidden_states,
        out,
        num_elements,
        clamp_scale,
        1.0 / clamp_scale,
        BLOCK_SIZE=block_size,
        launch_pdl=current_platform.is_arch_support_pdl(),
        num_warps=4,
        **launch_kwargs,
    )
    return out


def _clamped_relu2_fake(
    hidden_states: torch.Tensor, clamp_scale: float
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="mistral5_clamped_relu2",
    op_func=_clamped_relu2,
    fake_impl=_clamped_relu2_fake,
)


class ClampedReLU2FeedForward(nn.Module):
    """Non-gated MLP with tanh-clamped squared ReLU activation."""

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        clamp_scale: float,
        quant_config: QuantizationConfig | None,
        prefix: str,
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        self.clamp_scale = clamp_scale
        self.w1 = ColumnParallelLinear(
            hidden_size,
            intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.w1",
        )
        self.w2 = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.w2",
        )

    def forward(
        self, hidden_states: torch.Tensor | QuantizedActivation
    ) -> torch.Tensor:
        x, _ = self.w1(hidden_states)
        x = torch.ops.vllm.mistral5_clamped_relu2(x, self.clamp_scale)
        x, _ = call_row_parallel(self.w2, x)
        return x
