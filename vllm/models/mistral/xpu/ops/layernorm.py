# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# XPU copy of vllm/models/mistral/nvidia/ops/layernorm.py (2cbf899168).
"""One-launch LayerNorm: fp32 statistics and affine, output in the input dtype.

Adapted for XPU: a tensor-descriptor path (`USE_TD`, RFC
https://github.com/vllm-project/vllm/issues/42545) loads and stores the row
as one `[1, block]` tile (columns past the hidden size read 0 and are not
stored) next to the pointer path, opt-in for the model
(`VLLM_TRITON_USE_TD=1`); both compute the same values in the same order.
The launch config is the source's; it is not autotuned: the warp count
changes the reduction order (and so the bits), and tuned warps measured no
faster on prefill-sized batches on Arc Pro B70.
"""

import torch

from vllm.models.mistral.xpu.ops.ssmax import _round_bf16
from vllm.triton_utils import tl, triton

from .platform import launch_path, td_opt_in


@triton.jit(do_not_specialize=["num_tokens"])
def _layer_norm_kernel(
    x_ptr,
    x_stride,
    w_ptr,
    b_ptr,
    eps,
    out_ptr,
    out_stride,
    num_tokens,
    hidden_size: tl.constexpr,
    block: tl.constexpr,
    USE_TD: tl.constexpr,
):
    pid = tl.program_id(0)  # int32 descriptor coordinate
    row = pid.to(tl.int64)
    offs = tl.arange(0, block)
    mask = offs < hidden_size
    if USE_TD:
        x_desc = tl.make_tensor_descriptor(
            x_ptr,
            shape=[num_tokens, hidden_size],
            strides=[x_stride, 1],
            block_shape=[1, block],
        )
        x = tl.reshape(x_desc.load([pid, 0]), [block]).to(tl.float32)
    else:
        x = tl.load(x_ptr + row * x_stride + offs, mask=mask, other=0.0)
        x = x.to(tl.float32)
    mean = tl.sum(x, axis=0) / hidden_size
    diff = tl.where(mask, x - mean, 0.0)
    rstd = tl.rsqrt(tl.sum(diff * diff, axis=0) / hidden_size + eps)
    w = tl.load(w_ptr + offs, mask=mask).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask).to(tl.float32)
    out = _round_bf16(diff * rstd * w + b).to(tl.bfloat16)
    if USE_TD:
        out_desc = tl.make_tensor_descriptor(
            out_ptr,
            shape=[num_tokens, hidden_size],
            strides=[out_stride, 1],
            block_shape=[1, block],
        )
        out_desc.store([pid, 0], tl.reshape(out, [1, block]))
    else:
        tl.store(out_ptr + row * out_stride + offs, out, mask=mask)


def layer_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    use_td: bool | None = None,
) -> torch.Tensor:
    """LayerNorm over the last dim of a bf16 `[T, H]` tensor. `use_td` pins
    the path (tests, benchmarks; see `platform.launch_path`)."""
    assert x.ndim == 2 and x.stride(-1) == 1 and x.dtype == torch.bfloat16
    num_tokens, hidden_size = x.shape
    assert weight.shape == bias.shape == (hidden_size,)
    out = torch.empty_like(x)
    if num_tokens == 0:
        return out
    block = triton.next_power_of_2(hidden_size)
    td, _ = launch_path(use_td, x, out)
    # FIXME(triton-xpu): the descriptor path measured 1.01-1.06x slower than
    # the pointer path (same fixed launch) on an Arc Pro B70; opt-in until
    # it is no slower.
    td = td_opt_in(td, use_td)
    _layer_norm_kernel[(num_tokens,)](
        x,
        x.stride(0),
        weight,
        bias,
        eps,
        out,
        out.stride(0),
        num_tokens,
        hidden_size=hidden_size,
        block=block,
        USE_TD=td,
        num_warps=min(max(block // 256, 1), 8),
    )
    return out
