# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv

# Triton JIT arguments and return values use Triton's JIT-time types.
# ruff: noqa: ANN001, ANN202


@triton.jit
def _bounded_log_decay_kernel(
    decay_ptr: tl.tensor,
    a_log_ptr: tl.tensor,
    dt_bias_ptr: tl.tensor,
    output_ptr: tl.tensor,
    decay_token_stride: tl.tensor,
    numel: tl.tensor,
    lower_bound: tl.tensor,
    heads: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
    mask = offsets < numel
    token = offsets // heads
    head = offsets % heads
    decay = tl.load(decay_ptr + token * decay_token_stride + head, mask=mask)
    a_log = tl.load(a_log_ptr + head, mask=mask)
    dt_bias = tl.load(dt_bias_ptr + head, mask=mask)
    x = decay.to(tl.float32) + dt_bias.to(tl.float32)
    # As FLA's fused gating: F.softplus, linear above its default threshold.
    softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    log_decay = -tl.exp(a_log.to(tl.float32)) * softplus
    tl.store(output_ptr + offsets, tl.maximum(log_decay, lower_bound), mask=mask)


def bounded_log_decay(
    a_log: torch.Tensor,
    decay: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
) -> torch.Tensor:
    """`compute_log_decay` with a lower bound, in one kernel instead of one per op.

    Args:
        a_log: [heads] log decay base parameter.
        decay: [tokens, heads] decay logits; tokens may be strided, e.g. when
            `decay` is a slice of a fused projection.
        dt_bias: [heads] decay bias parameter.
        lower_bound: minimum clamped log decay value.

    Returns:
        The float32 log decays, [tokens, heads].

    """
    assert decay.ndim == 2 and decay.stride(1) == 1, (
        f"Expected [tokens, heads] logits with contiguous heads, got "
        f"{decay.shape=} {decay.stride()=}"
    )
    heads = decay.shape[1]
    assert a_log.shape == dt_bias.shape == (heads,), (
        f"Expected [{heads}] decay parameters, got {a_log.shape=} {dt_bias.shape=}"
    )
    output = torch.empty(decay.shape, dtype=torch.float32, device=decay.device)
    if not decay.numel():
        return output
    block_size = 1024
    _bounded_log_decay_kernel[(cdiv(decay.numel(), block_size),)](
        decay,
        a_log,
        dt_bias,
        output,
        decay.stride(0),
        decay.numel(),
        lower_bound,
        heads,
        block_size,
    )
    return output
