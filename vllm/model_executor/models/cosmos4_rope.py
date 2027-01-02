# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rotary angles of the Cosmos4 text backbone: 1-D RoPE and interleaved 3-axis MRoPE.

Each of the `head_dim / 2` frequency slots takes the temporal position by
default. Slots `1, 4, 7, ...` below `3 * mrope_section[1]` take the height
position. Slots `2, 5, 8, ...` below `3 * mrope_section[2]` take the width
position. With equal axes this is ordinary RoPE.
"""

import torch

from vllm.model_executor.layers.rotary_embedding.mrope import apply_interleaved_rope
from vllm.transformers_utils.configs.cosmos4 import DEFAULT_MROPE_SECTION


def rotary_angles(
    positions: torch.Tensor,
    head_dim: int,
    theta: float,
    mrope_section: tuple[int, int, int] = DEFAULT_MROPE_SECTION,
) -> torch.Tensor:
    """Angle of every frequency slot for every token, in fp32.

    Args:
        positions: Token positions, `[N]` (text) or `[3,N]` (temporal, height,
            width rows).
        head_dim: Attention head width.
        theta: RoPE base.
        mrope_section: Frequency slots owned by the temporal, height and width axes.

    Returns:
        `[N, head_dim / 2]` angles.

    """
    exponents = (
        torch.arange(0, head_dim, 2, dtype=torch.float32, device=positions.device)
        / head_dim
    )
    inv_freq = 1.0 / (theta**exponents)  # [hd/2]
    if positions.ndim == 1:
        return positions.to(torch.float32).unsqueeze(-1) * inv_freq  # [N,hd/2]
    if positions.ndim != 2 or positions.shape[0] != 3:
        raise ValueError(
            f"positions must be [N] or [3,N], got {tuple(positions.shape)}"
        )
    axes = positions.to(torch.float32).unsqueeze(-1) * inv_freq  # [3,N,hd/2]
    return apply_interleaved_rope(axes, list(mrope_section))
