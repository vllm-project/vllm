# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Row layout of the octave3_mla KV cache (3-bit Octave codes for a NoPE MLA latent).

The latent is rotated (random signs, then an orthonormal Walsh-Hadamard over the
whole latent), then each dim gets the nearest 3-bit Lloyd-Max code of N(0, 1)
and every 64 dims share one fp16 scale chosen so that x . x_hat = |x|^2.
Attention runs in the rotated space: the rotation is folded into W_UK and
W_UV at load time, which is exact because the rotation is orthogonal and V is
the latent itself.

Row (bytes), latent L: ROCM_OCTAVE's 3-bit packing (a 2-bit plane of L / 4
bytes, then a 1-bit plane of L / 8 bytes), then L / 64 fp16 scales.
`row_bytes(512) == 208`.
"""

import functools
import math

import torch

SCALE_GROUP = 64
_SIGN_SEED = 0x5E17


def row_bytes(latent_dim: int) -> int:
    if latent_dim % SCALE_GROUP or latent_dim & (latent_dim - 1):
        raise ValueError(
            f"octave3_mla needs a power-of-two latent >= 64, got {latent_dim}"
        )
    return 3 * latent_dim // 8 + 2 * latent_dim // SCALE_GROUP


@functools.cache
def _rotation_cpu(n: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(_SIGN_SEED)
    s = (torch.randint(0, 2, (n,), generator=g) * 2 - 1).to(torch.float32)
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return s[:, None] * h / math.sqrt(n)  # R = diag(s) H / sqrt(n); rot(x) = x @ R


_ROT: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def rotation(
    n: int, device: torch.device, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    key = (n, str(device), dtype)
    if key not in _ROT:
        _ROT[key] = _rotation_cpu(n).to(device=device, dtype=dtype)
    return _ROT[key]


def fold_rotation(w: torch.Tensor) -> torch.Tensor:
    """W' = R^T W over the leading (latent) dim of `w`.

    The cache holds the latent rotated as y = c R, so y W' = c W: W_UK and
    W_UV folded this way let q and the attention output live in the rotated
    space with no per-step rotation.
    """
    r = rotation(w.shape[0], w.device).T
    return (r @ w.float().flatten(1)).view(w.shape).to(w.dtype)
