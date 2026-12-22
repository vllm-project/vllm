# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The routed experts as the gfx942 (MI300X, MI325X) launch reads them.

On gfx942 vLLM's MXFP4 experts (`AiterW4A16Experts`) keep the checkpoint's
layout: e2m1 bytes `[E, N, K / 2]` (two a byte, the lower K in the low
nibble) and e8m0 codes `[E, N, K / 32]`, row-major. The launch reads both in
place, the tensors the stock layers read:

* a lane of the FP8 MFMA holds 8 K of one row of its 16-row tile, a dword of
  the row's bytes a 32-K block (`layout.fp4_row_dword`), and 4 rows' codes
  (rows 4 (lane / 16) + q) of a 128-K step, a dword a row;
* `gfx942.fp4x8_fnuz` makes FNUZ bytes of a dword's nibbles, where a -0
  nibble would be the FNUZ NaN: `fp4_in_place` rewrites every -0 as +0, once,
  in the experts' own tensor. No product changes, the stock layers' neither.
"""

import torch

ROWS = 16  # a weight row group (an MFMA tile)
STEP_BYTES = 64  # a row's bytes of a 128-K step
# e8m0 codes the launch takes: `gfx942.code_f32` makes 2^(code - 127) from the
# code as an f32's exponent field, and 255 there is infinity
CODE_MAX = 254
_CHUNK = 1 << 27  # bytes rewritten at a time


def fp4_in_place(w: torch.Tensor) -> torch.Tensor:
    """Packed e2m1 rows `[E, N, K / 2]` (uint8, contiguous; N a multiple of
    16, K of 128) with every -0 nibble (0x8) rewritten as +0 in place.
    Returns `w`."""
    if w.dtype != torch.uint8 or w.dim() != 3 or not w.is_contiguous():
        raise ValueError(f"MXFP4 weights {w.dtype} {tuple(w.shape)}: not packed rows")
    if w.shape[1] % ROWS or w.shape[2] % STEP_BYTES:
        raise ValueError(f"MXFP4 weights {tuple(w.shape)}: not whole tiles")
    flat = w.detach().view(-1)
    for i in range(0, flat.numel(), _CHUNK):
        v = flat[i : i + _CHUNK]
        # a nibble's magnitude plus 7 carries into its sign bit exactly when
        # the magnitude is not zero, without reaching the next nibble
        v &= (((v & 0x77) + 0x77) & 0x88) | 0x77
    return w


def codes_in_place(codes: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """The experts' e8m0 codes as the launch reads them: `[E, rows, k / 32]`
    uint8, row-major and contiguous (vLLM's own tensor when it is that).
    Refuses a code past `CODE_MAX`."""
    c = codes if codes.dtype == torch.uint8 else codes.view(torch.uint8)
    if c.dim() != 3 or tuple(c.shape[1:]) != (rows, k // 32):
        raise ValueError(
            f"MXFP4 scales {tuple(codes.shape)}: want [E, {rows}, {k // 32}]"
        )
    if int(c.max()) > CODE_MAX:
        raise ValueError(f"an MXFP4 scale code past {CODE_MAX}")
    return c.contiguous()


def step_index(k: int, device=None) -> torch.Tensor:
    """For each byte of a gfx942 activation row of width `k`, the K it holds
    (`gfx942.step_byte`): `row[:, step_index(k)]` of a row in K order is
    the row as the launch stores it."""
    pos = torch.arange(k, device=device)
    o = pos % 128
    # byte 32 g + 8 b + 4 (i % 2) + i / 2 holds K 32 b + 8 g + i
    g, b, p = o // 32, (o % 32) // 8, o % 8
    return pos - o + 32 * b + 8 * g + 2 * (p % 4) + p // 4


def activations_in_k_order(row: torch.Tensor) -> torch.Tensor:
    """A gfx942 activation buffer `[..., K]` (XQ, INTER) in K order."""
    k = row.shape[-1]
    out = torch.empty_like(row)
    out[..., step_index(k, row.device)] = row
    return out
