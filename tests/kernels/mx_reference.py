# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-torch OCP MX reference (MXFP4 E2M1, MXFP6 E2M3 / E3M2, MXFP8 E4M3) for
the FlyDSL MXFP6 kernel tests.

Activation rule (the one the FlyDSL kernels use): per block of 32 elements,
scale = 2^ceil(log2(amax / fmt_max)), values rounded to nearest even onto the
format's grid and saturated at fmt_max. Packed weights: MXFP4 = two 4-bit codes
per byte, the even element in the low nibble; MXFP6 = four 6-bit codes in three
bytes, little-endian, element j at bits [6j, 6j + 6); the sign is the top bit of
a code; scales are E8M0 (bias 127).
"""

import torch

BLOCK = 32
# name -> (exponent bits, mantissa bits, exponent bias)
_FMT = {"e2m1": (2, 1, 1), "e2m3": (2, 3, 1), "e3m2": (3, 2, 3)}
FMT_MAX = {"e2m1": 6.0, "e2m3": 7.5, "e3m2": 28.0, "e4m3": 448.0}


def _positive_values(fmt: str) -> torch.Tensor:
    eb, mb, bias = _FMT[fmt]
    vals = []
    for code in range(1 << (eb + mb)):
        e, m = code >> mb, code & ((1 << mb) - 1)
        if e == 0:
            vals.append(m / (1 << mb) * 2.0 ** (1 - bias))
        else:
            vals.append((1 + m / (1 << mb)) * 2.0 ** (e - bias))
    return torch.tensor(vals, dtype=torch.float32)


def _decode_codes(codes: torch.Tensor, fmt: str) -> torch.Tensor:
    eb, mb, _ = _FMT[fmt]
    nbits = 1 + eb + mb
    table = _positive_values(fmt).to(codes.device)
    mag = table[(codes & ((1 << (nbits - 1)) - 1)).long()]
    return torch.where((codes >> (nbits - 1)) & 1 == 1, -mag, mag)


def unpack_codes(w: torch.Tensor, fmt: str) -> torch.Tensor:
    """uint8 [..., packed] -> uint8 codes [..., K]."""
    if fmt == "e2m1":
        lo, hi = w & 0xF, w >> 4
        return torch.stack([lo, hi], dim=-1).flatten(-2)
    assert fmt in ("e2m3", "e3m2")
    b = w.reshape(*w.shape[:-1], -1, 3).to(torch.int32)
    word = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
    codes = torch.stack([(word >> (6 * j)) & 0x3F for j in range(4)], dim=-1)
    return codes.flatten(-2).to(torch.uint8)


def dequant_weight(
    w: torch.Tensor, scale: torch.Tensor, fmt: str, dtype=torch.float32
) -> torch.Tensor:
    """Packed weight [..., N, packed] + E8M0 scale [..., N, K/32] -> float."""
    if fmt == "e4m3":
        vals = w.view(torch.float8_e4m3fn).to(torch.float32)
    else:
        vals = _decode_codes(unpack_codes(w, fmt), fmt)
    k = vals.shape[-1]
    s = torch.exp2(scale.to(torch.float32) - 127.0)
    out = vals.reshape(*vals.shape[:-1], k // BLOCK, BLOCK) * s.unsqueeze(-1)
    return out.reshape(*vals.shape).to(dtype)


def _round_to_grid(x: torch.Tensor, fmt: str) -> torch.Tensor:
    """Round x (already divided by the block scale) to the fmt grid, nearest even,
    saturating."""
    fmax = FMT_MAX[fmt]
    x = x.clamp(-fmax, fmax)
    if fmt == "e4m3":
        return x.to(torch.float8_e4m3fn).to(torch.float32)
    table = _positive_values(fmt).to(x.device)
    mag = x.abs()
    idx = torch.bucketize(mag, table).clamp(max=len(table) - 1)  # first table >= mag
    lo = (idx - 1).clamp(min=0)
    d_lo, d_hi = mag - table[lo], table[idx] - mag
    # tie -> the even code (even mantissa LSB)
    pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & (idx % 2 == 0))
    q = table[torch.where(pick_hi, idx, lo)]
    return torch.where(x < 0, -q, q)


def quant_dequant_act(x: torch.Tensor, fmt: str) -> torch.Tensor:
    """Fake-quantize activations [..., K] to `fmt` with the kernels' scale rule."""
    k = x.shape[-1]
    xf = x.to(torch.float32).reshape(*x.shape[:-1], k // BLOCK, BLOCK)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    safe = torch.where(amax == 0, torch.ones_like(amax), amax)
    exp = torch.ceil(torch.log2(safe / FMT_MAX[fmt])).clamp(-127, 127)
    scale = torch.exp2(exp)
    q = _round_to_grid(xf / scale, fmt) * scale
    return q.reshape(x.shape).to(x.dtype)


def random_packed_weight(
    shape_prefix: tuple[int, ...], k: int, fmt: str, device, gen=None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random valid packed weight [*prefix, packed] and E8M0 scales [*prefix, k/32].
    Every bit pattern is a valid code, so random bytes are valid weights."""
    packed = {"e2m1": k // 2, "e2m3": k * 3 // 4, "e3m2": k * 3 // 4, "e4m3": k}[fmt]
    w = torch.randint(0, 256, (*shape_prefix, packed), dtype=torch.uint8, device=device)
    if fmt == "e4m3":  # avoid NaN codes (0x7F / 0xFF) and huge values
        w = torch.randint(0, 0x70, w.shape, dtype=torch.uint8, device=device) | (
            torch.randint(0, 2, w.shape, dtype=torch.uint8, device=device) << 7
        )
    s = torch.randint(
        122, 128, (*shape_prefix, k // BLOCK), dtype=torch.uint8, device=device
    )
    return w, s
