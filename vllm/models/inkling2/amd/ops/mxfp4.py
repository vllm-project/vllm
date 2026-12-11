# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load-time NVFP4 -> MXFP4 requantization of Inkling2 expert weights (gfx950).

NVFP4 (e2m1 values, e4m3 scales per 16, a per-expert outer scale) is not an MX
format, so gfx950's MX matrix cores need the weights requantized to MXFP4
(e2m1 values, ue8m0 scales per 32). The per-expert outer scale
`amax / outer_scale_denominator` is folded into the values first, so the MX
block exponents absorb it and the GEMM needs no outer-scale epilogue.
"""

import torch

# e2m1 code -> value (bit 3 is the sign)
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _lut(device) -> torch.Tensor:
    v = torch.tensor(_E2M1, dtype=torch.float32, device=device)
    return torch.cat([v, -v])


def unpack_nvfp4(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """(n, k // 2) uint8 + (n, k // 16) e4m3 -> (n, k) fp32 values without the
    outer scale. Element 2i is the low nibble."""
    lut = _lut(packed.device)
    lo = lut[(packed & 0xF).long()]
    hi = lut[(packed >> 4).long()]
    vals = torch.stack((lo, hi), -1).flatten(-2)
    return vals * scales.float().repeat_interleave(16, dim=-1)


def _e2m1_round_codes(x: torch.Tensor) -> torch.Tensor:
    """Nearest-even e2m1 code of x, saturating at 6."""
    a = x.abs()
    mag = torch.where(
        a <= 0.25, 0, torch.where(a < 0.75, 1, torch.where(a <= 1.25, 2,
        torch.where(a < 1.75, 3, torch.where(a <= 2.5, 4, torch.where(a < 3.5, 5,
        torch.where(a <= 5.0, 6, 7)))))))  # fmt: skip
    neg = (x < 0) & (mag > 0)
    return (mag + 8 * neg).to(torch.uint8)


def quantize_mxfp4(raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(n, k) fp32 -> ((n, k // 2) packed e2m1, (n, k // 32) ue8m0). Per 32-block,
    the exponent is ceil(log2(max / 6)) or one below, whichever has lower L1 error."""
    n, k = raw.shape
    blocks = raw.view(n, k // 32, 32)
    bmax = blocks.abs().amax(-1)
    mant, ex = torch.frexp(bmax / 6.0)
    e_hi = torch.where(mant == 0.5, ex - 1, ex)  # ceil(log2(t)) for t > 0
    e_hi = torch.where(bmax > 0, e_hi, torch.full_like(e_hi, -126)).clamp(-126, 127)
    lut = _lut(raw.device)
    best_codes = best_exp = best_err = None
    for e in (e_hi, e_hi - 1):
        scale = torch.ldexp(torch.ones_like(bmax), e)[..., None]
        codes = _e2m1_round_codes(blocks / scale)
        err = (lut[codes.long()] * scale - blocks).abs().sum(-1)
        if best_err is None:
            best_codes, best_exp, best_err = codes, e, err
        else:
            take = err < best_err
            best_codes = torch.where(take[..., None], codes, best_codes)
            best_exp = torch.where(take, e, best_exp)
            best_err = torch.where(take, err, best_err)
    codes = best_codes.view(n, k)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    return packed, (best_exp + 127).clamp(0, 254).to(torch.uint8)


def mx_scale_view(scale: torch.Tensor) -> torch.Tensor:
    """The (E, n, k // 32) ue8m0 MXFP4 scales `nvfp4_to_mxfp4` writes over the
    first half of the (E, n, k // 16) e4m3 NVFP4 scales' storage."""
    e, n, k16 = scale.shape
    return scale.view(torch.uint8).view(-1)[: e * n * k16 // 2].view(e, n, k16 // 2)


@torch.no_grad()
def nvfp4_to_mxfp4(
    weight: torch.Tensor, scale: torch.Tensor, amax: torch.Tensor, denominator: float
) -> None:
    """In place: NVFP4 experts `weight` (E, n, k // 2) with e4m3 `scale`
    (E, n, k // 16) -> MXFP4 values in `weight` and ue8m0 scales in
    `mx_scale_view(scale)`. `amax` (E,) and `denominator` give each expert's
    outer scale, which is folded into the values. Expert i's MX scales
    overwrite only e4m3 scales of experts <= i, which are read first."""
    out_scale = mx_scale_view(scale)
    for i in range(weight.shape[0]):
        raw = unpack_nvfp4(weight[i], scale[i]) * (amax[i].float() / denominator)
        packed, exps = quantize_mxfp4(raw)
        weight[i].copy_(packed)
        out_scale[i].copy_(exps)
