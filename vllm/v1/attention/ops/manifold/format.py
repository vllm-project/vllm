# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ManifoldKV-v2 planar head-major paged KV-cache format, codebooks, and bit-packing.

Physical vLLM `kv_cache` has shape `(num_blocks, block_size, num_kv_heads,
slot_size)`
(`uint8`), viewed zero-copy as `(num_blocks * n_sub, num_kv_heads, sub_bytes)` where
`sub_blk = dc_subblock_size(block_size)` (64 for all production block sizes >= 64, or
16/32 for small unit-test blocks) and `sub_bytes = sub_blk * slot_size`.

Within each `(phys_sub, kv_head)` planar sub-block:

    [ k_codes (sub_blk * D * k_bits // 8 B, contiguous [sub_blk, k_pack])
    | v_codes (sub_blk * D * v_bits // 8 B, contiguous [sub_blk, v_pack])
    | k_sc    (sub_blk * 2 B uint16: bit 15 = 0-byte DC gate g_t^K, bits 0..14 = FP16
    scale)
    | v_sc    (sub_blk * 2 B uint16: bit 15 = 0-byte DC gate g_t^V, bits 0..14 = FP16
    scale)
    | k_mu    (2*D B fp16 = FP16 rotated sub-block DC mean mu_{b,rot}^K)
    | v_mu    (2*D B fp16 = FP16 rotated sub-block DC mean mu_{b,rot}^V)
    | pad     (to 4-byte alignment per token) ]

Effective compression vs BF16/FP16 (4*D B/head/tok) at block_size >= 64 (sub_blk = 64):
  - `manifold_2b2b`:       76 B (D=128, 6.74x) / 148 B (D=256, 6.92x)
  - `manifold_4b4b`:      140 B (D=128, 3.66x) / 276 B (D=256, 3.71x)
  - `manifold_5b5b_fp16`: 172 B (D=128, 2.98x) / 340 B (D=256, 3.01x)

All ManifoldKV-v2 geometric mechanisms run natively in-tree:
  1. Per-sub-block FP16 rotated DC mean (k_mu, v_mu)
  2. 0-byte sign-bit per-token DC gate g_t packed into bit 15 of the FP16 scale
  3. Asymmetric scaling: exact finite-D projection scale s_t* = ||y_t||_2^2 / <q_t, y_t>
  on Keys
     and MSE-optimal OLS scale <q_t, y_t> / ||q_t||_2^2 on Values (0 extra bits)
  4. Single frozen Haar-orthogonal rotation Q in O(D) with 0-byte post-RoPE
  Cauchy-Schwarz
     preconditioning d_c* = sqrt(bar{g}_k / bar{g}_q) fused into R_k and R_q on QK-norm
     models
  5. Exact BF16 attention-sink preservation for positions 0..3 (when no learned sink
  logit)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace

import torch

# Exact optimal N(0, 1) Lloyd-Max distortion delta_b = E[(Z - Q_b(Z))^2]
LM_DELTA: dict[int, float] = {
    2: 0.11748021,
    4: 0.00949700,
    5: 0.00250467,
}

# Exact symmetric N(0, 1) Lloyd-Max centroids (Max 1960 / Panter-Dite)
_SYMMETRIC_CB_2: tuple[float, ...] = (
    -1.5104176,
    -0.4527800,
    0.4527800,
    1.5104176,
)
_SYMMETRIC_CB_4: tuple[float, ...] = (
    -2.7325926,
    -2.0690169,
    -1.6180494,
    -1.2561598,
    -0.9423438,
    -0.6567580,
    -0.3880492,
    -0.1283978,
    0.1283978,
    0.3880492,
    0.6567580,
    0.9423438,
    1.2561598,
    1.6180494,
    2.0690169,
    2.7325926,
)
_SYMMETRIC_CB_5: tuple[float, ...] = (
    -3.2607325,
    -2.6911196,
    -2.3177394,
    -2.0287284,
    -1.7872332,
    -1.5762281,
    -1.3863403,
    -1.2118044,
    -1.0487833,
    -0.8945651,
    -0.7471357,
    -0.6049336,
    -0.4666995,
    -0.3313783,
    -0.1980518,
    -0.0658897,
    0.0658897,
    0.1980518,
    0.3313783,
    0.4666995,
    0.6049336,
    0.7471357,
    0.8945651,
    1.0487833,
    1.2118044,
    1.3863403,
    1.5762281,
    1.7872332,
    2.0287284,
    2.3177394,
    2.6911196,
    3.2607325,
)

_LM_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}

NUM_EXACT_SINKS = 4


@dataclass(frozen=True)
class ManifoldPreset:
    name: str
    k_bits: int
    v_bits: int
    fp16_scales: bool = True
    k_unbiased: bool = True
    v_unbiased: bool = False
    use_proj_exact: bool = True
    v_use_proj_exact: bool = False
    use_dc_gate: bool = True

    @property
    def scale_bytes(self) -> int:
        return 2

    @property
    def scale_dtype(self) -> torch.dtype:
        return torch.float16


MANIFOLD_PRESETS: dict[str, ManifoldPreset] = {
    "manifold_2b2b": ManifoldPreset("manifold_2b2b", k_bits=2, v_bits=2),
    "manifold_4b4b": ManifoldPreset("manifold_4b4b", k_bits=4, v_bits=4),
    "manifold_5b5b_fp16": ManifoldPreset("manifold_5b5b_fp16", k_bits=5, v_bits=5),
}


def get_manifold_preset(
    kv_cache_dtype: str, *, is_hybrid: bool = False
) -> ManifoldPreset:
    key = kv_cache_dtype.lower()
    if key not in MANIFOLD_PRESETS:
        raise ValueError(
            f"Unknown ManifoldKV dtype {kv_cache_dtype!r}. "
            f"Valid presets: {list(MANIFOLD_PRESETS)}"
        )
    preset = MANIFOLD_PRESETS[key]
    v_mode = os.environ.get("VLLM_MANIFOLD_VALUE_SCALE", "auto").strip().lower()
    if v_mode in ("proj", "proj_exact", "s_star") or (v_mode == "auto" and is_hybrid):
        return replace(preset, v_use_proj_exact=True, v_unbiased=True)
    return preset


def dc_subblock_size(block_size: int) -> int:
    """Choose planar DC sub-block size dividing `block_size` (64 in production)."""
    if block_size >= 64 and block_size % 64 == 0:
        return 64
    if block_size >= 32 and block_size % 32 == 0:
        return 32
    if block_size >= 16 and block_size % 16 == 0:
        return 16
    return block_size


def subblock_layout(
    head_dim: int, preset: ManifoldPreset, sub_blk: int = 64
) -> dict[str, tuple[int, int]]:
    """Return byte `(start, end)` offsets inside ONE planar `(phys_sub, kv_head)`
    buffer."""
    if head_dim % 8 != 0:
        raise ValueError(f"ManifoldKV requires head_dim % 8 == 0, got {head_dim}")
    k_pack = (head_dim * preset.k_bits) // 8
    v_pack = (head_dim * preset.v_bits) // 8
    o = 0
    out: dict[str, tuple[int, int]] = {}
    for name, sz in (
        ("k_codes", sub_blk * k_pack),
        ("v_codes", sub_blk * v_pack),
        ("k_sc", sub_blk * 2),
        ("v_sc", sub_blk * 2),
        ("k_mu", head_dim * 2),
        ("v_mu", head_dim * 2),
    ):
        out[name] = (o, o + sz)
        o += sz
    return out


def slot_offsets(head_dim: int, preset: ManifoldPreset) -> dict[str, tuple[int, int]]:
    """Legacy per-token offsets (kept for compatibility); planar ops use
    `subblock_layout`."""
    if head_dim % 8 != 0:
        raise ValueError(f"ManifoldKV requires head_dim % 8 == 0, got {head_dim}")
    k_cb = (head_dim * preset.k_bits) // 8
    v_cb = (head_dim * preset.v_bits) // 8
    sb = preset.scale_bytes
    o = 0
    out: dict[str, tuple[int, int]] = {}
    for name, sz in (
        ("k_codes", k_cb),
        ("k_sc", sb),
        ("v_codes", v_cb),
        ("v_sc", sb),
    ):
        out[name] = (o, o + sz)
        o += sz
    return out


def slot_size(head_dim: int, preset: ManifoldPreset | str, block_size: int = 64) -> int:
    """Total 4-byte-aligned byte size per (token, kv_head) including amortized FP16 DC
    means."""
    if isinstance(preset, str):
        preset = get_manifold_preset(preset)
    sub_blk = dc_subblock_size(block_size)
    layout = subblock_layout(head_dim, preset, sub_blk=sub_blk)
    raw_sub = layout["v_mu"][1]
    per_tok = (raw_sub + sub_blk - 1) // sub_blk
    return ((per_tok + 3) // 4) * 4


def subblock_has_dc_space(
    head_dim: int, preset: ManifoldPreset, sub_blk: int, slot_bytes: int
) -> bool:
    """Check whether `sub_blk * slot_bytes` holds planar codes, scales, and FP16 DC
    means."""
    return (
        sub_blk * slot_bytes
        >= subblock_layout(head_dim, preset, sub_blk=sub_blk)["v_mu"][1]
    )


def pack_scale_gate_u16(sc: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Pack positive FP16 scale (bits 0..14) + 1-bit DC gate (bit 15) into uint16."""
    sc_f16 = sc.abs().clamp(0.0, 65504.0).to(torch.float16).contiguous()
    sc_i32 = sc_f16.view(torch.int16).to(torch.int32) & 0x7FFF
    g_mask = gate.to(torch.int32) << 15
    return (sc_i32 | g_mask).to(torch.int16).view(torch.uint16)


def unpack_scale_gate_u16(u16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack `(positive_fp32_scale, float32_gate_0_or_1)` from uint16."""
    ui = u16.contiguous().view(torch.int16).to(torch.int32)
    gate = ((ui >> 15) & 1).to(torch.float32)
    mag_i16 = (ui & 0x7FFF).to(torch.int16)
    sc = mag_i16.view(torch.float16).float()
    return sc, gate


def get_lloyd_max_codebook(
    bits: int, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact symmetric `(centroids[2^b], thresholds[2^b - 1])` for N(0, 1)."""
    dev = torch.device(device)
    key = (bits, str(dev))
    if key in _LM_CACHE:
        return _LM_CACHE[key]
    if bits == 2:
        c = torch.tensor(_SYMMETRIC_CB_2, device=dev, dtype=torch.float32)
    elif bits == 4:
        c = torch.tensor(_SYMMETRIC_CB_4, device=dev, dtype=torch.float32)
    elif bits == 5:
        c = torch.tensor(_SYMMETRIC_CB_5, device=dev, dtype=torch.float32)
    else:
        raise ValueError(
            f"Unsupported ManifoldKV bit-width {bits}; expected 2, 4, or 5"
        )
    t = 0.5 * (c[:-1] + c[1:])
    res = (c, t)
    _LM_CACHE[key] = res
    return res


def build_rht_matrix(
    head_dim: int, device: torch.device | str, seed: int = 1337
) -> torch.Tensor:
    """Build deterministic frozen Haar-orthogonal rotation matrix `Q in O(D)`."""
    if head_dim <= 0 or (head_dim & (head_dim - 1)) != 0:
        raise ValueError(f"ManifoldKV requires power-of-two head_dim, got {head_dim}")
    g = torch.Generator(device="cpu").manual_seed(seed + head_dim)
    M = torch.randn((head_dim, head_dim), generator=g, dtype=torch.float64)
    Q, R = torch.linalg.qr(M)
    signs = torch.sign(torch.diag(R))
    signs[signs == 0] = 1.0
    Q = Q * signs.unsqueeze(0)
    return Q.to(device=torch.device(device), dtype=torch.float32).contiguous()


def _rope_pair_rms(g: torch.Tensor, rotary_dim: int) -> torch.Tensor:
    out = g.detach().float().abs().clone()
    if rotary_dim > 0:
        half = rotary_dim // 2
        g0 = g.detach().float()[:half]
        g1 = g.detach().float()[half:rotary_dim]
        bar = torch.sqrt(0.5 * (g0 * g0 + g1 * g1))
        out[:half] = bar
        out[half:rotary_dim] = bar
    return out


def compute_postrope_cs_precond(
    k_norm_w: torch.Tensor,
    q_norm_w: torch.Tensor,
    rotary_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact 0-byte post-RoPE Cauchy-Schwarz diagonal preconditioner
    `d_q = sqrt(bar{g}_k / bar{g}_q)` and `d_k_inv = 1 / d_q` so
    `<(d_q * q) R, (d_k_inv * k) R> = <q, k>` identically for every RoPE angle."""
    bar_gk = _rope_pair_rms(k_norm_w, rotary_dim)
    bar_gq = _rope_pair_rms(q_norm_w, rotary_dim)
    d_q = torch.sqrt(bar_gk.clamp_min(1e-6) / bar_gq.clamp_min(1e-6)).clamp(0.25, 4.0)
    d_k_inv = torch.where(bar_gk > 1e-8, 1.0 / d_q, torch.zeros_like(d_q))
    return d_q, d_k_inv


_ATTN_LAYER_TYPES = frozenset(
    {"full_attention", "attention", "sliding_attention", "swa"}
)


def _detect_hybrid_attention_model(model: torch.nn.Module) -> bool:
    """Detect mixed-mixer hybrid architectures (Mamba/GDN/ShortConv + Attention)."""
    cfg = getattr(model, "config", None)
    if cfg is not None:
        layer_types = getattr(cfg, "layer_types", None)
        if isinstance(layer_types, (list, tuple)) and layer_types:
            unique_types = {str(t).lower() for t in layer_types}
            has_attn = any(t in _ATTN_LAYER_TYPES for t in unique_types)
            has_non_attn = any(t not in _ATTN_LAYER_TYPES for t in unique_types)
            if has_attn and has_non_attn:
                return True
        if getattr(cfg, "hybrid_override_pattern", None):
            return True
    return False


def attach_manifold_qk_norm_weights(model: torch.nn.Module) -> int:
    """Attach `(k_norm.weight, q_norm.weight, rotary_dim)` to every Attention layer
    whose parent module defines QK-norm, and tag layers with `_mkv_is_hybrid` on
    mixed-mixer hybrid models for automatic Value scaling selection."""
    is_hybrid = _detect_hybrid_attention_model(model)
    attached = 0
    for mod in model.modules():
        attn = getattr(mod, "attn", None)
        if attn is not None and is_hybrid:
            attn._mkv_is_hybrid = True
        k_norm = getattr(mod, "k_norm", None)
        q_norm = getattr(mod, "q_norm", None)
        if attn is None or k_norm is None or q_norm is None:
            continue
        kw = getattr(k_norm, "weight", None)
        qw = getattr(q_norm, "weight", None)
        if kw is None or qw is None:
            continue
        D = getattr(attn, "head_size", kw.numel())
        if kw.numel() != D or qw.numel() != D:
            continue
        rotary_emb = getattr(mod, "rotary_emb", None)
        rotary_dim = (
            getattr(rotary_emb, "rotary_dim", D) if rotary_emb is not None else D
        )
        attn._mkv_qk_norm = (kw.detach(), qw.detach(), int(rotary_dim))
        attached += 1
    return attached


def get_lloyd_max_5b_pos(
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the 16 positive magnitudes and 15 positive thresholds for 4+1 bit-sliced
    5-bit LM."""
    cb, _ = get_lloyd_max_codebook(5, device)
    cb_pos = cb[16:].contiguous()
    thr_pos = (0.5 * (cb_pos[:-1] + cb_pos[1:])).contiguous()
    return cb_pos, thr_pos


def pack_bits(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack integer codes `[..., D]` (`D % 8 == 0`) into `[..., D * bits // 8]`
    uint8."""
    c = codes.to(torch.uint8)
    *lead, D = c.shape
    if bits == 2:
        g = c.reshape(*lead, D // 4, 4)
        return (
            g[..., 0] | (g[..., 1] << 2) | (g[..., 2] << 4) | (g[..., 3] << 6)
        ).contiguous()
    if bits == 4:
        g = c.reshape(*lead, D // 2, 2)
        return (g[..., 0] | (g[..., 1] << 4)).contiguous()
    if bits == 5:
        is_neg = c < 16
        mag = torch.where(is_neg, (15 - c), (c - 16)).to(torch.uint8)
        mg = mag.reshape(*lead, D // 2, 2)
        mag4 = (mg[..., 0] | (mg[..., 1] << 4)).contiguous()
        sg = is_neg.to(torch.uint8).reshape(*lead, D // 8, 8)
        sgn1 = (
            sg[..., 0]
            | (sg[..., 1] << 1)
            | (sg[..., 2] << 2)
            | (sg[..., 3] << 3)
            | (sg[..., 4] << 4)
            | (sg[..., 5] << 5)
            | (sg[..., 6] << 6)
            | (sg[..., 7] << 7)
        ).contiguous()
        return torch.cat([mag4, sgn1], dim=-1).contiguous()
    raise ValueError(f"Unsupported bit-width {bits}; expected 2, 4, or 5")


def unpack_bits(packed: torch.Tensor, bits: int, D: int) -> torch.Tensor:
    """Unpack `[..., D * bits // 8]` uint8 back to `[..., D]` long codes."""
    p = packed.to(torch.uint8)
    *lead, _ = p.shape
    if bits == 2:
        c0 = p & 0x03
        c1 = (p >> 2) & 0x03
        c2 = (p >> 4) & 0x03
        c3 = (p >> 6) & 0x03
        return torch.stack([c0, c1, c2, c3], dim=-1).reshape(*lead, D).to(torch.long)
    if bits == 4:
        c0 = p & 0x0F
        c1 = (p >> 4) & 0x0F
        return torch.stack([c0, c1], dim=-1).reshape(*lead, D).to(torch.long)
    if bits == 5:
        half_d = D // 2
        mag4 = p[..., :half_d]
        sgn1 = p[..., half_d : half_d + (D // 8)]
        m0 = mag4 & 0x0F
        m1 = (mag4 >> 4) & 0x0F
        mag = torch.stack([m0, m1], dim=-1).reshape(*lead, D).to(torch.long)
        sbits = [((sgn1 >> i) & 1) for i in range(8)]
        is_neg = torch.stack(sbits, dim=-1).reshape(*lead, D).to(torch.bool)
        return torch.where(is_neg, 15 - mag, 16 + mag)
    raise ValueError(f"Unsupported bit-width {bits}; expected 2, 4, or 5")
