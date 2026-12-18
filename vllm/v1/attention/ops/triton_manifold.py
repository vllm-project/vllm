# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ManifoldKV-v2 format, BlockPool tail ring, store, unpack, and split-K decode ops.

Planar head-major sub-block layout `(num_blocks, n_sub, Hk, sub_bytes)`:
  [ k_codes (sub_blk * pack_d) | v_codes (sub_blk * pack_d)
  | k_sc (sub_blk * 2 B: bit 15 = DC gate, bits 0..14 = FP16 scale)
  | v_sc (sub_blk * 2 B) | k_mu (2*D B fp16) | v_mu (2*D B fp16) | pad ]
"""

from __future__ import annotations

import os
import weakref
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except Exception:
    HAVE_TRITON = False

NUM_EXACT_SINKS = 4
TAIL_SUB_BLK = 64
MAX_BP_TAIL_BLOCKS = 8
LM_DELTA: dict[int, float] = {2: 0.11748021, 4: 0.00949700, 5: 0.00250467}

# Positive halves of exact symmetric N(0, 1) Lloyd-Max centroids (Max 1960)
_POS_CB: dict[int, tuple[float, ...]] = {
    2: (0.4527800, 1.5104176),
    4: (
        0.1283978,
        0.3880492,
        0.6567580,
        0.9423438,
        1.2561598,
        1.6180494,
        2.0690169,
        2.7325926,
    ),
    5: (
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
    ),
}

_LM_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
_CB_FP16_CACHE: dict[tuple[int, str], torch.Tensor] = {}
_CB_FP8_CACHE: dict[tuple[int, str], torch.Tensor] = {}
_UNPACK_CB5_CACHE: dict[tuple[str, int | None], torch.Tensor] = {}
_S4D_SHAPES_CACHE: dict[str, torch.Tensor] = {}
_S4D_LUT_F32_CACHE: dict[str, torch.Tensor] = {}
_S4D_LUT_FP16_CACHE: dict[str, torch.Tensor] = {}
_S4D_LUT_FP8_CACHE: dict[str, torch.Tensor] = {}
_SM_COUNT_CACHE: dict[int, int] = {}
_FP8_MMA_CAP_CACHE: dict[int, bool] = {}

# Signed-4D 16-Shape (S4D-2b) positive-orthant codebook (exact 2.00 bpw):
#   byte = (sign_bits << 4) | shape_idx, bit (4+j)=1 iff coord j < 0.
_S4D_PARAMS: tuple[float, ...] = (
    0.3606643,  # a0: orbit 0 (1)
    0.4364638,  # b0: orbit 1 low
    1.1860672,  # b1: orbit 1 spike (4)
    0.5284678,  # c0: orbit 2 low
    1.4812199,  # c1: orbit 2 double spike (6)
    0.5920911,  # d0: orbit 3 low
    2.3034594,  # d1: orbit 3 tall spike (4)
    1.4932555,  # e0: orbit 4 outer shell (1)
)
_R_CAST_CACHE: dict[
    tuple[int, str, torch.dtype],
    tuple[weakref.ReferenceType[torch.Tensor], torch.Tensor],
] = {}
_R_T_CAST_CACHE: dict[
    tuple[int, str, torch.dtype],
    tuple[weakref.ReferenceType[torch.Tensor], torch.Tensor],
] = {}


def _cast_r(R: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if R.device == device and R.dtype == dtype:
        return R
    key = (id(R), str(device), dtype)
    entry = _R_CAST_CACHE.get(key)
    if entry is not None and entry[0]() is R:
        return entry[1]
    out = R.to(device=device, dtype=dtype).contiguous()
    if len(_R_CAST_CACHE) >= 128:
        _R_CAST_CACHE.clear()
    _R_CAST_CACHE[key] = (weakref.ref(R), out)
    return out


def _cast_r_t(
    R: torch.Tensor, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    key = (id(R), str(device), dtype)
    entry = _R_T_CAST_CACHE.get(key)
    if entry is not None and entry[0]() is R:
        return entry[1]
    out = R.to(device=device, dtype=dtype).T.contiguous()
    if len(_R_T_CAST_CACHE) >= 128:
        _R_T_CAST_CACHE.clear()
    _R_T_CAST_CACHE[key] = (weakref.ref(R), out)
    return out


_ATTN_LAYER_TYPES = frozenset(
    {"full_attention", "attention", "sliding_attention", "swa"}
)


@dataclass(frozen=True)
class ManifoldPreset:
    name: str
    k_bits: int
    v_bits: int
    v_use_proj_exact: bool = False
    use_s4d: bool = False


MANIFOLD_PRESETS: dict[str, ManifoldPreset] = {
    "manifold_2b2b": ManifoldPreset("manifold_2b2b", k_bits=2, v_bits=2),
    "manifold_s4d_2b2b": ManifoldPreset(
        "manifold_s4d_2b2b", k_bits=2, v_bits=2, use_s4d=True
    ),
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
        return replace(preset, v_use_proj_exact=True)
    return preset


def dc_subblock_size(block_size: int) -> int:
    for cand in (64, 32, 16):
        if block_size >= cand and block_size % cand == 0:
            return cand
    return block_size


def subblock_layout(
    head_dim: int, preset: ManifoldPreset, sub_blk: int = 64
) -> dict[str, tuple[int, int]]:
    if head_dim % 8 != 0:
        raise ValueError(f"ManifoldKV requires head_dim % 8 == 0, got {head_dim}")
    kp, vp = (head_dim * preset.k_bits) // 8, (head_dim * preset.v_bits) // 8
    o = 0
    out: dict[str, tuple[int, int]] = {}
    for name, sz in (
        ("k_codes", sub_blk * kp),
        ("v_codes", sub_blk * vp),
        ("k_sc", sub_blk * 2),
        ("v_sc", sub_blk * 2),
        ("k_mu", head_dim * 2),
        ("v_mu", head_dim * 2),
    ):
        out[name] = (o, o + sz)
        o += sz
    return out


def slot_size(head_dim: int, preset: ManifoldPreset | str, block_size: int = 64) -> int:
    if isinstance(preset, str):
        preset = get_manifold_preset(preset)
    sub_blk = dc_subblock_size(block_size)
    raw = subblock_layout(head_dim, preset, sub_blk=sub_blk)["v_mu"][1]
    return (((raw + sub_blk - 1) // sub_blk + 3) // 4) * 4


def pack_scale_gate_u16(sc: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    sc_f16 = sc.abs().clamp(0.0, 65504.0).to(torch.float16).contiguous()
    sc_i32 = sc_f16.view(torch.int16).to(torch.int32) & 0x7FFF
    return (sc_i32 | (gate.to(torch.int32) << 15)).to(torch.int16).view(torch.uint16)


def unpack_scale_gate_u16(u16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ui = u16.contiguous().view(torch.int16).to(torch.int32)
    gate = ((ui >> 15) & 1).to(torch.float32)
    return (ui & 0x7FFF).to(torch.int16).view(torch.float16).float(), gate


def get_lloyd_max_codebook(
    bits: int, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = torch.device(device)
    key = (bits, str(dev))
    if key in _LM_CACHE:
        return _LM_CACHE[key]
    if bits not in _POS_CB:
        raise ValueError(f"Unsupported ManifoldKV bit-width {bits}; expected 2, 4, 5")
    pos = _POS_CB[bits]
    vals = tuple(-x for x in reversed(pos)) + pos
    c = torch.tensor(vals, device=dev, dtype=torch.float32)
    res = (c, 0.5 * (c[:-1] + c[1:]))
    _LM_CACHE[key] = res
    return res


def get_lloyd_max_5b_pos(
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    cb, _ = get_lloyd_max_codebook(5, device)
    cb_pos = cb[16:].contiguous()
    return cb_pos, (0.5 * (cb_pos[:-1] + cb_pos[1:])).contiguous()


def _get_unpack_cb_f32(bits: int, device: torch.device) -> torch.Tensor:
    if bits != 5:
        return get_lloyd_max_codebook(bits, device)[0]
    key = (device.type, device.index)
    cb = _UNPACK_CB5_CACHE.get(key)
    if cb is None:
        cb_pos, _ = get_lloyd_max_5b_pos(device)
        cb = torch.cat([cb_pos, -cb_pos], dim=0).contiguous()
        _UNPACK_CB5_CACHE[key] = cb
    return cb


def _get_cb_fp16(bits: int, device: torch.device) -> torch.Tensor:
    key = (bits, str(device))
    t = _CB_FP16_CACHE.get(key)
    if t is None:
        t = _get_unpack_cb_f32(bits, device).to(torch.float16).contiguous()
        _CB_FP16_CACHE[key] = t
    return t


def _get_cb_fp8(bits: int, device: torch.device) -> torch.Tensor:
    key = (bits, str(device))
    t = _CB_FP8_CACHE.get(key)
    if t is None:
        t = _get_unpack_cb_f32(bits, device).to(torch.float8_e4m3fn).contiguous()
        _CB_FP8_CACHE[key] = t
    return t


def _get_s4d_shapes_f32(device: torch.device) -> torch.Tensor:
    key = str(device)
    t = _S4D_SHAPES_CACHE.get(key)
    if t is None:
        a0, b0, b1, c0, c1, d0, d1, e0 = _S4D_PARAMS
        t = torch.tensor(
            [
                [a0, a0, a0, a0],
                [b1, b0, b0, b0],
                [b0, b1, b0, b0],
                [b0, b0, b1, b0],
                [b0, b0, b0, b1],
                [c1, c1, c0, c0],
                [c1, c0, c1, c0],
                [c1, c0, c0, c1],
                [c0, c1, c1, c0],
                [c0, c1, c0, c1],
                [c0, c0, c1, c1],
                [d1, d0, d0, d0],
                [d0, d1, d0, d0],
                [d0, d0, d1, d0],
                [d0, d0, d0, d1],
                [e0, e0, e0, e0],
            ],
            device=device,
            dtype=torch.float32,
        ).contiguous()
        _S4D_SHAPES_CACHE[key] = t
    return t


def _get_s4d_lut_f32(device: torch.device) -> torch.Tensor:
    key = str(device)
    t = _S4D_LUT_F32_CACHE.get(key)
    if t is None:
        shapes = _get_s4d_shapes_f32(device)
        b = torch.arange(256, device=device, dtype=torch.int64)
        shape_idx = b & 15
        sgn = torch.stack(
            [
                torch.where(((b >> (4 + j)) & 1) == 1, -1.0, 1.0)
                for j in range(4)
            ],
            dim=-1,
        )
        t = (sgn * shapes[shape_idx]).contiguous()
        _S4D_LUT_F32_CACHE[key] = t
    return t


def _get_s4d_lut_fp16(device: torch.device) -> torch.Tensor:
    key = str(device)
    t = _S4D_LUT_FP16_CACHE.get(key)
    if t is None:
        t = _get_s4d_lut_f32(device).to(torch.float16).contiguous()
        _S4D_LUT_FP16_CACHE[key] = t
    return t


def _get_s4d_lut_fp8(device: torch.device) -> torch.Tensor:
    key = str(device)
    t = _S4D_LUT_FP8_CACHE.get(key)
    if t is None:
        t = _get_s4d_lut_f32(device).to(torch.float8_e4m3fn).contiguous()
        _S4D_LUT_FP8_CACHE[key] = t
    return t


def s4d_encode_4d(x_norm: torch.Tensor) -> torch.Tensor:
    """Encode `(..., D)` unit-RMS tensor into `(..., D // 4)` uint8 S4D-2b codes."""
    *lead, D = x_norm.shape
    xf = x_norm.float().reshape(*lead, D // 4, 4)
    shapes = _get_s4d_shapes_f32(xf.device)
    shapes_sq = shapes.square().sum(dim=-1)
    dist = shapes_sq - 2.0 * torch.matmul(xf.abs(), shapes.T)
    shape_idx = dist.argmin(dim=-1)
    neg = (xf < 0.0).to(torch.int64)
    sign_bits = (
        neg[..., 0] | (neg[..., 1] << 1) | (neg[..., 2] << 2) | (neg[..., 3] << 3)
    )
    return ((sign_bits << 4) | shape_idx).to(torch.uint8).contiguous()


def s4d_decode_4d(packed: torch.Tensor) -> torch.Tensor:
    """Decode `(..., D // 4)` uint8 S4D-2b codes into `(..., D)` float32."""
    lut = _get_s4d_lut_f32(packed.device)
    vals = lut[packed.to(torch.int64)]
    return vals.reshape(*packed.shape[:-1], packed.shape[-1] * 4)


def _get_num_sms(device: torch.device) -> int:
    if device.type != "cuda":
        return 0
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sms = _SM_COUNT_CACHE.get(idx)
    if sms is None:
        sms = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = sms
    return sms


def _supports_fp8_mma(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    if os.environ.get("VLLM_MANIFOLD_DISABLE_FP8_MMA", "").strip() in (
        "1",
        "true",
        "yes",
    ):
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cap = _FP8_MMA_CAP_CACHE.get(idx)
    if cap is None:
        major, minor = torch.cuda.get_device_capability(idx)
        cap = (major, minor) >= (8, 9) and hasattr(torch, "float8_e4m3fn")
        _FP8_MMA_CAP_CACHE[idx] = cap
    return cap


def build_rht_matrix(
    head_dim: int, device: torch.device | str, seed: int = 1337
) -> torch.Tensor:
    if head_dim <= 0 or (head_dim & (head_dim - 1)) != 0:
        raise ValueError(f"ManifoldKV requires power-of-two head_dim, got {head_dim}")
    g = torch.Generator(device="cpu").manual_seed(seed + head_dim)
    Q, R = torch.linalg.qr(
        torch.randn((head_dim, head_dim), generator=g, dtype=torch.float64)
    )
    signs = torch.sign(torch.diag(R))
    signs[signs == 0] = 1.0
    return (
        (Q * signs.unsqueeze(0))
        .to(device=torch.device(device), dtype=torch.float32)
        .contiguous()
    )


def _rope_pair_rms(g: torch.Tensor, rotary_dim: int) -> torch.Tensor:
    gf = g.detach().float()
    out = gf.abs().clone()
    if rotary_dim > 0:
        half = rotary_dim // 2
        bar = torch.sqrt(0.5 * (gf[:half] ** 2 + gf[half:rotary_dim] ** 2))
        out[:half] = bar
        out[half:rotary_dim] = bar
    return out


def compute_postrope_cs_precond(
    k_norm_w: torch.Tensor, q_norm_w: torch.Tensor, rotary_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    bar_gk = _rope_pair_rms(k_norm_w, rotary_dim)
    bar_gq = _rope_pair_rms(q_norm_w, rotary_dim)
    d_q = torch.sqrt(bar_gk.clamp_min(1e-6) / bar_gq.clamp_min(1e-6)).clamp(0.25, 4.0)
    return d_q, torch.where(bar_gk > 1e-8, 1.0 / d_q, torch.zeros_like(d_q))


def _detect_hybrid_attention_model(model: torch.nn.Module) -> bool:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return False
    layer_types = getattr(cfg, "layer_types", None)
    if isinstance(layer_types, (list, tuple)) and layer_types:
        uniq = {str(t).lower() for t in layer_types}
        if any(t in _ATTN_LAYER_TYPES for t in uniq) and any(
            t not in _ATTN_LAYER_TYPES for t in uniq
        ):
            return True
    return bool(getattr(cfg, "hybrid_override_pattern", None))


def attach_manifold_qk_norm_weights(model: torch.nn.Module) -> int:
    is_hybrid = _detect_hybrid_attention_model(model)
    attached = 0
    for mod in model.modules():
        attn = getattr(mod, "attn", None)
        if attn is None:
            continue
        if is_hybrid:
            attn._mkv_is_hybrid = True
        k_norm, q_norm = getattr(mod, "k_norm", None), getattr(mod, "q_norm", None)
        kw = getattr(k_norm, "weight", None) if k_norm is not None else None
        qw = getattr(q_norm, "weight", None) if q_norm is not None else None
        if kw is None or qw is None:
            continue
        D = getattr(attn, "head_size", kw.numel())
        if kw.numel() != D or qw.numel() != D:
            continue
        rot_emb = getattr(mod, "rotary_emb", None)
        rot_dim = getattr(rot_emb, "rotary_dim", D) if rot_emb is not None else D
        attn._mkv_qk_norm = (kw.detach(), qw.detach(), int(rot_dim))
        attached += 1
    return attached


def pack_bits(codes: torch.Tensor, bits: int) -> torch.Tensor:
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
        mag = torch.where(is_neg, 15 - c, c - 16).to(torch.uint8)
        mg = mag.reshape(*lead, D // 2, 2)
        mag4 = (mg[..., 0] | (mg[..., 1] << 4)).contiguous()
        sg = is_neg.to(torch.uint8).reshape(*lead, D // 8, 8)
        sgn1 = torch.zeros_like(sg[..., 0])
        for i in range(8):
            sgn1 |= sg[..., i] << i
        return torch.cat([mag4, sgn1], dim=-1).contiguous()
    raise ValueError(f"Unsupported bit-width {bits}; expected 2, 4, or 5")


def unpack_bits(packed: torch.Tensor, bits: int, D: int) -> torch.Tensor:
    p = packed.to(torch.uint8)
    *lead, _ = p.shape
    if bits == 2:
        return (
            torch.stack([(p >> (2 * i)) & 3 for i in range(4)], dim=-1)
            .reshape(*lead, D)
            .to(torch.long)
        )
    if bits == 4:
        return (
            torch.stack([p & 0x0F, (p >> 4) & 0x0F], dim=-1)
            .reshape(*lead, D)
            .to(torch.long)
        )
    if bits == 5:
        half_d = D // 2
        mag4, sgn1 = p[..., :half_d], p[..., half_d : half_d + (D // 8)]
        mag = (
            torch.stack([mag4 & 0x0F, (mag4 >> 4) & 0x0F], dim=-1)
            .reshape(*lead, D)
            .to(torch.long)
        )
        is_neg = (
            torch.stack([(sgn1 >> i) & 1 for i in range(8)], dim=-1)
            .reshape(*lead, D)
            .to(torch.bool)
        )
        return torch.where(is_neg, 15 - mag, 16 + mag)
    raise ValueError(f"Unsupported bit-width {bits}; expected 2, 4, or 5")


def compute_bp_tail_layout(
    block_size: int, slot_bytes: int, head_dim: int
) -> tuple[int, int]:
    if block_size < TAIL_SUB_BLK or slot_bytes <= 0 or head_dim <= 0:
        return 0, 0
    toks_per_blk = (int(block_size) * int(slot_bytes)) // (4 * int(head_dim))
    if toks_per_blk <= 0:
        return 0, 0
    k_tail = (TAIL_SUB_BLK + toks_per_blk - 1) // toks_per_blk
    return min(MAX_BP_TAIL_BLOCKS, k_tail), toks_per_blk


def _kv_as_bf16_blocks(kv_cache: torch.Tensor) -> torch.Tensor:
    """View `(num_blocks, block_size, Hk, ss)` uint8 (including padded hybrid
    inter-block `stride(0)`) as 2D `(num_blocks, blk_bytes // 2)` bfloat16."""
    num_blocks, block_size, Hk, ss = kv_cache.shape
    blk_bytes = block_size * Hk * ss
    return torch.as_strided(
        kv_cache,
        size=(num_blocks, blk_bytes),
        stride=(kv_cache.stride(0), 1),
    ).view(torch.bfloat16)


def _bp_tail_copy(
    kv_cache: torch.Tensor,
    tail_blk_row: torch.Tensor,
    start_t: int,
    n: int,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    toks_per_blk: int,
    write: bool,
) -> bool:
    if n <= 0 or toks_per_blk <= 0:
        return False
    num_blocks = kv_cache.shape[0]
    Hk, D = k_buf.shape[1], k_buf.shape[2]
    kv_flat = _kv_as_bf16_blocks(kv_cache)
    blks = tail_blk_row.tolist()
    tok_elems = 2 * Hk * D
    cur = 0
    while cur < n:
        t = start_t + cur
        bi, off = divmod(t, toks_per_blk)
        if bi >= len(blks):
            return False
        phys = int(blks[bi])
        if phys <= 0 or phys >= num_blocks:
            return False
        take = min(n - cur, toks_per_blk - off)
        view = kv_flat[phys, off * tok_elems : (off + take) * tok_elems].view(
            take, 2, Hk, D
        )
        if write:
            view[:, 0].copy_(k_buf[cur : cur + take])
            view[:, 1].copy_(v_buf[cur : cur + take])
        else:
            k_buf[cur : cur + take].copy_(view[:, 0])
            v_buf[cur : cur + take].copy_(view[:, 1])
        cur += take
    return True


def bp_tail_write_slice(
    kv_cache: torch.Tensor,
    tail_blk_row: torch.Tensor,
    start_t: int,
    k_slice: torch.Tensor,
    v_slice: torch.Tensor,
    toks_per_blk: int,
) -> None:
    _bp_tail_copy(
        kv_cache,
        tail_blk_row,
        start_t,
        k_slice.shape[0],
        k_slice,
        v_slice,
        toks_per_blk,
        True,
    )


def bp_tail_read_slice(
    kv_cache: torch.Tensor,
    tail_blk_row: torch.Tensor,
    start_t: int,
    end_t: int,
    k_dst: torch.Tensor,
    v_dst: torch.Tensor,
    toks_per_blk: int,
) -> bool:
    return _bp_tail_copy(
        kv_cache,
        tail_blk_row,
        start_t,
        end_t - start_t,
        k_dst,
        v_dst,
        toks_per_blk,
        False,
    )


def _is_graph_capturing(device: torch.device) -> bool:
    if device.type == "cuda":
        return torch.cuda.is_current_stream_capturing()
    if device.type == "xpu":
        fn = getattr(torch.xpu, "is_current_stream_capturing", None)
        return bool(fn()) if fn is not None else False
    return False


def as_planar_subblocks(kv_cache: torch.Tensor, sub_blk: int) -> torch.Tensor:
    num_blocks, block_size, Hk, ss = kv_cache.shape
    if (
        kv_cache.stride(3) != 1
        or kv_cache.stride(2) != ss
        or kv_cache.stride(1) != Hk * ss
    ):
        raise ValueError(
            f"ManifoldKV requires block-local contiguous (N, H, C) layout, "
            f"got shape={tuple(kv_cache.shape)} strides={kv_cache.stride()}"
        )
    if kv_cache.stride(0) < block_size * Hk * ss:
        raise ValueError(
            f"ManifoldKV block stride {kv_cache.stride(0)} < dense page "
            f"{block_size * Hk * ss}"
        )
    sub_bytes = sub_blk * ss
    return torch.as_strided(
        kv_cache,
        size=(num_blocks, block_size // sub_blk, Hk, sub_bytes),
        stride=(kv_cache.stride(0), Hk * sub_bytes, sub_bytes, 1),
    )


def _choose_num_splits(
    B: int,
    Hk: int,
    max_seq_len: int,
    tile_t: int,
    is_xpu: bool = False,
    num_sms: int = 0,
) -> int:
    n_tiles = max(1, (max_seq_len + tile_t - 1) // tile_t)
    if n_tiles <= 2:
        return 1
    target = 512 if is_xpu else max(256, 4 * num_sms)
    if B * Hk >= target:
        return 1
    cap = 64 if max_seq_len >= 65536 else 32
    ns = min(cap, max(1, target // max(1, B * Hk)), n_tiles)
    return 1 << (ns.bit_length() - 1)


if HAVE_TRITON:

    @triton.jit
    def _pack_sc_gate_i16(sc_f32, gate_u8):
        sc_pos = tl.minimum(tl.maximum(tl.abs(sc_f32), 0.0), 65504.0).to(tl.float16)
        sc_bits = sc_pos.to(tl.int16, bitcast=True).to(tl.int32) & 0x7FFF
        return (sc_bits | ((gate_u8.to(tl.int32) & 1) << 15)).to(tl.int16)

    @triton.jit
    def _decode_sc_gate_i16(raw_i16):
        ui = raw_i16.to(tl.int32)
        gate = ((ui >> 15) & 1).to(tl.float32)
        return (ui & 0x7FFF).to(tl.int16).to(tl.float16, bitcast=True).to(
            tl.float32
        ), gate

    @triton.jit
    def _bsearch_4b(z, thr_ptr):
        t0, t1, t2, t3 = (
            tl.load(thr_ptr + 0),
            tl.load(thr_ptr + 1),
            tl.load(thr_ptr + 2),
            tl.load(thr_ptr + 3),
        )
        t4, t5, t6, t7 = (
            tl.load(thr_ptr + 4),
            tl.load(thr_ptr + 5),
            tl.load(thr_ptr + 6),
            tl.load(thr_ptr + 7),
        )
        t8, t9, t10, t11 = (
            tl.load(thr_ptr + 8),
            tl.load(thr_ptr + 9),
            tl.load(thr_ptr + 10),
            tl.load(thr_ptr + 11),
        )
        t12, t13, t14 = (
            tl.load(thr_ptr + 12),
            tl.load(thr_ptr + 13),
            tl.load(thr_ptr + 14),
        )
        r3 = z >= t7
        idx = tl.where(r3, 8, 0)
        r2 = z >= tl.where(r3, t11, t3)
        idx = idx + tl.where(r2, 4, 0)
        r1 = z >= tl.where(r3, tl.where(r2, t13, t9), tl.where(r2, t5, t1))
        idx = idx + tl.where(r1, 2, 0)
        t_leaf = tl.where(
            r3,
            tl.where(r2, tl.where(r1, t14, t12), tl.where(r1, t10, t8)),
            tl.where(r2, tl.where(r1, t6, t4), tl.where(r1, t2, t0)),
        )
        return idx + tl.where(z >= t_leaf, 1, 0)

    @triton.jit
    def _q2b_elem(u, inv_rms, t0, t1, t2, c0, c1, c2, c3):
        z = u * inv_rms
        q = (z >= t0).to(tl.uint32) + (z >= t1).to(tl.uint32) + (z >= t2).to(tl.uint32)
        return q, tl.where(q == 0, c0, tl.where(q == 1, c1, tl.where(q == 2, c2, c3)))

    @triton.jit
    def _s4d_quant_4(u0, u1, u2, u3, inv_rms, shapes_ptr):
        """Exact 16-shape S4D-2b encoder: 4 coords -> uint8 byte + reconstructed coords.

        Byte layout: `(sign_bits << 4) | shape_idx` (bit 4+j = 1 iff coord j < 0).
        """
        z0, z1 = u0 * inv_rms, u1 * inv_rms
        z2, z3 = u2 * inv_rms, u3 * inv_rms
        n0, n1 = z0 < 0.0, z1 < 0.0
        n2, n3 = z2 < 0.0, z3 < 0.0
        a0, a1, a2, a3 = tl.abs(z0), tl.abs(z1), tl.abs(z2), tl.abs(z3)
        best_s = tl.zeros_like(u0).to(tl.uint32)
        best_d = tl.full(u0.shape, 1e30, dtype=tl.float32)
        best_c0 = tl.zeros_like(u0)
        best_c1 = tl.zeros_like(u0)
        best_c2 = tl.zeros_like(u0)
        best_c3 = tl.zeros_like(u0)
        for s in tl.static_range(16):
            s0 = tl.load(shapes_ptr + s * 4 + 0)
            s1 = tl.load(shapes_ptr + s * 4 + 1)
            s2 = tl.load(shapes_ptr + s * 4 + 2)
            s3 = tl.load(shapes_ptr + s * 4 + 3)
            d = (
                s0 * s0
                + s1 * s1
                + s2 * s2
                + s3 * s3
                - 2.0 * (a0 * s0 + a1 * s1 + a2 * s2 + a3 * s3)
            )
            better = d < best_d
            best_d = tl.where(better, d, best_d)
            best_s = tl.where(better, s, best_s)
            best_c0 = tl.where(better, s0, best_c0)
            best_c1 = tl.where(better, s1, best_c1)
            best_c2 = tl.where(better, s2, best_c2)
            best_c3 = tl.where(better, s3, best_c3)
        sgn = (
            n0.to(tl.uint32)
            | (n1.to(tl.uint32) << 1)
            | (n2.to(tl.uint32) << 2)
            | (n3.to(tl.uint32) << 3)
        )
        code = ((sgn << 4) | best_s).to(tl.uint8)
        qv0 = tl.where(n0, -best_c0, best_c0)
        qv1 = tl.where(n1, -best_c1, best_c1)
        qv2 = tl.where(n2, -best_c2, best_c2)
        qv3 = tl.where(n3, -best_c3, best_c3)
        return code, qv0, qv1, qv2, qv3

    @triton.jit
    def _pack_u8_1d(v, OUT_D: tl.constexpr, W: tl.constexpr):
        a, b = tl.split(tl.reshape(v, ((OUT_D * (8 // W)) // 2, 2)))
        r = a | (b << W)
        if W <= 2:
            a, b = tl.split(tl.reshape(r, ((OUT_D * (4 // W)) // 2, 2)))
            r = a | (b << (2 * W))
        if W == 1:
            a, b = tl.split(tl.reshape(r, (OUT_D, 2)))
            r = a | (b << 4)
        return r.to(tl.uint8)

    @triton.jit
    def _quant_pack_2d(
        x_ptr,
        tok_idx,
        stride_n,
        pid_h,
        stride_h,
        mu_ptr,
        sub_base,
        offs_t,
        cb_ptr,
        thr_ptr,
        CODES_OFF: tl.constexpr,
        SC_OFF: tl.constexpr,
        TILE_T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        BP_TAIL_MODE: tl.constexpr = False,
        TAIL_BLK_PTR=None,
        PID_B=0,
        STRIDE_TBT: tl.constexpr = 8,
        TOKS_PER_BLK: tl.constexpr = 1,
        STRIDE_TS: tl.constexpr = 0,
        STRIDE_TT: tl.constexpr = 0,
        STRIDE_TH: tl.constexpr = 0,
        V_OFFSET: tl.constexpr = 0,
        IS_S4D: tl.constexpr = False,
    ):
        if BP_TAIL_MODE:
            tb_i = offs_t // TOKS_PER_BLK
            tb_off = offs_t - tb_i * TOKS_PER_BLK
            t_phys = tl.load(TAIL_BLK_PTR + PID_B * STRIDE_TBT + tb_i).to(tl.int64)
            row_base = (
                x_ptr
                + t_phys[:, None] * STRIDE_TS
                + tb_off[:, None] * STRIDE_TT
                + pid_h * STRIDE_TH
                + V_OFFSET
            )
        else:
            row_base = x_ptr + tok_idx[:, None] * stride_n + pid_h * stride_h

        if BITS == 2:
            PACK2: tl.constexpr = HEAD_DIM // 4
            op = tl.arange(0, PACK2)
            x0 = tl.load(row_base + op[None, :] * 4 + 0).to(tl.float32)
            x1 = tl.load(row_base + op[None, :] * 4 + 1).to(tl.float32)
            x2 = tl.load(row_base + op[None, :] * 4 + 2).to(tl.float32)
            x3 = tl.load(row_base + op[None, :] * 4 + 3).to(tl.float32)
            x_sq = tl.sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3, axis=1)
            d0 = x0 - tl.load(mu_ptr + op * 4 + 0).to(tl.float32)[None, :]
            d1 = x1 - tl.load(mu_ptr + op * 4 + 1).to(tl.float32)[None, :]
            d2 = x2 - tl.load(mu_ptr + op * 4 + 2).to(tl.float32)[None, :]
            d3 = x3 - tl.load(mu_ptr + op * 4 + 3).to(tl.float32)[None, :]
            d_sq = tl.sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3, axis=1)
            g = d_sq < x_sq
            u0, u1 = tl.where(g[:, None], d0, x0), tl.where(g[:, None], d1, x1)
            u2, u3 = tl.where(g[:, None], d2, x2), tl.where(g[:, None], d3, x3)
            u_sq = tl.where(g, d_sq, x_sq)
            inv_rms = (1.0 / tl.sqrt(u_sq / HEAD_DIM + 1e-12))[:, None]
            if IS_S4D:
                packed_b, qv0, qv1, qv2, qv3 = _s4d_quant_4(
                    u0, u1, u2, u3, inv_rms, cb_ptr
                )
            else:
                t0, t1, t2 = (
                    tl.load(thr_ptr + 0),
                    tl.load(thr_ptr + 1),
                    tl.load(thr_ptr + 2),
                )
                c0, c1, c2, c3 = (
                    tl.load(cb_ptr + 0),
                    tl.load(cb_ptr + 1),
                    tl.load(cb_ptr + 2),
                    tl.load(cb_ptr + 3),
                )
                q0, qv0 = _q2b_elem(u0, inv_rms, t0, t1, t2, c0, c1, c2, c3)
                q1, qv1 = _q2b_elem(u1, inv_rms, t0, t1, t2, c0, c1, c2, c3)
                q2, qv2 = _q2b_elem(u2, inv_rms, t0, t1, t2, c0, c1, c2, c3)
                q3, qv3 = _q2b_elem(u3, inv_rms, t0, t1, t2, c0, c1, c2, c3)
                packed_b = (q0 | (q1 << 2) | (q2 << 4) | (q3 << 6)).to(tl.uint8)
            num = tl.sum(u0 * qv0 + u1 * qv1 + u2 * qv2 + u3 * qv3, axis=1)
            if USE_PROJ_EXACT:
                sc = tl.where(num > 1e-12, u_sq / (num + 1e-12), 0.0)
            else:
                den = (
                    tl.sum(qv0 * qv0 + qv1 * qv1 + qv2 * qv2 + qv3 * qv3, axis=1)
                    + 1e-12
                )
                sc = num / den
            tl.store(
                sub_base + CODES_OFF + offs_t[:, None] * PACK2 + op[None, :],
                packed_b,
            )
        else:
            HALF_D: tl.constexpr = HEAD_DIM // 2
            op = tl.arange(0, HALF_D)
            x0 = tl.load(row_base + op[None, :] * 2 + 0).to(tl.float32)
            x1 = tl.load(row_base + op[None, :] * 2 + 1).to(tl.float32)
            x_sq = tl.sum(x0 * x0 + x1 * x1, axis=1)
            d0 = x0 - tl.load(mu_ptr + op * 2 + 0).to(tl.float32)[None, :]
            d1 = x1 - tl.load(mu_ptr + op * 2 + 1).to(tl.float32)[None, :]
            d_sq = tl.sum(d0 * d0 + d1 * d1, axis=1)
            g = d_sq < x_sq
            u0, u1 = tl.where(g[:, None], d0, x0), tl.where(g[:, None], d1, x1)
            u_sq = tl.where(g, d_sq, x_sq)
            inv_rms = (1.0 / tl.sqrt(u_sq / HEAD_DIM + 1e-12))[:, None]
            if BITS == 4:
                q0 = _bsearch_4b(u0 * inv_rms, thr_ptr).to(tl.uint32)
                q1 = _bsearch_4b(u1 * inv_rms, thr_ptr).to(tl.uint32)
                qv0, qv1 = tl.load(cb_ptr + q0), tl.load(cb_ptr + q1)
                tl.store(
                    sub_base + CODES_OFF + offs_t[:, None] * HALF_D + op[None, :],
                    (q0 | (q1 << 4)).to(tl.uint8),
                )
            else:
                N_GRP: tl.constexpr = HEAD_DIM // 8
                PACK5: tl.constexpr = (HEAD_DIM * 5) // 8
                s0, s1 = (u0 < 0.0).to(tl.uint32), (u1 < 0.0).to(tl.uint32)
                m0 = _bsearch_4b(tl.abs(u0) * inv_rms, thr_ptr).to(tl.uint32)
                m1 = _bsearch_4b(tl.abs(u1) * inv_rms, thr_ptr).to(tl.uint32)
                qv0 = tl.where(s0 != 0, -tl.load(cb_ptr + m0), tl.load(cb_ptr + m0))
                qv1 = tl.where(s1 != 0, -tl.load(cb_ptr + m1), tl.load(cb_ptr + m1))
                dst = sub_base + CODES_OFF + offs_t[:, None] * PACK5
                tl.store(dst + op[None, :], (m0 | (m1 << 4)).to(tl.uint8))
                sa, sb = tl.split(tl.reshape(s0 | (s1 << 1), (TILE_T, N_GRP * 2, 2)))
                sc_, sd_ = tl.split(tl.reshape(sa | (sb << 2), (TILE_T, N_GRP, 2)))
                tl.store(
                    dst + HALF_D + tl.arange(0, N_GRP)[None, :],
                    (sc_ | (sd_ << 4)).to(tl.uint8),
                )
            num = tl.sum(u0 * qv0 + u1 * qv1, axis=1)
            sc = (
                tl.where(num > 1e-12, u_sq / (num + 1e-12), 0.0)
                if USE_PROJ_EXACT
                else num / (tl.sum(qv0 * qv0 + qv1 * qv1, axis=1) + 1e-12)
            )
        tl.store(
            (sub_base + SC_OFF).to(tl.pointer_type(tl.int16)) + offs_t,
            _pack_sc_gate_i16(sc, g.to(tl.uint8)),
        )

    @triton.jit
    def _quant_pack_1d(
        x_ptr,
        row_off,
        g_u8,
        sub_base,
        off_t,
        cb_ptr,
        thr_ptr,
        CODES_OFF: tl.constexpr,
        SC_OFF: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        IS_S4D: tl.constexpr = False,
    ):
        PACK2: tl.constexpr = HEAD_DIM // 4
        if BITS == 2 and IS_S4D:
            op = tl.arange(0, PACK2)
            x0 = tl.load(x_ptr + row_off + op * 4 + 0).to(tl.float32)
            x1 = tl.load(x_ptr + row_off + op * 4 + 1).to(tl.float32)
            x2 = tl.load(x_ptr + row_off + op * 4 + 2).to(tl.float32)
            x3 = tl.load(x_ptr + row_off + op * 4 + 3).to(tl.float32)
            x_sq = tl.sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3, axis=0)
            inv_rms = 1.0 / tl.sqrt(x_sq / HEAD_DIM + 1e-12)
            packed_b, qv0, qv1, qv2, qv3 = _s4d_quant_4(
                x0, x1, x2, x3, inv_rms, cb_ptr
            )
            tl.store(sub_base + CODES_OFF + off_t * PACK2 + op, packed_b)
            num = tl.sum(x0 * qv0 + x1 * qv1 + x2 * qv2 + x3 * qv3, axis=0)
            sc = (
                tl.where(num > 1e-12, x_sq / (num + 1e-12), 0.0)
                if USE_PROJ_EXACT
                else num
                / (
                    tl.sum(qv0 * qv0 + qv1 * qv1 + qv2 * qv2 + qv3 * qv3, axis=0)
                    + 1e-12
                )
            )
            tl.store(
                (sub_base + SC_OFF + off_t * 2).to(tl.pointer_type(tl.int16)),
                _pack_sc_gate_i16(sc, g_u8),
            )
        else:
            x = tl.load(x_ptr + row_off + tl.arange(0, HEAD_DIM)).to(tl.float32)
            x_sq = tl.sum(x * x, axis=0)
            inv_rms = 1.0 / tl.sqrt(x_sq / HEAD_DIM + 1e-12)
            if BITS == 2:
                t0, t1, t2 = (
                    tl.load(thr_ptr + 0),
                    tl.load(thr_ptr + 1),
                    tl.load(thr_ptr + 2),
                )
                c0, c1, c2, c3 = (
                    tl.load(cb_ptr + 0),
                    tl.load(cb_ptr + 1),
                    tl.load(cb_ptr + 2),
                    tl.load(cb_ptr + 3),
                )
                q, qv = _q2b_elem(x, inv_rms, t0, t1, t2, c0, c1, c2, c3)
                tl.store(
                    sub_base + CODES_OFF + off_t * PACK2 + tl.arange(0, PACK2),
                    _pack_u8_1d(q, PACK2, 2),
                )
            elif BITS == 4:
                q = _bsearch_4b(x * inv_rms, thr_ptr).to(tl.uint32)
                qv = tl.load(cb_ptr + q)
                PACK4: tl.constexpr = HEAD_DIM // 2
                tl.store(
                    sub_base + CODES_OFF + off_t * PACK4 + tl.arange(0, PACK4),
                    _pack_u8_1d(q, PACK4, 4),
                )
            else:
                s = (x < 0.0).to(tl.uint32)
                m = _bsearch_4b(tl.abs(x) * inv_rms, thr_ptr).to(tl.uint32)
                qv_abs = tl.load(cb_ptr + m)
                qv = tl.where(s != 0, -qv_abs, qv_abs)
                HALF_D: tl.constexpr = HEAD_DIM // 2
                N_GRP: tl.constexpr = HEAD_DIM // 8
                PACK5: tl.constexpr = (HEAD_DIM * 5) // 8
                dst = sub_base + CODES_OFF + off_t * PACK5
                tl.store(dst + tl.arange(0, HALF_D), _pack_u8_1d(m, HALF_D, 4))
                tl.store(dst + HALF_D + tl.arange(0, N_GRP), _pack_u8_1d(s, N_GRP, 1))
            num = tl.sum(x * qv, axis=0)
            sc = (
                tl.where(num > 1e-12, x_sq / (num + 1e-12), 0.0)
                if USE_PROJ_EXACT
                else num / (tl.sum(qv * qv, axis=0) + 1e-12)
            )
            tl.store(
                (sub_base + SC_OFF + off_t * 2).to(tl.pointer_type(tl.int16)),
                _pack_sc_gate_i16(sc, g_u8),
            )

    @triton.jit
    def _unpack_codes_2d(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        valid,
        cb_ptr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        IS_S4D: tl.constexpr = False,
    ):
        PACK2: tl.constexpr = HEAD_DIM // 4
        if BITS == 2 and IS_S4D:
            b = tl.load(
                sub_base
                + CODES_OFF
                + (sub_off0 + offs_t[:, None]) * PACK2
                + tl.arange(0, PACK2)[None, :],
                mask=valid[:, None],
                other=0,
            ).to(tl.int32)
            v0 = tl.load(cb_ptr + b * 4 + 0)
            v1 = tl.load(cb_ptr + b * 4 + 1)
            v2 = tl.load(cb_ptr + b * 4 + 2)
            v3 = tl.load(cb_ptr + b * 4 + 3)
            return tl.interleave(tl.interleave(v0, v2), tl.interleave(v1, v3))
        if BITS == 2:
            c0, c1, c2, c3 = (
                tl.load(cb_ptr + 0),
                tl.load(cb_ptr + 1),
                tl.load(cb_ptr + 2),
                tl.load(cb_ptr + 3),
            )
            b = tl.load(
                sub_base
                + CODES_OFF
                + (sub_off0 + offs_t[:, None]) * PACK2
                + tl.arange(0, PACK2)[None, :],
                mask=valid[:, None],
                other=0,
            ).to(tl.int32)
            q0, q1, q2, q3 = b & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3
            v0 = tl.where(q0 == 0, c0, tl.where(q0 == 1, c1, tl.where(q0 == 2, c2, c3)))
            v1 = tl.where(q1 == 0, c0, tl.where(q1 == 1, c1, tl.where(q1 == 2, c2, c3)))
            v2 = tl.where(q2 == 0, c0, tl.where(q2 == 1, c1, tl.where(q2 == 2, c2, c3)))
            v3 = tl.where(q3 == 0, c0, tl.where(q3 == 1, c1, tl.where(q3 == 2, c2, c3)))
            return tl.interleave(tl.interleave(v0, v2), tl.interleave(v1, v3))
        if BITS == 4:
            PACK4: tl.constexpr = HEAD_DIM // 2
            b = tl.load(
                sub_base
                + CODES_OFF
                + (sub_off0 + offs_t[:, None]) * PACK4
                + tl.arange(0, PACK4)[None, :],
                mask=valid[:, None],
                other=0,
            ).to(tl.int32)
            return tl.interleave(
                tl.load(cb_ptr + (b & 0x0F)), tl.load(cb_ptr + ((b >> 4) & 0x0F))
            )
        HALF_D: tl.constexpr = HEAD_DIM // 2
        PACK5: tl.constexpr = (HEAD_DIM * 5) // 8
        op = tl.arange(0, HALF_D)
        tbase = sub_base + CODES_OFF + (sub_off0 + offs_t[:, None]) * PACK5
        b = tl.load(tbase + op[None, :], mask=valid[:, None], other=0).to(tl.int32)
        sb = tl.load(
            tbase + HALF_D + (op >> 2)[None, :], mask=valid[:, None], other=0
        ).to(tl.int32)
        sbit0 = (op & 3) * 2
        v0 = tl.load(cb_ptr + ((((sb >> sbit0[None, :]) & 1) << 4) | (b & 0x0F)))
        v1 = tl.load(
            cb_ptr + ((((sb >> (sbit0[None, :] + 1)) & 1) << 4) | ((b >> 4) & 0x0F))
        )
        return tl.interleave(v0, v1)

    @triton.jit
    def _dc_compute_mu_contig(
        k_ptr,
        v_ptr,
        sink_mask_ptr,
        sub_base,
        tok_start,
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        pid_h,
        KMU_OFF: tl.constexpr,
        VMU_OFF: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HAS_SINK_MASK: tl.constexpr,
    ):
        offs_d = tl.arange(0, HEAD_DIM)
        if HEAD_DIM >= 512 and SUB_BLK >= 16:
            TILE_M: tl.constexpr = 8
            kn_sum = 0.0
            for tb in tl.static_range(0, SUB_BLK, TILE_M):
                tok = (tok_start + tb + tl.arange(0, TILE_M)).to(tl.int64)
                kt = tl.load(
                    k_ptr
                    + tok[:, None] * stride_kn
                    + pid_h * stride_kh
                    + offs_d[None, :]
                ).to(tl.float32)
                kn_sum += tl.sum(tl.sqrt(tl.maximum(tl.sum(kt * kt, axis=1), 1e-12)))
            thr0 = 2.0 * tl.maximum(kn_sum / SUB_BLK, 1e-6)
            w0_sum = 0.0
            kn0_sum = 0.0
            if not HAS_SINK_MASK:
                for tb in tl.static_range(0, SUB_BLK, TILE_M):
                    tok = (tok_start + tb + tl.arange(0, TILE_M)).to(tl.int64)
                    kt = tl.load(
                        k_ptr
                        + tok[:, None] * stride_kn
                        + pid_h * stride_kh
                        + offs_d[None, :]
                    ).to(tl.float32)
                    kn = tl.sqrt(tl.maximum(tl.sum(kt * kt, axis=1), 1e-12))
                    w0 = tl.where(kn <= thr0, 1.0, 0.0)
                    w0_sum += tl.sum(w0)
                    kn0_sum += tl.sum(kn * w0)
            thr1 = 3.0 * tl.maximum(kn0_sum / tl.maximum(w0_sum, 1.0), 1e-6)
            k_sum = tl.zeros((HEAD_DIM,), dtype=tl.float32)
            v_sum = tl.zeros((HEAD_DIM,), dtype=tl.float32)
            cnt_sum = 0.0
            for tb in tl.static_range(0, SUB_BLK, TILE_M):
                tok = (tok_start + tb + tl.arange(0, TILE_M)).to(tl.int64)
                kt = tl.load(
                    k_ptr
                    + tok[:, None] * stride_kn
                    + pid_h * stride_kh
                    + offs_d[None, :]
                ).to(tl.float32)
                if HAS_SINK_MASK:
                    w = tl.where(tl.load(sink_mask_ptr + tok) != 0, 0.0, 1.0)
                else:
                    kn = tl.sqrt(tl.maximum(tl.sum(kt * kt, axis=1), 1e-12))
                    w = tl.where(kn <= thr1, 1.0, 0.0)
                cnt_sum += tl.sum(w)
                k_sum += tl.sum(kt * w[:, None], axis=0)
                vt = tl.load(
                    v_ptr
                    + tok[:, None] * stride_vn
                    + pid_h * stride_vh
                    + offs_d[None, :]
                ).to(tl.float32)
                v_sum += tl.sum(vt * w[:, None], axis=0)
            cnt = tl.maximum(cnt_sum, 1.0)
            tl.store(
                (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d,
                tl.maximum(tl.minimum(k_sum / cnt, 65504.0), -65504.0).to(tl.float16),
            )
            tl.store(
                (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d,
                tl.maximum(tl.minimum(v_sum / cnt, 65504.0), -65504.0).to(tl.float16),
            )
            return
        USE_SPLIT: tl.constexpr = (HEAD_DIM >= 256) and (SUB_BLK >= 32)
        if not USE_SPLIT:
            tok = (tok_start + tl.arange(0, SUB_BLK)).to(tl.int64)
            k = tl.load(
                k_ptr + tok[:, None] * stride_kn + pid_h * stride_kh + offs_d[None, :]
            ).to(tl.float32)
            if HAS_SINK_MASK:
                w = tl.where(tl.load(sink_mask_ptr + tok) != 0, 0.0, 1.0)
            else:
                kn = tl.sqrt(tl.maximum(tl.sum(k * k, axis=1), 1e-12))
                w0 = tl.where(
                    kn <= 2.0 * tl.maximum(tl.sum(kn) / SUB_BLK, 1e-6), 1.0, 0.0
                )
                m1 = tl.sum(kn * w0) / tl.maximum(tl.sum(w0), 1.0)
                w = tl.where(kn <= 3.0 * tl.maximum(m1, 1e-6), 1.0, 0.0)
            cnt = tl.maximum(tl.sum(w), 1.0)
            tl.store(
                (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d,
                tl.maximum(
                    tl.minimum(tl.sum(k * w[:, None], axis=0) / cnt, 65504.0), -65504.0
                ).to(tl.float16),
            )
            v = tl.load(
                v_ptr + tok[:, None] * stride_vn + pid_h * stride_vh + offs_d[None, :]
            ).to(tl.float32)
            tl.store(
                (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d,
                tl.maximum(
                    tl.minimum(tl.sum(v * w[:, None], axis=0) / cnt, 65504.0), -65504.0
                ).to(tl.float16),
            )
            return
        HALF_T: tl.constexpr = SUB_BLK // 2
        oh = tl.arange(0, HALF_T)
        t0, t1 = (
            (tok_start + oh).to(tl.int64),
            (tok_start + HALF_T + oh).to(tl.int64),
        )
        k0 = tl.load(
            k_ptr + t0[:, None] * stride_kn + pid_h * stride_kh + offs_d[None, :]
        ).to(tl.float32)
        k1 = tl.load(
            k_ptr + t1[:, None] * stride_kn + pid_h * stride_kh + offs_d[None, :]
        ).to(tl.float32)
        if HAS_SINK_MASK:
            w_lo = tl.where(tl.load(sink_mask_ptr + t0) != 0, 0.0, 1.0)
            w_hi = tl.where(tl.load(sink_mask_ptr + t1) != 0, 0.0, 1.0)
        else:
            kn0 = tl.sqrt(tl.maximum(tl.sum(k0 * k0, axis=1), 1e-12))
            kn1 = tl.sqrt(tl.maximum(tl.sum(k1 * k1, axis=1), 1e-12))
            thr0 = 2.0 * tl.maximum((tl.sum(kn0) + tl.sum(kn1)) / SUB_BLK, 1e-6)
            w0l, w0h = tl.where(kn0 <= thr0, 1.0, 0.0), tl.where(kn1 <= thr0, 1.0, 0.0)
            c0 = tl.maximum(tl.sum(w0l) + tl.sum(w0h), 1.0)
            thr1 = 3.0 * tl.maximum((tl.sum(kn0 * w0l) + tl.sum(kn1 * w0h)) / c0, 1e-6)
            w_lo, w_hi = (
                tl.where(kn0 <= thr1, 1.0, 0.0),
                tl.where(kn1 <= thr1, 1.0, 0.0),
            )
        cnt = tl.maximum(tl.sum(w_lo) + tl.sum(w_hi), 1.0)
        km = (
            tl.sum(k0 * w_lo[:, None], axis=0) + tl.sum(k1 * w_hi[:, None], axis=0)
        ) / cnt
        tl.store(
            (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d,
            tl.maximum(tl.minimum(km, 65504.0), -65504.0).to(tl.float16),
        )
        v0 = tl.load(
            v_ptr + t0[:, None] * stride_vn + pid_h * stride_vh + offs_d[None, :]
        ).to(tl.float32)
        v1 = tl.load(
            v_ptr + t1[:, None] * stride_vn + pid_h * stride_vh + offs_d[None, :]
        ).to(tl.float32)
        vm = (
            tl.sum(v0 * w_lo[:, None], axis=0) + tl.sum(v1 * w_hi[:, None], axis=0)
        ) / cnt
        tl.store(
            (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d,
            tl.maximum(tl.minimum(vm, 65504.0), -65504.0).to(tl.float16),
        )

    @triton.jit
    def _fused_store_side(
        src_ptr,
        stride_n,
        stride_h,
        tok_start,
        pid_h,
        sub_base,
        cb_ptr,
        thr_ptr,
        CODES_OFF: tl.constexpr,
        SC_OFF: tl.constexpr,
        MU_OFF: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        IS_S4D: tl.constexpr = False,
    ):
        mu_ptr = (sub_base + MU_OFF).to(tl.pointer_type(tl.float16))
        TILE_T: tl.constexpr = (
            4
            if (HEAD_DIM >= 512 and SUB_BLK >= 4)
            else (
                8
                if (HEAD_DIM >= 256 and SUB_BLK >= 8)
                else (16 if SUB_BLK >= 16 else SUB_BLK)
            )
        )
        for tb in tl.static_range(0, SUB_BLK, TILE_T):
            offs_t = tb + tl.arange(0, TILE_T)
            tok_idx = (tok_start + offs_t).to(tl.int64)
            _quant_pack_2d(
                src_ptr,
                tok_idx,
                stride_n,
                pid_h,
                stride_h,
                mu_ptr,
                sub_base,
                offs_t,
                cb_ptr,
                thr_ptr,
                CODES_OFF,
                SC_OFF,
                TILE_T,
                HEAD_DIM,
                BITS,
                USE_PROJ_EXACT,
                IS_S4D=IS_S4D,
            )

    @triton.jit
    def _manifold_store_fused_subblock_kernel(
        k_rot_ptr,
        v_rot_ptr,
        kv_sub_ptr,
        sub_ids_ptr,
        tok_starts_ptr,
        sink_mask_ptr,
        cb_ptr,
        thr_ptr,
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        stride_cb,
        stride_cs,
        stride_ch,
        N_SUB: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        V_USE_PROJ_EXACT: tl.constexpr,
        HAS_SINK_MASK: tl.constexpr,
        IS_S4D: tl.constexpr = False,
    ):
        PACK_D: tl.constexpr = (HEAD_DIM * BITS) // 8
        V_OFF: tl.constexpr = SUB_BLK * PACK_D
        KSC_OFF: tl.constexpr = 2 * V_OFF
        VSC_OFF: tl.constexpr = KSC_OFF + SUB_BLK * 2
        KMU_OFF: tl.constexpr = VSC_OFF + SUB_BLK * 2
        VMU_OFF: tl.constexpr = KMU_OFF + HEAD_DIM * 2
        pid_m, pid_h = tl.program_id(0), tl.program_id(1)
        sub_id = tl.load(sub_ids_ptr + pid_m).to(tl.int64)
        tok_start = tl.load(tok_starts_ptr + pid_m).to(tl.int64)
        blk = sub_id // N_SUB
        sub_base = (
            kv_sub_ptr
            + blk * stride_cb
            + (sub_id - blk * N_SUB) * stride_cs
            + pid_h * stride_ch
        )
        _dc_compute_mu_contig(
            k_rot_ptr,
            v_rot_ptr,
            sink_mask_ptr,
            sub_base,
            tok_start,
            stride_kn,
            stride_kh,
            stride_vn,
            stride_vh,
            pid_h,
            KMU_OFF,
            VMU_OFF,
            SUB_BLK,
            HEAD_DIM,
            HAS_SINK_MASK,
        )
        _fused_store_side(
            k_rot_ptr,
            stride_kn,
            stride_kh,
            tok_start,
            pid_h,
            sub_base,
            cb_ptr,
            thr_ptr,
            0,
            KSC_OFF,
            KMU_OFF,
            SUB_BLK,
            HEAD_DIM,
            BITS,
            True,
            IS_S4D=IS_S4D,
        )
        _fused_store_side(
            v_rot_ptr,
            stride_vn,
            stride_vh,
            tok_start,
            pid_h,
            sub_base,
            cb_ptr,
            thr_ptr,
            V_OFF,
            VSC_OFF,
            VMU_OFF,
            SUB_BLK,
            HEAD_DIM,
            BITS,
            V_USE_PROJ_EXACT,
            IS_S4D=IS_S4D,
        )

    @triton.jit
    def _manifold_store_planar_kernel(
        k_rot_ptr,
        v_rot_ptr,
        k_gate_ptr,
        v_gate_ptr,
        kv_sub_ptr,
        slot_mapping_ptr,
        cb_ptr,
        thr_ptr,
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        stride_gn,
        stride_gh,
        stride_cb,
        stride_cs,
        stride_ch,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        V_USE_PROJ_EXACT: tl.constexpr,
        HAS_GATES: tl.constexpr,
        IS_S4D: tl.constexpr = False,
    ):
        PACK_D: tl.constexpr = (HEAD_DIM * BITS) // 8
        V_OFF: tl.constexpr = SUB_BLK * PACK_D
        KSC_OFF: tl.constexpr = 2 * V_OFF
        VSC_OFF: tl.constexpr = KSC_OFF + SUB_BLK * 2
        pid_n, pid_h = tl.program_id(0), tl.program_id(1)
        slot = tl.load(slot_mapping_ptr + pid_n).to(tl.int64)
        if slot < 0:
            return
        phys_blk = slot // BLOCK_SIZE
        rem = slot - phys_blk * BLOCK_SIZE
        sub_in_blk = rem // SUB_BLK
        off_t = rem - sub_in_blk * SUB_BLK
        sub_base = (
            kv_sub_ptr
            + phys_blk * stride_cb
            + sub_in_blk * stride_cs
            + pid_h * stride_ch
        )
        gk = (
            tl.load(k_gate_ptr + pid_n * stride_gn + pid_h * stride_gh)
            if HAS_GATES
            else 0
        )
        gv = (
            tl.load(v_gate_ptr + pid_n * stride_gn + pid_h * stride_gh)
            if HAS_GATES
            else 0
        )
        _quant_pack_1d(
            k_rot_ptr,
            pid_n * stride_kn + pid_h * stride_kh,
            gk,
            sub_base,
            off_t,
            cb_ptr,
            thr_ptr,
            0,
            KSC_OFF,
            HEAD_DIM,
            BITS,
            True,
            IS_S4D=IS_S4D,
        )
        _quant_pack_1d(
            v_rot_ptr,
            pid_n * stride_vn + pid_h * stride_vh,
            gv,
            sub_base,
            off_t,
            cb_ptr,
            thr_ptr,
            V_OFF,
            VSC_OFF,
            HEAD_DIM,
            BITS,
            V_USE_PROJ_EXACT,
            IS_S4D=IS_S4D,
        )

    @triton.jit
    def _unpack_side_to_bf16(
        sub_base,
        cb_ptr,
        out_ptr,
        pos0,
        kv_len,
        pid_h,
        stride_ot,
        stride_oh,
        CODES_OFF: tl.constexpr,
        SC_OFF: tl.constexpr,
        MU_OFF: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        IS_S4D: tl.constexpr = False,
    ):
        offs_d = tl.arange(0, HEAD_DIM)
        mu = tl.load((sub_base + MU_OFF).to(tl.pointer_type(tl.float16)) + offs_d).to(
            tl.float32
        )
        TILE_T: tl.constexpr = (
            16
            if (HEAD_DIM >= 512 and SUB_BLK >= 16)
            else (32 if (HEAD_DIM >= 256 and SUB_BLK >= 32) else SUB_BLK)
        )
        for tb in tl.static_range(0, SUB_BLK, TILE_T):
            offs_t = tl.arange(0, TILE_T)
            sub_t = tb + offs_t
            pos = pos0 + sub_t
            valid = pos < kv_len
            sc, gate = _decode_sc_gate_i16(
                tl.load(
                    (sub_base + SC_OFF).to(tl.pointer_type(tl.int16)) + sub_t,
                    mask=valid,
                    other=0,
                )
            )
            vals = _unpack_codes_2d(
                sub_base,
                CODES_OFF,
                tb,
                offs_t,
                valid,
                cb_ptr,
                HEAD_DIM,
                BITS,
                IS_S4D=IS_S4D,
            ).to(tl.float32)
            out = vals * sc[:, None] + gate[:, None] * mu[None, :]
            tl.store(
                out_ptr
                + pos[:, None] * stride_ot
                + pid_h * stride_oh
                + offs_d[None, :],
                out.to(tl.bfloat16),
                mask=valid[:, None],
            )

    @triton.jit
    def _manifold_unpack_paged_planar_kernel(
        kv_sub_ptr,
        block_table_ptr,
        cb_ptr,
        k_out_ptr,
        v_out_ptr,
        kv_len,
        stride_cb,
        stride_cs,
        stride_ch,
        stride_ot,
        stride_oh,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        IS_S4D: tl.constexpr = False,
    ):
        PACK_D: tl.constexpr = (HEAD_DIM * BITS) // 8
        V_OFF: tl.constexpr = SUB_BLK * PACK_D
        KSC_OFF: tl.constexpr = 2 * V_OFF
        VSC_OFF: tl.constexpr = KSC_OFF + SUB_BLK * 2
        KMU_OFF: tl.constexpr = VSC_OFF + SUB_BLK * 2
        VMU_OFF: tl.constexpr = KMU_OFF + HEAD_DIM * 2
        pid_sub, pid_h = tl.program_id(0), tl.program_id(1)
        pos0 = pid_sub * SUB_BLK
        blk_idx = pos0 // BLOCK_SIZE
        sub_in_blk = (pos0 - blk_idx * BLOCK_SIZE) // SUB_BLK
        phys_blk = tl.load(block_table_ptr + blk_idx).to(tl.int64)
        sub_base = (
            kv_sub_ptr
            + phys_blk * stride_cb
            + sub_in_blk * stride_cs
            + pid_h * stride_ch
        )
        _unpack_side_to_bf16(
            sub_base,
            cb_ptr,
            k_out_ptr,
            pos0,
            kv_len,
            pid_h,
            stride_ot,
            stride_oh,
            0,
            KSC_OFF,
            KMU_OFF,
            SUB_BLK,
            HEAD_DIM,
            BITS,
            IS_S4D=IS_S4D,
        )
        _unpack_side_to_bf16(
            sub_base,
            cb_ptr,
            v_out_ptr,
            pos0,
            kv_len,
            pid_h,
            stride_ot,
            stride_oh,
            V_OFF,
            VSC_OFF,
            VMU_OFF,
            SUB_BLK,
            HEAD_DIM,
            BITS,
            IS_S4D=IS_S4D,
        )

    @triton.jit
    def _manifold_tail_update_and_flush_kernel(
        k_rot_ptr,
        v_rot_ptr,
        block_table_ptr,
        seq_lens_ptr,
        blk_to_sink_ptr,
        sink_k_ptr,
        sink_v_ptr,
        kv_bf16_ptr,
        tail_blk_table_ptr,
        kv_sub_ptr,
        cb_ptr,
        thr_ptr,
        stride_kb,
        stride_kh,
        stride_vb,
        stride_vh,
        stride_btb,
        stride_sks,
        stride_skt,
        stride_skh,
        stride_ts,
        stride_tt,
        stride_th,
        stride_cb,
        stride_cs,
        stride_ch,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        V_USE_PROJ_EXACT: tl.constexpr,
        DO_APPEND: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
        TOKS_PER_BLK: tl.constexpr,
        STRIDE_TBT: tl.constexpr,
        HK_CONST: tl.constexpr,
        IS_S4D: tl.constexpr = False,
    ):
        """Fused single-launch BlockPool tail append + conditional 64-tok DC flush."""
        pid_b, pid_h = tl.program_id(0), tl.program_id(1)
        seq_len = tl.load(seq_lens_ptr + pid_b)
        if seq_len <= 0:
            return
        offs_d = tl.arange(0, HEAD_DIM)
        if DO_APPEND:
            pos = seq_len - 1
            off = pos & 63
            kv = tl.load(k_rot_ptr + pid_b * stride_kb + pid_h * stride_kh + offs_d).to(
                tl.bfloat16
            )
            vv = tl.load(v_rot_ptr + pid_b * stride_vb + pid_h * stride_vh + offs_d).to(
                tl.bfloat16
            )
            if HAS_EXACT_SINKS and pos < 4:
                blk0 = tl.load(block_table_ptr + pid_b * stride_btb).to(tl.int64)
                s_slot = tl.load(blk_to_sink_ptr + blk0)
                if s_slot >= 0:
                    sk_off = s_slot * stride_sks + pos * stride_skt + pid_h * stride_skh
                    tl.store(sink_k_ptr + sk_off + offs_d, kv)
                    tl.store(sink_v_ptr + sk_off + offs_d, vv)
            tb_i = off // TOKS_PER_BLK
            tb_off = off - tb_i * TOKS_PER_BLK
            t_phys = tl.load(tail_blk_table_ptr + pid_b * STRIDE_TBT + tb_i).to(
                tl.int64
            )
            if t_phys <= 0:
                return
            kt_a = (
                kv_bf16_ptr
                + t_phys * stride_ts
                + tb_off * stride_tt
                + pid_h * stride_th
            )
            tl.store(kt_a + offs_d, kv)
            tl.store(kt_a + HK_CONST * HEAD_DIM + offs_d, vv)
            if (seq_len & 63) != 0:
                return
            tl.debug_barrier()
        else:
            if (seq_len & 63) != 0:
                return
            if tl.load(tail_blk_table_ptr + pid_b * STRIDE_TBT) <= 0:
                return

        PACK_D: tl.constexpr = (HEAD_DIM * BITS) // 8
        V_OFF: tl.constexpr = 64 * PACK_D
        KSC_OFF: tl.constexpr = 2 * V_OFF
        VSC_OFF: tl.constexpr = KSC_OFF + 128
        KMU_OFF: tl.constexpr = VSC_OFF + 128
        VMU_OFF: tl.constexpr = KMU_OFF + HEAD_DIM * 2
        pos_last = seq_len - 1
        sub_idx = pos_last // 64
        blk_idx = pos_last // BLOCK_SIZE
        sub_in_blk = (pos_last - blk_idx * BLOCK_SIZE) // 64
        phys_blk = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx).to(tl.int64)
        sub_base = (
            kv_sub_ptr
            + phys_blk * stride_cb
            + sub_in_blk * stride_cs
            + pid_h * stride_ch
        )
        is_sub0 = sub_idx == 0
        inv_cnt = tl.where(is_sub0, 1.0 / 60.0, 1.0 / 64.0)
        TILE_T: tl.constexpr = (
            4 if HEAD_DIM >= 512 else (8 if HEAD_DIM >= 256 else 16)
        )
        k_sum = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        v_sum = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        for tb in tl.static_range(0, 64, TILE_T):
            offs_t = tb + tl.arange(0, TILE_T)
            w = tl.where((not is_sub0) | (offs_t >= 4), 1.0, 0.0)[:, None]
            tb_i = offs_t // TOKS_PER_BLK
            tb_off = offs_t - tb_i * TOKS_PER_BLK
            t_phys = tl.load(tail_blk_table_ptr + pid_b * STRIDE_TBT + tb_i).to(
                tl.int64
            )
            kt = (
                kv_bf16_ptr
                + t_phys[:, None] * stride_ts
                + tb_off[:, None] * stride_tt
                + pid_h * stride_th
            )
            k_sum += tl.sum(tl.load(kt + offs_d[None, :]).to(tl.float32) * w, axis=0)
            v_sum += tl.sum(
                tl.load(kt + HK_CONST * HEAD_DIM + offs_d[None, :]).to(tl.float32) * w,
                axis=0,
            )
        kmu_ptr = (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16))
        vmu_ptr = (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16))
        tl.store(
            kmu_ptr + offs_d,
            tl.maximum(tl.minimum(k_sum * inv_cnt, 65504.0), -65504.0).to(tl.float16),
        )
        tl.store(
            vmu_ptr + offs_d,
            tl.maximum(tl.minimum(v_sum * inv_cnt, 65504.0), -65504.0).to(tl.float16),
        )
        for tb in tl.static_range(0, 64, TILE_T):
            offs_t = tb + tl.arange(0, TILE_T)
            _quant_pack_2d(
                kv_bf16_ptr,
                offs_t,
                0,
                pid_h,
                0,
                kmu_ptr,
                sub_base,
                offs_t,
                cb_ptr,
                thr_ptr,
                0,
                KSC_OFF,
                TILE_T,
                HEAD_DIM,
                BITS,
                True,
                True,
                tail_blk_table_ptr,
                pid_b,
                STRIDE_TBT,
                TOKS_PER_BLK,
                stride_ts,
                stride_tt,
                stride_th,
                0,
                IS_S4D=IS_S4D,
            )
            _quant_pack_2d(
                kv_bf16_ptr,
                offs_t,
                0,
                pid_h,
                0,
                vmu_ptr,
                sub_base,
                offs_t,
                cb_ptr,
                thr_ptr,
                V_OFF,
                VSC_OFF,
                TILE_T,
                HEAD_DIM,
                BITS,
                V_USE_PROJ_EXACT,
                True,
                tail_blk_table_ptr,
                pid_b,
                STRIDE_TBT,
                TOKS_PER_BLK,
                stride_ts,
                stride_tt,
                stride_th,
                HK_CONST * HEAD_DIM,
                IS_S4D=IS_S4D,
            )

    @triton.jit
    def _manifold_splitk_combine_kernel(
        mid_o_ptr,
        mid_lse_ptr,
        sinks_ptr,
        out_rot_ptr,
        stride_moq,
        stride_moh,
        stride_mos,
        stride_lq,
        stride_lh,
        stride_oq,
        stride_oh,
        NUM_SPLITS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HAS_SINKS: tl.constexpr,
    ):
        pid_bq, pid_h = tl.program_id(0), tl.program_id(1)
        offs_s, offs_d = tl.arange(0, NUM_SPLITS), tl.arange(0, HEAD_DIM)
        lse = tl.load(mid_lse_ptr + pid_bq * stride_lq + pid_h * stride_lh + offs_s)
        max_lse = tl.max(lse, axis=0)
        if HAS_SINKS:
            sink_v = tl.load(sinks_ptr + pid_h).to(tl.float32)
            max_lse = tl.maximum(max_lse, sink_v)
        valid_any = max_lse > -1e30
        ex = tl.where(valid_any, tl.exp(lse - max_lse), 0.0)
        denom = tl.sum(ex, axis=0)
        if HAS_SINKS:
            denom = denom + tl.where(valid_any, tl.exp(sink_v - max_lse), 0.0)
        w = ex * tl.where(denom > 0.0, 1.0 / tl.maximum(denom, 1e-30), 0.0)
        mo_base = mid_o_ptr + pid_bq * stride_moq + pid_h * stride_moh
        mo = tl.load(mo_base + offs_s[:, None] * stride_mos + offs_d[None, :])
        acc = tl.sum(w[:, None] * mo, axis=0)
        tl.store(
            out_rot_ptr + pid_bq * stride_oq + pid_h * stride_oh + offs_d,
            acc.to(out_rot_ptr.dtype.element_ty),
        )

    @triton.jit
    def _online_softmax_step(
        raw_logits,
        valid,
        pos,
        past_len,
        q_step,
        m_i,
        l_i,
        Q_LEN: tl.constexpr,
        SW: tl.constexpr,
    ):
        if Q_LEN > 1:
            pv = valid[None, :] & (pos[None, :] <= (past_len + q_step[:, None]))
            if SW > 0:
                pv = pv & (pos[None, :] >= (past_len + q_step[:, None] - SW + 1))
            logits = tl.where(pv, raw_logits, -float("inf"))
        else:
            logits = tl.where(valid[None, :], raw_logits, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(logits, axis=1))
        log2e: tl.constexpr = 1.4426950408889634
        alpha = tl.where(m_new > -1e30, tl.exp2((m_i - m_new) * log2e), 0.0)
        p = tl.where(
            m_new[:, None] > -1e30, tl.exp2((logits - m_new[:, None]) * log2e), 0.0
        )
        return p, alpha, m_new, l_i * alpha + tl.sum(p, axis=1)

    @triton.jit
    def _sink_softmax(
        dot_s, st, past_len, q_step, m_i, l_i, Q_LEN: tl.constexpr, SW: tl.constexpr
    ):
        if Q_LEN > 1:
            sv_m = st <= (past_len + q_step)
            if SW > 0:
                sv_m = sv_m & (st >= (past_len + q_step - SW + 1))
            dot_s = tl.where(sv_m, dot_s, -float("inf"))
        m_new = tl.maximum(m_i, dot_s)
        log2e: tl.constexpr = 1.4426950408889634
        alpha = tl.where(m_new > -1e30, tl.exp2((m_i - m_new) * log2e), 0.0)
        ps = tl.where(m_new > -1e30, tl.exp2((dot_s - m_new) * log2e), 0.0)
        return alpha, ps, m_new, l_i * alpha + ps

    @triton.jit
    def _tail_addrs(
        tail_off,
        offs_t,
        tail_start,
        tail_rem,
        start_all,
        seq_len,
        has_seq_sink,
        tail_blk_table_ptr,
        kv_bf16_ptr,
        pid_b,
        pid_kv,
        stride_ts,
        stride_tt,
        stride_th,
        HAS_EXACT_SINKS: tl.constexpr,
        TOKS_PER_BLK: tl.constexpr,
        STRIDE_TBT: tl.constexpr,
        MAX_TBT_IDX: tl.constexpr,
    ):
        t_idx = tail_off + offs_t
        pos_t = tail_start + t_idx
        valid_t = (t_idx < tail_rem) & (pos_t >= start_all) & (pos_t < seq_len)
        if HAS_EXACT_SINKS:  # noqa: SIM102
            if has_seq_sink:
                valid_t = valid_t & (pos_t >= 4)
        tb_i = tl.minimum(t_idx // TOKS_PER_BLK, MAX_TBT_IDX)
        tb_off = t_idx - tb_i * TOKS_PER_BLK
        t_phys = tl.load(
            tail_blk_table_ptr + pid_b * STRIDE_TBT + tb_i, mask=valid_t, other=0
        ).to(tl.int64)
        tk_b = (
            kv_bf16_ptr
            + t_phys[:, None] * stride_ts
            + tb_off[:, None] * stride_tt
            + pid_kv * stride_th
        )
        return pos_t, valid_t, tk_b

    @triton.jit
    def _quant_tile_meta(
        tile_idx,
        offs_t,
        start_all,
        quant_end,
        has_seq_sink,
        block_table_ptr,
        kv_sub_ptr,
        pid_b,
        pid_kv,
        stride_btb,
        stride_cb,
        stride_cs,
        stride_ch,
        TILE_T: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
    ):
        pos0 = tile_idx * TILE_T
        pos = pos0 + offs_t
        valid = (pos >= start_all) & (pos < quant_end)
        if HAS_EXACT_SINKS:  # noqa: SIM102
            if has_seq_sink:
                valid = valid & (pos >= 4)
        blk_idx = pos0 // BLOCK_SIZE
        blk_off0 = pos0 - blk_idx * BLOCK_SIZE
        sub_in_blk = blk_off0 // SUB_BLK
        sub_off0 = blk_off0 - sub_in_blk * SUB_BLK
        phys_blk = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx).to(tl.int64)
        sub_base = (
            kv_sub_ptr
            + phys_blk * stride_cb
            + sub_in_blk * stride_cs
            + pid_kv * stride_ch
        )
        return pos, valid, sub_off0, sub_base

    @triton.jit
    def _unpack_2way(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        offs_p,
        valid,
        cb_ptr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
    ):
        if BITS == 4:
            PACK4: tl.constexpr = HEAD_DIM // 2
            b = tl.load(
                sub_base
                + CODES_OFF
                + (sub_off0 + offs_t[:, None]) * PACK4
                + offs_p[None, :],
                mask=valid[:, None],
                other=0,
            ).to(tl.int32)
            return tl.load(cb_ptr + (b & 0x0F)), tl.load(cb_ptr + ((b >> 4) & 0x0F))
        HALF_D: tl.constexpr = HEAD_DIM // 2
        PACK5: tl.constexpr = (HEAD_DIM * 5) // 8
        tbase = sub_base + CODES_OFF + (sub_off0 + offs_t[:, None]) * PACK5
        b = tl.load(tbase + offs_p[None, :], mask=valid[:, None], other=0).to(tl.int32)
        sb = tl.load(
            tbase + HALF_D + (offs_p >> 2)[None, :], mask=valid[:, None], other=0
        ).to(tl.int32)
        sbit0 = (offs_p & 3) * 2
        v0 = tl.load(cb_ptr + ((((sb >> sbit0[None, :]) & 1) << 4) | (b & 0x0F)))
        v1 = tl.load(
            cb_ptr + ((((sb >> (sbit0[None, :] + 1)) & 1) << 4) | ((b >> 4) & 0x0F))
        )
        return v0, v1

    @triton.jit
    def _unpack_4way_2b(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        offs_p,
        valid,
        c0,
        c1,
        c2,
        c3,
        HEAD_DIM: tl.constexpr,
    ):
        PACK2: tl.constexpr = HEAD_DIM // 4
        b = tl.load(
            sub_base
            + CODES_OFF
            + (sub_off0 + offs_t[:, None]) * PACK2
            + offs_p[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.int32)
        q0, q1, q2, q3 = b & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3
        v0 = tl.where(q0 == 0, c0, tl.where(q0 == 1, c1, tl.where(q0 == 2, c2, c3)))
        v1 = tl.where(q1 == 0, c0, tl.where(q1 == 1, c1, tl.where(q1 == 2, c2, c3)))
        v2 = tl.where(q2 == 0, c0, tl.where(q2 == 1, c1, tl.where(q2 == 2, c2, c3)))
        v3 = tl.where(q3 == 0, c0, tl.where(q3 == 1, c1, tl.where(q3 == 2, c2, c3)))
        return v0, v1, v2, v3

    @triton.jit
    def _unpack_4way_s4d_2b(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        offs_p,
        valid,
        s4d_lut_ptr,
        HEAD_DIM: tl.constexpr,
    ):
        PACK2: tl.constexpr = HEAD_DIM // 4
        b = tl.load(
            sub_base
            + CODES_OFF
            + (sub_off0 + offs_t[:, None]) * PACK2
            + offs_p[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.int32)
        b4 = b * 4
        return (
            tl.load(s4d_lut_ptr + b4 + 0),
            tl.load(s4d_lut_ptr + b4 + 1),
            tl.load(s4d_lut_ptr + b4 + 2),
            tl.load(s4d_lut_ptr + b4 + 3),
        )

    @triton.jit
    def _unpack_2b_alg_fp8_tile(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        offs_d2,
        valid,
        TILE_T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """Zero-LUT algebraic 2-bit unpack -> [TILE_T, HEAD_DIM] float8e4nv."""
        PACK2: tl.constexpr = HEAD_DIM // 4
        raw = tl.load(
            sub_base
            + CODES_OFF
            + (sub_off0 + offs_t[:, None]) * PACK2
            + offs_d2[None, :],
            mask=valid[:, None],
            other=0,
        )
        c0 = raw & 3
        c1 = (raw >> 2) & 3
        c2 = (raw >> 4) & 3
        c3 = (raw >> 6) & 3
        codes = tl.reshape(
            tl.join(tl.join(c0, c2), tl.join(c1, c3)), (TILE_T, HEAD_DIM)
        )
        b1 = (codes >> 1) & 1
        b0 = codes & 1
        sign = tl.where(b1 == 1, 1.0, -1.0)
        large = tl.where(b1 == b0, 1.0, 0.0)
        return (sign * (0.45278003 + 1.05763758 * large)).to(tl.float8e4nv)

    @triton.jit
    def _unpack_4b_lut_fp8_tile(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        offs_d4,
        valid,
        cb_fp8_ptr,
        TILE_T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """16-byte L1 FP8 LUT 4-bit unpack -> [TILE_T, HEAD_DIM] float8e4nv."""
        PACK4: tl.constexpr = HEAD_DIM // 2
        raw = tl.load(
            sub_base
            + CODES_OFF
            + (sub_off0 + offs_t[:, None]) * PACK4
            + offs_d4[None, :],
            mask=valid[:, None],
            other=0,
        )
        codes = tl.reshape(tl.join(raw & 15, (raw >> 4) & 15), (TILE_T, HEAD_DIM))
        return tl.load(cb_fp8_ptr + codes.to(tl.int32))

    @triton.jit
    def _unpack_s4d_2b_lut_fp8_tile(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        offs_d2,
        valid,
        s4d_lut_fp8_ptr,
        TILE_T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """Zero-ALU 1-KB L1 FP8 LUT S4D-2b unpack -> [TILE_T, HEAD_DIM] float8e4nv."""
        PACK2: tl.constexpr = HEAD_DIM // 4
        raw = tl.load(
            sub_base
            + CODES_OFF
            + (sub_off0 + offs_t[:, None]) * PACK2
            + offs_d2[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.int32)
        offs_4 = tl.arange(0, 4)
        vals = tl.load(s4d_lut_fp8_ptr + raw[:, :, None] * 4 + offs_4[None, None, :])
        return tl.reshape(vals, (TILE_T, HEAD_DIM))

    @triton.jit
    def _online_softmax_exp2_step(
        raw_logits,
        valid,
        pos,
        past_len,
        q_step,
        m_i,
        l_i,
        Q_LEN: tl.constexpr,
        SW: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        if Q_LEN > 1:
            pv = valid[None, :] & (pos[None, :] <= (past_len + q_step[:, None]))
            if SW > 0:
                pv = pv & (pos[None, :] >= (past_len + q_step[:, None] - SW + 1))
            logits = tl.where(pv, raw_logits, -float("inf"))
        else:
            logits = tl.where(valid[None, :], raw_logits, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(logits, axis=1))
        alpha = tl.where(m_new > -1e30, tl.math.exp2((m_i - m_new) * LOG2E), 0.0)
        p = tl.where(
            m_new[:, None] > -1e30,
            tl.math.exp2((logits - m_new[:, None]) * LOG2E),
            0.0,
        )
        return p, alpha, m_new, l_i * alpha + tl.sum(p, axis=1)

    @triton.jit
    def _sink_softmax_exp2(
        dot_s, st, past_len, q_step, m_i, l_i, Q_LEN: tl.constexpr, SW: tl.constexpr
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        if Q_LEN > 1:
            sv_m = st <= (past_len + q_step)
            if SW > 0:
                sv_m = sv_m & (st >= (past_len + q_step - SW + 1))
            dot_s = tl.where(sv_m, dot_s, -float("inf"))
        m_new = tl.maximum(m_i, dot_s)
        alpha = tl.where(m_new > -1e30, tl.math.exp2((m_i - m_new) * LOG2E), 0.0)
        ps = tl.where(m_new > -1e30, tl.math.exp2((dot_s - m_new) * LOG2E), 0.0)
        return alpha, ps, m_new, l_i * alpha + ps

    @triton.jit
    def _ld16(base, op, mul: tl.constexpr, k: tl.constexpr, mask):
        return tl.load(base + op[None, :] * mul + k, mask=mask, other=0.0).to(
            tl.float16
        )

    @triton.jit
    def _ld32(base, op, mul: tl.constexpr, k: tl.constexpr):
        return tl.load(base + op * mul + k).to(tl.float32)[None, :]

    @triton.jit
    def _manifold_paged_decode_splitk_kernel(
        q_rot_ptr,
        kv_sub_ptr,
        block_table_ptr,
        seq_lens_ptr,
        cb_ptr,
        sink_k_ptr,
        sink_v_ptr,
        blk_to_sink_ptr,
        kv_bf16_ptr,
        tail_blk_table_ptr,
        mid_o_ptr,
        mid_lse_ptr,
        scale,
        stride_qb,
        stride_qq,
        stride_qh,
        stride_cb,
        stride_cs,
        stride_ch,
        stride_btb,
        stride_sks,
        stride_skt,
        stride_skh,
        stride_ts,
        stride_tt,
        stride_th,
        stride_mob,
        stride_moq,
        stride_moh,
        stride_mos,
        stride_lb,
        stride_lq,
        stride_lh,
        NUM_KV_GROUPS: tl.constexpr,
        Q_LEN: tl.constexpr,
        NUM_M_TILES: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
        TILE_T: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
        HAS_EXACT_TAIL: tl.constexpr,
        TOKS_PER_BLK: tl.constexpr,
        STRIDE_TBT: tl.constexpr,
        HK_CONST: tl.constexpr,
        MAX_TBT_IDX: tl.constexpr,
        IS_S4D: tl.constexpr = False,
        WRITE_LSE: tl.constexpr = True,
    ):
        PACK_D: tl.constexpr = (HEAD_DIM * BITS) // 8
        V_OFF: tl.constexpr = SUB_BLK * PACK_D
        KSC_OFF: tl.constexpr = 2 * V_OFF
        VSC_OFF: tl.constexpr = KSC_OFF + SUB_BLK * 2
        KMU_OFF: tl.constexpr = VSC_OFF + SUB_BLK * 2
        VMU_OFF: tl.constexpr = KMU_OFF + HEAD_DIM * 2

        pid_bm = tl.program_id(0)
        pid_b = pid_bm // NUM_M_TILES
        pid_m = pid_bm - pid_b * NUM_M_TILES
        pid_kv, pid_s = tl.program_id(1), tl.program_id(2)

        M_ACT: tl.constexpr = Q_LEN * NUM_KV_GROUPS
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_valid = offs_m < M_ACT
        q_step = tl.minimum(offs_m // NUM_KV_GROUPS, Q_LEN - 1)
        offs_g = tl.minimum(
            offs_m - (offs_m // NUM_KV_GROUPS) * NUM_KV_GROUPS, NUM_KV_GROUPS - 1
        )
        q_heads = pid_kv * NUM_KV_GROUPS + offs_g

        seq_len = tl.load(seq_lens_ptr + pid_b)
        past_len = seq_len - Q_LEN
        start_all = (
            tl.maximum(0, past_len - SLIDING_WINDOW + 1) if SLIDING_WINDOW > 0 else 0
        )
        eff_len = tl.maximum(0, seq_len - start_all)

        use_tail, tail_start, tail_rem, quant_end = False, seq_len, 0, seq_len
        if HAS_EXACT_TAIL and (SUB_BLK == 64):  # noqa: SIM102
            if eff_len > 0:
                cur_sub = (seq_len - 1) // 64
                t_rem = seq_len - cur_sub * 64
                if (t_rem < 64) and (
                    tl.load(tail_blk_table_ptr + pid_b * STRIDE_TBT) > 0
                ):
                    use_tail, tail_start, tail_rem, quant_end = (
                        True,
                        cur_sub * 64,
                        t_rem,
                        cur_sub * 64,
                    )

        t_start_all = start_all // TILE_T
        t_end_all = (quant_end + TILE_T - 1) // TILE_T
        n_tiles = tl.maximum(0, t_end_all - t_start_all)
        tiles_per_split = (n_tiles + NUM_SPLITS - 1) // NUM_SPLITS
        tile_lo = t_start_all + pid_s * tiles_per_split
        tile_hi = tl.minimum(t_end_all, tile_lo + tiles_per_split)
        if eff_len <= 0:
            tile_hi = tile_lo

        offs_t = tl.arange(0, TILE_T)
        q_base = (
            q_rot_ptr
            + pid_b * stride_qb
            + q_step[:, None] * stride_qq
            + q_heads[:, None] * stride_qh
        )
        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)

        has_seq_sink, sink_slot = False, -1
        if HAS_EXACT_SINKS:  # noqa: SIM102
            if eff_len > 0:
                blk0 = tl.load(block_table_ptr + pid_b * stride_btb).to(tl.int64)
                sink_slot = tl.load(blk_to_sink_ptr + blk0)
                has_seq_sink = (sink_slot >= 0) and (start_all < 4)

        mo_base = (
            mid_o_ptr
            + pid_b * stride_mob
            + q_step[:, None] * stride_moq
            + q_heads[:, None] * stride_moh
            + pid_s * stride_mos
        )
        mv2 = m_valid[:, None]

        if BITS == 2:
            PACK2: tl.constexpr = HEAD_DIM // 4
            op = tl.arange(0, PACK2)
            if not IS_S4D:
                c0, c1 = tl.load(cb_ptr + 0), tl.load(cb_ptr + 1)
                c2, c3 = tl.load(cb_ptr + 2), tl.load(cb_ptr + 3)
            q0, q1 = _ld16(q_base, op, 4, 0, mv2), _ld16(q_base, op, 4, 1, mv2)
            q2, q3 = _ld16(q_base, op, 4, 2, mv2), _ld16(q_base, op, 4, 3, mv2)
            qf0, qf1 = q0.to(tl.float32), q1.to(tl.float32)
            qf2, qf3 = q2.to(tl.float32), q3.to(tl.float32)
            acc0 = tl.zeros((BLOCK_M, PACK2), dtype=tl.float32)
            acc1 = tl.zeros((BLOCK_M, PACK2), dtype=tl.float32)
            acc2 = tl.zeros((BLOCK_M, PACK2), dtype=tl.float32)
            acc3 = tl.zeros((BLOCK_M, PACK2), dtype=tl.float32)

            if HAS_EXACT_SINKS and pid_s == 0:  # noqa: SIM102
                if has_seq_sink:
                    for st in tl.static_range(4):
                        if (st >= start_all) and (st < seq_len):
                            so = (
                                sink_slot * stride_sks
                                + st * stride_skt
                                + pid_kv * stride_skh
                            )
                            skp, svp = sink_k_ptr + so, sink_v_ptr + so
                            dot_s = scale * tl.sum(
                                qf0 * _ld32(skp, op, 4, 0)
                                + qf1 * _ld32(skp, op, 4, 1)
                                + qf2 * _ld32(skp, op, 4, 2)
                                + qf3 * _ld32(skp, op, 4, 3),
                                axis=1,
                            )
                            alpha, ps, m_i, l_i = _sink_softmax(
                                dot_s,
                                st,
                                past_len,
                                q_step,
                                m_i,
                                l_i,
                                Q_LEN,
                                SLIDING_WINDOW,
                            )
                            a2, p2 = alpha[:, None], ps[:, None]
                            acc0 = acc0 * a2 + p2 * _ld32(svp, op, 4, 0)
                            acc1 = acc1 * a2 + p2 * _ld32(svp, op, 4, 1)
                            acc2 = acc2 * a2 + p2 * _ld32(svp, op, 4, 2)
                            acc3 = acc3 * a2 + p2 * _ld32(svp, op, 4, 3)

            if HAS_EXACT_TAIL and (SUB_BLK == 64) and pid_s == 0:  # noqa: SIM102
                if use_tail:
                    for tail_off in tl.static_range(0, 64, TILE_T):
                        if tail_off < tail_rem:
                            pos_t, valid_t, tk_b = _tail_addrs(
                                tail_off,
                                offs_t,
                                tail_start,
                                tail_rem,
                                start_all,
                                seq_len,
                                has_seq_sink,
                                tail_blk_table_ptr,
                                kv_bf16_ptr,
                                pid_b,
                                pid_kv,
                                stride_ts,
                                stride_tt,
                                stride_th,
                                HAS_EXACT_SINKS,
                                TOKS_PER_BLK,
                                STRIDE_TBT,
                                MAX_TBT_IDX,
                            )
                            vt2 = valid_t[:, None]
                            dt = tl.dot(q0, tl.trans(_ld16(tk_b, op, 4, 0, vt2)))
                            dt = tl.dot(q1, tl.trans(_ld16(tk_b, op, 4, 1, vt2)), dt)
                            dt = tl.dot(q2, tl.trans(_ld16(tk_b, op, 4, 2, vt2)), dt)
                            dt = tl.dot(q3, tl.trans(_ld16(tk_b, op, 4, 3, vt2)), dt)
                            pt, alpha, m_i, l_i = _online_softmax_step(
                                scale * dt,
                                valid_t,
                                pos_t,
                                past_len,
                                q_step,
                                m_i,
                                l_i,
                                Q_LEN,
                                SLIDING_WINDOW,
                            )
                            pt16, a2 = pt.to(tl.float16), alpha[:, None]
                            tv_b = tk_b + HK_CONST * HEAD_DIM
                            acc0 = tl.dot(pt16, _ld16(tv_b, op, 4, 0, vt2), acc0 * a2)
                            acc1 = tl.dot(pt16, _ld16(tv_b, op, 4, 1, vt2), acc1 * a2)
                            acc2 = tl.dot(pt16, _ld16(tv_b, op, 4, 2, vt2), acc2 * a2)
                            acc3 = tl.dot(pt16, _ld16(tv_b, op, 4, 3, vt2), acc3 * a2)

            for tile_idx in range(tile_lo, tile_hi):
                pos, valid, sub_off0, sub_base = _quant_tile_meta(
                    tile_idx,
                    offs_t,
                    start_all,
                    quant_end,
                    has_seq_sink,
                    block_table_ptr,
                    kv_sub_ptr,
                    pid_b,
                    pid_kv,
                    stride_btb,
                    stride_cb,
                    stride_cs,
                    stride_ch,
                    TILE_T,
                    BLOCK_SIZE,
                    SUB_BLK,
                    HAS_EXACT_SINKS,
                )
                kmu_p = (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16))
                q_dot_kmu = tl.sum(
                    qf0 * _ld32(kmu_p, op, 4, 0)
                    + qf1 * _ld32(kmu_p, op, 4, 1)
                    + qf2 * _ld32(kmu_p, op, 4, 2)
                    + qf3 * _ld32(kmu_p, op, 4, 3),
                    axis=1,
                )
                k_sc, g_k = _decode_sc_gate_i16(
                    tl.load(
                        (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16))
                        + sub_off0
                        + offs_t,
                        mask=valid,
                        other=0,
                    )
                )
                if IS_S4D:
                    kb4 = (
                        tl.load(
                            sub_base
                            + (sub_off0 + offs_t[:, None]) * PACK2
                            + op[None, :],
                            mask=valid[:, None],
                            other=0,
                        ).to(tl.int32)
                        * 4
                    )
                    dz = tl.dot(q0, tl.trans(tl.load(cb_ptr + kb4 + 0)))
                    dz = tl.dot(q1, tl.trans(tl.load(cb_ptr + kb4 + 1)), dz)
                    dz = tl.dot(q2, tl.trans(tl.load(cb_ptr + kb4 + 2)), dz)
                    dz = tl.dot(q3, tl.trans(tl.load(cb_ptr + kb4 + 3)), dz)
                else:
                    kv0, kv1, kv2, kv3 = _unpack_4way_2b(
                        sub_base,
                        0,
                        sub_off0,
                        offs_t,
                        op,
                        valid,
                        c0,
                        c1,
                        c2,
                        c3,
                        HEAD_DIM,
                    )
                    dz = tl.dot(q0, tl.trans(kv0))
                    dz = tl.dot(q1, tl.trans(kv1), dz)
                    dz = tl.dot(q2, tl.trans(kv2), dz)
                    dz = tl.dot(q3, tl.trans(kv3), dz)
                p, alpha, m_i, l_i = _online_softmax_step(
                    scale * (dz * k_sc[None, :] + q_dot_kmu[:, None] * g_k[None, :]),
                    valid,
                    pos,
                    past_len,
                    q_step,
                    m_i,
                    l_i,
                    Q_LEN,
                    SLIDING_WINDOW,
                )
                v_sc, g_v = _decode_sc_gate_i16(
                    tl.load(
                        (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16))
                        + sub_off0
                        + offs_t,
                        mask=valid,
                        other=0,
                    )
                )
                pv, a2 = (p * v_sc[None, :]).to(tl.float16), alpha[:, None]
                if IS_S4D:
                    vb4 = (
                        tl.load(
                            sub_base
                            + V_OFF
                            + (sub_off0 + offs_t[:, None]) * PACK2
                            + op[None, :],
                            mask=valid[:, None],
                            other=0,
                        ).to(tl.int32)
                        * 4
                    )
                    acc0 = tl.dot(pv, tl.load(cb_ptr + vb4 + 0), acc0 * a2)
                    acc1 = tl.dot(pv, tl.load(cb_ptr + vb4 + 1), acc1 * a2)
                    acc2 = tl.dot(pv, tl.load(cb_ptr + vb4 + 2), acc2 * a2)
                    acc3 = tl.dot(pv, tl.load(cb_ptr + vb4 + 3), acc3 * a2)
                else:
                    vv0, vv1, vv2, vv3 = _unpack_4way_2b(
                        sub_base,
                        V_OFF,
                        sub_off0,
                        offs_t,
                        op,
                        valid,
                        c0,
                        c1,
                        c2,
                        c3,
                        HEAD_DIM,
                    )
                    acc0 = tl.dot(pv, vv0, acc0 * a2)
                    acc1 = tl.dot(pv, vv1, acc1 * a2)
                    acc2 = tl.dot(pv, vv2, acc2 * a2)
                    acc3 = tl.dot(pv, vv3, acc3 * a2)
                pgs = tl.sum(p * g_v[None, :], axis=1)[:, None]
                vmu_p = (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16))
                acc0 += pgs * _ld32(vmu_p, op, 4, 0)
                acc1 += pgs * _ld32(vmu_p, op, 4, 1)
                acc2 += pgs * _ld32(vmu_p, op, 4, 2)
                acc3 += pgs * _ld32(vmu_p, op, 4, 3)

            inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
            tl.store(mo_base + op[None, :] * 4 + 0, acc0 * inv_l, mask=mv2)
            tl.store(mo_base + op[None, :] * 4 + 1, acc1 * inv_l, mask=mv2)
            tl.store(mo_base + op[None, :] * 4 + 2, acc2 * inv_l, mask=mv2)
            tl.store(mo_base + op[None, :] * 4 + 3, acc3 * inv_l, mask=mv2)
        else:
            HALF_D: tl.constexpr = HEAD_DIM // 2
            op = tl.arange(0, HALF_D)
            q0, q1 = _ld16(q_base, op, 2, 0, mv2), _ld16(q_base, op, 2, 1, mv2)
            qf0, qf1 = q0.to(tl.float32), q1.to(tl.float32)
            acc0 = tl.zeros((BLOCK_M, HALF_D), dtype=tl.float32)
            acc1 = tl.zeros((BLOCK_M, HALF_D), dtype=tl.float32)

            if HAS_EXACT_SINKS and pid_s == 0:  # noqa: SIM102
                if has_seq_sink:
                    for st in tl.static_range(4):
                        if (st >= start_all) and (st < seq_len):
                            so = (
                                sink_slot * stride_sks
                                + st * stride_skt
                                + pid_kv * stride_skh
                            )
                            skp, svp = sink_k_ptr + so, sink_v_ptr + so
                            dot_s = scale * tl.sum(
                                qf0 * _ld32(skp, op, 2, 0) + qf1 * _ld32(skp, op, 2, 1),
                                axis=1,
                            )
                            alpha, ps, m_i, l_i = _sink_softmax(
                                dot_s,
                                st,
                                past_len,
                                q_step,
                                m_i,
                                l_i,
                                Q_LEN,
                                SLIDING_WINDOW,
                            )
                            a2, p2 = alpha[:, None], ps[:, None]
                            acc0 = acc0 * a2 + p2 * _ld32(svp, op, 2, 0)
                            acc1 = acc1 * a2 + p2 * _ld32(svp, op, 2, 1)

            if HAS_EXACT_TAIL and (SUB_BLK == 64) and pid_s == 0:  # noqa: SIM102
                if use_tail:
                    for tail_off in tl.static_range(0, 64, TILE_T):
                        if tail_off < tail_rem:
                            pos_t, valid_t, tk_b = _tail_addrs(
                                tail_off,
                                offs_t,
                                tail_start,
                                tail_rem,
                                start_all,
                                seq_len,
                                has_seq_sink,
                                tail_blk_table_ptr,
                                kv_bf16_ptr,
                                pid_b,
                                pid_kv,
                                stride_ts,
                                stride_tt,
                                stride_th,
                                HAS_EXACT_SINKS,
                                TOKS_PER_BLK,
                                STRIDE_TBT,
                                MAX_TBT_IDX,
                            )
                            vt2 = valid_t[:, None]
                            dt = tl.dot(
                                q1,
                                tl.trans(_ld16(tk_b, op, 2, 1, vt2)),
                                tl.dot(q0, tl.trans(_ld16(tk_b, op, 2, 0, vt2))),
                            )
                            pt, alpha, m_i, l_i = _online_softmax_step(
                                scale * dt,
                                valid_t,
                                pos_t,
                                past_len,
                                q_step,
                                m_i,
                                l_i,
                                Q_LEN,
                                SLIDING_WINDOW,
                            )
                            pt16, a2 = pt.to(tl.float16), alpha[:, None]
                            tv_b = tk_b + HK_CONST * HEAD_DIM
                            acc0 = tl.dot(pt16, _ld16(tv_b, op, 2, 0, vt2), acc0 * a2)
                            acc1 = tl.dot(pt16, _ld16(tv_b, op, 2, 1, vt2), acc1 * a2)

            for tile_idx in range(tile_lo, tile_hi):
                pos, valid, sub_off0, sub_base = _quant_tile_meta(
                    tile_idx,
                    offs_t,
                    start_all,
                    quant_end,
                    has_seq_sink,
                    block_table_ptr,
                    kv_sub_ptr,
                    pid_b,
                    pid_kv,
                    stride_btb,
                    stride_cb,
                    stride_cs,
                    stride_ch,
                    TILE_T,
                    BLOCK_SIZE,
                    SUB_BLK,
                    HAS_EXACT_SINKS,
                )
                kmu_p = (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16))
                q_dot_kmu = tl.sum(
                    qf0 * _ld32(kmu_p, op, 2, 0) + qf1 * _ld32(kmu_p, op, 2, 1),
                    axis=1,
                )
                k_sc, g_k = _decode_sc_gate_i16(
                    tl.load(
                        (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16))
                        + sub_off0
                        + offs_t,
                        mask=valid,
                        other=0,
                    )
                )
                kv0, kv1 = _unpack_2way(
                    sub_base, 0, sub_off0, offs_t, op, valid, cb_ptr, HEAD_DIM, BITS
                )
                dz = tl.dot(q1, tl.trans(kv1), tl.dot(q0, tl.trans(kv0)))
                p, alpha, m_i, l_i = _online_softmax_step(
                    scale * (dz * k_sc[None, :] + q_dot_kmu[:, None] * g_k[None, :]),
                    valid,
                    pos,
                    past_len,
                    q_step,
                    m_i,
                    l_i,
                    Q_LEN,
                    SLIDING_WINDOW,
                )
                v_sc, g_v = _decode_sc_gate_i16(
                    tl.load(
                        (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16))
                        + sub_off0
                        + offs_t,
                        mask=valid,
                        other=0,
                    )
                )
                vv0, vv1 = _unpack_2way(
                    sub_base, V_OFF, sub_off0, offs_t, op, valid, cb_ptr, HEAD_DIM, BITS
                )
                pv, a2 = (p * v_sc[None, :]).to(tl.float16), alpha[:, None]
                pgs = tl.sum(p * g_v[None, :], axis=1)[:, None]
                vmu_p = (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16))
                acc0 = tl.dot(pv, vv0, acc0 * a2) + pgs * _ld32(vmu_p, op, 2, 0)
                acc1 = tl.dot(pv, vv1, acc1 * a2) + pgs * _ld32(vmu_p, op, 2, 1)

            inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
            tl.store(mo_base + op[None, :] * 2 + 0, acc0 * inv_l, mask=mv2)
            tl.store(mo_base + op[None, :] * 2 + 1, acc1 * inv_l, mask=mv2)

        if WRITE_LSE:
            tl.store(
                mid_lse_ptr
                + pid_b * stride_lb
                + q_step * stride_lq
                + q_heads * stride_lh
                + pid_s,
                tl.where(
                    l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1e-30)), -float("inf")
                ),
                mask=m_valid,
            )

    @triton.jit
    def _manifold_paged_decode_fp8mma_kernel(
        q_rot_ptr,
        kv_sub_ptr,
        block_table_ptr,
        seq_lens_ptr,
        cb_fp8_ptr,
        sink_k_ptr,
        sink_v_ptr,
        blk_to_sink_ptr,
        kv_bf16_ptr,
        tail_blk_table_ptr,
        mid_o_ptr,
        mid_lse_ptr,
        scale,
        stride_qb,
        stride_qq,
        stride_qh,
        stride_cb,
        stride_cs,
        stride_ch,
        stride_btb,
        stride_sks,
        stride_skt,
        stride_skh,
        stride_ts,
        stride_tt,
        stride_th,
        stride_mob,
        stride_moq,
        stride_moh,
        stride_mos,
        stride_lb,
        stride_lq,
        stride_lh,
        NUM_KV_GROUPS: tl.constexpr,
        Q_LEN: tl.constexpr,
        NUM_M_TILES: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
        TILE_T: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
        HAS_EXACT_TAIL: tl.constexpr,
        TOKS_PER_BLK: tl.constexpr,
        STRIDE_TBT: tl.constexpr,
        HK_CONST: tl.constexpr,
        MAX_TBT_IDX: tl.constexpr,
        IS_S4D: tl.constexpr = False,
        WRITE_LSE: tl.constexpr = True,
    ):
        """Native sm_89+ (Ada/Hopper/Blackwell) FP8-MMA Tensor Core paged decode.

        Unpacks 2-bit scalar (zero-LUT algebraic FMA), S4D-2b (1-KB L1 FP8 LUT),
        or 4-bit scalar (16-B L1 FP8 LUT) directly into float8e4nv for full-width
        FP8 Tensor Core QK^T and PV while keeping per-token scales and gated FP16
        rotated DC means in exact FP32.
        """
        PACK_D: tl.constexpr = (HEAD_DIM * BITS) // 8
        V_OFF: tl.constexpr = SUB_BLK * PACK_D
        KSC_OFF: tl.constexpr = 2 * V_OFF
        VSC_OFF: tl.constexpr = KSC_OFF + SUB_BLK * 2
        KMU_OFF: tl.constexpr = VSC_OFF + SUB_BLK * 2
        VMU_OFF: tl.constexpr = KMU_OFF + HEAD_DIM * 2

        pid_bm = tl.program_id(0)
        pid_b = pid_bm // NUM_M_TILES
        pid_m = pid_bm - pid_b * NUM_M_TILES
        pid_kv, pid_s = tl.program_id(1), tl.program_id(2)

        M_ACT: tl.constexpr = Q_LEN * NUM_KV_GROUPS
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_valid = offs_m < M_ACT
        q_step = tl.minimum(offs_m // NUM_KV_GROUPS, Q_LEN - 1)
        offs_g = tl.minimum(
            offs_m - (offs_m // NUM_KV_GROUPS) * NUM_KV_GROUPS, NUM_KV_GROUPS - 1
        )
        q_heads = pid_kv * NUM_KV_GROUPS + offs_g

        seq_len = tl.load(seq_lens_ptr + pid_b)
        past_len = seq_len - Q_LEN
        start_all = (
            tl.maximum(0, past_len - SLIDING_WINDOW + 1) if SLIDING_WINDOW > 0 else 0
        )
        eff_len = tl.maximum(0, seq_len - start_all)

        use_tail, tail_start, tail_rem, quant_end = False, seq_len, 0, seq_len
        if HAS_EXACT_TAIL and (SUB_BLK == 64):  # noqa: SIM102
            if eff_len > 0:
                cur_sub = (seq_len - 1) // 64
                t_rem = seq_len - cur_sub * 64
                if (t_rem < 64) and (
                    tl.load(tail_blk_table_ptr + pid_b * STRIDE_TBT) > 0
                ):
                    use_tail, tail_start, tail_rem, quant_end = (
                        True,
                        cur_sub * 64,
                        t_rem,
                        cur_sub * 64,
                    )

        t_start_all = start_all // TILE_T
        t_end_all = (quant_end + TILE_T - 1) // TILE_T
        n_tiles = tl.maximum(0, t_end_all - t_start_all)
        tiles_per_split = (n_tiles + NUM_SPLITS - 1) // NUM_SPLITS
        tile_lo = t_start_all + pid_s * tiles_per_split
        tile_hi = tl.minimum(t_end_all, tile_lo + tiles_per_split)
        if eff_len <= 0:
            tile_hi = tile_lo

        offs_t = tl.arange(0, TILE_T)
        offs_d = tl.arange(0, HEAD_DIM)
        offs_d2 = tl.arange(0, HEAD_DIM // 4)
        offs_d4 = tl.arange(0, HEAD_DIM // 2)
        mv2 = m_valid[:, None]

        q_base = (
            q_rot_ptr
            + pid_b * stride_qb
            + q_step[:, None] * stride_qq
            + q_heads[:, None] * stride_qh
        )
        q_f32 = tl.load(q_base + offs_d[None, :], mask=mv2, other=0.0).to(tl.float32)
        q_amax = tl.max(tl.abs(q_f32), axis=1)
        q_sc = tl.maximum(q_amax / 448.0, 1e-8)
        q_fp8 = (q_f32 / q_sc[:, None]).to(tl.float8e4nv)

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

        has_seq_sink, sink_slot = False, -1
        if HAS_EXACT_SINKS:  # noqa: SIM102
            if eff_len > 0:
                blk0 = tl.load(block_table_ptr + pid_b * stride_btb).to(tl.int64)
                sink_slot = tl.load(blk_to_sink_ptr + blk0)
                has_seq_sink = (sink_slot >= 0) and (start_all < 4)

        if HAS_EXACT_SINKS and pid_s == 0:  # noqa: SIM102
            if has_seq_sink:
                for st in tl.static_range(4):
                    if (st >= start_all) and (st < seq_len):
                        so = (
                            sink_slot * stride_sks
                            + st * stride_skt
                            + pid_kv * stride_skh
                        )
                        sk_v = tl.load(sink_k_ptr + so + offs_d).to(tl.float32)
                        sv_v = tl.load(sink_v_ptr + so + offs_d).to(tl.float32)
                        dot_s = scale * tl.sum(q_f32 * sk_v[None, :], axis=1)
                        alpha, ps, m_i, l_i = _sink_softmax_exp2(
                            dot_s,
                            st,
                            past_len,
                            q_step,
                            m_i,
                            l_i,
                            Q_LEN,
                            SLIDING_WINDOW,
                        )
                        acc = acc * alpha[:, None] + ps[:, None] * sv_v[None, :]

        if HAS_EXACT_TAIL and (SUB_BLK == 64) and pid_s == 0:  # noqa: SIM102
            if use_tail:
                q_f16 = q_f32.to(tl.float16)
                for tail_off in tl.static_range(0, 64, TILE_T):
                    if tail_off < tail_rem:
                        pos_t, valid_t, tk_b = _tail_addrs(
                            tail_off,
                            offs_t,
                            tail_start,
                            tail_rem,
                            start_all,
                            seq_len,
                            has_seq_sink,
                            tail_blk_table_ptr,
                            kv_bf16_ptr,
                            pid_b,
                            pid_kv,
                            stride_ts,
                            stride_tt,
                            stride_th,
                            HAS_EXACT_SINKS,
                            TOKS_PER_BLK,
                            STRIDE_TBT,
                            MAX_TBT_IDX,
                        )
                        vt2 = valid_t[:, None]
                        tk_16 = tl.load(
                            tk_b + offs_d[None, :], mask=vt2, other=0.0
                        ).to(tl.float16)
                        dt = tl.dot(q_f16, tl.trans(tk_16), out_dtype=tl.float32)
                        pt, alpha, m_i, l_i = _online_softmax_exp2_step(
                            scale * dt,
                            valid_t,
                            pos_t,
                            past_len,
                            q_step,
                            m_i,
                            l_i,
                            Q_LEN,
                            SLIDING_WINDOW,
                        )
                        tv_b = tk_b + HK_CONST * HEAD_DIM
                        tv_16 = tl.load(
                            tv_b + offs_d[None, :], mask=vt2, other=0.0
                        ).to(tl.float16)
                        acc = tl.dot(
                            pt.to(tl.float16),
                            tv_16,
                            acc * alpha[:, None],
                            out_dtype=tl.float32,
                        )

        for tile_idx in range(tile_lo, tile_hi):
            pos, valid, sub_off0, sub_base = _quant_tile_meta(
                tile_idx,
                offs_t,
                start_all,
                quant_end,
                has_seq_sink,
                block_table_ptr,
                kv_sub_ptr,
                pid_b,
                pid_kv,
                stride_btb,
                stride_cb,
                stride_cs,
                stride_ch,
                TILE_T,
                BLOCK_SIZE,
                SUB_BLK,
                HAS_EXACT_SINKS,
            )
            k_mu = tl.load(
                (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d
            ).to(tl.float32)
            q_dot_kmu = tl.sum(q_f32 * k_mu[None, :], axis=1)
            k_sc, g_k = _decode_sc_gate_i16(
                tl.load(
                    (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16))
                    + sub_off0
                    + offs_t,
                    mask=valid,
                    other=0,
                )
            )
            if IS_S4D:
                k_fp8 = _unpack_s4d_2b_lut_fp8_tile(
                    sub_base,
                    0,
                    sub_off0,
                    offs_t,
                    offs_d2,
                    valid,
                    cb_fp8_ptr,
                    TILE_T,
                    HEAD_DIM,
                )
            elif BITS == 2:
                k_fp8 = _unpack_2b_alg_fp8_tile(
                    sub_base, 0, sub_off0, offs_t, offs_d2, valid, TILE_T, HEAD_DIM
                )
            else:
                k_fp8 = _unpack_4b_lut_fp8_tile(
                    sub_base,
                    0,
                    sub_off0,
                    offs_t,
                    offs_d4,
                    valid,
                    cb_fp8_ptr,
                    TILE_T,
                    HEAD_DIM,
                )
            dz = tl.dot(q_fp8, tl.trans(k_fp8), out_dtype=tl.float32) * q_sc[:, None]
            p, alpha, m_i, l_i = _online_softmax_exp2_step(
                scale * (dz * k_sc[None, :] + q_dot_kmu[:, None] * g_k[None, :]),
                valid,
                pos,
                past_len,
                q_step,
                m_i,
                l_i,
                Q_LEN,
                SLIDING_WINDOW,
            )
            v_sc, g_v = _decode_sc_gate_i16(
                tl.load(
                    (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16))
                    + sub_off0
                    + offs_t,
                    mask=valid,
                    other=0,
                )
            )
            if IS_S4D:
                v_fp8 = _unpack_s4d_2b_lut_fp8_tile(
                    sub_base,
                    V_OFF,
                    sub_off0,
                    offs_t,
                    offs_d2,
                    valid,
                    cb_fp8_ptr,
                    TILE_T,
                    HEAD_DIM,
                )
            elif BITS == 2:
                v_fp8 = _unpack_2b_alg_fp8_tile(
                    sub_base, V_OFF, sub_off0, offs_t, offs_d2, valid, TILE_T, HEAD_DIM
                )
            else:
                v_fp8 = _unpack_4b_lut_fp8_tile(
                    sub_base,
                    V_OFF,
                    sub_off0,
                    offs_t,
                    offs_d4,
                    valid,
                    cb_fp8_ptr,
                    TILE_T,
                    HEAD_DIM,
                )
            acc = acc * alpha[:, None]
            pw = p * v_sc[None, :]
            pw_amax = tl.max(pw, axis=1)
            pw_sc = tl.maximum(pw_amax / 448.0, 1e-8)
            pw_fp8 = (pw / pw_sc[:, None]).to(tl.float8e4nv)
            acc += tl.dot(pw_fp8, v_fp8, out_dtype=tl.float32) * pw_sc[:, None]
            pgs = tl.sum(p * g_v[None, :], axis=1)[:, None]
            v_mu = tl.load(
                (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d
            ).to(tl.float32)
            acc += pgs * v_mu[None, :]

        inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
        mo_base = (
            mid_o_ptr
            + pid_b * stride_mob
            + q_step[:, None] * stride_moq
            + q_heads[:, None] * stride_moh
            + pid_s * stride_mos
        )
        tl.store(mo_base + offs_d[None, :], acc * inv_l, mask=mv2)
        if WRITE_LSE:
            tl.store(
                mid_lse_ptr
                + pid_b * stride_lb
                + q_step * stride_lq
                + q_heads * stride_lh
                + pid_s,
                tl.where(
                    l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1e-30)), -float("inf")
                ),
                mask=m_valid,
            )


def _quantize_rotated_tensor_cpu(
    x_rot: torch.Tensor,
    bits: int,
    preset: ManifoldPreset,
    gate: torch.Tensor | None = None,
    is_value: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_sq = x_rot.pow(2).sum(dim=-1, keepdim=True)
    rms = (x_sq / float(x_rot.shape[-1]) + 1e-12).sqrt()
    if preset.use_s4d:
        packed = s4d_encode_4d(x_rot / rms)
        q_z = s4d_decode_4d(packed)
    else:
        cb, thr = get_lloyd_max_codebook(bits, x_rot.device)
        codes = torch.bucketize((x_rot / rms).contiguous(), thr)
        q_z = cb[codes]
        packed = pack_bits(codes, bits)
    num = (x_rot * q_z).sum(dim=-1, keepdim=True)
    use_proj = preset.v_use_proj_exact if is_value else True
    sc = (
        torch.where(num > 1e-12, x_sq / num.clamp_min(1e-12), torch.zeros_like(x_sq))
        if use_proj
        else num / q_z.pow(2).sum(dim=-1, keepdim=True).add(1e-12)
    )
    g_t = (
        gate
        if gate is not None
        else torch.zeros(x_rot.shape[:2], device=x_rot.device, dtype=torch.uint8)
    )
    sc_u16 = pack_scale_gate_u16(sc.squeeze(-1), g_t)
    return packed, sc_u16.view(torch.uint8).reshape(*x_rot.shape[:2], 2)


def _compute_full_subblock_dc(
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    kv_sub4d: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int,
    sub_blk: int,
    layout: dict[str, tuple[int, int]],
    sink_token_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    N, Hk, D = k_rot.shape
    device = k_rot.device
    n_sub = block_size // sub_blk
    valid = slot_mapping >= 0
    if not bool(valid.any()):
        return None
    sub_ids = torch.where(
        valid, slot_mapping // sub_blk, torch.full_like(slot_mapping, -1)
    )
    _, inv, counts = torch.unique(
        sub_ids[valid], return_inverse=True, return_counts=True
    )
    full_mask = counts == sub_blk
    if not bool(full_mask.any()):
        return None
    M = int(full_mask.sum().item())
    full_tok_idx = valid.nonzero(as_tuple=False).squeeze(-1)[full_mask[inv]]
    full_sub_of_tok = sub_ids[full_tok_idx]
    order = torch.argsort(full_sub_of_tok, stable=True)
    sorted_idx = full_tok_idx[order].view(M, sub_blk)
    sorted_subs = full_sub_of_tok[order].view(M, sub_blk)[:, 0]

    k_grp, v_grp = k_rot[sorted_idx].float(), v_rot[sorted_idx].float()
    if sink_token_mask is not None:
        w = (~sink_token_mask[sorted_idx]).float().unsqueeze(-1).unsqueeze(-1)
    else:
        k_norm = k_grp.square().sum(dim=-1).sqrt()
        w = (
            (k_norm <= 3.0 * k_norm.median(dim=1, keepdim=True).values.clamp_min(1e-6))
            .float()
            .unsqueeze(-1)
        )
    cnt = w.sum(dim=1).clamp_min(1.0)
    k_mu_fp16 = (
        ((k_grp * w).sum(dim=1) / cnt).clamp(-65504.0, 65504.0).to(torch.float16)
    ).contiguous()
    v_mu_fp16 = (
        ((v_grp * w).sum(dim=1) / cnt).clamp(-65504.0, 65504.0).to(torch.float16)
    ).contiguous()
    sb, ss_ = sorted_subs // n_sub, sorted_subs % n_sub
    kmu0, kmu1 = layout["k_mu"]
    vmu0, vmu1 = layout["v_mu"]
    kv_sub4d[sb, ss_, :, kmu0:kmu1] = k_mu_fp16.view(torch.uint8)
    kv_sub4d[sb, ss_, :, vmu0:vmu1] = v_mu_fp16.view(torch.uint8)

    kd = k_grp - k_mu_fp16.float().unsqueeze(1)
    vd = v_grp - v_mu_fp16.float().unsqueeze(1)
    gk = kd.square().sum(dim=-1) < k_grp.square().sum(dim=-1)
    gv = vd.square().sum(dim=-1) < v_grp.square().sum(dim=-1)
    k_gate = torch.zeros((N, Hk), device=device, dtype=torch.uint8)
    v_gate = torch.zeros((N, Hk), device=device, dtype=torch.uint8)
    flat_idx = sorted_idx.reshape(-1)
    k_rot[flat_idx] = (
        torch.where(gk.unsqueeze(-1), kd, k_grp).reshape(-1, Hk, D).to(k_rot.dtype)
    )
    v_rot[flat_idx] = (
        torch.where(gv.unsqueeze(-1), vd, v_grp).reshape(-1, Hk, D).to(v_rot.dtype)
    )
    k_gate[flat_idx] = gk.reshape(-1, Hk).to(torch.uint8)
    v_gate[flat_idx] = gv.reshape(-1, Hk).to(torch.uint8)
    return k_gate, v_gate


def _launch_planar_store(
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    kv_sub4d: torch.Tensor,
    sm: torch.Tensor,
    cb: torch.Tensor,
    thr: torch.Tensor,
    block_size: int,
    sub_blk: int,
    preset: ManifoldPreset,
    k_gate: torch.Tensor | None = None,
    v_gate: torch.Tensor | None = None,
) -> None:
    N, Hk, D = k_rot.shape
    has_gates = k_gate is not None and v_gate is not None
    dg = k_gate if k_gate is not None else kv_sub4d
    dvg = v_gate if v_gate is not None else kv_sub4d
    _manifold_store_planar_kernel[(N, Hk)](
        k_rot,
        v_rot,
        dg,
        dvg,
        kv_sub4d,
        sm,
        cb,
        thr,
        k_rot.stride(0),
        k_rot.stride(1),
        v_rot.stride(0),
        v_rot.stride(1),
        dg.stride(0) if has_gates else 0,
        dg.stride(1) if has_gates else 0,
        kv_sub4d.stride(0),
        kv_sub4d.stride(1),
        kv_sub4d.stride(2),
        BLOCK_SIZE=block_size,
        SUB_BLK=sub_blk,
        HEAD_DIM=D,
        BITS=preset.k_bits,
        V_USE_PROJ_EXACT=preset.v_use_proj_exact,
        HAS_GATES=has_gates,
        IS_S4D=preset.use_s4d,
    )


def find_contiguous_full_subblocks(
    sm: torch.Tensor, sub_blk: int
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, bool]:
    """Identify all contiguous aligned `sub_blk`-token runs in `slot_mapping`.

    Returns `(tok_starts, sub_ids, rem_idx, rem_has_full)` where:
      - `tok_starts` (int64, shape `(M,)`) are start offsets in `sm` for each full
        contiguous subblock (non-overlapping because `sm[i] % sub_blk == 0`).
      - `sub_ids` (int64, shape `(M,)`) are `sm[tok_starts] // sub_blk`.
      - `rem_idx` (int64 or None) are remaining valid token indices (`sm >= 0`) not
        covered by `tok_starts`, or `None` when every token is covered.
      - `rem_has_full` is True iff any non-contiguous subblock in `rem_idx` still
        accumulates `sub_blk` tokens (scattered/permuted slots).
    Returns `(None, None, None, True)` when no contiguous full subblocks exist.
    """
    N = sm.shape[0]
    if sub_blk < 2 or N < sub_blk or (sub_blk & (sub_blk - 1)) != 0:
        return None, None, None, True
    sm64 = (
        sm
        if sm.dtype == torch.int64 and sm.is_contiguous()
        else sm.to(torch.int64).contiguous()
    )
    is_step = (sm64[1:] == (sm64[:-1] + 1)) & (sm64[:-1] >= 0)
    cs = torch.empty(N, device=sm64.device, dtype=torch.int32)
    cs[0] = 0
    torch.cumsum(is_step, dim=0, dtype=torch.int32, out=cs[1:])
    m_cand = N - sub_blk + 1
    starts_cand = sm64[:m_cand]
    full_mask = (
        (starts_cand >= 0)
        & ((starts_cand & (sub_blk - 1)) == 0)
        & ((cs[sub_blk - 1 :] - cs[:m_cand]) == (sub_blk - 1))
    )
    tok_starts = full_mask.nonzero(as_tuple=False).squeeze(-1)
    m_full = int(tok_starts.numel())
    if m_full == 0:
        return None, None, None, True
    sub_ids = (sm64[tok_starts] // sub_blk).contiguous()
    if m_full * sub_blk == N:
        return tok_starts.contiguous(), sub_ids, None, False
    covered = torch.zeros(N, device=sm64.device, dtype=torch.bool)
    ar = torch.arange(sub_blk, device=sm64.device, dtype=torch.int64)
    covered[(tok_starts[:, None] + ar[None, :]).reshape(-1)] = True
    rem_idx = (~covered & (sm64 >= 0)).nonzero(as_tuple=False).squeeze(-1)
    if rem_idx.numel() == 0:
        return tok_starts.contiguous(), sub_ids, None, False
    rem_has_full = False
    if rem_idx.numel() >= sub_blk:
        _, cnts = torch.unique(sm64[rem_idx] // sub_blk, return_counts=True)
        rem_has_full = bool((cnts == sub_blk).any())
    return tok_starts.contiguous(), sub_ids, rem_idx.contiguous(), rem_has_full


def manifold_store(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    R_k_mat: torch.Tensor | None = None,
    sink_token_mask: torch.Tensor | None = None,
    contig_hint: bool | None = None,
    return_rotated: bool = False,
    subblock_plan: tuple[
        torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, bool
    ]
    | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    N, Hk, D = key.shape
    if N == 0:
        return (None, None) if return_rotated else None  # type: ignore[return-value]
    _, block_size, _, ss = kv_cache.shape
    sub_blk = dc_subblock_size(block_size)
    expected_ss = slot_size(D, preset, block_size=block_size)
    if ss < expected_ss:
        raise ValueError(
            f"kv_cache slot_size={ss} < expected {expected_ss} for {preset.name} "
            f"(block_size={block_size})"
        )
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
    layout = subblock_layout(D, preset, sub_blk=sub_blk)
    on_gpu = key.is_cuda or getattr(key, "is_xpu", False)
    work_dtype = (
        key.dtype if key.dtype in (torch.bfloat16, torch.float16) else torch.float32
    )
    R_v = _cast_r(R_mat, key.device, work_dtype)
    R_k = _cast_r(R_k_mat, key.device, work_dtype) if R_k_mat is not None else R_v
    k_in = key if key.dtype == work_dtype else key.to(work_dtype)
    v_in = value if value.dtype == work_dtype else value.to(work_dtype)
    k_rot = torch.matmul(k_in, R_k).contiguous()
    v_rot = torch.matmul(v_in, R_v).contiguous()
    sm = (
        slot_mapping
        if slot_mapping.dtype == torch.int64 and slot_mapping.is_contiguous()
        else slot_mapping.to(torch.int64).contiguous()
    )
    can_triton = (
        HAVE_TRITON and on_gpu and (D & (D - 1)) == 0 and preset.k_bits == preset.v_bits
    )
    if can_triton:
        if preset.use_s4d:
            cb = _get_s4d_shapes_f32(key.device)
            thr = cb
        elif preset.k_bits == 5:
            cb, thr = get_lloyd_max_5b_pos(key.device)
        else:
            cb, thr = get_lloyd_max_codebook(preset.k_bits, key.device)
        if (
            sub_blk <= N
            and (sub_blk & (sub_blk - 1)) == 0
            and not _is_graph_capturing(key.device)
        ):
            tok_starts: torch.Tensor | None = None
            sub_ids: torch.Tensor | None = None
            rem_idx: torch.Tensor | None = None
            rem_has_full = False
            if subblock_plan is not None:
                tok_starts, sub_ids, rem_idx, rem_has_full = subblock_plan
            elif contig_hint is True:
                m_fast = N // sub_blk
                aligned_n = m_fast * sub_blk
                tok_starts = torch.arange(
                    0, aligned_n, sub_blk, device=key.device, dtype=torch.int64
                )
                sub_ids = (sm[tok_starts] // sub_blk).contiguous()
                if aligned_n < N:
                    rem_idx = torch.arange(
                        aligned_n, N, device=key.device, dtype=torch.int64
                    )
            elif contig_hint is not False:
                tok_starts, sub_ids, rem_idx, rem_has_full = (
                    find_contiguous_full_subblocks(sm, sub_blk)
                )

            if tok_starts is not None and sub_ids is not None and tok_starts.numel() > 0:
                has_sm = sink_token_mask is not None
                sm_u8 = (
                    sink_token_mask.to(torch.uint8).contiguous()
                    if sink_token_mask is not None
                    else kv_sub4d
                )
                _manifold_store_fused_subblock_kernel[(tok_starts.shape[0], Hk)](
                    k_rot,
                    v_rot,
                    kv_sub4d,
                    sub_ids,
                    tok_starts,
                    sm_u8,
                    cb,
                    thr,
                    k_rot.stride(0),
                    k_rot.stride(1),
                    v_rot.stride(0),
                    v_rot.stride(1),
                    kv_sub4d.stride(0),
                    kv_sub4d.stride(1),
                    kv_sub4d.stride(2),
                    N_SUB=block_size // sub_blk,
                    SUB_BLK=sub_blk,
                    HEAD_DIM=D,
                    BITS=preset.k_bits,
                    V_USE_PROJ_EXACT=preset.v_use_proj_exact,
                    HAS_SINK_MASK=has_sm,
                    IS_S4D=preset.use_s4d,
                )
                if rem_idx is not None and rem_idx.numel() > 0:
                    k_rem = k_rot[rem_idx].contiguous()
                    v_rem = v_rot[rem_idx].contiguous()
                    sm_rem = sm[rem_idx].contiguous()
                    kg_rem: torch.Tensor | None = None
                    vg_rem: torch.Tensor | None = None
                    if rem_has_full:
                        gates_rem = _compute_full_subblock_dc(
                            k_rem,
                            v_rem,
                            kv_sub4d,
                            sm_rem,
                            block_size,
                            sub_blk,
                            layout,
                            sink_token_mask=(
                                sink_token_mask[rem_idx]
                                if sink_token_mask is not None
                                else None
                            ),
                        )
                        if gates_rem is not None:
                            kg_rem, vg_rem = gates_rem
                    _launch_planar_store(
                        k_rem,
                        v_rem,
                        kv_sub4d,
                        sm_rem,
                        cb,
                        thr,
                        block_size,
                        sub_blk,
                        preset,
                        kg_rem,
                        vg_rem,
                    )
                return (k_rot, v_rot) if return_rotated else None

    k_gate: torch.Tensor | None = None
    v_gate: torch.Tensor | None = None
    k_work, v_work = (
        (k_rot.clone(), v_rot.clone()) if return_rotated else (k_rot, v_rot)
    )
    if sub_blk <= N and not _is_graph_capturing(key.device):
        gates = _compute_full_subblock_dc(
            k_work,
            v_work,
            kv_sub4d,
            sm,
            block_size,
            sub_blk,
            layout,
            sink_token_mask=sink_token_mask,
        )
        if gates is not None:
            k_gate, v_gate = gates

    if can_triton:
        _launch_planar_store(
            k_work,
            v_work,
            kv_sub4d,
            sm,
            cb,
            thr,
            block_size,
            sub_blk,
            preset,
            k_gate,
            v_gate,
        )
        return (k_rot, v_rot) if return_rotated else None

    k_codes, k_sc_b = _quantize_rotated_tensor_cpu(
        k_work.float(), preset.k_bits, preset, gate=k_gate, is_value=False
    )
    v_codes, v_sc_b = _quantize_rotated_tensor_cpu(
        v_work.float(), preset.v_bits, preset, gate=v_gate, is_value=True
    )
    kp, vp = (D * preset.k_bits) // 8, (D * preset.v_bits) // 8
    k0, v0 = layout["k_codes"][0], layout["v_codes"][0]
    ksc0, vsc0 = layout["k_sc"][0], layout["v_sc"][0]
    valid_idx = (sm >= 0).nonzero(as_tuple=False).squeeze(-1)
    for i in range(valid_idx.numel()):
        vi = int(valid_idx[i].item())
        s_i = int(sm[vi].item())
        pb, rem = divmod(s_i, block_size)
        sb, ot = divmod(rem, sub_blk)
        kv_sub4d[pb, sb, :, k0 + ot * kp : k0 + (ot + 1) * kp] = k_codes[vi]
        kv_sub4d[pb, sb, :, v0 + ot * vp : v0 + (ot + 1) * vp] = v_codes[vi]
        kv_sub4d[pb, sb, :, ksc0 + ot * 2 : ksc0 + (ot + 1) * 2] = k_sc_b[vi]
        kv_sub4d[pb, sb, :, vsc0 + ot * 2 : vsc0 + (ot + 1) * 2] = v_sc_b[vi]
    return (k_rot, v_rot) if return_rotated else None


def _dequant_planar_subblock(
    kv_sub_slice: torch.Tensor,
    head_dim: int,
    sub_blk: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    R_k_inv_mat: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    rotated_space: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, Hk, _ = kv_sub_slice.shape
    layout = subblock_layout(head_dim, preset, sub_blk=sub_blk)
    kp, vp = (head_dim * preset.k_bits) // 8, (head_dim * preset.v_bits) // 8
    k_raw = kv_sub_slice[:, :, layout["k_codes"][0] : layout["k_codes"][1]].reshape(
        M, Hk, sub_blk, kp
    )
    v_raw = kv_sub_slice[:, :, layout["v_codes"][0] : layout["v_codes"][1]].reshape(
        M, Hk, sub_blk, vp
    )
    if preset.use_s4d:
        k_q = s4d_decode_4d(k_raw)
        v_q = s4d_decode_4d(v_raw)
    else:
        cb_k = get_lloyd_max_codebook(preset.k_bits, kv_sub_slice.device)[0]
        cb_v = get_lloyd_max_codebook(preset.v_bits, kv_sub_slice.device)[0]
        k_q = cb_k[unpack_bits(k_raw, preset.k_bits, head_dim)]
        v_q = cb_v[unpack_bits(v_raw, preset.v_bits, head_dim)]
    k_sc, g_k = unpack_scale_gate_u16(
        kv_sub_slice[:, :, layout["k_sc"][0] : layout["k_sc"][1]]
        .contiguous()
        .view(torch.uint16)
        .reshape(M, Hk, sub_blk)
    )
    v_sc, g_v = unpack_scale_gate_u16(
        kv_sub_slice[:, :, layout["v_sc"][0] : layout["v_sc"][1]]
        .contiguous()
        .view(torch.uint16)
        .reshape(M, Hk, sub_blk)
    )
    k_mu = (
        kv_sub_slice[:, :, layout["k_mu"][0] : layout["k_mu"][1]]
        .contiguous()
        .view(torch.float16)
        .float()
    )
    v_mu = (
        kv_sub_slice[:, :, layout["v_mu"][0] : layout["v_mu"][1]]
        .contiguous()
        .view(torch.float16)
        .float()
    )
    k_rot = (
        (k_q * k_sc.unsqueeze(-1) + g_k.unsqueeze(-1) * k_mu.unsqueeze(2))
        .transpose(1, 2)
        .contiguous()
    )
    v_rot = (
        (v_q * v_sc.unsqueeze(-1) + g_v.unsqueeze(-1) * v_mu.unsqueeze(2))
        .transpose(1, 2)
        .contiguous()
    )
    if rotated_space:
        return k_rot.to(out_dtype), v_rot.to(out_dtype)
    R_T = R_mat.to(device=kv_sub_slice.device, dtype=torch.float32).T.contiguous()
    R_k_inv = (
        R_k_inv_mat.to(device=kv_sub_slice.device, dtype=torch.float32)
        if R_k_inv_mat is not None
        else R_T
    )
    return torch.matmul(k_rot, R_k_inv).to(out_dtype), torch.matmul(v_rot, R_T).to(
        out_dtype
    )


def manifold_dequant_kv(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    head_dim: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    R_k_inv_mat: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    rotated_space: bool = False,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    _, block_size, Hk, _ = kv_cache.shape
    sub_blk = dc_subblock_size(block_size)
    n_sub = block_size // sub_blk
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
    R_T = R_mat.to(device=kv_cache.device, dtype=torch.float32).T.contiguous()
    R_k_inv = (
        R_k_inv_mat.to(device=kv_cache.device, dtype=torch.float32)
        if R_k_inv_mat is not None
        else R_T
    )
    ks: list[torch.Tensor] = []
    vs: list[torch.Tensor] = []
    for b in range(seq_lens.shape[0]):
        L = int(seq_lens[b].item())
        if L == 0:
            empty = torch.empty(
                (0, Hk, head_dim), device=kv_cache.device, dtype=out_dtype
            )
            ks.append(empty)
            vs.append(empty.clone())
            continue
        n_blk = (L + block_size - 1) // block_size
        blks = block_table[b, :n_blk].long()
        n_subs_needed = (L + sub_blk - 1) // sub_blk
        b_idx = blks.unsqueeze(1).expand(n_blk, n_sub).reshape(-1)[:n_subs_needed]
        s_idx = (
            torch.arange(n_sub, device=kv_cache.device)
            .unsqueeze(0)
            .expand(n_blk, n_sub)
            .reshape(-1)[:n_subs_needed]
        )
        kb, vb = _dequant_planar_subblock(
            kv_sub4d[b_idx, s_idx],
            head_dim,
            sub_blk,
            R_mat,
            preset,
            R_k_inv_mat=R_k_inv_mat,
            out_dtype=out_dtype,
            rotated_space=rotated_space,
        )
        kb = kb.reshape(n_subs_needed * sub_blk, Hk, head_dim)[:L]
        vb = vb.reshape(n_subs_needed * sub_blk, Hk, head_dim)[:L]
        if sink_k is not None and sink_v is not None and blk_to_sink is not None:
            s_slot = int(blk_to_sink[int(blks[0].item())].item())
            if s_slot >= 0:
                ns = min(NUM_EXACT_SINKS, L)
                sk, sv = sink_k[s_slot, :ns].float(), sink_v[s_slot, :ns].float()
                if not rotated_space:
                    sk, sv = torch.matmul(sk, R_k_inv), torch.matmul(sv, R_T)
                kb[:ns], vb[:ns] = sk.to(out_dtype), sv.to(out_dtype)
        ks.append(kb)
        vs.append(vb)
    return ks, vs


def manifold_unpack_paged_to_bf16(
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    kv_len: int,
    head_dim: int,
    preset: ManifoldPreset,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    sink_slot: int | None = None,
) -> None:
    _, block_size, Hk, _ = kv_cache.shape
    sub_blk = dc_subblock_size(block_size)
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
    bt = (
        block_table_row
        if block_table_row.dtype == torch.int32 and block_table_row.is_contiguous()
        else block_table_row.to(torch.int32).contiguous()
    )
    cb_unpack = (
        _get_s4d_lut_f32(kv_cache.device)
        if preset.use_s4d
        else _get_unpack_cb_f32(preset.k_bits, kv_cache.device)
    )
    _manifold_unpack_paged_planar_kernel[((kv_len + sub_blk - 1) // sub_blk, Hk)](
        kv_sub4d,
        bt,
        cb_unpack,
        k_out,
        v_out,
        kv_len,
        kv_sub4d.stride(0),
        kv_sub4d.stride(1),
        kv_sub4d.stride(2),
        k_out.stride(0),
        k_out.stride(1),
        BLOCK_SIZE=block_size,
        SUB_BLK=sub_blk,
        HEAD_DIM=head_dim,
        BITS=preset.k_bits,
        IS_S4D=preset.use_s4d,
        num_warps=4,
    )
    if sink_k is not None and sink_v is not None and kv_len > 0:
        s_slot = (
            sink_slot
            if sink_slot is not None
            else (
                int(blk_to_sink[int(bt[0].item())].item())
                if blk_to_sink is not None
                else -1
            )
        )
        if s_slot >= 0:
            ns = min(NUM_EXACT_SINKS, kv_len)
            k_out[:ns].copy_(sink_k[s_slot, :ns].to(k_out.dtype))
            v_out[:ns].copy_(sink_v[s_slot, :ns].to(v_out.dtype))


def _launch_tail_op(
    kv_cache: torch.Tensor,
    bt: torch.Tensor,
    sl: torch.Tensor,
    tbt: torch.Tensor,
    head_dim: int,
    preset: ManifoldPreset,
    toks_per_blk: int,
    k_rot: torch.Tensor | None = None,
    v_rot: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
) -> None:
    _, block_size, Hk, ss = kv_cache.shape
    kv_sub4d = as_planar_subblocks(kv_cache, TAIL_SUB_BLK)
    if preset.use_s4d:
        cb = _get_s4d_shapes_f32(kv_cache.device)
        thr = cb
    elif preset.k_bits == 5:
        cb, thr = get_lloyd_max_5b_pos(kv_cache.device)
    else:
        cb, thr = get_lloyd_max_codebook(preset.k_bits, kv_cache.device)
    do_append = k_rot is not None and v_rot is not None
    kr = k_rot if k_rot is not None else cb
    vr = v_rot if v_rot is not None else cb
    has_sinks = (
        do_append
        and blk_to_sink is not None
        and sink_k is not None
        and sink_v is not None
    )
    b2s_p = blk_to_sink if blk_to_sink is not None and has_sinks else sl
    sk_p = sink_k if sink_k is not None and has_sinks else kr
    sv_p = sink_v if sink_v is not None and has_sinks else vr
    kv_bf16 = _kv_as_bf16_blocks(kv_cache)
    _manifold_tail_update_and_flush_kernel[(bt.shape[0], Hk)](
        kr,
        vr,
        bt,
        sl,
        b2s_p,
        sk_p,
        sv_p,
        kv_bf16,
        tbt,
        kv_sub4d,
        cb,
        thr,
        kr.stride(0) if do_append else 0,
        kr.stride(1) if do_append else 0,
        vr.stride(0) if do_append else 0,
        vr.stride(1) if do_append else 0,
        bt.stride(0),
        sk_p.stride(0) if has_sinks else 0,
        sk_p.stride(1) if has_sinks else 0,
        sk_p.stride(2) if has_sinks else 0,
        kv_bf16.stride(0),
        2 * Hk * head_dim,
        head_dim,
        kv_sub4d.stride(0),
        kv_sub4d.stride(1),
        kv_sub4d.stride(2),
        BLOCK_SIZE=block_size,
        HEAD_DIM=head_dim,
        BITS=preset.k_bits,
        V_USE_PROJ_EXACT=preset.v_use_proj_exact,
        DO_APPEND=do_append,
        HAS_EXACT_SINKS=has_sinks,
        TOKS_PER_BLK=toks_per_blk,
        STRIDE_TBT=tbt.stride(0),
        HK_CONST=Hk,
        IS_S4D=preset.use_s4d,
    )


def manifold_tail_update_and_flush(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    R_v: torch.Tensor,
    R_k: torch.Tensor,
    preset: ManifoldPreset,
    tail_blk_table: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
) -> None:
    B, _, D = key.shape
    block_size, ss = kv_cache.shape[1], kv_cache.shape[3]
    if tail_blk_table is None or B == 0 or dc_subblock_size(block_size) != TAIL_SUB_BLK:
        return
    k_tail, toks_per_blk = compute_bp_tail_layout(block_size, ss, D)
    on_gpu = key.is_cuda or getattr(key, "is_xpu", False)
    if (
        k_tail <= 0
        or toks_per_blk <= 0
        or not (
            HAVE_TRITON
            and on_gpu
            and (D & (D - 1)) == 0
            and preset.k_bits == preset.v_bits
        )
    ):
        return
    work_dtype = (
        key.dtype if key.dtype in (torch.bfloat16, torch.float16) else torch.float32
    )
    k_rot = torch.matmul(
        key if key.dtype == work_dtype else key.to(work_dtype),
        _cast_r(R_k, key.device, work_dtype),
    ).contiguous()
    v_rot = torch.matmul(
        value if value.dtype == work_dtype else value.to(work_dtype),
        _cast_r(R_v, key.device, work_dtype),
    ).contiguous()
    bt = (
        block_table
        if block_table.dtype == torch.int32 and block_table.is_contiguous()
        else block_table.to(torch.int32).contiguous()
    )
    sl = (
        seq_lens
        if seq_lens.dtype == torch.int32 and seq_lens.is_contiguous()
        else seq_lens.to(torch.int32).contiguous()
    )
    tbt = (
        tail_blk_table
        if tail_blk_table.dtype == torch.int32 and tail_blk_table.is_contiguous()
        else tail_blk_table.to(torch.int32).contiguous()
    )
    _launch_tail_op(
        kv_cache,
        bt,
        sl,
        tbt,
        D,
        preset,
        toks_per_blk,
        k_rot=k_rot,
        v_rot=v_rot,
        blk_to_sink=blk_to_sink,
        sink_k=sink_k,
        sink_v=sink_v,
    )


def manifold_tail_flush_subblock(
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    completed_seq_len: int,
    preset: ManifoldPreset,
    head_dim: int,
    tail_blk_row: torch.Tensor | None = None,
) -> None:
    block_size, ss = kv_cache.shape[1], kv_cache.shape[3]
    if (
        tail_blk_row is None
        or completed_seq_len <= 0
        or (completed_seq_len & 63) != 0
        or dc_subblock_size(block_size) != TAIL_SUB_BLK
        or not HAVE_TRITON
        or not (kv_cache.is_cuda or getattr(kv_cache, "is_xpu", False))
        or (head_dim & (head_dim - 1)) != 0
        or preset.k_bits != preset.v_bits
    ):
        return
    k_tail, toks_per_blk = compute_bp_tail_layout(block_size, ss, head_dim)
    if k_tail <= 0 or toks_per_blk <= 0:
        return
    _launch_tail_op(
        kv_cache,
        block_table_row.unsqueeze(0).to(torch.int32).contiguous(),
        torch.tensor([completed_seq_len], device=kv_cache.device, dtype=torch.int32),
        tail_blk_row.unsqueeze(0).to(torch.int32).contiguous(),
        head_dim,
        preset,
        toks_per_blk,
    )


def _launch_splitk(
    q_rot: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    R_v: torch.Tensor,
    preset: ManifoldPreset,
    scale: float,
    sw: int,
    sinks: torch.Tensor | None,
    num_splits: int | None,
    max_seq_len: int | None,
    out_dtype: torch.dtype,
    exact_sink_k: torch.Tensor | None = None,
    exact_sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    tail_blk_table: torch.Tensor | None = None,
) -> torch.Tensor:
    B, q_len, Hq, D = q_rot.shape
    _, block_size, Hk, ss = kv_cache.shape
    num_kv_groups = Hq // Hk
    is_xpu = getattr(q_rot, "is_xpu", False)
    sub_blk = dc_subblock_size(block_size)
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
    bt = (
        block_table
        if block_table.dtype == torch.int32 and block_table.is_contiguous()
        else block_table.to(torch.int32).contiguous()
    )
    sl = (
        seq_lens
        if seq_lens.dtype == torch.int32 and seq_lens.is_contiguous()
        else seq_lens.to(torch.int32).contiguous()
    )
    # Empirically, 4-way planar FP16-LUT Tensor Core decode (zero tl.join/reshape)
    # beats FP8-MMA on HBM-bound GQA decode (M < 32), while FP8-MMA excels on
    # compute-bound MLA / multi-token verify (M >= 32) or when explicitly requested.
    m_act = q_len * num_kv_groups
    force_fp8 = os.environ.get("VLLM_MANIFOLD_FP8_MMA", "").strip() in (
        "1",
        "true",
        "yes",
    )
    can_fp8_hw = _supports_fp8_mma(q_rot.device) and preset.k_bits in (2, 4)
    want_fp8_mma = can_fp8_hw and (force_fp8 or m_act >= 32)
    tile_t = (
        min(sub_blk, 32 if want_fp8_mma else 16)
        if D >= 512
        else (min(sub_blk, 32) if D >= 256 or is_xpu else min(sub_blk, 64))
    )
    if num_splits is not None:
        ns = min(64, 1 << (max(1, num_splits).bit_length() - 1))
    elif max_seq_len is not None:
        ns = _choose_num_splits(
            B,
            Hk,
            max_seq_len,
            tile_t,
            is_xpu=is_xpu,
            num_sms=_get_num_sms(q_rot.device),
        )
    else:
        ns = 32 if is_xpu else 16

    block_m = 16
    num_m_tiles = (m_act + block_m - 1) // block_m
    write_lse = (ns > 1) or (sinks is not None)
    mid_o = torch.empty((B, q_len, Hq, ns, D), device=q_rot.device, dtype=torch.float32)
    mid_lse = (
        torch.empty((B, q_len, Hq, ns), device=q_rot.device, dtype=torch.float32)
        if write_lse
        else mid_o
    )
    use_fp8_mma = want_fp8_mma and tile_t >= 32
    if use_fp8_mma:
        cb = (
            _get_s4d_lut_fp8(q_rot.device)
            if preset.use_s4d
            else _get_cb_fp8(preset.k_bits, q_rot.device)
        )
    else:
        cb = (
            _get_s4d_lut_fp16(q_rot.device)
            if preset.use_s4d
            else _get_cb_fp16(preset.k_bits, q_rot.device)
        )

    has_sinks = (
        exact_sink_k is not None
        and exact_sink_v is not None
        and blk_to_sink is not None
        and sinks is None
    )
    sk_p = exact_sink_k if has_sinks and exact_sink_k is not None else q_rot
    sv_p = exact_sink_v if has_sinks and exact_sink_v is not None else q_rot
    b2s_p = blk_to_sink if has_sinks and blk_to_sink is not None else sl

    k_tail, toks_per_blk = (
        compute_bp_tail_layout(block_size, ss, D)
        if (tail_blk_table is not None and sub_blk == 64)
        else (0, 1)
    )
    has_tail = k_tail > 0 and toks_per_blk > 0 and tail_blk_table is not None
    if has_tail and tail_blk_table is not None:
        kv_bf16 = _kv_as_bf16_blocks(kv_cache)
        tbt = (
            tail_blk_table
            if tail_blk_table.dtype == torch.int32 and tail_blk_table.is_contiguous()
            else tail_blk_table.to(torch.int32).contiguous()
        )
        t_ss, t_st, t_sh = kv_bf16.stride(0), 2 * Hk * D, D
        stride_tbt, max_tbt_idx = tbt.stride(0), max(0, k_tail - 1)
    else:
        kv_bf16, tbt = q_rot, sl
        t_ss = t_st = t_sh = 0
        stride_tbt, max_tbt_idx = 8, 7

    decode_kernel = (
        _manifold_paged_decode_fp8mma_kernel
        if use_fp8_mma
        else _manifold_paged_decode_splitk_kernel
    )
    decode_kernel[(B * num_m_tiles, Hk, ns)](
        q_rot,
        kv_sub4d,
        bt,
        sl,
        cb,
        sk_p,
        sv_p,
        b2s_p,
        kv_bf16,
        tbt,
        mid_o,
        mid_lse,
        scale,
        q_rot.stride(0),
        q_rot.stride(1),
        q_rot.stride(2),
        kv_sub4d.stride(0),
        kv_sub4d.stride(1),
        kv_sub4d.stride(2),
        bt.stride(0),
        sk_p.stride(0) if has_sinks else 0,
        sk_p.stride(1) if has_sinks else 0,
        sk_p.stride(2) if has_sinks else 0,
        t_ss,
        t_st,
        t_sh,
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        mid_o.stride(3),
        mid_lse.stride(0) if write_lse else 0,
        mid_lse.stride(1) if write_lse else 0,
        mid_lse.stride(2) if write_lse else 0,
        NUM_KV_GROUPS=num_kv_groups,
        Q_LEN=q_len,
        NUM_M_TILES=num_m_tiles,
        BLOCK_M=block_m,
        BLOCK_SIZE=block_size,
        SUB_BLK=sub_blk,
        HEAD_DIM=D,
        BITS=preset.k_bits,
        NUM_SPLITS=ns,
        SLIDING_WINDOW=sw,
        TILE_T=tile_t,
        HAS_EXACT_SINKS=has_sinks,
        HAS_EXACT_TAIL=has_tail,
        TOKS_PER_BLK=toks_per_blk,
        STRIDE_TBT=stride_tbt,
        HK_CONST=Hk,
        MAX_TBT_IDX=max_tbt_idx,
        IS_S4D=preset.use_s4d,
        WRITE_LSE=write_lse,
        num_warps=4,
    )

    R_vT = _cast_r_t(R_v, q_rot.device, torch.float32)
    if ns == 1 and sinks is None:
        out_rot = mid_o.squeeze(3)
    else:
        out_rot = torch.empty(
            (B, q_len, Hq, D), device=q_rot.device, dtype=torch.float32
        )
        mo_f = mid_o.view(B * q_len, Hq, ns, D)
        ml_f = mid_lse.view(B * q_len, Hq, ns)
        or_f = out_rot.view(B * q_len, Hq, D)
        s_ptr = (
            sinks.to(device=q_rot.device, dtype=torch.float32).contiguous()
            if sinks is not None
            else ml_f
        )
        _manifold_splitk_combine_kernel[(B * q_len, Hq)](
            mo_f,
            ml_f,
            s_ptr,
            or_f,
            mo_f.stride(0),
            mo_f.stride(1),
            mo_f.stride(2),
            ml_f.stride(0),
            ml_f.stride(1),
            or_f.stride(0),
            or_f.stride(1),
            NUM_SPLITS=ns,
            HEAD_DIM=D,
            HAS_SINKS=sinks is not None,
            num_warps=4,
        )
    return torch.matmul(out_rot, R_vT).to(out_dtype)


def manifold_paged_verify_attention(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    kv_len: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    scale: float,
    sliding_window: int | None = None,
    sinks: torch.Tensor | None = None,
    seq_len_tensor: torch.Tensor | None = None,
    R_q_mat: torch.Tensor | None = None,
    exact_sink_k: torch.Tensor | None = None,
    exact_sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    tail_blk_table: torch.Tensor | None = None,
) -> torch.Tensor:
    sw = (
        int(sliding_window)
        if (sliding_window is not None and sliding_window > 0)
        else 0
    )
    R_q = _cast_r(
        R_q_mat if R_q_mat is not None else R_mat, query.device, torch.float32
    )
    sl = (
        seq_len_tensor
        if seq_len_tensor is not None
        else torch.tensor([kv_len], device=query.device, dtype=torch.int32)
    )
    return _launch_splitk(
        torch.matmul(query.float(), R_q).unsqueeze(0),
        kv_cache,
        block_table_row.unsqueeze(0),
        sl,
        R_mat,
        preset,
        scale,
        sw,
        sinks,
        None,
        kv_len,
        query.dtype,
        exact_sink_k=exact_sink_k,
        exact_sink_v=exact_sink_v,
        blk_to_sink=blk_to_sink,
        tail_blk_table=tail_blk_table,
    ).squeeze(0)


def manifold_paged_decode_attention(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    scale: float,
    sliding_window: int | None = None,
    sinks: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
    max_seq_len: int | None = None,
    R_q_mat: torch.Tensor | None = None,
    exact_sink_k: torch.Tensor | None = None,
    exact_sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    tail_blk_table: torch.Tensor | None = None,
) -> torch.Tensor:
    B, Hq, D = query.shape
    _, block_size, Hk, ss = kv_cache.shape
    num_kv_groups = Hq // Hk
    sw = (
        int(sliding_window)
        if (sliding_window is not None and sliding_window > 0)
        else 0
    )
    on_gpu = query.is_cuda or getattr(query, "is_xpu", False)
    if (
        HAVE_TRITON
        and on_gpu
        and (D & (D - 1)) == 0
        and preset.k_bits == preset.v_bits
        and (block_size % 16 == 0)
        and D >= 64
    ):
        R_q = _cast_r(
            R_q_mat if R_q_mat is not None else R_mat, query.device, torch.float32
        )
        res = _launch_splitk(
            torch.matmul(query.float(), R_q).unsqueeze(1),
            kv_cache,
            block_table,
            seq_lens,
            R_mat,
            preset,
            scale,
            sw,
            sinks,
            num_splits,
            max_seq_len,
            query.dtype,
            exact_sink_k=exact_sink_k,
            exact_sink_v=exact_sink_v,
            blk_to_sink=blk_to_sink,
            tail_blk_table=tail_blk_table,
        ).squeeze(1)
    else:
        R_v = _cast_r(R_mat, query.device, torch.float32)
        R_q = (
            _cast_r(R_q_mat, query.device, torch.float32)
            if R_q_mat is not None
            else R_v
        )
        ks, vs = manifold_dequant_kv(
            kv_cache,
            block_table,
            seq_lens,
            D,
            R_v,
            preset,
            out_dtype=torch.float32,
            sink_k=exact_sink_k,
            sink_v=exact_sink_v,
            blk_to_sink=blk_to_sink,
            rotated_space=True,
        )
        k_tail, toks_per_blk = (
            compute_bp_tail_layout(block_size, ss, D)
            if (tail_blk_table is not None and dc_subblock_size(block_size) == 64)
            else (0, 0)
        )
        res = torch.zeros((B, Hq, D), device=query.device, dtype=query.dtype)
        for b in range(B):
            kb, vb = ks[b], vs[b]
            L = kb.shape[0]
            if L == 0:
                continue
            if (
                tail_blk_table is not None
                and k_tail > 0
                and toks_per_blk > 0
                and (L & 63) != 0
                and int(tail_blk_table[b, 0].item()) > 0
            ):
                cur_sub = (L - 1) // 64
                t_start, t_rem = cur_sub * 64, L - cur_sub * 64
                c0 = (
                    4
                    if (cur_sub == 0 and exact_sink_k is not None and sinks is None)
                    else 0
                )
                if t_rem > c0:
                    kt = torch.empty(
                        (t_rem - c0, Hk, D), device=query.device, dtype=torch.bfloat16
                    )
                    vt = torch.empty_like(kt)
                    if bp_tail_read_slice(
                        kv_cache, tail_blk_table[b], c0, t_rem, kt, vt, toks_per_blk
                    ):
                        kb, vb = kb.clone(), vb.clone()
                        kb[t_start + c0 : L], vb[t_start + c0 : L] = (
                            kt.float(),
                            vt.float(),
                        )
            if sw > 0 and sw < L:
                kb, vb = kb[-sw:], vb[-sw:]
            kh = kb.transpose(0, 1).repeat_interleave(num_kv_groups, dim=0)
            vh = vb.transpose(0, 1).repeat_interleave(num_kv_groups, dim=0)
            qb = torch.matmul(query[b].float(), R_q).unsqueeze(1)
            logits = torch.bmm(qb, kh.transpose(1, 2)).squeeze(1) * scale
            if sinks is not None:
                sc = sinks.to(device=query.device, dtype=torch.float32).view(Hq, 1)
                probs = F.softmax(torch.cat([logits, sc], dim=-1), dim=-1)[:, :-1]
            else:
                probs = F.softmax(logits, dim=-1)
            ob_rot = torch.bmm(probs.unsqueeze(1), vh).squeeze(1)
            res[b] = torch.matmul(ob_rot, R_v.T.contiguous()).to(query.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res
