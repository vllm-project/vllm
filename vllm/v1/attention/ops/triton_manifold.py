# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ManifoldKV-v2 format, BlockPool tail ring, store, unpack, and split-K decode ops.

Planar head-major sub-block layout `(num_blocks, n_sub, Hk, sub_bytes)`:
  [ k_codes (sub_blk * pack_d) | v_codes (sub_blk * pack_d)
  | k_sc (sub_blk * 2 B: bit 15 = DC gate, bits 0..14 = FP16 scale)
  | v_sc (sub_blk * 2 B) | k_mu (2*D B fp16) | v_mu (2*D B fp16) | pad ]
"""

from __future__ import annotations

import math
import os
import re
import weakref
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import time
import warnings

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
ANCHOR_PAGE_SIZE = 16
ANCHOR_MACRO_PERIOD = 4
MAX_BP_TAIL_BLOCKS = 8
MAX_BP_SPEC_TAIL_BLOCKS = 16
DEFAULT_DEQUANT_SLAB_TOKENS = 2048
MAX_DEQUANT_SLAB_TOKENS = 4096
DEFAULT_DEQUANT_SLAB_BYTES = 16 * 1024 * 1024  # 16 MiB K+V BF16 combined
MAX_DEQUANT_SLAB_BYTES = 32 * 1024 * 1024      # 32 MiB absolute hard ceiling


def resolve_dequant_slab_bytes(max_slab_bytes: int | None = None) -> int:
    """Return the strictly bounded byte budget for the single shared BF16 prefill slab.

    Defaults to 16 MiB (4096 tokens for Hk=8, D=128) and is strictly capped at <= 32 MiB
    regardless of `max_model_len` or hostile env values.
    """
    cap = MAX_DEQUANT_SLAB_BYTES
    if max_slab_bytes is not None and int(max_slab_bytes) > 0:
        cap = min(cap, int(max_slab_bytes))
    env_mib = os.environ.get("VLLM_MANIFOLD_DEQUANT_SLAB_MIB", "").strip()
    if env_mib:
        try:
            mib = int(float(env_mib))
            if mib > 0:
                return max(1024 * 1024, min(mib * 1024 * 1024, cap))
        except ValueError:
            pass
    return min(DEFAULT_DEQUANT_SLAB_BYTES, cap)


def resolve_dequant_slab_tokens(
    max_num_batched_tokens: int | None = None,
    *,
    block_size: int = 64,
    requested: int | None = None,
    num_kv_heads: int | None = None,
    head_size: int | None = None,
    max_slab_bytes: int | None = None,
) -> int:
    """Return a strictly bounded dequant slab size (in tokens), ALWAYS <= 4096,
    capped to `max_num_batched_tokens` when provided, and capped to <= 16-32 MiB
    total BF16 K+V bytes when `(num_kv_heads, head_size)` are provided.
    Never scales with `max_model_len`."""
    cap = MAX_DEQUANT_SLAB_TOKENS
    if max_num_batched_tokens is not None and int(max_num_batched_tokens) > 0:
        cap = min(cap, int(max_num_batched_tokens))
    bs = max(1, int(block_size))
    if (
        num_kv_heads is not None
        and head_size is not None
        and int(num_kv_heads) > 0
        and int(head_size) > 0
    ):
        byte_cap = resolve_dequant_slab_bytes(max_slab_bytes)
        bytes_per_tok = 2 * int(num_kv_heads) * int(head_size) * 2  # K + V BF16
        tok_by_bytes = max(1, byte_cap // max(1, bytes_per_tok))
        if tok_by_bytes >= bs:
            tok_by_bytes = (tok_by_bytes // bs) * bs
        cap = min(cap, tok_by_bytes)
    env_raw = os.environ.get("VLLM_MANIFOLD_DEQUANT_SLAB_TOKENS", "").strip()
    if env_raw.isdigit() and int(env_raw) > 0:
        target = min(int(env_raw), cap)
    elif requested is not None and int(requested) > 0:
        target = min(int(requested), cap)
    elif max_num_batched_tokens is not None and int(max_num_batched_tokens) > 0:
        target = cap
    elif num_kv_heads is not None and head_size is not None:
        target = cap
    else:
        target = min(DEFAULT_DEQUANT_SLAB_TOKENS, cap)
    if target >= bs:
        target = (target // bs) * bs
    return max(1, min(target, cap, MAX_DEQUANT_SLAB_TOKENS))
LM_DELTA: dict[int, float] = {
    2: 0.11748021,
    3: 0.03454184,
    4: 0.00949700,
    5: 0.00250467,
}
S4D_DELTA: float = 0.0986
S4D_DEBIASED_GAIN: float = 1.0 / (1.0 - S4D_DELTA)
TIER_K4V4: int = 0
TIER_K4V2: int = 1
TIER_K2V2: int = 2

# Positive halves of exact symmetric N(0, 1) Lloyd-Max centroids (Max 1960)
_POS_CB: dict[int, tuple[float, ...]] = {
    2: (0.4527800, 1.5104176),
    3: (0.24509416, 0.75600525, 1.34390927, 2.15194567),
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
_S4D_SWAR_FP8_CACHE: dict[str, torch.Tensor] = {}
_S4D_SWAR_FP16_CACHE: dict[str, torch.Tensor] = {}
_S4D_SWAR_F32_CACHE: dict[str, torch.Tensor] = {}
_RHT2_SIGNS_CACHE: dict[tuple[int, str, int], tuple[torch.Tensor, torch.Tensor]] = {}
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
_R_KV_PAIR_CACHE: dict[
    tuple[int, int, str, torch.dtype],
    tuple[weakref.ReferenceType[torch.Tensor], weakref.ReferenceType[torch.Tensor], torch.Tensor],
] = {}
_DUAL_BAND_QAB_CACHE: dict[
    tuple[int, str, int],
    tuple[object, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
] = {}


def _is_graph_capturing(device: torch.device) -> bool:
    if device.type == "cuda":
        return torch.cuda.is_current_stream_capturing()
    if device.type == "xpu":
        fn = getattr(torch.xpu, "is_current_stream_capturing", None)
        return bool(fn()) if fn is not None else False
    return False


def _cast_r(R: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if R.device == device and R.dtype == dtype:
        return R
    key = (id(R), str(device), dtype)
    entry = _R_CAST_CACHE.get(key)
    if entry is not None and entry[0]() is R:
        return entry[1]
    out = R.to(device=device, dtype=dtype).contiguous()
    if _is_graph_capturing(device):
        return out
    if len(_R_CAST_CACHE) >= 256:
        dead = [k for k, (ref, _) in _R_CAST_CACHE.items() if ref() is None]
        for k in dead:
            _R_CAST_CACHE.pop(k, None)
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
    if _is_graph_capturing(device):
        return out
    if len(_R_T_CAST_CACHE) >= 256:
        dead = [k for k, (ref, _) in _R_T_CAST_CACHE.items() if ref() is None]
        for k in dead:
            _R_T_CAST_CACHE.pop(k, None)
    _R_T_CAST_CACHE[key] = (weakref.ref(R), out)
    return out


def _cast_r_kv_pair(
    R_k: torch.Tensor,
    R_v: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return cached `[2, D, D]` stacked `(R_k, R_v)` for single-launch bmm rotation."""
    key = (id(R_k), id(R_v), str(device), dtype)
    entry = _R_KV_PAIR_CACHE.get(key)
    if entry is not None and entry[0]() is R_k and entry[1]() is R_v:
        return entry[2]
    rk = _cast_r(R_k, device, dtype)
    rv = _cast_r(R_v, device, dtype)
    out = torch.stack([rk, rv], dim=0).contiguous()
    if _is_graph_capturing(device):
        return out
    if len(_R_KV_PAIR_CACHE) >= 256:
        dead = [
            k
            for k, (r1, r2, _) in _R_KV_PAIR_CACHE.items()
            if r1() is None or r2() is None
        ]
        for k in dead:
            _R_KV_PAIR_CACHE.pop(k, None)
    _R_KV_PAIR_CACHE[key] = (weakref.ref(R_k), weakref.ref(R_v), out)
    return out


def _rotate_kv_pair(
    key: torch.Tensor,
    value: torch.Tensor,
    R_k: torch.Tensor,
    R_v: torch.Tensor,
    work_dtype: torch.dtype,
    *,
    absorbed_rv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate `(key, value)` in ONE batched GEMM launch instead of two standalone GEMMs.

    When `absorbed_rv=True` (`R_v` already absorbed into `W_V` e.g. by Frank or
    `absorb_value_rotation_into_model`), skips the V rotation GEMM completely!
    """
    dev = key.device
    k_in = key if key.dtype == work_dtype else key.to(work_dtype)
    v_in = value if value.dtype == work_dtype else value.to(work_dtype)
    orig_shape = k_in.shape
    M = k_in.numel() // orig_shape[-1]
    D = orig_shape[-1]
    if M == 0:
        return k_in.contiguous(), v_in.contiguous()
    if absorbed_rv:
        R_k_mat = _cast_r(R_k, dev, work_dtype)
        k_rot = torch.matmul(k_in.reshape(M, D), R_k_mat).reshape(orig_shape).contiguous()
        return k_rot, v_in.contiguous()
    if R_k is R_v or (
        R_k.data_ptr() == R_v.data_ptr()
        and R_k.shape == R_v.shape
        and R_k.dtype == R_v.dtype
    ):
        R_mat = _cast_r(R_v, dev, work_dtype)
        kv_cat = torch.cat([k_in.reshape(M, D), v_in.reshape(M, D)], dim=0)
        kv_rot = torch.matmul(kv_cat, R_mat)
        return (
            kv_rot[:M].reshape(orig_shape).contiguous(),
            kv_rot[M:].reshape(orig_shape).contiguous(),
        )
    R_pair = _cast_r_kv_pair(R_k, R_v, dev, work_dtype)
    kv_pair = torch.stack([k_in.reshape(M, D), v_in.reshape(M, D)], dim=0)
    kv_rot = torch.bmm(kv_pair, R_pair)
    return (
        kv_rot[0].reshape(orig_shape).contiguous(),
        kv_rot[1].reshape(orig_shape).contiguous(),
    )


def is_rht2_enabled() -> bool:
    """True when fast 2-stage Randomized Walsh-Hadamard (`RHT2`) rotation is enabled."""
    return os.environ.get("VLLM_MANIFOLD_ROTATION", "").strip().lower() in (
        "rht2",
        "fwht",
        "fwht2",
    )


def build_rht2_signs(
    head_dim: int, device: torch.device | str, seed: int = 1337
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic Rademacher diagonals `(d1, d2)` in `{-1, +1}^D` for RHT2 = D1 H D2 H."""
    if head_dim <= 0 or (head_dim & (head_dim - 1)) != 0:
        raise ValueError(f"RHT2 requires power-of-two head_dim, got {head_dim}")
    dev = torch.device(device)
    key = (head_dim, str(dev), int(seed))
    cached = _RHT2_SIGNS_CACHE.get(key)
    if cached is not None:
        return cached
    g = torch.Generator(device="cpu").manual_seed(int(seed) * 31 + head_dim)
    s1 = (torch.randint(0, 2, (head_dim,), generator=g) * 2 - 1).to(
        device=dev, dtype=torch.float32
    ).contiguous()
    s2 = (torch.randint(0, 2, (head_dim,), generator=g) * 2 - 1).to(
        device=dev, dtype=torch.float32
    ).contiguous()
    if not _is_graph_capturing(dev):
        _RHT2_SIGNS_CACHE[key] = (s1, s2)
    return s1, s2


def fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Fast Walsh-Hadamard Transform along the last dimension (`O(D log D)`)."""
    D = x.shape[-1]
    if D <= 0 or (D & (D - 1)) != 0:
        raise ValueError(f"FWHT requires power-of-two last dim, got {D}")
    y = x.float()
    orig_shape = y.shape
    y = y.reshape(-1, D)
    h = 1
    while h < D:
        y = y.reshape(-1, D // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack([a + b, a - b], dim=2).reshape(-1, D)
        h *= 2
    return (y * (D ** -0.5)).reshape(orig_shape)


def rht2_forward(
    x: torch.Tensor, d1: torch.Tensor, d2: torch.Tensor
) -> torch.Tensor:
    """Apply 2-stage Randomized Hadamard `y = H(d2 * H(d1 * x))` (exact orthogonal)."""
    dev = x.device
    s1 = d1.to(device=dev, dtype=torch.float32)
    s2 = d2.to(device=dev, dtype=torch.float32)
    return fwht_last_dim(fwht_last_dim(x.float() * s1) * s2)


def rht2_inverse(
    y: torch.Tensor, d1: torch.Tensor, d2: torch.Tensor
) -> torch.Tensor:
    """Exact inverse of `rht2_forward`: `x = d1 * H(d2 * H(y))`."""
    dev = y.device
    s1 = d1.to(device=dev, dtype=torch.float32)
    s2 = d2.to(device=dev, dtype=torch.float32)
    return fwht_last_dim(fwht_last_dim(y.float()) * s2) * s1


def build_rht2_matrix(
    head_dim: int, device: torch.device | str, seed: int = 1337
) -> torch.Tensor:
    """Materialize the exact orthogonal `D x D` RHT2 matrix `M` (`x @ M == rht2_forward(x)`)."""
    dev = torch.device(device)
    d1, d2 = build_rht2_signs(head_dim, dev, seed=seed)
    eye = torch.eye(head_dim, device=dev, dtype=torch.float32)
    return rht2_forward(eye, d1, d2).contiguous()


def is_anchor_page_16_enabled() -> bool:
    """True when APC-safe `P=16` Causal Anchor-Page mode (`M=4`) is explicitly enabled."""
    if os.environ.get("VLLM_MANIFOLD_ANCHOR_PAGE_16", "").strip().lower() in (
        "1",
        "true",
        "yes",
    ):
        return True
    return os.environ.get("MANIFOLD_KV_PAGE_SIZE", "").strip() == "16"


def is_dual_band_dc_enabled() -> bool:
    """True when live Dual-Band DC (fast-band pre-RoPE carrier + FP64 re-anchoring) is enabled."""
    return os.environ.get("VLLM_MANIFOLD_DUAL_BAND_DC", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def is_auto_demote_enabled() -> bool:
    """True when automatic KV-pressure `ManifoldNestedDemotionController` is enabled."""
    return os.environ.get("VLLM_MANIFOLD_AUTO_DEMOTE", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def get_auto_demote_config() -> dict[str, float | int]:
    """Read automatic KV-pressure demotion watermarks and protection windows from env."""
    def _env_float(name: str, default: float, lo: float = 0.01, hi: float = 0.995) -> float:
        raw = os.environ.get(name, "").strip()
        if not raw:
            return default
        try:
            return max(lo, min(hi, float(raw)))
        except ValueError:
            return default

    def _env_int(name: str, default: int, lo: int = 0) -> int:
        raw = os.environ.get(name, "").strip()
        if not raw:
            return default
        try:
            return max(lo, int(raw))
        except ValueError:
            return default

    hwm = _env_float("VLLM_MANIFOLD_DEMOTE_HIGH_WATER", 0.85)
    cwm = _env_float("VLLM_MANIFOLD_DEMOTE_CRITICAL_WATER", 0.95)
    if cwm < hwm:
        cwm = min(0.995, hwm + 0.05)
    allow_k2 = os.environ.get("VLLM_MANIFOLD_ALLOW_K2_DEMOTE", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    raw_tier = os.environ.get("VLLM_MANIFOLD_MAX_DEMOTE_TIER", "").strip().lower()
    if raw_tier in ("k2v2", "2", "tier_k2v2"):
        max_tier = TIER_K2V2
    elif raw_tier in ("k4v2", "1", "tier_k4v2"):
        max_tier = TIER_K4V2
    elif raw_tier in ("k4v4", "0", "tier_k4v4"):
        max_tier = TIER_K4V4
    else:
        max_tier = TIER_K2V2 if allow_k2 else TIER_K4V2
    if allow_k2 and max_tier < TIER_K2V2 and not raw_tier:
        max_tier = TIER_K2V2
    return {
        "high_water_mark": hwm,
        "critical_water_mark": cwm,
        "protected_recent_turns": _env_int("VLLM_MANIFOLD_PROTECTED_RECENT_TURNS", 8),
        "protected_recent_pages": _env_int("VLLM_MANIFOLD_PROTECTED_RECENT_PAGES", 32),
        "max_demote_tier": max_tier,
    }


def is_absorbed_rv_enabled(layer: object | None = None) -> bool:
    """True when `R_v`/`R_v^T` is already absorbed into `W_V`/`W_O` (0 online V/O rotation GEMMs)."""
    if layer is not None:
        flag = getattr(layer, "_mkv_absorbed_rv", None)
        if flag is not None:
            return bool(flag)
    return os.environ.get("MANIFOLD_KV_ABSORBED_RV", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


_LAYER_IDX_RE = re.compile(r"(?:^|[._/])(?:layers?|l)[._/]?(\d+)(?:$|[._/])", re.IGNORECASE)


def parse_layer_index(layer_name: str | None) -> int | None:
    """Extract integer layer index from a vLLM/HF layer name (e.g. `model.layers.0.self_attn`)."""
    if not layer_name:
        return None
    m = _LAYER_IDX_RE.search(layer_name)
    if m is not None:
        return int(m.group(1))
    return None


def compute_safe_l0_skip_config(
    *,
    is_hybrid: bool = False,
    attn_block_size: int = 64,
    mamba_block_size: int | None = None,
    has_separate_page_groups: bool = False,
    force_hybrid: bool | None = None,
) -> tuple[bool, bool, str]:
    """Evaluate `MANIFOLD_KV_SKIP_L0_KEYS` safely against vLLM #75841 hybrid LCM blowup.

    Returns `(skip_l0, use_separate_group, reason)`.
    """
    enabled = os.environ.get("MANIFOLD_KV_SKIP_L0_KEYS", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    if not enabled:
        return False, False, "disabled"
    if not is_hybrid:
        return True, True, "dense_model_l0_skip"
    if has_separate_page_groups:
        return True, True, "hybrid_separate_homogeneous_group"
    if force_hybrid is None:
        force_hybrid = os.environ.get(
            "MANIFOLD_KV_SKIP_L0_FORCE_HYBRID", "0"
        ).strip().lower() in ("1", "true", "yes")
    if mamba_block_size is not None and mamba_block_size > 0 and attn_block_size > 0:
        lcm_val = math.lcm(int(attn_block_size), int(mamba_block_size))
        if lcm_val > max(int(attn_block_size), int(mamba_block_size)) * 2 and not force_hybrid:
            return False, False, "blocked_hybrid_lcm_blowup_vllm_75841"
    if not force_hybrid:
        return False, False, "blocked_hybrid_no_separate_page_groups_vllm_75841"
    return True, False, "hybrid_forced_l0_skip"


def should_skip_layer0_keys(
    layer_idx: int | None = None,
    *,
    layer_name: str | None = None,
    is_hybrid: bool = False,
    attn_block_size: int = 64,
    mamba_block_size: int | None = None,
    has_separate_page_groups: bool = False,
) -> bool:
    """True iff Layer-0 keys should stay unquantized under `MANIFOLD_KV_SKIP_L0_KEYS`."""
    idx = layer_idx if layer_idx is not None else parse_layer_index(layer_name)
    if idx != 0:
        return False
    skip, _, _ = compute_safe_l0_skip_config(
        is_hybrid=is_hybrid,
        attn_block_size=attn_block_size,
        mamba_block_size=mamba_block_size,
        has_separate_page_groups=has_separate_page_groups,
    )
    return skip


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
    k_use_s4d: bool | None = None
    v_use_s4d: bool | None = None
    v_use_coherence: bool = False

    def __post_init__(self) -> None:
        if self.k_use_s4d is None:
            object.__setattr__(self, "k_use_s4d", self.use_s4d)
        if self.v_use_s4d is None:
            object.__setattr__(self, "v_use_s4d", self.use_s4d)

    @property
    def is_s4d_k(self) -> bool:
        return bool(self.k_use_s4d)

    @property
    def is_s4d_v(self) -> bool:
        return bool(self.v_use_s4d)

    @property
    def is_asymmetric(self) -> bool:
        return (self.k_bits != self.v_bits) or (self.is_s4d_k != self.is_s4d_v)


MANIFOLD_PRESETS: dict[str, ManifoldPreset] = {
    "manifold_2b2b": ManifoldPreset("manifold_2b2b", k_bits=2, v_bits=2),
    "manifold_s4d_2b2b": ManifoldPreset(
        "manifold_s4d_2b2b", k_bits=2, v_bits=2, use_s4d=True
    ),
    "manifold_3b2b": ManifoldPreset("manifold_3b2b", k_bits=3, v_bits=2),
    "manifold_3b3b": ManifoldPreset("manifold_3b3b", k_bits=3, v_bits=3),
    "manifold_4b2b": ManifoldPreset("manifold_4b2b", k_bits=4, v_bits=2),
    "manifold_4b_s4d2b": ManifoldPreset(
        "manifold_4b_s4d2b",
        k_bits=4,
        v_bits=2,
        use_s4d=False,
        k_use_s4d=False,
        v_use_s4d=True,
    ),
    "manifold_4b3b": ManifoldPreset("manifold_4b3b", k_bits=4, v_bits=3),
    "manifold_4b4b": ManifoldPreset("manifold_4b4b", k_bits=4, v_bits=4),
    "manifold_5b4b_fp16": ManifoldPreset("manifold_5b4b_fp16", k_bits=5, v_bits=4),
    "manifold_5b5b_fp16": ManifoldPreset("manifold_5b5b_fp16", k_bits=5, v_bits=5),
}


def get_manifold_preset(
    kv_cache_dtype: str, *, is_hybrid: bool = False
) -> ManifoldPreset:
    key = kv_cache_dtype.lower().strip().replace("-", "_")
    for prefix in ("mkv_", "manifoldkv_"):
        if key.startswith(prefix):
            key = "manifold_" + key[len(prefix) :]
            break
    if key not in MANIFOLD_PRESETS:
        raise ValueError(
            f"Unknown ManifoldKV dtype {kv_cache_dtype!r}. "
            f"Valid presets: {list(MANIFOLD_PRESETS)}"
        )
    preset = MANIFOLD_PRESETS[key]
    v_mode = os.environ.get("VLLM_MANIFOLD_VALUE_SCALE", "auto").strip().lower()
    coh_env = os.environ.get("VLLM_MANIFOLD_VALUE_COHERENCE", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    if v_mode in ("coherence", "online", "cb_star") or coh_env:
        return replace(preset, v_use_proj_exact=False, v_use_coherence=True)
    if v_mode in ("proj", "proj_exact", "s_star") or (v_mode == "auto" and is_hybrid):
        return replace(preset, v_use_proj_exact=True, v_use_coherence=False)
    return preset


def anchor_page_layout(
    head_dim: int, preset: ManifoldPreset, page_size: int = ANCHOR_PAGE_SIZE
) -> dict[str, tuple[int, int]]:
    """Byte `[start, end)` layout of one homogeneous `P=16` Causal Anchor-Page payload.

    DC means `(k_mu, v_mu)` live in the separate anchor DC sideband slab
    `anchor_dc_slab[phys_anc, Hk, 2, D]` (amortized over `M=4` pages = `4 B/h/t`).
    """
    if head_dim % 8 != 0:
        raise ValueError(f"ManifoldKV requires head_dim % 8 == 0, got {head_dim}")
    kp, vp = (head_dim * preset.k_bits) // 8, (head_dim * preset.v_bits) // 8
    o = 0
    out: dict[str, tuple[int, int]] = {}
    for name, sz in (
        ("k_codes", page_size * kp),
        ("v_codes", page_size * vp),
        ("k_sc", page_size * 2),
        ("v_sc", page_size * 2),
    ):
        out[name] = (o, o + sz)
        o += sz
    out["total"] = (0, o)
    return out


def anchor_page_slot_size(
    head_dim: int,
    preset: ManifoldPreset | str,
    page_size: int = ANCHOR_PAGE_SIZE,
) -> int:
    """Per-(token, head) bytes inside a `P=16` Causal Anchor-Page (4-byte aligned)."""
    if isinstance(preset, str):
        preset = get_manifold_preset(preset)
    raw = anchor_page_layout(head_dim, preset, page_size=page_size)["total"][1]
    return (((raw + page_size - 1) // page_size + 3) // 4) * 4


def anchor_page_amortized_bytes_per_head_per_token(
    head_dim: int,
    preset: ManifoldPreset | str,
    page_size: int = ANCHOR_PAGE_SIZE,
    macro_period: int = ANCHOR_MACRO_PERIOD,
) -> float:
    """Total amortized wire rate (payload + anchor DC sideband) for `P=16, M=4`."""
    if isinstance(preset, str):
        preset = get_manifold_preset(preset)
    payload_per_tok = (head_dim * preset.k_bits) // 8 + (head_dim * preset.v_bits) // 8 + 4
    dc_per_tok = (4.0 * head_dim) / float(page_size * macro_period)
    return float(payload_per_tok) + dc_per_tok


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
    sc_f16 = (
        torch.nan_to_num(sc.abs(), nan=0.0, posinf=65504.0, neginf=0.0)
        .clamp(0.0, 65504.0)
        .to(torch.float16)
        .contiguous()
    )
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
        raise ValueError(f"Unsupported ManifoldKV bit-width {bits}; expected 2, 3, 4, 5")
    pos = _POS_CB[bits]
    vals = tuple(-x for x in reversed(pos)) + pos
    c = torch.tensor(vals, device=dev, dtype=torch.float32)
    res = (c, 0.5 * (c[:-1] + c[1:]))
    if not _is_graph_capturing(dev):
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
        if not _is_graph_capturing(device):
            _UNPACK_CB5_CACHE[key] = cb
    return cb


def _get_cb_fp16(bits: int, device: torch.device) -> torch.Tensor:
    key = (bits, str(device))
    t = _CB_FP16_CACHE.get(key)
    if t is None:
        t = _get_unpack_cb_f32(bits, device).to(torch.float16).contiguous()
        if not _is_graph_capturing(device):
            _CB_FP16_CACHE[key] = t
    return t


def _get_cb_fp8(bits: int, device: torch.device) -> torch.Tensor:
    key = (bits, str(device))
    t = _CB_FP8_CACHE.get(key)
    if t is None:
        t = _get_unpack_cb_f32(bits, device).to(torch.float8_e4m3fn).contiguous()
        if not _is_graph_capturing(device):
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
        if not _is_graph_capturing(device):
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
        if not _is_graph_capturing(device):
            _S4D_LUT_F32_CACHE[key] = t
    return t


def _get_s4d_lut_fp16(device: torch.device) -> torch.Tensor:
    key = str(device)
    t = _S4D_LUT_FP16_CACHE.get(key)
    if t is None:
        t = _get_s4d_lut_f32(device).to(torch.float16).contiguous()
        if not _is_graph_capturing(device):
            _S4D_LUT_FP16_CACHE[key] = t
    return t


def _get_s4d_lut_fp8(device: torch.device) -> torch.Tensor:
    key = str(device)
    t = _S4D_LUT_FP8_CACHE.get(key)
    if t is None:
        t = _get_s4d_lut_f32(device).to(torch.float8_e4m3fn).contiguous()
        if not _is_graph_capturing(device):
            _S4D_LUT_FP8_CACHE[key] = t
    return t


def _get_s4d_swar_fp8(device: torch.device) -> torch.Tensor:
    """16-shape packed FP8x4 SWAR table (`int32[16]`, 64 bytes = 1 L1 cache line)."""
    key = str(device)
    t = _S4D_SWAR_FP8_CACHE.get(key)
    if t is None:
        shapes_fp8 = _get_s4d_shapes_f32(device).to(torch.float8_e4m3fn).contiguous()
        b = shapes_fp8.view(torch.uint8).to(torch.int64)
        packed = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16) | (b[:, 3] << 24)
        t = packed.to(torch.int32).contiguous()
        if not _is_graph_capturing(device):
            _S4D_SWAR_FP8_CACHE[key] = t
    return t


def _get_s4d_swar_fp16(device: torch.device) -> torch.Tensor:
    """16-shape packed FP16x2 SWAR table (`int32[16, 2]`, 128 bytes = 1 L1 cache line)."""
    key = str(device)
    t = _S4D_SWAR_FP16_CACHE.get(key)
    if t is None:
        shapes_f16 = _get_s4d_shapes_f32(device).to(torch.float16).contiguous()
        u16 = shapes_f16.view(torch.int16).to(torch.int64) & 0xFFFF
        w01 = u16[:, 0] | (u16[:, 1] << 16)
        w23 = u16[:, 2] | (u16[:, 3] << 16)
        t = torch.stack([w01, w23], dim=-1).to(torch.int32).contiguous()
        if not _is_graph_capturing(device):
            _S4D_SWAR_FP16_CACHE[key] = t
    return t


def _get_s4d_swar_f32(device: torch.device) -> torch.Tensor:
    """16-shape positive FP32 bit-pattern SWAR table (`int32[16, 4]`, 256 bytes)."""
    key = str(device)
    t = _S4D_SWAR_F32_CACHE.get(key)
    if t is None:
        t = _get_s4d_shapes_f32(device).contiguous().view(torch.int32).contiguous()
        if not _is_graph_capturing(device):
            _S4D_SWAR_F32_CACHE[key] = t
    return t


def s4d_decode_swar_fp8_torch(packed: torch.Tensor) -> torch.Tensor:
    """Exact 16-shape SWAR sign-XOR S4D-2b decode -> `(..., D)` float8_e4m3fn."""
    dev = packed.device
    shapes_u32 = _get_s4d_swar_fp8(dev).to(torch.int64) & 0xFFFFFFFF
    raw = packed.to(torch.int64) & 0xFF
    shape_w = shapes_u32[raw & 0xF]
    sgn = (raw >> 4) & 0xF
    sign_w = ((sgn * 0x00204081) & 0x01010101) << 7
    fp8x4 = shape_w ^ sign_w
    bytes_4 = torch.stack(
        [
            (fp8x4 & 0xFF).to(torch.uint8),
            ((fp8x4 >> 8) & 0xFF).to(torch.uint8),
            ((fp8x4 >> 16) & 0xFF).to(torch.uint8),
            ((fp8x4 >> 24) & 0xFF).to(torch.uint8),
        ],
        dim=-1,
    )
    return (
        bytes_4.reshape(*packed.shape[:-1], packed.shape[-1] * 4)
        .contiguous()
        .view(torch.float8_e4m3fn)
    )


def prewarm_manifold_device_caches(
    device: torch.device,
    preset: ManifoldPreset,
    R_v: torch.Tensor,
    R_k: torch.Tensor | None = None,
    R_q: torch.Tensor | None = None,
    active_dtype: torch.dtype | None = None,
) -> None:
    """Eagerly populate global codebook/SWAR-LUT and rotation-cast caches before
    CUDA/XPU graph capture so cold capture misses never bake uninitialized
    tensors into module-level caches."""
    if _is_graph_capturing(device):
        return
    if preset.is_s4d_k or preset.is_s4d_v:
        _get_s4d_shapes_f32(device)
        _get_s4d_swar_f32(device)
        _get_s4d_swar_fp16(device)
        _get_s4d_lut_f32(device)
        _get_s4d_lut_fp16(device)
        if _supports_fp8_mma(device):
            _get_s4d_swar_fp8(device)
            _get_s4d_lut_fp8(device)
    for bits, is_s4d in (
        (preset.k_bits, preset.is_s4d_k),
        (preset.v_bits, preset.is_s4d_v),
    ):
        if not is_s4d:
            get_lloyd_max_codebook(bits, device)
            _get_unpack_cb_f32(bits, device)
            _get_cb_fp16(bits, device)
            if bits in (2, 3, 4) and _supports_fp8_mma(device):
                _get_cb_fp8(bits, device)
    _cast_r_t(R_v, device, torch.float32)
    if active_dtype in (torch.bfloat16, torch.float16):
        warm_dtypes: tuple[torch.dtype, ...] = (active_dtype, torch.float32)
    else:
        warm_dtypes = (torch.bfloat16, torch.float16, torch.float32)
    distinct_rk = R_k is not None and R_k is not R_v
    for dt in warm_dtypes:
        _cast_r(R_v, device, dt)
        _cast_r_t(R_v, device, dt)
        if distinct_rk:
            assert R_k is not None
            _cast_r(R_k, device, dt)
            _cast_r_kv_pair(R_k, R_v, device, dt)
        if R_q is not None and R_q is not R_v:
            _cast_r(R_q, device, dt)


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


def _rope_pair_rms(
    g: torch.Tensor, rotary_dim: int, is_neox_style: bool = True
) -> torch.Tensor:
    gf = g.detach().float().reshape(-1)
    out = gf.abs().clone()
    rdim = min(max(int(rotary_dim), 0), gf.numel())
    rdim -= rdim & 1
    if rdim > 0:
        if is_neox_style:
            half = rdim // 2
            bar = torch.sqrt(0.5 * (gf[:half] ** 2 + gf[half:rdim] ** 2))
            out[:half] = bar
            out[half:rdim] = bar
        else:
            even = gf[0:rdim:2]
            odd = gf[1:rdim:2]
            bar = torch.sqrt(0.5 * (even**2 + odd**2))
            out[0:rdim:2] = bar
            out[1:rdim:2] = bar
    return out


def compute_postrope_cs_precond(
    k_norm_w: torch.Tensor,
    q_norm_w: torch.Tensor,
    rotary_dim: int,
    is_neox_style: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    bar_gk = _rope_pair_rms(k_norm_w, rotary_dim, is_neox_style=is_neox_style)
    bar_gq = _rope_pair_rms(q_norm_w, rotary_dim, is_neox_style=is_neox_style).to(
        bar_gk.device
    )
    d_q = torch.sqrt(bar_gk.clamp_min(1e-6) / bar_gq.clamp_min(1e-6)).clamp(0.25, 4.0)
    return d_q, torch.where(bar_gk > 1e-8, 1.0 / d_q, torch.zeros_like(d_q))


def compute_weight_cs_precond(
    w_k: torch.Tensor,
    w_q: torch.Tensor,
    rotary_dim: int,
    *,
    k_norm_w: torch.Tensor | None = None,
    q_norm_w: torch.Tensor | None = None,
    is_neox_style: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-calibration Weight-CS++ preconditioning combining projection row norms + QK-norm."""
    wk_norm = w_k.detach().float().norm(dim=-1)
    wq_norm = w_q.detach().float().norm(dim=-1).to(wk_norm.device)
    if k_norm_w is not None:
        wk_norm = wk_norm * k_norm_w.detach().float().reshape(-1).abs().to(wk_norm.device)
    if q_norm_w is not None:
        wq_norm = wq_norm * q_norm_w.detach().float().reshape(-1).abs().to(wq_norm.device)
    return compute_postrope_cs_precond(
        wk_norm, wq_norm, rotary_dim, is_neox_style=is_neox_style
    )


def compute_online_v_coherence_scale(
    y: torch.Tensor, y_hat_ols: torch.Tensor
) -> torch.Tensor:
    """Online per-block Value-coherence optimal multiplier `c_b*` (Prop. 1(3)).

    Args:
        y: `[B, ..., D]` centered rotated Value residuals.
        y_hat_ols: `[B, ..., D]` OLS reconstructions `s_ols * q_t`.

    Returns:
        `c_b*` tensor of shape `y.shape[1:-1]` (one scalar per head) in `[1, 1/(1-delta_b)]`.
    """
    yf = torch.nan_to_num(y.float(), nan=0.0, posinf=0.0, neginf=0.0)
    yhf = torch.nan_to_num(y_hat_ols.float(), nan=0.0, posinf=0.0, neginf=0.0)
    tot_y_sq = yf.square().sum(dim=(0, -1))
    err_sq = (yf - yhf).square().sum(dim=(0, -1))
    delta_b = (err_sq / tot_y_sq.clamp_min(1e-12)).clamp(0.0, 0.5)
    one_m_d = (1.0 - delta_b).clamp_min(1e-3)
    sum_y = yf.sum(dim=0)
    rho_v = sum_y.square().sum(dim=-1) / tot_y_sq.clamp_min(1e-12)
    eta = yhf - one_m_d.unsqueeze(0).unsqueeze(-1) * yf
    tot_eta_sq = eta.square().sum(dim=(0, -1))
    rho_eta = eta.sum(dim=0).square().sum(dim=-1) / tot_eta_sq.clamp_min(1e-12)
    denom = one_m_d + delta_b * (rho_eta / rho_v.clamp_min(1.0))
    c_star = (1.0 / denom.clamp_min(1e-3)).clamp(min=1.0)
    c_star = torch.minimum(c_star, 1.0 / one_m_d)
    return torch.where(tot_y_sq > 1e-12, c_star, torch.ones_like(c_star))


def _is_unit_offset_norm(norm_mod: object, w: torch.Tensor | None) -> bool:
    if getattr(norm_mod, "add_unit_offset", False):
        return True
    if getattr(norm_mod, "scale_shift", 0.0) == 1.0:
        return True
    if w is not None and getattr(w, "dummy_weight_value", None) == 0.0:
        return True
    cls_name = type(norm_mod).__name__.lower()
    return any(tok in cls_name for tok in ("gemma", "qwen3_5", "qwen3next"))


def _effective_qk_norm_weight(norm_mod: object, D: int) -> torch.Tensor | None:
    """Return effective per-channel affine gain `g` of a Q/K norm module.

    Handles standard RMSNorm/LayerNorm (`g = weight`), zero-centered
    Gemma/Qwen3-Next/Qwen3.5 RMSNorm (`g = 1.0 + weight`), and weightless
    norms (`has_weight=False` -> `g = 1.0`).
    """
    w = getattr(norm_mod, "weight", None)
    if w is not None and w.numel() != D:
        return None
    if w is None and not callable(norm_mod):
        return None

    eps = float(
        getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", 0.0)) or 0.0
    )
    unit_hint = _is_unit_offset_norm(norm_mod, w)

    if (
        callable(norm_mod)
        and D >= 2
        and (D % 2 == 0)
        and (w is None or w.device.type != "meta")
    ):
        dev = w.device if w is not None else torch.device("cpu")
        dt = w.dtype if (w is not None and w.is_floating_point()) else torch.float32
        try:
            with torch.no_grad():
                v = torch.empty((1, D), device=dev, dtype=dt)
                v[0, 0::2] = 1.0
                v[0, 1::2] = -1.0
                y_pos = norm_mod(v.clone())
                if isinstance(y_pos, tuple):
                    y_pos = y_pos[0]
                y_neg = norm_mod((-v).clone())
                if isinstance(y_neg, tuple):
                    y_neg = y_neg[0]
                if y_pos.numel() == D and y_neg.numel() == D:
                    g_probe = (
                        0.5
                        * (y_pos.float() - y_neg.float()).reshape(D)
                        * v.float().reshape(D)
                        * ((1.0 + eps) ** 0.5)
                    )
                    if torch.isfinite(g_probe).all():
                        if w is None:
                            return g_probe.detach()
                        wf = w.detach().float().reshape(D)
                        err_direct = (
                            ((g_probe - wf).abs() / wf.abs().clamp_min(1.0))
                            .median()
                            .item()
                        )
                        err_unit = (
                            (
                                (g_probe - (wf + 1.0)).abs()
                                / (wf + 1.0).abs().clamp_min(1.0)
                            )
                            .median()
                            .item()
                        )
                        if abs(err_unit - err_direct) < 1e-4:
                            return wf + 1.0 if unit_hint else wf
                        if err_unit < 0.05 and err_unit < err_direct:
                            return wf + 1.0
                        if err_direct < 0.05:
                            return wf
                        return g_probe.detach()
        except Exception:
            pass

    if w is None:
        return None
    wf = w.detach().float().reshape(D)
    return wf + 1.0 if unit_hint else wf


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
    cfg = getattr(model, "config", None)
    p_rot = getattr(cfg, "partial_rotary_factor", None) if cfg is not None else None
    attached = 0
    for mod in model.modules():
        attn = getattr(mod, "attn", None)
        if attn is None:
            continue
        if is_hybrid:
            attn._mkv_is_hybrid = True
        k_norm, q_norm = getattr(mod, "k_norm", None), getattr(mod, "q_norm", None)
        if k_norm is None or q_norm is None:
            continue
        kw_raw = getattr(k_norm, "weight", None)
        D = getattr(attn, "head_size", kw_raw.numel() if kw_raw is not None else 0)
        if not isinstance(D, int) or D <= 0:
            continue
        kw = _effective_qk_norm_weight(k_norm, D)
        qw = _effective_qk_norm_weight(q_norm, D)
        if kw is None or qw is None:
            continue
        rot_emb = getattr(mod, "rotary_emb", None)
        if rot_emb is None:
            rot_emb = getattr(model, "rotary_emb", None)
        if rot_emb is None:
            inner = getattr(model, "model", None)
            if inner is not None:
                rot_emb = getattr(inner, "rotary_emb", None)
        if rot_emb is not None:
            rot_dim = getattr(rot_emb, "rotary_dim", D)
            is_neox = bool(getattr(rot_emb, "is_neox_style", True))
        else:
            rot_dim_attr = getattr(mod, "rotary_dim", None)
            if isinstance(rot_dim_attr, int) and rot_dim_attr > 0:
                rot_dim = rot_dim_attr
            elif isinstance(p_rot, (int, float)) and 0.0 < float(p_rot) < 1.0:
                rot_dim = int(round(D * float(p_rot)))
            else:
                rot_dim = D
            is_neox = bool(getattr(mod, "is_neox_style", True))
        attn._mkv_qk_norm = (kw.detach(), qw.detach(), int(rot_dim))
        attn._mkv_qk_norm_neox = is_neox
        attached += 1
    return attached


def _extract_rope_params(
    mod: torch.nn.Module, model: torch.nn.Module, head_dim: int
) -> tuple[int, float, bool]:
    """Extract `(rotary_dim, rope_base, is_neox_style)` from an attention module or model config."""
    cfg = getattr(model, "config", None)
    rot_emb = getattr(mod, "rotary_emb", None)
    if rot_emb is None:
        rot_emb = getattr(model, "rotary_emb", None)
    if rot_emb is None:
        inner = getattr(model, "model", None)
        if inner is not None:
            rot_emb = getattr(inner, "rotary_emb", None)
    if rot_emb is not None:
        rot_dim = int(getattr(rot_emb, "rotary_dim", head_dim) or head_dim)
        is_neox = bool(getattr(rot_emb, "is_neox_style", True))
        base = getattr(rot_emb, "base", None)
        if base is None:
            base = getattr(rot_emb, "rope_theta", None)
    else:
        p_rot = getattr(cfg, "partial_rotary_factor", None) if cfg is not None else None
        rot_dim_attr = getattr(mod, "rotary_dim", None)
        if isinstance(rot_dim_attr, int) and rot_dim_attr > 0:
            rot_dim = rot_dim_attr
        elif isinstance(p_rot, (int, float)) and 0.0 < float(p_rot) < 1.0:
            rot_dim = int(round(head_dim * float(p_rot)))
        else:
            rot_dim = head_dim
        is_neox = bool(getattr(mod, "is_neox_style", True))
        base = None
    if base is None and cfg is not None:
        base = getattr(cfg, "rope_theta", None)
        if base is None:
            rp = getattr(cfg, "rope_parameters", None)
            if isinstance(rp, dict):
                base = rp.get("rope_theta")
    rope_base = float(base) if base is not None else 10000.0
    return int(rot_dim), rope_base, bool(is_neox)


def attach_manifold_dual_band_carriers(
    model: torch.nn.Module,
    *,
    block_size: int = 64,
    max_fast_pairs: int = 16,
) -> int:
    """Attach Case-A Dual-Band DC `c_fast` carriers from `k_proj.bias` / `qkv_proj.bias`
    (or `model.k_proj_biases` from Frank) and RoPE metadata to every attention layer.

    Unbiased layers still receive `_mkv_rope_params` so `ManifoldAttentionImpl` can
    lazily extract a Case-B Block-0 carrier with the exact model `rope_theta` and `rotary_dim`.
    """

    cfg = getattr(model, "config", None)
    frank_biases = getattr(model, "k_proj_biases", None)
    attached = 0
    layer_idx = 0
    for mod_name, mod in model.named_modules():
        attn = getattr(mod, "attn", None)
        has_proj = (
            getattr(mod, "k_proj", None) is not None
            or getattr(mod, "qkv_proj", None) is not None
        )
        if attn is None and not has_proj:
            continue
        target = attn if attn is not None else mod
        D = getattr(target, "head_size", None) or getattr(mod, "head_dim", None)
        if D is None and cfg is not None:
            D = getattr(cfg, "head_dim", None)
            if D is None:
                hs = getattr(cfg, "hidden_size", None)
                nh = getattr(cfg, "num_attention_heads", None)
                if hs and nh:
                    D = int(hs) // int(nh)
        if not isinstance(D, int) or D <= 0:
            continue
        Hk = (
            getattr(target, "num_kv_heads", None)
            or getattr(mod, "num_key_value_heads", None)
            or getattr(mod, "num_kv_heads", None)
            or (getattr(cfg, "num_key_value_heads", None) if cfg is not None else None)
            or (getattr(cfg, "num_attention_heads", None) if cfg is not None else None)
        )
        Hq = (
            getattr(target, "num_heads", None)
            or getattr(mod, "num_heads", None)
            or (getattr(cfg, "num_attention_heads", None) if cfg is not None else None)
            or Hk
        )
        rot_dim, rope_base, is_neox = _extract_rope_params(mod, model, D)
        target._mkv_rope_params = (rot_dim, rope_base, is_neox)

        # Propagate Frank absorbed R_v metadata if present on model or module
        if getattr(model, "absorbed_manifold_rv", False) or getattr(
            mod, "_mkv_absorbed_rv", False
        ):
            target._mkv_absorbed_rv = True

        k_bias: torch.Tensor | None = None
        k_proj = getattr(mod, "k_proj", None)
        if k_proj is not None and getattr(k_proj, "bias", None) is not None:
            k_bias = k_proj.bias
        elif getattr(mod, "qkv_proj", None) is not None:
            qkv = mod.qkv_proj
            b = getattr(qkv, "bias", None)
            if b is not None:
                out_sizes = getattr(qkv, "output_sizes", None)
                if out_sizes is not None and len(out_sizes) >= 3:
                    q_sz, k_sz = int(out_sizes[0]), int(out_sizes[1])
                    if b.numel() >= q_sz + k_sz:
                        k_bias = b[q_sz : q_sz + k_sz]
                elif Hq is not None and Hk is not None:
                    q_sz, k_sz = int(Hq) * D, int(Hk) * D
                    if b.numel() >= q_sz + k_sz:
                        k_bias = b[q_sz : q_sz + k_sz]
        if k_bias is None and isinstance(frank_biases, dict):
            k_bias = frank_biases.get(mod_name)
            if k_bias is None:
                k_bias = frank_biases.get(layer_idx)
        if k_bias is None and getattr(mod, "k_proj_bias", None) is not None:
            k_bias = mod.k_proj_bias

        if k_bias is not None and k_bias.numel() % D == 0:
            n_kh = k_bias.numel() // D
            carrier = estimate_fast_carrier_from_bias(
                k_bias.detach().reshape(n_kh, D),
                rotary_dim=rot_dim,
                block_size=block_size,
                base=rope_base,
                max_fast_pairs=max_fast_pairs,
                is_neox_style=is_neox,
            )
            target._mkv_dual_band_carrier = carrier
            target._mkv_dual_band_source = "bias"
            attached += 1
        layer_idx += 1
    return attached


def absorb_value_rotation_into_model(
    model: torch.nn.Module,
    *,
    head_dim: int | None = None,
    rotation_matrix: torch.Tensor | None = None,
    seed: int = 1337,
    use_rht2: bool | None = None,
) -> int:
    """Absorb RoPE-free orthogonal `R_v` / `R_v^T` directly into `W_V` (`v_proj` or
    `qkv_proj` V-slice) and `W_O` (`o_proj`) so `ManifoldAttentionImpl` skips BOTH online
    V/O rotation GEMMs automatically (`MANIFOLD_KV_ABSORBED_RV=1`).

    Exact identity per head:
      `W_{V,h}' = R_v^T @ W_{V,h}`, `b_{V,h}' = b_{V,h} @ R_v`  =>  `v' = v @ R_v`
      `W_{O,h}' = W_{O,h} @ R_v`                               =>  `o_rot @ (W_O')^T = (o_rot @ R_v^T) @ W_O^T`
    Idempotent: skips layers already tagged `_mkv_absorbed_rv = True`.
    """
    rht2_flag = is_rht2_enabled() if use_rht2 is None else bool(use_rht2)
    cfg = getattr(model, "config", None)
    absorbed = 0
    r_cache: dict[tuple[int, str], torch.Tensor] = {}

    def _get_R(D: int, dev: torch.device) -> torch.Tensor:
        if rotation_matrix is not None:
            return rotation_matrix.to(device=dev, dtype=torch.float32)
        key = (D, str(dev))
        mat = r_cache.get(key)
        if mat is None:
            mat = (
                build_rht2_matrix(D, dev, seed=seed)
                if rht2_flag
                else build_rht_matrix(D, dev, seed=seed)
            )
            r_cache[key] = mat
        return mat

    with torch.no_grad():
        for mod in model.modules():
            if getattr(mod, "_mkv_absorbed_rv", False):
                continue
            o_proj = getattr(mod, "o_proj", None)
            if o_proj is None or not hasattr(o_proj, "weight") or o_proj.weight is None:
                continue
            v_proj = getattr(mod, "v_proj", None)
            qkv_proj = getattr(mod, "qkv_proj", None)
            if (
                (v_proj is None or getattr(v_proj, "weight", None) is None)
                and (qkv_proj is None or getattr(qkv_proj, "weight", None) is None)
            ):
                continue
            attn = getattr(mod, "attn", None)
            D = (
                head_dim
                or getattr(attn, "head_size", None)
                or getattr(mod, "head_dim", None)
                or (getattr(cfg, "head_dim", None) if cfg is not None else None)
            )
            if D is None and cfg is not None:
                hs = getattr(cfg, "hidden_size", None)
                nh = getattr(cfg, "num_attention_heads", None)
                if hs and nh:
                    D = int(hs) // int(nh)
            if not isinstance(D, int) or D <= 0:
                continue
            if o_proj.weight.shape[1] % D != 0:
                continue
            Hq = o_proj.weight.shape[1] // D

            R = _get_R(D, o_proj.weight.device)

            # 1. Absorb R_v^T into W_V (and R_v into b_V)
            if v_proj is not None and getattr(v_proj, "weight", None) is not None:
                wv = v_proj.weight
                if wv.shape[0] % D != 0:
                    continue
                Hk = wv.shape[0] // D
                d_in = wv.shape[1]
                R_v_dev = _get_R(D, wv.device)
                RT_v = R_v_dev.T.contiguous()
                wv_3d = wv.float().view(Hk, D, d_in)
                wv_new = torch.matmul(RT_v.unsqueeze(0), wv_3d).reshape(Hk * D, d_in)
                wv.copy_(wv_new.to(wv.dtype))
                if getattr(v_proj, "bias", None) is not None and v_proj.bias is not None:
                    bv = v_proj.bias
                    bv_new = torch.matmul(bv.float().view(Hk, D), R_v_dev).reshape(Hk * D)
                    bv.copy_(bv_new.to(bv.dtype))
            elif qkv_proj is not None and getattr(qkv_proj, "weight", None) is not None:
                wqkv = qkv_proj.weight
                out_sizes = getattr(qkv_proj, "output_sizes", None)
                if out_sizes is not None and len(out_sizes) >= 3:
                    v_start = int(out_sizes[0]) + int(out_sizes[1])
                    v_sz = int(out_sizes[2])
                else:
                    Hk_cfg = (
                        getattr(attn, "num_kv_heads", None)
                        or getattr(mod, "num_key_value_heads", None)
                        or getattr(mod, "num_kv_heads", None)
                        or (getattr(cfg, "num_key_value_heads", None) if cfg is not None else None)
                        or Hq
                    )
                    v_sz = int(Hk_cfg) * D
                    v_start = wqkv.shape[0] - v_sz
                if v_start < 0 or v_sz <= 0 or v_sz % D != 0 or v_start + v_sz > wqkv.shape[0]:
                    continue
                Hk = v_sz // D
                d_in = wqkv.shape[1]
                R_v_dev = _get_R(D, wqkv.device)
                RT_v = R_v_dev.T.contiguous()
                wv_3d = wqkv[v_start : v_start + v_sz].float().view(Hk, D, d_in)
                wv_new = torch.matmul(RT_v.unsqueeze(0), wv_3d).reshape(v_sz, d_in)
                wqkv[v_start : v_start + v_sz].copy_(wv_new.to(wqkv.dtype))
                if getattr(qkv_proj, "bias", None) is not None and qkv_proj.bias is not None:
                    bqkv = qkv_proj.bias
                    bv_new = torch.matmul(
                        bqkv[v_start : v_start + v_sz].float().view(Hk, D), R_v_dev
                    ).reshape(v_sz)
                    bqkv[v_start : v_start + v_sz].copy_(bv_new.to(bqkv.dtype))

            # 2. Absorb R_v into W_O: W_{O,h}' = W_{O,h} @ R_v
            wo = o_proj.weight
            d_out = wo.shape[0]
            wo_3d = wo.float().view(d_out, Hq, D)
            wo_new = torch.matmul(wo_3d, R).reshape(d_out, Hq * D)
            wo.copy_(wo_new.to(wo.dtype))

            mod._mkv_absorbed_rv = True
            if attn is not None:
                attn._mkv_absorbed_rv = True
            absorbed += 1

    if absorbed > 0:
        model.absorbed_manifold_rv = True
    return absorbed


def pack_bits(codes: torch.Tensor, bits: int) -> torch.Tensor:
    c = codes.to(torch.uint8)
    *lead, D = c.shape
    if bits == 2:
        g = c.reshape(*lead, D // 4, 4)
        return (
            g[..., 0] | (g[..., 1] << 2) | (g[..., 2] << 4) | (g[..., 3] << 6)
        ).contiguous()
    if bits == 3:
        g = (c & 7).reshape(*lead, D // 8, 8)
        b0 = g[..., 0] | (g[..., 1] << 3) | ((g[..., 2] & 3) << 6)
        b1 = (g[..., 2] >> 2) | (g[..., 3] << 1) | (g[..., 4] << 4) | ((g[..., 5] & 1) << 7)
        b2 = (g[..., 5] >> 1) | (g[..., 6] << 2) | (g[..., 7] << 5)
        return torch.stack([b0, b1, b2], dim=-1).reshape(*lead, (D * 3) // 8).contiguous()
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
    raise ValueError(f"Unsupported bit-width {bits}; expected 2, 3, 4, or 5")


def unpack_bits(packed: torch.Tensor, bits: int, D: int) -> torch.Tensor:
    p = packed.to(torch.uint8)
    *lead, _ = p.shape
    if bits == 2:
        return (
            torch.stack([(p >> (2 * i)) & 3 for i in range(4)], dim=-1)
            .reshape(*lead, D)
            .to(torch.long)
        )
    if bits == 3:
        g = p.reshape(*lead, D // 8, 3)
        b0, b1, b2 = g[..., 0], g[..., 1], g[..., 2]
        c0 = b0 & 7
        c1 = (b0 >> 3) & 7
        c2 = ((b0 >> 6) & 3) | ((b1 & 1) << 2)
        c3 = (b1 >> 1) & 7
        c4 = (b1 >> 4) & 7
        c5 = ((b1 >> 7) & 1) | ((b2 & 3) << 1)
        c6 = (b2 >> 2) & 7
        c7 = (b2 >> 5) & 7
        return (
            torch.stack([c0, c1, c2, c3, c4, c5, c6, c7], dim=-1)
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
    raise ValueError(f"Unsupported bit-width {bits}; expected 2, 3, 4, or 5")


def compute_bp_tail_layout(
    block_size: int,
    slot_bytes: int,
    head_dim: int,
    tail_sub_blk: int = TAIL_SUB_BLK,
    tail_ring_pages: int = 1,
) -> tuple[int, int]:
    if block_size < tail_sub_blk or slot_bytes <= 0 or head_dim <= 0 or tail_sub_blk <= 0:
        return 0, 0
    toks_per_blk = (int(block_size) * int(slot_bytes)) // (4 * int(head_dim))
    if toks_per_blk <= 0:
        return 0, 0
    total_tail_toks = int(tail_sub_blk) * max(1, int(tail_ring_pages))
    k_tail = (total_tail_toks + toks_per_blk - 1) // toks_per_blk
    max_blks = MAX_BP_SPEC_TAIL_BLOCKS if tail_ring_pages > 1 else MAX_BP_TAIL_BLOCKS
    if k_tail > max_blks:
        return 0, 0
    return k_tail, toks_per_blk


def _kv_as_bf16_blocks(
    kv_cache: torch.Tensor, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """View `(num_blocks, block_size, Hk, ss)` uint8 (including padded hybrid
    inter-block `stride(0)`) as 2D `(num_blocks, blk_bytes // 2)` 16-bit floats."""
    num_blocks, block_size, Hk, ss = kv_cache.shape
    blk_bytes = block_size * Hk * ss
    return torch.as_strided(
        kv_cache,
        size=(num_blocks, blk_bytes),
        stride=(kv_cache.stride(0), 1),
    ).view(dtype)


def _bp_tail_copy(
    kv_cache: torch.Tensor,
    tail_blk_row: torch.Tensor,
    start_t: int,
    n: int,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    toks_per_blk: int,
    write: bool,
    tail_kv_buf: torch.Tensor | None = None,
) -> bool:
    if n <= 0 or toks_per_blk <= 0:
        return False
    Hk, D = k_buf.shape[1], k_buf.shape[2]
    if tail_kv_buf is not None:
        kv_flat = tail_kv_buf
        num_blocks = tail_kv_buf.shape[0]
    else:
        num_blocks = kv_cache.shape[0]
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
    tail_kv_buf: torch.Tensor | None = None,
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
        tail_kv_buf=tail_kv_buf,
    )


def bp_tail_read_slice(
    kv_cache: torch.Tensor,
    tail_blk_row: torch.Tensor,
    start_t: int,
    end_t: int,
    k_dst: torch.Tensor,
    v_dst: torch.Tensor,
    toks_per_blk: int,
    tail_kv_buf: torch.Tensor | None = None,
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
        tail_kv_buf=tail_kv_buf,
    )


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
    if is_xpu:
        target = 512
    elif num_sms > 0:
        target = max(64, 2 * num_sms)
    else:
        target = 128
    if B * Hk >= target:
        return 1
    if max_seq_len >= 65536:
        cap = 64
    elif max_seq_len >= 16384:
        cap = 32
    elif max_seq_len > 4096:
        cap = 16
    else:
        cap = 8
    ns = min(cap, max(1, target // max(1, B * Hk)), n_tiles)
    return 1 << (ns.bit_length() - 1)


if HAVE_TRITON:

    @triton.jit
    def _pack_sc_gate_i16(sc_f32, gate_u8):
        sc_clean = tl.where(sc_f32 == sc_f32, tl.abs(sc_f32), 0.0)
        sc_pos = tl.minimum(tl.maximum(sc_clean, 0.0), 65504.0).to(tl.float16)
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
    def _bsearch_3b(z, thr_ptr):
        t0, t1, t2, t3 = (
            tl.load(thr_ptr + 0),
            tl.load(thr_ptr + 1),
            tl.load(thr_ptr + 2),
            tl.load(thr_ptr + 3),
        )
        t4, t5, t6 = (
            tl.load(thr_ptr + 4),
            tl.load(thr_ptr + 5),
            tl.load(thr_ptr + 6),
        )
        r2 = z >= t3
        idx = tl.where(r2, 4, 0)
        r1 = z >= tl.where(r2, t5, t1)
        idx = idx + tl.where(r1, 2, 0)
        t_leaf = tl.where(r2, tl.where(r1, t6, t4), tl.where(r1, t2, t0))
        return idx + tl.where(z >= t_leaf, 1, 0)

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
        mu_f16,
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
        N_TAIL_BLKS=0,
        HAS_LAST_TOK: tl.constexpr = False,
        last_tok=None,
        LAST_TOK_POS: tl.constexpr = 63,
    ):
        if BP_TAIL_MODE:
            tb_i = offs_t // TOKS_PER_BLK
            tb_off = offs_t - tb_i * TOKS_PER_BLK
            tb_in_range = tb_i < STRIDE_TBT
            t_phys = tl.load(
                TAIL_BLK_PTR + PID_B * STRIDE_TBT + tb_i, mask=tb_in_range, other=0
            ).to(tl.int64)
            t_ok = tb_in_range & (t_phys > 0) & (t_phys < N_TAIL_BLKS)
            t_phys_safe = tl.where(t_ok, t_phys, 0)
            load_ok = (t_ok & (offs_t < LAST_TOK_POS)) if HAS_LAST_TOK else t_ok
            row_base = (
                x_ptr
                + t_phys_safe[:, None] * STRIDE_TS
                + tb_off[:, None] * STRIDE_TT
                + pid_h * STRIDE_TH
                + V_OFFSET
            )
        else:
            row_base = x_ptr + tok_idx[:, None] * stride_n + pid_h * stride_h

        mu_f32 = mu_f16.to(tl.float32)
        if BITS == 2:
            PACK2: tl.constexpr = HEAD_DIM // 4
            op = tl.arange(0, PACK2)
            if BP_TAIL_MODE:
                lm2 = load_ok[:, None]
                x0 = tl.load(row_base + op[None, :] * 4 + 0, mask=lm2, other=0.0).to(
                    tl.float32
                )
                x1 = tl.load(row_base + op[None, :] * 4 + 1, mask=lm2, other=0.0).to(
                    tl.float32
                )
                x2 = tl.load(row_base + op[None, :] * 4 + 2, mask=lm2, other=0.0).to(
                    tl.float32
                )
                x3 = tl.load(row_base + op[None, :] * 4 + 3, mask=lm2, other=0.0).to(
                    tl.float32
                )
                if HAS_LAST_TOK:
                    l_ev, l_od = tl.split(
                        tl.reshape(last_tok.to(tl.float32), (PACK2 * 2, 2))
                    )
                    lx0, lx2 = tl.split(tl.reshape(l_ev, (PACK2, 2)))
                    lx1, lx3 = tl.split(tl.reshape(l_od, (PACK2, 2)))
                    is_last = (offs_t == LAST_TOK_POS)[:, None]
                    x0 = tl.where(is_last, lx0[None, :], x0)
                    x1 = tl.where(is_last, lx1[None, :], x1)
                    x2 = tl.where(is_last, lx2[None, :], x2)
                    x3 = tl.where(is_last, lx3[None, :], x3)
            else:
                x0 = tl.load(row_base + op[None, :] * 4 + 0).to(tl.float32)
                x1 = tl.load(row_base + op[None, :] * 4 + 1).to(tl.float32)
                x2 = tl.load(row_base + op[None, :] * 4 + 2).to(tl.float32)
                x3 = tl.load(row_base + op[None, :] * 4 + 3).to(tl.float32)
            x_sq = tl.sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3, axis=1)
            m_ev, m_od = tl.split(tl.reshape(mu_f32, (PACK2 * 2, 2)))
            mu0, mu2 = tl.split(tl.reshape(m_ev, (PACK2, 2)))
            mu1, mu3 = tl.split(tl.reshape(m_od, (PACK2, 2)))
            d0 = x0 - mu0[None, :]
            d1 = x1 - mu1[None, :]
            d2 = x2 - mu2[None, :]
            d3 = x3 - mu3[None, :]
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
        elif BITS == 3:
            N_GRP8: tl.constexpr = HEAD_DIM // 8
            PACK3: tl.constexpr = (HEAD_DIM * 3) // 8
            op = tl.arange(0, N_GRP8)
            if BP_TAIL_MODE:
                lm3 = load_ok[:, None]
                x0 = tl.load(row_base + op[None, :] * 8 + 0, mask=lm3, other=0.0).to(tl.float32)
                x1 = tl.load(row_base + op[None, :] * 8 + 1, mask=lm3, other=0.0).to(tl.float32)
                x2 = tl.load(row_base + op[None, :] * 8 + 2, mask=lm3, other=0.0).to(tl.float32)
                x3 = tl.load(row_base + op[None, :] * 8 + 3, mask=lm3, other=0.0).to(tl.float32)
                x4 = tl.load(row_base + op[None, :] * 8 + 4, mask=lm3, other=0.0).to(tl.float32)
                x5 = tl.load(row_base + op[None, :] * 8 + 5, mask=lm3, other=0.0).to(tl.float32)
                x6 = tl.load(row_base + op[None, :] * 8 + 6, mask=lm3, other=0.0).to(tl.float32)
                x7 = tl.load(row_base + op[None, :] * 8 + 7, mask=lm3, other=0.0).to(tl.float32)
                if HAS_LAST_TOK:
                    l_e, l_o = tl.split(tl.reshape(last_tok.to(tl.float32), (N_GRP8 * 4, 2)))
                    l_ee, l_eo = tl.split(tl.reshape(l_e, (N_GRP8 * 2, 2)))
                    l_oe, l_oo = tl.split(tl.reshape(l_o, (N_GRP8 * 2, 2)))
                    lx0, lx4 = tl.split(tl.reshape(l_ee, (N_GRP8, 2)))
                    lx2, lx6 = tl.split(tl.reshape(l_eo, (N_GRP8, 2)))
                    lx1, lx5 = tl.split(tl.reshape(l_oe, (N_GRP8, 2)))
                    lx3, lx7 = tl.split(tl.reshape(l_oo, (N_GRP8, 2)))
                    is_last = (offs_t == LAST_TOK_POS)[:, None]
                    x0 = tl.where(is_last, lx0[None, :], x0)
                    x1 = tl.where(is_last, lx1[None, :], x1)
                    x2 = tl.where(is_last, lx2[None, :], x2)
                    x3 = tl.where(is_last, lx3[None, :], x3)
                    x4 = tl.where(is_last, lx4[None, :], x4)
                    x5 = tl.where(is_last, lx5[None, :], x5)
                    x6 = tl.where(is_last, lx6[None, :], x6)
                    x7 = tl.where(is_last, lx7[None, :], x7)
            else:
                x0 = tl.load(row_base + op[None, :] * 8 + 0).to(tl.float32)
                x1 = tl.load(row_base + op[None, :] * 8 + 1).to(tl.float32)
                x2 = tl.load(row_base + op[None, :] * 8 + 2).to(tl.float32)
                x3 = tl.load(row_base + op[None, :] * 8 + 3).to(tl.float32)
                x4 = tl.load(row_base + op[None, :] * 8 + 4).to(tl.float32)
                x5 = tl.load(row_base + op[None, :] * 8 + 5).to(tl.float32)
                x6 = tl.load(row_base + op[None, :] * 8 + 6).to(tl.float32)
                x7 = tl.load(row_base + op[None, :] * 8 + 7).to(tl.float32)
            x_sq = tl.sum(
                x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3
                + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7,
                axis=1,
            )
            m_e, m_o = tl.split(tl.reshape(mu_f32, (N_GRP8 * 4, 2)))
            m_ee, m_eo = tl.split(tl.reshape(m_e, (N_GRP8 * 2, 2)))
            m_oe, m_oo = tl.split(tl.reshape(m_o, (N_GRP8 * 2, 2)))
            mu0, mu4 = tl.split(tl.reshape(m_ee, (N_GRP8, 2)))
            mu2, mu6 = tl.split(tl.reshape(m_eo, (N_GRP8, 2)))
            mu1, mu5 = tl.split(tl.reshape(m_oe, (N_GRP8, 2)))
            mu3, mu7 = tl.split(tl.reshape(m_oo, (N_GRP8, 2)))
            d0, d1 = x0 - mu0[None, :], x1 - mu1[None, :]
            d2, d3 = x2 - mu2[None, :], x3 - mu3[None, :]
            d4, d5 = x4 - mu4[None, :], x5 - mu5[None, :]
            d6, d7 = x6 - mu6[None, :], x7 - mu7[None, :]
            d_sq = tl.sum(
                d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
                + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7,
                axis=1,
            )
            g = d_sq < x_sq
            u0, u1 = tl.where(g[:, None], d0, x0), tl.where(g[:, None], d1, x1)
            u2, u3 = tl.where(g[:, None], d2, x2), tl.where(g[:, None], d3, x3)
            u4, u5 = tl.where(g[:, None], d4, x4), tl.where(g[:, None], d5, x5)
            u6, u7 = tl.where(g[:, None], d6, x6), tl.where(g[:, None], d7, x7)
            u_sq = tl.where(g, d_sq, x_sq)
            inv_rms = (1.0 / tl.sqrt(u_sq / HEAD_DIM + 1e-12))[:, None]
            q0 = _bsearch_3b(u0 * inv_rms, thr_ptr).to(tl.uint32)
            q1 = _bsearch_3b(u1 * inv_rms, thr_ptr).to(tl.uint32)
            q2 = _bsearch_3b(u2 * inv_rms, thr_ptr).to(tl.uint32)
            q3 = _bsearch_3b(u3 * inv_rms, thr_ptr).to(tl.uint32)
            q4 = _bsearch_3b(u4 * inv_rms, thr_ptr).to(tl.uint32)
            q5 = _bsearch_3b(u5 * inv_rms, thr_ptr).to(tl.uint32)
            q6 = _bsearch_3b(u6 * inv_rms, thr_ptr).to(tl.uint32)
            q7 = _bsearch_3b(u7 * inv_rms, thr_ptr).to(tl.uint32)
            qv0, qv1 = tl.load(cb_ptr + q0), tl.load(cb_ptr + q1)
            qv2, qv3 = tl.load(cb_ptr + q2), tl.load(cb_ptr + q3)
            qv4, qv5 = tl.load(cb_ptr + q4), tl.load(cb_ptr + q5)
            qv6, qv7 = tl.load(cb_ptr + q6), tl.load(cb_ptr + q7)
            b0 = (q0 | (q1 << 3) | ((q2 & 3) << 6)).to(tl.uint8)
            b1 = ((q2 >> 2) | (q3 << 1) | (q4 << 4) | ((q5 & 1) << 7)).to(tl.uint8)
            b2 = ((q5 >> 1) | (q6 << 2) | (q7 << 5)).to(tl.uint8)
            dst3 = sub_base + CODES_OFF + offs_t[:, None] * PACK3
            tl.store(dst3 + op[None, :] * 3 + 0, b0)
            tl.store(dst3 + op[None, :] * 3 + 1, b1)
            tl.store(dst3 + op[None, :] * 3 + 2, b2)
            num = tl.sum(
                u0 * qv0 + u1 * qv1 + u2 * qv2 + u3 * qv3
                + u4 * qv4 + u5 * qv5 + u6 * qv6 + u7 * qv7,
                axis=1,
            )
            if USE_PROJ_EXACT:
                sc = tl.where(num > 1e-12, u_sq / (num + 1e-12), 0.0)
            else:
                den = (
                    tl.sum(
                        qv0 * qv0 + qv1 * qv1 + qv2 * qv2 + qv3 * qv3
                        + qv4 * qv4 + qv5 * qv5 + qv6 * qv6 + qv7 * qv7,
                        axis=1,
                    )
                    + 1e-12
                )
                sc = num / den
        else:
            HALF_D: tl.constexpr = HEAD_DIM // 2
            op = tl.arange(0, HALF_D)
            if BP_TAIL_MODE:
                lm2 = load_ok[:, None]
                x0 = tl.load(row_base + op[None, :] * 2 + 0, mask=lm2, other=0.0).to(
                    tl.float32
                )
                x1 = tl.load(row_base + op[None, :] * 2 + 1, mask=lm2, other=0.0).to(
                    tl.float32
                )
                if HAS_LAST_TOK:
                    lx0, lx1 = tl.split(
                        tl.reshape(last_tok.to(tl.float32), (HALF_D, 2))
                    )
                    is_last = (offs_t == LAST_TOK_POS)[:, None]
                    x0 = tl.where(is_last, lx0[None, :], x0)
                    x1 = tl.where(is_last, lx1[None, :], x1)
            else:
                x0 = tl.load(row_base + op[None, :] * 2 + 0).to(tl.float32)
                x1 = tl.load(row_base + op[None, :] * 2 + 1).to(tl.float32)
            x_sq = tl.sum(x0 * x0 + x1 * x1, axis=1)
            mu0, mu1 = tl.split(tl.reshape(mu_f32, (HALF_D, 2)))
            d0 = x0 - mu0[None, :]
            d1 = x1 - mu1[None, :]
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
        elif BITS == 3:
            N_GRP8: tl.constexpr = HEAD_DIM // 8
            PACK3: tl.constexpr = (HEAD_DIM * 3) // 8
            op = tl.arange(0, N_GRP8)
            x0 = tl.load(x_ptr + row_off + op * 8 + 0).to(tl.float32)
            x1 = tl.load(x_ptr + row_off + op * 8 + 1).to(tl.float32)
            x2 = tl.load(x_ptr + row_off + op * 8 + 2).to(tl.float32)
            x3 = tl.load(x_ptr + row_off + op * 8 + 3).to(tl.float32)
            x4 = tl.load(x_ptr + row_off + op * 8 + 4).to(tl.float32)
            x5 = tl.load(x_ptr + row_off + op * 8 + 5).to(tl.float32)
            x6 = tl.load(x_ptr + row_off + op * 8 + 6).to(tl.float32)
            x7 = tl.load(x_ptr + row_off + op * 8 + 7).to(tl.float32)
            x_sq = tl.sum(
                x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3
                + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7,
                axis=0,
            )
            inv_rms = 1.0 / tl.sqrt(x_sq / HEAD_DIM + 1e-12)
            q0 = _bsearch_3b(x0 * inv_rms, thr_ptr).to(tl.uint32)
            q1 = _bsearch_3b(x1 * inv_rms, thr_ptr).to(tl.uint32)
            q2 = _bsearch_3b(x2 * inv_rms, thr_ptr).to(tl.uint32)
            q3 = _bsearch_3b(x3 * inv_rms, thr_ptr).to(tl.uint32)
            q4 = _bsearch_3b(x4 * inv_rms, thr_ptr).to(tl.uint32)
            q5 = _bsearch_3b(x5 * inv_rms, thr_ptr).to(tl.uint32)
            q6 = _bsearch_3b(x6 * inv_rms, thr_ptr).to(tl.uint32)
            q7 = _bsearch_3b(x7 * inv_rms, thr_ptr).to(tl.uint32)
            qv0, qv1 = tl.load(cb_ptr + q0), tl.load(cb_ptr + q1)
            qv2, qv3 = tl.load(cb_ptr + q2), tl.load(cb_ptr + q3)
            qv4, qv5 = tl.load(cb_ptr + q4), tl.load(cb_ptr + q5)
            qv6, qv7 = tl.load(cb_ptr + q6), tl.load(cb_ptr + q7)
            b0 = (q0 | (q1 << 3) | ((q2 & 3) << 6)).to(tl.uint8)
            b1 = ((q2 >> 2) | (q3 << 1) | (q4 << 4) | ((q5 & 1) << 7)).to(tl.uint8)
            b2 = ((q5 >> 1) | (q6 << 2) | (q7 << 5)).to(tl.uint8)
            dst3 = sub_base + CODES_OFF + off_t * PACK3
            tl.store(dst3 + op * 3 + 0, b0)
            tl.store(dst3 + op * 3 + 1, b1)
            tl.store(dst3 + op * 3 + 2, b2)
            num = tl.sum(
                x0 * qv0 + x1 * qv1 + x2 * qv2 + x3 * qv3
                + x4 * qv4 + x5 * qv5 + x6 * qv6 + x7 * qv7,
                axis=0,
            )
            sc = (
                tl.where(num > 1e-12, x_sq / (num + 1e-12), 0.0)
                if USE_PROJ_EXACT
                else num
                / (
                    tl.sum(
                        qv0 * qv0 + qv1 * qv1 + qv2 * qv2 + qv3 * qv3
                        + qv4 * qv4 + qv5 * qv5 + qv6 * qv6 + qv7 * qv7,
                        axis=0,
                    )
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
            # 16-shape SWAR sign-XOR (cb_ptr is int32[16, 4] positive float32 bit patterns)
            b = tl.load(
                sub_base
                + CODES_OFF
                + (sub_off0 + offs_t[:, None]) * PACK2
                + tl.arange(0, PACK2)[None, :],
                mask=valid[:, None],
                other=0,
            ).to(tl.int32)
            s_idx = (b & 15) * 4
            v0 = (
                tl.load(cb_ptr + s_idx + 0).to(tl.uint32)
                ^ (((b >> 4) & 1).to(tl.uint32) << 31)
            ).to(tl.float32, bitcast=True)
            v1 = (
                tl.load(cb_ptr + s_idx + 1).to(tl.uint32)
                ^ (((b >> 5) & 1).to(tl.uint32) << 31)
            ).to(tl.float32, bitcast=True)
            v2 = (
                tl.load(cb_ptr + s_idx + 2).to(tl.uint32)
                ^ (((b >> 6) & 1).to(tl.uint32) << 31)
            ).to(tl.float32, bitcast=True)
            v3 = (
                tl.load(cb_ptr + s_idx + 3).to(tl.uint32)
                ^ (((b >> 7) & 1).to(tl.uint32) << 31)
            ).to(tl.float32, bitcast=True)
            return tl.interleave(tl.interleave(v0, v2), tl.interleave(v1, v3))
        elif BITS == 2:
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
        elif BITS == 3:
            N_GRP8: tl.constexpr = HEAD_DIM // 8
            PACK3: tl.constexpr = (HEAD_DIM * 3) // 8
            op = tl.arange(0, N_GRP8)
            tbase = sub_base + CODES_OFF + (sub_off0 + offs_t[:, None]) * PACK3
            b0 = tl.load(tbase + op[None, :] * 3 + 0, mask=valid[:, None], other=0).to(tl.int32)
            b1 = tl.load(tbase + op[None, :] * 3 + 1, mask=valid[:, None], other=0).to(tl.int32)
            b2 = tl.load(tbase + op[None, :] * 3 + 2, mask=valid[:, None], other=0).to(tl.int32)
            v0 = tl.load(cb_ptr + (b0 & 7))
            v1 = tl.load(cb_ptr + ((b0 >> 3) & 7))
            v2 = tl.load(cb_ptr + (((b0 >> 6) & 3) | ((b1 & 1) << 2)))
            v3 = tl.load(cb_ptr + ((b1 >> 1) & 7))
            v4 = tl.load(cb_ptr + ((b1 >> 4) & 7))
            v5 = tl.load(cb_ptr + (((b1 >> 7) & 1) | ((b2 & 3) << 1)))
            v6 = tl.load(cb_ptr + ((b2 >> 2) & 7))
            v7 = tl.load(cb_ptr + ((b2 >> 5) & 7))
            a0246 = tl.interleave(tl.interleave(v0, v4), tl.interleave(v2, v6))
            a1357 = tl.interleave(tl.interleave(v1, v5), tl.interleave(v3, v7))
            return tl.interleave(a0246, a1357)
        elif BITS == 4:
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
        else:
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
        USE_LOOP: tl.constexpr = (HEAD_DIM >= 512) and (SUB_BLK >= 16)
        USE_SPLIT: tl.constexpr = (
            (not USE_LOOP) and (HEAD_DIM >= 256) and (SUB_BLK >= 32)
        )
        if USE_LOOP:
            TILE_M: tl.constexpr = 8
            kn_sum = 0.0
            if not HAS_SINK_MASK:
                for tb in range(0, SUB_BLK, TILE_M):
                    tok = (tok_start + tb + tl.arange(0, TILE_M)).to(tl.int64)
                    kt = tl.load(
                        k_ptr
                        + tok[:, None] * stride_kn
                        + pid_h * stride_kh
                        + offs_d[None, :]
                    ).to(tl.float32)
                    kn_sum += tl.sum(
                        tl.sqrt(tl.maximum(tl.sum(kt * kt, axis=1), 1e-12))
                    )
            thr0 = 2.0 * tl.maximum(kn_sum / SUB_BLK, 1e-6)
            w0_sum = 0.0
            kn0_sum = 0.0
            if not HAS_SINK_MASK:
                for tb in range(0, SUB_BLK, TILE_M):
                    tok = (tok_start + tb + tl.arange(0, TILE_M)).to(tl.int64)
                    kt = tl.load(
                        k_ptr
                        + tok[:, None] * stride_kn
                        + pid_h * stride_kh
                        + offs_d[None, :]
                    ).to(tl.float32)
                    kn = tl.sqrt(tl.maximum(tl.sum(kt * kt, axis=1), 1e-12))
                    m0 = kn <= thr0
                    w0_sum += tl.sum(m0.to(tl.float32))
                    kn0_sum += tl.sum(tl.where(m0, kn, 0.0))
            thr1 = 3.0 * tl.maximum(kn0_sum / tl.maximum(w0_sum, 1.0), 1e-6)
            k_sum = tl.zeros((HEAD_DIM,), dtype=tl.float32)
            v_sum = tl.zeros((HEAD_DIM,), dtype=tl.float32)
            cnt_sum = 0.0
            for tb in range(0, SUB_BLK, TILE_M):
                tok = (tok_start + tb + tl.arange(0, TILE_M)).to(tl.int64)
                kt = tl.load(
                    k_ptr
                    + tok[:, None] * stride_kn
                    + pid_h * stride_kh
                    + offs_d[None, :]
                ).to(tl.float32)
                if HAS_SINK_MASK:
                    m = tl.load(sink_mask_ptr + tok) == 0
                else:
                    kn = tl.sqrt(tl.maximum(tl.sum(kt * kt, axis=1), 1e-12))
                    m = kn <= thr1
                cnt_sum += tl.sum(m.to(tl.float32))
                k_sum += tl.sum(tl.where(m[:, None], kt, 0.0), axis=0)
                vt = tl.load(
                    v_ptr
                    + tok[:, None] * stride_vn
                    + pid_h * stride_vh
                    + offs_d[None, :]
                ).to(tl.float32)
                v_sum += tl.sum(tl.where(m[:, None], vt, 0.0), axis=0)
            cnt = tl.maximum(cnt_sum, 1.0)
            km_f32 = k_sum / cnt
            vm_f32 = v_sum / cnt
        elif not USE_SPLIT:
            tok = (tok_start + tl.arange(0, SUB_BLK)).to(tl.int64)
            k = tl.load(
                k_ptr + tok[:, None] * stride_kn + pid_h * stride_kh + offs_d[None, :]
            ).to(tl.float32)
            if HAS_SINK_MASK:
                m = tl.load(sink_mask_ptr + tok) == 0
            else:
                kn = tl.sqrt(tl.maximum(tl.sum(k * k, axis=1), 1e-12))
                m0 = kn <= 2.0 * tl.maximum(tl.sum(kn) / SUB_BLK, 1e-6)
                m1 = tl.sum(tl.where(m0, kn, 0.0)) / tl.maximum(
                    tl.sum(m0.to(tl.float32)), 1.0
                )
                m = kn <= 3.0 * tl.maximum(m1, 1e-6)
            cnt = tl.maximum(tl.sum(m.to(tl.float32)), 1.0)
            km_f32 = tl.sum(tl.where(m[:, None], k, 0.0), axis=0) / cnt
            v = tl.load(
                v_ptr + tok[:, None] * stride_vn + pid_h * stride_vh + offs_d[None, :]
            ).to(tl.float32)
            vm_f32 = tl.sum(tl.where(m[:, None], v, 0.0), axis=0) / cnt
        else:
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
                m_lo = tl.load(sink_mask_ptr + t0) == 0
                m_hi = tl.load(sink_mask_ptr + t1) == 0
            else:
                kn0 = tl.sqrt(tl.maximum(tl.sum(k0 * k0, axis=1), 1e-12))
                kn1 = tl.sqrt(tl.maximum(tl.sum(k1 * k1, axis=1), 1e-12))
                thr0 = 2.0 * tl.maximum((tl.sum(kn0) + tl.sum(kn1)) / SUB_BLK, 1e-6)
                m0l, m0h = kn0 <= thr0, kn1 <= thr0
                c0 = tl.maximum(
                    tl.sum(m0l.to(tl.float32)) + tl.sum(m0h.to(tl.float32)), 1.0
                )
                thr1 = 3.0 * tl.maximum(
                    (tl.sum(tl.where(m0l, kn0, 0.0)) + tl.sum(tl.where(m0h, kn1, 0.0)))
                    / c0,
                    1e-6,
                )
                m_lo, m_hi = kn0 <= thr1, kn1 <= thr1
            cnt = tl.maximum(
                tl.sum(m_lo.to(tl.float32)) + tl.sum(m_hi.to(tl.float32)), 1.0
            )
            km_f32 = (
                tl.sum(tl.where(m_lo[:, None], k0, 0.0), axis=0)
                + tl.sum(tl.where(m_hi[:, None], k1, 0.0), axis=0)
            ) / cnt
            v0 = tl.load(
                v_ptr + t0[:, None] * stride_vn + pid_h * stride_vh + offs_d[None, :]
            ).to(tl.float32)
            v1 = tl.load(
                v_ptr + t1[:, None] * stride_vn + pid_h * stride_vh + offs_d[None, :]
            ).to(tl.float32)
            vm_f32 = (
                tl.sum(tl.where(m_lo[:, None], v0, 0.0), axis=0)
                + tl.sum(tl.where(m_hi[:, None], v1, 0.0), axis=0)
            ) / cnt
        k_mu_f16 = tl.where(
            km_f32 == km_f32, tl.maximum(tl.minimum(km_f32, 65504.0), -65504.0), 0.0
        ).to(tl.float16)
        v_mu_f16 = tl.where(
            vm_f32 == vm_f32, tl.maximum(tl.minimum(vm_f32, 65504.0), -65504.0), 0.0
        ).to(tl.float16)
        tl.store(
            (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d, k_mu_f16
        )
        tl.store(
            (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d, v_mu_f16
        )
        return k_mu_f16, v_mu_f16

    @triton.jit
    def _fused_store_side(
        src_ptr,
        stride_n,
        stride_h,
        tok_start,
        pid_h,
        sub_base,
        mu_f16,
        cb_ptr,
        thr_ptr,
        CODES_OFF: tl.constexpr,
        SC_OFF: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        IS_S4D: tl.constexpr = False,
    ):
        TILE_T: tl.constexpr = (
            4
            if (HEAD_DIM >= 512 and SUB_BLK >= 4)
            else (
                8
                if (HEAD_DIM >= 256 and SUB_BLK >= 8)
                else (16 if SUB_BLK >= 16 else SUB_BLK)
            )
        )
        for tb in range(0, SUB_BLK, TILE_T):
            offs_t = tb + tl.arange(0, TILE_T)
            tok_idx = (tok_start + offs_t).to(tl.int64)
            _quant_pack_2d(
                src_ptr,
                tok_idx,
                stride_n,
                pid_h,
                stride_h,
                mu_f16,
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
    def _apply_online_v_coherence_subblock(
        v_ptr,
        tok_start,
        stride_vn,
        stride_vh,
        pid_h,
        sub_base,
        v_mu_f16,
        cb_v_unpack_ptr,
        V_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        V_BITS: tl.constexpr,
        IS_S4D_V: tl.constexpr,
    ):
        """Online per-block Value-coherence scale c_b* (Prop. 1(3)) folded into stored v_sc."""
        offs_d = tl.arange(0, HEAD_DIM)
        v_mu = v_mu_f16.to(tl.float32)
        TILE_T: tl.constexpr = (
            8 if (HEAD_DIM >= 256 and SUB_BLK >= 8) else (16 if SUB_BLK >= 16 else SUB_BLK)
        )
        sum_y = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        sum_yh = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        tot_y_sq = 0.0
        tot_err_sq = 0.0
        for tb in range(0, SUB_BLK, TILE_T):
            offs_t = tl.arange(0, TILE_T)
            sub_t = tb + offs_t
            tok = (tok_start + sub_t).to(tl.int64)
            valid = sub_t < SUB_BLK
            v_raw = tl.load(
                v_ptr + tok[:, None] * stride_vn + pid_h * stride_vh + offs_d[None, :]
            ).to(tl.float32)
            sc, gate = _decode_sc_gate_i16(
                tl.load((sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + sub_t)
            )
            y = v_raw - tl.where(gate[:, None] > 0.0, v_mu[None, :], 0.0)
            q_vals = _unpack_codes_2d(
                sub_base,
                V_OFF,
                tb,
                offs_t,
                valid,
                cb_v_unpack_ptr,
                HEAD_DIM,
                V_BITS,
                IS_S4D=IS_S4D_V,
            ).to(tl.float32)
            y_hat = q_vals * sc[:, None]
            diff = y - y_hat
            sum_y += tl.sum(y, axis=0)
            sum_yh += tl.sum(y_hat, axis=0)
            tot_y_sq += tl.sum(y * y)
            tot_err_sq += tl.sum(diff * diff)
        if tot_y_sq > 1e-12:
            delta_b = tl.minimum(tl.maximum(tot_err_sq / tot_y_sq, 0.0), 0.5)
            one_m_d = tl.maximum(1.0 - delta_b, 1e-3)
            rho_v = tl.sum(sum_y * sum_y) / tot_y_sq
            sum_eta = sum_yh - one_m_d * sum_y
            tot_eta_sq = tl.maximum(delta_b * one_m_d * tot_y_sq, 1e-12)
            rho_eta = tl.sum(sum_eta * sum_eta) / tot_eta_sq
            c_star = 1.0 / tl.maximum(
                one_m_d + delta_b * (rho_eta / tl.maximum(rho_v, 1.0)), 1e-3
            )
            c_star = tl.minimum(tl.maximum(c_star, 1.0), 1.0 / one_m_d)
            offs_all = tl.arange(0, SUB_BLK)
            raw_i16 = tl.load(
                (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + offs_all
            )
            sc_old, g_old = _decode_sc_gate_i16(raw_i16)
            tl.store(
                (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + offs_all,
                _pack_sc_gate_i16(sc_old * c_star, (g_old > 0.0).to(tl.uint8)),
            )

    @triton.jit
    def _manifold_store_fused_subblock_kernel(
        k_rot_ptr,
        v_rot_ptr,
        kv_sub_ptr,
        sub_ids_ptr,
        tok_starts_ptr,
        sink_mask_ptr,
        cb_k_ptr,
        thr_k_ptr,
        cb_v_ptr,
        thr_v_ptr,
        cb_v_unpack_ptr,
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
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        V_USE_PROJ_EXACT: tl.constexpr,
        HAS_SINK_MASK: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        V_USE_COHERENCE: tl.constexpr = False,
    ):
        K_PACK: tl.constexpr = (HEAD_DIM * K_BITS) // 8
        V_PACK: tl.constexpr = (HEAD_DIM * V_BITS) // 8
        V_OFF: tl.constexpr = SUB_BLK * K_PACK
        KSC_OFF: tl.constexpr = V_OFF + SUB_BLK * V_PACK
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
        k_mu_f16, v_mu_f16 = _dc_compute_mu_contig(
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
            k_mu_f16,
            cb_k_ptr,
            thr_k_ptr,
            0,
            KSC_OFF,
            SUB_BLK,
            HEAD_DIM,
            K_BITS,
            True,
            IS_S4D=IS_S4D_K,
        )
        _fused_store_side(
            v_rot_ptr,
            stride_vn,
            stride_vh,
            tok_start,
            pid_h,
            sub_base,
            v_mu_f16,
            cb_v_ptr,
            thr_v_ptr,
            V_OFF,
            VSC_OFF,
            SUB_BLK,
            HEAD_DIM,
            V_BITS,
            V_USE_PROJ_EXACT,
            IS_S4D=IS_S4D_V,
        )
        if V_USE_COHERENCE:
            _apply_online_v_coherence_subblock(
                v_rot_ptr,
                tok_start,
                stride_vn,
                stride_vh,
                pid_h,
                sub_base,
                v_mu_f16,
                cb_v_unpack_ptr,
                V_OFF,
                VSC_OFF,
                SUB_BLK,
                HEAD_DIM,
                V_BITS,
                IS_S4D_V,
            )

    @triton.jit
    def _quant_pack_1d_anchor(
        x_ptr,
        row_off,
        mu_ptr,
        anc_ok,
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
        """Fused anchor-DC residual + gate decision + quantize + bit-pack for 1 token."""
        PACK2: tl.constexpr = HEAD_DIM // 4
        if BITS == 2 and IS_S4D:
            op = tl.arange(0, PACK2)
            am = (op < PACK2) & anc_ok
            x0 = tl.load(x_ptr + row_off + op * 4 + 0).to(tl.float32)
            x1 = tl.load(x_ptr + row_off + op * 4 + 1).to(tl.float32)
            x2 = tl.load(x_ptr + row_off + op * 4 + 2).to(tl.float32)
            x3 = tl.load(x_ptr + row_off + op * 4 + 3).to(tl.float32)
            m0 = tl.load(mu_ptr + op * 4 + 0, mask=am, other=0.0).to(tl.float32)
            m1 = tl.load(mu_ptr + op * 4 + 1, mask=am, other=0.0).to(tl.float32)
            m2 = tl.load(mu_ptr + op * 4 + 2, mask=am, other=0.0).to(tl.float32)
            m3 = tl.load(mu_ptr + op * 4 + 3, mask=am, other=0.0).to(tl.float32)
            d0, d1, d2, d3 = x0 - m0, x1 - m1, x2 - m2, x3 - m3
            x_sq = tl.sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3, axis=0)
            d_sq = tl.sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3, axis=0)
            g = d_sq < x_sq
            u0 = tl.where(g, d0, x0)
            u1 = tl.where(g, d1, x1)
            u2 = tl.where(g, d2, x2)
            u3 = tl.where(g, d3, x3)
            u_sq = tl.where(g, d_sq, x_sq)
            inv_rms = 1.0 / tl.sqrt(u_sq / HEAD_DIM + 1e-12)
            packed_b, qv0, qv1, qv2, qv3 = _s4d_quant_4(
                u0, u1, u2, u3, inv_rms, cb_ptr
            )
            tl.store(sub_base + CODES_OFF + off_t * PACK2 + op, packed_b)
            num = tl.sum(u0 * qv0 + u1 * qv1 + u2 * qv2 + u3 * qv3, axis=0)
            sc = (
                tl.where(num > 1e-12, u_sq / (num + 1e-12), 0.0)
                if USE_PROJ_EXACT
                else num
                / (
                    tl.sum(qv0 * qv0 + qv1 * qv1 + qv2 * qv2 + qv3 * qv3, axis=0)
                    + 1e-12
                )
            )
            tl.store(
                (sub_base + SC_OFF + off_t * 2).to(tl.pointer_type(tl.int16)),
                _pack_sc_gate_i16(sc, g.to(tl.uint8)),
            )
        elif BITS == 3:
            N_GRP8: tl.constexpr = HEAD_DIM // 8
            PACK3: tl.constexpr = (HEAD_DIM * 3) // 8
            op = tl.arange(0, N_GRP8)
            am = (op < N_GRP8) & anc_ok
            x0 = tl.load(x_ptr + row_off + op * 8 + 0).to(tl.float32)
            x1 = tl.load(x_ptr + row_off + op * 8 + 1).to(tl.float32)
            x2 = tl.load(x_ptr + row_off + op * 8 + 2).to(tl.float32)
            x3 = tl.load(x_ptr + row_off + op * 8 + 3).to(tl.float32)
            x4 = tl.load(x_ptr + row_off + op * 8 + 4).to(tl.float32)
            x5 = tl.load(x_ptr + row_off + op * 8 + 5).to(tl.float32)
            x6 = tl.load(x_ptr + row_off + op * 8 + 6).to(tl.float32)
            x7 = tl.load(x_ptr + row_off + op * 8 + 7).to(tl.float32)
            m0 = tl.load(mu_ptr + op * 8 + 0, mask=am, other=0.0).to(tl.float32)
            m1 = tl.load(mu_ptr + op * 8 + 1, mask=am, other=0.0).to(tl.float32)
            m2 = tl.load(mu_ptr + op * 8 + 2, mask=am, other=0.0).to(tl.float32)
            m3 = tl.load(mu_ptr + op * 8 + 3, mask=am, other=0.0).to(tl.float32)
            m4 = tl.load(mu_ptr + op * 8 + 4, mask=am, other=0.0).to(tl.float32)
            m5 = tl.load(mu_ptr + op * 8 + 5, mask=am, other=0.0).to(tl.float32)
            m6 = tl.load(mu_ptr + op * 8 + 6, mask=am, other=0.0).to(tl.float32)
            m7 = tl.load(mu_ptr + op * 8 + 7, mask=am, other=0.0).to(tl.float32)
            d0, d1, d2, d3 = x0 - m0, x1 - m1, x2 - m2, x3 - m3
            d4, d5, d6, d7 = x4 - m4, x5 - m5, x6 - m6, x7 - m7
            x_sq = tl.sum(
                x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3
                + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7,
                axis=0,
            )
            d_sq = tl.sum(
                d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
                + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7,
                axis=0,
            )
            g = d_sq < x_sq
            u0, u1 = tl.where(g, d0, x0), tl.where(g, d1, x1)
            u2, u3 = tl.where(g, d2, x2), tl.where(g, d3, x3)
            u4, u5 = tl.where(g, d4, x4), tl.where(g, d5, x5)
            u6, u7 = tl.where(g, d6, x6), tl.where(g, d7, x7)
            u_sq = tl.where(g, d_sq, x_sq)
            inv_rms = 1.0 / tl.sqrt(u_sq / HEAD_DIM + 1e-12)
            q0 = _bsearch_3b(u0 * inv_rms, thr_ptr).to(tl.uint32)
            q1 = _bsearch_3b(u1 * inv_rms, thr_ptr).to(tl.uint32)
            q2 = _bsearch_3b(u2 * inv_rms, thr_ptr).to(tl.uint32)
            q3 = _bsearch_3b(u3 * inv_rms, thr_ptr).to(tl.uint32)
            q4 = _bsearch_3b(u4 * inv_rms, thr_ptr).to(tl.uint32)
            q5 = _bsearch_3b(u5 * inv_rms, thr_ptr).to(tl.uint32)
            q6 = _bsearch_3b(u6 * inv_rms, thr_ptr).to(tl.uint32)
            q7 = _bsearch_3b(u7 * inv_rms, thr_ptr).to(tl.uint32)
            qv0, qv1 = tl.load(cb_ptr + q0), tl.load(cb_ptr + q1)
            qv2, qv3 = tl.load(cb_ptr + q2), tl.load(cb_ptr + q3)
            qv4, qv5 = tl.load(cb_ptr + q4), tl.load(cb_ptr + q5)
            qv6, qv7 = tl.load(cb_ptr + q6), tl.load(cb_ptr + q7)
            b0 = (q0 | (q1 << 3) | ((q2 & 3) << 6)).to(tl.uint8)
            b1 = ((q2 >> 2) | (q3 << 1) | (q4 << 4) | ((q5 & 1) << 7)).to(tl.uint8)
            b2 = ((q5 >> 1) | (q6 << 2) | (q7 << 5)).to(tl.uint8)
            dst3 = sub_base + CODES_OFF + off_t * PACK3
            tl.store(dst3 + op * 3 + 0, b0)
            tl.store(dst3 + op * 3 + 1, b1)
            tl.store(dst3 + op * 3 + 2, b2)
            num = tl.sum(
                u0 * qv0 + u1 * qv1 + u2 * qv2 + u3 * qv3
                + u4 * qv4 + u5 * qv5 + u6 * qv6 + u7 * qv7,
                axis=0,
            )
            sc = (
                tl.where(num > 1e-12, u_sq / (num + 1e-12), 0.0)
                if USE_PROJ_EXACT
                else num
                / (
                    tl.sum(
                        qv0 * qv0 + qv1 * qv1 + qv2 * qv2 + qv3 * qv3
                        + qv4 * qv4 + qv5 * qv5 + qv6 * qv6 + qv7 * qv7,
                        axis=0,
                    )
                    + 1e-12
                )
            )
            tl.store(
                (sub_base + SC_OFF + off_t * 2).to(tl.pointer_type(tl.int16)),
                _pack_sc_gate_i16(sc, g.to(tl.uint8)),
            )
        else:
            offs_d = tl.arange(0, HEAD_DIM)
            am = (offs_d < HEAD_DIM) & anc_ok
            x = tl.load(x_ptr + row_off + offs_d).to(tl.float32)
            mu = tl.load(mu_ptr + offs_d, mask=am, other=0.0).to(tl.float32)
            d = x - mu
            x_sq = tl.sum(x * x, axis=0)
            d_sq = tl.sum(d * d, axis=0)
            g = d_sq < x_sq
            u = tl.where(g, d, x)
            u_sq = tl.where(g, d_sq, x_sq)
            inv_rms = 1.0 / tl.sqrt(u_sq / HEAD_DIM + 1e-12)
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
                q, qv = _q2b_elem(u, inv_rms, t0, t1, t2, c0, c1, c2, c3)
                tl.store(
                    sub_base + CODES_OFF + off_t * PACK2 + tl.arange(0, PACK2),
                    _pack_u8_1d(q, PACK2, 2),
                )
            elif BITS == 4:
                q = _bsearch_4b(u * inv_rms, thr_ptr).to(tl.uint32)
                qv = tl.load(cb_ptr + q)
                PACK4: tl.constexpr = HEAD_DIM // 2
                tl.store(
                    sub_base + CODES_OFF + off_t * PACK4 + tl.arange(0, PACK4),
                    _pack_u8_1d(q, PACK4, 4),
                )
            else:
                s = (u < 0.0).to(tl.uint32)
                m = _bsearch_4b(tl.abs(u) * inv_rms, thr_ptr).to(tl.uint32)
                qv_abs = tl.load(cb_ptr + m)
                qv = tl.where(s != 0, -qv_abs, qv_abs)
                HALF_D: tl.constexpr = HEAD_DIM // 2
                N_GRP: tl.constexpr = HEAD_DIM // 8
                PACK5: tl.constexpr = (HEAD_DIM * 5) // 8
                dst = sub_base + CODES_OFF + off_t * PACK5
                tl.store(dst + tl.arange(0, HALF_D), _pack_u8_1d(m, HALF_D, 4))
                tl.store(dst + HALF_D + tl.arange(0, N_GRP), _pack_u8_1d(s, N_GRP, 1))
            num = tl.sum(u * qv, axis=0)
            sc = (
                tl.where(num > 1e-12, u_sq / (num + 1e-12), 0.0)
                if USE_PROJ_EXACT
                else num / (tl.sum(qv * qv, axis=0) + 1e-12)
            )
            tl.store(
                (sub_base + SC_OFF + off_t * 2).to(tl.pointer_type(tl.int16)),
                _pack_sc_gate_i16(sc, g.to(tl.uint8)),
            )

    @triton.jit
    def _manifold_anchor_store_planar_kernel(
        k_rot_ptr,
        v_rot_ptr,
        kv_sub_ptr,
        slot_mapping_ptr,
        block_table_ptr,
        seq_lens_ptr,
        phys_ancs_ptr,
        anchor_dc_ptr,
        cb_k_ptr,
        thr_k_ptr,
        cb_v_ptr,
        thr_v_ptr,
        num_kv_blks,
        num_adc_blks,
        max_bt_cols,
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        stride_cb,
        stride_cs,
        stride_ch,
        stride_btb,
        stride_adb,
        stride_adh,
        stride_ads,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        V_USE_PROJ_EXACT: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        Q_LEN: tl.constexpr = 1,
        ANCHOR_MACRO_MASK: tl.constexpr = 3,
        USE_PHYS_ANCS: tl.constexpr = False,
    ):
        """Single-launch pure-GPU P=16 Anchor-Page decode / verify store kernel.

        Zero intermediate HBM allocations, zero host syncs, 100% CUDA-graph safe.
        """
        K_PACK: tl.constexpr = (HEAD_DIM * K_BITS) // 8
        V_PACK: tl.constexpr = (HEAD_DIM * V_BITS) // 8
        V_OFF: tl.constexpr = BLOCK_SIZE * K_PACK
        KSC_OFF: tl.constexpr = V_OFF + BLOCK_SIZE * V_PACK
        VSC_OFF: tl.constexpr = KSC_OFF + BLOCK_SIZE * 2
        pid_n, pid_h = tl.program_id(0), tl.program_id(1)
        slot = tl.load(slot_mapping_ptr + pid_n).to(tl.int64)
        if (slot < 0) or (slot >= num_kv_blks * BLOCK_SIZE):
            return
        phys_blk = slot // BLOCK_SIZE
        off_t = slot - phys_blk * BLOCK_SIZE
        if USE_PHYS_ANCS:
            phys_anc = tl.load(phys_ancs_ptr + pid_n).to(tl.int64)
        else:
            req_idx = pid_n // Q_LEN
            q_idx = pid_n - req_idx * Q_LEN
            seq_len = tl.load(seq_lens_ptr + req_idx).to(tl.int64)
            pos = tl.maximum(0, seq_len - Q_LEN + q_idx)
            anc_lp = tl.minimum(
                (pos // BLOCK_SIZE) & (~ANCHOR_MACRO_MASK), max_bt_cols - 1
            )
            phys_anc = tl.load(
                block_table_ptr + req_idx * stride_btb + anc_lp
            ).to(tl.int64)
        anc_ok = (phys_anc >= 0) & (phys_anc < num_adc_blks)
        phys_anc_safe = tl.where(anc_ok, phys_anc, 0)
        adc_base = anchor_dc_ptr + phys_anc_safe * stride_adb + pid_h * stride_adh
        sub_base = kv_sub_ptr + phys_blk * stride_cb + pid_h * stride_ch
        _quant_pack_1d_anchor(
            k_rot_ptr,
            pid_n * stride_kn + pid_h * stride_kh,
            adc_base,
            anc_ok,
            sub_base,
            off_t,
            cb_k_ptr,
            thr_k_ptr,
            0,
            KSC_OFF,
            HEAD_DIM,
            K_BITS,
            True,
            IS_S4D=IS_S4D_K,
        )
        _quant_pack_1d_anchor(
            v_rot_ptr,
            pid_n * stride_vn + pid_h * stride_vh,
            adc_base + stride_ads,
            anc_ok,
            sub_base,
            off_t,
            cb_v_ptr,
            thr_v_ptr,
            V_OFF,
            VSC_OFF,
            HEAD_DIM,
            V_BITS,
            V_USE_PROJ_EXACT,
            IS_S4D=IS_S4D_V,
        )

    @triton.jit
    def _manifold_store_planar_kernel(
        k_rot_ptr,
        v_rot_ptr,
        k_gate_ptr,
        v_gate_ptr,
        kv_sub_ptr,
        slot_mapping_ptr,
        cb_k_ptr,
        thr_k_ptr,
        cb_v_ptr,
        thr_v_ptr,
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
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        V_USE_PROJ_EXACT: tl.constexpr,
        HAS_GATES: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
    ):
        K_PACK: tl.constexpr = (HEAD_DIM * K_BITS) // 8
        V_PACK: tl.constexpr = (HEAD_DIM * V_BITS) // 8
        V_OFF: tl.constexpr = SUB_BLK * K_PACK
        KSC_OFF: tl.constexpr = V_OFF + SUB_BLK * V_PACK
        VSC_OFF: tl.constexpr = KSC_OFF + SUB_BLK * 2
        KMU_OFF: tl.constexpr = VSC_OFF + SUB_BLK * 2
        VMU_OFF: tl.constexpr = KMU_OFF + HEAD_DIM * 2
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
        if (not HAS_GATES) and (off_t == 0):
            offs_d = tl.arange(0, HEAD_DIM)
            z = tl.zeros((HEAD_DIM,), dtype=tl.float16)
            tl.store((sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d, z)
            tl.store((sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d, z)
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
            cb_k_ptr,
            thr_k_ptr,
            0,
            KSC_OFF,
            HEAD_DIM,
            K_BITS,
            True,
            IS_S4D=IS_S4D_K,
        )
        _quant_pack_1d(
            v_rot_ptr,
            pid_n * stride_vn + pid_h * stride_vh,
            gv,
            sub_base,
            off_t,
            cb_v_ptr,
            thr_v_ptr,
            V_OFF,
            VSC_OFF,
            HEAD_DIM,
            V_BITS,
            V_USE_PROJ_EXACT,
            IS_S4D=IS_S4D_V,
        )

    @triton.jit
    def _unpack_side_to_bf16(
        sub_base,
        cb_ptr,
        out_ptr,
        mu_ptr,
        mu_valid,
        pos0,
        start_pos,
        end_pos,
        pid_h,
        stride_ot,
        stride_oh,
        CODES_OFF: tl.constexpr,
        SC_OFF: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        IS_S4D: tl.constexpr = False,
    ):
        offs_d = tl.arange(0, HEAD_DIM)
        mu = tl.load(
            mu_ptr.to(tl.pointer_type(tl.float16)) + offs_d,
            mask=mu_valid,
            other=0.0,
        ).to(tl.float32)
        TILE_T: tl.constexpr = (
            16
            if (HEAD_DIM >= 512 and SUB_BLK >= 16)
            else (32 if (HEAD_DIM >= 256 and SUB_BLK >= 32) else SUB_BLK)
        )
        for tb in tl.static_range(0, SUB_BLK, TILE_T):
            offs_t = tl.arange(0, TILE_T)
            sub_t = tb + offs_t
            pos = pos0 + sub_t
            valid = (pos >= start_pos) & (pos < end_pos)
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
            out = vals * sc[:, None] + tl.where(gate[:, None] > 0.0, mu[None, :], 0.0)
            out_pos = pos - start_pos
            tl.store(
                out_ptr
                + out_pos[:, None] * stride_ot
                + pid_h * stride_oh
                + offs_d[None, :],
                out.to(out_ptr.dtype.element_ty),
                mask=valid[:, None],
            )

    @triton.jit
    def _manifold_unpack_paged_planar_kernel(
        kv_sub_ptr,
        block_table_ptr,
        cb_k_ptr,
        cb_v_ptr,
        anchor_dc_ptr,
        k_out_ptr,
        v_out_ptr,
        start_pos,
        end_pos,
        first_sub,
        num_kv_blks,
        stride_cb,
        stride_cs,
        stride_ch,
        stride_adb,
        stride_adh,
        stride_ads,
        stride_ot,
        stride_oh,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        HAS_ANCHOR_DC: tl.constexpr = False,
        ANCHOR_MACRO_MASK: tl.constexpr = 3,
    ):
        K_PACK: tl.constexpr = (HEAD_DIM * K_BITS) // 8
        V_PACK: tl.constexpr = (HEAD_DIM * V_BITS) // 8
        V_OFF: tl.constexpr = SUB_BLK * K_PACK
        KSC_OFF: tl.constexpr = V_OFF + SUB_BLK * V_PACK
        VSC_OFF: tl.constexpr = KSC_OFF + SUB_BLK * 2
        KMU_OFF: tl.constexpr = VSC_OFF + SUB_BLK * 2
        VMU_OFF: tl.constexpr = KMU_OFF + HEAD_DIM * 2
        pid_sub, pid_h = tl.program_id(0), tl.program_id(1)
        pos0 = (first_sub + pid_sub) * SUB_BLK
        blk_idx = pos0 // BLOCK_SIZE
        sub_in_blk = (pos0 - blk_idx * BLOCK_SIZE) // SUB_BLK
        phys_blk = tl.load(block_table_ptr + blk_idx).to(tl.int64)
        if phys_blk < 0 or phys_blk >= num_kv_blks:
            return
        sub_base = (
            kv_sub_ptr
            + phys_blk * stride_cb
            + sub_in_blk * stride_cs
            + pid_h * stride_ch
        )
        if HAS_ANCHOR_DC:
            anc_blk_idx = blk_idx & (~ANCHOR_MACRO_MASK)
            phys_anc = tl.load(block_table_ptr + anc_blk_idx).to(tl.int64)
            mu_valid = (phys_anc >= 0) & (phys_anc < num_kv_blks)
            phys_anc_safe = tl.where(mu_valid, phys_anc, 0)
            k_mu_ptr = (
                anchor_dc_ptr + phys_anc_safe * stride_adb + pid_h * stride_adh
            )
            v_mu_ptr = k_mu_ptr + stride_ads
        else:
            mu_valid = True
            k_mu_ptr = sub_base + KMU_OFF
            v_mu_ptr = sub_base + VMU_OFF
        _unpack_side_to_bf16(
            sub_base,
            cb_k_ptr,
            k_out_ptr,
            k_mu_ptr,
            mu_valid,
            pos0,
            start_pos,
            end_pos,
            pid_h,
            stride_ot,
            stride_oh,
            0,
            KSC_OFF,
            SUB_BLK,
            HEAD_DIM,
            K_BITS,
            IS_S4D=IS_S4D_K,
        )
        _unpack_side_to_bf16(
            sub_base,
            cb_v_ptr,
            v_out_ptr,
            v_mu_ptr,
            mu_valid,
            pos0,
            start_pos,
            end_pos,
            pid_h,
            stride_ot,
            stride_oh,
            V_OFF,
            VSC_OFF,
            SUB_BLK,
            HEAD_DIM,
            V_BITS,
            IS_S4D=IS_S4D_V,
        )

    @triton.jit
    def _online_softmax_merge_kernel(
        out_acc_ptr,
        lse_acc_ptr,
        o_j_ptr,
        lse_j_ptr,
        stride_oa_q,
        stride_oa_h,
        stride_la_q,
        stride_la_h,
        stride_oj_q,
        stride_oj_h,
        stride_lj_q,
        stride_lj_h,
        q_len,
        HEAD_DIM: tl.constexpr,
        Q_BLK: tl.constexpr,
        IS_FIRST: tl.constexpr,
    ):
        """Fused in-place online-softmax LSE merge across bounded FlashAttention slabs."""
        pid_q = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_q = pid_q * Q_BLK + tl.arange(0, Q_BLK)
        q_mask = offs_q < q_len
        offs_d = tl.arange(0, HEAD_DIM)
        oj_ptrs = (
            o_j_ptr
            + offs_q[:, None] * stride_oj_q
            + pid_h * stride_oj_h
            + offs_d[None, :]
        )
        oa_ptrs = (
            out_acc_ptr
            + offs_q[:, None] * stride_oa_q
            + pid_h * stride_oa_h
            + offs_d[None, :]
        )
        lj_ptrs = lse_j_ptr + offs_q * stride_lj_q + pid_h * stride_lj_h
        la_ptrs = lse_acc_ptr + offs_q * stride_la_q + pid_h * stride_la_h

        oj = tl.load(oj_ptrs, mask=q_mask[:, None], other=0.0).to(tl.float32)
        lj = tl.load(lj_ptrs, mask=q_mask, other=-float("inf")).to(tl.float32)
        if IS_FIRST:
            tl.store(oa_ptrs, oj, mask=q_mask[:, None])
            tl.store(la_ptrs, lj, mask=q_mask)
            return

        oa = tl.load(oa_ptrs, mask=q_mask[:, None], other=0.0).to(tl.float32)
        la = tl.load(la_ptrs, mask=q_mask, other=-float("inf")).to(tl.float32)
        m_new = tl.maximum(la, lj)
        fin = m_new > -1e30
        w_old = tl.where(fin, tl.exp(la - m_new), 0.0)
        w_new = tl.where(fin, tl.exp(lj - m_new), 0.0)
        denom = w_old + w_new
        inv_d = 1.0 / tl.maximum(denom, 1e-12)
        o_merged = (oa * w_old[:, None] + oj * w_new[:, None]) * inv_d[:, None]
        l_merged = tl.where(fin, m_new + tl.log(tl.maximum(denom, 1e-38)), m_new)
        tl.store(oa_ptrs, o_merged, mask=q_mask[:, None])
        tl.store(la_ptrs, l_merged, mask=q_mask)

    @triton.jit
    def _manifold_tail_write_verify_kernel(
        k_rot_ptr,
        v_rot_ptr,
        block_table_ptr,
        seq_lens_ptr,
        blk_to_sink_ptr,
        sink_k_ptr,
        sink_v_ptr,
        kv_bf16_ptr,
        tail_blk_table_ptr,
        b2s_len,
        n_tail_blks,
        stride_kb,
        stride_kq,
        stride_kh,
        stride_vb,
        stride_vq,
        stride_vh,
        stride_btb,
        stride_sks,
        stride_skt,
        stride_skh,
        stride_ts,
        stride_tt,
        stride_th,
        Q_LEN: tl.constexpr,
        TAIL_SUB_BLK_C: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
        TOKS_PER_BLK: tl.constexpr,
        STRIDE_TBT: tl.constexpr,
        HK_CONST: tl.constexpr,
    ):
        """Stage-1 graph-safe batched `(B, q_len)` verify write to 2-page commit tail ring.

        Writes candidate tokens `[past_len .. seq_len)` into tail ring slots
        `[(past_len % P) .. (past_len % P) + q_len)` WITHOUT flushing any uncommitted page.
        """
        pid_bq, pid_h = tl.program_id(0), tl.program_id(1)
        pid_b = pid_bq // Q_LEN
        q_i = pid_bq - pid_b * Q_LEN
        seq_len = tl.load(seq_lens_ptr + pid_b)
        past_len = seq_len - Q_LEN
        if seq_len <= 0 or past_len < 0:
            return
        pos = past_len + q_i
        tail_start = (past_len // TAIL_SUB_BLK_C) * TAIL_SUB_BLK_C
        slot_in_ring = pos - tail_start
        if slot_in_ring < 0 or slot_in_ring >= (2 * TAIL_SUB_BLK_C):
            return
        offs_d = tl.arange(0, HEAD_DIM)
        kv = tl.load(
            k_rot_ptr + pid_b * stride_kb + q_i * stride_kq + pid_h * stride_kh + offs_d
        ).to(kv_bf16_ptr.dtype.element_ty)
        vv = tl.load(
            v_rot_ptr + pid_b * stride_vb + q_i * stride_vq + pid_h * stride_vh + offs_d
        ).to(kv_bf16_ptr.dtype.element_ty)
        if HAS_EXACT_SINKS and pos < 4:
            blk0 = tl.load(block_table_ptr + pid_b * stride_btb).to(tl.int64)
            valid_b0 = (blk0 >= 0) & (blk0 < b2s_len)
            s_slot = tl.load(blk_to_sink_ptr + blk0, mask=valid_b0, other=-1)
            if s_slot >= 0:
                sk_off = s_slot * stride_sks + pos * stride_skt + pid_h * stride_skh
                tl.store(sink_k_ptr + sk_off + offs_d, kv.to(sink_k_ptr.dtype.element_ty))
                tl.store(sink_v_ptr + sk_off + offs_d, vv.to(sink_v_ptr.dtype.element_ty))
        tb_i = slot_in_ring // TOKS_PER_BLK
        if tb_i >= STRIDE_TBT:
            return
        tb_off = slot_in_ring - tb_i * TOKS_PER_BLK
        t_phys = tl.load(tail_blk_table_ptr + pid_b * STRIDE_TBT + tb_i).to(tl.int64)
        if (t_phys <= 0) or (t_phys >= n_tail_blks):
            return
        kt_a = kv_bf16_ptr + t_phys * stride_ts + tb_off * stride_tt + pid_h * stride_th
        tl.store(kt_a + offs_d, kv)
        tl.store(kt_a + HK_CONST * HEAD_DIM + offs_d, vv)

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
        cb_k_ptr,
        thr_k_ptr,
        cb_v_ptr,
        thr_v_ptr,
        b2s_len,
        n_tail_blks,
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
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        V_USE_PROJ_EXACT: tl.constexpr,
        DO_APPEND: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
        TOKS_PER_BLK: tl.constexpr,
        STRIDE_TBT: tl.constexpr,
        HK_CONST: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        TAIL_SUB_BLK_C: tl.constexpr = 64,
    ):
        """Fused single-launch BlockPool tail append + conditional sub-block DC flush."""
        pid_b, pid_h = tl.program_id(0), tl.program_id(1)
        seq_len = tl.load(seq_lens_ptr + pid_b)
        if seq_len <= 0:
            return
        SUB_MASK: tl.constexpr = TAIL_SUB_BLK_C - 1
        offs_d = tl.arange(0, HEAD_DIM)
        kv = tl.zeros((HEAD_DIM,), dtype=kv_bf16_ptr.dtype.element_ty)
        vv = tl.zeros((HEAD_DIM,), dtype=kv_bf16_ptr.dtype.element_ty)
        if DO_APPEND:
            pos = seq_len - 1
            off = pos & SUB_MASK
            kv = tl.load(k_rot_ptr + pid_b * stride_kb + pid_h * stride_kh + offs_d).to(
                kv_bf16_ptr.dtype.element_ty
            )
            vv = tl.load(v_rot_ptr + pid_b * stride_vb + pid_h * stride_vh + offs_d).to(
                kv_bf16_ptr.dtype.element_ty
            )
            if HAS_EXACT_SINKS and pos < 4:
                blk0 = tl.load(block_table_ptr + pid_b * stride_btb).to(tl.int64)
                valid_b0 = (blk0 >= 0) & (blk0 < b2s_len)
                s_slot = tl.load(blk_to_sink_ptr + blk0, mask=valid_b0, other=-1)
                if s_slot >= 0:
                    sk_off = s_slot * stride_sks + pos * stride_skt + pid_h * stride_skh
                    tl.store(
                        sink_k_ptr + sk_off + offs_d,
                        kv.to(sink_k_ptr.dtype.element_ty),
                    )
                    tl.store(
                        sink_v_ptr + sk_off + offs_d,
                        vv.to(sink_v_ptr.dtype.element_ty),
                    )
            tb_i0 = off // TOKS_PER_BLK
            if tb_i0 >= STRIDE_TBT:
                return
            tb_off0 = off - tb_i0 * TOKS_PER_BLK
            t_phys0 = tl.load(tail_blk_table_ptr + pid_b * STRIDE_TBT + tb_i0).to(
                tl.int64
            )
            if (t_phys0 <= 0) or (t_phys0 >= n_tail_blks):
                return
            kt_a = (
                kv_bf16_ptr
                + t_phys0 * stride_ts
                + tb_off0 * stride_tt
                + pid_h * stride_th
            )
            tl.store(kt_a + offs_d, kv)
            tl.store(kt_a + HK_CONST * HEAD_DIM + offs_d, vv)
            if (seq_len & SUB_MASK) != 0:
                return
        else:
            if (seq_len & SUB_MASK) != 0:
                return
            t0 = tl.load(tail_blk_table_ptr + pid_b * STRIDE_TBT).to(tl.int64)
            if (t0 <= 0) or (t0 >= n_tail_blks):
                return

        K_PACK: tl.constexpr = (HEAD_DIM * K_BITS) // 8
        V_PACK: tl.constexpr = (HEAD_DIM * V_BITS) // 8
        V_OFF: tl.constexpr = TAIL_SUB_BLK_C * K_PACK
        KSC_OFF: tl.constexpr = V_OFF + TAIL_SUB_BLK_C * V_PACK
        VSC_OFF: tl.constexpr = KSC_OFF + TAIL_SUB_BLK_C * 2
        KMU_OFF: tl.constexpr = VSC_OFF + TAIL_SUB_BLK_C * 2
        VMU_OFF: tl.constexpr = KMU_OFF + HEAD_DIM * 2
        pos_last = seq_len - 1
        sub_idx = pos_last // TAIL_SUB_BLK_C
        blk_idx = pos_last // BLOCK_SIZE
        sub_in_blk = (pos_last - blk_idx * BLOCK_SIZE) // TAIL_SUB_BLK_C
        phys_blk = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx).to(tl.int64)
        if phys_blk < 0:
            return
        sub_base = (
            kv_sub_ptr
            + phys_blk * stride_cb
            + sub_in_blk * stride_cs
            + pid_h * stride_ch
        )
        is_sub0 = sub_idx == 0
        SUB0_CNT: tl.constexpr = TAIL_SUB_BLK_C - 4
        inv_cnt = tl.where(is_sub0, 1.0 / SUB0_CNT, 1.0 / TAIL_SUB_BLK_C)
        TILE_T: tl.constexpr = (
            4 if HEAD_DIM >= 512 else (8 if HEAD_DIM >= 256 else 16)
        )
        k_sum = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        v_sum = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        for tb in range(0, TAIL_SUB_BLK_C, TILE_T):
            offs_t = tb + tl.arange(0, TILE_T)
            m_use = (not is_sub0) | (offs_t >= 4)
            tb_i = offs_t // TOKS_PER_BLK
            tb_off = offs_t - tb_i * TOKS_PER_BLK
            tb_in_range = tb_i < STRIDE_TBT
            t_phys = tl.load(
                tail_blk_table_ptr + pid_b * STRIDE_TBT + tb_i,
                mask=tb_in_range,
                other=0,
            ).to(tl.int64)
            t_ok = tb_in_range & (t_phys > 0) & (t_phys < n_tail_blks)
            t_phys_safe = tl.where(t_ok, t_phys, 0)
            load_m = (
                (m_use & t_ok & (offs_t < (TAIL_SUB_BLK_C - 1)))
                if DO_APPEND
                else (m_use & t_ok)
            )
            kt = (
                kv_bf16_ptr
                + t_phys_safe[:, None] * stride_ts
                + tb_off[:, None] * stride_tt
                + pid_h * stride_th
            )
            k_sum += tl.sum(
                tl.load(kt + offs_d[None, :], mask=load_m[:, None], other=0.0).to(
                    tl.float32
                ),
                axis=0,
            )
            v_sum += tl.sum(
                tl.load(
                    kt + HK_CONST * HEAD_DIM + offs_d[None, :],
                    mask=load_m[:, None],
                    other=0.0,
                ).to(tl.float32),
                axis=0,
            )
        if DO_APPEND:
            k_sum += kv.to(tl.float32)
            v_sum += vv.to(tl.float32)
        km_f32 = k_sum * inv_cnt
        vm_f32 = v_sum * inv_cnt
        k_mu_f16 = tl.where(
            km_f32 == km_f32, tl.maximum(tl.minimum(km_f32, 65504.0), -65504.0), 0.0
        ).to(tl.float16)
        v_mu_f16 = tl.where(
            vm_f32 == vm_f32, tl.maximum(tl.minimum(vm_f32, 65504.0), -65504.0), 0.0
        ).to(tl.float16)
        kmu_ptr = (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16))
        vmu_ptr = (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16))
        tl.store(kmu_ptr + offs_d, k_mu_f16)
        tl.store(vmu_ptr + offs_d, v_mu_f16)
        for tb in range(0, TAIL_SUB_BLK_C, TILE_T):
            offs_t = tb + tl.arange(0, TILE_T)
            _quant_pack_2d(
                kv_bf16_ptr,
                offs_t,
                0,
                pid_h,
                0,
                k_mu_f16,
                sub_base,
                offs_t,
                cb_k_ptr,
                thr_k_ptr,
                0,
                KSC_OFF,
                TILE_T,
                HEAD_DIM,
                K_BITS,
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
                IS_S4D=IS_S4D_K,
                N_TAIL_BLKS=n_tail_blks,
                HAS_LAST_TOK=DO_APPEND,
                last_tok=kv,
                LAST_TOK_POS=TAIL_SUB_BLK_C - 1,
            )
            _quant_pack_2d(
                kv_bf16_ptr,
                offs_t,
                0,
                pid_h,
                0,
                v_mu_f16,
                sub_base,
                offs_t,
                cb_v_ptr,
                thr_v_ptr,
                V_OFF,
                VSC_OFF,
                TILE_T,
                HEAD_DIM,
                V_BITS,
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
                IS_S4D=IS_S4D_V,
                N_TAIL_BLKS=n_tail_blks,
                HAS_LAST_TOK=DO_APPEND,
                last_tok=vv,
                LAST_TOK_POS=TAIL_SUB_BLK_C - 1,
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
        n_tail_blks,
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
        t_ok = (t_phys > 0) & (t_phys < n_tail_blks)
        valid_t = valid_t & t_ok
        t_phys_safe = tl.where(t_ok, t_phys, 0)
        tk_b = (
            kv_bf16_ptr
            + t_phys_safe[:, None] * stride_ts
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
        num_kv_blks,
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
        blk_ok = (phys_blk >= 0) & (phys_blk < num_kv_blks)
        valid = valid & blk_ok
        phys_blk_safe = tl.where(blk_ok, phys_blk, 0)
        sub_base = (
            kv_sub_ptr
            + phys_blk_safe * stride_cb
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
    def _unpack_4way_s4d_2b_swar_fp16(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        offs_p,
        valid,
        s4d_swar_fp16_ptr,
        HEAD_DIM: tl.constexpr,
    ):
        """16-shape (128-B L1 line) SWAR sign-XOR S4D-2b unpack -> 4 x [TILE_T, D//4] fp16."""
        PACK2: tl.constexpr = HEAD_DIM // 4
        b = tl.load(
            sub_base
            + CODES_OFF
            + (sub_off0 + offs_t[:, None]) * PACK2
            + offs_p[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.int32)
        s_idx = (b & 15) * 2
        w01 = tl.load(s4d_swar_fp16_ptr + s_idx + 0).to(tl.uint32)
        w23 = tl.load(s4d_swar_fp16_ptr + s_idx + 1).to(tl.uint32)
        s01 = ((((b >> 4) & 1).to(tl.uint32)) << 15) | (
            (((b >> 5) & 1).to(tl.uint32)) << 31
        )
        s23 = ((((b >> 6) & 1).to(tl.uint32)) << 15) | (
            (((b >> 7) & 1).to(tl.uint32)) << 31
        )
        v01 = w01 ^ s01
        v23 = w23 ^ s23
        v0 = (v01 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
        v1 = ((v01 >> 16) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
        v2 = (v23 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
        v3 = ((v23 >> 16) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
        return v0, v1, v2, v3

    @triton.jit
    def _unpack_side_fp16_tile(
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
        """Unified full-width [TILE_T, HEAD_DIM] fp16 unpack for any BITS in {2,3,4,5} / SWAR S4D."""
        if BITS == 2 and IS_S4D:
            PACK2: tl.constexpr = HEAD_DIM // 4
            op = tl.arange(0, PACK2)
            v0, v1, v2, v3 = _unpack_4way_s4d_2b_swar_fp16(
                sub_base, CODES_OFF, sub_off0, offs_t, op, valid, cb_ptr, HEAD_DIM
            )
            return tl.interleave(tl.interleave(v0, v2), tl.interleave(v1, v3))
        elif BITS == 2:
            PACK2: tl.constexpr = HEAD_DIM // 4
            op = tl.arange(0, PACK2)
            c0, c1 = tl.load(cb_ptr + 0), tl.load(cb_ptr + 1)
            c2, c3 = tl.load(cb_ptr + 2), tl.load(cb_ptr + 3)
            v0, v1, v2, v3 = _unpack_4way_2b(
                sub_base, CODES_OFF, sub_off0, offs_t, op, valid, c0, c1, c2, c3, HEAD_DIM
            )
            return tl.interleave(tl.interleave(v0, v2), tl.interleave(v1, v3))
        elif BITS == 3:
            N_GRP8: tl.constexpr = HEAD_DIM // 8
            PACK3: tl.constexpr = (HEAD_DIM * 3) // 8
            op = tl.arange(0, N_GRP8)
            tbase = sub_base + CODES_OFF + (sub_off0 + offs_t[:, None]) * PACK3
            b0 = tl.load(tbase + op[None, :] * 3 + 0, mask=valid[:, None], other=0).to(tl.int32)
            b1 = tl.load(tbase + op[None, :] * 3 + 1, mask=valid[:, None], other=0).to(tl.int32)
            b2 = tl.load(tbase + op[None, :] * 3 + 2, mask=valid[:, None], other=0).to(tl.int32)
            v0 = tl.load(cb_ptr + (b0 & 7))
            v1 = tl.load(cb_ptr + ((b0 >> 3) & 7))
            v2 = tl.load(cb_ptr + (((b0 >> 6) & 3) | ((b1 & 1) << 2)))
            v3 = tl.load(cb_ptr + ((b1 >> 1) & 7))
            v4 = tl.load(cb_ptr + ((b1 >> 4) & 7))
            v5 = tl.load(cb_ptr + (((b1 >> 7) & 1) | ((b2 & 3) << 1)))
            v6 = tl.load(cb_ptr + ((b2 >> 2) & 7))
            v7 = tl.load(cb_ptr + ((b2 >> 5) & 7))
            a0246 = tl.interleave(tl.interleave(v0, v4), tl.interleave(v2, v6))
            a1357 = tl.interleave(tl.interleave(v1, v5), tl.interleave(v3, v7))
            return tl.interleave(a0246, a1357)
        else:
            HALF_D: tl.constexpr = HEAD_DIM // 2
            op = tl.arange(0, HALF_D)
            v0, v1 = _unpack_2way(
                sub_base, CODES_OFF, sub_off0, offs_t, op, valid, cb_ptr, HEAD_DIM, BITS
            )
            return tl.interleave(v0, v1)

    @triton.jit
    def _pv_dot_side_fp16(
        pv,
        acc,
        alpha,
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        valid,
        cb_ptr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        TILE_T: tl.constexpr,
        IS_S4D: tl.constexpr = False,
    ):
        """Compute `acc * alpha[:, None] + pv @ V_tile` safely across all Triton versions.

        Triton 3.8.0 miscompiles `tl.dot((BM, 16), tl.interleave(...))` (doubling output 2x)
        when the reduction axis `TILE_T == 16` and RHS carries an interleaved MMA layout.
        For `TILE_T < 32`, run Tensor-Core `tl.dot` on the pre-interleaved slices and
        interleave the FP32 accumulators (or use FP32 IEEE dot for 3-bit), which is bit-exact
        on Triton 3.8/3.9+ and all `HEAD_DIM in {64, 128, 256, 512}`.
        """
        if TILE_T >= 32:
            v_tile = _unpack_side_fp16_tile(
                sub_base,
                CODES_OFF,
                sub_off0,
                offs_t,
                valid,
                cb_ptr,
                HEAD_DIM,
                BITS,
                IS_S4D=IS_S4D,
            )
            return tl.dot(pv, v_tile, acc * alpha[:, None], out_dtype=tl.float32)
        if BITS == 2 and IS_S4D:
            PACK2: tl.constexpr = HEAD_DIM // 4
            op = tl.arange(0, PACK2)
            v0, v1, v2, v3 = _unpack_4way_s4d_2b_swar_fp16(
                sub_base, CODES_OFF, sub_off0, offs_t, op, valid, cb_ptr, HEAD_DIM
            )
            a0 = tl.dot(pv, v0, out_dtype=tl.float32)
            a1 = tl.dot(pv, v1, out_dtype=tl.float32)
            a2 = tl.dot(pv, v2, out_dtype=tl.float32)
            a3 = tl.dot(pv, v3, out_dtype=tl.float32)
            dv = tl.interleave(tl.interleave(a0, a2), tl.interleave(a1, a3))
            return acc * alpha[:, None] + dv
        elif BITS == 2:
            PACK2: tl.constexpr = HEAD_DIM // 4
            op = tl.arange(0, PACK2)
            c0, c1 = tl.load(cb_ptr + 0), tl.load(cb_ptr + 1)
            c2, c3 = tl.load(cb_ptr + 2), tl.load(cb_ptr + 3)
            v0, v1, v2, v3 = _unpack_4way_2b(
                sub_base, CODES_OFF, sub_off0, offs_t, op, valid, c0, c1, c2, c3, HEAD_DIM
            )
            a0 = tl.dot(pv, v0, out_dtype=tl.float32)
            a1 = tl.dot(pv, v1, out_dtype=tl.float32)
            a2 = tl.dot(pv, v2, out_dtype=tl.float32)
            a3 = tl.dot(pv, v3, out_dtype=tl.float32)
            dv = tl.interleave(tl.interleave(a0, a2), tl.interleave(a1, a3))
            return acc * alpha[:, None] + dv
        elif BITS == 3:
            v_tile = _unpack_side_fp16_tile(
                sub_base,
                CODES_OFF,
                sub_off0,
                offs_t,
                valid,
                cb_ptr,
                HEAD_DIM,
                BITS,
                IS_S4D=IS_S4D,
            )
            return acc * alpha[:, None] + tl.dot(
                pv.to(tl.float32),
                v_tile.to(tl.float32),
                out_dtype=tl.float32,
                input_precision="ieee",
            )
        else:
            HALF_D: tl.constexpr = HEAD_DIM // 2
            op = tl.arange(0, HALF_D)
            v0, v1 = _unpack_2way(
                sub_base, CODES_OFF, sub_off0, offs_t, op, valid, cb_ptr, HEAD_DIM, BITS
            )
            a0 = tl.dot(pv, v0, out_dtype=tl.float32)
            a1 = tl.dot(pv, v1, out_dtype=tl.float32)
            return acc * alpha[:, None] + tl.interleave(a0, a1)

    @triton.jit
    def _unpack_3b_lut_fp8_tile(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        valid,
        cb_fp8_ptr,
        HEAD_DIM: tl.constexpr,
    ):
        """8-byte L1 FP8 LUT 3-bit unpack -> [TILE_T, HEAD_DIM] float8e4nv."""
        N_GRP8: tl.constexpr = HEAD_DIM // 8
        PACK3: tl.constexpr = (HEAD_DIM * 3) // 8
        op = tl.arange(0, N_GRP8)
        tbase = sub_base + CODES_OFF + (sub_off0 + offs_t[:, None]) * PACK3
        b0 = tl.load(tbase + op[None, :] * 3 + 0, mask=valid[:, None], other=0).to(tl.int32)
        b1 = tl.load(tbase + op[None, :] * 3 + 1, mask=valid[:, None], other=0).to(tl.int32)
        b2 = tl.load(tbase + op[None, :] * 3 + 2, mask=valid[:, None], other=0).to(tl.int32)
        v0 = tl.load(cb_fp8_ptr + (b0 & 7))
        v1 = tl.load(cb_fp8_ptr + ((b0 >> 3) & 7))
        v2 = tl.load(cb_fp8_ptr + (((b0 >> 6) & 3) | ((b1 & 1) << 2)))
        v3 = tl.load(cb_fp8_ptr + ((b1 >> 1) & 7))
        v4 = tl.load(cb_fp8_ptr + ((b1 >> 4) & 7))
        v5 = tl.load(cb_fp8_ptr + (((b1 >> 7) & 1) | ((b2 & 3) << 1)))
        v6 = tl.load(cb_fp8_ptr + ((b2 >> 2) & 7))
        v7 = tl.load(cb_fp8_ptr + ((b2 >> 5) & 7))
        a0246 = tl.interleave(tl.interleave(v0, v4), tl.interleave(v2, v6))
        a1357 = tl.interleave(tl.interleave(v1, v5), tl.interleave(v3, v7))
        return tl.interleave(a0246, a1357)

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
    def _unpack_s4d_2b_swar_fp8_tile(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        offs_d2,
        valid,
        s4d_swar_fp8_ptr,
        TILE_T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """16-shape (64-B L1 cache line) SWAR sign-XOR S4D-2b unpack -> [TILE_T, HEAD_DIM] float8e4nv."""
        PACK2: tl.constexpr = HEAD_DIM // 4
        raw = tl.load(
            sub_base
            + CODES_OFF
            + (sub_off0 + offs_t[:, None]) * PACK2
            + offs_d2[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.int32)
        shape_u32 = tl.load(s4d_swar_fp8_ptr + (raw & 15)).to(tl.uint32)
        sgn = ((raw >> 4) & 15).to(tl.uint32)
        sign_u32 = ((sgn * 0x00204081) & 0x01010101) << 7
        fp8x4 = shape_u32 ^ sign_u32
        b0 = (fp8x4 & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True)
        b1 = ((fp8x4 >> 8) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True)
        b2 = ((fp8x4 >> 16) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True)
        b3 = ((fp8x4 >> 24) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True)
        return tl.interleave(tl.interleave(b0, b2), tl.interleave(b1, b3))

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
    def _dual_band_tile_addback(
        a_m,         # [BM, 16] fp32 (already multiplied by scale)
        b_m,         # [BM, 16] fp32 (already multiplied by scale)
        omega_f64,   # [16] fp64
        pos_t,       # [TILE_T] int32/int64
        pos_offset,  # scalar int64
    ):
        TWO_PI_F64: tl.constexpr = 6.28318530717958647692
        INV_TWO_PI_F64: tl.constexpr = 0.15915494309189533577
        theta_raw = (pos_t.to(tl.int64) + pos_offset).to(tl.float64)[None, :] * omega_f64[:, None]
        cycles = tl.floor(theta_raw * INV_TWO_PI_F64)
        theta = (theta_raw - cycles * TWO_PI_F64).to(tl.float32)
        u = tl.cos(theta)
        v = tl.sin(theta)
        return tl.dot(a_m, u, out_dtype=tl.float32, input_precision="ieee") + tl.dot(
            b_m, v, out_dtype=tl.float32, input_precision="ieee"
        )

    @triton.jit
    def _dual_band_pos_addback(
        a_m,         # [BM, 16] fp32 (already multiplied by scale)
        b_m,         # [BM, 16] fp32 (already multiplied by scale)
        omega_f64,   # [16] fp64
        pos_scalar,  # scalar int
        pos_offset,  # scalar int64
    ):
        TWO_PI_F64: tl.constexpr = 6.28318530717958647692
        INV_TWO_PI_F64: tl.constexpr = 0.15915494309189533577
        theta_raw = (pos_offset + pos_scalar).to(tl.float64) * omega_f64
        cycles = tl.floor(theta_raw * INV_TWO_PI_F64)
        theta = (theta_raw - cycles * TWO_PI_F64).to(tl.float32)
        u = tl.cos(theta)
        v = tl.sin(theta)
        return tl.sum(a_m * u[None, :] + b_m * v[None, :], axis=1)

    @triton.jit
    def _manifold_paged_decode_splitk_kernel(
        q_rot_ptr,
        kv_sub_ptr,
        block_table_ptr,
        seq_lens_ptr,
        cb_k_ptr,
        cb_v_ptr,
        sink_k_ptr,
        sink_v_ptr,
        blk_to_sink_ptr,
        kv_bf16_ptr,
        tail_blk_table_ptr,
        anchor_dc_ptr,
        db_a_ptr,
        db_b_ptr,
        db_omega_ptr,
        mid_o_ptr,
        mid_lse_ptr,
        scale,
        pos_offset,
        b2s_len,
        n_tail_blks,
        num_kv_blks,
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
        stride_adb,
        stride_adh,
        stride_ads,
        stride_dbb,
        stride_dbq,
        stride_dbh,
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
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
        TILE_T: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
        HAS_EXACT_TAIL: tl.constexpr,
        TOKS_PER_BLK: tl.constexpr,
        STRIDE_TBT: tl.constexpr,
        HK_CONST: tl.constexpr,
        MAX_TBT_IDX: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        WRITE_LSE: tl.constexpr = True,
        TAIL_SUB_BLK_C: tl.constexpr = 64,
        TAIL_RING_PAGES: tl.constexpr = 1,
        HAS_ANCHOR_DC: tl.constexpr = False,
        ANCHOR_MACRO_MASK: tl.constexpr = 3,
        HAS_DUAL_BAND: tl.constexpr = False,
    ):
        K_PACK: tl.constexpr = (HEAD_DIM * K_BITS) // 8
        V_PACK: tl.constexpr = (HEAD_DIM * V_BITS) // 8
        V_OFF: tl.constexpr = SUB_BLK * K_PACK
        KSC_OFF: tl.constexpr = V_OFF + SUB_BLK * V_PACK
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
        if HAS_EXACT_TAIL and (SUB_BLK == TAIL_SUB_BLK_C):  # noqa: SIM102
            if eff_len > 0:
                if TAIL_RING_PAGES > 1 and Q_LEN > 1:
                    cur_sub = tl.maximum(0, past_len) // TAIL_SUB_BLK_C
                    t_rem = seq_len - cur_sub * TAIL_SUB_BLK_C
                    t0 = tl.load(tail_blk_table_ptr + pid_b * STRIDE_TBT).to(tl.int64)
                    if (
                        (t_rem > 0)
                        and (t_rem <= TAIL_RING_PAGES * TAIL_SUB_BLK_C)
                        and (t0 > 0)
                        and (t0 < n_tail_blks)
                    ):
                        use_tail, tail_start, tail_rem, quant_end = (
                            True,
                            cur_sub * TAIL_SUB_BLK_C,
                            t_rem,
                            cur_sub * TAIL_SUB_BLK_C,
                        )
                else:
                    cur_sub = (seq_len - 1) // TAIL_SUB_BLK_C
                    t_rem = seq_len - cur_sub * TAIL_SUB_BLK_C
                    t0 = tl.load(tail_blk_table_ptr + pid_b * STRIDE_TBT).to(tl.int64)
                    if (t_rem < TAIL_SUB_BLK_C) and (t0 > 0) and (t0 < n_tail_blks):
                        use_tail, tail_start, tail_rem, quant_end = (
                            True,
                            cur_sub * TAIL_SUB_BLK_C,
                            t_rem,
                            cur_sub * TAIL_SUB_BLK_C,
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
                valid_b0 = (blk0 >= 0) & (blk0 < b2s_len)
                sink_slot = tl.load(blk_to_sink_ptr + blk0, mask=valid_b0, other=-1)
                has_seq_sink = (sink_slot >= 0) and (start_all < 4)

        mo_base = (
            mid_o_ptr
            + pid_b * stride_mob
            + q_step[:, None] * stride_moq
            + q_heads[:, None] * stride_moh
            + pid_s * stride_mos
        )
        mv2 = m_valid[:, None]
        IS_SYM_FAST: tl.constexpr = (
            (K_BITS == V_BITS)
            and (IS_S4D_K == IS_S4D_V)
            and (K_BITS != 3)
            and (not HAS_ANCHOR_DC)
            and (not HAS_DUAL_BAND)
        )

        if IS_SYM_FAST and (K_BITS == 2):
            PACK2: tl.constexpr = HEAD_DIM // 4
            op = tl.arange(0, PACK2)
            if not IS_S4D_K:
                c0, c1 = tl.load(cb_k_ptr + 0), tl.load(cb_k_ptr + 1)
                c2, c3 = tl.load(cb_k_ptr + 2), tl.load(cb_k_ptr + 3)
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

            if HAS_EXACT_TAIL and (SUB_BLK == TAIL_SUB_BLK_C) and pid_s == 0:  # noqa: SIM102
                if use_tail:
                    for tail_off in tl.static_range(
                        0, TAIL_RING_PAGES * TAIL_SUB_BLK_C, TILE_T
                    ):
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
                                n_tail_blks,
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
                    num_kv_blks,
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
                if IS_S4D_K:
                    kv0, kv1, kv2, kv3 = _unpack_4way_s4d_2b_swar_fp16(
                        sub_base, 0, sub_off0, offs_t, op, valid, cb_k_ptr, HEAD_DIM
                    )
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
                    scale
                    * (
                        dz * k_sc[None, :]
                        + tl.where(g_k[None, :] > 0.0, q_dot_kmu[:, None], 0.0)
                    ),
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
                if IS_S4D_V:
                    vv0, vv1, vv2, vv3 = _unpack_4way_s4d_2b_swar_fp16(
                        sub_base, V_OFF, sub_off0, offs_t, op, valid, cb_v_ptr, HEAD_DIM
                    )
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
                acc0 += tl.where(pgs > 0.0, pgs * _ld32(vmu_p, op, 4, 0), 0.0)
                acc1 += tl.where(pgs > 0.0, pgs * _ld32(vmu_p, op, 4, 1), 0.0)
                acc2 += tl.where(pgs > 0.0, pgs * _ld32(vmu_p, op, 4, 2), 0.0)
                acc3 += tl.where(pgs > 0.0, pgs * _ld32(vmu_p, op, 4, 3), 0.0)

            inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
            tl.store(mo_base + op[None, :] * 4 + 0, acc0 * inv_l, mask=mv2)
            tl.store(mo_base + op[None, :] * 4 + 1, acc1 * inv_l, mask=mv2)
            tl.store(mo_base + op[None, :] * 4 + 2, acc2 * inv_l, mask=mv2)
            tl.store(mo_base + op[None, :] * 4 + 3, acc3 * inv_l, mask=mv2)
        elif IS_SYM_FAST:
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

            if HAS_EXACT_TAIL and (SUB_BLK == TAIL_SUB_BLK_C) and pid_s == 0:  # noqa: SIM102
                if use_tail:
                    for tail_off in tl.static_range(
                        0, TAIL_RING_PAGES * TAIL_SUB_BLK_C, TILE_T
                    ):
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
                                n_tail_blks,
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
                    num_kv_blks,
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
                    sub_base, 0, sub_off0, offs_t, op, valid, cb_k_ptr, HEAD_DIM, K_BITS
                )
                dz = tl.dot(q1, tl.trans(kv1), tl.dot(q0, tl.trans(kv0)))
                p, alpha, m_i, l_i = _online_softmax_step(
                    scale
                    * (
                        dz * k_sc[None, :]
                        + tl.where(g_k[None, :] > 0.0, q_dot_kmu[:, None], 0.0)
                    ),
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
                    sub_base, V_OFF, sub_off0, offs_t, op, valid, cb_v_ptr, HEAD_DIM, V_BITS
                )
                pv, a2 = (p * v_sc[None, :]).to(tl.float16), alpha[:, None]
                pgs = tl.sum(p * g_v[None, :], axis=1)[:, None]
                vmu_p = (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16))
                acc0 = tl.dot(pv, vv0, acc0 * a2) + tl.where(
                    pgs > 0.0, pgs * _ld32(vmu_p, op, 2, 0), 0.0
                )
                acc1 = tl.dot(pv, vv1, acc1 * a2) + tl.where(
                    pgs > 0.0, pgs * _ld32(vmu_p, op, 2, 1), 0.0
                )

            inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
            tl.store(mo_base + op[None, :] * 2 + 0, acc0 * inv_l, mask=mv2)
            tl.store(mo_base + op[None, :] * 2 + 1, acc1 * inv_l, mask=mv2)
        else:
            # Unified full-width FP16 path: asymmetric K/V (4b2b, 4b_s4d2b, 3b2b, 4b3b, 5b4b)
            # + 3-bit + Causal Anchor-Page P=16 DC mode + FP64-reanchored Dual-Band DC
            offs_d = tl.arange(0, HEAD_DIM)
            q_f16 = tl.load(q_base + offs_d[None, :], mask=mv2, other=0.0).to(tl.float16)
            q_f32 = q_f16.to(tl.float32)
            acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
            if HAS_DUAL_BAND:
                offs_db = tl.arange(0, 16)
                db_base = (
                    pid_b * stride_dbb
                    + q_step[:, None] * stride_dbq
                    + q_heads[:, None] * stride_dbh
                )
                db_a = tl.load(db_a_ptr + db_base + offs_db[None, :], mask=mv2, other=0.0).to(tl.float32)
                db_b = tl.load(db_b_ptr + db_base + offs_db[None, :], mask=mv2, other=0.0).to(tl.float32)
                db_w64 = tl.load(db_omega_ptr + offs_db).to(tl.float64)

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
                            if HAS_DUAL_BAND:
                                dot_s = dot_s + _dual_band_pos_addback(
                                    db_a, db_b, db_w64, st, pos_offset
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
                            acc = acc * alpha[:, None] + ps[:, None] * sv_v[None, :]

            if HAS_EXACT_TAIL and (SUB_BLK == TAIL_SUB_BLK_C) and pid_s == 0:  # noqa: SIM102
                if use_tail:
                    for tail_off in tl.static_range(
                        0, TAIL_RING_PAGES * TAIL_SUB_BLK_C, TILE_T
                    ):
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
                                n_tail_blks,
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
                            dt = scale * tl.dot(q_f16, tl.trans(tk_16), out_dtype=tl.float32)
                            if HAS_DUAL_BAND:
                                dt = dt + _dual_band_tile_addback(
                                    db_a, db_b, db_w64, pos_t, pos_offset
                                )
                            pt, alpha, m_i, l_i = _online_softmax_step(
                                dt,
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
                    num_kv_blks,
                    stride_btb,
                    stride_cb,
                    stride_cs,
                    stride_ch,
                    TILE_T,
                    BLOCK_SIZE,
                    SUB_BLK,
                    HAS_EXACT_SINKS,
                )
                if HAS_ANCHOR_DC:
                    anc_blk_idx = (tile_idx * TILE_T // BLOCK_SIZE) & (~ANCHOR_MACRO_MASK)
                    phys_anc = tl.load(
                        block_table_ptr + pid_b * stride_btb + anc_blk_idx
                    ).to(tl.int64)
                    anc_ok = (phys_anc >= 0) & (phys_anc < num_kv_blks)
                    phys_anc_safe = tl.where(anc_ok, phys_anc, 0)
                    k_mu = tl.load(
                        anchor_dc_ptr
                        + phys_anc_safe * stride_adb
                        + pid_kv * stride_adh
                        + offs_d,
                        mask=anc_ok,
                        other=0.0,
                    ).to(tl.float32)
                else:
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
                k_tile = _unpack_side_fp16_tile(
                    sub_base,
                    0,
                    sub_off0,
                    offs_t,
                    valid,
                    cb_k_ptr,
                    HEAD_DIM,
                    K_BITS,
                    IS_S4D=IS_S4D_K,
                )
                dz = tl.dot(q_f16, tl.trans(k_tile), out_dtype=tl.float32)
                tile_logits = scale * (
                    dz * k_sc[None, :]
                    + tl.where(g_k[None, :] > 0.0, q_dot_kmu[:, None], 0.0)
                )
                if HAS_DUAL_BAND:
                    tile_logits = tile_logits + _dual_band_tile_addback(
                        db_a, db_b, db_w64, pos, pos_offset
                    )
                p, alpha, m_i, l_i = _online_softmax_step(
                    tile_logits,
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
                pv = (p * v_sc[None, :]).to(tl.float16)
                acc = _pv_dot_side_fp16(
                    pv,
                    acc,
                    alpha,
                    sub_base,
                    V_OFF,
                    sub_off0,
                    offs_t,
                    valid,
                    cb_v_ptr,
                    HEAD_DIM,
                    V_BITS,
                    TILE_T,
                    IS_S4D=IS_S4D_V,
                )
                pgs = tl.sum(p * g_v[None, :], axis=1)[:, None]
                if HAS_ANCHOR_DC:
                    v_mu = tl.load(
                        anchor_dc_ptr
                        + phys_anc_safe * stride_adb
                        + pid_kv * stride_adh
                        + stride_ads
                        + offs_d,
                        mask=anc_ok,
                        other=0.0,
                    ).to(tl.float32)
                else:
                    v_mu = tl.load(
                        (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d
                    ).to(tl.float32)
                acc += tl.where(pgs > 0.0, pgs * v_mu[None, :], 0.0)

            inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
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

    @triton.jit
    def _manifold_paged_decode_fp8mma_kernel(
        q_rot_ptr,
        kv_sub_ptr,
        block_table_ptr,
        seq_lens_ptr,
        cb_k_fp8_ptr,
        cb_v_fp8_ptr,
        sink_k_ptr,
        sink_v_ptr,
        blk_to_sink_ptr,
        kv_bf16_ptr,
        tail_blk_table_ptr,
        anchor_dc_ptr,
        db_a_ptr,
        db_b_ptr,
        db_omega_ptr,
        mid_o_ptr,
        mid_lse_ptr,
        scale,
        pos_offset,
        b2s_len,
        n_tail_blks,
        num_kv_blks,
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
        stride_adb,
        stride_adh,
        stride_ads,
        stride_dbb,
        stride_dbq,
        stride_dbh,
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
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
        TILE_T: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
        HAS_EXACT_TAIL: tl.constexpr,
        TOKS_PER_BLK: tl.constexpr,
        STRIDE_TBT: tl.constexpr,
        HK_CONST: tl.constexpr,
        MAX_TBT_IDX: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        WRITE_LSE: tl.constexpr = True,
        TAIL_SUB_BLK_C: tl.constexpr = 64,
        TAIL_RING_PAGES: tl.constexpr = 1,
        HAS_ANCHOR_DC: tl.constexpr = False,
        ANCHOR_MACRO_MASK: tl.constexpr = 3,
        HAS_DUAL_BAND: tl.constexpr = False,
    ):
        """Native sm_89+ (Ada/Hopper/Blackwell) asymmetric FP8-MMA Tensor Core paged decode.

        Supports independent K/V bit-widths (2, 3, 4) and 16-shape (64-B) SWAR sign-XOR
        for S4D-2b, 2-page speculative commit tail rings, and P=16 Causal Anchor-Page DC.
        """
        K_PACK: tl.constexpr = (HEAD_DIM * K_BITS) // 8
        V_PACK: tl.constexpr = (HEAD_DIM * V_BITS) // 8
        V_OFF: tl.constexpr = SUB_BLK * K_PACK
        KSC_OFF: tl.constexpr = V_OFF + SUB_BLK * V_PACK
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
        if HAS_EXACT_TAIL and (SUB_BLK == TAIL_SUB_BLK_C):  # noqa: SIM102
            if eff_len > 0:
                if TAIL_RING_PAGES > 1 and Q_LEN > 1:
                    cur_sub = tl.maximum(0, past_len) // TAIL_SUB_BLK_C
                    t_rem = seq_len - cur_sub * TAIL_SUB_BLK_C
                    t0 = tl.load(tail_blk_table_ptr + pid_b * STRIDE_TBT).to(tl.int64)
                    if (
                        (t_rem > 0)
                        and (t_rem <= TAIL_RING_PAGES * TAIL_SUB_BLK_C)
                        and (t0 > 0)
                        and (t0 < n_tail_blks)
                    ):
                        use_tail, tail_start, tail_rem, quant_end = (
                            True,
                            cur_sub * TAIL_SUB_BLK_C,
                            t_rem,
                            cur_sub * TAIL_SUB_BLK_C,
                        )
                else:
                    cur_sub = (seq_len - 1) // TAIL_SUB_BLK_C
                    t_rem = seq_len - cur_sub * TAIL_SUB_BLK_C
                    t0 = tl.load(tail_blk_table_ptr + pid_b * STRIDE_TBT).to(tl.int64)
                    if (t_rem < TAIL_SUB_BLK_C) and (t0 > 0) and (t0 < n_tail_blks):
                        use_tail, tail_start, tail_rem, quant_end = (
                            True,
                            cur_sub * TAIL_SUB_BLK_C,
                            t_rem,
                            cur_sub * TAIL_SUB_BLK_C,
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
        if HAS_DUAL_BAND:
            offs_db = tl.arange(0, 16)
            db_base = (
                pid_b * stride_dbb
                + q_step[:, None] * stride_dbq
                + q_heads[:, None] * stride_dbh
            )
            db_a = tl.load(db_a_ptr + db_base + offs_db[None, :], mask=mv2, other=0.0).to(tl.float32)
            db_b = tl.load(db_b_ptr + db_base + offs_db[None, :], mask=mv2, other=0.0).to(tl.float32)
            db_w64 = tl.load(db_omega_ptr + offs_db).to(tl.float64)

        has_seq_sink, sink_slot = False, -1
        if HAS_EXACT_SINKS:  # noqa: SIM102
            if eff_len > 0:
                blk0 = tl.load(block_table_ptr + pid_b * stride_btb).to(tl.int64)
                valid_b0 = (blk0 >= 0) & (blk0 < b2s_len)
                sink_slot = tl.load(blk_to_sink_ptr + blk0, mask=valid_b0, other=-1)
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
                        if HAS_DUAL_BAND:
                            dot_s = dot_s + _dual_band_pos_addback(
                                db_a, db_b, db_w64, st, pos_offset
                            )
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

        if HAS_EXACT_TAIL and (SUB_BLK == TAIL_SUB_BLK_C) and pid_s == 0:  # noqa: SIM102
            if use_tail:
                q_f16 = q_f32.to(tl.float16)
                for tail_off in tl.static_range(
                    0, TAIL_RING_PAGES * TAIL_SUB_BLK_C, TILE_T
                ):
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
                            n_tail_blks,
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
                        dt = scale * tl.dot(q_f16, tl.trans(tk_16), out_dtype=tl.float32)
                        if HAS_DUAL_BAND:
                            dt = dt + _dual_band_tile_addback(
                                db_a, db_b, db_w64, pos_t, pos_offset
                            )
                        pt, alpha, m_i, l_i = _online_softmax_exp2_step(
                            dt,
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
                num_kv_blks,
                stride_btb,
                stride_cb,
                stride_cs,
                stride_ch,
                TILE_T,
                BLOCK_SIZE,
                SUB_BLK,
                HAS_EXACT_SINKS,
            )
            if HAS_ANCHOR_DC:
                anc_blk_idx = (tile_idx * TILE_T // BLOCK_SIZE) & (~ANCHOR_MACRO_MASK)
                phys_anc = tl.load(
                    block_table_ptr + pid_b * stride_btb + anc_blk_idx
                ).to(tl.int64)
                anc_ok = (phys_anc >= 0) & (phys_anc < num_kv_blks)
                phys_anc_safe = tl.where(anc_ok, phys_anc, 0)
                k_mu = tl.load(
                    anchor_dc_ptr
                    + phys_anc_safe * stride_adb
                    + pid_kv * stride_adh
                    + offs_d,
                    mask=anc_ok,
                    other=0.0,
                ).to(tl.float32)
            else:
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
            if IS_S4D_K:
                k_fp8 = _unpack_s4d_2b_swar_fp8_tile(
                    sub_base,
                    0,
                    sub_off0,
                    offs_t,
                    offs_d2,
                    valid,
                    cb_k_fp8_ptr,
                    TILE_T,
                    HEAD_DIM,
                )
            elif K_BITS == 2:
                k_fp8 = _unpack_2b_alg_fp8_tile(
                    sub_base, 0, sub_off0, offs_t, offs_d2, valid, TILE_T, HEAD_DIM
                )
            elif K_BITS == 3:
                k_fp8 = _unpack_3b_lut_fp8_tile(
                    sub_base, 0, sub_off0, offs_t, valid, cb_k_fp8_ptr, HEAD_DIM
                )
            else:
                k_fp8 = _unpack_4b_lut_fp8_tile(
                    sub_base,
                    0,
                    sub_off0,
                    offs_t,
                    offs_d4,
                    valid,
                    cb_k_fp8_ptr,
                    TILE_T,
                    HEAD_DIM,
                )
            dz = tl.dot(q_fp8, tl.trans(k_fp8), out_dtype=tl.float32) * q_sc[:, None]
            tile_logits_fp8 = scale * (
                dz * k_sc[None, :]
                + tl.where(g_k[None, :] > 0.0, q_dot_kmu[:, None], 0.0)
            )
            if HAS_DUAL_BAND:
                tile_logits_fp8 = tile_logits_fp8 + _dual_band_tile_addback(
                    db_a, db_b, db_w64, pos, pos_offset
                )
            p, alpha, m_i, l_i = _online_softmax_exp2_step(
                tile_logits_fp8,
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
            if IS_S4D_V:
                v_fp8 = _unpack_s4d_2b_swar_fp8_tile(
                    sub_base,
                    V_OFF,
                    sub_off0,
                    offs_t,
                    offs_d2,
                    valid,
                    cb_v_fp8_ptr,
                    TILE_T,
                    HEAD_DIM,
                )
            elif V_BITS == 2:
                v_fp8 = _unpack_2b_alg_fp8_tile(
                    sub_base, V_OFF, sub_off0, offs_t, offs_d2, valid, TILE_T, HEAD_DIM
                )
            elif V_BITS == 3:
                v_fp8 = _unpack_3b_lut_fp8_tile(
                    sub_base, V_OFF, sub_off0, offs_t, valid, cb_v_fp8_ptr, HEAD_DIM
                )
            else:
                v_fp8 = _unpack_4b_lut_fp8_tile(
                    sub_base,
                    V_OFF,
                    sub_off0,
                    offs_t,
                    offs_d4,
                    valid,
                    cb_v_fp8_ptr,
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
            if HAS_ANCHOR_DC:
                v_mu = tl.load(
                    anchor_dc_ptr
                    + phys_anc_safe * stride_adb
                    + pid_kv * stride_adh
                    + stride_ads
                    + offs_d,
                    mask=anc_ok,
                    other=0.0,
                ).to(tl.float32)
            else:
                v_mu = tl.load(
                    (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d
                ).to(tl.float32)
            acc += tl.where(pgs > 0.0, pgs * v_mu[None, :], 0.0)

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

    @triton.jit
    def _manifold_compressed_prefill_kernel(
        q_rot_ptr,
        k_cur_rot_ptr,
        v_cur_rot_ptr,
        kv_sub_ptr,
        block_table_ptr,
        cb_k_ptr,
        cb_v_ptr,
        sink_k_ptr,
        sink_v_ptr,
        blk_to_sink_ptr,
        kv_bf16_ptr,
        tail_blk_row_ptr,
        anchor_dc_ptr,
        db_a_ptr,
        db_b_ptr,
        db_omega_ptr,
        sinks_ptr,
        out_rot_ptr,
        scale,
        pos_offset,
        q_len,
        cached_len,
        b2s_len,
        n_tail_blks,
        num_kv_blks,
        stride_qq,
        stride_qh,
        stride_kq,
        stride_kh,
        stride_vq,
        stride_vh,
        stride_cb,
        stride_cs,
        stride_ch,
        stride_sks,
        stride_skt,
        stride_skh,
        stride_ts,
        stride_tt,
        stride_th,
        stride_adb,
        stride_adh,
        stride_ads,
        stride_dbq,
        stride_dbh,
        stride_oq,
        stride_oh,
        NUM_KV_GROUPS: tl.constexpr,
        Q_TILE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
        TILE_T: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
        HAS_ATTN_SINKS: tl.constexpr,
        HAS_EXACT_TAIL: tl.constexpr,
        TOKS_PER_BLK: tl.constexpr,
        STRIDE_TBT: tl.constexpr,
        HK_CONST: tl.constexpr,
        MAX_TBT_IDX: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        TAIL_SUB_BLK_C: tl.constexpr = 64,
        HAS_ANCHOR_DC: tl.constexpr = False,
        ANCHOR_MACRO_MASK: tl.constexpr = 3,
        HAS_DUAL_BAND: tl.constexpr = False,
    ):
        """Direct compressed-history prefill/append attention (zero BF16 HBM scratch unpack).

        Attends query tile `[qs .. qs+Q_TILE)` directly against:
          1. Exact BF16 sinks `0..min(4, cached_len)`
          2. Compressed paged history `[0 .. quant_end)` (unpacking K/V on-the-fly in registers)
          3. Unsealed exact tail tokens `[quant_end .. cached_len)`
          4. Exact current chunk `[cached_len .. cached_len + q_len)` with causal mask
        """
        K_PACK: tl.constexpr = (HEAD_DIM * K_BITS) // 8
        V_PACK: tl.constexpr = (HEAD_DIM * V_BITS) // 8
        V_OFF: tl.constexpr = SUB_BLK * K_PACK
        KSC_OFF: tl.constexpr = V_OFF + SUB_BLK * V_PACK
        VSC_OFF: tl.constexpr = KSC_OFF + SUB_BLK * 2
        KMU_OFF: tl.constexpr = VSC_OFF + SUB_BLK * 2
        VMU_OFF: tl.constexpr = KMU_OFF + HEAD_DIM * 2

        pid_q = tl.program_id(0)
        pid_hq = tl.program_id(1)
        pid_kv = pid_hq // NUM_KV_GROUPS

        offs_q = pid_q * Q_TILE + tl.arange(0, Q_TILE)
        q_valid = offs_q < q_len
        q_pos = cached_len + offs_q
        offs_d = tl.arange(0, HEAD_DIM)
        offs_t = tl.arange(0, TILE_T)

        q_f16 = tl.load(
            q_rot_ptr + offs_q[:, None] * stride_qq + pid_hq * stride_qh + offs_d[None, :],
            mask=q_valid[:, None],
            other=0.0,
        ).to(tl.float16)
        q_f32 = q_f16.to(tl.float32)
        if HAS_DUAL_BAND:
            offs_db = tl.arange(0, 16)
            db_base_p = offs_q[:, None] * stride_dbq + pid_hq * stride_dbh
            db_a = tl.load(db_a_ptr + db_base_p + offs_db[None, :], mask=q_valid[:, None], other=0.0).to(tl.float32)
            db_b = tl.load(db_b_ptr + db_base_p + offs_db[None, :], mask=q_valid[:, None], other=0.0).to(tl.float32)
            db_w64 = tl.load(db_omega_ptr + offs_db).to(tl.float64)

        if HAS_ATTN_SINKS:
            m_i = tl.zeros((Q_TILE,), dtype=tl.float32) + tl.load(
                sinks_ptr + pid_hq
            ).to(tl.float32)
            l_i = tl.full((Q_TILE,), 1.0, dtype=tl.float32)
        else:
            m_i = tl.full((Q_TILE,), -float("inf"), dtype=tl.float32)
            l_i = tl.zeros((Q_TILE,), dtype=tl.float32)
        acc = tl.zeros((Q_TILE, HEAD_DIM), dtype=tl.float32)
        LOG2E: tl.constexpr = 1.4426950408889634

        min_q_pos = cached_len + pid_q * Q_TILE
        start_all = (
            tl.maximum(0, min_q_pos - SLIDING_WINDOW + 1) if SLIDING_WINDOW > 0 else 0
        )

        # Determine exact tail region inside [0 .. cached_len)
        use_tail, tail_start, tail_rem, quant_end = False, cached_len, 0, cached_len
        if HAS_EXACT_TAIL and (SUB_BLK == TAIL_SUB_BLK_C) and (cached_len > 0):
            cur_sub = (cached_len - 1) // TAIL_SUB_BLK_C
            t_rem = cached_len - cur_sub * TAIL_SUB_BLK_C
            t0 = tl.load(tail_blk_row_ptr).to(tl.int64)
            if (t_rem < TAIL_SUB_BLK_C) and (t0 > 0) and (t0 < n_tail_blks):
                use_tail = True
                tail_start = cur_sub * TAIL_SUB_BLK_C
                tail_rem = t_rem
                quant_end = cur_sub * TAIL_SUB_BLK_C

        has_seq_sink, sink_slot = False, -1
        if HAS_EXACT_SINKS and (cached_len > 0):
            blk0 = tl.load(block_table_ptr).to(tl.int64)
            valid_b0 = (blk0 >= 0) & (blk0 < b2s_len)
            sink_slot = tl.load(blk_to_sink_ptr + blk0, mask=valid_b0, other=-1)
            has_seq_sink = (sink_slot >= 0) and (start_all < 4)

        # 1. Exact sinks [0..min(4, cached_len))
        if HAS_EXACT_SINKS:  # noqa: SIM102
            if has_seq_sink:
                for st in tl.static_range(4):
                    if (st >= start_all) and (st < cached_len):
                        so = sink_slot * stride_sks + st * stride_skt + pid_kv * stride_skh
                        sk_v = tl.load(sink_k_ptr + so + offs_d).to(tl.float32)
                        sv_v = tl.load(sink_v_ptr + so + offs_d).to(tl.float32)
                        dot_s = scale * tl.sum(q_f32 * sk_v[None, :], axis=1)
                        if HAS_DUAL_BAND:
                            dot_s = dot_s + _dual_band_pos_addback(
                                db_a, db_b, db_w64, st, pos_offset
                            )
                        sv_m = q_valid
                        if SLIDING_WINDOW > 0:
                            sv_m = sv_m & (st >= (q_pos - SLIDING_WINDOW + 1))
                        dot_s = tl.where(sv_m, dot_s, -float("inf"))
                        m_new = tl.maximum(m_i, dot_s)
                        alpha = tl.where(m_new > -1e30, tl.exp2((m_i - m_new) * LOG2E), 0.0)
                        ps = tl.where(m_new > -1e30, tl.exp2((dot_s - m_new) * LOG2E), 0.0)
                        m_i = m_new
                        l_i = l_i * alpha + ps
                        acc = acc * alpha[:, None] + ps[:, None] * sv_v[None, :]

        # 2. Compressed paged history [start_all .. quant_end)
        t_start_all = start_all // TILE_T
        t_end_all = (quant_end + TILE_T - 1) // TILE_T
        for tile_idx in range(t_start_all, t_end_all):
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
            phys_blk = tl.load(block_table_ptr + blk_idx).to(tl.int64)
            blk_ok = (phys_blk >= 0) & (phys_blk < num_kv_blks)
            valid = valid & blk_ok
            phys_blk_safe = tl.where(blk_ok, phys_blk, 0)
            sub_base = (
                kv_sub_ptr
                + phys_blk_safe * stride_cb
                + sub_in_blk * stride_cs
                + pid_kv * stride_ch
            )
            if HAS_ANCHOR_DC:
                anc_blk_idx = blk_idx & (~ANCHOR_MACRO_MASK)
                phys_anc = tl.load(block_table_ptr + anc_blk_idx).to(tl.int64)
                anc_ok = (phys_anc >= 0) & (phys_anc < num_kv_blks)
                phys_anc_safe = tl.where(anc_ok, phys_anc, 0)
                k_mu = tl.load(
                    anchor_dc_ptr
                    + phys_anc_safe * stride_adb
                    + pid_kv * stride_adh
                    + offs_d,
                    mask=anc_ok,
                    other=0.0,
                ).to(tl.float32)
            else:
                k_mu = tl.load(
                    (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d
                ).to(tl.float32)
            q_dot_kmu = tl.sum(q_f32 * k_mu[None, :], axis=1)
            k_sc, g_k = _decode_sc_gate_i16(
                tl.load(
                    (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16)) + sub_off0 + offs_t,
                    mask=valid,
                    other=0,
                )
            )
            k_tile = _unpack_side_fp16_tile(
                sub_base,
                0,
                sub_off0,
                offs_t,
                valid,
                cb_k_ptr,
                HEAD_DIM,
                K_BITS,
                IS_S4D=IS_S4D_K,
            )
            dz = tl.dot(q_f16, tl.trans(k_tile), out_dtype=tl.float32)
            raw_logits = scale * (
                dz * k_sc[None, :] + tl.where(g_k[None, :] > 0.0, q_dot_kmu[:, None], 0.0)
            )
            if HAS_DUAL_BAND:
                raw_logits = raw_logits + _dual_band_tile_addback(
                    db_a, db_b, db_w64, pos, pos_offset
                )
            pv_m = valid[None, :] & q_valid[:, None]
            if SLIDING_WINDOW > 0:
                pv_m = pv_m & (pos[None, :] >= (q_pos[:, None] - SLIDING_WINDOW + 1))
            logits = tl.where(pv_m, raw_logits, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(logits, axis=1))
            alpha = tl.where(m_new > -1e30, tl.exp2((m_i - m_new) * LOG2E), 0.0)
            p = tl.where(m_new[:, None] > -1e30, tl.exp2((logits - m_new[:, None]) * LOG2E), 0.0)
            m_i = m_new
            l_i = l_i * alpha + tl.sum(p, axis=1)

            v_sc, g_v = _decode_sc_gate_i16(
                tl.load(
                    (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + sub_off0 + offs_t,
                    mask=valid,
                    other=0,
                )
            )
            pv = (p * v_sc[None, :]).to(tl.float16)
            acc = _pv_dot_side_fp16(
                pv,
                acc,
                alpha,
                sub_base,
                V_OFF,
                sub_off0,
                offs_t,
                valid,
                cb_v_ptr,
                HEAD_DIM,
                V_BITS,
                TILE_T,
                IS_S4D=IS_S4D_V,
            )
            pgs = tl.sum(p * g_v[None, :], axis=1)[:, None]
            if HAS_ANCHOR_DC:
                v_mu = tl.load(
                    anchor_dc_ptr
                    + phys_anc_safe * stride_adb
                    + pid_kv * stride_adh
                    + stride_ads
                    + offs_d,
                    mask=anc_ok,
                    other=0.0,
                ).to(tl.float32)
            else:
                v_mu = tl.load(
                    (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d
                ).to(tl.float32)
            acc += tl.where(pgs > 0.0, pgs * v_mu[None, :], 0.0)

        # 3. Unsealed exact tail inside [quant_end .. cached_len)
        if HAS_EXACT_TAIL and (SUB_BLK == TAIL_SUB_BLK_C):  # noqa: SIM102
            if use_tail:
                for tail_off in tl.static_range(0, TAIL_SUB_BLK_C, TILE_T):
                    if tail_off < tail_rem:
                        t_idx = tail_off + offs_t
                        pos_t = tail_start + t_idx
                        valid_t = (t_idx < tail_rem) & (pos_t >= start_all) & (pos_t < cached_len)
                        if HAS_EXACT_SINKS:  # noqa: SIM102
                            if has_seq_sink:
                                valid_t = valid_t & (pos_t >= 4)
                        tb_i = tl.minimum(t_idx // TOKS_PER_BLK, MAX_TBT_IDX)
                        tb_off = t_idx - tb_i * TOKS_PER_BLK
                        t_phys = tl.load(tail_blk_row_ptr + tb_i, mask=valid_t, other=0).to(
                            tl.int64
                        )
                        t_ok = (t_phys > 0) & (t_phys < n_tail_blks)
                        valid_t = valid_t & t_ok
                        t_phys_safe = tl.where(t_ok, t_phys, 0)
                        tk_b = (
                            kv_bf16_ptr
                            + t_phys_safe[:, None] * stride_ts
                            + tb_off[:, None] * stride_tt
                            + pid_kv * stride_th
                        )
                        vt2 = valid_t[:, None]
                        tk_16 = tl.load(tk_b + offs_d[None, :], mask=vt2, other=0.0).to(tl.float16)
                        dt = scale * tl.dot(q_f16, tl.trans(tk_16), out_dtype=tl.float32)
                        if HAS_DUAL_BAND:
                            dt = dt + _dual_band_tile_addback(
                                db_a, db_b, db_w64, pos_t, pos_offset
                            )
                        pv_m = valid_t[None, :] & q_valid[:, None]
                        if SLIDING_WINDOW > 0:
                            pv_m = pv_m & (pos_t[None, :] >= (q_pos[:, None] - SLIDING_WINDOW + 1))
                        logits = tl.where(pv_m, dt, -float("inf"))
                        m_new = tl.maximum(m_i, tl.max(logits, axis=1))
                        alpha = tl.where(m_new > -1e30, tl.exp2((m_i - m_new) * LOG2E), 0.0)
                        pt = tl.where(
                            m_new[:, None] > -1e30,
                            tl.exp2((logits - m_new[:, None]) * LOG2E),
                            0.0,
                        )
                        m_i = m_new
                        l_i = l_i * alpha + tl.sum(pt, axis=1)
                        tv_b = tk_b + HK_CONST * HEAD_DIM
                        tv_16 = tl.load(tv_b + offs_d[None, :], mask=vt2, other=0.0).to(tl.float16)
                        acc = tl.dot(
                            pt.to(tl.float16), tv_16, acc * alpha[:, None], out_dtype=tl.float32
                        )

        # 4. Exact current chunk [0 .. min(q_len, (pid_q + 1) * Q_TILE)) with causal mask
        cur_end = tl.minimum(q_len, (pid_q + 1) * Q_TILE)
        cur_start = (
            tl.maximum(0, min_q_pos - SLIDING_WINDOW + 1 - cached_len)
            if SLIDING_WINDOW > 0
            else 0
        )
        cur_t0 = (cur_start // TILE_T) * TILE_T
        for k_base in range(cur_t0, cur_end, TILE_T):
            k_loc = k_base + offs_t
            k_valid = k_loc < cur_end
            k_abs = cached_len + k_loc
            kc = tl.load(
                k_cur_rot_ptr + k_loc[:, None] * stride_kq + pid_kv * stride_kh + offs_d[None, :],
                mask=k_valid[:, None],
                other=0.0,
            ).to(tl.float16)
            dc = scale * tl.dot(q_f16, tl.trans(kc), out_dtype=tl.float32)
            if HAS_DUAL_BAND:
                dc = dc + _dual_band_tile_addback(
                    db_a, db_b, db_w64, k_abs, pos_offset
                )
            pv_m = k_valid[None, :] & q_valid[:, None] & (k_loc[None, :] <= offs_q[:, None])
            if SLIDING_WINDOW > 0:
                pv_m = pv_m & (k_abs[None, :] >= (q_pos[:, None] - SLIDING_WINDOW + 1))
            logits = tl.where(pv_m, dc, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(logits, axis=1))
            alpha = tl.where(m_new > -1e30, tl.exp2((m_i - m_new) * LOG2E), 0.0)
            pc = tl.where(
                m_new[:, None] > -1e30, tl.exp2((logits - m_new[:, None]) * LOG2E), 0.0
            )
            m_i = m_new
            l_i = l_i * alpha + tl.sum(pc, axis=1)
            vc = tl.load(
                v_cur_rot_ptr + k_loc[:, None] * stride_vq + pid_kv * stride_vh + offs_d[None, :],
                mask=k_valid[:, None],
                other=0.0,
            ).to(tl.float16)
            acc = tl.dot(pc.to(tl.float16), vc, acc * alpha[:, None], out_dtype=tl.float32)

        inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
        tl.store(
            out_rot_ptr + offs_q[:, None] * stride_oq + pid_hq * stride_oh + offs_d[None, :],
            (acc * inv_l).to(out_rot_ptr.dtype.element_ty),
            mask=q_valid[:, None],
        )


def _get_encode_cb_thr(
    bits: int, is_s4d: bool, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    if is_s4d:
        cb = _get_s4d_shapes_f32(device)
        return cb, cb
    if bits == 5:
        return get_lloyd_max_5b_pos(device)
    return get_lloyd_max_codebook(bits, device)


def _get_decode_cb_fp16(bits: int, is_s4d: bool, device: torch.device) -> torch.Tensor:
    if is_s4d:
        return _get_s4d_swar_fp16(device)
    return _get_cb_fp16(bits, device)


def _get_decode_cb_fp8(bits: int, is_s4d: bool, device: torch.device) -> torch.Tensor:
    if is_s4d:
        return _get_s4d_swar_fp8(device)
    return _get_cb_fp8(bits, device)


def _get_unpack_cb_f32_side(
    bits: int, is_s4d: bool, device: torch.device
) -> torch.Tensor:
    if is_s4d:
        return _get_s4d_swar_f32(device)
    return _get_unpack_cb_f32(bits, device)


def _quantize_rotated_tensor_cpu(
    x_rot: torch.Tensor,
    bits: int,
    preset: ManifoldPreset,
    gate: torch.Tensor | None = None,
    is_value: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_sq = x_rot.pow(2).sum(dim=-1, keepdim=True)
    rms = (x_sq / float(x_rot.shape[-1]) + 1e-12).sqrt()
    is_s4d = preset.is_s4d_v if is_value else preset.is_s4d_k
    if is_s4d:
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
    if is_value and preset.v_use_coherence and x_rot.shape[0] >= 2:
        c_star = compute_online_v_coherence_scale(x_rot, sc * q_z)
        sc = sc * c_star.unsqueeze(0).unsqueeze(-1)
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
        m = (~sink_token_mask[sorted_idx]).unsqueeze(-1).unsqueeze(-1)
    else:
        k_norm = k_grp.square().sum(dim=-1).sqrt()
        m = (
            k_norm <= 3.0 * k_norm.median(dim=1, keepdim=True).values.clamp_min(1e-6)
        ).unsqueeze(-1)
    cnt = m.float().sum(dim=1).clamp_min(1.0)
    k_mu_fp16 = (
        torch.nan_to_num(
            torch.where(m, k_grp, 0.0).sum(dim=1) / cnt,
            nan=0.0,
            posinf=65504.0,
            neginf=-65504.0,
        )
        .clamp(-65504.0, 65504.0)
        .to(torch.float16)
    ).contiguous()
    v_mu_fp16 = (
        torch.nan_to_num(
            torch.where(m, v_grp, 0.0).sum(dim=1) / cnt,
            nan=0.0,
            posinf=65504.0,
            neginf=-65504.0,
        )
        .clamp(-65504.0, 65504.0)
        .to(torch.float16)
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
    cb_k: torch.Tensor,
    thr_k: torch.Tensor,
    cb_v: torch.Tensor,
    thr_v: torch.Tensor,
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
        cb_k,
        thr_k,
        cb_v,
        thr_v,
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
        K_BITS=preset.k_bits,
        V_BITS=preset.v_bits,
        V_USE_PROJ_EXACT=preset.v_use_proj_exact,
        HAS_GATES=has_gates,
        IS_S4D_K=preset.is_s4d_k,
        IS_S4D_V=preset.is_s4d_v,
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


def _is_dual_band_active(carrier: object | None) -> bool:
    if carrier is None:
        return False
    cached = getattr(carrier, "_mkv_any_active", None)
    if cached is not None:
        return bool(cached)
    n_fast = int(getattr(carrier, "num_fast_pairs", 0))
    if n_fast <= 0:
        return False
    mask = getattr(carrier, "active_mask", None)
    if mask is None:
        res = True
    elif isinstance(mask, torch.Tensor):
        if _is_graph_capturing(mask.device):
            return True
        res = bool(mask.any().item())
    else:
        res = bool(mask)
    try:
        object.__setattr__(carrier, "_mkv_any_active", res)
    except Exception:
        pass
    return res


def prewarm_dual_band_carrier(
    carrier: object | None, device: torch.device, num_heads: int
) -> None:
    """Cache GPU-resident Dual-Band carrier tensors before CUDA graph capture (zero H2D syncs)."""
    if carrier is None or _is_graph_capturing(device):
        return
    if not _is_dual_band_active(carrier):
        return
    M = int(getattr(carrier, "num_fast_pairs", 0))
    if M <= 0 or M > 16:
        return
    key = (id(carrier), str(device), int(num_heads))
    entry = _DUAL_BAND_QAB_CACHE.get(key)
    if entry is not None:
        ref = entry[0]
        if (isinstance(ref, weakref.ReferenceType) and ref() is carrier) or ref is carrier:
            return
    cf = carrier.c_fast.to(device=device, dtype=torch.float32)  # type: ignore[attr-defined]
    mask = carrier.active_mask.to(device=device).view(-1, 1, 1)  # type: ignore[attr-defined]
    cf = torch.where(mask, cf, torch.zeros_like(cf))
    Hk = cf.shape[0]
    num_kv_groups = max(1, int(num_heads) // Hk)
    cf_q = cf.repeat_interleave(num_kv_groups, dim=0)
    c_re_q = cf_q[:, :, 0].contiguous()
    c_im_q = cf_q[:, :, 1].contiguous()
    omega_f64 = torch.zeros((16,), device=device, dtype=torch.float64)
    omega_f64[:M] = carrier.omega_fast.to(device=device, dtype=torch.float64)  # type: ignore[attr-defined]
    pair_idx_dev = carrier.fast_pair_indices.to(device=device)  # type: ignore[attr-defined]
    if len(_DUAL_BAND_QAB_CACHE) >= 256:
        _DUAL_BAND_QAB_CACHE.clear()
    try:
        ref_obj: object = weakref.ref(carrier)
    except TypeError:
        ref_obj = carrier
    _DUAL_BAND_QAB_CACHE[key] = (ref_obj, c_re_q, c_im_q, omega_f64.contiguous(), pair_idx_dev)


def _strip_dual_band_keys(
    key: torch.Tensor,
    positions: torch.Tensor,
    carrier: object | None,
) -> torch.Tensor:
    """Subtract fast-band pre-RoPE carrier `R(omega * t) c_fast` from post-RoPE keys `(N, Hk, D)`."""
    if not _is_dual_band_active(carrier) or key.shape[0] == 0:
        return key

    return subtract_fast_carrier_post_rope(key, positions, carrier).to(key.dtype)  # type: ignore[arg-type]


def _prepare_dual_band_q_ab(
    query: torch.Tensor,
    carrier: object | None,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Precompute `(db_a, db_b, omega_f64)` padded to `M_PAD=16` for Triton Dual-Band kernels.

    `query` has shape `(*lead, Hq, D)`. Returns `(db_a, db_b)` of shape `(*lead, Hq, 16)`
    already multiplied by `scale`, and `omega_f64` of shape `(16,)` in float64.
    """
    if not _is_dual_band_active(carrier):
        return None

    dev = query.device
    M = int(carrier.num_fast_pairs)  # type: ignore[attr-defined]
    if M <= 0 or M > 16:
        return None
    qf = torch.nan_to_num(query.float(), nan=0.0, posinf=0.0, neginf=0.0)
    Hq = qf.shape[-2]
    key = (id(carrier), str(dev), int(Hq))
    entry = _DUAL_BAND_QAB_CACHE.get(key)
    cached_ok = False
    if entry is not None:
        ref = entry[0]
        if (isinstance(ref, weakref.ReferenceType) and ref() is carrier) or ref is carrier:
            cached_ok = True
            _, c_re_q, c_im_q, omega_f64, pair_idx = entry
    if not cached_ok:
        cf = carrier.c_fast.to(device=dev, dtype=torch.float32)  # type: ignore[attr-defined]
        mask = carrier.active_mask.to(device=dev).view(-1, 1, 1)  # type: ignore[attr-defined]
        cf = torch.where(mask, cf, torch.zeros_like(cf))
        Hk = cf.shape[0]
        num_kv_groups = max(1, Hq // Hk)
        cf_q = cf.repeat_interleave(num_kv_groups, dim=0)
        c_re_q = cf_q[:, :, 0].contiguous()
        c_im_q = cf_q[:, :, 1].contiguous()
        omega_f64 = torch.zeros((16,), device=dev, dtype=torch.float64)
        omega_f64[:M] = carrier.omega_fast.to(device=dev, dtype=torch.float64)  # type: ignore[attr-defined]
        omega_f64 = omega_f64.contiguous()
        pair_idx = carrier.fast_pair_indices.to(device=dev)  # type: ignore[attr-defined]
        if not _is_graph_capturing(dev):
            if len(_DUAL_BAND_QAB_CACHE) >= 256:
                _DUAL_BAND_QAB_CACHE.clear()
            try:
                ref_obj: object = weakref.ref(carrier)
            except TypeError:
                ref_obj = carrier
            _DUAL_BAND_QAB_CACHE[key] = (ref_obj, c_re_q, c_im_q, omega_f64, pair_idx)
    q_re, q_im = _extract_rope_pairs(
        qf,
        pair_idx,
        carrier.rotary_dim,  # type: ignore[attr-defined]
        is_neox_style=carrier.is_neox_style,  # type: ignore[attr-defined]
    )  # (*lead, Hq, M)
    lead_ones = (1,) * (qf.ndim - 2)
    c_re = c_re_q.view(*lead_ones, Hq, M)
    c_im = c_im_q.view(*lead_ones, Hq, M)
    a_raw = (q_re * c_re + q_im * c_im) * float(scale)
    b_raw = (-q_re * c_im + q_im * c_re) * float(scale)
    if M == 16:
        return a_raw.contiguous(), b_raw.contiguous(), omega_f64
    db_a = torch.zeros((*qf.shape[:-1], 16), device=dev, dtype=torch.float32)
    db_b = torch.zeros_like(db_a)
    db_a[..., :M] = a_raw
    db_b[..., :M] = b_raw
    return db_a.contiguous(), db_b.contiguous(), omega_f64


def dual_band_carrier_logit_addback_heads(
    query: torch.Tensor,
    carrier: object,
    pos_base: int,
    n_steps: int,
) -> torch.Tensor:
    """Multi-head GQA FP64-reanchored fast-band carrier logit add-back over `[pos_base..pos_base+n_steps)`.

    Chunks in `<= 64`-token sub-blocks and calls `dual_band_carrier_logit_addback` /
    `dual_band_phase_reanchored` per chunk so phase error stays `< 1e-6` even at `pos_base=900_000+`.

    Args:
        query: `(..., Hq, D)` post-RoPE query tensor.
        carrier: `DualBandCarrier` with `(Hk, M_fast, 2)` `c_fast`.
        pos_base: starting logical token position.
        n_steps: number of contiguous key positions.

    Returns:
        `(..., Hq, n_steps)` float32 unscaled carrier dot-product contribution `Delta z_t`.
    """
    dev = query.device
    if n_steps <= 0 or not _is_dual_band_active(carrier):
        return torch.zeros((*query.shape[:-1], max(0, n_steps)), device=dev, dtype=torch.float32)

    qf = torch.nan_to_num(query.float(), nan=0.0, posinf=0.0, neginf=0.0)
    q_re, q_im = _extract_rope_pairs(
        qf,
        carrier.fast_pair_indices,  # type: ignore[attr-defined]
        carrier.rotary_dim,  # type: ignore[attr-defined]
        is_neox_style=carrier.is_neox_style,  # type: ignore[attr-defined]
    )  # (*lead, Hq, M)
    M = q_re.shape[-1]
    cf = carrier.c_fast.to(device=dev, dtype=torch.float32)  # (Hk, M, 2)
    mask = carrier.active_mask.to(device=dev).view(-1, 1, 1)  # type: ignore[attr-defined]
    cf = torch.where(mask, cf, torch.zeros_like(cf))
    Hk = cf.shape[0]
    Hq = qf.shape[-2]
    num_kv_groups = max(1, Hq // Hk)
    cf_q = cf.repeat_interleave(num_kv_groups, dim=0)  # (Hq, M, 2)
    lead_ones = (1,) * (qf.ndim - 2)
    c_re = cf_q[:, :, 0].view(*lead_ones, Hq, M)
    c_im = cf_q[:, :, 1].view(*lead_ones, Hq, M)
    a_q = q_re * c_re + q_im * c_im
    b_q = -q_re * c_im + q_im * c_re
    omega = carrier.omega_fast.to(device=dev)  # type: ignore[attr-defined]
    out = torch.empty((*qf.shape[:-1], n_steps), device=dev, dtype=torch.float32)
    for off in range(0, n_steps, 64):
        chunk = min(64, n_steps - off)
        u, v = dual_band_phase_reanchored(int(pos_base) + off, chunk, omega)
        out[..., off : off + chunk] = torch.matmul(a_q, u.T) + torch.matmul(b_q, v.T)
    return out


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
    *,
    dual_band_carrier: object | None = None,
    positions: torch.Tensor | None = None,
    absorbed_rv: bool = False,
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
    key_eff = (
        _strip_dual_band_keys(key, positions, dual_band_carrier)
        if (_is_dual_band_active(dual_band_carrier) and positions is not None)
        else key
    )
    R_k_eff = R_k_mat if R_k_mat is not None else R_mat
    k_rot, v_rot = _rotate_kv_pair(
        key_eff, value, R_k_eff, R_mat, work_dtype, absorbed_rv=absorbed_rv
    )
    sm = (
        slot_mapping
        if slot_mapping.dtype == torch.int64 and slot_mapping.is_contiguous()
        else slot_mapping.to(torch.int64).contiguous()
    )
    can_triton = HAVE_TRITON and on_gpu and (D & (D - 1)) == 0
    if can_triton:
        cb_k, thr_k = _get_encode_cb_thr(preset.k_bits, preset.is_s4d_k, key.device)
        cb_v, thr_v = _get_encode_cb_thr(preset.v_bits, preset.is_s4d_v, key.device)
        cb_v_unpack = _get_unpack_cb_f32_side(preset.v_bits, preset.is_s4d_v, key.device)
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
                    cb_k,
                    thr_k,
                    cb_v,
                    thr_v,
                    cb_v_unpack,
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
                    K_BITS=preset.k_bits,
                    V_BITS=preset.v_bits,
                    V_USE_PROJ_EXACT=preset.v_use_proj_exact,
                    HAS_SINK_MASK=has_sm,
                    IS_S4D_K=preset.is_s4d_k,
                    IS_S4D_V=preset.is_s4d_v,
                    V_USE_COHERENCE=preset.v_use_coherence,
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
                        cb_k,
                        thr_k,
                        cb_v,
                        thr_v,
                        block_size,
                        sub_blk,
                        preset,
                        kg_rem,
                        vg_rem,
                    )
                return (k_rot, v_rot) if return_rotated else None

    k_gate: torch.Tensor | None = None
    v_gate: torch.Tensor | None = None
    # Never allow _compute_full_subblock_dc to mutate caller-owned key/value tensors
    # in-place (critical when absorbed_rv=True because v_rot aliases value!).
    k_work = (
        k_rot.clone()
        if (return_rotated or k_rot.data_ptr() == key.data_ptr())
        else k_rot
    )
    v_work = (
        v_rot.clone()
        if (return_rotated or absorbed_rv or v_rot.data_ptr() == value.data_ptr())
        else v_rot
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
            cb_k,
            thr_k,
            cb_v,
            thr_v,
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
    if preset.is_s4d_k:
        k_q = s4d_decode_4d(k_raw)
    else:
        cb_k = get_lloyd_max_codebook(preset.k_bits, kv_sub_slice.device)[0]
        k_q = cb_k[unpack_bits(k_raw, preset.k_bits, head_dim)]
    if preset.is_s4d_v:
        v_q = s4d_decode_4d(v_raw)
    else:
        cb_v = get_lloyd_max_codebook(preset.v_bits, kv_sub_slice.device)[0]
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
        (
            k_q * k_sc.unsqueeze(-1)
            + torch.where(g_k.unsqueeze(-1) > 0.0, k_mu.unsqueeze(2), 0.0)
        )
        .transpose(1, 2)
        .contiguous()
    )
    v_rot = (
        (
            v_q * v_sc.unsqueeze(-1)
            + torch.where(g_v.unsqueeze(-1) > 0.0, v_mu.unsqueeze(2), 0.0)
        )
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
            blk0 = int(blks[0].item())
            s_slot = (
                int(blk_to_sink[blk0].item())
                if 0 <= blk0 < blk_to_sink.numel()
                else -1
            )
            if s_slot >= 0:
                ns = min(NUM_EXACT_SINKS, L)
                sk, sv = sink_k[s_slot, :ns].float(), sink_v[s_slot, :ns].float()
                if not rotated_space:
                    sk, sv = torch.matmul(sk, R_k_inv), torch.matmul(sv, R_T)
                kb[:ns], vb[:ns] = sk.to(out_dtype), sv.to(out_dtype)
        ks.append(kb)
        vs.append(vb)
    return ks, vs


def manifold_dequant_kv_slice(
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    start_pos: int,
    end_pos: int,
    head_dim: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    *,
    R_k_inv_mat: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    rotated_space: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize ONLY the bounded slice `[start_pos, end_pos)` for one sequence.

    Peak temporary memory scales strictly with `end_pos - start_pos`, never full `kv_len`.
    """
    _, block_size, Hk, _ = kv_cache.shape
    start_pos = max(0, int(start_pos))
    end_pos = max(start_pos, int(end_pos))
    n_tok = end_pos - start_pos
    if n_tok <= 0:
        empty = torch.empty((0, Hk, head_dim), device=kv_cache.device, dtype=out_dtype)
        return empty, empty.clone()
    sub_blk = dc_subblock_size(block_size)
    n_sub = block_size // sub_blk
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
    first_sub = start_pos // sub_blk
    last_sub = (end_pos + sub_blk - 1) // sub_blk
    sub_range = torch.arange(first_sub, last_sub, device=kv_cache.device, dtype=torch.int64)
    blk_idx = sub_range // n_sub
    s_idx = sub_range % n_sub
    b_idx = block_table_row[blk_idx].long()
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
    local_lo = start_pos - first_sub * sub_blk
    local_hi = local_lo + n_tok
    kb = kb.reshape((last_sub - first_sub) * sub_blk, Hk, head_dim)[local_lo:local_hi].contiguous()
    vb = vb.reshape((last_sub - first_sub) * sub_blk, Hk, head_dim)[local_lo:local_hi].contiguous()
    if (
        start_pos < NUM_EXACT_SINKS
        and sink_k is not None
        and sink_v is not None
        and blk_to_sink is not None
        and block_table_row.numel() > 0
    ):
        blk0 = int(block_table_row[0].item())
        s_slot = (
            int(blk_to_sink[blk0].item())
            if 0 <= blk0 < blk_to_sink.numel()
            else -1
        )
        if s_slot >= 0:
            s_hi = min(NUM_EXACT_SINKS, end_pos)
            ns = s_hi - start_pos
            if ns > 0:
                sk = sink_k[s_slot, start_pos:s_hi].float()
                sv = sink_v[s_slot, start_pos:s_hi].float()
                if not rotated_space:
                    R_T = _cast_r_t(R_mat, kv_cache.device, torch.float32)
                    R_k_inv = (
                        R_k_inv_mat.to(device=kv_cache.device, dtype=torch.float32)
                        if R_k_inv_mat is not None
                        else R_T
                    )
                    sk, sv = torch.matmul(sk, R_k_inv), torch.matmul(sv, R_T)
                kb[:ns], vb[:ns] = sk.to(out_dtype), sv.to(out_dtype)
    return kb, vb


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
    start_pos: int = 0,
    anchor_dc_slab: torch.Tensor | None = None,
    anchor_macro_period: int = ANCHOR_MACRO_PERIOD,
) -> None:
    if kv_len <= 0:
        return
    start_pos = max(0, int(start_pos))
    end_pos = start_pos + int(kv_len)
    num_kv_blks, block_size, Hk, _ = kv_cache.shape
    has_anchor_dc = anchor_dc_slab is not None
    sub_blk = block_size if has_anchor_dc else dc_subblock_size(block_size)
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
    bt = (
        block_table_row
        if block_table_row.dtype == torch.int32 and block_table_row.is_contiguous()
        else block_table_row.to(torch.int32).contiguous()
    )
    cb_k_unpack = _get_unpack_cb_f32_side(
        preset.k_bits, preset.is_s4d_k, kv_cache.device
    )
    cb_v_unpack = _get_unpack_cb_f32_side(
        preset.v_bits, preset.is_s4d_v, kv_cache.device
    )
    adc_p = (
        anchor_dc_slab.contiguous()
        if (has_anchor_dc and anchor_dc_slab is not None)
        else k_out
    )
    first_sub = start_pos // sub_blk
    last_sub = (end_pos + sub_blk - 1) // sub_blk
    _manifold_unpack_paged_planar_kernel[(last_sub - first_sub, Hk)](
        kv_sub4d,
        bt,
        cb_k_unpack,
        cb_v_unpack,
        adc_p,
        k_out,
        v_out,
        start_pos,
        end_pos,
        first_sub,
        num_kv_blks,
        kv_sub4d.stride(0),
        kv_sub4d.stride(1),
        kv_sub4d.stride(2),
        adc_p.stride(0) if has_anchor_dc else 0,
        adc_p.stride(1) if has_anchor_dc else 0,
        adc_p.stride(2) if has_anchor_dc else 0,
        k_out.stride(0),
        k_out.stride(1),
        BLOCK_SIZE=block_size,
        SUB_BLK=sub_blk,
        HEAD_DIM=head_dim,
        K_BITS=preset.k_bits,
        V_BITS=preset.v_bits,
        IS_S4D_K=preset.is_s4d_k,
        IS_S4D_V=preset.is_s4d_v,
        HAS_ANCHOR_DC=has_anchor_dc,
        ANCHOR_MACRO_MASK=max(0, int(anchor_macro_period) - 1),
        num_warps=4,
    )
    if start_pos < NUM_EXACT_SINKS and sink_k is not None and sink_v is not None and kv_len > 0:
        if sink_slot is not None:
            s_slot = sink_slot
        elif blk_to_sink is not None and bt.numel() > 0:
            blk0 = int(bt[0].item())
            s_slot = (
                int(blk_to_sink[blk0].item())
                if 0 <= blk0 < blk_to_sink.numel()
                else -1
            )
        else:
            s_slot = -1
        if s_slot >= 0:
            s_hi = min(NUM_EXACT_SINKS, end_pos)
            ns = s_hi - start_pos
            if ns > 0:
                k_out[:ns].copy_(sink_k[s_slot, start_pos:s_hi].to(k_out.dtype))
                v_out[:ns].copy_(sink_v[s_slot, start_pos:s_hi].to(v_out.dtype))


def manifold_online_softmax_merge(
    out_acc: torch.Tensor,
    lse_acc: torch.Tensor,
    o_j: torch.Tensor,
    lse_j: torch.Tensor,
    *,
    is_first: bool = False,
) -> None:
    """In-place online-softmax LSE merge of `(o_j, lse_j)` into `(out_acc, lse_acc)`.

    FlashAttention returns head-major `lse_j` shaped `[Hq, q_len]` (or `[1, Hq, q_len]`);
    we check `(Hq, q_len)` FIRST so square `q_len == Hq` never transposes incorrectly.
    """
    q_len, Hq, D = o_j.shape
    lj = lse_j.squeeze(0) if lse_j.ndim == 3 else lse_j
    if lj.shape == (Hq, q_len):
        s_lj_q, s_lj_h = lj.stride(1), lj.stride(0)
        lj_qh_transpose = True
    elif lj.shape == (q_len, Hq):
        s_lj_q, s_lj_h = lj.stride(0), lj.stride(1)
        lj_qh_transpose = False
    else:
        raise RuntimeError(
            f"Unexpected LSE shape {tuple(lse_j.shape)} for q_len={q_len}, Hq={Hq}"
        )

    on_gpu = o_j.is_cuda or getattr(o_j, "is_xpu", False)
    if (
        HAVE_TRITON
        and on_gpu
        and (D & (D - 1)) == 0
        and out_acc.stride(-1) == 1
        and o_j.stride(-1) == 1
    ):
        q_blk = 16 if D <= 128 else 8
        grid = (triton.cdiv(q_len, q_blk), Hq)
        _online_softmax_merge_kernel[grid](
            out_acc,
            lse_acc,
            o_j,
            lj,
            out_acc.stride(0),
            out_acc.stride(1),
            lse_acc.stride(0),
            lse_acc.stride(1),
            o_j.stride(0),
            o_j.stride(1),
            s_lj_q,
            s_lj_h,
            q_len,
            HEAD_DIM=D,
            Q_BLK=q_blk,
            IS_FIRST=is_first,
            num_warps=4,
        )
        return

    lj_f = lj.float().transpose(0, 1) if lj_qh_transpose else lj.float()
    oj_f = o_j.float()
    if is_first:
        out_acc.copy_(oj_f)
        lse_acc.copy_(lj_f)
        return
    m_new = torch.maximum(lse_acc, lj_f)
    fin = torch.isfinite(m_new)
    w_old = torch.where(fin, torch.exp(lse_acc - m_new), torch.zeros_like(m_new))
    w_new = torch.where(fin, torch.exp(lj_f - m_new), torch.zeros_like(m_new))
    denom = w_old + w_new
    out_acc.copy_(
        (out_acc * w_old.unsqueeze(-1) + oj_f * w_new.unsqueeze(-1))
        / denom.clamp_min(1e-12).unsqueeze(-1)
    )
    lse_acc.copy_(torch.where(fin, m_new + torch.log(denom.clamp_min(1e-38)), m_new))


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
    tail_kv_buf: torch.Tensor | None = None,
    tail_sub_blk: int = TAIL_SUB_BLK,
) -> None:
    _, block_size, Hk, ss = kv_cache.shape
    kv_sub4d = as_planar_subblocks(kv_cache, tail_sub_blk)
    cb_k, thr_k = _get_encode_cb_thr(preset.k_bits, preset.is_s4d_k, kv_cache.device)
    cb_v, thr_v = _get_encode_cb_thr(preset.v_bits, preset.is_s4d_v, kv_cache.device)
    do_append = k_rot is not None and v_rot is not None
    kr = k_rot if k_rot is not None else cb_k
    vr = v_rot if v_rot is not None else cb_v
    has_sinks = (
        do_append
        and blk_to_sink is not None
        and sink_k is not None
        and sink_v is not None
    )
    b2s_p = blk_to_sink if blk_to_sink is not None and has_sinks else sl
    sk_p = sink_k if sink_k is not None and has_sinks else kr
    sv_p = sink_v if sink_v is not None and has_sinks else vr
    kv_bf16 = (
        tail_kv_buf if tail_kv_buf is not None else _kv_as_bf16_blocks(kv_cache)
    )
    b2s_len = int(blk_to_sink.numel()) if (has_sinks and blk_to_sink is not None) else 0
    n_tail_blks = int(kv_bf16.shape[0])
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
        cb_k,
        thr_k,
        cb_v,
        thr_v,
        b2s_len,
        n_tail_blks,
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
        K_BITS=preset.k_bits,
        V_BITS=preset.v_bits,
        V_USE_PROJ_EXACT=preset.v_use_proj_exact,
        DO_APPEND=do_append,
        HAS_EXACT_SINKS=has_sinks,
        TOKS_PER_BLK=toks_per_blk,
        STRIDE_TBT=tbt.stride(0),
        HK_CONST=Hk,
        IS_S4D_K=preset.is_s4d_k,
        IS_S4D_V=preset.is_s4d_v,
        TAIL_SUB_BLK_C=tail_sub_blk,
    )


def manifold_tail_write_verify(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    R_v: torch.Tensor,
    R_k: torch.Tensor,
    tail_blk_table: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    tail_kv_buf: torch.Tensor | None = None,
    tail_sub_blk: int = TAIL_SUB_BLK,
    *,
    dual_band_carrier: object | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
) -> None:
    """Stage-1 graph-safe speculative verify write into the 2-page commit tail ring.

    Writes `[B, q_len, Hk, D]` rotated candidates without flushing any uncommitted page.
    Supports O(1) rollback by overwriting rejected tail slots on the next step.
    """
    if tail_blk_table is None or key.numel() == 0:
        return
    if key.ndim == 3:
        key = key.unsqueeze(1)
        value = value.unsqueeze(1)
    B, q_len, Hk, D = key.shape
    block_size, ss = kv_cache.shape[1], kv_cache.shape[3]
    if tail_kv_buf is not None:
        toks_per_blk = 2 * tail_sub_blk
        k_tail = 1
    else:
        k_tail, toks_per_blk = compute_bp_tail_layout(
            block_size, ss, D, tail_sub_blk=tail_sub_blk, tail_ring_pages=2
        )
    if k_tail <= 0 or toks_per_blk <= 0:
        return
    work_dtype = (
        key.dtype if key.dtype in (torch.bfloat16, torch.float16) else torch.float32
    )
    key_eff = key
    if _is_dual_band_active(dual_band_carrier):
        pos_ver = (
            seq_lens[:B].to(device=key.device, dtype=torch.int64)[:, None]
            - q_len
            + torch.arange(q_len, device=key.device, dtype=torch.int64)[None, :]
            + int(pos_offset)
        ).clamp_min(0)
        key_eff = _strip_dual_band_keys(
            key.reshape(B * q_len, Hk, D), pos_ver.reshape(B * q_len), dual_band_carrier
        ).reshape(B, q_len, Hk, D)
    k_rot, v_rot = _rotate_kv_pair(
        key_eff, value, R_k, R_v, work_dtype, absorbed_rv=absorbed_rv
    )
    tail_dt = (
        tail_kv_buf.dtype
        if tail_kv_buf is not None
        else (torch.float16 if key.dtype == torch.float16 else torch.bfloat16)
    )
    k_rot_bf16 = k_rot.to(tail_dt).contiguous()
    v_rot_bf16 = v_rot.to(tail_dt).contiguous()
    on_gpu = key.is_cuda or getattr(key, "is_xpu", False)
    if HAVE_TRITON and on_gpu and (D & (D - 1)) == 0:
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
        kv_bf16 = (
            tail_kv_buf if tail_kv_buf is not None else _kv_as_bf16_blocks(kv_cache)
        )
        has_sinks = (
            blk_to_sink is not None and sink_k is not None and sink_v is not None
        )
        b2s_p = blk_to_sink if has_sinks and blk_to_sink is not None else sl
        sk_p = sink_k if has_sinks and sink_k is not None else k_rot_bf16
        sv_p = sink_v if has_sinks and sink_v is not None else v_rot_bf16
        b2s_len = (
            int(blk_to_sink.numel()) if (has_sinks and blk_to_sink is not None) else 0
        )
        _manifold_tail_write_verify_kernel[(B * q_len, Hk)](
            k_rot_bf16,
            v_rot_bf16,
            bt,
            sl,
            b2s_p,
            sk_p,
            sv_p,
            kv_bf16,
            tbt,
            b2s_len,
            int(kv_bf16.shape[0]),
            k_rot_bf16.stride(0),
            k_rot_bf16.stride(1),
            k_rot_bf16.stride(2),
            v_rot_bf16.stride(0),
            v_rot_bf16.stride(1),
            v_rot_bf16.stride(2),
            bt.stride(0),
            sk_p.stride(0) if has_sinks else 0,
            sk_p.stride(1) if has_sinks else 0,
            sk_p.stride(2) if has_sinks else 0,
            kv_bf16.stride(0),
            2 * Hk * D,
            D,
            Q_LEN=q_len,
            TAIL_SUB_BLK_C=tail_sub_blk,
            HEAD_DIM=D,
            HAS_EXACT_SINKS=has_sinks,
            TOKS_PER_BLK=toks_per_blk,
            STRIDE_TBT=tbt.stride(0),
            HK_CONST=Hk,
        )
        return

    # Pure PyTorch CPU / fallback path
    for b in range(B):
        sl_b = int(seq_lens[b].item())
        past_b = sl_b - q_len
        if sl_b <= 0 or past_b < 0:
            continue
        tail_start = (past_b // tail_sub_blk) * tail_sub_blk
        slot0 = past_b - tail_start
        if slot0 + q_len <= 2 * tail_sub_blk:
            bp_tail_write_slice(
                kv_cache,
                tail_blk_table[b],
                slot0,
                k_rot_bf16[b],
                v_rot_bf16[b],
                toks_per_blk,
                tail_kv_buf=tail_kv_buf,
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
    tail_kv_buf: torch.Tensor | None = None,
    tail_sub_blk: int = TAIL_SUB_BLK,
    *,
    dual_band_carrier: object | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
) -> None:
    B, _, D = key.shape
    block_size, ss = kv_cache.shape[1], kv_cache.shape[3]
    if (
        tail_blk_table is None
        or B == 0
        or dc_subblock_size(block_size) < tail_sub_blk
        or block_size % tail_sub_blk != 0
    ):
        return
    if tail_kv_buf is not None:
        k_tail, toks_per_blk = 1, tail_sub_blk
    else:
        k_tail, toks_per_blk = compute_bp_tail_layout(
            block_size, ss, D, tail_sub_blk=tail_sub_blk
        )
    on_gpu = key.is_cuda or getattr(key, "is_xpu", False)
    if (
        k_tail <= 0
        or toks_per_blk <= 0
        or not (HAVE_TRITON and on_gpu and (D & (D - 1)) == 0)
    ):
        return
    work_dtype = (
        key.dtype if key.dtype in (torch.bfloat16, torch.float16) else torch.float32
    )
    key_eff = key
    if _is_dual_band_active(dual_band_carrier):
        pos_dec = (
            seq_lens[:B].to(device=key.device, dtype=torch.int64) - 1 + int(pos_offset)
        ).clamp_min(0)
        key_eff = _strip_dual_band_keys(key, pos_dec, dual_band_carrier)
    k_rot, v_rot = _rotate_kv_pair(
        key_eff, value, R_k, R_v, work_dtype, absorbed_rv=absorbed_rv
    )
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
        tail_kv_buf=tail_kv_buf,
        tail_sub_blk=tail_sub_blk,
    )


def manifold_tail_flush_subblock(
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    completed_seq_len: int,
    preset: ManifoldPreset,
    head_dim: int,
    tail_blk_row: torch.Tensor | None = None,
    tail_kv_buf: torch.Tensor | None = None,
    tail_sub_blk: int = TAIL_SUB_BLK,
) -> None:
    block_size, ss = kv_cache.shape[1], kv_cache.shape[3]
    if (
        tail_blk_row is None
        or completed_seq_len <= 0
        or (completed_seq_len & (tail_sub_blk - 1)) != 0
        or block_size % tail_sub_blk != 0
        or not HAVE_TRITON
        or not (kv_cache.is_cuda or getattr(kv_cache, "is_xpu", False))
        or (head_dim & (head_dim - 1)) != 0
    ):
        return
    if tail_kv_buf is not None:
        k_tail, toks_per_blk = 1, tail_sub_blk
    else:
        k_tail, toks_per_blk = compute_bp_tail_layout(
            block_size, ss, head_dim, tail_sub_blk=tail_sub_blk
        )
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
        tail_kv_buf=tail_kv_buf,
        tail_sub_blk=tail_sub_blk,
    )


class TwoPageCommitTailRing:
    """Two-stage commit `BlockPool` tail ring for speculative decode / MTP.

    Holds up to `2 * page_size` exact BF16 rotated tokens per request:
      - Stage 1 (`write_spec_candidates`): writes `q_len = K + 1 <= page_size`
        candidate tokens into slots `[rem .. rem + q_len)` WITHOUT flushing
        uncommitted pages.
      - Stage 2 (`commit_accepted` / `rollback`): on step `t+1`, flushes any
        completed page with `page_end <= accepted_len` once into quantized
        `kv_cache`, shifts surviving committed tokens from page 1 -> page 0,
        and discards rejected tokens in O(1) without ever polluting quantized
        pages or DC means.
    """

    def __init__(
        self,
        num_reqs: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int = ANCHOR_PAGE_SIZE,
        device: torch.device | str = "cpu",
    ) -> None:
        if page_size <= 0 or (page_size & (page_size - 1)) != 0:
            raise ValueError(f"page_size must be a power of two, got {page_size}")
        self.num_reqs = int(num_reqs)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.page_size = int(page_size)
        self.ring_cap = 2 * self.page_size
        self.device = torch.device(device)
        # Slot 0 is reserved (sentinel 0 = invalid); active requests occupy 1..num_reqs
        self.tail_kv_buf = torch.zeros(
            (self.num_reqs + 1, self.ring_cap * 2 * self.num_kv_heads * self.head_dim),
            device=self.device,
            dtype=torch.bfloat16,
        )
        self.tail_blk_table = torch.zeros(
            (self.num_reqs, 1), device=self.device, dtype=torch.int32
        )
        if self.num_reqs > 0:
            self.tail_blk_table[:, 0] = torch.arange(
                1, self.num_reqs + 1, device=self.device, dtype=torch.int32
            )
        self.committed_lens = [0] * self.num_reqs
        self.sealed_lens = [0] * self.num_reqs
        self.pending_lens = [0] * self.num_reqs
        self.flushed_pages: list[int] = []

    def _ring_view(self, req_idx: int) -> torch.Tensor:
        slot = int(self.tail_blk_table[req_idx, 0].item())
        return self.tail_kv_buf[slot].view(
            self.ring_cap, 2, self.num_kv_heads, self.head_dim
        )

    def write_spec_candidates(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        R_v: torch.Tensor,
        R_k: torch.Tensor | None = None,
        *,
        blk_to_sink: torch.Tensor | None = None,
        sink_k: torch.Tensor | None = None,
        sink_v: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Stage 1: write `[B, q_len, Hk, D]` speculative candidates (NEVER flushes)."""
        if key.ndim == 3:
            key = key.unsqueeze(1)
            value = value.unsqueeze(1)
        B, q_len, _, _ = key.shape
        if q_len > self.page_size:
            raise ValueError(
                f"q_len={q_len} exceeds 2-page commit ring page_size={self.page_size}"
            )
        seq_lens = torch.tensor(
            [self.committed_lens[b] + q_len for b in range(B)],
            device=key.device,
            dtype=torch.int32,
        )
        manifold_tail_write_verify(
            key=key,
            value=value,
            kv_cache=kv_cache,
            block_table=block_table[:B],
            seq_lens=seq_lens,
            R_v=R_v,
            R_k=R_k if R_k is not None else R_v,
            tail_blk_table=self.tail_blk_table[:B],
            blk_to_sink=blk_to_sink,
            sink_k=sink_k,
            sink_v=sink_v,
            tail_kv_buf=self.tail_kv_buf,
            tail_sub_blk=self.page_size,
        )
        for b in range(B):
            self.pending_lens[b] = self.committed_lens[b] + q_len
        return seq_lens

    def commit_accepted(
        self,
        req_idx: int,
        accepted_len: int,
        kv_cache: torch.Tensor,
        block_table_row: torch.Tensor,
        preset: ManifoldPreset,
        R_v: torch.Tensor,
        *,
        anchor_dc_slab: torch.Tensor | None = None,
    ) -> int:
        """Stage 2: commit `accepted_len`, flush completed pages once, O(1) rollback rest."""
        if accepted_len < self.sealed_lens[req_idx]:
            raise ValueError(
                f"accepted_len={accepted_len} < already sealed_len={self.sealed_lens[req_idx]}"
            )
        if accepted_len > self.pending_lens[req_idx]:
            raise ValueError(
                f"accepted_len={accepted_len} > pending_len={self.pending_lens[req_idx]}"
            )
        P = self.page_size
        ring = self._ring_view(req_idx)
        flushed = 0
        while self.sealed_lens[req_idx] + P <= accepted_len:
            page_start = self.sealed_lens[req_idx]
            k_page = ring[:P, 0].clone()
            v_page = ring[:P, 1].clone()
            if anchor_dc_slab is not None and P == ANCHOR_PAGE_SIZE:
                # Directly encode rotated page into anchor-page cache
                _anchor_page_encode_rotated(
                    k_page,
                    v_page,
                    kv_cache,
                    block_table_row,
                    page_start,
                    preset,
                    anchor_dc_slab,
                )
            else:
                blk_size = kv_cache.shape[1]
                blk_idx = page_start // blk_size
                off_in_blk = page_start % blk_size
                phys_blk = int(block_table_row[blk_idx].item())
                slots = torch.arange(
                    phys_blk * blk_size + off_in_blk,
                    phys_blk * blk_size + off_in_blk + P,
                    device=kv_cache.device,
                    dtype=torch.int64,
                )
                eye = torch.eye(self.head_dim, device=kv_cache.device, dtype=torch.float32)
                sink_mask = None
                if page_start == 0:
                    sink_mask = torch.zeros(P, device=kv_cache.device, dtype=torch.bool)
                    sink_mask[: min(NUM_EXACT_SINKS, P)] = True
                manifold_store(
                    k_page,
                    v_page,
                    kv_cache,
                    slots,
                    eye,
                    preset,
                    sink_token_mask=sink_mask,
                )
            self.sealed_lens[req_idx] += P
            self.flushed_pages.append(page_start // P)
            flushed += 1
            # Shift surviving accepted tokens from page 1 -> page 0 in O(1)
            surv = accepted_len - self.sealed_lens[req_idx]
            if surv > 0:
                ring[:surv].copy_(ring[P : P + surv])
        self.committed_lens[req_idx] = accepted_len
        self.pending_lens[req_idx] = accepted_len
        return flushed

    def rollback(self, req_idx: int) -> int:
        """O(1) rollback of all uncommitted speculative tokens back to `committed_lens`."""
        reverted = self.pending_lens[req_idx] - self.committed_lens[req_idx]
        self.pending_lens[req_idx] = self.committed_lens[req_idx]
        return reverted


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
    tail_kv_buf: torch.Tensor | None = None,
    tail_sub_blk: int = TAIL_SUB_BLK,
    tail_ring_pages: int = 1,
    anchor_dc_slab: torch.Tensor | None = None,
    anchor_macro_period: int = ANCHOR_MACRO_PERIOD,
    dual_band_ab: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
) -> torch.Tensor:
    B, q_len, Hq, D = q_rot.shape
    _, block_size, Hk, ss = kv_cache.shape
    num_kv_groups = Hq // Hk
    is_xpu = getattr(q_rot, "is_xpu", False)
    has_anchor_dc = anchor_dc_slab is not None
    sub_blk = block_size if has_anchor_dc else dc_subblock_size(block_size)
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
    m_act = q_len * num_kv_groups
    force_fp8 = os.environ.get("VLLM_MANIFOLD_FP8_MMA", "").strip() in (
        "1",
        "true",
        "yes",
    )
    can_fp8_hw = (
        _supports_fp8_mma(q_rot.device)
        and preset.k_bits in (2, 3, 4)
        and preset.v_bits in (2, 3, 4)
    )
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

    use_fp8_mma = want_fp8_mma and tile_t >= 32
    block_m = 32 if (use_fp8_mma and m_act >= 32) else 16
    num_m_tiles = (m_act + block_m - 1) // block_m
    write_lse = (ns > 1) or (sinks is not None)
    mid_o = torch.empty((B, q_len, Hq, ns, D), device=q_rot.device, dtype=torch.float32)
    mid_lse = (
        torch.empty((B, q_len, Hq, ns), device=q_rot.device, dtype=torch.float32)
        if write_lse
        else mid_o
    )
    if use_fp8_mma:
        cb_k = _get_decode_cb_fp8(preset.k_bits, preset.is_s4d_k, q_rot.device)
        cb_v = _get_decode_cb_fp8(preset.v_bits, preset.is_s4d_v, q_rot.device)
    else:
        cb_k = _get_decode_cb_fp16(preset.k_bits, preset.is_s4d_k, q_rot.device)
        cb_v = _get_decode_cb_fp16(preset.v_bits, preset.is_s4d_v, q_rot.device)

    has_sinks = (
        exact_sink_k is not None
        and exact_sink_v is not None
        and blk_to_sink is not None
        and sinks is None
    )
    sk_p = exact_sink_k if has_sinks and exact_sink_k is not None else q_rot
    sv_p = exact_sink_v if has_sinks and exact_sink_v is not None else q_rot
    b2s_p = blk_to_sink if has_sinks and blk_to_sink is not None else sl

    if tail_blk_table is not None and sub_blk == tail_sub_blk:
        if tail_kv_buf is not None:
            k_tail, toks_per_blk = 1, tail_ring_pages * tail_sub_blk
        else:
            k_tail, toks_per_blk = compute_bp_tail_layout(
                block_size,
                ss,
                D,
                tail_sub_blk=tail_sub_blk,
                tail_ring_pages=tail_ring_pages,
            )
    else:
        k_tail, toks_per_blk = (0, 1)
    has_tail = k_tail > 0 and toks_per_blk > 0 and tail_blk_table is not None
    if has_tail and tail_blk_table is not None:
        kv_bf16 = (
            tail_kv_buf if tail_kv_buf is not None else _kv_as_bf16_blocks(kv_cache)
        )
        tbt = (
            tail_blk_table
            if tail_blk_table.dtype == torch.int32 and tail_blk_table.is_contiguous()
            else tail_blk_table.to(torch.int32).contiguous()
        )
        t_ss, t_st, t_sh = kv_bf16.stride(0), 2 * Hk * D, D
        stride_tbt = tbt.stride(0)
        max_tbt_idx = min(max(0, k_tail - 1), max(0, tbt.shape[1] - 1))
        n_tail_blks = int(kv_bf16.shape[0])
    else:
        kv_bf16, tbt = q_rot, sl
        t_ss = t_st = t_sh = 0
        stride_tbt, max_tbt_idx = 8, 7
        n_tail_blks = 0
    b2s_len = int(blk_to_sink.numel()) if (has_sinks and blk_to_sink is not None) else 0
    adc_p = (
        anchor_dc_slab.contiguous()
        if (has_anchor_dc and anchor_dc_slab is not None)
        else q_rot
    )
    has_dual_band = dual_band_ab is not None
    if has_dual_band and dual_band_ab is not None:
        db_a_p, db_b_p, db_w_p = dual_band_ab
        stride_dbb, stride_dbq, stride_dbh = (
            db_a_p.stride(0),
            db_a_p.stride(1),
            db_a_p.stride(2),
        )
    else:
        db_a_p = db_b_p = db_w_p = q_rot
        stride_dbb = stride_dbq = stride_dbh = 0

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
        cb_k,
        cb_v,
        sk_p,
        sv_p,
        b2s_p,
        kv_bf16,
        tbt,
        adc_p,
        db_a_p,
        db_b_p,
        db_w_p,
        mid_o,
        mid_lse,
        scale,
        int(pos_offset),
        b2s_len,
        n_tail_blks,
        kv_cache.shape[0],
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
        adc_p.stride(0) if has_anchor_dc else 0,
        adc_p.stride(1) if has_anchor_dc else 0,
        adc_p.stride(2) if has_anchor_dc else 0,
        stride_dbb,
        stride_dbq,
        stride_dbh,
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
        K_BITS=preset.k_bits,
        V_BITS=preset.v_bits,
        NUM_SPLITS=ns,
        SLIDING_WINDOW=sw,
        TILE_T=tile_t,
        HAS_EXACT_SINKS=has_sinks,
        HAS_EXACT_TAIL=has_tail,
        TOKS_PER_BLK=toks_per_blk,
        STRIDE_TBT=stride_tbt,
        HK_CONST=Hk,
        MAX_TBT_IDX=max_tbt_idx,
        IS_S4D_K=preset.is_s4d_k,
        IS_S4D_V=preset.is_s4d_v,
        WRITE_LSE=write_lse,
        TAIL_SUB_BLK_C=tail_sub_blk,
        TAIL_RING_PAGES=tail_ring_pages,
        HAS_ANCHOR_DC=has_anchor_dc,
        ANCHOR_MACRO_MASK=max(0, int(anchor_macro_period) - 1),
        HAS_DUAL_BAND=has_dual_band,
        num_warps=4,
    )

    if ns == 1 and sinks is None:
        out_rot = mid_o.squeeze(3)
        if out_dtype in (torch.float16, torch.bfloat16):
            out_rot = out_rot.to(out_dtype)
    else:
        combine_dt = out_dtype if out_dtype in (torch.float16, torch.bfloat16) else torch.float32
        out_rot = torch.empty(
            (B, q_len, Hq, D), device=q_rot.device, dtype=combine_dt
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
    if absorbed_rv:
        return out_rot if out_rot.dtype == out_dtype else out_rot.to(out_dtype)
    rot_dt = out_dtype if out_dtype in (torch.float16, torch.bfloat16) else torch.float32
    R_vT = _cast_r_t(R_v, q_rot.device, rot_dt)
    res_out = torch.matmul(
        out_rot if out_rot.dtype == rot_dt else out_rot.to(rot_dt), R_vT
    )
    return res_out if res_out.dtype == out_dtype else res_out.to(out_dtype)


def manifold_paged_batched_verify_attention(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    scale: float,
    sliding_window: int | None = None,
    sinks: torch.Tensor | None = None,
    max_seq_len: int | None = None,
    R_q_mat: torch.Tensor | None = None,
    exact_sink_k: torch.Tensor | None = None,
    exact_sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    tail_blk_table: torch.Tensor | None = None,
    tail_kv_buf: torch.Tensor | None = None,
    tail_sub_blk: int = TAIL_SUB_BLK,
    tail_ring_pages: int = 2,
    anchor_dc_slab: torch.Tensor | None = None,
    anchor_macro_period: int = ANCHOR_MACRO_PERIOD,
    *,
    dual_band_carrier: object | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
) -> torch.Tensor:
    """Single batched `(B, q_len)` MTP / speculative verify attention under `UNIFORM_BATCH`.

    Replaces the per-request Python loop for `q_len <= 16` with ONE CUDA-graph-safe
    `_launch_splitk` launch (hitting `m_act >= 32` FP8-MMA naturally).
    """
    if query.ndim == 3:
        query = query.unsqueeze(0)
    B, q_len, Hq, D = query.shape
    if B == 0 or q_len == 0:
        return torch.zeros_like(query)
    _, block_size, Hk, ss = kv_cache.shape
    sw = (
        int(sliding_window)
        if (sliding_window is not None and sliding_window > 0)
        else 0
    )
    db_active = _is_dual_band_active(dual_band_carrier)
    db_triton_ok = (not db_active) or (int(getattr(dual_band_carrier, "num_fast_pairs", 0)) <= 16)
    on_gpu = query.is_cuda or getattr(query, "is_xpu", False)
    if (
        HAVE_TRITON
        and on_gpu
        and db_triton_ok
        and D >= 64
        and (D & (D - 1)) == 0
        and block_size % 16 == 0
    ):
        q_work_dt = (
            query.dtype
            if query.dtype in (torch.float16, torch.bfloat16)
            else torch.float32
        )
        R_q = _cast_r(
            R_q_mat if R_q_mat is not None else R_mat, query.device, q_work_dt
        )
        eff_max_seq = (
            max_seq_len
            if max_seq_len is not None
            else (
                int(seq_lens.max().item())
                if not _is_graph_capturing(query.device)
                else block_table.shape[1] * block_size
            )
        )
        db_ab = (
            _prepare_dual_band_q_ab(query, dual_band_carrier, scale)
            if db_active
            else None
        )
        return _launch_splitk(
            torch.matmul(
                query if query.dtype == q_work_dt else query.to(q_work_dt), R_q
            ),
            kv_cache,
            block_table,
            seq_lens,
            R_mat,
            preset,
            scale,
            sw,
            sinks,
            None,
            eff_max_seq,
            query.dtype,
            exact_sink_k=exact_sink_k,
            exact_sink_v=exact_sink_v,
            blk_to_sink=blk_to_sink,
            tail_blk_table=tail_blk_table,
            tail_kv_buf=tail_kv_buf,
            tail_sub_blk=tail_sub_blk,
            tail_ring_pages=tail_ring_pages,
            anchor_dc_slab=anchor_dc_slab,
            anchor_macro_period=anchor_macro_period,
            dual_band_ab=db_ab,
            pos_offset=pos_offset,
            absorbed_rv=absorbed_rv,
        )

    out = torch.zeros_like(query)
    for b in range(B):
        kv_len_b = int(seq_lens[b].item())
        if kv_len_b <= 0:
            continue
        out[b] = manifold_paged_verify_attention(
            query=query[b],
            kv_cache=kv_cache,
            block_table_row=block_table[b],
            kv_len=kv_len_b,
            R_mat=R_mat,
            preset=preset,
            scale=scale,
            sliding_window=sliding_window,
            sinks=sinks,
            seq_len_tensor=seq_lens[b : b + 1],
            R_q_mat=R_q_mat,
            exact_sink_k=exact_sink_k,
            exact_sink_v=exact_sink_v,
            blk_to_sink=blk_to_sink,
            tail_blk_table=tail_blk_table[b : b + 1] if tail_blk_table is not None else None,
            tail_kv_buf=tail_kv_buf,
            tail_sub_blk=tail_sub_blk,
            tail_ring_pages=tail_ring_pages,
            anchor_dc_slab=anchor_dc_slab,
            anchor_macro_period=anchor_macro_period,
            dual_band_carrier=dual_band_carrier,
            pos_offset=pos_offset,
            absorbed_rv=absorbed_rv,
        )
    return out


def _pytorch_chunked_causal_attention(
    query: torch.Tensor,
    q_rot: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    kv_len: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    scale: float,
    *,
    cached_len: int | None = None,
    k_cur_rot: torch.Tensor | None = None,
    v_cur_rot: torch.Tensor | None = None,
    sw: int = 0,
    sinks: torch.Tensor | None = None,
    eff_sk: torch.Tensor | None = None,
    eff_sv: torch.Tensor | None = None,
    eff_b2s: torch.Tensor | None = None,
    tail_blk_row: torch.Tensor | None = None,
    tail_kv_buf: torch.Tensor | None = None,
    tail_sub_blk: int = TAIL_SUB_BLK,
    tail_ring_pages: int = 1,
    anchor_dc_slab: torch.Tensor | None = None,
    anchor_macro_period: int = ANCHOR_MACRO_PERIOD,
    dual_band_carrier: object | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
    slab_tokens: int | None = None,
) -> torch.Tensor:
    """Bounded-memory online-softmax chunk-and-merge attention over compressed history slabs.

    Never materializes full `kv_len` (e.g. 1M ctx) in BF16/FP32: each slab is strictly capped
    to `<= resolve_dequant_slab_tokens(...)` (`<= 4096` tokens) and merged via exact online
    softmax `(m, l, acc)` in FP32.
    """
    q_len, Hq, D = query.shape
    if q_len <= 0 or kv_len <= 0:
        return torch.zeros_like(query)
    _, block_size, Hk, ss = kv_cache.shape
    num_kv_groups = Hq // Hk
    dev = query.device
    hist_len = kv_len if cached_len is None else max(0, min(int(cached_len), kv_len))
    q_start_pos = kv_len - q_len
    slab = resolve_dequant_slab_tokens(block_size=block_size, requested=slab_tokens)
    q_chunk = 256
    db_active = _is_dual_band_active(dual_band_carrier)

    # Pre-check exact tail window inside [0, hist_len)
    tail_lo, tail_hi = 0, 0
    tail_sub_base = 0
    tail_t_row: torch.Tensor | None = None
    tail_toks_per_blk = 0
    eff_sub = block_size if anchor_dc_slab is not None else dc_subblock_size(block_size)
    if tail_blk_row is not None and eff_sub == tail_sub_blk and hist_len > 0:
        t_row = tail_blk_row.reshape(-1)
        if tail_kv_buf is not None:
            k_tail, toks_per_blk = 1, tail_ring_pages * tail_sub_blk
        else:
            k_tail, toks_per_blk = compute_bp_tail_layout(
                block_size,
                ss,
                D,
                tail_sub_blk=tail_sub_blk,
                tail_ring_pages=tail_ring_pages,
            )
        if k_tail > 0 and toks_per_blk > 0 and t_row.numel() > 0 and int(t_row[0].item()) > 0:
            if k_cur_rot is None and tail_ring_pages > 1 and q_len > 1:
                past_len = max(0, hist_len - q_len)
                cur_sub = past_len // tail_sub_blk
                t_start = cur_sub * tail_sub_blk
                t_rem = hist_len - t_start
                use_t = 0 < t_rem <= tail_ring_pages * tail_sub_blk
            else:
                cur_sub = (hist_len - 1) // tail_sub_blk
                t_start = cur_sub * tail_sub_blk
                t_rem = hist_len - t_start
                use_t = t_rem < tail_sub_blk
            if use_t:
                has_seq_sink = False
                if (
                    cur_sub == 0
                    and eff_sk is not None
                    and eff_sv is not None
                    and eff_b2s is not None
                    and block_table_row.numel() > 0
                ):
                    blk0 = int(block_table_row[0].item())
                    if 0 <= blk0 < eff_b2s.numel() and int(eff_b2s[blk0].item()) >= 0:
                        has_seq_sink = True
                c0 = 4 if has_seq_sink else 0
                if t_rem > c0:
                    tail_lo = t_start + c0
                    tail_hi = hist_len
                    tail_sub_base = t_start
                    tail_t_row = t_row
                    tail_toks_per_blk = toks_per_blk

    kv_start_global = max(0, q_start_pos - sw + 1) if sw > 0 else 0
    if sinks is not None:
        m_all = (
            sinks.to(device=dev, dtype=torch.float32)
            .view(Hq, 1)
            .expand(Hq, q_len)
            .clone()
        )
        l_all = torch.ones((Hq, q_len), device=dev, dtype=torch.float32)
    else:
        m_all = torch.full((Hq, q_len), float("-inf"), device=dev, dtype=torch.float32)
        l_all = torch.zeros((Hq, q_len), device=dev, dtype=torch.float32)
    acc_all = torch.zeros((Hq, q_len, D), device=dev, dtype=torch.float32)
    q_rot_h = q_rot.float().transpose(0, 1)  # [Hq, q_len, D]
    q_pos_all = torch.arange(q_start_pos, kv_len, device=dev)

    for ks in range(kv_start_global, kv_len, slab):
        ke = min(ks + slab, kv_len)
        h_hi = min(ke, hist_len)
        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        if ks < h_hi:
            if anchor_dc_slab is not None:
                kh_s, vh_s = manifold_anchor_page_dequant_slice(
                    kv_cache,
                    block_table_row,
                    ks,
                    h_hi,
                    D,
                    R_mat,
                    preset,
                    anchor_dc_slab,
                    out_dtype=torch.float32,
                    sink_k=eff_sk,
                    sink_v=eff_sv,
                    blk_to_sink=eff_b2s,
                    rotated_space=True,
                    macro_period=anchor_macro_period,
                )
            else:
                kh_s, vh_s = manifold_dequant_kv_slice(
                    kv_cache,
                    block_table_row,
                    ks,
                    h_hi,
                    D,
                    R_mat,
                    preset,
                    out_dtype=torch.float32,
                    sink_k=eff_sk,
                    sink_v=eff_sv,
                    blk_to_sink=eff_b2s,
                    rotated_space=True,
                )
            if tail_t_row is not None and h_hi > tail_lo and ks < tail_hi:
                ov_lo = max(ks, tail_lo)
                ov_hi = min(h_hi, tail_hi)
                r0 = ov_lo - tail_sub_base
                r1 = ov_hi - tail_sub_base
                kt = torch.empty((r1 - r0, Hk, D), device=dev, dtype=torch.bfloat16)
                vt = torch.empty_like(kt)
                if bp_tail_read_slice(
                    kv_cache,
                    tail_t_row,
                    r0,
                    r1,
                    kt,
                    vt,
                    tail_toks_per_blk,
                    tail_kv_buf=tail_kv_buf,
                ):
                    kh_s[ov_lo - ks : ov_hi - ks] = kt.float()
                    vh_s[ov_lo - ks : ov_hi - ks] = vt.float()
            k_parts.append(kh_s)
            v_parts.append(vh_s)
        c_lo = max(ks, hist_len)
        if c_lo < ke and k_cur_rot is not None and v_cur_rot is not None:
            k_parts.append(k_cur_rot[c_lo - hist_len : ke - hist_len].float())
            v_parts.append(v_cur_rot[c_lo - hist_len : ke - hist_len].float())
        if not k_parts:
            continue
        k_slab = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=0)
        v_slab = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=0)
        kh = k_slab.transpose(0, 1).repeat_interleave(num_kv_groups, dim=0)
        vh = v_slab.transpose(0, 1).repeat_interleave(num_kv_groups, dim=0)
        k_pos = torch.arange(ks, ke, device=dev)

        for qs in range(0, q_len, q_chunk):
            qe = min(qs + q_chunk, q_len)
            if q_start_pos + qe - 1 < ks:
                continue
            if sw > 0 and (ke - 1) < (q_start_pos + qs - sw + 1):
                continue
            logits = torch.bmm(q_rot_h[:, qs:qe, :], kh.transpose(1, 2)) * scale
            if db_active and dual_band_carrier is not None:
                dz_db = dual_band_carrier_logit_addback_heads(
                    query[qs:qe], dual_band_carrier, int(pos_offset) + ks, ke - ks
                ).transpose(0, 1)
                logits = logits + dz_db * scale
            if not (sw <= 0 and (ke - 1) <= (q_start_pos + qs)):
                q_pos = q_pos_all[qs:qe]
                mask = k_pos[None, :] <= q_pos[:, None]
                if sw > 0:
                    mask = mask & (k_pos[None, :] >= (q_pos[:, None] - sw + 1))
                logits = logits.masked_fill(~mask.unsqueeze(0), float("-inf"))
            m_i = m_all[:, qs:qe]
            m_new = torch.maximum(m_i, logits.amax(dim=-1))
            fin = torch.isfinite(m_new)
            alpha = torch.where(fin, torch.exp(m_i - m_new), torch.zeros_like(m_i))
            p = torch.where(
                fin.unsqueeze(-1),
                torch.exp(logits - m_new.unsqueeze(-1)),
                torch.zeros_like(logits),
            )
            l_all[:, qs:qe] = l_all[:, qs:qe] * alpha + p.sum(dim=-1)
            acc_all[:, qs:qe, :] = (
                acc_all[:, qs:qe, :] * alpha.unsqueeze(-1) + torch.bmm(p, vh)
            )
            m_all[:, qs:qe] = m_new

    ob_rot = (acc_all / l_all.clamp(min=1e-12).unsqueeze(-1)).transpose(0, 1)
    if absorbed_rv:
        return ob_rot.to(query.dtype)
    return torch.matmul(ob_rot, _cast_r_t(R_mat, dev, torch.float32)).to(query.dtype)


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
    tail_kv_buf: torch.Tensor | None = None,
    tail_sub_blk: int = TAIL_SUB_BLK,
    tail_ring_pages: int = 1,
    anchor_dc_slab: torch.Tensor | None = None,
    anchor_macro_period: int = ANCHOR_MACRO_PERIOD,
    *,
    dual_band_carrier: object | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
) -> torch.Tensor:
    q_len, Hq, D = query.shape
    _, block_size, Hk, ss = kv_cache.shape
    sw = (
        int(sliding_window)
        if (sliding_window is not None and sliding_window > 0)
        else 0
    )
    db_active = _is_dual_band_active(dual_band_carrier)
    db_triton_ok = (not db_active) or (int(getattr(dual_band_carrier, "num_fast_pairs", 0)) <= 16)
    on_gpu = query.is_cuda or getattr(query, "is_xpu", False)
    if (
        HAVE_TRITON
        and on_gpu
        and db_triton_ok
        and D >= 64
        and (D & (D - 1)) == 0
        and block_size % 16 == 0
    ):
        q_work_dt = (
            query.dtype
            if query.dtype in (torch.float16, torch.bfloat16)
            else torch.float32
        )
        R_q = _cast_r(
            R_q_mat if R_q_mat is not None else R_mat, query.device, q_work_dt
        )
        sl = (
            seq_len_tensor
            if seq_len_tensor is not None
            else torch.tensor([kv_len], device=query.device, dtype=torch.int32)
        )
        db_ab = (
            _prepare_dual_band_q_ab(query.unsqueeze(0), dual_band_carrier, scale)
            if db_active
            else None
        )
        return _launch_splitk(
            torch.matmul(
                query if query.dtype == q_work_dt else query.to(q_work_dt), R_q
            ).unsqueeze(0),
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
            tail_kv_buf=tail_kv_buf,
            tail_sub_blk=tail_sub_blk,
            tail_ring_pages=tail_ring_pages,
            anchor_dc_slab=anchor_dc_slab,
            anchor_macro_period=anchor_macro_period,
            dual_band_ab=db_ab,
            pos_offset=pos_offset,
            absorbed_rv=absorbed_rv,
        ).squeeze(0)

    # PyTorch fallback for CPU / non-Triton / D < 64 (bounded-slab online-softmax)
    if kv_len <= 0 or q_len <= 0:
        return torch.zeros_like(query)
    R_v = _cast_r(R_mat, query.device, torch.float32)
    R_q = (
        _cast_r(R_q_mat, query.device, torch.float32) if R_q_mat is not None else R_v
    )
    eff_sk = exact_sink_k if sinks is None else None
    eff_sv = exact_sink_v if sinks is None else None
    eff_b2s = blk_to_sink if sinks is None else None
    t_row = (
        tail_blk_table[0]
        if (tail_blk_table is not None and tail_blk_table.ndim == 2)
        else tail_blk_table
    )
    q_rot = torch.matmul(query.float(), R_q)
    return _pytorch_chunked_causal_attention(
        query=query,
        q_rot=q_rot,
        kv_cache=kv_cache,
        block_table_row=block_table_row,
        kv_len=kv_len,
        R_mat=R_mat,
        preset=preset,
        scale=scale,
        cached_len=kv_len,
        sw=sw,
        sinks=sinks,
        eff_sk=eff_sk,
        eff_sv=eff_sv,
        eff_b2s=eff_b2s,
        tail_blk_row=t_row,
        tail_kv_buf=tail_kv_buf,
        tail_sub_blk=tail_sub_blk,
        tail_ring_pages=tail_ring_pages,
        anchor_dc_slab=anchor_dc_slab,
        anchor_macro_period=anchor_macro_period,
        dual_band_carrier=dual_band_carrier,
        pos_offset=pos_offset,
        absorbed_rv=absorbed_rv,
    )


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
    tail_kv_buf: torch.Tensor | None = None,
    tail_sub_blk: int = TAIL_SUB_BLK,
    anchor_dc_slab: torch.Tensor | None = None,
    anchor_macro_period: int = ANCHOR_MACRO_PERIOD,
    *,
    dual_band_carrier: object | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
) -> torch.Tensor:
    B, Hq, D = query.shape
    if B == 0:
        res = torch.zeros_like(query)
        if out is not None:
            out.copy_(res)
            return out
        return res
    _, block_size, Hk, ss = kv_cache.shape
    num_kv_groups = Hq // Hk
    sw = (
        int(sliding_window)
        if (sliding_window is not None and sliding_window > 0)
        else 0
    )
    db_active = _is_dual_band_active(dual_band_carrier)
    db_triton_ok = (not db_active) or (int(getattr(dual_band_carrier, "num_fast_pairs", 0)) <= 16)
    on_gpu = query.is_cuda or getattr(query, "is_xpu", False)
    if (
        HAVE_TRITON
        and on_gpu
        and db_triton_ok
        and (D & (D - 1)) == 0
        and (block_size % 16 == 0)
        and D >= 64
    ):
        q_work_dt = (
            query.dtype
            if query.dtype in (torch.float16, torch.bfloat16)
            else torch.float32
        )
        R_q = _cast_r(
            R_q_mat if R_q_mat is not None else R_mat, query.device, q_work_dt
        )
        db_ab = (
            _prepare_dual_band_q_ab(query.unsqueeze(1), dual_band_carrier, scale)
            if db_active
            else None
        )
        res = _launch_splitk(
            torch.matmul(
                query if query.dtype == q_work_dt else query.to(q_work_dt), R_q
            ).unsqueeze(1),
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
            tail_kv_buf=tail_kv_buf,
            tail_sub_blk=tail_sub_blk,
            tail_ring_pages=1,
            anchor_dc_slab=anchor_dc_slab,
            anchor_macro_period=anchor_macro_period,
            dual_band_ab=db_ab,
            pos_offset=pos_offset,
            absorbed_rv=absorbed_rv,
        ).squeeze(1)
    else:
        R_v = _cast_r(R_mat, query.device, torch.float32)
        R_q = (
            _cast_r(R_q_mat, query.device, torch.float32)
            if R_q_mat is not None
            else R_v
        )
        eff_sk = exact_sink_k if sinks is None else None
        eff_sv = exact_sink_v if sinks is None else None
        eff_b2s = blk_to_sink if sinks is None else None
        # Single batched 3D query rotation (matches GPU Triton path & avoids B per-req matmuls)
        q_rot_all = torch.matmul(query.float(), R_q)
        res = torch.zeros((B, Hq, D), device=query.device, dtype=query.dtype)
        for b in range(B):
            L = int(seq_lens[b].item())
            if L <= 0:
                continue
            res[b] = _pytorch_chunked_causal_attention(
                query=query[b : b + 1],
                q_rot=q_rot_all[b : b + 1],
                kv_cache=kv_cache,
                block_table_row=block_table[b],
                kv_len=L,
                R_mat=R_mat,
                preset=preset,
                scale=scale,
                cached_len=L,
                sw=sw,
                sinks=sinks,
                eff_sk=eff_sk,
                eff_sv=eff_sv,
                eff_b2s=eff_b2s,
                tail_blk_row=(tail_blk_table[b] if tail_blk_table is not None else None),
                tail_kv_buf=tail_kv_buf,
                tail_sub_blk=tail_sub_blk,
                tail_ring_pages=1,
                anchor_dc_slab=anchor_dc_slab,
                anchor_macro_period=anchor_macro_period,
                dual_band_carrier=dual_band_carrier,
                pos_offset=pos_offset,
                absorbed_rv=absorbed_rv,
            ).squeeze(0)
    if out is not None:
        out.copy_(res)
        return out
    return res


def manifold_paged_compressed_prefill_attention(
    query: torch.Tensor,
    key_cur: torch.Tensor,
    value_cur: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    kv_len: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    scale: float,
    *,
    sliding_window: int | None = None,
    sinks: torch.Tensor | None = None,
    R_q_mat: torch.Tensor | None = None,
    R_k_mat: torch.Tensor | None = None,
    exact_sink_k: torch.Tensor | None = None,
    exact_sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    tail_blk_row: torch.Tensor | None = None,
    tail_kv_buf: torch.Tensor | None = None,
    tail_sub_blk: int = TAIL_SUB_BLK,
    anchor_dc_slab: torch.Tensor | None = None,
    anchor_macro_period: int = ANCHOR_MACRO_PERIOD,
    prefill_rot: tuple[torch.Tensor, torch.Tensor] | None = None,
    dual_band_carrier: object | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
) -> torch.Tensor:
    """Direct compressed-history prefill/append attention (zero BF16 HBM scratch unpack).

    Attends `[q_len, Hq, D]` directly over compressed paged history `[0..cached_len)`
    plus current chunk `[cached_len..kv_len)` with clean PyTorch fallback if unsupported.
    """
    q_len, Hq, D = query.shape
    if q_len <= 0 or kv_len <= 0:
        return torch.zeros_like(query)
    cached_len = max(0, kv_len - q_len)
    _, block_size, Hk, ss = kv_cache.shape
    num_kv_groups = Hq // Hk
    sw = (
        int(sliding_window)
        if (sliding_window is not None and sliding_window > 0)
        else 0
    )
    db_active = _is_dual_band_active(dual_band_carrier)
    db_triton_ok = (not db_active) or (int(getattr(dual_band_carrier, "num_fast_pairs", 0)) <= 16)
    on_gpu = query.is_cuda or getattr(query, "is_xpu", False)
    R_q = _cast_r(
        R_q_mat if R_q_mat is not None else R_mat, query.device, torch.float32
    )
    R_k_eff = R_k_mat if R_k_mat is not None else R_mat
    R_vT = _cast_r_t(R_mat, query.device, torch.float32)

    if prefill_rot is not None:
        k_cur_rot = prefill_rot[0].to(device=query.device, dtype=torch.float16).contiguous()
        v_cur_rot = prefill_rot[1].to(device=query.device, dtype=torch.float16).contiguous()
    else:
        key_cur_eff = key_cur
        if db_active:
            cur_pos = torch.arange(
                cached_len + int(pos_offset),
                cached_len + int(pos_offset) + q_len,
                device=key_cur.device,
                dtype=torch.int64,
            )
            key_cur_eff = _strip_dual_band_keys(key_cur, cur_pos, dual_band_carrier)
        k_r, v_r = _rotate_kv_pair(
            key_cur_eff, value_cur, R_k_eff, R_mat, torch.float32, absorbed_rv=absorbed_rv
        )
        k_cur_rot = k_r.to(torch.float16).contiguous()
        v_cur_rot = v_r.to(torch.float16).contiguous()

    if (
        HAVE_TRITON
        and on_gpu
        and db_triton_ok
        and D >= 64
        and (D & (D - 1)) == 0
        and block_size % 16 == 0
    ):
        has_anchor_dc = anchor_dc_slab is not None
        sub_blk = block_size if has_anchor_dc else dc_subblock_size(block_size)
        kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
        bt = (
            block_table_row
            if block_table_row.dtype == torch.int32 and block_table_row.is_contiguous()
            else block_table_row.to(torch.int32).contiguous()
        )
        q_rot = torch.matmul(query.float(), R_q).to(torch.float16).contiguous()
        out_rot = torch.empty((q_len, Hq, D), device=query.device, dtype=torch.float32)
        cb_k = _get_decode_cb_fp16(preset.k_bits, preset.is_s4d_k, query.device)
        cb_v = _get_decode_cb_fp16(preset.v_bits, preset.is_s4d_v, query.device)
        has_exact_sinks = (
            exact_sink_k is not None
            and exact_sink_v is not None
            and blk_to_sink is not None
            and sinks is None
        )
        sk_p = exact_sink_k if has_exact_sinks and exact_sink_k is not None else q_rot
        sv_p = exact_sink_v if has_exact_sinks and exact_sink_v is not None else q_rot
        b2s_p = blk_to_sink if has_exact_sinks and blk_to_sink is not None else bt
        b2s_len = (
            int(blk_to_sink.numel())
            if (has_exact_sinks and blk_to_sink is not None)
            else 0
        )
        if tail_blk_row is not None and sub_blk == tail_sub_blk:
            if tail_kv_buf is not None:
                k_tail, toks_per_blk = 1, tail_sub_blk
            else:
                k_tail, toks_per_blk = compute_bp_tail_layout(
                    block_size, ss, D, tail_sub_blk=tail_sub_blk
                )
        else:
            k_tail, toks_per_blk = (0, 1)
        has_tail = k_tail > 0 and toks_per_blk > 0 and tail_blk_row is not None
        if has_tail and tail_blk_row is not None:
            kv_bf16 = (
                tail_kv_buf if tail_kv_buf is not None else _kv_as_bf16_blocks(kv_cache)
            )
            tbr = (
                tail_blk_row.reshape(-1)
                if tail_blk_row.dtype == torch.int32 and tail_blk_row.is_contiguous()
                else tail_blk_row.reshape(-1).to(torch.int32).contiguous()
            )
            t_ss, t_st, t_sh = kv_bf16.stride(0), 2 * Hk * D, D
            max_tbt_idx = min(max(0, k_tail - 1), max(0, tbr.numel() - 1))
            n_tail_blks = int(kv_bf16.shape[0])
        else:
            kv_bf16, tbr = q_rot, bt
            t_ss = t_st = t_sh = 0
            max_tbt_idx = 0
            n_tail_blks = 0
        adc_p = (
            anchor_dc_slab.contiguous()
            if (has_anchor_dc and anchor_dc_slab is not None)
            else q_rot
        )
        db_ab_p = (
            _prepare_dual_band_q_ab(query, dual_band_carrier, scale)
            if db_active
            else None
        )
        has_dual_band_p = db_ab_p is not None
        if has_dual_band_p and db_ab_p is not None:
            db_a_p, db_b_p, db_w_p = db_ab_p
            stride_dbq, stride_dbh = db_a_p.stride(0), db_a_p.stride(1)
        else:
            db_a_p = db_b_p = db_w_p = q_rot
            stride_dbq = stride_dbh = 0
        s_ptr = (
            sinks.to(device=query.device, dtype=torch.float32).contiguous()
            if sinks is not None
            else out_rot
        )
        q_tile = 16
        tile_t = min(sub_blk, 16 if D >= 256 else 32)
        grid = ((q_len + q_tile - 1) // q_tile, Hq)
        _manifold_compressed_prefill_kernel[grid](
            q_rot,
            k_cur_rot,
            v_cur_rot,
            kv_sub4d,
            bt,
            cb_k,
            cb_v,
            sk_p,
            sv_p,
            b2s_p,
            kv_bf16,
            tbr,
            adc_p,
            db_a_p,
            db_b_p,
            db_w_p,
            s_ptr,
            out_rot,
            scale,
            int(pos_offset),
            q_len,
            cached_len,
            b2s_len,
            n_tail_blks,
            kv_cache.shape[0],
            q_rot.stride(0),
            q_rot.stride(1),
            k_cur_rot.stride(0),
            k_cur_rot.stride(1),
            v_cur_rot.stride(0),
            v_cur_rot.stride(1),
            kv_sub4d.stride(0),
            kv_sub4d.stride(1),
            kv_sub4d.stride(2),
            sk_p.stride(0) if has_exact_sinks else 0,
            sk_p.stride(1) if has_exact_sinks else 0,
            sk_p.stride(2) if has_exact_sinks else 0,
            t_ss,
            t_st,
            t_sh,
            adc_p.stride(0) if has_anchor_dc else 0,
            adc_p.stride(1) if has_anchor_dc else 0,
            adc_p.stride(2) if has_anchor_dc else 0,
            stride_dbq,
            stride_dbh,
            out_rot.stride(0),
            out_rot.stride(1),
            NUM_KV_GROUPS=num_kv_groups,
            Q_TILE=q_tile,
            BLOCK_SIZE=block_size,
            SUB_BLK=sub_blk,
            HEAD_DIM=D,
            K_BITS=preset.k_bits,
            V_BITS=preset.v_bits,
            SLIDING_WINDOW=sw,
            TILE_T=tile_t,
            HAS_EXACT_SINKS=has_exact_sinks,
            HAS_ATTN_SINKS=sinks is not None,
            HAS_EXACT_TAIL=has_tail,
            TOKS_PER_BLK=toks_per_blk,
            STRIDE_TBT=max(1, tbr.numel()),
            HK_CONST=Hk,
            MAX_TBT_IDX=max_tbt_idx,
            IS_S4D_K=preset.is_s4d_k,
            IS_S4D_V=preset.is_s4d_v,
            TAIL_SUB_BLK_C=tail_sub_blk,
            HAS_ANCHOR_DC=has_anchor_dc,
            ANCHOR_MACRO_MASK=max(0, int(anchor_macro_period) - 1),
            HAS_DUAL_BAND=has_dual_band_p,
            num_warps=4,
        )
        if absorbed_rv:
            return out_rot.to(query.dtype)
        return torch.matmul(out_rot, R_vT).to(query.dtype)

    # Exact PyTorch bounded-slab online-softmax fallback for CPU / unsupported shapes
    eff_sk = exact_sink_k if sinks is None else None
    eff_sv = exact_sink_v if sinks is None else None
    eff_b2s = blk_to_sink if sinks is None else None
    q_rot = torch.matmul(query.float(), R_q)
    return _pytorch_chunked_causal_attention(
        query=query,
        q_rot=q_rot,
        kv_cache=kv_cache,
        block_table_row=block_table_row,
        kv_len=kv_len,
        R_mat=R_mat,
        preset=preset,
        scale=scale,
        cached_len=cached_len,
        k_cur_rot=k_cur_rot,
        v_cur_rot=v_cur_rot,
        sw=sw,
        sinks=sinks,
        eff_sk=eff_sk,
        eff_sv=eff_sv,
        eff_b2s=eff_b2s,
        tail_blk_row=tail_blk_row,
        tail_kv_buf=tail_kv_buf,
        tail_sub_blk=tail_sub_blk,
        tail_ring_pages=1,
        anchor_dc_slab=anchor_dc_slab,
        anchor_macro_period=anchor_macro_period,
        dual_band_carrier=dual_band_carrier,
        pos_offset=pos_offset,
        absorbed_rv=absorbed_rv,
    )


def _anchor_page_encode_rotated(
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    start_pos: int,
    preset: ManifoldPreset,
    anchor_dc_slab: torch.Tensor,
    *,
    macro_period: int = ANCHOR_MACRO_PERIOD,
) -> None:
    """Encode already-rotated `[N, Hk, D]` K/V into `P=16` Causal Anchor-Pages."""
    N, Hk, D = k_rot.shape
    if N <= 0:
        return
    page_size = kv_cache.shape[1]
    layout = anchor_page_layout(D, preset, page_size=page_size)
    kp, vp = (D * preset.k_bits) // 8, (D * preset.v_bits) // 8
    kv_sub4d = as_planar_subblocks(kv_cache, page_size)
    k0, v0 = layout["k_codes"][0], layout["v_codes"][0]
    ksc0, vsc0 = layout["k_sc"][0], layout["v_sc"][0]

    cur = 0
    while cur < N:
        abs_pos = start_pos + cur
        blk_idx = abs_pos // page_size
        off_in_page = abs_pos % page_size
        take = min(N - cur, page_size - off_in_page)
        if blk_idx >= block_table_row.shape[0]:
            break
        phys_blk = int(block_table_row[blk_idx].item())
        anc_idx = (blk_idx // macro_period) * macro_period
        phys_anc = int(block_table_row[anc_idx].item())
        if phys_blk < 0 or phys_blk >= kv_cache.shape[0] or phys_anc < 0 or phys_anc >= anchor_dc_slab.shape[0]:
            break
        kf = k_rot[cur : cur + take].float()
        vf = v_rot[cur : cur + take].float()

        is_anchor = (blk_idx % macro_period) == 0
        if is_anchor and off_in_page == 0 and take == page_size:
            if blk_idx == 0 and page_size > NUM_EXACT_SINKS:
                k_src = kf[NUM_EXACT_SINKS:]
                v_src = vf[NUM_EXACT_SINKS:]
            else:
                k_src = kf
                v_src = vf
            k_mu = (
                torch.nan_to_num(k_src.mean(dim=0), nan=0.0, posinf=65504.0, neginf=-65504.0)
                .clamp(-65504.0, 65504.0)
                .to(torch.float16)
            )
            v_mu = (
                torch.nan_to_num(v_src.mean(dim=0), nan=0.0, posinf=65504.0, neginf=-65504.0)
                .clamp(-65504.0, 65504.0)
                .to(torch.float16)
            )
            anchor_dc_slab[phys_anc, :, 0, :].copy_(k_mu)
            anchor_dc_slab[phys_anc, :, 1, :].copy_(v_mu)

        k_mu_f = anchor_dc_slab[phys_anc, :, 0, :].float()
        v_mu_f = anchor_dc_slab[phys_anc, :, 1, :].float()
        kd = kf - k_mu_f.unsqueeze(0)
        vd = vf - v_mu_f.unsqueeze(0)
        gk = (kd.square().sum(dim=-1) < kf.square().sum(dim=-1)).to(torch.uint8)
        gv = (vd.square().sum(dim=-1) < vf.square().sum(dim=-1)).to(torch.uint8)
        k_res = torch.where(gk.unsqueeze(-1).bool(), kd, kf)
        v_res = torch.where(gv.unsqueeze(-1).bool(), vd, vf)
        k_codes, k_sc_b = _quantize_rotated_tensor_cpu(
            k_res, preset.k_bits, preset, gate=gk, is_value=False
        )
        v_codes, v_sc_b = _quantize_rotated_tensor_cpu(
            v_res, preset.v_bits, preset, gate=gv, is_value=True
        )
        ot_s = off_in_page
        ot_e = off_in_page + take
        kv_sub4d[phys_blk, 0, :, k0 + ot_s * kp : k0 + ot_e * kp] = (
            k_codes.transpose(0, 1).reshape(Hk, take * kp)
        )
        kv_sub4d[phys_blk, 0, :, v0 + ot_s * vp : v0 + ot_e * vp] = (
            v_codes.transpose(0, 1).reshape(Hk, take * vp)
        )
        kv_sub4d[phys_blk, 0, :, ksc0 + ot_s * 2 : ksc0 + ot_e * 2] = (
            k_sc_b.transpose(0, 1).reshape(Hk, take * 2)
        )
        kv_sub4d[phys_blk, 0, :, vsc0 + ot_s * 2 : vsc0 + ot_e * 2] = (
            v_sc_b.transpose(0, 1).reshape(Hk, take * 2)
        )
        cur += take


def manifold_anchor_page_store_batch(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    phys_ancs: torch.Tensor | None,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    anchor_dc_slab: torch.Tensor,
    *,
    R_k_mat: torch.Tensor | None = None,
    dual_band_carrier: object | None = None,
    positions: torch.Tensor | None = None,
    absorbed_rv: bool = False,
    block_table: torch.Tensor | None = None,
    seq_lens: torch.Tensor | None = None,
    q_len: int = 1,
    macro_period: int = ANCHOR_MACRO_PERIOD,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused zero-host-sync GPU batch store for `P=16` Causal Anchor-Page decode &
    speculative verify (`1 <= q_len <= 16`): 1 native-dtype `_rotate_kv_pair` +
    1 fused `_manifold_anchor_store_planar_kernel` (0 intermediate HBM buffers!)."""
    N, Hk, D = key.shape
    if N <= 0:
        return key, value
    num_blocks, page_size, _, _ = kv_cache.shape
    work_dtype = (
        key.dtype if key.dtype in (torch.float16, torch.bfloat16) else torch.float32
    )
    key_eff = (
        _strip_dual_band_keys(key, positions, dual_band_carrier)
        if (_is_dual_band_active(dual_band_carrier) and positions is not None)
        else key
    )
    R_k_eff = R_k_mat if R_k_mat is not None else R_mat
    k_rot, v_rot = _rotate_kv_pair(
        key_eff, value, R_k_eff, R_mat, work_dtype, absorbed_rv=absorbed_rv
    )
    sm = (
        slot_mapping
        if slot_mapping.dtype == torch.int64 and slot_mapping.is_contiguous()
        else slot_mapping.to(torch.int64).contiguous()
    )
    kv_sub4d = as_planar_subblocks(kv_cache, page_size)
    on_gpu = key.is_cuda or getattr(key, "is_xpu", False)
    if HAVE_TRITON and on_gpu and (D & (D - 1)) == 0:
        # Single-launch fused Triton P=16 Anchor-Page store (zero intermediate allocations,
        # zero host syncs, 100% CUDA-graph capture & replay safe!).
        adc = anchor_dc_slab if anchor_dc_slab.is_contiguous() else anchor_dc_slab.contiguous()
        cb_k, thr_k = _get_encode_cb_thr(preset.k_bits, preset.is_s4d_k, key.device)
        cb_v, thr_v = _get_encode_cb_thr(preset.v_bits, preset.is_s4d_v, key.device)
        use_pa = (block_table is None) or (seq_lens is None)
        if use_pa:
            assert phys_ancs is not None
            pa_p = (
                phys_ancs
                if phys_ancs.dtype == torch.int64 and phys_ancs.is_contiguous()
                else phys_ancs.to(torch.int64).contiguous()
            )
            bt_p, sl_p = pa_p, pa_p
            bt_stride0, max_bt_cols = 1, 1
        else:
            assert block_table is not None and seq_lens is not None
            bt_p = (
                block_table
                if block_table.dtype == torch.int32 and block_table.is_contiguous()
                else block_table.to(torch.int32).contiguous()
            )
            sl_p = (
                seq_lens
                if seq_lens.dtype == torch.int32 and seq_lens.is_contiguous()
                else seq_lens.to(torch.int32).contiguous()
            )
            pa_p = sl_p
            bt_stride0 = bt_p.stride(0)
            max_bt_cols = int(bt_p.shape[1])
        _manifold_anchor_store_planar_kernel[(int(sm.shape[0]), Hk)](
            k_rot,
            v_rot,
            kv_sub4d,
            sm,
            bt_p,
            sl_p,
            pa_p,
            adc,
            cb_k,
            thr_k,
            cb_v,
            thr_v,
            int(num_blocks),
            int(adc.shape[0]),
            max_bt_cols,
            k_rot.stride(0),
            k_rot.stride(1),
            v_rot.stride(0),
            v_rot.stride(1),
            kv_sub4d.stride(0),
            kv_sub4d.stride(1),
            kv_sub4d.stride(2),
            bt_stride0,
            adc.stride(0),
            adc.stride(1),
            adc.stride(2),
            BLOCK_SIZE=page_size,
            HEAD_DIM=D,
            K_BITS=preset.k_bits,
            V_BITS=preset.v_bits,
            V_USE_PROJ_EXACT=preset.v_use_proj_exact,
            IS_S4D_K=preset.is_s4d_k,
            IS_S4D_V=preset.is_s4d_v,
            Q_LEN=max(1, int(q_len)),
            ANCHOR_MACRO_MASK=max(0, int(macro_period) - 1),
            USE_PHYS_ANCS=use_pa,
            num_warps=2 if D <= 128 else 4,
        )
        return k_rot, v_rot

    if phys_ancs is None:
        assert block_table is not None and seq_lens is not None
        B_fb = int(seq_lens.shape[0])
        ql_fb = max(1, int(q_len))
        q_offs = torch.arange(ql_fb, device=key.device, dtype=torch.int64)
        pos_2d = (seq_lens.to(torch.int64)[:, None] - ql_fb + q_offs[None, :]).clamp_min(0)
        anc_lp = (((pos_2d // page_size) // macro_period) * macro_period).clamp(
            0, block_table.shape[1] - 1
        )
        phys_ancs = block_table[:B_fb].gather(1, anc_lp).reshape(-1)[:N]

    valid = (sm >= 0) & (sm < num_blocks * page_size)
    if not bool(valid.all()):
        idx = valid.nonzero(as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            return k_rot, v_rot
        sm_v = sm.index_select(0, idx)
        pa_v = phys_ancs.index_select(0, idx).to(torch.int64).clamp(0, anchor_dc_slab.shape[0] - 1)
        kf = k_rot.index_select(0, idx).float()
        vf = v_rot.index_select(0, idx).float()
    else:
        sm_v = sm
        pa_v = phys_ancs.to(torch.int64).clamp(0, anchor_dc_slab.shape[0] - 1)
        kf = k_rot.float()
        vf = v_rot.float()

    phys_blks = sm_v // page_size
    offs = sm_v % page_size
    anc_dc = anchor_dc_slab.index_select(0, pa_v)  # [M, Hk, 2, D]
    k_mu_f = anc_dc[:, :, 0, :].float()
    v_mu_f = anc_dc[:, :, 1, :].float()
    kd = kf - k_mu_f
    vd = vf - v_mu_f
    gk = (kd.square().sum(dim=-1) < kf.square().sum(dim=-1)).to(torch.uint8)
    gv = (vd.square().sum(dim=-1) < vf.square().sum(dim=-1)).to(torch.uint8)
    k_res = torch.where(gk.unsqueeze(-1).bool(), kd, kf).contiguous()
    v_res = torch.where(gv.unsqueeze(-1).bool(), vd, vf).contiguous()

    k_codes, k_sc_b = _quantize_rotated_tensor_cpu(
        k_res, preset.k_bits, preset, gate=gk, is_value=False
    )
    v_codes, v_sc_b = _quantize_rotated_tensor_cpu(
        v_res, preset.v_bits, preset, gate=gv, is_value=True
    )

    layout = anchor_page_layout(D, preset, page_size=page_size)
    kp, vp = (D * preset.k_bits) // 8, (D * preset.v_bits) // 8
    k0, v0 = layout["k_codes"][0], layout["v_codes"][0]
    ksc0, vsc0 = layout["k_sc"][0], layout["v_sc"][0]

    kv_k = kv_sub4d[:, 0, :, k0 : k0 + page_size * kp].view(num_blocks, Hk, page_size, kp)
    kv_v = kv_sub4d[:, 0, :, v0 : v0 + page_size * vp].view(num_blocks, Hk, page_size, vp)
    kv_ksc = kv_sub4d[:, 0, :, ksc0 : ksc0 + page_size * 2].view(num_blocks, Hk, page_size, 2)
    kv_vsc = kv_sub4d[:, 0, :, vsc0 : vsc0 + page_size * 2].view(num_blocks, Hk, page_size, 2)

    kv_k[phys_blks, :, offs] = k_codes
    kv_v[phys_blks, :, offs] = v_codes
    kv_ksc[phys_blks, :, offs] = k_sc_b
    kv_vsc[phys_blks, :, offs] = v_sc_b
    return k_rot, v_rot


def manifold_anchor_page_store_prefill_batch(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    phys_ancs: torch.Tensor,
    full_anc_starts: torch.Tensor | None,
    full_anc_phys: torch.Tensor | None,
    full_anc_skip4: torch.Tensor | None,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    anchor_dc_slab: torch.Tensor,
    *,
    R_k_mat: torch.Tensor | None = None,
    dual_band_carrier: object | None = None,
    positions: torch.Tensor | None = None,
    absorbed_rv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused GPU batched prefill store for `P=16` Causal Anchor-Pages across ALL requests.

    Executes 1 batched `_rotate_kv_pair` GEMM + 1 vectorized anchor-mean update (only when
    complete 16-token anchor pages exist) + 1 fused `_manifold_anchor_store_planar_kernel`
    across all `N` tokens — replacing the per-request Python `_quantize_rotated_tensor_cpu` loop!
    """
    N, Hk, D = key.shape
    if N <= 0:
        return key, value
    num_blocks, page_size, _, _ = kv_cache.shape
    work_dtype = (
        key.dtype if key.dtype in (torch.float16, torch.bfloat16) else torch.float32
    )
    key_eff = (
        _strip_dual_band_keys(key, positions, dual_band_carrier)
        if (_is_dual_band_active(dual_band_carrier) and positions is not None)
        else key
    )
    R_k_eff = R_k_mat if R_k_mat is not None else R_mat
    k_rot, v_rot = _rotate_kv_pair(
        key_eff, value, R_k_eff, R_mat, work_dtype, absorbed_rv=absorbed_rv
    )
    # 1. Compute and store (k_mu, v_mu) for every complete anchor page in one batched GPU op
    if (
        full_anc_starts is not None
        and full_anc_phys is not None
        and full_anc_starts.numel() > 0
    ):
        A = int(full_anc_starts.shape[0])
        offs_p = torch.arange(page_size, device=key.device, dtype=torch.int64)
        idx_2d = full_anc_starts.unsqueeze(1) + offs_p.unsqueeze(0)  # [A, P]
        k_anc = k_rot.index_select(0, idx_2d.reshape(-1)).view(A, page_size, Hk, D).float()
        v_anc = v_rot.index_select(0, idx_2d.reshape(-1)).view(A, page_size, Hk, D).float()
        if (
            full_anc_skip4 is not None
            and page_size > NUM_EXACT_SINKS
            and bool(full_anc_skip4.any())
        ):
            # Exclude exact sinks [0..3] on blk_idx == 0 pages
            tok_mask = torch.ones((A, page_size), device=key.device, dtype=torch.float32)
            tok_mask[:, :NUM_EXACT_SINKS] = torch.where(
                full_anc_skip4.unsqueeze(1),
                torch.zeros((A, NUM_EXACT_SINKS), device=key.device, dtype=torch.float32),
                torch.ones((A, NUM_EXACT_SINKS), device=key.device, dtype=torch.float32),
            )
            denom = tok_mask.sum(dim=1).clamp_min(1.0).view(A, 1, 1)
            w = tok_mask.view(A, page_size, 1, 1)
            k_mu = (k_anc * w).sum(dim=1) / denom
            v_mu = (v_anc * w).sum(dim=1) / denom
        else:
            k_mu = k_anc.mean(dim=1)
            v_mu = v_anc.mean(dim=1)
        k_mu_f16 = (
            torch.nan_to_num(k_mu, nan=0.0, posinf=65504.0, neginf=-65504.0)
            .clamp(-65504.0, 65504.0)
            .to(torch.float16)
        )
        v_mu_f16 = (
            torch.nan_to_num(v_mu, nan=0.0, posinf=65504.0, neginf=-65504.0)
            .clamp(-65504.0, 65504.0)
            .to(torch.float16)
        )
        mu_pair = torch.stack([k_mu_f16, v_mu_f16], dim=2)  # [A, Hk, 2, D]
        anchor_dc_slab.index_copy_(0, full_anc_phys, mu_pair)

    # 2. Quantize & pack all N tokens in ONE fused Triton kernel launch!
    sm = (
        slot_mapping
        if slot_mapping.dtype == torch.int64 and slot_mapping.is_contiguous()
        else slot_mapping.to(torch.int64).contiguous()
    )
    kv_sub4d = as_planar_subblocks(kv_cache, page_size)
    on_gpu = key.is_cuda or getattr(key, "is_xpu", False)
    if HAVE_TRITON and on_gpu and (D & (D - 1)) == 0:
        adc = anchor_dc_slab if anchor_dc_slab.is_contiguous() else anchor_dc_slab.contiguous()
        cb_k, thr_k = _get_encode_cb_thr(preset.k_bits, preset.is_s4d_k, key.device)
        cb_v, thr_v = _get_encode_cb_thr(preset.v_bits, preset.is_s4d_v, key.device)
        pa_p = (
            phys_ancs
            if phys_ancs.dtype == torch.int64 and phys_ancs.is_contiguous()
            else phys_ancs.to(torch.int64).contiguous()
        )
        _manifold_anchor_store_planar_kernel[(int(sm.shape[0]), Hk)](
            k_rot,
            v_rot,
            kv_sub4d,
            sm,
            pa_p,
            pa_p,
            pa_p,
            adc,
            cb_k,
            thr_k,
            cb_v,
            thr_v,
            int(num_blocks),
            int(adc.shape[0]),
            1,
            k_rot.stride(0),
            k_rot.stride(1),
            v_rot.stride(0),
            v_rot.stride(1),
            kv_sub4d.stride(0),
            kv_sub4d.stride(1),
            kv_sub4d.stride(2),
            1,
            adc.stride(0),
            adc.stride(1),
            adc.stride(2),
            BLOCK_SIZE=page_size,
            HEAD_DIM=D,
            K_BITS=preset.k_bits,
            V_BITS=preset.v_bits,
            V_USE_PROJ_EXACT=preset.v_use_proj_exact,
            IS_S4D_K=preset.is_s4d_k,
            IS_S4D_V=preset.is_s4d_v,
            Q_LEN=1,
            ANCHOR_MACRO_MASK=max(0, ANCHOR_MACRO_PERIOD - 1),
            USE_PHYS_ANCS=True,
            num_warps=2 if D <= 128 else 4,
        )
        return k_rot, v_rot

    # Fallback (CPU / non-Triton)
    valid = (sm >= 0) & (sm < num_blocks * page_size)
    idx = valid.nonzero(as_tuple=False).squeeze(-1)
    if idx.numel() == 0:
        return k_rot, v_rot
    sm_v = sm.index_select(0, idx)
    pa_v = phys_ancs.index_select(0, idx).to(torch.int64).clamp(0, anchor_dc_slab.shape[0] - 1)
    kf = k_rot.index_select(0, idx).float()
    vf = v_rot.index_select(0, idx).float()
    phys_blks = sm_v // page_size
    offs = sm_v % page_size
    anc_dc = anchor_dc_slab.index_select(0, pa_v)
    kd = kf - anc_dc[:, :, 0, :].float()
    vd = vf - anc_dc[:, :, 1, :].float()
    gk = (kd.square().sum(dim=-1) < kf.square().sum(dim=-1)).to(torch.uint8)
    gv = (vd.square().sum(dim=-1) < vf.square().sum(dim=-1)).to(torch.uint8)
    k_res = torch.where(gk.unsqueeze(-1).bool(), kd, kf).contiguous()
    v_res = torch.where(gv.unsqueeze(-1).bool(), vd, vf).contiguous()
    k_codes, k_sc_b = _quantize_rotated_tensor_cpu(k_res, preset.k_bits, preset, gate=gk, is_value=False)
    v_codes, v_sc_b = _quantize_rotated_tensor_cpu(v_res, preset.v_bits, preset, gate=gv, is_value=True)
    layout = anchor_page_layout(D, preset, page_size=page_size)
    kp, vp = (D * preset.k_bits) // 8, (D * preset.v_bits) // 8
    k0, v0 = layout["k_codes"][0], layout["v_codes"][0]
    ksc0, vsc0 = layout["k_sc"][0], layout["v_sc"][0]
    kv_sub4d[:, 0, :, k0 : k0 + page_size * kp].view(num_blocks, Hk, page_size, kp)[phys_blks, :, offs] = k_codes
    kv_sub4d[:, 0, :, v0 : v0 + page_size * vp].view(num_blocks, Hk, page_size, vp)[phys_blks, :, offs] = v_codes
    kv_sub4d[:, 0, :, ksc0 : ksc0 + page_size * 2].view(num_blocks, Hk, page_size, 2)[phys_blks, :, offs] = k_sc_b
    kv_sub4d[:, 0, :, vsc0 : vsc0 + page_size * 2].view(num_blocks, Hk, page_size, 2)[phys_blks, :, offs] = v_sc_b
    return k_rot, v_rot


def manifold_anchor_page_store(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    start_pos: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    anchor_dc_slab: torch.Tensor,
    *,
    R_k_mat: torch.Tensor | None = None,
    macro_period: int = ANCHOR_MACRO_PERIOD,
    dual_band_carrier: object | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """APC-safe `P=16` Causal Anchor-Page store (`M=4` macro-period = 64 tokens).

    Page `4k + r` depends strictly on tokens `[64k .. 64k + 16*(r+1) - 1]`, guaranteeing
    100% bit-exact APC prefix sharing at 16-token granularity with zero wire bloat.
    """
    if key.shape[0] == 0:
        return key, value
    key_eff = key
    if _is_dual_band_active(dual_band_carrier):
        pos = torch.arange(
            int(start_pos) + int(pos_offset),
            int(start_pos) + int(pos_offset) + key.shape[0],
            device=key.device,
            dtype=torch.int64,
        )
        key_eff = _strip_dual_band_keys(key, pos, dual_band_carrier)
    R_k_eff = R_k_mat if R_k_mat is not None else R_mat
    k_rot, v_rot = _rotate_kv_pair(
        key_eff, value, R_k_eff, R_mat, torch.float32, absorbed_rv=absorbed_rv
    )
    _anchor_page_encode_rotated(
        k_rot,
        v_rot,
        kv_cache,
        block_table_row,
        start_pos,
        preset,
        anchor_dc_slab,
        macro_period=macro_period,
    )
    return k_rot, v_rot


def manifold_anchor_page_dequant_slice(
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    start_pos: int,
    end_pos: int,
    head_dim: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    anchor_dc_slab: torch.Tensor,
    *,
    R_k_inv_mat: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    rotated_space: bool = False,
    macro_period: int = ANCHOR_MACRO_PERIOD,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize ONLY the bounded slice `[start_pos, end_pos)` of a `P=16` Causal Anchor-Page
    sequence using `anchor_dc_slab`. Memory scales strictly with `end_pos - start_pos`."""
    _, page_size, Hk, _ = kv_cache.shape
    start_pos = max(0, int(start_pos))
    end_pos = max(start_pos, int(end_pos))
    n_tok = end_pos - start_pos
    if n_tok <= 0:
        empty = torch.empty((0, Hk, head_dim), device=kv_cache.device, dtype=out_dtype)
        return empty, empty.clone()
    layout = anchor_page_layout(head_dim, preset, page_size=page_size)
    kp, vp = (head_dim * preset.k_bits) // 8, (head_dim * preset.v_bits) // 8
    kv_sub4d = as_planar_subblocks(kv_cache, page_size)
    first_page = start_pos // page_size
    last_page = (end_pos + page_size - 1) // page_size
    n_pages = last_page - first_page
    page_range = torch.arange(first_page, last_page, device=kv_cache.device)
    blks = block_table_row[page_range].long()
    anc_logical = (page_range // macro_period) * macro_period
    phys_ancs = block_table_row[anc_logical].long()
    raw = kv_sub4d[blks, 0]  # [n_pages, Hk, sub_bytes]
    k_raw = raw[:, :, layout["k_codes"][0] : layout["k_codes"][1]].reshape(
        n_pages, Hk, page_size, kp
    )
    v_raw = raw[:, :, layout["v_codes"][0] : layout["v_codes"][1]].reshape(
        n_pages, Hk, page_size, vp
    )
    if preset.is_s4d_k:
        k_q = s4d_decode_4d(k_raw)
    else:
        cb_k = get_lloyd_max_codebook(preset.k_bits, kv_cache.device)[0]
        k_q = cb_k[unpack_bits(k_raw, preset.k_bits, head_dim)]
    if preset.is_s4d_v:
        v_q = s4d_decode_4d(v_raw)
    else:
        cb_v = get_lloyd_max_codebook(preset.v_bits, kv_cache.device)[0]
        v_q = cb_v[unpack_bits(v_raw, preset.v_bits, head_dim)]
    k_sc, g_k = unpack_scale_gate_u16(
        raw[:, :, layout["k_sc"][0] : layout["k_sc"][1]]
        .contiguous()
        .view(torch.uint16)
        .reshape(n_pages, Hk, page_size)
    )
    v_sc, g_v = unpack_scale_gate_u16(
        raw[:, :, layout["v_sc"][0] : layout["v_sc"][1]]
        .contiguous()
        .view(torch.uint16)
        .reshape(n_pages, Hk, page_size)
    )
    k_mu = anchor_dc_slab[phys_ancs, :, 0, :].float()
    v_mu = anchor_dc_slab[phys_ancs, :, 1, :].float()
    local_lo = start_pos - first_page * page_size
    local_hi = local_lo + n_tok
    k_rot = (
        (
            k_q * k_sc.unsqueeze(-1)
            + torch.where(g_k.unsqueeze(-1) > 0.0, k_mu.unsqueeze(2), 0.0)
        )
        .transpose(1, 2)
        .reshape(n_pages * page_size, Hk, head_dim)[local_lo:local_hi]
        .contiguous()
    )
    v_rot = (
        (
            v_q * v_sc.unsqueeze(-1)
            + torch.where(g_v.unsqueeze(-1) > 0.0, v_mu.unsqueeze(2), 0.0)
        )
        .transpose(1, 2)
        .reshape(n_pages * page_size, Hk, head_dim)[local_lo:local_hi]
        .contiguous()
    )
    if (
        start_pos < NUM_EXACT_SINKS
        and sink_k is not None
        and sink_v is not None
        and blk_to_sink is not None
        and block_table_row.numel() > 0
    ):
        blk0 = int(block_table_row[0].item())
        s_slot = int(blk_to_sink[blk0].item()) if 0 <= blk0 < blk_to_sink.numel() else -1
        if s_slot >= 0:
            s_hi = min(NUM_EXACT_SINKS, end_pos)
            ns = s_hi - start_pos
            if ns > 0:
                k_rot[:ns] = sink_k[s_slot, start_pos:s_hi].float()
                v_rot[:ns] = sink_v[s_slot, start_pos:s_hi].float()
    if rotated_space:
        return k_rot.to(out_dtype), v_rot.to(out_dtype)
    R_T = _cast_r_t(R_mat, kv_cache.device, torch.float32)
    R_k_inv = (
        R_k_inv_mat.to(device=kv_cache.device, dtype=torch.float32)
        if R_k_inv_mat is not None
        else R_T
    )
    return torch.matmul(k_rot, R_k_inv).to(out_dtype), torch.matmul(v_rot, R_T).to(out_dtype)


def manifold_anchor_page_dequant(
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    kv_len: int,
    head_dim: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    anchor_dc_slab: torch.Tensor,
    *,
    R_k_inv_mat: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    rotated_space: bool = False,
    macro_period: int = ANCHOR_MACRO_PERIOD,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize a `P=16` Causal Anchor-Page sequence using `anchor_dc_slab`."""
    _, page_size, Hk, _ = kv_cache.shape
    if kv_len <= 0:
        empty = torch.empty((0, Hk, head_dim), device=kv_cache.device, dtype=out_dtype)
        return empty, empty.clone()
    layout = anchor_page_layout(head_dim, preset, page_size=page_size)
    kp, vp = (head_dim * preset.k_bits) // 8, (head_dim * preset.v_bits) // 8
    kv_sub4d = as_planar_subblocks(kv_cache, page_size)
    n_pages = (kv_len + page_size - 1) // page_size
    blks = block_table_row[:n_pages].long()
    anc_logical = (torch.arange(n_pages, device=kv_cache.device) // macro_period) * macro_period
    phys_ancs = block_table_row[anc_logical].long()
    raw = kv_sub4d[blks, 0]  # [n_pages, Hk, sub_bytes]
    k_raw = raw[:, :, layout["k_codes"][0] : layout["k_codes"][1]].reshape(
        n_pages, Hk, page_size, kp
    )
    v_raw = raw[:, :, layout["v_codes"][0] : layout["v_codes"][1]].reshape(
        n_pages, Hk, page_size, vp
    )
    if preset.is_s4d_k:
        k_q = s4d_decode_4d(k_raw)
    else:
        cb_k = get_lloyd_max_codebook(preset.k_bits, kv_cache.device)[0]
        k_q = cb_k[unpack_bits(k_raw, preset.k_bits, head_dim)]
    if preset.is_s4d_v:
        v_q = s4d_decode_4d(v_raw)
    else:
        cb_v = get_lloyd_max_codebook(preset.v_bits, kv_cache.device)[0]
        v_q = cb_v[unpack_bits(v_raw, preset.v_bits, head_dim)]
    k_sc, g_k = unpack_scale_gate_u16(
        raw[:, :, layout["k_sc"][0] : layout["k_sc"][1]]
        .contiguous()
        .view(torch.uint16)
        .reshape(n_pages, Hk, page_size)
    )
    v_sc, g_v = unpack_scale_gate_u16(
        raw[:, :, layout["v_sc"][0] : layout["v_sc"][1]]
        .contiguous()
        .view(torch.uint16)
        .reshape(n_pages, Hk, page_size)
    )
    k_mu = anchor_dc_slab[phys_ancs, :, 0, :].float()
    v_mu = anchor_dc_slab[phys_ancs, :, 1, :].float()
    k_rot = (
        (
            k_q * k_sc.unsqueeze(-1)
            + torch.where(g_k.unsqueeze(-1) > 0.0, k_mu.unsqueeze(2), 0.0)
        )
        .transpose(1, 2)
        .reshape(n_pages * page_size, Hk, head_dim)[:kv_len]
        .contiguous()
    )
    v_rot = (
        (
            v_q * v_sc.unsqueeze(-1)
            + torch.where(g_v.unsqueeze(-1) > 0.0, v_mu.unsqueeze(2), 0.0)
        )
        .transpose(1, 2)
        .reshape(n_pages * page_size, Hk, head_dim)[:kv_len]
        .contiguous()
    )
    if sink_k is not None and sink_v is not None and blk_to_sink is not None:
        blk0 = int(blks[0].item())
        s_slot = int(blk_to_sink[blk0].item()) if 0 <= blk0 < blk_to_sink.numel() else -1
        if s_slot >= 0:
            ns = min(NUM_EXACT_SINKS, kv_len)
            k_rot[:ns] = sink_k[s_slot, :ns].float()
            v_rot[:ns] = sink_v[s_slot, :ns].float()
    if rotated_space:
        return k_rot.to(out_dtype), v_rot.to(out_dtype)
    R_T = _cast_r_t(R_mat, kv_cache.device, torch.float32)
    R_k_inv = (
        R_k_inv_mat.to(device=kv_cache.device, dtype=torch.float32)
        if R_k_inv_mat is not None
        else R_T
    )
    return torch.matmul(k_rot, R_k_inv).to(out_dtype), torch.matmul(v_rot, R_T).to(out_dtype)


def _nested_encode_rotated_tensors(
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    *,
    sink_mask: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Encode already-rotated `(k_rot, v_rot)` `[P, Hk, D]` into standalone 2-plane tensors."""
    k_rf = torch.nan_to_num(k_rot.float(), nan=0.0, posinf=65504.0, neginf=-65504.0)
    v_rf = torch.nan_to_num(v_rot.float(), nan=0.0, posinf=65504.0, neginf=-65504.0)
    if sink_mask is not None:
        m = (~sink_mask.to(device=k_rf.device, dtype=torch.bool)).unsqueeze(-1).unsqueeze(-1)
    else:
        kn = k_rf.square().sum(dim=-1).sqrt()
        m = (kn <= 3.0 * kn.median(dim=0, keepdim=True).values.clamp_min(1e-6)).unsqueeze(-1)
    cnt = m.float().sum(dim=0).clamp_min(1.0)
    k_mu = (
        torch.nan_to_num(torch.where(m, k_rf, 0.0).sum(dim=0) / cnt, nan=0.0, posinf=65504.0, neginf=-65504.0)
        .clamp(-65504.0, 65504.0)
        .to(torch.float16)
        .contiguous()
    )
    v_mu = (
        torch.nan_to_num(torch.where(m, v_rf, 0.0).sum(dim=0) / cnt, nan=0.0, posinf=65504.0, neginf=-65504.0)
        .clamp(-65504.0, 65504.0)
        .to(torch.float16)
        .contiguous()
    )
    kd, vd = k_rf - k_mu.float().unsqueeze(0), v_rf - v_mu.float().unsqueeze(0)
    gk = (kd.square().sum(dim=-1) < k_rf.square().sum(dim=-1)).to(torch.uint8)
    gv = (vd.square().sum(dim=-1) < v_rf.square().sum(dim=-1)).to(torch.uint8)
    yk = torch.where(gk.unsqueeze(-1).bool(), kd, k_rf)
    yv = torch.where(gv.unsqueeze(-1).bool(), vd, v_rf)

    def _enc_plane(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        y_c = torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        rms = (y_c.square().mean(dim=-1, keepdim=True) + 1e-12).sqrt()
        codes = s4d_encode_4d(y_c / rms)
        q_z = s4d_decode_4d(codes)
        sc_ols = (y_c * q_z).sum(dim=-1, keepdim=True) / q_z.square().sum(dim=-1, keepdim=True).add(1e-12)
        return codes, sc_ols.squeeze(-1), sc_ols * q_z

    kc0, ksc0_ols, yk0 = _enc_plane(yk)
    vc0, vsc0_ols, yv0 = _enc_plane(yv)
    ek, ev = yk - yk0, yv - yv0
    kc1, ksc1_ols, ek1 = _enc_plane(ek)
    vc1, vsc1_ols, _ = _enc_plane(ev)

    # Apply Prop 1(1) exact projection correction on combined 4-bit key residual
    yk_comb = yk0 + ek1
    comb_dot = (yk * yk_comb).sum(dim=-1)
    yk_sq = yk.square().sum(dim=-1)
    # Keep Plane 0 OLS scale pure for K2V2 demotion; absorb projection lift into Plane 1 scale
    ek_dot = (yk * ek1).sum(dim=-1).clamp_min(1e-12)
    extra = (yk_sq - comb_dot).clamp(min=-0.25 * ek_dot, max=0.5 * ek_dot)
    ksc1_adj = torch.where(
        (yk_sq > 1e-12) & (ek_dot > 1e-9),
        ksc1_ols * (1.0 + extra / ek_dot),
        ksc1_ols,
    ).clamp_min(0.0)

    k_sc0_u16 = pack_scale_gate_u16(ksc0_ols, gk).contiguous()
    v_sc0_u16 = pack_scale_gate_u16(vsc0_ols, gv).contiguous()
    ksc1_f16 = (
        torch.nan_to_num(ksc1_adj.abs(), nan=0.0, posinf=65504.0, neginf=0.0)
        .clamp(0.0, 65504.0)
        .to(torch.float16)
        .contiguous()
    )
    vsc1_f16 = (
        torch.nan_to_num(vsc1_ols.abs(), nan=0.0, posinf=65504.0, neginf=0.0)
        .clamp(0.0, 65504.0)
        .to(torch.float16)
        .contiguous()
    )
    return (
        kc0.contiguous(),
        vc0.contiguous(),
        k_sc0_u16,
        v_sc0_u16,
        k_mu,
        v_mu,
        kc1.contiguous(),
        ksc1_f16,
        vc1.contiguous(),
        vsc1_f16,
    )


def manifold_nested_encode_rotated_block(
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    *,
    sink_mask: torch.Tensor | None = None,
) -> object:
    """Encode already-rotated `(k_rot, v_rot)` `[P, Hk, D]` directly into a 2-plane
    `NestedBlockEncoding` (zero extra rotation GEMMs on tail-flush / staging seals)."""

    P, _, D = k_rot.shape
    (
        kc0,
        vc0,
        k_sc0_u16,
        v_sc0_u16,
        k_mu,
        v_mu,
        kc1,
        ksc1_f16,
        vc1,
        vsc1_f16,
    ) = _nested_encode_rotated_tensors(k_rot, v_rot, sink_mask=sink_mask)
    cfg = NestedLayoutConfig(head_dim=int(D), sub_block=int(P))
    p0 = NestedPlane0Block(
        k_codes0=kc0,
        v_codes0=vc0,
        k_sc0=k_sc0_u16,
        v_sc0=v_sc0_u16,
        k_mu=k_mu,
        v_mu=v_mu,
        length=int(P),
    )
    p1_k = NestedPlane1Side(codes1=kc1, sc1=ksc1_f16, length=int(P))
    p1_v = NestedPlane1Side(codes1=vc1, sc1=vsc1_f16, length=int(P))
    return NestedBlockEncoding(plane0=p0, plane1_k=p1_k, plane1_v=p1_v, config=cfg)


def manifold_nested_encode_page(
    k_page: torch.Tensor,
    v_page: torch.Tensor,
    R_mat: torch.Tensor,
    *,
    R_k_mat: torch.Tensor | None = None,
    sink_mask: torch.Tensor | None = None,
    dual_band_carrier: object | None = None,
    start_pos: int = 0,
    positions: torch.Tensor | None = None,
    absorbed_rv: bool = False,
    as_block: bool = False,
) -> dict[str, torch.Tensor] | object:
    """Encode one `[P, Hk, D]` page into 2-plane `Manifold-Nested` (`S4D-2b + S4D-2b`).

    Plane 0 (`76 B/h/t`): `k_codes0, v_codes0, k_sc0 (OLS + DC gate), v_sc0, k_mu, v_mu`.
    Plane 1-K (`34 B/h/t`): `k_codes1, k_sc1` (residual refinement, combined Prop 1(1) key scale).
    Plane 1-V (`34 B/h/t`): `v_codes1, v_sc1` (residual refinement).
    Aligned with `TIER_K4V4=0 (144 B)`, `TIER_K4V2=1 (110 B)`, `TIER_K2V2=2 (76 B)`.

    When `as_block=True`, returns a `NestedBlockEncoding` whose `plane1_v` and `plane1_k`
    slabs are physically separable GPU/CPU tensors directly compatible with
    `codec.decode_nested_subblock` and `codec.demote_nested_block`.
    """
    P, _, D = k_page.shape
    k_eff = k_page
    if _is_dual_band_active(dual_band_carrier):
        pos = (
            positions.to(device=k_page.device, dtype=torch.int64)
            if positions is not None
            else torch.arange(
                int(start_pos), int(start_pos) + P, device=k_page.device, dtype=torch.int64
            )
        )
        k_eff = _strip_dual_band_keys(k_page, pos, dual_band_carrier)
    R_k_eff = R_k_mat if R_k_mat is not None else R_mat
    k_rot, v_rot = _rotate_kv_pair(
        k_eff, v_page, R_k_eff, R_mat, torch.float32, absorbed_rv=absorbed_rv
    )
    if as_block:
        return manifold_nested_encode_rotated_block(k_rot, v_rot, sink_mask=sink_mask)
    (
        kc0,
        vc0,
        k_sc0_u16,
        v_sc0_u16,
        k_mu,
        v_mu,
        kc1,
        ksc1_f16,
        vc1,
        vsc1_f16,
    ) = _nested_encode_rotated_tensors(k_rot, v_rot, sink_mask=sink_mask)
    return {
        "k_codes0": kc0,
        "v_codes0": vc0,
        "k_sc0": k_sc0_u16,
        "v_sc0": v_sc0_u16,
        "k_mu": k_mu,
        "v_mu": v_mu,
        "k_codes1": kc1,
        "k_sc1": ksc1_f16.view(torch.uint16),
        "v_codes1": vc1,
        "v_sc1": vsc1_f16.view(torch.uint16),
    }


def manifold_nested_dequant_page(
    page: dict[str, torch.Tensor] | object,
    tier: int,
    R_mat: torch.Tensor,
    *,
    R_k_inv_mat: torch.Tensor | None = None,
    rotated_space: bool = False,
    out_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct one `Manifold-Nested` page (`NestedBlockEncoding` or `dict`) at
    `tier in {TIER_K4V4=0, TIER_K4V2=1, TIER_K2V2=2}`.

    Bit-exact with `codec.decode_nested_subblock` for `NestedBlockEncoding`.
    Applies exact closed-form debiasing multiplier `S4D_DEBIASED_GAIN = 1/(1-0.0986)`
    to Base-only Keys when Plane 1-K is absent (`tier == TIER_K2V2`).
    """
    if hasattr(page, "plane0"):
        p0 = page.plane0  # type: ignore[attr-defined]
        k_sc0, g_k = unpack_scale_gate_u16(p0.k_sc0)
        v_sc0, g_v = unpack_scale_gate_u16(p0.v_sc0)
        k_q0 = s4d_decode_4d(p0.k_codes0)
        v_q0 = s4d_decode_4d(p0.v_codes0)
        p1_k = getattr(page, "plane1_k", None)
        p1_v = getattr(page, "plane1_v", None)
        has_k1 = (tier in (TIER_K4V4, TIER_K4V2)) and (p1_k is not None)
        has_v1 = (tier == TIER_K4V4) and (p1_v is not None)
        if has_k1:
            k_res = k_q0 * k_sc0.unsqueeze(-1) + s4d_decode_4d(p1_k.codes1) * p1_k.sc1.float().unsqueeze(-1)
        else:
            k_res = k_q0 * (k_sc0 * S4D_DEBIASED_GAIN).unsqueeze(-1)
        if has_v1:
            v_res = v_q0 * v_sc0.unsqueeze(-1) + s4d_decode_4d(p1_v.codes1) * p1_v.sc1.float().unsqueeze(-1)
        else:
            v_res = v_q0 * v_sc0.unsqueeze(-1)
        k_mu = p0.k_mu
        v_mu = p0.v_mu
    else:
        assert isinstance(page, dict)
        k_sc0, g_k = unpack_scale_gate_u16(page["k_sc0"])
        v_sc0, g_v = unpack_scale_gate_u16(page["v_sc0"])
        k_q0 = s4d_decode_4d(page["k_codes0"])
        v_q0 = s4d_decode_4d(page["v_codes0"])
        has_k1 = (tier in (TIER_K4V4, TIER_K4V2)) and ("k_codes1" in page) and (page["k_codes1"] is not None)
        has_v1 = (tier == TIER_K4V4) and ("v_codes1" in page) and (page["v_codes1"] is not None)
        if has_k1:
            k_sc1_raw = page["k_sc1"]
            k_sc1 = k_sc1_raw.float() if k_sc1_raw.dtype == torch.float16 else unpack_scale_gate_u16(k_sc1_raw)[0]
            k_res = k_q0 * k_sc0.unsqueeze(-1) + s4d_decode_4d(page["k_codes1"]) * k_sc1.unsqueeze(-1)
        else:
            k_res = k_q0 * (k_sc0 * S4D_DEBIASED_GAIN).unsqueeze(-1)
        if has_v1:
            v_sc1_raw = page["v_sc1"]
            v_sc1 = v_sc1_raw.float() if v_sc1_raw.dtype == torch.float16 else unpack_scale_gate_u16(v_sc1_raw)[0]
            v_res = v_q0 * v_sc0.unsqueeze(-1) + s4d_decode_4d(page["v_codes1"]) * v_sc1.unsqueeze(-1)
        else:
            v_res = v_q0 * v_sc0.unsqueeze(-1)
        k_mu = page["k_mu"]
        v_mu = page["v_mu"]
    k_rot = k_res + torch.where(g_k.unsqueeze(-1) > 0.0, k_mu.float().unsqueeze(0), 0.0)
    v_rot = v_res + torch.where(g_v.unsqueeze(-1) > 0.0, v_mu.float().unsqueeze(0), 0.0)
    if rotated_space:
        return k_rot.to(out_dtype), v_rot.to(out_dtype)
    R_T = _cast_r_t(R_mat, k_rot.device, torch.float32)
    R_k_inv = (
        R_k_inv_mat.to(device=k_rot.device, dtype=torch.float32)
        if R_k_inv_mat is not None
        else R_T
    )
    return torch.matmul(k_rot, R_k_inv).to(out_dtype), torch.matmul(v_rot, R_T).to(out_dtype)


def manifold_nested_decode_attention(
    query: torch.Tensor,
    pages: list[dict[str, torch.Tensor] | object],
    page_tiers: list[int],
    R_mat: torch.Tensor,
    scale: float,
    *,
    R_q_mat: torch.Tensor | None = None,
    dual_band_carrier: object | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
    kv_len: int | None = None,
    tail_k_rot: torch.Tensor | None = None,
    tail_v_rot: torch.Tensor | None = None,
    exact_sink_k: torch.Tensor | None = None,
    exact_sink_v: torch.Tensor | None = None,
    sliding_window: int | None = None,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unified decode attention over mixed-tier `Manifold-Nested` pages (`K4V4`/`K4V2`/`K2V2`)
    with optional exact recent tail, exact BF16 sinks, Dual-Band DC, absorbed `R_v`,
    sliding window, and learned attention sink logits."""
    Hq, _ = query.shape
    has_tail = tail_k_rot is not None and tail_v_rot is not None and tail_k_rot.shape[0] > 0
    if not pages and not has_tail:
        return torch.zeros_like(query)
    R_q = _cast_r(R_q_mat if R_q_mat is not None else R_mat, query.device, torch.float32)
    ks: list[torch.Tensor] = []
    vs: list[torch.Tensor] = []
    for page, tier in zip(pages, page_tiers):
        kp, vp = manifold_nested_dequant_page(
            page, tier, R_mat, rotated_space=True, out_dtype=torch.float32
        )
        ks.append(kp)
        vs.append(vp)
    if has_tail:
        assert tail_k_rot is not None and tail_v_rot is not None
        ks.append(tail_k_rot.to(device=query.device, dtype=torch.float32))
        vs.append(tail_v_rot.to(device=query.device, dtype=torch.float32))
    k_all = torch.cat(ks, dim=0)
    v_all = torch.cat(vs, dim=0)
    if kv_len is not None and 0 < kv_len < k_all.shape[0]:
        k_all = k_all[:kv_len]
        v_all = v_all[:kv_len]
    if exact_sink_k is not None and exact_sink_v is not None and k_all.shape[0] > 0:
        ns = min(int(exact_sink_k.shape[0]), int(k_all.shape[0]))
        if ns > 0:
            k_all = k_all.clone()
            v_all = v_all.clone()
            k_all[:ns] = torch.nan_to_num(
                exact_sink_k[:ns].to(device=k_all.device, dtype=torch.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            v_all[:ns] = torch.nan_to_num(
                exact_sink_v[:ns].to(device=v_all.device, dtype=torch.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
    Hk = k_all.shape[1]
    num_kv_groups = Hq // Hk
    kh = k_all.transpose(0, 1).repeat_interleave(num_kv_groups, dim=0)
    vh = v_all.transpose(0, 1).repeat_interleave(num_kv_groups, dim=0)
    q_rot = torch.matmul(query.float().unsqueeze(0), R_q).squeeze(0).unsqueeze(1)
    logits = torch.bmm(q_rot, kh.transpose(1, 2)).squeeze(1) * scale
    if _is_dual_band_active(dual_band_carrier) and dual_band_carrier is not None:
        dz_db = dual_band_carrier_logit_addback_heads(
            query, dual_band_carrier, int(pos_offset), k_all.shape[0]
        )
        logits = logits + dz_db * scale
    if sliding_window is not None and sliding_window > 0 and k_all.shape[0] > sliding_window:
        logits[:, : k_all.shape[0] - sliding_window] = float("-inf")
    if sinks is not None:
        sc = sinks.to(device=query.device, dtype=torch.float32).view(Hq, 1)
        probs = F.softmax(torch.cat([logits, sc], dim=-1), dim=-1)[..., :-1]
    else:
        probs = F.softmax(logits, dim=-1)
    ob_rot = torch.bmm(probs.unsqueeze(1), vh).squeeze(1)
    if absorbed_rv:
        return ob_rot.to(query.dtype)
    R_vT = _cast_r_t(R_mat, query.device, torch.float32)
    return torch.matmul(ob_rot, R_vT).to(query.dtype)


def dual_band_phase_reanchored(
    pos_base: int,
    n_steps: int,
    omega: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Re-anchor Dual-Band DC phase `(cos(w*pos_base), sin(w*pos_base))` in FP64 at page base.

    Steps only `0 .. n_steps - 1` (`<= 64`) using the exact 2-FMA unit-circle recurrence
    so phase error remains `< 1e-6` even at `pos_base = 900_000+` (zero cumulative drift).
    """
    dev = omega.device
    w64 = omega.detach().to(torch.float64)
    two_pi = 2.0 * math.pi
    theta0 = torch.remainder(w64 * float(pos_base), two_pi)
    u = torch.cos(theta0).to(torch.float32)
    v = torch.sin(theta0).to(torch.float32)
    cw = torch.cos(w64).to(torch.float32)
    sw = torch.sin(w64).to(torch.float32)
    us = torch.empty((n_steps, w64.numel()), device=dev, dtype=torch.float32)
    vs = torch.empty((n_steps, w64.numel()), device=dev, dtype=torch.float32)
    for step in range(n_steps):
        us[step] = u
        vs[step] = v
        u_next = u * cw - v * sw
        v_next = u * sw + v * cw
        u, v = u_next, v_next
    return us, vs


def dual_band_carrier_logit_addback(
    q_postrope: torch.Tensor,
    c_fast: torch.Tensor,
    omega_fast: torch.Tensor,
    pos_base: int,
    n_steps: int,
) -> torch.Tensor:
    """Exact phase-reanchored fast-band carrier logit add-back over `[pos_base .. pos_base+n_steps)`.

    Args:
        q_postrope: `[..., 2 * M_fast]` post-RoPE query fast-band slice (interleaved pairs).
        c_fast: `[2 * M_fast]` canonical fast-band carrier vector.
        omega_fast: `[M_fast]` angular frequencies for the fast band.
        pos_base: absolute starting token position (safe up to 900K+ via FP64 re-anchoring).
        n_steps: tokens in this sub-block/page (`16` or `64`).

    Returns:
        `[..., n_steps]` float32 exact carrier dot-product contribution `Delta z_t`.
    """
    qf = q_postrope.float()
    cf = c_fast.float().to(qf.device)
    q0, q1 = qf[..., 0::2], qf[..., 1::2]
    c0, c1 = cf[0::2], cf[1::2]
    a_q = q0 * c0 + q1 * c1
    b_q = -q0 * c1 + q1 * c0
    u, v = dual_band_phase_reanchored(pos_base, n_steps, omega_fast.to(qf.device))
    return torch.matmul(a_q, u.T) + torch.matmul(b_q, v.T)


# ============================================================================
# Inlined v4/v5 Dual-Band DC, NoPE Guard, and 2-Plane Nested Demotion helpers
# ============================================================================
SUB_BLOCK: int = 64
DEFAULT_HEAD_DIM: int = 128
SCALE_BYTES: int = 2
_SCALE_CLAMP: float = 1e-6

@dataclass(frozen=True)
class NoPEHighGainPolicy:
    """ManifoldKV v5 NoPE / High-Gain Erasure-Zeroing Guard policy.

    On NoPE layers (``rope_theta == 0``) or high post-QK-norm gain layers
    (``gain_index = qk_scale_factor^2 * (gqa_ratio / 8) * (128 / head_dim) > 4.0``,
    e.g., ``Glimmer-1.5-30B`` at ``30x``):
      - skips fast-band RoPE phase ALU on NoPE layers (``skip_fast_band_phase_alu=True``),
      - enforces exact erasure-zeroing scales ``s_t*`` / ``c_b*`` (``BitsAreCheap``),
      - locks global NoPE / high-gain Keys at ``>= 4`` bits (``min_key_bits=4``).
    """

    is_nope: bool
    is_high_gain: bool
    gain_index: float
    skip_fast_band_phase_alu: bool
    enforce_erasure_zeroing: bool
    min_key_bits: int
    max_demote_tier: int


def detect_nope_high_gain_sensitivity(
    rope_theta: Optional[float],
    qk_scale_factor: float = 1.0,
    gqa_ratio: float = 8.0,
    head_dim: int = DEFAULT_HEAD_DIM,
    *,
    high_gain_threshold: float = 4.0,
) -> NoPEHighGainPolicy:
    """Compute the ManifoldKV v5 NoPE / High-Gain Erasure-Zeroing policy for a layer.

    ``gain_index = gamma^2 * (gqa_ratio / 8.0) * (128.0 / head_dim)``.
    """
    hd = max(1.0, float(head_dim))
    gamma = float(qk_scale_factor)
    gqa = max(1.0, float(gqa_ratio))
    is_nope = rope_theta is not None and float(rope_theta) == 0.0
    gain_index = (gamma * gamma) * (gqa / 8.0) * (128.0 / hd)
    is_high_gain = gain_index > float(high_gain_threshold)
    protect_keys = is_nope or is_high_gain
    return NoPEHighGainPolicy(
        is_nope=is_nope,
        is_high_gain=is_high_gain,
        gain_index=gain_index,
        skip_fast_band_phase_alu=is_nope,
        enforce_erasure_zeroing=protect_keys,
        min_key_bits=4 if protect_keys else 2,
        max_demote_tier=TIER_K4V2 if protect_keys else TIER_K2V2,
    )


@dataclass(frozen=True)
class NestedLayoutConfig:
    """P2 Native 2-plane ``Manifold-Nested`` (``S4D-2b + S4D-2b``) layout.

    Plane 0 is wire-identical to ``manifold_s4d_2b2b`` (76 B/h/t at ``D=128, B=64``).
    Plane 1-K and Plane 1-V live in physically separable buffers (34 B/h/t each),
    enabling O(1) in-place 3-tier demotion:
      - ``TIER_K4V4 (0)``: 144 B/h/t (3.556x)
      - ``TIER_K4V2 (1)``: 110 B/h/t (4.655x, frees Plane 1-V)
      - ``TIER_K2V2 (2)``:  76 B/h/t (6.737x, frees Plane 1-K & 1-V)
    """

    head_dim: int = DEFAULT_HEAD_DIM
    sub_block: int = SUB_BLOCK
    num_exact_sinks: int = NUM_EXACT_SINKS
    use_dc_gate: bool = True
    rotation_seed: int = 1337

    def __post_init__(self) -> None:
        if self.head_dim < 8 or (self.head_dim & (self.head_dim - 1)) != 0:
            raise ValueError(f"head_dim must be a power of two >= 8, got {self.head_dim}")
        if self.sub_block < 1 or (self.sub_block & (self.sub_block - 1)) != 0:
            raise ValueError(f"sub_block must be a power of two, got {self.sub_block}")

    @property
    def s4d_row_bytes(self) -> int:
        return self.head_dim // 4

    def plane0_layout(self) -> Dict[str, Tuple[int, int]]:
        """Byte offsets inside one Plane-0 ``(sub_block, head)`` buffer."""
        B = self.sub_block
        D = self.head_dim
        row = self.s4d_row_bytes
        o = 0
        out: Dict[str, Tuple[int, int]] = {}
        for name, sz in (
            ("k_codes0", B * row),
            ("v_codes0", B * row),
            ("k_sc0", B * SCALE_BYTES),
            ("v_sc0", B * SCALE_BYTES),
            ("k_mu", 2 * D),
            ("v_mu", 2 * D),
        ):
            out[name] = (o, o + sz)
            o += sz
        out["total"] = (0, o)
        return out

    def plane1_side_layout(self) -> Dict[str, Tuple[int, int]]:
        """Byte offsets inside one separable Plane-1-K or Plane-1-V buffer."""
        B = self.sub_block
        row = self.s4d_row_bytes
        o = 0
        out: Dict[str, Tuple[int, int]] = {}
        for name, sz in (
            ("codes1", B * row),
            ("sc1", B * SCALE_BYTES),
        ):
            out[name] = (o, o + sz)
            o += sz
        out["total"] = (0, o)
        return out

    @property
    def plane0_bytes(self) -> int:
        return self.plane0_layout()["total"][1]

    @property
    def plane1_side_bytes(self) -> int:
        return self.plane1_side_layout()["total"][1]

    def bytes_per_head_per_token(self, tier: int = TIER_K4V4) -> float:
        """Exact wire rate at the given precision tier (``0=K4V4, 1=K4V2, 2=K2V2``)."""
        p0 = float(self.plane0_bytes) / float(self.sub_block)
        p1 = float(self.plane1_side_bytes) / float(self.sub_block)
        if tier == TIER_K4V4:
            return p0 + 2.0 * p1
        if tier == TIER_K4V2:
            return p0 + p1
        if tier == TIER_K2V2:
            return p0
        raise ValueError(f"unknown nested tier {tier!r}; expected 0 (K4V4), 1 (K4V2), or 2 (K2V2)")

    def compression_ratio(self, tier: int = TIER_K4V4) -> float:
        return (4.0 * self.head_dim) / self.bytes_per_head_per_token(tier)


@dataclass
class DualBandCarrier:
    """APC-canonical fast-band pre-RoPE positional carrier (``M_fast <= 16`` pairs).

    Attributes:
        c_fast: ``(H, M_fast, 2)`` FP16 pre-RoPE carrier pairs ``(c_re, c_im)``.
        fast_pair_indices: ``(M_fast,)`` int64 RoPE pair indices ``m``.
        omega_fast: ``(M_fast,)`` float32 angular frequencies ``omega_m``.
        active_mask: ``(H,)`` bool per-head norm-guard mask (``False`` => carrier disabled).
        rotary_dim: RoPE dimension ``D_rot``.
        is_neox_style: ``True`` for half-split ``(m, m + D_rot//2)``, ``False`` for interleaved ``(2m, 2m+1)``.
    """

    c_fast: torch.Tensor
    fast_pair_indices: torch.Tensor
    omega_fast: torch.Tensor
    active_mask: torch.Tensor
    rotary_dim: int
    is_neox_style: bool = True

    @property
    def num_fast_pairs(self) -> int:
        return int(self.fast_pair_indices.numel())

    @property
    def state_bytes_per_head(self) -> int:
        """Per-head FP16 carrier storage: ``4 * M_fast`` bytes (<= 64 B for M_fast <= 16)."""
        return 4 * self.num_fast_pairs


def rope_inv_freq(
    rotary_dim: int,
    base: float = 10000.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Standard RoPE angular frequencies ``omega_m = base^(-2m / rotary_dim)``, ``(rd//2,)``."""
    rd = int(rotary_dim)
    if rd < 0 or (rd % 2) != 0:
        raise ValueError(f"rotary_dim must be an even non-negative integer, got {rd}")
    if rd == 0:
        return torch.empty((0,), dtype=torch.float32, device=device)
    m = torch.arange(0, rd // 2, dtype=torch.float64, device=device)
    omega = float(base) ** (-2.0 * m / float(rd))
    return omega.to(torch.float32)


def select_fast_rope_pairs(
    rotary_dim: int,
    block_size: int = SUB_BLOCK,
    base: float = 10000.0,
    max_fast_pairs: int = 16,
    threshold: float = math.pi / 2.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Select fast-band RoPE pair indices ``m`` where ``B * omega_m > threshold``, capped at ``max_fast_pairs``."""
    omega = rope_inv_freq(rotary_dim, base=base, device=device)
    fast_mask = (float(block_size) * omega) > float(threshold)
    idx = torch.nonzero(fast_mask, as_tuple=False).reshape(-1)
    if max_fast_pairs is not None and idx.numel() > int(max_fast_pairs):
        idx = idx[: int(max_fast_pairs)]
    return idx.to(torch.int64)


def _extract_rope_pairs(
    x: torch.Tensor,
    pair_indices: torch.Tensor,
    rotary_dim: int,
    is_neox_style: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract ``(x_re, x_im)`` for ``pair_indices`` along the last axis of ``x``."""
    idx = pair_indices.to(x.device, dtype=torch.int64)
    if is_neox_style:
        half = rotary_dim // 2
        re = x.index_select(-1, idx)
        im = x.index_select(-1, idx + half)
    else:
        re = x.index_select(-1, 2 * idx)
        im = x.index_select(-1, 2 * idx + 1)
    return re, im


def _scatter_add_rope_pairs(
    x: torch.Tensor,
    delta_re: torch.Tensor,
    delta_im: torch.Tensor,
    pair_indices: torch.Tensor,
    rotary_dim: int,
    is_neox_style: bool = True,
) -> torch.Tensor:
    """Return a copy of ``x`` with ``(delta_re, delta_im)`` added onto ``pair_indices``."""
    out = x.clone()
    if pair_indices.numel() == 0:
        return out
    idx = pair_indices.to(x.device, dtype=torch.int64)
    if is_neox_style:
        half = rotary_dim // 2
        out[..., idx] = out[..., idx] + delta_re
        out[..., idx + half] = out[..., idx + half] + delta_im
    else:
        out[..., 2 * idx] = out[..., 2 * idx] + delta_re
        out[..., 2 * idx + 1] = out[..., 2 * idx + 1] + delta_im
    return out


def _apply_fast_carrier_delta(
    k_post_rope: torch.Tensor,
    positions: torch.Tensor,
    carrier: DualBandCarrier,
    sign: float,
) -> torch.Tensor:
    """Add ``sign * R(omega * t) c_fast`` onto fast-band pairs of ``k_post_rope (T, H, D)``."""
    if carrier.num_fast_pairs == 0 or k_post_rope.shape[0] == 0:
        return k_post_rope.float().clone()
    kf = torch.nan_to_num(k_post_rope.float(), nan=0.0, posinf=_SCALE_CLAMP, neginf=-_SCALE_CLAMP)
    dev = kf.device
    T = kf.shape[0]
    pos = positions.to(device=dev, dtype=torch.float64).reshape(T)
    omega = carrier.omega_fast.to(device=dev, dtype=torch.float64)
    theta = pos[:, None] * omega[None, :]  # (T, M)
    cos_t = torch.cos(theta).to(torch.float32).unsqueeze(1)  # (T, 1, M)
    sin_t = torch.sin(theta).to(torch.float32).unsqueeze(1)  # (T, 1, M)

    cf = carrier.c_fast.to(device=dev, dtype=torch.float32)  # (H, M, 2)
    mask = carrier.active_mask.to(device=dev).view(-1, 1, 1)
    cf = torch.where(mask, cf, torch.zeros_like(cf))

    c_re = cf[:, :, 0].unsqueeze(0)  # (1, H, M)
    c_im = cf[:, :, 1].unsqueeze(0)
    rot_re = (c_re * cos_t - c_im * sin_t) * float(sign)
    rot_im = (c_re * sin_t + c_im * cos_t) * float(sign)
    return _scatter_add_rope_pairs(
        kf, rot_re, rot_im, carrier.fast_pair_indices, carrier.rotary_dim, carrier.is_neox_style
    )


def estimate_fast_carrier_from_bias(
    k_bias: torch.Tensor,
    rotary_dim: int,
    block_size: int = SUB_BLOCK,
    base: float = 10000.0,
    max_fast_pairs: int = 16,
    is_neox_style: bool = True,
    threshold: float = math.pi / 2.0,
) -> DualBandCarrier:
    """Case A (Biased models e.g. Qwen2.5): extract APC-invariant ``c_fast`` from ``k_proj.bias``.

    Zero per-sequence state, 100% APC-invariant across all prompts.
    ``k_bias`` has shape ``(H, D)`` (or ``(D,)`` for a single head).
    """
    kb = torch.nan_to_num(k_bias.detach().float(), nan=0.0, posinf=_SCALE_CLAMP, neginf=-_SCALE_CLAMP)
    if kb.dim() == 1:
        kb = kb.unsqueeze(0)
    if kb.dim() != 2:
        raise ValueError(f"k_bias must be (H, D) or (D,), got {tuple(kb.shape)}")
    H = kb.shape[0]
    idx = select_fast_rope_pairs(
        rotary_dim, block_size=block_size, base=base,
        max_fast_pairs=max_fast_pairs, threshold=threshold, device=kb.device,
    )
    omega_all = rope_inv_freq(rotary_dim, base=base, device=kb.device)
    omega_fast = omega_all[idx] if idx.numel() > 0 else torch.empty((0,), device=kb.device)
    if idx.numel() == 0:
        c_fast = torch.zeros((H, 0, 2), dtype=torch.float16, device=kb.device)
        active = torch.zeros((H,), dtype=torch.bool, device=kb.device)
    else:
        re, im = _extract_rope_pairs(kb, idx, rotary_dim, is_neox_style=is_neox_style)
        c_fast = torch.stack([re, im], dim=-1).clamp(-_SCALE_CLAMP, _SCALE_CLAMP).to(torch.float16)
        active = c_fast.float().square().sum(dim=(1, 2)) > 1e-12
    return DualBandCarrier(
        c_fast=c_fast.contiguous(),
        fast_pair_indices=idx,
        omega_fast=omega_fast,
        active_mask=active,
        rotary_dim=int(rotary_dim),
        is_neox_style=bool(is_neox_style),
    )


def estimate_fast_carrier_from_block0(
    k_block0: torch.Tensor,
    positions0: Optional[torch.Tensor] = None,
    rotary_dim: Optional[int] = None,
    block_size: int = SUB_BLOCK,
    base: float = 10000.0,
    max_fast_pairs: int = 16,
    sink_count: int = 4,
    is_neox_style: bool = True,
    norm_guard_ratio: float = 0.95,
    threshold: float = math.pi / 2.0,
) -> DualBandCarrier:
    """Case B (Unbiased / QK-norm models): canonical Block-0 pre-RoPE fast-band carrier.

    Estimates ``c_fast = FP16(mean_{t >= sink_count} R_t^{-1} k_t|_{M_fast})`` strictly
    from Block 0 (the root of vLLM's APC prefix hash chain), guaranteeing 100% bit-exact
    APC sharing for all prompts sharing Block 0. Includes the per-head 0-cost norm guard:
    disables ``c_fast`` on head ``h`` if subtracting it fails to reduce Block-0 fast-band
    energy below ``norm_guard_ratio`` (default ``0.95``).

    Args:
        k_block0: ``(B0, H, D)`` post-RoPE keys of Block 0.
        positions0: optional ``(B0,)`` integer token positions (defaults to ``0..B0-1``).
        rotary_dim: RoPE dimension (defaults to ``D``).
    """
    if k_block0.dim() != 3:
        raise ValueError(f"expected (B0, H, D), got {tuple(k_block0.shape)}")
    B0, H, D = k_block0.shape
    rd = D if rotary_dim is None else int(rotary_dim)
    kf = torch.nan_to_num(k_block0.float(), nan=0.0, posinf=_SCALE_CLAMP, neginf=-_SCALE_CLAMP)
    dev = kf.device

    idx = select_fast_rope_pairs(
        rd, block_size=block_size, base=base,
        max_fast_pairs=max_fast_pairs, threshold=threshold, device=dev,
    )
    omega_all = rope_inv_freq(rd, base=base, device=dev)
    omega_fast = omega_all[idx] if idx.numel() > 0 else torch.empty((0,), device=dev)
    if idx.numel() == 0 or B0 == 0:
        return DualBandCarrier(
            c_fast=torch.zeros((H, idx.numel(), 2), dtype=torch.float16, device=dev),
            fast_pair_indices=idx,
            omega_fast=omega_fast,
            active_mask=torch.zeros((H,), dtype=torch.bool, device=dev),
            rotary_dim=rd,
            is_neox_style=bool(is_neox_style),
        )

    pos = (
        torch.arange(B0, device=dev, dtype=torch.float64)
        if positions0 is None
        else positions0.to(device=dev, dtype=torch.float64).reshape(B0)
    )
    start = min(max(int(sink_count), 0), max(B0 - 1, 0))
    k_use = kf[start:]  # (N, H, D)
    pos_use = pos[start:]  # (N,)

    re, im = _extract_rope_pairs(k_use, idx, rd, is_neox_style=is_neox_style)  # (N, H, M)
    theta = pos_use[:, None] * omega_fast.to(torch.float64)[None, :]  # (N, M)
    cos_t = torch.cos(theta).to(torch.float32).unsqueeze(1)  # (N, 1, M)
    sin_t = torch.sin(theta).to(torch.float32).unsqueeze(1)  # (N, 1, M)

    # Inverse 2D rotation R(-theta) = [[cos, sin], [-sin, cos]]
    pre_re = re * cos_t + im * sin_t
    pre_im = -re * sin_t + im * cos_t
    c_re = pre_re.mean(dim=0)  # (H, M)
    c_im = pre_im.mean(dim=0)  # (H, M)
    c_fp16 = torch.stack([c_re, c_im], dim=-1).clamp(-_SCALE_CLAMP, _SCALE_CLAMP).to(torch.float16)

    # Norm guard: check energy reduction on the fast band using the FP16 carrier
    cf = c_fp16.float()
    rot_re = cf[..., 0].unsqueeze(0) * cos_t - cf[..., 1].unsqueeze(0) * sin_t
    rot_im = cf[..., 0].unsqueeze(0) * sin_t + cf[..., 1].unsqueeze(0) * cos_t
    orig_e = (re.square() + im.square()).sum(dim=(0, 2))  # (H,)
    res_e = ((re - rot_re).square() + (im - rot_im).square()).sum(dim=(0, 2))  # (H,)
    active = (orig_e > 1e-12) & (res_e < float(norm_guard_ratio) * orig_e)
    c_fp16 = torch.where(active[:, None, None], c_fp16, torch.zeros_like(c_fp16))

    return DualBandCarrier(
        c_fast=c_fp16.contiguous(),
        fast_pair_indices=idx,
        omega_fast=omega_fast,
        active_mask=active,
        rotary_dim=rd,
        is_neox_style=bool(is_neox_style),
    )


def subtract_fast_carrier_post_rope(
    k_post_rope: torch.Tensor,
    positions: torch.Tensor,
    carrier: DualBandCarrier,
) -> torch.Tensor:
    """Subtract rotated fast-band carrier ``R_t c_fast`` from post-RoPE keys ``(T, H, D)``."""
    return _apply_fast_carrier_delta(k_post_rope, positions, carrier, sign=-1.0)


@dataclass
class NestedPlane0Block:
    """Plane 0 (Base ``S4D-2b``, 76 B/h/t at ``D=128, B=64``) — OLS-scaled base plane."""

    k_codes0: torch.Tensor  # (B, H, D//4) uint8
    v_codes0: torch.Tensor  # (B, H, D//4) uint8
    k_sc0: torch.Tensor     # (B, H) uint16 (FP16 OLS scale + bit-15 DC gate)
    v_sc0: torch.Tensor     # (B, H) uint16
    k_mu: torch.Tensor      # (H, D) fp16
    v_mu: torch.Tensor      # (H, D) fp16
    length: int = SUB_BLOCK

    @property
    def num_heads(self) -> int:
        return int(self.k_sc0.shape[1])


@dataclass
class NestedPlane1Side:
    """Separable Plane-1 residual refinement slab for ONE side (K or V, 34 B/h/t)."""

    codes1: torch.Tensor  # (B, H, D//4) uint8
    sc1: torch.Tensor     # (B, H) float16 positive scale
    length: int = SUB_BLOCK


@dataclass
class NestedBlockEncoding:
    """Native 2-plane ``Manifold-Nested`` block supporting O(1) 3-tier demotion."""

    plane0: NestedPlane0Block
    plane1_k: Optional[NestedPlane1Side]
    plane1_v: Optional[NestedPlane1Side]
    config: NestedLayoutConfig

    @property
    def tier(self) -> int:
        if self.plane1_k is not None and self.plane1_v is not None:
            return TIER_K4V4
        if self.plane1_k is not None:
            return TIER_K4V2
        return TIER_K2V2

    @property
    def has_k1(self) -> bool:
        return self.plane1_k is not None

    @property
    def has_v1(self) -> bool:
        return self.plane1_v is not None

    @property
    def bytes_per_head_per_token(self) -> float:
        return self.config.bytes_per_head_per_token(self.tier)

    def plane0_to_bytes(self) -> torch.Tensor:
        """Serialize Plane 0 to ``(H, plane0_bytes)`` uint8."""
        offs = self.config.plane0_layout()
        p0 = self.plane0
        H = p0.num_heads
        buf = torch.zeros((H, offs["total"][1]), dtype=torch.uint8, device=p0.k_codes0.device)

        def _flat(t: torch.Tensor) -> torch.Tensor:
            return t.permute(1, 0, *range(2, t.dim())).reshape(H, -1)

        for name, data in (
            ("k_codes0", _flat(p0.k_codes0)),
            ("v_codes0", _flat(p0.v_codes0)),
            ("k_sc0", _flat(p0.k_sc0).contiguous().view(torch.uint8).reshape(H, -1)),
            ("v_sc0", _flat(p0.v_sc0).contiguous().view(torch.uint8).reshape(H, -1)),
            ("k_mu", p0.k_mu.contiguous().view(torch.uint8).reshape(H, -1)),
            ("v_mu", p0.v_mu.contiguous().view(torch.uint8).reshape(H, -1)),
        ):
            s, e = offs[name]
            buf[:, s:e] = data.to(torch.uint8)
        return buf

    def _side_to_bytes(self, side: Optional[NestedPlane1Side]) -> Optional[torch.Tensor]:
        if side is None:
            return None
        offs = self.config.plane1_side_layout()
        H = self.plane0.num_heads
        buf = torch.zeros((H, offs["total"][1]), dtype=torch.uint8, device=side.codes1.device)
        c_flat = side.codes1.permute(1, 0, 2).reshape(H, -1)
        s_flat = side.sc1.permute(1, 0).contiguous().view(torch.uint8).reshape(H, -1)
        buf[:, offs["codes1"][0] : offs["codes1"][1]] = c_flat
        buf[:, offs["sc1"][0] : offs["sc1"][1]] = s_flat
        return buf

    def plane1_k_to_bytes(self) -> Optional[torch.Tensor]:
        return self._side_to_bytes(self.plane1_k)

    def plane1_v_to_bytes(self) -> Optional[torch.Tensor]:
        return self._side_to_bytes(self.plane1_v)

    def __getitem__(self, key: str) -> Optional[torch.Tensor]:
        if key == "k_codes0":
            return self.plane0.k_codes0
        if key == "v_codes0":
            return self.plane0.v_codes0
        if key == "k_sc0":
            return self.plane0.k_sc0
        if key == "v_sc0":
            return self.plane0.v_sc0
        if key == "k_mu":
            return self.plane0.k_mu
        if key == "v_mu":
            return self.plane0.v_mu
        if key == "k_codes1":
            return None if self.plane1_k is None else self.plane1_k.codes1
        if key == "k_sc1":
            return None if self.plane1_k is None else self.plane1_k.sc1
        if key == "v_codes1":
            return None if self.plane1_v is None else self.plane1_v.codes1
        if key == "v_sc1":
            return None if self.plane1_v is None else self.plane1_v.sc1
        raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        return key in (
            "k_codes0",
            "v_codes0",
            "k_sc0",
            "v_sc0",
            "k_mu",
            "v_mu",
            "k_codes1",
            "k_sc1",
            "v_codes1",
            "v_sc1",
        )

    def physical_bytes(self) -> int:
        """Exact resident tensor bytes (Plane 0 + live Plane 1-K + live Plane 1-V)."""
        p0 = self.plane0
        total = 0
        for t in (p0.k_codes0, p0.v_codes0, p0.k_sc0, p0.v_sc0, p0.k_mu, p0.v_mu):
            total += int(t.numel()) * int(t.element_size())
        if self.plane1_k is not None:
            total += int(self.plane1_k.codes1.numel()) * int(self.plane1_k.codes1.element_size())
            total += int(self.plane1_k.sc1.numel()) * int(self.plane1_k.sc1.element_size())
        if self.plane1_v is not None:
            total += int(self.plane1_v.codes1.numel()) * int(self.plane1_v.codes1.element_size())
            total += int(self.plane1_v.sc1.numel()) * int(self.plane1_v.sc1.element_size())
        return total


class ManifoldNestedDemotionController:
    """In-place O(1) runtime demotion controller for `Manifold-Nested` (`K4V4 -> K4V2 -> K2V2`).

    Manages per-page precision tiers (`TIER_K4V4=0`, `TIER_K4V2=1`, `TIER_K2V2=2`),
    separate physical Plane-1 K/V block IDs, per-sequence turn boundaries, and live
    KV-pressure watermarks so burst memory pressure across 16-64 parallel agents reclaims
    23.6% (Tier 1) or 47.2% (Tier 2) of KV blocks in O(1) with zero preemption, zero
    re-quantization, and zero CUDA-graph recapture — while keeping recent/tool-call turns
    strictly protected at `K4V4`.
    """

    def __init__(
        self,
        max_pages: int,
        device: torch.device | str = "cpu",
        *,
        high_water_mark: float = 0.85,
        critical_water_mark: float = 0.95,
        protected_recent_turns: int = 8,
        protected_recent_pages: int = 32,
        max_demote_tier: int = TIER_K2V2,
        protect_shared_apc: bool = True,
        on_blocks_freed: Optional[Any] = None,
        on_demotion_state_change: Optional[Any] = None,
    ) -> None:
        if max_demote_tier not in (TIER_K4V4, TIER_K4V2, TIER_K2V2):
            raise ValueError(f"invalid max_demote_tier {max_demote_tier!r}")
        self.max_pages = int(max_pages)
        self.device = torch.device(device)
        self.high_water_mark = float(high_water_mark)
        self.critical_water_mark = float(critical_water_mark)
        self.protected_recent_turns = max(0, int(protected_recent_turns))
        self.protected_recent_pages = max(0, int(protected_recent_pages))
        self.max_demote_tier = int(max_demote_tier)
        self.protect_shared_apc = bool(protect_shared_apc)
        self.on_blocks_freed = on_blocks_freed
        self.on_demotion_state_change = on_demotion_state_change
        self._last_demotion_active: bool = False
        self.tiers = torch.full(
            (self.max_pages,), TIER_K4V4, device=self.device, dtype=torch.int32
        )
        self._tiers_py: List[int] = [TIER_K4V4] * self.max_pages
        self.k1_blocks = torch.full(
            (self.max_pages,), -1, device=self.device, dtype=torch.int32
        )
        self.v1_blocks = torch.full(
            (self.max_pages,), -1, device=self.device, dtype=torch.int32
        )
        self._k1_py: List[int] = [-1] * self.max_pages
        self._v1_py: List[int] = [-1] * self.max_pages
        self._pages: Dict[int, Any] = {}
        self._active_seq_pages: Dict[int, List[int]] = {}
        self._seq_turn_starts: Dict[int, List[int]] = {}
        self._registered_pages: set[int] = set()
        self.freed_block_ids: List[int] = []
        self.num_demoted_pages: int = 0
        self.total_demotions_k4v2: int = 0
        self.total_demotions_k2v2: int = 0
        self.demotion_events: int = 0
        self.preemptions_avoided: int = 0

    def ensure_capacity(self, num_pages: int) -> None:
        if num_pages <= self.max_pages:
            return
        new_cap = max(int(num_pages), self.max_pages * 2)
        new_tiers = torch.full((new_cap,), TIER_K4V4, device=self.device, dtype=torch.int32)
        new_k1 = torch.full((new_cap,), -1, device=self.device, dtype=torch.int32)
        new_v1 = torch.full((new_cap,), -1, device=self.device, dtype=torch.int32)
        new_tiers[: self.max_pages].copy_(self.tiers)
        new_k1[: self.max_pages].copy_(self.k1_blocks)
        new_v1[: self.max_pages].copy_(self.v1_blocks)
        self.tiers = new_tiers
        self.k1_blocks = new_k1
        self.v1_blocks = new_v1
        grow = new_cap - self.max_pages
        self._tiers_py.extend([TIER_K4V4] * grow)
        self._k1_py.extend([-1] * grow)
        self._v1_py.extend([-1] * grow)
        self.max_pages = new_cap

    def register_page(
        self,
        page_idx: int,
        page_obj: Any = None,
        *,
        k1_blk_id: int = -1,
        v1_blk_id: int = -1,
        tier: int = TIER_K4V4,
    ) -> None:
        if not (0 <= page_idx < self.max_pages):
            raise IndexError(f"page_idx={page_idx} out of range [0, {self.max_pages})")
        prev_t = self._tiers_py[page_idx]
        new_t = int(tier)
        if prev_t != TIER_K4V4 and new_t == TIER_K4V4:
            self.num_demoted_pages = max(0, self.num_demoted_pages - 1)
        elif prev_t == TIER_K4V4 and new_t != TIER_K4V4:
            self.num_demoted_pages += 1
        self.tiers[page_idx] = new_t
        self._tiers_py[page_idx] = new_t
        self.k1_blocks[page_idx] = int(k1_blk_id)
        self._k1_py[page_idx] = int(k1_blk_id)
        self.v1_blocks[page_idx] = int(v1_blk_id)
        self._v1_py[page_idx] = int(v1_blk_id)
        self._registered_pages.add(int(page_idx))
        if page_obj is not None:
            self._pages[page_idx] = page_obj

    def get_tier(self, page_idx: int) -> int:
        return self._tiers_py[int(page_idx)]

    def get_page(self, page_idx: int) -> Any:
        return self._pages.get(page_idx)

    def has_nested_pages_for(self, page_indices: List[int]) -> bool:
        return bool(page_indices) and all(pid in self._pages for pid in page_indices)

    def evict_page(self, page_idx: int) -> None:
        """Drop resident nested tensors for a recycled physical block before rewrite."""
        pid = int(page_idx)
        self._pages.pop(pid, None)
        if 0 <= pid < self.max_pages:
            if self._tiers_py[pid] != TIER_K4V4:
                self.num_demoted_pages = max(0, self.num_demoted_pages - 1)
            self.tiers[pid] = TIER_K4V4
            self._tiers_py[pid] = TIER_K4V4
            self.k1_blocks[pid] = -1
            self._k1_py[pid] = -1
            self.v1_blocks[pid] = -1
            self._v1_py[pid] = -1

    @staticmethod
    def _page_physical_bytes(page_obj: Any) -> int:
        if page_obj is None:
            return 0
        if hasattr(page_obj, "physical_bytes") and callable(page_obj.physical_bytes):
            return int(page_obj.physical_bytes())
        total = 0
        if isinstance(page_obj, dict):
            for v in page_obj.values():
                if isinstance(v, torch.Tensor):
                    total += int(v.numel()) * int(v.element_size())
            return total
        p0 = getattr(page_obj, "plane0", None)
        if p0 is not None:
            for attr in ("k_codes0", "v_codes0", "k_sc0", "v_sc0", "k_mu", "v_mu"):
                t = getattr(p0, attr, None)
                if isinstance(t, torch.Tensor):
                    total += int(t.numel()) * int(t.element_size())
        for side_attr in ("plane1_k", "plane1_v"):
            side = getattr(page_obj, side_attr, None)
            if side is not None:
                for attr in ("codes1", "sc1"):
                    t = getattr(side, attr, None)
                    if isinstance(t, torch.Tensor):
                        total += int(t.numel()) * int(t.element_size())
        return total

    def physical_bytes(self, page_indices: Optional[List[int]] = None) -> int:
        """Exact physical tensor bytes currently allocated in `self._pages`."""
        if page_indices is not None:
            seen: set[int] = set()
            total = 0
            for pid in page_indices:
                ipid = int(pid)
                if ipid in seen:
                    continue
                seen.add(ipid)
                total += self._page_physical_bytes(self._pages.get(ipid))
            return total
        return sum(self._page_physical_bytes(p) for p in self._pages.values())

    def record_turn(self, seq_key: int, page_indices: List[int]) -> None:
        """Record a turn boundary for `seq_key` so recent turns stay protected at K4V4."""
        n_pages = len(page_indices)
        starts = self._seq_turn_starts.setdefault(int(seq_key), [])
        if not starts or starts[-1] < n_pages:
            starts.append(n_pages)
            if len(starts) > 512:
                del starts[:-256]

    def track_batch(
        self,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        block_size: int,
        *,
        num_blocks: int,
        is_prefill: bool = False,
        seq_keys: Optional[List[int]] = None,
        sl_list: Optional[List[int]] = None,
        bt_list: Optional[List[List[int]]] = None,
        max_blk: Optional[int] = None,
    ) -> Dict[int, List[int]]:
        """Register newly active pages from a live batch and record turn growth."""
        if block_table.numel() == 0 or seq_lens.numel() == 0 or block_size <= 0:
            return {}
        req_cap = num_blocks if max_blk is None else max(num_blocks, int(max_blk) + 1)
        if max_blk is None and bt_list is None:
            req_cap = max(num_blocks, int(block_table.max().item()) + 1)
        self.ensure_capacity(req_cap)
        B = min(int(block_table.shape[0]), int(seq_lens.shape[0]))
        max_cols = int(block_table.shape[1])
        sl_l = sl_list if sl_list is not None else seq_lens[:B].tolist()
        bt_l = bt_list if bt_list is not None else block_table[:B].tolist()
        batch_pages: Dict[int, List[int]] = {}
        for r in range(min(B, len(sl_l), len(bt_l))):
            sl_r = int(sl_l[r])
            if sl_r <= 0:
                continue
            n_p = min(max_cols, (sl_r + block_size - 1) // block_size)
            pids = [int(p) for p in bt_l[r][:n_p] if 0 <= int(p) < self.max_pages]
            if not pids:
                continue
            skey = int(seq_keys[r]) if seq_keys is not None and r < len(seq_keys) else r
            prev = self._active_seq_pages.get(skey, [])
            for pid in pids:
                if pid not in self._registered_pages:
                    # Synthetic unique Plane-1 IDs when not supplied by an external BlockPool
                    self.register_page(
                        pid,
                        k1_blk_id=num_blocks + pid,
                        v1_blk_id=2 * num_blocks + pid,
                        tier=TIER_K4V4,
                    )
            self._active_seq_pages[skey] = pids
            if is_prefill or len(pids) > len(prev):
                self.record_turn(skey, pids)
            batch_pages[skey] = pids
        return batch_pages

    def _protected_cutoff(self, seq_key: int, seq_page_indices: List[int]) -> int:
        n = len(seq_page_indices)
        cutoff = max(0, n - self.protected_recent_pages)
        starts = self._seq_turn_starts.get(int(seq_key))
        if starts and self.protected_recent_turns > 0:
            if len(starts) <= self.protected_recent_turns:
                turn_cutoff = 0
            else:
                turn_cutoff = int(starts[-(self.protected_recent_turns + 1)])
            # Respect whichever protection window preserves more recent context,
            # while honoring explicit small protected_recent_pages when turns are dense.
            cutoff = min(cutoff, max(0, turn_cutoff))
        return max(0, min(n, cutoff))

    @property
    def demotion_active(self) -> bool:
        """True whenever at least one resident page is demoted (signals UniSpec to throttle K)."""
        return self.num_demoted_pages > 0

    def _notify_demotion_state(self) -> None:
        cur = self.demotion_active
        if cur != self._last_demotion_active:
            self._last_demotion_active = cur
            if callable(self.on_demotion_state_change):
                self.on_demotion_state_change(cur)

    @property
    def num_active_pages(self) -> int:
        active: set[int] = set()
        for pids in self._active_seq_pages.values():
            active.update(pids)
        return len(active) if active else len(self._registered_pages)

    def effective_usage_ratio(self, total_blocks: int) -> float:
        """Compute effective KV usage accounting for reclaimed Plane-1 tiers (144/110/76 B)."""
        if total_blocks <= 0:
            return 0.0
        active: set[int] = set()
        for pids in self._active_seq_pages.values():
            active.update(pids)
        if not active:
            active = set(self._registered_pages)
        if not active:
            return 0.0
        weight = 0.0
        tiers_py = self._tiers_py
        for pid in active:
            t = tiers_py[pid]
            if t == TIER_K4V4:
                weight += 1.0
            elif t == TIER_K4V2:
                weight += 110.0 / 144.0
            else:
                weight += 76.0 / 144.0
        return weight / float(total_blocks)

    def demote_pages(
        self, page_indices: List[int], target_tier: int
    ) -> List[int]:
        """Demote specified pages monotonically (`K4V4 -> K4V2 -> K2V2`), returning freed Plane-1 IDs."""
        if target_tier not in (TIER_K4V4, TIER_K4V2, TIER_K2V2):
            raise ValueError(f"invalid target_tier {target_tier!r}")
        freed: List[int] = []
        demote_codec = None
        try:
            from . import codec as _codec

            demote_codec = getattr(_codec, "demote_nested_block", None)
        except Exception:  # pragma: no cover
            demote_codec = None

        for pid in page_indices:
            if not (0 <= pid < self.max_pages):
                continue
            cur = self._tiers_py[pid]
            if target_tier <= cur:
                continue  # monotonic demotion only (never promote dropped planes)
            if cur == TIER_K4V4 and target_tier > TIER_K4V4:
                self.num_demoted_pages += 1
            if target_tier >= TIER_K4V2 and cur < TIER_K4V2:
                v1 = self._v1_py[pid]
                if v1 >= 0:
                    freed.append(v1)
                    self.v1_blocks[pid] = -1
                    self._v1_py[pid] = -1
                self.total_demotions_k4v2 += 1
            if target_tier >= TIER_K2V2 and cur < TIER_K2V2:
                k1 = self._k1_py[pid]
                if k1 >= 0:
                    freed.append(k1)
                    self.k1_blocks[pid] = -1
                    self._k1_py[pid] = -1
                self.total_demotions_k2v2 += 1
            self.tiers[pid] = int(target_tier)
            self._tiers_py[pid] = int(target_tier)
            page_obj = self._pages.get(pid)
            if page_obj is not None:
                if isinstance(page_obj, dict):
                    if target_tier >= TIER_K4V2:
                        page_obj["v_codes1"] = None
                        page_obj["v_sc1"] = None
                    if target_tier >= TIER_K2V2:
                        page_obj["k_codes1"] = None
                        page_obj["k_sc1"] = None
                elif demote_codec is not None:
                    self._pages[pid] = demote_codec(page_obj, target_tier)
                else:
                    if target_tier >= TIER_K4V2 and hasattr(page_obj, "plane1_v"):
                        page_obj.plane1_v = None
                    if target_tier >= TIER_K2V2 and hasattr(page_obj, "plane1_k"):
                        page_obj.plane1_k = None
                page_obj = None
        if freed:
            self.freed_block_ids.extend(freed)
            if callable(self.on_blocks_freed):
                self.on_blocks_freed(freed)
        self._notify_demotion_state()
        return freed

    def demote_old_turns(
        self,
        seq_page_indices: List[int],
        *,
        protect_recent_pages: int = 2,
        target_tier: int = TIER_K4V2,
    ) -> List[int]:
        """Demote older turns while strictly protecting the most recent `protect_recent_pages`."""
        n = len(seq_page_indices)
        cutoff = max(0, n - max(0, int(protect_recent_pages)))
        return self.demote_pages(seq_page_indices[:cutoff], target_tier)

    def demote_under_pressure(
        self,
        seq_page_indices: List[int],
        free_ratio: float,
        *,
        protect_recent_pages: int = 2,
        low_watermark: float = 0.15,
        critical_watermark: float = 0.05,
        emergency_oom: bool = False,
    ) -> List[int]:
        """Automatic pressure-driven demotion: `free < 15% -> K4V2`, `free < 5% -> K2V2`
        (capped at `self.max_demote_tier` unless `emergency_oom=True`)."""
        if free_ratio >= low_watermark:
            return []
        target = TIER_K2V2 if free_ratio < critical_watermark else TIER_K4V2
        if not emergency_oom:
            target = min(target, self.max_demote_tier)
        if target <= TIER_K4V4:
            return []
        freed = self.demote_old_turns(
            seq_page_indices,
            protect_recent_pages=protect_recent_pages,
            target_tier=target,
        )
        if freed:
            self.demotion_events += 1
            self.preemptions_avoided += 1
        return freed

    def check_and_demote(
        self,
        total_blocks: int,
        *,
        usage_ratio: Optional[float] = None,
        emergency_oom: bool = False,
    ) -> List[int]:
        """Live automatic pressure check across all tracked parallel agents.

        Demotes old turns (`K4V4 -> K4V2` above `high_water_mark`, `-> K2V2` above
        `critical_water_mark`, capped at `self.max_demote_tier` unless `emergency_oom=True`)
        while keeping every agent's recent turns/pages at `K4V4`.
        """
        if total_blocks <= 0 or not self._active_seq_pages:
            return []
        eff_usage = (
            float(usage_ratio)
            if usage_ratio is not None
            else self.effective_usage_ratio(total_blocks)
        )
        if eff_usage < self.high_water_mark:
            return []
        target = TIER_K2V2 if eff_usage >= self.critical_water_mark else TIER_K4V2
        if not emergency_oom:
            target = min(target, self.max_demote_tier)
        if target <= TIER_K4V4:
            return []
        # Never demote any page that belongs to the protected recent tail of ANY active agent,
        # OR any shared APC prefix page referenced by >= 2 active agents.
        page_refs: Dict[int, int] = {}
        protected: set[int] = set()
        candidates: List[int] = []
        seen_cand: set[int] = set()
        for skey, pids in self._active_seq_pages.items():
            for pid in set(pids):
                page_refs[pid] = page_refs.get(pid, 0) + 1
            cutoff = self._protected_cutoff(skey, pids)
            protected.update(pids[cutoff:])
            for pid in pids[:cutoff]:
                if pid not in seen_cand:
                    seen_cand.add(pid)
                    candidates.append(pid)
        if self.protect_shared_apc:
            for pid, cnt in page_refs.items():
                if cnt >= 2:
                    protected.add(pid)
        demote_list = [pid for pid in candidates if pid not in protected]
        freed = self.demote_pages(demote_list, target)
        if freed:
            self.demotion_events += 1
            self.preemptions_avoided += 1
        return freed

    def stats(self) -> Dict[str, Any]:
        """Snapshot of live demotion & tier distribution telemetry."""
        active: set[int] = set()
        for pids in self._active_seq_pages.values():
            active.update(pids)
        if not active:
            active = set(self._registered_pages)
        counts = {TIER_K4V4: 0, TIER_K4V2: 0, TIER_K2V2: 0}
        tiers_py = self._tiers_py
        for pid in active:
            t = tiers_py[pid]
            counts[t] = counts.get(t, 0) + 1
        return {
            "active_seqs": len(self._active_seq_pages),
            "active_pages": len(active),
            "nested_pages_count": len(self._pages),
            "physical_bytes": self.physical_bytes(),
            "pages_k4v4": counts[TIER_K4V4],
            "pages_k4v2": counts[TIER_K4V2],
            "pages_k2v2": counts[TIER_K2V2],
            "total_demotions_k4v2": self.total_demotions_k4v2,
            "total_demotions_k2v2": self.total_demotions_k2v2,
            "demotion_events": self.demotion_events,
            "preemptions_avoided": self.preemptions_avoided,
            "reclaimed_plane1_blocks": len(self.freed_block_ids),
            "high_water_mark": self.high_water_mark,
            "critical_water_mark": self.critical_water_mark,
            "protected_recent_turns": self.protected_recent_turns,
            "protected_recent_pages": self.protected_recent_pages,
            "max_demote_tier": self.max_demote_tier,
        }


