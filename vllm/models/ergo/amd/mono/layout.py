# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The shapes the Ergo layer launch is built for: one TP8 + EP8 rank of
Amazon-FMR/Ergo, and the addresses of the MXFP4 routed experts as vLLM's AITER
MXFP4 MoE holds them. Plain integer arithmetic: the same functions index a
tensor on the host (the tests) and build an address from traced values in a
kernel."""

TP = 8
SUPPORTED_TPS = (4, 8)

# the checkpoint's config (``SHAPE_NAMES``)
HIDDEN = 8192
HEADS, KV_HEADS, HEAD_DIM = 64, 8, 128
EXPERTS, TOPK, INTER = 256, 8, 4096
SHARED_INTER = 8192
ROUTED_SCALE = 2.8284271247461903

SHAPE_NAMES = (
    "hidden_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "num_experts",
    "num_experts_per_tok",
    "moe_intermediate_size",
    "shared_intermediate_size",
)
SHAPES = (HIDDEN, HEADS, KV_HEADS, HEAD_DIM, EXPERTS, TOPK, INTER, SHARED_INTER)


def core(tp: int = TP) -> int:
    """Wo's K a rank holds (TP4: 2048, TP8: 1024)."""
    return HEADS // tp * HEAD_DIM


def local(tp: int = TP) -> int:
    """Routed experts a rank holds (EP, whole experts; TP4: 64, TP8: 32)."""
    return EXPERTS // tp


def si(tp: int = TP) -> int:
    """The shared expert's intermediate a rank holds (TP4: 2048, TP8: 1024)."""
    return SHARED_INTER // tp


def qh(tp: int = TP) -> int:
    return HEADS // tp


def kvh(tp: int = TP) -> int:
    return KV_HEADS // tp


def qkv_rows(tp: int = TP) -> int:
    return (qh(tp) + 2 * kvh(tp)) * HEAD_DIM


# derived, default TP8
CORE = core(TP)
LOCAL = local(TP)
SI = si(TP)

ROWS = 16  # a weight row group
TILE_M = 16  # an MFMA token tile
FP4_STEP = 128  # K a scaled MFMA step covers
COLS = 128  # hidden columns a boundary task owns
NRED = HIDDEN // COLS  # 64 boundary tasks
QBLOCK = 32  # an MX block

# rows a launch: up to two 16-row MFMA token tiles
MAX_TOKENS = 32
# rows a TP-sharded experts launch: a 16-row build's LDS exceeds what a CTA
# can use
TPX_MAX_TOKENS = TILE_M - 1


def ntiles(s: int) -> int:
    return (s + TILE_M - 1) // TILE_M


def s_pad(s: int) -> int:
    return TILE_M * ntiles(s)


def need(ok: bool, what: str) -> None:
    if not ok:
        raise ValueError(what)


# ---------------------------------------------------------------- MXFP4 experts
# AITER's ``shuffle_weight_a16w4(w, 16, gate_up=False)``: an expert's
# ``[N, K / 2]`` fp4x2 as ``[N / 16][K / 128][4 lane groups][16 rows][16 B]``:
# a 16-row group's 128-K step is 1 KB, lane (g, r) = 16 g + r holds row r's
# fp4 K 32 g .. 32 g + 31 (16 B).


def fp4_group_bytes(k):
    """Bytes of one 16-row group of an fp4 weight with K = `k`."""
    return ROWS * k // 2


def fp4_tile_dword(rg, k, st, lane):
    """Dword of lane `lane`'s 16 B of 16-row group `rg` at K step `st`
    (one expert's weight, K = `k`)."""
    return (rg * fp4_group_bytes(k) + st * 1024 + lane * 16) // 4


def fp4_row_dword(row, k, st, b, g):
    """gfx942 (the checkpoint's row-major `[N, K / 2]`, two fp4 a byte, the
    lower K in the low nibble): the dword of row `row` (of one expert's weight,
    K = `k`) that holds K 32 b + 8 g .. + 8 of K step `st`, the 8 values lane
    group `g` gives the FP8 MFMA of block `b`."""
    return (row * (k // 2) + st * 64 + 16 * b + 4 * g) // 4


def w1_expert_bytes():
    return INTER * HIDDEN // 2


def w2_expert_bytes():
    return HIDDEN * INTER // 2


# AITER's ``shuffle_scale_a16w4(s, E, gate_up=False)``: the e8m0 scales
# ``[E N, K / 32]`` as ``[E][N / 32][K / 256][4 lane groups][16 rows][2 K steps]
# [2 row groups]``: a dword holds one row's (lane g, r) scales of the K steps
# 2 j, 2 j + 1 for the row groups 2 p, 2 p + 1; byte (st % 2) 2 + rg % 2.


def scale_dword(e, n_rows, k, rg, st, lane):
    """Dword of expert `e`'s scale word for lane `lane` at 16-row group
    `rg`, K step `st` (an expert has `n_rows` rows, K = `k`)."""
    k1 = k // 256
    return ((e * (n_rows // 32) + rg // 2) * k1 + st // 2) * 64 + lane


def scale_byte(rg, st):
    """The byte of `scale_dword`'s word that holds (`rg`, `st`)."""
    return (st % 2) * 2 + rg % 2


# ---------------------------------------------------------------- MXFP8 rows
# The activation rows of the scaled MFMA's FP8 operand: e4m3 codes row-major
# ``[rows, K]`` and one e8m0 byte a 32-K block ``[rows, K / 32]``. Lane (g, r)
# of a 128-K step reads K 16 g .. 16 g + 15 and 64 + 16 g .. 64 + 16 g + 15 of
# its row (the operand layout that pairs with the FP4 operand's K 32 g ..).
