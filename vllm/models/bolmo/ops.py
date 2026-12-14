# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused Triton kernels and GPU reverse trie for Bolmo byte-level models."""

from collections.abc import Sequence

import torch
from transformers import AutoTokenizer

from vllm.triton_utils import tl, triton

_CHARS_TO_BYTES: dict[str, int] = {
    "Ā": 0,
    "ā": 1,
    "Ă": 2,
    "ă": 3,
    "Ą": 4,
    "ą": 5,
    "Ć": 6,
    "ć": 7,
    "Ĉ": 8,
    "ĉ": 9,
    "Ċ": 10,
    "ċ": 11,
    "Č": 12,
    "č": 13,
    "Ď": 14,
    "ď": 15,
    "Đ": 16,
    "đ": 17,
    "Ē": 18,
    "ē": 19,
    "Ĕ": 20,
    "ĕ": 21,
    "Ė": 22,
    "ė": 23,
    "Ę": 24,
    "ę": 25,
    "Ě": 26,
    "ě": 27,
    "Ĝ": 28,
    "ĝ": 29,
    "Ğ": 30,
    "ğ": 31,
    "Ġ": 32,
    "!": 33,
    '"': 34,
    "#": 35,
    "$": 36,
    "%": 37,
    "&": 38,
    "'": 39,
    "(": 40,
    ")": 41,
    "*": 42,
    "+": 43,
    ",": 44,
    "-": 45,
    ".": 46,
    "/": 47,
    "0": 48,
    "1": 49,
    "2": 50,
    "3": 51,
    "4": 52,
    "5": 53,
    "6": 54,
    "7": 55,
    "8": 56,
    "9": 57,
    ":": 58,
    ";": 59,
    "<": 60,
    "=": 61,
    ">": 62,
    "?": 63,
    "@": 64,
    "A": 65,
    "B": 66,
    "C": 67,
    "D": 68,
    "E": 69,
    "F": 70,
    "G": 71,
    "H": 72,
    "I": 73,
    "J": 74,
    "K": 75,
    "L": 76,
    "M": 77,
    "N": 78,
    "O": 79,
    "P": 80,
    "Q": 81,
    "R": 82,
    "S": 83,
    "T": 84,
    "U": 85,
    "V": 86,
    "W": 87,
    "X": 88,
    "Y": 89,
    "Z": 90,
    "[": 91,
    "\\": 92,
    "]": 93,
    "^": 94,
    "_": 95,
    "`": 96,
    "a": 97,
    "b": 98,
    "c": 99,
    "d": 100,
    "e": 101,
    "f": 102,
    "g": 103,
    "h": 104,
    "i": 105,
    "j": 106,
    "k": 107,
    "l": 108,
    "m": 109,
    "n": 110,
    "o": 111,
    "p": 112,
    "q": 113,
    "r": 114,
    "s": 115,
    "t": 116,
    "u": 117,
    "v": 118,
    "w": 119,
    "x": 120,
    "y": 121,
    "z": 122,
    "{": 123,
    "|": 124,
    "}": 125,
    "~": 126,
    "ġ": 127,
    "Ģ": 128,
    "ģ": 129,
    "Ĥ": 130,
    "ĥ": 131,
    "Ħ": 132,
    "ħ": 133,
    "Ĩ": 134,
    "ĩ": 135,
    "Ī": 136,
    "ī": 137,
    "Ĭ": 138,
    "ĭ": 139,
    "Į": 140,
    "į": 141,
    "İ": 142,
    "ı": 143,
    "Ĳ": 144,
    "ĳ": 145,
    "Ĵ": 146,
    "ĵ": 147,
    "Ķ": 148,
    "ķ": 149,
    "ĸ": 150,
    "Ĺ": 151,
    "ĺ": 152,
    "Ļ": 153,
    "ļ": 154,
    "Ľ": 155,
    "ľ": 156,
    "Ŀ": 157,
    "ŀ": 158,
    "Ł": 159,
    "ł": 160,
    "¡": 161,
    "¢": 162,
    "£": 163,
    "¤": 164,
    "¥": 165,
    "¦": 166,
    "§": 167,
    "¨": 168,
    "©": 169,
    "ª": 170,
    "«": 171,
    "¬": 172,
    "Ń": 173,
    "®": 174,
    "¯": 175,
    "°": 176,
    "±": 177,
    "²": 178,
    "³": 179,
    "´": 180,
    "µ": 181,
    "¶": 182,
    "·": 183,
    "¸": 184,
    "¹": 185,
    "º": 186,
    "»": 187,
    "¼": 188,
    "½": 189,
    "¾": 190,
    "¿": 191,
    "À": 192,
    "Á": 193,
    "Â": 194,
    "Ã": 195,
    "Ä": 196,
    "Å": 197,
    "Æ": 198,
    "Ç": 199,
    "È": 200,
    "É": 201,
    "Ê": 202,
    "Ë": 203,
    "Ì": 204,
    "Í": 205,
    "Î": 206,
    "Ï": 207,
    "Ð": 208,
    "Ñ": 209,
    "Ò": 210,
    "Ó": 211,
    "Ô": 212,
    "Õ": 213,
    "Ö": 214,
    "×": 215,
    "Ø": 216,
    "Ù": 217,
    "Ú": 218,
    "Û": 219,
    "Ü": 220,
    "Ý": 221,
    "Þ": 222,
    "ß": 223,
    "à": 224,
    "á": 225,
    "â": 226,
    "ã": 227,
    "ä": 228,
    "å": 229,
    "æ": 230,
    "ç": 231,
    "è": 232,
    "é": 233,
    "ê": 234,
    "ë": 235,
    "ì": 236,
    "í": 237,
    "î": 238,
    "ï": 239,
    "ð": 240,
    "ñ": 241,
    "ò": 242,
    "ó": 243,
    "ô": 244,
    "õ": 245,
    "ö": 246,
    "÷": 247,
    "ø": 248,
    "ù": 249,
    "ú": 250,
    "û": 251,
    "ü": 252,
    "ý": 253,
    "þ": 254,
    "ÿ": 255,
}


@triton.jit
def _fused_mlstm_step_norm_gate_kernel(
    slot_ids_ptr,
    proj_ptr,
    proj_stride,
    mat_c_ptr,
    vec_n_ptr,
    sca_m_ptr,
    norm_w_ptr,
    out_ptr,
    qk_scale,
    mlstm_eps,
    norm_eps,
    soft_cap_val,
    NH: tl.constexpr,
    DHQK: tl.constexpr,
    DHHV: tl.constexpr,
    BLOCK_DQK: tl.constexpr,
    BLOCK_DHV: tl.constexpr,
):
    pid_bnh = tl.program_id(0)
    idx_b = pid_bnh // NH
    idx_h = pid_bnh % NH

    offs_dhv = tl.arange(0, BLOCK_DHV)
    mask_dhv = offs_dhv < DHHV
    v_dim = NH * DHHV
    out_ptrs = out_ptr + idx_b * v_dim + idx_h * DHHV + offs_dhv

    slot = tl.load(slot_ids_ptr + idx_b)
    if slot < 0:
        tl.store(out_ptrs, 0.0, mask=mask_dhv)
        return

    qk_dim = NH * DHQK
    row_ptr = proj_ptr + idx_b * proj_stride
    i_raw = tl.load(row_ptr + 2 * qk_dim + 2 * v_dim + idx_h).to(tl.float32)
    f_raw = tl.load(row_ptr + 2 * qk_dim + 2 * v_dim + NH + idx_h).to(tl.float32)

    # tanh(z) = 1 - 2 / (exp(2z) + 1), capped smoothly without overflow
    i_z = tl.minimum(tl.maximum(i_raw / soft_cap_val, -20.0), 20.0)
    f_z = tl.minimum(tl.maximum(f_raw / soft_cap_val, -20.0), 20.0)
    i_val = soft_cap_val * (1.0 - 2.0 / (tl.exp(2.0 * i_z) + 1.0))
    f_val = soft_cap_val * (1.0 - 2.0 / (tl.exp(2.0 * f_z) + 1.0))

    f_log = -tl.where(
        f_val >= 0.0,
        tl.log(1.0 + tl.exp(-f_val)),
        -f_val + tl.log(1.0 + tl.exp(f_val)),
    )

    slot_nh = slot * NH + idx_h
    m_old = tl.load(sca_m_ptr + slot_nh).to(tl.float32)
    m_new = tl.maximum(f_log + m_old, i_val)

    max_val = tl.exp(-m_new)
    f_act = tl.exp(f_log + m_old - m_new)
    i_act = tl.exp(i_val - m_new)

    v_val = tl.load(
        row_ptr + 2 * qk_dim + idx_h * DHHV + offs_dhv, mask=mask_dhv, other=0.0
    ).to(tl.float32)

    h_num = tl.zeros((BLOCK_DHV,), dtype=tl.float32)
    qn_dot = tl.zeros((), dtype=tl.float32)

    c_base = mat_c_ptr + slot_nh * (DHQK * DHHV)
    n_base = vec_n_ptr + slot_nh * DHQK
    q_base = row_ptr + idx_h * DHQK
    k_base = row_ptr + qk_dim + idx_h * DHQK

    num_dqk = triton.cdiv(DHQK, BLOCK_DQK)
    for i_qk in range(num_dqk):
        offs_dqk = i_qk * BLOCK_DQK + tl.arange(0, BLOCK_DQK)
        mask_dqk = offs_dqk < DHQK
        mask_2d = mask_dqk[:, None] & mask_dhv[None, :]

        q_val = (
            tl.load(q_base + offs_dqk, mask=mask_dqk, other=0.0).to(tl.float32)
            * qk_scale
        )
        k_val = tl.load(k_base + offs_dqk, mask=mask_dqk, other=0.0).to(tl.float32)
        n_old = tl.load(n_base + offs_dqk, mask=mask_dqk, other=0.0).to(tl.float32)

        c_ptrs = c_base + offs_dqk[:, None] * DHHV + offs_dhv[None, :]
        c_old = tl.load(c_ptrs, mask=mask_2d, other=0.0).to(tl.float32)

        c_new = f_act * c_old + i_act * (k_val[:, None] * v_val[None, :])
        n_new = f_act * n_old + i_act * k_val

        tl.store(c_ptrs, c_new, mask=mask_2d)
        tl.store(n_base + offs_dqk, n_new, mask=mask_dqk)

        h_num += tl.sum(q_val[:, None] * c_new, axis=0)
        qn_dot += tl.sum(q_val * n_new, axis=0)

    h_raw = h_num / (tl.maximum(tl.abs(qn_dot), max_val) + mlstm_eps)
    h_masked = tl.where(mask_dhv, h_raw, 0.0)
    mean = tl.sum(h_masked, axis=0) / DHHV
    diff = tl.where(mask_dhv, h_raw - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / DHHV
    inv_std = tl.rsqrt(var + norm_eps)

    nw = tl.load(norm_w_ptr + idx_h * DHHV + offs_dhv, mask=mask_dhv, other=1.0).to(
        tl.float32
    )
    o_pre = tl.load(
        row_ptr + 2 * qk_dim + v_dim + idx_h * DHHV + offs_dhv, mask=mask_dhv, other=0.0
    ).to(tl.float32)
    h_normed = (diff * inv_std * nw).to(out_ptr.dtype.element_ty).to(tl.float32)
    o_gate = tl.sigmoid(o_pre).to(out_ptr.dtype.element_ty).to(tl.float32)
    tl.store(out_ptrs, (o_gate * h_normed).to(out_ptr.dtype.element_ty), mask=mask_dhv)
    # Write scalar m_new after all warps pass the cross-warp tl.sum reductions above,
    # eliminating any intra-CTA warp read-after-write race on sca_m_ptr[slot_nh].
    tl.store(sca_m_ptr + slot_nh, m_new)


def fused_mlstm_step_norm_gate(
    slot_ids: torch.Tensor,
    proj: torch.Tensor,
    mat_c_pool: torch.Tensor,
    vec_n_pool: torch.Tensor,
    sca_m_pool: torch.Tensor,
    norm_weight: torch.Tensor,
    num_heads: int,
    dh_qk: int,
    dh_v: int,
    *,
    mlstm_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    gate_soft_cap: float = 15.0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute fused mLSTM step, MultiHeadLayerNorm, and output gate."""
    b_bkt = int(proj.shape[0])
    v_dim = num_heads * dh_v
    if out is None:
        out = torch.empty((b_bkt, v_dim), device=proj.device, dtype=proj.dtype)
    block_dqk = min(64, triton.next_power_of_2(dh_qk))
    block_dhv = triton.next_power_of_2(dh_v)
    assert block_dhv >= dh_v
    _fused_mlstm_step_norm_gate_kernel[(b_bkt * num_heads,)](
        slot_ids,
        proj,
        proj.stride(0),
        mat_c_pool,
        vec_n_pool,
        sca_m_pool,
        norm_weight,
        out,
        float(dh_qk**-0.5),
        float(mlstm_eps),
        float(norm_eps),
        float(gate_soft_cap),
        NH=num_heads,
        DHQK=dh_qk,
        DHHV=dh_v,
        BLOCK_DQK=block_dqk,
        BLOCK_DHV=block_dhv,
    )
    return out


@triton.jit
def _mlstm_seq_scan_kernel(
    proj_ptr,
    proj_stride,
    mat_c_ptr,
    vec_n_ptr,
    sca_m_ptr,
    norm_w_ptr,
    out_ptr,
    seq_len,
    slot_id,
    qk_scale,
    mlstm_eps,
    norm_eps,
    soft_cap_val,
    RESET_FIRST: tl.constexpr,
    NH: tl.constexpr,
    DHQK: tl.constexpr,
    DHHV: tl.constexpr,
    BLOCK_DHV: tl.constexpr,
):
    idx_h = tl.program_id(0)
    offs_dhv = tl.arange(0, BLOCK_DHV)
    mask_dhv = offs_dhv < DHHV
    offs_dqk = tl.arange(0, DHQK)
    mask_2d = (offs_dqk[:, None] < DHQK) & mask_dhv[None, :]

    qk_dim = NH * DHQK
    v_dim = NH * DHHV
    slot_nh = slot_id * NH + idx_h
    c_base = mat_c_ptr + slot_nh * (DHQK * DHHV)
    n_base = vec_n_ptr + slot_nh * DHQK
    c_ptrs = c_base + offs_dqk[:, None] * DHHV + offs_dhv[None, :]

    if RESET_FIRST:
        c_state = tl.zeros((DHQK, BLOCK_DHV), dtype=tl.float32)
        n_state = tl.zeros((DHQK,), dtype=tl.float32)
        m_state = tl.zeros((), dtype=tl.float32)
    else:
        c_state = tl.load(c_ptrs, mask=mask_2d, other=0.0).to(tl.float32)
        n_state = tl.load(n_base + offs_dqk).to(tl.float32)
        m_state = tl.load(sca_m_ptr + slot_nh).to(tl.float32)

    nw = tl.load(norm_w_ptr + idx_h * DHHV + offs_dhv, mask=mask_dhv, other=1.0).to(
        tl.float32
    )

    for t in range(seq_len):
        row_ptr = proj_ptr + t * proj_stride
        i_raw = tl.load(row_ptr + 2 * qk_dim + 2 * v_dim + idx_h).to(tl.float32)
        f_raw = tl.load(row_ptr + 2 * qk_dim + 2 * v_dim + NH + idx_h).to(tl.float32)

        i_z = tl.minimum(tl.maximum(i_raw / soft_cap_val, -20.0), 20.0)
        i_val = soft_cap_val * (1.0 - 2.0 / (tl.exp(2.0 * i_z) + 1.0))

        if RESET_FIRST and t == 0:
            f_val = -100000.0
        else:
            f_z = tl.minimum(tl.maximum(f_raw / soft_cap_val, -20.0), 20.0)
            f_val = soft_cap_val * (1.0 - 2.0 / (tl.exp(2.0 * f_z) + 1.0))

        f_log = -tl.where(
            f_val >= 0.0,
            tl.log(1.0 + tl.exp(-f_val)),
            -f_val + tl.log(1.0 + tl.exp(f_val)),
        )
        m_new = tl.maximum(f_log + m_state, i_val)
        f_act = tl.exp(f_log + m_state - m_new)
        i_act = tl.exp(i_val - m_new)
        m_state = m_new

        q_val = tl.load(row_ptr + idx_h * DHQK + offs_dqk).to(tl.float32) * qk_scale
        k_val = tl.load(row_ptr + qk_dim + idx_h * DHQK + offs_dqk).to(tl.float32)
        v_val = tl.load(
            row_ptr + 2 * qk_dim + idx_h * DHHV + offs_dhv, mask=mask_dhv, other=0.0
        ).to(tl.float32)

        c_state = f_act * c_state + i_act * (k_val[:, None] * v_val[None, :])
        n_state = f_act * n_state + i_act * k_val

        h_num = tl.sum(q_val[:, None] * c_state, axis=0)
        qn_dot = tl.sum(q_val * n_state, axis=0)
        h_raw = h_num / (tl.maximum(tl.abs(qn_dot), tl.exp(-m_state)) + mlstm_eps)

        h_masked = tl.where(mask_dhv, h_raw, 0.0)
        mean = tl.sum(h_masked, axis=0) / DHHV
        diff = tl.where(mask_dhv, h_raw - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / DHHV
        inv_std = tl.rsqrt(var + norm_eps)

        o_pre = tl.load(
            row_ptr + 2 * qk_dim + v_dim + idx_h * DHHV + offs_dhv,
            mask=mask_dhv,
            other=0.0,
        ).to(tl.float32)
        h_normed = (diff * inv_std * nw).to(out_ptr.dtype.element_ty).to(tl.float32)
        o_gate = tl.sigmoid(o_pre).to(out_ptr.dtype.element_ty).to(tl.float32)
        tl.store(
            out_ptr + t * v_dim + idx_h * DHHV + offs_dhv,
            (o_gate * h_normed).to(out_ptr.dtype.element_ty),
            mask=mask_dhv,
        )

    tl.store(c_ptrs, c_state, mask=mask_2d)
    tl.store(n_base + offs_dqk, n_state)
    tl.store(sca_m_ptr + slot_nh, m_state)


def mlstm_sequence_scan(
    proj_seq: torch.Tensor,
    slot_id: int,
    mat_c_pool: torch.Tensor,
    vec_n_pool: torch.Tensor,
    sca_m_pool: torch.Tensor,
    norm_weight: torch.Tensor,
    num_heads: int,
    dh_qk: int,
    dh_v: int,
    reset_first_step: bool,
    *,
    mlstm_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    gate_soft_cap: float = 15.0,
) -> torch.Tensor:
    """Scan a `[S, proj_dim]` prefill slice through mLSTM + MultiHeadLayerNorm + gate on
    GPU.
    """
    seq_len = int(proj_seq.shape[0])
    v_dim = num_heads * dh_v
    out = torch.empty((seq_len, v_dim), device=proj_seq.device, dtype=proj_seq.dtype)
    if seq_len == 0:
        return out
    block_dhv = triton.next_power_of_2(dh_v)
    assert triton.next_power_of_2(dh_qk) == dh_qk
    _mlstm_seq_scan_kernel[(num_heads,)](
        proj_seq,
        proj_seq.stride(0),
        mat_c_pool,
        vec_n_pool,
        sca_m_pool,
        norm_weight,
        out,
        seq_len,
        int(slot_id),
        float(dh_qk**-0.5),
        float(mlstm_eps),
        float(norm_eps),
        float(gate_soft_cap),
        RESET_FIRST=bool(reset_first_step),
        NH=num_heads,
        DHQK=dh_qk,
        DHHV=dh_v,
        BLOCK_DHV=block_dhv,
    )
    return out


@triton.jit
def _mlstm_varlen_scan_kernel(
    proj_ptr,
    proj_stride,
    cu_seqlens_ptr,
    slot_ids_ptr,
    reset_flags_ptr,
    mat_c_ptr,
    vec_n_ptr,
    sca_m_ptr,
    norm_w_ptr,
    out_ptr,
    qk_scale,
    mlstm_eps,
    norm_eps,
    soft_cap_val,
    NH: tl.constexpr,
    DHQK: tl.constexpr,
    DHHV: tl.constexpr,
    BLOCK_DHV: tl.constexpr,
):
    pid = tl.program_id(0)
    seq_i = pid // NH
    idx_h = pid % NH

    t_start = tl.load(cu_seqlens_ptr + seq_i)
    t_end = tl.load(cu_seqlens_ptr + seq_i + 1)
    if t_end <= t_start:
        return
    slot_id = tl.load(slot_ids_ptr + seq_i)
    reset_first = tl.load(reset_flags_ptr + seq_i) != 0

    offs_dhv = tl.arange(0, BLOCK_DHV)
    mask_dhv = offs_dhv < DHHV
    offs_dqk = tl.arange(0, DHQK)
    mask_2d = (offs_dqk[:, None] < DHQK) & mask_dhv[None, :]

    qk_dim = NH * DHQK
    v_dim = NH * DHHV
    slot_nh = slot_id * NH + idx_h
    c_base = mat_c_ptr + slot_nh * (DHQK * DHHV)
    n_base = vec_n_ptr + slot_nh * DHQK
    c_ptrs = c_base + offs_dqk[:, None] * DHHV + offs_dhv[None, :]

    if reset_first:
        c_state = tl.zeros((DHQK, BLOCK_DHV), dtype=tl.float32)
        n_state = tl.zeros((DHQK,), dtype=tl.float32)
        m_state = tl.zeros((), dtype=tl.float32)
    else:
        c_state = tl.load(c_ptrs, mask=mask_2d, other=0.0).to(tl.float32)
        n_state = tl.load(n_base + offs_dqk).to(tl.float32)
        m_state = tl.load(sca_m_ptr + slot_nh).to(tl.float32)

    nw = tl.load(norm_w_ptr + idx_h * DHHV + offs_dhv, mask=mask_dhv, other=1.0).to(
        tl.float32
    )

    for t in range(t_start, t_end):
        row_ptr = proj_ptr + t * proj_stride
        i_raw = tl.load(row_ptr + 2 * qk_dim + 2 * v_dim + idx_h).to(tl.float32)
        f_raw = tl.load(row_ptr + 2 * qk_dim + 2 * v_dim + NH + idx_h).to(tl.float32)

        i_z = tl.minimum(tl.maximum(i_raw / soft_cap_val, -20.0), 20.0)
        i_val = soft_cap_val * (1.0 - 2.0 / (tl.exp(2.0 * i_z) + 1.0))

        if reset_first and t == t_start:
            f_val = -100000.0
        else:
            f_z = tl.minimum(tl.maximum(f_raw / soft_cap_val, -20.0), 20.0)
            f_val = soft_cap_val * (1.0 - 2.0 / (tl.exp(2.0 * f_z) + 1.0))

        f_log = -tl.where(
            f_val >= 0.0,
            tl.log(1.0 + tl.exp(-f_val)),
            -f_val + tl.log(1.0 + tl.exp(f_val)),
        )
        m_new = tl.maximum(f_log + m_state, i_val)
        f_act = tl.exp(f_log + m_state - m_new)
        i_act = tl.exp(i_val - m_new)
        m_state = m_new

        q_val = tl.load(row_ptr + idx_h * DHQK + offs_dqk).to(tl.float32) * qk_scale
        k_val = tl.load(row_ptr + qk_dim + idx_h * DHQK + offs_dqk).to(tl.float32)
        v_val = tl.load(
            row_ptr + 2 * qk_dim + idx_h * DHHV + offs_dhv, mask=mask_dhv, other=0.0
        ).to(tl.float32)

        c_state = f_act * c_state + i_act * (k_val[:, None] * v_val[None, :])
        n_state = f_act * n_state + i_act * k_val

        h_num = tl.sum(q_val[:, None] * c_state, axis=0)
        qn_dot = tl.sum(q_val * n_state, axis=0)
        h_raw = h_num / (tl.maximum(tl.abs(qn_dot), tl.exp(-m_state)) + mlstm_eps)

        h_masked = tl.where(mask_dhv, h_raw, 0.0)
        mean = tl.sum(h_masked, axis=0) / DHHV
        diff = tl.where(mask_dhv, h_raw - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / DHHV
        inv_std = tl.rsqrt(var + norm_eps)

        o_pre = tl.load(
            row_ptr + 2 * qk_dim + v_dim + idx_h * DHHV + offs_dhv,
            mask=mask_dhv,
            other=0.0,
        ).to(tl.float32)
        h_normed = (diff * inv_std * nw).to(out_ptr.dtype.element_ty).to(tl.float32)
        o_gate = tl.sigmoid(o_pre).to(out_ptr.dtype.element_ty).to(tl.float32)
        tl.store(
            out_ptr + t * v_dim + idx_h * DHHV + offs_dhv,
            (o_gate * h_normed).to(out_ptr.dtype.element_ty),
            mask=mask_dhv,
        )

    tl.store(c_ptrs, c_state, mask=mask_2d)
    tl.store(n_base + offs_dqk, n_state)
    tl.store(sca_m_ptr + slot_nh, m_state)


def mlstm_varlen_sequence_scan(
    proj_cat: torch.Tensor,
    cu_seqlens: torch.Tensor,
    slot_ids: torch.Tensor,
    reset_flags: torch.Tensor,
    mat_c_pool: torch.Tensor,
    vec_n_pool: torch.Tensor,
    sca_m_pool: torch.Tensor,
    norm_weight: torch.Tensor,
    num_heads: int,
    dh_qk: int,
    dh_v: int,
    *,
    mlstm_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    gate_soft_cap: float = 15.0,
) -> torch.Tensor:
    """Scan packed `[total_bytes, proj_dim]` prefill slices in parallel."""
    total_len = int(proj_cat.shape[0])
    num_seqs = int(slot_ids.shape[0])
    v_dim = num_heads * dh_v
    out = torch.empty((total_len, v_dim), device=proj_cat.device, dtype=proj_cat.dtype)
    if total_len == 0 or num_seqs == 0:
        return out
    block_dhv = triton.next_power_of_2(dh_v)
    assert triton.next_power_of_2(dh_qk) == dh_qk
    _mlstm_varlen_scan_kernel[(num_seqs * num_heads,)](
        proj_cat,
        proj_cat.stride(0),
        cu_seqlens,
        slot_ids,
        reset_flags,
        mat_c_pool,
        vec_n_pool,
        sca_m_pool,
        norm_weight,
        out,
        float(dh_qk**-0.5),
        float(mlstm_eps),
        float(norm_eps),
        float(gate_soft_cap),
        NH=num_heads,
        DHQK=dh_qk,
        DHHV=dh_v,
        BLOCK_DHV=block_dhv,
    )
    return out


@triton.jit
def _trie_step_kernel(
    slot_ids_ptr,
    new_bytes_ptr,
    ring_ptr,
    ring_len_ptr,
    trie_next_ptr,
    trie_tok_ptr,
    out_expanded_ptr,
    b_bkt,
    V_B: tl.constexpr,
    W_TRIE: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= b_bkt:
        return
    slot = tl.load(slot_ids_ptr + pid)
    if slot < 0:
        tl.store(out_expanded_ptr + pid, 0)
        return

    b_val = tl.load(new_bytes_ptr + pid).to(tl.int32)
    cur_len = tl.load(ring_len_ptr + slot)
    write_pos = cur_len % W_TRIE
    tl.store(ring_ptr + slot * W_TRIE + write_pos, b_val)
    new_len = cur_len + 1
    tl.store(ring_len_ptr + slot, new_len)

    max_walk = tl.minimum(new_len, W_TRIE)
    node = tl.zeros((), dtype=tl.int32)
    best_tok = tl.zeros((), dtype=tl.int32)
    alive = tl.full((), 1, dtype=tl.int32)

    k = tl.zeros((), dtype=tl.int32)
    while (k < max_walk) & (alive != 0):
        pos = (write_pos - k + W_TRIE) % W_TRIE
        bk = tl.load(ring_ptr + slot * W_TRIE + pos)
        if (bk >= 0) & (bk < V_B):
            nxt = tl.load(trie_next_ptr + node * V_B + bk)
            if nxt < 0:
                alive = 0
            else:
                node = nxt
                tok = tl.load(trie_tok_ptr + node)
                if tok >= 0:
                    best_tok = tok
        else:
            alive = 0
        k += 1

    tl.store(out_expanded_ptr + pid, best_tok.to(tl.int64))


@triton.jit
def _trie_prefill_2d_kernel(
    byte_ids_ptr,
    trie_next_ptr,
    trie_tok_ptr,
    out_expanded_ptr,
    seq_len,
    bpe_end_id,
    boundary_offset,
    V_B: tl.constexpr,
    W_TRIE: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    b_idx = tl.program_id(1)
    offs = tl.program_id(0) * BLOCK_L + tl.arange(0, BLOCK_L)
    mask = offs < seq_len

    node = tl.zeros((BLOCK_L,), dtype=tl.int32)
    best_tok = tl.zeros((BLOCK_L,), dtype=tl.int32)
    alive = mask.to(tl.int32)
    base = b_idx * seq_len

    k = tl.zeros((), dtype=tl.int32)
    while k < W_TRIE:
        pos = offs - k
        in_bounds = (pos >= 0) & (alive != 0)
        bk = tl.load(
            byte_ids_ptr + base + tl.maximum(pos, 0), mask=in_bounds, other=0
        ).to(tl.int32)
        is_skip = in_bounds & (bk == bpe_end_id)
        bk_clean = tl.where(bk >= boundary_offset, bk - boundary_offset, bk)
        valid_step = in_bounds & (~is_skip)

        safe_bk = tl.minimum(tl.maximum(bk_clean, 0), V_B - 1)
        nxt = tl.load(trie_next_ptr + node * V_B + safe_bk, mask=valid_step, other=-1)

        died = valid_step & ((bk_clean < 0) | (bk_clean >= V_B) | (nxt < 0))
        alive = tl.where(died, 0, alive)
        advanced = valid_step & (~died)
        node = tl.where(advanced, nxt, node)

        tok = tl.load(trie_tok_ptr + node, mask=advanced, other=-1)
        best_tok = tl.where(advanced & (tok >= 0), tok, best_tok)
        k += 1

    tl.store(out_expanded_ptr + base + offs, best_tok.to(tl.int64), mask=mask)


class GPUReverseTrie:
    """Bitwise-exact GPU reverse-trie subword expansion automaton for Bolmo and Bwen."""

    TOKEN_ID_KEY = -1

    def __init__(
        self,
        byte_trie: dict,
        byte_vocab_size: int,
        bpe_token_end_id: int,
        max_slots: int,
        max_token_bytes: int,
        device: torch.device,
    ) -> None:
        self.byte_vocab_size = int(byte_vocab_size)
        self.bpe_token_end_id = int(bpe_token_end_id)
        self.boundary_offset = int(byte_vocab_size)
        self.max_slots = int(max_slots)
        self.device = device

        trie_next, trie_tok, max_depth = self._compile_flat_trie(
            byte_trie, self.byte_vocab_size
        )
        raw_w = max(max_depth, int(max_token_bytes), 16)
        self.w_trie = ((raw_w + 7) // 8) * 8

        self.trie_next = trie_next.to(device=device, dtype=torch.int32).contiguous()
        self.trie_tok = trie_tok.to(device=device, dtype=torch.int32).contiguous()
        self.byte_ring = torch.zeros(
            (max_slots, self.w_trie), device=device, dtype=torch.int32
        )
        self.ring_len = torch.zeros((max_slots,), device=device, dtype=torch.int32)

    @classmethod
    def from_subword_tokenizer(
        cls,
        subword_identifier: str,
        special_tokens: Sequence[str],
        bos_token_id: int,
        eos_token_id: int,
        pad_token_id: int,
        bpe_token_end_id: int,
        special_tokens_first: bool,
        vocab_size: int,
        max_slots: int,
        device: torch.device,
    ) -> "GPUReverseTrie":
        """Build the GPU reverse trie directly from a HuggingFace subword tokenizer
        directory.
        """
        hf_tok = AutoTokenizer.from_pretrained(
            subword_identifier, local_files_only=True
        )
        offset = len(special_tokens) if special_tokens_first else 0
        sp_offset = 0 if special_tokens_first else vocab_size - len(special_tokens)
        special_index = {tok: idx for idx, tok in enumerate(special_tokens)}

        byte_trie: dict = {}
        max_len = 16
        for key, token_id in sorted(
            hf_tok.get_vocab().items(), key=lambda kv: int(kv[1])
        ):
            if key in special_index:
                seq = [sp_offset + special_index[key]]
            elif token_id == hf_tok.eos_token_id:
                seq = [eos_token_id]
            elif token_id == hf_tok.bos_token_id:
                seq = [bos_token_id]
            elif token_id == hf_tok.pad_token_id:
                seq = [pad_token_id]
            else:
                seq = [offset + _CHARS_TO_BYTES[ch] for ch in key]
            if len(seq) > max_len:
                max_len = len(seq)
            cur = byte_trie
            for b_id in reversed(seq):
                nxt = cur.get(b_id)
                if nxt is None:
                    nxt = {}
                    cur[b_id] = nxt
                cur = nxt
            cur[cls.TOKEN_ID_KEY] = int(token_id)

        return cls(
            byte_trie=byte_trie,
            byte_vocab_size=offset + 256,
            bpe_token_end_id=bpe_token_end_id,
            max_slots=max_slots,
            max_token_bytes=max_len,
            device=device,
        )

    @classmethod
    def _compile_flat_trie(
        cls, root: dict, v_b: int
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        stack = [(root, 0)]
        node_count = 0
        max_depth = 1
        while stack:
            d, depth = stack.pop()
            node_count += 1
            if depth > max_depth:
                max_depth = depth
            for k, child in d.items():
                if k != cls.TOKEN_ID_KEY:
                    stack.append((child, depth + 1))

        trie_next = torch.full((node_count, v_b), -1, dtype=torch.int32)
        trie_tok = torch.full((node_count,), -1, dtype=torch.int32)
        next_flat = trie_next.numpy()
        tok_flat = trie_tok.numpy()

        queue = [root]
        if cls.TOKEN_ID_KEY in root:
            tok_flat[0] = int(root[cls.TOKEN_ID_KEY])

        head = 0
        while head < len(queue):
            curr = queue[head]
            curr_idx = head
            head += 1
            for k in sorted(k for k in curr if k != cls.TOKEN_ID_KEY):
                child = curr[k]
                b = int(k)
                if 0 <= b < v_b:
                    child_idx = len(queue)
                    queue.append(child)
                    next_flat[curr_idx, b] = child_idx
                    if cls.TOKEN_ID_KEY in child:
                        tok_flat[child_idx] = int(child[cls.TOKEN_ID_KEY])

        return trie_next, trie_tok, max_depth

    def reset_slot(self, slot_id: int) -> None:
        self.ring_len[slot_id].zero_()
        self.byte_ring[slot_id].zero_()

    def prime_slot_from_prompt(
        self, slot_id: int, prompt_byte_ids: torch.Tensor
    ) -> None:
        clean = prompt_byte_ids[prompt_byte_ids != self.bpe_token_end_id]
        clean = torch.where(
            clean >= self.boundary_offset, clean - self.boundary_offset, clean
        )
        tail = clean[-self.w_trie :].to(device=self.device, dtype=torch.int32)
        n = int(tail.numel())
        self.byte_ring[slot_id].zero_()
        if n > 0:
            self.byte_ring[slot_id, :n] = tail
        self.ring_len[slot_id] = n

    def expand_prefill(self, byte_ids: torch.Tensor) -> torch.Tensor:
        assert byte_ids.ndim == 2
        b_sz, seq_len = byte_ids.shape
        out = torch.zeros((b_sz, seq_len), device=byte_ids.device, dtype=torch.long)
        if seq_len == 0:
            return out
        block_l = 128
        grid = (triton.cdiv(seq_len, block_l), b_sz)
        _trie_prefill_2d_kernel[grid](
            byte_ids.contiguous(),
            self.trie_next,
            self.trie_tok,
            out,
            seq_len,
            self.bpe_token_end_id,
            self.boundary_offset,
            V_B=self.byte_vocab_size,
            W_TRIE=self.w_trie,
            BLOCK_L=block_l,
        )
        return out

    def step_expand(
        self,
        slot_ids: torch.Tensor,
        new_clean_bytes: torch.Tensor,
        out_expanded: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b_bkt = int(slot_ids.shape[0])
        if out_expanded is None:
            out_expanded = torch.zeros((b_bkt,), device=self.device, dtype=torch.long)
        _trie_step_kernel[(b_bkt,)](
            slot_ids,
            new_clean_bytes,
            self.byte_ring,
            self.ring_len,
            self.trie_next,
            self.trie_tok,
            out_expanded,
            b_bkt,
            V_B=self.byte_vocab_size,
            W_TRIE=self.w_trie,
            num_warps=1,
        )
        return out_expanded


@triton.jit
def _fused_sample_bolmo_byte_kernel(
    logits_ptr,
    temps_ptr,
    rng_ptr,
    clean_ptr,
    bound_ptr,
    eos_ptr,
    stride_l,
    n_vocab,
    bpe_end_id,
    boundary_offset,
    eos_id,
    BLOCK_V: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_V)
    valid_v = (offs < n_vocab) & (offs != bpe_end_id)
    val = tl.load(logits_ptr + pid * stride_l + offs, mask=valid_v, other=-1.0e30).to(
        tl.float32
    )
    temp = tl.load(temps_ptr + pid).to(tl.float32)
    seed = tl.load(rng_ptr).to(tl.int32)
    if temp > 1.0e-5:
        u = tl.clamp(tl.rand(seed, pid * BLOCK_V + offs), 1.0e-6, 1.0 - 1.0e-6)
        gumbel = -tl.log(-tl.log(u))
        val = tl.where(valid_v, val / temp + gumbel, -1.0e30)
    tok = tl.argmax(val, axis=0).to(tl.int32)
    if (temp > 1.0e-5) & (pid == 0):
        tl.store(rng_ptr, seed + 1)
    is_bound = tok >= boundary_offset
    clean = tl.where(is_bound, tok - boundary_offset, tok)
    is_eos = clean == eos_id
    tl.store(clean_ptr + pid, clean)
    tl.store(bound_ptr + pid, is_bound)
    tl.store(eos_ptr + pid, is_eos)


def fused_sample_bolmo_byte(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    rng_step: torch.Tensor,
    bpe_end_id: int,
    boundary_offset: int,
    eos_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch 520-way greedy/Gumbel sampler returning `(clean_byte, is_bound,
    is_eos)`.
    """
    n_rows, n_vocab = int(logits.shape[0]), int(logits.shape[1])
    clean = torch.empty((n_rows,), device=logits.device, dtype=torch.int32)
    bound = torch.empty((n_rows,), device=logits.device, dtype=torch.bool)
    eos = torch.empty((n_rows,), device=logits.device, dtype=torch.bool)
    if n_rows == 0:
        return clean, bound, eos
    _fused_sample_bolmo_byte_kernel[(n_rows,)](
        logits,
        temperatures,
        rng_step,
        clean,
        bound,
        eos,
        int(logits.stride(0)),
        n_vocab,
        int(bpe_end_id),
        int(boundary_offset),
        int(eos_id),
        BLOCK_V=triton.next_power_of_2(n_vocab),
    )
    return clean, bound, eos
