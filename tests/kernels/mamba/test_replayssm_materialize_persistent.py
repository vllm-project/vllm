# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The persistent ReplaySSM materialize kernels against the per-request-grid
kernels they replaced (verbatim copies below, launched as before).

Published prefix states must be bit-identical for sparse active-request lists
(none, one, some with interleaved `-1`, all, entries past `num_reqs`), for every
SSM state dtype with fp32 and 16-bit rings, and when a few programs loop over
many (request, layer, tile) work items.
"""

import pytest
import torch
import torch.nn.functional as F

from vllm.model_executor.layers.mamba.ops import gdn_replayssm
from vllm.model_executor.layers.mamba.ops import (
    selective_state_update_replayssm_spec as mamba2_replayssm,
)
from vllm.model_executor.layers.mamba.ops.gdn_replayssm import (
    LO_SCALE,
    LO_UNSCALE,
    _split_hi_lo,
)
from vllm.model_executor.layers.mamba.ops.selective_state_update_replayssm_spec import (  # noqa: E501
    _replay_ring,
    _tl_dtype,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.worker.replayssm_utils import _cuda_i64_ptrs, _cuda_i64_slot_strides

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="needs a GPU"
)

# Pre-persistent kernels: one program per (request, layer, tile).


@triton.jit(do_not_specialize=["num_reqs"])
def _legacy_gdn_materialize_kernel(
    state_ptrs,
    state_slot_strides,
    d_cache_ptrs,
    d_cache_slot_strides,
    k_cache_ptrs,
    k_cache_slot_strides,
    g_cache_ptrs,
    g_cache_slot_strides,
    src_slots_ptr,
    dst_slots_ptr,
    ring_start_ptr,
    replay_prefix_len_ptr,
    active_request_indices_ptr,
    num_reqs,
    STATE_DTYPE: tl.constexpr,
    RING_DTYPE: tl.constexpr,
    MAX_NUM_REQS: tl.constexpr,
    R: tl.constexpr,
    BH: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    DOT_DTYPE: tl.constexpr,
    RING_FP32: tl.constexpr,
    PAD_SLOT_ID: tl.constexpr,
):
    """Write `src`'s checkpoint advanced by a ring prefix into `dst`.

    One program per (active request, layer, value head x value tile).
    """
    pid_r = tl.program_id(0)
    pid_l = tl.program_id(1)
    pid_hv = tl.program_id(2)
    req = tl.load(active_request_indices_ptr + pid_r)
    if req < 0:
        return
    src = tl.load(src_slots_ptr + pid_l * MAX_NUM_REQS + req).to(tl.int64)
    dst = tl.load(dst_slots_ptr + pid_l * MAX_NUM_REQS + req).to(tl.int64)
    if (src == PAD_SLOT_ID) | (dst == PAD_SLOT_ID):
        return
    NV: tl.constexpr = V // BV
    i_hv = pid_hv // NV
    i_v = pid_hv % NV
    i_h = i_hv // (HV // H)

    state = tl.load(state_ptrs + pid_l).to(tl.pointer_type(STATE_DTYPE))
    state_stride = tl.load(state_slot_strides + pid_l)
    d_cache = tl.load(d_cache_ptrs + pid_l).to(tl.pointer_type(RING_DTYPE))
    k_cache = tl.load(k_cache_ptrs + pid_l).to(tl.pointer_type(RING_DTYPE))
    g_cache = tl.load(g_cache_ptrs + pid_l).to(tl.pointer_type(tl.float32))

    start = tl.load(ring_start_ptr + req)
    n = tl.load(replay_prefix_len_ptr + req)
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    o_hist = tl.arange(0, BH)
    is_hist = o_hist < n
    rows = ((start + o_hist) % R).to(tl.int64)

    offs = i_hv * V * K + o_k[:, None] + o_v[None, :] * K
    b_h = tl.load(state + src * state_stride + offs).to(tl.float32)
    d_base = d_cache + src * tl.load(d_cache_slot_strides + pid_l) + i_hv * R * V
    k_base = k_cache + src * tl.load(k_cache_slot_strides + pid_l) + i_h * R * K
    g_base = g_cache + src * tl.load(g_cache_slot_strides + pid_l) + i_hv * R
    b_kh = tl.load(
        k_base + rows[:, None] * K + o_k[None, :],
        mask=is_hist[:, None],
        other=0,
    )
    b_dh = tl.load(
        d_base + rows[:, None] * V + o_v[None, :],
        mask=is_hist[:, None],
        other=0,
    ).to(tl.float32)
    b_Gh = tl.load(g_base + rows, mask=is_hist, other=0.0)
    g_last = tl.load(g_base + ((start + n - 1 + R) % R), mask=n > 0, other=0.0)
    b_Dc = b_dh * tl.where(is_hist, tl.exp(g_last - b_Gh), 0.0)[:, None]
    b_Dc_hi, b_Dc_lo = _split_hi_lo(b_Dc, DOT_DTYPE)
    b_kh_hi, b_kh_lo = _split_hi_lo(b_kh, DOT_DTYPE)
    b_kht = tl.trans(b_kh_hi)
    # As in the verify kernel's fold: the decayed checkpoint starts the
    # accumulator, scaled like the residual dots.
    b_h = tl.dot(b_kht, b_Dc_lo, b_h * (tl.exp(g_last) * LO_SCALE))
    if RING_FP32:
        # fp32 rings: also the residual of the keys (see the verify kernel).
        b_h = tl.dot(tl.trans(b_kh_lo), b_Dc_hi, b_h)
    b_h = tl.dot(b_kht, b_Dc_hi, b_h * LO_UNSCALE)
    tl.store(state + dst * state_stride + offs, b_h.to(STATE_DTYPE))


@triton.heuristics(
    {"BLOCK_SIZE_DSTATE": lambda args: triton.next_power_of_2(args["dstate"])}
)
@triton.jit(do_not_specialize=["num_reqs"])
def _legacy_mamba2_materialize_kernel(
    state_ptrs,
    state_slot_strides,
    x_cache_ptrs,
    x_cache_slot_strides,
    B_cache_ptrs,
    B_cache_slot_strides,
    dt_cache_ptrs,
    dt_cache_slot_strides,
    A_ptrs,
    src_slots_ptr,
    dst_slots_ptr,
    ring_start_ptr,
    replay_prefix_len_ptr,
    active_request_indices_ptr,
    pad_slot_id,
    num_reqs,
    dim,
    dstate,
    nheads_ngroups_ratio,
    stride_state_head,
    stride_state_dim,
    stride_x_cache_head,
    stride_x_cache_pos,
    stride_dt_cache_head,
    stride_B_cache_group,
    stride_B_cache_pos,
    STATE_DTYPE: tl.constexpr,
    INPUT_DTYPE: tl.constexpr,
    A_DTYPE: tl.constexpr,
    MAX_NUM_REQS: tl.constexpr,
    RING_BUFFER_LEN: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_DSTATE: tl.constexpr,
):
    pid_r = tl.program_id(axis=0)
    pid_l = tl.program_id(axis=1)
    pid_hm = tl.program_id(axis=2)
    req = tl.load(active_request_indices_ptr + pid_r)
    if req < 0:
        return
    src = tl.load(src_slots_ptr + pid_l * MAX_NUM_REQS + req).to(tl.int64)
    dst = tl.load(dst_slots_ptr + pid_l * MAX_NUM_REQS + req).to(tl.int64)
    if (src == pad_slot_id) | (dst == pad_slot_id):
        return

    num_m_blocks = tl.cdiv(dim, BLOCK_SIZE_M)
    pid_h = pid_hm // num_m_blocks
    pid_m = pid_hm % num_m_blocks
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = tl.arange(0, BLOCK_SIZE_DSTATE)
    mask = (offs_m[:, None] < dim) & (offs_n[None, :] < dstate)

    state = tl.load(state_ptrs + pid_l).to(tl.pointer_type(STATE_DTYPE))
    state_slot_stride = tl.load(state_slot_strides + pid_l)
    x_cache = tl.load(x_cache_ptrs + pid_l).to(tl.pointer_type(INPUT_DTYPE))
    B_cache = tl.load(B_cache_ptrs + pid_l).to(tl.pointer_type(INPUT_DTYPE))
    dt_cache = tl.load(dt_cache_ptrs + pid_l).to(tl.pointer_type(tl.float32))
    A_ptr = tl.load(A_ptrs + pid_l).to(tl.pointer_type(A_DTYPE))

    offs_state = (
        pid_h * stride_state_head + offs_m[:, None] * stride_state_dim + offs_n[None, :]
    )
    S = tl.load(state + src * state_slot_stride + offs_state, mask=mask, other=0.0)
    S = _replay_ring(
        S.to(tl.float32),
        x_cache
        + src * tl.load(x_cache_slot_strides + pid_l)
        + pid_h * stride_x_cache_head,
        dt_cache
        + src * tl.load(dt_cache_slot_strides + pid_l)
        + pid_h * stride_dt_cache_head,
        B_cache
        + src * tl.load(B_cache_slot_strides + pid_l)
        + (pid_h // nheads_ngroups_ratio) * stride_B_cache_group,
        tl.load(ring_start_ptr + req),
        tl.load(replay_prefix_len_ptr + req),
        tl.load(A_ptr + pid_h).to(tl.float32),
        offs_m,
        offs_n,
        dim,
        dstate,
        stride_x_cache_pos,
        1,
        1,
        stride_B_cache_pos,
        1,
        RING_BUFFER_LEN,
    )
    tl.store(state + dst * state_slot_stride + offs_state, S.to(STATE_DTYPE), mask=mask)


NUM_LAYERS, MAX_NUM_REQS, NUM_SLOTS = 3, 12, 64  # 12: not a power of two

# name -> (num_reqs, leading entries of active_request_indices; the rest -1).
ACTIVE = {
    "none": (10, []),
    "one": (10, [7]),
    "some": (10, [3, -1, 0, 8, -1, 5]),
    "all": (MAX_NUM_REQS, [4, 0, 11, 2, 9, 1, 6, 10, 3, 8, 5, 7]),
    # Entries at or past num_reqs are ignored.
    "past_num_reqs": (4, [2, 0, -1, -1, 9, 11]),
}
# None: the default grid (one item per program here); small grids make each
# program loop over many items.
NUM_PROGRAMS = [None, 1, 5]


def _plan(device, ring_len, max_prefix):
    """Distinct src/dst slots per (layer, request), some padded."""
    src = torch.full(
        (NUM_LAYERS, MAX_NUM_REQS), NULL_BLOCK_ID, device=device, dtype=torch.int32
    )
    dst = src.clone()
    for layer in range(NUM_LAYERS):
        perm = torch.randperm(NUM_SLOTS - 1, device=device)[: 2 * MAX_NUM_REQS] + 1
        src[layer] = perm[:MAX_NUM_REQS].int()
        dst[layer] = perm[MAX_NUM_REQS:].int()
    # The last layer keeps every entry, so each active request publishes.
    src[:-1][torch.rand(NUM_LAYERS - 1, MAX_NUM_REQS, device=device) < 0.2] = (
        NULL_BLOCK_ID
    )
    dst[:-1][torch.rand(NUM_LAYERS - 1, MAX_NUM_REQS, device=device) < 0.2] = (
        NULL_BLOCK_ID
    )
    ring_start = torch.randint(0, ring_len, (MAX_NUM_REQS,), device=device).int()
    prefix_len = torch.randint(0, max_prefix + 1, (MAX_NUM_REQS,), device=device)
    return src, dst, ring_start, prefix_len.int()


def _active(device, pattern):
    num_reqs, entries = ACTIVE[pattern]
    active = torch.full((MAX_NUM_REQS,), -1, device=device, dtype=torch.int32)
    active[: len(entries)] = torch.tensor(entries, dtype=torch.int32)
    return num_reqs, active


def _limit_programs(monkeypatch, module, num_programs):
    if num_programs is not None:
        monkeypatch.setattr(
            module,
            "replayssm_materialize_num_programs",
            lambda device, num_items: min(num_items, num_programs),
        )


def _check(new_states, legacy_states, before, pattern):
    for new, legacy in zip(new_states, legacy_states):
        assert torch.equal(new, legacy)
    changed = any(not torch.equal(n, b) for n, b in zip(new_states, before))
    assert changed == (pattern != "none")


GDN_H, GDN_HV, GDN_K, GDN_V, GDN_RING_LEN = 2, 4, 128, 128, 21


@pytest.mark.parametrize("num_programs", NUM_PROGRAMS)
@pytest.mark.parametrize("pattern", list(ACTIVE))
@pytest.mark.parametrize(
    "state_dtype,ring_dtype",
    [
        (torch.float32, torch.float32),
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.float16, torch.float16),
        (torch.float16, torch.float32),
    ],
)
def test_gdn_materialize_matches_per_request_grid(
    monkeypatch, state_dtype, ring_dtype, pattern, num_programs
):
    set_random_seed(0)
    device = current_platform.device_type
    H, HV, K, V, R = GDN_H, GDN_HV, GDN_K, GDN_V, GDN_RING_LEN
    states, d_rings, k_rings, g_rings = [], [], [], []
    for _ in range(NUM_LAYERS):
        states.append(torch.randn(NUM_SLOTS, HV, V, K, device=device).to(state_dtype))
        d_rings.append(torch.randn(NUM_SLOTS, HV, R, V, device=device).to(ring_dtype))
        k = F.normalize(torch.randn(NUM_SLOTS, H, R, K, device=device), dim=-1)
        k_rings.append(k.to(ring_dtype))
        g_rings.append(-torch.rand(NUM_SLOTS, HV, R, device=device))
    src, dst, ring_start, prefix_len = _plan(device, R, R - 1)
    num_reqs, active = _active(device, pattern)
    before = [s.clone() for s in states]
    legacy = [s.clone() for s in states]

    def tables(state_list):
        return [
            t
            for ts in (state_list, d_rings, k_rings, g_rings)
            for t in (_cuda_i64_ptrs(ts), _cuda_i64_slot_strides(ts))
        ]

    block_v = min(V, 64)
    ring_fp32 = ring_dtype == torch.float32
    _legacy_gdn_materialize_kernel[(num_reqs, NUM_LAYERS, HV * (V // block_v))](
        *tables(legacy),
        src,
        dst,
        ring_start,
        prefix_len,
        active,
        num_reqs,
        STATE_DTYPE=_tl_dtype(state_dtype),
        RING_DTYPE=_tl_dtype(ring_dtype),
        DOT_DTYPE=tl.float16 if ring_fp32 else _tl_dtype(ring_dtype),
        RING_FP32=ring_fp32,
        MAX_NUM_REQS=MAX_NUM_REQS,
        R=R,
        BH=max(triton.next_power_of_2(R), 16),
        H=H,
        HV=HV,
        K=K,
        V=V,
        BV=block_v,
        PAD_SLOT_ID=NULL_BLOCK_ID,
        num_warps=4,
    )
    _limit_programs(monkeypatch, gdn_replayssm, num_programs)
    gdn_replayssm.gdn_replayssm_materialize(
        *tables(states),
        src,
        dst,
        ring_start,
        prefix_len,
        active,
        num_reqs=num_reqs,
        state_dtype=state_dtype,
        ring_dtype=ring_dtype,
        num_k_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        ring_buffer_len=R,
    )
    _check(states, legacy, before, pattern)


M2_NHEADS, M2_DIM, M2_NGROUPS, M2_DSTATE, M2_RING_LEN = 8, 24, 2, 48, 9


@pytest.mark.parametrize("num_programs", NUM_PROGRAMS)
@pytest.mark.parametrize("pattern", list(ACTIVE))
@pytest.mark.parametrize(
    "state_dtype,input_dtype",
    [
        (torch.float32, torch.float32),
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float16, torch.float16),
        (torch.float16, torch.bfloat16),
    ],
)
def test_mamba2_materialize_matches_per_request_grid(
    monkeypatch, state_dtype, input_dtype, pattern, num_programs
):
    set_random_seed(0)
    device = current_platform.device_type
    NH, D, NG, N, R = M2_NHEADS, M2_DIM, M2_NGROUPS, M2_DSTATE, M2_RING_LEN
    states, x_rings, B_rings, dt_rings, As = [], [], [], [], []
    for _ in range(NUM_LAYERS):
        states.append(torch.randn(NUM_SLOTS, NH, D, N, device=device).to(state_dtype))
        x_rings.append(torch.randn(NUM_SLOTS, NH, R, D, device=device).to(input_dtype))
        B_rings.append(torch.randn(NUM_SLOTS, NG, R, N, device=device).to(input_dtype))
        dt_rings.append(torch.rand(NUM_SLOTS, NH, R, device=device) * 0.1)
        As.append(-torch.rand(NH, device=device) - 0.5)
    src, dst, ring_start, prefix_len = _plan(device, R, R)
    num_reqs, active = _active(device, pattern)
    before = [s.clone() for s in states]
    legacy = [s.clone() for s in states]

    def tables(state_list):
        return [
            t
            for ts in (state_list, x_rings, B_rings, dt_rings)
            for t in (_cuda_i64_ptrs(ts), _cuda_i64_slot_strides(ts))
        ] + [_cuda_i64_ptrs(As)]

    block_size_m = min(triton.next_power_of_2(D), 16)
    _legacy_mamba2_materialize_kernel[
        (num_reqs, NUM_LAYERS, NH * triton.cdiv(D, block_size_m))
    ](
        *tables(legacy),
        src,
        dst,
        ring_start,
        prefix_len,
        active,
        NULL_BLOCK_ID,
        num_reqs,
        D,
        N,
        NH // NG,
        D * N,
        N,
        R * D,
        D,
        R,
        R * N,
        N,
        STATE_DTYPE=_tl_dtype(state_dtype),
        INPUT_DTYPE=_tl_dtype(input_dtype),
        A_DTYPE=tl.float32,
        MAX_NUM_REQS=MAX_NUM_REQS,
        RING_BUFFER_LEN=R,
        BLOCK_SIZE_M=block_size_m,
        num_warps=4,
    )
    _limit_programs(monkeypatch, mamba2_replayssm, num_programs)
    mamba2_replayssm.replayssm_materialize(
        *tables(states),
        src,
        dst,
        ring_start,
        prefix_len,
        active,
        num_reqs=num_reqs,
        state_dtype=state_dtype,
        input_dtype=input_dtype,
        matrixA_dtype=torch.float32,
        num_heads=NH,
        dim=D,
        dstate=N,
        heads_per_group=NH // NG,
        ring_buffer_len=R,
    )
    _check(states, legacy, before, pattern)
