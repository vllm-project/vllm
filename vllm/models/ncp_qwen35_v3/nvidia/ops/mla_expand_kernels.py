# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Explicit XTuner fusion arithmetic for the NCP 4096-wide profile.

Reduction layout and BF16 materialization points are part of the reference
contract. Keep them explicit across Triton compiler versions.
"""

from vllm.triton_utils import tl, triton
from vllm.triton_utils import tl as tl_math
from vllm.triton_utils import tldevice as libdevice


@triton.jit
def kvnorm(in_ptr0, in_ptr1, out_ptr1, xnumel, r0_numel, XBLOCK: tl.constexpr):
    R0_BLOCK: tl.constexpr = 512
    xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None].to(tl.int64)
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :].to(tl.int64)
    tl.full([XBLOCK, R0_BLOCK], True, tl.int1)
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 576 * x0), xmask, other=0.0).to(tl.float32)
    tmp13 = tl.load(in_ptr1 + (r0_1), None, eviction_policy="evict_last").to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp2 = tmp1 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp7 = 512.0
    tmp8 = tmp6 / tmp7
    tmp9 = 9.999999974752427e-07
    tmp10 = tmp8 + tmp9
    tmp11 = libdevice.rsqrt(tmp10)
    tmp12 = tmp1 * tmp11
    tmp14 = tmp13.to(tl.float32)
    tmp15 = tmp12 * tmp14
    tmp16 = tmp15.to(tl.float32)
    tl.store(out_ptr1 + (r0_1 + 512 * x0), tmp16, xmask)


@triton.jit
def qnorm(
    in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK: tl.constexpr, R0_BLOCK: tl.constexpr
):
    r0_numel = 1536
    xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None].to(tl.int64)
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :].to(tl.int64)
    x0 = xindex
    _tmp4 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp0 = tl.load(
            in_out_ptr0 + (r0_1 + 1536 * x0),
            r0_mask & xmask,
            eviction_policy="evict_last",
            other=0.0,
        ).to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp2 = tmp1 * tmp1
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp5 = _tmp4 + tmp3
        _tmp4 = tl.where(r0_mask & xmask, tmp5, _tmp4)
    tmp4 = tl.sum(_tmp4, 1)[:, None]
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp6 = tl.load(
            in_out_ptr0 + (r0_1 + 1536 * x0),
            r0_mask & xmask,
            eviction_policy="evict_first",
            other=0.0,
        ).to(tl.float32)
        tmp14 = tl.load(
            in_ptr0 + (r0_1), r0_mask, eviction_policy="evict_last", other=0.0
        ).to(tl.float32)
        tmp7 = tmp6.to(tl.float32)
        tmp8 = 1536.0
        tmp9 = tmp4 / tmp8
        tmp10 = 9.999999974752427e-07
        tmp11 = tmp9 + tmp10
        tmp12 = libdevice.rsqrt(tmp11)
        tmp13 = tmp7 * tmp12
        tmp15 = tmp14.to(tl.float32)
        tmp16 = tmp13 * tmp15
        tmp17 = tmp16.to(tl.float32)
        tl.store(in_out_ptr0 + (r0_1 + 1536 * x0), tmp17, r0_mask & xmask)


@triton.jit
def qpos(in_ptr0, in_ptr1, out_ptr1, xnumel, r0_numel, XBLOCK: tl.constexpr):
    R0_BLOCK: tl.constexpr = 64
    xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None].to(tl.int64)
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :].to(tl.int64)
    tl.full([XBLOCK, R0_BLOCK], True, tl.int1)
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (192 + r0_1 + 256 * x0), xmask, other=0.0).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp2 = tmp1 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp7 = r0_1
    tl.full([1, 1], 0, tl.int64)
    tmp10 = tl.full([1, 1], 32, tl.int64)
    tmp11 = tmp7 < tmp10
    tmp12 = tl.load(
        in_ptr0 + (192 + 2 * (r0_1) + 256 * x0),
        tmp11 & xmask,
        eviction_policy="evict_last",
        other=0.0,
    ).to(tl.float32)
    tmp13 = tmp12.to(tl.float32)
    tmp14 = 64.0
    tmp15 = tmp6 / tmp14
    tmp16 = 9.999999974752427e-07
    tmp17 = tmp15 + tmp16
    tmp18 = libdevice.rsqrt(tmp17)
    tmp19 = tmp13 * tmp18
    tmp20 = tl.load(
        in_ptr1 + (tl.broadcast_to(2 * (r0_1), [XBLOCK, R0_BLOCK])),
        tmp11 & xmask,
        eviction_policy="evict_last",
        other=0.0,
    ).to(tl.float32)
    tmp21 = tmp20.to(tl.float32)
    tmp22 = tmp19 * tmp21
    tmp23 = tmp22.to(tl.float32)
    tmp24 = tl.full(tmp23.shape, 0.0, tmp23.dtype)
    tmp25 = tl.where(tmp11, tmp23, tmp24)
    tmp26 = tmp7 >= tmp10
    tl.full([1, 1], 64, tl.int64)
    tmp29 = tl.load(
        in_ptr0 + (193 + 2 * ((-32) + r0_1) + 256 * x0),
        tmp26 & xmask,
        eviction_policy="evict_last",
        other=0.0,
    ).to(tl.float32)
    tmp30 = tmp29.to(tl.float32)
    tmp31 = 64.0
    tmp32 = tmp6 / tmp31
    tmp33 = 9.999999974752427e-07
    tmp34 = tmp32 + tmp33
    tmp35 = libdevice.rsqrt(tmp34)
    tmp36 = tmp30 * tmp35
    tmp37 = tl.load(
        in_ptr1 + (tl.broadcast_to(1 + 2 * ((-32) + r0_1), [XBLOCK, R0_BLOCK])),
        tmp26 & xmask,
        eviction_policy="evict_last",
        other=0.0,
    ).to(tl.float32)
    tmp38 = tmp37.to(tl.float32)
    tmp39 = tmp36 * tmp38
    tmp40 = tmp39.to(tl.float32)
    tmp41 = tl.full(tmp40.shape, 0.0, tmp40.dtype)
    tmp42 = tl.where(tmp26, tmp40, tmp41)
    tmp43 = tl.where(tmp11, tmp25, tmp42)
    tl.store(out_ptr1 + (r0_1 + 64 * x0), tmp43, xmask)


@triton.jit
def kpos(in_ptr0, in_ptr1, out_ptr1, xnumel, r0_numel, XBLOCK: tl.constexpr):
    R0_BLOCK: tl.constexpr = 64
    xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None].to(tl.int64)
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :].to(tl.int64)
    tl.full([XBLOCK, R0_BLOCK], True, tl.int1)
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (512 + r0_1 + 576 * x0), xmask, other=0.0).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp2 = tmp1 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp7 = r0_1
    tl.full([1, 1], 0, tl.int64)
    tmp10 = tl.full([1, 1], 32, tl.int64)
    tmp11 = tmp7 < tmp10
    tmp12 = tl.load(
        in_ptr0 + (512 + 2 * (r0_1) + 576 * x0),
        tmp11 & xmask,
        eviction_policy="evict_last",
        other=0.0,
    ).to(tl.float32)
    tmp13 = tmp12.to(tl.float32)
    tmp14 = 64.0
    tmp15 = tmp6 / tmp14
    tmp16 = 9.999999974752427e-07
    tmp17 = tmp15 + tmp16
    tmp18 = libdevice.rsqrt(tmp17)
    tmp19 = tmp13 * tmp18
    tmp20 = tl.load(
        in_ptr1 + (tl.broadcast_to(2 * (r0_1), [XBLOCK, R0_BLOCK])),
        tmp11 & xmask,
        eviction_policy="evict_last",
        other=0.0,
    ).to(tl.float32)
    tmp21 = tmp20.to(tl.float32)
    tmp22 = tmp19 * tmp21
    tmp23 = tmp22.to(tl.float32)
    tmp24 = tl.full(tmp23.shape, 0.0, tmp23.dtype)
    tmp25 = tl.where(tmp11, tmp23, tmp24)
    tmp26 = tmp7 >= tmp10
    tl.full([1, 1], 64, tl.int64)
    tmp29 = tl.load(
        in_ptr0 + (513 + 2 * ((-32) + r0_1) + 576 * x0),
        tmp26 & xmask,
        eviction_policy="evict_last",
        other=0.0,
    ).to(tl.float32)
    tmp30 = tmp29.to(tl.float32)
    tmp31 = 64.0
    tmp32 = tmp6 / tmp31
    tmp33 = 9.999999974752427e-07
    tmp34 = tmp32 + tmp33
    tmp35 = libdevice.rsqrt(tmp34)
    tmp36 = tmp30 * tmp35
    tmp37 = tl.load(
        in_ptr1 + (tl.broadcast_to(1 + 2 * ((-32) + r0_1), [XBLOCK, R0_BLOCK])),
        tmp26 & xmask,
        eviction_policy="evict_last",
        other=0.0,
    ).to(tl.float32)
    tmp38 = tmp37.to(tl.float32)
    tmp39 = tmp36 * tmp38
    tmp40 = tmp39.to(tl.float32)
    tmp41 = tl.full(tmp40.shape, 0.0, tmp40.dtype)
    tmp42 = tl.where(tmp26, tmp40, tmp41)
    tmp43 = tl.where(tmp11, tmp25, tmp42)
    tl.store(out_ptr1 + (r0_1 + 64 * x0), tmp43, xmask)


@triton.jit
def qcontent(
    in_ptr0,
    in_ptr1,
    out_ptr1,
    xnumel,
    r0_numel,
    XBLOCK: tl.constexpr,
    R0_BLOCK: tl.constexpr,
):
    r0_numel = 192
    xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None].to(tl.int64)
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :].to(tl.int64)
    x0 = xindex
    _tmp4 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp0 = tl.load(
            in_ptr0 + (r0_1 + 256 * x0),
            r0_mask & xmask,
            eviction_policy="evict_last",
            other=0.0,
        ).to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp2 = tmp1 * tmp1
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp5 = _tmp4 + tmp3
        _tmp4 = tl.where(r0_mask & xmask, tmp5, _tmp4)
    tmp4 = tl.sum(_tmp4, 1)[:, None]
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp6 = tl.load(
            in_ptr0 + (r0_1 + 256 * x0),
            r0_mask & xmask,
            eviction_policy="evict_first",
            other=0.0,
        ).to(tl.float32)
        tmp14 = tl.load(
            in_ptr1 + (r0_1), r0_mask, eviction_policy="evict_last", other=0.0
        ).to(tl.float32)
        tmp7 = tmp6.to(tl.float32)
        tmp8 = 192.0
        tmp9 = tmp4 / tmp8
        tmp10 = 9.999999974752427e-07
        tmp11 = tmp9 + tmp10
        tmp12 = libdevice.rsqrt(tmp11)
        tmp13 = tmp7 * tmp12
        tmp15 = tmp14.to(tl.float32)
        tmp16 = tmp13 * tmp15
        tmp17 = tmp16.to(tl.float32)
        tl.store(out_ptr1 + (r0_1 + 256 * x0), tmp17, r0_mask & xmask)


@triton.jit
def rope_q(
    in_ptr0,
    in_ptr1,
    in_ptr2,
    out_ptr0,
    xnumel,
    attention_factor: tl.constexpr,
    XBLOCK: tl.constexpr,
):
    xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:].to(tl.int64)
    xmask = xindex < xnumel
    x3 = xindex
    x2 = xindex // 1536
    x0 = xindex % 64
    x4 = xindex // 64
    tmp0 = tl.load(in_ptr0 + (x3), xmask).to(tl.float32)
    tmp1 = tl.load(in_ptr1 + (x2), xmask, eviction_policy="evict_last")
    tmp3 = tl.load(in_ptr2 + (x3 % 32), xmask, eviction_policy="evict_last")
    tmp2 = tmp1.to(tl.float32)
    tmp4 = tmp2 * tmp3
    tmp5 = tl_math.cos(tmp4)
    tmp6 = tmp5.to(tl.float32)
    tmp7 = tmp0 * tmp6
    tmp8 = x0
    tl.full([1], 0, tl.int64)
    tmp11 = tl.full([1], 32, tl.int64)
    tmp12 = tmp8 < tmp11
    tmp13 = tl.load(
        in_ptr0 + (32 + 64 * x4 + (x0)),
        tmp12 & xmask,
        eviction_policy="evict_last",
        other=0.0,
    ).to(tl.float32)
    tmp14 = -tmp13
    tmp15 = tl.full(tmp14.shape, 0.0, tmp14.dtype)
    tmp16 = tl.where(tmp12, tmp14, tmp15)
    tmp17 = tmp8 >= tmp11
    tl.full([1], 64, tl.int64)
    tmp20 = tl.load(
        in_ptr0 + (64 * x4 + ((-32) + x0)),
        tmp17 & xmask,
        eviction_policy="evict_last",
        other=0.0,
    ).to(tl.float32)
    tmp21 = tl.where(tmp12, tmp16, tmp20)
    tmp22 = tl_math.sin(tmp4)
    tmp23 = tmp22.to(tl.float32)
    tmp24 = tmp21 * tmp23
    tmp25 = tmp7 + tmp24
    tmp26 = attention_factor
    tmp27 = tmp25 * tmp26
    tl.store(out_ptr0 + (x0 + 256 * x4), tmp27, xmask)


@triton.jit
def rope_k(
    in_ptr0,
    in_ptr1,
    in_ptr2,
    out_ptr0,
    xnumel,
    attention_factor: tl.constexpr,
    XBLOCK: tl.constexpr,
):
    """The positional key, roped once rather than once per head.

    Every head shares it, so it is computed and stored for the token; the
    arithmetic and the order of it are the query half's, above.
    """
    xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:].to(tl.int64)
    xmask = xindex < xnumel
    x3 = xindex
    x2 = xindex // 64
    x0 = xindex % 64
    tmp1 = tl.load(in_ptr1 + (x2), xmask, eviction_policy="evict_last")
    tmp3 = tl.load(in_ptr2 + (x3 % 32), xmask, eviction_policy="evict_last")
    tmp2 = tmp1.to(tl.float32)
    tmp4 = tmp2 * tmp3
    tmp5 = tl_math.cos(tmp4)
    tmp6 = tmp5.to(tl.float32)
    tmp28 = tl.load(in_ptr0 + (x0 + 64 * x2), xmask, eviction_policy="evict_last").to(
        tl.float32
    )
    tmp8 = x0
    tl.full([1], 0, tl.int64)
    tmp11 = tl.full([1], 32, tl.int64)
    tmp12 = tmp8 < tmp11
    tmp17 = tmp8 >= tmp11
    tmp22 = tl_math.sin(tmp4)
    tmp23 = tmp22.to(tl.float32)
    tmp26 = attention_factor
    tmp29 = tmp28 * tmp6
    tmp30 = tl.load(
        in_ptr0 + (32 + 64 * x2 + (x0)),
        tmp12 & xmask,
        eviction_policy="evict_last",
        other=0.0,
    ).to(tl.float32)
    tmp31 = -tmp30
    tmp32 = tl.full(tmp31.shape, 0.0, tmp31.dtype)
    tmp33 = tl.where(tmp12, tmp31, tmp32)
    tmp34 = tl.load(
        in_ptr0 + (64 * x2 + ((-32) + x0)),
        tmp17 & xmask,
        eviction_policy="evict_last",
        other=0.0,
    ).to(tl.float32)
    tmp35 = tl.where(tmp12, tmp33, tmp34)
    tmp36 = tmp35 * tmp23
    tmp37 = tmp29 + tmp36
    tmp38 = tmp37 * tmp26
    tl.store(out_ptr0 + (x3), tmp38, xmask)


@triton.jit
def kcontent(
    in_ptr0,
    in_ptr1,
    out_ptr1,
    xnumel,
    r0_numel,
    XBLOCK: tl.constexpr,
    R0_BLOCK: tl.constexpr,
):
    r0_numel = 192
    xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None].to(tl.int64)
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :].to(tl.int64)
    x0 = xindex
    _tmp4 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp0 = tl.load(
            in_ptr0 + (r0_1 + 448 * x0),
            r0_mask & xmask,
            eviction_policy="evict_last",
            other=0.0,
        ).to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp2 = tmp1 * tmp1
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp5 = _tmp4 + tmp3
        _tmp4 = tl.where(r0_mask & xmask, tmp5, _tmp4)
    tmp4 = tl.sum(_tmp4, 1)[:, None]
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp6 = tl.load(
            in_ptr0 + (r0_1 + 448 * x0),
            r0_mask & xmask,
            eviction_policy="evict_first",
            other=0.0,
        ).to(tl.float32)
        tmp14 = tl.load(
            in_ptr1 + (r0_1), r0_mask, eviction_policy="evict_last", other=0.0
        ).to(tl.float32)
        tmp7 = tmp6.to(tl.float32)
        tmp8 = 192.0
        tmp9 = tmp4 / tmp8
        tmp10 = 9.999999974752427e-07
        tmp11 = tmp9 + tmp10
        tmp12 = libdevice.rsqrt(tmp11)
        tmp13 = tmp7 * tmp12
        tmp15 = tmp14.to(tl.float32)
        tmp16 = tmp13 * tmp15
        tmp17 = tmp16.to(tl.float32)
        tl.store(out_ptr1 + (r0_1 + 256 * x0), tmp17, r0_mask & xmask)
