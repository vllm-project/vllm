# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepare the per-head terms once for the four value tiles of a wide q6 verify."""

import torch

from vllm.models.kimi_k3.nvidia.ops.recoverssm import _kda_gate
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID


def _supported_device(q: torch.Tensor) -> bool:
    # Reduction lowering is compiler dependent. Stay on the tested target.
    return (
        q.is_cuda
        and callable(getattr(tl, "inline_asm_elementwise", None))
        and hasattr(tl, "uint64")
        and getattr(triton, "__version__", None) == "3.8.0"
        and torch.cuda.get_device_capability(q.device) == (10, 3)
    )


def prepare(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    state: torch.Tensor,
    correction: torch.Tensor,
    key_gate: torch.Tensor,
    out: torch.Tensor,
    starts: torch.Tensor,
    slots: torch.Tensor,
    rows: torch.Tensor | None,
) -> torch.Tensor | None:
    """Only the indexed TP8 layout. Decline before allocating or writing records."""
    batch = slots.shape[0]
    if not (
        rows is not None
        and lower_bound == -5.0
        and NULL_BLOCK_ID == 0
        and q.shape == v.shape == (1, batch * 6, 12, 128)
        and q.stride(1) == k.stride(1) == v.stride(1) == 4608
        and raw_beta.stride(1) == 6288
        and raw_g.stride(1) == out.stride(1) == 1536
        and state.stride()[1:] == (16384, 128, 1)
        and state.stride(0) >= 12 * 16384
        and state.stride(0) % 16 == 0
        and correction.shape[0] >= batch
        and correction.shape[1:] == (12, 6, 128)
        and key_gate.shape == (*correction.shape[:-1], 256)
        and correction.is_contiguous()
        and key_gate.is_contiguous()
        # Index -1 is reserved for the scratch row preceding the visible view.
        and correction.storage_offset() == correction.stride(0)
        and key_gate.storage_offset() == key_gate.stride(0)
        and slots.shape == rows.shape == (batch,)
        and rows.device == q.device
        and rows.is_contiguous()
        and slots.stride(0) in (1, 3)
        and starts.shape == (batch + 1,)
        and starts.is_contiguous()
        and slots.dtype == rows.dtype == starts.dtype == torch.int32
        and all(t.dtype == torch.float32 for t in (state, correction, A_log, dt_bias))
        and all(
            t.dtype == torch.bfloat16 for t in (q, k, v, raw_g, raw_beta, out, key_gate)
        )
        and _supported_device(q)
        # The verifier issues 16-byte state loads. Check actual addresses
        # as well as view offsets for externally allocated tensor storage.
        # data_ptr reads host metadata without touching live graph inputs.
        and all(
            t.storage_offset() * t.element_size() % 16 == 0 and t.data_ptr() % 16 == 0
            for t in (
                q,
                k,
                v,
                raw_g,
                raw_beta,
                A_log,
                dt_bias,
                state,
                correction,
                key_gate,
                out,
                starts,
                slots,
                rows,
            )
        )
    ):
        return None

    # Each token/head stores q, k, decay and beta, aligned to four floats.
    # Both launches use the current stream. An invocation-local tensor lets
    # graph capture own the storage and reuse it across successive layers.
    prepared = torch.empty((q.shape[1], 12, 388), dtype=torch.float32, device=q.device)
    # The packed scratch row must also admit 16-byte vector loads.
    if prepared.data_ptr() % 16:
        return None
    _prepare_kernel[(6, 12, batch)](
        q,
        k,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        key_gate,
        starts,
        slots,
        rows,
        prepared,
        lower_bound,
        NULL_BLOCK_ID,
        q.stride(1),
        k.stride(1),
        raw_g.stride(1),
        raw_beta.stride(1),
        key_gate.stride(0),
        key_gate.stride(1),
        key_gate.stride(2),
        key_gate.stride(3),
        starts.stride(0),
        slots.stride(0),
        H=12,
        K=128,
        PITCH=388,
        num_warps=4,
        num_stages=2,
    )
    return prepared


@triton.jit
def _prepare_kernel(
    q_ptr,
    k_ptr,
    raw_g_ptr,
    raw_beta_ptr,
    A_log_ptr,
    dt_bias_ptr,
    kg_ptr,
    qsl_ptr,
    slots_ptr,
    rows_ptr,
    scratch_ptr,
    lower_bound,
    null_block_id,
    stride_q,
    stride_k,
    stride_g,
    stride_beta,
    stride_kg_row,
    stride_kg_head,
    stride_kg_pos,
    stride_kg_dim,
    stride_qsl,
    stride_slot,
    H: tl.constexpr,
    K: tl.constexpr,
    PITCH: tl.constexpr,
):
    # One group per token/head. Every request has a distinct span [bos, eos).
    off = tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2)
    slot = tl.load(slots_ptr + b * stride_slot).to(tl.int64)
    if slot <= null_block_id:
        return
    bos = tl.load(qsl_ptr + b * stride_qsl).to(tl.int64)
    eos = tl.load(qsl_ptr + (b + 1) * stride_qsl).to(tl.int64)
    if off >= eos - bos:
        return
    token = bos + off
    row = tl.load(rows_ptr + b).to(tl.int64)
    k_col = tl.arange(0, K)
    offs = h * K + k_col
    q = tl.load(q_ptr + token * stride_q + offs).to(tl.float32)
    k = tl.load(k_ptr + token * stride_k + offs).to(tl.float32)
    raw_g = tl.load(raw_g_ptr + token * stride_g + offs).to(tl.float32)
    raw_beta = tl.load(raw_beta_ptr + token * stride_beta + h).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + offs).to(tl.float32)
    A = tl.exp(tl.load(A_log_ptr + h).to(tl.float32))
    q *= tl.rsqrt(tl.sum(q * q) + 1e-6) * (K**-0.5)
    normalized_k = k * tl.rsqrt(tl.sum(k * k) + 1e-6)
    gate = _kda_gate(raw_g, dt_bias, A, lower_bound, True)
    tmp = scratch_ptr + (token * H + h) * PITCH
    tl.store(tmp + k_col, q)
    tl.store(tmp + K + k_col, normalized_k)
    tl.store(tmp + 2 * K + k_col, tl.exp(gate))
    tl.store(tmp + 3 * K, tl.sigmoid(raw_beta))
    rec = kg_ptr + row * stride_kg_row + h * stride_kg_head + off * stride_kg_pos
    tl.store(rec + k_col * stride_kg_dim, k)
    tl.store(rec + (K + k_col) * stride_kg_dim, raw_g)


def _warp_asm() -> str:
    """Build one rolled loop over up to six causal tokens.

    $2..$6 are 64-bit addresses of the read-only checkpoint, prepared row,
    BF16 value, FP32 correction and BF16 output. $7 is the positive span,
    $8 and $9 are byte strides of value and output. $0 and $1 provide the
    scalar output and input required by the inline assembly interface.

    A CTA covers 32 values. Each of its four warps has all 128 keys for
    eight values. Lane l holds keys 4*l..4*l+3. For g = thread_id // 4,
    register pair i of each lane holds value g XOR i, i in [0, 8).
    """
    # Lane offsets are 16 bytes in FP32 storage. One thread per quartet
    # writes the result. The state row stride is 128 * 4 = 512 bytes.
    lines = []
    emit = lines.append
    emit("""{
.reg .pred kd_wp, kd_again;
.reg .b16 kd_vin, kd_yout;
.reg .b32 kd_thr, kd_lane, kd_owner, kd_row, kd_low, kd_cnt;
.reg .b32 kd_dot<8>, kd_corr<8>, kd_bet, kd_vf, kd_tmp, kd_lo, kd_hi;
.reg .b64 kd_state<16>, kd_key<2>, kd_query<2>, kd_decay<2>;
.reg .b64 kd_plo, kd_phi, kd_acc, kd_dup;
.reg .b64 kd_off, kd_sbase, kd_tmpbase, kd_kp, kd_vp, kd_cp, kd_yp;
.reg .b64 kd_iv, kd_iy, kd_addr;
mov.u32 kd_thr, %tid.x;
and.b32 kd_lane, kd_thr, 31;
shr.u32 kd_owner, kd_thr, 2;
and.b32 kd_low, kd_thr, 3;
setp.eq.u32 kd_wp, kd_low, 0;
mul.wide.u32 kd_off, kd_lane, 16;
add.u64 kd_sbase, $2, kd_off;
mov.b64 kd_tmpbase, $3;
add.u64 kd_kp, $3, kd_off;
mad.wide.u32 kd_vp, kd_owner, 2, $4;
mad.wide.u32 kd_cp, kd_owner, 4, $5;
mad.wide.u32 kd_yp, kd_owner, 2, $6;
mov.u32 kd_cnt, $7;
cvt.u64.u32 kd_iv, $8;
cvt.u64.u32 kd_iy, $9;""")
    for i in range(8):
        emit(f"xor.b32 kd_row, kd_owner, {i};")
        emit("mad.wide.u32 kd_addr, kd_row, 512, kd_sbase;")
        emit(f"ld.global.v2.b64 {{kd_state{2 * i},kd_state{2 * i + 1}}}, [kd_addr];")
    # Prepared offsets in bytes are q=0, k=512, decay=1024, beta=1536.
    # Read four FP32s as two b64 registers, each containing a pair.
    emit("""kd_next_token:
ld.global.v2.b64 {kd_decay0,kd_decay1}, [kd_kp+1024];
ld.global.v2.b64 {kd_key0,kd_key1}, [kd_kp+512];
ld.global.b16 kd_vin, [kd_vp];
ld.global.b32 kd_bet, [kd_tmpbase+1536];
ld.global.v2.b64 {kd_query0,kd_query1}, [kd_kp];
cvt.f32.bf16 kd_vf, kd_vin;""")

    def dot_four(i: int, vector: str) -> None:
        # Keep the verifier's (p0+p2)+(p1+p3) and separate rounded products.
        # Fusing any of these multiplies into additions changes the recurrence.
        emit(f"mul.rn.f32x2 kd_plo, kd_state{2 * i}, kd_{vector}0;")
        emit(f"mul.rn.f32x2 kd_phi, kd_state{2 * i + 1}, kd_{vector}1;")
        emit("add.rn.f32x2 kd_acc, kd_plo, kd_phi;")
        emit("mov.b64 {kd_lo,kd_hi}, kd_acc;")
        emit(f"add.rn.f32 kd_dot{i}, kd_lo, kd_hi;")

    def butterfly() -> None:
        # At lane mask m, the peer owns the same value in register i^(m//4).
        # Fold the eight partials per lane to 4, 2, 1 as m descends to 4.
        # The last two masks stay inside each quartet and replicate its sum.
        # Keep the original XOR tree over K for both dots (25 shuffles
        # including correction exchange, down from 80 per warp per token).
        for mask in (16, 8, 4, 2, 1):
            n = mask // 4
            for i in range(max(1, n)):
                emit(
                    f"shfl.sync.bfly.b32 kd_tmp, kd_dot{i + n}, {mask}, 31, 0xffffffff;"
                )
                emit(f"add.rn.f32 kd_dot{i}, kd_dot{i}, kd_tmp;")

    # Decay state, then correction = (v - dot(state, k)) * beta.
    for i in range(8):
        for j in range(2):
            reg = f"kd_state{2 * i + j}"
            emit(f"mul.rn.f32x2 {reg}, {reg}, kd_decay{j};")
        dot_four(i, "key")
    butterfly()
    emit("""sub.rn.f32 kd_tmp, kd_vf, kd_dot0;
mul.rn.f32 kd_corr0, kd_tmp, kd_bet;
@kd_wp st.global.b32 [kd_cp], kd_corr0;""")
    # XOR 4*i broadcasts correction[g XOR i] back to each owning lane.
    # Use FMA only for state += correction * k, then dot(state, q).
    for i in range(1, 8):
        emit(f"shfl.sync.bfly.b32 kd_corr{i}, kd_corr0, {4 * i}, 31, 0xffffffff;")
    for i in range(8):
        emit(f"mov.b64 kd_dup, {{kd_corr{i},kd_corr{i}}};")
        for j in range(2):
            reg = f"kd_state{2 * i + j}"
            emit(f"fma.rn.f32x2 {reg}, kd_dup, kd_key{j}, {reg};")
        dot_four(i, "query")
    butterfly()
    # Round output once to BF16. Advance prepared rows by 12 * 388 * 4
    # bytes and correction by 128 * 4. State stays private to this CTA.
    emit("""cvt.rn.bf16.f32 kd_yout, kd_dot0;
@kd_wp st.global.b16 [kd_yp], kd_yout;
add.u64 kd_kp, kd_kp, 18624;
add.u64 kd_tmpbase, kd_tmpbase, 18624;
add.u64 kd_vp, kd_vp, kd_iv;
add.u64 kd_cp, kd_cp, 512;
add.u64 kd_yp, kd_yp, kd_iy;
sub.u32 kd_cnt, kd_cnt, 1;
setp.ne.u32 kd_again, kd_cnt, 0;
@kd_again bra.uni kd_next_token;
mov.b32 $0, $1;
}""")
    return "\n".join(lines)


_WARP_ASM = tl.constexpr(_warp_asm())


@triton.jit
def verify_kernel(
    v_ptr,
    state_ptr,
    correction_ptr,
    out_ptr,
    qsl_ptr,
    slots_ptr,
    rows_ptr,
    scratch_ptr,
    stride_state,
    stride_slot,
    stride_v,
    stride_out,
):
    tile = tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2)
    first = tl.load(qsl_ptr + b).to(tl.int64)
    last = tl.load(qsl_ptr + b + 1).to(tl.int64)
    steps = tl.minimum(last - first, 6).to(tl.int32)
    if steps <= 0:
        return
    slot = tl.load(slots_ptr + b * stride_slot).to(tl.int64)
    base = h * 128 + tile * 32
    if slot <= 0:
        for t in tl.range(0, steps, num_stages=1):
            tl.store(
                out_ptr + (first + t) * stride_out + base + tl.arange(0, 32),
                tl.zeros([32], dtype=tl.float32),
            )
        return

    # Address arithmetic up to this point and below uses element strides.
    # Row -1 maps to the reserved scratch row. Each correction record holds
    # 12 heads * 6 positions * 128 values. Slots and rows are signed int64.
    record = tl.load(rows_ptr + b).to(tl.int64)
    state = state_ptr + slot * stride_state + base * 128
    scratch = scratch_ptr + (first * 12 + h) * 388
    v = v_ptr + first * stride_v + base
    corr = correction_ptr + record * 9216 + h * 768 + tile * 32
    out = out_ptr + first * stride_out + base
    # This launch fixes four warps and pack=1, one invocation per thread.
    # All addresses and the branch above are CTA-uniform. Use physical
    # thread IDs in the PTX so no layout of the tensor lanes is assumed.
    # is_pure=False is essential, as the only results are the global stores.
    tid = tl.arange(0, 128)
    zeros = tl.full((128,), 0, tl.int32)
    tl.inline_asm_elementwise(
        _WARP_ASM,
        "=r,r,l,l,l,l,l,r,r,r",
        [
            tid,
            (state + zeros).to(tl.uint64),
            (scratch + zeros).to(tl.uint64),
            (v + zeros).to(tl.uint64),
            (corr + zeros).to(tl.uint64),
            (out + zeros).to(tl.uint64),
            steps + zeros,
            2 * stride_v + zeros,
            2 * stride_out + zeros,
        ],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
