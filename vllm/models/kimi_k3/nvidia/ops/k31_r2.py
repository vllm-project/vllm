# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 KDA prefill: the causal conv1d fused into the in_proj MXFP8 GEMM
epilogue (VLLM_KIMI_K3_PREFILL_KDA_CONV_IN_PROJ).

Kernel k31_r2k3qm (FlashInfer's CuTe DSL block-scaled persistent GEMM with a
conv epilogue) writes in one launch:
  - planes [3, M, 12288]: causal_conv1d + SiLU of the q | k | v columns, except
    the FIXUP rows (rows 0-2 of each 128-row CTA slice and of each sequence),
    which keep their raw value;
  - C [M, 49376]: the g / f_a / beta columns as the plain GEMM, plus the raw
    q | k | v values of the SAVE rows (FIXUP rows, their in-sequence taps, the
    last 3 rows of each sequence).
fixup_planes (Triton, the stock conv's expressions) then computes the FIXUP rows
from C and the old conv state and writes the new conv states. The per-step row
flags live in one device buffer shared by all KDA layers: bit 0 FIXUP, bit 1
SAVE, and flags[0] bit 2 = conv active this step. With that gate clear the
kernel is a plain GEMM (raw C everywhere, planes untouched), so one compiled
kernel and any CUDA graph serve every step type.
"""

import functools

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

# Fewer rows than this keep the stock in_proj + conv (the kernel's schedule
# targets full prefill chunks).
MIN_ROWS = 6656
CONV_COLS, PLANE_W, N_INPROJ, K_INPROJ = 36864, 12288, 49376, 7168
_KNOBS = dict(k3_mixed=(4, 2), k3_swz=1, k3_grp=8, k3_rast_m=True)
_FLAGS: dict = {}
_ALPHA: dict = {}


def _key(device) -> int:
    d = torch.device(device)
    return d.index if d.index is not None else torch.cuda.current_device()


def flags_buffer(device, cap: int = 0) -> torch.Tensor:
    """The per-step row-flag buffer (uint8), allocated once per device with at
    least cap rows; grows only before graph capture."""
    t = _FLAGS.get(_key(device))
    if t is None or t.numel() < cap:
        t = torch.zeros(max(cap, 1 << 14), dtype=torch.uint8, device=device)
        _FLAGS[_key(device)] = t
    return t


def step_flags(qsl_cpu: torch.Tensor):
    """(flags uint8 [T] with the step gate set, FIXUP rows int32, their sequence
    index int32) for a step's query_start_loc (CPU)."""
    qsl = qsl_cpu.numpy().astype(np.int64)
    T = int(qsl[-1])
    seq = np.repeat(np.arange(len(qsl) - 1), np.diff(qsl))
    r = np.arange(T)
    pos = r - qsl[seq]
    fix = (pos < 3) | (r % 128 < 3)
    end = qsl[seq + 1]
    save = fix.copy()
    for d in (1, 2, 3):
        nxt = r + d
        ok = nxt < end
        save[ok] |= fix[nxt[ok]]
    save |= r >= end - 3
    flags = fix.astype(np.uint8) | (save.astype(np.uint8) << 1)
    if T:
        flags[0] |= 4
    fr = np.nonzero(fix)[0]
    return flags, fr.astype(np.int32), seq[fr].astype(np.int32)


def set_step(qsl_cpu: torch.Tensor, device):
    """Metadata builder hook: write this step's flags (gate on); returns
    (fix_rows, fix_seqs) device int32 tensors."""
    flags, fr, fs = step_flags(qsl_cpu)
    buf = _FLAGS[_key(device)]
    assert buf.numel() >= flags.size
    buf[: flags.size].copy_(torch.from_numpy(flags), non_blocking=True)
    logger.info_once("Kimi K3 KDA prefill: causal conv fused into the in_proj GEMM")
    return (
        torch.from_numpy(fr).to(device, non_blocking=True),
        torch.from_numpy(fs).to(device, non_blocking=True),
    )


def clear_step(device) -> None:
    """Metadata builder hook: gate off for this step (the fused GEMM then acts
    as the plain in_proj)."""
    t = _FLAGS.get(_key(device))
    if t is not None:
        t[:1].zero_()


@functools.cache
def _compiled():
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr
    from flashinfer.cute_dsl.utils import get_max_active_clusters

    from . import k31_r2k3qm as K

    kern = K.K31R2Kernel(
        32,
        (256, 256),
        (2, 1),
        False,
        True,
        k31_conv_cols=CONV_COLS,
        k31_halo=1,
        k31_wload=1,
        k31_side=1,
        k31_planes_mode=2,
        k31_pack=2,
        **_KNOBS,
    )
    mac = get_max_active_clusters(2)
    sm, sk, sn = cute.sym_int(), cute.sym_int(), cute.sym_int()
    f8, bf16 = cutlass.Float8E4M3FN, cutlass.BFloat16
    a = cute.runtime.make_fake_compact_tensor(
        f8, (sm, sk), stride_order=(1, 0), assumed_align=16
    )
    b = cute.runtime.make_fake_compact_tensor(
        f8, (sn, sk), stride_order=(1, 0), assumed_align=16
    )
    c = cute.runtime.make_fake_compact_tensor(
        bf16, (sm, sn), stride_order=(1, 0), assumed_align=16
    )
    gm = cute.AddressSpace.gmem
    p32 = make_ptr(cutlass.Float32, 16, gm, 16)
    p8 = make_ptr(cutlass.Uint8, 16, gm, 16)
    pbf = make_ptr(bf16, 16, gm, 16)
    ppl = make_ptr(bf16, 16, gm, 16)
    asf = make_ptr(cutlass.Float8E8M0FNU, 16, gm, 16)
    bsf = make_ptr(cutlass.Float8E8M0FNU, 16, gm, 16)
    al = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (1,), assumed_align=4)
    st = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        kern.k31_wrapper,
        a,
        b,
        c,
        p32,
        p8,
        pbf,
        ppl,
        1,
        1,
        1,
        1,
        asf,
        bsf,
        al,
        mac,
        st,
        options="--opt-level 2 --enable-tvm-ffi",
    )


def in_proj(aq, asf, w_nk, wsf, taps, out, planes) -> None:
    """Fused in_proj: aq [M, 7168] E4M3 + swizzled scales; w_nk [49376, 7168] E4M3 +
    swizzled scales; taps = interleave_taps(conv FP32 [36864, 4]); out BF16
    [M, 49376]; planes BF16 [3, M, 12288]. Reads the step flags."""
    M, K = aq.shape
    N = w_nk.shape[0]
    dev = aq.device
    al = _ALPHA.get(dev)
    if al is None:
        al = _ALPHA[dev] = torch.ones(1, dtype=torch.float32, device=dev)
    flags = _FLAGS.get(_key(dev))
    if flags is None or flags.numel() < M:
        # A zero fill under capture would wipe the flags on every replay.
        assert not torch.cuda.is_current_stream_capturing()
        flags = flags_buffer(dev, M)
    _compiled()(
        aq,
        w_nk,
        out,
        taps.data_ptr(),
        flags.data_ptr(),
        out.data_ptr(),
        planes.data_ptr(),
        (M + 127) // 128,
        (N + 127) // 128,
        (K // 32 + 3) // 4,
        asf.data_ptr(),
        wsf.data_ptr(),
        al,
    )


def interleave_taps(conv_w: torch.Tensor) -> torch.Tensor:
    """[cols, 4] FP32 taps -> [cols / 2, 8] per column pair: w0a, w0b, w1a, w1b,
    w2a, w2b, w3a, w3b."""
    c = conv_w.shape[0]
    return conv_w.view(c // 2, 2, 4).transpose(1, 2).reshape(c // 2, 8).contiguous()


@triton.jit
def _tap(side_ptr, sb, r, pos, d, init, feats, stride_side, stride_state_tok):
    p = pos - d
    return tl.where(
        p >= 0,
        tl.load(side_ptr + (r - d) * stride_side + feats, mask=p >= 0, other=0.0).to(
            tl.float32
        ),
        tl.load(sb + (3 + p) * stride_state_tok, mask=(p < 0) & init, other=0.0),
    )


@triton.jit
def _new_state(
    side_ptr, sb, start, seqlen, t, init, feats, stride_side, stride_state_tok
):
    src = seqlen - 3 + t
    return tl.where(
        src >= 0,
        tl.load(
            side_ptr + (start + src) * stride_side + feats, mask=src >= 0, other=0.0
        ).to(tl.float32),
        tl.load(sb + (t + seqlen) * stride_state_tok, mask=(src < 0) & init, other=0.0),
    )


@triton.jit
def _state_kernel(
    side_ptr,
    state_ptr,
    qsl_ptr,
    ci_ptr,
    hi_ptr,
    stride_side,
    stride_state_seq,
    stride_state_dim,
    stride_state_tok,
    BLOCK_N: tl.constexpr,
):
    s = tl.program_id(0)
    cb = tl.program_id(1)
    start = tl.load(qsl_ptr + s).to(tl.int64)
    seqlen = tl.load(qsl_ptr + s + 1).to(tl.int64) - start
    slot = tl.load(ci_ptr + s).to(tl.int64)
    init = tl.load(hi_ptr + s).to(tl.int1)
    feats = cb * BLOCK_N + tl.arange(0, BLOCK_N)
    sb = state_ptr + slot * stride_state_seq + feats * stride_state_dim
    if seqlen > 0:  # the stock new-state rule; all old-state reads precede the stores
        n0 = _new_state(
            side_ptr, sb, start, seqlen, 0, init, feats, stride_side, stride_state_tok
        )
        n1 = _new_state(
            side_ptr, sb, start, seqlen, 1, init, feats, stride_side, stride_state_tok
        )
        n2 = _new_state(
            side_ptr, sb, start, seqlen, 2, init, feats, stride_side, stride_state_tok
        )
        tl.store(sb + 0 * stride_state_tok, n0)
        tl.store(sb + 1 * stride_state_tok, n1)
        tl.store(sb + 2 * stride_state_tok, n2)


@triton.jit
def _fixup_rows_planes_kernel(
    planes_ptr,
    side_ptr,
    w_ptr,
    state_ptr,
    rows_ptr,
    seqs_ptr,
    qsl_ptr,
    ci_ptr,
    hi_ptr,
    nfix,
    plane_stride,
    stride_side,
    stride_state_seq,
    stride_state_dim,
    stride_state_tok,
    BLOCK_N: tl.constexpr,
    ROWS: tl.constexpr,
    PLANE_W: tl.constexpr,
):
    """The FIXUP rows' conv + SiLU into the [3, M, PLANE_W] planes (BLOCK_N
    divides PLANE_W)."""
    cb = tl.program_id(0)
    g = tl.program_id(1)
    feats = cb * BLOCK_N + tl.arange(0, BLOCK_N)
    plane = (cb * BLOCK_N) // PLANE_W
    pcol = feats - plane * PLANE_W
    w0 = tl.load(w_ptr + feats * 4 + 0)
    w1 = tl.load(w_ptr + feats * 4 + 1)
    w2 = tl.load(w_ptr + feats * 4 + 2)
    w3 = tl.load(w_ptr + feats * 4 + 3)
    for j in range(ROWS):
        i = g * ROWS + j
        if i < nfix:
            r = tl.load(rows_ptr + i).to(tl.int64)
            s = tl.load(seqs_ptr + i)
            start = tl.load(qsl_ptr + s).to(tl.int64)
            slot = tl.load(ci_ptr + s).to(tl.int64)
            init = tl.load(hi_ptr + s).to(tl.int1)
            sb = state_ptr + slot * stride_state_seq + feats * stride_state_dim
            pos = r - start
            h0 = _tap(
                side_ptr, sb, r, pos, 3, init, feats, stride_side, stride_state_tok
            )
            h1 = _tap(
                side_ptr, sb, r, pos, 2, init, feats, stride_side, stride_state_tok
            )
            h2 = _tap(
                side_ptr, sb, r, pos, 1, init, feats, stride_side, stride_state_tok
            )
            cur = tl.load(side_ptr + r * stride_side + feats).to(tl.float32)
            acc = tl.fma(h0, w0, tl.zeros((BLOCK_N,), dtype=tl.float32))
            acc = tl.fma(h1, w1, acc)
            acc = tl.fma(h2, w2, acc)
            acc = tl.fma(cur, w3, acc)
            acc = acc / (1 + tl.exp(-acc))
            tl.store(
                planes_ptr + plane * plane_stride + r * PLANE_W + pcol,
                acc.to(planes_ptr.dtype.element_ty),
            )


def fixup_planes(
    planes,
    side,
    fix_rows,
    fix_seqs,
    conv_w,
    conv_state,
    qsl,
    cache_idx,
    has_init,
    block_n=512,
    rows=16,
):
    """FIXUP rows into the planes + the new conv states; side = out[:, :36864]
    (raw rows, row stride N)."""
    dim = side.shape[1]
    nfix = fix_rows.numel()
    st = (conv_state.stride(0), conv_state.stride(1), conv_state.stride(2))
    if nfix:
        _fixup_rows_planes_kernel[(dim // block_n, triton.cdiv(nfix, rows))](
            planes,
            side,
            conv_w,
            conv_state,
            fix_rows,
            fix_seqs,
            qsl,
            cache_idx,
            has_init,
            nfix,
            planes.stride(0),
            side.stride(0),
            *st,
            BLOCK_N=block_n,
            ROWS=rows,
            PLANE_W=planes.shape[2],
        )
    ns = qsl.numel() - 1
    _state_kernel[(ns, dim // block_n)](
        side,
        conv_state,
        qsl,
        cache_idx,
        has_init,
        side.stride(0),
        *st,
        BLOCK_N=block_n,
    )
