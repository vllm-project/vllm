# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Per-IOD home calibration of a 2 MiB page (the K2 dual-copy mailbox zone,
`layer.DUAL`).

MI355X homes the 8 KiB runs of a 2 MiB page alternately on its two I/O dies;
which parity sits on die 0 depends on the page. One small probe launch (at the
scratch allocation, eager, never in a graph) times chains of dependent
device-scope loads on runs 0..3 from CTAs spread over every XCD; a CTA votes
for the parity whose loads are faster, xor its die (XCC_ID 0-3 / 4-7). The
result only picks which copy a poll reads: values never depend on it."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import Int64, T

from .ops import memrealtime, rsrc, traced

NCTA = 16
ITERS = 24  # ping-pong round trips a run and a pass
PASSES = 2
RUN = 8192
LIMIT = 1 << 17  # poll guard: a missing partner ends the probe, never hangs
OUT_WORDS = 8  # xcc, t[run 0..3] (pinger), timeouts, spare


def _getreg_xcc():
    return fx.Int32(
        llvm.inline_asm(
            T.i32,
            [],
            "s_getreg_b32 $0, hwreg(HW_REG_XCC_ID)",
            "=s",
            has_side_effects=True,
        )
    )


@traced
def _wait_eq(zr, w, val):
    """Poll word `w` of the zone until it holds `val` or the guard runs out;
    -> the poll count (LIMIT on a time-out)."""
    g = fx.Int32(0)
    v = fx.Int32(bo.buffer_load(zr, w, vec_width=1, dtype=T.i32, cache_modifier=16))
    while (v != val) & (g < fx.Int32(LIMIT)):
        rocdl.s_sleep(0)
        v = fx.Int32(bo.buffer_load(zr, w, vec_width=1, dtype=T.i32, cache_modifier=16))
        g = g + fx.Int32(1)
    return g


def _build():
    @flyc.kernel(name="dsv41_mono_numa_pp", known_block_size=[64, 1, 1])
    def kprobe(zone: Int64, out: Int64):
        bid = fx.Int32(fx.block_idx.x)
        tid = fx.Int32(fx.thread_idx.x)
        xcc = _getreg_xcc()
        zr = rsrc(zone)
        orr = rsrc(out)
        ob = bid * fx.Int32(OUT_WORDS)
        # among CTAs 0..7 (one an XCD) the one on XCC 0 pings, the one on XCC 1
        # (same die) answers; the others only report their XCC
        ping = (bid < fx.Int32(8)) & (xcc == fx.Int32(0))
        pong = (bid < fx.Int32(8)) & (xcc == fx.Int32(1))
        if tid == fx.Int32(0):
            bo.buffer_store(xcc, orr, ob)
            if ping | pong:
                # ping waits on fb, pong on fa (xcc is 0 / 1 here)
                woff = fx.Int32(64) - xcc * fx.Int32(64)
                bad = fx.Int32(0)
                ts = [fx.Int32(0)] * 4
                for p in range_constexpr(PASSES):
                    for r in range_constexpr(4):
                        fa = fx.Int32(r * RUN // 4)
                        t0 = memrealtime()
                        for i in range_constexpr(ITERS):
                            val = fx.Int32(1 + i + 100 * r + 1000 * p)
                            if ping:
                                bo.buffer_store(val, zr, fa, cache_modifier=16)
                            g = _wait_eq(zr, fa + woff, val)
                            if pong:
                                bo.buffer_store(
                                    val, zr, fa + fx.Int32(64), cache_modifier=16
                                )
                            bad = bad + (g >> fx.Int32(17))
                        ts[r] = ts[r] + fx.Int32(memrealtime() - t0)
                for r in range_constexpr(4):
                    bo.buffer_store(ts[r], orr, ob + fx.Int32(1 + r))
                bo.buffer_store(bad, orr, ob + fx.Int32(5))

    @flyc.jit
    def launch(zone: Int64, out: Int64, stream: fx.Stream = fx.Stream(None)):  # noqa: B008
        kprobe(zone, out).launch(grid=(NCTA,), block=(64,), stream=stream)

    return launch


_LAUNCH = []


def probe_raw(buf: torch.Tensor, zoff: int) -> list:
    """Per CTA [xcc, t run 0..3 (pinger), ok, -, -] of one probe launch on the
    2 MiB-aligned page at byte `zoff` of `buf` (zero; zero again after)."""
    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    if not _LAUNCH:
        _LAUNCH.append(_build())
    out = torch.zeros(NCTA, OUT_WORDS, dtype=torch.int32, device=buf.device)
    _run_compiled(
        _LAUNCH[0], buf.data_ptr() + zoff, out.data_ptr(), torch.cuda.current_stream()
    )
    torch.accelerator.synchronize()
    buf[zoff : zoff + 4 * RUN].zero_()
    torch.accelerator.synchronize()
    return out.cpu().tolist()


def numa_k(buf: torch.Tensor, zoff: int, reps: int = 3) -> int:
    """0 if the even 8 KiB runs of the page at byte `zoff` of `buf` are homed
    on die 0 (XCDs 0-3), 1 if the odd ones are: the ping-pong between XCC 0
    and XCC 1 is faster on runs homed on their die. Majority over `reps`
    launches; 0 when no launch gives a valid answer."""
    votes = []
    for _ in range(reps):
        o = probe_raw(buf, zoff)
        pings = [r for r in o[:8] if r[0] == 0]
        pongs = [r for r in o[:8] if r[0] == 1]
        if len(pings) != 1 or len(pongs) != 1 or pings[0][5] or pongs[0][5]:
            continue
        t = pings[0][1:5]
        even, odd = t[0] + t[2], t[1] + t[3]
        if min(even, odd) <= 0 or abs(even - odd) * 20 < min(even, odd):
            continue  # < 5 % apart: no vote
        votes.append(0 if even < odd else 1)
    return 1 if votes.count(1) > votes.count(0) else 0
