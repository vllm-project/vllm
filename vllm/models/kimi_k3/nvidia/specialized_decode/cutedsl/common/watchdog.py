# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Poll-loop watchdog for the specialized decode kernels (debug only; K31_WATCHDOG=1).

Off by default: with K31_WATCHDOG unset every helper here traces to nothing, so the
kernels compile exactly as before.

On: every instrumented poll loop (Lamport mailboxes, flags, NaN/sentinel-armed slots,
count lanes, mbarrier parity waits) reads %globaltimer each spin. A thread that has spun
longer than K31_WATCHDOG_NS (default 50 ms) claims a record in a host-mapped buffer,
writes (site id, start/now times, polled address, waited-for source / parity / target,
observed value, block, thread, SM, the site's pass count), fences at system scope and
traps. A daemon thread on the host decodes the records into the log (and
$K31_WATCHDOG_DIR/wd.<host>.<pid>.txt) with the rank and the site names.

Pass counts: warp leaders of block 0 that leave an instrumented loop add 1 to the
site's counter; the dump after a trap shows how far the step got (which sites passed
how many times), so the layer of the hung launch can be read from the counts.

The buffer lives at a fixed virtual address (mmap MAP_FIXED_NOREPLACE, then
cudaHostRegister) so its address, baked into the kernels as a constant, is the same in
every process (persistent JIT caches stay valid). Use a watchdog-only CUTE_DSL cache.
"""

import ctypes
import mmap
import os
import socket
import sys
import threading
import time
import zlib

from cutlass import Int64, Uint32, Uint64

from .primitives import asm

ENABLED = os.environ.get("K31_WATCHDOG", "0") == "1"
TIMEOUT_NS = int(float(os.environ.get("K31_WATCHDOG_NS", "50e6")))

SIZE = 1 << 16
PASS_OFF = 4096  # u32 [KIDS]
KIDS = 4096
REC_OFF = PASS_OFF + 4 * KIDS
REC_WORDS = 16
MAX_REC = (SIZE - REC_OFF) // (8 * REC_WORDS)
MAGIC = 0xD06D
_CANDIDATES = (0x6B3100000000, 0x5B3100000000, 0x4B3100000000, 0x3B3100000000)

_base = None
_names: dict[int, str] = {}
_lock = threading.Lock()


def kid(site: str) -> int:
    k = zlib.crc32(site.encode()) % KIDS
    _names.setdefault(k, site)
    return k


def _rank() -> str:
    try:
        import torch.distributed as dist

        if dist.is_initialized():
            return str(dist.get_rank())
    except Exception:
        pass
    return os.environ.get("RANK", os.environ.get("LOCAL_RANK", "?"))


def _allocate() -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                          ctypes.c_int, ctypes.c_long)
    flags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | 0x100000  # MAP_FIXED_NOREPLACE
    prot = mmap.PROT_READ | mmap.PROT_WRITE
    address = None
    for want in _CANDIDATES:
        got = libc.mmap(want, SIZE, prot, flags, -1, 0)
        if got == want:
            address = got
            break
    if address is None:
        got = libc.mmap(None, SIZE, prot, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
        assert got not in (None, ctypes.c_void_p(-1).value), "watchdog mmap failed"
        address = got
        print(f"[k31 watchdog] fixed address unavailable; buffer at {address:#x} "
              "(clear the cutedsl JIT cache between processes)", file=sys.stderr)
    ctypes.memset(address, 0, SIZE)
    try:
        import torch

        err = torch.cuda.cudart().cudaHostRegister(address, SIZE, 1 | 2)  # portable|mapped
        if int(err) != 0:
            print(f"[k31 watchdog] cudaHostRegister error {err}; relying on ATS",
                  file=sys.stderr)
    except Exception as exc:  # pragma: no cover
        print(f"[k31 watchdog] cudaHostRegister failed ({exc}); relying on ATS",
              file=sys.stderr)
    return address


def base() -> int:
    """The buffer address (allocated, and the host reader started, on first use)."""
    global _base
    with _lock:
        if _base is None:
            _base = _allocate()
            threading.Thread(target=_reader, args=(_base,), daemon=True,
                             name="k31-watchdog").start()
            print(f"[k31 watchdog] on: rank {_rank()} buffer {_base:#x} timeout "
                  f"{TIMEOUT_NS} ns", file=sys.stderr, flush=True)
    return _base


def _decode(address: int, count: int) -> list[str]:
    lines = []
    rank, host = _rank(), socket.gethostname()
    for i in range(min(count, MAX_REC)):
        w = (ctypes.c_uint64 * REC_WORDS).from_address(address + REC_OFF + 8 * REC_WORDS * i)
        k = int(w[0]) & 0xFFFF
        if int(w[0]) >> 48 != MAGIC:
            lines.append(f"rec {i}: incomplete")
            continue
        b, t = int(w[7]), int(w[8])
        lines.append(
            f"[k31 watchdog] host {host} rank {rank} rec {i}: site {_names.get(k, '?')} "
            f"(kid {k}) spun {(int(w[2]) - int(w[1])) / 1e6:.1f} ms; addr {int(w[3]):#x} "
            f"src/parity {ctypes.c_int64(int(w[4])).value} want {ctypes.c_int64(int(w[5])).value:#x} "
            f"seen {int(w[6]):#x}; block ({b & 0xFFFF},{b >> 16 & 0xFFFF},{b >> 32 & 0xFFFF}) "
            f"thread ({t & 0xFFFF},{t >> 16 & 0xFFFF},{t >> 32 & 0xFFFF}) sm {int(w[9])} "
            f"site passes {int(w[10])} t_start {int(w[1])}")
    passes = (ctypes.c_uint32 * KIDS).from_address(address + PASS_OFF)
    done = [f"{_names.get(k, '?')}={int(passes[k])}" for k in range(KIDS) if passes[k]]
    lines.append(f"[k31 watchdog] rank {rank} passes (block-0 warp leaders): "
                 + (", ".join(sorted(done)) if done else "none"))
    return lines


def dump(address=None) -> list[str]:
    address = address or _base
    if address is None:
        return []
    count = int(ctypes.c_uint32.from_address(address).value)
    return _decode(address, count)


def _reader(address: int):
    seen, last = 0, 0.0
    out = os.path.join(os.environ.get("K31_WATCHDOG_DIR", "/tmp"),
                       f"wd.{socket.gethostname()}.{os.getpid()}.txt")
    while True:
        time.sleep(0.01)
        count = int(ctypes.c_uint32.from_address(address).value)
        if count == seen:
            continue
        time.sleep(0.02)  # let the other trapping threads land their records
        count = int(ctypes.c_uint32.from_address(address).value)
        lines = _decode(address, count)
        seen = count
        text = "\n".join(lines[-200:]) + "\n"
        sys.stderr.write(text)
        sys.stderr.flush()
        try:
            with open(out, "a") as f:
                f.write(f"== {time.time():.3f} count {count}\n" + text)
        except OSError:
            pass
        if time.time() - last > 1:
            last = time.time()


# ---------------------------------------------------------------- device side
# Each helper is one inline-PTX block: no DSL control flow, buffer / counter addresses
# and the site id as immediates. Off: plain Python that emits nothing.


@asm(Uint64)
def _now():
    return "mov.u64 $0,%globaltimer;", "=l,~{memory}", ()


def ptx(site: str, t0: str, address: str = "0", src: str = "0", want: str = "0",
        seen: str = "0") -> str:
    """PTX block (its own scope) for a hand-written poll loop: trap with a record when
    %globaltimer - `t0` (a .u64 register) exceeds the timeout. Operands are PTX
    register names or immediates: `address`, `src`, `want` 64-bit, `seen` 32-bit.
    Empty when the watchdog is off."""
    if not ENABLED:
        return ""
    buffer, k = base(), kid(site)
    rec, counter = buffer + REC_OFF, buffer + PASS_OFF + 4 * k
    st = "@ok st.relaxed.sys.global.u64"
    return (
        "{ .reg .u32 wds,wda,wdb,wdc; .reg .u64 wdn,wdd,wdr,wdx,wdp,wdq; .reg .pred wdt,ok;"
        f" mov.u64 wdn,%globaltimer; sub.u64 wdd,wdn,{t0};"
        f" setp.gt.u64 wdt,wdd,{TIMEOUT_NS}; mov.u32 wds,0xffffffff;"
        f" mov.u64 wdx,{buffer};"
        " @wdt atom.relaxed.sys.global.add.u32 wds,[wdx],1;"
        f" setp.lt.u32 ok,wds,{MAX_REC};"
        f" mul.wide.u32 wdr,wds,{8 * REC_WORDS}; mov.u64 wdx,{rec}; add.u64 wdr,wdr,wdx;"
        f" {st} [wdr+8],{t0}; {st} [wdr+16],wdn;"
        f" mov.b64 wdp,{address}; {st} [wdr+24],wdp;"
        f" mov.b64 wdp,{src}; {st} [wdr+32],wdp;"
        f" mov.b64 wdp,{want}; {st} [wdr+40],wdp;"
        f" mov.b32 wda,{seen}; cvt.u64.u32 wdp,wda; {st} [wdr+48],wdp;"
        " mov.u32 wda,%ctaid.x; mov.u32 wdb,%ctaid.y; mov.u32 wdc,%ctaid.z;"
        " cvt.u64.u32 wdp,wda; cvt.u64.u32 wdq,wdb; shl.b64 wdq,wdq,16; or.b64 wdp,wdp,wdq;"
        " cvt.u64.u32 wdq,wdc; shl.b64 wdq,wdq,32; or.b64 wdp,wdp,wdq;"
        f" {st} [wdr+56],wdp;"
        " mov.u32 wda,%tid.x; mov.u32 wdb,%tid.y; mov.u32 wdc,%tid.z;"
        " cvt.u64.u32 wdp,wda; cvt.u64.u32 wdq,wdb; shl.b64 wdq,wdq,16; or.b64 wdp,wdp,wdq;"
        " cvt.u64.u32 wdq,wdc; shl.b64 wdq,wdq,32; or.b64 wdp,wdp,wdq;"
        f" {st} [wdr+64],wdp;"
        f" mov.u32 wda,%smid; cvt.u64.u32 wdp,wda; {st} [wdr+72],wdp;"
        f" mov.u64 wdx,{counter}; mov.u32 wda,0; @ok ld.relaxed.sys.global.u32 wda,[wdx];"
        f" cvt.u64.u32 wdp,wda; {st} [wdr+80],wdp;"
        " @wdt fence.sc.sys;"
        f" mov.u64 wdx,{(MAGIC << 48) | k}; {st} [wdr],wdx;"
        " @wdt fence.sc.sys; @wdt trap; } "
    )


@asm()
def _check(t0, address, src, want, seen, *, site):
    code = ptx(site, "$0", "$1", "$2", "$3", "$4")
    operands = (Uint64(t0), Int64(address), Int64(src), Int64(want), Uint32(seen))
    return code, "l,l,l,l,r,~{memory}", operands


@asm()
def _pass(*, counter):
    code = (
        "{ .reg .u32 a,b; .reg .u64 x; .reg .pred p;"
        " mov.u32 a,%ctaid.x; mov.u32 b,%ctaid.y; or.b32 a,a,b; mov.u32 b,%ctaid.z;"
        " or.b32 a,a,b; mov.u32 b,%laneid; or.b32 a,a,b; setp.eq.u32 p,a,0;"
        f" mov.u64 x,{counter}; @p red.relaxed.sys.global.add.u32 [x],1; }}"
    )
    return code, "~{memory}", ()


def start():
    """Spin start time; None (nothing emitted) when the watchdog is off."""
    return _now() if ENABLED else None


def check(t0, site: str, src=0, want=0, seen=0, address=0):
    """In a poll loop: trap with a record once it has spun past the timeout.
    `src`: the waited-for source / slot / parity; `want`: the expected value or
    pending mask; `seen`: the observed word; `address`: the polled address."""
    if ENABLED:
        _check(t0, address, src, want, seen, site=site)


def passed(site: str):
    """After a poll loop: count the pass (block-0 warp leaders only)."""
    if ENABLED:
        _pass(counter=base() + PASS_OFF + 4 * kid(site))


def addr(pointer):
    """A pointer / iterator's address as Int64 (0 when the watchdog is off)."""
    if not ENABLED:
        return 0
    if hasattr(pointer, "iterator"):
        pointer = pointer.iterator
    if hasattr(pointer, "toint"):
        return Int64(pointer.toint())
    return Int64(pointer)
