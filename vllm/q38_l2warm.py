"""Q38 P17: side-stream L2 warm-up of upcoming weights inside a measured DRAM trough.

The C1 DRAM curve of a GDN layer has a ~25-30 us trough after the in_proj GEMV
(in_proj tail, in_proj_ba, conv, GDN core: DRAM < 35 %), followed by kernels that
stream immutable weights (out_proj 16 MB, the FFN hyper-connection down/up 13 MB,
router + shared expert 6 MB). A persistent kernel on a side stream, forked right
after in_proj, reads those weights with ordinary loads (allocating in L2; prefetch
hints proved lossy on this GPU) so the consumers hit L2. No numerics or dependencies
change: weights are constant, the side stream rejoins at the end of the decoder
layer.
"""

import os

import torch
import triton
import triton.language as tl

MAXR = 8


@triton.jit
def _warm_kernel(
    out_ptr,
    p0,
    n0,
    p1,
    n1,
    p2,
    n2,
    p3,
    n3,
    p4,
    n4,
    p5,
    n5,
    p6,
    n6,
    p7,
    n7,
    CH: tl.constexpr,
    NPROG: tl.constexpr,
    EVL: tl.constexpr = False,
):
    # n* = chunks per region (CH int32 each); the last chunk of a region is masked by
    # its true size via sizes below
    pid = tl.program_id(0)
    o = tl.arange(0, CH)
    acc = tl.zeros([CH], dtype=tl.int32)
    c0 = n0
    c1 = c0 + n1
    c2 = c1 + n2
    c3 = c2 + n3
    c4 = c3 + n4
    c5 = c4 + n5
    c6 = c5 + n6
    c7 = c6 + n7
    for c in range(pid, c7, NPROG):
        if c < c0:
            p = p0 + c.to(tl.int64) * CH
        elif c < c1:
            p = p1 + (c - c0).to(tl.int64) * CH
        elif c < c2:
            p = p2 + (c - c1).to(tl.int64) * CH
        elif c < c3:
            p = p3 + (c - c2).to(tl.int64) * CH
        elif c < c4:
            p = p4 + (c - c3).to(tl.int64) * CH
        elif c < c5:
            p = p5 + (c - c4).to(tl.int64) * CH
        elif c < c6:
            p = p6 + (c - c5).to(tl.int64) * CH
        else:
            p = p7 + (c - c6).to(tl.int64) * CH
        if EVL:
            # R4-3: lines that must survive the next ~100 MB of streaming (next layer's
            # o_proj weights)
            acc += tl.load(p + o, eviction_policy="evict_last")
        else:
            acc += tl.load(p + o)
    tl.store(out_ptr + pid, tl.sum(acc))


class L2Warm:
    """Per-call-site warm plan: a fixed list of weight tensors read in full (rounded
    down to CH words).
    """

    def __init__(
        self, tensors, ch: int = 4096, nprog: int = 0, evict_last: bool = False
    ):
        regs = []
        for t in tensors:
            if t is None or not t.is_cuda or t.numel() == 0:
                continue
            t = t.detach()
            if not t.is_contiguous():
                continue
            nbytes = t.numel() * t.element_size()
            words = (
                t.reshape(-1).view(torch.uint8)[: (nbytes // 4) * 4].view(torch.int32)
            )
            n = words.numel() // ch
            if n:
                regs.append((words, n))
        self.ch = ch
        self.evl = evict_last
        self.regs = regs[:MAXR]
        self.nbytes = sum(n * ch * 4 for _, n in self.regs)
        self.nprog = nprog or int(os.environ.get("Q38_L2WARM_PROGS", "64"))
        dev = self.regs[0][0].device if self.regs else None
        self.out = (
            torch.empty(self.nprog, dtype=torch.int32, device=dev)
            if dev is not None
            else None
        )

    def launch(self):
        if not self.regs:
            return
        args = []
        for i in range(MAXR):
            if i < len(self.regs):
                args += [self.regs[i][0], self.regs[i][1]]
            else:
                args += [self.regs[0][0], 0]
        if _CARVE >= 0 and not getattr(self, "_carve_done", False):
            # compile without launching (safe inside a graph capture) and set the
            # carveout before the first launch
            k = _warm_kernel.warmup(
                self.out,
                *args,
                CH=self.ch,
                NPROG=self.nprog,
                EVL=self.evl,
                num_warps=4,
                grid=(self.nprog,),
            )
            _set_carveout(k, _CARVE)
            self._carve_done = True
        _warm_kernel[(self.nprog,)](
            self.out, *args, CH=self.ch, NPROG=self.nprog, EVL=self.evl, num_warps=4
        )


# R3-1: the warm kernel needs 16 B of shared memory, so an idle SM it lands on is
# reconfigured to a small smem carveout
# and no GEMV CTA (24-50 KB smem) can co-reside there while it runs (PIC-C: o_proj 160
# CTAs on 140 SMs). A max-shared
# preference (100) keeps those SMs usable by the main-stream kernels; L1 is irrelevant
# to this streaming kernel.
_CARVE = int(os.environ.get("Q38_L2WARM_CARVEOUT", "-1"))
_CARVE_SET = set()


def _set_carveout(kernel, pct: int) -> None:
    import ctypes

    if kernel is None or id(kernel) in _CARVE_SET:
        return
    kernel._init_handles()
    rc = ctypes.CDLL("libcuda.so.1").cuFuncSetAttribute(
        ctypes.c_void_p(kernel.function), 9, ctypes.c_int(pct)
    )
    assert rc == 0, f"cuFuncSetAttribute(PREFERRED_SHARED_MEMORY_CARVEOUT) failed: {rc}"
    _CARVE_SET.add(id(kernel))


_SIDE = {}
_ENABLED = os.environ.get("Q38_L2WARM", "0") == "1"
# r22 s1 (S1-1): torch.cuda.Stream() hands out streams round-robin from a pool of 32 per
# priority, and vLLM's main
# (capture) stream comes from the same pool. At V12 the INEXT warm's side stream was the
# main stream itself, so the
# warm ran in line between o_proj and the HC combine+norm in every layer (0.54 ms /
# step). Q38_SIDE_DEDICATED=1 gives
# each warm side stream its own CUDA stream (cuStreamCreate, non-blocking), which can
# never alias a pool stream.
_DEDICATED = os.environ.get("Q38_SIDE_DEDICATED", "0") == "1"


def _dedicated_stream(dev):
    import ctypes

    cu = ctypes.CDLL("libcuda.so.1")
    h = ctypes.c_void_p()
    rc = cu.cuStreamCreate(ctypes.byref(h), ctypes.c_uint(1))  # CU_STREAM_NON_BLOCKING
    assert rc == 0, f"cuStreamCreate failed: {rc}"
    return torch.cuda.ExternalStream(h.value, device=dev)


def _side(cur, key: str):
    k = (cur.device, key)
    if _DEDICATED:
        s = _SIDE.get(k)
        if s is None:
            s = _SIDE[k] = _dedicated_stream(cur.device)
    else:
        new = k not in _SIDE
        s = _SIDE.setdefault(
            k, torch.cuda.Stream(device=cur.device, priority=0)
        )  # deployed behaviour
        if not new:
            return s
    if k not in _SIDE_LOGGED:
        _SIDE_LOGGED.add(k)
        al = [
            kk[1]
            for kk, v in _SIDE.items()
            if kk != k and v.cuda_stream == s.cuda_stream
        ]
        print(
            f"q38 side stream '{key}': 0x{s.cuda_stream:x}"
            f"{' == current stream' if s.cuda_stream == cur.cuda_stream else ''}"
            f"{' aliases side ' + repr(al) if al else ''}"
            f"{' (dedicated)' if _DEDICATED else ''}",
            flush=True,
        )
    return s


_SIDE_LOGGED = set()


def _can_fork() -> bool:
    """Only inside FULL cudagraph capture/replay or eager: a piecewise (breakable)
    capture may end a graph segment between the fork and the join, which leaves the
    side stream outside any capture.
    """
    try:
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

        if BreakableCUDAGraphCapture.is_active():
            return False
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )

        if (
            is_forward_context_available()
            and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE
        ):
            return False
    except ImportError:
        pass
    return True


def fork_warm(plan: "L2Warm | None", key: str = ""):
    """Fork a side stream (one per device and key) from the current stream and run the
    warm plan on it. Returns the side stream.
    """
    if plan is None or not plan.regs or not _can_fork():
        return None
    cur = torch.cuda.current_stream()
    side = _side(cur, key)
    side.wait_stream(cur)
    with torch.cuda.stream(side):
        plan.launch()
    return side


def fork_warm_after(plan: "L2Warm | None", ev, key: str = ""):
    """r22 s1 (S1-1): like fork_warm, but the side stream waits on an event recorded
    earlier on the current stream instead of on the current stream's tail, so the
    warm can be captured after later main-stream kernels while it still depends only
    on the work before the event.
    """
    if plan is None or not plan.regs or ev is None or not _can_fork():
        return None
    cur = torch.cuda.current_stream()
    side = _side(cur, key)
    side.wait_event(ev)
    with torch.cuda.stream(side):
        plan.launch()
    return side


def fork_extra(plans):
    """r22 E1: fork each (plan, key) of a list on its own side stream (dedicated with
    Q38_SIDE_DEDICATED=1), right after the caller's P17 warm fork; returns the forked
    side streams (the decoder layer joins them at its end).
    """
    if not plans:
        return None
    sides = []
    for plan, key in plans:
        s = fork_warm(plan, key=key)
        if s is not None:
            sides.append(s)
    return sides or None


def join(side):
    if side is not None:
        torch.cuda.current_stream().wait_stream(side)


# R4-3: a warm plan handed to the MoE path, forked right before FC2 (FC2 + the next HC
# chain leave DRAM to spare); the
# event recorded after the warm lets a later layer join exactly this warm (wait_stream
# would also wait for warms queued
# on the same side stream after it).
_PENDING = None
_EVENT = None


def set_pending(plan) -> None:
    global _PENDING
    _PENDING = plan


def fork_pending() -> None:
    """Called by the MoE decode path before launching FC2."""
    global _PENDING, _EVENT
    plan, _PENDING = _PENDING, None
    side = fork_warm(plan, key="onext")
    if side is not None:
        ev = torch.cuda.Event()
        ev.record(side)
        _EVENT = ev


def take_event():
    """Event of the warm forked since set_pending (None if the MoE path did not fork
    it); clears the pending plan.
    """
    global _PENDING, _EVENT
    ev, _EVENT, _PENDING = _EVENT, None, None
    return ev
