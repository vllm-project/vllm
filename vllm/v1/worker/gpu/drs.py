# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K31_DRS (default on; K31_DRS=0 opts out): the device-resident decode step.

One composed CUDA graph per (request, request slots, batch descriptor) runs a
whole uniform speculative decode step: the K31_NP1 next-step input build, the
mamba pre-copy, the attention-metadata launches, the target FULL graph, logits +
HeadGather + rejection sampling, the post-sample state update, the drafter's
prepare, the early drafter context graph (side stream) and the drafter query
graph, and the draft-token scatter.

It is captured once from a real step: the stock python of the step runs under a
stream capture (thread-local mode) on the main stream, and each FULL graph it
would replay (target, early context, drafter) is spliced into the capture as a
child-graph node instead (a replay inside a capture is illegal). Later steps with
the same signature skip all of that python: the host does the scheduler
bookkeeping, one graph launch, the output copy and the draft-width bookkeeping.

Validity: the per-step host decisions the captured python makes are constant for
one request in one slot on a non-boundary uniform verify step (checked per step
in O(1)); everything that changes per step is read on device (K31_NP1 writes the
inputs and metadata). A step near a mamba block boundary (the deferred RecoverSSM
then commits eagerly, a host decision) and any non-matching step take the stock
path. A capture is refused if it contains a host-to-device copy (it would replay
stale host data). K31_DRS_VERIFY=N re-captures a key N steps later and compares
every kernel's scalar arguments with the first capture (per-step host values
baked into a launch would differ).

Env: K31_DRS=1 (default off), K31_DRS_SWITCH=<file> (word on/off, read every 0.2 s: in-server
A/B), K31_DRS_WARM (eligible stock steps before the first capture, default 4),
K31_DRS_MAX (cached composites, default 4), K31_DRS_VERIFY (default 0),
K31_DRS_LOG (stats every N DRS steps, default 2000).
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.v1.worker.gpu import k31_ab

logger = init_logger(__name__)

_TLS = threading.local()


# Set by DrsStep.create when the deployment is one DRS does not model (DP > 1 or PP > 1):
# DRS then stays off in this process, including its capture-time side effects
# (keep_graph captures, the third HeadGather mailbox, RecoverSSM capture handling).
_FORCED_OFF = False


# K31_SNAP (default on under K31_DRS): exact step boundary. Each composite writes its
# outputs (tokens, num_sampled, drafted/verified counts) into a 2-slot device ring on a
# side branch, and the drafted/verified counts run on that branch beside the sampler.
# The next step then waits only for the output copy that last read the slot it writes
# (two steps back, long done) instead of this step's copy: same values, no boundary
# wait. Served same-content A/B (sgl3-ab1, BASE 9): -23.9 us/step. K31_SNAP=0 opts out.
_SNAP_DEFAULT = (
    frozenset(("snap", "sidedv"))
    if os.environ.get("K31_SNAP", "1") not in ("", "0")
    else frozenset()
)
# Diagnostic A/B switch (off unless set): K31_SNAP_SWITCH=<file> holding "off" (stock
# boundary), "sidedv" (counts on the side branch only) or nothing (default). Read at a
# request's first step and frozen for it, so every TP rank takes the same path.
_SG_FILE = os.environ.get("K31_SNAP_SWITCH") or None
_SG_CACHE: dict = {}

# K31_SG_TAIL (STEPGLUE): composite-only reorderings of the served step tail. Default
# "pcopy ectx hfork pctx" (pctx: STEPGLUE-4/5 prefill-step graphs, served fspx A-X; tail words served in-server A-B-A sgt_ab2, 12-12: all four words -17.0 us/step,
# n 4, A-A sd 7.6; prep1 is superseded by K31_DFLASH_PREP1, default on); K31_SG_TAIL=off
# (or 0) opts out. Each is a word (comma list in the env; also accepted in the K31_SNAP_SWITCH file,
# where they ride the same per-request freeze and are part of the composite key):
#   pcopy  a spliced FULL graph's trailing chain of output-copy nodes runs in parallel
#          (same copies; the chain only orders independent buffers)
#   ectx   the early drafter context step forks at the target's end, not at the
#          logits gather (the bench's K31_BENCH_SE2 fork point)
#   prep1  one _prepare_dflash_inputs launch for every draft KV group
#   hfork  the attention-metadata launches (mqa schedule) on a branch beside the
#          Mamba pre-copy, joined before the target graph
# All are ordering-only (same kernels, same operands): bitwise by construction.
#   pctx   (STEPGLUE-4 SGT-FIRST-F1; prefill steps, not composites) the drafter's
#          prefill context step (combine + context K/V of every prefill row) replays
#          a token-bucket CUDA graph instead of ~100 eager launches; same ops, padded
#          rows write no K/V
_TAIL_WORDS = ("pcopy", "ectx", "prep1", "hfork", "pctx")
_TAIL_DEFAULT = frozenset(
    w
    for w in os.environ.get("K31_SG_TAIL", "pcopy ectx hfork pctx").replace(",", " ").split()
    if w in _TAIL_WORDS
)
_SNAP_DEFAULT = _SNAP_DEFAULT | _TAIL_DEFAULT


def tail_flag(name: str) -> bool:
    """A K31_SG_TAIL word of the composite being captured (False outside a capture)."""
    return splicing() and name in getattr(_TLS, "flags", ())


_ENGAGED: set = set()


def tail_engaged(word: str, detail: str = "") -> None:
    """Runtime engagement marker (lane_common ENGAGED CHECK): logged once per
    (word, flag set of the composite being captured), so each A/B arm proves
    its own path ran, not only the first arm that used the word."""
    key = (word, tuple(sorted(getattr(_TLS, "flags", ()))))
    if key not in _ENGAGED:
        _ENGAGED.add(key)
        logger.info("K31_SG_ENGAGED %s flags=%s %s", word, ",".join(key[1]), detail)


def tail_join_later(stream, *keep) -> None:
    """A side branch the composite joins at its end (K31_SG_TAIL); `keep`
    tensors stay referenced until the capture ends."""
    j = getattr(_TLS, "joins", None)
    if j is not None and stream not in j:
        j.append(stream)
    k = getattr(_TLS, "keep", None)
    if k is not None:
        k.extend(keep)


def sg_flags_for(rid) -> frozenset:
    if _SG_FILE is None:
        return _SNAP_DEFAULT
    f = _SG_CACHE.get(rid)
    if f is None:
        try:
            with open(_SG_FILE) as fh:
                w = fh.read().split()
        except OSError:
            w = []
        f = (
            _SNAP_DEFAULT
            if not w
            else frozenset(x for x in w if x in ("snap", "sidedv") + _TAIL_WORDS)
        )
        if len(_SG_CACHE) > 4096:
            _SG_CACHE.clear()
        _SG_CACHE[rid] = f
        logger.info("K31_SNAP flags for request %s: %s", rid, sorted(f))
    return f


def drs_env_on() -> bool:
    # Default ON since STEPGLUE gate 4 (12-11): 0 post-warmup decode-step fallbacks over a
    # 30-min C1 AgentX replay (55,651 composite replays, 8 captures = 4 warmup + 4 near
    # patterns, 0 capture failures, forced AL 3.957); paired served probe on - off
    # -0.010 ms (GPU-bound today). K31_DRS=0 opts out. Only validated with DP = 1 and
    # PP = 1; DrsStep.create forces it off for other deployments.
    # Default OFF since the rteff same-boot A/B (12-14, TP8+DCP8 1P1D, C14, B1-9):
    # medians equal on/off, while ON added the capture tail (mean +0.2..+2.1 ms/step,
    # p90 2x at B6-7, 5-12 % slow steps) with the composite cache thrashing at
    # K31_DRS_MAX=32 (1513 captures / 1481 evictions). K31_DRS=1 opts in.
    if _FORCED_OFF:
        return False
    return os.environ.get("K31_DRS", "0") not in ("", "0")


def keep_graph() -> bool:
    """Captures keep their cudaGraph_t (needed to splice them) only under K31_DRS."""
    return drs_env_on()


def splicing() -> bool:
    return getattr(_TLS, "splice", False)


def _rt():
    from cuda.bindings import runtime as rt

    return rt


def splice(graph: torch.cuda.CUDAGraph) -> None:
    """Add `graph` (captured with keep_graph=True) as a child-graph node of the
    capture in progress on the current stream, after the stream's current
    dependencies, and make it the stream's only dependency."""
    rt = _rt()
    s = torch.cuda.current_stream().cuda_stream
    r = rt.cudaStreamGetCaptureInfo(s)
    if r[0] != rt.cudaError_t.cudaSuccess:
        raise RuntimeError(f"K31_DRS splice: capture info {r[0]}")
    if r[1] != rt.cudaStreamCaptureStatus.cudaStreamCaptureStatusActive:
        raise RuntimeError("K31_DRS splice: stream not capturing")
    cgraph, deps, ndeps = r[3], r[4], r[-1]
    child = rt.cudaGraph_t(init_value=graph.raw_cuda_graph())
    clone = None
    if tail_flag("pcopy"):
        clone = _parallel_tail_copies(rt, child)
        if clone is not None:
            child = clone
    err, node = rt.cudaGraphAddChildGraphNode(cgraph, deps, ndeps, child)
    if clone is not None:
        rt.cudaGraphDestroy(clone)  # the child node holds its own copy
    if err != rt.cudaError_t.cudaSuccess:
        raise RuntimeError(f"K31_DRS splice: add child {err}")
    flags = rt.cudaStreamUpdateCaptureDependenciesFlags.cudaStreamSetCaptureDependencies
    res = rt.cudaStreamUpdateCaptureDependencies(s, [node], None, 1, flags)
    if res[0] != rt.cudaError_t.cudaSuccess:
        raise RuntimeError(f"K31_DRS splice: update deps {res[0]}")
    _TLS.spliced = getattr(_TLS, "spliced", 0) + 1


def _deps(rt, node, dependents: bool) -> list:
    f = rt.cudaGraphNodeGetDependentNodes if dependents else rt.cudaGraphNodeGetDependencies
    try:
        r = f(node, 0)
    except TypeError:  # CUDA 13 bindings: (node, edgeData, n)
        r = f(node, None, 0)
    n = r[-1]
    if n == 0:
        return []
    try:
        r = f(node, n)
    except TypeError:
        r = f(node, None, n)
    return list(r[1][:n])


def _edge(rt, fn, g, a, b) -> None:
    try:
        res = fn(g, [a], [b], 1)
    except TypeError:  # CUDA 13 bindings: (graph, from, to, edgeData, n)
        res = fn(g, [a], [b], None, 1)
    if res[0] != rt.cudaError_t.cudaSuccess:
        raise RuntimeError(f"K31_SG_TAIL pcopy: edge edit {res[0]}")


_PCOPY_LOGGED: set = set()


def _addr(x) -> int:
    """A cuda-python handle or pointer as an int (0 for null/None)."""
    if x is None:
        return 0
    try:
        return int(x)
    except TypeError:
        return int(x.getPtr())


def _copy_ranges(rt, node):
    err, p = rt.cudaGraphMemcpyNodeGetParams(node)
    if err != rt.cudaError_t.cudaSuccess:
        return None
    ext = p.extent
    out = []
    for pp, arr in ((p.srcPtr, p.srcArray), (p.dstPtr, p.dstArray)):
        base = _addr(pp.ptr)
        if _addr(arr) or not base:
            return None  # array copies: not ours, leave the chain alone
        pitch = int(pp.pitch) or int(ext.width)
        rows = max(int(pp.ysize) or int(ext.height), 1) * max(int(ext.depth), 1)
        out.append((base, base + pitch * rows))
    return out  # [(src lo, hi), (dst lo, hi)]


def _copies_independent(rt, chain) -> bool:
    """No copy of the chain writes bytes another copy of it reads or writes."""
    rs = [_copy_ranges(rt, c) for c in chain]
    if any(r is None for r in rs):
        return False
    for i, (_, d) in enumerate(rs):
        for j, (s2, d2) in enumerate(rs):
            if i == j:
                continue
            for lo, hi in (s2, d2):
                if d[0] < hi and lo < d[1]:
                    return False
    return True


def _parallel_tail_copies(rt, graph):
    """K31_SG_TAIL pcopy: a clone of `graph` whose trailing chain of memcpy nodes
    (the FULL capture's output copies into the persistent buffers, issued one after
    another on one stream) all hang off the chain's first dependencies instead of
    each other; None when there is no such chain (>= 2 nodes). The copies write
    distinct buffers from sources the chain does not write: same bytes."""
    MEMCPY = rt.cudaGraphNodeType.cudaGraphNodeTypeMemcpy
    err, clone = rt.cudaGraphClone(graph)
    if err != rt.cudaError_t.cudaSuccess:
        return None
    ok = False
    try:
        err, _, n = rt.cudaGraphGetNodes(clone, 0)
        err, nodes, n = rt.cudaGraphGetNodes(clone, n)
        nodes = list(nodes[:n])
        chains = 0
        for sink in nodes:
            if rt.cudaGraphNodeGetType(sink)[1] != MEMCPY or _deps(rt, sink, True):
                continue
            chain = [sink]
            while True:
                d = _deps(rt, chain[0], False)
                if (
                    len(d) == 1
                    and rt.cudaGraphNodeGetType(d[0])[1] == MEMCPY
                    and len(_deps(rt, d[0], True)) == 1
                ):
                    chain.insert(0, d[0])
                else:
                    break
            if len(chain) < 2 or not _copies_independent(rt, chain):
                continue
            roots = _deps(rt, chain[0], False)
            for prev, c in zip(chain, chain[1:]):
                _edge(rt, rt.cudaGraphRemoveDependencies, clone, prev, c)
                for r0 in roots:
                    _edge(rt, rt.cudaGraphAddDependencies, clone, r0, c)
            chains += 1
            key = (n, len(chain), len(roots))
            if key not in _PCOPY_LOGGED:
                _PCOPY_LOGGED.add(key)
                logger.info(
                    "K31_SG_TAIL pcopy: graph of %d nodes: %d trailing copies now "
                    "parallel (after %d node(s))", n, len(chain), len(roots)
                )
        ok = chains > 0
        if ok:
            tail_engaged("pcopy", "%d chain(s)" % chains)
        return clone if ok else None
    finally:
        if not ok:
            rt.cudaGraphDestroy(clone)


def replay_or_splice(graph: torch.cuda.CUDAGraph) -> None:
    if splicing():
        splice(graph)
    else:
        graph.replay()


# ---------------------------------------------------------------------------
# K31_DRS_DUMP=<dir>: verify-input dump (diagnostic; rank 0; first N verify steps
# of each request). Device tensors are copied into persistent buffers (allocated
# on the first eager call) so the same copies run eagerly on the stock path and
# as captured nodes in a composite; the host reads them at the next step's start.
# ---------------------------------------------------------------------------


class _Dump:
    def __init__(self, path: str) -> None:
        self.dir = path
        self.n = int(os.environ.get("K31_DRS_DUMP_N", "6"))
        self.max_reqs = int(os.environ.get("K31_DRS_DUMP_MAXREQ", "96"))
        self.bufs: dict = {}
        self.w: dict = {}
        self.missing: set = set()
        self.pending = None
        self.count: dict = {}
        self.recs: dict = {}
        self.rank = None

    def on(self) -> bool:
        if self.rank is None:
            try:
                import torch.distributed as dist

                self.rank = dist.get_rank() if dist.is_initialized() else 0
            except Exception:  # noqa: BLE001
                self.rank = 0
        return self.rank == 0

    def put(self, name: str, t, rowhash: bool = False) -> None:
        if t is None or not self.on():
            return
        cap = torch.cuda.is_current_stream_capturing()
        if rowhash:
            t = t.contiguous()
            dt = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[
                t.element_size()
            ]
            width = t.shape[-1]
            w = self.w.get(width)
            if w is None:
                if cap:
                    self.missing.add(name)
                    return
                w = self.w[width] = torch.arange(
                    1, width + 1, dtype=torch.int64, device=t.device
                )
            v = t.view(dt).reshape(-1, width).to(torch.int64)
            h = (v * w).sum(-1)
        else:
            h = t.detach()
        b = self.bufs.get(name)
        if b is None or b.shape != h.shape or b.dtype != h.dtype:
            if cap:
                self.missing.add(name)
                return
            b = self.bufs[name] = torch.empty_like(h)
        b.copy_(h)

    def mark(self, runner, input_batch, mode: str) -> None:
        if not self.on() or input_batch.num_reqs != 1:
            return
        rid = input_batch.req_ids[0]
        c = self.count.get(rid, 0)
        if c >= self.n or (c == 0 and len(self.count) >= self.max_reqs):
            return
        self.count[rid] = c + 1
        self.pending = dict(
            rid=rid, i=c, mode=mode,
            nc=int(input_batch.num_computed_tokens_np[0]),
            missing=sorted(self.missing),
        )  # fmt: skip
        self.missing = set()

    def flush(self) -> None:
        p, self.pending = self.pending, None
        if p is None:
            return
        torch.cuda.synchronize()
        p["t"] = {k: v.cpu().clone() for k, v in self.bufs.items()}
        lst = self.recs.setdefault(p["rid"], [])
        lst.append(p)
        if len(lst) >= self.n:
            os.makedirs(self.dir, exist_ok=True)
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in p["rid"])
            torch.save(lst, os.path.join(self.dir, f"{safe}.pt"))
            del self.recs[p["rid"]]


DUMP: _Dump | None = (
    _Dump(os.environ["K31_DRS_DUMP"])
    if drs_env_on() and os.environ.get("K31_DRS_DUMP")
    else None
)


# ---------------------------------------------------------------------------
# Graph inspection: host-to-device copies, kernel scalar arguments
# ---------------------------------------------------------------------------


def _walk(rt, graph, out: list, depth: int = 0) -> None:
    err, _, n = rt.cudaGraphGetNodes(graph, 0)
    if err != rt.cudaError_t.cudaSuccess or n == 0:
        return
    err, nodes, n = rt.cudaGraphGetNodes(graph, n)
    for node in nodes[:n]:
        err, t = rt.cudaGraphNodeGetType(node)
        if t == rt.cudaGraphNodeType.cudaGraphNodeTypeGraph:
            if depth == 0:
                err, child = rt.cudaGraphChildGraphNodeGetGraph(node)
                err2, _, cn = rt.cudaGraphGetNodes(child, 0)
                out.append(("child", int(cn)))
            continue
        out.append((t, node))


def _uva_sig() -> tuple:
    """The current `.gpu` buffer of every live UvaBackedTensor. copy_to_uva
    re-points `.gpu` round-robin (per request add for the sampling states and
    request lengths, per step for the block counts): a composite bakes the buffers
    current at its capture, so it is only valid while they are current."""
    from vllm.v1.worker.gpu.buffer_utils import UVA_BACKED_LIVE

    out = []
    for r in UVA_BACKED_LIVE:
        t = r()
        if t is not None:
            out.append(t.gpu.data_ptr())
    return tuple(out)


def _uva_ranges() -> list:
    from vllm.v1.worker.gpu.buffer_utils import UVA_BACKED_LIVE

    out = []
    for r in UVA_BACKED_LIVE:
        t = r()
        if t is not None:
            g = t.gpu
            out.append((g.data_ptr(), g.data_ptr() + g.numel() * g.element_size()))
    return out


def _is_ptr(rt, v: int, cache: dict) -> bool:
    """An address CUDA knows (device, managed or registered host memory)."""
    return _ptr_type(rt, v, cache) is not None


def _ptr_type(rt, v: int, cache: dict):
    """'host' (host-mapped / UVA), 'dev', or None (not a CUDA address)."""
    if v < (1 << 32):
        return None
    if v not in cache:
        e, attr = rt.cudaPointerGetAttributes(v)
        hit = None
        if e == rt.cudaError_t.cudaSuccess and attr.type != (
            rt.cudaMemoryType.cudaMemoryTypeUnregistered
        ):
            hit = "host" if attr.type == rt.cudaMemoryType.cudaMemoryTypeHost else "dev"
        cache[v] = hit
    return cache[v]


def inspect_graph(graph: torch.cuda.CUDAGraph) -> dict:
    """Top-level nodes of a composed capture (child graphs are the already-served
    FULL graphs and are not descended into): host-to-device copies, and per kernel
    node (function, grid, block, smem, non-pointer argument bytes)."""
    rt = _rt()
    from cuda.bindings import driver as drv

    g = rt.cudaGraph_t(init_value=graph.raw_cuda_graph())
    nodes: list = []
    _walk(rt, g, nodes)
    h2d = []
    uva: list = []
    kernels = []
    kinds: dict = {}
    ptr_cache: dict = {}
    for item in nodes:
        if item[0] == "child":
            kinds["child"] = kinds.get("child", 0) + 1
            kernels.append(("child", item[1]))
            continue
        t, node = item
        kinds[str(t).split(".")[-1]] = kinds.get(str(t).split(".")[-1], 0) + 1
        if t == rt.cudaGraphNodeType.cudaGraphNodeTypeMemcpy:
            err, p = rt.cudaGraphMemcpyNodeGetParams(node)
            src = int(p.srcPtr.ptr) if p.srcPtr is not None else 0
            host = p.kind == rt.cudaMemcpyKind.cudaMemcpyHostToDevice
            if not host and src:
                e, attr = rt.cudaPointerGetAttributes(src)
                if e == rt.cudaError_t.cudaSuccess:
                    host = attr.type in (
                        rt.cudaMemoryType.cudaMemoryTypeHost,
                        rt.cudaMemoryType.cudaMemoryTypeUnregistered,
                    )
            if host:
                h2d.append((hex(src), int(p.extent.width)))
            kernels.append(("memcpy", int(p.extent.width), int(p.extent.height)))
        elif t == rt.cudaGraphNodeType.cudaGraphNodeTypeMemset:
            err, p = rt.cudaGraphMemsetNodeGetParams(node)
            kernels.append(("memset", int(p.value), int(p.width), int(p.height)))
        elif t == rt.cudaGraphNodeType.cudaGraphNodeTypeKernel:
            dn = drv.CUgraphNode(init_value=int(node))
            err, p = drv.cuGraphKernelNodeGetParams(dn)
            if err != drv.CUresult.CUDA_SUCCESS:
                kernels.append(("kernel?", str(err)))
                continue
            func = p.func
            pend = []
            scal = []
            base = int(p.kernelParams) if p.kernelParams else 0
            i = 0
            import ctypes

            while base and i < 256:
                e, off, size = drv.cuFuncGetParamInfo(func, i)
                if e != drv.CUresult.CUDA_SUCCESS:
                    break
                ptr = ctypes.cast(base + 8 * i, ctypes.POINTER(ctypes.c_void_p))[0]
                raw = ctypes.string_at(ptr, size) if ptr else b""
                words = []
                for o in range(0, len(raw) - len(raw) % 8, 8):
                    v = int.from_bytes(raw[o : o + 8], "little")
                    pt = _ptr_type(rt, v, ptr_cache)
                    if pt == "host":
                        # The kernel name is attached below, while the node params
                        # `p` are alive: `func` is a view into them, and a later
                        # cuFuncGetName on it read freed memory (segfaults seen in
                        # sgt_ab1 TP26 and rk6_ab1).
                        uva.append([v, None])
                        pend.append(len(uva) - 1)
                        # Host-mapped addresses stay visible to VERIFY: a buffer
                        # that rotates between captures shows as a difference.
                        words.append("U" + hex(v))
                    elif pt is not None:
                        words.append("P")
                    elif (v >> 32) >= 0xF000 or ((v >> 32) == 0 and v >= 0x80000000):
                        # A 64-bit address-like word CUDA does not know: host
                        # pointers / stack bytes in unused struct slots (seen:
                        # cat metadata, reduce config, index offset calculators).
                        words.append("A")
                    else:
                        words.append(raw[o : o + 8].hex())
                if size == 1:
                    words = ["E"]  # empty-struct parameter: one byte of padding
                if len(raw) % 8:
                    words.append(raw[len(raw) - len(raw) % 8 :].hex())
                scal.append(".".join(words))
                i += 1
            name = ""
            try:
                e, nm = drv.cuFuncGetName(func)
                name = nm.decode() if isinstance(nm, bytes) else str(nm)
            except Exception:  # noqa: BLE001
                name = str(int(func))
            for j in pend:
                uva[j][1] = name
            kernels.append(
                (
                    "kernel",
                    name,
                    (p.gridDimX, p.gridDimY, p.gridDimZ),
                    (p.blockDimX, p.blockDimY, p.blockDimZ),
                    p.sharedMemBytes,
                    tuple(scal),
                )
            )
        else:
            kernels.append((str(t).split(".")[-1],))
    # Host-mapped addresses read by kernels that are not the current buffer of a
    # UvaBackedTensor (whose identity is in the key): host data that the captured
    # python wrote once and that no replay refreshes.
    ranges = _uva_ranges()
    stray = {}
    for v, nm in uva:
        if not any(a <= v < b for a, b in ranges):
            stray.setdefault(hex(v), set()).add((nm or "?")[:80])
    stray_l = sorted(f"{k} by {sorted(v)}" for k, v in stray.items())
    return dict(h2d=h2d, kernels=kernels, kinds=kinds, uva=len(uva), uva_stray=stray_l)


def diff_inspections(a: dict, b: dict) -> list:
    """Kernel-level differences between two captures of one key."""
    ka, kb = a["kernels"], b["kernels"]
    if len(ka) != len(kb):
        return [("node count", len(ka), len(kb))]
    # Node order from cudaGraphGetNodes is creation order: same python, same order.
    out = []
    for i, (x, y) in enumerate(zip(ka, kb)):
        if x == y:
            continue
        if x[0] == "kernel" and y[0] == "kernel" and x[:5] == y[:5]:
            # Same kernel and launch shape: name the differing argument words.
            words = []
            for j, (u, v) in enumerate(zip(x[5], y[5])):
                if u != v:
                    uu, vv = u.split("."), v.split(".")
                    words += [
                        (j, w, len(u) // 2 if "." not in u else len(uu), p, q)
                        for w, (p, q) in enumerate(zip(uu, vv))
                        if p != q
                    ]
            out.append((i, x[1][:60], words))
        else:
            out.append((i, x[:2], y[:2]))
    return out


def _all_ranks_ok(ok: bool) -> bool:
    """MIN of `ok` over every rank of the world group (CPU group; once per
    capture attempt). Without torch.distributed (single process) -> ok."""
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_world_size() == 1:
        return ok
    from vllm.distributed.parallel_state import get_world_group

    t = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=get_world_group().cpu_group)
    return bool(t.item())


# ---------------------------------------------------------------------------
# The runner side
# ---------------------------------------------------------------------------


class _Entry:
    __slots__ = (
        "req", "graph", "tensors", "sampler_output", "num_sampled", "num_drafted",
        "num_verified", "draft_tokens", "num_spec", "steps", "t_capture",
        "inspect", "verified", "snap",
    )  # fmt: skip


class DrsStep:
    @classmethod
    def create(cls, runner) -> DrsStep | None:
        global _FORCED_OFF
        if not drs_env_on():
            return None
        # Every DRS step is ineligible under DP > 1 or PP > 1 (see _eligible), but the
        # keep_graph captures (lazy instantiate on first replay: a lockstep stall under
        # DEP) and run_drs_warmup (hand-built request through non-last PP stages) would
        # still engage. Called from the runner's __init__, before model load and capture.
        pc = runner.parallel_config
        if pc.data_parallel_size > 1 or pc.pipeline_parallel_size > 1:
            _FORCED_OFF = True
            logger.info(
                "K31_DRS off: not supported with DP=%d PP=%d (needs DP=1, PP=1)",
                pc.data_parallel_size,
                pc.pipeline_parallel_size,
            )
            return None
        return cls()

    def __init__(self) -> None:
        self.switch = os.environ.get("K31_DRS_SWITCH") or None
        self.mode = "on"
        self._switch_t = 0.0
        self._switch_mtime = None
        self.warm = int(os.environ.get("K31_DRS_WARM", "4"))
        self.max_entries = max(1, int(os.environ.get("K31_DRS_MAX", "32")))
        self.verify_after = int(os.environ.get("K31_DRS_VERIFY", "0"))
        self.log_every = max(1, int(os.environ.get("K31_DRS_LOG", "2000")))
        # Sample logprobs (constant dims per request) inside the composite: the
        # in-server logprob comparison of the exactness gate uses it.
        self.allow_logprobs = os.environ.get("K31_DRS_LOGPROBS", "0") == "1"
        # Composites are shared across requests (keyed by request slot, batch
        # descriptor and the slot's sampling signature); K31_DRS_PER_REQUEST=1
        # keys them by request instead (a capture per request).
        self.per_request = os.environ.get("K31_DRS_PER_REQUEST", "0") == "1"
        self.xverify_left = int(os.environ.get("K31_DRS_XVERIFY", "0"))
        self.xverify = self.xverify_left > 0
        self.near_graphs = os.environ.get("K31_DRS_NEAR", "1") == "1"
        self.cache: dict = {}
        self.req_mode: dict = {}
        self.skip = int(os.environ.get("K31_DRS_SKIP", "0"))
        self.failed: set = set()
        self.disabled_reason: str | None = None
        self.pool = None
        self.seen_stock = 0
        self.stats = dict(
            replay=0, capture=0, near=0, ineligible=0, switch_off=0,
            capture_fail=0, refused_h2d=0, verify_ok=0, verify_bad=0, evict=0,
        )  # fmt: skip
        self.host_us = 0.0
        self.host_n = 0
        self.capture_ms: list = []
        self.near_block = None
        self.near_margin = None
        self._pending_verify: dict = {}
        self._last_log = 0
        logger.info(
            "K31_DRS: device-resident decode step on (switch %s, warm %d, max %d, "
            "verify %d)",
            self.switch,
            self.warm,
            self.max_entries,
            self.verify_after,
        )

    # -- mode -----------------------------------------------------------------
    def current_mode(self) -> str:
        if self.switch is None:
            return self.mode
        now = time.monotonic()
        if now - self._switch_t > 0.2:
            self._switch_t = now
            try:
                st = os.stat(self.switch)
                if st.st_mtime_ns != self._switch_mtime:
                    self._switch_mtime = st.st_mtime_ns
                    with open(self.switch) as f:
                        word = f.read().strip()
                    if word == "reset":  # re-arm after a refusal / failure
                        self.disabled_reason = None
                        self.failed.clear()
                        word = "on"
                    if word.startswith("on:"):  # on:K = first K DRS-eligible steps of a request stock
                        self.skip = int(word[3:])
                        word = "on"
                    elif word == "on":
                        self.skip = int(os.environ.get("K31_DRS_SKIP", "0"))
                    if word in ("on", "off") and word != self.mode:
                        logger.info("K31_DRS mode: %s -> %s %s", self.mode, word,
                                    self.stats)
                        self.mode = word
            except OSError:
                pass
        return self.mode

    # -- eligibility ------------------------------------------------------------
    def _near_params(self, runner):
        if self.near_block is not None:
            return self.near_block, self.near_margin
        lay = runner._np1.layout if runner._np1 is not None else None
        block, margin = 0, 0
        if lay is not None and getattr(lay, "kda", None):
            b = lay.kda[0][0]
            if b.vllm_config.cache_config.enable_prefix_caching:
                block = int(b.kv_cache_spec.block_size)
                margin = 2 * (int(b.num_spec) + 1)
        self.near_block, self.near_margin = block, margin
        return block, margin

    def _near(self, runner, brs) -> bool:
        """The deferred RecoverSSM's host test (recoverssm.state._build_deferred):
        a row whose window, up to the next step's, may reach a mamba block
        boundary commits eagerly (other kernels): that step takes the stock path."""
        block, margin = self._near_params(runner)
        if block <= 0:
            return False
        nc = runner.req_states.num_computed_tokens_np[brs.idx_mapping_np]
        end = nc.astype(np.int64) + brs.num_scheduled_tokens.astype(np.int64)
        low = end - brs.num_scheduled_tokens.astype(np.int64) - margin
        high = end + margin
        near = (low < 0) | (np.maximum(low, 0) // block != high // block)
        return tuple(int(x) for x in near) if near.any() else ()

    def _sampling_sig(self, runner, idx_np) -> tuple:
        """Every per-slot host value the sampler / rejection sampler branch on
        (the values are read on device; equal values -> equal launches)."""
        s = runner.sampler
        st = s.sampling_states
        sig = []
        for i in idx_np:
            i = int(i)
            sig.append((
                float(st.temperature.np[i]), int(st.top_k.np[i]),
                float(st.top_p.np[i]), float(st.min_p.np[i]),
                bool(st.seeds_set[i]), int(st.num_logprobs[i]),
                bool(s.needs_logits_processing[i]), bool(s.may_mask_logits[i]),
                int(s.logprob_token_ids_state.max_num_token_ids(np.array([i]))),
                tuple(
                    int(p.num_bad_words.np[i])
                    for p in s.logits_processors
                    if type(p).__name__ == "BadWordsState"
                ),
            ))  # fmt: skip
        return tuple(sig)

    def _sampler_ok(self, runner, idx_np) -> bool:
        s = runner.sampler
        if s is None or runner.rejection_sampler is None:
            return False
        if s.get_logprobs_dims(idx_np) is not None and not self.allow_logprobs:
            return False
        if getattr(s, "trace_replay_state", None) is not None:
            return False
        if getattr(s, "return_sampling_mask", False):
            return False
        for p in s.logits_processors:
            name = type(p).__name__
            if name == "BadWordsState":
                continue  # constant per request (the key holds the request)
            if name == "LogitBiasState":
                flag = p.use_logit_bias  # min_tokens etc. change per step
            elif name == "PenaltiesState":
                flag = p.use_penalty
            else:
                return False  # unknown processor: its per-step decisions are unknown
            if bool(np.any(flag[idx_np])):
                return False
        tb = getattr(s, "thinking_budget_state", None)
        if tb is not None and getattr(tb, "enabled", False):
            if bool(np.any(tb.use_thinking_budget[idx_np])):
                return False
        pl = runner.prompt_logprobs_worker
        if pl is not None and bool(np.any(pl.uses_prompt_logprobs[idx_np])):
            return False
        return True

    def defer(self, runner, so, brs, bd, dp_sync_state, args) -> bool:
        """execute_model, after the dispatch: whether this step goes the DRS way
        (its GPU work then runs in sample_tokens)."""
        # The mode is frozen per request at its first step: every TP rank must take
        # the same path on every step (the captured HeadGather uses its own
        # mailbox), and the switch file is read by each rank on its own clock.
        rid = so.num_scheduled_tokens and next(iter(so.num_scheduled_tokens))
        runner._sg_flags = sg_flags_for(rid)
        rm = self.req_mode.get(rid)
        if rm is None:
            mode = self.current_mode()
            if len(self.req_mode) > 4096:
                self.req_mode.clear()
            rm = self.req_mode[rid] = [mode, self.skip, 0]
        if rm[0] != "on":
            self.stats["switch_off"] += 1
            return False
        rm[2] += 1
        if rm[2] <= rm[1]:
            self.stats["skip"] = self.stats.get("skip", 0) + 1
            return False
        if self.disabled_reason is not None:
            return False
        np1 = runner._np1
        if (
            np1 is None
            or np1.current_mode() != "on"
            or np1.layout is None
            or brs is None
            or dp_sync_state is not None
            or runner.dp_size != 1
            or runner.pcp_manager is not None
            or runner.use_pp
            or not runner.is_last_pp_rank
            or runner.speculator is None
            or not hasattr(runner.speculator, "early_ctx_join")
            or runner.batch_sharder is not None
            or runner.aux_output_connector is not None
            or runner.masked_token_ids is not None
            or runner.uses_inputs_embeds
            or so.has_structured_output_requests
            or so.has_sync_kv_loads
            or so.has_pending_kv_transfers
            or so.skip_drafts
            or so.num_spec_tokens_to_schedule != runner.num_speculative_steps
            or so.scheduled_encoder_inputs
        ):
            self.stats["ineligible"] += 1
            # Reason split (gate 4 of the landing proposal: post-warmup fallbacks).
            if so.has_sync_kv_loads or so.has_pending_kv_transfers:
                r = "inel_kv"
            elif so.num_spec_tokens_to_schedule != runner.num_speculative_steps or so.skip_drafts:
                r = "inel_spec"
            else:
                r = "inel_base"
            self.stats[r] = self.stats.get(r, 0) + 1
            return False
        nreq = len(brs.req_ids)
        if not np1._eligible(runner, so, brs, bd, nreq, runner.decode_query_len):
            self.stats["ineligible"] += 1
            r = "inel_prefill" if brs.has_prefill else "inel_np1"
            self.stats[r] = self.stats.get(r, 0) + 1
            return False
        if nreq > np1.layout.maxr:
            self.stats["ineligible"] += 1
            self.stats["inel_maxr"] = self.stats.get("inel_maxr", 0) + 1
            return False
        if not self._sampler_ok(runner, brs.idx_mapping_np):
            self.stats["ineligible"] += 1
            self.stats["inel_sampler"] = self.stats.get("inel_sampler", 0) + 1
            return False
        near = self._near(runner, brs)
        if near:
            # A boundary step: the deferred RecoverSSM commits eagerly (other
            # kernels, the eager-row mask from device fills under capture): its
            # own composite, keyed by the near pattern.
            self.stats["near"] += 1
            if not self.near_graphs:
                return False
        bt = runner.block_tables
        num_rows = max(nreq, bt._num_dirty_rows)
        idx_t = tuple(int(x) for x in brs.idx_mapping_np)
        key = (
            tuple(brs.req_ids) if self.per_request else (),
            idx_t,
            num_rows,
            bd,
            self._sampling_sig(runner, brs.idx_mapping_np),
            near,
            _uva_sig(),
            # K31_SNAP: ring / side counts are captured branches; pctx is not (it
            # acts on prefill steps only), so it never splits the composite key.
            runner._sg_flags - {"pctx"},
        )
        entry = self.cache.get(key)
        capture = False
        if entry is None:
            if key in self.failed:
                return False
            self.seen_stock += 1
            # Let this request's first eligible steps (and the process's) run the
            # stock path: lazy initialisation, compiles, first-launch hooks.
            seen = self._pending_verify.setdefault(("seen", key), 0)
            self._pending_verify[("seen", key)] = seen + 1
            if self.seen_stock <= self.warm or (self.per_request and seen < 1):
                return False
            capture = True
        elif self.xverify and getattr(entry, "req", None) != rid and (
            self.xverify_left > 0
        ):
            # First reuse by another request: re-capture and compare (per-request
            # host values baked into launches would differ).
            self.xverify_left -= 1
            capture = True
        elif self.verify_after and not getattr(entry, "verified", False):
            if entry.steps >= self.verify_after:
                capture = True  # re-capture into a scratch graph and compare
        if k31_ab.ENABLED and k31_ab.VARIANTS:
            # A cached composite would freeze one arm for subsequent steps.
            # Decline it for the entire variant run, including its A controls.
            self.disabled_reason = "K31_AB variants require per-step graph selection"
            logger.warning("K31_DRS off for this runner: %s", self.disabled_reason)
            return False
        runner._drs_pending = dict(
            so=so, brs=brs, bd=bd, key=key, capture=capture, entry=entry, rid=rid,
            nreq=nreq, args=args, t0=time.perf_counter(),
        )  # fmt: skip
        return True

    # -- the step ----------------------------------------------------------------
    def _gpu_step(self, runner, p) -> _Entry:
        """The stock GPU work of execute_model (from the K31_NP1 launch) and
        sample_tokens (to the draft scatter), in stock order, under the capture."""
        args = p["args"]
        runner._execute_model_tail(*args)
        st = runner.execute_model_state
        runner.execute_model_state = None
        assert st is not None
        input_batch = st.input_batch
        hidden_states = st.hidden_states
        aux_hidden_states = st.aux_hidden_states
        num_spec = st.num_spec_tokens_to_schedule
        if (
            getattr(runner.speculator, "_early_ctx_mode", 0)
            and runner._early_ctx_target_full
            and num_spec > 0
            and input_batch.num_draft_tokens > 0
            and aux_hidden_states
        ):
            runner._early_ctx_install_hook()
            runner._early_ctx_pending = (input_batch, aux_hidden_states)
            if tail_flag("ectx"):
                # K31_SG_TAIL ectx: fork it here, at the target's end (it reads only
                # the target's outputs and inputs), not after the lm_head.
                runner._early_ctx_fire()
                tail_engaged("ectx", "fork at target end")
        side_dv = None
        snap = "snap" in runner._sg_flags
        if snap or "sidedv" in runner._sg_flags:
            # K31_SNAP side counts: the per-request drafted/verified counts (7 small
            # torch ops that read only the previous drafts and cu_num_logits) on a side
            # branch beside the sampler; joined before the draft scatter below. Same
            # ops on the same inputs: bitwise.
            cur = torch.cuda.current_stream()
            if getattr(self, "_sg_side", None) is None:
                self._sg_side = torch.cuda.Stream()
            side_dv = self._sg_side
            side_dv.wait_stream(cur)
            with torch.cuda.stream(side_dv):
                num_drafted, num_verified = runner._get_num_drafted_and_verified(
                    input_batch
                )
        sampler_output, num_sampled, num_rejected = runner.sample(
            hidden_states, input_batch, None
        )
        if runner._early_ctx_pending is not None:
            runner._early_ctx_fire()
        if side_dv is None:
            num_drafted, num_verified = runner._get_num_drafted_and_verified(
                input_batch
            )
        snap_state = None
        if snap and (
            sampler_output.logprobs_tensors is not None
            or sampler_output.num_nans is not None
            or sampler_output.sampling_mask_tensors is not None
        ):
            # The output copy would also read static tensors outside the ring: keep
            # the stock boundary wait for this composite (exactness by construction).
            snap = False
        if snap:
            # K31_SNAP ring: the step's outputs (tokens, counts) go to a 2-slot ring on
            # the side branch (slot = replay count % 2, a device counter made before the
            # capture, advanced once per replay in step with entry.steps); the host
            # copies the slot it knows, so the next step waits only for the copy that
            # last read the slot it writes (two steps back) and not for this step's.
            ctr = self._sg_ctr_next
            side_dv.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side_dv):
                slot = ctr.remainder(2)
                fields = dict(
                    tok=sampler_output.sampled_token_ids,
                    ns=num_sampled,
                    nd=num_drafted,
                    nv=num_verified,
                )
                rings = {}
                for name, t in fields.items():
                    if t is None:
                        rings[name] = None
                        continue
                    r = torch.empty((2,) + tuple(t.shape), dtype=t.dtype, device=t.device)
                    r.index_copy_(0, slot, t.unsqueeze(0))
                    rings[name] = r
                ctr.add_(1)
            snap_state = dict(rings=rings, ctr=ctr, ev={})
        mm_inputs = None
        if (
            runner.speculator.supports_mm_inputs
            and runner.model_state.supports_mm_inputs
        ):
            # Stock order: before postprocess updates num_computed_prefill_tokens.
            mm_inputs = runner.model_state.gather_mm_embeddings(
                input_batch, draft_lookahead=1
            )
        runner.postprocess_sampled(
            input_batch.idx_mapping,
            sampler_output.sampled_token_ids,
            num_sampled,
            num_rejected,
            input_batch.query_start_loc,
        )
        from vllm.v1.worker.gpu.spec_decode.utils import get_drafter_hidden_states

        spec = runner.speculator
        from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

        if isinstance(spec, DraftModelSpeculator):
            # Stock order: acceptance estimator + sharded draft-logits row assignment.
            spec.prepare_propose(input_batch, num_sampled, num_rejected, runner.sampler)
        spec_hidden_states = get_drafter_hidden_states(runner.model, hidden_states)
        with runner.draft_context():
            draft_tokens = spec.propose(
                input_batch,
                st.attn_metadata,
                st.slot_mappings_by_layer,
                spec_hidden_states,
                aux_hidden_states,
                num_sampled,
                num_rejected,
                runner.req_states.last_sampled_tokens,
                runner.req_states.next_prefill_tokens,
                runner.sampler.sampling_states.draft_temperature.gpu,
                runner.sampler.sampling_states.seeds.gpu,
                num_speculative_tokens=num_spec,
                dp_sync_state=st.dp_sync_state,
                mm_inputs=mm_inputs,
            )
        early_ctx_join = getattr(spec, "early_ctx_join", None)
        if early_ctx_join is not None:
            early_ctx_join()
        if num_spec < runner.num_speculative_steps:
            draft_tokens[:, num_spec:] = -1
        if side_dv is not None:
            torch.cuda.current_stream().wait_stream(side_dv)
        runner.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
        for js in getattr(_TLS, "joins", None) or ():
            torch.cuda.current_stream().wait_stream(js)  # K31_SG_TAIL side branches
        # The side-stream post-sample update joins inside the capture (the stock
        # path joins it at the next step's start).
        join = getattr(runner.model_state, "join_post_sample", None)
        if join is not None:
            join()
        e = _Entry()
        e.tensors = runner._np1_last_tensors
        e.sampler_output = sampler_output
        e.num_sampled = num_sampled
        e.num_drafted = num_drafted
        e.num_verified = num_verified
        e.draft_tokens = draft_tokens
        e.num_spec = num_spec
        e.snap = snap_state
        e.steps = 0
        e.verified = False
        e.inspect = None
        return e

    def _capture(self, runner, p) -> _Entry | None:
        rt = _rt()  # noqa: F841  (fail early if cuda.bindings is missing)
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        # Capture on a side stream (the runner's main stream may be the legacy
        # default stream, which cannot capture); replays run on the main stream.
        if getattr(self, "cap_stream", None) is None:
            self.cap_stream = torch.cuda.Stream()
        main = self.cap_stream
        # K31_SNAP: the ring-slot counter lives outside the graph pool (a captured
        # zeros() would reset it on every replay).
        self._sg_ctr_next = torch.zeros(1, dtype=torch.long, device=runner.device)
        t = time.perf_counter()
        g = torch.cuda.CUDAGraph(keep_graph=True)
        _TLS.splice = True
        _TLS.spliced = 0
        _TLS.flags = runner._sg_flags
        _TLS.joins = []
        _TLS.keep = []
        runner._drs_capturing = True
        try:
            with torch.cuda.graph(
                g, pool=self.pool, stream=main, capture_error_mode="thread_local"
            ):
                entry = self._gpu_step(runner, p)
        finally:
            _TLS.splice = False
            _TLS.flags = ()
            _TLS.joins = None
            _TLS.keep = None
            runner._drs_capturing = False
        spliced = getattr(_TLS, "spliced", 0)
        try:
            info = inspect_graph(g)
        except Exception as exc:  # noqa: BLE001
            # The host-to-device gate could not run: do not trust the capture.
            info = dict(h2d=[("inspect failed", repr(exc))], kernels=[], kinds={})
        g.instantiate()
        entry.graph = g
        entry.req = p.get("rid")
        entry.inspect = info
        entry.t_capture = (time.perf_counter() - t) * 1e3
        self.capture_ms.append(entry.t_capture)
        logger.info(
            "K31_DRS capture %s: %.1f ms, %d graphs spliced, nodes %s, h2d %s, "
            "host-mapped reads %s (stray %s)",
            p["key"][1:5],
            entry.t_capture,
            spliced,
            info["kinds"],
            info["h2d"][:4],
            info.get("uva"),
            info.get("uva_stray", [])[:4],
        )
        return entry

    def run(self, runner, grammar_output) -> Any:
        p = runner._drs_pending
        runner._drs_pending = None
        key = p["key"]
        so, brs, bd = p["so"], p["brs"], p["bd"]
        entry = p["entry"]
        main = runner.main_stream
        # The previous step's output copy reads the static outputs: order this
        # step's writes after it.
        # (K31_SNAP entries wait below, only for the copy that last read their slot.)
        if "snap" not in runner._sg_flags:
            main.wait_stream(runner.output_copy_stream)
        np1 = runner._np1
        if p["capture"]:
            fresh, err = None, None
            try:
                fresh = self._capture(runner, p)
                if fresh.inspect["h2d"]:
                    # Host data copied in by the captured python would replay stale.
                    self.stats["refused_h2d"] += 1
                    err = f"host-to-device copies {fresh.inspect['h2d']}"
                elif fresh.inspect.get("uva_stray"):
                    # Host-mapped memory outside the keyed UvaBackedTensors: fine if
                    # the buffer is stable and written in place (UVA StagedWrite
                    # tensors, step-log rings); VERIFY shows one that rotates.
                    # K31_DRS_UVA_STRICT=1 refuses instead.
                    self.stats["uva_stray"] = self.stats.get("uva_stray", 0) + 1
                    logger.warning(
                        "K31_DRS capture reads host-mapped memory outside the keyed "
                        "UVA tensors: %s", fresh.inspect["uva_stray"][:6]
                    )
                    if os.environ.get("K31_DRS_UVA_STRICT", "0") == "1":
                        err = f"stray host-mapped memory {fresh.inspect['uva_stray'][:4]}"
            except Exception as exc:  # noqa: BLE001
                self.stats["capture_fail"] += 1
                err = f"capture failed: {exc!r}"
                logger.exception("K31_DRS: capture failed on this rank")
            # Every rank must take the same path on every step (the captured
            # HeadGather uses its own mailbox; the stock one alternates 0/1): agree
            # on the outcome across all ranks. Any rank failing or refusing -> every
            # rank runs this step stock and DRS goes off everywhere.
            agreed = _all_ranks_ok(err is None)
            if not agreed and _SG_FILE is not None and runner._sg_flags != _SNAP_DEFAULT:
                # K31_SNAP_SWITCH diagnostic arm: drop only this key (stock for it).
                self.failed.add(key)
                self.cache.pop(key, None)
                logger.warning("K31_SNAP arm composite refused (%s): key stock", err)
                return self._recover(runner, p, grammar_output)
            if not agreed:
                self.failed.add(key)
                self.disabled_reason = err or "capture failed or refused on another rank"
                self.cache.pop(key, None)
                logger.warning(
                    "K31_DRS off on every rank (%s); this step stock", self.disabled_reason
                )
                return self._recover(runner, p, grammar_output)
            if entry is None:
                entry = fresh
                if len(self.cache) >= self.max_entries:
                    old = next(iter(self.cache))
                    del self.cache[old]
                    self.stats["evict"] += 1
                self.cache[key] = entry
                self.stats["capture"] += 1
            else:
                # Verification capture: same key N steps later.
                d = diff_inspections(entry.inspect, fresh.inspect)
                entry.verified = True
                if d:
                    self.stats["verify_bad"] += 1
                    logger.warning(
                        "K31_DRS verify: %d kernel differences between captures, "
                        "first %s",
                        len(d),
                        d[:3],
                    )
                    if os.environ.get("K31_DRS_VERIFY_STRICT", "0") == "1":
                        self.disabled_reason = "verify differences"
                    for item in d[:12]:
                        logger.warning("K31_DRS verify diff: %s", item)
                else:
                    self.stats["verify_ok"] += 1
                    logger.info(
                        "K31_DRS verify: captures %d steps apart identical "
                        "(%d nodes)",
                        entry.steps,
                        len(entry.inspect["kernels"]),
                    )
                entry = fresh  # run this step with the fresh capture
                self.cache[key] = fresh
                fresh.verified = True
        else:
            # The stock path's host side effects of the K31_NP1 launch.
            runner.block_tables._num_dirty_rows = p["nreq"]
            np1.stats["fast"] += 1
        input_batch = np1._input_batch(runner, so, brs, bd, entry.tensors)
        kv = runner.kv_connector
        kv.pre_forward(so, input_batch, attn_metadata=None)
        sn = getattr(entry, "snap", None)
        if sn is not None:
            ev = sn["ev"].get(entry.steps % 2)
            if ev is not None:  # the copy that last read the slot this replay writes
                main.wait_event(ev)
        elif "snap" in runner._sg_flags:
            main.wait_stream(runner.output_copy_stream)  # composite without a ring
        entry.graph.replay()
        entry.steps += 1  # right after the replay: the device ring counter advanced with it (review note 1)
        if k31_ab.ENABLED:
            # Even a different batch breaks the previous target period.
            k31_ab.skip_composite()
        kv.finish_forward()
        out = self._host_tail(runner, so, input_batch, entry)
        if DUMP is not None:
            DUMP.mark(runner, input_batch, "drs-cap" if p["capture"] else "drs")
        self.stats["replay"] += 0 if p["capture"] else 1
        self.host_us += (time.perf_counter() - p["t0"]) * 1e6
        self.host_n += 1
        n = self.stats["replay"] + self.stats["capture"]
        if n - self._last_log >= self.log_every or n in (1, 10, 100):
            self._last_log = n
            logger.info(
                "K31_DRS stats %s host(defer->return) %.1f us/step, captures ms %s",
                self.stats,
                self.host_us / max(self.host_n, 1),
                [round(x, 1) for x in self.capture_ms[-4:]],
            )
            self.host_us, self.host_n = 0.0, 0
        return out

    def _recover(self, runner, p, grammar_output):
        """After a failed capture (no GPU work ran): reset the step's host flags
        the captured python may have left set and run the step the stock way."""
        runner._early_ctx_pending = None
        spec = runner.speculator
        if hasattr(spec, "_early_ctx_launched"):
            spec._early_ctx_launched = False
        ms = runner.model_state
        if hasattr(ms, "_post_sample_done"):
            ms._post_sample_done = None
        runner.execute_model_state = None
        torch.cuda.synchronize()
        runner._execute_model_tail(*p["args"])
        return type(runner).sample_tokens(runner, grammar_output)

    def _host_tail(self, runner, so, input_batch, entry):
        from vllm.v1.outputs import ModelRunnerOutput
        from vllm.v1.worker.gpu.async_utils import AsyncOutput
        from vllm.v1.worker.gpu.sample.output import SamplerOutput

        model_runner_output = ModelRunnerOutput(
            req_ids=input_batch.req_ids,
            sampled_token_ids=None,  # type: ignore
            prompt_logprobs_dict={},
            prompt_token_id_logprobs_dict={},
            cudagraph_stats=None,
        )
        so_out, n_s, n_d, n_v = (
            entry.sampler_output, entry.num_sampled, entry.num_drafted, entry.num_verified
        )
        sn = getattr(entry, "snap", None)
        if sn is not None:
            # entry.steps was bumped after this replay: its slot is (steps - 1) % 2.
            slot = (entry.steps - 1) % 2
            rg = sn["rings"]
            so_out = SamplerOutput(
                sampled_token_ids=rg["tok"][slot],
                logprobs_tensors=so_out.logprobs_tensors,
                num_nans=so_out.num_nans,
                num_sampled=rg["ns"][slot],
                num_rejected=so_out.num_rejected,
                sampling_mask_tensors=so_out.sampling_mask_tensors,
            )
            n_s = rg["ns"][slot]
            n_d = None if rg["nd"] is None else rg["nd"][slot]
            n_v = None if rg["nv"] is None else rg["nv"][slot]
        async_output = AsyncOutput(
            model_runner_output=model_runner_output,
            sampler_output=so_out,
            num_sampled_tokens=n_s,
            main_stream=runner.main_stream,
            copy_stream=runner.output_copy_stream,
            check_ep_fault=runner.check_ep_fault,
            pending_aux_output=None,
            num_drafted_tokens_per_req=n_d,
            num_verified_tokens_per_req=n_v,
            take_kv_transfer_results=runner.kv_connector.transfer_results_taker(),
        )
        if sn is not None:
            sn["ev"][slot] = async_output.copy_event
        model_runner_output.kv_connector_output = runner.kv_connector.post_forward(
            so.finished_req_ids, defer_finalize=True
        )
        runner.draft_tokens_handler.set_draft_tokens(
            input_batch, entry.draft_tokens[:, : entry.num_spec]
        )
        runner.kv_connector.finalize_step()
        model_runner_output.ec_connector_output = None
        # The output copy follows the replay, drafter included: no extra wait.
        return runner.kv_connector.add_kv_checksums(async_output)


# ---------------------------------------------------------------------------
# Warmup capture: composites exist before the first request
# ---------------------------------------------------------------------------


def run_drs_warmup(worker) -> None:
    """After CUDA graph capture: one hand-built request with the served default
    sampling (generation config + overrides) runs a prefill and enough uniform
    speculative decode steps through the real execute_model / sample_tokens path
    for DRS to capture its composite (request slot 0, the served sampling
    signature) and replay it once. Every rank runs it in lockstep at startup.
    K31_DRS_WARMUP=0 skips it (the first served request then captures)."""
    runner = worker.model_runner
    drs = getattr(runner, "_drs", None)
    if drs is None or os.environ.get("K31_DRS_WARMUP", "1") == "0":
        return
    if runner.speculator is None or runner.num_speculative_steps <= 0:
        return
    from vllm import SamplingParams
    from vllm.v1.worker.gpu.warmup import run_captured_decode_steps

    t0 = time.perf_counter()
    q = runner.decode_query_len
    k = runner.num_speculative_steps
    # Away from the deferred-RecoverSSM block boundary (its margin is 2(k+1); near
    # steps get their own composites, captured lazily). Not _near_params here:
    # it caches, and the K31_NP1 layout may not exist yet.
    prompt_len = max(8 * q, 4 * (k + 1))
    n_dec = drs.warm + 3
    diff = runner.model_config.get_diff_sampling_param()
    sp = SamplingParams.from_optional(**{
        k_: v for k_, v in diff.items()
        if k_ in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty",
                  "presence_penalty", "frequency_penalty")
    })  # fmt: skip
    sp.max_tokens = prompt_len + n_dec * q + 8
    old = (drs.switch, drs.mode)
    drs.switch, drs.mode = None, "on"  # the warmup runs DRS whatever the switch says
    stats0 = dict(drs.stats)
    runner.kv_connector.set_disabled(True)
    try:
        # Two requests: every request add re-points the sampling-state UVA
        # buffers (2-deep round-robin), and the block counts flip every step, so
        # two requests of n_dec steps capture all four buffer combinations.
        for rep in range(int(os.environ.get("K31_DRS_WARMUP_REQS", "2"))):
            rid = f"_drs_warmup_{rep}_"
            drs.req_mode.pop(rid, None)
            run_captured_decode_steps(worker, rid, sp, prompt_len, n_dec)
            drs.req_mode.pop(rid, None)
        runner.speculator.reset_state()
    finally:
        runner.kv_connector.set_disabled(False)
        drs.switch, drs.mode = old
        torch.cuda.synchronize()
    got = {k_: drs.stats[k_] - stats0.get(k_, 0) for k_ in ("capture", "replay")}
    logger.info(
        "K31_DRS warmup: %d decode steps, captures %d, replays %d, %d composites "
        "cached, %.0f ms (prompt %d, sampling %s)%s",
        n_dec, got["capture"], got["replay"], len(drs.cache),
        (time.perf_counter() - t0) * 1e3, prompt_len, diff,
        "" if drs.disabled_reason is None else f"; DRS OFF: {drs.disabled_reason}",
    )  # fmt: skip
