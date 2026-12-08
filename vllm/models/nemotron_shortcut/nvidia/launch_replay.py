# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch replay (with the Triton launch cache of mixed_fast.py): replay of a
call site's Triton launches.

A mixed step makes the same call at every layer of a kind (the GDP prefill
conv, the gates, the SDSA NVFP4 compaction, ...) with the same shapes and
scalars but other tensors. Each call costs host time in its Python wrapper and
in Triton's launch path, while the launches themselves differ only in tensor
addresses. `run` records, per call-site key, the raw launches the call makes
(the cached launch path reports them) and maps every pointer argument to a call
tensor plus a byte offset; later calls with an equal key replay the launches
with the new tensors' addresses: the same compiled kernels, grids, streams and
arguments the call would launch (bit-identical by construction).

The key must hold everything but the tensors' addresses that the launches
depend on: every scalar the wrapper passes, every tensor layout, the grid's
inputs. `run` adds the device, the stream and each tensor's address modulo 16
(Triton's alignment specialization); the device because every device's
default stream has the same handle, 0. Tensors the call allocates and returns
are allocated again with the same layout on replay. A call whose launches do not
all take the raw path, whose pointers do not all fall inside the given
tensors, or that returns tensors sharing storage stays on its normal path.
Calls must not launch non-Triton work that depends on more than the key
(callers only wrap such sites).
"""

from __future__ import annotations

import torch

from vllm.logger import init_logger
from vllm.models.nemotron_shortcut.nvidia import mixed_fast as _mf

logger = init_logger(__name__)

_CACHE: dict = {}
_MAX_KEYS = 8192
STATS = {"replay": 0, "record": 0, "declined": 0, "pending": 0}
_LOG_EVERY = 200000


def layout(t: torch.Tensor | None):
    return None if t is None else (t.shape, t.stride(), t.dtype)


def _extent(t: torch.Tensor) -> int:
    if t.numel() == 0:
        return 0
    elems = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
    return elems * t.element_size()


def run(key, tensors: tuple, fn):
    """`fn()`, or the replay of its launches for an equal `key`.

    `tensors`: the call's tensors (None allowed), in a fixed order per key.
    Returns what `fn` returns: None, a tensor, or a tuple of tensors.
    """
    if _mf.LAUNCH_RECORDER is not None:
        # inside an outer recording: run the launches so it records them
        return fn()
    dev = None
    align = []  # type: ignore[var-annotated]
    for t in tensors:
        if t is None:
            align.append(None)
        else:
            if dev is None:
                dev = t.device.index
            align.append(t.data_ptr() & 15)
    full_key = (key, dev, torch._C._cuda_getCurrentRawStream(dev), tuple(align))
    rp = _CACHE.get(full_key)
    if rp:
        return _replay(rp, tensors)
    if rp is False:
        return fn()
    if len(_CACHE) >= _MAX_KEYS:
        _CACHE.clear()
    return _record(full_key, tensors, fn)


def _replay(rp, tensors):
    launches, out_specs, kind = rp
    ptrs = [0 if t is None else t.data_ptr() for t in tensors]
    outs = [
        torch.empty_strided(shape, stride, dtype=dtype, device=device)
        for shape, stride, dtype, device in out_specs
    ]
    ptrs.extend(o.data_ptr() for o in outs)
    for (
        launch,
        gx,
        gy,
        gz,
        stream,
        function,
        coop,
        pdl,
        packed,
        ann,
        sig,
        tmpl,
        subs,
    ) in launches:
        vals = tmpl.copy()
        for pos, i, off in subs:
            vals[pos] = ptrs[i] + off
        launch(
            gx,
            gy,
            gz,
            stream,
            function,
            coop,
            pdl,
            packed,
            None,
            None,
            None,
            None,
            None,
            ann,
            sig,
            tuple(vals),
        )
    STATS["replay"] += 1
    if STATS["replay"] % _LOG_EVERY == 1:
        logger.debug("launch replay: %s, %d keys", STATS, len(_CACHE))
    if kind == 0:
        return None
    if kind == 1:
        return outs[0]
    return tuple(outs)


def _record(full_key, tensors, fn):
    rec: list = []
    _mf.LAUNCH_RECORDER = rec
    try:
        ret = fn()
    finally:
        _mf.LAUNCH_RECORDER = None
    if not rec or any(r is None for r in rec):
        # a launch took Triton's own path (first launch of a signature):
        # try again on a later call
        STATS["pending"] += 1
        return ret
    if any(t is not None and t.numel() == 0 for t in tensors):
        # An empty operand can select a path with work besides Triton launches
        # (FlashInfer's compaction zero-fills its zero row when it has no
        # groups), which a replay would drop.
        _CACHE[full_key] = False
        STATS["declined"] += 1
        return ret
    outs: tuple[torch.Tensor, ...]
    if ret is None:
        outs, kind = (), 0
    elif isinstance(ret, torch.Tensor):
        outs, kind = (ret,), 1
    elif isinstance(ret, tuple) and all(isinstance(o, torch.Tensor) for o in ret):
        outs, kind = ret, 2
    else:
        _CACHE[full_key] = False
        STATS["declined"] += 1
        return ret
    storages = [o.untyped_storage().data_ptr() for o in outs]
    in_storages = {t.untyped_storage().data_ptr() for t in tensors if t is not None}
    if (
        len(set(storages)) != len(storages)
        or any(s in in_storages for s in storages)
        or any(
            o.data_ptr() != s or o.untyped_storage().nbytes() != _extent(o)
            for o, s in zip(outs, storages)
        )
    ):
        # outputs must each own their allocation exactly (and not be an
        # input: the replay returns new tensors)
        _CACHE[full_key] = False
        STATS["declined"] += 1
        return ret
    spans = []
    for i, t in enumerate(tuple(tensors) + tuple(outs)):
        if t is not None and t.numel() > 0:
            lo = t.data_ptr()
            spans.append((lo, lo + _extent(t), i))
    launches = []
    for (
        launch,
        gx,
        gy,
        gz,
        stream,
        function,
        coop,
        pdl,
        packed,
        ann,
        sig,
        vals,
        ptr_pos,
    ) in rec:
        tmpl = list(vals)
        subs = []
        for pos in ptr_pos:
            p = tmpl[pos]
            if isinstance(p, torch.Tensor):
                # the cached launch passes tensor subclasses (nn.Parameter) through as
                # tensors; the replay passes their address like the others'
                p = p.data_ptr()
            # a tensor starting at the pointer first (exact base), else the
            # smallest tensor containing it
            best = None
            for lo, hi, i in spans:
                if lo == p and (best is None or hi - lo < best[1] - best[0]):
                    best = (lo, hi, i)
            if best is None:
                for lo, hi, i in spans:
                    if lo <= p < hi and (best is None or hi - lo < best[1] - best[0]):
                        best = (lo, hi, i)
            if best is None:
                _CACHE[full_key] = False
                STATS["declined"] += 1
                return ret
            subs.append((pos, best[2], p - best[0]))
            tmpl[pos] = None
        launches.append(
            (
                launch,
                gx,
                gy,
                gz,
                stream,
                function,
                coop,
                pdl,
                packed,
                ann,
                sig,
                tmpl,
                tuple(subs),
            )
        )
    out_specs = [(o.shape, o.stride(), o.dtype, o.device) for o in outs]
    _CACHE[full_key] = (launches, out_specs, kind)
    STATS["record"] += 1
    return ret
