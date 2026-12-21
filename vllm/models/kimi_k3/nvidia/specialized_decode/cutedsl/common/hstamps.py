# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmarks only: MoE front -> routing -> experts handoff stamps (K31_HANDOFF_STAMPS=<dir>).

Unset (every served render): ``enabled()`` is False and every call below compiles to
nothing (the kernels test ``enabled()`` with ``const_expr``).

Set: one int64 ring per device, [BUCKETS][RING][SLOTS] %globaltimer words plus one u32
launch counter per (bucket, role). A role's thread takes its launch's ring entry with
an atomic add on its counter (one per launch), then stores stamps into that entry's
slots. Buckets: rows 8 / 16 / 32 / other (the 9-64-row experts kernel picks its bucket
from the run-time row count); experts entries (role 3) are matched to routing by time. At process exit (atexit and
a wrapped ``os._exit``: the step benches skip atexit) the ring is written to
``<dir>/hstamps.<rank>.npz`` (+ an ``.armed`` marker at allocation).

Slots (routing kernel, token 0's CTAs): 0 route entry, 1 after the entry PDL handling,
2 + r (r < 16): rank r's logit cell landed (thread 14 r), 18 cutoff barrier passed,
19 select done, 20 ids/weights published (warp 0), 21 route CTA exit;
22 copy half 0 entry, 23 its latent chunk landed (tid 0), 24 its image/plan written
(after the CTA barrier), 25 copy half 1 done; experts (role 3): 26 entry,
27 dependency wait returned, 28 ids grouped, 29 ranges ready (weights stream next)."""

import os

from cutlass import Int32, Int64

from .primitives import asm

BUCKETS, RING, SLOTS = 4, 1024, 32
ROLES = 8  # counters per bucket: 0 route, 1 copy half 0, 2 copy half 1, 3 experts
_buffers = {}


def enabled():
    return bool(os.environ.get("K31_HANDOFF_STAMPS"))


def token():
    """A kernel attribute that keys stamped kernels per process: the ring address is
    baked into the code, so the shared CuTe compile cache must never hand one
    process's stamped kernel to another (peers load each other's compiles)."""
    if not enabled():
        return ""
    import socket

    return f"{socket.gethostname()}:{os.getpid()}"


def bucket(rows):
    return {8: 0, 16: 1, 32: 2}.get(int(rows), 3)


def _rank():
    try:
        import torch.distributed as dist

        if dist.is_initialized():
            return dist.get_rank()
    except Exception:  # noqa: BLE001
        pass
    return os.getpid()


def _dump():
    import numpy as np

    d = os.environ["K31_HANDOFF_STAMPS"]
    for dev, (ring, counts) in _buffers.items():
        try:
            path = os.path.join(d, f"hstamps.{_rank()}.dev{dev}.npz")
            np.savez(path, ring=ring.cpu().numpy(), counts=counts.cpu().numpy())
        except Exception as error:  # noqa: BLE001
            print(f"handoff stamps dump failed: {error}", flush=True)


def base(device_index=None):
    """(ring address, counter address) of this device's buffers (allocated on first
    use, outside any capture: called while a kernel is traced/compiled)."""
    import torch

    dev = torch.cuda.current_device() if device_index is None else device_index
    if dev not in _buffers:
        ring = torch.zeros(BUCKETS * RING * SLOTS, dtype=torch.int64, device=f"cuda:{dev}")
        counts = torch.zeros(BUCKETS * ROLES, dtype=torch.int32, device=f"cuda:{dev}")
        if not _buffers:
            import atexit
            import sys

            atexit.register(_dump)
            hard_exit = os._exit

            def exit_with_stamps(code, _exit=hard_exit):
                _dump()
                _exit(code)

            os._exit = exit_with_stamps
            d = os.environ["K31_HANDOFF_STAMPS"]
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, f"hstamps.{_rank()}.armed"), "w") as f:
                f.write("armed\n")
            print(f"K31 handoff stamps armed -> {d}", file=sys.stderr, flush=True)
        _buffers[dev] = (ring, counts)
    ring, counts = _buffers[dev]
    return ring.data_ptr(), counts.data_ptr()


@asm(Int32)
def _ticket(address):
    return "atom.global.add.u32 $0, [$1], 1;", "=r,l,~{memory}", (Int64(address),)


@asm()
def _store_time(address):
    code = "{ .reg .u64 t; mov.u64 t, %globaltimer; st.global.u64 [$0], t; }"
    return code, "l,~{memory}", (Int64(address),)


def entry(rows, role):
    """Device: this launch's ring entry address for ``role`` (one thread calls it);
    ``rows``: a Python int (compile-time bucket) or a run-time Int32 row count of a
    9-64-row kernel (bucket 1 at <= 16 rows, else 2)."""
    ring, counts = base()
    if isinstance(rows, int):
        b = Int64(bucket(rows))
    else:
        b = Int64(1) + Int64(rows > 16)
    ticket = _ticket(Int64(counts) + 4 * (b * ROLES + role))
    index = Int64(ticket % RING)
    return Int64(ring) + b * (8 * SLOTS * RING) + index * (8 * SLOTS)


@asm(Int64)
def globaltimer():
    return "mov.u64 $0, %globaltimer;", "=l,~{memory}", ()


@asm()
def _store(address, value):
    return "st.global.u64 [$0], $1;", "l,l,~{memory}", (Int64(address), Int64(value))


def put(where, slot, value):
    """Device: ``value`` into ``slot`` of the entry ``where``."""
    _store(where + 8 * slot, value)


def stamp(where, slot):
    """Device: %globaltimer into ``slot`` of the entry ``where``."""
    _store_time(where + 8 * slot)
