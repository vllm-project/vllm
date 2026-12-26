# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K31DSA_QKV_DUMP (attn_r9; default unset = off): captures the served DCP sparse
core's real inputs at one DSA layer and batch, for offline numerics checks of sparse MLA
kernels (FP32 reference, kernel A vs kernel B) on real queries and KV.

K31DSA_QKV_DUMP=<dir>:<layer>:<rows>[:<count>[:<every_s>]]: the <layer>-th PreparedDsa built
in this process (build order = layer order), batches of <rows> rows. Static device buffers
(allocated at build, outside graph capture) take, inside the step (eager or captured):
the gathered FP8 q mailbox rows [rows, padded, 576], this rank's flat cache-row ids
[rows, width] and counts [rows], and the gathered KV rows [rows, width, 576] (row ids past
the count read row 0; the checker uses the counts). A daemon thread copies them to the
host every <every_s> seconds (default 30) and saves up to <count> (default 4) untorn
snapshots as <dir>/qkv_r<rank>_L<layer>_T<rows>_<n>.pt (a busy flag and a sequence
counter written by the step reject a copy that overlapped a write). Off the timed path:
use it on a capture boot or outside measured windows (one gather of rows x width x 576 B
per captured step at that layer)."""

import os
import threading
import time

import torch

ENV = "K31DSA_QKV_DUMP"
_BUILT = [0]


class QkvDump:
    @classmethod
    def create(cls, device, padded, width, meta):
        """The dump of the next-built layer if K31DSA_QKV_DUMP names it, else None."""
        spec = os.environ.get(ENV, "")
        layer = _BUILT[0]
        _BUILT[0] += 1
        if not spec:
            return None
        parts = spec.split(":")
        if int(parts[1]) != layer:
            return None
        count = int(parts[3]) if len(parts) > 3 else 4
        every = float(parts[4]) if len(parts) > 4 else 30.0
        return cls(parts[0], layer, int(parts[2]), count, every, device, padded, width, meta)

    def __init__(self, path, layer, rows, count, every, device, padded, width, meta):
        self.path, self.layer, self.rows = path, layer, rows
        self.count, self.every, self.meta = count, every, dict(meta)
        u8, i32 = torch.uint8, torch.int32
        self.q = torch.zeros(rows, padded, 576, dtype=u8, device=device)
        self.slots = torch.zeros(rows, width, dtype=i32, device=device)
        self.valid = torch.zeros(rows, dtype=i32, device=device)
        self.kv = torch.zeros(rows, width, 576, dtype=u8, device=device)
        self.state = torch.zeros(2, dtype=torch.int64, device=device)  # busy, seq
        os.makedirs(path, exist_ok=True)
        threading.Thread(target=self._loop, daemon=True).start()

    def record(self, query, kv, slots, valid):
        """In the step (stream order of the sparse core's inputs): copy them."""
        rows = self.rows
        if query.shape[0] != rows:
            return
        self.state[0].fill_(1)
        self.q.copy_(query[:rows].view(torch.uint8))
        self.slots.copy_(slots[:rows])
        self.valid.copy_(valid[:rows])
        index = slots[:rows].clamp(min=0).long().view(-1)
        flat = kv.view(torch.uint8)  # the flat [N, 576] cache-row view (strided)
        torch.index_select(flat, 0, index, out=self.kv.view(-1, 576))
        self.state[0].fill_(0)
        self.state[1].add_(1)

    def _loop(self):
        saved, last = 0, 0
        stream = torch.cuda.Stream(device=self.q.device)
        rank = self.meta.get("rank", 0)
        while saved < self.count:
            time.sleep(self.every)
            try:
                with torch.cuda.stream(stream):
                    s0 = self.state.cpu()
                    snap = {
                        k: getattr(self, k).cpu() for k in ("q", "slots", "valid", "kv")
                    }
                    s1 = self.state.cpu()
                if s0[0] or s1[0] or s0[1] != s1[1] or int(s1[1]) == last:
                    continue
                last = int(s1[1])
                snap["meta"] = dict(self.meta, seq=last, layer=self.layer, t=time.time())
                name = f"qkv_r{rank}_L{self.layer}_T{self.rows}_{saved}.pt"
                torch.save(snap, os.path.join(self.path, name))
                saved += 1
            except Exception as e:  # noqa: BLE001
                print(f"{ENV}: dump failed: {e!r}", flush=True)
                return
