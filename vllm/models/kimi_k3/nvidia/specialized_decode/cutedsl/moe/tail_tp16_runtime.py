# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FastTail7 (tail_tp16) for TP16 published batches 5..8, bit-identical to
WaveMoeTailExact. Same mailbox
contract: polls the 16 latent / RS sources of `parity`, writes this rank's output rows
by multicast (`out_mc`),
re-arms rows [0, wrap) of the previous layer's parity. Layers whose re-arm wraps past 8
rows (ordinal 0 with
batches > 8) keep the default kernel."""

import os

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from cutlass.cute.runtime import make_fake_stream

from vllm.logger import init_logger

from ..common.host import fake, prepare_shared_carveout, stream, to_cute
from . import tail_tp16 as fast_tail7

logger = init_logger(__name__)

BATCHES = (5, 6, 7, 8)
CAP, H, HIDDEN, SHARD, TP = 64, 3584, 7168, 448, 16
UNUSED_WORDS = 112 * 8 * 32  # the kernel's unused int64 buffer argument
_codes, _unused = {}, {}
_LOGGED: set = set()


def flat(t):
    return to_cute(t.reshape(-1), 16)


def compiled(batch, device, tp=TP, boundary=False):
    key = (batch, device, tp, boundary, os.environ.get("K31_TAIL_REPOLL", "1"), os.environ.get("K31_TAILPOLL", "0"), os.environ.get("K31_TAILPOLL_WIDE", "3"), os.environ.get("K31_SEAM_REARM", "late"))
    if key not in _codes:
        kern = fast_tail7.FastTail7(batch, tp, boundary)
        bf = cutlass.BFloat16
        weight_elems = kern.clusters * 8 * 64 * 512
        args = (
            fake((3 * tp * CAP * H,), None, bf),
            fake((3 * tp * CAP * (HIDDEN // tp),), None, bf),
            fake((weight_elems,), None, bf),
            fake((H,), None, bf),
            fake((UNUSED_WORDS,), None, cutlass.Int64),
            Int64(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Float32(1e-5),
            make_fake_stream(),
        )
        with torch.accelerator.device_index(device):
            code = cute.compile(kern, *args)
            _codes[key] = prepare_shared_carveout(code, device, 100)
    return _codes[key]


def unused_buffer(device):
    if device not in _unused:
        _unused[device] = torch.zeros(UNUSED_WORDS, dtype=torch.int64, device=device)
    return _unused[device]


def pack(up, tp=TP):
    """The rank's up shard [7168 / tp, 3584] BF16 -> FastTail7's zero-padded row-pair
    tiles (TP16 7 clusters, 3.5 MiB; TP32 4 clusters, rows 224..255 zero)."""
    shard = HIDDEN // tp
    assert (
        up.shape == (shard, H) and up.is_contiguous() and up.dtype == torch.bfloat16
    ), (up.shape, up.dtype)
    n = -(-shard // 64)
    if n * 64 != shard:
        up = torch.cat([up, up.new_zeros((n * 64 - shard, H))])
    padded = torch.zeros((n, 8, 64, 2, 32, 8), dtype=up.dtype, device=up.device)
    padded[:, :, :, :, :28, :].copy_(
        up.view(n, 64, 8, 2, 28, 8).permute(0, 2, 1, 3, 4, 5)
    )
    return (
        padded.view(n, 8, 32, 2, 2, 32, 2, 4)
        .permute(0, 1, 2, 4, 6, 5, 7, 3)
        .contiguous()
    )


def install(rt):
    """Rebind `rt.MoeTailWeights` (tail_runtime) to a subclass that runs FastTail7 where
    it is exact."""
    Base = rt.MoeTailWeights

    class MoeTailWeights(Base):  # type: ignore[valid-type, misc]
        def __init__(
            self, tp, weight, gamma, eps, ordinal, count, batches, twoshots=(), dcp=1
        ):
            fast = [
                b
                for b in batches
                if tp in (TP, 32)
                and b in BATCHES
                and rt.pub8(tp, b)
                and b not in twoshots
                and not rt.shares(tp, b, False)
            ]
            # TP32 (k31-gb300 TP32-D): no 32-source WaveMoeTail / MoeTail exists, so
            # every TP32 batch must be a FastTail7 batch; the base compiles none.
            own = ()
            if tp == 32:
                if set(batches) - set(fast) or max(batches) > 8:
                    raise ValueError(
                        "Kimi K3 TP32 MoE tail: only published 5-8 row batches "
                        f"(FastTail7 tp=32) exist, got {sorted(batches)}"
                    )
                own = tuple(fast)
            super().__init__(
                tp, weight, gamma, eps, ordinal, count, batches, twoshots, dcp=dcp,
                own=own,
            )  # fmt: skip
            self.tp16 = {}
            if tp not in (TP, 32) or (self.wrap and self.wrap > 8):
                if tp == TP:
                    logger.info_once(
                        "Kimi K3 TP16 tail: layer 0 keeps WaveMoeTailExact"
                    )
                return
            if not fast:
                return
            dev = weight.device
            self.tp16_up = pack(weight.contiguous(), tp)
            parity, rearm = ordinal % 3, (ordinal - 1) % count % 3
            self.tp16_const = (
                flat(self.tp16_up),
                flat(gamma),
                flat(unused_buffer(dev.index)),
            )
            self.tp16_par = (Int32(parity), Int32(rearm))
            self.tp16_eps = Float32(eps)
            # seam re-arm: the first and last MoE layers keep the early re-arm (one-layer parity gap at the wrap)
            boundary = ordinal % count in (0, count - 1)
            for b in fast:
                self.tp16[b] = (compiled(b, dev.index, tp, boundary), Int32(self.wrap or b))
            self.tp16_heads = {}

        def run(self, box, expanded, weights, shared, code=None, batch=None):
            batch = batch or weights.shape[0]
            entry = self.tp16.get(batch) if code is None else None
            if entry is None:
                return super().run(
                    box, expanded, weights, shared, code=code, batch=batch
                )
            head = self.tp16_heads.get(id(box))
            if head is None:
                up, gamma, unused = self.tp16_const
                # MoeTailBox.args = (latent, RS) flat views; .tail = (peers, out, latent
                # mc, out mc).
                latent, rs = box.args
                head = (
                    latent,
                    rs,
                    up,
                    gamma,
                    unused,
                    box.tail[3],
                    self.tp16_par[0],
                    Int32(box.rank),
                    self.tp16_par[1],
                )
                self.tp16_heads[id(box)] = head
                self.tp16_box = box  # keep the box (and its views' tensors) alive
            fn, wrap = entry
            if not _LOGGED:
                _LOGGED.add(1)
                logger.info(
                    "Kimi K3 TP%d tail: FastTail7 in use (batch %d)",
                    box.latent.tp,
                    batch,
                )
            fn(*head, wrap, self.tp16_eps, stream(expanded.device))

    rt.MoeTailWeights = MoeTailWeights
    return MoeTailWeights
