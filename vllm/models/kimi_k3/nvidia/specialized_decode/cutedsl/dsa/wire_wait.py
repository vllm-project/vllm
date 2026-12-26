# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gather native BF16 Q before the local FlashInfer attention input cast.

The multicast buffer and the local attention scratch are disjoint. One
thread owns each group of eight BF16s. It polls every 32-bit word, resets
the wire cells (relaxed system-scope stores: peers multicast into them) and
stores two local words using the original E4M3 converter.
Every visited chunk has exactly one reader, including the partial grid wave.
"""

from functools import cache

import torch
from cutlass import Uint32, cute
from cutlass.cute.runtime import make_fake_stream

from ..common import watchdog as wd
from ..common.host import fake, stream, to_cute
from ..common.primitives import (
    launch,
    load_volatile,
    pack_fp8,
    published,
    store_relaxed,
    store_words,
    unpack_bf16,
)

_EMPTY = 0xFFFFFFFF
# The q mailbox rows (DcpBox.cap) the BF16 wire serves: up to the widest specialized
# decode step (runtime.providers.ATTENTION_MAX, 128 requests x 6 q6 rows).
MAX_CAP = 768

# The bounded grid is as fast below this many rows.
DIRECT_FROM = 42


def direct_rows(q):
    """The verify widths of `q` rows per request that may take the direct grid."""
    return tuple(range(-(-DIRECT_FROM // q) * q, 481, q))


class _WireWait:
    def __init__(self, batch, max_ctas):
        self.chunks = batch * 96 * 72  # 576 columns / 8 BF16 values
        self.ctas = min(max_ctas, (self.chunks + 1023) // 1024)

    @cute.jit
    def __call__(self, *args):
        # Ordinary stream dependency. Every producing CTA must have finished
        # the local multicast before any waiter can occupy its SM.
        launch(self.kernel, args, self.ctas, 256, pdl=False)

    @cute.kernel
    def kernel(self, args):
        wire, local, scale = args
        lane, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        qsi = scale[0]
        for chunk in range(cta * 256 + lane, self.chunks, self.ctas * 256):
            # Skip the last 32 padded heads at the end of each token.
            col = 8 * (chunk + (chunk // 6912) * 2304)
            src = wire.iterator + col
            words = load_volatile(src, count=4)
            start = wd.start()
            while not published(words, sentinel=_EMPTY):
                words = load_volatile(src, count=4)
                wd.check(
                    start,
                    "dsa.overlap.qpoll",
                    src=chunk,
                    seen=words[0],
                    address=wd.addr(src),
                )
            wd.passed("dsa.overlap.qpoll")
            store_relaxed(src, (Uint32(_EMPTY),) * 4)
            a, b = unpack_bf16(words[0])
            c, d = unpack_bf16(words[1])
            e, f = unpack_bf16(words[2])
            g, h = unpack_bf16(words[3])
            lo = pack_fp8((a * qsi, b * qsi, c * qsi, d * qsi))
            hi = pack_fp8((e * qsi, f * qsi, g * qsi, h * qsi))
            store_words(local.iterator + col, (lo, hi))


class _DirectWait:
    """One CTA owns 256 aligned vectors within a single token."""

    def __init__(self, batch):
        self.batch = batch

    @cute.jit
    def __call__(self, *args):
        # Exactly 96 * 576 / (8 * 256) == 27 CTAs per token. The producer
        # remains an ordinary stream predecessor. Only remote words may lag.
        launch(self.kernel, args, (27, self.batch, 1), 256, pdl=False)

    @cute.kernel
    def kernel(self, args):
        wire, local, scale = args
        lane, _, _ = cute.arch.thread_idx()
        cta, token, _ = cute.arch.block_idx()
        qsi = scale[0]
        chunk = token * 6912 + cta * 256 + lane
        col = token * 73728 + cta * 2048 + lane * 8
        src = wire.iterator + col
        words = load_volatile(src, count=4)
        start = wd.start()
        while not published(words, sentinel=_EMPTY):
            words = load_volatile(src, count=4)
            wd.check(
                start,
                "dsa.overlap.qpoll",
                src=chunk,
                seen=words[0],
                address=wd.addr(src),
            )
        wd.passed("dsa.overlap.qpoll")
        store_relaxed(src, (Uint32(_EMPTY),) * 4)
        a, b = unpack_bf16(words[0])
        c, d = unpack_bf16(words[1])
        e, f = unpack_bf16(words[2])
        g, h = unpack_bf16(words[3])
        lo = pack_fp8((a * qsi, b * qsi, c * qsi, d * qsi))
        hi = pack_fp8((e * qsi, f * qsi, g * qsi, h * qsi))
        store_words(local.iterator + col, (lo, hi))


@cache
def _compile(batch, cap, max_ctas, device_index, full):
    shape = (cap, 128, 576)
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            _DirectWait(batch) if full else _WireWait(batch, max_ctas),
            fake(shape, None, torch.bfloat16),
            fake(shape, None, torch.uint8),
            fake((1,), None, torch.float32, 4),
            make_fake_stream(),
        )


def prepare_wire(
    box, parity, batch, heads, fp8, q_scale_inv, max_ctas=32, *, full=False
):
    """Prepare one shape before graph capture, returning a current-stream launch."""
    wire = getattr(box, "q_wire", None)
    if not (
        wire is not None
        and fp8
        and type(full) is bool
        and (
            not full
            or (
                box.size == 8
                and batch >= DIRECT_FROM
                and (batch % 6 == 0 or batch % 8 == 0)
                and max_ctas == 32
            )
        )
        and (heads, box.size) in ((6, 16), (12, 8))
        and box.heads == heads
        and 0 <= box.rank < box.size
        and box.q_heads == 128
        and parity in (0, 1)
        and 1 <= batch <= box.cap
        and 64 <= box.cap <= MAX_CAP
        and 1 <= max_ctas <= 1024
    ):
        raise ValueError("Unexpected BF16 query exchange geometry")
    local = box.q
    device = wire.device
    if not (
        device.type == "cuda"
        and device.index is not None
        and local.device == q_scale_inv.device == device
        and wire.dtype == torch.bfloat16
        and local.dtype == torch.uint8
        and q_scale_inv.dtype == torch.float32
        and wire.shape == local.shape == (2, box.cap, 128, 576)
        and q_scale_inv.shape == (1,)
        and wire.is_contiguous()
        and local.is_contiguous()
        and q_scale_inv.is_contiguous()
        and wire.data_ptr() % 16 == local.data_ptr() % 16 == 0
        and q_scale_inv.data_ptr() % 4 == 0
        and wire.untyped_storage().data_ptr() != local.untyped_storage().data_ptr()
    ):
        raise ValueError("Invalid wire, local query or inverse-scale storage")
    kernel = _compile(batch, box.cap, max_ctas, device.index, full)
    args = (to_cute(wire[parity]), to_cute(local[parity]), to_cute(q_scale_inv, 4))

    def apply():
        kernel(*args, stream(device))

    return apply
