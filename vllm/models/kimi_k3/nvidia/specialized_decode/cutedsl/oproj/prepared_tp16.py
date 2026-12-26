# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The TP16 B8 fused o-projection + one-shot all-reduce + AttnRes kernel
(`PreparedOproj`'s fused code and its
`bind_ahead` variant) replaced by `fused_tp16.FastFused`: the default kernel's
arithmetic bit for bit (same MMA
chains, K-part order, all-reduce association, AttnRes) with a different data movement,
reading a re-laid-out copy of
the o_proj weight (made here once per layer). Every other batch and every case the
kernel was not built for stays on
the default code."""

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream

from vllm.logger import init_logger

from ..common.host import dynamic_fake, dynamic_view, fake, stream, to_cute
from . import fused_tp16

logger = init_logger(__name__)
TP, CAP, N, K, B = 16, 64, 7168, 768, 8
LATE = 2  # late clusters whose weights the early CTAs prefetch
_codes: dict = {}
_said: set = set()


def _say(msg):
    if msg not in _said:
        _said.add(msg)
        logger.info("Kimi K3 TP16 o_proj: %s", msg)


def _compile(nb, has_delta, ahead_rows, device):
    key = (nb, has_delta, ahead_rows, device)
    if key in _codes:
        return _codes[key]
    box = fake((TP, CAP, N), (CAP * N, N, 1))
    x, w = fake((B, K), (K, 1)), fake((N * K,), (1,))
    mc, slot, eps = cutlass.Int64(0), cutlass.Int32(0), cutlass.Float32(1e-6)
    row, weight = dynamic_fake(2), fake((N,), (1,))
    rows = (row, dynamic_fake(3), weight, weight, weight, row, None, None, eps, eps)
    if ahead_rows:
        rows += (  # type: ignore[assignment]
            weight,
            weight,
            fake((ahead_rows, N), None, torch.float32),
            fake((ahead_rows, 2), None, torch.float32),
            eps,
        )
    kernel = fused_tp16.FastFused(
        nb, has_delta=has_delta, ahead=ahead_rows > 0, late=LATE
    )
    with torch.accelerator.device_index(device):
        # The trailing Int64 is the kernel's unused last argument.
        code = cute.compile(
            kernel, x, w, box, mc, slot, *rows, cutlass.Int64(0), make_fake_stream()
        )
    _codes[key] = code
    return code


def install(cls):
    """Wrap PreparedOproj: build the fast kernel for TP16 B8 (fused, no MoE-front
    publish), route B8 calls to it."""
    base_init, base_bind, base_run = cls.__init__, cls.bind_ahead, cls.run

    def __init__(
        self, decoder, mailbox, batches, mla, front=None, twoshot=None, **options
    ):
        base_init(self, decoder, mailbox, batches, mla, front, twoshot, **options)
        self.tp16 = None
        shape = self.shapes.get(B)
        if mailbox.tp != TP or shape is None:
            return
        k, _, _, nb, delta, _, publish = shape
        weight = decoder.self_attn.o_proj.weight
        local_box, _ = mailbox.slot(decoder.layer_idx % 2)
        why = None
        if publish:
            why = "B8 publishes the MoE front rows"
        elif (
            tuple(weight.shape) != (N, K)
            or k != K
            or weight.dtype != torch.bfloat16
            or not weight.is_contiguous()
        ):
            why = f"o_proj weight {tuple(weight.shape)} {weight.dtype}"
        elif tuple(local_box.shape) != (TP, CAP, N) or not local_box.is_contiguous():
            why = f"mailbox view {tuple(local_box.shape)}"
        if why is not None:
            _say(f"default path for layer {decoder.layer_idx}: {why}")
            return
        dev = weight.device
        with torch.accelerator.device_index(dev.index):
            w2 = fused_tp16.relayout(weight)
        self.tp16 = dict(
            w2=w2,
            w=to_cute(w2),
            code=_compile(nb, delta, 0, dev.index),
            ahead=None,
            unused=cutlass.Int64(0),
        )
        _say("FastFused in use for TP16 B8")

    def bind_ahead(self, target, mixture, scal, rows):
        bound = base_bind(self, target, mixture, scal, rows)
        if getattr(self, "tp16", None) is not None and B in self.ahead:
            _, _, _, nb, delta, _, _ = self.shapes[B]
            self.tp16["ahead"] = _compile(
                nb, delta, mixture.shape[0], self.device.index
            )
            _say("FastFused ahead (next-layer AttnRes statistics) in use")
        return bound

    def run(self, local, prefix, blocks, out, **options):
        tp16 = getattr(self, "tp16", None)
        if tp16 is None or local.shape[0] != B:
            return base_run(self, local, prefix, blocks, out, **options)
        s = stream(self.device)
        rows = (
            dynamic_view(prefix),
            dynamic_view(blocks),
            *self.views,
            dynamic_view(out),
            None,
            None,
            *self.eps,
        )
        x = to_cute(local)
        if B in self.ahead:
            if tp16["ahead"] is None:
                return base_run(self, local, prefix, blocks, out, **options)
            tp16["ahead"](
                x, tp16["w"], *self.head, *rows, *self.ahead_views, tp16["unused"], s
            )
        else:
            tp16["code"](x, tp16["w"], *self.head, *rows, tp16["unused"], s)
        return out, prefix, blocks

    cls.__init__, cls.bind_ahead, cls.run = __init__, bind_ahead, run
    return cls
