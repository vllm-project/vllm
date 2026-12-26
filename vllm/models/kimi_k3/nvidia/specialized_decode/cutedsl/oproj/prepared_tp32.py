# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K31_TP32_OPROJ=1: the TP32 B8 o-projection pair (`OprojProducer` K 384 two-shot push,
then `OprojConsumer` two-shot owner reduce + gather + AttnRes) replaced by one
`fused_tp32.FastFused32` launch with the pair's arithmetic bit for bit, reading a
re-laid-out copy of the o_proj weight (made here once per layer). Every other batch, TP
and case stays on the default code.

FF48: also TP48 (O32 owners, K 256): `FastFused32(tp=48, k=256)`. Knobs read at install
(bitwise): K31_FF_OWNER (tight / wide; default wide at TP32 and TP48 since FF48 LAND),
K31_FF_POLL_GPU=1, K31_FF32_OWNER_DELAY_NS="kda:1000,dsa:2000" (kill-test delay arms)."""

import os
import sys

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream

from vllm.logger import init_logger

from ..common.host import dynamic_fake, dynamic_view, fake, stream, to_cute
from ..common.policy import STEP_CAP
from ..common.owners import shard as owner_shard
from . import fused_tp32

logger = init_logger(__name__)
TP, N, K, B = fused_tp32.TP, fused_tp32.N, fused_tp32.K, fused_tp32.B
WIDTHS = {32: 384, 48: 256}  # TP -> o-proj K per rank (heads x 128)
LATE = 2
_codes: dict = {}
_said: set = set()


def _say(msg):
    if msg not in _said:
        _said.add(msg)
        logger.info("Kimi K3 TP32 o_proj: %s", msg)


def _kind(attention):
    """providers.attention_kind (not imported: providers imports this package)."""
    if hasattr(attention, "in_proj_qkvgfab"):
        return "kda"
    return "dsa" if hasattr(attention, "dsa_indexer") else "mla"


def _caller_kind():
    """Layer kind of the PreparedOproj being built (the `decoder` local of a caller frame), for an older
    installed __init__ that does not pass the FF48 knobs (hot-server code arms: base-on installers are never
    re-run, so a BASE 8 server keeps the base __init__, which calls this module's compile_fused32)."""
    f = sys._getframe(2)
    for _ in range(4):
        if f is None:
            break
        d = f.f_locals.get("decoder")
        if d is not None and hasattr(d, "self_attn"):
            return _kind(d.self_attn)
        f = f.f_back
    return None


def compile_fused32(nb, has_delta, device, cap=STEP_CAP, nvls=False, tp=TP, owner=None, delay_ns=None, poll_gpu=None):
    k = WIDTHS[tp]
    owner = owner or fused_tp32.owner_form(tp)
    if poll_gpu is None:
        poll_gpu = fused_tp32.POLL_GPU
    if delay_ns is None:
        delays = fused_tp32.owner_delays()
        delay_ns = delays.get(_caller_kind(), 0) if delays else 0
    early_trig = _caller_kind() in fused_tp32.early_trig_kinds()  # K31_FF_EARLY_TRIG (default "dsa")
    key = (nb, has_delta, device, cap, nvls, tp, owner, delay_ns, poll_gpu, early_trig)
    if key in _codes:
        return _codes[key]
    x, w = fake((B, k), (k, 1)), fake((N * k,), (1,))
    recv = fake((tp, cap, owner_shard(tp, N)))
    peers = fake((tp,), None, torch.int64)
    gather = fake((1, cap, N), (cap * N, N, 1))
    eps = cutlass.Float32(1e-6)
    row, weight = dynamic_fake(2), fake((N,), (1,))
    rows = (row, dynamic_fake(3), weight, weight, weight, row, None, None, eps, eps)
    kernel = fused_tp32.FastFused32(
        nb, has_delta=has_delta, late=LATE, nvls=nvls, tp=tp, k=k, owner=owner,
        delay_ns=delay_ns, poll_gpu=poll_gpu, early_trig=early_trig,
    )
    head = (recv, peers, cutlass.Int32(0), gather, cutlass.Int64(0))
    with torch.accelerator.device_index(device):
        code = cute.compile(
            kernel, x, w, *head, *rows, cutlass.Int64(0), make_fake_stream()
        )
    _codes[key] = code
    return code


def install(cls):
    """Wrap PreparedOproj: build FastFused32 for TP32 B8 two-shot layers (no MoE-front
    publish), route B8 calls to it."""
    base_init, base_run = cls.__init__, cls.run

    def __init__(
        self, decoder, mailbox, batches, mla, front=None, twoshot=None, **options
    ):
        base_init(self, decoder, mailbox, batches, mla, front, twoshot, **options)
        self.tp32 = None
        tp = mailbox.tp
        if tp not in WIDTHS or B not in self.codes or B not in self.twoshots:
            return
        weight = decoder.self_attn.o_proj.weight
        K = WIDTHS[tp]
        why = None
        if front is not None and B in front[2]:
            why = "B8 publishes the MoE front rows"
        elif (
            tuple(weight.shape) != (N, K)
            or weight.dtype != torch.bfloat16
            or not weight.is_contiguous()
        ):
            why = f"o_proj weight {tuple(weight.shape)} {weight.dtype}"
        elif self.twoshot is None:
            why = "no two-shot buffers"
        if why is not None:
            _say(f"default path for layer {decoder.layer_idx}: {why}")
            return
        nb = decoder.prev_valid_blocks + decoder.is_block_write_layer
        delta = not decoder.is_block_write_layer
        recv_view = self.twoshot[0][0]
        cap = recv_view.shape[1]
        dev = weight.device
        with torch.accelerator.device_index(dev.index):
            w2 = fused_tp32.relayout(weight)
        nvls = None
        if fused_tp32.NVLS_ALLOC and tp == TP:
            if twoshot is None or twoshot.nvls_peers is None:
                raise RuntimeError("K31_TP32_OPROJ_NVLS without NVLS partial buffers")
            nvls = (
                to_cute(twoshot.nvls_peers[decoder.layer_idx % 2]),
                compile_fused32(nb, delta, dev.index, cap, nvls=True),
            )
        owner = fused_tp32.owner_form(tp)
        delay = fused_tp32.owner_delays().get(_kind(decoder.self_attn), 0)
        poll_gpu = fused_tp32.POLL_GPU
        self.tp32 = dict(
            nvls=nvls,
            w2=w2,
            w=to_cute(w2),
            code=compile_fused32(nb, delta, dev.index, cap, tp=tp, owner=owner, delay_ns=delay, poll_gpu=poll_gpu),
            unused=cutlass.Int64(0),
        )
        _say(
            f"FastFused32 in use for TP{tp} B8 (K {K}, owner {owner}"
            + (", gpu-scope polls" if poll_gpu else "")
            + (f", delays {fused_tp32.owner_delays()}" if delay else "")
            + ")"
            + (" (+ NVLS switch-reduce form, per call)" if nvls is not None else "")
        )

    def run(self, local, prefix, blocks, out, **options):
        tp32 = getattr(self, "tp32", None)
        if tp32 is None or local.shape[0] != B:
            return base_run(self, local, prefix, blocks, out, **options)
        s = stream(self.device)
        (recv, peers, rank), gather, (_, gather_mc, _) = self.twoshot
        rows = (
            dynamic_view(prefix),
            dynamic_view(blocks),
            *self.views,
            dynamic_view(out),
            None,
            None,
            *self.eps,
        )
        code = tp32["code"]
        if tp32["nvls"] is not None and os.environ.get("K31_TP32_OPROJ_NVLS", "0") == "1":
            peers, code = tp32["nvls"]
        head = (recv, peers, rank, gather, gather_mc)
        code(to_cute(local), tp32["w"], *head, *rows, tp32["unused"], s)
        return out, prefix, blocks

    cls.__init__, cls.run = __init__, run
    return cls
