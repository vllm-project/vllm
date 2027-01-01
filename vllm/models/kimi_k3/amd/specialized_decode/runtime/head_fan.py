# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Target-only TP8 push gather for the single FULL graph."""

import os
from dataclasses import dataclass, replace
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.specialized_decode.levers.vocab_head import (
    GROUPS,
    K,
    N,
    P,
    _eligible,
    _layout,
    _stamp,
)
from vllm.models.kimi_k3.amd.specialized_decode.runtime import nf12_head
from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import (
    PeerBuffer,
    tp_agree,
    tp_min,
)

logger = init_logger(__name__)

TP, ROWS, TILE = 8, 8, 40
MASK = (1 << 30) - 1
READY = 0
DONE = 64
DATA = 4352
WORDS = DATA + ROWS * TP * (N // 2)
assert TP * P + DONE <= DATA and DATA % 64 == 0
assert (K, P, GROUPS) == (7168, 256, 5) and N == 2 * P * TILE


@dataclass(frozen=True)
class Native:
    """Retain the original BF16 shard and any verified lossless copy."""

    source: torch.Tensor
    stamp: tuple
    rank: int
    lm: Any
    processor: Any
    shared: nf12_head.Packed | None = None

    def project_draft(self, lm, hidden):
        if (
            self.shared is None
            or self.shared.rank != self.rank
            or self.lm is not lm
            or self.source is not lm.weight
            or self.stamp != _stamp(self.source)
            or not _layout(lm, self.rank, hidden.device)
        ):
            raise RuntimeError("Kimi NF12 draft graph lost its shared vocabulary")
        return self.shared.draft(hidden)

    def _check(self, weight, x, rows):
        if not (
            rows == ROWS
            and weight is self.source
            and weight is self.lm.weight
            and _stamp(weight) == self.stamp
            and x.device == weight.device
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and x.shape == (ROWS, K)
            and x.data_ptr() % 16 == 0
        ):
            raise RuntimeError("Kimi BF16 target graph lost its static layout")


def admit_bf16(spec, linear, rank):
    """Check local draft and target before graph admission, without packing."""
    if linear is None:
        return
    linear._k31_native_head = None
    try:
        if not (
            os.getenv("K31_DRAFT_BF16_STACK") == "1" and _eligible(spec, linear, rank)
        ):
            return
        mono = spec._draft_mono
        dtypes = tuple(
            layer.self_attn.attn.kv_cache_torch_dtype for layer in mono.m.layers
        )
        # The seven-row path must keep the original weight for BF16 drafts.
        if dtypes != (torch.bfloat16,) * 5:
            return
        weight = linear.lm_head.weight
        props = torch.cuda.get_device_properties(weight.device)
        if (
            props.gcnArchName.split(":")[0] != "gfx950"
            or props.multi_processor_count != P
        ):
            return
        linear._k31_native_head = Native(
            weight, _stamp(weight), rank, linear.lm_head, linear.logits_processor
        )
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        ImportError,
        RuntimeError,
    ) as err:
        logger.warning("Kimi BF16 target layout check failed (%s)", err)


def prepare_shared(spec, linear, group):
    """Bind once before the draft capture. Target IPC is admitted separately."""
    shared = None
    try:
        panel = linear._k31_native_head
        draft = spec.model
        if type(panel) is Native and draft.lm_head is panel.lm:
            packed = nf12_head.pack(panel.source, panel.rank)
            candidate = replace(panel, shared=packed)
            x = panel.source[:7]
            expected = draft.logits_processor(panel.lm, x, skip_gather=True)
            got = candidate.project_draft(panel.lm, x)
            if (
                expected is not None
                and expected.dtype == torch.bfloat16
                and torch.equal(got.view(torch.int16), expected.view(torch.int16))
            ):
                shared = candidate
    except Exception as err:
        logger.warning("K31_DRAFT_NF12 cannot prepare the vocabulary (%s)", err)
    if not tp_agree(shared is not None, group):
        logger.info("K31_DRAFT_NF12 retained native BF16 on all ranks")
        return
    assert shared is not None
    linear._k31_native_head = shared
    spec._draft_mono.nf12_head = shared
    logger.info("K31_DRAFT_NF12 verified local BF16 logits on rank %d", shared.rank)


def _launch(
    mx,
    hidden,
    addresses,
    local,
    packed: nf12_head.Packed | None = None,
    *,
    context=None,
    local_only=False,
    stat=None,
):
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, ptr_arg

    from vllm.models.kimi_k3.amd.specialized_decode.draft import bf16_fan
    from vllm.models.kimi_k3.amd.specialized_decode.levers import context_cat

    stream = fx.Stream(torch.cuda.current_stream(hidden.device))
    args = (addresses.data_ptr(), local, mx.rank, stream)
    if packed is not None and packed.rank != mx.rank:
        raise RuntimeError("Kimi NF12 panel belongs to a different rank")
    folded = context_cat.ready_folded(context)
    if context is None:
        if not folded:
            _run_compiled(bf16_fan.prepare(), *args)
    else:
        if not folded:
            _context_ready(addresses, local, mx.rank, context, stream)
        _mark_context_ready(context, hidden.device)
    if packed is not None:
        if local_only:
            # K31_DIST_VERIFY: own shard, own buffer, no peer traffic.
            packed.project_local(hidden, addresses, stat)
        else:
            packed.project(hidden, addresses, local)
        return
    _run_compiled(
        bf16_fan.project(),
        ptr_arg(hidden, fx.BFloat16),
        ptr_arg(mx.source, fx.BFloat16),
        *args,
    )


def _mark_context_ready(context, device):
    """K31_CTX_EARLY=1: an external event node right after READY in the
    captured target graph. The local DSpark FC rows, the five auxiliary
    snapshots and every earlier target output are complete there; only the
    vocabulary head follows. The prep stream's context work waits for this
    node instead of an event recorded after the whole graph."""
    if (
        os.getenv("K31_CTX_EARLY", "0") != "1"
        or not torch.cuda.is_current_stream_capturing()
    ):
        return
    from vllm.models.kimi_k3.amd.specialized_decode.levers import device_event

    if device_event.enabled():
        # Only the prep stream (same device) waits: no system fence.
        event = device_event.DeviceEvent()
    else:
        event = torch.cuda.Event(external=True)
    event.record(torch.cuda.current_stream(device))
    context.ready_event = event
    logger.info_once("K31_CTX_EARLY recorded the in-graph READY event")


def _context_ready(addresses, local, rank, context, stream):
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    from vllm.models.kimi_k3.amd.specialized_decode.draft import bf16_fan

    _run_compiled(
        bf16_fan.prepare_context(),
        addresses.data_ptr(),
        local,
        rank,
        context.parts.data_ptr(),
        context.local.data_ptr(),
        stream,
    )


def _warm(mx, hidden, packed: nf12_head.Packed | None = None, *, local_only=False):
    """Bind both host launchers before voting. Compile-only skips that step.
    ``local_only``: only this rank's own destination is written."""
    # No IPC and no cross-CTA dependency. The receive side reads private,
    # already satisfied flags. Each transmit wave writes a distinct target.
    device = hidden.device
    dummy = torch.empty((TP, WORDS), dtype=torch.int32, device=device)
    table = torch.tensor(
        [dummy[i].data_ptr() for i in range(TP)], dtype=torch.int64, device=device
    )
    flags = torch.ones(DONE + TP * P, device=device, dtype=torch.int32)
    if packed is None:
        _launch(mx, hidden, table, flags.data_ptr())
    else:
        dummy.fill_(0x7FC17FC1)
        _launch(mx, hidden, table, flags.data_ptr(), packed, local_only=local_only)
    torch.cuda.current_stream(device).synchronize()
    # Compare every local destination against this model's own BF16
    # projection. skip_gather avoids a collective before the TP vote.
    reference = mx.processor(mx.lm, hidden, skip_gather=True)
    sent = dummy[:, DATA:].view(torch.bfloat16).view(TP, ROWS, TP, N)
    if local_only:
        # Only the own destination holds the shard: no logits reach a peer
        # (the READY words in the peers' headers may be published).
        own = sent[mx.rank, :, mx.rank]
        peers = [i for i in range(TP) if i != mx.rank]
        if not (
            reference is not None
            and reference.dtype == torch.bfloat16
            and reference.shape == (ROWS, N)
            and torch.equal(own.view(torch.int16), reference.view(torch.int16))
            and bool((dummy[peers, DATA:] == 0x7FC17FC1).all())
        ):
            raise ValueError("Local BF16 target epilogue differs from the native")
        return
    if not (
        reference is not None
        and reference.dtype == torch.bfloat16
        and reference.shape == (ROWS, N)
        and torch.equal(
            sent[:, :, mx.rank].view(torch.int16),
            reference.view(torch.int16).expand(TP, -1, -1),
        )
    ):
        raise ValueError("BF16 target epilogue differs from the native projection")


@dataclass(frozen=True)
class Fan:
    """The model owns the peer allocation. Its table survives graph recapture."""

    mx: Native
    addresses: torch.Tensor
    local: int
    logits: torch.Tensor
    peer: PeerBuffer
    packed: nf12_head.Packed | None = None
    # K31_DIST_VERIFY: only the rank's own shard (see Packed.project_local)
    local_only: bool = False
    # K31_DIST_VERIFY_STATS: float32 [256, 8, 2] per-CTA (max, sum exp) of the logits
    stat: Any = None

    def project(self, lm, hidden, *, context=None):
        self.mx._check(lm.weight, hidden, ROWS)
        if (
            not hidden.is_cuda
            or not torch.cuda.is_current_stream_capturing()
            or not _layout(lm, self.mx.rank, hidden.device)
            or not self.peer.local
        ):
            raise RuntimeError("Kimi TP8 target graph lost its static layout")
        if context is not None:
            if self.packed is None:
                raise RuntimeError("BF16 context lost its target head")
            _launch(
                self.mx,
                hidden,
                self.addresses,
                self.local,
                self.packed,
                context=context,
                local_only=self.local_only,
                stat=self.stat,
            )
        elif self.packed is None:
            _launch(self.mx, hidden, self.addresses, self.local)
        else:
            _launch(
                self.mx,
                hidden,
                self.addresses,
                self.local,
                self.packed,
                local_only=self.local_only,
                stat=self.stat,
            )
        return self.logits


def _prepare(mx, lm, runner, rank, offset):
    device = runner.epoch.device
    peer = runner.peers
    addresses = peer.addresses
    if (
        type(mx) is not Native
        or rank != runner.rank
        or rank != mx.rank
        or not 0 <= rank < TP
        or runner.world != TP
        or runner.dcp != 1
        or offset <= 0
        or offset != runner.head_offset
        or offset % 256
        or not peer.local
        or peer.local % 256
        or peer.bytes.device != device
        or peer.bytes.dtype != torch.uint8
        or peer.bytes.data_ptr() != peer.local
        or peer.bytes.shape != (offset + 4 * WORDS,)
        or not peer.bytes.is_contiguous()
        or peer.rank != rank
        or addresses.device != device
        or addresses.dtype != torch.int64
        or addresses.shape != (TP,)
        or not addresses.is_contiguous()
        or not _layout(lm, rank, device)
        or torch.cuda.is_current_stream_capturing()
    ):
        raise ValueError("Expected an admitted TP8 target and peer tail")
    mx._check(lm.weight, lm.weight[:ROWS], ROWS)
    table = runner.head_peers
    if (
        table is None
        or table.shape != addresses.shape
        or table.device != device
        or table.dtype != torch.int64
        or not table.is_contiguous()
        or table.data_ptr() % 8
        or not torch.equal(table, addresses + offset)
    ):
        raise ValueError("Kimi target address table changed")
    targets = table.tolist()
    ordered = sorted(targets)
    if (
        targets[rank] != peer.local + offset
        or any(addr <= offset or addr % 256 for addr in targets)
        or any(y - x < WORDS * 4 for x, y in zip(ordered, ordered[1:]))
    ):
        raise ValueError("Invalid TP8 target addresses")
    _warm(mx, lm.weight[:ROWS])
    data = peer.bytes[offset + 4 * DATA :].view(torch.bfloat16).view(ROWS, TP * N)
    return Fan(mx, table, peer.local + offset, data, peer)


def _compressed(candidate: Fan, group) -> Fan:
    """Keep the already bound native FAN on every rank if any shard fails."""
    if not tp_agree(os.getenv("K31_HEAD_NF12") == "1", group):
        return candidate
    panel = candidate.mx
    assert type(panel) is Native
    packed = None
    from vllm.models.kimi_k3.amd.specialized_decode.levers import dist_verify

    # K31_DIST_VERIFY: the Markov chain and the verification were admitted for
    # a local target head, so the NF12 head must serve it on every rank.
    local_only = dist_verify.active()
    try:
        bank = panel.shared or nf12_head.pack(panel.source, panel.rank)
        _warm(panel, panel.source[:ROWS], bank, local_only=local_only)
        packed = bank
    except Exception as err:
        logger.warning("K31_HEAD_NF12 failed on rank %d (%s)", panel.rank, err)
    if not tp_agree(packed is not None, group):
        if local_only:
            raise RuntimeError("K31_DIST_VERIFY needs the NF12 head on every rank")
        logger.info("K31_HEAD_NF12 fell back to native BF16 on all ranks")
        return candidate
    assert packed is not None
    logger.info(
        "K31_HEAD_NF12 verified BF16 weights and logits on rank %d%s",
        panel.rank,
        " (local publish)" if local_only else "",
    )
    return replace(
        candidate,
        packed=packed,
        local_only=local_only,
        stat=dist_verify.target_stat() if local_only else None,
    )


def setup(linear, tp):
    """Called before entering the one FULL capture. Never use on eager."""
    group = tp.cpu_group
    if not tp_agree(
        os.getenv("K31_HEAD_FAN") == "2"
        and os.getenv("K31_DRAFT_BF16_STACK") == "1"
        and type(getattr(linear, "_k31_native_head", None)) is Native,
        group,
    ):
        return None
    runner = getattr(getattr(linear, "specialized_decode", None), "runner", None)
    offset = tp_min(getattr(runner, "head_offset", 0), group)
    candidate = None
    try:
        panel = linear._k31_native_head
        if (
            panel.lm is not linear.lm_head
            or panel.processor is not linear.logits_processor
        ):
            raise ValueError("BF16 vocabulary owner changed before capture")
        candidate = _prepare(panel, linear.lm_head, runner, tp.rank_in_group, offset)
    except Exception as err:
        logger.warning("K31_HEAD_FAN unavailable on this rank (%s)", err)
    if not tp_agree(candidate is not None, group):
        logger.info("K31_HEAD_FAN disabled across TP")
        return None
    assert candidate is not None
    candidate = _compressed(candidate, group)
    logger.info("K31_HEAD_FAN=2 ready for TP8 BF16 target")
    return candidate
