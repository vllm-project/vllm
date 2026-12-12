# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Output projection fused with its TP all-reduce and post-attention AttnRes: rank
partials go into Lamport slots of a multicast [TP, 64, 7168] mailbox (parity alternates
by layer) and the consumer sums and re-arms them. TP16 B<=8 fuses producer and consumer
(MLA layers below B5 keep them split); above B8 the producer runs 16-token groups.
At `twoshot_batches`, given `TwoShot` buffers, the all-reduce is `common.twoshot`
(chunks pushed to their column owner, owner sums + multicasts, all Lamport-polled), so
each GPU receives ~2 x 14 KB per token instead of TP x 14 KB. `bind_ahead`: fused
rows that also compute the next layer's AttnRes statistics (`consumer` ahead)."""

from functools import cache
from typing import Any

import cutlass
import cutlass.cute as cute
import torch
import torch.distributed._symmetric_memory as symm_mem
from cutlass.cute.runtime import make_fake_stream

import vllm.envs as envs

from ....specialized_decode.symm import multicast_rendezvous, peer_rendezvous
from ...shapes import Choice, Path, Shape, rows_policy
from ...tuning import device_rows
from ..attn_res.sharded import compile_gather, owned
from ..common.host import (
    dynamic_fake,
    dynamic_view,
    fake,
    prepare_shared_carveout,
    stream,
    to_cute,
)
from ..common.policy import batch_table
from ..gemm.projection import weight_map
from .consumer import OprojConsumer, OprojFused
from .producer import OprojProducer, OprojUmma, OprojUmmaRows

# The largest batch (token rows) of the tuned tables, the 64-row mailboxes and the
# producers' owned-row reduce (``reduce_owned``).
OPROJ_ROWS = 64
# Rubin (compute capability 10.7) decode shapes above OPROJ_ROWS ("wide") whose
# o-projection runs the two-shot all-reduce with ``OprojUmmaRows`` (weight-stationary
# over 64-row chunks, each chunk's reduce-scatter overlapping the next chunk's MMAs)
# into a ``TwoShot.rows_box`` sized to the deployment's largest graph, and the
# reduced-gather consumer with its AttnRes; other wide shapes take seam S3 (the stock
# o-projection + all-reduce, then the unfused AttnRes). Keyed per TP on token rows
# (``shapes.rows_policy``: every q). Open-ended: ``OprojUmmaRows`` keeps its fixed
# 112-CTA grid at any rows (one mbarrier per chunk, chunks looped), the consumer's
# per-token clusters poll only the producer's gather (the producer is resident before
# the PDL launch), and the box is the deployment's largest graph. 65-768 measured as
# the overlay's (max-num-seqs 192).
WIDE_TWOSHOT = {16: "65-:1"}
# Rubin wide shapes whose ``OprojUmmaRows`` runs one chunk of this many token rows
# instead of 64-row chunks, per TP on token rows (``shapes.rows_policy``): at 65-80
# rows a second 64-row chunk (up to 16 real rows) repeats the chunk's MMAs, drain,
# pushes and owner reduce after the first one's. Per token the same MMAs over the
# same K blocks and the same rounding: bitwise. 192-256 rows (k7 B24-32, k3 B48-64):
# 96-row chunks, two at 192 rows and three at 200-256 instead of three / four 64-row
# ones (axhb, 16 ranks, 93 layers, 32k, us/step: B24 -16, B28 -54, B32 -79; B17 at
# 136 rows +13, so no row below 192). Above 256 rows: 64-row chunks (TODO(tune): 96-row
# chunks at 288-2048 rows, 16 ranks, us/step; 96 divides 288 / 384 / 576 / 768 / 1152).
WIDE_CHUNK = {16: "65-80:80,192-256:96"}


# Rubin wide shapes (per TP, token rows) whose reduced-gather consumer prefers the
# largest shared-memory carve-out, as CONSUMER_CARVEOUT at 32 / 64 rows: its CTAs need
# ~22 KB, and at the driver default the MoE front's big CTAs launched behind it cannot
# share its SMs, so the front only preloads as consumer CTAs exit. A launch attribute:
# bitwise.
WIDE_CONSUMER_CARVEOUT: dict[int, str] = {16: ""}


def wide_chunk(tp, shape):
    return rows_policy(WIDE_CHUNK.get(tp, ""), shape, OprojUmmaRows.CHUNK)


class OprojMailbox:
    """Sentinel-armed multicast mailbox; defaults to [parity, TP, 64, 7168] BF16.
    `multicast=False`: a peer-store mailbox (`handle.buffer_ptrs` only, `mc`
    0), which spends no NVLink multicast object."""

    def __init__(self, group, device, tp, rank, shape=None, multicast=True):
        self.tp, self.rank = tp, rank
        shape = (2, tp, 64, 7168) if shape is None else shape
        self.buffer = symm_mem.empty(shape, dtype=torch.bfloat16, device=device)
        if multicast:
            self.handle, self.mc = multicast_rendezvous(
                self.buffer, group, "Kimi K3 o-projection mailbox"
            )
        else:
            self.handle, self.mc = peer_rendezvous(self.buffer, group), 0
        if multicast and not self.mc:  # slot() offsets this address
            raise RuntimeError(
                "Kimi K3 specialized o-projection needs multicast memory"
            )
        self.buffer.view(torch.int32).fill_(-0x80000000)
        torch.accelerator.synchronize(device)
        torch.distributed.barrier(group=group)

    def slot(self, parity):
        return self.buffer[parity], self.mc + parity * self.buffer[0].numel() * 2


# Two-shot all-reduce batches per TP (2-/4-node GB300, 32 MLA layers, us/layer, max over
# ranks, multicast vs two-shot: TP8 B16 8.85/11.40, B32 10.63/11.32, B64 18.06/13.18;
# TP16 B16 9.78/12.28, B32 14.96/13.05, B64 28.06/14.07). TP8 keeps multicast up to 40
# rows (eight requests at k = 4): decode-step A/B at 131K context, per token, -2.9% /
# -0.6% at 35 / 40 rows.
TWOSHOT = {8: "41-64:1", 16: "17-64:1"}


def fused_schedule(tp, batch, mla, device):
    """TP16 B<=8 fuses producer and consumer (MLA layers below B5 keep them split). On
    Rubin (compute capability 10.7) the split pair wins below B5 (4-GPU component bench,
    other ranks' slots pre-filled, us/call B1/B2/B4 fused 5.85/6.37/6.75 vs split
    5.62/5.89/6.53), but in 16-rank serving at B8 the split consumer ends 0.40 us later
    per KDA layer and 0.24 us later per MLA layer behind the real KdaSplit predecessor
    (+33 us/step), so B5-8 stay fused."""
    if tp != 16 or batch > 8 or (mla and batch < 5):
        return False
    return batch >= 5 or torch.cuda.get_device_capability(device) != (10, 7)


# Rubin (compute capability 10.7) fused o-projection batches per TP whose producer
# copies x to shared memory once per CTA (``OprojFused(x_shared=True)``) instead of
# 16 warps x 112 CTAs re-reading the same 12 KB from L2. 1-GPU in-proj stand-in ->
# KdaSplit -> o-proj -> MoE front proxy (the other ranks' partials landing 1.6 us
# after this rank's), us/layer: B8 35.10 -> 34.08, B5 32.27 -> 31.72.
SHARED_X = {16: "5-8:1"}


def shared_x(tp, batch, device):
    if torch.cuda.get_device_capability(device) != (10, 7):
        return False
    return bool(batch_table(SHARED_X.get(tp, "")).get(batch))


# Rubin (compute capability 10.7) fused o-projection batches per TP that, behind
# KdaHead (``after_head``), launch a copy of the kernel with an explicit preferred
# shared-memory carve-out of 0 (prefer L1) instead of the driver default. The executed
# configuration is the same (64 KiB) and the outputs are bitwise identical, but behind
# a grid in the 228 KiB configuration (KdaHead: 96 x 227 KiB) the default-preference
# o-projection is placed late: 1-GPU component behind a 96 x 227 KiB predecessor 5.89
# -> 3.78 us/call; KdaHead -> o-proj -> MoE front layer proxy 39.85 -> 36.41 us/layer
# (with both L2 prefetches 40.98 -> 39.04). Behind small-SMEM predecessors (DcpValue,
# KdaSplit-like) it does not help, and with a 16-CTA-cluster one it costs 0.47 us, so
# only the KdaHead path takes it. 90-100 % lose: they leave L1 smaller than the 98 KB
# of weights each CTA loads into registers.
PREFER_L1 = {16: "8:1"}


def prefer_l1(tp, batch, device):
    if torch.cuda.get_device_capability(device) != (10, 7):
        return False
    return bool(batch_table(PREFER_L1.get(tp, "")).get(batch))


# Rubin (compute capability 10.7) fused o-projection batches per TP whose kernel
# fences its multicast publish (``OprojFused(drain=True)``) off the critical path. A
# grid that issued NVLink stores and never fenced them delays its PDL dependents'
# release by ~0.2 us (the grid-end flush; 1-GPU microbenchmark, 96-112 CTAs x 1 KB of
# multimem stores 0.3-2 us before the end: dependent released 0.90-0.96 us after the
# last CTA exit vs 0.73-0.75 without the stores or with a fence after them). Bitwise
# identical.
DRAIN = {16: "8:1"}


def drain(tp, batch, device):
    if torch.cuda.get_device_capability(device) != (10, 7):
        return False
    return bool(batch_table(DRAIN.get(tp, "")).get(batch))


# Rubin (compute capability 10.7) one-shot batches per TP (B<=8 fused, 9-16 split)
# whose consumer reloads every rank slot each poll pass and leaves the poll on a warp
# vote (``OprojConsumer(vote=True)``). Bitwise. 9-16: 4 ranks + 12 emulated, M16
# one-shot pair us/call 7.14 -> 7.02 (with ONESHOT_RING below 6.83 -> 6.70).
OPROJ_VOTE = {16: "1-16:1"}


def oproj_vote(tp, batch, device):
    if torch.cuda.get_device_capability(device) != (10, 7):
        return False
    return bool(batch_table(OPROJ_VOTE.get(tp, "")).get(batch))


# Per compute capability, batches per TP of consumers (fused and split) whose
# post-exchange totals are formed by every warp and shuffled (``OprojConsumer``
# ``warp_push``) instead of stored for a CTA barrier. Bitwise. Rubin TP16 8-16 rows:
# the served Rubin tuning (`tuning.VERSION`, formerly K31CH_OPROJ_WARP_PUSH).
WARP_PUSH: dict[tuple[int, int], dict[int, str]] = {(10, 7): {16: "8-16:1"}}


def oproj_warp_push(tp, batch, device):
    table = device_rows(WARP_PUSH, device, {})
    return bool(batch_table(table.get(tp, "")).get(batch))


def compile_oproj_l1(*args, **options):
    """`compile_oproj(*args)` (a fused kind) as a separate kernel with the preferred
    carve-out 0 (the attribute is per function, so not the cached shared one)."""
    code = compile_oproj(*args, fresh=True, **options)
    prepare_shared_carveout(code, torch.cuda.current_device(), 0)
    return code


compile_oproj_l1 = cache(compile_oproj_l1)


# Rubin (compute capability 10.7) two-shot batches per TP whose column owners poll
# their TP receive slots with every load in flight (``OprojConsumer(batched=True)``)
# instead of one dependent round trip per slot. Bitwise identical.
TWOSHOT_BATCHED = {8: "33-64:1", 16: "17-64:1"}


def twoshot_batched(tp, batch, device):
    if torch.cuda.get_device_capability(device) != (10, 7):
        return False
    return bool(batch_table(TWOSHOT_BATCHED.get(tp, "")).get(batch))


# Rubin (compute capability 10.7) two-shot batches per TP whose consumer prefers the
# largest shared-memory carve-out (100 %): its CTAs need only ~22 KB, and at the driver
# default (132 KiB executed) the MoE front's ~170 KB CTAs (``MoeFrontTmem64``, launched
# behind it) cannot share an SM with them, so the front only becomes resident as
# consumer CTAs exit and streams its weights after its PDL wait. At 228 KiB both fit
# and the front preloads beside the consumer. The consumer itself is unchanged
# (4 GPUs, M64, executed 132 -> 228 KiB checked with nsys: pair 11.90 / 11.69 vs
# 11.58 / 11.76 us/call, consumer alone 6.96 / 7.00 / 6.99 vs 6.83 / 6.73 / 6.98);
# 1-GPU front proxy behind a consumer-shaped predecessor: -1.5 us per MoE layer.
# M32 too (16 ranks, 32-layer proxy, same nodes, median us/step 64 -> 32+64, graph
# shas equal: k7 B4 2781.4 -> 2741.0, k3 B8 2732.4 -> 2706.1).
# TP16 17-40: the served Rubin tuning (`tuning.VERSION`, formerly
# K31CH_CONSUMER_CARVEOUT=17-40:100).
CONSUMER_CARVEOUT = {8: "32:100,64:100", 16: "17-40:100,64:100"}


def consumer_carveout(tp, batch, device):
    """The consumer's preferred carve-out (percent) at this batch, or None."""
    if torch.cuda.get_device_capability(device) != (10, 7):
        return None
    return batch_table(CONSUMER_CARVEOUT.get(tp, "")).get(batch)


# Rubin (compute capability 10.7) split (one- and two-shot) batches per TP whose
# producer gets a preferred shared-memory carve-out (percent). Without one, the driver
# runs the 123-160 KB producer (N 16-40) at the 328 KiB configuration, where two CTAs
# fit on an SM. At 80 it runs at 196 KiB, one CTA per SM, as the M64 producer already
# does. Same kernel, bitwise. 1 GPU, real KDA chain, producer behind its predecessor,
# us to the consumer's PDL-wait return / chain graph us per iteration:
# - M32 behind the q4 fold verify: 13.35 -> 11.70 / 36.94 -> 36.86 (nsys: producer
#   6.53 -> 4.59 us);
# - M32 behind KdaSplit (q8): 13.97 -> 13.37 / 38.45 -> 38.52;
# - M24: 14.48 -> 14.43 / 39.81 -> 39.64;
# - M40: 15.55 -> 14.85 / 39.83 -> 39.80.
# 4 ranks + 12 emulated, pair us/call: one-shot M16 (ONESHOT_RING) 6.93 -> 6.56.
PRODUCER_CARVEOUT = {8: "9-40:80", 16: "9-40:80"}


def producer_carveout(tp, batch, device):
    """The split producer's preferred carve-out (percent) at this batch, or None."""
    if torch.cuda.get_device_capability(device) != (10, 7):
        return None
    return batch_table(PRODUCER_CARVEOUT.get(tp, "")).get(batch)


# Rubin (compute capability 10.7) two-shot batches per TP whose producer CTAs also
# reduce this rank's owned columns and multicast the gather (``OprojUmma(reduce=True)``)
# instead of the consumer's owner threads: the producer's 112 CTAs are resident from
# the start, while ~250 of the consumer's 448 CTAs are only placed as producer CTAs
# exit and then run their AttnRes prologue first. Same reduction, bitwise. 16 ranks,
# producer + consumer pair, us/call (max over ranks): B64 13.57 -> 12.57, B32 12.48
# -> 11.55 (with RESIDENT_RING + X_MULTICAST 4: 12.01 / 11.25).
PRODUCER_REDUCE = {16: "17-64:1"}


def producer_reduce(tp, batch, device):
    if torch.cuda.get_device_capability(device) != (10, 7):
        return False
    return bool(batch_table(PRODUCER_REDUCE.get(tp, "")).get(batch))


# Rubin (compute capability 10.7) two-shot batches per TP whose tcgen05 producer holds
# every K block in its ring (``OprojUmma(resident=True)``: all weights before the PDL
# wait, no stage reuse) and, at ``X_MULTICAST`` batches, whose clusters of that many
# CTAs share x by TMA multicast (each CTA reads 1 / size of x from L2). Same MMAs,
# bitwise. 16 ranks, with PRODUCER_REDUCE, us/call: B64 12.57 -> 12.33 (resident) ->
# 12.01 (multicast 4); B32 11.55 -> 11.55 -> 11.25.
RESIDENT_RING = {16: "17-64:1"}
X_MULTICAST = {16: "17-64:4"}
# Rubin (compute capability 10.7) one-shot split batches per TP (9-16 rows at TP16)
# whose tcgen05 producer takes the same resident ring and x multicast (value: the
# cluster size; N 16 holds 8-row x slices at 2). Same MMAs, bitwise. 4 ranks + 12
# emulated, M16 one-shot pair us/call 7.14 -> 6.83 (with OPROJ_VOTE at 9-16: 6.70).
ONESHOT_RING = {16: "9-16:2"}


def producer_ring(tp, batch, device):
    """(resident, x multicast cluster size) of the two-shot producer at `batch`."""
    if torch.cuda.get_device_capability(device) != (10, 7):
        return False, 1
    resident = bool(batch_table(RESIDENT_RING.get(tp, "")).get(batch))
    xmc = batch_table(X_MULTICAST.get(tp, "")).get(batch, 1) if resident else 1
    n = (batch + 7) // 8 * 8
    return resident, xmc if n % (8 * xmc) == 0 else 1


def oneshot_ring(tp, batch, device):
    """(resident, x multicast cluster size) of the one-shot split producer."""
    if torch.cuda.get_device_capability(device) != (10, 7):
        return False, 1
    xmc = batch_table(ONESHOT_RING.get(tp, "")).get(batch)
    if not xmc:
        return False, 1
    n = (batch + 7) // 8 * 8
    return True, xmc if n % (8 * xmc) == 0 else 1


def twoshot_batches(tp):
    table = batch_table(TWOSHOT.get(tp, ""))
    return {batch for batch, on in table.items() if on}


# VLLM_KIMI_K3_LOW_LATENCY_DECODE=1: TP8 verify batches of 17-24 rows take the
# tcgen05 engine, as 25-40 rows do. Not bit-identical to the grouped mma.sync engine
# (another order of the K partial sums). Opt-in; default off.
OPU17 = envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE


# VLLM_KIMI_K3_LOW_LATENCY_DECODE=1: TP8 consumers of 33-36 rows (seven requests at k
# = 4) poll with four groups, summing every rank in rank order as one group does (the
# same bits); measured faster in A/B (layer chain microbenchmark: input projection ->
# core -> o-projection and all-reduce) at 35 rows, slower at 40. Default off.
G4 = {8: "33-36:1"} if envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE else {}


def ordered_groups(batch, tp):
    return bool(batch_table(G4.get(tp, "")).get(batch, 0))


def engine(batch, tp):
    """Producer engine above B8 (GB300): grouped mma.sync for TP8 up to B24, else
    tcgen05. TP8 verify steps at k = 4, decode-step A/B at 131K context, per token:
    mma.sync -2.3% at 20 rows (four requests), +2.1% at 25-30 rows."""
    default = "mma" if tp == 8 and batch <= (16 if OPU17 else 24) else "umma"
    return default


def producer(
    k, batch, tp, mla, twoshot=False, kind=None, reduce=False, resident=False, xmc=1
):
    """B<=8: one mma.sync pass, TP8 stages 8 (MLA 4) of 12 K blocks per warp. Above
    B8 (`kind` overrides `engine`): the tcgen05 engine, or 2-tile warps over 8 K
    parts in 16-token groups, TP8 staging 2 of 6 K blocks per warp."""
    if batch <= 8:
        staged = 0 if tp == 16 else 4 if mla else 8
        return OprojProducer(k, staged_blocks=staged, twoshot=twoshot)
    if (kind or engine(batch, tp)) == "umma":
        return OprojUmma(k, twoshot=twoshot, reduce=reduce, resident=resident, xmc=xmc)
    grouped = dict(rows=2, group_tiles=2, twoshot=twoshot)
    return OprojProducer(k, staged_blocks=0 if tp == 16 else 2, **grouped)


def compile_oproj(
    kind,
    k,
    batch,
    tp,
    nb,
    has_delta,
    mla,
    front=False,
    cap=64,
    twoshot=False,
    x_shared=False,
    polled_x=False,
    drain=False,
    batched=False,
    reduced=False,
    resident=False,
    xmc=1,
    vote=False,
    chunk=64,
    warp_push=False,
    lamport=False,
    ahead=0,
    fresh=False,
):
    """Producer, consumer or fused kernel over a [TP, cap, 7168] parity view;
    `front`: the consumer also publishes x_moe [1, 4, 7168] and the epoch hint.
    `twoshot`: the two-shot pair (arguments as `TwoShot.views`). `x_shared`:
    the Rubin fused producer (`shared_x`); `polled_x`: it polls x (True: MLA
    layers, mla.dcp.POLLED_OUTPUT; "half": behind KdaHead, kda.head.POLLED_OUT);
    `drain`: it fences its multicast publish (`DRAIN`); `batched`: the
    two-shot consumer's owners poll with every load in flight (`TWOSHOT_BATCHED`);
    `reduced`: the two-shot producer reduces the owned columns
    (`PRODUCER_REDUCE`); `resident`: the tcgen05 producer holds every K block
    (`RESIDENT_RING`); `xmc`: its clusters multicast x (`X_MULTICAST`);
    `vote`: the B<=8 consumer's poll (`OPROJ_VOTE`); `chunk`: the wide
    producer's token rows per chunk (`WIDE_CHUNK`); `ahead`: the fused kernel
    also stores the next layer's AttnRes statistics into [ahead, 7168] / [ahead, 2]
    FP32 rows (after the AttnRes rows: next norm, next query, the two rows, next eps).
    Each kind is cached on the arguments it reads, so layers that differ only in the
    others share one compiled kernel; `fresh` (fused only): an uncached compile."""
    if kind == "producer_owners":  # row-sharded AttnRes: the row owners' slots
        return _compile_owners_producer(k, batch, tp, cap)
    if kind == "consumer_owners":  # this rank's rows: TP slots in rank order
        return _compile_owners_consumer(tp, nb, has_delta, cap)
    if kind.startswith("producer") and batch > OPROJ_ROWS:  # wide: OprojUmmaRows
        return _compile_wide_producer(k, batch, tp, cap, chunk)
    if kind.startswith("producer"):  # producer_mma / producer_umma: engine A/B
        return _compile_producer(
            kind, k, batch, tp, mla, cap, twoshot, reduced, resident, xmc
        )
    if kind == "consumer":  # B64: one 128-thread group per CTA polls every rank
        groups = 4 if batch <= 32 and not twoshot else 1
        # VLLM_KIMI_K3_LOW_LATENCY_DECODE (upstream, TP8 only): rank-ordered groups.
        ordered = not twoshot and ordered_groups(batch, tp)
        if ordered:
            groups = 4
        options = (batched, reduced, vote, warp_push, lamport, ordered)
        return _compile_consumer(
            tp, nb, has_delta, front, cap, twoshot, groups, *options
        )
    fused = _compile_fused.__wrapped__ if fresh else _compile_fused
    options = (x_shared, polled_x, drain, vote, warp_push, lamport)
    return fused(k, batch, tp, nb, has_delta, front, cap, ahead, *options)


def _box(tp, cap, twoshot):
    return fake((1 if twoshot else tp, cap, 7168), (cap * 7168, 7168, 1))


def _peers(tp, cap):
    return fake((tp, cap, 7168 // tp)), fake((tp,), None, torch.int64)


def _rows(front):
    row, weight = dynamic_fake(2), fake((7168,), (1,))
    xmoe = fake((1, 4, 7168), (4 * 7168, 7168, 1)) if front else None
    hints = fake((224,), (1,), torch.int32) if front else None
    eps = cutlass.Float32(1e-6)
    return (row, dynamic_fake(3), weight, weight, weight, row, xmoe, hints, eps, eps)


def _operands(batch, k):
    return fake((batch, k), (k, 1)), fake((7168, k), (k, 1))


@cache
def _compile_owners_producer(k, batch, tp, cap):
    owners = fake((tp, cap, 7168))  # cap: rows per owner
    kernel = OprojUmmaRows(k, owners=True)
    tail = (owners, _peers(tp, cap)[1], cutlass.Int32(0), cutlass.Int64(0))
    return cute.compile(kernel, *_operands(batch, k), *tail, make_fake_stream())


@cache
def _compile_owners_consumer(tp, nb, has_delta, cap):
    kernel = OprojConsumer(nb, groups=1, has_delta=has_delta, out_mc=True)
    tail = (cutlass.Int64(0), cutlass.Int32(0))
    box = _box(tp, cap, False)
    return cute.compile(kernel, box, *_rows(False), *tail, make_fake_stream())


@cache
def _compile_wide_producer(k, batch, tp, cap, chunk):
    recv, peers = _peers(tp, cap)
    mc, slot = cutlass.Int64(0), cutlass.Int32(0)
    tail = (recv, peers, slot, _box(tp, cap, True), mc, mc)  # gather, mc, x's map
    kernel = OprojUmmaRows(k, chunk=chunk)
    return cute.compile(kernel, *_operands(batch, k), *tail, make_fake_stream())


@cache
def _compile_producer(kind, k, batch, tp, mla, cap, twoshot, reduced, resident, xmc):
    kernel = producer(
        k, batch, tp, mla, twoshot, kind[9:] or None, reduced, resident, xmc
    )
    mc, slot = cutlass.Int64(0), cutlass.Int32(0)
    if twoshot:
        tail = (*_peers(tp, cap), slot)
    else:
        tail = (_box(tp, cap, twoshot), mc, slot)
    tail += (_box(tp, cap, True), mc) if reduced else ()  # the gather and its mc
    tail += (mc,) if xmc > 1 else ()  # x's tensor map (device address)
    return cute.compile(kernel, *_operands(batch, k), *tail, make_fake_stream())


@cache
def _compile_consumer(
    tp, nb, has_delta, front, cap, twoshot, groups, batched, reduced, vote,
    warp_push, lamport, ordered=False,
):  # fmt: skip
    options = dict(has_delta=has_delta, batched=batched, reduced=reduced, vote=vote)
    options.update(warp_push=warp_push, lamport=lamport, ordered=ordered)
    kernel = OprojConsumer(nb, groups=groups, twoshot=twoshot, **options)
    extra = (_peers(tp, cap)[0], cutlass.Int64(0), cutlass.Int32(0)) if twoshot else ()
    box = _box(tp, cap, twoshot)
    return cute.compile(kernel, box, *_rows(front), *extra, make_fake_stream())


@cache
def _compile_fused(
    k, batch, tp, nb, has_delta, front, cap, ahead, x_shared, polled_x, drain, vote,
    warp_push, lamport,
):  # fmt: skip
    options = dict(has_delta=has_delta, ahead=ahead > 0, x_shared=x_shared)
    options.update(polled_x=polled_x, drain=drain, vote=vote, warp_push=warp_push)
    kernel = OprojFused(nb, lamport=lamport, **options)
    rows = _rows(front)
    if ahead:
        weight, eps = fake((7168,), (1,)), cutlass.Float32(1e-6)
        stats = (fake((ahead, n), None, torch.float32) for n in (7168, 2))
        rows += (weight, weight, *stats, eps)
    box, mc, slot = _box(tp, cap, False), cutlass.Int64(0), cutlass.Int32(0)
    x, w = _operands(batch, k)
    return cute.compile(kernel, x, w, box, mc, slot, *rows, make_fake_stream())


class PreparedOproj:
    """One decoder layer's o-projection + all-reduce + post-attention AttnRes.
    `polled`: fused x_shared batches whose x is DcpValue's Lamport output
    (mla.dcp.POLLED_OUTPUT), or, with `after_head`, KdaHead's polled output
    (kda.head.POLLED_OUT); `run(..., polled=True)` selects those kernels."""

    def __init__(
        self, decoder, mailbox, batches, mla, front=None, twoshot=None, polled=(),
        head_polled=(), x_buffer=None, sharded=None,
    ):  # fmt: skip
        weight = decoder.self_attn.o_proj.weight
        norm, out_norm = decoder.mlp_res_norm, decoder.post_attention_layernorm
        weights = (norm.weight, decoder.mlp_res_proj.weight.squeeze(0), out_norm.weight)
        self.views = tuple(to_cute(w.reshape(-1)) for w in weights)
        self.eps = tuple(cutlass.Float32(n.variance_epsilon) for n in (norm, out_norm))
        parity, rank = decoder.layer_idx % 2, cutlass.Int32(mailbox.rank)
        local_box, mc = mailbox.slot(parity)
        self.device, self.box = weight.device, to_cute(local_box)
        self.head = (self.box, cutlass.Int64(mc), rank)
        self.twoshot: Any = None
        if twoshot is not None:
            recv, peers, gather, gather_mc = twoshot.views(parity)
            recv = to_cute(recv)
            self.twoshot = (
                (recv, to_cute(peers), rank),
                to_cute(gather),
                (recv, cutlass.Int64(gather_mc), rank),
            )
        self.wview, tp, k = to_cute(weight), mailbox.tp, weight.shape[1]
        nb = decoder.prev_valid_blocks + decoder.is_block_write_layer
        delta = not decoder.is_block_write_layer
        self.front = None if front is None else (*map(to_cute, front[:2]), front[2])
        # Wide batches (``choose``): OprojUmmaRows + the reduced-gather consumer over
        # a two-shot box holding ``x_buffer``'s rows (the deployment's largest graph).
        self.wide: dict[int, tuple] = {}
        self.owners: dict[int, tuple] = {}  # row-sharded wide batches
        wide = [b for b in batches if b > OPROJ_ROWS]
        if wide:
            cap = x_buffer.shape[0] if x_buffer is not None else 0
            if twoshot is None or tp != 16 or cap < max(wide):
                raise ValueError(f"o-projection batches above {OPROJ_ROWS}: {wide}")
            self.wide_box = box = twoshot.rows_box(cap)
            recv, peers, gather, gather_mc = box.views(parity)
            recv, peers, gather = to_cute(recv), to_cute(peers), to_cute(gather)
            gather_mc = cutlass.Int64(gather_mc)
            for b in wide:
                rows = x_buffer[:b]
                # x tiles {64 K, chunk rows}, over whole chunks where x_buffer holds
                # them: the rows past b load in bounds and are never pushed (a partial
                # last tile costs the producer +2.5-3.3 us at M65-80, gemm64); kept
                # alive here.
                chunk = wide_chunk(tp, Shape(b))
                tile = min(-(-b // chunk) * chunk, cap)
                tma = weight_map(x_buffer[:tile], chunk)
                address = cutlass.Int64(tma.data_ptr())
                shape = (k, b, tp, nb, delta, mla, False, cap, True)
                codes = (  # the producer reduces; the consumer only polls the gather
                    compile_oproj("producer", *shape, chunk=chunk),
                    compile_oproj("consumer", *shape, False, False, False, False, True),
                )
                carve = rows_policy(WIDE_CONSUMER_CARVEOUT.get(tp, ""), Shape(b), None)
                if carve is not None:  # every layer's wide consumer at this batch
                    prepare_shared_carveout(codes[1], self.device.index, carve)
                head = (recv, peers, rank, gather, gather_mc, address)
                tail = (recv, gather_mc, rank)
                self.wide[b] = codes, head, gather, tail, rows, tma
            # Row-sharded batches (``sharded`` = (batches, attn_res.sharded.ShardBox)):
            # the producer pushes each token's rows to its row owner, whose consumer
            # sums the TP slots in rank order (one-shot: the same sums and rounding as
            # the column owners'), runs the AttnRes on its rows and multicasts them into
            # gather box 0; ``GatherRows`` copies every row into ``out``.
            for b in wide if sharded is not None and sharded[1] is not None else ():
                if b not in sharded[0]:
                    continue
                shard = sharded[1]
                shape = (k, b, tp, nb, delta, mla, False, shard.per_cap)
                codes = (
                    compile_oproj("producer_owners", *shape),
                    compile_oproj("consumer_owners", *shape),
                )
                address = self.wide[b][-1].data_ptr()  # x's map
                owners = to_cute(shard.owners.buffer)
                head = (
                    owners,
                    to_cute(shard.owner_peers),
                    rank,
                    cutlass.Int64(address),
                )
                self.owners[b] = codes, head, owners, shard
            batches = [b for b in batches if b <= OPROJ_ROWS]
        self.codes, self.twoshots = {}, twoshot_batches(tp) if self.twoshot else set()
        self.reduced: set[int] = set()  # two-shot batches reduced by the producer
        # X_MULTICAST batches: (x rows, the x tensor map) of ``x_buffer`` [:batch]
        self.xmaps: dict[int, tuple] = {}
        self.after_head: dict[int, tuple] = {}  # codes behind KdaHead (``PREFER_L1``)
        self.polled: dict[int, tuple] = {}  # codes polling x (``polled``)
        self.head_polled: dict[int, tuple] = {}  # behind KdaHead, polling its x
        # ``enable_lamport``: fused codes -> (compile, args, options) to rebuild them
        # with the Lamport output; their Lamport twins; the Lamport buffer's storage.
        self.fused_made: dict[int, tuple] = {}
        self.lamport: dict[int, tuple] = {}
        self.lamport_storage = None
        # Fused batches' (compile_oproj arguments, options), and the fused codes that
        # also compute the next layer's AttnRes statistics (``bind_ahead``).
        self.fused_args: dict[int, tuple] = {}
        self.ahead: dict[int, Any] = {}
        self.ahead_views: tuple = ()

        def made(codes, compile_fn, *args, **options):
            self.fused_made[id(codes)] = (codes, compile_fn, args, options)
            return codes

        for b in batches:
            publish = front is not None and b in front[2]
            fused = fused_schedule(tp, b, mla, self.device)
            kinds = ("fused",) if fused else ("producer", "consumer")
            twoshot = b in self.twoshots and not fused
            shape = (k, b, tp, nb, delta, mla)
            staged_x = fused and shared_x(tp, b, self.device)
            fence = fused and drain(tp, b, self.device)
            tail = (64, twoshot, staged_x, False, fence)
            batched = twoshot and twoshot_batched(tp, b, self.device)
            reduced = twoshot and producer_reduce(tp, b, self.device)
            if reduced:
                self.reduced.add(b)
            resident, xmc = (0, 1)
            if twoshot:
                resident, xmc = producer_ring(tp, b, self.device)
            elif not fused:
                resident, xmc = oneshot_ring(tp, b, self.device)
            if xmc > 1 and x_buffer is None:
                xmc = 1
            if xmc > 1:
                rows = x_buffer[:b]
                tma = weight_map(rows, (b + 7) // 8 * 8 // xmc)  # kept alive here
                self.xmaps[b] = rows, tma, cutlass.Int64(tma.data_ptr())
            vote = oproj_vote(tp, b, self.device) and not twoshot
            push = oproj_warp_push(tp, b, self.device)
            wp = dict(warp_push=True) if push else {}
            fused_args = ("fused", *shape, publish, *tail, False, reduced, False, 1)
            fused_args += (vote,)
            self.codes[b] = tuple(
                compile_oproj(
                    kind,
                    *shape,
                    publish and kind != "producer",
                    *tail,
                    batched and kind == "consumer",
                    reduced,
                    resident and kind == "producer",
                    xmc if kind == "producer" else 1,
                    vote and kind != "producer",
                    **(wp if kind != "producer" else {}),
                )
                for kind in kinds
            )
            if fused:
                made(self.codes[b], compile_oproj, *fused_args, **wp)
                self.fused_args[b] = fused_args, wp
            extra = (False, False, False, 1, vote)  # batched, reduced, resident, xmc
            carve = consumer_carveout(tp, b, self.device) if twoshot else None
            if carve is not None:  # every layer's consumer at this batch: one function
                prepare_shared_carveout(self.codes[b][1], self.device.index, carve)
            carve = None if fused else producer_carveout(tp, b, self.device)
            if carve is not None:  # likewise every layer's producer
                prepare_shared_carveout(self.codes[b][0], self.device.index, carve)
            if fused and not mla and prefer_l1(tp, b, self.device):
                args = ("fused", *shape, publish, 64, twoshot, staged_x, False, fence)
                self.after_head[b] = (compile_oproj_l1(*args, *extra, **wp),)
                made(self.after_head[b], compile_oproj_l1, *args, *extra, **wp)
                if staged_x and b in head_polled:
                    args = (*args[:-2], "half", fence)
                    self.head_polled[b] = (compile_oproj_l1(*args, *extra, **wp),)
                    made(self.head_polled[b], compile_oproj_l1, *args, *extra, **wp)
            if fused and staged_x and b in polled:
                args = ("fused", *shape, publish, 64, twoshot, staged_x, True, fence)
                self.polled[b] = (compile_oproj(*args, *extra, **wp),)
                made(self.polled[b], compile_oproj, *args, *extra, **wp)

    def bind_ahead(self, target, mixture, scal, rows):
        """The fused `rows` also compute `target`'s AttnRes statistics into
        `mixture` [cap, 7168] / `scal` [cap, 2] FP32; `target` must read the
        saved blocks of this kernel's AttnRes. Rows that may run another fused variant
        (behind KdaHead, polling x, the Lamport output) are left out, so every launch
        at a bound row stores the statistics. Returns the rows bound."""
        norm, query = target.self_attention_res_norm, target.self_attention_res_proj
        weights = (to_cute(w.reshape(-1)) for w in (norm.weight, query.weight))
        stats = to_cute(mixture), to_cute(scal)
        eps = cutlass.Float32(norm.variance_epsilon)
        self.ahead_views = (*weights, *stats, eps)
        cap = mixture.shape[0]
        variants = (self.after_head, self.polled, self.head_polled)
        for b in sorted(rows):
            if b not in self.fused_args or b > cap or any(b in v for v in variants):
                continue
            args, options = self.fused_args[b]
            if args[4] == 0:  # nb: no saved blocks, no statistics
                continue
            if self.lamport_storage is not None and id(self.codes[b]) in self.lamport:
                continue
            self.ahead[b] = compile_oproj(*args, **options, ahead=cap)
        return tuple(sorted(self.ahead))

    def enable_lamport(self, batches, storage):
        """`moe.front.WS_XPOLL`: `out` rows inside `storage` (the runtime's
        Lamport x buffer) are written by Lamport twins of the fused kernels at
        `batches`. Returns the batches served (fused batches only)."""
        served = set()
        for b in batches:
            if b in self.ahead:  # (no Lamport twin of the statistics kernels)
                continue
            pool = [self.codes.get(b), self.after_head.get(b), self.head_polled.get(b)]
            pool.append(self.polled.get(b))
            pool = [c for c in pool if c is not None and id(c) in self.fused_made]
            if not pool:
                continue
            for codes in pool:
                if id(codes) not in self.lamport:
                    _, compile_fn, args, options = self.fused_made[id(codes)]
                    twin = compile_fn(*args, **options, lamport=True)
                    self.lamport[id(codes)] = (twin,)
            served.add(b)
        self.lamport_storage = storage.untyped_storage().data_ptr()
        return served

    def run(self, local, prefix, blocks, out, after_head=False, polled=False):
        batch, s = local.shape[0], stream(self.device)
        lamport = (
            self.lamport_storage is not None
            and out.untyped_storage().data_ptr() == self.lamport_storage
        )
        if batch in self.wide:
            if lamport:
                raise RuntimeError(f"o-projection B{batch}: no Lamport kernel")
            return self.run_wide(local, prefix, blocks, out, s)
        codes, x = self.codes[batch], to_cute(local)
        if after_head:
            codes = self.after_head.get(batch, codes)
        if polled:
            codes = (self.head_polled if after_head else self.polled)[batch]
        if lamport:  # the fused kernel's Lamport twin
            if id(codes) not in self.lamport:
                raise RuntimeError(f"o-projection B{batch}: no Lamport kernel")
            codes = self.lamport[id(codes)]
        front = (None, None)
        if self.front is not None and batch in self.front[2]:
            front = self.front[:2]
        rows = (dynamic_view(prefix), dynamic_view(blocks), *self.views)
        rows += (dynamic_view(out), *front, *self.eps, s)
        if batch in self.ahead and not (after_head or polled or lamport):
            stats = (*rows[:-1], *self.ahead_views, s)
            self.ahead[batch](x, self.wview, *self.head, *stats)
        elif len(codes) == 1:
            codes[0](x, self.wview, *self.head, *rows)
        elif batch in self.twoshots:
            head, gather, tail = self.twoshot
            extra = (gather, tail[1]) if batch in self.reduced else ()
            if batch in self.xmaps:
                mapped, _, address = self.xmaps[batch]
                if local.data_ptr() != mapped.data_ptr():
                    raise RuntimeError("o-proj x multicast: x is not the mapped buffer")
                extra += (address,)
            codes[0](x, self.wview, *head, *extra, s)
            codes[1](gather, *rows[:-1], *tail, s)
        else:
            extra = ()
            if batch in self.xmaps:
                mapped, _, address = self.xmaps[batch]
                if local.data_ptr() != mapped.data_ptr():
                    raise RuntimeError("o-proj x multicast: x is not the mapped buffer")
                extra = (address,)
            codes[0](x, self.wview, *self.head, *extra, s)
            codes[1](self.box, *rows)
        return out, prefix, blocks

    def run_wide(self, local, prefix, blocks, out, s):
        codes, head, gather, tail, mapped, _ = self.wide[local.shape[0]]
        if local.data_ptr() != mapped.data_ptr():
            raise RuntimeError("wide o-projection: x is not the mapped buffer")
        if local.shape[0] in self.owners:
            return self.run_owned(local, prefix, blocks, out, s)
        rows = (dynamic_view(prefix), dynamic_view(blocks), *self.views)
        rows += (dynamic_view(out), None, None, *self.eps)
        codes[0](to_cute(local), self.wview, *head, s)
        codes[1](gather, *rows, *tail, s)
        return out, prefix, blocks

    def run_owned(self, local, prefix, blocks, out, s):
        """Row-sharded: rows pushed to their owners, this rank's rows reduced and
        AttnRes'd into gather box 0, then every row gathered into `out`."""
        codes, head, owners, shard = self.owners[local.shape[0]]
        rows_total = local.shape[0]
        first, count = owned(rows_total, shard.tp, shard.rank)
        codes[0](to_cute(local), self.wview, *head, s)
        if count:
            mine = slice(first, first + count)
            views = (dynamic_view(prefix[mine]), dynamic_view(blocks[mine]))
            rows = (*views, *self.views, views[0], None, None, *self.eps)
            mc = cutlass.Int64(shard.gathers[0].mc)
            codes[1](owners, *rows, mc, cutlass.Int32(first), s)
        gather = compile_gather(rows_total, shard.cap, self.device.index)
        gather(to_cute(shard.gathers[0].buffer), to_cute(out), s)
        return out, prefix, blocks


def choose(shape, ctx):
    """The fused o-projection (+ exchange + AttnRes) for a captured decode shape (the
    runtime's family hook), or None: the attention runs the stock o-projection, its
    all-reduce and the unfused AttnRes (seam S3). A Choice above 64 rows makes the
    runtime prepare `PreparedOproj` at that shape: on Rubin the `WIDE_TWOSHOT`
    shapes run `OprojUmmaRows` + the reduced-gather consumer (`.wide`)."""
    if shape.rows <= OPROJ_ROWS:
        return Choice(Path.GENERIC)
    if ctx.arch != "rubin" or not rows_policy(WIDE_TWOSHOT.get(ctx.tp, ""), shape, 0):
        return None
    chunk = wide_chunk(ctx.tp, shape)
    return Choice(Path.GENERIC, ("rows", chunk), f"two-shot, {chunk}-row chunks")
