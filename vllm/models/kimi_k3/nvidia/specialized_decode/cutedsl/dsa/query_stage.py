# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Query stage of a K3.1 DSA layer: MlaQuery (dsa) -> wq_b -> DsaIndex.

  MlaQuery (dsa)   the query rows (BF16 [B, 64 (padded heads), 576] for FlashMLA /
                   CuTe, per-tensor FP8 [B, H, 576] for FlashInfer), the MLA KV
                   insert and the normalized q_c rows; under DCP it also publishes
                   the query into the q mailbox
  wq_b             split-K projection of q_c -> [B, 32 * 128]
  DsaIndex         FP8 indexer query + head weights, indexer key insert

The packed projection row is [q_a 1536 | kv_a 576 | gate H*128 | wk 128 | wv 32]."""

import os
from functools import cache

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream

from vllm.utils.deep_gemm import mqa_logits_use_mx_scales

from ..common.policy import batch_table
from ..common.host import fake, prepare_shared_carveout, stream, to_cute
from ..gemm.ltpin import LtPin, pinned_rows
from ..gemm.projection import PreparedProjection, weight_map
from ..mla.query import MlaQuery
from .front import IndexFront
from .front_mma import IndexFrontMma
from .index import DIM, HEADS, DsaIndex
from .overlap import QueryNorm, QueryWait

QUERY_HEADS = 64  # FlashMLA sparse FP8 decode reads 64 or 128 query heads


def gate_columns(heads):
    return 2112, 2112 + heads * 128


# Rubin (sm_107) wq_b tactics by padded rows, measured per row bin (1 GPU, chained
# calls over cold weight copies): one K pass per CTA and a deeper ring from 33 rows
# (the 64-row token tiles re-read the weight from L2, not HBM). Above 128 rows no
# split-K tactic beats cuBLAS: those rows run torch.mm, as the stock ``wq_index``.
RUBIN_INDEX_TACTICS = {
    8: (128, 8, 3, 4),
    16: (64, 16, 2, 6),
    # 32 rows: (64, 32, 2, 6) wins chained but loses in the step (its doubled grid
    # takes SMs from the concurrent MlaQuery / QueryWait): keep one K pass.
    32: (64, 32, 1, 8),
    64: (64, 64, 1, 7),
    128: (64, 64, 1, 7),
}


# Rubin wq_b rows above the 64-row bin whose tactic is one token tile instead of
# [64, 2] 64-row tiles (``K31B9_WQB``, a batch table of tactics; "1": the measured
# 65-80 / 81-96 entries below; unset or "": none, the stock table). At 65-96 fork rows
# MlaQuery (144 CTAs x 119 KB) leaves 68 SMs and the stock 128 CTAs x 227 KB run two
# waves; one N80 / N96 tile is 64 CTAs, one wave. 1-GPU co-run (real
# weights, served launch order, real MlaQuery), QueryNorm end -> IndexerScoreFp4 end,
# stock -> single tile: M72 14.08 -> 11.17, M80 14.22 -> 11.04, M96 15.02 -> 12.24 us;
# without MlaQuery +0.2..+0.7 us (so only the fork rows). Split 1 keeps stock's K
# order: outputs bitwise equal to (64, 64, 1, 7) (real wq_b of 4 DSA layers, 72-96
# rows, 3 inputs each: 48 / 48 cases).
WQB_WIDE = {"1": "65-80:64.80.1.6,81-96:64.96.1.5"}
_WQB_ENV = os.environ.get("K31B9_WQB", "")
WQB_TABLE = batch_table(WQB_WIDE.get(_WQB_ENV, _WQB_ENV)) if _WQB_ENV else {}


def is_rubin(device):
    return torch.cuda.get_device_capability(device) == (10, 7)


# wq_b rows above the split-K table whose pinned cuBLASLt algorithm also wins in the
# TP16 decode step (the 256-row pin is faster alone but slower in the step, beside
# the concurrent MlaQuery).
INDEX_PIN_ROWS = (512,)


def index_pin(weight, batches, rubin):
    """Rubin wq_b rows in ``INDEX_PIN_ROWS`` with a pinned cuBLASLt algorithm
    (``ltpin``, measured at exactly these rows): one LtPin over them, else None (the
    other rows above 128 run torch.mm, as the stock ``wq_index``)."""
    pinned = pinned_rows("wq_b")
    rows = [b for b in batches if b in INDEX_PIN_ROWS and b in pinned] if rubin else []
    if not rows:
        return None
    return LtPin("wq_b", *weight.shape, rows, device=weight.device)


def index_policies(batches, rubin=False):
    """Split-K tactics of the replicated wq_b projection (N 4096, K 1536) per padded
    batch (GB300 us, previous / these: B1-8 4.9/2.9, B32 3.7/3.4, B64 4.9/3.9);
    wider batches run 64-row N tiles. Rubin: ``RUBIN_INDEX_TACTICS`` up to 128 rows,
    none above (``run_index``: cuBLAS)."""
    if rubin:
        tactics = RUBIN_INDEX_TACTICS
        policies = {
            b: tactics[next(n for n in tactics if b <= n)] for b in batches if b <= 128
        }
        policies.update({b: WQB_TABLE[b] for b in policies if b in WQB_TABLE})
        return policies
    tactics = {8: (128, 8, 3, 4), 16: (64, 16, 2, 6), 32: (64, 32, 1, 8)}
    tactics[64] = (64, 64, 1, 4)
    return {b: tactics[next((n for n in tactics if b <= n), 64)] for b in batches}


def compile_query(
    batch,
    heads,
    pitch,
    fakes,
    device,
    dcp=0,
    q_heads=0,
    fp8=False,
    nvfp4=False,
    overlap="serial",
    cap=64,
    release=True,
):
    """MlaQuery (dsa) of one batch of rows. ``fakes``: the fake weight and cache
    tensors (q_a norm, kv_a norm, Q_B, W_UK, the MLA cache). Under DCP the query
    also publishes into the q mailbox (``q_heads``: its padded heads). ``nvfp4``:
    the FP8 query over an nvfp4_ds_mla cache (FlashInfer prims_ts). ``cap``: the
    q mailbox rows (DcpBox.cap). ``overlap`` (overlap.MODES): "fork" and "front"
    leave the q_c rows to QueryNorm or IndexFront, and every mode but "serial" the
    mailbox poll to QueryWait.
    ``release``: launch the next kernel early (PDL)."""
    qnorm, kvnorm, qb, uk, kv = fakes
    scalar = fake((1,), (1,), torch.float32, 4)
    if fp8:
        query = fake((batch, heads, 576), (heads * 576, 576, 1), torch.uint8)
    else:
        query = fake((batch, QUERY_HEADS, 576), (QUERY_HEADS * 576, 576, 1))
    qc = fake((batch, 1536), (1536, 1))
    projected = fake((batch, pitch), (pitch, 1))
    slots = fake((batch,), (1,), torch.int64, 8)
    mla_query = MlaQuery(
        heads,
        batch,
        q_b_cp_async=heads == 12 and batch == 1,
        dsa=True,
        fp8=fp8,
        nvfp4=nvfp4,
        dcp=dcp,
        q_heads=q_heads,
        store_qc=overlap in ("serial", "wait"),
        gather=overlap == "serial",
        late=overlap in ("late", "late_front"),
        release=release,
    )
    eps = cutlass.Float32(1e-6)
    q_args = (projected, qnorm, kvnorm, qb, uk, kv, slots, scalar, scalar, eps)
    publish: tuple = ()
    if dcp:  # this parity's q mailbox (bytes), its multicast address, rank
        mailbox = fake((cap, q_heads, 576 if fp8 else 1152), None, torch.uint8)
        publish = (mailbox, cutlass.Int64(0), cutlass.Int32(0))
    s = make_fake_stream()
    kernel = cute.compile(mla_query, *q_args, query, qc, *publish, s)
    if batch > 1:
        kernel = prepare_shared_carveout(kernel, device, 100)
    return kernel


@cache
def compile_norm(batch, heads, pitch):
    """QueryNorm of one batch of rows (shared by every DSA layer: no state)."""
    return cute.compile(
        QueryNorm(heads, batch),
        fake((batch, pitch), (pitch, 1)),
        fake((1536,), (1,)),
        fake((batch, 1536), (1536, 1)),
        cutlass.Float32(1e-6),
        make_fake_stream(),
    )


# QueryWait CTAs per SM: one poll pass (at most 8 polled 16 B chunks per thread) up to
# SMs x 2048 chunks, as dsa.wide's publish-only rows. A fixed 32 CTAs took 4 serial
# passes at a DCP16 B8 mailbox (64 rows x 96 heads x 36 chunks); 1-node DSA chain
# (W4, 96 gathered heads, M64, ABBA): 55.30 -> 54.49 us/layer, outputs bitwise equal.
WAIT_CTAS_PER_SM = 1


@cache
def compile_wait(batch, heads, dcp, q_heads, fp8, cap=64, sms=148):
    """QueryWait of one batch of rows under DCP (else None; ``cap``: the q mailbox
    rows; ``sms``: the device's SMs, WAIT_CTAS_PER_SM each). Shared by every DSA
    layer: the mailbox is a launch argument."""
    if not dcp:
        return None
    q_bytes = 1 if fp8 else 2
    mailbox = fake((cap, q_heads, 576 * q_bytes), None, torch.uint8)
    ctas = WAIT_CTAS_PER_SM * sms
    wait = QueryWait(batch, dcp * heads, q_heads, q_bytes, ctas=ctas)
    return cute.compile(wait, mailbox, make_fake_stream())


# The "front" overlap mode's kernel (from the packed rows): "cluster" (front.py,
# mma.sync, at most CLUSTER_FRONT_MAX rows: it stages every row in shared memory)
# up to FRONT_MMA_FROM - 1 rows, then "mma" (front_mma.py, tcgen05, any batch).
# FRONT_KERNEL forces one (tests, benchmarks).
FRONT_MMA_FROM = 41
CLUSTER_FRONT_MAX = 64
FRONT_KERNEL: str | None = None


def front_kernel(batch):
    """The "front" mode's kernel of ``batch`` rows ("cluster" or "mma")."""
    kind = FRONT_KERNEL or ("cluster" if batch < FRONT_MMA_FROM else "mma")
    if kind == "cluster" and batch > CLUSTER_FRONT_MAX:
        raise ValueError(f"IndexFront serves at most {CLUSTER_FRONT_MAX} rows")
    return kind


def compile_front(
    batch,
    heads,
    pitch,
    wq,
    index_kv,
    device,
    normalized=False,
    early=0,
):
    """The fused index front of one batch of rows (``wq``, ``index_kv``: the
    layouts of the wq_b weight and the indexer cache): from the packed rows (q_a
    RMSNorm, wq_b, DsaIndex), or (``normalized``: IndexFrontMma only) from the q_c
    rows. Shared by every DSA layer of those layouts: the weight, cache and outputs
    are launch arguments. ``early``: IndexFront's FRONT_EARLY bits."""
    kind, mx = front_kernel(batch), mqa_logits_use_mx_scales()
    args = batch, heads, pitch, wq, index_kv, device, normalized
    return _compile_front(*args, kind, mx, early)


@cache
def _compile_front(
    batch, heads, pitch, wq, index_kv, device, normalized, kind, mx, early=0
):
    _, key = gate_columns(heads)
    wq, index_kv = fake(*wq), fake(*index_kv)
    projected = fake((batch, pitch), (pitch, 1))
    slots = fake((batch,), (1,), torch.int64, 8)
    norm = fake((DIM,), (1,), torch.float32, 4)
    q_out = fake((batch, HEADS, DIM), None, torch.uint8)
    w_out = fake((batch, HEADS), None, torch.bfloat16, 4)
    eps = cutlass.Float32(1e-6)
    tail = (norm, norm, index_kv, slots, q_out, w_out, eps, eps)
    if kind == "cluster" and not normalized:
        front = IndexFront(batch, key, key + DIM, mx=mx, early=early)
        args = (projected, fake((1536,), (1,)), wq, *tail)
    else:
        front = IndexFrontMma(
            batch,
            key,
            key + DIM,
            mx=mx,
            normalized=normalized,
            row_pitch=1536 if normalized else pitch,
        )
        rows = fake((batch, 1536), (1536, 1)) if normalized else projected
        args = (projected, rows, fake((1536,), (1,)), cutlass.Int64(0), *tail)
    kernel = cute.compile(front, *args, make_fake_stream())
    return prepare_shared_carveout(kernel, device, 100)


def compile_index(batch, heads, pitch, index_kv):
    """DsaIndex of one batch of rows into the indexer cache ``index_kv`` (fake)."""
    _, key = gate_columns(heads)
    index = DsaIndex(key, key + DIM, mx=mqa_logits_use_mx_scales())
    projected = fake((batch, pitch), (pitch, 1))
    slots = fake((batch,), (1,), torch.int64, 8)
    iq = fake((batch, HEADS * DIM), (HEADS * DIM, 1))
    norm = fake((DIM,), (1,), torch.float32, 4)
    q_out = fake((batch, HEADS, DIM), None, torch.uint8)
    w_out = fake((batch, HEADS), None, torch.bfloat16, 4)
    eps = cutlass.Float32(1e-6)
    i_args = (projected, iq, norm, norm, index_kv, slots, q_out, w_out, eps)
    return cute.compile(index, *i_args, make_fake_stream())


class QueryStage:
    """One layer's query stage. ``scratch``: the shared rows (BF16 query, q_c,
    indexer projection, FP8 indexer query, head weights); ``fp8``: a per-tensor FP8
    query (FlashInfer), whose query rows are this layer's own, over a per-tensor FP8
    cache or (``nvfp4``) an nvfp4_ds_mla one, whose rows carry their own scales."""

    def __init__(self, attention, pitches, scratch, fp8, nvfp4=False):
        wrapper = attention.mla_attn
        layer, self.indexer = wrapper.mla_attn, attention.dsa_indexer
        self.heads = layer.W_UK_T.shape[0]
        norms = wrapper.q_a_layernorm.weight, wrapper.kv_a_layernorm.weight
        self.weights: tuple = (*norms, wrapper.q_b_proj.weight, layer.W_UK_T)
        self.weights += (layer.W_UV,)
        self.device = device = layer.W_UK_T.device
        self.eps = cutlass.Float32(wrapper.q_a_layernorm.variance_epsilon)
        knorm = self.indexer.k_index_norm
        self.key_eps = cutlass.Float32(knorm.eps)
        self.key_norm = to_cute(knorm.weight, 4), to_cute(knorm.bias, 4)
        self.views = tuple(
            to_cute(w, 4 if w.dtype == torch.float32 else 16) for w in self.weights
        )
        self.unit = torch.ones(1, dtype=torch.float32, device=device)
        self.query, self.qc, self.iq, self.q_fp8, self.head_w = scratch
        # The FP8 query's inverse per-tensor scale and the KV row's scale (the
        # stock concat_and_cache_mla divides by it; FlashMLA: unused).
        self.scales = self.unit, self.unit
        if fp8:
            q_scale_inv = (1 / layer._q_scale.float()).reshape(1).to(device)
            k_scale = layer._k_scale.float().reshape(1).to(device)
            # nvfp4_ds_mla: the KV row is unscaled (prims_ts: kv_descale 1)
            self.scales = q_scale_inv, self.unit if nvfp4 else k_scale
            shape = (max(pitches), self.heads, 576)
            self.query = torch.zeros(shape, dtype=torch.uint8, device=device)
        policies = index_policies(sorted(pitches), is_rubin(device))
        wq = self.indexer.wq_index.weight
        self.index_projection = PreparedProjection(wq, policies).prepare()
        self.index_pin = index_pin(wq, sorted(pitches), is_rubin(device))
        self.wq_view = to_cute(wq)
        # The fused index front's weight TMA map (128-row boxes: one head).
        self.wq_map = weight_map(wq, 128)

    def run_query(self, kernel, projected, cache, slots, publish=()):
        """MlaQuery: query rows, the KV insert at ``slots`` and q_c (``publish``:
        the q mailbox, its multicast address and this rank, under DCP)."""
        batch, s = projected.shape[0], stream(self.device)
        qnorm, kvnorm, qb, uk, _ = self.views
        kv = to_cute(cache.view(torch.uint8))
        q_scale_inv, k_scale = (to_cute(t, 4) for t in self.scales)
        x, q_slots = to_cute(projected), to_cute(slots[:batch], 8)
        scales = q_scale_inv, k_scale, self.eps
        q_args = (x, qnorm, kvnorm, qb, uk, kv, q_slots, *scales)
        query, qc = to_cute(self.query[:batch]), to_cute(self.qc[:batch])
        kernel(*q_args, query, qc, *publish, s)

    def run_norm(self, kernel, projected):
        """QueryNorm: the q_c rows of ``projected`` (query overlap)."""
        batch, s = projected.shape[0], stream(self.device)
        qnorm = self.views[0]
        kernel(to_cute(projected), qnorm, to_cute(self.qc[:batch]), self.eps, s)

    def run_front(self, kernel, projected, index_slots, normalized=False):
        """The fused index front: the FP8 indexer query and head weights straight
        from the packed rows (``normalized``: from the q_c rows), and the key into
        the indexer cache."""
        batch, s = projected.shape[0], stream(self.device)
        rows = to_cute(self.q_fp8[:batch]), to_cute(self.head_w[:batch], 4)
        key = to_cute(self.indexer.k_cache.kv_cache), to_cute(index_slots[:batch], 8)
        x, wq = to_cute(projected), self.wq_view
        args: tuple = (x,)
        if front_kernel(batch) != "cluster" or normalized:
            args += (to_cute(self.qc[:batch]) if normalized else x,)
            wq = cutlass.Int64(self.wq_map.data_ptr())
        args += (self.views[0], wq, *self.key_norm, *key, *rows)
        kernel(*args, self.eps, self.key_eps, s)

    def run_index(self, kernel, projected, index_slots):
        """wq_b, then the FP8 indexer query and head weights and the key into the
        indexer cache."""
        batch = projected.shape[0]
        proj = self.index_projection  # (the SP decode swaps in a DecodeProjection)
        if isinstance(proj, PreparedProjection) and batch not in proj.kernels:
            # no split-K tactic at these rows (Rubin > 128): the pinned cuBLASLt
            # algorithm where measured, else cuBLAS, as stock
            wq, qc, iq = self.indexer.wq_index.weight, self.qc[:batch], self.iq[:batch]
            if self.index_pin is not None and batch in self.index_pin.plans:
                self.index_pin.run(wq, qc, iq)
            else:
                torch.mm(qc, wq.t(), out=iq)
        else:
            iq = proj.run(self.qc[:batch], self.iq[:batch])
        rows = to_cute(self.q_fp8[:batch]), to_cute(self.head_w[:batch], 4)
        key = to_cute(self.indexer.k_cache.kv_cache), to_cute(index_slots[:batch], 8)
        s = stream(self.device)
        x = to_cute(projected)
        kernel(x, to_cute(iq), *self.key_norm, *key, *rows, self.key_eps, s)
