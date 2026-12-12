# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepared seven-CTA AttnRes consumers for ordinary or Lamport mailbox input."""

from functools import cache
from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream

from ...shapes import Choice, Path, Shape, rows_policy
from ..common.host import (
    architecture,
    check_registers,
    dynamic_fake,
    dynamic_view,
    fake,
    kernel_registers,
    prepare_shared_carveout,
    stream,
    to_cute,
)
from ..common.policy import batch_table
from .kernel import ClusterAttnRes
from .sharded import compile_gather, owned

# Devices with more SMs than GB300's 152 (Rubin): the AttnRes stores the updated prefix
# row (and its aux copies and saved block) before its second cluster exchange instead
# of after it, so fewer of its stores are outstanding when its grid completes and the
# PDL successor is released. Same values and order per address. They also spread each
# cluster exchange's DSMEM pushes over one thread per (value, peer) (``spread_push``;
# same values; 4 real ranks, us/layer: KdaHead next -0.01..-0.02, in-proj -0.04).
# One-token clusters there also form the totals of the exchanges after the delta lands
# in every warp (``ClusterAttnRes(warp_push=True)``): no totals barrier. Bitwise.
STORES_FIRST_SMS = 152
# Rubin: register budgets (per thread) of the vote-polled (``poll_warp``) variants by
# block count: the LSU-poll variants' allocation, where the vote alone takes more (6
# blocks without a write: 88). The in-projection after an AttnRes loads its CTAs
# beside the AttnRes CTAs, and a larger AttnRes allocation delays them (16 ranks, B8
# serving, 88 instead of 80 registers: MLA in-projection 59% early instead of 100%,
# KDA 88%; +14.8 / +6.1 us/step). A variant over its budget is compiled again with a
# launch bound (``ClusterAttnRes.min_blocks``; same code, no spills) and checked.
RUBIN_VOTE_REGISTERS = {6: 80}
# Wide rows (TP16 Rubin, the wide MoE tail's output ring: the post-tail AttnRes site)
# whose AttnRes runs ``rows.ClusterAttnResRows`` with this many tokens per 7-CTA
# cluster instead of one: ~181 one-token clusters are resident on Rubin, so above that
# many rows the second wave repeats the loads and both cluster exchanges after the
# delta landed. Per token the same arithmetic, sums and roundings: bitwise. 16 ranks
# (axhb-sw3, mirrored, 93 layers, 32k), us/step: B28 (224 rows) -138, B32 -165; the
# AttnRes after the up projection 7.7 -> 5.9 us at B32 (nsys). On one GPU it is equal
# or slower (the second wave there costs ~1 us), and at 129-192 rows ~0. Above 256
# rows one token per cluster (several waves, correct at any rows). TODO(tune): 16 ranks,
# 2 / 3 / 4 tokens per cluster at 384-2048 rows (ceil(rows / 181)).
ROWS_TOKENS: dict = {"*": "193-256:2"}


def rows_tokens(rows):
    return rows_policy(ROWS_TOKENS, Shape(rows), 1)


# Rows whose AttnRes reads its saved-block statistics (logits, softmax maximum and
# exponent sum, FP32 mixture) precomputed by the previous layer's fused o-projection
# while that kernel waits for its input (``oproj.consumer`` ahead group), per
# (TP size, DCP size). runtime.decode applies it to KDA layers that follow a KDA
# layer and read one of the ATTN_STATS_BLOCKS saved-block counts (those whose
# o-projection with the statistics keeps the stock kernel's register allocation);
# other pairs, rows and layers keep the in-kernel statistics. Chosen by an
# end-to-end A/B at c = 1 (TP16 + DCP16, DSpark k = 7: 8 rows) and a one-GPU
# kernel-chain benchmark at 5 and 8 rows; other (TP, DCP) pairs were not measured.
# The outputs are bit-identical either way.
ATTN_STATS = {(16, 16): "5-8:1"}
ATTN_STATS_BLOCKS = {(16, 16): "2-5:1,7-8:1"}


def statistics_rows(tp, dcp):
    """The rows (ATTN_STATS) that take the precomputed statistics at (tp, dcp)."""
    table = batch_table(ATTN_STATS.get((tp, dcp), ""))
    return frozenset(b for b, on in table.items() if on)


def statistics_blocks(tp, dcp):
    """The saved-block counts (ATTN_STATS_BLOCKS) that may take them at (tp, dcp)."""
    table = batch_table(ATTN_STATS_BLOCKS.get((tp, dcp), ""))
    return frozenset(n for n, on in table.items() if on)


@cache
def compile_consumer(
    nb, delta, write, final, slots, cap, arch, aux=False, sanitize=False, carveout=None,
    stores_first=False, spread_push=False, poll_warp=False, min_blocks=0, out_mc=False,
    tokens=1, rearm=False, stats=0,
):  # fmt: skip
    """`carveout` only keys the cache: consumers with a preferred carve-out get their
    own function (the attribute is per function). `tokens` > 1: the token-batched
    `ClusterAttnResRows` (`ROWS_TOKENS`). `stats`: the precomputed variant over
    [stats, 7168] / [stats, 2] FP32 rows."""
    row, weight, eps = dynamic_fake(2), fake((7168,), (1,)), cutlass.Float32(1e-6)
    source = fake((slots, cap, 7168), (cap * 7168, 7168, 1)) if slots else row
    options = dict(
        slots=slots, has_delta=delta, write=write, final=final, sanitize=sanitize,
        stores_first=stores_first, spread_push=spread_push, poll_warp=poll_warp,
        min_blocks=min_blocks, out_mc=out_mc,
    )  # fmt: skip
    if rearm:  # WS_XPOLL: (the previous MoE layer's x buffer, 16-byte words)
        options["rearm"] = True
    kernel: ClusterAttnRes
    if tokens > 1:
        assert not stats, "token-batched AttnRes reads no precomputed statistics"
        from .rows import ClusterAttnResRows

        kernel = ClusterAttnResRows(nb, tokens=tokens, **options)
    else:
        # Rubin (`spread_push`): the post-delta exchanges run `warp_push` (bitwise).
        kernel = ClusterAttnRes(
            nb, warp_push=spread_push, precomputed=stats > 0, **options
        )
    args: tuple = (source, row, dynamic_fake(3), weight, weight, weight, row, eps, eps)
    if stats:
        args += (fake((stats, 7168), None, torch.float32),)
        args += (fake((stats, 2), None, torch.float32),)
    # The updated prefix row, also stored to an aux stream (row-sharded: multicast).
    args += (cutlass.Int64(0) if out_mc else row,) * aux
    args += (cutlass.Int64(0), cutlass.Int32(0)) if out_mc else ()
    args += (cutlass.Int64(0), cutlass.Int32(0)) if rearm else ()
    return cute.compile(kernel, *args, make_fake_stream(), options=f"--gpu-arch={arch}")


class PreparedAttnRes:
    """Ordinary-input code plus the Lamport variant of its bound mailbox ring.
    `carveout`: a preferred shared-memory carve-out (percent) for its launches; 100
    lets a big-smem PDL successor become resident on this kernel's SMs while it runs
    (the default carve-out of this small-smem kernel blocks it). `ring_only`: only
    the decode ring's codes (`bind_ring`) take it, the others (plain, wide rows,
    row-sharded) keep the default."""

    def __init__(self, weights, key, eps, carveout=None, ring_only=False):
        self.device = weights[0].device
        self.views = tuple(to_cute(w.reshape(-1)) for w in weights)
        self.key, self.eps = key, tuple(map(cutlass.Float32, eps))
        self.sanitize = False
        self.carveout, self.ring_only = carveout, ring_only
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.stores_first = self.spread_push = sms > STORES_FIRST_SMS
        # Rubin: the Lamport delta poll exits by a warp vote (``ClusterAttnRes``).
        self.poll_warp = sms > STORES_FIRST_SMS
        self.code = self._compile(0, 0)
        self.ring: Any = None
        self.ring_rows: Any = None  # wide batches' ring (``bind_ring_rows``)
        self.rows_codes: dict = {}  # ROWS_TOKENS: tokens -> (code, aux code or None)
        self.aux: Any = None
        self.shard: Any = None  # row-sharded batches (`bind_sharded`)
        self.xrearm: Any = None  # WS_XPOLL (`bind_rearm`)
        self.stats: Any = None  # precomputed statistics (`bind_statistics`)
        # Ring codes that read the precomputed statistics and also re-arm the WS_XPOLL
        # x rows (index 1: ring, 3: ring + aux), and the statistics rows' capacity.
        self.stats_rearm: list = [None] * 4
        self.stats_cap = 0

    def _compile(
        self, slots, cap, aux=False, out_mc=False, tokens=1, ring=False, rearm=False,
        stats=0,
    ):  # fmt: skip
        arch = architecture(self.device)
        sanitize = self.sanitize and slots > 1
        first, spread = self.stores_first, self.spread_push
        vote = self.poll_warp and slots > 0
        carveout = None if self.ring_only and not ring else self.carveout
        shape = (*self.key, slots, cap, arch, aux, sanitize, carveout)
        shape += (first, spread)
        tail = (out_mc, tokens, rearm, stats)
        code = compile_consumer(*shape, vote, 0, *tail)
        # The register budget keeps one-token CTAs resident beside the in-projection;
        # the token-batched variant has a fraction of their CTAs.
        budget = RUBIN_VOTE_REGISTERS.get(self.key[0]) if vote and tokens == 1 else None
        if budget and kernel_registers(code, self.device.index) > budget:
            blocks = 64 * 1024 // (128 * budget)
            code = compile_consumer(*shape, vote, blocks, *tail)
            what = f"AttnRes ({self.key[0]} blocks, vote poll)"
            check_registers(code, self.device.index, budget, what)
        if carveout is None:
            return code
        return prepare_shared_carveout(code, self.device.index, carveout)

    @classmethod
    def for_target(
        cls, target, *, final=False, has_delta=True, carveout=None, ring_only=False
    ):
        if final:
            norm, query = target.output_attn_res_norm, target.output_attn_res_proj
            output, nb, write = target.norm, target.num_attn_res_blocks, -1
        else:
            norm = target.self_attention_res_norm
            query, output = target.self_attention_res_proj, target.input_layernorm
            nb = target.prev_valid_blocks
            write = target.block_write_idx if target.is_block_write_layer else -1
        weights = (norm.weight, query.weight, output.weight)
        eps = (norm.variance_epsilon, output.variance_epsilon)
        return cls(weights, (nb, has_delta, write, final), eps, carveout, ring_only)

    @classmethod
    def for_post(cls, decoder):
        """The AttnRes after the attention's o-projection (the stock decoder layer's
        `_post_attn_norm`), for steps whose o-projection runs unfused: the delta is
        the reduced o-projection output; a block-write layer starts a new block: the
        kernel (no delta) takes that output as the new prefix and stores it."""
        write = decoder.is_block_write_layer
        norm, query = decoder.mlp_res_norm, decoder.mlp_res_proj
        output = decoder.post_attention_layernorm
        weights = (norm.weight, query.weight, output.weight)
        eps = (norm.variance_epsilon, output.variance_epsilon)
        key = (decoder.prev_valid_blocks + write, not write, -1, False)
        return cls(weights, key, eps)

    def bind_ring(self, mailbox, *, sanitize=False):
        """Lamport input: sum the [slots, capacity, 7168] mailbox rows, then re-arm.
        `sanitize`: the sum maps -0 to +0 (`ClusterAttnRes`)."""
        shape = tuple(mailbox.shape[:2])
        self.sanitize = sanitize
        self.ring = self._compile(*shape, ring=True), to_cute(mailbox), shape

    def bind_ring_rows(self, mailbox):
        """The wide batches' Lamport input ring [slots, cap > 64, 7168] (the wide MoE
        tail's output); `run_ring` reads it for batches above the bound ring's cap."""
        slots, cap = shape = tuple(mailbox.shape[:2])
        self.ring_rows = self._compile(slots, cap), to_cute(mailbox), shape
        tokens = {t for t in batch_table(ROWS_TOKENS.get("*", "")).values() if t > 1}
        self.rows_codes = {
            t: (self._compile(slots, cap, tokens=t), None) for t in tokens
        }

    def bind_aux(self):
        """Variants that also store the updated prefix rows (a stock aux stream)."""
        ring = rows = None
        if self.ring is not None:
            slots, cap = self.ring[2]
            ring = self._compile(slots, cap, True, ring=True)
        if self.ring_rows is not None:
            slots, cap = self.ring_rows[2]
            rows = self._compile(slots, cap, True)
            self.rows_codes = {
                t: (code, self._compile(slots, cap, True, tokens=t))
                for t, (code, _) in self.rows_codes.items()
            }
        self.aux = self._compile(0, 0, True), ring, rows

    def bind_rearm(self, buffer, batches):
        """`moe.front.WS_XPOLL` `batches`: the ring launches also re-arm the rows of
        `buffer` (the previous MoE layer's Lamport x rows) at entry. Bind after
        `bind_ring` and `bind_aux`."""
        slots, cap = self.ring[2]
        codes = (self._compile(slots, cap, ring=True, rearm=True), None)
        if self.aux is not None:
            codes = (codes[0], self._compile(slots, cap, True, ring=True, rearm=True))
        where = cutlass.Int64(buffer.data_ptr())
        self.xrearm = where, frozenset(batches), codes
        self._bind_rearm_statistics()

    def bind_sharded(self, box, batches, rank, tp):
        """Row-sharded `batches` (`attn_res.sharded`): this rank runs the AttnRes on
        its own rows only (plain delta, or the wide MoE tail's row-owner ring
        `box.ring`) and multicasts their outputs into every rank's gather box 1 (aux
        rows: box 2), which `GatherRows` copies into the plain rows. Bind after the
        rings and `bind_aux`."""
        aux = self.aux is not None
        codes = {
            (s, a): self._compile(s, box.per_cap if s else 0, a, out_mc=True)
            for s in (0, 1)
            for a in ((False, True) if aux else (False,))
        }
        self.shard = box, frozenset(batches), rank, tp, codes

    def run_owned(self, source, prefix, blocks, out, aux):
        """Row-sharded: this rank's rows of the AttnRes (`source`: the plain delta
        rows, or None for the row-owner ring), multicast, then every row gathered."""
        box, _, rank, tp, codes = self.shard
        rows, s = prefix.shape[0], stream(self.device)
        first, count = owned(rows, tp, rank)
        if count:
            mine = slice(first, first + count)
            code = codes[(int(source is None), aux is not None)]
            if source is None:
                view = to_cute(box.ring.buffer)
            else:
                view = dynamic_view(source[mine])
            local = map(dynamic_view, (prefix[mine], blocks[mine], prefix[mine]))
            prefix_v, blocks_v, dummy = local
            extra = () if aux is None else (cutlass.Int64(box.gathers[2].mc),)
            extra += (cutlass.Int64(box.gathers[1].mc), cutlass.Int32(first))
            args = *self.views, dummy, *self.eps, *extra
            code(view, prefix_v, blocks_v, *args, s)
        gather = compile_gather(rows, box.cap, self.device.index)
        gather(to_cute(box.gathers[1].buffer), to_cute(out), s)
        if aux is not None:
            gather(to_cute(box.gathers[2].buffer), to_cute(aux), s)
        return out

    def sharded(self, rows):
        return self.shard is not None and rows in self.shard[1]

    def bind_statistics(self, mixture, scal, rows):
        """`rows` run the precomputed variants of the bound codes (ordinary, ring,
        aux), reading the statistics from `mixture` [cap, 7168] and `scal`
        [cap, 2] FP32, which the previous kernel that computes them fills. Bind after
        the rings and `bind_aux`."""
        cap = mixture.shape[0]
        slots, ring_cap = (0, 0) if self.ring is None else self.ring[2]
        codes = [self._compile(0, 0, stats=cap), None, None, None]
        if self.ring is not None:
            codes[1] = self._compile(slots, ring_cap, ring=True, stats=cap)
        if self.aux is not None:
            codes[2] = self._compile(0, 0, True, stats=cap)
            if self.ring is not None:
                codes[3] = self._compile(slots, ring_cap, True, ring=True, stats=cap)
        views = to_cute(mixture), to_cute(scal)
        self.stats = frozenset(rows), codes, views
        self.stats_cap = cap
        self._bind_rearm_statistics()

    def _bind_rearm_statistics(self):
        """Rows both bound to precomputed statistics and to the WS_XPOLL re-arm: the
        ring codes doing both (either binder may come first)."""
        if self.stats is None or self.xrearm is None:
            return
        if not self.stats[0] & self.xrearm[1]:
            return
        slots, ring_cap = self.ring[2]
        codes = self.stats_rearm
        options = dict(ring=True, rearm=True, stats=self.stats_cap)
        codes[1] = self._compile(slots, ring_cap, **options)
        if self.aux is not None:
            codes[3] = self._compile(slots, ring_cap, True, **options)

    def _variant(self, code, index, rows):
        """`code`, or its precomputed variant (`codes[index]`) and statistics."""
        if self.stats is None or rows not in self.stats[0]:
            return code, ()
        return self.stats[1][index], self.stats[2]

    def run_ring(self, prefix, blocks, out, aux=None):
        rows = prefix.shape[0]
        if self.sharded(rows):
            return self.run_owned(None, prefix, blocks, out, aux)
        # (no tuned ring: an NVFP4 MoE layer's wide tail serves every batch)
        if self.ring is None or rows > self.ring[2][1]:  # rings re-arm what they read
            if self.ring_rows is None or rows > self.ring_rows[2][1]:
                raise ValueError(f"AttnRes ring input of {rows} rows: no ring holds it")
            code = self.ring_rows[0] if aux is None else self.aux[2]
            batched = self.rows_codes.get(rows_tokens(rows))
            if batched is not None:
                code = batched[0] if aux is None else batched[1]
            return self._launch(code, self.ring_rows[1], prefix, blocks, out, aux)
        code = self.ring[0] if aux is None else self.aux[1]
        code, stats = self._variant(code, 1 if aux is None else 3, rows)
        if self.xrearm is not None and rows in self.xrearm[1]:
            where, _, codes = self.xrearm
            index = 1 if aux is None else 3
            code = codes[0] if aux is None else codes[1]
            if stats:  # the re-arming variant of the precomputed code
                code = self.stats_rearm[index]
            words = cutlass.Int32(rows * 7168 * 2 // 16)
            tail = (where, words)
            return self._launch(
                code, self.ring[1], prefix, blocks, out, aux, stats, tail
            )
        return self._launch(code, self.ring[1], prefix, blocks, out, aux, stats)

    def run(self, delta, prefix, blocks, out, aux=None):
        if self.sharded(prefix.shape[0]):
            return self.run_owned(delta, prefix, blocks, out, aux)
        code = self.code if aux is None else self.aux[0]
        code, stats = self._variant(code, 0 if aux is None else 2, prefix.shape[0])
        source = dynamic_view(delta)
        return self._launch(code, source, prefix, blocks, out, aux, stats)

    def _launch(self, code, source, prefix, blocks, out, aux=None, stats=(), tail=()):
        rows = (prefix, blocks, out) + (() if aux is None else (aux,))
        prefix, blocks, view, *aux = map(dynamic_view, rows)
        args = *self.views, view, *self.eps, *stats, *aux, *tail
        code(source, prefix, blocks, *args, stream(self.device))
        return out


# Wide verify shapes whose AttnRes state is row-sharded over the TP ranks (rows by q,
# "*": any): each rank runs every AttnRes on its own ceil(M / TP) rows and owns those
# prefix / block rows; the plain full rows of the layer inputs are gathered for the
# rest of the step. The runtime also requires the fused wide o-projection and the wide
# MoE tail at the shape (``runtime.decode.SpecializedDecode.sharded``). Empty: at
# 256 rows the owner kernel + gather costs what the full-rows kernel does (TP16
# geometry, us: nb 2 5.4 -> 5.9, nb 4 5.2 -> 5.4, nb 8 6.7 -> 5.6) and the post-tail
# site pays one more hop; it pays from 384 rows.
SHARDED: dict = {"*": ""}
# Wide verify shapes whose AttnRes sites run the stock op (``runtime.seams
# .StockAttnRes``: the stock forward's own kernel) instead of ClusterAttnRes (one
# 7-CTA cluster per token, 181 clusters per wave), rows by q ("*": any). Above 256
# rows ClusterAttnRes needs three or more waves: 16 ranks, k7 B64 (M512), the
# 32-layer proxy, exposed us per layer pair, ClusterAttnRes 27.7 vs stock 21.5,
# growing with depth. Up to 256 rows it wins (1 GPU, cold HBM:
# M64-128 by 0.7-2.5 us per call at every block count, M256 at four
# blocks or more), except M192 at six or more blocks (a second wave: +0.9-1.3 us).
# Empty (max-num-seqs 192): above 256 rows the sites after a wide MoE tail are its ring
# consumer (ClusterAttnRes) anyway, so the stock op served only the head / dense / final
# sites there (and, before runtime.decode skipped pre-consumed sites, ran a second time
# on the ring consumer's output). ClusterAttnRes serves any rows: its clusters poll only
# rows earlier kernels publish (the tail's output ring, the fused o-projection's
# gather), so later waves never block a producer. From 384 rows the stock op serves the
# head / dense / final sites again: there ClusterAttnRes loses at every block count
# (VR200, 1 GPU, full rows, us ClusterAttnRes vs stock: nb 2 384 9.5 vs 8.9, 1024 17.2
# vs 12.8, 2048 34.2 vs 20.5; nb 4 768 16.0 vs 13.9, 2048 38.2 vs 26.1; nb 8 384 13.0
# vs 12.0, 2048 57.7 vs 37.4; 1 GPU microbenchmark) and up to 256 rows it wins
# (0.79-0.96x). TODO(tune): 16 ranks, the head / dense / final sites in the step at
# 384-2048 rows (stock vs SHARDED from 384 rows).
STOCK_ROWS: dict = {"*": "384-:1"}


def choose(shape, ctx):
    """The AttnRes of a wide decode shape (the runtime's family hook): row-sharded
    owners (GENERIC "sharded"), the stock op (STOCK), or ClusterAttnRes on every row
    (GENERIC "plain")."""
    if ctx.arch == "rubin" and rows_policy(SHARDED, shape, default=0):
        return Choice(Path.GENERIC, ("rows", "sharded"), "sharded")
    if rows_policy(STOCK_ROWS, shape, default=0):
        return Choice(Path.STOCK, "stock", "stock")
    return Choice(Path.GENERIC, "plain", "plain")
