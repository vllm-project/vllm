# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepared DSA core (Kimi K3.1 sparse MLA layers): the orchestration of one layer's
stages over the packed MLA cache and the indexer cache (64-entry pages):

  query stage      MlaQuery (dsa) -> wq_b -> DsaIndex (query_stage.py)
  indexer stage    TP on FlashInfer: the fused decode indexer (indexer.py: scores,
                   exact top-k and the physical rows in two PDL-chained kernels;
                   BF16 logits, or FP32 with FP32 head weights: select2.py);
                   DCP with the #63 merge: its scorer and local top-N select
                   feed the merge (indexer_stage.py); else the stock decode
                   scoring and top-k (indexer_stage.py)
  sparse core      FlashInfer sparse MLA on a per-tensor FP8 cache (attn_fi.py:
                   trtllm-gen or prims_ts per batch, called directly into the value
                   stage's rows), else FlashMLA sparse on fp8_ds_mla (attn_ds.py)
  MlaValue         W_UV and the sigmoid gate of the BF16 latent

Query overlap (overlap.py, per batch of rows): the indexer path needs only q_c, so
QueryNorm writes it (or IndexFront fuses it with wq_b and DsaIndex, front.py) on the
main stream while MlaQuery (and, under DCP, the q mailbox poll) runs on a side
stream that the main stream joins before the sparse core; or (TP, "late") MlaQuery
runs on the main stream right after the fused indexer's select, beside it.

Under DCP (= TP, dcp_stage.py) each rank's cache holds 1 / DCP of every context: the
query and DsaIndex insert only the owned slots, the query publishes its heads into
every rank's q mailbox, the indexer merges the ranks' local top-k into global token
ids, which are filtered to this rank's slots (on FlashInfer with the #63 merge: into
this rank's slots directly) for the sparse decode of every rank's gathered heads, and
DcpValue merges this rank's heads by LSE.

The packed projection row is [q_a 1536 | kv_a 576 | gate H*128 | wk 128 | wv 32]."""

import math
from functools import cache, partial
from typing import Any

import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream

import vllm.envs as envs

from ..common.host import fake, layout, stream, to_cute
from ..common.policy import tp16_low_latency
from ..mla.dcp import PROJECTED
from ..mla.prepared import pad_requests
from ..mla.query import bf16_dsa_exchange
from ..mla.query_wide import fi_heads
from ..mla.value import MlaGate, MlaValue, value_bmm
from .attn_ds import flashmla_core, flashmla_dcp_core
from .attn_fi import (
    FI_DCP_AB,
    FlashInferCore,
    dsa_on_flashinfer,
    fi_dcp_override,
    fi_kernels,
    kernel_for,
)
from .attn_sparse import TCS_SHARE_ROWS, compile_sparse, run_sparse, sparse_for
from .dcp_stage import (
    compile_dcp_value,
    local_slots,
    projected_rows,
    publish_args,
    run_value,
)
from .indexer import PAGE as INDEX_PAGE
from .indexer import MAX_REQUESTS as FUSED_MAX_REQUESTS
from .indexer import FusedIndexer
from .indexer import reserve as reserve_fused_indexer
from .indexer import static_unsupported as fused_indexer_static_unsupported
from .indexer import supports as fused_indexer_unsupported
from .indexer_stage import IndexerStage
from .overlap import (
    FRONT,
    LATE,
    MODES,
    NORM,
    QUERY_OVERLAP_UNFUSED,
    QW_CTAS,
    overlap_for,
    query_after_front,
    side_stream,
)
from .qkv_dump import QkvDump
from .query_stage import (
    QUERY_HEADS,
    QueryStage,
    compile_front,
    compile_index,
    compile_norm,
    compile_query,
    compile_tile_wait,
    compile_wait,
    gate_columns,
    hyb_rep_shape,
    merged_pitch,
    merged_query,
    runs_split,
)
from .topk_exchange import reserve as reserve_exchange
from .wire_wait import MAX_CAP as WIRE_MAX_CAP
from .wire_wait import prepare_wire

__all__ = [
    "QUERY_HEADS",
    "PreparedDsa",
    "compile_core",
    "dsa_on_flashinfer",
    "gate_columns",
]


# FlashInfer sparse MLA kernels that read their inputs (prims_ts: query and rows;
# trtllm-gen: the counts) before their PDL wait: the kernel before them is held.
HELD_KERNELS = ("prims_ts", "trtllm")
# On FlashInfer with a per-tensor FP8 query the fused decode indexer always runs
# (where fused_indexer_unsupported allows): at TP instead of the stock op and the
# conversion; under DCP feeding the #63 merge its scores, plus (up to one row per
# SM, FusedIndexer.packs) its local top-N select as B' rows. The exact merge
# re-reads a saturated rank's logits (more than N of a row's global top-k), so it
# always gets the DeepGEMM-layout logits, unmodified until it returns; the B' rows
# meet its producer contract (bit-exact #63's pack of the exact local top-N, ties
# to the lowest key: test_fused_indexer_dcp).
# serial query overlap: the fused index front from MlaQuery's q_c rows
# (IndexFrontMma, normalized) instead of the split-K wq_b and DsaIndex, up to this
# many rows (0: never). Under fork it measured no gain (QueryNorm stays a launch);
# under DCP8 wait it lost 1-8 us (it would wait on MlaQuery's q mailbox poll).
FUSED_INDEX = 64
# TP on the MXFP4 indexer cache: the fused indexer serves layers whose verify steps
# take at most this many tokens per request. At q = 8 its scorer holds one TMEM
# accumulator (MMA and epilogue serialize) and DeepGEMM's MXFP4 logits with the
# stock top-k win at every batch (GB300, q8, us per layer fused / stock: 32K R1 /
# R4 / R16 / R64 23.5 / 20.1, 33.9 / 28.1, 77.1 / 60.2, 304 / 240; 128K R1 / R4 /
# R16 / R64 38.0 / 28.6, 82.9 / 57.5, 271 / 202, 1079 / 941), while at q = 7 the
# fused one wins everywhere (32K R4 / R16 / R64 22.5 / 27.1, 33.0 / 56.0, 102 /
# 180; 128K 37.7 / 55.5, 80.0 / 180, 284 / 582). Under DCP the fused scorer and
# local select stay at q = 8 (R4 / R16 within 5%, 32K R64 23.9 / 34.2).
# The q = 8 scorer with the split epilogue (score_epilogue: one accumulator, two
# epilogue warpgroups) lets the fused indexer serve q = 8 at TP too.
FUSED_TP_MAX_Q = 8
# VLLM_KIMI_K3_LOW_LATENCY_DECODE=1: from this many rows the forked QueryWait polls
# the q mailbox on every SM instead of 32 CTAs. Beside the indexer its 32 CTAs end
# after the top-k merge at these widths, so the sparse decode waits on the poll;
# only the launch shape changes.
QUERY_WAIT_WIDE_FROM = 80 if envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE else 1 << 30


@cache
def compile_core(
    batch,
    heads,
    pitch,
    specs,
    device,
    q=1,
    dcp=0,
    q_heads=0,
    sms=148,
    fp8=False,
    lse_base_e=True,
    nvfp4=False,
    overlap="serial",
    partials="bf16",
    cap=64,
    release=True,
    pushed=False,
    query_pdl=True,
    w_dtype=torch.bfloat16,
    rep=False,
    ax08_default=False,
    pair_merge=False,
    parallel_index=False,
    early_rope=False,
    strip_uk=False,
    verify_pair=False,
):
    """CuTe kernels (query, index, value) of one batch of rows (`q` per request).
    `specs`: the layouts of the weights, the MLA cache and the indexer cache.
    Under DCP (`dcp`: its size, `q_heads`: the gathered query's padded heads,
    `cap`: the DcpBox rows) the query also publishes into the q mailbox and the
    value is DcpValue. `fp8`: a per-tensor FP8 query [B, H, 576] and cache, and
    the value reads FlashInfer's [B, H, 512] latent (under DCP: an FP8 q mailbox,
    and an LSE in base e if
    `lse_base_e`, else base 2). `nvfp4`: that FP8 query over an nvfp4_ds_mla
    cache (FlashInfer prims_ts). `overlap`: the query overlap mode (overlap.py).
    `partials`: the DcpBox's partial rows. `release`: the query launches the
    next kernel early (PDL). `pushed`: DcpValue only merges (the sparse decode
    pushes the rows, attn_sparse). `query_pdl`: the query launches with PDL.
    `w_dtype`: the indexer head weights' dtype (FP32 for FP32 indexer logits)."""
    qnorm, kvnorm, qb, uk, uv, kv, index_kv = (
        fake(shape, stride, dtype, 4 if dtype == torch.float32 else 16)
        for shape, stride, dtype in specs
    )
    query_heads = fi_heads(heads) if fp8 else QUERY_HEADS
    with torch.accelerator.device_index(device):
        fakes = qnorm, kvnorm, qb, uk, kv
        query_kernel = compile_query(
            batch,
            heads,
            pitch,
            fakes,
            device,
            dcp,
            q_heads,
            fp8,
            nvfp4=nvfp4,
            overlap=overlap,
            cap=cap,
            release=release,
            pdl=query_pdl,
            early_rope_q=q if early_rope else 0,
            strip_uk=strip_uk,
            verify_pair=verify_pair,
            rep=rep,
        )
        iq_pitch = merged_pitch(heads) if merged_query(heads, batch, dcp, fp8) else 0
        index_kernel = compile_index(
            batch,
            heads,
            pitch,
            index_kv,
            w_dtype,
            iq_pitch=iq_pitch,
            parallel=parallel_index,
        )
        if dcp:
            args = heads, dcp, batch, specs[4], pitch, device, sms, q, q_heads
            value_kernel = compile_dcp_value(
                *args,
                fp8,
                lse_base_e,
                partials,
                cap,
                pushed,
                ax08_default=ax08_default,
                pair_merge=pair_merge,
            )
        else:
            latent = fake((batch, heads, 512), (query_heads * 512, 512, 1))
            gate = fake((batch, heads * 128), (pitch, 1))
            lengths = fake((batch // q,), (1,), torch.int32, 4)
            output = fake((batch, heads * 128), (heads * 128, 1))
            if fp8 and value_bmm(heads, batch):  # W_UV bmm, then MlaGate
                values = fake((heads, batch, 128), (batch * 128, 128, 1))
                gated = MlaGate(heads, batch, q)
                v_args: tuple = (values, gate, lengths, output, make_fake_stream())
                value_kernel = cute.compile(gated, *v_args)
            else:
                value = MlaValue(heads, batch, q)
                v_args = (latent, uv, gate, lengths, output, make_fake_stream())
                value_kernel = cute.compile(value, *v_args)
    return query_kernel, index_kernel, value_kernel


@cache
def value_rows(device, rows, heads):
    """The W_UV bmm's value rows [H * rows * 128] BF16 of the wide TP / TP1 value
    projection (mla.value.value_bmm), shared by every DSA layer of a device."""
    return torch.empty(heads * rows * 128, dtype=torch.bfloat16, device=device)


def kv_cache_blocks():
    """The 64-token blocks the KV cache holds, if known before it is allocated (a
    num_gpu_blocks override, or a cache already sized): a request's context fits in
    it, so it bounds the fused indexer's logits with the longest context. None if
    unknown (the KV cache is sized after the specialized decode is built)."""
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    if config is None:
        return None
    cache = config.cache_config
    blocks = cache.num_gpu_blocks or cache.num_gpu_blocks_override
    if not blocks or not cache.block_size:
        return None
    return -(-blocks * cache.block_size // INDEX_PAGE)


class PreparedDsa:
    """One K3.1 DSA layer. `attention`: the KimiK3DSAAttention; `pitches`: the
    packed projection pitch per batch; `scratch`: the shared rows (dsa_scratch),
    whose head weights' dtype is the indexer logits' (FP32 or BF16); `queries`:
    the query lengths q (1 + the draft length under DSpark verify) prepared for
    every batch divisible by q;
    `kernels`: the FlashInfer sparse MLA kernels to pick from per batch (default:
    attn_fi.fi_kernels); `prims_ts_rows`: the prims_ts plans' row capacities
    (default: every batch on its own plan);
    `overlap`: a query overlap mode or "rows:mode" table (overlap.QUERY_OVERLAP).
    """

    def __init__(
        self,
        attention,
        pitches,
        scratch,
        *,
        queries=(1,),
        dcp=None,
        parity=0,
        kernels=None,
        overlap=None,
        prims_ts_rows=None,
        ax08_default=False,
        pair_rows=(),
        c2_rows=(),
        compact_rows=(),
        parallel_rows=(),
        score_rows=(),
        first_fork=False,
        standalone_tp8=False,
        tile_rows=(),
    ):
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
        from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseImpl

        wrapper = attention.mla_attn
        self.layer = layer = wrapper.mla_attn
        self.impl, self.indexer = layer.impl, attention.dsa_indexer
        # The KV format: fp8_ds_mla (FlashMLA sparse), else FlashInfer
        # sparse's per-tensor FP8 query over a per-tensor FP8 cache (trtllm-gen or
        # prims_ts) or an nvfp4_ds_mla one (prims_ts).
        self.fp8 = dsa_on_flashinfer(attention)
        self.nvfp4 = layer.kv_cache_dtype == "nvfp4_ds_mla"
        if not (self.fp8 or isinstance(self.impl, FlashMLASparseImpl)):
            raise ValueError(
                "Kimi K3.1 specialized decode needs the FLASHMLA_SPARSE or "
                f"FLASHINFER_MLA_SPARSE backend, got {type(self.impl).__name__}"
            )
        # The index projection runs as a BF16 split-K GEMM (stock: BF16 wq_index).
        if not isinstance(self.indexer.wq_index.quant_method, UnquantizedLinearMethod):
            raise ValueError(
                "Kimi K3.1 specialized decode needs an unquantized (BF16) wq_index"
            )
        self.box, self.parity = dcp, parity
        self.ax08_default = ax08_default
        self.pair_rows = pair_rows
        self.c2_rows = c2_rows
        self.compact_rows = compact_rows
        self.first_fork = first_fork
        self.parallel_rows = parallel_rows
        self.score_rows = score_rows
        self.tile_rows = tile_rows
        self.standalone_tp8 = standalone_tp8
        # The DcpBox mailboxes hold cap rows: a wider batch would store past them.
        assert dcp is None or max(pitches) <= dcp.cap, (max(pitches), dcp.cap)
        self.dcp = dcp.size if dcp is not None else 1
        if dcp is None and not self.fp8:
            assert (
                self.impl._compute_fp8_decode_padded_heads(self.impl.num_heads)
                == QUERY_HEADS
            )
        self.heads = layer.W_UK_T.shape[0]
        self.device, self.pitches = layer.W_UK_T.device, pitches
        *shared, fi_buffers = scratch
        dcp_size = self.dcp if self.dcp > 1 else 0
        self.query_stage = QueryStage(
            attention, pitches, shared, self.fp8, self.nvfp4, dcp_size
        )
        # The indexer logits' dtype: the head weights' (FP32 where the build
        # follows the indexer's FP32 logits: the DEP decode, dsa_scratch).
        self.logits_dtype = self.query_stage.head_w.dtype
        f32 = self.logits_dtype == torch.float32
        assert not (f32 and self.dcp > 1), "FP32 indexer logits: DCP 1 only"
        # Under DCP on FlashInfer: the #63 merge's owned-row outputs (indexer_stage).
        merge_rows = max(pitches) if self.dcp > 1 and self.fp8 else 0
        self.indexer_stage = IndexerStage(self.indexer, merge_rows)
        # ... and the NVLink candidate exchange that replaces its all-gather
        # (topk_exchange; symmetric over the DCP group: collective, every rank
        # builds its DSA layers in the same order).
        self.exchange = None
        if self.indexer_stage.local_topk:
            args = dcp.group, self.device, dcp.size, dcp.rank, dcp.cap
            self.exchange = reserve_exchange(*args, self.indexer_stage.local_topk)
        # Every batch divisible by q, but none of more requests than the fused
        # indexer holds (b // q > FUSED_MAX_REQUESTS): such a step needs more running
        # requests than any deployment admits (e.g. 768 single-token rows), and one
        # unsupported shape would turn the fused indexer off for all of them.
        self.shapes = [
            (b, q)
            for b in pitches
            for q in queries
            if b % q == 0 and b // q <= FUSED_MAX_REQUESTS
        ]
        self.fi = None
        # K31DSA_FI_DCP_AB: (batch, q) -> the other FlashInfer kernels K31_AB variants
        # Query, index and value variants live in kernels_ab[batch, q, kernel].
        self.cores_ab: dict = {}
        self.kernels_ab: dict = {}
        self.qkv_dump = None
        # The split query (mla.query_wide): TP1 (many heads) at every batch, TP8
        # and DCP8 from SPLIT_FROM rows.
        self.split = {
            (b, q): runs_split(self.heads, b, dcp_size, self.fp8)
            for b, q in self.shapes
        }
        self.overlaps = {
            (b, q): overlap_for(
                b, overlap, self.dcp > 1, self.heads >= 64, self.split[b, q]
            )
            for b, q in self.shapes
        }
        # The split query has no late mode (it follows no select) and, under DCP,
        # no serial one (it does not poll the q mailbox: QueryWait does).
        for shape, split in self.split.items():
            mode = self.overlaps[shape]
            if split and (mode in LATE or (mode == "serial" and self.dcp > 1)):
                self.overlaps[shape] = "front" if mode in FRONT else "fork"
        # DCP "front": the shapes whose MlaQuery forks after IndexFront.
        self.after_front = {
            (b, q)
            for (b, q), mode in self.overlaps.items()
            if mode == "front"
            and not self.split[b, q]
            and query_after_front(b, self.dcp)
        }
        if self.fp8:
            if kernels is None:
                kernels = fi_kernels(layer.kv_cache_dtype)
            dcp_size = self.dcp
            # TP1's 96 heads run head-padded to 128 (fi_heads; the pad heads are
            # zero), on every FlashInfer build.
            heads = dcp.q_heads if dcp is not None else fi_heads(self.heads)
            rows = {b: kernel_for(b, dcp_size > 1, kernels, heads) for b in pitches}
            if dcp is not None and not self.nvfp4 and "sparse" in kernels:
                # The specialized sparse decode (attn_sparse) where it is faster.
                gathered = dcp.size * self.heads
                for b in pitches:
                    if sparse_for(b, gathered, heads):
                        rows[b] = "sparse"
            self.cores = {(b, q): rows[b] for b, q in self.shapes}
            # K31DSA_FI_DCP_AB: every other FlashInfer kernel a K31_AB variant gives a
            # DCP batch (provisioned: prims_ts plans, DcpValue in its LSE base).
            if dcp is not None and not self.nvfp4:
                from vllm.v1.worker.gpu import k31_ab

                for spec in k31_ab.values(FI_DCP_AB):
                    for (b, q), core in self.cores.items():
                        alt = fi_dcp_override(b, spec)
                        if alt and alt != core and core in ("trtllm", "prims_ts"):
                            self.cores_ab.setdefault((b, q), set()).add(alt)
            provision = sorted(
                {b for (b, _), alts in self.cores_ab.items() if "prims_ts" in alts}
            )
            sharding = dcp_size, self.indexer.dcp_rank
            # The merge's rows are narrower than the top-k: plan both widths.
            merged = self.indexer_stage.local_topk
            widths = (self.indexer_stage.dcp_rows.shape[1],) if merged else ()
            self.fi = FlashInferCore(
                self.impl,
                layer,
                heads,
                fi_buffers,
                rows,
                *sharding,
                widths=widths,
                capacities=prims_ts_rows,
                provision=provision,
            )
            if dcp is not None and not self.nvfp4:
                # K31DSA_QKV_DUMP (default off): the sparse core's real inputs.
                width = widths[0] if widths else self.fi.topk
                scale = self.impl.scale * layer._q_scale_float * layer._k_scale_float
                meta = dict(rank=dcp.rank, dcp=dcp.size, heads=self.heads)
                meta.update(scale=scale, k_scale=layer._k_scale_float)
                meta.update(bmm1=getattr(self.impl, "bmm1_scale", None))
                meta.update(bmm2=getattr(self.impl, "bmm2_scale", None))
                self.qkv_dump = QkvDump.create(self.device, heads, width, meta)
        elif self.dcp == 1:
            self.cores = dict.fromkeys(self.shapes, "flashmla")
        else:
            self.cores = dict.fromkeys(self.shapes, "dcp")
            rows, device = max(pitches), self.device
            padded = dcp.q_heads
            self.rows = torch.zeros(
                (rows, 1, padded, 512), dtype=torch.bfloat16, device=device
            )
            self.dummy_table = torch.zeros((rows, 1), dtype=torch.int32, device=device)
            self.cache_lens = torch.full(
                (rows,), self.indexer.max_model_len, dtype=torch.int32, device=device
            )
        self.kernels, self.overlap_kernels = {}, {}
        self.wire_wait = {}
        self.sparse_kernels: dict = {}
        local_topk = self.indexer_stage.local_topk
        static = (
            fused_indexer_static_unsupported(self.indexer, *s) for s in self.shapes
        )
        # TP: the stock decode indexer where it is faster (FUSED_TP_MAX_Q).
        self.stock_indexer = (
            self.dcp == 1
            and getattr(self.indexer, "use_fp4_cache", False)
            and max(queries) > FUSED_TP_MAX_Q
        )
        fused_tp = self.dcp == 1 and not self.stock_indexer
        if self.fp8 and (fused_tp or local_topk) and not any(static):
            # The fused indexer's buffers (prepare_cache), shared by every layer,
            # sized for the longest context the KV cache can hold: reserved now, as
            # the specialized decode is built before vLLM profiles its memory for
            # the KV cache (only where prepare_cache can run it: its cache layout
            # aside, the same checks).
            reserve_fused_indexer(
                self.indexer,
                self.device,
                max(pitches),
                local_topk,
                blocks=kv_cache_blocks(),
                logits_dtype=self.logits_dtype,
            )
        # DCP "proj" partials: every gathered head's W_UV (collective), and the
        # rows of its bmm (dcp_stage.projected_rows).
        self.uv_gathered = dcp.value_weights(layer.W_UV) if dcp else None
        if self.uv_gathered is not None:
            projected_rows(self.device, dcp.cap, dcp.size * self.heads)
        # TP on FlashInfer: the fused decode indexer (prepare_cache; None: stock).
        self.fused: FusedIndexer | None = None
        # The wide value projection's rows (value_bmm), allocated before the KV
        # cache is sized.
        wide_values = any(value_bmm(self.heads, b) for b in pitches)
        if self.fp8 and self.dcp == 1 and wide_values:
            value_rows(self.device, max(pitches), self.heads)

    @property
    def query(self):
        """Local producer rows. DCP FlashInfer casts gathered heads after receipt."""
        return self.query_stage.query

    def prepare_cache(self, kv):
        caches = kv.view(torch.uint8), self.indexer.k_cache.kv_cache
        weights = self.query_stage.weights
        specs = tuple(layout(w) for w in (*weights, *caches))
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        f32 = self.logits_dtype == torch.float32
        unsupported = [
            fused_indexer_unsupported(self.indexer, *s, f32) for s in self.shapes
        ]
        fused = self.box is None and self.fp8 and not self.stock_indexer
        fused = fused and not any(unsupported)
        if not fused:  # the late query follows the fused indexer's select
            # Without it (fp8_ds_mla, unsupported shapes) the TP default is the
            # stack's table from before the late modes (QUERY_OVERLAP_UNFUSED).
            for (batch, q), mode in self.overlaps.items():
                if mode in LATE:
                    mode = overlap_for(batch, QUERY_OVERLAP_UNFUSED)
                self.overlaps[batch, q] = mode
        use_wire = bf16_dsa_exchange(
            self.heads, self.dcp, self.fp8, nvfp4_kv=self.nvfp4
        )
        if use_wire != (getattr(self.box, "q_wire", None) is not None):
            raise ValueError("DSA query wire does not match the layer KV cache")
        if use_wire and float(self.layer._q_scale_float) != 1.0:
            # A local post-exchange cast assumes all senders use the same scale.
            # Restrict this path to the checkpoint's unit value on every rank.
            raise ValueError("BF16 DSA query wire requires unit FlashInfer Q scale")
        early_rope_rows = set()
        paired_wait_rows = set()
        tile_wait_rows = set()
        b2_core = None
        quad_cores = {}
        quad_rows = set()
        for batch, q in self.shapes:
            if use_wire:
                mode = self.overlaps[batch, q]
                if mode not in ("serial", "wait", "fork", "front"):
                    raise ValueError(f"Unexpected DCP query overlap mode {mode}")
                wide = mode in ("serial", "wait") or batch >= QUERY_WAIT_WIDE_FROM
                if self.dcp == 16 and envs.VLLM_KIMI_K3_TP16_WIDE_VERIFY:
                    wide = wide or batch >= 24
                self.wire_wait[batch, q] = prepare_wire(
                    self.box,
                    self.parity,
                    batch,
                    self.heads,
                    self.fp8,
                    self.query_stage.scales[0],
                    sms if wide else QW_CTAS,
                )
            args: tuple = (batch, self.heads, self.pitches[batch], specs)
            args += (self.device.index, q)
            partials = "bf16"
            if self.box is not None:
                args += (self.dcp, self.box.q_heads, sms)
                partials = self.box.mailbox(batch).format
            lse_base_e = self.cores[batch, q] != "trtllm"  # trtllm-gen: base 2
            overlap = self.overlaps[batch, q]
            pushed = self.pushes(batch, q)
            cap = self.box.cap if self.box is not None else 64
            # Exactly four requests in the standalone GB300 k5 split query.
            parallel_index = (
                self.standalone_tp8
                and self.box is not None
                and (batch, q, self.heads, self.dcp, sms) == (24, 6, 12, 8, 152)
                and self.pitches[batch] == 3808
                and self.split[batch, q]
                and overlap == "fork"
                and self.fp8
                and self.logits_dtype == torch.bfloat16
                and specs[6][0][-1] == 132
            )
            early_rope = (
                q == 8
                and batch in (32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128)
                and batch in self.parallel_rows
                and self.pitches[batch] == 3808
                and self.split[batch, q]
                and self.fp8
                and not self.nvfp4
                and not use_wire
            )
            if early_rope:
                early_rope_rows.add(batch)
            elif q == 6:
                early_rope = (
                    (
                        (
                            batch in (36, 42, 54, 60, 66, 72, 78, 84, 90)
                            and batch in self.parallel_rows
                        )
                        or (batch == 96 and batch in self.tile_rows)
                    )
                    and self.pitches[batch] == 3808
                    and self.split[batch, q]
                    and self.fp8
                    and not self.nvfp4
                    and not use_wire
                    and overlap == "fork"
                )
            # A bounded selector at these widths needs the smaller receiver
            # to share an SM. Keep the original early RoPE producer.
            if (
                q == 8
                and batch in (80, 88)
                and batch < QUERY_WAIT_WIDE_FROM
                and early_rope
                and batch in self.compact_rows
                and batch in self.pair_rows
                and self.box is not None
                and (self.heads, self.dcp, self.box.q_heads) == (12, 8, 128)
                and sms == 152
                and cap in (96, 128)
                and kv.shape[1] in (1280, 1408)
                and self.cores[batch, q] == "prims_ts"
                and (batch, q) not in self.cores_ab
                and self.logits_dtype == torch.bfloat16
                and partials == "bf16"
                and overlap == "fork"
            ):
                paired_wait_rows.add(batch)
            summary_fork = (
                early_rope
                and self.box is not None
                and (self.heads, self.dcp, self.box.q_heads) == (12, 8, 128)
                and sms == 152
                and kv.shape[1] in (1280, 1408)
                and self.cores[batch, q] == "prims_ts"
                and (batch, q) not in self.cores_ab
                and self.logits_dtype == torch.bfloat16
                and partials == "bf16"
                and overlap == "fork"
            )
            # EP48 packed maxima and a matching FP8 query receiver.
            triple = q == 6 and batch in (78, 84, 90) and cap == 96
            quad = q == 8 and batch in paired_wait_rows
            if (
                (triple or quad)
                and summary_fork
                and batch < QUERY_WAIT_WIDE_FROM
                and batch in self.pair_rows
                and self.exchange is not None
                and self.exchange.rows == cap
                and self.indexer._parallel_config.cp_kv_cache_interleave_size == 1
                and self.indexer_stage.local_topk == 384
                and self.indexer_stage.dcp_ids is None
                and self.box.q_mc
                and self.box.q.dtype == torch.uint8
                and self.box.q.shape == (2, cap, 128, 576)
                and self.box.q.is_contiguous()
                and self.box.q.data_ptr() % 16 == 0
                and self.indexer_stage.dcp_valid.data_ptr() % 16 == 0
                and self.indexer_stage.dcp_rows.data_ptr() % 16 == 0
            ):
                if quad:
                    quad_rows.add(batch)
                else:
                    tile_wait_rows.add(batch)
            # EP48 k7 wide fork. B15 retains the full-row poll.
            summary_fork = q == 8 and summary_fork
            wide_fork = (
                summary_fork
                and batch in (104, 112, 120, 128)
                and batch in self.compact_rows
                and batch in self.pair_rows
                and cap == 128
            )
            if (
                summary_fork
                and batch == 56
                and cap in (64, 128)
                and self.ax08_default
                and batch not in self.pair_rows
                and self.exchange is not None
                and self.exchange.rows == cap
            ):
                quad_rows.add(batch)
            full_row = wide_fork and batch == 120
            if full_row and self.exchange is not None and self.exchange.rows == cap:
                quad_rows.add(batch)
            core = partial(
                compile_core,
                *args,
                fp8=self.fp8,
                lse_base_e=lse_base_e,
                nvfp4=self.nvfp4,
                pair_merge=(
                    batch in self.pair_rows and self.cores[batch, q] == "prims_ts"
                ),
                ax08_default=(
                    self.ax08_default
                    and (
                        (batch, q) == (48, 6)
                        or (q == 8 and batch in (16, 32, 40, 48, 56, 64))
                    )
                    and self.cores[batch, q] == "prims_ts"
                    and not self.nvfp4
                ),
                overlap=overlap,
                partials=partials,
                cap=cap,
                release=(batch, q) not in self.held(LATE),
                pushed=pushed,
                parallel_index=parallel_index,
                early_rope=early_rope,
                query_pdl=(batch, q) not in self.after_front,
                w_dtype=self.logits_dtype,
                rep=hyb_rep_shape(batch, self.heads, self.dcp, self.fp8, self.nvfp4)
                if self.box is not None
                else False,
            )
            # Bind the B2 front fork only to a matching FP8 query and
            # dense exchange. Resolve the exchange after cache setup.
            if (
                (batch, q) == (12, 6)
                and self.standalone_tp8
                and self.cores[batch, q] == "sparse"
                and self.exchange is not None
                and (batch, q) in self.after_front
                and (batch, q) not in self.cores_ab
                and self.box is not None
                and (self.heads, self.dcp, self.box.q_heads, sms) == (12, 8, 128, 152)
                and self.pitches[batch] == 3808
                and overlap == "front"
                and not self.split[batch, q]
                and (batch, q) not in self.wire_wait
                and (batch, q) not in self.held(LATE)
                and self.box.size == 8
                and self.box.heads == 12
                and 64 <= self.box.cap <= WIRE_MAX_CAP
                and self.box.q_wire is None
                and self.box.q_mc
                and self.box.q_mc % 128 == 0
                and self.box.q.dtype == torch.uint8
                and self.box.q.shape == (2, cap, 128, 576)
                and self.box.q.is_contiguous()
                and self.box.q.data_ptr() % 128 == 0
                and 0 <= self.box.rank < 8
                and self.parity in (0, 1)
                and self.fp8
                and not (self.nvfp4 or use_wire or f32)
                and self.indexer_stage.dcp_ids is None
                and self.indexer._parallel_config.data_parallel_size == 1
                and self.indexer._parallel_config.pipeline_parallel_size == 1
                and self.indexer._parallel_config.tensor_parallel_size == 8
                and self.indexer._parallel_config.cp_kv_cache_interleave_size == 1
                and specs[6][0][-1] == 132
            ):
                b2_core = core
            elif wide_fork and batch != 120:
                quad_rows.add(batch)
                quad_cores[batch] = core
            else:
                self.kernels[batch, q] = core(strip_uk=full_row)
            for alt in sorted(self.cores_ab.get((batch, q), ())):
                # The same kernels but DcpValue's LSE base (trtllm-gen: base 2).
                self.kernels_ab[batch, q, alt] = compile_core(
                    *args,
                    fp8=self.fp8,
                    lse_base_e=alt != "trtllm",
                    nvfp4=self.nvfp4,
                    overlap=overlap,
                    partials=partials,
                    cap=cap,
                    release=(batch, q) not in self.held(LATE),
                    pushed=pushed,
                    parallel_index=parallel_index,
                    query_pdl=(batch, q) not in self.after_front,
                    w_dtype=self.logits_dtype,
                    rep=hyb_rep_shape(batch, self.heads, self.dcp, self.fp8, self.nvfp4)
                    if self.box is not None
                    else False,
                )
            if overlap != "serial" or batch <= FUSED_INDEX:
                self.overlap_kernels[batch, q] = self.compile_overlap(
                    batch, q, specs[6], full_row=full_row
                )
            if self.cores[batch, q] == "sparse":
                assert self.fi is not None and self.box is not None
                gathered, box = self.dcp * self.heads, self.box
                args = batch, gathered, box.q_heads, self.fi.topk, box.cap
                push = (self.heads, self.dcp) if pushed else None
                # Distinct query widths can share a row bucket. Reuse one
                # cached stock compilation for all unaffected widths.
                verify = (
                    self.standalone_tp8
                    and q == 6
                    and push == (12, 8)
                    and (box.q_heads, self.fi.topk) == (128, 2048)
                    and batch in TCS_SHARE_ROWS
                )
                self.sparse_kernels[batch, q] = compile_sparse(
                    *args, self.device.index, push=push, verify_rows=q if verify else 0
                )
        rows = max(self.pitches)
        if fused:
            # Every mode but the late ones has the select right before the decode
            # (wait too: QueryWait runs only under DCP).
            hold = self.held(tuple(m for m in MODES if m not in LATE))
            # The select maps keys to rows of the MLA cache's pages (kv.shape[1]
            # tokens: 64, or the hybrid model's attention page, e.g. 9216).
            args = self.indexer, self.shapes, self.device, rows
            self.fused = FusedIndexer(
                *args, hold=hold, page=kv.shape[1], logits_dtype=self.logits_dtype
            )
        strip_rows = set()
        stage = self.indexer_stage
        if stage.local_topk and not any(unsupported):
            stage.fused = FusedIndexer(
                self.indexer,
                self.shapes,
                self.device,
                rows,
                local_topk=stage.local_topk,
                packed=True,
                page=kv.shape[1],
                exchange=self.exchange,
                c2_rows=self.c2_rows,
                compact_rows=self.compact_rows,
                parallel_rows=self.parallel_rows,
                early_rope_rows=early_rope_rows,
                paired_wait_rows=(
                    (paired_wait_rows | tile_wait_rows) if stage.dcp_ids is None else ()
                ),
                quad_rows=quad_rows if stage.dcp_ids is None else (),
                score_rows=self.score_rows,
                standalone_tp8=self.standalone_tp8,
            )
            strip_rows = {
                batch
                for batch in quad_cores
                if batch == 128 and (batch, 8) in stage.fused.warp_max_scores
            }
            # Retain the original wait if the local selector fell back.
            for batch in sorted(tile_wait_rows):
                if (batch, 6) in stage.fused.warp_max_scores:
                    self.overlap_kernels[batch, 6] = self.compile_overlap(
                        batch, 6, specs[6], split_row=True
                    )
            for batch in sorted(paired_wait_rows):
                if (batch, 8) in stage.fused.warp_max_scores:
                    split = batch in quad_rows
                    self.overlap_kernels[batch, 8] = self.compile_overlap(
                        batch, 8, specs[6], full_row=not split, split_row=split
                    )
        self.pair_query = None
        if b2_core is not None:
            self.kernels[12, 6] = b2_core()
            if stage.fused is not None and stage.fused.prepare_pair_score():
                self.pair_query = b2_core(verify_pair=True)[0]
        for batch, core in quad_cores.items():
            self.kernels[batch, 8] = core(strip_uk=batch in strip_rows)
        return self

    def pushes(self, batch, q):
        """Whether the sparse decode of (batch, q) pushes its rows into DcpValue's
        "bf16" mailbox itself (DcpValue `pushed`)."""
        if self.box is None or self.cores[batch, q] != "sparse":
            return False
        return self.box.mailbox(batch).format != PROJECTED

    def held(self, modes):
        """The shapes on a FlashInfer kernel (HELD_KERNELS) whose overlap mode is
        one of `modes`: the kernel right before their sparse decode (TP: the
        fused indexer's select, or the late query) must not launch it early.
        prims_ts' split-KV decode launches with PDL but reads its query and rows
        before its PDL wait, so it would read the previous layer's; trtllm-gen
        reads its per-row counts early too (a CUDA graph with only the counts
        poisoned before each layer hangs at 60 rows)."""
        return {
            shape
            for shape, core in self.cores.items()
            if core in HELD_KERNELS and self.overlaps[shape] in modes
        }

    def indexer_core(self, projected, batch):
        """Top-k of the current rows into the shared buffer (stock decode scoring)."""
        stage = self.query_stage
        assert projected.shape[0] == batch
        return self.indexer_stage.run(projected, stage.q_fp8, stage.head_w)

    def fused_core(self, cache, metadata, batch, q, join=None, beside=None):
        """TP on FlashInfer: the fused decode indexer's physical rows, then the
        sparse decode -> the [B, H, 512] latent. `join`: what makes the sparse
        decode wait for the query (run_query). `beside`: FusedIndexer.run's."""
        from vllm.forward_context import get_forward_context
        from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

        assert self.fused is not None
        assert metadata.block_size == self.fused.page, (
            metadata.block_size,
            self.fused.page,
        )
        decode: Any = getattr(metadata, "index_decode", None)
        if decode is None:
            prefix = self.indexer.k_cache.prefix
            decode = get_forward_context().attn_metadata[prefix].decode
        _, block_rows = flat_kv_row_view(cache, metadata.block_size)
        stage = self.query_stage
        args = stage.q_fp8, stage.head_w, decode, metadata.block_table
        rows, valid = self.fused.run(*args, block_rows, batch, q, beside)
        assert self.fi is not None
        if join is not None:
            join()
        query = self.query[:batch]
        return self.fi.decode(query, cache, rows, valid, metadata.block_size)[0]

    def sparse_core(self, cache, topk, metadata, batch, q):
        """Sparse decode of the query rows -> the latent ([B, 64, 512]-strided on
        fp8_ds_mla, [B, H, 512] on FlashInfer)."""
        query = self.query[:batch]
        if self.fi is not None:
            return self.fi.run(query, cache, topk[:batch], metadata)[0]
        return flashmla_core(self.impl, query, cache, topk[:batch], metadata)

    def compile_overlap(
        self, batch, q, index_spec, *, full_row=False, split_row=False
    ):
        """The overlap kernels of a batch: (front, wait, norm). `front`: the fused
        index front (IndexFront / IndexFrontMma from the packed rows under front /
        late_front, IndexFrontMma from q_c under serial up to FUSED_INDEX
        rows) or None; `wait`: QueryWait under DCP (else None); `norm`:
        QueryNorm under fork / late (else None). Each kernel is compiled once per
        key and shared by every DSA layer (query_stage memoizes them)."""
        mode, pitch, device = self.overlaps[batch, q], self.pitches[batch], self.device
        first = wait = None
        with torch.accelerator.device_index(device.index):
            if self.box is not None and (batch, q) not in self.wire_wait:
                args = batch, self.heads, self.dcp, self.box.q_heads, self.fp8
                # In stream order ("wait") QueryWait runs alone: every SM polls.
                sms = torch.cuda.get_device_properties(device).multi_processor_count
                wide = mode == "wait" or batch >= QUERY_WAIT_WIDE_FROM
                ctas = sms if wide else QW_CTAS
                # The EP48 compact path overlaps receive with the indexer.
                if (
                    batch in self.compact_rows
                    and q == 8
                    and mode == "fork"
                    and self.fp8
                    and (self.heads, self.dcp, self.box.q_heads) == (12, 8, 128)
                    and (sms, ctas) == (152, QW_CTAS)
                ):
                    ctas = {96: 152, 104: 152, 112: 152, 120: 152, 128: 152}.get(
                        batch, ctas
                    )
                if (
                    (
                        (q == 6 and batch in self.tile_rows)
                        or (q in (6, 8) and split_row)
                    )
                    and mode == "fork"
                    and self.fp8
                    and (self.heads, self.dcp, self.box.q_heads) == (12, 8, 128)
                    and (sms, ctas) == (152, QW_CTAS)
                ):
                    wait = compile_tile_wait(batch, self.box.cap)
                elif full_row:
                    wait = compile_tile_wait(batch, self.box.cap, full_row=True)
                else:
                    wait = compile_wait(*args, self.box.cap, ctas)
            norm = None
            if mode in NORM:
                norm = compile_norm(batch, self.heads, pitch)
            fused = mode == "serial" and batch <= FUSED_INDEX
            if mode in FRONT or fused:
                weight = self.query_stage.index_projection.weight
                specs = layout(weight), index_spec
                normalized = mode not in FRONT
                first = compile_front(
                    batch,
                    self.heads,
                    pitch,
                    *specs,
                    device.index,
                    normalized,
                    w_dtype=self.logits_dtype,
                    dcp_verify=self.standalone_tp8 and q == 6 and self.box is not None,
                )
        return first, wait, norm

    def _pair_exchange_ready(self):
        # The query starts before merge_rows. Retain the original query for
        # non-decode metadata and fallbacks, without reading any device data.
        from vllm.forward_context import get_forward_context
        from vllm.models.kimi_k3.nvidia.ops.dcp_topk_merge import dcp_topk_merge_fits

        stage = self.indexer_stage
        md = get_forward_context().attn_metadata[self.indexer.k_cache.prefix]
        decode, rows = md.decode, md.num_decode_tokens
        return (
            stage.dcp_ids is None
            and stage.fused is not None
            and (12, 6) in stage.fused.exchange_kernels
            and decode is not None
            and decode.global_seq_lens is not None
            and not md.num_prefills
            and 0 < rows <= 12
            and not decode.requires_padding
            and rows % decode.decode_lens.shape[0] == 0
            and decode.seq_lens.numel() == rows
            and self.indexer.cp_kv_cache_interleave_size == 1
            and dcp_topk_merge_fits(rows, stage.topk, stage.local_topk)
        )

    def run_query(self, projected, cache, slots, q, publish=(), *, early_index=None):
        """MlaQuery and the q_c rows per the overlap mode. Returns what makes the
        sparse core wait for the query (None: it is already in stream order)."""
        stage, batch = self.query_stage, projected.shape[0]
        query, mode = self.kernels[batch, q][0], self.overlaps[batch, q]
        # This hook is shared by the stock DCP path and fused sparse kernels.
        wire = self.wire_wait.get((batch, q))
        if self.box is not None and self.box.q_wire is not None and wire is None:
            raise RuntimeError("Missing native DCP query receiver")
        if wire is not None and not publish:
            raise RuntimeError("Missing BF16 query publication")
        if mode == "serial":
            stage.run_query(query, projected, cache, slots, publish)
            if wire is not None:
                wire()
            return None
        first, wait, norm = self.overlap_kernels[batch, q]
        if wire is not None and (wait is not None or mode in LATE):
            raise RuntimeError("Conflicting DCP query waits")
        if mode in LATE:  # MlaQuery inside the fused indexer's chain (fused_core)
            if mode in NORM:
                stage.run_norm(norm, projected)
            return lambda: stage.run_query(query, projected, cache, slots)
        mailbox = publish[:1]
        if mode == "wait":
            stage.run_query(query, projected, cache, slots, publish)
            if wire is not None:
                return wire
            if wait is None:
                return None
            return lambda: wait(*mailbox, stream(self.device))
        main = torch.cuda.current_stream(self.device)
        side = side_stream(self.device.index)
        split = self.split[batch, q]
        project = True
        if split and mode == "fork":  # the split query projects QueryNorm's q_c
            stage.run_norm(norm, projected)
            if batch in stage.merged:  # QB_MERGED: the packed GEMM on the main stream
                stage.run_merged(batch)
                project = False
        side.wait_stream(main)
        if early_index is not None:
            # Capture the index branch first. The wait still snapshots only
            # QueryNorm, so neither branch waits for the other until dcp_core.
            self.run_index(early_index[0], projected, early_index[1], q)
        if mode == "fork" and not split:
            stage.run_norm(norm, projected)
        if (
            (batch, q) == (12, 6)
            and self.pair_query is not None
            and self._pair_exchange_ready()
        ):
            query = self.pair_query
        with torch.cuda.stream(side):
            stage.run_query(query, projected, cache, slots, publish, project)
            if wire is not None:
                wire()
            elif wait is not None:
                wait(*mailbox, stream(self.device))
        return lambda: main.wait_stream(side)

    def run_index(self, kernel, projected, index_slots, q):
        """The indexer inputs: wq_b and DsaIndex (`kernel`), or the fused index
        front (from the packed rows, or under serial from q_c)."""
        shape = projected.shape[0], q
        mode, stage = self.overlaps[shape], self.query_stage
        front = self.overlap_kernels.get(shape, (None,))[0]
        if mode in FRONT:
            return stage.run_front(front, projected, index_slots)
        if front is not None:  # serial: from MlaQuery's q_c rows
            return stage.run_front(front, projected, index_slots, normalized=True)
        return stage.run_index(kernel, projected, index_slots)

    def ab_core(self, batch, q):
        """The FlashInfer kernel the active K31_AB variant's K31DSA_FI_DCP_AB gives
        (batch, q) where it differs from the served one (provisioned), else None."""
        if not self.cores_ab.get((batch, q)):
            return None
        from vllm.v1.worker.gpu import k31_ab

        alt = fi_dcp_override(batch, k31_ab.env(FI_DCP_AB))
        if alt not in self.cores_ab[batch, q]:
            return None
        k31_ab.note("fi_dcp_ab")
        return alt

    def dcp_core(
        self,
        cache,
        topk,
        metadata,
        batch,
        projected=None,
        join=None,
        q=1,
        kernel=None,
    ):
        """Sparse decode of every rank's query heads (the gathered q mailbox) over the
        local shard into the DcpValue rows, LSE and per-row valid counts: on a
        per-tensor FP8 cache FlashInfer over this rank's flat rows, on fp8_ds_mla
        FlashMLA as the stock decode. `topk`: the global ids, or None with
        `projected`: on FlashInfer the indexer stage's DCP merge (#63) gives this
        rank's rows directly, else the stock op's global ids are filtered to them.
        `join`: what makes the sparse decode wait for the query (run_query).
        `kernel`: the FlashInfer kernel override (K31DSA_FI_DCP_AB, ab_core)."""
        from vllm.v1.attention.backends.mla.flashmla_sparse import _fp8_kv_pages

        indexer, md = self.indexer, metadata
        query = self.box.q[self.parity, :batch]
        if self.fi is not None:
            kv, stride_rows = self.fi.rows(cache, md.block_size)
            sparse = self.cores[batch, q] == "sparse"
            merged: tuple[Any, Any] | None = None
            if topk is None and self.indexer_stage.local_topk:
                stage = self.query_stage
                args = stage.q_fp8, stage.head_w, md, stride_rows, batch
                merged = self.indexer_stage.merge_rows(*args, q)
            if merged is None:
                if topk is None:
                    topk = self.indexer_core(projected, batch)
                interleave = indexer.cp_kv_cache_interleave_size
                args = topk, md, batch, stride_rows, interleave
                merged = self.fi.convert(*args)
            if join is not None:
                join()
            if self.qkv_dump is not None:
                self.qkv_dump.record(query, kv, *merged)
            if sparse:
                latent, lse = self.sparse_decode(kv, *merged, batch, q)
                return latent, lse, merged[1]
            args = query, cache, *merged, md.block_size
            latent, lse = self.fi.decode(*args, kernel=kernel)
            return latent, lse, merged[1]
        if topk is None:
            topk = self.indexer_core(projected, batch)
        pages, stride_rows = _fp8_kv_pages(cache, md.block_size)
        slots, valid = local_slots(
            md,
            topk[:batch],
            self.dcp,
            indexer.dcp_rank,
            indexer.cp_kv_cache_interleave_size,
            stride_rows,
        )
        if join is not None:
            join()
        out, table, lens = (
            t[:batch] for t in (self.rows, self.dummy_table, self.cache_lens)
        )
        return flashmla_dcp_core(
            self.impl, query, pages, slots, valid, out, table, lens
        )

    def sparse_decode(self, kv, rows, valid, batch, q):
        """The specialized sparse decode (attn_sparse) of every rank's gathered query
        heads over this rank's flat `kv` rows `rows` / `valid`: into the
        owners' DcpValue mailbox where it pushes (`pushes`), else into the
        FlashInfer core's latent [B, Q, 512] and natural-log LSE [B, Q] buffers."""
        fi, layer, box = self.fi, self.layer, self.box
        assert fi is not None and box is not None and fi.fmt == "native"
        assert rows.shape[1] == fi.topk and rows.stride(1) == 1, rows.shape
        padded = box.q_heads
        latent = fi.latent[: batch * padded * 512].view(batch, padded, 512)
        lse = fi.lse[: batch * padded].view(batch, padded)
        softmax = self.impl.scale * layer._q_scale_float * layer._k_scale_float
        scale_log2 = softmax * math.log2(math.e)
        args = box.q[self.parity], kv, rows, valid, latent, lse, scale_log2
        push = None
        if self.pushes(batch, q):
            push = box.mailbox(batch), self.parity, box.rank
        kernel = self.sparse_kernels[batch, q]
        return run_sparse(kernel, *args, layer._k_scale_float, push=push)

    def run_dcp(self, projected, out, cache, slots, index_slots, metadata, q):
        """`run` under DCP: the query publishes into the q mailbox and DcpValue
        merges every rank's partial rows of this rank's heads (global lengths)."""
        batch = projected.shape[0]
        reqs, box, p = batch // q, self.box, self.parity
        _, lengths, _ = pad_requests(reqs, metadata.block_table, metadata.seq_lens)
        alt = self.ab_core(batch, q)
        kernels = self.kernels_ab[batch, q, alt] if alt else self.kernels[batch, q]
        _, index, value = kernels
        stage = self.query_stage
        publish = publish_args(box, p)
        if (batch, q) in self.after_front:  # IndexFront, then the fork
            self.run_index(index, projected, index_slots, q)
            join = self.run_query(projected, cache, slots, q, publish)
        elif (
            self.first_fork
            and (
                (
                    q == 8
                    and batch in range(40, 136, 8)
                    and batch in self.parallel_rows
                )
                or (
                    q == 6
                    and batch in range(36, 96, 6)
                    and batch in self.parallel_rows
                )
                or (q == 6 and batch == 96 and batch in self.tile_rows)
            )
            and self.fp8
            and not self.nvfp4
            and self.pitches[batch] == 3808
            and self.heads == 12
            and self.dcp == 8
            and self.overlaps[batch, q] == "fork"
            and self.split[batch, q]
            and self.overlap_kernels[batch, q][0] is None
            and box.q_wire is None
            and torch.cuda.is_current_stream_capturing()
        ):
            join = self.run_query(
                projected, cache, slots, q, publish, early_index=(index, index_slots)
            )
        else:
            join = self.run_query(projected, cache, slots, q, publish)
            self.run_index(index, projected, index_slots, q)
        core = self.dcp_core(
            cache, None, metadata, batch, projected, join, q, kernel=alt
        )
        uv, w_uv = stage.views[4], None
        if box.mailbox(batch).format == PROJECTED:
            assert self.uv_gathered is not None
            uv, w_uv = self.uv_gathered[1], self.uv_gathered[0]
        args = value, box, p, publish, self.heads, core, lengths[:reqs], uv
        return run_value(*args, projected, out, w_uv)

    def run_latent(
        self, projected, cache, slots, index_slots, metadata, q, beside=None
    ):
        """`run` without DCP up to the attention latents [B, query heads, 512].
        `beside`: launches work on another stream once the event it gets has passed,
        to run beside the select."""
        batch = projected.shape[0]
        join = self.run_query(projected, cache, slots, q)
        self.run_index(self.kernels[batch, q][1], projected, index_slots, q)
        if self.fused is not None:
            return self.fused_core(cache, metadata, batch, q, join, beside)
        topk = self.indexer_core(projected, batch)
        if beside is not None:
            beside(torch.cuda.current_stream(self.device).record_event())
        if join is not None:
            join()
        return self.sparse_core(cache, topk, metadata, batch, q)

    def run(self, projected, out, *, cache, slots, index_slots, metadata, q=1):
        """`projected`: the packed projection rows; `out` [B, H * 128] gets the
        gated attention output; `slots` / `index_slots`: the MLA and indexer
        cache slots. Rows beyond the requests run as empty requests."""
        args = cache, slots, index_slots, metadata, q
        if self.box is not None:
            return self.run_dcp(projected, out, *args)
        batch, s = projected.shape[0], stream(self.device)
        reqs = batch // q
        _, lengths, _ = pad_requests(reqs, metadata.block_table, metadata.seq_lens)
        value, stage = self.kernels[batch, q][2], self.query_stage
        latent = self.run_latent(projected, *args)
        gate = to_cute(projected[:, slice(*gate_columns(self.heads))])
        lens, uv = to_cute(lengths[:reqs], 4), stage.views[4]
        if self.fp8 and value_bmm(self.heads, batch):
            # W_UV as the stock decode's bmm over the heads, then MlaGate.
            heads = self.heads
            values = value_rows(self.device, max(self.pitches), heads)
            values = values[: heads * batch * 128].view(heads, batch, 128)
            rows = latent[:batch, :heads].transpose(0, 1)
            torch.bmm(rows, stage.weights[4], out=values)
            value(to_cute(values), gate, lens, to_cute(out), s)
            return out
        value(to_cute(latent[:, : self.heads]), uv, gate, lens, to_cute(out), s)
        return out


# K31_TP16_SPARSE_DCP: DCP16 8-row steps of one request run the sparse decode and the
# pushed DcpValue as one fused kernel (sparse_dcp_tp16, bitwise equal). Default on
# with VLLM_KIMI_K3_LOW_LATENCY_DECODE at TP16.
if tp16_low_latency("K31_TP16_SPARSE_DCP") or tp16_low_latency("K31_TP32_SPARSE_DCP"):
    import sys as _sys

    from . import sparse_dcp_tp16 as _tp16_sparse

    _tp16_sparse.install(_sys.modules[__name__])
