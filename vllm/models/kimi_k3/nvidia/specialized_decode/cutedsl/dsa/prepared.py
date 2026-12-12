# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Prepared DSA core (Kimi K3.1 sparse MLA layers): the orchestration of one layer's
stages over the packed MLA cache and the indexer cache (64-entry pages):

  query stage      MlaQuery (dsa) -> wq_b -> DsaIndex (query_stage.py)
  indexer stage    TP on FlashInfer: the fused decode indexer (indexer.py: scores,
                   exact top-k and the physical rows in two PDL-chained kernels);
                   DCP with the #63 merge: its scorer and local top-N select
                   feed the merge (indexer_stage.py); else the stock decode
                   scoring and top-k (indexer_stage.py)
  sparse core      FlashInfer sparse MLA on a per-tensor FP8 cache (attn_fi.py:
                   trtllm-gen or prims_ts per batch, called directly into the value
                   stage's rows), else FlashMLA sparse on fp8_ds_mla (attn_ds.py);
                   under DCP with the #63 merge, on the rows of its table, the DSA
                   sparse core (dsa_kernels.dsa_core; on by policy, its build())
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
DcpValue merges this rank's heads by LSE. On the DSA sparse core's steps the core
polls the q mailbox itself (no QueryWait), decodes every rank's gathered heads over
this rank's rows of the merge (or of DcpExchange's top-k) and pushes the partial rows
and LSEs to their owners, and DcpValue(pushed) only merges.

The packed projection row is [q_a 1536 | kv_a 576 | gate H*128 | wk 128 | wv 32]."""

from functools import cache
from typing import Any

import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream

from vllm.logger import init_logger

from ...shapes import Shape, full_capture, refuse, target_topology
from ..common.host import fake, layout, stream, to_cute
from ..common.policy import batch_table
from ..mla.prepared import pad_requests
from ..mla.query import GB300_SMS
from ..mla.query_wide import fi_heads
from ..mla.value import MlaGate, MlaValue, value_bmm
from .attn_ds import flashmla_core, flashmla_dcp_core
from .attn_fi import FlashInferCore, dsa_on_flashinfer, fi_kernels, kernel_for
from .dcp_stage import (
    compile_core_value,
    compile_dcp_value,
    local_slots,
    projected_rows,
    publish_args,
    run_core_value,
    run_value,
)
from .dcp_value import PROJECTED
from .indexer import PAGE as INDEX_PAGE
from .indexer import FusedIndexer
from .indexer import reserve as reserve_fused_indexer
from .indexer import static_unsupported as fused_indexer_static_unsupported
from .indexer import supports as fused_indexer_unsupported
from .indexer_stage import IndexerStage, check_index_cache
from .overlap import (
    FRONT,
    LATE,
    MODES,
    NORM,
    QUERY_OVERLAP_UNFUSED,
    index_stream,
    late_fork,
    overlap_for,
    query_after_front,
    side_stream,
)
from .query_stage import (
    QUERY_HEADS,
    QueryStage,
    compile_front,
    compile_index,
    compile_norm,
    compile_query,
    compile_wait,
    front_kernel,
    gate_columns,
    rubin_dcp_unsplit,
    runs_split,
)
from .r1 import DsaBox, fi_buffers

logger = init_logger(__name__)

# Rubin-class devices: DSA sparse core rows whose DcpValue(pushed) spreads its merge
# (mla.dcp ``spread``: 16 / R CTAs per (head, 16-row tile), each merging R rows over
# the 16 sources and projecting them through W_UV) instead of one merge CTA per
# (head, 16 rows). Same weights, FP32 source order and per-row MMAs: bitwise.
# DCP16 value bench (4 real + 12 emulated sources, q8, us per call, per-head ->
# spread). Rows 32 (B4 x q8, the core's 1x16
# variant: 12 per-head merge CTAs -> 192 one-row CTAs): 9.59 -> 5.06 us per call,
# bitwise (DCPV4 row). The served C1 / C2 aggregated TP16 = DCP16 hours also spread
# rows 24, 40 and 48 (the core's other rows run the per-head merge).
CORE_SPREAD_ROWS = "8:1,16:1,24:1,32:1,40:1,48:1"
CORE_SPREAD = batch_table(CORE_SPREAD_ROWS)
# Rubin-class devices: rows of the speculative sparse core (SSC): the #63 merge's
# select launches the core before its round-1 poll and writes each row's cut word
# before its emission; the core gathers and scores this rank's local top-N meanwhile
# and keeps the survivors in the select's emission order (bitwise the stock core).
# Served where the core runs (rows <= 48: 2x16s3 solo rows, 1x16, 1x32;
# decode.ssc_variant) over the DeepSelect pack of the mailbox merge (rows == batch);
# other rows keep the stock chain. The served low-latency DCP16 rows 8-16 (B1-B2; 4n
# DCP16 k7: B1 -0.054 / -0.050, B2 -0.049 / -0.043 ms/step, hidden + draft md5 equal
# to the stock core), formerly K31DSC_SSC.
SSC_ROWS = batch_table("1-16:1")
_SSC_STATE: dict = {}
# SSC is launched before the round lands, so all of its CTAs and the select's (one per
# row, resident first) must fit at once: rows past this budget start only once the select
# exits and lose the overlap (1-GPU b16: 32 rows on 1x16 = 192 + 32 CTAs on 212
# SMs, push 15.0 vs stock 13.25 us). SSC_SM_MARGIN SMs stay free for the co-running
# kernels (the query side stream, DcpValue becoming resident).
SSC_SM_MARGIN = 4


def ssc_fits(batch, variant, heads, sms):
    """Whether the SSC core of ``variant`` at ``batch`` rows and the select fit the SMs."""
    splits, per_cta, _ = variant
    return batch * (heads // per_cta) * splits + batch <= sms - SSC_SM_MARGIN


def ssc_state(device, cap, box_words):
    """The SSC buffers of ``device`` (shared by every DSA layer, stream-ordered): the
    pack's row copy, the cut words and their reader counts (zero: armed)."""
    key = (torch.device(device).index, cap, box_words)
    if key not in _SSC_STATE:
        _SSC_STATE[key] = (
            torch.zeros((cap, box_words), dtype=torch.int32, device=device),
            torch.zeros(
                (512,), dtype=torch.int64, device=device
            ),  # cut, then saturation words
            torch.zeros((cap,), dtype=torch.int32, device=device),
        )
    return _SSC_STATE[key]


# No late query fork (overlap.QUERY_FORK_AT) on layers without the #63 merge, whose
# after_logits hook never fires there (the fork then waited for the join: D3-32 slice
# k3 M64, MlaQuery 24 us after the top-k). Same kernels, launch order only (bitwise).
EARLY_FORK_WITHOUT_MERGE = True
# LOCAL_LATE rows: local-query rows launch the all-head query
# (q_b GEMM, QueryUK, KV insert) on the side stream only after wq_b + DsaIndex are
# enqueued, so the index chain's small kernels are not queued behind the q_b GEMM's
# CTAs (D3-32 slice: DsaIndex 2.9 / 5.9 / 13.7 us at 128 / 256 / 384 rows beside it).
# Value: a rows table ("65-160:1"; "1" = every local row). Same-node ABBA (EP32 k3 24L
# slice, all local rows late): 128 rows -0.84 % (-5 us/layer), 256 -0.12 %, 384 +0.09 %.
# 65-160 rows (bitwise: launch order only). The three DSA defaults together
# (EARLY_FORK, LOCAL_LATE and
# sp.SP_LOCAL_QUERY 17-:local), same-node ABBA EP32 24L NVFP4 slice vs all off,
# B4 / B8 / B16 / B32: k3 -1.6 / -2.5 / -4.4 / -0.9 %, k7 -2.4 / -3.8 / -1.1 / -0.3 %.
LOCAL_LATE = batch_table("65-160:1")

_NOTED: set = set()


def note_once(kind, batch, message):
    """One startup log line per (kind, rows): proof of which path was captured."""
    if (kind, batch) not in _NOTED:
        _NOTED.add((kind, batch))
        logger.info("Kimi K3.1 DSA: %s", message % batch)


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
# Rubin-class devices (more SMs than GB300) under DCP: the #63 merge reads DeepGEMM's
# logits and DeepSelect's local top-N, not the fused DCP indexer's. GR100 DCP16 q8,
# one GPU at a DCP16 rank's shapes, exchanges stubbed, us per layer at 75K, block with
# the fused DCP indexer vs without (front overlap): M8 61.6 vs 60.8, M16 79.1 vs
# 64.2, M32 85.4 vs 69.8, M64 98.9 vs 70.5 (IndexerScore + IndexerLocalTopk 26-62 us
# at 16-64 rows, against DeepGEMM 6.0-6.6 + DeepSelect 4.0-4.3 + pack 1.4-1.7).
RUBIN_DCP_FUSED_INDEXER = False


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
    query_pdl=True,
    rearm=True,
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
    next kernel early (PDL). `query_pdl`: the query launches with PDL. `rearm`
    False: DcpValue leaves the q mailbox alone (the batch's query is
    local_query's, never published)."""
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
        )
        index_kernel = compile_index(batch, heads, pitch, index_kv)
        if dcp:
            args = heads, dcp, batch, specs[4], pitch, device, sms, q, q_heads
            value_kernel = compile_dcp_value(
                *args, fp8, lse_base_e, partials, cap, rearm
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


def exchanged(impl, topk, batch):
    """(slots, counts) when the stock op's DcpExchange hook (dsa_kernels.dcp_exchange,
    the predicate the indexer and the MLA impl share) served this step: `topk`
    then holds this rank's KV slots, not global ids. None: global ids to filter."""
    counts = getattr(impl, "dcp_local_topk_counts", None)
    valid = counts(batch) if counts is not None else None
    return None if valid is None else (topk[:batch], valid)


def fp4_scorer_policy(indexer, shapes, strict) -> list[str]:
    """Why the MXFP4 DCP scorer (IndexerScoreFp4) cannot serve `shapes` (empty:
    it serves all of them; it is all or none, as stage.fused is one FusedIndexer).
    No fallback: on a target deployment (`strict`) any reason raises, as every
    step would run DeepGEMM's paged logits instead; elsewhere a warning names it."""
    reasons = sorted(
        {
            f"{rows}x{q}: {reason}"
            for rows, q in shapes
            if (reason := fused_indexer_unsupported(indexer, rows, q, fp4=True))
        }
    )
    if reasons and strict:
        refuse("MXFP4 DCP scorer (IndexerScoreFp4)", "; ".join(reasons))
    if reasons:
        logger.warning_once(
            "Kimi K3.1 MXFP4 DCP scorer (IndexerScoreFp4) off, every shape runs "
            "DeepGEMM's paged logits: %s",
            "; ".join(reasons),
            scope="global",
        )
    return reasons


class PreparedDsa:
    """One K3.1 DSA layer. `attention`: the KimiK3DSAAttention; `pitches`: the
    packed projection pitch per batch; `queries`: the query lengths q (1 + the
    draft length under DSpark verify) prepared for every batch divisible by q;
    `kernels`: the FlashInfer sparse MLA kernels to pick from per batch (default:
    attn_fi.fi_kernels); `prims_ts_rows`: the prims_ts plans' row capacities
    (default: every batch on its own plan);
    `overlap`: a query overlap mode or "rows:mode" table (overlap.QUERY_OVERLAP).
    The round-1 runtime's arguments are taken too (r1.py): `core` "auto", its
    scratch (the last item a BF16 latent: FlashInfer's buffers are r1.fi_buffers)
    and its DSA DcpBox (wrapped in r1.DsaBox, whose DcpValue partials are
    `partials`; None: r1.AUTO_PARTIALS on FlashInfer sparse, else "bf16").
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
        core="auto",
        partials=None,
        priority=None,
        local=None,
        strict=False,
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
        if core != "auto":
            raise ValueError(f"Kimi K3.1 DSA core {core!r}: only auto is served")
        if dcp is not None and not hasattr(dcp, "mailboxes"):
            dcp = DsaBox(dcp, pitches, partials, fp8=self.fp8, verify_q=max(queries))
        if dcp is not None and PROJECTED in dcp.mailboxes and not self.fp8:
            raise ValueError(
                f'Kimi K3.1 specialized DSA: "proj" partials ({dcp.partials}) need '
                "the FLASHINFER_MLA_SPARSE backend"
            )
        self.box, self.parity = dcp, parity
        # local_query.LocalQuery (DCP only): its row counts compute every gathered
        # head's query on this rank (no q publish, QueryWait or q mailbox re-arm).
        if local is not None and dcp is None:
            raise ValueError("Kimi K3.1 DSA local query: DCP only")
        self.local = local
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
        *shared, fi = scratch
        if isinstance(fi, torch.Tensor):  # the round-1 scratch
            heads = dcp.q_heads if dcp is not None else self.heads
            topk = self.indexer.topk_tokens
            fi = fi_buffers(self.device, max(pitches), topk, heads)
        dcp_size = self.dcp if self.dcp > 1 else 0
        self.query_stage = QueryStage(
            attention, pitches, shared, self.fp8, self.nvfp4, dcp_size
        )
        # Under DCP on FlashInfer: the #63 merge's owned-row outputs (indexer_stage).
        merge_rows = max(pitches) if self.dcp > 1 and self.fp8 else 0
        self.indexer_stage = IndexerStage(self.indexer, merge_rows, self.impl)
        self.shapes = [(b, q) for b in pitches for q in queries if b % q == 0]
        self.fi = None
        # The split query (mla.query_wide): TP1 (many heads) at every batch, TP8
        # and DCP8 from SPLIT_FROM rows; never on the Rubin DCP decode below
        # WIDE_HEADS heads (the frozen reference's MlaQuery, overlap dcp_rubin).
        self.split = {
            (b, q): runs_split(self.heads, b, dcp_size, self.fp8, self.device)
            for b, q in self.shapes
        }
        if rubin_dcp_unsplit(self.heads, dcp_size, self.device):
            logger.info_once(
                "Kimi K3.1 specialized DSA (DCP %d, %d heads): split query off "
                "(Rubin DCP decode below 64 heads runs MlaQuery at every row, as "
                "the frozen reference; upstream split query is slower at 24-64)",
                dcp_size,
                self.heads,
                scope="global",
            )
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.rubin = sms > GB300_SMS
        self.overlaps = {
            (b, q): overlap_for(
                b,
                overlap,
                self.dcp > 1,
                self.heads >= 64,
                self.split[b, q],
                self.rubin,
            )
            for b, q in self.shapes
        }
        # The split query has no late mode (it follows no select) and, under DCP,
        # no serial one (it does not poll the q mailbox: QueryWait does).
        for shape, split in self.split.items():
            mode = self.overlaps[shape]
            if split and (mode in LATE or (mode == "serial" and self.dcp > 1)):
                self.overlaps[shape] = "front" if mode in FRONT else "fork"
        # DCP "front": the shapes whose MlaQuery forks after IndexFront (not on
        # Rubin, whose forked query launches after the merge's logits instead:
        # overlap.late_fork).
        self.after_front = {
            (b, q)
            for (b, q), mode in self.overlaps.items()
            if mode == "front"
            and not self.split[b, q]
            and not self.rubin
            and query_after_front(b, self.dcp)
        }
        # The batches whose indexer chain runs on the high-priority index stream
        # (`priority`: an overlap.INDEX_PRIORITY "rows:chain" table; forked query
        # modes under DCP only, where MlaQuery runs beside the chain).
        table = batch_table(priority) if priority else {}
        if set(table.values()) - {"chain"}:
            raise ValueError(f"Kimi K3.1 DSA index priority {priority!r}: not chain")
        self.prioritized = {
            (b, q)
            for (b, q), mode in self.overlaps.items()
            if self.dcp > 1 and mode in ("fork", "front") and table.get(b) == "chain"
        }
        if self.fp8:
            if kernels is None:
                kernels = fi_kernels(layer.kv_cache_dtype)
            dcp_size = self.dcp
            # TP1's 96 heads run head-padded to 128 (fi_heads; the pad heads are
            # zero), on every FlashInfer build.
            heads = dcp.q_heads if dcp is not None else fi_heads(self.heads)
            rows = {b: kernel_for(b, dcp_size > 1, kernels, heads) for b in pitches}
            self.cores = {(b, q): rows[b] for b, q in self.shapes}
            sharding = dcp_size, self.indexer.dcp_rank
            # The merge's rows are narrower than the top-k: plan both widths.
            merged = self.indexer_stage.serves_rows
            widths = (self.indexer_stage.dcp_rows.shape[1],) if merged else ()
            self.fi = FlashInferCore(
                self.impl,
                layer,
                heads,
                fi,
                rows,
                *sharding,
                widths=widths,
                capacities=prims_ts_rows,
            )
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
        self.late_query = None  # the pending late query fork (run_query)
        local_topk = self.indexer_stage.local_topk
        # No fallback: a target deployment (Rubin TP16 = DCP16, verify) never runs
        # the stock indexer op + filter or FlashInfer's chain on a shape the sparse
        # core serves (``strict``).
        # (`strict`: the deployment's strict coverage option, kimi_k3_strict_coverage)
        self.strict = strict and target_topology(
            self.rubin, self.dcp, self.dcp, max(queries)
        )
        if self.strict and self.fp8 and not self.indexer_stage.serves_rows:
            refuse(
                "DSA indexer (PreparedDsa)",
                "dcp_local_topk is 0 under DCP16 and no DcpExchange top-k: no #63 "
                "merge, every step would run the stock sparse_attn_indexer op and "
                "the Triton slot filter",
            )
        # The fused DCP indexer feeds the #63 merge (RUBIN_DCP_FUSED_INDEXER). On
        # an MXFP4 indexer cache its scorer (IndexerScoreFp4: DeepGEMM's logits bit
        # for bit) replaces DeepGEMM's under DCP everywhere, Rubin included; the
        # merge's DeepSelect + pack keep the local top-N (prepare_cache: run or refuse).
        fp4 = self.indexer.use_fp4_cache
        rubin_fused = not self.rubin or RUBIN_DCP_FUSED_INDEXER
        self.dcp_fused = bool(local_topk) and (rubin_fused or fp4)
        static = (
            fused_indexer_static_unsupported(self.indexer, *s, fp4) for s in self.shapes
        )
        # The fused TP indexer reads FP8 keys only (check_index_cache).
        fused = self.fp8 and not fp4
        fused = fused or (fp4 and self.dcp_fused)
        if fused and (self.dcp == 1 or self.dcp_fused) and not any(static):
            # The fused indexer's buffers (prepare_cache), shared by every layer,
            # sized for the longest context the KV cache can hold: reserved now, as
            # the specialized decode is built before vLLM profiles its memory for
            # the KV cache (only where prepare_cache can run it: its cache layout
            # aside, the same checks).
            args = self.indexer, self.device, max(pitches), local_topk
            reserve_fused_indexer(*args, blocks=kv_cache_blocks())
        # DCP "proj" partials: every gathered head's W_UV (collective), and the
        # rows of its bmm (dcp_stage.projected_rows).
        self.uv_gathered = dcp.value_weights(layer) if dcp else None
        if self.uv_gathered is not None:
            projected_rows(self.device, dcp.cap, dcp.size * self.heads)
        # The DSA sparse core (dsa_kernels.dsa_core.decode.build: on by policy) under
        # DCP on FlashInfer with the #63 merge: on the shapes of its variant table,
        # the steps merge_rows serves (the #63 merge, or DcpExchange's top-k) run
        # DsaCore and DcpValue(pushed) instead of QueryWait, FlashInfer's decode and
        # DcpValue's push: (batch, q) -> (variant, DcpValue(pushed), spread).
        self.dsac = self.dsac_rows = None
        self.dsa_layer = getattr(self.indexer, "dsac_layer", -1)
        self.core_kernels: dict = {}
        dsac = getattr(self.indexer, "dsac", None)
        # (its rows: the #63 merge, or DcpExchange's top-k without it: MergeRows)
        serves = self.indexer_stage.serves_rows
        if dsac is not None and self.fi is not None and serves and self.dcp > 1:
            from ....dsa_kernels.dsa_core.decode import MergeRows

            self.dsac = dsac
            self.dsac_rows = MergeRows(self.indexer_stage)
        # SSC (Rubin): its buffers, built here (never inside a capture)
        self.ssc = None
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        from ....dsa_kernels.dsa_core.decode import SSC_MAX_LOCAL_TOPK

        if (
            self.dsac is not None
            and SSC_ROWS
            and sms > GB300_SMS
            # (SSC cuts the #63 merge's candidates)
            and 0 < local_topk <= SSC_MAX_LOCAL_TOPK
            and local_topk % 32 == 0
        ):
            from vllm.models.kimi_k3.nvidia.ops.dcp_topk_merge.kernels import box_words

            cap = self.indexer_stage.dcp_rows.shape[0]
            self.ssc = ssc_state(self.device, cap, box_words(local_topk))
        # TP on FlashInfer: the fused decode indexer (prepare_cache; None: stock).
        self.fused: FusedIndexer | None = None
        # The wide value projection's rows (value_bmm), allocated before the KV
        # cache is sized.
        wide_values = any(value_bmm(self.heads, b) for b in pitches)
        if self.fp8 and self.dcp == 1 and wide_values:
            value_rows(self.device, max(pitches), self.heads)

    @property
    def query(self):
        """This layer's query rows (FlashInfer: FP8 [B, H, 576] bytes)."""
        return self.query_stage.query

    def prepare_cache(self, kv):
        caches = kv.view(torch.uint8), self.indexer.k_cache.kv_cache
        weights = self.query_stage.weights
        specs = tuple(layout(w) for w in (*weights, *caches))
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        unsupported = [fused_indexer_unsupported(self.indexer, *s) for s in self.shapes]
        check_index_cache(self.indexer, unsupported)
        scorer = self.dcp_fused and self.indexer.use_fp4_cache
        fp4_unsupported = fp4_scorer_policy(
            self.indexer, self.shapes if scorer else (), self.strict
        )
        fused = self.box is None and self.fp8
        fused = fused and not any(unsupported)
        if not fused:  # the late query follows the fused indexer's select
            # Without it (fp8_ds_mla, unsupported shapes) the TP default is the
            # stack's table from before the late modes (QUERY_OVERLAP_UNFUSED).
            for (batch, q), mode in self.overlaps.items():
                if mode in LATE:
                    mode = overlap_for(batch, QUERY_OVERLAP_UNFUSED)
                self.overlaps[batch, q] = mode
        unserved = []  # DSA sparse core shapes whose rows exchange "proj" partials
        for batch, q in self.shapes:
            args: tuple = (batch, self.heads, self.pitches[batch], specs)
            args += (self.device.index, q)
            partials = "bf16"
            if self.box is not None:
                args += (self.dcp, self.box.q_heads, sms)
                partials = self.box.mailbox(batch).format
            # trtllm-gen and the Rubin kernels (km, ts): base 2
            lse_base_e = self.cores[batch, q] not in ("trtllm", "km", "ts")
            overlap = self.overlaps[batch, q]
            cap = self.box.cap if self.box is not None else 64
            if self.is_local(batch) and overlap != "fork":
                raise ValueError(
                    f"Kimi K3.1 DSA local query at {batch} rows: overlap {overlap!r} "
                    "(fork only: QueryNorm writes its q_c rows)"
                )
            self.kernels[batch, q] = compile_core(
                *args,
                fp8=self.fp8,
                lse_base_e=lse_base_e,
                nvfp4=self.nvfp4,
                overlap=overlap,
                partials=partials,
                cap=cap,
                release=(batch, q) not in self.held(LATE),
                query_pdl=(batch, q) not in self.after_front,
                rearm=not self.is_local(batch),
            )
            if overlap != "serial" or batch <= FUSED_INDEX:
                self.overlap_kernels[batch, q] = self.compile_overlap(
                    batch, q, specs[6]
                )
            if self.dsac is not None and partials == "bf16":
                self.prepare_core(batch, q, specs[4], sms)
            elif self.dsac is not None and self.dsac.variant(batch, q):
                unserved.append(f"{batch}x{q}")
        rows = max(self.pitches)
        if fused:
            # Every mode but the late ones has the select right before the decode
            # (wait too: QueryWait runs only under DCP).
            hold = self.held(tuple(m for m in MODES if m not in LATE))
            # The select maps keys to rows of the MLA cache's pages (kv.shape[1]
            # tokens: 64, or the hybrid model's attention page, e.g. 9216).
            args = self.indexer, self.shapes, self.device, rows
            self.fused = FusedIndexer(*args, hold=hold, page=kv.shape[1])
        stage = self.indexer_stage
        if scorer:
            if not fp4_unsupported:
                # Logits only: DeepSelect + pack take the local top-N
                # (IndexerLocalTopk, even publishing into the mailbox itself, is
                # no faster: 1-node chain).
                stage.fused = FusedIndexer(
                    self.indexer,
                    self.shapes,
                    self.device,
                    rows,
                    local_topk=stage.local_topk,
                )
        elif self.dcp_fused and not any(unsupported):
            stage.fused = FusedIndexer(
                self.indexer,
                self.shapes,
                self.device,
                rows,
                local_topk=stage.local_topk,
                packed=True,
                page=kv.shape[1],
            )
        stage.warm(kv.shape[1])  # the merge's rows variant, before any capture
        self.log_policy(unsupported, fp4_unsupported if scorer else None)
        if unserved and self.strict:
            # No fallback: a shape the core's variant table lists but whose rows
            # exchange "proj" partials would quietly run FlashInfer's chain.
            refuse(
                "DSA sparse core",
                f'rows x q {" ".join(unserved)} exchange "proj" partials '
                f"({self.box.partials}), which the core does not push",
            )
        if unserved:
            logger.warning_once(
                "Kimi K3.1 DSA sparse core: rows x q %s exchange "
                '"proj" partials (%s), which the core does not push: they run '
                "FlashInfer's decode",
                " ".join(unserved),
                self.box.partials,
                scope="global",
            )
        return self

    def log_policy(self, unsupported, fp4_unsupported=None):
        """The per-batch policy at startup (once, global rank 0): per rows x q the
        query overlap, the index front and the sparse core; the DCP merge and the
        fused indexers; the indexer cache and the FP8 scales."""
        stage, shapes = self.indexer_stage, []
        for batch, q in self.shapes:
            mode = self.overlaps[batch, q]
            front = front_kernel(batch) if mode in FRONT else "none"
            shapes.append(f"{batch}x{q}:{mode}/{front}/{self.cores[batch, q]}")
        reasons = sorted({r for r in unsupported if r})
        logger.info_once(
            "Kimi K3.1 specialized DSA (DCP %d, %d SMs): rows x q:overlap/front/core "
            "%s; DCP merge rows N=%d; fused DCP indexer %s; fused TP indexer %s "
            "(unsupported: %s); MXFP4 DCP scorer %s; indexer cache %s; "
            "k_scale %s, q_scale %s",
            self.dcp,
            torch.cuda.get_device_properties(self.device).multi_processor_count,
            " ".join(shapes),
            stage.local_topk,
            "on" if stage.fused is not None else "off",
            "on" if self.fused is not None else "off",
            "; ".join(reasons) or "none",
            "n/a"
            if fp4_unsupported is None
            else f"off (unsupported: {'; '.join(fp4_unsupported)})"
            if fp4_unsupported
            else "on",
            tuple(self.indexer.k_cache.kv_cache.shape),
            getattr(self.layer, "_k_scale_float", None),
            getattr(self.layer, "_q_scale_float", None),
            scope="global",
        )
        if self.core_kernels:
            logger.info_once(
                "Kimi K3.1 specialized DSA: sparse core at rows x q %s (DSA layer %d)",
                " ".join(f"{b}x{q}" for b, q in sorted(self.core_kernels)),
                self.dsa_layer,
                scope="global",
            )
        if self.box is not None:
            box = self.box
            proj = [b for b in sorted(self.pitches) if box.mailbox(b).format != "bf16"]
            memory = ""
            if proj:
                assert self.uv_gathered is not None
                mail = box.mailbox(proj[0])
                mailbox = (mail.partial.nbytes + mail.lse.nbytes) / 2**20
                weights = self.uv_gathered[0].nbytes / 2**20
                memory = (
                    f" (mailbox {mailbox:.1f} MiB, W_UV {weights:.1f} MiB per layer)"
                )
            logger.info_once(
                'Kimi K3.1 specialized DSA: DcpValue partials %s, "proj" at rows %s%s',
                box.partials,
                " ".join(map(str, proj)) or "none",
                memory,
                scope="global",
            )

    def prepare_core(self, batch, q, uv, sms):
        """DcpValue(pushed) of a shape the DSA sparse core's table serves here."""
        variant = self.dsac.variant(batch, q)
        if variant is None or self.overlaps[batch, q] in LATE:
            return
        # Rubin: the spread merge (mla.dcp SPREAD: CTA z of a (head, 16-row tile)
        # merges and projects its own rows, the core pushes the LSEs in the wide
        # layout) at CORE_SPREAD rows; elsewhere one merge CTA per (head, 16 rows).
        spread = q > 1 and sms > GB300_SMS and batch in CORE_SPREAD
        box = self.box
        args = self.heads, self.dcp, batch, uv, self.pitches[batch], self.device.index
        value = compile_core_value(*args, sms, q, box.q_heads, box.cap, spread)
        self.core_kernels[batch, q] = variant, value, spread

    def core_step(self, batch, q):
        """The DSA sparse core's (variant, DcpValue(pushed), spread) of this step, or
        None: its shape is not served, or merge_rows does not give the core this
        step's rows (MergeRows.fits: the same on every rank)."""
        core = self.core_kernels.get((batch, q))
        if core is None:
            return None
        if not self.dsac_rows.fits(batch):
            if self.strict and full_capture():
                # No fallback: a captured core shape whose merge rows do not fit
                # would capture FlashInfer's chain instead.
                source = self.indexer_stage.merge_source(batch)
                refuse(
                    "DSA sparse core",
                    f"merge_rows does not give the core this step's rows ({source})",
                    Shape(batch, q),
                )
            return None
        return core

    def coverage_note(self, batch, q):
        """No fallback: the coverage log's note for this layer's attention at
        `batch` rows: the sparse core, or FlashInfer's chain and why."""
        kernel = self.cores.get((batch, q), "")
        if (batch, q) in self.core_kernels:
            return f"DSA sparse core {self.core_kernels[batch, q][0]}"
        if self.dsac is None:
            return f"FlashInfer {kernel} (sparse core off)"
        if self.dsac.variant(batch, q) is None:
            return (
                f"FlashInfer {kernel} (no sparse core variant: its table stops at "
                f"{self.dsac.rows} rows)"
            )
        if self.overlaps.get((batch, q)) in LATE:
            return f"FlashInfer {kernel} (late query overlap: the core is not built)"
        return f'FlashInfer {kernel} ("proj" partials: the core does not push them)'

    def sparse_dcp_core(self, core, cache, metadata, batch, q, join):
        """The DSA sparse core of a DCP step: this rank's rows of the #63 merge (or of
        DcpExchange's top-k), the query's join (its KV insert; the core polls every
        rank's q itself), then DsaCore over this rank's rows for every rank's
        gathered heads, its partial rows and LSEs pushed to their owners' DcpBox."""
        variant, _, spread = core
        md, box, p = metadata, self.box, self.parity
        kv, stride_rows = self.fi.rows(cache, md.block_size)
        stage = self.query_stage
        args = stage.q_fp8, stage.head_w, md, stride_rows, batch
        late, self.late_query = self.late_query, None
        ssc = None
        from ....dsa_kernels.dsa_core.decode import ssc_variant

        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        if (
            self.ssc is not None
            and SSC_ROWS.get(batch)
            and ssc_variant(variant)
            and ssc_fits(batch, variant, self.dsac.core.heads, sms)
        ):
            stage_ = self.indexer_stage
            merged = stage_.merge_rows(
                *args, q, release=True, after_logits=late, ssc=self.ssc[:2]
            )
            assert merged is not None, "merge_rows declined a step fits accepted"
            sel, counts = merged
            if stage_.ssc_applied:
                from ....dsa_kernels.dsa_core.ops import SscArgs

                cand, cut, ctr = self.ssc
                ssc = SscArgs(
                    cand,
                    cut,
                    ctr,
                    md.req_id_per_token,
                    md.block_table,
                    md.block_size,
                    stride_rows,
                    stage_.local_topk,
                    self.dcp,
                )
                note_once("ssc", batch, "SSC core at %d rows")
            else:
                note_once("ssc-stock", batch, "SSC NOT applied at %d rows (stock)")
        else:
            sel, counts = self.dsac_rows.rows(*args, q=q, after_logits=late)
        if join is not None:
            join()
        impl = self.impl  # FlashInfer's scales of this layer (attn_fi.trtllm)
        impl._prepare_mqa_kernel(self.layer, self.device)
        scales = impl.bmm1_scale, impl.bmm2_scale
        args = box.q[p], sel, counts, kv, scales, box, self.heads, p, batch
        if ssc is not None:
            self.dsac.run_ssc(variant, *args, ssc, lse_wide=spread)
        else:
            self.dsac.run(variant, *args, lse_wide=spread)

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

    def fused_core(self, cache, metadata, batch, q, join=None):
        """TP on FlashInfer: the fused decode indexer's physical rows, then the
        sparse decode -> the [B, H, 512] latent. `join`: what makes the sparse
        decode wait for the query (run_query)."""
        from vllm.forward_context import get_forward_context
        from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

        assert self.fused is not None
        assert metadata.block_size == self.fused.page, (
            metadata.block_size,
            self.fused.page,
        )
        decode: Any = get_forward_context().attn_metadata[self.indexer.k_cache.prefix]
        _, block_rows = flat_kv_row_view(cache, metadata.block_size)
        stage = self.query_stage
        args = stage.q_fp8, stage.head_w, decode.decode, metadata.block_table
        rows, valid = self.fused.run(*args, block_rows, batch, q)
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

    def compile_overlap(self, batch, q, index_spec):
        """The overlap kernels of a batch: (front, wait, norm). `front`: the fused
        index front (IndexFront / IndexFrontMma from the packed rows under front /
        late_front, IndexFrontMma from q_c under serial up to FUSED_INDEX
        rows) or None; `wait`: QueryWait under DCP (else None); `norm`:
        QueryNorm under fork / late (else None). Each kernel is compiled once per
        key and shared by every DSA layer (query_stage memoizes them)."""
        mode, pitch, device = self.overlaps[batch, q], self.pitches[batch], self.device
        first = wait = None
        with torch.accelerator.device_index(device.index):
            if self.box is not None:
                args = batch, self.heads, self.dcp, self.box.q_heads, self.fp8
                sms = torch.cuda.get_device_properties(device).multi_processor_count
                wait = compile_wait(*args, self.box.cap, sms)
            norm = None
            if mode in NORM:
                norm = compile_norm(batch, self.heads, pitch)
            fused = mode == "serial" and batch <= FUSED_INDEX
            if mode in FRONT or fused:
                weight = self.query_stage.index_projection.weight
                specs = layout(weight), index_spec
                normalized = mode not in FRONT
                first = compile_front(
                    batch, self.heads, pitch, *specs, device.index, normalized
                )
        return first, wait, norm

    def is_local(self, batch):
        """Whether batch rows run local_query's query of every gathered head."""
        return self.local is not None and batch in self.local.rows

    def run_local(self, projected, cache, slots, q):
        """local_query: QueryNorm's q_c rows on the compute stream (the indexer
        reads them), then on the query side stream every gathered head's FP8 query
        and this rank's KV insert. Returns what makes the sparse core wait for it."""
        stage, batch = self.query_stage, projected.shape[0]
        stage.run_norm(self.overlap_kernels[batch, q][2], projected)
        side = side_stream(self.device.index)

        def launch():
            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(side):
                self.local.run(stage.qc[:batch], projected, cache, slots)

        if LOCAL_LATE.get(batch) == 1:
            # launched by run_dcp right after run_index (on the index chain's stream)
            self.local_launch = launch
        else:
            launch()
        return lambda: torch.cuda.current_stream(self.device).wait_stream(side)

    def launch_local(self):
        """LOCAL_LATE: the deferred local query launch (run_local), once."""
        launch, self.local_launch = getattr(self, "local_launch", None), None
        if launch is not None:
            launch()

    def run_query(self, projected, cache, slots, q, publish=(), poll=True):
        """MlaQuery and the q_c rows per the overlap mode. Returns what makes the
        sparse core wait for the query (None: it is already in stream order).
        `poll`: QueryWait polls the q mailbox (DCP; not before the DSA sparse
        core, which polls it itself)."""
        stage, batch = self.query_stage, projected.shape[0]
        query, mode = self.kernels[batch, q][0], self.overlaps[batch, q]
        if mode == "serial":
            stage.run_query(query, projected, cache, slots, publish)
            return None
        first, wait, norm = self.overlap_kernels[batch, q]
        if not poll:
            wait = None
        if mode in LATE:  # MlaQuery inside the fused indexer's chain (fused_core)
            if mode in NORM:
                stage.run_norm(norm, projected)
            return lambda: stage.run_query(query, projected, cache, slots)
        mailbox = publish[:1]
        if mode == "wait":
            stage.run_query(query, projected, cache, slots, publish)
            if wait is None:
                return None
            return lambda: wait(*mailbox, stream(self.device))
        main = torch.cuda.current_stream(self.device)
        side = side_stream(self.device.index)
        if mode == "fork":
            stage.run_norm(norm, projected)

        def fork():
            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(side):
                stage.run_query(query, projected, cache, slots, publish)
                if wait is not None:
                    wait(*mailbox, stream(self.device))

        late = late_fork(batch, self.rubin, self.dcp > 1)
        if late and EARLY_FORK_WITHOUT_MERGE and not self.indexer_stage.serves_rows:
            # No #63 merge (dcp_local_topk 0: the SP DB decode, DcpExchange inside the
            # stock op): nothing calls after_logits, so a late fork would launch at the
            # join, serialized after the top-k. Fork beside the index chain instead.
            late = False
        if mode in ("fork", "front") and late:
            # forked after the merge's logits (overlap.QUERY_FORK_AT); the join
            # forks it first if the step took no merge
            pending = [fork]

            def launch():
                if pending:
                    pending.pop()()

            def join():
                launch()
                self.late_query = None
                torch.cuda.current_stream(self.device).wait_stream(side)

            self.late_query = launch
            return join
        side.wait_stream(main)
        with torch.cuda.stream(side):
            stage.run_query(query, projected, cache, slots, publish)
            if wait is not None:
                wait(*mailbox, stream(self.device))
        # The joining stream is the one the sparse core runs on (main, or the
        # index stream of a prioritized batch).
        return lambda: torch.cuda.current_stream(self.device).wait_stream(side)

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

    def dcp_core(
        self, cache, topk, metadata, batch, projected=None, join=None, q=1, query=None
    ):
        """Sparse decode of every rank's query heads (the gathered q mailbox) over the
        local shard into the DcpValue rows, LSE and per-row valid counts: on a
        per-tensor FP8 cache FlashInfer over this rank's flat rows, on fp8_ds_mla
        FlashMLA as the stock decode. `topk`: the global ids, or None with
        `projected`: on FlashInfer the indexer stage's DCP merge (#63) gives this
        rank's rows directly, else the stock op's global ids are filtered to them.
        `join`: what makes the sparse decode wait for the query (run_query);
        `query`: the gathered query rows (default the q mailbox)."""
        from vllm.v1.attention.backends.mla.flashmla_sparse import _fp8_kv_pages

        indexer, md = self.indexer, metadata
        if query is None:
            query = self.box.q[self.parity, :batch]
        if self.fi is not None:
            kv, stride_rows = self.fi.rows(cache, md.block_size)
            merged: tuple[Any, Any] | None = None
            if topk is None and self.indexer_stage.serves_rows:
                stage = self.query_stage
                args = stage.q_fp8, stage.head_w, md, stride_rows, batch
                late, self.late_query = self.late_query, None
                merged = self.indexer_stage.merge_rows(*args, q, after_logits=late)
            if merged is None and self.strict and full_capture():
                # No fallback: a captured step the #63 merge / DcpExchange decline
                # would capture the stock indexer op and the slot filter.
                source = self.indexer_stage.merge_source(batch)
                refuse(
                    "DSA indexer (PreparedDsa)",
                    f"merge_rows declined the step ({source})",
                    Shape(batch, q),
                )
            if merged is None:
                if topk is None:
                    topk = self.indexer_core(projected, batch)
                merged = exchanged(self.impl, topk, batch)
            if merged is None:
                interleave = indexer.cp_kv_cache_interleave_size
                args = topk, md, batch, stride_rows, interleave
                merged = self.fi.convert(*args)
            if join is not None:
                join()
            latent, lse = self.fi.decode(query, cache, *merged, md.block_size)
            return latent, lse, merged[1]
        if topk is None:
            topk = self.indexer_core(projected, batch)
        pages, stride_rows = _fp8_kv_pages(cache, md.block_size)
        slots, valid = exchanged(self.impl, topk, batch) or local_slots(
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

    def run_dcp(self, projected, out, cache, slots, index_slots, metadata, q):
        """`run` under DCP: the query publishes into the q mailbox and DcpValue
        merges every rank's partial rows of this rank's heads (global lengths)."""
        batch = projected.shape[0]
        reqs, box, p = batch // q, self.box, self.parity
        _, lengths, _ = pad_requests(reqs, metadata.block_table, metadata.seq_lens)
        _, index, value = self.kernels[batch, q]
        stage = self.query_stage
        publish = publish_args(box, p)
        sparse = self.core_step(batch, q) if self.dsac is not None else None
        query = None
        after_front = (batch, q) in self.after_front  # IndexFront, then the fork
        if self.is_local(batch):
            assert sparse is None, "the DSA sparse core polls the q mailbox"
            join = self.run_local(projected, cache, slots, q)
            query = self.local.query[:batch].view(torch.uint8)
        elif after_front:
            self.run_index(index, projected, index_slots, q)
            join = self.run_query(projected, cache, slots, q, publish, sparse is None)
        else:
            join = self.run_query(projected, cache, slots, q, publish, sparse is None)
        uv = stage.views[4]
        if sparse is not None:  # the DSA sparse core, then DcpValue(pushed)
            if not after_front:
                self.run_index(index, projected, index_slots, q)
            self.sparse_dcp_core(sparse, cache, metadata, batch, q, join)
            assert box.mailbox(batch).format == "bf16"
            buffers = self.fi.latent, self.fi.lse
            args = sparse[1], box, p, publish, self.heads, buffers, lengths[:reqs], uv
            return run_core_value(*args, projected, out)
        if (batch, q) not in self.prioritized:
            if not after_front:
                self.run_index(index, projected, index_slots, q)
            self.launch_local()
            args = cache, None, metadata, batch, projected, join, q
            core = self.dcp_core(*args, query=query)
        else:
            # wq_b through the sparse core on the high-priority index stream.
            main = torch.cuda.current_stream(self.device)
            hi = index_stream(self.device.index)
            hi.wait_stream(main)
            with torch.cuda.stream(hi):
                if not after_front:
                    self.run_index(index, projected, index_slots, q)
                self.launch_local()
                args = cache, None, metadata, batch, projected, join, q
                core = self.dcp_core(*args, query=query)
            main.wait_stream(hi)
        w_uv = None
        if box.mailbox(batch).format == PROJECTED:
            uv, w_uv = self.uv_gathered[1], self.uv_gathered[0]
        args = value, box, p, publish, self.heads, core, lengths[:reqs], uv
        return run_value(*args, projected, out, w_uv)

    def run(self, projected, out, *, cache, slots, index_slots, metadata, q=1):
        """`projected`: the packed projection rows; `out` [B, H * 128] gets the
        gated attention output; `slots` / `index_slots`: the MLA and indexer
        cache slots. Rows beyond the requests run as empty requests."""
        if self.box is not None:
            args = cache, slots, index_slots, metadata, q
            return self.run_dcp(projected, out, *args)
        batch, s = projected.shape[0], stream(self.device)
        reqs = batch // q
        _, lengths, _ = pad_requests(reqs, metadata.block_table, metadata.seq_lens)
        _, index, value = self.kernels[batch, q]
        stage = self.query_stage
        join = self.run_query(projected, cache, slots, q)
        self.run_index(index, projected, index_slots, q)
        if self.fused is not None:
            latent = self.fused_core(cache, metadata, batch, q, join)
        else:
            topk = self.indexer_core(projected, batch)
            if join is not None:
                join()
            latent = self.sparse_core(cache, topk, metadata, batch, q)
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
