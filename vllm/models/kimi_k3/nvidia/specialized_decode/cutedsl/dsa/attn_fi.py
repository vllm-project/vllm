# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer sparse MLA core of a K3.1 DSA layer (FLASHINFER_MLA_SPARSE): the FP8
query rows [B, H, 576] over the flat rows of the packed blocks (a per-tensor FP8 cache,
or on prims_ts only an nvfp4_ds_mla one), by FlashInfer's public
sparse MLA decodes, called directly with no allocation or extra kernel:

  convert     the top-k -> this rank's flat rows (a compacted prefix) and their
              counts, into the model's shared buffers on the compute stream (no
              index-group side stream or logical top-k event)
  prims_ts    BatchSparseMLADecodePagedTSWrapper on the stock decode's plan of the
              batch (the smallest of its row capacities that holds it: the plan
              fixes the split-KV schedule and so the BF16 partial roundings),
              planned at construction; the offsets are prepared, so a step
              launches the decode alone
  trtllm-gen  trtllm_batch_decode_with_kv_cache_mla (the stock workspace and
              multi-CTA KV counters)

Both write the latent straight into MlaValue's [B, H, 512] rows (TP) or DcpValue's
[B, 128, 512] rows and [B, 128] LSE (DCP: the q mailbox is already padded to the
kernel's 128 heads, so there is no head pad or unpad copy). A row this rank owns
none of (count 0) needs no masking: DcpValue reads the counts and drops it, whatever
its LSE (prims_ts returns -inf, trtllm-gen a finite garbage value).

The kernel is picked per (topology, rows) from ``FI_KERNEL`` among those that read
the cache (``fi_kernels``)."""

import bisect
import math
import os

import torch

from ..common.policy import batch_table

KERNELS = ("trtllm", "prims_ts")
# Sparse MLA kernel per decode batch (rows = requests x q: 5..60 are DSpark k=4
# verify batches, 1..8, 16, 32 and 64 decode batches), per topology. GB300, FlashInfer
# 0.7.2.dev20261029, the core alone (conversion + decode, L2 flushed), us at 32K
# context:
#   TP (12 heads)   rows      1     5     10    15    20    30    35    40    60    64
#     trtllm-gen           12.8  13.7  14.9  16.1  18.0  21.4  21.3  24.2  31.0  44.0
#     prims_ts             12.7  13.5  15.4  15.8  19.2  21.2  22.2  30.1  34.0  36.7
#   DCP8 (128 heads)
#     trtllm-gen           14.3  17.4  18.5  19.5  21.8  22.9  23.7  16.8  17.8  18.4
#     prims_ts             12.1  12.7  13.0  13.0  13.1  13.3  13.5  13.6  14.4  14.9
# (prims_ts on wider plans than the stock decode's at 21-31 TP / 3-19 DCP8 rows; 1.5K
# and 128K contexts pick the same kernel at all but a few TP batches within 1 us.)
# Whole layer (TP8, default overlap): prims_ts' split-KV decode reads its rows
# before its PDL wait, so the kernel before it must not launch it early
# (PreparedDsa.held) and it starts a launch later than trtllm-gen, which waits.
# late_front, us at 8K/32K/128K/AgentX (the merged stack, one allocation):
#   q5 R1 (5 rows)    trtllm 35.1/39.0/49.5/35.1   prims_ts 36.4/41.0/50.2/37.3
#   q1 M2             trtllm 34.5/37.8/49.0/39.8   prims_ts 36.0/39.3/49.3/41.2
#   q1 M4             trtllm 36.6/40.9/60.3/49.0   prims_ts 37.3/42.2/60.2/49.6
#   q5 R2 (10 rows)   trtllm 41.0/45.4/59.3/48.1   prims_ts 41.4/45.3/58.1/47.5
#   q5 R3 (15 rows)   trtllm 41.9/48.5/66.2/56.2   prims_ts 41.7/47.5/65.4/54.8
#   q1 M16            trtllm 47.8/61.1/107.9/82.1  prims_ts 46.6/57.4/107.7/81.0
#   q5 R4 (20 rows)   trtllm 47.5/58.0/75.6/62.2   prims_ts 54.7/63.4/80.6/68.6
# so trtllm-gen up to 9 rows and from 17, prims_ts at 10-16; earlier sweeps: at
# 30-35 rows prims_ts by 0-2.3, from 40 rows trtllm-gen by 0-5.6 again (R8 fork
# 59.2-106.6 vs 64.9-111.5).
#
# Precision: both kernels compute alike (E4M3 P at 448 of the running row max, FP32
# softmax sums and accumulation, BF16 split-KV partials and output: equal to the BF16
# ulp on one KV tile, test_flashinfer_kernels_share_precision), so a batch may run
# either only where their KV split schedules also agree, which sets where the P
# quantization re-anchors and the partials round. At 128 heads (DCP8) trtllm-gen
# splits each row's KV across CTAs up to 39 rows and prims_ts only on plans of up to
# 19 rows: at 20-39 rows prims_ts' unsplit rows err up to 1.4x stock's (trtllm-gen)
# against exact attention, so those batches run trtllm-gen (GB300 core alone, 2048
# keys: prims_ts 19.0-19.3 us vs 21.3-23.8; ~256 keys: 8.9-9.1 vs 16.5-18.4). At 12
# heads (TP) the policy's prims_ts batches err as trtllm-gen's (0.91-1.0x).
FI_KERNEL = {
    "tp": "1-9:trtllm,10-16:prims_ts,17-29:trtllm,30-39:prims_ts,40-63:trtllm,"
    "64:prims_ts,65-320:trtllm",
    "dcp": "1-19:prims_ts,20-39:trtllm,40-320:prims_ts",
}
# prims_ts plans: a plan serves any batch up to its rows, and FlashInfer picks its
# split-KV schedule from them and from the top-k width, so a batch runs on the plan
# the stock decode gives it (bit-identical output). A wider plan can be faster (DCP8
# 3..19 rows on a 20-row plan: 12-13 us, against 13.5-16.8 on their own; nvfp4 at 12
# heads 6-64 rows on the 128-row plan: 35-36, against 35-81), but its split-KV
# schedule rounds different BF16 partials.


def dsa_on_flashinfer(attention) -> bool:
    """Whether a KimiK3DSAAttention runs FLASHINFER_MLA_SPARSE (per-tensor FP8 query;
    per-tensor FP8 or nvfp4_ds_mla cache)."""
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
        FlashInferMLASparseImpl,
    )

    return isinstance(attention.mla_attn.mla_attn.impl, FlashInferMLASparseImpl)


def fi_kernels(kv_cache_dtype) -> tuple[str, ...]:
    """The sparse MLA kernels the specialized decode picks from per batch (FI_KERNEL):
    trtllm-gen and prims_ts on a per-tensor FP8 cache (trtllm-gen alone where
    FlashInfer cannot plan prims_ts: SM107, where FlashInfer 0.7.2 has no prims_ts
    sparse MLA and 0.7.3 accepts SM100 / SM103 only, as the stock decode there),
    prims_ts alone on an nvfp4_ds_mla one (no trtllm-gen kernel reads it)."""
    if kv_cache_dtype == "nvfp4_ds_mla":
        return ("prims_ts",)
    from vllm.utils.flashinfer import prims_ts_sparse_mla_format_error

    if prims_ts_sparse_mla_format_error("native") is not None:
        return ("trtllm",)
    return KERNELS


def kernel_for(rows, dcp, kernels):
    """The sparse MLA kernel of one batch: the measured choice among ``kernels`` (a
    "rows:kernel" batch table string: its entry for ``rows``, trtllm-gen elsewhere)."""
    if isinstance(kernels, str):
        return batch_table(kernels).get(rows, "trtllm")
    if len(kernels) == 1:
        return kernels[0]
    choice = batch_table(FI_KERNEL["dcp" if dcp else "tp"]).get(rows, "prims_ts")
    return choice if choice in kernels else kernels[0]


def plan_rows_for(rows, capacities=None):
    """The rows of the prims_ts plan that runs a batch of ``rows``: the smallest of
    the stock decode's row ``capacities`` that holds it (None: its own)."""
    if not capacities:
        return rows
    capacity = bisect.bisect_left(capacities, rows)
    assert capacity < len(capacities), (rows, capacities)
    return capacities[capacity]



# K31DSC_MLAT (SOL B4 MLA-T, served "ts" sparse MLA): comma list of sparse_mla_ts_mlat knobs.
#   sdb  - S double buffer (Q latent atoms 2-3 as SS operands, 5 KV stages): bitwise vs
#          sparse_mla_ts (LSE and latent), VR200 1 GPU 16.6/17.9/29.1 -> 15.5/16.9/26.8 us at
#          128/212/256 rows.
#   lazy - lazy rescale (P = E4M3(28 x 2^(x - m_stale)), the max moves on a > 2^4 jump): NOT
#          bitwise (latent max abs 4.3e-3, err vs FP32 = stock); sdb+lazy 12.2/14.0/21.9 us.
#          Q3-class until the numerics ladder passes: not for submission runs.
# Unset / empty: the stock kernel.
_MLAT_INDEX = {"sdb": 16, "lazy": 19}


def mlat_knobs() -> tuple:
    from .fm_flags import flag

    names = [n for n in flag("K31DSC_MLAT").split(",") if n.strip()]
    if not names:
        return ()
    knobs = [0] * 20
    for n in names:
        knobs[_MLAT_INDEX[n.strip()]] = 1
    return tuple(knobs)


class _Plans:
    """prims_ts plans shared by every DSA layer: one per (device, rows, heads, cache
    format, top-k width, LSE), each planned for its exact row count (its schedule is
    the one FlashInfer picks for that many decode rows). The layers run one at a
    time on one stream, so the plans of a ``plan`` call share one workspace."""

    def __init__(self):
        self.plans: dict[tuple, object] = {}

    def plan(self, device, shapes, fmt, topk):
        """Plan every (plan rows, heads, lse) of ``shapes`` not yet planned."""
        from flashinfer.attention.prims_ts import (
            BatchSparseMLADecodePagedTSWrapper,
            get_prims_ts_sparse_mla_decode_workspace_size,
        )

        key = fmt, topk
        todo = [s for s in shapes if (device, *s, *key) not in self.plans]
        if not todo:
            return
        kwargs = dict(
            max_q_len=1,
            q_dtype=torch.float8_e4m3fn,
            max_topk=topk,
            packed_query=True,
            qk_rope_head_dim=64,
            kv_cache_format=fmt,
        )
        size = max(
            get_prims_ts_sparse_mla_decode_workspace_size(
                device, rows, heads, return_lse=lse, **kwargs
            )
            for rows, heads, lse in todo
        )
        workspace = torch.empty(size, dtype=torch.uint8, device=device)
        for rows, heads, lse in todo:
            plan = BatchSparseMLADecodePagedTSWrapper(workspace)
            plan.plan(device, rows, heads, return_lse=lse, **kwargs)
            self.plans[device, rows, heads, lse, *key] = plan

    def get(self, device, rows, heads, lse, fmt, topk):
        return self.plans[device, rows, heads, lse, fmt, topk]


def _offsets(capacity, rows, device):
    """The packed-query offsets of ``rows`` one-token rows in a plan of
    ``capacity``: [0, 1, ..., rows, ..., rows]."""
    offsets = torch.arange(capacity + 1, dtype=torch.int32, device=device)
    return offsets.clamp_(max=rows)


PLANS = _Plans()


class FlashInferCore:
    """One layer's FlashInfer sparse core. ``impl`` / ``layer``: its
    FlashInferMLASparseImpl and attention layer; ``heads``: the query heads per
    row (the q mailbox's padded heads under DCP); ``buffers``: the model's shared
    flat rows [R, K], their counts [R], the latent [R * heads * 512] (BF16) and,
    under DCP, the LSE [R * heads] (FP32); ``kernels``: {rows: kernel}; ``dcp``,
    ``rank``: the KV cache's DCP sharding; ``capacities``: the stock decode's
    prims_ts row capacities (``plan_rows_for``); ``widths``: the index widths
    ``decode`` may get (default the buffers' top-k; e.g. also the DCP top-k
    merge's rows)."""

    def __init__(
        self,
        impl,
        layer,
        heads,
        buffers,
        kernels,
        dcp=1,
        rank=0,
        capacities=None,
        widths=(),
    ):
        self.impl, self.layer, self.heads = impl, layer, heads
        self.slots, self.valid, self.latent, self.lse = buffers
        self.kernels, self.dcp, self.rank = kernels, dcp, rank
        self.fmt = getattr(impl, "prims_ts_format", "native")
        self.topk = self.slots.shape[1]
        self.device = self.slots.device
        # trtllm-gen carves the LSE of a DCP launch from the shared workspace's
        # softmax-stats slab unchecked, and ``trtllm`` launches a batch at once.
        slab_rows = getattr(impl, "lse_slab_rows", None)
        widest = max((m for m, k in kernels.items() if k == "trtllm"), default=0)
        if dcp > 1 and slab_rows is not None and widest > slab_rows:
            raise ValueError(
                f"Kimi K3.1 DSA FlashInfer core: a {widest}-row trtllm-gen batch "
                f"exceeds the {slab_rows} rows of the sparse MLA workspace's "
                "softmax-stats slab (trtllm_gen_lse_slab_rows)"
            )
        batches = [m for m, k in kernels.items() if k == "prims_ts"]
        plan_rows = {m: plan_rows_for(m, capacities) for m in batches}
        # {rows: (plan rows, packed-query offsets)}
        self.plan_rows = {
            m: (plan_rows[m], _offsets(plan_rows[m], m, self.device)) for m in batches
        }
        shapes = {(r, heads, dcp > 1) for r, _ in self.plan_rows.values()}
        if dcp > 1 and not mlat_knobs():
            # RowPipe: the DCP exchange's top-k publishes its rows to sparse_mla_ts here
            from vllm.models.kimi_k3.nvidia.dsa_kernels.dcp_exchange.decode import (
                rowpipe_register,
            )

            rowpipe_register(m for m, k in kernels.items() if k == "ts")
        self.widths = sorted({self.topk, *widths})
        for width in self.widths if shapes else ():
            PLANS.plan(self.device, sorted(shapes), self.fmt, width)

    def convert(self, topk, metadata, rows, stride_rows, interleave):
        """The top-k ids -> this rank's flat rows of the packed blocks (a compacted
        prefix; under DCP the global ids this rank owns, ``interleave`` tokens per
        rank in turn) and their counts."""
        from vllm.v1.attention.backends.mla.sparse_utils import (
            triton_convert_req_index_to_global_index,
        )

        slots, valid = self.slots[:rows], self.valid[:rows]
        triton_convert_req_index_to_global_index(
            metadata.req_id_per_token[:rows],
            metadata.block_table,
            topk[:rows],
            BLOCK_SIZE=metadata.block_size,
            BLOCK_STRIDE_ROWS=stride_rows,
            NUM_TOPK_TOKENS=self.topk,
            dcp_size=self.dcp,
            dcp_rank=self.rank,
            cp_kv_cache_interleave_size=interleave,
            return_valid_counts=True,
            out=slots,
            valid_counts_out=valid,
        )
        return slots, valid

    def run(self, query, cache, topk, metadata):
        """``query`` [B, heads, 576] (FP8 bytes) over the packed ``cache`` at the
        top-k ids ``topk`` -> the latent [B, heads, 512] (and under DCP its LSE
        [B, heads] in the kernel's base)."""
        assert topk.shape[1] == self.topk
        stride_rows = self.rows(cache, metadata.block_size)[1]
        rows = query.shape[0]
        slots, valid = self.convert(topk, metadata, rows, stride_rows, 1)
        return self.decode(query, cache, slots, valid, metadata.block_size)

    def rows(self, cache, block_size):
        """The flat rows of the packed ``cache`` and the rows per block stride."""
        from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

        view = torch.float8_e4m3fn if self.fmt == "native" else torch.uint8
        return flat_kv_row_view(cache.view(view), block_size)

    def decode(self, query, cache, slots, valid, block_size):
        """The sparse decode of ``query`` over this rank's flat rows ``slots`` of
        the packed ``cache`` (a compacted prefix of ``valid`` per row; e.g. from a
        fused top-k that emits them) -> as ``run``."""
        rows, heads = query.shape[0], self.heads
        assert query.shape[1] == heads
        kv, stride_rows = self.rows(cache, block_size)
        query = query.view(torch.float8_e4m3fn)
        latent = self.latent[: rows * heads * 512].view(rows, heads, 512)
        lse = None
        if self.dcp > 1:
            lse = self.lse[: rows * heads].view(rows, heads)
        if self.kernels[rows] == "prims_ts":
            self.prims_ts(query, kv, slots, valid, latent, lse)
        elif self.kernels[rows] == "km":
            self.keys_on_m(query, kv, slots, valid, latent, lse)
        elif self.kernels[rows] == "ts":
            self.latent_q_tmem(query, kv, slots, valid, latent, lse)
        else:
            self.trtllm(query, kv, stride_rows, slots, valid, latent, lse, block_size)
        return latent, lse

    def keys_on_m(self, query, kv, slots, valid, latent, lse):
        """sparse_mla_km: the Rubin keys-on-M sparse MLA over the 96 real heads (the
        trtllm-gen arithmetic: E4M3 P at 448 of the running max, FP32 sums, one
        unsplit pass per row as trtllm-gen at these row counts; base-2 LSE)."""
        from .sparse_mla_km import H, sparse_mla_decode_km

        impl = self.impl
        if lse is None or self.fmt != "native" or self.heads < H:
            raise ValueError(
                f"Kimi K3.1 DSA keys-on-M sparse MLA: DCP LSE, a per-tensor FP8 cache "
                f"and >= {H} query heads (got heads {self.heads}, {self.fmt})"
            )
        impl._prepare_mqa_kernel(self.layer, query.device)
        sparse_mla_decode_km(
            query.view(torch.uint8),
            kv.view(torch.uint8),
            slots,
            valid,
            latent,
            lse,
            impl.bmm1_scale,
            impl.bmm2_scale,
        )

    def latent_q_tmem(self, query, kv, slots, valid, latent, lse):
        """sparse_mla_ts: the Rubin latent-Q-in-TMEM sparse MLA over the 96 real heads
        (the trtllm-gen arithmetic as ``km``: E4M3 P at 448 of the running max per
        128-key tile, FP32 sums, one unsplit pass per row; base-2 LSE)."""
        from .sparse_mla_ts import HS, sparse_mla_decode_ts

        knobs = mlat_knobs()
        if knobs:
            from .sparse_mla_ts_mlat import sparse_mla_decode_ts
        impl = self.impl
        if lse is None or self.fmt != "native" or self.heads != HS:
            raise ValueError(
                f"Kimi K3.1 DSA latent-Q sparse MLA: DCP LSE, a per-tensor FP8 cache and "
                f"{HS} mailbox heads (got heads {self.heads}, {self.fmt})"
            )
        impl._prepare_mqa_kernel(self.layer, query.device)
        rp_words = 0
        if not knobs:
            # RowPipe: claim rows as the top-k finishes them (PDL behind topk_v2)
            from vllm.models.kimi_k3.nvidia.dsa_kernels.dcp_exchange.decode import (
                rowpipe_take,
            )

            rp_words = rowpipe_take(valid, query.shape[0])
        sparse_mla_decode_ts(
            query.view(torch.uint8),
            kv.view(torch.uint8),
            slots,
            valid,
            latent,
            lse,
            impl.bmm1_scale,
            impl.bmm2_scale,
            knobs=knobs or ((0,) * 14 + (1,) if rp_words else ()),
            rp_words=rp_words,
        )
        if knobs:
            from .fm_flags import CHECK

            if CHECK:
                self._mlat_check(query, kv, slots, valid, latent, lse, knobs)

    def _mlat_check(self, query, kv, slots, valid, latent, lse, knobs):
        """K31DSC_FM_CHECK: the stock sparse_mla_ts into scratch, compared with the MLA-T
        variant's latent (BF16, heads 0..95) and LSE (FP32)."""
        from .fm_flags import compare
        from .sparse_mla_ts import sparse_mla_decode_ts as stock

        impl = self.impl
        rows = query.shape[0]
        buf = getattr(self, "_chk_buf", None)
        if buf is None or buf[0].shape[0] < rows:
            buf = (torch.zeros_like(latent), torch.zeros_like(lse))
            self._chk_buf = buf
        lat, ls = buf[0][:rows], buf[1][:rows]
        stock(query.view(torch.uint8), kv.view(torch.uint8), slots, valid, lat, ls,
              impl.bmm1_scale, impl.bmm2_scale)
        tag = "mlat_" + "_".join(str(i) for i, v in enumerate(knobs) if v)
        h = 96
        compare(f"{tag}.latent.r{rows}", latent[:, :h], lat[:, :h], as_float=torch.bfloat16)
        compare(f"{tag}.lse.r{rows}", lse[:, :h], ls[:, :h], as_float=torch.float32)

    def prims_ts(self, query, kv, slots, valid, latent, lse):
        layer = self.layer
        capacity, offsets = self.plan_rows[query.shape[0]]
        key = self.heads, lse is not None, self.fmt, slots.shape[1]
        plan = PLANS.get(self.device, capacity, *key)
        descale = layer._k_scale_float if self.fmt == "native" else 1.0
        plan.run(
            query,
            kv,
            slots,
            valid,
            qo_indptr=offsets,
            softmax_scale=self.impl.scale * layer._q_scale_float * descale,
            output_scale=descale,
            out=latent,
            lse=lse,
            validate=False,
        )

    def trtllm(self, query, kv, stride_rows, slots, valid, latent, lse, block_size):
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache_mla

        from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import _kv_counters

        impl, width = self.impl, slots.shape[1]
        impl._prepare_mqa_kernel(self.layer, query.device)
        # Block sizes and strides are aligned to 32 rows.
        page = math.gcd(stride_rows, block_size, 64)
        pages = kv.view(-1, page, kv.shape[-1])
        extra = _kv_counters(query.shape[0], self.heads, query.device)
        if lse is not None:
            extra["lse"] = lse
        trtllm_batch_decode_with_kv_cache_mla(
            query=query.unsqueeze(1),
            kv_cache=pages.unsqueeze(1),
            workspace_buffer=impl._workspace_buffer,
            qk_nope_head_dim=impl.qk_nope_head_dim,
            kv_lora_rank=impl.kv_lora_rank,
            qk_rope_head_dim=impl.qk_rope_head_dim,
            block_tables=slots.unsqueeze(1),
            seq_lens=valid,
            max_seq_len=width,
            out=latent.unsqueeze(1),
            bmm1_scale=impl.bmm1_scale,
            bmm2_scale=impl.bmm2_scale,
            sparse_mla_top_k=width,
            return_lse=lse is not None,
            **extra,
        )
