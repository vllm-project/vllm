# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""DcpExchange's top-k in the Kimi K3.1 DSA decode under DCP (any interleave).

One `DcpxDecode` per model (one set of symmetric mailboxes, every DSA layer in
turn; the device epochs make CUDA graph replays carry no host state). On pure-decode
steps of at most `cap` rows it replaces the stock local top-k + generic all-gather
merge + `triton_filter_and_convert_dcp_index` (or the #63 one-round DCP top-k
merge) by `DcpExchange.topk_v2` (csrc/topk_v2.cuh: one CTA per row, one NVLink
round whose message also carries the tie band; exact tiers otherwise; the same
selection and output as `topk_merge`) on the bf16 indexer logits. Its output is
already this rank's KV slots (through the MLA block table, as
`triton_filter_and_convert_dcp_index` maps them) and their count, so it is
independent of the interleave. Hooks: the indexer op's decode branch
(`sparse_attn_indexer.DCP_DECODE_TOPK_HOOKS`), the sparse MLA layer's DCP
conversion (`SparseMLACommonImpl.dcp_local_topk_counts`) and
`PreparedDsa.dcp_core`.

The selection is the stock one: the exact global top-K of the logits, ties at the
K-th key by ascending global token id. That is the stock merge's rule (its stable
select over the gathered (key, global id) candidates) on every row where no rank's
local top-K cut falls inside the tie group; where one does, stock's persistent_topk
keeps an arbitrary subset of that rank's ties (atomicAdd order), and this selection
is the stock outcome where each rank keeps its lowest-id ties
(test_k31_dcp_exchange: _check_stock).

Policy (`wanted`, no switch): built only with the Kimi K3 specialized decode
selected (`build` runs from `build_specialized_decode`), on a decode instance (not
a prefill-only P/D producer) under 1 < DCP == TP (head owner = rank) on SM107 (Rubin,
where it was measured), where DeepGEMM's MX-scaled MQA logits give bf16 logits and
the indexer emits them as bf16 (`indexer_logits_dtype` bfloat16: the stock op's
decode steps hand the hook its logits), except at the DCP sizes of MERGE_DCP (where
the #63 merge is faster at every measured row); the pure-decode steps of up to
`topk_cap` rows. Other layouts keep the stock DCP path,
logged. Every top-k row takes the one-round exchange (window centred at each rank's
local estimate of the K-th key; its mailbox holds every row of `cap`); rows whose
keys a CTA would stream from global memory past `ops.TOPK_PREPASS_ROW_KEYS` take the
balanced pre-pass (`ops.topk_prepass`; same output either way).
"""

from __future__ import annotations

from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# Serving spin deadline (s): long enough that a rank stalled on the host (cold JIT, GC,
# a P/D handshake) only delays its peers, as a stock collective would. The kernels'
# own 5 s default applies to tests and the build-time warmup only.
SERVING_SPIN_S = 600.0
# DCP sizes that keep the stock #63 one-round DCP top-k merge (stock ties too; the DSA
# sparse core reads it) at every step: no DcpExchange is built there.
# 16-rank step (TP16 = DCP16, AgentX, new drafter, stock-precision sparse core; us per
# step, exchange / #63 merge, both with stock ties, same node): q8 B1 M8 5289 / 4919,
# B2 M16 7205 / 6805, B4 M32 9499-9551 / 9091-9092, B8 M64 11750-11793 / 11310-11312,
# B16 M128 16936 / 16295, B32 M256 20569 / 20019; q4 B32 M128 16516 / 15868, B64 M256
# 20848 / 20288, B128 M512 29634 / 28788. The stock tie rule's extra NVLink round costs
# the exchange 8.3-9.2 us per call at DCP16 q8 rows 8-64 (ties straddle ranks on every
# row of bf16 logits), 1.3-8.2 at q4 rows 64-512, 13.8-14.8 at DCP4 rows 512.
# DCP4 keeps the exchange: C512's TP4 x DCP4 x DP4 step (16 GPUs, q4, rows per DP
# rank, same node, exchange / #63 merge) M128 26595 / 27576, M256 34041 / 34661.
MERGE_DCP = frozenset({16})
# Most bf16 keys a top-k CTA stages in shared memory (the kernel's 96 KB opt-in), and
# a bound on its static shared memory (bytes).
SMEM_KEYS = 48 * 1024
STATIC_SMEM = 20 * 1024
# 256-thread top-k CTAs per SM (Rubin: 1024 threads per SM): without TKDYN tickets the
# exchange serves at most one wave of single-CTA rows; with them (the csrc default) it
# serves every row of ``cap`` (DcpxDecode.topk_cap).
TOPK_CTAS_PER_SM = 4
# Keep a step's top-k rows within one wave of co-resident clusters (smaller clusters
# above the co-resident count; ``DcpxDecode.launch_params``).
FIT_WAVE = True

# RowPipe: above the 1024-thread top-k grid (T > 212 rows) topk_v2
# appends each finished row to a ready queue (release flag per position) and releases its
# dependents early; the latent-Q sparse MLA (sparse_mla_ts, knob rp 1), launched with PDL right
# behind it, claims rows in completion order from SMs the top-k CTAs leave, instead of starting
# after the whole top-k grid. 4-GPU DCP4 chain (topk start -> MLA end, served dumps, frn cases)
# vs the serial chain: B48 -5..-8, B54 -13..-15, B56 -19..-21, B64 -17..-24, B72 -4..-8 us per
# layer; bitwise (row math unchanged). Every published launch must be consumed by the next
# sparse_mla_ts call of the same rows (it re-arms the flags): the MLA side registers the rows
# it serves with sparse_mla_ts (rowpipe_register) and takes the words (rowpipe_take); a
# publication nothing consumed is re-zeroed (stream-ordered) before the next launch.
# Rubin-class devices (more SMs than GB300's 152) publish (the served high-throughput
# decode's value, formerly K31_ROWPIPE=1; bitwise): it fires at 212 < rows <= 424
# (B27-B53 at DCP4 q8; in step B44-B52 -0.040..-0.057 ms per 24 layers).
ROWPIPE = True
# RowPipe: the TKDYN ticket walk (rows > resident top-k CTAs: C768 B54-B56) in its
# own one-body kernel (k31dcpx_rpt copy, the development branch's row body): 2 publishes rows there too
# (with ROWPIPE), 1 = that kernel without publication (control), 0 = the stock ticket
# kernel. Served 2 (formerly K31_ROWPIPE_TK=2; 4n EP16 B56 -0.26 ms/step, bitwise).
ROWPIPE_TK = 2
# The top-k long-row candidate pass (the k31dcpx_lr copy; csrc
# set_topk_lr): bitwise (same candidates, order and counts); static walk only (rows
# nwide < T <= resident). Served 1 on Rubin (formerly K31_TOPK_LR=1; 1n long-row
# B44-B52 -0.021..-0.028 ms per 24 layers).
TOPK_LR = 1
# Above this many SMs (GB300's 152) the exchange runs the Rubin top-k options above.
RUBIN_MIN_SMS = 153
_RP_ROWS: set[int] = set()
_RP_LIVE: list = [None]


def _full_graph_forward() -> bool:
    """Whether this forward is being captured as one FULL CUDA graph: the runner captures
    FULL graphs under CUDAGraphMode.NONE inside torch.cuda.graph (specialized_decode
    shapes.full_capture: capturing and not PIECEWISE). Every DSA layer's sparse_mla_ts
    consumer is captured in the same graph, so a publication there is always consumed;
    eager forwards (warmups, profile runs) and PIECEWISE forwards never publish. (The
    first form compared cudagraph_runtime_mode with FULL, which the runner never sets
    during these captures: 0 publications.)"""
    from vllm.models.kimi_k3.nvidia.specialized_decode.shapes import full_capture

    return full_capture()


def rowpipe_register(rows) -> None:
    """Rows whose DCP sparse MLA is sparse_mla_ts with RowPipe (attn_fi.FlashInferCore)."""
    _RP_ROWS.update(int(r) for r in rows)


def rowpipe_take(valid: torch.Tensor, rows: int) -> int:
    """The RowPipe words of the pending top-k launch for this sparse MLA call (0: none).
    ``valid``: the call's per-row counts (the exchange's counts when it published)."""
    dx = _RP_LIVE[0]
    if dx is None or dx.rp_pending is None:
        return 0
    prow, words = dx.rp_pending
    if rows != prow or valid.data_ptr() != dx.counts.data_ptr():
        # not this publication's consumer: run without RowPipe (after the top-k completes).
        # Re-zero the RowPipe words here, stream-ordered after the top-k, so no flag
        # outlives this forward (a later graph's consumer must never see them).
        dx.rp_pending = None
        dx.rp_fwd[3] += 1
        dx.ex.ext.topk_v2_rp_reset()
        if ("skip", rows, prow) not in dx.rp_said:
            dx.rp_said.add(("skip", rows, prow))
            logger.info(
                "Kimi K3.1 RowPipe: sparse_mla_ts of %d rows skips a %d-row publication "
                "(counts %s)",
                rows,
                prow,
                "match" if valid.data_ptr() == dx.counts.data_ptr() else "differ",
            )
        return 0
    dx.rp_pending = None
    dx.rp_fwd[1] += 1
    # served-path evidence (M29): once per row count
    if ("take", rows) not in dx.rp_said:
        dx.rp_said.add(("take", rows))
        logger.info("Kimi K3.1 RowPipe: sparse_mla_ts consumes %d rows", rows)
    return words


def wanted(vllm_config) -> bool:
    """Whether the model builds a DcpxDecode (the module docstring's policy). A
    prefill-only instance never decodes."""
    parallel = vllm_config.parallel_config
    dcp = parallel.decode_context_parallel_size
    if dcp <= 1:
        return False
    kv_transfer = getattr(vllm_config, "kv_transfer_config", None)
    if (
        kv_transfer is not None
        and kv_transfer.is_kv_producer
        and not kv_transfer.is_kv_consumer
    ):
        return False
    from vllm.platforms import current_platform

    cap = current_platform.get_device_capability()
    if cap is None or (cap.major, cap.minor) != (10, 7):
        logger.info_once(
            "Kimi K3.1 DSA decode: DcpExchange off (measured on SM107 only); stock "
            "DCP path"
        )
        return False
    if dcp != parallel.tensor_parallel_size:
        logger.info_once(
            "Kimi K3.1 DSA decode: DcpExchange off (needs DCP == TP, got DCP%d / "
            "TP%d); stock DCP path",
            dcp,
            parallel.tensor_parallel_size,
        )
        return False
    if dcp in MERGE_DCP:
        logger.info_once(
            "Kimi K3.1 DSA decode: DcpExchange off at DCP%d (the #63 merge is faster "
            "at every measured row); stock DCP path",
            dcp,
        )
        return False
    from vllm.utils.deep_gemm import mqa_logits_use_mx_scales

    if not current_platform.is_cuda() or not mqa_logits_use_mx_scales():
        logger.info_once(
            "Kimi K3.1 DSA decode: DcpExchange off (its top-k reads the bf16 logits of "
            "DeepGEMM's MX-scaled MQA logits); stock DCP path"
        )
        return False
    attention = getattr(vllm_config, "attention_config", None)
    logits = (
        attention.resolve_indexer_logits_dtype("float32")
        if attention is not None
        else "float32"
    )
    if logits != "bfloat16":
        logger.info_once(
            "Kimi K3.1 DSA decode: DcpExchange off (indexer_logits_dtype %s: its "
            "top-k reads bf16 indexer logits; set --attention-config "
            '\'{"indexer_logits_dtype": "bfloat16"}\'); stock DCP path',
            logits,
        )
        return False
    return True


class DcpxDecode:
    def __init__(self, vllm_config, device: torch.device, heads: int, topk: int):
        from vllm.distributed import get_dcp_group, get_tp_group

        from .ops import DcpExchange, _load_ext

        group = get_dcp_group()
        self.W, self.rank = group.world_size, group.rank_in_group
        if group.world_size != get_tp_group().world_size or (
            group.rank_in_group != get_tp_group().rank_in_group
        ):
            raise ValueError("DcpExchange decode needs DCP == TP (head owner = rank)")
        # Rows whose global context is below this would start at the octave round
        # (R8) instead of the 4-octave coarse window: every row does. Indexer logits
        # of long contexts span more than 4 octaves above the K-th key (TP4/DCP4,
        # 8 real layers, AgentX contexts: every row fell back to R8 after the coarse
        # window), so the coarse round is wasted: 55 -> 40 us per call at M8, 99 ->
        # 65 us at M128.
        self.small_ctx = 1 << 30
        self.fit_wave = FIT_WAVE
        # topk_merge reads bf16 logits: DeepGEMM's MX-scaled MQA logits kernels (SM100
        # family) return bf16 (``wanted`` checked them). Decided here, not per step:
        # once ``topk_active`` admits a step the MLA layer reads slots, so the
        # indexer cannot fall back.
        sched = vllm_config.scheduler_config
        spec = vllm_config.speculative_config
        q = 1 + (spec.num_speculative_tokens if spec is not None else 0)
        compile_cfg = vllm_config.compilation_config
        rows = getattr(compile_cfg, "max_cudagraph_capture_size", None) or 0
        rows = max(rows, min(sched.max_num_seqs * q, sched.max_num_batched_tokens))
        self.cap = min(max(rows, 64), 2048)
        # The interleave is read at each call (`interleave`): a NIXL P/D instance's
        # is raised to the KV block after the model is built (dcp_interleave).
        self.parallel = vllm_config.parallel_config
        self.model_len = vllm_config.model_config.max_model_len
        self.K = topk
        # Every row takes one NVLink round: each rank sends 16-bit counts of a 256-key
        # window centred at its local estimate of the K-th key (its local
        # ceil(K * L / G)-th key) and its 256-key bin counts; rows whose K-th key falls
        # outside the windows take one refine round over the K-th key's bin, so the
        # selection is exact either way. Rows past a 256-row 1R mailbox took the
        # octave rounds (R8 + R4 + refine: 3 rounds, 8-12 us per call more at 512 rows),
        # so the 1R mailbox holds every row (2 x cap x W x 392 words: 51 MB at DCP16,
        # cap 1024).
        cap1 = self.cap
        # Every rank's extension before any rank enters the first rendezvous: torch's
        # JIT load builds one rank at a time on the build directory's lock, and a
        # rendezvous wait past the store timeout (a FileStore's: 300 s a key) leaves
        # the group's symmetric-memory sequence offset for every later rendezvous.
        _load_ext()
        group.barrier()
        self.ex = DcpExchange(
            group.device_group,
            device,
            cap=self.cap,
            cap1=cap1,
            # 256 keys: half the message and the resolve work of 512 (DCP16: B1 top-k
            # 20.2 -> 18.4 us); tau outside the windows costs one refine round
            one_round_window=256 if cap1 else 0,
            heads=heads,
            o_dims=(),
            topk=topk,
            interleave=self.interleave,  # (each call passes the live value)
        )
        props = torch.cuda.get_device_properties(device)
        self.sms = props.multi_processor_count
        self.smem = int(
            getattr(props, "shared_memory_per_multiprocessor", 0) or 228 * 1024
        )
        threads = int(getattr(props, "max_threads_per_multi_processor", 1024) or 1024)
        self.topk_cap = min(self.cap, self.sms * min(TOPK_CTAS_PER_SM, threads // 256))
        # High-B decode (B97-B120 at q8, mns 120 / MNBT 960): with TKDYN on
        # (csrc default g_tk_dyn = true), topk_v2 serves rows beyond its resident CTAs by
        # ticket, so one co-resident wave is not a limit: serve every row of `cap`
        # instead of dropping steps above 4 x SMs rows (R > 848 on 212 SMs: B107+ at q8)
        # to the stock local top-k + NCCL all-gather (+127 us/layer for the all-gather
        # alone). Same row body and tie rule (the ticket walk is bitwise at R425-848;
        # T 1024 / 1536 rows are covered by the dev branch's test_k31_dcp_exchange).
        # RowPipe publishes up to kRpCap 1024 rows; above it the walk runs without
        # publication (topk_v2_rp_ptr).
        if self.ex.ext.get_topk_dyn():
            self.topk_cap = self.cap
        self.counts = torch.zeros(self.cap, dtype=torch.int32, device=device)
        self.global_rows = torch.zeros(self.cap, dtype=torch.int32, device=device)
        self.offsets = torch.arange(64, dtype=torch.int32, device=device)
        self.heads, self.hpr = heads, heads // self.W
        self.rp_pending: tuple[int, int] | None = (
            None  # RowPipe: (rows, words) to consume
        )
        self.rp_said: set = set()
        self.rp_unconsumed = 0
        # Per-forward RowPipe census: [published, consumed, unconsumed, skipped],
        # the forward's (rows, cudagraph mode, capturing) key, the summaries already logged
        self.rp_fwd = [0, 0, 0, 0]
        self.rp_fwd_key: tuple | None = None
        self.rp_fwd_said: set = set()
        rubin = props.multi_processor_count >= RUBIN_MIN_SMS
        self.rowpipe = ROWPIPE and rubin
        self.ex.ext.set_topk_rowpipe(0)
        self.ex.ext.set_topk_rowpipe_tk(ROWPIPE_TK if self.rowpipe else 0)
        self.ex.ext.set_topk_lr(TOPK_LR if rubin else 0)
        if self.rowpipe:
            logger.info_once(
                "Kimi K3.1 RowPipe: on (ticket walk mode %d), long-row top-k %d",
                ROWPIPE_TK,
                TOPK_LR,
            )
        _RP_LIVE[0] = self
        self.layers: dict[str, Any] = {}  # indexer prefix -> MLA layer
        self.indexers: dict[str, Any] = {}  # indexer prefix -> indexer
        logger.info(
            "Kimi K3.1 DSA decode: DcpExchange top-k on (DCP%d, interleave %d, rows "
            "1-%d, one-round rows <= %d, ties by global id)",
            self.W,
            self.interleave,
            self.topk_cap,
            cap1,
        )

    @property
    def interleave(self) -> int:
        """The KV cache's DCP interleave now (final before the first decode)."""
        from vllm.models.kimi_k3.nvidia.dcp_interleave import live

        return live(self.parallel)

    @property
    def max_local_len(self) -> int:
        from vllm.models.kimi_k3.nvidia.dcp_interleave import local_max_len

        return local_max_len(self.model_len, self.W, self.interleave)

    # ------------------------------------------------------------------ policy
    def topk_active(self, prefix: str, rows: int) -> bool:
        """Pure-decode steps of uniform rows whose indexer and MLA metadata the
        exchange covers. Both the indexer op and the MLA layer decide with this, from
        the same step metadata, so they always agree (and so do all DCP ranks)."""
        if not 0 < rows <= self.topk_cap:
            return False
        from vllm.forward_context import get_forward_context

        md_all = get_forward_context().attn_metadata
        layer = self.layers.get(prefix)
        if not isinstance(md_all, dict) or layer is None:
            return False
        index_md, mla_md = md_all.get(prefix), md_all.get(layer.layer_name)
        if index_md is None or mla_md is None:
            return False
        decode = getattr(index_md, "decode", None)
        if (
            decode is None
            or index_md.num_prefills != 0
            or index_md.num_decode_tokens != rows
            or decode.global_seq_lens is None
            or decode.requires_padding
            or rows % decode.decode_lens.shape[0] != 0
            or getattr(mla_md, "shardq", None) is not None
            or decode.seq_lens.numel() != rows
        ):
            return False
        g = decode.global_seq_lens.numel()
        return g == rows or (0 < g and rows % g == 0 and rows // g <= 64)

    # ------------------------------------------------------------------ top-k
    def _global_rows(self, decode, rows: int) -> torch.Tensor | None:
        g = decode.global_seq_lens
        if g.numel() == rows:
            return g.reshape(-1)
        reqs = g.numel()
        n = rows // reqs
        out = self.global_rows[:rows].view(reqs, n)
        torch.add(g.view(-1, 1), self.offsets[:n] - (n - 1), out=out)
        out.clamp_(min=0)
        return out.view(-1)

    def decode_topk(self, prefix: str, logits: torch.Tensor, decode, out: torch.Tensor):
        """Indexer hook: this rank's selected KV slots into `out` [T, >= K] and
        their count into `counts`. False leaves the step to the stock path."""
        from vllm.forward_context import get_forward_context
        from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

        rows = logits.shape[0]
        # ``topk_active`` admitted the step, so the MLA layer reads slots: no
        # fallback from here on.
        if logits.dtype != torch.bfloat16 or logits.stride(1) != 1:
            raise RuntimeError(f"DcpExchange top-k: bf16 logits, got {logits.dtype}")
        local = decode.seq_lens.reshape(-1)
        glob = self._global_rows(decode, rows)
        assert local.numel() == rows and glob is not None
        layer = self.layers[prefix]
        md = get_forward_context().attn_metadata[layer.layer_name]
        _, stride = flat_kv_row_view(layer.kv_cache, md.block_size)
        ext = self.ex.ext
        if self.rowpipe and prefix == next(iter(self.layers)):
            self._rp_forward_close(rows)
        if self.rp_pending is not None:
            # A published launch no sparse_mla_ts call consumed (another consumer read its
            # slots after the launch completed): re-zero the words, stream-ordered, so its
            # flags cannot satisfy this launch's consumer.
            self._rp_unconsumed(self.rp_pending[0])
            ext.topk_v2_rp_reset()
            self.rp_pending = None
        # RowPipe: publish only while capturing a FULL CUDA graph (replays repeat it), where
        # every DSA layer's sparse_mla_ts consumer is captured in the same graph. A PIECEWISE or
        # eager forward has no guaranteed consumer, and its last layer's flags would outlive
        # the forward into the next FULL replay (stale ready flags -> rows read early).
        rp = self.rowpipe and rows in _RP_ROWS and _full_graph_forward()
        ext.set_topk_rowpipe(1 if rp else 0)
        self.ex.topk_v2(
            logits,
            local,
            glob,
            out,
            self.counts[:rows],
            block_table=md.block_table,
            block_size=md.block_size,
            block_stride=stride,
            req_of_row=md.req_id_per_token[:rows],
            interleave=self.interleave,  # global ids (ties by global id)
        )
        words = int(ext.topk_v2_rp_ptr(rows)) if rp else 0
        ext.set_topk_rowpipe(0)
        if words:
            self.rp_pending = (rows, words)
            self.rp_fwd[0] += 1
            # served-path evidence (M29): once per row count
            if rows not in self.rp_said:
                self.rp_said.add(rows)
                logger.info(
                    "Kimi K3.1 RowPipe: top-k of %d rows publishes to sparse_mla_ts",
                    rows,
                )
        return True

    def _rp_forward_close(self, rows: int) -> None:
        """RowPipe: at the first DSA layer of a forward, summarize the previous one
        (once per distinct summary): every publication of a FULL forward must be consumed
        in that forward, else that layer's MLA ran serially (unconsumed) or a flag outlived
        the graph (pending at end: ERROR, the next graph's consumer could read stale flags)."""
        pend = self.rp_pending is not None
        key, (pub, take, unc, skip) = self.rp_fwd_key, self.rp_fwd
        if key is not None and (pub or unc or skip or pend):
            msg = (key, pub, take, unc, skip, pend)
            if msg not in self.rp_fwd_said:
                self.rp_fwd_said.add(msg)
                (logger.error if pend or take != pub else logger.info)(
                    "Kimi K3.1 RowPipe forward rows=%d mode=%s capturing=%d: published %d "
                    "consumed %d unconsumed %d skipped %d pending_at_end %d",
                    key[0],
                    key[1],
                    key[2],
                    pub,
                    take,
                    unc,
                    skip,
                    int(pend),
                )
        from vllm.forward_context import get_forward_context

        mode = get_forward_context().cudagraph_runtime_mode
        self.rp_fwd_key = (
            rows,
            getattr(mode, "name", str(mode)),
            int(torch.cuda.is_current_stream_capturing()),
        )
        dk = ("decider",) + self.rp_fwd_key + (int(_full_graph_forward()),)
        if dk not in self.rp_fwd_said:
            self.rp_fwd_said.add(dk)
            logger.info(
                "Kimi K3.1 RowPipe forward start rows=%d mode=%s capturing=%d full_capture=%d",
                *dk[1:],
            )
        self.rp_fwd = [0, 0, 0, 0]

    def _rp_unconsumed(self, rows: int) -> None:
        self.rp_unconsumed += 1
        self.rp_fwd[2] += 1
        if ("unconsumed", rows) not in self.rp_said:
            self.rp_said.add(("unconsumed", rows))
            logger.info("Kimi K3.1 RowPipe: a %d-row publication went unconsumed", rows)
        if self.rp_unconsumed <= 3:
            import traceback

            where = " <- ".join(
                f"{f.name}:{f.lineno}"
                for f in traceback.extract_stack(limit=12)[-12:-2][::-1]
            )
            logger.warning(
                "Kimi K3.1 RowPipe: a %d-row top-k publication was not consumed by "
                "sparse_mla_ts (words re-zeroed; #%d); this launch from %s",
                rows,
                self.rp_unconsumed,
                where,
            )

    def launch_params(self, rows: int, max_local: int) -> tuple[int, int]:
        """(CTAs per row, shared-memory keys per CTA or 0) of a top-k launch.

        Small batches split each row over a cluster of CTAs (`rows x cluster` up to
        ~400 CTA pairs). A step's rows must also fit in one wave of co-resident
        clusters: rows beyond it run in a second persistent turn, every NVLink round
        included, which made the TP4/DCP4 top-k jump from 66 to 100 us per call
        between 160 and 192 rows (cluster 4: fewer co-resident clusters than rows).
        So the cluster halves until the rows fit, down to the smallest cluster whose
        CTA segment fits the WRITE bitmap (`topk_merge`)."""
        from .ops import topk_prepass

        cluster = 1  # as DcpExchange.topk_merge: CTAs per row by batch
        while cluster < 8 and rows * cluster * 2 <= 800:
            cluster *= 2
        floor = 1  # topk_merge raises the cluster to this for long contexts
        while floor < 16 and -(-max_local // floor) > 131072:
            floor *= 2
        cluster = max(cluster, floor)
        segmax = self._segmax(rows, cluster, max_local)
        if self.fit_wave:
            while cluster > floor and rows > self.ex.resident_clusters(
                cluster, segmax, topk_prepass(cluster, segmax, max_local)
            ):
                cluster //= 2
                segmax = self._segmax(rows, cluster, max_local)
        return cluster, segmax

    def _segmax(self, rows: int, cluster: int, max_local: int) -> int:
        # Stage a row segment's keys in shared memory when the longest possible one
        # (the bound is the model length, not this step's contexts) fits with every
        # row's CTAs resident at once (else the persistent grid walks rows in turns).
        seg = (-(-max_local // cluster) + 7) // 8 * 8
        per_sm = -(-rows * cluster // self.sms)
        fits = (self.smem // per_sm - STATIC_SMEM) // 2
        return max(seg, 8192) if seg <= min(SMEM_KEYS, fits) else 0

    def counts_for(self, prefix: str, rows: int) -> torch.Tensor | None:
        """The slot counts of this step's exchanged top-k (the indexer's decode rows,
        of which the layer reads the first `rows`), or None (stock path)."""
        from vllm.forward_context import get_forward_context

        md_all = get_forward_context().attn_metadata
        index_md = md_all.get(prefix) if isinstance(md_all, dict) else None
        if index_md is None:
            return None
        decoded = index_md.num_decode_tokens
        if not self.topk_active(prefix, decoded):
            return None
        # The indexer wrote slots for its rows: the stock conversion must not run.
        if rows > decoded:
            raise RuntimeError(f"DcpExchange top-k: {rows} rows > {decoded} decoded")
        return self.counts[:rows]

    # ------------------------------------------------------------------ wiring
    def attach(self, attention) -> None:
        """Wire one KimiK3DSAAttention's top-k hooks."""
        from vllm.model_executor.layers import sparse_attn_indexer as op

        indexer = attention.dsa_indexer
        layer = attention.mla_attn.mla_attn
        prefix = indexer.k_cache.prefix
        # Two-level candidate selection rewrites the indexer's output as global ids
        # (and the indexer op drops the hook for it): such a layer keeps the stock
        # top-k on both sides, decided once here.
        topk = getattr(indexer, "candidate_blocks", None) is None
        if topk and not _reads_counts(layer.impl):
            # An impl that converts the DCP top-k itself (FlashMLA sparse filters the
            # DCP ids in its own forward_mqa) would read the exchange's slots as
            # global ids. No silent stock fallback: the specialized DCP decode needs
            # an impl that reads dcp_local_topk_counts.
            raise RuntimeError(
                f"DcpExchange top-k: {type(layer.impl).__name__} ({prefix}) does not "
                "read dcp_local_topk_counts (its forward_mqa converts the DCP top-k "
                "itself); the Kimi K3.1 DCP decode needs a sparse MLA impl that does "
                "(FlashInferMLASparseImpl)"
            )
        if topk:
            self.layers[prefix] = layer
            self.indexers[prefix] = indexer
            op.SparseAttnIndexer.register_dcp_decode_topk_hook(
                prefix,
                lambda rows, p=prefix: self.topk_active(p, rows),
                lambda logits, decode, out, p=prefix: self.decode_topk(
                    p, logits, decode, out
                ),
            )
            layer.impl.dcp_local_topk_counts = lambda rows, p=prefix: self.counts_for(
                p, rows
            )

    def warm(self) -> None:
        """Build the top-k kernel and set its SMEM attribute and residency outside any
        capture (one select-all row: no exchange)."""
        dev = self.counts.device
        logits = torch.zeros((1, 64), dtype=torch.bfloat16, device=dev)
        lens = torch.ones(1, dtype=torch.int32, device=dev)
        out = torch.empty((1, self.K), dtype=torch.int32, device=dev)
        # RowPipe: its words are allocated at the first eager launch with the mode on (one
        # row never publishes)
        self.ex.ext.set_topk_rowpipe(1 if self.rowpipe else 0)
        self.ex.topk_v2(logits, lens, lens, out, self.counts[:1])
        self.ex.ext.set_topk_rowpipe(0)
        torch.cuda.synchronize(dev)
        self.ex.check()

    def serve(self) -> None:
        """From here on (after the warmup) kernels wait SERVING_SPIN_S for a peer."""
        self.ex.set_spin_timeout(SERVING_SPIN_S)
        logger.info("DcpExchange peer wait limit: %g s", SERVING_SPIN_S)


def _reads_counts(impl) -> bool:
    """Whether the sparse MLA impl's decode reads `dcp_local_topk_counts`: the
    shared `SparseMLACommonImpl.forward_mqa`, or an override that declares it
    sends its DCP decode calls there (`dcp_decode_reads_topk_counts`)."""
    from vllm.model_executor.layers.attention.sparse_mla_attention import (
        SparseMLACommonImpl,
    )

    cls = type(impl)
    return cls.forward_mqa is SparseMLACommonImpl.forward_mqa or getattr(
        cls, "dcp_decode_reads_topk_counts", False
    )


def build(model, vllm_config) -> DcpxDecode | None:
    """Build and attach the decode exchange to every DSA layer of `model`."""
    if not wanted(vllm_config):
        return None
    from vllm.models.kimi_k3.nvidia.dsa import KimiK3DSAAttention

    layers = [m for m in model.modules() if isinstance(m, KimiK3DSAAttention)]
    if not layers:
        return None
    first = layers[0]
    tp = vllm_config.parallel_config.tensor_parallel_size
    heads = first.num_local_heads * tp
    device = first.mla_attn.mla_attn.W_UK_T.device
    dcpx = DcpxDecode(vllm_config, device, heads, first.dsa_indexer.topk_tokens)
    for layer in layers:
        dcpx.attach(layer)
    dcpx.warm()
    dcpx.serve()
    return dcpx
