# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3.1 prefill indexer on sm_107: one layer's exact prefill top-k through the
selective path of `indexer` (sampled thresholds, candidate-publishing MXFP4
score, exact candidate select, on-device recovery of unsettled rows), installed
by the Kimi K3 `sm107_specialized` prefill backend into SparseAttnIndexer's
prefill indexer step slot (`make_slot_impl`) for single-rank (no DCP / PCP /
ShardQ) MXFP4 prefills with BF16 indexer logits, in place of the stock per-chunk
logits + top-k loop. The top-k is bit-identical to the stock BF16-logits path
(DeepGEMM MXFP4 logits, exact top-k, ties to the lowest key index).

The stock loop splits the rows into chunks that bound the materialized logits;
this path writes no logits on its common path, so it regroups consecutive chunks
into groups of about GROUP_ROWS rows (fewer, longer launches: the persistent
score kernel's tail stays small) and bounds only the recovery scratch.

Per step (cached on the first chunk's `logits_inputs` by the step's first DSA
layer, outside graph capture): one host read of the row bounds of all chunks ->
segments (one request's rows in one chunk), their 128-aligned key layout and a
SelectivePlan per group. Per layer, with no host reads: each segment's keys
gathered to its aligned base and the selective top-k of each group.
"""

from collections.abc import Callable
from typing import Any

import torch

from vllm import _custom_ops as ops
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import mqa_logits_mx_inputs


class _Kernels:
    """`specialized_prefill.indexer` (CuTe DSL), imported at first use: the
    backend registers this step at start-up, before any layer is known to take
    it, and the policy checks run without the kernel module."""

    def __getattr__(self, name: str) -> Any:
        from vllm.models.kimi_k3.nvidia.specialized_prefill import indexer

        return getattr(indexer, name)


pidx = _Kernels()

_KEY = "kimi_k3_pidx"
HEADS = 32  # indexer.HEADS: the MXFP4 indexer query heads the kernels take
GROUP_ROWS = 16384
# Transient device memory one row group may hold (candidate regions, sampled
# logits, the recovery's logits scratch, bitmap and bound-bin keys): the memory
# profile reserves it (reserved_bytes), so groups at long contexts get fewer rows.
SCRATCH_BUDGET = 4 << 30
# One PUBLISH group: when the scratch budget splits a step's rows
# into several groups (long contexts: the recovery logits scratch is rows x key
# pitch), still run thresholds / PUBLISH / candidate select ONCE over all rows (one
# persistent score launch: no extra wave per group) and split only the recovery
# (flagged rows, full path) into budgeted groups. Per-row results are exact either
# way (the selective path is an exact top-k), so the output is unchanged. Always
# on (the dev branch's K31_PIDX_ONE_PUBLISH=0 restored per-group publishes).


def group_bytes(rows: int, pitch: int) -> int:
    """Transient bytes of a group of `rows` rows whose widest request has
    `pitch` (128-aligned) keys."""
    samples = pidx.samples_for(pitch)
    per_row = pidx.REGION * 4 + samples * 2 + pitch * 2 + pitch // 8 + pidx.CAND * 4
    return (rows + 1) * per_row + pitch * 2


def publish_bytes(rows: int) -> int:
    """Transient bytes of thresholds + PUBLISH + candidate select of `rows` rows
    (candidate regions and sampled logits)."""
    return (rows + 1) * (pidx.REGION * 4 + pidx.SAMPLES * 2)


def recovery_bytes(rows: int, pitch: int) -> int:
    """Transient bytes of the recovery of a group of `rows` rows (logits scratch,
    bitmap, bound-bin keys)."""
    return (rows + 1) * (pitch * 2 + pitch // 8 + pidx.CAND * 4) + pitch * 2


def reserved_bytes() -> int:
    """Bytes the memory profile reserves for this path's per-layer scratch."""
    return SCRATCH_BUDGET


def applicable(
    use_fp4_cache: bool,
    topk_tokens: int,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor | None,
    dcp_world_size: int,
    has_shardq: bool,
    has_candidate_blocks: bool,
    chunks,
    logits_dtype: torch.dtype = torch.bfloat16,
) -> bool:
    """Whether a layer's prefill rows take this path: the MXFP4 indexer cache
    (MXFP4 query with its scales), top-k 2048, 32 heads, BF16 logits (the
    precision the selective scores reproduce), a single rank (no DCP, ShardQ,
    PCP or two-level candidate blocks), on sm_107."""
    ok = (
        use_fp4_cache
        and topk_tokens == 2048
        and logits_dtype == torch.bfloat16
        and q_scale is not None
        and q_quant.shape[1] == HEADS
        and dcp_world_size == 1
        and not has_shardq
        and not has_candidate_blocks
        and len(chunks) > 0
        and all(c.pcp_deinterleave_idx is None for c in chunks)
        and current_platform.is_device_capability(107)
    )
    from vllm.logger import init_logger

    init_logger(__name__).info_once(
        "Kimi K3.1 sm_107 selective prefill indexer: %s (fp4=%s topk=%d heads=%d "
        "logits=%s dcp=%d shardq=%s)",
        "on" if ok else "off",
        use_fp4_cache,
        topk_tokens,
        q_quant.shape[1],
        logits_dtype,
        dcp_world_size,
        has_shardq,
    )
    return ok


class _Group:
    """Consecutive rows [r0, r1) of the layer: their segments (one request's rows
    in one chunk), the key gathers (one per request: a request split over chunks
    shares its keys) and the SelectivePlan."""

    def __init__(self, segs, r0, r1, device, base_of=None):
        self.r0, self.r1 = r0, r1
        # segs: (chunk, request in chunk, rows, last row's keys, key count, request)
        self.gathers = []
        if base_of is None:
            # own key layout (gathers); else the keys of a publish group (no gathers)
            widest = {}
            for c, b, _, _, n, req in segs:
                if req not in widest or n > widest[req][2]:
                    widest[req] = (c, b, n)
            base_of, nk = {}, 0
            for req, (c, b, n) in widest.items():
                base_of[req] = nk
                cu = torch.tensor([0, n], dtype=torch.int32, device=device)
                self.gathers.append((c, b, n, nk, cu))
                nk += (n + pidx.TILE - 1) // pidx.TILE * pidx.TILE
            self.nk = max(nk, pidx.TILE)
        self.base_of = base_of
        self.sp = pidx.SelectivePlan(
            [s[2] for s in segs],
            [s[3] for s in segs],
            [base_of[s[5]] for s in segs],
            device,
        )
        assert self.sp.t == r1 - r0


_HOST_KEY = "kimi_k3_pidx_host"


def _host_copies(chunks):
    """Pinned host copies of the chunks' row bounds and block tables plus an
    event recorded after the copies, enqueued on the current stream."""
    host = []
    for c in chunks:
        row = []
        for t in (c.cu_seqlen_ks, c.cu_seqlen_ke, c.local_cu_seq_lens, c.block_table):
            h = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=True)
            h.copy_(t, non_blocking=True)
            row.append(h)
        host.append(tuple(row))
    event = torch.cuda.Event()
    event.record()
    return host, event


def prefetch_host(attn_metadata) -> None:
    """Enqueue the layout's host copies at the start of the step's forward.

    The layout of the selective prefill indexer needs the row bounds on the
    host. Copied at the first DSA layer, the host had to wait for every layer
    enqueued before it (stream synchronize), and the GPU then idled while the
    host launched the rest of the step. Enqueued before layer 0, the copies only
    wait for the step's metadata build; the first DSA layer waits on their
    event. Same data, same layout: the copies are only issued earlier."""
    if attn_metadata is None or torch.cuda.is_current_stream_capturing():
        return
    metas = attn_metadata if isinstance(attn_metadata, list) else [attn_metadata]
    seen = set()
    for meta in metas:
        if not isinstance(meta, dict):
            continue
        for m in meta.values():
            prefill = getattr(m, "prefill", None)
            chunks = getattr(prefill, "chunks", None)
            if not chunks or id(chunks[0]) in seen:
                continue
            c0 = chunks[0]
            if not hasattr(c0, "cu_seqlen_ks") or not hasattr(c0, "logits_inputs"):
                continue
            seen.add(id(c0))
            if any(
                c.local_cu_seq_lens is None or c.pcp_deinterleave_idx is not None
                for c in chunks
            ):
                continue
            if _HOST_KEY not in c0.logits_inputs and _KEY not in c0.logits_inputs:
                c0.logits_inputs[_HOST_KEY] = _host_copies(chunks)


def _layout(chunks, device):
    cached = chunks[0].logits_inputs.get(_KEY)
    if cached is not None:
        return cached
    assert not torch.cuda.is_current_stream_capturing(), (
        "the selective prefill indexer layout is built by the step's first "
        "(eager) forward"
    )
    pre = chunks[0].logits_inputs.pop(_HOST_KEY, None)
    if pre is not None and len(pre[0]) == len(chunks):
        host, event = pre
        event.synchronize()
    else:
        host, event = _host_copies(chunks)
        event.synchronize()
    split = _one_publish_layout(chunks, host, device)
    if split is not None:
        chunks[0].logits_inputs[_KEY] = split
        return split
    groups, segs, r0 = [], [], chunks[0].token_start
    next_row = r0
    pitch = 0
    for ci, (c, (ks, ke, cu, bt)) in enumerate(zip(chunks, host)):
        ks, ke, cu = ks.tolist(), ke.tolist(), cu.tolist()
        assert c.token_start == next_row and len(ks) == c.token_end - c.token_start, (
            "prefill chunks must cover consecutive rows"
        )
        next_row = c.token_end
        starts = {s: b for b, s in enumerate(cu[:-1])}
        chunk_segs = []
        i = 0
        while i < len(ks):
            j = i
            while j + 1 < len(ks) and ks[j + 1] == ks[i]:
                j += 1
            b = starts[ks[i]]
            n = cu[b + 1] - cu[b]
            # the request's identity: its blocks (a request split over chunks has
            # the same block table row in each)
            req = bt[b].numpy().tobytes()
            chunk_segs.append((ci, b, j - i + 1, ke[j] - ks[i], n, req))
            i = j + 1
        c_rows = sum(s[2] for s in chunk_segs)
        c_pitch = max(-(-s[4] // pidx.TILE) * pidx.TILE for s in chunk_segs)
        rows = sum(s[2] for s in segs)
        if segs and group_bytes(rows + c_rows, max(pitch, c_pitch)) > SCRATCH_BUDGET:
            # the chunk would push the group past the scratch budget
            groups.append(_Group(segs, r0, r0 + rows, device))
            segs, r0, pitch = [], r0 + rows, 0
        segs += chunk_segs
        pitch = max(pitch, c_pitch)
        rows = sum(s[2] for s in segs)
        if rows >= GROUP_ROWS or ci == len(chunks) - 1:
            groups.append(_Group(segs, r0, r0 + rows, device))
            segs, r0, pitch = [], r0 + rows, 0
    chunks[0].logits_inputs[_KEY] = groups
    return groups


def _chunk_segs(chunks, host):
    """Per chunk: its segments (as in _layout), row count and key pitch."""
    out = []
    next_row = chunks[0].token_start
    for ci, (c, (ks, ke, cu, bt)) in enumerate(zip(chunks, host)):
        ks, ke, cu = ks.tolist(), ke.tolist(), cu.tolist()
        assert c.token_start == next_row and len(ks) == c.token_end - c.token_start, (
            "prefill chunks must cover consecutive rows"
        )
        next_row = c.token_end
        starts = {s: b for b, s in enumerate(cu[:-1])}
        chunk_segs = []
        i = 0
        while i < len(ks):
            j = i
            while j + 1 < len(ks) and ks[j + 1] == ks[i]:
                j += 1
            b = starts[ks[i]]
            n = cu[b + 1] - cu[b]
            req = bt[b].numpy().tobytes()
            chunk_segs.append((ci, b, j - i + 1, ke[j] - ks[i], n, req))
            i = j + 1
        c_rows = sum(x[2] for x in chunk_segs)
        c_pitch = max(-(-x[4] // pidx.TILE) * pidx.TILE for x in chunk_segs)
        out.append((chunk_segs, c_rows, c_pitch))
    return out


class _OnePublish:
    """All rows of the step in one PUBLISH group (`pub`: keys, thresholds, score,
    candidate select) and the recovery split into budgeted groups that share the
    publish group's key layout (`recs`)."""

    def __init__(self, pub, recs):
        self.pub, self.recs = pub, recs


def _one_publish_layout(chunks, host, device):
    """The one-publish layout when the step's rows fit one publish group but not one
    budgeted group (else None: the regular layout)."""
    per = _chunk_segs(chunks, host)
    rows = sum(p[1] for p in per)
    pitch = max(p[2] for p in per)
    if rows > GROUP_ROWS or group_bytes(rows, pitch) <= SCRATCH_BUDGET:
        return None
    pub_b = publish_bytes(rows)
    budget = SCRATCH_BUDGET - pub_b
    if budget <= 0:
        return None
    r0 = chunks[0].token_start
    pub = _Group([x for p in per for x in p[0]], r0, r0 + rows, device)
    recs, segs, g0, gp = [], [], r0, 0
    for cs, c_rows, c_pitch in per:
        g_rows = sum(x[2] for x in segs)
        if segs and recovery_bytes(g_rows + c_rows, max(gp, c_pitch)) > budget:
            recs.append(_Group(segs, g0, g0 + g_rows, device, pub.base_of))
            segs, g0, gp = [], g0 + g_rows, 0
        segs += cs
        gp = max(gp, c_pitch)
    if segs:
        g_rows = sum(x[2] for x in segs)
        recs.append(_Group(segs, g0, g0 + g_rows, device, pub.base_of))
    return _OnePublish(pub, recs)


def _layer_topk_one_publish(
    lay, chunks, kv_cache, q_quant, q_scale, weights, topk_buffer
):
    dev = q_quant.device
    g = lay.pub
    sp = g.sp
    keys = torch.empty((g.nk, 64), dtype=torch.uint8, device=dev)
    scales = torch.empty((g.nk, 4), dtype=torch.uint8, device=dev)
    for ci, b, n, base, cu in g.gathers:
        ops.cp_gather_indexer_k_quant_cache(
            kv_cache,
            keys[base : base + n],
            scales[base : base + n],
            chunks[ci].block_table[b : b + 1],
            cu,
        )
    key_sf = scales.view(torch.int32).view(g.nk)
    rows = slice(g.r0, g.r1)
    _, w16 = mqa_logits_mx_inputs(
        q_quant[rows].view(torch.int8), q_scale[rows], weights[rows], torch.bfloat16
    )
    w16 = w16.contiguous()
    q8 = q_quant[rows].contiguous().view(torch.uint8)
    qs = q_scale[rows].contiguous()
    dst = topk_buffer[rows, :2048]
    out = (
        dst
        if dst.is_contiguous()
        else torch.empty((sp.t, 2048), dtype=torch.int32, device=dev)
    )
    args = (sp, q8, qs, keys, key_sf, w16)
    pidx.thresholds(*args)
    cand = pidx.publish(*args)
    pidx.cand_select(sp, cand, out)
    del cand
    for r in lay.recs:
        a, b = r.r0 - g.r0, r.r1 - g.r0
        r.sp.row_bin[: 3 * (b - a)].copy_(sp.row_bin[3 * a : 3 * b])
        pidx.recover(r.sp, q8[a:b], qs[a:b], keys, key_sf, w16[a:b], out[a:b])
    if out is not dst:
        dst.copy_(out)


def layer_topk(
    chunks,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    topk_buffer: torch.Tensor,
) -> None:
    """Exact top-k of every prefill row of the layer into `topk_buffer[rows,
    :2048]` (request-local key indices, unordered, -1 padded)."""
    dev = q_quant.device
    lay = _layout(chunks, dev)
    if isinstance(lay, _OnePublish):
        _layer_topk_one_publish(
            lay, chunks, kv_cache, q_quant, q_scale, weights, topk_buffer
        )
        return
    for g in lay:
        sp = g.sp
        keys = torch.empty((g.nk, 64), dtype=torch.uint8, device=dev)
        scales = torch.empty((g.nk, 4), dtype=torch.uint8, device=dev)
        for ci, b, n, base, cu in g.gathers:
            ops.cp_gather_indexer_k_quant_cache(
                kv_cache,
                keys[base : base + n],
                scales[base : base + n],
                chunks[ci].block_table[b : b + 1],
                cu,
            )
        rows = slice(g.r0, g.r1)
        _, w16 = mqa_logits_mx_inputs(
            q_quant[rows].view(torch.int8),
            q_scale[rows],
            weights[rows],
            torch.bfloat16,
        )
        dst = topk_buffer[rows, :2048]
        out = (
            dst
            if dst.is_contiguous()
            else torch.empty((sp.t, 2048), dtype=torch.int32, device=dev)
        )
        pidx.selective_topk(
            sp,
            q_quant[rows].contiguous().view(torch.uint8),
            q_scale[rows].contiguous(),
            keys,
            scales.view(torch.int32).view(g.nk),
            w16.contiguous(),
            out,
        )
        if out is not dst:
            dst.copy_(out)


class _SlotImpl:
    """The `sparse_attn_indexer.prefill_step` slot implementation (see
    `SparseAttnIndexer.register_prefill_indexer_step`).

    Called with the layer's prefill chunks and inputs; returns True when it wrote
    the top-k of every prefill row, None when the stock chunk loop must run.
    `reserved_bytes` is the per-layer scratch the memory profile reserves."""

    def __call__(
        self,
        chunks,
        kv_cache: torch.Tensor,
        q_quant: torch.Tensor,
        q_scale: torch.Tensor | None,
        weights: torch.Tensor,
        topk_indices_buffer: torch.Tensor,
        *,
        topk_tokens: int,
        use_fp4_cache: bool,
        dcp_world_size: int,
        has_shardq: bool,
        has_candidate_blocks: bool,
        logits_dtype: torch.dtype,
    ) -> bool | None:
        if not applicable(
            use_fp4_cache,
            topk_tokens,
            q_quant,
            q_scale,
            dcp_world_size,
            has_shardq,
            has_candidate_blocks,
            chunks,
            logits_dtype,
        ):
            return None
        assert q_scale is not None
        layer_topk(chunks, kv_cache, q_quant, q_scale, weights, topk_indices_buffer)
        return True

    @staticmethod
    def reserved_bytes(
        *,
        use_fp4_cache: bool,
        topk_tokens: int,
        dcp_world_size: int,
        logits_dtype: torch.dtype,
    ) -> int:
        """Bytes the memory profile reserves for a layer that may take this path."""
        if (
            use_fp4_cache
            and topk_tokens == 2048
            and logits_dtype == torch.bfloat16
            and dcp_world_size == 1
            and current_platform.is_device_capability(107)
        ):
            return reserved_bytes()
        return 0


def make_slot_impl() -> Callable[..., Any]:
    return _SlotImpl()
