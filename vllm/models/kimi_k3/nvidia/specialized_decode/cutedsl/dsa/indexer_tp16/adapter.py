# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
"""The DSA indexer chain at TP16 x DCP16, 8 verify rows (one request, q = 8), bit-exact
with the default kernels:
IndexFront (`front`) and IndexerScore -> local select (push) -> ExchangeMerge (`index`).

- the indexer query rows / head weights go into the caller's buffers when given
(`ctx.q_rows` / `ctx.head_w`: the
  QueryStage scratch, so a default merge could still read them);
- the scorer's logits scratch, the B' rows and counts are shared per device (layers run
in stream order), not per
  layer;
- every compiled kernel (front, scorers, selects, merge) is loaded during prepare (no
lazy module load while
  other ranks poll).
The deployment glue (QueryStage.run_front / IndexerStage.merge_rows hooks) is
`glue.py`."""

import os  # noqa: E402

import cutlass  # noqa: E402
import torch  # noqa: E402

import vllm.envs as envs  # noqa: E402

from . import front as F  # noqa: E402
from . import handoff as HO  # noqa: E402
from . import index as IX  # noqa: E402
from . import indexer as I  # noqa: E402
from . import select2 as S2  # noqa: E402
from . import topk_exchange as X  # noqa: E402

# One scorer (IndexerScore with the group maxima, or the plain one for short rows; "end"
# trigger) and two selects,
# chosen per call by the block table's width: select2 (one 1024-thread CTA, the keys
# converted in shared memory) up
# to SELECT4_FROM keys, select7 (only the groups reaching the group-max bound, the row
# copied into shared memory)
# above.
SELECT4_FROM = int("16384")  # select7 for block tables wider than this
SELECT_SHORT_KEYS = int("24576")  # one CTA per row up to this many keys

SD = "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl"


class Handle:
    pass


_SHARED = {}


def _shared(dev, name, shape, dtype):
    """One zeroed buffer per (device, name, shape, dtype), shared by every DSA layer
    (stream order)."""
    key = (dev.index, name, tuple(shape), dtype)
    if key not in _SHARED:
        _SHARED[key] = torch.zeros(shape, dtype=dtype, device=dev)
    return _SHARED[key]


_FRONTS = {}
# FASTLOAD-3: the local selects compiled once per argument key and device (every DSA layer's is the same; layer data are
# launch-time args). Before, they re-ran cute.compile for each of the 24 layers (~1.35 s/layer at served start-up).
_LOCALS = {}


def _memo(key, build):
    k = _LOCALS.get(key)
    if k is None:
        k = _LOCALS[key] = build()
    return k


# The most DSA layer handles per device sharing one logits scratch: 64 by default (unchanged). K31_TP32_TOPK16 prepares
# 3 handles per DSA layer (front + wide 16 + wide 32 rows) at one n -> 24 x 3 = 72 > 64 (boot assert, 12-14 tk16x-s),
# so 128 only when any K31_AB arm (or the process env) sets the switch: the default path's scratch and asserts are unchanged.
from vllm.v1.worker.gpu import k31_ab as _k31_ab

LOGITS_LAYERS = 64
if envs.VLLM_KIMI_K3_TP16_WIDE_VERIFY or "1" in _k31_ab.values("K31_TP32_TOPK16", "0"):
    LOGITS_LAYERS = 128


def _logits_view(dev, n):
    """This layer's view of the device's logits scratch: n int16, starting 64 elements
    (128 B) after the previous
    layer's, so every layer's last word is its own. The logits / group maxima themselves
    (the first rows x pitch
    + 1/32 of that, written after the PDL wait) overlap between layers, as the default
    path's shared scratch
    does."""
    base = _shared(dev, "logits", (n + LOGITS_LAYERS * 64,), torch.int16)
    k = _LOGITS_NEXT.get((dev.index, n), 0)
    assert k < LOGITS_LAYERS, "more DSA layers than LOGITS_LAYERS"
    assert n - (n // 8 + 1024) > 64 * LOGITS_LAYERS, (
        "the last words must lie past every layer's used logits"
    )
    _LOGITS_NEXT[(dev.index, n)] = k + 1
    return base[64 * k : 64 * k + n]


_LOGITS_NEXT = {}


def scorer_grid(sms, rows):
    """K31_DSA_SCORE_CTAS (k31-gb300 DSA-IDXL-6 landing, default 128; "0"/"off" = all SMs): cap the
    persistent scorer's grid. At grid = SMS the PDL-early scorer has CTAs that cannot go resident beside
    the CTAs already on the SMs (MlaQuery, PDL-early select/merge/core) and run their whole lifetime late;
    128 CTAs read -0.013 ms/step cap2, -0.016 cap3, ~0 at 78K (r1ab, TP32+DCP32). Scheduling only: every
    tile is scored as before (bitwise)."""
    raw = os.environ.get("K31_DSA_SCORE_CTAS", "128")
    ctas = 0 if raw in ("", "off") else int(raw)
    ctas = min(sms, ctas) if ctas > 0 else sms
    if ctas != sms:
        print(f"K31_DSA_SCORE_CTAS engaged: IndexerScore grid {ctas} of {sms} SMs (rows {rows})", flush=True)
    return ctas


def _views(cache):
    """FusedIndexer's key / scale views of an MXFP4 indexer cache [blocks, 64, 68]
    uint8."""
    blocks, unit = cache.shape[0], cache.stride(0)
    keys = torch.as_strided(cache, (I.FP4_ROW, I.PAGE, blocks), (1, I.FP4_ROW, unit))
    words = cache.view(torch.int32)
    scales = torch.as_strided(
        words,
        (blocks, I.PAGE),
        (unit // 4, 1),
        storage_offset=words.storage_offset() + I.PAGE * I.FP4_ROW // 4,
    )
    return keys, scales


def _prepare(layer, ctx):
    """`layer`: the layer's weights (wq_b, q_a_norm, k_norm_w / k_norm_b, eps, key_eps,
    ...); `ctx`: this rank's
    exchange, rescue workspace and output rows, shared by every DSA layer
    (glue.on_fused)."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import (
        layout,
        to_cute,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import (
        query_stage as QS,
    )
    from vllm.utils.deep_gemm import mqa_logits_use_mx_scales

    h = Handle()
    h.ctx, dev = ctx, ctx.device
    B, Q = ctx.rows, ctx.q
    h.B, h.Q = B, Q
    # --- IndexFront (query_stage._compile_front, "cluster" kind from the packed rows)
    # -----------------------------
    wq = layer["wq_b"]
    # relaid out earlier (glue: before the KV cache is sized)
    if layer.get("wq_b_relayout") is not None:
        wq = layer["wq_b_relayout"]
    elif F.FRAG:  # the fragment form's relayout (the only copy of wq_b we keep)
        wq = F.relayout_wq(wq)
    _, key = QS.gate_columns(ctx.heads)
    assert key == ctx.key_col
    # K31_TP32_TOPK16: a handle without the IndexFront (rows > 8: front.py serves B == 8
    # only); the default front writes the same query rows (QueryStage scratch) and index keys.
    with_front = getattr(ctx, "front", True)
    mx = mqa_logits_use_mx_scales()
    specs = layout(wq), layout(ctx.index_cache_spec)
    from cutlass.cute.runtime import make_fake_stream

    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import (
        fake,
        prepare_shared_carveout,
    )

    wq_f, index_kv = fake(*specs[0]), fake(*specs[1])
    projected = fake((B, ctx.pitch), (ctx.pitch, 1))
    slots = fake((B,), (1,), torch.int64, 8)
    norm = fake((I.DIM,), (1,), torch.float32, 4)
    q_out = fake((IX.Q_REPL * B, I.HEADS, I.DIM), None, torch.uint8)
    w_out = fake((IX.Q_REPL * B, I.HEADS), None, torch.bfloat16, 4)
    eps = cutlass.Float32(1e-6)
    fkey = (B, key, mx, specs, ctx.pitch, dev.index, IX.Q_REPL)
    if with_front and fkey not in _FRONTS:
        front = F.IndexFront(B, key, key + I.DIM, mx=mx)
        from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import (
            dynamic_fake,
        )

        table_f = dynamic_fake(2, torch.int32)
        ends_f = fake((B,), (1,), torch.int32, 4)
        args = (
            projected,
            fake((1536,), (1,)),
            wq_f,
            norm,
            norm,
            index_kv,
            slots,
            q_out,
            w_out,
            eps,
            eps,
            table_f,
            ends_f,
            fake((HO.FLAGS,), (1,), torch.int32, 4),
            dynamic_fake(1, torch.int32),
            cutlass.Int64(0),
        )
        with torch.accelerator.device_index(dev.index):
            k = cutlass.cute.compile(front, *args, make_fake_stream())
            _FRONTS[fkey] = prepare_shared_carveout(k, dev.index, 100)
    h.front = _FRONTS[fkey] if with_front else None
    h.wq_t = wq  # (keeps the relayout alive)
    h.wq = to_cute(wq)
    h.qnorm = to_cute(layer["q_a_norm"])
    h.key_norm = to_cute(layer["k_norm_w"], 4), to_cute(layer["k_norm_b"], 4)
    h.eps, h.key_eps = cutlass.Float32(layer["eps"]), cutlass.Float32(layer["key_eps"])
    # The indexer query rows (4 KiB per row: MXFP4 [32 x 64 B | 32 x 4 B scales]) and
    # head weights (BF16 [B, 32]).
    # (index.Q_REPL copies: copy c in rows [c * B, (c + 1) * B); the scorer's CTA b
    # reads copy b % Q_REPL)
    # the QueryStage scratch rows
    if getattr(ctx, "q_rows", None) is not None and IX.Q_REPL == 1:
        h.q_rows, h.head_w = ctx.q_rows, ctx.head_w
        assert h.q_rows.dtype == torch.uint8 and tuple(h.q_rows.shape[1:]) == (
            I.HEADS,
            I.DIM,
        ), h.q_rows.shape
        assert (
            h.head_w.dtype == torch.bfloat16
            and h.head_w.shape[1] == I.HEADS
            and h.q_rows.shape[0] >= B
        )
        assert h.q_rows.is_contiguous() and h.head_w.is_contiguous()
    else:
        h.q_rows = torch.zeros(
            (IX.Q_REPL * B, I.HEADS, I.DIM), dtype=torch.uint8, device=dev
        )
        h.head_w = torch.zeros(
            (IX.Q_REPL * B, I.HEADS), dtype=torch.bfloat16, device=dev
        )
    # The flag-word buffer the kernels take (handoff.py).
    h.flags = torch.zeros(HO.FLAGS, dtype=torch.int32, device=dev)
    # --- the fused DCP indexer (FusedIndexer, packed, with the exchange)
    # ------------------------------------------
    keys, scales = _views(ctx.index_cache_spec)
    h.pitch = ctx.logits_pitch
    h.logits = _logits_view(dev, ctx.max_rows * h.pitch)  # reserve(): rows x pitch
    # The logits scratch's last word (the front prefetches its line).
    h.ticket_word = cutlass.Int64(h.logits.data_ptr() + h.logits.numel() * 2 - 4)
    h.tops = _shared(dev, "tops", (ctx.max_rows * h.pitch // 8,), torch.int16)
    width = ctx.local_topk + ctx.local_topk // 32
    # select_outputs (fill 0)
    h.out = _shared(dev, "out", (ctx.max_rows, width), torch.int32)
    h.valid = _shared(dev, "valid", (ctx.max_rows,), torch.int32)
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    score_ctas = scorer_grid(sms, B)
    cargs = (
        B,
        Q,
        ctx.local_topk,
        score_ctas,
        (tuple(keys.shape), tuple(keys.stride())),
        (tuple(scales.shape), tuple(scales.stride())),
        tuple(h.logits.shape),
        tuple(h.tops.shape),
        dev.index,
        False,
        h.pitch,
        True,
    )
    with torch.accelerator.device_index(dev.index):
        from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import (
            dynamic_fake,
            resolve_kernel,
        )

        from . import select7 as S7

        assert SELECT4_FROM <= SELECT_SHORT_KEYS
        h.sms = sms
        h.score_wait = None
        h.score, _ = I.compile_indexer(
            *cargs, page=ctx.page, fp4=True, trigger="end", group_max=True
        )
        h.score_plain, _ = I.compile_indexer(
            *cargs, page=ctx.page, fp4=True, trigger="end"
        )
        lkey = ("short", B, ctx.local_topk, h.pitch, ctx.world, SELECT_SHORT_KEYS, tuple(h.logits.shape), width, dev.index)
        h.local_short = _memo(lkey, lambda: cutlass.cute.compile(
            S2.LocalSelect(
                B, ctx.local_topk, h.pitch, ctx.world, max_keys=SELECT_SHORT_KEYS
            ),
            fake(tuple(h.logits.shape), (1,), cutlass.Int16),
            fake((B,), (1,), torch.int32, 4),
            fake((B, width), (width, 1), torch.int32, 4),
            fake((B,), (1,), torch.int32, 4),
            dynamic_fake(1, torch.int64),
            dynamic_fake(1, torch.int32),
            cutlass.Int32(0),
            cutlass.Int32(1),
            fake((HO.FLAGS,), (1,), torch.int32, 4),
            make_fake_stream(),
        ))
        # (the scorer's group maxima)
        h.gmax = h.logits[B * h.pitch : B * h.pitch + B * h.pitch // 32]
        skey = ("s7", B, ctx.local_topk, h.pitch, ctx.world, tuple(h.logits.shape), tuple(h.gmax.shape), dev.index, S7.knob_key())
        h.select4 = _memo(skey, lambda: cutlass.cute.compile(
            S7.LocalSelect7(B, ctx.local_topk, h.pitch, ctx.world),
            fake(tuple(h.logits.shape), (1,), cutlass.Int16),
            fake(tuple(h.gmax.shape), (1,), cutlass.Int16),
            fake((B,), (1,), torch.int32, 4),
            dynamic_fake(1, torch.int64),
            dynamic_fake(1, torch.int32),
            cutlass.Int32(0),
            cutlass.Int32(1),
            make_fake_stream(),
        ))
        # Resolve every module during prepare: a later shape must not lazily load one
        # while the partner runs.
        h.executors = [
            resolve_kernel(k, dev.index)[0]
            for k in (h.score, h.score_plain, h.local_short, h.select4)
            if k is not None
        ]
        h.merge = X.ExchangeMerge(
            ctx.exchange,
            ctx.rescue,
            B,
            ctx.topk,
            ctx.page,
            ordered_rescue=B > 8 and ctx.world == 16,
        )
    assert h.merge.select == "digits", h.merge.select
    return h


def front(h, call):
    """IndexFront on the main stream (QueryStage.run_front, "cluster" kind)."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import (
        stream,
        to_cute,
    )

    B = h.B
    rows = to_cute(h.q_rows[: IX.Q_REPL * B]), to_cute(h.head_w[: IX.Q_REPL * B], 4)
    key = to_cute(call.index_cache), to_cute(call.index_slots[:B], 8)
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import (
        dynamic_view,
    )

    args = (to_cute(call.projected), h.qnorm, h.wq, *h.key_norm, *key, *rows)
    h.front(
        *args,
        h.eps,
        h.key_eps,
        dynamic_view(call.index_table),
        to_cute(call.row_ends[:B], 4),
        to_cute(h.flags, 4),
        dynamic_view(h.ctx.exchange.epoch),
        h.ticket_word,
        stream(call.projected.device),
    )


def index(h, call):
    """FusedIndexer.run_exchange: score this rank's keys, push the local top-N B' rows
    to every rank, merge every
    rank's into this rank's KV rows (`ctx.rows_out` / `ctx.valid_out`)."""
    index_phase_local(h, call)
    index_phase_merge(h, call)


def index_phase_local(h, call):
    """IndexerScore, then the local select with its push."""
    from cutlass import Int32, Int64

    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import (
        dynamic_view,
        stream,
        to_cute,
    )

    B, Q, ctx = h.B, h.Q, h.ctx
    s = stream(call.projected.device)
    ends = call.row_ends[:B]
    table = call.index_table
    if Q > 1 and table.shape[0] == ends.shape[0]:
        table = table[::Q]  # expanded per row
    packed, q_scales = IX.fp4_query_views(h.q_rows, B)
    query = packed.permute(2, 1, 0)  # [64 B, 32, rows]
    score = h.score
    width = table.shape[1] * ctx.page  # >= every row's local keys
    if width <= SELECT4_FROM:
        score = h.score_plain
    score(
        to_cute(query),
        to_cute(h.head_w[:B].reshape(-1)),
        to_cute(call.index_keys),
        to_cute(call.index_scales),
        Int64(table.data_ptr()),
        Int32(table.stride(0)),
        Int32(table.shape[1]),
        to_cute(ends, 4),
        to_cute(h.logits),
        to_cute(h.tops),
        to_cute(q_scales, 4),
        to_cute(h.flags, 4),
        dynamic_view(ctx.exchange.epoch),
        s,
    )
    xargs = _exchange_args(ctx.exchange)
    if width > SELECT4_FROM:
        from . import select7 as _S7

        if _S7.S7_FORM == 2:  # DSA-IDXL-3 engagement proof for the hot-server arm (marker S7FORM2 at every launch)
            try:
                import builtins

                fn = getattr(builtins, "hb_engaged", None)
                if fn is not None:
                    fn("S7FORM2")
            except Exception:  # noqa: BLE001
                pass
        h.select4(to_cute(h.logits), to_cute(h.gmax), to_cute(ends, 4), *xargs, s)
    else:
        h.local_short(
            to_cute(h.logits),
            to_cute(ends, 4),
            to_cute(h.out[:B], 4),
            to_cute(h.valid[:B], 4),
            *xargs,
            to_cute(h.flags, 4),
            s,
        )


def index_phase_merge(h, call):
    """ExchangeMerge (and, for saturated rows, the rescue) of this rank's rows."""
    B, ctx = h.B, h.ctx
    ends = call.row_ends[:B]
    logits = h.logits[: B * h.pitch].view(torch.bfloat16).view(B, h.pitch)
    if call.max_local_len < logits.shape[1]:
        logits = logits[:, : call.max_local_len]
    h.merge(
        logits,
        ends,
        call.req_id,
        call.mla_table,
        call.stride_rows,
        ctx.rows_out[:B],
        ctx.valid_out[:B],
        None,
    )


def _exchange_args(ex):
    from cutlass import Int32

    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import (
        dynamic_view,
    )

    return (
        dynamic_view(ex.peers),
        dynamic_view(ex.epoch),
        Int32(ex.rank),
        Int32(ex.rows),
    )


def prepare(layer, ctx):
    """`_prepare`, then every compiled kernel of the handle loaded now (a first launch's
    lazy module load waits
    for the process's running kernels, some of which poll other ranks)."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import (
        resolve_kernel,
    )

    h = _prepare(layer, ctx)
    loaded = []
    for name in ("front", "score", "score_plain", "local_short", "select4"):
        k = getattr(h, name, None)
        if k is None or not hasattr(k, "library"):
            continue
        resolve_kernel(k, ctx.device.index)
        loaded.append(name)
    merge = getattr(getattr(h, "merge", None), "kernel", None)
    if merge is not None and hasattr(merge, "library"):
        resolve_kernel(merge, ctx.device.index)
        loaded.append("merge")
    h.loaded = tuple(loaded)
    return h


def relayout(wq_b):
    """The front's copy of wq_b as `_prepare` would make it (None: the front reads wq_b
    itself)."""
    if F.FRAG:
        return F.relayout_wq(wq_b)
    return None


def reserve(device, max_rows, pitch, local_topk):
    """`_prepare`'s shared per-device scratch, allocated now (glue: before the KV cache
    is sized)."""
    dev = torch.device(device)
    _shared(dev, "logits", (max_rows * pitch + LOGITS_LAYERS * 64,), torch.int16)
    _shared(dev, "tops", (max_rows * pitch // 8,), torch.int16)
    width = local_topk + local_topk // 32
    _shared(dev, "out", (max_rows, width), torch.int32)
    _shared(dev, "valid", (max_rows,), torch.int32)
