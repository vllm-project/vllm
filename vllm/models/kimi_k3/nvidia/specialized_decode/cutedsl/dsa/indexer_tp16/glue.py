# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
"""Deployment glue of the TP16 indexer chain. PreparedDsa's launch order is untouched:
two hooks swap kernels.

- `QueryStage.run_front` (IndexFront, main stream, before the MlaQuery fork): for the
shapes below, this
  package's front (adapter.front) into the same QueryStage rows; it marks the layer
  `pending`.
- `IndexerStage.merge_rows` (DCP top-k merge, main stream, after the fork): a pending
layer runs the scorer ->
  local select (push) -> ExchangeMerge (adapter.index) into the same `dcp_rows` /
  `dcp_valid`, else the default
  path. Both kernels' outputs match the default kernels bit for bit, so a default merge
  after this front is exact.

Shapes: TP16 x DCP16, 8 verify rows (PreparedDsa's (8, 8) shape) on the NVLink exchange
path, MXFP4 indexer cache,
top-k 2048 with N = 192 local candidates. Everything else (other batches, prefills,
padding, the non-exchange paths)
keeps the default path. The decision only reads step metadata that every rank shares, so
all ranks take the same
branch.

The per-layer handle is prepared when PreparedDsa.prepare_cache assigns
`IndexerStage.fused` (after the KV cache
exists, before any graph capture)."""

import types

import torch

import vllm.envs as envs
from vllm.logger import init_logger

B = Q = 8
# K31_TP32_TOPK16=1 (opt-in, default off): at DCP32 the score -> select -> exchange
# merge also serves 16- and 32-row verify steps (2 / 4 requests x q 8, TP32-WIDE steps), with
# the default (QueryStage) front. Default: 8 rows only, unchanged.
# tk16c: read through vllm.v1.worker.gpu.k31_ab (a same-boot K31_AB A/B captures both): the
# wide handles are provisioned when any variant sets the switch (k31_ab.values), and each
# capture / step takes the wide path only when its own arm sets it (k31_ab.env). Without
# K31_AB_CTL both are plain os.environ reads (served path unchanged).
from vllm.v1.worker.gpu import k31_ab as _k31_ab
WIDE_ROWS = (16, 32) if "1" in _k31_ab.values("K31_TP32_TOPK16", "0") else ()
# The same at DCP16 for 2-4 requests, with the default front.
WIDE16_ROWS = (16, 24, 32) if envs.VLLM_KIMI_K3_TP16_WIDE_VERIFY else ()


def _wide_only(fused):
    """Four requests of six rows (k = 5): only the wide handle, no 8-row chain."""
    shapes = fused.exchange_kernels
    wide = bool(WIDE16_ROWS) and fused.exchange.world == 16
    return wide and (B, Q) not in shapes and (24, 6) in shapes


def _wide_on(world):
    return world == 16 or _k31_ab.env("K31_TP32_TOPK16", "0") == "1"
_said = set()
logger = init_logger(__name__)


def say(msg, once=None):
    key = once or msg
    if key in _said:
        return
    _said.add(key)
    logger.info("Kimi K3 TP16 indexer: %s", msg)


class _Layer:
    """One DSA layer's state (hung on its KimiK3DSAIndexer: QueryStage and IndexerStage
    share it)."""

    def __init__(self, handle, istage, qstage):
        self.h, self.istage, self.qstage = handle, istage, qstage
        self.pending = False
        self.max_local_len = -(
            -istage.indexer.max_model_len // istage.indexer.dcp_world_size
        )


def register_query_stage(qstage, eps, key_eps):
    """QueryStage.__init__ (before the KV cache is sized): remember the stage and
    allocate the front's wq_b copy
    and the shared scratch now, while vLLM has not sized the KV cache yet
    (prepare_cache runs after it)."""
    qstage._tp16_eps = (float(eps), float(key_eps))
    qstage.indexer._tp16_qstage = qstage
    from . import adapter

    indexer = qstage.indexer
    try:
        qstage._tp16_wq = adapter.relayout(indexer.wq_index.weight)
        max_local_len = -(-indexer.max_model_len // max(1, indexer.dcp_world_size))
        pitch = -(-max_local_len // 512) * 512
        adapter.reserve(qstage.device, 256, pitch, 192)
    except Exception as error:  # noqa: BLE001 (prepare_cache then allocates or reports)
        qstage._tp16_wq = None
        say(f"early allocation skipped ({type(error).__name__}: {error})", once="early")


def _why_not(istage, fused, qstage):
    from vllm.utils.deep_gemm import mqa_logits_use_mx_scales

    from ..query_stage import front_kernel, gate_columns

    if qstage is None:
        return "no QueryStage registered"
    ex = getattr(fused, "exchange", None)
    if ex is None or not fused.packed or fused.workspace is None:
        return "no NVLink exchange"
    from vllm.models.kimi_k3.nvidia.ops.dcp_topk_merge import exchange_only

    wide = exchange_only(ex.world)  # DCP32: no default-path exchange kernels
    wide = wide or _wide_only(fused)
    if (B, Q) not in fused.exchange_kernels and not wide:
        return f"(rows, q) = ({B}, {Q}) is not on the exchange path"
    if not fused.fp4:
        return "not an MXFP4 indexer cache"
    if ex.world not in (16, 32) or istage.local_topk != 192 or istage.topk != 2048:
        return f"world {ex.world}, N {istage.local_topk}, top-k {istage.topk}"
    # MLA heads per rank: 6 at TP16, 3 at TP32 (the front reads the key at
    # gate_columns(heads)[1]; the indexer's 32 heads are not split under DCP).
    heads = {16: 6, 32: 3}[ex.world]
    if qstage.heads != heads or (24 if _wide_only(fused) else B) not in qstage.pitches:
        return f"heads {qstage.heads}, pitches {sorted(qstage.pitches)}"
    if gate_columns(heads)[1] != 2112 + 128 * heads or front_kernel(B) != "cluster":
        return "front layout"
    if not mqa_logits_use_mx_scales():
        return "no MX-scaled indexer cache"
    if istage.dcp_ids is not None:
        return "dcp_ids (tests)"
    cache = istage.indexer.k_cache.kv_cache
    if (
        cache.dtype != torch.uint8
        or cache.dim() != 3
        or tuple(cache.shape[1:]) != (64, 68)
    ):
        return f"indexer cache {tuple(cache.shape)} {cache.dtype}"
    q_rows, head_w = qstage.q_fp8, qstage.head_w
    if (
        q_rows.dtype != torch.uint8
        or tuple(q_rows.shape[1:]) != (32, 128)
        or not q_rows.is_contiguous()
    ):
        return f"query rows {tuple(q_rows.shape)} {q_rows.dtype}"
    if (
        head_w.dtype != torch.bfloat16
        or head_w.shape[1] != 32
        or not head_w.is_contiguous()
    ):
        return f"head weights {tuple(head_w.shape)} {head_w.dtype}"
    if fused.ctas != 152:
        return f"{fused.ctas} SMs"
    return None


def on_fused(istage, fused):
    """IndexerStage.fused was assigned (PreparedDsa.prepare_cache): prepare this layer's
    handle."""
    if fused is None:
        return
    indexer = istage.indexer
    qstage = getattr(indexer, "_tp16_qstage", None)
    why = _why_not(istage, fused, qstage)
    if why:
        say(f"default path: {why}", once=("why", why))
        return
    from ..query_stage import gate_columns
    from . import adapter

    dev = (
        fused.device
        if isinstance(fused.device, torch.device)
        else torch.device("cuda", fused.device)
    )
    ex = fused.exchange
    eps, key_eps = qstage._tp16_eps
    layer = dict(
        wq_b=indexer.wq_index.weight,
        q_a_norm=qstage.weights[0],
        k_norm_w=indexer.k_index_norm.weight,
        k_norm_b=indexer.k_index_norm.bias,
        eps=eps,
        key_eps=key_eps,
        wq_b_relayout=getattr(qstage, "_tp16_wq", None),
    )
    ctx = types.SimpleNamespace(
        rank=ex.rank,
        device=dev,
        rows=B,
        q=Q,
        heads=qstage.heads,
        pitch=qstage.pitches.get(B),
        key_col=gate_columns(qstage.heads)[1],
        topk=istage.topk,
        local_topk=istage.local_topk,
        world=ex.world,
        page=fused.page,
        max_rows=256,
        logits_pitch=fused.pitch,
        exchange=ex,
        rescue=fused.workspace,
        rows_out=istage.dcp_rows,
        valid_out=istage.dcp_valid,
        index_cache_spec=indexer.k_cache.kv_cache,
        q_rows=qstage.q_fp8,
        head_w=qstage.head_w,
    )
    with torch.accelerator.device_index(dev.index):
        h = None if _wide_only(fused) else adapter.prepare(layer, ctx)
        wide_h = {}
        for rows in WIDE_ROWS if ex.world == 32 else WIDE16_ROWS:
            if rows > min(ex.rows, fused.workspace.max_rows):
                continue
            q = Q
            if ex.world == 16:  # the step's verify rows per request
                qs = [s for r, s in fused.exchange_kernels if r == rows and s > 1]
                if not qs:
                    continue
                q = qs[0]
            wctx = types.SimpleNamespace(**vars(ctx))
            wctx.rows, wctx.q, wctx.front = rows, q, False
            wctx.pitch = qstage.pitches.get(rows, ctx.pitch)
            wide_h[rows] = adapter.prepare(layer, wctx)
    h = h or wide_h[24]
    indexer._tp16_idx = _Layer(h, istage, qstage)
    indexer._tp16_idx.wide = wide_h
    if wide_h:
        say(f"K31_TP32_TOPK16: device {dev.index} wide handles rows {sorted(wide_h)}", once=("wideprep", dev.index))
    n = getattr(on_fused, "layers", 0) + 1
    on_fused.layers = n
    say(
        f"device {dev.index} rank {ex.rank}: layer handles {n} (pitch {h.ctx.pitch}, "
        f"logits pitch {fused.pitch}, page {fused.page}, "
        f"loaded {','.join(h.loaded)})",
        once=("prep", dev.index, n if n in (1, 24) else 0),
    )


def _step(k, rows_ok=(B,)):
    """The step's indexer decode metadata when its 8 rows take merge_rows' exchange path
    (merge_rows' own
    conditions plus the row count), else None. The front cannot see q: try_merge also
    requires (8, 8) and otherwise
    leaves the merge to the default path (this front's query rows match the default
    front's bits: the default
    merge is exact)."""
    from vllm.forward_context import get_forward_context
    from vllm.models.kimi_k3.nvidia.ops.dcp_topk_merge import dcp_topk_merge_fits

    indexer, istage = k.istage.indexer, k.istage
    md = get_forward_context().attn_metadata
    if md is None:
        return None
    index_md = md.get(indexer.k_cache.prefix) if isinstance(md, dict) else None
    if index_md is None:
        return None
    decode, rows = index_md.decode, index_md.num_decode_tokens
    if (
        decode is None
        or decode.global_seq_lens is None
        or index_md.num_prefills
        or rows not in rows_ok
        or decode.requires_padding
        or rows % decode.decode_lens.shape[0]
        or indexer.cp_kv_cache_interleave_size != 1
        or not dcp_topk_merge_fits(rows, istage.topk, istage.local_topk)
        or istage.fused is None
        or decode.seq_lens.numel() != rows
        or istage.dcp_ids is not None
    ):
        return None
    return decode


def mark_wide(qstage, rows):
    """K31_TP32_TOPK16: mark a 16/32-row DCP32 verify step pending for the wide
    index in try_merge, whichever front ran (IndexFront via try_front at 16 rows; at 32
    rows the split query's fork mode runs QueryStage.run_index, wq_b + DsaIndex, which
    writes the same q_fp8 / head_w rows and index keys). True when this is a wide shape
    (the layer is then pending iff the step qualifies); False otherwise (no change)."""
    k = getattr(qstage.indexer, "_tp16_idx", None)
    if k is None or rows not in getattr(k, "wide", {}):
        return False
    k.pending = False
    k.pending_rows = 0
    if _wide_on(k.h.ctx.world):
        k.pending = _step(k, (rows,)) is not None
        k.pending_rows = rows if k.pending else 0
    return True


def try_front(qstage, projected, index_slots):
    """QueryStage.run_front: True when this front ran (the layer is then pending)."""
    k = getattr(qstage.indexer, "_tp16_idx", None)
    if k is None:
        return False
    k.pending = False
    if mark_wide(qstage, projected.shape[0]):
        # K31_TP32_TOPK16: default front (returns False), wide index in try_merge
        return False
    k.pending_rows = 0
    if projected.shape[0] != B or k.h.B != B:
        return False
    decode = _step(k)
    if decode is None:
        return False
    from . import adapter

    indexer = qstage.indexer
    fused = k.istage.fused
    ends = decode.seq_lens.reshape(-1)
    call = types.SimpleNamespace(
        projected=projected,
        index_cache=indexer.k_cache.kv_cache,
        index_keys=fused.keys,
        index_scales=fused.scales,
        index_slots=index_slots,
        index_table=decode.block_table,
        row_ends=ends,
    )
    say(
        "active: first TP16 front (index table "
        f"{tuple(decode.block_table.shape)}, row ends {tuple(ends.shape)}, "
        f"capturing={torch.cuda.is_current_stream_capturing()})",
        once="front",
    )
    adapter.front(k.h, call)
    k.pending = True
    return True


def try_merge(istage, metadata, stride_rows, batch, q):
    """IndexerStage.merge_rows: (rows, valid) when this index ran, else None (the
    default path follows)."""
    k = getattr(istage.indexer, "_tp16_idx", None)
    if k is None or not k.pending:
        return None
    k.pending = False
    rows_w = getattr(k, "pending_rows", 0)
    h = k.h
    if rows_w:
        h = k.wide[rows_w]
        if batch != rows_w or q != h.Q:
            return None
        decode = _step(k, (rows_w,))
    elif batch != B or q != Q:
        return None
    else:
        decode = _step(k)
    from vllm.models.kimi_k3.nvidia.ops.dcp_topk_merge import exchange_only

    fused_x = istage.fused.exchange_kernels
    if decode is None or ((batch, q) not in fused_x and not exchange_only(h.ctx.world)):
        return None
    from . import adapter

    fused = istage.fused
    ends = decode.seq_lens.reshape(-1)
    call = types.SimpleNamespace(
        projected=istage.dcp_rows,
        index_keys=fused.keys,
        index_scales=fused.scales,
        index_table=decode.block_table,
        row_ends=ends,
        max_local_len=k.max_local_len,
        req_id=metadata.req_id_per_token,
        mla_table=metadata.block_table,
        stride_rows=stride_rows,
    )
    assert metadata.block_size == fused.page, (metadata.block_size, fused.page)
    adapter.index(h, call)
    if rows_w:
        _k31_ab.note(f"tk16_wide{rows_w}")
        say(f"K31_TP32_TOPK16 engaged: wide TP16 index rows {rows_w} (score -> select -> exchange merge)", once=("wide", rows_w))
    say("active: first TP16 index (score -> select -> exchange merge)", once="index")
    return istage.dcp_rows[:batch], istage.dcp_valid[:batch]
