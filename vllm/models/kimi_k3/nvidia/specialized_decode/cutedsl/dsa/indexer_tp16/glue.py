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

from vllm.logger import init_logger

B = Q = 8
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
    if (B, Q) not in fused.exchange_kernels:
        return f"(rows, q) = ({B}, {Q}) is not on the exchange path"
    if not fused.fp4:
        return "not an MXFP4 indexer cache"
    if ex.world != 16 or istage.local_topk != 192 or istage.topk != 2048:
        return f"world {ex.world}, N {istage.local_topk}, top-k {istage.topk}"
    if qstage.heads != 6 or B not in qstage.pitches:
        return f"heads {qstage.heads}, pitches {sorted(qstage.pitches)}"
    if gate_columns(qstage.heads)[1] != 2880 or front_kernel(B) != "cluster":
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
        pitch=qstage.pitches[B],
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
        h = adapter.prepare(layer, ctx)
    indexer._tp16_idx = _Layer(h, istage, qstage)
    n = getattr(on_fused, "layers", 0) + 1
    on_fused.layers = n
    say(
        f"device {dev.index} rank {ex.rank}: layer handles {n} (pitch {ctx.pitch}, "
        f"logits pitch {fused.pitch}, page {fused.page}, "
        f"loaded {','.join(h.loaded)})",
        once=("prep", dev.index, n if n in (1, 24) else 0),
    )


def _step(k):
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
        or rows != B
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


def try_front(qstage, projected, index_slots):
    """QueryStage.run_front: True when this front ran (the layer is then pending)."""
    k = getattr(qstage.indexer, "_tp16_idx", None)
    if k is None:
        return False
    k.pending = False
    if projected.shape[0] != B:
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
    if batch != B or q != Q:
        return None
    decode = _step(k)
    if decode is None or (batch, q) not in istage.fused.exchange_kernels:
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
    adapter.index(k.h, call)
    say("active: first TP16 index (score -> select -> exchange merge)", once="index")
    return istage.dcp_rows[:batch], istage.dcp_valid[:batch]
