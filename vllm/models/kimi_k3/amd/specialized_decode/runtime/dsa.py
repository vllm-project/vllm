# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3.1's DSA layers at DCP1 (``VLLM_KIMI_SD_DSA``): vLLM's query, KV and
indexer ops, then the sparse attention split-K -- ``split``: as ``dsa_attn``'s
own launch; ``fused`` (``auto``): in K2's launch, on its top CTAs -- and K2,
which merges its slices, runs W_UV and the gate (its fused M1b), then o_proj
and the MoE. ``VLLM_KIMI_SD_DSA_FOLD`` (fused): the attention reads the
indexer's logical top-k and the block table itself (no converter launch).

``prologue`` is ``MultiHeadLatentAttentionWrapper.forward`` and
``MLAAttention.forward`` up to the attention, op for op, writing the attention's
bf16 query (``concat_mla_q``'s rows) and the gate's sigmoid instead;
``convert_indices`` is ``forward_mqa``'s top-k remap. Pure uniform decode steps
of whole requests only, a request a block-table row in the fold (the layer runs
vLLM's ops otherwise).

``VLLM_KIMI_SD_DSA_PROLOGUE``: the AttnRes seam and ``prologue``'s projections,
norms and KV write run as one launch (D1a, ``dsa_pre``), then the indexer's
scoring and top-k (``indexer_tail``, vLLM's op).

``VLLM_KIMI_SD_DSA_FRONT``: one ``dsa_front`` launch runs the prologue and also
scores the MXFP4 indexer cache and selects the exact top-k (``DsaFront``), each
request on its own block-table row, where ``front_reasons``, ``front_fits`` and
the step's ``step_reasons`` allow, past D1a's rows with
``VLLM_KIMI_SD_DSA_PROLOGUE``; elsewhere the layer runs D1a or ``prologue``.

At DCP8 (the DCP group the TP group): the prologue scores the rank's key shard
(``prologue``, or ``dsa_front`` with ``dcp``: every row with local keys scored,
the selected keys' scores into the indexer's ``dcp_scores``), the MLA wrapper's
query gather (dsa_front's own through peer memory;
``VLLM_KIMI_SD_DSA_DCP_QG=0``: the wrapper's) and the sparse backend's DCP
decode (``dcp_attend``: the score merge, the sparse attention of all 96 heads
over the rank's KV shard; with ``VLLM_KIMI_SD_DSA_DCP_ATTN=k2`` K2 attends the
merged stream itself, ``dcp_key`` / ``dcp_inputs``, and dsa_front gathers the
scores it merges; ``VLLM_KIMI_SD_DSA_DCP_SG=0``: the all-gather), then K2,
whose M1b pushes every rank its heads' partials over peer memory and combines
them by LSE (as ``MLADCPManager.combine``), then W_UV, the gate, o_proj and the
MoE. D1a stays DCP1-only.
"""

from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.specialized_decode.runtime.final import FinalPending
from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import (
    MlaOpsLayer,
    _k2,
    _k2_key,
)
from vllm.models.kimi_k3.amd.specialized_decode.runtime.runner import MonoRunner
from vllm.models.kimi_k3.amd.specialized_decode.runtime.runs import (
    PendingExit,
    PendingFinal,
)

if TYPE_CHECKING:
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.decode import Step

logger = init_logger(__name__)

OFF, SPLIT, FUSED, AUTO = "off", "split", "fused", "auto"
SPLITS = (16, 32)
# the shapes ``dsa_attn`` is written for: heads a rank, kv_lora_rank, rope,
# nope, v head dims, the indexer's top-k, the fp8_ds_mla record's bytes
DSA_SHAPES = (12, 512, 64, 128, 128, 2048, 656)


def mode() -> str:
    """``VLLM_KIMI_SD_DSA``: off, split, fused or auto."""
    import vllm.envs as envs

    return envs.VLLM_KIMI_SD_DSA


def fused() -> bool:
    """The attention in K2's launch: ``fused``, and ``auto``'s pick."""
    return mode() in (FUSED, AUTO)


def dsa_key(runner: MonoRunner, width: int):
    """The sparse attention's build at this width (whole requests of
    ``num_spec + 1`` rows): its own launch (``split``) or K2's stage (``fused``,
    with the fold; past one request a request a block-table row, ``qlen``)."""
    import vllm.envs as envs
    from vllm.models.kimi_k3.amd.specialized_decode.levers import switch
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_attn

    stage = fused()
    fold = stage and envs.VLLM_KIMI_SD_DSA_FOLD
    q = runner.num_spec + 1
    # VLLM_KIMI_SD_DSA_SPLITS, fewer once the rows' slices outgrow the grid
    p = dsa_attn.splits_for(width, envs.VLLM_KIMI_SD_DSA_SPLITS)
    return dsa_attn.DsaAttnBuild(
        tokens=width,
        splits=p,
        chunk=dsa_attn.TOPK // p,
        fold=fold,
        standalone=not stage,
        part_fp32=envs.VLLM_KIMI_SD_DSA_PART_FP32,
        qlen=q if fold and width > q else 0,
        # the K2 stage's index loads; its own launch keeps the served order
        ibatch=int(switch("VLLM_KIMI_SD_DSA_IBATCH")) if stage else 0,
    )


def layer_shapes(layer) -> tuple:
    w = layer.self_attn.mla_attn
    a = w.mla_attn
    rec = getattr(a.impl, "get_fp8_ds_mla_row_bytes", None)
    return (
        a.num_heads,
        a.kv_lora_rank,
        a.qk_rope_head_dim,
        a.qk_nope_head_dim,
        a.v_head_dim,
        getattr(w, "topk_tokens", None),
        rec() if rec is not None and a.kv_cache_dtype == "fp8_ds_mla" else None,
    )


def _desc(t) -> str:
    if t is None:
        return "(none)"
    return f"{tuple(t.shape)} {t.dtype} strides {t.stride()}"


def dsa_reasons(runner: MonoRunner, layer) -> list[str]:
    """Why this DSA layer cannot run ``DsaM1Layer`` (empty: it can). The
    deployment's are checked at startup (``runtime.unsupported``), the steps'
    in ``plan`` and ``DsaM1Layer.launch``."""
    import vllm.envs as envs
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import DCP_SIZES

    m = mode()
    if m == OFF:
        return ["VLLM_KIMI_SD_DSA=off"]
    w = getattr(layer.self_attn, "mla_attn", None)
    a = getattr(w, "mla_attn", None)
    if w is None or a is None or w.indexer is None or not w.is_sparse:
        return ["a layer without DSA's sparse MLA"]
    shapes = layer_shapes(layer)
    dcp = runner.dcp > 1
    gather = getattr(getattr(a, "dcp_manager", None), "query_gather", None)
    topk = getattr(a.impl, "topk_indices_buffer", None)
    # the fold reads the top-k rows in place: int32, TOPK wide and dense
    rows_ok = (
        topk is not None
        and topk.dtype == torch.int32
        and topk.dim() == 2
        and topk.size(-1) == DSA_SHAPES[5]
        and topk.stride() == (DSA_SHAPES[5], 1)
    )
    checks = (
        (
            fused() and envs.VLLM_KIMI_SD_DSA_FOLD and not rows_ok,
            f"a top-k buffer {_desc(topk)} not [tokens, {DSA_SHAPES[5]}] dense "
            "int32 (VLLM_KIMI_SD_DSA_FOLD=0 converts it)",
        ),
        (
            envs.VLLM_KIMI_SD_DSA_SPLITS not in SPLITS,
            f"VLLM_KIMI_SD_DSA_SPLITS={envs.VLLM_KIMI_SD_DSA_SPLITS} (16 or 32)",
        ),
        (runner.dcp not in DCP_SIZES, f"DCP{runner.dcp} (DCP1 or 8 only)"),
        (dcp and gather is None, "DCP without the MLA wrapper's query gather"),
        # K2's M1b combines natural-log LSEs (``MLADCPManager.combine``'s default)
        (
            dcp and not getattr(a.impl, "lse_base_on_e", True),
            "a base-2 attention LSE at DCP",
        ),
        (a.kv_cache_dtype != "fp8_ds_mla", f"a {a.kv_cache_dtype} KV cache"),
        (
            shapes != DSA_SHAPES,
            f"DSA shapes {shapes} (heads, kv_lora_rank, rope, nope, v, top-k, "
            f"record bytes; {DSA_SHAPES} only)",
        ),
        # W_UV as the checkpoint's bf16 (``uv_bf16``), the query vLLM's bf16 bmm
        (
            a.is_aiter_triton_fp4_bmm_enabled
            or a.is_aiter_triton_fp8_bmm_enabled
            or getattr(a, "is_amx_bmm_enabled", False),
            "AITER's FP4 / FP8 MLA bmms (W_UV not bf16)",
        ),
        (a.q_pad_num_heads is not None, "a padded query (q_pad_num_heads)"),
        (w.q_lora_rank is None, "MLA without q-LoRA"),
        (w.g_proj is None, "MLA without the output gate (g_proj)"),
        (a.hisparse_cache is not None, "HiSparse"),
        (a.use_pcp, "prefill context parallelism"),
        (w.dcp_q_replicate, "DCP query replication"),
        (getattr(a.impl, "sinks", None) is not None, "attention sinks"),
    )
    return [why for bad, why in checks if bad]


def width_served(runner: MonoRunner, width: int) -> bool:
    """Whole requests a step (``dsa_attn``'s rows), every row's slices on
    resident CTAs (at DCP8 vLLM's sparse attention runs them: whole requests
    only)."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_attn

    if width % (runner.num_spec + 1):
        return False
    if runner.dcp > 1:
        return True
    try:
        dsa_attn.check(dsa_key(runner, width))
    except AssertionError:
        return False
    return True


# MI355X, real weights, 8-row requests: at 32 rows aiter beats vLLM's DSA layers
# by ~2.5% (k2 -3%); at 64 rows vLLM's are fastest (aiter -1..-5%, k2 -9%). At
# DCP8 the same: 32 rows +1.5% (+2.9% with K2's attention stage), 64 rows -7%
WIDE_DSA_DEFAULT = "32:aiter"
WIDE_DSA_MODES = ("k2", "aiter")


def wide_dsa_modes(widths, default: str = WIDE_DSA_DEFAULT) -> dict[int, str]:
    """``VLLM_KIMI_SD_WIDE_DSA`` at each wide width the DSA layers run on the
    prologue + K2 (``WideDsaLayer``): ``k2`` / ``aiter`` (every width), ``0``
    (none: vLLM's DSA layers) or ``<width>:<mode>,..`` (``<mode>`` k2, aiter or
    0; unlisted widths vLLM's); unset: ``default`` (``WIDE_DSA_DEFAULT``)."""
    import os

    spec = os.environ.get("VLLM_KIMI_SD_WIDE_DSA", default).strip()
    if ":" not in spec:
        modes = {} if spec in ("", "0") else dict.fromkeys(widths, spec)
    else:
        modes = {}
        for part in filter(None, (x.strip() for x in spec.split(","))):
            w, _, mode = part.partition(":")
            if not w.strip().isdigit() or not mode.strip():
                raise ValueError(
                    f"VLLM_KIMI_SD_WIDE_DSA={spec!r}: {part!r} is not <width>:<mode>"
                )
            mode = mode.strip()
            if mode != "0":
                modes[int(w)] = mode
    bad = sorted(set(modes.values()) - set(WIDE_DSA_MODES))
    if bad:
        raise ValueError(f"VLLM_KIMI_SD_WIDE_DSA={spec!r}: unknown mode(s) {bad}")
    return {w: m for w, m in modes.items() if w in widths}


FRONT_MAX_ROWS = 64


def front_qlen(width: int, qlen: int) -> int:
    """``DsaFrontBuild.qlen`` at ``width`` rows of ``qlen``-row requests: 0 (the
    1-D table) for one request."""
    return 0 if width == qlen else qlen


def front_fits(width: int, qlen: int) -> bool:
    """``dsa_front`` serves ``width`` rows of whole ``qlen``-row requests."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_front

    if width % qlen or width > FRONT_MAX_ROWS:
        return False
    key = dsa_front.DsaFrontBuild(
        tokens=width, nblocks=1, delta=False, qlen=front_qlen(width, qlen)
    )
    try:
        dsa_front.check(key)
    except AssertionError:
        return False
    return True


def prologue(w, positions, hidden, sd_q, sd_gate, md, kv_cache, slots) -> None:
    """``MultiHeadLatentAttentionWrapper.forward`` up to ``self.mla_attn`` and
    ``MLAAttention.forward`` (direct call) / ``forward_impl`` up to
    ``forward_mqa``'s attention, with the same ops: ``sd_q`` [S, 12, 576] gets
    the bf16 query ``concat_mla_q`` writes, ``sd_gate`` [S, 1536] the gate's
    sigmoid. Writes the KV cache and the indexer's top-k as they do."""
    a = w.mla_attn
    s = hidden.size(0)
    assert w.q_lora_rank is not None and not w.dcp_q_replicate
    assert a.hisparse_cache is None and not a.use_pcp
    assert md.num_prefills == 0 and md.num_decode_tokens == s
    assert md.num_actual_tokens == s
    qkv_lora = w.fused_qkv_a_proj(hidden)[0]
    q_c, kv_lora = qkv_lora.split(
        [w.q_lora_rank, w.kv_lora_rank + w.qk_rope_head_dim], dim=-1
    )
    if not w.fuse_qkv_rmsnorm:
        q_c = w.q_a_layernorm(q_c)
    kv_c, k_pe = kv_lora.split([w.kv_lora_rank, w.qk_rope_head_dim], dim=-1)
    if w.fuse_qkv_rmsnorm:
        from vllm.models.common.ops import fused_q_kv_rmsnorm

        q_c, kv_c_normed = fused_q_kv_rmsnorm(
            q_c,
            kv_c,
            w.q_a_layernorm.weight.data,
            w.kv_a_layernorm.weight.data,
            w.q_a_layernorm.variance_epsilon,
        )
    else:
        kv_c_normed = w.kv_a_layernorm(kv_c)
    k_pe = k_pe.unsqueeze(1)
    q = w.q_b_proj(q_c)[0].view(-1, w.num_heads, w.qk_head_dim)
    if w.rotary_emb is not None:
        q[..., w.qk_nope_head_dim :], k_pe = w.rotary_emb(
            positions, q[..., w.qk_nope_head_dim :], k_pe
        )
    if not w.skip_topk:
        w.indexer(hidden, q_c, positions, w.indexer_rope_emb)
    a.impl.record_logical_topk_ready()
    a.prepare_kv_cache_update(md)
    a.update_kv_cache(
        kv_c_normed, k_pe, kv_cache, slots, md, a.kv_cache_dtype, a._k_scale
    )
    # forward_impl's W_UK bmm into the query's latent columns, the rope beside
    # it (concat_mla_q's copy)
    nope, rope = q.split([w.qk_nope_head_dim, w.qk_rope_head_dim], dim=-1)
    torch.bmm(
        nope.transpose(0, 1),
        a.W_UK_T,
        out=sd_q[:s, :, : a.kv_lora_rank].transpose(0, 1),
    )
    sd_q[:s, :, a.kv_lora_rank :].copy_(rope)
    torch.sigmoid(w.g_proj(hidden)[0], out=sd_gate[:s])


def convert_indices(a, md, kv_cache, s: int) -> torch.Tensor:
    """``forward_mqa``'s top-k remap at DCP1: the step's flat cache rows in
    ``md.paged_kv_indices`` (row t's at ``md.paged_kv_indptr[t]``), remapped
    once per indexer write as it does."""
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
        fit_kpool_indices_to_aiter,
        triton_convert_req_index_to_global_index,
    )

    impl = a.impl
    _, block_stride_rows = _flat(kv_cache, md.block_size)
    if (
        impl.owns_indexer
        or md.remapped_epoch != impl.index_epoch
        or md.remapped_buf is not impl.topk_indices_buffer
    ):
        topk_indices = fit_kpool_indices_to_aiter(
            impl.topk_indices_buffer[:s], md.topk_tokens
        )
        triton_convert_req_index_to_global_index(
            md.req_id_per_token[:s],
            md.block_table,
            topk_indices,
            md.paged_kv_indptr,
            md.paged_kv_indices,
            BLOCK_SIZE=md.block_size,
            BLOCK_STRIDE_ROWS=block_stride_rows,
            NUM_TOPK_TOKENS=md.topk_tokens,
        )
        md.remapped_buf = impl.topk_indices_buffer
        md.remapped_epoch = impl.index_epoch
    return md.paged_kv_indices


def _flat(kv_cache, block_size: int):
    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

    return flat_kv_row_view(kv_cache, block_size)


def dsa_inputs(w, key, sd_q, kv_cache, md, idx):
    """``dsa_attn``'s inputs (``host_args``') and new partials, o
    [splits, S, 12, 512] and LSE [splits, S, 12] (M1b merges the splits).
    ``idx`` the converter's rows, or with the fold None: the indexer's top-k
    and the request's block table row (with ``qlen``: the requests' rows, a
    request a row)."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_attn

    a = w.mla_attn
    so, sl = dsa_attn.partial_shapes(key)
    dsa_in = dict(
        q=sd_q,
        kv=dsa_attn.kv_rows(kv_cache, md.block_size),
        iptr=md.paged_kv_indptr,
        scale=a.impl.scale,
    )
    if key.fold:
        # the engine sets the block size after the builds: a launch argument
        assert md.topk_tokens == dsa_attn.TOPK
        dsa_in.update(
            topk=a.impl.topk_indices_buffer,
            bt=md.block_table if key.qlen else md.block_table[0],
            bsr=_flat(kv_cache, md.block_size)[1],
            bs=md.block_size,
        )
    else:
        dsa_in.update(idx=idx)
    dt = torch.float32 if key.part_fp32 else torch.bfloat16
    po = sd_q.new_empty(so, dtype=dt)
    return dsa_in, po, torch.empty(sl, dtype=torch.float32, device=sd_q.device)


def dcp_attn_in_k2() -> bool:
    """`VLLM_KIMI_SD_DSA_DCP_ATTN=k2`: at DCP8 K2 runs the sparse attention
    (`dcp_key`) on vLLM's merged stream; default `vllm`: the sparse backend's
    attention (`dcp_attend`)."""
    import os

    return os.environ.get("VLLM_KIMI_SD_DSA_DCP_ATTN", "vllm") == "k2"


def dcp_qg_on() -> bool:
    """At DCP8 `dsa_front` gathers every rank's query itself (QG in peer
    memory) in place of the MLA wrapper's gather, at up to
    `dsa_front.QG_MAX_ROWS` rows; `VLLM_KIMI_SD_DSA_DCP_QG=0`: the wrapper's."""
    import os

    return os.environ.get("VLLM_KIMI_SD_DSA_DCP_QG", "1") == "1"


def dcp_sg_on() -> bool:
    """At DCP8 with K2's attention stage `dsa_front` gathers every rank's
    selected keys' scores itself (SG in peer memory) in place of the
    all-gather before the score merge, at up to `dsa_front.QG_MAX_ROWS` rows;
    `VLLM_KIMI_SD_DSA_DCP_SG=0`: the all-gather."""
    import os

    return os.environ.get("VLLM_KIMI_SD_DSA_DCP_SG", "1") == "1"


def dcp_key(width: int, ranks: int):
    """K2's DCP8 attention: every gathered head (`ranks` groups of 12) of
    `width` rows, one split a (token, group) over the rank's CSR."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_attn

    return dsa_attn.DsaAttnBuild(
        tokens=width,
        splits=1,
        chunk=dsa_attn.TOPK,
        standalone=False,
        groups=ranks,
    )


def dcp_attn_reasons(layer, runner: MonoRunner, width: int) -> list[str]:
    """Why K2 cannot run this layer's DCP8 attention at `width` (empty: it can)."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_attn

    impl = layer.self_attn.mla_attn.mla_attn.impl
    why = []
    try:
        dsa_attn.check(dcp_key(width, runner.dcp))
    except AssertionError:
        why.append(f"{width} rows x {runner.dcp} head groups past the grid")
    if getattr(impl, "dcp_scores", None) is None:
        why.append("no indexer scores to merge (`dcp_scores`)")
    return why


def dcp_inputs(w, sd_q, kv_cache, md, q=None, scores=None):
    """K2's DCP8 attention inputs and new partials, o [1, S, 96, 512] and LSE
    [1, S, 96]: the gathered query (`q`, dsa_front's, or the MLA wrapper's
    gather of `sd_q`), then the sparse backend's score merge (the indexer's
    `dcp_scores` all-gathered, or dsa_front's gathered `scores`;
    `merge_dcp_scores`) into this rank's CSR of physical KV rows, as its DCP
    decode builds it."""
    from vllm.distributed import get_dcp_group
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_attn
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import merge_dcp_scores

    a = w.mla_attn
    impl = a.impl
    s = sd_q.size(0)
    if q is None:
        q = a.dcp_manager.query_gather(sd_q)
    rows = dsa_attn.kv_rows(kv_cache, md.block_size)
    pitch = _flat(kv_cache, md.block_size)[1]
    if scores is None:
        scores = (
            get_dcp_group()
            .all_gather(impl.dcp_scores[:s].view(torch.int32), dim=1)
            .view(torch.float32)
        )
    pages = getattr(md, "_dcp_token_pages", None)
    if pages is None or pages.shape[0] != s:
        pages = md.block_table[md.req_id_per_token[:s]]
        md._dcp_token_pages = pages
    idx, iptr = merge_dcp_scores(
        scores,
        impl.topk_indices_buffer[:s],
        pages,
        impl.dcp_rank,
        impl.dcp_world_size,
        md.block_size,
        pitch,
    )
    dsa_in = dict(q=q, kv=rows, iptr=iptr, scale=impl.scale, idx=idx)
    po = q.new_empty(1, s, q.size(1), dsa_attn.KVL)
    pl = torch.empty(1, s, q.size(1), dtype=torch.float32, device=q.device)
    return dsa_in, po, pl


def dcp_attend(w, sd_q, kv_cache, md, q=None):
    """DCP8: the rank's query heads ``sd_q`` [S, 12, 576] gathered to every
    rank's 96 (the MLA wrapper's gather; ``q``: dsa_front's), then the sparse
    backend's DCP decode on this rank's KV shard (the indexer's score merge,
    the sparse attention): ``o`` [S, 96, 512] and its LSE [S, 96], rank p's
    heads at 12 p .. (the order K2's M1b pushes them in)."""
    a = w.mla_attn
    if q is None:
        q = a.dcp_manager.query_gather(sd_q)
    return a.impl.forward_mqa(q, kv_cache, md, a)


def prologue_on() -> bool:
    """``VLLM_KIMI_SD_DSA_PROLOGUE``: D1a in place of ``prologue``."""
    import vllm.envs as envs

    return envs.VLLM_KIMI_SD_DSA_PROLOGUE


def pre_rows() -> int:
    """The most rows a D1a launch serves (``dsa_pre.max_build``)."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_pre

    return dsa_pre.max_build().tokens


# MI355X, c8 decode, 128K requests: at 32 rows two D1a launches beat vLLM's
# prologue (77 vs ~85 us a layer); at 48 / 64 rows three / four lose (157 vs
# ~110 at 64: each launch reads every projection weight)
WIDE_PRE_ROWS = 32


def wide_pre_rows() -> int:
    """``VLLM_KIMI_SD_WIDE_DSA_PRE``: up to these rows the wide DSA layers run D1a
    (with ``VLLM_KIMI_SD_DSA_PROLOGUE``), ``pre_rows`` rows a launch, in place of
    the front or vLLM's prologue; 0: never (default ``WIDE_PRE_ROWS``)."""
    import os

    return int(os.environ.get("VLLM_KIMI_SD_WIDE_DSA_PRE", WIDE_PRE_ROWS))


def pre_slots(runner: MonoRunner, layer, width: int) -> list[int]:
    """The mailbox slots of a DSA layer's chunked D1a launches: the layer's own,
    then slots below K2's (128 + layer) no DSA layer takes, distinct over the
    layers (``runner.dsa_layers``): a wide step's other launches on the
    runner's epoch are the DSA layers' K2s (the KDA layers' wide launches keep
    their own epoch)."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import kda
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.wide import MAX_WIDE

    rows = pre_rows()
    dsa = sorted(runner.dsa_layers)
    extra = -(-width // rows) - 1
    most = -(-MAX_WIDE // rows) - 1
    free = [s for s in range(1, kda.TAG_SLOTS // 2) if s not in dsa]
    j = dsa.index(layer.layer_idx)
    assert (j + 1) * most <= len(free), (len(dsa), most)
    return [layer.layer_idx, *free[j * most : j * most + extra]]


def pre_opt() -> int:
    """D1a's ``DsaPreBuild.opt`` (``VLLM_KIMI_SD_DSA_PROLOGUE_OPT``; -1: the
    build's default)."""
    import vllm.envs as envs
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_pre

    opt = envs.VLLM_KIMI_SD_DSA_PROLOGUE_OPT
    return dsa_pre.DSA_PRE_OPT if opt < 0 else opt


def indexer_prep_on(w) -> bool:
    """D1a runs the MXFP4 indexer's prep (``VLLM_KIMI_SD_DSA_PROLOGUE_INDEXER``
    with ``VLLM_K3_FUSED_INDEXER_PREP``): a layer that runs its own 2048-wide top-k
    with 32 x 128 heads."""
    from vllm.models.kimi_k3.amd.specialized_decode.levers import (
        PROLOGUE_INDEXER,
        lever_on,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_pre

    ind = w.indexer
    return (
        lever_on(PROLOGUE_INDEXER)
        and getattr(ind, "fused_prep", False)
        and not w.skip_topk
        and ind.index_num_heads == dsa_pre.IVN
        and ind.index_head_dim == dsa_pre.IKD
        and ind.dcp_scores is None
        and ind.topk_indices_buffer is not None
        and ind.topk_indices_buffer.shape[1] == dsa_pre.TOPK
    )


def pre_weights(w) -> dict:
    """D1a's weights: views of the loaded parameters; the indexer key norm's
    bf16 weight / bias (``KimiK3DSAIndexerKNorm``'s cached copies, or made)."""
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import mla

    a, ind = w.mla_attn, w.indexer
    w_qkv, w_g = mla.qkv_gate_weights(w)
    kn = ind.k_index_norm
    nw, nb = getattr(kn, "weight_bf16", None), getattr(kn, "bias_bf16", None)
    if nw is None or nw.dtype != torch.bfloat16:
        nw, nb = kn.weight.to(torch.bfloat16), kn.bias.to(torch.bfloat16)
        # D1a bypasses the norm's forward, which fills the cache: fill it here
        # (``prologue_reasons`` runs this at init), else every captured step
        # replays the two casts. Never from a capture: its pool reuses them.
        if not torch.cuda.is_current_stream_capturing():
            kn.weight_bf16, kn.bias_bf16 = nw, nb
    return dict(
        w_qkv=w_qkv,
        w_g=w_g,
        w_ik=ind.wk_index.weight,
        w_iv=ind.wv_index.weight,
        q_nw=w.q_a_layernorm.weight,
        kv_nw=w.kv_a_layernorm.weight,
        ik_nw=nw,
        ik_nb=nb,
        w_qb=w.q_b_proj.weight,
        w_iq=ind.wq_index.weight,
        w_uk=a.W_UK_T,
    )


def prologue_reasons(layer, kv_cache=None) -> list[str]:
    """Why D1a cannot run this DSA layer's prologue (empty: it can)."""
    from vllm.models.kimi_k3.amd.dsa import KimiK3DSAIndexerKNorm
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_pre

    w = layer.self_attn.mla_attn
    ind = w.indexer
    why = []
    if not getattr(ind, "use_fp4", False):
        why.append("an FP8 indexer cache (MXFP4 only)")
    if not isinstance(getattr(ind, "k_index_norm", None), KimiK3DSAIndexerKNorm):
        why.append("an indexer key norm other than the LayerNorm")
    if w.rotary_emb is not None or w.indexer_rope_emb is not None:
        why.append("RoPE (NoPE only)")
    if w.g_proj is None:
        why.append("no output gate")
    if why:
        return why
    t = pre_weights(w)
    t.pop("q_nw"), t.pop("kv_nw")
    if kv_cache is None:
        kv_cache = torch.empty(1, 1, dsa_pre.REC, dtype=torch.uint8)
    return dsa_pre.check_inputs(kv_cache=kv_cache, **t)


def _score_enabled(layer) -> bool:
    """Only the narrow, tiled K3.1 path with one folded consumer per TP rank."""
    import os

    if os.getenv("K31_DSA_PRE_SCORE") != "1" or layer.tiled_pre is None:
        return False
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.pull import supports
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.tiled import DSA_PROJECTIONS

    return (
        pre_opt() == 253
        and supports(layer, layer.runner)
        and all(k in layer.tiled_pre for k in DSA_PROJECTIONS)
    )


def _score_row(ind, md, device):
    """One full causal row per rank, matching the sharded indexer's decode tile."""
    from vllm.distributed import get_tp_group
    from vllm.models.kimi_k3.amd.dsa import _SHARD_INDEXER
    from vllm.models.kimi_k3.amd.ops.fp4_indexer import decode_tile_size

    dec = md.decode
    table = md.block_table
    if (
        not _SHARD_INDEXER
        or ind.dcp_scores is not None
        or md.num_prefills
        or not md.num_decodes
        or md.num_decode_tokens != 8
        or dec is None
        or dec.requires_padding
        or dec.query_start_loc is None
        or dec.query_start_loc.numel() != 2
        or dec.seq_lens.numel() != 8
        or dec.seq_lens.dtype != torch.int32
        or dec.seq_lens.device != device
        or not dec.seq_lens.is_contiguous()
        or table is None
        or table.dtype != torch.int32
        or table.device != device
        or table.ndim != 2
        or table.size(0) < 1
        or table.size(1) not in (16384, 16400)
        or table.stride(1) != 1
    ):
        return None
    pitch = table.shape[1] * 64
    if (
        decode_tile_size(
            ind.max_model_len,
            pitch,
            ind.topk_indices_buffer.shape[1],
            ind.index_num_heads,
        )
        < 8
    ):
        return None
    group = get_tp_group()
    if group.world_size != 8:
        return None
    rank = group.rank_in_group
    ends = dec.seq_lens.view(-1)
    return (
        group,
        ends,
        dict(
            score_logits=torch.empty((1, pitch), dtype=torch.float32, device=device),
            score_table=table[:1],
            score_end=ends[rank : rank + 1],
            score_row=rank,
        ),
    )


def indexer_tail(w, iq, ik, iv, prep=None) -> None:
    """``KimiK3DSAIndexer.forward`` past its projections (D1a's ``iq``, ``ik``,
    ``iv``): ``kimi_fp4_indexer`` (the key store, scoring, top-k). ``prep``:
    D1a's MXFP4 query, scales and head weights (it stored the keys and reset
    the top-k rows), leaving the op its scoring and top-k."""
    from vllm.distributed import get_dcp_group

    ind = w.indexer
    dcp = get_dcp_group()
    torch.ops.vllm.kimi_fp4_indexer(
        iq.view(-1, ind.index_num_heads, ind.index_head_dim),
        ik,
        iv,
        ind.k_cache.kv_cache,
        ind.topk_indices_buffer,
        ind.k_cache.prefix,
        ind.max_model_len,
        dcp.rank_in_group,
        dcp.world_size,
        ind.cp_interleave,
        ind.indexer_weight_scale * ind.index_softmax_scale,
        ind.dcp_scores,
        # D1a already applied the key LayerNorm (no k_norm). fused_prep only with
        # D1a's prep: without it, the op's unfused prep as before D1a ran it.
        prep is not None,
        None,
        None,
        0.0,
        *(prep if prep is not None else (None, None, None)),
    )


def front_on() -> bool:
    """``VLLM_KIMI_SD_DSA_FRONT``: ``dsa_front`` in place of the prologue."""
    import vllm.envs as envs

    return envs.VLLM_KIMI_SD_DSA_FRONT


def front_reasons(layer, runner: MonoRunner) -> list[str]:
    """Why ``dsa_front`` cannot run this layer's prologue (empty: it can)."""
    from vllm.models.kimi_k3.amd.dsa import KimiK3DSAIndexerKNorm

    w = layer.self_attn.mla_attn
    ix = w.indexer
    bf = torch.bfloat16
    shapes = (
        (w.fused_qkv_a_proj.weight, (2112, 7168)),
        (getattr(w.g_proj, "weight", None), (1536, 7168)),
        (w.q_b_proj.weight, (2304, 1536)),
        (ix.wq_index.weight, (4096, 1536)),
        (ix.wk_index.weight, (128, 7168)),
        (ix.wv_index.weight, (32, 7168)),
        (w.mla_attn.W_UK_T, (12, 128, 512)),
    )
    checks = (
        (
            any(
                t is None or tuple(t.shape) != shape or t.dtype != bf
                for t, shape in shapes
            ),
            "weights other than bf16 at K3.1's shapes",
        ),
        (
            # the kernel reads the projection weights by row pitch = K
            any(t is not None and not t.is_contiguous() for t, _ in shapes[:6]),
            "non-contiguous projection weights",
        ),
        (not getattr(ix, "use_fp4", False), "an FP8 indexer cache (MXFP4 only)"),
        (
            not isinstance(ix.k_index_norm, KimiK3DSAIndexerKNorm),
            "an indexer key norm other than the LayerNorm",
        ),
        (
            (ix.index_num_heads, ix.index_head_dim) != (32, 128),
            "indexer heads other than 32 x 128",
        ),
        (w.skip_topk, "a shared top-k"),
        (
            runner.dcp > 1 and ix.dcp_scores is None,
            "DCP without the indexer's score buffer (the sparse backend's merge)",
        ),
        (w.indexer_rope_emb is not None, "the indexer's RoPE"),
        (layer.is_block_write_layer, "a block-write layer"),
        (runner.num_spec + 1 > 8, "more than 8 rows a request"),
    )
    return [why for bad, why in checks if bad]


def front_buffers(runner: MonoRunner, key, width: int, pages: int) -> dict:
    """The step's ``dsa_front`` buffers, one set a runner, each grown to the
    largest of the builds it serves (the scratch grows with ``nblocks``, the
    rest with the rows and the block table's pages)."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_front

    nb = max(
        dsa_front.scratch_bytes(dsa_front.DsaFrontBuild(**{**key, "delta": d}))
        for d in (False, True)
    )
    u8, f32 = torch.uint8, torch.float32
    want = {
        "scratch": ((nb,), u8),
        "iq_pay": ((width, 32, 64), u8),
        "iq_sc": ((width, 256), u8),
        "iq_w": ((width, 32), f32),
        "scores": ((width, pages * 64), f32),
    }
    if key.get("qg"):
        want["q_all"] = ((width, runner.dcp * DSA_SHAPES[0], 576), torch.bfloat16)
    if key.get("sg"):
        want["sg_out"] = ((width, runner.dcp * DSA_SHAPES[5]), f32)
    dev = runner.epoch.device
    if runner.dsa_front is None:
        runner.dsa_front = {}
    bufs = runner.dsa_front
    for name, (shape, dtype) in want.items():
        old = bufs.get(name)
        if old is not None and all(o >= n for o, n in zip(old.shape, shape)):
            continue
        if old is not None:
            shape = tuple(max(o, n) for o, n in zip(old.shape, shape))
        if name == "scores":
            rows, ld = shape
            flat = torch.zeros(rows * ld + 16384, dtype=dtype, device=dev)
            bufs[name] = flat[: rows * ld].view(rows, ld)
        else:
            bufs[name] = torch.zeros(shape, dtype=dtype, device=dev)
    return bufs


def front_w_uk(attn) -> torch.Tensor:
    """W_UK K-dense ([12, 512, 128], ``dsa_front``'s layout), made once a layer
    (the executor serves no weight reloads)."""
    w_uk = getattr(attn, "_sd_w_uk_kdense", None)
    if w_uk is None:
        w_uk = attn.mla_attn.mla_attn.W_UK_T.transpose(1, 2).contiguous()
        attn._sd_w_uk_kdense = w_uk
    return w_uk


def front_dcp_scores(scores, topk, out) -> None:
    """DCP: the score of each local key ``dsa_front`` selected (``topk`` [S,
    TOPK] local positions, -1 past a row's keys: -inf), into the indexer's
    ``dcp_scores`` [S, TOPK], where the sparse backend's merge reads them."""
    idx = topk.long()
    vals = scores.gather(1, idx.clamp_min(0))
    torch.where(idx >= 0, vals, vals.new_full((), float("-inf")), out=out)


class DsaFront:
    """A layer's ``dsa_front`` build and the runner's step buffers. Weights are
    views taken at every launch but W_UK's K-dense copy (``front_w_uk``) and
    the index key norm's bf16 weights (``pre_weights``')."""

    def __init__(self, layer, runner: MonoRunner, width: int, sg: bool = False):
        """`sg`: K2 attends the merged stream (`dcp_inputs`), so the front may
        gather the scores it merges."""
        w = layer.self_attn.mla_attn
        ix = w.indexer
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import (
            dsa_front,
        )

        self.w_uk = front_w_uk(layer.self_attn)
        pw = pre_weights(w)
        self.ln_w, self.ln_b = pw["ik_nw"], pw["ik_nb"]
        pages = -(-ix.max_model_len // 64)
        pages = -(-pages // 128) * 128
        self.q = runner.num_spec + 1
        peered = (
            runner.dcp > 1
            and runner.dsa_qg_off is not None
            and width <= dsa_front.QG_MAX_ROWS
        )
        self.qg = peered and dcp_qg_on()
        self.sg = peered and sg and dcp_sg_on()
        self.kw = dict(
            tokens=width,
            nblocks=layer.prev_valid_blocks,
            eps=layer.self_attention_res_norm.variance_epsilon,
            out_eps=layer.input_layernorm.variance_epsilon,
            q_eps=w.q_a_layernorm.variance_epsilon,
            kv_eps=w.kv_a_layernorm.variance_epsilon,
            k_eps=ix.k_index_norm.eps,
            wscale=float(
                torch.tensor(
                    ix.indexer_weight_scale * ix.index_softmax_scale,
                    dtype=torch.float32,
                )
            ),
            max_pages=pages,
            qlen=front_qlen(width, self.q),
            dcp=runner.dcp > 1,
            qg=self.qg,
            peer_off=runner.dsa_qg_off if self.qg else 0,
            sg=self.sg,
            sg_off=runner.dsa_sg_off if self.sg else 0,
        )
        self.bufs = front_buffers(runner, self.kw, width, pages)
        self.pages = pages

    def key(self, delta: bool):
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import (
            dsa_front,
        )

        return dsa_front.DsaFrontBuild(delta=delta, **self.kw)

    def step_reasons(self, ix, im, kv_cache, s: int) -> list[str]:
        """Why this step runs the layer's other prologue (fixed at capture)."""
        if im is None or im.decode is None or im.block_table is None:
            return ["no indexer decode metadata"]
        dec, bt, cache = im.decode, im.block_table, ix.k_cache.kv_cache
        ends = dec.seq_lens.reshape(-1)
        checks = (
            (
                im.num_prefills or im.num_decode_tokens != s,
                "indexer rows other than the step's decode rows",
            ),
            (
                im.num_decodes * self.q != s
                or bt.dim() != 2
                or bt.size(0) < s // self.q,
                "indexer requests other than the step's",
            ),
            (
                dec.query_start_loc is None
                or dec.requires_padding
                or ends.numel() != s
                or ends.dtype != torch.int32,
                "padded decode rows",
            ),
            (bt.dtype != torch.int32 or bt.stride(1) != 1, "a block table layout"),
            (bt.shape[1] > self.pages, "a block table past max_model_len"),
            (
                im.slot_mapping.dtype != torch.int64 or im.slot_mapping.numel() != s,
                "indexer slots",
            ),
            (
                cache.dtype != torch.uint8
                or tuple(cache.shape[1:]) != (64, 68)
                or cache.stride()[1:] != (68, 1),
                "an indexer cache not MXFP4 [pages, 64, 68]",
            ),
            (kv_cache.view(torch.uint8).stride(-1) != 1, "a strided KV record"),
        )
        return [why for bad, why in checks if bad]

    def launch(
        self, layer, runner, prefix, blocks, delta, sd_q, gate, kv_cache, slots, im
    ):
        """The front's launch -> (every rank's query [S, 96, 576] with `qg`,
        `sd_q` then unwritten; every rank's selected keys' scores [S, 8 x
        2048] with `sg`, the indexer's `dcp_scores` then unwritten), None
        where off."""
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import (
            dsa_front,
        )
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import (
            HIDDEN,
        )

        w = layer.self_attn.mla_attn
        ix = w.indexer
        s = prefix.size(0)
        b = self.bufs
        args = runner.launch_args()
        args["scratch"] = b["scratch"]
        q_all = b["q_all"][:s] if self.qg else None
        sg_out = b["sg_out"][:s] if self.sg else None
        if self.qg or self.sg:
            args.update(runner.peer_args())
        bt = im.block_table
        bt = bt[: s // self.q] if self.kw["qlen"] else bt[0]
        dsa_front.dsa_front(
            self.key(delta is not None),
            prefix=prefix,
            delta=delta,
            blocks=blocks,
            ares_nw=layer.self_attention_res_norm.weight,
            ares_qk=layer.self_attention_res_proj.weight.view(HIDDEN),
            in_nw=layer.input_layernorm.weight,
            w_qkv=w.fused_qkv_a_proj.weight,
            w_g=w.g_proj.weight,
            w_wk=ix.wk_index.weight,
            w_wv=ix.wv_index.weight,
            q_nw=w.q_a_layernorm.weight,
            kv_nw=w.kv_a_layernorm.weight,
            w_qb=w.q_b_proj.weight,
            w_iq=ix.wq_index.weight,
            w_uk=self.w_uk,
            ln_w=self.ln_w,
            ln_b=self.ln_b,
            kv_cache=kv_cache.view(torch.uint8),
            idx_cache=ix.k_cache.kv_cache,
            slots=slots[:s],
            islots=im.slot_mapping,
            gate_out=gate,
            q_out=sd_q if q_all is None else q_all,
            iq_pay=b["iq_pay"],
            iq_sc=b["iq_sc"],
            iq_w=b["iq_w"],
            idx_bt=bt,
            row_ends=im.decode.seq_lens.reshape(-1),
            scores=b["scores"],
            topk_out=ix.topk_indices_buffer,
            sg_out=sg_out,
            layer=layer.layer_idx,
            **args,
        )
        if self.kw["dcp"] and not self.sg:
            front_dcp_scores(
                b["scores"][:s], ix.topk_indices_buffer[:s], ix.dcp_scores[:s]
            )
        w.mla_attn.impl.record_logical_topk_ready()
        return q_all, sg_out


class DsaM1Layer(MlaOpsLayer):
    """A DSA layer: vLLM's query, KV and indexer ops (``prologue``; or D1a, or
    ``dsa_front`` with the indexer's scoring and top-k), the top-k remap,
    ``dsa_attn``'s slices, then K2 (the slices merged, W_UV and the gate in its
    M1b, then o_proj and the MoE)."""

    final_join = None
    terminal_join = None

    def __init__(self, layer, runner: MonoRunner, width: int):
        super().__init__(layer, runner, width)
        self.wrapper = layer.self_attn.mla_attn
        self.q = runner.num_spec + 1
        self.next_run = None
        self.next_snapshot = False
        dcp = runner.dcp > 1
        # DCP8: vLLM's sparse attention on the rank's shard (no attention build)
        self.key = None if dcp else dsa_key(runner, width)
        self._w_v: torch.Tensor | None = None
        self.tiled_pre: dict[str, torch.Tensor] | None = None
        # D1a's layouts fit the runner's scratch up to dsa_pre.max_build's rows;
        # wider (wide) steps run the front or vLLM's prologue, or D1a a chunk of
        # rows a launch (`pre_chunked`)
        rows = pre_rows()
        self.pre = prologue_on() and not dcp and (width <= rows or self.pre_chunked())
        # (first row, rows, mailbox slot) of each D1a launch
        self.chunks = [(0, width, layer.layer_idx)]
        if self.pre and width > rows:
            self.chunks = [
                (r, min(rows, width - r), s)
                for r, s in zip(range(0, width, rows), pre_slots(runner, layer, width))
            ]
        if self.pre:
            why = prologue_reasons(layer)
            if why:
                raise ValueError(
                    "Kimi-K3 specialized decode: VLLM_KIMI_SD_DSA_PROLOGUE=1 does "
                    "not support: " + "; ".join(why)
                )
        self.idx = self.pre and indexer_prep_on(self.wrapper)
        self.score_ctas = 0
        self.pair_iq = False
        if self.pre:
            logger.info_once(
                "Kimi-K3 specialized decode: D1a runs the MXFP4 indexer prep: %s",
                self.idx,
            )
        self.front = None
        if dcp and dcp_attn_in_k2():
            why = dcp_attn_reasons(layer, runner, width)
            if why:
                logger.info_once(
                    "Kimi-K3 specialized decode: the DSA layers' DCP%d attention "
                    "runs as vLLM's (VLLM_KIMI_SD_DSA_DCP_ATTN=k2: %s)",
                    runner.dcp,
                    "; ".join(why),
                )
            else:
                self.key = dcp_key(width, runner.dcp)
                logger.info_once(
                    "Kimi-K3 specialized decode: K2 runs the DSA layers' DCP%d "
                    "sparse attention (%d head groups a token)",
                    runner.dcp,
                    runner.dcp,
                )
        if dcp:
            logger.info_once(
                "Kimi-K3 specialized decode: the DSA layers at DCP%d run the "
                "prologue (vLLM's ops or dsa_front on the rank's key shard), vLLM's "
                "score merge and sparse attention on the rank's KV shard, then K2 "
                "(the ranks' LSE combine, W_UV and the gate in its M1b)",
                runner.dcp,
            )
        if self.pre and len(self.chunks) > 1:
            logger.info_once(
                "Kimi-K3 specialized decode: the DSA layers run D1a at width %d, "
                "%d launches of up to %d rows",
                width,
                len(self.chunks),
                rows,
            )
        elif front_on() and self.pre:
            # D1a + the indexer's scoring and top-k beat the front up to D1a's
            # rows (MI355X, 128K: 69 / 82 vs 137 / 167 us at 8 / 16 rows)
            logger.info_once(
                "Kimi-K3 specialized decode: the DSA layers run D1a up to %d rows "
                "(VLLM_KIMI_SD_DSA_FRONT: dsa_front past them)",
                rows,
            )
        elif front_on() and self.front_allowed():
            why = front_reasons(layer, runner)
            if not front_fits(width, self.q):
                why.append(f"{width} rows a step")
            if why:
                logger.info_once(
                    "Kimi-K3 specialized decode: the DSA layers run %s "
                    "(VLLM_KIMI_SD_DSA_FRONT: %s)",
                    "D1a" if self.pre else "vLLM's prologue",
                    "; ".join(why),
                )
            else:
                self.front = DsaFront(
                    layer, runner, width, sg=dcp and self.key is not None
                )
                logger.info_once(
                    "Kimi-K3 specialized decode: dsa_front runs the DSA "
                    "prologue at width %d (%d requests of %d rows)",
                    width,
                    width // self.q,
                    self.q,
                )
                if self.front.qg:
                    logger.info_once(
                        "Kimi-K3 specialized decode: dsa_front gathers the DSA "
                        "layers' DCP%d query through peer memory at width %d",
                        runner.dcp,
                        width,
                    )
                if self.front.sg:
                    logger.info_once(
                        "Kimi-K3 specialized decode: dsa_front gathers the DSA "
                        "layers' DCP%d top-k scores through peer memory at width "
                        "%d",
                        runner.dcp,
                        width,
                    )

    def front_allowed(self) -> bool:
        """Whether this layer may build ``dsa_front`` (decided before its
        buffers are grown)."""
        return True

    def pre_chunked(self) -> bool:
        """D1a a chunk of rows a launch past its rows."""
        return False

    def _pre_key(self, delta: bool, tokens: int | None = None, *, score=False):
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_pre

        layer, w = self.layer, self.wrapper
        return dsa_pre.DsaPreBuild(
            tokens=tokens or self.width,
            nblocks=layer.prev_valid_blocks,
            delta=delta,
            eps=layer.self_attention_res_norm.variance_epsilon,
            out_eps=layer.input_layernorm.variance_epsilon,
            q_eps=w.q_a_layernorm.variance_epsilon,
            kv_eps=w.kv_a_layernorm.variance_epsilon,
            k_eps=w.indexer.k_index_norm.eps,
            idx=self.idx,
            iw_scale=(
                w.indexer.indexer_weight_scale * w.indexer.index_softmax_scale
                if self.idx
                else 1.0
            ),
            opt=pre_opt(),
            tiled=self.tiled_pre is not None,
            score_ctas=self.score_ctas if score else 0,
            pair_iq=score and self.pair_iq,
        )

    def builds(self) -> list:
        k2 = _k2_key(
            self.layer, self.runner, self.width, False, True, self.key, uv_bf16=True
        )
        out = [self.key, k2] if self.key is not None and self.key.standalone else [k2]
        if self.front is not None:
            out = [*(self.front.key(d) for d in (True, False)), *out]
        # a layer after another always has a pending delta
        pre = [self._pre_key(True, n) for n in sorted({n for _, n, _ in self.chunks})]
        # The tiled views were prepared after layer construction. Freeze
        # this choice together with both the regular and fused prebuilds.
        if _score_enabled(self):
            import os

            self.score_ctas = 256
            self.pair_iq = os.getenv("K31_DSA_PAIR_IQ") == "1"
            pre.append(self._pre_key(True, score=True))
        return [*pre, *out] if self.pre else out

    def w_v(self) -> torch.Tensor:
        """W_UV as M1b's bf16 [12, 128 v, 512 k], k dense: a view of vLLM's
        [12, 512, 128] where its strides allow, else a copy (made once)."""
        if self._w_v is None:
            w_v = self.wrapper.mla_attn.W_UV.transpose(1, 2)
            if w_v.stride(-1) != 1 or w_v.data_ptr() % 16:
                w_v = w_v.contiguous()
            self._w_v = w_v
        return self._w_v

    def launch(self, step: "Step", positions, prefix_sum, block_residual, prefix_delta):
        from vllm.models.kimi_k3.amd.linear import _apply_attn_res
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import (
            dsa_attn,
        )
        from vllm.models.kimi_k3.amd.specialized_decode.runtime import mla

        layer, w, runner = self.layer, self.wrapper, self.runner
        a = w.mla_attn
        md, _, kv_cache, slots = mla.context(w)
        s = prefix_sum.size(0)
        if (
            md.num_prefills
            or md.num_decodes * self.q != s
            or md.num_decode_tokens != s
            or md.num_actual_tokens != s
        ):
            # not a pure step of whole requests the kernels serve
            if isinstance(prefix_delta, (PendingExit, FinalPending)):
                prefix_delta = prefix_delta.materialize()
            return self.unserved(
                step, positions, prefix_sum, block_residual, prefix_delta
            )
        if (
            isinstance(prefix_delta, (PendingExit, FinalPending))
            and prefix_delta.consumer is not self
        ):
            raise RuntimeError("Kimi DSA projection consumed out of order")
        if self.first:
            runner.step_begin()
        sd_q = prefix_sum.new_empty(s, dsa_attn.NH, dsa_attn.ENTRY)
        gate = prefix_sum.new_empty(s, dsa_attn.NH * a.v_head_dim)
        hidden_states = None
        im = None
        q_all = sg_scores = None
        pull = None
        if self.front is not None:
            im = step.attn_metadata.get(w.indexer.k_cache.prefix)
            why = self.front.step_reasons(w.indexer, im, kv_cache, s)
            if why:
                logger.info_once(
                    "Kimi-K3 specialized decode: a DSA step runs %s (%s)",
                    "D1a" if self.pre else "vLLM's prologue",
                    "; ".join(why),
                )
                im = None
        if im is not None:
            assert self.front is not None
            a.prepare_kv_cache_update(md)
            q_all, sg_scores = self.front.launch(
                layer, runner, prefix_sum, block_residual, prefix_delta,
                sd_q, gate, kv_cache, slots, im,
            )  # fmt: skip
        elif (
            self.pre
            and s == self.width == self.q == 8
            and runner.pull is not None
            and torch.cuda.is_current_stream_capturing()
        ):
            from .pull import capture

            with capture(runner.pull, a.impl.topk_indices_buffer) as call:
                self.launch_pre(prefix_sum, block_residual, prefix_delta, sd_q, gate,
                                md, kv_cache, slots, call)  # fmt: skip
            if call.published or call.pending is not None:
                pull = call
                logger.info_once("TP8 folded K2 reads tagged top-k rows from peers")
        elif self.pre:
            self.launch_pre(prefix_sum, block_residual, prefix_delta, sd_q, gate,
                            md, kv_cache, slots)  # fmt: skip
        else:
            hidden_states = _apply_attn_res(
                prefix_sum,
                block_residual,
                layer.self_attention_res_proj,
                layer.self_attention_res_norm,
                layer.prev_valid_blocks,
                delta=prefix_delta,
                output_norm=layer.input_layernorm,
                quant_key=layer.self_attn.get_input_quant_key(),
            )
            prologue(w, positions, hidden_states, sd_q, gate, md, kv_cache, slots)
        if self.key is None:
            dsa_in = None
            o, lse = dcp_attend(w, sd_q, kv_cache, md, q_all)
        else:
            if runner.dcp > 1:
                dsa_in, po, pl = dcp_inputs(w, sd_q, kv_cache, md, q_all, sg_scores)
            else:
                idx = None if self.key.fold else convert_indices(a, md, kv_cache, s)
                dsa_in, po, pl = dsa_inputs(w, self.key, sd_q, kv_cache, md, idx)
                if pull is not None:
                    dsa_in["pull_metadata"] = pull.state.words
                    if pull.pending is not None:
                        dsa_in["pending_pull"] = pull
                if self.key.standalone:
                    dsa_attn.dsa_attn_launch(self.key, part_o=po, part_lse=pl, **dsa_in)
                    dsa_in = None
            o, lse = po[0], pl[0]
        core = torch.empty_like(gate)
        m1b_in = dict(
            o=o,
            lse=lse,
            # read at DCP8 only: M1b's push masks empty rows by these, as the MLA
            # wrapper's DCP combine does
            seq_lens=md.seq_lens,
            qsl=md.query_start_loc,
            w_v=self.w_v(),
            w_v_scale=None,
            gate=gate,
        )
        if self.next_run is not None:
            assert step.kernels.get(layer.layer_idx + 1) is self.next_run
        out = self.post(core, prefix_sum, block_residual, m1b_in, dsa_in)
        if (
            verify_on()
            # at DCP8 vLLM's DSA layer leaves q_concat_buffer unwritten (its
            # query goes through the DCP all-gather): the check would compare
            # against a stale buffer
            and self.runner.dcp == 1
            and hidden_states is not None
            and not torch.cuda.is_current_stream_capturing()
        ):
            self.verify(positions, hidden_states, sd_q, core, kv_cache, md, slots)
        return prefix_sum, block_residual, out

    def post(self, core, prefix_sum, block_residual, m1b_in, dsa_in):
        """K2 from the prologue's query and top-k: the MoE output."""
        pending = None
        if self.next_run is not None:
            edge = PendingFinal(self.layer.layer_idx, self.next_run)
            if self.next_run.step_reason(prefix_sum, edge) is None:
                pending = edge
        key = pending.consumer.join_key if pending is not None else None
        # An ordinary publisher (e.g. split scoring) has already advanced
        # the generation. Never run an inline selector on that row.
        call = dsa_in.pop("pending_pull", None) if dsa_in is not None else None
        if call is not None and self.terminal_join is not None and not verify_on():
            return self.terminal_join.launch(
                self, call, core, prefix_sum, block_residual, m1b_in, dsa_in
            )
        if call is not None and self.final_join is not None and not verify_on():
            return FinalPending(
                self, call, core, prefix_sum, block_residual, m1b_in, dsa_in
            )
        # Pull may be active only for captured steps. Preserve the separate
        # handoff for a different interface and for core verification.
        if key is not None and (
            dsa_in is None
            or ("pull_metadata" in dsa_in) != (key.join == 2)
            or bool(key.inline_top) != (call is not None)
            or verify_on()
        ):
            key = None
        if call is not None:
            call.finish(dsa_in, inline=key is not None)
        # At a capture boundary a plain handoff cannot supply the snapshot.
        # Materialize the delta for the original add if the join is inactive.
        if key is None and self.next_snapshot:
            pending = None
        out = _k2(
            self.layer, self.runner, core, prefix_sum, block_residual,
            m1b_in=m1b_in, dsa=self.key, dsa_in=dsa_in,
            defer_final=pending is not None, join_key=key,
        )  # fmt: skip
        if pending is not None and key is not None:
            return pending._replace(entry=out)
        return pending if pending is not None else out

    def unserved(self, step, positions, prefix_sum, block_residual, prefix_delta):
        """A step the DSA path does not serve: vLLM's attention ops, then K2."""
        return MlaOpsLayer.launch(
            self, step, positions, prefix_sum, block_residual, prefix_delta
        )

    def launch_pre(
        self, prefix, blocks, delta, sd_q, gate, md, kv_cache, slots, call=None
    ):
        """D1a (``dsa_pre``): AttnRes, the projections, norms and the KV write,
        writing ``sd_q`` and ``gate`` as ``prologue`` does; then the indexer's
        scoring and top-k (vLLM's op) on its projections."""
        from vllm.forward_context import get_forward_context
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_pre
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import (
            HIDDEN,
        )

        layer, w, runner = self.layer, self.wrapper, self.runner
        a = w.mla_attn
        s = prefix.size(0)
        assert a.hisparse_cache is None and not a.use_pcp and not w.dcp_q_replicate
        iq = prefix.new_empty(s, dsa_pre.IQN)
        ik = prefix.new_empty(s, dsa_pre.IKD)
        iv = prefix.new_empty(s, dsa_pre.IVN)
        idx, prep = {}, None
        scored = None
        if self.idx:
            ind = w.indexer
            ik_cache = ind.k_cache.kv_cache
            islots = get_forward_context().attn_metadata[ind.k_cache.prefix]
            if self.score_ctas and delta is not None and s == 8:
                scored = _score_row(ind, islots, prefix.device)
            islots = islots.slot_mapping[:s]
            why = dsa_pre.idx_reasons(ik_cache, islots, ind.topk_indices_buffer, s)
            assert not why, why
            u8 = torch.uint8
            prep = (
                torch.empty(s, dsa_pre.IVN, dsa_pre.IKD // 2, dtype=u8,
                            device=prefix.device),
                torch.empty(s, 1, 4, 16, 4, dtype=u8, device=prefix.device),
                torch.empty(s, dsa_pre.IVN, dtype=torch.float32,
                            device=prefix.device),
            )  # fmt: skip
            idx = dict(
                ik_cache=ik_cache,
                islots=islots,
                topk=ind.topk_indices_buffer,
                iq_pay=prep[0],
                iq_sc=prep[1],
                iw_out=prep[2],
            )
        extra = runner.launch_args()
        terminal = self.terminal_join is not None and isinstance(delta, FinalPending)
        if isinstance(delta, (PendingExit, FinalPending)):
            if scored is None:
                delta = delta.materialize()
            else:
                extra.update(emit=delta.emit, scratch=delta.head.exit_scratch)
                delta = delta.out
        pw = pre_weights(w)
        if self.tiled_pre is not None:
            pw.update(self.tiled_pre)
        logger.info_once(
            "Kimi-K3 specialized decode: D1a opt %d (VLLM_KIMI_SD_DSA_PROLOGUE_OPT)",
            pre_opt(),
        )
        for r, n, slot in self.chunks:
            rs = slice(r, r + n)
            dsa_pre.dsa_pre(
                self._pre_key(delta is not None, n, score=scored is not None),
                prefix=prefix[rs],
                delta=None if delta is None else delta[rs],
                blocks=blocks[rs],
                ares_nw=layer.self_attention_res_norm.weight,
                ares_qk=layer.self_attention_res_proj.weight.view(HIDDEN),
                in_nw=layer.input_layernorm.weight,
                **pw,
                kv_cache=kv_cache,
                slots=slots[rs],
                gate_out=gate[rs],
                q_out=sd_q[rs],
                iq_out=iq[rs],
                ik_out=ik[rs],
                iv_out=iv[rs],
                layer=slot,
                **extra,
                **{k: v if k == "ik_cache" else v[rs] for k, v in idx.items()},
                **(scored[2] if scored is not None else {}),
            )
        if scored is not None:
            from vllm.models.kimi_k3.amd.dsa import _consume_shard_logits

            # Only defer the fresh score tensor returned by _score_row.
            # The split indexer may reuse its own workspace before K2.
            if call is not None and self.next_run is not None:
                joined = self.next_run.join_key
                call.defer = joined is not None and bool(joined.inline_top)
            elif call is not None and (self.final_join is not None or terminal):
                call.defer = True
            group, ends, score = scored
            _consume_shard_logits(
                group,
                score["score_logits"],
                ends,
                w.indexer.topk_indices_buffer[:8],
                w.indexer.max_model_len,
            )
            logger.info_once("K31_DSA_PRE_SCORE fused one TP8 row into D1a")
            if self.pair_iq:
                logger.info_once("K31_DSA_PAIR_IQ enabled paired WQ and page prefetch")
        elif not w.skip_topk:
            indexer_tail(w, iq, ik, iv, prep)
        a.impl.record_logical_topk_ready()
        a.prepare_kv_cache_update(md)

    def verify(self, positions, hidden, sd_q, core, kv_cache, md, slots) -> None:
        """Debug (``VLLM_KIMI_SD_DSA_VERIFY``, eager steps): reruns vLLM's ops on
        this layer's input, twice (the second run vLLM's own run-to-run floor),
        and logs how the launch's query, KV write, top-k and o_proj input
        differ."""
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import (
            dsa_attn,
        )

        w = self.wrapper
        impl = w.mla_attn.impl
        s = hidden.size(0)
        rows = dsa_attn.kv_rows(kv_cache, md.block_size)
        pitch = _flat(kv_cache.view(torch.uint8), md.block_size)[1]
        sl = slots[:s].long()
        at = sl // md.block_size * pitch + sl % md.block_size
        kv, topk = rows[at].clone(), impl.topk_indices_buffer[:s].clone()
        q = sd_q[:s].clone()

        def stock():
            out = w.forward(positions, hidden, skip_o_proj=True)
            q_ref = impl.q_concat_buffer[:s].reshape(q.shape).clone()
            return out, q_ref, rows[at].clone(), impl.topk_indices_buffer[:s].clone()

        def diff(x, y):
            x, y = x.float(), y.float()
            return f"rel_l2 {float((x - y).norm() / y.norm().clamp_min(1e-30)):.3e}"

        # vLLM's ops twice: the second run is their own run-to-run floor
        r1, r2 = stock(), stock()
        self.checks = getattr(self, "checks", 0) + 1
        if self.checks <= 4 or self.checks % 256 == 0:
            logger.info(
                "Kimi-K3 DSA verify layer %d step %d: launch vs vLLM: q %s %s, "
                "kv %s, top-k %s, core %s; vLLM vs vLLM: q %s %s, kv %s, "
                "top-k %s, core %s",
                self.layer.layer_idx,
                self.checks,
                torch.equal(q, r1[1]),
                diff(q, r1[1]),
                torch.equal(kv, r1[2]),
                torch.equal(topk, r1[3]),
                diff(core, r1[0]),
                torch.equal(r2[1], r1[1]),
                diff(r2[1], r1[1]),
                torch.equal(r2[2], r1[2]),
                torch.equal(r2[3], r1[3]),
                diff(r2[0], r1[0]),
            )


class WideDsaLayer(DsaM1Layer):
    """A DSA layer in a Kimi-K3.1 wide step (32 or 64 rows), between the wide
    KDA runs: ``DsaM1Layer``'s launches on the vLLM tensors a run's exit hands
    over (the full prefix_sum and prefix_delta, vLLM's block bank); the next
    run's entry reads K2's prefix_sum and MoE output. A step the DSA path does
    not serve runs vLLM's layer.

    `mode` (`wide_dsa_modes`): `k2` runs the routed experts in K2; `aiter` ends
    K2 with the MoE front (router top-16, latent down, shared experts) and runs
    the routed experts as vLLM's (AITER's MXFP4 MoE), then vLLM's latent-MoE
    tail, as the wide KDA launches do. `VLLM_KIMI_SD_WIDE_DSA_FRONT=0`: vLLM's
    prologue instead of dsa_front. At 64 rows (MI350X and MI355X) none of them
    beat vLLM's DSA layers: K2's routed experts cost more than AITER's MoE, and
    dsa_front and the front-only K2 about what the ops they replace do; at 32
    rows on MI355X `aiter` does."""

    def __init__(self, layer, runner: MonoRunner, width: int, mode: str = "k2"):
        assert mode in WIDE_DSA_MODES, mode
        super().__init__(layer, runner, width)
        self.experts = mode != "aiter"
        if not self.experts:
            from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe

            bufs = runner.moe_front.get(width)
            if bufs is None:
                dev = runner.epoch.device
                bufs = runner.moe_front[width] = (
                    torch.zeros(width, moe.LAT, dtype=torch.bfloat16, device=dev),
                    torch.zeros(width, moe.TOPK, dtype=torch.int32, device=dev),
                    torch.zeros(width, moe.TOPK, dtype=torch.float32, device=dev),
                )
            self.front_out = bufs
            logger.info_once(
                "Kimi-K3 specialized decode: the wide DSA layers' routed experts "
                "run as vLLM's at width %d (K2 up to the MoE front)",
                width,
            )

    def front_allowed(self) -> bool:
        import os

        # read in DsaM1Layer.__init__: =0 builds no DsaFront (no buffers grown)
        return os.environ.get("VLLM_KIMI_SD_WIDE_DSA_FRONT", "1") != "0"

    def pre_chunked(self) -> bool:
        return self.width <= wide_pre_rows()

    def builds(self) -> list:
        """The DSA K2 (the split launch before it) and the front or D1a after
        another layer (a pending delta)."""
        k2 = _k2_key(
            self.layer,
            self.runner,
            self.width,
            False,
            True,
            self.key,
            self.experts,
            uv_bf16=True,
        )
        out = [self.key, k2] if self.key is not None and self.key.standalone else [k2]
        if self.pre:
            out = [
                *(self._pre_key(True, n) for n in {n for _, n, _ in self.chunks}),
                *out,
            ]
        return [*([] if self.front is None else [self.front.key(True)]), *out]

    def post(self, core, prefix_sum, block_residual, m1b_in, dsa_in):
        if self.experts:
            return super().post(core, prefix_sum, block_residual, m1b_in, dsa_in)
        from vllm.distributed import tensor_model_parallel_all_reduce
        from vllm.models.kimi_k3.amd.specialized_decode.mono.stages.moe import UP_N

        layer, runner = self.layer, self.runner
        lat, ids, wts = self.front_out
        sh = _k2(
            layer,
            runner,
            core,
            prefix_sum,
            block_residual,
            m1b_in=m1b_in,
            dsa=self.key,
            dsa_in=dsa_in,
            front=self.front_out,
        )
        # vLLM's routed experts and latent-MoE tail (``wide.WideKda.exit``)
        m = layer.mlp
        ex = getattr(m.experts, "routed_experts", m.experts)
        w_up = m.routed_expert_up_proj.weight
        if not getattr(m.routed_output_transform, "row_sharded", False):
            w_up = w_up.narrow(0, runner.rank * UP_N, UP_N)
        latent = m.routed_expert_norm(
            tensor_model_parallel_all_reduce(ex.forward_modular(lat, wts, ids))
        )
        sh[:, runner.rank * UP_N : (runner.rank + 1) * UP_N].addmm_(latent, w_up.t())
        return tensor_model_parallel_all_reduce(sh)

    def unserved(self, step, positions, prefix_sum, block_residual, prefix_delta):
        # vLLM's layer on the reduced delta, returning the reduced MoE output (its
        # fused all-reduce + AttnRes deferral, akr_attnres, stays inside the layer)
        return self.layer(
            positions,
            prefix_sum,
            block_residual,
            prefix_delta,
            prev_partial=False,
            defer_out=False,
        )


def verify_on() -> bool:
    import vllm.envs as envs

    return envs.VLLM_KIMI_SD_DSA_VERIFY
