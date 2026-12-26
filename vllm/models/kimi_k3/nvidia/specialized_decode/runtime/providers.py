# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-layer attention providers (input projection, KDA/MLA core, o-projection) and
the helpers `SpecializedDecode.build_providers` uses."""

from typing import Any

import torch

from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
    trtllm_gen_query_heads,
)

from ..cutedsl.common.policy import W112, W112_ROWS
from ..cutedsl.dsa.attn_ds import TOPK
from ..cutedsl.dsa.index import DIM, HEADS
from ..cutedsl.dsa.prepared import QUERY_HEADS, PreparedDsa, dsa_on_flashinfer
from ..cutedsl.gemm.decode import DecodeProjection, _warp_operands
from ..cutedsl.kda.prepared import PreparedKda
from ..cutedsl.mla.balanced import BalancedMla
from ..cutedsl.mla.dcp import DcpBox, resolve_partials
from ..cutedsl.mla.prepared import PreparedMla
from ..cutedsl.mla.query import bf16_dsa_exchange
from ..cutedsl.oproj.prepared import PreparedOproj
from . import FI_CACHE_DTYPES

# Decode batches (tokens) prepared when the CUDA-graph capture sizes are unknown;
# otherwise the captured sizes up to PREPARED_MAX are (`runtime.decode`).
BATCHES = (*range(1, 9), 16, 32, 64)
PREPARED_MAX = BATCHES[-1]
# Rows the attention cores (MLA, DSA, their DCP mailboxes and scratch) can prepare:
# 128 requests x 6 DSpark verify tokens (q6: K5). Captured steps of more than
# PREPARED_MAX requests and up to this many rows run the wide step (specialized
# attention, stock o-projection, AttnRes and dense MLP); wider steps run the stock
# layers. The scratch, mailboxes and fused indexer buffers are sized from the widest
# captured step it covers (`attention_rows`) when the runtime is built, so captures
# that stay below 480 rows allocate as before. Past 480 rows (80 q6 requests) the
# stock layers cost a step cliff on B300 TP8 x DCP8 NVFP4 decode: serving steps at
# 85 / 95 running requests 76 / 87 ms vs 68 / 73 ms on the wide step's slope.
ATTENTION_MAX = 768  # at most moe.experts.WIDE_ROWS (1024)
# Rows up to which the specialized attention layer beats the stock one at every measured
# context (8K, 32K, 128K, AgentX; GB300, DSpark q5, fp8 KV, input projection through
# o_proj, us per layer), per (layer kind, DCP):
#   K3 MLA   TP8   R12 (60 rows) -5..-110; R16 (80) +12 at 8K, +7 at 32K
#            DCP8  R12 -18..-123; R16 +4 at 8K
#   K3.1 DSA TP8   with the per-row-count input projection (``DecodeProjection``:
#                  cuBLAS past 64 rows) every row count to the cores' maximum (stock /
#                  spec us; 8K, 32K, 128K, AgentX): R16 (80) 136.6 / 107.5, 194.8 /
#                  128.6, 262.6 / 194.2, 231.3 / 157.3; R32 (160) 176.7 / 160.0,
#                  290.4 / 200.9, 452.9 / 338.2, 370.0 / 248.7; R48 (240) 194.1 /
#                  187.3, -, 555.6 / 443.7, 488.8 / 344.9; R64 (320) 233.0 / 238.2
#                  (8K: +2%), 365.9 / 314.6, 658.1 / 539.5, 564.8 / 402.1 (1-GPU TP8
#                  rank, fp8 KV, L2 flushed). The #108 split-K projection (64-column
#                  tiles at every width) lost from R32 at 8K and capped TP8 at R16.
#            DCP8  R64 (320, the cores' maximum) still -60..-71
# The cap sits at the crossover (TP8 R64: the 8K loss is 2%, the AgentX gain 29%),
# never past what the cores prepare (ATTENTION_MAX).
SPECIALIZED_ROWS = {
    ("mla", False): 64,
    ("mla", True): 64,
    ("dsa", False): ATTENTION_MAX,
    ("dsa", True): ATTENTION_MAX,
}


# Wide steps (more rows than the whole specialized step serves, up to ATTENTION_MAX):
# the stock layer loop (AttnRes, o_proj + all-reduce, MoE / dense MLP stay stock: their
# specialized providers stop at PREPARED_MAX), with each attention layer's input
# projection and core specialized up to its kind's crossover (rows; 0: stock), per
# (layer kind, DCP). GB300, DSpark q5, fp8 KV (per layer, and per K3.1 step with
# dummy weights, ms per step):
#   K3.1 DSA  as SPECIALIZED_ROWS (projection + core + stock o_proj: TP8 and DCP8
#             to R64, DCP8 R64 -59..-70 us per layer); step DCP8 24K R16 / R32 / R48
#             31.04 -> 29.72 / 40.74 -> 39.35 / 50.17 -> 47.67, R64 57.64 -> 55.79;
#             TP8 24K R16 30.33 -> 29.55, 4K R16 / R32 29.71 -> 29.85 / 39.09 -> 38.71
#   K3 MLA    the cores lose from R16 at short contexts (SPECIALIZED_ROWS)
#   KDA       per verify kind (``recoverssm``: the deployment's KDA layers keep
#             RecoverSSM records). RecoverSSM verify: KdaSplit, then KdaWide from
#             384 (request, head) items (kda.prepared.WIDE_ITEMS), beats the stock
#             RecoverSSM verify at every batch (TP8 12 heads, FP32 state and conv,
#             q5, us per layer stock / spec: R16 39.1 / 16.1, R64 80.1 / 47.9,
#             R128 139.3 / 81.8; its commit 45.3 -> 35.4 at R64).
#             Plain verify (q state slots): KdaSplit past 16 requests is no clear
#             win over the stock KDA (step with it vs without, TP8 4K R16 -0.95 /
#             R32 +1.84, DCP8 24K R16 +0.08 / R32 +0.57 / R48 +1.77) -> stock.
KDA_WIDE_ROWS = {True: ATTENTION_MAX, False: 0}
WIDE_ROWS = {
    ("dsa", False): SPECIALIZED_ROWS["dsa", False],
    ("dsa", True): SPECIALIZED_ROWS["dsa", True],
    ("mla", False): 0,
    ("mla", True): 0,
}


def step_cap(dsa: bool, dcp: bool, tp: int = 0, present=None) -> int:
    """The most rows a specialized decode step takes: the crossover of every
    attention layer kind of the model (K3: MLA; K3.1: MLA and DSA), within what the
    step's providers serve (PREPARED_MAX). `policy.W112`: a TP8 model
    whose layers (`present`: their attention kinds) include no MLA-kind layer serves
    up to W112_ROWS."""
    kinds: tuple[str, ...] = ("mla", "dsa") if dsa else ("mla",)
    cap = PREPARED_MAX
    if W112 and tp == 8 and present is not None and "mla" not in present:
        kinds, cap = tuple(k for k in kinds if k in present), W112_ROWS
    return min((cap, *(SPECIALIZED_ROWS[kind, dcp] for kind in kinds)))


def wide_caps(dcp: bool, recoverssm: bool = False) -> dict[str, int]:
    """Per attention layer kind, the most rows of a wide step its specialized input
    projection and core take (0: the stock attention module), at most ATTENTION_MAX.
    `recoverssm`: the KDA layers verify with RecoverSSM records."""
    caps = {kind: WIDE_ROWS[kind, dcp] for kind in ("mla", "dsa")}
    caps["kda"] = KDA_WIDE_ROWS[recoverssm]
    assert all(0 <= rows <= ATTENTION_MAX for rows in caps.values()), caps
    return caps


def projection_policies(tp, rows, batches):
    """Split-K (M tile, N tile, split, stages) per execution rows' next tested bin
    (wider batches: 64-row N tiles)."""
    policies = {}
    for batch in batches:
        n = next((b for b in (8, 16, 32) if batch <= b), 64)
        if rows == 6288 and (tp == 8 or n > 8):
            tactic = (64, 64, 1, 6) if n == 64 else (128, n, 2, 5 if n == 32 else 6)
        else:  # TP16 KDA B64: a sixth stage, -0.7 us per layer in the KDA chain
            stages = {8: 8, 16: 10, 32: 8, 64: 6 if rows == 3216 else 5}[n]
            tactic = (64, n, 4 if n == 8 else 2, stages)
        policies[batch] = tactic
    return policies


def scratch(runtime, name, shape, dtype=torch.bfloat16):
    if name not in runtime.buffers:
        runtime.buffers[name] = torch.empty(shape, device=runtime.device, dtype=dtype)
    return runtime.buffers[name]


def pack_dsa_projection(attention):
    """One [q_a | kv_a | gate | wk | wv] weight for a K3.1 DSA layer; the stock
    projections become views of it."""
    packed = getattr(attention, "packed_projection", None)
    if packed is not None:
        return packed
    linears = (
        attention.fused_qkv_a_proj,
        attention.g_proj,
        attention.dsa_indexer.wkv_index,
    )
    packed = torch.cat([linear.weight.data for linear in linears])
    row = 0
    for linear in linears:
        rows = linear.weight.shape[0]
        linear.weight.data = packed[row : row + rows]
        row += rows
    attention.packed_projection = packed
    return packed


def attention_kind(attention):
    if hasattr(attention, "in_proj_qkvgfab"):
        return "kda"
    return "dsa" if hasattr(attention, "dsa_indexer") else "mla"


def _reserve_tp16_trtllm(runtime, core):
    # The backend can choose prims_ts and skip its trtllm-gen reservations
    # while the specialized decode still uses trtllm-gen for some widths.
    # First-use zero initialization must happen outside CUDA graph capture.
    if not (runtime.tp == runtime.dcp == 16 and runtime.q == 6):
        return
    fi = core.fi
    if runtime.hybrid is not None or fi is None or not fi.impl.use_prims_ts:
        return
    rows = [n for n, kernel in fi.kernels.items() if kernel == "trtllm"]
    if not rows:
        return
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
        _get_workspace_buffer,
        _required_workspace_bytes,
        _reserve_kv_counters,
    )

    n = max(rows)
    _get_workspace_buffer(
        fi.device, _required_workspace_bytes(runtime.dcp, core.heads, n)
    )
    _reserve_kv_counters(fi.device, n, fi.heads)


class Attention:
    """Input projection -> KDA/MLA/DSA core -> o-projection with its fused AttnRes."""

    def __init__(self, decoder, runtime, prefetch, mailbox, small_batch, twoshot=None):
        attention, tp = decoder.self_attn, runtime.tp
        self.kind = kind = attention_kind(attention)
        if kind == "dsa":
            weight = pack_dsa_projection(attention)
        else:
            name = "in_proj_qkvgfab" if kind == "kda" else "fused_qkv_a_g_proj"
            weight = getattr(attention, name).weight
        pitch = weight.shape[0]
        # The rows of wide steps this layer's projection and core take (verify rows).
        self.wide = tuple(runtime.wide_batches(kind))
        batches = (*runtime.batches, *self.wide)
        policies = projection_policies(tp, pitch, batches)
        self.projection = DecodeProjection(weight, batches, policies)
        self.verify_projection = {}
        self.verify_warp = None
        self.verify_kda = {}
        self.verify_kda30 = None
        self.standalone_gb300 = (
            tp == runtime.dcp == 8
            and torch.cuda.get_device_capability(weight.device) == (10, 3)
        )
        self.core: Any  # PreparedKda, PreparedMla or PreparedDsa
        if kind == "dsa":
            pitches = {b: pitch for b in batches}
            rows = dsa_scratch(runtime, max(batches))
            policy = dict(queries=runtime.queries)
            if self.standalone_gb300:
                policy["standalone_tp8"] = True
            policy.update(kernels=runtime.fi_kernels or None)
            policy.update(prims_ts_rows=runtime.prims_ts_rows or None)
            if runtime.dcp > 1:
                heads = attention.num_local_heads
                policy.update(
                    dcp=dcp_box(
                        runtime,
                        heads,
                        dsa=True,
                        flashinfer=dsa_on_flashinfer(attention),
                        kv_cache_dtype=attention.mla_attn.mla_attn.kv_cache_dtype,
                    ),
                    parity=runtime.dsa_layers % 2,
                )
            runtime.dsa_layers += 1
            self.core = PreparedDsa(attention, pitches, rows, **policy)
            _reserve_tp16_trtllm(runtime, self.core)
        elif kind == "kda":
            mode = lambda b: (1 if b == 1 else 2 if b <= 8 else 0) if tp == 8 else 0
            # Plain decode steps (q = 1) take the full step up to PREPARED_MAX rows.
            policies = {
                b: (pitch, mode(b)) for b in runtime.batches if b <= PREPARED_MAX
            }
            q = runtime.q  # verify steps: B requests x q tokens (wide steps: verify)
            verify = [b // q for b in batches if q > 1 and b % q == 0]
            policies.update({(b, q): (pitch, int(tp == 8)) for b in verify})
            self.core = PreparedKda(attention, policies, is_conv_state_dim_first())
            self.core.standalone_gb300 = (
                self.standalone_gb300
                and torch.cuda.get_device_properties(
                    weight.device
                ).multi_processor_count
                == 152
            )
        else:
            heads = attention.num_local_heads
            rows = (max(batches), heads, 576)
            query = scratch(runtime, "mla.query", rows, torch.uint8)
            policy = dict(max_context=runtime.max_context)
            policy.update(queries=runtime.queries)
            if runtime.dcp > 1:
                policy.update(
                    dcp=dcp_box(runtime, heads), parity=runtime.mla_layers % 2
                )
            # The step's first MLA layer plans the balanced core for every MLA layer.
            balanced = mla_balanced(runtime, heads)
            policy.update(balanced=balanced, plans=runtime.mla_layers == 0)
            runtime.mla_layers += 1
            pitches = {b: pitch for b in batches}
            self.core = PreparedMla(attention, pitches, query, **policy)
        parity = decoder.layer_idx % 2
        front: tuple | None = None
        if decoder.is_moe_layer:
            front = small_batch.front_views[parity], small_batch.hint_views[parity]
            front += (small_batch.batches,)
        self.output = PreparedOproj(
            decoder,
            mailbox,
            runtime.batches,
            kind != "kda",
            front,
            twoshot,
            standalone=tp == runtime.dcp == 8,
        )
        cap = max(batches)
        projected = scratch(runtime, kind + ".projected", (cap, pitch))
        # Shared by every layer kind: the widest kind's rows.
        rows = runtime.attention_rows
        local = scratch(runtime, "attention.local", (rows, 12288 // tp))
        self.prefetch, self.layer = prefetch, decoder
        self.storage = {b: (projected[:b], local[:b]) for b in range(1, cap + 1)}

    def prepare_layout(self, caches):
        if self.kind == "kda":
            self.core.prepare_caches(caches)
        else:
            self.core.prepare_cache(caches[0])

    def run_dsa(self, projected, local, caches, metadata, slot_mapping, q):
        from vllm.forward_context import get_forward_context
        from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata

        attention = self.layer.self_attn
        slots = slot_mapping[attention.mla_attn.mla_attn.layer_name]
        # The packed indexer splits into kernel pages; its metadata builder
        # derives the write slots from their block table.
        indexer = get_forward_context().attn_metadata[
            attention.dsa_indexer.k_cache.prefix
        ]
        assert isinstance(indexer, DeepseekV32IndexerMetadata)
        index_slots = indexer.slot_mapping
        self.core.run(
            projected,
            local,
            cache=caches[0],
            slots=slots,
            index_slots=index_slots,
            metadata=metadata,
            q=q,
        )
        self.prefetch.fork("attention_moe", self.layer.layer_idx, projected.shape[0])

    def prepare_verify_projection(self, rows):
        """Specialize input projections for selected six-token verification widths."""
        from ..cutedsl.gemm.projection import PreparedProjection

        weight = self.projection.weight
        if (
            30 in rows
            and self.kind == "kda"
            and self.core.standalone_gb300
            and weight.shape == (6288, 7168)
            and weight.dtype == torch.bfloat16
            and weight.stride() == (7168, 1)
            and weight.data_ptr() % 32 == 0
            and self.projection.engine(30) == "split_k"
            and self.projection.split is not None
            and self.projection.split.policies.get(30) == (128, 32, 2, 5)
            and 30 not in self.projection.split.vendor
        ):
            # Keep the B5 prefetch schedule independent of B3/B4.
            self.verify_kda30 = PreparedProjection(
                weight, {30: (64, 32, 1, 9)}
            ).prepare(prime_stages=True, serial_kda=True)
            assert 30 not in self.verify_kda30.vendor
            assert 64 in self.verify_kda30.maps and 128 in self.projection.split.maps
        # Both widths can reuse the stock 64-row weight map. At 42 rows,
        # preload the first seven stages while waiting for activations.
        for size, policy, prime in (
            (36, (64, 40, 1, 8), False),
            (42, (64, 64, 1, 7), True),
        ):
            if (
                size in rows
                and self.kind == "kda"
                and self.core.standalone_gb300
                and weight.shape == (6288, 7168)
                and weight.dtype == torch.bfloat16
                and weight.stride() == (7168, 1)
                and weight.data_ptr() % 32 == 0
                and self.projection.engine(size) == "split_k"
                and self.projection.split is not None
                and self.projection.split.policies.get(size) == (64, 64, 1, 6)
                and size not in self.projection.split.vendor
                and self.projection.split.output_dtype == torch.bfloat16
            ):
                stock = self.projection.split
                alt = PreparedProjection(weight, {size: policy})
                alt.maps[64] = stock.maps[64]
                alt.prepare(prime_stages=prime)
                assert size not in alt.vendor and alt.maps[64] is stock.maps[64]
                assert alt.kernels[size] is not stock.kernels[size]
                self.verify_kda[size] = alt
        if (
            12 in rows
            and self.kind == "kda"
            and weight.shape == (6288, 7168)
            and self.projection.engine(12) == "warp"
        ):
            from ..cutedsl.gemm.warp_splitk import PreparedWarpSplitK, WarpSplitKTactic

            # Twelve active rows let three CTAs fit with five stages per SM.
            tactic12 = WarpSplitKTactic(16, 16, 256, 5, 2, compact12=True)
            self.verify_warp = PreparedWarpSplitK(weight, {12: tactic12})
        tactic = {6288: (128, 24, 2, 5), 3808: (64, 24, 2, 8)}.get(weight.shape[0])
        if tactic:
            policies = {
                b: tactic
                for b in rows
                if b in (18, 24) and self.projection.engine(b) == "split_k"
            }
            if policies:
                serial_kda = (
                    self.kind == "kda"
                    and self.core.standalone_gb300
                    and weight.shape == (6288, 7168)
                    and weight.dtype == torch.bfloat16
                    and weight.stride() == (7168, 1)
                    and weight.data_ptr() % 32 == 0
                )
                prepared = PreparedProjection(weight, policies).prepare(
                    prime_stages=True, serial_kda=serial_kda
                )
                self.verify_projection = dict.fromkeys(policies, prepared)
                key = ("attention_moe", self.layer.layer_idx, 6)
                if (
                    self.kind == "kda"
                    and self.core.standalone_gb300
                    and self.layer.self_attn.o_proj.weight.shape == (7168, 1536)
                    and key in self.prefetch.tables
                ):
                    self.output.prepare_prefetched_kda(policies)

    def run_core(self, projected, local, caches, metadata, slot_mapping, q):
        """The KDA / MLA / DSA core of the projected rows into `local`."""
        b = projected.shape[0]
        if self.kind == "dsa":
            self.run_dsa(projected, local, caches, metadata, slot_mapping, q)
        elif self.kind == "kda":
            # Reuse the prepared KDA prefetch ranges for these verify graphs.
            prefetch_b = 6 if q == 6 and b in self.verify_projection else b
            self.prefetch.fork("attention_moe", self.layer.layer_idx, prefetch_b)
            if q > 1:  # uniform q-token verify rows
                slots = metadata.spec_state_indices_tensor
                accepted = metadata.num_accepted_tokens
                self.core.run(
                    projected,
                    local,
                    caches=caches,
                    slots=slots,
                    accepted=accepted,
                    q=q,
                    deferred=getattr(metadata, "recoverssm_deferred", None),
                )
            else:
                slots = metadata.non_spec_state_indices_tensor
                self.core.run(projected, local, caches=caches, slots=slots)
        else:
            decode = metadata.decode
            tables, lengths = decode.block_table, decode.seq_lens
            # Request metadata shorter than b: the core runs the prepared batch b
            # with the missing rows as empty requests.
            rows = min(b, q * min(lengths.numel(), tables.shape[0]))
            if rows < b:
                local[rows:].zero_()
            slots = slot_mapping[self.layer.self_attn.layer_name]
            mla = dict(cache=caches[0], block_table=tables, lengths=lengths)
            # DCP: lengths are the local shard's, totals the full sequences'.
            mla.update(totals=decode.dcp_tot_seq_lens)
            self.core.run(projected, local, slots=slots, q=q, **mla)
            self.prefetch.fork("attention_moe", self.layer.layer_idx, b)

    def run(self, x, out, prefix, blocks, caches, metadata, slot_mapping, q=1):
        b = x.shape[0]
        projected, local = self.storage[b]
        projection = self.projection
        if q == 6 and b in self.verify_projection:
            projection = self.verify_projection[b]
        elif q == 6 and b == 30 and self.verify_kda30 is not None:
            projection = self.verify_kda30
        elif q == 6 and b in self.verify_kda:
            projection = self.verify_kda[b]
        elif (
            q == 6
            and b == 12
            and self.verify_warp is not None
            and _warp_operands(x, projected)
        ):
            projection = self.verify_warp
        projected = projection.run(x, projected)
        self.run_core(projected, local, caches, metadata, slot_mapping, q)
        # At k5 B1, KDA already fetched the packed down weights during
        # attention. DSA can start fetching them before the output projection.
        early = self.standalone_gb300 and b == q == 6 and self.kind in ("kda", "dsa")
        if early and self.kind == "dsa":
            self.prefetch.fork("oproj_down", self.layer.layer_idx, b)
        self.output.run(local, prefix, blocks, out, verify6=q == 6)
        if not early:
            self.prefetch.fork("oproj_down", self.layer.layer_idx, b)
        return out

    def run_wide(self, x, caches, metadata, slot_mapping, q):
        """A wide step's attention (`x`: the normalized rows of a batch in
        `self.wide`): the specialized input projection and core, then the stock
        o_proj with its TP all-reduce, as the stock module ends. Returns its output."""
        projected, local = self.storage[x.shape[0]]
        projected = self.projection.run(x, projected)
        self.run_core(projected, local, caches, metadata, slot_mapping, q)
        attention = self.layer.self_attn
        fused = getattr(attention, "gemm_rs_ar", None)
        if fused is not None and fused.should_run(local):
            return fused.apply(local, attention.o_proj)
        return attention.o_proj(local)[0]


def dsa_scratch(runtime, cap, attention=None):
    """The DSA layers' shared rows (`cap`: one per prepared batch row): the BF16
    query (heads past the local ones stay zero), the normalized q_c, the indexer
    projection, FP8 query and head weights, and FlashInfer's flat top-k rows,
    their counts, latent (up to 128 heads) and LSE. The head weights are FP32 when
    `attention` is given and its indexer serves FP32 logits (`logits_dtype`, from
    indexer_logits_dtype), as stock's FP32 MQA logits take them; else BF16. The
    prepared indexer then computes the logits in that dtype (PreparedDsa)."""
    indexer = getattr(attention, "dsa_indexer", None)
    w_dtype = torch.bfloat16
    if getattr(indexer, "logits_dtype", torch.bfloat16) == torch.float32:
        w_dtype = torch.float32
    if "dsa.query" not in runtime.buffers:
        shape = (cap, QUERY_HEADS, 576)
        runtime.buffers["dsa.query"] = torch.zeros(
            shape, device=runtime.device, dtype=torch.bfloat16
        )
    return (
        runtime.buffers["dsa.query"],
        scratch(runtime, "dsa.qc", (cap, 1536)),
        scratch(runtime, "dsa.iq", (cap, HEADS * DIM)),
        scratch(runtime, "dsa.q_fp8", (cap, HEADS, DIM), torch.uint8),
        scratch(runtime, "dsa.weights", (cap, HEADS), w_dtype),
        (
            scratch(runtime, "dsa.fi_slots", (cap, TOPK), torch.int32),
            scratch(runtime, "dsa.fi_valid", (cap,), torch.int32),
            scratch(runtime, "dsa.fi_latent", (cap * 128 * 512,)),
            scratch(runtime, "dsa.fi_lse", (cap * 128,), torch.float32),
        ),
    )


def mla_balanced(runtime, heads):
    """The model's balanced MLA cores (one plan per step, shared by the MLA
    layers)."""
    if "mla.balanced" not in runtime.buffers:
        dcp = runtime.dcp > 1
        decode_heads = heads * (runtime.dcp if dcp else 1)
        runtime.buffers["mla.balanced"] = BalancedMla(decode_heads, runtime.device, dcp)
    return runtime.buffers["mla.balanced"]


def dcp_box(
    runtime,
    heads,
    dsa=False,
    flashinfer=False,
    partials="default",
    *,
    kv_cache_dtype=None,
):
    """The model's DCP mailboxes (one set for every MLA layer, one for every DSA
    layer: a padded query buffer, BF16 for FlashMLA and FP8 for FlashInfer,
    with a separate BF16 wire on eligible per-tensor FP8 KV paths),
    one slot per prepared batch row (at least 64). The partial rows DcpValue
    exchanges: `partials` ("default": the layer kind's, see
    mla.dcp.PARTIALS_DEFAULT)."""
    if dsa and flashinfer and kv_cache_dtype not in FI_CACHE_DTYPES:
        raise ValueError("FlashInfer DSA needs the layer's explicit KV cache dtype")
    use_wire = dsa and bf16_dsa_exchange(
        heads, runtime.dcp, flashinfer, nvfp4_kv=kv_cache_dtype == "nvfp4_ds_mla"
    )
    name = "dsa_dcp_box" if dsa else "dcp_box"
    box = getattr(runtime, name)
    if box is not None and (box.q_wire is not None) != use_wire:
        raise ValueError("Cannot reuse a DSA query wire across incompatible KV caches")
    if box is None:
        from vllm.distributed import get_dcp_group

        group = get_dcp_group()
        assert group.world_size == runtime.dcp == runtime.tp
        from vllm.config import get_current_vllm_config

        args = group.device_group, runtime.device, group.world_size, group.rank_in_group
        parallel = get_current_vllm_config().parallel_config
        interleave = parallel.cp_kv_cache_interleave_size
        q_heads = None
        if dsa and flashinfer:
            q_heads = trtllm_gen_query_heads(group.world_size * heads)
        elif dsa:
            q_heads = 64 if group.world_size * heads <= 64 else 128
        # The wide rows of this box's own layer kind (the MLA box past 64 rows only
        # if WIDE_ROWS ever widens MLA).
        kind = "dsa" if dsa else "mla"
        wide = runtime.wide_batches(kind)
        cap = max((PREPARED_MAX, *runtime.batches, *wide))
        if cap > ATTENTION_MAX:
            raise ValueError(f"DCP mailboxes of {cap} rows: at most {ATTENTION_MAX}")
        box = DcpBox(
            *args,
            heads,
            cap=cap,
            interleave=interleave,
            q_heads=q_heads,
            q_bf16=dsa and not flashinfer,
            q_wire_bf16=use_wire,
            partials=resolve_partials(partials, kind),
        )
        setattr(runtime, name, box)
    return getattr(runtime, name)


def pack_front(moe, rank, tp):
    """[this rank's router rows (padded to 16); this rank's latent down shard]."""
    router, down = moe.gate.weight, moe.routed_expert_down_proj.weight
    rows, shard = 896 // tp, 3584 // tp
    router = router[rank * rows : (rank + 1) * rows]
    down = down[rank * shard : (rank + 1) * shard]
    return torch.cat((router, router.new_zeros((-rows % 16, 7168)), down)).detach()
