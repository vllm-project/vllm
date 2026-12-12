# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The specialized decode executor over the stock Kimi K3 backbone: one routing
decision per step, then every layer's prepared providers in one loop."""

from functools import partial
from typing import Any, NamedTuple

import torch

from vllm.config import CUDAGraphMode, get_current_vllm_config
from vllm.distributed import get_tp_group
from vllm.distributed import tensor_model_parallel_all_reduce as all_reduce
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up

from ...ops import attn_res
from ..cutedsl.attn_res.prepared import (
    PreparedAttnRes,
    statistics_blocks,
    statistics_rows,
)
from ..cutedsl.attn_res.prepared import choose as attn_res_choose
from ..cutedsl.attn_res.sharded import ShardBox
from ..cutedsl.common.embedding import PreparedEmbedding
from ..cutedsl.common.host import dynamic_view, to_cute
from ..cutedsl.common.host import stream as current_stream
from ..cutedsl.common.policy import batch_table
from ..cutedsl.common.twoshot import TwoShot
from ..cutedsl.dsa.wide import choose as dsa_choose
from ..cutedsl.kda.head import KdaSide
from ..cutedsl.kda.prepared import PreparedKda
from ..cutedsl.kda.prepared import choose as kda_choose
from ..cutedsl.mla.prepared import choose as mla_choose
from ..cutedsl.moe import rubin_experts
from ..cutedsl.moe.dense import PreparedDenseMLP
from ..cutedsl.moe.experts_runtime import (
    PersistentExperts,
    dense_w2,
    dense_w2_wanted,
    place,
    route_mailbox,
)
from ..cutedsl.moe.front import SharedFront, ws_xpoll_batches
from ..cutedsl.moe.front_rows import FrontRows
from ..cutedsl.moe.prepared import (
    WIDE_FRONT,
    MoEScratch,
    PreparedMoE,
    deferred_rows,
    stock_partials_ok,
    wide_experts_batch,
)
from ..cutedsl.moe.prepared import choose as moe_choose
from ..cutedsl.moe.small_batch import chain as small_batch_chain
from ..cutedsl.moe.tail_rows import PreparedTailRows
from ..cutedsl.moe.tail_runtime import (
    MoeTailBox,
    PreparedTail,
    PreparedWaveRows,
    WaveRowsBox,
    wave_rows,
)
from ..cutedsl.moe.wide import WideMoE, WideScratch, wide_batches
from ..cutedsl.oproj.prepared import OprojMailbox, PreparedOproj
from ..cutedsl.oproj.prepared import choose as oproj_choose
from ..recoverssm.state import install_layers as install_recoverssm_layers
from ..recoverssm.state import install_model_state as install_recoverssm_model_state
from ..shapes import (
    DECLARED_STOCK,
    Choice,
    Context,
    Coverage,
    Path,
    Shape,
    StockSteps,
    full_capture,
    refuse,
    rows_policy,
)
from .logits_gather import install_logits_gather
from .prefetch import BEFORE_HEAD, BEFORE_TMEM_MLA, PrefetchController
from .providers import (
    ATTENTION_MAX,
    BATCHES,
    GENERIC_ROWS,
    PREPARED_MAX,
    WIDE_ROWS,
    Attention,
    attention_kind,
    check_bf16_projections,
    fill_padded,
    inproj_note,
    mxfp4_experts,
    pack_dsa_projection,
    pack_front,
    step_cap,
    wide_caps,
)
from .seams import StockAttnRes

logger = init_logger(__name__)

# Rubin (compute capability 10.7) batches per TP whose step head replaces the framework
# embedding all-reduce + a non-PDL AttnRes launch with a one-shot Lamport mailbox
# polled by the first AttnRes: the embedding gather publishes each row from its owner
# rank into a one-slot mailbox (exact: the other ranks' rows are zeros). 65-256 rows
# measured too (16 ranks, 93 layers, 32k, us/step: B9 -11, B17 -19, B24 -14, B28 -37,
# B32 -5): the wide-row step's rows (`wide_gate`) take it too, the head box sized to
# the largest ring batch (upstream's `run_wide` steps keep the stock embedding). TP8
# (DFn on Rubin): 1-256 rows (the gather is shard-agnostic: one owner rank per token
# row, the others publish nothing).
RING_HEAD = {8: "1-256:1", 16: "1-:1"}
# Rubin TP16 batches whose dense MLP's down projection publishes its BF16 partials into
# TP slots that the next AttnRes sums in FP32 in rank order and rounds once, instead of
# the FlashInfer two-shot all-reduce (bitwise). 9-64 rows: not a table edit, the ring
# split-K GEMM's tiles hold one fragment per epilogue thread only at 1-8 rows
# (`RingSplitKGemm` asserts).
RING_DENSE = {16: "1-8:1"}


def ring_batches(table, tp, device, batches) -> frozenset[int]:
    """`table`'s batches among `batches` at this TP, on Rubin (cc 10.7) only."""
    if torch.cuda.get_device_capability(device) != (10, 7):
        return frozenset()
    on = batch_table(table.get(tp, ""))
    return frozenset(b for b in batches if on.get(b))


# Rubin verify graphs above the tuned rows (token rows by q, "*": any) that run the
# wide-row step (`wide_gate`: the specialized step's loop with the generic kernels and
# stock seams, `Attention.run_rows`); others run the stock forward. A point leaves
# this table when its in-graph step measures slower than the stock forward.
# Open-ended (every captured FULL graph from 65 rows on, q4 and q8): each family
# decides per shape between its generic kernel and its stock seam (the wide MoE
# experts run in launches of at most `experts_wide.WIDE_MAX` rows, DSA DcpValue and
# the MLA spread merge stride their row tiles over one wave), so no captured row runs
# the whole-step stock forward. 65-768 was measured (max-num-seqs 192: k3 q4 B17-B192);
# TODO(tune): the 16-rank in-graph step vs the stock forward at q4 M1024 / M1536 /
# M2048 and q8 M1024 / M2048 (a point that loses leaves this table).
WIDE_STEP_ROWS = {"*": "65-:1"}


def wide_gate(q, *, rubin, seams, dsa, tp, dcp):
    """Why the captured verify rows above the tuned providers do not run the wide-row
    step (None: those in `WIDE_STEP_ROWS` run it; otherwise upstream's `run_wide`
    and the stock forward serve them, as off Rubin). The wide-row step needs Rubin
    (compute capability 10.7), q > 1 and every rank's full rows (no sequence
    parallelism: the o-projection seam), and with K3.1 DSA layers (seam S2-DSA) DCP
    over every TP rank (TP16 = DCP16, TP8 = DCP8: WideDsa's widened DcpBox at every
    wide row, the o-projection fused where `oproj.prepared.WIDE_TWOSHOT` admits the
    TP, else seam S3). Other DSA layouts (DCP below TP) were never run there."""
    if not (rubin and q > 1):
        return f"no prepared providers above {PREPARED_MAX} rows"
    if not seams:
        return "sequence parallelism"
    if dsa and (tp not in (8, 16) or dcp != tp):
        return "DSA wide steps need TP = DCP (TP8 or TP16)"
    return None


def wide_step_rows(captured, q) -> tuple[int, ...]:
    """The captured verify rows above the tuned providers that `WIDE_STEP_ROWS`
    lists."""
    rows = sorted(m for m in set(captured) if m > PREPARED_MAX and m % q == 0)
    shapes = (Shape(m, q) for m in rows)
    return tuple(s.rows for s in shapes if rows_policy(WIDE_STEP_ROWS, s, 0))


# The attention layer kinds of the wide-step caps.
WIDE = sorted({*(kind for kind, _ in WIDE_ROWS), "kda"})
# Families a wide step (TP8 / TP16 `run_wide`, DEP, hybrid) keeps as the stock
# module by design (`Path.DECLARED` in the coverage plan): the embedding, the
# AttnRes sites, the o_proj + all-reduce, the dense MLP, and the hybrid step's
# SP MoE. Strict coverage admits these; any other stock family is refused.
WIDE_DECLARED = DECLARED_STOCK | {"oproj"}


class Step(NamedTuple):
    q: int  # tokens per request
    metadata: list  # per layer
    slot_mapping: Any
    # A wide step: more rows than the specialized step serves (``run_wide``).
    wide: bool = False
    positions: Any = None


def attention_layer(module):
    """The registered attention layer of a decoder's attention: a K3.1 DSA layer's
    inner sparse MLA layer, else the module itself."""
    return module.mla_attn.mla_attn if hasattr(module, "dsa_indexer") else module


def layer_name(module):
    module = attention_layer(module)
    return getattr(module, "prefix", getattr(module, "layer_name", None))


def decode_metadata(attention, context, q, b):
    """One layer's metadata if this step is a pure decode (q = 1) or a uniform
    verify step of b tokens, else None."""
    md = context.attn_metadata
    md = md.get(layer_name(attention)) if isinstance(md, dict) else None
    if md is None:
        return None
    if q > 1:
        return md if is_uniform_verify(md, q, b) else None
    if md.num_prefills or getattr(md, "num_spec_decodes", 0):
        return None
    return md


def is_uniform_verify(md, q, b):
    """Whether every request of the b // q graph rows verifies q tokens (FULL graphs
    pad whole requests: KDA stages NULL state rows, MLA zero-length decodes)."""
    if md.num_prefills:
        return False
    if not hasattr(md, "num_spec_decodes"):
        return md.num_decode_tokens == md.num_decodes * q == b
    rows, tokens = md.spec_state_indices_tensor, md.num_spec_decode_tokens
    full = rows is not None and rows.shape[0] * q == b
    return full and not md.num_decodes and tokens == md.num_spec_decodes * q


def sp_stock_cause() -> str:
    """Why an SP serving step runs the stock forward (`SpStep.plan` plans FULL
    decode captures only)."""
    if not is_forward_context_available():
        return "no forward context"
    context = get_forward_context()
    if context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
        return "PIECEWISE graph (non-uniform verify shape)"
    rows = context.attn_metadata
    rows = list(rows.values()) if isinstance(rows, dict) else []
    if any(getattr(md, "num_prefills", 0) for md in rows):
        return "prompt rows (mixed prefill + decode)"
    return "eager step (outside a FULL graph capture)"


def caches_of(attention):
    cache = getattr(attention_layer(attention), "kv_cache", ())
    return [cache] if isinstance(cache, torch.Tensor) else list(cache)


class SpecializedDecode:
    """Built once the weights are loaded; owns every prepared provider, the
    mailboxes and the decode buffers. Reads the backbone, never modifies it (but
    for the deferred RecoverSSM's per-instance KDA verify, `recoverssm.state`)."""

    attention: dict[int, Any]
    feed_forward: dict[int, Any]
    wide_moe: dict[int, Any]
    # (hidden [R, 7168], aux [R, len(aux_layers) * 7168]) from `bind_output_sinks`.
    output_sinks: tuple[torch.Tensor, torch.Tensor] | None = None
    # The SP step (`sp_attention.SpStep`) under sequence parallelism
    # (`DecodeConfig.sequence_parallel`); None elsewhere.
    sp: Any = None
    # The wide-row step (`init_wide_rows`): its captured rows (a part of `batches`),
    # why it is off (None: on), the deployment facts the families' `choose` read,
    # its row-sharded / stock-op AttnRes rows and their ShardBox, the MoE rows the
    # specialized providers serve (the others: seam S4), and whether a K3.1 DSA
    # deployment off the target topology still refuses its whole-family seams.
    wide_rows: tuple[int, ...] = ()
    wide_off: str | None = None
    context: Any = None
    sharded: frozenset[int] = frozenset()
    stock_attn_res: frozenset[int] = frozenset()
    shard_box: Any = None
    moe_batches: tuple[int, ...] = ()
    strict_wide = False

    @property
    def tuned(self) -> tuple[int, ...]:
        """The batches of the tuned providers (up to PREPARED_MAX rows): `batches`
        without the wide-row step's rows."""
        return tuple(b for b in self.batches if b <= PREPARED_MAX)

    @property
    def capacity(self) -> int:
        """Rows of every decode buffer: the largest prepared batch (at least
        PREPARED_MAX)."""
        return max(PREPARED_MAX, *self.batches)

    def __init__(self, backbone, config):
        # The deferred RecoverSSM's KDA layers, before any provider reads them.
        install_recoverssm_layers(
            backbone.layers[backbone.start_layer : backbone.end_layer]
        )
        self.backbone, self.buffers = backbone, {}
        self.kv_prepared = False  # prepare_kv for the bound KV cache
        self.cache_config = get_current_vllm_config().cache_config
        q = config.q
        # Verify steps decode q tokens per request at M = requests * q tokens; FULL
        # verify graphs round each capture size up to whole requests.
        rounded = {round_up(s, q) for s in config.capture_sizes}
        # The coverage plan (`plan_coverage`): the runner's FULL decode graph rows
        # (every rounded capture size when unknown), planned once the real KV cache
        # is bound; strict coverage refuses any captured row that would run stock.
        self.captured = tuple(config.captured) or tuple(
            sorted(m for m in rounded if m % q == 0)
        )
        self.strict = config.strict_coverage
        self.coverage: Coverage | None = None
        verify = {m for m in rounded if m <= PREPARED_MAX}
        # Steps up to the model's specialized-vs-stock crossover (wider: stock).
        cap = step_cap(config.dsa, config.dcp > 1)
        cap = min(cap, PREPARED_MAX)
        # The decode loop runs only while a CUDA graph is captured (`plan`), so only
        # the captured sizes are prepared; BATCHES when none are known.
        batches = {b for b in verify if b <= cap} or {b for b in BATCHES if b <= cap}
        self.batches, self.q = tuple(sorted(batches)), q
        # Wide verify steps (cap < rows <= ATTENTION_MAX): the stock layer loop with
        # each attention layer kind's projection and core specialized up to its own
        # crossover (providers.WIDE_ROWS); kinds and rows past it run stock.
        decoders = backbone.layers[backbone.start_layer : backbone.end_layer]
        recoverssm = any(
            getattr(d.self_attn, "recoverssm_records", None) is not None
            for d in decoders
        )
        capability = tuple(torch.cuda.get_device_capability())
        self.wide_cap = wide_caps(config.dcp > 1, recoverssm, capability)
        kinds = ("kda", "mla", "dsa") if config.dsa else ("kda", "mla")
        widest = max(self.wide_cap[kind] for kind in kinds)
        wide = {m for m in rounded if q > 1 and cap < m <= min(widest, ATTENTION_MAX)}
        self.wide = tuple(sorted(wide))
        self.attention_rows = max((*self.batches, *self.wide))
        logger.info_once(
            "Specialized decode steps: batches %s, wide %s (ATTENTION_MAX %d)",
            self.batches,
            self.wide,
            ATTENTION_MAX,
        )
        self.queries = (1, q) if q > 1 else (1,)
        # The longest sequence the deployment serves bounds the MLA split count.
        self.max_context, self.fi_kernels = config.max_context, config.fi_kernels
        self.prims_ts_rows = config.prims_ts_rows
        # Decode context parallel over the TP ranks: MLA KV is sequence-sharded.
        self.dcp, self.dcp_box, self.mla_layers = config.dcp, None, 0
        self.dsa_dcp_box, self.dsa_layers = None, 0
        group = get_tp_group()
        self.tp, self.rank = group.world_size, group.rank_in_group
        self.group = group.device_group
        self.device = torch.device(current_platform.current_device())
        # Serving steps without a specialized plan (mixed prefill + decode, partial
        # drafts, eager steps), counted per cause (`plan`).
        self.stock_steps = StockSteps("decode", self.rank)

        layers = backbone.layers[backbone.start_layer : backbone.end_layer]
        self.layers = layers = tuple(layers)
        # DEP (TP1 attention per DP rank, EP MoE): the stock layer loop with the
        # TP1-specialized attention layers (runtime.dep), every step a wide one.
        self.dep = self.tp == 1
        self.hybrid = None
        # SP (TP4 = DCP4 over EP MegaMoE: runtime.
        # sp_attention): the residual stays row-sharded; replaces the hybrid step.
        if config.sequence_parallel:
            self.init_sequence_parallel(config)
            return
        if self.dep:
            self.build_dep(rounded)
            return
        # Hybrid (TP-G attention groups + EP MoE over every rank): runtime.hybrid.
        if get_current_vllm_config().parallel_config.enable_expert_parallel:
            from .hybrid import HybridStep

            self.hybrid = HybridStep(self, rounded)
            return
        # The KDA heads' F_A / beta side stream and their count (`Attention`), the
        # recurrent-state dtype they serve.
        self.bf16_state = config.bf16_state
        self.kda_side, self.kda_heads = KdaSide(self.device), 0
        self.init_wide_rows(config)
        self.build_providers()
        self.check_wide()
        # Verify batches whose MLA layers run as single-query rows (mla.rows): their
        # per-row (tables, local lengths, totals), written by verify_rows each step.
        self.rows_batches = frozenset(
            b for a in self.attention.values() for b in getattr(a, "rows", ())
        )
        self.rows_meta: dict = {}
        self.embedding = PreparedEmbedding(backbone.embed_tokens, self.tp, self.rank)
        # The AttnRes before each layer takes the carve-out its in-projection asks
        # for (`Attention.before_carveout`: weights loaded beside the AttnRes CTAs).
        self.before = {
            d.layer_idx: PreparedAttnRes.for_target(
                d,
                has_delta=d is not layers[0],
                carveout=self.attention[d.layer_idx].before_carveout,
                ring_only=self.attention[d.layer_idx].before_ring_only,
            )
            for d in layers
        }
        # One-slot embedding mailbox polled by the first AttnRes (RING_HEAD).
        self.head_batches = ring_batches(RING_HEAD, self.tp, self.device, self.batches)
        if self.head_batches:
            owner = self.group, self.device, self.tp, self.rank
            cap = max(PREPARED_MAX, *self.head_batches)
            self.head_box = OprojMailbox(*owner, (1, 1, cap, 7168))
            self.embedding.bind_ring(self.head_box.mc)
            self.before[layers[0].layer_idx].bind_ring(self.head_box.buffer[0])
        # The final AttnRes also applies the backbone's final norm.
        self.final = PreparedAttnRes.for_target(backbone, final=True)
        # The stock AttnRes sites of the `stock_attn_res` wide-row step rows.
        self.before_stock: dict[int, StockAttnRes] = {}
        self.final_stock: StockAttnRes | None = None
        if self.stock_attn_res:
            self.before_stock = {
                d.layer_idx: StockAttnRes.for_target(d, has_delta=d is not layers[0])
                for d in layers
            }
            self.final_stock = StockAttnRes.for_final(backbone)
        # The next (or final) AttnRes consumes each MoE output from its MoE tail output
        # row (the wide-row step's rows: the wide MoE tail's output ring), and each
        # RING_DENSE dense MLP's down-projection partials from its ring.
        self.fused_before = {}
        followers = [self.before[f.layer_idx] for f in layers[1:]] + [self.final]
        for layer, consumer in zip(layers, followers):
            moe = self.feed_forward[layer.layer_idx]
            if isinstance(moe, PreparedMoE):
                consumer.bind_ring(moe.tail.tail_box.out.buffer)
                if moe.rows is not None:
                    consumer.bind_ring_rows(moe.state.rows.out.buffer)
                self.fused_before[layer.layer_idx] = consumer
            elif layer.layer_idx in self.dense_rings:
                # Bitwise with the FlashInfer two-shot all-reduce it replaces.
                ring = self.dense_rings[layer.layer_idx][0].buffer[0]
                consumer.bind_ring(ring, sanitize=True)
                self.fused_before[layer.layer_idx] = consumer
        # The AttnRes entering each aux layer (or the final one) also stores the
        # updated prefix: the stock aux stream (prefix sum plus the last MLP output).
        self.aux_layers = tuple(backbone.aux_hidden_state_layers)
        end = layers[-1].layer_idx + 1
        for index in self.aux_layers:
            (self.final if index == end else self.before[index]).bind_aux()
        if self.sharded:  # after the rings and the aux variants
            for consumer in (*self.before.values(), self.final):
                consumer.bind_sharded(self.shard_box, self.sharded, self.rank, self.tp)
        self.bind_statistics_ahead(layers)
        empty = partial(torch.empty, device=self.device, dtype=torch.bfloat16)
        rows = self.capacity
        self.hidden = (empty((rows, 7168)), empty((rows, 7168)))
        self.prefix = empty((rows, 7168))
        self.blocks = empty((rows, backbone.num_attn_res_blocks, 7168))
        self.prepare_ws_xpoll()

    def init_wide_rows(self, config):
        """The wide-row step (`wide_gate`): on Rubin TP8 / TP16 verify deployments the
        captured rows above the tuned providers (`WIDE_STEP_ROWS`) join `batches` and
        run the specialized step's loop, each family on its generic kernel or its stock
        seam (`Attention.run_rows`, the MoE layers' wide rows, the AttnRes sites
        row-sharded, plain or stock); upstream's `run_wide` then takes no rows.
        Elsewhere (off Rubin, q = 1, DSA without TP = DCP) `batches` and `wide` stay
        as they are. Decided before any provider is built: every hook is a pure
        function of the shape and the deployment (`Context`)."""
        properties = torch.cuda.get_device_properties(self.device)
        cc = (properties.major, properties.minor)
        q, backbone = self.q, self.backbone
        dsa = bool(config.dsa)
        seams = not getattr(backbone, "use_sequence_parallel", False)
        self.wide_off = wide_gate(
            q, rubin=cc == (10, 7), seams=seams, dsa=dsa, tp=self.tp, dcp=self.dcp
        )
        rows = () if self.wide_off else wide_step_rows(self.captured, q)
        # A K3.1 DSA deployment with wide-row steps off the target topology (TP8 =
        # DCP8) refuses seams S1 and S2-DSA under strict coverage too (`check_wide`).
        self.strict_wide = dsa and self.wide_off is None and q > 1
        if rows:
            self.wide_rows = rows
            self.wide = ()  # (upstream's run_wide steps: none left)
            self.batches = tuple(sorted({*self.batches, *rows}))
            self.attention_rows = self.capacity
        self.context = Context(
            arch="rubin" if cc == (10, 7) else "gb300",
            tp=self.tp,
            rank=self.rank,
            dcp=self.dcp,
            sms=properties.multi_processor_count,
            q=q,
            max_rows=self.capacity,
            max_context=self.max_context,
            bf16_state=self.bf16_state,
        )
        if not rows:
            return
        logger.info_once(
            "Kimi K3 decode: wide-row step at %s rows (q%d)",
            ",".join(map(str, rows)),
            q,
            scope="global",
        )
        # Rows whose AttnRes state is row-sharded (`attn_res.prepared.choose`): only
        # where the fused wide o-projection and the wide MoE tail also serve the
        # shape, since they publish into and read from the row owners.
        modes = {m: attn_res_choose(Shape(m, q), self.context) for m in rows}
        self.sharded = frozenset(
            m
            for m, mode in modes.items()
            if mode.tactic == ("rows", "sharded")
            and oproj_choose(Shape(m, q), self.context)
            and moe_choose(Shape(m, q), self.context)
        )
        # Rows whose AttnRes sites run the stock op (`seams.StockAttnRes`).
        self.stock_attn_res = frozenset(
            m for m, mode in modes.items() if mode.path is Path.STOCK
        )
        if self.sharded:  # (attn_res.sharded.ShardBox, before any provider binds it)
            owner = self.group, self.device, self.tp, self.rank
            self.shard_box = ShardBox(*owner, self.capacity)

    def prepare_ws_xpoll(self):
        """`moe.front.WS_XPOLL` batches: each MoE layer's fused o-projection writes
        the MoE input rows into Lamport buffer o % 2 (MoE layer o), which its front GEMM
        polls instead of waiting for the o-projection's PDL completion; the AttnRes
        after the layer (its MoE tail's ring consumer) re-arms that buffer at entry, so
        every buffer is armed again before its next use, also across steps. Only where
        every MoE layer's o-projection, front and following AttnRes serve the batch
        (`WS_XPOLL_WIDE`: 8 rows, on Rubin only)."""
        self.x_poll: dict[int, dict[int, torch.Tensor]] = {}
        # (8 rows at most: never a wide-row step row)
        batches = ws_xpoll_batches(self.batches, self.device)
        moe = [d.layer_idx for d in self.layers if d.is_moe_layer]
        if not batches or len(moe) < 2:
            return
        box = torch.empty((2, 8, 7168), dtype=torch.bfloat16, device=self.device)
        box.view(torch.int32).fill_(-0x80000000)
        for index in moe:
            ff, after = self.feed_forward.get(index), self.fused_before.get(index)
            output = getattr(self.attention[index], "output", None)
            usable = isinstance(ff, PreparedMoE) and isinstance(output, PreparedOproj)
            if not usable or after is None or after.ring is None:
                return
            batches &= output.enable_lamport(batches, box)
            batches &= ff.front.enable_ws_xpoll(batches, box)
        if not batches:
            return
        for o, index in enumerate(moe):
            self.fused_before[index].bind_rearm(box[o % 2], batches)
        for b in batches:
            self.x_poll[b] = {i: box[o % 2, :b] for o, i in enumerate(moe)}
        self.x_poll_box = box
        logger.info_once(
            "Kimi K3 MoE front GEMM polls x (Lamport) at rows %s",
            ",".join(map(str, sorted(batches))),
            scope="global",
        )

    def bind_statistics_ahead(self, layers):
        """For the `statistics_rows` of this (TP, DCP), each KDA layer that follows
        a KDA layer and reads one of the `statistics_blocks` saved-block counts
        takes its AttnRes saved-block statistics precomputed by the previous layer's
        fused o-projection, whose own AttnRes reads the same saved blocks; FP32 rows
        in two parities by the computing layer. Other layers and rows: unchanged."""
        rows = statistics_rows(self.tp, self.dcp) & set(self.batches)
        counts = statistics_blocks(self.tp, self.dcp)
        if not rows:
            return
        cap = round_up(max(rows), 8)  # 16-byte aligned parity rows
        dtype = dict(device=self.device, dtype=torch.float32)
        mixture = torch.zeros((2, cap, 7168), **dtype)
        scal = torch.zeros((2, cap, 2), **dtype)
        self.buffers["attn_res.statistics"] = mixture, scal
        bound = []
        for host, target in zip(layers, layers[1:]):
            kinds = {attention_kind(d.self_attn) for d in (host, target)}
            nb = target.prev_valid_blocks
            same = nb == host.prev_valid_blocks + host.is_block_write_layer
            if kinds != {"kda"} or nb not in counts or not same:
                continue
            parity = host.layer_idx % 2
            views = mixture[parity], scal[parity]
            output = self.attention[host.layer_idx].output
            batches = output.bind_ahead(target, *views, rows)
            if batches:
                self.before[target.layer_idx].bind_statistics(*views, batches)
                bound.append(target.layer_idx)
        logger.info_once(
            "Specialized decode AttnRes statistics ahead: rows %s, %d layers %s",
            tuple(sorted(rows)),
            len(bound),
            tuple(bound),
        )

    def build_dep(self, rounded):
        """DEP: no full specialized step (its MoE, o-projection and AttnRes
        providers are TP8 / TP16 ones); every decode or uniform verify step of up
        to the KV cache dtype's DEP_ROWS rows runs `run_wide` with the DEP_KINDS
        attention layers specialized at TP1 (runtime.dep.DepAttention), the rest
        stock."""
        from .dep import (
            DEP_KINDS,
            DEP_ROWS,
            DepAttention,
            DepKda,
            DepMoe,
            dep_moe_supported,
        )

        self.batches = ()
        self.aux_layers = tuple(self.backbone.aux_hidden_state_layers)
        cap = DEP_ROWS.get(self.cache_config.cache_dtype, 0)
        self.wide = tuple(sorted(m for m in rounded if m <= cap))
        self.wide_cap = {kind: cap * (kind in DEP_KINDS) for kind in WIDE}
        self.attention_rows = max(self.wide, default=0)
        self.attention = {}
        self.feed_forward = {}
        self.wide_moe = {}
        if not self.wide:
            return
        providers = {"dsa": DepAttention, "kda": DepKda}
        side = None  # the DEP MoE layers' side stream (one per rank)
        for layer in self.layers:
            kind = attention_kind(layer.self_attn)
            if kind in DEP_KINDS:
                self.attention[layer.layer_idx] = providers[kind](layer, self)
            if layer.is_moe_layer and dep_moe_supported(layer.mlp):
                side = side or torch.cuda.Stream()
                moe = DepMoe(layer.mlp, self.wide, side)
                self.wide_moe[layer.layer_idx] = moe

    def wide_batches(self, kind):
        """The wide step rows whose `kind` attention layers run the specialized
        projection and core."""
        return tuple(b for b in self.wide if b <= self.wide_cap[kind])

    def build_providers(self):
        """Every layer's attention and feed-forward providers, the model's mailboxes
        and the prefetch side stream. All collective allocations, weight packing and
        kernel compiles finish here, before KV binding and CUDA graph capture."""
        config, layers = self.backbone.config, self.layers
        beta = config.activation_situ_beta
        linear_beta = config.activation_situ_linear_beta
        tp, rank, device, batches = self.tp, self.rank, self.device, self.batches
        owner = self.group, device, tp, rank
        # Formats first (before any packing): the TP providers read BF16 projections
        # and stock's MXFP4 routed experts, and refuse anything else at build
        # (never a silent misread of quantized bytes).
        for d in layers:
            check_bf16_projections(d)
            if d.is_moe_layer:
                mxfp4_experts(d.mlp.experts.routed_experts)
        packed = {
            d.layer_idx: pack_front(d.mlp, rank, tp) for d in layers if d.is_moe_layer
        }
        for d in layers:  # before the prefetch tables take the weight addresses
            if attention_kind(d.self_attn) == "dsa":
                pack_dsa_projection(d.self_attn)
        self.packed = packed
        prefetch = self.prefetch = PrefetchController(self, layers, packed)
        # The MoE layers' providers serve the tuned batches and the wide-row step's
        # rows their `choose` admits; the step's other rows run the stock MoE layer
        # (seam S4).
        tuned, q = self.tuned, self.q
        wide_moe = tuple(
            m for m in self.wide_rows if moe_choose(Shape(m, q), self.context)
        )
        self.moe_batches = moe_batches = (*tuned, *wide_moe)
        state = MoEScratch(tp, device, moe_batches, owner=owner)
        self.moe_state = state
        # (the wide rows whose routed experts run on the wide engines, behind
        # FrontRows; the others run the stock router and experts into the wide tail)
        wide_engines = tuple(b for b in wide_moe if wide_experts_batch(b, tp))
        # WAVE_ROWS: wide rows whose tail is the one-kernel WaveMoeTail (behind
        # FrontRows and the wide engines; not the row-sharded AttnRes rows).
        wave_batches: tuple[int, ...] = ()
        if packed and WIDE_FRONT:
            wave_batches = tuple(
                b for b in wave_rows(tp, wide_engines) if b not in self.sharded
            )
        wave_box = None
        if wave_batches and state.rows is not None:
            wave_box = WaveRowsBox(*owner, state.rows.out)
            logger.info_once(
                "Kimi K3 MoE: WaveMoeTail at wide rows %s",
                wave_batches,
                scope="global",
            )
        mailbox, tail_box, moe_layers = (
            OprojMailbox(*owner),
            MoeTailBox(*owner),
            list(packed),
        )
        twoshot = TwoShot(*owner)
        front_box = OprojMailbox(*owner, (1, 64, 3584 + 2 * 896))
        small_batch = small_batch_chain.SmallBatchBox(*owner)
        self.attention = {}
        self.feed_forward = {}
        # RING_DENSE: dense layer -> (its [1, TP, 64, 7168] partial-slot mailbox,
        # the ring batches)
        self.dense_rings: dict[int, Any] = {}
        dense_batches = ring_batches(RING_DENSE, tp, device, batches)
        # Wide steps' MoE layers (moe.wide), sharing one scratch.
        self.wide_moe = {}
        wide = wide_batches(self.wide)
        wide_state = WideScratch(tp, device, wide) if wide else None
        # The Rubin experts' route mailbox (`moe.rubin_experts`; none without them).
        routes = None
        if rubin_experts.available():
            routes = route_mailbox(state.experts["workspace"])
        placed: dict[int, bool] = {}  # MoE layer -> routed weights die-placed
        for layer in layers:
            index, module = layer.layer_idx, layer.mlp
            boxes = (mailbox, small_batch, twoshot)
            self.attention[index] = Attention(layer, self, prefetch, *boxes)
            if not layer.is_moe_layer:
                reduce = all_reduce if module.down_proj.reduce_results else None
                ring = None
                if reduce is not None and dense_batches:
                    # [TP, cap, 7168] slots; this rank publishes into slot `rank`.
                    box = OprojMailbox(*owner, (1, tp, PREPARED_MAX, 7168))
                    self.dense_rings[index] = box, dense_batches
                    ring = box.mc + rank * PREPARED_MAX * 7168 * 2
                # Rows above GENERIC_ROWS run the stock dense MLP (cuBLAS wins there).
                prepared = [b for b in batches if b <= GENERIC_ROWS]
                self.feed_forward[index] = PreparedDenseMLP(
                    module, prepared, reduce, ring, dense_batches if ring else (),
                    rows=min(self.capacity, GENERIC_ROWS),
                )  # fmt: skip
                continue
            args = (module, packed[index], front_box, state.front, tuned, beta)
            shared = dict(plan=state.plan, counters=state.shared, q=self.q)
            front = SharedFront(*args, linear_beta, routes=routes, **shared)
            routed = module.experts.routed_experts
            # Rubin M64 experts: w13 / w2 on alternating dies, die matching (() off
            # Rubin or without the Rubin experts kernels: weights untouched).
            dies = place(routed)
            placed[index] = bool(dies)
            if dies:
                logger.info_once(
                    "Kimi K3 MoE: routed w13 / w2 on alternating dies, die matching "
                    "(%d of %d SMs on die 1)", sum(dies), len(dies),
                    scope="process",  # every rank: place() decides per rank
                )  # fmt: skip
            w13, w2 = (
                w.view(torch.uint8) for w in (routed.w13_weight, routed.w2_weight)
            )
            # Where the Rubin experts kernels run, every experts kernel reads the
            # routed w2 as dense rows (`DENSE_W2`), placed like `place`'s w2.
            experts_tp = 8 if w13.shape[1] == 768 else 16
            if dense_w2_wanted(experts_tp, w13.device):
                w2 = dense_w2(routed, dies)
            weights = w13, routed.w13_weight_scale, w2, routed.w2_weight_scale
            experts = PersistentExperts(
                *weights, beta=beta, linear_beta=linear_beta, dies=dies, q=self.q
            )
            norm = module.routed_expert_norm.weight
            up = module.routed_expert_up_proj.weight
            op = module.experts._k3_latent_moe_tail_op
            placement = tail_box, moe_layers.index(index), len(moe_layers)
            tail = PreparedTail(op, norm, up, tuned, placement, dcp=self.dcp)
            # The wide-row step's MoE rows: the wide tail (`tail_rows`), behind
            # FrontRows and the wide engines where they serve, and the WaveMoeTail.
            rows = front_rows = wave = None
            if wide_moe:
                if not all(stock_partials_ok(module, b) for b in wide_moe):
                    raise RuntimeError(f"wide MoE rows {wide_moe}: no stock partials")
                eps = op.contract.rms_eps
                ordinal = moe_layers.index(index)
                rows = PreparedTailRows(
                    tp, rank, up, norm, eps, wide_moe, state.rows, ordinal,
                    sharded=(self.sharded, self.shard_box),
                    deferred=deferred_rows(module, wide_moe),
                    experts_push=wide_engines,
                )  # fmt: skip
            if wide_engines and WIDE_FRONT:
                front_rows = FrontRows(
                    module, packed[index], state.front_rows, state.front, wide_engines,
                    beta, linear_beta, plan=state.plan, q=self.q,
                )  # fmt: skip
            if wave_box is not None and front_rows is not None:
                wave = PreparedWaveRows(
                    tp, rank, up, norm, op.contract.rms_eps, wave_batches, wave_box,
                    moe_layers.index(index), len(moe_layers),
                )  # fmt: skip
            moe = PreparedMoE(
                front, experts, tail, state, prefetch=prefetch, layer_idx=index,
                rows=rows, module=module, front_rows=front_rows, wave=wave,
            )  # fmt: skip
            moe.small_batch = small_batch_chain.SmallBatchChain(
                small_batch, module, experts, tail, index, beta, linear_beta, prefetch
            )
            self.feed_forward[index] = moe
            if wide_state is not None:
                self.wide_moe[index] = WideMoE(
                    module,
                    experts,
                    wide_state,
                    beta,
                    linear_beta,
                    packed=packed[index],
                )
        # A layer left die-oblivious beside die-placed ones runs a slower experts kernel
        # in every graph, and every rank waits for it: say so once per rank.
        oblivious = sorted(i for i, p in placed.items() if not p)
        if oblivious and len(oblivious) < len(placed):
            logger.warning(
                "Kimi K3 MoE die placement: %d of %d MoE layers die-oblivious on rank "
                "%d (layers %s)", len(oblivious), len(placed), rank, oblivious,
            )  # fmt: skip
        # MoE tails followed by a layer whose input projection preloads its weights
        # before its PDL wait (a KdaHead; at verify q > 1 also a tensor-memory MLA /
        # DSA in-projection) release that layer's AttnRes early.
        for layer, after in zip(layers, layers[1:]):
            heads = self.heads_after(after)
            moe = self.feed_forward.get(layer.layer_idx)
            if heads and isinstance(moe, PreparedMoE):
                moe.tail.tail_weights.use_heads(heads)

    def check_wide(self):
        """Strict coverage (`kimi_k3_strict_coverage`) on the wide-row step: on the
        target topology (`Context.target`: Rubin, TP16 = DCP16, q > 1) no wide row
        may reach a family's whole stock seam (S1 stock KDA core, S2 stock MLA,
        S2-DSA stock DSA attention, S3 stock o-projection + all-reduce + unfused
        AttnRes, S4 stock MoE layer): each family's `choose` admits every wide row
        there today, and a table edit that stops admitting one fails the startup
        instead of rerouting the shape. A K3.1 DSA deployment with wide-row steps off
        the target (`strict_wide`: TP8 = DCP8) refuses S1 and S2-DSA the same way;
        its S3 seam (no TP8 entry in WIDE_TWOSHOT) stays a coverage choice inside the
        specialized step. Without strict coverage the seams are logged choices."""
        context = self.context
        target = context is not None and context.target
        if not self.strict or not self.wide_rows or not (target or self.strict_wide):
            return
        moe = any(isinstance(m, PreparedMoE) for m in self.feed_forward.values())
        for m in self.wide_rows:
            shape = Shape(m, self.q)
            for attention in self.attention.values():
                kind = attention.kind
                if kind == "kda" and m in attention.kda_stock:
                    refuse("KDA core", "seam S1, kda.prepared.STOCK_ROWS", shape)
                if kind == "dsa" and m not in attention.dsa_wide:
                    refuse("DSA attention", "seam S2-DSA, dsa.wide.DSA_WIDE", shape)
                if target and kind == "mla" and m not in attention.mla_wide:
                    refuse("MLA attention", "seam S2, mla.prepared.choose", shape)
                if target and m not in attention.oproj_wide:
                    refuse("o-projection", "seam S3, oproj WIDE_TWOSHOT", shape)
            if moe and m not in self.moe_batches:
                refuse("MoE layer", "seam S4, moe.prepared.WIDE_TAIL", shape)

    def heads_after(self, layer) -> tuple[int, ...]:
        """Batches at which `layer`'s attention starts with a kernel that loads its
        own weights before its PDL wait: its KdaHead batches, else (verify steps)
        its tensor-memory in-projection batches."""
        attention = self.attention[layer.layer_idx]
        heads = attention.head_runs(self.q)
        if not heads and self.q > 1:
            heads = attention.tmem_batches
        return heads

    def init_sequence_parallel(self, config):
        """The SP decode (`sp_attention.SpStep`): the deployment facts, then the SP
        step, which builds its blocks and checks that every captured row count is
        covered (it raises `shapes.Unsupported` otherwise)."""
        from .sp_attention import SpStep

        properties = torch.cuda.get_device_properties(self.device)
        cc = (properties.major, properties.minor)
        self.queries = (config.q,)
        self.batches, self.wide = (), ()
        self.attention, self.feed_forward, self.wide_moe = {}, {}, {}
        self.aux_layers = tuple(self.backbone.aux_hidden_state_layers)
        heads = self.backbone.config.num_attention_heads
        if heads % self.tp:
            from ..shapes import Unsupported

            raise Unsupported("sp_step", None, f"{heads} heads over TP{self.tp}")
        self.context = Context(
            arch="rubin" if cc == (10, 7) else "gb300",
            tp=self.tp,
            rank=self.rank,
            dcp=self.dcp,
            sms=properties.multi_processor_count,
            q=config.q,
            max_rows=max(self.captured, default=0),
            max_context=config.max_context,
            bf16_state=config.bf16_state,
            dp=config.dp,
            ep=config.ep,
            sequence_parallel=True,
            heads_per_rank=heads // self.tp,
        )
        self.sp = SpStep(self)

    def bind_model_state(self, state):
        """Install the runner-state side of the deferred RecoverSSM on the model
        runner state (`recoverssm.state.install_model_state`), and the TP
        specialized decode's target logits gather (`logits_gather`)."""
        install_recoverssm_model_state(state)
        model = getattr(state, "language_model", None)
        if (
            model is not None
            and not self.dep
            and self.hybrid is None
            and self.sp is None
        ):
            install_logits_gather(
                model, self.group, self.tp, self.rank, self.device, self.dcp
            )

    @torch.no_grad()
    def process_weights_after_loading(self):
        """After a weight reload: re-derive, in place, the copies built from the
        weights. Everything else reads the backbone's tensors directly, which a
        reload refills at the same addresses."""
        if self.sp is not None:
            self.sp.process_weights_after_loading()
            return
        for layer in self.layers:
            if layer.is_moe_layer:
                fresh = pack_front(layer.mlp, self.rank, self.tp)
                self.packed[layer.layer_idx].copy_(fresh)
            else:
                self.feed_forward[layer.layer_idx].process_weights_after_loading(
                    layer.mlp
                )
            core = self.attention[layer.layer_idx].core
            # KDA keeps derived copies; MLA reads the backbone's tensors
            if isinstance(core, PreparedKda):
                core.process_weights_after_loading(layer.self_attn)

    def prepare_kv(self):
        """Compile each layer's cores for its bound KV cache layout. The memory
        profiling's throwaway cache is left unprepared (its compiles would all be
        thrown away: every KV-dependent kernel is specialized to its cache's block
        count), so its steps run the stock forward; the worker records the real
        cache's block count before binding it, the profiling one only after."""
        self.kv_prepared = False
        if self.cache_config.num_gpu_blocks is None:  # the profiling cache
            return
        if self.sp is not None:
            # (the SP step checked its coverage when it was built)
            self.sp.prepare_kv()
            self.kv_prepared = True
            self.coverage = self.sp.coverage()
            return
        for layer in self.layers:
            attention = self.attention.get(layer.layer_idx)
            if attention is not None:  # DEP: the specialized kinds only
                attention.prepare_layout(caches_of(layer.self_attn))
        if not self.dep and self.hybrid is None:
            self.skip_prefetch_before_heads()
        self.kv_prepared = True
        if self.coverage is None:
            self.coverage = self.plan_coverage()
            for line in self.coverage.lines() if self.rank == 0 else ():
                logger.info("Kimi K3 decode coverage %s", line)
            if self.strict:
                self.coverage.assert_complete(self.captured, WIDE_DECLARED)

    def skip_prefetch_before_heads(self):
        """KdaHead and the tensor-memory MLA / DSA in-projections preload their own
        weights: no next-attention prefetch before them at the `BEFORE_HEAD` /
        `BEFORE_TMEM_MLA` batches."""
        for layer, after in zip(self.layers, self.layers[1:]):
            attention = self.attention.get(after.layer_idx)
            if not layer.is_moe_layer or not isinstance(attention, Attention):
                continue
            heads = attention.head_runs(self.q)
            if heads:
                self.prefetch.skip_before(layer.layer_idx, heads, BEFORE_HEAD)
            if attention.tmem_batches:
                batches = attention.tmem_batches
                self.prefetch.skip_before(layer.layer_idx, batches, BEFORE_TMEM_MLA)

    def plan_coverage(self) -> Coverage:
        """Each captured decode graph's path: the families' choices where the step
        runs specialized (the full step or a wide step), else why the whole step
        runs the stock forward."""
        coverage = Coverage(self.q)
        for b in self.captured:
            if b in self.wide_rows:
                coverage.specialize(b, self.rows_choices(b))
            elif b in self.batches:
                coverage.specialize(b, self.step_choices(b))
            elif b in self.wide:
                coverage.specialize(b, self.wide_choices(b))
            else:
                top = max((*self.batches, *self.wide), default=0)
                why = (
                    f"no specialized step at {b} rows (the step and wide-step "
                    f"providers serve up to {top} rows)"
                )
                coverage.stock(b, why)
        return coverage

    def kinds(self) -> list[str]:
        """The attention layer kinds of this stage's layers, in layer order."""
        kinds: list[str] = []
        for layer in self.layers:
            kind = attention_kind(layer.self_attn)
            if kind not in kinds:
                kinds.append(kind)
        return kinds

    def step_choices(self, b: int) -> dict[str, Choice]:
        """The families' choices at a full specialized step (`run`): every family
        runs its specialized provider, tuned at the measured rows (`BATCHES`)."""
        path = Path.TUNED if b in BATCHES else Path.GENERIC
        embed = "ring" if b in getattr(self, "head_batches", ()) else ""
        choices = {"embed": Choice(path, note=embed), "attn_res": Choice(path)}
        for kind in self.kinds():
            provider = next(
                (
                    self.attention.get(layer.layer_idx)
                    for layer in self.layers
                    if attention_kind(layer.self_attn) == kind
                ),
                None,
            )
            note = ""
            if isinstance(provider, Attention):
                note = self.attention_note(provider, b)
            choices[kind] = Choice(path, note=note)
        choices["oproj"] = Choice(path)
        values = self.feed_forward.values()
        if any(isinstance(m, PreparedMoE) for m in values):
            choices["moe"] = Choice(path)
        if any(isinstance(m, PreparedDenseMLP) for m in values):
            choices["dense"] = Choice(path)
        return choices

    def attention_note(self, attention, b: int) -> str:
        """What an attention layer runs at a full specialized step of `b` rows: the
        KDA head / fold path where taken (as `Attention.run` dispatches), the MLA
        verify rows, then the in-projection's engine."""
        q, notes = self.q, []
        head = attention.head if attention.kind == "kda" else None
        if head is not None and q > 1 and (b, q) in head.verify:
            notes.append("head_verify" if b == q else "head_multi")
        elif head is not None and q == 1 and b in head.batches:
            notes.append("head")
        elif q > 1 and b in attention.fold_pad:
            notes.append(f"fold pad {b // q}x{q} -> 8x{q}")
        elif attention.fold64 is not None and q > 1 and b == 8 * q:
            notes.append(f"fold 8x{q}")
        else:
            notes.append(inproj_note(attention, b))
        if q > 1 and b in attention.rows:
            notes.append("mla rows")
        return "; ".join(notes)

    def rows_choices(self, b: int) -> dict[str, Choice]:
        """The families' choices at a wide-row step row (`Attention.run_rows`, the
        MoE layers' wide rows): each family's generic kernel, or its stock seam with
        the measured reason. Stock seams of the families strict coverage declares
        (`WIDE_DECLARED`: the embedding, the AttnRes sites, the dense MLP, and off the
        target topology the o-projection seam S3) are `Path.DECLARED`; the KDA / MLA /
        DSA / MoE seams (S1 / S2 / S2-DSA / S4), and on the target S3, are
        `Path.STOCK` (as upstream's `wide_choices` marks a stock attention kind;
        `check_wide` also refuses them at build on the target)."""
        q, generic, declared = self.q, Path.GENERIC, Path.DECLARED
        target = self.context is not None and self.context.target
        seam = Path.STOCK if target else declared  # (the o-projection seam S3)
        shape = Shape(b, q)
        attention = {a.kind: a for a in reversed(list(self.attention.values()))}
        if b in self.stock_attn_res:
            attn_res = Choice(
                declared,
                note="stock op at head / dense / final sites: ClusterAttnRes loses "
                "from 384 rows, VR200 nb2 M384 9.5 vs 8.9 us (attn_res STOCK_ROWS)",
            )
        else:
            attn_res = Choice(generic, note="sharded" if b in self.sharded else "plain")
        if b in self.head_batches:
            embed = Choice(generic, note="ring")
        else:
            top = max(self.head_batches, default=0)
            note = f"stock embedding + all-reduce above RING_HEAD {top} rows"
            embed = Choice(declared, note=f"{note} (unmeasured: TODO(tune))")
        choices = {"embed": embed, "attn_res": attn_res}
        kda = attention.get("kda")
        if kda is not None:
            core = kda_choose(shape, self.context)
            note = f"{inproj_note(kda, b)} + {core.note}"
            if q > 1 and b in kda.fold96_rows:  # as Attention.run_rows
                note = f"fold96 {b // q}x{q}"
            choices["kda"] = Choice(core.path, note=note)
        mla = attention.get("mla")
        if mla is not None and b in mla.mla_wide:
            core = mla_choose(shape, self.context)
            note = f"{inproj_note(mla, b)} + {core}"
            choices["mla"] = Choice(core.path, core.tactic, note)
        elif mla is not None:
            choices["mla"] = Choice(Path.STOCK, note=f"{inproj_note(mla, b)} + S2")
        dsa = attention.get("dsa")
        if dsa is not None and b in dsa.dsa_wide:
            core = dsa_choose(shape, self.context)
            pieces = dsa.core_wide.stock_pieces(b)
            note = f"{inproj_note(dsa, b)} + WideDsa {core.note}; stock pieces: "
            choices["dsa"] = Choice(core.path, core.tactic, f"{note}{pieces}")
        elif dsa is not None:
            note = f"{inproj_note(dsa, b)} + S2-DSA"
            choices["dsa"] = Choice(Path.STOCK, note=note)
        first = next(iter(self.attention.values()), None)
        if first is not None and b in first.oproj_wide:
            choices["oproj"] = oproj_choose(shape, self.context)
        else:
            choices["oproj"] = Choice(
                seam,
                note=f"S3: stock o_proj GEMM + all-reduce, unfused AttnRes "
                f"(oproj WIDE_TWOSHOT: no TP{self.tp} entry)",
            )
        values = self.feed_forward.values()
        if any(isinstance(m, PreparedMoE) for m in values):
            if b in self.moe_batches:
                choices["moe"] = moe_choose(shape, self.context)
            else:
                choices["moe"] = Choice(
                    Path.STOCK,
                    note=f"S4: stock MoE layer (moe WIDE_TAIL: no TP{self.tp} entry)",
                )
        if any(isinstance(m, PreparedDenseMLP) for m in values):
            if b <= GENERIC_ROWS:
                choices["dense"] = Choice(generic, note="splitk")
            else:
                choices["dense"] = Choice(
                    declared,
                    note=f"stock dense MLP, cuBLAS above {GENERIC_ROWS} rows (the "
                    "in-projections' cutoff; dense split-K vs cuBLAS unmeasured "
                    "there: TODO(tune))",
                )
        return choices

    def wide_choices(self, b: int) -> dict[str, Choice]:
        """The families' choices at a wide step (TP8 / TP16 `run_wide`, DEP, hybrid):
        the stock layer loop with each attention kind's specialized projection and
        core where its providers serve `b` rows, and the specialized MoE where
        prepared; the rest is the stock module by design (`WIDE_DECLARED`)."""
        declared = Path.DECLARED
        choices = {
            "embed": Choice(declared, note="stock embedding"),
            "attn_res": Choice(declared, note="stock AttnRes"),
        }
        for kind in self.kinds():
            providers = [
                self.attention.get(layer.layer_idx)
                for layer in self.layers
                if attention_kind(layer.self_attn) == kind
            ]
            if all(a is not None and b in a.wide for a in providers):
                note = "projection + core"
                if isinstance(providers[0], Attention):  # (TP8 / TP16 run_wide)
                    note = f"{inproj_note(providers[0], b)} + core"
                choices[kind] = Choice(Path.GENERIC, note=note)
            else:
                cap = self.wide_cap.get(kind, 0)
                note = f"stock attention module (wide cap {cap} rows)"
                choices[kind] = Choice(Path.STOCK, note=note)
        choices["oproj"] = Choice(declared, note="stock o_proj + all-reduce")
        moe = [layer for layer in self.layers if layer.is_moe_layer]
        if moe and self.hybrid is not None:
            choices["moe"] = Choice(declared, note="stock SP MoE (hybrid)")
        elif moe:
            served = all(
                (m := self.wide_moe.get(layer.layer_idx)) is not None and m.serves(b)
                for layer in moe
            )
            choices["moe"] = (
                Choice(Path.GENERIC, note="wide MoE")
                if served
                else Choice(Path.STOCK, note="stock MoE layer")
            )
        if len(moe) < len(self.layers):
            choices["dense"] = Choice(declared, note="stock dense MLP")
        return choices

    def embed_input_ids(self, ids):
        rows = ids.shape[0] if ids.ndim == 1 and ids.is_contiguous() else 0
        if self.dep or self.hybrid or self.sp or not 1 <= rows <= PREPARED_MAX:
            return self.backbone.embed_input_ids(ids)
        table = self.backbone.embed_tokens.weight
        return self.embedding.run(ids, table.new_empty((ids.shape[0], table.shape[1])))

    def plan(self, positions, intermediate_tensors):
        """This step's decode plan, or None to run the stock forward instead.

        Steps that run the stock forward:
        - pipeline-parallel stage inputs (`intermediate_tensors`);
        - steps with prompt rows (prefills, chunked prefills, fresh prompts);
        - PIECEWISE steps, keyed by token count alone and so captured as stock;
        - steps outside a CUDA graph capture (profiling, warmup and the warmup run
          before each capture), so every stock kernel runs before its capture;
        - steps before `prepare_kv` bound the KV cache (the memory profiling's
          cache is never prepared);
        - token counts without prepared providers (not in `batches`, and not a
          wide verify step: q > 1 and in `wide`, the rows past the step cap
          that some attention layer kind's projection and core take, run_wide);
          the wide-row step's rows (`wide_rows`, part of `batches`) verify only;
        - speculative steps whose requests do not all verify q tokens (partial
          drafts, verify rows mixed with plain decode rows).

        Every predicate is the same on all TP ranks: the mailboxes of the specialized
        decode need every rank to take the same path.

        A FULL graph captured on the bound KV cache that would run the stock
        forward is logged once per row count, and refused under strict coverage.
        Serving steps without a captured FULL graph are counted per cause
        (`StockSteps`): a property of the schedule, not of a captured shape.
        """
        if self.sp is not None:
            # The SP step plans FULL decode captures only (and raises for one it
            # cannot serve); other steps run the stock forward.
            step = self.sp.plan(positions, intermediate_tensors)
            if step is None and not torch.cuda.is_current_stream_capturing():
                self.stock_steps.count(sp_stock_cause(), positions.shape[0])
            return step
        step, why = self.plan_step(positions, intermediate_tensors)
        if step is not None:
            return step
        b = positions.shape[0]
        if self.kv_prepared and full_capture():
            if self.strict:
                refuse("decode step (FULL graph capture)", why, Shape(b, self.q))
            logger.info_once(
                "Kimi K3 decode: %d-row FULL graph captured on the stock forward (%s)",
                b,
                why,
            )
        elif not torch.cuda.is_current_stream_capturing():
            self.stock_steps.count(why, b)
        return None

    def plan_step(self, positions, intermediate_tensors):
        """(the step's plan, None) or (None, why the step runs the stock forward)."""
        b = positions.shape[0]
        if intermediate_tensors is not None:
            return None, "pipeline-parallel stage inputs"
        if not is_forward_context_available():
            return None, "no forward context"
        context = get_forward_context()
        by_layer = context.attn_metadata
        rows: list[Any] = list(by_layer.values()) if isinstance(by_layer, dict) else []
        if any(getattr(md, "num_prefills", 0) for md in rows):
            return None, "prompt rows (mixed prefill + decode)"
        # PIECEWISE first: PIECEWISE steps run with no capture on the current stream
        # (each piece captures inside the compiled backend), so the "not capturing"
        # check would otherwise count them as eager steps.
        if context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
            return None, "PIECEWISE graph"
        if not torch.cuda.is_current_stream_capturing():
            return None, "eager step (outside a FULL graph capture)"
        if not self.kv_prepared:
            return None, "KV cache not prepared (memory profiling)"
        wide = b in self.wide
        if not (b in self.batches or wide):
            return None, f"{b} rows without prepared providers"
        q = self.q if any(getattr(md, "num_spec_decodes", 0) for md in rows) else 1
        if b % q:
            return None, f"{b} rows not whole {q}-token requests"
        # Wide steps verify (TP8 / TP16); DEP steps also decode one token each.
        if wide and q == 1 and not self.dep:
            return None, "a plain decode step (q = 1) at a wide row"
        if b in self.wide_rows and q == 1:  # the wide-row step: verify steps only
            return None, "a plain decode step (q = 1) at a wide row"
        metadata = [decode_metadata(d.self_attn, context, q, b) for d in self.layers]
        if any(md is None for md in metadata):
            return None, f"a layer without uniform {q}-token verify metadata"
        return Step(q, metadata, context.slot_mapping, wide, positions), None

    def run(self, step, input_ids, inputs_embeds):
        """Normalized hidden states (and the aux streams) of a planned step."""
        if self.sp is not None:
            return self.sp.run(step, input_ids, inputs_embeds)
        if self.hybrid is not None:
            return self.hybrid.run(step, input_ids, inputs_embeds)
        if step.wide:
            return self.run_wide(step, input_ids, inputs_embeds)
        x, ids = inputs_embeds, input_ids
        rows = (x if x is not None else ids).shape[0]
        self.verify_rows(step, rows)
        head_ring = (
            x is None
            and ids.ndim == 1
            and ids.is_contiguous()
            and rows in self.head_batches
        )
        if head_ring:
            # The rows go to the first AttnRes's mailbox; x only carries the shape.
            self.embedding.run_ring(ids)
            x = torch.empty((rows, 7168), dtype=torch.bfloat16, device=ids.device)
        elif x is None:
            x = self.embed_input_ids(input_ids)
        sunk = self.sink_buffers(x.shape[0])
        if sunk is not None:
            out, aux_out = sunk
        else:
            out = torch.empty_like(x)
            # The stock aux streams: the AttnRes prefix entering each aux layer.
            aux_out = [torch.empty_like(x) for _ in self.aux_layers]
        aux = dict(zip(self.aux_layers, aux_out))
        b, q, slots = x.shape[0], step.q, step.slot_mapping
        self.fill_fold_pad(step, b, q)
        prefix, blocks = self.prefix[:b], self.blocks[:b]
        first, second = self.hidden[0][:b], self.hidden[1][:b]
        hidden, pre_ready = x, False
        # The wide-row step's AttnRes sites on the stock op, and its MoE layers on
        # the stock MoE layer (seam S4: rows the MoE providers do not serve).
        stock_res = b in self.stock_attn_res
        stock_moe = b in self.wide_rows and b not in self.moe_batches
        # MoE input rows the front GEMM polls (`prepare_ws_xpoll`), per layer
        polled = getattr(self, "x_poll", {}).get(b, {})
        for layer, md in zip(self.layers, step.metadata):
            index, caches = layer.layer_idx, caches_of(layer.self_attn)
            attn_in = first  # the attention's input rows
            if not pre_ready and head_ring and layer is self.layers[0]:
                self.before[index].run_ring(prefix, blocks, first, aux.get(index))
            elif stock_res and not pre_ready:
                # (A site the previous MoE tail's ring consumer already ran is done:
                # running the stock op on its output would apply the site twice.)
                stock = self.before_stock[index]
                attn_in = stock.run(hidden, prefix, blocks, aux.get(index))
            elif not pre_ready:
                self.before[index].run(hidden, prefix, blocks, first, aux.get(index))
            # The MoE input rows: `second` (or the layer's WS_XPOLL rows), or a wide
            # row's seam output (the stock post AttnRes's own rows).
            x_rows = polled.get(index, second)
            moe_in = self.attention[index].run(
                attn_in, x_rows, prefix, blocks, caches, md, slots, q,
                positions=step.positions,
            )  # fmt: skip
            if index in polled and moe_in.data_ptr() != x_rows.data_ptr():
                raise RuntimeError(f"WS_XPOLL B{b}: layer {index} wrote no polled rows")
            consumer = self.fused_before.get(index)
            if index in self.dense_rings and b not in self.dense_rings[index][1]:
                consumer = None  # the dense MLP all-reduces at this batch
            if stock_moe:  # the next AttnRes reads the plain MLP output
                consumer = None
            pre_ready = consumer is not None
            ff = self.feed_forward[index]
            if stock_moe and isinstance(ff, PreparedMoE):
                hidden = layer.mlp(moe_in)  # S4: the stock MoE layer
            elif b > GENERIC_ROWS and isinstance(ff, PreparedDenseMLP):
                hidden = layer.mlp(moe_in)  # the stock dense MLP (cuBLAS)
            elif consumer is not None:
                target = out if consumer is self.final else first
                stream = aux.get(index + 1)
                consume = partial(consumer.run_ring, prefix, blocks, aux=stream)
                hidden = ff.run(moe_in, target, consume=consume)
            else:
                hidden = ff.run(moe_in, first)
                first, second = second, first
        if stock_res and not pre_ready:  # the stock final AttnRes + the stock norm
            final = self.final_stock.run(hidden, prefix, blocks, aux.get(index + 1))
            out = self.normalize(final)
        elif not pre_ready:
            self.final.run(hidden, prefix, blocks, out, aux.get(index + 1))
        self.prefetch.join()
        self.moe_state.join()
        self.kda_side.join()
        return (out, aux_out) if aux_out else out

    def verify_rows(self, step, b):
        """Per-row MLA metadata of a verify step whose MLA layers run as single-query
        rows (mla.rows): one kernel per step, before the layers."""
        if step.q == 1 or b not in self.rows_batches:
            return
        from cutlass import Int32

        from ..cutedsl.mla.rows import compile_rows

        md = next(
            md
            for layer, md in zip(self.layers, step.metadata)
            if self.attention[layer.layer_idx].kind == "mla"
        )
        decode = md.decode
        table, totals = decode.block_table, decode.dcp_tot_seq_lens
        requests = min(decode.seq_lens.numel(), table.shape[0], totals.numel())
        key = "mla.rows", b, table.shape[1]
        if key not in self.buffers:
            i32 = dict(dtype=torch.int32, device=self.device)
            self.buffers[key] = (
                torch.zeros((b, table.shape[1]), **i32),  # (mla.rows: entries past
                torch.empty((b,), **i32),  # a row's prefix keep valid pages)
                torch.empty((b,), **i32),
            )
        rows, box = self.buffers[key], self.dcp_box
        kernel = compile_rows(step.q, b, box.size, box.rank, box.interleave)
        kernel(
            dynamic_view(table, 4),
            dynamic_view(totals, 4),
            dynamic_view(rows[0], 4),
            *(to_cute(t, 4) for t in rows[1:]),
            Int32(requests),
            current_stream(self.device),
        )
        self.rows_meta[b] = rows

    def fill_fold_pad(self, step, b, q):
        """KDA_FOLD_PAD / KDA_FOLD96_FP32 rows: copy the step's spec slots / accepted
        counts into the padded 8- / 12-request operands, once per KDA cache group's
        metadata, and point each KDA layer of the rows at its group's
        (`Attention.fold_pad_operands`)."""
        groups: dict = {}
        for layer, md in zip(self.layers, step.metadata):
            attention = self.attention.get(layer.layer_idx)
            padded = attention is not None and b in getattr(attention, "fold_pad", ())
            padded = padded or b in getattr(attention, "fold96_rows", ())
            if not padded:
                continue
            attention.fold_pad_operands = None
            slots = getattr(md, "spec_state_indices_tensor", None)
            accepted = getattr(md, "num_accepted_tokens", None)
            if slots is None or accepted is None or q < 2:
                continue
            requests = b // q
            padded_slots = self.buffers[f"kda.fold_pad.slots.{b}"]
            padded_accepted = self.buffers[f"kda.fold_pad.accepted.{b}"]
            key = (slots.data_ptr(), accepted.data_ptr())
            if key not in groups:
                group = groups[key] = len(groups)
                if group >= padded_slots.shape[0]:
                    raise RuntimeError("KDA_FOLD_PAD: more than 8 KDA cache groups")
                if slots.shape[0] < requests or slots.shape[1] < q:
                    raise RuntimeError(
                        f"KDA_FOLD_PAD B{b}: spec slots {tuple(slots.shape)} for "
                        f"{requests} x q{q}"
                    )
                fill_padded(
                    padded_slots[group], padded_accepted[group], slots, accepted,
                    requests, q,
                )  # fmt: skip
            group = groups[key]
            attention.fold_pad_operands = (padded_slots[group], padded_accepted[group])

    def bind_output_sinks(self, hidden, aux) -> bool:
        """Fixed outputs for the captured steps but upstream's `run_wide` ones (and
        the wide-row step's stock-op / row-sharded AttnRes rows): a step of b <= R
        rows writes its normalized rows to `hidden[:b]` and aux stream i to the column
        block i of `aux[:b]` (the AttnRes stores take the row pitch), instead of fresh
        tensors that the CUDA graph runner then copies into its persistent outputs.
        The runner's persistent outputs (`graph_output_buffers`) and the drafter's
        staged context rows are these buffers. False: not taken."""
        width = len(self.aux_layers) * 7168
        if not self.aux_layers or aux.dim() != 2 or aux.shape[1] != width:
            return False
        if aux.stride(1) != 1 or hidden.shape != (aux.shape[0], 7168):
            return False
        if not hidden.is_contiguous() or hidden.dtype != aux.dtype:
            return False
        self.output_sinks = hidden, aux
        return True

    def sink_buffers(self, b):
        """(out, aux_out) views of the output sinks for a captured b-row step of
        `run`, or None (no sinks, not capturing, or more rows than they hold)."""
        sinks = self.output_sinks
        if sinks is None or not torch.cuda.is_current_stream_capturing():
            return None
        hidden, aux = sinks
        # (the stock-op / row-sharded AttnRes rows store compact rows of their own)
        if b > hidden.shape[0] or b in self.stock_attn_res or b in self.sharded:
            return None
        count = len(self.aux_layers)
        return hidden[:b], [aux[:b, i * 7168 : (i + 1) * 7168] for i in range(count)]

    def run_wide(self, step, input_ids, inputs_embeds):
        """A wide step: the stock decoder layer loop (KimiLinearModel.forward without
        pipeline or sequence parallelism: AttnRes, o_proj + all-reduce, MoE / dense
        MLP), with the attention layers whose kind serves this many rows running the
        specialized input projection and core instead of the stock module's."""
        backbone = self.backbone
        x = inputs_embeds
        if x is None:
            x = backbone.embed_input_ids(input_ids)
        b, q, slots, positions = x.shape[0], step.q, step.slot_mapping, step.positions
        aux = [x] if backbone.start_layer in self.aux_layers else []
        residual = x.new_empty(b, backbone.num_attn_res_blocks, x.shape[1])
        prefix_sum, hidden = x, None
        for layer, md in zip(self.layers, step.metadata):
            hidden, prefix_sum, residual = layer._pre_attn_norm(
                hidden, residual, prefix_sum
            )
            attention = self.attention.get(layer.layer_idx)
            if attention is not None and b in attention.wide:
                caches = caches_of(layer.self_attn)
                hidden = attention.run_wide(hidden, caches, md, slots, q)
            else:
                hidden = layer._run_self_attn(positions, hidden)
            hidden, prefix_sum, residual = layer._post_attn_norm(
                hidden, residual, prefix_sum
            )
            # moe.wide for the rows it prepared (65-WIDE_ROWS); dense MLP and any
            # other wide rows (a step cap below 64): stock.
            moe = self.wide_moe.get(layer.layer_idx)
            if moe is not None and moe.serves(b):
                hidden = moe.run(hidden)
            else:
                hidden = layer.mlp(hidden)
            if layer.layer_idx + 1 in self.aux_layers:
                aux.append(
                    backbone._capture_aux_hidden_stream(
                        layer.layer_idx, prefix_sum, hidden, residual
                    )
                )
        final = backbone.output_attn_res_norm
        hidden = attn_res(
            prefix_sum,
            hidden,
            residual,
            final.weight,
            backbone.output_attn_res_proj.weight.squeeze(0),
            None,
            num_blocks=backbone.num_attn_res_blocks,
            block_write_idx=-1,
            eps=final.variance_epsilon,
            output_norm_eps=0.0,
        )
        return self.normalize((hidden, aux) if aux else hidden)

    def normalize(self, output):
        """A stock step's output with the backbone's final norm applied, as the
        specialized decode's last AttnRes applies it; the aux streams stay pre-norm.

        Runs in chunks of at most 255 rows: the stock RMSNorm kernel reduces with
        1024-thread blocks below 256 rows and 256-thread blocks above, so chunking keeps
        the reduction order `compute_logits` uses for the few sampled rows, and
        prefill logits match stock.
        """
        hidden, aux = output if isinstance(output, tuple) else (output, None)
        norm = self.backbone.norm
        if hidden.ndim == 2 and hidden.shape[0] >= 256:
            chunks = range(0, hidden.shape[0], 255)
            hidden = torch.cat([norm(hidden[i : i + 255], None) for i in chunks])
        else:
            hidden = norm(hidden, None)
        return hidden if aux is None else (hidden, aux)
