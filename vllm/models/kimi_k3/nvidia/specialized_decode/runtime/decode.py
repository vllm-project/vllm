# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The specialized decode executor over the stock Kimi K3 backbone: one routing
decision per step, then every layer's prepared providers in one loop."""

import os
from functools import partial
from typing import Any, NamedTuple

import torch

import vllm.envs as envs
from vllm.config import CUDAGraphMode, get_current_vllm_config
from vllm.distributed import get_tp_group
from vllm.distributed import tensor_model_parallel_all_reduce as all_reduce
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up

from ... import nvfp4_view
from ...ops import attn_res
from ..cutedsl.attn_res.prepared import (
    PreparedAttnRes,
    statistics_blocks,
    statistics_rows,
)
from ..cutedsl.common.embedding import PreparedEmbedding, replicate_embedding
from ..cutedsl.common.policy import STEP_CAP, W112
from ..cutedsl.common.twoshot import TwoShot
from ..cutedsl.kda.prepared import PreparedKda
from ..cutedsl.moe.dense import PreparedDenseMLP
from ..cutedsl.moe.experts_runtime import PersistentExperts
from ..cutedsl.moe.front import SharedFront
from ..cutedsl.moe.prepared import MoEScratch, PreparedMoE
from ..cutedsl.moe.small_batch import chain as small_batch_chain
from ..cutedsl.moe.tail_runtime import MoeTailBox, PreparedTail, tail_contract
from ..cutedsl.moe.wide import WideMoE, WideScratch, wide_batches
from ..cutedsl.oproj.prepared import OprojMailbox
from ..recoverssm.state import install_layers as install_recoverssm_layers
from ..recoverssm.state import install_model_state as install_recoverssm_model_state
from .logits_gather import install_logits_gather
from .prefetch import NoPrefetch, PrefetchController
from .providers import (
    ATTENTION_MAX,
    BATCHES,
    PREPARED_MAX,
    WIDE_ROWS,
    Attention,
    attention_kind,
    pack_dsa_projection,
    pack_front,
    step_cap,
    wide_caps,
)

logger = init_logger(__name__)
_EAGER_PLAN = os.environ.get("K31_EAGER_PLAN") == "1"

# The attention layer kinds of the wide-step caps.
WIDE = sorted({*(kind for kind, _ in WIDE_ROWS), "kda"})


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


def caches_of(attention):
    cache = getattr(attention_layer(attention), "kv_cache", ())
    return [cache] if isinstance(cache, torch.Tensor) else list(cache)


def nvfp4_routed(decoders, quant_config) -> bool:
    """Whether the MoE layers among `decoders` hold NVFP4 routed experts, as the
    checkpoint's quant config lists them (ModelOpt mixed precision). The
    prepared steps' routed engine is MXFP4-only, so an NVFP4 checkpoint takes no
    prepared steps and decodes through the wide steps (the stock routed experts)
    alone. MegaMoE experts (DEP and hybrid EP) serve NVFP4 themselves: False.
    Not the scale dtype: MXFP4 backends may store UE8M0 scales as E4M3 views."""
    resolve = getattr(quant_config, "_resolve_quant_algo", None)
    for d in decoders:
        if resolve is not None and getattr(d, "is_moe_layer", False):
            routed = getattr(d.mlp.experts, "routed_experts", None)
            return routed is not None and resolve(routed.layer_name) == "NVFP4"
    return False


# Linears whose weights the specialized decode reads itself, not through the stock
# layer: the attention input projections, the MoE router and latent projections.
DIRECT_LINEARS = frozenset(
    {
        "fused_qkv_a_proj",
        "g_proj",
        "wkv_index",
        "in_proj_qkvgfab",
        "fused_qkv_a_g_proj",
        "gate",
        "routed_expert_down_proj",
        "routed_expert_up_proj",
    }
)


def fp8_direct_linears(decoders) -> list[str]:
    """The linears among `decoders` that the specialized decode reads itself but
    that hold FP8 weights (an NVFP4 checkpoint's MXFP8 dense layers): its kernels
    take BF16 weights."""
    return [
        f"layers.{d.layer_idx}.{name}"
        for d in decoders
        for name, module in d.named_modules()
        if name.rsplit(".", 1)[-1] in DIRECT_LINEARS
        and getattr(getattr(module, "weight", None), "dtype", None)
        == torch.float8_e4m3fn
    ]


class SpecializedDecode:
    """Built once the weights are loaded; owns every prepared provider, the
    mailboxes and the decode buffers. Reads the backbone, never modifies it (but
    for the deferred RecoverSSM's per-instance KDA verify, `recoverssm.state`)."""

    attention: dict[int, Any]
    feed_forward: dict[int, Any]
    wide_moe: dict[int, Any]

    def __init__(self, backbone, config):
        # The deferred RecoverSSM's KDA layers, before any provider reads them.
        install_recoverssm_layers(
            backbone.layers[backbone.start_layer : backbone.end_layer]
        )
        self.backbone, self.buffers = backbone, {}
        self.stem_cache = None
        self.kv_prepared = False  # prepare_kv for the bound KV cache
        self.cache_config = get_current_vllm_config().cache_config
        q = config.q
        # Verify steps decode q tokens per request at M = requests * q tokens; FULL
        # verify graphs round each capture size up to whole requests.
        rounded = {round_up(s, q) for s in config.capture_sizes}
        # W112: TP8 verify steps up to STEP_CAP rows also take the full step
        # (`providers.step_cap`); the layers' attention kinds bound it.
        limit, present = PREPARED_MAX, None
        parallel = get_current_vllm_config().parallel_config
        self.single_replica = (
            parallel.data_parallel_size == parallel.pipeline_parallel_size == 1
        )
        if W112 and not parallel.enable_expert_parallel:
            decoders = backbone.layers[backbone.start_layer : backbone.end_layer]
            present = {attention_kind(d.self_attn) for d in decoders}
            limit = STEP_CAP
        verify = {m for m in rounded if m <= limit}
        # Steps up to the model's specialized-vs-stock crossover (wider: stock).
        cap = step_cap(config.dsa, config.dcp > 1, get_tp_group().world_size, present)
        cap = min(cap, limit)
        # TP32 (k31-gb300 TP32-D): the MoE tail exists at 32 sources for published
        # 5-8 row steps only (FastTail7 tp=32), so TP32 prepares the C1 verify step
        # (one request, q <= 8) and runs every wider step stock (no wide steps).
        tp32 = get_tp_group().world_size == 32
        if tp32:
            cap = min(cap, 8)
        # NVFP4 checkpoints: no prepared steps, since their routed engine is
        # MXFP4-only (the wide steps serve them).
        stage = backbone.layers[backbone.start_layer : backbone.end_layer]
        self.nvfp4 = nvfp4_routed(stage, get_current_vllm_config().quant_config)
        if self.nvfp4:
            fp8 = fp8_direct_linears(stage)
            if fp8:
                raise ValueError(
                    f"NVFP4 checkpoint: the specialized decode reads {len(fp8)} "
                    f"linears as BF16 weights, but they hold FP8 ones (e.g. "
                    f"{', '.join(fp8[:3])}). Load the MXFP8 linears as BF16, e.g. "
                    '--kernel-config \'{"linear_backend_per_quant": '
                    '{"mxfp8": "emulation"}}\' (dequantized once at load).'
                )
            cap = 0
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
        self.wide_cap = wide_caps(config.dcp > 1, recoverssm)
        kinds = ("kda", "mla", "dsa") if config.dsa else ("kda", "mla")
        widest = max(self.wide_cap[kind] for kind in kinds)
        wide = {m for m in rounded if q > 1 and cap < m <= min(widest, ATTENTION_MAX)}
        # K31_TP32_WIDE=1 (opt-in, default off): TP32 keeps the wide
        # steps (cap < rows <= the kinds' crossover): the stock layer loop with each
        # attention layer's input projection and core specialized, MoE stock.
        if tp32 and os.environ.get("K31_TP32_WIDE", "0") != "1":
            wide = set()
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

        layers = backbone.layers[backbone.start_layer : backbone.end_layer]
        self.layers = layers = tuple(layers)
        # DEP (TP1 attention per DP rank, EP MoE): the stock layer loop with the
        # TP1-specialized attention layers (runtime.dep), every step a wide one.
        self.dep = self.tp == 1
        self.hybrid, self.prefetch = None, NoPrefetch()
        if self.dep:
            self.build_dep(rounded)
            return
        # Hybrid (TP-G attention groups + EP MoE over every rank): runtime.hybrid.
        if get_current_vllm_config().parallel_config.enable_expert_parallel:
            from .hybrid import HybridStep

            self.hybrid = HybridStep(self, rounded)
            return
        self.build_providers()
        # A speculative deployment can still capture plain q=1 graphs at
        # the same row count. Keep those on the original MoE schedule.
        self.verify6 = self.feed_forward
        self.direct_mlps = {}
        if (
            self.tp == self.dcp == 8
            and self.q == 6
            and self.single_replica
            and config.dsa
            and not nvfp4_view.enabled(backbone.config)
            and current_platform.is_device_capability((10, 3), self.device.index)
        ):
            self.verify6 = self.feed_forward.copy()
            for index, moe in self.feed_forward.items():
                if isinstance(moe, PreparedMoE):
                    if 6 in self.batches:
                        self.verify6[index] = moe.single_verify()
            for rows in (12, 18, 24, 30):
                if rows not in self.batches:
                    continue
                providers = self.feed_forward.copy()
                for index, moe in self.feed_forward.items():
                    if isinstance(moe, PreparedMoE):
                        providers[index] = moe.direct_verify(rows)
                self.direct_mlps[rows] = providers
            projection_rows = {12, 18, 24, 30, 36, 42}.intersection(self.batches)
            if projection_rows:
                for attention in self.attention.values():
                    attention.prepare_verify_projection(projection_rows)
        self.verify16 = self.feed_forward
        self.verify_mlps = {}
        if (
            self.tp == self.dcp == 16
            and self.q == 8
            and 8 in self.batches
            and 16 in self.batches
            and self.single_replica
            and config.dsa
            and not nvfp4_view.enabled(backbone.config)
            and current_platform.is_device_capability((10, 3), self.device.index)
        ):
            self.verify16 = self._verify_providers(16)
        self.embedding = PreparedEmbedding(
            backbone.embed_tokens, self.tp, self.rank, replicate=replicate_embedding()
        )
        self.before = {
            d.layer_idx: PreparedAttnRes.for_target(d, has_delta=d is not layers[0])
            for d in layers
        }
        # The final AttnRes also applies the backbone's final norm.
        self.final = PreparedAttnRes.for_target(backbone, final=True)
        # The next (or final) AttnRes consumes each MoE output from its MoE tail output
        # row.
        self.fused_before = {}
        followers = [self.before[f.layer_idx] for f in layers[1:]] + [self.final]
        for layer, consumer in zip(layers, followers):
            moe = self.feed_forward[layer.layer_idx]
            if isinstance(moe, PreparedMoE):
                consumer.bind_ring(moe.tail.tail_box.out.buffer)
                self.fused_before[layer.layer_idx] = consumer
        # The AttnRes entering each aux layer (or the final one) also stores the
        # updated prefix: the stock aux stream (prefix sum plus the last MLP output).
        self.aux_layers = tuple(backbone.aux_hidden_state_layers)
        end = layers[-1].layer_idx + 1
        for index in self.aux_layers:
            (self.final if index == end else self.before[index]).bind_aux()
        self.bind_statistics_ahead(layers)
        empty = partial(torch.empty, device=self.device, dtype=torch.bfloat16)
        rows = max((PREPARED_MAX, *self.batches))
        self.hidden = (empty((rows, 7168)), empty((rows, 7168)))
        self.prefix = empty((rows, 7168))
        self.blocks = empty((rows, backbone.num_attn_res_blocks, 7168))
        if self.tp == self.dcp == 8 and self.q == 6 and self.single_replica:
            from .stem_cache import prepare

            cfg = get_current_vllm_config()
            self.stem_cache = prepare(self, cfg)
            if self.stem_cache is not None:
                from .moon_kda import prepare as prepare_moon

                self.stem_cache.moon = prepare_moon(self, cfg, PreparedMoE)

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
        from ..cutedsl.gemm.k7 import dep_gemms
        from .dep import (
            DEP_KINDS,
            DEP_ROWS,
            DepAttention,
            DepKda,
            DepMoe,
            dep_moe_supported,
            pack_router_latent,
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
        from . import dep_genphase, node_tp

        # KDA in_proj column-parallel over each node's DP ranks on a P/D decode
        # instance (collective; before the KDA providers), else None.
        node = node_tp.build(self)
        genphase = dep_genphase.supported(self)
        side = None  # the DEP MoE layers' side stream (one per rank)
        # The GEMMs prepared here take the DEP split-K engine tables (k7).
        with dep_gemms():
            for layer in self.layers:
                kind = attention_kind(layer.self_attn)
                if kind in DEP_KINDS:
                    self.attention[layer.layer_idx] = providers[kind](layer, self)
                if layer.is_moe_layer and dep_moe_supported(layer.mlp):
                    side = side or torch.cuda.Stream()
                    if genphase:  # before `moe` takes the two weights
                        pack_router_latent(layer.mlp)
                    moe = DepMoe(layer.mlp, self.wide, side)
                    self.wide_moe[layer.layer_idx] = moe
            if genphase:
                dep_genphase.install(self)
        # --- node exchanges ---------------------------------------
        # TP4-BUILD K31_D_NODE_TP4: node-TP4 MLA in / o + L0 MLP (None: off);
        # DEC-K2 K31_DECK2_R2DX: R2d exchanges fused into the KDA AttnRes
        # (None: off). Both collective, after the providers.
        from . import deck2, node_tp4d

        self.tp4d = node_tp4d.build(self)
        self.deck2 = deck2.build(self)
        # --- end --------------------------------------------------
        if node is not None:  # every provider built: drop the full in_proj weights
            node_tp.free_full_weights(self)
            # R2d K31_MKDEP_R2D_OFREE (default on with
            # K31_MKDEP_R2D=1): drop the full KDA o_proj weights (no-op otherwise)
            from . import r2d

            r2d.free_oproj(self)
        if node_tp4d.FREE:  # K31_D_NODE_TP4=free: drop the full MLA / L0 weights
            node_tp4d.free_full_weights(self)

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
        packed = {
            d.layer_idx: pack_front(d.mlp, rank, tp) for d in layers if d.is_moe_layer
        }
        for d in layers:  # before the prefetch tables take the weight addresses
            if attention_kind(d.self_attn) == "dsa":
                pack_dsa_projection(d.self_attn)
        self.packed = packed
        prefetch = self.prefetch = PrefetchController(self, layers, packed)
        nvwide = self.nvfp4
        # NVFP4 checkpoints: no prepared steps; the prepared MoE scratch is unused.
        state = self.moe_state = MoEScratch(tp, device, batches or (1,))
        mailbox, tail_box, moe_layers = (
            OprojMailbox(*owner),
            MoeTailBox(*owner),
            list(packed),
        )
        twoshot = TwoShot(*owner, cap=STEP_CAP)
        front_box = OprojMailbox(*owner, (1, STEP_CAP, 3584 + 2 * 896))
        small_batch = small_batch_chain.SmallBatchBox(*owner)
        self.attention = {}
        self.feed_forward = {}
        # Wide steps' MoE layers (moe.wide), sharing one scratch.
        self.wide_moe = {}
        wide = wide_batches(self.wide)
        wide_state = WideScratch(tp, device, wide) if wide else None
        for layer in layers:
            index, module = layer.layer_idx, layer.mlp
            boxes = (mailbox, small_batch, twoshot)
            kind = attention_kind(layer.self_attn)
            if not nvwide or (*batches, *self.wide_batches(kind)):
                # NVFP4 checkpoints: kinds with no specialized rows run stock.
                self.attention[index] = Attention(layer, self, prefetch, *boxes)
            if not layer.is_moe_layer:
                reduce = all_reduce if module.down_proj.reduce_results else None
                self.feed_forward[index] = PreparedDenseMLP(module, batches, reduce)
                continue
            if nvwide:
                # No MXFP4 engine: wide trtllm plans (stock routed experts), else stock.
                self.feed_forward[index] = None
                if wide_state is not None:
                    self.wide_moe[index] = WideMoE(
                        module,
                        None,
                        wide_state,
                        beta,
                        linear_beta,
                        packed=packed[index],
                    )
                continue
            args = (module, packed[index], front_box, state.front, batches, beta)
            shared = dict(plan=state.plan, counters=state.shared, q=self.q)
            if state.wide_experts is not None:  # W112 rows past PREPARED_MAX
                shared.update(listed=state.wide_experts)
            front = SharedFront(*args, linear_beta, **shared)
            routed = module.experts.routed_experts
            w13, w2 = (
                w.view(torch.uint8) for w in (routed.w13_weight, routed.w2_weight)
            )
            weights = w13, routed.w13_weight_scale, w2, routed.w2_weight_scale
            experts = PersistentExperts(*weights, beta=beta, linear_beta=linear_beta)
            # TP32-HANG: the experts' latent publish slot follows the decode's TP (TP32 on 512-row weights runs
            # the TP16 engine); read by experts_runtime_tp16, ignored elsewhere.
            experts.world = self.tp
            norm = module.routed_expert_norm.weight
            up = module.routed_expert_up_proj.weight
            op = getattr(module.experts, "_k3_latent_moe_tail_op", None)
            if op is None:  # TP32: the stock latent-tail op exists at TP 8/16 only
                eps = module.routed_expert_norm.variance_epsilon
                op = tail_contract(self.tp, self.rank, eps)
            placement = tail_box, moe_layers.index(index), len(moe_layers)
            tail = PreparedTail(op, norm, up, batches, placement, dcp=self.dcp)
            moe = PreparedMoE(
                front, experts, tail, state, prefetch=prefetch, layer_idx=index
            )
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

    def bind_model_state(self, state):
        """Install the runner-state side of the deferred RecoverSSM on the model
        runner state (`recoverssm.state.install_model_state`), and the TP
        specialized decode's target logits gather (`logits_gather`)."""
        install_recoverssm_model_state(state)
        model = getattr(state, "language_model", None)
        if model is not None and not self.dep:
            # The hybrid (DP x TP-G groups) gathers over its TP group too (HDO-LG).
            install_logits_gather(
                model,
                self.group,
                self.tp,
                self.rank,
                self.device,
                self.dcp,
                hybrid=self.hybrid is not None,
            )

    @torch.no_grad()
    def process_weights_after_loading(self):
        """After a weight reload: re-derive, in place, the copies built from the
        weights. Everything else reads the backbone's tensors directly, which a
        reload refills at the same addresses."""
        if getattr(self, "stem_cache", None) is not None:
            self.stem_cache.invalidate()
        if getattr(self, "embedding", None) is not None:
            self.embedding.refresh()  # K31_EMB_REPL: the replicated table is a copy
        for layer in self.layers:
            if layer.is_moe_layer:
                if hasattr(layer.mlp.experts, "_k31_fold_e4_w13"):
                    layer.mlp.experts._k31_refresh_fold_e4()
                fresh = pack_front(layer.mlp, self.rank, self.tp)
                self.packed[layer.layer_idx].copy_(fresh)
            else:
                self.feed_forward[layer.layer_idx].process_weights_after_loading(
                    layer.mlp
                )
            if layer.layer_idx not in self.attention:
                continue  # NVFP4 checkpoints: this attention kind runs stock
            core = self.attention[layer.layer_idx].core
            # KDA keeps derived copies; MLA reads the backbone's tensors
            if isinstance(core, PreparedKda):
                core.process_weights_after_loading(layer.self_attn)
                panel = getattr(self.attention[layer.layer_idx], "panel", None)
                if panel is not None:
                    panel.refresh()

    def _verify_providers(self, rows, *, pair_index=False):
        providers = self.feed_forward.copy()
        for layer in self.layers:
            i = layer.layer_idx
            moe = providers[i]
            if isinstance(moe, PreparedMoE):
                providers[i] = moe.claimed_verify(
                    rows, layer.mlp.moe_renormalize, pair_index=pair_index
                )
        return providers

    def _prepare_verify_experts(self):
        """Install the three schedules together on a real TP16 KV binding."""
        from ..cutedsl.moe.front import STEP_CAP

        # Allocate the vote before compiling so an optional JIT failure can
        # fall back without leaving peers waiting for a different schedule.
        ready = torch.zeros(1, dtype=torch.int32, device=self.device)
        candidates = {}
        widths = (16, 24, 32) if self.q == 8 else (24,)
        if STEP_CAP == 64 and (self.q == 6 or self.verify16 is not self.feed_forward):
            try:
                for b in widths:
                    table = self._verify_providers(b, pair_index=b == 16)
                    native = self.feed_forward
                    if sum(table[i] is not native[i] for i in table) != 92:
                        break
                    candidates[b] = table
                if len(candidates) == len(widths):
                    ready.fill_(1)
            except Exception as exc:
                logger.warning_once("TP16 verify experts unavailable: %s", exc)
        dist = torch.distributed
        dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=self.group)
        if ready.item():
            self.verify_mlps = candidates

    def prepare_kv(self):
        """Compile each layer's cores for its bound KV cache layout. The memory
        profiling's throwaway cache is left unprepared (its compiles would all be
        thrown away: every KV-dependent kernel is specialized to its cache's block
        count), so its steps run the stock forward; the worker records the real
        cache's block count before binding it, the profiling one only after."""
        if not self.dep and self.hybrid is None:
            self.verify_mlps = {16: self.verify16}
        self.kv_prepared = False
        if self.cache_config.num_gpu_blocks is None:  # the profiling cache
            return
        for layer in self.layers:
            attention = self.attention.get(layer.layer_idx)
            if attention is not None:  # DEP: the specialized kinds only
                attention.prepare_layout(caches_of(layer.self_attn))
        if self.hybrid is not None:
            self.hybrid.prepare_replay(caches_of)
            from ..cutedsl.kda.prepared import prepare_hybrid_scans
            from .qout import bind_outputs

            prepare_hybrid_scans(self)
            bind_outputs(self)
            self.hybrid.prepare_direct_pre()
            self.hybrid.prepare_columns()
        verify = self.q == 8 or (self.q == 6 and envs.VLLM_KIMI_K3_TP16_WIDE_VERIFY)
        if self.tp == self.dcp == 16 and verify and self.hybrid is None:
            # Agree once, after the real cache layout is bound and before capture.
            from ..cutedsl.dsa.sparse_dcp_tp16 import prepare_pair
            from ..cutedsl.dsa.verify_merge import prepare_verify_merge

            prepare_pair(self, caches_of)
            if prepare_verify_merge(self):
                self._prepare_verify_experts()
        self.kv_prepared = True

    def embed_input_ids(self, ids):
        rows = ids.shape[0] if ids.ndim == 1 and ids.is_contiguous() else 0
        if self.dep or self.hybrid or not 1 <= rows <= PREPARED_MAX:
            return self.backbone.embed_input_ids(ids)
        table = self.backbone.embed_tokens.weight
        return self.embedding.run(ids, table.new_empty((ids.shape[0], table.shape[1])))

    def plan(self, positions, intermediate_tensors):
        """This step's decode plan, or None to run the stock forward instead.

        Steps that run the stock forward:
        - pipeline-parallel stage inputs (`intermediate_tensors`);
        - token counts without prepared providers (not in `batches`, and not a
          wide verify step: q > 1 and in `wide`, the rows past the step cap
          that some attention layer kind's projection and core take, run_wide);
        - steps before `prepare_kv` bound the KV cache (the memory profiling's
          cache is never prepared);
        - steps outside a CUDA graph capture (profiling, warmup and the warmup run
          before each capture), so every stock kernel runs before its capture;
        - PIECEWISE steps, keyed by token count alone and so captured as stock;
        - steps with prompt rows (prefills, chunked prefills, fresh prompts);
        - speculative steps whose requests do not all verify q tokens (partial
          drafts, verify rows mixed with plain decode rows).

        Every predicate is the same on all TP ranks: the mailboxes of the specialized
        decode need every rank to take the same path.
        """
        b = positions.shape[0]
        wide = b in self.wide
        if intermediate_tensors is not None or not (b in self.batches or wide):
            return None
        if not self.kv_prepared:  # KV cache not prepared (memory profiling)
            return None
        # K31_EAGER_PLAN=1 (diagnostic only, k31-gb300 TP32-D): eager steps take the
        # plan too, so CUDA_LAUNCH_BLOCKING names a faulting prepared kernel.
        if not torch.cuda.is_current_stream_capturing() and not _EAGER_PLAN:
            return None
        if not is_forward_context_available():
            return None
        context = get_forward_context()
        if context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
            return None
        by_layer = context.attn_metadata
        rows: list[Any] = list(by_layer.values()) if isinstance(by_layer, dict) else []
        q = self.q if any(getattr(md, "num_spec_decodes", 0) for md in rows) else 1
        # Wide steps verify (TP8 / TP16); DEP steps also decode one token each.
        if b % q or (wide and q == 1 and not self.dep):
            return None
        if q == 1 and b > PREPARED_MAX and not wide:  # W112: verify steps only
            return None
        metadata = [decode_metadata(d.self_attn, context, q, b) for d in self.layers]
        if any(md is None for md in metadata):
            return None
        return Step(q, metadata, context.slot_mapping, wide, positions)

    def run(self, step, input_ids, inputs_embeds):
        """Normalized hidden states (and the aux streams) of a planned step."""
        if self.hybrid is not None:
            return self.hybrid.run(step, input_ids, inputs_embeds)
        if step.wide:
            return self.run_wide(step, input_ids, inputs_embeds)
        use_lookup = self.stem_cache is not None and self.stem_cache.select(
            self, step, input_ids, inputs_embeds
        )
        x = inputs_embeds
        if use_lookup:
            # Shape and allocation order only. No downstream consumer reads x.
            x = self.prefix.new_empty((input_ids.shape[0], 7168))
        elif x is None:
            x = self.embed_input_ids(input_ids)
        out = torch.empty_like(x)
        # The stock aux streams: the AttnRes prefix entering each aux layer.
        aux_out = [torch.empty_like(x) for _ in self.aux_layers]
        aux = dict(zip(self.aux_layers, aux_out))
        b, q, slots = x.shape[0], step.q, step.slot_mapping
        mlps = self.feed_forward
        if q == 8:
            mlps = self.verify_mlps.get(b, mlps)
        elif q == b == 6:
            mlps = self.verify6
        elif q == 6:
            mlps = self.direct_mlps.get(b) or self.verify_mlps.get(b, mlps)
        prefix, blocks = self.prefix[:b], self.blocks[:b]
        first, second = self.hidden[0][:b], self.hidden[1][:b]
        if q == 6 and b in (6, 12, 18, 24, 30, 36, 42, 48) and self.tp == self.dcp == 8:
            from ..cutedsl.kda import prepared as kda
            from ..cutedsl.kda.commit import ready_for_taps
            from .lazy_gate import plan

            normal = (
                not kda._FUSE_AB[0]
                and not kda._HYB_AB[0]
                and os.environ.get("K31_KDA_FLUSHWAIT", "1") != "0"
                and os.environ.get("K31_KDA_REC4", "2") == "2"
                and os.environ.get("K31_KDA_ABL", "0") == "0"
            )
            plan(
                self,
                step,
                b,
                caches_of,
                ready_for_taps,
                PreparedKda,
                normal,
                lambda pending: pending.new_empty((b // q,)),
                torch.cuda.is_current_stream_capturing(),
            )
        hidden, pre_ready = x, False
        for layer, md in zip(self.layers, step.metadata):
            index, caches = layer.layer_idx, caches_of(layer.self_attn)
            if use_lookup and index == 0:
                self.stem_cache.run(
                    self, input_ids, second, prefix, blocks, aux.get(0), caches, md, slots
                )
            else:
                if not pre_ready:
                    self.before[index].run(hidden, prefix, blocks, first, aux.get(index))
                self.attention[index].run(
                    first, second, prefix, blocks, caches, md, slots, q
                )
            consumer = self.fused_before.get(index)
            pre_ready = consumer is not None
            if consumer is not None:
                target = out if consumer is self.final else first
                stream = aux.get(index + 1)
                consume = partial(consumer.run_ring, prefix, blocks, aux=stream)
                hidden = mlps[index].run(second, target, consume=consume)
            else:
                hidden = mlps[index].run(second, first)
                first, second = second, first
        if not pre_ready:
            self.final.run(hidden, prefix, blocks, out, aux.get(index + 1))
        self.prefetch.join()
        self.moe_state.join()
        return (out, aux_out) if aux_out else out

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
        xk2 = getattr(self, "deck2", None)  # DEC-K2 (None: off)
        tp4d = getattr(self, "tp4d", None)  # TP4-BUILD (None: off)
        for layer, md in zip(self.layers, step.metadata):
            attention = self.attention.get(layer.layer_idx)
            r2d = getattr(attention, "r2d", None) if xk2 is not None else None
            if r2d is not None and not (xk2.pub_on and r2d.serves(b, q)):
                r2d = None
            if r2d is not None:
                # DEC-K2 PUB: AttnRes -> MXFP8 codes in every node member's
                # shard-GEMM operand; R2d reads them, not `hidden`.
                xk2.pre(layer, r2d.node.slot[r2d.site], hidden, residual, prefix_sum, b)
                hidden = _deck2_marker(b, prefix_sum)
                hidden._deck2_pub = xk2
            else:
                hidden, prefix_sum, residual = layer._pre_attn_norm(
                    hidden, residual, prefix_sum
                )
            if attention is not None and b in attention.wide:
                caches = caches_of(layer.self_attn)
                hidden = attention.run_wide(hidden, caches, md, slots, q)
            else:
                hidden = layer._run_self_attn(positions, hidden)
            mbx = getattr(hidden, "_deck2_mbx", None)
            if mbx is not None:
                # DEC-K2 MBX: the attention output is still in the R2d reduce mailbox
                hidden, prefix_sum = mbx[0].post(
                    layer, mbx[1], hidden, residual, prefix_sum
                )
            else:
                hidden, prefix_sum, residual = layer._post_attn_norm(
                    hidden, residual, prefix_sum
                )
            # moe.wide for the rows it prepared (65-WIDE_ROWS); dense MLP and any
            # other wide rows (a step cap below 64): stock.
            moe = self.wide_moe.get(layer.layer_idx)
            tp4 = tp4d.dense.get(layer.layer_idx) if tp4d is not None else None
            if tp4 is not None and tp4.serves(b):  # TP4-BUILD: node-TP4 L0 MLP
                hidden = tp4.run(hidden)
            elif moe is not None and moe.serves(b):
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
        self.prefetch.join()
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


# DEC-K2
_DECK2_MARKERS: dict = {}


def _deck2_marker(b, like):
    """DEC-K2 PUB: a stand-in [b, 7168] for the pre-attention AttnRes output R2d no
    longer reads (never written)."""
    m = _DECK2_MARKERS.get(b)
    if m is None:
        m = _DECK2_MARKERS[b] = like.new_empty((b, like.shape[-1]))
    return m.view(m.shape)
