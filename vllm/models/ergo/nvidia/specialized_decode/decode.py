# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Ergo specialized decode executor over the stock backbone: uniform
decode at TP8 with EP or TP experts. Each request verifies one token
plus its drafts. The graph token count is requests times tokens per request.

    attention  the fused QKV (one tcgen05 launch: wqkv GEMM, QK norm + RoPE,
               K/V insert, q into its own buffer), the attention decode (the
               SWA or global kernel where it supports the layer, else stock),
               wo GEMM publishing into the attention mailbox
               (Unpooler through eight rows, then SmallMTcgen05)
    boundary   reduce + post_attention_norm + gated residual + ffn_norm
    FFN        layer 0 runs the dense ReLU² MLP. MoE runs input quantization
               and the shared expert on the aux stream alongside the fused
               router and this rank's routed experts.
    boundary   combine experts + post_ffn_norm + gated residual + the next
               attention_norm (model.norm after the last layer)

With EP, each rank normalizes and weights its local routes. Replicated EP
publishes the shared partial separately on the aux stream. With SP the
publisher waits for that stream and sends both partials to the owner.
With TP experts the owner reduces the routes before normalizing them, and
persistent MoE lets the aux stream send the shared partial before the join.

The FP32 residual stays in the executor buffer. With sequence parallelism
each rank updates only its own rows after layer zero. The boundaries gather
normalized BF16 rows for the next projection.
"""

import functools

import cuda.bindings.driver as cuda
import torch
from cutlass import Int64
from torch import nn

from vllm.config import CUDAGraphMode
from vllm.distributed import get_tp_group
from vllm.distributed.device_communicators.custom_all_reduce import _all_ranks_true
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear import FlashInferCutedslMxfp8LinearKernel
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe import (
    TrtLlmMxfp4Mxfp8ExpertsModular,
)
from vllm.model_executor.layers.fused_moe.utils import fi_moe_largest_bucket
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.kimi_k3.nvidia.specialized_decode.runtime.prefetch import (
    PreparedWeightRanges,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.mailbox import (
    LamportMailbox,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.policy import (
    OPROJ,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.gemm.unpooler import (
    Unpooler,
)
from vllm.platforms import current_platform
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import aux_stream
from vllm.v1.attention.backends.flashinfer import FlashInferTrtllmAPIDecode

from ..moe import ErgoMLP, ErgoMoE
from ..ops import qkv_tcgen05
from ..ops.mxfp8_quant import mxfp8_quantize, uses_shared_mxfp8
from ..ops.routed_moe import (
    EXPERTS,
    TILE,
    TOP_K,
    compiled_moe,
    max_ctas,
    routed_moe,
    supports_persistent_moe,
)
from ..ops.small_m_tcgen05 import SMALL_M_TCGEN05_JIT
from . import DecodeConfig
from . import global_attention as ga
from . import swa_attention as swa
from .boundary import BoundBoundary, FusedBoundary, H
from .routing import MAX_TOKENS, ErgoRouting, compiled_router

logger = init_logger(__name__)

# Fewest rows on which FlashInfer's experts take tile 16 instead of 8, for
# TP-sharded experts (True) and EP. Chosen by full decode steps on B300 and GB300.
WIDE_TILE_FROM_ROWS = {True: 27, False: 36}
# Fewest rows with the residual sharded by token: each rank then updates only
# the rows it owns. EP already overlaps the shared publish with the experts.
SP_FROM_ROWS = {True: 9, False: 24}
# The Unpooler can only multicast, so it never serves a sharded residual.
UNPOOLER_MAX_ROWS = 8
# Shared experts run beside the routed experts, where cuBLAS is faster above
# this many rows.
SHARED_EXPERT_CUBLAS_ABOVE = 16


def layer_metadata(layer: nn.Module, context):
    md = context.attn_metadata
    if isinstance(md, list):
        # Speculative decoding: [0] is the target model's.
        md = md[0] if md else None
    if not isinstance(md, dict):
        return None
    return md.get(layer.attention.attn.layer_name)


def uniform_decode(md, q: int, b: int) -> bool:
    """Whether the step is b // q requests each verifying q tokens."""
    return (
        md is not None
        and not md.num_prefills
        and md.num_decodes * q == md.num_decode_tokens == b
    )


def persistent_moe_supported(ffn: ErgoMoE) -> bool:
    """Whether Ergo's own kernel can run these experts, else FlashInfer's do."""
    routed = ffn.experts.routed_experts
    kernel = getattr(routed.quant_method, "moe_kernel", None)
    return (
        ffn.tp_experts
        and isinstance(
            getattr(kernel, "fused_experts", None), TrtLlmMxfp4Mxfp8ExpertsModular
        )
        # SM107 uses packed A and K64 MMA.
        and not current_platform.is_device_capability(107)
        and supports_persistent_moe(routed.moe_config)
        and uses_shared_mxfp8(ffn)
    )


class Gemm:
    """Decode projection with optional direct publication to a mailbox."""

    def __init__(
        self,
        weight: torch.Tensor,
        mailbox: LamportMailbox | None = None,
        *,
        rows: tuple[int, ...],
        shared_expert: bool = False,
        scatter_rows: tuple[int, ...] = (),
    ) -> None:
        self.weight, self.mailbox = weight, mailbox
        n, k = weight.shape
        self.unpooler = None
        self.scatter_rows = scatter_rows
        self.mailbox_args = None
        self.publisher = None
        max_rows = max(rows, default=0)
        self.cublas_above = SHARED_EXPERT_CUBLAS_ABOVE if shared_expert else max_rows
        rows = tuple(m for m in rows if m <= self.cublas_above)
        key = None
        if mailbox is not None:
            assert mailbox.width == n and max_rows <= mailbox.capacity
            if max_rows > self.cublas_above:
                self.publisher = mailbox.compile_publish()
            small = tuple(m for m in rows if m <= UNPOOLER_MAX_ROWS)
            if small:
                self.unpooler = Unpooler(weight, mailbox, shape=OPROJ, rows=small)
                rows = tuple(m for m in rows if m > UNPOOLER_MAX_ROWS)
            self.mailbox_args = (mailbox.stage_state, Int64(mailbox.multicast))
            key = (mailbox.tp, mailbox.rank, mailbox.capacity)
        self.mailbox_key, self.sms = key, num_compute_units(weight.device.index)
        if scatter_rows:
            assert mailbox is not None
            self.peer_args = (mailbox.stage_state, *map(Int64, mailbox.peers))
            SMALL_M_TCGEN05_JIT.warmup(scatter_rows, n, k, self.sms, key, True)
            rows = tuple(m for m in rows if m not in scatter_rows)
        SMALL_M_TCGEN05_JIT.warmup(rows, n, k, self.sms, key)

    def run(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor | None:
        if x.shape[0] > self.cublas_above:
            torch.mm(x, self.weight.t(), out=out)
            if self.mailbox is None:
                return out
            assert self.publisher is not None
            self.mailbox.publish(self.publisher, out)
            return None
        if self.unpooler is not None and x.shape[0] <= UNPOOLER_MAX_ROWS:
            self.unpooler.run(x, out)
            return None
        result = out if self.mailbox is None else None
        SMALL_M_TCGEN05_JIT(
            x,
            self.weight,
            result,
            self.peer_args if x.shape[0] in self.scatter_rows else self.mailbox_args,
            self.mailbox_key,
            self.sms,
        )
        return result


class QuantizedGemm:
    """A quantized linear (e.g. MXFP8) through its own quant method, the same
    GEMM the stock decode runs, published into `mailbox` if given."""

    def __init__(self, linear: nn.Module, mailbox=None) -> None:
        self.linear, self.mailbox = linear, mailbox
        self.publisher = None if mailbox is None else mailbox.compile_publish()

    def run(
        self, x: torch.Tensor | QuantizedActivation, out: torch.Tensor
    ) -> torch.Tensor | None:
        out = self.linear.quant_method.apply(self.linear, x)
        if self.mailbox is None:
            return out
        self.mailbox.publish(self.publisher, out)
        return None


def gemm(linear: nn.Module, mailbox=None, **kwargs) -> Gemm | QuantizedGemm:
    if isinstance(linear.quant_method, UnquantizedLinearMethod):
        return Gemm(linear.weight, mailbox, **kwargs)
    return QuantizedGemm(linear, mailbox)


class DecodeLayer:
    """One decoder layer's ops, bound at build."""

    def __init__(
        self,
        layer: nn.Module,
        attention_boundary: FusedBoundary,
        ffn_boundary: FusedBoundary,
        next_norm: nn.Module,
        rows: tuple[int, ...],
        sp_rows: tuple[int, ...],
        use_persistent_moe: bool,
    ) -> None:
        attention = layer.attention
        self.attention = attention
        self.wo = gemm(
            attention.wo,
            attention_boundary.mailboxes[0],
            rows=rows,
            scatter_rows=sp_rows,
        )
        eps = layer.post_attention_norm.variance_epsilon
        self.attention_boundary = attention_boundary.bind(
            eps,
            (
                layer.post_attention_norm.weight,
                layer.post_attention_residual.branch_coefficient,
                layer.post_attention_residual.residual_coefficient,
                layer.ffn_norm.weight,
                None,
            ),
            sp_rows=sp_rows,
        )
        ffn = layer.feed_forward
        self.ffn = ffn
        self.moe = isinstance(ffn, ErgoMoE)
        self.prefetch_down = None
        shared_scale = None
        experts = None
        # TP-sharded experts: every rank holds a partial of every route.
        self.tp_experts = isinstance(ffn, ErgoMoE) and ffn.tp_experts
        if self.moe:
            shared = ffn.shared_expert
            if use_persistent_moe:
                self.prefetch_down = PreparedWeightRanges((shared.down_proj.weight,))
            # Only replicated EP publishes directly on the shared stream.
            replicated = ffn_boundary.replicated_ep_rows
            local = tuple(m for m in rows if m not in replicated)
            self.shared_down = {}
            for sizes, box in (
                (local, None),
                (replicated, ffn_boundary.mailboxes[-1]),
            ):
                if sizes:
                    down = gemm(shared.down_proj, box, rows=sizes, shared_expert=True)
                    self.shared_down.update(dict.fromkeys(sizes, down))
            self.shared_up = gemm(shared.up_proj, rows=rows, shared_expert=True)
            # Both projections take FlashInfer's MXFP8 activations: the FFN
            # quantizes them itself, with ReLU² fused into the down's.
            self.shared_mxfp8 = uses_shared_mxfp8(ffn)
            gate = ffn.gate.weight
            if gate.dtype != torch.bfloat16 or gate.shape != (EXPERTS, H):
                raise ValueError(
                    "Ergo specialized decode needs a BF16 [256, 8192] router, got "
                    f"{gate.dtype} {tuple(gate.shape)}"
                )
            shared_scale = ffn.shared_expert_output_norm.scale
            routed = ffn.experts.routed_experts
            self.routed = routed
            self.kernel = routed.quant_method.moe_kernel
            # With one job counter per layer, other kernels always run between
            # two uses.
            self.moe_job_counter = torch.zeros(
                1, dtype=torch.int32, device=routed.w13_weight.device
            )
            if not isinstance(
                self.kernel.fused_experts, TrtLlmMxfp4Mxfp8ExpertsModular
            ):
                raise ValueError(
                    "Ergo specialized decode needs the TRT-LLM MXFP4 experts on "
                    f"MXFP8 inputs, got {type(self.kernel.fused_experts).__name__}"
                )
            local = routed.w13_weight.size(0)
            experts = (
                routed.expert_output_norm_scale,
                0 if self.tp_experts else routed.moe_config.ep_rank * local,
                ffn.eps,
            )
        else:
            assert isinstance(ffn, ErgoMLP)
        self.ffn_boundary: BoundBoundary = ffn_boundary.bind(
            eps,
            (
                layer.post_ffn_norm.weight,
                layer.post_ffn_residual.branch_coefficient,
                layer.post_ffn_residual.residual_coefficient,
                next_norm.weight,
                shared_scale,
            ),
            experts,
            sp_rows=sp_rows,
        )


class SpecializedDecode:
    """Bind the loaded backbone and own the decode buffers and mailboxes."""

    def __init__(
        self,
        backbone: nn.Module,
        config: DecodeConfig,
    ) -> None:
        self.backbone = backbone
        self.tokens_per_request = config.tokens_per_request
        group = get_tp_group()
        self.tp, self.rank = group.world_size, group.rank_in_group
        assert self.tp == config.tp
        self.device = torch.device(current_platform.current_device())
        layers = tuple(backbone.layers)
        self.layers = layers
        self.first_norm = layers[0].attention_norm

        # Every rank must build the same mailboxes, so agree on the experts first.
        # Loading can outlast the all-reduce's timeout; the barrier waits longer.
        group.barrier()
        ffns = [layer.feed_forward for layer in layers]
        self.use_persistent_moe = _all_ranks_true(
            group.cpu_group,
            all(persistent_moe_supported(f) for f in ffns if isinstance(f, ErgoMoE)),
        )
        self.captured_token_counts = config.captured_token_counts
        self.specialized_token_counts = config.specialized_token_counts(
            self.use_persistent_moe
        )
        capacity = max(self.specialized_token_counts)
        # Rows whose residual is sharded by token. Only our own o-proj GEMM can
        # send each row to its owner.
        self.sp_rows = tuple(
            n
            for n in self.specialized_token_counts
            if n >= SP_FROM_ROWS[config.tp_experts]
            and all(
                isinstance(layer.attention.wo.quant_method, UnquantizedLinearMethod)
                for layer in layers
            )
        )

        def buffer(width: int, dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(capacity, width, dtype=dtype, device=self.device)

        self.stream = buffer(H, torch.float32)
        self.attention_input = buffer(H, torch.bfloat16)
        self.ffn_input = buffer(H, torch.bfloat16)
        self.partial = buffer(H, torch.bfloat16)
        self.qkv_unsupported: str | None = "KV cache not prepared"
        self.query = buffer(layers[0].attention.q_size, torch.bfloat16)
        self.attn_out = buffer(layers[0].attention.q_size, torch.bfloat16)
        # Per attention layer: why it runs the stock attention (None: ours).
        self.attn_fallback: dict[str, str | None] = {}
        up = layers[-1].feed_forward.shared_expert.up_proj
        shared = up.output_size_per_partition
        self.shared_up = buffer(shared, torch.bfloat16)
        # The shared expert's down output (aux stream; it publishes itself).
        self.shared_out = buffer(H, torch.bfloat16)
        side_stream = aux_stream()
        assert side_stream is not None
        self.aux_stream = side_stream
        self.forked, self.routed, self.quantized, self.shared_done = (
            torch.cuda.Event(),
            torch.cuda.Event(),
            torch.cuda.Event(),
            torch.cuda.Event(),
        )
        self.topk_ids = torch.zeros(
            MAX_TOKENS, TOP_K, dtype=torch.int32, device=self.device
        )
        self.topk_weights = torch.zeros_like(self.topk_ids, dtype=torch.float32)
        # EP = TP without EPLB places experts in rank order; TP-sharded experts
        # are all local.
        local = EXPERTS if config.tp_experts else EXPERTS // self.tp
        offset = 0 if config.tp_experts else self.rank * local
        wide_from = WIDE_TILE_FROM_ROWS[config.tp_experts]
        warmed = set()
        for ffn in ffns:
            if not isinstance(ffn, ErgoMoE) or not uses_shared_mxfp8(ffn):
                continue
            expert = ffn.shared_expert
            for proj, k, relu2 in (
                (expert.up_proj, H, False),
                (expert.down_proj, shared, True),
            ):
                kernel = proj.quant_method.kernel
                key = (type(kernel), relu2)
                if key in warmed:
                    continue
                warmed.add(key)
                if not isinstance(kernel, FlashInferCutedslMxfp8LinearKernel):
                    mxfp8_quantize(self.ffn_input.new_zeros(1, k), relu2=relu2)
                    continue
                # FlashInfer uses narrow tiles through 8, 16 and 32 rows,
                # then a persistent GEMM. A large warmup misses all three.
                for m in (8, 16, 32, 64):
                    x = self.ffn_input.new_zeros(m, k)
                    q, _, swizzled = mxfp8_quantize(x, relu2=relu2)
                    activation = QuantizedActivation(
                        q, swizzled, x.dtype, x.shape, kMxfp8Dynamic
                    )
                    proj.quant_method.apply(proj, activation)
        if self.use_persistent_moe:
            compiled_moe()

        # Collective: every rank builds the same mailboxes in the same order.
        boundary = functools.partial(
            FusedBoundary,
            group.device_group,
            tp=self.tp,
            rank=self.rank,
            capacity=capacity,
            device=self.device,
        )
        attention_boundary = boundary(parts=1)
        dense_boundary = boundary(parts=1)
        moe_boundary = boundary(
            parts=2,
            tp_experts=config.tp_experts,
            replicated_rows=tuple(
                m for m in self.specialized_token_counts if m not in self.sp_rows
            ),
        )
        route_slots = None
        if self.use_persistent_moe:
            route_slots = moe_boundary.route_slots[: capacity * TOP_K]
        routers: dict[int, ErgoRouting] = {}
        self.routing: dict[int, ErgoRouting] = {}
        for num_tokens in self.specialized_token_counts:
            flashinfer_tile = 16 if num_tokens >= wide_from else 8
            tile = TILE if self.use_persistent_moe else flashinfer_tile
            if tile not in routers:
                routers[tile] = ErgoRouting(
                    offset,
                    local,
                    tile,
                    self.device,
                    route_slots=route_slots,
                    capacity=capacity,
                )
            self.routing[num_tokens] = routers[tile]
            compiled_router(num_tokens, routers[tile].fc2_offset)

        self.decode_layers = tuple(
            DecodeLayer(
                layer,
                attention_boundary,
                moe_boundary
                if isinstance(layer.feed_forward, ErgoMoE)
                else dense_boundary,
                layers[i + 1].attention_norm if i + 1 < len(layers) else backbone.norm,
                self.specialized_token_counts,
                self.sp_rows if i else (),
                self.use_persistent_moe,
            )
            for i, layer in enumerate(layers)
        )
        self.logged: set[str] = set()
        torch.accelerator.synchronize(self.device)
        logger.info(
            "Ergo specialized decode built: TP%d, %d layers, %d tokens per "
            "request, specialized token counts %s, persistent MoE %s, "
            "SP token counts %s",
            self.tp,
            len(layers),
            self.tokens_per_request,
            self.specialized_token_counts,
            self.use_persistent_moe,
            self.sp_rows,
        )

    def prepare_kv(self) -> None:
        """Compile the attention kernels for the layers' caches. The fused QKV
        must support every layer; SWA and global attention can fall back per
        layer after it has written the cache."""
        query_len = self.tokens_per_request
        self.qkv_unsupported = None
        variants: set[tuple[bool, bool]] = set()
        for layer in self.layers:
            attn = layer.attention.attn
            kv_cache, window = attn.kv_cache, attn.sliding_window
            if self.qkv_unsupported is None:
                self.qkv_unsupported = qkv_tcgen05.unsupported(
                    attn,
                    layer.attention.wqkv,
                    layer.attention.head_dim,
                    kv_cache.shape[2],
                )
            rope = layer.attention.rotary_emb is not None
            variants.add((kv_cache.dtype != torch.bfloat16, rope))
            # Both kernels take heads of 128 only; unsupported() checks the
            # cache before its shape is used.
            heads = layer.attention.q_size // ga.HEAD_DIM
            if window is None:
                reason = ga.unsupported_cache(kv_cache) or ga.unsupported_query(
                    query_len, heads
                )
                if reason is None:
                    page_slots = kv_cache.shape[2]
                    if query_len in self.specialized_token_counts:
                        ga.compile_global_attn(query_len, True, page_slots)
                    if max(self.specialized_token_counts) > query_len:
                        ga.compile_global_attn(query_len, False, page_slots)
            else:
                reason = swa.unsupported(kv_cache, window, query_len, heads)
                if reason is None:
                    swa.SWA_JIT.warmup(
                        window,
                        query_len,
                        kv_cache.shape[2],
                    )
            self.attn_fallback[attn.layer_name] = reason
        if self.qkv_unsupported is None:
            attention = self.layers[0].attention
            n, k = attention.wqkv.weight.shape
            for variant in variants:
                qkv_tcgen05.QKV_JIT.warmup(
                    self.specialized_token_counts, n // attention.head_dim, k, *variant
                )

    def plan(self, positions: torch.Tensor) -> bool:
        """Use specialized decode for supported uniform full graphs only.

        The decision uses host state and must agree across TP ranks.
        """
        num_tokens = positions.shape[0]
        if not torch.cuda.is_current_stream_capturing():
            return False
        if num_tokens not in self.specialized_token_counts:
            if num_tokens in self.captured_token_counts:
                return self.captured(num_tokens, "no matching decode kernels")
            return False
        if not is_forward_context_available():
            return False
        context = get_forward_context()
        if context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
            return self.captured(num_tokens, "PIECEWISE graph")
        if self.qkv_unsupported is not None:
            return self.captured(num_tokens, f"QKV: {self.qkv_unsupported}")
        for layer in self.layers:
            _, _, _, slots = get_attention_context(layer.attention.attn.layer_name)
            if slots is None:
                return self.captured(num_tokens, "QKV: no slot mapping")
        if not all(
            uniform_decode(
                layer_metadata(layer, context), self.tokens_per_request, num_tokens
            )
            for layer in self.layers
        ):
            return self.captured(
                num_tokens, f"expected {self.tokens_per_request} tokens per request"
            )
        return self.captured(num_tokens, None)

    def captured(self, num_tokens: int, fallback: str | None) -> bool:
        outcome = f"stock forward ({fallback})" if fallback else "specialized decode"
        message = f"Ergo decode graph for {num_tokens} tokens: {outcome}"
        self.log_once(message)
        return fallback is None

    def log_once(self, message: str) -> None:
        if message not in self.logged:
            self.logged.add(message)
            logger.info(message)

    def plan_global_attention(self, num_tokens: int) -> torch.Tensor | None:
        """The global layers' work partition for this step's lengths; one
        request needs none. The attention reads it before its PDL wait, so it
        runs first: launches without PDL follow before any global layer."""
        if num_tokens == self.tokens_per_request:
            return None
        context = get_forward_context()
        for layer in self.layers:
            attn = layer.attention.attn
            if (
                attn.sliding_window is None
                and self.attn_fallback[attn.layer_name] is None
            ):
                decode = getattr(layer_metadata(layer, context), "decode", None)
                if isinstance(decode, FlashInferTrtllmAPIDecode):
                    return ga.ergo_global_attn_plan(
                        decode.seq_lens, decode.block_tables
                    )
        return None

    def attention(
        self,
        layer: DecodeLayer,
        positions: torch.Tensor,
        x: torch.Tensor,
        global_plan: torch.Tensor | None,
    ) -> None:
        attention = layer.attention
        attn, rope, b = attention.attn, attention.rotary_emb, x.shape[0]
        md, _, kv_cache, slot_mapping = get_attention_context(attn.layer_name)
        q = qkv_tcgen05.fused_ergo_qkv(
            x,
            attention.wqkv.weight,
            attention.q_norm.weight,
            attention.k_norm.weight,
            positions,
            None if rope is None else rope.cos_sin_cache,
            slot_mapping,
            kv_cache,
            self.query[:b],
            attention.eps,
            1 / attn._k_scale_float,
            1 / attn._v_scale_float,
        )
        # The fused QKV inserted K/V: the attention reads the cache only.
        fallback = self.attn_fallback.get(attn.layer_name, "KV cache not prepared")
        decode = getattr(md, "decode", None)
        if fallback is None and not isinstance(decode, FlashInferTrtllmAPIDecode):
            fallback = "no trtllm decode metadata"
        kind = "global" if attn.sliding_window is None else "SWA"
        outcome = f"stock ({fallback})" if fallback else "specialized"
        self.log_once(f"Ergo decode graph {kind} attention for {b} tokens: {outcome}")
        if fallback is not None:
            attn_out = attn(q, None, None)
        elif attn.sliding_window is None:
            assert isinstance(decode, FlashInferTrtllmAPIDecode)
            attn_out = ga.ergo_global_attn(
                self.query[:b],
                kv_cache,
                decode.block_tables,
                decode.seq_lens,
                self.attn_out[:b],
                float(attn.impl.scale),
                attn._k_scale_float,
                attn._v_scale_float,
                plan=global_plan,
            )
        else:
            assert isinstance(decode, FlashInferTrtllmAPIDecode)
            attn_out = swa.ergo_swa(
                self.query[:b],
                kv_cache,
                decode.block_tables,
                decode.seq_lens,
                self.attn_out[:b],
                float(attn.impl.scale),
                attn.sliding_window,
                self.tokens_per_request,
            )
        if layer.prefetch_down is not None:
            # O-proj and the boundary leave HBM bandwidth to load the shared
            # down projection into L2. Earlier, or on the main stream, it slows
            # the step. ffn() joins the side stream.
            self.aux_stream.wait_stream(torch.cuda.current_stream())
            layer.prefetch_down.launch(cuda.CUstream(self.aux_stream.cuda_stream))
        layer.wo.run(attn_out, self.partial[:b])

    def ffn(
        self,
        layer: DecodeLayer,
        x: torch.Tensor,
        counters: torch.Tensor | None,
        sharded=None,
    ) -> torch.Tensor | None:
        """This rank's FFN: the dense partial to publish, or None for MoE,
        whose routed and shared partials are published here."""
        ffn = layer.ffn
        num_tokens = x.shape[0]
        if not layer.moe:
            return ffn(x, sequence_parallel=False)
        # Overlap the shared expert and input quantization with routing. Enqueue
        # the router first: the routed experts wait for it.
        self.forked.record()
        gate, bias, scale = ffn.gate, ffn.router_bias, ffn.routed_scaling_factor
        ids, weights = self.topk_ids[:num_tokens], self.topk_weights[:num_tokens]
        routing = self.routing[num_tokens]
        if gate._forward_hooks or gate._forward_pre_hooks:
            # A hook observes or replaces the gate's logits: run the gate.
            routing(gate(x)[0], bias, scale, ids, weights)
        else:
            routing.route(x, gate.weight, bias, scale, ids, weights)
        slot = routing.slot(weights)
        permuted = slot.expanded_idx_to_permuted_idx.view(num_tokens, -1)
        self.routed.record()
        with torch.cuda.stream(self.aux_stream):
            self.forked.wait()
            shared_x = x
            if layer.shared_mxfp8:
                # One pass quantizes for the routed and the shared experts.
                xq, x_scale, swizzled = mxfp8_quantize(x)
                shared_x = QuantizedActivation(
                    xq, swizzled, x.dtype, x.shape, kMxfp8Dynamic
                )
            else:
                kernel = layer.kernel
                xq, x_scale, *_ = kernel.prepare_finalize.prepare(
                    x, None, None, 0, None, False, kernel.fused_experts.quant_config
                )
            self.quantized.record()
            up = layer.shared_up.run(shared_x, self.shared_up[:num_tokens])
            assert up is not None  # no mailbox
            if layer.shared_mxfp8:
                q, _, swizzled = mxfp8_quantize(up, relu2=True)
                h = QuantizedActivation(q, swizzled, up.dtype, up.shape, kMxfp8Dynamic)
            else:
                h = ffn.shared_expert.act_fn(up)
            shared = layer.shared_down[num_tokens].run(h, self.shared_out[:num_tokens])
            if counters is not None:
                # FC2 sends its own rows, so the shared partial need not wait.
                self.routed.wait()
                layer.ffn_boundary.owner.tp_send(None, permuted, ids, shared)
                shared = None
            self.shared_done.record()
        self.quantized.wait()
        if counters is None:
            rows, *_ = self.routed_experts(layer, xq, x_scale, ids, weights, slot)
        else:
            routed = layer.routed
            experts = layer.kernel.fused_experts
            owner = layer.ffn_boundary.owner
            assert owner.routes is not None and routing.destinations is not None
            routed_moe(
                xq,
                x_scale,
                routed.w13_weight,
                experts.w1_scale,
                routed.w2_weight,
                experts.w2_scale,
                slot,
                layer.moe_job_counter,
                counters,
                routing.destinations,
                owner.mailboxes[0].stage_state,
                owner.routes.tensor.stride(0),
            )
            rows = None
        # Replicated EP does not need the shared expert until the next boundary.
        replicated_ep = rows is not None and shared is None
        if not replicated_ep:
            self.shared_done.wait()
        layer.ffn_boundary.publish(
            rows, permuted, ids, weights, shared, sharded=sharded
        )
        if replicated_ep:
            self.shared_done.wait()
        return None

    def routed_experts(
        self,
        layer: DecodeLayer,
        xq: torch.Tensor,
        x_scale: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        metadata,
    ) -> list[torch.Tensor]:
        """The stock routed MoE op on this rank's experts with the stock
        layer's weights and arguments and the Ergo routing's `metadata` (it
        runs no routing kernel), stopped after GEMM2: its permuted GEMM2 rows,
        the weights and the permute map."""
        from flashinfer import trtllm_fp4_block_scale_routed_moe

        routed, experts = layer.routed, layer.kernel.fused_experts
        local = routed.w13_weight.size(0)
        return trtllm_fp4_block_scale_routed_moe(
            topk_ids=(ids, weights),
            routing_bias=None,
            hidden_states=xq,
            hidden_states_scale=x_scale.view(torch.float8_e4m3fn),
            gemm1_weights=routed.w13_weight,
            gemm1_weights_scale=experts.w1_scale,
            gemm1_bias=experts.w1_bias,
            gemm1_alpha=experts.gemm1_alpha,
            gemm1_beta=experts.gemm1_beta,
            gemm1_clamp_limit=experts.gemm1_clamp_limit,
            gemm2_weights=routed.w2_weight,
            gemm2_weights_scale=experts.w2_scale,
            gemm2_bias=experts.w2_bias,
            output1_scale_scalar=None,
            output1_scale_gate_scalar=None,
            output2_scale_scalar=None,
            num_experts=routed.global_num_experts,
            top_k=TOP_K,
            n_group=None,
            topk_group=None,
            intermediate_size=experts.intermediate_size_per_partition,
            local_expert_offset=experts.moe_config.ep_rank * local,
            local_num_experts=local,
            routed_scaling_factor=None,
            routing_method_type=RoutingMethodType.Renormalize,
            do_finalize=False,
            enable_pdl=True,
            activation_type=experts._flashinfer_activation_type(routed.activation),
            tune_max_num_tokens=fi_moe_largest_bucket(experts.moe_config),
            routing_metadata=metadata,
        )

    def run(
        self,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """The final norm's output of a planned step (and the aux states)."""
        x = inputs_embeds
        if x is None:
            assert input_ids is not None
            x = self.backbone.embed_input_ids(input_ids)
        num_tokens = x.shape[0]
        global_plan = self.plan_global_attention(num_tokens)
        # A per-layer clear would break PDL from the attention boundary to
        # the router. Reset all tile counts once per graph replay.
        moe_counters = None
        if self.use_persistent_moe:
            moe_counters = self.topk_ids.new_zeros(
                (len(self.decode_layers), max_ctas(num_tokens, TILE))
            )
        stream = self.stream[:num_tokens]
        stream.copy_(x)
        attention_input, ffn_input = (
            self.attention_input[:num_tokens],
            self.ffn_input[:num_tokens],
        )
        attention_input.copy_(self.first_norm(stream))
        aux_layers = self.backbone.aux_hidden_state_layers
        aux: list[torch.Tensor] = []
        for i, layer in enumerate(self.decode_layers):
            # The aux state of layer i is the stream before it, as stock.
            sp = i > 0 and num_tokens in self.sp_rows
            if i in aux_layers and (not sp or i == 1):
                aux.append(stream.to(attention_input.dtype))
            self.attention(layer, positions, attention_input, global_plan)
            layer.attention_boundary.run(None, stream, ffn_input)
            sharded = None
            if sp:
                # The MoE owner also publishes the next layer's aux state.
                snapshot = None
                if i + 1 < len(self.decode_layers) and i + 1 in aux_layers:
                    snapshot = torch.empty_like(attention_input)
                    aux.append(snapshot)
                sharded = (stream, attention_input, snapshot)
            counters = moe_counters[i] if moe_counters is not None else None
            partial = self.ffn(layer, ffn_input, counters, sharded)
            if not sp:
                layer.ffn_boundary.run(partial, stream, attention_input)
        return (attention_input, aux) if aux else attention_input
