# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Ergo specialized decode executor over the stock backbone: one request
verifying q tokens at TP8 with EP8 experts, two fused boundaries per layer.

Per layer, on b = q rows:

    attention  the QKV front (wqkv GEMM, QK norm + RoPE, K/V insert, q into
               its own buffer), the stock attention decode, wo GEMM
               publishing its partial into the attention boundary's mailbox
               (zero-copy)
    boundary   all-reduce + post_attention_norm + gated residual + ffn_norm
    FFN        layer 0: the dense ReLU² MLP, its down partial published
               MoE: the MXFP8 expert input and the shared expert on the aux
               stream (its down GEMM publishing into the shared mailbox)
               beside the fused router (the router GEMM, top-k and the
               TRT-LLM routing metadata) and this rank's routed experts (the
               stock EP experts from that metadata, stopped after GEMM2)
    boundary   MoE: the routed partial finalized (per-expert norms, top-k
               sum) and published, then
               all-reduce of both partials + the shared-expert norm +
               post_ffn_norm + gated residual + the next attention_norm
               (model.norm after the last layer)

The residual stream stays FP32 in an executor buffer; every collective is a
Lamport all-reduce fused into its boundary, two per layer instead of the
stock three.
"""

import torch
from torch import nn

from vllm.config import CUDAGraphMode
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe import (
    TrtLlmMxfp4Mxfp8ExpertsModular,
)
from vllm.model_executor.layers.fused_moe.utils import fi_moe_largest_bucket
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.attention.kv_format import (  # noqa: E501
    KvQuant,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.attention.qkv_front import (  # noqa: E501
    inverse_scales as muse_inverse_scales,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.policy import (
    OPROJ,
    UnpoolerShape,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.gemm.unpooler import (
    Unpooler,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import aux_stream
from vllm.v1.attention.backends.flashinfer import FlashInferTrtllmAPIDecode

from ..moe import ErgoMLP, ErgoMoE
from . import MAX_TOKENS, DecodeConfig
from . import global_attention as ga
from . import qkv_front as qf
from . import swa_attention as swa
from .boundary import BoundBoundary, FusedBoundary, H
from .routing import EXPERTS, TOP_K, ErgoRouting, compiled_router

logger = init_logger(__name__)

# The routed experts' GEMM tile (tokens): the op's own pick at 9 tokens.
ROUTING_TILE = 8

# Small-M package GEMM tactic (splits, K per warp, accumulators) of the
# [1024, 8192] shared expert up projection at TP8, picked by microbenchmark
# at 9 rows.
SHARED_UP = UnpoolerShape(2, 512, 1, OPROJ.token_tile)


def inverse_scales(attn: nn.Module) -> tuple[float, float]:
    """(1 / k_scale, 1 / v_scale) of an FP8 cache, as the stock insert."""
    return muse_inverse_scales(KvQuant("fp8", attn._k_scale_float, attn._v_scale_float))


def layer_metadata(layer: nn.Module, context):
    md = context.attn_metadata
    if isinstance(md, list):
        # Speculative decoding: [0] is the target model's.
        md = md[0] if md else None
    if not isinstance(md, dict):
        return None
    return md.get(layer.attention.attn.layer_name)


def one_request(md, q: int, b: int) -> bool:
    """Whether the step is one request verifying all b = q tokens."""
    return (
        md is not None
        and not md.num_prefills
        and md.num_decodes == 1
        and md.num_decode_tokens == q == b
    )


class DecodeLayer:
    """One decoder layer's ops, bound at build."""

    def __init__(
        self,
        layer: nn.Module,
        attention_boundary: FusedBoundary,
        ffn_boundary: FusedBoundary,
        next_norm: nn.Module,
        rows: tuple[int, ...],
    ) -> None:
        attention = layer.attention
        self.attention = attention
        self.wo = Unpooler(
            attention.wo.weight,
            attention_boundary.mailboxes[0],
            shape=OPROJ,
            rows=rows,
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
        )
        ffn = layer.feed_forward
        self.ffn = ffn
        self.moe = isinstance(ffn, ErgoMoE)
        experts = None
        if self.moe:
            self.shared_down = Unpooler(
                ffn.shared_down_proj.weight,
                ffn_boundary.mailboxes[1],
                shape=OPROJ,
                rows=rows,
            )
            self.shared_up = Unpooler(
                ffn.shared_up_proj.weight, shape=SHARED_UP, rows=rows
            )
            routed = ffn.experts.routed_experts
            self.routed = routed
            self.kernel = routed.quant_method.moe_kernel
            if not isinstance(
                self.kernel.fused_experts, TrtLlmMxfp4Mxfp8ExpertsModular
            ):
                raise ValueError(
                    "Ergo specialized decode needs the TRT-LLM MXFP4 experts on "
                    f"MXFP8 inputs, got {type(self.kernel.fused_experts).__name__}"
                )
            gate = ffn.gate.weight
            if gate.dtype != torch.bfloat16 or gate.shape != (EXPERTS, H):
                raise ValueError(
                    "Ergo specialized decode needs a BF16 [256, 8192] router, got "
                    f"{gate.dtype} {tuple(gate.shape)}"
                )
            # The boundary finalizes this rank's routes: local expert slot
            # e - first local (EP without EPLB places experts in rank order).
            local = routed.w13_weight.size(0)
            experts = (
                routed.expert_output_norm_scale,
                routed.moe_config.ep_rank * local,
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
                ffn.shared_expert_output_norm.scale if self.moe else None,
            ),
            experts,
        )


class SpecializedDecode:
    """Built once the weights are loaded; owns the decode buffers and
    mailboxes. Reads the backbone, never modifies it."""

    def __init__(self, backbone: nn.Module, config: DecodeConfig) -> None:
        self.backbone, self.q = backbone, config.q
        group = get_tp_group()
        self.tp, self.rank = group.world_size, group.rank_in_group
        assert self.tp == config.tp
        self.device = torch.device(current_platform.current_device())
        layers = tuple(backbone.layers)
        self.layers = layers
        self.first_norm = layers[0].attention_norm

        def buffer(name: str, width: int, dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(MAX_TOKENS, width, dtype=dtype, device=self.device)

        self.stream = buffer("stream", H, torch.float32)
        self.attention_input = buffer("attention_input", H, torch.bfloat16)
        self.ffn_input = buffer("ffn_input", H, torch.bfloat16)
        self.query = buffer("query", layers[0].attention.q_size, torch.bfloat16)
        self.attn_out = buffer("attn_out", layers[0].attention.q_size, torch.bfloat16)
        # Per attention layer: why it runs the stock attention (None: ours).
        self.attn_fallback: dict[str, str | None] = {}
        # Global attention clusters and workspace, set by prepare_kv.
        self.global_ncl = 0
        self.global_ws = torch.empty(0, dtype=torch.uint8, device=self.device)
        qf.prepare(rows=(self.q,))
        shared = layers[-1].feed_forward.shared_up_proj.weight.shape[0]
        self.shared_up = buffer("shared_up", shared, torch.bfloat16)
        self.partial = buffer("partial", H, torch.bfloat16)
        # The shared expert's down output (aux stream; it publishes itself).
        self.shared_out = buffer("shared_out", H, torch.bfloat16)
        self.aux_stream = aux_stream()
        self.forked, self.quantized, self.shared_done = (
            torch.cuda.Event(),
            torch.cuda.Event(),
            torch.cuda.Event(),
        )
        self.topk_ids = torch.zeros(
            MAX_TOKENS, TOP_K, dtype=torch.int32, device=self.device
        )
        self.topk_weights = torch.zeros(MAX_TOKENS, TOP_K, device=self.device)
        moe = next(
            layer.feed_forward
            for layer in layers
            if isinstance(layer.feed_forward, ErgoMoE)
        ).experts.routed_experts
        local = moe.w13_weight.size(0)
        self.routing = ErgoRouting(
            moe.moe_config.ep_rank * local, local, ROUTING_TILE, self.device
        )
        compiled_router(self.q)

        # Collective: every rank builds the same mailboxes in the same order.
        boundary = dict(
            tp=self.tp, rank=self.rank, capacity=MAX_TOKENS, device=self.device
        )
        attention_boundary = FusedBoundary(group.device_group, parts=1, **boundary)
        dense_boundary = FusedBoundary(group.device_group, parts=1, **boundary)
        moe_boundary = FusedBoundary(group.device_group, parts=2, **boundary)
        rows = (self.q,)
        self.decode_layers = tuple(
            DecodeLayer(
                layer,
                attention_boundary,
                moe_boundary
                if isinstance(layer.feed_forward, ErgoMoE)
                else dense_boundary,
                layers[i + 1].attention_norm if i + 1 < len(layers) else backbone.norm,
                rows,
            )
            for i, layer in enumerate(layers)
        )
        self.logged: set[str] = set()
        torch.accelerator.synchronize(self.device)
        logger.info(
            "Ergo specialized decode built: TP%d, %d layers, %d tokens per step",
            self.tp,
            len(layers),
            self.q,
        )

    def prepare_kv(self, max_model_len: int) -> None:
        """Compiles the attention kernels the KV caches allow and records why
        any other layer keeps the stock attention."""
        for layer in self.layers:
            attn = layer.attention.attn
            kv_cache, window = attn.kv_cache, attn.sliding_window
            head_dim = kv_cache.shape[-1] // 2
            heads = layer.attention.q_size // head_dim
            if window is not None:
                reason = swa.unsupported(kv_cache, window, self.q)
                if reason is None:
                    swa.prepare(window, kv_cache.shape[2], self.q, head_dim, heads)
                self.attn_fallback[attn.layer_name] = reason
                continue
            ncl = ga.default_ncl(current_platform.num_compute_units(), heads)
            max_len = ga.max_supported_seq_len(ncl, heads)
            reason = ga.unsupported(kv_cache, self.q, heads)
            if reason is None and max_model_len > max_len:
                reason = f"max_model_len {max_model_len} > {max_len}"
            if reason is None:
                ga.prepare(ncl, kv_cache.shape[2], self.q, heads, head_dim)
                size = ga.workspace_bytes(ncl, self.q, heads, head_dim)
                if self.global_ws.numel() < size:
                    self.global_ws = torch.zeros(
                        size, dtype=torch.uint8, device=self.device
                    )
                self.global_ncl = ncl
            self.attn_fallback[attn.layer_name] = reason

    def plan(self, positions: torch.Tensor) -> bool:
        """Whether this step runs the specialized decode: inside a CUDA graph
        capture (not PIECEWISE), one request verifying all q tokens. Host
        state only, the same on every rank."""
        b = positions.shape[0]
        if b != self.q or not torch.cuda.is_current_stream_capturing():
            return False
        if not is_forward_context_available():
            return False
        context = get_forward_context()
        if context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
            return self.captured(b, "PIECEWISE graph")
        for layer in self.layers:
            reason = self.front_unsupported(layer.attention)
            if reason is not None:
                return self.captured(b, f"QKV front: {reason}")
        if not all(
            one_request(layer_metadata(layer, context), self.q, b)
            for layer in self.layers
        ):
            return self.captured(b, "not one request verifying all tokens")
        return self.captured(b, None)

    @staticmethod
    def front_unsupported(attention: nn.Module) -> str | None:
        attn = attention.attn
        if attn.kv_cache_dtype not in ("auto", "bfloat16", "fp8", "fp8_e4m3"):
            return f"KV cache dtype {attn.kv_cache_dtype}"
        _, _, kv_cache, slot_mapping = get_attention_context(attn.layer_name)
        if slot_mapping is None:
            return "no slot mapping"
        rope = attention.rotary_emb
        return qf.unsupported(
            attention.wqkv.weight,
            kv_cache,
            None if rope is None else rope.cos_sin_cache,
        )

    def captured(self, b: int, fallback: str | None) -> bool:
        outcome = f"stock forward ({fallback})" if fallback else "specialized decode"
        message = f"Ergo decode graph for {b} tokens: {outcome}"
        self.log_once(message)
        return fallback is None

    def log_once(self, message: str) -> None:
        if message not in self.logged:
            self.logged.add(message)
            logger.info(message)

    def attention(self, layer: DecodeLayer, positions, x: torch.Tensor) -> None:
        attention = layer.attention
        attn, rope, b = attention.attn, attention.rotary_emb, x.shape[0]
        md, _, kv_cache, slot_mapping = get_attention_context(attn.layer_name)
        q = qf.qkv_front(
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
            inverse_scales(attn) if qf.kv_kind(kv_cache) == "fp8" else (1.0, 1.0),
        )
        # The front inserted K/V: the attention reads the cache only.
        window = attn.sliding_window
        fallback = self.attn_fallback.get(attn.layer_name, "KV cache not prepared")
        decode = getattr(md, "decode", None)
        if fallback is None and not isinstance(decode, FlashInferTrtllmAPIDecode):
            fallback = "no trtllm decode metadata"
        kind = "global" if window is None else "SWA"
        outcome = f"stock ({fallback})" if fallback else "specialized"
        self.log_once(f"Ergo decode graph {kind} attention for {b} tokens: {outcome}")
        if fallback is not None:
            attn_out = attn(q, None, None)
        else:
            assert isinstance(decode, FlashInferTrtllmAPIDecode)
            bt, seq_lens = decode.block_tables, decode.seq_lens
            if window is not None:
                b_pad = swa.padded_tokens(b)
                attn_out = swa.ergo_swa(
                    self.query[:b_pad],
                    kv_cache,
                    bt,
                    seq_lens,
                    self.attn_out[:b_pad],
                    float(attn.impl.scale),
                    window,
                    b,
                )
            else:
                attn_out = ga.ergo_global_attn(
                    q,
                    kv_cache,
                    bt,
                    seq_lens,
                    self.attn_out[:b],
                    self.global_ws,
                    float(attn.impl.scale),
                    attn._k_scale_float,
                    attn._v_scale_float,
                    ncl=self.global_ncl,
                )
        layer.wo.run(attn_out, self.partial[:b])

    def ffn(self, layer: DecodeLayer, x: torch.Tensor) -> tuple:
        """This rank's FFN: (the dense partial to publish, None) or, for MoE,
        (None, the routes for the boundary's finalize); the shared expert
        publishes its own partial."""
        ffn = layer.ffn
        b = x.shape[0]
        if not layer.moe:
            up, _ = ffn.up(x)
            return torch.mm(ffn.act_fn(up), ffn.down.weight.t()), None
        # On the aux stream: the experts' MXFP8 input, then the shared expert
        # (its down GEMM publishing into the shared mailbox), beside the fused
        # router.
        experts = layer.kernel.fused_experts
        self.forked.record()
        with torch.cuda.stream(self.aux_stream):
            self.forked.wait()
            xq, x_scale, *_ = layer.kernel.prepare_finalize.prepare(
                x, None, None, 0, None, False, experts.quant_config
            )
            self.quantized.record()
            up = layer.shared_up.run(x, self.shared_up[:b])
            layer.shared_down.run(ffn.shared_act_fn(up), self.shared_out[:b])
            self.shared_done.record()
        ids, weights = self.topk_ids[:b], self.topk_weights[:b]
        gate, bias, scale = ffn.gate, ffn.router_bias, ffn.routed_scaling_factor
        if gate._forward_hooks or gate._forward_pre_hooks:
            # A hook observes or replaces the gate's logits: run the gate.
            self.routing(gate(x)[0], bias, scale, ids, weights)
        else:
            self.routing.route(x, gate.weight, bias, scale, ids, weights)
        self.quantized.wait()
        # This rank's experts from the routing metadata, stopped after GEMM2;
        # the boundary finalizes.
        rows = self.routed_experts(layer, xq, x_scale, ids, weights)
        permuted = self.routing.slot(weights).expanded_idx_to_permuted_idx
        return None, (rows, permuted.view(b, -1), ids, weights)

    def routed_experts(
        self,
        layer: DecodeLayer,
        xq: torch.Tensor,
        x_scale: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """The stock routed MoE op on this rank's experts with the stock
        layer's weights and arguments, from the routing metadata (no routing
        kernel), stopped after GEMM2: its permuted GEMM2 rows."""
        from flashinfer import trtllm_fp4_block_scale_routed_moe

        routed, experts = layer.routed, layer.kernel.fused_experts
        local = routed.w13_weight.size(0)
        rows, *_ = trtllm_fp4_block_scale_routed_moe(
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
            routing_metadata=self.routing.slot(weights),
        )
        return rows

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
        b = x.shape[0]
        stream = self.stream[:b]
        stream.copy_(x)
        attention_input, ffn_input = self.attention_input[:b], self.ffn_input[:b]
        attention_input.copy_(self.first_norm(stream))
        aux_layers = self.backbone.aux_hidden_state_layers
        aux: list[torch.Tensor] = []
        for i, layer in enumerate(self.decode_layers):
            # The aux state of layer i is the stream before it, as stock.
            if i in aux_layers:
                aux.append(stream.to(attention_input.dtype))
            self.attention(layer, positions, attention_input)
            layer.attention_boundary.run(None, stream, ffn_input)
            partial, routes = self.ffn(layer, ffn_input)
            layer.ffn_boundary.run(partial, stream, attention_input, routes)
        # The aux stream joins once: each MoE boundary reads its shared partial
        # from the mailbox, not after the aux stream.
        self.shared_done.wait()
        return (attention_input, aux) if aux else attention_input
