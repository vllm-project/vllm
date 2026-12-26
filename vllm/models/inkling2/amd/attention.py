# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 attention: relative-bias GQA with short-conv K/V, L2-clipped
q/k/r, gated output and per-token attention sinks."""

from functools import partial
from typing import cast

import torch
from torch import nn

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.inkling.amd.sconv_swa_attn import InklingConvState
from vllm.utils.torch_utils import (
    canonicalize_singleton_dim_strides,
    kv_cache_dtype_str_to_dtype,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    CommonAttentionMetadata,
    max_decode_query_len,
)
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionBackend,
    FlashAttentionMetadata,
    FlashAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig

from ..configs import Inkling2ModelConfig
from .ops.attention import (
    gate_sink,
    gated_rel_attention,
    max_split_query_len,
    plan_decode_attention,
    rel_decode_attention,
)
from .ops.sconv import attention_prologue, shift_rel_proj
from .sconv import K_STREAM, V_STREAM, Inkling2ShortConv, conv_metadata

logger = init_logger(__name__)

# Context from which a mixed batch's decodes get their own unified-attention launch,
# which splits their keys, on full layers.
_MIXED_SPLIT_MIN_KV = 8192


def _use_unified_attention(
    head_dim: int, num_heads: int, num_kv_heads: int, d_rel: int, block_size: int
) -> bool:
    """Whether a layer runs on AITER's unified attention: if the installed AITER
    has the relative bias (`rel_bias_supported`) and it takes the layer's shapes
    on this GPU. Otherwise Inkling2's own kernels."""
    try:
        from aiter.ops.triton.attention.unified_attention import rel_bias_supported
    except ImportError:
        return False
    return rel_bias_supported(
        head_size=head_dim,
        num_query_heads=num_heads,
        num_kv_heads=num_kv_heads,
        d_rel=d_rel,
        block_size=block_size,
    )


class Inkling2AttentionMetadataBuilder(FlashAttentionMetadataBuilder):
    """Orders decode/verify requests first and records the split, so that a
    mixed batch runs its decode part on `rel_decode_attention`."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> FlashAttentionMetadata:
        md = super().build(common_prefix_len, common_attn_metadata, fast_build)
        assert self.reorder_batch_threshold is not None
        (
            md.num_decode_reqs,
            md.num_prefill_reqs,
            md.num_decode_tokens,
            md.num_prefill_tokens,
        ) = split_decodes_and_prefills(
            common_attn_metadata, decode_threshold=self.reorder_batch_threshold
        )
        return md


class Inkling2AttentionBackend(FlashAttentionBackend):
    @staticmethod
    def get_builder_cls() -> type[FlashAttentionMetadataBuilder]:
        return Inkling2AttentionMetadataBuilder


def _kv_cache_layer_config(
    vllm_config: VllmConfig,
    num_kv_heads: int,
    head_dim: int,
    sliding_window: int | None,
) -> KVCacheLayerConfig:
    spec = AttentionSpec(
        block_size=vllm_config.cache_config.block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_dim,
        dtype=kv_cache_dtype_str_to_dtype(
            vllm_config.cache_config.cache_dtype, vllm_config.model_config
        ),
    )
    if sliding_window is not None:
        return SlidingWindowManager.layer_config(spec, sliding_window=sliding_window)
    return FullAttentionManager.layer_config(spec)


class Inkling2AttentionPassCache(nn.Module, AttentionLayerBase):
    """The KV cache of one extra loop pass of a looped `Inkling2Attention`
    (each pass of the loop core attends over its own keys and values)."""

    def __init__(
        self,
        prefix: str,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        sliding_window: int | None,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        # Read by the metadata builders of the layer's attention group.
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.sliding_window = sliding_window
        self.kv_cache = torch.tensor([])
        forward_context = get_current_vllm_config().compilation_config
        if prefix in forward_context.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        forward_context.static_forward_context[prefix] = self

    def get_attn_backend(self) -> type[AttentionBackend]:
        return Inkling2AttentionBackend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        return _kv_cache_layer_config(
            vllm_config, self.num_kv_heads, self.head_dim, self.sliding_window
        )


class Inkling2Attention(nn.Module, AttentionLayerBase):
    """Inkling2 attention for one decoder layer.

    Local layers project all of q/k/v from one input; full layers project the
    query side (q, r, gate, sink) from `x_q`, k from `x_k` and v from
    `x_v`, and use dynamic K/V convolutions and log-scaled q/r. Local layers
    given separate `x_k` / `x_v` (loop passes after the first) project them
    as full layers do.

    A loop core layer runs once per loop pass, each pass with its own KV and
    conv-state caches: `conv_states[p]` and pass `p`'s KV cache (this layer's
    for pass 0, `pass_caches[p - 1]` after). With `loop_share_cache`, every
    pass reads and writes this layer's KV cache.
    """

    def __init__(
        self,
        config: Inkling2ModelConfig,
        is_local: bool,
        conv_state: InklingConvState,
        prefix: str,
        pass_conv_states: tuple[InklingConvState, ...] = (),
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.is_local = is_local
        num_heads = (
            config.swa_num_attention_heads if is_local else config.num_attention_heads
        )
        num_kv_heads = (
            config.swa_num_key_value_heads if is_local else config.num_key_value_heads
        )
        self.head_dim = config.swa_head_dim if is_local else config.head_dim
        self.d_rel = config.d_rel
        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        assert num_heads % tp_size == 0 and num_kv_heads % tp_size == 0
        self.num_heads = num_heads // tp_size
        self.num_kv_heads = num_kv_heads // tp_size
        self.scaling = self.head_dim**-0.5
        self.sliding_window = config.sliding_window_size
        self.rel_extent = config.sliding_window_size if is_local else config.rel_extent
        self.window = config.sliding_window_size - 1 if is_local else -1
        self.qk_clip = config.qk_l2_clip_threshold
        self.rel_clip = config.rel_l2_clip_threshold
        self.eps = config.rms_norm_eps
        assert config.use_value_norm_no_gamma

        q_size = self.num_heads * self.head_dim
        kv_size = self.num_kv_heads * self.head_dim
        # Query-side outputs first so full layers can project them in one GEMM.
        self.split_sizes = [
            q_size,
            self.num_heads * self.d_rel,
            q_size,
            self.num_heads,
            kv_size,
            kv_size,
        ]
        # Full layers project the query side alone; rounding its N up to 8
        # keeps the output rows 16-byte aligned for hipBLASLt (the extra
        # columns, from the K rows, are discarded).
        q_side = sum(self.split_sizes[:4])
        self.q_side_splits = [*self.split_sizes[:4], -q_side % 8]
        pad_size = -sum(self.split_sizes) % 8
        if pad_size:
            self.split_sizes.append(pad_size)
        self.qkvr = MergedColumnParallelLinear(
            config.hidden_size,
            [size * tp_size for size in self.split_sizes],
            bias=False,
            prefix=f"{prefix}.qkvr",
        )
        self.wo_ud = RowParallelLinear(
            q_size * tp_size,
            config.hidden_size,
            bias=False,
            reduce_results=False,
            prefix=f"{prefix}.wo_ud",
        )
        self.rel_logits_proj = nn.Parameter(
            torch.empty(self.d_rel, self.rel_extent), requires_grad=False
        )
        self.q_scale = nn.Parameter(
            torch.empty(self.num_heads, self.head_dim), requires_grad=False
        )
        self.r_scale = nn.Parameter(
            torch.empty(self.num_heads, self.d_rel), requires_grad=False
        )
        for param in (self.q_scale, self.r_scale):
            set_weight_attrs(
                param,
                {
                    "weight_loader": lambda p, w: p.data.copy_(
                        w.narrow(0, tp_rank * p.shape[0], p.shape[0])
                    )
                },
            )

        self.conv_state = conv_state
        self.conv_states = (conv_state, *pass_conv_states)
        self.pass_caches = nn.ModuleList(
            Inkling2AttentionPassCache(
                f"{prefix}.pass{p}",
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.sliding_window if is_local else None,
            )
            for p in range(1, 1 if config.loop_share_cache else len(self.conv_states))
        )
        self.k_sconv, self.v_sconv = (
            Inkling2ShortConv(
                kv_size,
                config.sconv_kernel_size,
                conv_state,
                stream,
                dynamic_input_size=None if is_local else config.hidden_size,
                num_heads=self.num_kv_heads,
            )
            for stream in (K_STREAM, V_STREAM)
        )

        vllm_config = get_current_vllm_config()
        supported = ("auto", "bfloat16")
        if vllm_config.cache_config.cache_dtype not in supported:
            raise ValueError(f"Inkling2 KV cache dtype must be one of {supported}")
        self.max_decode_query_len = max_decode_query_len(vllm_config)
        split_query_len = max_split_query_len(self.num_heads, self.num_kv_heads)
        if self.max_decode_query_len > split_query_len:
            logger.warning_once(
                "Inkling2's split-KV decode takes at most %d query tokens per "
                "request, but decode requests take up to %d: batches with wider "
                "ones run unsplit attention, several times slower at long context.",
                split_query_len,
                self.max_decode_query_len,
            )
        self.use_unified_attention = _use_unified_attention(
            self.head_dim,
            self.num_heads,
            self.num_kv_heads,
            self.d_rel,
            vllm_config.cache_config.block_size,
        )
        self.kv_cache = torch.tensor([])
        forward_context = vllm_config.compilation_config.static_forward_context
        if prefix in forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        forward_context[prefix] = self

    def process_weights_after_loading(self) -> None:
        shifted = shift_rel_proj(self.rel_logits_proj, self.is_local)
        if getattr(self, "rel_proj_shifted", None) is None:
            self.rel_proj_shifted = shifted
        else:
            # Weight reloads refill it in place: full CUDA graphs captured
            # its address.
            self.rel_proj_shifted.copy_(shifted)
        if self.use_unified_attention:
            proj_t = self.rel_logits_proj.t()
            if getattr(self, "rel_proj_t", None) is None:
                self.rel_proj_t = proj_t.contiguous()
            else:
                # In place, as above: decode graphs capture its address.
                self.rel_proj_t.copy_(proj_t)

    def get_attn_backend(self) -> type[AttentionBackend]:
        return Inkling2AttentionBackend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        return _kv_cache_layer_config(
            vllm_config,
            self.num_kv_heads,
            self.head_dim,
            self.sliding_window if self.is_local else None,
        )

    def _pass_cache(self, pass_idx: int) -> tuple[str, torch.Tensor]:
        """The attention metadata key and KV cache of loop pass `pass_idx`."""
        if pass_idx == 0 or not self.pass_caches:
            return self.prefix, self.kv_cache
        cache = self.pass_caches[pass_idx - 1]
        return cache.prefix, cache.kv_cache

    def _project(
        self, x_q: torch.Tensor, x_k: torch.Tensor, x_v: torch.Tensor
    ) -> list[torch.Tensor]:
        weight = self.qkvr.weight
        if x_k is x_q and x_v is x_q:
            projected = nn.functional.linear(x_q, weight)
            return list(projected.split(self.split_sizes, dim=-1)[:6])
        q_side, kv_size = sum(self.split_sizes[:4]), self.split_sizes[4]
        k_end = q_side + kv_size
        projected = nn.functional.linear(x_q, weight[: sum(self.q_side_splits)])
        k = nn.functional.linear(x_k, weight[q_side:k_end])
        v = nn.functional.linear(x_v, weight[k_end : k_end + kv_size])
        return [*projected.split(self.q_side_splits, dim=-1)[:4], k, v]

    def _split_kv_cache(
        self, kv_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_dim, dim=-1)
        return (
            canonicalize_singleton_dim_strides(key_cache),
            canonicalize_singleton_dim_strides(value_cache),
        )

    def forward(
        self,
        positions: torch.Tensor,
        x_q: torch.Tensor,
        x_k: torch.Tensor | None = None,
        x_v: torch.Tensor | None = None,
        tau: torch.Tensor | None = None,
        pass_idx: int = 0,
    ) -> torch.Tensor:
        """Return this rank's bf16 `(T, hidden)` partial output (to be
        all-reduced over TP).

        Local layers read q/k/v from `x_q` (or `x_k` / `x_v` if given); full
        layers take `x_k`, `x_v` and the fp32 log-scaling `tau` for q/r.
        `pass_idx` picks the loop pass's caches.
        """
        if self.is_local and x_k is None:
            x_k = x_v = x_q
        assert x_k is not None and x_v is not None
        q, r, gate, sinks, k, v = self._project(x_q, x_k, x_v)
        output = torch.empty(gate.shape, dtype=q.dtype, device=q.device)
        self._attention(
            positions,
            q,
            r,
            gate,
            sinks,
            k,
            v,
            self.k_sconv.dynamic_taps(x_k),
            self.v_sconv.dynamic_taps(x_v),
            tau,
            output,
            pass_idx,
        )
        return nn.functional.linear(output, self.wo_ud.weight)

    @eager_break_during_capture
    def _attention(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        r: torch.Tensor,
        gate: torch.Tensor,
        sinks: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        k_dynamic: torch.Tensor | None,
        v_dynamic: torch.Tensor | None,
        tau: torch.Tensor | None,
        output: torch.Tensor,
        pass_idx: int = 0,
    ) -> None:
        """Write the gated attention output to `output`.

        The prologue's layout and the attention plan follow the batch's
        requests, so this runs eagerly in piecewise CUDA graphs, which are
        captured on a dummy batch and replayed for any batch of the same
        token count.
        """
        num_tokens = q.shape[0]
        q = q.view(num_tokens, self.num_heads, self.head_dim)
        attn_metadata = get_forward_context().attn_metadata
        layer_name, kv_cache = self._pass_cache(pass_idx)
        conv_state = self.conv_states[pass_idx]
        # Allocated before the metadata check: the memory profile's dummy run
        # has none and must still count these and `gated_rel_attention`'s.
        clipped_q = q.new_empty(q.shape)
        # Sheared as `rel_attention` reads it (see attention_prologue), or the
        # clipped r, from which AITER's unified attention computes the bias.
        unified = self.use_unified_attention
        rel_logits = q.new_empty(
            (num_tokens, self.num_heads, self.d_rel)
            if unified
            else (num_tokens + 128, self.num_heads, self.rel_extent + 256)
        )
        if not isinstance(attn_metadata, dict) or kv_cache.numel() == 0:
            out = q.new_zeros(q.shape, dtype=torch.float32)
            lse = q.new_zeros((self.num_heads, num_tokens), dtype=torch.float32)
            gate_sink(out, gate, lse.t(), sinks, output)
            return
        md = cast(FlashAttentionMetadata, attn_metadata[layer_name])
        conv_md = conv_metadata(conv_state)
        assert conv_md is not None
        key_cache, value_cache = self._split_kv_cache(kv_cache)
        attention_prologue(
            q,
            r.view(num_tokens, self.num_heads, self.d_rel),
            k,
            v,
            self.q_scale,
            self.r_scale,
            tau,
            self.rel_proj_shifted,
            self.k_sconv.conv_weight,
            self.v_sconv.conv_weight,
            k_dynamic,
            v_dynamic,
            conv_state.kv_cache,
            positions,
            conv_md.block_table,
            conv_md.seq_idx,
            conv_md.slot_mapping,
            conv_md.query_start,
            key_cache,
            value_cache,
            md.slot_mapping,
            clipped_q,
            rel_logits,
            md.query_start_loc,
            md.seq_lens,
            clip_threshold=self.qk_clip,
            rel_threshold=self.rel_clip,
            norm_eps=self.eps,
            fold=unified,
        )
        run = self._unified_attention if unified else self._rel_attention
        run(
            md, clipped_q, key_cache, value_cache, rel_logits, gate, sinks, output
        )

    def _unified_attention(
        self,
        md: FlashAttentionMetadata,
        clipped_q: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        clipped_r: torch.Tensor,
        gate: torch.Tensor,
        sinks: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        """Gated attention on AITER's unified attention, which picks the launch
        grid and the KV split of each call. `o * sigmoid(lse - sink)` is the
        softmax with the sink as one more key of value 0, AITER's `sinks`."""
        from aiter.ops.triton.attention.unified_attention import unified_attention

        def attend(reqs: slice, tokens: slice, max_query_len: int) -> None:
            query_start_loc = md.query_start_loc[reqs.start : reqs.stop + 1]
            if tokens.start:
                query_start_loc = query_start_loc - tokens.start
            unified_attention(
                clipped_q[tokens],
                key_cache,
                value_cache,
                output[tokens].view(-1, self.num_heads, self.head_dim),
                cu_seqlens_q=query_start_loc,
                max_seqlen_q=max_query_len,
                seqused_k=md.seq_lens[reqs],
                max_seqlen_k=md.max_seq_len,
                softmax_scale=self.scaling,
                causal=True,
                window_size=(self.window, 0),
                block_table=md.block_table[reqs],
                softcap=0.0,
                q_descale=None,
                k_descale=None,
                v_descale=None,
                sinks=sinks[tokens],
                output_gate=gate[tokens],
                rel_bias_r=clipped_r[tokens],
                rel_bias_proj=self.rel_proj_t,
            )

        # A full CUDA graph is captured on a full batch and replayed on smaller
        # ones, so it must cover every token; padding requests have no keys.
        capturing = torch.cuda.is_current_stream_capturing()
        num_tokens = clipped_q.shape[0]
        nt = num_tokens if capturing else md.num_actual_tokens
        num_reqs, num_decodes = md.seq_lens.shape[0], md.num_decode_reqs
        if (
            0 < num_decodes < num_reqs
            and not capturing
            and not self.is_local
            and md.max_seq_len > _MIXED_SPLIT_MIN_KV
        ):
            # One launch would walk each decode's whole context in one program.
            ndt = md.num_decode_tokens
            max_query_len = min(self.max_decode_query_len, ndt - num_decodes + 1)
            attend(slice(0, num_decodes), slice(0, ndt), max_query_len)
            attend(slice(num_decodes, num_reqs), slice(ndt, nt), md.max_query_len)
        else:
            attend(slice(0, num_reqs), slice(0, nt), md.max_query_len)
        if not capturing:
            output[nt:].zero_()
        elif md.max_query_len > 1:
            # Verify batches: no request owns a replay's padding tokens.
            tokens = torch.arange(num_tokens, device=output.device)
            output.masked_fill_((tokens >= md.query_start_loc[-1])[:, None], 0.0)

    def _rel_attention(
        self,
        md: FlashAttentionMetadata,
        clipped_q: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        rel_logits: torch.Tensor,
        gate: torch.Tensor,
        sinks: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        # Decode and verify batches split the keys; the split count follows
        # the batch alone, so it holds for every replay of a CUDA graph.
        num_reqs = md.seq_lens.shape[0]
        plan = partial(
            plan_decode_attention,
            self.is_local,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            rel_extent=self.rel_extent,
        )
        num_splits = plan(num_reqs=num_reqs, max_query_len=md.max_query_len)
        if num_splits:
            rel_decode_attention(
                clipped_q,
                key_cache,
                value_cache,
                rel_logits,
                gate,
                sinks,
                output,
                block_table=md.block_table,
                cache_seqlens=md.seq_lens,
                cu_seqlens_q=md.query_start_loc,
                max_query_len=md.max_query_len,
                num_actual_tokens=md.num_actual_tokens,
                softmax_scale=self.scaling,
                is_local=self.is_local,
                num_splits=num_splits,
            )
            return
        # Mixed batches run eagerly (see `_attention`), so the decode/verify
        # requests leading one can split their keys too; the query tiles
        # take the rest.
        num_decodes, num_decode_tokens = 0, 0
        if 0 < md.num_decode_reqs < num_reqs:
            max_query_len = min(
                self.max_decode_query_len,
                md.num_decode_tokens - md.num_decode_reqs + 1,
            )
            num_splits = plan(num_reqs=md.num_decode_reqs, max_query_len=max_query_len)
            if num_splits:
                num_decodes = md.num_decode_reqs
                num_decode_tokens = md.num_decode_tokens
                rel_decode_attention(
                    clipped_q[:num_decode_tokens],
                    key_cache,
                    value_cache,
                    rel_logits,
                    gate[:num_decode_tokens],
                    sinks[:num_decode_tokens],
                    output[:num_decode_tokens],
                    block_table=md.block_table[:num_decodes],
                    cache_seqlens=md.seq_lens[:num_decodes],
                    cu_seqlens_q=md.query_start_loc[: num_decodes + 1],
                    max_query_len=max_query_len,
                    num_actual_tokens=num_decode_tokens,
                    softmax_scale=self.scaling,
                    is_local=self.is_local,
                    num_splits=num_splits,
                )
        cu_seqlens_q = md.query_start_loc[num_decodes:]
        if num_decodes:
            cu_seqlens_q = cu_seqlens_q - num_decode_tokens
        gated_rel_attention(
            clipped_q[num_decode_tokens:],
            key_cache,
            value_cache,
            rel_logits[num_decode_tokens:],
            gate[num_decode_tokens:],
            sinks[num_decode_tokens:],
            output[num_decode_tokens:],
            block_table=md.block_table[num_decodes:],
            cache_seqlens=md.seq_lens[num_decodes:],
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=md.max_query_len,
            num_actual_tokens=md.num_actual_tokens - num_decode_tokens,
            softmax_scale=self.scaling,
            window=self.window,
        )
