# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The specialized decode's GQA DSpark drafter (`Qwen3DSparkModel` drafts of
Kimi K3.1, e.g. Inferact/Kimi-K3.1-Pro-DSpark: GQA sliding-window layers).

What changes against the stock `Qwen3DSparkForCausalLM` (all exact up to the
summation order of a GEMM):
- `fc` (the context projection, replicated in the stock model) is
  column-parallel with its output gathered on the drafter's mailbox.
- every drafter linear, the fused context K/V projection and the lm_head shard
  run on `linears.DraftGemm`.
- the `k` sequential Markov steps run fused (`markov.py`).
- the row-parallel `o_proj` / `down_proj` partials are reduced in the RMSNorm
  that follows (`fused_allreduce_rms_norm`, as the compiled stock model fuses
  them), and at small batches the embedding's all-reduce is fused with the first
  RMSNorm (`comm.DrafterComm.ar_norm`).
- the context step normalizes in `combine` (`hidden_norm(fc(aux))`, the stock
  kernel at the same BF16 points), not in the K/V projection: the fast path's
  row gather applies the norm itself.

With the `sm107_specialized` prefill backend selected as well, the long steps
of a prefill instance (the context step of each prefill chunk, the `k + 1`
draft block over the sliding window) take the prefill backend's kernels, each
bitwise the stock kernel unless noted, chosen by shape (`specialized_prefill`):
the per-head q / k RMSNorm and `hidden_norm` replays and the context step's
fused K RMSNorm + RoPE + cache insert (`ops.prefill_glue`), and the split-KV
draft attention (`specialized_prefill.draft_attention`: FlashAttention 2's
math, another summation order).

Otherwise the draft attention stays the stock sliding-window backend, but on Rubin
(compute capability 10.7), where the drafter builds the Rubin fast path
(`fast_path.GqaDraftFastPath`) instead of the pieces above: split-K projections,
the sharded context step (fc shard + Lamport row gather + hidden_norm), the
Lamport all-reduce + RMSNorm sites (`GqaSites`), the fused sliding-window
attention and context K/V insert (`cutedsl.gqa_*`) and the fused Markov sampling
(see `model`).
"""

import torch

from vllm.compilation.decorators import ignore_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3DecoderLayer
from vllm.model_executor.models.qwen3_dspark import (
    Qwen3DSparkForCausalLM,
    Qwen3DSparkModel,
)
from vllm.model_executor.models.utils import maybe_prefix
from vllm.models.common.ops.fused_allreduce_rms_norm import fused_allreduce_rms_norm

from .linears import DraftGemm
from .model import (
    EMBED_ROWS,
    _gathered_linear,
    _prepared_embedding,
    context_overlap,
    defer_context_join,
    fast_markov,
    gather_draft_logits,
    mxfp8_dispatch,
    sharded_combine,
    shards_draft_logits,
)

DRAFT_ARCH = "Qwen3DSparkModel"


def _head_norm(norm, x: torch.Tensor, prefill: bool) -> torch.Tensor:
    """Per-head RMSNorm `norm(x)` of [tokens, heads, head_dim]. With the prefill
    backend, long steps take its bitwise replay of the stock kernel (whose
    8-thread blocks run ~20x over the byte floor at prefill sizes)."""
    if prefill and x.dim() == 3:
        from vllm.models.kimi_k3.nvidia.ops import prefill_glue

        weight = norm.weight.data
        if prefill_glue.use_head_rms_norm(x, weight):
            return prefill_glue.rms_norm(x, weight, norm.variance_epsilon)
    return norm(x)


def stock_attention_core(
    attn, qkv: torch.Tensor, positions: torch.Tensor, prefill: bool = False
):
    """`DFlashQwen3Attention.forward` between its qkv and o_proj GEMMs: the
    per-head q / k RMSNorm, RoPE, the value scale and the attention (with the K/V
    insert of the query block); [rows, q_size]. `prefill`: the `sm107_specialized`
    prefill backend is selected (its norm replays and split-KV draft attention
    take the calls they cover)."""
    q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
    q_shape, k_shape = q.shape, k.shape
    q = _head_norm(
        attn.q_norm,
        q.view(*q_shape[:-1], q_shape[-1] // attn.head_dim, attn.head_dim),
        prefill,
    ).view(q_shape)
    k = _head_norm(
        attn.k_norm,
        k.view(*k_shape[:-1], k_shape[-1] // attn.head_dim, attn.head_dim),
        prefill,
    ).view(k_shape)
    q, k = attn.rotary_emb(positions, q, k)
    if attn.v_scale is not None:
        v = v * attn.v_scale
    if prefill:
        out = _split_kv_attention(attn.attn, q, k, v)
        if out is not None:
            return out
    return attn.attn(q, k, v)


def _stock_attention(why: str, impl) -> None:
    """Log (once) why a draft attention call keeps the stock backend; None."""
    from vllm.logger import init_logger

    from ..shapes import count_drafter_stock

    count_drafter_stock(f"draft attention: {why.split(' ')[0]}", 0)
    init_logger(__name__).info_once(
        "Kimi K3 DSpark draft attention: stock path (%s: %s %s)",
        why,
        type(impl).__name__,
        getattr(impl, "vllm_flash_attn_version", None),
    )
    return None


def _split_kv_attention(layer, q, k, v) -> torch.Tensor | None:
    """The prefill backend's draft attention: the query block's K/V insert as the
    backend does it, then `draft_attention.attention` (FlashAttention 2 math,
    keys split over the window) in place of FlashAttention 2's one-split schedule.
    None where it does not cover the call (the caller runs the layer)."""
    from vllm.forward_context import get_forward_context, is_forward_context_available
    from vllm.models.kimi_k3.nvidia.specialized_prefill import draft_attention
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.flash_attn import (
        FlashAttentionImpl,
        FlashAttentionMetadata,
    )

    impl = getattr(layer, "impl", None)
    if (
        not is_forward_context_available()
        or type(impl) is not FlashAttentionImpl
        or impl.vllm_flash_attn_version != 2
        or impl.attn_type != AttentionType.DECODER
        or impl.kv_cache_dtype not in ("auto", "bfloat16")
        or impl.alibi_slopes is not None
        or impl.logits_soft_cap not in (None, 0, 0.0)
        or getattr(impl, "sinks", None) is not None
        or impl.kv_sharing_target_layer_name is not None
        or getattr(impl, "dcp_world_size", 1) != 1
        or q.dtype != torch.bfloat16
    ):
        return _stock_attention("layer/impl", impl)
    context = get_forward_context()
    meta = context.attn_metadata
    if isinstance(meta, list):
        meta = meta[0]
    if isinstance(meta, dict):
        meta = meta.get(layer.layer_name)
    slot_mappings = context.slot_mapping
    kv_cache = layer.kv_cache
    if (
        type(meta) is not FlashAttentionMetadata
        or not isinstance(meta.causal, bool)
        or meta.max_dcp_context_kv_len
        or getattr(meta, "use_cascade", False)
        or meta.rswa_prefix_lens is not None
        or meta.mm_prefix_query_range_tensor is not None
        or meta.num_actual_tokens > q.shape[0]
        or not isinstance(slot_mappings, dict)
        or not isinstance(kv_cache, torch.Tensor)
    ):
        why = (
            f"metadata {type(meta).__name__} causal "
            f"{getattr(meta, 'causal', None)!r} rows "
            f"{getattr(meta, 'num_actual_tokens', None)}/{q.shape[0]}"
        )
        return _stock_attention(why, impl)
    hd, nkv = impl.head_size, impl.num_kv_heads
    key_cache, value_cache = kv_cache.transpose(1, 2).split(hd, dim=-1)
    if not draft_attention.covers(
        meta.max_query_len, impl.num_heads, nkv, hd, key_cache, value_cache
    ):
        return _stock_attention("shape", impl)
    # The backend's window (FlashAttentionImpl.forward): a non-causal call
    # attends both sides of a causal sliding window; a causal call is the window
    # with no right side.
    left, right = impl.sliding_window
    if meta.causal:
        right = 0
    elif left >= 0 and right == 0:
        right = left
    tokens = q.shape[0]
    slots = slot_mappings.get(layer.layer_name)
    if slots is not None:
        impl.do_kv_cache_update(
            layer,
            k.view(tokens, nkv, hd),
            v.view(tokens, nkv, hd),
            kv_cache,
            slots,
        )
    alloc = torch.empty if meta.num_actual_tokens == tokens else torch.zeros
    out = alloc((tokens, impl.num_heads, hd), dtype=q.dtype, device=q.device)
    draft_attention.attention(
        q.view(tokens, impl.num_heads, hd),
        key_cache,
        value_cache,
        meta.block_table,
        meta.seq_lens,
        meta.query_start_loc,
        meta.max_query_len,
        impl.scale,
        (left, right),
        out,
    )
    return out.view(tokens, impl.num_heads * hd)


def _uncovered(states: torch.Tensor, why: str) -> bool:
    """Log (once) why a context step keeps the stock K/V path; False."""
    from vllm.logger import init_logger

    from ..shapes import count_drafter_stock

    count_drafter_stock(f"context K/V: {why}", states.shape[0])
    init_logger(__name__).info_once(
        "Kimi K3 DSpark context K/V: stock path at %d rows (%s)",
        states.shape[0],
        why,
    )
    return False


class SpecializedGqaDecoderLayer(DFlashQwen3DecoderLayer):
    """A DFlash Qwen3 layer whose o_proj and down_proj partial sums are reduced by
    the RMSNorm after them, with the attention split at o_proj (`attention_core`)
    so the fast path's sites can take the o_proj partials, and the fast path's
    fused attention (`fast_attention`, `fast_path.GqaAttention`) first."""

    def __init__(self, vllm_config: VllmConfig, *, config, layer_idx: int, **kwargs):
        super().__init__(vllm_config, config=config, layer_idx=layer_idx, **kwargs)
        self.layer_idx = layer_idx
        self.self_attn.o_proj.reduce_results = False
        self.mlp.down_proj.reduce_results = False
        # `forward(index, qkv, positions)`: the attention output, or None when the
        # call is not covered.
        self.fast_attention = None
        # The `sm107_specialized` prefill backend is selected (set by the model).
        self.prefill_kernels = False

    def attention_core(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        """The attention output before o_proj ([rows, q_size])."""
        attn = self.self_attn
        qkv, _ = attn.qkv_proj(hidden_states)
        fast = self.fast_attention
        if fast is not None:
            out = fast.forward(self.layer_idx, qkv, positions)
            if out is not None:
                return out
        return stock_attention_core(attn, qkv, positions, self.prefill_kernels)

    def attention(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        """This rank's partial o_proj output (not all-reduced)."""
        out, _ = self.self_attn.o_proj(self.attention_core(positions, hidden_states))
        return out


@ignore_torch_compile
class SpecializedQwen3DSparkModel(Qwen3DSparkModel):
    """`Qwen3DSparkModel` whose row-parallel outputs are reduced by the RMSNorm
    after them (`forward`), with the context step's norm in `combine`."""

    decoder_layer_cls = SpecializedGqaDecoderLayer

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config=vllm_config, start_layer_id=start_layer_id, prefix=prefix
        )
        self._context_kv_gemm: DraftGemm | None = None
        self._comm = None
        self._tp = None
        self._embed: list = []  # the target embedding, aliased after the load
        # The Rubin fast path's pieces (`fast_path.GqaDraftFastPath.build`): the
        # all-reduce + norm sites of the forward, the sharded context step, the
        # context K/V projection's split-K rows and the fused context K/V insert.
        self._fast_ar = None
        self._fast_context = None
        self._context_projection = None
        self._fast_context_kv = None
        # The `sm107_specialized` prefill backend's long-step kernels (module
        # docstring), on every layer too.
        from vllm.models.kimi_k3.nvidia.ops import prefill_glue

        self._prefill_kernels = prefill_glue.selected(vllm_config)
        for layer in self.layers:
            layer.prefill_kernels = self._prefill_kernels

    def combine(
        self, hidden_states: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """hidden_norm(fc(hidden_states)) [rows, hidden], written to `out` (a
        contiguous [rows, hidden] buffer) when given."""
        fast = self._fast_context
        if fast is not None:
            combined = fast.combine(hidden_states, out=out)
            if combined is not None:
                if out is None or combined is out:
                    return combined
                return out.copy_(combined)
        projected = self.fc(hidden_states.to(self.fc.params_dtype))
        return self.normalize(projected, out=out)

    def normalize(
        self, rows: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """`hidden_norm` with the stock context step's kernel (`ops.rms_norm`
        with the hidden norm's weight and the layers' epsilon,
        `DFlashQwen3Model._normalize_context_states`), or the prefill backend's
        bitwise replay of it on long context steps."""
        from vllm import _custom_ops as ops

        weight = self.hidden_norm.weight.data
        if out is None:
            out = torch.empty_like(rows)
        if self._prefill_kernels:
            from vllm.models.kimi_k3.nvidia.ops import prefill_glue

            if prefill_glue.use_rms_norm(rows, weight):
                return prefill_glue.rms_norm(rows, weight, self._rms_norm_eps, out=out)
        ops.rms_norm(out, rows, weight, self._rms_norm_eps)
        return out

    def _normalize_context_k(self, all_k: torch.Tensor) -> torch.Tensor:
        """The stock grouped per-layer K RMSNorm ([L, ctx, kv_heads, head_dim],
        weight [L, head_dim]); with the prefill backend, long context steps
        replay it per layer bitwise."""
        if self._prefill_kernels and all_k.dim() == 4:
            from vllm.models.kimi_k3.nvidia.ops import prefill_glue

            weights = self._k_norm_weights
            if prefill_glue.use_head_rms_norm(all_k[0], weights[0]):
                out = torch.empty_like(all_k)
                for layer in range(all_k.shape[0]):
                    prefill_glue.rms_norm(
                        all_k[layer],
                        weights[layer],
                        self._rms_norm_eps,
                        out=out[layer],
                    )
                return out
        return super()._normalize_context_k(all_k)

    def _normalize_context_states(self, context_states: torch.Tensor) -> torch.Tensor:
        if not self.use_aux_hidden_state:
            # (no `fc`: the context rows are the target's, normalized here as stock)
            return super()._normalize_context_states(context_states)
        # `combine` normalized the rows already.
        return context_states

    def _project_context_kv_token_major(
        self,
        context_states: torch.Tensor,
        num_ctx: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
    ) -> torch.Tensor:
        prepared = self._context_projection
        weight = self._fused_kv_weight
        if (
            prepared is not None
            and weight is not None
            and self._fused_kv_bias is None
            and num_ctx in prepared.kernels
            and context_states.is_contiguous()
            and torch.cuda.is_current_stream_capturing()
        ):
            # The fast path's split-K rows of the fused K/V weight.
            out = context_states.new_empty((num_ctx, weight.shape[0]))
            prepared.run(context_states, out)
            return out.view(num_ctx, num_layers, 2, num_kv_heads, head_dim)
        gemm = self._context_kv_gemm
        if gemm is None or gemm.weight is not weight or self._fused_kv_bias is not None:
            return super()._project_context_kv_token_major(
                context_states, num_ctx, num_layers, num_kv_heads, head_dim
            )
        normed = self._normalize_context_states(context_states).contiguous()
        out = torch.empty(num_ctx, gemm.n, dtype=normed.dtype, device=normed.device)
        gemm.run(normed, out)
        return out.view(num_ctx, num_layers, 2, num_kv_heads, head_dim)

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: torch.Tensor | list[torch.Tensor | None] | None = None,
    ) -> None:
        """The stock context K/V step on the normalized rows (`combine`), or the
        fast path's fused K/V insert (per-layer k_norm, RoPE, insert) when it
        covers this call."""
        if self._fused_context_kv(
            context_states, context_positions, context_slot_mapping
        ):
            return
        if self._prefill_kernels and self._store_context_kv_rows(
            context_states, context_positions, context_slot_mapping
        ):
            return
        super().precompute_and_store_context_kv(
            context_states, context_positions, context_slot_mapping
        )

    def _store_context_kv_rows(self, states, positions, slot_mapping) -> bool:
        """The prefill backend's context K/V step: the stock step with the K
        norm, the RoPE and the cache insert of every layer in one launch
        (`prefill_glue.ctx_kv_insert`), or one pass per layer
        (`prefill_glue.rope_store_kv`), both bitwise the stock grouped
        `rms_norm` + `rotary_embedding` + `reshape_and_cache_flash`, reading the
        K rows from the token-major projection (no layer-major copy). False
        (nothing done) where they do not cover the call."""
        from vllm.models.kimi_k3.nvidia.ops import prefill_glue
        from vllm.v1.attention.backend import AttentionType
        from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

        if (
            slot_mapping is None
            or not hasattr(self, "_num_attn_layers")
            or self._fused_kv_bias is not None
            or getattr(self.layers[0].self_attn, "v_scale", None) is not None
            or not self._rope_is_neox
            or self._rope_head_size != self._head_dim
            or positions.dtype != torch.int64
        ):
            return _uncovered(
                states,
                f"rope {self._rope_is_neox} positions {positions.dtype} "
                f"slots {slot_mapping is None}",
            )
        num_ctx, layers = states.shape[0], self._num_attn_layers
        nkv, hd = self._num_kv_heads, self._head_dim
        per_layer = isinstance(slot_mapping, (list, tuple))
        slots = [slot_mapping[i] if per_layer else slot_mapping for i in range(layers)]
        cos_sin = self._rope_cos_sin_cache
        if cos_sin.dtype != states.dtype:
            cos_sin = cos_sin.to(dtype=states.dtype)
        caches: list = []
        for i in range(layers):
            if slots[i] is None:
                caches.append(None)
                continue
            attn = self._attn_layers[i]
            impl = attn.impl
            if (
                type(impl).do_kv_cache_update
                is not FlashAttentionImpl.do_kv_cache_update
                or impl.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER)
                or impl.kv_cache_dtype not in ("auto", "bfloat16")
                or slots[i].numel() > num_ctx
                or not isinstance(attn.kv_cache, torch.Tensor)
            ):
                return _uncovered(
                    states,
                    f"KV cache layer {type(impl).__name__} {impl.attn_type} "
                    f"{impl.kv_cache_dtype} {type(attn.kv_cache).__name__} "
                    f"{slots[i].numel()}/{num_ctx}",
                )
            caches.append(attn.kv_cache.transpose(1, 2).split(hd, dim=-1))
        if all(c is None for c in caches):
            return _uncovered(states, "no slots")
        # Coverage on the K norm buffer (the projection's K / V row views differ
        # only in their row stride, 2 * L * nkv * hd elements: a multiple of 8).
        knorm = states.new_empty((num_ctx, nkv, hd))
        if not prefill_glue.use_head_rms_norm(knorm, self._k_norm_weights[0]):
            return _uncovered(states, "K norm shape")
        for i, cache in enumerate(caches):
            if cache is None:
                continue
            n = slots[i].numel()
            if not prefill_glue.use_rope_store_kv(
                knorm[:n], knorm[:n], positions, cos_sin, slots[i], *cache
            ):
                return _uncovered(states, "cache insert layout")
        kv = self._project_context_kv_token_major(states, num_ctx, layers, nkv, hd)
        if tuple(kv.shape) != (num_ctx, layers, 2, nkv, hd) or not kv.is_contiguous():
            raise RuntimeError(
                "Kimi K3 DSpark context K/V: projection layout "
                f"{tuple(kv.shape)} / {kv.stride()} after the coverage check"
            )
        weights = [self._k_norm_weights[i] for i in range(layers)]
        eps = self._rms_norm_eps
        if prefill_glue.use_ctx_kv_insert(
            kv, weights, eps, positions, cos_sin, slots, caches
        ):
            # Every layer's K norm + RoPE + insert in one launch (bitwise the
            # per-layer pair below).
            prefill_glue.ctx_kv_insert(
                kv, weights, eps, positions, cos_sin, slots, caches
            )
            return True
        for i in range(layers):
            if caches[i] is None:
                continue
            n = slots[i].numel()
            prefill_glue.rms_norm(kv[:, i, 0], weights[i], eps, out=knorm)
            key_cache, value_cache = caches[i]
            args = (knorm[:n], kv[:n, i, 1], positions, cos_sin, slots[i])
            if not prefill_glue.use_rope_store_kv(*args, key_cache, value_cache):
                raise RuntimeError(
                    f"Kimi K3 DSpark context K/V: layer {i} insert not covered"
                )
            prefill_glue.rope_store_kv(*args, key_cache, value_cache)
        return True

    def _fused_context_kv(self, states, positions, slot_mapping) -> bool:
        fast = self._fast_context_kv
        if (
            fast is None
            or slot_mapping is None
            or not hasattr(self, "_num_attn_layers")
            or not torch.cuda.is_current_stream_capturing()
        ):
            return False
        if isinstance(slot_mapping, (list, tuple)):
            if any(s is None for s in slot_mapping):
                return False
            if len({s.data_ptr() for s in slot_mapping}) != 1:
                fast.uncovered_context(
                    states.shape[0], "draft layers in several KV-cache groups"
                )
                return False
            slot_mapping = slot_mapping[0]
        num_ctx = states.shape[0]
        kv = self._project_context_kv_token_major(
            states, num_ctx, self._num_attn_layers, self._num_kv_heads, self._head_dim
        )
        return fast.store_context(kv.view(num_ctx, -1), positions, slot_mapping)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`DFlashQwen3Model.forward` with explicit reductions (see the class)."""
        from .comm import ROWS_CAP

        fast = self._fast_ar
        if fast is not None and input_embeds is None:
            # The fast path's Lamport all-reduce + norm sites.
            out = fast.run(self, input_ids, positions)
            if out is not None:
                return out
        comm = self._comm
        rows = input_ids.shape[0] if input_embeds is None else input_embeds.shape[0]
        first_norm = self.layers[0].input_layernorm
        embed = None
        if (
            comm is not None
            and input_embeds is None
            and not self.has_separate_mask_embedding
            and 1 <= rows <= min(EMBED_ROWS, ROWS_CAP)
            and first_norm.weight.dtype == torch.bfloat16
        ):
            if not self._embed:
                self._embed.append(_prepared_embedding(self, self._tp))
            embed = self._embed[0]
        if embed is not None:
            partial = torch.empty(
                (rows, embed.weight.shape[1]),
                dtype=embed.weight.dtype,
                device=input_ids.device,
            )
            embed.kernels[input_ids.dtype](
                input_ids, embed.weight, partial, embed.start, embed.vocab
            )
            out = comm.ar_norm(partial, None, first_norm, 0)
            assert out is not None, (tuple(partial.shape), partial.dtype)
            hidden, residual = out
        else:
            if input_embeds is None:
                input_embeds = self.embed_input_ids(input_ids)
            residual = input_embeds
            hidden = first_norm(input_embeds)
        for index, layer in enumerate(self.layers):
            if index > 0:
                hidden, residual = fused_allreduce_rms_norm(
                    hidden, residual, layer.input_layernorm
                )
            hidden = layer.attention(positions, hidden)
            hidden, residual = fused_allreduce_rms_norm(
                hidden, residual, layer.post_attention_layernorm
            )
            hidden = layer.mlp(hidden)
        hidden, _ = fused_allreduce_rms_norm(hidden, residual, self.norm)
        return hidden


class SpecializedQwen3DSparkForCausalLM(Qwen3DSparkForCausalLM):
    """The stock GQA DSpark drafter with the changes listed above, built in place
    of `Qwen3DSparkForCausalLM` (`model.register`). Same weights and names."""

    model_cls = SpecializedQwen3DSparkModel
    # The speculator keeps only the context rows the sliding-window layers read
    # (the readable-row trim).
    trims_unread_context_rows = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        backbone = self.model
        if getattr(backbone, "use_aux_hidden_state", False):
            proj = _gathered_fc(backbone.fc, maybe_prefix(prefix, "model"))
            if proj is not None:
                backbone.fc = proj
        self._vllm_config = vllm_config
        # The Rubin fast path (fast_path.GqaDraftFastPath), built after the load.
        self._fast_path = None

    def combine_hidden_states(
        self, hidden_states: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """hidden_norm(fc(cat(aux))): the context rows, normalized (module
        docstring); written to `out` ([rows, hidden], contiguous) when given."""
        if not self.model.use_aux_hidden_state:
            combined = super().combine_hidden_states(hidden_states)
            return combined if out is None else out.copy_(combined)
        needs_squeeze = hidden_states.dim() == 1
        if needs_squeeze:
            hidden_states = hidden_states.unsqueeze(0)
        expected = self.model.fc.input_size
        if hidden_states.shape[-1] != expected:
            raise ValueError(
                f"DSpark drafter expects {expected} concatenated aux hidden "
                f"features but received {hidden_states.shape[-1]}."
            )
        if out is not None and (
            needs_squeeze
            or not out.is_contiguous()
            or out.shape != (hidden_states.shape[0], self.model.fc.output_size)
        ):
            raise ValueError(
                f"DSpark combine: out {tuple(out.shape)} / {out.stride()} for "
                f"{tuple(hidden_states.shape)} rows"
            )
        result = self.model.combine(hidden_states, out=out)
        return result.squeeze(0) if needs_squeeze else result

    def combine_aux_rows(self, aux_hidden_states, start, end, out) -> None:
        """`out` = combine_hidden_states(cat(aux rows [start, end))) (rows
        sharded over the TP group only for a replicated `fc`: `sharded_combine`)."""
        sharded_combine(
            aux_hidden_states,
            start,
            end,
            out,
            self.combine_hidden_states,
            self.model.fc,
        )

    def compute_draft_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._fast_path is not None:
            # The fast path's measured choice: the stock LM head.
            return super().compute_draft_logits(hidden_states)
        from .linears import draft_logits

        return draft_logits(self, hidden_states)

    def sample_sequential(self, speculator, num_reqs, head_hidden) -> bool:
        """The speculator asks the model for its own Markov sampling first: the
        fast path's fused kernels, else upstream's Triton ones."""
        if fast_markov(self, speculator, num_reqs, head_hidden):
            return True
        from .markov import sample_sequential as fused

        return fused(speculator, self, num_reqs, head_hidden)

    def context_overlap(self, num_reqs: int) -> bool:
        """The speculator's FULL-graph context step may run on a side stream,
        joined before the first draft layer's attention core
        (`model.context_overlap`)."""
        return context_overlap(self, num_reqs)

    def defer_context_join(self, ready: torch.cuda.Event) -> None:
        defer_context_join(self, ready)

    @property
    def shards_draft_logits(self) -> bool:
        return shards_draft_logits(self)

    def gather_draft_logits(self, draft_logits, slots) -> None:
        gather_draft_logits(self, draft_logits, slots)

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        mxfp8_dispatch(self, self._vllm_config)
        _after_loading(self)


def _gathered_fc(fc, prefix: str):
    """`fc` column-parallel with a gathered output when TP > 1 divides it,
    replacing the replicated one before the weights load; None keeps it."""
    from vllm.distributed import get_tensor_model_parallel_world_size

    tp = get_tensor_model_parallel_world_size()
    if tp <= 1 or fc.output_size % tp != 0:
        return None
    return _gathered_linear()(
        fc.input_size,
        fc.output_size,
        bias=False,
        gather_output=False,
        return_bias=False,
        params_dtype=fc.params_dtype,
        quant_config=fc.quant_config,
        prefix=maybe_prefix(prefix, "fc"),
    )


def _after_loading(model) -> None:
    """Build the Rubin fast path, or else route the drafter's linears and its
    fused context K/V projection through DraftGemm and build its collectives
    (every TP rank, in the same order)."""
    from vllm.distributed import get_tp_group
    from vllm.logger import init_logger

    from . import comm as comm_module
    from . import linears
    from .fast_path import GqaDraftFastPath

    model._fast_path = GqaDraftFastPath.build(model._vllm_config, model)
    if model._fast_path is not None:
        init_logger(__name__).info_once(
            "Specialized GQA DSpark drafter: Rubin fast path"
        )
        return
    backbone = model.model
    n = linears.install(backbone)
    weight = backbone._fused_kv_weight
    if weight is not None and backbone._fused_kv_bias is None:
        gemm = DraftGemm(weight)
        if gemm.eligible:
            backbone._context_kv_gemm = gemm
            n += 1
    tp = get_tp_group()
    comm = comm_module.build(model, tp)
    if comm is not None:
        if hasattr(type(backbone.fc), "comm"):
            backbone.fc.comm = comm
        model._drafter_comm = comm
        backbone._comm, backbone._tp = comm, tp
    init_logger(__name__).info_once(
        "Specialized GQA DSpark drafter: %d linears on DraftGemm, collectives %s",
        n,
        "mailbox" if comm is not None else "stock",
    )
