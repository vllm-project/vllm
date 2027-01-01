# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``VLLM_K31_BEAT_CTXKV``: a DFlash-family draft's context K/V store
(``DFlashQwen3Model.precompute_and_store_context_kv``) runs its K norm, RoPE
and per-layer cache writes as one launch (``ops/ctx_kv_store``) after the
stock K/V projection. Off for anything the launch does not serve (quantized or
non-TRITON_ATTN caches, V scales, partial RoPE, a layer without a slot
mapping), which runs stock; why is logged once."""

import functools

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.specialized_decode.levers import CTXKV, lever_on, wrap

logger = init_logger(__name__)

# Set on the model: None when the launch serves it, else why not.
_REASON = "_k31_ctxkv_why_not"


def install() -> None:
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Model

    wrap(DFlashQwen3Model, "precompute_and_store_context_kv", _wrap_precompute)


def model_why_not(model) -> str | None:
    """Why the model's draft layers are outside the launch (None: inside)."""
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

    if not hasattr(model, "_num_attn_layers"):
        return "context K/V buffers not built"
    if getattr(model.layers[0].self_attn, "v_scale", None) is not None:
        return "V scale"
    cache = model._rope_cos_sin_cache
    if cache.dim() != 2 or cache.shape[-1] != model._head_dim:
        return "partial RoPE"
    if model._rope_head_size != model._head_dim:
        return "RoPE head size differs from the head dim"
    if model._head_dim & (model._head_dim - 1) or model._num_kv_heads & (
        model._num_kv_heads - 1
    ):
        return "head dim or KV heads not a power of 2"
    if model._k_norm_weights.shape != (model._num_attn_layers, model._head_dim):
        return "K norm weights"
    for attn in model._attn_layers:
        impl = attn.impl
        if not isinstance(impl, TritonAttentionImpl):
            return f"draft attention {type(impl).__name__}"
        if impl.attn_type != AttentionType.DECODER:
            return f"attention type {impl.attn_type}"
        if impl.kv_cache_dtype != "auto" or impl._is_per_token_head_quant:
            return f"KV cache dtype {impl.kv_cache_dtype}"
    return None


def _why_not(model, context_slot_mapping) -> str | None:
    from vllm.models.kimi_k3.amd.ops import ctx_kv_store

    why = getattr(model, _REASON, "")
    if why == "":
        why = model_why_not(model)
        if hasattr(model, "_num_attn_layers"):
            setattr(model, _REASON, why)
    if why is not None:
        return why
    if isinstance(context_slot_mapping, (list, tuple)) and any(
        s is None for s in context_slot_mapping
    ):
        return "a layer without a slot mapping"
    return ctx_kv_store.layout_why_not(
        [a.kv_cache for a in model._attn_layers],
        model._num_kv_heads,
        model._head_dim,
    )


def warmup_release(spec, words: torch.Tensor) -> None:
    """Compile the C1 side-stream producer without a projection or a ticket."""
    if not lever_on(CTXKV):
        return
    try:
        why = _warmup_release(spec, words)
    except Exception:
        logger.warning("K31_VERIFY_WARMUP context release JIT failed", exc_info=True)
        return
    if why is not None:
        logger.warning("K31_VERIFY_WARMUP skipped context release: %s", why)
        return
    logger.info("K31_VERIFY_WARMUP compiled BF16 context release")


def _warmup_release(spec, words: torch.Tensor) -> str | None:
    from vllm.models.kimi_k3.amd.ops import ctx_kv_store

    from . import query_ticket

    side = getattr(spec, "_sd_side", None)
    if side is None or len(spec.draft_kv_cache_group_ids) != 1:
        return "expected a single side-context group"
    if torch.cuda.is_current_stream_capturing():
        return "active graph capture"
    model = spec.model.model
    why = model_why_not(model)
    if why is not None:
        return why
    layers = model._attn_layers
    if (
        (model._num_attn_layers, model._num_kv_heads, model._head_dim) != (5, 2, 64)
        or len(layers) != 5
        or spec.hidden_states.dtype != torch.bfloat16
    ):
        return "unsupported C1 context geometry or dtype"
    caches = [a.kv_cache for a in layers]
    if not query_ticket.bf16_context() or caches[0].dtype != torch.bfloat16:
        return "unsupported context cache for the C1 ticket"
    why = ctx_kv_store.layout_why_not(caches, 2, 64)
    if why is not None:
        return why

    # Match sidectx.launch without running a slot remap. For a single
    # group all five layers consume the same first eight positions/slots.
    (gid,) = spec.draft_kv_cache_group_ids
    slots = side.ctx_slots
    for group in spec.attn_groups[gid]:
        if group.kernel_slot_mapping is not None:
            if group.kernel_block_stride:
                slots = side.kslots
            break
    slots = slots[0, :8]
    positions = side.ctx_pos[:8]
    if any(
        t.shape != (8,) or t.dtype != torch.int64 or not t.is_contiguous()
        for t in (positions, slots)
    ):
        return "unexpected context positions or slots"

    # Warm the same pointer and stride specializations as the real store.
    # The transient GEMM output and int32 ticket are fresh aligned tensors.
    kv = spec.hidden_states.new_empty((8, 5, 2, 2, 64))
    norms, rope = model._k_norm_weights, model._rope_cos_sin_cache
    if (
        norms.dtype not in (torch.bfloat16, torch.float32)
        or not norms.is_contiguous()
        or rope.dtype not in (torch.bfloat16, torch.float32)
        or rope.stride(-1) != 1
    ):
        return "unexpected K norm or rotary cache layout"
    if (
        kv.data_ptr() % 16
        or words.data_ptr() % 16
        or any(t.device != kv.device for t in (positions, slots, norms, rope, *caches))
    ):
        return "unexpected context device or alignment"
    ctx_kv_store.store_context_kv(
        kv,
        positions,
        norms,
        rope,
        model._rms_norm_eps,
        model._rope_is_neox,
        caches,
        [slots] * 5,
        release=(words, 17),
        warmup=True,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import ctx_proj

    ctx_proj.prepare(kv.device)
    return None


def _wrap_precompute(stock):
    @functools.wraps(stock)
    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping=None,
    ) -> None:
        if context_slot_mapping is None or not lever_on(CTXKV):
            return stock(self, context_states, context_positions, context_slot_mapping)
        why = _why_not(self, context_slot_mapping)
        if why is not None:
            logger.info_once("Draft context K/V store launch off: %s", why)
            return stock(self, context_states, context_positions, context_slot_mapping)
        from vllm.models.kimi_k3.amd.ops import ctx_kv_store

        logger.info_once(
            "Draft context K/V store: one launch for %d layers",
            self._num_attn_layers,
        )
        L, nkv, hd = self._num_attn_layers, self._num_kv_heads, self._head_dim
        from vllm.models.kimi_k3.amd.specialized_decode.runtime import ctx_proj

        # K31_CTX_PROJ: the K/V projection GEMM as a latency-optimised launch.
        all_kv = ctx_proj.project_kv(self, context_states)
        if all_kv is None:
            all_kv = self._project_context_kv_token_major(
                context_states, context_states.shape[0], L, nkv, hd
            )
        if all_kv.stride()[1:] != (2 * nkv * hd, nkv * hd, hd, 1):
            all_kv = all_kv.contiguous()
        if not isinstance(context_slot_mapping, (list, tuple)):
            context_slot_mapping = [context_slot_mapping] * L
        ticket = None
        if hasattr(context_positions, "_sd_ctx_offer"):
            from . import query_ticket

            # _why_not validated every cache against the first one's
            # dtype and physical layout.
            ticket = query_ticket.producer(
                context_positions,
                all_kv,
                bf16_cache=self._attn_layers[0].kv_cache.dtype == torch.bfloat16,
            )
        ctx_kv_store.store_context_kv(
            all_kv,
            context_positions,
            self._k_norm_weights,
            self._rope_cos_sin_cache,
            self._rms_norm_eps,
            self._rope_is_neox,
            [a.kv_cache for a in self._attn_layers],
            list(context_slot_mapping),
            release=ticket.args if ticket is not None else None,
        )
        if ticket is not None:
            # Must remain the final operation on the producer stream.
            ticket.released = True

    return precompute_and_store_context_kv
