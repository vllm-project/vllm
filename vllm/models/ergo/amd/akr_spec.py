# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's `amd_kernels` routes for the LM head and the DSpark drafter
(`kernel_config.amd_kernels`).

- `ergo_lm_head`: the TP8 lm_head shard GEMM (`gemm.bf16_gemm`, [32768, 8192])
  in the kernel's load-time layout. The layout is a bit-exact permutation of
  `lm_head.weight` done IN PLACE at load, so every reader of the weight goes
  through `ErgoShuffledLmHeadMethod.apply` (the head's quant method): target
  `compute_logits` / `compute_logits_local`, prompt logprobs, and the DSpark
  draft (which shares the module). Nothing may read `lm_head.weight` as rows.
- `ergo_draft_markov`: the k sequential DSpark Markov steps in one launch
  (`sampling.markov_chain`) on the gathered draft logits; the draft-logits cache
  stays replicated, so any verify step can run the stock sampler.
- `ergo_draft_markov_sharded`: with an FP32 draft head (the amd-kernels chains
  take BF16 logits), the draft lm_head on its vocab shard plus the Markov steps
  over the 8 shards in Triton (`akr_markov_fp32.py`), writing the replicated
  FP32 cache.
- `ergo_draft_attention`: the drafter's sliding-window draft-block attention
  (`swa_draft_block_bf16kv_gqa8_d128_w32k`) in place of TRITON_ATTN.
- `ergo_draft_context_store`: K norm + RoPE + the 5 layers' context K/V cache
  inserts in one launch (`attention.kv_norm_rope_insert_multilayer`).

The mono decode kernel replaces only the target forward, so these routes serve
steps of every size, also those the mono serves. Each call checks its entry's
blocker and logs once when it runs stock.
"""

import torch

from vllm.logger import init_logger
from vllm.model_executor.amd_kernels_routes import AmdKernelsRoutes, covered
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)

logger = init_logger(__name__)

ROUTES = AmdKernelsRoutes(
    "ergo_spec",
    (
        "ergo_lm_head",
        "ergo_draft_markov",
        "ergo_draft_markov_sharded",
        "ergo_draft_attention",
        "ergo_draft_context_store",
    ),
)

VOCAB = 262144
TP = 8
VOCAB_SHARD = VOCAB // TP


def is_ergo(vllm_config) -> bool:
    mc = getattr(vllm_config, "model_config", None)
    hf = getattr(mc, "hf_config", None)
    return getattr(hf, "model_type", None) == "ergo"


# -- ergo_lm_head ---------------------------------------------------------------


class ErgoShuffledLmHeadMethod(UnquantizedEmbeddingMethod):
    """The lm_head's quant method with route `ergo_lm_head`: after loading, the
    weight is permuted in place into `gemm.bf16_gemm`'s shuffled layout and
    every projection runs that GEMM. Where the weight did not take the layout
    (no package for its shape) it is the stock method."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        layer.akr_shuffled = False
        if not ROUTES.on("ergo_lm_head"):
            return
        reason = lm_head_blocker(layer)
        if reason is not None:
            logger.info("amd_kernels ergo_lm_head: stock lm_head (%s)", reason)
            return
        from amd_kernels.gemm import (
            bf16_gemm_shuffle_weight_,
            prepare_bf16_gemm,
            warmup_bf16_gemm,
        )

        w = layer.weight.data
        handle = prepare_bf16_gemm(w, shuffle=False, warm_up=False)
        if isinstance(handle, str):
            logger.info("amd_kernels ergo_lm_head: stock lm_head (%s)", handle)
            return
        bf16_gemm_shuffle_weight_(w)
        layer.akr_shuffled = True
        try:
            warmup_bf16_gemm(w.device, *w.shape, True)
        except Exception as e:
            unshuffle_lm_head_(layer)
            ROUTES.fail("ergo_lm_head", f"warm-up: {type(e).__name__}: {e}")
            return
        logger.info_once(
            "amd_kernels ergo_lm_head: lm_head %s in the shuffled layout",
            tuple(w.shape),
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not getattr(layer, "akr_shuffled", False):
            return super().apply(layer, x, bias)
        from amd_kernels.gemm import bf16_gemm, bf16_gemm_blocker

        w = layer.weight
        x2 = x.reshape(-1, x.shape[-1])
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        reason = (
            "a bias" if bias is not None else bf16_gemm_blocker(x2, w, shuffled=True)
        )
        if reason is None:
            out = bf16_gemm(x2, w, shuffled=True)
            return out.view(*x.shape[:-1], w.shape[0])
        # Correct but slow: the weight is not in row layout any more.
        logger.warning_once(
            "amd_kernels ergo_lm_head: a call the shuffled GEMM declines (%s) "
            "unshuffles the lm_head weight per call",
            reason,
        )
        from amd_kernels.gemm.bf16_n32768_k8192.host import unshuffle_weight

        return torch.nn.functional.linear(x, unshuffle_weight(w), bias)


def lm_head_blocker(layer: torch.nn.Module) -> str | None:
    """Why the lm_head cannot take the shuffled layout (load-time checks)."""
    from vllm.config import get_current_vllm_config_or_none

    cfg = get_current_vllm_config_or_none()
    head_dtype = getattr(getattr(cfg, "model_config", None), "head_dtype", None)
    if head_dtype not in (None, torch.bfloat16):
        # LogitsProcessor._apply_head reads the weight itself for another dtype
        return f"head_dtype {head_dtype}"
    w = getattr(layer, "weight", None)
    if w is None or not w.is_cuda or w.dtype != torch.bfloat16:
        return "not a bf16 GPU weight"
    if getattr(layer, "bias", None) is not None:
        return "the lm_head has a bias"
    from amd_kernels.gemm import bf16_gemm_weight_blocker

    return bf16_gemm_weight_blocker(w.data)


def unshuffle_lm_head_(layer: torch.nn.Module) -> None:
    from amd_kernels.gemm.bf16_n32768_k8192.host import unshuffle_weight

    w = layer.weight.data
    w.copy_(unshuffle_weight(w))
    layer.akr_shuffled = False


def install_lm_head_method(lm_head: torch.nn.Module) -> None:
    """Give an unquantized lm_head the route's quant method (model
    construction; the shuffle happens in its process_weights_after_loading)."""
    if not ROUTES.on("ergo_lm_head"):
        return
    if type(lm_head.quant_method) is not UnquantizedEmbeddingMethod:
        logger.info(
            "amd_kernels ergo_lm_head: stock lm_head (quant method %s)",
            type(lm_head.quant_method).__name__,
        )
        return
    lm_head.quant_method = ErgoShuffledLmHeadMethod()


def _make_model_state_cls():
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    class ErgoRocmModelState(DefaultModelState):
        """DefaultModelState plus the health check of the FP32 sharded Markov
        chain (`ergo_draft_markov_sharded`)."""

        def compute_sample_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
            markov = getattr(_SPECULATOR, "akr_sharded_markov", None)
            if hasattr(markov, "poll_health"):
                # fail-stop on a peer timeout
                markov.poll_health()
            return super().compute_sample_logits(hidden_states)

    return ErgoRocmModelState


_MODEL_STATE_CLS = None


def model_state_cls():
    global _MODEL_STATE_CLS
    if _MODEL_STATE_CLS is None:
        _MODEL_STATE_CLS = _make_model_state_cls()
    return _MODEL_STATE_CLS


# -- DSpark drafter ---------------------------------------------------------------


def markov_static_reason(spec, model, dtype=torch.bfloat16) -> str | None:
    """Why a fused Markov chain with a `dtype` draft-logits cache cannot serve
    this speculator (load time)."""
    if not getattr(spec, "_fuse_markov_bias", False):
        return "the Markov bias is not fusable for this speculator"
    if spec.use_confidence_head:
        return "the confidence head needs the per-step Markov embeddings"
    if getattr(spec, "_draft_topk", None) is not None:
        return "top-k draft vocabulary"
    if getattr(spec, "_d2t_scatter_index", None) is not None:
        return "reduced draft vocabulary"
    if getattr(spec, "use_fp64_gumbel", False):
        return "fp64 Gumbel"
    if not spec.sample_from_anchor:
        return "drafts not sampled from the anchor"
    if getattr(model, "has_recurrent_markov_head", False):
        return "a recurrent Markov head"
    if hasattr(model, "apply_output_logit_transform"):
        return "an output logit transform"
    if model.logits_processor.scale != 1.0 or model.logits_processor.soft_cap:
        return "scaled draft logits"
    cache = spec.draft_logits
    if cache is None or cache.row_mapping is not None:
        return "no replicated draft-logits cache"
    if cache.values.dtype != dtype:
        return f"the draft-logits cache is {cache.values.dtype}, not {dtype}"
    head = model.model.markov_head
    for w in (head.markov_w1.weight, head.markov_w2.weight):
        if w.dtype != torch.bfloat16 or not w.is_contiguous():
            return "the Markov weights are not contiguous bf16"
    if tuple(head.markov_w1.weight.shape) != (VOCAB, 256):
        return f"markov_w1 {tuple(head.markov_w1.weight.shape)}"
    return None


class ReplicatedMarkov:
    """Route `ergo_draft_markov`: `sampling.markov_chain` on the gathered draft
    logits, writing the replicated cache."""

    def __init__(self, spec, model) -> None:
        from amd_kernels.sampling import markov_chain_shapes, warmup_markov_chain

        self.spec = spec
        self.model = model
        w1 = model.model.markov_head.markov_w1.weight
        key = (*w1.shape, spec.num_speculative_steps)
        if key not in markov_chain_shapes():
            raise ValueError(f"no markov_chain package for {key}")
        warmup_markov_chain(
            w1.device,
            *key,
            idx_dtype=torch.int64,
            ids_dtype=spec.input_buffers.input_ids.dtype,
        )

    def __call__(
        self, base_logits, prev, idx_map, sample_pos, out_tokens, prev_indices
    ) -> bool:
        from amd_kernels.sampling import markov_chain, markov_chain_blocker

        n, steps, vocab = base_logits.shape
        if prev_indices is None:
            return False
        if base_logits.dtype != torch.bfloat16 or not base_logits.is_contiguous():
            return covered("ergo_draft_markov", "the base logits are not bf16 rows")
        spec = self.spec
        head = self.model.model.markov_head
        args = (
            base_logits.reshape(n * steps, vocab),
            head.markov_w1.weight.data,
            head.markov_w2.weight.data,
            prev,
            prev_indices,
            idx_map,
            sample_pos,
            spec.temperature,
            spec.seeds,
            spec.draft_logits.values,
            out_tokens,
        )
        if not covered("markov_chain", markov_chain_blocker(*args)):
            return False
        markov_chain(*args)
        # a row without a finite logit may get an out-of-vocabulary id; keep
        # the embedding lookups downstream in range
        out_tokens[:n].clamp_(max=vocab - 1)
        return True


# The DSpark speculator of this process (the model state polls its FP32 chain).
_SPECULATOR = None


def bind_drafter(spec, target_model) -> None:
    """Bind the drafter routes on a DSpark speculator whose target is Ergo
    (load time, before graph capture; every TP rank runs it)."""
    global _SPECULATOR
    if not ROUTES.routes() or not is_ergo(spec.vllm_config):
        return
    _SPECULATOR = spec
    model = spec.model
    spec.akr_markov = None
    spec.akr_sharded_markov = None
    _bind_markov(spec, model)
    _bind_attention(spec, model)
    _bind_context_store(spec, model)


def _bind_markov(spec, model) -> None:
    cache = spec.draft_logits
    if cache is not None and cache.values.dtype == torch.float32:
        _bind_fp32_markov(spec, model, ROUTES.on("ergo_draft_markov_sharded"))
        return
    if not ROUTES.on("ergo_draft_markov"):
        return
    reason = markov_static_reason(spec, model)
    if reason is not None:
        logger.info("amd_kernels ergo_draft_markov: stock Markov loop (%s)", reason)
        return
    try:
        spec.akr_markov = ReplicatedMarkov(spec, model)
        logger.info("amd_kernels ergo_draft_markov: on")
    except Exception as e:
        logger.exception("amd_kernels ergo_draft_markov failed")
        ROUTES.fail("ergo_draft_markov", f"{type(e).__name__}: {e}")


def _bind_fp32_markov(spec, model, sharded: bool) -> None:
    """An FP32 draft head: the amd-kernels chains take BF16 logits, so
    `ergo_draft_markov_sharded` runs the Triton chain of `akr_markov_fp32`
    (replicated FP32 cache)."""
    reason = (
        ("route ergo_draft_markov_sharded off" if not sharded else None)
        or markov_static_reason(spec, model, torch.float32)
        or _sharded_reason(spec, model)
    )
    if reason is not None:
        logger.info("amd_kernels ergo_draft_markov: stock Markov loop (%s)", reason)
        return
    from vllm.models.ergo.amd.akr_markov_fp32 import Fp32ShardedMarkov

    try:
        handle = Fp32ShardedMarkov(spec, model, VOCAB_SHARD)
        handle.warm_up()
        spec.akr_sharded_markov = handle
    except Exception as e:
        logger.exception("amd_kernels ergo_draft_markov_sharded failed")
        ROUTES.fail("ergo_draft_markov_sharded", f"{type(e).__name__}: {e}")
        raise
    logger.info("amd_kernels ergo_draft_markov_sharded: on (FP32 draft head, Triton)")


def _sharded_reason(spec, model) -> str | None:
    from vllm.distributed import get_tp_group

    if get_tp_group().world_size != TP:
        return f"TP {get_tp_group().world_size}"
    if spec.draft_logits.values.shape[2] != VOCAB:
        return f"draft vocab {spec.draft_logits.values.shape[2]}"
    lm_head = getattr(model, "lm_head", None)
    if getattr(lm_head, "tp_size", None) != TP:
        return "the draft lm_head is not vocab-parallel over TP8"
    if getattr(spec, "draft_watermarker", None) is not None:
        return "draft watermarking"
    if spec.acceptance_estimator is not None:
        return "the acceptance estimator"
    if spec.shared_head_dtype is not None:
        return "a draft dtype other than the shared head's"
    return None


# -- ergo_draft_attention ---------------------------------------------------------

SWA_WINDOW = 32768


class DraftAttention:
    """Route `ergo_draft_attention` of one draft layer."""

    def __init__(self, layer, ql: int, max_reqs: int) -> None:
        self.ql = ql
        self.max_reqs = max_reqs
        self.window = int(layer.sliding_window)
        self.causal = bool(layer.causal)


def draft_attention_reason(attn_module, ql: int) -> str | None:
    """Why a DFlashQwen3Attention layer cannot take the draft-block kernel."""
    attn = attn_module.attn
    if attn.attn_backend.get_name() != "TRITON_ATTN":
        return f"backend {attn.attn_backend.get_name()}"
    if (attn_module.num_heads, attn_module.num_kv_heads, attn_module.head_dim) != (
        8,
        1,
        128,
    ):
        return (
            f"heads {attn_module.num_heads}/{attn_module.num_kv_heads}/"
            f"{attn_module.head_dim}"
        )
    if attn_module.sliding_window != SWA_WINDOW:
        return f"window {attn_module.sliding_window}"
    if attn.kv_cache_dtype not in ("auto", "bfloat16"):
        return f"KV cache {attn.kv_cache_dtype}"
    if attn_module.attention_sink_bias is not None or attn_module.v_scale is not None:
        return "attention sinks or a v scale"
    if attn.kv_sharing_target_layer_name is not None:
        return "a shared KV cache"
    if getattr(attn_module, "fuse_qknorm_rope_kv_insert", False):
        return "the fused QK-norm/RoPE/KV insert"
    if not 1 <= ql <= 8:
        return f"{ql} query rows per request"
    return None


def _bind_attention(spec, model) -> None:
    if not ROUTES.on("ergo_draft_attention"):
        return
    ql = spec.num_query_per_req
    layers = [layer.self_attn for layer in model.model.layers]
    reasons = {draft_attention_reason(a, ql) for a in layers} - {None}
    if reasons:
        logger.info("amd_kernels ergo_draft_attention: stock attention (%s)", reasons)
        return
    for a in layers:
        # the module's forward branches on it, the op reads it off the layer
        a.akr_draft_attention = a.attn.akr_draft_attention = DraftAttention(
            a, ql, spec.max_num_reqs
        )
    logger.info(
        "amd_kernels ergo_draft_attention: on (%d layers, ql %d)", len(layers), ql
    )


def warm_up_drafter(spec) -> None:
    """Compile the draft-attention variants for the allocated caches and build
    the context store's pointer table, before the draft graphs are captured."""
    model = getattr(spec, "model", None)
    # Only the drafter bind_drafter accepted (an Ergo target); other DSpark
    # targets (e.g. DeepSeek-V4.1) have nothing bound here.
    if model is None or _SPECULATOR is not spec or not ROUTES.routes():
        return
    layers = [layer.self_attn for layer in model.model.layers]
    bound = [a for a in layers if getattr(a, "akr_draft_attention", None)]
    if bound:
        from amd_kernels.attention.swa_draft_block_bf16kv_gqa8_d128_w32k import (
            warmup_swa_draft_block_bf16kv,
        )

        try:
            for bs, causal in {(a.attn.kv_cache.shape[2], a.causal) for a in bound}:
                h = bound[0].akr_draft_attention
                warmup_swa_draft_block_bf16kv(
                    bound[0].attn.kv_cache.device,
                    h.ql,
                    SWA_WINDOW,
                    int(bs),
                    h.max_reqs,
                    causal=causal,
                )
        except Exception as e:
            logger.exception("amd_kernels ergo_draft_attention: warm-up failed")
            ROUTES.fail("ergo_draft_attention", f"{type(e).__name__}: {e}")
            for a in bound:
                a.attn.akr_draft_attention = None
    inner = model.model
    if getattr(inner, "akr_context_store", None) is not None:
        try:
            warm_up_context_store(inner, next(model.parameters()).device)
        except Exception as e:
            logger.exception("amd_kernels ergo_draft_context_store: warm-up failed")
            ROUTES.fail("ergo_draft_context_store", f"{type(e).__name__}: {e}")
            inner.akr_context_store = None


def draft_attention_forward(
    query: torch.Tensor, output: torch.Tensor, layer_name: str
) -> None:
    """Body of the `akr_draft_attention` op: the draft-block kernel on the
    layer's TRITON_ATTN metadata, or the stock attention where it declines."""
    from vllm.model_executor.layers.attention.attention import get_attention_context

    attn_metadata, layer, kv_cache, _ = get_attention_context(layer_name)
    handle = getattr(layer, "akr_draft_attention", None)
    reason = _draft_attention_call_reason(handle, query, attn_metadata, kv_cache)
    if reason is None:
        from amd_kernels.attention.swa_draft_block_bf16kv_gqa8_d128_w32k import (
            swa_draft_block_bf16kv,
        )

        assert handle is not None

        n = attn_metadata.seq_lens.shape[0]
        swa_draft_block_bf16kv(
            query.view(-1, 8, 128),
            kv_cache,
            attn_metadata.block_table[:n],
            attn_metadata.seq_lens,
            handle.ql,
            layer.impl.scale,
            handle.window,
            handle.causal,
            output.view(-1, 8, 128),
        )
        return
    covered("ergo_draft_attention", reason)
    layer.impl.forward(layer, query, None, None, kv_cache, attn_metadata, output=output)


def _draft_attention_call_reason(handle, query, md, kv_cache) -> str | None:
    if handle is None:
        return "not bound"
    if md is None:
        return "no attention metadata (profile run)"
    seq_lens = getattr(md, "seq_lens", None)
    block_table = getattr(md, "block_table", None)
    if seq_lens is None or block_table is None:
        return f"metadata {type(md).__name__}"
    n = seq_lens.shape[0]
    if query.shape[0] != n * handle.ql:
        return f"{query.shape[0]} query rows for {n} requests x {handle.ql}"
    if n > handle.max_reqs or n > 256:
        return f"{n} requests"
    if (
        kv_cache.dtype != torch.bfloat16
        or kv_cache.dim() != 4
        or kv_cache.shape[1] != 1
        or kv_cache.shape[3] != 256
        or kv_cache.stride(2) != 256
        or kv_cache.stride(3) != 1
        or kv_cache.shape[2] % 32
    ):
        return f"KV cache {tuple(kv_cache.shape)} {kv_cache.dtype} {kv_cache.stride()}"
    if block_table.dtype != torch.int32 or seq_lens.dtype != torch.int32:
        return "int64 block table or lengths"
    if (
        getattr(md, "rswa_prefix_lens", None) is not None
        or getattr(md, "mm_prefix_range_tensor", None) is not None
    ):
        return "prefix ranges"
    causal = getattr(md, "causal", True)
    if isinstance(causal, bool) and causal != handle.causal:
        return "the metadata's causality differs from the layer's"
    return None


# -- ergo_draft_context_store -----------------------------------------------------


class ContextStore:
    """Route `ergo_draft_context_store`: the context rows' K norm, RoPE and the
    K/V inserts of every draft layer in one launch."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.cos_sin = inner._rope_cos_sin_cache.to(torch.bfloat16).contiguous()
        self.ready: set[tuple[int, ...]] = set()

    def caches(self) -> list[torch.Tensor]:
        return [a.kv_cache for a in self.inner._attn_layers]

    def __call__(self, all_kv: torch.Tensor, positions, slot_mapping) -> bool:
        """`all_kv` [n, L, 2, nkv, hd] (a view of the fused projection's rows)."""
        from amd_kernels.attention import (
            kv_norm_rope_insert_multilayer,
            kv_norm_rope_insert_multilayer_blocker,
        )

        inner = self.inner
        n = all_kv.shape[0]
        kv = all_kv.view(n, -1)
        nl = inner._num_attn_layers
        if isinstance(slot_mapping, (list, tuple)):
            slots = list(slot_mapping)
        else:
            slots = [slot_mapping] * nl
        if any(s is None for s in slots):
            return False
        slots = [s[:n] for s in slots]
        caches = self.caches()
        args = (
            kv,
            positions[:n] if positions.shape[0] != n else positions,
            inner._k_norm_weights,
            self.cos_sin,
            caches,
            slots,
            None,
            None,
            inner._rms_norm_eps,
        )
        key = tuple(c.data_ptr() for c in caches)
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and key not in self.ready:
            return covered(
                "ergo_draft_context_store", "first call of a cache set inside capture"
            )
        if not covered(
            "kv_norm_rope_insert_multilayer",
            kv_norm_rope_insert_multilayer_blocker(*args),
        ):
            return False
        kv_norm_rope_insert_multilayer(*args)
        self.ready.add(key)
        return True


def context_store_reason(inner) -> str | None:
    if inner._fused_kv_weight is None:
        return "no fused K/V projection weight"
    if (
        inner._head_dim != 128
        or inner._rope_head_size != 128
        or not inner._rope_is_neox
    ):
        return "RoPE is not NeoX over 128 of 128 dims"
    if getattr(inner.layers[0].self_attn, "v_scale", None) is not None:
        return "a v scale"
    if inner._k_norm_weights.dtype != torch.bfloat16:
        return f"K norm weights {inner._k_norm_weights.dtype}"
    if any(a.kv_cache_dtype not in ("auto", "bfloat16") for a in inner._attn_layers):
        return "a quantized draft KV cache"
    return None


def _bind_context_store(spec, model) -> None:
    if not ROUTES.on("ergo_draft_context_store"):
        return
    inner = model.model
    reason = context_store_reason(inner)
    if reason is not None:
        logger.info("amd_kernels ergo_draft_context_store: stock store (%s)", reason)
        return
    inner.akr_context_store = ContextStore(inner)
    logger.info("amd_kernels ergo_draft_context_store: on")


def warm_up_context_store(inner, device) -> None:
    """The first eager call per cache set builds the kernel's pointer table
    (before graph capture): all slots -1, nothing is written."""
    store = getattr(inner, "akr_context_store", None)
    if store is None:
        return
    caches = store.caches()
    if any(c.numel() == 0 for c in caches):
        return
    n = 8
    width = inner._num_attn_layers * 2 * inner._num_kv_heads * inner._head_dim
    kv = torch.zeros(n, width, dtype=torch.bfloat16, device=device)
    pos = torch.zeros(n, dtype=torch.int64, device=device)
    slots = torch.full((n,), -1, dtype=torch.int64, device=device)
    store(kv.view(n, inner._num_attn_layers, 2, inner._num_kv_heads, -1), pos, slots)
    torch.accelerator.synchronize(device)
