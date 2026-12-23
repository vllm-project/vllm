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
  over the 8 shards in Triton (`akr_markov_fp32.py`), writing the FP32 cache:
  replicated, or under batch-sharded sampling each verifier's rows.
- `ergo_draft_attention`: the drafter's sliding-window draft-block attention
  (`swa_draft_block_bf16kv_gqa8_d128_w32k`) in place of TRITON_ATTN.
- `ergo_draft_context_store`: K norm + RoPE + the 5 layers' context K/V cache
  inserts in one launch (`attention.kv_norm_rope_insert_multilayer`).

The Ergo target registers `ErgoAmdQwen3DSparkForCausalLM` for its Qwen3 DSpark
draft (`register_drafter`), which binds the drafter routes after loading
(`attach_drafter`): the Markov routes as its `sample_sequential` /
`sample_markov_chain`, the attention on its layers and the context store as
its context K/V writer. The target's model state warms
them up before graph capture.

The mono decode kernel replaces only the target forward, so these routes serve
steps of every size, also those the mono serves. Each call checks its entry's
blocker and logs once when it runs stock.
"""

import weakref
from typing import Any

import torch

from vllm.distributed import tensor_model_parallel_all_gather
from vllm.logger import init_logger
from vllm.model_executor.amd_kernels_routes import AmdKernelsRoutes, covered
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkForCausalLM
from vllm.model_executor.utils import refill_derived
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)

from .sampled_rows import SampledRows, SampledRowsBuilder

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
        """DefaultModelState plus the warm-up and health check of the DSpark
        drafter routes (`attach_drafter`) and the draft's sharded context K/V
        (`ShardedContext`)."""

        def __init__(self, vllm_config, model, encoder_cache, device) -> None:
            super().__init__(vllm_config, model, encoder_cache, device)
            self.sharded_context = build_sharded_context(vllm_config, model)
            # Off until the KV cache exists: the memory profile's step gathers.
            self.serve_sharded_context = False
            # The live requests that read hidden states of prompt rows.
            self.prompt_row_reqs: set[str] = set()
            # The last layer's rows, from the attention metadata build of a step
            # that passes `sample_rows` to its forward.
            self.sampled_rows_builder: SampledRowsBuilder | None = None
            self.sampled_rows: SampledRows | None = None

        def initialize_kv_cache(self, kv_cache_config, block_tables) -> None:
            super().initialize_kv_cache(kv_cache_config, block_tables)
            warm_up_drafters()
            if self.sharded_context is None:
                return
            if self.sharded_context.one_kv_group(kv_cache_config):
                self.serve_sharded_context = True
                spec = self.vllm_config.speculative_config
                attn = self.model.model.layers[-1].attention.attn
                # Adaptive verification sizes the decode rows on the device alone.
                # The 64-wide heads' verify kernel keeps one work map, which a
                # step's second metadata build would overwrite.
                if (
                    spec is not None
                    and not spec.enable_adaptive_verification
                    and not getattr(attn.impl, "_fast_verify", False)
                ):
                    self.sampled_rows_builder = SampledRowsBuilder(
                        self.vllm_config, attn.layer_name, self.device
                    )
            else:  # frees its weights
                self.sharded_context.draft.sharded_context = None
                self.sharded_context = None

        def add_request(self, req_index, new_req_data) -> None:
            super().add_request(req_index, new_req_data)
            params = new_req_data.sampling_params
            if params is not None and (
                params.prompt_logprobs is not None
                or params.prompt_logprob_token_ids is not None
            ):
                self.prompt_row_reqs.add(new_req_data.req_id)

        def remove_request(self, req_id: str) -> None:
            super().remove_request(req_id)
            self.prompt_row_reqs.discard(req_id)

        def reads_sampled_rows_only(self, input_batch) -> bool:
            graph_tokens = (
                self.vllm_config.compilation_config.max_cudagraph_capture_size
            )
            return (
                self.serve_sharded_context
                and input_batch.num_tokens > (graph_tokens or 0)
                and self.prompt_row_reqs.isdisjoint(input_batch.req_ids)
            )

        def prepare_attn(
            self,
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            *args,
            **kwargs,
        ) -> dict:
            prepare = super().prepare_attn
            kv = block_tables, slot_mappings, attn_groups, kv_cache_config
            metadata = prepare(input_batch, cudagraph_mode, *kv, *args, **kwargs)
            if (
                self.sampled_rows_builder is not None
                and self.reads_sampled_rows_only(input_batch)
                and self.model.model.pulls_exchanges(input_batch.num_tokens)
            ):
                self.sampled_rows = self.sampled_rows_builder.build(
                    prepare, input_batch, *kv
                )
            return metadata

        def prepare_inputs(self, input_batch, req_states) -> dict:
            inputs = super().prepare_inputs(input_batch, req_states)
            if self.reads_sampled_rows_only(input_batch):
                inputs["sample_rows"] = input_batch.logits_indices
                inputs["sampled"] = self.sampled_rows
            self.sampled_rows = None
            return inputs

        def store_draft_context(
            self, aux_hidden_states, positions, slot_mappings
        ) -> bool:
            # A rank's shard, which the target returns only for `sample_rows`,
            # is shorter than the step.
            if (
                self.sharded_context is None
                or aux_hidden_states[0].shape[0] >= positions.shape[0]
            ):
                return False
            self.sharded_context.store(aux_hidden_states, positions, slot_mappings)
            return True

        def postprocess_state(
            self, idx_mapping, num_sampled, num_computed_tokens=None
        ) -> None:
            # Every step, on both sampling paths.
            super().postprocess_state(idx_mapping, num_sampled, num_computed_tokens)
            poll_drafters()

    return ErgoRocmModelState


_MODEL_STATE_CLS = None


def model_state_cls():
    global _MODEL_STATE_CLS
    if _MODEL_STATE_CLS is None:
        _MODEL_STATE_CLS = _make_model_state_cls()
    return _MODEL_STATE_CLS


# -- DSpark drafter ---------------------------------------------------------------

# The draft models `attach_drafter` bound in this process; the target's model
# state warms them up and polls them.
_ATTACHED: "weakref.WeakSet[torch.nn.Module]" = weakref.WeakSet()


# The DSpark draft architecture `register_drafter` builds with the routes.
DRAFT_ARCH = "Qwen3DSparkModel"


class ErgoAmdQwen3DSparkForCausalLM(Qwen3DSparkForCausalLM):
    """The Qwen3 DSpark draft of an Ergo target with the drafter routes bound
    after loading."""

    sharded_context: "ShardedContext | None" = None

    def process_weights_after_loading(self) -> None:
        from vllm.config import get_current_vllm_config

        super().process_weights_after_loading()
        attach_drafter(self, get_current_vllm_config())
        if self.sharded_context is not None:  # a reload
            self.sharded_context.gather_weights()


def register_drafter() -> None:
    """Serve Qwen3 DSpark drafts with `ErgoAmdQwen3DSparkForCausalLM` in this
    process, dropping a draft class resolved earlier (as Ergo NVIDIA's
    specialized decode `register`)."""
    from vllm.model_executor.model_loader import utils as loader_utils
    from vllm.model_executor.models.registry import ModelRegistry

    ModelRegistry.register_model(DRAFT_ARCH, ErgoAmdQwen3DSparkForCausalLM)
    cached = loader_utils._MODEL_ARCH_BY_HASH
    for key, (cls, _) in list(cached.items()):
        if cls is Qwen3DSparkForCausalLM:
            del cached[key]


def attach_drafter(model: torch.nn.Module, vllm_config) -> None:
    """Bind the drafter routes on the DSpark draft model of an Ergo target
    (after loading; every TP rank runs it). The Markov routes become the
    model's `sample_sequential` / `sample_markov_chain` (see
    `DSparkSpeculator`)."""
    if not ROUTES.routes() or model in _ATTACHED:
        return
    _bind_markov(model, vllm_config)
    _bind_attention(model, vllm_config)
    _bind_context_store(model)
    _ATTACHED.add(model)


def warm_up_drafters() -> None:
    """Before graph capture, with the draft layers' caches allocated."""
    for model in list(_ATTACHED):
        warm_up_drafter(model)


def poll_drafters() -> None:
    """Fail-stop when an FP32 sharded Markov chain timed out on a peer."""
    for model in list(_ATTACHED):
        chain = getattr(model, "sample_sequential", None)
        if hasattr(chain, "poll_health"):
            chain.poll_health()


def markov_static_reason(spec, model, dtype, sharded_cache: bool = False) -> str | None:
    """Why a fused Markov chain with a `dtype` draft-logits cache cannot serve
    this speculator (the same on every call). `sharded_cache`: the chain also
    writes a batch-sharded cache."""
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
    if cache is None:
        return "no draft-logits cache"
    if cache.row_mapping is not None and not sharded_cache:
        return "a batch-sharded draft-logits cache"
    if cache.values.dtype != dtype:
        return f"the draft-logits cache is {cache.values.dtype}, not {dtype}"
    return None


def markov_weights_reason(model) -> str | None:
    head = getattr(model.model, "markov_head", None)
    if head is None:
        return "no Markov head"
    for w in (head.markov_w1.weight, head.markov_w2.weight):
        if w.dtype != torch.bfloat16 or not w.is_contiguous():
            return "the Markov weights are not contiguous bf16"
    if tuple(head.markov_w1.weight.shape) != (VOCAB, 256):
        return f"markov_w1 {tuple(head.markov_w1.weight.shape)}"
    return None


def serves_speculator(chain, route: str, reason_fn) -> bool:
    """`chain.serves`, set at the first call from the speculator's static
    state (identical on every TP rank)."""
    if chain.serves is None:
        reason = reason_fn()
        chain.serves = reason is None
        if reason is not None:
            logger.info("amd_kernels %s: stock Markov loop (%s)", route, reason)
    return chain.serves


class ReplicatedMarkov:
    """Route `ergo_draft_markov`, the draft model's `sample_markov_chain`:
    `sampling.markov_chain` on the gathered draft logits, writing the
    replicated cache."""

    def __init__(self, model, num_steps: int) -> None:
        from amd_kernels.sampling import markov_chain_shapes, warmup_markov_chain

        self.model = model
        self.serves: bool | None = None
        w1 = model.model.markov_head.markov_w1.weight
        key = (*w1.shape, num_steps)
        if key not in markov_chain_shapes():
            raise ValueError(f"no markov_chain package for {key}")
        warmup_markov_chain(
            w1.device, *key, idx_dtype=torch.int64, ids_dtype=torch.int32
        )

    def __call__(
        self,
        spec,
        base_logits: torch.Tensor,
        prev: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        out_tokens: torch.Tensor,
        *,
        prev_indices: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Empty (no confidence head) when the chain ran, or None, having done
        nothing, for the speculator's loop."""
        from amd_kernels.sampling import markov_chain, markov_chain_blocker

        model = self.model
        if prev_indices is None or not serves_speculator(
            self,
            "ergo_draft_markov",
            lambda: markov_static_reason(spec, model, torch.bfloat16),
        ):
            return None
        n, steps, vocab = base_logits.shape
        if base_logits.dtype != torch.bfloat16 or not base_logits.is_contiguous():
            covered("ergo_draft_markov", "the base logits are not bf16 rows")
            return None
        head = model.model.markov_head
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
            return None
        markov_chain(*args)
        # a row without a finite logit may get an out-of-vocabulary id; keep
        # the embedding lookups downstream in range
        out_tokens[:n].clamp_(max=vocab - 1)
        return base_logits.new_empty(0)


def _bind_markov(model, vllm_config) -> None:
    """The draft-logits cache has the head's dtype: a BF16 cache takes
    `ergo_draft_markov`; an FP32 one (the amd-kernels chains take BF16 logits)
    `ergo_draft_markov_sharded`, the Triton chain of `akr_markov_fp32`."""
    fp32 = vllm_config.model_config.head_dtype == torch.float32
    route = "ergo_draft_markov_sharded" if fp32 else "ergo_draft_markov"
    if not ROUTES.on(route):
        return
    par = vllm_config.parallel_config
    reason = markov_weights_reason(model)
    if fp32 and reason is None and par.tensor_parallel_size != TP:
        reason = f"TP {par.tensor_parallel_size}"
    if reason is not None:
        logger.info("amd_kernels %s: stock Markov loop (%s)", route, reason)
        return
    num_steps = vllm_config.speculative_config.num_speculative_tokens
    try:
        if fp32:
            from vllm.models.ergo.amd.akr_markov_fp32 import Fp32ShardedMarkov

            chain = Fp32ShardedMarkov(
                model,
                num_steps,
                vllm_config.scheduler_config.max_num_seqs,
                VOCAB_SHARD,
            )
            chain.warm_up()
            model.sample_sequential = chain
        else:
            model.sample_markov_chain = ReplicatedMarkov(model, num_steps)
    except Exception as e:
        logger.exception("amd_kernels %s failed", route)
        ROUTES.fail(route, f"{type(e).__name__}: {e}")
        if fp32:
            # a peer may hold the chain's communicator
            raise
        return
    logger.info("amd_kernels %s: on", route)


def sharded_reason(spec, model) -> str | None:
    """Why the FP32 sharded chain cannot serve this speculator."""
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


def _bind_attention(model, vllm_config) -> None:
    if not ROUTES.on("ergo_draft_attention"):
        return
    ql = vllm_config.speculative_config.speculator_config.num_query_tokens
    max_reqs = vllm_config.scheduler_config.max_num_seqs
    layers = [layer.self_attn for layer in model.model.layers]
    reasons = {draft_attention_reason(a, ql) for a in layers} - {None}
    if reasons:
        logger.info("amd_kernels ergo_draft_attention: stock attention (%s)", reasons)
        return
    for a in layers:
        # the op reads the handle off the attention layer
        a.attn.akr_draft_attention = DraftAttention(a, ql, max_reqs)
        a.attn.forward = DraftAttentionCall(a.attn)
    logger.info(
        "amd_kernels ergo_draft_attention: on (%d layers, ql %d)", len(layers), ql
    )


def warm_up_drafter(model) -> None:
    """Compile the draft-attention variants for the allocated caches and build
    the context store's pointer table."""
    layers = [layer.self_attn for layer in model.model.layers]
    bound = [a for a in layers if getattr(a.attn, "akr_draft_attention", None)]
    if bound:
        from amd_kernels.attention.swa_draft_block_bf16kv_gqa8_d128_w32k import (
            warmup_swa_draft_block_bf16kv,
        )

        try:
            for bs, causal in {(a.attn.kv_cache.shape[2], a.causal) for a in bound}:
                h = bound[0].attn.akr_draft_attention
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
    store = inner._fused_context_kv_writer
    if isinstance(store, ContextStore):
        try:
            warm_up_context_store(store, next(model.parameters()).device)
        except Exception as e:
            logger.exception("amd_kernels ergo_draft_context_store: warm-up failed")
            ROUTES.fail("ergo_draft_context_store", f"{type(e).__name__}: {e}")
            inner._fused_context_kv_writer = store.previous


class DraftAttentionCall:
    """`forward` of a draft attention layer with route `ergo_draft_attention`:
    the stock KV cache write, then the draft-block attention op."""

    def __init__(self, attn) -> None:
        self.attn = attn

    def __call__(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        attn = self.attn
        name = _encode_layer_name(attn.layer_name)
        dep = torch.ops.vllm.unified_kv_cache_update(
            k.view(-1, attn.num_kv_heads, attn.head_size),
            v.view(-1, attn.num_kv_heads, attn.head_size_v),
            name,
        )
        output = torch.empty(
            q.shape[0],
            attn.num_heads * attn.head_size_v,
            dtype=q.dtype,
            device=q.device,
        )
        torch.ops.vllm.akr_draft_attention(
            q.view(-1, attn.num_heads, attn.head_size),
            output.view(-1, attn.num_heads, attn.head_size_v),
            name,
            dep,
        )
        return output


def akr_draft_attention(
    query: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
    kv_cache_dummy_dep: torch.Tensor | None = None,
) -> None:
    """A custom op, so the attention metadata is read when it runs."""
    draft_attention_forward(query, output, _resolve_layer_name(layer_name))


direct_register_custom_op(
    op_name="akr_draft_attention",
    op_func=akr_draft_attention,
    mutates_args=["output"],
)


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
    """Route `ergo_draft_context_store`, the draft model's context K/V writer
    (`DFlashQwen3Model._fused_context_kv_writer`): the context rows' K norm,
    RoPE and the K/V inserts of every draft layer in one launch. Where the
    kernel declines, the writer it replaced or the stock ops run."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.previous = inner._fused_context_kv_writer
        self.cos_sin = inner._rope_cos_sin_cache.to(torch.bfloat16).contiguous()
        self.ready: set[tuple[int, ...]] = set()

    def __call__(
        self, attn_layers, all_kv, k_norm_weights, positions, cos_sin, slots, eps
    ) -> None:
        """`all_kv` [n, L, 2, nkv, hd]; `slots` shared by every layer."""
        if not self._serve(attn_layers, all_kv, k_norm_weights, positions, slots):
            if self.previous is not None:
                self.previous(
                    attn_layers, all_kv, k_norm_weights, positions, cos_sin, slots, eps
                )
            else:
                self._stock(attn_layers, all_kv, positions, slots)

    def _serve(self, attn_layers, all_kv, k_norm_weights, positions, slots) -> bool:
        from amd_kernels.attention import (
            kv_norm_rope_insert_multilayer,
            kv_norm_rope_insert_multilayer_blocker,
        )

        if not ROUTES.on("ergo_draft_context_store"):  # the warm-up failed
            return False
        n = all_kv.shape[0]
        caches = [a.kv_cache for a in attn_layers]
        args = (
            all_kv.view(n, -1),
            positions[:n],
            k_norm_weights,
            self.cos_sin,
            caches,
            [slots[:n]] * len(attn_layers),
            None,
            None,
            self.inner._rms_norm_eps,
        )
        key = tuple(c.data_ptr() for c in caches)
        if torch.cuda.is_current_stream_capturing() and key not in self.ready:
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

    def _stock(self, attn_layers, all_kv, positions, slots) -> None:
        """`DFlashQwen3Model.precompute_and_store_context_kv`'s stock ops."""
        inner = self.inner
        all_kv = all_kv.permute(2, 1, 0, 3, 4).contiguous()
        all_k = inner._normalize_context_k(all_kv[0])
        inner._apply_context_rope(all_k, positions)
        for attn, k, v in zip(attn_layers, all_k, all_kv[1]):
            attn.impl.do_kv_cache_update(attn, k, v, attn.kv_cache, slots)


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


def _bind_context_store(model) -> None:
    if not ROUTES.on("ergo_draft_context_store"):
        return
    inner = model.model
    reason = context_store_reason(inner)
    if reason is not None:
        logger.info("amd_kernels ergo_draft_context_store: stock store (%s)", reason)
        return
    inner._fused_context_kv_writer = ContextStore(inner)
    logger.info("amd_kernels ergo_draft_context_store: on")


def warm_up_context_store(store: ContextStore, device) -> None:
    """The first eager call per cache set builds the kernel's pointer table
    (before graph capture): all slots -1, nothing is written."""
    inner = store.inner
    layers = inner._attn_layers
    if any(a.kv_cache.numel() == 0 for a in layers):
        return
    n, nl = 8, inner._num_attn_layers
    kv = torch.zeros(
        n, nl, 2, inner._num_kv_heads, inner._head_dim, dtype=torch.bfloat16,
        device=device,
    )  # fmt: skip
    pos = torch.zeros(n, dtype=torch.int64, device=device)
    slots = torch.full((n,), -1, dtype=torch.int64, device=device)
    store._serve(layers, kv, inner._k_norm_weights, pos, slots)
    torch.accelerator.synchronize(device)


# -- context K/V of a token-sharded target step ------------------------------------


class ShardedContext:
    """The draft's context K/V of a target step on the Ulysses peer pull, without
    gathering its aux states: each rank projects its own rows through the full
    `fc` and context K/V weights, and the target's QKV exchange hands every rank
    its heads' K/V of all rows (`ergo_draft_context_full_weights`)."""

    def __init__(self, draft, exchange) -> None:
        self.draft, self.exchange = draft, exchange
        inner = draft.model
        self.writer = inner._fused_context_kv_writer
        self.gather_weights()

    def gather_weights(self) -> None:
        """Gather the full `fc` and context K/V weights. A reload refills them in
        place."""
        inner = self.draft.model
        fc = tensor_model_parallel_all_gather(inner.fc.weight.data.contiguous(), 0)
        self.fc = refill_derived(self, "fc", fc)
        kv = tensor_model_parallel_all_gather(inner._fused_kv_weight, 0)
        self.kv = refill_derived(self, "kv", kv)

    def one_kv_group(self, kv_cache_config) -> bool:
        names = set(self.draft.get_draft_kv_cache_layer_names())
        groups = kv_cache_config.kv_cache_groups
        if any(names <= set(group.layer_names) for group in groups):
            return True
        _sharded_context_ignored("the draft layers span several KV cache groups")
        return False

    def store(self, aux_hidden_states, positions, slot_mappings) -> None:
        """Collective over the TP group. `aux_hidden_states`: `[rows, hidden]`
        each, this rank's `sp_shard` rows; positions and slots of all rows."""
        from vllm.v1.worker.gpu.spec_decode.dflash.speculator import _concat_columns

        from .attention import gemm_into

        inner, exchange = self.draft.model, self.exchange
        num_tokens, rows = positions.shape[0], aux_hidden_states[0].shape[0]
        states = torch.ops.vllm.rocm_unquantized_gemm(
            _concat_columns(aux_hidden_states), self.fc
        )
        states = inner._normalize_context_states(states)
        gemm_into(states, self.kv, exchange.q_buffer[:rows])
        kv = exchange.pull_heads(rows)[:num_tokens]
        # The next step's first exchange stages the same region again.
        exchange.handle.barrier()
        if slot_mappings is None:
            return
        self.writer(
            inner._attn_layers,
            kv.view(
                num_tokens,
                inner._num_attn_layers,
                2,
                inner._num_kv_heads,
                inner._head_dim,
            ),
            inner._k_norm_weights,
            positions,
            inner._rope_cos_sin_cache.to(kv.dtype),
            slot_mappings[0, :num_tokens],
            inner._rms_norm_eps,
        )


def _sharded_context_ignored(reason: str) -> None:
    logger.warning("Ergo ergo_draft_context_full_weights is ignored: %s.", reason)


def build_sharded_context(vllm_config, target) -> ShardedContext | None:
    """`ShardedContext` for the loaded target and draft, or None: the same on
    every TP rank."""
    if not vllm_config.kernel_config.amd_kernels.ergo_draft_context_full_weights:
        return None
    draft: Any = next(iter(_ATTACHED), None)
    exchange = target.model.layers[0].attention.ulysses_exchange
    inner: Any = getattr(draft, "model", None)
    if exchange is None:
        reason = "the target runs no Ulysses exchange on the peer pull"
    elif not isinstance(getattr(inner, "_fused_context_kv_writer", None), ContextStore):
        reason = "no DSpark draft with the ergo_draft_context_store route"
    elif vllm_config.aux_output_config.enabled:
        reason = "auxiliary outputs read the hidden states of every row"
    elif (
        not isinstance(inner.fc, ColumnParallelLinear)
        or {inner.fc.weight.dtype, inner._fused_kv_weight.dtype} != {torch.bfloat16}
        or inner._fused_kv_bias is not None
        or inner._fused_kv_weight.shape[0] != exchange.qkv_cols
    ):
        reason = "the draft's context weights are not BF16 of the exchange's width"
    else:
        context = ShardedContext(draft, exchange)
        logger.info_once(
            "Ergo draft: full context projection weights %.2f GiB.",
            (context.fc.nbytes + context.kv.nbytes) / 2**30,
        )
        draft.sharded_context = context
        return context
    _sharded_context_ignored(reason)
    return None
