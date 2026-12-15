# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's `amd_kernels` routes for the LM head, the speculative verify sampler
and the DSpark drafter (`kernel_config.amd_kernels`).

- `ergo_lm_head`: the TP8 lm_head shard GEMM (`gemm.bf16_gemm`, [32768, 8192])
  in the kernel's load-time layout. The layout is a bit-exact permutation of
  `lm_head.weight` done IN PLACE at load, so every reader of the weight goes
  through `ErgoShuffledLmHeadMethod.apply` (the head's quant method): target
  `compute_logits` / `compute_logits_local`, prompt logprobs, and the DSpark
  draft (which shares the module). Nothing may read `lm_head.weight` as rows.
- `ergo_verify_sampler`: synthetic rejection sampling on each rank's vocab
  shard of the verify logits (`rejection_synthetic_sharded_v262144_ranks8`):
  no logits all-gather, one launch. Only for verify steps whose sampling
  parameters vLLM would not process (temperature 0 or 1 with no top-k/top-p/
  min-p, penalties, bias, bad words, logprobs, grammar, ...); the rest run the
  stock sampler.
- `ergo_draft_markov`: the k sequential DSpark Markov steps in one launch
  (`sampling.markov_chain`) on the gathered draft logits; the draft-logits cache
  stays replicated, so any verify step can run the stock sampler.
- `ergo_draft_markov_sharded`: the draft lm_head on its vocab shard plus the
  Markov chain over the 8 shards (`markov_gumbel_sharded_v262144_r256_ranks8`),
  writing a vocab-sharded draft-logits cache [reqs, k, 32768] (no all-gather,
  -176 MB). Needs `ergo_verify_sampler`; a verify step that sampler declines
  all-gathers the batch's cache rows first. Off when the model's default
  sampling parameters would make the verify sampler decline every step (e.g.
  `generation_config.json` top_p < 1).
  With an FP32 draft head (the amd-kernels chains take BF16 logits) the route
  runs the Triton chain of `akr_markov_fp32.py` instead, which keeps the
  replicated FP32 cache, so any verify sampler reads it.
- `ergo_draft_attention`: the drafter's sliding-window draft-block attention
  (`swa_draft_block_bf16kv_gqa8_d128_w32k`) in place of TRITON_ATTN.
- `ergo_draft_context_store`: K norm + RoPE + the 5 layers' context K/V cache
  inserts in one launch (`attention.kv_norm_rope_insert_multilayer`).

Decode-time routes serve steps of more than `MIN_ROWS` target rows (smaller
steps belong to the mono decode kernel); prefill context stores serve any
size. Each call checks its entry's blocker and logs once when it runs stock.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import os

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
        "ergo_verify_sampler",
        "ergo_draft_markov",
        "ergo_draft_markov_sharded",
        "ergo_draft_attention",
        "ergo_draft_context_store",
    ),
    needs={
        # the sharded draft cache is only readable by the sharded sampler
        # (or by the stock sampler after a gather)
        "ergo_draft_markov_sharded": ("ergo_verify_sampler",),
    },
)

# Decode steps of at most this many rows are left to the mono decode kernel (VLLM_ERGO_AKR_MONO_ROWS, default 0:
# mono is not on main yet, so these routes serve every decode size).
MIN_ROWS = int(os.environ.get("VLLM_ERGO_AKR_MONO_ROWS", "0"))
VOCAB = 262144
TP = 8
VOCAB_SHARD = VOCAB // TP
# The sharded verify sampler serves up to this many requests.
VERIFY_MAX_REQS = 64
# markov_gumbel_sharded serves up to this many requests per launch.
SHARDED_MARKOV_CHUNK = 32


def decode_rows_ok(rows: int) -> bool:
    return rows > MIN_ROWS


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


# -- ergo_verify_sampler ----------------------------------------------------------


def _verify_static_reason(vllm_config, sampler, rejection) -> str | None:
    """Why the sharded verify sampler can never serve this server (load time)."""
    import vllm.envs as envs

    par = vllm_config.parallel_config
    spec = vllm_config.speculative_config
    mc = vllm_config.model_config
    if spec is None or rejection is None:
        return "no speculative decoding"
    if rejection.synthetic_conditional_rates is None:
        return "rejection_sample_method is not synthetic"
    if rejection.use_block_verification or rejection.fly_window_size:
        return "block verification or a FLy window"
    if spec.enable_adaptive_verification:
        return "adaptive verification"
    if rejection.watermark_key is not None or vllm_config.watermark_config is not None:
        return "watermarking"
    if par.tensor_parallel_size != TP:
        return f"TP {par.tensor_parallel_size} (the kernel is for TP{TP})"
    if (
        par.pipeline_parallel_size != 1
        or par.data_parallel_size != 1
        or par.prefill_context_parallel_size != 1
        or par.decode_context_parallel_size != 1
    ):
        return "PP/DP/PCP/DCP"
    if par.enable_batch_sharded_sampling:
        return "batch-sharded sampling"
    if mc.get_vocab_size() != VOCAB:
        return f"vocab {mc.get_vocab_size()}"
    if mc.enable_trace_replay or mc.return_sampling_mask or mc.use_fp64_gumbel:
        return "trace replay, sampling masks or fp64 Gumbel noise"
    if sampler.compute_nans or envs.VLLM_COMPUTE_NANS_IN_LOGITS:
        return "NaN counting in logits"
    if envs.VLLM_BATCH_INVARIANT:
        return "batch invariance"
    if spec.num_speculative_tokens is None or spec.num_speculative_tokens > 8:
        return "more than 8 draft steps"
    return None


@dataclass
class _Served:
    sampled: torch.Tensor
    num_sampled: torch.Tensor
    num_rejected: torch.Tensor
    input_batch: Any


class ErgoVerifySampler:
    """Route `ergo_verify_sampler`: the step's local-shard logits and the
    sharded synthetic rejection sampler, run from `compute_sample_logits`;
    `ErgoRejectionSampler` returns its tokens."""

    def __init__(self, vllm_config, model, sampler, rejection, device) -> None:
        from amd_kernels.sampling.rejection_synthetic_sharded_v262144_ranks8 import (
            make_comm,
            warmup_rejection_sample_sharded,
        )

        from vllm.distributed import get_tp_group

        tp = get_tp_group()
        device = torch.device(device)
        if device.index is None:
            device = torch.device(device.type, torch.accelerator.current_device_index())
        self.model = model
        self.sampler = sampler
        self.device = device
        self.rates = rejection.synthetic_conditional_rates
        self.masked = bool(vllm_config.model_config.masked_token_ids)
        self.comm = make_comm(tp.rank_in_group, tp.cpu_group, device)
        # Both cache widths: the replicated cache, and the vocab-sharded one of
        # `ergo_draft_markov_sharded`.
        warmup_rejection_sample_sharded(self.comm, draft_full=True)
        warmup_rejection_sample_sharded(self.comm, draft_full=False)
        self.served: _Served | None = None

    @property
    def draft_logits(self):
        return getattr(_SPECULATOR, "draft_logits", None)

    def ineligible(self, batch, rows: int) -> str | None:
        """Why this step runs the stock sampler. Host state only, identical on
        every TP rank (the sampler is a collective)."""
        if batch is None or batch.logits_indices.shape[0] != rows:
            return "no batch"
        if batch.num_reqs == 0 or batch.num_draft_tokens == 0:
            return "no draft tokens"
        if not decode_rows_ok(rows):
            return f"{rows} rows (<= {MIN_ROWS}: mono decode)"
        if batch.num_reqs > VERIFY_MAX_REQS:
            return f"{batch.num_reqs} requests (> {VERIFY_MAX_REQS})"
        if self.masked:
            return "masked token ids"
        if batch.has_structured_output_reqs:
            return "structured output"
        if batch.dcp_local_seq_lens is not None:
            return "decode context parallel"
        cache = self.draft_logits
        if cache is None:
            return "no draft-logits cache (greedy drafts)"
        if cache.row_mapping is not None:
            return "a batch-sharded draft-logits cache"
        if cache.values.dtype != torch.bfloat16:
            return "the draft-logits cache is not bf16"
        idx = batch.idx_mapping_np[: batch.num_reqs]
        if np.any(self.sampler.needs_logits_processing[idx]):
            return "sampling parameters vLLM processes (top-k/p, min-p, penalties, ...)"
        if self.sampler.get_logprobs_dims(idx) is not None:
            return "logprobs"
        if self.sampler.thinking_budget_state.enabled and np.any(
            self.sampler.thinking_budget_state.use_thinking_budget[idx]
        ):
            return "a thinking budget"
        cu = batch.cu_num_logits_np
        if int(np.max(cu[1 : batch.num_reqs + 1] - cu[: batch.num_reqs])) > (
            cache.values.shape[1] + 1
        ):
            return "a request with more rows than draft steps + 1"
        return None

    def serve(self, hidden_states: torch.Tensor, batch) -> bool:
        reason = self.ineligible(batch, hidden_states.shape[0])
        if reason is not None:
            covered("ergo_verify_sampler", reason)
            return False
        from amd_kernels.sampling.rejection_synthetic_sharded_v262144_ranks8 import (
            rejection_sample_sharded,
        )

        from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
            gather_draft_sampled,
        )

        sampler = self.sampler
        states = sampler.sampling_states
        prefill_len = sampler.req_states.prefill_len.gpu
        local = self.model.compute_logits_local(hidden_states)
        if not local.is_contiguous():
            local = local.contiguous()
        draft_sampled, pos = gather_draft_sampled(
            batch.input_ids,
            batch.positions,
            batch.logits_indices,
            batch.expanded_idx_mapping,
            batch.expanded_local_pos,
            prefill_len,
        )
        sampled, num_sampled = rejection_sample_sharded(
            self.comm,
            local,
            self.draft_logits.values,
            draft_sampled.long(),
            pos.long(),
            batch.cu_num_logits,
            batch.idx_mapping,
            states.temperature.gpu,
            states.draft_temperature.gpu,
            states.seeds.gpu,
            self.rates,
        )
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            num_sampled,
            batch.seq_lens,
            batch.cu_num_logits,
            batch.idx_mapping,
            prefill_len,
        )
        self.served = _Served(sampled, num_sampled, num_rejected, batch)
        return True

    def take(self, input_batch) -> _Served | None:
        served, self.served = self.served, None
        if served is not None and served.input_batch is input_batch:
            return served
        return None


def _make_rejection_sampler_cls():
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

    class ErgoRejectionSampler(RejectionSampler):
        """vLLM's rejection sampler (sharing its state) that returns the
        tokens of steps `ErgoVerifySampler` served, and reads a vocab-sharded
        draft-logits cache by gathering the batch's rows."""

        def __init__(self, base: RejectionSampler, verify: ErgoVerifySampler):
            self.__dict__ = base.__dict__
            self.akr_verify = verify

        def __call__(self, logits, input_batch, draft_logits=None):
            verify = self.akr_verify
            served = None if verify is None else verify.take(input_batch)
            if served is not None:
                return SamplerOutput(
                    sampled_token_ids=served.sampled,
                    logprobs_tensors=None,
                    num_nans=None,
                    num_sampled=served.num_sampled,
                    num_rejected=served.num_rejected,
                )
            if (
                draft_logits is not None
                and draft_logits.values.shape[2] != (logits.shape[1])
            ):
                draft_logits = gather_sharded_draft_logits(draft_logits, input_batch)
            return super().__call__(
                logits,
                input_batch,
                draft_logits,  # ty: ignore[invalid-argument-type]
            )

    return ErgoRejectionSampler


@dataclass
class _GatheredDraftLogits:
    """A DraftLogitsCache view of the batch's requests (row_mapping: request
    state -> row)."""

    values: torch.Tensor
    row_mapping: torch.Tensor

    def stale_drafts(self, input_batch) -> None:
        return None


def gather_sharded_draft_logits(cache, input_batch) -> _GatheredDraftLogits:
    """The full-vocabulary rows of the batch's requests from a vocab-sharded
    draft-logits cache [R, k, V / TP] (a TP all-gather; every rank calls it)."""
    from vllm.distributed import get_tp_group

    logger.info_once(
        "amd_kernels ergo_draft_markov_sharded: a verify step the sharded "
        "sampler declined gathers the draft-logits cache"
    )
    idx = input_batch.idx_mapping[: input_batch.num_reqs].long()
    local = cache.values.index_select(0, idx)  # [B, k, VS]
    b, k, vs = local.shape
    tp = get_tp_group()
    gathered = tp.all_gather(local.reshape(1, b * k * vs).contiguous(), dim=0)
    full = (
        gathered.view(tp.world_size, b, k, vs)
        .permute(1, 2, 0, 3)
        .reshape(b, k, tp.world_size * vs)
    )
    row_mapping = torch.full(
        (cache.values.shape[0],), -1, dtype=torch.int32, device=idx.device
    )
    row_mapping[idx] = torch.arange(b, dtype=torch.int32, device=idx.device)
    return _GatheredDraftLogits(full, row_mapping)


def _make_model_state_cls():
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    class ErgoRocmModelState(DefaultModelState):
        """DefaultModelState plus route `ergo_verify_sampler`: on an eligible
        verify step `compute_sample_logits` runs the lm_head on the rank's
        shard and the sharded sampler, and returns empty logits."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._step_batch = None
            self.akr_verify: ErgoVerifySampler | None = None

        def prepare_inputs(self, input_batch, req_states):
            self._step_batch = input_batch
            return super().prepare_inputs(input_batch, req_states)

        def custom_sampler(self, sampler: Any) -> tuple[Any, Any] | None:
            base = super().custom_sampler(sampler)
            spec = self.vllm_config.speculative_config
            if base is not None or spec is None or not ROUTES.on("ergo_verify_sampler"):
                return base
            from vllm.v1.watermarking.spec_decode import (
                speculative_target_watermark_key,
            )
            from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
                RejectionSampler,
            )

            rejection = RejectionSampler(
                sampler,
                spec,
                self.device,
                watermark_key=speculative_target_watermark_key(
                    self.vllm_config.watermark_config
                ),
            )
            reason = _verify_static_reason(self.vllm_config, sampler, rejection)
            verify = None
            if reason is None:
                try:
                    verify = ErgoVerifySampler(
                        self.vllm_config, self.model, sampler, rejection, self.device
                    )
                except Exception as e:
                    logger.exception("amd_kernels ergo_verify_sampler: setup failed")
                    reason = f"{type(e).__name__}: {e}"
            if verify is None:
                logger.info("amd_kernels ergo_verify_sampler: off (%s)", reason)
                ROUTES.fail("ergo_verify_sampler", reason or "setup failed")
                cache = getattr(_SPECULATOR, "draft_logits", None)
                if cache is None or cache.values.shape[2] != VOCAB_SHARD:
                    return None
                # the speculator already holds a vocab-sharded cache: every
                # verify step gathers it
                logger.warning(
                    "amd_kernels ergo_draft_markov_sharded without the verify "
                    "sampler: every verify step all-gathers the draft logits"
                )
                return sampler, _make_rejection_sampler_cls()(rejection, None)
            self.akr_verify = verify
            logger.info("amd_kernels ergo_verify_sampler: on (TP%d)", TP)
            return sampler, _make_rejection_sampler_cls()(rejection, verify)

        def compute_sample_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
            markov = getattr(_SPECULATOR, "akr_sharded_markov", None)
            if hasattr(markov, "poll_health"):
                # FP32 sharded Markov chain: fail-stop on a peer timeout
                markov.poll_health()
            verify, batch, self._step_batch = self.akr_verify, self._step_batch, None
            if verify is not None and verify.serve(hidden_states, batch):
                # the sampler returns the served tokens; nothing reads these
                return hidden_states.new_empty((hidden_states.shape[0], 0))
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


def sampling_defaults_reason(vllm_config) -> str | None:
    """Why the model's default sampling parameters would make the sharded
    verify sampler decline (e.g. generation_config.json top_p < 1)."""
    try:
        defaults = vllm_config.model_config.get_diff_sampling_param()
    except Exception:
        defaults = {}
    t = defaults.get("temperature", 1.0)
    if t not in (0.0, 1.0):
        return f"default temperature {t}"
    if t != 0.0:
        if defaults.get("top_p", 1.0) != 1.0:
            return f"default top_p {defaults['top_p']}"
        if defaults.get("top_k", 0) not in (0, -1, None):
            return f"default top_k {defaults['top_k']}"
        if defaults.get("min_p", 0.0) != 0.0:
            return f"default min_p {defaults['min_p']}"
    for key in ("repetition_penalty", "presence_penalty", "frequency_penalty"):
        if defaults.get(key, 1.0 if key == "repetition_penalty" else 0.0) != (
            1.0 if key == "repetition_penalty" else 0.0
        ):
            return f"default {key}"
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
        if prev_indices is None or not decode_rows_ok(n * (steps + 1)):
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


class ShardedMarkov:
    """Route `ergo_draft_markov_sharded`: the draft lm_head on this rank's vocab
    shard and the Markov chain over the 8 shards; the cache is
    [max_reqs, k, 32768] (this rank's columns)."""

    def __init__(self, spec, model) -> None:
        from amd_kernels.sampling.markov_gumbel_sharded_v262144_r256_ranks8 import (
            make_comm,
        )

        from vllm.distributed import get_tp_group

        tp = get_tp_group()
        self.spec = spec
        self.model = model
        self.rank = tp.rank_in_group
        head = model.model.markov_head
        w2 = head.markov_w2.weight.data
        self.w1 = head.markov_w1.weight.data
        # this rank's rows of the replicated markov_w2 (a view: no copy)
        self.w2_shard = w2[self.rank * VOCAB_SHARD : (self.rank + 1) * VOCAB_SHARD]
        assert self.w2_shard.is_contiguous()
        self.comm = make_comm(self.rank, tp.cpu_group, w2.device)
        k = spec.num_speculative_steps
        self.out = torch.zeros(
            SHARDED_MARKOV_CHUNK, k, dtype=torch.int64, device=w2.device
        )
        self.anchor = torch.zeros(
            SHARDED_MARKOV_CHUNK, dtype=torch.int64, device=w2.device
        )
        self.idx = torch.zeros(
            SHARDED_MARKOV_CHUNK, dtype=torch.int32, device=w2.device
        )

    def warm_up(self) -> None:
        """Compile both row variants (a collective: every rank runs it)."""
        spec = self.spec
        k = spec.num_speculative_steps
        dev = self.w1.device
        for n in (1, 17):
            base = torch.zeros(n * k, VOCAB_SHARD, dtype=torch.bfloat16, device=dev)
            self._launch(
                base,
                torch.zeros(n, dtype=torch.int64, device=dev),
                torch.full((n,), -1, dtype=torch.int32, device=dev),
                torch.ones(n, k, dtype=torch.int64, device=dev),
                torch.zeros(n, k, dtype=torch.int64, device=dev),
            )
        torch.accelerator.synchronize(dev)

    def _launch(self, base, anchor, idx, sample_pos, out) -> None:
        from amd_kernels.sampling.markov_gumbel_sharded_v262144_r256_ranks8 import (
            markov_gumbel_sharded,
        )

        spec = self.spec
        markov_gumbel_sharded(
            self.comm,
            base,
            self.w1,
            self.w2_shard,
            anchor,
            idx,
            sample_pos,
            spec.temperature,
            spec.seeds,
            spec.draft_logits.values,
            out,
        )

    def __call__(self, num_reqs: int, head_hidden: torch.Tensor) -> bool:
        # Serves every draft step, also of at most MIN_ROWS rows: the stock
        # loop cannot write the vocab-sharded cache.
        spec = self.spec
        k = spec.num_speculative_steps
        num_sample = num_reqs * k
        sample_hidden = head_hidden[spec.sample_indices[:num_sample]]
        local = self.model.compute_draft_logits_local(sample_hidden)
        if local.dtype != torch.bfloat16 or local.shape[-1] != VOCAB_SHARD:
            raise RuntimeError(f"draft logits {tuple(local.shape)} {local.dtype}")
        if not local.is_contiguous():
            local = local.contiguous()
        anchors = spec.input_buffers.input_ids[spec._anchor_idx[:num_reqs]]
        idx_map = spec.sample_idx_mapping[:num_sample].view(num_reqs, k)[:, 0]
        sample_pos = spec.sample_pos[:num_sample].view(num_reqs, k)
        for c0 in range(0, num_reqs, SHARDED_MARKOV_CHUNK):
            c1 = min(num_reqs, c0 + SHARDED_MARKOV_CHUNK)
            n = c1 - c0
            anchor = self.anchor[:n]
            anchor.copy_(anchors[c0:c1])
            idx = self.idx[:n]
            idx.copy_(idx_map[c0:c1])
            out = self.out[:n]
            self._launch(local[c0 * k : c1 * k], anchor, idx, sample_pos[c0:c1], out)
            spec.draft_tokens[c0:c1] = out
        return True


def draft_cache_sharded(spec) -> None:
    """Replace the speculator's replicated draft-logits cache with this rank's
    vocab shard [max_reqs, k, 32768] (same dtype and fill)."""
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

    old = spec.draft_logits
    fill = spec.draft_logits_spec(spec.vllm_config)[1]
    dtype = old.values.dtype
    spec.draft_logits = DraftLogitsCache(
        old.values.shape[0],
        old.values.shape[1],
        VOCAB_SHARD,
        dtype=dtype,
        fill=fill,
        device=old.values.device,
    )
    del old


# The DSpark speculator of this process (its draft-logits cache feeds the
# verify sampler).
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
    sharded = ROUTES.on("ergo_draft_markov_sharded")
    replicated = ROUTES.on("ergo_draft_markov")
    if not (sharded or replicated):
        return
    cache = spec.draft_logits
    if cache is not None and cache.values.dtype == torch.float32:
        _bind_fp32_markov(spec, model, sharded)
        return
    reason = markov_static_reason(spec, model)
    if reason is not None:
        logger.info("amd_kernels ergo_draft_markov: stock Markov loop (%s)", reason)
        return
    if sharded:
        why = sampling_defaults_reason(spec.vllm_config) or _sharded_reason(spec, model)
        if why is not None:
            logger.info(
                "amd_kernels ergo_draft_markov_sharded: off (%s); the draft-logits "
                "cache stays replicated",
                why,
            )
        else:
            try:
                draft_cache_sharded(spec)
                handle = ShardedMarkov(spec, model)
                handle.warm_up()
                spec.akr_sharded_markov = handle
                logger.info(
                    "amd_kernels ergo_draft_markov_sharded: on (vocab-sharded "
                    "draft-logits cache %s)",
                    tuple(spec.draft_logits.values.shape),
                )
                return
            except Exception as e:
                logger.exception("amd_kernels ergo_draft_markov_sharded failed")
                ROUTES.fail("ergo_draft_markov_sharded", f"{type(e).__name__}: {e}")
                raise
    if replicated:
        try:
            spec.akr_markov = ReplicatedMarkov(spec, model)
            logger.info("amd_kernels ergo_draft_markov: on")
        except Exception as e:
            logger.exception("amd_kernels ergo_draft_markov failed")
            ROUTES.fail("ergo_draft_markov", f"{type(e).__name__}: {e}")


def _bind_fp32_markov(spec, model, sharded: bool) -> None:
    """An FP32 draft head: the amd-kernels chains take BF16 logits, so
    `ergo_draft_markov_sharded` runs the Triton chain of `akr_markov_fp32`
    (replicated FP32 cache, any verify sampler)."""
    reason = (
        ("route ergo_draft_markov_sharded off" if not sharded else None)
        or markov_static_reason(spec, model, torch.float32)
        or _sharded_reason(spec, model, verify_sampler=False)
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


def _sharded_reason(spec, model, verify_sampler: bool = True) -> str | None:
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
    if verify_sampler and spec.max_num_reqs > 64:
        return f"max_num_seqs {spec.max_num_reqs} (> 64, the verify sampler's limit)"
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
    if model is None or not ROUTES.routes():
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
    """Body of the `ergo_akr_draft_attention` op: the draft-block kernel on the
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
    if not decode_rows_ok(n * (handle.ql + 1)):
        return f"{n} requests (<= {MIN_ROWS} target rows: mono decode)"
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
