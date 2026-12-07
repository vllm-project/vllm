# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused LM head / sampling / verify path of the mono decode steps.

`MonoLmHead.serve` runs on a decode step (see `eligible`): vLLM's local-shard
GEMM, one kernel over the shard's logits (`kernels.local_pick`), one tiny
all-gather of the per-row words across the TP group, and one kernel that
reduces them and verifies the drafts of every request (`kernels.verify`). The
logits are never gathered, and vLLM's logits-stats, rejection, resample and
bookkeeping kernels do not run. A step that is not eligible takes vLLM's own
sampler untouched.

Numerics: greedy rows pick the lowest id of the largest bf16 logit, as vLLM's
argmax does. Rows with temperature draw with vLLM's own Gumbel noise
(`gumbel_sample`: same seed, position and token id), so a temperature row's
draw equals vLLM's on the same logits; top-p rows draw by rejection sampling
of the nucleus (see `kernels`). Drafts are verified by match (accepted iff
equal to the target's pick), or by vLLM's synthetic acceptance rates with its
own random numbers (same accepted lengths as `_rejection_kernel`).
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.models.deepseek_v41.amd.mono.lm_head import kernels as K
from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
from vllm.v1.worker.gpu.sample.penalties import PenaltiesState

logger = init_logger(__name__)

MAX_ROWS = 48
# Rows with a smaller top_p fall back to vLLM's sampler: the nucleus is small
# enough that the R rejection draws may all miss it.
MIN_TOP_P = 0.8
# The widest min_tokens stop-id list compiled before serving (a wider one, a
# rare case, compiles at first use: up to 128 ids, about 20 s).
WARM_STOP_IDS = 16


@dataclass
class Served:
    """The tensors of a step the fused path served."""

    sampled: torch.Tensor  # [num_reqs, width] int64
    num_sampled: torch.Tensor  # [num_reqs] int32
    num_rejected: torch.Tensor  # [num_reqs] int32
    input_batch: Any


def _state(sampler, cls):
    return next(p for p in sampler.logits_processors if isinstance(p, cls))


def custom_processors(sampler) -> bool:
    """Whether the sampler has logits processors other than vLLM's own."""
    return any(
        not isinstance(p, (LogitBiasState, PenaltiesState, BadWordsState))
        for p in sampler.logits_processors
    )


def unsupported_reason(sampler, req_idx: int, sampling_params) -> str | None:
    """Why a request may not be served by the fused path, from its params (the
    step also checks what depends on the batch), or None. Requests with
    min_tokens are served: the head masks their stop tokens as vLLM does."""
    states = sampler.sampling_states
    if states.seeds_set[req_idx]:
        return "a per-request seed"
    if sampling_params.logprobs is not None:
        return "logprobs"
    if getattr(sampling_params, "prompt_logprobs", None) is not None:
        return "prompt logprobs"
    if getattr(sampling_params, "structured_outputs", None) is not None:
        return "structured outputs"
    if states.min_p.np[req_idx] != 0.0:
        return "min_p"
    if states.top_k.np[req_idx] != states.vocab_size:
        return f"top_k {states.top_k.np[req_idx]}"
    if states.temperature.np[req_idx] != 0.0 and states.top_p.np[req_idx] < MIN_TOP_P:
        return f"top_p {states.top_p.np[req_idx]}"
    bias = _state(sampler, LogitBiasState)
    if (
        bias.num_allowed_token_ids.np[req_idx]
        or bias.num_logit_bias.np[req_idx]
        or bias.restore_when_all_masked.np[req_idx]
    ):
        return "logit bias or allowed token ids"
    if _state(sampler, PenaltiesState).use_penalty[req_idx]:
        return "penalties"
    if _state(sampler, BadWordsState).num_bad_words.np[req_idx]:
        return "bad words"
    thinking = sampler.thinking_budget_state
    if thinking.enabled and thinking.use_thinking_budget[req_idx]:
        return "a thinking budget"
    return None


def request_supported(sampler, req_idx: int, sampling_params) -> bool:
    reason = unsupported_reason(sampler, req_idx, sampling_params)
    if reason is not None:
        logger.info_once(
            "DSv4.1 mono fused LM head: a request is not served: %s.", reason
        )
    return reason is None


class MonoLmHead:
    def __init__(self, state, vllm_config, model, device, sampler, rejection) -> None:
        self.state = state
        self.model = model
        self.device = device
        self.sampler = sampler
        self.rejection = rejection
        self.tp = get_tp_group().world_size
        lm_head = getattr(model, "lm_head", None)
        if lm_head is None:
            lm_head = model.language_model.lm_head
        self.vocab_start = int(lm_head.shard_indices.padded_org_vocab_start_index)
        local = self.local_cols = int(lm_head.num_embeddings_per_partition)
        mc = vllm_config.model_config
        self.logits_dtype = mc.head_dtype or mc.dtype
        self.n_valid = max(
            0, min(local, int(lm_head.org_vocab_size) - self.vocab_start)
        )
        spec = vllm_config.speculative_config
        self.spec = spec
        self.width = (spec.num_speculative_tokens + 1) if spec is not None else 1
        self.synthetic = (
            rejection.synthetic_conditional_rates if rejection is not None else None
        )
        # temperature rows are served when no draft distribution is needed for
        # a distribution-preserving acceptance test; block verification keeps
        # vLLM's rejection sampler for them (greedy rows: a match either way)
        self.sample_ok = (
            spec is None
            or self.synthetic is not None
            or (
                spec.draft_sample_method != "probabilistic"
                and spec.rejection_sample_method != "block"
            )
        )
        self.input_batch = None
        self.grammar_output = None
        self.has_masked = False
        self.served: Served | None = None
        self.num_served = 0
        self.num_fallback = 0

    def warm_up(self) -> None:
        """Compile the kernel variants a served step can take (greedy,
        temperature, top-p, each with up to WARM_STOP_IDS min_tokens stop ids):
        the startup's steps take the greedy one only."""
        sampler, dev, rows = self.sampler, self.device, self.width
        states = sampler.sampling_states
        bias = _state(sampler, LogitBiasState)
        stops = [None] + [
            K.StopIds(
                bias.stop_token_ids.gpu,
                bias.num_stop_token_ids.gpu,
                bias.min_lens.gpu,
                1 << i,
            )
            for i in range(WARM_STOP_IDS.bit_length())
        ]
        logits = torch.empty(rows, self.local_cols, dtype=self.logits_dtype, device=dev)
        splits = K.num_splits(self.local_cols)
        i32 = torch.zeros(rows + 1, dtype=torch.int32, device=dev)
        i64 = torch.zeros(rows, dtype=torch.int64, device=dev)
        f32 = torch.empty(rows, splits, K.TOPP_RACES, dtype=torch.float32, device=dev)
        temperature, top_p, seeds = (
            states.temperature.gpu,
            states.top_p.gpu,
            states.seeds.gpu,
        )
        for hot, topp in ((False, False), (True, False), (True, True)):
            if hot and not self.sample_ok:
                continue
            races = K.TOPP_RACES if topp else 1
            words = torch.empty(
                rows, splits, K.pack_words(races), dtype=torch.int32, device=dev
            )
            for stop in stops:
                K.local_pick(
                    logits, words, i64, temperature, top_p, seeds, i64, i64,
                    self.vocab_start, self.n_valid, hot, topp, stop, warmup=True,
                )  # fmt: skip
                if topp:
                    K.mass(
                        logits, words, f32, i64, temperature, self.vocab_start,
                        self.n_valid, self.tp, i64, i64, stop, warmup=True,
                    )  # fmt: skip
            sampled = torch.empty(1, self.width, dtype=torch.int64, device=dev)
            K.verify(
                sampled, i32[:1], i32[:1], words, f32 if topp else None, self.tp,
                self.local_cols, i32[:2], i64[:1], i32[:rows], i64, i32[:rows],
                i64, i32[:1], sampler.req_states.prefill_len.gpu, temperature,
                top_p, seeds, self.synthetic, hot, topp, warmup=True,
            )  # fmt: skip

    # -- per step ---------------------------------------------------------
    def begin(self, input_batch, grammar_output, has_masked: bool) -> None:
        self.input_batch = input_batch
        self.grammar_output = grammar_output
        self.has_masked = has_masked
        self.served = None

    def ineligible(self) -> str | None:
        """Why the step is not served, or None. Host arrays only, and
        identical on every TP rank."""
        ib = self.input_batch
        if ib is None:
            return "no batch"
        if self.has_masked:
            return "masked token ids"
        if self.grammar_output is not None or ib.has_structured_output_reqs:
            return "structured output"
        if ib.num_reqs == 0 or ib.has_prefill:
            return "prefill or empty batch"
        if ib.logits_indices.shape[0] > MAX_ROWS:
            return f"more than {MAX_ROWS} logits rows"
        if ib.dcp_local_seq_lens is not None:
            return "decode context parallel"
        if custom_processors(self.sampler):
            return "custom logits processors"
        idx = ib.idx_mapping_np[: ib.num_reqs]
        if not self.sampler.mono_req_ok[idx].all():
            return "a request with logprobs, a seed, penalties or processors"
        if self.sampler.get_logprobs_dims(idx) is not None:
            return "logprobs"
        states = self.sampler.sampling_states
        if not self.sample_ok and (states.temperature.np[idx] != 0.0).any():
            return "temperature rows with a probabilistic draft"
        return None

    def eligible(self) -> tuple[bool, bool, bool]:
        """(served, any temperature row, any top-p row)."""
        reason = self.ineligible()
        if reason is not None:
            logger.info_once("DSv4.1 mono fused LM head: step not served: %s.", reason)
            return False, False, False
        ib = self.input_batch
        assert ib is not None
        idx = ib.idx_mapping_np[: ib.num_reqs]
        states = self.sampler.sampling_states
        hot = states.temperature.np[idx] != 0.0
        top_p = states.top_p.np[idx]
        return True, bool(hot.any()), bool((hot & (top_p < 1.0)).any())

    def serve(self, hidden_states: torch.Tensor) -> bool:
        """Run the fused path on the step's rows; True when it served them."""
        ok, hot, topp = self.eligible()
        if not ok:
            self.input_batch = None
            self.num_fallback += 1
            return False
        ib = self.input_batch
        assert ib is not None
        sampler = self.sampler
        states = sampler.sampling_states
        local = self.model.compute_logits_local(hidden_states)
        rows = local.shape[0]
        stop = self._stop_ids(ib)
        races = K.TOPP_RACES if topp else 1
        splits = K.num_splits(local.shape[1])
        words = torch.empty(
            rows, splits, K.pack_words(races), dtype=torch.int32, device=self.device
        )
        temperature = states.temperature.gpu
        top_p = states.top_p.gpu
        seeds = states.seeds.gpu
        K.local_pick(
            local, words, ib.expanded_idx_mapping, temperature, top_p, seeds,
            ib.logits_indices, ib.positions, self.vocab_start, self.n_valid,
            hot, topp, stop,
        )  # fmt: skip
        gathered = self._gather(words)
        mass = None
        if topp:
            local_mass = torch.empty(
                rows, splits, K.TOPP_RACES, dtype=torch.float32, device=self.device
            )
            K.mass(
                local, gathered, local_mass, ib.expanded_idx_mapping, temperature,
                self.vocab_start, self.n_valid, self.tp, ib.logits_indices,
                ib.positions, stop,
            )  # fmt: skip
            mass = self._gather(local_mass)
        num_reqs = ib.num_reqs
        sampled = torch.empty(
            num_reqs, self.width, dtype=torch.int64, device=self.device
        )
        num_sampled = torch.empty(num_reqs, dtype=torch.int32, device=self.device)
        num_rejected = torch.empty_like(num_sampled)
        K.verify(
            sampled, num_sampled, num_rejected, gathered, mass, self.tp,
            local.shape[1], ib.cu_num_logits, ib.idx_mapping,
            ib.expanded_local_pos, ib.logits_indices, ib.input_ids, ib.positions,
            ib.seq_lens, sampler.req_states.prefill_len.gpu, temperature, top_p,
            seeds, self.synthetic, hot, topp,
        )  # fmt: skip
        self.served = Served(sampled, num_sampled, num_rejected, ib)
        self.input_batch = None
        self.num_served += 1
        return True

    def _stop_ids(self, ib) -> "K.StopIds | None":
        """The stop tokens min_tokens masks, when a request of the batch has
        any (the rows past min_tokens compare and mask nothing)."""
        bias = _state(self.sampler, LogitBiasState)
        num = bias.num_stop_token_ids.np[ib.idx_mapping_np[: ib.num_reqs]]
        width = int(num.max())
        if width == 0:
            return None
        return K.StopIds(
            bias.stop_token_ids.gpu,
            bias.num_stop_token_ids.gpu,
            bias.min_lens.gpu,
            width,
        )

    def _gather(self, x: torch.Tensor) -> torch.Tensor:
        if self.tp == 1:
            return x
        if x.dtype == torch.int32:
            # The words travel as float32 bits: AITER's all-gather (about
            # 5 us) takes float dtypes only, NCCL's takes about 12 us.
            rows = x.shape[0]
            gathered = get_tp_group().all_gather(
                x.view(rows, -1).view(torch.float32), dim=0
            )
            return gathered.view(torch.int32).view(-1, *x.shape[1:])
        return get_tp_group().all_gather(x, dim=0)

    def take(self, input_batch) -> Served | None:
        served, self.served = self.served, None
        if served is not None and served.input_batch is input_batch:
            return served
        return None


def new_request_flags(max_num_reqs: int) -> np.ndarray:
    return np.zeros(max_num_reqs, dtype=bool)
