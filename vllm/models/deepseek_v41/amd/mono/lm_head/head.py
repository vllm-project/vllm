# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused LM head / sampling / verify path of the mono decode steps.

On an eligible decode step, `MonoLmHead.serve` runs the local-shard GEMM and
then, without top-p rows, the two launches of `merged` (pick and push to every
rank's mailbox; poll, verify and bookkeeping). With top-p rows, or when the
mailbox is unavailable, it runs `kernels.local_pick`, one small all-gather
across TP and `kernels.verify`. The logits are never gathered. Other steps use
vLLM's own sampler.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.models.deepseek_v41.amd.mono.common.peer_memory import MonoUnsupported
from vllm.models.deepseek_v41.amd.mono.common.waits import (
    WAIT_ERR_LM_HEAD_POLL,
    wait_error_name,
)
from vllm.models.deepseek_v41.amd.mono.lm_head import kernels as K
from vllm.models.deepseek_v41.amd.mono.lm_head import merged
from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
from vllm.v1.worker.gpu.sample.penalties import PenaltiesState

logger = init_logger(__name__)

MAX_ROWS = merged.ROWCAP
# Rows with a smaller top_p fall back to vLLM's sampler: the nucleus is small
# enough that the R rejection draws may all miss it.
MIN_TOP_P = 0.8
# Widest min_tokens stop-id list compiled at warm-up; wider ones compile on use.
WARM_STOP_IDS = 16


@dataclass
class Served:
    """The tensors of a step the fused path served."""

    sampled: torch.Tensor  # [num_reqs, width] int64
    num_sampled: torch.Tensor  # [num_reqs] int32
    num_rejected: torch.Tensor  # [num_reqs] int32
    input_batch: Any
    # Set by the merged launch, which also ran the runner's `post_update` for
    # this step and counted the drafts: (drafted, verified) per request.
    post_updated: bool = False
    draft_counts: tuple[torch.Tensor, torch.Tensor] | None = None


def _state(sampler, cls):
    return next(p for p in sampler.logits_processors if isinstance(p, cls))


def custom_processors(sampler) -> bool:
    """Whether the sampler has logits processors other than vLLM's own."""
    return any(
        not isinstance(p, (LogitBiasState, PenaltiesState, BadWordsState))
        for p in sampler.logits_processors
    )


def unsupported_reason(sampler, req_idx: int, sampling_params) -> str | None:
    """Why the fused path cannot serve a request, or None (batch-level checks
    are in `MonoLmHead.ineligible`)."""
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
        # Temperature rows need vLLM's rejection sampler with probabilistic
        # drafts or block verification.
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
        self.taken: Served | None = None
        self.num_served = 0
        self.num_fallback = 0
        self.merged: merged.MergedHead | None = None
        if merged.supported(self.tp):
            try:
                self.merged = merged.MergedHead(
                    get_tp_group().cpu_group,
                    get_tp_group().rank_in_group,
                    self.tp,
                    device,
                    local,
                )
            except MonoUnsupported as err:  # raised on every rank
                logger.warning("DSv4.1 mono fused LM head: no merged tail: %s", err)

    def warm_up(self) -> None:
        """Compile the kernel variants a served step can take."""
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

        if self.merged is not None:
            self._warm_up_merged(stops)

    def _warm_up_merged(self, stops) -> None:
        """Compile the kernels of `merged` (greedy and temperature, every stop
        width) without running them."""
        m = self.merged
        assert m is not None
        for rows in merged.warm_rows(self.local_cols, self.width):
            self._warm_up_rows(m, rows, stops)

    def _warm_up_rows(self, m, rows: int, stops) -> None:
        sampler, dev = self.sampler, self.device
        states = sampler.sampling_states
        req_states = sampler.req_states
        logits = torch.empty(rows, self.local_cols, dtype=self.logits_dtype, device=dev)
        i32 = torch.zeros(rows + 1, dtype=torch.int32, device=dev)
        i64 = torch.zeros(rows + 1, dtype=torch.int64, device=dev)
        for hot in (False, True):
            if hot and not self.sample_ok:
                continue
            for stop in stops:
                m.pick_push(
                    logits, i64, states.temperature.gpu, states.seeds.gpu, i64, i64,
                    self.vocab_start, self.n_valid, hot, stop, 0, compile_only=True,
                )  # fmt: skip
        sampled = torch.empty(1, self.width, dtype=torch.int64, device=dev)
        m.final(
            0, rows, sampled, i32[:1], i32[:1], i32[:2], i64[:1], i32[:rows], i64,
            i32[:rows], i64, i32[:1], req_states.prefill_len.gpu, states.seeds.gpu,
            self.synthetic, self._post_args(i32), self._count_args(i64[:1], i64[:1]),
            compile_only=True,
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
        if self.merged is not None and not topp:
            return self._serve_merged(local, ib, hot, stop)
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

    def _post_args(self, query_start_loc) -> tuple:
        """The tensors of the runner's `post_update` that the merged launch
        updates."""
        sampler = self.sampler
        req_states = sampler.req_states
        return (
            req_states.num_computed_tokens.gpu,
            req_states.last_sampled_tokens,
            sampler.penalties_state.output_bin_counts,
            query_start_loc,
            req_states.all_token_ids.gpu,
            req_states.total_len.gpu,
        )

    def _count_args(self, drafted, verified) -> tuple | None:
        if self.spec is None:
            return None
        return (
            self.sampler.req_states.draft_tokens,
            drafted,
            verified,
            self.state.num_new_sampled_tokens_per_step,
        )

    def _serve_merged(self, local, ib, hot: bool, stop) -> bool:
        """Pick and push, then one launch per request that polls the mailbox,
        verifies, counts the drafts and does the runner's `post_update`."""
        sampler = self.sampler
        states = sampler.sampling_states
        m = self.merged
        assert m is not None
        tag = m.next_tag()
        m.pick_push(
            local, ib.expanded_idx_mapping, states.temperature.gpu, states.seeds.gpu,
            ib.logits_indices, ib.positions, self.vocab_start, self.n_valid, hot,
            stop, tag,
        )  # fmt: skip
        num_reqs = ib.num_reqs
        sampled = torch.empty(
            num_reqs, self.width, dtype=torch.int64, device=self.device
        )
        num_sampled = torch.empty(num_reqs, dtype=torch.int32, device=self.device)
        num_rejected = torch.empty_like(num_sampled)
        counts = None
        if self.spec is not None and ib.num_draft_tokens_per_req is not None:
            counts = (
                torch.empty(num_reqs, dtype=torch.int64, device=self.device),
                torch.empty(num_reqs, dtype=torch.int64, device=self.device),
            )
        m.final(
            tag, local.shape[0], sampled, num_sampled, num_rejected,
            ib.cu_num_logits, ib.idx_mapping,
            ib.expanded_local_pos, ib.logits_indices, ib.input_ids, ib.positions,
            ib.seq_lens, sampler.req_states.prefill_len.gpu, states.seeds.gpu,
            self.synthetic, self._post_args(ib.query_start_loc),
            self._count_args(*counts) if counts is not None else None,
        )  # fmt: skip
        torch._assert_async(
            m.error[0] == 0,
            "DSv4.1 mono fused LM head: "
            f"{wait_error_name(WAIT_ERR_LM_HEAD_POLL)} timed out "
            f"(error code {WAIT_ERR_LM_HEAD_POLL})",
        )
        self.served = Served(sampled, num_sampled, num_rejected, ib, True, counts)
        self.input_batch = None
        self.num_served += 1
        return True

    def _stop_ids(self, ib) -> "K.StopIds | None":
        """The min_tokens stop ids of the batch, or None when it has none."""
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
            # Sent as float32 bits: AITER's all-gather takes float dtypes only.
            rows = x.shape[0]
            gathered = get_tp_group().all_gather(
                x.view(rows, -1).view(torch.float32), dim=0
            )
            return gathered.view(torch.int32).view(-1, *x.shape[1:])
        return get_tp_group().all_gather(x, dim=0)

    def take(self, input_batch) -> Served | None:
        served, self.served = self.served, None
        if served is not None and served.input_batch is input_batch:
            self.taken = served
            return served
        self.taken = None
        return None

    def take_draft_counts(self, input_batch):
        """(drafted, verified) per request of the step just served by the merged
        launch, or None."""
        taken = self.taken
        if taken is not None and taken.input_batch is input_batch:
            return taken.draft_counts
        return None

    def post_update_done(self, sampled_tokens) -> bool:
        """Whether the merged launch already ran the runner's `post_update` for
        these sampled tokens (once)."""
        taken, self.taken = self.taken, None
        return (
            taken is not None and taken.post_updated and taken.sampled is sampled_tokens
        )


def new_request_flags(max_num_reqs: int) -> np.ndarray:
    return np.zeros(max_num_reqs, dtype=bool)
