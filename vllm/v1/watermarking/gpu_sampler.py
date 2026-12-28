# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from typing import Literal

import numpy as np
import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.watermarking.watermarker import (
    RandomSampler,
    Watermarker,
    resolve_watermark_context_starts,
    warn_greedy_not_watermarked,
)
from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.sample.topk_topp_sampler import apply_top_k_top_p
from vllm.v1.worker.gpu.sample.watermark import repeated_context_mask


class GPUWatermarkSampler(Sampler):
    def __init__(
        self,
        watermarker: Watermarker,
        *args,
        deduplicate_contexts: Literal["none", "single_turn", "all"] = "single_turn",
        deduplicate_contexts_max_history: int | None = 8192,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.watermarker = watermarker
        self.deduplicate_contexts = deduplicate_contexts
        self.deduplicate_contexts_max_history = deduplicate_contexts_max_history
        self.watermarking = UvaBackedTensor(
            self.sampling_states.max_num_reqs, dtype=torch.bool
        )
        self.watermarking.np.fill(True)
        self.watermarking.copy_to_uva()
        # -1 marks "unset": the context start is the request prompt length.
        self.watermark_context_start = UvaBackedTensor(
            self.sampling_states.max_num_reqs, dtype=torch.int32
        )
        self.watermark_context_start.np.fill(-1)
        self.watermark_context_start.copy_to_uva()

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> None:
        super().add_request(req_idx, sampling_params)
        self.watermarking.np[req_idx] = sampling_params.watermarking
        context_start = sampling_params._watermark_context_start
        self.watermark_context_start.np[req_idx] = (
            -1 if context_start is None else context_start
        )
        if (
            sampling_params.watermarking
            and sampling_params.temperature == 0
            and not self.watermarker.supports_greedy
        ):
            warn_greedy_not_watermarked()

    def apply_staged_writes(self) -> None:
        super().apply_staged_writes()
        self.watermarking.copy_to_uva()
        self.watermark_context_start.copy_to_uva()

    def sample(
        self,
        logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
        pos: torch.Tensor,
        input_ids: torch.Tensor,
        expanded_local_pos: torch.Tensor,
        seq_lens_upper_bound_np: np.ndarray,
        return_logprobs: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bias raw logits before sampling-param processing.

        Bias-based watermarkers (supports_greedy=True) must see raw logits so
        that the green-list bias is applied before top-k/top-p filtering: a
        green token just outside top-k can be promoted into the candidate set
        by +delta.

        Noise-based watermarkers (Gumbel) are unaffected: their watermark is
        applied inside _sample_random after top-k/top-p, as before.
        """
        if self.watermarker.supports_greedy:
            watermarking = self.watermarking.np[idx_mapping_np]
            if np.any(watermarking):
                contexts = self._get_contexts(expanded_idx_mapping)
                enabled = self.watermarking.gpu[expanded_idx_mapping]
                # Same context guards as the noise path below: no watermark
                # on a partial context (-1 padded) or on one repeated within
                # the configured dedup scope (the anti-degeneration guard).
                enabled &= ~(contexts < 0).any(dim=-1)
                if self.deduplicate_contexts != "none":
                    enabled &= ~self._get_repeated_contexts(
                        expanded_idx_mapping, contexts
                    )
                logits = self.watermarker.bias(logits, contexts, enabled)
        return super().sample(
            logits,
            expanded_idx_mapping,
            idx_mapping,
            idx_mapping_np,
            pos,
            input_ids,
            expanded_local_pos,
            seq_lens_upper_bound_np,
            return_logprobs,
        )

    def _sample_random(
        self,
        processed_logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
        pos: torch.Tensor,
        top_k: torch.Tensor | None,
        top_p: torch.Tensor | None,
        use_fused_sampler: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.watermarker.supports_greedy:
            # Bias-based watermarkers (e.g. SBW): bias was already applied on
            # raw logits in sample() before apply_sampling_params ran.
            # top-k/top-p filtering and sampling are handled by the base class.
            return super()._sample_random(
                processed_logits,
                expanded_idx_mapping,
                idx_mapping_np,
                pos,
                top_k,
                top_p,
                use_fused_sampler,
            )

        # Noise-based watermarkers (e.g. Gumbel): filter first, then the
        # watermarker adds noise and samples.
        watermarking = self.watermarking.np[idx_mapping_np]
        enabled = watermarking & (
            self.sampling_states.temperature.np[idx_mapping_np] != 0
        )
        if not np.any(enabled):
            return super()._sample_random(
                processed_logits,
                expanded_idx_mapping,
                idx_mapping_np,
                pos,
                top_k,
                top_p,
                use_fused_sampler,
            )

        processed_logits = apply_top_k_top_p(processed_logits, top_k, top_p)
        contexts = self._get_contexts(expanded_idx_mapping)
        repeated_contexts = None
        if self.deduplicate_contexts != "none":
            repeated_contexts = self._get_repeated_contexts(
                expanded_idx_mapping, contexts
            )

        temperatures = self.sampling_states.temperature.gpu[expanded_idx_mapping]
        watermarking = self.watermarking.gpu[expanded_idx_mapping] & (temperatures != 0)
        skip_mask = ~watermarking | (contexts < 0).any(dim=-1)
        if repeated_contexts is not None:
            skip_mask |= repeated_contexts

        random_sampler = RandomSampler(
            expanded_idx_mapping=expanded_idx_mapping,
            temperatures=self.sampling_states.temperature.gpu,
            seeds=self.sampling_states.seeds.gpu,
            positions=pos,
            use_fp64=self.use_fp64_gumbel,
        )
        output = self.watermarker.sample(
            processed_logits,
            contexts,
            random_sampler,
            skip_mask=skip_mask,
        )
        sampled = output.token_ids
        output_logits = output.logits
        # Expanded rows each copy a request's temperature, so checking the
        # request temperatures covers all expanded rows
        if self.sampling_states.any_greedy(idx_mapping_np):
            sampled = torch.where(
                temperatures == 0,
                processed_logits.argmax(dim=-1),
                sampled,
            )
        return sampled, output_logits

    def set_watermarked_sample_as_argmax(
        self,
        processed_logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
        pos: torch.Tensor,
        draft_sampled: torch.Tensor,
        expanded_local_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, Callable[[], None] | None]:
        """+inf at the watermarked sample plus temperature 0 makes the greedy
        rejection path accept only that sample. Call the returned restore after
        `rejection_sample`: `processed_logits` can be the raw logits, which
        `_verify_in_chunks` reads later.
        """
        temperature = self.sampling_states.temperature.gpu
        enabled = self.watermarking.np[idx_mapping_np] & (
            self.sampling_states.temperature.np[idx_mapping_np] != 0
        )
        if not np.any(enabled):
            return temperature, None

        contexts = self._get_contexts(
            expanded_idx_mapping, expanded_local_pos, draft_sampled
        )
        watermarking = self.watermarking.gpu[expanded_idx_mapping] & (
            temperature[expanded_idx_mapping] != 0
        )
        skip_mask = ~watermarking | (contexts < 0).any(dim=-1)
        if self.deduplicate_contexts != "none":
            skip_mask |= self._get_repeated_contexts(
                expanded_idx_mapping, contexts, expanded_local_pos
            )
        random_sampler = RandomSampler(
            expanded_idx_mapping=expanded_idx_mapping,
            temperatures=temperature,
            seeds=self.sampling_states.seeds.gpu,
            positions=pos,
            use_fp64=self.use_fp64_gumbel,
        )
        sampled = self.watermarker.sample(
            processed_logits,
            contexts,
            random_sampler,
            skip_mask=skip_mask,
        ).token_ids.unsqueeze(-1)
        original = processed_logits.gather(1, sampled)
        processed_logits.scatter_(
            1, sampled, torch.where(watermarking.unsqueeze(-1), float("inf"), original)
        )

        def restore() -> None:
            processed_logits.scatter_(1, sampled, original)

        return torch.where(
            self.watermarking.gpu & (temperature != 0), 0.0, temperature
        ), restore

    def _get_repeated_contexts(
        self,
        expanded_idx_mapping: torch.Tensor,
        contexts: torch.Tensor,
        expanded_local_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        boundary_lens = resolve_watermark_context_starts(
            self.watermark_context_start.gpu.to(torch.int64),
            self.req_states.prompt_len.gpu.to(torch.int64),
        )
        repeated = repeated_context_mask(
            self.req_states.all_token_ids.gpu,
            expanded_idx_mapping,
            boundary_lens,
            self.req_states.total_len.gpu,
            contexts,
            self.deduplicate_contexts_max_history,
            include_prompt=self.deduplicate_contexts == "all",
            skip_partial_context=(
                self.deduplicate_contexts == "all" and expanded_local_pos is None
            ),
            history_offsets=expanded_local_pos,
            local_positions=expanded_local_pos,
            num_speculative_steps=(
                self.num_speculative_tokens if expanded_local_pos is not None else 0
            ),
        )
        return repeated

    def _get_contexts(
        self,
        expanded_idx_mapping: torch.Tensor,
        expanded_local_pos: torch.Tensor | None = None,
        draft_sampled: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build contexts for flattened verification rows.

        With committed tokens `[10, 11]`, drafts `[20, 21]`, and width 2,
        local positions `[0, 1, 2]` use contexts `[10, 11]`, `[11, 20]`,
        and `[20, 21]`. The first verification row precedes the first draft.
        """
        context_width = self.watermarker.context_width
        req_indices = expanded_idx_mapping.to(torch.int64)
        valid_reqs = req_indices >= 0
        safe_req_indices = req_indices.clamp_min(0)
        total_lens = self.req_states.total_len.gpu[safe_req_indices].to(torch.int64)
        prompt_lens = self.req_states.prompt_len.gpu[safe_req_indices].to(torch.int64)
        context_starts = self.watermark_context_start.gpu[safe_req_indices].to(
            torch.int64
        )
        context_starts = resolve_watermark_context_starts(context_starts, prompt_lens)
        if expanded_local_pos is None:
            expanded_local_pos = torch.zeros_like(req_indices)
        else:
            expanded_local_pos = expanded_local_pos.to(torch.int64)
        offsets = torch.arange(
            -context_width, 0, dtype=torch.int64, device=req_indices.device
        )
        positions = (
            total_lens.unsqueeze(-1) + expanded_local_pos.unsqueeze(-1) + offsets
        )
        committed = positions < total_lens.unsqueeze(-1)
        valid_committed = (
            valid_reqs.unsqueeze(-1)
            & committed
            & (positions >= context_starts.unsqueeze(-1))
        )
        committed_contexts = self.req_states.all_token_ids.gpu[
            safe_req_indices.unsqueeze(-1),
            positions.clamp(0, self.req_states.all_token_ids.gpu.shape[1] - 1),
        ]
        contexts = torch.where(valid_committed, committed_contexts, -1)
        if draft_sampled is None:
            return contexts

        row_indices = torch.arange(
            len(req_indices), dtype=torch.int64, device=req_indices.device
        )
        draft_offsets = positions - total_lens.unsqueeze(-1)
        draft_indices = (
            row_indices.unsqueeze(-1)
            - expanded_local_pos.unsqueeze(-1)
            + draft_offsets
            + 1
        )
        valid_drafts = (
            valid_reqs.unsqueeze(-1)
            & ~committed
            & (draft_offsets < expanded_local_pos.unsqueeze(-1))
        )
        draft_contexts = draft_sampled[draft_indices.clamp(0, len(draft_sampled) - 1)]
        return torch.where(valid_drafts, draft_contexts, contexts)
