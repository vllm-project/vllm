# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single- and double-forward drafting.

Single forward: the target model runs a mask canvas after each request's rows
in the same forward pass (see `ZayaForCausalLM`), anchored at the last verified
token. Once `a` drafts are accepted, canvas row `a + 1 + i` predicts draft `i`.
Double forward: after verification, a canvas-only forward anchored at the newest
token, whose canvas row `i` predicts draft `i`. Either way the head's logits
plus a Markov bias from the previous draft are sampled one draft at a time,
optionally at a calibrated temperature (`calibrate_draft_logits`).

AR seeding (double forward, `"ar_seed": true`): the newest token's row of the
draft forward is causal, so the target head on it gives the target's own
distribution for the next token. Draft 0 is sampled from it (uncalibrated, no
Markov bias) and cached as its draft distribution like any other draft, so
verification accepts it unless the two forwards' numerics disagree; canvas
row `i` then predicts draft `i` for i >= 1, its Markov chain starting from
draft 0. Each verify step can then emit one token more than the canvas
drafts alone.
"""

from typing import Any

import torch
from torch import nn

from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.spec_decode.single_forward.config import (
    resolve_draft_temperature_scales,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

logger = init_logger(__name__)


def calibrate_draft_logits(
    logits: torch.Tensor, inv_scale: torch.Tensor
) -> torch.Tensor:
    """Draft logits divided by the calibration scale (`inv_scale`: one 1/tau
    per row), as one FP32 multiply rounded to the logits dtype.

    Exactness rests on one invariant: the logits returned here are both the
    ones sampled and the ones stored in the draft logits cache, which the
    rejection sampler reads as the draft distribution. Verifying a draft drawn
    from q' against any other q changes the output distribution.
    """
    return (logits.float() * inv_scale[:, None]).to(logits.dtype)


class SingleForwardSpeculator(DraftModelSpeculator):
    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        if not getattr(target_model, "single_forward", False):
            raise ValueError(
                f"{type(target_model).__name__} does not support single_forward "
                "or double_forward"
            )
        self.target_model = target_model
        head = target_model.single_forward_head
        rows = target_model.canvas.rows
        steps = torch.arange(self.num_speculative_steps, device=self.device)
        self._step_cols = steps.to(torch.int32)
        self._row_offsets = steps + 1
        self._max_row = rows - 1
        spec_config = self.vllm_config.speculative_config
        assert spec_config is not None and spec_config.method is not None
        scales, settings, source = resolve_draft_temperature_scales(
            spec_config.speculator_options,
            getattr(target_model.config, "single_forward", None),
            spec_config.method,
            self.num_speculative_steps,
        )
        logger.info_once(
            "Draft temperature calibration: %s (from %s)",
            str(settings or {"draft_temperature_scale": 1.0}),
            source,
        )
        # [k + 1, k] 1/tau by (drafts accepted in the previous step, draft
        # step), read on device so captured graphs replay it
        self._inv_scale = (
            None
            if scales is None
            else 1.0 / torch.tensor(scales, dtype=torch.float32, device=self.device)
        )
        options = spec_config.speculator_options or {}
        self._ar_seed = bool(options.get("ar_seed", False))
        if self._ar_seed:
            logger.info_once(
                "AR seeding: draft 0 from the target head, %d canvas drafts",
                self.num_speculative_steps - 1,
            )
        return head

    def set_attn(self, *args, **kwargs) -> None:
        # Drafting reads the target's canvas; it has no attention of its own.
        return

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        # The whole proposal (for double-forward drafting, the draft forward too)
        # replays a full graph per decode batch size
        self._graphs: dict[tuple[int, bool], torch.cuda.CUDAGraph] = {}
        self._use_graphs = cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
        n = self.max_num_reqs
        self._num_sampled = torch.zeros(n, dtype=torch.int32, device=self.device)
        self._prev = torch.zeros(n, dtype=torch.int64, device=self.device)

    def capture(self) -> None:
        if not self._use_graphs:
            return
        rows = 1 + self.num_speculative_steps
        sizes = self.vllm_config.compilation_config.cudagraph_capture_sizes or []
        num_reqs = sorted(
            {
                n // rows
                for n in sizes
                if n % rows == 0 and n // rows <= self.max_num_reqs
            },
            reverse=True,
        )
        # Single-forward drafting also drafts with a forward of its own after
        # steps that ran no canvas
        draft_forward = (True,) if self.target_model.double_forward else (False, True)
        self.idx_mapping.fill_(-1)
        pool = current_platform.get_global_graph_pool()
        for n in num_reqs:
            for double_forward in draft_forward:
                self._propose(n, double_forward)  # warm up
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool):
                    self._propose(n, double_forward)
                self._graphs[n, double_forward] = graph

    def _propose(self, num_reqs: int, double_forward: bool) -> None:
        """Draft into `draft_tokens` from the request inputs staged in buffers."""
        target = self.target_model
        idx_mapping = self.idx_mapping[:num_reqs]
        prev = self._prev[:num_reqs]
        steps = self.num_speculative_steps
        drafts = self.draft_tokens[:num_reqs]
        # Drafts before `first` are AR-seeded (see the module docstring)
        first = 1 if (double_forward and self._ar_seed) else 0
        need_inv = self._inv_scale is not None and self.draft_logits is not None
        inv_scale = None
        accepted = (self._num_sampled[:num_reqs] - 1).clamp(min=0)
        # The newest token sits after the anchor and the accepted drafts
        bonus_pos = target.canvas_anchor_positions[:num_reqs] + accepted + 1
        if double_forward:
            rows = target.double_forward_draft(prev, bonus_pos, accepted + 1)
            if self._ar_seed:
                prev = self._sample_root(
                    target.compute_logits(rows[:, 0]), idx_mapping, bonus_pos
                )
                drafts[:, 0] = prev
            # Canvas row i (row 1 + i here) predicts token at bonus_pos + 1 + i
            hidden = rows[:, 1 + first : 1 + steps]
        else:
            # Canvas rows of the drafts after the accepted prefix
            rows = (accepted[:, None] + self._row_offsets).clamp(max=self._max_row)
            batch_rows = torch.arange(num_reqs, device=self.device)[:, None]
            hidden = target.canvas_hidden[batch_rows, rows]
        base_logits = self.model.compute_draft_logits(hidden.flatten(0, 1))
        # Draft i sits at bonus_pos + 1 + i; sampling keys by position - 1
        base_logits = base_logits.view(num_reqs, steps - first, -1)
        if need_inv:
            assert self._inv_scale is not None
            inv_scale = self._inv_scale[accepted.clamp(max=steps).long(), first:]
        self._sample_draft_chain(
            base_logits,
            prev,
            idx_mapping,
            bonus_pos,
            drafts,
            inv_scale,
            first,
            steps,
        )

    def _sample_draft_chain(
        self,
        base_logits: torch.Tensor,
        prev: torch.Tensor,
        idx_mapping: torch.Tensor,
        bonus_pos: torch.Tensor,
        drafts: torch.Tensor,
        inv_scale: torch.Tensor | None,
        first: int,
        steps: int,
    ) -> None:
        for i in range(first, steps):
            logits = self.model.add_markov_bias(base_logits[:, i - first], prev)
            if self.draft_logits is None:
                prev = greedy_argmax(logits)
            else:
                if inv_scale is not None:
                    # Sampled and cached alike (see calibrate_draft_logits)
                    logits = calibrate_draft_logits(logits, inv_scale[:, i - first])
                prev = gumbel_sample(
                    logits,
                    idx_mapping,
                    self.temperature,
                    self.seeds,
                    bonus_pos + i,
                    apply_temperature=True,
                    is_drafting=True,
                    logits_cache=self.draft_logits.values,
                    logits_cache_col=self._step_cols[i],
                    use_fp64=self.use_fp64_gumbel,
                    logits_cache_row_mapping=self.draft_logits.row_mapping,
                )
            drafts[:, i] = prev

    def _sample_root(
        self,
        logits: torch.Tensor,
        idx_mapping: torch.Tensor,
        bonus_pos: torch.Tensor,
    ) -> torch.Tensor:
        """AR-seeded draft 0 from the target head's logits at the newest
        token's causal row: argmax when greedy, else drawn at the request's
        temperature and cached as draft 0's distribution."""
        if self.draft_logits is None:
            return greedy_argmax(logits)
        cache = self.draft_logits.values
        return gumbel_sample(
            logits.to(cache.dtype),
            idx_mapping,
            self.temperature,
            self.seeds,
            bonus_pos,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=cache,
            logits_cache_col=self._step_cols[0],
            use_fp64=self.use_fp64_gumbel,
            logits_cache_row_mapping=self.draft_logits.row_mapping,
        )

    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state=None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs=None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        drafts = self.draft_tokens[:num_reqs]
        target = self.target_model
        double_forward = target.double_forward or target.canvas_skipped
        target.canvas_skipped = False
        if dummy_run or is_profile:
            return drafts
        idx_mapping = input_batch.idx_mapping[:num_reqs]
        self._copy_request_inputs(num_reqs, idx_mapping, temperature, seeds)
        self._num_sampled[:num_reqs] = num_sampled[:num_reqs]
        self._prev[:num_reqs] = last_sampled[idx_mapping].view(num_reqs)
        sizes = [n for n, tf in self._graphs if n >= num_reqs and tf == double_forward]
        if sizes:
            self._graphs[min(sizes), double_forward].replay()
        else:
            self._propose(num_reqs, double_forward)
        return drafts
