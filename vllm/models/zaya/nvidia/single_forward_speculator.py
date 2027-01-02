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

import importlib.util
from typing import Any

import torch
from torch import nn

from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.interface import PromptEmbedsOverlay
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.spec_decode.single_forward.config import (
    resolve_draft_temperature_scales,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

logger = init_logger(__name__)

_SINGLE_FORWARD_PDL = (
    current_platform.is_cuda() and current_platform.has_device_capability(90)
)
_HAS_CUTEDSL_PREP = (
    current_platform.is_cuda()
    and current_platform.has_device_capability(100)
    and importlib.util.find_spec("cutlass") is not None
    and importlib.util.find_spec("cutlass.cute") is not None
)


def _fused_prep_enabled() -> bool:
    return _HAS_CUTEDSL_PREP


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
    # Strictly net-positive overlap with both greedy and probabilistic block
    # ChainRejectionSampler on SM100 (14*B <= 28 stays within one M=64 FP8 tile and
    # avoids SM/L2 contention with multi-request ChainRejectionSampler at B >= 3).
    _SF_PREFETCH_MAX_REQS = 2

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        if not getattr(target_model, "single_forward", False):
            raise ValueError(
                f"{type(target_model).__name__} does not support single_forward "
                "or double_forward"
            )
        self.target_model = target_model
        target_model.start_sf_draft_prefetch = self.start_sf_draft_prefetch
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
        # Aux stream for double-forward AR-seeded epilogue overlap (SM100+)
        self._draft_aux_stream: torch.cuda.Stream | None = None
        self._draft_fork_evt: torch.cuda.Event | None = None
        self._draft_join_evt: torch.cuda.Event | None = None
        # Aux stream and graphs for SF speculative 2*K-row draft-head prefetch
        self._sf_prefetch_stream: torch.cuda.Stream | None = None
        self._sf_prefetch_start_evt: torch.cuda.Event | None = None
        self._sf_prefetch_done_evt: torch.cuda.Event | None = None
        self._graphs: dict[tuple[int, bool], torch.cuda.CUDAGraph] = {}
        self._sf_prefetch_outs: dict[int, torch.Tensor] = {}
        self._sf_prefetch_eager_out: torch.Tensor | None = None
        self._sf_prefetch_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._sf_prefetched_propose_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._sf_prefetch_active_n: int = 0
        self._sf_prefetch_req_count: int = 0
        return head

    def set_attn(self, *args, **kwargs) -> None:
        # Drafting reads the target's canvas; it has no attention of its own.
        return

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        # The whole proposal (for double-forward drafting, the draft forward too)
        # replays a full graph per decode batch size
        self.release_graphs()
        self._use_graphs = cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
        n = self.max_num_reqs
        self._num_sampled = torch.zeros(n, dtype=torch.int32, device=self.device)
        self._prev = torch.zeros(n, dtype=torch.int64, device=self.device)
        # A model-provided fused Markov chain, used when sampling with a draft
        # logits cache; the loop in `_propose` is the fallback
        make = getattr(self.model, "sequential_sampler", None)
        self._sample_sequential = (
            make(n, self.device, self.use_fp64_gumbel) if make is not None else None
        )

    def _can_use_tf_overlap(self) -> bool:
        return _HAS_CUTEDSL_PREP and self.device.type == "cuda" and self._ar_seed

    def _ensure_draft_aux_stream(self) -> None:
        if self._draft_aux_stream is None:
            self._draft_aux_stream = torch.cuda.Stream(device=self.device)
            self._draft_fork_evt = torch.cuda.Event()
            self._draft_join_evt = torch.cuda.Event()

    def _can_use_sf_prefetch_static(self) -> bool:
        target = self.target_model
        ch = getattr(target, "canvas_hidden", None)
        steps = self.num_speculative_steps
        return (
            _HAS_CUTEDSL_PREP
            and self.device.type == "cuda"
            and not target.double_forward
            and steps > 0
            and 1 + 2 * steps <= target.canvas.rows
            and ch is not None
            and ch.is_cuda
            and ch.is_contiguous()
            and hasattr(self.model, "output_weight")
            and self.model.output_weight.element_size() == 2
            and self.model.output_weight.shape[0] % 4 == 0
        )

    def _can_use_sf_prefetch(self, num_reqs: int) -> bool:
        return (
            1 <= num_reqs <= self._SF_PREFETCH_MAX_REQS
            and self._can_use_sf_prefetch_static()
            and not self.target_model.canvas_skipped
            and not torch.cuda.is_current_stream_capturing()
        )

    def _ensure_sf_prefetch_state(self) -> None:
        if self._sf_prefetch_stream is None:
            self._sf_prefetch_stream = torch.cuda.Stream(device=self.device)
            self._sf_prefetch_start_evt = torch.cuda.Event()
            self._sf_prefetch_done_evt = torch.cuda.Event()

    def _compute_sf_prefetch(self, num_reqs: int) -> torch.Tensor:
        prefetch_rows = 2 * self.num_speculative_steps
        ch = self.target_model.canvas_hidden[:num_reqs, 1 : 1 + prefetch_rows]
        out = self.model.compute_draft_logits(ch.reshape(num_reqs * prefetch_rows, -1))
        return out.view(num_reqs, prefetch_rows, -1)

    def start_sf_draft_prefetch(self, num_reqs: int) -> None:
        """Speculatively launch the 2*K-row FP8 draft LM head on an aux stream
        after Verify `lm_head` so it overlaps with ChainRejectionSampler on SF steps."""
        if self._sf_prefetch_active_n:
            if self._sf_prefetch_done_evt is not None:
                torch.cuda.current_stream(self.device).wait_event(
                    self._sf_prefetch_done_evt
                )
            self._sf_prefetch_active_n = 0
            self._sf_prefetch_req_count = 0
            self._sf_prefetch_eager_out = None

        if not self._can_use_sf_prefetch(num_reqs):
            return

        self._ensure_sf_prefetch_state()
        assert self._sf_prefetch_stream is not None
        assert self._sf_prefetch_start_evt is not None
        assert self._sf_prefetch_done_evt is not None

        main_stream = torch.cuda.current_stream(self.device)
        self._sf_prefetch_start_evt.record(main_stream)
        self._sf_prefetch_stream.wait_event(self._sf_prefetch_start_evt)

        sizes = [n for n in self._sf_prefetch_graphs if n >= num_reqs]
        if sizes:
            graph_n = min(sizes)
            with torch.cuda.stream(self._sf_prefetch_stream):
                self._sf_prefetch_graphs[graph_n].replay()
            self._sf_prefetch_active_n = graph_n
            self._sf_prefetch_eager_out = None
        else:
            with torch.cuda.stream(self._sf_prefetch_stream):
                self._sf_prefetch_eager_out = self._compute_sf_prefetch(num_reqs)
            self._sf_prefetch_active_n = num_reqs
        self._sf_prefetch_req_count = num_reqs
        self._sf_prefetch_done_evt.record(self._sf_prefetch_stream)

    def release_graphs(self) -> None:
        self._graphs.clear()
        self._sf_prefetch_graphs.clear()
        self._sf_prefetched_propose_graphs.clear()
        self._sf_prefetch_outs.clear()
        self._sf_prefetch_eager_out = None
        self._sf_prefetch_active_n = self._sf_prefetch_req_count = 0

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
        if self._can_use_tf_overlap():
            self._ensure_draft_aux_stream()
        for n in num_reqs:
            for double_forward in draft_forward:
                self._propose(n, double_forward)  # warm up
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool):
                    self._propose(n, double_forward)
                self._graphs[n, double_forward] = graph
        if self._can_use_sf_prefetch_static():
            self._ensure_sf_prefetch_state()
            assert self._sf_prefetch_stream is not None
            # Dedicated graph pool so aux-stream prefetch never aliases
            # temporary tensors with main-stream graphs (e.g. rejection sampler).
            pf_pool = torch.cuda.graph_pool_handle()
            for n in num_reqs:
                if not (1 <= n <= self._SF_PREFETCH_MAX_REQS):
                    continue
                with torch.cuda.stream(self._sf_prefetch_stream):
                    self._compute_sf_prefetch(n)  # warm up
                self._sf_prefetch_stream.synchronize()
                pf_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    pf_graph, pool=pf_pool, stream=self._sf_prefetch_stream
                ):
                    pf_out = self._compute_sf_prefetch(n)
                self._sf_prefetch_outs[n] = pf_out
                self._sf_prefetch_graphs[n] = pf_graph

                self._propose_sf_prefetched(n, pf_out)  # warm up
                prop_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(prop_graph, pool=pool):
                    self._propose_sf_prefetched(n, pf_out)
                self._sf_prefetched_propose_graphs[n] = prop_graph

    def _propose(self, num_reqs: int, double_forward: bool) -> None:
        """Draft into `draft_tokens` from the request inputs staged in buffers."""
        target = self.target_model
        idx_mapping = self.idx_mapping[:num_reqs]
        prev = self._prev[:num_reqs]
        steps = self.num_speculative_steps
        drafts = self.draft_tokens[:num_reqs]
        use_fused = (
            _fused_prep_enabled()
            and self.device.type == "cuda"
            and target.canvas_anchor_positions.is_cuda
            and target.canvas_anchor_positions.dtype == torch.int64
            and self._num_sampled.dtype == torch.int32
            and (
                double_forward
                or (
                    target.canvas_hidden.is_contiguous()
                    and target.canvas_hidden.element_size() == 2
                    and target.canvas_hidden.shape[-1] % 4 == 0
                    and target.canvas_hidden.data_ptr() % 8 == 0
                )
            )
        )
        # Drafts before `first` are AR-seeded (see the module docstring)
        first = 1 if (double_forward and self._ar_seed) else 0
        need_inv = self._inv_scale is not None and self.draft_logits is not None
        inv_scale = None
        if use_fused and not double_forward:
            from .cutedsl_single_forward_prep import (
                cutedsl_sf_prep_draft,
            )

            ch = target.canvas_hidden
            hidden_dim = ch.shape[-1]
            anchor_pos = target.canvas_anchor_positions[:num_reqs]
            bonus_pos = anchor_pos.new_empty(num_reqs)
            hidden_flat = ch.new_empty((num_reqs * steps, hidden_dim))
            if need_inv:
                inv_scale = torch.empty(
                    (num_reqs, steps), dtype=torch.float32, device=self.device
                )
            cutedsl_sf_prep_draft(
                self._num_sampled,
                anchor_pos,
                ch,
                self._inv_scale if need_inv else None,
                bonus_pos,
                hidden_flat,
                inv_scale,
                self.temperature,
                num_reqs,
                steps,
                self._max_row,
                use_pdl=_SINGLE_FORWARD_PDL,
            )
            base_logits = self.model.compute_draft_logits(hidden_flat)
            base_logits = base_logits.view(num_reqs, steps, -1)
            bonus_pos_seq = bonus_pos
        elif use_fused and double_forward:
            from .cutedsl_single_forward_prep import (
                cutedsl_tf_prep,
            )

            anchor_pos = target.canvas_anchor_positions[:num_reqs]
            bonus_pos = anchor_pos.new_empty(num_reqs)
            bonus_pos_seq = anchor_pos.new_empty(num_reqs) if first > 0 else bonus_pos
            num_accepted = self._num_sampled.new_empty(num_reqs)
            out_steps = steps - first
            if need_inv:
                inv_scale = torch.empty(
                    (num_reqs, out_steps), dtype=torch.float32, device=self.device
                )
            draft_rows = target.draft_canvas_rows + 1
            total_draft = num_reqs * draft_rows
            stage_draft = (
                prev.dtype == torch.int64
                and target._canvas_input_ids.dtype == torch.int32
                and target._canvas_positions.dtype == torch.int64
                and target._draft_context_lens.dtype == torch.int32
                and draft_rows >= out_steps
            )
            cutedsl_tf_prep(
                self._num_sampled,
                anchor_pos,
                self._inv_scale if need_inv else None,
                bonus_pos,
                bonus_pos_seq,
                num_accepted,
                inv_scale,
                self.temperature,
                num_reqs,
                steps,
                first,
                prev_tokens=prev if stage_draft else None,
                draft_ids_out=(
                    target._canvas_input_ids[:total_draft] if stage_draft else None
                ),
                draft_pos_out=(
                    target._canvas_positions[:total_draft] if stage_draft else None
                ),
                draft_context_lens_out=(
                    target._draft_context_lens[:num_reqs] if stage_draft else None
                ),
                draft_rows=draft_rows if stage_draft else 0,
                mask_token_id=target.canvas.mask_token_id,
                use_pdl=_SINGLE_FORWARD_PDL,
            )
            rows = target.double_forward_draft(
                prev, bonus_pos, num_accepted, pre_staged=stage_draft
            )
            hidden = rows[:, 1 + first : 1 + steps]
            if self._ar_seed and self._can_use_tf_overlap():
                self._ensure_draft_aux_stream()
                aux_stream = self._draft_aux_stream
                fork_evt = self._draft_fork_evt
                join_evt = self._draft_join_evt
                assert aux_stream is not None
                assert fork_evt is not None
                assert join_evt is not None
                main_stream = torch.cuda.current_stream(self.device)
                fork_evt.record(main_stream)
                aux_stream.wait_event(fork_evt)
                with torch.cuda.stream(aux_stream):
                    base_logits = self.model.compute_draft_logits(
                        hidden.flatten(0, 1)
                    ).view(num_reqs, out_steps, -1)
                join_evt.record(aux_stream)
                prev = self._sample_root(
                    target.compute_logits(rows[:, 0]), idx_mapping, bonus_pos
                )
                drafts[:, 0] = prev
                main_stream.wait_event(join_evt)
                rows.record_stream(aux_stream)
                base_logits.record_stream(main_stream)
            else:
                if self._ar_seed:
                    prev = self._sample_root(
                        target.compute_logits(rows[:, 0]), idx_mapping, bonus_pos
                    )
                    drafts[:, 0] = prev
                base_logits = self.model.compute_draft_logits(hidden.flatten(0, 1))
                base_logits = base_logits.view(num_reqs, out_steps, -1)
        else:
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
            bonus_pos_seq = bonus_pos if first == 0 else (bonus_pos + first)
        self._sample_draft_chain(
            base_logits,
            prev,
            idx_mapping,
            bonus_pos,
            bonus_pos_seq,
            drafts,
            inv_scale,
            first,
            steps,
        )

    def _propose_sf_prefetched(self, num_reqs: int, pf_logits: torch.Tensor) -> None:
        """SF proposal consuming prefetched 2*K-row draft logits."""
        from .cutedsl_single_forward_prep import (
            cutedsl_sf_prep_prefetched_logits,
        )

        target = self.target_model
        idx_mapping = self.idx_mapping[:num_reqs]
        prev = self._prev[:num_reqs]
        steps = self.num_speculative_steps
        prefetch_rows = 2 * steps
        drafts = self.draft_tokens[:num_reqs]
        pf = pf_logits[:num_reqs]
        anchor_pos = target.canvas_anchor_positions[:num_reqs]
        bonus_pos = anchor_pos.new_empty(num_reqs)
        base_logits = pf.new_empty((num_reqs, steps, pf.shape[-1]))
        need_inv = self._inv_scale is not None and self.draft_logits is not None
        inv_scale = (
            torch.empty((num_reqs, steps), dtype=torch.float32, device=self.device)
            if need_inv
            else None
        )
        cutedsl_sf_prep_prefetched_logits(
            self._num_sampled,
            anchor_pos,
            pf,
            self._inv_scale if need_inv else None,
            bonus_pos,
            base_logits,
            inv_scale,
            self.temperature,
            num_reqs,
            steps,
            prefetch_rows,
            use_pdl=_SINGLE_FORWARD_PDL,
        )
        self._sample_draft_chain(
            base_logits,
            prev,
            idx_mapping,
            bonus_pos,
            bonus_pos,
            drafts,
            inv_scale,
            0,
            steps,
        )

    def _sample_draft_chain(
        self,
        base_logits: torch.Tensor,
        prev: torch.Tensor,
        idx_mapping: torch.Tensor,
        bonus_pos: torch.Tensor,
        bonus_pos_seq: torch.Tensor,
        drafts: torch.Tensor,
        inv_scale: torch.Tensor | None,
        first: int,
        steps: int,
    ) -> None:
        if self.draft_logits is not None and self._sample_sequential is not None:
            # The fused chain applies the same calibration to the logits it
            # samples and caches; skipping it here would silently undo it
            # Column views: the chain's step 0 is draft `first`
            self._sample_sequential(
                base_logits,
                prev,
                idx_mapping,
                bonus_pos_seq,
                self.temperature,
                self.seeds,
                self.draft_logits.values[:, first:],
                self.draft_logits.row_mapping,
                drafts[:, first:],
                inv_scale,
            )
            return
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
        prompt_embeds_overlay: PromptEmbedsOverlay | None = None,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        drafts = self.draft_tokens[:num_reqs]
        target = self.target_model
        double_forward = target.double_forward or target.canvas_skipped
        target.canvas_skipped = False
        active_n = self._sf_prefetch_active_n
        active_reqs = self._sf_prefetch_req_count
        eager_pf_out = self._sf_prefetch_eager_out
        self._sf_prefetch_active_n = 0
        self._sf_prefetch_req_count = 0
        self._sf_prefetch_eager_out = None
        if dummy_run or is_profile:
            if active_n and self._sf_prefetch_done_evt is not None:
                torch.cuda.current_stream(self.device).wait_event(
                    self._sf_prefetch_done_evt
                )
            return drafts
        idx_mapping = input_batch.idx_mapping[:num_reqs]
        if (
            _fused_prep_enabled()
            and self.device.type == "cuda"
            and temperature.shape[0] == self.max_num_reqs
            and seeds.shape[0] == self.max_num_reqs
            and temperature.dtype == torch.float32
            and seeds.dtype == torch.int64
            and idx_mapping.dtype == torch.int64
            and num_sampled.dtype == torch.int32
            and last_sampled.dtype == torch.int64
            and temperature.is_contiguous()
            and seeds.is_contiguous()
            and idx_mapping.is_contiguous()
            and num_sampled.is_contiguous()
            and last_sampled.is_contiguous()
        ):
            from .cutedsl_single_forward_prep import (
                cutedsl_stage_propose_inputs,
            )

            cutedsl_stage_propose_inputs(
                temperature,
                seeds,
                idx_mapping,
                num_sampled,
                last_sampled.reshape(-1),
                self.temperature,
                self.seeds,
                self.idx_mapping,
                self._num_sampled,
                self._prev,
                num_reqs,
                self.max_num_reqs,
                use_pdl=_SINGLE_FORWARD_PDL,
            )
        else:
            self._copy_request_inputs(num_reqs, idx_mapping, temperature, seeds)
            self._num_sampled[:num_reqs] = num_sampled[:num_reqs]
            self._prev[:num_reqs] = last_sampled[idx_mapping].view(num_reqs)
        if active_n and self._sf_prefetch_done_evt is not None:
            main_stream = torch.cuda.current_stream(self.device)
            main_stream.wait_event(self._sf_prefetch_done_evt)
            if eager_pf_out is not None:
                eager_pf_out.record_stream(main_stream)
        if active_n and active_reqs == num_reqs and not double_forward:
            if active_n in self._sf_prefetched_propose_graphs:
                self._sf_prefetched_propose_graphs[active_n].replay()
                return drafts
            if eager_pf_out is not None:
                self._propose_sf_prefetched(num_reqs, eager_pf_out)
                return drafts
        sizes = [n for n, tf in self._graphs if n >= num_reqs and tf == double_forward]
        if sizes:
            self._graphs[min(sizes), double_forward].replay()
        else:
            self._propose(num_reqs, double_forward)
        return drafts
