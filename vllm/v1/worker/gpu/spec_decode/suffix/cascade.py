# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cascaded GPU Suffix -> Neural Draft Model speculator for Model Runner V2.

Runs the zero-host-sync Triton `SuffixSpeculator` (~30 us) ahead of any
`DraftModelSpeculator` (such as DFlash, DFlash2, EAGLE3, or MTP) and merges
proposals per request on GPU:

* Requests with a strong suffix match (`match_len >= min_match` and
  `num_valid >= min_valid`, e.g. code edits, file rewrites, boilerplate) emit
  up to `W = num_speculative_tokens` suffix tokens (including wider windows
  such as `W = 32/64` exceeding a DFlash-2 checkpoint's `block_size - 1 = 15`).
* Requests without a strong suffix match keep the neural drafter's proposals
  (`0..K_neural`) unchanged, with zero confidence on trailing slots `K_neural..W`
  so adaptive verification trims them without wasted target compute.
* When probabilistic `draft_logits` caching is active (`temperature > 0`),
  suffix-selected positions receive an exact one-hot draft distribution
  (`0.0` at the suffix token, `-inf` elsewhere) so rejection sampling remains
  mathematically lossless.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.draft_logits import (
    DraftLogitsCache,
    draft_logits_row,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.suffix.speculator import SuffixSpeculator

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import NewRequestData
    from vllm.v1.worker.gpu.dp_utils import DPSyncState
    from vllm.v1.worker.gpu.pcp_manager import PCPManager
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.states import RequestState
    from vllm.v1.worker.utils import AttentionGroup


@triton.jit
def _suffix_cascade_merge_kernel(
    suffix_drafts_ptr,  # *int64  [B, W]
    suffix_stride,
    suffix_num_drafted_ptr,  # *int32  [max_num_reqs]
    suffix_match_len_ptr,  # *int32  [B]
    neural_drafts_ptr,  # *int64  [B, K_NEURAL] (or int32)
    neural_stride,
    neural_num_drafted_ptr,  # *int32  [max_num_reqs] (optional)
    last_sampled_ptr,  # *int64  [max_num_reqs]
    idx_mapping_ptr,  # *int32  [B]
    num_sampled_ptr,  # *int32  [B]
    out_drafts_ptr,  # *int64  [B, W]
    out_stride,
    out_num_drafted_ptr,  # *int32  [max_num_reqs]
    used_suffix_ptr,  # *int8   [B]
    suffix_conf_ptr,  # *fp32   [B, W] (optional)
    neural_conf_ptr,  # *fp32   [B, K_NEURAL] (optional)
    out_conf_ptr,  # *fp32   [B, W] (optional)
    suffix_last_bucket_ptr,  # *int32  [max_num_reqs] (optional)
    neural_valid_ptr,  # *bool   [max_num_reqs, K_NEURAL] (optional)
    neural_valid_stride,
    eff_k_neural,
    min_match: tl.constexpr,
    min_valid: tl.constexpr,
    W: tl.constexpr,
    K_NEURAL: tl.constexpr,
    W_PO2: tl.constexpr,
    ADAPTIVE: tl.constexpr,
    HAS_NEURAL_VALID: tl.constexpr,
    HAS_NEURAL_NUM_DRAFTED: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    req = tl.load(idx_mapping_ptr + b).to(tl.int64)
    num_sampled = tl.load(num_sampled_ptr + b)
    last_tok = tl.load(last_sampled_ptr + req).to(tl.int64)
    n_valid = tl.load(suffix_num_drafted_ptr + req)
    m_len = tl.load(suffix_match_len_ptr + b)

    use_suffix = (m_len >= min_match) & (n_valid >= min_valid) & (num_sampled > 0)
    tl.store(used_suffix_ptr + b, use_suffix.to(tl.int8))

    if HAS_NEURAL_NUM_DRAFTED:
        n_neural = tl.minimum(tl.load(neural_num_drafted_ptr + req), eff_k_neural)
    else:
        n_neural = eff_k_neural
    n_drafted = tl.where(use_suffix, n_valid, tl.where(num_sampled > 0, n_neural, 0))
    tl.store(out_num_drafted_ptr + req, n_drafted.to(tl.int32))

    j = tl.arange(0, W_PO2).to(tl.int64)
    w_mask = j < W
    s_mask = w_mask & (j < n_valid)
    n_mask = w_mask & (j < eff_k_neural)

    s_tok = tl.load(suffix_drafts_ptr + b * suffix_stride + j, mask=s_mask, other=0).to(
        tl.int64
    )
    n_tok = tl.load(neural_drafts_ptr + b * neural_stride + j, mask=n_mask, other=0).to(
        tl.int64
    )

    s_out = tl.where(j < n_valid, s_tok, last_tok)
    n_out = tl.where(j < eff_k_neural, n_tok, last_tok)
    out = tl.where(use_suffix, s_out, n_out)
    tl.store(out_drafts_ptr + b * out_stride + j, out, mask=w_mask)

    if ADAPTIVE:
        s_conf = tl.load(
            suffix_conf_ptr + b * suffix_stride + j, mask=s_mask, other=0.0
        )
        n_conf = tl.load(
            neural_conf_ptr + b * neural_stride + j, mask=n_mask, other=0.0
        )
        conf = tl.where(
            use_suffix,
            tl.where(j < n_valid, s_conf, 0.0),
            tl.where(j < eff_k_neural, n_conf, 0.0),
        )
        tl.store(out_conf_ptr + b * out_stride + j, conf, mask=w_mask)
        # Keep each speculator's online acceptance stats uncontaminated by
        # verdicts on drafts proposed by the other speculator.
        if not use_suffix:
            tl.store(suffix_last_bucket_ptr + req, -1)
        elif HAS_NEURAL_VALID:
            nv_mask = j < K_NEURAL
            tl.store(
                neural_valid_ptr + req * neural_valid_stride + j,
                False,
                mask=nv_mask,
            )


@triton.jit
def _suffix_cascade_sparse_logits_kernel(
    draft_logits_ptr,  # *fp32/bf16 [num_rows, W, V]
    logits_stride_0,
    logits_stride_1,
    vocab_size,
    row_mapping_ptr,  # *int32 [max_num_reqs] or None
    idx_mapping_ptr,  # *int32 [B]
    used_suffix_ptr,  # *int8  [B]
    out_drafts_ptr,  # *int64 [B, W]
    out_stride,
    prev_suffix_tok_ptr,  # *int64 [num_rows, W]  (-1 if none written)
    cached_cand_ptr,  # *int64 [num_rows, K_NEURAL, TOP_K] (optional)
    eff_k_neural,
    HAS_SPARSE_CAND: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    W: tl.constexpr,
    K_NEURAL: tl.constexpr,
):
    """Maintain exact one-hot draft logits (`0.0` at suffix token, `-inf`
    elsewhere) for suffix-selected slots and trailing filler slots
    `eff_k_neural..W` when the neural speculator writes sparse top-k candidate
    logits (DFlash2).
    """
    flat = tl.program_id(0).to(tl.int64)
    b = flat // W
    step = flat % W
    req = tl.load(idx_mapping_ptr + b).to(tl.int64)
    row = draft_logits_row(req, row_mapping_ptr)
    if row < 0:
        return

    slot_base = draft_logits_ptr + row * logits_stride_0 + step * logits_stride_1
    prev_ptr = prev_suffix_tok_ptr + row * W + step
    prev_tok = tl.load(prev_ptr)
    use_suffix = tl.load(used_suffix_ptr + b) != 0
    is_trailing = step >= eff_k_neural

    # Clear any stale one-hot token from an earlier suffix step unless the
    # neural drafter owns this slot and already overwrote it. For sparse
    # neural writers, the previous suffix token may sit outside the new top-k
    # candidate set, so always clear it first before re-applying if needed.
    if (prev_tok >= 0) & (prev_tok < vocab_size):
        # Only clear when we are about to overwrite with suffix/trailing OR
        # when neural didn't just write that exact token; for sparse DFlash2,
        # if neural owns this step, we clear prev_tok only if prev_tok is not
        # among cached_cand.
        clear_prev = use_suffix | is_trailing
        if (not clear_prev) and HAS_SPARSE_CAND:
            k_offs = tl.arange(0, BLOCK_K)
            k_mask = k_offs < TOP_K
            cands = tl.load(
                cached_cand_ptr + (row * K_NEURAL + step) * TOP_K + k_offs,
                mask=k_mask,
                other=-1,
            )
            in_cands = tl.sum((cands == prev_tok).to(tl.int32), axis=0) > 0
            clear_prev = not in_cands
        if clear_prev:
            tl.store(slot_base + prev_tok, -float("inf"))

    if use_suffix | is_trailing:
        if HAS_SPARSE_CAND and (step < K_NEURAL):
            k_offs = tl.arange(0, BLOCK_K)
            k_mask = k_offs < TOP_K
            cands = tl.load(
                cached_cand_ptr + (row * K_NEURAL + step) * TOP_K + k_offs,
                mask=k_mask,
                other=0,
            )
            valid_cands = k_mask & (cands >= 0) & (cands < vocab_size)
            tl.store(slot_base + cands, -float("inf"), mask=valid_cands)
        tok = tl.load(out_drafts_ptr + b * out_stride + step)
        if (tok >= 0) & (tok < vocab_size):
            tl.store(slot_base + tok, 0.0)
            tl.store(prev_ptr, tok)
        else:
            tl.store(prev_ptr, -1)
    else:
        tl.store(prev_ptr, -1)


@triton.jit
def _suffix_cascade_dense_logits_kernel(
    draft_logits_ptr,  # *fp32/bf16 [num_rows, W, V]
    logits_stride_0,
    logits_stride_1,
    vocab_size,
    row_mapping_ptr,  # *int32 [max_num_reqs] or None
    idx_mapping_ptr,  # *int32 [B]
    used_suffix_ptr,  # *int8  [B]
    out_drafts_ptr,  # *int64 [B, W]
    out_stride,
    prev_suffix_tok_ptr,  # *int64 [num_rows, W]: -2 dirty, -1 -inf, >=0 one-hot
    eff_k_neural,
    W: tl.constexpr,
    K_NEURAL: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Maintain exact one-hot draft logits (`0.0` at suffix/filler token,
    `-inf` elsewhere) when the neural drafter writes full-vocab dense logits.

    Dense drafters write all `K_NEURAL` leading columns for every batch row on
    every step, so slots `step < K_NEURAL` that need one-hot logits (suffix
    rows or dynamically trimmed `eff_k_neural <= step < K_NEURAL`) always sweep
    the full vocab to clear the freshly written dense logits.

    Trailing slots `step >= K_NEURAL` are never written by the neural drafter,
    so `prev_suffix_tok_ptr` tracks their physical state (`-2` non-`-inf`
    initial fill, `-1` uniform `-inf`, `>= 0` one-hot at `prev_tok`) and
    performs O(1) scalar updates (0-2 writes) after the first clear.
    """
    flat = tl.program_id(0).to(tl.int64)
    b = flat // W
    step = flat % W
    use_suffix = tl.load(used_suffix_ptr + b) != 0
    if (not use_suffix) and (step < eff_k_neural):
        return

    req = tl.load(idx_mapping_ptr + b).to(tl.int64)
    row = draft_logits_row(req, row_mapping_ptr)
    if row < 0:
        return

    slot_base = draft_logits_ptr + row * logits_stride_0 + step * logits_stride_1
    tok = tl.load(out_drafts_ptr + b * out_stride + step)
    valid_tok = (tok >= 0) & (tok < vocab_size)
    next_state = tl.where(valid_tok, tok, -1)

    if step >= K_NEURAL:
        prev_ptr = prev_suffix_tok_ptr + row * W + step
        prev_tok = tl.load(prev_ptr)
        if prev_tok >= -1:
            if valid_tok & (prev_tok == tok):
                return
            if (prev_tok >= 0) & (prev_tok < vocab_size):
                tl.store(slot_base + prev_tok, -float("inf"))
            if valid_tok:
                tl.store(slot_base + tok, 0.0)
            tl.store(prev_ptr, next_state)
            return

    for start in range(0, vocab_size, BLOCK_V):
        offs = start + tl.arange(0, BLOCK_V)
        mask = offs < vocab_size
        vals = tl.where(offs == tok, 0.0, -float("inf"))
        tl.store(slot_base + offs, vals, mask=mask)
    if step >= K_NEURAL:
        tl.store(prev_suffix_tok_ptr + row * W + step, next_state)


class SuffixCascadeSpeculator(DraftModelSpeculator):
    """Wraps a `DraftModelSpeculator` with a zero-VRAM GPU `SuffixSpeculator`.

    Subclasses `DraftModelSpeculator` without calling `super().__init__` so
    `isinstance(speculator, DraftModelSpeculator)` checks in `GPUModelRunner`
    pass transparently while every model/KV/CUDA-graph method delegates to the
    wrapped `neural` speculator.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        req_states: RequestState,
        neural: DraftModelSpeculator,
        suffix: SuffixSpeculator,
    ):
        spec = vllm_config.speculative_config
        assert spec is not None
        self.vllm_config = vllm_config
        self.speculative_config = spec
        self.device = device
        self.req_states = req_states
        self.neural = neural
        self.suffix = suffix

        self.num_speculative_steps: int = spec.num_speculative_tokens
        self.neural_steps: int = neural.num_speculative_steps
        assert 1 <= self.neural_steps <= self.num_speculative_steps
        self.max_num_reqs: int = vllm_config.scheduler_config.max_num_seqs
        self.min_match: int = spec.suffix_cascade_min_match
        self.min_valid: int = spec.suffix_cascade_min_valid

        self.supports_mm_inputs = neural.supports_mm_inputs
        self.num_query_per_req = neural.num_query_per_req
        self.enable_adaptive_verification = bool(
            getattr(neural, "enable_adaptive_verification", False)
            and suffix.enable_adaptive_verification
        )

        # Output buffers at full target verification width W.
        self.draft_tokens = torch.zeros(
            (self.max_num_reqs, self.num_speculative_steps),
            dtype=torch.int64,
            device=device,
        )
        self.used_suffix = torch.zeros(
            self.max_num_reqs, dtype=torch.int8, device=device
        )
        self.num_drafted_per_req = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=device
        )
        self.draft_token_confidence_probs = torch.zeros(
            (self.max_num_reqs, self.num_speculative_steps),
            dtype=torch.float32,
            device=device,
        )

        # Attach draft_logits if already allocated (e.g. test stubs); real
        # DraftModelSpeculators allocate it inside load_model().
        self.draft_logits: DraftLogitsCache | None = None
        self._prev_suffix_tok: torch.Tensor | None = None
        self._attach_draft_logits()

    def _attach_draft_logits(self) -> None:
        self.draft_logits = self.neural.draft_logits
        if self.draft_logits is None:
            self._prev_suffix_tok = None
            return
        dtype, fill = self.neural.draft_logits_spec(self.neural.vllm_config)
        if self.draft_logits.values.shape[1] < self.num_speculative_steps:
            sharded = self.draft_logits.row_mapping is not None
            wide_cache = DraftLogitsCache(
                self.max_num_reqs,
                self.num_speculative_steps,
                self.neural.vocab_size,
                dtype=dtype,
                fill=fill,
                device=self.device,
                sharded=sharded,
            )
            self.neural.draft_logits = wide_cache
            self.draft_logits = wide_cache
        num_rows = self.draft_logits.values.shape[0]
        # -1 means the slot is already uniform -inf (sparse caches); -2 means
        # the slot holds non--inf values (dense 0.0-filled caches) and needs
        # one O(V) clear before taking the O(1) one-hot update path.
        init_state = -1 if fill == -float("inf") else -2
        self._prev_suffix_tok = torch.full(
            (num_rows, self.num_speculative_steps),
            init_state,
            dtype=torch.int64,
            device=self.device,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self.neural, name)

    @property
    def pcp_manager(self) -> PCPManager | None:
        return self.neural.pcp_manager

    @pcp_manager.setter
    def pcp_manager(self, value: PCPManager | None) -> None:
        self.neural.pcp_manager = value

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        self.suffix.add_request(req_index, new_req_data)
        self.neural.add_request(req_index, new_req_data)

    def on_requests_finished(self, finished_req_ids: Iterable[str]) -> None:
        finished = list(finished_req_ids)
        self.suffix.on_requests_finished(finished)
        self.neural.on_requests_finished(finished)

    def reset_state(self) -> None:
        self.suffix.reset_state()
        self.neural.reset_state()
        self.num_drafted_per_req.zero_()
        # Note: _prev_suffix_tok mirrors the physical state of
        # draft_logits.values, which reset_state() does not clear.

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        self.neural.init_cudagraph_manager(cudagraph_mode)

    def capture(self) -> None:
        self.neural.capture()

    def release_graphs(self) -> None:
        self.neural.release_graphs()
        self.suffix.release_graphs()

    def load_model(self, target_model: torch.nn.Module) -> None:
        # Allocate the wide W-column DraftLogitsCache once without toggling
        # neural.use_draft_logits (which drafters like DSpark/MTP read during
        # load_draft_model / load_model).
        want_wide_logits = (
            getattr(self.neural, "use_draft_logits", False)
            and self.num_speculative_steps > self.neural_steps
            and hasattr(self.neural, "_init_draft_logits")
        )
        if want_wide_logits:
            orig_init = self.neural._init_draft_logits

            def _init_wide_draft_logits(tm: torch.nn.Module) -> None:
                self.neural.num_speculative_steps = self.num_speculative_steps
                try:
                    orig_init(tm)
                finally:
                    self.neural.num_speculative_steps = self.neural_steps

            # type: ignore[method-assign]
            self.neural._init_draft_logits = _init_wide_draft_logits
        try:
            self.neural.load_model(target_model)
        finally:
            if want_wide_logits:
                self.neural.__dict__.pop("_init_draft_logits", None)
        self.supports_mm_inputs = self.neural.supports_mm_inputs
        self._attach_draft_logits()

    def load_draft_model(
        self, target_model: torch.nn.Module, target_attn_layer_names: set[str]
    ) -> torch.nn.Module:
        return self.neural.load_draft_model(target_model, target_attn_layer_names)

    def free_unused_weights(self, target_model: torch.nn.Module) -> None:
        self.neural.free_unused_weights(target_model)

    def set_eplb_state(self, eplb_state: Any) -> None:
        self.neural.set_eplb_state(eplb_state)

    def supports_batch_sharded_draft_logits(self) -> bool:
        return self.neural.supports_batch_sharded_draft_logits()

    def set_attn(
        self,
        model_state: Any,
        kv_cache_config: Any,
        block_tables: Any,
        target_input_buffers: Any,
        target_attn_groups: list[list[AttentionGroup]],
        kernel_block_sizes: list[int],
    ) -> None:
        self.neural.set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
            kernel_block_sizes,
        )

    def update_max_model_len(self, max_model_len: int) -> None:
        self.neural.update_max_model_len(max_model_len)
        self.suffix.max_model_len = max_model_len

    def prepare_propose(
        self,
        input_batch: InputBatch,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        sampler: Sampler,
    ) -> None:
        self.neural.prepare_propose(input_batch, num_sampled, num_rejected, sampler)

    def prepare_watermarking(
        self,
        watermarker: Any,
        idx_mapping: torch.Tensor,
    ) -> None:
        self.neural.prepare_watermarking(watermarker, idx_mapping)

    def shutdown(self) -> None:
        self.neural.shutdown()

    def _sync_draft_logits(
        self,
        num_reqs: int,
        idx_mapping: torch.Tensor,
        drafts: torch.Tensor,
        eff_k_neural: int,
    ) -> None:
        assert self.draft_logits is not None
        assert self._prev_suffix_tok is not None
        vals = self.draft_logits.values
        cand_sampler = getattr(self.neural, "candidate_sampler", None)
        if cand_sampler is not None and hasattr(cand_sampler, "cached_candidate_ids"):
            top_k = int(cand_sampler.top_k)
            grid = (num_reqs * self.num_speculative_steps,)
            _suffix_cascade_sparse_logits_kernel[grid](
                vals,
                vals.stride(0),
                vals.stride(1),
                vals.shape[2],
                self.draft_logits.row_mapping,
                idx_mapping,
                self.used_suffix,
                drafts,
                drafts.stride(0),
                self._prev_suffix_tok,
                cand_sampler.cached_candidate_ids,
                eff_k_neural,
                HAS_SPARSE_CAND=True,
                TOP_K=top_k,
                BLOCK_K=max(1, triton.next_power_of_2(top_k)),
                W=self.num_speculative_steps,
                K_NEURAL=self.neural_steps,
                num_warps=1,
            )
        else:
            vocab_size = vals.shape[2]
            grid = (num_reqs * self.num_speculative_steps,)
            _suffix_cascade_dense_logits_kernel[grid](
                vals,
                vals.stride(0),
                vals.stride(1),
                vocab_size,
                self.draft_logits.row_mapping,
                idx_mapping,
                self.used_suffix,
                drafts,
                drafts.stride(0),
                self._prev_suffix_tok,
                eff_k_neural,
                W=self.num_speculative_steps,
                K_NEURAL=self.neural_steps,
                BLOCK_V=1024,
                num_warps=4,
            )

    @torch.inference_mode()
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
        dp_sync_state: DPSyncState | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        if dummy_run:
            self.neural.propose(
                input_batch=input_batch,
                attn_metadata=attn_metadata,
                slot_mappings=slot_mappings,
                last_hidden_states=last_hidden_states,
                aux_hidden_states=aux_hidden_states,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                last_sampled=last_sampled,
                next_prefill_tokens=next_prefill_tokens,
                temperature=temperature,
                seeds=seeds,
                dp_sync_state=dp_sync_state,
                dummy_run=True,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                mm_inputs=mm_inputs,
                is_profile=is_profile,
                num_speculative_tokens=num_speculative_tokens,
            )
            return self.draft_tokens[:num_reqs]

        if num_speculative_tokens == 0:
            # Dynamic batch-size cutoff disabled drafting for this step: keep
            # the neural drafter's context KV in sync and skip suffix lookup.
            self.neural.propose(
                input_batch=input_batch,
                attn_metadata=attn_metadata,
                slot_mappings=slot_mappings,
                last_hidden_states=last_hidden_states,
                aux_hidden_states=aux_hidden_states,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                last_sampled=last_sampled,
                next_prefill_tokens=next_prefill_tokens,
                temperature=temperature,
                seeds=seeds,
                dp_sync_state=dp_sync_state,
                dummy_run=False,
                skip_attn_for_dummy_run=False,
                mm_inputs=mm_inputs,
                is_profile=is_profile,
                num_speculative_tokens=0,
            )
            self.num_drafted_per_req[input_batch.idx_mapping] = 0
            return self.draft_tokens[:num_reqs]

        neural_tokens = (
            min(num_speculative_tokens, self.neural_steps)
            if num_speculative_tokens is not None
            else self.neural_steps
        )
        neural_drafts = self.neural.propose(
            input_batch=input_batch,
            attn_metadata=attn_metadata,
            slot_mappings=slot_mappings,
            last_hidden_states=last_hidden_states,
            aux_hidden_states=aux_hidden_states,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            last_sampled=last_sampled,
            next_prefill_tokens=next_prefill_tokens,
            temperature=temperature,
            seeds=seeds,
            dp_sync_state=dp_sync_state,
            dummy_run=False,
            skip_attn_for_dummy_run=False,
            mm_inputs=mm_inputs,
            is_profile=is_profile,
            num_speculative_tokens=neural_tokens,
        )
        suffix_drafts = self.suffix.propose(
            input_batch=input_batch,
            attn_metadata=attn_metadata,
            slot_mappings=slot_mappings,
            last_hidden_states=last_hidden_states,
            aux_hidden_states=aux_hidden_states,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            last_sampled=last_sampled,
            next_prefill_tokens=next_prefill_tokens,
            temperature=temperature,
            seeds=seeds,
            dp_sync_state=dp_sync_state,
            dummy_run=False,
            skip_attn_for_dummy_run=False,
            mm_inputs=mm_inputs,
            is_profile=is_profile,
            num_speculative_tokens=num_speculative_tokens,
        )

        neural_conf = getattr(self.neural, "draft_token_confidence_probs", None)
        adaptive = self.enable_adaptive_verification and neural_conf is not None
        est = getattr(self.neural, "acceptance_estimator", None)
        neural_valid = (
            getattr(est, "valid", None) if (adaptive and est is not None) else None
        )
        has_neural_valid = neural_valid is not None
        neural_num_drafted = self.neural.num_drafted_per_req
        has_neural_num_drafted = neural_num_drafted is not None
        eff_k_neural = min(neural_tokens, int(neural_drafts.shape[1]))
        out = self.draft_tokens[:num_reqs]
        w_po2 = max(1, triton.next_power_of_2(self.num_speculative_steps))
        _suffix_cascade_merge_kernel[(num_reqs,)](
            suffix_drafts,
            suffix_drafts.stride(0),
            self.suffix.num_drafted_per_req,
            self.suffix.match_len,
            neural_drafts,
            neural_drafts.stride(0),
            (
                neural_num_drafted
                if has_neural_num_drafted
                else self.num_drafted_per_req
            ),
            last_sampled.view(-1),
            input_batch.idx_mapping,
            num_sampled,
            out,
            out.stride(0),
            self.num_drafted_per_req,
            self.used_suffix,
            self.suffix.draft_token_confidence_probs if adaptive else out,
            neural_conf if adaptive else out,
            self.draft_token_confidence_probs if adaptive else out,
            self.suffix.last_bucket if adaptive else self.used_suffix,
            neural_valid if has_neural_valid else self.used_suffix,
            neural_valid.stride(0) if has_neural_valid else 0,
            eff_k_neural,
            min_match=self.min_match,
            min_valid=self.min_valid,
            W=self.num_speculative_steps,
            K_NEURAL=self.neural_steps,
            W_PO2=w_po2,
            ADAPTIVE=adaptive,
            HAS_NEURAL_VALID=has_neural_valid,
            HAS_NEURAL_NUM_DRAFTED=has_neural_num_drafted,
            num_warps=2,
        )

        if self.draft_logits is not None:
            self._sync_draft_logits(
                num_reqs, input_batch.idx_mapping, out, eff_k_neural
            )

        return out
