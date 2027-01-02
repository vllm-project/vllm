# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import torch

from vllm.config import CUDAGraphMode, VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.models.qwen3_xpress import DraftSampling
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import cache_candidate_logits
from vllm.v1.worker.gpu.spec_decode.dspark.utils import load_dspark_model

logger = init_logger(__name__)


class XPressSpeculator(DFlashSpeculator):
    _speculator_name = "XPress"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        hf = self.draft_model_config.hf_config

        # Same convention as DFlash and DSpark; the parent already rejects the
        # nested dflash_config form, this covers the top-level key XPress
        # checkpoints carry. XPress is trained in the fill-in layout -- slot 0
        # carries the verified anchor and only slots 1..N are predicted -- and
        # the refiner's kernels bake that layout into their write masks and
        # readout row count, so shift is rejected rather than run as fill-in.
        if getattr(hf, "sample_from_anchor", False):
            raise ValueError(
                "sample_from_anchor=True is not supported for XPress: the refiner "
                "is trained and served in the fill-in layout (anchor at slot 0, "
                "slots 1..N predicted)."
            )
        self.sample_from_anchor = False
        self.num_query_per_req = 1 + self.num_speculative_steps

        if self.draft_watermarker is not None:
            raise ValueError(
                "XPress does not support watermarking probabilistic drafts. Use "
                "draft_sample_method='greedy'."
            )

        self.num_jacobi_passes = int(getattr(hf, "xpress_num_passes", 6))
        logger.info(
            "XPress: %d Jacobi passes, top-C=%s",
            self.num_jacobi_passes,
            getattr(hf, "xpress_topc", 512) or "off",
        )
        # Query offset 0 of each request is the anchor. Its refined output is
        # discarded; its latent reaches the draft slots through mixer column 0.
        self._anchor_idx = (
            torch.arange(self.max_num_reqs, dtype=torch.int64, device=device)
            * self.num_query_per_req
        )

        self.topc = min(int(getattr(hf, "xpress_topc", 512)), self.vocab_size)
        # The candidates each draft logits cache row holds.
        self._cached_candidate_ids: torch.Tensor | None = None
        if self.use_draft_logits and self.topc:
            self._cached_candidate_ids = torch.zeros(
                self.max_num_reqs,
                self.num_speculative_steps,
                self.topc,
                dtype=torch.int64,
                device=device,
            )

    def draft_logits_spec(self, vllm_config: VllmConfig) -> tuple[torch.dtype, float]:
        # -inf because only the top-C candidates are written.
        return vllm_config.model_config.head_dtype, -float("inf") if self.topc else 0.0

    def load_draft_model(
        self,
        target_model: torch.nn.Module,
        target_attn_layer_names: set[str],
    ) -> torch.nn.Module:
        # The DSpark loader body is architecture-agnostic (embed/lm_head sharing,
        # non-causal attention config, KV setup), so it is reused as-is.
        return load_dspark_model(target_model, self.vllm_config)

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        # Backbone forward over all query blocks, then K Jacobi passes over each
        # request's block. Both stages are fixed-shape and loop-free per pass, so the
        # whole draft step is CUDA-graph capturable -- K passes cost K matmuls, not K
        # kernel launches.
        head_hidden = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        self._jacobi_refine(num_reqs, head_hidden)

    def _jacobi_refine(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        B = self.num_query_per_req  # 1 anchor + N draft slots
        n_rows = num_reqs * B
        h_full = head_hidden[:n_rows].view(num_reqs, B, -1)
        base_full = self.model.compute_draft_logits(h_full)
        anchor_ids = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
        # The anchor's own predecessor lives in the KV cache, not in any id buffer the
        # speculator can reach, so the anchor id stands in for it (see __init__).
        tok_am1 = anchor_ids
        num_sample = num_reqs * self.num_speculative_steps
        idx_mapping = self.sample_idx_mapping[:num_sample]
        draft_step = self.sample_col[:num_sample]
        sampling = None
        if self.draft_logits is not None:
            sampling = DraftSampling(
                # Keyed by the position before the sampled token, as in DFlash.
                pos=self.sample_pos[:num_sample] - 1,
                idx_mapping=idx_mapping,
                draft_step=draft_step,
                temperature=self.temperature,
                seeds=self.seeds,
                use_fp64=self.use_fp64_gumbel,
                logits_cache=self.draft_logits.values,
                logits_cache_row_mapping=self.draft_logits.row_mapping,
            )
        head = self.model.model.xpress_head
        draft, logits, candidate_ids = head.jacobi_refine(
            base_full,
            h_full,
            anchor_ids,
            tok_am1,
            self.num_jacobi_passes,
            return_logits=self.acceptance_estimator is not None
            or self._cached_candidate_ids is not None,
            sampling=sampling,
        )
        self.draft_tokens[:num_reqs, : self.num_speculative_steps] = draft
        if self._cached_candidate_ids is not None:
            assert self.draft_logits is not None
            cache_candidate_logits(
                self.draft_logits,
                self._cached_candidate_ids,
                candidate_ids,
                logits,
                idx_mapping,
                num_reqs,
            )
        if logits is not None:
            # Rows are ordered (req, draft slot), like the sampling rows.
            self._maybe_predict_acceptance(logits, idx_mapping, draft_step)
