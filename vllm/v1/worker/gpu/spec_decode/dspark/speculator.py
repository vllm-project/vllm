# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark speculator: semi-autoregressive parallel drafting.

DSpark drafts a block of `num_speculative_tokens` tokens in one parallel pass
(reusing the DFlash machinery: context-KV precompute + a query-block forward),
then injects intra-block dependency with a lightweight sequential Markov head.

Differences from DFlash:
  * Anchor-as-first-prediction: each request emits exactly `N =
    num_speculative_tokens` query tokens (anchor + N-1 noise), NOT `1 + N`.
    Every query position is a prediction (the anchor predicts the first draft
    token), so we sample at all N positions and `sample_pos = query_pos + 1`
    (standard next-token), whereas DFlash's masks sit AT the predicted position.
    This is the `sample_from_anchor` path in the shared prepare-inputs kernel.
    Speculators-format checkpoints instead use the DFlash `1 + N` fill-in
    layout (anchor is the bonus token).
  * Sequential Markov sampling: instead of DFlash's single parallel sample, we
    sample left-to-right, adding a prefix-dependent Markov bias derived from the
    previously sampled token at each step.

CUDA graphs (FULL, mirroring DFlash) cover the whole draft step: the parallel
backbone forward AND the sequential Markov sampling.

Under batch-sharded sampling, draft steps also shard the sequential sampling
across TP ranks: each rank runs the Markov loop only for the requests it owns
(the same owners as verification), see `_sample_sequential_sharded`.
"""

from collections.abc import Callable
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.device_communicators.base_device_communicator import (
    DeviceCommunicatorBase,
)
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.sample.batch_shard import (
    all_to_all_vocab_shards,
    batch_sharded_sampling_enabled,
)
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.spec_decode.acceptance_estimator import (
    OnlineAcceptanceEstimator,
)
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dspark.tree_builder import (
    build_compact_markov_tree,
    markov_tree_pool_and_cells,
)
from vllm.v1.worker.gpu.spec_decode.dspark.utils import load_dspark_model
from vllm.v1.worker.gpu.spec_decode.tree_core import TreeSpecConfig
from vllm.v1.worker.gpu.spec_decode.verification_plan import ProposalMode

logger = init_logger(__name__)


def _cumulative_product_last_dim(src: torch.Tensor, out: torch.Tensor) -> None:
    """Write `cumprod(src, dim=1)` into `out` using elementwise ops.

    Avoids `torch.cumprod` during graph capture while remaining identical
    for the small chain depths (typically `k_chain <= 8`) used here.
    """
    if src.shape != out.shape:
        raise ValueError(
            f"_cumulative_product_last_dim shape mismatch: src={tuple(src.shape)} "
            f"!= out={tuple(out.shape)}"
        )
    k = src.shape[1]
    if k <= 0:
        return
    out[:, 0].copy_(src[:, 0])
    for i in range(1, k):
        torch.mul(out[:, i - 1], src[:, i], out=out[:, i])


class DSparkSpeculator(DFlashSpeculator):
    _speculator_name = "DSpark"
    tree_spec_config: TreeSpecConfig | None = None
    tree_parents_out: torch.Tensor | None = None
    _output_logit_transform: Callable[[torch.Tensor], torch.Tensor] | None = None
    tree_acceptance_estimator: OnlineAcceptanceEstimator | None = None
    chain_acceptance_estimator: OnlineAcceptanceEstimator | None = None
    supports_dual_chain_mode: bool = False

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)

        # DSpark consumes mean-pooled target aux hidden states at the target
        # layers, combined to hidden_size via main_proj. Store that combined
        # main_x (hidden_size wide). DSpark does not use the same pre-allocated buffer
        # that DeepSeek-V4's MTP uses.
        draft_hidden = self.draft_model_config.get_hidden_size()
        self.hidden_states = torch.zeros(
            self.max_num_tokens, draft_hidden, dtype=self.dtype, device=device
        )

        self._step_cols = torch.arange(
            self.num_speculative_steps, dtype=torch.int32, device=device
        )

        self._anchor_idx = (
            torch.arange(self.max_num_reqs, dtype=torch.int64, device=device)
            * self.num_query_per_req
        )

        # Reduced-vocab probabilistic drafting only; set in load_draft_model.
        self._d2t_scatter_index: torch.Tensor | None = None
        self._draft_scatter_buf: torch.Tensor | None = None
        self._draft_topk: int | None = getattr(
            self.draft_model_config.hf_config, "dspark_draft_topk", None
        )

        self.use_confidence_head: bool = False

        # Set when the sequential sampling can be batch-sharded across TP.
        self._sharded_sequential_comm: DeviceCommunicatorBase | None = None

        # Whether the markov bias is fused into the Gumbel sample kernel.
        self._fuse_markov_bias: bool = False

        self.tree_spec_config: TreeSpecConfig | None = None
        self.tree_parents_out: torch.Tensor | None = None
        self._output_logit_transform: Callable[[torch.Tensor], torch.Tensor] | None = (
            None
        )
        self.tree_acceptance_estimator: OnlineAcceptanceEstimator | None = None
        self.chain_acceptance_estimator: OnlineAcceptanceEstimator | None = None
        self._chain_cond_probs: torch.Tensor | None = None
        self._tree_base_num_cells: int = 0
        self.chain_num_drafts: int = self._num_draft_positions
        self.supports_dual_chain_mode: bool = False
        self._capturing_backbone_only: bool = False
        self._shared_sample_hidden: torch.Tensor | None = None
        spec_cfg = vllm_config.speculative_config
        if spec_cfg is not None and spec_cfg.dspark_tree_num_drafts is not None:
            _, k_blk, beam_widths = DSparkSpeculatorConfig.resolve_tree_layout(spec_cfg)
            assert k_blk == self._num_draft_positions, (
                f"Resolved tree width ({k_blk}) != _num_draft_positions "
                f"({self._num_draft_positions})"
            )
            n_tree = int(spec_cfg.dspark_tree_num_drafts)
            self.tree_spec_config = TreeSpecConfig(
                tree_num_drafts=n_tree, beam_widths=beam_widths
            )
            self.chain_num_drafts = min(k_blk, n_tree)
            # Only enable split backbone+head capture when adaptive verification
            # is active; fixed-tree preserves the original single-graph capture.
            self.supports_dual_chain_mode = self.enable_adaptive_verification
            self.tree_parents_out = torch.empty(
                (self.max_num_reqs, n_tree + 1), dtype=torch.int32, device=device
            )
            self._reset_tree_parents()
            if self.enable_adaptive_verification:
                _, base_cells = markov_tree_pool_and_cells(beam_widths)
                self._tree_base_num_cells = base_cells
                # Partition slopes and intercepts into greedy (T==0) vs
                # stochastic (T>0) banks.
                self.tree_acceptance_estimator = OnlineAcceptanceEstimator(
                    max_num_reqs=self.max_num_reqs,
                    num_speculative_steps=n_tree,
                    device=device,
                    num_cells=2 * base_cells,
                    num_banks=2,
                    max_path_len=k_blk + 1,
                )
                if self.supports_dual_chain_mode:
                    self.chain_acceptance_estimator = OnlineAcceptanceEstimator(
                        max_num_reqs=self.max_num_reqs,
                        num_speculative_steps=self.chain_num_drafts,
                        device=device,
                        num_cells=2 * self.chain_num_drafts,
                        num_banks=2,
                        is_tree=False,
                        identity_init=True,
                        use_trust_region=True,
                    )
                    self._chain_cond_probs = torch.ones(
                        (self.max_num_reqs, self.chain_num_drafts),
                        dtype=torch.float32,
                        device=device,
                    )

    def _reset_tree_parents(self) -> None:
        if self.tree_parents_out is not None and self.tree_spec_config is not None:
            chain = torch.arange(
                -1,
                self.tree_spec_config.tree_num_drafts,
                dtype=torch.int32,
                device=self.tree_parents_out.device,
            )
            self.tree_parents_out.copy_(chain.unsqueeze(0))

    def load_model(self, target_model: torch.nn.Module) -> None:
        super().load_model(target_model)
        tp_size = get_tp_group().world_size
        if tp_size > 1 and batch_sharded_sampling_enabled(
            self.vllm_config, target_model
        ):
            self._try_enable_sharded_sequential_sampling()

        # Bind the optional model-specific output logit transform once at load
        # (implemented by MuseSpark DSpark, omitted by Qwen3 DSpark).
        self._output_logit_transform = getattr(
            self.model, "apply_output_logit_transform", None
        )
        self._fuse_markov_bias = (
            self.draft_logits is not None
            and self._d2t_scatter_index is None
            and self.draft_watermarker is None
            and self.acceptance_estimator is None
            and self._output_logit_transform is None
        )

    def _try_enable_sharded_sequential_sampling(self) -> None:
        tp_group = get_tp_group()
        tp_size = tp_group.world_size
        comm = tp_group.device_communicator
        lm_head = getattr(self.model, "lm_head", None)
        reason = None
        if self.tree_spec_config is not None:
            reason = "compact Markov tree speculation uses full-vocab draft builder"
        elif self.draft_logits is not None and self.draft_logits.row_mapping is None:
            reason = "the draft logits cache is replicated"
        elif self.use_acceptance_estimator:
            reason = (
                "the online acceptance estimator fits on every request's "
                "draft logits on every rank"
            )
        elif self._draft_topk is not None:
            reason = "top-k Markov sampling is not supported"
        elif not self._model_sampler_honors_row_mapping():
            reason = "the draft model fuses its own sequential sampling"
        elif not hasattr(self.model, "compute_draft_logits_local") or (
            getattr(lm_head, "tp_size", None) != tp_size
        ):
            reason = "the draft model cannot compute vocab-sharded draft logits"
        elif comm is None or not comm.supports_sharded_sequential_sampling:
            reason = "the TP communicator does not support sharded sequential sampling"

        if reason is not None:
            logger.info(
                "DSpark sequential sampling stays replicated across TP ranks: %s.",
                reason,
            )
            return

        self._sharded_sequential_comm = comm
        logger.info(
            "DSpark sequential sampling is batch-sharded across %d TP ranks.",
            tp_size,
        )

    def load_draft_model(
        self,
        target_model: torch.nn.Module,
        target_attn_layer_names: set[str],
    ) -> torch.nn.Module:
        model = load_dspark_model(target_model, self.vllm_config)
        if self.tree_spec_config is not None:
            if getattr(model, "has_recurrent_markov_head", False):
                raise ValueError(
                    "DSpark tree speculation does not support a recurrent Markov head."
                )
            missing = [
                op
                for op in ("compute_draft_logits", "markov_embed", "markov_bias")
                if not callable(getattr(model, op, None))
            ]
            if missing:
                raise ValueError(
                    f"DSpark drafter {type(model).__name__} missing tree ops: "
                    f"{', '.join(missing)}."
                )
        # Reduced draft vocab: probabilistic rejection sampling and greedy tree
        # building both need draft->target token remapping. Only probabilistic
        # drafting allocates the dense vocab scatter buffer.
        if (
            self.use_draft_logits or self.tree_spec_config is not None
        ) and model.draft_id_to_target_id is not None:
            d2t = model.draft_id_to_target_id
            self._d2t_scatter_index = (
                torch.arange(d2t.shape[0], device=d2t.device) + d2t
            )
            if self.use_draft_logits:
                # -inf once; the per-step scatter overwrites the draft->target
                # columns. Kept separate from draft_logits to avoid aliasing.
                self._draft_scatter_buf = torch.full(
                    (self.max_num_reqs, self.vocab_size),
                    float("-inf"),
                    dtype=self.draft_logits_spec(self.vllm_config)[0],
                    device=self.device,
                )
        # Honor a trained confidence_head when present. In dual Tree+Chain mode,
        # retain the identity-init 2-bank chain_acceptance_estimator so online
        # IRLS calibrates static confidence_head bias symmetrically with TREE
        # IRLS across both greedy (T == 0) and stochastic (T > 0) regimes.
        self.use_confidence_head = (
            self.enable_adaptive_verification
            and model.model.confidence_head is not None
        )
        if self.tree_acceptance_estimator is not None or self.use_confidence_head:
            self.use_acceptance_estimator = False
        self.warmup_estimators()
        return model

    @property
    def _has_sample_indexed_estimator(self) -> bool:
        return (
            self.tree_acceptance_estimator is not None
            or self.chain_acceptance_estimator is not None
        )

    def warmup_estimators(self) -> None:
        super().warmup_estimators()
        if self.tree_acceptance_estimator is not None:
            self.tree_acceptance_estimator.warmup()
        if self.chain_acceptance_estimator is not None:
            self.chain_acceptance_estimator.warmup()

    def add_request(self, req_index: int, new_req_data: Any) -> None:
        super().add_request(req_index, new_req_data)
        if self.tree_acceptance_estimator is not None:
            self.tree_acceptance_estimator.clear_slot(req_index)
        if self.chain_acceptance_estimator is not None:
            self.chain_acceptance_estimator.clear_slot(req_index)

    def reset_state(self) -> None:
        super().reset_state()
        if self.tree_acceptance_estimator is not None:
            self.tree_acceptance_estimator.reset_state()
        if self.chain_acceptance_estimator is not None:
            self.chain_acceptance_estimator.reset_state()
        self._reset_tree_parents()

    def shutdown(self) -> None:
        if self.query_cudagraph_manager is not None:
            self.query_cudagraph_manager.release_graphs()
        super().shutdown()

    def step_chain_estimator(
        self,
        input_batch: InputBatch,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        *,
        num_eligible_reqs: int | None = None,
        force_probe_refit: bool = False,
        bank_obs_counts: tuple[int, ...] | None = None,
    ) -> None:
        """Fold one verified ordinary-chain step into the 2-bank chain estimator.

        Must be called outside CUDA graph capture and outside `draft_context()`
        so `get_tp_group()` is the target TP group.
        """
        est = self.chain_acceptance_estimator
        if est is None:
            return
        est.step(
            input_batch.idx_mapping,
            num_sampled,
            num_rejected,
            tp_group=get_tp_group(),
            use_warmup=True,
            num_eligible_reqs=num_eligible_reqs,
            force_probe_refit=force_probe_refit,
            bank_obs_counts=bank_obs_counts,
        )

    def step_tree_estimator(
        self,
        input_batch: InputBatch,
        prefill_len: torch.Tensor,
        *,
        num_eligible_reqs: int | None = None,
        force_probe_refit: bool = False,
        bank_obs_counts: tuple[int, ...] | None = None,
    ) -> None:
        """Fold the current verified tree step into the online tree IRLS estimator.

        Must be called outside CUDA graph capture and outside `draft_context()`
        so `get_tp_group()` is the target TP group.
        """
        est = self.tree_acceptance_estimator
        if (
            est is None
            or input_batch.spec_tree_parents is None
            or input_batch.spec_tree_path is None
            or input_batch.spec_tree_path_len is None
        ):
            return
        est.step_tree(
            idx_mapping=input_batch.idx_mapping,
            cu_num_logits=input_batch.cu_num_logits,
            parents=input_batch.spec_tree_parents,
            path=input_batch.spec_tree_path,
            path_len=input_batch.spec_tree_path_len,
            positions=input_batch.positions,
            logits_indices=input_batch.logits_indices,
            prefill_len=prefill_len,
            tp_group=get_tp_group(),
            num_eligible_reqs=num_eligible_reqs,
            force_probe_refit=force_probe_refit,
            bank_obs_counts=bank_obs_counts,
        )

    def supports_batch_sharded_draft_logits(self) -> bool:
        return (
            super().supports_batch_sharded_draft_logits()
            and self._model_sampler_honors_row_mapping()
        )

    def _model_sampler_honors_row_mapping(self) -> bool:
        """A model's own `sample_sequential` writes the full-size cache unless it
        sets `supports_batch_sharded_draft_logits` (it then also honors
        DraftLogitsCache.row_mapping)."""
        sample_sequential = getattr(self.model, "sample_sequential", None)
        return sample_sequential is None or getattr(
            sample_sequential, "supports_batch_sharded_draft_logits", False
        )

    def _sample_logits(
        self,
        logits: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        step: int,
        bias: torch.Tensor | None = None,
        *,
        estimator: OnlineAcceptanceEstimator | None = None,
        confidence_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample draft ids from the logits. If `bias` is provided, the Gumbel
        kernel adds it."""
        if estimator is not None:
            assert confidence_out is not None
            estimator.predict(
                logits,
                idx_map,
                self._step_cols[step],
                confidence_out,
                self.temperature,
                apply_temperature=self.draft_logits is not None,
            )
        else:
            self._maybe_predict_acceptance(logits, idx_map, self._step_cols[step])
        if self.draft_logits is None:
            draft_ids = greedy_argmax(logits)
            return self.model.map_draft_to_target(draft_ids)

        # Probabilistic sampling and rejection operate in target-vocabulary
        # space. A reduced draft vocabulary is scattered into its target rows.
        if self._d2t_scatter_index is not None:
            assert self._draft_scatter_buf is not None
            buf = self._draft_scatter_buf[: logits.shape[0]]
            buf.index_copy_(1, self._d2t_scatter_index, logits.to(buf.dtype))
            logits = buf

        # sample_pos is the predicted token's position P. Sampling keys a draw
        # by the position before the sampled token, P-1.
        if self.draft_watermarker is not None:
            return self.draft_watermarker.sample(
                logits,
                idx_map,
                self.temperature,
                self.seeds,
                sample_pos - 1,
                apply_temperature=True,
                is_drafting=True,
                logits_cache=self.draft_logits.values,
                logits_cache_col=self._step_cols[step],
                use_fp64=self.use_fp64_gumbel,
            )
        return gumbel_sample(
            logits,
            idx_map,
            self.temperature,
            self.seeds,
            sample_pos - 1,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=self.draft_logits.values,
            logits_cache_col=self._step_cols[step],
            use_fp64=self.use_fp64_gumbel,
            logits_cache_row_mapping=self.draft_logits.row_mapping,
            bias=bias,
        )

    def _markov_step(
        self,
        prev: torch.Tensor,
        draft_hidden: torch.Tensor,
        state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Markov embedding of the previous token at one draft position.

        Recurrent heads also read the backbone hidden state and carry a state
        across the positions of one proposal, starting from None (zeros).
        """
        if getattr(self.model, "has_recurrent_markov_head", False):
            return self.model.markov_step(prev, draft_hidden, state)
        return self.model.markov_embed(prev), None

    def _model_sample_sequential(
        self, num_reqs: int, head_hidden: torch.Tensor
    ) -> bool:
        """Run the Markov steps with the draft model's own kernels, if it has
        them (under batch-sharded sampling, only one that
        `_model_sampler_honors_row_mapping` accepts). It returns False, having
        done nothing, for a step that the stock loop of the active layout must
        run."""
        sample_sequential = getattr(self.model, "sample_sequential", None)
        return sample_sequential is not None and sample_sequential(
            self, num_reqs, head_hidden
        )

    def _compute_base_logits(
        self, num_reqs: int, num_steps: int, head_hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sample_hidden = head_hidden[self.sample_indices[: num_reqs * num_steps]]
        base_logits = self.model.compute_draft_logits(sample_hidden)
        return sample_hidden, base_logits.view(num_reqs, num_steps, -1)

    def _ensure_shared_sample_hidden(self, head_hidden: torch.Tensor) -> torch.Tensor:
        k_pred = self._num_draft_positions
        expected_rows = self.max_num_reqs * k_pred
        hidden_dim = int(head_hidden.shape[-1])
        if self._shared_sample_hidden is not None:
            same_contract = (
                self._shared_sample_hidden.shape == (expected_rows, hidden_dim)
                and self._shared_sample_hidden.dtype == head_hidden.dtype
                and self._shared_sample_hidden.device == head_hidden.device
            )
            if same_contract:
                return self._shared_sample_hidden
            mgr = self.query_cudagraph_manager
            if mgr is not None and (mgr.tree_head_graphs or mgr.chain_head_graphs):
                raise RuntimeError(
                    "DSpark backbone hidden contract changed after head graph capture."
                )
        self._shared_sample_hidden = torch.empty(
            (expected_rows, hidden_dim),
            dtype=head_hidden.dtype,
            device=head_hidden.device,
        )
        return self._shared_sample_hidden

    def _build_tree_from_staged(
        self, num_reqs: int, sample_hidden: torch.Tensor
    ) -> None:
        """Build the compact Markov tree from staged backbone hidden states.

        Protected hook so backend/TP-sharded subclasses can execute a fused
        vocab-sharded tree builder without materializing full-vocab logits.
        """
        assert self.tree_spec_config is not None
        assert self.tree_parents_out is not None
        k_pred = self._num_draft_positions
        base_logits = self.model.compute_draft_logits(sample_hidden).view(
            num_reqs, k_pred, -1
        )
        anchor_ids = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
        est = self.tree_acceptance_estimator
        n_tree = self.tree_spec_config.tree_num_drafts
        out_scores: torch.Tensor | None = None
        if self.enable_adaptive_verification:
            assert self.draft_token_confidence_probs is not None
            out_scores = self.draft_token_confidence_probs[:num_reqs, :n_tree]
        req_idx_map = (
            self.sample_idx_mapping[: num_reqs * k_pred : k_pred]
            if est is not None
            else None
        )
        build_compact_markov_tree(
            base_logits,
            anchor_ids,
            self.model.markov_embed,
            self.model.markov_bias,
            num_drafts=n_tree,
            beam_widths=self.tree_spec_config.beam_widths,
            calib_slope=est.slope if est is not None else None,
            calib_intercepts=est.intercepts if est is not None else None,
            req_idx_mapping=req_idx_map,
            temperature_by_state=self.temperature if est is not None else None,
            base_num_cells=self._tree_base_num_cells,
            scatter_obs_by_req_idx=est is not None,
            d2t_scatter_index=self._d2t_scatter_index,
            logit_transform=self._output_logit_transform,
            out_draft_tokens=self.draft_tokens[:num_reqs, :n_tree],
            out_parents=self.tree_parents_out[:num_reqs, : n_tree + 1],
            out_node_scores=out_scores,
            out_node_features=est.features if est is not None else None,
            out_node_edge_preds=est.predictions if est is not None else None,
            out_node_cell_ids=est.cell_ids if est is not None else None,
        )

    def _run_tree_head_from_staged(self, num_reqs: int) -> None:
        assert self.tree_spec_config is not None
        assert self.tree_parents_out is not None
        assert self._shared_sample_hidden is not None
        k_pred = self._num_draft_positions
        sample_hidden = self._shared_sample_hidden[: num_reqs * k_pred]
        self._build_tree_from_staged(num_reqs, sample_hidden)

    def _sample_chain_from_staged(
        self,
        num_reqs: int,
        sample_hidden: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        out_tokens: torch.Tensor,
        *,
        cumprod_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, bool]:
        """Sample the ordinary-chain head from staged backbone hidden states.

        Returns `(scores, already_cumulative)`. When `cumprod_out` is populated
        in-place by `predict_from_probs`, returns `(cumprod_out, True)` so the
        caller never applies a second cumulative product.

        Protected hook so backend/TP-sharded subclasses can run a fused
        vocab-sharded chain sampler without materializing full-vocab logits.
        Subclasses that return custom confidence scores without populating
        `chain_acceptance_estimator` should disable `chain_acceptance_estimator`
        (set it to `None`) so online IRLS grading is not fed unpopulated rows.
        """
        k_chain = self.chain_num_drafts
        base_logits = self.model.compute_draft_logits(sample_hidden).view(
            num_reqs, k_chain, -1
        )
        # When a trained confidence_head exists, sample drafts without an extra
        # full-vocab logit scan and feed logit(head_prob) into the 2-bank online
        # CHAIN IRLS estimator for symmetric target-acceptance calibration.
        use_head_feature = self.use_confidence_head
        confidence = self._sample_markov_chain(
            base_logits,
            sample_hidden,
            self.input_buffers.input_ids,
            idx_map,
            sample_pos,
            out_tokens,
            prev_indices=self._anchor_idx[:num_reqs],
            num_steps=k_chain,
            estimator=None if use_head_feature else self.chain_acceptance_estimator,
            confidence_out=None if use_head_feature else self._chain_cond_probs,
        )
        if (
            use_head_feature
            and confidence is not None
            and self.chain_acceptance_estimator is not None
        ):
            assert self._chain_cond_probs is not None
            out_cond = self._chain_cond_probs[:num_reqs, :k_chain]
            self.chain_acceptance_estimator.predict_from_probs(
                confidence,
                idx_map[:, 0],
                out_cond,
                self.temperature,
                cumprod_out=cumprod_out,
            )
            if cumprod_out is not None:
                return cumprod_out, True
            return out_cond, False
        if confidence is None and self.chain_acceptance_estimator is not None:
            assert self._chain_cond_probs is not None
            return self._chain_cond_probs[:num_reqs, :k_chain], False
        return confidence, False

    def _run_chain_head_from_staged(self, num_reqs: int) -> None:
        assert self.tree_spec_config is not None
        assert self._shared_sample_hidden is not None
        k_pred = self._num_draft_positions
        k_chain = self.chain_num_drafts
        n_tree = self.tree_spec_config.tree_num_drafts
        staged = self._shared_sample_hidden[: num_reqs * k_pred].view(
            num_reqs, k_pred, -1
        )
        sample_hidden = staged[:, :k_chain].reshape(num_reqs * k_chain, -1)
        idx_map = self.sample_idx_mapping[: num_reqs * k_pred].view(num_reqs, k_pred)[
            :, :k_chain
        ]
        sample_pos = self.sample_pos[: num_reqs * k_pred].view(num_reqs, k_pred)[
            :, :k_chain
        ]
        out_tokens = self.draft_tokens[:num_reqs, :k_chain]
        cumprod_dst: torch.Tensor | None = None
        if self.enable_adaptive_verification:
            assert self.draft_token_confidence_probs is not None
            cumprod_dst = self.draft_token_confidence_probs[:num_reqs, :k_chain]
        confidence, already_cumulative = self._sample_chain_from_staged(
            num_reqs,
            sample_hidden,
            idx_map,
            sample_pos,
            out_tokens,
            cumprod_out=cumprod_dst,
        )
        if k_chain < n_tree:
            self.draft_tokens[:num_reqs, k_chain:n_tree].fill_(-1)
        if self.enable_adaptive_verification:
            assert cumprod_dst is not None
            assert self.draft_token_confidence_probs is not None
            if confidence is not None:
                if not already_cumulative:
                    _cumulative_product_last_dim(confidence, cumprod_dst)
            elif (
                self.use_confidence_head or self.chain_acceptance_estimator is not None
            ):
                raise RuntimeError(
                    "DSpark CHAIN head requires [num_reqs, chain_num_drafts] "
                    "conditional confidence scores from "
                    "_sample_chain_from_staged when adaptive verification "
                    "scoring is enabled, but received None."
                )
            else:
                cumprod_dst.fill_(1.0)
            if k_chain < n_tree:
                self.draft_token_confidence_probs[:num_reqs, k_chain:n_tree].zero_()

    def capture(self) -> None:
        if not self.supports_dual_chain_mode:
            super().capture()
            return
        assert self.query_cudagraph_manager is not None
        self.query_cudagraph_manager.clear_head_graphs()
        self._capturing_backbone_only = True
        try:
            super().capture()
        finally:
            self._capturing_backbone_only = False

        req_buckets = sorted(
            {
                desc.num_reqs
                for desc in self.query_cudagraph_manager.graphs
                if desc.cg_mode == CUDAGraphMode.FULL and desc.num_reqs is not None
            },
            reverse=True,
        )
        if not req_buckets:
            return
        assert self._shared_sample_hidden is not None, (
            "Backbone capture warmup must allocate _shared_sample_hidden."
        )
        self.sample_idx_mapping.fill_(-1)
        self._shared_sample_hidden.zero_()
        self.query_cudagraph_manager.capture_head_graphs(
            req_buckets,
            self._run_tree_head_from_staged,
            self._run_chain_head_from_staged,
        )

    def _after_fullgraph_backbone(
        self,
        num_graph_reqs: int,
        num_reqs: int,
        proposal_mode: ProposalMode | None,
    ) -> None:
        if not self.supports_dual_chain_mode:
            return
        assert self.query_cudagraph_manager is not None
        eff_mode = ProposalMode.TREE if proposal_mode is None else proposal_mode
        if eff_mode == ProposalMode.CHAIN:
            if not self.query_cudagraph_manager.replay_head_graph(True, num_graph_reqs):
                self._run_chain_head_from_staged(num_reqs)
        elif (
            eff_mode == ProposalMode.TREE
            and not self.query_cudagraph_manager.replay_head_graph(
                False, num_graph_reqs
            )
        ):
            self._run_tree_head_from_staged(num_reqs)

    def _sample_sequential(
        self,
        num_reqs: int,
        head_hidden: torch.Tensor,
        *,
        proposal_mode: ProposalMode | None = None,
    ) -> None:
        if self.tree_spec_config is not None:
            if not self.supports_dual_chain_mode:
                # Fixed-tree single-capture path: avoid staging buffer & split launch.
                _, base_logits = self._compute_base_logits(
                    num_reqs, self._num_draft_positions, head_hidden
                )
                anchor_ids = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
                n_tree = self.tree_spec_config.tree_num_drafts
                assert self.tree_parents_out is not None
                build_compact_markov_tree(
                    base_logits,
                    anchor_ids,
                    self.model.markov_embed,
                    self.model.markov_bias,
                    num_drafts=n_tree,
                    beam_widths=self.tree_spec_config.beam_widths,
                    d2t_scatter_index=self._d2t_scatter_index,
                    logit_transform=self._output_logit_transform,
                    out_draft_tokens=self.draft_tokens[:num_reqs, :n_tree],
                    out_parents=self.tree_parents_out[:num_reqs, : n_tree + 1],
                )
                return
            k_pred = self._num_draft_positions
            num_sample = num_reqs * k_pred
            staged = self._ensure_shared_sample_hidden(head_hidden)
            torch.index_select(
                head_hidden,
                0,
                self.sample_indices[:num_sample],
                out=staged[:num_sample],
            )
            if self._capturing_backbone_only:
                return
            if proposal_mode == ProposalMode.CHAIN:
                self._run_chain_head_from_staged(num_reqs)
            else:
                self._run_tree_head_from_staged(num_reqs)
            return
        if self._draft_topk is not None:
            self._sample_sequential_topk(num_reqs, head_hidden)
            return
        if self._model_sample_sequential(num_reqs, head_hidden):
            return

        n_spec = self.num_speculative_steps
        num_sample = num_reqs * n_spec
        sample_hidden, base_logits = self._compute_base_logits(
            num_reqs, n_spec, head_hidden
        )

        # Anchor (bonus) token per request = the input id at query offset 0,
        # read via the precomputed persistent index (fixed buffer for capture).
        confidence = self._sample_markov_chain(
            base_logits,
            sample_hidden,
            self.input_buffers.input_ids,
            self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec),
            self.sample_pos[:num_sample].view(num_reqs, n_spec),
            self.draft_tokens[:num_reqs],
            prev_indices=self._anchor_idx[:num_reqs],
        )
        if confidence is not None:
            self.draft_token_confidence_probs[:num_reqs] = confidence

    def _sample_markov_chain(
        self,
        base_logits: torch.Tensor,
        hidden: torch.Tensor,
        prev: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        out_tokens: torch.Tensor,
        *,
        prev_indices: torch.Tensor | None = None,
        num_steps: int | None = None,
        estimator: OnlineAcceptanceEstimator | None = None,
        confidence_out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Run the sequential Markov steps for a block of requests, writing the
        drafts to `out_tokens`.

        Returns:
            [num_rows, num_steps] draft confidences, or None without a
            confidence head.

        """
        n_steps = self.num_speculative_steps if num_steps is None else int(num_steps)
        fused_chain = getattr(self.model, "sample_markov_chain", None)
        if (
            fused_chain is not None
            and estimator is None
            and self.tree_spec_config is None
            and n_steps == self.num_speculative_steps
        ):
            # The per-step Markov embeddings, or None where it does not apply.
            fused_embeds = fused_chain(
                self,
                base_logits,
                prev,
                idx_map,
                sample_pos,
                out_tokens,
                prev_indices=prev_indices,
            )
            if fused_embeds is not None:
                return self._confidence(hidden, fused_embeds, out_tokens.shape)
        if prev_indices is not None:
            prev = prev[prev_indices]
        markov_embeds = []
        hidden_by_step = hidden.view(*out_tokens.shape, -1)
        state: torch.Tensor | None = None
        for i in range(n_steps):
            # Sequential stage: Markov bias from the previously sampled token.
            markov_embed, state = self._markov_step(prev, hidden_by_step[:, i], state)
            if self.use_confidence_head:
                markov_embeds.append(markov_embed)
            bias = self.model.markov_bias(markov_embed)
            logits_i = base_logits[:, i]
            # The kernel rounds the sum to the logits dtype, as `logits + bias`
            # does only when the dtypes match.
            if (
                not self._fuse_markov_bias
                or estimator is not None
                or bias.dtype != logits_i.dtype
            ):
                logits_i = logits_i + bias
                if self._output_logit_transform is not None:
                    logits_i = self._output_logit_transform(logits_i)
                bias = None
            draft_sampled_i = self._sample_logits(
                logits_i,
                idx_map[:, i],
                sample_pos[:, i],
                i,
                bias,
                estimator=estimator,
                confidence_out=confidence_out,
            )
            out_tokens[:, i] = draft_sampled_i
            prev = draft_sampled_i

        if not self.use_confidence_head:
            return None
        return self._confidence(
            hidden, torch.stack(markov_embeds, dim=1), out_tokens.shape
        )

    def _confidence(
        self,
        hidden: torch.Tensor,
        markov_embeds: torch.Tensor,
        shape: torch.Size,
    ) -> torch.Tensor | None:
        """Draft confidences from `[num_rows, num_steps, rank]` Markov
        embeddings, or None without a confidence head."""
        if not self.use_confidence_head:
            return None
        confidence = self.model.compute_confidence(hidden, markov_embeds.flatten(0, 1))
        return confidence.view(shape)

    def _sample_sequential_sharded(
        self, num_reqs: int, head_hidden: torch.Tensor
    ) -> None:
        """_sample_sequential with each TP rank sampling only its own requests.

        Request i is owned by rank shard_owner(i), as in DraftLogitsCache, so no
        rank owns more than cdiv(num_reqs, tp_size) requests. Each rank computes
        vocab-shard base logits for every request, in owner-sorted order. An
        all-to-all then gives each rank the full-vocab rows of the requests it
        owns, the Markov loop runs on just those rows, and an all-gather returns
        the drafts in batch order. All shapes depend only on num_reqs, so the
        step can be captured.
        """
        assert self._sharded_sequential_comm is not None
        tp_group = get_tp_group()
        tp_size, tp_rank = tp_group.world_size, tp_group.rank_in_group
        n_spec = self.num_speculative_steps
        capacity = cdiv(num_reqs, tp_size)
        # Rank r owns requests r, r + tp_size, r + 2 * tp_size, ...
        send_reqs = torch.arange(capacity, device=self.device) * tp_size + torch.arange(
            tp_size, device=self.device
        ).unsqueeze(-1)
        # Mark padding slots with -1.
        send_reqs = torch.where(send_reqs < num_reqs, send_reqs, -1)
        req_idxs = torch.arange(num_reqs, device=self.device)
        # Inverse of send_reqs (ignoring padding), used for restoring the
        # all-gathered drafts/confidences into the original request order.
        gathered_src_idxs = (req_idxs % tp_size) * capacity + req_idxs // tp_size

        # Re-shard the draft logits from the vocab dimension to the batch dimension.
        # Afterwards, each rank holds the full-vocab logits of its own requests.
        # Padding slots read request 0's rows, and their results are discarded.
        send_rows = send_reqs.clamp(min=0).unsqueeze(-1) * n_spec + self._step_cols
        send_hidden = head_hidden[self.sample_indices[send_rows.flatten()]]
        local_logits = self.model.compute_draft_logits_local(send_hidden)
        num_local_rows = capacity * n_spec
        base_logits = all_to_all_vocab_shards(
            local_logits, [num_local_rows] * tp_size, num_local_rows
        ).view(capacity, n_spec, -1)[..., : self.model.logits_processor.org_vocab_size]

        # Sample draft tokens for the locally assigned requests.
        local_reqs = send_reqs[tp_rank]
        local_rows = send_rows[tp_rank]
        local_tokens = self.draft_tokens.new_empty(capacity, n_spec)
        local_hidden = send_hidden.view(tp_size, capacity * n_spec, -1)[tp_rank]
        confidence = self._sample_markov_chain(
            base_logits,
            local_hidden,
            self.input_buffers.input_ids[self._anchor_idx[local_reqs.clamp(min=0)]],
            # Empty slots are inert: no draft logits cache writes.
            torch.where(
                local_reqs.view(-1, 1) >= 0, self.sample_idx_mapping[local_rows], -1
            ),
            self.sample_pos[local_rows],
            local_tokens,
        )

        # Gather the draft tokens and confidences sampled by each rank.
        packed = local_tokens
        if confidence is not None:
            packed = torch.cat(
                [local_tokens, confidence.float().view(torch.int32).long()], dim=1
            )
        gathered = self._sharded_sequential_comm.all_gather(packed.contiguous(), dim=0)

        # Write the output draft tokens and confidences.
        packed = gathered[gathered_src_idxs]
        self.draft_tokens[:num_reqs] = packed[:, :n_spec]
        if confidence is not None:
            self.draft_token_confidence_probs[:num_reqs] = (
                packed[:, n_spec:].int().view(torch.float32)
            )

    def _sample_sequential_topk(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        """Apply the sequential Markov head only to top-k base-logit candidates.

        Candidate selection is done once for all draft positions. At each
        sequential step, the selected logits are corrected in place and every
        other entry is set to `-inf`. The normal dense sampling and rejection
        paths then consume that truncated distribution unchanged.
        """
        assert self._draft_topk is not None
        n_spec = self.num_speculative_steps
        num_sample = num_reqs * n_spec
        sample_hidden, base_logits = self._compute_base_logits(
            num_reqs, n_spec, head_hidden
        )
        base_values, draft_indices = base_logits.topk(self._draft_topk, dim=-1)
        # Reuse the dense backbone output as the normal sampler's input. Fill
        # once for all positions, then scatter only the corrected candidates
        # during the sequential loop.
        base_logits.fill_(float("-inf"))
        idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)
        confidence_markov_embeds = []
        prev = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
        hidden_by_step = sample_hidden.view(num_reqs, n_spec, -1)
        state: torch.Tensor | None = None

        for i in range(n_spec):
            markov_embed, state = self._markov_step(prev, hidden_by_step[:, i], state)
            if self.use_confidence_head:
                confidence_markov_embeds.append(markov_embed)
            logits_i = self.model.apply_markov_bias_gathered(
                markov_embed,
                base_logits[:, i],
                base_values[:, i],
                draft_indices[:, i],
            )
            draft_sampled_i = self._sample_logits(
                logits_i, idx_map[:, i], sample_pos[:, i], i
            )
            self.draft_tokens[:num_reqs, i] = draft_sampled_i
            prev = draft_sampled_i

        if self.use_confidence_head:
            confidence = self.model.compute_confidence(
                sample_hidden,
                torch.stack(confidence_markov_embeds, dim=1).flatten(0, 1),
            )
            self.draft_token_confidence_probs[:num_reqs] = confidence.view(
                num_reqs, n_spec
            )

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        self._generate_draft_for_mode(
            num_reqs,
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp=num_tokens_across_dp,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
        )

    def _generate_draft_for_mode(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        proposal_mode: ProposalMode | None = None,
    ) -> None:
        # Full draft step (captured under CUDA graph): parallel backbone forward
        # then sequential Markov sampling over its hidden state outputs.
        head_hidden = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        if self._sharded_sequential_comm is None:
            if self.supports_dual_chain_mode:
                self._sample_sequential(
                    num_reqs, head_hidden, proposal_mode=proposal_mode
                )
            else:
                self._sample_sequential(num_reqs, head_hidden)
        elif not self._model_sample_sequential(num_reqs, head_hidden):
            self._sample_sequential_sharded(num_reqs, head_hidden)
