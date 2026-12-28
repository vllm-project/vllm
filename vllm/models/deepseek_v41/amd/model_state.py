# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm model state of DeepSeek-V4.1: the gfx950 --monokernel step glue (fused
SWA metadata, fused LM head and sampler). Otherwise every override defers to the
parent.
"""

from typing import Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.models.deepseek_v41.amd.mono import swa_group_meta
from vllm.models.deepseek_v41.amd.mono.glue import step_glue_on
from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState

logger = init_logger(__name__)


class DeepseekV41RocmModelState(DeepseekV41ModelState):
    _mono_head: Any = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._zero_replay_start: torch.Tensor | None = None
        # the batch of the step whose attention metadata was built last
        self._step_batch: Any | None = None

    def _build_attn_metadata(
        self,
        input_batch: Any,
        cudagraph_mode: Any,
        block_tables: Any,
        slot_mappings: Any,
        attn_groups: Any,
        kv_cache_config: Any,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: Any | None = None,
    ) -> dict[str, Any]:
        prelaunched: list[Any] = []
        if not for_capture:
            self._step_batch = input_batch
            if step_glue_on():
                prelaunched = swa_group_meta.prelaunch_swa(
                    input_batch,
                    cudagraph_mode,
                    block_tables,
                    slot_mappings,
                    attn_groups,
                    ubatch_idx,
                    model_specific_attn_metadata,
                )
        for builder in prelaunched:
            builder.decode_meta_prelaunched = True
        try:
            return super()._build_attn_metadata(
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                for_capture=for_capture,
                ubatch_idx=ubatch_idx,
                model_specific_attn_metadata=model_specific_attn_metadata,
            )
        finally:
            for builder in prelaunched:
                builder.decode_meta_prelaunched = False

    def _upload_replay_start(self, values: Any, num_reqs: int) -> Any:
        # No replaying request: skip the host-to-device copy (unread then).
        if step_glue_on() and not values.any():
            if self._zero_replay_start is None:
                self._zero_replay_start = torch.zeros_like(self._replay_start)
            return self._zero_replay_start[:num_reqs]
        return super()._upload_replay_start(values, num_reqs)

    def draft_context_rows(self) -> torch.Tensor | None:
        # The replay layers compute the drafter's auxiliary hidden states (and
        # the final ones) only for the replay batch's rows: each prefill's last
        # `window` rows, all of a prompt's last `window` positions over its
        # chunks. The drafter's sliding window is at most that window
        # (`_decoder_replay_supported`), so it reads no context K/V of the others.
        layers = self.decoder_replay_layers
        if layers is None or layers.replay_batch is None:
            return None
        return layers.replay_batch.rows

    # -- mono step glue of the draft and the FULL graphs --------------------
    def full_graph_returns_outputs(self) -> bool:
        return step_glue_on() or super().full_graph_returns_outputs()

    def update_draft_decode_metadata(
        self, attn_groups: Any, attn_metadata: dict[str, Any]
    ) -> bool:
        if not step_glue_on():
            return super().update_draft_decode_metadata(attn_groups, attn_metadata)
        from vllm.models.deepseek_v41.amd.mono import draft_swa_meta

        return draft_swa_meta.update_groups(attn_groups, attn_metadata)

    def prepare_draft_inputs(
        self, shared: dict[str, Any], groups: list[dict[str, Any]]
    ) -> bool:
        if not step_glue_on():
            return super().prepare_draft_inputs(shared, groups)
        from vllm.models.deepseek_v41.amd.mono import draft_prepare

        return draft_prepare.prepare_groups(shared, groups)

    # -- fused LM head / sampling / verify (mono/lm_head) ------------------
    def custom_sampler(self, sampler: Any) -> tuple[Any, Any] | None:
        if not self._mono_head_supported():
            return super().custom_sampler(sampler)
        from vllm.models.deepseek_v41.amd.mono.lm_head.head import MonoLmHead
        from vllm.models.deepseek_v41.amd.mono.lm_head.sampler import (
            MonoRejectionSampler,
            MonoSampler,
        )
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

        mono_sampler = MonoSampler(sampler)
        base_rejection = None
        mono_rejection = None
        spec = self.vllm_config.speculative_config
        if spec is not None:
            base_rejection = RejectionSampler(sampler, spec, self.device)
            mono_rejection = MonoRejectionSampler(base_rejection)
        head = MonoLmHead(
            self, self.vllm_config, self.model, self.device, mono_sampler,
            base_rejection,
        )  # fmt: skip
        mono_sampler.mono_head = head
        if mono_rejection is not None:
            mono_rejection.mono_head = head
        self._mono_head = head
        head.warm_up()
        logger.info_once(
            "DSv4.1 mono decode: fused LM head + sampling + verify enabled (TP%d).",
            head.tp,
        )
        return mono_sampler, mono_rejection

    def _mono_head_supported(self) -> bool:
        reason = self._mono_head_unsupported()
        if reason is not None and step_glue_on():
            logger.info_once("DSv4.1 mono decode: fused LM head off: %s.", reason)
        return reason is None

    def _mono_head_unsupported(self) -> str | None:
        from vllm.platforms import current_platform

        cfg = self.vllm_config
        spec = cfg.speculative_config
        if not step_glue_on() or not current_platform.is_rocm():
            return "mono step glue is off"
        par = cfg.parallel_config
        if par.tensor_parallel_size < 2:
            return "needs TP >= 2"
        if (
            par.pipeline_parallel_size != 1
            or par.data_parallel_size != 1
            or par.prefill_context_parallel_size != 1
            or par.decode_context_parallel_size != 1
        ):
            return "PP/DP/PCP/DCP"
        if par.enable_batch_sharded_sampling:
            # the runner samples these without compute_sample_logits
            return "batch-sharded sampling"
        if getattr(cfg, "watermark_config", None) is not None:
            return "watermarking"
        mc = cfg.model_config
        if mc.enable_trace_replay or mc.return_sampling_mask or mc.use_fp64_gumbel:
            # Sampler.__call__ applies these; the served steps skip it
            return "trace replay, sampling masks or fp64 Gumbel noise"
        if envs.VLLM_COMPUTE_NANS_IN_LOGITS:
            return "NaN counting in logits"
        if not hasattr(self.model, "compute_logits_local"):
            return "the model has no compute_logits_local"
        if spec is not None and (
            spec.enable_adaptive_verification
            or spec.rejection_sample_method == "fly"
            or spec.fly_window_size is not None
        ):
            return "adaptive verification or fly rejection (or its cost overlay)"
        lm = getattr(self.model, "language_model", self.model)
        lp = getattr(lm, "logits_processor", None)
        if lp is None or lp.scale != 1.0 or lp.soft_cap is not None:
            return "logits are scaled or soft-capped"
        return None

    def select_sample_hidden_states(
        self, hidden_states: torch.Tensor, input_batch: Any
    ) -> torch.Tensor:
        if (
            self._mono_head is not None
            and input_batch.logits_indices.shape[0] == input_batch.num_tokens
        ):
            # Every token is a logits row, so logits_indices is arange(n): a
            # view instead of a gather launch.
            return hidden_states[: input_batch.num_tokens]
        return super().select_sample_hidden_states(hidden_states, input_batch)

    def take_draft_counts(self, input_batch: Any) -> Any:
        head = self._mono_head
        return head.take_draft_counts(input_batch) if head is not None else None

    def post_update_done(self, sampled_tokens: torch.Tensor) -> bool:
        head = self._mono_head
        return head is not None and head.post_update_done(sampled_tokens)

    def compute_sample_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        head, batch, self._step_batch = self._mono_head, self._step_batch, None
        if (
            head is not None
            and batch is not None
            and batch.logits_indices.shape[0] == hidden_states.shape[0]
        ):
            masked = bool(self.vllm_config.model_config.masked_token_ids)
            head.begin(batch, None, masked)
            if head.serve(hidden_states):
                # The sampler takes the head's tokens; nothing reads these logits.
                return hidden_states.new_empty((hidden_states.shape[0], 0))
        return super().compute_sample_logits(hidden_states)
