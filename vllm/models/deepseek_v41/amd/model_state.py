# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm model state of DeepSeek-V4.1.

`DeepseekV41ModelState` plus the --monokernel step glue of gfx950, attached
through the model state's methods: the step's inputs, block tables, slot
mappings and engram lookback in one launch (`prepare_step_inputs`,
`mono/step_meta.py`), the SWA metadata of all groups in one launch
(`_build_attn_metadata`, `mono/swa_group_meta.py`), the fused LM head / sampler
(`custom_sampler`, `compute_sample_logits`, `mono/lm_head`) and the per-step
draft counts in one launch (`num_drafted_and_verified`,
`mono/lm_head/bookkeeping.py`). The model runner calls `prepare_step_inputs`
and `num_drafted_and_verified` when a model state defines them, and runs its
own code when they are missing or return None. Off gfx950, or without
--monokernel, every override defers to the parent, so the model behaves as
before.
"""

import os
from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.models.deepseek_v41.amd.mono import swa_group_meta
from vllm.models.deepseek_v41.amd.mono.glue import item_enabled, step_glue_on
from vllm.models.deepseek_v41.amd.mono.lm_head import bookkeeping
from vllm.models.deepseek_v41.amd.mono.step_meta import FusedDecodeInputs
from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState
from vllm.utils.platform_utils import is_uva_available
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.states import RequestState

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.model_runner import BatchReqState, GPUModelRunner

logger = init_logger(__name__)


class DeepseekV41RocmModelState(DeepseekV41ModelState):
    _mono_head: Any = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._zero_replay_start: torch.Tensor | None = None
        # the batch of the step whose attention metadata was built last
        self._step_batch: Any | None = None
        self._fused_inputs: FusedDecodeInputs | None = None
        # the batch whose lookback windows the fused launch filled
        self._lookback_filled_for: InputBatch | None = None
        # the hooks that have served a step (logged once each)
        self._served: set[str] = set()

    @property
    def mono_step_glue(self) -> bool:
        """True when the step glue of the mono decode path is on (gfx950)."""
        return (
            step_glue_on() and os.environ.get("VLLM_DSV41_MONO_STEP_GLUE", "1") != "0"
        )

    # -- fused step inputs (mono/step_meta.py) -------------------------------
    def prepare_step_inputs(
        self,
        runner: "GPUModelRunner",
        scheduler_output: SchedulerOutput,
        batch_req_state: "BatchReqState",
        batch_desc: "BatchExecutionDescriptor",
    ) -> tuple[InputBatch, tuple[torch.Tensor, ...], torch.Tensor] | None:
        # the staging slots are pinned host memory read over UVA
        if (
            not self.mono_step_glue
            or not item_enabled("step_inputs")
            or not is_uva_available()
        ):
            return None
        if self._fused_inputs is None:
            self._fused_inputs = FusedDecodeInputs(runner.max_num_reqs)
        fused = self._fused_inputs.prepare(
            runner,
            scheduler_output,
            batch_req_state,
            batch_desc,
            self.lookback_token_ids,
        )
        if fused is not None:
            if self.lookback_token_ids is not None:
                self._lookback_filled_for = fused[0]
            self._log_served("step_inputs")
        return fused

    def _log_served(self, item: str) -> None:
        if item not in self._served:
            self._served.add(item)
            logger.info(
                "DSv4.1 mono decode: step glue '%s' serves its first step.", item
            )

    def _fill_lookback(self, input_batch: InputBatch, req_states: RequestState) -> None:
        # The fused launch of this step already filled the windows.
        if self._lookback_filled_for is input_batch:
            self._lookback_filled_for = None
            return
        super()._fill_lookback(input_batch, req_states)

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
        written: set[int] = set()
        if not for_capture:
            self._step_batch = input_batch
            if self.mono_step_glue and item_enabled("swa_meta"):
                written = swa_group_meta.prelaunch_swa(
                    input_batch,
                    cudagraph_mode,
                    block_tables,
                    slot_mappings,
                    attn_groups,
                    ubatch_idx,
                    model_specific_attn_metadata,
                )
        kwargs = dict(
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
            model_specific_attn_metadata=model_specific_attn_metadata,
        )
        if not written:
            return super()._build_attn_metadata(
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                **kwargs,
            )
        with swa_group_meta.skip_builders_launch(written):
            return super()._build_attn_metadata(
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                **kwargs,
            )

    def _upload_replay_start(self, values: Any, num_reqs: int) -> Any:
        # No request replays (every decode step): skip the host-to-device copy.
        # The replay layers read the returned tensor only on a replay batch,
        # which a step without replaying request does not make.
        if self.mono_step_glue and item_enabled("swa_meta") and not values.any():
            if self._zero_replay_start is None:
                self._zero_replay_start = torch.zeros_like(self._replay_start)
            return self._zero_replay_start[:num_reqs]
        return super()._upload_replay_start(values, num_reqs)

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
        logger.info_once(
            "DSv4.1 mono decode: fused LM head + sampling + verify enabled (TP%d).",
            head.tp,
        )
        return mono_sampler, mono_rejection

    def _mono_head_supported(self) -> bool:
        reason = self._mono_head_unsupported()
        if reason is not None and self.mono_step_glue:
            logger.info_once("DSv4.1 mono decode: fused LM head off: %s.", reason)
        return reason is None

    def _mono_head_unsupported(self) -> str | None:
        from vllm.platforms import current_platform

        cfg = self.vllm_config
        spec = cfg.speculative_config
        if (
            not self.mono_step_glue
            or not item_enabled("head")
            or not current_platform.is_rocm()
        ):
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
            # the runner samples batch-sharded logits itself (it never calls
            # compute_sample_logits) and asserts that a custom rejection
            # sampler is not handed sharded draft logits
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

    # -- fused draft bookkeeping (mono/lm_head/bookkeeping.py) ---------------
    def num_drafted_and_verified(
        self, input_batch: InputBatch, draft_tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if not self.mono_step_glue or not item_enabled("bookkeeping"):
            return None
        self._log_served("bookkeeping")
        return bookkeeping.num_drafted_and_verified(
            draft_tokens,
            input_batch.idx_mapping,
            input_batch.cu_num_logits,
            self.num_new_sampled_tokens_per_step,
        )
