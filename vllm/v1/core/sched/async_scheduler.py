# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import vllm.envs as envs
from vllm.platforms import current_platform
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler


class AsyncScheduler(Scheduler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Only XPU can disable PP decode microbatching via VLLM_XPU_PP_MICROBATCH.
        self.decode_stagger = self.parallel_config.pipeline_parallel_size
        if current_platform.is_xpu() and not envs.VLLM_XPU_PP_MICROBATCH:
            self.decode_stagger = 1

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        super()._update_after_schedule(scheduler_output)
        spec_decode_tokens = scheduler_output.scheduled_spec_decode_tokens
        # Use the latest num of scheduled draft tokens in next step as placeholder.
        spec_token_placeholders = [-1] * scheduler_output.num_spec_tokens_to_schedule
        pending_structured_output_tokens = (
            scheduler_output.pending_structured_output_tokens
        )
        structured_output_spec_decode = (
            scheduler_output.has_structured_output_spec_decode
        )
        for req_id in scheduler_output.num_scheduled_tokens:
            request = self.requests[req_id]
            # A repair-only step schedules no output for its request: the step returns
            # the repair verdict from execute_model instead of sampled tokens, so a
            # reserved output placeholder would never be filled and the batch-queue
            # step would trip its None check.
            if request.is_prefill_chunk or req_id in (
                scheduler_output.repair_works or ()
            ):
                continue

            # The request will generate num_sampled_tokens_per_step new tokens
            # plus num_spec_tokens in this scheduling step. Diffusion has no AR
            # bonus token (num_sampled_tokens_per_step == 0) — only the canvas
            # (spec) tokens.
            cur_num_spec_tokens = len(spec_decode_tokens.get(req_id, ()))
            if (
                scheduler_output.has_structured_output_requests
                and request.use_structured_output
            ):
                pending_structured_output_tokens |= request.num_output_placeholders > 0
                structured_output_spec_decode |= cur_num_spec_tokens > 0
            request.num_output_placeholders += (
                self.num_sampled_tokens_per_step + cur_num_spec_tokens
            )
            request.num_output_placeholder_steps += 1
            # Add placeholders for the new draft/spec tokens.
            # We will update the actual spec token ids in the worker process.
            request.spec_token_ids = spec_token_placeholders

            # Set the next step index in which this request is eligible to be
            # scheduled for decode (for PP microbatching).
            request.next_decode_eligible_step = self.current_step + self.decode_stagger

        scheduler_output.pending_structured_output_tokens = (
            pending_structured_output_tokens
        )
        scheduler_output.has_structured_output_spec_decode = (
            structured_output_spec_decode
        )
