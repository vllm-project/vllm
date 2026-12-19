# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Return ready outputs while the same thread submits a long CC prefill."""

from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING

from vllm.platforms import current_platform
from vllm.v1.core.sched.output import SchedulerOutput

if TYPE_CHECKING:
    from vllm.v1.engine.core import EngineCoreProc

_INACTIVE = nullcontext()


def can_publish_early(core: "EngineCoreProc") -> bool:
    config = core.vllm_config
    if not (
        config.compilation_config.use_breakable_cudagraph
        and core.async_scheduling
        and core.batch_queue_size == 2
    ):
        return False

    from vllm.v1.executor.uniproc_executor import UniProcExecutor

    return (
        config.parallel_config.world_size == 1
        and config.parallel_config.data_parallel_size == 1
        and config.speculative_config is None
        and config.kv_transfer_config is None
        and config.ec_transfer_config is None
        and not core.is_pooling_model
        and not core.is_mm_encoder_only
        and isinstance(core.model_executor, UniProcExecutor)
        and current_platform.is_confidential_compute()
    )


def _complete_prefill(step: SchedulerOutput) -> bool:
    tokens = step.num_scheduled_tokens
    cached = step.scheduled_cached_reqs
    # Async output counts include placeholders. Zero is a prompt continuation
    # even when only one token remains.
    return (
        bool(step.scheduled_new_reqs)
        and not step.has_structured_output_requests
        and not step.pending_structured_output_tokens
        and not step.preempted_req_ids
        and 0 not in cached.num_output_tokens
        and all(tokens[rid] == 1 for rid in cached.req_ids)
        and all(
            req.num_computed_tokens + tokens[req.req_id] == req.prompt_len
            and len(req.prefill_token_ids) == req.prompt_len
            and not req.replay_start
            for req in step.scheduled_new_reqs
        )
    )


def is_independent_prefill_pair(prev: SchedulerOutput, step: SchedulerOutput) -> bool:
    # A can decode in the next step, but the new prompts must be distinct.
    return (
        _complete_prefill(prev)
        and _complete_prefill(step)
        and all(
            r.req_id not in prev.num_scheduled_tokens for r in step.scheduled_new_reqs
        )
    )


def during_prefill(
    batch_queue: deque[tuple[Future, SchedulerOutput, Future]],
    step: SchedulerOutput,
    on_ready: Callable[[], None] | None,
) -> AbstractContextManager[None]:
    if on_ready is None or not batch_queue or not step.scheduled_new_reqs:
        return _INACTIVE

    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from vllm.v1.executor.uniproc_executor import AsyncOutputFuture
    from vllm.v1.worker.gpu.async_utils import AsyncOutput

    future, prev, _ = batch_queue[-1]
    if (
        not isinstance(future, AsyncOutputFuture)
        or not isinstance(future.async_output, AsyncOutput)
        or future.async_output.pending_aux_output is not None
        or not is_independent_prefill_pair(prev, step)
    ):
        return _INACTIVE

    # Under CC, query() also checks the pending D2H worker copies.
    return BreakableCUDAGraphCapture.on_ready_during_replay(
        future.async_output.copy_event.query, on_ready
    )
