# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm import PoolingParams, SamplingParams
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.v1.core.sched.output import (
    CachedRequestData,
    GrammarOutput,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.request import Request
from vllm.v1.worker.utils import allocate_warmup_blocks, warmup_kv_cache_manager

if TYPE_CHECKING:
    from vllm.v1.worker.cpu.standalone_model_runner import StandaloneCPUModelRunner


@torch.inference_mode()
def warmup_kernels(
    model_runner: "StandaloneCPUModelRunner",
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
) -> None:
    if model_runner.vllm_config.is_mm_encoder_only:
        return

    decode_query_len = model_runner.decode_query_len
    prompt_len = decode_query_len + 1
    prompt_token_ids = list(range(prompt_len))
    num_decode_steps = 1 if model_runner.is_pooling_model else 3
    decode_len = prompt_len + num_decode_steps * decode_query_len

    max_encoder_len = getattr(model_runner.model_state, "max_encoder_len", 0)
    warmup_mm_features: list[MultiModalFeatureSpec] = []
    if model_runner.is_encoder_decoder and max_encoder_len:
        warmup_mm_features = [
            MultiModalFeatureSpec(
                data=None,
                modality="",
                identifier="_warmup_encoder",
                mm_position=PlaceholderRange(offset=0, length=max_encoder_len),
            )
        ]

    num_reqs = min(
        model_runner.scheduler_config.max_num_seqs,
        model_runner.scheduler_config.max_num_batched_tokens
        // max(prompt_len, decode_query_len),
    )

    if model_runner.is_pooling_model:
        sampling_params = None
        pooling_task = model_runner.model_config.get_pooling_task(
            model_runner.get_supported_tasks()
        )
        pooling_params = PoolingParams(task=pooling_task)
        pooling_params.verify(model_runner.model_config)
    else:
        sampling_params = SamplingParams.for_sampler_warmup()
        pooling_params = None

    kv_cache_manager = warmup_kv_cache_manager(
        model_runner, model_runner.kv_cache_config.num_blocks
    )
    # The requests that fit in the worst case: every one of them advancing
    # decode_query_len tokens on every decode step.
    requests: list[Request] = []
    for i in range(num_reqs):
        request = Request(
            f"_warmup_{i}_",
            prompt_token_ids,
            sampling_params,
            pooling_params,
            mm_features=warmup_mm_features,
        )
        if (
            allocate_warmup_blocks(model_runner, kv_cache_manager, request, decode_len)
            is None
        ):
            break
        requests.append(request)
    if not requests:
        return
    for request in requests:
        kv_cache_manager.free(request)
    num_reqs = len(requests)
    req_ids = [request.request_id for request in requests]

    if model_runner.kv_block_zeroer is not None:
        model_runner.kv_block_zeroer.warmup(model_runner.kv_cache_config.num_blocks)

    new_reqs = []
    for request in requests:
        allocate_warmup_blocks(model_runner, kv_cache_manager, request, prompt_len)
        new_reqs.append(
            NewRequestData.from_request(
                request,
                block_ids=kv_cache_manager.get_block_ids(request.request_id),
                prefill_token_ids=prompt_token_ids,
            )
        )
        request.num_computed_tokens = prompt_len

    prefill_output = SchedulerOutput.make_empty()
    prefill_output.scheduled_new_reqs = new_reqs
    prefill_output.num_scheduled_tokens = {req_id: prompt_len for req_id in req_ids}
    prefill_output.total_num_scheduled_tokens = prompt_len * num_reqs

    model_runner.kv_connector.set_disabled(True)
    try:
        worker_execute_model(prefill_output)

        if not model_runner.is_pooling_model:
            grammar_output = None
            if model_runner.is_last_pp_rank:
                vocab_size = model_runner.model_config.get_vocab_size()
                bitmask_width = (vocab_size + 31) // 32
                grammar_output = GrammarOutput(
                    structured_output_request_ids=req_ids,
                    grammar_bitmask=np.full(
                        (len(req_ids) * decode_query_len, bitmask_width),
                        fill_value=-1,
                        dtype=np.int32,
                    ),
                )
            worker_sample_tokens(grammar_output)

            def _run_decode_step(indices: list[int]) -> None:
                cached_req_data = CachedRequestData.make_empty()
                num_scheduled_tokens: dict[str, int] = {}
                for i in indices:
                    request = requests[i]
                    new_blocks = allocate_warmup_blocks(
                        model_runner, kv_cache_manager, request, 1
                    )
                    if new_blocks is None:
                        continue
                    cached_req_data.req_ids.append(req_ids[i])
                    cached_req_data.num_computed_tokens.append(
                        request.num_computed_tokens
                    )
                    cached_req_data.num_output_tokens.append(1)
                    cached_req_data.new_block_ids.append(
                        new_blocks.get_block_ids(allow_none=True)
                    )
                    request.num_computed_tokens += 1
                    num_scheduled_tokens[req_ids[i]] = 1
                if not num_scheduled_tokens:
                    return

                decode_output = SchedulerOutput.make_empty()
                decode_output.scheduled_cached_reqs = cached_req_data
                decode_output.num_scheduled_tokens = num_scheduled_tokens
                decode_output.total_num_scheduled_tokens = len(num_scheduled_tokens)
                worker_execute_model(decode_output)
                worker_sample_tokens(None)

            all_indices = list(range(num_reqs))
            _run_decode_step(all_indices)
            if num_reqs > 1:
                _run_decode_step([0])

        cleanup_output = SchedulerOutput.make_empty()
        cleanup_output.finished_req_ids = set(req_ids)
        worker_execute_model(cleanup_output)
    finally:
        model_runner.kv_connector.set_disabled(False)

    if model_runner.kv_block_zeroer is not None:
        model_runner.kv_block_zeroer.warmup(model_runner.kv_cache_config.num_blocks)
