# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from vllm.utils.math_utils import cdiv
from vllm.v1.worker.gpu.input_batch import InputBatch, expand_idx_mapping
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import get_max_chunk_logits

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner


def _verification_batch_shape(
    device: torch.device,
    query_len: int,
    max_num_reqs: int,
    input_budget: int,
    draft_slots: int,
    logit_budget: int,
) -> tuple[int, int]:
    # CPU sizes the KV cache from RSS and retains temporary logits in that RSS.
    if device.type == "cpu" or query_len <= 1:
        return 0, 0
    # Each request needs its verification rows plus any drafter input slots.
    full, tail = divmod(input_budget, query_len + draft_slots)
    num_logits = min(
        max_num_reqs * query_len,
        full * query_len + max(0, tail - draft_slots),
        logit_budget,
    )
    num_reqs = cdiv(num_logits, query_len)
    return (num_reqs, num_logits) if num_logits > num_reqs else (0, 0)


def profile_rejection_sampling(
    runner: "GPUModelRunner", hidden_states: torch.Tensor, num_reqs: int
) -> None:
    """Measure multi-row verification before the KV cache is sized."""
    rejection_sampler = runner.rejection_sampler
    spec = runner.speculative_config
    if rejection_sampler is None or spec is None:
        return

    query_len = min(
        runner.vllm_config.num_scheduled_spec_tokens + 1, runner.max_model_len
    )
    logit_budget = (
        runner.scheduler_config.max_num_scheduled_tokens or runner.max_num_tokens
    )
    if rejection_sampler.enable_adaptive_verification:
        logit_budget = min(logit_budget, get_max_chunk_logits(runner.vocab_size))
    num_reqs, num_logits = _verification_batch_shape(
        hidden_states.device,
        query_len,
        num_reqs,
        runner.max_num_tokens,
        spec.max_num_new_slots_for_drafting,
        logit_budget,
    )
    if not num_reqs:
        return

    batch = InputBatch.make_dummy(
        num_reqs, num_logits, runner.input_buffers, max_query_len=query_len
    )
    # Every query token has a logit row for draft verification.
    expanded_idx_mapping, expanded_local_pos = expand_idx_mapping(
        batch.idx_mapping, num_logits, batch.query_start_loc, query_len
    )
    batch.positions.copy_(expanded_local_pos)
    batch = replace(
        batch,
        expanded_idx_mapping=expanded_idx_mapping,
        expanded_local_pos=expanded_local_pos,
        num_draft_tokens=num_logits - num_reqs,
        num_draft_tokens_per_req=batch.num_scheduled_tokens - 1,
        logits_indices=torch.arange(num_logits, device=batch.input_ids.device),
        cu_num_logits=batch.query_start_loc,
        cu_num_logits_np=batch.query_start_loc_np,
    )
    # A draft-model prefill can leave fewer hidden rows than verification needs.
    if num_logits > hidden_states.shape[0]:
        hidden_states = hidden_states[:1].expand(num_logits, *hidden_states.shape[1:])
    with runner.maybe_dummy_run_with_lora(
        runner.lora_config,
        num_scheduled_tokens=batch.num_scheduled_tokens,
        num_sampled_tokens=batch.num_scheduled_tokens,
        num_active_loras=runner.lora_config.max_loras if runner.lora_config else 0,
    ):
        runner.sample(hidden_states, batch, None)
