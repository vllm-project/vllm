# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Any

import numpy as np
import torch

from vllm import PoolingParams, SamplingParams
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.logger import init_logger
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.triton_utils.importing import HAS_TRITON
from vllm.utils.math_utils import cdiv
from vllm.v1.core.sched.output import (
    CachedRequestData,
    GrammarOutput,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    CrossAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import KVCacheGroup
from vllm.v1.request import Request
from vllm.v1.worker.extensible_kv_cache import (
    ensure_kv_cache_blocks,
    num_committable_kv_blocks,
)
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)


def _reserved_block_count(
    num_tokens: int,
    group: KVCacheGroup,
    *,
    vllm_config: VllmConfig,
    num_lookahead_tokens: int,
    max_model_len: int,
    max_encoder_len: int,
    dcp_world_size: int = 1,
) -> int:
    """Number of blocks the scheduler would hold for a request of `num_tokens`.

    Warmup hand-builds its `SchedulerOutput`s, so it must reserve what
    `KVCacheManager.allocate_slots` reserves: the token range plus
    `num_lookahead_tokens`, where the speculator writes the KV of its drafts.
    A DCP-sharded block holds `dcp_world_size` times its tokens.
    """
    block_size = group.block_size
    config = group.manager_config
    if issubclass(config.manager_cls, CircularBufferManager):
        # Circular caches keep one physical ring block for the request lifetime.
        return 1
    if issubclass(config.manager_cls, CrossAttentionManager):
        # Cross-attention blocks cover the encoder sequence only.
        return cdiv(max_encoder_len, block_size)
    num_speculative_blocks = 0
    if isinstance(config.params, MambaManager.Params):
        # MambaManager appends speculative running-state blocks either way;
        # with prefix caching it sizes from the uncapped, lookahead-free token
        # range.
        num_speculative_blocks = config.params.num_speculative_blocks
        if config.params.enable_prefix_caching:
            return cdiv(num_tokens, block_size) + num_speculative_blocks
    if group.dcp_sharded:
        block_size *= dcp_world_size
    num_tokens = min(num_tokens + num_lookahead_tokens, max_model_len)
    num_blocks = cdiv(num_tokens, block_size) + num_speculative_blocks
    if isinstance(config.params, MambaManager.Params):
        # MambaManager may hold more blocks than its block-table row length.
        return num_blocks
    return min(num_blocks, group.max_num_blocks_per_req(vllm_config, max_model_len))


def _warmup_token_ids(model_runner: GPUModelRunner, num_tokens: int) -> list[int]:
    """Distinct-looking prompt token ids that stay within the vocabulary, which
    can be smaller than a full-budget or full-length prompt."""
    vocab_size = model_runner.model_config.get_vocab_size()
    return [i % vocab_size for i in range(num_tokens)]


def _warmup_block_counter(
    model_runner: GPUModelRunner,
) -> Callable[[int, KVCacheGroup], int]:
    """Bind `_reserved_block_count` to `model_runner`'s reservation policy."""
    vllm_config = model_runner.vllm_config
    num_lookahead_tokens = vllm_config.num_lookahead_tokens
    max_model_len = model_runner.max_model_len
    max_encoder_len = getattr(model_runner.model_state, "max_encoder_len", 0)
    dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size

    def block_count(num_tokens: int, group: KVCacheGroup) -> int:
        return _reserved_block_count(
            num_tokens,
            group,
            vllm_config=vllm_config,
            num_lookahead_tokens=num_lookahead_tokens,
            max_model_len=max_model_len,
            max_encoder_len=max_encoder_len,
            dcp_world_size=dcp_world_size,
        )

    return block_count


def _cap_num_warmup_reqs(
    model_runner: GPUModelRunner, num_reqs: int, num_tokens_per_req: int
) -> int:
    """Limit synthetic requests to the scheduler's token budget."""
    spec_config = model_runner.speculative_config
    num_draft_slots = (
        spec_config.max_num_new_slots_for_drafting if spec_config is not None else 0
    )
    return min(
        num_reqs, model_runner.max_num_tokens // (num_tokens_per_req + num_draft_slots)
    )


def _run_step(
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any] | None,
    scheduler_output: SchedulerOutput,
) -> None:
    """Run one synthetic step and wait for the GPU to finish it.

    UvaBufferPool reuses a staging slot two writes later, which is safe in
    serving because the engine waits on each step's output. Warmup discards
    the outputs, so without this a slow GPU reads slots already overwritten.
    """
    worker_execute_model(scheduler_output)
    if worker_sample_tokens is not None:
        worker_sample_tokens(None)
    torch.accelerator.synchronize()


class _WarmupBlockIds:
    """Hands out block IDs within each KV block pool, from 1: block 0 is the
    null block. IDs wrap within the blocks warmup may address, so a request
    too large for a pool shares blocks rather than leaving it."""

    def __init__(self, model_runner: GPUModelRunner) -> None:
        kv_cache_config = model_runner.kv_cache_config
        self._pool_ids = kv_cache_config.block_pool_ids
        num_pools = max(self._pool_ids, default=0) + 1
        self._model_runner = model_runner
        self._capacities = [num_committable_kv_blocks(model_runner)] + [
            kv_cache_config.pool_num_blocks(pool_id) for pool_id in range(1, num_pools)
        ]
        self._num_allocated = [0] * num_pools

    def _blocks_per_pool(self, block_counts: Sequence[int]) -> list[int]:
        per_pool = [0] * len(self._capacities)
        for pool_id, num_blocks in zip(self._pool_ids, block_counts):
            per_pool[pool_id] += num_blocks
        return per_pool

    def num_reqs_fitting(self, block_counts: Sequence[int]) -> int:
        """Requests holding `block_counts` blocks that every pool can hold."""
        return min(
            (
                (capacity - 1) // num_blocks
                for capacity, num_blocks in zip(
                    self._capacities, self._blocks_per_pool(block_counts)
                )
                if num_blocks
            ),
            default=sys.maxsize,
        )

    def ensure(self, num_reqs: int, block_counts: Sequence[int]) -> None:
        """Commit the extensible KV cache blocks `num_reqs` requests address."""
        num_blocks = 1 + num_reqs * self._blocks_per_pool(block_counts)[0]
        ensure_kv_cache_blocks(self._model_runner, min(num_blocks, self._capacities[0]))

    def alloc(self, block_counts: Sequence[int]) -> tuple[list[int], ...]:
        block_ids = []
        for pool_id, num_blocks in zip(self._pool_ids, block_counts):
            num_usable = self._capacities[pool_id] - 1
            start = self._num_allocated[pool_id]
            self._num_allocated[pool_id] += num_blocks
            block_ids.append(
                [
                    1 + i % num_usable if num_usable else 0
                    for i in range(start, start + num_blocks)
                ]
            )
        return tuple(block_ids)


@contextmanager
def _fixed_draft_counts(model_runner: GPUModelRunner) -> Iterator[None]:
    """Verify fixed draft counts: adaptive costs are calibrated during
    capture, after the warmups."""
    adaptive_verification = model_runner.adaptive_verification
    model_runner.adaptive_verification = None
    rejection_sampler = model_runner.rejection_sampler
    adaptive_sampling = (
        rejection_sampler is not None and rejection_sampler.enable_adaptive_verification
    )
    if adaptive_sampling:
        assert rejection_sampler is not None
        rejection_sampler.enable_adaptive_verification = False
    try:
        yield
    finally:
        model_runner.adaptive_verification = adaptive_verification
        if adaptive_sampling:
            assert rejection_sampler is not None
            rejection_sampler.enable_adaptive_verification = True


def run_mixed_prefill_decode_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
    num_tokens: int,
    *,
    mixed_step_context: AbstractContextManager[object] | None = None,
    req_id_prefix: str = "_v2_mixed_warmup",
    prompt_logprobs: int | None = None,
    prefill_only_fallback: bool = False,
) -> bool:
    """Run a V2 mixed prefill+decode step through normal scheduler inputs,
    requesting prompt_logprobs on the prefill requests.

    Prefill tokens beyond what one request can hold (max_model_len - 1) are
    split across further prefill requests, up to max_num_reqs. If
    prefill_only_fallback, the prefills run alone when request slots rather
    than tokens limit them, including on a runner limited to one request.
    """
    with_decode = model_runner.max_num_reqs >= 2
    if model_runner.is_pooling_model or not (with_decode or prefill_only_fallback):
        return False

    max_prefill_len = model_runner.max_model_len - 1
    # The decode request verifies a full set of drafts, as in serving: some
    # backends allocate their largest decode workspace only to verify.
    num_spec_steps = model_runner.vllm_config.num_scheduled_spec_tokens
    decode_query_len = model_runner.decode_query_len if num_spec_steps else 1
    if with_decode and prefill_only_fallback:
        # The decode request takes a slot a further prefill could fill.
        with_decode = (
            cdiv(num_tokens - decode_query_len, max_prefill_len)
            < model_runner.max_num_reqs
        )
    num_decode_reqs = int(with_decode)
    decode_scheduled_tokens = num_decode_reqs * decode_query_len
    num_prefill_reqs = min(
        cdiv(num_tokens - decode_scheduled_tokens, max_prefill_len),
        model_runner.max_num_reqs - num_decode_reqs,
    )
    num_warmup_reqs = num_decode_reqs + num_prefill_reqs
    num_tokens = min(
        num_tokens, decode_scheduled_tokens + num_prefill_reqs * max_prefill_len
    )
    # This synthetic batch bypasses the scheduler's correction-slot reservation.
    spec_config = model_runner.speculative_config
    if spec_config is not None:
        # Keep room for the draft slots of every request.
        num_tokens = min(
            num_tokens,
            model_runner.max_num_tokens
            - num_warmup_reqs * spec_config.max_num_new_slots_for_drafting,
        )
    if num_tokens < 3:
        return False

    decode_req_id = f"{req_id_prefix}_decode_"
    decode_req_ids = [decode_req_id] if with_decode else []
    decode_prompt_len = 2
    total_prefill_len = num_tokens - decode_scheduled_tokens
    # Full-length prompts first, then the remainder.
    prefill_lens = [
        min(max_prefill_len, total_prefill_len - i)
        for i in range(0, total_prefill_len, max_prefill_len)
    ]
    decode_token_ids = _warmup_token_ids(model_runner, decode_prompt_len)

    kv_cache_groups = model_runner.kv_cache_config.kv_cache_groups
    block_count = _warmup_block_counter(model_runner)
    decode_prefill_block_counts = [
        block_count(decode_prompt_len, s) * num_decode_reqs for s in kv_cache_groups
    ]
    decode_block_counts = [
        block_count(decode_prompt_len + decode_scheduled_tokens, s) * num_decode_reqs
        for s in kv_cache_groups
    ]
    decode_block_deltas = [
        decode - prefill
        for decode, prefill in zip(decode_block_counts, decode_prefill_block_counts)
    ]
    prefill_block_counts = [
        [block_count(prefill_len, s) for s in kv_cache_groups]
        for prefill_len in prefill_lens
    ]
    blocks = _WarmupBlockIds(model_runner)

    def _required_block_counts() -> list[int]:
        return [
            sum(counts) for counts in zip(decode_block_counts, *prefill_block_counts)
        ]

    # Drop extra prefill requests the KV cache cannot hold.
    while (
        blocks.num_reqs_fitting(_required_block_counts()) < 1 and len(prefill_lens) > 1
    ):
        prefill_lens.pop()
        prefill_block_counts.pop()
    num_tokens = decode_scheduled_tokens + sum(prefill_lens)
    prefill_req_ids = [
        f"{req_id_prefix}_prefill_{i}_" for i in range(len(prefill_lens))
    ]
    required_block_counts = _required_block_counts()
    if blocks.num_reqs_fitting(required_block_counts) < 1:
        logger.warning(
            "Skipping V2 mixed prefill+decode warmup because the KV cache "
            "cannot hold its %d required warmup blocks.",
            sum(required_block_counts),
        )
        return False
    blocks.ensure(1, required_block_counts)

    sampling_params = SamplingParams(
        max_tokens=2,
        temperature=0.0,
        watermarking=False,
    )

    decode_prefill_output = SchedulerOutput.make_empty()
    decode_prefill_output.num_spec_tokens_to_schedule = (
        model_runner.vllm_config.num_scheduled_spec_tokens
    )
    decode_prefill_output.scheduled_new_reqs = [
        NewRequestData(
            req_id=decode_req_id,
            prompt_token_ids=decode_token_ids,
            mm_features=[],
            sampling_params=sampling_params,
            pooling_params=None,
            block_ids=blocks.alloc(decode_prefill_block_counts),
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=decode_token_ids,
        ),
    ]
    decode_prefill_output.num_scheduled_tokens = {
        decode_req_id: decode_prompt_len,
    }
    decode_prefill_output.total_num_scheduled_tokens = decode_prompt_len

    decode_new_blocks = blocks.alloc(decode_block_deltas)
    cached_decode_req = CachedRequestData.make_empty()
    cached_decode_req.req_ids = [decode_req_id]
    cached_decode_req.num_computed_tokens = [decode_prompt_len]
    cached_decode_req.num_output_tokens = [1]
    cached_decode_req.new_block_ids = [
        decode_new_blocks if any(decode_block_deltas) else None
    ]

    mixed_output = SchedulerOutput.make_empty()
    mixed_output.num_spec_tokens_to_schedule = (
        model_runner.vllm_config.num_scheduled_spec_tokens
    )
    if with_decode:
        mixed_output.scheduled_cached_reqs = cached_decode_req
    prefill_sampling_params = SamplingParams(
        max_tokens=2,
        temperature=0.0,
        watermarking=False,
        prompt_logprobs=prompt_logprobs,
    )
    mixed_output.scheduled_new_reqs = []
    mixed_output.num_scheduled_tokens = dict.fromkeys(
        decode_req_ids, decode_scheduled_tokens
    )
    if num_spec_steps:
        mixed_output.scheduled_spec_decode_tokens = {
            req_id: [0] * num_spec_steps for req_id in decode_req_ids
        }
    for req_id, prefill_len, block_counts in zip(
        prefill_req_ids, prefill_lens, prefill_block_counts
    ):
        prefill_token_ids = _warmup_token_ids(model_runner, prefill_len)
        mixed_output.scheduled_new_reqs.append(
            NewRequestData(
                req_id=req_id,
                prompt_token_ids=prefill_token_ids,
                mm_features=[],
                sampling_params=prefill_sampling_params,
                pooling_params=None,
                block_ids=blocks.alloc(block_counts),
                num_computed_tokens=0,
                lora_request=None,
                prefill_token_ids=prefill_token_ids,
            )
        )
        mixed_output.num_scheduled_tokens[req_id] = prefill_len
    mixed_output.total_num_scheduled_tokens = num_tokens

    cleanup_output = SchedulerOutput.make_empty()
    cleanup_output.finished_req_ids = {*decode_req_ids, *prefill_req_ids}

    context = mixed_step_context or nullcontext()
    fixed_drafts = (
        _fixed_draft_counts(model_runner) if num_spec_steps else nullcontext()
    )
    model_runner.kv_connector.set_disabled(True)
    try:
        with fixed_drafts:
            if with_decode:
                _run_step(
                    worker_execute_model, worker_sample_tokens, decode_prefill_output
                )
            with context:
                _run_step(worker_execute_model, worker_sample_tokens, mixed_output)
            _run_step(worker_execute_model, None, cleanup_output)
    finally:
        model_runner.kv_connector.set_disabled(False)
    return True


def run_context_prefill_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
    num_context_tokens: int,
    query_len: int | None = None,
) -> bool:
    """Run a prefill step over about `num_context_tokens` of cached context.

    MLA up-projects a prefix cache hit's context chunk by chunk, a transient
    that no step starting from an empty prefix reaches. The queries are kept
    short (`query_len` tokens, by default one more than a decode step's): the
    full-budget step already measured theirs.
    """
    if query_len is None:
        query_len = model_runner.decode_query_len + 1
    # Leave room for a sampled token after the prompt; and no request needs
    # more context than the step does.
    context_len = min(model_runner.max_model_len - query_len - 1, num_context_tokens)
    if model_runner.is_pooling_model or context_len <= 0:
        return False

    kv_cache_groups = model_runner.kv_cache_config.kv_cache_groups
    block_count = _warmup_block_counter(model_runner)
    block_counts = [block_count(context_len + query_len, g) for g in kv_cache_groups]
    blocks = _WarmupBlockIds(model_runner)
    num_reqs = min(
        cdiv(num_context_tokens, context_len),
        _cap_num_warmup_reqs(model_runner, model_runner.max_num_reqs, query_len),
        blocks.num_reqs_fitting(block_counts),
    )
    if num_reqs < 1:
        return False
    blocks.ensure(num_reqs, block_counts)

    req_ids = [f"_context_warmup_{i}_" for i in range(num_reqs)]
    token_ids = _warmup_token_ids(model_runner, context_len + query_len)
    sampling_params = SamplingParams(max_tokens=1, temperature=0.0)
    prefill_output = SchedulerOutput.make_empty()
    prefill_output.num_spec_tokens_to_schedule = (
        model_runner.vllm_config.num_scheduled_spec_tokens
    )
    prefill_output.scheduled_new_reqs = [
        NewRequestData(
            req_id=req_id,
            prompt_token_ids=token_ids,
            mm_features=[],
            sampling_params=sampling_params,
            pooling_params=None,
            block_ids=blocks.alloc(block_counts),
            num_computed_tokens=context_len,
            lora_request=None,
            prefill_token_ids=token_ids,
        )
        for req_id in req_ids
    ]
    prefill_output.num_scheduled_tokens = dict.fromkeys(req_ids, query_len)
    prefill_output.total_num_scheduled_tokens = num_reqs * query_len

    cleanup_output = SchedulerOutput.make_empty()
    cleanup_output.finished_req_ids = set(req_ids)

    model_runner.kv_connector.set_disabled(True)
    try:
        _run_step(worker_execute_model, worker_sample_tokens, prefill_output)
        _run_step(worker_execute_model, None, cleanup_output)
    finally:
        model_runner.kv_connector.set_disabled(False)
    return True


@contextmanager
def _measure_sizing_step(model_runner: GPUModelRunner) -> Iterator[None]:
    """Record how far a sizing step grows torch's reservation from an emptied
    cache, as serving starts once the cache is sized. Unlike the allocated
    peak, this includes fragmentation, e.g. a large per-layer workspace that
    no longer fits the segments freed around it. Allocations the step keeps
    are not counted."""
    kv_cache = model_runner.extensible_kv_cache
    if kv_cache is None:
        yield
        return
    device = model_runner.device
    kv_cache.record_transient_peak()
    gc.collect()
    torch.accelerator.empty_cache()
    torch.accelerator.reset_peak_memory_stats(device)
    stats = torch.accelerator.memory_stats(device)
    reserved_before = stats.get("reserved_bytes.all.current", 0)
    allocated_before = stats.get("allocated_bytes.all.current", 0)
    yield
    stats = kv_cache.record_transient_peak()
    left_allocated = max(
        stats.get("allocated_bytes.all.current", 0) - allocated_before, 0
    )
    kv_cache.torch_reserve_growth_bytes = max(
        kv_cache.torch_reserve_growth_bytes,
        stats.get("reserved_bytes.all.peak", 0) - reserved_before - left_allocated,
    )


@torch.inference_mode()
def run_kv_cache_sizing_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
) -> None:
    """Run the steps an extensible KV cache measures its transient reserve on.
    These size rather than compile, so they run without JIT warmup.
    """
    if model_runner.is_encoder_decoder:
        return
    # Profiling skipped attention; measure it on the largest possible step,
    # split across requests when max_model_len < max_num_batched_tokens.
    max_logprobs = model_runner.model_config.max_logprobs
    prompt_logprobs = max_logprobs if max_logprobs != 0 else None
    max_num_tokens = model_runner.scheduler_config.max_num_batched_tokens
    max_prompt_len = min(max_num_tokens, model_runner.max_model_len)
    # Prompt logprobs are computed for every token of a step that requests
    # them, so request them on a single-prompt step: on the full budget,
    # max_logprobs=-1 would reserve full-vocab logprobs for every token.
    # Without room for a second prefill request the steps would be the same.
    if (
        prompt_logprobs is not None
        and max_prompt_len < max_num_tokens
        and model_runner.max_num_reqs > 1
    ):
        run_mixed_prefill_decode_warmup(
            model_runner,
            worker_execute_model,
            worker_sample_tokens,
            max_prompt_len,
            prompt_logprobs=prompt_logprobs,
            prefill_only_fallback=True,
            mixed_step_context=_measure_sizing_step(model_runner),
        )
        prompt_logprobs = None
    run_mixed_prefill_decode_warmup(
        model_runner,
        worker_execute_model,
        worker_sample_tokens,
        max_num_tokens,
        prompt_logprobs=prompt_logprobs,
        prefill_only_fallback=True,
        mixed_step_context=_measure_sizing_step(model_runner),
    )
    if model_runner.model_config.use_mla:
        from vllm.model_executor.layers.attention.mla_attention import (
            MLACommonMetadataBuilder,
        )

        # Fill one chunked-context workspace, so the measured peak covers
        # up-projecting a prefix cache hit's context.
        workspace_size = (
            MLACommonMetadataBuilder.determine_chunked_prefill_workspace_size(
                model_runner.vllm_config
            )
        )
        with _measure_sizing_step(model_runner):
            run_context_prefill_warmup(
                model_runner, worker_execute_model, worker_sample_tokens, workspace_size
            )


# Mixed prefill+decode steps are run at every decode request count up to
# this: the counts a moderate concurrency reaches, where the decode attention
# split plan changes with each count. Above, the plan changes every few
# requests and the decode graph grid is coarser anyway.
_MIXED_DECODE_COUNT_MAX = 16
# Prompt lengths of the new request in those steps, cycled by decode count:
# both odd (not a multiple of 16), the first below the 64-token range in which
# FA4 takes its small-launch split path, the second above it.
_MIXED_PREFILL_LENS = (37, 141)
# A prefix cache hit leaves a suffix shorter than a KV block to prefill, and
# attention kernels pick variants by that query length. Lengths of the
# prefill steps run over a cached context: one in each range between a decode
# step's query and the lengths `_MIXED_PREFILL_LENS` covers.
_CACHED_SUFFIX_LENS = (3, 11, 21)
_CACHED_SUFFIX_CONTEXT_TOKENS = 256
# Spacing of the eager prefill steps above the captured sizes: one odd count
# and one multiple of 16 at the bottom, the middle and (this far below the
# token budget, leaving the drafting slots) the top of the eager range.
_EAGER_TOP_MARGIN = 64
# Eager prefill steps also run every `_EAGER_GRID_STEP` tokens above the
# captured sizes, up to `_EAGER_GRID_MAX_TOKENS`.
_EAGER_GRID_STEP = 256
_EAGER_GRID_MAX_TOKENS = 4096


def _eager_prefill_warmup_token_counts(model_runner: GPUModelRunner) -> list[int]:
    """Token counts of the eager steps `run_serving_shape_warmup` runs.

    A prefill step up to the largest captured prefill size replays a graph
    padded to a captured token count, a multiple of 16 above 16, and the
    KV-sizing step runs the whole token budget, also a multiple of 16. Triton
    specializes a kernel on each integer argument's divisibility by 16 (and
    equality to 1), and some kernels take constexprs derived from the token
    count (a tile count, say), so the first eager step above the capture range
    whose token count is no multiple of 16 compiles a new variant of every
    kernel that receives the token count, while every request waits.

    Returns, at the bottom, the middle and the top of the eager range, one
    count that is not a multiple of 16 and one that is; nothing when no
    prefill size is captured (every size compiles on first use then) or when
    the budget itself is captured.
    """
    compilation_config = model_runner.vllm_config.compilation_config
    if compilation_config.cudagraph_mode == CUDAGraphMode.NONE:
        return []
    captured = compilation_config.prefill_cudagraph_capture_token_sizes or []
    capture_max = max(captured, default=0)
    budget = model_runner.max_num_tokens
    if capture_max == 0 or capture_max + _EAGER_TOP_MARGIN >= budget:
        return []
    anchors = {
        capture_max,
        (capture_max + budget) // 2 // 16 * 16,
        (budget - _EAGER_TOP_MARGIN) // 16 * 16,
    }
    # A token-count-derived constexpr is typically rounded to a granule (a
    # tile count, say), so it changes every few hundred tokens while the
    # tiles are small: a grid covers that range.
    anchors.update(
        range(capture_max, min(budget, _EAGER_GRID_MAX_TOKENS), _EAGER_GRID_STEP)
    )
    counts = {
        count
        for anchor in anchors
        for count in (anchor + 1, anchor + 16)
        if capture_max < count < budget
    }
    return sorted(counts)


@contextmanager
def _collect_triton_compiles(names: list[str]) -> Iterator[None]:
    """Append the name of every Triton kernel compiled inside the block."""
    if not HAS_TRITON:
        yield
        return
    try:
        from triton import knobs
    except Exception:  # pragma: no cover - old Triton without knobs
        yield
        return

    previous = knobs.runtime.jit_post_compile_hook

    def on_compile(**kwargs: Any) -> Any:
        names.append(getattr(kwargs.get("fn"), "name", "<unknown>"))
        if previous is not None:
            return previous(**kwargs)
        return None

    knobs.runtime.jit_post_compile_hook = on_compile
    try:
        yield
    finally:
        knobs.runtime.jit_post_compile_hook = previous


def run_mixed_decode_count_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
    num_decode_reqs: int,
    prefill_len: int,
    *,
    num_short_decode_reqs: int = 0,
    req_id_prefix: str = "_decode_count_warmup",
) -> bool:
    """Run one mixed step of `num_decode_reqs` decoding requests, each
    verifying a full set of drafts except the first `num_short_decode_reqs`,
    which carry one token and no drafts, beside one new `prefill_len`-token
    request, after a step that admits the decoding requests.

    A uniform decode batch replays the decode graph of the next captured
    request count, so its kernels only ever run at captured counts. A mixed
    batch runs its attention eagerly at its exact decode count: the split
    plan and the decode token count are new compile keys of the split-combine
    kernels whenever that count is not captured, and a request the drafter
    proposed nothing for makes the decode token count no multiple of 16.
    """
    if model_runner.is_pooling_model or model_runner.is_encoder_decoder:
        return False
    num_spec_steps = model_runner.vllm_config.num_scheduled_spec_tokens
    decode_query_len = model_runner.decode_query_len if num_spec_steps else 1
    num_decode_reqs = min(
        num_decode_reqs,
        _cap_num_warmup_reqs(
            model_runner, model_runner.max_num_reqs - 1, decode_query_len
        ),
    )
    if num_decode_reqs < 1:
        return False
    num_short_decode_reqs = min(max(num_short_decode_reqs, 0), num_decode_reqs)
    prefill_len = min(prefill_len, model_runner.max_model_len - 1)
    spec_config = model_runner.speculative_config
    draft_slots = (
        spec_config.max_num_new_slots_for_drafting if spec_config is not None else 0
    )
    decode_tokens = [
        1 if i < num_short_decode_reqs else decode_query_len
        for i in range(num_decode_reqs)
    ]
    num_tokens = sum(decode_tokens) + prefill_len
    if num_tokens + (num_decode_reqs + 1) * draft_slots > model_runner.max_num_tokens:
        return False

    decode_prompt_len = 2
    kv_cache_groups = model_runner.kv_cache_config.kv_cache_groups
    block_count = _warmup_block_counter(model_runner)
    decode_prefill_block_counts = [
        block_count(decode_prompt_len, g) for g in kv_cache_groups
    ]
    decode_block_counts = [
        block_count(decode_prompt_len + decode_query_len, g) for g in kv_cache_groups
    ]
    decode_block_deltas = [
        decode - prefill
        for decode, prefill in zip(decode_block_counts, decode_prefill_block_counts)
    ]
    prefill_block_counts = [block_count(prefill_len, g) for g in kv_cache_groups]
    required_blocks = num_decode_reqs * sum(decode_block_counts) + sum(
        prefill_block_counts
    )
    num_blocks = num_committable_kv_blocks(model_runner)
    if num_blocks <= required_blocks:
        logger.warning(
            "Skipping the %d-decode mixed warmup because only %d KV blocks are "
            "available for %d required warmup blocks.",
            num_decode_reqs,
            num_blocks,
            required_blocks,
        )
        return False
    ensure_kv_cache_blocks(model_runner, 1 + required_blocks)

    next_block_id = 1

    def _alloc_blocks(num_blocks: int) -> list[int]:
        nonlocal next_block_id
        return list(range(next_block_id, next_block_id := next_block_id + num_blocks))

    sampling_params = SamplingParams(max_tokens=2, temperature=0.0, watermarking=False)
    decode_req_ids = [f"{req_id_prefix}_decode_{i}_" for i in range(num_decode_reqs)]
    prefill_req_id = f"{req_id_prefix}_prefill_"
    decode_token_ids = _warmup_token_ids(model_runner, decode_prompt_len)

    admit_output = SchedulerOutput.make_empty()
    admit_output.num_spec_tokens_to_schedule = num_spec_steps
    admit_output.scheduled_new_reqs = [
        NewRequestData(
            req_id=req_id,
            prompt_token_ids=decode_token_ids,
            mm_features=[],
            sampling_params=sampling_params,
            pooling_params=None,
            block_ids=tuple(_alloc_blocks(n) for n in decode_prefill_block_counts),
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=decode_token_ids,
        )
        for req_id in decode_req_ids
    ]
    admit_output.num_scheduled_tokens = dict.fromkeys(decode_req_ids, decode_prompt_len)
    admit_output.total_num_scheduled_tokens = decode_prompt_len * num_decode_reqs

    cached_decode_reqs = CachedRequestData.make_empty()
    cached_decode_reqs.req_ids = list(decode_req_ids)
    cached_decode_reqs.num_computed_tokens = [decode_prompt_len] * num_decode_reqs
    cached_decode_reqs.num_output_tokens = [1] * num_decode_reqs
    cached_decode_reqs.new_block_ids = [
        tuple(_alloc_blocks(n) for n in decode_block_deltas)
        if any(decode_block_deltas)
        else None
        for _ in decode_req_ids
    ]
    prefill_token_ids = _warmup_token_ids(model_runner, prefill_len)
    mixed_output = SchedulerOutput.make_empty()
    mixed_output.num_spec_tokens_to_schedule = num_spec_steps
    mixed_output.scheduled_cached_reqs = cached_decode_reqs
    mixed_output.scheduled_new_reqs = [
        NewRequestData(
            req_id=prefill_req_id,
            prompt_token_ids=prefill_token_ids,
            mm_features=[],
            sampling_params=sampling_params,
            pooling_params=None,
            block_ids=tuple(_alloc_blocks(n) for n in prefill_block_counts),
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=prefill_token_ids,
        )
    ]
    mixed_output.num_scheduled_tokens = dict(zip(decode_req_ids, decode_tokens))
    mixed_output.num_scheduled_tokens[prefill_req_id] = prefill_len
    if num_spec_steps:
        mixed_output.scheduled_spec_decode_tokens = {
            req_id: [0] * num_spec_steps
            for req_id, tokens in zip(decode_req_ids, decode_tokens)
            if tokens == decode_query_len
        }
    mixed_output.total_num_scheduled_tokens = num_tokens

    cleanup_output = SchedulerOutput.make_empty()
    cleanup_output.finished_req_ids = {*decode_req_ids, prefill_req_id}

    model_runner.kv_connector.set_disabled(True)
    try:
        with _fixed_draft_counts(model_runner):
            try:
                _run_step(worker_execute_model, worker_sample_tokens, admit_output)
                _run_step(worker_execute_model, worker_sample_tokens, mixed_output)
            finally:
                _run_step(worker_execute_model, None, cleanup_output)
    finally:
        model_runner.kv_connector.set_disabled(False)
    return True


@torch.inference_mode()
def run_serving_shape_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
) -> None:
    """Compile the kernel variants of batch shapes that serving reaches but
    neither the other warmup steps nor CUDA graph capture run, so that they
    do not compile during inference: mixed prefill+decode steps at every
    decode request count up to `_MIXED_DECODE_COUNT_MAX`, and eager prefill
    steps above the largest captured prefill size, at token counts that are
    and are not multiples of 16 (`_eager_prefill_warmup_token_counts`), and
    the short prefills that follow a prefix cache hit (`_CACHED_SUFFIX_LENS`).

    Only the compiled kernels outlive these steps. A failure is logged and
    serving goes on; the kernels then compile on first use, as before.
    """
    if (
        model_runner.is_pooling_model
        or model_runner.is_encoder_decoder
        or model_runner.vllm_config.is_mm_encoder_only
    ):
        return
    start = time.perf_counter()
    ran: list[str] = []
    compiled: list[str] = []
    try:
        with _collect_triton_compiles(compiled):
            max_count = min(_MIXED_DECODE_COUNT_MAX, model_runner.max_num_reqs - 1)
            decode_query_len = model_runner.decode_query_len
            for count in range(1, max_count + 1):
                prefill_len = _MIXED_PREFILL_LENS[count % len(_MIXED_PREFILL_LENS)]
                if run_mixed_decode_count_warmup(
                    model_runner,
                    worker_execute_model,
                    worker_sample_tokens,
                    count,
                    prefill_len,
                ):
                    ran.append(f"{count}d+{prefill_len}p")
                # The same count with one request the drafter proposed
                # nothing for: the decode token count leaves the %16 class.
                if (
                    count >= 2
                    and (count * decode_query_len) % 16 == 0
                    and run_mixed_decode_count_warmup(
                        model_runner,
                        worker_execute_model,
                        worker_sample_tokens,
                        count,
                        prefill_len,
                        num_short_decode_reqs=1,
                    )
                ):
                    ran.append(f"{count}d(1 short)+{prefill_len}p")
            for count in _eager_prefill_warmup_token_counts(model_runner):
                if run_mixed_prefill_decode_warmup(
                    model_runner,
                    worker_execute_model,
                    worker_sample_tokens,
                    count,
                    req_id_prefix="_eager_prefill_warmup",
                    prefill_only_fallback=True,
                ):
                    ran.append(f"eager{count}")
            for suffix_len in _CACHED_SUFFIX_LENS:
                if run_context_prefill_warmup(
                    model_runner,
                    worker_execute_model,
                    worker_sample_tokens,
                    _CACHED_SUFFIX_CONTEXT_TOKENS,
                    query_len=suffix_len,
                ):
                    ran.append(f"cached+{suffix_len}p")
    except Exception:
        logger.exception(
            "Serving-shape warmup failed after %d steps (%s); serving goes on "
            "and the remaining kernel variants compile on first use.",
            len(ran),
            ", ".join(ran),
        )
    finally:
        if model_runner.speculator is not None:
            try:
                model_runner.speculator.reset_state()
            except Exception:
                logger.exception("Could not reset the speculator after warmup.")
    logger.info(
        "Serving-shape warmup ran %d steps (%s) in %.1f s, compiling %d Triton "
        "kernel variants%s.",
        len(ran),
        ", ".join(ran),
        time.perf_counter() - start,
        len(compiled),
        ": " + ", ".join(sorted(set(compiled))) if compiled else "",
    )


@torch.inference_mode()
def warmup_kernels(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
) -> None:
    """Run scheduler-realistic prefill and decode steps to JIT compile kernels.

    We must call the provided worker's execute_model for pipeline parallel
    coordination.
    """
    with _fixed_draft_counts(model_runner):
        _warmup_kernels(model_runner, worker_execute_model, worker_sample_tokens)
        # All PP ranks must run the same forwards to match sends and receives.
        if model_runner.speculative_config is not None:
            # Greedy batches skip logits processing, so rejection kernels
            # also see model-dtype logits instead of FP32.
            _warmup_kernels(
                model_runner, worker_execute_model, worker_sample_tokens, greedy=True
            )
    adaptive_verification = model_runner.adaptive_verification
    if adaptive_verification is not None:
        adaptive_verification.warmup_budget_kernel()
    acceptance_estimator = getattr(
        model_runner.speculator, "acceptance_estimator", None
    )
    if acceptance_estimator is not None:
        acceptance_estimator.warmup()


def _warmup_kernels(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
    greedy: bool = False,
) -> None:
    if model_runner.vllm_config.is_mm_encoder_only:
        return

    num_spec_steps = model_runner.vllm_config.num_scheduled_spec_tokens
    decode_query_len = model_runner.decode_query_len
    # Use decode_query_len + 1 tokens so the prefill batch's per-request query
    # length exceeds decode_query_len, preventing it from being misclassified as
    # a uniform decode batch.
    prompt_len = decode_query_len + 1
    prompt_token_ids = list(range(prompt_len))
    # Upper bound on the decode steps built in `decode_steps` below.
    num_decode_steps = 1
    if not model_runner.is_pooling_model:
        num_decode_steps = 5 if num_spec_steps > 0 else 3
    # Size the block allocation for the worst case: every request advancing
    # decode_query_len tokens on every decode step.
    decode_len = prompt_len + num_decode_steps * decode_query_len

    kv_cache_groups = model_runner.kv_cache_config.kv_cache_groups

    # Encoder-decoder models: give each warmup request a dummy encoder input so
    # cross-attention warms up over a realistic, non-empty key sequence.
    # The dummy mm_feature is registered in the encoder cache and only its encoder
    # length is read (not the inputs themselves); the encoder itself is not scheduled.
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

    # Compute per-request block counts for each KV cache group.
    block_count = _warmup_block_counter(model_runner)
    prefill_block_counts = [block_count(prompt_len, s) for s in kv_cache_groups]
    decode_block_counts = [block_count(decode_len, s) for s in kv_cache_groups]
    blocks = _WarmupBlockIds(model_runner)

    num_reqs = _cap_num_warmup_reqs(
        model_runner,
        model_runner.scheduler_config.max_num_seqs,
        max(prompt_len, decode_query_len),
    )
    block_tables = getattr(model_runner, "block_tables", None)
    null_blocks = block_tables is not None and (
        block_tables.redirect_writes_to_null_block
    )
    if any(decode_block_counts) and not null_blocks:
        # Encoder-only models allocate no KV blocks, so this cap doesn't apply.
        num_reqs = min(num_reqs, max(1, blocks.num_reqs_fitting(decode_block_counts)))
        blocks.ensure(num_reqs, decode_block_counts)

    req_ids = [f"_warmup_{i}_" for i in range(num_reqs)]

    # SamplingParams exercising all sampling features.
    if model_runner.is_pooling_model:
        sampling_params = None
        pooling_task = model_runner.model_config.get_pooling_task(
            model_runner.get_supported_tasks()
        )
        pooling_params = PoolingParams(task=pooling_task)
        pooling_params.verify(model_runner.model_config)
    else:
        sampling_params = (
            SamplingParams(temperature=0)
            if greedy
            else SamplingParams.for_sampler_warmup()
        )
        pooling_params = None

    # The KV-block zeroing kernel is driven by the scheduler's
    # new_block_ids_to_zero, so none of the steps below reach it.
    if model_runner.kv_block_zeroer is not None:
        model_runner.kv_block_zeroer.warmup(model_runner.kv_cache_config.num_blocks)

    # Step 1: Prefill all requests with 1 + decode_query_len prompt tokens each.
    new_reqs = [
        NewRequestData.from_request(
            Request(
                req_ids[i],
                prompt_token_ids,
                sampling_params,
                pooling_params,
                mm_features=warmup_mm_features,
            ),
            block_ids=blocks.alloc(prefill_block_counts),
            prefill_token_ids=prompt_token_ids,
        )
        for i in range(num_reqs)
    ]

    prefill_output = SchedulerOutput.make_empty()
    prefill_output.num_spec_tokens_to_schedule = num_spec_steps
    prefill_output.scheduled_new_reqs = new_reqs
    prefill_output.num_scheduled_tokens = {rid: prompt_len for rid in req_ids}
    prefill_output.total_num_scheduled_tokens = prompt_len * num_reqs

    # Disable KV connector for warmup run.
    model_runner.kv_connector.set_disabled(True)
    worker_execute_model(prefill_output)

    if not model_runner.is_pooling_model:
        # Warm up sampler and perform a decode step for non-pooling models.

        grammar_output = None
        if model_runner.is_last_pp_rank:
            # Build a GrammarOutput to exercise the structured output bitmask
            # kernel during the prefill step.
            vocab_size = model_runner.model_config.get_vocab_size()
            bitmask_width = (vocab_size + 31) // 32
            grammar_bitmask = np.full(
                (len(req_ids) * model_runner.decode_query_len, bitmask_width),
                fill_value=-1,
                dtype=np.int32,
            )
            grammar_output = GrammarOutput(
                structured_output_request_ids=req_ids, grammar_bitmask=grammar_bitmask
            )

        worker_sample_tokens(grammar_output)

        # Per-request state carried across the decode steps.
        req_computed = [prompt_len] * num_reqs
        req_blocks = [list(prefill_block_counts) for _ in range(num_reqs)]

        def _run_decode_step(indices: list[int], spec_flags: list[bool]) -> None:
            """Decode `indices`, spec-decoding the ones flagged in `spec_flags`."""
            cached_req_data = CachedRequestData.make_empty()
            cached_req_data.req_ids = [req_ids[i] for i in indices]
            cached_req_data.num_computed_tokens = [req_computed[i] for i in indices]
            cached_req_data.num_output_tokens = [1] * len(indices)
            cached_req_data.new_block_ids = []

            step_num_scheduled_tokens: dict[str, int] = {}
            step_spec_tokens: dict[str, list[int]] = {}
            for i, use_spec in zip(indices, spec_flags):
                num_tokens = decode_query_len if use_spec else 1
                after = req_computed[i] + num_tokens
                deltas = [
                    block_count(after, spec) - held
                    for spec, held in zip(kv_cache_groups, req_blocks[i])
                ]
                cached_req_data.new_block_ids.append(
                    blocks.alloc(deltas) if any(deltas) else None
                )
                req_blocks[i] = [
                    held + delta for held, delta in zip(req_blocks[i], deltas)
                ]
                step_num_scheduled_tokens[req_ids[i]] = num_tokens
                if use_spec:
                    step_spec_tokens[req_ids[i]] = [0] * num_spec_steps

            decode_output = SchedulerOutput.make_empty()
            decode_output.num_spec_tokens_to_schedule = num_spec_steps
            decode_output.scheduled_cached_reqs = cached_req_data
            decode_output.num_scheduled_tokens = step_num_scheduled_tokens
            decode_output.scheduled_spec_decode_tokens = step_spec_tokens
            decode_output.total_num_scheduled_tokens = sum(
                step_num_scheduled_tokens.values()
            )

            worker_execute_model(decode_output)
            worker_sample_tokens(None)

            for i, use_spec in zip(indices, spec_flags):
                req_computed[i] += decode_query_len if use_spec else 1

        all_indices = list(range(num_reqs))
        use_spec_decode = num_spec_steps > 0

        # Decode steps to warm, as (request indices, per-request spec flag).
        # Under spec decoding the scheduler drops requests the drafter proposed
        # nothing for, so warm each batch shape with and without draft tokens.
        decode_steps: list[tuple[list[int], list[bool]]] = [
            (all_indices, [use_spec_decode] * num_reqs),
        ]
        if num_reqs >= 2:
            # Mixed spec / non-spec: GDN and KDA reclassify the non-spec decode
            # as a prefill and split the batch into spec/non-spec token indices.
            decode_steps.append(([0, 1], [use_spec_decode, False]))
            if use_spec_decode:
                # Exercise the model paths that split a batch by whether each
                # request received draft tokens.
                decode_steps.append(([0, 1], [False, False]))
        if num_reqs > 1:
            decode_steps.append(([0], [use_spec_decode]))
            if use_spec_decode:
                decode_steps.append(([0], [False]))
        elif use_spec_decode:
            decode_steps.append(([0], [False]))

        for step_indices, step_spec_flags in decode_steps:
            _run_decode_step(step_indices, step_spec_flags)

    # Clean up - process finish_req_ids.
    cleanup_output = SchedulerOutput.make_empty()
    cleanup_output.finished_req_ids = set(req_ids)
    worker_execute_model(cleanup_output)
    if model_runner.speculator is not None:
        # Reset state for drafters that learn across requests.
        model_runner.speculator.reset_state()
    model_runner.kv_connector.set_disabled(False)
    if model_runner.kv_block_zeroer is not None:
        model_runner.kv_block_zeroer.zero_block_ids([0])
    torch.accelerator.synchronize()
