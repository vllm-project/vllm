# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
import sys
from collections.abc import Callable, Generator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Any

import numpy as np
import torch

from vllm import PoolingParams, SamplingParams
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.platforms import current_platform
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


def _num_draft_slots(model_runner: GPUModelRunner) -> int:
    """Token budget the scheduler reserves per request for drafting."""
    spec_config = model_runner.speculative_config
    return spec_config.max_num_new_slots_for_drafting if spec_config is not None else 0


def _cap_num_warmup_reqs(
    model_runner: GPUModelRunner, num_reqs: int, num_tokens_per_req: int
) -> int:
    """Limit synthetic requests to the scheduler's token budget."""
    return min(
        num_reqs,
        model_runner.max_num_tokens
        // (num_tokens_per_req + _num_draft_slots(model_runner)),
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
    too large for a pool shares blocks rather than leaving it.

    A slot-packed group (`KVCacheGroup.blocks_per_pool_block` S > 1, e.g. a
    draft's small blocks packed into block-outermost rows) addresses slot `j`
    in pool block `j // S`, as the scheduler's `SlotBlockPool` does: each
    `alloc` of its blocks takes whole pool blocks, `cdiv(count, S)` of them,
    and hands out the slots inside them. Block counts summed over several
    `alloc` calls are charged per call (`pool_slot_counts`)."""

    def __init__(self, model_runner: GPUModelRunner) -> None:
        kv_cache_config = model_runner.kv_cache_config
        self._pool_ids = kv_cache_config.block_pool_ids
        self._slots = [
            max(1, group.blocks_per_pool_block)
            for group in kv_cache_config.kv_cache_groups
        ]
        num_pools = max(self._pool_ids, default=0) + 1
        self._model_runner = model_runner
        self._capacities = [num_committable_kv_blocks(model_runner)] + [
            kv_cache_config.pool_num_blocks(pool_id) for pool_id in range(1, num_pools)
        ]
        self._num_allocated = [0] * num_pools

    def _blocks_per_pool(self, block_counts: Sequence[int]) -> list[int]:
        per_pool = [0] * len(self._capacities)
        for pool_id, num_blocks, slots in zip(
            self._pool_ids, block_counts, self._slots
        ):
            per_pool[pool_id] += cdiv(num_blocks, slots)
        return per_pool

    def pool_slot_counts(self, block_counts: Sequence[int]) -> list[int]:
        """`block_counts` of one `alloc` call rounded up to whole pool blocks
        (in blocks): summed over calls, they charge each call's pool blocks."""
        return [cdiv(n, s) * s for n, s in zip(block_counts, self._slots)]

    def grown_slot_counts(
        self, start: Sequence[int], end: Sequence[int]
    ) -> list[int]:
        """Upper bound, in blocks, of a request allocated `start` blocks and
        then grown to `end` by `alloc` calls of the deltas: each nonzero delta
        of a slot-packed group takes at least one pool block."""
        return [
            cdiv(a, s) * s + (b - a) * s if s > 1 else b
            for a, b, s in zip(start, end, self._slots)
        ]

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

    def num_used_device_blocks(self) -> int:
        """Device-pool block IDs handed out so far, plus the null block: IDs
        0 .. n - 1 cover every device block warmup wrote."""
        num_usable = self._capacities[0] - 1
        return 1 + min(self._num_allocated[0], max(num_usable, 0))

    def alloc(self, block_counts: Sequence[int]) -> tuple[list[int], ...]:
        block_ids = []
        for pool_id, num_blocks, slots in zip(
            self._pool_ids, block_counts, self._slots
        ):
            num_usable = self._capacities[pool_id] - 1
            start = self._num_allocated[pool_id]
            self._num_allocated[pool_id] += cdiv(num_blocks, slots)
            block_ids.append(
                [
                    (1 + (start + j // slots) % num_usable) * slots + j % slots
                    if num_usable
                    else 0
                    for j in range(num_blocks)
                ]
            )
        return tuple(block_ids)


@contextmanager
def _fixed_draft_counts(model_runner: GPUModelRunner) -> Generator[None]:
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


def _pack_prefill_lens(num_tokens: int, num_prompts: int, max_len: int) -> list[int]:
    """Lengths of `num_prompts` prompts of at least one token each, the rest of
    `num_tokens` filling the first ones up to `max_len` each."""
    num_extra = num_tokens - num_prompts
    return [
        1 + min(max_len - 1, max(num_extra - i * (max_len - 1), 0))
        for i in range(num_prompts)
    ]
def _zero_warmup_blocks(
    model_runner: GPUModelRunner, blocks: "_WarmupBlockIds | _ServingBlocks"
) -> None:
    """Re-zero every device block a warmup wrote, the null block included.

    Warmup steps bypass the scheduler, so the blocks they fill are never
    recorded for zeroing. Normal allocations zero them on reuse, but a block
    an async KV load fills skips that zeroing, and the pages the load does not
    write would keep the dummy KV and Mamba states (e.g. BF16 bytes that read
    as FP8 NaN in attention). Only the device pool (pool 0) is zeroed: the
    zeroer addresses device layers only.
    """
    if model_runner.kv_block_zeroer is not None:
        model_runner.kv_block_zeroer.zero_block_ids(
            list(range(blocks.num_used_device_blocks()))
        )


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
    spread_prefills: bool = False,
) -> bool:
    """Run a V2 mixed prefill+decode step through normal scheduler inputs,
    requesting prompt_logprobs on the prefill requests.

    Prefill tokens beyond what one request can hold (max_model_len - 1) are
    split across further prefill requests, up to max_num_reqs. If
    spread_prefills, as many prefill requests as the scheduler would admit
    hold a token each and the rest of the tokens fill the first ones; the step
    is skipped unless that is more requests than num_tokens splits into. If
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
    num_draft_slots = _num_draft_slots(model_runner)
    if spread_prefills:
        num_requested = _cap_num_warmup_reqs(model_runner, model_runner.max_num_reqs, 1)
        if num_requested <= cdiv(num_tokens, max_prefill_len):
            return False
    else:
        num_requested = cdiv(num_tokens - decode_query_len, max_prefill_len)
    if with_decode and prefill_only_fallback:
        # The decode request takes a slot a further prefill could fill.
        with_decode = num_requested < model_runner.max_num_reqs
    num_decode_reqs = int(with_decode)
    decode_scheduled_tokens = num_decode_reqs * decode_query_len
    max_prefill_reqs = model_runner.max_num_reqs - num_decode_reqs
    if spread_prefills:
        # As the scheduler admits them: a token and its draft slots each.
        num_prefill_reqs = min(
            (
                model_runner.max_num_tokens
                - num_decode_reqs * (decode_query_len + num_draft_slots)
            )
            // (1 + num_draft_slots),
            max_prefill_reqs,
        )
    else:
        num_prefill_reqs = min(
            cdiv(num_tokens - decode_scheduled_tokens, max_prefill_len),
            max_prefill_reqs,
        )
    num_warmup_reqs = num_decode_reqs + num_prefill_reqs
    num_tokens = min(
        num_tokens, decode_scheduled_tokens + num_prefill_reqs * max_prefill_len
    )
    # This synthetic batch bypasses the scheduler's correction-slot reservation.
    if model_runner.speculative_config is not None:
        # Keep room for the draft slots of every request.
        num_tokens = min(
            num_tokens,
            model_runner.max_num_tokens - num_warmup_reqs * num_draft_slots,
        )
    if num_tokens < 3:
        return False

    decode_req_id = f"{req_id_prefix}_decode_"
    decode_req_ids = [decode_req_id] if with_decode else []
    decode_prompt_len = 2
    total_prefill_len = num_tokens - decode_scheduled_tokens
    if not spread_prefills:
        # The draft slots may have trimmed the tokens to fewer prompts.
        num_prefill_reqs = cdiv(total_prefill_len, max_prefill_len)
    # Full-length prompts first, then the remainder.
    prefill_lens = _pack_prefill_lens(
        total_prefill_len, num_prefill_reqs, max_prefill_len
    )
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
        # One `alloc` per list (slot-packed groups take whole pool blocks).
        return [
            sum(counts)
            for counts in zip(
                *map(
                    blocks.pool_slot_counts,
                    [decode_prefill_block_counts, decode_block_deltas]
                    + prefill_block_counts,
                )
            )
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
    _zero_warmup_blocks(model_runner, blocks)
    return True


def run_context_prefill_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
    num_context_tokens: int,
) -> bool:
    """Run a prefill step over about `num_context_tokens` of cached context.

    MLA up-projects a prefix cache hit's context chunk by chunk, a transient
    that no step starting from an empty prefix reaches. The queries are kept
    short: the full-budget step already measured theirs.
    """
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
    _zero_warmup_blocks(model_runner, blocks)
    return True


@contextmanager
def _measure_sizing_step(model_runner: GPUModelRunner) -> Generator[None]:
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
    # The step above holds the fewest prompts. Per-sequence or per-chunk
    # state (linear attention, SSMs) peaks with a prompt in every slot.
    run_mixed_prefill_decode_warmup(
        model_runner,
        worker_execute_model,
        worker_sample_tokens,
        max_num_tokens,
        prefill_only_fallback=True,
        spread_prefills=True,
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
        # A request takes its prefill blocks, then the decode deltas.
        grown_block_counts = blocks.grown_slot_counts(
            prefill_block_counts, decode_block_counts
        )
        num_reqs = min(num_reqs, max(1, blocks.num_reqs_fitting(grown_block_counts)))
        blocks.ensure(num_reqs, grown_block_counts)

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
    # Block 0 (the null block) included.
    _zero_warmup_blocks(model_runner, blocks)
    torch.accelerator.synchronize()


# ---------------------------------------------------------------------------
# Serving-shape warmup (`KernelConfig.serving_shape_warmup`)
# ---------------------------------------------------------------------------
#
# The steps above warm short prompts and decode batches. A serving step also
# mixes full-budget prompt chunks with spec-decode rows: a chunk long enough
# for sparse-attention top-k, a continuation chunk over a long context, a
# prefix-cache hit (or P/D KV load) whose few new tokens attend a long context,
# per-request sampling mixes, and, under DP, ranks that pad to each other's
# token counts. Those steps take paths (collectives beyond a direct workspace,
# top-k candidate packing, FP32-logit sampling, ...) that otherwise first
# JIT-compile in the serving loop and stall it. These steps run them at
# startup through the real step path, and an optional last step set with
# different shapes verifies that nothing compiles any more.


def _draft_slots(model_runner: GPUModelRunner) -> int:
    """Extra input slots per request the drafter takes (see
    `_cap_num_warmup_reqs`)."""
    spec_config = model_runner.speculative_config
    return spec_config.max_num_new_slots_for_drafting if spec_config is not None else 0


def _serving_sampling_params() -> tuple[SamplingParams, ...]:
    """Per-request sampling mixes of a serving step (round-robin)."""
    common: dict[str, Any] = dict(max_tokens=64, watermarking=False)
    return (
        # Greedy: model-dtype logits, no fused sampler for the batch.
        SamplingParams(temperature=0.0, **common),
        # Logits processing: FP32 logits into the Gumbel sampler.
        SamplingParams(
            temperature=0.8,
            repetition_penalty=1.1,
            frequency_penalty=0.1,
            **common,
        ),
        # Temperature only: model-dtype logits, temperature in the sampler.
        SamplingParams(temperature=0.8, **common),
        # Top-k / top-p.
        SamplingParams(temperature=0.8, top_p=0.95, top_k=50, **common),
    )


def _serving_step_shapes(
    model_runner: GPUModelRunner, variant: int, max_decodes: int | None = None
) -> tuple[int, int, int, int, int] | None:
    """(decode requests, first chunk, second chunk, cache-hit context, cache-hit
    new tokens) of serving-shape step set `variant`.

    Variant 0 fills the token budget with the same shapes on every rank;
    later variants shrink the decode batch and chunks by rank-dependent odd
    amounts, so DP ranks pad to each other's token counts and alignments,
    batch-size buckets and row counts differ from variant 0. `max_decodes`
    caps the decode batch before that shrink (`_serving_decode_cap`: the
    largest batch whose KV blocks the server has).
    """
    budget = model_runner.scheduler_config.max_num_batched_tokens
    query_len = model_runner.decode_query_len
    slots = _draft_slots(model_runner)
    max_model_len = model_runner.max_model_len
    lookahead = model_runner.vllm_config.num_lookahead_tokens
    dp_rank = model_runner.vllm_config.parallel_config.data_parallel_rank
    shift = 0 if variant == 0 else variant * 7 + (dp_rank % 4) * 3 + 1

    # Two requests (the long prompt and the cache hit) besides the decodes.
    num_decodes = min(
        model_runner.max_num_reqs - 2, (budget // 2) // (query_len + slots)
    )
    if max_decodes is not None:
        num_decodes = min(num_decodes, max_decodes)
    num_decodes -= min(num_decodes - 1, shift // 2) if num_decodes > 1 else 0
    if num_decodes < 1:
        return None
    hit_new = 1 if variant == 0 else query_len + 1 + shift % 5
    free = budget - num_decodes * (query_len + slots) - hit_new - 2 * slots
    longest = max_model_len - lookahead - 1
    first = min(free, longest // 2) - shift
    second = min(free, longest - first) - 2 * shift
    hit_context = min(first, longest - hit_new)
    if min(first, second, hit_context) < 1:
        return None
    return num_decodes, first, second, hit_context, hit_new


def _serving_ladder_shapes(
    model_runner: GPUModelRunner,
) -> list[tuple[int, int, int, int, int, int]]:
    """Step sets for the token counts between decode batches and the
    budget-filling sets: serving steps of 2^k + 1 and 3 * 2^(k - 1) tokens
    (65 up to the token budget), three counts per set: a single-sequence
    prefill of the decode request's prompt (step 1), one spec-decode row + a
    prompt chunk (step 2), one spec-decode row + the next chunk + a one-token
    cache hit (step 3). Kernels that pick a tile, a split or a specialization
    by token or sequence count compile here, not in the first small mixed
    serving step. Shapes are the same on every rank; see
    `run_serving_shape_warmup` for the tuple. No sets when a step cannot hold
    three requests (`max_num_seqs` below 3): each set runs the decode request,
    the prompt and the cache hit together.
    """
    if model_runner.max_num_reqs < 3:
        return []
    slots = _draft_slots(model_runner)
    budget = model_runner.scheduler_config.max_num_batched_tokens
    max_count = budget - 3 * slots
    query_len = model_runner.decode_query_len
    longest = (
        model_runner.max_model_len - model_runner.vllm_config.num_lookahead_tokens - 1
    )
    counts = sorted(
        {
            c
            for k in range(6, budget.bit_length())
            for c in (2**k + 1, 3 << (k - 1))
            if query_len + 2 <= c <= max_count
        }
    )
    sets = []
    for i in range(0, len(counts), 3):
        t1, t2, t3 = (counts[i : i + 3] + counts[-1:] * 2)[:3]
        first, second = t2 - query_len, t3 - query_len - 1
        if min(first, second) >= 1 and first + second <= longest:
            sets.append((1, first, second, first, 1, t1))
    return sets


class _ServingBlocks:
    """Block ids of a hand-built serving-shape step set, counted per KV cache
    group as the scheduler reserves them (`_reserved_block_count`); block 0
    (the null block) is never handed out.

    A slot-packed group (`blocks_per_pool_block` S > 1) addresses slot `j` in
    pool block `j // S` and takes pool blocks on demand, so its blocks cost
    `cdiv(count, S)` pool blocks: `num_blocks` (the cost against the KV pool)
    and `alloc` (each request's group takes whole pool blocks from one cursor
    and its block ids are the slots inside them) use that one rule."""

    def __init__(self, model_runner: GPUModelRunner) -> None:
        self._count = _warmup_block_counter(model_runner)
        self.groups = model_runner.kv_cache_config.kv_cache_groups
        self.slots = [max(1, group.blocks_per_pool_block) for group in self.groups]
        self.next_block_id = 1

    def counts(self, num_tokens: int) -> list[int]:
        return [self._count(num_tokens, group) for group in self.groups]

    def num_blocks(self, num_tokens: int) -> int:
        """Pool blocks a request of `num_tokens` tokens takes."""
        return sum(cdiv(n, s) for n, s in zip(self.counts(num_tokens), self.slots))

    def alloc(self, num_tokens: int) -> tuple[list[int], ...]:
        block_ids = []
        for n, s in zip(self.counts(num_tokens), self.slots):
            first = self.next_block_id * s
            block_ids.append(list(range(first, first + n)))
            self.next_block_id += cdiv(n, s)
        return tuple(block_ids)

    def num_used_device_blocks(self) -> int:
        """Pool blocks handed out so far, plus the null block (as
        `_WarmupBlockIds.num_used_device_blocks`)."""
        return self.next_block_id


def _serving_step_blocks(
    model_runner: GPUModelRunner, shapes: tuple[int, int, int, int, int]
) -> tuple[int, int]:
    """(KV blocks a serving-shape step set holds, blocks per decode request),
    as `run_serving_shape_warmup` allocates them."""
    num_decodes, first, second, hit_context, hit_new = shapes
    query_len = model_runner.decode_query_len
    decode_len = query_len + 1 + 2 * query_len
    blocks = _ServingBlocks(model_runner)
    per_decode = blocks.num_blocks(decode_len)
    required = (
        num_decodes * per_decode
        + blocks.num_blocks(first + second)
        + blocks.num_blocks(hit_context + hit_new)
    )
    return required, per_decode


def _serving_decode_cap(model_runner: GPUModelRunner) -> int | None:
    """The largest decode batch whose serving-shape steps fit the KV blocks
    warmup may address (block 0 is the null block), or None when the full
    batch fits. A decode server's KV pool can hold fewer per-request blocks
    than `max_num_seqs` warmup requests need: the steps then run a smaller
    batch rather than not at all. Same on every rank
    (`num_committable_kv_blocks` is)."""
    available = num_committable_kv_blocks(model_runner) - 1
    cap: int | None = None
    while True:
        shapes = _serving_step_shapes(model_runner, 0, cap)
        if shapes is None:
            return cap
        required, per_decode = _serving_step_blocks(model_runner, shapes)
        if required <= available:
            if cap is not None:
                logger.info(
                    "Serving-shape warmup: %d decode requests fit the %d KV "
                    "blocks (%d needed, %d per decode request).",
                    shapes[0],
                    available,
                    required,
                    per_decode,
                )
            return cap
        num_decodes = shapes[0]
        cap = num_decodes - max(1, cdiv(required - available, max(per_decode, 1)))
        if cap < 1:
            raise RuntimeError(
                "Serving-shape warmup cannot fit one decode request with its "
                f"prompt chunks in the {available} KV blocks the server has "
                f"({required} needed with {num_decodes} decode requests); the "
                "warmup verification would not run."
            )


def run_serving_shape_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
    variant: int,
    ladder: tuple[int, int, int, int, int, int] | None = None,
    num_decodes: int | None = None,
) -> bool:
    """Run one serving-shape step set (see `_serving_step_shapes`).

    Steps: (1) prefill the decode requests; (2) spec-decode rows + the first
    chunk of a long prompt; (3) spec-decode rows + the prompt's last chunk
    over the first one + a new request with a long cached context and a few
    new tokens. Returns False when the token budget or max_model_len leaves no
    room for the shapes; the decode batch is sized to the KV blocks.
    `ladder`: explicit (decode requests, first chunk, second chunk, cache-hit
    context, cache-hit new tokens, decode prompt length) of a
    `_serving_ladder_shapes` set instead of the variant's shapes.
    `num_decodes`: run variant 0's chunks with this many decode requests (at
    most variant 0's; see `_serving_residue_decode_counts`).
    """
    if (
        model_runner.is_pooling_model
        or model_runner.vllm_config.is_mm_encoder_only
        or model_runner.is_encoder_decoder
    ):
        return False
    query_len = model_runner.decode_query_len
    prompt_len = query_len + 1
    shapes: tuple[int, int, int, int, int] | None
    if ladder is not None:
        prompt_len = ladder[5]
        shapes = (ladder[0], ladder[1], ladder[2], ladder[3], ladder[4])
    elif num_decodes is not None:
        base = _serving_step_shapes(model_runner, 0, _serving_decode_cap(model_runner))
        assert base is None or 1 <= num_decodes <= base[0]
        shapes = None if base is None else (num_decodes, *base[1:])
    else:
        shapes = _serving_step_shapes(
            model_runner, variant, _serving_decode_cap(model_runner)
        )
    if shapes is None:
        logger.warning(
            "Skipping serving-shape warmup %d: the token budget (%d) or "
            "max_model_len (%d) leaves no room for its steps.",
            variant,
            model_runner.scheduler_config.max_num_batched_tokens,
            model_runner.max_model_len,
        )
        return False
    num_decodes, first, second, hit_context, hit_new = shapes
    num_spec = model_runner.vllm_config.num_scheduled_spec_tokens
    decode_len = prompt_len + 2 * query_len
    long_len = first + second
    hit_len = hit_context + hit_new

    blocks = _ServingBlocks(model_runner)
    required = (
        num_decodes * blocks.num_blocks(decode_len)
        + blocks.num_blocks(long_len)
        + blocks.num_blocks(hit_len)
    )
    num_blocks = num_committable_kv_blocks(model_runner)
    if num_blocks <= required:
        # _serving_decode_cap sized the batch to the pool and the ladder sets
        # run one decode request: never skip silently.
        raise RuntimeError(
            f"Serving-shape warmup {variant}: {required} KV blocks needed, "
            f"{num_blocks} available after sizing the decode batch to the pool."
        )
    ensure_kv_cache_blocks(model_runner, 1 + required)

    params = _serving_sampling_params()
    vocab = model_runner.model_config.get_vocab_size()

    def token_ids(n: int, seed: int) -> list[int]:
        return [(seed * 7919 + i * 31) % (vocab - 1) + 1 for i in range(n)]

    prefix = f"_serving_warmup_{variant}"
    decode_ids = [f"{prefix}_d{i}_" for i in range(num_decodes)]
    long_id, hit_id = f"{prefix}_long_", f"{prefix}_hit_"
    long_tokens = token_ids(long_len, 1)
    hit_tokens = token_ids(hit_len, 2)

    def new_req(
        req_id: str,
        tokens: list[int],
        sampling_params: SamplingParams,
        num_tokens_for_blocks: int,
        num_computed: int = 0,
    ) -> NewRequestData:
        return NewRequestData(
            req_id=req_id,
            prompt_token_ids=tokens,
            mm_features=[],
            sampling_params=sampling_params,
            pooling_params=None,
            block_ids=blocks.alloc(num_tokens_for_blocks),
            num_computed_tokens=num_computed,
            lora_request=None,
            prefill_token_ids=tokens,
        )

    def output(
        new_reqs: list[NewRequestData],
        cached_ids: list[str],
        cached_computed: list[int],
        cached_outputs: list[int],
        scheduled: dict[str, int],
    ) -> SchedulerOutput:
        out = SchedulerOutput.make_empty()
        out.num_spec_tokens_to_schedule = num_spec
        out.scheduled_new_reqs = new_reqs
        cached = CachedRequestData.make_empty()
        cached.req_ids = cached_ids
        cached.num_computed_tokens = cached_computed
        cached.num_output_tokens = cached_outputs
        cached.new_block_ids = [None] * len(cached_ids)
        out.scheduled_cached_reqs = cached
        out.num_scheduled_tokens = scheduled
        if num_spec > 0:
            out.scheduled_spec_decode_tokens = {
                rid: [0] * num_spec for rid in cached_ids if rid in decode_ids
            }
        out.total_num_scheduled_tokens = sum(scheduled.values())
        return out

    # Variant 1 is homogeneous (every request processes its logits, none is
    # greedy: FP32 logits, unfused sampling); the others mix all four.
    if variant == 1:
        params = (params[1],) * len(params)
    rotation = variant % len(params)
    decode_params = [params[(i + rotation) % len(params)] for i in range(num_decodes)]
    # Step 1: the decode requests' prompts (all blocks reserved up front).
    step1 = output(
        [
            new_req(rid, token_ids(prompt_len, 10 + i), decode_params[i], decode_len)
            for i, rid in enumerate(decode_ids)
        ],
        [],
        [],
        [],
        {rid: prompt_len for rid in decode_ids},
    )
    decode_tokens = query_len if num_spec > 0 else 1
    # Step 2: spec-decode rows + the long prompt's first chunk.
    step2_sched = {rid: decode_tokens for rid in decode_ids}
    step2_sched[long_id] = first
    step2 = output(
        [new_req(long_id, long_tokens, params[(1 + rotation) % len(params)], long_len)],
        list(decode_ids),
        [prompt_len] * num_decodes,
        [1] * num_decodes,
        step2_sched,
    )
    # Step 3: spec-decode rows + the long prompt's last chunk over its first
    # chunk + a cache hit (long context, few new tokens).
    step3_sched = {rid: decode_tokens for rid in decode_ids}
    step3_sched[long_id] = second
    step3_sched[hit_id] = hit_new
    step3 = output(
        [
            new_req(
                hit_id,
                hit_tokens,
                params[(2 + rotation) % len(params)],
                hit_len,
                num_computed=hit_context,
            )
        ],
        [*decode_ids, long_id],
        [prompt_len + decode_tokens] * num_decodes + [first],
        [2] * num_decodes + [0],
        step3_sched,
    )
    cleanup = SchedulerOutput.make_empty()
    cleanup.finished_req_ids = {*decode_ids, long_id, hit_id}

    logger.info(
        "Serving-shape warmup %d: %d decode rows x %d tokens, prompt chunks "
        "%d + %d, cache hit %d + %d tokens.",
        variant,
        num_decodes,
        decode_tokens,
        first,
        second,
        hit_context,
        hit_new,
    )
    model_runner.kv_connector.set_disabled(True)
    try:
        for step in (step1, step2, step3):
            _run_step(worker_execute_model, worker_sample_tokens, step)
        _run_step(worker_execute_model, None, cleanup)
    finally:
        model_runner.kv_connector.set_disabled(False)
    speculator = getattr(model_runner, "speculator", None)
    if speculator is not None:
        # Reset state for drafters that learn across requests.
        speculator.reset_state()
    _zero_warmup_blocks(model_runner, blocks)
    return True


# Serving-shape step sets run to compile (ladder sets use the variants after).
NUM_SERVING_WARMUP_VARIANTS = 2
# Variant ids of the residue step sets (`_serving_residue_decode_counts`),
# clear of the variants above and of the ladder sets.
RESIDUE_SERVING_WARMUP_VARIANT = 64
# Triton specializes every integer kernel argument on divisibility by 16.
_TRITON_INT_DIVISIBILITY = 16


def _serving_residue_decode_counts(model_runner: GPUModelRunner) -> list[int]:
    """Decode batch sizes, below variant 0's, of the extra compile step sets.

    Triton compiles one binary per class of each integer argument: equal to
    1 (a constexpr), divisible by 16, or neither. A kernel launched with the
    spec-decode row count (the conv1d update's `batch`, RecoverSSM's
    `num_eager`) or the token count it implies (rows x query_len) so has one
    binary per (rows == 1, rows % 16 == 0, rows * query_len % 16 == 0)
    class. The variants pick their row counts from the token budget, the
    KV-block cap and the DP rank, so which classes they compile depends on
    `max_num_batched_tokens`, `max_num_seqs`, the pool and the rank, and a
    class they miss compiles at its first serving step (on lockstep DP ranks,
    a stall of every rank).

    The classes to cover are those of every row count a serving step can
    schedule (1 up to `min(max_num_seqs, max_num_batched_tokens //
    query_len)`). Each class variant 0 misses gets the largest count of that
    class at or below variant 0's batch (the largest the KV blocks fit), so
    every rank runs the same steps whatever its shift. A class only reachable
    above that batch is logged (its first serving step would compile).
    """
    shapes = _serving_step_shapes(model_runner, 0, _serving_decode_cap(model_runner))
    if shapes is None:
        return []
    num_decodes = shapes[0]
    query_len = model_runner.decode_query_len
    d = _TRITON_INT_DIVISIBILITY

    def residue_class(rows: int) -> tuple[bool, bool, bool]:
        return rows == 1, rows % d == 0, rows * query_len % d == 0

    max_rows = min(
        model_runner.max_num_reqs,
        model_runner.scheduler_config.max_num_batched_tokens // query_len,
    )
    # Past 1, the class of a count repeats with period d, so 1..d + 1 hold
    # every class of [1, max_rows].
    served = {residue_class(r) for r in range(1, min(max_rows, d + 1) + 1)}
    seen = {residue_class(num_decodes)}
    counts = []
    for rows in range(num_decodes - 1, 0, -1):
        cls = residue_class(rows)
        if cls in served and cls not in seen:
            seen.add(cls)
            counts.append(rows)
    missing = served - seen
    if missing:
        logger.warning(
            "Serving-shape warmup: row-count classes %s (rows == 1, rows %% %d "
            "== 0, rows x %d %% %d == 0) are reachable up to %d rows but not "
            "within the %d decode requests the KV blocks fit; their first "
            "serving step compiles.",
            sorted(missing),
            d,
            query_len,
            d,
            max_rows,
            num_decodes,
        )
    return counts


@torch.inference_mode()
def serving_shape_warmup_kernels(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
) -> None:
    """`KernelConfig.serving_shape_warmup`: the ladder sets and the serving-shape
    sets. Fixed draft counts, as `warmup_kernels` (adaptive verification is
    calibrated during capture, after this). Must run on every PP and DP rank (it
    goes through the worker's execute_model)."""
    if not current_platform.is_cuda_alike():
        return
    with _fixed_draft_counts(model_runner):
        serving_ladder_warmup(model_runner, worker_execute_model, worker_sample_tokens)
        serving_shape_warmup(model_runner, worker_execute_model, worker_sample_tokens)


def serving_ladder_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
) -> None:
    """Run the `_serving_ladder_shapes` step sets (small serving steps)."""
    for i, shapes in enumerate(_serving_ladder_shapes(model_runner)):
        run_serving_shape_warmup(
            model_runner,
            worker_execute_model,
            worker_sample_tokens,
            NUM_SERVING_WARMUP_VARIANTS + 1 + i,
            ladder=shapes,
        )


def serving_shape_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
) -> None:
    """Compile what serving steps launch (the serving-shape step sets)."""
    for variant in range(NUM_SERVING_WARMUP_VARIANTS):
        run_serving_shape_warmup(
            model_runner, worker_execute_model, worker_sample_tokens, variant
        )
    # Every Triton class of the decode row count (the same sets on every rank).
    for i, num_decodes in enumerate(_serving_residue_decode_counts(model_runner)):
        run_serving_shape_warmup(
            model_runner,
            worker_execute_model,
            worker_sample_tokens,
            RESIDUE_SERVING_WARMUP_VARIANT + i,
            num_decodes=num_decodes,
        )
