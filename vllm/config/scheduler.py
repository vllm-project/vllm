# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from dataclasses import InitVar
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self, cast

from pydantic import Field, field_validator

from vllm.config.utils import CompileFactors, config, get_compile_factors
from vllm.logger import init_logger
from vllm.utils.import_utils import resolve_obj_by_qualname

if TYPE_CHECKING:
    from vllm.config.speculative import SpeculativeConfig
    from vllm.v1.core.sched.interface import SchedulerInterface

logger = init_logger(__name__)

RunnerType = Literal["generate", "pooling", "draft"]
SchedulerPolicy = Literal["fcfs", "priority"]


@config
class SchedulerConfig:
    """Scheduler configuration."""

    max_model_len: InitVar[int]
    """Maximum length of a sequence (including prompt and generated text).

    Note: This is stored in the ModelConfig, and is used only here to
    provide fallbacks and validate other attributes."""

    is_encoder_decoder: InitVar[bool]
    """True if the model is an encoder-decoder model.

    Note: This is stored in the ModelConfig, and is used only here to
    disable chunked prefill and prefix caching for encoder-decoder models.
    """

    DEFAULT_MAX_NUM_BATCHED_TOKENS: ClassVar[int] = 2048
    DEFAULT_MAX_NUM_BATCHED_TOKENS_FOR_BATCHED_DP: ClassVar[int] = 256
    DEFAULT_MAX_NUM_SEQS: ClassVar[int] = 128

    runner_type: RunnerType = "generate"
    """The runner type to launch for the model."""

    max_num_batched_tokens: int = Field(default=DEFAULT_MAX_NUM_BATCHED_TOKENS, ge=1)
    """Maximum number of tokens that can be processed in a single iteration.

    The default value here is mainly for convenience when testing.
    In real usage, this should be set in `EngineArgs.create_engine_config`.
    """

    max_num_scheduled_tokens: int | None = Field(default=None, ge=1)
    """Maximum number of tokens that the scheduler may issue in a single iteration.
    
    This is usually equal to max_num_batched_tokens, but can be smaller in cases
    when the model might append tokens into the batch (such as speculative decoding).
    Defaults to max_num_batched_tokens."""

    max_num_seqs: int = Field(default=DEFAULT_MAX_NUM_SEQS, ge=1)
    """Maximum number of sequences to be processed in a single iteration.

    The default value here is mainly for convenience when testing.
    In real usage, this should be set in `EngineArgs.create_engine_config`.
    """

    max_num_active_seqs: int | None = Field(default=None, ge=1)
    """Maximum number of requests the scheduler admits into RUNNING.

    `max_num_seqs` sizes the model runner (per-request buffers and CUDA
    graph capture) and is also the default admission limit. Setting this
    lowers only the number of requests that may occupy RUNNING, so decode
    batches stay smaller without shrinking runner or graph capacity. Must
    be `<= max_num_seqs`. `None` (default) keeps current behavior.
    """

    max_num_inflight_kv_loads: int | None = Field(default=None, ge=1)
    """Maximum number of requests holding KV blocks for an async KV connector
    load (e.g. a P/D NIXL pull) before they run: loads in progress, or finished
    and waiting for a running slot.

    Setting it also lets requests the connector may load asynchronously
    (`KVConnectorBase_V1.may_load_async`, by default P/D remote-prefill
    requests) start their loads while the running batch is full, so they are
    ready when a slot frees. `None` (default) keeps current behavior: no cap,
    and loads start only when a running slot is free.
    """

    max_async_kv_loads_per_step: int | None = Field(default=None, ge=1)
    """Maximum number of async KV connector loads (e.g. a P/D NIXL pull) that
    start in one scheduling step. Each start allocates KV blocks for the whole
    prompt on the main thread, and with data parallelism every rank waits for the
    slowest step. `max_num_inflight_kv_loads` bounds how many loads are held;
    this bounds how fast they start. `None` (default) means no limit.

    Requests identified by the connector as async loads wait separately, so
    this limit does not block ordinary waiting requests. Starting loads while
    the running batch is full still requires `max_num_inflight_kv_loads`.

    **Experimental**: this option may be changed or removed in a future release.
    """

    long_prefill_token_threshold: int = Field(default=0, ge=0)
    """For chunked prefill, a request is considered long if the prompt is
    longer than this number of tokens. 0 disables the cap (default).
    Ignored when chunked prefill is disabled.

    The cap is not applied when the request is the only one in the batch,
    since there is no other request for it to starve."""

    long_prefill_token_threshold_adaptive: bool = Field(default=False)
    """Floor the effective long prefill token threshold at a fair share of
    the token budget: max_num_batched_tokens divided by the number of
    queued and running requests. Only applies when
    long_prefill_token_threshold is nonzero."""

    long_prefill_token_threshold_computable_only: bool = Field(default=False)
    """Count only the requests a step can compute when deciding whether the
    long prefill token threshold applies and when sizing its adaptive fair
    share: waiting requests whose KV connector lookup is still in flight, or
    whose KV load has not finished, starve nobody and do not shrink the cap.
    Only applies when long_prefill_token_threshold is nonzero."""

    prefill_context_cost_c0: int = Field(default=0, ge=0)
    """Size prompt chunks by an estimated cost instead of by tokens; 0 disables
    (default).

    The value is the context length at which a prefill token's context-bound
    work (for example a sparse-attention indexer that scores every cached
    token) costs as much as the rest of its work. A chunk of n tokens after c
    computed ones costs n * (1 + (c + n / 2) / prefill_context_cost_c0) token
    units, and a step may spend the cost of a max_num_batched_tokens chunk
    after prefill_context_cost_ref_len tokens, so chunks on long contexts take
    fewer tokens. A step's first request always progresses. Decode rows are
    charged to the budget but never cut by it."""

    prefill_context_cost_ref_len: int = Field(default=0, ge=0)
    """Context length at which a full max_num_batched_tokens chunk fits one
    step's cost budget (see prefill_context_cost_c0)."""

    prefill_long_prompt_last_tokens: int = Field(default=0, ge=0)
    """Schedule the prompt chunks of running requests with more than this many
    prompt tokens left after the step's other work: the other running requests
    and the waiting queue's admissions go first, and the long prompts take the
    token budget they leave, oldest first, one chunk each up to the budget
    (long_prefill_token_threshold does not cut them). Uses prompt sizes only.
    0 disables (default). Requests with encoder inputs keep their place."""

    prefill_long_prompt_last_max_reqs: int = Field(default=4, ge=1)
    """With prefill_long_prompt_last_tokens: at most this many long prompts
    (the ones that became long prompts first) are moved behind the step's
    other work; any others keep their place in the running order."""

    dp_prefill_balance: Literal["off", "pullup", "step_cap", "time_cap"] = "off"
    """DP prefill lockstep balancing for data-parallel MoE engines: the DP
    ranks of an EP group wait for each other in every MoE layer, so a step
    costs its busiest rank's work. Any value but "off" (default) adds one
    small CPU all-reduce per engine step over the engine DP group, in which
    every rank reports the tokens it scheduled and the prompt tokens it has
    left. The levels are cumulative:

    - "pullup": a rank lighter than the step's busiest rank lets its running
      prompt chunks that long_prefill_token_threshold cut take up to the
      difference, in scheduling order (no request gets fewer tokens than
      without it, and the waiting queue is untouched). Needs
      long_prefill_token_threshold > 0 to have chunks to pull up.
    - "step_cap": also cap the token budget of the next steps at the group's
      outstanding prompt tokens per rank (rounded up to 128, floored at the
      largest CUDA-graph capture size), so a lightly loaded group runs short
      steps; the cap lifts once the group is saturated.
    - "time_cap": also size every rank's prompt chunks by step time: the next
      steps' cost budget (the prefill_context_cost_c0 chunk cost, which must
      be set) is the cost of the step token cap at the group's
      demand-weighted mean context. It replaces the static
      prefill_context_cost_ref_len budget once the first exchange has run.

    Has no effect without data parallelism or with elastic EP. Uses prompt
    lengths and cached context only."""

    prefill_time_cap: bool = False
    """Shorthand for dp_prefill_balance="time_cap"."""

    pp_microbatch_min_tokens: int = Field(default=4096, ge=0)
    """Pipeline parallelism only. Size prefill chunks at the uncached prefill
    backlog / pp_size, but not below this value, so they fill every stage.
    0 disables."""

    max_num_queued_reqs: int | None = Field(default=None, ge=0)
    """Maximum number of requests that can be in-flight (waiting or running)
    at the same time, or None for no limit. When the limit is reached, new
    requests are rejected with HTTP 503 so the client can retry on another
    instance. This bounds vLLM's otherwise unbounded request queue and is
    primarily a coarse capacity valve.

    Unlike `max_num_seqs`, which applies per data-parallel rank, this
    limit is enforced in the API server process and counts in-flight
    requests across all DP ranks it routes to. Size it as roughly
    `data_parallel_size * max_num_seqs` plus the desired queue depth if
    it should not bind before per-rank admission does."""

    max_num_queued_tokens: int | None = Field(default=None, ge=0)
    """Maximum total prompt tokens of requests currently in the prefill
    phase, or None for no limit. When the limit is reached, new requests
    are rejected with HTTP 503.

    This is a TTFT QoS mechanism: by setting it to
    `target_TTFT * prefill_throughput` you reject requests when the
    prefill backlog would exceed the latency target.  In a disaggregated
    prefill-decode setup this maps directly to the prefill pool's
    capacity.

    Like `max_num_queued_reqs`, this limit is enforced in the API
    server process and covers the prefill backlog across all DP ranks it
    routes to, so `prefill_throughput` in the formula above is the
    aggregate throughput of the deployment.

    Note: the count is conservative.  A partially prefilled request
    still contributes its full `prompt_len` until it transitions out
    of the prefill phase, because the scheduler's per-iteration
    `num_computed_tokens` progress is not propagated to the API
    server process during prefill (`EngineCoreOutput` is only
    emitted once the request starts producing tokens).  Similarly,
    prefix-cache hits (`num_cached_tokens`) are only known to the
    OutputProcessor after prefill completes.  This overestimates the
    real backlog, causing earlier rejection than strictly necessary
    — the safe direction for QoS.  The impact is limited to long
    prompts under chunked prefill; short prompts that prefill in a
    single iteration are unaffected."""

    enable_chunked_prefill: bool = True
    """If True, prefill requests can be chunked based
    on the remaining `max_num_batched_tokens`.

    The default value here is mainly for convenience when testing.
    In real usage, this should be set in `EngineArgs.create_engine_config`.
    """

    is_multimodal_model: bool = False
    """True if the model is multimodal."""

    # TODO (ywang96): Make this configurable.
    max_num_encoder_input_tokens: int = Field(init=False)
    """Multimodal encoder compute budget, only used in V1.

    NOTE: This is not currently configurable. It will be overridden by
    max_num_batched_tokens in case max multimodal embedding size is larger."""

    encoder_cache_size: int | None = Field(default=None, ge=1)
    """Multimodal encoder cache size in tokens, only used in V1, or None to
    derive it from `max_num_batched_tokens`.

    This is a *capacity*: how many tokens of encoder output may stay resident,
    including across requests, so a later request reusing the same image can skip
    the encoder. It is unrelated to how much encoder work one step may do
    (`max_num_encoder_input_tokens`), and deriving it from a per-step batch budget
    caps cross-request reuse at `max_num_batched_tokens / tokens_per_item` items.
    Size it as `in_flight_items * tokens_per_item` when a workload sends several
    requests against the same image.

    Raised to the largest single item if that would not fit. Costs GPU memory at
    the model's multimodal embedding width, which is taken from the KV cache.

    Resolved in `__post_init__`; never None afterwards."""

    policy: SchedulerPolicy = "fcfs"
    """The scheduling policy to use:

    - "fcfs" means first come first served, i.e. requests are handled in order 
      of arrival.
    - "priority" means requests are handled based on given priority (lower
      value means earlier handling) and time of arrival deciding any ties)."""

    disable_chunked_mm_input: bool = False
    """If set to true and chunked prefill is enabled, we do not want to
    partially schedule a multimodal item. Only used in V1
    This ensures that if a request has a mixed prompt
    (like text tokens TTTT followed by image tokens IIIIIIIIII) where only
    some image tokens can be scheduled (like TTTTIIIII, leaving IIIII),
    it will be scheduled as TTTT in one step and IIIIIIIIII in the next."""

    # scheduler class or path. "vllm.v1.core.sched.scheduler.Scheduler"
    # (default) or "mod.custom_class".
    scheduler_cls: str | type[object] | None = None
    """The scheduler class to use. "vllm.v1.core.sched.scheduler.Scheduler" is
    the default scheduler. Can be a class directly or the path to a class of
    form "mod.custom_class"."""

    disable_hybrid_kv_cache_manager: bool | None = None
    """If set to True, KV cache manager will allocate the same size of KV cache
    for all attention layers even if there are multiple type of attention layers
    like full attention and sliding window attention.
    If set to None, the default value will be determined based on the environment
    and starting configuration.
    """

    scheduler_reserve_full_isl: bool = True
    """If True, the scheduler checks whether the full input sequence length
    fits in the KV cache before admitting a new request, rather than only
    checking the first chunk. Prevents over-admission and KV cache thrashing
    with chunked prefill."""

    watermark: float = Field(default=0.0, ge=0.0, lt=1.0)
    """Fraction of total KV cache blocks to keep free (the watermark) when
    admitting waiting or preempted requests into the running queue. This headroom
    helps avoid frequent KV cache eviction and the resulting repeated preemption
    of requests when GPU memory is scarce. Must be in the range [0.0, 1.0); 0.0
    (the default) disables the watermark."""

    prefill_schedule_interval: int = Field(default=1, ge=1)
    """Only admit prefill once every N engine steps, leaving the steps in
    between to decode alone. 1 (the default) admits prefill on every step.

    A deferred step carries no prefill at all, including chunks of an
    already-admitted prompt, so a long prompt can take up to N times as many
    steps to finish prefilling."""

    enable_prefill_hold: bool = False
    """Hold prefills across data-parallel MoE ranks and release them together.

    With DP attention + EP all ranks step in lockstep, so a prefill on any rank
    slows every rank's decodes. When enabled, all ranks coordinate to hold
    prefills briefly and run them in the same steps.

    Requires data parallelism on a MoE model, cannot be combined with
    `prefill_schedule_interval`, and performs a per-step DP CPU all-reduce
    (overriding `dp_sync_interval`)."""

    prefill_hold_ttft_weight: float = Field(default=1.0, gt=0)
    """Weight of waiting requests' TTFT against running decodes' stall time
    under `enable_prefill_hold`; the main control of how long prefills are
    held. At 1.0 (the default), the hold targets end-to-end latency. Higher
    values hold less (favouring TTFT, including at low arrival rates); lower
    values hold longer (favouring ITL)."""

    prefill_hold_max_wait: float = Field(default=1.0, gt=0)
    """Longest a hold under `enable_prefill_hold` may last, in seconds. A
    backstop: holds usually end sooner on `prefill_hold_ttft_weight`. A prompt
    that takes several steps to prefill can be held this long before each of
    them."""

    cache_aware_admission_window: int = Field(default=0, ge=0)
    """Look-ahead window for cache-aware admission. Within the first N waiting
    requests, those whose prefix is already in the KV cache are admitted ahead
    of requests that would have to compute theirs, so a cold request does not
    evict blocks a resident one still needs. 0 (the default) admits strictly in
    arrival order.

    Reordering is confined to the window and to requests that are merely
    waiting, so a request that is blocked or already partially computed keeps
    its position and nothing is moved past it. Requires prefix caching and the
    "fcfs" policy; it is ignored otherwise. Costs one prefix-cache lookup per
    request in the window per step, so prefer the smallest window that spans
    the usual queue depth."""

    cache_aware_admission_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    """KV cache usage below which `cache_aware_admission_window` is not applied.

    Defaults to 0.5, so the window engages only once the cache is at least half
    used. Below that there is room for both prompts and reordering would change
    admission order without an eviction to avoid, which is a fairness cost for
    no benefit. It also means the per-request cache probe is skipped entirely
    while the cache is roomy. Set to 0.0 to reorder on every step."""

    prefill_admission: Literal["fcfs", "hrrn", "spf"] = "fcfs"
    """Order in which waiting requests are admitted ("fcfs" policy only).

    - "fcfs" (default): arrival order.
    - "hrrn": highest response ratio next. Requests are ranked by wait over
      uncached prompt tokens left (the KV connector's finished lookup counts as
      cached), so a short prompt is not stuck behind longer ones that arrived
      just before it. Requests waiting longer than
      `prefill_admission_max_wait_s` go first, in arrival order.
    - "spf": shortest prefill first over every waiting queue, including
      requests whose KV has been loaded. A request ranks by arrival once
      `prefill_admission_spf_guard_tokens` tokens have been scheduled since it
      was first ranked.

    Uses prompt sizes and arrival times only, never output lengths. Cannot be
    combined with `cache_aware_admission_window`."""

    prefill_admission_max_wait_s: float = Field(default=30.0, gt=0)
    """With prefill_admission "hrrn": a request waiting this long is admitted
    first, in arrival order, which bounds the wait of long prompts."""

    prefill_admission_spf_guard_tokens: int = Field(default=3_300_000, ge=1)
    """With prefill_admission "spf": once this many tokens have been scheduled
    since a request was first ranked, it ranks by arrival (starvation guard)."""

    connector_lookup_timeout_s: float | None = Field(default=None, gt=0.0)
    """Bound, in seconds, on how long a waiting request waits for its KV
    connector lookup (`get_num_new_matched_tokens` returning `None`). After
    this long the request is admitted without the external hit and computes
    its prompt locally, so a stalled lookup (e.g. an unreachable store) cannot
    hold it in the waiting queue forever. A connector cache reset restarts the
    wait. `None` (default) waits for the lookup indefinitely."""

    no_progress_preempt_s: float | None = Field(default=None, gt=0.0)
    """Liveness guard for steps that schedule no tokens. When steps keep
    scheduling zero tokens for this many seconds while partially prefilled
    prompts are running and KV cache usage is at least
    `no_progress_preempt_kv_usage`, the newest partial prefill is preempted
    (its blocks return to the pool), at most once per interval. Without it,
    every running prompt chunk can resolve to zero tokens without an
    allocation failure, so ordinary preemption never fires and the engine
    schedules nothing for good. `None` (default) disables the guard."""

    no_progress_preempt_kv_usage: float = Field(default=0.85, ge=0.0, le=1.0)
    """KV cache usage at or above which `no_progress_preempt_s` may preempt.
    Ignored when `no_progress_preempt_s` is `None`."""

    prefill_admission_invariant: bool = False
    """Admit a fresh request (one that holds no KV blocks yet, async KV load
    or not) only if its full sequence fits in the free blocks beside the
    remaining blocks of every in-flight prefill. Admitted prefills can then
    always finish, so a block undercount (e.g. hybrid or slot-packed groups)
    cannot wedge the pool with half-done prefills. False (default) checks
    only the first chunk (or the full sequence without the in-flight
    reservations, with `scheduler_reserve_full_isl`)."""

    kv_holding_liveness: bool = False
    """A waiting request that already holds KV blocks (a finished KV load)
    and cannot allocate its next chunk is skipped instead of ending the
    scheduling pass, so loaded requests behind it run and every remote load
    behind it is still checked for completion; fresh requests are not
    admitted ahead of it. When nothing is running, the newest loaded waiting
    requests give their blocks back to the prefix cache (they re-enter as
    fresh requests and re-hit their cached KV) until it fits. False (default)
    ends the pass at the first such request."""

    loaded_kv_admission_reserve: float = Field(default=0.0, ge=0.0, le=1.0)
    """Largest fraction of a step's token budget that running prompt chunks
    leave for waiting requests which already hold their KV (e.g. a finished
    P/D KV load) and are ready to be admitted. Such requests are admitted
    only with the budget the running requests leave; running prompt chunks
    can take all of it step after step, so a loaded request may wait until
    its remote KV lease expires. 0.0 (default) reserves nothing."""

    prompt_suffix_shipment: bool = False
    """Ship only the new suffix of a long prompt that extends a prompt sent
    earlier to the same engine (multi-turn conversations). The async engine
    client and EngineCore keep mirrored stores of recent prompts (keyed by the
    first 1024 ids and the cache salt); EngineCore rebuilds the prompt and
    seeds its block hashes from the stored prompt, so only the suffix is
    shipped and hashed. Exact: the client compares the whole prefix. Applies
    to token prompts of at least 8192 tokens without embeddings, multimodal
    inputs, LoRA or streaming input. False (default) ships every prompt
    whole."""

    trim_new_request_token_ids: bool = False
    """Send a new request's token ids to the workers only from its first
    uncomputed position (a request admitted after a prefix-cache hit or a KV
    transfer ships only its tail, and not its prompt list). This removes the
    serialization and staging of long prompts from the step's critical path.

    Requests whose workers read earlier positions always ship everything:
    penalties, prompt logprobs, a thinking-token budget, bad words, structured
    output, pooling, multimodal, prompt-embeds and streaming-input requests.
    It is ignored (nothing is trimmed) with M-RoPE models, token-history
    speculators (n-gram, suffix), watermarking, custom logits processors and
    on the CPU model runner. False (default) ships every token id."""

    async_scheduling: bool | None = None
    """If set to False, disable async scheduling. Async scheduling helps to
    avoid gaps in GPU utilization, leading to better latency and throughput.
    """

    async_scheduling_depth: int = Field(default=2, ge=2)
    """Steps in flight with async scheduling: the step on the GPU plus
    `async_scheduling_depth - 1` steps scheduled ahead of it (per pipeline
    stage beyond the first). The default 2 overlaps one step's host work
    (output processing, scheduling, input preparation) with the next step's GPU
    work. A deeper queue helps when the host round trip is longer than a GPU
    step, as in low-batch decode across nodes with speculative decoding.
    Ignored without async scheduling."""

    stream_interval: int = Field(default=1, ge=1)
    """The interval (or buffer size) for streaming in terms of token length.
    A smaller value (1) makes streaming smoother by sending each token immediately,
    while a larger value (e.g., 10) reduces host overhead and may increase throughput
    by batching multiple tokens before sending."""

    @staticmethod
    def default_factory(**kwargs):
        """Create a `SchedulerConfig` with default values for its `InitVar`s."""
        if "max_model_len" not in kwargs:
            kwargs["max_model_len"] = 8192
        if "is_encoder_decoder" not in kwargs:
            kwargs["is_encoder_decoder"] = False
        return SchedulerConfig(**kwargs)

    def get_scheduler_cls(self) -> type["SchedulerInterface"]:
        if self.scheduler_cls is None:
            if self.async_scheduling:
                from vllm.v1.core.sched.async_scheduler import AsyncScheduler

                return AsyncScheduler
            from vllm.v1.core.sched.scheduler import Scheduler

            return Scheduler

        # The first half of this warning can be removed once the Scheduler interface is
        # finalized and we can maintain support for scheduler classes that implement it
        if not (
            isinstance(self.scheduler_cls, str)
            and self.scheduler_cls.startswith("vllm.")
        ):
            logger.warning_once(
                "Using custom scheduler class %s. This scheduler interface is not "
                "public and compatibility may not be maintained. If you have "
                "subclassed Scheduler instead of AsyncScheduler, you will see "
                "degraded performance due to async scheduling being disabled.",
                self.scheduler_cls,  # type: ignore[arg-type]
            )
        if not isinstance(self.scheduler_cls, str):
            return cast(type["SchedulerInterface"], self.scheduler_cls)
        return resolve_obj_by_qualname(self.scheduler_cls)

    def compile_factors(self) -> CompileFactors:
        """WARNING: Whenever a new field is added to this config, add it to
        `ignored_factors` if it does not affect the computation graph.
        """
        # max_num_batched_tokens need to be included in the hash due
        # to two reasons:
        # 1. LoRA creates static buffers based on max_num_batched_tokens.
        #   The tensor sizes and strides get captured in the torch.compile
        #   graph explicitly.
        # 2. Inductor decides whether using 32-bit or 64-bit indexing integer
        #   based on the data sizes. `max_num_batched_tokens` has an
        #   impact on that. For more details, please check
        #   https://github.com/vllm-project/vllm/issues/29585
        # PLE and other model components allocate static per-request buffers.
        # Their shapes are captured in compiled graphs.
        ignored_factors = {
            "runner_type",
            "max_num_scheduled_tokens",
            "max_num_active_seqs",
            "max_num_inflight_kv_loads",
            "long_prefill_token_threshold",
            "long_prefill_token_threshold_adaptive",
            "long_prefill_token_threshold_computable_only",
            "prefill_context_cost_c0",
            "prefill_context_cost_ref_len",
            "prefill_long_prompt_last_tokens",
            "prefill_long_prompt_last_max_reqs",
            "dp_prefill_balance",
            "prefill_time_cap",
            "prefill_admission",
            "prefill_admission_max_wait_s",
            "prefill_admission_spf_guard_tokens",
            "pp_microbatch_min_tokens",
            "max_num_queued_reqs",
            "max_num_queued_tokens",
            "enable_chunked_prefill",
            "is_multimodal_model",
            "max_num_encoder_input_tokens",
            "encoder_cache_size",
            "policy",
            "disable_chunked_mm_input",
            "scheduler_cls",
            "disable_hybrid_kv_cache_manager",
            "scheduler_reserve_full_isl",
            "watermark",
            "prefill_schedule_interval",
            "enable_prefill_hold",
            "prefill_hold_ttft_weight",
            "prefill_hold_max_wait",
            "connector_lookup_timeout_s",
            "no_progress_preempt_s",
            "no_progress_preempt_kv_usage",
            "prefill_admission_invariant",
            "kv_holding_liveness",
            "loaded_kv_admission_reserve",
            "trim_new_request_token_ids",
            "prompt_suffix_shipment",
            "async_scheduling",
            "stream_interval",
        }
        return get_compile_factors(self, ignored_factors)

    @field_validator("scheduler_cls", "async_scheduling", mode="wrap")
    @classmethod
    def _skip_none_validation(cls, value: Any, handler: Callable) -> Any:
        """Skip validation if the value is `None` when initialisation is delayed."""
        return None if value is None else handler(value)

    def __post_init__(self, max_model_len: int, is_encoder_decoder: bool) -> None:
        if is_encoder_decoder:
            # Chunked prefill should be disabled for encoder-decoder models.
            self.disable_chunked_mm_input = True
            self.enable_chunked_prefill = False
            self.long_prefill_token_threshold = 0
            logger.info(
                "Encoder-decoder models do not support chunked prefill nor"
                " prefix caching; disabling both."
            )

        self.max_num_encoder_input_tokens = self.max_num_batched_tokens
        if self.encoder_cache_size is None:
            self.encoder_cache_size = self.max_num_batched_tokens

        if self.enable_chunked_prefill:
            logger.info_once(
                "Chunked prefill is enabled with max_num_batched_tokens=%d.",
                self.max_num_batched_tokens,
            )

        if self.enable_prefill_hold and self.prefill_schedule_interval > 1:
            raise ValueError(
                "enable_prefill_hold cannot be combined with "
                "prefill_schedule_interval > 1."
            )
        if self.prefill_admission != "fcfs":
            if self.policy != "fcfs":
                raise ValueError(
                    f"prefill_admission={self.prefill_admission!r} needs the "
                    f"'fcfs' scheduling policy, got {self.policy!r}."
                )
            if self.cache_aware_admission_window:
                raise ValueError(
                    f"prefill_admission={self.prefill_admission!r} cannot be "
                    "combined with cache_aware_admission_window: both reorder "
                    "the waiting queue."
                )

        if self.prefill_time_cap:
            if self.dp_prefill_balance not in ("off", "time_cap"):
                raise ValueError(
                    "prefill_time_cap is dp_prefill_balance='time_cap'; it "
                    f"conflicts with dp_prefill_balance={self.dp_prefill_balance!r}."
                )
            self.dp_prefill_balance = "time_cap"
        if self.dp_prefill_balance == "time_cap" and not self.prefill_context_cost_c0:
            raise ValueError(
                "dp_prefill_balance='time_cap' needs prefill_context_cost_c0 "
                "(the cost model the time cap sizes prompt chunks with)."
            )
        if (
            self.dp_prefill_balance == "pullup"
            and self.long_prefill_token_threshold == 0
        ):
            # The exchange still runs every step under DP, but without
            # long_prefill_token_threshold no chunk is ever pulled up.
            logger.warning_once(
                "dp_prefill_balance='pullup' has no effect without "
                "long_prefill_token_threshold > 0 (it only adds a per-step DP "
                "all-reduce); set long_prefill_token_threshold or use 'step_cap'."
            )

        self.verify_max_model_len(max_model_len)

    def max_unchunked_prompt_len(
        self,
        speculative_config: "SpeculativeConfig | None" = None,
        is_mm_encoder_only: bool = False,
    ) -> int | None:
        """Longest prompt that fits in one scheduling step, or None when
        prompts may be split across steps.

        The step also reserves the draft slots of speculative decoding.
        `long_prefill_token_threshold` does not lower this limit: the scheduler
        applies it only with chunked prefill. The scheduler does not hold back
        multimodal encoder-only requests, so they have no limit.
        """
        if self.enable_chunked_prefill or is_mm_encoder_only:
            return None
        num_draft_slots = (
            speculative_config.max_num_new_slots_for_drafting
            if speculative_config is not None
            else 0
        )
        budget = (
            self.max_num_scheduled_tokens
            if self.max_num_scheduled_tokens is not None
            else self.max_num_batched_tokens
        )
        return min(budget, self.max_num_batched_tokens - num_draft_slots)

    def verify_max_model_len(self, max_model_len: int) -> Self:
        if (
            self.max_num_batched_tokens < max_model_len
            and not self.enable_chunked_prefill
        ):
            raise ValueError(
                f"max_num_batched_tokens ({self.max_num_batched_tokens}) is "
                f"smaller than max_model_len ({max_model_len}). "
                "This effectively limits the maximum sequence length to "
                "max_num_batched_tokens and makes vLLM reject longer "
                "sequences. Please increase max_num_batched_tokens or "
                "decrease max_model_len."
            )

        if self.max_num_batched_tokens < self.max_num_seqs:
            raise ValueError(
                f"max_num_batched_tokens ({self.max_num_batched_tokens}) must "
                "be greater than or equal to max_num_seqs "
                f"({self.max_num_seqs})."
            )

        if (
            self.max_num_active_seqs is not None
            and self.max_num_active_seqs > self.max_num_seqs
        ):
            raise ValueError(
                f"max_num_active_seqs ({self.max_num_active_seqs}) cannot be "
                f"greater than max_num_seqs ({self.max_num_seqs})."
            )

        if self.max_num_batched_tokens > self.max_num_seqs * max_model_len:
            logger.warning(
                "max_num_batched_tokens (%d) exceeds max_num_seqs "
                "* max_model_len (%d). This may lead to unexpected behavior.",
                self.max_num_batched_tokens,
                self.max_num_seqs * max_model_len,
            )

        if self.long_prefill_token_threshold > max_model_len:
            raise ValueError(
                "long_prefill_token_threshold "
                f"({self.long_prefill_token_threshold}) cannot be greater "
                f"than the max_model_len ({max_model_len})."
            )

        return self
