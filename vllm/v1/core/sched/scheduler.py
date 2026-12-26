# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import itertools
import os
import time
from collections import defaultdict, deque
from collections.abc import Iterable, Sequence
from dataclasses import replace
from math import lcm
from typing import Any

from vllm.compilation.cuda_graph import CUDAGraphStat
from vllm.config import KVEventsConfig, VllmConfig
from vllm.config.speculative import build_dynamic_sd_schedule_lookup
from vllm.distributed.aux_output_connector.connector import (
    create_aux_output_scheduler_connector,
)
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorBase,
    ECConnectorMetadata,
    ECConnectorRole,
)
from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory
from vllm.distributed.ec_transfer.ec_connector.metrics import ECConnectorStats
from vllm.distributed.ec_transfer.ec_connector.utils import PlaceholderMetadataResolver
from vllm.distributed.ec_transfer.ec_events import ECCacheEvent, ECEventBatch
from vllm.distributed.kv_events import EventPublisherFactory, KVEventBatch
from vllm.distributed.kv_transfer.kv_checksum.scheduler import KVChecksumScheduler
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.utils import MROPE_POSITION_DELTA_KEY
from vllm.distributed.kv_transfer.kv_connector.v1 import (
    KVConnectorBase_V1,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
import vllm.envs as envs
from vllm.logger import init_logger
from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalRegistry
from vllm.multimodal.encoder_budget import MultiModalBudget
from vllm.multimodal.inputs import MultiModalKwargsItem
from vllm.multimodal.utils import get_mm_features_in_window
from vllm.outputs import RequestError
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.ops.dcp_shardq import PAGE_TOKENS, scheduler_workspace_pages
from vllm.v1.core.encoder_cache_manager import (
    EncoderCacheManager,
    EncoderDecoderCacheManager,
)
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.dp_prefill_hold import PrefillHold
from vllm.v1.core.sched.interface import PauseState, SchedulerInterface
from vllm.v1.core.sched.output import (
    CachedRequestData,
    GrammarOutput,
    IterationDetails,
    KVConnectorBlockState,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.sched.pp_utils import PPMicrobatchCap
from vllm.v1.core.sched.prefill_utils import WaitingPrefillEstimator
from vllm.v1.core.sched.request_queue import (
    RequestQueue,
    SchedulingPolicy,
    create_request_queue,
)
from vllm.v1.core.sched.k31_admission import K31Admission
from vllm.v1.core.sched.short_prefill_first import (
    ShortPrefillFirst,
    early_issue_scan_cap,
)
from vllm.v1.core.sched.utils import check_stop, remove_all
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.engine import (
    EngineCoreEventType,
    EngineCoreOutput,
    EngineCoreOutputs,
    FinishReason,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    get_reusable_prefix_length,
    is_mamba_prefill_checkpoint_valid,
)
from vllm.v1.metrics.iteration_workload import (
    QueuedWorkloadTally,
    make_scheduled_workload,
)
from vllm.v1.metrics.perf import ModelMetrics, PerfStats
from vllm.v1.metrics.spec_decode import SpecDecodingStats
from vllm.v1.metrics.stats import (
    KV_FETCH_COMPLETED_WAITING,
    KV_FETCH_IN_PROGRESS,
    KV_FETCH_STAGES,
    KV_FETCH_WAITING_TO_START,
    PrefixCacheStats,
    RequestSpecDecodeMetrics,
    SchedulerStats,
)
from vllm.v1.outputs import DraftTokenIds, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus, StreamingUpdate
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.token_buffer import extend_from_slice
from vllm.v1.utils import record_function_or_nullcontext

logger = init_logger(__name__)

# Reports per prefill; the spacing is fixed by the work left at the first one.
PREFILL_PROGRESS_UPDATES_PER_REQUEST = 32


# K31_R2D_KFREE scratch floor (KFREE4 d1)
def _k31_kfree_scratch_floor(slots: int) -> int:
    """K31_R2D_KFREE_SCRATCH (d1, default unset = `slots`): the number of KFREE
    scratch blocks to reserve, clamped to [1, slots]; 0 / invalid -> `slots`."""
    raw = os.environ.get("K31_R2D_KFREE_SCRATCH", "")
    if raw in ("",):
        return slots
    try:
        f = int(raw)
    except ValueError:
        f = 0
    if f <= 0:
        logger.warning(
            "K31_R2D_KFREE_SCRATCH=%r is invalid (needs >= 1): %d (one per slot)",
            raw,
            slots,
        )
        return slots
    return min(f, slots)


class Scheduler(SchedulerInterface):
    _encoder_cache_epoch: int = 0

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        structured_output_manager: StructuredOutputManager,
        block_size: int,
        hash_block_size: int | None = None,
        mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
        include_finished_set: bool = False,
        collect_stats: bool = False,
    ) -> None:
        self.vllm_config = vllm_config
        self.scheduler_config = vllm_config.scheduler_config
        self.cache_config = vllm_config.cache_config
        self.lora_config = vllm_config.lora_config
        self.model_uses_mrope = vllm_config.model_config.uses_mrope
        self.kv_cache_config = kv_cache_config
        self.kv_events_config = vllm_config.kv_events_config
        self.ec_events_config = vllm_config.ec_events_config
        self.parallel_config = vllm_config.parallel_config
        self.collect_stats = collect_stats
        self.observability_config = vllm_config.observability_config
        self.spec_decode_metrics_level = (
            self.observability_config.per_request_spec_decode_metrics
        )
        self.kv_metrics_collector: KVCacheMetricsCollector | None = None
        if self.observability_config.kv_cache_metrics:
            self.kv_metrics_collector = KVCacheMetricsCollector(
                self.observability_config.kv_cache_metrics_sample,
            )
        self.structured_output_manager = structured_output_manager
        self.is_encoder_decoder = vllm_config.model_config.is_encoder_decoder
        self.is_mm_encoder_only = vllm_config.is_mm_encoder_only

        # include_finished_set controls whether a separate set of finished
        # request ids should be included in the EngineCoreOutputs returned
        # by update_from_outputs(). This is currently used in the multi-engine
        # case to track request lifetimes efficiently.
        self.finished_req_ids_dict: dict[int, set[str]] | None = (
            defaultdict(set) if include_finished_set else None
        )

        # Scheduling constraints.
        self.max_num_running_reqs = self.scheduler_config.max_num_seqs
        # Admission into RUNNING. Separate from max_num_running_reqs, which
        # is the model-runner slot count.
        self.max_num_active_reqs = (
            self.scheduler_config.max_num_active_seqs
            if self.scheduler_config.max_num_active_seqs is not None
            else self.max_num_running_reqs
        )
        self.max_num_scheduled_tokens = (
            self.scheduler_config.max_num_scheduled_tokens
            if self.scheduler_config.max_num_scheduled_tokens is not None
            else self.scheduler_config.max_num_batched_tokens
        )
        self.adaptive_long_prefill_threshold = (
            self.scheduler_config.long_prefill_token_threshold_adaptive
        )
        self.max_model_len = vllm_config.model_config.max_model_len
        self.enable_kv_cache_events = (
            self.kv_events_config is not None
            and self.kv_events_config.enable_kv_cache_events
        )
        # Pooling and diffusion models do not append a sampled token after
        # prefill, so they should not reserve one context slot while scheduling.
        self.num_sampled_tokens_per_step = (
            0
            if (
                vllm_config.model_config.runner_type == "pooling"
                or vllm_config.model_config.is_diffusion
            )
            else 1
        )

        # Create KVConnector for the Scheduler. Note that each Worker
        # will have a corresponding KVConnector with Role=WORKER.
        # KV Connector pushes/pull of remote KVs for P/D and offloading.
        self.connector = None
        self.connector_prefix_cache_stats: PrefixCacheStats | None = None
        self.recompute_kv_load_failures = True
        self.defer_block_free = False
        self.defer_async_loads = False
        # Whether a preempted request's in-flight output must be dropped; see
        # KVConnectorBase_V1.requires_kv_delivery.
        self.requires_kv_delivery = False
        kv_transfer_config = self.vllm_config.kv_transfer_config
        if kv_transfer_config is not None:
            assert not self.is_encoder_decoder, (
                "Encoder-decoder models are not currently supported with KV connectors"
            )
            self.connector = KVConnectorFactory.create_connector(
                config=self.vllm_config,
                role=KVConnectorRole.SCHEDULER,
                kv_cache_config=self.kv_cache_config,
            )
            if self.collect_stats:
                self.connector_prefix_cache_stats = PrefixCacheStats()
            kv_load_failure_policy = kv_transfer_config.kv_load_failure_policy
            self.recompute_kv_load_failures = kv_load_failure_policy == "recompute"

            # With overlapping batches (async scheduling or PP), a step may
            # still be writing a freed request's KV blocks. A connector that
            # receives KV can reallocate and fill those blocks via a load that
            # isn't ordered against that write, so defer freeing them.
            multiple_inflight_batches = self.vllm_config.max_concurrent_batches > 1
            if multiple_inflight_batches and (
                kv_transfer_config.is_kv_consumer or self.connector.has_unordered_loads
            ):
                self.defer_block_free = True
            # HiSparse keeps reading a released page until the pool reuses it,
            # so a load into a reused page must also wait for in-flight steps.
            self.defer_async_loads = (
                self.defer_block_free
                and kv_cache_config.hisparse_host_num_blocks is not None
            )

            self.requires_kv_delivery = self.connector.requires_kv_delivery

        self.kv_event_publisher = EventPublisherFactory.create(
            self.kv_events_config,
            self.parallel_config.data_parallel_index,
        )
        self.ec_event_publisher = EventPublisherFactory.create(
            self.ec_events_config,
            self.parallel_config.data_parallel_index,
        )
        self.ec_connector = None
        if self.vllm_config.ec_transfer_config is not None:
            self.ec_connector = ECConnectorFactory.create_connector(
                config=self.vllm_config, role=ECConnectorRole.SCHEDULER
            )

        num_gpu_blocks = self.cache_config.num_gpu_blocks
        assert num_gpu_blocks is not None and num_gpu_blocks > 0

        self.block_size = block_size
        self.dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size

        # req_id -> Request
        self.requests: dict[str, Request] = {}
        # Scheduling policy
        try:
            self.policy = SchedulingPolicy(self.scheduler_config.policy)
        except ValueError as e:
            raise ValueError(
                f"Unknown scheduling policy: {self.scheduler_config.policy}"
            ) from e
        # Running summary of the waiting requests, read by make_stats().
        self.queued_workload_tally: QueuedWorkloadTally | None = None
        if collect_stats and self.observability_config.enable_logging_iteration_details:
            self.queued_workload_tally = QueuedWorkloadTally()
        tally = self.queued_workload_tally
        # Priority queues for requests.
        self.waiting = create_request_queue(self.policy, tally)
        # Waiting requests that hold KV blocks are always drained before
        # self.waiting: a block-holder must never sit behind a request whose
        # failed allocation would stop the scheduling scan.
        self.kv_holding_waiting = create_request_queue(self.policy, tally)
        # With either async-load limit, keep requests that may load KV async
        # separate so throttling their loads doesn't block local requests.
        self.async_kv_waiting = create_request_queue(self.policy, tally)
        # Waiting requests that are deferred, i.e. were skipped by the scheduling
        # scan or enqueued in a blocked status.
        self.deferred_waiting: set[Request] = set()
        self.running: list[Request] = []

        # The request IDs that are finished in between the previous and the
        # current steps. This is used to notify the workers about the finished
        # requests so that they can free the cached states for those requests.
        # This is flushed at the end of each scheduling step.
        self.finished_req_ids: set[str] = set()

        # IDs of requests preempted since the last call to schedule().
        self.reset_preempted_req_ids: set[str] = set()

        # Preemptions since the last make_stats(), for the preemption counter.
        self._num_preempted_reqs = 0

        # Counter for requests waiting for streaming input. Used to calculate
        # number of unfinished requests
        self.num_waiting_for_streaming_input: int = 0
        # Sessions whose streaming update was dropped for exceeding max_model_len.
        self.dropped_streaming_updates: list[Request] = []

        # KV Connector: requests in process of async KV loading or recving
        self.finished_recving_kv_req_ids: set[str] = set()
        self.failed_recving_kv_req_ids: set[str] = set()
        # Blocks each KV cache group loads synchronously for a request, until
        # the output of the step that loaded them is processed.
        self._sync_kv_load_blocks: dict[str, tuple[list[int], ...]] = {}

        # Grammar compilation failures to finish as per-request errors in
        # update_from_output.
        self.grammar_compile_error_reqs: dict[str, RequestError] = {}
        self.encoder_cache_mismatch_reqs: set[str] = set()
        self._ec_metadata_resolver: PlaceholderMetadataResolver | None = None

        # Encoder-related.
        # Calculate encoder cache size if applicable
        supports_mm_inputs = vllm_config.model_config.supports_multimodal_inputs
        mm_budget = (
            MultiModalBudget(vllm_config, mm_registry) if supports_mm_inputs else None
        )

        # NOTE: Text-only encoder-decoder models are implemented as
        # multi-modal models for convenience
        # Example: https://github.com/vllm-project/bart-plugin
        if self.is_encoder_decoder:
            assert mm_budget and len(mm_budget.mm_max_toks_per_item) <= 1, (
                "Encoder-decoder models are expected to implement the "
                "multimodal interface with at most one modality."
            )

        self.max_num_encoder_input_tokens = (
            mm_budget.encoder_compute_budget if mm_budget else 0
        )
        encoder_cache_size = mm_budget.encoder_cache_size if mm_budget else 0
        manager_cls_obj = vllm_config.ec_manager_config.get_encoder_cache_manager_obj()
        if manager_cls_obj is None:
            manager_cls_obj = (
                EncoderDecoderCacheManager
                if self.is_encoder_decoder
                else EncoderCacheManager
            )
        self.encoder_cache_manager = manager_cls_obj.create_manager(
            cache_size=encoder_cache_size, vllm_config=vllm_config
        )
        # Without chunked prefill, all of a prompt's multimodal items are
        # encoded in the step that prefills it, so must fit the cache together.
        # Reported to frontends, which reject requests exceeding it.
        self.max_mm_embeds_per_request = (
            encoder_cache_size
            if mm_budget
            and not self.scheduler_config.enable_chunked_prefill
            and not self.is_encoder_decoder
            and not self.is_mm_encoder_only
            else None
        )
        if self.ec_connector is not None and not self.is_encoder_decoder:
            self.ec_connector.bind_encoder_cache_query(
                self.encoder_cache_manager.get_cached_num_encoder_embeds
            )
        speculative_config = vllm_config.speculative_config
        self.num_spec_tokens = vllm_config.num_scheduled_spec_tokens
        # K31_ACCEPT_SWITCH spec-decode counters (set by the engine core's
        # AcceptSwitch; None = off): [verify steps, draft tokens, accepted,
        # hist[accepted = 0..num_spec_tokens]...]. Independent of log_stats.
        self.k31_spec_counts: list[int] | None = None
        self.num_lookahead_tokens = vllm_config.num_lookahead_tokens
        # DSV41 SWA bounded replay: groups that declare a replay window are rebuilt
        # after a prefix hit by recomputing its trailing tokens. One window
        # for all such groups, so the rewind matches every group's allocation.
        self.prefix_replay_group_ids = tuple(
            group_id
            for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
            if group.prefix_replay_tokens > 0
        )
        replay_windows = {
            kv_cache_config.kv_cache_groups[group_id].prefix_replay_tokens
            for group_id in self.prefix_replay_group_ids
        }
        assert len(replay_windows) <= 1, (
            f"Prefix replay windows should agree: {sorted(replay_windows)}"
        )
        self.prefix_replay_tokens = replay_windows.pop() if replay_windows else 0
        self.num_prefill_lookahead = vllm_config.num_prefill_lookahead_tokens
        # DCP ShardQ: the gathered-context workspace pages each step's prefill
        # context must fit (None when it does not apply), and the longest
        # query the step planner treats as a decode (`build_shardq_split`).
        self.shardq_workspace_pages = scheduler_workspace_pages(vllm_config)
        self.shardq_decode_threshold = 1 + (
            speculative_config.num_speculative_tokens if speculative_config else 0
        )
        # The model runner skips drafting in steps where no scheduled request
        # can use the drafts. Only drafters with their own forward pass reserve
        # lookahead slots.
        self.can_skip_drafts = self.num_lookahead_tokens > 0
        self.dynamic_sd_lookup: list[int] | None = None
        if (
            speculative_config is not None
            and speculative_config.num_speculative_tokens_per_batch_size
        ):
            self.dynamic_sd_lookup = build_dynamic_sd_schedule_lookup(
                speculative_config.num_speculative_tokens_per_batch_size,
                vllm_max_batch_size=self.scheduler_config.max_num_seqs,
                vllm_num_speculative_tokens=self.num_spec_tokens,
            )

        self.num_hash_lookahead_tokens = vllm_config.num_hash_lookahead_tokens

        # VLLM_K31_SWA_RING (opt-in): {id(scheduler_output):
        # [(req_id, num_preemptions)]} of requests whose drafter staging blocks
        # are freed once that step's output is back.
        from vllm.v1.core.single_type_kv_cache_manager import k31_swa_ring_tokens

        self._k31_swa_ring = k31_swa_ring_tokens() > 0
        self._k31_ring_pending: dict[int, list[tuple[str, int]]] = {}
        self._k31_ring_freed = 0
        # Create the KV cache manager.
        if hash_block_size is None:
            hash_block_size = block_size
        self.hash_block_size = hash_block_size
        self.kv_cache_manager = KVCacheManager(
            kv_cache_config=kv_cache_config,
            max_model_len=self.max_model_len,
            max_in_flight_tokens=vllm_config.max_in_flight_tokens,
            enable_caching=self.cache_config.enable_prefix_caching,
            num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
            collect_stats=self.collect_stats,
            enable_kv_cache_events=self.enable_kv_cache_events,
            dcp_world_size=self.dcp_world_size,
            scheduler_block_size=self.block_size,
            hash_block_size=hash_block_size,
            metrics_collector=self.kv_metrics_collector,
            watermark=self.scheduler_config.watermark,
            enable_mamba_shared_prefix_checkpoint=(
                self.cache_config.enable_mamba_shared_prefix_checkpoint
            ),
        )
        # opt-in KV admission guards (VLLM_K31_ADMIT_HEADROOM /
        # VLLM_K31_FETCH_MAX_FRAC / VLLM_K31_PREEMPT_GRACE / VLLM_K31_PREEMPT_VICTIM;
        # sched/k31_admission.py); inert when unset.
        self._k31_adm = K31Admission(
            kv_cache_config.num_blocks, self.kv_cache_manager.watermark_blocks
        )
        # CG-FIX: consecutive steps in which rows stalled and no running row was
        # scheduled (unbounded grace's deadlock breaker; see k31_admission.py).
        self._k31_all_stalled_steps = 0
        # Mamba managers already account for their speculative state blocks.
        num_spec_decode_tokens = (
            1 + self.num_spec_tokens + self.num_lookahead_tokens
            if self.num_spec_tokens
            else 0
        )
        self._spec_decode_step_blocks = sum(
            cdiv(num_spec_decode_tokens, block_size)
            for group, block_size in zip(
                self.kv_cache_config.kv_cache_groups,
                self.kv_cache_manager.group_block_sizes,
                strict=True,
            )
            if not issubclass(group.manager_cls, MambaManager)
        )
        # Bind after construction so connectors can access the cache manager.
        if self.connector is not None:
            self.connector.bind_kv_cache_manager(self.kv_cache_manager)
        self.kv_checksum = KVChecksumScheduler.create(
            self.vllm_config, self.kv_cache_manager, self.connector
        )

        self.use_pp = self.parallel_config.pipeline_parallel_size > 1
        # PP, not with DP, whose busy loop runs a dummy batch on idle steps.
        self.skip_idle_steps = (
            self.use_pp and self.parallel_config.data_parallel_size == 1
        )
        # In-flight empty step that no request needs; blocks should_schedule().
        self._idle_step: SchedulerOutput | None = None
        self._pending_encoder_input_ids: dict[str, set[int]] = {}
        # Scheduler iteration counter. Drives the PP+async decode-throttle
        # cadence (`next_decode_eligible_step`).
        self.current_step = 0
        # DP prefill balancing: Flag to track whether the last cadence-aligned
        # prefill batch fully drained the waiting queue. Prefill throttling
        # is disabled in this case.
        self.prefill_capacity_bound = False
        # Whether the last release stopped for lack of KV blocks, or preempted.
        self.prefill_kv_stopped = False
        # Shared by the scheduling policies that size decisions from the
        # prefill backlog.
        self.prefill_estimator = WaitingPrefillEstimator(
            self.kv_cache_manager, self.prefix_replay_tokens
        )
        # Cross-DP prefill hold; replaces `throttle_prefills` when set.
        self.prefill_hold = (
            PrefillHold(self) if self.scheduler_config.enable_prefill_hold else None
        )
        # Opt-in (VLLM_LONG_PREFILL_FILL_BUDGET): after the WAITING pass, give the
        # step's leftover token budget to RUNNING prefill chunks that the
        # long-prefill threshold cut. Counters: schedule calls, chunks, tokens.
        self.fill_long_prefill_budget = envs.VLLM_LONG_PREFILL_FILL_BUDGET
        self._k31_async_scan_cap = early_issue_scan_cap()
        self.short_prefill_first = ShortPrefillFirst.from_env(
            self.scheduler_config.cache_aware_admission_window
        )
        # Budget the short-prefill reserve leaves unused goes back to the
        # chunks it shortened.
        self.fill_long_prefill_budget |= self.short_prefill_first.enabled
        if self.short_prefill_first.enabled:
            # boot line (fixed wording: log checks read it).
            logger.info(
                "k31 prefill short-first admission: %s",
                self.short_prefill_first.describe(),
            )
        self._fill_stats = [0, 0, 0]
        if self.fill_long_prefill_budget:
            logger.info("Long-prefill leftover budget fill enabled")
        self.scheduler_reserve_full_isl = (
            self.scheduler_config.scheduler_reserve_full_isl
        )
        # Cache-aware admission needs a prefix cache to consult, and reorders by
        # position, which only a FCFS queue has.
        self.cache_aware_window = (
            self.scheduler_config.cache_aware_admission_window
            if self.policy == SchedulingPolicy.FCFS
            and self.cache_config.enable_prefix_caching
            else 0
        )
        self.cache_aware_threshold = (
            self.scheduler_config.cache_aware_admission_threshold
        )

        self.has_mamba_layers = kv_cache_config.has_mamba_layers
        self.needs_kv_cache_zeroing = kv_cache_config.needs_kv_cache_zeroing
        self.need_mamba_block_aligned_split = (
            self.has_mamba_layers and self.cache_config.enable_prefix_caching
        )
        if self.need_mamba_block_aligned_split:
            # Boot line: SA's counterpart of the reference tree's "Mamba cache mode is set to
            # 'align'" (prefix caching keeps Mamba states at block boundaries).
            logger.info(
                "Mamba prefix caching: block-aligned prefill split on (block %d, "
                "hash block %d)",
                self.block_size,
                self.hash_block_size,
            )
        # DEP-ENG: a PD-transferred request's padded first
        # step (1 + num_spec rows) whose Mamba stop falls past the prompt end keeps
        # its padding (a non-uniform admission is a non-FULL lockstep step on every
        # DP rank). Default on with K31_MKDEP_R2D=1 (R2d pays a pull + re-push per
        # stock step).
        self._k31_pad_past_boundary = os.environ.get(
            "VLLM_K31_PAD_PAST_BOUNDARY",
            "1" if os.environ.get("K31_MKDEP_R2D", "0") == "1" else "0",
        ) not in ("", "0")
        self._k31_kfree_init()
        mamba_params = [
            group.manager_config.params
            for group in kv_cache_config.kv_cache_groups
            if isinstance(group.manager_config.params, MambaManager.Params)
        ]
        self.prefill_chunk_alignment = max(
            (p.prefill_chunk_alignment for p in mamba_params), default=1
        )
        self.pp_microbatch_cap = PPMicrobatchCap.create(
            self, self.parallel_config.pipeline_parallel_size
        )
        # VLLM_K31_P_SPEC0 (mamba/abstract.py k31_p_spec0): Mamba
        # groups without per-draft scratch slots and without ReplaySSM cannot
        # verify drafts, so this engine never schedules draft tokens.
        self.k31_no_draft_verify = (
            self.num_spec_tokens > 0
            and not vllm_config.cache_config.use_replayssm
            and any(p.num_speculative_blocks == 0 for p in mamba_params)
        )
        if self.k31_no_draft_verify:
            logger.info(
                "K31: Mamba groups carry no speculative scratch blocks without "
                "ReplaySSM (VLLM_K31_P_SPEC0): draft tokens are never scheduled"
            )
        self.mamba_has_prefill_checkpoint_blocks = bool(mamba_params) and all(
            p.num_prefill_checkpoint_blocks > 0 for p in mamba_params
        )
        mamba_alignments = [
            p.prefill_checkpoint_alignment
            for p in mamba_params
            if p.prefill_checkpoint_alignment is not None
        ]
        self.mamba_prefill_checkpoint_alignment = (
            lcm(*mamba_alignments)
            if self.mamba_has_prefill_checkpoint_blocks
            and len(mamba_alignments) == len(mamba_params)
            else None
        )
        # Fine-grained hits reuse the prompt's hash-aligned Mamba checkpoint.
        # Split there only if the backend cannot save it within the final chunk.
        self.mamba_partial_cache_hit = (
            self.need_mamba_block_aligned_split
            and self.hash_block_size < self.block_size
            and self.kv_cache_manager.enable_partial_hash_hits
        )
        if self.prefill_chunk_alignment > 1:
            self._validate_prefill_chunk_alignment()
        # Only split at shared-prefix junctions the manager can publish.
        self.mamba_shared_prefix_checkpoint = (
            self.mamba_partial_cache_hit
            and self.kv_cache_manager.mamba_shared_prefix_checkpoint
        )

        # Counts of non-empty steps scheduled / processed. update_from_output
        # is called once per scheduled step in FIFO order, so these stay in sync.
        self.sched_step_seq = 0
        self.processed_step_seq = 0
        # FIFO of (fence_seq, blocks): blocks become safe to free once
        # processed_step_seq >= fence_seq.
        self.deferred_frees: deque[tuple[int, list[KVCacheBlock]]] = deque()
        # Request id -> (fence_seq, num_external_tokens, connector prefix cache
        # queries, hits): async KV loads started once processed_step_seq >=
        # fence_seq.
        self.deferred_loads: dict[str, tuple[int, int, int, int]] = {}

        self.perf_metrics: ModelMetrics | None = None
        if self.collect_stats and vllm_config.observability_config.enable_mfu_metrics:
            self.perf_metrics = ModelMetrics(vllm_config)

        self.aux_output_connector = (
            create_aux_output_scheduler_connector(vllm_config, self.kv_cache_manager)
            if vllm_config.aux_output_config.enabled
            else None
        )
        self.return_sampling_mask = vllm_config.model_config.return_sampling_mask

        self._pause_state: PauseState = PauseState.UNPAUSED

        # Remaining-block reservations of in-flight prefills gate async loads.
        # Parked async KV loads can number thousands, so theirs are cached until
        # they are scheduled; prefill chunks are few and summed on demand.
        self._inflight_prefills: set[Request] = set()
        # Pending reports by request id, as (client index, remaining prefill
        # tokens); a newer report replaces an older one.
        self._pending_prefill_progress: dict[str, tuple[int, int]] = {}
        self._parked_reservations: dict[Request, int] = {}
        self._parked_reserved_blocks = 0

        # Requests with an async KV load, by stage (KV_FETCH_STAGES).
        # None when not tracked (no KV connector, or no stats or load cap).
        self._kv_fetch_stages: dict[Request, str] | None = (
            {}
            if self.connector is not None
            and (self.collect_stats or self.scheduler_config.max_num_inflight_kv_loads)
            else None
        )
        self._kv_fetch_counts: dict[str, int] = dict.fromkeys(KV_FETCH_STAGES, 0)
        self._aborted_kv_loads: set[str] = set()
        # Requests with an async KV load in progress or blocks held for a send.
        # Workers poll for finished transfers while it is non-empty.
        self._kv_transfer_req_ids: set[str] = set()
        # D-GATE (opt-in VLLM_K31_DGATE_ACK=1):
        # report the ids of newly allocated waiting requests in SchedulerStats
        # (k31_alloc_ids) for the Rust FE's VLLM_K31_DP_LB_GATE ledger. Needs
        # log_stats (the FE already reads kv_cache_usage). Length-blind: ids only.
        # (Port note: this tree's log_stats is `collect_stats`; acks are only
        # collected when stats are, so the list cannot grow unread.)
        _k31_dgate_on = os.environ.get("VLLM_K31_DGATE_ACK", "") == "1"
        self._k31_dgate_ack: list[str] | None = (
            [] if _k31_dgate_on and self.collect_stats else None
        )
        if self._k31_dgate_ack is not None:
            logger.info(
                "k31 D-GATE: allocation acks ON (k31_alloc_ids in SchedulerStats)"
            )
        elif _k31_dgate_on:
            logger.warning(
                "k31 D-GATE: VLLM_K31_DGATE_ACK=1 ignored: scheduler stats are off"
            )

    def _drafts_unused(
        self, request: Request, num_computed_tokens: int, num_new_tokens: int
    ) -> bool:
        """Whether the drafts proposed for `request` after this step are sure to
        go unused.

        Drafts proposed after a step are verified in the request's next decode
        step. Two length-blind cases count:

        1. This step is a non-final prefill chunk. It samples no token, and the
           scheduler drops drafts proposed after a prefill chunk.
        2. The request is a disaggregated prefill hop (do_remote_decode): it is
           decoded on another instance, so no step here verifies drafts.

        Stop tokens and stop strings also end requests, but they cannot be known
        in advance. This returns True only when it is sure.

        The model runner proposes no drafts (K=0) in a step where this is True
        for every scheduled request on every DP rank.

        Args:
            request: A request scheduled in this step.
            num_computed_tokens: Tokens computed before this step, including
                prefix-cache and KV-connector hits for a newly admitted request.
            num_new_tokens: Tokens scheduled for this step.

        """
        # Case 1: a non-final prefill chunk stops before the request's last
        # known token, so this step samples nothing.
        if num_computed_tokens + num_new_tokens < request.num_tokens:
            return True

        # Case 2 (P/D protocol role, length-blind): a disaggregated
        # prefill hop (kv_transfer_params.do_remote_decode) ends on this instance;
        # its decode steps, and so any draft verification, run on the decode
        # instance. Without this, P proposes K drafts after every final prefill
        # chunk that nothing reads (P never drafted before 493cee4a15 removed the
        # max_tokens case, since every P hop has max_tokens 1), which adds drafter
        # work to the prefill pool and a P code path no served run had executed.
        params = request.kv_transfer_params
        if params is not None and params.get("do_remote_decode"):
            return True

        # k31gb (AgentX rule, length-blind): upstream also skipped drafting on the
        # step that reaches max_tokens. That decides work from output-length
        # knowledge (exact under ignore_eos), which the benchmark rules forbid, so
        # every step that samples drafts.
        return False

    def _min_in_flight_output_tokens(self, request: Request) -> int:
        """Min output tokens added by in-flight steps, even if all drafts are
        rejected. At least one, for diffusion (no bonus token per step)."""
        return max(
            1, request.num_output_placeholder_steps * self.num_sampled_tokens_per_step
        )

    def _validate_prefill_chunk_alignment(self) -> None:
        """Reject configs under which an aligned prefill could never advance."""
        alignment = self.prefill_chunk_alignment
        config = self.scheduler_config
        # Beside a decode per other request, one aligned chunk plus the token
        # that `_clip_prefill_chunk_end` keeps with it must fit.
        min_budget = alignment + self.max_num_running_reqs
        if self.max_num_scheduled_tokens < min_budget:
            raise ValueError(
                f"Prefill chunks aligned to {alignment} tokens need "
                f"max_num_batched_tokens >= {min_budget} with "
                f"max_num_seqs={self.max_num_running_reqs}."
            )
        if 0 < config.long_prefill_token_threshold <= alignment:
            raise ValueError(
                "long_prefill_token_threshold must be above the prefill chunk "
                f"alignment ({alignment})."
            )
        if config.disable_chunked_mm_input:
            raise ValueError(
                "disable_chunked_mm_input is not supported with a prefill chunk "
                "alignment."
            )
        if self.need_mamba_block_aligned_split:
            cache_grid = (
                self.hash_block_size
                if self.mamba_partial_cache_hit
                else self.block_size
            )
            # Without internal checkpoints a chunk could have to stop one token
            # before the prompt's end.
            if (
                cache_grid % alignment != 0
                or not self.mamba_has_prefill_checkpoint_blocks
            ):
                raise ValueError(
                    f"Prefix caching every {cache_grid} tokens does not fit the "
                    f"prefill chunk alignment ({alignment})."
                )

    def _mamba_block_aligned_split(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        """Clip a prefill chunk so it ends where Mamba state must be cached.

        With prefix caching, reusable SSM states are materialized at block
        boundaries, plus mandatory early stops (the prompt's partial-tail hash
        boundary, a detected shared-prefix junction). If a block is larger
        than the configured prefill chunk limit, intermediate chunks keep
        private running state until they reach the next cacheable position.
        """
        start = (
            request.num_computed_tokens
            + num_new_local_computed_tokens
            + num_external_computed_tokens
        )
        # Split only during prefill: `request.num_tokens - 1` extends this to
        # resumed requests replaying their output tokens.
        prefill_end = max(request.num_prompt_tokens, request.num_tokens - 1)
        if start >= prefill_end:
            return num_new_tokens

        block_size = self.cache_config.block_size
        ckpt_block_size = (
            self.hash_block_size if self.mamba_partial_cache_hit else self.block_size
        )
        last_cache_position = get_reusable_prefix_length(
            request.num_tokens,
            num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
            alignment_tokens=block_size,
        )

        end = start + num_new_tokens
        prompt_checkpoint = get_reusable_prefix_length(
            request.num_prompt_tokens,
            num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
            alignment_tokens=ckpt_block_size,
        )
        checkpoint_position = (
            prompt_checkpoint if prompt_checkpoint > start else last_cache_position
        )
        use_internal_checkpoint = (
            self.mamba_has_prefill_checkpoint_blocks
            and end >= prefill_end
            and is_mamba_prefill_checkpoint_valid(
                query_start=start,
                query_end=end,
                checkpoint_position=checkpoint_position,
                hash_block_size=self.hash_block_size,
                checkpoint_alignment=self.mamba_prefill_checkpoint_alignment,
            )
        )
        if use_internal_checkpoint:
            last_cache_position = 0
        # Invariant: slot p holds the state after exactly (p + 1) * block_size
        # tokens. State is written at chunk ends, so chunk ends must be block
        # aligned. Exempt: the prompt's last chunk, whose slot decode advances
        # to the boundary. A block too wide for one chunk advances sub-block
        # and re-aligns at the next boundary.
        if end < prefill_end:
            max_prefill_tokens = self.max_num_scheduled_tokens
            long_prefill_threshold = self.scheduler_config.long_prefill_token_threshold
            if long_prefill_threshold > 0:
                max_prefill_tokens = min(max_prefill_tokens, long_prefill_threshold)
            aligned_end = end // block_size * block_size
            if aligned_end > start or block_size <= max_prefill_tokens:
                end = aligned_end

        next_block_boundary = (start // block_size + 1) * block_size
        tail_boundary = (
            prompt_checkpoint
            if self.mamba_partial_cache_hit and not use_internal_checkpoint
            else 0
        )
        junction = request.shared_prefix_boundary
        # Floored to the block grid: a sub-block junction's state is not
        # separately cacheable, and a chunk starting mid-block must still stop
        # at the block boundary.
        block_floored = junction // block_size * block_size
        # Past the prompt the manager writes nothing, so fall back to the
        # block-floored stop rather than dropping it: a resumed request replaying
        # output tokens can still observe a junction there.
        junction_stop = (
            junction
            if self.mamba_shared_prefix_checkpoint
            and junction <= request.num_prompt_tokens
            else block_floored
        )
        stops = (
            # Same invariant: a chunk starting mid-block stops at the boundary
            # rather than running past it.
            next_block_boundary
            if start % block_size != 0 and not use_internal_checkpoint
            else 0,
            # Never run past the last cacheable block boundary mid-chunk.
            last_cache_position,
            # Stop at the prompt checkpoint unless the backend saves it internally.
            tail_boundary
            if last_cache_position < tail_boundary < request.num_prompt_tokens
            else 0,
            # Marconi shared-prefix junction: cache its state so sibling
            # requests sharing the prefix can reuse it.
            junction_stop if start < junction < end else 0,
        )
        # Stop at the earliest mandatory position strictly inside the chunk.
        end = min((s for s in stops if start < s < end), default=end)
        return max(end - start, 0)

    def _get_local_prefix_cache_hit(
        self, request: Request, max_cache_hit_length: int | None = None
    ) -> tuple[KVCacheBlocks, int, int, bool]:
        connector = self.connector
        if connector is not None and connector.supports_divergent_local_hybrid_hits:
            return self.kv_cache_manager.get_computed_blocks_for_connector(
                request, max_cache_hit_length
            )

        blocks, num_local, shared_prefix_boundary = (
            self.kv_cache_manager.get_computed_blocks(request, max_cache_hit_length)
        )
        return blocks, num_local, shared_prefix_boundary, False

    def _clip_prefill_chunk_end(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
    ) -> int:
        """Never end a prefill chunk within num_prefill_lookahead of the
        prefill end, nor off prefill_chunk_alignment.

        At a chunked-prefill boundary, the multi-module MTP drafter consumes
        the next num_prefill_lookahead known prefill tokens as draft inputs. A
        boundary closer to the end than that would make it fall back to
        sampled drafts, permanently polluting the trailing modules' KV caches.
        Either finish the prefill or leave at least num_prefill_lookahead for
        the next chunk. No-op for eagle-family drafters (lookahead 1).

        Under an alignment, the last chunk also keeps at least two tokens: a
        one-token chunk runs as a decode, on other kernels than a prefill.
        """
        remaining = request.num_tokens - num_computed_tokens - num_new_tokens
        if 0 < remaining < self.num_prefill_lookahead:
            num_new_tokens -= self.num_prefill_lookahead - remaining
        if remaining > 0 and self.prefill_chunk_alignment > 1:
            end = num_computed_tokens + num_new_tokens
            end -= end % self.prefill_chunk_alignment
            if end == request.num_tokens - 1:
                end -= self.prefill_chunk_alignment
            num_new_tokens = end - num_computed_tokens
        return max(num_new_tokens, 0)

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        self.current_step += 1
        if self.connector is not None and (
            deferred := self.connector.take_deferred_recving()
        ):
            # Loads the connector reported finished after the worker output
            # that carried them (e.g. once a post-transfer step is queued).
            self._update_from_kv_xfer_finished(
                KVConnectorOutput(finished_recving=deferred)
            )
        # NOTE(woosuk) on the scheduling algorithm:
        # There's no "decoding phase" nor "prefill phase" in the scheduler.
        # Each request just has the num_computed_tokens and
        # num_tokens_with_spec. num_tokens_with_spec =
        # len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids).
        # At each step, the scheduler tries to assign tokens to the requests
        # so that each request's num_computed_tokens can catch up its
        # num_tokens_with_spec. This is general enough to cover
        # chunked prefills, prefix caching, speculative decoding,
        # and the "jump decoding" optimization in the future.

        scheduled_new_reqs: list[Request] = []
        scheduled_running_reqs: list[Request] = []
        preempted_reqs: list[Request] = []

        iteration_details = None
        if (
            self.collect_stats
            and self.observability_config.enable_logging_iteration_details
        ) or self.vllm_config.profiler_config.profiler is not None:
            iteration_details = IterationDetails()

        req_to_new_blocks: dict[str, KVCacheBlocks] = {}
        num_scheduled_tokens: dict[str, int] = {}
        token_budget = self.max_num_scheduled_tokens
        spec = self.vllm_config.speculative_config
        draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
        input_budget = self.scheduler_config.max_num_batched_tokens
        if self._pause_state == PauseState.PAUSED_ALL:
            # Do not schedule any requests when paused.
            token_budget = 0
        if self.pp_microbatch_cap is not None and token_budget > 0:
            token_budget = self.pp_microbatch_cap.apply(token_budget)

        # Encoder-related.
        scheduled_encoder_inputs: dict[str, list[int]] = {}
        running_encoder_evictions: dict[str, list[tuple[str, int]]] = {}
        num_scheduled_encoder_inputs = 0
        encoder_compute_budget = self.max_num_encoder_input_tokens
        # Spec decode-related.
        scheduled_spec_decode_tokens: dict[str, list[int]] = {}
        # Whether a request scheduled this step can use the drafts proposed after
        # it. Stays set if that request is preempted later in the step.
        drafts_needed = not self.can_skip_drafts
        # Whether the running batch contains any prefill requests.
        prefill_scheduled = False
        # Whether any scheduled request has a synchronous connector KV load.
        has_sync_kv_loads = False

        # For logging.
        scheduled_timestamp = time.monotonic()

        self.kv_cache_manager.new_step_starts()

        k31_adm = self._k31_adm
        k31_on = k31_adm.enabled and k31_adm.begin_step(self.kv_cache_manager)
        # A RUNNING row skipped this step for lack of a block (preempt grace).
        k31_stalled = False

        # DP prefill balancing: on a throttled (non-cadence-aligned) step, defer
        # all prefill compute unless saturated.
        hold = self.prefill_hold
        defer_prefills = (
            hold.hold
            if hold is not None
            else throttle_prefills and not self.prefill_capacity_bound
        ) and any(not r.is_prefill_chunk for r in self.running)

        # `long_prefill_token_threshold` exists to stop a long prefill from
        # starving other requests of the token budget. When it is the only
        # request there is nobody to starve, so let it use the whole budget.
        num_running, num_waiting = self.get_request_counts()
        long_prefill_token_threshold = self._effective_long_prefill_threshold(
            num_running + num_waiting
        )

        # Tokens long RUNNING prefill chunks leave for short WAITING ones.
        prefill_reserve = (
            0
            if defer_prefills
            else self.short_prefill_first.prepare_step(self, token_budget)
        )
        reserve_cut_req_ids: set[str] = set()
        # DCP ShardQ: workspace pages of the step's prefill context, per
        # request. Strict FCFS: once a prefill would overflow the workspace,
        # no later prefill joins the step (decodes still do).
        shardq_step_pages: dict[str, int] = {}
        shardq_full = False

        # First, schedule the RUNNING requests.
        req_index = 0
        while req_index < len(self.running) and token_budget > 0:
            request = self.running[req_index]
            if input_budget <= draft_slots:
                break

            if self._needs_no_more_steps(request):
                # Async scheduling: Avoid scheduling an extra step when we are sure that
                # the in-flight steps reach request.max_tokens. We don't schedule
                # partial draft tokens since this prevents uniform decode optimizations.
                req_index += 1
                continue

            if self.current_step < request.next_decode_eligible_step:
                # PP+async: enforce `pp_size` steps between same-req decodes
                # to match worker-side sampled-tokens broadcast slot ring cadence.
                req_index += 1
                continue

            if defer_prefills and request.is_prefill_chunk:
                # DP prefill balancing: defer this in-progress prefill chunk to a
                # cadence-aligned step; decodes still run to fill this step.
                req_index += 1
                continue

            if self._ec_transfer_pending(
                request, request.num_computed_tokens - request.num_output_placeholders
            ):
                req_index += 1
                continue

            if self.k31_no_draft_verify and request.spec_token_ids:
                # VLLM_K31_P_SPEC0: no state slots to verify drafts in (__init__)
                request.spec_token_ids = []
            num_new_tokens = (
                request.num_tokens_with_spec
                + request.num_output_placeholders
                - request.num_computed_tokens
            )
            if 0 < long_prefill_token_threshold < num_new_tokens:
                num_new_tokens = long_prefill_token_threshold
            num_new_tokens = min(
                num_new_tokens, token_budget, input_budget - draft_slots
            )
            if prefill_reserve and self.short_prefill_first.is_long_prefill(request):
                capped = max(token_budget - prefill_reserve, 0)
                if num_new_tokens > capped:
                    num_new_tokens = capped
                    reserve_cut_req_ids.add(request.request_id)

            # Make sure the input position does not exceed the max model len.
            # This is necessary when using spec decoding.
            num_new_tokens = min(
                num_new_tokens,
                self.max_model_len
                - request.num_computed_tokens
                - self.num_sampled_tokens_per_step,
            )

            # Apply Mamba alignment before encoder caps.
            if self.need_mamba_block_aligned_split:
                num_new_tokens = self._mamba_block_aligned_split(
                    request, num_new_tokens
                )

            # Schedule encoder inputs.
            encoder_inputs_to_schedule = None
            external_load_encoder_input: list[int] = []
            duplicate_encoder_inputs: list[int] = []
            publication_inputs: list[int] | None = (
                [] if self.is_mm_encoder_only else None
            )
            evictions: list[tuple[str, int]] = []
            encoder_compute_cost = 0
            new_cache_hits: list[int] | None = None
            if request.has_encoder_inputs:
                new_cache_hits = []
                (
                    encoder_inputs_to_schedule,
                    num_new_tokens,
                    new_encoder_compute_budget,
                    external_load_encoder_input,
                    duplicate_encoder_inputs,
                    evictions,
                ) = self._plan_encoder_inputs(
                    request,
                    request.num_computed_tokens,
                    num_new_tokens,
                    encoder_compute_budget,
                    shift_computed_tokens=self.num_prefill_lookahead,
                    publication_inputs=publication_inputs,
                    new_cache_hits=new_cache_hits,
                )
                encoder_compute_cost = (
                    encoder_compute_budget - new_encoder_compute_budget
                )

            num_new_tokens = self._clip_prefill_chunk_end(
                request, request.num_computed_tokens, num_new_tokens
            )

            if num_new_tokens == 0:
                for input_id in new_cache_hits or ():
                    self.encoder_cache_manager.free_encoder_input(request, input_id)
                # The request cannot be scheduled because one of the following
                # reasons:
                # 1. No new tokens to schedule. This may happen when
                #    (1) PP>1 and we have already scheduled all prompt tokens
                #    but they are not finished yet.
                #    (2) Async scheduling and the request has reached to either
                #    its max_total_tokens or max_model_len.
                # 2. The encoder budget is exhausted.
                # 3. The encoder cache is exhausted.
                # 4. Insufficient budget for a block-aligned chunk in hybrid
                #    models with Mamba prefix caching.
                # 5. Insufficient budget to keep a multi-module MTP prefill
                #    chunk out of the prefill-lookahead window.
                # NOTE(woosuk): Here, by doing `continue` instead of `break`,
                # we do not strictly follow the FCFS scheduling policy and
                # allow the lower-priority requests to be scheduled.
                req_index += 1
                continue

            shardq_pages = self._shardq_context_pages(
                request, request.num_computed_tokens, num_new_tokens
            )
            if shardq_pages and (
                shardq_full or self._shardq_overflows(shardq_step_pages, shardq_pages)
            ):
                shardq_full = True
                req_index += 1
                continue

            # Schedule newly needed KV blocks for the request.
            k31_stall_now = False
            with record_function_or_nullcontext("schedule: allocate_slots"):
                while True:
                    new_blocks = self.kv_cache_manager.allocate_slots(
                        request,
                        num_new_tokens,
                        num_lookahead_tokens=self.num_lookahead_tokens,
                    )

                    if new_blocks is not None:
                        # The request can be scheduled.
                        break

                    if (
                        self.connector is not None
                        and self.connector.has_pending_block_frees()
                    ):
                        break

                    if (
                        k31_on
                        and k31_adm.grace
                        and not request.is_prefill_chunk
                        and getattr(request, "_k31_stall", 0) < k31_adm.grace
                        and not (
                            k31_adm.unbounded and self._k31_all_stalled_steps >= 2
                        )
                    ):
                        # preempt grace: skip this decode row
                        # for the step (it keeps its KV) instead of preempting.
                        request._k31_stall = getattr(request, "_k31_stall", 0) + 1
                        k31_stalled = k31_stall_now = True
                        k31_adm.count("stall")
                        break

                    # The request cannot be scheduled.
                    # Preempt the lowest-priority request.
                    k31_victim = k31_on and k31_adm.victim_min_ctx
                    if self.policy == SchedulingPolicy.PRIORITY:
                        preempted_req = max(
                            self.running,
                            key=lambda r: (r.priority, r.arrival_time),
                        )
                    elif k31_victim:
                        # CG-FIX: cheapest recompute (fewest computed
                        # tokens; newest first among equals). Length-blind.
                        preempted_req = min(
                            self.running,
                            key=lambda r: (r.num_computed_tokens, -r.arrival_time),
                        )
                    else:
                        preempted_req = self.running[-1]

                    # A deferred free will not help with immediate allocation.
                    if not self._request_blocks_can_be_freed(preempted_req):
                        break

                    if self.policy == SchedulingPolicy.PRIORITY or k31_victim:
                        preempted_encoder_inputs = scheduled_encoder_inputs.get(
                            preempted_req.request_id
                        )
                        if (
                            preempted_encoder_inputs
                            and not self.is_encoder_decoder
                            and not self.encoder_cache_manager.try_rollback_allocations(
                                preempted_req, preempted_encoder_inputs
                            )
                        ):
                            # Let the scheduled encode run if another request
                            # in this step is relying on its output.
                            break
                        victim_index = self.running.index(preempted_req)
                        del self.running[victim_index]
                        if victim_index < req_index:
                            req_index -= 1

                        if preempted_req in scheduled_running_reqs:
                            preempted_req_id = preempted_req.request_id
                            if (
                                self.ec_connector is not None
                                and not self.is_encoder_decoder
                            ):
                                self.encoder_cache_manager.rollback_pending_loads(
                                    preempted_req, self.ec_connector.cancel_pending_load
                                )
                            scheduled_running_reqs.remove(preempted_req)
                            restored = num_scheduled_tokens.pop(preempted_req_id)
                            shardq_step_pages.pop(preempted_req_id, None)
                            token_budget += restored
                            input_budget += restored + draft_slots
                            req_to_new_blocks.pop(preempted_req_id)
                            scheduled_spec_decode_tokens.pop(preempted_req_id, None)
                            self.kv_cache_manager.evict_uncomputed_blocks(
                                preempted_req_id, preempted_req.num_computed_tokens
                            )
                            if preempted_encoder_inputs:
                                del scheduled_encoder_inputs[preempted_req_id]
                                # Restore encoder compute budget if the preempted
                                # request had encoder inputs scheduled in this step.
                                num_embeds_to_restore = sum(
                                    preempted_req.get_num_encoder_embeds(i)
                                    for i in preempted_encoder_inputs
                                )
                                encoder_compute_budget += num_embeds_to_restore
                                if iteration_details is not None:
                                    num_scheduled_encoder_inputs -= len(
                                        preempted_encoder_inputs
                                    )
                    else:
                        preempted_req = self.running.pop()

                    self._preempt_request(
                        preempted_req,
                        scheduled_timestamp,
                        drop_stale_output=self.requires_kv_delivery,
                    )
                    if k31_adm.enabled:
                        k31_adm.count(
                            "preempt_after_grace"
                            if getattr(request, "_k31_stall", 0)
                            else "preempt"
                        )
                        if k31_adm.unbounded and self._k31_all_stalled_steps >= 2:
                            k31_adm.count("deadlock_break")
                        preempted_req._k31_stall = 0
                    preempted_reqs.append(preempted_req)
                    if preempted_req == request:
                        # No more request to preempt. Cannot schedule this request.
                        break

            if new_blocks is None:
                if k31_stall_now:
                    # Stalled by the preempt grace: try the next running row.
                    req_index += 1
                    continue
                if (
                    self.policy == SchedulingPolicy.PRIORITY
                    or (k31_on and k31_adm.victim_min_ctx)
                ) and request.status == RequestStatus.PREEMPTED:
                    # The request was the lowest-priority running request and
                    # preempted itself. The requests after it have higher
                    # priority and may still fit (it just freed its blocks);
                    # it was removed from `self.running`, so `req_index`
                    # already points at the next one.
                    continue
                if request.status == RequestStatus.RUNNING:
                    for input_id in new_cache_hits or ():
                        self.encoder_cache_manager.free_encoder_input(request, input_id)
                # Cannot schedule this request.
                break

            # Schedule the request.
            if getattr(request, "_k31_stall", 0):
                k31_adm.count("stall_steps", request._k31_stall)
                request._k31_stall = 0
            scheduled_running_reqs.append(request)
            prefill_scheduled |= request.is_prefill_chunk
            request_id = request.request_id
            req_to_new_blocks[request_id] = new_blocks
            num_scheduled_tokens[request_id] = num_new_tokens
            if shardq_pages:
                shardq_step_pages[request_id] = shardq_pages
            token_budget -= num_new_tokens
            input_budget -= num_new_tokens + draft_slots
            req_index += 1
            drafts_needed = drafts_needed or not self._drafts_unused(
                request, request.num_computed_tokens, num_new_tokens
            )

            # Speculative decode related.
            if request.spec_token_ids:
                num_scheduled_spec_tokens = (
                    num_new_tokens
                    + request.num_computed_tokens
                    - request.num_tokens
                    - request.num_output_placeholders
                )
                if num_scheduled_spec_tokens > 0:
                    spec_token_ids = request.spec_token_ids
                    if len(spec_token_ids) > num_scheduled_spec_tokens:
                        spec_token_ids = spec_token_ids[:num_scheduled_spec_tokens]
                    scheduled_spec_decode_tokens[request.request_id] = spec_token_ids

                # New spec tokens will be set in `update_draft_token_ids` before the
                # next step when applicable.
                request.spec_token_ids = []

            # Encoder-related.
            if publication_inputs and self.ec_connector is not None:
                self.ec_connector.commit_cache_publication(
                    request,
                    publication_inputs,
                    request.num_computed_tokens,
                    request.num_computed_tokens + num_new_tokens,
                )
            if encoder_inputs_to_schedule:
                scheduled_encoder_inputs[request_id] = encoder_inputs_to_schedule
                if iteration_details is not None:
                    num_scheduled_encoder_inputs += len(encoder_inputs_to_schedule)
                encoder_compute_budget -= encoder_compute_cost
            if encoder_inputs_to_schedule or external_load_encoder_input:
                self._allocate_encoder_inputs(
                    request,
                    encoder_inputs_to_schedule or [],
                    external_load_encoder_input,
                    duplicate_encoder_inputs,
                    evictions,
                )
                if self.policy == SchedulingPolicy.PRIORITY and evictions:
                    running_encoder_evictions[request_id] = evictions

        # Record the LoRAs of all running requests, including those not
        # scheduled in this step, which can join a later batch.
        scheduled_loras: set[int] = set()
        if self.lora_config:
            scheduled_loras = set(
                req.lora_request.lora_int_id
                for req in self.running
                if req.lora_request and req.lora_request.lora_int_id > 0
            )
            assert len(scheduled_loras) <= self.lora_config.max_loras

        max_loras = self.lora_config.max_loras if self.lora_config else 0

        def waiting_lora_blocked(request: Request) -> bool:
            return (
                request.lora_request is not None
                and len(scheduled_loras) == max_loras
                and request.lora_request.lora_int_id not in scheduled_loras
            )

        if self.lora_config and self.ec_connector is not None:
            self.ec_connector.set_waiting_lora_blocked(waiting_lora_blocked)

        # CG-FIX: unbounded grace's deadlock breaker counts steps in which rows
        # stalled and nothing running could be scheduled (no block can free).
        if k31_stalled and not scheduled_running_reqs:
            self._k31_all_stalled_steps += 1
        else:
            self._k31_all_stalled_steps = 0

        # Next, schedule the WAITING requests.
        # K31 admission stalls skip the WAITING pass for lack of KV blocks too.
        stopped_on_kv = bool(preempted_reqs) or k31_stalled
        if (
            not preempted_reqs
            and not k31_stalled
            and self._pause_state != PauseState.PAUSED_ALL
        ):
            if self.cache_aware_window and not defer_prefills:
                self._reorder_waiting_by_cached_prefix()

            step_skipped_waiting: deque[Request] = deque()
            step_skipped_kv_holding: deque[Request] = deque()
            step_skipped_async_kv: deque[Request] = deque()
            # Async loads started this step: newer than any block-holder.
            step_started_kv_loads: list[Request] = []
            # short-first reserve, still unclaimed by a short prefill.
            # Only while the RUNNING pass cut long chunks for it: whatever the
            # WAITING pass leaves goes back to those chunks (leftover fill), so
            # holding it back from long admissions costs no step budget.
            sf_reserve_left = prefill_reserve if reserve_cut_req_ids else 0

            def skip_request(from_queue: RequestQueue) -> None:
                request_to_skip = from_queue.pop_request()
                self.deferred_waiting.add(request_to_skip)
                holds_blocks = self._holds_kv_blocks(request_to_skip)
                if holds_blocks and from_queue is not self.kv_holding_waiting:
                    step_started_kv_loads.append(request_to_skip)
                elif holds_blocks:
                    step_skipped_kv_holding.appendleft(request_to_skip)
                elif from_queue is self.async_kv_waiting:
                    step_skipped_async_kv.appendleft(request_to_skip)
                else:
                    step_skipped_waiting.appendleft(request_to_skip)

            num_async_kv_loads = 0
            max_async_kv_loads = (
                self.scheduler_config.max_async_kv_loads_per_step or float("inf")
            )
            # Cleared once self.async_kv_waiting's head can't start a load.
            take_async_kv = True
            # Set once a prefill would overflow the DCP ShardQ workspace.
            shardq_loads_only = False
            # Async-queue entries examined on loads-only passes this step.
            async_scanned = 0
            async_scan_cap = self._k31_async_scan_cap
            while True:
                # Paused streaming sessions (WAITING_FOR_STREAMING_REQ) are not
                # in `running` but still hold a model-runner request slot.
                num_running = len(self.running) + self.num_waiting_for_streaming_input
                loads_only = (
                    num_running >= self.max_num_active_reqs
                    or token_budget <= 0
                    or shardq_loads_only
                )
                if not loads_only:
                    # Requests holding KV blocks are always drained first, and are
                    # the only ones admitted under PAUSED_NEW (e.g. async KV loads).
                    request_queue = self.kv_holding_waiting
                    if not request_queue and self._pause_state == PauseState.UNPAUSED:
                        request_queue = self._next_waiting_queue(take_async_kv)
                elif (
                    take_async_kv
                    and self.scheduler_config.max_num_inflight_kv_loads
                    and self._pause_state == PauseState.UNPAUSED
                ):
                    # No running slot or token budget left: start async KV loads
                    # only, which take neither until their KV has arrived.
                    # eiscan: examine at most the first N entries of
                    # the async queue per step (the reference tree scans only the first
                    # VLLM_K31_STORE_EARLY_ISSUE=64 of `waiting`). Unbounded, a
                    # deep queue's store hits all load ahead of older cold
                    # requests (global hit-first), see runA2_rootcause.md.
                    if async_scan_cap and async_scanned >= async_scan_cap:
                        break
                    async_scanned += 1
                    request_queue = self.async_kv_waiting
                else:
                    break
                if not request_queue or (
                    not loads_only and input_budget <= draft_slots
                ):
                    break

                request = request_queue.peek_request()
                request_id = request.request_id

                ready_to_schedule = self._handle_blocked_waiting_request(request)
                if not ready_to_schedule:
                    skip_request(request_queue)
                    continue

                if request.num_stale_output_tokens and not request.drop_stale_output:
                    # Deliverable stale output still in flight: resuming now
                    # could resample a position that output later delivers.
                    # It drains within the pipeline depth.
                    skip_request(request_queue)
                    continue

                # Check that adding the request still respects the max_loras constraint.
                if self.lora_config and waiting_lora_blocked(request):
                    # Scheduling would exceed max_loras, skip.
                    skip_request(request_queue)
                    continue

                num_external_computed_tokens = 0
                load_kv_async = False
                shardq_pages = 0
                connector_prefix_cache_queries, connector_prefix_cache_hits = 0, 0
                did_prefix_cache_lookup = False

                # Get already-cached tokens.
                if request.num_computed_tokens == 0:
                    if request.resumable and self.num_hash_lookahead_tokens:
                        # Resident KV can retain a discarded streaming token's
                        # hash. Recomputing KV must use the current token sequence.
                        request.block_hashes.clear()
                        request.update_block_hashes()
                    did_prefix_cache_lookup = True
                    max_cache_hit_length = (
                        self.aux_output_connector.max_cache_hit(request)
                        if self.aux_output_connector is not None
                        else None
                    )
                    if self.prefill_chunk_alignment > 1:
                        # No one-token last chunk, as in _clip_prefill_chunk_end.
                        max_cache_hit_length = request.get_max_cache_hit_length(
                            max_cache_hit_length
                        )
                        max_cache_hit_length = max(0, max_cache_hit_length - 1)
                    (
                        new_computed_blocks,
                        num_new_local_computed_tokens,
                        request.shared_prefix_boundary,
                        hit_diverged,
                    ) = self._get_local_prefix_cache_hit(request, max_cache_hit_length)

                    # Get externally-cached tokens if using a KVConnector.
                    if self.connector is not None:
                        # Present a block-aligned local hit to the connector so
                        # a strictly longer remote hit can supersede a local
                        # sub-block tail without racing its copy-on-write.
                        partial_tail = num_new_local_computed_tokens % self.block_size
                        block_aligned_local = (
                            num_new_local_computed_tokens - partial_tail
                        )
                        ext_tokens, load_kv_async = (
                            self.connector.get_num_new_matched_tokens(
                                request, block_aligned_local
                            )
                        )
                        if request.skip_reading_external_kv:
                            ext_tokens, load_kv_async = 0, False

                        if self.ec_connector is not None and request.mm_features:
                            self.ec_connector.set_waiting_kv_lookup_blocked(
                                request, ext_tokens is None
                            )
                        if ext_tokens is None:
                            # The request cannot be scheduled because
                            # the KVConnector couldn't determine
                            # the number of matched tokens.
                            skip_request(request_queue)
                            continue

                        if self.prefix_replay_tokens and not (
                            ext_tokens
                            and self._load_restores_replay_window(
                                request, block_aligned_local + ext_tokens
                            )
                        ):
                            # DSV41 SWA bounded replay recomputes the hit's last
                            # window, from the block holding its first
                            # token; the sliding-window groups retire
                            # whole blocks below the window of the hit's
                            # next token. Hits end on a block boundary, or
                            # a hit ending one token short of one would
                            # retire the block the replay starts in. A load
                            # that carries the window replays nothing.
                            ext_tokens -= ext_tokens % self.block_size
                            load_kv_async = load_kv_async and ext_tokens > 0

                        if partial_tail and ext_tokens > partial_tail:
                            # Remote strictly exceeds the full local hit: drop the
                            # sub-block tail so no CoW is needed, and let the load
                            # cover it. Trim the partial block out of the local
                            # computed blocks so it is not adopted from the cache.
                            new_computed_blocks = (
                                self.kv_cache_manager.truncate_computed_blocks(
                                    new_computed_blocks, block_aligned_local
                                )
                            )
                            num_new_local_computed_tokens = block_aligned_local
                            num_external_computed_tokens = ext_tokens
                        elif partial_tail:
                            # Remote does not exceed the full local hit: keep the
                            # local sub-block tail and load nothing external.
                            num_external_computed_tokens = 0
                            # Nothing to load remotely -> not an async-load step;
                            # clearing avoids the `load_kv_async` assert below.
                            load_kv_async = False
                        else:
                            num_external_computed_tokens = ext_tokens

                        if self.aux_output_connector is not None:
                            num_external_computed_tokens = (
                                self.aux_output_connector.cap_external_hit(
                                    request,
                                    num_new_local_computed_tokens,
                                    num_external_computed_tokens,
                                )
                            )
                            load_kv_async &= num_external_computed_tokens > 0

                        if hit_diverged and num_external_computed_tokens == 0:
                            # No external tokens back the deeper local hit, so its
                            # resume boundary would have no valid Mamba state.
                            # Reconcile to the boundary every group agrees on.
                            (
                                new_computed_blocks,
                                num_new_local_computed_tokens,
                                request.shared_prefix_boundary,
                            ) = self.kv_cache_manager.get_computed_blocks(
                                request, max_cache_hit_length
                            )

                        connector_prefix_cache_queries = (
                            request.num_tokens - num_new_local_computed_tokens
                        )
                        connector_prefix_cache_hits = num_external_computed_tokens

                    # Total computed tokens (local + external).
                    num_computed_tokens = (
                        num_new_local_computed_tokens + num_external_computed_tokens
                    )
                    assert num_computed_tokens <= request.num_tokens
                    # DSV41 SWA bounded replay: a KV load that carries the
                    # window is taken as is; any other hit no longer than the
                    # replayed window would be recomputed in full and save
                    # nothing.
                    window_loaded = bool(
                        num_external_computed_tokens
                    ) and self._load_restores_replay_window(
                        request, num_computed_tokens
                    )
                    if (
                        not window_loaded
                        and 0 < num_computed_tokens <= self.prefix_replay_tokens
                    ):
                        new_computed_blocks = (
                            self.kv_cache_manager.empty_kv_cache_blocks
                        )
                        num_new_local_computed_tokens = 0
                        num_external_computed_tokens = 0
                        connector_prefix_cache_hits = 0
                        num_computed_tokens = 0
                        load_kv_async = False

                    # Computed tokens after the replay rewind applied later by
                    # _mark_prefix_replay; must match its calculation.
                    # Used for the encoder-input and prefill-deferral checks.
                    effective_computed_tokens = num_computed_tokens
                    if not window_loaded:
                        effective_computed_tokens = max(
                            0, num_computed_tokens - self.prefix_replay_tokens
                        )
                    if (
                        num_new_local_computed_tokens > 0
                        and self.kv_cache_manager.defers_hit(new_computed_blocks)
                    ):
                        skip_request(request_queue)
                        continue
                    if self._ec_transfer_pending(request, effective_computed_tokens):
                        skip_request(request_queue)
                        continue

                    # Track first scheduled prefill, not post-preemption repeat prefills
                    if request.prefill_stats and request.num_preemptions <= 0:
                        assert num_computed_tokens <= request.num_prompt_tokens
                        request.prefill_stats.set(
                            num_prompt_tokens=request.num_prompt_tokens,
                            num_local_cached_tokens=num_new_local_computed_tokens,
                            num_external_cached_tokens=num_external_computed_tokens,
                        )
                    self._set_kv_fetch_stage(
                        request, KV_FETCH_WAITING_TO_START if load_kv_async else None
                    )
                else:
                    # KVTransfer: WAITING reqs have num_computed_tokens > 0
                    # after async KV recvs are completed. A streaming-input
                    # session resumes here too, carrying whatever media its
                    # latest chunk added, so this branch needs the same gate.
                    new_computed_blocks = self.kv_cache_manager.empty_kv_cache_blocks
                    num_new_local_computed_tokens = 0
                    num_computed_tokens = request.num_computed_tokens
                    effective_computed_tokens = num_computed_tokens

                    if self._ec_transfer_pending(request, effective_computed_tokens):
                        skip_request(request_queue)
                        continue

                encoder_inputs_to_schedule = None
                external_load_encoder_input = []
                duplicate_encoder_inputs = []
                publication_inputs = [] if self.is_mm_encoder_only else None
                evictions = []
                new_encoder_compute_budget = encoder_compute_budget
                pad_spec_decode = False

                # SWA bounded replay: recompute the tail of the hit without
                # rewriting its cached KV. An async load replays once the KV
                # has arrived (_update_waiting_for_remote_kv).
                num_replay_tokens = 0

                if loads_only and not load_kv_async:
                    # Needs a running slot while none is free: it keeps its place,
                    # and the loads queued behind it may start.
                    skip_request(request_queue)
                    continue
                if load_kv_async and (
                    num_async_kv_loads >= max_async_kv_loads
                    or not self._admits_inflight_kv_load()
                    or (k31_on and not k31_adm.admits_fetch(self.requests))
                ):
                    # Past an async KV load limit. It waits at the head of its
                    # queue; others may admit.
                    if request_queue is not self.async_kv_waiting:
                        break
                    take_async_kv = False
                    continue

                if load_kv_async:
                    # KVTransfer: loading remote KV, do not allocate for new work.
                    assert num_external_computed_tokens > 0
                    num_new_tokens = 0
                elif (
                    defer_prefills
                    and effective_computed_tokens < request.num_tokens - 1
                ):
                    # DP prefill balancing: defer this step's local prefill
                    # compute to a cadence-aligned step.
                    break
                else:
                    request_token_budget = min(token_budget, input_budget - draft_slots)
                    if did_prefix_cache_lookup:
                        # Fresh admission: local and/or sync external hit.
                        num_replay_tokens = self._mark_prefix_replay(
                            request, num_computed_tokens, window_loaded
                        )
                        num_computed_tokens -= num_replay_tokens
                    # Number of tokens to be scheduled.
                    # We use `request.num_tokens` instead of
                    # `request.num_prompt_tokens` to consider the resumed
                    # requests, which have output tokens.
                    num_new_tokens = request.num_tokens - num_computed_tokens

                    # Pad new decode requests to uniform spec decoding size to
                    # preserve full cudagraph for this step.
                    # Not for diffusion where draft tokens can't be padded.
                    if (
                        (self.num_spec_tokens > 0 and self.dynamic_sd_lookup is None)
                        and self.num_sampled_tokens_per_step > 0
                        and num_new_tokens == 1
                        and not prefill_scheduled
                        and (scheduled_running_reqs or num_computed_tokens > 0)
                    ):
                        padded_num_tokens = 1 + self.num_spec_tokens
                        # Pad only when there is room for the sampled token(s).
                        if (
                            num_computed_tokens
                            + padded_num_tokens
                            + self.num_sampled_tokens_per_step
                            <= self.max_model_len
                        ):
                            if padded_num_tokens > request_token_budget:
                                # Prefer to not schedule than schedule un-padded.
                                break
                            num_new_tokens = padded_num_tokens
                            pad_spec_decode = True

                    if 0 < long_prefill_token_threshold < num_new_tokens:
                        num_new_tokens = long_prefill_token_threshold

                    # chunked prefill has to be enabled explicitly to allow
                    # pooling requests to be chunked
                    if (
                        not self.scheduler_config.enable_chunked_prefill
                        and num_new_tokens > request_token_budget
                        and not self.is_mm_encoder_only
                    ):
                        # If chunked_prefill is disabled,
                        # we can stop the scheduling here.
                        break

                    num_new_tokens = min(num_new_tokens, request_token_budget)
                    assert num_new_tokens > 0

                    if (
                        sf_reserve_left > 0
                        and request.num_tokens - num_computed_tokens
                        > self.short_prefill_first.short_tokens
                    ):
                        # A long prefill may not take the tokens the
                        # RUNNING pass reserved for short ones. Otherwise each step
                        # admits one more long request on the reserve, and while
                        # the short it was kept for cannot start (lookup or load
                        # pending, or queued behind block holders) the rank fills
                        # up to max_num_seqs with thin long chunks (k31mt A3: P
                        # Running 2x the reference tree at equal prompt throughput).
                        cap = token_budget - sf_reserve_left
                        if cap <= 0:
                            if did_prefix_cache_lookup:
                                # Fresh admission: lookup state is already taken;
                                # stop here like the other budget stops.
                                break
                            # Holds KV (finished load) or resumes: no admission
                            # state taken yet; keep its place, let shorts pass.
                            skip_request(request_queue)
                            continue
                        num_new_tokens = min(num_new_tokens, cap)

                    # Apply Mamba alignment before encoder caps.
                    if self.need_mamba_block_aligned_split:
                        num_new_tokens = self._mamba_block_aligned_split(
                            request,
                            num_new_tokens,
                            num_new_local_computed_tokens,
                            num_external_computed_tokens,
                        )
                        if num_new_tokens == 0:
                            break
                        if (
                            pad_spec_decode
                            and num_new_tokens != 1 + self.num_spec_tokens
                            and self._k31_pad_past_boundary
                            and request.num_computed_tokens
                            + num_new_local_computed_tokens
                            + num_external_computed_tokens
                            + num_new_tokens
                            > max(request.num_prompt_tokens, request.num_tokens - 1)
                        ):
                            # VLLM_K31_PAD_PAST_BOUNDARY: the stop lies past the
                            # last prompt token, at a speculative position: keep
                            # the padded 1 + num_spec rows, so the step stays
                            # uniform (FULL graph on every DP rank). A stop AT the
                            # prompt end (its boundary checkpoint) drops the pad.
                            num_new_tokens = 1 + self.num_spec_tokens
                        if (
                            pad_spec_decode
                            and num_new_tokens != 1 + self.num_spec_tokens
                        ):
                            # Alignment clipped the placeholder rows. The split
                            # aligns prefill chunks, but the padded tail rows are
                            # speculative positions, not prefill tokens. A padded
                            # request must keep all 1 + num_spec rows or the
                            # sampler's row count stops matching its query rows,
                            # so drop the padding instead of shortening it.
                            num_new_tokens = 1
                            pad_spec_decode = False

                    # Schedule encoder inputs.
                    if request.has_encoder_inputs:
                        (
                            encoder_inputs_to_schedule,
                            num_new_tokens,
                            new_encoder_compute_budget,
                            external_load_encoder_input,
                            duplicate_encoder_inputs,
                            evictions,
                        ) = self._plan_encoder_inputs(
                            request,
                            num_computed_tokens,
                            num_new_tokens,
                            encoder_compute_budget,
                            shift_computed_tokens=self.num_prefill_lookahead,
                            publication_inputs=publication_inputs,
                        )

                    num_new_tokens = self._clip_prefill_chunk_end(
                        request, num_computed_tokens, num_new_tokens
                    )

                    if (
                        request.has_encoder_inputs
                        and not self.scheduler_config.enable_chunked_prefill
                        and not self.is_mm_encoder_only
                        and num_new_tokens > 0
                        and num_new_tokens < request.num_tokens - num_computed_tokens
                    ):
                        # Encoder cache pressure must not split a prompt that
                        # requires full prefill.
                        num_new_tokens = 0

                    if num_new_tokens == 0:
                        # The request cannot be scheduled. Release any encoder
                        # cache hits pinned before num_new_tokens dropped to 0,
                        # unless queued for mismatch error cleanup.
                        # Encoder-decoder models skip check_and_update_cache and
                        # their free() unconditionally adds slots.
                        if (
                            request.has_encoder_inputs
                            and not self.is_encoder_decoder
                            and request_id not in self.encoder_cache_mismatch_reqs
                        ):
                            self.encoder_cache_manager.free(request)
                        # Requeue it so it does not stall the requests behind it.
                        skip_request(request_queue)
                        continue

                    shardq_pages = self._shardq_context_pages(
                        request, num_computed_tokens, num_new_tokens
                    )
                    if shardq_pages and (
                        shardq_full
                        or self._shardq_overflows(shardq_step_pages, shardq_pages)
                    ):
                        # No later prefill joins the step. As when the token
                        # budget runs out, async KV loads may still start.
                        shardq_full = True
                        shardq_loads_only = True
                        if request_queue is self.async_kv_waiting:
                            # What the loads-only pass would do with it.
                            skip_request(request_queue)
                        continue

                # During async KV load, no forward pass is run yet.
                # Allocate speculative lookahead slots later to avoid
                # mismatching local and remote block counts.
                limit_lookahead_tokens = load_kv_async and self.num_lookahead_tokens > 0
                effective_lookahead_tokens = (
                    0 if limit_lookahead_tokens else self.num_lookahead_tokens
                )

                # Determine if we need to allocate cross-attention blocks.
                num_encoder_tokens = 0
                if (
                    self.is_encoder_decoder
                    and request.has_encoder_inputs
                    and encoder_inputs_to_schedule
                ):
                    num_encoder_tokens = sum(
                        request.get_num_encoder_embeds(i)
                        for i in encoder_inputs_to_schedule
                    )

                reserved_blocks = 0
                if load_kv_async:
                    # An async load holds its blocks for the whole transfer with
                    # no forward progress and isn't preemptible here. Admit it
                    # only if it fits in (free - other in-flight reservations)
                    # plus its own spec decode step blocks, to avoid deadlock and
                    # predictable preemptions.
                    reserved_blocks = (
                        self._inflight_prefill_reserved_blocks()
                        + self._spec_decode_step_blocks
                    )

                # Replayed tokens are already counted in the adopted hit; a
                # chunk that ends inside the replayed range needs no new slots.
                num_tokens_past_hit = max(num_new_tokens - num_replay_tokens, 0)
                k31_free_before = (
                    self.kv_cache_manager.block_pool.get_num_free_blocks()
                    if load_kv_async and k31_adm.fetch_max_blocks
                    else 0
                )
                new_blocks = self.kv_cache_manager.allocate_slots(
                    request,
                    num_tokens_past_hit,
                    num_new_computed_tokens=num_new_local_computed_tokens,
                    new_computed_blocks=new_computed_blocks,
                    num_lookahead_tokens=effective_lookahead_tokens,
                    num_external_computed_tokens=num_external_computed_tokens,
                    delay_cache_blocks=load_kv_async,
                    skip_zeroing_group_ids=(
                        self.connector.get_loaded_kv_cache_group_ids_for_prefix(
                            request, num_computed_tokens
                        )
                        if load_kv_async and self.connector is not None
                        else ()
                    ),
                    num_encoder_tokens=num_encoder_tokens,
                    full_sequence_must_fit=self.scheduler_reserve_full_isl,
                    reserved_blocks=reserved_blocks,
                    has_scheduled_reqs=bool(self.running),
                )

                if new_blocks is None:
                    # The request cannot be scheduled.

                    # NOTE: we need to untouch the request from the encode cache
                    # manager. Encoder-decoder models allocate only after scheduling.
                    if request.has_encoder_inputs and not self.is_encoder_decoder:
                        self.encoder_cache_manager.free(request)
                    stopped_on_kv = True
                    break

                # D-GATE (opt-in VLLM_K31_DGATE_ACK=1): this waiting
                # request now holds its KV blocks; list it in the next stats so
                # the frontend's admission-reserve ledger releases its promise
                # (that snapshot's kv_cache_usage already counts the blocks).
                if self._k31_dgate_ack is not None:
                    self._k31_dgate_ack.append(request.request_id)

                # KVTransfer: the connector uses this info to determine
                # if a load is needed. Note that
                # This information is used to determine if a load is
                # needed for this request.
                if self.connector is not None:
                    if load_kv_async and self.kv_checksum is not None:
                        self.kv_checksum.add_recv(
                            request, num_computed_tokens, num_external_computed_tokens
                        )
                    defer_load = (
                        load_kv_async
                        and self.defer_async_loads
                        and self.sched_step_seq > self.processed_step_seq
                    )
                    if defer_load:
                        request.last_sched_seq = self.sched_step_seq
                        self.deferred_loads[request_id] = (
                            self.sched_step_seq,
                            num_external_computed_tokens,
                            connector_prefix_cache_queries,
                            connector_prefix_cache_hits,
                        )
                    else:
                        self.connector.update_state_after_alloc(
                            request,
                            self.kv_cache_manager.get_blocks(request_id),
                            num_external_computed_tokens,
                        )
                    if (
                        self.connector_prefix_cache_stats is not None
                        and connector_prefix_cache_queries != 0
                        and not defer_load
                    ):
                        preempted = request.num_preemptions > 0
                        self.connector_prefix_cache_stats.record(
                            num_tokens=connector_prefix_cache_queries,
                            num_hits=connector_prefix_cache_hits,
                            preempted=preempted,
                            # The connector knows the tier only after the load
                            # plan above exists.
                            hits_by_source=(
                                self.connector.get_external_cache_hit_sources(
                                    request, connector_prefix_cache_hits
                                )
                                if connector_prefix_cache_hits and not preempted
                                else None
                            ),
                        )

                # Record at admission so unscheduled lookups are not counted.
                if did_prefix_cache_lookup:
                    self.kv_cache_manager.record_prefix_cache_stats(
                        request, num_new_local_computed_tokens
                    )

                if load_kv_async:
                    # If loading async, allocate memory and put request
                    # into the WAITING_FOR_REMOTE_KV state.
                    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
                    self._kv_transfer_req_ids.add(request.request_id)
                    num_async_kv_loads += 1
                    if k31_adm.fetch_max_blocks:
                        k31_adm.fetch_blocks[request.request_id] = max(
                            0,
                            k31_free_before
                            - self.kv_cache_manager.block_pool.get_num_free_blocks(),
                        )
                    # Set num_computed_tokens even though KVs are not yet loaded.
                    # request.num_computed_tokens will not be used anywhere until
                    # the request finished the KV transfer.
                    #
                    # If a transfer error is reported by the connector,
                    # request.num_computed_tokens will be re-set accordingly in
                    # _update_requests_with_invalid_blocks.
                    #
                    # When the transfer is finished, either successfully or not,
                    # request.num_computed_tokens will correctly reflect the number
                    # of computed tokens.
                    # _update_waiting_for_remote_kv will then cache
                    # only the successfully loaded tokens.
                    request.num_computed_tokens = num_computed_tokens
                    if self.aux_output_connector is not None:
                        self.aux_output_connector.request_loading(
                            request, num_computed_tokens
                        )
                    self._reserve_parked(request)
                    self._set_kv_fetch_stage(request, KV_FETCH_IN_PROGRESS)
                    skip_request(request_queue)
                    continue

                request = request_queue.pop_request()
                self.deferred_waiting.discard(request)
                self.running.append(request)
                if num_external_computed_tokens > 0:
                    # load_kv_async is False here
                    has_sync_kv_loads = True
                    self._sync_kv_load_blocks[request.request_id] = (
                        self.kv_cache_manager.get_block_ids_from_token(
                            request.request_id, num_new_local_computed_tokens
                        )
                    )
                if self.collect_stats:
                    request.record_event(
                        EngineCoreEventType.SCHEDULED, scheduled_timestamp
                    )
                # A resumed request is re-sent in full, like a new one: its
                # blocks were freed and its worker state dropped at preemption.
                if request.status not in (
                    RequestStatus.WAITING,
                    RequestStatus.PREEMPTED,
                ):
                    raise RuntimeError(f"Invalid request status: {request.status}")
                scheduled_new_reqs.append(request)

                if self.lora_config and request.lora_request:
                    scheduled_loras.add(request.lora_request.lora_int_id)
                req_to_new_blocks[request_id] = self.kv_cache_manager.get_blocks(
                    request_id
                )
                num_scheduled_tokens[request_id] = num_new_tokens
                if shardq_pages:
                    shardq_step_pages[request_id] = shardq_pages
                if sf_reserve_left > 0 and (
                    request.num_tokens - num_computed_tokens
                    <= self.short_prefill_first.short_tokens
                ):
                    sf_reserve_left = max(sf_reserve_left - num_new_tokens, 0)
                token_budget -= num_new_tokens
                input_budget -= num_new_tokens + draft_slots
                request.status = RequestStatus.RUNNING
                request.num_computed_tokens = num_computed_tokens
                self._set_kv_fetch_stage(request, None)
                drafts_needed = drafts_needed or not self._drafts_unused(
                    request, num_computed_tokens, num_new_tokens
                )
                if pad_spec_decode:
                    assert num_new_tokens == 1 + self.num_spec_tokens
                    scheduled_spec_decode_tokens[request_id] = [
                        -1
                    ] * self.num_spec_tokens
                # Track requests still prefilling after this chunk. A promoted load
                # also stays tracked until _update_after_schedule drops it.
                if (
                    num_computed_tokens + num_new_tokens < request.num_tokens
                    or request in self._parked_reservations
                ):
                    self._inflight_prefills.add(request)
                self._unreserve_parked(request)
                # Encoder-related.
                if publication_inputs and self.ec_connector is not None:
                    self.ec_connector.commit_cache_publication(
                        request,
                        publication_inputs,
                        num_computed_tokens,
                        num_computed_tokens + num_new_tokens,
                    )
                if encoder_inputs_to_schedule:
                    scheduled_encoder_inputs[request_id] = encoder_inputs_to_schedule
                    if iteration_details is not None:
                        num_scheduled_encoder_inputs += len(encoder_inputs_to_schedule)
                    encoder_compute_budget = new_encoder_compute_budget
                if encoder_inputs_to_schedule or external_load_encoder_input:
                    self._allocate_encoder_inputs(
                        request,
                        encoder_inputs_to_schedule or [],
                        external_load_encoder_input,
                        duplicate_encoder_inputs,
                        evictions,
                    )

            # re-queue requests skipped in this pass ahead of older skipped items.
            if step_skipped_kv_holding:
                self.kv_holding_waiting.prepend_requests(step_skipped_kv_holding)
            for request in step_started_kv_loads:
                self.kv_holding_waiting.add_request(request)
            if step_skipped_waiting:
                self.waiting.prepend_requests(step_skipped_waiting)
            if step_skipped_async_kv:
                self.async_kv_waiting.prepend_requests(step_skipped_async_kv)

            # DP prefill balancing: on a step that admitted prefills (release),
            # record whether it was capacity-bound.
            if not defer_prefills:
                _, num_waiting = self.get_request_counts()
                self.prefill_capacity_bound = num_waiting > len(self.deferred_waiting)
        if not defer_prefills:
            self.prefill_kv_stopped = stopped_on_kv

        self.encoder_cache_manager.restore_unused_evictions(
            {
                mm_hash: size
                for request in preempted_reqs
                for mm_hash, size in running_encoder_evictions.get(
                    request.request_id, ()
                )
            }
        )

        # Leftover budget fill (VLLM_LONG_PREFILL_FILL_BUDGET): the adaptive
        # long-prefill threshold also counts waiting requests whose KV is still
        # loading, so running chunks can stop at the threshold while the step
        # has budget no ready request can take. Grow those chunks, in running
        # order, through the same clips as above and one more allocate_slots
        # call for the larger chunk (no preemption: on a block shortage the
        # chunk keeps its first-pass size).
        if self.fill_long_prefill_budget:
            self._fill_stats[0] += 1
            if (
                token_budget > 0
                and (long_prefill_token_threshold > 0 or reserve_cut_req_ids)
                and not preempted_reqs
            ):
                for request in scheduled_running_reqs:
                    if token_budget <= 0 or input_budget <= draft_slots:
                        break
                    rid = request.request_id
                    cur = num_scheduled_tokens.get(rid, 0)
                    if (
                        (
                            cur != long_prefill_token_threshold
                            and rid not in reserve_cut_req_ids
                        )
                        or request.spec_token_ids
                        or request.has_encoder_inputs
                        or rid in scheduled_spec_decode_tokens
                    ):
                        continue
                    computed = request.num_computed_tokens
                    remaining = (
                        request.num_tokens_with_spec
                        + request.num_output_placeholders
                        - computed
                    )
                    want = min(
                        remaining,
                        cur + token_budget,
                        cur + input_budget - draft_slots,
                        self.max_model_len
                        - computed
                        - self.num_sampled_tokens_per_step,
                    )
                    if want <= cur:
                        continue
                    if rid in shardq_step_pages:
                        # Keep the step's prefill context within the DCP
                        # ShardQ workspace.
                        assert self.shardq_workspace_pages is not None
                        free_pages = self.shardq_workspace_pages - sum(
                            shardq_step_pages.values()
                        )
                        want = min(
                            want,
                            (shardq_step_pages[rid] + free_pages) * PAGE_TOKENS
                            - computed,
                        )
                        if want <= cur:
                            continue
                    if self.need_mamba_block_aligned_split:
                        want = self._mamba_block_aligned_split(request, want)
                    want = self._clip_prefill_chunk_end(request, computed, want)
                    if want <= cur:
                        continue
                    more_blocks = self.kv_cache_manager.allocate_slots(
                        request,
                        want,
                        num_lookahead_tokens=self.num_lookahead_tokens,
                    )
                    if more_blocks is None:
                        continue
                    extra = want - cur
                    if rid in shardq_step_pages:
                        shardq_step_pages[rid] = cdiv(computed + want, PAGE_TOKENS)
                    req_to_new_blocks[rid] = req_to_new_blocks[rid] + more_blocks
                    num_scheduled_tokens[rid] = want
                    token_budget -= extra
                    input_budget -= extra
                    drafts_needed = drafts_needed or not self._drafts_unused(
                        request, computed, want
                    )
                    self._fill_stats[1] += 1
                    self._fill_stats[2] += extra
            if self._fill_stats[0] % 2000 == 0:
                logger.debug(
                    "Long-prefill fill: %d schedule calls, %d chunks grown, %d tokens",
                    *self._fill_stats,
                )

        if self.short_prefill_first.enabled and not defer_prefills:
            self.short_prefill_first.record_step(
                prefill_reserve, len(reserve_cut_req_ids), logger
            )

        # Check if the scheduling constraints are satisfied.
        total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
        assert total_num_scheduled_tokens <= self.max_num_scheduled_tokens

        assert token_budget >= 0
        assert input_budget >= 0
        assert len(self.running) <= self.max_num_running_reqs
        # Since some requests in the RUNNING queue may not be scheduled in
        # this step, the total number of scheduled requests can be smaller than
        # len(self.running).
        assert len(scheduled_new_reqs) + len(scheduled_running_reqs) <= len(
            self.running
        )

        # Construct the scheduler output.
        new_reqs_data = [
            NewRequestData.from_request(
                req,
                req_to_new_blocks[req.request_id].get_block_ids(packed=True),
                req.prefill_token_ids,
                uses_mrope=self.model_uses_mrope,
                # Recomputing a failed KV load can roll a request back below them.
                strip_computed_prompt_embeds=self.connector is None
                or not self.recompute_kv_load_failures,
            )
            for req in scheduled_new_reqs
        ]

        with record_function_or_nullcontext("schedule: make_cached_request_data"):
            cached_reqs_data = self._make_cached_request_data(
                scheduled_running_reqs,
                num_scheduled_tokens,
                scheduled_spec_decode_tokens,
                req_to_new_blocks,
                iteration_details=iteration_details,
            )

        if iteration_details is not None:
            # Decode requests are counted in _make_cached_request_data()
            # Other scheduled requests - including new requests - are prefill
            iteration_details.num_prefill_requests = (
                len(num_scheduled_tokens) - iteration_details.num_decode_requests
            )
            iteration_details.num_prefill_tokens = (
                total_num_scheduled_tokens - iteration_details.num_decode_tokens
            )
            iteration_details.num_encoder_inputs = num_scheduled_encoder_inputs
            iteration_details.num_encoder_output_tokens = (
                self.max_num_encoder_input_tokens - encoder_compute_budget
            )
            if self.observability_config.enable_logging_iteration_details:
                iteration_details.scheduled_workload = make_scheduled_workload(
                    scheduled_new_reqs, scheduled_running_reqs, num_scheduled_tokens
                )

        # Mamba boundary states must be handed off with exact block ids;
        # they cannot be reconstructed from a connector's append-only block
        # table. Drained every step so stale offers cannot accumulate.
        boundary_state_offloads = self.kv_cache_manager.take_boundary_state_offloads()

        kv_connector_block_state = None
        if self.connector is not None:
            # Any request scheduled this step can become a connector job now,
            # not only the ones that were allocated blocks: a store save lands
            # on the step that fills a block, which allocated none.
            block_state_req_ids = set(num_scheduled_tokens)
            block_state_req_ids.update(
                req_id for req_id in boundary_state_offloads if req_id in self.requests
            )
            kv_connector_block_state = KVConnectorBlockState(
                req_ids=block_state_req_ids,
                resolve_block_ids=self.kv_cache_manager.get_block_ids,
                boundary_state_offloads=boundary_state_offloads,
            )

        kv_cache_block_copies, cow_retained_blocks = (
            self.kv_cache_manager.take_kv_cache_block_copies()
        )
        mamba_prefill_checkpoints, checkpoint_retained_blocks = (
            self.kv_cache_manager.take_mamba_prefill_checkpoints()
        )
        step_retained_blocks = cow_retained_blocks + checkpoint_retained_blocks
        if step_retained_blocks:
            # The copies and checkpoints run with this step's execution; the
            # first non-empty step at or after it gets seq `sched_step_seq + 1`
            # (0-token steps do not advance the seq), and its completion implies
            # they have run.
            self._free_cow_retained_blocks(
                step_retained_blocks, self.sched_step_seq + 1
            )
        pending_kv_cache_block_copies = kv_cache_block_copies or None
        pending_mamba_prefill_checkpoints = mamba_prefill_checkpoints or None

        # Dynamic speculative decoding: compute optimal K
        num_spec_tokens_to_schedule = self.num_spec_tokens
        if self.dynamic_sd_lookup is not None and len(num_scheduled_tokens) > 0:
            num_spec_tokens_to_schedule = self.dynamic_sd_lookup[
                len(num_scheduled_tokens)
            ]

        k31_ring_new = None
        if self._k31_swa_ring and scheduled_new_reqs:
            # VLLM_K31_SWA_RING: requests (re)entering the worker batch this step
            # copy their drafter window from staging blocks into the ring; the
            # blocks are freed once this step's output is back.
            k31_ring_new = [
                (req.request_id, req.num_preemptions) for req in scheduled_new_reqs
            ]
        scheduler_output = SchedulerOutput(
            scheduled_new_reqs=new_reqs_data,
            scheduled_cached_reqs=cached_reqs_data,
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=total_num_scheduled_tokens,
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            scheduled_encoder_inputs=scheduled_encoder_inputs,
            iteration_details=iteration_details,
            preempted_req_ids=self.reset_preempted_req_ids,
            # finished_req_ids is an existing state in the scheduler,
            # instead of being newly scheduled in this step.
            # It contains the request IDs that are finished in between
            # the previous and the current steps.
            finished_req_ids=self.finished_req_ids,
            free_encoder_mm_hashes=self.encoder_cache_manager.get_freed_mm_hashes(),
            encoder_cache_events=self.encoder_cache_manager.take_events() or None,
            encoder_cache_epoch=self._encoder_cache_epoch,
            encoder_input_updates=self._get_encoder_input_updates(
                num_scheduled_tokens, new_reqs_data, scheduled_encoder_inputs
            ),
            new_block_ids_to_zero=self._get_new_block_ids_to_zero(),
            has_sync_kv_loads=has_sync_kv_loads,
            has_pending_kv_transfers=bool(self._kv_transfer_req_ids),
            kv_cache_block_copies=pending_kv_cache_block_copies,
            mamba_prefill_checkpoints=pending_mamba_prefill_checkpoints,
            kv_connector_block_state=kv_connector_block_state,
            num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,
            skip_drafts=not drafts_needed,
        )
        if k31_ring_new:
            self._k31_ring_pending[id(scheduler_output)] = k31_ring_new

        # NOTE(Kuntai): this function is designed for multiple purposes:
        # 1. Plan the KV cache store
        # 2. Wrap up all the KV cache load / save ops into an opaque object
        # 3. Clear the internal states of the connector
        if self.defer_block_free:
            if total_num_scheduled_tokens > 0:
                scheduler_output.step_seq = self.sched_step_seq + 1
            scheduler_output.oldest_unprocessed_step_seq = self.processed_step_seq + 1
        if self._k31_kfree_scratch is not None:
            # K31_R2D_KFREE: the reserve (bound once by the worker) and each
            # scheduled request's incarnation, checked when its report is back.
            scheduler_output.k31_kfree_scratch = self._k31_kfree_scratch
            if num_scheduled_tokens:
                if len(self._k31_kfree_np) > 64:  # outputs never processed (aborts)
                    self._k31_kfree_np.pop(next(iter(self._k31_kfree_np)))
                self._k31_kfree_np[id(scheduler_output)] = {
                    rid: self.requests[rid].num_preemptions
                    for rid in num_scheduled_tokens
                    if rid in self.requests
                }
        if self.connector is not None:
            if self.kv_checksum is not None:
                self.kv_checksum.on_scheduled(scheduler_output, self.requests)
            meta = self._build_kv_connector_meta(self.connector, scheduler_output)
            scheduler_output.kv_connector_metadata = meta

        if self.aux_output_connector is not None:
            scheduler_output.aux_output_connector_metadata = (
                self.aux_output_connector.build_connector_meta(
                    scheduler_output, self.requests
                )
            )

        # Build the connector meta for ECConnector
        if self.ec_connector is not None:
            # Local encodes can be removed by same-step priority preemption.
            # Reserve their connector saves only after the batch is final.
            for req_id, input_ids in scheduled_encoder_inputs.items():
                request = self.requests[req_id]
                for input_id in input_ids:
                    self.ec_connector.commit_local_encode(request, input_id)
            ec_meta: ECConnectorMetadata = self.ec_connector.build_connector_meta(
                scheduler_output
            )
            scheduler_output.ec_connector_metadata = ec_meta

        # Connector-only block state must not be dispatched to workers.
        scheduler_output.kv_connector_block_state = None
        scheduler_output.kv_checksums_to_send = None

        # Advance the fence only for non-empty steps (those that actually
        # write KV and have their output processed later in update_from_output).
        if self.defer_block_free and total_num_scheduled_tokens > 0:
            self.sched_step_seq += 1

        if hold is not None:
            hold.on_scheduled(scheduler_output, self.requests)
        with record_function_or_nullcontext("schedule: update_after_schedule"):
            self._update_after_schedule(scheduler_output)
        if k31_adm.enabled:
            k31_adm.maybe_log(
                self.kv_cache_manager.block_pool.get_num_free_blocks(),
                len(self.running),
                sum(
                    1
                    for r in self.requests.values()
                    if r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                )
                if k31_adm.would_log()
                else -1,
            )
        if (
            self.skip_idle_steps
            and not total_num_scheduled_tokens
            and not self._has_decode_awaiting_cadence()
        ):
            self._idle_step = scheduler_output
        return scheduler_output

    def _build_kv_connector_meta(
        self, connector: KVConnectorBase_V1, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        return connector.build_connector_meta(scheduler_output)

    def _get_new_block_ids_to_zero(self) -> list[int] | None:
        # Drain new attention block ids every step so the manager-side list
        # does not grow unbounded; only kv-cache zeroing consumes them.
        new_block_ids_to_zero = self.kv_cache_manager.take_new_block_ids()
        if not self.needs_kv_cache_zeroing:
            return None
        return new_block_ids_to_zero or None

    def _preempt_request(
        self, request: Request, timestamp: float, drop_stale_output: bool = False
    ) -> None:
        """Preempt a request and put it back to the waiting queue.

        NOTE: The request should be popped from the running queue outside of this
        method.

        drop_stale_output: drop (rather than deliver) any in-flight output; used
        by reset_prefix_cache, whose same-step resume would otherwise deliver
        tokens out of order, and for connectors with a pending KV hand-off,
        which the preemption's block free would leave without valid KV.
        """
        assert request.status == RequestStatus.RUNNING, (
            "Only running requests can be preempted"
        )
        if self.aux_output_connector is not None:
            self.aux_output_connector.request_finished(request)
        self._free_request_blocks(request)
        self.encoder_cache_manager.free(request)
        self._pending_encoder_input_ids.pop(request.request_id, None)
        self._inflight_prefills.discard(request)
        request.status = RequestStatus.PREEMPTED
        request.num_computed_tokens = 0
        if request.spec_token_ids:
            request.spec_token_ids = []
        # Async scheduling: mark all in-flight output as stale. Its tokens are
        # still delivered on return (dropping them would perturb spec-decode
        # acceptance) but must not mutate the reset counters; each step drains
        # its share in update_from_output. num_in_flight_tokens already
        # includes any undrained stale share, so assign rather than accumulate.
        # An undrained drop-mode share stays dropped: its positions have
        # already been resampled.
        request.drop_stale_output = drop_stale_output or (
            request.drop_stale_output and request.num_stale_output_tokens > 0
        )
        request.num_stale_output_tokens = request.num_in_flight_tokens
        request.num_output_placeholders = 0
        request.num_output_placeholder_steps = 0
        request.num_preemptions += 1
        # Report the requeued work now, before the request runs again.
        if (
            self.scheduler_config.enable_prefill_progress
            and request.prefill_progress_report_interval > 0
            and request.num_output_tokens == 0
        ):
            request.prefill_remaining_token_num = None
            request.prefill_progress_report_interval = 0
            self._pending_prefill_progress[request.request_id] = (
                request.client_index,
                request.num_tokens,
            )
        if self.collect_stats:
            self._num_preempted_reqs += 1
            request.record_event(EngineCoreEventType.PREEMPTED, timestamp)

        # Put the request back to the waiting queue.
        self.waiting.prepend_request(request)
        self.reset_preempted_req_ids.add(request.request_id)

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        # Advance the number of computed tokens for the request AFTER
        # the request is scheduled.
        # 1. The scheduler_output of the current step has to include the
        #    original number of scheduled tokens to determine input IDs.
        # 2. Advance the number of computed tokens here allowing us to
        #    schedule the prefill request again immediately in the next
        #    scheduling step.
        # 3. If some tokens (e.g. spec tokens) are rejected later, the number of
        #    computed tokens will be adjusted in update_from_output.
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        for req_id, num_scheduled_token in num_scheduled_tokens.items():
            request = self.requests[req_id]
            request.num_computed_tokens += num_scheduled_token
            request.num_in_flight_tokens += num_scheduled_token
            if self.defer_block_free:
                # Record the in-flight step, to fence deferred block freeing.
                request.last_sched_seq = self.sched_step_seq
            request.is_prefill_chunk = request.num_computed_tokens < (
                request.num_tokens + request.num_output_placeholders
            )
            scheduler_output.has_structured_output_requests |= (
                request.use_structured_output and not request.is_prefill_chunk
            )
            # Drop from the in-flight-prefill set once it's no longer prefilling.
            if not request.is_prefill_chunk:
                self._inflight_prefills.discard(request)
            # Safe before the step runs: a freed entry stays in the worker's
            # cache until a later step evicts it, and the worker runs steps
            # in order.
            if request.has_encoder_inputs:
                self._free_encoder_inputs(request)

        # Clear the finished and preempted request IDs.
        # NOTE: We shouldn't just clear() here because it will also affect
        # the scheduler output.
        self.finished_req_ids = set()
        self.reset_preempted_req_ids = set()

    def _update_request_as_session(
        self, session: Request, update: StreamingUpdate
    ) -> bool:
        """Updates the waiting session with the next streaming update.

        Discards the last sampled output token from the prior input chunk.
        Returns False if the update was dropped for exceeding max_model_len.
        """
        new_num_tokens = session.num_tokens - 1 + len(update.prompt_token_ids or ())
        if new_num_tokens + self.num_sampled_tokens_per_step > self.max_model_len:
            logger.warning(
                "Dropping streaming update for request %s: session would "
                "exceed max_model_len=%d.",
                session.request_id,
                self.max_model_len,
            )
            self.dropped_streaming_updates.append(session)
            return False

        # Keep all output tokens but the final sampled one.
        keep_end = session.num_tokens - 1
        assert keep_end >= session.num_computed_tokens
        del session._all_token_ids[keep_end:]
        del session.block_hashes[keep_end // self.hash_block_size :]
        session._output_token_ids.clear()
        assert session.prompt_token_ids is not None
        # Extend prompt with kept output tokens.
        extend_from_slice(
            session.prompt_token_ids,
            session._all_token_ids,
            session.num_prompt_tokens,
            keep_end,
        )

        if update.mm_features:
            base = session.num_tokens
            for mm_feature in update.mm_features:
                mm_feature.mm_position = replace(
                    mm_feature.mm_position, offset=mm_feature.mm_position.offset + base
                )
            session.mm_features.extend(update.mm_features)

        session._all_token_ids.extend(update.prompt_token_ids or ())
        session.prompt_token_ids.extend(update.prompt_token_ids or ())
        # Update block hashes for the new tokens.
        session.update_block_hashes()
        session.num_prompt_tokens = len(session.prompt_token_ids)
        session.arrival_time = update.arrival_time
        session.sampling_params = update.sampling_params
        session.prefix_cache_hit_limit = session.get_prefix_cache_hit_limit()
        session.max_tokens = update.max_tokens
        if session.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
            self.num_waiting_for_streaming_input -= 1
        session.status = RequestStatus.WAITING
        self._refresh_queued_workload(session)

        if self.collect_stats:
            session.record_event(EngineCoreEventType.QUEUED)
        return True

    def _emit_dropped_streaming_updates(
        self, outputs: dict[int, list[EngineCoreOutput]]
    ) -> None:
        # End the reply to each dropped update with an empty turn.
        for req in self.dropped_streaming_updates:
            outputs[req.client_index].append(
                EngineCoreOutput(req.request_id, [], finish_reason=FinishReason.LENGTH)
            )
        self.dropped_streaming_updates.clear()

    def _make_cached_request_data(
        self,
        running_reqs: list[Request],
        num_scheduled_tokens: dict[str, int],
        spec_decode_tokens: dict[str, list[int]],
        req_to_new_blocks: dict[str, KVCacheBlocks],
        iteration_details: IterationDetails | None = None,
    ) -> CachedRequestData:
        req_ids: list[str] = []
        new_token_ids: list[list[int]] = []
        new_block_ids: list[tuple[list[int], ...] | None] = []
        num_computed_tokens: list[int] = []
        num_output_tokens: list[int] = []

        for req in running_reqs:
            req_id = req.request_id
            req_ids.append(req_id)
            is_prefill = req.is_prefill_chunk
            # NOTE: In PP+async scheduling, we consume token ids via a direct GPU
            # broadcast path (`input_batch.prev_sampled_token_ids`), so we can
            # omit this payload.
            if self.use_pp and not self.scheduler_config.async_scheduling:
                # When using PP, the scheduler sends the sampled tokens back,
                # because there's no direct communication between the first-
                # stage worker and the last-stage worker. Otherwise, we don't
                # need to send the sampled tokens back because the model runner
                # will cache them.
                num_tokens = num_scheduled_tokens[req_id] - len(
                    spec_decode_tokens.get(req_id, ())
                )
                token_ids = req.all_token_ids[
                    req.num_computed_tokens : req.num_computed_tokens + num_tokens
                ]
                new_token_ids.append(token_ids)
            new_block_ids.append(
                req_to_new_blocks[req_id].get_block_ids(allow_none=True)
            )
            num_computed_tokens.append(req.num_computed_tokens)
            num_output_tokens.append(
                req.num_output_tokens + req.num_output_placeholders
            )
            if iteration_details is not None and not is_prefill:
                # Count decode requests here; all other scheduled reqs are prefills
                iteration_details.num_decode_requests += 1
                iteration_details.num_decode_tokens += num_scheduled_tokens[req_id]

        return CachedRequestData(
            req_ids=req_ids,
            new_token_ids=new_token_ids,
            new_block_ids=new_block_ids,
            num_computed_tokens=num_computed_tokens,
            num_output_tokens=num_output_tokens,
        )

    def _reject_on_encoder_cache_embed_mismatch(
        self,
        request: Request,
        input_id: int,
        identifier: str,
        cached_num_encoder_embeds: int,
        requested_num_encoder_embeds: int,
    ) -> bool:
        if cached_num_encoder_embeds == requested_num_encoder_embeds:
            return False
        logger.warning(
            "Encoder cache entry for multimodal identifier %r holds %d "
            "embeddings, but request %s input %d expects %d. A client-provided "
            "multimodal UUID may have been reused for different content.",
            identifier,
            cached_num_encoder_embeds,
            request.request_id,
            input_id,
            requested_num_encoder_embeds,
        )
        self.encoder_cache_mismatch_reqs.add(request.request_id)
        return True

    def _reject_on_missing_encoder_input(self, request: Request, input_id: int) -> bool:
        """Fail a request whose item would be encoded here with no input.

        A metadata-only item (the consumer side of EPD) can only be served from
        the EC connector or from transferred KV. When neither covers it, such as
        an EC miss or a KV consumer recomputing a failed load, scheduling a
        local encode would hand the model no pixels and kill the engine core.
        """
        mm_config = self.vllm_config.model_config.multimodal_config
        if (
            mm_config is None
            or not mm_config.allow_missing_mm_embeddings
            or self.is_encoder_decoder
        ):
            return False
        if self._ec_metadata_resolver is None:
            self._ec_metadata_resolver = PlaceholderMetadataResolver(
                self.vllm_config.model_config
            )
        feature = request.mm_features[input_id]
        if self._ec_metadata_resolver.has_encoder_input(feature):
            return False
        logger.warning(
            "Request %s input %d (identifier %r) has only placeholder metadata "
            "and neither the EC connector nor transferred KV covers it; failing "
            "the request instead of encoding it with no input.",
            request.request_id,
            input_id,
            feature.identifier,
        )
        self.encoder_cache_mismatch_reqs.add(request.request_id)
        return True

    def _allocate_encoder_inputs(
        self,
        request: Request,
        local_input_ids: list[int],
        external_load_ids: list[int],
        duplicate_input_ids: list[int],
        pending_evictions: list[tuple[str, int]],
    ) -> None:
        self.encoder_cache_manager.commit_evictions(pending_evictions)
        for input_ids, external_load in (
            (external_load_ids, True),
            (local_input_ids, False),
        ):
            for input_id in input_ids:
                self.encoder_cache_manager.allocate(request, input_id)
                if self.ec_connector is not None:
                    self.ec_connector.on_encoder_cache_allocated(
                        request, input_id, external_load=external_load
                    )

        for input_id in duplicate_input_ids:
            self.encoder_cache_manager.check_and_update_cache(request, input_id)

    def _plan_encoder_inputs(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
        encoder_compute_budget: int,
        shift_computed_tokens: int,
        *,
        publication_inputs: list[int] | None = None,
        new_cache_hits: list[int] | None = None,
    ) -> tuple[list[int], int, int, list[int], list[int], list[tuple[str, int]]]:
        with self.encoder_cache_manager.plan_evictions() as evictions:
            inputs = self._try_schedule_encoder_inputs(
                request,
                num_computed_tokens,
                num_new_tokens,
                encoder_compute_budget,
                shift_computed_tokens=shift_computed_tokens,
                pending_evictions=evictions,
                publication_inputs=publication_inputs,
                new_cache_hits=new_cache_hits,
            )
        return (*inputs, evictions)

    def _try_schedule_encoder_inputs(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
        encoder_compute_budget: int,
        shift_computed_tokens: int = 0,
        *,
        pending_evictions: list[tuple[str, int]] | None = None,
        publication_inputs: list[int] | None = None,
        new_cache_hits: list[int] | None = None,
    ) -> tuple[list[int], int, int, list[int], list[int]]:
        """Determine which encoder inputs need to be scheduled in the current step,
        and update `num_new_tokens` and encoder token budget accordingly.

        An encoder input will be scheduled if:
        - Its output tokens overlap with the range of tokens being computed
        in this step, i.e.,
        [num_computed_tokens, num_computed_tokens + num_new_tokens).
        - It is not already computed and stored in the encoder cache.
        - It is not exist on remote encoder cache (via ECConnector)
        - There is sufficient encoder token budget to process it.
        - The encoder cache has space to store it.

        If an encoder input cannot be scheduled due to cache or budget
        limitations, the method adjusts `num_new_tokens` to schedule only the
        decoder tokens up to just before the unschedulable encoder input.

        Note that num_computed_tokens includes both locally cached
        blocks and externally cached blocks (via KVConnector).
        """
        if num_new_tokens == 0 or not request.has_encoder_inputs:
            return [], num_new_tokens, encoder_compute_budget, [], []
        encoder_inputs_to_schedule: list[int] = []
        mm_features = request.mm_features
        assert mm_features is not None
        assert len(mm_features) > 0
        external_load_encoder_input = []
        duplicate_encoder_inputs = []

        # NOTE: since scheduler operates on the request level (possibly with
        # multiple encoder inputs per request), we need to create temporary
        # trackers for accounting at the encoder input level.
        mm_hashes_to_schedule: dict[str, int] = {}
        num_embeds_to_schedule = 0

        encoder_window_end = (
            num_computed_tokens + num_new_tokens + shift_computed_tokens
        )
        lo, hi = get_mm_features_in_window(
            mm_features,
            start=num_computed_tokens,
            end=encoder_window_end,
        )
        # For encoder-decoder, all inputs sit at start_pos=0, so lo=0 always.
        if self.is_encoder_decoder:
            lo = 0

        cached_inputs = set()
        if (
            self.ec_connector is not None
            and request.ec_transfer_params
            and not self.is_encoder_decoder
        ):
            cached_inputs = {
                i
                for i in range(lo, hi)
                if self.encoder_cache_manager.get_cached_num_encoder_embeds(request, i)
                == request.get_num_encoder_embeds(i)
            }

        for i in range(lo, hi):
            mm_feature = mm_features[i]
            start_pos = mm_feature.mm_position.offset
            num_encoder_tokens = mm_feature.mm_position.length
            num_encoder_embeds = mm_feature.mm_position.get_num_embeds()
            item_identifier = mm_feature.identifier

            if self.is_encoder_decoder and num_computed_tokens > 0:
                assert start_pos == 0, (
                    "Encoder input should be processed at the beginning of "
                    "the sequence when encoder-decoder models are used."
                )
                # Encoder input has already been computed
                # The calculation here is a bit different. We don't turn encoder
                # output into tokens that get processed by the decoder and
                # reflected in num_computed_tokens. Instead, start_pos reflects
                # the position where we need to ensure we calculate encoder
                # inputs. This should always be 0 to ensure we calculate encoder
                # inputs before running the decoder.  Once we've calculated some
                # decoder tokens (num_computed_tokens > 0), then we know we
                # already calculated encoder inputs and can skip here.
                continue

            # If no encoder input chunking is allowed, we do not want to
            # partially schedule a multimodal item. If the scheduled range would
            # only cover part of the mm input, roll back to before the mm item.
            if (
                self.scheduler_config.disable_chunked_mm_input
                and not self.is_encoder_decoder
                and (num_computed_tokens + num_new_tokens)
                < (start_pos + num_encoder_tokens)
            ):
                if num_computed_tokens < start_pos:
                    # Account for EAGLE shift when rolling back to avoid
                    # encoder cache miss. This ensures the scheduled range
                    # stops before start_pos even with the shift.
                    num_new_tokens = max(
                        0, start_pos - (num_computed_tokens + shift_computed_tokens)
                    )
                else:
                    # The chunk starts on or inside the item (a prefix cache hit
                    # can end inside it), so there is nothing to roll back to.
                    # Schedule nothing until the rest of the item fits.
                    num_new_tokens = 0
                break

            if not self.is_encoder_decoder:
                # We are not using the encoder cache for encoder-decoder models,
                # yet.
                if item_identifier in mm_hashes_to_schedule:
                    scheduled_num_encoder_embeds = mm_hashes_to_schedule[
                        item_identifier
                    ]
                    if self._reject_on_encoder_cache_embed_mismatch(
                        request,
                        i,
                        item_identifier,
                        scheduled_num_encoder_embeds,
                        num_encoder_embeds,
                    ):
                        return [], 0, encoder_compute_budget, [], []
                    # The same encoder input has already been scheduled in the
                    # current step.
                    duplicate_encoder_inputs.append(i)
                    continue

                cached_num_encoder_embeds = (
                    self.encoder_cache_manager.get_cached_num_encoder_embeds(request, i)
                )
                if cached_num_encoder_embeds is not None and (
                    self._reject_on_encoder_cache_embed_mismatch(
                        request,
                        i,
                        item_identifier,
                        cached_num_encoder_embeds,
                        num_encoder_embeds,
                    )
                ):
                    return [], 0, encoder_compute_budget, [], []

                already_referenced = (
                    new_cache_hits is None
                    or i in self.encoder_cache_manager.get_cached_input_ids(request)
                )
                if self.encoder_cache_manager.check_and_update_cache(request, i):
                    if new_cache_hits is not None and not already_referenced:
                        new_cache_hits.append(i)
                    # The encoder input is already computed and cached from a
                    # previous step.
                    continue

            start_idx_rel = max(0, num_computed_tokens - start_pos)
            end_idx_rel = min(num_encoder_tokens, encoder_window_end - start_pos)
            curr_embeds_start, curr_embeds_end = (
                mm_feature.mm_position.get_embeds_indices_in_range(
                    start_idx_rel, end_idx_rel
                )
            )
            if curr_embeds_start == curr_embeds_end:
                continue

            if publication_inputs is not None and self.ec_connector is not None:
                publication_num_embeds = self.ec_connector.get_cache_publication_rows(
                    request, i
                )
                if publication_num_embeds is not None:
                    if self._reject_on_encoder_cache_embed_mismatch(
                        request,
                        i,
                        item_identifier,
                        publication_num_embeds,
                        num_encoder_embeds,
                    ):
                        return [], 0, encoder_compute_budget, [], []
                    publication_inputs.append(i)
                    mm_hashes_to_schedule[item_identifier] = num_encoder_embeds
                    continue

            # Earlier allocations may evict a runner hit. If the connector
            # still needs to fetch it, retry admission on the next step.
            needs_readmission = (
                i in cached_inputs
                and self.ec_connector is not None
                and self.ec_connector.requires_encoder_cache_readmission(request, i)
            )
            load_from_connector = (
                not needs_readmission
                and self.ec_connector is not None
                and self.ec_connector.has_cache_item(item_identifier)
            )
            # External loads need cache space but consume no encoder compute.
            if needs_readmission or not self.encoder_cache_manager.can_allocate(
                request,
                i,
                num_encoder_embeds if load_from_connector else encoder_compute_budget,
                num_embeds_to_schedule,
                pending_evictions=pending_evictions,
            ):
                # The encoder cache is full or the encoder budget is exhausted.
                # NOTE(woosuk): We assume that the encoder input tokens should
                # be processed altogether, as the encoder usually uses
                # bidirectional attention.
                if num_computed_tokens < start_pos:
                    # We only schedule the decoder tokens just before the
                    # encoder input. No drafter shift here: its read-ahead into
                    # this unencoded input falls back to token embeddings.
                    num_new_tokens = min(
                        num_new_tokens, start_pos - num_computed_tokens
                    )
                else:
                    # Because of prefix caching, num_computed_tokens is greater
                    # than start_pos even though its encoder input is not
                    # available. In this case, we can't schedule any token for
                    # the request in this step.
                    num_new_tokens = 0
                break

            if load_from_connector:
                mm_hashes_to_schedule[item_identifier] = num_encoder_embeds
                external_load_encoder_input.append(i)
                num_embeds_to_schedule += num_encoder_embeds
                continue

            if self._reject_on_missing_encoder_input(request, i):
                return [], 0, encoder_compute_budget, [], []

            num_embeds_to_schedule += num_encoder_embeds
            encoder_compute_budget -= num_encoder_embeds
            mm_hashes_to_schedule[item_identifier] = num_encoder_embeds
            encoder_inputs_to_schedule.append(i)

        return (
            encoder_inputs_to_schedule,
            num_new_tokens,
            encoder_compute_budget,
            external_load_encoder_input,
            duplicate_encoder_inputs,
        )

    def get_grammar_bitmask(
        self, scheduler_output: SchedulerOutput
    ) -> GrammarOutput | None:
        # Collect list of scheduled request ids that use structured output.
        # The corresponding rows of the bitmask will be in this order.
        if not scheduler_output.has_structured_output_requests:
            return None

        structured_output_request_ids = [
            req_id
            for req_id in scheduler_output.num_scheduled_tokens
            if (req := self.requests.get(req_id))
            and (req.use_structured_output and not req.is_prefill_chunk)
        ]
        if not structured_output_request_ids:
            return None

        bitmask = self.structured_output_manager.grammar_bitmask(
            self.requests,
            structured_output_request_ids,
            scheduler_output.scheduled_spec_decode_tokens,
        )
        return GrammarOutput(structured_output_request_ids, bitmask)

    def _k31_ring_release(self, scheduler_output: SchedulerOutput) -> None:
        """VLLM_K31_SWA_RING: this step's GPU work (incl. the worker's staging
        -> ring copies) has completed; free the drafter staging blocks of the
        requests that entered the batch in it, unless they were preempted and
        re-admitted since (their new staging blocks are not copied yet)."""
        pending = self._k31_ring_pending.pop(id(scheduler_output), None)
        if not pending:
            return
        for req_id, num_preemptions in pending:
            request = self.requests.get(req_id)
            if (
                request is None
                or request.status != RequestStatus.RUNNING
                or request.num_preemptions != num_preemptions
            ):
                continue
            self._k31_ring_freed += self.kv_cache_manager.k31_ring_release(req_id)

    # --- K31_R2D_KFREE ------------------------------------
    def _k31_kfree_init(self) -> None:
        """K31_R2D_KFREE (D pools with K31_MKDEP_R2D=1,
        align-mode Mamba): reserve one scratch block per worker request slot
        (the worker's non-R2d steps run kfree rows there) and track reports."""
        self._k31_kfree_scratch: list[int] | None = None
        self._k31_kfree_np: dict[int, dict[str, int]] = {}
        self._k31_kfree_stats = {"released": 0, "blocks": 0, "stale": 0, "t": 0.0}
        if os.environ.get("K31_R2D_KFREE", "0") in ("", "0"):
            return
        if os.environ.get("K31_MKDEP_R2D", "0") != "1" or not (
            self.has_mamba_layers and self.cache_config.enable_prefix_caching
        ):
            logger.warning(
                "K31_R2D_KFREE: needs K31_MKDEP_R2D=1 and align-mode Mamba; off"
            )
            return
        slots = (
            int(os.environ.get("K31_MKDEP_R2D_REQS", "0") or 0)
            or self.scheduler_config.max_num_seqs
        )
        # d1: K31_R2D_KFREE_SCRATCH=F reserves a floor
        # of F < slots scratch blocks; the worker's stock steps then run kfree
        # rows in waves of F (FULL steps never address the scratch). Unset (or
        # >= slots) = one block per request slot, as before.
        nscr = _k31_kfree_scratch_floor(slots)
        blocks = self.kv_cache_manager.k31_kfree_reserve(nscr)
        self._k31_kfree_scratch = [b.block_id for b in blocks]
        self._k31_kfree_reserved = blocks  # held for the engine's lifetime
        logger.info(
            "K31_R2D_KFREE: reserved %d scratch blocks (%d .. %d) of %d "
            "(%d request slots)",
            nscr,
            self._k31_kfree_scratch[0],
            self._k31_kfree_scratch[-1],
            self.kv_cache_manager.block_pool.num_gpu_blocks,
            slots,
        )

    def _k31_kfree_apply(
        self, scheduler_output: SchedulerOutput, model_runner_output
    ) -> None:
        """K31_R2D_KFREE: the worker reports the requests whose KDA state moved
        into the R2d regions in this (completed) step. Release their Mamba
        blocks unless they left or were preempted (and possibly re-admitted)
        since the step was scheduled; the blocks return to the pool once every
        in-flight step has completed (the deferred-free fence)."""
        snap = self._k31_kfree_np.pop(id(scheduler_output), None)
        ids = getattr(model_runner_output, "k31_kfree_req_ids", None)
        st = self._k31_kfree_stats
        if ids and snap is not None:
            for rid in ids:
                request = self.requests.get(rid)
                if (
                    request is None
                    or request.status != RequestStatus.RUNNING
                    or snap.get(rid) != request.num_preemptions
                ):
                    st["stale"] += 1
                    continue
                blocks = self.kv_cache_manager.k31_kfree_release(rid)
                st["released"] += 1
                st["blocks"] += len(blocks)
                if not blocks:
                    continue
                blocks.reverse()  # evict the newest states first
                if self.defer_block_free and self.sched_step_seq > self.processed_step_seq:
                    self.deferred_frees.append((self.sched_step_seq, blocks))
                else:
                    self.kv_cache_manager.block_pool.free_blocks(blocks)
        now = time.monotonic()
        if now - st["t"] >= 60:
            st["t"] = now
            logger.info(
                "K31_R2D_KFREE: released %d requests / %d blocks (stale reports %d); "
                "free blocks %d",
                st["released"],
                st["blocks"],
                st["stale"],
                self.kv_cache_manager.block_pool.get_num_free_blocks(),
            )

    # --- end ---------------------------------------------------

    def _report_prefill_progress(self, request: Request) -> int | None:
        """This step's report, or None when it is not due yet."""
        if request.prefill_progress_report_interval == 0:
            # Fixed interval from the total prompt length; a coarse report is
            # enough for routing.
            request.prefill_progress_report_interval = max(
                1,
                -(-request.num_tokens // PREFILL_PROGRESS_UPDATES_PER_REQUEST),
            )
        computed = max(0, request.num_computed_tokens - request.num_in_flight_tokens)
        remaining = max(0, request.num_tokens - computed)
        if remaining <= 0:
            # Zero is a state change, never throttled. Keep the interval so a
            # later preemption still knows this request was reporting.
            request.prefill_remaining_token_num = None
            return 0
        last = request.prefill_remaining_token_num
        if (
            last is not None
            and 0 <= last - remaining < request.prefill_progress_report_interval
        ):
            return None
        request.prefill_remaining_token_num = remaining
        return remaining

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        if self._k31_ring_pending:
            self._k31_ring_release(scheduler_output)
        # A step with tokens can make schedule() produce work again.
        if (
            scheduler_output.total_num_scheduled_tokens
            or scheduler_output is self._idle_step
        ):
            self._idle_step = None
        sampled_token_ids = model_runner_output.sampled_token_ids
        logprobs = model_runner_output.logprobs
        prompt_logprobs_dict = model_runner_output.prompt_logprobs_dict
        prompt_token_id_logprobs_dict = (
            model_runner_output.prompt_token_id_logprobs_dict
        )
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        num_drafted_tokens_per_req = model_runner_output.num_drafted_tokens_per_req
        num_verified_tokens_per_req = model_runner_output.num_verified_tokens_per_req
        pooler_outputs = model_runner_output.pooler_output
        num_nans_in_logits = model_runner_output.num_nans_in_logits
        kv_connector_output = model_runner_output.kv_connector_output
        ec_connector_output = model_runner_output.ec_connector_output
        cudagraph_stats = model_runner_output.cudagraph_stats
        if self.aux_output_connector is not None:
            self.aux_output_connector.objects_dropped(
                model_runner_output.aux_dropped_objects
            )

        if self.prefill_hold is not None:
            self.prefill_hold.on_step_finished(scheduler_output)

        # Every GPU write enqueued by this and earlier steps has completed, so it is
        # safe to return deferred-free blocks to the pool.
        if self.defer_block_free and scheduler_output.total_num_scheduled_tokens > 0:
            self.processed_step_seq += 1
            self._drain_deferred_frees()
            self._drain_deferred_loads()
        if self._k31_kfree_scratch is not None:
            self._k31_kfree_apply(scheduler_output, model_runner_output)

        perf_stats: PerfStats | None = None
        if self.perf_metrics and self.perf_metrics.is_enabled():
            perf_stats = self.perf_metrics.get_step_perf_stats_per_gpu(scheduler_output)

        outputs: dict[int, list[EngineCoreOutput]] = defaultdict(list)
        # Per client: (output index, request index, num positions) of the
        # outputs with sample logprobs, gathered into one batch per client.
        logprob_rows: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
        # Updates dropped on arrival precede outputs of any later update.
        self._emit_dropped_streaming_updates(outputs)
        enable_prefill_progress = self.scheduler_config.enable_prefill_progress
        pending_progress = self._pending_prefill_progress
        self._pending_prefill_progress = {}

        spec_decoding_stats: SpecDecodingStats | None = None

        failed_kv_load_req_ids: set[str] = set()
        # Requests failed by a 'fail' policy (top-level or per-leg); a subset of
        # failed_kv_load_req_ids, which also holds rescheduled (recompute) ones.
        kv_load_error_req_ids: set[str] = set()
        if kv_connector_output and self.kv_checksum is not None:
            # Adds the loads that fail verification to failed_recving.
            self.kv_checksum.update_from_output(kv_connector_output)
        if kv_connector_output and kv_connector_output.failed_recving:
            _err = self._handle_failed_recving(kv_connector_output.failed_recving)
            failed_kv_load_req_ids.update(_err)
            kv_load_error_req_ids.update(_err)
        if kv_connector_output and kv_connector_output.failed_sync_recving:
            _skip, _err = self._handle_failed_sync_recving(
                kv_connector_output.failed_sync_recving
            )
            failed_kv_load_req_ids.update(_skip)
            kv_load_error_req_ids.update(_err)
        if self.connector is not None and self._sync_kv_load_blocks:
            for req_id in [
                r for r in self._sync_kv_load_blocks if r in num_scheduled_tokens
            ]:
                del self._sync_kv_load_blocks[req_id]
        if kv_connector_output and kv_connector_output.invalid_block_ids:
            # These blocks contain externally computed tokens that failed to
            # load. Identify affected requests and adjust their computed token
            # count to trigger recomputation of the invalid blocks.
            _skip, _err = self._handle_invalid_blocks(
                kv_connector_output.invalid_block_ids
            )
            failed_kv_load_req_ids.update(_skip)
            kv_load_error_req_ids.update(_err)
        if kv_connector_output and kv_connector_output.mrope_position_deltas:
            # Record before the loop below can finish (and free) a request.
            for req_id, delta in kv_connector_output.mrope_position_deltas.items():
                if (request := self.requests.get(req_id)) is not None:
                    request.mrope_position_delta = delta
        # NOTE(woosuk): As len(num_scheduled_tokens) can be up to 1K or more,
        # the below loop can be a performance bottleneck. We should do our best
        # to avoid expensive operations inside the loop.
        stopped_running_reqs: set[Request] = set()
        stopped_preempted_reqs: set[Request] = set()
        # Stopped resumable requests to re-enqueue, in output order.
        continuing_reqs: list[Request] = []
        # The worker's output order follows its batch, not num_scheduled_tokens.
        req_indices = {
            req_id: i for i, req_id in enumerate(model_runner_output.req_ids)
        }
        for req_id, num_tokens_scheduled in num_scheduled_tokens.items():
            assert num_tokens_scheduled > 0
            request = self.requests.get(req_id)
            output_is_stale = False
            if request is not None:
                request.num_in_flight_tokens -= num_tokens_scheduled
                # Drain any stale share (see _preempt_request) in lockstep.
                if request.num_stale_output_tokens > 0:
                    output_is_stale = True
                    request.num_stale_output_tokens -= num_tokens_scheduled
                    assert request.num_stale_output_tokens >= 0
                # In-flight is settled, so this step's tokens count as done.
                if (
                    enable_prefill_progress
                    and request.num_output_tokens == 0
                    and not request.is_finished()
                ):
                    progress = self._report_prefill_progress(request)
                    if progress is not None:
                        pending_progress[request.request_id] = (
                            request.client_index,
                            progress,
                        )
            if failed_kv_load_req_ids and req_id in failed_kv_load_req_ids:
                # skip failed or rescheduled requests from KV load failure
                continue
            if request is None or request.is_finished():
                # The request is already finished. This can happen if the
                # request is aborted while the model is executing it (e.g.,
                # in pipeline parallelism or in async scheduling).
                # NOTE(Kuntai): When delay_free_blocks=True (for async KV
                # cache transfer in KV connector), the aborted request will not
                # be set to None (in order to finish async KV transfer).
                # In this case, we use is_finished() to check.
                continue

            # Drop-mode stale output (same-step resume) is discarded entirely.
            if output_is_stale and request.drop_stale_output:
                continue

            req_index = req_indices[req_id]
            generated_token_ids = (
                sampled_token_ids[req_index] if sampled_token_ids else []
            )

            scheduled_spec_token_ids = (
                scheduler_output.scheduled_spec_decode_tokens.get(req_id)
            )
            if (not output_is_stale and request.num_output_placeholder_steps > 0) and (
                generated_token_ids or scheduled_spec_token_ids
            ):
                # Not a prefill chunk, so this step added placeholders.
                request.num_output_placeholder_steps -= 1
            if scheduled_spec_token_ids and (
                generated_token_ids or self.num_sampled_tokens_per_step == 0
            ):
                if num_drafted_tokens_per_req is not None:
                    assert num_verified_tokens_per_req is not None
                    num_draft_tokens = num_drafted_tokens_per_req[req_index]
                    num_verified = num_verified_tokens_per_req[req_index]
                else:
                    # The (out-of-tree) model runner does not report the counts.
                    num_draft_tokens = num_verified = len(scheduled_spec_token_ids)
                num_sampled = self.num_sampled_tokens_per_step
                num_accepted = max(len(generated_token_ids) - num_sampled, 0)
                num_rejected = len(scheduled_spec_token_ids) - num_accepted
                # Rejections roll back num_computed_tokens (and, under async
                # scheduling, num_output_placeholders, which covers the spec
                # tokens). A stale rejection count predates the preemption
                # rollback and must not apply.
                if not output_is_stale:
                    if request.num_computed_tokens > 0:
                        request.num_computed_tokens -= num_rejected
                    if request.num_output_placeholders > 0:
                        request.num_output_placeholders -= num_rejected

                spec_decoding_stats = self.make_spec_decoding_stats(
                    spec_decoding_stats,
                    num_draft_tokens=num_draft_tokens,
                    num_accepted_tokens=num_accepted,
                    num_verified_tokens=num_verified,
                )
                if (k31c := self.k31_spec_counts) is not None:
                    k31c[0] += 1
                    k31c[1] += num_draft_tokens
                    k31c[2] += num_accepted
                    k31c[3 + min(num_accepted, len(k31c) - 4)] += 1
                if request.spec_decode_metrics is not None:
                    request.spec_decode_metrics.observe(
                        num_draft_tokens=num_draft_tokens,
                        num_accepted=num_accepted,
                        detailed=self.spec_decode_metrics_level == "detailed",
                        num_verified_tokens=num_verified,
                    )

            # Frees inputs held back by pending output placeholders.
            if request.has_encoder_inputs:
                self._free_encoder_inputs(request)

            stopped = False
            num_logprob_positions = None
            new_sampling_mask = None
            new_token_ids = generated_token_ids
            pooler_output = pooler_outputs[req_index] if pooler_outputs else None
            kv_transfer_params = None
            ec_transfer_params = None
            prefill_stats = None
            watermarking = None
            status_before_stop = request.status

            # Check for stop and update request status.
            if new_token_ids:
                has_output_placeholders = request.num_output_placeholders > 0
                new_token_ids, stopped = self._update_request_with_output(
                    request, new_token_ids, is_stale=output_is_stale
                )
                if (
                    not output_is_stale
                    and status_before_stop == RequestStatus.RUNNING
                    and (
                        has_output_placeholders
                        or self.num_spec_tokens > 0
                        or (
                            self.has_mamba_layers
                            and not self.scheduler_config.async_scheduling
                            and self.cache_config.enable_prefix_caching
                        )
                    )
                ):
                    # Publish finalized states before retirement or completion.
                    self.kv_cache_manager.cache_blocks(
                        request,
                        request.num_computed_tokens - request.num_in_flight_tokens,
                    )
            elif request.pooling_params and pooler_output is not None:
                # Pooling stops as soon as there is output.
                request.status = RequestStatus.FINISHED_STOPPED
                stopped = True
            elif (
                self.is_mm_encoder_only
                and request.num_computed_tokens >= request.num_prompt_tokens
            ):
                # An encoder instance runs the encoder and publishes the
                # embeddings instead of sampling, so it stops as soon as the
                # whole prompt is consumed. Encoder inputs are never scheduled
                # past a multi-modal item the encoder cache could not admit, so
                # a consumed prompt also means every item in it was encoded.
                request.status = RequestStatus.FINISHED_STOPPED
                stopped = True

            if new_token_ids and not self.structured_output_manager.accept_tokens(
                request, new_token_ids
            ):
                logger.error(
                    "Unexpected: grammar rejected tokens %s for request %s. "
                    "Terminating request.",
                    new_token_ids,
                    req_id,
                )
                request.status = RequestStatus.FINISHED_ERROR
                request.resumable = False
                stopped = True

            routed_experts = None
            aux_objects = None
            should_emit_output = bool(
                new_token_ids or pooler_output is not None or stopped
            )
            if self.aux_output_connector is not None and should_emit_output:
                routed_experts = self.aux_output_connector.take_output(
                    request, model_runner_output.aux_output_connector_output
                )
            if should_emit_output:
                prefill_stats = request.take_prefill_stats()
                if prefill_stats is not None:
                    prefill_stats.finalize(
                        self.kv_cache_manager.estimate_cached_tokens(request)
                    )
                    params = request.sampling_params
                    if params is not None and self.vllm_config.watermark_config:
                        # Report the flag after enforcement; the sampler skips
                        # greedy and trace replay rows.
                        watermarking = bool(
                            params.watermarking
                            and params.temperature != 0
                            and params.trace_decode_token_ids is None
                        )

            # Extract sample logprobs before stop handling can replace the
            # sampling parameters for a streaming continuation.
            if (
                request.sampling_params is not None
                and request.sampling_params.num_logprobs is not None
                and logprobs
            ):
                num_logprob_positions = len(new_token_ids)

            finish_reason = None
            if stopped:
                # Capture finish_reason BEFORE _handle_stopped_request, which may
                # reset the status to WAITING for streaming requests that continue.
                finish_reason = request.get_finished_reason()
                finished = self._handle_stopped_request(request)
                if finished:
                    kv_transfer_params, ec_transfer_params = self._free_request(request)
                    aux_objects = request.aux_objects
                    if request.prefill_remaining_token_num is not None:
                        request.prefill_remaining_token_num = None
                        # Ride on the terminal output when there is one.
                        pending_progress[req_id] = (request.client_index, 0)
                    if (
                        prefill_stats is not None
                        and kv_transfer_params is not None
                        and kv_transfer_params.get("do_remote_prefill")
                    ):
                        # P-side cache hits, so D can report them in
                        # prompt_tokens_details instead of its own (~100%)
                        # hit rate from the KV transfer.
                        kv_transfer_params["remote_prefill_cached_tokens"] = (
                            prefill_stats.num_cached_tokens
                        )
                else:
                    continuing_reqs.append(request)

                if status_before_stop == RequestStatus.RUNNING:
                    stopped_running_reqs.add(request)
                else:
                    stopped_preempted_reqs.add(request)

            if self.return_sampling_mask:
                sampling_masks = model_runner_output.sampling_masks
                if new_token_ids and sampling_masks is not None:
                    new_sampling_mask = sampling_masks.slice_request(
                        req_index, len(new_token_ids)
                    )

            if num_nans_in_logits is not None and req_id in num_nans_in_logits:
                request.num_nans_in_logits = num_nans_in_logits[req_id]

            # Get prompt logprobs for this request.
            prompt_logprobs_tensors = prompt_logprobs_dict.get(req_id)
            prompt_token_id_logprobs = prompt_token_id_logprobs_dict.get(req_id)
            if should_emit_output:
                client_outputs = outputs[request.client_index]
                if num_logprob_positions is not None:
                    logprob_rows[request.client_index].append(
                        (len(client_outputs), req_index, num_logprob_positions)
                    )
                # Add EngineCoreOutput for this Request.
                # Skip the lookup when nothing is pending, e.g. when disabled.
                attached = (
                    pending_progress.pop(req_id, None) if pending_progress else None
                )
                client_outputs.append(
                    EngineCoreOutput(
                        request_id=req_id,
                        remaining_prefill_tokens=attached[1] if attached else None,
                        new_token_ids=new_token_ids,
                        finish_reason=finish_reason,
                        new_sampling_mask=new_sampling_mask,
                        new_prompt_logprobs_tensors=prompt_logprobs_tensors,
                        prompt_token_id_logprobs=prompt_token_id_logprobs,
                        pooling_output=pooler_output,
                        stop_reason=request.stop_reason,
                        events=request.take_events(),
                        prefill_stats=prefill_stats,
                        spec_decode_metrics=(
                            request.spec_decode_metrics
                            if finish_reason is not None
                            else None
                        ),
                        kv_transfer_params=kv_transfer_params,
                        ec_transfer_params=ec_transfer_params,
                        trace_headers=request.trace_headers,
                        routed_experts=routed_experts,
                        num_nans_in_logits=request.num_nans_in_logits,
                        watermarking=watermarking,
                        aux_objects=aux_objects,
                    )
                )
            else:
                # Invariant: EngineCore returns no partial prefill outputs.
                assert not prompt_logprobs_tensors
                assert prompt_token_id_logprobs is None

        # Remove stopped requests from their queues, then enqueue the ones
        # that continue, so each ends up in exactly one queue.
        if stopped_running_reqs:
            self.running = remove_all(self.running, stopped_running_reqs)
        if stopped_preempted_reqs:
            self.waiting.remove_requests(stopped_preempted_reqs)
            self.kv_holding_waiting.remove_requests(stopped_preempted_reqs)
            self.async_kv_waiting.remove_requests(stopped_preempted_reqs)
            self.deferred_waiting.difference_update(stopped_preempted_reqs)
        for request in continuing_reqs:
            self._enqueue_waiting_request(request)

        request_errors = self.grammar_compile_error_reqs
        self.grammar_compile_error_reqs = {}
        error_req_ids = set(request_errors)
        error_req_ids.update(self.encoder_cache_mismatch_reqs)
        self.encoder_cache_mismatch_reqs.clear()
        if kv_load_error_req_ids:
            error_req_ids.update(kv_load_error_req_ids)
            if self.aux_output_connector is not None:
                self.aux_output_connector.loads_failed(kv_load_error_req_ids)
        if self.ec_connector is not None:
            # An encoder input the connector can no longer obtain. Failing is
            # retryable: re-issuing the request re-runs the encode.
            error_req_ids.update(self.ec_connector.take_unavailable_requests())

        if error_req_ids:
            error_reqs = self.finish_requests(
                error_req_ids, RequestStatus.FINISHED_ERROR
            )
            for request in error_reqs:
                outputs[request.client_index].append(
                    EngineCoreOutput(
                        request_id=request.request_id,
                        new_token_ids=[],
                        finish_reason=request.get_finished_reason(),
                        events=request.take_events(),
                        trace_headers=request.trace_headers,
                        error=request_errors.get(request.request_id),
                    )
                )

        # Drain scheduler-side KV completions when TP=1 returns None on 0-token steps.
        if self.connector is not None:
            self._update_from_kv_xfer_finished(
                kv_connector_output or KVConnectorOutput()
            )

        # EC Connector: update state from worker-side EC connector output.
        if self.ec_connector is not None and ec_connector_output:
            self.ec_connector.update_connector_output(ec_connector_output)

        # Worker-side KV connector stats from the model runner output.
        kv_connector_stats: KVConnectorStats | None = (
            kv_connector_output.kv_connector_stats if kv_connector_output else None
        )
        if self.connector:
            # Scheduler-side KV connector stats collected after connector update.
            scheduler_kv_connector_stats = self.connector.get_kv_connector_stats()
            if (
                scheduler_kv_connector_stats is not None
                and not scheduler_kv_connector_stats.is_empty()
            ):
                kv_connector_stats = (
                    kv_connector_stats.aggregate(scheduler_kv_connector_stats)
                    if kv_connector_stats is not None
                    else scheduler_kv_connector_stats
                )

        # Worker-side EC connector stats from the model runner output.
        ec_connector_stats: ECConnectorStats | None = (
            ec_connector_output.ec_connector_stats if ec_connector_output else None
        )
        if self.ec_connector:
            # Scheduler-side EC connector stats collected after connector update.
            scheduler_ec_connector_stats = self.ec_connector.get_ec_connector_stats()
            if (
                scheduler_ec_connector_stats is not None
                and not scheduler_ec_connector_stats.is_empty()
            ):
                ec_connector_stats = (
                    ec_connector_stats.aggregate(scheduler_ec_connector_stats)
                    if ec_connector_stats is not None
                    else scheduler_ec_connector_stats
                )

        # collect KV cache events from KV cache manager
        events = self.kv_cache_manager.take_events()

        # collect KV cache events from connector
        if self.connector is not None:
            connector_events = list(self.connector.take_events())
            if connector_events:
                if events is None:
                    events = connector_events
                else:
                    events.extend(connector_events)

        # publish collected KV cache events
        if events:
            batch = KVEventBatch(ts=time.time(), events=events)
            self.kv_event_publisher.publish(batch)

        # Updates dropped at turn end follow the turn's final output.
        self._emit_dropped_streaming_updates(outputs)
        for request_id, (client_index, update) in pending_progress.items():
            if request_id not in self.requests:
                continue
            outputs[client_index].append(
                EngineCoreOutput(
                    request_id=request_id,
                    new_token_ids=[],
                    remaining_prefill_tokens=update,
                )
            )

        # A batch may complete after its encoder cache entries were reset.
        ec_events = (
            scheduler_output.encoder_cache_events
            if scheduler_output.encoder_cache_epoch == self._encoder_cache_epoch
            else None
        )
        self._publish_ec_events(ec_events or [])

        # Create EngineCoreOutputs for all clients that have requests with
        # outputs in this step.
        engine_core_outputs = {
            client_index: EngineCoreOutputs(outputs=outs)
            for client_index, outs in outputs.items()
        }
        for client_index, rows in logprob_rows.items():
            assert logprobs is not None
            client_eco = engine_core_outputs[client_index]
            client_eco.packed_logprobs = logprobs.gather_requests(
                rows, len(client_eco.outputs)
            )

        finished_req_ids = self.finished_req_ids_dict
        if finished_req_ids:
            # Include ids of requests that finished since last outputs
            # were sent.
            for client_index, finished_set in finished_req_ids.items():
                # Set finished request set in EngineCoreOutputs for this client.
                if (eco := engine_core_outputs.get(client_index)) is not None:
                    eco.finished_requests = finished_set
                else:
                    engine_core_outputs[client_index] = EngineCoreOutputs(
                        finished_requests=finished_set
                    )
            finished_req_ids.clear()

        if (
            stats := self.make_stats(
                spec_decoding_stats,
                kv_connector_stats,
                cudagraph_stats,
                perf_stats,
                ec_connector_stats=ec_connector_stats,
            )
        ) is not None:
            # Return stats to only one of the front-ends.
            if (eco := next(iter(engine_core_outputs.values()), None)) is None:
                # We must return the stats even if there are no request
                # outputs this step.
                engine_core_outputs[0] = eco = EngineCoreOutputs()
            stats.iteration_records = model_runner_output.iteration_records
            eco.scheduler_stats = stats

        return engine_core_outputs

    def _publish_ec_events(self, ec_events: list[ECCacheEvent]) -> None:
        """Publish EC events together with the ones queued by the EC connector."""
        if self.ec_connector is not None:
            ec_events = [*ec_events, *self.ec_connector.take_events()]
        if ec_events:
            batch = ECEventBatch(ts=time.time(), events=ec_events)
            self.ec_event_publisher.publish(batch)

    def _ec_transfer_pending(self, request: Request, num_computed_tokens: int) -> bool:
        """Whether an encoder input this request needs is still in transit."""
        return (
            self.ec_connector is not None
            and bool(request.mm_features)
            and not self.ec_connector.ensure_cache_available(
                request, num_computed_tokens
            )
        )

    @staticmethod
    def _is_blocked_waiting_status(status: RequestStatus) -> bool:
        return status in (
            RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR,
            RequestStatus.WAITING_FOR_REMOTE_KVS,
            RequestStatus.WAITING_FOR_STREAMING_REQ,
        )

    @staticmethod
    def _holds_kv_blocks(request: Request) -> bool:
        # Whether a request currently has kv blocks allocated.
        # While always the case when status is WAITING_FOR_REMOTE_KVS
        # or WAITING_FOR_STREAMING_REQ, there are such cases where it's
        # WAITING or PREEMPTED.
        return (
            request.num_computed_tokens > 0
            # num_computed_tokens is reset to 0 if kv transfer fails for requests in
            # WAITING_FOR_REMOTE_KVS state, before their allocated blocks are freed.
            or request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        )

    def _refresh_queued_workload(self, request: Request) -> None:
        """Recount a request whose status or token counts changed while it may
        be in a waiting queue. The queues count what enters and leaves them."""
        if self.queued_workload_tally is not None:
            self.queued_workload_tally.refresh(request)

    def _enqueue_waiting_request(self, request: Request) -> None:
        if self._is_blocked_waiting_status(request.status):
            self.deferred_waiting.add(request)
        if self._holds_kv_blocks(request):
            self.kv_holding_waiting.add_request(request)
        elif (
            self.connector is not None
            and (
                self.scheduler_config.max_num_inflight_kv_loads
                or self.scheduler_config.max_async_kv_loads_per_step
            )
            and self.connector.may_load_async(request)
        ):
            self.async_kv_waiting.add_request(request)
        else:
            self.waiting.add_request(request)

    def _reorder_waiting_by_cached_prefix(self) -> None:
        """Move waiting requests with a cached prefix to the front of the window.

        Reordering is confined to the slots held by plain waiting requests, so a
        request in a blocked status or one already partially computed keeps its
        exact position and nothing is moved past it. That keeps this a
        reordering among peers rather than a change in priority, and leaves the
        queue beyond the window untouched.
        """
        if len(self.waiting) < 2:
            return
        if self.kv_cache_manager.usage < self.cache_aware_threshold:
            return

        head = list(itertools.islice(self.waiting, self.cache_aware_window))
        slots = [
            i
            for i, request in enumerate(head)
            if request.status == RequestStatus.WAITING
            and not request.num_computed_tokens
        ]
        if len(slots) < 2:
            return

        # Deepest cached prefix first, arrival order breaking ties.
        get_num_cached = self.kv_cache_manager.get_num_cached_tokens
        cached = {i: get_num_cached(head[i]) for i in slots}
        order = sorted(slots, key=lambda i: (-cached[i], i))
        if order == slots:
            return

        reordered = list(head)
        for slot, source in zip(slots, order):
            reordered[slot] = head[source]
        # One pass to drop the whole window, then re-insert in the new order;
        # removing each request individually would be quadratic.
        self.waiting.remove_requests(head)
        for request in reversed(reordered):
            self.waiting.prepend_request(request)

    def _next_waiting_queue(self, take_async_kv: bool) -> RequestQueue:
        """self.waiting or self.async_kv_waiting, whichever head goes first."""
        async_kv = self.async_kv_waiting
        if not take_async_kv or not async_kv:
            return self.waiting
        if not self.waiting:
            return async_kv
        async_head, head = async_kv.peek_request(), self.waiting.peek_request()
        if self.policy == SchedulingPolicy.PRIORITY:
            return async_kv if async_head < head else self.waiting
        # short-first: both heads were reordered by prepare_step;
        # merge them by the same classes (aged < short < long), then by
        # arrival (the reference tree sends promoted store hits ahead of `waiting`).
        spf = self.short_prefill_first
        if spf.enabled:
            async_rank = spf.head_rank(self, async_head)
            rank = spf.head_rank(self, head)
            if async_rank != rank and max(async_rank, rank) < 3:
                return async_kv if async_rank < rank else self.waiting
        return async_kv if async_head.arrival_time < head.arrival_time else self.waiting

    def _admits_inflight_kv_load(self) -> bool:
        """Whether a new async KV load stays within --max-num-inflight-kv-loads."""
        limit = self.scheduler_config.max_num_inflight_kv_loads
        return limit is None or (
            self._kv_fetch_counts[KV_FETCH_IN_PROGRESS]
            + self._kv_fetch_counts[KV_FETCH_COMPLETED_WAITING]
            + len(self._aborted_kv_loads)
            < limit
        )

    def _handle_stopped_request(self, request: Request) -> bool:
        """Return True if finished (can be False for resumable requests)."""
        if not request.resumable:
            return True

        # Drop the finished turn's in-flight work and resume from the
        # materialized frontier.
        safe_frontier = request.num_computed_tokens - request.num_output_placeholders
        assert safe_frontier >= 0
        request.num_computed_tokens = safe_frontier
        request.spec_token_ids = []
        request.drop_stale_output = True
        request.num_stale_output_tokens = request.num_in_flight_tokens
        request.num_output_placeholders = 0
        request.num_output_placeholder_steps = 0

        while request.streaming_queue:
            update = request.streaming_queue.popleft()
            if update is None:
                # Streaming request finished.
                return True
            if self._update_request_as_session(request, update):
                return False

        request.status = RequestStatus.WAITING_FOR_STREAMING_REQ
        self.num_waiting_for_streaming_input += 1
        return False

    def _update_request_with_output(
        self, request: Request, new_token_ids: list[int], is_stale: bool = False
    ) -> tuple[list[int], bool]:
        num_new_tokens = len(new_token_ids)
        # Append generated tokens and check for stop. Note that if
        # a request is still being prefilled, we expect the model runner
        # to return empty token ids for the request.
        stopped = False
        for num_new, output_token_id in enumerate(new_token_ids, 1):
            request.append_output_token_ids(output_token_id)

            # Check for stop and update request state.
            # This must be called before we make the EngineCoreOutput.
            stopped = check_stop(request, self.max_model_len)
            if stopped:
                # num_computed_tokens covers all new tokens but the last one.
                # Keep that true after trimming: resumable requests resume from it.
                if not is_stale:
                    request.num_computed_tokens -= len(new_token_ids) - num_new
                del new_token_ids[num_new:]  # Trim new tokens if needed.
                break

        if not is_stale and request.num_output_placeholders > 0:
            # Resolve all returned tokens, including those trimmed at a stop.
            request.num_output_placeholders -= num_new_tokens
            assert request.num_output_placeholders >= 0
        return new_token_ids, stopped

    def _get_encoder_input_updates(
        self,
        scheduled: dict[str, int],
        new_requests: list[NewRequestData],
        scheduled_encoder_inputs: dict[str, list[int]],
    ) -> dict[str, dict[int, MultiModalKwargsItem | None]]:
        # Installations (including resume/streaming) replace worker features.
        # SHM descriptors and their aliases retain their worker-side payload;
        # EngineCore cannot replay the resolved tensors.
        for new_request in new_requests:
            if not new_request.mm_features:
                continue
            self._pending_encoder_input_ids[new_request.req_id] = {
                i
                for i, feature in enumerate(new_request.mm_features)
                if feature.data is not None
                and "address" not in feature.data
                and feature.shm_encoder_input_source is None
            }

        updates: dict[str, dict[int, MultiModalKwargsItem | None]] = {}
        for req_id in scheduled:
            request = self.requests[req_id]
            pending = self._pending_encoder_input_ids.get(req_id)
            if not pending:
                continue
            encoding = scheduled_encoder_inputs.get(req_id, ())

            # schedule() advances progress before execution. Exclude in-flight
            # prefill and speculative placeholders to obtain confirmed progress.
            computed = request.num_computed_tokens - max(
                request.num_output_placeholders, request.num_in_flight_tokens
            )
            for input_id in list(pending):
                if input_id in encoding:
                    continue
                position = request.mm_features[input_id].mm_position
                if position.offset + position.length <= computed or (
                    self.is_encoder_decoder and computed > 0
                ):
                    updates.setdefault(req_id, {})[input_id] = None
                    pending.remove(input_id)
        return updates

    def _free_encoder_inputs(self, request: Request) -> None:
        cached_encoder_input_ids = self.encoder_cache_manager.get_cached_input_ids(
            request
        )
        # OPTIMIZATION: Avoid list(set) if the set is empty.
        if not cached_encoder_input_ids:
            return

        # Here, we use list(set) to avoid modifying the set while iterating
        # over it.
        for input_id in list(cached_encoder_input_ids):
            mm_feature = request.mm_features[input_id]
            start_pos = mm_feature.mm_position.offset
            num_tokens = mm_feature.mm_position.length
            if self.is_encoder_decoder and request.num_computed_tokens > 0:
                # With Whisper, as soon as we've generated a single token,
                # we know we're done with the encoder input. Cross Attention
                # KVs have been calculated and cached already.
                self._free_encoder_input(request, input_id)
            elif (
                start_pos + num_tokens
                <= request.num_computed_tokens - request.num_output_placeholders
            ):
                # Processed, stored in the decoder KV cache, and past the
                # placeholder range with no pending rejection that could roll
                # back into it. The drafter only reads ahead of
                # num_computed_tokens, so it cannot reference this input either.
                self._free_encoder_input(request, input_id)

    def _free_encoder_input(self, request: Request, input_id: int) -> None:
        self.encoder_cache_manager.free_encoder_input(request, input_id)
        if self.ec_connector is not None:
            self.ec_connector.update_state_after_free(request, input_id)

    def update_draft_token_ids(self, draft_token_ids: DraftTokenIds) -> None:
        for req_id, spec_token_ids in zip(
            draft_token_ids.req_ids,
            draft_token_ids.draft_token_ids,
        ):
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # The request may have been finished. Skip.
                continue

            if request.is_prefill_chunk:
                # Ignore draft tokens for prefill chunks.
                if request.spec_token_ids:
                    request.spec_token_ids = []
                continue

            # Add newly generated spec token ids to the request.
            request.spec_token_ids = self.structured_output_manager.trim_spec_tokens(
                request, spec_token_ids
            )

    def update_draft_token_ids_in_output(
        self, draft_token_ids: DraftTokenIds, scheduler_output: SchedulerOutput
    ) -> None:
        sched_spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        for req_id, spec_token_ids in zip(
            draft_token_ids.req_ids,
            draft_token_ids.draft_token_ids,
        ):
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # The request may have been finished. Skip.
                continue

            placeholder_spec_tokens = sched_spec_tokens.get(req_id)
            if not placeholder_spec_tokens:
                continue

            orig_num_spec_tokens = len(placeholder_spec_tokens)
            # Trim drafts to scheduled number of spec tokens
            # (needed for chunked prefill case for example).
            del spec_token_ids[orig_num_spec_tokens:]
            # Preserve draft slots; rejection sampling handles grammar violations.
            # Pad to original number of spec tokens.
            spec_token_ids.extend([-1] * (orig_num_spec_tokens - len(spec_token_ids)))

            sched_spec_tokens[req_id] = spec_token_ids

    def get_request_counts(self) -> tuple[int, int]:
        """Returns (num_running_reqs, num_waiting_reqs)."""
        return len(self.running), (
            len(self.waiting)
            + len(self.kv_holding_waiting)
            + len(self.async_kv_waiting)
        )

    def get_kv_cache_usage(self) -> float:
        """Returns the fraction of the KV cache currently in use (0.0-1.0)."""
        return self.kv_cache_manager.usage

    def has_request(self, request_id: str) -> bool:
        return request_id in self.requests

    def add_request(self, request: Request) -> None:
        self._idle_step = None
        existing = self.requests.get(request.request_id)
        if existing is not None:
            update = StreamingUpdate.from_request(request)
            if existing.status != RequestStatus.WAITING_FOR_STREAMING_REQ:
                assert existing.streaming_queue is not None, "duplicate request id"
                # Queue next input chunk (or finished sentinel).
                existing.streaming_queue.append(update)
            elif update is not None:
                # Commence next input chunk.
                self._update_request_as_session(existing, update)
            else:
                # Streaming-input session finished.
                self.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
        else:
            if request.resumable:
                request.streaming_queue = deque()
            if self.connector is not None:
                # Before enqueueing: may_load_async can use what this records.
                self.connector.on_new_request(request)
            self._enqueue_waiting_request(request)
            self.requests[request.request_id] = request
            if self.spec_decode_metrics_level != "none":
                request.spec_decode_metrics = RequestSpecDecodeMetrics.new(
                    self.num_spec_tokens
                )
            if self.connector is not None:
                kv_transfer_params = request.kv_transfer_params
                if kv_transfer_params and kv_transfer_params.get("do_remote_prefill"):
                    # Count P/D requests on arrival: connector matching is
                    # skipped while all run slots are taken.
                    self._set_kv_fetch_stage(request, KV_FETCH_WAITING_TO_START)
            if self.collect_stats:
                request.record_event(EngineCoreEventType.QUEUED)

            if self.ec_connector is not None:
                self.ec_connector.on_new_request(request)

    def _effective_long_prefill_threshold(self, num_eligible_reqs: int) -> int:
        scheduler_config = self.scheduler_config
        if not scheduler_config.enable_chunked_prefill or num_eligible_reqs <= 1:
            return 0
        threshold = scheduler_config.long_prefill_token_threshold
        if threshold <= 0 or not self.adaptive_long_prefill_threshold:
            return threshold
        # Floor the cap at a fair share of the input budget so it never
        # cuts a request below max_num_batched_tokens / num requests.
        max_num_batched_tokens = scheduler_config.max_num_batched_tokens
        return max(threshold, max_num_batched_tokens // num_eligible_reqs)

    def collect_dp_state(self) -> Sequence[float] | None:
        return None if self.prefill_hold is None else self.prefill_hold.local_row()

    def update_dp_state(
        self, scheduler_states: list[list[float]], all_idle: bool
    ) -> None:
        if self.prefill_hold is not None:
            self.prefill_hold.on_dp_sync(scheduler_states, idle=all_idle)

    def finish_requests(
        self, request_ids: str | Iterable[str] | None, finished_status: RequestStatus
    ) -> list[Request]:
        """Handles the finish signal from outside the scheduler.

        For example, the API server can abort a request when the client
        disconnects.

        If request_ids is None, all requests will be finished.

        Returns:
            List of requests that were aborted. Will not include any that were
            already finished.

        """
        assert RequestStatus.is_finished(finished_status)
        if isinstance(request_ids, str):
            request_ids = (request_ids,)
        elif request_ids is not None:
            request_ids = set(request_ids)
        else:
            request_ids = self.requests.keys()

        running_requests_to_remove = set()
        waiting_requests_to_remove = []
        valid_requests = []

        # First pass: collect requests to remove from queues
        for req_id in request_ids:
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # Invalid request ID.
                continue

            valid_requests.append(request)
            if request.status == RequestStatus.RUNNING:
                running_requests_to_remove.add(request)
            else:
                if request.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
                    self.num_waiting_for_streaming_input -= 1
                waiting_requests_to_remove.append(request)

        # Remove all requests from queues at once for better efficiency
        if running_requests_to_remove:
            self.running = remove_all(self.running, running_requests_to_remove)
        if waiting_requests_to_remove:
            self.waiting.remove_requests(waiting_requests_to_remove)
            self.kv_holding_waiting.remove_requests(waiting_requests_to_remove)
            self.async_kv_waiting.remove_requests(waiting_requests_to_remove)
            self.deferred_waiting.difference_update(waiting_requests_to_remove)

        # Second pass: set status and free requests
        for request in valid_requests:
            delay_free_blocks = False
            if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                # A deferred load never started, so it will not report done.
                delay_free_blocks = (
                    self.deferred_loads.pop(request.request_id, None) is None
                    and request.request_id not in self.finished_recving_kv_req_ids
                )
                self.finished_recving_kv_req_ids.discard(request.request_id)
                self.failed_recving_kv_req_ids.discard(request.request_id)

            request.status = finished_status
            self._free_request(request, delay_free_blocks=delay_free_blocks)
            if delay_free_blocks:
                self._aborted_kv_loads.add(request.request_id)

        return valid_requests

    def _free_request(
        self, request: Request, delay_free_blocks: bool = False
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        assert request.is_finished()

        if self.aux_output_connector is not None:
            self.aux_output_connector.request_finished(request)
        self._inflight_prefills.discard(request)
        self._unreserve_parked(request)
        self._set_kv_fetch_stage(request, None)
        connector_delay_free_blocks, kv_xfer_params = self._connector_finished(request)

        # EC Connector: mirror the KV hook. The contract requires firing
        # before the encoder cache is freed so the connector can inspect
        # per-request state (e.g. which mm_hashes it recorded during
        # save_caches()) and emit ec_transfer_params for the response body.
        ec_xfer_params: dict[str, Any] | None = None
        if self.ec_connector is not None:
            ec_delay_free, ec_xfer_params = self.ec_connector.request_finished(request)
            connector_delay_free_blocks |= ec_delay_free

        self.encoder_cache_manager.free(request)
        self._pending_encoder_input_ids.pop(request.request_id, None)
        request_id = request.request_id
        self.finished_req_ids.add(request_id)
        if self.finished_req_ids_dict is not None:
            self.finished_req_ids_dict[request.client_index].add(request_id)

        if connector_delay_free_blocks:
            self._kv_transfer_req_ids.add(request_id)
        delay_free_blocks |= connector_delay_free_blocks
        if not delay_free_blocks:
            self._free_blocks(request)

        return kv_xfer_params, ec_xfer_params

    def _free_blocks(self, request: Request):
        assert request.is_finished()
        self._free_request_blocks(request)
        del self.requests[request.request_id]
        self._kv_transfer_req_ids.discard(request.request_id)

    @property
    def pause_state(self) -> PauseState:
        return self._pause_state

    def set_pause_state(self, pause_state: PauseState) -> None:
        logger.info("setting pause state to %s", pause_state.name)
        self._pause_state = pause_state

    def _request_blocks_can_be_freed(self, request: Request) -> bool:
        # We must defer freeing blocks if an async kv connector may
        # write to them immediately (not ordered with GPU stream).
        return not self.defer_block_free or (
            request.last_sched_seq <= self.processed_step_seq
        )

    def _free_request_blocks(self, request: Request):
        """Free the request's KV blocks, deferring the return to the block
        pool when an in-flight GPU step may still write them.
        """
        if self._request_blocks_can_be_freed(request):
            self.kv_cache_manager.free(request)
            return
        blocks = self.kv_cache_manager.pop_blocks_for_free(request)
        if blocks:
            self.deferred_frees.append((self.sched_step_seq, blocks))

    def _free_cow_retained_blocks(
        self, blocks: list[KVCacheBlock], fence_seq: int
    ) -> None:
        """Release step-retained blocks (CoW copies and detached prefill
        checkpoints), deferring their return to the block pool while the step
        that writes them may still be in flight.
        """
        if not self.defer_block_free or fence_seq <= self.processed_step_seq:
            self.kv_cache_manager.free_blocks(blocks)
            return
        self.deferred_frees.append((fence_seq, blocks))

    def _drain_deferred_frees(self):
        """Return deferred blocks whose fence step has completed.

        Fences are appended in near-monotonic order (a CoW retention fence
        can lead request-free fences by one step), so stop at the first
        pending one; any satisfied entry behind it is merely freed later.
        """
        while self.deferred_frees:
            fence, _ = self.deferred_frees[0]
            if fence > self.processed_step_seq:
                break
            _, blocks = self.deferred_frees.popleft()
            self.kv_cache_manager.free_blocks(blocks)

    def _drain_deferred_loads(self) -> None:
        """Start deferred async loads whose fence step has completed."""
        for request_id, (fence, num_tokens, queries, hits) in list(
            self.deferred_loads.items()
        ):
            if fence > self.processed_step_seq:
                break
            del self.deferred_loads[request_id]
            assert self.connector is not None
            request = self.requests[request_id]
            self.connector.update_state_after_alloc(
                request, self.kv_cache_manager.get_blocks(request_id), num_tokens
            )
            if self.connector_prefix_cache_stats is not None and queries != 0:
                preempted = request.num_preemptions > 0
                self.connector_prefix_cache_stats.record(
                    num_tokens=queries,
                    num_hits=hits,
                    preempted=preempted,
                    hits_by_source=(
                        self.connector.get_external_cache_hit_sources(request, hits)
                        if hits and not preempted
                        else None
                    ),
                )

    def get_num_unfinished_requests(self) -> int:
        if self._pause_state == PauseState.PAUSED_ALL:
            return 0
        num_running, num_waiting = self.get_request_counts()
        if self._pause_state == PauseState.PAUSED_NEW:
            # Requests holding KV blocks still drain; queued ones stay queued.
            num_waiting = len(self.kv_holding_waiting)
        num_waiting -= self.num_waiting_for_streaming_input
        return num_waiting + num_running

    def has_finished_requests(self) -> bool:
        if self.finished_req_ids:
            return True
        if self.connector is None:
            return False
        # Finished requests waiting on delayed connector cleanup remain in
        # self.requests after they have been removed from scheduling queues.
        num_running, num_waiting = self.get_request_counts()
        return len(self.requests) > (num_running + num_waiting)

    def _needs_no_more_steps(self, request: Request) -> bool:
        return (
            request.num_output_placeholders > 0
            # Placeholders are included in num_computed_tokens; subtract them
            # and add the tokens in-flight steps are sure to produce, so no
            # further steps are needed even if all drafts are rejected.
            and request.num_computed_tokens
            + (1 + self._min_in_flight_output_tokens(request))
            - request.num_output_placeholders
            >= request.num_prompt_tokens + request.max_tokens
        )

    def _has_decode_awaiting_cadence(self) -> bool:
        """Whether a running request still needs a decode but awaits the cadence."""
        return any(
            self.current_step < r.next_decode_eligible_step
            and not self._needs_no_more_steps(r)
            for r in self.running
        )

    def should_schedule(self) -> bool:
        return self._idle_step is None and self.has_requests()

    def has_requests(self) -> bool:
        # Override the interface default to also keep the engine alive while a
        # connector still has pending push work (e.g. push-mode WRITE transfers
        # in flight after all "live" requests have finished). Without this hook
        # the engine would quiesce before the connector can drain completions.
        # TODO: replace with a more general mechanism for connectors to keep
        # the scheduler alive.
        return (
            self.has_unfinished_requests()
            or self.has_finished_requests()
            or bool(self.dropped_streaming_updates)
            or (self.connector is not None and self.connector.has_pending_push_work())
            or (
                self.ec_connector is not None
                and self.ec_connector.has_pending_push_work()
            )
        )

    def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        """Reset the KV prefix cache.

        If reset_running_requests is True, all the running requests will be
        preempted and moved to the waiting queue.
        Otherwise, this method will only reset the KV prefix cache when there
        is no running requests taking KV cache.
        """
        if reset_running_requests:
            # For logging.
            timestamp = time.monotonic()
            # Invalidate all the current running requests KV's by pushing them to
            # the waiting queue. In this case, we can reduce the ref count of all
            # the kv blocks to 0 and thus we can make sure the reset is successful.
            # Preempt in reverse order so the requests will be added back to the
            # running queue in FIFO order.
            while self.running:
                request = self.running.pop()
                self._preempt_request(request, timestamp, drop_stale_output=True)

        reset_successful = self.kv_cache_manager.reset_prefix_cache()
        if reset_running_requests and not reset_successful:
            raise RuntimeError(
                "Failed to reset KV cache even when all the running requests are "
                "preempted and moved to the waiting queue. This is likely due to "
                "the presence of running requests waiting for remote KV transfer, "
                "which is not supported yet."
            )

        if reset_connector:
            reset_successful = self.reset_connector_cache() and reset_successful

        if reset_successful and self.aux_output_connector is not None:
            self.aux_output_connector.reset(clear_dropped=self.connector is None)

        return reset_successful

    def reset_connector_cache(self) -> bool:
        if self.connector is None:
            # No connector attached -> nothing to reset, treat as success so
            # callers that unconditionally request a connector reset (e.g. as
            # part of a cache-clearing cascade after a weight update) don't
            # see reset_prefix_cache() flip to False purely because they
            # didn't configure a connector.
            logger.debug(
                "reset_connector requested but no KV connector is configured; "
                "treating as no-op success."
            )
            return True

        if self.connector.reset_cache() is False:
            return False

        if self.collect_stats:
            assert self.connector_prefix_cache_stats is not None
            self.connector_prefix_cache_stats.reset = True

        return True

    def reset_encoder_cache(self) -> None:
        """Reset the encoder cache to invalidate all cached encoder outputs.

        This should be called when model weights are updated to ensure
        stale vision embeddings are not reused.
        """
        self.encoder_cache_manager.reset()
        self._encoder_cache_epoch += 1
        if self.ec_connector is not None:
            self.ec_connector.reset()
        # An idle engine does not call `update_from_output`, so publish the
        # queued `AllECCleared` here instead of on the next request.
        self._publish_ec_events(self.encoder_cache_manager.take_events())

    def make_stats(
        self,
        spec_decoding_stats: SpecDecodingStats | None = None,
        kv_connector_stats: KVConnectorStats | None = None,
        cudagraph_stats: CUDAGraphStat | None = None,
        perf_stats: PerfStats | None = None,
        ec_connector_stats: ECConnectorStats | None = None,
    ) -> SchedulerStats | None:
        if not self.collect_stats:
            return None
        prefix_cache_stats = self.kv_cache_manager.make_prefix_cache_stats()
        assert prefix_cache_stats is not None
        connector_prefix_cache_stats: PrefixCacheStats | None = None
        if self.connector_prefix_cache_stats is not None:
            connector_prefix_cache_stats = self.connector_prefix_cache_stats
            self.connector_prefix_cache_stats = PrefixCacheStats()
        eviction_events = (
            self.kv_metrics_collector.drain_events()
            if self.kv_metrics_collector is not None
            else []
        )
        spec_stats = spec_decoding_stats
        connector_stats_payload = (
            kv_connector_stats.to_dict() if kv_connector_stats else None
        )
        ec_connector_stats_payload = (
            ec_connector_stats.data if ec_connector_stats else None
        )
        num_running, num_waiting = self.get_request_counts()
        num_deferred = len(self.deferred_waiting)
        num_preempted_reqs, self._num_preempted_reqs = self._num_preempted_reqs, 0
        queued_workload = None
        if self.queued_workload_tally is not None:
            queued_workload = self.queued_workload_tally.summary()
        return SchedulerStats(
            num_running_reqs=num_running,
            num_waiting_reqs=num_waiting - num_deferred,
            num_skipped_waiting_reqs=num_deferred,
            num_preempted_reqs=num_preempted_reqs,
            num_kv_fetch_reqs_by_stage=self._kv_fetch_counts.copy(),
            kv_cache_usage=self.kv_cache_manager.usage,
            prefix_cache_stats=prefix_cache_stats,
            connector_prefix_cache_stats=connector_prefix_cache_stats,
            kv_cache_eviction_events=eviction_events,
            spec_decoding_stats=spec_stats,
            kv_connector_stats=connector_stats_payload,
            cudagraph_stats=cudagraph_stats,
            perf_stats=perf_stats,
            ec_connector_stats=ec_connector_stats_payload,
            queued_workload=queued_workload,
            k31_alloc_ids=self._k31_take_dgate_acks(),
        )

    def _k31_take_dgate_acks(self) -> list[str] | None:
        """D-GATE: the allocation acks since the previous stats (None = off)."""
        if self._k31_dgate_ack is None:
            return None
        ids, self._k31_dgate_ack = self._k31_dgate_ack, []
        return ids

    def make_spec_decoding_stats(
        self,
        spec_decoding_stats: SpecDecodingStats | None,
        num_draft_tokens: int,
        num_accepted_tokens: int,
        num_verified_tokens: int,
    ) -> SpecDecodingStats | None:
        if not self.collect_stats:
            return None
        if spec_decoding_stats is None:
            spec_decoding_stats = SpecDecodingStats.new(self.num_spec_tokens)
        spec_decoding_stats.observe_draft_stats_per_req(
            num_draft_tokens=num_draft_tokens,
            num_accepted_tokens=num_accepted_tokens,
            num_verified_tokens=num_verified_tokens,
        )
        return spec_decoding_stats

    def shutdown(self) -> None:
        logger.debug_once("[shutdown] Scheduler: start")
        if self.kv_event_publisher:
            self.kv_event_publisher.shutdown()
        if self.ec_event_publisher:
            self.ec_event_publisher.shutdown()
        if self.connector is not None:
            self.connector.shutdown()

        if self.ec_connector is not None:
            self.ec_connector.shutdown()

        logger.debug_once("[shutdown] Scheduler: complete")

    ########################################################################
    # KV Connector Related Methods
    ########################################################################

    def get_kv_connector(self) -> KVConnectorBase_V1 | None:
        return self.connector

    def get_ec_connector(self) -> ECConnectorBase | None:
        return self.ec_connector

    def get_kv_event_publisher_config(self) -> KVEventsConfig | None:
        config = self.kv_event_publisher.get_publisher_config()
        assert config is None or isinstance(config, KVEventsConfig)
        return config

    def _connector_finished(
        self, request: Request
    ) -> tuple[bool, dict[str, Any] | None]:
        """Invoke the KV connector request_finished() method if applicable.

        Returns optional kv transfer parameters to be included with the
        request outputs.
        """
        if self.connector is None:
            return False, None

        finished_partial_tails: list[tuple[int, int, int]] = []
        kv_transfer_config = self.vllm_config.kv_transfer_config
        if kv_transfer_config is not None and kv_transfer_config.is_kv_producer:
            finished_partial_tails = (
                self.kv_cache_manager.finalize_partial_tail_offloads(request)
            )

        # Free any out-of-window prefix blocks before we hand the block table to
        # the connector, on the processed-token basis (see `allocate_slots`).
        self.kv_cache_manager.remove_skipped_blocks(
            request_id=request.request_id,
            processed_computed_tokens=max(
                0, request.num_computed_tokens - request.num_in_flight_tokens
            ),
            num_prompt_tokens=request.num_prompt_tokens,
        )

        if request.status not in (
            RequestStatus.FINISHED_ABORTED,
            RequestStatus.FINISHED_ERROR,
        ):
            self.kv_cache_manager.cache_retained_blocks(request)

        block_ids = self.kv_cache_manager.get_block_ids_for_computed_tokens(
            request_id=request.request_id,
            num_computed_tokens=request.num_computed_tokens,
        )
        partial_tail_delay = False
        if finished_partial_tails:
            partial_tail_delay = self.connector.register_finished_partial_tail(
                request,
                block_ids,
                finished_partial_tails,
            )

        if not isinstance(self.connector, SupportsHMA):
            # NOTE(Kuntai): We should deprecate this code path after we enforce
            # all connectors to support HMA.
            # Hybrid memory allocator should be already turned off for this
            # code path, but let's double-check here.
            assert len(self.kv_cache_config.kv_cache_groups) == 1
            delay_free, kv_xfer_params = self.connector.request_finished(
                request, block_ids[0]
            )
        else:
            delay_free, kv_xfer_params = self.connector.request_finished_all_groups(
                request, block_ids
            )
        if kv_xfer_params is not None and request.mrope_position_delta is not None:
            kv_xfer_params = {
                **kv_xfer_params,
                MROPE_POSITION_DELTA_KEY: request.mrope_position_delta,
            }
        if self.kv_checksum is not None:
            self.kv_checksum.request_finished(request, kv_xfer_params)
        return delay_free or partial_tail_delay, kv_xfer_params

    def _request_remaining_blocks(self, request: Request) -> int:
        """Blocks `request` still needs to hold its full sequence and be promoted."""
        extra_tokens = (
            1 + self.num_spec_tokens + self.num_lookahead_tokens
            if self.num_spec_tokens
            else 0
        )
        return self.kv_cache_manager.get_request_remaining_blocks(
            request, num_extra_tokens=extra_tokens
        )

    def _set_kv_fetch_stage(self, request: Request, stage: str | None) -> None:
        kv_fetch_stages = self._kv_fetch_stages
        if kv_fetch_stages is not None:
            prev_stage = kv_fetch_stages.pop(request, None)
            if prev_stage is not None:
                self._kv_fetch_counts[prev_stage] -= 1
            if stage is not None:
                kv_fetch_stages[request] = stage
                self._kv_fetch_counts[stage] += 1

    def _inflight_prefill_reserved_blocks(self) -> int:
        """Num blocks in-flight prefills still need to finish (their reservation)."""
        return self._parked_reserved_blocks + sum(
            self._request_remaining_blocks(req) for req in self._inflight_prefills
        )

    def _reserve_parked(self, request: Request) -> None:
        """Cache a parked async KV load's reservation. Set when parked and refreshed
        at promotion, the only points where the load's held blocks change."""
        if self.kv_cache_config.hisparse_host_num_blocks is not None:
            # HiSparse's depends on free host blocks, so it is summed on demand.
            self._inflight_prefills.add(request)
            return
        blocks = self._request_remaining_blocks(request)
        cached = self._parked_reservations.get(request, 0)
        self._parked_reserved_blocks += blocks - cached
        self._parked_reservations[request] = blocks

    def _unreserve_parked(self, request: Request) -> None:
        self._parked_reserved_blocks -= self._parked_reservations.pop(request, 0)

    def _load_restores_replay_window(self, request: Request, end_token: int) -> bool:
        """Whether the KV connector's load for `request` restores every DSV41
        SWA bounded-replay group, as a P/D transfer of the request's own blocks
        does; a prefix-cache store holds no window."""
        assert self.connector is not None
        loaded_groups = self.connector.get_loaded_kv_cache_group_ids_for_prefix(
            request, end_token
        )
        return bool(self.prefix_replay_group_ids) and set(
            self.prefix_replay_group_ids
        ).issubset(loaded_groups)

    def _shardq_context_pages(
        self, request: Request, num_computed_tokens: int, num_new_tokens: int
    ) -> int:
        """DCP ShardQ workspace pages `request`'s context takes in this step:
        its sequence length in 64-token pages, or 0 when DCP ShardQ does not
        apply or the request runs as a decode. A short chunk of a prefill
        counts too, which can only over-count."""
        if self.shardq_workspace_pages is None or (
            num_new_tokens <= self.shardq_decode_threshold
            and num_computed_tokens + 1 >= request.num_tokens
        ):
            return 0
        return cdiv(num_computed_tokens + num_new_tokens, PAGE_TOKENS)

    def _shardq_overflows(self, step_pages: dict[str, int], pages: int) -> bool:
        """Whether a prefill of `pages` workspace pages overflows the DCP
        ShardQ workspace after the step's earlier prefills. The step's first
        prefill always fits: one that fills the workspace alone keeps the DCP
        path."""
        assert self.shardq_workspace_pages is not None
        used = sum(step_pages.values())
        return used > 0 and used + pages > self.shardq_workspace_pages

    def _mark_prefix_replay(
        self, request: Request, num_hit_tokens: int, window_loaded: bool
    ) -> int:
        """Record where a prefix hit's replay starts and return the number of
        hit tokens to recompute; the caller rewinds the computed count by it.

        The replayed tokens are the hit's last window (see
        `Request.replay_start`): the worker rebuilds their sliding-window KV
        and leaves their cached KV alone. A hit whose KV load carries the
        window replays nothing.
        """
        if not self.prefix_replay_tokens:
            return 0
        if window_loaded:
            request.replay_start = 0
            return 0
        num_replay_tokens = min(self.prefix_replay_tokens, num_hit_tokens)
        request.replay_start = num_hit_tokens - num_replay_tokens
        return num_replay_tokens

    def _update_waiting_for_remote_kv(self, request: Request) -> None:
        """KV Connector: update request state after async recv is finished.

        When the kv transfer is ready, we cache the blocks
        and the request state will be moved back to WAITING from
        WAITING_FOR_REMOTE_KV.
        """
        assert self.connector is not None

        load_failed = request.request_id in self.failed_recving_kv_req_ids
        if load_failed:
            # Request had KV load failures; num_computed_tokens was already
            # updated in _update_requests_with_invalid_blocks
            if request.num_computed_tokens:
                # Cache any valid computed tokens.
                self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)
                if self.needs_kv_cache_zeroing:
                    # The failed load left the blocks beyond the valid
                    # prefix unwritten and their zeroing was skipped; zero
                    # them before they are recomputed locally.
                    self.kv_cache_manager.record_blocks_for_zeroing(
                        request.request_id, request.num_computed_tokens
                    )
            else:
                # No valid computed tokens, release allocated blocks.
                # There may be a local cache hit on retry.
                # (Freed blocks are re-recorded for zeroing when
                # reallocated, so the skipped blocks need no handling.)
                self.kv_cache_manager.free(request)

            self.failed_recving_kv_req_ids.remove(request.request_id)
        else:
            # Now that the blocks are ready, actually cache them.
            # This will cache the blocks iff caching is enabled.
            self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)

        # DSV41 SWA bounded replay recomputes the tail of a hit loaded without
        # its window, or of a failed load, which may have lost it; the replay
        # covers the last token. Otherwise a full prompt hit re-computes that
        # token so the next one can be sampled.
        num_replay_tokens = self._mark_prefix_replay(
            request,
            request.num_computed_tokens,
            window_loaded=not load_failed
            and self._load_restores_replay_window(request, request.num_computed_tokens),
        )
        if num_replay_tokens > 0:
            request.num_computed_tokens -= num_replay_tokens
        elif request.num_computed_tokens == request.num_tokens:
            request.num_computed_tokens = request.num_tokens - 1
        self.finished_recving_kv_req_ids.remove(request.request_id)

    def _can_start_waiting(self, request: Request) -> bool:
        """Whether `_handle_blocked_waiting_request` and the stale-output guard
        would let `request` proceed, without promoting it."""
        if request.num_stale_output_tokens and not request.drop_stale_output:
            return False
        if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
            return request.request_id in self.finished_recving_kv_req_ids
        if request.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
            struct_output_req = request.structured_output_request
            grammar = struct_output_req.grammar if struct_output_req else None
            return grammar is not None and not isinstance(grammar, Exception)
        return request.status != RequestStatus.WAITING_FOR_STREAMING_REQ

    def _handle_blocked_waiting_request(self, request: Request) -> bool:
        """Returns True if scheduling of this request should proceed, False if
        it should be skipped for this step."""
        if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
            # Check whether async loading requests are finished.
            request_id = request.request_id
            if request_id not in self.finished_recving_kv_req_ids:
                logger.debug("%s is still in WAITING_FOR_REMOTE_KVS state.", request_id)
                return False
            # Promote request to waiting or preempted.
            self._update_waiting_for_remote_kv(request)
            self._reserve_parked(request)
            if request.num_preemptions:
                request.status = RequestStatus.PREEMPTED
            else:
                request.status = RequestStatus.WAITING
            self._refresh_queued_workload(request)

        elif request.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
            # Check whether grammar compilation has finished.
            struct_output_req = request.structured_output_request
            if not struct_output_req or struct_output_req.grammar is None:
                return False
            if isinstance(struct_output_req.grammar, Exception):
                self.grammar_compile_error_reqs[request.request_id] = RequestError(
                    code="validation_error",
                    message=f"Invalid structured outputs: {struct_output_req.grammar}",
                )
                return False
            # Grammar is ready, promote to waiting state.
            request.status = RequestStatus.WAITING

        elif request.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
            # Streaming input request waiting for more input.
            assert not request.streaming_queue
            return False

        return True

    def _update_from_kv_xfer_finished(self, kv_connector_output: KVConnectorOutput):
        """KV Connector: update the scheduler state based on the output.

        The Worker side connectors add finished_recving and
        finished_sending reqs to the output.
        * if finished_sending: free the blocks
        # if finished_recving: add to state so we can
            schedule the request during the next step.
        """
        if self.connector is not None:
            self.connector.update_connector_output(kv_connector_output)

        # KV Connector:: update recv and send status from last step.
        for req_id in kv_connector_output.finished_recving or ():
            logger.debug("Finished recving KV transfer for request %s", req_id)
            assert req_id in self.requests
            self._kv_transfer_req_ids.discard(req_id)
            req = self.requests[req_id]
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                self.finished_recving_kv_req_ids.add(req_id)
                self._set_kv_fetch_stage(req, KV_FETCH_COMPLETED_WAITING)
            else:
                assert RequestStatus.is_finished(req.status)
                self._aborted_kv_loads.discard(req_id)
                self._free_blocks(self.requests[req_id])
        for req_id in kv_connector_output.finished_sending or ():
            logger.debug("Finished sending KV transfer for request %s", req_id)
            assert req_id in self.requests
            self._free_blocks(self.requests[req_id])

    def _update_requests_with_invalid_blocks(
        self,
        requests: Iterable[Request],
        invalid_block_ids: set[int],
        evict_blocks: bool = True,
    ) -> tuple[set[str], int, set[int]]:
        """Identify and update requests affected by invalid KV cache blocks.

        Scans `requests` for blocks in `invalid_block_ids`. For async requests
        (`evict_blocks=False`, still waiting on remote KV), truncates
        `num_computed_tokens` to the longest valid prefix. For running sync
        requests (`evict_blocks=True`), collects invalid and downstream blocks
        for eviction so `_handle_invalid_blocks` can evict and preempt them.

        Args:
            requests: The set of requests to scan for invalid blocks.
            invalid_block_ids: IDs of invalid blocks.
            evict_blocks: Whether to collect blocks for eviction (False for
                async requests which aren't cached yet).

        Returns:
            tuple:
                - affected_req_ids (set[str]): IDs of requests impacted by
                invalid blocks.
                - total_affected_tokens (int): Total number of tokens that must
                be recomputed across all affected requests.
                - blocks_to_evict (set[int]): Block IDs to evict from cache,
                including invalid blocks and downstream dependent blocks.

        """
        affected_req_ids: set[str] = set()
        total_affected_tokens = 0
        blocks_to_evict: set[int] = set()
        for request in requests:
            req_id = request.request_id
            # One block-id list per KV cache group; single-group layouts are
            # enforced by _handle_invalid_blocks.
            (req_block_ids,) = self.kv_cache_manager.get_block_ids(req_id)
            # Scan only blocks that may hold loaded KV: in-flight steps compute
            # their tokens rather than load them.
            req_num_computed_tokens = request.num_computed_tokens - (
                request.num_in_flight_tokens - request.num_stale_output_tokens
            )
            req_num_computed_blocks = (
                req_num_computed_tokens + self.block_size - 1
            ) // self.block_size
            for idx, block_id in zip(range(req_num_computed_blocks), req_block_ids):
                if block_id not in invalid_block_ids:
                    continue

                valid_prefix_tokens = idx * self.block_size
                total_affected_tokens += req_num_computed_tokens - valid_prefix_tokens
                affected_req_ids.add(req_id)
                if evict_blocks:
                    # Collect the invalid block and all downstream dependent blocks.
                    blocks_to_evict.update(req_block_ids[idx:])
                else:
                    request.num_computed_tokens = valid_prefix_tokens
                    self._refresh_queued_workload(request)
                break

        return affected_req_ids, total_affected_tokens, blocks_to_evict

    def _recompute_load_failure(self, req_id: str) -> bool:
        """Top-level policy, upgraded per request by the loading sub-connector's
        own policy (MultiConnector.recompute_load_failure)."""
        if self.recompute_kv_load_failures:
            return True
        fn = getattr(self.connector, "recompute_load_failure", None)
        # Only a real True upgrades (a connector without the method, or a mock,
        # keeps the top-level policy).
        return fn is not None and fn(req_id) is True

    def _handle_failed_recving(self, failed_req_ids: set[str]) -> set[str]:
        """Fail closed for layouts whose block IDs are not globally unique."""
        affected_req_ids: set[str] = set()
        for req_id in failed_req_ids:
            request = self.requests.get(req_id)
            if (
                request is not None
                and request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            ):
                if self._recompute_load_failure(req_id):
                    request.num_computed_tokens = 0
                    self._refresh_queued_workload(request)
                    self.failed_recving_kv_req_ids.add(req_id)
                    request.has_failed_kv_load = True
                    if not self.recompute_kv_load_failures:
                        logger.warning(
                            "Recovered from KV load failure: request %s "
                            "rescheduled (per-connector recompute policy).",
                            req_id,
                        )
                else:
                    affected_req_ids.add(req_id)
        return affected_req_ids

    def _handle_failed_sync_recving(
        self, failed_req_ids: set[str]
    ) -> tuple[set[str], set[str]]:
        """Recover requests whose synchronous KV load failed.

        The step's forward already ran on incomplete KV, so every block the
        load wrote is bad, in every KV cache group. Those blocks are evicted
        from the prefix cache, whatever the request's state now, together with
        the blocks any request holds from them on, and requests that already
        share them are handled too. Under the recompute policy the requests
        are preempted and recomputed from scratch, as recurrent state cannot
        resume from a partial prefix; otherwise they fail.

        Returns:
            (request IDs to skip in update_from_output, request IDs to fail).

        """
        bad_block_ids: list[set[int]] = [
            set() for _ in self.kv_cache_config.kv_cache_groups
        ]
        failed: dict[str, Request] = {}
        for req_id in failed_req_ids:
            block_ids = self._sync_kv_load_blocks.get(req_id)
            if block_ids is None:
                logger.warning(
                    "Ignoring a synchronous KV load failure for request %s, "
                    "which did not load synchronously in this step.",
                    req_id,
                )
                continue
            for group_bad, ids in zip(bad_block_ids, block_ids):
                group_bad.update(ids)
            request = self.requests.get(req_id)
            if request is not None and not request.is_finished():
                failed[req_id] = request

        affected = {
            req_id
            for req_id, request in failed.items()
            if request.status == RequestStatus.RUNNING
            # A request restarted since this load holds new blocks.
            and not request.has_failed_kv_load
        }
        # Preempted, or restarted and resumed, before this output arrived.
        preempted_early = set(failed) - affected
        async_affected: set[str] = set()
        blocks_to_evict = [set(ids) for ids in bad_block_ids]
        for request in self.requests.values():
            if request.status not in (
                RequestStatus.RUNNING,
                RequestStatus.WAITING_FOR_REMOTE_KVS,
            ):
                continue
            # Everything a request holds from its first bad block on was
            # computed over incomplete KV, including blocks of later steps.
            block_ids = self.kv_cache_manager.get_block_ids_from_first_of(
                request.request_id, bad_block_ids
            )
            if block_ids is None:
                continue
            for group_evict, ids in zip(blocks_to_evict, block_ids):
                group_evict.update(ids)
            if request.status == RequestStatus.RUNNING:
                affected.add(request.request_id)
            elif request.request_id not in failed:
                async_affected.add(request.request_id)

        self.kv_cache_manager.evict_blocks_by_group(blocks_to_evict)
        failed_async = self._handle_failed_recving(async_affected)

        # One policy per failed load: the requests sharing its blocks follow it.
        if not self.recompute_kv_load_failures and not (
            failed and all(map(self._recompute_load_failure, failed))
        ):
            to_fail = affected | preempted_early | failed_async
            if to_fail:
                logger.error(
                    "Failing %d request(s) due to synchronous KV load failure "
                    "(failure_policy=fail). Request IDs: %s",
                    len(to_fail),
                    to_fail,
                )
            return to_fail, to_fail

        for req_id in preempted_early:
            # Its in-flight output came from the bad forward.
            failed[req_id].drop_stale_output = True
            failed[req_id].has_failed_kv_load = True
        self._restart_after_failed_sync_load(affected)
        if affected or preempted_early or async_affected:
            logger.warning(
                "Recovered from synchronous KV load failure: %d request(s) "
                "preempted for recompute, %d waiting request(s) rescheduled.",
                len(affected) + len(preempted_early),
                len(async_affected),
            )
        return affected | failed_async, failed_async

    def _restart_after_failed_sync_load(self, req_ids: set[str]) -> None:
        """Preempt the running requests in `req_ids`, which consumed KV that
        a synchronous load failed to deliver.

        A running request cannot be rewound in place: the model runner keeps
        its own progress for it and later steps may already be in flight.
        Preemption drops both, and the request recomputes from its valid
        cached prefix rather than loading again.
        """
        timestamp = time.monotonic()
        restarted = [r for r in self.running if r.request_id in req_ids]
        self.running = remove_all(self.running, set(restarted))
        # Preempt in reverse order so the requests resume in FIFO order.
        for request in reversed(restarted):
            request.has_failed_kv_load = True
            self._preempt_request(request, timestamp, drop_stale_output=True)

    def _handle_invalid_blocks(
        self, invalid_block_ids: set[int]
    ) -> tuple[set[str], set[str]]:
        """Handle requests affected by invalid KV cache blocks.

        Returns:
            (request IDs to skip in update_from_output, request IDs to fail).

        """
        if len(self.kv_cache_config.kv_cache_groups) > 1:
            # Block IDs are only unique within a group, so a flat set of
            # invalid block IDs cannot be mapped back to requests.
            raise RuntimeError(
                "A KV connector reported block-level load failures "
                "(invalid_block_ids) which is not supported for models "
                "with multiple KV cache groups. "
                "Connectors must report failed requests via "
                "KVConnectorTransferResults.failed_recving (asynchronous "
                "loads) or failed_sync_recving (synchronous loads) instead."
            )

        rec = self._recompute_load_failure

        # handle async KV loads (not cached yet, evict_blocks=False)
        async_load_reqs = (
            req
            for req in self.kv_holding_waiting
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        )
        async_failed_req_ids, num_failed_tokens, _ = (
            self._update_requests_with_invalid_blocks(
                async_load_reqs, invalid_block_ids, evict_blocks=False
            )
        )
        total_failed_requests = len(async_failed_req_ids)
        total_failed_tokens = num_failed_tokens

        # handle sync loads (may be cached, collect blocks for eviction)
        sync_failed_req_ids, num_failed_tokens, sync_blocks_to_evict = (
            self._update_requests_with_invalid_blocks(
                self.running, invalid_block_ids, evict_blocks=True
            )
        )
        total_failed_requests += len(sync_failed_req_ids)
        total_failed_tokens += num_failed_tokens

        if not total_failed_requests:
            return set(), set()

        async_rec_ids = {r for r in async_failed_req_ids if rec(r)}
        sync_rec_ids = {r for r in sync_failed_req_ids if rec(r)}
        fail_ids = (async_failed_req_ids - async_rec_ids) | (
            sync_failed_req_ids - sync_rec_ids
        )

        # Evict invalid blocks and downstream dependent blocks from the prefix cache
        # before failing or preempting so no request can hit stale KV.
        if sync_blocks_to_evict:
            self.kv_cache_manager.evict_blocks(sync_blocks_to_evict)

        if fail_ids:
            logger.error(
                "Failing %d request(s) due to KV load failure "
                "(failure_policy=fail, %d tokens affected). Request IDs: %s",
                len(fail_ids),
                total_failed_tokens,
                fail_ids,
            )
        n_rec_reqs = len(async_rec_ids) + len(sync_rec_ids)
        if n_rec_reqs:
            logger.warning(
                "Recovered from KV load failure: "
                "%d request(s) rescheduled (%d tokens affected).",
                n_rec_reqs,
                total_failed_tokens,
            )

        # Mark async requests with KV load failures for retry once loading completes
        self.failed_recving_kv_req_ids |= async_rec_ids
        for req_id in async_rec_ids:
            self.requests[req_id].has_failed_kv_load = True
        self._restart_after_failed_sync_load(sync_rec_ids)
        # (skip in update_from_output, fail with an error)
        return fail_ids | sync_rec_ids, fail_ids
