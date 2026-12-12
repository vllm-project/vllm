# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import itertools
import time
from collections import defaultdict, deque
from collections.abc import Iterable, Sequence
from dataclasses import replace
from importlib.metadata import entry_points
from math import lcm, sqrt
from typing import Any

from vllm.compilation.cuda_graph import CUDAGraphStat
from vllm.config import KVEventsConfig, VllmConfig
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
from vllm.logger import init_logger
from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalRegistry
from vllm.multimodal.encoder_budget import MultiModalBudget
from vllm.multimodal.inputs import MultiModalKwargsItem
from vllm.multimodal.utils import get_mm_features_in_window
from vllm.outputs import RequestError
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockFreeClock, SlotBlockPool
from vllm.v1.core.encoder_cache_manager import (
    EncoderCacheManager,
    EncoderDecoderCacheManager,
)
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.admission import AdmissionOrder, create_admission_order
from vllm.v1.core.sched.dp_prefill_balance import (
    DPPrefillBalance,
    DPPrefillExchange,
    DPPrefillReport,
    time_cap_cost_budget,
)
from vllm.v1.core.sched.dp_prefill_hold import PrefillHold
from vllm.v1.core.sched.interface import PauseState, SchedulerInterface
from vllm.v1.core.sched.output import (
    CachedRequestData,
    GrammarOutput,
    IterationDetails,
    KVConnectorBlockState,
    NewRequestData,
    SchedulerOutput,
    trim_new_request_data,
)
from vllm.v1.core.sched.pp_utils import PPMicrobatchCap
from vllm.v1.core.sched.prefill_utils import WaitingPrefillEstimator
from vllm.v1.core.sched.request_queue import (
    RequestQueue,
    SchedulingPolicy,
    create_request_queue,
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
    get_mamba_extra_tail_checkpoint_position,
    get_reusable_prefix_length,
    is_mamba_prefill_checkpoint_valid,
)
from vllm.v1.metrics.iteration_workload import (
    QueuedWorkloadTally,
    make_scheduled_workload,
)
from vllm.v1.metrics.perf import ModelMetrics, PerfStats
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
from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup
from vllm.v1.spec_decode.metrics import SpecDecodingStats
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.token_buffer import extend_from_slice
from vllm.v1.utils import record_function_or_nullcontext

logger = init_logger(__name__)

# Entry-point group of installed logits processor plugins (see
# vllm.v1.worker.gpu.sample.logits_processor.loader.LOGITSPROCS_GROUP).
_LOGITSPROCS_GROUP = "vllm.logits_processors"
# Speculative methods whose drafter reads a request's earlier token ids.
_TOKEN_HISTORY_SPEC_METHODS = ("ngram", "ngram_gpu", "suffix")


def new_req_token_trim_supported(vllm_config: VllmConfig) -> bool:
    """Whether new requests may ship only the token ids the workers read
    (`SchedulerConfig.trim_new_request_token_ids`).

    False when the option is off, or when an engine-wide worker-side reader of
    a request's earlier token ids may be active: M-RoPE position setup,
    token-history speculators (n-gram, suffix), watermarking and custom logits
    processors (configured or installed as plugins). The CPU model runner keeps
    whole token lists, so it is excluded too. The per-request readers are
    checked by `trim_new_request_data`.
    """
    if not vllm_config.scheduler_config.trim_new_request_token_ids:
        return False
    if current_platform.is_cpu():
        return False
    model_config = vllm_config.model_config
    speculative_config = vllm_config.speculative_config
    if speculative_config is not None and (
        speculative_config.method in _TOKEN_HISTORY_SPEC_METHODS
        or speculative_config.speculator_config.prefer_dense_token_history
    ):
        return False
    return not (
        model_config.uses_mrope
        or getattr(vllm_config, "watermark_config", None) is not None
        or bool(model_config.logits_processors)
        or len(entry_points(group=_LOGITSPROCS_GROUP)) > 0
    )


def _log_bucket(n: int) -> int:
    return n.bit_length() if n < 1024 else 10 + n // 1024


class Scheduler(SchedulerInterface):
    _encoder_cache_epoch: int = 0
    # Set in __init__; the class default keeps stock behaviour for schedulers
    # built without it (tests use object.__new__).
    trim_new_req_token_ids: bool = False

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
        # Same-step loads (KVConnectorBase_V1.load_lands_before_step): requests
        # computing in their admission step over a connector load that lands
        # before the forward, until that step's output arrives.
        self._same_step_loads: set[str] = set()
        # Same-step loads whose step output arrived, or whose request finished
        # or failed first: the workers also list them in finished_recving,
        # which skips them once.
        self._same_step_landed: set[str] = set()
        # Same-step loads a worker reported finished before their step's
        # output arrived: that output must not expect another report.
        self._same_step_reported: set[str] = set()
        # Requests preempted by a failed same-step load since the last
        # schedule(): admitted again only after their workers drop them.
        self._same_step_preempted: set[str] = set()
        self.failed_recving_kv_req_ids: set[str] = set()
        # Bounded connector lookup wait (connector_lookup_timeout_s): when each
        # waiting request's lookup first came back pending, and the requests
        # already admitted without their external hit (warned once).
        self.connector_lookup_timeout_s = (
            self.scheduler_config.connector_lookup_timeout_s
        )
        self._connector_lookup_pending_since: dict[str, float] = {}
        self._connector_lookup_timed_out: set[str] = set()

        # No-progress preemption (no_progress_preempt_s): start of the current
        # run of steps that scheduled zero tokens with stuck partial prefills.
        self.no_progress_preempt_s = self.scheduler_config.no_progress_preempt_s
        self.no_progress_preempt_kv_usage = (
            self.scheduler_config.no_progress_preempt_kv_usage
        )
        self._no_progress_since: float | None = None
        self.num_no_progress_preemptions = 0
        # Share of a step's token budget kept for ready KV-holding requests.
        self.loaded_kv_admission_reserve = (
            self.scheduler_config.loaded_kv_admission_reserve
        )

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
            prefix_cache_policy=self.cache_config.prefix_cache_policy,
            mamba_low_priority_snapshot_prompt_len=(
                self.cache_config.mamba_low_priority_snapshot_prompt_len
            ),
            mamba_conversation_max_turns=(
                self.cache_config.mamba_conversation_max_turns
            ),
            mamba_conversation_max_turns_mode=(
                self.cache_config.mamba_conversation_max_turns_mode
            ),
        )
        # Mamba managers already account for their speculative state blocks.
        num_spec_decode_tokens = (
            1 + self.num_spec_tokens + self.num_lookahead_tokens
            if self.num_spec_tokens
            else 0
        )
        self._spec_decode_step_blocks = sum(
            cdiv(num_spec_decode_tokens, manager.block_size)
            for manager in self.kv_cache_manager.coordinator.single_type_managers
            if not isinstance(manager, MambaManager)
        )
        # Bind after construction so connectors can access the cache manager.
        if self.connector is not None:
            self.connector.bind_kv_cache_manager(self.kv_cache_manager)
        self.kv_checksum = KVChecksumScheduler.create(
            self.vllm_config, self.kv_cache_manager, self.connector
        )
        # Settled allocation for connectors that write a new load's blocks
        # outside the GPU stream order (BlockFreeClock). Off unless the
        # connector asks for it: no clock, stock free order.
        self.block_free_clock: BlockFreeClock | None = None
        if self.connector is not None and self.connector.wants_settled_allocation:
            depth = self.vllm_config.max_concurrent_batches
            if depth > BlockFreeClock.MAX_PROVEN_DEPTH:
                logger.warning(
                    "KV connector %s asks for settled block allocation, which "
                    "is only supported with at most %d batches in flight (got "
                    "%d: pipeline parallelism or async scheduling depth > 2); "
                    "settled allocation is disabled and the connector must "
                    "order every load after the in-flight steps.",
                    type(self.connector).__name__,
                    BlockFreeClock.MAX_PROVEN_DEPTH,
                    depth,
                )
            else:
                self.block_free_clock = BlockFreeClock(depth)
                managers = self.kv_cache_manager.coordinator.single_type_managers
                for pool in dict.fromkeys(m.block_pool for m in managers):
                    pool.free_clock = self.block_free_clock

        self.use_pp = self.parallel_config.pipeline_parallel_size > 1
        # PP, not with DP, whose busy loop runs a dummy batch on idle steps.
        self.skip_idle_steps = (
            self.use_pp and self.parallel_config.data_parallel_size == 1
        )
        # In-flight empty step that no request needs; blocks should_schedule().
        self._idle_step: SchedulerOutput | None = None
        self._pending_encoder_input_ids: dict[str, set[int]] = {}
        # A new request ships its token ids to the workers only from the first
        # position they read (`trim_new_request_data`); off by default.
        self.trim_new_req_token_ids = new_req_token_trim_supported(vllm_config)
        self.num_new_reqs_trimmed = 0
        self.num_new_reqs_untrimmed = 0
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
        self.scheduler_reserve_full_isl = (
            self.scheduler_config.scheduler_reserve_full_isl
        )
        # Prefill KV wedge guards (SchedulerConfig.prefill_admission_invariant
        # and kv_holding_liveness).
        self._admit_invariant = self.scheduler_config.prefill_admission_invariant
        self._kv_liveness = self.scheduler_config.kv_holding_liveness
        # Liveness releases so far (requests, blocks freed), for logs/tests.
        self.num_liveness_released_reqs = 0
        self.num_liveness_released_blocks = 0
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
        # Admission order of the waiting queues (SchedulerConfig.
        # prefill_admission); None keeps arrival order.
        self.admission_order: AdmissionOrder | None = (
            create_admission_order(self.scheduler_config, self.connector)
            if self.policy == SchedulingPolicy.FCFS
            else None
        )
        # Cost-sized prompt chunks (SchedulerConfig.prefill_context_cost_c0).
        self.ctx_cost_c0 = self.scheduler_config.prefill_context_cost_c0
        self.ctx_cost_budget = (
            self._ctx_cost(
                self.max_num_scheduled_tokens,
                self.scheduler_config.prefill_context_cost_ref_len,
            )
            if self.ctx_cost_c0
            else 0.0
        )
        # Long prompts last (SchedulerConfig.prefill_long_prompt_last_tokens):
        # request id -> step in which it first had more than that many prompt
        # tokens left while running.
        self.long_prompt_last_tokens = (
            self.scheduler_config.prefill_long_prompt_last_tokens
        )
        self._long_prompt_since: dict[str, int] = {}
        # This step's long prompts last (excluded from the time cap's demand).
        self._long_prompt_last_ids: set[str] = set()
        # DP prefill balancing (SchedulerConfig.dp_prefill_balance). The DP
        # engine core arms one schedule() with the step's exchange
        # (set_dp_prefill_exchange) and applies each exchange's outcome to the
        # next steps (set_dp_prefill_balance).
        self._dp_prefill_exchange: DPPrefillExchange | None = None
        # DP lockstep step cap: the token budget of the next steps; None = the
        # configured budget.
        self._dp_step_token_cap: int | None = None
        # Time-unit step cap: the cost budget the last exchange set for the
        # next steps (None before the first one), and this step's.
        self.time_cap = (
            self.scheduler_config.dp_prefill_balance == "time_cap"
            and bool(self.ctx_cost_c0)
        )
        self._time_cap_next: float | None = None
        self._step_cost_cap: float | None = None
        if (
            self.scheduler_config.dp_prefill_balance != "off"
            and self.parallel_config.data_parallel_size == 1
        ):
            logger.warning_once(
                "dp_prefill_balance=%s has no effect without data parallelism.",
                self.scheduler_config.dp_prefill_balance,
            )

        self.has_mamba_layers = kv_cache_config.has_mamba_layers
        self.needs_kv_cache_zeroing = kv_cache_config.needs_kv_cache_zeroing
        self.need_mamba_block_aligned_split = (
            self.has_mamba_layers and self.cache_config.enable_prefix_caching
        )
        self.pp_microbatch_cap = PPMicrobatchCap.create(
            self, self.parallel_config.pipeline_parallel_size
        )
        mamba_params = [
            group.manager_config.params
            for group in kv_cache_config.kv_cache_groups
            if isinstance(group.manager_config.params, MambaManager.Params)
        ]
        # The Mamba checkpoint unit is the Mamba groups' block, which the Mamba
        # manager and the worker use. cache_config.block_size is the smallest
        # prefix-cacheable group's block (EngineCore), which a smaller group
        # (e.g. a sliding-window draft group) can drag below the Mamba block.
        mamba_block_sizes = {
            group.block_size
            for group in kv_cache_config.kv_cache_groups
            if isinstance(group.manager_config.params, MambaManager.Params)
        }
        # Mixed Mamba block sizes keep the engine minimum (unchanged behaviour).
        self.mamba_block_size = (
            mamba_block_sizes.pop()
            if len(mamba_block_sizes) == 1
            else self.cache_config.block_size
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
            and self.kv_cache_manager.coordinator.enable_partial_hash_hits
        )
        # Only split at shared-prefix junctions the manager can publish.
        self.mamba_shared_prefix_checkpoint = (
            self.mamba_partial_cache_hit
            and self.kv_cache_manager.mamba_shared_prefix_checkpoint
        )
        # Opt-in: also end a chunk at a block-aligned checkpoint shortly before
        # the prompt tail (0 = off), for requests that later diverge a little
        # before this prompt's end.
        self.mamba_extra_tail_checkpoint_tokens = (
            self.cache_config.mamba_extra_tail_checkpoint_tokens
            if self.need_mamba_block_aligned_split
            else 0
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

    def _drafts_unused(
        self, request: Request, num_computed_tokens: int, num_new_tokens: int
    ) -> bool:
        """Whether the drafts proposed for `request` after this step are sure to
        go unused.

        Drafts proposed after a step are verified in the request's next decode
        step. They go unused when no such step follows, in two cases:

        1. This step is a non-final prefill chunk. It samples no token, and the
           scheduler drops drafts proposed after a prefill chunk.
        2. This step samples the request's last output token: even if every
           draft is rejected, the request reaches `max_tokens` and finishes.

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

        # Case 2: this step samples the request's last output token. Drafts may
        # all be rejected, so count only the output tokens the request is sure
        # to have once this step finishes: the verified ones, plus one from each
        # step that samples. This step samples one.
        min_num_output_tokens = request.num_output_tokens + 1
        if request.num_output_placeholders > 0:
            # Async scheduling: steps that sample are still in flight.
            min_num_output_tokens += self._min_in_flight_output_tokens(request)
        # Reaching max_tokens finishes the request, so no step verifies the drafts.
        return min_num_output_tokens >= request.max_tokens

    def _min_in_flight_output_tokens(self, request: Request) -> int:
        """Min output tokens added by in-flight steps, even if all drafts are
        rejected. At least one, for diffusion (no bonus token per step)."""
        return max(
            1, request.num_output_placeholder_steps * self.num_sampled_tokens_per_step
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

        block_size = self.mamba_block_size
        ckpt_block_size = (
            self.hash_block_size if self.mamba_partial_cache_hit else self.block_size
        )
        last_cache_position = get_reusable_prefix_length(
            request.num_tokens,
            num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
            alignment_tokens=block_size,
        )

        end = start + num_new_tokens
        extra_tail_tokens = getattr(self, "mamba_extra_tail_checkpoint_tokens", 0)
        if extra_tail_tokens:
            if request.mamba_extra_checkpoint is None:
                # Decided once, at the first prefill chunk, from its resume point.
                request.mamba_extra_checkpoint = (
                    get_mamba_extra_tail_checkpoint_position(
                        request.num_prompt_tokens,
                        start,
                        self.hash_block_size,
                        block_size,
                        self.num_hash_lookahead_tokens,
                        extra_tail_tokens,
                        self.cache_config.mamba_extra_tail_checkpoint_min_span,
                    )
                )
            if start < request.mamba_extra_checkpoint < end:
                # Never run past the extra checkpoint. The chunk is then not the
                # prompt's last, so the rules below treat it as an intermediate
                # chunk (block-aligned end, no internal tail checkpoint).
                end = request.mamba_extra_checkpoint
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
            # getattr: the split is also called on bare scheduler stand-ins.
            step_cap = getattr(self, "_dp_step_token_cap", None)
            if step_cap is not None:
                max_prefill_tokens = min(max_prefill_tokens, step_cap)
            long_prefill_threshold = self.scheduler_config.long_prefill_token_threshold
            if long_prefill_threshold > 0:
                max_prefill_tokens = min(max_prefill_tokens, long_prefill_threshold)
            aligned_end = end // block_size * block_size
            if aligned_end > start or block_size <= max_prefill_tokens:
                end = aligned_end
            elif self.mamba_partial_cache_hit:
                # A sub-block end, e.g. a budget cut: keep it on the hash grid,
                # so that the next chunk, starting there, can export the prompt
                # checkpoint internally (`is_mamba_prefill_checkpoint_valid`
                # needs a hash-aligned query start).
                grid_end = end // self.hash_block_size * self.hash_block_size
                if grid_end > start:
                    end = grid_end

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

    def _reserve_prefill_lookahead(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
    ) -> int:
        """Never end a prefill chunk within num_prefill_lookahead of the
        prefill end.

        At a chunked-prefill boundary, the multi-module MTP drafter consumes
        the next num_prefill_lookahead known prefill tokens as draft inputs. A
        boundary closer to the end than that would make it fall back to
        sampled drafts, permanently polluting the trailing modules' KV caches.
        Either finish the prefill or leave at least num_prefill_lookahead for
        the next chunk. No-op for eagle-family drafters (lookahead 1).
        """
        remaining = request.num_tokens - num_computed_tokens - num_new_tokens
        if 0 < remaining < self.num_prefill_lookahead:
            num_new_tokens -= self.num_prefill_lookahead - remaining
        return max(num_new_tokens, 0)

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        self.current_step += 1
        if self.block_free_clock is not None:
            # Frees from here until this call returns are recent for connector
            # loads issued during the next call (BlockFreeClock).
            self.block_free_clock.tick()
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
        if self._dp_step_token_cap is not None:
            # DP lockstep step cap (SchedulerConfig.dp_prefill_balance).
            token_budget = min(token_budget, self._dp_step_token_cap)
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
        num_eligible_reqs = num_running + num_waiting
        if (
            self.scheduler_config.long_prefill_token_threshold_computable_only
            and num_eligible_reqs > 1
        ):
            # Requests still waiting on their KV lookup or load cannot run in
            # this step: they starve nobody, so they do not shrink the cap.
            num_eligible_reqs -= self._num_blocked_waiting()
        long_prefill_token_threshold = self._effective_long_prefill_threshold(
            num_eligible_reqs
        )

        # Budget the running prompt chunks leave for KV-holding waiting
        # requests that are ready to admit (e.g. finished P/D KV loads).
        loaded_kv_reserve = self._loaded_kv_admission_reserve(token_budget)

        # Cost-sized prompt chunks: this step's remaining cost budget (scaled
        # with a DP step cap below the configured token budget).
        ctx_left = self._step_ctx_cost_budget(token_budget)
        if self.time_cap:
            # Time-unit step cap: the cost budget the last DP exchange set for
            # this step (the same on every DP rank) replaces the static one.
            self._step_cost_cap = self._time_cap_next
            if self._step_cost_cap is not None:
                ctx_left = self._step_cost_cap

        # DP prefill pull-up: the running prompt chunks cut by the long-prefill
        # threshold get their KV slots after the waiting queue and the long
        # prompts last, once every DP rank's token count is known
        # (_dp_prefill_pull_up). Exactly one exchange per armed schedule().
        dp_exchange = self._dp_prefill_exchange
        self._dp_prefill_exchange = None
        dp_pull_reqs: dict[str, tuple[Request, int]] = {}
        defer_dp_pull = (
            dp_exchange is not None
            and long_prefill_token_threshold > 0
            and self._dp_pull_kv_headroom()
        )

        # Long prompts last: the running long prompts the running loop skips;
        # they take the budget left after the waiting queue
        # (_schedule_long_prompts_last).
        long_prompts = self._long_prompts_last() if self.long_prompt_last_tokens else []
        long_prompt_ids = {r.request_id for r in long_prompts}
        self._long_prompt_last_ids = long_prompt_ids
        long_prompts_skipped: set[str] = set()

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

            if request.request_id in long_prompt_ids:
                # Long prompts last: this chunk goes after the other running
                # requests and the waiting queue. It still counts as a prefill
                # in this step: new decode admissions are not padded for a
                # uniform-decode step that will carry a prompt chunk.
                long_prompts_skipped.add(request.request_id)
                prefill_scheduled = True
                req_index += 1
                continue

            if self._ec_transfer_pending(
                request, request.num_computed_tokens - request.num_output_placeholders
            ):
                req_index += 1
                continue

            num_new_tokens = (
                request.num_tokens_with_spec
                + request.num_output_placeholders
                - request.num_computed_tokens
            )
            num_unclipped_tokens = num_new_tokens
            if 0 < long_prefill_token_threshold < num_new_tokens:
                num_new_tokens = long_prefill_token_threshold
            num_new_tokens = min(
                num_new_tokens, token_budget, input_budget - draft_slots
            )
            if (
                ctx_left is not None
                and request.num_computed_tokens < request.num_prompt_tokens
            ):
                # Cost-sized prompt chunk; decode rows are never cut.
                num_new_tokens = min(
                    num_new_tokens,
                    self._ctx_cost_tokens(
                        ctx_left, request.num_computed_tokens, not num_scheduled_tokens
                    ),
                )
            if (
                loaded_kv_reserve > 0
                and request.num_computed_tokens < request.num_prompt_tokens
            ):
                # A prompt chunk (e.g. a recompute) must not take the budget of
                # requests whose KV is already loaded: starved, their remote
                # leases expire and they fall back to recompute too.
                num_new_tokens = min(
                    num_new_tokens, max(0, token_budget - loaded_kv_reserve)
                )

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
            new_encoder_compute_budget = encoder_compute_budget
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
                    request.num_computed_tokens,
                    num_new_tokens,
                    encoder_compute_budget,
                    shift_computed_tokens=self.num_prefill_lookahead,
                    publication_inputs=publication_inputs,
                )

            # Multi-module MTP: avoid ending a prefill chunk within
            # num_prefill_lookahead of the prefill end.
            num_new_tokens = self._reserve_prefill_lookahead(
                request, request.num_computed_tokens, num_new_tokens
            )

            if num_new_tokens == 0:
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

            if (
                defer_dp_pull
                and num_unclipped_tokens > long_prefill_token_threshold
                and not request.spec_token_ids
                and not request.has_encoder_inputs
            ):
                # DP prefill pull-up: book the stock chunk now (same budgets
                # and order as without it); its KV slots, and any pulled-up
                # tokens, are allocated in _dp_prefill_pull_up.
                request_id = request.request_id
                scheduled_running_reqs.append(request)
                prefill_scheduled |= request.is_prefill_chunk
                req_to_new_blocks[request_id] = (
                    self.kv_cache_manager.empty_kv_cache_blocks
                )
                num_scheduled_tokens[request_id] = num_new_tokens
                token_budget -= num_new_tokens
                if ctx_left is not None:
                    ctx_left -= self._ctx_cost(
                        num_new_tokens, request.num_computed_tokens
                    )
                input_budget -= num_new_tokens + draft_slots
                dp_pull_reqs[request_id] = (request, num_unclipped_tokens)
                req_index += 1
                continue

            # Schedule newly needed KV blocks for the request.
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

                    # The request cannot be scheduled.
                    # Preempt the lowest-priority request.
                    if self.policy == SchedulingPolicy.PRIORITY:
                        preempted_req = max(
                            self.running,
                            key=lambda r: (r.priority, r.arrival_time),
                        )
                    else:
                        preempted_req = self.running[-1]

                    # A deferred free will not help with immediate allocation.
                    if not self._request_blocks_can_be_freed(preempted_req):
                        break

                    if self.policy == SchedulingPolicy.PRIORITY:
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
                            token_budget += restored
                            if ctx_left is not None:
                                ctx_left += self._ctx_cost(
                                    restored, preempted_req.num_computed_tokens
                                )
                            input_budget += restored + draft_slots
                            req_to_new_blocks.pop(preempted_req_id)
                            scheduled_spec_decode_tokens.pop(preempted_req_id, None)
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
                    preempted_reqs.append(preempted_req)
                    if preempted_req == request:
                        # No more request to preempt. Cannot schedule this request.
                        break

            if new_blocks is None:
                if (
                    self.policy == SchedulingPolicy.PRIORITY
                    and request.status == RequestStatus.PREEMPTED
                ):
                    # The request was the lowest-priority running request and
                    # preempted itself. The requests after it have higher
                    # priority and may still fit (it just freed its blocks);
                    # it was removed from `self.running`, so `req_index`
                    # already points at the next one.
                    continue
                # Cannot schedule this request.
                break

            # Schedule the request.
            scheduled_running_reqs.append(request)
            prefill_scheduled |= request.is_prefill_chunk
            request_id = request.request_id
            req_to_new_blocks[request_id] = new_blocks
            num_scheduled_tokens[request_id] = num_new_tokens
            token_budget -= num_new_tokens
            if ctx_left is not None:
                ctx_left -= self._ctx_cost(num_new_tokens, request.num_computed_tokens)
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
                encoder_compute_budget = new_encoder_compute_budget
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

        # Next, schedule the WAITING requests.
        stopped_on_kv = bool(preempted_reqs)
        if not preempted_reqs and self._pause_state != PauseState.PAUSED_ALL:
            if self.cache_aware_window and not defer_prefills:
                self._reorder_waiting_by_cached_prefix()
            elif self.admission_order is not None and not defer_prefills:
                self._order_waiting_for_admission()

            step_skipped_waiting: deque[Request] = deque()
            step_skipped_kv_holding: deque[Request] = deque()
            step_skipped_async_kv: deque[Request] = deque()
            # Async loads started this step: newer than any block-holder.
            step_started_kv_loads: list[Request] = []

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
            # First KV-holding request of this pass that could not allocate
            # (kv_holding_liveness: skipped, not a reason to end the pass).
            kv_blocked_head: Request | None = None
            while True:
                # Paused streaming sessions (WAITING_FOR_STREAMING_REQ) are not
                # in `running` but still hold a model-runner request slot.
                num_running = len(self.running) + self.num_waiting_for_streaming_input
                # An exhausted input budget (spec-decode draft slots) admits no
                # compute either; async loads need none of it.
                loads_only = (
                    num_running >= self.max_num_active_reqs
                    or token_budget <= 0
                    or input_budget <= draft_slots
                )
                if not loads_only:
                    # Requests holding KV blocks are always drained first, and are
                    # the only ones admitted under PAUSED_NEW (e.g. async KV loads).
                    request_queue = self.kv_holding_waiting
                    if not request_queue and self._pause_state == PauseState.UNPAUSED:
                        request_queue = self._next_waiting_queue(take_async_kv)
                    elif (
                        self.admission_order is not None
                        and self.admission_order.ranks_kv_holding
                        and self._pause_state == PauseState.UNPAUSED
                    ):
                        # The admission order ranks KV-holding requests too.
                        request_queue = self._admission_pick(
                            request_queue, self._next_waiting_queue(take_async_kv)
                        )
                elif (
                    take_async_kv
                    and self.scheduler_config.max_num_inflight_kv_loads
                    and self._pause_state == PauseState.UNPAUSED
                ):
                    # No running slot or token budget left: start async KV loads
                    # only, which take neither until their KV has arrived.
                    request_queue = self.async_kv_waiting
                else:
                    break
                if not request_queue:
                    break
                if (
                    kv_blocked_head is not None
                    and request_queue is not self.kv_holding_waiting
                ):
                    # A KV-holding request is short of blocks: requests that
                    # hold none must not take blocks ahead of it.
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

                if request_id in self._same_step_preempted:
                    # Preempted by a failed same-step load: this step's
                    # preempted_req_ids drops it from the workers first.
                    skip_request(request_queue)
                    continue

                # Check that adding the request still respects the max_loras constraint.
                if self.lora_config and waiting_lora_blocked(request):
                    # Scheduling would exceed max_loras, skip.
                    skip_request(request_queue)
                    continue

                num_external_computed_tokens = 0
                load_kv_async = False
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
                            if not self._connector_lookup_expired(request_id):
                                # The request cannot be scheduled because
                                # the KVConnector couldn't determine
                                # the number of matched tokens.
                                skip_request(request_queue)
                                continue
                            # Bounded wait: admit without the external hit.
                            ext_tokens, load_kv_async = 0, False
                        elif self.connector_lookup_timeout_s is not None:
                            self._connector_lookup_pending_since.pop(request_id, None)
                            self._connector_lookup_timed_out.discard(request_id)

                        if self.prefix_replay_tokens and not (
                            ext_tokens and self._load_restores_replay_window(request)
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
                    ) and self._load_restores_replay_window(request)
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

                # A synchronous connector load that lands before this step's
                # forward lets the request compute now (same-step load). Only a
                # prefill-only request (max_tokens 1) that finishes its prompt
                # in this step does, so a failed load costs only this step's
                # output (_handle_failed_recving); any other candidate, or one
                # met without compute budget, loads async instead.
                same_step_load = (
                    not load_kv_async
                    and num_external_computed_tokens > 0
                    and self.connector is not None
                    and self.connector.load_lands_before_step(request)
                )
                if same_step_load and (
                    request.max_tokens != 1
                    or request.has_encoder_inputs
                    or self.prefix_replay_tokens
                    or loads_only
                    or defer_prefills
                ):
                    load_kv_async, same_step_load = True, False
                    self._set_kv_fetch_stage(request, KV_FETCH_WAITING_TO_START)

                if (
                    load_kv_async
                    and (
                        num_async_kv_loads >= max_async_kv_loads
                        or not self._admits_inflight_kv_load()
                    )
                ) or (loads_only and not load_kv_async):
                    # Past an async KV load limit, or needs a running slot while none
                    # is free. It waits at the head of its queue; others may admit.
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
                    if (
                        ctx_left is not None
                        and num_computed_tokens < request.num_tokens - 1
                    ):
                        # Cost-sized prompt chunk; decode admissions are never
                        # cut.
                        request_token_budget = min(
                            request_token_budget,
                            self._ctx_cost_tokens(
                                ctx_left, num_computed_tokens, not num_scheduled_tokens
                            ),
                        )
                        if request_token_budget <= 0:
                            # The step's cost budget is spent.
                            break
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

                    # Multi-module MTP: avoid ending a prefill chunk within
                    # num_prefill_lookahead of the prefill end.
                    num_new_tokens = self._reserve_prefill_lookahead(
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
                    if (
                        same_step_load
                        and num_computed_tokens + num_new_tokens < request.num_tokens
                    ):
                        # The prompt does not finish in this step: load async.
                        same_step_load = False
                        if num_async_kv_loads >= max_async_kv_loads or (
                            not self._admits_inflight_kv_load()
                        ):
                            # Past an async KV load limit, as above.
                            if request_queue is not self.async_kv_waiting:
                                break
                            take_async_kv = False
                            continue
                        load_kv_async = True
                        self._set_kv_fetch_stage(request, KV_FETCH_WAITING_TO_START)
                        num_new_tokens = 0
                        pad_spec_decode = False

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
                full_sequence_must_fit = self.scheduler_reserve_full_isl
                # Admission invariant: a fresh admission (it holds no blocks
                # yet), async or not, must leave room for its own full sequence
                # beside every in-flight prefill's remainder.
                fresh_admission = (
                    self._admit_invariant and request.num_computed_tokens == 0
                )
                if load_kv_async or fresh_admission:
                    # An async load holds its blocks for the whole transfer with
                    # no forward progress and isn't preemptible here. Admit it
                    # only if it fits in (free - other in-flight reservations)
                    # plus its own spec decode step blocks, to avoid deadlock and
                    # predictable preemptions.
                    reserved_blocks = (
                        self._inflight_prefill_reserved_blocks(exclude=request)
                        + self._spec_decode_step_blocks
                    )
                    if fresh_admission:
                        full_sequence_must_fit = True

                # Replayed tokens are already counted in the adopted hit; a
                # chunk that ends inside the replayed range needs no new slots.
                num_tokens_past_hit = max(num_new_tokens - num_replay_tokens, 0)
                # A load written outside the GPU stream order (async, or
                # same-step) takes settled free blocks, so the connector need
                # not wait for the step still in flight (BlockFreeClock).
                loads_outside_stream = load_kv_async or same_step_load
                with (
                    self.block_free_clock.settled()
                    if loads_outside_stream and self.block_free_clock is not None
                    else contextlib.nullcontext()
                ):
                    new_blocks = self.kv_cache_manager.allocate_slots(
                        request,
                        num_tokens_past_hit,
                        num_new_computed_tokens=num_new_local_computed_tokens,
                        new_computed_blocks=new_computed_blocks,
                        num_lookahead_tokens=effective_lookahead_tokens,
                        num_external_computed_tokens=num_external_computed_tokens,
                        # A same-step load's blocks are cached once its step's
                        # output arrives (update_from_output).
                        delay_cache_blocks=loads_outside_stream,
                        skip_zeroing_group_ids=(
                            self.connector.get_loaded_kv_cache_group_ids(request)
                            if loads_outside_stream and self.connector is not None
                            else ()
                        ),
                        num_encoder_tokens=num_encoder_tokens,
                        full_sequence_must_fit=full_sequence_must_fit,
                        reserved_blocks=reserved_blocks,
                        has_scheduled_reqs=bool(self.running),
                        reserve_full_sequence=fresh_admission,
                    )

                if new_blocks is None:
                    # The request cannot be scheduled.

                    # NOTE: we need to untouch the request from the encode cache
                    # manager. Encoder-decoder models allocate only after scheduling.
                    if request.has_encoder_inputs and not self.is_encoder_decoder:
                        self.encoder_cache_manager.free(request)
                    stopped_on_kv = True
                    if self._kv_liveness and self._holds_kv_blocks(request):
                        # A KV-holding request short of blocks must not end the
                        # pass: the requests behind it may fit (they hold their
                        # reservations), and every remote load behind it must
                        # still be checked for completion.
                        if kv_blocked_head is None:
                            kv_blocked_head = request
                        skip_request(request_queue)
                        continue
                    break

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
                        if same_step_load:
                            self.connector.confirm_load_before_step(request)
                            self._same_step_loads.add(request_id)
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
                token_budget -= num_new_tokens
                if ctx_left is not None:
                    ctx_left -= self._ctx_cost(num_new_tokens, num_computed_tokens)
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

            liveness_released: list[Request] = []
            if kv_blocked_head is not None and not self.running:
                # Nothing runs and a KV-holding request cannot allocate: only
                # a release frees blocks (waiting requests are not preempted).
                liveness_released = self._release_loaded_for_liveness(
                    kv_blocked_head, step_skipped_kv_holding
                )

            # re-queue requests skipped in this pass ahead of older skipped items.
            if step_skipped_kv_holding:
                self.kv_holding_waiting.prepend_requests(step_skipped_kv_holding)
            for request in step_started_kv_loads:
                self.kv_holding_waiting.add_request(request)
            if step_skipped_waiting:
                self.waiting.prepend_requests(step_skipped_waiting)
            if liveness_released:
                # Oldest first at the head of the waiting queue.
                liveness_released.sort(key=lambda r: r.arrival_time, reverse=True)
                self.waiting.prepend_requests(liveness_released)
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

        if long_prompts_skipped:
            token_budget, input_budget, ctx_left, lp_drafts = (
                self._schedule_long_prompts_last(
                    [r for r in long_prompts if r.request_id in long_prompts_skipped],
                    scheduled_running_reqs,
                    num_scheduled_tokens,
                    req_to_new_blocks,
                    token_budget,
                    input_budget,
                    ctx_left,
                    draft_slots,
                    preempted_reqs,
                    scheduled_timestamp,
                )
            )
            drafts_needed = drafts_needed or lp_drafts

        if dp_exchange is not None:
            # After the long prompts last, with the cost budget they left.
            token_budget, input_budget, ctx_left, pulled_drafts = (
                self._dp_prefill_pull_up(
                    dp_exchange,
                    dp_pull_reqs,
                    scheduled_running_reqs,
                    num_scheduled_tokens,
                    req_to_new_blocks,
                    token_budget,
                    input_budget,
                    ctx_left,
                    draft_slots,
                )
            )
            drafts_needed = drafts_needed or pulled_drafts

        # Check if the scheduling constraints are satisfied.
        total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
        assert total_num_scheduled_tokens <= self.max_num_scheduled_tokens
        if self.admission_order is not None:
            self.admission_order.on_step(total_num_scheduled_tokens)
        if (
            self.no_progress_preempt_s is not None
            and self._pause_state != PauseState.PAUSED_ALL
        ):
            # A paused engine schedules nothing on purpose.
            if total_num_scheduled_tokens == 0:
                self._no_progress_preempt(scheduled_timestamp, preempted_reqs)
            else:
                self._no_progress_since = None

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
                req_to_new_blocks[req.request_id].get_block_ids(),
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

        # NOTE(Kuntai): this function is designed for multiple purposes:
        # 1. Plan the KV cache store
        # 2. Wrap up all the KV cache load / save ops into an opaque object
        # 3. Clear the internal states of the connector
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

        # After every engine-side consumer of the full new-request data.
        if self.trim_new_req_token_ids and new_reqs_data:
            self._trim_new_reqs_for_workers(new_reqs_data, scheduled_new_reqs)

        # Advance the fence only for non-empty steps (those that actually
        # write KV and have their output processed later in update_from_output).
        if self.defer_block_free and total_num_scheduled_tokens > 0:
            self.sched_step_seq += 1

        if hold is not None:
            hold.on_scheduled(scheduler_output, self.requests)
        with record_function_or_nullcontext("schedule: update_after_schedule"):
            self._update_after_schedule(scheduler_output)
        if self.block_free_clock is not None and total_num_scheduled_tokens > 0:
            # This step may now be in flight: later frees are recent.
            self.block_free_clock.step_built()
        if (
            self.skip_idle_steps
            and not total_num_scheduled_tokens
            and not self._has_decode_awaiting_cadence()
        ):
            self._idle_step = scheduler_output
        return scheduler_output

    def _trim_new_reqs_for_workers(
        self, new_reqs_data: list[NewRequestData], requests: list[Request]
    ) -> None:
        """Ship new requests' token ids to the workers from the first position
        they read on: the engine serializes, and every worker deserializes and
        stages, whatever the step's data holds, in the step's critical path."""
        num_before = self.num_new_reqs_trimmed + self.num_new_reqs_untrimmed
        for new_req, request in zip(new_reqs_data, requests, strict=True):
            if trim_new_request_data(new_req, request):
                self.num_new_reqs_trimmed += 1
            else:
                self.num_new_reqs_untrimmed += 1
        num_after = self.num_new_reqs_trimmed + self.num_new_reqs_untrimmed
        # Log at 1, 2, 4, ..., 1024 new requests, then every 1024.
        if _log_bucket(num_before) != _log_bucket(num_after):
            logger.info(
                "New requests sent to the workers: %d with only their uncomputed "
                "token ids, %d with all of them.",
                self.num_new_reqs_trimmed,
                self.num_new_reqs_untrimmed,
            )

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

    def _no_progress_preempt(
        self, timestamp: float, preempted_reqs: list[Request]
    ) -> None:
        """Preempt the newest partial prefill after `no_progress_preempt_s`
        of steps that scheduled zero tokens with the KV cache nearly full.

        Every running prompt chunk can resolve to zero tokens without an
        allocation failure (e.g. a chunk clamped to a block boundary that the
        pool cannot extend), so the allocation-failure preemption never fires
        and the engine would schedule nothing for good. The victim recomputes;
        its blocks return to the pool. At most one preemption per interval.
        """
        assert self.no_progress_preempt_s is not None
        stuck = [
            r
            for r in self.running
            if r.status == RequestStatus.RUNNING
            and 0 < r.num_computed_tokens < r.num_prompt_tokens
            and r.num_output_placeholders == 0
        ]
        usage = self.kv_cache_manager.usage
        if not stuck or usage < self.no_progress_preempt_kv_usage:
            self._no_progress_since = None
            return
        since = self._no_progress_since
        if since is None:
            self._no_progress_since = timestamp
            return
        if timestamp - since < self.no_progress_preempt_s:
            return
        victim = stuck[-1]
        num_computed = victim.num_computed_tokens
        self.running.remove(victim)
        self._preempt_request(
            victim, timestamp, drop_stale_output=self.requires_kv_delivery
        )
        preempted_reqs.append(victim)
        self.num_no_progress_preemptions += 1
        logger.warning(
            "No scheduling progress for %.1f s (%d partial prefills running, KV "
            "cache usage %.3f): preempted request %s (%d of %d prompt tokens "
            "computed; %d no-progress preemptions in total).",
            timestamp - since,
            len(stuck),
            usage,
            victim.request_id,
            num_computed,
            victim.num_prompt_tokens,
            self.num_no_progress_preemptions,
        )
        self._no_progress_since = timestamp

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
        self._same_step_preempted.clear()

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

                if self.encoder_cache_manager.check_and_update_cache(request, i):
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

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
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

        perf_stats: PerfStats | None = None
        if self.perf_metrics and self.perf_metrics.is_enabled():
            perf_stats = self.perf_metrics.get_step_perf_stats_per_gpu(scheduler_output)

        outputs: dict[int, list[EngineCoreOutput]] = defaultdict(list)
        # Per client: (output index, request index, num positions) of the
        # outputs with sample logprobs, gathered into one batch per client.
        logprob_rows: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
        # Updates dropped on arrival precede outputs of any later update.
        self._emit_dropped_streaming_updates(outputs)
        spec_decoding_stats: SpecDecodingStats | None = None

        failed_kv_load_req_ids: set[str] = set()
        if kv_connector_output and self.kv_checksum is not None:
            # Adds the loads that fail verification to failed_recving.
            self.kv_checksum.update_from_output(kv_connector_output)
        if kv_connector_output and kv_connector_output.failed_recving:
            failed_kv_load_req_ids.update(
                self._handle_failed_recving(kv_connector_output.failed_recving)
            )
        if kv_connector_output and kv_connector_output.invalid_block_ids:
            # These blocks contain externally computed tokens that failed to
            # load. Identify affected requests and adjust their computed token
            # count to trigger recomputation of the invalid blocks.
            failed_kv_load_req_ids.update(
                self._handle_invalid_blocks(
                    kv_connector_output.invalid_block_ids,
                    num_scheduled_tokens,
                )
            )
        if self._same_step_loads:
            self._settle_same_step_loads(num_scheduled_tokens, failed_kv_load_req_ids)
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
                client_outputs.append(
                    EngineCoreOutput(
                        request_id=req_id,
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
        if failed_kv_load_req_ids and not self.recompute_kv_load_failures:
            error_req_ids.update(failed_kv_load_req_ids)
            if self.aux_output_connector is not None:
                self.aux_output_connector.loads_failed(failed_kv_load_req_ids)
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

        # KV Connector: update state for finished KV Transfers.
        if kv_connector_output:
            self._update_from_kv_xfer_finished(kv_connector_output)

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

    def _connector_lookup_expired(self, request_id: str) -> bool:
        """Whether a pending KV connector lookup for `request_id` has waited
        longer than `connector_lookup_timeout_s`. Starts the wait clock on the
        first pending lookup; never expires when the bound is unset."""
        timeout_s = self.connector_lookup_timeout_s
        if timeout_s is None:
            return False
        now = time.monotonic()
        waited = now - self._connector_lookup_pending_since.setdefault(request_id, now)
        if waited < timeout_s:
            return False
        if request_id not in self._connector_lookup_timed_out:
            # Keep the mark: until the lookup resolves, later admission
            # attempts fall back at once and do not warn again.
            self._connector_lookup_timed_out.add(request_id)
            logger.warning(
                "KV connector lookup for request %s pending for %.1f s; "
                "computing it without the external hit.",
                request_id,
                waited,
            )
        return True

    def _loaded_kv_admission_reserve(self, token_budget: int) -> int:
        """Tokens that KV-holding waiting requests ready to admit need this
        step (their KV is loaded or held, so usually one token each), up to the
        free running slots and `loaded_kv_admission_reserve` of `token_budget`.

        The waiting loop drains these requests first, but only with the budget
        the running requests leave; running prompt chunks alone can take all of
        it, step after step, so the loaded requests would wait until their
        remote KV leases expire.
        """
        max_reserve = int(token_budget * self.loaded_kv_admission_reserve)
        if max_reserve <= 0 or not self.kv_holding_waiting:
            return 0
        free_slots = (
            self.max_num_active_reqs
            - len(self.running)
            - self.num_waiting_for_streaming_input
        )
        reserve = 0
        for request in self.kv_holding_waiting:
            if free_slots <= 0:
                break
            if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                if request.request_id not in self.finished_recving_kv_req_ids:
                    continue
            elif self._is_blocked_waiting_status(request.status):
                continue
            reserve += max(1, request.num_tokens - request.num_computed_tokens)
            free_slots -= 1
        return min(reserve, max_reserve)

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
        if self.admission_order is not None:
            return self._admission_pick(async_kv, self.waiting)
        return async_kv if async_head.arrival_time < head.arrival_time else self.waiting

    def _order_waiting_for_admission(self) -> None:
        """Sort the waiting queues by the admission order
        (SchedulerConfig.prefill_admission) before a scheduling pass."""
        order = self.admission_order
        assert order is not None
        order.begin_pass()
        order.sort(self.waiting, holds_kv_blocks=False)
        order.sort(self.async_kv_waiting, holds_kv_blocks=False)
        if order.ranks_kv_holding:
            order.sort(self.kv_holding_waiting, holds_kv_blocks=True)

    def _admission_pick(
        self, queue: RequestQueue, other: RequestQueue
    ) -> RequestQueue:
        """``queue`` or ``other``, whichever head ranks first in the admission
        order (``queue`` on ties or when ``other`` is empty)."""
        order = self.admission_order
        assert order is not None
        if not other:
            return queue
        if not queue:
            return other
        head, other_head = queue.peek_request(), other.peek_request()
        if order.goes_first(
            other_head,
            self._holds_kv_blocks(other_head),
            head,
            self._holds_kv_blocks(head),
        ):
            return other
        return queue

    def _num_blocked_waiting(self) -> int:
        """Waiting requests that no step can compute yet: a KV load that has
        not finished, or a KV connector lookup still in flight
        (SchedulerConfig.long_prefill_token_threshold_computable_only)."""
        n = 0
        finished = self.finished_recving_kv_req_ids
        for queue in (self.kv_holding_waiting, self.async_kv_waiting):
            for r in queue:
                if (
                    r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                    and r.request_id not in finished
                ):
                    n += 1
        connector = self.connector
        if connector is not None:
            for queue in (self.waiting, self.async_kv_waiting):
                for r in queue:
                    if (
                        r.status != RequestStatus.WAITING_FOR_REMOTE_KVS
                        and connector.lookup_in_flight(r)
                    ):
                        n += 1
        return n

    def _ctx_cost(self, num_tokens: int, ctx: int) -> float:
        """Cost in token units of ``num_tokens`` tokens after ``ctx`` computed
        ones (SchedulerConfig.prefill_context_cost_c0)."""
        return num_tokens * (1.0 + (ctx + 0.5 * num_tokens) / self.ctx_cost_c0)

    def _ctx_cost_tokens(self, cost_left: float, ctx: int, first: bool) -> int:
        """Most tokens after ``ctx`` computed ones whose cost fits
        ``cost_left``. For the step's first request at least one token, and
        with Mamba-aligned chunks at least the tokens up to the next Mamba
        block end (the alignment would cut a shorter chunk to 0), so every step
        makes progress."""
        a = 0.5 / self.ctx_cost_c0
        b = 1.0 + ctx / self.ctx_cost_c0
        n = int((sqrt(b * b + 4 * a * max(cost_left, 0.0)) - b) / (2 * a))
        if not first:
            return max(n, 0)
        n = max(n, 1)
        if self.need_mamba_block_aligned_split:
            bs = self.mamba_block_size
            n = max(n, bs - ctx % bs)
        return n

    def _step_ctx_cost_budget(self, token_budget: int) -> float | None:
        """This step's cost budget for cost-sized prompt chunks, or None when
        they are off. A step whose token budget is capped below
        max_num_scheduled_tokens gets the same fraction of the cost budget."""
        if not self.ctx_cost_c0:
            return None
        budget = self.ctx_cost_budget
        if 0 < token_budget < self.max_num_scheduled_tokens:
            budget *= token_budget / self.max_num_scheduled_tokens
        return budget

    def _long_prompts_last(self) -> list[Request]:
        """The running long prompts to schedule after the step's other work
        (SchedulerConfig.prefill_long_prompt_last_tokens): the
        prefill_long_prompt_last_max_reqs requests that became long prompts
        first, in that order (running order among ties)."""
        threshold = self.long_prompt_last_tokens
        candidates = [
            r
            for r in self.running
            if r.num_prompt_tokens - r.num_computed_tokens > threshold
            and not r.has_encoder_inputs
            and not r.is_finished()
        ]
        since = self._long_prompt_since
        live = {r.request_id for r in candidates}
        for request_id in [rid for rid in since if rid not in live]:
            del since[request_id]
        for r in candidates:
            since.setdefault(r.request_id, self.current_step)
        candidates.sort(key=lambda r: since[r.request_id])
        return candidates[: self.scheduler_config.prefill_long_prompt_last_max_reqs]

    def _schedule_long_prompts_last(
        self,
        long_prompts: list[Request],
        scheduled_running_reqs: list[Request],
        num_scheduled_tokens: dict[str, int],
        req_to_new_blocks: dict[str, KVCacheBlocks],
        token_budget: int,
        input_budget: int,
        ctx_left: float | None,
        draft_slots: int,
        preempted_reqs: list[Request],
        scheduled_timestamp: float,
    ) -> tuple[int, int, float | None, bool]:
        """Schedule the long prompts the running loop skipped, in order, with
        the budget the other running requests and the waiting queue left. Each
        takes one chunk of up to its prompt left within that budget, with the
        running loop's clamps (cost budget, max model length, Mamba alignment,
        prefill lookahead). No preemption: a chunk whose KV slots do not fit
        waits a step. Returns (token_budget, input_budget, ctx_left,
        drafts_needed)."""
        drafts_needed = False
        for request in long_prompts:
            if request.status != RequestStatus.RUNNING or (
                request.request_id in num_scheduled_tokens
            ):
                continue  # preempted later in the step
            room = min(token_budget, input_budget - draft_slots)
            if room <= 0:
                break
            ctx = request.num_computed_tokens
            num_new_tokens = min(request.num_prompt_tokens - ctx, room)
            if ctx_left is not None:
                num_new_tokens = min(
                    num_new_tokens,
                    self._ctx_cost_tokens(ctx_left, ctx, not num_scheduled_tokens),
                )
            num_new_tokens = min(
                num_new_tokens,
                self.max_model_len - ctx - self.num_sampled_tokens_per_step,
            )
            if self.need_mamba_block_aligned_split:
                num_new_tokens = self._mamba_block_aligned_split(
                    request, num_new_tokens
                )
            num_new_tokens = self._reserve_prefill_lookahead(
                request, ctx, num_new_tokens
            )
            if num_new_tokens <= 0:
                continue
            new_blocks = self.kv_cache_manager.allocate_slots(
                request,
                num_new_tokens,
                num_lookahead_tokens=self.num_lookahead_tokens,
            )
            if new_blocks is None and not num_scheduled_tokens:
                # Nothing else runs this step: without preemption a KV cache
                # full of long prompts would never progress. Preempt as the
                # running loop does for a step's first request.
                new_blocks = self._long_prompt_preempt_until_fits(
                    request, num_new_tokens, preempted_reqs, scheduled_timestamp
                )
            if new_blocks is None:
                continue
            request_id = request.request_id
            scheduled_running_reqs.append(request)
            req_to_new_blocks[request_id] = new_blocks
            num_scheduled_tokens[request_id] = num_new_tokens
            token_budget -= num_new_tokens
            input_budget -= num_new_tokens + draft_slots
            if ctx_left is not None:
                ctx_left -= self._ctx_cost(num_new_tokens, ctx)
            drafts_needed = drafts_needed or not self._drafts_unused(
                request, ctx, num_new_tokens
            )
        return token_budget, input_budget, ctx_left, drafts_needed

    def _long_prompt_preempt_until_fits(
        self,
        request: Request,
        num_new_tokens: int,
        preempted_reqs: list[Request],
        scheduled_timestamp: float,
    ) -> KVCacheBlocks | None:
        """Long prompts last, on a step that has scheduled nothing else:
        preempt the lowest-priority running requests (newest under FCFS) until
        ``request``'s chunk fits, as the running loop does. Returns its new
        blocks, or None (it preempted itself, or nothing can be freed now)."""
        while True:
            if (
                self.connector is not None
                and self.connector.has_pending_block_frees()
            ):
                return None
            if self.policy == SchedulingPolicy.PRIORITY:
                victim = max(self.running, key=lambda r: (r.priority, r.arrival_time))
            else:
                victim = self.running[-1]
            if not self._request_blocks_can_be_freed(victim):
                return None
            self.running.remove(victim)
            self._preempt_request(
                victim,
                scheduled_timestamp,
                drop_stale_output=self.requires_kv_delivery,
            )
            preempted_reqs.append(victim)
            if victim is request:
                return None
            new_blocks = self.kv_cache_manager.allocate_slots(
                request,
                num_new_tokens,
                num_lookahead_tokens=self.num_lookahead_tokens,
            )
            if new_blocks is not None:
                return new_blocks

    # -- DP prefill balancing (SchedulerConfig.dp_prefill_balance) ----------

    def set_dp_prefill_exchange(self, exchange: DPPrefillExchange | None) -> None:
        """DP prefill pull-up for the next schedule() only.

        Every DP rank of an EP group waits in each MoE layer for the rank with
        the most tokens, so a step costs the busiest rank's work. With
        `exchange` set, the next schedule() books its usual schedule, calls
        `exchange(report)` exactly once (it returns the largest token count
        over the DP ranks; the DP engine core all-reduces it), and lets the
        running prompt chunks that the long-prefill threshold cut take up to
        the difference, in scheduling order. The step's busiest rank is
        unchanged, no request gets fewer tokens than without it, and nothing
        is taken from the waiting queue: only where this rank's long prompts
        are chunked moves.
        """
        self._dp_prefill_exchange = exchange

    def set_dp_prefill_balance(self, balance: DPPrefillBalance) -> None:
        self.set_dp_step_token_cap(balance.step_token_cap)
        if self.time_cap:
            self.set_dp_time_cap(
                balance.step_token_cap,
                balance.demand_tokens,
                balance.demand_ctx_tokens,
            )

    def set_dp_step_token_cap(self, cap: int | None) -> None:
        """Token budget of the next steps (DP lockstep step cap), None for none.

        Every request's admission and each of its prompt chunks wait for whole
        lockstep steps, which cost the busiest DP rank's chunk. While the DP
        group's outstanding prompt work is small, steps capped near its mean
        per rank finish the same work in shorter steps; the DP engine core
        sets the cap from that work at each exchange (it reaches the
        configured budget once the group is saturated).
        """
        self._dp_step_token_cap = cap

    def set_dp_time_cap(
        self, cap_tokens: int | None, demand_tokens: int, demand_ctx_tokens: int
    ) -> None:
        """Time-unit step cap: the next steps' cost budget is the cost of the
        step token cap at the group's demand-weighted mean context."""
        self._time_cap_next = time_cap_cost_budget(
            cap_tokens,
            self.max_num_scheduled_tokens,
            demand_tokens,
            demand_ctx_tokens,
            self.ctx_cost_c0,
        )

    def dp_prefill_report(
        self, num_scheduled_tokens: dict[str, int]
    ) -> DPPrefillReport:
        num_tokens = sum(num_scheduled_tokens.values())
        demand = self.dp_prefill_demand(num_scheduled_tokens)
        if not self.time_cap:
            return DPPrefillReport(num_tokens, demand)
        return DPPrefillReport(
            num_tokens, demand, *self._time_cap_demand(num_scheduled_tokens)
        )

    def _dp_demand_requests(self) -> Iterable[Request]:
        """The requests whose prompt this rank can compute in coming steps:
        running ones, then waiting ones whose prefix hit is known and in place
        (resumed, or loaded by a KV connector). Requests whose prefix lookup
        or connector load is still in flight count once it completes: until
        then no step can run them."""
        yield from self.running
        finished = self.finished_recving_kv_req_ids
        for queue in (self.kv_holding_waiting, self.async_kv_waiting, self.waiting):
            for request in queue:
                if request.num_computed_tokens > 0 and (
                    request.status != RequestStatus.WAITING_FOR_REMOTE_KVS
                    or request.request_id in finished
                ):
                    yield request

    def dp_prefill_demand(self, num_scheduled_tokens: dict[str, int]) -> int:
        """Prompt tokens this rank can compute after this step's schedule
        (see _dp_demand_requests)."""
        demand = 0
        for request in self._dp_demand_requests():
            demand += max(
                request.num_prompt_tokens
                - request.num_computed_tokens
                - num_scheduled_tokens.get(request.request_id, 0),
                0,
            )
        return demand

    def _time_cap_demand(
        self, num_scheduled_tokens: dict[str, int]
    ) -> tuple[int, int]:
        """The time cap's part of the exchange: the outstanding prompt tokens
        after this step's schedule, in demand order and clamped at one step
        budget, and the same tokens weighted by their context length. The
        step's long prompts last are left out: they take the cost budget the
        other work leaves."""
        left = self.max_num_scheduled_tokens
        n_sum = nctx_sum = 0
        excluded = self._long_prompt_last_ids
        for request in self._dp_demand_requests():
            if left <= 0:
                break
            sched = num_scheduled_tokens.get(request.request_id, 0)
            rem = request.num_prompt_tokens - request.num_computed_tokens - sched
            if rem <= 0 or request.request_id in excluded:
                continue
            n = min(rem, left)
            n_sum += n
            nctx_sum += n * (request.num_computed_tokens + sched)
            left -= n
        return n_sum, nctx_sum

    def _dp_pull_kv_headroom(self) -> bool:
        """Whether the free KV blocks cover every allocation one step can make,
        so allocating the pull-up chunks after the waiting queue (instead of in
        running order) cannot change any allocation outcome."""
        max_reqs = self.max_num_running_reqs
        lookahead = self.num_lookahead_tokens
        needed = self.kv_cache_manager.watermark_blocks
        for manager in self.kv_cache_manager.coordinator.single_type_managers:
            # Token blocks of the whole step, plus per request: a partial
            # block, lookahead slots and Mamba state / checkpoint / spec blocks.
            group_needed = cdiv(self.max_num_scheduled_tokens, manager.block_size)
            group_needed += max_reqs * (4 + cdiv(lookahead, manager.block_size))
            if isinstance(pool := manager.block_pool, SlotBlockPool):
                # Slots share pool blocks: at most one partly used new block.
                group_needed = cdiv(group_needed, pool.slots_per_block) + 1
            needed += group_needed
        return self.kv_cache_manager.block_pool.get_num_free_blocks() >= needed

    def _dp_pull_chunk(
        self, request: Request, num_new_tokens: int, token_room: int
    ) -> int:
        """The running loop's clamps of a chunk, for a pull-up chunk (no
        encoder inputs, no spec tokens: see the running loop)."""
        num_new_tokens = min(num_new_tokens, token_room)
        num_new_tokens = min(
            num_new_tokens,
            self.max_model_len
            - request.num_computed_tokens
            - self.num_sampled_tokens_per_step,
        )
        if self.need_mamba_block_aligned_split:
            num_new_tokens = self._mamba_block_aligned_split(request, num_new_tokens)
        return self._reserve_prefill_lookahead(
            request, request.num_computed_tokens, num_new_tokens
        )

    def _dp_prefill_pull_up(
        self,
        exchange: DPPrefillExchange,
        pull_reqs: dict[str, tuple[Request, int]],
        scheduled_running_reqs: list[Request],
        num_scheduled_tokens: dict[str, int],
        req_to_new_blocks: dict[str, KVCacheBlocks],
        token_budget: int,
        input_budget: int,
        ctx_left: float | None,
        draft_slots: int,
    ) -> tuple[int, int, float | None, bool]:
        """Exchange this step's token count with the DP peers, then allocate
        the booked running prompt chunks, pulled up toward the busiest rank's
        count. With cost-sized chunks (``ctx_left``: the step's remaining cost
        budget) a chunk is pulled up only within that budget. Returns the
        updated (token_budget, input_budget, ctx_left, drafts_needed)."""
        report = self.dp_prefill_report(num_scheduled_tokens)
        extra = max(exchange(report) - report.num_tokens, 0)
        drafts_needed = False
        for request_id, (request, num_unclipped) in pull_reqs.items():
            if request_id not in num_scheduled_tokens:
                # Preempted later in the step (priority policy); its booking
                # was already returned.
                continue
            num_stock = num_scheduled_tokens[request_id]
            ctx = request.num_computed_tokens
            num_new_tokens = num_stock
            if extra > 0:
                want = num_stock + min(extra, num_unclipped - num_stock)
                if ctx_left is not None:
                    want = min(
                        want,
                        max(
                            num_stock,
                            self._ctx_cost_tokens(
                                ctx_left + self._ctx_cost(num_stock, ctx), ctx, False
                            ),
                        ),
                    )
                # The running loop's clamps decide the pulled chunk too; both
                # it and the booked chunk are chunks those rules can produce.
                pulled = self._dp_pull_chunk(
                    request, want, num_stock + min(token_budget, input_budget)
                )
                num_new_tokens = max(pulled, num_stock)
            new_blocks = self.kv_cache_manager.allocate_slots(
                request,
                num_new_tokens,
                num_lookahead_tokens=self.num_lookahead_tokens,
            )
            if new_blocks is None and num_new_tokens > num_stock:
                num_new_tokens = num_stock
                new_blocks = self.kv_cache_manager.allocate_slots(
                    request,
                    num_new_tokens,
                    num_lookahead_tokens=self.num_lookahead_tokens,
                )
            if new_blocks is None:
                # Unreachable with _dp_pull_kv_headroom; like any failed
                # allocation without preemption, the request waits a step.
                logger.warning(
                    "DP prefill pull-up: no KV blocks for %s; it waits a step.",
                    request_id,
                )
                scheduled_running_reqs.remove(request)
                del num_scheduled_tokens[request_id]
                del req_to_new_blocks[request_id]
                token_budget += num_stock
                input_budget += num_stock + draft_slots
                if ctx_left is not None:
                    ctx_left += self._ctx_cost(num_stock, ctx)
                continue
            req_to_new_blocks[request_id] = new_blocks
            num_scheduled_tokens[request_id] = num_new_tokens
            pulled_tokens = num_new_tokens - num_stock
            token_budget -= pulled_tokens
            input_budget -= pulled_tokens
            extra -= pulled_tokens
            if ctx_left is not None and pulled_tokens:
                ctx_left -= self._ctx_cost(num_new_tokens, ctx) - self._ctx_cost(
                    num_stock, ctx
                )
            drafts_needed = drafts_needed or not self._drafts_unused(
                request, ctx, num_new_tokens
            )
        return token_budget, input_budget, ctx_left, drafts_needed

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
            if pending is None:
                continue
            encoding = scheduled_encoder_inputs.get(req_id, ())
            if not pending and not encoding:
                continue
            for input_id in encoding:
                feature = request.mm_features[input_id]
                data = feature.data
                if (
                    input_id not in pending
                    and data is not None
                    and "address" not in data
                    and feature.shm_encoder_input_source is None
                ):
                    # A running request may rewind without being reinstalled.
                    updates.setdefault(req_id, {})[input_id] = data
                    pending.add(input_id)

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
            self.kv_cache_manager.prepare_conversation_turn(request)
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
        if request.request_id in self._same_step_loads:
            self._same_step_loads.discard(request.request_id)
            self._mark_same_step_landed(request.request_id)

        if self.aux_output_connector is not None:
            self.aux_output_connector.request_finished(request)
        self._inflight_prefills.discard(request)
        self._unreserve_parked(request)
        self.kv_cache_manager.finish_conversation_turn(request)
        self._set_kv_fetch_stage(request, None)
        self._connector_lookup_pending_since.pop(request.request_id, None)
        self._connector_lookup_timed_out.discard(request.request_id)
        if self.admission_order is not None:
            self.admission_order.forget(request.request_id)
        self._long_prompt_since.pop(request.request_id, None)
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
            # With deferred frees, its last step has been processed: no GPU
            # user is left.
            with self._fenced_free(self.defer_block_free):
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
        if not self.defer_block_free:
            self.kv_cache_manager.block_pool.free_blocks(blocks)
            return
        if fence_seq <= self.processed_step_seq:
            with self._fenced_free():
                self.kv_cache_manager.block_pool.free_blocks(blocks)
            return
        self.deferred_frees.append((fence_seq, blocks[::-1]))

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
            # Free in reverse order so that the tail blocks are evicted first.
            with self._fenced_free():
                self.kv_cache_manager.block_pool.free_blocks(reversed(blocks))

    def _fenced_free(self, fenced: bool = True) -> contextlib.AbstractContextManager:
        """Frees inside return blocks whose last GPU user has completed
        (BlockFreeClock); a no-op without a clock."""
        if fenced and self.block_free_clock is not None:
            return self.block_free_clock.fenced()
        return contextlib.nullcontext()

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

        reset_ok = self.connector.reset_cache()
        # A connector reset may drop kept lookups (even when the reset itself
        # fails): restart the bounded lookup wait of every waiting request
        # from its next, fresh lookup.
        self._connector_lookup_pending_since.clear()
        self._connector_lookup_timed_out.clear()
        if reset_ok is False:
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
        )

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
        full_num_tokens = min(request.num_tokens, self.max_model_len)
        num_tokens = full_num_tokens
        if self.num_spec_tokens:
            num_tokens += 1 + self.num_spec_tokens + self.num_lookahead_tokens
        return self.kv_cache_manager.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=num_tokens,
            new_computed_blocks=self.kv_cache_manager.empty_kv_cache_blocks.blocks,
            num_encoder_tokens=0,
            total_computed_tokens=request.num_computed_tokens,
            num_local_computed_tokens=request.num_computed_tokens,
            num_tokens_main_model=full_num_tokens,
            apply_admission_cap=True,
            prefill_end=max(request.num_prompt_tokens, request.num_tokens - 1),
            num_prompt_tokens=request.num_prompt_tokens,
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

    def _inflight_prefill_reserved_blocks(self, exclude: Request | None = None) -> int:
        """Num blocks in-flight prefills other than `exclude` still need to
        finish (their reservation). A request being admitted must not reserve
        blocks against itself."""
        reserved = self._parked_reserved_blocks + sum(
            self._request_remaining_blocks(req)
            for req in self._inflight_prefills
            if req is not exclude
        )
        if exclude is not None:
            reserved -= self._parked_reservations.get(exclude, 0)
        return reserved

    def _release_loaded_for_liveness(
        self, head: Request, skipped_kv_holding: deque[Request]
    ) -> list[Request]:
        """Liveness backstop (`kv_holding_liveness`). Nothing runs and `head`
        (KV-holding) cannot allocate: give the newest loaded waiting requests'
        blocks back until `head`'s whole remainder fits. Their loaded KV was
        cached when the load finished, so a later admission re-hits it (bitwise
        the same KV). Requests still loading are never released (a late
        transfer may write their blocks). Returns the released requests, removed
        from both queues.
        """
        pool = self.kv_cache_manager.block_pool
        # The modelled need can undercount (hybrid / slot groups): the head's
        # failed allocation is the ground truth, so at least one request is
        # released per stalled step even when the count says it should fit.
        need = self._request_remaining_blocks(head) + self._spec_decode_step_blocks
        free = pool.get_num_free_blocks()
        candidates = [
            r
            for r in itertools.chain(skipped_kv_holding, self.kv_holding_waiting)
            if r is not head
            and r.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
            and r.num_computed_tokens > 0
            and r.num_in_flight_tokens == 0
            and r.request_id not in self._same_step_preempted
        ]
        candidates.sort(key=lambda r: r.arrival_time, reverse=True)
        skipped_ids = {id(r) for r in skipped_kv_holding}
        released: list[Request] = []
        free_before = free
        for r in candidates:
            if released and free >= need:
                break
            if id(r) not in skipped_ids:
                # Leave the queue before its counts change.
                self.kv_holding_waiting.remove_request(r)
            self._release_loaded_request(r)
            released.append(r)
            free = pool.get_num_free_blocks()
        if not released:
            return released
        ids = {id(r) for r in released}
        kept = [r for r in skipped_kv_holding if id(r) not in ids]
        skipped_kv_holding.clear()
        skipped_kv_holding.extend(kept)
        self.num_liveness_released_reqs += len(released)
        self.num_liveness_released_blocks += free - free_before
        logger.warning(
            "Released %d loaded waiting requests (%d blocks) so %s can run "
            "(need %d, free %d -> %d, running 0).",
            len(released),
            free - free_before,
            head.request_id,
            need,
            free_before,
            free,
        )
        return released

    def _release_loaded_request(self, request: Request) -> None:
        """Free a loaded (not running) waiting request's blocks; it re-enters
        as a fresh request (like a preemption, which only running requests get).
        """
        if self.aux_output_connector is not None:
            self.aux_output_connector.request_finished(request)
        self._free_request_blocks(request)
        self.encoder_cache_manager.free(request)
        self._pending_encoder_input_ids.pop(request.request_id, None)
        self._inflight_prefills.discard(request)
        self._unreserve_parked(request)
        self.deferred_waiting.discard(request)
        self._set_kv_fetch_stage(request, None)
        request.num_computed_tokens = 0
        request.replay_start = 0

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

    def _load_restores_replay_window(self, request: Request) -> bool:
        """Whether the KV connector's load for `request` restores every DSV41
        SWA bounded-replay group, as a P/D transfer of the request's own blocks
        does; a prefix-cache store holds no window."""
        assert self.connector is not None
        return bool(self.prefix_replay_group_ids) and set(
            self.prefix_replay_group_ids
        ).issubset(self.connector.get_loaded_kv_cache_group_ids(request))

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
            and self._load_restores_replay_window(request),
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
            # Refresh the reservation to what the request still needs. A failed
            # load that freed its blocks still needs its full sequence, so later
            # async loads must not be admitted into those blocks; its own retry
            # is not held back by it (_inflight_prefill_reserved_blocks(exclude=)).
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
            if req_id in self._same_step_landed:
                # A same-step load: its request already computed over it.
                self._same_step_landed.discard(req_id)
                continue
            if req_id in self._same_step_loads:
                # Reported before its step's output: nothing else to expect.
                self._same_step_reported.add(req_id)
                continue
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
        num_scheduled_tokens: dict[str, int],
        evict_blocks: bool = True,
    ) -> tuple[set[str], int, set[int]]:
        """Identify and update requests affected by invalid KV cache blocks.

        This method scans the given requests, detects those with invalid blocks
        and adjusts their `num_computed_tokens` to the longest valid prefix.
        For observability, it also accumulates the total number of tokens that
        will need to be recomputed across all affected requests.

        Args:
            requests: The set of requests to scan for invalid blocks.
            invalid_block_ids: IDs of invalid blocks.
            num_scheduled_tokens: req_id -> number of scheduled tokens.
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
        # If a block is invalid and shared by multiple requests in the batch,
        # these requests must be rescheduled, but only the first will recompute
        # it. This set tracks blocks already marked for recomputation.
        marked_invalid_block_ids: set[int] = set()
        for request in requests:
            is_affected = False
            marked_invalid_block = False
            req_id = request.request_id
            # One block-id list per KV cache group; single-group layouts are
            # enforced by _handle_invalid_blocks.
            (req_block_ids,) = self.kv_cache_manager.get_block_ids(req_id)
            # We iterate only over blocks that may contain externally computed
            # tokens
            req_num_computed_tokens = (
                request.num_computed_tokens - num_scheduled_tokens.get(req_id, 0)
            )

            req_num_computed_blocks = (
                req_num_computed_tokens + self.block_size - 1
            ) // self.block_size
            for idx, block_id in zip(range(req_num_computed_blocks), req_block_ids):
                if block_id not in invalid_block_ids:
                    continue

                is_affected = True

                if block_id in marked_invalid_block_ids:
                    # This invalid block is shared with a previous request
                    # and was already marked for recomputation.
                    # This means this request can still consider this block
                    # as computed when rescheduled.
                    # Currently this only applies to sync loading; Async
                    # loading does not yet support block sharing
                    continue

                marked_invalid_block_ids.add(block_id)

                if marked_invalid_block:
                    # This request has already marked an invalid block for
                    # recomputation and updated its num_computed_tokens.
                    continue

                marked_invalid_block = True
                # Truncate the computed tokens at the first failed block
                request.num_computed_tokens = idx * self.block_size
                num_affected_tokens = (
                    req_num_computed_tokens - request.num_computed_tokens
                )
                total_affected_tokens += num_affected_tokens

                # collect invalid block and all downstream dependent blocks
                if evict_blocks:
                    blocks_to_evict.update(req_block_ids[idx:])

            if is_affected:
                if not marked_invalid_block:
                    # All invalid blocks of this request are shared with
                    # previous requests and will be recomputed by them.
                    # Revert to considering only cached tokens as computed.
                    # Currently this only applies to sync loading; Async
                    # loading does not yet support block sharing
                    total_affected_tokens += (
                        request.num_computed_tokens - req_num_computed_tokens
                    )
                    request.num_computed_tokens = req_num_computed_tokens

                affected_req_ids.add(request.request_id)
                self._refresh_queued_workload(request)

        return affected_req_ids, total_affected_tokens, blocks_to_evict

    def _handle_failed_recving(self, failed_req_ids: set[str]) -> set[str]:
        """Fail closed for layouts whose block IDs are not globally unique."""
        affected_req_ids: set[str] = set()
        # A request computed in its admission step over a same-step load that
        # failed: drop that step's output; with recompute, preempt it. Its
        # workers already hold it at the end of its prompt (num_computed_tokens,
        # recurrent state and token ids past the hit), so it cannot continue
        # from its local hit as a running request: like a failed async load,
        # it is admitted again, as a new request.
        same_step_failed: set[str] = set()
        for req_id in failed_req_ids & self._same_step_loads:
            self._same_step_loads.discard(req_id)
            request = self.requests.get(req_id)
            if request is None or request.status != RequestStatus.RUNNING:
                continue
            same_step_failed.add(req_id)
            self._mark_same_step_landed(req_id)
            if self.recompute_kv_load_failures:
                logger.warning(
                    "Same-step KV load of request %s failed: preempting it to "
                    "recompute",
                    req_id,
                )
                self.running.remove(request)
                self._preempt_request(request, time.monotonic(), drop_stale_output=True)
                self._same_step_preempted.add(req_id)
        for req_id in failed_req_ids - same_step_failed:
            request = self.requests.get(req_id)
            if (
                request is not None
                and request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            ):
                affected_req_ids.add(req_id)
                if self.recompute_kv_load_failures:
                    request.num_computed_tokens = 0
                    self._refresh_queued_workload(request)
                    self.failed_recving_kv_req_ids.add(req_id)
        if self.recompute_kv_load_failures:
            return same_step_failed
        return affected_req_ids | same_step_failed

    def _mark_same_step_landed(self, req_id: str) -> None:
        """A same-step load's step output arrived or its request ended: skip
        its one finished_recving entry, unless a worker already reported it."""
        if req_id in self._same_step_reported:
            self._same_step_reported.discard(req_id)
        else:
            self._same_step_landed.add(req_id)

    def _settle_same_step_loads(
        self, num_scheduled_tokens: dict[str, int], failed_req_ids: set[str]
    ) -> None:
        """This step's same-step loads that did not fail have landed: cache the
        blocks they were allocated uncached (delay_cache_blocks), as the
        request's next allocation would. A prefill-only request finishes in
        this step and never allocates again."""
        for req_id in [r for r in self._same_step_loads if r in num_scheduled_tokens]:
            self._same_step_loads.discard(req_id)
            self._mark_same_step_landed(req_id)
            request = self.requests.get(req_id)
            if (
                req_id not in failed_req_ids
                and request is not None
                and request.status == RequestStatus.RUNNING
            ):
                self.kv_cache_manager.cache_blocks(
                    request, min(request.num_computed_tokens, request.num_tokens)
                )

    def _handle_invalid_blocks(
        self, invalid_block_ids: set[int], num_scheduled_tokens: dict[str, int]
    ) -> set[str]:
        """Handle requests affected by invalid KV cache blocks.

        Returns:
            Set of affected request IDs to skip in update_from_output main loop.

        """
        if len(self.kv_cache_config.kv_cache_groups) > 1:
            # Block IDs are only unique within a group, so a flat set of
            # invalid block IDs cannot be mapped back to requests.
            raise RuntimeError(
                "A KV connector reported block-level load failures "
                "(invalid_block_ids) which is not supported for models "
                "with multiple KV cache groups. "
                "Connectors must report failed requests via "
                "KVConnectorTransferResults.failed_recving instead."
            )

        should_fail = not self.recompute_kv_load_failures

        # handle async KV loads (not cached yet, evict_blocks=False)
        async_load_reqs = (
            req
            for req in self.kv_holding_waiting
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        )
        async_failed_req_ids, num_failed_tokens, _ = (
            self._update_requests_with_invalid_blocks(
                async_load_reqs,
                invalid_block_ids,
                num_scheduled_tokens,
                evict_blocks=False,
            )
        )

        total_failed_requests = len(async_failed_req_ids)
        total_failed_tokens = num_failed_tokens

        # handle sync loads (may be cached, collect blocks for eviction)
        sync_failed_req_ids, num_failed_tokens, sync_blocks_to_evict = (
            self._update_requests_with_invalid_blocks(
                self.running, invalid_block_ids, num_scheduled_tokens, evict_blocks=True
            )
        )

        total_failed_requests += len(sync_failed_req_ids)
        total_failed_tokens += num_failed_tokens

        if not total_failed_requests:
            return set()

        # evict invalid blocks and downstream dependent blocks from cache
        # only when not using recompute policy (where blocks will be recomputed
        # and reused by other requests sharing them)
        if sync_blocks_to_evict and not self.recompute_kv_load_failures:
            self.kv_cache_manager.evict_blocks(sync_blocks_to_evict)

        if should_fail:
            all_failed_req_ids = async_failed_req_ids | sync_failed_req_ids
            logger.error(
                "Failing %d request(s) due to KV load failure "
                "(failure_policy=fail, %d tokens affected). Request IDs: %s",
                total_failed_requests,
                total_failed_tokens,
                all_failed_req_ids,
            )
            return all_failed_req_ids

        logger.warning(
            "Recovered from KV load failure: "
            "%d request(s) rescheduled (%d tokens affected).",
            total_failed_requests,
            total_failed_tokens,
        )

        # Mark async requests with KV load failures for retry once loading completes
        self.failed_recving_kv_req_ids |= async_failed_req_ids
        # Return sync affected IDs to skip in update_from_output
        return sync_failed_req_ids
