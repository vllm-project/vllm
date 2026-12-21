# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import itertools
import math
import os
import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterable
from dataclasses import replace
from importlib.metadata import entry_points
from typing import Any

from vllm import envs
from vllm.compilation.cuda_graph import CUDAGraphStat
from vllm.config import KVEventsConfig, VllmConfig
from vllm.distributed.aux_output_connector.connector import AuxOutputSchedulerConnector
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorBase,
    ECConnectorMetadata,
    ECConnectorRole,
)
from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory
from vllm.distributed.ec_transfer.ec_connector.metrics import ECConnectorStats
from vllm.distributed.kv_events import EventPublisherFactory, KVEventBatch
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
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
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BLOCK_FREE_CLOCK, SlotBlockPool
from vllm.v1.core.encoder_cache_manager import (
    EncoderCacheManager,
    EncoderDecoderCacheManager,
)
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import KVCacheBlock, export_block_hashes
from vllm.v1.core.sched.interface import PauseState, SchedulerInterface
from vllm.v1.core.sched.output import (
    CachedRequestData,
    GrammarOutput,
    KVConnectorBlockState,
    NewRequestData,
    ScheduledEncoderInputStats,
    SchedulerOutput,
    trim_new_request_data,
)
from vllm.v1.core.sched.request_queue import (
    FCFSRequestQueue,
    RequestQueue,
    SchedulingPolicy,
    create_request_queue,
)
from vllm.v1.core.sched.utils import check_stop, remove_all
from vllm.v1.engine import EngineCoreEventType, EngineCoreOutput, EngineCoreOutputs
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    MambaSpec,
    get_mamba_extra_tail_checkpoint_position,
    get_mamba_prefill_checkpoint_position,
    get_mamba_prefill_snapshot_col,
    is_mamba_prefill_checkpoint_valid,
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

from vllm.v1.sample.logits_processor import LOGITSPROCS_GROUP
from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup
from vllm.v1.spec_decode.metrics import SpecDecodingStats
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.structured_output.utils import strip_speculative_padding
from vllm.v1.utils import record_function_or_nullcontext

logger = init_logger(__name__)

# K31_LPT_COMPUTABLE=1 (opt-in): the adaptive long-prefill cap counts only the
# requests a step can run.
_K31_LPT_COMPUTABLE = os.environ.get("K31_LPT_COMPUTABLE") == "1"
# K31_PREFILL_SPF=1 (opt-in): strict shortest-prefill-first over waiting and
# kv_holding_waiting, with a starvation guard in scheduled tokens.
_K31_PREFILL_SPF = os.environ.get("K31_PREFILL_SPF") == "1"
_K31_PREFILL_SPF_GUARD_TOKENS = int(
    os.environ.get("K31_PREFILL_SPF_GUARD_TOKENS", "3300000")
)

# A waiting request whose KV connector lookup stays pending this long is
# admitted without the external hit (recomputed), so a stalled lookup can never
# hold it forever.
KV_CONNECTOR_LOOKUP_TIMEOUT_S = float(
    os.getenv("VLLM_KV_CONNECTOR_LOOKUP_TIMEOUT_S", "10")
)
# Load-ahead (waiting loop): at most this many fresh waiting requests hold an
# async KV load started while the step's token budget was used up.
LOAD_AHEAD_MAX_REQS = 8
# WAITING_FOR_REMOTE_KVS for this long logs a warning (the load cannot be
# abandoned: a late transfer may still write the request's blocks).
KV_CONNECTOR_LOAD_WARN_S = 60.0
# K31 prefill KV wedge fix (both on by default; "0" restores the old paths for
# A/B reads on one binary).
# VLLM_K31_ADMIT_INVARIANT: every fresh prefill admission (async load or not)
# keeps free - alloc >= the remaining blocks of every in-flight prefill,
# its own remainder included, so admitted prefills can always finish.
_K31_ADMIT_INVARIANT = os.environ.get("VLLM_K31_ADMIT_INVARIANT", "1") != "0"
# VLLM_K31_KV_LIVENESS: a KV-holding waiting request that cannot allocate is
# skipped instead of ending the pass (every remote load behind it is still
# checked for completion), and when nothing runs the newest loaded waiting
# requests give their blocks back to the prefix cache until the head fits.
_K31_KV_LIVENESS = os.environ.get("VLLM_K31_KV_LIVENESS", "1") != "0"


def new_req_token_trim_supported(vllm_config: VllmConfig) -> bool:
    """Whether new requests may ship only the token ids v2 workers read.

    False when an engine-wide worker-side reader of a request's earlier token
    ids may be active: M-RoPE position setup, n-gram drafting, watermarking and
    custom logits processors (configured or installed as plugins). The
    per-request readers are checked by `trim_new_request_data`.
    """
    if not envs.VLLM_TRIM_NEW_REQUEST_TOKEN_IDS:
        return False
    model_config = vllm_config.model_config
    speculative_config = vllm_config.speculative_config
    return not (
        model_config.uses_mrope
        or getattr(vllm_config, "watermark_config", None) is not None
        or (
            speculative_config is not None
            and speculative_config.method in ("ngram", "ngram_gpu")
        )
        or bool(model_config.logits_processors)
        or len(entry_points(group=LOGITSPROCS_GROUP)) > 0
    )


def _log_bucket(n: int) -> int:
    return n.bit_length() if n < 1024 else 10 + n // 1024


def _stop_mamba_chunk_at_block_end(
    request: Request, start: int, num_new_tokens: int, block_size: int
) -> int:
    """Only a chunk that finishes the prefill exports its checkpoint into the
    column of the mid-block state it resumes from. A chunk starting mid-block
    that a stop or cap ends short of the prefill must stop at the block's end:
    otherwise that column's full-block hash names the wrong state."""
    prefill_end = max(request.num_prompt_tokens, request.num_tokens - 1)
    if start % block_size and start + num_new_tokens < prefill_end:
        num_new_tokens = min(num_new_tokens, block_size - start % block_size)
    return num_new_tokens


class Scheduler(SchedulerInterface):
    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        structured_output_manager: StructuredOutputManager,
        block_size: int,
        hash_block_size: int | None = None,
        mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
        include_finished_set: bool = False,
        log_stats: bool = False,
    ) -> None:
        self.vllm_config = vllm_config
        self.scheduler_config = vllm_config.scheduler_config
        self.cache_config = vllm_config.cache_config
        self.lora_config = vllm_config.lora_config
        self.model_uses_mrope = vllm_config.model_config.uses_mrope
        self.kv_cache_config = kv_cache_config
        self.kv_events_config = vllm_config.kv_events_config
        self.parallel_config = vllm_config.parallel_config
        self.log_stats = log_stats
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
        # Track requests scheduled in prior step (MRV1-only).
        self.prev_step_scheduled_req_ids: set[str] = set()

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
        # Cost-sized prefill chunks (SchedulerConfig.prefill_context_cost_c0).
        self.ctx_cost_c0 = self.scheduler_config.prefill_context_cost_c0
        self.ctx_cost_budget = (
            self._ctx_cost(
                self.max_num_scheduled_tokens,
                self.scheduler_config.prefill_context_cost_ref_len,
            )
            if self.ctx_cost_c0
            else 0.0
        )
        # Time-unit DP step cap (SchedulerConfig.prefill_time_cap).
        self.time_cap = bool(
            getattr(self.scheduler_config, "prefill_time_cap", False)
            and self.ctx_cost_c0
        )
        self._time_cap_c0 = self.ctx_cost_c0
        # This rank's A/B arm (only DP rank 0's rides in the exchange).
        self._time_cap_on = self.time_cap
        # Set at each DP exchange for the NEXT steps (the same on every rank):
        # rank 0's arm and the cost budget T*; promoted at schedule() start.
        self._time_cap_next: tuple[bool, float | None] = (False, None)
        # This step's (promoted) arm and cost budget.
        self._time_cap_step = False
        self._step_cost_cap: float | None = None
        # This step's per-rank used cost from its exchange (PFCP plan).
        self._dp_cost_used: list[float] | None = None
        self.adaptive_long_prefill_threshold = (
            self.scheduler_config.long_prefill_token_threshold_adaptive
        )
        # request id -> time its KV connector lookup was first found pending.
        self._connector_lookup_pending_since: dict[str, float] = {}
        self._connector_lookup_timed_out: set[str] = set()
        # request id -> time it entered WAITING_FOR_REMOTE_KVS (warn once).
        self._remote_kv_wait_since: dict[str, float] = {}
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
            if self.log_stats:
                self.connector_prefix_cache_stats = PrefixCacheStats()
            kv_load_failure_policy = kv_transfer_config.kv_load_failure_policy
            self.recompute_kv_load_failures = kv_load_failure_policy == "recompute"

            # With overlapping batches (async scheduling or PP), a step may
            # still be writing a freed request's KV blocks. A consumer KV
            # Connector can reallocate and fill those blocks via a load that
            # isn't ordered against that write, so defer freeing them.
            multiple_inflight_batches = self.vllm_config.max_concurrent_batches > 1
            if multiple_inflight_batches and kv_transfer_config.is_kv_consumer:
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
        self.ec_connector = None
        if self.vllm_config.ec_transfer_config is not None:
            self.ec_connector = ECConnectorFactory.create_connector(
                config=self.vllm_config, role=ECConnectorRole.SCHEDULER
            )

        num_gpu_blocks = self.cache_config.num_gpu_blocks
        assert num_gpu_blocks is not None and num_gpu_blocks > 0

        self.block_size = block_size
        self.dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        self.pcp_world_size = vllm_config.parallel_config.prefill_context_parallel_size

        # req_id -> Request
        self.requests: dict[str, Request] = {}
        # Scheduling policy
        try:
            self.policy = SchedulingPolicy(self.scheduler_config.policy)
        except ValueError as e:
            raise ValueError(
                f"Unknown scheduling policy: {self.scheduler_config.policy}"
            ) from e
        # Priority queues for requests.
        self.waiting = create_request_queue(self.policy)
        # Waiting requests that hold KV blocks are always drained before
        # self.waiting: a block-holder must never sit behind a request whose
        # failed allocation would stop the scheduling scan.
        self.kv_holding_waiting = create_request_queue(self.policy)
        # Waiting requests that are deferred, i.e. were skipped by the scheduling
        # scan or enqueued in a blocked status.
        self.deferred_waiting: set[Request] = set()
        self.running: list[Request] = []
        # DP prefill pull-up: set by the DP engine core before each step (see
        # set_dp_prefill_exchange) and consumed by that step's schedule().
        self._dp_prefill_exchange: Callable[[int, int], int] | None = None
        # DP lockstep step cap: the token budget of this rank's next steps, set
        # by the DP engine core from the DP group's outstanding prefill work at
        # each exchange (see set_dp_step_token_cap). None = no cap.
        self._dp_step_token_cap: int | None = None

        # The request IDs that are finished in between the previous and the
        # current steps. This is used to notify the workers about the finished
        # requests so that they can free the cached states for those requests.
        # This is flushed at the end of each scheduling step.
        self.finished_req_ids: set[str] = set()

        # IDs of requests preempted since the last call to schedule().
        self.reset_preempted_req_ids: set[str] = set()

        # Counter for requests waiting for streaming input. Used to calculate
        # number of unfinished requests
        self.num_waiting_for_streaming_input: int = 0

        # KV Connector: requests in process of async KV loading or recving
        self.finished_recving_kv_req_ids: set[str] = set()
        self.failed_recving_kv_req_ids: set[str] = set()
        # Requests computing in their admission step over a connector load that
        # lands before the forward (load_lands_before_step), until that step's
        # output.
        self._same_step_loads: set[str] = set()
        # Same-step loads whose step output arrived or whose request finished:
        # the workers also list them in finished_recving, which skips them.
        self._same_step_landed: set[str] = set()
        # Requests preempted by a failed same-step load since the last
        # schedule(): admitted again only after their workers drop them.
        self._same_step_preempted: set[str] = set()

        # Grammar compilation failures to finish as per-request errors in
        # update_from_output.
        self.grammar_compile_error_reqs: dict[str, RequestError] = {}
        self.encoder_cache_mismatch_reqs: set[str] = set()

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
        speculative_config = vllm_config.speculative_config
        self.use_eagle = False
        self.use_eagle_block_drop = False
        self.num_spec_tokens = vllm_config.num_speculative_tokens
        self.num_lookahead_tokens = vllm_config.num_lookahead_tokens
        # DSV41 SWA bounded replay: groups that declare a replay window are rebuilt
        # after a prefix hit by recomputing its trailing tokens. One window
        # for all such groups, so the rewind matches every group's allocation.
        self.prefix_replay_group_ids = tuple(
            group_id
            for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
            if group.kv_cache_spec.prefix_replay_tokens > 0
        )
        replay_windows = {
            kv_cache_config.kv_cache_groups[group_id].kv_cache_spec.prefix_replay_tokens
            for group_id in self.prefix_replay_group_ids
        }
        assert len(replay_windows) <= 1, (
            f"Prefix replay windows should agree: {sorted(replay_windows)}"
        )
        self.prefix_replay_tokens = replay_windows.pop() if replay_windows else 0
        self.num_prefill_lookahead = vllm_config.num_prefill_lookahead_tokens
        # The V2 model runner skips drafting in steps where no scheduled request
        # can use the drafts. Only drafters with their own forward pass reserve
        # lookahead slots.
        self.can_skip_drafts = (
            self.num_lookahead_tokens > 0 and vllm_config.use_v2_model_runner
        )
        self.dynamic_sd_lookup: list[int] | None = None
        if speculative_config is not None:
            if speculative_config.num_speculative_tokens_per_batch_size:
                self.dynamic_sd_lookup = build_dynamic_sd_schedule_lookup(
                    speculative_config.num_speculative_tokens_per_batch_size,
                    vllm_max_batch_size=self.scheduler_config.max_num_seqs,
                    vllm_num_speculative_tokens=self.num_spec_tokens,
                )
            self.use_eagle = speculative_config.use_eagle()
            self.use_eagle_block_drop = speculative_config.use_eagle_block_drop()
            if (
                speculative_config.needs_eagle_block_drop()
                and speculative_config.disable_eagle_block_drop
            ):
                logger.warning(
                    "EAGLE trailing prefix-cache block dropping is disabled. "
                    "This is experimental and may affect speculative-token "
                    "acceptance rates."
                )

        self.num_hash_lookahead_tokens = vllm_config.num_hash_lookahead_tokens
        if self.num_hash_lookahead_tokens:
            # Lookahead hashes prove the boundary token, so EAGLE needs no drop.
            self.use_eagle_block_drop = False

        # Create the KV cache manager.
        if hash_block_size is None:
            hash_block_size = block_size
        self.hash_block_size = hash_block_size
        # The block hash function, to hand prompt hashes to a KV consumer.
        self.block_hash_fn: Callable[[Any], bytes] | None = (
            get_hash_fn_by_name(self.cache_config.prefix_caching_hash_algo)
            if vllm_config.kv_transfer_config is not None
            else None
        )
        self.kv_cache_manager = KVCacheManager(
            kv_cache_config=kv_cache_config,
            max_model_len=self.max_model_len,
            max_in_flight_tokens=vllm_config.max_in_flight_tokens,
            enable_caching=self.cache_config.enable_prefix_caching,
            use_eagle=self.use_eagle_block_drop,
            num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
            num_prefill_lookahead=self.num_prefill_lookahead,
            log_stats=self.log_stats,
            enable_kv_cache_events=self.enable_kv_cache_events,
            dcp_world_size=self.dcp_world_size,
            pcp_world_size=1,
            scheduler_block_size=self.block_size,
            hash_block_size=hash_block_size,
            metrics_collector=self.kv_metrics_collector,
            watermark=self.scheduler_config.watermark,
            enable_mamba_shared_prefix_checkpoint=(
                self.cache_config.enable_mamba_shared_prefix_checkpoint
            ),
            mamba_low_priority_snapshot_prompt_len=(
                self.cache_config.mamba_low_priority_snapshot_prompt_len
            ),
            mamba_conversation_max_turns=(
                self.cache_config.mamba_conversation_max_turns
            ),
            prefix_cache_policy=self.cache_config.prefix_cache_policy,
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
            if not isinstance(manager.kv_cache_spec, MambaSpec)
        )
        # Load-ahead keeps one full step chunk of token blocks free beyond the
        # in-flight reservations (Mamba managers reserve their state blocks).
        self._load_ahead_reserve_blocks = sum(
            cdiv(self.max_num_scheduled_tokens, manager.block_size)
            for manager in self.kv_cache_manager.coordinator.single_type_managers
            if not isinstance(manager.kv_cache_spec, MambaSpec)
        )
        # DSA-DP prefix-hit owner choice (dsa_dp.PREFIX_OWNER, per-card
        # regions): queued DSA prompt cost per owner card, kept incrementally.
        self._dsa_load: list[int] | None = None
        # DSA-DP: running prompts whose chunk was charged at the step's start.
        self._dsa_prepaid: set[str] = set()
        self._dsa_step_has_prompt = False
        if self.kv_cache_manager.dsa_regions is not None:
            from vllm.models.kimi_k3.nvidia.ops import dsa_dp

            if dsa_dp.PREFIX_OWNER and self._dsa_dp_tp():
                self._dsa_load = [0] * self._dsa_dp_tp()
                self._dsa_live = [0] * self._dsa_dp_tp()
                self._dsa_admits = [0] * self._dsa_dp_tp()
        # Bind after construction so connectors can access the cache manager.
        if self.connector is not None:
            self.connector.bind_kv_cache_manager(self.kv_cache_manager)

        self.use_pp = self.parallel_config.pipeline_parallel_size > 1
        self.use_v2_model_runner = vllm_config.use_v2_model_runner
        self._pending_encoder_input_ids: dict[str, set[int]] = {}
        # v2 model runner: a new request ships its token ids to the workers
        # only from the first position they read (`trim_new_request_data`).
        self.trim_new_req_token_ids = new_req_token_trim_supported(vllm_config)
        self.num_new_reqs_trimmed = 0
        self.num_new_reqs_untrimmed = 0
        # Scheduler iteration counter. Drives the V2+PP+async decode-throttle
        # cadence (`next_decode_eligible_step`).
        self.current_step = 0
        # DP prefill balancing: Flag to track whether the last cadence-aligned
        # prefill batch fully drained the waiting queue. Prefill throttling
        # is disabled in this case.
        self.prefill_capacity_bound = False
        # The DP engine core drives this cadence from a counter shared across
        # ranks; an engine without one never throttles, so apply the interval
        # locally, timed from the last prefill-carrying step. Three regimes:
        #   1. no DP -- local cadence applies;
        #   2. dense DP rank -- `reconfigure_for_independent_dp_rank` already
        #      set data_parallel_size=1, so each rank gets its own cadence.
        #      Intended, but a behaviour change: this used to be a no-op;
        #   3. MoE DP rank (size > 1) -- the engine core drives it, no-op here.
        self.local_prefill_interval = (
            self.scheduler_config.prefill_schedule_interval
            if self.parallel_config.data_parallel_size == 1
            else 1
        )
        if self.local_prefill_interval > 1:
            # Neither the hold nor its release is otherwise visible in logs or
            # stats, which makes a misapplied cadence hard to diagnose.
            logger.info_once(
                "Prefill cadence: applying prefill_schedule_interval=%d "
                "locally (this engine is not DP-coordinated); prefill is held "
                "until %d executed steps have passed since the last "
                "prefill-carrying step.",
                self.local_prefill_interval,
                self.local_prefill_interval,
            )
        # A full interval back, so the first step is never gated.
        self.last_prefill_step = -self.local_prefill_interval
        # Steps that actually scheduled tokens. `current_step` counts every
        # schedule() call including empty ones, so it would expire the hold
        # early; it keeps its own meaning (next_decode_eligible_step).
        self.num_executed_steps = 0
        self.scheduler_reserve_full_isl = (
            self.scheduler_config.scheduler_reserve_full_isl
        )
        self._admit_invariant = _K31_ADMIT_INVARIANT
        self._kv_liveness = _K31_KV_LIVENESS
        # Liveness releases so far (requests, blocks freed), for logs/tests.
        self.num_liveness_released_reqs = 0
        self.num_liveness_released_blocks = 0
        # In-server A/B of the KV wedge fix: VLLM_K31_WEDGEFIX_AB_FILE holds "1"
        # (both fixes on) or "0" (both off = the old paths); polled at most once
        # a second; each switch logs the flags and the release counters.
        self._wf_ab_file = os.environ.get("VLLM_K31_WEDGEFIX_AB_FILE") or None
        self._wf_ab_next = 0.0
        self._wf_ab_mtime = -1.0
        logger.info(
            "K31 KV wedge fix: admit_invariant=%d kv_liveness=%d",
            int(self._admit_invariant),
            int(self._kv_liveness),
        )

        self.has_mamba_layers = kv_cache_config.has_mamba_layers
        self.needs_kv_cache_zeroing = kv_cache_config.needs_kv_cache_zeroing
        self.need_mamba_block_aligned_split = (
            self.has_mamba_layers and self.cache_config.mamba_cache_mode == "align"
        )
        # The Mamba checkpoint unit: the Mamba groups' block, which the Mamba
        # manager and the worker use. cache_config.block_size is the smallest
        # prefix-cacheable group's block (EngineCore), which a smaller group
        # (e.g. a slot-packed draft window) drags below the Mamba block.
        mamba_block_sizes = {
            group.kv_cache_spec.block_size
            for group in kv_cache_config.kv_cache_groups
            if isinstance(group.kv_cache_spec, MambaSpec)
        }
        assert len(mamba_block_sizes) <= 1, (
            f"Mamba groups with different block sizes: {sorted(mamba_block_sizes)}"
        )
        self.mamba_block_size = (
            mamba_block_sizes.pop()
            if mamba_block_sizes
            else self.cache_config.block_size
        )
        # TODO: Support models with multiple Mamba specs that require different
        # prefill checkpoint alignments instead of selecting the first one.
        self.mamba_prefill_checkpoint_alignment = next(
            (
                group.kv_cache_spec.prefill_checkpoint_alignment
                for group in kv_cache_config.kv_cache_groups
                if isinstance(group.kv_cache_spec, MambaSpec)
            ),
            None,
        )
        self.mamba_has_prefill_checkpoint_blocks = self.has_mamba_layers and all(
            not isinstance(group.kv_cache_spec, MambaSpec)
            or group.kv_cache_spec.num_prefill_checkpoint_blocks > 0
            for group in kv_cache_config.kv_cache_groups
        )
        # CacheConfig.mamba_internal_snapshot: a prefill's last chunk may also
        # export its prompt checkpoint when it crosses at most one mamba block
        # boundary, into a fresh block below its initial state. Every mamba
        # group's backend must declare the snapshot column.
        self.mamba_internal_snapshot = (
            self.cache_config.mamba_internal_snapshot
            and self.has_mamba_layers
            and self.cache_config.mamba_cache_mode == "align"
            and self.mamba_has_prefill_checkpoint_blocks
            and all(
                not isinstance(group.kv_cache_spec, MambaSpec)
                or group.kv_cache_spec.prefill_snapshot
                for group in kv_cache_config.kv_cache_groups
            )
        )
        if (
            self.cache_config.mamba_internal_snapshot
            and not self.mamba_internal_snapshot
        ):
            logger.warning_once(
                "mamba_internal_snapshot is ignored: it needs Mamba prefix caching "
                "in align mode, the V2 model runner and a backend that declares the "
                "prefill snapshot (FlashKDA)."
            )
        # Fine-grained hits reuse the prompt's hash-aligned Mamba checkpoint.
        # Split there only if the backend cannot save it within the final chunk.
        self.mamba_partial_cache_hit = (
            self.need_mamba_block_aligned_split
            and self.hash_block_size < self.block_size
            and self.kv_cache_manager.coordinator.enable_partial_hash_hits
        )
        # Opt-in: also stop at the junction, where an eagle sibling resumes. The
        # manager decides whether it can check-point there (per-group eagle bit,
        # no MTP re-prefill tail); splitting for a stop it would refuse costs a
        # forward pass and displaces the block-boundary stop.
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
            and self.cache_config.enable_prefix_caching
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
        if self.log_stats and vllm_config.observability_config.enable_mfu_metrics:
            self.perf_metrics = ModelMetrics(vllm_config)

        self.aux_output_connector = (
            AuxOutputSchedulerConnector(self.kv_cache_manager, self.connector)
            if vllm_config.aux_output_config.enabled
            else None
        )
        self.return_sampling_mask = vllm_config.model_config.return_sampling_mask

        self._pause_state: PauseState = PauseState.UNPAUSED

        # In-flight requests still prefilling (prefill chunks + in-progress
        # async KV loads). Their remaining-block reservation gates async loads.
        self._inflight_prefills: set[Request] = set()
        # Load-ahead: fresh waiting requests whose async KV load was started
        # while the step's token budget was used up (see the waiting loop).
        self._load_ahead: set[Request] = set()
        # SchedulerConfig.prefill_hrrn: request id -> external hit last seen
        # (kept when its lookup result is dropped before admission).
        self._hrrn_hits: dict[str, int] = {}
        # K31_PREFILL_SPF: scheduled tokens so far, and that count when each
        # request was first ranked.
        self._k31_spf_proc = 0
        self._k31_spf_mark: dict[str, int] = {}
        # SchedulerConfig.prefill_small_first_tokens: request id -> steps in
        # which small-first scheduling cut its prompt chunk.
        self.small_first_tokens = self.scheduler_config.prefill_small_first_tokens
        self._small_first_cut_steps: dict[str, int] = {}
        # SchedulerConfig.prefill_cp_threshold: prefill context parallelism
        # across the DP ranks (v1/core/sched/pfcp.py); None = off.
        self.pfcp = None
        if (
            self.scheduler_config.prefill_cp_threshold
            and self.parallel_config.data_parallel_size > 1
        ):
            from vllm.v1.core.sched.pf_cp_plan import CpGate
            from vllm.v1.core.sched.pfcp import PfcpState

            self.pfcp = PfcpState(
                gate=CpGate(
                    base=self.scheduler_config.prefill_cp_gate_base,
                    fixed=self.scheduler_config.prefill_cp_gate_fixed,
                    ctx_ppm=self.scheduler_config.prefill_cp_gate_ctx_ppm,
                ),
                threshold=self.scheduler_config.prefill_cp_threshold,
                min_slice=self.scheduler_config.prefill_cp_min_slice,
                max_slices=self.scheduler_config.prefill_cp_max_slices,
                slots=self.scheduler_config.prefill_cp_slots,
                dp_rank=self.parallel_config.data_parallel_rank,
                dp_size=self.parallel_config.data_parallel_size,
                total_align=(
                    self.mamba_block_size
                    if self.need_mamba_block_aligned_split
                    else 1
                ),
            )
            # SchedulerConfig.prefill_cp_mode: this rank's initial gate mode (the
            # K31_PFCP_AB_FILE A/B toggle can still switch it at run time).
            from vllm.v1.core.sched.pf_cp_plan import config_mode

            self.pfcp.mode = config_mode(self.scheduler_config.prefill_cp_mode)[0]
        # This step's PFCP output (set by _dp_prefill_pull_up) and the helper
        # pseudo requests to add to the step's new requests.
        self._pfcp_out = None
        self._pfcp_new: list[Request] = []
        # In-server A/B of the prefill policy: the file named by
        # K31_PF_AB_FILE holds "A" (small-first and cost-sized chunks off) or "B"
        # (as configured); polled at most once a second. Per rank: the DP exchange
        # is unchanged, so ranks switching a step apart stay in lockstep.
        self._pf_ab_file = os.environ.get("K31_PF_AB_FILE") or None
        self._pf_ab_cfg = (self.small_first_tokens, self.ctx_cost_c0)
        self._pf_ab_arm = "B"
        self._pf_ab_next = 0.0
        self._pf_ab_mtime = -1.0
        # In-server A/B of PFCP: K31_PFCP_AB_FILE holds
        # "A" (this rank pools nothing: stock chunks; it still hosts helper
        # slices of other ranks' plans), "P" (pool ordering only: pooled prompts
        # run owner-only after the rank's short prompts, CP never engages), "B"
        # (CP as configured, gated) or "C" (CP with the gate off). Per rank,
        # polled at most once a second. Ranks switching a step apart stay
        # consistent: pooling is carried by the exchange, and the gate mode of
        # a step is DP rank 0's (pf_cp_plan.decode_mode).
        self._pfcp_ab_file = os.environ.get("K31_PFCP_AB_FILE") or None
        self._pfcp_ab_arm = "B"
        if self.pfcp is not None:
            from vllm.v1.core.sched.pf_cp_plan import config_mode

            self._pfcp_ab_arm = config_mode(self.scheduler_config.prefill_cp_mode)[1]
        self._pfcp_ab_next = 0.0
        self._pfcp_ab_mtime = -1.0

        # Requests with an async KV load, by stage (KV_FETCH_STAGES).
        # None when not tracked (stats disabled or no KV connector).
        self._kv_fetch_log: Callable[[Request, str | None], None] | None = None
        self._kv_fetch_stages: dict[Request, str] | None = (
            {} if self.log_stats and self.connector is not None else None
        )
        self._kv_fetch_counts: dict[str, int] = dict.fromkeys(KV_FETCH_STAGES, 0)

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
            # Async scheduling: a step that samples is still in flight, and it
            # adds one more.
            min_num_output_tokens += 1
        # Reaching max_tokens finishes the request, so no step verifies the drafts.
        return min_num_output_tokens >= request.max_tokens

    def _mamba_block_aligned_split(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        """Clip a prefill chunk so it ends where Mamba state must be cached.

        In "align" cache mode reusable SSM states are materialized at block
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
        # The last block-aligned position whose state can be cached. With
        # Eagle, FullAttn prunes the last matching block, so back off one
        # block to avoid a Mamba cache miss.
        ckpt_block_size = (
            self.hash_block_size if self.mamba_partial_cache_hit else self.block_size
        )
        last_cache_position = get_mamba_prefill_checkpoint_position(
            request.num_tokens,
            block_size,
            self.use_eagle_block_drop,
            num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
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
                        self.use_eagle_block_drop,
                        extra_tail_tokens,
                        self.cache_config.mamba_extra_tail_checkpoint_min_span,
                    )
                )
            if start < request.mamba_extra_checkpoint < end:
                # Never run past the extra checkpoint. The chunk is then not the
                # prompt's last, so the rules below treat it as an intermediate
                # chunk (block-aligned end, no internal tail checkpoint).
                end = request.mamba_extra_checkpoint
        checkpoint_position = get_mamba_prefill_checkpoint_position(
            prefill_end,
            ckpt_block_size,
            drop_eagle_block=self.use_eagle_block_drop,
            num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
        )
        use_internal_checkpoint = (
            self.mamba_has_prefill_checkpoint_blocks
            and end >= prefill_end
            and is_mamba_prefill_checkpoint_valid(
                query_start=start,
                query_end=end,
                checkpoint_position=checkpoint_position,
                hash_block_size=self.hash_block_size,
                mamba_block_size=block_size,
                checkpoint_alignment=self.mamba_prefill_checkpoint_alignment,
            )
        )
        if (
            not use_internal_checkpoint
            and getattr(self, "mamba_internal_snapshot", False)
            and end >= prefill_end
        ):
            # The chunk crosses at most one block boundary (a small turn, or the
            # last chunk of a chunked one), so the checkpoint goes to the
            # snapshot column below the initial state. A running request's
            # worker gets that column as a block-table write.
            snapshot_col = get_mamba_prefill_snapshot_col(
                query_start=start,
                query_end=end,
                checkpoint_position=checkpoint_position,
                hash_block_size=self.hash_block_size,
                mamba_block_size=block_size,
                checkpoint_alignment=self.mamba_prefill_checkpoint_alignment,
            )
            # The KV cache manager must be able to place the block, or the chunk
            # would run past the checkpoint without caching it (async
            # scheduling: the column can still hold the in-flight chunk's
            # initial state). Then stop at the checkpoint as before.
            kv_cache_manager = getattr(self, "kv_cache_manager", None)
            use_internal_checkpoint = snapshot_col >= 0 and (
                kv_cache_manager is None
                or kv_cache_manager.mamba_snapshot_col_available(request, snapshot_col)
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
            # getattr: the split is also called on bare scheduler stand-ins
            # (unit tests), like the other optional attributes it reads.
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
                # checkpoint internally (`is_mamba_prefill_checkpoint_valid` and
                # the snapshot need a hash-aligned query start).
                grid_end = end // self.hash_block_size * self.hash_block_size
                if grid_end > start:
                    end = grid_end

        next_block_boundary = (start // block_size + 1) * block_size
        tail_boundary = (
            get_mamba_prefill_checkpoint_position(
                request.num_prompt_tokens,
                self.hash_block_size,
                self.use_eagle_block_drop,
                num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
            )
            if self.mamba_partial_cache_hit and not use_internal_checkpoint
            else 0
        )
        junction = request.shared_prefix_boundary
        # Block-floored: a sub-block junction's state is not separately cacheable.
        block_floored = start + (junction - start) // block_size * block_size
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
        return _stop_mamba_chunk_at_block_end(
            request, start, max(end - start, 0), block_size
        )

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

    def _pf_ab_poll(self) -> None:
        now = time.monotonic()
        if now < self._pf_ab_next:
            return
        self._pf_ab_next = now + 1.0
        try:
            mtime = os.stat(self._pf_ab_file).st_mtime
            if mtime == self._pf_ab_mtime:
                return
            with open(self._pf_ab_file) as f:
                arm = f.read().strip()[:1].upper()
        except OSError:
            return
        self._pf_ab_mtime = mtime
        if arm not in ("A", "B") or arm == self._pf_ab_arm:
            return
        self._pf_ab_arm = arm
        sf, c0 = self._pf_ab_cfg
        self.small_first_tokens = sf if arm == "B" else 0
        self.ctx_cost_c0 = c0 if arm == "B" else 0
        logger.info(
            "PFAB arm %s at %.3f (small_first_tokens=%d, prefill_context_cost_c0=%d)",
            arm,
            time.time(),
            self.small_first_tokens,
            self.ctx_cost_c0,
        )

    def _wf_ab_poll(self) -> None:
        now = time.monotonic()
        if now < self._wf_ab_next:
            return
        self._wf_ab_next = now + 1.0
        try:
            mtime = os.stat(self._wf_ab_file).st_mtime
            if mtime == self._wf_ab_mtime:
                return
            with open(self._wf_ab_file) as f:
                arm = f.read().strip()[:1]
        except OSError:
            return
        self._wf_ab_mtime = mtime
        if arm not in ("0", "1"):
            return
        on = arm == "1"
        self._admit_invariant = self._kv_liveness = on
        logger.info(
            "K31 KV wedge fix A/B: admit_invariant=%d kv_liveness=%d at %.3f "
            "released_reqs %d released_blocks %d",
            int(on),
            int(on),
            time.time(),
            self.num_liveness_released_reqs,
            self.num_liveness_released_blocks,
        )

    def _pfcp_ab_poll(self) -> None:
        now = time.monotonic()
        if now < self._pfcp_ab_next or (self.pfcp is None and not self.time_cap):
            return
        self._pfcp_ab_next = now + 1.0
        try:
            mtime = os.stat(self._pfcp_ab_file).st_mtime
            if mtime == self._pfcp_ab_mtime:
                return
            with open(self._pfcp_ab_file) as f:
                text = f.read().strip().upper()
        except OSError:
            return
        self._pfcp_ab_mtime = mtime
        arm = text[:1]
        # Prefill rank-balance A/B: "T<c0>" / "U<c0>" (e.g. T400000) also sets the
        # time cap's context cost c0 at run time (T* and the cost-sized chunks;
        # every rank reads the same file, so ranks agree within one poll).
        c0 = int(text[1:]) if text[1:].isdigit() and int(text[1:]) > 0 else None
        if arm not in ("A", "P", "B", "C", "T", "U"):
            return
        if arm in ("T", "U") and not self.time_cap:
            return
        if c0 is not None and arm in ("T", "U") and c0 != self._time_cap_c0:
            self._time_cap_c0 = self.ctx_cost_c0 = c0
            logger.info("PFCPAB time cap c0 %d at %.3f", c0, time.time())
        if arm == self._pfcp_ab_arm:
            return
        if self.pfcp is None:
            # Time cap without PFCP (pool off): T/U = time cap on, any other
            # arm = the token step cap. The step's arm is DP rank 0's.
            self._pfcp_ab_arm = arm
            self._time_cap_on = arm in ("T", "U")
            logger.info("PFCPAB arm %s at %.3f (time cap %s)", arm, time.time(),
                        self._time_cap_on)
            return
        from vllm.v1.core.sched import pf_cp_plan as PP

        self._pfcp_ab_arm = arm
        self.pfcp.enabled = arm != "A"
        self.pfcp.mode = {
            "P": PP.MODE_NEVER,
            "T": PP.MODE_NEVER,
            "C": PP.MODE_UNGATED,
        }.get(arm, PP.MODE_GATED)
        # Rank-balance arms: T = pool + time cap, U = gated CP + time cap.
        self._time_cap_on = arm in ("T", "U")
        logger.info(
            "PFCPAB arm %s at %.3f (rank %d, stats %s)",
            arm,
            time.time(),
            self.pfcp.rank,
            self.pfcp.stats,
        )

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        self.current_step += 1
        if self._pf_ab_file is not None:
            self._pf_ab_poll()
        if self._pfcp_ab_file is not None:
            self._pfcp_ab_poll()
        if self._wf_ab_file is not None:
            self._wf_ab_poll()
        # Frees from here until this call returns are "recent" for connector
        # loads issued during the next call (BlockFreeClock).
        BLOCK_FREE_CLOCK.tick()
        if self.connector is not None and (
            deferred := self.connector.take_deferred_recving()
        ):
            # Loads the connector reported finished late (e.g. NIXL DCP pair
            # mode, once their block exchange is queued).
            self._update_from_kv_xfer_finished(
                KVConnectorOutput(finished_recving=deferred)
            )
        if self.connector is not None and (
            early := self.connector.take_early_finished_sending()
        ):
            # Sends every remote reader has finished reading, reported off the
            # step loop (NIXL early release): free them before this step
            # admits anything. The connector drops them from later
            # finished_sending reports, so each request is freed once.
            for req_id in early:
                req = self.requests.get(req_id)
                if req is not None and req.is_finished():
                    self._free_blocks(req)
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
        scheduled_resumed_reqs: list[Request] = []
        scheduled_running_reqs: list[Request] = []
        preempted_reqs: list[Request] = []

        req_to_new_blocks: dict[str, KVCacheBlocks] = {}
        num_scheduled_tokens: dict[str, int] = {}
        token_budget = self.max_num_scheduled_tokens
        if self._dp_step_token_cap is not None:
            token_budget = min(token_budget, self._dp_step_token_cap)
        # DSA-DP: each owner card of the TP group gets an equal share of the step's
        # tokens, so the cards' DSA work (owned rows only) stays balanced.
        owner_left = self._dsa_owner_budgets(token_budget)
        # Cost-sized prefill chunks; DSA-DP sizes them per owner card instead.
        ctx_left = (
            self.ctx_cost_budget if self.ctx_cost_c0 and owner_left is None else None
        )
        if ctx_left is not None and token_budget < self.max_num_scheduled_tokens:
            # DP lockstep step cap: a capped step spends the same fraction of
            # the cost budget as of the token budget.
            ctx_left *= token_budget / self.max_num_scheduled_tokens
        if self.time_cap and owner_left is None:
            # Time-unit step cap: this step's arm and cost budget are the ones
            # the last DP exchange set (identical on every rank); the token
            # cap arm runs without cost-sized chunks.
            self._time_cap_step, self._step_cost_cap = self._time_cap_next
            self._dp_cost_used = None
            ctx_left = None
            if self._time_cap_step and self._step_cost_cap is not None:
                ctx_left = self._step_cost_cap
        spec = self.vllm_config.speculative_config
        draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
        input_budget = self.scheduler_config.max_num_batched_tokens
        if self._pause_state == PauseState.PAUSED_ALL:
            # Do not schedule any requests when paused.
            token_budget = 0

        # Encoder-related.
        scheduled_encoder_inputs: dict[str, list[int]] = {}
        encoder_compute_budget = self.max_num_encoder_input_tokens
        # Spec decode-related.
        scheduled_spec_decode_tokens: dict[str, list[int]] = {}
        # Whether a request scheduled this step can use the drafts proposed after
        # it. Stays set if that request is preempted later in the step.
        drafts_needed = not self.can_skip_drafts
        # Whether the running batch contains any prefill requests.
        prefill_scheduled = False
        # Whether a waiting request was admitted with prompt left to compute.
        # Separate from `prefill_scheduled`, which covers only the running loop.
        prefill_admitted = False
        # Whether any scheduled request has a synchronous connector KV load.
        has_sync_kv_loads = False

        # For logging.
        scheduled_timestamp = time.monotonic()

        self.kv_cache_manager.new_step_starts()

        # DP prefill balancing: on a throttled (non-cadence-aligned) step, defer
        # all prefill compute unless saturated.
        defer_prefills = (
            throttle_prefills and not self.prefill_capacity_bound
        ) and any(not r.is_prefill_chunk for r in self.running)

        # `long_prefill_token_threshold` exists to stop a long prefill from
        # starving other requests of the token budget. When it is the only
        # request there is nobody to starve, so let it use the whole budget.
        num_running, num_waiting = self.get_request_counts()
        num_eligible_reqs = num_running + num_waiting
        if _K31_LPT_COMPUTABLE and num_eligible_reqs > 1:
            # Requests still waiting on their KV lookup or load cannot run in
            # this step: they starve nobody, so they do not shrink the cap.
            num_eligible_reqs -= self._k31_num_blocked_waiting()
        long_prefill_token_threshold = (
            self.scheduler_config.long_prefill_token_threshold
            if num_eligible_reqs > 1
            else 0
        )
        if long_prefill_token_threshold > 0 and self.adaptive_long_prefill_threshold:
            # Floor the cap at a fair share of the input budget so it never
            # cuts a request below max_num_batched_tokens / num requests.
            long_prefill_token_threshold = max(
                long_prefill_token_threshold, input_budget // num_eligible_reqs
            )
        if owner_left is not None and long_prefill_token_threshold > 0:
            # DSA-DP: small pieces, so the per-owner cost caps can be met closely.
            from vllm.models.kimi_k3.nvidia.ops import dsa_dp

            long_prefill_token_threshold = dsa_dp.CHUNK

        # Local prefill cadence: hold prefill until the interval since the last
        # prefill-carrying step has elapsed, so decode runs in longer
        # uninterrupted stretches. Mirrors the DP gate above, including its
        # capacity escape: once a release step cannot drain the waiting queue,
        # throttling stops (#44558, test_throttle_capacity_bound_guard_admits).
        # Without that escape a backed-up engine holds both admissions and
        # in-flight chunks for interval-1 of every interval steps, capping
        # prefill at roughly one budget per interval and growing the waiting
        # queue without bound.
        if (
            not defer_prefills
            and self.local_prefill_interval > 1
            and not self.prefill_capacity_bound
            # This call becomes executed step num_executed_steps + 1 if it
            # schedules anything, and last_prefill_step is stamped on the same
            # convention below.
            and (self.num_executed_steps + 1) - self.last_prefill_step
            < self.local_prefill_interval
            and any(not r.is_prefill_chunk for r in self.running)
        ):
            defer_prefills = True

        # DP prefill pull-up: the running prefill chunks cut by the long-prefill
        # threshold get their KV slots after the waiting queue, once the token
        # counts of every DP rank's step are known (see _dp_prefill_pull_up).
        dp_exchange = self._dp_prefill_exchange
        self._dp_prefill_exchange = None
        dp_pull_reqs: dict[str, tuple[Request, int]] = {}
        defer_dp_pull = (
            dp_exchange is not None
            and long_prefill_token_threshold > 0
            and self._dp_pull_kv_headroom()
        )

        # Budget the running prompt chunks leave for KV-holding waiting
        # requests that are ready to admit (e.g. finished P->D loads).
        loaded_kv_reserve = self._loaded_kv_admission_reserve(token_budget)

        # Small-first: running long prompts skipped by the running loop, with
        # (token budget when skipped, cost budget when skipped); they are
        # scheduled after the waiting queue (_small_first_fill).
        small_first_later: list[tuple[Request, int, float | None]] = []
        small_first = bool(self.small_first_tokens) and owner_left is None
        small_first_due = self._small_first_due_running() if small_first else None

        # PFCP: pooled long prompts are skipped by the running loop; their
        # chunks are planned across the DP ranks after the exchange.
        pfcp_pool: set[str] = set()
        self._pfcp_out = None
        self._pfcp_new = []
        if (
            self.pfcp is not None
            and dp_exchange is not None
            and owner_left is None
        ):
            pfcp_pool = self.pfcp.begin_step(self.running)

        # First, schedule the RUNNING requests.
        req_index = 0
        while req_index < len(self.running) and token_budget > 0:
            request = self.running[req_index]
            if input_budget <= draft_slots:
                break

            if (
                request.num_output_placeholders > 0
                # This is (num_computed_tokens + 1) - (num_output_placeholders - 1).
                # Since output placeholders are also included in the computed tokens
                # count, we subtract (num_output_placeholders - 1) to remove any draft
                # tokens, so that we can be sure no further steps are needed even if
                # they are all rejected.
                and request.num_computed_tokens + 2 - request.num_output_placeholders
                >= request.num_prompt_tokens + request.max_tokens
            ):
                # Async scheduling: Avoid scheduling an extra step when we are sure that
                # the previous step has reached request.max_tokens. We don't schedule
                # partial draft tokens since this prevents uniform decode optimizations.
                req_index += 1
                continue

            if self.current_step < request.next_decode_eligible_step:
                # V2+PP+async: enforce `pp_size` steps between same-req decodes
                # to match worker-side sampled-tokens broadcast slot ring cadence.
                req_index += 1
                continue

            if defer_prefills and request.is_prefill_chunk:
                # DP prefill balancing: defer this in-progress prefill chunk to a
                # cadence-aligned step; decodes still run to fill this step.
                req_index += 1
                continue

            if pfcp_pool and request.request_id in pfcp_pool:
                # PFCP: planned after the DP exchange (_pfcp_apply).
                req_index += 1
                continue

            if (
                small_first
                and request is not small_first_due
                and self._small_first_long(request)
                and request.request_id not in pfcp_pool
            ):
                # Small-first: this long prompt's chunk goes after the other
                # running requests and the waiting queue.
                small_first_later.append((request, token_budget, ctx_left))
                req_index += 1
                continue

            if (
                self.ec_connector is not None
                and request.mm_features
                and not self.ec_connector.ensure_cache_available(
                    request,
                    request.num_computed_tokens - request.num_output_placeholders,
                )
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
                owner_left is not None
                and request.num_computed_tokens < request.num_prompt_tokens
            ):
                # Prompt chunks only: decodes never wait for an owner's share.
                num_new_tokens = self._dsa_owner_take(
                    owner_left, request, request.num_computed_tokens, num_new_tokens
                )
            if ctx_left is not None:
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
                # requests whose KV is already loaded: starved, their leases
                # expire and they fall back to recompute too.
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
            new_encoder_compute_budget = encoder_compute_budget
            if request.has_encoder_inputs:
                (
                    encoder_inputs_to_schedule,
                    num_new_tokens,
                    new_encoder_compute_budget,
                    external_load_encoder_input,
                    duplicate_encoder_inputs,
                ) = self._try_schedule_encoder_inputs(
                    request,
                    request.num_computed_tokens,
                    num_new_tokens,
                    encoder_compute_budget,
                    shift_computed_tokens=self.num_prefill_lookahead,
                )

            # Multi-module MTP: avoid ending a prefill chunk within
            # num_prefill_lookahead of the prefill end.
            num_new_tokens = self._reserve_prefill_lookahead(
                request, request.num_computed_tokens, num_new_tokens
            )
            if self.need_mamba_block_aligned_split:
                # The caps above can cut a final chunk short.
                num_new_tokens = _stop_mamba_chunk_at_block_end(
                    request,
                    request.num_computed_tokens,
                    num_new_tokens,
                    self.mamba_block_size,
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
                #    models with mamba cache mode \"align\".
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
                # DP prefill pull-up: book the stock chunk now (same budgets and
                # order as stock); its KV slots, and any pulled-up tokens, are
                # allocated in _dp_prefill_pull_up after the waiting queue.
                request_id = request.request_id
                scheduled_running_reqs.append(request)
                prefill_scheduled |= request.is_prefill_chunk
                req_to_new_blocks[request_id] = (
                    self.kv_cache_manager.empty_kv_cache_blocks
                )
                num_scheduled_tokens[request_id] = num_new_tokens
                token_budget -= num_new_tokens
                if owner_left is not None:
                    self._dsa_owner_charge(
                        owner_left, request, request.num_computed_tokens, num_new_tokens
                    )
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
                    # DSA-DP: a full DSA region only frees up by preempting a
                    # request of the same owner card.
                    victims = self._dsa_region_victims(request)
                    if self.policy == SchedulingPolicy.PRIORITY:
                        preempted_req = max(
                            victims,
                            key=lambda r: (r.priority, r.arrival_time),
                        )
                    else:
                        preempted_req = victims[-1]

                    # A deferred free will not help with immediate allocation.
                    if not self._request_blocks_can_be_freed(preempted_req):
                        break

                    if self.policy == SchedulingPolicy.PRIORITY:
                        victim_index = self.running.index(preempted_req)
                        del self.running[victim_index]
                        if victim_index < req_index:
                            req_index -= 1

                        if preempted_req in scheduled_running_reqs:
                            preempted_req_id = preempted_req.request_id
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
                            preempted_encoder_inputs = scheduled_encoder_inputs.pop(
                                preempted_req_id, None
                            )
                            if preempted_encoder_inputs:
                                # Restore encoder compute budget if the preempted
                                # request had encoder inputs scheduled in this step.
                                num_embeds_to_restore = sum(
                                    preempted_req.get_num_encoder_embeds(i)
                                    for i in preempted_encoder_inputs
                                )
                                encoder_compute_budget += num_embeds_to_restore
                    elif preempted_req is self.running[-1]:
                        preempted_req = self.running.pop()
                    else:
                        # DSA-DP: the last running request of the full region's
                        # owner, at or after ``req_index`` (not yet scheduled).
                        self.running.remove(preempted_req)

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
                if self.kv_cache_manager.dsa_region_full_owner is not None:
                    # DSA-DP: only this owner's region is full; the other
                    # owners' requests may still fit.
                    if request.status != RequestStatus.PREEMPTED:
                        req_index += 1
                    continue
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
            if owner_left is not None:
                self._dsa_owner_charge(
                    owner_left, request, request.num_computed_tokens, num_new_tokens
                )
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
            if encoder_inputs_to_schedule:
                scheduled_encoder_inputs[request_id] = encoder_inputs_to_schedule
                encoder_compute_budget = new_encoder_compute_budget
            if encoder_inputs_to_schedule or external_load_encoder_input:
                self._allocate_encoder_inputs(
                    request,
                    (encoder_inputs_to_schedule or []) + external_load_encoder_input,
                    duplicate_encoder_inputs,
                )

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

        # Next, schedule the WAITING requests.
        if not preempted_reqs and self._pause_state != PauseState.PAUSED_ALL:
            step_skipped_waiting: deque[Request] = deque()
            step_skipped_kv_holding: deque[Request] = deque()

            def skip_request(from_queue: RequestQueue) -> None:
                request_to_skip = from_queue.pop_request()
                self.deferred_waiting.add(request_to_skip)
                if self._holds_kv_blocks(request_to_skip):
                    step_skipped_kv_holding.appendleft(request_to_skip)
                else:
                    step_skipped_waiting.appendleft(request_to_skip)

            num_kv_pulls = 0
            max_kv_pulls = self.scheduler_config.max_async_kv_loads_per_step
            # K31 liveness: first KV-holding request of this pass that could not
            # allocate (it is skipped, not a reason to end the pass).
            kv_blocked_head: Request | None = None
            owner_decodes = self._dsa_owner_decodes()
            if _K31_PREFILL_SPF:
                self._k31_spf_order()
            elif self.scheduler_config.prefill_hrrn:
                self._hrrn_order_waiting()
            elif self.small_first_tokens:
                self._small_first_order_waiting()
            load_ahead = False
            load_ahead_left = LOAD_AHEAD_MAX_REQS - len(self._load_ahead)
            while True:
                if token_budget <= 0 or input_budget <= draft_slots:
                    # Load-ahead: the step's compute budget is used up, but an
                    # async KV load takes none of it. Start the loads of the
                    # next fresh waiting requests (scheduler order) now so the
                    # KV is resident when compute frees up; a request with
                    # nothing to load waits for budget as before.
                    if (
                        self.connector is None
                        or self._pause_state != PauseState.UNPAUSED
                        or load_ahead_left <= 0
                        or not self.waiting
                    ):
                        break
                    head = self.waiting.peek_request()
                    if head.status != RequestStatus.WAITING or head.num_computed_tokens:
                        break
                    load_ahead = True
                    load_ahead_left -= 1
                    request_queue = self.waiting
                else:
                    # Requests holding KV blocks are always drained first, and
                    # are the only ones admitted under PAUSED_NEW (e.g. async
                    # KV loads).
                    request_queue = self.kv_holding_waiting
                    if (
                        not request_queue
                        and self._pause_state == PauseState.UNPAUSED
                    ):
                        request_queue = self.waiting
                    elif _K31_PREFILL_SPF:
                        request_queue = self._k31_spf_pick(request_queue)
                    if not request_queue:
                        break
                if kv_blocked_head is not None and request_queue is self.waiting:
                    # A KV-holding request is short of blocks: fresh requests
                    # must not take blocks ahead of it.
                    break
                # Paused streaming sessions (WAITING_FOR_STREAMING_REQ) are not
                # in `running` but still hold a model-runner request slot.
                num_running = len(self.running) + self.num_waiting_for_streaming_input
                if num_running >= self.max_num_active_reqs:
                    break

                request = request_queue.peek_request()
                request_id = request.request_id

                if (
                    owner_decodes is not None
                    and _decodes_here(request)
                    and owner_decodes[getattr(request, "dsa_owner", 0)]
                    >= owner_decodes[-1]
                ):
                    # DSA-DP: this owner card holds its share of max_num_seqs.
                    skip_request(request_queue)
                    continue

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
                    # This step's preempted_req_ids drops it from the workers,
                    # as after a preemption in schedule().
                    skip_request(request_queue)
                    continue

                # Check that adding the request still respects the max_loras constraint.
                if (
                    self.lora_config
                    and request.lora_request
                    and (
                        len(scheduled_loras) == self.lora_config.max_loras
                        and request.lora_request.lora_int_id not in scheduled_loras
                    )
                ):
                    # Scheduling would exceed max_loras, skip.
                    skip_request(request_queue)
                    continue

                pulls_remote_kv = request.num_computed_tokens == 0 and bool(
                    (request.kv_transfer_params or {}).get("do_remote_prefill")
                )
                if (
                    pulls_remote_kv
                    and max_kv_pulls is not None
                    and num_kv_pulls >= max_kv_pulls
                ):
                    # Past --max-async-kv-loads-per-step: start this P/D pull
                    # on a later step; local requests behind it still run.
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

                        if ext_tokens is None:
                            pending_since = (
                                self._connector_lookup_pending_since.setdefault(
                                    request_id, time.monotonic()
                                )
                            )
                            waited = time.monotonic() - pending_since
                            if waited < KV_CONNECTOR_LOOKUP_TIMEOUT_S:
                                # The request cannot be scheduled because
                                # the KVConnector couldn't determine
                                # the number of matched tokens.
                                skip_request(request_queue)
                                continue
                            # Bounded wait: admit without the external hit.
                            if request_id not in self._connector_lookup_timed_out:
                                self._connector_lookup_timed_out.add(request_id)
                                logger.warning(
                                    "KV connector lookup for request %s pending "
                                    "for %.1f s; recomputing without the "
                                    "external hit.",
                                    request_id,
                                    waited,
                                )
                            # Keep the mark: until the lookup resolves, later
                            # admission attempts fall back at once.
                            ext_tokens, load_kv_async = 0, False
                        else:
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

                    # Include encoder inputs needed to replay the prefix tail.
                    ec_computed_tokens = num_computed_tokens
                    if not window_loaded:
                        ec_computed_tokens = max(
                            0, num_computed_tokens - self.prefix_replay_tokens
                        )
                    if self._ec_transfer_pending(request, ec_computed_tokens):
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

                    if self._ec_transfer_pending(request, num_computed_tokens):
                        skip_request(request_queue)
                        continue

                # A load that lands before this step's forward lets the request
                # compute now. Only a prefill-only request (max_tokens 1) that
                # finishes its prompt in this step does, so a failed load only
                # costs this step's output (_handle_failed_recving); any other
                # request, or one admitted without compute budget (load-ahead,
                # deferred prefill step), takes the async path.
                same_step_load = (
                    not load_kv_async
                    and num_external_computed_tokens > 0
                    and self.connector is not None
                    and self.connector.load_lands_before_step(request)
                )
                if same_step_load and (
                    request.max_tokens != 1
                    or owner_left is not None
                    or request.has_encoder_inputs
                    or self.prefix_replay_tokens
                    or load_ahead
                    or defer_prefills
                ):
                    load_kv_async, same_step_load = True, False

                if load_ahead and not load_kv_async:
                    # Nothing to load ahead: it waits for compute budget.
                    skip_request(request_queue)
                    continue

                encoder_inputs_to_schedule = None
                external_load_encoder_input = []
                duplicate_encoder_inputs = []
                new_encoder_compute_budget = encoder_compute_budget
                pad_spec_decode = False

                # SWA bounded replay: recompute the tail of the hit without
                # rewriting its cached KV. An async load replays once the KV
                # has arrived (_update_waiting_for_remote_kv).
                num_replay_tokens = 0

                if load_kv_async:
                    # KVTransfer: loading remote KV, do not allocate for new work.
                    assert num_external_computed_tokens > 0
                    num_new_tokens = 0
                elif defer_prefills and num_computed_tokens < request.num_tokens - 1:
                    # DP prefill balancing: defer this step's local prefill
                    # compute to a cadence-aligned step.
                    break
                else:
                    request_token_budget = min(token_budget, input_budget - draft_slots)
                    if owner_left is not None:
                        request_token_budget = self._dsa_owner_take(
                            owner_left,
                            request,
                            num_computed_tokens,
                            request_token_budget,
                            # A chunk that ends the request is not cut back to
                            # a Mamba block end.
                            rem=request.num_tokens - num_computed_tokens,
                        )
                        if request_token_budget <= 0:
                            # This owner card's share of the step is full.
                            skip_request(request_queue)
                            continue
                    if ctx_left is not None:
                        request_token_budget = min(
                            request_token_budget,
                            self._ctx_cost_tokens(
                                ctx_left, num_computed_tokens, not num_scheduled_tokens
                            ),
                        )
                        if request_token_budget <= 0:
                            # The step's cost budget is spent.
                            break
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
                                if owner_left is not None and padded_num_tokens <= min(
                                    token_budget, input_budget - draft_slots
                                ):
                                    # DSA-DP: only this owner's share is short.
                                    skip_request(request_queue)
                                    continue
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
                        ) = self._try_schedule_encoder_inputs(
                            request,
                            num_computed_tokens,
                            num_new_tokens,
                            encoder_compute_budget,
                            shift_computed_tokens=self.num_prefill_lookahead,
                        )

                    # Multi-module MTP: avoid ending a prefill chunk within
                    # num_prefill_lookahead of the prefill end.
                    num_new_tokens = self._reserve_prefill_lookahead(
                        request, num_computed_tokens, num_new_tokens
                    )
                    if self.need_mamba_block_aligned_split:
                        # The caps above can cut a final chunk short.
                        num_new_tokens = _stop_mamba_chunk_at_block_end(
                            request,
                            num_computed_tokens,
                            num_new_tokens,
                            self.mamba_block_size,
                        )

                    if num_new_tokens == 0:
                        # The request cannot be scheduled. Requeue it so it does
                        # not stall the requests behind it.
                        skip_request(request_queue)
                        continue
                    if (
                        same_step_load
                        and num_computed_tokens + num_new_tokens < request.num_tokens
                    ):
                        # The prompt does not finish in this step: load async.
                        load_kv_async, same_step_load = True, False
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
                if (
                    load_kv_async
                    and self.kv_cache_manager.coordinator.dsa_regions is not None
                    and not self._dsa_region_load_fits(request)
                ):
                    # DSA-DP: this owner's region is spoken for.
                    skip_request(request_queue)
                    continue
                full_sequence_must_fit = self.scheduler_reserve_full_isl
                # K31 admission invariant: a fresh admission (it holds no
                # blocks yet), async or not, must leave room for its own full
                # sequence beside every in-flight prefill's remainder.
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
                    if load_ahead:
                        # Keep one full chunk of blocks free beyond every
                        # in-flight reservation: loads started ahead never
                        # take the blocks a step's compute needs.
                        reserved_blocks += self._load_ahead_reserve_blocks
                    if fresh_admission:
                        full_sequence_must_fit = True

                # Replayed tokens are already counted in the adopted hit; a
                # chunk that ends inside the replayed range needs no new slots.
                num_tokens_past_hit = max(num_new_tokens - num_replay_tokens, 0)
                # An async load's blocks must be unused by the step still in
                # flight, else the connector's early load (issued from
                # schedule(), outside the GPU stream order) must wait for that
                # step: take them from settled free blocks (BlockFreeClock).
                with (
                    BLOCK_FREE_CLOCK.settled()
                    if load_kv_async or same_step_load
                    else contextlib.nullcontext()
                ):
                    new_blocks = self.kv_cache_manager.allocate_slots(
                        request,
                        num_tokens_past_hit,
                        num_new_computed_tokens=num_new_local_computed_tokens,
                        new_computed_blocks=new_computed_blocks,
                        num_lookahead_tokens=effective_lookahead_tokens,
                        num_external_computed_tokens=num_external_computed_tokens,
                        # A same-step load lands before the step zeroes new
                        # blocks; its blocks are cached once its step's output
                        # arrives (update_from_output).
                        delay_cache_blocks=load_kv_async or same_step_load,
                        skip_zeroing_group_ids=(
                            self.connector.get_loaded_kv_cache_group_ids(request)
                            if (load_kv_async or same_step_load)
                            and self.connector is not None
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
                    # manager
                    if request.has_encoder_inputs:
                        self.encoder_cache_manager.free(request)
                    if self.kv_cache_manager.dsa_region_full_owner is not None:
                        # DSA-DP: only this owner's region is full.
                        skip_request(request_queue)
                        continue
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
                    # This path deliberately does not reach `prefill_admitted`
                    # below, so it does not restart the prefill cadence:
                    # `num_new_tokens` was set to 0 above, so the step carries
                    # no prefill compute for this request. The interval is
                    # timed from steps that actually prefilled; refreshing it
                    # here would start the cadence from a step that did none.
                    # If loading async, allocate memory and put request
                    # into the WAITING_FOR_REMOTE_KV state.
                    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
                    if pulls_remote_kv:
                        num_kv_pulls += 1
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
                    if self._dsa_load is not None:
                        self._dsa_load_update(request)
                    if self.aux_output_connector is not None:
                        self.aux_output_connector.request_loading(
                            request, num_computed_tokens
                        )
                    self._inflight_prefills.add(request)
                    if load_ahead:
                        self._load_ahead.add(request)
                    self._set_kv_fetch_stage(request, KV_FETCH_IN_PROGRESS)
                    skip_request(request_queue)
                    continue

                request = request_queue.pop_request()
                self.deferred_waiting.discard(request)
                self._load_ahead.discard(request)
                self.running.append(request)
                if owner_decodes is not None and _decodes_here(request):
                    owner_decodes[getattr(request, "dsa_owner", 0)] += 1
                if num_external_computed_tokens > 0:
                    # load_kv_async is False here
                    has_sync_kv_loads = True
                if self.log_stats:
                    request.record_event(
                        EngineCoreEventType.SCHEDULED, scheduled_timestamp
                    )
                if request.status == RequestStatus.WAITING:
                    scheduled_new_reqs.append(request)
                elif request.status == RequestStatus.PREEMPTED:
                    scheduled_resumed_reqs.append(request)
                else:
                    raise RuntimeError(f"Invalid request status: {request.status}")

                if self.lora_config and request.lora_request:
                    scheduled_loras.add(request.lora_request.lora_int_id)
                req_to_new_blocks[request_id] = self.kv_cache_manager.get_blocks(
                    request_id
                )
                num_scheduled_tokens[request_id] = num_new_tokens
                token_budget -= num_new_tokens
                if owner_left is not None:
                    self._dsa_owner_charge(
                        owner_left, request, num_computed_tokens, num_new_tokens
                    )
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
                # Must use the SAME predicate as the deferral gate in the
                # waiting loop (`num_computed_tokens < num_tokens - 1`).
                # Stamping on `< num_prompt_tokens` instead let a request with
                # exactly one token left pass the gate on a held step and still
                # restart the interval -- which is every full prefix-cache hit,
                # and every remote-KV resume, since those set
                # num_computed_tokens = num_tokens - 1.
                prefill_admitted |= num_computed_tokens < request.num_tokens - 1
                # Only track requests that will still be prefilling after this chunk.
                if num_computed_tokens + num_new_tokens < request.num_tokens:
                    self._inflight_prefills.add(request)
                # Encoder-related.
                if encoder_inputs_to_schedule:
                    scheduled_encoder_inputs[request_id] = encoder_inputs_to_schedule
                    encoder_compute_budget = new_encoder_compute_budget
                if encoder_inputs_to_schedule or external_load_encoder_input:
                    self._allocate_encoder_inputs(
                        request,
                        (encoder_inputs_to_schedule or [])
                        + external_load_encoder_input,
                        duplicate_encoder_inputs,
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
            if step_skipped_waiting:
                self.waiting.prepend_requests(step_skipped_waiting)
            if liveness_released:
                # Oldest first at the head of the waiting queue.
                liveness_released.sort(key=lambda r: r.arrival_time, reverse=True)
                self.waiting.prepend_requests(liveness_released)

            # DP prefill balancing: on a step that admitted prefills (release),
            # record whether it was capacity-bound.
            if not defer_prefills:
                _, num_waiting = self.get_request_counts()
                self.prefill_capacity_bound = num_waiting > len(self.deferred_waiting)

        if small_first_later:
            token_budget, input_budget, ctx_left, sf_prefill, sf_drafts = (
                self._small_first_fill(
                    small_first_later,
                    scheduled_running_reqs,
                    num_scheduled_tokens,
                    req_to_new_blocks,
                    dp_pull_reqs,
                    token_budget,
                    input_budget,
                    ctx_left,
                    draft_slots,
                    long_prefill_token_threshold,
                    defer_dp_pull,
                )
            )
            prefill_scheduled |= sf_prefill
            drafts_needed = drafts_needed or sf_drafts

        if dp_exchange is not None:
            # Exactly one exchange per armed step, also when nothing is deferred:
            # every DP rank takes part in it.
            token_budget, input_budget, pulled_drafts_needed = self._dp_prefill_pull_up(
                dp_exchange,
                dp_pull_reqs,
                scheduled_running_reqs,
                num_scheduled_tokens,
                req_to_new_blocks,
                token_budget,
                input_budget,
                draft_slots,
                owner_left=owner_left,
                ctx_left=ctx_left,
            )
            drafts_needed = drafts_needed or pulled_drafts_needed

        # Check if the scheduling constraints are satisfied.
        total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
        assert total_num_scheduled_tokens <= self.max_num_scheduled_tokens
        if _K31_PREFILL_SPF:
            self._k31_spf_proc += total_num_scheduled_tokens
        if total_num_scheduled_tokens == 0:
            self._no_progress_preempt(scheduled_timestamp, preempted_reqs)
        else:
            self._no_progress_since = None
        # Count this step before stamping the cadence below, so that
        # last_prefill_step includes the step that carried the prefill.
        if total_num_scheduled_tokens > 0:
            self.num_executed_steps += 1

        # Restart the cadence interval from any step that carried prefill,
        # whether a new admission or a running chunk.
        if self.local_prefill_interval > 1 and (prefill_scheduled or prefill_admitted):
            self.last_prefill_step = self.num_executed_steps

        assert token_budget >= 0
        assert input_budget >= 0
        assert len(self.running) <= self.max_num_running_reqs
        # Since some requests in the RUNNING queue may not be scheduled in
        # this step, the total number of scheduled requests can be smaller than
        # len(self.running).
        assert len(scheduled_new_reqs) + len(scheduled_resumed_reqs) + len(
            scheduled_running_reqs
        ) <= len(self.running)

        # Construct the scheduler output.
        if self.use_v2_model_runner:
            scheduled_new_reqs.extend(scheduled_resumed_reqs)
            scheduled_resumed_reqs.clear()
            new_reqs_data = [
                NewRequestData.from_request(
                    req,
                    req_to_new_blocks[req.request_id].get_block_ids(),
                    req.prefill_token_ids,
                    uses_mrope=self.model_uses_mrope,
                )
                for req in scheduled_new_reqs
            ]
        else:
            new_reqs_data = [
                NewRequestData.from_request(
                    req,
                    req_to_new_blocks[req.request_id].get_block_ids(),
                    uses_mrope=self.model_uses_mrope,
                )
                for req in scheduled_new_reqs
            ]

        with record_function_or_nullcontext("schedule: make_cached_request_data"):
            cached_reqs_data = self._make_cached_request_data(
                scheduled_running_reqs,
                scheduled_resumed_reqs,
                num_scheduled_tokens,
                scheduled_spec_decode_tokens,
                req_to_new_blocks,
            )

        if self._pfcp_out is not None:
            # Owner: the runner computes the last slice, from ctx + skip.
            for i, req_id in enumerate(cached_reqs_data.req_ids):
                own = self._pfcp_out.owner.get(req_id)
                if own is not None:
                    cached_reqs_data.num_computed_tokens[i] += own[1]

        # Record the request ids that were scheduled in this step (MRV1-only).
        if not self.use_v2_model_runner:
            self.prev_step_scheduled_req_ids.clear()
            self.prev_step_scheduled_req_ids.update(num_scheduled_tokens.keys())

        # Mamba "align" boundary states must be handed off with exact block ids;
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
        if kv_cache_block_copies:
            # The copies run with this step's execution; the first non-empty
            # step at or after it gets seq `sched_step_seq + 1` (0-token steps
            # do not advance the seq), and its completion implies the copies
            # have run.
            self._free_cow_retained_blocks(cow_retained_blocks, self.sched_step_seq + 1)
        pending_kv_cache_block_copies = kv_cache_block_copies or None
        block_table_writes = self.kv_cache_manager.take_block_table_writes()
        # Only a running request places its snapshot as a write (a new one gets
        # it in its whole table), and a request preempted later in the step had
        # its write dropped with its blocks.
        assert all(
            req_id in num_scheduled_tokens and req_id in cached_reqs_data.req_ids
            for req_id in block_table_writes
        ), block_table_writes

        # Dynamic speculative decoding: compute optimal K
        num_spec_tokens_to_schedule = self.num_spec_tokens
        if self.dynamic_sd_lookup is not None and len(num_scheduled_tokens) > 0:
            num_spec_tokens_to_schedule = self.dynamic_sd_lookup[
                len(num_scheduled_tokens)
            ]

        scheduled_encoder_input_stats = None
        if (
            self.log_stats
            and self.observability_config.enable_logging_iteration_details
        ):
            scheduled_encoder_input_stats = self._make_scheduled_encoder_input_stats(
                scheduled_encoder_inputs
            )

        scheduler_output = SchedulerOutput(
            scheduled_new_reqs=new_reqs_data,
            scheduled_cached_reqs=cached_reqs_data,
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=total_num_scheduled_tokens,
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            scheduled_encoder_inputs=scheduled_encoder_inputs,
            scheduled_encoder_input_stats=scheduled_encoder_input_stats,
            preempted_req_ids=self.reset_preempted_req_ids,
            # finished_req_ids is an existing state in the scheduler,
            # instead of being newly scheduled in this step.
            # It contains the request IDs that are finished in between
            # the previous and the current steps.
            finished_req_ids=self.finished_req_ids,
            free_encoder_mm_hashes=self.encoder_cache_manager.get_freed_mm_hashes(),
            encoder_input_updates=self._get_encoder_input_updates(
                num_scheduled_tokens, new_reqs_data, scheduled_encoder_inputs
            ),
            new_block_ids_to_zero=self._get_new_block_ids_to_zero(),
            has_sync_kv_loads=has_sync_kv_loads,
            kv_cache_block_copies=pending_kv_cache_block_copies,
            block_table_writes=block_table_writes or None,
            kv_connector_block_state=kv_connector_block_state,
            num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,
            skip_drafts=not drafts_needed,
            ec_manager_metadata=self.encoder_cache_manager.get_manager_metadata(),
        )
        scheduler_output.pfcp = self._pfcp_out

        # NOTE(Kuntai): this function is designed for multiple purposes:
        # 1. Plan the KV cache store
        # 2. Wrap up all the KV cache load / save ops into an opaque object
        # 3. Clear the internal states of the connector
        if self.connector is not None:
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
            ec_meta: ECConnectorMetadata = self.ec_connector.build_connector_meta(
                scheduler_output
            )
            scheduler_output.ec_connector_metadata = ec_meta

        # Connector-only block state must not be dispatched to workers.
        scheduler_output.kv_connector_block_state = None

        # After every engine-side consumer of the full new-request data. The
        # V1 model runner reads the prompt list; only v2 workers are trimmed.
        if self.use_v2_model_runner and self.trim_new_req_token_ids and new_reqs_data:
            self._trim_new_reqs_for_workers(new_reqs_data, scheduled_new_reqs)

        # Advance the fence only for non-empty steps (those that actually
        # write KV and have their output processed later in update_from_output).
        if self.defer_block_free and total_num_scheduled_tokens > 0:
            self.sched_step_seq += 1

        # PFCP helper pseudo requests go to the workers only: added after every
        # engine-side consumer of the new-request list (encoder updates, KV
        # connector metadata), which look requests up in self.requests.
        for req in self._pfcp_new:
            scheduler_output.scheduled_new_reqs.append(
                NewRequestData.from_request(
                    req,
                    req_to_new_blocks[req.request_id].get_block_ids(),
                    uses_mrope=self.model_uses_mrope,
                )
            )

        with record_function_or_nullcontext("schedule: update_after_schedule"):
            self._update_after_schedule(scheduler_output)
        if total_num_scheduled_tokens > 0:
            # This step may now be in flight: later frees are recent.
            BLOCK_FREE_CLOCK.step_built()
        return scheduler_output

    def _trim_new_reqs_for_workers(
        self, new_reqs_data: list[NewRequestData], requests: list[Request]
    ) -> None:
        """Ship new requests' token ids to the workers from the first position
        they read on: the engine pickles and every worker unpickles and stages
        whatever the step's data holds, in the step's critical path."""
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

    # No-progress preemption (seen as a DEP8+DWDP prefill livelock): with the
    # KV pool nearly full of partially prefilled long prompts, every running chunk
    # can resolve to 0 tokens (a chunk clamp, not an allocation failure), so the
    # allocation-failure preemption never fires and the rank schedules nothing
    # for good. After this long with zero scheduled tokens, partial prefills
    # running and the pool above the usage bar, preempt the newest partial
    # prefill (recompute: its blocks return to the pool); one per interval.
    NO_PROGRESS_PREEMPT_S = 2.0
    NO_PROGRESS_KV_USAGE = 0.85

    def _no_progress_preempt(
        self, timestamp: float, preempted_reqs: list[Request]
    ) -> None:
        stuck = [
            r
            for r in self.running
            if r.status == RequestStatus.RUNNING
            and 0 < r.num_computed_tokens < r.num_prompt_tokens
            and r.num_output_placeholders == 0
        ]
        if not stuck or self.kv_cache_manager.usage < self.NO_PROGRESS_KV_USAGE:
            self._no_progress_since = None
            return
        since = getattr(self, "_no_progress_since", None)
        if since is None:
            self._no_progress_since = timestamp
            return
        if timestamp - since < self.NO_PROGRESS_PREEMPT_S:
            return
        victim = stuck[-1]
        done = victim.num_computed_tokens
        self.running.remove(victim)
        self._preempt_request(
            victim, timestamp, drop_stale_output=self.requires_kv_delivery
        )
        preempted_reqs.append(victim)
        self.num_no_progress_preemptions = (
            getattr(self, "num_no_progress_preemptions", 0) + 1
        )
        logger.warning(
            "No scheduling progress for %.1f s (%d partial prefills running, KV "
            "usage %.3f): preempted %s (%d of %d prompt tokens computed; total %d).",
            timestamp - since,
            len(stuck),
            self.kv_cache_manager.usage,
            victim.request_id,
            done,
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
        self._load_ahead.discard(request)
        request.status = RequestStatus.PREEMPTED
        request.num_computed_tokens = 0
        if self.pfcp is not None:
            # PFCP: a pooled request preempted in this step leaves the pool, or
            # the CP plan / unoffered fallback schedules it although it is no
            # longer running (scheduled > running assert, prefill EngineCore).
            self.pfcp.drop(request.request_id)
        if self._dsa_load is not None:
            self._dsa_load_update(request)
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
        request.num_preemptions += 1
        if self.log_stats:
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
        pfcp_out = getattr(scheduler_output, "pfcp", None)
        for req_id, num_scheduled_token in num_scheduled_tokens.items():
            if pfcp_out is not None:
                if req_id in pfcp_out.helpers:
                    continue  # helper pseudo request (freed with the output)
                own = pfcp_out.owner.get(req_id)
                if own is not None:
                    # Owner: the whole chunk is computed this step.
                    num_scheduled_token = own[2]
            request = self.requests[req_id]
            request.num_computed_tokens += num_scheduled_token
            request.num_in_flight_tokens += num_scheduled_token
            if self._dsa_load is not None:
                self._dsa_load_update(request)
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

        # Clear the finished and preempted request IDs.
        # NOTE: We shouldn't just clear() here because it will also affect
        # the scheduler output.
        self.finished_req_ids = set()
        self.reset_preempted_req_ids = set()
        self._same_step_preempted.clear()

    def _update_request_as_session(
        self, session: Request, update: StreamingUpdate
    ) -> None:
        """Updates the waiting session with the next streaming update.

        Discards the last sampled output token from the prior input chunk.
        """
        # Keep all output tokens but the final sampled one.
        keep_end = session.num_tokens - 1
        assert keep_end >= session.num_computed_tokens
        kept_output_tokens = session._all_token_ids[
            session.num_prompt_tokens : keep_end
        ]
        del session._all_token_ids[keep_end:]
        del session.block_hashes[keep_end // self.hash_block_size :]
        session._output_token_ids.clear()
        assert session.prompt_token_ids is not None
        # Extend prompt with kept output tokens.
        session.prompt_token_ids.extend(kept_output_tokens)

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

        if self.log_stats:
            session.record_event(EngineCoreEventType.QUEUED)

    def _make_cached_request_data(
        self,
        running_reqs: list[Request],
        resumed_reqs: list[Request],
        num_scheduled_tokens: dict[str, int],
        spec_decode_tokens: dict[str, list[int]],
        req_to_new_blocks: dict[str, KVCacheBlocks],
    ) -> CachedRequestData:
        req_ids: list[str] = []
        new_token_ids: list[list[int]] = []
        new_block_ids: list[tuple[list[int], ...] | None] = []
        all_token_ids: dict[str, list[int]] = {}
        num_computed_tokens: list[int] = []
        num_output_tokens: list[int] = []
        resumed_req_ids = set()

        num_running_reqs = len(running_reqs)
        for idx, req in enumerate(itertools.chain(running_reqs, resumed_reqs)):
            req_id = req.request_id
            req_ids.append(req_id)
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
            if idx >= num_running_reqs:
                resumed_req_ids.add(req_id)
            if not self.use_v2_model_runner:  # noqa: SIM102
                if req_id not in self.prev_step_scheduled_req_ids:
                    all_token_ids[req_id] = req.all_token_ids.copy()
            new_block_ids.append(
                req_to_new_blocks[req_id].get_block_ids(allow_none=True)
            )
            num_computed_tokens.append(req.num_computed_tokens)
            num_output_tokens.append(
                req.num_output_tokens + req.num_output_placeholders
            )

        return CachedRequestData(
            req_ids=req_ids,
            resumed_req_ids=resumed_req_ids,
            new_token_ids=new_token_ids,
            all_token_ids=all_token_ids,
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

    def _allocate_encoder_inputs(
        self,
        request: Request,
        input_ids: list[int],
        duplicate_input_ids: list[int],
    ) -> None:
        for input_id in input_ids:
            self.encoder_cache_manager.allocate(request, input_id)
            if self.ec_connector is not None:
                self.ec_connector.update_state_after_alloc(request, input_id)

        for input_id in duplicate_input_ids:
            self.encoder_cache_manager.check_and_update_cache(request, input_id)

    def _try_schedule_encoder_inputs(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
        encoder_compute_budget: int,
        shift_computed_tokens: int = 0,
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
                # `<=`, not `<`: a chunk that starts exactly at the item still
                # splits it when it cannot cover the whole item.
                and num_computed_tokens <= start_pos
                and (num_computed_tokens + num_new_tokens)
                < (start_pos + num_encoder_tokens)
            ):
                # Account for EAGLE shift when rolling back to avoid
                # encoder cache miss. This ensures the scheduled range
                # stops before start_pos even with the shift.
                num_new_tokens = max(
                    0, start_pos - (num_computed_tokens + shift_computed_tokens)
                )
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

            if not self.encoder_cache_manager.can_allocate(
                request, i, encoder_compute_budget, num_embeds_to_schedule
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

            # Calculate the number of embeddings to schedule in the current range
            # of scheduled encoder placeholder tokens.
            start_idx_rel = max(0, num_computed_tokens - start_pos)
            end_idx_rel = min(num_encoder_tokens, encoder_window_end - start_pos)
            curr_embeds_start, curr_embeds_end = (
                mm_feature.mm_position.get_embeds_indices_in_range(
                    start_idx_rel, end_idx_rel
                )
            )
            # There's no embeddings in the current range of encoder placeholder tokens
            # so we can skip the encoder input.
            if curr_embeds_end - curr_embeds_start == 0:
                continue

            if self.ec_connector is not None and self.ec_connector.has_cache_item(
                item_identifier
            ):
                mm_hashes_to_schedule[item_identifier] = num_encoder_embeds
                external_load_encoder_input.append(i)
                num_embeds_to_schedule += num_encoder_embeds
                continue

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

    def _make_scheduled_encoder_input_stats(
        self, scheduled_encoder_inputs: dict[str, list[int]]
    ) -> ScheduledEncoderInputStats | None:
        stats = ScheduledEncoderInputStats()

        for req_id, input_ids in scheduled_encoder_inputs.items():
            request = self.requests.get(req_id)
            if request is None:
                continue

            for input_id in input_ids:
                mm_feature = request.mm_features[input_id]
                stats.num_inputs += 1
                stats.output_tokens += mm_feature.mm_position.get_num_embeds()

        return stats if stats.num_inputs else None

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
        spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        num_acceptable_drafts = [
            len(strip_speculative_padding(spec_tokens.get(req_id, [])))
            for req_id in structured_output_request_ids
        ]
        return GrammarOutput(
            structured_output_request_ids, bitmask, num_acceptable_drafts
        )

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        sampled_token_ids = model_runner_output.sampled_token_ids
        logprobs = model_runner_output.logprobs
        prompt_logprobs_dict = model_runner_output.prompt_logprobs_dict
        prompt_token_id_logprobs_dict = (
            model_runner_output.prompt_token_id_logprobs_dict
        )
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        pooler_outputs = model_runner_output.pooler_output
        num_nans_in_logits = model_runner_output.num_nans_in_logits
        kv_connector_output = model_runner_output.kv_connector_output
        ec_connector_output = model_runner_output.ec_connector_output
        cudagraph_stats = model_runner_output.cudagraph_stats

        # Every GPU write enqueued by this and earlier steps has completed, so it is
        # safe to return deferred-free blocks to the pool.
        if self.defer_block_free and scheduler_output.total_num_scheduled_tokens > 0:
            self.processed_step_seq += 1
            self._drain_deferred_frees()
            self._drain_deferred_loads()
        # PFCP helper pseudo requests of this step: their slices are done.
        self._pfcp_release(scheduler_output)

        perf_stats: PerfStats | None = None
        if self.perf_metrics and self.perf_metrics.is_enabled():
            perf_stats = self.perf_metrics.get_step_perf_stats_per_gpu(scheduler_output)

        outputs: dict[int, list[EngineCoreOutput]] = defaultdict(list)
        spec_decoding_stats: SpecDecodingStats | None = None

        failed_kv_load_req_ids: set[str] = set()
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
        if self.connector is not None and self._same_step_loads:
            # This step's same-step loads that did not fail have landed.
            for req_id in [
                r for r in self._same_step_loads if r in num_scheduled_tokens
            ]:
                self._same_step_loads.discard(req_id)
                # The workers also list it in this output's finished_recving.
                self._same_step_landed.add(req_id)
                # Its blocks were allocated uncached (delay_cache_blocks): cache
                # them now, as its next allocation would. A prefill-only request
                # finishes in this step and never allocates again.
                request = self.requests.get(req_id)
                if request is not None and request.status == RequestStatus.RUNNING:
                    self.kv_cache_manager.cache_blocks(
                        request, min(request.num_computed_tokens, request.num_tokens)
                    )
        # NOTE(woosuk): As len(num_scheduled_tokens) can be up to 1K or more,
        # the below loop can be a performance bottleneck. We should do our best
        # to avoid expensive operations inside the loop.
        stopped_running_reqs: set[Request] = set()
        stopped_preempted_reqs: set[Request] = set()
        # Stopped resumable requests to re-enqueue, in output order.
        continuing_reqs: list[Request] = []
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

            req_index = model_runner_output.req_id_to_index[req_id]
            generated_token_ids = (
                sampled_token_ids[req_index] if sampled_token_ids else []
            )

            scheduled_spec_token_ids = (
                scheduler_output.scheduled_spec_decode_tokens.get(req_id)
            )
            if scheduled_spec_token_ids and (
                generated_token_ids or self.num_sampled_tokens_per_step == 0
            ):
                num_draft_tokens = len(scheduled_spec_token_ids)
                num_sampled = self.num_sampled_tokens_per_step
                num_accepted = max(len(generated_token_ids) - num_sampled, 0)
                num_rejected = num_draft_tokens - num_accepted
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
                    num_invalid_spec_tokens=scheduler_output.num_invalid_spec_tokens,
                    request_id=req_id,
                )
                if request.spec_decode_metrics is not None:
                    # Exclude grammar-invalidated drafts from the proposed
                    # count, mirroring make_spec_decoding_stats; the accepted
                    # bucket (j) is unaffected.
                    adj_draft_tokens = num_draft_tokens
                    if scheduler_output.num_invalid_spec_tokens:
                        adj_draft_tokens -= (
                            scheduler_output.num_invalid_spec_tokens.get(req_id, 0)
                        )
                    request.spec_decode_metrics.observe(
                        num_draft_tokens=adj_draft_tokens,
                        num_accepted=num_accepted,
                        detailed=self.spec_decode_metrics_level == "detailed",
                    )

            # Free encoder inputs only after the step has actually executed.
            if request.has_encoder_inputs:
                self._free_encoder_inputs(request)

            stopped = False
            new_logprobs = None
            new_sampling_mask = None
            new_token_ids = generated_token_ids
            pooler_output = pooler_outputs[req_index] if pooler_outputs else None
            kv_transfer_params = None
            ec_transfer_params = None
            prefill_stats = None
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
                    and (has_output_placeholders or self.num_spec_tokens > 0)
                ):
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

            # Extract sample logprobs before stop handling can replace the
            # sampling parameters for a streaming continuation.
            if (
                request.sampling_params is not None
                and request.sampling_params.num_logprobs is not None
                and logprobs
            ):
                new_logprobs = logprobs.slice_request(req_index, len(new_token_ids))

            finish_reason = None
            if stopped:
                # Capture finish_reason BEFORE _handle_stopped_request, which may
                # reset the status to WAITING for streaming requests that continue.
                finish_reason = request.get_finished_reason()
                finished = self._handle_stopped_request(request)
                if finished:
                    kv_transfer_params, ec_transfer_params = self._free_request(request)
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
                # Add EngineCoreOutput for this Request.
                outputs[request.client_index].append(
                    EngineCoreOutput(
                        request_id=req_id,
                        new_token_ids=new_token_ids,
                        finish_reason=finish_reason,
                        new_logprobs=new_logprobs,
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
            connector_events = self.connector.take_events()
            if connector_events:
                if events is None:
                    events = list(connector_events)
                else:
                    events.extend(connector_events)

        # publish collected KV cache events
        if events:
            batch = KVEventBatch(ts=time.time(), events=events)
            self.kv_event_publisher.publish(batch)

        # Create EngineCoreOutputs for all clients that have requests with
        # outputs in this step.
        engine_core_outputs = {
            client_index: EngineCoreOutputs(outputs=outs)
            for client_index, outs in outputs.items()
        }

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
            eco.scheduler_stats = stats

        return engine_core_outputs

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

    def _loaded_kv_admission_reserve(self, token_budget: int) -> int:
        """Tokens that KV-holding waiting requests ready to admit need this
        step (their KV is loaded or held, so usually one token each), up to
        the free running slots and half of ``token_budget``.

        The waiting loop drains these requests first, but only with the budget
        the running requests leave; running prompt chunks alone can take all
        of it, step after step, so the loaded requests would wait until their
        remote KV leases expire.
        """
        if token_budget <= 0 or not self.kv_holding_waiting:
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
        return min(reserve, token_budget // 2)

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

    def _enqueue_waiting_request(self, request: Request) -> None:
        if self._is_blocked_waiting_status(request.status):
            self.deferred_waiting.add(request)
        if self._holds_kv_blocks(request):
            self.kv_holding_waiting.add_request(request)
        else:
            self.waiting.add_request(request)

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

        if request.streaming_queue:
            update = request.streaming_queue.popleft()
            if update is None:
                # Streaming request finished.
                return True
            self._update_request_as_session(request, update)
        else:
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
        if not self.use_v2_model_runner:
            return {}
        # Installations (including resume/streaming) replace worker features.
        # SHM descriptors follow the processor cache's separate ACK protocol;
        # EngineCore cannot replay their resolved tensors.
        for new_request in new_requests:
            if not new_request.mm_features:
                continue
            self._pending_encoder_input_ids[new_request.req_id] = {
                i
                for i, feature in enumerate(new_request.mm_features)
                if feature.data is not None and "address" not in feature.data
            }

        updates: dict[str, dict[int, MultiModalKwargsItem | None]] = {}
        for req_id in scheduled:
            pending = self._pending_encoder_input_ids.get(req_id)
            if pending is None:
                continue  # also PFCP helper pseudo requests (not in self.requests)
            request = self.requests[req_id]
            if pending is None:
                continue
            encoding = scheduled_encoder_inputs.get(req_id, ())
            if not pending and not encoding:
                continue
            for input_id in encoding:
                data = request.mm_features[input_id].data
                if (
                    input_id not in pending
                    and data is not None
                    and "address" not in data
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
        num_invalid_spec_tokens: dict[str, int] = {}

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
            num_invalid_tokens = orig_num_spec_tokens - len(spec_token_ids)
            if num_invalid_tokens:
                spec_token_ids.extend([-1] * num_invalid_tokens)
                num_invalid_spec_tokens[req_id] = num_invalid_tokens

            sched_spec_tokens[req_id] = spec_token_ids

        scheduler_output.num_invalid_spec_tokens = num_invalid_spec_tokens

    def get_request_counts(self) -> tuple[int, int]:
        """Returns (num_running_reqs, num_waiting_reqs)."""
        return len(self.running), len(self.waiting) + len(self.kv_holding_waiting)

    def set_dp_step_token_cap(self, cap: int | None) -> None:
        """Token budget of the next steps (DP lockstep step cap), None for none.

        Every DP rank of an EP group waits in each MoE layer for the rank with
        the most tokens, so a lockstep step costs the busiest rank's chunk, and
        every request's admission (prefix lookup, connector load, its report)
        and each of its prefill chunks waits for whole steps. While the DP
        group's outstanding prefill work is small, steps capped near its mean
        per rank finish the same work in shorter steps; the DP engine core sets
        the cap from that work at each exchange (it reaches the configured
        budget once the group is saturated).
        """
        self._dp_step_token_cap = cap

    def dp_prefill_demand(self, num_scheduled_tokens: dict[str, int]) -> int:
        """Prompt tokens this rank can compute after this step's schedule:
        running prefills plus waiting requests whose prefix hit is known and
        in place (resumed, or loaded by a KV connector). Requests whose prefix
        lookup or connector load is still in flight count once it completes:
        until then no step can run them."""
        demand = 0
        for request in self.running:
            left = request.num_prompt_tokens - request.num_computed_tokens
            if left > 0:
                demand += max(left - num_scheduled_tokens.get(request.request_id, 0), 0)
        for queue in (self.kv_holding_waiting, self.waiting):
            for request in queue:
                if request.num_computed_tokens > 0 and (
                    request.status != RequestStatus.WAITING_FOR_REMOTE_KVS
                    or request.request_id in self.finished_recving_kv_req_ids
                ):
                    demand += max(
                        request.num_prompt_tokens
                        - request.num_computed_tokens
                        - num_scheduled_tokens.get(request.request_id, 0),
                        0,
                    )
        return demand

    def time_cap_stats(
        self, num_scheduled_tokens: dict[str, int]
    ) -> tuple[int, int, int, int]:
        """This rank's part of the time-unit step cap exchange
        (SchedulerConfig.prefill_time_cap): (cost of this step's schedule so
        far, outstanding prompt tokens and tokens x context after it (clamped
        at the step budget, pooled PFCP prompts excluded), this rank's A/B arm).
        The demand walk mirrors dp_prefill_demand."""
        c0 = self._time_cap_c0
        used = 0.0
        for rid, n in num_scheduled_tokens.items():
            req = self.requests.get(rid)
            if req is not None and n > 0:
                used += n * (1.0 + (req.num_computed_tokens + 0.5 * n) / c0)
        pooled = self.pfcp.pool_ids if self.pfcp is not None else ()
        left = self.max_num_scheduled_tokens
        n_sum = nctx_sum = 0

        def take(request) -> bool:
            nonlocal left, n_sum, nctx_sum
            sched = num_scheduled_tokens.get(request.request_id, 0)
            rem = request.num_prompt_tokens - request.num_computed_tokens - sched
            if rem <= 0 or request.request_id in pooled:
                return left > 0
            n = min(rem, left)
            n_sum += n
            nctx_sum += n * (request.num_computed_tokens + sched)
            left -= n
            return left > 0

        go = True
        for request in self.running:
            if not (go := take(request)):
                break
        if go:
            for queue in (self.kv_holding_waiting, self.waiting):
                for request in queue:
                    if request.num_computed_tokens > 0 and (
                        request.status != RequestStatus.WAITING_FOR_REMOTE_KVS
                        or request.request_id in self.finished_recving_kv_req_ids
                    ):
                        if not (go := take(request)):
                            break
                if not go:
                    break
        return int(used), int(n_sum), int(nctx_sum), int(self._time_cap_on)

    def set_dp_time_cap(
        self,
        arm: bool,
        cap_tokens: int | None,
        n_sum: int,
        nctx_sum: int,
        used: list[float],
    ) -> None:
        """From the DP exchange (identical on every rank): DP rank 0's arm and
        the group's demand set the next steps' cost budget T* = cost of the
        step token cap at the demand-weighted mean context; ``used`` is each
        rank's cost of this step so far (the PFCP plan's free cost)."""
        budget = cap_tokens or self.max_num_scheduled_tokens
        ref = nctx_sum / n_sum if n_sum > 0 else 0.0
        c0 = self._time_cap_c0
        tstar = budget * (1.0 + (ref + 0.5 * budget) / c0)
        floor = min(2048, budget)
        tstar = max(tstar, floor * (1.0 + 0.5 * floor / c0))
        self._time_cap_next = (bool(arm), tstar)
        self._dp_cost_used = used
        self.time_cap_last = (bool(arm), tstar, ref)

    def set_dp_prefill_exchange(
        self, exchange: Callable[[int, int], int] | None
    ) -> None:
        """DP prefill pull-up for the next schedule() only.

        Every DP rank of an EP group waits in each MoE layer for the rank with the
        most tokens, so a step costs the busiest rank's work. With `exchange`
        set, the next schedule() books its stock schedule, calls
        `exchange(own scheduled tokens)` exactly once (it returns the largest
        count over the DP ranks; the DP engine core all-reduces it), and lets the
        running prefill chunks that the long-prefill threshold cut take up to the
        difference, in scheduling order. The step's busiest rank is unchanged,
        no request gets fewer tokens than stock, and nothing is taken from the
        waiting queue: only where this rank's long prompts are chunked moves.
        """
        self._dp_prefill_exchange = exchange

    def _dp_pull_kv_headroom(self) -> bool:
        """Whether the free KV blocks cover every allocation one step can make,
        so allocating the pull-up chunks after the waiting queue (instead of in
        running order) cannot change any allocation outcome."""
        max_reqs = self.max_num_running_reqs
        lookahead = self.num_lookahead_tokens
        needed = self.kv_cache_manager.watermark_blocks
        for manager in self.kv_cache_manager.coordinator.single_type_managers:
            # Token blocks of the whole step, plus per request: a partial block,
            # lookahead slots and Mamba state / checkpoint / spec blocks.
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
        num_new_tokens = self._reserve_prefill_lookahead(
            request, request.num_computed_tokens, num_new_tokens
        )
        if self.need_mamba_block_aligned_split:
            num_new_tokens = _stop_mamba_chunk_at_block_end(
                request,
                request.num_computed_tokens,
                num_new_tokens,
                self.mamba_block_size,
            )
        return num_new_tokens

    def _dp_prefill_pull_up(
        self,
        exchange: Callable[[int], int],
        pull_reqs: dict[str, tuple[Request, int]],
        scheduled_running_reqs: list[Request],
        num_scheduled_tokens: dict[str, int],
        req_to_new_blocks: dict[str, KVCacheBlocks],
        token_budget: int,
        input_budget: int,
        draft_slots: int,
        owner_left: list[float] | None = None,
        ctx_left: float | None = None,
    ) -> tuple[int, int, bool]:
        """Exchange this step's token count with the DP peers, then allocate the
        deferred running prefill chunks, pulled up toward the busiest rank's
        count. Returns the updated (token_budget, input_budget, drafts_needed).

        Under DSA-DP the exchanged quantity is the step's largest per-card DSA
        cost (the EP group waits for that card), and each owner card's chunks are
        pulled up toward it. With cost-sized chunks (``ctx_left``: the step's
        remaining cost budget) a chunk is pulled up only within that budget."""
        from vllm.models.kimi_k3.nvidia.ops import dsa_dp

        drafts_needed = False
        if owner_left is not None:
            cap = self._dsa_step_cap
            used = [cap - left for left in owner_left]
            busiest = exchange(int(max(used)), self.dp_prefill_demand(num_scheduled_tokens))
            room_o = [max(busiest - u, 0.0) for u in used]
            extra = 1 << 62
            if dsa_dp.PROF:
                dsa_dp.sched_stat(cap, used, busiest)
        elif self.pfcp is not None:
            # PFCP: the exchange also carries this rank's pool section; every
            # rank derives the same slice plan, then pulls up toward the
            # busiest rank's count including the CP slices.
            num_tokens = sum(num_scheduled_tokens.values())
            bal = (
                {"bal": self.time_cap_stats(num_scheduled_tokens)}
                if self.time_cap
                else {}
            )
            busiest, counts, cp_vec = exchange(
                num_tokens,
                self.dp_prefill_demand(num_scheduled_tokens),
                self._pfcp_section(),
                **bal,
            )
            cp_tokens, token_budget, input_budget, cp_cost = self._pfcp_apply(
                counts,
                cp_vec,
                scheduled_running_reqs,
                num_scheduled_tokens,
                req_to_new_blocks,
                token_budget,
                input_budget,
            )
            if ctx_left is not None:
                ctx_left -= cp_cost
            busiest = max(c + t for c, t in zip(counts, cp_tokens))
            extra = max(busiest - num_tokens - cp_tokens[self.pfcp.rank], 0)
            extra = min(extra, token_budget)
        else:
            num_tokens = sum(num_scheduled_tokens.values())
            bal = (
                {"bal": self.time_cap_stats(num_scheduled_tokens)}
                if self.time_cap
                else {}
            )
            extra = max(
                exchange(
                    num_tokens, self.dp_prefill_demand(num_scheduled_tokens), **bal
                )
                - num_tokens,
                0,
            )
        for request_id, (request, num_unclipped) in pull_reqs.items():
            if request_id not in num_scheduled_tokens:
                # Preempted later in the step (priority policy); its booking was
                # already returned.
                continue
            num_stock = num_scheduled_tokens[request_id]
            num_new_tokens = num_stock
            if extra > 0:
                want = num_stock + min(extra, num_unclipped - num_stock)
                if owner_left is not None:
                    o = getattr(request, "dsa_owner", 0)
                    ctx = request.num_computed_tokens
                    want = min(
                        want,
                        dsa_dp.max_tokens_for_cost(
                            dsa_dp.chunk_cost(num_stock, ctx) + room_o[o], ctx
                        ),
                    )
                if ctx_left is not None:
                    ctx = request.num_computed_tokens
                    want = min(
                        want,
                        max(
                            num_stock,
                            self._ctx_cost_tokens(
                                ctx_left + self._ctx_cost(num_stock, ctx), ctx, False
                            ),
                        ),
                    )
                # The stock clamps decide the pulled chunk too; both it and the
                # stock chunk are chunks the stock rules can produce.
                pulled = self._dp_pull_chunk(
                    request,
                    want,
                    num_stock + min(token_budget, input_budget),
                )
                num_new_tokens = max(pulled, num_stock)
                if owner_left is not None and num_new_tokens > num_stock:
                    room_o[o] -= dsa_dp.chunk_cost(
                        num_new_tokens, ctx
                    ) - dsa_dp.chunk_cost(num_stock, ctx)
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
                # Unreachable with _dp_pull_kv_headroom; like a stock allocation
                # failure, the request waits for a later step.
                logger.warning(
                    "DP prefill pull-up: no KV blocks for %s; it waits a step.",
                    request_id,
                )
                scheduled_running_reqs.remove(request)
                del num_scheduled_tokens[request_id]
                del req_to_new_blocks[request_id]
                token_budget += num_stock
                input_budget += num_stock + draft_slots
                continue
            req_to_new_blocks[request_id] = new_blocks
            num_scheduled_tokens[request_id] = num_new_tokens
            token_budget -= num_new_tokens - num_stock
            input_budget -= num_new_tokens - num_stock
            extra -= num_new_tokens - num_stock
            if ctx_left is not None:
                ctx = request.num_computed_tokens
                ctx_left -= self._ctx_cost(num_new_tokens, ctx) - self._ctx_cost(
                    num_stock, ctx
                )
            drafts_needed = drafts_needed or not self._drafts_unused(
                request, request.num_computed_tokens, num_new_tokens
            )
        return token_budget, input_budget, drafts_needed

    # -- PFCP (prefill context parallelism across DP ranks) --------------------
    def _pfcp_tokens_per_block(self) -> tuple[float, int]:
        """(KV tokens per shared-pool block a chunk consumes, margin blocks).

        Every token-proportional KV cache group holds its own blocks of the one
        shared pool: a group of block size b takes one pool block per b tokens,
        a slot-packed group (SlotBlockPool) one per b x slots_per_block. A chunk
        of T tokens therefore takes T x sum_g 1 / tokens_per_pool_block(g)
        blocks. Mamba groups take a fixed few blocks per request (running state,
        checkpoint / snapshot), not per token: they go to the margin, as do a
        partial block at each end of the chunk for every token group.

        (The former min(block_size) x free // groups mixed a
        slot-packed group's small block size with the 16384-token pool blocks of
        a hybrid Mamba layout and priced ~2.3K tokens of room on an empty cache;
        Mamba-aligned offers then rounded to 0 and the pooled prompts livelocked.)
        """
        from vllm.v1.core.single_type_kv_cache_manager import MambaManager

        mgrs = self.kv_cache_manager.coordinator.single_type_managers
        inv = 0.0
        margin = 0
        for m in mgrs:
            if isinstance(m, MambaManager):
                margin += 3
                continue
            tpb = m.block_size
            if isinstance(m.block_pool, SlotBlockPool):
                tpb *= m.block_pool.slots_per_block
            inv += 1.0 / max(tpb, 1)
            margin += 2
        if inv <= 0.0:
            return float(self.cache_config.block_size), margin
        return 1.0 / inv, margin

    def _pfcp_room(self) -> int:
        """KV tokens this rank can still allocate this step (helper slices or
        its own pooled chunks): free pool blocks less the watermark and a
        per-group margin, converted with the pool blocks a token costs over all
        KV cache groups (_pfcp_tokens_per_block), 10 % held back."""
        mgr = self.kv_cache_manager
        tpb, margin = self._pfcp_tokens_per_block()
        free = mgr.block_pool.get_num_free_blocks() - mgr.watermark_blocks - margin
        return max(int(free * tpb * 9 // 10), 0)

    def _pfcp_helper_room(self, room: int) -> int:
        """Helper room. Helper slices take temporary blocks for ctx + start + n
        tokens; blocks beyond the uncached free ones evict the LRU end of this
        rank's prefix cache. With ``prefill_cp_helper_no_evict`` the room is
        capped to the uncached free blocks (no eviction; CP then mostly
        declines once the cache is full)."""
        if not self.scheduler_config.prefill_cp_helper_no_evict:
            return room
        mgr = self.kv_cache_manager
        tpb, margin = self._pfcp_tokens_per_block()
        unc = mgr.block_pool.get_num_uncached_free_blocks()
        unc -= mgr.watermark_blocks + margin
        return min(room, max(int(unc * tpb * 9 // 10), 0))

    def _pfcp_section(self) -> list[int]:
        assert self.pfcp is not None
        room = self._pfcp_room()
        # One budget for both roles: a rank that owns pooled requests offers
        # what it can allocate for them and lends room to helpers only if it
        # offers nothing (conservative).
        return self.pfcp.section(
            self._pfcp_helper_room(room), room, lend_if_offering=False
        )

    def pfcp_idle_section(self) -> list[int]:
        """The section of a rank that does not schedule this step."""
        assert self.pfcp is not None
        self.pfcp.pool = []
        return self.pfcp.section(0, 0)

    def _pfcp_apply(
        self,
        counts: list[int],
        cp_vec: list[int],
        scheduled_running_reqs: list[Request],
        num_scheduled_tokens: dict[str, int],
        req_to_new_blocks: dict[str, KVCacheBlocks],
        token_budget: int,
        input_budget: int,
    ) -> tuple[list[int], int, int, float]:
        """Derive the step's CP plan and schedule this rank's part of it.
        Returns (cp tokens per rank, token_budget, input_budget, cost of this
        rank's slices in chunk_cost units (time cap; 0 otherwise))."""
        from vllm.v1.core.sched import pf_cp_plan as PP
        from vllm.v1.core.sched.pfcp import PfcpStepOutput

        assert self.pfcp is not None
        budget = self.max_num_scheduled_tokens
        if self._dp_step_token_cap is not None:
            budget = min(budget, self._dp_step_token_cap)
        free_cost = None
        c0 = 0
        if (
            self.time_cap
            and self._time_cap_step
            and self._step_cost_cap is not None
            and self._dp_cost_used is not None
        ):
            c0 = self._time_cap_c0
            free_cost = [self._step_cost_cap - u for u in self._dp_cost_used]
        plan = self.pfcp.plan(budget, counts, cp_vec, free_cost, c0)
        my_cost = 0.0
        if c0:
            for r in plan.reqs:
                for sl in r.slices:
                    if sl.rank == self.pfcp.rank:
                        my_cost += PP.chunk_cost(sl.tokens, r.ctx + sl.start, c0)
        if not plan.reqs:
            return self._pfcp_unoffered(
                list(plan.cp_tokens),
                scheduled_running_reqs,
                num_scheduled_tokens,
                req_to_new_blocks,
                token_budget,
                input_budget,
                my_cost,
                free_cost,
                c0,
            )
        out = PfcpStepOutput(plan)
        me = self.pfcp.rank
        for ri, r in enumerate(plan.reqs):
            for p, sl in enumerate(r.slices):
                if sl.rank != me:
                    continue
                if r.owner == me and not r.multi:
                    # Owner-only chunk (CP not worth it this step, or no slice
                    # plan fits): a stock local chunk within the planned
                    # tokens, with the running loop's clamps (Mamba split).
                    request = self.pfcp.pooled_request(r.slot)
                    assert request.num_computed_tokens == r.ctx
                    n = self._dp_pull_chunk(request, sl.tokens, sl.tokens)
                    new_blocks = None
                    if n > 0:
                        new_blocks = self.kv_cache_manager.allocate_slots(
                            request,
                            n,
                            num_lookahead_tokens=self.num_lookahead_tokens,
                        )
                    if new_blocks is None:
                        continue  # waits a step, like a stock allocation miss
                    req_to_new_blocks[request.request_id] = new_blocks
                    num_scheduled_tokens[request.request_id] = n
                    scheduled_running_reqs.append(request)
                    token_budget -= n
                    input_budget -= n
                    continue
                if r.owner == me:
                    request = self.pfcp.pooled_request(r.slot)
                    assert request.num_computed_tokens == r.ctx
                    new_blocks = self.kv_cache_manager.allocate_slots(
                        request,
                        r.tokens,
                        num_lookahead_tokens=self.num_lookahead_tokens,
                    )
                    if new_blocks is None:
                        # The plan is global: every rank already counts on
                        # this chunk. _pfcp_room bounds the offer, so this is
                        # a bookkeeping bug, not load.
                        raise RuntimeError(
                            f"PFCP: owner cannot allocate {r.tokens} tokens for "
                            f"{request.request_id}"
                        )
                    req_to_new_blocks[request.request_id] = new_blocks
                    num_scheduled_tokens[request.request_id] = sl.tokens
                    scheduled_running_reqs.append(request)
                    out.owner[request.request_id] = (ri, sl.start, r.tokens)
                    self.pfcp.stats["cp_tokens"] += r.tokens
                else:
                    helper = self._pfcp_helper_request(r, sl)
                    new_blocks = self.kv_cache_manager.allocate_slots(
                        helper, r.ctx + sl.start + sl.tokens, delay_cache_blocks=True
                    )
                    if new_blocks is None:
                        raise RuntimeError(
                            f"PFCP: helper cannot allocate "
                            f"{r.ctx + sl.start + sl.tokens} tokens for "
                            f"{helper.request_id}"
                        )
                    helper.num_computed_tokens = r.ctx + sl.start
                    req_to_new_blocks[helper.request_id] = new_blocks
                    num_scheduled_tokens[helper.request_id] = sl.tokens
                    self._pfcp_new.append(helper)
                    self.pfcp.inflight_helpers[helper.request_id] = helper
                    out.helpers[helper.request_id] = (ri, p)
                    self.pfcp.stats["helper_tokens"] += sl.tokens
                token_budget -= sl.tokens
                input_budget -= sl.tokens
        self._pfcp_out = out
        return self._pfcp_unoffered(
            list(plan.cp_tokens),
            scheduled_running_reqs,
            num_scheduled_tokens,
            req_to_new_blocks,
            max(token_budget, 0),
            max(input_budget, 0),
            my_cost,
            free_cost,
            c0,
        )

    def _pfcp_unoffered(
        self,
        cp_tokens: list[int],
        scheduled_running_reqs: list[Request],
        num_scheduled_tokens: dict[str, int],
        req_to_new_blocks: dict[str, KVCacheBlocks],
        token_budget: int,
        input_budget: int,
        my_cost: float = 0.0,
        free_cost: list[float] | None = None,
        c0: int = 0,
    ) -> tuple[list[int], int, int, float]:
        """Progress guarantee: a pooled request whose section
        offer was 0 (its chunk does not fit the KV room at the Mamba block
        alignment, or nothing fits) is absent from the exchange, so no plan can
        schedule it, while the running loop skipped it as pooled. It runs a
        stock local chunk here instead, in this rank's leftover budget (after
        its short prompts, as pool ordering intends), with the running loop's
        clamps and a stock allocation (a miss waits a step, like the running
        loop). Under the time cap (rtpf merge) the chunk also fits this rank's
        free step cost and its cost is booked in my_cost. Only this rank's token count grows: no CP collective is
        involved, and the pull-up below sees the tokens through cp_tokens."""
        from vllm.v1.core.sched import pf_cp_plan as PP

        assert self.pfcp is not None
        me = self.pfcp.rank
        offers = self.pfcp._offers
        for slot, request in enumerate(self.pfcp.pool):
            if slot < len(offers) and offers[slot] > 0:
                continue
            if request.request_id in num_scheduled_tokens:
                continue
            room = min(token_budget, input_budget)
            if c0 and free_cost is not None:
                cost_room = PP.cost_tokens(
                    free_cost[me] - my_cost, request.num_computed_tokens, c0
                )
                if cp_tokens[me] == 0 and not any(num_scheduled_tokens.values()):
                    # Nothing else runs on this rank this step (e.g. every
                    # running prompt is pooled): the running loop's first-chunk
                    # guarantee applies, up to the next Mamba block end, or the
                    # rank schedules 0 tokens step after step (DEP12 stall).
                    cost_room = max(
                        cost_room,
                        self._ctx_cost_tokens(0.0, request.num_computed_tokens, True),
                    )
                room = min(room, cost_room)
            if room <= 0:
                break
            n = self._dp_pull_chunk(
                request, request.num_prompt_tokens - request.num_computed_tokens, room
            )
            if n <= 0:
                continue
            new_blocks = self.kv_cache_manager.allocate_slots(
                request, n, num_lookahead_tokens=self.num_lookahead_tokens
            )
            if new_blocks is None:
                continue
            req_to_new_blocks[request.request_id] = new_blocks
            num_scheduled_tokens[request.request_id] = n
            scheduled_running_reqs.append(request)
            token_budget -= n
            input_budget -= n
            cp_tokens[me] += n
            if c0:
                my_cost += PP.chunk_cost(n, request.num_computed_tokens, c0)
            self.pfcp.stats["unoffered_tokens"] = (
                self.pfcp.stats.get("unoffered_tokens", 0) + n
            )
        return cp_tokens, token_budget, input_budget, my_cost

    def _pfcp_helper_request(self, r, sl) -> Request:
        """A pseudo request for a helper slice: placeholder prompt ids (the
        runner takes the owner's ids on device), one more prompt token than the
        slice ends at so it never samples, a cache salt of its own so its
        blocks never match a real prompt."""
        from vllm.sampling_params import SamplingParams
        from vllm.v1.core.sched.pf_cp_plan import pseudo_request_id

        n = r.ctx + sl.start + sl.tokens + 1
        return Request(
            request_id=pseudo_request_id(r.owner, r.slot)
            + f"-{self.current_step}",
            prompt_token_ids=[0] * n,
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            cache_salt=f"pfcp-{r.owner}-{r.slot}-{self.current_step}",
        )

    def _pfcp_release(self, scheduler_output: SchedulerOutput) -> None:
        """Free a step's helper pseudo requests once its output arrived."""
        out = getattr(scheduler_output, "pfcp", None)
        if out is None or self.pfcp is None:
            return
        for rid in out.helpers:
            req = self.pfcp.inflight_helpers.pop(rid, None)
            if req is not None:
                self.kv_cache_manager.free(req)
                self.finished_req_ids.add(rid)

    def get_kv_cache_usage(self) -> float:
        """Returns the fraction of the KV cache currently in use (0.0-1.0)."""
        return self.kv_cache_manager.usage

    def has_request(self, request_id: str) -> bool:
        return request_id in self.requests

    def _dsa_owner_decodes(self) -> list[int] | None:
        """DSA-DP: running requests that decode here per owner card, then the cap
        per card, max_num_seqs / tp (a DEP rank's share). Decode steps pad every
        card's segment to the busiest owner, and their full CUDA graphs hold at
        most max_num_seqs requests."""
        tp = self._dsa_dp_tp()
        if not tp:
            return None
        counts = [0] * tp + [max(1, self.max_num_running_reqs // tp)]
        for r in self.running:
            if _decodes_here(r):
                counts[getattr(r, "dsa_owner", 0)] += 1
        return counts

    def _dsa_dp_tp(self) -> int:
        """TP size when DSA-DP is on (models/kimi_k3/nvidia/ops/dsa_dp.py), else 0."""
        from vllm.models.kimi_k3.nvidia.ops import dsa_dp

        pc = self.vllm_config.parallel_config
        if (
            dsa_dp.ENABLED
            and pc.tensor_parallel_size > 1
            and pc.decode_context_parallel_size == 1
        ):
            return pc.tensor_parallel_size
        return 0

    def _dsa_owner_budgets(self, token_budget: int) -> list[float] | None:
        """DSA-DP: per-owner DSA cost budgets of this step, or None.

        A step waits for the owner card with the most DSA work, and that work grows
        with context (the indexer scores every cached token). Every owner gets the
        same cost cap T, the largest one whose greedy fill of the owners' queued
        chunks still fits the token budget: the step is filled and the busiest
        card does as little DSA work as that fill allows.
        """
        from vllm.models.kimi_k3.nvidia.ops import dsa_dp

        tp = self._dsa_dp_tp()
        if not tp:
            return None
        thr = (
            dsa_dp.CHUNK
            if self.scheduler_config.long_prefill_token_threshold
            else token_budget
        )
        work: list[list[tuple[int, int]]] = [[] for _ in range(tp)]
        for r in itertools.chain(self.running, self.kv_holding_waiting, self.waiting):
            o = getattr(r, "dsa_owner", 0)
            if len(work[o]) >= 24 or _loads_remote_kv(r):
                continue
            rem = (
                r.num_tokens_with_spec
                + r.num_output_placeholders
                - r.num_computed_tokens
            )
            if rem > 0:
                work[o].append((rem, r.num_computed_tokens))

        def fill(cap: float) -> int:
            total = 0
            for w in work:
                left = cap
                for rem, ctx in w:
                    n = self._dsa_cut(left, ctx, min(rem, thr), rem)
                    if n <= 0:
                        continue
                    total += n
                    left -= dsa_dp.chunk_cost(n, ctx)
            return total

        lo, hi = (
            0.0,
            dsa_dp.chunk_cost(
                token_budget, max((ctx for w in work for _, ctx in w), default=0)
            ),
        )
        if fill(hi) > token_budget:
            for _ in range(16):
                mid = (lo + hi) / 2
                if fill(mid) <= token_budget:
                    lo = mid
                else:
                    hi = mid
            hi = lo
        self._dsa_step_cap = hi
        self._dsa_step_has_prompt = False
        left = [hi] * tp
        # A running prompt that yielded its owner's share last step goes first:
        # its chunk comes out of that share before any other request's.
        self._dsa_prepaid = set()
        for r in self.running:
            if (
                getattr(r, "dsa_yield_step", -1) == self.current_step - 1
                and r.num_computed_tokens < r.num_prompt_tokens
            ):
                rem = r.num_prompt_tokens - r.num_computed_tokens
                left[getattr(r, "dsa_owner", 0)] -= dsa_dp.chunk_cost(
                    min(rem, thr), r.num_computed_tokens
                )
                self._dsa_prepaid.add(r.request_id)
        return left

    def _dsa_owner_take(
        self,
        owner_left: list[float],
        request: Request,
        ctx: int,
        num_new_tokens: int,
        rem: int | None = None,
    ) -> int:
        """Tokens (at most ``num_new_tokens``) of the request's ``rem`` remaining
        ones (default ``num_new_tokens``) that fit its owner's share.

        The shares only balance the owners: until the step holds a prompt chunk,
        a chunk is taken whole (within the step's token budget) whatever its
        owner's share, so the step never stalls on an estimate of the shares."""
        o = getattr(request, "dsa_owner", 0)
        if request.request_id in self._dsa_prepaid:
            return num_new_tokens
        rem = num_new_tokens if rem is None else rem
        n = self._dsa_cut(owner_left[o], ctx, num_new_tokens, rem)
        if n <= 0 and not self._dsa_step_has_prompt:
            n = self._dsa_cut(None, ctx, num_new_tokens, rem)
        if n <= 0 and request.status == RequestStatus.RUNNING:
            request.dsa_yield_step = self.current_step
        return n

    def _dsa_cut(self, left: float | None, ctx: int, want: int, rem: int) -> int:
        """Tokens of a chunk (at most ``want`` of ``rem`` remaining) that fit an
        owner's remaining DSA cost ``left`` (None: no cost bound). Prompt chunks
        other than the last end on Mamba blocks: a cost cut goes to the nearest
        block end (not the one below), so an owner lands within half a block of
        its cap."""
        from vllm.models.kimi_k3.nvidia.ops import dsa_dp

        n = want if left is None else min(want, dsa_dp.max_tokens_for_cost(left, ctx))
        if n < want and self.need_mamba_block_aligned_split:
            bs = self.cache_config.block_size
            up = -(-(ctx + n) // bs) * bs - ctx
            if up - n <= bs // 2 and up <= want:
                n = up
        if n < rem and self.need_mamba_block_aligned_split:
            bs = self.cache_config.block_size
            n = max(0, (ctx + n) // bs * bs - ctx)
        return n

    def _ctx_cost(self, num_tokens: int, ctx: int) -> float:
        """Cost in token units of ``num_tokens`` tokens after ``ctx`` computed
        ones (SchedulerConfig.prefill_context_cost_c0)."""
        return num_tokens * (1.0 + (ctx + 0.5 * num_tokens) / self.ctx_cost_c0)

    def _ctx_cost_tokens(self, cost_left: float, ctx: int, first: bool) -> int:
        """Most tokens after ``ctx`` computed ones that fit ``cost_left``; for
        the step's first request at least the tokens that reach the next chunk
        end the Mamba alignment keeps, so every step makes progress.

        A first chunk that stops short of the next Mamba block end is aligned
        down to 0 tokens by ``_mamba_block_aligned_split``. At long contexts one
        block costs more than the time cap's step budget, so with only "at least
        one token" every DP rank whose first runnable request is such a prompt
        scheduled nothing, step after step (seen as a DEP12 replay stall)."""
        a = 0.5 / self.ctx_cost_c0
        b = 1.0 + ctx / self.ctx_cost_c0
        n = int((math.sqrt(b * b + 4 * a * max(cost_left, 0.0)) - b) / (2 * a))
        if not first:
            return max(n, 0)
        n = max(n, 1)
        if getattr(self, "need_mamba_block_aligned_split", False):
            bs = self.mamba_block_size
            n = max(n, bs - ctx % bs)
        return n

    def _dsa_owner_charge(
        self, owner_left: list[float], request: Request, ctx: int, num_new_tokens: int
    ) -> None:
        from vllm.models.kimi_k3.nvidia.ops import dsa_dp

        if num_new_tokens > 0 and ctx < request.num_prompt_tokens:
            self._dsa_step_has_prompt = True
        if request.request_id in self._dsa_prepaid:
            return
        owner_left[getattr(request, "dsa_owner", 0)] -= dsa_dp.chunk_cost(
            num_new_tokens, ctx
        )

    def _dsa_region_victims(self, request: Request) -> list[Request]:
        """Preemption candidates (in running order) after ``request`` failed to
        allocate: all running requests, or under DSA-DP with a full DSA region
        the running requests of that owner (``request`` is one of them)."""
        owner = self.kv_cache_manager.dsa_region_full_owner
        if owner is None:
            return self.running
        return [r for r in self.running if getattr(r, "dsa_owner", 0) == owner]

    def _dsa_local_hit_tokens(self, request: Request) -> int:
        """Local prefix-cache hit of the request's current (salted) hashes."""
        self.kv_cache_manager.dsa_bind(request)
        _, n, _ = self.kv_cache_manager.coordinator.find_longest_cache_hit(
            request.block_hashes, max(request.num_prompt_tokens - 1, 0)
        )
        return n

    def _assign_dsa_owner(self, request: Request) -> None:
        """DSA-DP (models/kimi_k3/nvidia/ops/dsa_dp.py): pick the owner card of the
        request in its TP group and salt its prefix-cache hashes with it, so it only
        reuses KV its owner wrote. A request whose prefix sits in some card's local
        cache (a long one: at least 32K tokens or half the prompt) goes to that card;
        any other goes to the card with the least queued DSA work."""
        from vllm.models.kimi_k3.nvidia.ops import dsa_dp

        tp = self._dsa_dp_tp()
        if not tp:
            return
        if self._dsa_load is not None:
            self._assign_dsa_owner_by_prefix(request, tp)
            return
        base_salt = request.cache_salt or ""
        owner, best = -1, 0
        sid = getattr(request, "session_id", None)
        if sid:
            owner = dsa_dp.owner_of(sid, tp)
            dsa_dp.count_admission(True)
            request.dsa_owner = owner
            request.cache_salt = f"{base_salt}|dsadp{owner}"
            request.block_hashes = []
            request.update_block_hashes()
            self.kv_cache_manager.dsa_bind(request)
            return
        if self.kv_cache_manager.enable_caching:
            for o in range(tp):
                request.cache_salt = f"{base_salt}|dsadp{o}"
                request.block_hashes = []
                request.update_block_hashes()
                request.dsa_owner = o
                hit = self._dsa_local_hit_tokens(request)
                if hit > best:
                    owner, best = o, hit
        if owner < 0 or best < min(32768, request.num_prompt_tokens // 2):
            load = [0.0] * tp
            for r in self.requests.values():
                rem = r.num_prompt_tokens - r.num_computed_tokens
                if rem > 0:
                    load[getattr(r, "dsa_owner", 0)] += dsa_dp.chunk_cost(
                        rem, r.num_computed_tokens
                    )
            owner = min(range(tp), key=load.__getitem__)
            dsa_dp.count_admission(False)
        else:
            dsa_dp.count_admission(True)
        request.dsa_owner = owner
        request.cache_salt = f"{base_salt}|dsadp{owner}"
        request.block_hashes = []
        request.update_block_hashes()
        self.kv_cache_manager.dsa_bind(request)

    def _assign_dsa_owner_by_prefix(self, request: Request, tp: int) -> None:
        """``dsa_dp.PREFIX_OWNER`` (per-card DSA regions): DEP-like
        owner choice. DSA KV does not depend on the card holding it, so the hashes
        are not salted and Mooncake keys are owner-independent: any owner reuses a
        prefix through the shared store. The owner is the card with the least
        queued DSA prompt cost (``_dsa_load``), then the fewest live requests; a
        GPU prefix hit does not pull a request onto a card (AgentX sessions share
        prefixes, which would pile them onto one card)."""
        params = request.kv_transfer_params or {}
        remote = params.get("remote_dsa_owner")
        load = self._dsa_load
        assert load is not None
        # Live requests break ties: on a decode engine (P/D) every prompt cost is
        # 0 once its KV is loaded, and decode steps pad every card to the busiest
        # owner's request count.
        live = self._dsa_live
        if remote is not None:
            # P/D: only the card paired with the prefiller's owner pulls its DSA KV.
            owner = int(remote) * tp // int(params.get("tp_size", tp))
        else:
            # Equal cards (e.g. an idle prefiller) take turns, not card 0 first.
            start = sum(self._dsa_admits)
            owner = min(range(tp), key=lambda o: (load[o], live[o], (o - start) % tp))
        admits = self._dsa_admits
        admits[owner] += 1
        if sum(admits) % 500 == 0:
            logger.info(
                "DSA-DP owner: admissions per card %s, queued DSA cost per card %s",
                admits,
                load,
            )
        request.dsa_owner = owner
        self.kv_cache_manager.dsa_bind(request)
        self._dsa_load_update(request)

    def _dsa_load_update(self, request: Request) -> None:
        """Re-book ``request``'s queued DSA prompt cost (the cost of its
        remaining prompt, 0 once finished) in its owner's ``_dsa_load``."""
        from vllm.models.kimi_k3.nvidia.ops import dsa_dp

        rem = request.num_prompt_tokens - request.num_computed_tokens
        cost = (
            0
            if rem <= 0 or request.is_finished()
            else int(dsa_dp.chunk_cost(rem, request.num_computed_tokens))
        )
        old = getattr(request, "dsa_load", 0)
        if cost != old:
            assert self._dsa_load is not None
            self._dsa_load[request.dsa_owner] += cost - old
            request.dsa_load = cost
        live = 0 if request.is_finished() else 1
        if live != getattr(request, "dsa_live", 0):
            self._dsa_live[request.dsa_owner] += live - getattr(request, "dsa_live", 0)
            request.dsa_live = live

    def add_request(self, request: Request) -> None:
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
            self._assign_dsa_owner(request)
            self._enqueue_waiting_request(request)
            self.requests[request.request_id] = request
            self.kv_cache_manager.prepare_conversation_turn(request)
            if self.spec_decode_metrics_level != "none":
                request.spec_decode_metrics = RequestSpecDecodeMetrics.new(
                    self.num_spec_tokens
                )
            if self.connector is not None:
                self.connector.on_new_request(request)
                kv_transfer_params = request.kv_transfer_params
                if kv_transfer_params and kv_transfer_params.get("do_remote_prefill"):
                    # Count P/D requests on arrival: connector matching is
                    # skipped while all run slots are taken.
                    self._set_kv_fetch_stage(request, KV_FETCH_WAITING_TO_START)
            if self.log_stats:
                request.record_event(EngineCoreEventType.QUEUED)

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

        return valid_requests

    # Service floor of the HRRN ratio: any admission costs about one chunk.
    _HRRN_MIN_SERVICE_TOKENS = 512

    def _k31_spf_key(self, r: Request) -> tuple[int, float, float]:
        """K31_PREFILL_SPF: admission rank, smaller first.

        Past the token guard: (0, arrival); otherwise (1, remaining non-hit
        prompt tokens, arrival)."""
        mark = self._k31_spf_mark.setdefault(r.request_id, self._k31_spf_proc)
        if self._k31_spf_proc - mark >= _K31_PREFILL_SPF_GUARD_TOKENS:
            return (0, r.arrival_time, 0.0)
        if self._holds_kv_blocks(r):
            left = r.num_tokens - r.num_computed_tokens
        else:
            hit = (
                self.connector.peek_external_hit(r)
                if self.connector is not None
                else None
            )
            if hit is not None:
                self._hrrn_hits[r.request_id] = hit
            else:
                hit = self._hrrn_hits.get(r.request_id, 0)
            left = r.num_tokens - max(r.num_computed_tokens, hit)
        return (1, float(max(left, 1)), r.arrival_time)

    def _k31_spf_order(self) -> None:
        """K31_PREFILL_SPF: sort waiting and kv_holding_waiting by _k31_spf_key.

        Every request gets its guard mark on its first ranking."""
        for queue in (self.waiting, self.kv_holding_waiting):
            if not isinstance(queue, FCFSRequestQueue) or not queue:
                continue
            ordered = sorted(queue, key=self._k31_spf_key)
            queue.clear()
            queue.extend(ordered)

    def _k31_spf_pick(self, request_queue):
        """K31_PREFILL_SPF: admit from whichever of kv_holding_waiting / waiting
        has the head that ranks first.

        Without SPF kv_holding_waiting always goes first; PAUSED_NEW keeps
        kv-holding requests only."""
        if (
            request_queue is self.kv_holding_waiting
            and request_queue
            and self.waiting
            and self._pause_state == PauseState.UNPAUSED
            and self._k31_spf_key(self.waiting.peek_request())
            < self._k31_spf_key(request_queue.peek_request())
        ):
            return self.waiting
        return request_queue

    def _k31_num_blocked_waiting(self) -> int:
        """K31_LPT_COMPUTABLE: waiting requests no step can compute yet (an
        async KV lookup in flight, or a connector load not finished)."""
        n = 0
        finished = self.finished_recving_kv_req_ids
        for r in self.kv_holding_waiting:
            if (
                r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                and r.request_id not in finished
            ):
                n += 1
        connector = self.connector
        in_flight = (
            getattr(connector, "lookup_in_flight", None)
            if connector is not None
            else None
        )
        if in_flight is not None:
            for r in self.waiting:
                if in_flight(r):
                    n += 1
        return n

    def _hrrn_order_waiting(self) -> None:
        """Order the waiting queue by HRRN (SchedulerConfig.prefill_hrrn):
        highest wait / uncached work first (the response ratio
        (wait + service) / service is monotonic in it), arrival order among
        ties; requests past ``prefill_hrrn_max_wait_s`` lead in arrival order,
        which bounds the wait of long prefills."""
        waiting = self.waiting
        if len(waiting) < 2 or not isinstance(waiting, FCFSRequestQueue):
            return
        now = time.time()
        max_wait = self.scheduler_config.prefill_hrrn_max_wait_s
        hits = self._hrrn_hits

        def key(r: Request) -> tuple[int, float, float]:
            wait = max(0.0, now - r.arrival_time)
            if wait >= max_wait:
                return (0, r.arrival_time, 0.0)
            hit = (
                self.connector.peek_external_hit(r)
                if self.connector is not None
                else None
            )
            if hit is not None:
                hits[r.request_id] = hit
            else:
                hit = hits.get(r.request_id, 0)
            left = r.num_tokens - max(r.num_computed_tokens, hit)
            return (
                1,
                -wait / max(left, self._HRRN_MIN_SERVICE_TOKENS),
                r.arrival_time,
            )

        ordered = sorted(waiting, key=key)
        waiting.clear()
        waiting.extend(ordered)

    def _small_first_long(self, request: Request) -> bool:
        """Whether a running request is a long prompt for small-first
        scheduling: a prompt chunk (no drafts, no encoder inputs) with more
        than ``prefill_small_first_tokens`` prompt tokens left."""
        return (
            request.num_prompt_tokens - request.num_computed_tokens
            > self.small_first_tokens
            and not request.spec_token_ids
            and not request.has_encoder_inputs
        )

    def _small_first_is_due(self, request: Request, now: float) -> bool:
        cfg = self.scheduler_config
        if now - request.arrival_time >= cfg.prefill_small_first_max_wait_s:
            return True
        max_steps = cfg.prefill_small_first_max_defer_steps
        return (
            max_steps > 0
            and self._small_first_cut_steps.get(request.request_id, 0) >= max_steps
        )

    def _small_first_due_running(self) -> Request | None:
        """The oldest running long prompt that is due (anti-starvation): it is
        scheduled in its running-queue place this step. At most one per step,
        so an overloaded engine does not fall back to FCFS for every long
        prompt at once."""
        now = time.time()
        due = [
            r
            for r in self.running
            if self._small_first_long(r) and self._small_first_is_due(r, now)
        ]
        return min(due, key=lambda r: r.arrival_time) if due else None

    def _small_first_order_waiting(self) -> None:
        """Small-first without HRRN: stable order of the waiting queue with
        requests of at most ``prefill_small_first_tokens`` uncached prompt
        tokens (the KV connector's peeked hit counts as cached) and due
        requests first."""
        waiting = self.waiting
        if len(waiting) < 2 or not isinstance(waiting, FCFSRequestQueue):
            return
        now = time.time()
        hits = self._hrrn_hits

        def deferred(r: Request) -> bool:
            hit = (
                self.connector.peek_external_hit(r)
                if self.connector is not None
                else None
            )
            if hit is not None:
                hits[r.request_id] = hit
            else:
                hit = hits.get(r.request_id, 0)
            left = r.num_tokens - max(r.num_computed_tokens, hit)
            return left > self.small_first_tokens and not self._small_first_is_due(
                r, now
            )

        ordered = sorted(waiting, key=deferred)
        waiting.clear()
        waiting.extend(ordered)

    def _small_first_fill(
        self,
        later: list[tuple[Request, int, float | None]],
        scheduled_running_reqs: list[Request],
        num_scheduled_tokens: dict[str, int],
        req_to_new_blocks: dict[str, KVCacheBlocks],
        dp_pull_reqs: dict[str, tuple[Request, int]],
        token_budget: int,
        input_budget: int,
        ctx_left: float | None,
        draft_slots: int,
        long_prefill_token_threshold: int,
        defer_dp_pull: bool,
    ) -> tuple[int, int, float | None, bool, bool]:
        """Schedule the long prompts the running loop skipped (small-first)
        with the budget left after the waiting queue, in running order, with
        the running loop's chunk rules (long-prefill threshold, cost budget,
        Mamba alignment, prefill lookahead) and its DP pull-up booking. No
        preemption: a chunk whose KV slots do not fit waits a step. Returns
        (token_budget, input_budget, ctx_left, prefill_scheduled,
        drafts_needed)."""
        prefill_scheduled = drafts_needed = False
        for request, budget_then, ctx_then in later:
            if request.status != RequestStatus.RUNNING or (
                request.request_id in num_scheduled_tokens
            ):
                continue  # preempted later in the step
            ctx = request.num_computed_tokens
            num_unclipped = (
                request.num_tokens_with_spec + request.num_output_placeholders - ctx
            )
            num_stock = num_unclipped
            if 0 < long_prefill_token_threshold < num_stock:
                num_stock = long_prefill_token_threshold

            def chunk(n: int, tokens: int, cost: float | None, room: int) -> int:
                n = min(n, tokens, room)
                if cost is not None:
                    n = min(
                        n, self._ctx_cost_tokens(cost, ctx, not num_scheduled_tokens)
                    )
                return self._dp_pull_chunk(request, n, tokens) if n > 0 else 0

            num_new_tokens = chunk(
                num_stock, token_budget, ctx_left, input_budget - draft_slots
            )
            # Its chunk in running order (the budgets when it was skipped).
            if num_new_tokens < chunk(num_stock, budget_then, ctx_then, budget_then):
                rid = request.request_id
                self._small_first_cut_steps[rid] = (
                    self._small_first_cut_steps.get(rid, 0) + 1
                )
            if num_new_tokens <= 0:
                continue
            request_id = request.request_id
            if defer_dp_pull and num_unclipped > long_prefill_token_threshold:
                # DP prefill pull-up booking, as in the running loop.
                req_to_new_blocks[request_id] = (
                    self.kv_cache_manager.empty_kv_cache_blocks
                )
                dp_pull_reqs[request_id] = (request, num_unclipped)
            else:
                new_blocks = self.kv_cache_manager.allocate_slots(
                    request,
                    num_new_tokens,
                    num_lookahead_tokens=self.num_lookahead_tokens,
                )
                if new_blocks is None:
                    continue
                req_to_new_blocks[request_id] = new_blocks
            scheduled_running_reqs.append(request)
            prefill_scheduled |= request.is_prefill_chunk
            num_scheduled_tokens[request_id] = num_new_tokens
            token_budget -= num_new_tokens
            input_budget -= num_new_tokens + draft_slots
            if ctx_left is not None:
                ctx_left -= self._ctx_cost(num_new_tokens, ctx)
            drafts_needed = drafts_needed or not self._drafts_unused(
                request, ctx, num_new_tokens
            )
        return token_budget, input_budget, ctx_left, prefill_scheduled, drafts_needed

    def _free_request(
        self, request: Request, delay_free_blocks: bool = False
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        assert request.is_finished()
        if request.request_id in self._same_step_loads:
            self._same_step_loads.discard(request.request_id)
            # Its step's output still lists the load in finished_recving.
            self._same_step_landed.add(request.request_id)

        if self.aux_output_connector is not None:
            self.aux_output_connector.request_finished(request)
        if self._dsa_load is not None:
            self._dsa_load_update(request)
        self._inflight_prefills.discard(request)
        self._load_ahead.discard(request)
        self.kv_cache_manager.finish_conversation_turn(request)
        self._connector_lookup_pending_since.pop(request.request_id, None)
        self._connector_lookup_timed_out.discard(request.request_id)
        self._hrrn_hits.pop(request.request_id, None)
        self._k31_spf_mark.pop(request.request_id, None)
        self._small_first_cut_steps.pop(request.request_id, None)
        self._remote_kv_wait_since.pop(request.request_id, None)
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

        delay_free_blocks |= connector_delay_free_blocks
        if not delay_free_blocks:
            self._free_blocks(request)

        return kv_xfer_params, ec_xfer_params

    def _free_blocks(self, request: Request):
        assert request.is_finished()
        self._free_request_blocks(request)
        del self.requests[request.request_id]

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
            if self.defer_block_free:
                # Its last step has been processed: no GPU user is left.
                with BLOCK_FREE_CLOCK.fenced():
                    self.kv_cache_manager.free(request)
            else:
                self.kv_cache_manager.free(request)
            return
        blocks = self.kv_cache_manager.pop_blocks_for_free(request)
        if blocks:
            self.deferred_frees.append((self.sched_step_seq, blocks))

    def _free_cow_retained_blocks(
        self, blocks: list[KVCacheBlock], fence_seq: int
    ) -> None:
        """Release CoW copy retentions, deferring their return to the block
        pool while the step that runs the copy may still be in flight.
        """
        if not self.defer_block_free:
            self.kv_cache_manager.block_pool.free_blocks(blocks)
            return
        if fence_seq <= self.processed_step_seq:
            with BLOCK_FREE_CLOCK.fenced():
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
            with BLOCK_FREE_CLOCK.fenced():
                self.kv_cache_manager.block_pool.free_blocks(reversed(blocks))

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
            or (self.connector is not None and self.connector.has_pending_push_work())
            or (
                self.ec_connector is not None
                and self.ec_connector.has_pending_push_work()
            )
            # PFCP: while the DP engines run, an idle rank still schedules (it
            # may host helper slices), and in-flight helpers need their output.
            or (
                self.pfcp is not None
                and (self.pfcp.helper_ready or bool(self.pfcp.inflight_helpers))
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

            # Clear scheduled request ids cache. Since we are forcing preemption
            # + resumption in the same step, we must act as if these requests were
            # not scheduled in the prior step. They will be flushed from the
            # persistent batch in the model runner.
            self.prev_step_scheduled_req_ids.clear()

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
            self.aux_output_connector.reset()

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
        # A connector reset may drop kept lookups (Mooncake store drops all of
        # them, even when the reset RPC fails): restart the bounded lookup wait
        # of every waiting request from its next, fresh lookup.
        self._connector_lookup_pending_since.clear()
        self._connector_lookup_timed_out.clear()
        if reset_ok is False:
            return False

        if self.log_stats:
            assert self.connector_prefix_cache_stats is not None
            self.connector_prefix_cache_stats.reset = True

        return True

    def reset_encoder_cache(self) -> None:
        """Reset the encoder cache to invalidate all cached encoder outputs.

        This should be called when model weights are updated to ensure
        stale vision embeddings are not reused.
        """
        self.encoder_cache_manager.reset()

    def make_stats(
        self,
        spec_decoding_stats: SpecDecodingStats | None = None,
        kv_connector_stats: KVConnectorStats | None = None,
        cudagraph_stats: CUDAGraphStat | None = None,
        perf_stats: PerfStats | None = None,
        ec_connector_stats: ECConnectorStats | None = None,
    ) -> SchedulerStats | None:
        if not self.log_stats:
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
        return SchedulerStats(
            num_running_reqs=num_running,
            num_waiting_reqs=num_waiting - num_deferred,
            num_skipped_waiting_reqs=num_deferred,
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
        )

    def make_spec_decoding_stats(
        self,
        spec_decoding_stats: SpecDecodingStats | None,
        num_draft_tokens: int,
        num_accepted_tokens: int,
        num_invalid_spec_tokens: dict[str, int] | None,
        request_id: str,
    ) -> SpecDecodingStats | None:
        if not self.log_stats or not num_draft_tokens:
            return None
        if spec_decoding_stats is None:
            spec_decoding_stats = SpecDecodingStats.new(self.num_spec_tokens)
        if num_invalid_spec_tokens:
            num_draft_tokens -= num_invalid_spec_tokens.get(request_id, 0)
        spec_decoding_stats.observe_draft(
            num_draft_tokens=num_draft_tokens, num_accepted_tokens=num_accepted_tokens
        )
        return spec_decoding_stats

    def shutdown(self) -> None:
        logger.debug_once("[shutdown] Scheduler: start")
        if self.kv_event_publisher:
            self.kv_event_publisher.shutdown()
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
        return self.kv_event_publisher.get_publisher_config()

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
        if (
            kv_xfer_params
            and self.block_hash_fn is not None
            and kv_xfer_params.get("do_remote_prefill")
        ):
            # Hand the consumer this request's prompt block hashes, so it adopts
            # them (after verifying) instead of hashing the prompt again.
            kv_xfer_params = {
                **kv_xfer_params,
                **export_block_hashes(
                    request, self.hash_block_size, self.block_hash_fn
                ),
            }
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
            # DSA-DP: a reservation in the shared pool; the request's own DSA
            # region is checked when it allocates.
            check_dsa_region=False,
        )

    def set_kv_fetch_log(
        self, log: Callable[[Request, str | None], None] | None
    ) -> None:
        """Observer of KV connector fetch stage changes (per-iteration log only;
        it does not change scheduling)."""
        self._kv_fetch_log = log

    def _set_kv_fetch_stage(self, request: Request, stage: str | None) -> None:
        if self._kv_fetch_log is not None:
            self._kv_fetch_log(request, stage)
        kv_fetch_stages = self._kv_fetch_stages
        if kv_fetch_stages is not None:
            prev_stage = kv_fetch_stages.pop(request, None)
            if prev_stage is not None:
                self._kv_fetch_counts[prev_stage] -= 1
            if stage is not None:
                kv_fetch_stages[request] = stage
                self._kv_fetch_counts[stage] += 1

    def _dsa_region_load_fits(self, request: Request) -> bool:
        """DSA-DP: whether ``request``'s owner region holds its whole sequence on
        top of what the owner's in-flight loads still need. An async load that
        is admitted into a region it cannot finish in would hold its blocks
        while waiting for blocks that only another (equally stuck) load frees."""
        coordinator = self.kv_cache_manager.coordinator
        regions = coordinator.dsa_regions
        owner = getattr(request, "dsa_owner", 0)
        need = 0
        others = (req for req in self._inflight_prefills if req is not request)
        for req in itertools.chain((request,), others):
            if req is request or getattr(req, "dsa_owner", 0) == owner:
                self._request_remaining_blocks(req)
                need += coordinator.last_num_region_blocks
        return need <= regions.get_num_free_blocks_of(owner)

    def _inflight_prefill_reserved_blocks(self, exclude: Request | None = None) -> int:
        """Num blocks in-flight prefills other than ``exclude`` still need to
        finish (their reservation)."""
        return sum(
            self._request_remaining_blocks(req)
            for req in self._inflight_prefills
            if req is not exclude
        )

    def _release_loaded_for_liveness(
        self, head: Request, skipped_kv_holding: deque[Request]
    ) -> list[Request]:
        """K31 liveness backstop. Nothing runs and ``head`` (KV-holding) cannot
        allocate: give the newest loaded waiting requests' blocks back until
        ``head``'s whole remainder fits. Their loaded KV was cached when the load
        finished, so a later admission re-hits it (bitwise the same KV).
        Requests still loading are never released (a late transfer may write
        their blocks). Returns the released requests, removed from both queues.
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
        released: list[Request] = []
        free_before = free
        for r in candidates:
            if released and free >= need:
                break
            self._release_loaded_request(r)
            released.append(r)
            free = pool.get_num_free_blocks()
        if released:
            ids = {id(r) for r in released}
            kept = [r for r in skipped_kv_holding if id(r) not in ids]
            skipped_kv_holding.clear()
            skipped_kv_holding.extend(kept)
            in_queue = [r for r in self.kv_holding_waiting if id(r) in ids]
            if in_queue:
                self.kv_holding_waiting.remove_requests(in_queue)
            self.num_liveness_released_reqs += len(released)
            self.num_liveness_released_blocks += free - free_before
            logger.warning(
                "K31 KV liveness released %d loaded waiting requests (%d blocks) "
                "so %s can run (need %d, free %d -> %d, running 0).",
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
        self._load_ahead.discard(request)
        self.deferred_waiting.discard(request)
        self._remote_kv_wait_since.pop(request.request_id, None)
        self._set_kv_fetch_stage(request, None)
        request.num_computed_tokens = 0
        request.replay_start = 0
        if self.pfcp is not None:
            self.pfcp.drop(request.request_id)
        if self._dsa_load is not None:
            self._dsa_load_update(request)

    def _load_restores_replay_window(self, request: Request) -> bool:
        """Whether the KV connector's load for ``request`` restores every DSV41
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
        ``Request.replay_start``): the worker rebuilds their sliding-window KV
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
                # It holds nothing now, so it no longer reserves the blocks of
                # an in-flight prefill: kept in the set, its full sequence would
                # be reserved against every later async load, its own retry
                # included, and they could never be admitted.
                self._inflight_prefills.discard(request)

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

    def _handle_blocked_waiting_request(self, request: Request) -> bool:
        """Returns True if scheduling of this request should proceed, False if
        it should be skipped for this step."""
        if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
            # Check whether async loading requests are finished.
            request_id = request.request_id
            if request_id not in self.finished_recving_kv_req_ids:
                logger.debug("%s is still in WAITING_FOR_REMOTE_KVS state.", request_id)
                now = time.monotonic()
                since = self._remote_kv_wait_since.setdefault(request_id, now)
                if since > 0 and now - since > KV_CONNECTOR_LOAD_WARN_S:
                    # Warn once (a negative mark): no silent wait.
                    self._remote_kv_wait_since[request_id] = -1.0
                    logger.warning(
                        "Request %s has waited %.0f s for its KV connector load "
                        "(no finished/failed report yet).",
                        request_id,
                        now - since,
                    )
                return False
            self._remote_kv_wait_since.pop(request_id, None)
            # Promote request to waiting or preempted.
            self._update_waiting_for_remote_kv(request)
            if request.num_preemptions:
                request.status = RequestStatus.PREEMPTED
            else:
                request.status = RequestStatus.WAITING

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
            logger.debug("Finished recving KV transfer for request %s", req_id)
            assert req_id in self.requests
            req = self.requests[req_id]
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                self.finished_recving_kv_req_ids.add(req_id)
                self._set_kv_fetch_stage(req, KV_FETCH_COMPLETED_WAITING)
            else:
                assert RequestStatus.is_finished(req.status)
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

        return affected_req_ids, total_affected_tokens, blocks_to_evict

    def _handle_failed_recving(self, failed_req_ids: set[str]) -> set[str]:
        """Fail closed for layouts whose block IDs are not globally unique."""
        affected_req_ids: set[str] = set()
        # A request computed in its admission step over a load that failed: drop
        # that step's output; with recompute, preempt it. Its workers already
        # hold it at the end of its prompt (their num_computed_tokens, Mamba
        # running state and token ids from the hit on), so it cannot continue
        # from its local hit as a running request: like a failed async load, it
        # is admitted again, as a new request.
        same_step_failed: set[str] = set()
        for req_id in failed_req_ids & self._same_step_loads:
            self._same_step_loads.discard(req_id)
            request = self.requests.get(req_id)
            if request is None or request.status != RequestStatus.RUNNING:
                continue
            same_step_failed.add(req_id)
            self._same_step_landed.add(req_id)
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
                    self.failed_recving_kv_req_ids.add(req_id)
        if self.recompute_kv_load_failures:
            return same_step_failed
        return affected_req_ids | same_step_failed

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


def _loads_remote_kv(request: Request) -> bool:
    """Whether the request's prompt KV is (to be) loaded, not computed, here."""
    return request.status == RequestStatus.WAITING_FOR_REMOTE_KVS or (
        request.num_computed_tokens == 0
        and bool((request.kv_transfer_params or {}).get("do_remote_prefill"))
    )


def _decodes_here(request: Request) -> bool:
    """Whether the request's decode runs on this engine (not P/D remote decode)."""
    return not (request.kv_transfer_params or {}).get("do_remote_decode")
