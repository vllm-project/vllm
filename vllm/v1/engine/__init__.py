# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import enum
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import msgspec
import numpy as np
import torch

from vllm.config.kv_events import KVEventsConfig
from vllm.lora.request import LoRARequest
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.outputs import RequestError
from vllm.pooling_params import PoolingParams
from vllm.sampling_params import SamplingParams
from vllm.tasks import PoolingTask, SupportedTask
from vllm.v1.kv_hints import KvHintsEnvelope
from vllm.v1.metrics.stats import (
    PrefillStats,
    RequestSpecDecodeMetrics,
    SchedulerStats,
)
from vllm.v1.outputs import LogprobsLists, LogprobsTensors, SamplingMaskLists
from vllm.v1.serial_utils import UtilityResult

# Type for pause_generation mode parameter.
# - "abort": Abort all in-flight requests immediately (default).
# - "wait": Wait for in-flight requests to complete before pausing.
# - "keep": Freeze requests in queue; they resume on resume_generation().
PauseMode = Literal["abort", "wait", "keep"]

# These are possible values of RequestOutput.finish_reason,
# so form part of the external API.
FINISH_REASON_STRINGS = ("stop", "length", "abort", "error", "repetition")

EEP_NOTIFICATION_CALL_ID = -1

FT_STATUS_CALL_ID = -2


class CheckpointState(enum.StrEnum):
    """Process checkpoint lifecycle of an engine. It serves only while
    RUNNING, and may go through the cycle any number of times."""

    RUNNING = "running"
    # Draining, then releasing what a checkpoint must not contain.
    PREPARING = "preparing"
    # Safe to capture.
    PREPARED = "prepared"
    # Bringing back what preparing released.
    RESTORING = "restoring"
    FAILED = "failed"

    @property
    def is_restored(self) -> bool:
        """Whether released state is back or coming back, so memory may wake and
        scheduling resume."""
        return self in (CheckpointState.RUNNING, CheckpointState.RESTORING)


class EEPNotificationType(enum.Enum):
    RECONFIGURE_FINISHED = "RECONFIGURE_FINISHED"
    SHUTDOWN_COMPLETE = "SHUTDOWN_COMPLETE"


class EngineHealthState(enum.StrEnum):
    """EngineCore answer to a `check_health_generate` utility call."""

    OK = "ok"
    BUSY = "busy"
    SLEEPING = "sleeping"


class FinishReason(enum.IntEnum):
    """Reason a request finished - stop, length, abort, error, or repetition.

    Int rather than Str for more compact serialization.

    stop - a stop string was emitted
    length - max_tokens was consumed, or max_model_len was reached
    abort - aborted by client
    error - retryable request-level internal error (e.g., KV load failure).
            Invariant: always converted to 500 Internal Server Error.
    repetition - repetitive token pattern detected (hallucination)
    input_complete - an input of an input-driven persistent-state request was
            applied: a stream's completion report, or a plain request's
            finish. It has no public string of its own and shows as "stop".

    """

    STOP = 0
    LENGTH = 1
    ABORT = 2
    ERROR = 3
    REPETITION = 4
    INPUT_COMPLETE = 5

    def __str__(self):
        if self is FinishReason.INPUT_COMPLETE:
            return "stop"
        return FINISH_REASON_STRINGS[self.value]


@dataclass(slots=True)
class PrefixHashConfig:
    """What a frontend needs to compute a request's prompt block hashes itself
    (see `EngineCoreRequest.block_hashes`)."""

    # The --prefix-caching-hash-algo name, e.g. "sha256".
    hash_algo: str
    # Tokens per hashed block.
    hash_block_size: int
    # Parent hash of the first block.
    none_hash: bytes
    # Tokens after each block that its hash also covers (as extra keys), so a
    # block is hashed only once they exist.
    num_lookahead_tokens: int = 0


@dataclass(slots=True)
class KVCacheGroupMetadata:
    """Layout of one KV cache group after initialization."""

    group_idx: int
    # `KVCacheSpecKind` value, e.g. "full_attention" or "mamba".
    kind: str
    # Tokens per block as the scheduler sees it (scaled under DCP).
    block_size: int
    sliding_window: int | None = None


@dataclass(slots=True)
class EngineCoreReadyResponse:
    """Sent from EngineCore to each frontend at the end of engine startup.

    Contains post-initialization config that may differ from the original
    values (e.g. max_model_len after KV cache auto-fitting).
    """

    max_model_len: int
    num_gpu_blocks: int
    block_size: int
    dp_stats_address: str | None
    dtype: str
    vllm_version: str
    world_size: int
    data_parallel_size: int
    tensor_parallel_size: int
    pipeline_parallel_size: int
    decode_context_parallel_size: int
    data_parallel_rank: int
    max_num_seqs: int
    max_num_batched_tokens: int
    instance_id: str
    supports_lora: bool
    max_loras: int
    mamba_block_size: int | None = None
    # KV cache capacity (None for encoder-only/attention-free models).
    kv_cache_size_tokens: int | None = None
    kv_cache_max_concurrency: float | None = None
    kv_events_config: KVEventsConfig | None = None
    weight_transfer_backend: str | None = None
    enable_sleep_mode: bool = False
    supports_draft_weight_updates: bool = False
    # Full-attention block size in tokens after initialization, or unavailable.
    effective_attention_block_size: int | None = None
    coord_store_port: int = 0
    coordinator_input_address: str | None = None
    coordinator_output_address: str | None = None
    # JSON-mode dump of this engine's VllmConfig, for frontends that serve
    # `/server_info` without holding the config themselves (the Rust frontend).
    # Sent only with VLLM_SERVER_DEV_MODE, the same gate as `/server_info`.
    vllm_config: dict[str, Any] | None = None
    # Set when the engine hashes request blocks (prefix caching or a KV
    # connector), so that a frontend can send prompt block hashes.
    prefix_hash_config: PrefixHashConfig | None = None
    # `CacheConfig.metrics_info()` after initialization, the labels of the
    # frontend's `vllm:cache_config_info`.
    cache_config_info: dict[str, str] | None = None
    # `system_fingerprint` inputs for frontends without a VllmConfig (the Rust
    # frontend): `hash_config()` of the engine's initialized config (None if
    # hashing failed) and whether expert parallelism is enabled.
    config_hash: str | None = None
    enable_expert_parallel: bool = False
    # Whether the engine computes prompt logprobs, for frontends without a
    # VllmConfig (the Rust frontend). False under --kv-sharing-fast-prefill,
    # which skips prompt tokens in some layers.
    supports_prompt_logprobs: bool = True
    # Whether a disaggregated consumer accepts placeholder metadata without
    # embedding tensors.
    allow_missing_mm_embeddings: bool = False
    # Whether this engine receives KV cache transferred from another instance
    # (`kv_role` is `kv_consumer` or `kv_both`).
    is_kv_consumer: bool = False
    # Whether this engine writes each request's auxiliary outputs to an object
    # store and lists them in `EngineCoreOutput.aux_objects`, for frontends
    # without a VllmConfig (the Rust frontend).
    writes_aux_objects: bool = False
    # Encoder cache tokens a request's distinct multimodal items may need in
    # total, for frontends without a VllmConfig (the Rust frontend). Set
    # without chunked prefill, when they are all encoded in one step.
    max_mm_embeds_per_request: int | None = None
    # `DeviceConfig.device_type` of this engine (e.g. `cuda`, `cpu`), which the
    # stat loggers of frontends without a VllmConfig (the Rust frontend) print.
    device_type: str | None = None
    # The configured KV connectors (`KVTransferConfig.connector_names()`) and
    # `--kv-cache-metrics`, which decide the metric series a frontend without
    # a VllmConfig (the Rust frontend) creates at startup, as Python does.
    kv_connectors: list[str] = field(default_factory=list)
    kv_cache_metrics: bool = False
    # Empty for models without a KV cache.
    kv_cache_groups: list[KVCacheGroupMetadata] = field(default_factory=list)
    # Tasks the model runner supports, for frontends without a VllmConfig (the
    # Rust frontend).
    supported_tasks: tuple[SupportedTask, ...] = ()
    # Pooling task the frontend serves by default (`get_pooling_task`), which
    # selects the `/v1/embeddings` handler, for the same frontends.
    pooling_task: PoolingTask | None = None


class EngineCoreRequest(
    msgspec.Struct,
    array_like=True,  # type: ignore[call-arg]
    omit_defaults=True,  # type: ignore[call-arg]
    gc=False,
):  # type: ignore[call-arg]
    request_id: str
    if TYPE_CHECKING:
        prompt_token_ids: list[int] | None
    else:
        # Both frontends send a 32-bit int ndarray, out of band when long, which
        # decodes as a view of the received frame; Request copies it into a
        # TokenBuffer. In-process clients pass the list.
        prompt_token_ids: np.ndarray | None
    mm_features: list[MultiModalFeatureSpec] | None
    sampling_params: SamplingParams | None
    pooling_params: PoolingParams | None
    arrival_time: float
    lora_request: LoRARequest | None
    cache_salt: str | None
    data_parallel_rank: int | None
    prompt_embeds: torch.Tensor | None = None

    # Per-position mask for mixed-mode inputs (e.g chat completion with
    # prompt_embeds content parts). `True` means the position is a real
    # token ID; `False` means the position uses a pre-computed entry from
    # `prompt_embeds`. `None` for pure-tokens and pure-embeds requests.
    prompt_is_token_ids: list[bool] | None = None

    # Index of the client, used to ensure outputs are sent back to the same
    # client for this request when scaling out the front-end.
    client_index: int = 0

    # Used in DP case to indicate which wave of requests this is expected to
    # belong to, to cover a race condition where the request is sent before
    # a wave finished notification is received.
    current_wave: int = 0
    priority: int = 0

    trace_headers: Mapping[str, str] | None = None
    resumable: bool = False

    # The user-provided request ID. This field is set internally,
    # copied from the provided request_id that's originally assigned
    # to the request_id field, see InputProcessor.assign_request_id().
    # Used in outputs and to support abort(req_id, internal=False).
    external_req_id: str | None = None

    reasoning_ended: bool | None = None
    reasoning_parser_kwargs: dict[str, Any] | None = None

    # If True, the request should be added to the scheduler's waiting queue
    # and immediately aborted, so connector-side cleanup runs via the standard
    # request_finished hook. Used to free P-side prefill blocks when a
    # KV-transfer request is rejected on the D node before engine admission.
    abort_immediately: bool = False

    session_id: str | None = None
    kv_hints: KvHintsEnvelope | None = None

    # Prompt block hashes computed by the frontend with the engine's
    # PrefixHashConfig, including any extra keys (LoRA, multimodal, cache salt).
    block_hashes: list[bytes] | None = None

    # Set on every input of an admitted persistent-state stream, including
    # the close signal, so a late input cannot open a new request.
    continuation: bool = False

    @property
    def params(self) -> SamplingParams | PoolingParams:
        """Return the processed params (sampling or pooling)."""
        if self.sampling_params is not None:
            return self.sampling_params
        assert self.pooling_params is not None
        return self.pooling_params


class EngineCoreEventType(enum.IntEnum):
    """The type of engine core request event."""

    QUEUED = 1
    SCHEDULED = 2
    PREEMPTED = 3


class EngineCoreEvent(msgspec.Struct):
    """A timestamped engine core event associated with a request.

    The timestamp is a monotonic timestamp and is used by the engine
    frontend to calculate intervals between engine core events. These
    timestamps should not be compared with timestamps from other processes.
    """

    type: EngineCoreEventType
    timestamp: float

    @classmethod
    def new_event(
        cls, event_type: EngineCoreEventType, timestamp: float | None = None
    ) -> "EngineCoreEvent":
        timestamp = time.monotonic() if timestamp is None else timestamp
        return cls(event_type, timestamp)


class EngineCoreOutput(
    msgspec.Struct,
    array_like=True,  # type: ignore[call-arg]
    omit_defaults=True,  # type: ignore[call-arg]
    gc=False,
):  # type: ignore[call-arg]
    request_id: str
    new_token_ids: list[int]

    new_prompt_logprobs_tensors: LogprobsTensors | None = None

    pooling_output: torch.Tensor | None = None

    finish_reason: FinishReason | None = None
    stop_reason: int | str | None = None
    events: list[EngineCoreEvent] | None = None
    kv_transfer_params: dict[str, Any] | None = None
    ec_transfer_params: dict[str, Any] | None = None

    trace_headers: Mapping[str, str] | None = None

    prefill_stats: PrefillStats | None = None

    routed_experts: np.ndarray | None = None
    # The number of NaNs in logits.
    # A value greater than 0 indicates that the output is corrupted.
    num_nans_in_logits: int = 0
    # Multi-modal hashes missing from the P1 receiver cache (P0/P1 drift; see
    # `MultiModalCacheMissError`). Non-empty => retryable: the frontend drops these
    # from its sender cache and the request is resent with the data. Appended last
    # so `array_like` positional serialization stays backward compatible.
    mm_cache_miss_hashes: list[str] | None = None

    new_sampling_mask: SamplingMaskLists | None = None

    # Per-request spec-decode acceptance; attached only on the final output.
    # Appended last so `array_like` positional serialization stays compatible.
    spec_decode_metrics: RequestSpecDecodeMetrics | None = None

    # [num_scored_rows, num_token_ids]; appended last for array_like compatibility.
    prompt_token_id_logprobs: torch.Tensor | None = None

    # Sent with FinishReason.ERROR, e.g. when a paused engine rejects a request.
    error: RequestError | None = None

    # Whether the sampler watermarks this request, after EngineCore enforcement.
    # Sent once, on the first output, when watermark_config is set. Appended last
    # for array_like compatibility.
    watermarking: bool | None = None

    aux_objects: list[tuple[str, int, int]] | None = None
    # Prefill work still to compute for this request, while it prefills.
    # Appended last for `array_like` compatibility.
    remaining_prefill_tokens: int | None = None

    # The finish ends a persistent-state stream rather than a turn; set by
    # the engine core. Appended last for array_like compatibility.
    terminal: bool = False

    @property
    def finished(self) -> bool:
        return self.finish_reason is not None


class UtilityOutput(
    msgspec.Struct,
    array_like=True,  # type: ignore[call-arg]
    gc=False,
):  # type: ignore[call-arg]
    call_id: int

    # Non-None implies the call failed, result should be None.
    failure_message: str | None = None
    result: UtilityResult | None = None


class EngineCoreOutputs(
    msgspec.Struct,
    array_like=True,  # type: ignore[call-arg]
    omit_defaults=True,  # type: ignore[call-arg]
    gc=False,
):  # type: ignore[call-arg]
    # NOTE(Nick): We could consider ways to make this more compact,
    # e.g. columnwise layout

    engine_index: int = 0

    # [num_reqs]
    outputs: list[EngineCoreOutput] = []
    scheduler_stats: SchedulerStats | None = None
    timestamp: float = 0.0

    utility_output: UtilityOutput | None = None
    finished_requests: set[str] | None = None

    # In DP case, used to signal that the current wave of requests
    # has finished and the engines are paused.
    wave_complete: int | None = None
    # In DP case, used to signal that a request was received for an
    # "old" wave, so the next wave needs to be started in other engines.
    start_wave: int | None = None

    # Weight version used for this step.
    weight_version: str | None = None

    # The outputs' sample logprobs, gathered into one batch by the scheduler:
    # each output's rows in output order, with its first row in
    # cu_num_generated_tokens; slice_request(i) gives output i's rows.
    packed_logprobs: LogprobsLists | None = None

    def __post_init__(self):
        if self.timestamp == 0.0:
            self.timestamp = time.monotonic()


class EngineCoreRequestType(enum.Enum):
    """Request types defined as hex byte strings, so it can be sent over sockets
    without separate encoding step.
    """

    ADD = b"\x00"
    ABORT = b"\x01"
    START_DP_WAVE = b"\x02"
    UTILITY = b"\x03"
    # Sentinel used within EngineCoreProc.
    EXECUTOR_FAILED = b"\x04"
    # Sentinel to wake up input_queue.get() during shutdown.
    WAKEUP = b"\x05"
    # Enter fault recovery at a busy-loop step boundary.
    FT_PAUSE = b"\x06"
    # Sentinel for a persistent-state stream input that preprocessing or
    # validation rejected; the core loop ends the stream.
    REJECTED_STREAM_INPUT = b"\x07"


class ReconfigureDistributedRequest(msgspec.Struct):
    new_data_parallel_size: int
    new_data_parallel_rank: int
    new_data_parallel_rank_local: int
    new_data_parallel_master_ip: str
    new_data_parallel_master_port: int
    new_data_parallel_master_port_list: list[int]
    coord_store_port: int


class ReconfigureRankType(enum.IntEnum):
    """Rank type for reconfiguring distributed request."""

    KEEP_CURRENT_RANK = -1
    SHUTDOWN_CURRENT_RANK = -2


class EngineStatusType(enum.IntEnum):
    HEALTHY = 0
    DEAD = 1
    UNHEALTHY = 2
    # Stopping or faulted; not yet ready for recovery commands.
    DIAGNOSING = 3
