# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm.config import ModelConfig, VllmConfig
from vllm.config.kv_events import KVEventsConfig
from vllm.distributed.weight_transfer.base import (
    WeightTransferInitRequest,
    WeightTransferUpdateRequest,
)
from vllm.inputs import EngineInput, PromptType
from vllm.lora.request import LoRARequest
from vllm.outputs import PoolingRequestOutput, RequestOutput
from vllm.pooling_params import PoolingParams
from vllm.renderers import BaseRenderer
from vllm.sampling_params import SamplingParams
from vllm.tasks import SupportedTask
from vllm.v1.engine import (
    CheckpointState,
    EngineCoreRequest,
    KVCacheGroupMetadata,
)
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.fault_tolerance.utils import FaultToleranceRequest, FaultToleranceResult
from vllm.v1.kv_hints import KvHintsEnvelope

if TYPE_CHECKING:
    from vllm.model_executor.model_loader.weight_checksum import WeightCheckerModel
    from vllm.v1.engine import PauseMode


@dataclass(slots=True)
class StreamingInput:
    """Input data for a streaming generation request.

    This is used with generate() to support multi-turn streaming sessions
    where inputs are provided via an async generator.
    """

    prompt: PromptType | EngineInput
    sampling_params: SamplingParams | None = None


class EngineClient(ABC):
    """Protocol class for Clients to Engine."""

    vllm_config: VllmConfig
    model_config: ModelConfig
    renderer: BaseRenderer
    input_processor: InputProcessor

    @property
    @abstractmethod
    def is_running(self) -> bool: ...

    @property
    @abstractmethod
    def is_stopped(self) -> bool: ...

    @property
    @abstractmethod
    def errored(self) -> bool: ...

    @property
    def should_keep_api_server_alive(self) -> bool:
        return False

    @property
    @abstractmethod
    def dead_error(self) -> BaseException: ...

    def get_kv_event_sources(self) -> dict[int, KVEventsConfig]:
        """KV-event publisher config of each engine, keyed by DP rank."""
        return {}

    def check_admission(  # noqa: B027
        self, n: int = 1, request_id: str | None = None
    ) -> None:
        """Reject the request up front if it would exceed queue limits.

        Called before a response is started so that overload rejections can
        carry an HTTP status, which is not possible once a streaming response
        has begun. Engines without admission control accept everything.

        Args:
            n: Number of sequences the request will occupy.
            request_id: Request id, used for logging only.

        Raises:
            GracefulHTTPError: If the request cannot be admitted.

        """

    @abstractmethod
    def generate(
        self,
        prompt: EngineCoreRequest
        | PromptType
        | EngineInput
        | AsyncGenerator[StreamingInput, None],
        sampling_params: SamplingParams,
        request_id: str,
        *,
        prompt_text: str | None = None,
        lora_request: LoRARequest | None = None,
        tokenization_kwargs: dict[str, Any] | None = None,
        trace_headers: Mapping[str, str] | None = None,
        priority: int = 0,
        data_parallel_rank: int | None = None,
        session_id: str | None = None,
        kv_hints: KvHintsEnvelope | None = None,
        reasoning_ended: bool | None = None,
        reasoning_parser_kwargs: dict[str, Any] | None = None,
    ) -> AsyncGenerator[RequestOutput, None]:
        """Generate outputs for a request."""
        ...

    @abstractmethod
    def encode(
        self,
        prompt: PromptType | EngineInput,
        pooling_params: PoolingParams,
        request_id: str,
        lora_request: LoRARequest | None = None,
        trace_headers: Mapping[str, str] | None = None,
        priority: int = 0,
        tokenization_kwargs: dict[str, Any] | None = None,
        reasoning_ended: bool | None = None,
    ) -> AsyncGenerator[PoolingRequestOutput, None]:
        """Generate outputs for a request from a pooling model."""
        ...

    @abstractmethod
    async def abort(self, request_id: str | Iterable[str]) -> None:
        """Abort a request.

        Args:
            request_id: The unique id of the request,
                        or an iterable of such ids.

        """
        ...

    @abstractmethod
    async def notify_kv_transfer_request_rejected(
        self,
        request_id: str,
        kv_transfer_params: dict[str, Any],
        *,
        data_parallel_rank: int | None = None,
    ) -> None:
        """Notify the engine that a KV-transfer request was rejected before
        engine admission, so connector-side cleanup can run (e.g. free
        prefill blocks pinned on the P node).
        """
        ...

    @abstractmethod
    async def is_tracing_enabled(self) -> bool: ...

    @abstractmethod
    async def do_log_stats(self) -> None: ...

    @abstractmethod
    async def check_health(self) -> None:
        """Raise if unhealthy."""
        ...

    @abstractmethod
    async def start_profile(
        self,
        profile_prefix: str | None = None,
        *,
        delay_iterations: int | None = None,
        max_iterations: int | None = None,
        profiler_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Start profiling with optional per-session overrides."""
        ...

    @abstractmethod
    async def stop_profile(self) -> None:
        """Stop profiling the engine."""
        ...

    @abstractmethod
    async def reset_mm_cache(self) -> None:
        """Reset the multi-modal cache."""
        ...

    @abstractmethod
    async def reset_encoder_cache(self) -> None:
        """Reset the encoder cache."""
        ...

    @abstractmethod
    async def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        """Reset the prefix cache and optionally any configured connector cache."""
        ...

    @abstractmethod
    async def kv_connector_rpc(
        self,
        payload: bytes,
        dp_rank: int | None = None,
        connector: str | None = None,
    ) -> bytes | None:
        """Deliver a generic control RPC to the scheduler-side KV connector.

        The payload is opaque to vLLM and forwarded verbatim to the
        connector's `on_rpc` hook on exactly one engine. Returns the
        connector's response bytes, or `None` if the connector does not
        implement the hook.

        Args:
            payload: The connector-defined request payload, as raw bytes.
            dp_rank: Data-parallel rank of the target engine. `None` targets
                the single engine this client fronts.
            connector: With `MultiConnector`, the target child's
                `kv_connector` name, or `"*"` for every child (see
                `MultiConnector.on_rpc_to`). Must be `None` otherwise.

        Raises:
            ValueError: `dp_rank` is `None` but this client fronts more than
                one engine, or `dp_rank` is not an engine this client fronts.
                Also raised by the engine, as a generic failure, when
                `connector` is invalid for the configured KV connector.

        """
        ...

    @abstractmethod
    async def sleep(
        self, level: int = 1, mode: "PauseMode" = "abort", reset_connector: bool = True
    ) -> None:
        """Sleep the engine."""
        ...

    @abstractmethod
    async def release_kv_cache_memory(self, reset_connector: bool = True) -> None:
        """Discard KV cache physical GPU memory. Requires a completed pause."""
        ...

    @abstractmethod
    async def wake_up(self, tags: list[str] | None = None) -> bool:
        """Wake the tagged resources; return whether every engine is fully awake."""
        ...

    @abstractmethod
    async def is_sleeping(self) -> bool:
        """Check whether the engine is sleeping."""
        ...

    @abstractmethod
    async def checkpoint_prepare(
        self, mode: "PauseMode" = "wait", release_weights: bool = False
    ) -> str | None:
        """Drain with `mode`, then release what a checkpoint must not contain.
        With `release_weights`, also release model weights (reloaded on
        restore). Returns why the engine cannot prepare, with nothing changed,
        or None."""
        ...

    @abstractmethod
    async def checkpoint_restore(self) -> None:
        """Bring back what preparing released, in the restored process or in place."""
        ...

    @abstractmethod
    async def checkpoint_state(self) -> tuple[CheckpointState, str | None]:
        """Return the checkpoint lifecycle state and the error that failed it."""
        ...

    @abstractmethod
    async def add_lora(self, lora_request: LoRARequest) -> bool:
        """Load a new LoRA adapter into the engine for future requests."""
        ...

    @abstractmethod
    async def pause_generation(
        self,
        *,
        mode: "PauseMode" = "abort",
        clear_cache: bool = True,
    ) -> None:
        """Pause new generation/encoding requests.

        Args:
            mode: How to handle in-flight requests:
                - `"abort"`: Abort all in-flight requests immediately
                  and return partial results with "abort" reason (default).
                - `"wait"`: Wait for in-flight requests to complete.
                - `"keep"`: Freeze requests in queue; they resume on
                  `resume_generation`.
            clear_cache: DEPRECATED. Whether to clear KV and prefix caches
                after draining.

        """
        ...

    @abstractmethod
    async def resume_generation(self) -> None:
        """Resume accepting generation/encoding requests."""
        ...

    @abstractmethod
    async def is_paused(self) -> bool:
        """Return whether the engine is currently paused."""
        ...

    @abstractmethod
    def shutdown(self, timeout: float | None = None) -> None:
        """Shutdown the engine with optional timeout."""
        ...

    async def scale_elastic_ep(
        self, new_data_parallel_size: int, drain_timeout: int = 300
    ) -> None:
        """Scale the engine."""
        raise NotImplementedError

    async def get_external_elastic_ep_status(
        self,
    ) -> dict[str, str | int | None] | None:
        """Return shared external Elastic EP operation status, if enabled."""
        return None

    async def check_health_generate(self, timeout_s: float) -> None:
        """Raise if the engine is not ready to execute model work."""
        raise NotImplementedError

    async def collective_rpc(
        self,
        method: str,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
    ):
        """Perform a collective RPC call to the given path."""
        raise NotImplementedError

    async def compute_weight_checksums(
        self, model: "WeightCheckerModel" = "target"
    ) -> list[dict[str, str]]:
        """Return rank-qualified weight digests from every worker of every engine."""
        raise NotImplementedError

    async def handle_fault(
        self, fault_tolerance_request: FaultToleranceRequest
    ) -> FaultToleranceResult:
        """Send fault tolerance instruction to the engine."""
        raise NotImplementedError

    async def get_status(self):
        """Get fault tolerance status of all engines."""
        raise NotImplementedError

    async def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        """Get supported tasks."""
        raise NotImplementedError

    def get_kv_cache_group_metadata(self) -> list[KVCacheGroupMetadata]:
        """Get the engine's KV cache group layout."""
        raise NotImplementedError

    async def init_weight_transfer_engine(
        self, init_request: WeightTransferInitRequest
    ) -> None:
        """Initialize weight transfer for RL training."""
        raise NotImplementedError

    async def shutdown_weight_transfer_engine(self) -> None:
        """Release the trainer connection without shutting down inference."""
        raise NotImplementedError

    async def stage_weights(self, request: WeightTransferUpdateRequest) -> None:
        """Stage the next version while serving; returns when staging is done."""
        raise NotImplementedError

    async def start_weight_update(self) -> None:
        """Start a new weight update."""
        raise NotImplementedError

    async def start_draft_weight_update(self) -> None:
        """Start a new weight update targeting the speculative draft model."""
        raise NotImplementedError

    async def update_weights(self, request: WeightTransferUpdateRequest) -> None:
        """Batched weight update for RL training."""
        raise NotImplementedError

    async def finish_weight_update(self, weight_version: str | None = None) -> None:
        """Finish the weight update and optionally commit its version (idempotent)."""
        raise NotImplementedError

    async def update_weight_version(self, new_version: str) -> None:
        """Set the weight version without updating weights."""
        raise NotImplementedError

    async def get_weight_version(self) -> str:
        """Return the latest committed weight version."""
        raise NotImplementedError
