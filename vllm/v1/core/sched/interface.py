# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import enum
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalRegistry

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.config.kv_events import KVEventsConfig
    from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorBase
    from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorBase_V1
    from vllm.outputs import RequestError
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.engine import EngineCoreOutputs, EngineCoreRequest
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.metrics.stats import SchedulerStats
    from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
    from vllm.v1.request import Request, RequestStatus
    from vllm.v1.structured_output import StructuredOutputManager


class PauseState(enum.IntEnum):
    """Scheduler pause state.

    - UNPAUSED: Normal operation
    - PAUSE_NEW: No new requests are scheduled, requests already in
                 running state or holding KV blocks are scheduled.
    - PAUSE_ALL: No requests are scheduled
    """

    UNPAUSED = 0
    PAUSED_NEW = 1
    PAUSED_ALL = 2


class SchedulerInterface(ABC):
    # Persistent state: the default describes an ordinary model, for which the
    # engine core calls none of the state-stream members below.
    has_unrecomputable_state: bool = False
    ended_state_streams: "list[tuple[Request, RequestError | None]]"
    refused_requests: "list[tuple[Request, RequestError]]"

    @abstractmethod
    def __init__(
        self,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
        structured_output_manager: "StructuredOutputManager",
        block_size: int,
        hash_block_size: int,
        mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
        include_finished_set: bool = False,
        collect_stats: bool = False,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def schedule(self, throttle_prefills: bool = False) -> "SchedulerOutput":
        """Schedule the requests to process in this scheduling step.

        The scheduling decision is made at the iteration level. Each scheduling
        step corresponds to a single forward pass of the model. Therefore, this
        method is called repeatedly by a busy loop in the engine.

        Essentially, the scheduler produces a dictionary of {req_id: num_tokens}
        that specifies how many tokens to process for each request in this
        scheduling step. For example, num_tokens can be as large as the number
        of prompt tokens for new requests, or it can be 1 for the requests that
        are auto-regressively generating new tokens one by one. Otherwise, it
        can be somewhere in between in case of chunked prefills, prefix caching,
        speculative decoding, etc.

        Additionally, the scheduler also returns useful data about each request
        or the batch as a whole. The model runner will use this information in
        preparing inputs to the model.

        Args:
            throttle_prefills: When True (set by the engine core on steps between
                `prefill_schedule_interval` multiples), new prefill compute is
                deferred to a later step; automatically overridden when the
                engine is saturated.

        Returns:
            A SchedulerOutput object containing information about the scheduled
            requests.

        """
        raise NotImplementedError

    @abstractmethod
    def get_grammar_bitmask(
        self, scheduler_output: "SchedulerOutput"
    ) -> "GrammarOutput | None":
        raise NotImplementedError

    @abstractmethod
    def update_from_output(
        self,
        scheduler_output: "SchedulerOutput",
        model_runner_output: "ModelRunnerOutput",
    ) -> dict[int, "EngineCoreOutputs"]:
        """Update the scheduler state based on the model runner output.

        This method is called after the model runner has processed the scheduled
        requests. The model runner output includes generated token ids, draft
        token ids for next step, etc. The scheduler uses this information to
        update its states, checks the finished requests, and returns the output
        for each request.

        Returns:
            A dict of client index to EngineCoreOutputs object containing the
            outputs for each request originating from that client.

        """
        raise NotImplementedError

    @abstractmethod
    def update_draft_token_ids(self, draft_token_ids: "DraftTokenIds") -> None:
        """Update requests with newly generated draft token ids, applying
        structured output grammar validation if needed.

        Args:
            draft_token_ids: The input draft token ids for each request.

        """
        raise NotImplementedError

    @abstractmethod
    def update_draft_token_ids_in_output(
        self, draft_token_ids: "DraftTokenIds", scheduler_output: "SchedulerOutput"
    ) -> None:
        """Update scheduler output with newly generated draft token ids, applying
        structured output grammar validation if needed.

        Args:
            draft_token_ids: The input draft token ids for each request.
            scheduler_output: Update the given scheduler_output
                with the corresponding draft token ids.

        """
        raise NotImplementedError

    @abstractmethod
    def add_request(self, request: "Request") -> None:
        """Add a new request to the scheduler's internal queue.

        Args:
            request: The new request being added.

        """
        raise NotImplementedError

    @abstractmethod
    def has_request(self, request_id: str) -> bool:
        """Returns True if the scheduler holds the request, including an open
        streaming-input session waiting for its next input."""
        raise NotImplementedError

    def admit_stream(self, request: "Request") -> str | None:
        """Admit a persistent-state stream before any input, holding it
        parked, or return the refusal reason having changed nothing."""
        raise NotImplementedError

    def stream_admission_refusal(
        self, *, request: "Request | EngineCoreRequest | None" = None
    ) -> str | None:
        """Why a new persistent-state stream `request` cannot be admitted now,
        or None."""
        raise NotImplementedError

    def open_stream(self, request: "Request") -> str | None:
        """Admit a persistent-state stream opened by an input instead of
        `admit_stream`, with that input as its first, or return the refusal
        reason having changed nothing."""
        raise NotImplementedError

    def changes_structured_outputs(self, request: "Request") -> bool:
        """Whether a continuation of a held persistent-state stream carries
        other structured outputs than the stream opened with."""
        raise NotImplementedError

    def queue_stream_end(
        self,
        request_id: str,
        status: "RequestStatus",
        error: "RequestError | None" = None,
        mm_cache_miss_hashes: list[str] | None = None,
    ) -> None:
        """End a held input-driven stream with an input that the engine core
        rejected: behind its accepted inputs, or at once into
        `ended_state_streams`."""
        raise NotImplementedError

    def holds_stream(self, request_id: str) -> bool:
        """Whether `request_id` names a held persistent-state stream."""
        raise NotImplementedError

    def held_state_requests(self) -> Iterable[str]:
        """Ids of the persistent-state requests held."""
        raise NotImplementedError

    def held_state_streams(self) -> Iterable[str]:
        """Ids of the persistent-state streams held: admitted, running or
        parked."""
        raise NotImplementedError

    @abstractmethod
    def finish_requests(
        self,
        request_ids: str | Iterable[str] | None,
        finished_status: "RequestStatus",
    ) -> "list[Request]":
        """Finish the requests in the scheduler's internal queue. If the request
        is not in the queue, this method will do nothing for that request.

        This method is called in two cases:
        1. When the request is aborted by the client.
        2. When the frontend process detects a stop string of the request after
           de-tokenizing its generated tokens.

        Args:
            request_ids: A single or a list of request IDs, or None to finish all.
            finished_status: The finished status of the given requests.

        Returns:
            List of requests that were aborted. Will not include any that were
            already finished.

        """
        raise NotImplementedError

    @abstractmethod
    def get_num_unfinished_requests(self) -> int:
        """Number of unfinished requests in the scheduler's internal queue."""
        raise NotImplementedError

    def has_unfinished_requests(self) -> bool:
        """Returns True if there are unfinished requests in the scheduler's
        internal queue."""
        return self.get_num_unfinished_requests() > 0

    @abstractmethod
    def has_finished_requests(self) -> bool:
        """Returns True if there are finished requests that need to be cleared.
        NOTE: This is different from `not self.has_unfinished_requests()`.

        The scheduler maintains an internal list of the requests finished in the
        previous step. This list is returned from the next call to schedule(),
        to be sent to the model runner in the next step to clear cached states
        for these finished requests.

        This method checks if this internal list of finished requests is
        non-empty. This information is useful for DP attention.
        """
        raise NotImplementedError

    def has_requests(self) -> bool:
        """Returns True if there are unfinished requests, or finished requests
        not yet returned in SchedulerOutputs."""
        return self.has_unfinished_requests() or self.has_finished_requests()

    def should_schedule(self) -> bool:
        """Whether the engine should schedule another step now, rather than wait
        for an in-flight one."""
        return self.has_requests()

    @property
    @abstractmethod
    def pause_state(self) -> PauseState:
        """Current pause state of the scheduler."""
        raise NotImplementedError

    @abstractmethod
    def set_pause_state(
        self, pause_state: PauseState, drain_kv_loads: bool = False
    ) -> None:
        """`drain_kv_loads`: KV loads in flight count as unfinished in PAUSED_ALL."""
        raise NotImplementedError

    @abstractmethod
    def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        """Reset the prefix cache for KV cache.

        This is particularly required when the model weights are live-updated.

        Args:
            reset_running_requests: If True, all the running requests will be
                preempted and moved to the waiting queue. Otherwise, this method
                will only reset the KV prefix cache when there is no running request
                taking KV cache.
            reset_connector: If True, also reset any KV connector state.

        """
        raise NotImplementedError

    @abstractmethod
    def reset_encoder_cache(self) -> None:
        """Reset the encoder cache to invalidate all cached encoder outputs.

        This should be called when model weights are updated to ensure
        stale vision embeddings are not reused.
        """
        raise NotImplementedError

    @abstractmethod
    def get_request_counts(self) -> tuple[int, int]:
        """Returns (num_running_reqs, num_waiting_reqs)."""
        raise NotImplementedError

    def get_kv_cache_usage(self) -> float:
        """Returns the fraction of the KV cache currently in use (0.0-1.0)."""
        return 0.0

    @abstractmethod
    def make_stats(self) -> "SchedulerStats | None":
        """Make a SchedulerStats object for logging.

        The SchedulerStats object is created for every scheduling step.
        """
        raise NotImplementedError

    @abstractmethod
    def shutdown(self) -> None:
        """Shutdown the scheduler."""
        raise NotImplementedError

    def collect_dp_state(self) -> Sequence[float] | None:
        """Collect optional per-rank scheduler state to all-gather across DP
        ranks this step. Called once per step before the DP state sync and may
        consume per-step state. Returning a non-None sequence forces a DP state
        sync on every step, so a scheduler must return a fixed-length sequence
        on every rank and step, or always None (the default)."""
        return None

    def update_dp_state(  # noqa: B027
        self, scheduler_states: list[list[float]], all_idle: bool
    ) -> None:
        """Apply every rank's `collect_dp_state` result, in rank order, from a
        DP state sync. `all_idle` is True when no rank has unfinished work."""

    def get_kv_connector(self) -> "KVConnectorBase_V1 | None":
        return None

    def get_ec_connector(self) -> "ECConnectorBase | None":
        return None

    def get_kv_event_publisher_config(self) -> "KVEventsConfig | None":
        return None
