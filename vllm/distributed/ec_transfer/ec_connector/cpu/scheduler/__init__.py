# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ECCPUScheduler — CPU offload scheduler delegate.

Owns the mmap region and the embedding cache, and handles the producer
(GPU->CPU offload) and consumer (CPU->GPU reload) scheduler-side logic
for the ECCPUConnector.
"""

import heapq
import time
from collections import Counter, OrderedDict
from collections.abc import Callable
from dataclasses import replace
from itertools import count
from typing import TYPE_CHECKING, Any

import torch

from vllm.distributed.ec_transfer.ec_connector.base import ECLookupResult
from vllm.distributed.ec_transfer.ec_connector.cpu.common import (
    ECCPUConnectorMetadata,
    ECCPUWorkerMetadata,
    create_ec_shared_region,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.metrics import (
    ECCPUConnectorStats,
    ECCPUMetricName,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler.embedding_cache import (
    EmbeddingCache,
)
from vllm.distributed.ec_transfer.ec_connector.encoder_output_width import (
    bypasses_encoder,
    get_encoder_output_width,
)
from vllm.distributed.ec_transfer.ec_connector.utils import (
    PlaceholderMetadataResolver,
    collect_ec_item_metadata,
)
from vllm.logger import init_logger
from vllm.multimodal.inputs import MultiModalKwargsItem, nested_tensors_equal
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.ec_transfer.ec_connector.cpu.data.base import DataTransport
    from vllm.distributed.ec_transfer.ec_events import ECCacheEvent
    from vllm.multimodal.inputs import MultiModalFeatureSpec
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import ECConnectorOutput
    from vllm.v1.request import Request

logger = init_logger(__name__)

# Total remote wait budget per request item, including all retries.
_ADMIT_DEFER_TIMEOUT_S = 60.0


class _RemoteUnavailable(Exception):
    """An item cannot be fetched within its request's remote wait budget."""


class ECCPUScheduler:
    """Scheduler delegate for the ECCPUConnector."""

    def __init__(
        self, vllm_config: "VllmConfig", *, enable_admission_reservations: bool = True
    ) -> None:
        self._collect_stats = True
        self._stats = ECCPUConnectorStats()
        self._fallback_inputs: dict[str, set[str]] = {}
        self._vllm_config = vllm_config
        self._encoder_cache_query: Callable[[Request, int], int | None] | None = None
        ec_config = vllm_config.ec_transfer_config
        assert ec_config is not None
        self._is_producer: bool = ec_config.is_ec_producer
        self._is_consumer: bool = ec_config.is_ec_consumer

        self._region = create_ec_shared_region(vllm_config)
        # Block allocator + LRU eviction policy for the shared region.
        ec_events_config = vllm_config.ec_events_config
        self._cache = EmbeddingCache(
            self._region.num_blocks,
            enable_events=ec_events_config is not None
            and ec_events_config.enable_ec_cache_events,
        )
        self._metadata_resolver = PlaceholderMetadataResolver(vllm_config.model_config)

        # mm_hash → block IDs allocated this step for GPU→mmap saves.
        self._pending_saves: dict[str, list[int]] = {}
        self._republish_candidates: dict[Request, list[int]] = {}
        # mm_hash → (transfer_id, block IDs, shape) to load from mmap→GPU.
        self._pending_loads: dict[str, tuple[int, list[int], tuple[int, int]]] = {}

        # Dispatched loads awaiting completion reports, keyed by transfer id:
        # transfer_id → (mm_hash, reports still outstanding). The pin taken at
        # dispatch is released only once the count reaches zero.
        self._load_acks: dict[int, tuple[str, int]] = {}
        self._next_transfer_id = 0

        pc = vllm_config.parallel_config
        # Reports to expect per load. Only pipeline stage 0 runs the EC
        # connector, so the participants are the tp × pcp ranks of that stage.
        # MultiprocExecutor and RayExecutorV2 (which inherits it) aggregate all
        # ranks' reports; other executors deliver a single rank's output, and
        # expecting reports that cannot arrive would hold the pin forever.
        self._expected_load_reports = (
            pc.tensor_parallel_size * pc.prefill_context_parallel_size
            if pc.distributed_executor_backend in ("mp", "ray")
            else 1
        )

        self._ec_config = ec_config
        # P2P is an option of this connector, not engine-wide behavior, so it
        # lives in extra config. `ec_enable_p2p` switches it on for every
        # ec_transport; `ec_enable_nixl`, its original name, is still accepted
        # and used when `ec_enable_p2p` is absent. Extra config is not type
        # coerced, so a value that arrived as a JSON/CLI string is parsed, not
        # truth-tested.
        raw_p2p = ec_config.get_from_extra_config(
            "ec_enable_p2p", ec_config.get_from_extra_config("ec_enable_nixl", False)
        )
        self._nixl_enabled = (
            raw_p2p
            if isinstance(raw_p2p, bool)
            else str(raw_p2p).strip().lower() in ("true", "1", "yes")
        )
        self._publication_reuse_enabled = (
            self._nixl_enabled
            and self._is_producer
            and not self._is_consumer
            and vllm_config.is_mm_encoder_only
            and ec_config.ec_connector == "ECCPUConnector"
        )
        self._publication_pins: dict[str, set[str]] = {}
        # Row counts remain authoritative if save pressure revokes a pin.
        self._publication_rows: dict[str, tuple[int, set[str]]] = {}
        # NIXL fields default to None/empty so the gate-off path is untouched.
        self._data: Any = None
        # Set at teardown if the data transport may still write into the
        # region; shutdown() then leaves the region mapped.
        self._region_in_use = False
        self._shutdown_requested = False
        self._compat_hash: str | None = None
        self._first_in_batch = True
        self._transport: Any = None
        self._producer_session: Any = None
        self._sessions: dict = {}
        # Quarantined READs whose producer went down: polled until they settle,
        # then their blocks are freed.
        self._orphaned_xfers: list[Any] = []
        self._quarantined_blocks: dict[str, int] = {}
        self._in_flight: set[str] = set()
        self._in_flight_readers: dict[str, set[str]] = {}
        self._in_flight_announcements: dict[str, dict[str, Any]] = {}
        self._tombstones: dict[str, set[str]] = {}
        self._step_completed: set[str] = set()
        self._remote_encoder: Any = None
        self._dispatched_hashes: dict[Request, set[str]] = {}
        self._dispatch_fallbacks: dict[str, set[str]] = {}
        self._enable_admission_reservations = enable_admission_reservations
        self._admission_claims: dict[Request, set[str]] = {}
        self._capacity_waiters: OrderedDict[str, tuple[int, Request]] = OrderedDict()
        self._capacity_waiter_sequence = count(1)
        self._eligible_capacity_waiters: (
            OrderedDict[str, tuple[int, Request]] | None
        ) = None
        self._restored_capacity_waiters: list[tuple[int, str]] = []
        self._waiting_lora_blocked: Callable[[Request], bool] | None = None
        self._waiting_kv_lookup_blocked: set[str] = set()
        # Bounds of the prefill frontier for an occurrence using local fallback.
        # Later metadata-only occurrences retain the remote announcement.
        self._capacity_fallbacks: dict[Request, dict[str, tuple[int, int]]] = {}
        # Per-request clocks survive retries and are cleared on completion.
        self._deferred_since: dict[str, dict[str, float]] = {}
        # Requests needing a remote encoding that will not arrive. Drained by
        # take_unavailable_requests(); the scheduler aborts them.
        self._unrecoverable: set[str] = set()
        self._peer_host: str | None = None
        self._peer_port: int | None = None
        dtype = vllm_config.model_config.dtype
        assert isinstance(dtype, torch.dtype)
        self._dtype = dtype
        self._ack_timeout_s: float = 0.0
        has_encoder_urls = bool(
            self._ec_config.get_from_extra_config("ec_encoder_urls", None)
        )
        if has_encoder_urls:
            if not self._nixl_enabled:
                self.shutdown()
                raise ValueError("ec_encoder_urls requires ec_enable_p2p=True")
            if self._ec_config.ec_connector != "ECCPUConnector":
                self.shutdown()
                raise ValueError(
                    "ec_encoder_urls is only supported with ECCPUConnector"
                )
        if self._nixl_enabled:
            try:
                self._setup_nixl(vllm_config)
                if (
                    has_encoder_urls
                    and self._is_consumer
                    and not vllm_config.is_mm_encoder_only
                ):
                    from vllm.distributed.ec_transfer.ec_connector import (
                        remote_encoder,
                    )

                    self._remote_encoder = (
                        remote_encoder.RemoteEncodeDispatcher.from_extra_config(
                            self._ec_config.ec_connector_extra_config
                        )
                    )
            except Exception:
                self.shutdown()
                raise

    def set_collect_stats(self, collect_stats: bool) -> None:
        if self._collect_stats == collect_stats:
            return
        self._collect_stats = collect_stats
        if not collect_stats:
            self._stats.reset()

    def _record_counter(self, name: str, value: int | float = 1) -> None:
        if self._collect_stats:
            self._stats.increase_counter(name, value)

    def get_ec_connector_stats(self) -> ECCPUConnectorStats | None:
        if not self._collect_stats or self._stats.is_empty():
            return None
        stats, self._stats = self._stats, ECCPUConnectorStats()
        return stats

    def _record_fallback(self, request: "Request", mm_hash: str) -> None:
        pending = self._fallback_inputs.setdefault(request.request_id, set())
        if mm_hash not in pending:
            pending.add(mm_hash)
            self._record_counter(ECCPUMetricName.LOCAL_FALLBACKS)

    def _create_data_transport(self, engine_id: str) -> "DataTransport":
        """Build the P2P data plane named by `ec_transport` (default nixl)."""
        name = str(self._ec_config.get_from_extra_config("ec_transport", "nixl"))
        if name == "nixl":
            from vllm.distributed.ec_transfer.ec_connector.cpu.data.nixl import (
                NixlDataTransport,
            )
            from vllm.distributed.nixl_utils import NixlWrapper, nixl_agent_config

            if NixlWrapper is None or nixl_agent_config is None:
                raise RuntimeError(
                    "ec_transport='nixl' (the default) requires NIXL; install the "
                    "`nixl` package or set ec_transport to another transport."
                )
            return NixlDataTransport(
                agent_name=engine_id,
                base_ptr=self._region.blocks.data_ptr(),
                num_blocks=self._region.num_blocks,
                block_size_bytes=self._region.block_size_bytes,
                total_size_bytes=self._region.num_blocks
                * self._region.block_size_bytes,
                region=self._region.blocks,
            )
        if name == "moriio":
            from vllm import envs
            from vllm.distributed.ec_transfer.ec_connector.cpu.data.moriio import (
                MoRIIODataTransport,
            )
            from vllm.utils.network_utils import get_ip

            return MoRIIODataTransport(
                agent_name=engine_id,
                region=self._region.blocks,
                block_size_bytes=self._region.block_size_bytes,
                host=envs.VLLM_EC_SIDE_CHANNEL_HOST or get_ip(),
            )
        raise ValueError(f"Unknown ec_transport {name!r}; expected nixl or moriio")

    def _setup_nixl(self, vllm_config: "VllmConfig") -> None:
        # Lazy imports keep nixl/zmq off the gate-off path.
        from vllm import envs
        from vllm.distributed.ec_transfer.ec_connector.cpu.control.zmq import (
            ZmqClientTransport,
            ZmqServerTransport,
        )
        from vllm.distributed.ec_transfer.ec_connector.cpu.protocol import (
            compute_ec_compatibility_hash,
        )
        from vllm.distributed.ec_transfer.ec_connector.cpu.session import (
            PRODUCER_PIN_LEASE_S,
            ProducerSession,
        )
        from vllm.utils.network_utils import get_ip
        from vllm.version import __version__ as VLLM_VERSION

        engine_id = self._ec_config.engine_id
        assert engine_id is not None
        dp_index = vllm_config.parallel_config.data_parallel_index
        # How long a consumer waits for an XferAck. The producer answers from
        # its scheduler step, so its reply latency scales with the encoder's
        # batch size: a deployment whose steps run longer must raise this.
        self._ack_timeout_s = float(
            self._ec_config.get_from_extra_config(
                "consumer_ack_timeout_s", PRODUCER_PIN_LEASE_S
            )
        )
        self._compat_hash = compute_ec_compatibility_hash(
            vllm_version=VLLM_VERSION,
            model=str(vllm_config.model_config.model),
            dtype=str(self._dtype),
            block_size_bytes=self._region.block_size_bytes,
        )
        self._data = self._create_data_transport(f"{engine_id}_dp{dp_index}")
        if self._is_producer:
            self._peer_host = envs.VLLM_EC_SIDE_CHANNEL_HOST or get_ip()
            if self._peer_host in ("0.0.0.0", "::", "*"):
                raise ValueError(
                    "Set VLLM_EC_SIDE_CHANNEL_HOST or VLLM_HOST_IP to a "
                    "reachable address, not a wildcard."
                )
            base_port = envs.VLLM_EC_SIDE_CHANNEL_PORT
            port = base_port + dp_index if base_port else 0
            if base_port < 0 or not 0 <= port <= 65535:
                raise ValueError(
                    "VLLM_EC_SIDE_CHANNEL_PORT + data_parallel_index "
                    "must be between 1 and 65535, or use port 0 for auto allocation."
                )
            transport = ZmqServerTransport(host=self._peer_host, port=port)
            self._peer_port = transport.port
            self._producer_session = ProducerSession(
                transport=transport,
                data=self._data,
                cache=self._cache,
                compat_hash=self._compat_hash,
            )
        if self._is_consumer:
            self._transport = ZmqClientTransport()

    def has_cache_item(self, identifier: str) -> bool:
        return self.lookup_cache_item(identifier) is ECLookupResult.HIT

    def lookup_cache_item(self, identifier: str) -> ECLookupResult:
        """Check whether to reload, recompute, or wait for a local CPU save."""
        if not self._is_consumer:
            return ECLookupResult.MISS
        entry = self._cache.get(identifier)
        # A reset invalidates the entry even if a transfer still holds its blocks.
        if entry is None or entry.stale:
            return ECLookupResult.MISS
        if entry.ready:
            return ECLookupResult.HIT

        # In local ec_both mode the GPU can evict an embedding before the
        # worker confirms the CPU copy is ready. A miss would allow a second
        # encode. Defer until update_connector_output marks the entry ready.
        if self._is_producer and not self._nixl_enabled:
            return ECLookupResult.HIT_PENDING

        # P2P transfers have their own retry logic in _nixl_consumer_admit.
        return ECLookupResult.MISS

    def get_cache_publication_rows(
        self, request: "Request", input_id: int
    ) -> int | None:
        if not self._publication_reuse_enabled:
            return None
        feature = request.mm_features[input_id]
        mm_hash = feature.identifier
        requested_rows = feature.mm_position.get_num_embeds()
        claim = self._publication_rows.get(mm_hash)
        if claim is not None and claim[0] != requested_rows:
            return claim[0]
        entry = self._cache.get(mm_hash)
        if entry is None or entry.stale or entry.shape is None:
            return None
        num_embeds = entry.shape[0]
        if entry.ready or num_embeds != requested_rows:
            return num_embeds
        return None

    def commit_cache_publication(
        self, request: "Request", input_ids: list[int], start: int, end: int
    ) -> None:
        for input_id in input_ids:
            feature = request.mm_features[input_id]
            pos = feature.mm_position
            first = max(0, start - pos.offset)
            last = min(pos.length, end - pos.offset)
            if first >= last:
                continue
            first_row, last_row = pos.get_embeds_indices_in_range(first, last)
            if first_row == last_row:
                continue
            mm_hash = feature.identifier
            claim = self._publication_rows.get(mm_hash)
            if claim is None:
                claim = (pos.get_num_embeds(), set())
                self._publication_rows[mm_hash] = claim
            claim[1].add(request.request_id)
            pins = self._publication_pins.setdefault(request.request_id, set())
            if mm_hash not in pins:
                self._cache.pin(mm_hash)
                pins.add(mm_hash)

    def bind_encoder_cache_query(
        self, query: Callable[["Request", int], int | None]
    ) -> None:
        self._encoder_cache_query = query

    def on_new_request(self, request: "Request") -> None:
        """Supply local backup input for repeated metadata-only occurrences."""
        if not (
            self._nixl_enabled
            and self._is_consumer
            and request.ec_transfer_params
            and len(request.mm_features) > 1
        ):
            return

        sources: dict[tuple[str, str, int], tuple[int, MultiModalKwargsItem]] = {}
        missing_inputs: list[tuple[int, tuple[str, str, int]]] = []
        occurrences = Counter(feature.identifier for feature in request.mm_features)
        for input_id, feature in enumerate(request.mm_features):
            mm_hash = feature.identifier
            if occurrences[mm_hash] < 2 or feature.encoder_input_is_fallback:
                continue
            rows = feature.mm_position.get_num_embeds()
            key = (mm_hash, feature.modality, rows)
            data = feature.data
            if data is not None and self._metadata_resolver.has_encoder_input(feature):
                sources.setdefault(key, (input_id, data))
            elif data is None or "address" not in data:
                missing_inputs.append((input_id, key))

        for input_id, key in missing_inputs:
            donor = sources.get(key)
            if donor is None:
                continue
            feature = request.mm_features[input_id]
            data = feature.data
            source_id, source = donor
            is_shm = "address" in source
            if (
                not is_shm
                and data
                and any(
                    name not in source
                    or not nested_tensors_equal(elem.data, source[name].data)
                    for name, elem in data.items()
                )
            ):
                continue
            if is_shm:
                # Resolve the donor once in the worker's SHM cache.
                request.mm_features[input_id] = replace(
                    feature,
                    encoder_input_is_fallback=True,
                    shm_encoder_input_source=source_id,
                    skip_mm_cache=True,
                )
            else:
                request.mm_features[input_id] = replace(
                    feature,
                    data=source,
                    is_metadata_only=False,
                    encoder_input_is_fallback=True,
                    skip_mm_cache=True,
                )

    @staticmethod
    def _remote_announcement(
        request: "Request", identifier: str
    ) -> dict[str, Any] | None:
        announced = (request.ec_transfer_params or {}).get(identifier)
        if isinstance(announced, dict) and "peer_host" in announced:
            return announced
        return None

    def requires_encoder_cache_readmission(
        self, request: "Request", input_id: int
    ) -> bool:
        identifier = request.mm_features[input_id].identifier
        return (
            self._nixl_enabled
            and self._is_consumer
            and self._remote_announcement(request, identifier) is not None
            and not self.has_cache_item(identifier)
        )

    def ensure_cache_available(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> bool:
        if self._is_producer and self._encoder_cache_query is not None:
            candidates = [
                i
                for i, feature in enumerate(request.mm_features)
                if feature.mm_position.offset + feature.mm_position.length
                > num_computed_tokens
                and self._encoder_cache_query(request, i)
                == feature.mm_position.get_num_embeds()
            ]
            if candidates:
                self._republish_candidates[request] = candidates

        if not self._nixl_enabled:
            return True  # Local saves are checked per input during scheduling.
        first = self._first_in_batch
        self._first_in_batch = False
        if not self._is_consumer:
            return True
        if first:
            self._poll_step()
        return self._nixl_consumer_admit(request, num_computed_tokens)

    def _nixl_consumer_admit(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> bool:
        """Admit a request once its required remote encodings are ready.

        Each item has a per-request wait budget that survives transfer retries.
        Unavailable items fall back to local input; without it, the request is
        reported by take_unavailable_requests() for the scheduler to abort.

        Returns:
            True if no item needs to wait for a remote encoding. False if any
            item is pending or the request must be aborted.

        """
        if not request.ec_transfer_params and self._remote_encoder is None:
            self._capacity_fallbacks.pop(request, None)
            self._release_admission(request)
            return True
        fallbacks = self._capacity_fallbacks.get(request)
        if fallbacks is not None:
            for mm_hash, (start, end) in tuple(fallbacks.items()):
                if not start <= num_computed_tokens < end:
                    del fallbacks[mm_hash]
            if not fallbacks:
                del self._capacity_fallbacks[request]
        dispatch_pending = self._dispatch_missing_encodes(request, num_computed_tokens)
        if self._enable_admission_reservations and not self._reserve_request(
            request, num_computed_tokens
        ):
            return False

        fallbacks = self._capacity_fallbacks.get(request)
        now = time.monotonic()
        pending = False
        for input_id, feature in enumerate(request.mm_features):
            if fallbacks is not None and feature.identifier in fallbacks:
                continue
            try:
                if not self._admit_item(request, input_id, num_computed_tokens, now):
                    pending = True
            except _RemoteUnavailable as error:
                if not self._fail_or_fallback(request, feature, str(error)):
                    self._release_admission(request)
                    return False
                claims = self._admission_claims.get(request)
                if claims is not None and feature.identifier in claims:
                    claims.remove(feature.identifier)
                    self._cache.release_reservation(feature.identifier)
        return not pending and not dispatch_pending

    def _dispatch_missing_encodes(
        self, request: "Request", num_computed_tokens: int
    ) -> bool:
        """Dispatch uncached items not covered by prefix KV to remote encoders."""
        if self._remote_encoder is None:
            return False
        lora_config = getattr(self._vllm_config, "lora_config", None)
        if (
            getattr(request, "lora_request", None) is not None
            and lora_config is not None
            and lora_config.enable_tower_connector_lora
        ):
            return False

        dispatch_fallbacks = self._dispatch_fallbacks.get(request.request_id)
        capacity_fallbacks = self._capacity_fallbacks.get(request)
        dispatch_pending = False

        for input_id, feature in enumerate(request.mm_features):
            pos = feature.mm_position
            if pos.offset + pos.length <= num_computed_tokens:
                continue
            mm_hash = feature.identifier
            if (dispatch_fallbacks and mm_hash in dispatch_fallbacks) or (
                capacity_fallbacks and mm_hash in capacity_fallbacks
            ):
                continue
            if self._remote_announcement(request, mm_hash) is not None:
                continue
            entry = self._cache.get(mm_hash)
            if entry is not None and entry.ready:
                continue
            if self._runner_has_encoding(request, input_id):
                continue
            if mm_hash in self._in_flight:
                # Join an active READ; wait out an abandoned or pre-reset READ
                # without inheriting its failure or stale announcement.
                if (
                    self._in_flight_readers.get(mm_hash)
                    and (active := self._in_flight_announcements.get(mm_hash))
                    is not None
                ):
                    request.ec_transfer_params = {
                        **(request.ec_transfer_params or {}),
                        mm_hash: active,
                    }
                    self._dispatched_hashes.setdefault(request, set()).add(mm_hash)
                else:
                    dispatch_pending = True
                continue
            if entry is not None and not entry.stale:
                continue
            data = feature.data
            if (
                feature.modality == "prompt_embeds"
                or data is None
                or "address" in data
                or f"{feature.modality}_embeds" in data
                or not self._metadata_resolver.has_encoder_input(feature)
            ):
                continue

            if self._remote_encoder.dispatch(request, feature):
                dispatch_pending = True
            else:
                dispatch_fallbacks = self._dispatch_fallbacks.setdefault(
                    request.request_id, set()
                )
                dispatch_fallbacks.add(mm_hash)
                self._record_fallback(request, mm_hash)
        return dispatch_pending

    def _poll_remote_encodes(self) -> None:
        assert self._remote_encoder is not None
        for mm_hash, waiters, announcement in self._remote_encoder.poll():
            valid = isinstance(announcement, dict) and "peer_host" in announcement
            for request in waiters:
                if valid:
                    assert announcement is not None
                    request.ec_transfer_params = {
                        **(request.ec_transfer_params or {}),
                        mm_hash: announcement,
                    }
                    self._dispatched_hashes.setdefault(request, set()).add(mm_hash)
                elif not self.has_cache_item(mm_hash):
                    self._dispatch_fallbacks.setdefault(request.request_id, set()).add(
                        mm_hash
                    )
                    self._record_fallback(request, mm_hash)

    def _reserve_request(self, request: "Request", num_computed_tokens: int) -> bool:
        """Resolve failed reads and size the remaining inputs before reserving."""
        now = time.monotonic()
        fallbacks = self._capacity_fallbacks.get(request)
        required: dict[str, int] = {}
        for input_id, feature in enumerate(request.mm_features):
            pos = feature.mm_position
            mm_hash = feature.identifier
            if pos.offset + pos.length <= num_computed_tokens or mm_hash in required:
                continue
            if fallbacks is not None and mm_hash in fallbacks:
                continue
            remote = self._remote_announcement(request, mm_hash)
            if remote is None:
                continue
            if self._runner_has_encoding(request, input_id):
                self._clear_remote_wait(request.request_id, mm_hash)
                continue
            entry = self._cache.get(mm_hash)
            try:
                self._consume_tombstone(request.request_id, mm_hash)
                if entry is not None and entry.ready:
                    self._clear_remote_wait(request.request_id, mm_hash)
                else:
                    clocks = self._deferred_since.get(mm_hash)
                    since = clocks.get(request.request_id) if clocks else None
                    if since is not None:
                        self._check_remote_failure(
                            request.request_id, mm_hash, since, now
                        )
                    if mm_hash not in self._in_flight:
                        self._check_read_quarantine(mm_hash, remote)
                if entry is not None:
                    required[mm_hash] = len(entry.block_ids)
                else:
                    size, _ = self._read_layout(mm_hash, remote, pos.get_num_embeds())
                    required[mm_hash] = size // self._region.block_size_bytes
            except _RemoteUnavailable as error:
                if not self._fail_or_fallback(request, feature, str(error)):
                    self._release_admission(request)
                    return False

        capacity = self._region.num_blocks
        required_blocks = sum(required.values())
        if required_blocks > capacity:
            # The first remaining occurrence must be able to populate the
            # encoder cache for any later occurrences of the same hash.
            features: dict[str, MultiModalFeatureSpec] = {}
            prior_ends: dict[str, int] = {}
            later_needs_remote: set[str] = set()
            for feature in request.mm_features:
                mm_hash = feature.identifier
                if mm_hash not in required:
                    continue
                pos = feature.mm_position
                end = pos.offset + pos.length
                if end <= num_computed_tokens:
                    prior_ends[mm_hash] = max(prior_ends.get(mm_hash, 0), end)
                elif mm_hash not in features:
                    features[mm_hash] = feature
                elif required[mm_hash] <= capacity and (
                    feature.encoder_input_is_fallback
                    or not self._metadata_resolver.has_encoder_input(feature)
                ):
                    later_needs_remote.add(mm_hash)

            reason = "its remote encodings exceed the CPU region"
            remote_only = None
            for mm_hash in sorted(required, key=required.__getitem__, reverse=True):
                if required_blocks <= capacity:
                    break
                feature = features[mm_hash]
                if not self._metadata_resolver.has_encoder_input(feature):
                    remote_only = feature
                    continue
                if mm_hash in later_needs_remote:
                    # Defer the READ until the local occurrence has been
                    # processed. A rewind before a prior occurrence also
                    # makes the hash eligible for remote admission again.
                    pos = feature.mm_position
                    self._record_fallback(request, mm_hash)
                    self._capacity_fallbacks.setdefault(request, {})[mm_hash] = (
                        prior_ends.get(mm_hash, 0),
                        pos.offset + pos.length,
                    )
                    self._clear_remote_wait(request.request_id, mm_hash)
                else:
                    self._fail_or_fallback(request, feature, reason)
                required_blocks -= required.pop(mm_hash)
            if required_blocks > capacity:
                assert remote_only is not None
                self._release_admission(request)
                return self._fail_or_fallback(request, remote_only, reason)
        return self._reserve_admission(request, required)

    def _reserve_admission(self, request: "Request", required: dict[str, int]) -> bool:
        request_id = request.request_id
        if not required:
            self._release_admission(request)
            return True
        claims = self._admission_claims.get(request, set())
        for key in claims.difference(required):
            self._cache.release_reservation(key)
            claims.remove(key)
        extra = {key: blocks for key, blocks in required.items() if key not in claims}
        running = request.status == RequestStatus.RUNNING
        can_claim = (
            bool(claims)
            or running
            or not extra
            or self._first_capacity_waiter() in (None, request_id)
        )
        reserved = not extra or (can_claim and self._cache.reserve(extra))
        if not reserved and can_claim:
            if running:
                reserved = self._reclaim_waiting_admissions(extra)
            elif (
                self._waiting_lora_blocked is not None
                or self._waiting_kv_lookup_blocked
            ):
                reserved = self._reclaim_waiting_admissions(
                    extra, blocked=self._waiting_admission_blocked
                )
        if reserved:
            claims.update(extra)
            self._admission_claims[request] = claims
            self._remove_capacity_waiter(request_id)
            return True

        # A runner hit can disappear after admission. If the request cannot
        # extend its claim, let existing owners drain before trying again.
        self._release_admission(request, leave_queue=True)
        # Running requests retry ahead of waiting requests after copies settle.
        self._enqueue_capacity_waiter(request, first=running)
        return False

    def set_waiting_lora_blocked(
        self, is_blocked: Callable[["Request"], bool] | None
    ) -> None:
        self._waiting_lora_blocked = is_blocked
        self._eligible_capacity_waiters = None
        self._restored_capacity_waiters.clear()

    def set_waiting_kv_lookup_blocked(self, request: "Request", blocked: bool) -> None:
        request_id = request.request_id
        if blocked:
            self._waiting_kv_lookup_blocked.add(request_id)
        elif request_id in self._waiting_kv_lookup_blocked:
            self._waiting_kv_lookup_blocked.remove(request_id)
            waiters = self._eligible_capacity_waiters
            item = self._capacity_waiters.get(request_id)
            if item is not None and waiters is not None and request_id not in waiters:
                # Restore at the original FIFO position without rebuilding the view.
                heapq.heappush(self._restored_capacity_waiters, (item[0], request_id))

    def _waiting_admission_blocked(self, request: "Request") -> bool:
        return request.request_id in self._waiting_kv_lookup_blocked or (
            self._waiting_lora_blocked is not None
            and self._waiting_lora_blocked(request)
        )

    def _first_capacity_waiter(self) -> str | None:
        eligible = self._eligible_capacity_waiters
        waiters = self._capacity_waiters if eligible is None else eligible
        restored = self._restored_capacity_waiters
        while restored:
            order, request_id = restored[0]
            item = self._capacity_waiters.get(request_id)
            if (
                item is None
                or item[0] != order
                or self._waiting_admission_blocked(item[1])
            ):
                heapq.heappop(restored)
            else:
                break
        while waiters:
            request_id, (order, request) = next(iter(waiters.items()))
            if restored and restored[0][0] < order:
                return restored[0][1]
            if (
                request.status == RequestStatus.RUNNING
                or not self._waiting_admission_blocked(request)
            ):
                return request_id
            if eligible is None:
                eligible = waiters.copy()
                self._eligible_capacity_waiters = waiters = eligible
            waiters.popitem(last=False)
        return restored[0][1] if restored else None

    def _enqueue_capacity_waiter(
        self, request: "Request", *, first: bool = False
    ) -> None:
        request_id = request.request_id
        waiters = self._capacity_waiters
        if request_id in waiters and not first:
            return
        sequence = next(self._capacity_waiter_sequence)
        order = -sequence if first else sequence
        item = (order, request)
        waiters[request_id] = item
        eligible = self._eligible_capacity_waiters
        if eligible is not None:
            eligible[request_id] = item
        if first:
            waiters.move_to_end(request_id, last=False)
            if eligible is not None:
                eligible.move_to_end(request_id, last=False)

    def _remove_capacity_waiter(self, request_id: str) -> None:
        self._capacity_waiters.pop(request_id, None)
        if self._eligible_capacity_waiters is not None:
            self._eligible_capacity_waiters.pop(request_id, None)

    def _reclaim_waiting_admissions(
        self,
        extra: dict[str, int],
        *,
        blocked: Callable[["Request"], bool] | None = None,
    ) -> bool:
        # A running request may hold a scheduler slot a waiting owner needs.
        # A waiting request can only reclaim from owners blocked before EC admission.
        # Release logical claims while copies retain their physical pins.
        revoked: list[Request] = []
        reserved = False
        for owner in tuple(self._admission_claims):
            if owner.status == RequestStatus.RUNNING or (
                blocked is not None and not blocked(owner)
            ):
                continue
            self._release_admission(owner)
            revoked.append(owner)
            if self._cache.reserve(extra):
                reserved = True
                break
        if blocked is None:
            for owner in reversed(revoked):
                self._enqueue_capacity_waiter(owner, first=True)
        else:
            for owner in revoked:
                self._enqueue_capacity_waiter(owner)
        return reserved

    def _release_admission(
        self, request: "Request", *, leave_queue: bool = False
    ) -> None:
        request_id = request.request_id
        for key in self._admission_claims.pop(request, ()):
            self._cache.release_reservation(key)
        # The remote-wait budget measures a pending transfer, not a claim
        # tenure: it survives a reclaim and is cleared when the item
        # resolves or the request finishes.
        if not leave_queue:
            self._remove_capacity_waiter(request_id)

    def _runner_has_encoding(self, request: "Request", input_id: int) -> bool:
        return self._encoder_cache_query is not None and self._encoder_cache_query(
            request, input_id
        ) == request.get_num_encoder_embeds(input_id)

    def _admit_item(
        self,
        request: "Request",
        input_id: int,
        num_computed_tokens: int,
        now: float,
    ) -> bool:
        """Check one encoding, starting a remote read if needed.

        Returns:
            True if already computed, cached, or not remotely sourced. False
            while waiting for a read or cache space, including across retries.

        Raises:
            _RemoteUnavailable: The remote source is invalid, the read failed,
                or the item's total wait budget expired.

        """
        feature = request.mm_features[input_id]
        pos = feature.mm_position
        mm_hash = feature.identifier
        if pos.offset + pos.length <= num_computed_tokens:
            # Another occurrence of this hash can still be waiting on its READ.
            return True
        self._consume_tombstone(request.request_id, mm_hash)
        entry = self._cache.get(mm_hash)
        if entry is not None and entry.ready:
            # Local hit: upstream's update_state_after_alloc pins and
            # loads it through the same path as a natively cached entry.
            self._clear_remote_wait(request.request_id, mm_hash)
            return True
        remote = self._remote_announcement(request, mm_hash)
        if remote is None:
            return True
        if self._runner_has_encoding(request, input_id):
            self._clear_remote_wait(request.request_id, mm_hash)
            return True
        since = self._deferred_since.setdefault(mm_hash, {}).setdefault(
            request.request_id, now
        )
        self._check_remote_failure(request.request_id, mm_hash, since, now)
        if mm_hash in self._in_flight:
            # Do not attach newly arriving readers to an abandoned read whose
            # original readers all aborted; let the transfer settle and allow
            # new waiters to try their own announced producer if it fails.
            if self._in_flight_readers.get(mm_hash):
                self._in_flight_readers[mm_hash].add(request.request_id)
            return False
        if mm_hash in self._step_completed:
            return False

        self._check_read_quarantine(mm_hash, remote)
        if entry is not None:
            # Present but not ready and not being fetched: its blocks are
            # held by a quarantined/settling DMA and cannot be reused.
            return False

        size, shape = self._read_layout(mm_hash, remote, pos.get_num_embeds())
        try:
            started = self._start_xfer(mm_hash, remote, size, shape)
        except _RemoteUnavailable:
            raise
        except Exception as error:
            # Failed starts never reach the session results poll.
            self._record_counter(ECCPUMetricName.REMOTE_FAILURES)
            logger.exception(
                "EC consumer: failed to start NIXL xfer mm_hash=%s", mm_hash
            )
            raise _RemoteUnavailable("the read could not be started") from error
        if started:
            self._in_flight.add(mm_hash)
            self._in_flight_readers.setdefault(mm_hash, set()).add(request.request_id)
            self._in_flight_announcements[mm_hash] = remote
        return False

    def _check_read_quarantine(self, mm_hash: str, remote: dict[str, Any]) -> None:
        if self._data is not None:
            try:
                peer = (remote["peer_host"], int(remote["peer_port"]))
            except (KeyError, TypeError, ValueError, OverflowError) as error:
                raise _RemoteUnavailable(
                    "the announced peer address was unusable"
                ) from error
            if not self._data.can_submit_read(peer):
                raise _RemoteUnavailable(
                    "the peer has READs whose release is unconfirmed"
                )
        if mm_hash in self._quarantined_blocks:
            raise _RemoteUnavailable("the previous remote read is still quarantined")
        quarantined_blocks = sum(self._quarantined_blocks.values())
        # Leave room for local work when failed READs retain cache blocks.
        if 2 * quarantined_blocks >= self._region.num_blocks:
            raise _RemoteUnavailable(
                f"remote reads are paused while {quarantined_blocks} of "
                f"{self._region.num_blocks} cache blocks are quarantined"
            )

    def _clear_remote_wait(self, request_id: str, mm_hash: str) -> None:
        clocks = self._deferred_since.get(mm_hash)
        if clocks is not None:
            clocks.pop(request_id, None)
            if not clocks:
                del self._deferred_since[mm_hash]

    def _consume_tombstone(self, request_id: str, mm_hash: str) -> None:
        # Tombstones are scoped to the specific failed transfer's readers; a
        # later read started or completed by another request never clears or
        # recovers an already-tombstoned reader.
        owners = self._tombstones.get(mm_hash)
        if owners is not None and request_id in owners:
            owners.discard(request_id)
            if not owners:
                del self._tombstones[mm_hash]
            raise _RemoteUnavailable("the remote read failed")

    def _check_remote_failure(
        self, request_id: str, mm_hash: str, since: float, now: float
    ) -> None:
        if now - since > _ADMIT_DEFER_TIMEOUT_S:
            raise _RemoteUnavailable(f"the remote wait exceeded {now - since:.0f}s")
        self._consume_tombstone(request_id, mm_hash)

    def _read_layout(
        self, mm_hash: str, remote: dict[str, Any], num_embeds: int
    ) -> tuple[int, tuple[int, int]]:
        try:
            size = int(remote["size_bytes"])
            shape = tuple(int(dim) for dim in remote["shape"])
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise _RemoteUnavailable("the announced size was unusable") from error
        # The width is the producer's to report; the row count is not.
        if (
            len(shape) != 2
            or shape[0] != num_embeds
            or shape[1] <= 0
            or size <= 0
            or size != self._num_blocks(shape) * self._region.block_size_bytes
        ):
            logger.warning(
                "EC consumer: size mismatch mm_hash=%s announced=%d shape=%s "
                "expected %d rows",
                mm_hash,
                size,
                shape,
                num_embeds,
            )
            raise _RemoteUnavailable("the announced size was wrong")
        return size, (shape[0], shape[1])

    def _fail_or_fallback(
        self, request: "Request", feature: "MultiModalFeatureSpec", why: str
    ) -> bool:
        """Resolve an unavailable remote encoding and clear its wait budget.

        Returns:
            True if local media or embeddings are available, removing this
            item's remote announcement so subsequent steps do not retry it.
            False if only placeholder metadata (or no input) is available,
            recording the request for take_unavailable_requests() to drain.

        """
        mm_hash = feature.identifier
        self._clear_remote_wait(request.request_id, mm_hash)
        if self._metadata_resolver.has_encoder_input(feature):
            self._record_fallback(request, mm_hash)
            # Passthrough embeddings bypass the processor cache. SHM address
            # items therefore refer to media that the worker can encode.
            request.ec_transfer_params = dict(request.ec_transfer_params or {})
            request.ec_transfer_params.pop(mm_hash, None)
            if self._remote_encoder is not None:
                self._dispatch_fallbacks.setdefault(request.request_id, set()).add(
                    mm_hash
                )
            logger.warning(
                "EC consumer: request %s mm_hash=%s: %s; using local input",
                request.request_id,
                mm_hash,
                why,
            )
            return True
        if request.request_id not in self._unrecoverable:
            self._record_counter(ECCPUMetricName.UNAVAILABLE_REQUESTS)
        self._unrecoverable.add(request.request_id)
        logger.error(
            "EC consumer: request %s needs remote encoding mm_hash=%s but %s. "
            "No local model input is available; failing the request.",
            request.request_id,
            mm_hash,
            why,
        )
        return False

    def take_unavailable_requests(self) -> set[str]:
        """Return and clear IDs of requests that cannot obtain their encodings.

        The scheduler must abort these requests rather than leave them waiting.
        Requests that can fall back to local input are not included, and each
        recorded failure is returned only once.
        """
        if not self._unrecoverable:
            return set()
        failed = self._unrecoverable
        self._unrecoverable = set()
        return failed

    def _start_xfer(
        self,
        mm_hash: str,
        info: "dict[str, Any]",
        size_bytes: int,
        shape: tuple[int, int],
    ) -> bool:
        """Allocate a not-ready cache entry and start a NIXL READ into it.

        Returns True if the transfer was started. Returns False when the
        cache cannot accommodate the encoding for now; admission will retry
        it.

        Raises:
            _RemoteUnavailable: The encoding can never fit the whole region.

        """
        from vllm.distributed.ec_transfer.ec_connector.cpu.session import (
            ConsumerSession,
        )

        n_blocks = size_bytes // self._region.block_size_bytes
        if n_blocks > self._region.num_blocks:
            raise _RemoteUnavailable(
                f"the encoding needs {n_blocks} blocks but the shared region "
                f"holds only {self._region.num_blocks}"
            )
        addr = (info["peer_host"], int(info["peer_port"]))
        entry = self._cache.alloc(mm_hash, n_blocks, shape)
        if entry is None:
            logger.debug(
                "EC consumer: cache full for mm_hash=%s (%d blocks); deferring",
                mm_hash,
                n_blocks,
            )
            return False
        try:
            if addr not in self._sessions:
                zmq_conn = self._transport.connect(addr)
                assert self._compat_hash is not None
                self._sessions[addr] = ConsumerSession(
                    addr=addr,
                    zmq_conn=zmq_conn,
                    transport=self._transport,
                    data=self._data,
                    compat_hash=self._compat_hash,
                )
            deadline = time.monotonic() + self._ack_timeout_s
            self._sessions[addr].start_xfer(mm_hash, list(entry.block_ids), deadline)
        except Exception:
            self._cache.discard(mm_hash)
            raise
        logger.debug(
            "EC consumer: starting NIXL xfer mm_hash=%s from %s:%d blocks=%d",
            mm_hash,
            addr[0],
            addr[1],
            n_blocks,
        )
        return True

    def _poll_step(self) -> None:
        if self._remote_encoder is not None:
            self._poll_remote_encodes()
        now = time.monotonic()
        all_messages = self._transport.poll()
        for addr, session in list(self._sessions.items()):
            session.poll(all_messages.get(addr, []), now)
        for addr in self._transport.poll_dead():
            self._on_peer_down(addr)
        for session in self._sessions.values():
            self._process_session_results(session)
        self._poll_orphaned_xfers(now)

    def _process_session_results(self, session: Any) -> None:
        r = session.take_results()
        # Count shared reads once, even when several requests wait on a hash.
        for metric, total in (
            (ECCPUMetricName.REMOTE_HITS, len(r.completed)),
            (ECCPUMetricName.REMOTE_FAILURES, len(r.tombstoned) + len(r.quarantined)),
            (ECCPUMetricName.REMOTE_RETRIES, len(r.retryable)),
        ):
            if total:
                self._record_counter(metric, total)
        for mm_hash in r.completed:
            self._in_flight.discard(mm_hash)
            self._in_flight_readers.pop(mm_hash, None)
            self._in_flight_announcements.pop(mm_hash, None)
            self._cache.mark_ready(mm_hash)
            entry = self._cache.get(mm_hash)
            if entry is not None and entry.ready:
                self._deferred_since.pop(mm_hash, None)
            self._step_completed.add(mm_hash)
            logger.debug("EC consumer: NIXL xfer complete mm_hash=%s", mm_hash)
        for mm_hash in r.tombstoned:
            self._in_flight.discard(mm_hash)
            self._in_flight_announcements.pop(mm_hash, None)
            self._cache.discard(mm_hash)
            if readers := self._in_flight_readers.pop(mm_hash, None):
                self._tombstones.setdefault(mm_hash, set()).update(readers)
            logger.debug("EC consumer: NIXL xfer failed mm_hash=%s", mm_hash)
        for mm_hash in r.quarantined:
            # DMA still running: keep the blocks reserved (entry stays
            # not-ready, hence non-evictable) until the xfer settles.
            self._in_flight.discard(mm_hash)
            self._in_flight_announcements.pop(mm_hash, None)
            if readers := self._in_flight_readers.pop(mm_hash, None):
                self._tombstones.setdefault(mm_hash, set()).update(readers)
            entry = self._cache.get(mm_hash)
            if entry is not None:
                self._quarantined_blocks[mm_hash] = len(entry.block_ids)
                logger.warning(
                    "EC consumer: READ mm_hash=%s quarantined; %d of %d cache "
                    "blocks quarantined",
                    mm_hash,
                    sum(self._quarantined_blocks.values()),
                    self._region.num_blocks,
                )
        for mm_hash in r.retryable:
            # Release this attempt's blocks, retaining the request wait budget.
            self._in_flight.discard(mm_hash)
            self._in_flight_readers.pop(mm_hash, None)
            self._in_flight_announcements.pop(mm_hash, None)
            self._cache.discard(mm_hash)
            logger.debug(
                "EC consumer: NIXL xfer mm_hash=%s retryable; will re-request",
                mm_hash,
            )
        for mm_hash, _block_indices in r.settled:
            self._quarantined_blocks.pop(mm_hash, None)
            self._cache.discard(mm_hash)
            logger.debug(
                "EC consumer: quarantined NIXL xfer mm_hash=%s settled", mm_hash
            )

    def _on_peer_down(self, addr: Any) -> None:
        session = self._sessions.pop(addr, None)
        if session is None:
            return
        session.on_peer_down()
        self._process_session_results(session)
        # A READ still in flight may write into its blocks after the session
        # is gone, so keep polling it instead of letting close() drop it.
        self._orphaned_xfers.extend(session.take_quarantined())
        session.close()
        logger.info("EC consumer: producer peer down addr=%s", addr)

    def _poll_orphaned_xfers(self, now: float) -> None:
        from vllm.distributed.ec_transfer.ec_connector.cpu.session import XferState

        pending = []
        for xfer in self._orphaned_xfers:
            if xfer.poll(now) == XferState.SETTLED:
                self._quarantined_blocks.pop(xfer.mm_hash, None)
                self._cache.discard(xfer.mm_hash)
                logger.debug(
                    "EC consumer: orphaned NIXL xfer mm_hash=%s settled", xfer.mm_hash
                )
            else:
                pending.append(xfer)
        self._orphaned_xfers = pending

    def _promote_completed_reads(self) -> None:
        """Drain the just-completed set built during `_poll_step`.

        Reads are marked ready in `_process_session_results`, so a deferred
        request is re-admitted by `ensure_cache_available` and loaded through
        the same local path as a natively cached entry
        (`update_state_after_alloc` -> `_pending_loads`). No explicit
        pin/load bookkeeping is needed here beyond clearing the set.
        """
        self._step_completed.clear()

    def _num_blocks(self, shape: tuple[int, ...]) -> int:
        size_bytes = shape[0] * shape[1] * self._dtype.itemsize
        block_size = self._region.block_size_bytes
        return (size_bytes + block_size - 1) // block_size

    def _prepare_save(self, feature: "MultiModalFeatureSpec") -> None:
        if bypasses_encoder(self._vllm_config, feature.modality):
            return

        mm_hash = feature.identifier
        if self._is_producer and self._cache.get(mm_hash) is None:
            shape = (
                feature.mm_position.get_num_embeds(),
                get_encoder_output_width(self._vllm_config, feature.modality),
            )
            n_blocks = self._num_blocks(shape)
            if n_blocks > self._region.num_blocks:
                return
            entry = self._cache.alloc(mm_hash, n_blocks, shape)
            if entry is None and self._publication_pins:
                counts = Counter(
                    key for pins in self._publication_pins.values() for key in pins
                )
                keys = self._cache.pins_to_release_for_allocation(n_blocks, counts)
                if keys:
                    # Saves take priority over unpublished descriptors.
                    for req_id, pins in list(self._publication_pins.items()):
                        for key in pins & keys:
                            self._cache.unpin(key)
                        pins.difference_update(keys)
                        if not pins:
                            del self._publication_pins[req_id]
                    entry = self._cache.alloc(mm_hash, n_blocks, shape)
            if entry is not None:
                self._pending_saves[mm_hash] = list(entry.block_ids)

    def update_state_after_alloc(self, request: "Request", index: int) -> None:
        self.prepare_local_save(request, index)
        self.reserve_load(request, index)

    def prepare_local_save(self, request: "Request", index: int) -> None:
        pending = self._fallback_inputs.get(request.request_id)
        if pending and request.mm_features[index].identifier in pending:
            pending.remove(request.mm_features[index].identifier)
            # Passthrough embeddings use the same scheduling path as media.
            feature = request.mm_features[index]
            if not feature.data or f"{feature.modality}_embeds" not in feature.data:
                self._record_counter(ECCPUMetricName.LOCAL_RECOMPUTES)
        self._prepare_save(request.mm_features[index])

    def reserve_load(self, request: "Request", index: int) -> None:
        mm_hash = request.mm_features[index].identifier
        if self._is_consumer and mm_hash not in self._pending_loads:
            entry = self._cache.get(mm_hash)
            if entry is not None and entry.ready:
                assert entry.shape is not None
                self._cache.pin(mm_hash)
                transfer_id = self._next_transfer_id
                self._next_transfer_id += 1
                self._pending_loads[mm_hash] = (
                    transfer_id,
                    list(entry.block_ids),
                    entry.shape,
                )
                self._load_acks[transfer_id] = (mm_hash, self._expected_load_reports)

    def cancel_pending_load(self, identifier: str) -> bool:
        load = self._pending_loads.pop(identifier, None)
        if load is None:
            return False
        transfer_id, _, _ = load
        del self._load_acks[transfer_id]
        self._cache.unpin(identifier)
        return True

    def _prepare_republishes(self, scheduler_output: "SchedulerOutput") -> None:
        freed_hashes = set(scheduler_output.free_encoder_mm_hashes)
        for request, candidates in self._republish_candidates.items():
            num_tokens = scheduler_output.num_scheduled_tokens.get(request.request_id)
            if not num_tokens:
                continue
            # The scheduler advances the request's token cursor after building
            # connector metadata.
            start = request.num_computed_tokens
            end = start + num_tokens
            for i in candidates:
                feature = request.mm_features[i]
                if feature.identifier in freed_hashes:
                    continue
                pos = feature.mm_position
                first = max(0, start - pos.offset)
                last = min(pos.length, end - pos.offset)
                if first >= last:
                    continue
                embed_start, embed_end = pos.get_embeds_indices_in_range(first, last)
                if embed_start < embed_end:
                    self._prepare_save(feature)

    def build_connector_meta(
        self, scheduler_output: "SchedulerOutput"
    ) -> ECCPUConnectorMetadata:
        meta = ECCPUConnectorMetadata(collect_stats=self._collect_stats)
        if self._is_producer:
            # CPU loads are already pinned, so republishing can only evict
            # entries that aren't needed by those loads.
            if self._republish_candidates:
                self._prepare_republishes(scheduler_output)
            self._republish_candidates.clear()
            if self._nixl_enabled and self._producer_session is not None:
                self._producer_session.poll_step()
            meta.saves = self._pending_saves
            self._pending_saves = {}
        if self._is_consumer:
            if self._nixl_enabled:
                # No request was admitted this step, so poll reads here.
                if self._first_in_batch and self._transport is not None:
                    self._poll_step()
                self._promote_completed_reads()
            meta.loads = self._pending_loads
            # EmbeddingCache.alloc sorts the unique block IDs of each entry.
            meta.load_blocks_sorted = True
            self._pending_loads = {}
        if self._nixl_enabled:
            self._first_in_batch = True
        self.set_waiting_lora_blocked(None)
        return meta

    def update_connector_output(self, connector_output: "ECConnectorOutput") -> None:
        """Apply the worker's memcpy-completion report to the cache.

        Completed saves become safe to mark ready. A load is unpinned once
        every participating rank has reported its transfer id; reports for a
        transfer that has already been released, or for one this scheduler
        never dispatched, are ignored.
        """
        meta = connector_output.ec_connector_worker_meta
        if not isinstance(meta, ECCPUWorkerMetadata):
            return
        for mm_hash in meta.completed_saves:
            entry = self._cache.get(mm_hash)
            if entry is None:
                logger.debug(
                    "EC producer: worker reported completed save for unknown "
                    "mm_hash=%s (already discarded/evicted?)",
                    mm_hash,
                )
            elif not entry.ready:
                self._cache.mark_ready(mm_hash)
                logger.debug("EC producer: mm_hash=%s marked ready", mm_hash)
        for transfer_id in meta.completed_loads:
            pending = self._load_acks.get(transfer_id)
            if pending is None:
                continue
            mm_hash, outstanding = pending
            if outstanding > 1:
                self._load_acks[transfer_id] = (mm_hash, outstanding - 1)
                continue
            # Drop the entry before unpinning so a replayed report is treated
            # as stale rather than releasing the pin a second time.
            del self._load_acks[transfer_id]
            self._cache.unpin(mm_hash)
            logger.debug("EC consumer: mm_hash=%s unpinned after load", mm_hash)

    def take_events(self) -> list["ECCacheEvent"]:
        return self._cache.take_events()

    def has_pending_push_work(self) -> bool:
        """Keep the engine stepping so this connector's polls keep running.

        With NIXL enabled the engine tick is the only driver of
        `ProducerSession.poll_step()`, and a producer's work arrives from a
        remote consumer, so nothing local would otherwise wake it. Without NIXL
        this only has to outlive dispatched saves and loads, so the engine can
        quiesce once the worker has confirmed them. The keep-alive is dropped
        once shutdown is requested.
        """
        keep_alive = self._nixl_enabled and not self._shutdown_requested
        # Teardown retains the mapping for quarantined READs that cannot settle.
        # Keep draining ordinary saves, loads, and transfers.
        quarantined = (
            self._quarantined_blocks.keys() if self._shutdown_requested else None
        )
        return (
            keep_alive
            or self._cache.has_unready_entries(excluding=quarantined)
            or bool(self._load_acks)
            or (
                self._producer_session is not None
                and self._producer_session.has_in_flight()
            )
        )

    def request_shutdown(self) -> None:
        self._shutdown_requested = True
        if self._producer_session is not None:
            self._producer_session.stop_granting()

    def request_finished(
        self, request: "Request"
    ) -> tuple[bool, "dict[str, Any] | None"]:
        self._release_admission(request)
        if self._remote_encoder is not None:
            self._remote_encoder.cancel_request(request.request_id)
        self._dispatched_hashes.pop(request, None)
        self._dispatch_fallbacks.pop(request.request_id, None)
        self._fallback_inputs.pop(request.request_id, None)
        self._capacity_fallbacks.pop(request, None)
        self._waiting_kv_lookup_blocked.discard(request.request_id)
        for feature in request.mm_features:
            mm_hash = feature.identifier
            self._clear_remote_wait(request.request_id, mm_hash)
            readers = self._in_flight_readers.get(mm_hash)
            if readers is not None:
                readers.discard(request.request_id)
                if not readers:
                    del self._in_flight_readers[mm_hash]
            owners = self._tombstones.get(mm_hash)
            if owners is not None:
                owners.discard(request.request_id)
                if not owners:
                    del self._tombstones[mm_hash]
            claim = self._publication_rows.get(mm_hash)
            if claim is not None:
                claim[1].discard(request.request_id)
                if not claim[1]:
                    del self._publication_rows[mm_hash]
        if not (self._nixl_enabled and self._is_producer):
            return False, None
        if not request.mm_features:
            return False, None

        try:
            return False, self._build_transfer_params(request)
        finally:
            for mm_hash in self._publication_pins.pop(request.request_id, ()):
                self._cache.unpin(mm_hash)

    def _build_transfer_params(self, request: "Request") -> dict[str, Any]:
        items = collect_ec_item_metadata(request.mm_features, self._metadata_resolver)
        for mm_hash, item in items.items():
            entry = self._cache.get(mm_hash)
            if (
                entry is None
                or entry.stale
                or entry.shape is None
                or any(
                    entry.shape[0]
                    != request.mm_features[i].mm_position.get_num_embeds()
                    for i in item["item_indices"]
                )
            ):
                # Keep the original media when the cached encoding is unusable.
                item["metadata"] = {}
                item["unavailable"] = True
                logger.debug(
                    "EC producer: mm_hash=%s unavailable at request_finished; "
                    "announcing no metadata so the media is not rewritten away",
                    mm_hash,
                )
                continue
            # Announce even if the save's GPU->mmap copy hasn't been
            # confirmed complete yet: a not-ready entry can't be evicted, so
            # it will still be here by the time a consumer's XferReq arrives.
            # A read arriving before the save lands is NACKed NACK_NOT_READY,
            # which the consumer retries on a later step rather than treating
            # as a miss.
            size_bytes = len(entry.block_ids) * self._region.block_size_bytes
            item.update(
                peer_host=self._peer_host,
                peer_port=self._peer_port,
                size_bytes=size_bytes,
                shape=list(entry.shape),
            )
        logger.debug(
            "EC producer: announcing NIXL-readable encodings req_id=%s items=%s",
            request.request_id,
            items,
        )
        return items

    def reset(self) -> None:
        """Stop serving encodings computed before a model weight update.

        Entries a load, save or remote read still holds stay allocated until
        released, but are never served again (see `EmbeddingCache.reset`).
        """
        # Release scheduler-owned admission state before the cache stales the
        # entries: a stale entry never re-enters the ready path, so its
        # admission pin is only released here. Waiters without claims are
        # dropped the same way; every waiting request re-reserves on its next
        # scheduling pass. In-flight transfers keep their physical ownership
        # and settle through the regular completion paths (mark_ready, unpin,
        # discard), which drop their stale entries.
        for request in list(self._admission_claims):
            self._release_admission(request)
        if self._remote_encoder is not None:
            self._remote_encoder.reset()
        for req, hashes in self._dispatched_hashes.items():
            if req.ec_transfer_params:
                req.ec_transfer_params = {
                    k: v for k, v in req.ec_transfer_params.items() if k not in hashes
                }
        self._dispatched_hashes.clear()
        self._dispatch_fallbacks.clear()
        self._in_flight_announcements.clear()
        self._capacity_waiters.clear()
        self._fallback_inputs.clear()
        self._capacity_fallbacks.clear()
        self._waiting_kv_lookup_blocked.clear()
        self.set_waiting_lora_blocked(None)
        self._cache.reset()
        # Publication pins have no in-flight copy to protect after invalidation.
        for pins in self._publication_pins.values():
            for mm_hash in pins:
                self._cache.unpin(mm_hash)
        self._publication_pins.clear()
        self._publication_rows.clear()

    def shutdown(self) -> None:
        for request in tuple(self._admission_claims):
            self._release_admission(request)
        self._capacity_waiters.clear()
        self._capacity_fallbacks.clear()
        self._waiting_kv_lookup_blocked.clear()
        self.set_waiting_lora_blocked(None)
        self._pending_saves.clear()
        self._publication_pins.clear()
        self._publication_rows.clear()
        self._republish_candidates.clear()
        self._pending_loads.clear()
        self._load_acks.clear()
        self._deferred_since.clear()
        self._dispatched_hashes.clear()
        self._dispatch_fallbacks.clear()
        self._in_flight_announcements.clear()

        self._is_producer = False
        self._is_consumer = False

        if self._nixl_enabled:
            self._teardown_nixl()

        try:
            self._region.cleanup(keep_mapping=self._region_in_use)
        except Exception:
            logger.debug("ec: region cleanup failed", exc_info=True)

        if self._remote_encoder is not None:
            self._remote_encoder.close()
            self._remote_encoder = None

    def _teardown_nixl(self) -> None:
        """Close the control sockets and release the NIXL agent.

        Guards each step and clears what it releases, so it is safe on a
        scheduler whose NIXL setup failed part-way and safe to call twice.
        The shared region is not touched — shutdown() owns that.
        """
        if self._producer_session is not None:
            try:
                self._producer_session.close()
            except Exception:
                logger.debug("ec: producer session close failed", exc_info=True)
            self._producer_session = None

        for session in list(self._sessions.values()):
            try:
                session.close()
            except Exception:
                logger.debug("ec: consumer session close failed", exc_info=True)
        self._sessions.clear()

        for xfer in self._orphaned_xfers:
            try:
                xfer.release()
            except Exception:
                logger.debug("ec: orphaned xfer release failed", exc_info=True)
        self._orphaned_xfers.clear()

        if self._transport is not None:
            try:
                self._transport.close()
            except Exception:
                logger.debug("ec: client transport close failed", exc_info=True)
            self._transport = None

        if self._data is not None:
            try:
                self._data.deregister()
            except Exception:
                logger.debug("ec: deregister failed", exc_info=True)
            # A transfer it could not cancel may still write into the region;
            # the transport keeps itself alive, shutdown() keeps the mapping.
            try:
                self._region_in_use = self._data.region_in_use()
            except Exception:
                # Fail closed: if we cannot confirm the region is idle, keep it
                # mapped until exit so an in-flight RDMA write cannot fault.
                self._region_in_use = True
                logger.warning(
                    "ec: region_in_use check failed; keeping region mapped",
                    exc_info=True,
                )
            self._data = None
