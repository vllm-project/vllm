# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from typing import Literal

from vllm.config.utils import config


@config
class PublisherConfig:
    """Transport settings shared by all cache event publishers.

    Subclasses add the switch that gates the events they publish and override
    `enable_events`, which resolves `publisher` to "null" when they are off.
    """

    publisher: Literal["null", "zmq"] = None  # type: ignore[assignment]
    """The publisher to use for publishing cache events. Can be "null", "zmq".
    """

    endpoint: str = "tcp://*:5557"
    """The zmq endpoint to use for publishing cache events.
    """

    replay_endpoint: str | None = None
    """The zmq endpoint to use for replaying cache events.
    """

    buffer_steps: int = 10_000
    """The number of steps to cache for replay endpoint. Will only save
    events from the last N steps for the replay endpoint.

    The replay socket's send high-water mark is 2 * (buffer_steps + 1).
    """

    hwm: int = 100_000
    """The zmq high water mark for the event publisher. After queueing N events,
    events will start dropping if the consumer is not keeping up.
    """

    max_queue_size: int = 100_000
    """The maximum number of events to queue while waiting for publishing.
    """

    topic: str = ""
    """The topic to use for the event publisher. Consumers can subscribe to
    this topic to receive events.
    """

    @property
    def enable_events(self) -> bool:
        """Whether the events gated by this config are enabled."""
        return True

    def __post_init__(self):
        if self.publisher is None:
            self.publisher = "zmq" if self.enable_events else "null"


@config
class _KVEventsToggle:
    """The original first positional argument of `KVEventsConfig`."""

    enable_kv_cache_events: bool = False
    """If True, enable KV cache events for tracking block storage and removal.
    Events can be published externally by zmq using the event publisher config.
    """


@config
class KVEventsConfig(PublisherConfig, _KVEventsToggle):
    """Configuration for KV event publishing."""

    _frontend_endpoint: str | None = None
    """Private address the Rust frontend reads events from, bound in addition
    to `endpoint`. Set from the engine's startup handshake, not by users."""

    enable_kv_event_metadata: bool = False
    """Include logical source and known resource sharing scope in KV events.
    Effective only when `enable_kv_cache_events` is true. When False, both
    fields are omitted.
    """

    snapshot_endpoint: str | None = None
    """The zmq ROUTER endpoint that serves snapshots of the current KV cache
    state, so a consumer that starts late can catch up and then follow the live
    stream. Setting it also adds a publisher identity to every live batch and
    sends an empty batch every second while idle. See the KV event snapshots
    docs for the protocol.
    """

    snapshot_max_blocks: int = 1_000_000
    """The most block records the snapshot recorder keeps, and separately the
    most live block references across all tiers. Going over either stops
    snapshots until the engine restarts.
    """

    snapshot_max_response_bytes: int = 256 * 1024 * 1024
    """The most encoded bytes in one snapshot reply. A larger snapshot stops
    snapshots until the engine restarts.
    """

    # Dataclasses collect base fields in reverse MRO, so the toggle stays first.
    @property
    def enable_events(self) -> bool:
        return self.enable_kv_cache_events

    @property
    def metadata_enabled(self) -> bool:
        return self.enable_kv_cache_events and self.enable_kv_event_metadata
