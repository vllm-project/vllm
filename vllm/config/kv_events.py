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

    grpc_snapshot: bool = True
    """Whether the Rust frontend keeps the blocks the GPU cache holds, so that
    its gRPC `KvEvents.SubscribeKvEvents` can start with them. Enabled whenever
    `enable_kv_cache_events` is True; set to False to opt out and avoid
    frontend memory overhead for tracked blocks. Only the Rust frontend with a
    gRPC port uses it.
    """

    _frontend_endpoint: str | None = None
    """Private address the Rust frontend reads events from, bound in addition
    to `endpoint`. Set from the engine's startup handshake, not by users."""

    # Dataclasses collect base fields in reverse MRO, so the toggle stays first.
    @property
    def enable_events(self) -> bool:
        return self.enable_kv_cache_events
