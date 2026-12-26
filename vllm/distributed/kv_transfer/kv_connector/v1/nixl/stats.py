# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stats and Prometheus metrics for the NIXL connector."""

import copy
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.metrics.utils import create_metric_per_engine

if TYPE_CHECKING:
    from vllm.distributed.nixl_utils import nixlXferTelemetry


@dataclass
class NixlKVConnectorStats(KVConnectorStats):
    """Container for transfer performance metrics."""

    def __post_init__(self):
        if not self.data:
            # Empty container init, no data is passed in.
            self.reset()

    def reset(self):
        # Must be serializable
        self.data: dict[str, list[float | int]] = {
            "transfer_duration": [],
            "post_duration": [],
            "bytes_transferred": [],
            "num_descriptors": [],
            "num_failed_transfers": [],
            "num_failed_notifications": [],
            "num_failed_handshakes": [],
            "num_kv_expired_reqs": [],
            "num_notifications_after_expiry": [],
            "num_declined_expired_reads": [],
            # Snapshots of what finished requests hold; only the last one counts.
            "pinned_requests": [],
            "pinned_blocks": [],
            "pinned_blocks_top_decoder": [],
        }

    def record_transfer(self, res: "nixlXferTelemetry | None"):
        # Keep metrics units consistent with rest of the code: time us->s
        if res is None:
            return
        self.data["transfer_duration"].append(res.xferDuration / 1e6)
        self.data["post_duration"].append(res.postDuration / 1e6)
        self.data["bytes_transferred"].append(res.totalBytes)
        self.data["num_descriptors"].append(res.descCount)

    def record_failed_transfer(self):
        """Record a failed NIXL transfer operation."""
        self.data["num_failed_transfers"].append(1)

    def record_failed_notification(self):
        """Record a failed NIXL notification (send_notif)."""
        self.data["num_failed_notifications"].append(1)

    def record_failed_handshake(self):
        """Record a failed NIXL handshake."""
        self.data["num_failed_handshakes"].append(1)

    def record_kv_expired_req(self):
        """Record a request that had its KV blocks expire."""
        self.data["num_kv_expired_reqs"].append(1)

    def record_notification_after_expiry(self):
        """Record a completion notification that arrived after its request expired."""
        self.data["num_notifications_after_expiry"].append(1)

    def record_declined_expired_read(self):
        """Record a remote read declined because the remote's lease ran out."""
        self.data["num_declined_expired_reads"].append(1)

    def set_pinned(self, num_requests: int, num_blocks: int, num_top_decoder: int):
        """Report what finished requests hold for a remote read now."""
        self.data["pinned_requests"] = [num_requests]
        self.data["pinned_blocks"] = [num_blocks]
        self.data["pinned_blocks_top_decoder"] = [num_top_decoder]

    def clone_and_reset(self) -> "NixlKVConnectorStats":
        old = copy.copy(self)
        self.reset()
        return old

    def is_empty(self) -> bool:
        # Do not discard metrics update that are entirely failures related.
        return (
            self.num_successful_transfers == 0
            and len(self.data["num_failed_transfers"]) == 0
            and len(self.data["num_failed_notifications"]) == 0
            and len(self.data["num_failed_handshakes"]) == 0
            and len(self.data["num_kv_expired_reqs"]) == 0
            and len(self.data["num_notifications_after_expiry"]) == 0
            and len(self.data["num_declined_expired_reads"]) == 0
            and len(self.data["pinned_requests"]) == 0
        )

    def aggregate(self, other: KVConnectorStats) -> KVConnectorStats:
        if not other.is_empty():
            for k, v in other.data.items():
                accumulator = self.data[k]
                assert isinstance(accumulator, list)
                if v and k.startswith("pinned_"):
                    accumulator.clear()
                accumulator.extend(v)
        return self

    def reduce(self) -> dict[str, int | float]:
        # Compute compact representative stats suitable for CLI logging.
        # Failure counts are reported on every interval: transfer, handshake
        # and notification failures are grouped as sporadic
        # lower-transport-layer events, while KV expiry is reported separately
        # as it is an actionable autoscaler signal rather than a transport
        # issue. Notifications arriving after expiry are surfaced too, as the
        # reader may have consumed KV blocks that were already reused. Declined
        # expired reads are the consumer-side view of expiry.
        failure_counts = {
            "Num failed transfers": len(self.data["num_failed_transfers"])
            + len(self.data["num_failed_handshakes"])
            + len(self.data["num_failed_notifications"]),
            "Num KV expired reqs": len(self.data["num_kv_expired_reqs"]),
            "Num notifs after expiry": len(self.data["num_notifications_after_expiry"]),
            "Num declined expired reads": len(self.data["num_declined_expired_reads"]),
        }
        if self.num_successful_transfers == 0 and not any(failure_counts.values()):
            # Only pin snapshots, which are gauges: nothing happened to log.
            return {}
        if self.num_successful_transfers == 0:
            # Timing / throughput stats only cover successful transfers. If
            # all requests in the interval were unsuccessful, the failure
            # counts above still surface what happened.
            return {
                "Num successful transfers": 0,
                "Avg xfer time (ms)": 0,
                "P90 xfer time (ms)": 0,
                "Avg post time (ms)": 0,
                "P90 post time (ms)": 0,
                "Avg MB per transfer": 0,
                "Throughput (MB/s)": 0,
                "Avg number of descriptors": 0,
                **failure_counts,
            }

        xfer_time = np.asarray(self.data["transfer_duration"])
        post_time = np.asarray(self.data["post_duration"])
        # Convert to MB for CLI logging.
        mb = np.asarray(self.data["bytes_transferred"]) / 2**20
        descs = np.asarray(self.data["num_descriptors"], dtype=np.uint32)
        n = len(descs)
        assert n == self.num_successful_transfers

        total_mb = mb.sum()
        avg_mb = total_mb / n

        total_time_seconds = xfer_time.sum()
        throughput_mb_s = total_mb / total_time_seconds

        return {
            "Num successful transfers": n,
            "Avg xfer time (ms)": round(xfer_time.mean().item() * 1e3, 3),
            "P90 xfer time (ms)": round(np.percentile(xfer_time, 90).item() * 1e3, 3),
            "Avg post time (ms)": round(post_time.mean().item() * 1e3, 3),
            "P90 post time (ms)": round(np.percentile(post_time, 90).item() * 1e3, 3),
            "Avg MB per transfer": round(avg_mb.item(), 3),
            "Throughput (MB/s)": round(throughput_mb_s.item(), 3),
            "Avg number of descriptors": round(descs.mean().item(), 1),
            **failure_counts,
        }

    @property
    def num_successful_transfers(self) -> int:
        return len(self.data["transfer_duration"])


class PinnedBlocks:
    """GPU blocks that finished requests hold until a remote instance has their
    KV. Core frees them once the connector reports the request as sent."""

    def __init__(self) -> None:
        self._block_ids: dict[str, list[int]] = {}
        # The decoder that each request waits for, once it is known.
        self._decoders: dict[str, str] = {}
        # How many of these requests hold each block, for all of them (None) and
        # per decoder.
        self._num_holders: defaultdict[str | None, Counter[int]] = defaultdict(Counter)
        self._changed = False

    def add(self, req_id: str, block_ids: Iterable[Iterable[int]]) -> None:
        """Pin a request's blocks, given per KV cache group."""
        pinned = [b for group in block_ids for b in group if b != NULL_BLOCK_ID]
        self._block_ids[req_id] = pinned
        self._num_holders[None].update(pinned)
        self._changed = True

    def set_decoder(self, req_id: str, decoder: str) -> None:
        """Count a request's blocks for the decoder that renewed its lease."""
        current = self._decoders.get(req_id)
        # A smaller name of the same decoder may arrive later (see
        # NixlConnectorWorkerMetadata).
        if req_id not in self._block_ids or (current and current <= decoder):
            return
        if current:
            self._release(req_id, current)
        self._decoders[req_id] = decoder
        self._num_holders[decoder].update(self._block_ids[req_id])
        self._changed = True

    def remove(self, req_id: str) -> None:
        if req_id not in self._block_ids:
            return
        self._release(req_id, None)
        if decoder := self._decoders.pop(req_id, None):
            self._release(req_id, decoder)
        del self._block_ids[req_id]
        self._changed = True

    def _release(self, req_id: str, decoder: str | None) -> None:
        holders = self._num_holders[decoder]
        for block_id in self._block_ids[req_id]:
            holders[block_id] -= 1
            if not holders[block_id]:
                del holders[block_id]
        if not holders:
            del self._num_holders[decoder]

    def take_stats(self) -> NixlKVConnectorStats | None:
        """Return the current numbers if they changed since the last call."""
        if not self._changed:
            return None
        self._changed = False
        stats = NixlKVConnectorStats()
        num_blocks = {decoder: len(h) for decoder, h in self._num_holders.items()}
        num_total = num_blocks.pop(None, 0)
        num_top_decoder = max(num_blocks.values(), default=0)
        stats.set_pinned(len(self._block_ids), num_total, num_top_decoder)
        return stats


class NixlPromMetrics(KVConnectorPromMetrics):
    def __init__(
        self,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ):
        super().__init__(vllm_config, metric_types, labelnames, per_engine_labelvalues)

        buckets = [
            0.001,
            0.005,
            0.01,
            0.025,
            0.05,
            0.075,
            0.1,
            0.2,
            0.3,
            0.5,
            0.75,
            1.0,
            5.0,
        ]
        nixl_histogram_xfer_time = self._histogram_cls(
            name="vllm:nixl_xfer_time_seconds",
            documentation="Histogram of transfer duration for NIXL KV Cache transfers.",
            buckets=buckets[1:],
            labelnames=labelnames,
        )
        self.nixl_histogram_xfer_time = create_metric_per_engine(
            nixl_histogram_xfer_time, self.per_engine_labelvalues
        )
        nixl_histogram_post_time = self._histogram_cls(
            name="vllm:nixl_post_time_seconds",
            documentation="Histogram of transfer post time for NIXL KV"
            " Cache transfers.",
            buckets=buckets,
            labelnames=labelnames,
        )
        self.nixl_histogram_post_time = create_metric_per_engine(
            nixl_histogram_post_time, self.per_engine_labelvalues
        )
        # uniform 2kb to 16gb range
        buckets = [2 ** (10 + i) for i in range(1, 25, 2)]
        nixl_histogram_bytes_transferred = self._histogram_cls(
            name="vllm:nixl_bytes_transferred",
            documentation="Histogram of bytes transferred per NIXL KV Cache transfers.",
            buckets=buckets,
            labelnames=labelnames,
        )
        self.nixl_histogram_bytes_transferred = create_metric_per_engine(
            nixl_histogram_bytes_transferred, self.per_engine_labelvalues
        )
        buckets = [
            10,
            20,
            30,
            50,
            75,
            100,
            200,
            400,
            1000,
            2000,
            4000,
            10000,
            20000,
            50000,
        ]
        nixl_histogram_num_descriptors = self._histogram_cls(
            name="vllm:nixl_num_descriptors",
            documentation="Histogram of number of descriptors per NIXL"
            "  KV Cache transfers.",
            buckets=buckets,
            labelnames=labelnames,
        )
        self.nixl_histogram_num_descriptors = create_metric_per_engine(
            nixl_histogram_num_descriptors, self.per_engine_labelvalues
        )
        counter_nixl_num_failed_transfers = self._counter_cls(
            name="vllm:nixl_num_failed_transfers",
            documentation="Number of failed NIXL KV Cache transfers, including"
            " handshake and notification failures. NOTE: KV expiry is tracked"
            " separately in vllm:nixl_num_kv_expired_reqs.",
            labelnames=labelnames,
        )
        self.counter_nixl_num_failed_transfers = create_metric_per_engine(
            counter_nixl_num_failed_transfers, self.per_engine_labelvalues
        )

        counter_nixl_num_failed_notifications = self._counter_cls(
            name="vllm:nixl_num_failed_notifications",
            documentation="Number of failed NIXL KV Cache notifications. "
            "Retained for compatibility; these failures are also included in "
            "vllm:nixl_num_failed_transfers.",
            labelnames=labelnames,
        )
        self.counter_nixl_num_failed_notifications = create_metric_per_engine(
            counter_nixl_num_failed_notifications, self.per_engine_labelvalues
        )

        counter_nixl_num_kv_expired_reqs = self._counter_cls(
            name="vllm:nixl_num_kv_expired_reqs",
            documentation="Number of requests that had their KV expire. "
            "NOTE: This metric is tracked on the P instance.",
            labelnames=labelnames,
        )
        self.counter_nixl_num_kv_expired_reqs = create_metric_per_engine(
            counter_nixl_num_kv_expired_reqs, self.per_engine_labelvalues
        )

        counter_nixl_num_notifications_after_expiry = self._counter_cls(
            name="vllm:nixl_num_notifications_after_expiry",
            documentation="Number of completion notifications for requests that "
            "were no longer tracked, usually because their KV lease expired. The "
            "KV blocks may have been reused before the transfer finished. Counted "
            "per notification (one per remote rank), not per request.",
            labelnames=labelnames,
        )
        self.counter_nixl_num_notifications_after_expiry = create_metric_per_engine(
            counter_nixl_num_notifications_after_expiry, self.per_engine_labelvalues
        )

        counter_nixl_num_declined_expired_reads = self._counter_cls(
            name="vllm:nixl_num_declined_expired_reads",
            documentation="Number of remote KV reads declined because the remote "
            "had released the blocks (lease expired) before the read. Each one "
            "is a request that follows kv_load_failure_policy. NOTE: This metric "
            "is tracked on the reading (consumer) instance.",
            labelnames=labelnames,
        )
        self.counter_nixl_num_declined_expired_reads = create_metric_per_engine(
            counter_nixl_num_declined_expired_reads, self.per_engine_labelvalues
        )

        gauge_nixl_pinned_requests = self._gauge_cls(
            name="vllm:nixl_pinned_requests",
            documentation="Number of finished requests whose KV blocks are held for "
            "a remote read.",
            multiprocess_mode="mostrecent",
            labelnames=labelnames,
        )
        self.gauge_nixl_pinned_requests = create_metric_per_engine(
            gauge_nixl_pinned_requests, self.per_engine_labelvalues
        )

        gauge_nixl_pinned_blocks = self._gauge_cls(
            name="vllm:nixl_pinned_blocks",
            documentation="Number of GPU KV cache blocks held for remote reads. A "
            "block shared by several finished requests counts once.",
            multiprocess_mode="mostrecent",
            labelnames=labelnames,
        )
        self.gauge_nixl_pinned_blocks = create_metric_per_engine(
            gauge_nixl_pinned_blocks, self.per_engine_labelvalues
        )

        gauge_nixl_pinned_blocks_top_decoder = self._gauge_cls(
            name="vllm:nixl_pinned_blocks_top_decoder",
            documentation="Number of the blocks in vllm:nixl_pinned_blocks that "
            "wait for the decoder that holds the most.",
            multiprocess_mode="mostrecent",
            labelnames=labelnames,
        )
        self.gauge_nixl_pinned_blocks_top_decoder = create_metric_per_engine(
            gauge_nixl_pinned_blocks_top_decoder, self.per_engine_labelvalues
        )

    def observe(self, transfer_stats_data: dict[str, Any], engine_idx: int = 0):
        for prom_obj, list_item_key in zip(
            [
                self.nixl_histogram_xfer_time,
                self.nixl_histogram_post_time,
                self.nixl_histogram_bytes_transferred,
                self.nixl_histogram_num_descriptors,
            ],
            [
                "transfer_duration",
                "post_duration",
                "bytes_transferred",
                "num_descriptors",
            ],
        ):
            for list_item in transfer_stats_data[list_item_key]:
                prom_obj[engine_idx].observe(list_item)
        for counter_obj, counter_item_keys in zip(
            [
                self.counter_nixl_num_failed_transfers,
                self.counter_nixl_num_failed_notifications,
                self.counter_nixl_num_kv_expired_reqs,
                self.counter_nixl_num_notifications_after_expiry,
                self.counter_nixl_num_declined_expired_reads,
            ],
            [
                # Transfer, handshake and notification failures are grouped:
                # all are sporadic lower-transport-layer events. KV expiry is
                # reported separately as it signals autoscaler behavior, not
                # transport health.
                (
                    "num_failed_transfers",
                    "num_failed_handshakes",
                    "num_failed_notifications",
                ),
                ("num_failed_notifications",),
                ("num_kv_expired_reqs",),
                ("num_notifications_after_expiry",),
                ("num_declined_expired_reads",),
            ],
        ):
            for counter_item_key in counter_item_keys:
                for list_item in transfer_stats_data[counter_item_key]:
                    counter_obj[engine_idx].inc(list_item)

        for gauge_obj, snapshot_key in (
            (self.gauge_nixl_pinned_requests, "pinned_requests"),
            (self.gauge_nixl_pinned_blocks, "pinned_blocks"),
            (self.gauge_nixl_pinned_blocks_top_decoder, "pinned_blocks_top_decoder"),
        ):
            if snapshots := transfer_stats_data[snapshot_key]:
                gauge_obj[engine_idx].set(snapshots[-1])
