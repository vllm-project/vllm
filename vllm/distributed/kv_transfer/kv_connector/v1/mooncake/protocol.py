# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
from bisect import bisect_right
from enum import IntEnum
from itertools import pairwise

import msgspec

from vllm.distributed.kv_transfer.kv_connector.utils import (
    EngineId,
    SerializedLayerMetaTensors,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.metadata import (
    ReqId,
    TransferId,
    WorkerKey,
)


class TransferRegion(msgspec.Struct, frozen=True, array_like=True):
    """Registered bytes of one layer in one kernel block."""

    layer_name: str
    base_addr: int
    block_stride: int
    page_size: int
    group_index: int = 0
    row_offset: int = 0
    span_offsets: tuple[int, ...] = ()
    views: SerializedLayerMetaTensors = msgspec.field(default_factory=dict)

    @property
    def contiguous(self) -> bool:
        return not self.span_offsets

    @property
    def row(self) -> tuple[int, int]:
        """Start and stride of the block row containing this layer."""
        return self.base_addr - self.row_offset, self.block_stride

    def validate_views(self) -> None:
        if not self.views:
            raise ValueError(f"Missing or incompatible TP views for {self.layer_name}")
        offsets = self.span_offsets or (0,)
        size, remainder = divmod(self.page_size, len(offsets))
        if (
            remainder
            or not 0 < size <= self.block_stride
            or offsets[0] != 0
            or any(b - a < size for a, b in pairwise(offsets))
        ):
            raise ValueError(f"Invalid page spans for {self.layer_name}")
        limit = offsets[-1] + size
        for offset, shape, strides in self.views.values():
            if (
                len(shape) < 2
                or len(shape) != len(strides)
                or shape[0] != 1
                or min(shape) <= 0
                or min(strides) < 0
                or math.prod(shape) > self.page_size
                or offset < 0
                or offset + sum((d - 1) * s for d, s in zip(shape, strides)) >= limit
            ):
                raise ValueError(f"Invalid TP view for {self.layer_name}")

    def address(self, offset: int, size: int) -> int:
        """Resolve a byte range without crossing a gap between page spans."""
        if offsets := self.span_offsets:
            start = offsets[bisect_right(offsets, offset) - 1]
            if offset + size > start + self.page_size // len(offsets):
                raise ValueError(f"TP slice outside page spans for {self.layer_name}")
        return self.base_addr + offset


class MooncakeXferMetadata(
    msgspec.Struct,
    omit_defaults=True,  # type: ignore[call-arg]
):
    remote_hostname: str
    remote_port: int
    remote_tp_size: int
    remote_tp_rank: int
    req_blocks: dict[ReqId, tuple[TransferId, list[list[int]]]]
    regions: list[TransferRegion]
    remote_pp_size: int = 1
    # Random per register_kv_caches, so ids never repeat across restarts.
    # 0 means the peer sends the layout on every pull.
    layout_id: int = 0
    requires_draft_context_kv: bool = False
    # Prefiller's read-lease timeout (seconds), sent to pull readers with its
    # layout so they renew fast enough even if their local timeout is longer.
    read_lease_timeout_s: float | None = None

    remote_engine_id: str = ""
    remote_pp_rank: int = 0
    remote_pcp_rank: int = 0
    remote_pcp_size: int = 1
    cache_specs: dict[str, str] = msgspec.field(default_factory=dict)
    logical_block_size: int = 0
    # Kernel blocks per logical block, per transfer group, as this worker's
    # cache packs them.
    physical_blocks_per_group: list[int] = msgspec.field(default_factory=list)
    protocol_version: int = 0
    # Per-request token counts assigned to this connector by D's scheduler.
    # Independent of layout caching; zero means a release-only notification.
    req_num_external_tokens: dict[ReqId, int] = msgspec.field(default_factory=dict)

    @property
    def worker_key(self) -> WorkerKey:
        return (
            self.remote_engine_id,
            self.remote_tp_rank,
            self.remote_pp_rank,
            self.remote_pcp_rank,
        )


class MooncakeXferResponseStatus(IntEnum):
    # Transfer finished
    FINISH = 0
    # Continue to receive
    CONTINUE = 1
    # Something wrong, see err_msg
    ERROR = 2
    # P does not hold the layout for this layout_id; resend it.
    # Only sent for pulls with a nonzero layout_id and no layout.
    LAYOUT_MISS = 3


class MooncakeXferResponse(
    msgspec.Struct,
    omit_defaults=True,  # type: ignore[call-arg]
):
    status: MooncakeXferResponseStatus
    ok_reqs: list[ReqId] | None = None
    err_reqs: list[ReqId] | None = None
    err_msg: str | None = None
    # A pull answer: the prefiller's regions when the reader asked for them,
    # and the blocks it resolved for this wave.
    metadata: MooncakeXferMetadata | None = None
    # D may omit the layout once P acknowledges its layout_id.
    layout_id: int = 0
    covered_layers: list[str] = msgspec.field(default_factory=list)
    # Producer KV checksums of ok_reqs, keyed by decode req id.
    kv_checksums: dict[ReqId, bytes] | None = None


class MooncakeLeaseHeartbeat(
    msgspec.Struct,
    omit_defaults=True,  # type: ignore[call-arg]
):
    """Sent by D to renew P's lease on KV blocks that D has not pulled yet.

    It shares P's side channel with pulls. A pull decodes as a heartbeat with
    no transfer ids, because msgspec skips the fields it does not know.
    """

    lease_transfer_ids: list[TransferId] = msgspec.field(default_factory=list)


class MooncakePullRequest(
    msgspec.Struct,
    tag="read",
    tag_field="kind",
    omit_defaults=True,  # type: ignore[call-arg]
):
    """Decoder to prefiller: these requests are about to be read."""

    engine_id: EngineId
    tp_rank: int
    tp_size: int
    pp_rank: int
    pp_size: int
    # d_req_id -> (transfer_id, whether this reader needs any bytes)
    reqs: dict[ReqId, tuple[TransferId, bool]]
    # The reader asks for the registered regions on its first pull from this
    # peer and reuses them afterwards.
    want_regions: bool = False


class MooncakePullDone(
    msgspec.Struct,
    tag="done",
    tag_field="kind",
    omit_defaults=True,  # type: ignore[call-arg]
):
    """Decoder to prefiller: these transfers are finished on the reader."""

    engine_id: EngineId
    tp_rank: int
    pp_rank: int
    transfer_ids: list[TransferId]


class MooncakePullReading(
    msgspec.Struct,
    tag="reading",
    tag_field="kind",
    omit_defaults=True,  # type: ignore[call-arg]
):
    """Decoder to prefiller: the read of these transfers is still running."""

    engine_id: EngineId
    tp_rank: int
    pp_rank: int
    transfer_ids: list[TransferId]


class MooncakePullDoneAck(
    msgspec.Struct,
    tag="done_ack",
    tag_field="kind",
    omit_defaults=True,  # type: ignore[call-arg]
):
    """Prefiller to decoder: confirms which reported transfers still held leases."""

    transfer_ids: list[TransferId]
    expired_ids: list[TransferId] | None = None


PullMessage = MooncakePullRequest | MooncakePullDone | MooncakePullReading
