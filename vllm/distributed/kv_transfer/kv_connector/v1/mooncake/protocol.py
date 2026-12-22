# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from enum import IntEnum

import msgspec

from vllm.distributed.kv_transfer.kv_connector.utils import SerializedLayerMetaTensors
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

    def index_layers(self) -> dict[str, TransferRegion]:
        layers = {region.layer_name: region for region in self.regions}
        if len(layers) != len(self.regions):
            raise ValueError("Duplicate layer in Mooncake peer layout")
        return layers

    @property
    def tp(self) -> tuple[int, int]:
        return self.remote_tp_size, self.remote_tp_rank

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
