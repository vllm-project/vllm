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


class MooncakeXferMetadata(
    msgspec.Struct,
    omit_defaults=True,  # type: ignore[call-arg]
):
    remote_hostname: str
    remote_port: int
    remote_tp_size: int
    remote_tp_rank: int
    req_blocks: dict[ReqId, tuple[TransferId, list[list[int]]]]
    kv_caches_base_addr: list[int]
    block_lens: list[int]
    kv_block_lens: list[int]
    registered_layer_names: list[str] = msgspec.field(default_factory=list)
    registered_layer_indices: list[int] = msgspec.field(default_factory=list)
    registered_group_indices: list[int] = msgspec.field(default_factory=list)
    # Parallel to registered regions. Each entry is the groups that share
    # that region. Empty means the peer did not send the field.
    registered_shared_group_ids: list[list[int]] = msgspec.field(default_factory=list)
    # Byte offset of each registered view from its block row. -1 means the
    # peer did not send the field, so the run must not be promoted.
    registered_row_offsets: list[int] = msgspec.field(default_factory=list)
    # Byte views of one kernel block per layer, sent with the full layout.
    layer_meta_tensors: dict[str, SerializedLayerMetaTensors] = msgspec.field(
        default_factory=dict
    )
    # Layers whose heads occupy disjoint spans within a block row.
    strided_layers: set[str] = msgspec.field(default_factory=set)
    remote_pp_size: int = 1
    # Whether the sending worker's KV cache is replicated across its TP ranks.
    # Only a reader that plans the copy itself needs this.
    producer_cache_replicated: bool = False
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
    # The pull's layout_id once P holds that layout. D omits the layout only
    # after seeing it, so a P that predates this field always gets it.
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
