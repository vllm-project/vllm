# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backward-compatibility re-export shim for Mooncake P2P KV connector.

Implementation modules live under:
  - connector.py (MooncakeBaseConnector, MooncakeConnector, MooncakePullConnector)
  - scheduler.py (MooncakeConnectorScheduler)
  - base_worker.py, push_worker.py, pull_worker.py
  - layerwise.py, kv_layout.py, transfer_plan.py, control.py, protocol.py, metadata.py
"""

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.base_worker import (
    MooncakeBaseWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.connector import (
    MooncakeBaseConnector,
    MooncakeConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.control import (
    _PULL_HEARTBEAT_IVL_MS,
    _PULL_HEARTBEAT_TIMEOUT_MS,
    _lost_peer_monitor,
    _recv_unless_lost,
    get_mooncake_bootstrap_addr,
    get_mooncake_side_channel_port,
    should_launch_bootstrap_server,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.layerwise import (
    DecodeBatch,
    Destination,
    LayerTransfer,
    MooncakeLayerwiseRequestHandler,
    PeerLayout,
    RequestState,
    SendResult,
    SendTask,
    _BlockSlice,
    _build_pending_block_slice,
    _build_state_block_slice,
    _build_window_block_slice,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.metadata import (
    LeaseHeartbeat,
    MooncakeConnectorMetadata,
    PullReqMeta,
    PushReqMeta,
    ReqId,
    SendBlockMeta,
    TransferId,
    WorkerKey,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.protocol import (
    MooncakeLeaseHeartbeat,
    MooncakeXferMetadata,
    MooncakeXferResponse,
    MooncakeXferResponseStatus,
    TransferRegion,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.push_worker import (
    MooncakeConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.scheduler import (
    MooncakeConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.factory import (
    _load_transfer_engine,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.te import (
    TransferEngineBackend,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer_plan import (
    BlockCopy,
    TransferLayout,
    TransferPlan,
    TransferRequest,
    pair_transfer_layers,
    plan_block_descriptors,
    plan_layer_copies,
    plan_transfer_descriptors,
    slice_layer_copies,
)
from vllm.utils.vmm_driver import CudaVmmDriver

__all__ = [
    "BlockCopy",
    "CudaVmmDriver",
    "DecodeBatch",
    "Destination",
    "KVConnectorRole",
    "LayerTransfer",
    "LeaseHeartbeat",
    "MooncakeBaseConnector",
    "MooncakeBaseWorker",
    "MooncakeConnector",
    "MooncakeConnectorMetadata",
    "MooncakeConnectorScheduler",
    "MooncakeConnectorWorker",
    "MooncakeLayerwiseRequestHandler",
    "MooncakeLeaseHeartbeat",
    "MooncakeXferMetadata",
    "MooncakeXferResponse",
    "MooncakeXferResponseStatus",
    "PeerLayout",
    "PullReqMeta",
    "PushReqMeta",
    "ReqId",
    "RequestState",
    "SendBlockMeta",
    "SendResult",
    "SendTask",
    "TransferEngineBackend",
    "TransferId",
    "TransferLayout",
    "TransferPlan",
    "TransferRegion",
    "TransferRequest",
    "WorkerKey",
    "_BlockSlice",
    "_PULL_HEARTBEAT_IVL_MS",
    "_PULL_HEARTBEAT_TIMEOUT_MS",
    "_build_pending_block_slice",
    "_build_state_block_slice",
    "_build_window_block_slice",
    "_load_transfer_engine",
    "_lost_peer_monitor",
    "_recv_unless_lost",
    "get_mooncake_bootstrap_addr",
    "get_mooncake_side_channel_port",
    "pair_transfer_layers",
    "plan_block_descriptors",
    "plan_layer_copies",
    "plan_transfer_descriptors",
    "should_launch_bootstrap_server",
    "slice_layer_copies",
]
