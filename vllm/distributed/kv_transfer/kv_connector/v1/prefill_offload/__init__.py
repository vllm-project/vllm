# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified Disaggregated Prefill layerwise slot reuse, sparse load & hybrid confluence
package (`PR-3`).
"""

from .base_gate import (
    LayerPrefetchAction,
    SlidingWindowSlotGate,
    SlotGate,
    extract_decoder_unit_key,
)
from .config import PrefillOffloadConfig
from .connector import (
    PrefillOffloadConnector,
    PrefillOffloadScheduler,
    PrefillOffloadWorker,
)
from .ddr_pool import (
    LayerLayoutSpec,
    OffloadGroupRole,
    OffloadGroupSpec,
    inspect_offload_groups,
)
from .layerwise_builder import LayerwiseKVCacheConfigBuilder, color_rotated_layers
from .metadata import (
    GroupLoadPlan,
    GroupSavePlan,
    PrefillOffloadMetadata,
    PrefillOffloadWorkerMetadata,
    ReqGroupLoadSpan,
    ReqStepMeta,
)
from .pd_ddr_bridge import (
    DDRLayerRegionDescriptor,
    GroupDDRExport,
    RequestDDRExport,
    SchedulerDDRBridge,
    WorkerDDRBridge,
)
from .route_selector import (
    RequestRouteDecision,
    RouteDecisionKind,
    RouteSelector,
    RouteThresholdRule,
    parse_route_threshold_rules,
)
from .slot_gate import RoomKey, RoomSlotGate
from .sparse_load import StagedTopKHandle, TopKMultiBufferPool
from .sparse_mask import build_sparse_state_mask, prepare_group_sparse_context
from .sparse_mover import SparseByteLayerMover, SparseTransferDiagnosticRecord
from .sparse_topology import (
    LayerSparseBinding,
    SparseBusKind,
    SparseGranularity,
    SparseTopology,
    build_sparse_topology,
)

__all__ = [
    "DDRLayerRegionDescriptor",
    "GroupDDRExport",
    "GroupLoadPlan",
    "GroupSavePlan",
    "LayerLayoutSpec",
    "LayerPrefetchAction",
    "LayerSparseBinding",
    "LayerwiseKVCacheConfigBuilder",
    "OffloadGroupRole",
    "OffloadGroupSpec",
    "PrefillOffloadConfig",
    "PrefillOffloadConnector",
    "PrefillOffloadMetadata",
    "PrefillOffloadScheduler",
    "PrefillOffloadWorker",
    "PrefillOffloadWorkerMetadata",
    "ReqGroupLoadSpan",
    "ReqStepMeta",
    "RequestDDRExport",
    "RequestRouteDecision",
    "RouteDecisionKind",
    "RouteSelector",
    "RouteThresholdRule",
    "RoomKey",
    "RoomSlotGate",
    "SchedulerDDRBridge",
    "SlidingWindowSlotGate",
    "SlotGate",
    "SparseBusKind",
    "SparseByteLayerMover",
    "SparseGranularity",
    "SparseTopology",
    "SparseTransferDiagnosticRecord",
    "StagedTopKHandle",
    "TopKMultiBufferPool",
    "WorkerDDRBridge",
    "build_sparse_state_mask",
    "build_sparse_topology",
    "color_rotated_layers",
    "extract_decoder_unit_key",
    "inspect_offload_groups",
    "parse_route_threshold_rules",
    "prepare_group_sparse_context",
]
