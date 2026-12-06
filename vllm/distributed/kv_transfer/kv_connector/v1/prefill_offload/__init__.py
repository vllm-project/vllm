# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layerwise DDR KV offload and on-demand sparse load package for Disaggregated
Prefill (`PR-2`).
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
    "extract_decoder_unit_key",
    "inspect_offload_groups",
    "prepare_group_sparse_context",
]
