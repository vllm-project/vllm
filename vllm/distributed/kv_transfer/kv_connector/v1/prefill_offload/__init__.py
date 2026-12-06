# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layerwise DDR KV offload and B-room slot reuse package for Disaggregated Prefill
(`PR-1`).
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
from .slot_gate import RoomKey, RoomSlotGate

__all__ = [
    "DDRLayerRegionDescriptor",
    "GroupDDRExport",
    "GroupLoadPlan",
    "GroupSavePlan",
    "LayerLayoutSpec",
    "LayerPrefetchAction",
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
    "RoomKey",
    "RoomSlotGate",
    "SchedulerDDRBridge",
    "SlidingWindowSlotGate",
    "SlotGate",
    "WorkerDDRBridge",
    "color_rotated_layers",
    "extract_decoder_unit_key",
    "inspect_offload_groups",
]
