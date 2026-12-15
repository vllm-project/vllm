# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LayerwiseOffloadConnector: Layerwise HBM B-room folding & decoupled Host DDR pool."""

from .builder import LayerwiseKVCacheConfigBuilder, color_rotated_layers
from .certification import (
    certify_dense_layerwise_execution,
    extract_decoder_unit_key,
    is_layer_dense_certified,
)
from .config import (
    DEFAULT_DDR_CAPACITY_BYTES,
    DDRShareScope,
    LayerwiseOffloadConfig,
    OffloadGroupRole,
    classify_layer_role,
    extract_layerwise_transfer_config,
)
from .connector import LayerwiseOffloadConnector
from .ddr_arena import (
    TPSyncContext,
    bind_local_numa_mempolicy,
    resolve_device_numa_node,
)

__all__ = [
    "DEFAULT_DDR_CAPACITY_BYTES",
    "DDRShareScope",
    "LayerwiseKVCacheConfigBuilder",
    "LayerwiseOffloadConfig",
    "LayerwiseOffloadConnector",
    "OffloadGroupRole",
    "TPSyncContext",
    "bind_local_numa_mempolicy",
    "certify_dense_layerwise_execution",
    "classify_layer_role",
    "color_rotated_layers",
    "extract_decoder_unit_key",
    "extract_layerwise_transfer_config",
    "is_layer_dense_certified",
    "resolve_device_numa_node",
]
