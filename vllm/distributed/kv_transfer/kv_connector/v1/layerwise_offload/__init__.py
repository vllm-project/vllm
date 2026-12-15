# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LayerwiseOffloadConnector: Layerwise HBM B-room folding & decoupled Host DDR pool."""

from .builder import LayerwiseKVCacheConfigBuilder, color_rotated_layers
from .certification import (
    certify_dense_layerwise_execution,
    certify_sparse_partial_residency,
    extract_decoder_unit_key,
    is_layer_dense_certified,
    is_layer_sparse_partial_certified,
)
from .config import (
    DEFAULT_DDR_CAPACITY_BYTES,
    DDRShareScope,
    LayerwiseOffloadConfig,
    OffloadGroupRole,
    RouteThresholdRule,
    classify_layer_role,
    extract_layerwise_transfer_config,
    parse_route_threshold_rules,
)
from .connector import LayerwiseOffloadConnector
from .ddr_arena import (
    TPSyncContext,
    bind_local_numa_mempolicy,
    resolve_device_numa_node,
)
from .route_selector import RouteSelector
from .sparse_mask import (
    SparseMaskBufferPool,
    fill_mandatory_spans_i32,
    popcount_state_mask_i32,
    popcount_state_mask_tensor_i32,
    scatter_topk_to_bitmap_i32,
    word_bit_range_mask_i32,
)
from .sparse_mover import SparseLayerMover
from .sparse_topology import (
    SparseBusKind,
    SparseConsumerBinding,
    SparseTopology,
    TopKIndexSemantics,
    build_sparse_topology,
)

__all__ = [
    "DEFAULT_DDR_CAPACITY_BYTES",
    "DDRShareScope",
    "LayerwiseKVCacheConfigBuilder",
    "LayerwiseOffloadConfig",
    "LayerwiseOffloadConnector",
    "OffloadGroupRole",
    "RouteSelector",
    "RouteThresholdRule",
    "SparseBusKind",
    "SparseConsumerBinding",
    "SparseLayerMover",
    "SparseMaskBufferPool",
    "SparseTopology",
    "TPSyncContext",
    "TopKIndexSemantics",
    "bind_local_numa_mempolicy",
    "build_sparse_topology",
    "certify_dense_layerwise_execution",
    "certify_sparse_partial_residency",
    "classify_layer_role",
    "color_rotated_layers",
    "extract_decoder_unit_key",
    "extract_layerwise_transfer_config",
    "fill_mandatory_spans_i32",
    "is_layer_dense_certified",
    "is_layer_sparse_partial_certified",
    "parse_route_threshold_rules",
    "popcount_state_mask_i32",
    "popcount_state_mask_tensor_i32",
    "resolve_device_numa_node",
    "scatter_topk_to_bitmap_i32",
    "word_bit_range_mask_i32",
]
