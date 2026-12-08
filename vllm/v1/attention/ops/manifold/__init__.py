# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ManifoldKV-v2 planar paged KV-cache format, store, dequant, and fused Triton decode
ops."""

from vllm.v1.attention.ops.manifold.format import (
    LM_DELTA,
    MANIFOLD_PRESETS,
    NUM_EXACT_SINKS,
    ManifoldPreset,
    attach_manifold_qk_norm_weights,
    build_rht_matrix,
    compute_postrope_cs_precond,
    dc_subblock_size,
    get_lloyd_max_codebook,
    get_manifold_preset,
    pack_bits,
    pack_scale_gate_u16,
    slot_offsets,
    slot_size,
    subblock_layout,
    unpack_bits,
    unpack_scale_gate_u16,
)
from vllm.v1.attention.ops.manifold.tail_ring import (
    manifold_tail_flush_subblock,
    manifold_tail_update_and_flush,
)
from vllm.v1.attention.ops.manifold.triton_decode import (
    manifold_paged_decode_attention,
    manifold_paged_verify_attention,
)
from vllm.v1.attention.ops.manifold.triton_store import (
    manifold_dequant_kv,
    manifold_dequant_slots,
    manifold_store,
    manifold_unpack_paged_to_bf16,
)

__all__ = [
    "LM_DELTA",
    "MANIFOLD_PRESETS",
    "NUM_EXACT_SINKS",
    "ManifoldPreset",
    "attach_manifold_qk_norm_weights",
    "build_rht_matrix",
    "compute_postrope_cs_precond",
    "dc_subblock_size",
    "get_lloyd_max_codebook",
    "get_manifold_preset",
    "manifold_dequant_kv",
    "manifold_dequant_slots",
    "manifold_paged_decode_attention",
    "manifold_paged_verify_attention",
    "manifold_store",
    "manifold_tail_flush_subblock",
    "manifold_tail_update_and_flush",
    "manifold_unpack_paged_to_bf16",
    "pack_bits",
    "pack_scale_gate_u16",
    "slot_offsets",
    "slot_size",
    "subblock_layout",
    "unpack_bits",
    "unpack_scale_gate_u16",
]
