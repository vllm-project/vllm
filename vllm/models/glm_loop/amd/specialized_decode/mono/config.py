# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 FlyDSL Project Contributors
# Adapted from ROCm/aiter#6173 at 56d6390def (Apache-2.0):
# aiter/ops/flydsl/kernels/glm5_mono/config.py

"""Shared model geometry, arithmetic formats, and storage-layout contracts."""

from __future__ import annotations

from enum import Enum

import msgspec


class AttentionWeight(str, Enum):
    """Packed attention-weight representation."""

    FP8_BLOCK128 = "fp8_block128"
    FP8_PTPC = "fp8_ptpc"
    BF16 = "bf16"


class LayerConfig(msgspec.Struct, frozen=True):
    """Compile-time geometry and attention semantics for one TP decode shard."""

    name: str
    hidden: int
    q_lora: int
    kv_lora: int
    pe_dim: int
    nope_dim: int
    v_dim: int
    n_experts: int
    top_k: int
    inter: int
    route_scale: float
    local_heads: int
    attention_weight: AttentionWeight = AttentionWeight.FP8_BLOCK128
    attention_output_gate: bool = False
    routed_hidden: int | None = None
    num_shared_experts: int = 1

    @property
    def qkv_a_rows(self) -> int:
        rows = self.q_lora + self.kv_lora + self.pe_dim
        if self.attention_output_gate:
            rows += self.local_heads * self.v_dim
        return rows

    @property
    def moe_slots(self) -> int:
        return 1 + self.top_k

    @property
    def shared_expert(self) -> int:
        return self.n_experts

    @property
    def softmax_scale(self) -> float:
        return (self.nope_dim + self.pe_dim) ** -0.5


GLM5_CONFIG = LayerConfig(
    name="glm5",
    hidden=6144,
    q_lora=2048,
    kv_lora=512,
    pe_dim=64,
    nope_dim=192,
    v_dim=256,
    n_experts=256,
    top_k=8,
    inter=256,
    route_scale=2.5,
    local_heads=8,
)


# Fixed GLM-5 geometry used by its performance-specialized MonoKernel.
HIDDEN = GLM5_CONFIG.hidden
Q_LORA = GLM5_CONFIG.q_lora
KV_LORA = GLM5_CONFIG.kv_lora
PE_DIM = GLM5_CONFIG.pe_dim
NOPE_DIM = GLM5_CONFIG.nope_dim
V_DIM = GLM5_CONFIG.v_dim
QKV_A_ROWS = GLM5_CONFIG.qkv_a_rows
N_EXPERTS = GLM5_CONFIG.n_experts
EXPERT_TOP_K = GLM5_CONFIG.top_k
TOP_K = EXPERT_TOP_K
MOE_SLOTS = GLM5_CONFIG.moe_slots
INTER = GLM5_CONFIG.inter
ROUTE_SCALE = GLM5_CONFIG.route_scale
EPS = 1e-5
SCALE_BM = 128
SOFTMAX_SCALE = GLM5_CONFIG.softmax_scale
MAX_LAYERS_PER_STEP = 128
