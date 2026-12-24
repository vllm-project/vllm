# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 FlyDSL Project Contributors
# Adapted from ROCm/aiter#6173 at 56d6390def (Apache-2.0):
# aiter/ops/flydsl/kernels/glm5_mono/layout.py

"""Shared compile-time layouts and schedules for fused model-layer kernels."""

from __future__ import annotations

from .config import (
    MAX_LAYERS_PER_STEP,
)

LAYER_SLOTS = MAX_LAYERS_PER_STEP
QKV_A_TILE = 16
Q_B_TILE = 16
UK_TILE = 128
UV_TILE = 64
ROW_TILE = 32
ROUTER_TILE = 8
UG_TILE = 16
NEG = -1.0e30

# nontemporal: lines streamed once a launch
