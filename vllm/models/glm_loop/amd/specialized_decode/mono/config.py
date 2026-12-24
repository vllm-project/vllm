# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 FlyDSL Project Contributors
# Adapted from ROCm/aiter#6173 at 56d6390def (Apache-2.0):
# aiter/ops/flydsl/kernels/glm5_mono/config.py

"""GLM-5.4's attention geometry, the same on every TP8 rank."""

HIDDEN = 6144
Q_LORA = 2048
KV_LORA = 512
PE_DIM = 64
NOPE_DIM = 192
V_DIM = 256
QKV_A_ROWS = Q_LORA + KV_LORA + PE_DIM
EPS = 1e-5
SCALE_BM = 128
SOFTMAX_SCALE = (NOPE_DIM + PE_DIM) ** -0.5
MAX_LAYERS_PER_STEP = 128
