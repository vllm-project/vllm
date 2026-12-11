# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The per-layer flag-word buffer (`FLAGS` int32, zeros at prepare) that IndexFront, the
scorer and the selects
take as an argument. The chain's kernels order on the PDL grid-completion wait and
leave it untouched."""

STRIDE = 32  # words between flags: one 128-byte line each
FRONT = 0  # flag index bases (in flags; word = index * STRIDE)
SCORE = 128
FLAGS = (SCORE + 256) * STRIDE
