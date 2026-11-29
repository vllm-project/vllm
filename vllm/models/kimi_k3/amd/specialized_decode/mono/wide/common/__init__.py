# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The wide launch's device runtime: the resident grid (``plan``), wave ops and
buffer access (``ops``), MX helpers (``mx``), the tagged mailbox (``sync``) and
the deadlines and error words every wait runs under (``guard``).

Adapted from sgl-project/sgl-amd-mono at a04ceab (Apache-2.0),
sgl_amd_mono/common, itself adapted from ROCm/ATOM (MIT License, Copyright (C)
2026, Advanced Micro Devices, Inc.); each file names its origin.
"""
