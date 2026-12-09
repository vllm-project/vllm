# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused Triton kernels for NCP Qwen3.5 v3.

Contains chunk accumulation, MUDD routing and stream-mixing kernels, and
absorbed latent MLA kernels.
"""
