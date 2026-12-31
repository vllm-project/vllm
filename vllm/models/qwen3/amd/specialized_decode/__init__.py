# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3 specialized decode for ROCm, enabled by `--monokernel`.

The model-side hooks live in `hooks.py`, the MRV2 lifecycle in `model_state.py`,
the host runtime in `runtime/`, and the kernel source in `mono/`."""

from .runtime import DecodeConfig, specialized_decode_config

__all__ = ["DecodeConfig", "specialized_decode_config"]
