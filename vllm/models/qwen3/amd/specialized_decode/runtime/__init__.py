# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Side-effect-free configuration for Qwen3 ROCm specialized decode."""

from .spec import DECODE_CONFIG, DecodeConfig, specialized_decode_config

__all__ = ["DECODE_CONFIG", "DecodeConfig", "specialized_decode_config"]
