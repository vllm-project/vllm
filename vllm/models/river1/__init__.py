# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""River-1: a latent MoE with hyper-connections, short convolutions and Engram."""

from .model import River1ForCausalLM

__all__ = ["River1ForCausalLM"]
