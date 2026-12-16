# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nemotron-H model entry point."""

from .common.model import NemotronHForCausalLM
from .common.mtp import NemotronHMTP

__all__ = ["NemotronHForCausalLM", "NemotronHMTP"]
