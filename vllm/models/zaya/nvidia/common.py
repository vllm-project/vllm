# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared launch settings for the ZAYA kernels."""

from vllm.platforms import current_platform

# Programmatic dependent launch: a kernel starts during its predecessor's tail,
# reads static weights, then waits (gdc_wait) before reading its inputs
_PDL = current_platform.is_arch_support_pdl()
_LAUNCH_PDL = {"launch_pdl": True} if _PDL else {}
