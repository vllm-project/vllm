# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Framework-independent affinity domain models and errors."""

from vllm.plugins.kpaffinity.core.identity import (
    affinity_fingerprint,
    mapping_fingerprint,
)
from vllm.plugins.kpaffinity.core.models import (
    BatchAffinityResult,
    BatchStatus,
    DeviceContext,
    DeviceMapping,
    DeviceResolution,
    NativeOutcome,
    NativeStatus,
    ProbeResult,
)

__all__ = [
    "BatchAffinityResult",
    "BatchStatus",
    "DeviceContext",
    "DeviceMapping",
    "DeviceResolution",
    "NativeOutcome",
    "NativeStatus",
    "mapping_fingerprint",
    "affinity_fingerprint",
    "ProbeResult",
]
