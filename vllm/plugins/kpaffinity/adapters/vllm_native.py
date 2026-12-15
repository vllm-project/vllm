# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validation of vLLM's native NUMA discovery result."""

from __future__ import annotations

from typing import Any

from vllm.plugins.kpaffinity.adapters.vllm_devices import vllm_device_count
from vllm.plugins.kpaffinity.core.errors import AffinityDiscoveryError
from vllm.plugins.kpaffinity.core.models import NativeOutcome, NativeStatus


def classify_vllm_native_result(numa_utils: Any, platform: Any) -> NativeOutcome:
    """Classify the native query without converting errors into fallback."""
    query = getattr(numa_utils, "get_auto_numa_nodes", None)
    if not callable(query):
        return NativeOutcome(
            status=NativeStatus.FALLBACK_ALLOWED,
            failure_code="NATIVE_QUERY_UNAVAILABLE",
        )
    try:
        raw_nodes = query()
    except Exception as exc:
        return NativeOutcome(
            status=NativeStatus.ERROR,
            failure_code="NATIVE_QUERY_FAILED",
            original_error=exc,
        )
    if raw_nodes is None or raw_nodes == []:
        return NativeOutcome(
            status=NativeStatus.FALLBACK_ALLOWED,
            failure_code="NATIVE_QUERY_UNAVAILABLE",
        )
    if not isinstance(raw_nodes, list):
        return NativeOutcome(
            status=NativeStatus.INVALID,
            failure_code="NATIVE_RESULT_INVALID",
        )
    try:
        count = vllm_device_count(platform)
    except AffinityDiscoveryError as exc:
        return NativeOutcome(
            status=NativeStatus.ERROR,
            failure_code=exc.code,
            original_error=exc,
        )
    if len(raw_nodes) != count:
        return NativeOutcome(
            status=NativeStatus.INVALID,
            failure_code="DEVICE_COUNT_MISMATCH",
        )
    if any(
        not isinstance(node, int) or isinstance(node, bool) or node < 0
        for node in raw_nodes
    ):
        return NativeOutcome(
            status=NativeStatus.INVALID,
            failure_code="NATIVE_RESULT_INVALID",
        )
    return NativeOutcome(
        status=NativeStatus.VALID,
        nodes=tuple(raw_nodes),
    )
