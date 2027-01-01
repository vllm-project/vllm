# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stable identities for ordered framework-visible device mappings."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

from vllm.plugins.kpaffinity.core.models import DeviceMapping, DeviceResolution


def _digest(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _mapping_payload(mapping: DeviceMapping) -> dict[str, object]:
    return {
        "logical_device_id": mapping.logical_device_id,
        "pci_bdf": mapping.pci_bdf,
        "physical_device_id": mapping.physical_device_id,
    }


def mapping_fingerprint(mappings: Sequence[DeviceMapping]) -> str:
    """Return a stable digest for one ordered logical-device visibility view."""
    return _digest([_mapping_payload(mapping) for mapping in mappings])


def affinity_fingerprint(resolutions: Sequence[DeviceResolution]) -> str:
    """Digest the ordered mapping plus the NUMA node and CPU set it produced."""
    return _digest(
        [
            {
                "mapping": _mapping_payload(item.mapping),
                "numa_node": item.affinity.numa_node,
                "target_cpus": sorted(item.affinity.target_cpus),
            }
            for item in resolutions
        ]
    )
