# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterable


def merge(workers: Iterable[dict[str, str]]) -> dict[str, str]:
    checksums: dict[str, str] = {}
    for worker_checksums in workers:
        if duplicates := checksums.keys() & worker_checksums.keys():
            raise RuntimeError(f"Duplicate weight checksum keys: {sorted(duplicates)}")
        checksums.update(worker_checksums)
    return checksums


def mismatches(checksums: dict[str, str], baseline: dict[str, str]) -> list[str]:
    return sorted(
        key
        for key in checksums.keys() | baseline.keys()
        if checksums.get(key) != baseline.get(key)
    )
