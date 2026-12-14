# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from benchmarks.kernels.benchmark_engram_host import thp_coverage


@pytest.mark.parametrize(
    "mapping,kib,coverage",
    [
        ("400000-800000", 0, "0.00%"),
        ("400000-800000", 2048, "50.00%"),
        ("400000-800000", 4096, "100.00%"),
        ("200000-800000", 4096, "unknown"),
        ("400000-600000", 2048, "unknown"),
    ],
)
def test_engram_thp_coverage(mapping, kib, coverage):
    maps = [
        f"{mapping} rw-p 00000000 00:00 0",
        f"AnonHugePages: {kib} kB",
        "800000-a00000 rw-p 00000000 00:00 0",
        "AnonHugePages: 2048 kB",
    ]
    result = thp_coverage(maps, 0x400000, (4 << 20) - 1)
    assert f"pmd_thp_coverage={coverage}" in result
