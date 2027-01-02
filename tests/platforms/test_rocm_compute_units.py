# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for RocmPlatform.num_compute_units vs num_physical_compute_units."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import rocm as rocm_platform_mod
from vllm.platforms.rocm import RocmPlatform


@pytest.mark.parametrize(
    ("on_rdna_val", "reported_mp", "expected_raw", "expected_physical"),
    [
        # RDNA4 (gfx1201 / Radeon AI PRO R9700): 32 WGPs = 64 physical CUs
        (True, 32, 32, 64),
        # RDNA3 (gfx1100 / RX 7900 XTX): 48 WGPs = 96 physical CUs
        (True, 48, 48, 96),
        # RDNA3.5 (gfx1151 / Strix Halo): 20 WGPs = 40 physical CUs
        (True, 20, 20, 40),
        # CDNA (gfx942 / MI300X, gfx950 / MI355X, gfx1250): already CU count
        (False, 304, 304, 304),
        (False, 256, 256, 256),
    ],
)
def test_rocm_physical_compute_units(
    monkeypatch: pytest.MonkeyPatch,
    on_rdna_val: bool,
    reported_mp: int,
    expected_raw: int,
    expected_physical: int,
) -> None:
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device_id=0: SimpleNamespace(multi_processor_count=reported_mp),
    )
    monkeypatch.setattr(rocm_platform_mod, "on_rdna", lambda: on_rdna_val)

    assert RocmPlatform.num_compute_units(0) == expected_raw
    assert RocmPlatform.num_physical_compute_units(0) == expected_physical
