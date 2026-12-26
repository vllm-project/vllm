# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which deployments fuse the TP all-reduce into the DeepSeek-V4.1 mHC
boundaries."""

from types import SimpleNamespace

import pytest

from vllm.models.deepseek_v41.nvidia.ops import mhc


@pytest.mark.parametrize(
    ("value", "tp", "multicast", "expected"),
    [
        # H100 keeps the stock boundaries, even at TP8 with NVLink multicast.
        (90, 8, 1, False),
        # GB300 keeps its TP4 overlap path.
        (103, 4, 1, True),
        (103, 8, 1, False),
        # A100 has no NVLink multicast.
        (80, 8, 1, False),
    ],
)
def test_supports_mhc_all_reduce(monkeypatch, value, tp, multicast, expected):
    """Which TP deployments fuse the all-reduce into the mHC boundaries."""
    monkeypatch.setattr(
        mhc,
        "current_platform",
        SimpleNamespace(
            is_device_capability=lambda c: c == value,
            is_device_capability_family=lambda f: f == value // 10 * 10,
        ),
    )
    comm = SimpleNamespace(
        ca_comm=SimpleNamespace(mnnvl_lamport_ag_multicast_ptr=multicast)
    )
    monkeypatch.setattr(
        mhc, "get_tp_group", lambda: SimpleNamespace(device_communicator=comm)
    )
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp, enable_expert_parallel=False
        ),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(hidden_size=5120, hc_mult=4)
        ),
    )
    assert mhc.supports_mhc_all_reduce(config) == expected
