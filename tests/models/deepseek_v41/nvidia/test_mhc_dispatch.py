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


@pytest.mark.parametrize(
    (
        "value",
        "sm_count",
        "num_tokens",
        "hc_mult",
        "hidden_size",
        "op_present",
        "expect_sm120",
    ),
    [
        # Large-SM SM120 (>=128 SMs, e.g. 188-SM RTX PRO 6000) takes native up to 128.
        (120, 188, 1, 4, 5120, True, True),
        (120, 188, 6, 4, 5120, True, True),
        (120, 188, 128, 4, 5120, True, True),
        (120, 188, 129, 4, 5120, True, False),
        (120, 128, 64, 4, 5120, True, True),
        # Small-SM SM12x (<128 SMs, e.g. 48-SM GB10 sm_121) caps native at 32 tokens.
        (121, 48, 32, 4, 5120, True, True),
        (121, 48, 33, 4, 5120, True, False),
        (120, 127, 33, 4, 5120, True, False),
        # Non-64-aligned hidden sizes and non-4 stream counts fall back cleanly.
        (120, 188, 4, 4, 5136, True, False),
        (120, 188, 4, 2, 5120, True, False),
        # Without the compiled SM120 _C symbol or on non-SM120 GPUs, keep TileLang.
        (120, 188, 4, 4, 5120, False, False),
        (90, 132, 4, 4, 5120, True, False),
        (100, 148, 4, 4, 5120, True, False),
    ],
)
def test_mhc_shifted_post_pre_sm120_dispatch(
    monkeypatch,
    value,
    sm_count,
    num_tokens,
    hc_mult,
    hidden_size,
    op_present,
    expect_sm120,
):
    """SM12x decode/small-batch boundaries route to the native C++ kernel."""
    import torch

    monkeypatch.setattr(
        mhc,
        "current_platform",
        SimpleNamespace(
            is_device_capability=lambda c: c == value,
            is_device_capability_family=lambda f: f == value // 10 * 10,
        ),
    )
    monkeypatch.setattr(mhc, "can_use_mega_mhc", lambda *args: False)
    monkeypatch.setattr(mhc.ops, "_cuda_sm_count", lambda _idx: sm_count)
    fake_c = (
        SimpleNamespace(dsv41_mhc_shifted_post_pre_sm120=lambda *args: "sm120_op")
        if op_present
        else SimpleNamespace()
    )
    monkeypatch.setattr(torch.ops, "_C", fake_c)

    called = []
    monkeypatch.setattr(
        mhc.ops,
        "dsv41_mhc_shifted_post_pre_sm120",
        lambda *args, **kwargs: called.append("sm120") or ("sm120",),
    )
    monkeypatch.setattr(
        mhc,
        "mhc_fused_post_pre_delayed_tilelang",
        lambda *args, **kwargs: called.append("tilelang") or ("tilelang",),
    )

    x = torch.empty((num_tokens, hidden_size), dtype=torch.bfloat16)
    residual = torch.empty((num_tokens, hc_mult, hidden_size), dtype=torch.bfloat16)
    dummy = torch.empty((1,), dtype=torch.float32)
    out = mhc.mhc_shifted_post_pre(
        x,
        residual,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        1e-6,
        1e-4,
        1e-6,
        2.0,
        20,
    )
    expected_tag = "sm120" if expect_sm120 else "tilelang"
    assert called == [expected_tag]
    assert out == (expected_tag,)
