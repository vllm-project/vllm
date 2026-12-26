# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for source deduplication against fixed MoonEP destinations."""

import io
import json
import sys

import pytest
import torch

from benchmarks.kernels.benchmark_moonep_source_dedup import (
    Plan,
    load_plan,
    main,
    replay,
    synthetic_plan,
)


def test_remote_restore_and_local_routes():
    # Two sources share token index 0 and destination rank 0. A negative
    # destination of -1 is a real duplicate. One primary is masked out.
    x = torch.tensor([[[1, 2]], [[3, 4]], [[5, 6]]], dtype=torch.bfloat16)
    dst = torch.tensor([[4, -6, 99], [1, -1, 6], [2, -4, 8]], dtype=torch.int32)
    weights = torch.tensor(
        [[[0.11, 0.12, 0.0]], [[0.21, 0.22, 0.23]], [[0.31, 0.32, 0.33]]]
    )
    valid = torch.tensor([[[1, 1, 0]], [[1, 1, 1]], [[0, 1, 1]]], dtype=torch.bool)
    plan = Plan(x, dst, weights, valid, nvs=4)
    full = replay(plan, dedup=False)
    compact = replay(plan, dedup=True)
    assert full.remote_rows == 5
    assert compact.remote_rows == 3
    assert compact.remote_bytes == 3 * 2 * 2
    assert torch.equal(compact.hidden, full.hidden)
    assert torch.equal(compact.weights, full.weights)
    assert compact.hidden.tolist() == [
        [[3, 4], [3, 4], [0, 0], [5, 6]],
        [[1, 2], [1, 2], [3, 4], [0, 0]],
        [[5, 6], [0, 0], [0, 0], [0, 0]],
    ]
    expected = torch.tensor(
        [[0.22, 0.21, 0, 0.32], [0.11, 0.12, 0.23, 0], [0.33, 0, 0, 0]]
    )
    assert compact.weights.dtype == torch.float32
    assert torch.equal(compact.weights, expected)


@pytest.mark.parametrize("fanout", [1, 2, 4])
def test_uneven_sources(fanout):
    plan = synthetic_plan([13, 0, 4, 1], topk=4, hidden=8, fanout=fanout)
    full = replay(plan, dedup=False)
    compact = replay(plan, dedup=True)
    assert full.remote_rows == compact.remote_rows * (4 // fanout)
    assert torch.equal(full.hidden, compact.hidden)
    assert torch.equal(full.weights, compact.weights)


def test_invalid_routes():
    plan = synthetic_plan([3, 4], topk=4, hidden=8, fanout=1)
    plan.dst[0, 0, 1] = plan.dst[0, 0, 0]
    with pytest.raises(ValueError, match="distinct"):
        replay(plan, dedup=True)
    plan.valid = torch.zeros_like(plan.valid)
    out = replay(plan, dedup=True)
    assert out.remote_rows == out.remote_bytes == 0
    assert not out.weights.any() and not out.hidden.any()


def test_saved_plan():
    plan = synthetic_plan([1, 0], topk=2, hidden=4, fanout=1)
    plan.dst = plan.dst.flatten(1)
    saved = io.BytesIO()
    torch.save(vars(plan), saved)
    saved.seek(0)
    loaded = load_plan(saved)
    assert replay(loaded, dedup=False).remote_bytes == 16
    assert replay(loaded, dedup=True).remote_bytes == 8


@pytest.mark.parametrize("mode", ["off", "on", "both"])
def test_cli_modes(monkeypatch, capsys, mode):
    args = ["--tokens", "1,0", "--fanout", "1", "--mode", mode, "--iters", "1"]
    monkeypatch.setattr(sys, "argv", ["replay", *args])
    main()
    reports = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["dedup"] for r in reports] == (
        ["off", "on"] if mode == "both" else [mode]
    )
    for report in reports:
        assert report["remote_rows"] == (1 if report["dedup"] == "on" else 8)
