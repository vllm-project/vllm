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
    remote_row_counts,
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
    # Count the masked primary at slot 2, but ignore the placeholder 99
    # and the local primaries at slots 6 and 8.
    assert remote_row_counts(plan).signed_primary_remote_rows == 3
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


def test_topk_not_divisible_by_fanout():
    # Source 0 targets [1, 2, 3, 1, 2]. Each padded source adds three primaries.
    plan = synthetic_plan([1, 0, 0, 0], topk=5, hidden=4, fanout=3)
    assert remote_row_counts(plan) == (5, 12, 3)
    full = replay(plan, dedup=False)
    compact = replay(plan, dedup=True)
    assert (full.remote_rows, full.remote_bytes) == (5, 40)
    assert (compact.remote_rows, compact.remote_bytes) == (3, 24)
    assert torch.equal(full.hidden, compact.hidden)
    assert torch.equal(full.weights, compact.weights)


def test_invalid_routes():
    plan = synthetic_plan([3, 4], topk=4, hidden=8, fanout=1)
    plan.dst[0, 0, 1] = plan.dst[0, 0, 0]
    with pytest.raises(ValueError, match="distinct"):
        replay(plan, dedup=True)


@pytest.mark.parametrize("dst", [[[2, -3], [0, -2]], [[2, -4], [3, 1]]])
def test_masked_slot_collision(dst):
    # The masked duplicate aliases a primary from the same or another source.
    plan = synthetic_plan([1, 1], topk=2, hidden=4, fanout=1)
    plan.dst = torch.tensor(dst)
    plan.valid = torch.tensor([[[True, False]], [[True, True]]])
    with pytest.raises(ValueError, match="distinct"):
        replay(plan, dedup=True)


def test_out_of_range_padding_sentinels():
    plan = synthetic_plan([1, 0], topk=2, hidden=4, fanout=1)
    # Both sentinels decode to the first slot past the end of the buffer.
    plan.dst[1, 0] = torch.tensor([4, -5])
    assert replay(plan, dedup=True).remote_rows == 1
    plan.valid = torch.ones_like(plan.valid)
    with pytest.raises(ValueError, match="in-range"):
        replay(plan, dedup=True)


@pytest.mark.parametrize("nvs", [True, 1.0])
def test_invalid_snapshot_nvs(nvs):
    plan = synthetic_plan([1, 1], topk=1, hidden=4, fanout=1)
    plan.nvs = nvs
    with pytest.raises(ValueError, match="nvs must be a positive integer"):
        replay(plan, dedup=False)


@pytest.mark.parametrize("hidden,topk", [(0, 1), (4, 0)])
def test_empty_snapshot_dimensions(hidden, topk):
    plan = synthetic_plan([1, 1], topk=1, hidden=4, fanout=1)
    plan.x = plan.x[..., :hidden]
    plan.weights = plan.weights[..., :topk]
    plan.dst = plan.dst[..., :topk]
    plan.valid = plan.valid[..., :topk]
    with pytest.raises(ValueError, match="positive"):
        replay(plan, dedup=True)


def test_all_routes_masked():
    plan = synthetic_plan([3, 4], topk=4, hidden=8, fanout=1)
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
    assert remote_row_counts(loaded).signed_primary_remote_rows == 2
    assert replay(loaded, dedup=False).remote_bytes == 16
    assert replay(loaded, dedup=True).remote_bytes == 8


def test_primary_flags_do_not_change_ideal_groups():
    plan = synthetic_plan([1, 1], topk=2, hidden=4, fanout=1)
    # Each source sends two routes to the other rank. Change only the
    # primary flags, keeping every decoded slot unchanged.
    slots = torch.where(plan.dst < 0, -plan.dst - 1, plan.dst)
    for dst, primaries in [(plan.dst, 2), (slots, 4), (-slots - 1, 0)]:
        plan.dst = dst
        counts = remote_row_counts(plan)
        assert counts.remote_rows_without_dedup == 4
        assert counts.signed_primary_remote_rows == primaries
        assert counts.ideal_dedup_remote_rows == 2


@pytest.mark.parametrize(
    "dst",
    [
        [-5, 1, -7, -4],  # No primary for the remote destination.
        [4, 1, 6, -4],  # Two primaries with another destination in between.
        [-5, 1, 6, -4],  # Only the later route is marked primary.
        [4, -2, -7, -4],  # No primary for the local destination.
    ],
)
@pytest.mark.parametrize("dedup", [False, True])
def test_invalid_primary_encoding(dst, dedup):
    plan = synthetic_plan([1, 1], topk=4, hidden=4, fanout=2)
    plan.dst[0, 0] = torch.tensor(dst)
    with pytest.raises(ValueError, match="exactly one primary"):
        replay(plan, dedup=dedup)


def test_masked_duplicate_cannot_be_a_second_primary():
    plan = synthetic_plan([1, 1], topk=2, hidden=4, fanout=1)
    plan.valid = plan.valid.clone()
    plan.valid[0, 0, 1] = False
    plan.dst[0, 0, 1] = 3
    with pytest.raises(ValueError, match="source=0, token=0, destination=1"):
        replay(plan, dedup=True)


def test_invalid_primary_groups_can_cancel_out(tmp_path, monkeypatch, capsys):
    plan = synthetic_plan([1, 1], topk=2, hidden=4, fanout=1)
    # Two primaries from source 0 and none from source 1 give the right total.
    plan.dst = torch.tensor([[2, 3], [-1, -2]])
    assert remote_row_counts(plan) == (4, 2, 2)
    path = tmp_path / "plan.pt"
    torch.save(vars(plan), path)
    monkeypatch.setattr(sys, "argv", ["replay", "--plan", str(path)])
    with pytest.raises(ValueError, match="source=0, token=0, destination=1"):
        main()
    assert not capsys.readouterr().out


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
        # The empty rank still has a padded token in the original plan.
        assert report["remote_rows_without_dedup"] == 8
        assert report["signed_primary_remote_rows"] == 2
        assert report["ideal_dedup_remote_rows"] == 1


def test_multiple_tokens_restore_to_independent_slots():
    # Both sources send two tokens to the other rank. Leave one hole per
    # destination. Expected rows are written by hand, independent of replay.
    x = torch.tensor([[[10], [20]], [[30], [40]]], dtype=torch.bfloat16)
    dst = torch.tensor([[5, -9, 7, -10], [1, -4, 0, -3]], dtype=torch.int32)
    weights = torch.tensor(
        [[[0.125, 0.875], [0.25, 0.75]], [[0.375, 0.625], [0.5, 0.5]]]
    )
    plan = Plan(x, dst, weights, torch.ones_like(weights, dtype=torch.bool), nvs=5)
    expected_hidden = [[40, 30, 40, 30, 0], [10, 0, 20, 10, 20]]
    expected_weights = [
        [0.5, 0.375, 0.5, 0.625, 0],
        [0.125, 0, 0.25, 0.875, 0.75],
    ]
    for dedup, rows in [(False, 8), (True, 4)]:
        result = replay(plan, dedup=dedup)
        assert result.hidden.squeeze(-1).tolist() == expected_hidden
        assert result.weights.tolist() == expected_weights
        assert result.remote_rows == rows
        assert result.remote_bytes == rows * 2
