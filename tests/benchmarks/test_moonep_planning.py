# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check bounded selection and full compaction on fixed MoonEP allocations."""

import json
import sys

import pytest
import torch

from benchmarks.kernels.benchmark_moonep_planning import (
    argmax_candidates,
    compact_candidates,
    load_allocation,
    main,
    planning_blocks,
    rank_candidates,
    sorted_reference,
    triton_candidates,
)


def test_ties_truncation_and_empty_slots():
    counts = torch.tensor(
        [[99, 0, 1, 5, 5, 5], [0, 4, 88, 0, 0, 0], [0] * 6], dtype=torch.int32
    )
    selected, groups = rank_candidates(counts, slots=2, blocks=8)
    torch.testing.assert_close(argmax_candidates(counts, 2), (selected, groups))
    assert selected.tolist() == [[5, 4], [1, -1], [-1, -1]]
    assert groups.tolist() == [
        [99, 0, 1, 5, 0, 0, 5, 5],
        [0, 0, 88, 0, 0, 0, 4, 0],
        [0] * 8,
    ]


@pytest.mark.parametrize("ranks,experts,slots", [(1, 8, 2), (3, 27, 6), (4, 128, 4)])
@pytest.mark.parametrize("blocks", [8, 32])
def test_random_allocations(ranks, experts, slots, blocks):
    g = torch.Generator().manual_seed(42)
    for _ in range(5):
        counts = torch.randint(0, 6, (ranks, experts), dtype=torch.int32, generator=g)
        original = counts.clone()
        ids, groups = rank_candidates(counts, slots, blocks)
        expected = sorted_reference(original, slots)
        torch.testing.assert_close((ids, groups), expected)
        torch.testing.assert_close(argmax_candidates(counts, slots), expected)
        assert torch.equal(counts, original)
        assert torch.equal(groups.sum(1), counts.sum(1))


def test_planning_width():
    assert planning_blocks(8192) == 8
    assert planning_blocks(8193) == 32
    assert planning_blocks(8193, default=12) == 12
    assert planning_blocks(8193, default=96) == 32
    assert planning_blocks(1, override=56) == 56
    with pytest.raises(ValueError, match="blocks"):
        planning_blocks(1, override=7)


@pytest.mark.parametrize("width", [-1, 57])
@pytest.mark.parametrize("run", [rank_candidates, triton_candidates])
def test_invalid_width_before_launch(run, width):
    with pytest.raises(ValueError, match="blocks"):
        run(torch.ones(2, 4, dtype=torch.int32), slots=1, blocks=width)


def test_compact_layout_and_expert_conservation():
    # Rank 1 has two remote experts on opposite sides of its local range.
    counts = torch.tensor(
        [[4, 2, 0, 0, 0, 0], [1, 0, 2, 0, 3, 0], [0, 0, 0, 0, 1, 5]],
        dtype=torch.int32,
    )
    original = counts.clone()
    ids, groups = compact_candidates(counts)
    assert ids.tolist() == [[-1, -1], [0, 4], [-1, -1]]
    assert groups.tolist() == [[4, 2, 0, 0], [2, 0, 1, 3], [1, 5, 0, 0]]
    ranked, _ = rank_candidates(counts, slots=2, blocks=8)
    assert ranked[1].tolist() == [4, 0]
    local, remote = groups.chunk(2, dim=1)
    restored = torch.block_diag(*local)
    restored.scatter_add_(1, ids.long().clamp_min(0), remote)
    assert torch.equal(restored, original)
    assert torch.equal(counts, original)


def _cli(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["bench", "--iters", "1", *args])
    main()
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def test_balanced_allocation_with_limited_slots(tmp_path, monkeypatch, capsys):
    # MoonEP 7745ffa with both sources routing twice to [4, 5] and [6, 7].
    # Rank 0 receives experts 4 and 5. Only 5 fits the single prefetch slot.
    alloc = torch.tensor(
        [[0, 0, 0, 0, 4, 4, 0, 0], [0, 0, 0, 0, 0, 0, 4, 4]], dtype=torch.int32
    )
    ids, groups = rank_candidates(alloc, slots=1, blocks=8)
    assert ids.tolist() == [[5], [-1]]
    assert groups.tolist() == [
        [0, 0, 0, 0, 4, 0, 0, 0, 4],
        [0, 0, 0, 0, 0, 0, 4, 4, 0],
    ]
    path = tmp_path / "alloc.pt"
    torch.save(alloc, path)
    args = ("--alloc", str(path), "--slots", "1")
    results = _cli(monkeypatch, capsys, *args)
    assert [r["selector"] for r in results] == ["argmax", "rank", "compact"]
    assert [r["slots"] for r in results] == [1, 1, 4]
    assert [r["over_budget_ranks"] for r in results] == [1, 1, 0]
    for result in results:
        assert result["workload"] == "allocation"
        assert result["remote_experts_per_rank"] == [2, 0]
        assert result["routes_per_rank"] == 8 and result["verified"]
    with pytest.raises(SystemExit):
        _cli(monkeypatch, capsys, *args, "--tokens", "1")


def test_compact_overflow_never_reports_a_timing(tmp_path, monkeypatch, capsys):
    counts = torch.ones(3, 6, dtype=torch.int32)
    with pytest.raises(ValueError, match="Too many"):
        compact_candidates(counts)
    path = tmp_path / "dense.pt"
    torch.save(counts, path)
    first, second, compact = _cli(monkeypatch, capsys, "--alloc", str(path))
    assert first["verified"] and second["verified"]
    assert compact["skipped"] and compact["over_budget_ranks"] == 3
    assert "mean_us" not in compact and "verified" not in compact


@pytest.mark.parametrize(
    "bad",
    [
        torch.ones(2, 4),
        torch.ones(2, 3, dtype=torch.int32),
        torch.empty(0, 4, dtype=torch.int32),
        torch.zeros(2, 4, dtype=torch.int32),
        torch.tensor([[2, -1], [1, 0]], dtype=torch.int32),
        torch.tensor([[1, 0], [1, 1]], dtype=torch.int32),
    ],
)
def test_reject_invalid_allocations(tmp_path, bad):
    path = tmp_path / "bad.pt"
    torch.save(bad, path)
    with pytest.raises(ValueError, match="Expected"):
        load_allocation(str(path))


@pytest.mark.parametrize("routes,auto", [(8192, 8), (8193, 32)])
def test_auto_and_fixed_widths_on_same_input(monkeypatch, capsys, routes, auto):
    args = ("--tokens", str(routes), "--topk", "1")
    default = _cli(monkeypatch, capsys, *args)
    sweep = _cli(monkeypatch, capsys, *args, "--blocks", "8", "32", "56")
    assert [r["blocks"] for r in default] == [None, auto, None]
    assert [r["blocks"] for r in sweep] == [None, 8, 32, 56, None]
    for r in default + sweep:
        assert r["verified"] and r["routes_per_rank"] == routes
        assert r["auto_blocks"] == auto
        assert r["remote_experts_per_rank"] == default[0]["remote_experts_per_rank"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("blocks", [8, 32])
def test_triton_selector(blocks):
    g = torch.Generator().manual_seed(7)
    counts = torch.randint(0, 5, (4, 100), dtype=torch.int32, generator=g)
    expected = sorted_reference(counts, 5)
    actual = triton_candidates(counts.cuda(), 5, blocks)
    torch.testing.assert_close(tuple(t.cpu() for t in actual), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("method", ["argmax", "compact"])
def test_triton_layouts(method):
    counts = torch.tensor(
        [[0, 0, 4, 4, 0, 0], [0, 0, 0, 8, 0, 0], [1, 7, 0, 0, 0, 0]],
        dtype=torch.int32,
    )
    slots = 2 if method == "compact" else 1
    expected = sorted_reference(counts, slots, compact=method == "compact")
    data = counts.cuda()
    actual = triton_candidates(data, slots, 1, method)
    torch.testing.assert_close(tuple(t.cpu() for t in actual), expected)
    assert torch.equal(data.cpu(), counts)
