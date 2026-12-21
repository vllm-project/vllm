# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import random

import pytest

from vllm.model_executor.offloader.moe_placement import (
    check_expert_ids,
    gpu_bytes,
    load_expert_counts,
    num_gpu_experts,
    page_ranges,
    select_gpu_experts,
)

pytestmark = pytest.mark.skip_global_cleanup

COUNTS = {0: {0: 5.0, 1: 9.0, 3: 1.0}, 1: {0: 9.0, 2: 7.0}, 2: {}}


def _write(tmp_path, obj) -> str:
    path = tmp_path / "counts.json"
    path.write_text(json.dumps(obj))
    return str(path)


def test_load_expert_counts(tmp_path):
    path = _write(tmp_path, {"0": {"1": 9, "0": 5.5}, "3": {}})
    assert load_expert_counts(path) == {0: {1: 9.0, 0: 5.5}, 3: {}}


@pytest.mark.parametrize(
    "obj",
    [
        {},
        [],
        {"x": {}},
        {"-1": {}},
        {"0": []},
        {"0": {"a": 1}},
        {"0": {"1": -1}},
        {"0": {"1": True}},
        {"0": {"1": "3"}},
        {"0": {"1": float("inf")}},
    ],
)
def test_load_expert_counts_rejects(tmp_path, obj):
    with pytest.raises(ValueError):
        load_expert_counts(_write(tmp_path, obj))


def test_check_expert_ids():
    check_expert_ids(COUNTS, 4, "c.json")
    with pytest.raises(ValueError, match="layer 0"):
        check_expert_ids(COUNTS, 3, "c.json")


def test_num_gpu_experts():
    assert num_gpu_experts(10, 100, 0) == 10
    assert num_gpu_experts(10, 100, 1) == 9  # at least the requested bytes
    assert num_gpu_experts(10, 100, 300) == 7
    assert num_gpu_experts(10, 100, 10**6) == 0


def test_select_global_ties_and_missing_experts():
    gpu = select_gpu_experts(COUNTS, [0, 1, 2], range(4), 4, "global")
    # 9@(0,1), 9@(1,0), 7@(1,2), 5@(0,0); ties by layer then expert id
    assert gpu == {0: {0, 1}, 1: {0, 2}, 2: frozenset()}
    gpu = select_gpu_experts(COUNTS, [0, 1, 2], range(4), 7, "global")
    # then 1@(0,3), then zeros: (0,2), (1,1)
    assert gpu == {0: {0, 1, 2, 3}, 1: {0, 1, 2}, 2: frozenset()}


def test_select_per_layer():
    gpu = select_gpu_experts(COUNTS, [0, 1, 2], range(4), 7, "per-layer")
    assert gpu == {0: {0, 1}, 1: {0, 2}, 2: {0, 1}}


def test_select_restricted_experts():
    # expert parallel: only this rank's global ids compete
    gpu = select_gpu_experts(COUNTS, [0, 1], [2, 3], 2, "global")
    assert gpu == {0: {3}, 1: {2}}


@pytest.mark.parametrize("page", [4096, 65536])
@pytest.mark.parametrize("gpu_rounds_up", [True, False])
def test_page_ranges_properties(page, gpu_rounds_up):
    rng = random.Random(0)
    for slab in [page, 3 * page, 1440 * 5760, page // 3, 8 * page + 7, 518400]:
        for _ in range(50):
            on_gpu = [rng.random() < 0.5 for _ in range(rng.randint(1, 40))]
            nbytes = slab * len(on_gpu)
            ranges = page_ranges(slab, on_gpu, page, gpu_rounds_up)
            requested = slab * sum(on_gpu)
            effective = gpu_bytes(ranges, nbytes)
            boundaries = sum(a != b for a, b in zip(on_gpu, on_gpu[1:]))
            if gpu_rounds_up:
                assert requested <= effective <= requested + boundaries * page
            else:
                assert requested - boundaries * page <= effective <= requested
            assert all(a.on_gpu != b.on_gpu for a, b in zip(ranges, ranges[1:]))
            if slab % page == 0:
                assert effective == requested
                for r in ranges:
                    assert all(on_gpu[r.begin // slab : r.end // slab]) == r.on_gpu


def test_page_ranges_short_run_collapses():
    page = 65536
    slab = page // 4
    # one CPU expert (a quarter page) between GPU experts
    up = page_ranges(slab, [True] * 6 + [False] + [True] * 5, page, True)
    assert [(r.begin, r.end, r.on_gpu) for r in up] == [(0, 3 * page, True)]
    down = page_ranges(slab, [True] * 6 + [False] + [True] * 5, page, False)
    assert [(r.begin, r.end, r.on_gpu) for r in down] == [
        (0, page, True),
        (page, 2 * page, False),
        (2 * page, 3 * page, True),
    ]


def test_page_ranges_tail():
    page = 4096
    ranges = page_ranges(5000, [False, True], page)
    # GPU run grows down over the straddling page and owns the tail
    assert [(r.begin, r.end, r.on_gpu) for r in ranges] == [
        (0, 4096, False),
        (4096, 12288, True),
    ]
