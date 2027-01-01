# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The LDS plan, mailboxes and stages of a wide Flash launch (an MTP verify step
with block-FP8 experts, the gfx942 launch): pure Python, no GPU and no FlyDSL."""

import pytest

from vllm.models.glm5next.amd.specialized_decode.mono.config import (
    HIDDEN,
    MOE_SLOTS,
    N_EXPERTS,
    TOP_K,
)
from vllm.models.glm5next.amd.specialized_decode.mono.ffn import layout as L
from vllm.models.glm5next.amd.specialized_decode.mono.ffn import verify_layout as V

# gfx942: 64 KiB of LDS a workgroup, in f32 words
LDS = 16384
REGIONS = ("x", "misc", "keys", "dnw", "red", "out", "rt")
WIDTHS = (2, 4, 6, 8, 12, 16, 18, 24)


@pytest.mark.parametrize("kda", [False, True])
@pytest.mark.parametrize("rows", WIDTHS)
def test_plan_fits_the_lds_and_holds_what_a_stage_stages(rows, kda):
    plan = V.wide_plan(rows, 4, 512, kda, LDS)
    assert sum(plan[k] for k in REGIONS) <= LDS
    cap = plan["cap"]
    groups = V.row_groups(rows, cap)
    assert sum(n for _, n in groups) == rows
    assert all(n <= V.UNIT_ROWS for _, n in groups)
    # a group's FP8 input rows, its routed mid and (in red) its shared mid
    assert plan["x"] >= cap * HIDDEN // 4
    assert plan["x"] >= cap * TOP_K * 512 // 4
    assert plan["red"] >= max(cap * 512 // 4, 8 * 64 * 4)
    assert plan["misc"] >= 8 + cap * MOE_SLOTS * 4
    assert plan["out"] >= max(rows * 16, cap * 32)
    # the waves' counts, 2 words a unit the group's rows can pick
    assert plan["rt"] >= len(groups) * (8 + 2 * min(N_EXPERTS, cap * TOP_K))
    if kda:
        assert 1 <= plan["front"] <= rows and 1 <= plan["o"] <= rows
        assert plan["x"] >= plan["front"] * HIDDEN // 2
        assert plan["x"] >= plan["o"] * 2048 // 2
        # the recurrence keeps q, k, v and the decays of a request's rows
        tpr = 6 if rows % 6 == 0 else 2
        assert V.wide_plan(rows, 4, 512, kda, LDS, request=tpr)["x"] >= 4 * tpr * 128


# gfx942's split tile of a sparse-attention launch: 8 + 32 latent rows of 260
# words, then 8 x 17 words of P and rescales
SPLIT = 10536


@pytest.mark.parametrize("rows", [6, 12, 18, 24])
def test_plan_of_a_sparse_attention_launch(rows):
    plan = V.wide_plan(rows, 4, 512, False, LDS, SPLIT)
    assert sum(plan[k] for k in REGIONS) <= LDS
    # the split tile; the pool select's histogram, then its candidates
    assert plan["x"] >= max(SPLIT, 4096, 2 * V.SELECT_CAP)
    # the pool select's counters; q_b's tiles of every row, in out and the
    # route table's words behind it
    assert plan["keys"] >= V.SELECT_KEYS
    assert plan["out"] + plan["rt"] >= rows * L.QB_TILE
    # the waves' 16-byte loads of red
    assert (plan["x"] + plan["misc"] + plan["keys"] + plan["dnw"]) % 4 == 0
    # q_a | kv_a and o_proj stage 4096 values a row: 2048 words
    for stage in ("front", "o"):
        assert 1 <= plan[stage] <= rows and plan["x"] >= plan[stage] * 2048
    # one and two requests' rows stay together a request
    assert rows > 12 or plan["front"] == plan["o"] == 6


@pytest.mark.parametrize("rows", [r for r in WIDTHS if r <= V.UNIT_ROWS])
def test_one_group_reads_an_expert_once(rows):
    assert V.wide_plan(rows, 4, 512, True, LDS)["cap"] == rows


# 6 rows a request
@pytest.mark.parametrize(
    ("rows", "split", "groups"),
    [
        (12, 0, [12]),
        (18, 0, [12, 6]),
        (24, 0, [12, 12]),
        (18, SPLIT, [12, 6]),
        (24, SPLIT, [12, 12]),
    ],
)
def test_row_groups_are_whole_requests_where_they_fit(rows, split, groups):
    plan = V.wide_plan(rows, 4, 512, not split, LDS, split, 6)
    assert [n for _, n in V.row_groups(rows, plan["cap"])] == groups


def test_plan_refuses_what_the_lds_cannot_hold():
    with pytest.raises(ValueError, match="bytes of LDS"):
        V.wide_plan(12, 4, 512, True, 4096)


def test_plan_refuses_more_split_tasks_than_wave_0_has_lanes():
    # TP4: 64 split tasks a row, a workgroup's 256 apart, one lane of wave 0 each
    V.wide_plan(256, 4, 512, False, 1 << 30, SPLIT)
    with pytest.raises(ValueError, match="split tasks"):
        V.wide_plan(257, 4, 512, False, 1 << 30, SPLIT)


@pytest.mark.parametrize("rows", [6, 12, 18, 24])
def test_wide_mailboxes_and_stages(rows):
    sc, _ = L.layout(rows, 4, 512, kda=True, wide=True)
    pairs = rows * MOE_SLOTS * 512
    # mid as bf16 pairs, its FP8 words, one scale a 128 block
    assert sc["midq"] - sc["mid"] >= pairs // 2 * 8
    assert sc["midqs"] - sc["midq"] >= pairs // 4 * 8
    stages = dict(L.stage_tasks(rows, 512, 4, kda=True, tpr=6, wide=True))
    assert stages["ug"] == stages["down"] == 256
    assert stages["midq"] == rows * MOE_SLOTS <= 256
    # the 401 in-proj tiles two a task: one pass of the grid
    assert stages["inproj"] == 201
    assert "midq" in L.POLL_STAGES
    # a launch that is not wide keeps its mailboxes and stages
    plain = dict(L.stage_tasks(8, 512, 4, kda=True))
    assert "midq" not in plain and plain["inproj"] == 401
    assert "midq" not in L.layout(8, 4, 512, kda=True)[0]
