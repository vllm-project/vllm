# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The LDS plan of a wide launch of the Flash layer kernel: an MTP verify step
(`tpr` rows a request) with block-FP8 experts."""

from vllm.models.glm5next.amd.specialized_decode.mono.config import (
    HC_MULT,
    HIDDEN,
    KDA_DIM,
    MOE_SLOTS,
    N_EXPERTS,
    Q_LORA,
    TOP_K,
    V_DIM,
    FlashShard,
)
from vllm.models.glm5next.amd.specialized_decode.mono.ffn.layout import (
    IN_TILE,
    N_SPLIT,
    O_TILE,
    QB_TILE,
    UV_TILE,
)
from vllm.models.glm5next.amd.specialized_decode.mono.layout import (
    BLOCKS,
    ROW_TILE,
    UG_TILE,
    WAVES,
)

# block-FP8 experts: the K values that share one f32 scale where the launch quantizes
# an activation (the FFN input row, a (row, slot)'s mid); four K 32 FP8 MFMAs sum one
ACT_BLOCK = 128
# expert-major MoE: wave w lists the picked experts 8 l + w, in order
UNIT_LIST = N_EXPERTS // WAVES
# rows a unit of the expert-major MoE holds at most (its record packs a slot a row)
UNIT_ROWS = 12
assert N_EXPERTS % WAVES == 0 and UNIT_LIST <= 64
# the builder's constants a verify step's stages take
BUILDER_NAMES = (
    "H HG INDEX_K_MAX INDEX_Q_MAX IQ_KP KT_OFF KVX MH N_IN O8 P PL_OFF QB8 QB_ROWS "
    "QKV8 QS RED_OFF S SEL_BINS SEL_CAP SEL_CHUNK SEL_ITEMS SPLIT_SUBS SPLIT_TILE SY "
    "W X_WORDS base expert_inter kv_fp8 tpr"
)
# the pool select of a sparse-attention launch: the LDS words of its counters (256
# digits, the waves' totals and bases), and the candidates it keeps in X, the same
# at every width (a request's selection does not depend on its step's)
SELECT_KEYS = 320
SELECT_CAP = 4096


def row_groups(samples: int, per: int) -> list[tuple[int, int]]:
    """(first row, rows) of a step's rows taken `per` at a time."""
    return [(first, min(per, samples - first)) for first in range(0, samples, per)]


def staged_rows(samples: int, k: int, words: int | None) -> int:
    """Rows of a bf16 [k] vector a projection task stages in LDS at once: every
    row, or what `words` LDS words hold."""
    return samples if words is None else max(1, min(samples, words // (k // 2)))


def route_words(groups: int, cap: int) -> int:
    """LDS words of the MoE's route table. One group: a list a wave, its count
    and 2 words a unit. More groups: a group's table is packed, the waves' counts
    and first units, then the group's units (a row picks TOP_K experts)."""
    if groups == 1:
        return WAVES * (2 * UNIT_LIST + 1)
    return groups * (2 * WAVES + 2 * min(N_EXPERTS, cap * TOP_K))


def wide_plan(
    samples: int,
    npes: int,
    inter: int,
    kda: bool,
    lds_words: int,
    split: int = 0,
    request: int = 0,
) -> dict:
    """LDS regions (f32 words) of a wide launch (a verify step with block-FP8
    experts) in `lds_words` of LDS; `split`: the X words of a sparse-attention
    launch's split tile and pool select; `request`: the rows of a request.

    The MoE is expert-major: the rows of a group (`cap` at most, the columns of
    an MFMA tile) are staged together, so an expert's weights are read once a
    group. X is every stage's staging area in turn; the fewest groups that fit
    are taken, of whole requests where that fits too (a request's rows pick
    much the same experts), then the rows a projection stages at once (`front`:
    K = HIDDEN, `o`: the attention's o_proj) from what is left (`stage`)."""
    S, shard = samples, FlashShard(npes)
    # lane r of wave 0 waits for a workgroup's r-th split task
    if split and S * (shard.mla_heads // WAVES) * N_SPLIT > 64 * BLOCKS:
        raise ValueError(f"{S} rows give a workgroup more than 64 split tasks")
    blocks = inter // ACT_BLOCK
    caps = []
    for n in range(1, S + 1):
        cap = -(-S // n)
        if request and cap > request:
            caps.append(-(-cap // request) * request)
        caps.append(cap)
    for cap in caps:
        if cap > UNIT_ROWS:
            continue
        groups = -(-S // cap)
        plan = {
            "cap": cap,
            "misc": max(
                64,
                S * HC_MULT * (1 + HC_MULT),
                8 + cap * (HIDDEN // ACT_BLOCK),
                8 + cap * MOE_SLOTS * blocks,
            ),
            "keys": S * MOE_SLOTS,
            "dnw": S * MOE_SLOTS,
            # the waves' MFMA tiles; a group's shared-expert mid for the down
            "red": max(WAVES * 64 * 4, cap * inter // 4),
            "out": max(S * O_TILE, cap * 2 * UG_TILE),
            "rt": route_words(groups, cap),
        }
        if split:
            # the pool select's counters (red still starts at a multiple of 4
            # words past dnw)
            plan["keys"] = max(
                plan["keys"], SELECT_KEYS + -(SELECT_KEYS + plan["dnw"]) % 4
            )
            # q_b's tiles of every row and a uv tile run past out into the route
            # table's words: the MoE builds the table after the attention
            assert plan["out"] + plan["rt"] >= max(S * QB_TILE, UV_TILE)
        # 16-byte LDS loads start at a multiple of 4 words in every region
        plan["misc"] = -(-plan["misc"] // 4) * 4
        left = lds_words - sum(v for k, v in plan.items() if k != "cap")
        x = {
            "router": HIDDEN // 2,
            "seam": S * ROW_TILE * (1 + (2 if kda or split else 1) * HC_MULT),
            "route": 2 * groups * N_EXPERTS,
            "xq": cap * HIDDEN // 4,
            "mid": cap * TOP_K * inter // 4,
        }
        if kda:
            plan["front"] = staged_rows(S, HIDDEN, left)
            plan["o"] = staged_rows(S, shard.kda_proj, left)
            x["front"] = plan["front"] * HIDDEN // 2
            x["o"] = plan["o"] * shard.kda_proj // 2
            # the recurrence: q, k, v and the decays of a request's rows
            x["kda"] = max(8, min(S, IN_TILE), 4 * request) * KDA_DIM
        if split:
            o = shard.mla_heads * V_DIM
            plan["front"] = staged_rows(S, HIDDEN, left)
            plan["o"] = staged_rows(S, o, left)
            x["front"] = plan["front"] * HIDDEN // 2
            x["o"] = plan["o"] * o // 2
            # q_b and the index query: the columns of an MFMA tile at most
            x["q_a"] = min(staged_rows(S, Q_LORA, left), 16) * Q_LORA // 2
            x["split"] = split
        if max(x.values()) > left:
            continue
        # what a projection may stage its rows in: `staged_rows(rows, k, stage)`
        plan["stage"] = left
        plan["x"] = max(x.values())
        return plan
    raise ValueError(f"{samples} rows need more than {4 * lds_words} bytes of LDS")
