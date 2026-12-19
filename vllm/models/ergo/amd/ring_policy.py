# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The ring placement of Ergo's routed experts (`KernelConfig.ring_expert_copies`
= H), independent of the kernels that run it.

With expert parallelism, rank r holds the routed experts of block r. On the
ring, it also holds copies of up to H experts of block r - 1 (H = the block
size: all of them). Each step, a picked expert with a copy runs on one of its
two holders, by a min-max plan over the step's picked experts per block
(`plan`): the busiest rank streams fewer experts. Every rank computes the plan
from the same routing, so every pick runs on exactly one holder.

For H below the block size, the copied ("hot") experts follow the traffic:
every `EVERY` steps the most-picked experts of each block over the last
`WINDOW` steps replace the least-picked copies, at most as many per block as
the copy pool has free slots (`SPARE`; `RingSchedule`). The copies in force stay intact
until all ranks switch to the new set on a common step.
"""

import numpy as np

EXPERTS = 256  # routed experts
# `ring_tables` (int32 words, uncached), the launches' view of the placement:
# the host's (switch step << 1) | the half in force from it; the step's half,
# set before the step's first launch; per half and layer each block's copied
# experts (a mask); per half and layer the copy slot of each of rank r - 1's
# experts (-1: none); `T_COUNT`, per layer and global expert, how many steps this
# rank ran that expert (each launch path adds one per expert it runs, never the
# whole step's picks), so the sum over the ranks (`RingPool`, before every
# re-plan) is each expert's picks. Each kind starts on its own 256 bytes.
LAYERS = 64
T_SWITCH = 0
T_PHASE = 64
T_MASK = 128
T_SLOT = T_MASK + 2 * LAYERS * 8
T_COUNT = T_SLOT + 2 * LAYERS * 32
T_WORDS = T_COUNT + LAYERS * EXPERTS
# copy slots past H: a re-plan copies a block's new experts into them while the
# H in force stay intact
SPARE = 1
EVERY = 1000
WINDOW = 2000


def ring_refusals(vllm_config) -> list[str]:
    """Why `ring_expert_copies` cannot run in this deployment (every reason;
    none when it is 0). With `--monokernel`, the causes the monokernel refuses
    itself (no expert parallelism, sleep mode, weight transfer) are left to
    its own reasons."""
    kc = vllm_config.kernel_config
    hot = kc.ring_expert_copies
    if not hot:
        return []
    mono = kc.monokernel
    pc = vllm_config.parallel_config
    block = EXPERTS // 8
    ep = pc.enable_expert_parallel or mono
    reasons = []
    if pc.tensor_parallel_size != 8 or not ep or hot > block:
        reasons.append(
            "ring_expert_copies needs TP8 with expert parallelism (at most "
            f"{block} copies a block)"
        )
    if mono and kc.monokernel_tp_experts:
        reasons.append(
            "ring_expert_copies and monokernel_tp_experts exclude each other"
        )
    if vllm_config.model_config.hf_config.num_hidden_layers > LAYERS:
        reasons.append(f"ring_expert_copies takes at most {LAYERS} layers")
    if not mono and vllm_config.model_config.enable_sleep_mode:
        # the copy region lives outside the memory pool sleep releases
        reasons.append("ring_expert_copies: no sleep mode")
    if not mono and vllm_config.weight_transfer_config is not None:
        reasons.append("ring_expert_copies: no weight transfer")
    return reasons


def pool_slots(hot: int, block: int) -> int:
    """Copy slots a rank holds for H = `hot`: H + SPARE, or the whole block
    (the full ring: every expert copied, no spare needed) once that is as
    many."""
    return min(hot + SPARE, block)


def plan(loads, copied) -> tuple[int, list[int]]:
    """The step's placement: `loads[b]` picked experts in block b, `copied[b]`
    of them with a copy on rank b + 1 (mod the ranks). Returns (the busiest
    rank's count, `moved[b]`: how many of block b's picked experts with a copy
    run on rank b + 1, the highest-indexed ones). `moved` is the smallest flow
    on the ring that keeps every rank at or below T, for the smallest T it
    allows within 8 of the uncapped bound (Tm, the largest of ceil(D / ranks)
    and, over every arc of n consecutive blocks, ceil(arc / (n + 1))); none:
    nothing moves."""
    nb = len(loads)
    tm = -(-sum(loads) // nb)
    for end in range(nb):
        arc = 0
        for n in range(1, nb):
            arc += loads[(end - n + 1) % nb]
            tm = max(tm, -(-arc // (n + 1)))

    def flow(t):
        out = []
        for end in range(nb):
            arc, c = 0, 0
            for n in range(1, nb + 1):
                arc += loads[(end - n + 1) % nb]
                c = max(c, arc - n * t)
            out.append(c)
        return out

    for t in range(tm, tm + 8):
        moved = flow(t)
        if all(m <= c for m, c in zip(moved, copied)):
            return t, moved
    return max(loads), [0] * nb


def owners(picked: np.ndarray, copies: np.ndarray, block: int) -> np.ndarray:
    """Holder rank of every picked expert. `picked`: bool [experts] (the
    step's union), `copies`: bool [experts] (has a copy on the next rank)."""
    nb = len(picked) // block
    pk = picked.reshape(nb, block)
    hot = (picked & copies).reshape(nb, block)
    _, moved = plan(pk.sum(1).tolist(), hot.sum(1).tolist())
    out = np.full(len(picked), -1)
    for b in range(nb):
        movers = np.flatnonzero(hot[b])[::-1][: moved[b]]
        out[b * block + np.flatnonzero(pk[b])] = b
        out[b * block + movers] = (b + 1) % nb
    return out


def copy_ids(slots: list[dict[int, int]], block: int, rows: int) -> np.ndarray:
    """Where each expert's copy sits, in the numbering of a launch that holds
    `rows` experts a rank (a rank's own block, then its copy slots): block b's
    expert i in slot s is row `block + s` of rank b + 1. `slots[b]`: block b's
    {expert in the block: slot} in force. -1: no copy."""
    nb = len(slots)
    out = np.full(nb * block, -1, np.int32)
    for b, held in enumerate(slots):
        for i, s in held.items():
            out[b * block + i] = (b + 1) % nb * rows + block + s
    return out


def choose(counts: np.ndarray, active: set[int], hot: int, pool: int) -> set[int]:
    """A block's new hot set from its experts' pick counts: the `hot`
    most-picked, bringing in at most as many new experts as the pool has slots
    the active set does not use (the most-picked first), the rest from the
    active set by count. Deterministic (ties by index)."""
    order = [int(i) for i in np.argsort(-counts, kind="stable")]
    new = [i for i in order[:hot] if i not in active][: pool - len(active)]
    keep = [i for i in order if i in active][: hot - len(new)]
    return set(new) | set(keep)


def assign(new: set[int], slots: dict[int, int], contents: list[int]):
    """Copy slots for a block's new set: an expert in force keeps its slot,
    others take a slot the set in force does not use (one that already holds
    it if any). Returns ({expert: slot}, [(expert, slot) to copy])."""
    out = {i: s for i, s in slots.items() if i in new}
    free = [s for s in range(len(contents)) if s not in slots.values()]
    copies = []
    for i in sorted(new - set(out)):
        s = next((s for s in free if contents[s] == i), free[0])
        free.remove(s)
        out[i] = s
        if contents[s] != i:
            copies.append((i, s))
    return out, copies


class RingSchedule:
    """The hot sets of every (layer, block) and the copies each re-plan makes.
    `first` places each block's first H experts (no traffic prior); `replan`
    takes the cumulative pick counts per layer at a step and returns, per
    layer and block, (the new {expert: slot}, the copies to make). A pool of
    the whole block is the full ring (`full`)."""

    def __init__(self, layers, blocks: int, block: int, hot: int) -> None:
        self.layers, self.blocks, self.block = list(layers), blocks, block
        self.pool = pool_slots(hot, block)
        self.full = self.pool == block
        self.hot = block if self.full else hot
        self.slots = {i: [{} for _ in range(blocks)] for i in self.layers}
        self.contents = {
            i: [[-1] * self.pool for _ in range(blocks)] for i in self.layers
        }
        # (step, cumulative counts) back to the window's start
        self.history: list[tuple[int, dict]] = []

    def first(self) -> dict:
        counts = np.tile(np.arange(self.block, 0, -1), self.blocks)
        return self._plan({i: counts for i in self.layers})

    def replan(self, cumulative: dict[int, np.ndarray], step: int, window: int):
        self.history.append((step, {i: c.copy() for i, c in cumulative.items()}))
        # the latest snapshot at least `window` steps old, if any, is the base
        k = max((j for j, (t, _) in enumerate(self.history) if t <= step - window),
                default=None)  # fmt: skip
        if k is None:
            return self._plan(cumulative)
        del self.history[:k]
        old = self.history[0][1]
        return self._plan({i: c - old[i] for i, c in cumulative.items()})

    def _plan(self, counts: dict) -> dict:
        out = {}
        for i in self.layers:
            out[i] = []
            for b in range(self.blocks):
                c = counts[i][b * self.block : (b + 1) * self.block]
                act = self.slots[i][b]
                new = choose(c, set(act), self.hot, self.pool)
                out[i].append(assign(new, act, self.contents[i][b]))
        return out

    def commit(self, plan: dict) -> None:
        """The plan is in force on every rank."""
        for i in self.layers:
            for b, (slots, copies) in enumerate(plan[i]):
                self.slots[i][b] = slots
                for e, s in copies:
                    self.contents[i][b][s] = e
