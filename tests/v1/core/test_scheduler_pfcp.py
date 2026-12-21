# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill context parallelism across DP ranks (PFCP): the slice planner
(v1/core/sched/pf_cp_plan.py) and the scheduler side (v1/core/sched/pfcp.py).

Planner tests are pure Python. The scheduler tests run W schedulers (one per DP
rank) in threads, joined by a fake DP all-reduce (sum of int64 vectors), so every
rank makes exactly one exchange per step and derives the same plan."""

import threading

import pytest

from vllm.v1.core.sched import pf_cp_plan as PP
from vllm.v1.core.sched.pfcp import PfcpState
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request

from .utils import create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test


# --- planner -------------------------------------------------------------------


def _check(sl, tokens, free=None, owner=None):
    assert sum(s.tokens for s in sl) == tokens
    off = 0
    for i, s in enumerate(sl):
        assert s.start == off
        off += s.tokens
        assert s.start % PP.CHUNK == 0
        if i < len(sl) - 1:
            assert s.tokens % PP.CHUNK == 0
    if owner is not None:
        assert sl[-1].rank == owner
    assert len({s.rank for s in sl}) == len(sl)


def test_plan_owner_last_fills_free_budget():
    free = [1000, 4800, 4800, 4800]
    sl = PP.plan_slices(free, 0, 16384, cp_min=512)
    _check(sl, sum(s.tokens for s in sl), owner=0)
    # helpers by most free (ties: lower rank), each within its free budget
    assert [s.rank for s in sl] == [1, 2, 3, 0]
    assert all(s.tokens <= free[s.rank] for s in sl[:-1])
    assert sl[-1].tokens <= free[0]


def test_plan_fits_whole_request_and_owner_takes_remainder():
    sl = PP.plan_slices([2000, 3008, 3008, 0], 0, 7000, cp_min=512)
    _check(sl, 7000, owner=0)
    assert [s.rank for s in sl] == [1, 2, 0]
    assert sl[-1].tokens <= 2000
    # a remainder past the owner's budget shortens the chunk instead
    sl = PP.plan_slices([1024, 1024, 1024, 1024], 0, 3880, cp_min=128)
    assert sl[-1].tokens <= 1024 and all(s.tokens <= 1024 for s in sl)
    assert sum(s.tokens for s in sl) <= 3880


def test_plan_owner_needs_one_chunk_of_budget():
    # the owner computes the last slice: no budget of its own -> it waits
    assert PP.plan_slices([0, 0, 0, 0], 2, 50000) == []
    assert PP.plan_slices([8, 8192, 8192, 8192], 0, 50000, cp_min=512) == []
    sl = PP.plan_slices([16, 8192, 8192, 8192], 0, 50000, cp_min=512)
    _check(sl, sum(s.tokens for s in sl), owner=0)
    assert sl[-1].tokens == PP.CHUNK


def test_plan_min_slice_and_max_slices():
    sl = PP.plan_slices([100, 300, 4096, 4096], 0, 50000, cp_min=512)
    assert 1 not in [s.rank for s in sl]
    sl = PP.plan_slices([100] + [4096] * 15, 0, 1 << 20, cp_min=512, cp_k=4)
    assert len(sl) == 4


def test_plan_total_align_when_chunk_does_not_end_prompt():
    sl = PP.plan_slices([1000, 3000, 3000, 3000], 0, 50000, cp_min=512, total_align=1024)
    total = sum(s.tokens for s in sl)
    assert total % 1024 == 0 and total <= 10000
    # the last chunk of the prompt is not aligned
    sl = PP.plan_slices([1000, 3008, 3008, 3008], 0, 7001, cp_min=512, total_align=1024)
    assert sum(s.tokens for s in sl) == 7001
    # a helper tail below cp_min shortens it to an aligned chunk instead
    sl = PP.plan_slices([1000, 3000, 3000, 3000], 0, 7001, cp_min=512, total_align=1024)
    total = sum(s.tokens for s in sl)
    assert total == 7001 or total % 1024 == 0


def test_plan_helper_kv_room():
    room = [0, 10_000 + 1024, 1 << 40, 1 << 40]
    sl = PP.plan_slices([1000, 4096, 4096, 4096], 0, 50000, cp_min=512, ctx=10_000, room=room)
    by = {s.rank: s for s in sl}
    s1 = by.get(1)
    assert s1 is None or 10_000 + s1.start + s1.tokens <= room[1]


def test_plan_owner_first_matches_prototype():
    sl = PP.plan_slices([2048, 4800, 4800, 4800], 0, 16384, cp_min=512, cp_k=4, owner_last=False)
    assert sl[0] == PP.CpSlice(0, 0, 2048)
    _check(sl, 16384)


def test_exchange_roundtrip_and_global_order():
    slots = 2
    secs = [
        PP.encode_section(100, [(0, 5000, 30)], slots),
        PP.encode_section(200, [], slots),
        PP.encode_section(300, [(4096, 9000, 10), (8192, 7000, 30)], slots),
    ]
    vec = [sum(x) for x in zip(*[s for s in _place(secs, slots)])]
    rooms, pooled = PP.decode(vec, 3, slots)
    assert rooms == [100, 200, 300]
    # (arrival, owner, slot, ctx, left), oldest first then owner then slot
    assert pooled == [(10, 2, 0, 4096, 9000), (30, 0, 0, 0, 5000), (30, 2, 1, 8192, 7000)]


def _place(secs, slots):
    n = PP.section_size(slots)
    out = []
    for r, sec in enumerate(secs):
        v = [0] * (n * len(secs))
        v[r * n : (r + 1) * n] = sec
        out.append(v)
    return out


def test_plan_step_identical_on_every_rank_and_budgets():
    pooled = [(1, 0, 0, 0, 30000), (2, 3, 0, 1000, 20000)]
    plans = [
        PP.plan_step(
            rank=r,
            world=4,
            budget=8192,
            counts=[2000, 0, 6000, 1000],
            rooms=[1 << 40] * 4,
            pooled=pooled,
        )
        for r in range(4)
    ]
    assert all(p.reqs == plans[0].reqs for p in plans)
    p = plans[0]
    # every rank stays within the step budget
    for r in range(4):
        assert [2000, 0, 6000, 1000][r] + p.cp_tokens[r] <= 8192
    assert all(rq.slices[-1].rank == rq.owner for rq in p.reqs)
    # the oldest request fills first; the second waits when its owner has no budget left
    assert p.reqs[0].owner == 0
    assert {(i, q) for i, q in plans[1].local()} == {
        (i, q)
        for i, rq in enumerate(p.reqs)
        for q, s in enumerate(rq.slices)
        if s.rank == 1
    }


def test_head_shards():
    assert PP.head_shards(96, 4) == [(0, 24), (24, 48), (48, 72), (72, 96)]
    hs = PP.head_shards(96, 7)
    assert hs[0][0] == 0 and hs[-1][1] == 96
    assert max(b - a for a, b in hs) - min(b - a for a, b in hs) <= 1


class _Req:
    def __init__(self, rid, prompt, computed):
        self.request_id = rid
        self.num_prompt_tokens = prompt
        self.num_computed_tokens = computed

    def is_finished(self):
        return False


def test_section_caps_chunk_at_mamba_block_boundary():
    """Gap 1: a pooled chunk ends at or before the next Mamba block
    boundary, so no prefill checkpoint falls inside a helper slice."""
    bs = 16384
    st = PfcpState(threshold=1, min_slice=512, max_slices=4, slots=4,
                   dp_rank=0, dp_size=4, total_align=bs)  # fmt: skip
    reqs = [
        _Req("a", 100_000, 0),  # 0 -> 16384 (boundary)
        _Req("b", 100_000, 2 * bs),  # aligned ctx: one block
        _Req("c", 2 * bs + 5000, 2 * bs),  # final chunk inside the block
        _Req("d", 100_000, bs + 4096),  # unaligned ctx: up to the boundary
    ]
    st.begin_step(reqs)
    sec = st.section(1 << 30, 1 << 30)
    offers = dict(zip([r.request_id for r in st.pool], st._offers))
    assert offers == {"a": bs, "b": bs, "c": 5000, "d": bs - 4096}
    for r in st.pool:
        end = r.num_computed_tokens + offers[r.request_id]
        assert end == r.num_prompt_tokens or end % bs == 0
        assert r.num_computed_tokens // bs == (end - 1) // bs
    assert len(sec) == PP.section_size(4)


# --- scheduler, W ranks in lockstep -------------------------------------------

W = 4
MNBT = 1024
THR = 2048


class _AllReduce:
    """Fake DP group: each rank's exchange blocks until every rank contributed,
    then returns the sums (one exchange per rank per step is asserted)."""

    def __init__(self, world: int):
        self.world = world
        self.barrier = threading.Barrier(world)
        self.lock = threading.Lock()
        self.buf: dict[int, list[int]] = {}
        self.calls = [0] * world
        self.out = None

    def make(self, rank: int, sched):
        def exchange(num_tokens, demand=0, cp_section=None):
            self.calls[rank] += 1
            sec = cp_section if cp_section is not None else sched.pfcp_idle_section()
            with self.lock:
                self.buf[rank] = [num_tokens] + list(sec)
            self.barrier.wait()
            counts = [self.buf[r][0] for r in range(self.world)]
            cp_vec = [x for r in range(self.world) for x in self.buf[r][1:]]
            self.barrier.wait()
            if cp_section is None:
                return max(counts)
            return max(counts), counts, cp_vec

        return exchange


def _ranks(**kw):
    out = []
    for r in range(W):
        s = create_scheduler(
            model="facebook/opt-125m",
            block_size=16,
            max_num_batched_tokens=MNBT,
            max_model_len=32768,
            long_prefill_token_threshold=MNBT,
            **kw,
        )
        s.pfcp = PfcpState(
            threshold=THR,
            min_slice=128,
            max_slices=W,
            slots=2,
            dp_rank=r,
            dp_size=W,
        )
        out.append(s)
    return out


def _step(scheds, ar):
    outs = [None] * W
    errs = []

    def run(r):
        try:
            s = scheds[r]
            s.set_dp_prefill_exchange(ar.make(r, s))
            s.pfcp.helper_ready = True
            outs[r] = s.schedule()
            s.pfcp.helper_ready = False
        except Exception as e:  # pragma: no cover - surfaced below
            errs.append(e)
            ar.barrier.abort()

    ts = [threading.Thread(target=run, args=(r,)) for r in range(W)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if errs:
        raise errs[0]
    return outs


def _finish(s, out):
    ids = list(out.num_scheduled_tokens)
    s.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=ids,
            req_id_to_index={rid: i for i, rid in enumerate(ids)},
            sampled_token_ids=[[] for _ in ids],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )


def _req(rid: str, n: int) -> Request:
    (r,) = create_requests(num_requests=1, num_tokens=n, max_tokens=1, req_ids=[rid])
    return r


def test_pooled_prompt_is_spread_over_idle_ranks():
    scheds = _ranks()
    ar = _AllReduce(W)
    big = _req("big", 9000)
    scheds[0].add_request(big)
    free0 = [s.kv_cache_manager.block_pool.get_num_free_blocks() for s in scheds]
    # step 1: admission chunk runs locally (pool = running prompts only)
    outs = _step(scheds, ar)
    assert outs[0].num_scheduled_tokens == {"big": MNBT}
    assert outs[0].pfcp is None
    for s, o in zip(scheds, outs):
        _finish(s, o)
    # step 2: pooled, cut over all four ranks, owner last
    outs = _step(scheds, ar)
    assert ar.calls == [2] * W
    out0 = outs[0].pfcp
    assert out0 is not None and out0.plan.active
    (req,) = out0.plan.reqs
    assert req.owner == 0 and req.ctx == MNBT and req.slices[-1].rank == 0
    assert req.tokens == W * MNBT
    for r in range(W):
        assert outs[r].pfcp.plan.reqs == out0.plan.reqs
        assert outs[r].total_num_scheduled_tokens <= MNBT
    # owner: local slice only, runner positions from ctx + skip
    skip = req.slices[-1].start
    assert outs[0].num_scheduled_tokens == {"big": req.slices[-1].tokens}
    assert out0.owner["big"] == (0, skip, req.tokens)
    cached = outs[0].scheduled_cached_reqs
    i = cached.req_ids.index("big")
    assert cached.num_computed_tokens[i] == MNBT + skip
    # helpers: one pseudo request each, temporary blocks for ctx + start + n
    for r in range(1, W):
        (nr,) = outs[r].scheduled_new_reqs
        (h,) = outs[r].pfcp.helpers.items()
        sl = req.slices[h[1][1]]
        assert sl.rank == r
        assert nr.req_id == h[0]
        assert nr.num_computed_tokens == MNBT + sl.start
        assert outs[r].num_scheduled_tokens == {h[0]: sl.tokens}
        assert scheds[r].kv_cache_manager.block_pool.get_num_free_blocks() < free0[r]
    # the owner advanced by the whole chunk
    assert big.num_computed_tokens == MNBT + req.tokens
    for s, o in zip(scheds, outs):
        _finish(s, o)
    # helper blocks are returned once the step's output arrived
    for r in range(1, W):
        assert scheds[r].kv_cache_manager.block_pool.get_num_free_blocks() == free0[r]
        assert not scheds[r].pfcp.inflight_helpers
        assert scheds[r].finished_req_ids
    # remaining 9000 - 5120 = 3880 > THR: pooled again, then finishes
    outs = _step(scheds, ar)
    assert outs[0].pfcp is not None
    for s, o in zip(scheds, outs):
        _finish(s, o)
    assert big.num_computed_tokens == 9000 or big.num_computed_tokens >= 9000 - THR


def test_local_work_first_and_one_exchange_per_step():
    scheds = _ranks()
    ar = _AllReduce(W)
    scheds[0].add_request(_req("big", 12000))
    scheds[1].add_request(_req("s1", 600))
    for s, o in zip(scheds, _step(scheds, ar)):
        _finish(s, o)
    scheds[1].add_request(_req("s2", 700))
    outs = _step(scheds, ar)
    assert ar.calls == [2] * W
    plan = outs[0].pfcp.plan
    (req,) = plan.reqs
    # rank 1 schedules its own small prompt first; CP only fills its spare budget
    assert outs[1].num_scheduled_tokens.get("s2") == 700
    assert plan.cp_tokens[1] <= MNBT - 700
    for r in range(W):
        assert outs[r].total_num_scheduled_tokens <= MNBT


def test_threshold_off_means_no_pool():
    scheds = _ranks()
    for s in scheds:
        s.pfcp.threshold = 1 << 30
    ar = _AllReduce(W)
    scheds[0].add_request(_req("big", 9000))
    for _ in range(2):
        outs = _step(scheds, ar)
        assert all(o.pfcp is None for o in outs)
        for s, o in zip(scheds, outs):
            _finish(s, o)


# --- CP gate: CP only when it saves more than it costs ------------------


def _gate_plan(counts, left, *, gate, ctx=0, budget=4096, align=1, fallback=True):
    return PP.plan_step(
        rank=0,
        world=len(counts),
        budget=budget,
        counts=counts,
        rooms=[1 << 40] * len(counts),
        pooled=[(1, 0, 0, ctx, left)],
        cp_min=512,
        cp_k=16,
        total_align=align,
        gate=gate,
        fallback=fallback,
    )


G = dict(base=1270, fixed=3900)  # DEP16 + CP16 calibration (prototype exchange)


def test_gate_engages_on_uneven_step():
    counts = [0, 1024, 1024, 1024]
    gate = PP.CpGate(**G)
    p = _gate_plan(counts, 16384, gate=gate)
    assert p.active
    (r,) = p.reqs
    assert r.tokens == 4096 + 3 * 3072
    # CP: 16384 tokens in 1270 + 4096 + 3900; owner-only: 7168 in 1270 + 4096
    assert gate.step(counts, p) == (16384, 1270 + 4096 + 3900)


def test_gate_declines_mild_imbalance_and_runs_owner_only():
    counts = [0, 3584, 3584, 3584]
    assert _gate_plan(counts, 16384, gate=None).active  # 512-token slices
    p = _gate_plan(counts, 16384, gate=PP.CpGate(**G))
    assert not p.active
    (r,) = p.reqs
    assert r.slices == (PP.CpSlice(0, 0, 4096),)
    assert p.cp_tokens == [4096, 0, 0, 0]
    # a free exchange engages it: 16384 / 5366 > 14848 / 5366
    assert _gate_plan(counts, 16384, gate=PP.CpGate(base=1270)).active


def test_gate_context_term():
    counts = [0, 1024, 1024, 1024]
    g = PP.CpGate(ctx_ppm=24000, **G)
    assert _gate_plan(counts, 16384, gate=g, ctx=49152).active
    # 3900 + 400K x 0.024 = 13500: 16384 / 18866 < 7168 / 5366
    assert not _gate_plan(counts, 16384, gate=g, ctx=400_000).active


def test_gate_helper_surcharge_counts_on_helper_load():
    req = PP.CpReq(0, 0, 0, 3000, (PP.CpSlice(1, 0, 2000), PP.CpSlice(0, 2000, 1000)))
    plan = PP.CpStepPlan(0, 2, [req], [1000, 2000])
    assert PP.CpGate(helper_pct=50).step([0, 0], plan) == (3000, 3000)
    assert PP.CpGate().step([0, 0], plan) == (3000, 2000)


def test_gate_loaded_balanced_steps_never_engage():
    for c in (2048, 3072, 3500):
        assert not _gate_plan([c, c, c, c], 16384, gate=PP.CpGate(**G)).active
    # an underloaded balanced step has spare budget: CP uses it
    assert _gate_plan([1024] * 4, 16384, gate=PP.CpGate(**G)).active


def test_gate_dep16_uneven_bench_shape():
    # u64 bench step: owner 0 + 15 ranks x 2048, step cap 2944. With the
    # prototype exchange CP computes 47104 tokens in 8114 vs owner-only 33664 in
    # 4214: declined (measured: 80 ms CP vs 37 ms capped stock step). With the
    # xk symm exchange (~500 tokens) it engages.
    counts = [0] + [2048] * 15
    p = _gate_plan(counts, 16384, gate=PP.CpGate(**G), budget=2944)
    assert not p.active and p.cp_tokens[0] == 2944
    assert _gate_plan(counts, 16384, gate=PP.CpGate(base=1270, fixed=500),
                      budget=2944).active


def test_fallback_when_no_slice_plan_fits():
    # block alignment 16384 and 15.3K free: no aligned CP chunk (gap 5.2)
    counts = [0, 0, 0, 1096]
    p = _gate_plan(counts, 16384, gate=None, align=16384, fallback=False)
    assert not p.reqs
    p = _gate_plan(counts, 16384, gate=None, align=16384, fallback=True)
    (r,) = p.reqs
    assert r.slices == (PP.CpSlice(0, 0, 4096),)  # owner budget, stock clamps later
    # the owner has no budget at all: it waits
    assert not _gate_plan([4096, 0, 0, 0], 16384, gate=None, fallback=True).reqs


def test_gate_fuzz_never_exceeds_budget_and_plans_agree():
    import random

    rng = random.Random(5)
    for _ in range(3000):
        w = rng.choice([2, 4, 8, 16])
        budget = rng.choice([2048, 2944, 4096, 16384])
        counts = [rng.randint(0, budget) for _ in range(w)]
        pooled = sorted(
            (rng.randint(0, 9), rng.randrange(w), s, rng.choice([0, 16384, 20480]),
             rng.randint(1, 40000))
            for s in range(rng.randint(1, 3))
        )
        gate = PP.CpGate(base=rng.choice([0, 1270]),
                         fixed=rng.choice([0, 500, 3900]), ctx_ppm=24000)
        plans = [
            PP.plan_step(rank=r, world=w, budget=budget, counts=counts,
                         rooms=[1 << 40] * w, pooled=pooled, cp_min=512,
                         total_align=rng.choice([1]), gate=gate, fallback=True)
            for r in range(min(w, 2))
        ]
        assert plans[0].reqs == plans[-1].reqs
        p = plans[0]
        for r in range(w):
            assert counts[r] + p.cp_tokens[r] <= max(budget, counts[r])
        if p.active:
            own = PP.plan_step(rank=0, world=w, budget=budget, counts=counts,
                               rooms=[1 << 40] * w, pooled=pooled, cp_min=512,
                               gate=PP.CpGate(base=0, fixed=1 << 40), fallback=True)
            assert not own.active
            assert gate.engage(counts, p, own)


def test_scheduler_gate_off_step_runs_owner_only():
    # Same setup as test_pooled_prompt_is_spread_over_idle_ranks: CP computes
    # 4096 tokens at busiest 1024 (+ cost); owner-only 1024 at 1024 (base 0):
    # CP pays iff the cost is below 3072 token-equivalents.
    for fixed, engaged in ((4000, False), (2000, True)):
        scheds = _ranks()
        for s in scheds:
            s.pfcp.gate = PP.CpGate(fixed=fixed)
        ar = _AllReduce(W)
        big = _req("big", 9000)
        scheds[0].add_request(big)
        for s, o in zip(scheds, _step(scheds, ar)):
            _finish(s, o)
        outs = _step(scheds, ar)
        plan = outs[0].pfcp.plan
        assert plan.active == engaged
        if engaged:
            assert big.num_computed_tokens == MNBT + W * MNBT
        else:
            # owner-only stock chunk; no helper pseudo requests anywhere
            assert outs[0].num_scheduled_tokens == {"big": MNBT}
            assert not outs[0].pfcp.owner
            assert big.num_computed_tokens == 2 * MNBT
            for r in range(1, W):
                assert not outs[r].scheduled_new_reqs
                assert not outs[r].pfcp.helpers
        for s, o in zip(scheds, outs):
            _finish(s, o)


def test_ab_arm_a_pools_nothing_but_hosts_slices():
    # rank 0 in arm A: its long prompt runs stock (filling rank 0's budget);
    # rank 1's is still spread over the idle ranks 2 and 3
    scheds = _ranks()
    scheds[0].pfcp.enabled = False
    ar = _AllReduce(W)
    scheds[0].add_request(_req("big0", 9000))
    scheds[1].add_request(_req("big1", 9000))
    for s, o in zip(scheds, _step(scheds, ar)):
        _finish(s, o)
    outs = _step(scheds, ar)
    plan = outs[1].pfcp.plan
    assert [r.owner for r in plan.reqs] == [1]
    assert outs[0].num_scheduled_tokens.get("big0", 0) > 0
    assert {s.rank for s in plan.reqs[0].slices} == {1, 2, 3}
    for r in (2, 3):
        assert any(rid.startswith("pfcp-1-") for rid in outs[r].num_scheduled_tokens)
    for s, o in zip(scheds, outs):
        _finish(s, o)


# --- gate mode (in-server A/B arms) --------------------------------------------


def test_mode_rides_rank0_room():
    sec = PP.encode_section(12345, [(1, 2, 3)], 2, PP.MODE_NEVER)
    vec = sec + PP.encode_section(77, [], 2, PP.MODE_UNGATED)
    rooms, pooled = PP.decode(vec, 2, 2)
    assert rooms == [12345, 77]
    assert pooled == [(3, 0, 0, 1, 2)]
    assert PP.decode_mode(vec) == PP.MODE_NEVER
    assert PP.decode_mode(PP.encode_section(5, [], 2)) == PP.MODE_GATED


def _two_steps(scheds, ar, big="big"):
    scheds[0].add_request(_req(big, 9000))
    for s, o in zip(scheds, _step(scheds, ar)):
        _finish(s, o)
    return _step(scheds, ar)


def test_ab_arm_p_pools_but_never_runs_cp():
    # Arm P: the pooled prompt runs owner-only (stock chunk), no helper slices,
    # on a step the ungated planner would spread over the idle ranks.
    from vllm.v1.core.sched import pf_cp_plan as PPm

    scheds = _ranks()
    for s in scheds:
        s.pfcp.gate = PPm.CpGate()
        s.pfcp.mode = PPm.MODE_NEVER
    ar = _AllReduce(W)
    outs = _two_steps(scheds, ar)
    plan = outs[0].pfcp.plan
    assert not plan.active and [r.owner for r in plan.reqs] == [0]
    assert outs[0].num_scheduled_tokens == {"big": MNBT}
    for r in range(1, W):
        assert not outs[r].pfcp.helpers and not outs[r].scheduled_new_reqs
    for s, o in zip(scheds, outs):
        _finish(s, o)


def test_mode_is_rank0s_while_ranks_switch_a_step_apart():
    # rank 0 already in B (gated, zero cost -> engages), the others still in P:
    # every rank derives the same, collective plan (rank 0's mode)
    from vllm.v1.core.sched import pf_cp_plan as PPm

    for m0, active in ((PPm.MODE_GATED, True), (PPm.MODE_NEVER, False)):
        scheds = _ranks()
        for i, s in enumerate(scheds):
            s.pfcp.gate = PPm.CpGate()
            s.pfcp.mode = m0 if i == 0 else (
                PPm.MODE_NEVER if m0 == PPm.MODE_GATED else PPm.MODE_GATED
            )
        ar = _AllReduce(W)
        outs = _two_steps(scheds, ar)
        plans = [o.pfcp.plan for o in outs]
        assert all(p.reqs == plans[0].reqs for p in plans)
        assert all(p.active == active for p in plans)
        for s, o in zip(scheds, outs):
            _finish(s, o)


# --- helper slices vs the helper's prefix cache -----------


def _finish_sample(s, out):
    """update_from_output that samples one token for requests whose prompt is
    done (max_tokens=1 -> they finish and their blocks join the prefix cache)."""
    ids = list(out.num_scheduled_tokens)
    samp = []
    for rid in ids:
        r = s.requests.get(rid)
        done = r is not None and r.num_computed_tokens >= r.num_prompt_tokens
        samp.append([7] if done else [])
    s.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=ids,
            req_id_to_index={rid: i for i, rid in enumerate(ids)},
            sampled_token_ids=samp,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )


def _evict_run(mode, no_evict=False, absorb=0):
    """4 ranks, 1000 blocks x 16 tokens each. Rank 2 first serves 14 distinct
    1024-token prompts (cache 14336 tokens, ~100 uncached free blocks left),
    then helps rank 0's 12000-token prompt. Returns rank 2's prefix-hit tokens
    for those 14 prompts after each step, cached blocks evicted per step, and
    the helper tokens it hosted."""
    from vllm.v1.core.sched import pf_cp_plan as PPm

    scheds = _ranks(enable_prefix_caching=True, num_blocks=1000)
    for s in scheds:
        s.pfcp.gate = PPm.CpGate()
        s.pfcp.mode = mode
        s.scheduler_config.prefill_cp_helper_no_evict = no_evict
    ar = _AllReduce(W)
    warm = create_requests(
        num_requests=15, num_tokens=1024, max_tokens=1,
        req_ids=[f"w{i}" for i in range(15)],
    )[1:]
    for r in warm:
        scheds[2].add_request(r)
    for _ in range(40):
        outs = _step(scheds, ar)
        for s, o in zip(scheds, outs):
            _finish_sample(s, o)
        if not scheds[2].requests:
            break
    assert not scheds[2].requests
    probe = create_requests(
        num_requests=15, num_tokens=1024, max_tokens=1,
        req_ids=[f"p{i}" for i in range(15)],
    )[1:]
    mgr = scheds[2].kv_cache_manager
    bp = mgr.block_pool

    def hits():
        return sum(mgr.get_computed_blocks(r)[1] for r in probe)

    h0 = hits()
    big = _req("big", 12000)
    scheds[0].add_request(big)
    trace = []
    helper = 0
    for _ in range(30):
        c0 = len(bp.cached_block_hash_to_block)
        outs = _step(scheds, ar)
        helper += sum(outs[2].num_scheduled_tokens.get(h, 0)
                      for h in (outs[2].pfcp.helpers if outs[2].pfcp else {}))
        c1 = len(bp.cached_block_hash_to_block)
        for s, o in zip(scheds, outs):
            _finish_sample(s, o)
        trace.append((c0 - c1, hits()))
        if big.num_computed_tokens >= big.num_prompt_tokens:
            break
    if absorb:
        # new uncached work on rank 2 after the CP steps (e.g. its next prompts)
        nr = create_requests(num_requests=20, num_tokens=absorb, max_tokens=1,
                             req_ids=[f"n{i}" for i in range(20)])[19]
        scheds[2].add_request(nr)
        for _ in range(40):
            outs = _step(scheds, ar)
            for s, o in zip(scheds, outs):
                _finish_sample(s, o)
            if not scheds[2].requests:
                break
    return h0, trace, helper, hits()


def test_helper_slices_evict_lru_prefix_cache_and_no_evict_caps_it():
    from vllm.v1.core.sched import pf_cp_plan as PPm

    h0, tr_cp, help_cp, end_cp = _evict_run(PPm.MODE_GATED)
    h0p, tr_p, help_p, end_p = _evict_run(PPm.MODE_NEVER)
    h0n, tr_n, help_n, end_n = _evict_run(PPm.MODE_GATED, no_evict=True)
    print(
        "PFCP_EVICT cached-hit tokens before %d | CP: helper tokens %d, "
        "evicted blocks/step %s, hits/step %s | P: evicted %s, hits end %d | "
        "CP no-evict: helper tokens %d, evicted %s, hits end %d"
        % (h0, help_cp, [e for e, _ in tr_cp], [h for _, h in tr_cp],
           [e for e, _ in tr_p], end_p, help_n, [e for e, _ in tr_n], end_n)
    )
    assert h0 > 0 and h0 == h0p == h0n
    assert help_p == 0 and end_p == h0  # owner-only: nothing hosted, nothing lost
    assert help_cp > 0 and end_cp < h0  # helpers evicted part of the LRU cache
    assert all(e == 0 for e, _ in tr_n) and end_n == h0  # capped: no eviction
    # the eviction is a front-loaded LRU eviction: after rank 2 allocates the
    # same amount of new work, P and CP hold the same cache
    # (the evicted footprint is ctx + start + n per hosted slice, not n)
    foot = 16 * sum(e for e, _ in tr_cp)
    for ab in (4096, foot + 1024):
        _, _, _, abs_cp = _evict_run(PPm.MODE_GATED, absorb=ab)
        _, _, _, abs_p = _evict_run(PPm.MODE_NEVER, absorb=ab)
        print("PFCP_EVICT evicted footprint %d tokens; after %d new tokens on "
              "the helper: hits CP %d vs P %d" % (foot, ab, abs_cp, abs_p))
    assert abs(abs_cp - abs_p) <= 16 * 64  # converged within one prompt


def test_prefill_cp_mode_flag_reaches_scheduler_config():
    # --prefill-cp-mode pool (arm P as a served flag) parses into the
    # SchedulerConfig; "gated" stays the default; unknown values are rejected.
    from vllm.config import SchedulerConfig
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(
        ["--prefill-cp-threshold", "16384", "--prefill-cp-mode", "pool"]
    )
    ea = EngineArgs.from_cli_args(args)
    assert ea.prefill_cp_mode == "pool" and ea.prefill_cp_threshold == 16384
    assert SchedulerConfig.prefill_cp_mode == "gated"
    with pytest.raises(SystemExit):
        parser.parse_args(["--prefill-cp-mode", "sometimes"])


def test_prefill_cp_mode_maps_to_gate_mode_and_arm():
    # The configured mode initialises PfcpState.mode (MODE_NEVER for "pool") and the
    # A/B arm label, so a K31_PFCP_AB_FILE toggle starts from the served arm.
    assert PP.config_mode("pool") == (PP.MODE_NEVER, "P")
    assert PP.config_mode("gated") == (PP.MODE_GATED, "B")
    assert PP.config_mode("ungated") == (PP.MODE_UNGATED, "C")


# --- zero-offer livelock ----------------------------


@pytest.mark.parametrize("mode", ["pool", "gated", "ungated"])
def test_unoffered_pooled_prompt_still_progresses(mode):
    """A pooled prompt whose offer rounds to 0 (KV room below the distance to the
    next Mamba block boundary) is absent from the exchange; the running loop skips
    it as pooled. Before the fix it never got another token (served: 6 pooled
    22-35K prompts at 0 tokens on all 8 DEP8 ranks, KV 3 %). It must run a stock
    chunk in the owner's leftover budget instead."""
    from vllm.v1.core.sched import pf_cp_plan as PPm

    scheds = _ranks()
    for s in scheds:
        s.pfcp.total_align = 4096  # Mamba block alignment of non-final chunks
        s.pfcp.gate = PPm.CpGate()
        s.pfcp.mode = PPm.config_mode(mode)[0]
        s._pfcp_room = lambda: 100  # room < distance to the next boundary
    ar = _AllReduce(W)
    big = _req("big", 9000)
    scheds[0].add_request(big)
    seen = []
    for _ in range(12):
        outs = _step(scheds, ar)
        seen.append(big.num_computed_tokens)
        for s, o in zip(scheds, outs):
            _finish(s, o)
        if big.num_computed_tokens >= 9000:
            break
    assert scheds[0].pfcp._offers in ([0], []), seen
    assert big.num_computed_tokens == 9000, seen
    for r in range(W):
        assert ar.calls[r] == ar.calls[0]  # one exchange per step on every rank


def test_room_counts_pool_blocks_per_token_over_groups():
    """_pfcp_room converts free pool blocks with the pool blocks a token costs
    over every token-proportional group (slot-packed groups by block_size x
    slots_per_block); Mamba groups only add margin. The served hybrid layout
    (16384-token pool blocks, a slot-packed small-block group, Mamba groups)
    priced ~2.3K tokens on an empty cache with min(block_size) x free // groups."""
    import types

    from vllm.v1.core.block_pool import SlotBlockPool
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    class _Pool:
        def __init__(self, free, unc):
            self.free, self.unc = free, unc

        def get_num_free_blocks(self):
            return self.free

        def get_num_uncached_free_blocks(self):
            return self.unc

    parent = _Pool(143, 143)
    slot_pool = object.__new__(SlotBlockPool)
    slot_pool.slots_per_block = 128
    attn = types.SimpleNamespace(block_size=16384, block_pool=parent)
    packed = types.SimpleNamespace(block_size=128, block_pool=slot_pool)
    mambas = [object.__new__(MambaManager) for _ in range(5)]
    mgr = types.SimpleNamespace(
        block_pool=parent,
        watermark_blocks=1,
        coordinator=types.SimpleNamespace(single_type_managers=[attn, packed] + mambas),
    )
    st = types.SimpleNamespace(
        kv_cache_manager=mgr,
        cache_config=types.SimpleNamespace(block_size=16384),
        scheduler_config=types.SimpleNamespace(prefill_cp_helper_no_evict=True),
    )
    st._pfcp_tokens_per_block = types.MethodType(Scheduler._pfcp_tokens_per_block, st)
    tpb, margin = st._pfcp_tokens_per_block()
    assert tpb == 8192 and margin == 2 * 2 + 3 * 5
    room = Scheduler._pfcp_room(st)
    # (143 - 1 - 19) blocks x 8192 tokens x 0.9
    assert room == 123 * 8192 * 9 // 10
    assert room >= 16384  # a whole Mamba block fits on an empty cache
    assert Scheduler._pfcp_helper_room(st, room) == room
    parent.free = parent.unc = 20  # nearly full: margin leaves nothing
    assert Scheduler._pfcp_room(st) == 0


# --- preempted pooled prompt stays in the pool ---


@pytest.mark.parametrize("offered", [True, False])
def test_preempted_pooled_prompt_leaves_pool(offered):
    """The pool is built from the running list at the start of the step. When the
    running loop runs out of KV, the FCFS victim is the last running request,
    which is often a pooled prompt (the running loop skips it). Before the fix it
    stayed in the pool: the exchange offered it and the CP plan (offered) or the
    unoffered fallback (not offered) scheduled it although it was PREEMPTED and
    no longer running, and schedule() failed its invariant
    len(new) + len(resumed) + len(running scheduled) <= len(self.running)
    (seen serving: DEP8 prefill EngineCore AssertionError at KV 0.99)."""
    from vllm.v1.core.sched import pf_cp_plan as PPm
    from vllm.v1.request import RequestStatus

    scheds = _ranks()
    if not offered:
        for s in scheds:
            s.pfcp.total_align = 4096
            s.pfcp.gate = PPm.CpGate()
            s._pfcp_room = lambda: 100  # offer rounds to 0 -> unoffered path
    ar = _AllReduce(W)
    s0 = scheds[0]
    (small,) = create_requests(num_requests=1, num_tokens=600, max_tokens=50,
                               req_ids=["small"])  # fmt: skip
    big = _req("big", 9000)
    s0.add_request(small)
    s0.add_request(big)
    # step 1: small prefills whole, big is admitted behind it -> running [small, big]
    outs = _step(scheds, ar)
    assert [r.request_id for r in s0.running] == ["small", "big"]
    for r, (s, o) in enumerate(zip(scheds, outs)):
        ids = list(o.num_scheduled_tokens)
        s.update_from_output(
            o,
            ModelRunnerOutput(
                req_ids=ids,
                req_id_to_index={rid: i for i, rid in enumerate(ids)},
                sampled_token_ids=[[7] if rid == "small" else [] for rid in ids],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            ),
        )
    assert big.num_prompt_tokens - big.num_computed_tokens > THR  # pooled next step
    # step 2: small's decode slot does not fit once -> FCFS preempts running[-1]
    # (big, pooled at begin_step); the retry fits on big's freed blocks.
    real = s0.kv_cache_manager.allocate_slots
    armed = [True]

    def alloc(request, *a, **kw):
        if armed[0] and request.request_id == "small":
            armed[0] = False
            return None
        return real(request, *a, **kw)

    s0.kv_cache_manager.allocate_slots = alloc
    outs = _step(scheds, ar)
    assert not armed[0]
    assert big.status == RequestStatus.PREEMPTED
    assert [r.request_id for r in s0.running] == ["small"]
    assert "big" not in s0.pfcp.pool_ids and big not in s0.pfcp.pool
    assert "big" not in outs[0].num_scheduled_tokens
    assert outs[0].num_scheduled_tokens.get("small") == 1
    # every rank still made exactly one exchange
    assert ar.calls == [2] * W
