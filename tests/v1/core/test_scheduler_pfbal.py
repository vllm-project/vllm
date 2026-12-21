# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill balance: time-unit DP step cap (SchedulerConfig.prefill_time_cap).

A lockstep DEP prefill step costs its busiest rank, and at long contexts that
rank's time is attention (tokens x context), not tokens. With the time cap the
DP exchange also carries each rank's used cost and outstanding demand; the next
steps' cost budget T* is the cost of the token step cap at the group's
demand-weighted mean context, every rank trims its chunks to T*, and the PFCP
pool / CP plan gives pooled chunks only the cost each rank has left."""

import random
import threading

import pytest

from vllm.v1.core.sched import pf_cp_plan as PP
from vllm.v1.core.sched.pfcp import PfcpState
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request

from .utils import create_requests, create_scheduler

W = 4
MNBT = 1024
THR = 2048
C0 = 1000  # small c0 so that test contexts (a few K) matter


# --- planner ------------------------------------------------------------------


def test_cost_helpers_roundtrip():
    for ctx in (0, 100, 5000, 100000):
        for budget in (16.0, 500.0, 4096.0, 1e5):
            n = PP.cost_tokens(budget, ctx, C0)
            assert PP.chunk_cost(n, ctx, C0) <= budget + 1e-6
            assert PP.chunk_cost(n + 1, ctx, C0) > budget - 1e-6
    assert PP.cost_tokens(0.0, 0, C0) == 0
    assert PP.cost_tokens(-5.0, 0, C0) == 0


def test_plan_without_free_cost_is_unchanged_fuzz():
    rng = random.Random(7)
    for _ in range(500):
        world = rng.choice([2, 4, 8])
        budget = rng.choice([1024, 2048, 4096])
        counts = [rng.randint(0, budget) for _ in range(world)]
        pooled = sorted(
            (rng.randint(0, 9), rng.randrange(world), s, rng.randint(0, 50000),
             rng.randint(16, 20000))
            for s in range(rng.randint(1, 3))
        )
        rooms = [rng.randint(0, 200000) for _ in range(world)]
        kw = dict(rank=0, world=world, budget=budget, counts=counts, rooms=rooms,
                  pooled=pooled, cp_min=128, cp_k=world, total_align=1,
                  gate=PP.CpGate(), fallback=True)
        a = PP.plan_step(**kw)
        b = PP.plan_step(**kw, free_cost=None, cost_c0=C0)
        c = PP.plan_step(**kw, free_cost=[1e18] * world, cost_c0=C0)
        assert a.reqs == b.reqs == c.reqs


def test_plan_free_cost_bounds_every_rank_fuzz():
    rng = random.Random(11)
    for _ in range(500):
        world = rng.choice([2, 4, 8])
        budget = 4096
        counts = [rng.randint(0, budget) for _ in range(world)]
        tstar = rng.choice([2000.0, 5000.0, 20000.0])
        used = [rng.uniform(0, tstar) for _ in range(world)]
        free_cost = [tstar - u for u in used]
        pooled = sorted(
            (i, rng.randrange(world), i, rng.randint(0, 40000), rng.randint(16, 20000))
            for i in range(rng.randint(1, 3))
        )
        for gate in (PP.CpGate(), PP.CpGate(never=True)):
            plan = PP.plan_step(
                rank=0, world=world, budget=budget, counts=counts,
                rooms=[10**7] * world, pooled=pooled, cp_min=128, cp_k=world,
                gate=gate, fallback=True, free_cost=free_cost, cost_c0=C0,
            )
            spent = [0.0] * world
            for r in plan.reqs:
                for s in r.slices:
                    spent[s.rank] += PP.chunk_cost(s.tokens, r.ctx + s.start, C0)
            for k in range(world):
                assert counts[k] + plan.cp_tokens[k] <= budget
                # slices are sized at the request's ctx; later slices sit at
                # ctx + start, so allow the start offset's extra cost
                assert spent[k] <= max(free_cost[k], 0) + 1e-6, (k, spent, free_cost)


def test_owner_only_long_context_chunk_takes_fewer_tokens():
    # pool ordering (owner-only): a pooled prompt at a long context gets only the
    # tokens that fit its owner's remaining cost, not the token budget
    budget = 4096
    counts = [0, 2000, 2000, 2000]
    pooled = [(0, 0, 0, 30000, 50000)]
    kw = dict(rank=0, world=4, budget=budget, counts=counts, rooms=[10**7] * 4,
              pooled=pooled, cp_min=128, cp_k=4, gate=PP.CpGate(never=True),
              fallback=True)
    tok = PP.plan_step(**kw)
    tstar = PP.chunk_cost(budget, 0, C0)
    tim = PP.plan_step(**kw, free_cost=[tstar] * 4, cost_c0=C0)
    (a,), (b,) = tok.reqs, tim.reqs
    assert a.tokens == budget
    assert b.tokens == PP.cost_tokens(tstar, 30000, C0) // PP.CHUNK * PP.CHUNK
    assert b.tokens < a.tokens


# --- scheduler + DP exchange (fake DP group mirroring EngineCore) ---------------


def _tstar(cap, n_sum, nctx_sum):
    budget = cap or MNBT
    ref = nctx_sum / n_sum if n_sum else 0.0
    t = budget * (1.0 + (ref + 0.5 * budget) / C0)
    floor = min(2048, budget)
    return max(t, floor * (1.0 + 0.5 * floor / C0))


class _AllReduce:
    """Fake DP group: sums every rank's contribution like
    EngineCore._exchange_dp_prefill_tokens (token counts, demand, PFCP section,
    time-cap stats with rank 0's arm), then sets the token step cap and the time
    cap of the next steps on each rank."""

    def __init__(self, world: int):
        self.world = world
        self.barrier = threading.Barrier(world)
        self.lock = threading.Lock()
        self.buf: dict[int, tuple] = {}
        self.calls = [0] * world
        self.tstars: list[float] = []

    def make(self, rank: int, sched):
        def exchange(num_tokens, demand=0, cp_section=None, bal=None):
            self.calls[rank] += 1
            sec = cp_section if cp_section is not None else sched.pfcp_idle_section()
            if bal is None and sched.time_cap:
                bal = sched.time_cap_stats({})
            with self.lock:
                self.buf[rank] = (num_tokens, min(demand, MNBT), list(sec), bal)
            self.barrier.wait()
            counts = [self.buf[r][0] for r in range(self.world)]
            dem = sum(self.buf[r][1] for r in range(self.world))
            cp_vec = [x for r in range(self.world) for x in self.buf[r][2]]
            mean = -(-dem // self.world)
            cap = -(-mean // 128) * 128
            cap = None if cap >= MNBT else max(cap, min(2048, MNBT))
            sched.set_dp_step_token_cap(cap)
            if sched.time_cap:
                b = [self.buf[r][3] for r in range(self.world)]
                sched.set_dp_time_cap(
                    bool(b[0][3]), cap, sum(x[1] for x in b), sum(x[2] for x in b),
                    [float(x[0]) for x in b],
                )
                if rank == 0:
                    self.tstars.append(sched._time_cap_next[1])
            self.barrier.wait()
            if cp_section is None:
                return max(counts)
            return max(counts), counts, cp_vec

        return exchange


def _ranks(time_cap=True, **kw):
    out = []
    for r in range(W):
        s = create_scheduler(
            model="facebook/opt-125m",
            block_size=16,
            max_num_batched_tokens=MNBT,
            max_model_len=65536,
            long_prefill_token_threshold=MNBT,
            **kw,
        )
        s.pfcp = PfcpState(threshold=THR, min_slice=128, max_slices=W, slots=2,
                           dp_rank=r, dp_size=W, gate=PP.CpGate(never=True))
        s.pfcp.mode = PP.MODE_NEVER
        # the flag as SchedulerConfig.prefill_time_cap + prefill_context_cost_c0
        s.ctx_cost_c0 = C0 if time_cap else 0
        s.time_cap = time_cap
        s._time_cap_c0 = C0
        s._time_cap_on = time_cap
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


def _cost_of(s, out):
    tot = 0.0
    for rid, n in out.num_scheduled_tokens.items():
        req = s.requests[rid]
        ctx = req.num_computed_tokens - n  # already advanced by schedule()
        tot += PP.chunk_cost(n, ctx, C0)
    return tot


def _load(scheds):
    # rank 0: one long prompt (its context grows by ~1K per step);
    # ranks 1-3: a stream of short fresh prompts
    scheds[0].add_request(_req("long", 2040))
    for r in range(1, W):
        for i in range(3):
            scheds[r].add_request(_req(f"s{r}-{i}", 400))


def test_time_cap_trims_long_context_rank_and_stays_lockstep():
    scheds = _ranks()
    ar = _AllReduce(W)
    _load(scheds)
    trimmed = False
    for k in range(6):
        outs = _step(scheds, ar)
        assert ar.calls == [k + 1] * W
        t_step = scheds[0]._step_cost_cap
        assert all(s._step_cost_cap == t_step for s in scheds)
        assert all(s._time_cap_step == (k > 0) for s in scheds)
        for s, o in zip(scheds, outs):
            assert o.total_num_scheduled_tokens <= MNBT
            if t_step is not None and len(o.num_scheduled_tokens) > 1:
                # every chunk after the step's first fits the cost budget
                assert _cost_of(s, o) <= t_step + 1e-6
        n0 = outs[0].num_scheduled_tokens.get("long", 0)
        if k > 0 and 0 < n0 < min(MNBT, 2040 - (scheds[0].requests["long"].num_computed_tokens - n0)):
            trimmed = True
        for s, o in zip(scheds, outs):
            _finish(s, o)
    assert trimmed


def test_arm_off_is_the_token_cap():
    # time_cap configured but this rank set (rank 0 = the step's arm) is off:
    # the same chunks as a scheduler without the flag
    a = _ranks(time_cap=True)
    for s in a:
        s._time_cap_on = False
    b = _ranks(time_cap=False)
    ara, arb = _AllReduce(W), _AllReduce(W)
    _load(a)
    _load(b)
    for _ in range(5):
        oa, ob = _step(a, ara), _step(b, arb)
        for x, y in zip(oa, ob):
            assert x.num_scheduled_tokens == y.num_scheduled_tokens
        for s, o in zip(a, oa):
            _finish(s, o)
        for s, o in zip(b, ob):
            _finish(s, o)


def test_rank0_arm_rules_while_ranks_switch():
    # rank 0 on, others off (a toggle picked up a step apart): every rank uses
    # rank 0's arm and the same T*
    scheds = _ranks()
    for s in scheds[1:]:
        s._time_cap_on = False
    ar = _AllReduce(W)
    _load(scheds)
    for k in range(3):
        outs = _step(scheds, ar)
        assert len({(s._time_cap_step, s._step_cost_cap) for s in scheds}) == 1
        if k:
            assert scheds[1]._time_cap_step
        for s, o in zip(scheds, outs):
            _finish(s, o)


def test_time_cap_stats_demand_walk():
    (s,) = _ranks()[:1]
    s.add_request(_req("a", 500))
    s.add_request(_req("b", 900))
    used, n, nctx, arm = s.time_cap_stats({})
    # waiting requests without a known prefix (num_computed 0) are not demand
    assert (used, n, nctx, arm) == (0, 0, 0, 1)


def test_tstar_formula_matches_engine_core():
    s = _ranks()[0]
    s.set_dp_time_cap(True, 512, 1000, 1000 * 3000, [0.0] * W)
    assert s._time_cap_next == (True, pytest.approx(_tstar(512, 1000, 3000000)))
    s.set_dp_time_cap(False, None, 0, 0, [0.0] * W)
    assert s._time_cap_next == (False, pytest.approx(_tstar(None, 0, 0)))


def test_prefill_time_cap_flag():
    from vllm.config import SchedulerConfig
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    p = FlexibleArgumentParser()
    EngineArgs.add_cli_args(p)
    ns = p.parse_args(["--prefill-time-cap", "--prefill-context-cost-c0", "400000"])
    ea = EngineArgs.from_cli_args(ns)
    assert ea.prefill_time_cap and ea.prefill_context_cost_c0 == 400000
    assert SchedulerConfig.prefill_time_cap is False
    with pytest.raises(Exception):
        SchedulerConfig(prefill_time_cap=True, max_model_len=4096, is_encoder_decoder=False)


def test_ab_arms_without_pfcp(tmp_path):
    # pool off (no PFCP): the K31_PFCP_AB_FILE arms still switch the time cap
    s = _ranks()[0]
    s.pfcp = None
    f = tmp_path / "arm"
    s._pfcp_ab_file = str(f)
    for arm, on in (("P", False), ("T", True), ("A", False), ("T", True)):
        f.write_text(arm)
        s._pfcp_ab_next = 0.0
        s._pfcp_ab_mtime = -1.0
        s._pfcp_ab_poll()
        assert s._time_cap_on is on and s._pfcp_ab_arm == arm
        assert s.time_cap_stats({})[3] == int(on)


def test_ab_arm_c0_suffix(tmp_path):
    # DEP16 A/B: "T<c0>" switches the time cap's c0 at run time; P keeps the last c0
    s = _ranks()[0]
    s.pfcp = None
    f = tmp_path / "arm"
    s._pfcp_ab_file = str(f)
    c00 = s._time_cap_c0
    for text, arm, on, c0 in (("T400000", "T", True, 400000), ("T150000", "T", True, 150000),
                              ("P", "P", False, 150000), ("T400000", "T", True, 400000),
                              ("T", "T", True, 400000), ("Tx", "T", True, 400000)):
        f.write_text(text)
        s._pfcp_ab_next = 0.0
        s._pfcp_ab_mtime = -1.0
        s._pfcp_ab_poll()
        assert s._time_cap_on is on and s._pfcp_ab_arm == arm, text
        assert s._time_cap_c0 == c0 and s.ctx_cost_c0 == c0, text
    s.set_dp_time_cap(True, None, 1000, 1000 * 100000, [0.0])
    t400 = s._time_cap_next[1]
    f.write_text("T150000"); s._pfcp_ab_next = 0.0; s._pfcp_ab_mtime = -1.0; s._pfcp_ab_poll()
    s.set_dp_time_cap(True, None, 1000, 1000 * 100000, [0.0])
    assert s._time_cap_next[1] > t400  # smaller c0 = context costs more cost units
    assert c00 > 0
