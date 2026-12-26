# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K31_R2D_KFREE scheduler accounting: MambaManager
release, the no-allocation / no-cache short-circuits, free / preemption reset,
the scheduler's report gating and deferred-free fence, and the worker's report
de-duplication (CPU only; the GPU paths are covered by the 1-node rig).

fixtures adapted to this tree's API. Their "align" Mamba cache
mode is this tree's prefix-caching Mamba group (MambaManager.Params(
enable_prefix_caching=True, num_speculative_blocks=n)); the manager takes a
KVCacheGroup. The SA-only per-request maps are covered by the extra cases at the
end of the MambaManager section."""

from collections import deque
from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test

BS = 4


def _manager(num_speculative_blocks=0, num_blocks=32, caching=False, retention_interval=None):
    # Their "align" mode == this tree's prefix-caching Mamba group (the mode
    # Scheduler._k31_kfree_init requires); `caching` toggles the block pool's
    # prefix cache on top of it.
    layer = MambaManager.layer_config(
        MambaSpec(block_size=BS, shapes=((1, 1),), dtypes=(torch.float32,)),
        enable_prefix_caching=True,
        num_speculative_blocks=num_speculative_blocks,
    )
    pool = BlockPool(num_gpu_blocks=num_blocks, enable_caching=caching, hash_block_size=BS)
    mgr = MambaManager(
        new_kv_cache_group(["layer"], layer),
        block_pool=pool,
        enable_caching=caching,
        kv_cache_group_id=0,
        scheduler_block_size=BS,
        retention_interval=retention_interval,
    )
    assert mgr.prefix_caching and mgr.num_speculative_blocks == num_speculative_blocks
    return mgr, pool


def _grow(mgr, rid, tokens):
    n = mgr.get_num_blocks_to_allocate(
        request_id=rid,
        num_tokens=tokens,
        new_computed_blocks=[],
        total_computed_tokens=max(tokens - 6, 0),
        num_local_computed_tokens=0,
        num_tokens_main_model=tokens,
    )
    new = mgr.allocate_new_blocks(rid, tokens, tokens)
    mgr.remove_skipped_blocks(rid, max(tokens - 6, 0))
    return n, new


@pytest.mark.parametrize("num_speculative_blocks", [0, 1])
def test_release_frees_blocks_and_stops_allocation(num_speculative_blocks):
    mgr, pool = _manager(num_speculative_blocks)
    free0 = pool.get_num_free_blocks()
    for tokens in (10, 16, 22):  # crosses block boundaries: the running state moves
        _grow(mgr, "r", tokens)
    live = [b for b in mgr.req_to_blocks["r"] if not b.is_null]
    assert live, mgr.req_to_blocks["r"]
    held = free0 - pool.get_num_free_blocks()
    assert held == len(live)

    freed = mgr.k31_kfree_release("r")
    assert [b.block_id for b in freed] == [b.block_id for b in live]  # allocation order
    assert all(b.is_null for b in mgr.req_to_blocks["r"])
    pool.free_blocks(reversed(freed))
    assert pool.get_num_free_blocks() == free0
    assert mgr.k31_kfree_is_released("r")
    assert mgr.k31_kfree_release("r") == []  # idempotent

    # No new blocks for it at any later length (state, checkpoint or spec blocks).
    n_before = len(mgr.req_to_blocks["r"])
    for tokens in (23, 28, 40, 64):
        n, new = _grow(mgr, "r", tokens)
        assert n == 0 and new == []
        assert pool.get_num_free_blocks() == free0
    # The table stays positional (null-padded) like fix B's ring release.
    assert len(mgr.req_to_blocks["r"]) == -(-64 // BS) + num_speculative_blocks
    assert len(mgr.req_to_blocks["r"]) >= n_before
    assert all(b.is_null for b in mgr.req_to_blocks["r"])
    # cache_blocks is a no-op (decode-time states live in the regions).
    mgr.cache_blocks(SimpleNamespace(request_id="r"), 64, replay_boundaries=())
    assert pool.get_num_free_blocks() == free0

    # Finish / preemption: no double free, then a fresh incarnation allocates again.
    pool.free_blocks(reversed(mgr.pop_blocks_for_free("r")))
    assert pool.get_num_free_blocks() == free0
    assert not mgr.k31_kfree_is_released("r")
    n, new = _grow(mgr, "r", 10)
    assert n > 0 and len(new) > 0
    assert pool.get_num_free_blocks() < free0


def test_release_shared_block_keeps_other_holder():
    mgr, pool = _manager()
    _grow(mgr, "a", 10)
    blk = next(b for b in mgr.req_to_blocks["a"] if not b.is_null)
    blk.ref_cnt += 1  # e.g. a prefix-cache sharer / a pending CoW source
    free0 = pool.get_num_free_blocks()
    freed = mgr.k31_kfree_release("a")
    pool.free_blocks(reversed(freed))
    assert blk.ref_cnt == 1
    assert pool.get_num_free_blocks() == free0  # still held by the other holder


def test_release_other_requests_untouched():
    mgr, pool = _manager(1)
    for rid in ("a", "b"):
        _grow(mgr, rid, 10)
    b_blocks = list(mgr.req_to_blocks["b"])
    pool.free_blocks(reversed(mgr.k31_kfree_release("a")))
    assert mgr.req_to_blocks["b"] == b_blocks
    _, new = _grow(mgr, "b", 16)  # b still allocates normally
    assert not mgr.k31_kfree_is_released("b")


def test_unknown_request_release_is_empty():
    mgr, _ = _manager()
    assert mgr.k31_kfree_release("nope") == []
    assert not mgr.k31_kfree_is_released("nope")


# ---------------------------------------- SA-only MambaManager state
@pytest.mark.parametrize("num_speculative_blocks", [0, 1])
def test_release_clears_sa_per_request_maps(num_speculative_blocks):
    """This tree's prefix-caching MambaManager keeps per-request maps theirs does
    not have; a released request must leave none behind (they index blocks the
    release nulled), and other requests' entries stay."""
    mgr, pool = _manager(num_speculative_blocks)
    for rid in ("r", "o"):
        _grow(mgr, rid, 10)
        _grow(mgr, rid, 16)
    for rid in ("r", "o"):
        mgr._decode_resume_blocks[rid] = 2
        mgr._mid_block_states[rid] = {1}
        mgr._pending_boundary_state_offloads.append((rid, 0, pool.null_block, 8))
    assert "r" in mgr.last_state_block_idx
    pool.free_blocks(reversed(mgr.k31_kfree_release("r")))
    for name in ("_decode_resume_blocks", "_mid_block_states",
                 "last_state_block_idx", "_num_retired_blocks", "_producer_partial_tail_reqs"):
        assert "r" not in getattr(mgr, name), name
        if name not in ("_num_retired_blocks", "_producer_partial_tail_reqs"):
            assert "o" in getattr(mgr, name), name
    assert [e[0] for e in mgr._pending_boundary_state_offloads] == ["o"]
    assert "r" not in mgr._partial_hit_reqs
    # Later steps record nothing new for it (no detached prefill checkpoint).
    _grow(mgr, "r", 22)
    assert "r" not in mgr._pending_prefill_checkpoints


def test_cache_blocks_on_free_is_noop_after_release():
    """With decode-resume retention on, cache_blocks_on_free would cache the held
    boundary state and deprioritize superseded ones; a released request has no
    pool block holding its state, so nothing may change (the request stand-in
    has no token counts: any access raises)."""
    mgr, pool = _manager(1, caching=True, retention_interval=0)
    assert mgr.keep_decode_resume_state
    _grow(mgr, "r", 10)
    _grow(mgr, "r", 16)
    pool.free_blocks(reversed(mgr.k31_kfree_release("r")))
    free0 = pool.get_num_free_blocks()
    stub = SimpleNamespace(
        request_id="r",
        status=RequestStatus.FINISHED_STOPPED,
        shared_prefix_boundary=0,
        block_hashes=[],
    )
    mgr.cache_blocks_on_free(stub)
    mgr.cache_blocks(stub, 16, replay_boundaries=())
    assert pool.get_num_free_blocks() == free0
    assert mgr.k31_kfree_is_released("r")


def test_pop_blocks_for_free_discards_released_flag():
    mgr, pool = _manager(1)
    _grow(mgr, "r", 10)
    free0 = pool.get_num_free_blocks()
    freed = mgr.k31_kfree_release("r")
    assert freed and mgr.k31_kfree_is_released("r")
    pool.free_blocks(reversed(freed))
    popped = mgr.pop_blocks_for_free("r")  # the scheduler's free path
    # Every block was already handed back (no double free).
    assert all(b.is_null for b in popped)
    assert not mgr.k31_kfree_is_released("r")
    assert "r" not in mgr.req_to_blocks
    assert pool.get_num_free_blocks() == free0 + len(freed)
    n, new = _grow(mgr, "r", 10)  # a new incarnation allocates normally
    assert n > 0 and new


# ------------------------------------------------------------ scheduler gating
class _KVM:
    def __init__(self, per_req):
        self.per_req = per_req
        self.released = []
        self.block_pool = SimpleNamespace(
            freed=[], free_blocks=lambda bl: self.block_pool.freed.extend(bl),
            get_num_free_blocks=lambda: 0,
        )

    def k31_kfree_release(self, rid):
        self.released.append(rid)
        return list(self.per_req.get(rid, []))


def _sched(requests, defer, sched_seq=0, processed_seq=0):
    s = SimpleNamespace(
        requests=requests,
        kv_cache_manager=_KVM({rid: [f"{rid}0", f"{rid}1"] for rid in requests}),
        defer_block_free=defer,
        deferred_frees=deque(),
        sched_step_seq=sched_seq,
        processed_step_seq=processed_seq,
        _k31_kfree_np={},
        _k31_kfree_stats={"released": 0, "blocks": 0, "stale": 0, "t": 1e18},
    )
    return s


def _req(np_=0, status=RequestStatus.RUNNING):
    return SimpleNamespace(num_preemptions=np_, status=status)


def _apply(s, so, ids):
    Scheduler._k31_kfree_apply(s, so, SimpleNamespace(k31_kfree_req_ids=ids))


def test_sched_apply_gates_on_incarnation_and_status():
    reqs = {
        "ok": _req(0),
        "preempted": _req(1),  # preempted (and maybe re-admitted) since scheduling
        "finished": _req(0, RequestStatus.FINISHED_LENGTH_CAPPED),
    }
    s = _sched(reqs, defer=False)
    so = object()
    s._k31_kfree_np[id(so)] = {"ok": 0, "preempted": 0, "finished": 0}
    _apply(s, so, ["ok", "preempted", "finished", "gone"])
    assert s.kv_cache_manager.released == ["ok"]
    assert s.kv_cache_manager.block_pool.freed == ["ok1", "ok0"]  # reversed
    assert s._k31_kfree_stats["released"] == 1 and s._k31_kfree_stats["stale"] == 3
    assert id(so) not in s._k31_kfree_np


def test_sched_apply_fences_on_inflight_step():
    s = _sched({"r": _req(0)}, defer=True, sched_seq=7, processed_seq=6)
    so = object()
    s._k31_kfree_np[id(so)] = {"r": 0}
    _apply(s, so, ["r"])
    assert s.kv_cache_manager.block_pool.freed == []
    assert list(s.deferred_frees) == [(7, ["r1", "r0"])]  # freed in this order


def test_sched_apply_no_report_pops_snapshot():
    s = _sched({"r": _req(0)}, defer=False)
    so = object()
    s._k31_kfree_np[id(so)] = {"r": 0}
    _apply(s, so, None)
    assert s.kv_cache_manager.released == [] and not s._k31_kfree_np


def test_sched_apply_without_snapshot_ignores_report():
    s = _sched({"r": _req(0)}, defer=False)
    _apply(s, object(), ["r"])
    assert s.kv_cache_manager.released == []


# ------------------------------------------------------------ worker reports
def _r2d():
    """r2d.py alone (its package imports the GPU kernels; the report path is host-only)."""
    import importlib.util
    import pathlib

    import vllm

    path = pathlib.Path(vllm.__file__).parent / (
        "models/kimi_k3/nvidia/specialized_decode/runtime/r2d.py"
    )
    spec = importlib.util.spec_from_file_location("_k31_r2d_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_worker_report_once_per_incarnation(monkeypatch):
    r2d = _r2d()

    node = SimpleNamespace(r=4, kf_rep={}, pulls=0)
    monkeypatch.setattr(r2d, "_NODE", [node])
    monkeypatch.setitem(r2d._KF, "log_t", 1e18)
    monkeypatch.setitem(r2d._KF, "bad", [0, 0, 0])
    flags = torch.tensor([1, 0, 1, 0, 0, 0, 0], dtype=torch.int32)
    slots = {0: ("a", 1), 2: ("b", 2), 3: ("c", 3)}
    assert r2d.kfree_report(flags, slots) == ["a", "b"]
    assert r2d.kfree_report(flags, slots) is None  # already reported
    # Slot 0 re-used by a new incarnation of "a" (preempted + resumed): report again.
    slots2 = {0: ("a", 4), 2: ("b", 2), 3: ("c", 3)}
    assert r2d.kfree_report(flags, slots2) == ["a"]
    # A flag with no slot entry (request left before the read) is not reported.
    flags3 = torch.tensor([0, 1, 0, 0, 0, 0, 0], dtype=torch.int32)
    assert r2d.kfree_report(flags3, slots2) is None


def test_worker_report_guard_hit_raises_when_strict(monkeypatch):
    r2d = _r2d()

    node = SimpleNamespace(r=2, kf_rep={}, pulls=0)
    monkeypatch.setattr(r2d, "_NODE", [node])
    monkeypatch.setitem(r2d._KF, "log_t", 1e18)
    monkeypatch.setitem(r2d._KF, "bad", [0, 0, 0])
    monkeypatch.setattr(r2d, "KFREE_STRICT", True)
    flags = torch.tensor([0, 0, 0, 1, 0], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="GUARD HIT"):
        r2d.kfree_report(flags, {})


# ------------------------------------------- KFREE x K31_R2D_PULLALL (KFREE2 option (i)): hook sequencing
class _Rec:
    """Stands in for a Triton kernel: `k[grid](*args)` records (name, args)."""

    def __init__(self, log, name):
        self.log, self.name = log, name

    def __getitem__(self, grid):
        return lambda *a, **k: self.log.append((self.name, a))


def _pullall_world(monkeypatch, r2d, *, pullall=True, on=True, sites=3, n=2):
    import vllm.forward_context as fc

    log = []
    for name in ("_kf_pull_layer_kernel", "_kf_pulled_kernel", "_kf_mark_kernel", "_kf_push_layer_kernel",
                 "_kf_hold_kernel", "_kf_release_kernel", "_pull_layer_kernel", "_pulled_kernel"):
        monkeypatch.setattr(r2d, name, _Rec(log, name), raising=False)
    monkeypatch.setattr(r2d, "triton", SimpleNamespace(next_power_of_2=lambda x: 1 << max(0, int(x) - 1).bit_length(),
                                                       cdiv=lambda a, b: -(-a // b)), raising=False)
    monkeypatch.setattr(r2d, "KFREE", True)
    monkeypatch.setattr(r2d, "PULLALL", pullall)
    monkeypatch.setattr(r2d, "FLUSH_PROBE", False)
    monkeypatch.setitem(r2d._KF, "on", on)
    monkeypatch.setitem(r2d._KF, "pulled", None)
    i32 = torch.int32
    R = 4
    nx = object.__new__(r2d._Node)
    z = lambda k=R: torch.zeros(k, dtype=i32)
    nx.__dict__.update(
        node=SimpleNamespace(member=0), r=R, p=1, h=96, q=6, nl=sites, cshape=(0, 8), all_rows=torch.arange(R, dtype=i32),
        fresh=z(), resident=z(), home=z(R * sites), kfree=z(), scr=z(), inv=z(16), sched=z(), bad=z(3),
        page=None, page_sb=None, convp=None, conv_sb=None, corr=None, kgp=None,
        rg={"state": None, "conv": None, "corr": None, "kg": None}, fence=z(1), prefixes=[f"l{s}" for s in range(sites)],
        pullall_fallbacks=0, pullall_step=False, pulls=0, page_host=[0] * sites, conv_host=[0] * sites, kf_views={},
        kf_hold={}, kf_holds=0, kf_folds=0, kf_stale=0,
        nf=R, scr_ids=[], unserved=set(), captured_stock=False, kf_plan=None, kf_zero=z(), device=torch.device("cpu"),
        kf_wst={"steps": 0, "waves": 0, "max_waves": 0, "max_rows": 0, "wave_folds": 0, "plan_bad": 0})
    folds = []
    nx._kf_view = lambda site, ctx: SimpleNamespace(
        flush=lambda si, rr, p: (folds.append((site, p)), log.append(("fold", (site,)))))
    pending = z()
    blk = torch.tensor([[3], [5]], dtype=i32)[:n]
    mds = []
    for s in range(sites):
        d = SimpleNamespace(record_rows=torch.tensor([0, 1, -1, -1], dtype=i32), pending=pending,
                            state_indices=blk[:, 0], context=object())
        mds.append(SimpleNamespace(recoverssm_deferred=d, spec_state_indices_tensor=blk, num_spec_decodes=n,
                                   non_spec_state_indices_tensor=None))
    amd = {f"l{s}": mds[s] for s in range(sites)}
    monkeypatch.setattr(fc, "get_forward_context", lambda: SimpleNamespace(attn_metadata=amd))
    monkeypatch.setattr(fc, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(r2d, "_NODE", [nx])
    return nx, mds, log, folds


def _run_step(r2d, mds):
    for s, md in enumerate(mds):
        r2d.stock_layer(s, md)
        r2d.stock_layer_done(s, md)


def _names(log):
    short = {"_kf_pull_layer_kernel": "gather", "_kf_pulled_kernel": "pulled", "_kf_mark_kernel": "mark",
             "_kf_push_layer_kernel": "push", "_kf_hold_kernel": "hold", "_kf_release_kernel": "release",
             "fold": "fold"}
    return [short.get(name, name) + (str(a[0]) if name == "fold" else "") for name, a in log]


def test_pullall_kfree_option_i_sequence(monkeypatch):
    """PULLALL + KFREE active: site 0 = all-layer gather with kfree rows skipped (sched zeroed, no marks), the last
    layer's pulled flags, ONE hold (one pending tensor shared by every site), then per layer: mark + gather of the kfree
    rows + this layer's fold (with the held counts), push after its forward; release after the last layer."""
    r2d = _r2d()
    nx, mds, log, folds = _pullall_world(monkeypatch, r2d)
    _run_step(r2d, mds)
    assert _names(log) == (["gather"] * 3 + ["pulled", "hold"]
                           + ["mark", "gather", "fold0", "push", "mark", "gather", "fold1", "push",
                              "mark", "gather", "fold2", "push", "release"])
    assert nx.pullall_step and nx.kf_hold == {} and nx.kf_holds == 1 and nx.kf_folds == 3
    assert r2d._KF["pulled"] is None
    held = [a for name, a in log if name == "_kf_hold_kernel"][0]
    assert held[5] is mds[0].recoverssm_deferred.pending  # pending tensor
    assert all(p is held[6] for _, p in folds)  # every layer folds with the held (saved) counts


def test_pullall_kfree_holds_each_pending_tensor_once(monkeypatch):
    r2d = _r2d()
    nx, mds, log, folds = _pullall_world(monkeypatch, r2d)
    other = torch.zeros(4, dtype=torch.int32)
    mds[2].recoverssm_deferred.pending = other  # a second pending tensor (not the served layout): held too
    _run_step(r2d, mds)
    holds = [a for name, a in log if name == "_kf_hold_kernel"]
    assert len(holds) == 2 and holds[1][5] is other
    assert folds[2][1] is holds[1][6] and folds[0][1] is holds[0][6]


def test_pullall_kfree_inactive_is_int85(monkeypatch):
    """KFREE armed but not active (no scratch bound yet): exactly int-85's PULLALL (marks, every layer at site 0,
    later hooks no-ops), no hold / fold / push / release."""
    r2d = _r2d()
    nx, mds, log, folds = _pullall_world(monkeypatch, r2d, on=False)
    _run_step(r2d, mds)
    assert _names(log) == ["mark", "gather"] * 3 + ["pulled"]
    assert folds == [] and nx.kf_holds == 0


def test_v03_kfree_path_unchanged(monkeypatch):
    """K31_R2D_PULLALL=0: KFREE's int-82 per-layer path (mark + gather, push), no hold / fold."""
    r2d = _r2d()
    nx, mds, log, folds = _pullall_world(monkeypatch, r2d, pullall=False)
    _run_step(r2d, mds)
    assert _names(log) == ["mark", "gather", "push", "mark", "gather", "push", "mark", "gather", "pulled", "push"]
    assert folds == [] and nx.kf_holds == 0


def test_pullall_kfree_stale_hold_dropped(monkeypatch):
    r2d = _r2d()
    nx, mds, log, folds = _pullall_world(monkeypatch, r2d)
    nx.kf_hold = {1: (torch.zeros(4, dtype=torch.int32),) * 3}  # a step whose last layer never ran
    _run_step(r2d, mds)
    assert nx.kf_stale == 1 and nx.kf_holds == 1 and _names(log).count("release") == 1


# ------------------------------------------- d1: K31_R2D_KFREE_SCRATCH floor
@pytest.mark.parametrize("f", [1, 2, 3, 4, 32])
@pytest.mark.parametrize("pattern", ["", "0", "1", "10", "01", "111", "0110100111", "1" * 24, "10" * 12, "0" * 5 + "1" * 9])
def test_kf_waves_partition(f, pattern):
    r2d = _r2d()
    is_kf = [c == "1" for c in pattern]
    waves = r2d.kf_waves(is_kf, f)
    nkf = sum(is_kf)
    assert len(waves) == -(-nkf // f)
    if nkf == 0:
        return
    assert waves[0][0] == 0 and waves[-1][1] == len(is_kf)
    for (a, b, rows), nxt in zip(waves, waves[1:] + [None]):
        assert a < b and 1 <= len(rows) <= f and rows == [j for j in range(a, b) if is_kf[j]]
        if nxt is not None:
            assert nxt[0] == b and len(rows) == f  # contiguous; only the last wave is short


@pytest.mark.parametrize("raw,want", [(None, 32), ("", 32), ("4", 4), ("1", 1), ("32", 32), ("64", 32), ("0", 32),
                                      ("-3", 32), ("x", 32)])
def test_sched_scratch_floor_env(monkeypatch, raw, want):
    from vllm.v1.core.sched import scheduler as sched_mod

    if raw is None:
        monkeypatch.delenv("K31_R2D_KFREE_SCRATCH", raising=False)
    else:
        monkeypatch.setenv("K31_R2D_KFREE_SCRATCH", raw)
    assert sched_mod._k31_kfree_scratch_floor(32) == want


@pytest.mark.parametrize("raw,want", [(None, 24), ("4", 4)])
def test_sched_init_reserves_floor(monkeypatch, raw, want):
    monkeypatch.setenv("K31_R2D_KFREE", "1")
    monkeypatch.setenv("K31_MKDEP_R2D", "1")
    monkeypatch.delenv("K31_MKDEP_R2D_REQS", raising=False)
    if raw is None:
        monkeypatch.delenv("K31_R2D_KFREE_SCRATCH", raising=False)
    else:
        monkeypatch.setenv("K31_R2D_KFREE_SCRATCH", raw)
    taken = []
    kvm = SimpleNamespace(
        k31_kfree_reserve=lambda n: (taken.append(n), [SimpleNamespace(block_id=10 + i) for i in range(n)])[1],
        block_pool=SimpleNamespace(num_gpu_blocks=150))
    s = SimpleNamespace(has_mamba_layers=True, cache_config=SimpleNamespace(enable_prefix_caching=True),
                        scheduler_config=SimpleNamespace(max_num_seqs=24), kv_cache_manager=kvm)
    Scheduler._k31_kfree_init(s)
    assert taken == [want] and s._k31_kfree_scratch == list(range(10, 10 + want))


def _bind_world(monkeypatch, r2d, r=6, nblk=40):
    import sys

    i32 = torch.int32
    pkg = "vllm.models.kimi_k3.nvidia.specialized_decode"
    commit = SimpleNamespace(merge_enabled=lambda: False)
    for name, mod in ((pkg, SimpleNamespace(__path__=[])), (pkg + ".cutedsl", SimpleNamespace(__path__=[])),
                      (pkg + ".cutedsl.kda", SimpleNamespace(__path__=[], commit=commit)),
                      (pkg + ".cutedsl.kda.commit", commit)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(r2d, "__package__", pkg + ".runtime", raising=False)
    monkeypatch.setattr(r2d, "KFREE", True)
    monkeypatch.setitem(r2d._KF, "on", False)
    monkeypatch.setitem(r2d._KF, "unsafe", None)
    z = lambda k: torch.zeros(k, dtype=i32)
    nx = SimpleNamespace(r=r, inv=z(nblk), scr=z(r), kfree=z(r), kon=z(1), device=torch.device("cpu"), nf=r,
                         scr_ids=[], unserved=set(), captured_stock=False)
    monkeypatch.setattr(r2d, "_NODE", [nx])
    ctx = SimpleNamespace(is_initialized=True, aligned_state_indices=torch.zeros(1, 1, 1, dtype=i32))
    return nx, ctx


def test_bind_one_per_slot_is_int88(monkeypatch):
    r2d = _r2d()
    nx, ctx = _bind_world(monkeypatch, r2d)
    ids = [7, 8, 9, 10, 11, 12]
    r2d.kfree_bind(ids, ctx)
    assert r2d._KF["on"] and nx.nf == 6 and nx.scr.tolist() == ids and int(nx.kon[0]) == 1
    assert nx.inv[ids].tolist() == [1, 2, 3, 4, 5, 6] and int((nx.inv != 0).sum()) == 6
    assert ctx.k31_skip is nx.kfree


def test_bind_floor(monkeypatch):
    r2d = _r2d()
    nx, ctx = _bind_world(monkeypatch, r2d)
    r2d.kfree_bind([20, 21], ctx)
    assert r2d._KF["on"] and nx.nf == 2 and nx.scr_ids == [20, 21]
    assert nx.scr.tolist() == [20, 21, 20, 21, 20, 21]  # slot % F (FULL steps never address it)
    assert nx.inv[[20, 21]].tolist() == [1, 2] and int((nx.inv != 0).sum()) == 2


@pytest.mark.parametrize("why", ["unserved", "captured"])
def test_bind_floor_refused_with_in_graph_stock_core(monkeypatch, why):
    r2d = _r2d()
    nx, ctx = _bind_world(monkeypatch, r2d)
    if why == "unserved":
        nx.unserved = {216}
    else:
        nx.captured_stock = True
    r2d.kfree_bind([20, 21], ctx)
    assert not r2d._KF["on"] and r2d._KF["unsafe"] and "scratch floor" in r2d._KF["unsafe"]
    monkeypatch.setitem(r2d._KF, "unsafe", None)
    r2d.kfree_bind([20, 21, 22, 23, 24, 25], ctx)  # one per slot: the int-88 path, no in-graph restriction
    assert r2d._KF["on"] and nx.nf == 6


def _wave_world(monkeypatch, r2d, *, f, kfree_slots, pullall=True, n=4, sites=3):
    """`_pullall_world` with R = 4 slots, n spec rows (slots 0..n-1, record rows = slots, 2 tokens each), the kfree
    slots' rows substituted to ids[slot % f], and a layer stand-in whose deferred verify records its wave operands."""
    nx, mds, log, folds = _pullall_world(monkeypatch, r2d, pullall=pullall, sites=sites, n=min(n, 2))
    i32 = torch.int32
    ids = [30 + k for k in range(f)]
    nx.nf, nx.scr_ids = f, ids
    for sl in kfree_slots:
        nx.kfree[sl] = 1
        nx.resident[sl] = 1
    blk = torch.tensor([[ids[j % f]] if j in kfree_slots else [100 + j] for j in range(n)], dtype=i32)
    qsl = torch.arange(0, 2 * n + 1, 2, dtype=i32)
    nat = torch.arange(1, n + 1, dtype=i32)
    for md in mds:
        d = md.recoverssm_deferred
        d.record_rows = torch.tensor(list(range(n)) + [-1] * 2, dtype=i32)
        d.state_indices = blk[:, 0]
        d.flush = lambda: log.append(("group_flush", ()))
        d.flushed = False
        md.spec_state_indices_tensor = blk
        md.num_spec_decodes = n
        md.spec_query_start_loc = qsl
        md.num_accepted_tokens = nat
        md.num_prefills = md.num_decodes = 0
    calls = []

    def verify(mw, x, g, beta, conv, q, out):
        mw.recoverssm_deferred.flush()
        calls.append(dict(rows=mw.num_spec_decodes, si=mw.spec_state_indices_tensor[: mw.num_spec_decodes, 0].tolist(),
                          rr=mw.recoverssm_deferred.record_rows.tolist(), nat=mw.num_accepted_tokens.tolist(),
                          qsl=q.tolist(), x=x[:, 0].tolist(), out=out.data_ptr()))
        log.append(("verify", ()))
        out.fill_(len(calls))
        return out

    layer = SimpleNamespace(deferred_recoverssm=True, _recoverssm_verify=verify)
    return nx, mds, log, folds, calls, layer, ids


def _run_wave_step(r2d, mds, layer, n=4):
    outs = []
    for s, md in enumerate(mds):
        r2d.stock_layer(s, md)
        if r2d.kf_waves_on():
            x = torch.arange(2 * n, dtype=torch.float32)[:, None].repeat(1, 3)
            g = torch.zeros(1, 2 * n, 2, 3)
            outs.append(r2d.kf_wave_verify(layer, s, md, x, g, torch.zeros(1, 2 * n, 2), None,
                                           md.spec_query_start_loc, None))
        r2d.stock_layer_done(s, md)
    return outs


@pytest.mark.parametrize("f,kfree_slots,want_waves", [(1, [0, 1, 2, 3], [(0, 1), (1, 2), (2, 3), (3, 4)]),
                                                      (2, [0, 1, 2, 3], [(0, 2), (2, 4)]),
                                                      (2, [1, 3], [(0, 4)]),
                                                      (1, [1, 3], [(0, 3), (3, 4)]),
                                                      (3, [0, 2, 3], [(0, 4)])])
def test_wave_step_sequence(monkeypatch, f, kfree_slots, want_waves):
    """F < R under PULLALL: site 0 = the plan + the all-layer gather of the non-kfree rows + ONE hold; every layer's
    spec branch then runs, per wave: gather (wave slots only) -> fold (held counts, the wave's rows) -> verify (the
    wave's rows; kfree rows on the F scratch ids) -> push; release after the last layer; no per-layer mark."""
    r2d = _r2d()
    nx, mds, log, folds, calls, layer, ids = _wave_world(monkeypatch, r2d, f=f, kfree_slots=kfree_slots)
    outs = _run_wave_step(r2d, mds, layer)
    w = len(want_waves)
    per_layer = ["gather", "fold{}", "verify", "push"] * w
    want = ["gather"] * 3 + ["pulled", "hold"]
    for s in range(3):
        want += [x.format(s) for x in per_layer]
        if s == 0:
            want.insert(len(want) - 4 * w + 2, "group_flush")  # inside wave 0's verify (once per step)
    want += ["release"]
    names = [x for x in _names(log) if x != "group_flush"]
    assert names == [x for x in want if x != "group_flush"] and "mark" not in names
    assert len(calls) == 3 * w and nx.kf_plan is None and nx.kf_hold == {}
    for k, (a, b) in enumerate(want_waves):
        c = calls[k]
        rows = [j for j in range(a, b) if j in kfree_slots]
        want_si = [ids[rows.index(j)] if j in kfree_slots else 100 + j for j in range(a, b)]
        assert c["rows"] == b - a and c["si"] == want_si and c["rr"] == list(range(a, b))
        assert c["nat"] == list(range(a + 1, b + 1)) and c["qsl"] == [2 * i for i in range(b - a + 1)]
        assert c["x"] == [float(t) for t in range(2 * a, 2 * b)]
    for o in outs:  # each wave wrote its own token rows of the one output
        assert o.shape[1] == 8 and [int(v) for v in o[0, :, 0, 0]] == sum(
            ([o_k] * (2 * (b - a)) for o_k, (a, b) in zip(sorted({int(v) for v in o[0, :, 0, 0]}), want_waves)), [])
    # the gathers / pushes of a wave see only its kfree slots (resident = sched = the wave's slots, scr = its ids)
    gathers = [a for name, a in log if name == "_kf_pull_layer_kernel"][3:]
    pushes = [a for name, a in log if name == "_kf_push_layer_kernel"]
    for k, (a, b) in enumerate(want_waves):
        rows = [j for j in range(a, b) if j in kfree_slots]
        g_args, p_args = gathers[k], pushes[k]
        assert g_args[5].tolist() == [1 if j in rows else 0 for j in range(4)]  # resident
        assert g_args[11] is g_args[5] and p_args[0] is g_args[5]  # sched (gather, push)
        assert g_args[8].tolist() == [ids[rows.index(j)] if j in rows else 0 for j in range(4)]  # scr
        assert g_args[4].tolist() == [0, 0, 0, 0]  # fresh
    assert all(p is folds[0][1] for _, p in folds) and len(folds) == 3 * w
    assert nx.kf_wst["steps"] == 1 and nx.kf_wst["waves"] == w and nx.kf_wst["max_rows"] == len(kfree_slots)


def test_wave_no_kfree_rows_is_plain_pullall(monkeypatch):
    r2d = _r2d()
    nx, mds, log, folds, calls, layer, ids = _wave_world(monkeypatch, r2d, f=1, kfree_slots=[])
    _run_wave_step(r2d, mds, layer)
    assert _names(log) == ["gather"] * 3 + ["pulled", "hold", "release"] and calls == [] and nx.kf_plan is None


def test_wave_fallback_holds_and_folds(monkeypatch):
    """PULLALL=0 (and PULLALL's fallback step) with F < R: site 0 holds the kfree rows' replays (else the group flush
    would fold them onto shared scratch blocks), each layer gathers its non-kfree rows (sched zeroed), then waves."""
    r2d = _r2d()
    nx, mds, log, folds, calls, layer, ids = _wave_world(monkeypatch, r2d, f=2, kfree_slots=[0, 1, 2], pullall=False)
    _run_wave_step(r2d, mds, layer)
    names = [x for x in _names(log) if x != "group_flush"]
    assert names == (["hold", "gather"] + ["gather", "fold0", "verify", "push"] * 2 + ["gather"]
                     + ["gather", "fold1", "verify", "push"] * 2 + ["gather", "pulled"]
                     + ["gather", "fold2", "verify", "push"] * 2 + ["release"])
    assert nx.kf_hold == {} and len(calls) == 6


def test_wave_layer_without_waves_raises(monkeypatch):
    r2d = _r2d()
    nx, mds, log, folds, calls, layer, ids = _wave_world(monkeypatch, r2d, f=1, kfree_slots=[0, 1])
    r2d.stock_layer(0, mds[0])
    with pytest.raises(RuntimeError, match="ran no scratch waves"):
        r2d.stock_layer_done(0, mds[0])


def test_wave_plan_refuses_kfree_non_spec_row(monkeypatch):
    r2d = _r2d()
    nx, mds, log, folds, calls, layer, ids = _wave_world(monkeypatch, r2d, f=1, kfree_slots=[0])
    mds[0].non_spec_state_indices_tensor = torch.tensor([ids[0]], dtype=torch.int32)
    mds[0].num_prefills = 1
    with pytest.raises(RuntimeError, match="non-spec row holds a scratch block"):
        r2d.stock_layer(0, mds[0])


def test_wave_plan_guard_counts_substitution_mismatch(monkeypatch):
    r2d = _r2d()
    nx, mds, log, folds, calls, layer, ids = _wave_world(monkeypatch, r2d, f=2, kfree_slots=[0, 1])
    nx.kfree[2] = 1  # slot 2 kfree but its row names its own block (not a scratch id)
    nx.resident[2] = 1
    _run_wave_step(r2d, mds, layer)
    assert nx.kf_wst["plan_bad"] == 1
    monkeypatch.setattr(r2d, "KFREE_STRICT", True)
    with pytest.raises(RuntimeError, match="GUARD HIT"):
        r2d.stock_layer(0, mds[0])


def test_kfree_floor_equal_slots_never_plans(monkeypatch):
    """F = R (K31_R2D_KFREE_SCRATCH unset): the int-88 option (i) sequence, no plan, no wave operands."""
    r2d = _r2d()
    nx, mds, log, folds = _pullall_world(monkeypatch, r2d)
    _run_step(r2d, mds)
    assert nx.kf_plan is None and not r2d.kf_waves_on() and nx.kf_wst["steps"] == 0


@pytest.mark.parametrize("kfree_slots", [[0, 1, 2, 3], [1, 2, 3], [3]])
def test_wave_plan_segments_are_16b_aligned(monkeypatch, kfree_slots):
    """The CuTe fold (commit_f32) rejects record rows that are not 16-byte aligned: every wave operand is its own aligned
    segment, and `rr` carries the wave's record rows (a slice of the step's at row a would not be aligned)."""
    r2d = _r2d()
    nx, mds, log, folds, calls, layer, ids = _wave_world(monkeypatch, r2d, f=1, kfree_slots=kfree_slots)
    plan = r2d._Node.kf_plan_step(nx, mds[0])
    assert len(plan.waves) == len(kfree_slots)
    for w in plan.waves:
        for t in (w.rw, w.scr, w.sched, w.qsl, w.rr):
            assert t.data_ptr() % 16 == 0
        assert w.rr.tolist() == list(range(w.a, w.b))


def test_wave_probe_counts_every_layer(monkeypatch):
    """K31_R2D_FLUSH_PROBE with waves: the step's probe line is written after the LAST layer's waves (its pre-forward hook
    runs before them), so every layer's fold / hazard check lands in the step: kf(0) kf(1) kf(2) then end."""
    r2d = _r2d()
    nx, mds, log, folds, calls, layer, ids = _wave_world(monkeypatch, r2d, f=1, kfree_slots=[0, 1])
    monkeypatch.setattr(r2d, "FLUSH_PROBE", True)
    monkeypatch.setattr(r2d, "_PROBE", {"steps": 0, "res_steps": 0, "hazard_steps": 0, "hazards": 0, "cur": None,
                                        "kf_steps": 0, "kf_hazards": 0, "kf_folds": 0})
    seq = []
    pkf, pend = r2d._probe_kf, r2d._probe_end
    monkeypatch.setattr(r2d, "_probe_kf", lambda nx_, site, *a, **k: (seq.append(f"kf{site}"), pkf(nx_, site, *a, **k)))
    monkeypatch.setattr(r2d, "_probe_end", lambda nx_: (seq.append("end"), pend(nx_)))
    _run_wave_step(r2d, mds, layer)
    assert seq == ["kf0", "kf1", "kf2", "end"]
    assert r2d._PROBE["steps"] == 1 and r2d._PROBE["cur"] is None


@pytest.mark.parametrize("bound", [False, True])
def test_captured_stock_only_counts_kv_bound_graphs(monkeypatch, bound):
    """A stock KDA hook under graph capture marks an in-graph stock core (F < R refused) only once the layer's KV pages
    are bound: the memory-profile capture pass runs before the KV caches exist and its graphs are discarded."""
    r2d = _r2d()
    nx, mds, log, folds = _pullall_world(monkeypatch, r2d, on=False)
    monkeypatch.setattr(r2d, "_capturing", lambda: True)
    nx.page_host = [1234 if bound else 0] * 3
    r2d.stock_layer(0, mds[0])
    assert nx.captured_stock is bound


def test_wave_plan_skips_dummy_batches(monkeypatch):
    """A DP-lockstep / profile dummy batch owns no request rows; its fake block ids (0, 1, ...) may equal scratch ids:
    no plan, no guard, no raise (the rig's F = 1 arm hit the non-spec check on one before the runner flag)."""
    r2d = _r2d()
    nx, mds, log, folds, calls, layer, ids = _wave_world(monkeypatch, r2d, f=1, kfree_slots=[0])
    mds[0].non_spec_state_indices_tensor = torch.tensor([ids[0]], dtype=torch.int32)
    mds[0].num_prefills = 1
    monkeypatch.setitem(r2d._KF, "dummy", False)
    r2d.kf_dummy(True)
    assert r2d._Node.kf_plan_step(nx, mds[0]) is None and nx.kf_wst["dummy"] == 1
    r2d.kf_dummy(False)
    with pytest.raises(RuntimeError, match="non-spec row holds a scratch block"):
        r2d._Node.kf_plan_step(nx, mds[0])
