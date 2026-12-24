# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for the LRU touch keep-alive feature.

Plain-assert test functions that also run under pytest. Runnable directly
without pytest, torch, or a GPU:

    python3 tests/v1/kv_offload/cpu/test_lru_touch_keepalive.py

When torch is unavailable, the vllm modules under test are loaded via
lightweight source shims (package __init__ skipped; torch, the kv_transfer
connector metrics module, and kv_hints stubbed), so the REAL
CPUOffloadingManager / LRUCachePolicy code is still exercised.

Semantics under test:
  - With touch_keepalive_s unset/0 (default), behavior is bit-for-bit the
    current LRU behavior.
  - With touch_keepalive_s > 0, a request that loads chunks already
    resident in the CPU tier (a real hit, through prepare_load) pins them
    against eviction for that many seconds. Nothing else pins: a store
    does not, and the manager has no public touch() to call by hand.
  - Total pins are capped at touch_keepalive_max_fraction * cache_capacity;
    the oldest pins are released first.
  - Eviction never stalls: when fewer than n unpinned victims exist, plain
    order is used as fallback.
"""

import itertools
import os
import sys
import types
from contextlib import contextmanager

try:
    import torch  # noqa: F401

    _HAVE_TORCH = True
except ImportError:
    _HAVE_TORCH = False

if not _HAVE_TORCH:
    # Load the real vllm kv_offload sources without importing the vllm
    # package __init__ (which pulls torch). Only the leaf modules needed by
    # CPUOffloadingManager are executed.
    import logging

    def _shim(name: str, path: str) -> None:
        mod = types.ModuleType(name)
        mod.__path__ = [path]
        sys.modules[name] = mod

    def _stub(name: str, **attrs) -> None:
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        sys.modules[name] = mod

    class _FakeConnectorStats:
        """Stand-in for OffloadingConnectorStats: the kv_transfer metrics
        module drags in heavy vllm internals; no stats assertions here."""

        def observe_histogram(self, *args, **kwargs) -> None:
            return

        def increase_counter(self, *args, **kwargs) -> None:
            return

    class _FakeKvHintsEnvelope:
        """Stand-in for KvHintsEnvelope (avoids the msgspec import)."""

    _REPO_ROOT = os.path.dirname(
        os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        )
    )
    _shim("vllm", os.path.join(_REPO_ROOT, "vllm"))
    _shim("vllm.v1", os.path.join(_REPO_ROOT, "vllm", "v1"))
    _stub("torch", Tensor=object, dtype=float)
    _stub("vllm.logger", init_logger=lambda name="vllm": logging.getLogger(name))
    # kv_hints imports msgspec; only its envelope type is referenced here.
    _stub("vllm.v1.kv_hints", KvHintsEnvelope=_FakeKvHintsEnvelope)
    for _pkg in (
        "vllm.distributed",
        "vllm.distributed.kv_transfer",
        "vllm.distributed.kv_transfer.kv_connector",
        "vllm.distributed.kv_transfer.kv_connector.v1",
        "vllm.distributed.kv_transfer.kv_connector.v1.offloading",
    ):
        _stub(_pkg)
    _stub(
        "vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics",
        OffloadingConnectorStats=_FakeConnectorStats,
    )

from vllm.v1.kv_offload.base import (
    LookupResult,
    ReqContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.policies import lru as lru_mod
from vllm.v1.kv_offload.cpu.policies.base import ChunkStatus
from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy

_EMPTY_REQ_CTX = ReqContext(req_id="")

# Distinct request context per store call: the manager derives per-request
# provisional ranks, so a fresh context per store reproduces the plain
# insertion-order recency the feature's guarantees are stated against.
_REQ_IDS = itertools.count()


def _fresh_ctx() -> ReqContext:
    return ReqContext(req_id=f"store-{next(_REQ_IDS)}")


def to_key(int_hash: int):
    return make_offload_key(str(int_hash).encode(), 0)


def to_keys(int_hashes):
    return [to_key(i) for i in int_hashes]


class _FakeClock:
    def __init__(self, start: float = 1000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> None:
        self.now += dt


@contextmanager
def fake_clock(start: float = 1000.0):
    """Patch the policy clock with a deterministic fake; always restored."""
    clock = _FakeClock(start)
    saved = lru_mod._now
    lru_mod._now = clock
    try:
        yield clock
    finally:
        lru_mod._now = saved


def _insert(policy: LRUCachePolicy, int_hashes) -> None:
    for i, h in enumerate(int_hashes):
        chunk = ChunkStatus(chunk_id=i)
        chunk.ref_cnt = 0  # as after complete_store: ready, not referenced
        policy.insert(to_key(h), chunk, None, _EMPTY_REQ_CTX)


def _store(manager: CPUOffloadingManager, int_hashes, ctx) -> list:
    keys = to_keys(int_hashes)
    out = manager.prepare_store(
        keys, [0] * len(keys), _fresh_ctx(), trigger=StoreTrigger.ON_COMPUTE
    )
    assert out is not None, "prepare_store failed: eviction stalled"
    manager.complete_store(keys, [0] * len(keys), ctx, trigger=StoreTrigger.ON_COMPUTE)
    return out.evicted_keys


def _hit(manager: CPUOffloadingManager, int_hashes) -> None:
    """One in-flight request re-reads resident chunks the way a served
    request does: lookup, prepare_load, complete_load. No touch call."""
    ctx = _fresh_ctx()
    keys = to_keys(int_hashes)
    assert all(manager.lookup(key, ctx) == LookupResult.HIT for key in keys)
    manager.prepare_load(keys, [0] * len(keys), ctx)
    manager.complete_load(keys, ctx)


# ---------------------------------------------------------------------------
# 1. Default (off): behavior identical to plain LRU
# ---------------------------------------------------------------------------


def test_default_off_policy_touch_is_a_noop():
    """No keep-alive configured: touch pins nothing and re-ranks nothing."""
    with fake_clock():
        policy = LRUCachePolicy(cache_capacity=100)
        assert policy._touch_keepalive_s is None
        assert policy.num_pinned == 0
        _insert(policy, [1, 2, 3, 4])
        ranks_before = dict(policy._ranks)
        policy.touch(to_keys([3, 1]))
        assert policy.num_pinned == 0
        assert policy._ranks == ranks_before
        victims = policy.evict(1, set())
        assert victims is not None and to_keys([1]) == [v[0] for v in victims]

        # explicit "off" values behave the same
        for off_value in (None, 0.0):
            policy = LRUCachePolicy(cache_capacity=100, touch_keepalive_s=off_value)
            _insert(policy, [1, 2, 3, 4])
            policy.touch(to_keys([1, 4]))
            assert policy.num_pinned == 0
            victims = policy.evict(2, set())
            assert victims is not None
            assert to_keys([1, 2]) == [v[0] for v in victims]


def test_default_off_manager_eviction_order_unchanged():
    """Manager without keep-alive kwargs keeps the canonical LRU sequence."""
    manager = CPUOffloadingManager(num_chunks=4, cache_policy="lru")
    ctx = _EMPTY_REQ_CTX

    assert _store(manager, [1, 2], ctx) == []

    _hit(manager, [2])  # a hit; no pins
    assert manager.num_pinned_blocks == 0

    assert _store(manager, [3, 4, 5], ctx) == to_keys([1])  # evicts LRU chunk 1
    assert manager.lookup(to_key(1), ctx) == LookupResult.MISS
    assert manager.lookup(to_key(2), ctx) == LookupResult.HIT
    assert manager.lookup(to_key(3), ctx) == LookupResult.HIT

    # re-hitting chunk 2 does not protect chunk 3 from eviction
    _hit(manager, [2])
    assert _store(manager, [4, 5, 6], ctx) == to_keys([3])  # plain LRU victim


# ---------------------------------------------------------------------------
# 2. Borrower workload: idle probe survives >= 1.0 turnover with keep-alive,
#    is evicted <= 0.5 turnover without it
# ---------------------------------------------------------------------------


def _run_borrower_workload(keepalive_s, keepalive_max_fraction, post_hit_churn):
    """Synthetic agent-like workload against a fixed-capacity CPU tier.

    Tier: capacity 1000 chunks. Two background borrowers each hold a
    275-chunk history and repeatedly (a) hit their own history through
    the production load path (lookup / prepare_load / complete_load,
    no touch call) and (b) store one fresh chunk per iteration. A 25-chunk
    probe prefix is stored, then hit exactly once, then left idle while the
    borrowers keep churning.

    Layout (tier full at probe-hit time, 225 gap stores fill the last free
    space): filler 175 | probe 25 | gap 225 | borrowers 550. With keep-alive
    off, everything the borrowers re-rank each iteration escapes above the
    probe, so the probe is evicted after 175 + 225 = 400 post-hit stores
    (0.4 x turnover, matching the measured 0.35-0.5 x turnover). With
    keep-alive on, the probe's single hit pins it, so eviction skips it.

    keepalive_max_fraction is 0.6 here because the borrowers' collective
    re-hit footprint (550 chunks) plus the probe must fit under the pin cap:
    pins beyond the cap would release the probe's oldest pin first (by
    design), which is the mass-re-touch boundary case covered by the cap
    tests below.

    Returns (manager, probe_keys, first_probe_eviction_at, end_time).
    """
    capacity = 1000
    borrower1 = list(range(1, 276))  # 275 chunks
    borrower2 = list(range(1000, 1275))  # 275 chunks
    filler = list(range(5000, 5175))  # 175 chunks
    probe = list(range(9000, 9025))  # 25 chunks
    probe_set = set(to_keys(probe))
    churn_counter = iter(range(20000, 99999))

    with fake_clock() as clock:
        manager = CPUOffloadingManager(
            num_chunks=capacity,
            cache_policy="lru",
            touch_keepalive_s=keepalive_s,
            touch_keepalive_max_fraction=keepalive_max_fraction,
        )
        ctx = _EMPTY_REQ_CTX
        first_probe_eviction_at = None

        def store(int_hashes):
            return _store(manager, int_hashes, ctx)

        store(filler)
        store(borrower1)
        store(borrower2)
        store(probe)

        # borrowers hit their own history + store new chunks (gap phase,
        # fills the remaining 225 free chunks; no eviction yet)
        for _ in range(225):
            _hit(manager, borrower1)
            _hit(manager, borrower2)
            store([next(churn_counter)])
            clock.advance(1.0)
        assert manager.lookup(to_key(probe[0]), ctx) == LookupResult.HIT

        # probe hit exactly once, through the production load path
        _hit(manager, probe)

        # post-hit churn
        for i in range(post_hit_churn):
            _hit(manager, borrower1)
            _hit(manager, borrower2)
            evicted = store([next(churn_counter)])
            clock.advance(1.0)
            if first_probe_eviction_at is None and probe_set & set(evicted):
                first_probe_eviction_at = i + 1

    return manager, probe, first_probe_eviction_at, clock.now


def test_keepalive_off_probe_evicted_by_half_turnover():
    manager, probe, first_eviction, _ = _run_borrower_workload(
        keepalive_s=None, keepalive_max_fraction=0.25, post_hit_churn=500
    )
    assert manager.num_pinned_blocks == 0
    assert first_eviction is not None
    # probe evicted at ~0.425 x turnover (425/1000), well before 0.5
    assert first_eviction <= 500
    assert all(
        manager.lookup(to_key(i), _EMPTY_REQ_CTX) == LookupResult.MISS for i in probe
    )


def test_keepalive_on_probe_survives_full_turnover():
    # keepalive_s=1100 covers the 1000 post-hit iterations (clock advances
    # 1.0 per store) plus margin
    manager, probe, first_eviction, _ = _run_borrower_workload(
        keepalive_s=1100.0, keepalive_max_fraction=0.6, post_hit_churn=1000
    )
    ctx = _EMPTY_REQ_CTX
    assert first_eviction is None
    assert all(manager.lookup(to_key(i), ctx) == LookupResult.HIT for i in probe)
    # 550 borrower pins + 25 probe pins, under the 600-pin cap
    assert manager.num_pinned_blocks == 575


def test_keepalive_on_pin_expiry_ends_protection():
    """After the keep-alive expires the probe becomes evictable again."""
    manager, probe, _, _ = _run_borrower_workload(
        keepalive_s=1100.0, keepalive_max_fraction=0.6, post_hit_churn=1000
    )
    assert all(
        manager.lookup(to_key(i), _EMPTY_REQ_CTX) == LookupResult.HIT for i in probe
    )
    # churn 300 more iterations: the pin expires at +100 (clock), the probe
    # is then the oldest unpinned victim and is evicted -> no immortal chunks
    ctx = _EMPTY_REQ_CTX
    counter = iter(range(30000, 99999))
    with fake_clock() as clock:
        clock.now = 2225.0  # resume the workload's clock (hit at 1225, +1000)
        for _ in range(300):
            _hit(manager, range(1, 276))
            _hit(manager, range(1000, 1275))
            _store(manager, [next(counter)], ctx)
            clock.advance(1.0)
    assert all(manager.lookup(to_key(i), ctx) == LookupResult.MISS for i in probe)
    assert manager.num_pinned_blocks == 550  # only the refreshed borrower pins


# ---------------------------------------------------------------------------
# 3. Pin cap: never exceeds max_fraction * capacity; oldest pins released
# ---------------------------------------------------------------------------


def test_pin_cap_never_exceeded_and_oldest_released_first():
    with fake_clock():
        policy = LRUCachePolicy(
            cache_capacity=100, touch_keepalive_s=10.0
        )  # cap = int(100 * 0.25) = 25
        assert policy._max_pinned == 25
        _insert(policy, range(40))

        policy.touch(to_keys(range(25)))
        assert policy.num_pinned == 25

        # touch() iterates keys in reverse, so chunk 24 is the oldest pin;
        # every additional touch releases exactly the oldest pin
        for new_key in range(25, 40):
            policy.touch(to_keys([new_key]))
            assert policy.num_pinned == 25
        assert list(policy._pins.keys()) == to_keys(
            list(range(9, -1, -1)) + list(range(25, 40))
        )

        # released pins are evictable again; pinned ones are skipped
        victims = policy.evict(15, set())
        assert victims is not None
        assert [v[0] for v in victims] == to_keys(range(10, 25))  # k10..k24
        assert policy.num_pinned == 25  # k0..k9 and k25..k39 still pinned
        for h in list(range(10)) + list(range(25, 40)):
            assert policy.get(to_key(h)) is not None
        for h in range(10, 25):
            assert policy.get(to_key(h)) is None


def test_repin_refreshes_expiry_and_cap_position():
    with fake_clock() as clock:
        policy = LRUCachePolicy(cache_capacity=100, touch_keepalive_s=10.0)
        _insert(policy, range(30))

        policy.touch(to_keys(range(25)))  # cap full
        clock.advance(5.0)
        policy.touch(to_keys([0]))  # re-hit chunk 0
        assert policy._pins[to_key(0)] == clock.now + 10.0  # refreshed expiry
        # chunk 0's refreshed pin is now the newest, so the next touch
        # releases chunk 24 (the oldest) instead of chunk 0
        policy.touch(to_keys([25]))
        assert policy.num_pinned == 25
        assert to_key(0) in policy._pins
        assert to_key(24) not in policy._pins
        assert list(policy._pins.keys())[-1] == to_key(25)


# ---------------------------------------------------------------------------
# 4. All-candidates-pinned fallback: eviction still returns a victim
# ---------------------------------------------------------------------------


def test_all_pinned_fallback_at_policy_level():
    with fake_clock():
        policy = LRUCachePolicy(cache_capacity=10, touch_keepalive_s=10.0)
        # cap = int(10 * 0.25) = 2 pins
        _insert(policy, range(8))
        policy.touch(to_keys([6, 7]))
        assert policy.num_pinned == 2

        # 7 victims requested, only 6 unpinned evictable -> plain-order
        # fallback returns 7 victims including pinned chunk 6 (the older
        # one: touch does not re-rank, so plain order is insertion order)
        victims = policy.evict(7, set())
        assert victims is not None
        assert [v[0] for v in victims] == to_keys([0, 1, 2, 3, 4, 5, 6])
        assert policy.num_pinned == 1  # only chunk 7's pin remains


def test_all_pinned_fallback_at_manager_level():
    """prepare_store still succeeds when pins block the usual victims."""
    with fake_clock():
        manager = CPUOffloadingManager(
            num_chunks=10, cache_policy="lru", touch_keepalive_s=10.0
        )
        ctx = _EMPTY_REQ_CTX

        assert _store(manager, range(8), ctx) == []
        _hit(manager, [6, 7])
        assert manager.num_pinned_blocks == 2

        # 7 new chunks with 2 free: 5 evictions, all from unpinned chunks
        evicted = _store(manager, range(100, 107), ctx)
        assert to_key(6) not in evicted
        assert to_key(7) not in evicted
        assert manager.lookup(to_key(6), ctx) == LookupResult.HIT
        assert manager.lookup(to_key(7), ctx) == LookupResult.HIT

        # 9 new chunks with none free: 9 evictions but only 8 resident
        # chunks are unpinned -> fallback evicts in plain order, including
        # the pinned chunks
        evicted = _store(manager, range(200, 209), ctx)
        assert to_key(6) in evicted
        assert to_key(7) in evicted
        assert manager.lookup(to_key(6), ctx) == LookupResult.MISS


# ---------------------------------------------------------------------------
# Additional pin lifecycle checks
# ---------------------------------------------------------------------------


def test_expired_pin_no_longer_protects():
    with fake_clock() as clock:
        policy = LRUCachePolicy(cache_capacity=100, touch_keepalive_s=10.0)
        _insert(policy, range(5))
        policy.touch(to_keys(range(5)))
        assert policy.num_pinned == 5

        clock.advance(11.0)
        victims = policy.evict(1, set())
        assert victims is not None
        # touch does not re-rank: k0 is still the LRU chunk
        assert [v[0] for v in victims] == to_keys([0])
        assert policy.num_pinned == 0  # expired pins pruned


def test_remove_and_clear_drop_pins():
    with fake_clock():
        policy = LRUCachePolicy(cache_capacity=100, touch_keepalive_s=10.0)
        _insert(policy, range(5))
        policy.touch(to_keys([1, 2]))
        assert policy.num_pinned == 2
        policy.remove(to_key(1))
        assert policy.num_pinned == 1
        policy.clear()
        assert policy.num_pinned == 0
        assert len(policy.chunks) == 0


def test_load_path_hit_pins_and_config_validation():
    with fake_clock() as clock:
        manager = CPUOffloadingManager(
            num_chunks=10, cache_policy="lru", touch_keepalive_s=5.0
        )
        _store(manager, [1, 2], _EMPTY_REQ_CTX)
        assert manager.num_pinned_blocks == 0  # a store pins nothing
        _hit(manager, [1])  # a load of a resident chunk arms its pin
        assert manager.num_pinned_blocks == 1
        clock.advance(6.0)
        _hit(manager, [2])  # prunes the expired pin, arms chunk 2's
        assert manager.num_pinned_blocks == 1

        # pin budget defaults to max_fraction * capacity
        policy = manager._policy
        assert isinstance(policy, LRUCachePolicy)
        assert policy._max_pinned == 2  # int(10 * 0.25)
        manager_frac = CPUOffloadingManager(
            num_chunks=10,
            cache_policy="lru",
            touch_keepalive_s=5.0,
            touch_keepalive_max_fraction=0.5,
        )
        policy_frac = manager_frac._policy
        assert isinstance(policy_frac, LRUCachePolicy)
        assert policy_frac._max_pinned == 5

    # keep-alive off by default and via explicit falsy values
    for off in (None, 0.0):
        manager = CPUOffloadingManager(
            num_chunks=10, cache_policy="lru", touch_keepalive_s=off
        )
        _store(manager, [1], _EMPTY_REQ_CTX)
        _hit(manager, [1])
        assert manager.num_pinned_blocks == 0

    # keep-alive is LRU-only
    try:
        CPUOffloadingManager(num_chunks=10, cache_policy="arc", touch_keepalive_s=5.0)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for arc + touch_keepalive_s")

    # arc without keep-alive still constructs and reports zero pins
    manager = CPUOffloadingManager(num_chunks=10, cache_policy="arc")
    assert manager.num_pinned_blocks == 0


def test_reset_cache_drops_pins():
    with fake_clock():
        manager = CPUOffloadingManager(
            num_chunks=10, cache_policy="lru", touch_keepalive_s=5.0
        )
        _store(manager, [1, 2], _EMPTY_REQ_CTX)
        _hit(manager, [1, 2])
        assert manager.num_pinned_blocks == 2
        manager.reset_cache()
        assert manager.num_pinned_blocks == 0


if __name__ == "__main__":
    import inspect

    failures = []
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and inspect.isfunction(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as e:
                failures.append(name)
                print(f"FAIL {name}: {e}")
            except Exception as e:  # noqa: BLE001
                failures.append(name)
                print(f"ERROR {name}: {type(e).__name__}: {e}")
    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    sys.exit(1 if failures else 0)
