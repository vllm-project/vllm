# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import itertools
from collections import OrderedDict
from collections.abc import Mapping, Sequence

import pytest

from tests.v1.kv_offload.conftest import flatten_stats, positions_for
from tests.v1.kv_offload.cpu.helpers import slot_layouts
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_offload.base import (
    CompletedTransfer,
    LookupResult,
    OffloadKey,
    ReqContext,
    ScheduleEndContext,
    StepEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu import hints as hints_module
from vllm.v1.kv_offload.cpu import retention as retention_module
from vllm.v1.kv_offload.cpu.common import CPUOffloadingMetrics
from vllm.v1.kv_offload.cpu.hints import CPUActions, parse_cpu_actions
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.policies.base import CachePolicy, ChunkStatus
from vllm.v1.kv_offload.cpu.policies.factory import CachePolicyFactory

_TRIGGER = StoreTrigger.ON_COMPUTE
_STEP = ScheduleEndContext(new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=())
_IDS = itertools.count()


class _FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, delta_s: float) -> None:
        self.now += delta_s


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _FakeClock:
    fake = _FakeClock()
    monkeypatch.setattr(retention_module.time, "monotonic", fake)
    return fake


class _ExternalFIFOPolicy(CachePolicy):
    """Out-of-tree style policy that ignores chunk.retained."""

    def __init__(self, cache_capacity: int) -> None:
        super().__init__(cache_capacity)
        self.chunks: OrderedDict[OffloadKey, ChunkStatus] = OrderedDict()
        self.retention_events: list[tuple[OffloadKey, bool]] = []
        self.inserted_retained: list[tuple[OffloadKey, bool]] = []

    def get(self, key: OffloadKey) -> ChunkStatus | None:
        return self.chunks.get(key)

    def insert(
        self,
        keys: Sequence[OffloadKey],
        chunks: Sequence[ChunkStatus],
        positions: Mapping[OffloadKey, int],
        req_context: ReqContext,
    ) -> None:
        del positions, req_context
        for key, chunk in zip(keys, chunks):
            self.inserted_retained.append((key, chunk.retained))
            self.chunks[key] = chunk

    def remove(self, key: OffloadKey) -> None:
        self.chunks.pop(key, None)

    def on_request_finished(
        self,
        keys: Sequence[OffloadKey],
        reused_keys: set[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        return

    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        victims = [
            (k, c)
            for k, c in self.chunks.items()
            if c.ref_cnt == 0 and k not in protected
        ][:n]
        if len(victims) < n:
            return None
        for k, _ in victims:
            del self.chunks[k]
        return victims

    def clear(self) -> None:
        self.chunks.clear()

    def on_retention_changed(self, key: OffloadKey, retained: bool) -> None:
        self.retention_events.append((key, retained))


def _key(n: int) -> OffloadKey:
    return make_offload_key(f"k{n}".encode(), 0)


def _act(
    kind: str,
    action_id: str | None = None,
    *,
    lease_id: object = ...,
    ttl_s: object = ...,
    scope: object = ...,
    version: str = "1.0",
) -> KvHintAction:
    payload: dict[str, object] = {}
    if lease_id is not ...:
        payload["lease_id"] = lease_id
    if ttl_s is not ...:
        payload["ttl_s"] = ttl_s
    if scope is not ...:
        payload["scope"] = scope
    return KvHintAction(action_id or f"a{next(_IDS)}", kind, version, payload)


def _env(actions: list[KvHintAction], protocol_version: str = "0.1") -> KvHintsEnvelope:
    return KvHintsEnvelope(protocol_version, f"m{next(_IDS)}", actions)


def _ctx(
    *actions: KvHintAction,
    session_id: str | None = None,
) -> ReqContext:
    return ReqContext(
        f"r{next(_IDS)}",
        kv_hints=_env(list(actions)) if actions else None,
        session_id=session_id,
    )


def _store(
    mgr: CPUOffloadingManager,
    keys: list[OffloadKey],
    *,
    retain: str | None = None,
    ttl_s: object = ...,
    ctx: ReqContext | None = None,
    positions: Sequence[int] | None = None,
    complete: bool = True,
) -> list[OffloadKey]:
    """Run one request that stores keys and finishes; return evicted keys."""
    if ctx is None:
        actions = (
            [] if retain is None else [_act("cpu.retain", lease_id=retain, ttl_s=ttl_s)]
        )
        ctx = _ctx(*actions)
    if positions is None:
        positions = positions_for(keys)
    mgr.on_new_request(ctx)
    out = mgr.prepare_store(keys, positions, ctx, trigger=_TRIGGER)
    assert out is not None
    if complete and out.keys_to_store:
        position_of = dict(zip(keys, positions, strict=True))
        stored_positions = [position_of[key] for key in out.keys_to_store]
        mgr.complete_store(out.keys_to_store, stored_positions, ctx, trigger=_TRIGGER)
    mgr.on_request_finished(ctx)
    return out.evicted_keys


def _send(mgr: CPUOffloadingManager, *actions: KvHintAction) -> None:
    ctx = _ctx(*actions)
    mgr.on_new_request(ctx)
    mgr.on_request_finished(ctx)


def _reuse(
    mgr: CPUOffloadingManager, keys: list[OffloadKey], *actions: KvHintAction
) -> None:
    """Run one request that loads keys from CPU and finishes."""
    ctx = _ctx(*actions)
    mgr.on_new_request(ctx)
    mgr.prepare_load(keys, positions_for(keys), ctx)
    mgr.complete_load(keys, ctx)
    mgr.on_request_finished(ctx)


def test_parse_skips_invalid_actions() -> None:
    bad_proto = _env([_act("cpu.retain", lease_id="L1")], "0.2")
    assert parse_cpu_actions(bad_proto, None) == CPUActions(
        outcomes={("cpu.retain", "ignored"): 1}
    )

    retain = "cpu.retain"
    max_len = hints_module.MAX_LEASE_ID_LEN
    envelope = _env(
        [
            KvHintAction("o1", "kvcr.retain", "1.0", {}),  # other tier: silent
            KvHintAction("u1", "cpu.unknown_op", "1.0", {}),
            _act(retain, lease_id="L1", version="0.1"),
            _act(retain, lease_id="L1", version="2.0"),
            _act(retain, lease_id="L1", version=""),
            _act(retain, lease_id=""),
            _act(retain, lease_id="x" * (max_len + 1)),
            _act(retain, lease_id=123),
            _act(retain),  # no lease_id
            _act("cpu.invalidate"),  # neither lease_id nor scope
            _act("cpu.invalidate", scope="session"),
            _act("cpu.invalidate", lease_id="L1", scope="request"),
            *(
                _act(retain, lease_id=f"T{i}", ttl_s=ttl)
                for i, ttl in enumerate((0, -1, True, "60", float("nan"), float("inf")))
            ),
            _act(retain, lease_id="L1", ttl_s=30, version="1.2"),
            _act(retain, lease_id="y" * max_len, ttl_s=5),
        ]
    )
    assert parse_cpu_actions(envelope, None) == CPUActions(
        retains={"L1": 30.0, "y" * max_len: 5.0},
        outcomes={
            ("cpu.retain", "applied"): 2,
            ("cpu.retain", "ignored"): 3,
            ("cpu.unknown", "ignored"): 1,
            ("cpu.retain", "rejected"): 10,
            ("cpu.invalidate", "rejected"): 3,
        },
    )


def test_parse_resolves_envelope_order_ttl_and_duplicates() -> None:
    retain, release = "cpu.retain", "cpu.release"
    retain_then_release = _env(
        [_act(retain, lease_id="L1"), _act(release, lease_id="L1")]
    )
    assert parse_cpu_actions(retain_then_release, None) == CPUActions(
        releases=["L1"],
        outcomes={("cpu.retain", "applied"): 1, ("cpu.release", "applied"): 1},
    )

    # A release before a retain does not cancel it; a null ttl_s uses the default.
    release_then_retain = _env(
        [_act(release, lease_id="L2"), _act(retain, lease_id="L2", ttl_s=None)]
    )
    assert parse_cpu_actions(release_then_retain, None) == CPUActions(
        releases=["L2"],
        retains={"L2": hints_module.DEFAULT_RETENTION_TTL_S},
        outcomes={("cpu.release", "applied"): 1, ("cpu.retain", "applied"): 1},
    )

    # Repeated retains keep the longest TTL; a repeated action_id is dropped.
    repeated = _env(
        [
            *(_act(retain, lease_id="L3", ttl_s=ttl) for ttl in (50, 100, 20)),
            _act(retain, "a1", lease_id="L4", ttl_s=10),
            _act(retain, "a1", lease_id="L5", ttl_s=10),
        ]
    )
    assert parse_cpu_actions(repeated, None) == CPUActions(
        retains={"L3": 100.0, "L4": 10.0},
        outcomes={("cpu.retain", "applied"): 4, ("cpu.retain", "ignored"): 1},
    )

    # An invalidate drops earlier retains of its lease, like a release.
    invalidates = _env(
        [
            _act(retain, lease_id="L6"),
            _act("cpu.invalidate", lease_id="L6"),
            _act("cpu.invalidate", scope="request"),
        ]
    )
    assert parse_cpu_actions(invalidates, None) == CPUActions(
        invalidations=["L6"],
        invalidate_request=True,
        outcomes={("cpu.retain", "applied"): 1, ("cpu.invalidate", "applied"): 2},
    )


def test_parse_uses_the_given_default_ttl() -> None:
    envelope = _env(
        [
            _act("cpu.retain", lease_id="L1"),
            _act("cpu.retain", lease_id="L2", ttl_s=None),
            _act("cpu.retain", lease_id="L3", ttl_s=30),
        ]
    )
    assert parse_cpu_actions(envelope, None, default_ttl_s=60.0) == CPUActions(
        retains={"L1": 60.0, "L2": 60.0, "L3": 30.0},
        outcomes={("cpu.retain", "applied"): 3},
    )


def test_parse_defaults_lease_id_to_session_id() -> None:
    retain = _act("cpu.retain", ttl_s=30)
    assert parse_cpu_actions(_env([retain]), "sess-1") == CPUActions(
        retains={"sess-1": 30.0}, outcomes={("cpu.retain", "applied"): 1}
    )
    assert parse_cpu_actions(_env([_act("cpu.release")]), "sess-1") == CPUActions(
        releases=["sess-1"], outcomes={("cpu.release", "applied"): 1}
    )

    # An explicit lease_id wins over the session.
    explicit = _act("cpu.retain", lease_id="L1", ttl_s=30)
    assert parse_cpu_actions(_env([explicit]), "sess-1") == CPUActions(
        retains={"L1": 30.0}, outcomes={("cpu.retain", "applied"): 1}
    )

    # Nothing to fall back to: the action is skipped.
    assert parse_cpu_actions(_env([retain]), None) == CPUActions(
        outcomes={("cpu.retain", "rejected"): 1}
    )

    # A malformed lease_id is rejected instead of falling back.
    assert parse_cpu_actions(
        _env([_act("cpu.retain", lease_id=123)]), "sess-1"
    ) == CPUActions(outcomes={("cpu.retain", "rejected"): 1})

    # The session satisfies the same bounds as a lease id.
    too_long = "s" * (hints_module.MAX_LEASE_ID_LEN + 1)
    assert parse_cpu_actions(_env([retain]), too_long) == CPUActions(
        outcomes={("cpu.retain", "rejected"): 1}
    )

    # An invalidate still needs an explicit lease_id or scope.
    assert parse_cpu_actions(_env([_act("cpu.invalidate")]), "sess-1") == CPUActions(
        outcomes={("cpu.invalidate", "rejected"): 1}
    )


def test_parse_records_action_outcomes() -> None:
    envelope = _env(
        [
            _act("cpu.retain", lease_id="L1", ttl_s=30),
            _act("cpu.release", lease_id="L2"),
            _act("cpu.invalidate", lease_id="L3"),
            KvHintAction("scope-ok", "cpu.invalidate", "1.0", {"scope": "request"}),
            KvHintAction("scope-bad", "cpu.invalidate", "1.0", {"scope": "all"}),
            _act("cpu.other", lease_id="L5"),
            _act("cpu.retain", lease_id="L6", version="2.0"),
            _act("cpu.retain", "dup", lease_id="L7"),
            _act("cpu.retain", "dup", lease_id="L8"),
            _act("cpu.retain", lease_id="L9", ttl_s=-1),
            _act("cpu.retain", lease_id=123),
            _act("other.retain", lease_id="L11"),
        ]
    )
    actions = parse_cpu_actions(envelope, "sess-1")

    assert actions.invalidate_request is True
    assert actions.outcomes == {
        ("cpu.retain", "applied"): 2,
        ("cpu.release", "applied"): 1,
        ("cpu.invalidate", "applied"): 2,
        ("cpu.retain", "ignored"): 2,
        ("cpu.unknown", "ignored"): 1,
        ("cpu.retain", "rejected"): 2,
        ("cpu.invalidate", "rejected"): 1,
    }
    # A caller-provided type never becomes a metric label.
    assert all(action_type != "cpu.other" for action_type, _ in actions.outcomes)


def test_parse_counts_every_action_of_an_unsupported_protocol_version() -> None:
    envelope = _env(
        [_act("cpu.retain", lease_id="L1"), _act("other.retain", lease_id="L2")],
        "0.2",
    )
    assert parse_cpu_actions(envelope, None).outcomes == {("cpu.retain", "ignored"): 1}


def test_action_outcomes_reach_the_manager_stats(clock: _FakeClock) -> None:
    mgr = CPUOffloadingManager(num_chunks=2)
    _store(mgr, [_key(1)], retain="L1")
    # A rejected action next to the applied one above.
    ctx = _ctx(_act("cpu.retain", lease_id=123))
    mgr.on_new_request(ctx)

    stats = mgr.get_stats()
    assert stats is not None
    reduced = flatten_stats(stats)
    assert (
        reduced[f"{CPUOffloadingMetrics.HINT_ACTIONS}:{('cpu.retain', 'applied')}"] == 1
    )
    assert (
        reduced[f"{CPUOffloadingMetrics.HINT_ACTIONS}:{('cpu.retain', 'rejected')}"]
        == 1
    )

    # The counters are drained once reported.
    stats = mgr.get_stats()
    assert stats is not None
    assert not [
        key
        for key in flatten_stats(stats)
        if key.startswith(CPUOffloadingMetrics.HINT_ACTIONS)
    ]


def _hint_keys(mgr: CPUOffloadingManager) -> dict[tuple[str, ...], int]:
    stats = mgr.get_stats()
    assert stats is not None
    return dict(stats.data["data"].get(CPUOffloadingMetrics.HINT_KEYS, {}))


def test_retain_counts_each_key_per_lease(
    clock: _FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(retention_module, "MAX_LEASES", 2)
    mgr = CPUOffloadingManager(num_chunks=2)
    k1, k2, k3 = _key(1), _key(2), _key(3)
    ctx = _ctx(
        _act("cpu.retain", lease_id="L1"),
        _act("cpu.retain", lease_id="L2"),
    )
    mgr.on_new_request(ctx)
    for key, position in [(k1, 16), (k2, 32), (k3, 48)]:
        out = mgr.prepare_store([key], [position], ctx, trigger=_TRIGGER)
        assert out is not None
        mgr.complete_store(out.keys_to_store, [position], ctx, trigger=_TRIGGER)
    # k3 evicted one earlier key before the request finished, leaving two.
    mgr.on_request_finished(ctx)
    assert _hint_keys(mgr) == {
        ("cpu.retain", "applied"): 4,
        ("cpu.retain", "not_cached"): 2,
    }

    # Refreshing L1 counts only this request's key, not all keys in L1.
    _reuse(mgr, [k3], _act("cpu.retain", lease_id="L1"))
    assert _hint_keys(mgr) == {("cpu.retain", "applied"): 1}

    # A third lease is over the cap, so its key hits lease_limit.
    _reuse(mgr, [k3], _act("cpu.retain", lease_id="L3"))
    assert _hint_keys(mgr) == {("cpu.retain", "lease_limit"): 1}
    # So does a key without a chunk.
    _report(mgr, [_key(4)], _act("cpu.retain", lease_id="L3"))
    assert _hint_keys(mgr) == {("cpu.retain", "lease_limit"): 1}


def test_invalidate_counts_dropped_and_kept_keys(clock: _FakeClock) -> None:
    mgr = CPUOffloadingManager(num_chunks=2)
    k1, k2, k3 = _key(1), _key(2), _key(3)
    _store(mgr, [k1, k2], retain="L1")
    _reuse(mgr, [k2], _act("cpu.retain", lease_id="L2"))
    # Evict k1 while L1 still lists it, and pin k2 in an in-flight load.
    _store(mgr, [k3], retain="L3")
    _reuse(mgr, [k2], _act("cpu.retain", lease_id="L3"))
    mgr.prepare_load([k2], [16], _ctx())
    _hint_keys(mgr)

    # L1 finds evicted k1 (not_cached) and k2 still retained by L2 and L3.
    _send(mgr, _act("cpu.invalidate", lease_id="L1"))
    # L2 + L3 mark in-flight k2 once (applied, then not_cached) and drop k3.
    _send(
        mgr,
        _act("cpu.invalidate", lease_id="L2"),
        _act("cpu.invalidate", lease_id="L3"),
    )
    _store(mgr, [k1], ctx=_ctx(_act("cpu.invalidate", scope="request")))
    assert _hint_keys(mgr) == {
        ("cpu.invalidate", "applied"): 3,
        ("cpu.invalidate", "not_cached"): 2,
        ("cpu.invalidate", "retained"): 1,
    }


@pytest.mark.parametrize("policy", ["lru", "arc"])
def test_retained_evicted_last_and_still_evictable(
    clock: _FakeClock, policy: str
) -> None:
    mgr = CPUOffloadingManager(num_chunks=2, cache_policy=policy)
    k1, k2, k3, k4 = _key(1), _key(2), _key(3), _key(4)
    _store(mgr, [k1], retain="L1")
    _store(mgr, [k2])
    assert _store(mgr, [k3], retain="L2") == [k2]
    # Whole cache retained: stores still succeed by evicting a retained chunk.
    assert _store(mgr, [k4]) == [k1]
    assert mgr.lookup([k4], _ctx())[0] is LookupResult.HIT


def _start_turn(
    mgr: CPUOffloadingManager, keys: list[OffloadKey], *actions: KvHintAction
) -> ReqContext:
    """Run a request that stores keys, up to the point where it would finish."""
    turn = _ctx(*actions)
    mgr.on_new_request(turn)
    positions = positions_for(keys)
    assert mgr.prepare_store(keys, positions, turn, trigger=_TRIGGER) is not None
    mgr.complete_store(keys, positions, turn, trigger=_TRIGGER)
    return turn


@pytest.mark.parametrize("policy", ["lru", "arc"])
def test_unfinished_request_with_retain_keeps_the_chunks_it_stored(
    clock: _FakeClock, policy: str
) -> None:
    mgr = CPUOffloadingManager(num_chunks=3, cache_policy=policy)
    k1, k2, k3, k4 = (_key(n) for n in range(1, 5))
    _store(mgr, [k1], retain="other session")

    turn = _start_turn(mgr, [k2, k3], _act("cpu.retain", lease_id="session"))
    # The turn has no lease yet, but its chunks are the newest ones.
    assert _store(mgr, [k4]) == [k1]

    # A release cancels the retain, and the chunks lose their protection.
    _send(mgr, _act("cpu.release", lease_id="session"))
    assert _gauges(mgr)[CPUOffloadingMetrics.CPU_CACHE_RETAINED_PERC] == 0.0
    mgr.on_request_finished(turn)
    assert _gauges(mgr)[CPUOffloadingMetrics.CPU_CACHE_RETAINED_PERC] == 0.0


def test_unfinished_request_with_retain_keeps_the_chunks_it_reuses(
    clock: _FakeClock,
) -> None:
    mgr = CPUOffloadingManager(num_chunks=2)
    k1, k2, k3 = _key(1), _key(2), _key(3)
    _store(mgr, [k1], retain="session", ttl_s=10.0)
    clock.advance(10.0)
    _store(mgr, [k2], retain="other session")

    # The session's lease has expired when its next turn loads k1.
    turn = _ctx(_act("cpu.retain", lease_id="session", ttl_s=10.0))
    mgr.on_new_request(turn)
    mgr.prepare_load([k1], [16], turn)
    mgr.complete_load([k1], turn)
    assert _store(mgr, [k3]) == [k2]

    mgr.on_request_finished(turn)
    clock.advance(10.0)
    mgr.on_schedule_end(_STEP)
    assert _gauges(mgr)[CPUOffloadingMetrics.CPU_CACHE_RETAINED_PERC] == 0.0


def test_unfinished_request_with_retain_keeps_the_head_that_the_gpu_covers(
    clock: _FakeClock,
) -> None:
    """A head in the GPU cache is neither loaded nor stored, only reported."""
    mgr = CPUOffloadingManager(num_chunks=3)
    k1, k2, k3, k4 = (_key(n) for n in range(1, 5))
    _store(mgr, [k3], retain="other session")
    _store(mgr, [k1, k2])

    turn = _ctx(_act("cpu.retain", lease_id="session"))
    mgr.on_new_request(turn)
    mgr.on_request_keys([k1, k2], [16, 32], turn)
    mgr.prepare_load([k2], [32], turn)
    mgr.complete_load([k2], turn)
    assert _store(mgr, [k4]) == [k3]


def test_unfinished_request_with_retain_keeps_a_chunk_another_request_stored(
    clock: _FakeClock,
) -> None:
    mgr = CPUOffloadingManager(num_chunks=2)
    k1, k2, k3 = _key(1), _key(2), _key(3)
    _store(mgr, [k1], retain="other session")

    turn = _ctx(_act("cpu.retain", lease_id="session", ttl_s=10.0))
    mgr.on_new_request(turn)
    assert mgr.prepare_store([k2], [16], turn, trigger=_TRIGGER) is not None
    mgr.complete_store([k2], [16], turn, trigger=_TRIGGER, success=False)
    # Another request stores the chunk before the turn offers it again, twice.
    _store(mgr, [k2])
    for _ in range(2):
        mgr.prepare_store([k2], [16], turn, trigger=_TRIGGER)
    assert _store(mgr, [k3]) == [k1]

    mgr.on_request_finished(turn)
    clock.advance(10.0)
    mgr.on_schedule_end(_STEP)
    assert _gauges(mgr)[CPUOffloadingMetrics.CPU_CACHE_RETAINED_PERC] == 0.0


def test_unfinished_request_lets_go_of_an_evicted_chunk(clock: _FakeClock) -> None:
    mgr = CPUOffloadingManager(num_chunks=1)
    k1, k2 = _key(1), _key(2)
    _start_turn(mgr, [k1], _act("cpu.retain", lease_id="session"))
    # A retained chunk still makes room when nothing else is left.
    assert _store(mgr, [k2]) == [k1]
    _store(mgr, [k1], retain="other session")

    # The end of the turn's hold does not touch the lease on the new copy.
    _send(mgr, _act("cpu.release", lease_id="session"))
    assert _gauges(mgr)[CPUOffloadingMetrics.CPU_CACHE_RETAINED_PERC] == 1.0


def test_unfinished_request_leaves_the_limit_on_missing_keys(
    clock: _FakeClock,
) -> None:
    mgr = CPUOffloadingManager(num_chunks=2)
    k1, k2, k3, k4 = (_key(n) for n in range(1, 5))
    _start_turn(mgr, [k1], _act("cpu.retain", lease_id="running"))

    turn = _ctx(_act("cpu.retain", lease_id="session"))
    mgr.on_new_request(turn)
    mgr.on_request_keys([k2, k3, k4], positions_for([k2, k3, k4]), turn)
    mgr.on_request_finished(turn)
    # The lease holds as many missing keys as the tier has chunks, so not k4.
    _store(mgr, [k4])
    assert _gauges(mgr)[CPUOffloadingMetrics.CPU_CACHE_RETAINED_PERC] == 0.5


def test_unfinished_request_does_not_keep_the_chunks_it_invalidates(
    clock: _FakeClock,
) -> None:
    mgr = CPUOffloadingManager(num_chunks=2)
    k1, k2, k3 = _key(1), _key(2), _key(3)
    _store(mgr, [k1], retain="other session")
    actions = (
        _act("cpu.retain", lease_id="session"),
        _act("cpu.invalidate", scope="request"),
    )
    turn = _start_turn(mgr, [k2], *actions)
    mgr.prepare_store([k2], [16], turn, trigger=_TRIGGER)
    assert _store(mgr, [k3]) == [k2]


@pytest.mark.parametrize("policy", ["lru", "arc"])
def test_ttl_default_and_clamp(clock: _FakeClock, policy: str) -> None:
    mgr = CPUOffloadingManager(num_chunks=2, cache_policy=policy)
    k1, k2, k3, k4 = _key(1), _key(2), _key(3), _key(4)
    _store(mgr, [k1], retain="L1", ttl_s=10**9)
    _store(mgr, [k2])

    clock.advance(hints_module.MAX_RETENTION_TTL_S - 1)
    mgr.on_schedule_end(_STEP)
    assert _store(mgr, [k3]) == [k2]
    clock.advance(1)
    mgr.on_schedule_end(_STEP)
    assert _store(mgr, [k4]) == [k1]

    # Omitted ttl_s uses the default.
    _store(mgr, [_key(5)], retain="L5")
    clock.advance(hints_module.DEFAULT_RETENTION_TTL_S - 1)
    mgr.on_schedule_end(_STEP)
    assert _store(mgr, [_key(6)]) == [k4]
    clock.advance(1)
    mgr.on_schedule_end(_STEP)
    assert _store(mgr, [_key(7)]) == [_key(5)]


@pytest.mark.parametrize("policy", ["lru", "arc"])
def test_configured_default_ttl(clock: _FakeClock, policy: str) -> None:
    mgr = CPUOffloadingManager(
        num_chunks=2, cache_policy=policy, default_retention_ttl_s=60
    )
    k1, k2 = _key(1), _key(2)
    _store(mgr, [k1], retain="L1")
    _store(mgr, [k2])

    clock.advance(59)
    mgr.on_schedule_end(_STEP)
    assert _store(mgr, [_key(3)]) == [k2]
    clock.advance(1)
    mgr.on_schedule_end(_STEP)
    assert _store(mgr, [_key(4)]) == [k1]


@pytest.mark.parametrize("policy", ["lru", "arc"])
def test_release_applies_in_on_new_request(clock: _FakeClock, policy: str) -> None:
    mgr = CPUOffloadingManager(num_chunks=2, cache_policy=policy)
    k1, k2, k3 = _key(1), _key(2), _key(3)
    _store(mgr, [k1], retain="L1")
    _store(mgr, [k2])

    # The release lands before this request's own prepare_store evicts.
    assert _store(
        mgr, [k3], ctx=_ctx(_act("cpu.release", lease_id="L1")), positions=[16]
    ) == [k1]


@pytest.mark.parametrize("policy", ["lru", "arc"])
def test_retain_and_release_default_to_the_request_session_id(
    clock: _FakeClock, policy: str
) -> None:
    mgr = CPUOffloadingManager(num_chunks=2, cache_policy=policy)
    k1, k2, k3, k4 = _key(1), _key(2), _key(3), _key(4)
    _store(mgr, [k1], ctx=_ctx(_act("cpu.retain"), session_id="sess-1"))
    _store(mgr, [k2])

    # k1 is retained under the session lease, so k2 goes first.
    assert _store(mgr, [k3]) == [k2]

    # A release without a lease_id releases the session lease.
    assert _store(mgr, [k4], ctx=_ctx(_act("cpu.release"), session_id="sess-1")) == [k1]


def test_release_cancels_retain_of_active_request(clock: _FakeClock) -> None:
    mgr = CPUOffloadingManager(num_chunks=2)
    k1, k2, k3 = _key(1), _key(2), _key(3)
    active = _ctx(_act("cpu.retain", lease_id="L1"))
    mgr.on_new_request(active)
    out = mgr.prepare_store([k1], [16], active, trigger=_TRIGGER)
    assert out is not None
    mgr.complete_store(out.keys_to_store, [16], active, trigger=_TRIGGER)

    # Another request releases L1 before `active` finishes.
    _send(mgr, _act("cpu.release", lease_id="L1"))
    mgr.on_request_finished(active)
    _store(mgr, [k2])
    assert _store(mgr, [k3]) == [k1]


def test_released_leases_do_not_disturb_live_expiry(clock: _FakeClock) -> None:
    mgr = CPUOffloadingManager(num_chunks=2)
    k1, k2, k3, k4 = _key(1), _key(2), _key(3), _key(4)
    _store(mgr, [k1], retain="live", ttl_s=10.0)
    _store(mgr, [k2])
    # Enough create/release cycles to compact the expiry heap.
    for i in range(100):
        _reuse(mgr, [k2], _act("cpu.retain", lease_id=f"S{i}"))
        _send(mgr, _act("cpu.release", lease_id=f"S{i}"))
    assert _store(mgr, [k3]) == [k2]
    clock.advance(10.0)
    mgr.on_schedule_end(_STEP)
    assert _store(mgr, [k4]) == [k1]


@pytest.mark.parametrize("policy", ["lru", "arc"])
def test_lease_expires_before_eviction_without_schedule_end(
    clock: _FakeClock, policy: str
) -> None:
    mgr = CPUOffloadingManager(num_chunks=2, cache_policy=policy)
    k1, k2, k3 = _key(1), _key(2), _key(3)
    _store(mgr, [k1], retain="L1", ttl_s=10.0)
    _store(mgr, [k2])
    clock.advance(10.0)
    assert _store(mgr, [k3]) == [k1]


def test_policy_hook_fires_on_edges_and_external_policy_still_evicts(
    clock: _FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    created: list[_ExternalFIFOPolicy] = []

    class _Tracked(_ExternalFIFOPolicy):
        def __init__(self, cache_capacity: int) -> None:
            super().__init__(cache_capacity)
            created.append(self)

    monkeypatch.setitem(CachePolicyFactory._registry, "ext_fifo", lambda: _Tracked)
    mgr = CPUOffloadingManager(num_chunks=2, cache_policy="ext_fifo")
    policy = created[0]
    k1, k2, k3 = _key(1), _key(2), _key(3)

    _store(mgr, [k1], retain="L1", ttl_s=10.0)
    assert policy.retention_events == [(k1, True)]

    # A second lease on k1 (1->2) and releasing the first (2->1) stay silent.
    _reuse(mgr, [k1], _act("cpu.retain", lease_id="L2", ttl_s=20.0))
    _send(mgr, _act("cpu.release", lease_id="L1"))
    assert policy.retention_events == [(k1, True)]

    clock.advance(20.0)
    mgr.on_schedule_end(_STEP)
    assert policy.retention_events == [(k1, True), (k1, False)]

    _store(mgr, [k2], retain="L3")
    assert _store(mgr, [k3]) == [k1]

    # A failed store's lease that expired is swept before the key is re-inserted.
    mgr.reset_cache()
    rf = _ctx(_act("cpu.retain", lease_id="L4", ttl_s=10.0))
    _store(mgr, [k1], ctx=rf, positions=[16], complete=False)
    mgr.complete_store([k1], [16], rf, trigger=_TRIGGER, success=False)
    clock.advance(10.0)
    _store(mgr, [k1])
    assert policy.inserted_retained[-1] == (k1, False)


@pytest.mark.parametrize("policy", ["lru", "arc"])
def test_refresh_adds_new_keys_and_never_shortens_ttl(
    clock: _FakeClock, policy: str
) -> None:
    mgr = CPUOffloadingManager(num_chunks=3, cache_policy=policy)
    k1, k2, k3, k4 = _key(1), _key(2), _key(3), _key(4)
    _store(mgr, [k1], retain="sess", ttl_s=100.0)

    # Turn 2 reuses k1, adds k2 and asks for an earlier deadline (60 < 100).
    clock.advance(10.0)
    t2 = _ctx(_act("cpu.retain", lease_id="sess", ttl_s=50.0))
    mgr.on_new_request(t2)
    mgr.prepare_load([k1], [16], t2)
    mgr.complete_load([k1], t2)
    out = mgr.prepare_store([k2], [32], t2, trigger=_TRIGGER)
    assert out is not None
    mgr.complete_store(out.keys_to_store, [32], t2, trigger=_TRIGGER)
    mgr.on_request_finished(t2)

    _store(mgr, [k3])
    clock.advance(70.0)
    mgr.on_schedule_end(_STEP)
    assert _store(mgr, [k4]) == [k3]


def test_repeated_refresh_keeps_lease_past_first_deadline(clock: _FakeClock) -> None:
    mgr = CPUOffloadingManager(num_chunks=2)
    k1, k2, k3, k4 = _key(1), _key(2), _key(3), _key(4)
    _store(mgr, [k1], retain="sess", ttl_s=10.0)
    _store(mgr, [k2])
    # Enough refreshes to compact the expiry heap.
    for _ in range(120):
        clock.advance(1.0)
        _send(mgr, _act("cpu.retain", "same-id", lease_id="sess", ttl_s=100.0))
    mgr.on_schedule_end(_STEP)
    assert _store(mgr, [k3]) == [k2]
    clock.advance(100.0)
    mgr.on_schedule_end(_STEP)
    assert _store(mgr, [k4]) == [k1]


@pytest.mark.parametrize("policy", ["lru", "arc"])
def test_restored_key_is_retained_while_lease_is_live(
    clock: _FakeClock, policy: str
) -> None:
    mgr = CPUOffloadingManager(num_chunks=2, cache_policy=policy)
    k1, k2, k3, k4 = _key(1), _key(2), _key(3), _key(4)
    _store(mgr, [k1], retain="L1", ttl_s=60.0)
    _store(mgr, [k2], retain="L2", ttl_s=60.0)
    assert _store(mgr, [k3], retain="L3", ttl_s=60.0) == [k1]
    _send(mgr, _act("cpu.release", lease_id="L2"), _act("cpu.release", lease_id="L3"))

    clock.advance(10.0)
    _store(mgr, [k1])
    assert _store(mgr, [k4]) == [k3]
    # k1 is now the oldest chunk, but L1 retains it again.
    assert _store(mgr, [_key(5)]) == [k4]


@pytest.mark.parametrize("policy", ["lru", "arc"])
def test_refresh_keeps_keys_evicted_since_last_grant(
    clock: _FakeClock, policy: str
) -> None:
    mgr = CPUOffloadingManager(num_chunks=2, cache_policy=policy)
    k1, k2, k3, k4 = _key(1), _key(2), _key(3), _key(4)
    _store(mgr, [k1], retain="L1")
    _store(mgr, [k2], retain="L2")
    assert _store(mgr, [k3]) == [k1]
    _send(mgr, _act("cpu.retain", lease_id="L1"))
    assert _store(mgr, [k1]) == [k3]
    # L1 retains k1 again, so the older k2 goes first.
    assert _store(mgr, [k4]) == [k2]


def _report(
    mgr: CPUOffloadingManager, keys: list[OffloadKey], *actions: KvHintAction
) -> None:
    """Run one request whose keys the tier neither stores nor loads."""
    ctx = _ctx(*actions)
    mgr.on_new_request(ctx)
    mgr.on_request_keys(keys, positions_for(keys), ctx)
    mgr.on_request_finished(ctx)


@pytest.mark.parametrize("policy", ["lru", "arc"])
def test_lease_retains_a_chunk_stored_after_its_request(
    clock: _FakeClock, policy: str
) -> None:
    mgr = CPUOffloadingManager(num_chunks=2, cache_policy=policy)
    k1, k2, k3, k4 = _key(1), _key(2), _key(3), _key(4)
    _report(mgr, [k1], _act("cpu.retain", lease_id="L1", ttl_s=60.0))
    assert _hint_keys(mgr) == {("cpu.retain", "not_cached"): 1}

    _store(mgr, [k1])
    _store(mgr, [k2])
    # k1 is the oldest chunk, but L1 retains it.
    assert _store(mgr, [k3]) == [k2]
    clock.advance(60.0)
    mgr.on_schedule_end(_STEP)
    assert _store(mgr, [k4]) == [k1]


def test_lease_covers_a_first_turn_below_the_store_threshold(
    clock: _FakeClock,
) -> None:
    mgr = CPUOffloadingManager(num_chunks=2, store_threshold=2)
    k1, k2 = _key(1), _key(2)
    first = _ctx(_act("cpu.retain", lease_id="L1"))
    mgr.on_new_request(first)
    mgr.on_request_keys([k1, k2], [16, 32], first)
    out = mgr.prepare_store([k1, k2], [16, 32], first, trigger=_TRIGGER)
    assert out is not None and not out.keys_to_store
    mgr.on_request_finished(first)
    assert _retained(mgr) == 0

    # The next turn brings the chunks again and carries no hint.
    _store(mgr, [k1, k2])
    assert _retained(mgr) == 2


def test_refresh_keeps_missing_keys_of_other_requests(clock: _FakeClock) -> None:
    mgr = CPUOffloadingManager(num_chunks=2)
    k1, k2, k3 = _key(1), _key(2), _key(3)
    _report(mgr, [k1], _act("cpu.retain", lease_id="L1"))
    # Another request of the lease finishes before k1 is stored.
    _report(mgr, [k2], _act("cpu.retain", lease_id="L1"))
    _store(mgr, [k1])
    _store(mgr, [k3])
    # k1 is older than k3, but L1 retains it.
    assert _store(mgr, [_key(4)]) == [k3]


def test_leases_track_missing_chunks_up_to_the_size_of_the_cache(
    clock: _FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(retention_module, "MAX_LEASES", 3)
    mgr = CPUOffloadingManager(num_chunks=2)
    k1, k2, k3, k4 = _key(1), _key(2), _key(3), _key(4)
    # L1 has no room for k3, the end of its prompt.
    _report(mgr, [k1, k2, k3], _act("cpu.retain", lease_id="L1"))
    # L2 has none for k4, but k2 is tracked already.
    _report(mgr, [k4, k2], _act("cpu.retain", lease_id="L2"))
    # L3 has none at all, so it takes no lease slot from L4.
    _report(mgr, [k4], _act("cpu.retain", lease_id="L3"))
    _report(mgr, [k1], _act("cpu.retain", lease_id="L4"))
    assert _hint_keys(mgr) == {("cpu.retain", "not_cached"): 7}
    _send(mgr, _act("cpu.release", lease_id="L1"))

    _store(mgr, [k3, k4])
    assert _retained(mgr) == 0
    _store(mgr, [k1, k2])
    assert _retained(mgr) == 2


def test_missing_chunk_limit_goes_to_the_head_of_every_group(
    clock: _FakeClock,
) -> None:
    mgr = CPUOffloadingManager(num_chunks=2)
    # Keys are reported one group after the other.
    keys = [make_offload_key(b"k%d" % i, group) for group in (0, 1) for i in (1, 2)]
    req = _ctx(_act("cpu.retain", lease_id="L1"))
    mgr.on_new_request(req)
    mgr.on_request_keys(keys, [16, 32, 16, 32], req)
    mgr.on_request_finished(req)

    _store(mgr, [keys[1], keys[3]])
    assert _retained(mgr) == 0
    _store(mgr, [keys[0], keys[2]])
    assert _retained(mgr) == 2


def test_refreshed_lease_does_not_collect_evicted_keys(
    clock: _FakeClock,
) -> None:
    mgr = CPUOffloadingManager(num_chunks=2)
    for i in range(10):
        _store(mgr, [_key(i)], retain="L1")
    # Two chunks and at most as many missing ones.
    assert len(mgr._retention._key_to_leases) <= 4
    assert _store(mgr, [_key(20)]) == [_key(8)]


def test_refreshed_lease_pruned_empty_releases_max_leases_slot(
    clock: _FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(retention_module, "MAX_LEASES", 2)
    mgr = CPUOffloadingManager(num_chunks=2)
    k1, k2, k3, k4, k5, k6 = (_key(i) for i in range(1, 7))

    _store(mgr, [k1], retain="L1")
    _store(mgr, [k2], retain="L2")
    assert _store(mgr, [k3], retain="L2") == [k1]
    assert set(_store(mgr, [k4, k5])) == {k2, k3}
    # L1 holds {k1} and L2 holds {k2, k3}: 3 missing keys > num_chunks=2.
    # Refreshing L1 prunes k1, leaving room=0 so k6 is not admitted; L1 has no
    # keys left and must not keep occupying a MAX_LEASES slot.
    _report(mgr, [k6], _act("cpu.retain", lease_id="L1", ttl_s=600.0))
    assert "L1" not in mgr._retention._leases

    _report(mgr, [k4], _act("cpu.retain", lease_id="L3"))
    assert _retained(mgr) == 1
    assert ("cpu.retain", "lease_limit") not in _hint_keys(mgr)


def test_refreshed_lease_pruned_empty_clears_has_leases(
    clock: _FakeClock,
) -> None:
    mgr = CPUOffloadingManager(num_chunks=2)
    k1, k2, k3, k4, k5 = (_key(i) for i in range(1, 6))

    _store(mgr, [k1], retain="L1")
    _store(mgr, [k2], retain="L1")
    assert _store(mgr, [k3], retain="L1") == [k1]
    assert set(_store(mgr, [k4, k5])) == {k2, k3}
    # L1 now tracks 3 evicted keys (> num_chunks=2). Refreshing with no new
    # keys prunes all of them and must drop the empty lease.
    _send(mgr, _act("cpu.retain", lease_id="L1", ttl_s=600.0))
    assert not mgr._retention.has_leases
    assert not mgr._retention._leases
    assert not mgr._retention._key_to_leases


def test_ended_lease_does_not_retain_a_late_chunk(clock: _FakeClock) -> None:
    mgr = CPUOffloadingManager(num_chunks=3)
    k1, k2, k3 = _key(1), _key(2), _key(3)
    # Released after its request finished.
    _report(mgr, [k1], _act("cpu.retain", lease_id="L1"))
    _send(mgr, _act("cpu.release", lease_id="L1"))
    # Released while its request runs.
    req = _ctx(_act("cpu.retain", lease_id="L2"))
    mgr.on_new_request(req)
    mgr.on_request_keys([k2], [16], req)
    _send(mgr, _act("cpu.release", lease_id="L2"))
    mgr.on_request_finished(req)
    # Expired.
    _report(mgr, [k3], _act("cpu.retain", lease_id="L3", ttl_s=5.0))
    clock.advance(5.0)

    _store(mgr, [k1, k2, k3])
    assert _retained(mgr) == 0
    assert not mgr._retention._pending_retains
    assert not mgr._retention._key_to_leases


def test_shared_envelope_children_each_retain_their_keys(clock: _FakeClock) -> None:
    mgr = CPUOffloadingManager(num_chunks=3)
    k1, k2, k3 = _key(1), _key(2), _key(3)
    _store(mgr, [k1], retain="L1")

    # n>1 sampling: children share one envelope and each applies its release,
    # yet each still retains its own keys.
    envelope = _env(
        [
            _act("cpu.release", "a0", lease_id="S"),
            _act("cpu.retain", "a1", lease_id="S"),
        ]
    )
    children = [ReqContext(f"{i}_parent", kv_hints=envelope) for i in range(2)]
    for child in children:
        mgr.on_new_request(child)
    for child, key in zip(children, (k2, k3)):
        out = mgr.prepare_store([key], [16], child, trigger=_TRIGGER)
        assert out is not None
        mgr.complete_store(out.keys_to_store, [16], child, trigger=_TRIGGER)
        mgr.on_request_finished(child)
    # All three chunks are retained, so the oldest (k1) goes rather than k3.
    assert _store(mgr, [_key(4)]) == [k1]


@pytest.mark.parametrize("policy", ["lru", "arc"])
def test_write_pending_in_flight_load_and_failed_store(
    clock: _FakeClock, policy: str
) -> None:
    mgr = CPUOffloadingManager(num_chunks=2, cache_policy=policy)
    k1, k2, k3 = _key(1), _key(2), _key(3)

    # Finishing while the write is pending still retains the chunk.
    r1 = _ctx(_act("cpu.retain", lease_id="L1", ttl_s=30.0))
    _store(mgr, [k1], ctx=r1, positions=[16], complete=False)
    mgr.complete_store([k1], [16], r1, trigger=_TRIGGER, success=True)
    _store(mgr, [k2])
    assert _store(mgr, [k3]) == [k2]

    # Releasing during a load clears retention once the load ends.
    loader = _ctx()
    mgr.prepare_load([k1], [16], loader)
    _send(mgr, _act("cpu.release", lease_id="L1"))
    mgr.complete_load([k1], loader)
    # Make k1 older again so only a lingering lease could protect it.
    _reuse(mgr, [k3])
    assert _store(mgr, [_key(4)]) == [k1]


@pytest.mark.parametrize("policy", ["lru", "arc"])
def test_retain_covers_a_key_pending_when_offered(
    clock: _FakeClock, policy: str
) -> None:
    mgr = CPUOffloadingManager(num_chunks=2, cache_policy=policy)
    k1, k2, k3 = _key(1), _key(2), _key(3)
    writer = _ctx()
    mgr.prepare_store([k1], [16], writer, trigger=_TRIGGER)

    _store(mgr, [k1], retain="L1")
    mgr.complete_store([k1], [16], writer, trigger=_TRIGGER)
    _store(mgr, [k2])
    assert _store(mgr, [k3]) == [k2]


def test_retain_covers_reused_keys_and_max_leases(
    clock: _FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(retention_module, "MAX_LEASES", 1)
    mgr = CPUOffloadingManager(num_chunks=3)
    k1, k2, k3, k4, k5 = (_key(i) for i in range(1, 6))
    _store(mgr, [k1])
    # A retain with no resident keys creates no lease, so L1 below fits the cap.
    _send(mgr, _act("cpu.retain", lease_id="L0"))

    # A request that only loads k1 from CPU still retains it.
    _reuse(mgr, [k1], _act("cpu.retain", lease_id="L1"))
    _store(mgr, [k2])
    _store(mgr, [k3])
    assert _store(mgr, [k4]) == [k2]

    # A second lease is rejected at the cap, so k5 is not retained.
    assert _store(mgr, [k5], retain="L2") == [k3]
    assert _store(mgr, [_key(6)]) == [k4]
    assert _store(mgr, [_key(7)]) == [k5]


def test_reset_cache_drops_leases_and_pending_retains(clock: _FakeClock) -> None:
    mgr = CPUOffloadingManager(num_chunks=2)
    k1, k2, k3 = _key(1), _key(2), _key(3)
    _store(mgr, [k1], retain="L1")
    active = _ctx(_act("cpu.retain", lease_id="L2"))
    mgr.on_new_request(active)
    mgr.reset_cache()

    # Neither re-storing k1 (L1) nor `active` storing k2 (L2) retains anything.
    _store(mgr, [k1])
    out = mgr.prepare_store([k2], [16], active, trigger=_TRIGGER)
    assert out is not None
    mgr.complete_store(out.keys_to_store, [16], active, trigger=_TRIGGER)
    mgr.on_request_finished(active)
    assert _store(mgr, [k3]) == [k1]
    assert _store(mgr, [_key(4)]) == [k2]


# --- retained / hint-free gauges -------------------------------------------


def _retained(mgr: CPUOffloadingManager) -> int:
    return mgr._retention.resident_retained


def _gauges(mgr: CPUOffloadingManager) -> dict[str, int | float]:
    stats = mgr.get_stats()
    assert stats is not None
    return flatten_stats(stats)


def _resident_perc(mgr: CPUOffloadingManager) -> float:
    return (mgr._num_allocated_chunks - len(mgr._free_list)) / mgr._num_chunks


def _assert_split(mgr: CPUOffloadingManager) -> None:
    """Both gauges describe the same pool: retained KV inside resident KV."""
    gauges = _gauges(mgr)
    retained = gauges[CPUOffloadingMetrics.CPU_CACHE_RETAINED_PERC]
    resident = gauges[CPUOffloadingMetrics.CPU_CACHE_RESIDENT_PERC]
    assert resident == pytest.approx(_resident_perc(mgr))
    assert retained == pytest.approx(_retained(mgr) / mgr._num_chunks)
    assert retained <= resident


def test_retained_gauge_tracks_grant_evict_restore(clock: _FakeClock) -> None:
    mgr = CPUOffloadingManager(num_chunks=2)
    k1, k2, k3 = _key(1), _key(2), _key(3)
    _store(mgr, [k1], retain="L1")
    _store(mgr, [k2], retain="L2")
    assert _retained(mgr) == 2
    _assert_split(mgr)

    # The cache is full and fully retained, so the next store evicts a retained
    # chunk: the gauge must not keep counting a chunk that left the cache.
    assert _store(mgr, [k3]) == [k1]
    assert _retained(mgr) == 1
    _assert_split(mgr)

    # L1 still names k1, so re-storing it makes the chunk retained again while
    # the eviction takes the unretained k3.
    assert _store(mgr, [k1]) == [k3]
    assert _retained(mgr) == 2
    _assert_split(mgr)


@pytest.mark.parametrize("policy", ["lru", "arc"])
def test_retained_gauge_clears_on_release_and_expiry(
    clock: _FakeClock, policy: str
) -> None:
    mgr = CPUOffloadingManager(num_chunks=4, cache_policy=policy)
    k1, k2 = _key(1), _key(2)
    _store(mgr, [k1, k2], retain="L1")
    assert _retained(mgr) == 2
    _assert_split(mgr)

    _send(mgr, _act("cpu.release", lease_id="L1"))
    assert _retained(mgr) == 0
    _assert_split(mgr)

    _store(mgr, [k1], retain="L2", ttl_s=10.0)
    assert _retained(mgr) == 1
    clock.advance(11.0)
    mgr.on_schedule_end(_STEP)
    assert _retained(mgr) == 0
    _assert_split(mgr)


def test_retained_gauge_counts_a_chunk_once_under_two_leases(
    clock: _FakeClock,
) -> None:
    mgr = CPUOffloadingManager(num_chunks=4)
    k1, k2 = _key(1), _key(2)
    _store(mgr, [k1, k2], retain="L1")
    assert _retained(mgr) == 2

    # A second lease over a chunk that already carries one raises lease_cnt but
    # must not count the chunk twice.
    _reuse(mgr, [k1], _act("cpu.retain", lease_id="L2"))
    assert mgr._retention._key_to_leases[k1] == {"L1", "L2"}
    assert _retained(mgr) == 2
    _assert_split(mgr)

    # Dropping L1 leaves only L2's chunk counted: k2 had no other lease.
    _send(mgr, _act("cpu.release", lease_id="L1"))
    assert _retained(mgr) == 1
    _assert_split(mgr)
    _send(mgr, _act("cpu.release", lease_id="L2"))
    assert _retained(mgr) == 0
    _assert_split(mgr)


def test_retained_gauge_resets_with_the_cache() -> None:
    mgr = CPUOffloadingManager(num_chunks=2)
    _store(mgr, [_key(1)], retain="L1")
    assert _retained(mgr) == 1
    mgr.reset_cache()
    assert _retained(mgr) == 0
    assert _gauges(mgr)[CPUOffloadingMetrics.CPU_CACHE_RETAINED_PERC] == 0.0


def test_resident_gauge_measures_resident_kv_not_transfers(
    clock: _FakeClock,
) -> None:
    """The two gauges must cover the whole resident set, not chunks in flight.

    `CPU_CACHE_USAGE_PERC` subtracts evictable chunks, so a retained chunk that
    nobody is reading is invisible to it. Here one retained chunk is ready and
    one chunk is write-pending: half the pool holds KV, while `usage` reports a
    quarter because only the pending one counts as in flight.
    """
    mgr = CPUOffloadingManager(num_chunks=4)
    _store(mgr, [_key(1)], retain="L1")
    _store(mgr, [_key(2)], complete=False)
    assert mgr._num_evictable_cache_chunks == 1
    assert mgr._retention.resident_retained == 1

    gauges = _gauges(mgr)
    assert gauges[CPUOffloadingMetrics.CPU_CACHE_USAGE_PERC] == pytest.approx(1 / 4)
    assert gauges[CPUOffloadingMetrics.CPU_CACHE_RETAINED_PERC] == pytest.approx(1 / 4)
    assert gauges[CPUOffloadingMetrics.CPU_CACHE_RESIDENT_PERC] == pytest.approx(1 / 2)
    _assert_split(mgr)


def test_retained_above_resident_fails_the_stats_assertion() -> None:
    """A retained key with no resident chunk behind it is a bookkeeping bug.

    Retained keys are a subset of the resident chunks, so the invariant is
    cheap to check and must fail loudly rather than report a share that no
    chunk backs.
    """
    mgr = CPUOffloadingManager(num_chunks=4)
    _store(mgr, [_key(1)], retain="L1")
    mgr._retention._set_resident_slots(_key(9), 1)

    with pytest.raises(AssertionError):
        mgr.get_stats()


def test_quarantine_store_clears_retained_and_excludes_from_stats() -> None:
    mgr = CPUOffloadingManager(num_chunks=4)
    k1 = _key(1)
    _store(mgr, [k1], retain="L1", complete=False)
    assert _retained(mgr) == 1

    transfer = CompletedTransfer(
        [k1], [16], _ctx(), trigger=_TRIGGER, success=False, fatal=True
    )
    result = mgr.on_step_end(StepEndContext([transfer]))
    assert result.stats is not None
    gauges = flatten_stats(result.stats)
    assert _retained(mgr) == 0
    assert gauges[CPUOffloadingMetrics.CPU_CACHE_USAGE_PERC] == 0.0
    assert gauges[CPUOffloadingMetrics.CPU_CACHE_READ_USAGE_PERC] == 0.0
    assert gauges[CPUOffloadingMetrics.CPU_CACHE_RETAINED_PERC] == 0.0
    assert gauges[CPUOffloadingMetrics.CPU_CACHE_RESIDENT_PERC] == 0.0


def _removed(mgr: CPUOffloadingManager) -> list[list[OffloadKey]]:
    return [list(event.keys) for event in mgr.take_events() if event.removed]


@pytest.mark.parametrize("policy", ["lru", "arc"])
def test_invalidate_lease_frees_its_idle_chunks(clock: _FakeClock, policy: str) -> None:
    mgr = CPUOffloadingManager(num_chunks=2, cache_policy=policy, enable_events=True)
    k1, k2 = _key(1), _key(2)
    _store(mgr, [k1], retain="L1")
    _store(mgr, [k2])
    _removed(mgr)

    _send(mgr, _act("cpu.invalidate", lease_id="L1"))
    assert mgr.lookup([k1], _ctx())[0] is LookupResult.MISS
    assert _removed(mgr) == [[k1]]
    # One free chunk plus evictable k2: two of three new keys fit.
    assert _store(mgr, [_key(3), _key(4), _key(5)]) == [k2]


@pytest.mark.parametrize("policy", ["lru", "arc"])
def test_invalidate_keeps_keys_another_lease_retains(
    clock: _FakeClock, policy: str
) -> None:
    mgr = CPUOffloadingManager(num_chunks=2, cache_policy=policy)
    k1, k2 = _key(1), _key(2)
    _store(mgr, [k1, k2], retain="L1")
    _reuse(mgr, [k1], _act("cpu.retain", lease_id="L2"))

    _send(mgr, _act("cpu.invalidate", lease_id="L1"))
    assert mgr.lookup([k1], _ctx())[0] is LookupResult.HIT
    assert mgr.lookup([k2], _ctx())[0] is LookupResult.MISS


@pytest.mark.parametrize("policy", ["lru", "arc"])
def test_invalidate_removes_a_loading_chunk_when_its_load_completes(
    clock: _FakeClock, policy: str
) -> None:
    mgr = CPUOffloadingManager(num_chunks=2, cache_policy=policy, enable_events=True)
    k1, k2 = _key(1), _key(2)
    _store(mgr, [k1], retain="L1")
    _store(mgr, [k2])
    loader = _ctx()
    mgr.on_new_request(loader)
    mgr.prepare_load([k1], [16], loader)
    _removed(mgr)

    _send(mgr, _act("cpu.invalidate", lease_id="L1"))
    assert mgr.lookup([k1], _ctx())[0] is LookupResult.MISS
    assert _removed(mgr) == []
    mgr.complete_load([k1], loader)
    assert _removed(mgr) == [[k1]]
    assert _store(mgr, [_key(3), _key(4), _key(5)]) == [k2]


@pytest.mark.parametrize("policy", ["lru", "arc"])
def test_request_invalidate_drops_only_the_keys_it_stored(
    clock: _FakeClock, policy: str
) -> None:
    mgr = CPUOffloadingManager(num_chunks=3, cache_policy=policy)
    k1, k2, k3 = _key(1), _key(2), _key(3)
    _store(mgr, [k1])
    req = _ctx(_act("cpu.invalidate", scope="request"))
    mgr.on_new_request(req)
    mgr.prepare_load([k1], [16], req)
    mgr.complete_load([k1], req)
    out = mgr.prepare_store([k2, k3], [32, 48], req, trigger=_TRIGGER)
    assert out is not None
    assert mgr.complete_store([k2], [32], req, trigger=_TRIGGER) == []
    # k3 is still being written when the request finishes.
    mgr.on_request_finished(req)
    # The store completion reports k3 as dropped.
    assert mgr.complete_store([k3], [48], req, trigger=_TRIGGER) == [k3]
    stats = mgr.get_stats()
    assert stats is not None
    # Only k2 was ready when it was dropped.
    lifetimes = stats.data["data"][CPUOffloadingMetrics.CPU_CHUNK_LIFETIME]
    assert len(lifetimes[("invalidation",)]) == 1

    assert [mgr.lookup([k], _ctx())[0] for k in (k1, k2, k3)] == [
        LookupResult.HIT,
        LookupResult.MISS,
        LookupResult.MISS,
    ]
    # Both dropped chunks are free: three new keys fit by evicting only k1.
    assert _store(mgr, [_key(4), _key(5), _key(6)]) == [k1]


@pytest.mark.parametrize("policy", ["lru", "arc"])
@pytest.mark.parametrize("pending", [False, True])
def test_request_invalidate_preserves_another_requests_store(
    policy: str, pending: bool
) -> None:
    mgr = CPUOffloadingManager(num_chunks=1, cache_policy=policy)
    key = _key(1)
    req = _ctx(_act("cpu.invalidate", scope="request"))
    mgr.on_new_request(req)
    assert mgr.prepare_store([key], [16], req, trigger=_TRIGGER) is not None
    mgr.complete_store([key], [16], req, trigger=_TRIGGER)
    assert _store(mgr, [_key(2)]) == [key]

    other = _ctx()
    _store(mgr, [key], ctx=other, positions=[16], complete=not pending)
    mgr.on_request_finished(req)

    if pending:
        assert mgr.complete_store([key], [16], other, trigger=_TRIGGER) == []
    assert mgr.lookup([key], _ctx())[0] is LookupResult.HIT
    assert _hint_keys(mgr) == {("cpu.invalidate", "not_cached"): 1}


def test_request_invalidate_survives_reset_cache() -> None:
    mgr = CPUOffloadingManager(num_chunks=3)
    k1, k2, k3 = _key(1), _key(2), _key(3)

    # One request stores before reset; another has no stores (and no counted keys).
    stored_before = _ctx(_act("cpu.invalidate", scope="request"))
    idle_before = _ctx(_act("cpu.invalidate", scope="request"))
    mgr.on_new_request(stored_before)
    mgr.on_new_request(idle_before)
    out = mgr.prepare_store([k1], [16], stored_before, trigger=_TRIGGER)
    assert out is not None
    mgr.complete_store(out.keys_to_store, [16], stored_before, trigger=_TRIGGER)

    mgr.reset_cache()
    # A second reset must keep the state the first one rebuilt.
    mgr.reset_cache()

    # k1 restored by another request must not be invalidated by stored_before.
    _store(mgr, [k1])
    for req, key, pos in ((stored_before, k2, 32), (idle_before, k3, 16)):
        out = mgr.prepare_store([key], [pos], req, trigger=_TRIGGER)
        assert out is not None and out.keys_to_store == [key]
        mgr.complete_store(out.keys_to_store, [pos], req, trigger=_TRIGGER)
        mgr.on_request_finished(req)

    assert mgr.lookup([k1], _ctx())[0] is LookupResult.HIT
    assert mgr.lookup([k2], _ctx())[0] is LookupResult.MISS
    assert mgr.lookup([k3], _ctx())[0] is LookupResult.MISS


def test_only_a_request_scoped_invalidate_records_stored_keys(
    clock: _FakeClock,
) -> None:
    mgr = CPUOffloadingManager(num_chunks=2)
    k1, k2 = _key(1), _key(2)
    plain = _ctx(_act("cpu.retain", lease_id="L1"))
    scoped = _ctx(_act("cpu.invalidate", scope="request"))
    for req, key in ((plain, k1), (scoped, k2)):
        mgr.on_new_request(req)
        assert mgr.prepare_store([key], [16], req, trigger=_TRIGGER) is not None
    assert mgr._request_accesses[plain.req_id].stored_chunks is None
    stored = mgr._request_accesses[scoped.req_id].stored_chunks
    assert stored is not None and stored.keys() == {k2}


def test_retain_skips_the_keys_a_request_invalidates(clock: _FakeClock) -> None:
    mgr = CPUOffloadingManager(num_chunks=2)
    k1, k2, k3 = _key(1), _key(2), _key(3)
    _store(mgr, [k1])
    req = _ctx(
        _act("cpu.retain", lease_id="L1"),
        _act("cpu.invalidate", scope="request"),
    )
    mgr.on_new_request(req)
    mgr.prepare_load([k1], [16], req)
    mgr.complete_load([k1], req)
    out = mgr.prepare_store([k2], [32], req, trigger=_TRIGGER)
    assert out is not None
    mgr.complete_store(out.keys_to_store, [32], req, trigger=_TRIGGER)
    mgr.on_request_finished(req)

    # L1 retains the reused k1 but not k2, even once k2 is stored again.
    _store(mgr, [k2])
    assert _store(mgr, [k3]) == [k2]


def test_retain_skips_unstored_keys_of_a_request_that_invalidates(
    clock: _FakeClock,
) -> None:
    mgr = CPUOffloadingManager(num_chunks=2)
    k1, k2 = _key(1), _key(2)
    _store(mgr, [k1])
    _report(
        mgr,
        [k1, k2],
        _act("cpu.retain", lease_id="L1"),
        _act("cpu.invalidate", scope="request"),
    )
    _store(mgr, [k2])
    # L1 covers the cached prefix of the request, not the newer chunk it added.
    assert _store(mgr, [_key(3)]) == [k2]


def test_invalidate_ignores_an_expired_lease(clock: _FakeClock) -> None:
    mgr = CPUOffloadingManager(num_chunks=2)
    k1 = _key(1)
    _store(mgr, [k1], retain="L1", ttl_s=10.0)
    clock.advance(10.0)
    # No on_schedule_end has swept L1 yet.
    _send(mgr, _act("cpu.invalidate", lease_id="L1"))
    assert mgr.lookup([k1], _ctx())[0] is LookupResult.HIT


def test_request_invalidate_ignores_an_expired_lease(clock: _FakeClock) -> None:
    mgr = CPUOffloadingManager(num_chunks=1)
    k1, k2 = _key(1), _key(2)
    _store(mgr, [k1], retain="L1", ttl_s=10.0)
    _store(mgr, [k2])  # evicts k1, which L1 still lists
    req = _ctx(_act("cpu.invalidate", scope="request"))
    mgr.on_new_request(req)
    out = mgr.prepare_store([k1], [16], req, trigger=_TRIGGER)
    assert out is not None
    mgr.complete_store(out.keys_to_store, [16], req, trigger=_TRIGGER)
    clock.advance(10.0)
    # No on_schedule_end has swept L1 yet.
    mgr.on_request_finished(req)
    assert mgr.lookup([k1], _ctx())[0] is LookupResult.MISS


def test_invalidated_loading_chunk_is_not_retained_when_offered(
    clock: _FakeClock,
) -> None:
    mgr = CPUOffloadingManager(num_chunks=2)
    k1, k2, k3 = _key(1), _key(2), _key(3)
    _store(mgr, [k1], retain="L1")
    loader = _ctx()
    mgr.on_new_request(loader)
    mgr.prepare_load([k1], [16], loader)
    _send(mgr, _act("cpu.invalidate", lease_id="L1"))
    _store(mgr, [k1], retain="L2")
    mgr.complete_load([k1], loader)

    # L2 does not cover k1, so a new k1 is still the LRU victim.
    _store(mgr, [k1])
    _store(mgr, [k2])
    assert _store(mgr, [k3]) == [k1]


@pytest.mark.parametrize("policy", ["lru", "arc"])
def test_invalidated_loading_chunk_is_not_retained_on_finish(
    clock: _FakeClock, policy: str
) -> None:
    mgr = CPUOffloadingManager(num_chunks=2, cache_policy=policy)
    k1, k2, k3 = _key(1), _key(2), _key(3)
    _store(mgr, [k1], retain="L1")

    holder = _ctx()
    retainer = _ctx(_act("cpu.retain", lease_id="L2"))
    mgr.on_new_request(holder)
    mgr.prepare_load([k1], [16], holder)
    mgr.on_new_request(retainer)
    mgr.prepare_load([k1], [16], retainer)
    mgr.complete_load([k1], retainer)

    _send(mgr, _act("cpu.invalidate", lease_id="L1"))
    # retainer finishes while holder still keeps the invalidated chunk in cache.
    mgr.on_request_finished(retainer)
    assert _gauges(mgr)[CPUOffloadingMetrics.CPU_CACHE_RETAINED_PERC] == 0.0

    mgr.complete_load([k1], holder)
    mgr.on_request_finished(holder)

    # L2 must not cover k1, so a re-stored k1 stays unretained and evicts first.
    _store(mgr, [k1])
    _store(mgr, [k2])
    assert _store(mgr, [k3]) == [k1]


def test_invalidated_write_pending_chunk_is_not_retained_on_finish(
    clock: _FakeClock,
) -> None:
    mgr = CPUOffloadingManager(num_chunks=2)
    k1, k2, k3 = _key(1), _key(2), _key(3)
    _store(mgr, [k1], retain="L1")
    assert _store(mgr, [k2, k3]) == [k1]  # evicts k1 while L1 still tracks it

    writer = _ctx(_act("cpu.retain", lease_id="L2"))
    mgr.on_new_request(writer)
    out = mgr.prepare_store([k1], [16], writer, trigger=_TRIGGER)
    assert out is not None and out.keys_to_store == [k1]

    _send(mgr, _act("cpu.invalidate", lease_id="L1"))
    # writer finishes before its now-invalidated store completes.
    mgr.on_request_finished(writer)
    assert _gauges(mgr)[CPUOffloadingMetrics.CPU_CACHE_RETAINED_PERC] == 0.0

    assert mgr.complete_store(out.keys_to_store, [16], writer, trigger=_TRIGGER) == [k1]

    _store(mgr, [k1])
    _store(mgr, [k2])
    assert _store(mgr, [k3]) == [k1]


@pytest.mark.parametrize("policy", ["lru", "arc"])
def test_mixed_keys_retain_and_invalidate_all_rank_slots(policy):
    mgr = CPUOffloadingManager(
        5, cache_policy=policy, group_slot_layouts=slot_layouts({0: 1, 1: 4})
    )
    replica = _key(1)
    split = make_offload_key(b"split", 1)
    _store(mgr, [replica, split], retain="L1")
    gauges = _gauges(mgr)
    assert gauges[CPUOffloadingMetrics.CPU_CACHE_RETAINED_PERC] == 1
    assert gauges[CPUOffloadingMetrics.CPU_CACHE_RESIDENT_PERC] == 1
    ctx = _ctx()
    mgr.prepare_load([split], [16], ctx)
    assert _gauges(mgr)[
        CPUOffloadingMetrics.CPU_CACHE_READ_USAGE_PERC
    ] == pytest.approx(4 / 5)
    _send(mgr, _act("cpu.invalidate", lease_id="L1"))
    assert mgr.lookup([replica], ctx)[0] is LookupResult.MISS
    assert mgr.lookup([split], ctx)[0] is LookupResult.MISS
    assert mgr.get_num_available_chunks() == 1
    mgr.complete_load([split], ctx)
    assert mgr.get_num_available_chunks() == 5
    gauges = _gauges(mgr)
    assert gauges[CPUOffloadingMetrics.CPU_CACHE_RETAINED_PERC] == 0
    assert gauges[CPUOffloadingMetrics.CPU_CACHE_RESIDENT_PERC] == 0
