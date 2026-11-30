# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NIXL peer prefix lookup-and-pin: the producer-side PeerPinServer."""

import threading
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import pytest

from tests.v1.core.test_prefix_pin import (
    BLOCK_SIZE,
    NUM_BLOCKS,
    compute_and_free,
    make_manager,
    make_request,
    tokens,
)
from vllm.config import CacheConfig
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import peer_pins
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
    PeerLookupChannel,
    parse_peer_stage_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector import (
    NixlPullConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    LookupPinRequest,
    NixlConnectorMetadata,
    PeerKVIdentity,
    PeerMissReason,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.peer_pins import (
    PEER_PIN_ID_PREFIX,
    PeerPinServer,
    trim_miss_reason,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import (
    kv_lease_extension,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_stage import StagePlan
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import init_none_hash

pytestmark = pytest.mark.cpu_test

COMPAT = "compat-hash"
LEASE = 30.0
USABLE = NUM_BLOCKS - 1


@pytest.fixture(autouse=True)
def _init_hash(monkeypatch):
    init_none_hash(sha256)
    monkeypatch.setenv("PYTHONHASHSEED", "0")


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def make_server(
    manager: KVCacheManager,
    max_fraction: float = 1.0,
    min_free_fraction: float = 0.0,
    hash_algo: str = "sha256",
    clock: Clock | None = None,
    **kwargs,
) -> PeerPinServer:
    server = PeerPinServer(
        manager,
        block_size=BLOCK_SIZE,
        hash_algo=hash_algo,
        lease_duration=LEASE,
        max_pinned_fraction=max_fraction,
        min_free_fraction=min_free_fraction,
        clock=clock or Clock(),
        **kwargs,
    )
    server.set_compatibility_hash(COMPAT)
    return server


def lookup(
    hashes,
    compat: str = COMPAT,
    block_size: int = BLOCK_SIZE,
    hash_algo: str = "sha256",
    lease: float | None = None,
    lookup_id: str | None = None,
    reply_budget_s: float | None = None,
) -> LookupPinRequest:
    return LookupPinRequest(
        block_hashes=list(hashes),
        identity=PeerKVIdentity(compat, block_size, hash_algo),
        lease_duration=lease,
        lookup_id=lookup_id,
        reply_budget_s=reply_budget_s,
    )


def cached_manager(num_blocks: int = 3) -> tuple[KVCacheManager, list[bytes]]:
    manager = make_manager()
    request = make_request("a", tokens(num_blocks))
    compute_and_free(manager, request)
    return manager, list(request.block_hashes)


def step(server: PeerPinServer) -> dict[str, float]:
    """One schedule + process cycle; returns what the schedule shipped."""
    server.on_step_scheduled()
    sends = server.take_new_sends()
    server.on_step_processed()
    return sends


def ship(server: PeerPinServer) -> dict[str, float]:
    """Sync-style steps until the pin ships: the step scheduled after the lookup
    is processed, and the next schedule then ships it (one extra step)."""
    assert step(server) == {}
    sends = step(server)
    assert sends
    return sends


def only_reply(server: PeerPinServer):
    replies = server.take_ready_replies()
    assert len(replies) == 1
    return replies[0]


def test_full_hit_is_held_until_the_fence_async():
    manager, hashes = cached_manager()
    clock = Clock()
    server = make_server(manager, clock=clock)
    free_before = manager.block_pool.get_num_free_blocks()

    server.serve("tok", lookup(hashes, lookup_id="id-1"))

    # Pinned right away, but not exposed and no reply yet.
    assert manager.num_pinned_blocks == 3
    assert manager.block_pool.get_num_free_blocks() == free_before - 3
    assert server.num_pending == 1
    assert server.take_ready_replies() == []

    # Async scheduling: two steps scheduled before either is processed.
    server.on_step_scheduled()
    assert server.take_new_sends() == {}
    server.on_step_scheduled()
    assert server.take_new_sends() == {}
    assert server.take_ready_replies() == []

    # The fence is the first step scheduled after the lookup.
    server.on_step_processed()
    sends = server.take_new_sends()
    assert len(sends) == 1
    ((pin_id, expiry),) = sends.items()
    assert expiry == clock.now + LEASE
    assert server.num_pending == 0 and server.num_shipped == 1

    token, reply = only_reply(server)
    assert token == "tok"
    assert reply.remote_request_id == pin_id
    assert reply.remote_blocks_expiry_time == expiry
    assert reply.remote_lease_extension == kv_lease_extension(int(LEASE))
    assert reply.hit_tokens == 3 * BLOCK_SIZE
    assert reply.miss_reason is PeerMissReason.NONE
    assert reply.lookup_id == "id-1"
    pin = next(iter(manager._pins))
    assert reply.remote_block_ids == pin.get_block_ids()
    assert all(b.ref_cnt == 1 for b in pin.blocks[0])


def test_sync_style_one_step_ships():
    manager, hashes = cached_manager()
    server = make_server(manager)
    server.serve("tok", lookup(hashes))
    ship(server)
    assert only_reply(server)[1].hit_tokens == 3 * BLOCK_SIZE


def test_serve_inside_schedule_waits_for_the_next_step():
    manager, hashes = cached_manager()
    server = make_server(manager)
    server.on_step_scheduled()  # schedule() running; build_connector_meta ran
    server.serve("tok", lookup(hashes))
    server.on_step_processed()  # the step scheduled before the lookup
    assert server.take_new_sends() == {}
    ship(server)


@pytest.mark.parametrize(
    ("budget", "reason"),
    [
        (2.0, PeerMissReason.STAGE_TIMEOUT),
        # An older consumer cannot decode stage_timeout.
        (None, PeerMissReason.PIN_REFUSED),
    ],
)
def test_trim_miss_reason_needs_a_reply_budget(budget, reason):
    assert trim_miss_reason(budget) is reason


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({}, (False, 0.10, 1.5, 10000.0)),
        (
            {
                "peer_stage": True,
                "peer_stage_max_fraction": 0.5,
                "peer_stage_deadline": 2,
                "peer_stage_recompute_tokens_per_s": 0,
            },
            (True, 0.5, 2.0, 0.0),
        ),
        ({"peer_stage_max_fraction": 1.5}, ValueError),
        ({"peer_stage_deadline": 0}, ValueError),
        ({"peer_stage_recompute_tokens_per_s": -1}, ValueError),
    ],
)
def test_peer_stage_knobs(config, expected):
    def extra(key, default):
        return config.get(key, default)

    if expected is ValueError:
        with pytest.raises(ValueError):
            parse_peer_stage_config(extra)
    else:
        assert parse_peer_stage_config(extra) == expected


def test_miss_replies_immediately_and_holds_nothing():
    manager = make_manager()
    server = make_server(manager)
    free_before = manager.block_pool.get_num_free_blocks()
    server.serve(
        "tok", lookup(make_request("x", tokens(2)).block_hashes, lookup_id="id-2")
    )

    _, reply = only_reply(server)
    assert reply.miss_reason is PeerMissReason.NOT_CACHED
    assert reply.lookup_id == "id-2"
    assert reply.hit_tokens == 0
    assert reply.remote_block_ids == []
    assert reply.remote_request_id == ""
    assert reply.remote_blocks_expiry_time is None
    assert server.num_pending == 0
    assert manager.num_pinned_blocks == 0
    assert manager.block_pool.get_num_free_blocks() == free_before
    assert not server.has_pending_work()
    assert step(server) == {}


def test_evicted_miss_reason():
    manager, hashes = cached_manager(2)
    server = make_server(manager)
    # Churn the pool so the cached blocks are evicted.
    for i in range(USABLE):
        compute_and_free(manager, make_request(f"f{i}", tokens(1, start=100 + i)))
    server.serve("tok", lookup(hashes))
    assert only_reply(server)[1].miss_reason is PeerMissReason.EVICTED


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(compat="other"),
        dict(block_size=BLOCK_SIZE * 2),
        dict(hash_algo="xxhash"),
    ],
)
def test_identity_mismatch_refuses_without_pinning(kwargs):
    manager, hashes = cached_manager()
    server = make_server(manager)
    server.serve("tok", lookup(hashes, **kwargs))
    _, reply = only_reply(server)
    assert reply.miss_reason is PeerMissReason.IDENTITY_MISMATCH
    assert reply.hit_tokens == 0 and reply.remote_request_id == ""
    assert manager.num_pinned_blocks == 0
    assert server.num_pending == 0


def test_unknown_compat_hash_refuses():
    manager, hashes = cached_manager()
    server = PeerPinServer(manager, BLOCK_SIZE, "sha256", LEASE, 1.0, 0.0)
    server.serve("tok", lookup(hashes))
    assert only_reply(server)[1].miss_reason is PeerMissReason.IDENTITY_MISMATCH
    assert manager.num_pinned_blocks == 0


@pytest.mark.parametrize("algo", ["xxhash", "xxhash_cbor"])
def test_unseeded_process_hash_refuses(monkeypatch, algo):
    manager, hashes = cached_manager()
    server = make_server(manager, hash_algo=algo)
    monkeypatch.delenv("PYTHONHASHSEED")
    server.serve("tok", lookup(hashes, hash_algo=algo))
    assert only_reply(server)[1].miss_reason is PeerMissReason.IDENTITY_MISMATCH
    assert manager.num_pinned_blocks == 0
    # With a seed the same hashes are acceptable (manager hashes use sha256 here,
    # so this only checks that the identity gate passes).
    monkeypatch.setenv("PYTHONHASHSEED", "1")
    server.serve("tok", lookup(hashes, hash_algo=algo))
    assert server.num_pending == 1


def test_unsupported_layout_maps_to_identity_mismatch():
    manager, hashes = cached_manager()
    manager._supports_prefix_pinning = False
    server = make_server(manager)
    server.serve("tok", lookup(hashes))
    assert only_reply(server)[1].miss_reason is PeerMissReason.IDENTITY_MISMATCH


def test_budget_exhausted_is_pin_refused():
    manager, hashes = cached_manager()
    # 3 of 10 blocks may be pinned.
    server = make_server(manager, max_fraction=0.3)
    server.serve("t1", lookup(hashes))
    assert manager.num_pinned_blocks == 3
    server.serve("t2", lookup(hashes))
    replies = server.take_ready_replies()
    assert [(t, r.miss_reason) for t, r in replies] == [
        ("t2", PeerMissReason.PIN_REFUSED)
    ]
    assert manager.num_pinned_blocks == 3


def test_partial_budget_caps_the_pin():
    manager, hashes = cached_manager(3)
    server = make_server(manager, max_fraction=0.2)  # 2 blocks
    server.serve("tok", lookup(hashes))
    ship(server)
    _, reply = only_reply(server)
    assert reply.hit_tokens == 2 * BLOCK_SIZE
    assert len(reply.remote_block_ids[0]) == 2
    assert reply.miss_reason is PeerMissReason.PIN_REFUSED


def test_min_free_blocks_refuses():
    manager, hashes = cached_manager(3)
    # Pinning 3 free-queue blocks would leave fewer than 10 free.
    server = make_server(manager, min_free_fraction=1.0)
    server.serve("tok", lookup(hashes))
    assert only_reply(server)[1].miss_reason is PeerMissReason.PIN_REFUSED
    assert manager.num_pinned_blocks == 0


def test_on_finished_sending_strips_only_pin_ids_and_releases():
    manager, hashes = cached_manager()
    server = make_server(manager)
    free_before = manager.block_pool.get_num_free_blocks()
    server.serve("tok", lookup(hashes))
    (pin_id,) = ship(server)
    pin = next(iter(manager._pins))
    assert manager.block_pool.get_num_free_blocks() == free_before - 3

    rest = server.on_finished_sending({pin_id, "req-1", "req-2"})

    assert rest == {"req-1", "req-2"}
    assert server.num_shipped == 0
    assert manager.num_pinned_blocks == 0
    assert all(b.ref_cnt == 0 for b in pin.blocks[0])
    assert manager.block_pool.get_num_free_blocks() == free_before


def test_on_finished_sending_returns_a_new_set():
    manager, _ = cached_manager()
    server = make_server(manager)
    ids = {"req-1"}
    out = server.on_finished_sending(ids)
    assert out == ids and out is not ids


def test_only_shipped_pins_are_taken_out():
    manager, _ = cached_manager()
    server = make_server(manager)
    # Only pins this server shipped are taken out; a request whose id merely
    # starts with the prefix still reaches the scheduler.
    stranger = PEER_PIN_ID_PREFIX + "client-chosen-id"
    assert server.on_finished_sending({stranger, "req"}) == {stranger, "req"}


def test_duplicate_finished_sending_is_harmless():
    manager, hashes = cached_manager()
    server = make_server(manager)
    server.serve("tok", lookup(hashes))
    (pin_id,) = ship(server)
    assert server.on_finished_sending({pin_id}) == set()
    assert server.on_finished_sending({pin_id}) == set()
    assert manager.num_pinned_blocks == 0


def test_invalid_blocks_before_ship_revoke_with_a_miss_reply():
    manager, hashes = cached_manager()
    server = make_server(manager)
    server.serve("tok", lookup(hashes, lookup_id="id-3"))
    block_id = next(iter(manager._pins)).get_block_ids()[0][1]

    server.on_invalid_blocks({block_id})

    assert server.num_pending == 0
    assert manager.num_pinned_blocks == 0
    token, reply = only_reply(server)
    assert token == "tok"
    assert reply.miss_reason is PeerMissReason.NOT_CACHED and reply.hit_tokens == 0
    assert reply.lookup_id == "id-3"  # Every reply path echoes the id.
    assert step(server) == {}


def test_invalid_blocks_after_ship_are_kept_and_counted():
    manager, hashes = cached_manager()
    server = make_server(manager)
    server.serve("tok", lookup(hashes))
    (pin_id,) = ship(server)
    block_id = next(iter(manager._pins)).get_block_ids()[0][0]

    server.on_invalid_blocks({block_id})

    assert server.num_revoked_after_reply == 1
    assert server.num_shipped == 1
    assert manager.num_pinned_blocks == 3
    server.on_finished_sending({pin_id})
    assert manager.num_pinned_blocks == 0


def test_invalid_blocks_unrelated_to_pins_are_ignored():
    manager, hashes = cached_manager()
    server = make_server(manager)
    server.serve("tok", lookup(hashes))
    server.on_invalid_blocks({9999})
    assert server.num_pending == 1 and server.num_revoked_after_reply == 0


def test_has_pending_work_transitions():
    manager, hashes = cached_manager()
    server = make_server(manager)
    assert not server.has_pending_work()
    server.serve("tok", lookup(hashes))
    assert server.has_pending_work()  # pending pin
    ship(server)
    assert server.has_pending_work()  # reply ready, not taken
    server.take_ready_replies()
    # A shipped pin keeps the engine stepping: the worker reports its
    # read-done notification or lease expiry only from inside a step.
    assert server.has_pending_work()
    assert server.num_shipped == 1
    (pin_id,) = server._shipped
    assert server.on_finished_sending({pin_id}) == set()
    assert not server.has_pending_work()


def test_miss_reply_keeps_engine_alive_until_taken():
    manager = make_manager()
    server = make_server(manager)
    server.serve("tok", lookup(make_request("x", tokens(1)).block_hashes))
    assert server.has_pending_work()
    server.take_ready_replies()
    assert not server.has_pending_work()


def test_lease_is_capped_at_the_configured_value():
    manager, hashes = cached_manager(1)
    clock = Clock()
    server = make_server(manager, clock=clock)
    server.serve("a", lookup(hashes, lease=5.0))
    server.serve("b", lookup(hashes, lease=500.0))
    server.serve("c", lookup(hashes))
    sends = ship(server)
    leases = sorted(round(e - clock.now) for e in sends.values())
    assert leases == [5, 30, 30]
    by_token = {t: r for t, r in server.take_ready_replies()}
    assert by_token["a"].remote_lease_extension == kv_lease_extension(5)


def test_pin_id_format():
    manager, hashes = cached_manager()
    server = make_server(manager)
    server.serve("a", lookup(hashes))
    server.serve("b", lookup(hashes))
    ids = list(ship(server))
    assert len(set(ids)) == 2
    for pin_id in ids:
        assert pin_id.startswith(PEER_PIN_ID_PREFIX)
        assert ":" not in pin_id and "," not in pin_id


def test_server_enables_evicted_hash_tracking():
    manager = make_manager()
    make_server(manager)
    assert manager.block_pool._max_evicted_hashes == NUM_BLOCKS


def test_other_threads_are_rejected():
    manager, hashes = cached_manager()
    server = make_server(manager)
    server.serve("tok", lookup(hashes))
    errors: list[BaseException] = []

    def run():
        try:
            server.on_step_scheduled()
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    t = threading.Thread(target=run)
    t.start()
    t.join()
    assert len(errors) == 1 and isinstance(errors[0], AssertionError)


# ---------------------------------------------------------------------------
# CPU staging, against a fake PeerStageSource.
# ---------------------------------------------------------------------------


class FakeStageSource:
    """Returns a scripted plan (`flags`: True stages the position, False pins
    it in place; None plans nothing) and records what the server asks."""

    can_stage = True

    def __init__(
        self,
        flags: list[bool] | None,
        staged_bytes: int = 0,
        stop_reason: str = "end",
    ):
        self.flags = flags
        self.staged_bytes = staged_bytes
        self.stop_reason = stop_reason
        self.planned: list[tuple[str, int, list[bool], int]] = []
        self.submitted: list[tuple[StagePlan, list[int]]] = []
        self.abandoned: list[StagePlan] = []
        self.results: dict[str, bool] = {}

    def plan_peer_stage(
        self, stage_id, block_hashes, start_block, gpu_cached, max_staged_blocks
    ):
        self.planned.append(
            (stage_id, start_block, list(gpu_cached), max_staged_blocks)
        )
        if self.flags is None:
            return None
        return StagePlan(
            stage_id, list(self.flags), self.staged_bytes, self.stop_reason
        )

    def submit_peer_stage(self, plan, dst_block_ids):
        self.submitted.append((plan, dst_block_ids))

    def abandon_peer_stage(self, plan):
        self.abandoned.append(plan)

    def take_peer_stage_results(self):
        results, self.results = self.results, {}
        return results


def staged_server(
    flags: list[bool] | None = (True, True),
    num_gpu: int = 3,
    num_total: int = 5,
    **kwargs,
):
    """A server over a manager that caches the first `num_gpu` blocks of a
    `num_total`-block prompt, and a fake source that stages `flags` after them."""
    manager, _ = cached_manager(num_gpu)
    hashes = list(make_request("b", tokens(num_total)).block_hashes)
    source = FakeStageSource(None if flags is None else list(flags))
    clock = Clock()
    kwargs.setdefault("peer_stage", True)
    kwargs.setdefault("peer_stage_max_fraction", 1.0)
    server = make_server(manager, clock=clock, stage_source=source, **kwargs)
    return manager, hashes, source, clock, server


def debug_lines(debug) -> list[str]:
    """The formatted lines of a patched `logger.debug`."""
    return [c.args[0] % c.args[1:] for c in debug.call_args_list]


def test_staged_pin_ships_after_the_fence_and_the_copy():
    manager, hashes, source, clock, server = staged_server()
    assert server.stage_enabled
    free_before = manager.block_pool.get_num_free_blocks()

    with patch.object(peer_pins.logger, "debug") as debug:
        server.serve("tok", lookup(hashes, lookup_id="id-1", reply_budget_s=2.0))
        (pin_id,) = server._pending
        # Planned after the GPU run, with each position's GPU state and the
        # cap on staged blocks (the whole pool of 11 here).
        assert source.planned == [(pin_id, 3, [False, False], NUM_BLOCKS)]
        ((plan, dst_ids),) = source.submitted
        pin = next(iter(manager._pins))
        assert dst_ids == [b.block_id for b in pin.staged] and len(dst_ids) == 2
        assert manager.num_pinned_blocks == 5
        assert manager.block_pool.get_num_free_blocks() == free_before - 5
        assert server.has_pending_work()
        assert server.stats.staged_blocks == 2

        # The fence alone does not ship a pin whose copy is still running.
        assert step(server) == {}
        assert step(server) == {}
        assert server.take_ready_replies() == []

        clock.now += 0.4
        server.on_stage_results({pin_id: True})
        assert pin.staged_written
        sends = step(server)
        assert list(sends) == [pin_id]
    lines = debug_lines(debug)
    assert (
        f"Peer stage submitted: pin={pin_id} staged=2 in_place=0 deadline_s=1.500"
        in lines
    )
    assert f"Peer stage done: pin={pin_id} ok=True seconds=0.400" in lines
    assert f"Peer lookup_pin pinned 5 of 5 blocks as {pin_id}" in lines
    assert list(server.stats.stage_seconds) == pytest.approx([0.4])

    _, reply = only_reply(server)
    assert reply.hit_tokens == 5 * BLOCK_SIZE
    assert reply.miss_reason is PeerMissReason.NONE
    assert reply.remote_block_ids == pin.get_block_ids()
    assert len(reply.remote_block_ids[0]) == 5

    # Staged blocks are ordinary pinned blocks now: read-done frees them all.
    assert server.on_finished_sending({pin_id}) == set()
    assert manager.num_peer_held_blocks == 0
    assert manager.block_pool.get_num_free_blocks() == free_before
    assert not server.has_pending_work()


def mixed_server():
    """GPU, CPU, GPU: positions 0-2 and 4 are cached, 3 is only on CPU."""
    manager = make_manager()
    request = make_request("m", tokens(5))
    compute_and_free(manager, request)
    hashes = list(request.block_hashes)
    cached = manager.block_pool.get_cached_block(hashes[3], [0])
    assert cached is not None
    (hole,) = cached
    manager.block_pool._maybe_evict_cached_block(hole)
    source = FakeStageSource([True, False])
    clock = Clock()
    server = make_server(
        manager,
        clock=clock,
        stage_source=source,
        peer_stage=True,
        peer_stage_max_fraction=1.0,
    )
    return manager, hashes, source, clock, server


def test_mixed_run_pins_the_gpu_tail_in_place():
    manager, hashes, source, clock, server = mixed_server()

    server.serve("tok", lookup(hashes))
    assert source.planned[0][1:3] == (3, [False, True])
    pin = next(iter(manager._pins))
    in_place = manager.block_pool.get_cached_block(hashes[4], [0])[0]
    assert len(pin.staged) == 1 and pin.tail[-1] is in_place
    # The reply ids are not contiguous, and the in-place block was not copied.
    ((_, dst_ids),) = source.submitted
    assert dst_ids == [pin.staged[0].block_id]
    assert pin.get_block_ids()[0][3:] == [dst_ids[0], in_place.block_id]

    server.on_stage_results({next(iter(server._pending)): True})
    ship(server)
    assert only_reply(server)[1].hit_tokens == 5 * BLOCK_SIZE


def test_deadline_trim_of_a_mixed_run_frees_the_in_place_block_at_once():
    manager, hashes, source, clock, server = mixed_server()
    server.serve("tok", lookup(hashes))
    (pin_id,) = server._pending
    pin = next(iter(manager._pins))
    staged, in_place = pin.staged[0], pin.tail[-1]
    assert step(server) == {}

    clock.now += 2.0
    assert list(step(server)) == [pin_id]

    # The GPU block after the cut needs no copy to finish: free now. The staged
    # block waits for its copy's report.
    assert in_place.ref_cnt == 0 and staged.ref_cnt == 1
    assert manager.num_pinned_blocks == 3 and manager.num_draining_blocks == 1
    assert only_reply(server)[1].hit_tokens == 3 * BLOCK_SIZE
    server.on_stage_results({pin_id: True})
    assert staged.ref_cnt == 0 and manager.num_draining_blocks == 0


@pytest.mark.parametrize(
    ("budget", "reason"),
    [
        (2.0, PeerMissReason.STAGE_TIMEOUT),
        (None, PeerMissReason.PIN_REFUSED),
    ],
)
def test_deadline_trims_to_the_gpu_run_and_drains_late(budget, reason):
    manager, hashes, source, clock, server = staged_server(max_fraction=0.5)
    free_before = manager.block_pool.get_num_free_blocks()
    server.serve("tok", lookup(hashes, lookup_id="id-9", reply_budget_s=budget))
    (pin_id,) = server._pending
    assert step(server) == {}

    clock.now += 1.6  # past the 1.5 s deadline
    with patch.object(peer_pins.logger, "debug") as debug:
        sends = step(server)
    # Trimmed and shipped in the same step: the fence had passed.
    assert list(sends) == [pin_id]
    lines = debug_lines(debug)
    assert f"Peer stage trimmed: pin={pin_id} reason=deadline kept_blocks=3" in lines
    assert f"Peer lookup_pin pinned 3 of 5 blocks as {pin_id}" in lines

    _, reply = only_reply(server)
    assert reply.hit_tokens == 3 * BLOCK_SIZE
    assert len(reply.remote_block_ids[0]) == 3
    assert reply.miss_reason is reason
    assert reply.lookup_id == "id-9"
    # The copy may still be writing the staged blocks: held, still counted.
    assert manager.num_pinned_blocks == 3 and manager.num_draining_blocks == 2
    assert manager.block_pool.get_num_free_blocks() == free_before - 5
    assert server.stats.stage_trimmed == {"deadline": 1}
    # They also count against the next lookup's budget (5 of 5 held).
    server.serve("tok2", lookup(hashes))
    assert only_reply(server)[1].miss_reason is PeerMissReason.PIN_REFUSED

    # Draining keeps the engine stepping even with no pin left.
    assert server.on_finished_sending({pin_id}) == set()
    assert manager.num_draining_blocks == 2
    assert server.has_pending_work()
    # The late success frees them and sends nothing.
    server.on_stage_results({pin_id: True})
    assert manager.num_draining_blocks == 0
    assert manager.block_pool.get_num_free_blocks() == free_before
    assert not server.has_pending_work()
    assert step(server) == {} and server.take_ready_replies() == []
    assert server.stats.stage_draining_blocks == 0


def test_copy_failure_trims_and_frees_at_once():
    manager, hashes, source, clock, server = staged_server()
    free_before = manager.block_pool.get_num_free_blocks()
    server.serve("tok", lookup(hashes, reply_budget_s=2.0))
    (pin_id,) = server._pending

    with patch.object(peer_pins.logger, "debug") as debug:
        server.on_stage_results({pin_id: False})
    lines = debug_lines(debug)
    assert f"Peer stage trimmed: pin={pin_id} reason=failed kept_blocks=3" in lines
    # The copy is over, so nothing drains.
    assert manager.num_draining_blocks == 0
    assert manager.block_pool.get_num_free_blocks() == free_before - 3
    assert server.stats.stage_trimmed == {"failed": 1}
    ship(server)
    _, reply = only_reply(server)
    assert reply.hit_tokens == 3 * BLOCK_SIZE
    assert reply.miss_reason is PeerMissReason.STAGE_TIMEOUT


def test_all_cpu_prefix_missing_the_deadline_is_a_plain_miss():
    manager = make_manager()
    hashes = list(make_request("x", tokens(2, start=300)).block_hashes)
    source = FakeStageSource([True, True])
    clock = Clock()
    server = make_server(
        manager,
        clock=clock,
        stage_source=source,
        peer_stage=True,
        peer_stage_max_fraction=1.0,
    )
    free_before = manager.block_pool.get_num_free_blocks()
    server.serve("tok", lookup(hashes, lookup_id="id-4", reply_budget_s=2.0))
    assert source.planned[0][1] == 0 and manager.num_pinned_blocks == 2
    assert server.take_ready_replies() == []

    clock.now += 2.0
    server.on_step_scheduled()
    assert server.take_new_sends() == {}
    token, reply = only_reply(server)
    assert token == "tok"
    assert reply.miss_reason is PeerMissReason.STAGE_TIMEOUT
    assert reply.hit_tokens == 0 and reply.remote_block_ids == []
    assert reply.lookup_id == "id-4"
    assert server.num_pending == 0 and manager.num_pinned_blocks == 0
    # In flight: freed only when the copy reports.
    assert manager.block_pool.get_num_free_blocks() == free_before - 2
    (pin_id,) = server._draining
    server.on_stage_results({pin_id: False})
    assert manager.block_pool.get_num_free_blocks() == free_before


def test_allocation_failure_abandons_the_plan():
    manager = make_manager()
    hashes = list(make_request("x", tokens(2, start=300)).block_hashes)
    source = FakeStageSource([True, True])
    # Staging 2 of 10 free blocks would leave fewer than the floor of 10.
    server = make_server(
        manager,
        min_free_fraction=1.0,
        stage_source=source,
        peer_stage=True,
        peer_stage_max_fraction=1.0,
    )
    server.serve("tok", lookup(hashes))
    assert not source.submitted and len(source.abandoned) == 1
    assert only_reply(server)[1].miss_reason is PeerMissReason.NOT_CACHED
    assert server.stats.stage_trimmed == {"alloc": 1}
    assert manager.num_peer_held_blocks == 0


def test_serve_timeout_backstop_frees_nothing_until_the_copy_reports():
    manager, hashes, source, clock, server = staged_server(
        peer_stage_deadline=100.0, max_pending_seconds=5.0
    )
    free_before = manager.block_pool.get_num_free_blocks()
    server.serve("tok", lookup(hashes))
    (pin_id,) = server._pending

    clock.now += 6.0
    assert step(server) == {}
    assert only_reply(server)[1].miss_reason is PeerMissReason.PIN_REFUSED
    # The run is freed; the staged blocks may still be written.
    assert manager.num_pinned_blocks == 0 and manager.num_draining_blocks == 2
    assert manager.block_pool.get_num_free_blocks() == free_before - 2
    assert server.has_pending_work()

    server.on_stage_results({pin_id: True})
    assert manager.block_pool.get_num_free_blocks() == free_before
    assert not server.has_pending_work()


def test_invalid_blocks_drain_in_flight_staged_blocks():
    manager, hashes, source, clock, server = staged_server()
    free_before = manager.block_pool.get_num_free_blocks()
    server.serve("t1", lookup(hashes))
    (pin_id,) = server._pending
    block_id = next(iter(manager._pins)).get_block_ids()[0][0]
    server.on_invalid_blocks({block_id})
    assert only_reply(server)[1].miss_reason is PeerMissReason.NOT_CACHED
    assert manager.num_draining_blocks == 2

    server.on_stage_results({pin_id: False})
    assert manager.num_peer_held_blocks == 0
    assert manager.block_pool.get_num_free_blocks() == free_before


def test_stage_deadline_runs_from_receipt_and_cuts_a_step_early():
    for budget, deadline in ((None, 1.5), (1.0, 0.8), (3.0, 1.5)):
        manager, hashes, source, clock, server = staged_server()
        server.serve("tok", lookup(hashes, reply_budget_s=budget))
        (pending,) = server._pending.values()
        assert pending.stage_deadline - pending.created_at == pytest.approx(deadline)

    # The listener received it 1 s before the scheduler served it: that second
    # is already spent.
    manager, hashes, source, clock, server = staged_server(
        peer_stage_recompute_tokens_per_s=0.0
    )
    for _ in range(4):
        clock.now += 0.2
        server.on_step_scheduled()
        server.on_step_processed()
    server.serve("tok", lookup(hashes), received_at=clock.now - 1.0)
    (pending,) = server._pending.values()
    assert pending.stage_deadline == pytest.approx(clock.now + 0.5)
    (pin_id,) = server._pending

    # A step takes 0.2 s: a trim only when the next step would land past the
    # deadline, so the trimmed reply still arrives inside B's budget.
    clock.now += 0.25
    server.take_new_sends()
    assert server.stats.stage_trimmed == {}
    clock.now += 0.1
    server.take_new_sends()
    assert server.stats.stage_trimmed == {"deadline": 1}
    server.on_stage_results({pin_id: True})


@pytest.mark.parametrize(
    ("stop", "reason"),
    [
        # The plan stopped at the cap on staged blocks: A holds more.
        ("cap", PeerMissReason.PIN_REFUSED),
        ("miss", PeerMissReason.NOT_CACHED),
    ],
)
def test_stop_reason_picks_the_miss_reason(stop, reason):
    manager, hashes, source, clock, server = staged_server(num_total=7)
    source.stop_reason = stop
    server.serve("tok", lookup(hashes))
    (pin_id,) = server._pending
    server.on_stage_results({pin_id: True})
    ship(server)
    _, reply = only_reply(server)
    assert reply.hit_tokens == 5 * BLOCK_SIZE
    assert reply.miss_reason is reason


@pytest.mark.parametrize(
    ("staged_bytes", "step_gap", "rate", "budget", "skipped"),
    [
        # A 2 s copy cannot meet the 1.5 s deadline.
        (40_000_000_000, 0.0, 10000.0, None, "deadline"),
        # Two 0.35 s steps against 32 tokens that B recomputes in 3 ms.
        (0, 0.35, 10000.0, None, "recompute"),
        # The recompute half is off with a rate of 0.
        (0, 0.35, 0.0, None, None),
        # A step interval of 0, an idle engine: staging is cheap.
        (0, 0.0, 10000.0, None, None),
        # B waits less than the 0.2 s margin: never planned.
        (0, 0.0, 10000.0, 0.1, "reply_budget"),
        # B opted out of staging (`peer_stage: false`): a budget of 0.
        (0, 0.0, 10000.0, 0.0, "reply_budget"),
    ],
)
def test_stage_skip_rule(staged_bytes, step_gap, rate, budget, skipped):
    manager, hashes, source, clock, server = staged_server(
        peer_stage_recompute_tokens_per_s=rate
    )
    source.staged_bytes = staged_bytes
    for _ in range(3):
        clock.now += step_gap
        server.on_step_scheduled()
        server.on_step_processed()

    with patch.object(peer_pins.logger, "debug") as debug:
        server.serve("tok", lookup(hashes, reply_budget_s=budget))
    lines = debug_lines(debug)
    (pending,) = server._pending.values()
    if skipped is None:
        assert pending.staging and len(source.submitted) == 1
        return
    assert not pending.staging and not source.submitted
    assert server.stats.stage_trimmed == {"skipped": 1}
    # Planned (and then abandoned) unless B's budget ruled staging out first.
    assert len(source.abandoned) == len(source.planned) == (skipped != "reply_budget")
    (line,) = [x for x in lines if x.startswith("Peer stage skipped")]
    assert line.startswith(f"Peer stage skipped: pin={pending.pin_id} reason={skipped}")
    # What is already pinned is still replied.
    ship(server)
    reply = only_reply(server)[1]
    assert reply.hit_tokens == 3 * BLOCK_SIZE
    # A skip is not a trim: the usual GPU-only miss reason, never stage_timeout.
    assert reply.miss_reason != PeerMissReason.STAGE_TIMEOUT


def test_step_estimate_forgets_an_idle_gap():
    manager, hashes, source, clock, server = staged_server()
    for _ in range(4):
        clock.now += 0.35
        server.on_step_scheduled()
    server.serve("busy", lookup(hashes))
    assert server.stats.stage_trimmed == {"skipped": 1}

    # The engine idled: a stale 0.35 s step must not make staging look slow.
    clock.now += 30.0
    server.serve("idle", lookup(hashes))
    assert len(source.submitted) == 1


def test_server_does_not_stage_when_the_source_cannot():
    manager, hashes, source, clock, server = staged_server()
    source.can_stage = False
    assert not server.stage_enabled
    server.serve("tok", lookup(hashes))
    assert not source.planned and not source.submitted
    ship(server)
    assert only_reply(server)[1].hit_tokens == 3 * BLOCK_SIZE


def test_stage_cap_counts_staged_and_draining_blocks():
    manager, hashes, source, clock, server = staged_server(
        num_gpu=1, num_total=3, peer_stage_max_fraction=0.3
    )
    server.serve("t1", lookup(hashes))
    assert source.planned[0][3] == 3
    server.serve("t2", lookup(hashes))
    # One staged pin of 2 blocks leaves 3 - 2 for the next plan.
    assert source.planned[1][3] == 1
    server.serve("t3", lookup(hashes))
    # Nothing left: no plan, counted as a budget trim.
    assert len(source.planned) == 2
    assert server.stats.stage_trimmed == {"budget": 1}


# ---------------------------------------------------------------------------
# Wiring in the NIXL scheduler and connector (no model config needed).
# ---------------------------------------------------------------------------


def make_wired_scheduler(manager: KVCacheManager, **overrides):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.scheduler import (
        NixlConnectorScheduler,
    )

    from .utils import make_nixl_scheduler

    sched = make_nixl_scheduler(heartbeat=True)
    assert isinstance(sched, NixlConnectorScheduler)
    sched.vllm_config.cache_config = CacheConfig(block_size=BLOCK_SIZE)
    sched.block_size = BLOCK_SIZE
    sched._peer_lookup_enabled = overrides.get("peer_lookup", True)
    sched._peer_pin_max_fraction = 1.0
    sched._peer_pin_min_free_fraction = 0.0
    sched._peer_pin_serve_timeout = overrides.get("serve_timeout", 5.0)
    sched._peer_stage = overrides.get("peer_stage", False)
    sched._peer_stage_max_fraction = 0.10
    sched._peer_stage_deadline = 1.5
    sched._peer_stage_recompute_tokens_per_s = 10000.0
    sched._peer_stage_source = None
    sched._peer_pins = None
    sched._compatibility_hash = None
    sched._registration_generation = 0
    sched._lookup = PeerLookupChannel()
    sched._lookup.enabled = sched._peer_lookup_enabled
    return sched


def make_wired_connector(sched) -> NixlPullConnector:
    connector = object.__new__(NixlPullConnector)
    connector.connector_scheduler = sched
    connector._kv_cache_manager = None
    return connector


def nixl_meta(connector) -> NixlConnectorMetadata:
    meta = connector.build_connector_meta(SimpleNamespace())
    assert isinstance(meta, NixlConnectorMetadata)
    return meta


def test_connector_wiring_end_to_end():
    manager, hashes = cached_manager()
    sched = make_wired_scheduler(manager)
    connector = make_wired_connector(sched)

    connector.bind_kv_cache_manager(manager)
    assert connector._kv_cache_manager is manager
    server = sched._peer_pins
    assert server is not None
    server.set_compatibility_hash(COMPAT)
    assert (server._peer_stage, server._peer_stage_deadline) == (False, 1.5)

    sched.serve_peer_lookup("tok", lookup(hashes))
    assert connector.has_pending_push_work()

    # Step 1 is scheduled; the lookup's fence is step 1, not yet processed.
    meta = nixl_meta(connector)
    assert meta.reqs_to_send == {} and meta.reqs_in_batch == set()
    list(connector.take_events())  # update_from_output for step 1

    # Step 2 ships it.
    meta = nixl_meta(connector)
    assert len(meta.reqs_to_send) == 1
    (pin_id,) = meta.reqs_to_send
    assert meta.reqs_in_batch == {pin_id}
    # build_connector_meta handed the reply to the listener's outbox.
    assert sched.take_peer_lookup_replies() == []
    _, reply = sched._lookup.outbox.get_nowait()
    assert reply.remote_request_id == pin_id
    assert reply.remote_blocks_expiry_time == meta.reqs_to_send[pin_id]
    # Shipped, not yet read: the engine must keep stepping to hear about it.
    assert connector.has_pending_push_work()

    # Read done: the pin id is stripped, other ids are untouched.
    from vllm.v1.outputs import KVConnectorOutput

    out = KVConnectorOutput(finished_sending={pin_id, "req-1"})
    connector.update_connector_output(out)
    assert out.finished_sending == {"req-1"}
    assert manager.num_pinned_blocks == 0
    assert not connector.has_pending_push_work()

    none_out = KVConnectorOutput()
    connector.update_connector_output(none_out)
    assert none_out.finished_sending is None


def test_connector_feeds_stage_results_to_the_server():
    manager, hashes = cached_manager()
    hashes = list(make_request("b", tokens(5)).block_hashes)
    sched = make_wired_scheduler(manager, peer_stage=True)
    connector = make_wired_connector(sched)
    assert not sched._peer_stage_source
    source = FakeStageSource([True, True])
    connector.set_peer_stage_source(source)
    assert sched._peer_stage_source is source
    connector.bind_kv_cache_manager(manager)
    server = sched._peer_pins
    assert server is not None and server.stage_enabled
    server.set_compatibility_hash(COMPAT)
    assert server.stats is sched.peer_lookup_stats

    sched.serve_peer_lookup("tok", lookup(hashes))
    (pin_id,) = server._pending
    connector.build_connector_meta(SimpleNamespace())
    list(connector.take_events())
    # The fence has passed; only the copy's result, polled from the source in
    # build_connector_meta, lets the pin ship.
    assert nixl_meta(connector).reqs_to_send == {}
    source.results = {pin_id: True}
    meta = nixl_meta(connector)
    assert list(meta.reqs_to_send) == [pin_id]
    assert source.results == {}
    # A source wired after the server was built reaches it too.
    late = make_wired_scheduler(manager, peer_stage=True)
    make_wired_connector(late).bind_kv_cache_manager(manager)
    assert late._peer_pins is not None and not late._peer_pins.stage_enabled
    late.set_peer_stage_source(source)
    assert late._peer_pins.stage_enabled


def test_peer_lookup_disabled_by_default():
    manager, _ = cached_manager()
    sched = make_wired_scheduler(manager, peer_lookup=False)
    make_wired_connector(sched).bind_kv_cache_manager(manager)
    assert sched._peer_pins is None
    assert not sched.has_pending_push_work()
    assert sched.take_peer_lookup_replies() == []


def test_handshake_metadata_sets_compat_hash_and_advertises_lookups():
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlHandshakePayload,
    )

    manager, hashes = cached_manager()
    sched = make_wired_scheduler(manager)
    sched._handshake_data = {}
    sched._nixl_handshake_listener_t = object()  # skip starting the listener
    make_wired_connector(sched).bind_kv_cache_manager(manager)

    payload = NixlHandshakePayload(COMPAT, b"x")
    assert payload.peer_lookup is False
    sched.set_xfer_handshake_metadata({(0, 0): payload})

    sched.serve_peer_lookup("tok", lookup(hashes))
    assert sched._peer_pins is not None and sched._peer_pins.num_pending == 1
    # The served payload advertises lookups for the consumer's capability probe.
    served_payload = msgspec.msgpack.decode(
        sched._handshake_data[(0, 0)], type=NixlHandshakePayload
    )
    assert served_payload.peer_lookup is True

    def advertised(sched) -> bool:
        return msgspec.msgpack.decode(
            sched._handshake_data[(0, 0)], type=NixlHandshakePayload
        ).peer_lookup

    # Handshake metadata set before the cache manager is bound: advertised
    # once the bind makes the engine able to serve.
    early = make_wired_scheduler(manager)
    early._handshake_data = {}
    early._nixl_handshake_listener_t = object()
    early.set_xfer_handshake_metadata({(0, 0): NixlHandshakePayload(COMPAT, b"x")})
    assert not advertised(early)
    make_wired_connector(early).bind_kv_cache_manager(manager)
    assert advertised(early)

    # A layout that cannot pin refuses every lookup, so it must not advertise.
    unpinnable = make_wired_scheduler(manager)
    unpinnable._handshake_data = {}
    unpinnable._nixl_handshake_listener_t = object()
    manager._supports_prefix_pinning = False
    make_wired_connector(unpinnable).bind_kv_cache_manager(manager)
    unpinnable.set_xfer_handshake_metadata({(0, 0): NixlHandshakePayload(COMPAT, b"x")})
    assert not advertised(unpinnable)


# ---------------------------------------------------------------------------
# Core scheduler: a pin id in finished_sending must not reach its assertion.
# These build a VllmConfig from a model, so they need Hugging Face access.
# ---------------------------------------------------------------------------


def test_scheduler_update_from_output_strips_pin_ids():
    from vllm.v1.core.kv_cache_manager import PrefixPin, PrefixPinMiss

    from .utils import (
        create_model_runner_output,
        create_request,
        create_scheduler,
        create_vllm_config,
    )

    vllm_config = create_vllm_config(
        kv_role="kv_both", kv_connector_extra_config={"peer_lookup": True}
    )
    scheduler = create_scheduler(vllm_config)
    assert scheduler.connector is not None
    nixl_sched = scheduler.connector.connector_scheduler
    server = nixl_sched._peer_pins
    assert server is not None

    # A pin that the worker already has in flight.
    pin = PrefixPin(tuple([] for _ in range(1)), 0, PrefixPinMiss.NONE)
    pin_id = PEER_PIN_ID_PREFIX + "abc"
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.peer_pins import (
        _ShippedPin,
    )

    server._shipped[pin_id] = _ShippedPin(pin, pin_id)

    request = create_request(request_id=1, num_tokens=10)
    scheduler.add_request(request)
    scheduler_output = scheduler.schedule()
    model_output = create_model_runner_output([request], finished_sending={pin_id})

    scheduler.update_from_output(scheduler_output, model_output)  # must not assert

    assert server.num_shipped == 0
    assert pin.released
