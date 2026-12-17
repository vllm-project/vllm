# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import multiprocessing
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path

import pytest

from vllm.v1.hisparse.shared_host_pool import SharedHostBlockAllocator
from vllm.v1.kv_cache_interface import HostAllocationStatus

pytestmark = pytest.mark.cpu_test


@contextmanager
def _open_ranks(directory, num_blocks, world_size=3):
    with ExitStack() as stack:
        ranks = []
        for rank in range(world_size):
            pool = SharedHostBlockAllocator(directory, rank, world_size, num_blocks)
            stack.callback(pool.close)
            ranks.append(pool)
        yield ranks


def _borrow_from_peer(directory, pipe):
    pool = SharedHostBlockAllocator(directory, 1, 2, 5)
    try:
        pipe.send(pool.try_acquire(2, 4))
        assert pipe.recv() == "retry"
        ids = pool.try_acquire(2, 4)
        assert isinstance(ids, list)
        pipe.send(ids)
        pool.rollback_grant(ids)
    finally:
        pool.close()
        pipe.close()


def test_idle_rank_returns_noncontiguous_ids_to_waiting_rank(tmp_path):
    owner = SharedHostBlockAllocator(tmp_path, 0, 2, 5)
    grant = owner.try_acquire(1, 4)
    assert isinstance(grant, list)
    a, b, c, d = grant
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=_borrow_from_peer, args=(tmp_path, child))
    worker.start()
    child.close()
    try:
        assert parent.poll(30) and parent.recv() is HostAllocationStatus.DEFERRED
        assert owner.reclamation_target() == 2
        owner.rollback_grant([a])
        assert owner.reclamation_target() == 1
        owner.rollback_grant([c])
        parent.send("retry")
        assert parent.poll(30) and set(parent.recv()) == {a, c}
        worker.join(timeout=30)
        assert worker.exitcode == 0
        assert owner.reclamation_target() == 0
        assert set(owner.try_acquire(2, 2)) == {a, c}
        owner.rollback_grant([a, b, c, d])
    finally:
        parent.close()
        if worker.is_alive():
            worker.terminate()
            worker.join()
        owner.close()


def _race_for_blocks(directory, rank, barrier, result):
    barrier.wait(timeout=30)
    pool = SharedHostBlockAllocator(directory, rank, 2, 7)
    try:
        result.put(pool.try_acquire(3, 3))
    finally:
        pool.close()


def test_first_open_and_acquire_are_process_safe(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    result = ctx.Queue()
    barrier = ctx.Barrier(2)
    workers = [
        ctx.Process(target=_race_for_blocks, args=(tmp_path, rank, barrier, result))
        for rank in range(2)
    ]
    for worker in workers:
        worker.start()
    try:
        first = result.get(timeout=30)
        second = result.get(timeout=30)
        assert len(first) == len(second) == 3
        assert set(first + second) == set(range(1, 7))
        for worker in workers:
            worker.join(timeout=30)
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join()
        result.close()


def test_pressure_persists_until_grant_or_withdrawal(tmp_path):
    with _open_ranks(tmp_path, 6) as (owner, waiting, third):
        occupied = owner.try_acquire(4, 4)
        assert waiting.try_acquire(2, 5) is HostAllocationStatus.DEFERRED
        owner.rollback_grant(occupied[:1])
        # A newer request must leave the older waiter's grant intact.
        assert third.try_acquire(1, 5) is HostAllocationStatus.DEFERRED
        assert waiting.try_acquire(2, 5) == [occupied[0], 5]
        assert owner.reclamation_target() == 1
        assert waiting.reclamation_target() == 1
        third.clear_demand()
        assert owner.reclamation_target() == waiting.reclamation_target() == 0
        assert waiting.try_acquire(6, 8) is HostAllocationStatus.INSUFFICIENT
        assert owner.reclamation_target() == 0


def test_impossible_demand_does_not_recall_peer_blocks(tmp_path):
    with _open_ranks(tmp_path, 11, world_size=2) as (requester, donor):
        requester.try_acquire(6, 6)
        donor.try_acquire(4, 4)

        assert requester.try_acquire(4, 16) is HostAllocationStatus.DEFERRED
        assert donor.reclamation_target() == 4
        assert requester.try_acquire(5, 16) is HostAllocationStatus.INSUFFICIENT
        assert donor.respond_to_recall(4) == 0


def test_later_waiter_can_only_borrow_surplus(tmp_path):
    with _open_ranks(tmp_path, 7) as (donor, first, later):
        ids = donor.try_acquire(6, 6)
        assert first.try_acquire(3, 6) is HostAllocationStatus.DEFERRED
        donor.rollback_grant(ids[:5])
        assert later.try_acquire(1, 6) == ids[3:5]
        assert first.try_acquire(3, 6) == ids[:3]


def test_pending_returns_cover_the_shortfall_once(tmp_path):
    with _open_ranks(tmp_path, 9) as (first, second, waiting):
        ids = first.try_acquire(4, 4)
        other = second.try_acquire(4, 4)
        assert waiting.try_acquire(3, 3) is HostAllocationStatus.DEFERRED
        assert first.respond_to_recall(2) == 2
        with pytest.raises(ValueError, match="device fence"):
            first.rollback_grant(ids[:1])
        with pytest.raises(ValueError, match="match the claim"):
            first.complete_reclamation(ids[:1])
        assert second.respond_to_recall(4) == 1
        assert first.reclamation_target() == 0
        first.complete_reclamation(ids[:2])
        assert first.try_acquire(1, 1) is HostAllocationStatus.DEFERRED
        second.complete_reclamation(other[:1])
        assert set(waiting.try_acquire(3, 3)) == {*ids[:2], other[0]}
        assert first.reclamation_target() == 0


def test_negative_replies_are_scoped_to_the_current_demand(tmp_path):
    with _open_ranks(tmp_path, 5) as (first, second, waiting):
        first.try_acquire(2, 2)
        second.try_acquire(2, 2)
        assert waiting.try_acquire(3, 3) is HostAllocationStatus.DEFERRED
        assert first.respond_to_recall(0) == 0
        # A retry cannot turn a missing reply into a capacity decision.
        assert waiting.try_acquire(3, 3) is HostAllocationStatus.DEFERRED
        assert second.respond_to_recall(0) == 0
        assert waiting.try_acquire(3, 3) is HostAllocationStatus.INSUFFICIENT
        assert first.reclamation_target() == 0

        # The same rank, even with the same demand, needs fresh replies.
        assert waiting.try_acquire(3, 3) is HostAllocationStatus.DEFERRED
        assert second.respond_to_recall(0) == 0
        assert waiting.try_acquire(3, 3) is HostAllocationStatus.DEFERRED
        assert first.respond_to_recall(0) == 0
        assert waiting.try_acquire(3, 3) is HostAllocationStatus.INSUFFICIENT


def test_resized_demand_requires_new_replies(tmp_path):
    with _open_ranks(tmp_path, 5, world_size=2) as (donor, waiting):
        ids = donor.try_acquire(4, 4)
        assert waiting.try_acquire(3, 3) is HostAllocationStatus.DEFERRED
        assert donor.respond_to_recall(0) == 0
        assert waiting.try_acquire(1, 1) is HostAllocationStatus.DEFERRED
        assert donor.respond_to_recall(1) == 1
        donor.complete_reclamation(ids[:1])
        assert waiting.try_acquire(1, 1) == ids[:1]


def test_shortfall_yields_to_next_waiter_without_losing_inflight_pages(tmp_path):
    with _open_ranks(tmp_path, 5) as (donor, first, second):
        ids = donor.try_acquire(4, 4)
        assert first.try_acquire(3, 3) is HostAllocationStatus.DEFERRED
        assert second.try_acquire(1, 1) is HostAllocationStatus.DEFERRED
        assert donor.respond_to_recall(1) == 1
        assert first.try_acquire(3, 3) is HostAllocationStatus.INSUFFICIENT
        assert second.try_acquire(1, 1) is HostAllocationStatus.DEFERRED
        donor.complete_reclamation(ids[:1])
        assert second.try_acquire(1, 1) == ids[:1]


def test_cancelled_recall_does_not_acknowledge_the_next_owner(tmp_path):
    with _open_ranks(tmp_path, 5) as (donor, first, second):
        ids = donor.try_acquire(4, 4)
        assert first.try_acquire(2, 2) is HostAllocationStatus.DEFERRED
        assert donor.respond_to_recall(1) == 1
        first.clear_demand()
        assert second.try_acquire(2, 2) is HostAllocationStatus.DEFERRED
        donor.complete_reclamation(ids[:1])
        assert second.try_acquire(2, 2) is HostAllocationStatus.DEFERRED
        assert donor.respond_to_recall(1) == 1
        donor.complete_reclamation(ids[1:2])
        assert second.try_acquire(2, 2) == ids[:2]


def test_release_validates_all_ids_and_close_preserves_ownership(tmp_path):
    with _open_ranks(tmp_path, 4, world_size=2) as (a, b):
        first, second = a.try_acquire(2, 2)
        (third,) = b.try_acquire(1, 1)
        for invalid in ([first, third], [first, first], [first, 0], [first, 4]):
            with pytest.raises(ValueError):
                a.rollback_grant(invalid)
        assert b.try_acquire(1, 1) is HostAllocationStatus.DEFERRED
        a.rollback_grant([first, second])
        with pytest.raises(ValueError):
            a.rollback_grant([first])
        a.close()
        a.close()
        assert set(b.try_acquire(2, 5)) == {first, second}
        b.close()
        with closing(SharedHostBlockAllocator(tmp_path, 0, 2, 4)) as new_handle:
            assert new_handle.try_acquire(1, 1) is HostAllocationStatus.INSUFFICIENT


def test_pool_dimensions_and_session_scope(tmp_path: Path):
    first = SharedHostBlockAllocator(tmp_path, 0, 2, 5)
    isolated = tmp_path / "another-session"
    isolated.mkdir()
    second = SharedHostBlockAllocator(isolated, 1, 2, 5)
    try:
        assert first.try_acquire(4, 50) == second.try_acquire(4, 50) == [1, 2, 3, 4]
        for rank, world, blocks in [(-1, 2, 5), (2, 2, 5), (0, 0, 5), (0, 2, 1)]:
            with pytest.raises(ValueError):
                SharedHostBlockAllocator(tmp_path, rank, world, blocks)
        for world, blocks in [(3, 5), (2, 6), (4, 2)]:
            with pytest.raises(ValueError, match="dimensions"):
                SharedHostBlockAllocator(tmp_path, 0, world, blocks)
        for required, preferred in [(-1, 4), (3, 2)]:
            with pytest.raises(ValueError):
                first.try_acquire(required, preferred)
    finally:
        first.close()
        second.close()


def test_rank_can_rejoin_only_after_draining_and_closing(tmp_path):
    pool = SharedHostBlockAllocator(tmp_path, 0, 2, 3)
    with pytest.raises(RuntimeError, match="attached"):
        SharedHostBlockAllocator(tmp_path, 0, 2, 3)
    pool.rollback_grant(pool.try_acquire(1, 1))
    pool.close()
    pool = SharedHostBlockAllocator(tmp_path, 0, 2, 3)
    pool.try_acquire(1, 1)
    pool.close()
    with pytest.raises(RuntimeError, match="still owns blocks"):
        SharedHostBlockAllocator(tmp_path, 0, 2, 3)


def _use_inherited_handle(pool, directory, result):
    with pytest.raises(RuntimeError, match="after fork"):
        pool.try_acquire(1, 1)
    pool.close()
    peer = SharedHostBlockAllocator(directory, 1, 2, 3)
    result.put(peer.try_acquire(2, 2))
    peer.close()


def test_forked_process_must_open_its_own_handle(tmp_path):
    pool = SharedHostBlockAllocator(tmp_path, 0, 2, 3)
    ids = pool.try_acquire(1, 1)
    ctx = multiprocessing.get_context("fork")
    result = ctx.Queue()
    worker = ctx.Process(target=_use_inherited_handle, args=(pool, tmp_path, result))
    worker.start()
    try:
        assert result.get(timeout=30) is HostAllocationStatus.DEFERRED
        worker.join(timeout=30)
        assert worker.exitcode == 0
        pool.rollback_grant(ids)
        assert len(pool.try_acquire(2, 2)) == 2
    finally:
        if worker.is_alive():
            worker.terminate()
            worker.join()
        result.close()
        pool.close()
