# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The NIXL transport's trainer side, for real: a rank, its in-process
server, and workers pulling over NIXL."""

import gc
import json
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property

import pytest
import torch

from vllm.distributed import nixl_utils
from vllm.distributed.weight_transfer import ParamMeta, WeightSource
from vllm.distributed.weight_transfer.sharded_common import WireBucket
from vllm.distributed.weight_transfer.sharded_engine import _Bucket
from vllm.distributed.weight_transfer.sharded_nixl_engine import (
    NIXLConsumerAPI,
    ShardedNIXLWeightTransferInitInfo,
)
from vllm.distributed.weight_transfer.sharded_nixl_trainer import (
    ShardedNIXLTrainerInitInfo,
    ShardedNIXLTrainerWeightTransferEngine,
)
from vllm.platforms import current_platform

WAIT_S = 20.0


class _Source(WeightSource):
    def __init__(self, pairs):
        self._pairs = list(pairs)

    @cached_property
    def metadata(self):
        return [ParamMeta(n, t.dtype, tuple(t.shape)) for n, t in self._pairs]

    def iter_full(self):
        yield from self._pairs


class _NoClient:
    """A rank that is not the sender calls no worker."""


@pytest.mark.skipif(
    not (nixl_utils.is_nixl_available() and current_platform.is_cuda()),
    reason="needs NIXL and a GPU",
)
def test_a_worker_pulls_what_a_rank_gathers_through_its_server():
    """The real thing, with no stand-in and no Ray: the rank starts its
    server; a worker's transport registers with it over NIXL; the shared
    gather loop hands six units to the server; the worker pulls each bucket
    over NIXL, two at a time, into its pinned arena; each read frees the
    bucket at the server; both stop."""
    pairs = [
        (f"model.layers.{i}.w", torch.full((1 << 12,), i + 1.0, device="cuda"))
        for i in range(6)
    ]
    engine = ShardedNIXLTrainerWeightTransferEngine(
        client=_NoClient(),
        source=_Source(pairs),
        is_sender=False,
        init_info=ShardedNIXLTrainerInitInfo(
            rank=0, num_consumers=1, buffer_bytes=1 << 14, stall_timeout_s=60.0
        ),
    )
    engine._plan(1, 0)
    assert len(engine._owned_units) == 6
    engine._spawn_server()
    engine._server_names = engine._all_gather_server_names(1, 0)
    api = NIXLConsumerAPI()
    try:
        # as vLLM's init call carries it
        payload = json.loads(json.dumps(engine.get_worker_init_payload()))
        info = ShardedNIXLWeightTransferInitInfo(**payload)
        assert api.connect(info, 0) == 1
        buckets: list[WireBucket] = [[(name, ((0, 1 << 12),))] for name, _ in pairs]
        arena = None
        for _ in range(2):  # twice, as after a new plan: on a new arena
            if arena is not None:
                api.unpin(arena)
            arena = torch.empty(2 << 14, dtype=torch.uint8, device="cuda")
            api.pin(arena)
            api.register([buckets])
        assert arena is not None
        slots = arena.split(1 << 14)
        with ThreadPoolExecutor(max_workers=1) as rank:
            sync = rank.submit(engine.send_weights)
            for first in range(0, 6, 2):
                pulls = [
                    api.issue(
                        _Bucket(0, first + i, first + i, buckets[first + i], 1 << 14),
                        0,
                        slots[i],
                    )
                    for i in range(2)
                ]
                waiting = list(pulls)
                while waiting:
                    ready = api.wait(waiting)
                    api.get(ready, [slots[pulls.index(pull)] for pull in ready])
                    waiting = [pull for pull in waiting if pull not in ready]
                for i in range(2):
                    got = slots[i].view(torch.float32)
                    assert torch.equal(got, pairs[first + i][1])
            # the sync ends only once every read's release reached the server
            sync.result(WAIT_S)
        assert not engine._inflight
    finally:
        api.close()
        engine.shutdown()


class _FreshStack(WeightSource):
    """Two names that are the halves of one tensor made anew for every walk,
    as a source that stacks its weights yields them."""

    def __init__(self, numel: int):
        self._numel = numel

    @cached_property
    def metadata(self):
        return [
            ParamMeta(f"model.layers.{i}.w", torch.float32, (self._numel,))
            for i in range(2)
        ]

    def iter_full(self):
        stack = torch.ones(2 * self._numel, device="cuda")
        for i in range(2):
            half = stack[i * self._numel : (i + 1) * self._numel]
            yield f"model.layers.{i}.w", half


@pytest.mark.skipif(
    not (nixl_utils.is_nixl_available() and current_platform.is_cuda()),
    reason="needs NIXL and a GPU",
)
def test_a_rank_gets_back_a_tensor_that_two_units_used():
    """The source yields two units out of one fresh tensor per sync. With no
    worker in the sync the server releases each unit as it is published.
    After the syncs the rank holds no more GPU memory than before them: the
    server keeps no temporary past its release."""
    numel = (48 << 20) // 4  # two units of 48 MiB out of one 96 MiB tensor
    engine = ShardedNIXLTrainerWeightTransferEngine(
        client=_NoClient(),
        source=_FreshStack(numel),
        is_sender=False,
        init_info=ShardedNIXLTrainerInitInfo(
            rank=0, num_consumers=1, buffer_bytes=48 << 20, stall_timeout_s=60.0
        ),
    )
    engine._plan(1, 0)
    assert len(engine._owned_units) == 2
    engine._spawn_server()
    engine._server_names = engine._all_gather_server_names(1, 0)
    try:
        before = torch.accelerator.memory_allocated()
        for _ in range(3):
            engine.send_weights(live_consumer_ids=[])
        gc.collect()
        assert torch.accelerator.memory_allocated() == before
    finally:
        engine.shutdown()


@pytest.mark.skipif(
    not (nixl_utils.is_nixl_available() and current_platform.is_cuda()),
    reason="needs NIXL and a GPU",
)
def test_a_failed_sync_on_one_rank_stops_the_other_ranks_server():
    """The real thing: two ranks hand their servers each other's blobs; one
    rank reports a failed sync, and the other rank's waiting call stops with
    the reason, over NIXL."""
    pairs = [("model.layers.0.w", torch.ones(1 << 12, device="cuda"))]
    engines = []
    try:
        for rank in range(2):
            engine = ShardedNIXLTrainerWeightTransferEngine(
                client=_NoClient(),
                source=_Source(pairs),
                is_sender=rank == 0,
                init_info=ShardedNIXLTrainerInitInfo(
                    rank=rank, num_consumers=1, buffer_bytes=1 << 14
                ),
            )
            engine._plan(2, rank)
            engine._spawn_server()
            engines.append(engine)
        names = [engine._server_name for engine in engines]
        for engine in engines:
            engine._server_names = names
            engine._meet_servers(names)
            engine._sync_idx = 0
            engine._rpc("begin_sync", [0], 0)
        with ThreadPoolExecutor(max_workers=1) as pool:
            waiting = pool.submit(engines[1]._rpc, "wait_freed")
            engines[0]._fail_producers("update_weights failed: boom")
            with pytest.raises(RuntimeError, match="sync failed.*boom"):
                waiting.result(WAIT_S)
    finally:
        for engine in engines:
            engine.shutdown()
