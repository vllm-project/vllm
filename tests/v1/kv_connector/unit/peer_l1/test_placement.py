# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import ExitStack

import msgspec
import pytest
import zmq

from tests.v1.kv_connector.unit.peer_l1.utils import wait_until
from vllm.distributed.kv_events import (
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    KVEventBatch,
    ZmqEventPublisher,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.placement import (
    PlacementListener,
    PlacementReplica,
    PlacementSlot,
    placement_key,
)
from vllm.utils.network_utils import get_open_ports_list

pytestmark = pytest.mark.cpu_test


def test_placement_follows_each_publishers_events_and_sequence():
    ports = get_open_ports_list(2)
    replica = PlacementReplica(2)
    with ExitStack() as stack:
        socket = zmq.Context.instance().socket(zmq.PUB)
        stack.callback(socket.close, linger=0)
        socket.bind(f"tcp://127.0.0.1:{ports[0]}")
        publisher = ZmqEventPublisher(0, endpoint=f"tcp://*:{ports[1]}")
        stack.callback(publisher.shutdown)
        listener = PlacementListener(
            tuple(
                PlacementSlot(f"tcp://127.0.0.1:{port}", replica, i)
                for i, port in enumerate(ports)
            ),
            (1,),
        )
        stack.callback(listener.close)

        def store(block_hash, medium="GPU", group=1):
            return BlockStored(
                [block_hash],
                None,
                [1],
                1,
                None,
                medium,
                None,
                group_idx=group,
            )

        key = placement_key(b"prefix" + (7).to_bytes(8, "big"), 1)

        def send(sequence, *events):
            batch = KVEventBatch(ts=0, events=list(events), data_parallel_rank=0)
            socket.send_multipart(
                [b"", sequence.to_bytes(8, "big"), msgspec.msgpack.encode(batch)]
            )

        def subscribed():
            if all(key in s for s in replica.slots):
                return True
            send(0, store(7))
            publisher.publish(KVEventBatch(ts=0, events=[store(7)]))
            return False

        wait_until(subscribed)
        other = 19
        send(
            1,
            store(other, medium="CPU"),
            store(other, group=2),
            BlockRemoved([7], "GPU", group_idx=1),
        )
        wait_until(lambda: [key in s for s in replica.slots] == [False, True])
        assert not any(
            placement_key(other, g) in s for s in replica.slots for g in (1, 2)
        )

        send(2, store(7))
        wait_until(lambda: all(key in s for s in replica.slots))
        next_key = placement_key(other, 1)
        clears, copies = listener.query_copies(replica, [key, next_key])
        assert copies == [True, False]
        send(4, store(other.to_bytes(16, "big")))
        wait_until(lambda: [next_key in s for s in replica.slots] == [True, False])
        assert listener.query_copies(replica, [key]) == (clears + 1, [True])

        publisher.publish(
            KVEventBatch(ts=0, events=[store(7), AllBlocksCleared(), store(other)])
        )
        wait_until(lambda: all(next_key in s for s in replica.slots))
        assert listener.query_copies(replica, [key]) == (clears + 2, [False])
        assert replica.first_misses([next_key, key], [0, 16], [1, 0]) == [16, 16]
