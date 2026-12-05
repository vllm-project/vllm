# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading
import time

import msgspec
import pytest

from vllm.distributed.kv_events import (
    AllBlocksCleared,
    BlockRemoved,
    BlockReused,
    BlockStored,
    EventBatch,
    EventPublisherFactory,
    KVEventAggregator,
    KVEventBatch,
    NullEventPublisher,
    ZmqEventPublisher,
)

DP_RANK = 0


class EventSample(
    msgspec.Struct,
    tag=True,
    array_like=True,  # type: ignore
):
    """Test event for publisher testing."""

    id: int
    value: str


class SampleBatch(EventBatch):
    """Test event batch for publisher testing."""

    events: list[EventSample]


def create_test_events(count: int) -> SampleBatch:
    """Create a batch of test events."""
    events = [EventSample(id=i, value=f"test-{i}") for i in range(count)]
    return SampleBatch(ts=time.time(), events=events)


def create_test_block_event(
    event_type: type[BlockStored] | type[BlockReused],
) -> BlockStored | BlockReused:
    return event_type(
        block_hashes=[b"\xab" * 32],
        parent_block_hash=b"\xcd" * 32,
        token_ids=[1, 2, 3, 4],
        block_size=4,
        lora_id=7,
        medium="GPU",
        lora_name="adapter",
        extra_keys=[("adapter", "cache-salt")],
        group_idx=2,
        kv_cache_spec_kind="sliding_window",
        kv_cache_spec_sliding_window=128,
        locality="LOCAL",
        ownership="primary",
        session_id="session-1",
        lookahead_token_ids=[[5, 6]],
    )


def test_basic_publishing(publisher, subscriber):
    """Test basic event publishing works."""
    test_batch = create_test_events(5)
    publisher.publish(test_batch)

    result = subscriber.receive_one(timeout=1000)
    assert result is not None, "No message received"

    seq, received = result
    assert seq == 0, "Sequence number mismatch"
    assert received.ts == pytest.approx(test_batch.ts, abs=0.1), "Timestamp mismatch"
    assert len(received.events) == len(test_batch.events), "Number of events mismatch"

    for i, event in enumerate(received.events):
        assert event.id == i, "Event id mismatch"
        assert event.value == f"test-{i}", "Event value mismatch"


def test_multiple_events(publisher, subscriber):
    """Test publishing and receiving multiple event batches."""
    for _ in range(10):
        batch = create_test_events(2)
        publisher.publish(batch)

    received = []
    for _ in range(10):
        data = subscriber.receive_one(timeout=100)
        if data:
            received.append(data)

    assert len(received) == 10, "Number of messages mismatch"
    seqs = [seq for seq, _ in received]
    assert seqs == list(range(10)), "Sequence numbers mismatch"


def test_replay_mechanism(publisher, subscriber):
    """Test the replay mechanism works correctly."""
    for _ in range(19):
        batch = create_test_events(1)
        publisher.publish(batch)

    # Drain live events to ensure publisher has buffered them.
    for _ in range(19):
        assert subscriber.receive_one(timeout=1000) is not None

    subscriber.request_replay(10)

    replayed = subscriber.receive_replay()

    assert len(replayed) == 9, (
        f"Expected 9 replayed messages (seq 10-18), got {len(replayed)}"
    )
    seqs = [seq for seq, _ in replayed]
    assert seqs == list(range(10, 19)), "Replayed sequences should be 10-18"


def test_replay_includes_topic(publisher, subscriber, publisher_config):
    """Test that replay responses include the topic, matching PUB format."""
    for _ in range(5):
        publisher.publish(create_test_events(1))

    # Drain live events to ensure publisher has processed them.
    for _ in range(5):
        assert subscriber.receive_one(timeout=1000) is not None

    subscriber.request_replay(0)

    # receive_replay unpacks (topic, seq, payload) and asserts
    # topic == publisher topic for each message.
    replayed = subscriber.receive_replay()
    assert len(replayed) == 5, f"Expected 5 replayed messages, got {len(replayed)}"
    seqs = [seq for seq, _ in replayed]
    assert seqs == list(range(5)), "Replayed sequences should be 0-4"


def test_full_replay_with_slow_subscriber(publisher_config, subscriber):
    """Repeated replays exceeding the default HWM must include every batch and
    marker, even after earlier replays leave ZMQ's read acknowledgements stale."""
    steps = publisher_config.buffer_steps = 2500
    publisher_config.hwm = steps + 1
    pub = EventPublisherFactory.create(publisher_config, DP_RANK)
    replay = subscriber.replay_sockets[0]
    batch = create_test_events(1)
    try:
        for _ in range(steps):
            pub.publish(batch)
        for _ in range(steps):
            assert subscriber.receive_one(timeout=1000) is not None

        for first_seq in range(4):
            subscriber.request_replay(0)
            assert replay.poll(1000), "Replay did not start"
            # Leave replay unread until the publisher sends another live batch:
            # the same thread must finish the entire replay burst before doing so.
            pub.publish(batch)
            assert subscriber.receive_one(timeout=1000) is not None

            for expected_seq in range(first_seq, first_seq + steps):
                assert replay.poll(1000), (
                    f"Replay {first_seq} stalled before seq {expected_seq}"
                )
                delimiter, topic, seq, payload = replay.recv_multipart()
                assert delimiter == b"" and topic == subscriber.topic_bytes
                assert int.from_bytes(seq, "big") == expected_seq
                assert payload
            assert replay.poll(1000), f"Replay {first_seq} missing end marker"
            assert replay.recv_multipart() == [
                b"",
                b"",
                ZmqEventPublisher.END_SEQ,
                b"",
            ]
    finally:
        pub.shutdown()


def test_buffer_limit(publisher, subscriber, publisher_config):
    """Test buffer limit behavior."""
    buffer_size = publisher_config.buffer_steps

    # Publish more events than the buffer can hold
    for _ in range(buffer_size + 10):
        batch = create_test_events(1)
        publisher.publish(batch)

    time.sleep(0.5)  # Need publisher to process above requests
    subscriber.request_replay(0)

    replayed = subscriber.receive_replay()

    assert len(replayed) == buffer_size, (
        f"Expected {buffer_size} replayed messages, got {len(replayed)}"
    )

    seqs = [seq for seq, _ in replayed]
    assert seqs == list(range(10, buffer_size + 10)), (
        "Should replay seq 11 through buffer_size+10"
    )


def test_topic_filtering(publisher_config):
    """Test that a subscriber only receives messages matching its topic filter."""
    publisher_config.replay_endpoint = None

    publisher_config.topic = "foo"
    pub = EventPublisherFactory.create(publisher_config, DP_RANK)

    from .conftest import MockSubscriber

    sub_foo = MockSubscriber(publisher_config.endpoint, None, "foo")
    sub_bar = MockSubscriber(publisher_config.endpoint, None, "bar")

    try:
        time.sleep(0.1)

        for _ in range(3):
            pub.publish(create_test_events(1))

        foo_received = [sub_foo.receive_one(timeout=200) for _ in range(3)]
        assert all(msg is not None for msg in foo_received), (
            "Subscriber with matching topic should receive messages"
        )

        bar_received = [sub_bar.receive_one(timeout=200) for _ in range(3)]
        assert all(msg is None for msg in bar_received), (
            "Subscriber with non-matching topic should receive no messages"
        )
    finally:
        pub.shutdown()
        sub_foo.close()
        sub_bar.close()


def test_high_volume(publisher, subscriber):
    """Test publishing and receiving a high volume of events."""
    num_batches = 10_000
    events_per_batch = 100

    # Publish events in a separate thread to not block
    def publish_events():
        for i in range(num_batches):
            batch = create_test_events(events_per_batch)
            publisher.publish(batch)
            # Small delay to avoid overwhelming
            if i % 100 == 0:
                time.sleep(0.01)

    received: list[tuple[int, SampleBatch]] = []

    publisher_thread = threading.Thread(target=publish_events)
    publisher_thread.start()

    start_time = time.time()
    while len(received) < num_batches:
        if time.time() - start_time > 10:  # Timeout after 10 seconds
            break

        result = subscriber.receive_one(timeout=100)
        if result:
            received.append(result)

    publisher_thread.join()

    assert len(received) >= num_batches * 0.9, "We should have received most messages"

    seqs = [seq for seq, _ in received]
    assert sorted(seqs) == seqs, "Sequence numbers should be in order"


def test_null_publisher():
    """Test that NullEventPublisher can be used without errors."""
    publisher = NullEventPublisher(DP_RANK)

    # This should not raise any errors
    batch = create_test_events(5)
    publisher.publish(batch)
    publisher.shutdown()


def test_data_parallel_rank_tagging(publisher_config):
    """Test that events are properly tagged with their data parallel rank."""
    publisher_config.topic = "foo"
    pub_0 = EventPublisherFactory.create(publisher_config, DP_RANK)
    pub_1 = EventPublisherFactory.create(publisher_config, DP_RANK + 1)

    # Hardcode the expected endpoints based on port offsetting behavior
    # Both ranks get offsets according to _offset_endpoint_port function
    base_endpoint = publisher_config.endpoint
    if "tcp://" in base_endpoint:
        # For TCP endpoints: tcp://localhost:5557 -> tcp://localhost:5557, tcp://localhost:5558
        expected_endpoint_0 = base_endpoint  # rank 0 gets port + 0 = same port
        expected_endpoint_1 = base_endpoint.replace(
            ":5557", ":5558"
        )  # rank 1 gets port + 1
    else:
        # For inproc endpoints: inproc://test -> inproc://test_dp0, inproc://test_dp1
        expected_endpoint_0 = base_endpoint  # rank 0 gets base
        expected_endpoint_1 = base_endpoint + "_dp1"  # rank 1 gets _dp1

    from .conftest import MockSubscriber

    sub_0 = MockSubscriber(expected_endpoint_0, None, publisher_config.topic)
    sub_1 = MockSubscriber(expected_endpoint_1, None, publisher_config.topic)

    try:
        time.sleep(0.1)  # Let publishers start up

        # Publish events from different ranks
        batch_0 = create_test_events(2)
        batch_1 = create_test_events(3)

        pub_0.publish(batch_0)
        pub_1.publish(batch_1)

        # Receive events from rank 0
        result_0 = sub_0.receive_one(timeout=200)
        assert result_0 is not None, "No message received from rank 0"
        seq_0, received_0 = result_0

        # Receive events from rank 1
        result_1 = sub_1.receive_one(timeout=200)
        assert result_1 is not None, "No message received from rank 1"
        seq_1, received_1 = result_1

        # Verify DP rank tagging
        assert received_0.data_parallel_rank == 0, (
            f"Expected DP rank 0, got {received_0.data_parallel_rank}"
        )
        assert received_1.data_parallel_rank == 1, (
            f"Expected DP rank 1, got {received_1.data_parallel_rank}"
        )

        # Verify event content is correct
        assert len(received_0.events) == 2, "Wrong number of events from rank 0"
        assert len(received_1.events) == 3, "Wrong number of events from rank 1"

    finally:
        pub_0.shutdown()
        pub_1.shutdown()
        sub_0.close()
        sub_1.close()


def test_event_publisher_factory(random_port):
    """Test event publisher factory creation behavior under different configurations."""
    from vllm.config.kv_events import KVEventsConfig
    from vllm.distributed.kv_events import ZmqEventPublisher

    # test config is None
    publisher = EventPublisherFactory.create(None, DP_RANK)
    assert isinstance(publisher, NullEventPublisher)
    publisher.shutdown()

    # test disable kv cache events
    config = KVEventsConfig(
        enable_kv_cache_events=False,
        publisher="zmq",  # Even if zmq is specified, should return NullEventPublisher
        endpoint="tcp://localhost:5557",
    )
    publisher = EventPublisherFactory.create(config, DP_RANK)
    assert isinstance(publisher, NullEventPublisher)
    publisher.shutdown()

    # test zmq publisher
    config = KVEventsConfig(
        enable_kv_cache_events=True,
        publisher="zmq",
        endpoint=f"tcp://*:{random_port}",
        replay_endpoint=f"tcp://*:{random_port + 100}",
    )
    publisher = EventPublisherFactory.create(config, DP_RANK + 1)
    assert isinstance(publisher, ZmqEventPublisher)
    resolved_config = publisher.get_publisher_config()
    assert resolved_config.endpoint == f"tcp://*:{random_port + 1}"
    assert resolved_config.replay_endpoint == f"tcp://*:{random_port + 101}"
    assert config.endpoint == f"tcp://*:{random_port}"
    publisher.shutdown()

    # test unknown publisher
    with pytest.raises(ValueError, match="Input should be"):
        KVEventsConfig(
            enable_kv_cache_events=True,
            publisher="unknown_publisher",
            endpoint="tcp://localhost:5557",
        )

    # test publisher not specified
    config = KVEventsConfig(
        enable_kv_cache_events=True,
        # publisher not specified, should default to "zmq"
        endpoint="tcp://localhost:5557",
    )
    publisher = EventPublisherFactory.create(config, DP_RANK)
    assert isinstance(publisher, ZmqEventPublisher)
    publisher.shutdown()


def test_ec_event_publisher_factory(random_port):
    """EC events use the same publisher plumbing as KV events."""
    from vllm.config.ec_events import ECEventsConfig

    # Disabled by default, even when a publisher is requested.
    config = ECEventsConfig(publisher="zmq")
    publisher = EventPublisherFactory.create(config, DP_RANK)
    assert isinstance(publisher, NullEventPublisher)
    publisher.shutdown()

    # A default config also resolves to the null publisher.
    publisher = EventPublisherFactory.create(ECEventsConfig(), DP_RANK)
    assert isinstance(publisher, NullEventPublisher)
    publisher.shutdown()

    config = ECEventsConfig(
        enable_ec_cache_events=True,
        endpoint=f"tcp://*:{random_port}",
        replay_endpoint=f"tcp://*:{random_port + 100}",
    )
    publisher = EventPublisherFactory.create(config, DP_RANK + 1)
    assert isinstance(publisher, ZmqEventPublisher)
    resolved_config = publisher.get_publisher_config()
    assert isinstance(resolved_config, ECEventsConfig)
    assert resolved_config.endpoint == f"tcp://*:{random_port + 1}"
    assert resolved_config.replay_endpoint == f"tcp://*:{random_port + 101}"
    assert config.endpoint == f"tcp://*:{random_port}"
    publisher.shutdown()


def test_ec_event_batch_roundtrip():
    """EC events survive msgpack encode/decode like KV events do."""
    from vllm.distributed.ec_transfer.ec_events import (
        AllECCleared,
        ECEventBatch,
        ECRemoved,
        ECStored,
    )

    events = [
        ECStored(mm_hashes=["mm-a", "mm-b"], medium="GPU"),
        ECRemoved(mm_hashes=["mm-c"], medium="CPU"),
        AllECCleared(),
    ]
    batch = ECEventBatch(ts=123.0, events=events)

    decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(batch), type=ECEventBatch)

    assert decoded.ts == 123.0
    assert decoded.events == events


def test_kv_event_batch_roundtrip_with_reused_blocks():
    """Mixed batches preserve reuse tags and the complete block payload."""
    batch = KVEventBatch(
        ts=123.0,
        events=[
            create_test_block_event(BlockStored),
            create_test_block_event(BlockReused),
            BlockRemoved(block_hashes=[b"\xab" * 32], medium="GPU", group_idx=2),
            AllBlocksCleared(),
        ],
        data_parallel_rank=2,
    )
    payload = msgspec.msgpack.encode(batch)

    assert msgspec.msgpack.decode(payload, type=KVEventBatch) == batch
    assert msgspec.msgpack.decode(payload)[1][1]["type"] == "BlockReused"


def test_kv_event_subscriber_decodes_reused_blocks():
    """The standalone subscriber understands both block announcement types."""
    from examples.features.kv_events import kv_events_subscriber

    batch = KVEventBatch(
        ts=123.0,
        events=[
            create_test_block_event(BlockStored),
            create_test_block_event(BlockReused),
        ],
    )
    decoded = msgspec.msgpack.decode(
        msgspec.msgpack.encode(batch), type=kv_events_subscriber.KVEventBatch
    )

    assert decoded.ts == batch.ts
    assert msgspec.to_builtins(decoded.events) == msgspec.to_builtins(batch.events)
    assert isinstance(decoded.events[1], kv_events_subscriber.BlockReused)
    assert not isinstance(decoded.events[1], kv_events_subscriber.BlockStored)


def test_legacy_kv_event_decoder_requires_upgrade_for_reuse():
    """Adding a new tag does not make reuse transparent to older decoders."""

    class LegacyKVEventBatch(EventBatch):
        events: list[BlockStored | BlockRemoved | AllBlocksCleared]

    batch = KVEventBatch(ts=123.0, events=[create_test_block_event(BlockStored)])
    decoded = msgspec.msgpack.decode(
        msgspec.msgpack.encode(batch), type=LegacyKVEventBatch
    )
    assert decoded.events == batch.events

    batch.events.append(create_test_block_event(BlockReused))
    with pytest.raises(msgspec.ValidationError, match="BlockReused"):
        msgspec.msgpack.decode(msgspec.msgpack.encode(batch), type=LegacyKVEventBatch)


def test_kv_event_aggregator_keeps_store_and_reuse_separate():
    """A store vote and a reuse vote must not form a false worker quorum."""
    stored = create_test_block_event(BlockStored)
    reused = create_test_block_event(BlockReused)
    assert not isinstance(reused, BlockStored)
    aggregator = KVEventAggregator(num_workers=2)
    aggregator.add_events([stored])
    aggregator.add_events([reused])
    assert aggregator.get_common_events() == []

    aggregator.add_events([stored, reused])
    assert aggregator.get_common_events() == [stored, reused]


@pytest.mark.parametrize("publisher_config", ["tcp"], indirect=True)
def test_llm_full_report_publishes_reused_prefix(vllm_runner, publisher_config):
    """Real inference publishes reuse, not another store, for an adopted prefix."""
    from vllm import SamplingParams

    from .conftest import MockSubscriber

    assert publisher_config.replay_endpoint is not None
    subscriber = MockSubscriber(
        publisher_config.endpoint.replace("*", "127.0.0.1"),
        publisher_config.replay_endpoint.replace("*", "127.0.0.1"),
        publisher_config.topic,
        decode_type=KVEventBatch,
    )

    def receive_batch(
        event_type: type[BlockStored] | type[BlockReused], first_seq: int
    ) -> tuple[int, KVEventBatch]:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            subscriber.request_replay(first_seq)
            for seq, batch in subscriber.receive_replay():
                if any(isinstance(event, event_type) for event in batch.events):
                    return seq, batch
        raise AssertionError(f"Timed out waiting for {event_type.__name__} over ZMQ")

    try:
        with vllm_runner(
            "facebook/opt-125m",
            max_model_len=64,
            max_num_seqs=1,
            max_num_batched_tokens=64,
            block_size=16,
            enforce_eager=True,
            enable_prefix_caching=True,
            prefix_cache_retention_interval=None,
            kv_events_config=publisher_config,
        ) as model:
            llm = model.get_llm()
            params = SamplingParams(
                max_tokens=1,
                temperature=0,
                extra_args={"kv_cache_report_mode": "full"},
            )
            prompt = {"prompt_token_ids": list(range(32))}
            llm.generate([prompt], params, use_tqdm=False)
            prime_seq, prime_batch = receive_batch(BlockStored, 0)
            stored = next(
                event for event in prime_batch.events if isinstance(event, BlockStored)
            )
            assert len(stored.block_hashes) == 2

            llm.generate([prompt], params, use_tqdm=False)
            _, batch = receive_batch(BlockReused, prime_seq + 1)
            reused = [event for event in batch.events if isinstance(event, BlockReused)]
            assert len(reused) == 1
            assert reused[0].block_hashes == stored.block_hashes[:1]
            assert reused[0].token_ids == list(range(16))
            assert reused[0].parent_block_hash is None
            assert reused[0].group_idx == stored.group_idx
            assert reused[0].kv_cache_spec_kind == stored.kv_cache_spec_kind
            assert [
                block_hash
                for event in batch.events
                if isinstance(event, BlockStored)
                for block_hash in event.block_hashes
            ] == stored.block_hashes[1:]
    finally:
        subscriber.close()


def test_default_endpoints_do_not_collide_across_dp_ranks():
    """KV ranks shift 5557/5558 up by rank; EC must stay outside that block."""
    from vllm.config.ec_events import ECEventsConfig
    from vllm.config.kv_events import KVEventsConfig
    from vllm.distributed.kv_events import ZmqEventPublisher

    kv_config = KVEventsConfig(
        enable_kv_cache_events=True, replay_endpoint="tcp://*:5558"
    )
    ec_config = ECEventsConfig(enable_ec_cache_events=True)

    assert kv_config.publisher == ec_config.publisher == "zmq"

    def bound_ports(config, ranks):
        ports = set()
        for rank in ranks:
            for endpoint in (config.endpoint, config.replay_endpoint):
                offset = ZmqEventPublisher.offset_endpoint_port(endpoint, rank)
                if offset is not None:
                    ports.add(int(offset.rsplit(":", 1)[1]))
        return ports

    kv_ports = bound_ports(kv_config, range(1000))
    ec_ports = bound_ports(ec_config, range(1000))
    assert kv_ports.isdisjoint(ec_ports)


def test_kv_and_ec_event_streams_run_together_across_dp_ranks(random_port):
    """Every DP rank of both streams binds its own port and decodes its own
    batch type, with no cross-talk between the two streams."""
    from vllm.config.ec_events import ECEventsConfig
    from vllm.config.kv_events import KVEventsConfig
    from vllm.distributed.ec_transfer.ec_events import AllECCleared, ECEventBatch

    from .conftest import MockSubscriber

    ranks = list(range(3))
    # Mirror the defaults: EC sits one 1000-port block above KV.
    kv_config = KVEventsConfig(
        enable_kv_cache_events=True,
        endpoint=f"tcp://*:{random_port}",
        replay_endpoint=None,
        topic="kv",
    )
    ec_config = ECEventsConfig(
        enable_ec_cache_events=True,
        endpoint=f"tcp://*:{random_port + 1000}",
        replay_endpoint=None,
        topic="ec",
    )
    kv_pubs = [EventPublisherFactory.create(kv_config, rank) for rank in ranks]
    ec_pubs = [EventPublisherFactory.create(ec_config, rank) for rank in ranks]
    kv_sub = MockSubscriber(
        [f"tcp://127.0.0.1:{random_port + rank}" for rank in ranks], None, "kv"
    )
    ec_sub = MockSubscriber(
        [f"tcp://127.0.0.1:{random_port + 1000 + rank}" for rank in ranks],
        None,
        "ec",
        decode_type=ECEventBatch,
    )
    try:
        time.sleep(0.1)
        kv_ranks: set[int] = set()
        ec_ranks: set[int] = set()
        deadline = time.time() + 10
        while (
            kv_ranks != set(ranks) or ec_ranks != set(ranks)
        ) and time.time() < deadline:
            for rank, kv_pub, ec_pub in zip(ranks, kv_pubs, ec_pubs):
                kv_pub.publish(KVEventBatch(ts=float(rank), events=[]))
                ec_pub.publish(ECEventBatch(ts=float(rank), events=[AllECCleared()]))
            while (result := kv_sub.receive_one(timeout=100)) is not None:
                kv_ranks.add(result[1].data_parallel_rank)
            while (result := ec_sub.receive_one(timeout=100)) is not None:
                ec_ranks.add(result[1].data_parallel_rank)

        assert kv_ranks == set(ranks)
        assert ec_ranks == set(ranks)
    finally:
        for pub in kv_pubs + ec_pubs:
            pub.shutdown()
        kv_sub.close()
        ec_sub.close()


@pytest.mark.parametrize(
    ("endpoint", "expected"),
    [("tcp://*:5557", "tcp://*:5558"), ("tcp://*:0", "tcp://*:0")],
)
def test_offset_endpoint_port_keeps_port_zero(endpoint, expected):
    """Port 0 is not offset: every rank asks the OS for its own port."""
    from vllm.distributed.kv_events import ZmqEventPublisher

    assert ZmqEventPublisher.offset_endpoint_port(endpoint, 1) == expected


@pytest.mark.parametrize("node_ip", ["127.0.0.1", "::1"])
def test_ephemeral_publishers_report_bound_endpoints(monkeypatch, node_ip):
    """Two ranks binding tcp://*:0 get distinct OS-assigned ports on this
    node's IP and report endpoints a subscriber can use for events and replay."""
    from vllm.config.kv_events import KVEventsConfig
    from vllm.distributed import kv_events
    from vllm.utils.network_utils import split_zmq_path

    from .conftest import MockSubscriber

    monkeypatch.setattr(kv_events, "get_ip", lambda: node_ip)
    config = KVEventsConfig(
        enable_kv_cache_events=True,
        publisher="zmq",
        endpoint="tcp://*:0",
        replay_endpoint="tcp://*:0",
        topic="kv",
    )
    pubs = [EventPublisherFactory.create(config, rank) for rank in range(2)]
    try:
        endpoints = []
        for pub in pubs:
            resolved = pub.get_publisher_config()
            assert resolved is not None
            endpoints += [resolved.endpoint, resolved.replay_endpoint]
        hosts_ports = {split_zmq_path(e)[1:] for e in endpoints}
        assert {h for h, _ in hosts_ports} == {node_ip}
        assert len(hosts_ports) == 4 and "0" not in {p for _, p in hosts_ports}
        assert config.endpoint == "tcp://*:0"

        sub = MockSubscriber(endpoints[::2], endpoints[1::2], topic="kv")
        try:
            # PUB/SUB drops messages sent before the subscription lands, so
            # keep publishing until both ranks are heard.
            ranks: set[int] = set()
            deadline = time.time() + 10
            while ranks != {0, 1} and time.time() < deadline:
                for pub in pubs:
                    pub.publish(create_test_events(1))
                while (result := sub.receive_one(timeout=100)) is not None:
                    ranks.add(result[1].data_parallel_rank)
            assert ranks == {0, 1}
            sub.request_replay(0, socket_idx=1)
            assert sub.receive_replay(socket_idx=1)
        finally:
            sub.close()
    finally:
        for pub in pubs:
            pub.shutdown()


@pytest.mark.parametrize("node_ip", ["0.0.0.0", "::"])
def test_ephemeral_bind_needs_a_node_ip(monkeypatch, node_ip):
    """tcp://*:0 is advertised as this node's IP; with no usable IP the
    publisher refuses instead of reporting a wildcard."""
    from vllm.config.kv_events import KVEventsConfig
    from vllm.distributed import kv_events

    monkeypatch.setattr(kv_events, "get_ip", lambda: node_ip)
    config = KVEventsConfig(
        enable_kv_cache_events=True, publisher="zmq", endpoint="tcp://*:0"
    )
    with pytest.raises(ValueError, match="VLLM_HOST_IP"):
        EventPublisherFactory.create(config, DP_RANK)


def test_frontend_endpoint_carries_the_same_stream(random_port, tmp_path):
    """The private address a Rust frontend asks for carries the same batches
    and sequence numbers as the configured endpoint."""
    from vllm.config.kv_events import KVEventsConfig

    from .conftest import MockSubscriber

    frontend_endpoint = f"ipc://{tmp_path}/kv"
    config = KVEventsConfig(
        enable_kv_cache_events=True,
        publisher="zmq",
        endpoint=f"tcp://*:{random_port}",
        topic="kv",
    )
    config._frontend_endpoint = frontend_endpoint
    publisher = EventPublisherFactory.create(config, DP_RANK)
    resolved = publisher.get_publisher_config()
    assert isinstance(resolved, KVEventsConfig)
    assert resolved._frontend_endpoint == frontend_endpoint

    user = MockSubscriber(f"tcp://127.0.0.1:{random_port}", topic="kv")
    frontend = MockSubscriber(frontend_endpoint, topic="kv")
    try:
        # PUB/SUB drops messages sent before the subscription lands.
        deadline = time.time() + 10
        while time.time() < deadline:
            publisher.publish(create_test_events(1))
            if user.receive_one(timeout=100) and frontend.receive_one(timeout=100):
                break
        for _ in range(3):
            publisher.publish(create_test_events(1))
        for sub in (user, frontend):
            while sub.receive_one(timeout=500) is not None:
                pass
        user_seqs = [seq for seq, _ in user.received_msgs]
        frontend_seqs = [seq for seq, _ in frontend.received_msgs]
        assert user_seqs[-4:] == frontend_seqs[-4:]
    finally:
        user.close()
        frontend.close()
        publisher.shutdown()
    assert not (tmp_path / "kv").exists()

    # With KV events off, the frontend's address is not bound.
    config.enable_kv_cache_events = False
    config._frontend_endpoint = f"ipc://{tmp_path}/kv-off"
    assert isinstance(EventPublisherFactory.create(config, DP_RANK), NullEventPublisher)
    assert not (tmp_path / "kv-off").exists()
