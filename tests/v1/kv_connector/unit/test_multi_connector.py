# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import filecmp
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import msgspec
import pytest
import torch
import zmq

from tests.v1.kv_connector.unit.utils import (
    create_request,
    create_scheduler,
    create_vllm_config,
    maybe_update_block_size,
    set_mtp_config,
)
from vllm import LLM, SamplingParams
from vllm.config import KVEventsConfig, KVTransferConfig
from vllm.distributed.kv_events import (
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    KVEventBatch,
    KVEventSource,
)
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorHandshakeMetadata,
    SupportsHMA,
    supports_hma,
)
from vllm.distributed.kv_transfer.kv_connector.v1.example_connector import (
    ExampleConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorLogging,
    KVConnectorStats,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
    MultiKVConnectorPromMetrics,
    MultiKVConnectorStats,
    MultiKVConnectorWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
    NixlKVConnectorStats,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.core_client import InprocClient
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import (
    KVConnectorOutput,
    KVConnectorWorkerMetadata,
    ModelRunnerOutput,
)

MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"

PROMPT_CONTEXT = "Hi " * 100
PROMPTS = [
    PROMPT_CONTEXT + "Hello, my name is",
    PROMPT_CONTEXT + "The capital of France is",
]

SAMPLING_PARAMS = SamplingParams(temperature=0, max_tokens=20)


# Test connector with custom stats for testing MultiConnector
class MockConnectorStats(KVConnectorStats):
    """Mock stats class for testing."""

    pass


class MockConnector(KVConnectorBase_V1):
    """Mock connector for testing."""

    _supports_divergent_local_hybrid_hits = False

    def __new__(cls, *args, **kwargs):
        # mock all KVConnectorBase_V1 functions
        mock = MagicMock(spec_set=KVConnectorBase_V1)
        mock.supports_divergent_local_hybrid_hits = (
            cls._supports_divergent_local_hybrid_hits
        )
        mock.supports_transfer_polling = False
        # Override just build_kv_connector_stats
        mock.build_kv_connector_stats = cls.build_kv_connector_stats
        mock.get_kv_connector_stats.return_value = None
        mock.get_mem_pool_context.return_value = None
        return mock

    @classmethod
    def build_kv_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> KVConnectorStats | None:
        return MockConnectorStats(data=data) if data is not None else None

    def start_load_kv(self, forward_context, **kwargs):
        pass

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def wait_for_save(self):
        pass

    def build_connector_meta(self, scheduler_output):
        return None

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return (0, False)

    def update_state_after_alloc(self, request, blocks, num_tokens) -> None:
        pass


class MockHMAConnector(KVConnectorBase_V1, SupportsHMA):
    """Mock connector that supports HMA for testing."""

    _supports_divergent_local_hybrid_hits = False

    def __new__(cls, *args, **kwargs):
        mock = MagicMock(spec_set=cls)
        mock.supports_divergent_local_hybrid_hits = (
            cls._supports_divergent_local_hybrid_hits
        )
        mock.supports_transfer_polling = False
        mock.get_kv_connector_stats.return_value = None
        return mock

    def start_load_kv(self, forward_context, **kwargs):
        pass

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def wait_for_save(self):
        pass

    def build_connector_meta(self, scheduler_output):
        return None

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return (0, False)

    def update_state_after_alloc(self, request, blocks, num_tokens) -> None:
        pass

    def request_finished_all_groups(self, request, block_ids):
        return (False, None)


class LookaheadHashingTestConnector(ExampleConnector):
    """Minimal real connector for lookahead-hash protocol tests."""

    @classmethod
    def supports_lookahead_block_hashes(
        cls, kv_transfer_config: KVTransferConfig
    ) -> bool:
        return bool(
            kv_transfer_config.kv_connector_extra_config.get(
                "supports_lookahead_block_hashes", False
            )
        )


class EventTestConnector(ExampleConnector):
    """Real scheduler-side connector with an explicit event queue."""

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self.events = []
        self.drain_count = 0

    def add_event(self, event):
        self.events.append(event)

    def take_events(self):
        self.drain_count += 1
        events, self.events = self.events, []
        return events


class OpaqueEventTestConnector(EventTestConnector):
    """A plugin composite whose internal layout is outside MultiConnector."""

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self.sub_connectors = [EventTestConnector(vllm_config, role, kv_cache_config)]

    def take_events(self):
        for connector in self.sub_connectors:
            yield from connector.take_events()


class CPUOnlyMultiConnector(MultiConnector):
    def take_events(self):
        for event in dict.fromkeys(super().take_events()):
            if isinstance(event, (BlockStored, BlockRemoved)) and event.medium == "CPU":
                yield event
            elif isinstance(event, AllBlocksCleared):
                yield AllBlocksCleared(source=KVEventSource("producer-supplied"))


KVConnectorFactory.register_connector("EventAlias", __name__, "EventTestConnector")
KVConnectorFactory.register_connector(
    "OpaqueAlias", __name__, "OpaqueEventTestConnector"
)
KVConnectorFactory.register_connector(
    "CPUOnlyMultiConnector", __name__, "CPUOnlyMultiConnector"
)


def _event_connector_config(name="EventAlias"):
    return {"kv_connector": name, "kv_role": "kv_both"}


def _event_test_connector(
    children=None, enabled=True, name="EventAlias", metadata=True
):
    config = create_vllm_config(
        kv_connector=name if children is None else "MultiConnector",
        kv_connector_extra_config={} if children is None else {"connectors": children},
        disable_hybrid_kv_cache_manager=True,
    )
    config.kv_events_config = KVEventsConfig(
        enable_kv_cache_events=enabled,
        **({} if metadata is None else {"enable_kv_event_metadata": metadata}),
    )
    return KVConnectorFactory.create_connector(
        config,
        KVConnectorRole.SCHEDULER,
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]),
    )


def _source_test_events():
    source = KVEventSource("producer-supplied", "wrong-name")
    return [
        BlockStored(
            block_hashes=[1],
            parent_block_hash=None,
            token_ids=[2, 3],
            block_size=2,
            lora_id=None,
            medium="CPU",
            lora_name=None,
            extra_keys=[("tenant",)],
            group_idx=1,
            locality="REMOTE",
            ownership="tier-a",
            session_id="session-a",
            lookahead_token_ids=[[4]],
            sharing_scope="shared",
            source=source,
        ),
        BlockRemoved([1], "CPU", sharing_scope="instance", source=source),
        AllBlocksCleared(source=source),
    ]


@pytest.mark.cpu_test
def test_connector_metadata_copies_events_and_reuses_configured_source():
    connector = _event_test_connector()
    originals = _source_test_events()
    original_hashes = [hash(event) for event in originals]
    for event in originals:
        connector.add_event(event)
    attributed = list(connector.take_events_with_metadata())

    assert len(attributed) == len(originals)
    for original, event in zip(originals, attributed):
        assert event is not original
        assert event.source == KVEventSource("connector/0", "EventAlias")
        assert event.source is attributed[0].source
        assert original.source == KVEventSource("producer-supplied", "wrong-name")
        for field in original.__struct_fields__:
            if field != "source":
                assert getattr(event, field) == getattr(original, field)
                if isinstance(getattr(original, field), list):
                    assert getattr(event, field) is getattr(original, field)
    assert [hash(event) for event in originals] == original_hashes
    connector.add_event(originals[0])
    assert list(connector.take_events_with_metadata())[0].source is attributed[0].source
    assert list(connector.take_events_with_metadata()) == []
    assert connector.drain_count == 3


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "nested", [None, "MultiConnector", "LastHandshakeMultiConnector"]
)
def test_multi_connector_metadata_preserves_config_positions_and_drain_order(nested):
    children = [_event_connector_config(), _event_connector_config()]
    if nested:
        children[1] = {
            "kv_connector": nested,
            "kv_connector_module_path": __name__,
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "connectors": [
                    _event_connector_config(),
                    _event_connector_config(),
                ]
            },
        }
    connector = _event_test_connector(children)
    first, second = connector.sub_connectors
    leaves = [first, *second.sub_connectors] if nested else [first, second]
    events = _source_test_events()
    for leaf in (leaves[0], leaves[-1]):
        for event in events:
            leaf.add_event(event)
    attributed = list(connector.take_events_with_metadata())
    expected_ids = ["connector/0"] * 3 + [
        "connector/1/1" if nested else "connector/1"
    ] * 3
    assert [event.source.source_id for event in attributed] == expected_ids
    expected_types = [type(event) for event in events] * 2
    assert [type(event) for event in attributed] == expected_types
    assert all(event.source.connector_name == "EventAlias" for event in attributed)
    assert all(leaf.drain_count == 1 for leaf in leaves)
    for leaf in leaves:
        leaf.add_event(events[0])
    next_batch = list(connector.take_events_with_metadata())
    assert [event.source.source_id for event in next_batch] == (
        ["connector/0", "connector/1/0", "connector/1/1"]
        if nested
        else ["connector/0", "connector/1"]
    )
    assert next_batch[0].source is attributed[0].source
    assert next_batch[-1].source is attributed[-1].source
    assert all(leaf.drain_count == 2 for leaf in leaves)


@pytest.mark.cpu_test
@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize(
    ("enabled", "metadata"), [(False, True), (True, None), (True, False)]
)
def test_connector_metadata_disabled_returns_original_events(multi, enabled, metadata):
    connector = _event_test_connector(
        [_event_connector_config()] if multi else None,
        enabled=enabled,
        metadata=metadata,
    )
    leaf = connector.sub_connectors[0] if multi else connector
    event = _source_test_events()[0]
    leaf.add_event(event)
    assert list(connector.take_events_with_metadata()) == [event]
    leaf.add_event(event)
    assert list(connector.take_events_with_metadata())[0] is event
    assert leaf.drain_count == 2


@pytest.mark.cpu_test
def test_opaque_connector_metadata_does_not_infer_internal_source_paths():
    connector = _event_test_connector(name="OpaqueAlias")
    event = _source_test_events()[0]
    connector.sub_connectors[0].add_event(event)
    attributed = list(connector.take_events_with_metadata())
    assert len(attributed) == 1
    assert attributed[0].source == KVEventSource("connector/0", "OpaqueAlias")
    assert event.source.source_id == "producer-supplied"


@pytest.mark.cpu_test
def test_nested_custom_multi_connector_events_use_its_configured_position():
    child = {
        **_event_connector_config("CPUOnlyMultiConnector"),
        "kv_connector_extra_config": {"connectors": [_event_connector_config()]},
    }
    connector = _event_test_connector([_event_connector_config(), child])
    connector.sub_connectors[1].sub_connectors[0].add_event(AllBlocksCleared())
    assert list(connector.take_events_with_metadata()) == [
        AllBlocksCleared(source=KVEventSource("connector/1", "CPUOnlyMultiConnector"))
    ]


def publish_test_events_with_scheduler(
    tmp_path,
    originals,
    metadata,
    *,
    native_stores=False,
    publisher_name=None,
    connector_name="MultiConnector",
):
    """Publish real producer events through scheduler collection and ZMQ replay."""
    from uuid import uuid4

    config = create_vllm_config(
        kv_connector=connector_name,
        kv_connector_extra_config={
            "connectors": [_event_connector_config(), _event_connector_config()]
        },
        disable_hybrid_kv_cache_manager=True,
    )
    endpoint = f"inproc://{tmp_path}-{uuid4().hex}"
    config.kv_events_config = KVEventsConfig(
        enable_kv_cache_events=True,
        endpoint=endpoint,
        replay_endpoint=endpoint + "-replay",
        **({} if metadata is None else {"enable_kv_event_metadata": metadata}),
    )
    if publisher_name is not None:
        config.kv_events_config.publisher = publisher_name
    scheduler = create_scheduler(config, num_blocks=10)
    replay = zmq.Context.instance().socket(zmq.DEALER)
    replay.connect(endpoint + "-replay")
    try:
        for _ in range(2):
            runtime_config = scheduler.get_kv_event_publisher_config()
            assert runtime_config is not None
            assert runtime_config.enable_kv_event_metadata is bool(metadata)
            assert runtime_config.endpoint == endpoint
            assert runtime_config.replay_endpoint == endpoint + "-replay"
        connector = scheduler.get_kv_connector()
        assert isinstance(connector, MultiConnector)
        first, second = connector.sub_connectors
        assert isinstance(first, EventTestConnector)
        assert isinstance(second, EventTestConnector)
        leaves = (first, second)
        for leaf in leaves:
            for event in originals:
                leaf.add_event(event)
        if native_stores:
            manager = scheduler.kv_cache_manager
            block_size = config.cache_config.block_size
            for index in range(2):
                request = create_request(
                    request_id=index + 1,
                    num_tokens=9 * block_size,
                    block_size=block_size,
                )
                assert manager.allocate_slots(request, 9 * block_size) is not None
                manager.free(request)
        assert scheduler.reset_prefix_cache()
        scheduler.update_from_output(
            scheduler.schedule(), ModelRunnerOutput(req_ids=[])
        )
        deadline = time.monotonic() + 5
        published: list[KVEventBatch] = []
        while not published and time.monotonic() < deadline:
            replay.send_multipart([b"", (0).to_bytes(8, "big")])
            while time.monotonic() < deadline:
                assert replay.poll(1000), "Timed out waiting for scheduler event replay"
                _, _, _, payload = replay.recv_multipart()
                if not payload:
                    break
                published.append(msgspec.msgpack.decode(payload, type=KVEventBatch))
        assert len(published) == 1
        assert all(leaf.drain_count == 1 for leaf in leaves)
        return published[0]
    finally:
        replay.close(linger=0)
        scheduler.shutdown()


@pytest.mark.cpu_test
@pytest.mark.parametrize("metadata", [None, False, True])
@pytest.mark.parametrize("payload_kind", ["full", "placeholder", "mooncake"])
def test_scheduler_metadata_attributes_native_and_connector_events(
    tmp_path, metadata, payload_kind
):
    """Suppression preserves payloads and duplicate configured producer occurrences."""
    from tests.distributed.test_kv_cache_events import _STRICT_PRE_METADATA_EVENT

    originals = _source_test_events()
    if payload_kind == "placeholder":
        originals[0] = msgspec.structs.replace(
            originals[0], token_ids=[], block_size=0, parent_block_hash=None
        )
    elif payload_kind == "mooncake":
        originals[0] = msgspec.structs.replace(originals[0], medium="cpu")
    original_bytes = [msgspec.msgpack.encode(event) for event in originals]
    events = publish_test_events_with_scheduler(
        tmp_path, originals, metadata, native_stores=True
    ).events
    native, connector_events = events[:-6], events[-6:]
    assert [type(event) for event in native] == (
        [BlockStored] + [BlockRemoved] * 9 + [BlockStored, AllBlocksCleared]
    )
    assert all(
        event.source == (KVEventSource("cache_manager") if metadata else None)
        for event in native
    )
    for event in native[:-1]:
        assert event.medium == "GPU"
        assert event.sharing_scope == ("instance" if metadata else None)
    assert "sharing_scope" not in native[-1].__struct_fields__
    assert [type(event) for event in connector_events] == [
        type(event) for event in originals + originals
    ]
    for index, (original, published_event) in enumerate(
        zip(originals + originals, connector_events)
    ):
        fields = msgspec.to_builtins(published_event)
        expected = msgspec.to_builtins(original)
        expected.pop("source")
        if metadata:
            expected["source"] = {
                "source_id": f"connector/{index // len(originals)}",
                "connector_name": "EventAlias",
            }
        else:
            expected.pop("sharing_scope", None)
        assert fields == expected
        for field in original.__struct_fields__:
            if isinstance(getattr(original, field), list):
                assert getattr(original, field) == getattr(published_event, field)
    if not metadata:
        for event in events:
            msgspec.msgpack.decode(
                msgspec.msgpack.encode(event), type=_STRICT_PRE_METADATA_EVENT
            )
    assert [msgspec.msgpack.encode(event) for event in originals] == original_bytes
    assert all(event.source.source_id == "producer-supplied" for event in originals)


@pytest.mark.cpu_test
@pytest.mark.parametrize("metadata", [False, True])
def test_scheduler_metadata_preserves_multi_connector_event_filter(tmp_path, metadata):
    batch = publish_test_events_with_scheduler(
        tmp_path,
        [
            BlockRemoved([1], "CPU", source=KVEventSource("producer-supplied")),
            BlockRemoved([2], "STORAGE"),
            AllBlocksCleared(),
        ],
        metadata,
        connector_name="CPUOnlyMultiConnector",
    )
    source = KVEventSource("connector/0", "CPUOnlyMultiConnector") if metadata else None
    assert batch.events == [
        AllBlocksCleared(source=KVEventSource("cache_manager") if metadata else None),
        BlockRemoved([1], "CPU", source=source),
        AllBlocksCleared(source=source),
    ]


@pytest.mark.cpu_test
@pytest.mark.parametrize("metadata", [False, True])
def test_scheduler_metadata_runtime_config_with_copying_custom_publisher(
    tmp_path, metadata
):
    """Framework discovery retains its setting with fresh plugin config copies."""
    from dataclasses import replace
    from uuid import uuid4

    from vllm.distributed.kv_events import EventPublisherFactory, ZmqEventPublisher

    class CopyingConfigPublisher(ZmqEventPublisher):
        def get_publisher_config(self):
            return replace(super().get_publisher_config())

    name = f"copying-config-{uuid4().hex}"
    EventPublisherFactory.register_publisher(name, CopyingConfigPublisher)
    batch = publish_test_events_with_scheduler(
        tmp_path, _source_test_events(), metadata, publisher_name=name
    )
    assert len(batch.events) == 7
    assert all((event.source is not None) is metadata for event in batch.events)


class MockDivergentHMAConnector(MockHMAConnector):
    _supports_divergent_local_hybrid_hits = True


@dataclass
class HandshakeTestMetadata(KVConnectorHandshakeMetadata):
    agent: str


class HandshakeTestConnector(ExampleConnector):
    """Real connector that reports handshake metadata and accepts it from every
    PP stage, as NixlConnector does."""

    def get_handshake_metadata(self) -> KVConnectorHandshakeMetadata | None:
        return HandshakeTestMetadata(
            agent=self._kv_transfer_config.get_from_extra_config("agent", "")
        )

    def set_xfer_handshake_metadata_pp_aware(
        self, metadata: dict[tuple[int, int], KVConnectorHandshakeMetadata]
    ) -> None:
        self.received_handshake_metadata = metadata


def _handshake_child(agent: str) -> dict[str, Any]:
    return {
        "kv_connector": "HandshakeTestConnector",
        "kv_role": "kv_both",
        "kv_connector_module_path": __name__,
        "kv_connector_extra_config": {"agent": agent},
    }


class LastHandshakeMultiConnector(MultiConnector):
    """Reports only its last sub-connector's handshake metadata, as Dynamo's
    PdConnector does for NIXL."""

    def get_handshake_metadata(self) -> KVConnectorHandshakeMetadata | None:
        return self._connectors[-1].get_handshake_metadata()


# Register mock connectors
KVConnectorFactory.register_connector("MockConnector", __name__, MockConnector.__name__)
KVConnectorFactory.register_connector(
    "MockHMAConnector", __name__, MockHMAConnector.__name__
)
KVConnectorFactory.register_connector(
    "MockDivergentHMAConnector",
    __name__,
    MockDivergentHMAConnector.__name__,
)


def _lookahead_connector_config(supported: bool) -> dict[str, Any]:
    return {
        "kv_connector": "LookaheadHashingTestConnector",
        "kv_role": "kv_both",
        "kv_connector_module_path": __name__,
        "kv_connector_extra_config": {
            "supports_lookahead_block_hashes": supported,
        },
    }


def test_register_finished_partial_tail_notifies_every_connector():
    connector = object.__new__(MultiConnector)
    first = MagicMock(spec_set=KVConnectorBase_V1)
    second = MagicMock(spec_set=KVConnectorBase_V1)
    first.register_finished_partial_tail.return_value = True
    second.register_finished_partial_tail.return_value = False
    connector._connectors = [first, second]
    request = MagicMock()
    block_ids = ([1], [2])
    offloads = [(1, 2, 12)]

    assert connector.register_finished_partial_tail(request, block_ids, offloads)
    first.register_finished_partial_tail.assert_called_once_with(
        request, block_ids, offloads
    )
    second.register_finished_partial_tail.assert_called_once_with(
        request, block_ids, offloads
    )


@pytest.fixture
def mc() -> MultiConnector:
    """MultiConnector using two mocked connectors."""
    mock_connector_config = {
        "kv_connector": "MockConnector",
        "kv_role": "kv_both",
        "kv_connector_module_path": "tests.v1.kv_connector.unit.test_multi_connector",
    }

    vllm_config = create_vllm_config(
        kv_connector="MultiConnector",
        kv_connector_extra_config={
            "connectors": [mock_connector_config, mock_connector_config],
        },
    )

    kv_cache_config = KVCacheConfig(
        num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]
    )

    mc = MultiConnector(
        vllm_config=vllm_config,
        role=KVConnectorRole.WORKER,
        kv_cache_config=kv_cache_config,
    )

    return mc


@pytest.mark.parametrize("chosen", [0, 1])
def test_loaded_groups_follow_the_connector_serving_the_request(mc, chosen):
    request = MagicMock(request_id="request")
    for i, connector in enumerate(mc._connectors):
        connector.get_num_new_matched_tokens.return_value = (
            (16, True) if i == chosen else (0, False)
        )
        connector.get_loaded_kv_cache_group_ids.return_value = (i,)

    assert mc.get_num_new_matched_tokens(request, 0) == (16, True)
    assert mc.get_loaded_kv_cache_group_ids(request) == (chosen,)
    mc._connectors[1 - chosen].get_loaded_kv_cache_group_ids.assert_not_called()


def test_multi_connector_mem_pool_context_none(mc: MultiConnector):
    assert mc.get_mem_pool_context() is None


def test_multi_connector_forwards_mem_pool_context(mc: MultiConnector):
    context = MagicMock()
    provider = MagicMock(spec_set=KVConnectorBase_V1)
    provider.get_mem_pool_context.return_value = context
    mc._connectors = [mc._connectors[0], provider]

    assert mc.get_mem_pool_context() is context
    provider.get_mem_pool_context.assert_called_once_with()


def test_multi_connector_rejects_multiple_mem_pool_contexts(mc: MultiConnector):
    providers = [
        MagicMock(spec_set=KVConnectorBase_V1),
        MagicMock(spec_set=KVConnectorBase_V1),
    ]
    for provider in providers:
        provider.get_mem_pool_context.return_value = MagicMock()
    mc._connectors = providers

    with pytest.raises(
        ValueError,
        match="Multiple connectors provide a KV cache memory pool",
    ):
        mc.get_mem_pool_context()


def test_cache_hit_sources_delegate_to_selected_connector(mc: MultiConnector):
    request = MagicMock(request_id="request")
    mc._requests_to_connector[request.request_id] = 1
    sources = {CacheHitSource.DISK: 32}
    selected_connector = mc._connectors[1]
    assert isinstance(selected_connector, MagicMock)
    selected_connector.get_external_cache_hit_sources.return_value = sources

    assert mc.get_external_cache_hit_sources(request, 32) is sources
    selected_connector.get_external_cache_hit_sources.assert_called_once_with(
        request, 32
    )


# Helper function to compare directories recursively
def _compare_directories(dir1: Path, dir2: Path) -> bool:
    """Compares two directories recursively for identical content."""
    dcmp = filecmp.dircmp(dir1, dir2)
    if dcmp.left_only or dcmp.right_only or dcmp.diff_files:
        print(f"Differences found between {dir1} and {dir2}:")
        print(f"  Left only: {dcmp.left_only}")
        print(f"  Right only: {dcmp.right_only}")
        print(f"  Different files: {dcmp.diff_files}")
        return False
    for sub_dir in dcmp.common_dirs:
        if not _compare_directories(dir1 / sub_dir, dir2 / sub_dir):
            return False
    return True


def test_multi_example_connector_consistency():
    """Tests that MultiConnector with two ExampleConnectors saves
    identical KV cache data to separate storage locations.
    """
    storage_1_path = Path("storage_1/")
    storage_2_path = Path("storage_2/")
    shutil.rmtree(storage_1_path, ignore_errors=True)
    shutil.rmtree(storage_2_path, ignore_errors=True)
    storage_1_path.mkdir()
    storage_2_path.mkdir()

    # Configure MultiConnector with two ExampleConnectors
    kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "connectors": [
                {
                    "kv_connector": "TestExampleConnector",
                    "kv_role": "kv_both",
                    "engine_id": "storage1-engine",
                    "kv_connector_extra_config": {
                        "shared_storage_path": str(storage_1_path),
                        "name": "storage1",
                    },
                    "kv_connector_module_path": "tests.v1.kv_connector.unit.utils",
                },
                {
                    "kv_connector": "TestExampleConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                        "shared_storage_path": str(storage_2_path),
                        "name": "storage2",
                    },
                    "kv_connector_module_path": "tests.v1.kv_connector.unit.utils",
                },
            ]
        },
    )

    block_size = maybe_update_block_size(16)
    expected_num_blocks = 2 if block_size == 64 else 7
    expected_num_matched_tokens = (expected_num_blocks - 1) * block_size
    llm = LLM(
        model=MODEL_NAME,
        enforce_eager=True,
        block_size=block_size,
        gpu_memory_utilization=0.5,
        kv_transfer_config=kv_transfer_config,
        async_scheduling=False,
    )
    # Run generation - this should trigger saving KV cache
    # Use a single prompt to avoid race conditions depending on the order of scheduling
    _ = llm.generate(PROMPTS[0], SAMPLING_PARAMS)

    # --- Verification ---

    # Check that both storage directories were populated
    local_subdirs = list(storage_1_path.iterdir())
    external_subdirs = list(storage_2_path.iterdir())

    assert len(local_subdirs) > 0, (
        f"Local storage path {storage_1_path} is empty after generation."
    )
    assert len(external_subdirs) > 0, (
        f"External storage path {storage_2_path} is empty after generation."
    )
    assert len(local_subdirs) == len(external_subdirs), (
        f"Mismatch in number of cache entries: "
        f"Local={len(local_subdirs)}, External={len(external_subdirs)}"
    )

    # The subdirectories should correspond to the prompt hashes
    # Since prompts are the same, the hash directories should be the same name
    local_subdir_names = sorted([d.name for d in local_subdirs])
    external_subdir_names = sorted([d.name for d in external_subdirs])
    assert local_subdir_names == external_subdir_names, (
        "Cache directory names do not match between local and external storage"
    )

    # Compare the contents of each corresponding cache directory
    for subdir_name in local_subdir_names:
        print(f"Comparing contents of cache directory: {subdir_name}")
        assert _compare_directories(
            storage_1_path / subdir_name, storage_2_path / subdir_name
        ), (
            f"Contents differ for cache directory '{subdir_name}' between "
            f"{storage_1_path} and {storage_2_path}"
        )

    events = get_connector_events()
    storage1_scheduler_events = _ignore_event_collection(events["storage1-SCHEDULER"])
    storage2_scheduler_events = _ignore_event_collection(events["storage2-SCHEDULER"])
    # The cache manager is bound, completion counts queried, and handshake
    # metadata exchanged before the request is enqueued.
    assert storage1_scheduler_events[:7] == [
        "bind_kv_cache_manager",
        "get_finished_count",
        "set_xfer_handshake_metadata_pp_aware",
        "on_new_request",
        "get_num_new_matched_tokens 0",
        f"update_state_after_alloc num_blocks=[{expected_num_blocks}] 0",
        "build_connector_meta",
    ]
    # Layer hooks run before the deferred load starts after the forward pass.
    expected_worker_prefix = [
        "get_mem_pool_context",
        "register_kv_caches",
        "set_host_xfer_buffer_ops",
        "on_kv_cache_ready",
        "get_handshake_metadata",
        "handle_preemptions",
        "bind_connector_metadata",
        "wait_for_layer_load",
        "save_kv_layer",
    ]
    for connector_name in ("storage1-WORKER", "storage2-WORKER"):
        worker_events = events[connector_name]
        assert worker_events[: len(expected_worker_prefix)] == expected_worker_prefix
        assert worker_events.index("start_load_kv") > worker_events.index(
            "save_kv_layer"
        )
    assert storage2_scheduler_events[:7] == [
        "bind_kv_cache_manager",
        "get_finished_count",
        "set_xfer_handshake_metadata_pp_aware",
        "on_new_request",
        "get_num_new_matched_tokens 0",
        f"update_state_after_alloc num_blocks=[{expected_num_blocks}] 0",
        "build_connector_meta",
    ]
    # Reset prefix cache or else we'll just get the tokens back from there.
    llm.reset_prefix_cache()

    # Run generation again - this should trigger loading from the first
    # connector.
    _ = llm.generate(PROMPTS[1], SAMPLING_PARAMS)

    events = get_connector_events()
    # get_num_new_matched_tokens will return new tokens from the first
    # connector (first nonzero match is chosen), so update_state_after_alloc
    # will report those external tokens on that one. Other connectors still
    # receive the request's real blocks but with 0 external tokens.
    storage1_scheduler_events = _events_from_request(
        _ignore_event_collection(events["storage1-SCHEDULER"])
    )
    storage2_scheduler_events = _events_from_request(
        _ignore_event_collection(events["storage2-SCHEDULER"])
    )
    assert storage1_scheduler_events[:4] == [
        "on_new_request",
        "get_num_new_matched_tokens 0",
        (
            "update_state_after_alloc "
            f"num_blocks=[{expected_num_blocks}] {expected_num_matched_tokens}"
        ),
        "build_connector_meta",
    ]
    assert storage2_scheduler_events[:4] == [
        "on_new_request",
        "get_num_new_matched_tokens 0",
        f"update_state_after_alloc num_blocks=[{expected_num_blocks}] 0",
        "build_connector_meta",
    ]

    # Delete storage1 connector state
    shutil.rmtree(storage_1_path)

    # Reset prefix cache or else we'll just get the tokens back from there.
    llm.reset_prefix_cache()

    # Run generation again - this should trigger loading from the first
    # connector.
    _ = llm.generate(PROMPTS[0], SAMPLING_PARAMS)

    events = get_connector_events()
    # get_num_new_matched_tokens will be called for both connectors but will
    # return 0 from the first connector, while the second connector has a hit.
    # Both connectors receive the request's real blocks, but only the chosen
    # (second) connector reports external tokens.
    storage1_scheduler_events = _events_from_request(
        _ignore_event_collection(events["storage1-SCHEDULER"])
    )
    storage2_scheduler_events = _events_from_request(
        _ignore_event_collection(events["storage2-SCHEDULER"])
    )
    assert storage1_scheduler_events[:4] == [
        "on_new_request",
        "get_num_new_matched_tokens 0",
        f"update_state_after_alloc num_blocks=[{expected_num_blocks}] 0",
        "build_connector_meta",
    ]
    assert storage2_scheduler_events[:4] == [
        "on_new_request",
        "get_num_new_matched_tokens 0",
        (
            "update_state_after_alloc "
            f"num_blocks=[{expected_num_blocks}] {expected_num_matched_tokens}"
        ),
        "build_connector_meta",
    ]

    # Clean up
    shutil.rmtree(storage_1_path)
    shutil.rmtree(storage_2_path)


def _ignore_event_collection(events: list[str]) -> list[str]:
    # Filter out per-step polling hooks that the scheduler calls repeatedly
    # and which are not meaningful state transitions for these assertions.
    ignored = {"get_kv_connector_stats", "has_pending_push_work", "take_events"}
    return [event for event in events if event not in ignored]


def _events_from_request(events: list[str]) -> list[str]:
    # The async engine-core can emit a trailing build_connector_meta from the
    # previous generation's final (idle) scheduler step. Depending on timing it
    # may be flushed into this window ahead of on_new_request, so anchor the
    # comparison on the new request's first event to avoid a flaky ordering.
    if "on_new_request" in events:
        return events[events.index("on_new_request") :]
    return events


def get_connector_events() -> dict[str, list[str]]:
    # Read in connector events and reset the files.
    import glob

    event_files = glob.glob(tempfile.gettempdir() + "/connector_*_events.log")
    connector_events = {}
    for fname in event_files:
        name = fname.split("connector_")[1].split("_events.log")[0]
        try:
            with open(fname, "r+") as f:
                connector_events[name] = [line.strip() for line in f if line.strip()]
                f.truncate(0)
        except Exception as e:
            print(f"[ERROR] Could not read connector events for {name}: {e}")

    return connector_events


@pytest.mark.cpu_test
def test_multi_connector_child_engine_ids():
    connectors = [
        {
            "kv_connector": "ExampleConnector",
            "kv_role": "kv_both",
            "engine_id": "child-engine",
        },
        {"kv_connector": "ExampleConnector", "kv_role": "kv_both"},
    ]
    config = create_vllm_config(
        kv_connector="MultiConnector",
        kv_connector_extra_config={"connectors": connectors},
    )
    child_configs = MultiConnector._get_connector_classes_and_configs(config)

    assert config.kv_transfer_config is not None
    expected_ids = ("child-engine", config.kv_transfer_config.engine_id)
    for (_, child), expected_id in zip(child_configs, expected_ids, strict=True):
        assert child.kv_transfer_config is not None
        assert child.kv_transfer_config.engine_id == expected_id
    assert connectors[0]["engine_id"] == "child-engine"
    assert "engine_id" not in connectors[1]


def test_engine_id_conflict():
    configs = [KVTransferConfig() for _ in range(2)]
    ids = [config.engine_id for config in configs]
    assert ids[0] != ids[1], (
        f"Engine IDs should be different for different configs. Got {ids}"
    )


def test_multi_connector_handle_preemptions_integration():
    """Integration test: verify MultiConnector delegates handle_preemptions
    to all sub-connectors.

    Uses TestExampleConnector which logs all method calls to temp files.
    This test directly calls handle_preemptions on a MultiConnector with
    TestExampleConnector sub-connectors and verifies the calls are logged.
    """
    from tests.v1.kv_connector.unit.utils import (
        create_scheduler,
        create_vllm_config,
    )

    storage_path = Path(tempfile.mkdtemp())

    try:
        # Configure MultiConnector with two TestExampleConnectors
        connectors_extra_config = {
            "connectors": [
                {
                    "kv_connector": "TestExampleConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                        "shared_storage_path": str(storage_path / "s1"),
                        "name": "preempt1",
                    },
                    "kv_connector_module_path": "tests.v1.kv_connector.unit.utils",
                },
                {
                    "kv_connector": "TestExampleConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                        "shared_storage_path": str(storage_path / "s2"),
                        "name": "preempt2",
                    },
                    "kv_connector_module_path": "tests.v1.kv_connector.unit.utils",
                },
            ]
        }

        vllm_config = create_vllm_config(
            block_size=16,
            max_num_batched_tokens=100,
            kv_connector="MultiConnector",
            kv_connector_extra_config=connectors_extra_config,
        )

        # Create scheduler - this initializes the MultiConnector with SCHEDULER role
        scheduler = create_scheduler(vllm_config, num_blocks=10)

        # Clear any events from initialization
        get_connector_events()

        # Directly call handle_preemptions on the scheduler's connector
        # Note: handle_preemptions is normally a worker-side method, but we're
        # testing the delegation behavior of MultiConnector here.
        # The connector attribute contains the KV connector.
        assert scheduler.connector is not None, "Scheduler should have a connector"
        connector_md = scheduler.connector.build_connector_meta(scheduler.schedule())
        scheduler.connector.handle_preemptions(connector_md)

        # Verify both connectors received the handle_preemptions call
        events = get_connector_events()

        # Both SCHEDULER-role connectors should have logged handle_preemptions
        assert "handle_preemptions" in events.get("preempt1-SCHEDULER", []), (
            f"preempt1-SCHEDULER should have handle_preemptions call. "
            f"Got events: {events}"
        )
        assert "handle_preemptions" in events.get("preempt2-SCHEDULER", []), (
            f"preempt2-SCHEDULER should have handle_preemptions call. "
            f"Got events: {events}"
        )

    finally:
        # Cleanup
        shutil.rmtree(storage_path, ignore_errors=True)


class TestMultiConnectorStats:
    """Tests for MultiConnector stats reconstruction and operations."""

    def test_build_kv_connector_stats_with_none(self):
        """Test that build_kv_connector_stats returns empty stats when given None."""
        stats = MultiConnector.build_kv_connector_stats(data=None)

        assert stats is not None
        assert isinstance(stats, MultiKVConnectorStats)
        assert len(stats.data) == 0
        assert stats.is_empty()

    def test_build_kv_connector_stats_with_empty_dict(self):
        """Test that build_kv_connector_stats returns empty stats with empty dict."""
        stats = MultiConnector.build_kv_connector_stats(data={})

        assert stats is not None
        assert isinstance(stats, MultiKVConnectorStats)
        assert len(stats.data) == 0
        assert stats.is_empty()

    def test_build_kv_connector_stats_reconstructs_nixl_stats(self):
        """Test that NixlConnector stats are properly reconstructed with
        correct data."""
        serialized_data = {
            "NixlConnector": {
                "transfer_duration": [1.5, 2.3],
                "post_duration": [0.1, 0.2],
                "bytes_transferred": [1024, 2048],
                "num_descriptors": [10, 20],
                "num_failed_transfers": [],
                "num_failed_notifications": [],
                "num_failed_handshakes": [],
                "num_kv_expired_reqs": [],
                "num_notifications_after_expiry": [],
                "num_declined_expired_reads": [],
            }
        }

        stats = MultiConnector.build_kv_connector_stats(data=serialized_data)

        assert stats is not None
        assert "NixlConnector" in stats.data
        nixl_stats = stats.data["NixlConnector"]
        assert isinstance(nixl_stats, NixlKVConnectorStats)
        assert nixl_stats.data["transfer_duration"] == [1.5, 2.3]
        assert nixl_stats.data["post_duration"] == [0.1, 0.2]
        assert nixl_stats.data["bytes_transferred"] == [1024, 2048]
        assert nixl_stats.data["num_descriptors"] == [10, 20]

    def test_build_kv_connector_stats_with_multiple_connectors(self):
        """Test reconstruction with multiple connector types that have custom stats."""
        serialized_data = {
            "NixlConnector": {
                "transfer_duration": [1.5],
                "post_duration": [0.1],
                "bytes_transferred": [1024],
                "num_descriptors": [10],
                "num_failed_transfers": [],
                "num_failed_notifications": [],
                "num_failed_handshakes": [],
                "num_kv_expired_reqs": [],
                "num_notifications_after_expiry": [],
                "num_declined_expired_reads": [],
            },
            "MockConnector": {"mock_field": [1, 2, 3]},
        }

        stats = MultiConnector.build_kv_connector_stats(data=serialized_data)

        assert stats is not None
        assert isinstance(stats, MultiKVConnectorStats)
        # Both connectors should be reconstructed
        assert len(stats.data) == 2
        assert "NixlConnector" in stats.data
        assert "MockConnector" in stats.data
        assert isinstance(stats.data["NixlConnector"], NixlKVConnectorStats)
        assert isinstance(stats.data["MockConnector"], MockConnectorStats)
        # Verify data is preserved
        assert stats.data["MockConnector"].data == {"mock_field": [1, 2, 3]}
        assert stats.to_dict() == serialized_data

    def test_build_kv_connector_stats_raises_error_for_unknown_connector(self):
        """Test that unknown connectors raise an error."""
        serialized_data = {
            "UnknownConnector": {"some_field": [1, 2, 3]},
            "NixlConnector": {
                "transfer_duration": [1.5],
                "post_duration": [0.1],
                "bytes_transferred": [1024],
                "num_descriptors": [10],
                "num_failed_transfers": [],
                "num_failed_notifications": [],
                "num_failed_handshakes": [],
                "num_kv_expired_reqs": [],
                "num_notifications_after_expiry": [],
                "num_declined_expired_reads": [],
            },
        }

        with pytest.raises(
            ValueError, match="Connector 'UnknownConnector' is not registered."
        ):
            MultiConnector.build_kv_connector_stats(data=serialized_data)

    def test_build_kv_connector_stats_with_already_instantiated_objects(self):
        """Test that already-instantiated stats objects are preserved (same process)."""
        # This simulates the in-process case where stats are not serialized
        nixl_stats = NixlKVConnectorStats(
            data={
                "transfer_duration": [1.5],
                "post_duration": [0.1],
                "bytes_transferred": [1024],
                "num_descriptors": [10],
                "num_failed_transfers": [],
                "num_failed_notifications": [],
                "num_failed_handshakes": [],
                "num_kv_expired_reqs": [],
                "num_notifications_after_expiry": [],
                "num_declined_expired_reads": [],
            }
        )
        mock_stats = MockConnectorStats(data={"mock_field": [1, 2, 3]})

        data_with_objects = {
            "NixlConnector": nixl_stats,
            "MockConnector": mock_stats,
        }

        stats = MultiConnector.build_kv_connector_stats(data=data_with_objects)

        assert stats is not None
        assert isinstance(stats, MultiKVConnectorStats)
        assert len(stats.data) == 2
        # Verify objects are preserved as-is
        assert stats.data["NixlConnector"] is nixl_stats
        assert stats.data["MockConnector"] is mock_stats

    def test_build_kv_connector_stats_with_mixed_objects_and_dicts(self):
        """Test handling mixed already-instantiated and serialized stats."""
        # This can happen during transition or partial serialization
        nixl_stats = NixlKVConnectorStats(
            data={
                "transfer_duration": [1.5],
                "post_duration": [0.1],
                "bytes_transferred": [1024],
                "num_descriptors": [10],
                "num_failed_transfers": [],
                "num_failed_notifications": [],
                "num_failed_handshakes": [],
                "num_kv_expired_reqs": [],
                "num_notifications_after_expiry": [],
                "num_declined_expired_reads": [],
            }
        )

        mixed_data = {
            "NixlConnector": nixl_stats,  # Already instantiated
            "MockConnector": {"mock_field": [1, 2, 3]},  # Serialized
        }

        stats = MultiConnector.build_kv_connector_stats(data=mixed_data)

        assert stats is not None
        assert isinstance(stats, MultiKVConnectorStats)
        assert len(stats.data) == 2
        # Instantiated object preserved
        assert stats.data["NixlConnector"] is nixl_stats
        # Serialized object reconstructed
        assert isinstance(stats.data["MockConnector"], MockConnectorStats)
        assert stats.data["MockConnector"].data == {"mock_field": [1, 2, 3]}

    def test_build_kv_connector_stats_skips_connectors_without_custom_stats(self):
        """Test that connectors without custom stats (return None) are skipped."""
        # ExampleConnector doesn't override build_kv_connector_stats,
        # so it returns None and should be skipped
        serialized_data = {
            "NixlConnector": {
                "transfer_duration": [1.5],
                "post_duration": [0.1],
                "bytes_transferred": [1024],
                "num_descriptors": [10],
                "num_failed_transfers": [],
                "num_failed_notifications": [],
                "num_failed_handshakes": [],
                "num_kv_expired_reqs": [],
                "num_notifications_after_expiry": [],
                "num_declined_expired_reads": [],
            },
            "ExampleConnector": {"some_field": [1, 2, 3]},
        }

        stats = MultiConnector.build_kv_connector_stats(data=serialized_data)

        assert stats is not None
        assert isinstance(stats, MultiKVConnectorStats)
        # Only NixlConnector should be reconstructed
        assert len(stats.data) == 1
        assert "NixlConnector" in stats.data
        assert isinstance(stats.data["NixlConnector"], NixlKVConnectorStats)
        # ExampleConnector should be skipped (returns None)
        assert "ExampleConnector" not in stats.data

    def test_prom_metrics_passes_flat_data_to_children(self):
        child_metrics = MagicMock()
        metrics = object.__new__(MultiKVConnectorPromMetrics)
        metrics._prom_metrics = {"NixlConnector": child_metrics}
        payload = {"NixlConnector": {"transfer_duration": [1.5]}}

        metrics.observe(payload, engine_idx=2)

        child_metrics.observe.assert_called_once_with({"transfer_duration": [1.5]}, 2)

    @pytest.mark.parametrize("with_exporter", [False, True])
    def test_prom_metrics_skips_stats_only_connectors(self, with_exporter):
        """Stats-only children must not prevent supported metrics from exporting."""
        child_metrics = MagicMock()
        metrics = object.__new__(MultiKVConnectorPromMetrics)
        metrics._prom_metrics = (
            {"MooncakeStoreConnector": child_metrics} if with_exporter else {}
        )
        payload = {"MooncakeConnector": {"bytes_transferred": [1024]}}
        if with_exporter:
            payload["MooncakeStoreConnector"] = {"load_get_bytes": [2048]}

        metrics.observe(payload, engine_idx=2)

        if with_exporter:
            child_metrics.observe.assert_called_once_with({"load_get_bytes": [2048]}, 2)

    def test_aggregate_same_connector(self):
        """Test aggregating stats from the same connector type."""
        stats1 = MultiKVConnectorStats(
            data={
                "NixlConnector": NixlKVConnectorStats(
                    data={
                        "transfer_duration": [1.0],
                        "post_duration": [0.1],
                        "bytes_transferred": [1024],
                        "num_descriptors": [10],
                        "num_failed_transfers": [],
                        "num_failed_notifications": [],
                        "num_failed_handshakes": [],
                        "num_kv_expired_reqs": [],
                        "num_notifications_after_expiry": [],
                        "num_declined_expired_reads": [],
                    }
                )
            }
        )

        stats2 = MultiKVConnectorStats(
            data={
                "NixlConnector": NixlKVConnectorStats(
                    data={
                        "transfer_duration": [2.0],
                        "post_duration": [0.2],
                        "bytes_transferred": [2048],
                        "num_descriptors": [20],
                        "num_failed_transfers": [],
                        "num_failed_notifications": [],
                        "num_failed_handshakes": [],
                        "num_kv_expired_reqs": [],
                        "num_notifications_after_expiry": [],
                        "num_declined_expired_reads": [],
                    }
                )
            }
        )

        result = stats1.aggregate(stats2)

        assert result is stats1  # Should return self
        assert "NixlConnector" in result.data
        nixl_stats = result.data["NixlConnector"]
        assert nixl_stats.data["transfer_duration"] == [1.0, 2.0]
        assert nixl_stats.data["post_duration"] == [0.1, 0.2]
        assert nixl_stats.data["bytes_transferred"] == [1024, 2048]
        assert nixl_stats.data["num_descriptors"] == [10, 20]

    def test_aggregate_new_connector(self):
        """Test aggregating stats when a new connector type appears."""
        from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
            KVConnectorStats,
        )

        stats1 = MultiKVConnectorStats(
            data={
                "NixlConnector": NixlKVConnectorStats(
                    data={
                        "transfer_duration": [1.0],
                        "post_duration": [0.1],
                        "bytes_transferred": [1024],
                        "num_descriptors": [10],
                        "num_failed_transfers": [],
                        "num_failed_notifications": [],
                        "num_failed_handshakes": [],
                        "num_kv_expired_reqs": [],
                        "num_notifications_after_expiry": [],
                        "num_declined_expired_reads": [],
                    }
                )
            }
        )

        stats2 = MultiKVConnectorStats(
            data={"ExampleConnector": KVConnectorStats(data={"field": [1, 2]})}
        )

        result = stats1.aggregate(stats2)

        assert "NixlConnector" in result.data
        assert "ExampleConnector" in result.data

    def test_reduce(self):
        """Test that reduce() correctly reduces all nested connector stats."""
        stats = MultiKVConnectorStats(
            data={
                "NixlConnector": NixlKVConnectorStats(
                    data={
                        "transfer_duration": [1.0, 2.0],
                        "post_duration": [0.1, 0.2],
                        "bytes_transferred": [1024, 2048],
                        "num_descriptors": [10, 20],
                        "num_failed_transfers": [],
                        "num_failed_notifications": [],
                        "num_failed_handshakes": [],
                        "num_kv_expired_reqs": [],
                        "num_notifications_after_expiry": [],
                        "num_declined_expired_reads": [],
                    }
                )
            }
        )

        reduced = stats.reduce()

        assert "NixlConnector" in reduced
        assert isinstance(reduced["NixlConnector"], dict)
        # Check that the stats were reduced (should have aggregated values)
        assert "Num successful transfers" in reduced["NixlConnector"]
        assert reduced["NixlConnector"]["Num successful transfers"] == 2

    def test_log_renders_plain_scalars(self):
        """Reduced stats must render as plain numbers in the CLI log, not
        numpy reprs (eg np.float64(2.338))."""
        stats = MultiKVConnectorStats(
            data={
                "NixlConnector": NixlKVConnectorStats(
                    data={
                        "transfer_duration": [1.0, 2.0],
                        "post_duration": [0.1, 0.2],
                        "bytes_transferred": [1024, 2048],
                        "num_descriptors": [10, 20],
                        "num_failed_transfers": [],
                        "num_failed_notifications": [],
                        "num_failed_handshakes": [],
                        "num_kv_expired_reqs": [],
                        "num_notifications_after_expiry": [],
                        "num_declined_expired_reads": [],
                    }
                )
            }
        )

        kv_logging = KVConnectorLogging(kv_transfer_config=None)
        kv_logging.transfer_stats_accumulator = stats
        log_records: list[tuple] = []
        kv_logging.log(log_fn=lambda *args: log_records.append(args))

        assert len(log_records) == 1
        msg = log_records[0][1]
        assert "np.float" not in msg
        assert "'Avg xfer time (ms)': 1500.0" in msg
        # The accumulator is reset after logging.
        assert kv_logging.transfer_stats_accumulator is None

    def test_reset(self):
        """Test that reset() resets all nested connector stats."""
        stats = MultiKVConnectorStats(
            data={
                "NixlConnector": NixlKVConnectorStats(
                    data={
                        "transfer_duration": [1.0, 2.0],
                        "post_duration": [0.1, 0.2],
                        "bytes_transferred": [1024, 2048],
                        "num_descriptors": [10, 20],
                        "num_failed_transfers": [],
                        "num_failed_notifications": [],
                        "num_failed_handshakes": [],
                        "num_kv_expired_reqs": [],
                        "num_notifications_after_expiry": [],
                        "num_declined_expired_reads": [],
                    }
                )
            }
        )

        assert not stats.is_empty()

        stats.reset()

        # After reset, stats should be empty
        assert stats.is_empty()
        nixl_stats = stats.data["NixlConnector"]
        assert len(nixl_stats.data["transfer_duration"]) == 0

    def test_is_empty_with_multiple_connectors(self):
        """Test is_empty() returns correct value with multiple connectors."""
        # All empty
        stats = MultiKVConnectorStats(
            data={
                "NixlConnector": NixlKVConnectorStats(data={}),
            }
        )
        # Initialize empty stats
        stats.data["NixlConnector"].reset()
        assert stats.is_empty()

        # One non-empty
        stats.data["NixlConnector"].data["transfer_duration"].append(1.0)
        assert not stats.is_empty()


def test_multi_connector_overrides_all_base_methods():
    """Ensure MultiConnector overrides all public methods from KVConnectorBase_V1."""
    # These are fine to inherit from KVConnectorBase_V1
    # TODO(https://github.com/vllm-project/vllm/pull/31811): Remove
    # get_kv_connector_kv_cache_events from INHERITED_OK once implemented.
    INHERITED_OK = {
        "role",
        "has_connector_metadata",
        "get_kv_connector_kv_cache_events",
    }

    base_members = {
        name for name in dir(KVConnectorBase_V1) if not name.startswith("_")
    } - KVConnectorBase_V1.__abstractmethods__

    missing = [
        name
        for name in sorted(base_members)
        if name not in INHERITED_OK and name not in MultiConnector.__dict__
    ]

    if missing:
        pytest.fail(f"""
MultiConnector does not override these KVConnectorBase_V1 methods: {missing}

MultiConnector wraps other connectors and must delegate all methods.
Please add overrides that delegate to self._connectors.

Options:
  1. Add delegation in MultiConnector (preferred)
  2. Add to INHERITED_OK if the base implementation works correctly
""")


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("child_support", "num_lookahead", "prefix_caching", "nested", "role"),
    [
        ([True, True], 1, True, False, "SCHEDULER"),
        ([True, False], 1, True, False, "SCHEDULER"),
        ([True, True], 1, False, False, "SCHEDULER"),
        ([True, True], 2, True, False, "SCHEDULER"),
        ([True, True], 1, True, False, "WORKER"),
        ([True, False], 1, True, False, "WORKER"),
        ([True, True], 1, True, True, "SCHEDULER"),
        ([True, False], 1, True, True, "SCHEDULER"),
        ([True, True], 1, True, True, "WORKER"),
        ([True, False], 1, True, True, "WORKER"),
    ],
)
def test_multi_connector_children_use_configured_lookahead_hashes(
    child_support: list[bool],
    num_lookahead: int,
    prefix_caching: bool,
    nested: bool,
    role: str,
    caplog_vllm,
):
    """An unsupported child only warns, once on the scheduler side; every
    connector keeps the lookahead."""
    children = [_lookahead_connector_config(supported) for supported in child_support]
    if nested:
        children = [
            {
                "kv_connector": "MultiConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {"connectors": children},
            }
        ]
    vllm_config = create_vllm_config(
        kv_connector="MultiConnector",
        kv_connector_extra_config={"connectors": children},
        kv_role="kv_both",
        disable_hybrid_kv_cache_manager=True,
    )
    vllm_config.cache_config.enable_prefix_caching = prefix_caching
    set_mtp_config(vllm_config, num_lookahead)

    assert MultiConnector.supports_lookahead_block_hashes(
        vllm_config.kv_transfer_config
    ) == all(child_support)
    expected = num_lookahead
    assert vllm_config.num_hash_lookahead_tokens == expected

    connector = KVConnectorFactory.create_connector(
        vllm_config,
        KVConnectorRole[role],
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]),
    )

    warned = "does not support hash lookahead" in caplog_vllm.text
    assert warned == (role == "SCHEDULER" and not all(child_support))
    assert isinstance(connector, MultiConnector)
    assert connector._vllm_config.num_hash_lookahead_tokens == expected
    for child in connector.sub_connectors:
        assert child._vllm_config.num_hash_lookahead_tokens == expected
        if isinstance(child, MultiConnector):
            assert all(
                leaf._vllm_config.num_hash_lookahead_tokens == expected
                for leaf in child.sub_connectors
            )


def test_multi_connector_worker_metadata(mc):
    class MockConnectorWorkerMetadata(KVConnectorWorkerMetadata):
        def __init__(self, data: set[str]):
            self.data = data

    class MockConnectorWorkerMetadata0(MockConnectorWorkerMetadata):
        def aggregate(
            self, other: KVConnectorWorkerMetadata
        ) -> KVConnectorWorkerMetadata:
            assert isinstance(other, MockConnectorWorkerMetadata)
            return MockConnectorWorkerMetadata0(data=self.data | other.data)

    class MockConnectorWorkerMetadata1(MockConnectorWorkerMetadata):
        def aggregate(
            self, other: KVConnectorWorkerMetadata
        ) -> KVConnectorWorkerMetadata:
            assert isinstance(other, MockConnectorWorkerMetadata)
            return MockConnectorWorkerMetadata1(data=self.data | other.data)

    # -------------------- test build_worker_connector_meta -------------------

    # both connectors return None
    mc._connectors[0].build_connector_worker_meta.return_value = None
    mc._connectors[1].build_connector_worker_meta.return_value = None
    assert mc.build_connector_worker_meta() is None

    # only first connector returns None
    worker_meta1a = MockConnectorWorkerMetadata1({"1a"})
    mc._connectors[0].build_connector_worker_meta.return_value = None
    mc._connectors[1].build_connector_worker_meta.return_value = worker_meta1a
    mc_worker_meta_none_1a = mc.build_connector_worker_meta()
    assert isinstance(mc_worker_meta_none_1a, MultiKVConnectorWorkerMetadata)
    assert mc_worker_meta_none_1a.metadata == (None, worker_meta1a)

    # only second connector returns None
    worker_meta0a = MockConnectorWorkerMetadata0({"0a"})
    mc._connectors[0].build_connector_worker_meta.return_value = worker_meta0a
    mc._connectors[1].build_connector_worker_meta.return_value = None
    mc_worker_meta_0a_none = mc.build_connector_worker_meta()
    assert isinstance(mc_worker_meta_0a_none, MultiKVConnectorWorkerMetadata)
    assert mc_worker_meta_0a_none.metadata == (worker_meta0a, None)

    # both connectors do not return None
    worker_meta0b = MockConnectorWorkerMetadata0({"0b"})
    worker_meta1b = MockConnectorWorkerMetadata1({"1b"})
    mc._connectors[0].build_connector_worker_meta.return_value = worker_meta0b
    mc._connectors[1].build_connector_worker_meta.return_value = worker_meta1b
    mc_worker_meta_0b_1b = mc.build_connector_worker_meta()
    assert isinstance(mc_worker_meta_0b_1b, MultiKVConnectorWorkerMetadata)
    assert mc_worker_meta_0b_1b.metadata == (worker_meta0b, worker_meta1b)

    # ----------------------------- test aggregate ----------------------------

    # aggregate ({"0a"}, None) and (None, {"1a"}) -> ({"0a"}, {"1a"})
    mc_worker_meta_0a_1a = mc_worker_meta_0a_none.aggregate(mc_worker_meta_none_1a)
    assert isinstance(mc_worker_meta_0a_1a, MultiKVConnectorWorkerMetadata)
    assert mc_worker_meta_0a_1a.metadata == (worker_meta0a, worker_meta1a)

    # aggregate ({"0a"}, None) and ({"0b"}, None) -> ({"0a", "0b"}, None)
    mc._connectors[0].build_connector_worker_meta.return_value = worker_meta0b
    mc._connectors[1].build_connector_worker_meta.return_value = None
    mc_worker_meta_0b_none = mc.build_connector_worker_meta()
    mc_worker_meta_0a_0b = mc_worker_meta_0a_none.aggregate(mc_worker_meta_0b_none)
    assert isinstance(mc_worker_meta_0a_0b, MultiKVConnectorWorkerMetadata)
    assert mc_worker_meta_0a_0b.metadata[1] is None
    connector0_md = mc_worker_meta_0a_0b.metadata[0]
    assert isinstance(connector0_md, MockConnectorWorkerMetadata0)
    assert connector0_md.data == {"0a", "0b"}

    # aggregate ({"0a"}, {"1a"}) and ({"0b"}, {"1b"}) -> ({"0a", "0b"}, {"1a", "1b"})
    mc_worker_meta_01a_01b = mc_worker_meta_0a_1a.aggregate(mc_worker_meta_0b_1b)
    assert isinstance(mc_worker_meta_01a_01b, MultiKVConnectorWorkerMetadata)
    metadata = mc_worker_meta_01a_01b.metadata
    assert len(metadata) == 2
    connector0_md, connector1_md = metadata
    assert isinstance(connector0_md, MockConnectorWorkerMetadata0)
    assert isinstance(connector1_md, MockConnectorWorkerMetadata1)
    assert connector0_md.data == {"0a", "0b"}
    assert connector1_md.data == {"1a", "1b"}

    # ---------------------- test update_connector_output ---------------------

    def verify_worker_metadata(expected_metadata: MockConnectorWorkerMetadata | None):
        def _verify_worker_metadata(connector_output: KVConnectorOutput):
            worker_meta = connector_output.kv_connector_worker_meta
            if expected_metadata is None:
                assert worker_meta is None
                return

            assert isinstance(worker_meta, MockConnectorWorkerMetadata)
            assert type(worker_meta) is type(expected_metadata)
            assert expected_metadata.data == worker_meta.data

        return _verify_worker_metadata

    def assert_update_connector_output_called(mc: MultiConnector):
        for c in mc._connectors:
            assert isinstance(c.update_connector_output, MagicMock)
            c.update_connector_output.assert_called_once()
            c.update_connector_output.reset_mock()

    # no worker meta
    kv_connector_output = KVConnectorOutput()
    mc._connectors[0].update_connector_output.side_effect = verify_worker_metadata(None)
    mc._connectors[1].update_connector_output.side_effect = verify_worker_metadata(None)
    mc.update_connector_output(kv_connector_output)
    assert_update_connector_output_called(mc)

    # multi worker meta
    kv_connector_output.kv_connector_worker_meta = mc_worker_meta_01a_01b
    mc._connectors[0].update_connector_output.side_effect = verify_worker_metadata(
        connector0_md
    )
    mc._connectors[1].update_connector_output.side_effect = verify_worker_metadata(
        connector1_md
    )
    mc.update_connector_output(kv_connector_output)
    assert_update_connector_output_called(mc)
    assert kv_connector_output.kv_connector_worker_meta == mc_worker_meta_01a_01b


@pytest.mark.cpu_test
def test_handshake_metadata_reaches_only_its_connector():
    """With PP, the engine core gives the scheduler side the handshake metadata
    of every stage. Each sub-connector must receive only the metadata it
    reported. A sibling that reports none, such as a KV store next to NIXL on a
    PP prefill instance, would reject pp_rank > 0 in the base class, and the
    engine would fail to start."""
    children = [
        _handshake_child("first"),
        {"kv_connector": "ExampleConnector", "kv_role": "kv_both"},
        _handshake_child("third"),
    ]
    vllm_config = create_vllm_config(
        kv_connector="MultiConnector",
        kv_connector_extra_config={"connectors": children},
        kv_role="kv_both",
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]
    )
    worker = KVConnectorFactory.create_connector(
        vllm_config, KVConnectorRole.WORKER, kv_cache_config
    )
    scheduler = KVConnectorFactory.create_connector(
        vllm_config, KVConnectorRole.SCHEDULER, kv_cache_config
    )
    assert isinstance(scheduler, MultiConnector)

    worker_metadata = worker.get_handshake_metadata()
    assert worker_metadata is not None
    # What the engine core merges from the workers of two PP stages.
    scheduler.set_xfer_handshake_metadata_pp_aware(
        {(pp_rank, 0): worker_metadata for pp_rank in range(2)}
    )

    for index, agent in ((0, "first"), (2, "third")):
        handshake_connector = scheduler.sub_connectors[index]
        assert isinstance(handshake_connector, HandshakeTestConnector)
        expected = HandshakeTestMetadata(agent=agent)
        assert handshake_connector.received_handshake_metadata == {
            (0, 0): expected,
            (1, 0): expected,
        }


@pytest.mark.cpu_test
def test_handshake_metadata_of_subclass_reaches_every_connector():
    """If a MultiConnector subclass reports one sub-connector's handshake
    metadata instead of one entry per sub-connector, every sub-connector
    receives that metadata."""
    vllm_config = create_vllm_config(
        kv_connector="MultiConnector",
        kv_connector_extra_config={
            "connectors": [_handshake_child("store"), _handshake_child("nixl")]
        },
        kv_role="kv_both",
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]
    )
    worker = LastHandshakeMultiConnector(
        vllm_config, KVConnectorRole.WORKER, kv_cache_config
    )
    scheduler = LastHandshakeMultiConnector(
        vllm_config, KVConnectorRole.SCHEDULER, kv_cache_config
    )

    worker_metadata = worker.get_handshake_metadata()
    assert worker_metadata is not None
    scheduler.set_xfer_handshake_metadata_pp_aware({(0, 0): worker_metadata})

    for connector in scheduler.sub_connectors:
        assert isinstance(connector, HandshakeTestConnector)
        assert connector.received_handshake_metadata == {
            (0, 0): HandshakeTestMetadata(agent="nixl")
        }


def _make_multi_connector(connector_names: list[str]) -> MultiConnector:
    """Build a MultiConnector wrapping the given registered connectors."""
    connectors = [
        {
            "kv_connector": name,
            "kv_role": "kv_both",
            "kv_connector_module_path": "tests.v1.kv_connector.unit.test_multi_connector",  # noqa: E501
        }
        for name in connector_names
    ]
    vllm_config = create_vllm_config(
        kv_connector="MultiConnector",
        kv_connector_extra_config={"connectors": connectors},
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=0,
        kv_cache_tensors=[],
        kv_cache_groups=[],
    )
    return MultiConnector(
        vllm_config=vllm_config,
        role=KVConnectorRole.WORKER,
        kv_cache_config=kv_cache_config,
    )


def test_multi_connector_hma_support_detection():
    """At runtime, _all_support_hma is True only when every sub-connector
    implements SupportsHMA. Test all combinations of HMA / non-HMA
    sub-connectors.
    """
    assert supports_hma(MultiConnector)

    # -- All non-HMA connectors => _all_support_hma is False --
    mc_none = _make_multi_connector(["MockConnector", "MockConnector"])
    assert not supports_hma(mc_none._connectors[0])
    assert not supports_hma(mc_none._connectors[1])
    assert mc_none._all_support_hma is False

    # -- All HMA connectors => _all_support_hma is True --
    mc_all = _make_multi_connector(["MockHMAConnector", "MockHMAConnector"])
    assert supports_hma(mc_all._connectors[0])
    assert supports_hma(mc_all._connectors[1])
    assert mc_all._all_support_hma is True

    # -- Mixed: first HMA, second non-HMA => _all_support_hma is False --
    mc_mixed1 = _make_multi_connector(["MockHMAConnector", "MockConnector"])
    assert supports_hma(mc_mixed1._connectors[0])
    assert not supports_hma(mc_mixed1._connectors[1])
    assert mc_mixed1._all_support_hma is False

    # -- Mixed: first non-HMA, second HMA => _all_support_hma is False --
    mc_mixed2 = _make_multi_connector(["MockConnector", "MockHMAConnector"])
    assert not supports_hma(mc_mixed2._connectors[0])
    assert supports_hma(mc_mixed2._connectors[1])
    assert mc_mixed2._all_support_hma is False


def test_divergent_local_hybrid_hit_capability_is_conservative():
    all_supported = _make_multi_connector(
        ["MockDivergentHMAConnector", "MockDivergentHMAConnector"]
    )
    assert all_supported.supports_divergent_local_hybrid_hits is True

    mixed = _make_multi_connector(["MockDivergentHMAConnector", "MockHMAConnector"])
    assert mixed.supports_divergent_local_hybrid_hits is False


def test_transfer_polling_needs_every_child():
    multi = _make_multi_connector(["MockConnector", "MockConnector"])
    assert multi.supports_transfer_polling is False
    first, second = cast(list[MagicMock], multi._connectors)
    first.supports_transfer_polling = True
    assert multi.supports_transfer_polling is False
    second.supports_transfer_polling = True
    assert multi.supports_transfer_polling is True


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("top_role", "child_roles", "consumer", "producer"),
    [
        ("kv_producer", ["kv_producer", "kv_both"], True, True),
        ("kv_producer", ["kv_producer", "kv_producer"], False, True),
        ("kv_consumer", ["kv_consumer", "kv_both"], True, True),
        ("kv_both", ["kv_producer"], False, True),
    ],
    ids=["loading-child", "pure-producers", "saving-child", "no-loading-child"],
)
def test_multi_connector_role_follows_children(
    top_role, child_roles, consumer, producer
):
    """MultiConnector does not pass its own kv_role to its connectors, so their
    roles decide whether it loads KV (e.g. whether the scheduler defers freeing
    blocks) and whether it saves KV."""
    config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role=top_role,
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "ExampleConnector", "kv_role": role}
                for role in child_roles
            ]
        },
    )
    assert config.is_kv_consumer is consumer
    assert config.is_kv_producer is producer


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Requires GPU to instantiate LLM"
)
def test_multi_connector_mixed_hma_disables_hybrid_kv_cache(monkeypatch):
    """When MultiConnector wraps a mix of HMA (NixlConnector) and non-HMA
    (MockConnector) sub-connectors, verify that:
    1. The scheduler's MultiConnector has _all_support_hma == False.
    2. vLLM auto-disables the hybrid KV cache manager (no preference expressed by user)
    """
    from unittest.mock import patch

    from tests.v1.kv_connector.unit.test_nixl_connector import FakeNixlWrapper

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "connectors": [
                {
                    "kv_connector": "NixlConnector",
                    "kv_role": "kv_consumer",
                },
                {
                    "kv_connector": "MockConnector",
                    "kv_role": "kv_both",
                    "kv_connector_module_path": (
                        "tests.v1.kv_connector.unit.test_multi_connector"
                    ),
                },
            ],
        },
    )

    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker.NixlWrapper",
        FakeNixlWrapper,
    ):
        llm = LLM(
            model="Qwen/Qwen3-0.6B",
            enforce_eager=True,
            gpu_memory_utilization=0.3,
            max_model_len=128,
            max_num_seqs=1,
            max_num_batched_tokens=128,
            kv_transfer_config=kv_transfer_config,
        )
        try:
            # HMA should be auto-disabled when user has not expressed a preference.
            assert (
                llm.llm_engine.vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
                is True
            )
            # The scheduler-side MultiConnector should detect the mixed
            # HMA support among its sub-connectors.
            engine_core_client = llm.llm_engine.engine_core
            assert isinstance(engine_core_client, InprocClient)
            scheduler = engine_core_client.engine_core.scheduler
            assert isinstance(scheduler, Scheduler)
            mc = scheduler.connector
            assert isinstance(mc, MultiConnector)
            assert mc._all_support_hma is False
        finally:
            llm.llm_engine.engine_core.shutdown()
