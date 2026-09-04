# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import filecmp
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
import torch

from tests.v1.kv_connector.unit.utils import (
    create_request,
    create_scheduler,
    create_vllm_config,
    maybe_update_block_size,
    set_mtp_config,
)
from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorHandshakeMetadata,
    KVConnectorTransferResults,
    KVLoadRange,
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
    ConnectorLoad,
    MultiConnector,
    MultiKVConnectorMetadata,
    MultiKVConnectorPromMetrics,
    MultiKVConnectorStats,
    MultiKVConnectorWorkerMetadata,
    RequestLoadPlan,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
    NixlKVConnectorStats,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.core_client import InprocClient
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import KVConnectorOutput, KVConnectorWorkerMetadata
from vllm.v1.request import RequestStatus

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
    _supports_load_range = False

    def __new__(cls, *args, **kwargs):
        mock = MagicMock(spec_set=cls)
        mock.supports_divergent_local_hybrid_hits = (
            cls._supports_divergent_local_hybrid_hits
        )
        mock.supports_transfer_polling = False
        mock.supports_load_range = cls._supports_load_range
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


class MockRangeHMAConnector(MockHMAConnector):
    _supports_load_range = True


# Register mock connectors
KVConnectorFactory.register_connector("MockConnector", __name__, MockConnector.__name__)
KVConnectorFactory.register_connector(
    "MockHMAConnector", __name__, MockHMAConnector.__name__
)
KVConnectorFactory.register_connector(
    "MockRangeHMAConnector", __name__, MockRangeHMAConnector.__name__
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


def test_multi_connector_aggregates_load_errors(mc: MultiConnector):
    first, second = mc._connectors
    first.get_block_ids_with_load_errors.return_value = {1, 2}
    second.get_block_ids_with_load_errors.return_value = {2, 3}

    assert mc.get_block_ids_with_load_errors() == {1, 2, 3}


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


def _make_policy_connector(
    matches: list[tuple[int | None, bool]],
    supports_range: list[bool],
) -> MultiConnector:
    connector = MultiConnector.__new__(MultiConnector)
    connector._connectors = []
    for match, supports in zip(matches, supports_range):
        child = MagicMock(spec_set=KVConnectorBase_V1)
        child.get_num_new_matched_tokens.return_value = match
        child.supports_load_range = supports
        child.load_range_alignment = None
        connector._connectors.append(child)
    connector._range_load = True
    connector._scheduler_block_size = 16
    connector._requests_to_connector = {}
    connector._load_plans = {}
    connector._async_load_connectors_to_send = {}
    connector._async_load_progress = {}
    connector._extra_async_saves = {}
    return connector


def _make_hybrid_policy_config(
    load_policy: str = "range_aware",
    connector_name: str = "MockHMAConnector",
):
    child_config = {
        "kv_connector": connector_name,
        "kv_role": "kv_both",
        "kv_connector_module_path": __name__,
    }
    return create_vllm_config(
        kv_connector="MultiConnector",
        kv_connector_extra_config={
            "load_policy": load_policy,
            "connectors": [child_config, child_config],
        },
    )


def _make_unequal_group_cache_config() -> KVCacheConfig:
    full = FullAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.float16,
    )
    swa = SlidingWindowSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.float16,
        sliding_window=16,
    )
    return KVCacheConfig(
        num_blocks=0,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["full"], full),
            KVCacheGroupSpec(["swa"], swa),
        ],
    )


def _make_recurrent_cache_config(*, wrapped: bool = False) -> KVCacheConfig:
    mamba_spec = MambaSpec(
        block_size=16,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
    )
    group_spec = (
        UniformTypeKVCacheSpecs(
            block_size=16,
            kv_cache_specs={"mamba": mamba_spec},
        )
        if wrapped
        else mamba_spec
    )
    return KVCacheConfig(
        num_blocks=0,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["mamba"],
                group_spec,
            )
        ],
    )


def test_range_aware_init_uses_scheduler_block_size_for_hybrid_groups():
    connector = MultiConnector(
        _make_hybrid_policy_config(),
        KVConnectorRole.SCHEDULER,
        _make_unequal_group_cache_config(),
    )

    assert connector._scheduler_block_size == 256


def test_multi_connector_rejects_unknown_load_policy():
    with pytest.raises(ValueError, match="Unknown MultiConnector load_policy"):
        MultiConnector(
            _make_hybrid_policy_config("range-aware"),
            KVConnectorRole.SCHEDULER,
            _make_unequal_group_cache_config(),
        )


@pytest.mark.parametrize("wrapped", [False, True])
def test_range_aware_recurrent_cache_requires_range_capable_children(wrapped: bool):
    with pytest.raises(ValueError, match="requires every child connector"):
        MultiConnector(
            _make_hybrid_policy_config(),
            KVConnectorRole.SCHEDULER,
            _make_recurrent_cache_config(wrapped=wrapped),
        )


def test_range_aware_recurrent_cache_accepts_range_capable_children():
    MultiConnector(
        _make_hybrid_policy_config(connector_name="MockRangeHMAConnector"),
        KVConnectorRole.SCHEDULER,
        _make_recurrent_cache_config(),
    )


def test_range_aware_load_assigns_contiguous_ranges():
    connector = _make_policy_connector([(64, True), (96, True)], [False, True])
    request = SimpleNamespace(request_id="req")

    assert connector.get_num_new_matched_tokens(request, 0) == (96, True)
    connector.update_state_after_alloc(request, blocks := MagicMock(), 96)

    leading, suffix = connector._connectors
    leading.update_state_after_alloc.assert_called_once_with(request, blocks, 64)
    suffix.update_state_after_alloc_for_range.assert_called_once_with(
        request, blocks, KVLoadRange(64, 96)
    )
    assert connector._async_load_connectors_to_send == {"req": (0, 1)}


def test_range_aware_load_queries_all_connectors_while_lookup_pending():
    connector = _make_policy_connector([(None, True), (96, True)], [False, True])
    request = SimpleNamespace(request_id="req")

    assert connector.get_num_new_matched_tokens(request, 0) == (None, False)
    for child in connector._connectors:
        child.get_num_new_matched_tokens.assert_called_once_with(request, 0)
    assert connector._load_plans == {}

    connector._connectors[0].get_num_new_matched_tokens.return_value = (64, True)
    assert connector.get_num_new_matched_tokens(request, 0) == (96, True)
    assert connector._load_plans == {
        "req": RequestLoadPlan(
            assignments=(
                ConnectorLoad(0, KVLoadRange(0, 64, is_terminal=False), False),
                ConnectorLoad(1, KVLoadRange(64, 96), True),
            ),
            is_async=True,
        )
    }


def test_range_aware_load_gives_range_capable_leader_explicit_ownership():
    connector = _make_policy_connector([(64, True), (96, True)], [True, True])
    request = SimpleNamespace(request_id="req")

    assert connector.get_num_new_matched_tokens(request, 0) == (96, True)
    connector.update_state_after_alloc(request, blocks := MagicMock(), 96)

    leading, suffix = connector._connectors
    leading.update_state_after_alloc_for_range.assert_called_once_with(
        request, blocks, KVLoadRange(0, 64, is_terminal=False)
    )
    suffix.update_state_after_alloc_for_range.assert_called_once_with(
        request, blocks, KVLoadRange(64, 96)
    )


def test_range_aware_load_respects_scheduler_declining_external_load():
    connector = _make_policy_connector([(64, True), (96, True)], [False, True])
    request = SimpleNamespace(request_id="req")
    assert connector.get_num_new_matched_tokens(request, 0) == (96, True)

    connector.update_state_after_alloc(request, blocks := MagicMock(), 0)

    for child in connector._connectors:
        child.update_state_after_alloc.assert_called_once_with(request, blocks, 0)
        child.update_state_after_alloc_for_range.assert_not_called()
    assert connector._async_load_connectors_to_send == {}


def test_scheduler_partial_local_tail_cancels_range_load():
    scheduler = create_scheduler(_make_hybrid_policy_config())
    connector = scheduler.connector
    assert isinstance(connector, MultiConnector)
    first, second = connector._connectors
    first.get_num_new_matched_tokens.return_value = (0, True)
    second.get_num_new_matched_tokens.return_value = (6, True)
    second.supports_load_range = True
    second.load_range_alignment = None

    request = create_request(num_tokens=32, block_size=16)
    scheduler.add_request(request)
    scheduler._get_local_prefix_cache_hit = MagicMock(
        return_value=(
            scheduler.kv_cache_manager.empty_kv_cache_blocks,
            6,
            0,
            False,
        )
    )

    output = scheduler.schedule()

    assert output.num_scheduled_tokens[request.request_id] == 26
    assert request.status == RequestStatus.RUNNING
    first.update_state_after_alloc.assert_called_once_with(
        request, scheduler.kv_cache_manager.get_blocks(request.request_id), 0
    )
    second.update_state_after_alloc.assert_called_once_with(
        request, scheduler.kv_cache_manager.get_blocks(request.request_id), 0
    )
    second.update_state_after_alloc_for_range.assert_not_called()


def test_range_aware_load_rejects_changed_positive_token_count():
    connector = _make_policy_connector([(64, True), (96, True)], [False, True])
    request = SimpleNamespace(request_id="req")
    assert connector.get_num_new_matched_tokens(request, 0) == (96, True)

    with pytest.raises(ValueError, match="expected 96, got 80"):
        connector.update_state_after_alloc(request, MagicMock(), 80)


def test_range_aware_load_extends_a_local_hit():
    connector = _make_policy_connector([(32, True), (64, True)], [False, True])
    request = SimpleNamespace(request_id="req")

    assert connector.get_num_new_matched_tokens(request, 32) == (64, True)
    connector.update_state_after_alloc(request, blocks := MagicMock(), 64)

    first, second = connector._connectors
    first.update_state_after_alloc.assert_called_once_with(request, blocks, 32)
    second.update_state_after_alloc_for_range.assert_called_once_with(
        request, blocks, KVLoadRange(64, 96)
    )


def test_range_aware_load_rounds_previous_range_to_next_alignment():
    connector = _make_policy_connector([(60, True), (96, True)], [True, True])
    request = SimpleNamespace(request_id="req")

    assert connector.get_num_new_matched_tokens(request, 0) == (96, True)
    connector.update_state_after_alloc(request, blocks := MagicMock(), 96)
    first, second = connector._connectors
    first.update_state_after_alloc_for_range.assert_called_once_with(
        request, blocks, KVLoadRange(0, 48, is_terminal=False)
    )
    second.update_state_after_alloc_for_range.assert_called_once_with(
        request, blocks, KVLoadRange(48, 96)
    )


def test_range_aware_load_does_not_trim_legacy_leader():
    connector = _make_policy_connector([(60, True), (96, True)], [False, True])
    request = SimpleNamespace(request_id="req")

    assert connector.get_num_new_matched_tokens(request, 0) == (96, True)
    connector.update_state_after_alloc(request, blocks := MagicMock(), 96)

    first, second = connector._connectors
    first.update_state_after_alloc.assert_called_once_with(request, blocks, 0)
    second.update_state_after_alloc.assert_called_once_with(request, blocks, 96)
    first.update_state_after_alloc_for_range.assert_not_called()
    second.update_state_after_alloc_for_range.assert_not_called()


def test_range_aware_load_does_not_mix_sync_and_async_ranges():
    connector = _make_policy_connector([(64, False), (96, True)], [True, True])
    request = SimpleNamespace(request_id="req")

    assert connector.get_num_new_matched_tokens(request, 0) == (96, True)
    connector.update_state_after_alloc(request, blocks := MagicMock(), 96)

    first, second = connector._connectors
    first.update_state_after_alloc.assert_called_once_with(request, blocks, 0)
    second.update_state_after_alloc.assert_called_once_with(request, blocks, 96)
    first.update_state_after_alloc_for_range.assert_not_called()
    second.update_state_after_alloc_for_range.assert_not_called()


def test_range_aware_load_falls_back_when_aligned_range_is_empty():
    connector = _make_policy_connector([(12, True), (96, True)], [False, True])
    request = SimpleNamespace(request_id="req")

    assert connector.get_num_new_matched_tokens(request, 0) == (96, True)
    connector.update_state_after_alloc(request, blocks := MagicMock(), 96)

    first, second = connector._connectors
    first.update_state_after_alloc.assert_called_once_with(request, blocks, 0)
    second.update_state_after_alloc.assert_called_once_with(request, blocks, 96)


def test_range_aware_load_combines_adjacent_and_scheduler_alignments():
    connector = _make_policy_connector([(60, True), (96, True)], [True, True])
    connector._connectors[0].load_range_alignment = 24
    connector._connectors[1].load_range_alignment = 4
    request = SimpleNamespace(request_id="req")

    assert connector.get_num_new_matched_tokens(request, 0) == (96, True)
    connector.update_state_after_alloc(request, blocks := MagicMock(), 96)
    first, second = connector._connectors
    first.update_state_after_alloc_for_range.assert_called_once_with(
        request, blocks, KVLoadRange(0, 48, is_terminal=False)
    )
    second.update_state_after_alloc_for_range.assert_called_once_with(
        request, blocks, KVLoadRange(48, 96)
    )


def test_range_aware_load_skips_unaligned_explicit_leader():
    connector = _make_policy_connector(
        [(32, True), (64, True), (96, True)], [True, True, True]
    )
    connector._connectors[0].load_range_alignment = 64
    request = SimpleNamespace(request_id="req")

    assert connector.get_num_new_matched_tokens(request, 16) == (96, True)
    connector.update_state_after_alloc(request, blocks := MagicMock(), 96)
    first, second, third = connector._connectors
    first.update_state_after_alloc.assert_called_once_with(request, blocks, 0)
    second.update_state_after_alloc_for_range.assert_called_once_with(
        request, blocks, KVLoadRange(16, 80, is_terminal=False)
    )
    third.update_state_after_alloc_for_range.assert_called_once_with(
        request, blocks, KVLoadRange(80, 112)
    )


def test_range_aware_load_falls_back_when_all_leaders_are_unaligned():
    connector = _make_policy_connector([(32, True), (64, True)], [True, True])
    for child in connector._connectors:
        child.load_range_alignment = 64
    request = SimpleNamespace(request_id="req")

    assert connector.get_num_new_matched_tokens(request, 16) == (64, True)
    connector.update_state_after_alloc(request, blocks := MagicMock(), 64)

    first, second = connector._connectors
    first.update_state_after_alloc.assert_called_once_with(request, blocks, 0)
    second.update_state_after_alloc.assert_called_once_with(request, blocks, 64)
    for child in connector._connectors:
        child.update_state_after_alloc_for_range.assert_not_called()


@pytest.mark.parametrize("alignment", [0, -1])
def test_range_aware_load_rejects_non_positive_alignment(alignment: int):
    connector = _make_policy_connector([(64, True), (96, True)], [True, True])
    connector._connectors[1].load_range_alignment = alignment

    with pytest.raises(ValueError, match="load_range_alignment must be positive"):
        connector.get_num_new_matched_tokens(SimpleNamespace(request_id="req"), 0)


def test_range_aware_load_combines_three_sources():
    connector = _make_policy_connector(
        [(64, True), (96, True), (128, True)], [False, True, True]
    )
    request = SimpleNamespace(request_id="req")

    assert connector.get_num_new_matched_tokens(request, 0) == (128, True)
    connector.update_state_after_alloc(request, blocks := MagicMock(), 128)

    first, second, third = connector._connectors
    first.update_state_after_alloc.assert_called_once_with(request, blocks, 64)
    second.update_state_after_alloc_for_range.assert_called_once_with(
        request, blocks, KVLoadRange(64, 96, is_terminal=False)
    )
    third.update_state_after_alloc_for_range.assert_called_once_with(
        request, blocks, KVLoadRange(96, 128)
    )
    assert connector._async_load_connectors_to_send == {"req": (0, 1, 2)}


def test_range_aware_load_skips_unsupported_intermediate_source():
    connector = _make_policy_connector(
        [(64, True), (96, True), (128, True)], [False, False, True]
    )
    request = SimpleNamespace(request_id="req")

    assert connector.get_num_new_matched_tokens(request, 0) == (128, True)
    connector.update_state_after_alloc(request, blocks := MagicMock(), 128)

    first, second, third = connector._connectors
    first.update_state_after_alloc.assert_called_once_with(request, blocks, 64)
    second.update_state_after_alloc.assert_called_once_with(request, blocks, 0)
    second.update_state_after_alloc_for_range.assert_not_called()
    third.update_state_after_alloc_for_range.assert_called_once_with(
        request, blocks, KVLoadRange(64, 128)
    )


def test_range_aware_load_allows_unaligned_final_tail():
    connector = _make_policy_connector([(64, True), (70, True)], [False, True])
    request = SimpleNamespace(request_id="req")

    assert connector.get_num_new_matched_tokens(request, 0) == (70, True)
    connector.update_state_after_alloc(request, blocks := MagicMock(), 70)

    first, second = connector._connectors
    first.update_state_after_alloc.assert_called_once_with(request, blocks, 64)
    second.update_state_after_alloc_for_range.assert_called_once_with(
        request, blocks, KVLoadRange(64, 70)
    )


def test_range_aware_load_uses_one_source_for_equal_hits():
    connector = _make_policy_connector([(96, True), (96, True)], [True, True])
    request = SimpleNamespace(request_id="req")

    assert connector.get_num_new_matched_tokens(request, 0) == (96, True)
    connector.update_state_after_alloc(request, blocks := MagicMock(), 96)

    first, second = connector._connectors
    first.update_state_after_alloc.assert_called_once_with(request, blocks, 96)
    second.update_state_after_alloc.assert_called_once_with(request, blocks, 0)
    assert connector._async_load_connectors_to_send == {"req": (0,)}


def test_range_aware_load_waits_for_all_async_sources():
    scheduler = _make_policy_connector(
        [(64, True), (96, True), (128, True)], [False, True, True]
    )
    request = SimpleNamespace(request_id="req")
    assert scheduler.get_num_new_matched_tokens(request, 0) == (128, True)
    scheduler.update_state_after_alloc(request, MagicMock(), 128)

    metadata = scheduler.build_connector_meta(MagicMock())
    assert metadata.pending_async_loads == {"req": (0, 1, 2)}

    worker = _make_policy_connector(
        [(0, False), (0, False), (0, False)], [False, True, True]
    )
    worker.bind_connector_metadata(metadata)
    first, second, third = worker._connectors
    first.get_transfer_results.return_value = KVConnectorTransferResults(
        finished_recving={"req"}
    )
    second.get_transfer_results.return_value = KVConnectorTransferResults()
    third.get_transfer_results.return_value = KVConnectorTransferResults()

    assert worker.get_finished(set()) == (None, None)

    first.get_transfer_results.return_value = KVConnectorTransferResults()
    second.get_transfer_results.return_value = KVConnectorTransferResults(
        finished_recving={"req"}
    )
    assert worker.get_finished(set()) == (None, None)

    second.get_transfer_results.return_value = KVConnectorTransferResults()
    third.get_transfer_results.return_value = KVConnectorTransferResults(
        finished_recving={"req"}
    )
    assert worker.get_finished(set()) == (None, {"req"})

    third.get_transfer_results.return_value = KVConnectorTransferResults()
    first.get_transfer_results.return_value = KVConnectorTransferResults(
        finished_recving={"req"}
    )
    assert worker.get_finished(set()) == (None, None)

    first.get_transfer_results.return_value = KVConnectorTransferResults()
    assert worker.get_finished({"req"}) == (None, None)
    assert worker._async_load_progress == {}


@pytest.mark.parametrize("failed_source", [None, 0, 1])
def test_range_transfer_results_wait_for_failed_and_successful_sources(failed_source):
    worker = _make_policy_connector([(0, False)] * 3, [True] * 3)
    worker.bind_connector_metadata(
        MultiKVConnectorMetadata(
            metadata=(MagicMock(),) * 3, pending_async_loads={"req": (0, 1)}
        )
    )
    first, second, unused = worker._connectors
    first.get_transfer_results.return_value = KVConnectorTransferResults(
        finished_recving={"req"},
        failed_recving={"req"} if failed_source == 0 else set(),
    )
    second.get_transfer_results.return_value = KVConnectorTransferResults()
    unused.get_transfer_results.return_value = KVConnectorTransferResults(
        finished_recving={"req"}, failed_recving={"req"}
    )
    assert worker.get_transfer_results(set()) == KVConnectorTransferResults()

    first.get_transfer_results.return_value = KVConnectorTransferResults()
    second.get_transfer_results.return_value = KVConnectorTransferResults(
        finished_recving={"req"},
        failed_recving={"req"} if failed_source == 1 else set(),
    )
    assert worker.get_transfer_results(set()) == KVConnectorTransferResults(
        finished_recving={"req"},
        failed_recving={"req"} if failed_source is not None else set(),
    )
    assert worker.get_transfer_results(set()) == KVConnectorTransferResults()


@pytest.mark.parametrize("first_source", [0, 1])
@pytest.mark.parametrize("failed_source", [None, 0, 1])
@pytest.mark.parametrize("abort_timing", ["before", "with_first", "after_first"])
def test_range_transfer_results_aborted_request_waits_for_all_sources(
    first_source, failed_source, abort_timing
):
    """An aborted request's blocks remain in use until every writer drains."""
    worker = _make_policy_connector([(0, False)] * 3, [True] * 3)
    worker.bind_connector_metadata(
        MultiKVConnectorMetadata(
            metadata=(MagicMock(),) * 3, pending_async_loads={"req": (0, 1)}
        )
    )
    for child in worker._connectors:
        child.get_transfer_results.return_value = KVConnectorTransferResults()
    # A connector not assigned a range must not release this request's blocks.
    worker._connectors[
        2
    ].get_transfer_results.return_value = KVConnectorTransferResults(
        finished_recving={"req"}, failed_recving={"req"}
    )
    if abort_timing == "before":
        assert worker.get_transfer_results({"req"}) == KVConnectorTransferResults()

    first = worker._connectors[first_source]
    first.get_transfer_results.return_value = KVConnectorTransferResults(
        finished_recving={"req"},
        failed_recving={"req"} if failed_source == first_source else set(),
    )
    finished = {"req"} if abort_timing == "with_first" else set()
    assert worker.get_transfer_results(finished) == KVConnectorTransferResults()

    if abort_timing == "after_first":
        assert worker.get_transfer_results({"req"}) == KVConnectorTransferResults()
    # Duplicate notifications cannot substitute for the other source finishing.
    assert worker.get_transfer_results(set()) == KVConnectorTransferResults()

    last_source = 1 - first_source
    worker._connectors[
        last_source
    ].get_transfer_results.return_value = KVConnectorTransferResults(
        finished_recving={"req"},
        failed_recving={"req"} if failed_source == last_source else set(),
    )
    assert worker.get_transfer_results(set()) == KVConnectorTransferResults(
        finished_recving={"req"},
        failed_recving={"req"} if failed_source is not None else set(),
    )
    assert worker._async_load_progress == {}
    for child in worker._connectors:
        assert any(
            call.args == ({"req"},)
            for call in child.get_transfer_results.call_args_list
        )


def test_default_transfer_results_preserve_failures_and_async_saves():
    worker = _make_policy_connector([(0, False)] * 2, [True] * 2)
    worker._range_load = False
    worker._extra_async_saves = {"saved": 1}
    first, second = worker._connectors
    first.get_transfer_results.return_value = KVConnectorTransferResults(
        finished_sending={"saved"},
        finished_recving={"failed"},
        failed_recving={"failed"},
    )
    second.get_transfer_results.return_value = KVConnectorTransferResults(
        finished_sending={"saved"}, finished_recving={"loaded"}
    )

    assert worker.get_transfer_results(set()) == KVConnectorTransferResults(
        finished_sending={"saved"},
        finished_recving={"failed", "loaded"},
        failed_recving={"failed"},
    )
    assert worker._extra_async_saves == {}


def test_range_aware_second_allocation_update_is_forwarded_as_no_load():
    connector = _make_policy_connector([(64, True), (96, True)], [False, True])
    request = SimpleNamespace(request_id="req")
    assert connector.get_num_new_matched_tokens(request, 0) == (96, True)
    connector.update_state_after_alloc(request, MagicMock(), 96)
    for child in connector._connectors:
        child.reset_mock()

    blocks = MagicMock()
    connector.update_state_after_alloc(request, blocks, 0)

    for child in connector._connectors:
        child.update_state_after_alloc.assert_called_once_with(request, blocks, 0)
        child.update_state_after_alloc_for_range.assert_not_called()


def test_default_load_policy_still_selects_first_hit():
    connector = _make_policy_connector([(64, True), (96, True)], [False, True])
    connector._range_load = False
    load_plans = connector._load_plans = MagicMock()
    request = SimpleNamespace(request_id="req")

    assert connector.get_num_new_matched_tokens(request, 0) == (64, True)
    connector.update_state_after_alloc(request, blocks := MagicMock(), 64)

    first, second = connector._connectors
    first.update_state_after_alloc.assert_called_once_with(request, blocks, 64)
    second.update_state_after_alloc.assert_called_once_with(request, blocks, 0)
    load_plans.pop.assert_not_called()


def test_prom_metrics_skips_configured_connector_without_exporter():
    metrics = MultiKVConnectorPromMetrics.__new__(MultiKVConnectorPromMetrics)
    supported = MagicMock()
    metrics._prom_metrics = {"Supported": supported, "Unsupported": None}

    metrics.observe(
        {
            "Supported": {"bytes": 1},
            "Unsupported": {"bytes": 2},
        },
        engine_idx=3,
    )

    supported.observe.assert_called_once_with({"bytes": 1}, 3)


@pytest.mark.parametrize(
    "matches,supports_range,chosen",
    [
        ([(32, True), (64, True)], [True, True], 1),
        ([(64, True), (32, True)], [True, True], 0),
        ([(32, True), (64, True)], [False, False], 1),
    ],
)
def test_range_loaded_groups_follow_terminal_source(matches, supports_range, chosen):
    connector = _make_policy_connector(matches, supports_range)
    request = SimpleNamespace(request_id="req")
    for i, child in enumerate(connector._connectors):
        child.get_loaded_kv_cache_group_ids.return_value = (0, i + 1)

    assert connector.get_num_new_matched_tokens(request, 0) == (64, True)
    assert connector.get_loaded_kv_cache_group_ids(request) == (0, chosen + 1)
    connector._connectors[1 - chosen].get_loaded_kv_cache_group_ids.assert_not_called()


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
        # MultiConnector does not support process checkpoints yet.
        "supports_checkpoint",
        "checkpoint_prepare",
        "checkpoint_restore",
        "supports_load_range",
        "load_range_alignment",
        "update_state_after_alloc_for_range",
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


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize(
    ("kv_role", "bidirectional", "expected"),
    [
        ("kv_consumer", False, True),
        ("kv_producer", False, False),
        ("kv_producer", True, True),
    ],
)
def test_nixl_has_unordered_loads(multi, kv_role, bidirectional, expected):
    connector = "NixlConnector"
    extra_config = {"bidirectional_kv_xfer": bidirectional}
    if multi:
        child = {
            "kv_connector": connector,
            "kv_role": kv_role,
            "kv_connector_extra_config": extra_config,
        }
        connector = "MultiConnector"
        extra_config = {"connectors": [child]}
    scheduler = create_scheduler(
        create_vllm_config(
            kv_connector=connector,
            kv_role=kv_role,
            kv_connector_extra_config=extra_config,
        )
    )
    assert scheduler.connector is not None
    assert scheduler.connector.has_unordered_loads is expected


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
