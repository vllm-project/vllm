# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import filecmp
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
import torch

from tests.v1.kv_connector.umbp_test_utils import _hybrid_kv_cache_config
from tests.v1.kv_connector.unit.offloading_connector.utils import make_kv_cache_group
from tests.v1.kv_connector.unit.utils import (
    as_single_stage,
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    kv_cache_views,
    make_kv_cache_config,
    maybe_update_block_size,
    set_mtp_config,
)
from vllm import LLM, SamplingParams, TokensPrompt
from vllm.config import KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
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
    MultiConnector,
    MultiKVConnectorMetadata,
    MultiKVConnectorPromMetrics,
    MultiKVConnectorStats,
    MultiKVConnectorWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
    NixlKVConnectorStats,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.distributed.kv_transfer.kv_transfer_state import get_kv_transfer_group
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    MambaManager,
    RSWAManager,
    SlidingWindowManager,
)
from vllm.v1.engine.core_client import InprocClient
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MambaSpec
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    ReqContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import KVConnectorOutput, KVConnectorWorkerMetadata
from vllm.v1.request import RequestStatus
from vllm.v1.worker.gpu import kv_connector as gpu_kv_connector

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


def test_preemption_requires_all_connectors(mc: MultiConnector):
    first, second = cast(list[MagicMock], mc._connectors)
    first.can_preempt.return_value = True
    second.can_preempt.side_effect = lambda rid: rid != "busy"
    assert not mc.can_preempt("busy")
    assert mc.can_preempt("idle")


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


class RangeTransport(KVConnectorBase_V1, SupportsHMA):
    """Deterministic external transport; MultiConnector itself is real."""

    def __init__(self, config, role, kv_cache_config):
        super().__init__(config, role, kv_cache_config)
        self.options = config.kv_transfer_config.kv_connector_extra_config
        self.loads = []
        self.last_blocks: KVCacheBlocks | None = None
        self.lookups = []
        self.completions = KVConnectorTransferResults()

    @property
    def supports_load_range(self):
        return self.options.get("range", True)

    @property
    def load_range_alignment(self):
        return self.options.get("alignment")

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        self.lookups.append(num_computed_tokens)
        endpoint = self.options.get("endpoint", 0)
        if responses := self.options.get("lookup_responses"):
            endpoint = responses[(len(self.lookups) - 1) % len(responses)]
        if path := self.options.get("lookup_poll_log"):
            with Path(path).open("a") as log:
                log.write(request.request_id + "\n")
            assert len(self.lookups) <= 4, "Lookup did not make progress"
        return (
            None if endpoint is None else max(0, endpoint - num_computed_tokens),
            self.options.get("async", True),
        )

    def get_loaded_kv_cache_group_ids(self, request):
        return tuple(self.options.get("groups", [0]))

    def get_loadable_window_group_ids(self, request, end_token):
        if "windows" in self.options:
            return tuple(self.options["windows"].get(str(end_token), []))
        if end_token <= self.options.get("endpoint", 0):
            return tuple(g for g in self.options.get("groups", [0]) if g != 0)
        return ()

    def get_external_cache_hit_sources(self, request, num_external_tokens):
        source = self.options.get("source", CacheHitSource.DISK)
        return {source: num_external_tokens} if num_external_tokens else {}

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        self.last_blocks = blocks
        self.loads.append(num_external_tokens)

    def update_state_after_alloc_for_range(self, request, blocks, load_range):
        self.last_blocks = blocks
        self.loads.append(load_range)

    def get_transfer_results(self, finished_req_ids):
        return self.completions

    def get_block_ids_with_load_errors(self):
        return set(self.options.get("load_errors", []))

    def build_connector_meta(self, scheduler_output):
        return KVConnectorMetadata()

    def start_load_kv(self, forward_context, **kwargs):
        pass

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def wait_for_save(self):
        pass

    def request_finished_all_groups(self, request, block_ids):
        return False, None


KVConnectorFactory.register_connector("RangeTransport", __name__, "RangeTransport")


@dataclass
class FailedLoadMetadata(KVConnectorMetadata):
    request_ids: set[str]
    invalid_block_ids: set[int]


class FailingLoadTransport(RangeTransport):
    """External-service fault: lookup hits forever, while every GET fails."""

    def __init__(self, config, role, kv_cache_config):
        super().__init__(config, role, kv_cache_config)
        self.pending_loads = set()
        self.failed_loads = set()
        self.completed_loads = set()
        self.pending_invalid_blocks: set[int] = set()
        self.invalid_blocks: set[int] = set()

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if request.skip_reading_external_kv:
            return 0, False
        with Path(self.options["lookup_log"]).open("a") as log:
            log.write(request.request_id + "\n")
        return super().get_num_new_matched_tokens(request, num_computed_tokens)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if num_external_tokens:
            self.update_state_after_alloc_for_range(
                request, blocks, KVLoadRange(0, num_external_tokens)
            )

    def update_state_after_alloc_for_range(self, request, blocks, load_range):
        if load_range.num_tokens:
            self.pending_loads.add(request.request_id)
            if self.options.get("failure_signal") == "block":
                (block_ids,) = blocks.get_block_ids()
                block_size = self._kv_cache_config.kv_cache_groups[0].block_size
                self.pending_invalid_blocks.add(
                    block_ids[load_range.start_token // block_size]
                )

    def build_connector_meta(self, scheduler_output):
        metadata = FailedLoadMetadata(self.pending_loads, self.pending_invalid_blocks)
        self.pending_loads = set()
        self.pending_invalid_blocks = set()
        return metadata

    def start_load_kv(self, forward_context, **kwargs):
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, FailedLoadMetadata)
        self.failed_loads.update(metadata.request_ids)
        self.invalid_blocks.update(metadata.invalid_block_ids)

    def get_block_ids_with_load_errors(self):
        invalid_blocks = self.invalid_blocks
        self.invalid_blocks = set()
        return invalid_blocks

    def get_transfer_results(self, finished_req_ids):
        result = KVConnectorTransferResults(
            finished_recving=self.completed_loads,
            failed_recving=(
                set()
                if self.options.get("failure_signal") == "block"
                else self.failed_loads
            ),
        )
        self.completed_loads = self.failed_loads
        self.failed_loads = set()
        return result


KVConnectorFactory.register_connector(
    "FailingLoadTransport", __name__, "FailingLoadTransport"
)


def _range_config(options, policy="range_aware"):
    extra = {
        "connectors": [
            {
                "kv_connector": "RangeTransport",
                "kv_role": "kv_both",
                "kv_connector_extra_config": option,
            }
            for option in options
        ]
    }
    if policy is not None:
        extra["load_policy"] = policy
    return create_vllm_config(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra,
        max_num_batched_tokens=256,
        max_model_len=256,
    )


def _range_cache(kind="full", *, num_blocks=1000, sliding_window=32):
    full = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
    )
    groups = [make_kv_cache_group(["full"], full)]
    if kind == "mamba":
        layer = MambaManager.layer_config(
            MambaSpec(block_size=16, shapes=((4,),), dtypes=(torch.float32,)),
            enable_prefix_caching=True,
        )
        groups.append(make_kv_cache_group(["mamba"], layer))
    elif kind != "full":
        layer = SlidingWindowManager.layer_config(
            full, sliding_window=sliding_window, bounded_replay=kind == "bounded"
        )
        groups.append(make_kv_cache_group(["swa"], layer))
    return KVCacheConfig(
        num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups
    )


def _range_loads(connector: MultiConnector):
    loads = []
    for child in connector.sub_connectors:
        assert isinstance(child, RangeTransport)
        loads.append(child.loads)
    return loads


def _range_connector(options, policy="range_aware", role=KVConnectorRole.SCHEDULER):
    return MultiConnector(_range_config(options, policy), role, _range_cache())


@pytest.mark.parametrize(
    "options,local,adopted,expected",
    [
        (
            [{"endpoint": 64, "range": False}, {"endpoint": 96}],
            0,
            96,
            [0, 96],
        ),
        (
            [{"endpoint": 64}, {"endpoint": 96}],
            0,
            96,
            [KVLoadRange(0, 64), KVLoadRange(64, 96)],
        ),
        (
            [{"endpoint": 16}, {"endpoint": 64, "alignment": 32}, {"endpoint": 96}],
            0,
            96,
            [KVLoadRange(0, 16), 0, KVLoadRange(16, 96)],
        ),
        (
            [
                {"endpoint": 48, "range": False},
                {"endpoint": 64, "alignment": 64},
                {"endpoint": 128},
            ],
            0,
            128,
            [0, KVLoadRange(0, 64), KVLoadRange(64, 128)],
        ),
        ([{"endpoint": 64}, {"endpoint": 96}], 0, 0, [0, 0]),
        (
            [{"endpoint": 64, "range": False}, {"endpoint": 96}],
            32,
            64,
            [0, 64],
        ),
        (
            [{"endpoint": 60}, {"endpoint": 96}],
            0,
            96,
            [KVLoadRange(0, 48), KVLoadRange(48, 96)],
        ),
        ([{"endpoint": 60, "range": False}, {"endpoint": 96}], 0, 96, [0, 96]),
        ([{"endpoint": 64, "async": False}, {"endpoint": 96}], 0, 96, [0, 96]),
        ([{"endpoint": 12, "range": False}, {"endpoint": 96}], 0, 96, [0, 96]),
        (
            [{"endpoint": 60, "alignment": 24}, {"endpoint": 96, "alignment": 4}],
            0,
            96,
            [KVLoadRange(0, 48), KVLoadRange(48, 96)],
        ),
        (
            [{"endpoint": 48, "alignment": 64}, {"endpoint": 80}, {"endpoint": 112}],
            16,
            96,
            [0, KVLoadRange(16, 80), KVLoadRange(80, 112)],
        ),
        (
            [{"endpoint": 48, "alignment": 64}, {"endpoint": 80, "alignment": 64}],
            16,
            64,
            [0, 64],
        ),
        (
            [{"endpoint": 64, "range": False}, {"endpoint": 96}, {"endpoint": 128}],
            0,
            128,
            [0, KVLoadRange(0, 96), KVLoadRange(96, 128)],
        ),
        (
            [
                {"endpoint": 64, "range": False},
                {"endpoint": 96, "range": False},
                {"endpoint": 128},
            ],
            0,
            128,
            [0, 0, 128],
        ),
        (
            [{"endpoint": 64, "range": False}, {"endpoint": 70}],
            0,
            70,
            [0, 70],
        ),
        ([{"endpoint": 96}, {"endpoint": 96}], 0, 96, [96, 0]),
        ([{"endpoint": 96}, {"endpoint": 64}], 0, 96, [96, 0]),
        (
            [{"endpoint": 64, "range": False}, {"endpoint": 96, "range": False}],
            0,
            96,
            [0, 96],
        ),
        (
            [{"endpoint": 64}, {"endpoint": 96}],
            0,
            80,
            [KVLoadRange(0, 64), KVLoadRange(64, 80)],
        ),
        ([{"endpoint": 64}, {"endpoint": 96}], 0, 64, [KVLoadRange(0, 64), 0]),
        ([{"endpoint": 64}, {"endpoint": 96}], 0, 32, [KVLoadRange(0, 32), 0]),
    ],
)
@pytest.mark.cpu_test
def test_range_assignments(options, local, adopted, expected):
    connector = _range_connector(options)
    request = create_request(num_tokens=160)
    matched, _ = connector.get_num_new_matched_tokens(request, local)
    assert matched == max(o["endpoint"] for o in options) - local
    blocks = KVCacheBlocks(([],))
    connector.update_state_after_alloc(request, blocks, adopted)
    assert _range_loads(connector) == [[e] for e in expected]
    # A later no-load update must not repeat a transfer or discard replay state.
    connector.update_state_after_alloc(request, blocks, 0)
    assert _range_loads(connector) == [[e, 0] for e in expected]
    if adopted:
        assert connector.get_external_cache_hit_sources(request, adopted) == {
            CacheHitSource.DISK: adopted
        }


def _cpu_range_config(peer, cpu_index=0, **cpu_options):
    config = _range_config([peer])
    assert config.kv_transfer_config is not None
    config.kv_transfer_config.kv_connector_extra_config["connectors"].insert(
        cpu_index,
        {
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"cpu_bytes_to_use": 1 << 22, **cpu_options},
        },
    )
    return config


def _seed_offload_keys(
    manager: CPUOffloadingManager, keys: list[bytes], positions: list[int]
) -> None:
    writer = ReqContext("writer")
    manager.on_new_request(writer)
    assert manager.prepare_store(
        keys, positions, writer, trigger=StoreTrigger.ON_COMPUTE
    )
    manager.complete_store(keys, positions, writer, trigger=StoreTrigger.ON_COMPUTE)
    manager.on_request_finished(writer)


@contextmanager
def _open_cpu_range(config, cache, cpu_index=0):
    multi = MultiConnector(config, KVConnectorRole.SCHEDULER, as_single_stage(cache))
    try:
        cpu = multi.sub_connectors[cpu_index]
        assert isinstance(cpu, OffloadingConnector)
        manager = cpu.scheduler.manager
        assert isinstance(manager, CPUOffloadingManager)
        yield multi, cpu, manager
    finally:
        multi.shutdown()


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "cpu_index,local,peer_end,adopted,cpu_range,peer_load",
    [
        (0, 0, 128, 128, (0, 96), KVLoadRange(96, 128)),
        (0, 16, 128, 112, (16, 96), KVLoadRange(96, 128)),
        (0, 0, 128, 48, (0, 48), 0),
        (0, 0, 128, 0, None, 0),
        (1, 0, 128, 128, None, 128),
        (1, 0, 32, 32, None, KVLoadRange(0, 32)),
        (1, 0, 32, 96, (32, 96), KVLoadRange(0, 32)),
        (1, 0, 16, 79, (16, 79), KVLoadRange(0, 16)),
    ],
)
def test_cpu_offload_loads_only_assigned_blocks(
    cpu_index, local, peer_end, adopted, cpu_range, peer_load
):
    """A CPU hit can be shortened or share the GPU table with another source."""
    config = _cpu_range_config({"endpoint": peer_end}, cpu_index, blocks_per_chunk=2)
    multi = MultiConnector(
        config, KVConnectorRole.SCHEDULER, as_single_stage(_range_cache())
    )
    try:
        cpu = multi.sub_connectors[cpu_index]
        peer = multi.sub_connectors[1 - cpu_index]
        assert isinstance(cpu, OffloadingConnector)
        assert isinstance(peer, RangeTransport)
        manager = cpu.scheduler.manager
        assert isinstance(manager, CPUOffloadingManager)
        request = create_request(num_tokens=160)
        keys = [make_offload_key(h, 0) for h in request.block_hashes[1:6:2]]
        positions = [32, 64, 96]
        _seed_offload_keys(manager, keys, positions)

        multi.on_new_request(request)
        assert multi.get_num_new_matched_tokens(request, local) == (
            max(peer_end, 96) - local,
            True,
        )
        ids = [8, 2, 5, 1, 7, 4, 3, 6]
        blocks = KVCacheBlocks(([KVCacheBlock(i) for i in ids],))
        multi.update_state_after_alloc(request, blocks, adopted)
        assert peer.loads == [peer_load]
        if cpu_range is not None:
            start, end = cpu_range
            sources = {CacheHitSource.HOST: end - start}
            if peer_load:
                sources[CacheHitSource.DISK] = peer_load.num_tokens
            assert multi.get_external_cache_hit_sources(request, adopted) == sources
        if adopted:
            # A subsequent no-load update must preserve the original transfer.
            multi.update_state_after_alloc(request, blocks, 0)
        if cpu_range is None:
            # A declined plan must release its pins even before step cleanup.
            assert all(manager.is_evictable(key) for key in keys)
        meta = multi.build_connector_meta(SchedulerOutput.make_empty())
        cpu_meta = meta.metadata[cpu_index]
        assert isinstance(cpu_meta, OffloadingConnectorMetadata)
        if cpu_range is None:
            assert not cpu_meta.load_jobs
            return

        start, end = cpu_range
        ((job_id, job),) = cpu_meta.load_jobs.items()
        assert isinstance(job.dst_spec, GPULoadStoreSpec)
        assert job.dst_spec.block_indices == [start // 16]
        assert job.dst_spec.block_ids.tolist() == ids[start // 16 : (end + 15) // 16]
        for key, pos in zip(keys, positions):
            assert manager.is_evictable(key) == (pos <= start or pos - 32 >= end)
        report = OffloadingWorkerMetadata()
        report.mark_completed(job_id)
        cpu.update_connector_output(KVConnectorOutput(kv_connector_worker_meta=report))
        assert all(manager.is_evictable(key) for key in keys)
    finally:
        multi.shutdown()


@pytest.mark.cpu_test
def test_cpu_offload_tiering_supports_range_loads():
    config = _cpu_range_config(
        {"endpoint": 32},
        spec_name="TieringOffloadingSpec",
        # No secondary tiers so the scheduler can run without a worker mmap.
        secondary_tiers=[],
    )
    multi = MultiConnector(
        config, KVConnectorRole.SCHEDULER, as_single_stage(_range_cache())
    )
    try:
        assert multi.sub_connectors[0].supports_load_range
    finally:
        multi.shutdown()


def _prefill_cpu_store(
    scheduler: Scheduler, length: int, prefix: int, *, cpu_index=0, complete_store: bool
):
    seed = create_request(num_tokens=length, common_prefix_len=prefix, max_tokens=1)
    scheduler.add_request(seed)
    output = scheduler.schedule()
    meta = output.kv_connector_metadata
    assert isinstance(meta, MultiKVConnectorMetadata)
    cpu = meta.metadata[cpu_index]
    assert isinstance(cpu, OffloadingConnectorMetadata)
    done = (
        OffloadingWorkerMetadata(completed_jobs=dict.fromkeys(cpu.store_jobs, 1))
        if complete_store
        else None
    )
    worker_meta = (
        MultiKVConnectorWorkerMetadata((None, done) if cpu_index else (done, None))
        if done
        else None
    )
    scheduler.update_from_output(
        output,
        create_model_runner_output([seed], kv_connector_worker_meta=worker_meta),
    )
    return cpu.store_jobs


@pytest.fixture
def range_scheduler(request):
    def prepare(*, cpu_index=0, sync_load_budget_bytes=0):
        peer_first = cpu_index == 1
        config = _cpu_range_config(
            {
                "lookup_responses": [0, 0, 32] if peer_first else [0, 0, 63],
                "source": CacheHitSource.P2P,
            },
            cpu_index=cpu_index,
            sync_load_budget_bytes=sync_load_budget_bytes,
        )
        scheduler = create_scheduler(config, num_blocks=5)
        request.addfinalizer(scheduler.shutdown)

        prefix = 64 if peer_first else 32
        _prefill_cpu_store(
            scheduler, prefix, prefix, cpu_index=cpu_index, complete_store=True
        )
        assert scheduler.reset_prefix_cache(reset_connector=False)
        # Hold the CPU destinations so the peer gets the store's blocks first.
        pool = scheduler.kv_cache_manager.block_pool
        reserved = pool.get_new_blocks(2) if peer_first else []
        ((store_id, store),) = _prefill_cpu_store(
            scheduler, 32, 0, cpu_index=cpu_index, complete_store=False
        ).items()
        pool.free_blocks(reserved)

        length = 64 if peer_first else 63
        req = create_request(num_tokens=length, common_prefix_len=length)
        scheduler.add_request(req)
        output = scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        multi = scheduler.connector
        assert isinstance(multi, MultiConnector)
        peer = multi.sub_connectors[1 - cpu_index]
        assert isinstance(peer, RangeTransport)
        meta = output.kv_connector_metadata
        assert isinstance(meta, MultiKVConnectorMetadata)
        cpu = meta.metadata[cpu_index]
        assert isinstance(cpu, OffloadingConnectorMetadata)
        (blocks,) = scheduler.kv_cache_manager.get_block_ids(req.request_id)
        assert peer.last_blocks is not None
        assert peer.last_blocks.get_block_ids() == (blocks,)
        return scheduler, req, output, peer, cpu, blocks, store_id, store

    return prepare


def _finish_range_load(scheduler, req, output, report, *, failed=False):
    scheduler.update_from_output(
        output,
        create_model_runner_output(
            [],
            finished_recving={req.request_id},
            failed_recving={req.request_id} if failed else None,
            kv_connector_worker_meta=MultiKVConnectorWorkerMetadata((report, None)),
        ),
    )


@pytest.mark.cpu_test
def test_cpu_offload_split_load_flushes_peer_suffix_and_resumes(range_scheduler):
    scheduler, req, output, peer, cpu, blocks, store_id, store = range_scheduler()
    assert isinstance(store.src_spec, GPULoadStoreSpec)
    assert set(store.src_spec.block_ids.tolist()) == set(blocks[2:])
    assert cpu.jobs_to_flush == {store_id}
    assert cpu.jobs_to_wait == {store_id}
    ((load_id, load),) = cpu.load_jobs.items()
    assert isinstance(load.dst_spec, GPULoadStoreSpec)
    assert load.dst_spec.block_ids.tolist() == blocks[:2]
    assert peer.loads[-1] == KVLoadRange(32, 63)
    assert output.kv_connector_metadata.pending_async_loads == {req.request_id: (0, 1)}
    assert scheduler.connector.get_external_cache_hit_sources(req, 63) == {
        CacheHitSource.HOST: 32,
        CacheHitSource.P2P: 31,
    }
    report = OffloadingWorkerMetadata(completed_jobs={store_id: 1})
    report.mark_completed(load_id)
    _finish_range_load(scheduler, req, output, report)
    assert scheduler.schedule().num_scheduled_tokens == {req.request_id: 1}


@pytest.mark.cpu_test
def test_cpu_offload_split_load_flushes_store_reused_only_by_peer_prefix(
    range_scheduler,
):
    _, _, _, peer, cpu, blocks, store_id, store = range_scheduler(cpu_index=1)
    assert peer.loads[-1] == KVLoadRange(0, 32)
    ((_, load),) = cpu.load_jobs.items()
    assert isinstance(load.dst_spec, GPULoadStoreSpec)
    assert load.dst_spec.block_ids.tolist() == blocks[2:]
    assert isinstance(store.src_spec, GPULoadStoreSpec)
    assert set(store.src_spec.block_ids.tolist()) == set(blocks[:2])
    assert cpu.jobs_to_flush == {store_id}
    assert cpu.jobs_to_wait == {store_id}


def _offload_metadata(output: SchedulerOutput) -> OffloadingConnectorMetadata:
    meta = output.kv_connector_metadata
    assert isinstance(meta, MultiKVConnectorMetadata)
    cpu = meta.metadata[0]
    assert isinstance(cpu, OffloadingConnectorMetadata)
    return cpu


@pytest.mark.cpu_test
@pytest.mark.parametrize("load", ["async", "sync", "miss"])
@pytest.mark.parametrize("reset", [False, True])
def test_peer_load_waits_only_for_overlapping_stores(request, load, reset):
    """A sync peer can write the tail block even when we recompute its token."""
    config = _cpu_range_config(
        {
            "lookup_responses": [0, 0, 0, 0 if load == "miss" else 16],
            "async": load == "async",
        }
    )
    config.scheduler_config.async_scheduling = False
    scheduler = create_scheduler(config, num_blocks=4)
    request.addfinalizer(scheduler.shutdown)
    stores = {}
    for _ in range(3):
        ((job_id, job),) = _prefill_cpu_store(
            scheduler, 16, 0, complete_store=False
        ).items()
        assert isinstance(job.src_spec, GPULoadStoreSpec)
        (source,) = job.src_spec.block_ids.tolist()
        stores[source] = job_id
    assert len(stores) == 3

    if reset:
        assert scheduler.reset_connector_cache()
    reader = create_request(num_tokens=17)
    scheduler.add_request(reader)
    output = scheduler.schedule()
    cpu = _offload_metadata(output)
    (targets,) = scheduler.kv_cache_manager.get_block_ids(reader.request_id)
    assert len(targets) == (1 if load == "async" else 2)
    overlaps = {stores[block] for block in targets}
    assert cpu.jobs_to_flush == (set(stores.values()) if reset else overlaps)
    assert cpu.jobs_to_wait == (set() if load == "miss" else overlaps)


@pytest.mark.cpu_test
@pytest.mark.parametrize("resume", ["streaming", "async_load"])
def test_peer_load_ignores_resumed_requests(request, resume):
    """Only the sync peer needs a host wait. The resumed request just computes."""
    config = _cpu_range_config({"lookup_responses": [0, 0, 0, 0, 16], "async": False})
    config.scheduler_config.async_scheduling = False
    scheduler = create_scheduler(config, num_blocks=5)
    request.addfinalizer(scheduler.shutdown)
    _prefill_cpu_store(scheduler, 16, 16, complete_store=True)
    assert scheduler.reset_prefix_cache(reset_connector=False)
    # Leave one block without a pending store for the session. Its continuation
    # reuses the first store's block and the sync peer reuses the other two.
    (compute_store,) = _prefill_cpu_store(scheduler, 16, 0, complete_store=False)
    (peer_store,) = _prefill_cpu_store(scheduler, 32, 0, complete_store=False)
    if resume == "streaming":
        session = create_request(request_id=0, num_tokens=16, max_tokens=1)
        session.resumable = True
        scheduler.add_request(session)
        output = scheduler.schedule()
        assert _offload_metadata(output).store_jobs
        scheduler.update_from_output(output, create_model_runner_output([session]))
        assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
        continuation = create_request(request_id=0, num_tokens=1)
        continuation.resumable = True
        scheduler.add_request(continuation)
    else:
        session = create_request(num_tokens=17, common_prefix_len=16)
        scheduler.add_request(session)
        output = scheduler.schedule()
        assert session.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        (load_id,) = _offload_metadata(output).load_jobs
        report = OffloadingWorkerMetadata(completed_jobs={load_id: 1})
        _finish_range_load(scheduler, session, output, report)

    reader = create_request(num_tokens=17)
    scheduler.add_request(reader)
    output = scheduler.schedule()
    assert output.has_sync_kv_loads
    assert output.num_scheduled_tokens == {session.request_id: 1, reader.request_id: 1}
    cpu = _offload_metadata(output)
    assert cpu.jobs_to_wait == {peer_store}
    assert cpu.jobs_to_flush == {compute_store, peer_store}


@pytest.mark.cpu_test
def test_peer_load_keeps_hybrid_eviction_order(request):
    """An offload fence must preserve Core's cross-group tail-first order."""
    config = _cpu_range_config({"lookup_responses": [0, 64], "groups": [0, 1]})
    config.scheduler_config.async_scheduling = False
    cache = make_kv_cache_config(16, swa_enabled=True, sw_size=32, num_blocks=17)
    scheduler = create_scheduler(config, num_blocks=17, kv_cache_config=cache)
    request.addfinalizer(scheduler.shutdown)
    manager = scheduler.kv_cache_manager
    writer = create_request(num_tokens=128, common_prefix_len=128, max_tokens=1)
    scheduler.add_request(writer)
    output = scheduler.schedule()
    stores = _offload_metadata(output).store_jobs
    scheduler.update_from_output(output, create_model_runner_output([writer]))
    order = [block.block_id for block in manager.iter_free_block_hashes(16)]
    reader = create_request(num_tokens=65)
    scheduler.add_request(reader)
    output = scheduler.schedule()
    assert reader.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    targets = {
        bid
        for group in manager.get_block_ids(reader.request_id)
        for bid in group
        if bid
    }
    assert targets == set(order[: len(targets)])
    waits = _offload_metadata(output).jobs_to_wait
    assert waits and waits <= stores.keys()
    replay = create_request(num_tokens=129, common_prefix_len=128)
    assert manager.get_computed_blocks(replay)[1] >= 64


@pytest.mark.cpu_test
def test_cpu_offload_sync_load_falls_back_to_async_peer(range_scheduler):
    scheduler, req, output, peer, cpu, _, store_id, _ = range_scheduler(
        sync_load_budget_bytes=1 << 20
    )
    assert not cpu.load_jobs
    assert peer.loads[-1] == 63
    assert output.kv_connector_metadata.pending_async_loads == {req.request_id: (1,)}
    assert scheduler.connector.get_external_cache_hit_sources(req, 63) == {
        CacheHitSource.P2P: 63
    }
    report = OffloadingWorkerMetadata(completed_jobs={store_id: 1})
    _finish_range_load(scheduler, req, output, report)
    assert scheduler.schedule().num_scheduled_tokens == {req.request_id: 1}


@pytest.mark.cpu_test
def test_cpu_offload_abort_during_split_load_releases_blocks(range_scheduler):
    scheduler, req, output, _, cpu, _, store_id, _ = range_scheduler()
    (load_id,) = cpu.load_jobs
    report = OffloadingWorkerMetadata(completed_jobs={store_id: 1})
    report.mark_completed(load_id)
    scheduler.finish_requests(req.request_id, RequestStatus.FINISHED_ABORTED)
    _finish_range_load(scheduler, req, output, report)
    assert req.status == RequestStatus.FINISHED_ABORTED
    assert req.request_id not in scheduler.requests
    assert scheduler.reset_prefix_cache(reset_connector=False)


@pytest.mark.cpu_test
def test_cpu_offload_failure_releases_split_load_blocks(range_scheduler):
    scheduler, req, output, _, cpu, _, store_id, _ = range_scheduler()
    (load_id,) = cpu.load_jobs
    report = OffloadingWorkerMetadata(completed_jobs={store_id: 1})
    report.mark_completed(load_id, success=False)
    _finish_range_load(scheduler, req, output, report, failed=True)
    assert req.status == RequestStatus.FINISHED_ERROR
    assert req.request_id not in scheduler.requests
    assert scheduler.reset_prefix_cache(reset_connector=False)


@pytest.mark.cpu_test
@pytest.mark.parametrize("layout", ["swa_only", "mamba_only", "chunked_local", "rswa"])
def test_cpu_offload_hybrid_rejects_unsupported_range_layouts(layout):
    cache = _range_cache("mamba" if "mamba" in layout else "swa", num_blocks=64)
    full = cache.kv_cache_groups[0].kv_cache_specs["full"]
    assert isinstance(full, AttentionSpec)
    if layout.endswith("_only"):
        cache.kv_cache_groups = cache.kv_cache_groups[1:]
    elif layout == "chunked_local":
        cfg = ChunkedLocalAttentionManager.layer_config(full, attention_chunk_size=32)
        cache.kv_cache_groups[1] = make_kv_cache_group(["chunked"], cfg)
    else:
        cfg = RSWAManager.layer_config(full, rswa_window=32)
        cache.kv_cache_groups[0] = make_kv_cache_group(["rswa"], cfg)
    with _open_cpu_range(_cpu_range_config({"endpoint": 32}), cache) as (_, cpu, _):
        assert not cpu.supports_load_range


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "kind,cpu_idx,cpu_end,peer_end,peer_groups,cpu_range,owns_win,swa_window",
    [
        ("swa", 0, 64, 96, [0, 1], (0, 64), False, 32),  # prefix-only on CPU
        ("mamba", 0, 64, 96, [0, 1], (0, 64), False, 32),
        ("swa", 1, 96, 80, [0], (80, 96), True, 32),  # peer-first; SWA starts before 80
        ("mamba", 1, 96, 80, [0], (80, 96), True, 32),
        ("swa", 1, 96, 96, [0], None, True, 32),  # window-only on CPU
        ("mamba", 1, 96, 96, [0], None, True, 32),
        ("swa", 1, 96, 96, [0], None, True, 1),  # window-only, zero retained blocks
    ],
)
def test_cpu_offload_hybrid_range_loads(
    kind, cpu_idx, cpu_end, peer_end, peer_groups, cpu_range, owns_win, swa_window
):
    cfg = _cpu_range_config({"endpoint": peer_end, "groups": peer_groups}, cpu_idx)
    cache = _range_cache(kind, num_blocks=64, sliding_window=swa_window)
    with _open_cpu_range(cfg, cache, cpu_idx) as (multi, _, manager):
        request = create_request(num_tokens=160)
        n = cpu_end // 16
        full_keys = [make_offload_key(h, 0) for h in request.block_hashes[:n]]
        win_keys = [make_offload_key(h, 1) for h in request.block_hashes[:n]]
        _seed_offload_keys(
            manager, full_keys + win_keys, [16 * (i + 1) for i in range(n)] * 2
        )
        multi.on_new_request(request)
        assert multi.get_num_new_matched_tokens(request, 0) == (96, True)
        w_start = 6 if swa_window == 1 else (4 if kind == "swa" else 5)
        full_ids = list(range(10, 16))
        win_ids = [20 + i if i >= w_start else 0 for i in range(6)]
        blocks = KVCacheBlocks(
            ([KVCacheBlock(i) for i in full_ids], [KVCacheBlock(i) for i in win_ids])
        )
        multi.update_state_after_alloc(request, blocks, 96)

        cpu_meta = multi.build_connector_meta(SchedulerOutput.make_empty()).metadata[
            cpu_idx
        ]
        assert isinstance(cpu_meta, OffloadingConnectorMetadata)
        ((_, job),) = cpu_meta.load_jobs.items()
        assert isinstance(job.dst_spec, GPULoadStoreSpec)
        s_blk, e_blk = (
            (0, 0) if cpu_range is None else (cpu_range[0] // 16, cpu_range[1] // 16)
        )
        exp_full = full_ids[s_blk:e_blk]
        exp_win = win_ids[w_start:] if owns_win else []
        assert job.dst_spec.group_sizes == [len(exp_full), len(exp_win)]
        assert job.dst_spec.block_indices == [
            s_blk if exp_full else 0,
            w_start if owns_win else 0,
        ]
        assert job.dst_spec.block_ids.tolist() == exp_full + exp_win
        pinned = set(full_keys[s_blk:e_blk]) | (
            set(win_keys[w_start:]) if owns_win else set()
        )
        assert all(
            manager.is_evictable(k) == (k not in pinned) for k in full_keys + win_keys
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize("commit_readable_hits", [True, False])
@pytest.mark.parametrize(
    "kind,swa_window,bpc,hit_end,query_end,expected",
    [
        ("swa", 32, 1, 96, 80, ()),
        ("swa", 64, 1, 48, 32, (1,)),
        ("swa", 32, 4, 128, 96, ()),  # leading blocks in stored chunk may be null
        ("mamba", 32, 1, 96, 64, ()),
    ],
)
def test_cpu_offload_hybrid_window_ids_shortened_prefix(
    commit_readable_hits, kind, swa_window, bpc, hit_end, query_end, expected
):
    cfg = _cpu_range_config({"endpoint": 128, "groups": [0, 1]}, blocks_per_chunk=bpc)
    cache = _range_cache(kind, num_blocks=64, sliding_window=swa_window)
    with _open_cpu_range(cfg, cache) as (_, cpu, manager):
        request = create_request(num_tokens=160)
        stride = 16 * bpc
        n = hit_end // stride
        keys = [
            make_offload_key(request.block_hashes[(i + 1) * bpc - 1], g)
            for g in (0, 1)
            for i in range(n)
        ]
        _seed_offload_keys(manager, keys, [stride * (i + 1) for i in range(n)] * 2)
        cpu.on_new_request(request)
        if commit_readable_hits:
            assert cpu.get_num_new_matched_tokens(request, 0) == (hit_end, True)
        else:
            assert cpu.scheduler.get_num_new_matched_tokens(
                request, 0, commit_readable_hits=False
            ) == (hit_end, True)
        assert cpu.get_loadable_window_group_ids(request, query_end) == expected


@pytest.mark.cpu_test
def test_cpu_offload_hybrid_misaligned_mamba_not_advertised():
    """A hit that SWA ends inside a Mamba chunk falls back to the previous state."""
    cache = _range_cache("swa", num_blocks=64)
    full = AttentionSpec(
        block_size=32, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
    )
    mamba = MambaManager.layer_config(
        MambaSpec(block_size=32, shapes=((4,),), dtypes=(torch.float32,)),
        enable_prefix_caching=True,
    )
    cache.kv_cache_groups[0] = make_kv_cache_group(["full"], full)
    cache.kv_cache_groups.append(make_kv_cache_group(["mamba"], mamba))
    cfg = _cpu_range_config({"endpoint": 96, "groups": [0, 1, 2]})
    cfg.cache_config.block_size = 32
    cfg.cache_config.mamba_block_size = 32
    with _open_cpu_range(cfg, cache) as (_, cpu, manager):
        request = create_request(num_tokens=128)
        keys = (
            [make_offload_key(request.block_hashes[i], 0) for i in (1, 3, 5)]
            + [make_offload_key(request.block_hashes[i], 1) for i in (2, 3, 4)]
            + [make_offload_key(request.block_hashes[i], 2) for i in (3, 5)]
        )
        _seed_offload_keys(manager, keys, [32, 64, 96, 48, 64, 80, 64, 96])
        cpu.on_new_request(request)
        assert cpu.get_num_new_matched_tokens(request, 0) == (64, True)
        assert cpu.get_loadable_window_group_ids(request, 64) == (1, 2)
        assert 2 not in cpu.get_loadable_window_group_ids(request, 48)


@pytest.mark.cpu_test
def test_cpu_offload_hybrid_partial_tail_truncated_range():
    """A Mamba partial-tail hit shortened to a block boundary loads complete chunks."""
    cache = _range_cache("mamba", num_blocks=64)
    full = AttentionSpec(
        block_size=32, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
    )
    cache.kv_cache_groups[0] = make_kv_cache_group(["full"], full)
    cache.cache_hit_alignment_tokens = 16
    config = _cpu_range_config({"endpoint": 64, "groups": [0, 1]})
    config.cache_config.block_size = 32
    config.cache_config.mamba_block_size = 16
    with _open_cpu_range(config, cache) as (multi, cpu, manager):
        assert cpu.scheduler.config.supports_partial_tail
        request = create_request(num_tokens=96)
        keys = [
            make_offload_key(request.block_hashes[i], g) for i in (1, 2) for g in (0, 1)
        ]
        _seed_offload_keys(manager, keys, [32, 32, 48, 48])
        multi.on_new_request(request)
        assert multi.get_num_new_matched_tokens(request, 0) == (64, True)
        assert not manager.is_evictable(keys[2]) and not manager.is_evictable(keys[3])
        blocks = KVCacheBlocks(
            (
                [KVCacheBlock(10), KVCacheBlock(11)],
                [KVCacheBlock(i) for i in (0, 0, 0, 23)],
            )
        )
        multi.update_state_after_alloc(request, blocks, 64)
        cpu_meta = multi.build_connector_meta(SchedulerOutput.make_empty()).metadata[0]
        assert isinstance(cpu_meta, OffloadingConnectorMetadata)
        ((_, job),) = cpu_meta.load_jobs.items()
        assert isinstance(job.dst_spec, GPULoadStoreSpec)
        assert job.dst_spec.group_sizes == [1, 0]
        assert job.dst_spec.block_ids.tolist() == [10]
        assert not manager.is_evictable(keys[0])
        assert manager.is_evictable(keys[2]) and manager.is_evictable(keys[3])


@pytest.mark.cpu_test
@pytest.mark.parametrize("kind", ["swa", "mamba", "bounded"])
def test_cpu_offload_hybrid_split_load_scheduler_and_fence(kind):
    # Sized so only the skipped/unoffloaded window group reuses pending-store blocks.
    num_blocks = 10 if kind == "swa" else 9
    peer = {
        "lookup_responses": [0, 0, 64],
        "groups": [0, 1],
        "windows": {"64": [1]},
        "source": CacheHitSource.P2P,
    }
    scheduler = create_scheduler(
        _cpu_range_config(peer),
        num_blocks=num_blocks,
        kv_cache_config=_range_cache(kind, num_blocks=num_blocks),
    )
    try:
        _prefill_cpu_store(scheduler, 33, 33, complete_store=True)
        assert scheduler.reset_prefix_cache(reset_connector=False)
        pending = _prefill_cpu_store(scheduler, 49, 0, complete_store=False)
        assert pending
        pending_blocks = {
            b
            for job in pending.values()
            if isinstance(job.src_spec, GPULoadStoreSpec)
            for b in job.src_spec.block_ids.tolist()
            if b != 0
        }

        req = create_request(num_tokens=65, common_prefix_len=65)
        scheduler.add_request(req)
        output = scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        full_blocks, win_blocks = scheduler.kv_cache_manager.get_block_ids(
            req.request_id
        )
        assert set(full_blocks).isdisjoint(pending_blocks)
        assert set(win_blocks) & pending_blocks
        meta = output.kv_connector_metadata
        assert isinstance(meta, MultiKVConnectorMetadata)
        cpu = meta.metadata[0]
        assert isinstance(cpu, OffloadingConnectorMetadata)
        assert cpu.jobs_to_flush and set(pending) & cpu.jobs_to_flush
        assert cpu.jobs_to_wait == cpu.jobs_to_flush
        ((load_id, load),) = cpu.load_jobs.items()
        assert isinstance(load.dst_spec, GPULoadStoreSpec)
        assert load.dst_spec.group_sizes == ([2] if kind == "bounded" else [2, 0])
        report = OffloadingWorkerMetadata(completed_jobs=dict.fromkeys(pending, 1))
        report.mark_completed(load_id)
        _finish_range_load(scheduler, req, output, report)
        assert scheduler.schedule().num_scheduled_tokens == {req.request_id: 1}
    finally:
        scheduler.shutdown()


@pytest.mark.cpu_test
def test_step_scoped_match_is_polled_again_before_alloc():
    connector = _range_connector(
        [
            {"lookup_responses": [64, 0]},
            {"lookup_responses": [None, 96]},
        ]
    )
    request = create_request(num_tokens=160)
    assert connector.get_num_new_matched_tokens(request, 0) == (None, False)
    assert connector.get_num_new_matched_tokens(request, 0) == (96, True)
    connector.update_state_after_alloc(request, KVCacheBlocks(([],)), 96)
    assert [c.lookups for c in connector.sub_connectors] == [[0, 0], [0, 0]]
    assert _range_loads(connector) == [[0], [96]]


@pytest.mark.cpu_test
def test_shortened_window_fallback_preserves_async_source_on_tie():
    connector = MultiConnector(
        _range_config(
            [
                {"endpoint": 48, "windows": {"96": [1]}},
                {"endpoint": 96, "async": False, "range": False},
                {"endpoint": 96},
            ]
        ),
        KVConnectorRole.SCHEDULER,
        _range_cache("bounded"),
    )
    request = create_request(num_tokens=160)
    assert connector.get_num_new_matched_tokens(request, 0) == (96, True)
    assert connector.get_loaded_kv_cache_group_ids_for_prefix(request, 80) == (0,)
    connector.update_state_after_alloc(request, KVCacheBlocks(([], [])), 80)
    assert _range_loads(connector) == [[0], [0], [80]]
    assert connector._load_plans[request.request_id].is_async


@pytest.mark.cpu_test
def test_range_lookup_waits_for_all_sources():
    connector = _range_connector([{"endpoint": None}, {"endpoint": 96}])
    request = create_request(num_tokens=160)
    assert connector.get_num_new_matched_tokens(request, 0) == (None, False)
    assert [c.lookups for c in connector.sub_connectors] == [[0], [0]]


@pytest.mark.parametrize("ready_first", [0, 1])
@pytest.mark.parametrize("first_hit", [0, 64])
@pytest.mark.cpu_test
def test_range_lookup_repolls_completed_sources(ready_first, first_hit):
    """Repoll both children when a connector is still waiting on its lookup."""
    endpoints = [first_hit, 96]
    connector = _range_connector(
        [
            {"lookup_responses": [end, end] if i == ready_first else [None, end]}
            for i, end in enumerate(endpoints)
        ]
    )
    request = create_request(num_tokens=160)
    assert connector.get_num_new_matched_tokens(request, 0) == (None, False)
    assert connector.get_num_new_matched_tokens(request, 0) == (96, True)
    assert [c.lookups for c in connector.sub_connectors] == [[0, 0], [0, 0]]
    connector.update_state_after_alloc(request, KVCacheBlocks(([],)), 96)
    assert _range_loads(connector) == (
        [[KVLoadRange(0, 64)], [KVLoadRange(64, 96)]] if first_hit else [[0], [96]]
    )


@pytest.mark.parametrize("change", ["computed", "tokens", "finish", "new", "reset"])
@pytest.mark.cpu_test
def test_range_lookup_repolls_all_sources_after_step_changes(change):
    connector = _range_connector(
        [
            {"lookup_responses": [64, None, 64, None]},
            {"lookup_responses": [None, 96, 96, None]},
        ]
    )
    request = create_request(request_id=99124, num_tokens=160)
    assert connector.get_num_new_matched_tokens(request, 0) == (None, False)
    local = 0
    if change == "computed":
        local = 16
    elif change == "tokens":
        request.append_output_token_ids(42)
    elif change == "finish":
        connector.request_finished_all_groups(request, ([],))
    elif change == "new":
        request = create_request(request_id=99124, num_tokens=160, common_prefix_len=1)
        connector.on_new_request(request)
    else:
        assert connector.reset_cache()
    assert connector.get_num_new_matched_tokens(request, local) == (None, False)
    assert connector.get_num_new_matched_tokens(request, local) == (96 - local, True)
    assert [c.lookups for c in connector.sub_connectors] == [
        [0, local, local],
        [0, local, local],
    ]
    # A completed round is not a permanent cache, even for the same request.
    assert connector.get_num_new_matched_tokens(request, local) == (None, False)
    assert [len(c.lookups) for c in connector.sub_connectors] == [4, 4]


@pytest.mark.cpu_test
def test_range_load_errors_are_unioned():
    connector = _range_connector([{"load_errors": [1, 2]}, {"load_errors": [2, 3]}])
    assert connector.get_block_ids_with_load_errors() == {1, 2, 3}


@pytest.mark.parametrize("alignment", [0, -1])
@pytest.mark.cpu_test
def test_range_invalid_alignment(alignment):
    connector = _range_connector(
        [{"endpoint": 64}, {"endpoint": 96, "alignment": alignment}]
    )
    with pytest.raises(ValueError, match="load_range_alignment must be positive"):
        connector.get_num_new_matched_tokens(create_request(num_tokens=160), 0)


@pytest.mark.cpu_test
def test_unknown_range_policy():
    with pytest.raises(ValueError, match="Unknown MultiConnector load_policy"):
        _range_connector([{"endpoint": 64}], policy="range-aware")


@pytest.mark.parametrize("multi_layer", [False, True])
@pytest.mark.parametrize("range_capable", [False, True])
@pytest.mark.cpu_test
def test_recurrent_load_uses_single_source(multi_layer, range_capable):
    spec = MambaSpec(block_size=16, shapes=((1, 1),), dtypes=(torch.float32,))
    cache = KVCacheConfig(
        num_blocks=0,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(["mamba", "mamba2"] if multi_layer else ["mamba"], spec)
        ],
    )
    config = _range_config([{"endpoint": 64, "range": range_capable}, {"endpoint": 96}])
    connector = MultiConnector(config, KVConnectorRole.SCHEDULER, cache)
    request = create_request(num_tokens=160)
    assert connector.get_num_new_matched_tokens(request, 0) == (96, True)
    connector.update_state_after_alloc(request, KVCacheBlocks(([],)), 96)
    assert _range_loads(connector) == [[0], [96]]


@pytest.mark.cpu_test
@pytest.mark.parametrize("kind", ["swa", "mamba"])
def test_range_hybrid_block_alignment(kind):
    cache = _hybrid_kv_cache_config() if kind == "mamba" else _range_cache("swa")
    cache.kv_cache_groups[0] = make_kv_cache_group(
        ["full"],
        AttentionSpec(
            block_size=256, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
        ),
    )
    connector = MultiConnector(
        _range_config([{"endpoint": 384}, {"endpoint": 512, "groups": [0, 1]}]),
        KVConnectorRole.SCHEDULER,
        cache,
    )
    request = create_request(num_tokens=600)
    assert connector.get_num_new_matched_tokens(request, 0) == (512, True)
    connector.update_state_after_alloc(request, KVCacheBlocks(([], [])), 512)
    assert _range_loads(connector) == [
        [KVLoadRange(0, 256)],
        [KVLoadRange(256, 512, window_group_ids=(1,), window_end_token=512)],
    ]


@pytest.mark.parametrize("groups", [[0], [0, 1]])
@pytest.mark.cpu_test
def test_legacy_window_loader_cannot_race_terminal_source(groups):
    connector = MultiConnector(
        _range_config(
            [
                {"endpoint": 64, "range": False, "groups": groups},
                {"endpoint": 96, "groups": [0, 1]},
            ]
        ),
        KVConnectorRole.SCHEDULER,
        _range_cache("swa"),
    )
    request = create_request(num_tokens=160)
    assert connector.get_num_new_matched_tokens(request, 0) == (96, True)
    connector.update_state_after_alloc(request, KVCacheBlocks(([], [])), 96)
    assert _range_loads(connector) == [
        [0],
        [KVLoadRange(0, 96, window_group_ids=(1,), window_end_token=96)],
    ]


@pytest.mark.parametrize("policy", [None, "range_aware"])
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("kind", ["full", "swa", "bounded"])
@pytest.mark.parametrize(
    "endpoint,window_loaded", [(128, False), (127, False), (128, True), (127, True)]
)
@pytest.mark.cpu_test
def test_range_scheduler_replay(policy, is_async, kind, endpoint, window_loaded):
    """Complete async receives before checking the real scheduler's replay."""
    groups = [0, 1] if window_loaded or kind == "swa" else [0]
    config = _range_config(
        [
            {
                "endpoint": 64,
                "async": is_async,
                "groups": [0, 1] if kind == "swa" else [0],
            },
            {"endpoint": endpoint, "async": is_async, "groups": groups},
        ],
        policy,
    )
    scheduler = create_scheduler(
        config, num_blocks=1000, kv_cache_config=_range_cache(kind)
    )
    request = create_request(num_tokens=160)
    scheduler.add_request(request)
    output = scheduler.schedule()
    adopted = endpoint if policy else 64
    restores = bool(policy and window_loaded)
    if kind == "bounded" and not restores:
        adopted = adopted // 16 * 16
    if is_async:
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        scheduler.update_from_output(
            output,
            create_model_runner_output([], finished_recving={request.request_id}),
        )
        output = scheduler.schedule()
    expected = adopted - 32 if kind == "bounded" and not restores else adopted
    new = next(r for r in output.scheduled_new_reqs if r.req_id == request.request_id)
    assert new.num_computed_tokens == expected
    assert new.replay_start == (expected if kind == "bounded" and not restores else 0)
    assert output.num_scheduled_tokens[request.request_id] == 160 - expected
    assert scheduler.connector is not None
    assert scheduler.connector.get_external_cache_hit_sources(request, adopted) == {
        CacheHitSource.DISK: adopted
    }


@pytest.mark.parametrize("adopted", [32, 64, 80, 96])
@pytest.mark.cpu_test
def test_truncation_reselects_window_before_allocation(adopted):
    connector = MultiConnector(
        _range_config(
            [{"endpoint": 64, "groups": [0, 1]}, {"endpoint": 96, "groups": [0, 1]}]
        ),
        KVConnectorRole.SCHEDULER,
        _range_cache("swa"),
    )
    request = create_request(num_tokens=160)
    connector.get_num_new_matched_tokens(request, 0)
    assert connector.get_loaded_kv_cache_group_ids_for_prefix(request, adopted) == (
        0,
        1,
    )
    connector.update_state_after_alloc(request, KVCacheBlocks(([], [])), adopted)
    assert connector.get_loaded_kv_cache_group_ids(request) == (0, 1)
    loads = [loads[0] for loads in _range_loads(connector)]
    owner = 0 if adopted <= 64 else 1
    assert loads[owner].window_group_ids == (1,)
    assert loads[owner].window_end_token == adopted
    assert loads[1 - owner] == 0 or loads[1 - owner].window_group_ids == ()
    assert connector.get_external_cache_hit_sources(request, adopted) == {
        CacheHitSource.DISK: adopted
    }


@pytest.mark.parametrize("owner", [0, 2, None, "sync_only"])
@pytest.mark.parametrize("kind", ["swa", "bounded"])
@pytest.mark.cpu_test
def test_window_owner_is_independent_of_prefix_ranges(owner, kind):
    options: list[dict[str, Any]] = [{"endpoint": n} for n in (64, 96, 32)]
    if owner == "sync_only":
        options[2].update({"async": False, "windows": {"96": [1]}})
    elif owner is not None:
        options[owner]["windows"] = {"96": [1]}
        if owner == 0:
            options[1]["windows"] = {"96": [1]}
    connector = MultiConnector(
        _range_config(options), KVConnectorRole.SCHEDULER, _range_cache(kind)
    )
    request = create_request(num_tokens=160)
    assert connector.get_num_new_matched_tokens(request, 0) == (96, True)
    connector.update_state_after_alloc(request, KVCacheBlocks(([], [])), 96)
    loads = [loads[0] for loads in _range_loads(connector)]
    if owner is None or owner == "sync_only":
        assert loads == [0, 96, 0]
        assert connector.get_loaded_kv_cache_group_ids(request) == (0,)
    else:
        assert loads[0].start_token == 0 and loads[0].end_token == 64
        assert loads[1] == KVLoadRange(64, 96)
        assert loads[owner].window_group_ids == (1,)
        assert loads[owner].window_end_token == 96
        if owner == 2:
            assert loads[2].num_tokens == 0
        assert connector.get_loaded_kv_cache_group_ids(request) == (0, 1)
        metadata = connector.build_connector_meta(SchedulerOutput.make_empty())
        assert metadata.pending_async_loads == {
            request.request_id: (0, 1, 2) if owner == 2 else (0, 1)
        }
    assert connector.get_external_cache_hit_sources(request, 96) == {
        CacheHitSource.DISK: 96
    }


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.cpu_test
def test_scheduler_uses_window_only_source_without_replay(is_async):
    config = _range_config(
        [
            {"endpoint": 64, "async": is_async},
            {"endpoint": 128, "async": is_async},
            {"endpoint": 32, "async": is_async, "windows": {"128": [1]}},
        ]
    )
    scheduler = create_scheduler(
        config, num_blocks=1000, kv_cache_config=_range_cache("bounded")
    )
    request = create_request(num_tokens=160)
    scheduler.add_request(request)
    output = scheduler.schedule()
    if is_async:
        scheduler.update_from_output(
            output,
            create_model_runner_output([], finished_recving={request.request_id}),
        )
        output = scheduler.schedule()
    new = next(r for r in output.scheduled_new_reqs if r.req_id == request.request_id)
    assert new.num_computed_tokens == 128
    assert new.replay_start == 0
    assert output.num_scheduled_tokens[request.request_id] == 32
    assert isinstance(scheduler.connector, MultiConnector)
    assert _range_loads(scheduler.connector)[2][0] == KVLoadRange(
        128, 128, window_group_ids=(1,), window_end_token=128
    )


@pytest.mark.cpu_test
def test_window_missing_at_shortened_endpoint_falls_back_before_allocation():
    connector = MultiConnector(
        _range_config([{"endpoint": 64, "windows": {"96": [1]}}, {"endpoint": 96}]),
        KVConnectorRole.SCHEDULER,
        _range_cache("bounded"),
    )
    request = create_request(num_tokens=160)
    connector.get_num_new_matched_tokens(request, 0)
    assert connector.get_loaded_kv_cache_group_ids(request) == (0, 1)
    assert connector.get_loaded_kv_cache_group_ids_for_prefix(request, 80) == (0,)
    assert connector.get_loaded_kv_cache_group_ids_for_prefix(request, 96) == (0, 1)
    connector.update_state_after_alloc(request, KVCacheBlocks(([], [])), 80)
    assert _range_loads(connector) == [[0], [80]]


@pytest.mark.parametrize("adopted", [32, 64, 80])
@pytest.mark.cpu_test
def test_shortened_fallback_validates_mooncake_window(adopted):
    """Original-endpoint P/D capabilities cannot prove an earlier SWA window."""
    config = _range_config([{"endpoint": 64}])
    config.kv_transfer_config.kv_connector_extra_config["connectors"].append(
        {"kv_connector": "MooncakeConnector", "kv_role": "kv_consumer"}
    )
    connector = MultiConnector(
        config, KVConnectorRole.SCHEDULER, _range_cache("bounded")
    )
    request = create_request(num_tokens=97, do_remote_prefill=True)
    assert connector.get_num_new_matched_tokens(request, 0) == (96, True)
    assert connector.get_loaded_kv_cache_group_ids_for_prefix(request, 96) == (0, 1)
    pd = connector.sub_connectors[1]
    assert pd.get_loaded_kv_cache_group_ids(request) == (0, 1)
    assert pd.get_loadable_window_group_ids(request, adopted) == ()
    assert connector.get_loaded_kv_cache_group_ids_for_prefix(request, adopted) == (0,)


@pytest.mark.parametrize("token_budget", [16, 64, 256])
@pytest.mark.cpu_test
def test_mooncake_window_hit_is_not_shortened_by_compute_budget(token_budget):
    """A 96-token P/D window hit stays at 96 even with a smaller compute budget."""
    config = _range_config([{"endpoint": 64}])
    config.scheduler_config.max_num_batched_tokens = token_budget
    config.kv_transfer_config.kv_connector_extra_config["connectors"].append(
        {"kv_connector": "MooncakeConnector", "kv_role": "kv_consumer"}
    )
    scheduler = create_scheduler(config, kv_cache_config=_range_cache("bounded"))
    request = create_request(num_tokens=97, do_remote_prefill=True)
    assert request.kv_transfer_params is not None
    request.kv_transfer_params.update(
        remote_bootstrap_addr="localhost:12345", transfer_id="transfer"
    )
    scheduler.add_request(request)
    output = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert request.num_computed_tokens == 96
    assert request.request_id not in output.num_scheduled_tokens
    assert scheduler.connector is not None
    assert scheduler.connector.get_loaded_kv_cache_group_ids(request) == (0, 1)


@pytest.mark.parametrize("policy", [None, "range_aware"])
@pytest.mark.cpu_test
def test_failed_sync_loads_are_reported_from_any_child(policy):
    """A synchronous load that failed in any child ran the forward on
    incomplete KV, so it reaches the scheduler whatever the load policy."""
    worker = _range_connector([{}, {}], policy, role=KVConnectorRole.WORKER)
    worker.sub_connectors[1].completions = KVConnectorTransferResults(
        failed_sync_recving={"req"}
    )
    assert worker.get_transfer_results(set()).failed_sync_recving == {"req"}


@pytest.mark.parametrize("abort", [False, True])
@pytest.mark.parametrize("failed_source", [0, 1])
@pytest.mark.cpu_test
def test_range_failure_before_completion_is_sticky(abort, failed_source):
    """Failure-only polls must survive until all destination writers settle."""
    worker = _range_connector([{}, {}, {}], role=KVConnectorRole.WORKER)
    worker.bind_connector_metadata(
        MultiKVConnectorMetadata(
            metadata=tuple(KVConnectorMetadata() for _ in range(3)),
            pending_async_loads={"req": (0, 1)},
        )
    )
    children = worker.sub_connectors
    children[failed_source].completions = KVConnectorTransferResults(
        failed_recving={"req"}
    )
    children[2].completions = KVConnectorTransferResults(failed_recving={"req"})
    assert worker.get_transfer_results({"req"} if abort else set()) == (
        KVConnectorTransferResults()
    )
    children[failed_source].completions = KVConnectorTransferResults(
        finished_recving={"req"}
    )
    assert worker.get_transfer_results(set()) == KVConnectorTransferResults()
    children[failed_source].completions = KVConnectorTransferResults()
    children[1 - failed_source].completions = KVConnectorTransferResults(
        finished_recving={"req"}
    )
    assert worker.get_transfer_results(set()) == KVConnectorTransferResults(
        finished_recving={"req"}, failed_recving={"req"}
    )
    for child in children:
        child.completions = KVConnectorTransferResults()
    assert worker.get_transfer_results({"req"}) == KVConnectorTransferResults()


@pytest.mark.parametrize("load_policy", [None, "range_aware"])
@pytest.mark.parametrize("failure_policy", ["fail", "recompute"])
@pytest.mark.parametrize(
    "kind,failed_block", [("full", None), ("bounded", None), ("full", 0), ("full", 1)]
)
@pytest.mark.cpu_test
def test_failed_load_with_persistent_hit_makes_progress(
    load_policy, failure_policy, kind, failed_block
):
    """Lookup stays a hit after GET failure; recompute must not load it again."""
    config = _range_config([{"endpoint": 64}, {"endpoint": 96}], load_policy)
    config.kv_transfer_config.kv_load_failure_policy = failure_policy
    scheduler = create_scheduler(config, kv_cache_config=_range_cache(kind))
    request = create_request(request_id=99123, num_tokens=160)
    scheduler.add_request(request)
    output = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    if failed_block is not None:
        (block_ids,) = scheduler.kv_cache_manager.get_block_ids(request.request_id)
        scheduler.update_from_output(
            output,
            create_model_runner_output([], invalid_block_ids={block_ids[failed_block]}),
        )
        if failure_policy == "recompute":
            assert request.num_computed_tokens == failed_block * 16
            output = scheduler.schedule()
            assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            assert request.request_id not in output.num_scheduled_tokens
    scheduler.update_from_output(
        output,
        create_model_runner_output(
            [],
            finished_recving={request.request_id},
            failed_recving={request.request_id} if failed_block is None else None,
        ),
    )
    if failure_policy == "fail":
        assert request.status == RequestStatus.FINISHED_ERROR
        assert request.request_id not in scheduler.requests
        return
    output = scheduler.schedule()
    assert request.status == RequestStatus.RUNNING
    retained_tokens = 0 if failed_block is None else failed_block * 16
    assert output.num_scheduled_tokens[request.request_id] == 160 - retained_tokens
    assert request.has_failed_kv_load
    expected_lookups = [0] if retained_tokens else [0, 0]
    assert [c.lookups for c in scheduler.connector.sub_connectors] == [
        expected_lookups
    ] * 2
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    # Reuse the ID but not the prompt: local APC must not hide a stale failure flag.
    next_request = create_request(request_id=99123, num_tokens=160, common_prefix_len=1)
    scheduler.add_request(next_request)
    scheduler.schedule()
    assert next_request.status == RequestStatus.WAITING_FOR_REMOTE_KVS


@pytest.mark.timeout(180)
def test_queued_store_survives_peer_admission_and_cancellation(
    vllm_runner, monkeypatch
):
    """Admit Y immediately, then restore X from its queued CPU store."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    transfer = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "connectors": [
                {
                    "kv_connector": "OffloadingConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {"cpu_bytes_to_use": 64 << 20},
                },
                {
                    "kv_connector": "RangeTransport",
                    "kv_connector_module_path": __name__,
                    "kv_role": "kv_consumer",
                    "kv_connector_extra_config": {"lookup_responses": [0, 64, 0]},
                },
            ]
        },
    )
    with vllm_runner(
        "Qwen/Qwen3-0.6B",
        revision="c1899de289a04d12100db370d81485cdf75e47ca",
        block_size=16,
        max_model_len=80,
        max_num_seqs=1,
        num_gpu_blocks_override=6,
        kv_cache_memory_bytes=128 << 20,
        kv_transfer_config=transfer,
        enable_prefix_caching=True,
        async_scheduling=False,
        enforce_eager=True,
    ) as runner:
        llm = runner.llm
        engine = llm.llm_engine
        client = engine.engine_core
        assert isinstance(client, InprocClient)
        scheduler = client.engine_core.scheduler
        assert isinstance(scheduler, Scheduler)
        params = SamplingParams(temperature=0, max_tokens=1)
        x = TokensPrompt(prompt_token_ids=[3] * 65)
        y = TokensPrompt(prompt_token_ids=[7] * 65)
        (cold,) = llm.generate(x, params, use_tqdm=False)
        reader = engine.add_request("reader", y, params)
        engine.step()
        assert scheduler.requests[reader].status == RequestStatus.WAITING_FOR_REMOTE_KVS
        (targets,) = scheduler.kv_cache_manager.get_block_ids(reader)
        assert len(targets) == 4
        engine.abort_request(["reader"])

        # Cancellation retains a dispatched receive until its peer reports done.
        group = get_kv_transfer_group()
        assert isinstance(group, MultiConnector)
        peer = group.sub_connectors[1]
        assert isinstance(peer, RangeTransport)
        peer.completions = KVConnectorTransferResults(finished_recving={reader})
        engine.step()
        peer.completions = KVConnectorTransferResults()
        assert reader not in scheduler.requests
        assert llm.reset_prefix_cache()
        (restored,) = llm.generate(x, params, use_tqdm=False)
        assert restored.num_cached_tokens == 64
        assert restored.outputs[0].token_ids == cold.outputs[0].token_ids


@pytest.mark.parametrize("load_policy", ["first_hit", "range_aware"])
@pytest.mark.parametrize("failure_signal", ["request", "block"])
@pytest.mark.timeout(240)
def test_failed_load_model_recomputes(
    vllm_runner, tmp_path, monkeypatch, load_policy, failure_signal
):
    """Actual model outputs survive a persistent hit and split failure/completion."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    kwargs = dict(
        enforce_eager=True,
        max_model_len=512,
        max_num_seqs=1,
        enable_prefix_caching=False,
        async_scheduling=False,
    )
    with vllm_runner(MODEL_NAME, **kwargs) as reference:
        expected = reference.generate_greedy(PROMPTS[:1], max_tokens=8)
    logs = [tmp_path / f"lookup-{i}.log" for i in range(2)]
    extra = {
        "connectors": [
            {
                "kv_connector": "FailingLoadTransport",
                "kv_connector_module_path": __name__,
                "kv_role": "kv_consumer",
                "kv_connector_extra_config": {
                    "endpoint": endpoint,
                    "lookup_log": str(log),
                    "failure_signal": failure_signal,
                },
            }
            for endpoint, log in zip((64, 96), logs)
        ]
    }
    if load_policy == "range_aware":
        extra["load_policy"] = load_policy
    transfer = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_consumer",
        kv_load_failure_policy="recompute",
        kv_connector_extra_config=extra,
    )
    with vllm_runner(MODEL_NAME, kv_transfer_config=transfer, **kwargs) as recovering:
        actual = recovering.generate_greedy(PROMPTS[:1], max_tokens=8)
    assert actual == expected
    for log in logs:
        assert len(log.read_text().splitlines()) == 1


@pytest.mark.timeout(240)
def test_async_lookup_model_makes_progress(vllm_runner, tmp_path, monkeypatch):
    """Connector-cached misses reach the same model output as immediate misses."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    outputs = []
    for name, responses in (
        ("ready", ([0], [0])),
        ("staggered", ([0], [None, 0])),
    ):
        logs = [tmp_path / f"{name}-{i}.log" for i in range(2)]
        transfer = KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config={
                "load_policy": "range_aware",
                "connectors": [
                    {
                        "kv_connector": "RangeTransport",
                        "kv_connector_module_path": __name__,
                        "kv_role": "kv_consumer",
                        "kv_connector_extra_config": {
                            "lookup_responses": sequence,
                            "lookup_poll_log": str(log),
                        },
                    }
                    for sequence, log in zip(responses, logs)
                ],
            },
        )
        with vllm_runner(
            MODEL_NAME,
            enforce_eager=True,
            max_model_len=512,
            max_num_seqs=1,
            enable_prefix_caching=False,
            async_scheduling=False,
            kv_transfer_config=transfer,
        ) as model:
            outputs.append(model.generate_greedy(PROMPTS[:1], max_tokens=8))
        assert [len(log.read_text().splitlines()) for log in logs] == (
            [1, 1] if name == "ready" else [2, 2]
        )
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("first_source", [0, 1])
@pytest.mark.parametrize("failed_source", [None, 0, 1])
@pytest.mark.parametrize(
    "abort_timing", ["never", "before", "with_first", "after_first"]
)
@pytest.mark.cpu_test
def test_range_receive_barrier(first_source, failed_source, abort_timing):
    """Cancellation and a failed source cannot release another writer's blocks."""
    worker = _range_connector([{}, {}, {}], role=KVConnectorRole.WORKER)
    worker.bind_connector_metadata(
        MultiKVConnectorMetadata(
            metadata=tuple(KVConnectorMetadata() for _ in range(3)),
            pending_async_loads={"req": (0, 1)},
        )
    )
    children = worker.sub_connectors
    children[2].completions = KVConnectorTransferResults(
        finished_recving={"req"}, failed_recving={"req"}
    )
    if abort_timing == "before":
        assert worker.get_transfer_results({"req"}) == KVConnectorTransferResults()
    children[first_source].completions = KVConnectorTransferResults(
        finished_recving={"req"},
        failed_recving={"req"} if failed_source == first_source else set(),
    )
    finished = {"req"} if abort_timing == "with_first" else set()
    assert worker.get_transfer_results(finished) == KVConnectorTransferResults()
    if abort_timing == "after_first":
        assert worker.get_transfer_results({"req"}) == KVConnectorTransferResults()
    assert worker.get_transfer_results(set()) == KVConnectorTransferResults()
    last = 1 - first_source
    children[last].completions = KVConnectorTransferResults(
        finished_recving={"req"},
        failed_recving={"req"} if failed_source == last else set(),
    )
    assert worker.get_transfer_results(set()) == KVConnectorTransferResults(
        finished_recving={"req"},
        failed_recving={"req"} if failed_source is not None else set(),
    )
    for child in children:
        child.completions = KVConnectorTransferResults()
    assert worker.get_transfer_results({"req"}) == KVConnectorTransferResults()


@pytest.mark.cpu_test
def test_range_three_source_metadata_and_completion():
    options = [{"endpoint": n} for n in (64, 96, 128)]
    scheduler = _range_connector(options)
    request = create_request(num_tokens=160)
    scheduler.get_num_new_matched_tokens(request, 0)
    scheduler.update_state_after_alloc(request, KVCacheBlocks(([],)), 128)
    metadata = scheduler.build_connector_meta(SchedulerOutput.make_empty())
    assert metadata.pending_async_loads == {request.request_id: (0, 1, 2)}
    worker = _range_connector(options, role=KVConnectorRole.WORKER)
    worker.bind_connector_metadata(metadata)
    for index, child in enumerate(worker.sub_connectors):
        child.completions = KVConnectorTransferResults(
            finished_recving={request.request_id}
        )
        assert worker.get_finished(set()) == (
            None,
            {request.request_id} if index == 2 else None,
        )
    assert worker.get_finished(set()) == (None, None)


@pytest.mark.cpu_test
def test_default_first_hit_and_async_saves():
    worker = _range_connector([{"endpoint": 64}, {"endpoint": 96}], policy=None)
    request = create_request(num_tokens=160)
    assert worker.get_num_new_matched_tokens(request, 0) == (64, True)
    worker.update_state_after_alloc(request, KVCacheBlocks(([],)), 64)
    assert [c.loads for c in worker.sub_connectors] == [[64], [0]]
    worker.bind_connector_metadata(
        MultiKVConnectorMetadata(
            metadata=(KVConnectorMetadata(), KVConnectorMetadata()),
            extra_async_saves={"saved": 1},
        )
    )
    first, second = worker.sub_connectors
    first.completions = KVConnectorTransferResults(
        finished_sending={"saved"},
        finished_recving={"failed"},
        failed_recving={"failed"},
    )
    second.completions = KVConnectorTransferResults(
        finished_sending={"saved"},
        finished_recving={"loaded"},
    )
    assert worker.get_transfer_results(set()) == KVConnectorTransferResults(
        finished_sending={"saved"},
        finished_recving={"failed", "loaded"},
        failed_recving={"failed"},
    )


def test_multi_connector_deduplicates_finished_recving(mc: MultiConnector):
    # Step 1: Connector 0 completes loading for req-1
    mc._connectors[0].get_transfer_results.return_value = KVConnectorTransferResults(
        finished_recving={"req-1"}
    )
    mc._connectors[1].get_transfer_results.return_value = KVConnectorTransferResults()

    out1 = mc.get_transfer_results(finished_req_ids=set())
    assert out1.finished_recving == {"req-1"}

    # Step 2: Connector 1 (slower path) completes loading for req-1 later
    mc._connectors[0].get_transfer_results.return_value = KVConnectorTransferResults()
    mc._connectors[1].get_transfer_results.return_value = KVConnectorTransferResults(
        finished_recving={"req-1"}
    )

    out2 = mc.get_transfer_results(finished_req_ids=set())
    # Should deduplicate and not re-emit req-1
    assert out2.finished_recving == set()

    # Step 3: Request finishes and retires, cleanup happens
    mc._connectors[0].get_transfer_results.return_value = KVConnectorTransferResults()
    mc._connectors[1].get_transfer_results.return_value = KVConnectorTransferResults()
    mc.get_transfer_results(finished_req_ids={"req-1"})
    assert "req-1" not in mc._completed_recving


def test_multi_connector_ignores_failed_recving_after_successful_recving(
    mc: MultiConnector,
):
    # Connector 0 succeeds
    mc._connectors[0].get_transfer_results.return_value = KVConnectorTransferResults(
        finished_recving={"req-1"}
    )
    mc._connectors[1].get_transfer_results.return_value = KVConnectorTransferResults()
    out1 = mc.get_transfer_results(finished_req_ids=set())
    assert out1.finished_recving == {"req-1"}

    # Connector 1 fails later for the same request
    mc._connectors[0].get_transfer_results.return_value = KVConnectorTransferResults()
    mc._connectors[1].get_transfer_results.return_value = KVConnectorTransferResults(
        failed_recving={"req-1"}
    )
    out2 = mc.get_transfer_results(finished_req_ids=set())
    # The request already successfully loaded its KV,
    # so failed_recving should be suppressed.
    assert out2.failed_recving == set()


def test_multi_connector_waits_for_all_children_finished_sending(
    mc: MultiConnector,
):
    # Simulate request with 2 async saves initiated (extra_pending = 1)
    mc._extra_async_saves["req-1"] = 1

    # Step 1: Child connector 0 finishes sending, but connector 1 is still saving.
    mc._connectors[0].get_transfer_results.return_value = KVConnectorTransferResults(
        finished_sending={"req-1"}
    )
    mc._connectors[1].get_transfer_results.return_value = KVConnectorTransferResults()

    out1 = mc.get_transfer_results(finished_req_ids={"req-1"})
    # First child finished, but waiting for second child ->
    # finished_sending must be empty
    assert out1.finished_sending == set()
    assert "req-1" not in mc._extra_async_saves

    # Step 2: Child connector 1 finishes sending on the next step.
    mc._connectors[0].get_transfer_results.return_value = KVConnectorTransferResults()
    mc._connectors[1].get_transfer_results.return_value = KVConnectorTransferResults(
        finished_sending={"req-1"}
    )

    out2 = mc.get_transfer_results(finished_req_ids={"req-1"})
    # All children have finished -> request ID must now be emitted
    assert out2.finished_sending == {"req-1"}


@pytest.mark.parametrize("policy", [None, "range_aware"])
@pytest.mark.cpu_test
def test_multi_connector_allows_second_load_after_preemption(policy):
    options = [{"endpoint": 16, "async": True}, {"endpoint": 0, "async": True}]
    sched_mc = _range_connector(options, policy=policy, role=KVConnectorRole.SCHEDULER)
    worker_mc = _range_connector(options, policy=policy, role=KVConnectorRole.WORKER)

    req = create_request(num_tokens=48)
    blocks = KVCacheBlocks(([1, 2],))

    # Load 1 starts on scheduler (connector 0) and reaches worker metadata.
    num_ext1, is_async1 = sched_mc.get_num_new_matched_tokens(req, 0)
    assert is_async1
    assert num_ext1 == 16
    sched_mc.update_state_after_alloc(req, blocks, num_ext1)
    meta1 = sched_mc.build_connector_meta(MagicMock())
    assert isinstance(meta1, MultiKVConnectorMetadata)
    assert meta1.started_loads == {req.request_id}

    worker_mc.bind_connector_metadata(meta1)
    worker_mc._connectors[0].completions = KVConnectorTransferResults(
        finished_recving={req.request_id}
    )
    out1 = worker_mc.get_transfer_results(set())
    assert out1.finished_recving == {req.request_id}
    assert req.request_id in worker_mc._completed_recving
    worker_mc._connectors[0].completions = KVConnectorTransferResults()

    # Duplicate completion without a new load is still deduplicated.
    worker_mc._connectors[0].completions = KVConnectorTransferResults(
        finished_recving={req.request_id}
    )
    assert worker_mc.get_transfer_results(set()).finished_recving == set()
    worker_mc._connectors[0].completions = KVConnectorTransferResults()

    # Request is preempted and reloads from connector 1 without finished_req_ids.
    sched_c0, sched_c1 = sched_mc.sub_connectors
    assert isinstance(sched_c0, RangeTransport)
    assert isinstance(sched_c1, RangeTransport)
    sched_c0.options["endpoint"] = 0
    sched_c1.options["endpoint"] = 48

    blocks2 = KVCacheBlocks(([3, 4, 5],))

    num_ext2, is_async2 = sched_mc.get_num_new_matched_tokens(req, 0)
    assert is_async2
    assert num_ext2 == 48
    sched_mc.update_state_after_alloc(req, blocks2, num_ext2)
    meta2 = sched_mc.build_connector_meta(MagicMock())
    assert isinstance(meta2, MultiKVConnectorMetadata)
    assert meta2.started_loads == {req.request_id}

    worker_mc.bind_connector_metadata(meta2)
    assert req.request_id not in worker_mc._completed_recving

    worker_mc._connectors[1].completions = KVConnectorTransferResults(
        finished_recving={req.request_id}
    )
    out2 = worker_mc.get_transfer_results(set())
    assert out2.finished_recving == {req.request_id}


@pytest.mark.parametrize("policy", [None, "range_aware"])
@pytest.mark.cpu_test
def test_scheduler_preemption_between_loads_allows_second_load(policy):
    options = [{"endpoint": 16, "async": True}, {"endpoint": 0, "async": True}]
    config = _range_config(options, policy=policy)
    kv_cache_config = KVCacheConfig(
        num_blocks=7,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
                ),
            )
        ],
    )
    scheduler = create_scheduler(config, num_blocks=7, kv_cache_config=kv_cache_config)
    worker = MultiConnector(config, KVConnectorRole.WORKER, kv_cache_config)
    initial_free_blocks = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()

    req1 = create_request(num_tokens=48, max_tokens=10)
    req2 = create_request(num_tokens=48, max_tokens=10)
    scheduler.add_request(req1)
    scheduler.add_request(req2)

    # Step 1: Both requests start async KV load 1 from connector 0.
    output1 = scheduler.schedule()
    assert req1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert req2.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert output1.kv_connector_metadata is not None

    worker.bind_connector_metadata(output1.kv_connector_metadata)
    assert isinstance(worker._connectors[0], RangeTransport)
    worker._connectors[0].completions = KVConnectorTransferResults(
        finished_recving={req1.request_id, req2.request_id}
    )
    xfer1 = worker.get_transfer_results(output1.finished_req_ids)
    assert xfer1.finished_recving == {req1.request_id, req2.request_id}
    worker._connectors[0].completions = KVConnectorTransferResults()

    scheduler.update_from_output(
        output1, create_model_runner_output([], finished_recving=xfer1.finished_recving)
    )
    assert req1.request_id in scheduler.finished_recving_kv_req_ids
    assert req2.request_id in scheduler.finished_recving_kv_req_ids

    # Step 2: Both requests prefill and consume 3 blocks each (6 of 7 usable blocks).
    output2 = scheduler.schedule()
    assert req1.status == RequestStatus.RUNNING
    assert req2.status == RequestStatus.RUNNING
    scheduler.update_from_output(output2, create_model_runner_output([req1, req2]))

    # Step 3: Decode grows both requests across block boundary; req2 is preempted.
    output3 = scheduler.schedule()
    assert req2.status == RequestStatus.PREEMPTED
    assert req2.request_id not in output3.finished_req_ids
    scheduler.update_from_output(
        output3, create_model_runner_output([req1], use_eos=True)
    )
    assert req1.is_finished()

    # Switch hit to connector 1 before req2 resumes.
    assert isinstance(scheduler.connector, MultiConnector)
    sched_c0, sched_c1 = scheduler.connector.sub_connectors
    assert isinstance(sched_c0, RangeTransport)
    assert isinstance(sched_c1, RangeTransport)
    sched_c0.options["endpoint"] = 0
    sched_c1.options["endpoint"] = 48

    # Step 4: req2 reloads from connector 1; worker must accept second finished_recving.
    output4 = scheduler.schedule()
    assert req2.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert output4.kv_connector_metadata is not None

    worker.bind_connector_metadata(output4.kv_connector_metadata)
    assert isinstance(worker._connectors[1], RangeTransport)
    worker._connectors[1].completions = KVConnectorTransferResults(
        finished_recving={req2.request_id}
    )
    xfer4 = worker.get_transfer_results(output4.finished_req_ids)
    assert req2.request_id in xfer4.finished_recving
    worker._connectors[1].completions = KVConnectorTransferResults()

    scheduler.update_from_output(
        output4, create_model_runner_output([], finished_recving=xfer4.finished_recving)
    )
    assert req2.request_id in scheduler.finished_recving_kv_req_ids

    # Step 5: req2 finishes cleanly and frees all KV blocks.
    output5 = scheduler.schedule()
    assert req2.status == RequestStatus.RUNNING
    scheduler.update_from_output(
        output5, create_model_runner_output([req2], use_eos=True)
    )
    assert req2.is_finished()

    output6 = scheduler.schedule()
    worker.bind_connector_metadata(output6.kv_connector_metadata)
    worker.get_transfer_results(output6.finished_req_ids)
    assert (
        scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
        == initial_free_blocks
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
    assert storage1_scheduler_events[:5] == [
        "on_new_request",
        "get_num_new_matched_tokens 0",
        f"get_loaded_kv_cache_group_ids_for_prefix {expected_num_matched_tokens}",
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
    assert storage2_scheduler_events[:5] == [
        "on_new_request",
        "get_num_new_matched_tokens 0",
        f"get_loaded_kv_cache_group_ids_for_prefix {expected_num_matched_tokens}",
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


def test_multi_connector_overrides_all_base_methods(mc):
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
        # MultiConnector coordinates range loaders, but is not itself one.
        "get_loadable_window_group_ids",
    }

    assert not mc.supports_load_range
    assert mc.get_loadable_window_group_ids(create_request(num_tokens=160), 96) == ()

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


@pytest.mark.parametrize("parent_role", [None, "kv_producer"])
def test_simple_cpu_loads_wait_for_inflight_steps(monkeypatch, parent_role):
    """SimpleCPU loads CPU hits even as `kv_producer`, so with overlapping batches
    a page must not be reused while an earlier step can still write it."""
    # Async scheduling is off on CPU, so force overlapping batches.
    monkeypatch.setattr(VllmConfig, "max_concurrent_batches", 2)
    connector = "SimpleCPUOffloadConnector"
    kv_role = "kv_producer"
    extra_config: dict[str, Any] = {"num_cpu_blocks": 8}
    if parent_role is not None:
        child = {
            "kv_connector": connector,
            "kv_role": kv_role,
            "kv_connector_extra_config": extra_config,
        }
        connector = "MultiConnector"
        extra_config = {"connectors": [child]}
    config = create_vllm_config(
        kv_connector=connector,
        kv_role=kv_role,
        kv_connector_extra_config=extra_config,
    )
    scheduler = create_scheduler(config)
    assert scheduler.defer_block_free
    assert not scheduler.requires_kv_delivery

    kv_cache_config = scheduler.kv_cache_config
    worker = KVConnectorFactory.create_connector(
        config, KVConnectorRole.WORKER, kv_cache_config
    )
    monkeypatch.setattr(gpu_kv_connector, "get_kv_transfer_group", lambda: worker)
    active = gpu_kv_connector.ActiveKVConnector(
        config, kv_cache_config, kv_cache_views(kv_cache_config, {}), MagicMock()
    )
    assert active.requires_step_completion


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
