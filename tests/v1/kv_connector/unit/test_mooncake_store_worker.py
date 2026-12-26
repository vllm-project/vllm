# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
import ctypes
import itertools
import json
import logging
import math
import queue
import sys
import tempfile
import threading
import time
import types
from collections import Counter
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from transformers import OPTConfig

from tests.v1.attention.utils import dense_kv_cache_views
from tests.v1.core.utils import create_requests, create_scheduler, mock_kv
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    circular_buffer_layer,
    make_kv_cache_group,
    make_kv_cache_group_from_specs,
    mamba_layer,
    sliding_window_layer,
)
from tests.v1.kv_connector.unit.test_mooncake_store_connector import _make_block_stored
from tests.v1.kv_connector.unit.test_mooncake_store_layout import _rank_local_layout
from tests.v1.kv_connector.unit.utils import (
    as_pipeline_stage,
    as_single_stage,
    create_model_runner_output,
    create_vllm_config,
    gdn_spec,
)
from vllm.config import DeviceConfig, KVTransferConfig, ParallelConfig, VllmConfig
from vllm.distributed import mooncake_store
from vllm.distributed.kv_events import KVEventAggregator
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
    transfer_engine_registry,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    connector as store_connector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    gpu_segment,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    rdma_utils,
    worker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    worker as mooncake_store_worker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (  # noqa: E501
    BlobBlockHashes,
    BoundaryPut,
    ChunkedTokenDatabase,
    LoadSpec,
    MooncakeLookupResult,
    ReqMeta,
    RequestTracker,
    TailKeyBoundary,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (  # noqa: E501
    HeadMajorStoreLayout,
    KeyMetadata,
    MambaStoreLayout,
    PoolKey,
    RankLocalStoreLayout,
    TokenMajorStoreLayout,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.load_done import (  # noqa: E501
    LoadDoneListener,
    LoadDoneNotifier,
    reports_loads_early,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.load_start import (  # noqa: E501
    EarlyLoadStarter,
    LoadStartPublisher,
    sends_loads_at_schedule,
    starts_loads_early,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.metrics import (
    MooncakeStoreConnectorStats,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.scheduler import (  # noqa: E501
    _partial_tail_non_mamba_puts,
)
from vllm.model_executor.layers.mamba.mamba_utils import get_conv_state_layout
from vllm.platforms import current_platform
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    maybe_convert_block_hash,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.request import Request, RequestStatus


def _hashes(*raw: bytes) -> list[BlockHash]:
    return [BlockHash(value) for value in raw]


def _lookup(owner, num_tokens: int, block_hashes) -> MooncakeLookupResult:
    result = owner.lookup(num_tokens, block_hashes)
    assert result is not None
    return result


@pytest.fixture(autouse=True)
def _reset_conv_state_layout_cache():
    get_conv_state_layout.cache_clear()
    yield
    get_conv_state_layout.cache_clear()


@pytest.fixture(autouse=True)
def _reset_shared_transfer_engine():
    yield
    transfer_engine_registry._SHARED = None


_TP_SHARED_NAMESPACE = "@store_tp:4@store_format:attention_head_major@store_schema:test"
_STORE_LAYOUT_CASES = [
    (KVCacheLayout.LBHNC, HeadMajorStoreLayout, "attention_head_major"),
    (KVCacheLayout.LBNHC, TokenMajorStoreLayout, "attention_token_major"),
    (KVCacheLayout.BLHNC, HeadMajorStoreLayout, "attention_head_major"),
    (KVCacheLayout.BLNHC, TokenMajorStoreLayout, "attention_token_major"),
    (KVCacheLayout.LHBNC, HeadMajorStoreLayout, "attention_head_major"),
    (KVCacheLayout.BHLNC, HeadMajorStoreLayout, "attention_head_major"),
]


def _tp_shared_prefix(tp_rank: int) -> str:
    return (
        f"test-model{_TP_SHARED_NAMESPACE}@tp_rank:{tp_rank}"
        "@pcp0@dcp0@layers:0-2@group:0"
    )


class _RecordingBlockHashes:
    def __init__(self, values: list[bytes]):
        self.values = values
        self.accessed: list[int] = []

    def __len__(self):
        return len(self.values)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(len(self)))]
        if idx < 0:
            idx += len(self.values)
        if not 0 <= idx < len(self.values):
            raise IndexError(idx)
        self.accessed.append(idx)
        return self.values[idx]


def _default_send_coord() -> mooncake_store_worker.MooncakeStoreCoordinator:
    from vllm.v1.kv_cache_interface import AttentionSpec

    spec = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    return mooncake_store_worker.MooncakeStoreCoordinator(
        [make_kv_cache_group(["layer0"], spec)],
        scheduler_block_size=16,
        hash_block_size=16,
    )


def _make_tp_shared_db(
    tp_rank: int = 0,
    chunk_size: int = 16,
    hash_block_size: int = 16,
) -> tuple[ChunkedTokenDatabase, torch.Tensor]:
    num_blocks = 2
    local_heads = 4
    block_size = 16
    content_size = 4
    strides = (
        local_heads * block_size * content_size,
        block_size * content_size,
        content_size,
        1,
    )
    tensor = torch.empty_strided(
        (num_blocks, local_heads, block_size, content_size),
        strides,
        dtype=torch.float16,
    )
    metadata = KeyMetadata(
        "test-model",
        tp_rank,
        0,
        0,
        (0, 2),
        store_namespace=_TP_SHARED_NAMESPACE,
    )
    layout = HeadMajorStoreLayout(
        metadata,
        block_size,
        hash_block_size,
        local_tp_size=2,
        store_tp_size=4,
        tp_rank=tp_rank,
        store_chunk_size=chunk_size,
        layer_specs=(
            AttentionSpec(
                block_size=block_size,
                num_kv_heads=local_heads,
                head_size=content_size // 2,
                dtype=torch.float16,
            ),
        ),
    )
    db = ChunkedTokenDatabase(metadata, chunk_size, store_layout=layout)
    layout.register_kv_caches([tensor], num_blocks)
    return db, tensor


# CPU buffers holding the blocks of rank-local test databases. They live as
# long as the module, so the block addresses the tests expect stay valid.
_BLOCK_BUFFERS = tuple(torch.zeros(1 << 16, dtype=torch.uint8) for _ in range(3))
_ADDR0, _ADDR1, _ADDR2 = (buffer.data_ptr() for buffer in _BLOCK_BUFFERS)


def _rank_local_db(
    metadata: KeyMetadata,
    chunk_size: int,
    hash_block_size: int | None = None,
    *,
    block_len: int = 256,
    buffers: tuple[int, ...] = (0,),
) -> ChunkedTokenDatabase:
    """A rank-local database whose layer `i` stores `block_len`-byte rows of
    `_BLOCK_BUFFERS[buffers[i]]` as its blocks."""
    caches = [_BLOCK_BUFFERS[buffer].view(-1, block_len) for buffer in buffers]
    layout = _rank_local_layout(
        caches,
        caches[0].shape[0],
        metadata=metadata,
        block_size=chunk_size,
        hash_block_size=hash_block_size,
    )
    return ChunkedTokenDatabase(metadata, chunk_size, store_layout=layout)


class _TestRequestQueue(queue.Queue[object]):
    def __init__(self, track_tasks: bool = False) -> None:
        super().__init__()
        self.track_tasks = track_tasks
        self.task_done_mock = MagicMock()

    def task_done(self) -> None:
        self.task_done_mock()
        if self.track_tasks:
            super().task_done()


def _make_store_sending_thread(
    store: MagicMock,
    *,
    coord: mooncake_store_worker.MooncakeStoreCoordinator | None = None,
    token_databases: list[ChunkedTokenDatabase] | None = None,
    block_size: int = 16,
    tp_rank: int = 0,
    put_step: int = 1,
    replicate_config: object | None = None,
    enable_group_semantics: bool = False,
    supports_group_ids: bool = False,
    kv_role: str = "kv_producer",
    enable_kv_event: bool = False,
    record_operation: Callable[..., None] | None = None,
) -> mooncake_store_worker.KVCacheStoreSendingThread:
    if coord is None:
        coord = _default_send_coord()
    if token_databases is None:
        db = _rank_local_db(KeyMetadata("test-model", 0, 0, 0, (0, 2)), chunk_size=16)
        token_databases = [db]
    thread = mooncake_store_worker.KVCacheStoreSendingThread(
        store_service=mooncake_store_worker.MooncakeStoreService(store),
        token_databases=token_databases,
        block_size=block_size,
        coord=coord,
        tp_rank=tp_rank,
        group_put_steps=[put_step] * len(token_databases),
        kv_role=kv_role,
        ready_event=threading.Event(),
        enable_kv_event=enable_kv_event,
        replicate_config=replicate_config,
        enable_group_semantics=enable_group_semantics,
        supports_group_ids=supports_group_ids,
        record_operation=record_operation,
    )
    thread.request_queue = _TestRequestQueue(track_tasks=True)
    return thread


def _make_store_recving_thread(
    store: MagicMock,
    *,
    tp_rank: int = 0,
    disk_offload_buffer_budget_bytes: int | None = None,
    is_hma_required: bool = False,
    load_done: LoadDoneNotifier | None = None,
    time_fence_waits: bool = False,
) -> mooncake_store_worker.KVCacheStoreRecvingThread:
    from vllm.v1.kv_cache_interface import AttentionSpec

    token_database = _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2)), chunk_size=16
    )
    spec = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    coord = mooncake_store_worker.MooncakeStoreCoordinator(
        [make_kv_cache_group(["layer0"], spec)],
        scheduler_block_size=16,
        hash_block_size=16,
    )
    thread = mooncake_store_worker.KVCacheStoreRecvingThread(
        store_service=mooncake_store_worker.MooncakeStoreService(store),
        token_databases=[token_database],
        block_size=16,
        tp_rank=tp_rank,
        ready_event=threading.Event(),
        coord=coord,
        disk_offload_buffer_budget_bytes=disk_offload_buffer_budget_bytes,
        is_hma_required=is_hma_required,
        load_done=load_done,
        time_fence_waits=time_fence_waits,
    )
    thread.request_queue = _TestRequestQueue()
    return thread


@contextlib.contextmanager
def _load_done_configs(
    monkeypatch: pytest.MonkeyPatch, num_ranks: int
) -> Iterator[list[VllmConfig]]:
    """Configs of the ranks of one engine, sharing an early load-report
    channel."""
    # Keep Unix socket paths below the platform limit.
    with tempfile.TemporaryDirectory(prefix="mc-", dir="/tmp") as rpc_dir:
        monkeypatch.setenv("VLLM_RPC_BASE_PATH", rpc_dir)
        yield [
            VllmConfig(
                device_config=DeviceConfig("cpu"),
                parallel_config=ParallelConfig(rank=rank),
                kv_transfer_config=KVTransferConfig(
                    kv_connector="MooncakeStoreConnector", kv_role="kv_both"
                ),
            )
            for rank in range(num_ranks)
        ]


def _poll_load_done(listener: LoadDoneListener, req_id: str) -> set[str]:
    """Loads finished by early reports until `req_id` is, or a timeout."""
    done: set[str] = set()
    deadline = time.monotonic() + 5.0
    while req_id not in done and time.monotonic() < deadline:
        done |= listener.poll()
    return done


def test_load_done_ignores_reports_of_an_earlier_load(monkeypatch):
    """A request id is reused when a preempted request loads again; a late
    report of its earlier load must not finish the new one."""
    with _load_done_configs(monkeypatch, num_ranks=2) as configs:
        listener = LoadDoneListener(configs[0], num_workers=2)
        rank0, rank1 = (LoadDoneNotifier(config) for config in configs)
        earlier = listener.expect("req-a")
        current = listener.expect("req-a")
        marker = listener.expect("req-b")

        rank0.notify("req-a", current)
        rank1.notify("req-a", earlier)
        # Each rank's reports arrive in order, so both req-a reports are in
        # once req-b finishes.
        rank0.notify("req-b", marker)
        rank1.notify("req-b", marker)
        assert _poll_load_done(listener, "req-b") == {"req-b"}

        rank1.notify("req-a", current)
        assert _poll_load_done(listener, "req-a") == {"req-a"}


def _make_load_req(
    req_id: str,
    block_hashes: list[bytes],
    *,
    token_len: int,
    vllm_cached_tokens: int = 0,
    tail_key_boundaries: tuple[TailKeyBoundary, ...] = (),
) -> ReqMeta:
    return ReqMeta(
        req_id=req_id,
        token_len_chunk=token_len,
        block_ids=(list(range(len(block_hashes))),),
        block_hashes=block_hashes,
        load_spec=LoadSpec(
            vllm_cached_tokens=vllm_cached_tokens,
            kvpool_cached_tokens=token_len,
            can_load=True,
            token_len=token_len,
            tail_key_boundaries=tail_key_boundaries,
        ),
    )


_TEST_SAVE_SEQ = itertools.count(1)


def _run_store_req(thread, req_meta: ReqMeta) -> None:
    """Register, enqueue and run a store job the way the worker does."""
    if req_meta.store_job_id is None:
        req_meta.store_job_id = next(_TEST_SAVE_SEQ)
    thread.add_request(req_meta)
    thread._handle_request(thread.request_queue.get())


def _make_store_req(req_id: str, block_hashes: list[bytes]) -> ReqMeta:
    # 1-based: block 0 is the reserved null block and the save skips it.
    return ReqMeta(
        req_id=req_id,
        token_len_chunk=32,
        block_ids=([1, 2],),
        block_hashes=block_hashes,
        can_save=True,
    )


def _make_multi_group_store_req(req_id: str, block_hashes: list[bytes]) -> ReqMeta:
    return ReqMeta(
        req_id=req_id,
        token_len_chunk=32,
        block_ids=([1, 2], [3, 4]),
        block_hashes=block_hashes,
        can_save=True,
    )


def test_request_tracker_keeps_event_tokens_from_hybrid_checkpoint():
    tracker = RequestTracker(
        req_id="r0",
        token_len=12,
        allocated_block_ids=([1, 2],),
        num_saved_tokens=8,
        token_ids=list(range(16)),
    )

    first = ReqMeta.from_request_tracker(
        tracker,
        block_size=8,
        hash_block_size=8,
        block_hashes=_hashes(b"h0", b"h1"),
    )
    assert first is None
    assert tracker.num_saved_tokens == 8

    tracker.token_len = 16
    second = ReqMeta.from_request_tracker(
        tracker,
        block_size=8,
        hash_block_size=8,
        block_hashes=_hashes(b"h0", b"h1"),
    )
    assert second is not None
    assert second.token_ids_start == 8
    assert second.token_ids == list(range(8, 16))


_DISK_OFFLOAD_SINGLE_KEY_BYTES = worker._estimate_disk_offload_staging_bytes([256])
_DISK_OFFLOAD_USABLE_BUDGET_RATIO = 0.9
_DISK_OFFLOAD_BUDGET_FOR_THREE_KEYS = 4 * _DISK_OFFLOAD_SINGLE_KEY_BYTES
_DISK_OFFLOAD_BUDGET_FOR_SPLIT = math.ceil(
    2 * _DISK_OFFLOAD_SINGLE_KEY_BYTES / _DISK_OFFLOAD_USABLE_BUDGET_RATIO
)  # Allows two 256-byte chunks but not the third.
_DISK_OFFLOAD_BUDGET_TOO_SMALL = (
    _DISK_OFFLOAD_SINGLE_KEY_BYTES - 1
)  # Smaller than a single 256-byte chunk.


class _FakeKVTransferConfig:
    def __init__(
        self,
        *,
        kv_role: str = "kv_both",
        extra_config: dict[str, object] | None = None,
    ) -> None:
        self.kv_role = kv_role
        self.kv_connector_extra_config = extra_config or {}

    def get_from_extra_config(self, key: str, default: object) -> object:
        return self.kv_connector_extra_config.get(key, default)


class _FakeModelConfig:
    model = "test-model"
    use_mla = False
    enable_sleep_mode = False
    enable_cumem_allocator = False

    def get_num_layers(self, parallel_config) -> int:
        return 1

    def get_total_num_hidden_layers(self) -> int:
        return 2

    def get_total_num_kv_heads(self) -> int:
        return 1


def _make_vllm_config(
    *,
    extra_config: dict[str, object] | None = None,
    rank: int = 0,
    decode_context_parallel_size: int = 1,
    kv_role: str = "kv_both",
    pipeline_parallel_size: int = 1,
    tensor_parallel_size: int = 1,
    kv_cache_layout: KVCacheLayout = KVCacheLayout.LBHNC,
    disable_hybrid_kv_cache_manager: bool = True,
    prefix_match_unit: int | None = None,
) -> SimpleNamespace:
    cache_config = SimpleNamespace(
        block_size=16,
        num_gpu_blocks=10,
        enable_prefix_caching=True,
        prefix_match_unit=prefix_match_unit,
    )
    cache_config.get_resolved_kv_cache_layout = lambda: kv_cache_layout
    return SimpleNamespace(
        model_config=_FakeModelConfig(),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pipeline_parallel_size,
            tensor_parallel_size=tensor_parallel_size,
            rank=rank,
            data_parallel_index=0,
            decode_context_parallel_size=decode_context_parallel_size,
            prefill_context_parallel_size=1,
            cp_kv_cache_interleave_size=1,
        ),
        kv_transfer_config=_FakeKVTransferConfig(
            kv_role=kv_role, extra_config=extra_config
        ),
        cache_config=cache_config,
        scheduler_config=SimpleNamespace(
            disable_hybrid_kv_cache_manager=disable_hybrid_kv_cache_manager
        ),
        kv_events_config=SimpleNamespace(enable_kv_cache_events=False),
        speculative_config=None,
        num_hash_lookahead_tokens=0,
    )


def _make_kv_cache_config(
    *,
    block_size: int = 16,
    num_kv_heads: int = 8,
    prefix_cache_retention_interval: int | None = 0,
) -> object:
    """Minimal single-group KVCacheConfig for topology tests."""
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheConfig,
    )

    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=64,
        dtype=None,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=10,
        kv_cache_tensors=[],
        kv_cache_groups=[make_kv_cache_group(["layer0"], spec)],
        prefix_cache_retention_interval=prefix_cache_retention_interval,
    )
    return as_single_stage(kv_cache_config)


def _make_pp2_kv_cache_config(pp_rank: int) -> KVCacheConfig:
    """Config of PP stage `pp_rank` of a two-layer model with one layer per
    stage."""
    spec = AttentionSpec(block_size=16, num_kv_heads=4, head_size=64, dtype=None)
    group = make_kv_cache_group(["layer0", "layer1"], spec)
    stage_layers = [{"layer0"}, {"layer1"}]
    kv_cache_config = KVCacheConfig(
        num_blocks=10,
        kv_cache_tensors=[],
        kv_cache_groups=[group.for_layers(stage_layers[pp_rank])],
        prefix_cache_retention_interval=0,
    )
    return as_pipeline_stage(kv_cache_config, [group], stage_layers)


def _make_hybrid_gdn_kv_cache_config(
    tp_size: int, conv_layout: str = "DS"
) -> KVCacheConfig:
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

    full = AttentionSpec(
        block_size=1600 // tp_size,
        num_kv_heads=1,
        head_size=64,
        dtype=None,
    )
    local_factor = 4 // tp_size
    conv_shape = (6 * local_factor, 3)
    if conv_layout == "SD":
        conv_shape = conv_shape[::-1]
    gdn = mamba_layer(
        spec_cls=gdn_spec,
        block_size=16,
        shapes=(conv_shape, (local_factor, 2, 2)),
        conv_dim=int(conv_layout == "SD"),
        dtypes=(torch.uint8, torch.uint8),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        enable_prefix_caching=True,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=10,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(["full"], full),
            make_kv_cache_group(["gdn"], gdn),
        ],
    )
    return as_single_stage(kv_cache_config)


def _make_qsa_hybrid_kv_cache_config():
    kv_cache_config = KVCacheConfig(
        num_blocks=10,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=800,
                    num_kv_heads=8,
                    head_size=64,
                    dtype=None,
                ),
            ),
            make_kv_cache_group(
                ["qsa"],
                circular_buffer_layer(
                    block_size=8,
                    num_kv_heads=1,
                    head_size=64,
                    head_size_v=0,
                    dtype=torch.float16,
                ),
            ),
            make_kv_cache_group(
                ["mamba"],
                mamba_layer(
                    block_size=800,
                    shapes=((1, 1),),
                    dtypes=(torch.float32,),
                    enable_prefix_caching=True,
                ),
            ),
        ],
    )
    return as_single_stage(kv_cache_config)


def _write_mooncake_config(tmp_path, config: dict[str, object]) -> str:
    config_path = tmp_path / "mooncake_config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return str(config_path)


def _install_fake_mooncake(monkeypatch, store_instance: MagicMock):
    class FakeReplicateConfig:
        def __init__(self) -> None:
            self.preferred_segment = ""

    fake_store_module = types.ModuleType("mooncake.store")
    fake_store_module.MooncakeDistributedStore = lambda: store_instance  # type: ignore[attr-defined]
    fake_store_module.ReplicateConfig = FakeReplicateConfig  # type: ignore[attr-defined]
    fake_store_module.ObjectDataType = SimpleNamespace(TENSOR=1)  # type: ignore[attr-defined]
    fake_mooncake_module = types.ModuleType("mooncake")
    fake_mooncake_module.store = fake_store_module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mooncake", fake_mooncake_module)
    monkeypatch.setitem(sys.modules, "mooncake.store", fake_store_module)
    return FakeReplicateConfig


def _patch_worker_runtime(
    monkeypatch,
    *,
    local_ip: str = "10.0.0.7",
    tp_rank: int = 0,
    tp_size: int = 1,
    pcp_size: int = 1,
    dcp_size: int = 1,
) -> None:
    pcp_group = SimpleNamespace(world_size=pcp_size, rank_in_group=0)
    # DCP groups are contiguous splits of the TP group (see
    # parallel_state.py), so dcp_rank == tp_rank % dcp_size.
    dcp_group = SimpleNamespace(world_size=dcp_size, rank_in_group=tp_rank % dcp_size)
    monkeypatch.setattr(worker, "get_tensor_model_parallel_rank", lambda: tp_rank)
    monkeypatch.setattr(worker, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(worker, "get_pcp_group", lambda: pcp_group)
    monkeypatch.setattr(worker, "get_dcp_group", lambda: dcp_group)
    monkeypatch.setattr(worker, "get_ip", lambda: local_ip)
    monkeypatch.setattr(worker, "LookupKeyServer", MagicMock())


def test_create_mem_pool_returns_none_when_unconfigured():
    assert worker.MooncakeStoreWorker._create_mem_pool({}, _FakeModelConfig()) is None


def test_create_mem_pool_rejects_unknown_pool():
    with pytest.raises(
        ValueError,
        match="Unsupported custom_mem_pool='UNKNOWN'",
    ):
        worker.MooncakeStoreWorker._create_mem_pool(
            {"custom_mem_pool": "unknown"}, _FakeModelConfig()
        )


@pytest.mark.parametrize(
    "conflicting_option", ["enable_sleep_mode", "enable_cumem_allocator"]
)
def test_create_mem_pool_rejects_cumem_conflicts(conflicting_option):
    model_config = _FakeModelConfig()
    setattr(model_config, conflicting_option, True)

    with pytest.raises(ValueError, match="custom_mem_pool is incompatible"):
        worker.MooncakeStoreWorker._create_mem_pool(
            {"custom_mem_pool": "NVLINK"}, model_config
        )


@pytest.mark.parametrize(
    ("pool_type", "allocator_name"),
    [("nvlink", "NVLinkAllocator"), ("barex", "BarexAllocator")],
)
def test_create_mem_pool_uses_mooncake_allocator(
    monkeypatch, pool_type, allocator_name
):
    allocator_cls = MagicMock()
    allocator = allocator_cls.get_allocator.return_value
    allocator_module = types.ModuleType("mooncake.allocator")
    setattr(allocator_module, allocator_name, allocator_cls)
    mooncake_module = types.ModuleType("mooncake")
    mooncake_module.allocator = allocator_module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mooncake", mooncake_module)
    monkeypatch.setitem(sys.modules, "mooncake.allocator", allocator_module)

    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 2)
    mem_pool = MagicMock()
    mem_pool_ctor = MagicMock(return_value=mem_pool)
    monkeypatch.setattr(torch.cuda, "MemPool", mem_pool_ctor)

    result = worker.MooncakeStoreWorker._create_mem_pool(
        {"custom_mem_pool": pool_type}, _FakeModelConfig()
    )

    assert result is mem_pool
    allocator_cls.get_allocator.assert_called_once_with(torch.device("cuda", 2))
    allocator.allocator.assert_called_once_with()
    mem_pool_ctor.assert_called_once_with(allocator.allocator.return_value)


def test_pool_key_to_string_without_prefix_is_unchanged():
    """Default (empty) cache_prefix keeps keys byte-identical to the
    historical unprefixed format so existing deployments keep their hits."""
    key = PoolKey(KeyMetadata("test-model", 0, 0, 0, (0, 2)), "deadbeef")
    assert (
        key.to_string() == "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@deadbeef"
    )


def test_pool_key_store_tp_namespace():
    key = PoolKey(
        KeyMetadata(
            "test-model",
            2,
            0,
            0,
            (0, 2),
            store_namespace=_TP_SHARED_NAMESPACE,
        ),
        "deadbeef",
    )

    assert key.to_string() == f"{_tp_shared_prefix(2)}@deadbeef"


def test_tp_shared_sending_writes_each_store_shard():
    store = MagicMock()
    store.batch_is_exist.return_value = [0, 0, 0, 0]
    store.batch_put_from_multi_buffers.return_value = [1, 1, 1, 1]
    db, _ = _make_tp_shared_db()
    thread = _make_store_sending_thread(
        store,
        token_databases=[db],
        replicate_config=SimpleNamespace(),
    )
    req = _make_store_req("req", [b"h0", b"h1"])
    _run_store_req(thread, req)

    keys, addrs, sizes, _ = store.batch_put_from_multi_buffers.call_args.args
    assert keys == [
        f"{_tp_shared_prefix(0)}@6830",
        f"{_tp_shared_prefix(1)}@6830",
        f"{_tp_shared_prefix(0)}@6831",
        f"{_tp_shared_prefix(1)}@6831",
    ]
    assert len(addrs) == len(sizes) == 4


def test_tp_shared_kv_events_aggregate_once_per_logical_block():
    aggregator = KVEventAggregator(num_workers=2)

    for tp_rank in range(2):
        store = MagicMock()
        store.batch_is_exist.return_value = [0, 0]
        store.batch_put_from_multi_buffers.return_value = [256, 256]
        db, _ = _make_tp_shared_db(tp_rank)
        thread = _make_store_sending_thread(
            store,
            token_databases=[db],
            tp_rank=tp_rank,
            replicate_config=SimpleNamespace(),
        )
        thread.enable_kv_event = True

        _run_store_req(thread, _make_event_store_req(16))

        events = thread.get_kv_events()
        assert len(events) == 1
        aggregator.add_events(events)

    assert len(aggregator.get_common_events()) == 1


def test_tp_shared_kv_event_waits_for_all_missing_shards():
    store = MagicMock()
    store.batch_is_exist.return_value = [0, 0]
    store.batch_put_from_multi_buffers.return_value = [256, -1]
    db, _ = _make_tp_shared_db()
    thread = _make_store_sending_thread(
        store,
        token_databases=[db],
        replicate_config=SimpleNamespace(),
    )
    thread.enable_kv_event = True

    _run_store_req(thread, _make_event_store_req(16))

    assert thread.get_kv_events() == []


def test_tp_shared_kv_event_counts_existing_shards_as_satisfied():
    store = MagicMock()
    store.batch_is_exist.return_value = [1, 0]
    store.batch_put_from_multi_buffers.return_value = [256]
    db, _ = _make_tp_shared_db()
    thread = _make_store_sending_thread(
        store,
        token_databases=[db],
        replicate_config=SimpleNamespace(),
    )
    thread.enable_kv_event = True

    _run_store_req(thread, _make_event_store_req(16))

    assert len(thread.get_kv_events()) == 1


def test_tp_shared_receiving_reads_each_local_store_shard():
    from vllm.v1.kv_cache_interface import AttentionSpec

    store = MagicMock()
    store.batch_get_into_multi_buffers.return_value = [1, 1, 1, 1]
    db, _ = _make_tp_shared_db()
    spec = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    coord = mooncake_store_worker.MooncakeStoreCoordinator(
        [make_kv_cache_group(["layer0"], spec)],
        scheduler_block_size=16,
        hash_block_size=16,
    )
    thread = mooncake_store_worker.KVCacheStoreRecvingThread(
        store_service=mooncake_store_worker.MooncakeStoreService(store),
        token_databases=[db],
        block_size=16,
        tp_rank=0,
        ready_event=threading.Event(),
        coord=coord,
    )
    thread.request_queue = _TestRequestQueue()

    thread._handle_request(_make_load_req("req", [b"h0", b"h1"], token_len=32))

    keys, addrs, sizes = store.batch_get_into_multi_buffers.call_args.args
    assert keys == [
        f"{_tp_shared_prefix(0)}@6830",
        f"{_tp_shared_prefix(1)}@6830",
        f"{_tp_shared_prefix(0)}@6831",
        f"{_tp_shared_prefix(1)}@6831",
    ]
    assert len(addrs) == len(sizes) == 4


def test_pool_key_cache_prefix_namespaces_and_disambiguates():
    """A non-empty cache_prefix is prepended, and two instances with
    different prefixes never collide on identical block hashes."""
    md_a = KeyMetadata("test-model", 0, 0, 0, (0, 2), cache_prefix="depA")
    md_b = KeyMetadata("test-model", 0, 0, 0, (0, 2), cache_prefix="depB")

    key_a = PoolKey(md_a, "deadbeef")
    key_b = PoolKey(md_b, "deadbeef")

    assert key_a.to_string() == (
        "depA@test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@deadbeef"
    )
    assert key_a.to_string() != key_b.to_string()
    assert hash(key_a) != hash(key_b)


def test_default_local_buffer_size_matches_pr40900():
    """PR-40900 shipped a 4 GiB default for local_buffer_size; the dual-mode
    patch preserves it (and the JSON key) so unchanged PR-40900 configs work."""
    assert mooncake_store.DEFAULT_LOCAL_BUFFER_SIZE == 4 * 1024**3


@pytest.mark.parametrize(
    ("store_config", "physical_gpu", "expected"),
    [
        ({"device_name": "mlx5_0,mlx5_1"}, None, "mlx5_0,mlx5_1"),
        ({"device_name_per_gpu": ["rdma0", "rdma1,rdma2"]}, 1, "rdma1,rdma2"),
        ({"device_name_per_gpu": ["rdma0", "rdma1"]}, 2, ValueError),
    ],
)
def test_setup_passes_the_current_gpus_device_names(
    monkeypatch, tmp_path, store_config, physical_gpu, expected
):
    import vllm.platforms

    path = tmp_path / "mooncake_config.json"
    path.write_text(json.dumps(store_config))
    config = mooncake_store.MooncakeStoreConfig.from_file(str(path))
    platform = MagicMock()
    platform.visible_device_id_to_physical_device_id.return_value = physical_gpu
    monkeypatch.setattr(vllm.platforms, "current_platform", platform)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    store = MagicMock()
    store.setup.return_value = 0
    if expected is ValueError:
        with pytest.raises(ValueError, match="no entry for physical GPU 2"):
            mooncake_store.setup_mooncake_store(store, config, "host")
        return
    mooncake_store.setup_mooncake_store(store, config, "host")
    assert store.setup.call_args.args[5] == expected
    if physical_gpu is None:
        platform.visible_device_id_to_physical_device_id.assert_not_called()


def test_setup_passes_an_existing_transfer_engine():
    config = mooncake_store.MooncakeStoreConfig(
        metadata_server="P2PHANDSHAKE",
        master_server_address="127.0.0.1:50051",
        protocol="rdma",
        device_name="mlx5_0",
    )
    store = MagicMock()
    store.setup.return_value = 0
    engine = object()
    mooncake_store.setup_mooncake_store(store, config, "10.0.0.1:15051", engine=engine)

    assert store.setup.call_args.kwargs == {"engine": engine}
    assert store.setup.call_args.args[5] == ""


def test_setup_rejects_an_engine_the_store_cannot_accept():
    class _Store:
        def setup(
            self,
            local_hostname,
            metadata_server,
            global_segment_size,
            local_buffer_size,
            protocol,
            rdma_devices,
            master_server_addr,
            tenant_id="default",
        ):
            raise AssertionError("setup should not be called")

    config = mooncake_store.MooncakeStoreConfig(
        metadata_server="P2PHANDSHAKE",
        master_server_address="127.0.0.1:50051",
        protocol="rdma",
        device_name="",
    )
    with pytest.raises(RuntimeError, match="setup accepts engine="):
        mooncake_store.setup_mooncake_store(_Store(), config, "host", engine=object())


@pytest.mark.parametrize(
    "store_config",
    [
        {"device_name": "rdma0", "device_name_per_gpu": ["rdma0"]},
        {"device_name_per_gpu": []},
        {"device_name_per_gpu": ["rdma0", " "]},
        {"device_name_per_gpu": "rdma0"},
    ],
)
def test_device_name_per_gpu_rejects_invalid_config(tmp_path, store_config):
    path = tmp_path / "mooncake_config.json"
    path.write_text(json.dumps(store_config))
    with pytest.raises(ValueError, match="device_name"):
        mooncake_store.MooncakeStoreConfig.from_file(str(path))


def test_get_requester_local_hostname_prefers_override(monkeypatch):
    monkeypatch.setenv("MOONCAKE_REQUESTER_LOCAL_HOSTNAME", "worker-a:50053")

    assert rdma_utils.get_requester_local_hostname("10.0.0.7") == "worker-a:50053"


def test_get_configured_preferred_segment_returns_explicit_override():
    assert (
        rdma_utils.get_configured_preferred_segment(
            {"preferred_segment": "10.0.0.7:50053"}
        )
        == "10.0.0.7:50053"
    )


def test_get_configured_preferred_segment_prefers_explicit_over_env(monkeypatch):
    monkeypatch.setenv("MOONCAKE_PREFERRED_SEGMENT", "10.0.0.8:50053")

    assert (
        rdma_utils.get_configured_preferred_segment(
            {"preferred_segment": "10.0.0.7:50053"}
        )
        == "10.0.0.7:50053"
    )


def test_get_configured_preferred_segment_returns_env_override(monkeypatch):
    monkeypatch.setenv("MOONCAKE_PREFERRED_SEGMENT", "10.0.0.8:50053")

    assert rdma_utils.get_configured_preferred_segment({}) == "10.0.0.8:50053"


def test_get_configured_preferred_segment_rejects_empty_override():
    with pytest.raises(ValueError, match="preferred_segment"):
        rdma_utils.get_configured_preferred_segment({"preferred_segment": "  "})


class _ReplicaDesc:
    def __init__(self, tier: str):
        self.tier = tier

    def is_memory_replica(self) -> bool:
        return self.tier == "memory"

    def is_disk_replica(self) -> bool:
        return self.tier == "disk"

    def is_local_disk_replica(self) -> bool:
        return self.tier == "disk"


def test_store_sending_thread_skips_request_during_cpu_pressure():
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.side_effect = [
        [-200, -200],
        [256, 256],
        [256, 256],
    ]
    thread = _make_store_sending_thread(store)

    _run_store_req(thread, _make_store_req("req-a", [b"a0", b"a1"]))

    assert thread._store_pressure_active is True
    assert "req-a" in thread._skip_store_requests
    assert store.batch_put_from_multi_buffers.call_count == 1

    _run_store_req(thread, _make_store_req("req-a", [b"a2", b"a3"]))

    assert store.batch_put_from_multi_buffers.call_count == 1

    _run_store_req(thread, _make_store_req("req-b", [b"b0", b"b1"]))

    assert thread._store_pressure_active is False
    assert "req-a" not in thread._skip_store_requests
    assert store.batch_put_from_multi_buffers.call_count == 2

    _run_store_req(thread, _make_store_req("req-a", [b"a4", b"a5"]))

    assert store.batch_put_from_multi_buffers.call_count == 3


def test_store_sending_thread_records_mooncake_metrics():
    store = MagicMock()
    store.batch_is_exist.return_value = [0, 0]
    store.batch_put_from_multi_buffers.return_value = [256, 256]
    thread = _make_store_sending_thread(store)
    stats = MooncakeStoreConnectorStats()
    thread._record_operation_cb = stats.record_operation

    _run_store_req(thread, _make_store_req("req-a", [b"a0", b"a1"]))

    assert len(stats.data["save_exists"]) == 1
    assert stats.data["save_exists"][0]["num_keys"] == 2
    assert len(stats.data["save_put"]) == 1
    assert stats.data["save_put"][0]["num_bytes"] == 512
    assert stats.data["save_put"][0]["status"] == "ok"


def test_process_tokens_uses_mask_num_as_start_chunk():
    db = _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2)),
        chunk_size=32,
        hash_block_size=8,
    )
    block_hashes = _RecordingBlockHashes([bytes([i]) for i in range(16)])

    results = list(
        db.process_tokens(
            token_len=96,
            block_hashes=block_hashes,
            mask_num=64,
        )
    )

    assert block_hashes.accessed == [11]
    assert results == [(64, 96, bytes([11]))]


def test_process_tokens_applies_chunk_mask_before_hash_access():
    db = _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2)),
        chunk_size=32,
        hash_block_size=8,
    )
    block_hashes = _RecordingBlockHashes([bytes([i]) for i in range(16)])

    results = list(
        db.process_tokens(
            token_len=128,
            block_hashes=block_hashes,
            mask_num=64,
            chunk_mask=[False, True],
        )
    )

    assert block_hashes.accessed == [15]
    assert results == [(96, 128, bytes([15]))]


def test_process_tokens_applies_stride_before_hash_access():
    db = _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2)),
        chunk_size=32,
        hash_block_size=8,
    )
    block_hashes = _RecordingBlockHashes([bytes([i]) for i in range(16)])

    results = list(
        db.process_tokens(
            token_len=128,
            block_hashes=block_hashes,
            mask_num=64,
            put_step=2,
            put_step_rank=1,
        )
    )

    assert block_hashes.accessed == [15]
    assert results == [(96, 128, bytes([15]))]


def test_store_sending_thread_delta_saves_only_new_full_attention_chunks():
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.return_value = [256, 256]
    thread = _make_store_sending_thread(store)

    thread._saved_offset["req-a"] = 32
    _run_store_req(
        thread,
        ReqMeta(
            req_id="req-a",
            token_len_chunk=64,
            block_ids=([1, 2, 3, 4],),
            block_hashes=_hashes(b"a0", b"a1", b"a2", b"a3"),
            can_save=True,
        ),
    )

    keys = store.batch_is_exist.call_args.args[0]
    assert keys == [
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6132",
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6133",
    ]
    assert store.batch_put_from_multi_buffers.call_args.args[0] == keys


def test_store_sending_thread_delta_strides_with_local_phase():
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.return_value = [256]
    thread = _make_store_sending_thread(store, tp_rank=0, put_step=2)

    thread._saved_offset["req-a"] = 16
    _run_store_req(
        thread,
        ReqMeta(
            req_id="req-a",
            token_len_chunk=64,
            block_ids=([1, 2, 3, 4],),
            block_hashes=_hashes(b"a0", b"a1", b"a2", b"a3"),
            can_save=True,
        ),
    )

    keys = store.batch_is_exist.call_args.args[0]
    assert keys == [
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6132",
    ]
    assert store.batch_put_from_multi_buffers.call_args.args[0] == keys


def test_tp_sharded_group_saves_every_block_on_every_rank():
    """Sharded ranks must write every block because peers hold different bytes."""
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.side_effect = lambda keys, *a: [256] * len(keys)
    thread = _make_store_sending_thread(store, tp_rank=0, put_step=2)
    thread.group_put_steps = [1]

    _run_store_req(
        thread,
        ReqMeta(
            req_id="req-a",
            token_len_chunk=64,
            block_ids=([1, 2, 3, 4],),
            block_hashes=_hashes(b"a0", b"a1", b"a2", b"a3"),
            can_save=True,
        ),
    )

    keys = store.batch_is_exist.call_args.args[0]
    assert len(keys) == 4


def test_store_sending_thread_retries_skipped_range_after_pressure():
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.side_effect = lambda keys, *a: [256] * len(keys)
    thread = _make_store_sending_thread(store, tp_rank=0, put_step=2)

    # Under pressure the request is skipped without persisting anything, so the
    # saved offset stays at 0.
    thread._store_pressure_active = True
    thread._skip_store_requests.add("req-a")

    _run_store_req(
        thread,
        ReqMeta(
            req_id="req-a",
            token_len_chunk=16,
            block_ids=([1],),
            block_hashes=_hashes(b"a0"),
            can_save=True,
        ),
    )

    store.batch_is_exist.assert_not_called()
    assert thread._saved_offset.get("req-a", 0) == 0

    thread._store_pressure_active = False
    thread._skip_store_requests.clear()

    # The next batch resumes from offset 0, re-covering the chunk skipped under
    # pressure (chunk 0) rather than losing it.
    _run_store_req(
        thread,
        ReqMeta(
            req_id="req-a",
            token_len_chunk=64,
            block_ids=([1, 2, 3, 4],),
            block_hashes=_hashes(b"a0", b"a1", b"a2", b"a3"),
            can_save=True,
        ),
    )

    keys = store.batch_is_exist.call_args.args[0]
    assert keys == [
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6130",
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6132",
    ]
    assert store.batch_put_from_multi_buffers.call_args.args[0] == keys


def _resolve_partial_tail(thread, req: ReqMeta) -> ReqMeta:
    """Add the tail's non-Mamba puts as the scheduler does before the worker."""
    req.boundary_puts = [BoundaryPut(*put) for put in req.boundary_puts or []]
    req.boundary_puts[:0] = _partial_tail_non_mamba_puts(
        thread.coord, req, [db.store_layout.block_size for db in thread.token_databases]
    )
    return req


def _make_partial_tail_send_thread(
    store,
    *,
    replicate_config=None,
    enable_group_semantics=False,
    supports_group_ids=False,
):
    coord = SimpleNamespace(
        enable_partial_hash_hits=True,
        hash_block_size=4,
        lcm_block_size=16,
        mamba_group_ids={1},
        num_hash_lookahead_tokens=0,
    )
    db = _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2)), chunk_size=4, hash_block_size=4
    )
    # Group 1 models the mamba "align" group the hand-offs reference.
    db_mamba = _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=1),
        chunk_size=16,
        hash_block_size=4,
        buffers=(1,),
    )
    return _make_store_sending_thread(
        store,
        coord=coord,
        token_databases=[db, db_mamba],
        replicate_config=replicate_config,
        enable_group_semantics=enable_group_semantics,
        supports_group_ids=supports_group_ids,
    )


def _make_partial_tail_req(block_ids: list[int]) -> ReqMeta:
    return ReqMeta(
        req_id="req-a",
        token_len_chunk=0,
        block_ids=(block_ids, [1]),
        block_hashes=_hashes(b"a0", b"a1", b"a2"),
        can_save=True,
        boundary_puts=[BoundaryPut(1, 7, 12)],
        num_prompt_tokens=13,
        completed_token_len=13,
    )


def test_partial_tail_ignores_handoff_off_prompt_boundary():
    """A Mamba hand-off away from the prompt checkpoint (a shared-prefix
    junction) gets no attention tail; only its own Mamba put remains."""
    store = MagicMock()
    thread = _make_partial_tail_send_thread(store)
    thread.coord.num_hash_lookahead_tokens = 1
    req = _make_partial_tail_req([1, 2, 3])
    req.boundary_puts = [BoundaryPut(1, 7, 8)]

    assert _resolve_partial_tail(thread, req).boundary_puts == [(1, 7, 8)]


def test_attention_tail_published_only_after_kv_completes():
    store = MagicMock()
    stored = set()
    store.batch_is_exist.side_effect = lambda keys: [int(k in stored) for k in keys]

    def put(keys, *args):
        stored.update(keys)
        return [256] * len(keys)

    store.batch_put_from_multi_buffers.side_effect = put
    thread = _make_partial_tail_send_thread(store)
    thread.coord.num_hash_lookahead_tokens = 1
    metadata = _make_partial_tail_req([1, 2, 3])
    metadata.num_prompt_tokens = 13
    metadata.completed_token_len = 8
    metadata.boundary_puts = [BoundaryPut(1, 7, 8)]

    assert thread._maybe_offload_boundary_states(
        _resolve_partial_tail(thread, metadata)
    )
    mamba_key = thread.token_databases[1].store_layout.key_for(0, b"a1")
    attention_key = thread.token_databases[0].store_layout.key_for(0, b"a2")
    assert mamba_key in stored
    assert attention_key not in stored

    metadata.completed_token_len = 13
    metadata.boundary_puts = None
    metadata.publish_partial_tail = True
    assert thread._maybe_offload_boundary_states(
        _resolve_partial_tail(thread, metadata)
    )
    assert attention_key in stored
    keys, addrs, *_ = store.batch_put_from_multi_buffers.call_args.args
    assert addrs[keys.index(attention_key)] == [_ADDR0 + 3 * 256]
    assert mamba_key not in keys


def test_partial_tail_offload_skips_null_source_blocks():
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.side_effect = lambda keys, *a: [256] * len(keys)
    thread = _make_partial_tail_send_thread(store)

    assert thread._maybe_offload_boundary_states(
        _resolve_partial_tail(thread, _make_partial_tail_req([0, 2, 3]))
    )

    keys, addrs, _sizes, _replicate_config = (
        store.batch_put_from_multi_buffers.call_args.args
    )
    assert keys == [
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6131",
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6132",
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:1@6132",
    ]
    # FA reads blocks 2 and 3 (block 0 is null and skipped); the mamba
    # boundary block reads the core-provided CoW block 7, not block_ids.
    assert addrs == [
        [_ADDR0 + 2 * 256],
        [_ADDR0 + 3 * 256],
        [_ADDR1 + 7 * 256],
    ]


@pytest.mark.parametrize("saved", [0, 16])
def test_partial_tail_offload_is_independent_of_worker_progress(saved):
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.side_effect = lambda keys, *a: [256] * len(keys)
    thread = _make_partial_tail_send_thread(store)
    thread._saved_offset["req-a"] = saved

    assert thread._maybe_offload_boundary_states(
        _resolve_partial_tail(thread, _make_partial_tail_req([1, 2, 3]))
    )

    keys = store.batch_is_exist.call_args.args[0]
    attention_keys = [key for key in keys if "@group:0" in key]
    assert [key.rsplit("@", 1)[-1] for key in attention_keys] == [
        "6130",
        "6131",
        "6132",
    ]
    assert any("@group:1@6132" in key for key in keys)


@pytest.mark.parametrize("chunk_size", [4, 16])
def test_partial_tail_offload_writes_each_local_store_shard(chunk_size):
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.side_effect = lambda keys, *a: [256] * len(keys)
    db, tensor = _make_tp_shared_db(chunk_size=chunk_size, hash_block_size=4)
    thread = _make_partial_tail_send_thread(store)
    thread.token_databases[0] = db

    assert thread._maybe_offload_boundary_states(
        _resolve_partial_tail(thread, _make_partial_tail_req([1]))
    )

    keys, addrs, sizes, _ = store.batch_put_from_multi_buffers.call_args.args
    attention_puts = [
        (key, addr, size)
        for key, addr, size in zip(keys, addrs, sizes, strict=True)
        if "@group:0" in key
    ]
    expected = []
    for start in range(0, 12, chunk_size):
        end = min(start + chunk_size, 12)
        for shard in range(2):
            heads = tensor[1, shard * 2 : (shard + 1) * 2]
            expected.append(
                (
                    db.store_layout.key_for(shard, [b"a0", b"a1", b"a2"][end // 4 - 1]),
                    [head[start].data_ptr() for head in heads],
                    [chunk_size * 4 * tensor.element_size()] * 2,
                )
            )
    assert attention_puts == expected


@pytest.fixture
def _idle_tail_collector(monkeypatch):
    """Keep the collector thread idle so tests sweep it on their own clock."""
    monkeypatch.setattr(
        mooncake_store_worker._ConsumedTailCollector, "_run", lambda self: None
    )


def _make_page_db(chunk_size: int = 16) -> ChunkedTokenDatabase:
    return _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2)),
        chunk_size=chunk_size,
        hash_block_size=4,
    )


@pytest.mark.parametrize("attention_chunk_size", [4, 16])
def test_superseding_job_removes_the_consumed_tail_keys(
    attention_chunk_size, _idle_tail_collector
):
    """A chunk-aligned attention tail key also names a full chunk of longer
    prefixes, so only tail keys that end mid-chunk are removed."""
    store = MagicMock()
    stored: set[str] = set()
    store.batch_is_exist.side_effect = lambda keys: [int(k in stored) for k in keys]

    def put(keys, *args):
        stored.update(keys)
        return [256] * len(keys)

    store.batch_put_from_multi_buffers.side_effect = put
    store.batch_remove.side_effect = lambda keys: [0] * len(keys)
    thread = _make_partial_tail_send_thread(store)
    thread.token_databases[0] = _make_page_db(attention_chunk_size)

    # The previous turn stored its prompt tail at 12 tokens.
    assert thread._maybe_offload_boundary_states(
        _resolve_partial_tail(thread, _make_partial_tail_req([1, 2, 3]))
    )
    tail_keys = [db.store_layout.key_for(0, b"a2") for db in thread.token_databases]
    assert set(tail_keys) <= stored

    # This turn loaded that tail and stores its own at 20 tokens.
    req = ReqMeta(
        req_id="req-a",
        token_len_chunk=0,
        block_ids=([1, 2, 3, 4, 5], [1]),
        block_hashes=_hashes(b"a0", b"a1", b"a2", b"a3", b"a4"),
        can_save=True,
        boundary_puts=[BoundaryPut(1, 8, 20)],
        num_prompt_tokens=21,
        completed_token_len=21,
        remove_tail_keys=[(0, 12), (1, 12)],
    )
    _run_store_req(thread, _resolve_partial_tail(thread, req))
    collector = thread._tail_collector
    collector.remove_due(time.monotonic() + collector.delay_s)

    expected = tail_keys if attention_chunk_size == 16 else tail_keys[1:]
    store.batch_remove.assert_called_once_with(expected)


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_each_rank_removes_only_the_tail_keys_it_put(tp_rank):
    thread = _make_partial_tail_send_thread(MagicMock())
    thread.tp_rank = tp_rank
    thread.group_put_steps = [2, 2]
    thread.token_databases[0] = _make_page_db()
    previous = _resolve_partial_tail(thread, _make_partial_tail_req([1, 2, 3]))
    put_keys = [key for key, *_ in thread._boundary_puts(previous)]

    removed = thread._superseded_tail_keys(
        replace(previous, remove_tail_keys=[(0, 12), (1, 12)])
    )

    # The two single-chunk tails are striped across the two ranks.
    assert len(put_keys) == 1
    assert removed == put_keys


def test_tail_collector_retries_leased_keys_without_force(_idle_tail_collector):
    leased = {"k2", "k3"}
    store = MagicMock(spec=["batch_remove"])
    store.batch_remove.side_effect = lambda keys: [
        -1 if key in leased else 0 for key in keys
    ]
    ops = []
    collector = mooncake_store_worker._ConsumedTailCollector(
        mooncake_store_worker.MooncakeStoreService(store),
        lambda op, start, num_keys, **kw: ops.append(
            (op, num_keys, kw["status"], kw["num_failed_keys"])
        ),
        delay_s=65.0,
    )
    t0 = time.monotonic()
    collector.add(["k1", "k2", "k3"])

    collector.remove_due(t0 + 64.0)
    assert not store.batch_remove.called
    collector.remove_due(t0 + 66.0)
    leased.discard("k2")
    for attempt in range(1, collector.MAX_ATTEMPTS + 1):
        collector.remove_due(t0 + 66.0 + attempt * (collector.RETRY_INTERVAL_S + 1))

    # k3 stays leased and is given up after MAX_ATTEMPTS tries.
    assert [c.args[0] for c in store.batch_remove.call_args_list] == [
        ["k1", "k2", "k3"],
        ["k2", "k3"],
        ["k3"],
        ["k3"],
    ]
    assert all(not c.kwargs for c in store.batch_remove.call_args_list)
    assert ops == [
        ("tail_remove", 3, "partial_failure", 2),
        ("tail_remove", 2, "partial_failure", 1),
        ("tail_remove", 1, "partial_failure", 1),
        ("tail_remove", 1, "partial_failure", 1),
    ]


def test_tail_collector_falls_back_to_single_key_remove(_idle_tail_collector):
    store = MagicMock(spec=["remove"])
    store.remove.return_value = 0
    ops = []
    collector = mooncake_store_worker._ConsumedTailCollector(
        mooncake_store_worker.MooncakeStoreService(store),
        lambda op, start, num_keys, **kw: ops.append(kw["status"]),
        0.0,
    )
    collector.add(["k1", "k2"])

    collector.remove_due(time.monotonic())

    assert [c.args for c in store.remove.call_args_list] == [("k1",), ("k2",)]
    assert all(not c.kwargs for c in store.remove.call_args_list)
    assert ops == ["ok"]


def test_tail_collector_survives_a_failed_sweep_and_stops_on_close():
    swept = threading.Semaphore(0)

    def record(op, start, num_keys, **kw):
        swept.release()
        raise RuntimeError("stats sink failed")

    store = MagicMock(spec=["batch_remove"])
    store.batch_remove.side_effect = lambda keys: [0] * len(keys)
    collector = mooncake_store_worker._ConsumedTailCollector(
        mooncake_store_worker.MooncakeStoreService(store), record, 0.0
    )
    collector.POLL_INTERVAL_S = 0.01

    collector.add(["k1"])
    assert swept.acquire(timeout=5)
    collector.add(["k2"])
    assert swept.acquire(timeout=5)

    collector.close()
    assert collector._thread is not None and not collector._thread.is_alive()
    collector.add(["k3"])
    assert [c.args for c in store.batch_remove.call_args_list] == [
        (["k1"],),
        (["k2"],),
    ]


def test_store_sending_thread_skips_null_sparse_group_blocks():
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
    )

    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.side_effect = (
        lambda keys, addrs, sizes, replicate_config: [256] * len(keys)
    )
    full = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    sparse = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    coord = mooncake_store_worker.MooncakeStoreCoordinator(
        [
            make_kv_cache_group(["full"], full),
            make_kv_cache_group(["sparse"], sparse),
        ],
        scheduler_block_size=16,
        hash_block_size=16,
    )

    db_full = _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=0), chunk_size=16
    )
    db_sparse = _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=1),
        chunk_size=16,
        block_len=512,
        buffers=(1,),
    )

    thread = _make_store_sending_thread(
        store,
        coord=coord,
        token_databases=[db_full, db_sparse],
    )
    _run_store_req(
        thread,
        ReqMeta(
            req_id="req-a",
            token_len_chunk=48,
            block_ids=([1, 2, 3], [NULL_BLOCK_ID, 4, NULL_BLOCK_ID]),
            block_hashes=_hashes(b"a0", b"a1", b"a2"),
            can_save=True,
        ),
    )

    keys, addrs, _, _ = store.batch_put_from_multi_buffers.call_args.args
    sparse_keys = [key for key in keys if "@group:1" in key]
    assert [key.rsplit("@", 1)[-1] for key in sparse_keys] == [b"a1".hex()]
    assert [addr for key, addr in zip(keys, addrs) if "@group:1" in key] == [
        [_ADDR1 + 4 * 512]
    ]


def test_partial_tail_offload_skips_cap_omitted_mamba_group():
    """A Mamba group omitted by the handoff cap must not fall back to the
    connector's positional block table."""
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
    )

    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.side_effect = lambda keys, *a: [256] * len(keys)

    full_spec = AttentionSpec(
        block_size=4, num_kv_heads=8, head_size=64, dtype=torch.float32
    )
    mamba_spec = mamba_layer(
        block_size=16,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        enable_prefix_caching=True,
    )
    coord = mooncake_store_worker.MooncakeStoreCoordinator(
        [
            make_kv_cache_group(["full"], full_spec),
            make_kv_cache_group(["mamba-1"], mamba_spec),
            make_kv_cache_group(["mamba-2"], mamba_spec),
        ],
        scheduler_block_size=16,
        hash_block_size=4,
    )

    def make_db(group_id: int, block_size: int) -> ChunkedTokenDatabase:
        return _rank_local_db(
            KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=group_id),
            chunk_size=block_size,
            hash_block_size=4,
            buffers=(group_id,),
        )

    db_full = make_db(0, 4)
    db_mamba_1 = make_db(1, 16)
    db_mamba_2 = make_db(2, 16)
    thread = _make_store_sending_thread(
        store,
        coord=coord,
        token_databases=[db_full, db_mamba_1, db_mamba_2],
    )

    req = ReqMeta(
        req_id="req-a",
        token_len_chunk=0,
        block_ids=([1, 2, 3], [5], [9]),
        block_hashes=_hashes(b"a0", b"a1", b"a2"),
        can_save=True,
        # The scheduler accepted group 1 and omitted group 2 at boundary 12.
        boundary_puts=[BoundaryPut(1, 7, 12)],
        num_prompt_tokens=13,
        completed_token_len=13,
    )
    assert thread._maybe_offload_boundary_states(_resolve_partial_tail(thread, req))

    keys, addrs, _sizes, _replicate_config = (
        store.batch_put_from_multi_buffers.call_args.args
    )
    puts = list(zip(keys, addrs, strict=True))
    boundary_hash = BlockHash(b"a2")
    assert (
        db_mamba_1.store_layout.key_for(0, boundary_hash),
        [_ADDR1 + 7 * 256],
    ) in puts
    assert (
        db_mamba_2.store_layout.key_for(0, boundary_hash),
        [_ADDR2 + 9 * 256],
    ) not in puts


def test_partial_tail_offload_replaces_stale_group_ids_after_filtering():
    store = MagicMock()
    store.batch_is_exist.return_value = [1, 0, 0, 0]
    store.batch_put_from_multi_buffers.return_value = [256, 256, 256]
    replicate_config = SimpleNamespace(group_ids=["stale"])
    thread = _make_partial_tail_send_thread(
        store,
        replicate_config=replicate_config,
        enable_group_semantics=True,
        supports_group_ids=True,
    )

    assert thread._maybe_offload_boundary_states(
        _resolve_partial_tail(thread, _make_partial_tail_req([1, 2, 3]))
    )

    keys, _addrs, _sizes, config = store.batch_put_from_multi_buffers.call_args.args
    assert keys == [
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6131",
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6132",
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:1@6132",
    ]
    assert config is replicate_config
    assert config.group_ids == [
        "vllm-mooncake-store:test-model@6131",
        "vllm-mooncake-store:test-model@6132",
        "vllm-mooncake-store:test-model@6132",
    ]


def test_partial_tail_offload_honors_active_pressure_gate():
    store = MagicMock()
    thread = _make_partial_tail_send_thread(store)
    thread._store_pressure_active = True
    thread._skip_store_requests.add("req-a")

    _run_store_req(thread, _make_partial_tail_req([1, 2, 3]))

    store.batch_is_exist.assert_not_called()
    store.batch_put_from_multi_buffers.assert_not_called()


def test_partial_tail_put_failure_activates_pressure_gate():
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.return_value = [256, -200, 256, 256]
    thread = _make_partial_tail_send_thread(store)

    _run_store_req(
        thread, _resolve_partial_tail(thread, _make_partial_tail_req([1, 2, 3]))
    )

    assert thread._store_pressure_active is True
    assert thread._skip_store_requests == {"req-a"}
    assert thread._saved_offset.get("req-a", 0) == 0

    _run_store_req(
        thread, _resolve_partial_tail(thread, _make_partial_tail_req([1, 2, 3]))
    )
    assert store.batch_put_from_multi_buffers.call_count == 1


def test_normal_save_excludes_mamba_group_and_null_blocks():
    """The positional normal save must never cover mamba chunks (align-mode
    block tables are not append-only) and must skip chunks whose block is the
    reserved null block, for any group."""
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
    )

    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.side_effect = lambda keys, *a: [256] * len(keys)

    full_spec = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    mamba_spec = mamba_layer(
        block_size=16,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        enable_prefix_caching=True,
    )
    coord = mooncake_store_worker.MooncakeStoreCoordinator(
        [
            make_kv_cache_group(["L0"], full_spec),
            make_kv_cache_group(["L1"], mamba_spec),
        ],
        scheduler_block_size=16,
        hash_block_size=16,
    )
    db_full = _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=0), chunk_size=16
    )
    db_mamba = _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=1),
        chunk_size=16,
        buffers=(1,),
    )
    thread = _make_store_sending_thread(
        store, coord=coord, token_databases=[db_full, db_mamba]
    )

    _run_store_req(
        thread,
        ReqMeta(
            req_id="r0",
            token_len_chunk=64,
            # FA has a null at chunk 1; the mamba table is align-mode shaped
            # (interior nulls + one state block) and must not be read at all.
            block_ids=([1, 0, 3, 4], [0, 0, 0, 9]),
            block_hashes=_hashes(b"a0", b"a1", b"a2", b"a3"),
            can_save=True,
        ),
    )

    keys, addrs, _sizes, _ = store.batch_put_from_multi_buffers.call_args.args
    assert all("@group:0@" in k for k in keys)
    assert [k.rsplit("@", 1)[-1] for k in keys] == ["6130", "6132", "6133"]
    assert addrs == [[_ADDR0 + 256], [_ADDR0 + 3 * 256], [_ADDR0 + 4 * 256]]


def test_block_aligned_snapshot_offload_uses_provided_block():
    """A block-aligned hand-off (sparse-retention mamba checkpoint) uploads
    exactly the core-pinned block under the boundary-end hash key; the
    positional block table entry for that chunk must be ignored."""
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.side_effect = lambda keys, *a: [256] * len(keys)
    thread = _make_partial_tail_send_thread(store)

    hs = [bytes([i + 1]) * 4 for i in range(8)]  # 8 hash units = 32 tokens
    req = ReqMeta(
        req_id="req-a",
        token_len_chunk=0,
        block_ids=([1, 2, 3], [5]),
        block_hashes=hs,
        can_save=True,
        boundary_puts=[BoundaryPut(1, 7, 32)],
    )
    assert thread._maybe_offload_boundary_states(_resolve_partial_tail(thread, req))

    keys, addrs, _sizes, _ = store.batch_put_from_multi_buffers.call_args.args
    # boundary 32 is block-aligned for the mamba group (block 16): one key,
    # keyed by hs[32 // 4 - 1], read from the handed-off block 7 — not from
    # block_ids[1] and with no FA gap coverage.
    assert keys == [thread.token_databases[1].store_layout.key_for(0, BlockHash(hs[7]))]
    assert addrs == [[_ADDR1 + 7 * 256]]


@pytest.mark.parametrize("saved_tokens", [0, 32])
def test_mixed_snapshot_and_sub_block_offloads(saved_tokens):
    """A retention snapshot and the prompt-end sub-block CoW tail can arrive
    in one hand-off; the sub-block path covers FA gap blocks but reads the
    mamba boundary only from the CoW block, never positionally."""
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.side_effect = lambda keys, *a: [256] * len(keys)
    thread = _make_partial_tail_send_thread(store)
    thread.coord.num_hash_lookahead_tokens = 1
    thread._saved_offset["req-a"] = saved_tokens

    hs = [bytes([i + 1]) * 4 for i in range(12)]
    req = ReqMeta(
        req_id="req-a",
        token_len_chunk=0,
        block_ids=(list(range(1, 14)), [0, 0, 0]),
        block_hashes=hs,
        can_save=True,
        boundary_puts=[BoundaryPut(1, 9, 32), BoundaryPut(1, 7, 44)],
        num_prompt_tokens=45,
        completed_token_len=45,
    )
    assert thread._maybe_offload_boundary_states(_resolve_partial_tail(thread, req))

    keys, addrs, _sizes, _ = store.batch_put_from_multi_buffers.call_args.args
    db_full, db_mamba = thread.token_databases
    checkpoint = 44
    assert keys == [
        # The tail reads only the LCM gap, even when normal saves lag.
        *[
            db_full.store_layout.key_for(0, BlockHash(hs[i]))
            for i in range(8, checkpoint // 4)
        ],
        # Aligned snapshot: boundary 32 from the handed-off block 9.
        db_mamba.store_layout.key_for(0, BlockHash(hs[7])),
        # Mamba boundary block from the CoW hand-off (block 7).
        db_mamba.store_layout.key_for(0, BlockHash(hs[10])),
    ]
    assert addrs == [
        *[[_ADDR0 + (i + 1) * 256] for i in range(8, checkpoint // 4)],
        [_ADDR1 + 9 * 256],
        [_ADDR1 + 7 * 256],
    ]


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_partial_tail_with_smaller_mamba_blocks_writes_one_mamba_key(tp_rank):
    """Under DCP2 the attention block spans the LCM (16) and Mamba blocks are
    half that. The prompt-completing save writes one attention block and one
    Mamba key: the boundary state from the CoW block, never the interior
    Mamba blocks."""
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.side_effect = lambda keys, *a: [256] * len(keys)
    coord = SimpleNamespace(
        enable_partial_hash_hits=True,
        hash_block_size=4,
        lcm_block_size=16,
        mamba_group_ids={1},
        num_hash_lookahead_tokens=0,
    )
    db_full = _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2)), chunk_size=16, hash_block_size=4
    )
    db_mamba = _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=1),
        chunk_size=8,
        hash_block_size=4,
        buffers=(1,),
    )
    thread = _make_store_sending_thread(
        store, coord=coord, token_databases=[db_full, db_mamba], tp_rank=tp_rank
    )
    # Mamba is replicated across two ranks, which split its keys by block.
    thread.group_put_steps = [1, 2]

    hs = [bytes([i + 1]) * 4 for i in range(11)]
    req = ReqMeta(
        req_id="req-a",
        token_len_chunk=0,
        block_ids=([1, 2, 3], list(range(20, 26))),
        block_hashes=hs,
        can_save=True,
        boundary_puts=[BoundaryPut(1, 7, 44)],
        num_prompt_tokens=45,
        completed_token_len=45,
        publish_partial_tail=True,
    )
    assert thread._maybe_offload_boundary_states(_resolve_partial_tail(thread, req))
    assert req.boundary_puts == [(0, 3, 44), (1, 7, 44)]

    keys, addrs, _sizes, _ = store.batch_put_from_multi_buffers.call_args.args
    # Mamba block cdiv(44, 8) - 1 = 5 belongs to put_step_rank 5 % 2 = 1,
    # which is tp_rank 0 for group 1.
    mamba_puts = (
        [db_mamba.store_layout.key_for(0, BlockHash(hs[10]))] if tp_rank == 0 else []
    )
    assert keys == [db_full.store_layout.key_for(0, BlockHash(hs[10])), *mamba_puts]
    assert addrs == [[_ADDR0 + 3 * 256], *([[_ADDR1 + 7 * 256]] * len(mamba_puts))]


def test_shared_prefix_junction_handoff_writes_only_its_mamba_key():
    """A junction hand-off (`--enable-mamba-shared-prefix-checkpoint`) below
    the prompt checkpoint stores its Mamba state under the junction hash and
    no attention tail."""
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.side_effect = lambda keys, *a: [256] * len(keys)
    coord = SimpleNamespace(
        enable_partial_hash_hits=True,
        hash_block_size=4,
        lcm_block_size=16,
        mamba_group_ids={1},
        num_hash_lookahead_tokens=1,
    )
    db_full = _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2)), chunk_size=4, hash_block_size=4
    )
    db_mamba = _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=1),
        chunk_size=16,
        hash_block_size=4,
        buffers=(1,),
    )
    thread = _make_store_sending_thread(
        store, coord=coord, token_databases=[db_full, db_mamba]
    )

    hs = [bytes([i + 1]) * 4 for i in range(18)]
    # 75-token prompt (checkpoint 68), chunk cut at the junction 40.
    req = ReqMeta(
        req_id="req-b",
        token_len_chunk=0,
        block_ids=(list(range(1, 11)), [20, 21, 22]),
        block_hashes=hs,
        can_save=True,
        boundary_puts=[BoundaryPut(1, 7, 40)],
        num_prompt_tokens=75,
        completed_token_len=40,
    )
    assert thread._maybe_offload_boundary_states(_resolve_partial_tail(thread, req))
    assert req.boundary_puts == [(1, 7, 40)]

    keys, addrs, _sizes, _ = store.batch_put_from_multi_buffers.call_args.args
    assert keys == [db_mamba.store_layout.key_for(0, BlockHash(hs[9]))]
    assert addrs == [[_ADDR1 + 7 * 256]]


def test_snapshot_offload_skips_null_handoff_block():
    """A hand-off the core could not materialize (null block) carries no
    committed state; persisting it would poison the boundary key."""
    store = MagicMock()
    thread = _make_partial_tail_send_thread(store)

    hs = [bytes([i + 1]) * 4 for i in range(8)]
    assert thread._maybe_offload_boundary_states(
        _resolve_partial_tail(
            thread,
            ReqMeta(
                req_id="req-a",
                token_len_chunk=0,
                block_ids=([1, 2, 3], [5]),
                block_hashes=hs,
                can_save=True,
                boundary_puts=[BoundaryPut(1, NULL_BLOCK_ID, 32)],
            ),
        )
    )
    store.batch_is_exist.assert_not_called()
    store.batch_put_from_multi_buffers.assert_not_called()


def test_worker_meta_is_absent_before_any_completed_job():
    send_thread = _make_partial_tail_send_thread(MagicMock())
    store_worker = object.__new__(mooncake_store_worker.MooncakeStoreWorker)
    store_worker.kv_send_thread = send_thread

    assert store_worker.build_connector_worker_meta() is None


def test_store_sending_thread_delta_start_rank_saves_second_local_chunk():
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.return_value = [256, 256]
    thread = _make_store_sending_thread(store, tp_rank=1, put_step=2)

    thread._saved_offset["req-a"] = 16
    _run_store_req(
        thread,
        ReqMeta(
            req_id="req-a",
            token_len_chunk=64,
            block_ids=([1, 2, 3, 4],),
            block_hashes=_hashes(b"a0", b"a1", b"a2", b"a3"),
            can_save=True,
        ),
    )

    keys = store.batch_is_exist.call_args.args[0]
    assert keys == [
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6131",
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6133",
    ]
    assert store.batch_put_from_multi_buffers.call_args.args[0] == keys


@pytest.mark.parametrize("chunk_size", [8, 16])
def test_store_sending_thread_delta_saves_only_new_masked_chunks(chunk_size):
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.side_effect = (
        lambda keys, addrs, sizes, replicate_config: [256] * len(keys)
    )
    coord = MagicMock(lcm_block_size=16)
    coord.store_mask.side_effect = (
        lambda token_len, start_token, num_prompt_tokens=None: (
            None,
            [True, False, True, False][start_token // 16 : token_len // 16],
        )
    )
    spec = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=2, dtype=torch.float16
    )
    caches = torch.empty((2, 4, 1, 16, 4), dtype=torch.float16)
    databases = []
    for group_id in range(2):
        metadata = KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=group_id)
        layout = HeadMajorStoreLayout(
            metadata,
            block_size=16,
            hash_block_size=chunk_size,
            local_tp_size=1,
            store_tp_size=1,
            tp_rank=0,
            layer_specs=(spec,),
            store_chunk_size=chunk_size,
        )
        layout.register_kv_caches([caches[group_id]], num_blocks=4)
        databases.append(
            ChunkedTokenDatabase(metadata, chunk_size, store_layout=layout)
        )

    thread = _make_store_sending_thread(
        store,
        coord=coord,
        token_databases=databases,
    )

    thread._saved_offset["req-a"] = 32
    _run_store_req(
        thread,
        ReqMeta(
            req_id="req-a",
            token_len_chunk=64,
            block_ids=([0, 1, 2, 3], [0, 1, 2, 3]),
            block_hashes=[BlockHash(f"a{i}".encode()) for i in range(64 // chunk_size)],
            can_save=True,
            num_prompt_tokens=33,
            prefill_end_tokens=64,
        ),
    )

    keys = store.batch_is_exist.call_args.args[0]
    full_hashes = [k.rsplit("@", 1)[-1] for k in keys if "@group:0" in k]
    masked_hashes = [k.rsplit("@", 1)[-1] for k in keys if "@group:1" in k]

    assert full_hashes == [
        f"a{i}".encode().hex() for i in range(32 // chunk_size, 64 // chunk_size)
    ]
    assert masked_hashes == [
        f"a{i}".encode().hex() for i in range(32 // chunk_size, 48 // chunk_size)
    ]
    coord.store_mask.assert_called_once_with(64, 32, num_prompt_tokens=64)


def test_decode_save_marks_completed_interval_as_replay_boundary():
    store = MagicMock()
    store.batch_is_exist.return_value = []
    coord = MagicMock(lcm_block_size=16)
    coord.store_mask.return_value = (None,)
    thread = _make_store_sending_thread(store, coord=coord, kv_role="kv_consumer")
    thread._saved_offset["req-a"] = 32

    _run_store_req(
        thread,
        ReqMeta(
            req_id="req-a",
            token_len_chunk=64,
            block_ids=([0, 1, 2, 3],),
            block_hashes=_hashes(b"a0", b"a1", b"a2", b"a3"),
            can_save=True,
            num_prompt_tokens=48,
            prefill_end_tokens=48,
        ),
    )

    coord.store_mask.assert_called_once_with(64, 32, num_prompt_tokens=65)


def test_store_sending_thread_prepares_missing_chunks_once_per_group():
    store = MagicMock()
    store.batch_is_exist.return_value = [0, 1, 0, 1, 0, 0]
    store.batch_put_from_multi_buffers.return_value = [256, 256, 512, 512]
    coord = SimpleNamespace(
        lcm_block_size=16,
        store_mask=lambda token_len, start_token, num_prompt_tokens=None: (
            None,
            None,
        ),
    )

    db0 = _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=0), chunk_size=16
    )

    db1 = _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=1),
        chunk_size=16,
        block_len=512,
        buffers=(1,),
    )

    with (
        patch.object(
            db0.store_layout, "prepare_values", wraps=db0.store_layout.prepare_values
        ) as prepare0,
        patch.object(
            db1.store_layout, "prepare_values", wraps=db1.store_layout.prepare_values
        ) as prepare1,
    ):
        thread = _make_store_sending_thread(
            store,
            coord=coord,
            token_databases=[db0, db1],
        )
        _run_store_req(
            thread,
            ReqMeta(
                req_id="req-a",
                token_len_chunk=48,
                block_ids=([1, 2, 3], [3, 2, 1]),
                block_hashes=_hashes(b"a0", b"a1", b"a2"),
                can_save=True,
            ),
        )

        prepare0.assert_called_once_with([(0, 16), (32, 48)], [1, 2, 3], [0, 0])
        prepare1.assert_called_once_with([(16, 32), (32, 48)], [3, 2, 1], [0, 0])

        keys, addrs, sizes, _ = store.batch_put_from_multi_buffers.call_args.args
        assert [key.rsplit("@", 1)[-1] for key in keys] == [
            "6130",
            "6132",
            "6131",
            "6132",
        ]
        assert addrs == [
            [_ADDR0 + 256],
            [_ADDR0 + 3 * 256],
            [_ADDR1 + 2 * 512],
            [_ADDR1 + 512],
        ]
        assert sizes == [[256], [256], [512], [512]]


def test_store_sending_thread_only_skips_on_no_available_handle():
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.side_effect = [
        [-500, -500],
        [256, 256],
    ]
    thread = _make_store_sending_thread(store)

    _run_store_req(thread, _make_store_req("req-a", [b"a0", b"a1"]))

    assert thread._store_pressure_active is False
    assert "req-a" not in thread._skip_store_requests
    assert store.batch_put_from_multi_buffers.call_count == 1

    _run_store_req(thread, _make_store_req("req-a", [b"a2", b"a3"]))

    assert store.batch_put_from_multi_buffers.call_count == 2


@pytest.mark.parametrize(
    "failing_call", ["batch_is_exist", "batch_put_from_multi_buffers"]
)
def test_store_sending_thread_reports_job_when_store_raises(failing_call):
    # A store that blows up must still report its job, or the scheduler keeps
    # the job's GPU block references for the rest of the run.
    store = MagicMock()
    store.batch_is_exist.return_value = [0, 0]
    getattr(store, failing_call).side_effect = RuntimeError("mooncake down")
    thread = _make_store_sending_thread(store)
    req = _make_store_req("req-a", [b"a0", b"a1"])

    with contextlib.suppress(RuntimeError):
        _run_store_req(thread, req)

    assert thread.take_completed_saves() == {req.store_job_id: 1}


@pytest.mark.parametrize("boundary_save", [False, True])
@pytest.mark.parametrize(
    ("results", "status"),
    [([-900, -900], "error"), ([-901, -901], "error"), ([0, -900], "partial_failure")],
)
def test_failed_existence_check_skips_put_and_completes_save(
    boundary_save: bool, results: list[int], status: str
) -> None:
    store = MagicMock()
    store.batch_is_exist.return_value = results
    stats = MooncakeStoreConnectorStats()
    thread = _make_store_sending_thread(store, record_operation=stats.record_operation)
    req = _make_store_req("failed-exists", [b"a0", b"a1"])
    if boundary_save:
        req.token_len_chunk = 0
        req.boundary_puts = [BoundaryPut(0, 1, 16), BoundaryPut(0, 2, 32)]

    _run_store_req(thread, req)

    assert store.batch_put_from_multi_buffers.call_count == 0
    assert thread.take_completed_saves() == {req.store_job_id: 1}
    assert stats.reduce()["save_exists_failed_keys"] == sum(r < 0 for r in results)
    assert stats.data["save_exists"][0]["status"] == status


@pytest.mark.parametrize("results", [[-900, -900], [-901, -901], [-1401, -1401], []])
def test_failed_put_still_completes_save(results: list[int]) -> None:
    store = MagicMock()
    store.batch_is_exist.return_value = [0, 0]
    store.batch_put_from_multi_buffers.return_value = results
    stats = MooncakeStoreConnectorStats()
    thread = _make_store_sending_thread(store, record_operation=stats.record_operation)
    req = _make_store_req("failed-put", [b"a0", b"a1"])

    _run_store_req(thread, req)

    assert store.batch_put_from_multi_buffers.call_count == 1
    assert thread.take_completed_saves() == {req.store_job_id: 1}
    assert stats.reduce()["save_put_failed_keys"] == 2
    assert stats.data["save_put"][0]["status"] != "ok"
    assert thread._saved_offset.get(req.req_id, 0) == 0


def test_store_sending_thread_reports_job_when_the_preamble_raises():
    # The report has to survive a failure before the first store call too, so
    # every dequeue leaves through the same exit.
    thread = _make_store_sending_thread(MagicMock())
    req = _make_store_req("req-a", [b"a0", b"a1"])
    req.token_len_chunk = None

    with contextlib.suppress(TypeError):
        _run_store_req(thread, req)

    assert thread.take_completed_saves() == {req.store_job_id: 1}
    assert isinstance(thread.request_queue, _TestRequestQueue)
    thread.request_queue.task_done_mock.assert_called_once()


def test_stale_store_job_cannot_touch_a_reused_request_id():
    # A preempted request resumes under its original id, so a job left over from
    # the retired generation carries a req_id that now belongs to a live one.
    thread = _make_store_sending_thread(MagicMock())
    stale = _make_store_req("req-a", [b"a0", b"a1"])
    stale.store_job_id = 1
    thread.add_request(stale)
    thread._record_saved_offset(stale, 32)
    thread.delete_finished_stored_request("req-a")

    live = _make_store_req("req-a", [b"a0", b"a1"])
    live.store_job_id = 2
    thread.add_request(live)
    thread._retry_token_ids["req-a"] = (32, list(range(32, 64)))

    thread.finish_store_job(stale)
    thread._record_saved_offset(stale, 64)
    thread._mark_request_skipped_for_pressure(stale)
    thread._update_retry_token_ids(stale, False, 0, list(range(32)))
    thread._update_retry_token_ids(stale, True, 0, None)

    assert thread.is_live_store_job(live)
    assert not thread.is_live_store_job(stale)
    assert thread._saved_offset.get("req-a") is None
    assert "req-a" not in thread._skip_store_requests
    assert thread._get_retry_token_ids(stale) is None
    assert thread._get_retry_token_ids(live) == (32, list(range(32, 64)))


def test_wait_for_save_retires_preempted_attempt_before_queueing():
    w = _make_bare_worker()
    w.kv_send_thread = _make_store_sending_thread(MagicMock())
    stale = _make_store_req("req-a", [b"a0", b"a1"])
    stale.store_job_id = 1
    w.kv_send_thread.add_request(stale)
    live = _make_store_req("req-a", [b"a0", b"a1"])
    live.store_job_id = 2
    meta = mooncake_store_worker.MooncakeStoreConnectorMetadata(set(), {"req-a"})
    meta.add_request(live)

    with patch.object(torch.cuda, "Event"):
        w.wait_for_save(meta)
    w.get_finished(set(), meta)

    assert w.kv_send_thread.is_live_store_job(live)
    assert not w.kv_send_thread.is_live_store_job(stale)


def test_polls_keep_requests_whose_saves_are_not_queued_yet():
    w = _make_bare_worker()
    w.kv_send_thread = _make_store_sending_thread(MagicMock())
    w.kv_recv_threads = []
    req = _make_store_req("req-a", [b"a0", b"a1"])
    meta = mooncake_store_worker.MooncakeStoreConnectorMetadata(set(), set())
    meta.add_request(req)
    w.kv_send_thread.stored_requests["req-a"] = set()
    w.get_transfer_results({"req-a"}, meta)
    assert w.finished_store_req == {"req-a"}

    w.get_transfer_results(set(), None)
    assert w.finished_store_req == {"req-a"}
    assert "req-a" in w.kv_send_thread.stored_requests


def test_store_recving_thread_reports_failed_block_ids():
    store = MagicMock()
    store.batch_get_into_multi_buffers.return_value = [256, -5, -7]
    thread = _make_store_recving_thread(store)

    thread._handle_request(
        _make_load_req(
            "req-a",
            [b"a0", b"a1", b"a2"],
            token_len=48,
        )
    )

    assert thread.get_and_clear_finished_requests() == {"req-a"}
    assert thread.get_and_clear_block_ids_with_load_errors() == {1, 2}
    assert thread.get_and_clear_block_ids_with_load_errors() == set()


def test_store_recving_thread_reports_failed_block_ids_after_rotation():
    store = MagicMock()
    store.batch_get_into_multi_buffers.return_value = [256, -5, 256]
    thread = _make_store_recving_thread(store, tp_rank=1)

    thread._handle_request(
        _make_load_req(
            "req-a",
            [b"a0", b"a1", b"a2"],
            token_len=48,
        )
    )

    assert thread.get_and_clear_block_ids_with_load_errors() == {2}


def test_store_recving_thread_reports_all_attempted_blocks_on_exception():
    store = MagicMock()
    store.batch_get_into_multi_buffers.side_effect = RuntimeError("boom")
    thread = _make_store_recving_thread(store)

    thread._handle_request(
        _make_load_req(
            "req-a",
            [b"a0", b"a1", b"a2"],
            token_len=48,
        )
    )

    assert thread.get_and_clear_finished_requests() == {"req-a"}
    assert thread.get_and_clear_block_ids_with_load_errors() == {0, 1, 2}


@pytest.mark.parametrize("load_ok", [True, False])
def test_store_recving_thread_reports_only_successful_loads_early(monkeypatch, load_ok):
    """A failed load keeps only its step-output report, which carries the
    failure."""
    with _load_done_configs(monkeypatch, num_ranks=1) as configs:
        listener = LoadDoneListener(configs[0], num_workers=1)
        notifier = LoadDoneNotifier(configs[0])
        store = MagicMock()
        store.batch_get_into_multi_buffers.return_value = [256, 256 if load_ok else -5]
        thread = _make_store_recving_thread(store, load_done=notifier)
        req = _make_load_req("req-a", [b"a0", b"a1"], token_len=32)
        req.load_seq = listener.expect("req-a")
        thread._handle_request(req)
        notifier.notify("req-b", listener.expect("req-b"))

        done = _poll_load_done(listener, "req-b")
        assert ("req-a" in done) is load_ok
        assert thread.get_and_clear_finished_requests() == {"req-a"}


@pytest.mark.parametrize("time_fence_waits", [False, True])
def test_store_recving_thread_records_load_fence_wait(time_fence_waits):
    """With start_loads_early each load records how long it waited for its step
    fence; without, it only waits."""
    store = MagicMock()
    store.batch_get_into_multi_buffers.return_value = [256, 256]
    thread = _make_store_recving_thread(store, time_fence_waits=time_fence_waits)
    recorder = MagicMock()
    thread._record_operation_cb = recorder
    fence = MagicMock()
    req = _make_load_req("req-a", [b"a0", b"a1"], token_len=32)
    req.current_event = fence

    thread._handle_request(req)

    fence.synchronize.assert_called_once_with()
    operations = [c.kwargs["operation"] for c in recorder.call_args_list]
    assert operations.count("load_fence") == int(time_fence_waits)
    if time_fence_waits:
        fence_call = recorder.call_args_list[operations.index("load_fence")]
        assert fence_call.kwargs["num_keys"] == 0
        assert fence_call.kwargs["duration_seconds"] >= 0
    assert thread.get_and_clear_finished_requests() == {"req-a"}


def _loads_early_config(
    *, max_concurrent_batches: int = 2, pipeline_parallel_size: int = 1
) -> SimpleNamespace:
    return SimpleNamespace(
        max_concurrent_batches=max_concurrent_batches,
        parallel_config=SimpleNamespace(pipeline_parallel_size=pipeline_parallel_size),
    )


@pytest.mark.parametrize(
    ("extra_config", "kv_role", "config", "on"),
    [
        ({}, "kv_both", _loads_early_config(), False),
        ({"start_loads_early": True}, "kv_both", _loads_early_config(), True),
        ({"start_loads_early": True}, "kv_consumer", _loads_early_config(), True),
        (
            {"start_loads_early": True},
            "kv_both",
            _loads_early_config(max_concurrent_batches=5, pipeline_parallel_size=4),
            True,
        ),
        # No deferred frees, or no overlapping batches.
        ({"start_loads_early": True}, "kv_producer", _loads_early_config(), False),
        (
            {"start_loads_early": True},
            "kv_both",
            _loads_early_config(max_concurrent_batches=1),
            False,
        ),
        (
            {"start_loads_early": True, "load_async": False},
            "kv_both",
            _loads_early_config(),
            False,
        ),
    ],
)
def test_starts_loads_early(extra_config, kv_role, config, on):
    assert starts_loads_early(config, kv_role, extra_config) is on


@pytest.mark.parametrize(("pp", "sends"), [(1, False), (4, True)])
def test_loads_sent_at_schedule_with_pipeline_parallelism(pp, sends):
    config = _loads_early_config(pipeline_parallel_size=pp)
    assert sends_loads_at_schedule(config) is sends


@pytest.mark.parametrize(
    ("extra_config", "early"),
    [
        ({}, False),
        ({"report_loads_early": True}, True),
        ({"start_loads_early": True}, True),
        ({"start_loads_early": True, "load_async": False}, False),
    ],
)
def test_start_loads_early_implies_early_reports(extra_config, early):
    assert reports_loads_early(extra_config) is early


def _queued_fences(worker, fences: list[object]) -> list[object]:
    """Run one step per fence, each with one load; the fence each load got."""
    got = []
    for step, fence in enumerate(fences):
        req = _make_load_req(f"req-{step}", [b"h0", b"h1"], token_len=32)
        meta = mooncake_store_worker.MooncakeStoreConnectorMetadata(set(), set())
        meta.add_request(req)
        with patch.object(
            mooncake_store_worker.step_fence, "current_event", return_value=fence
        ):
            worker.start_load_kv(meta)
        assert worker.store_service.load_queue.get_nowait() is req
        got.append(req.current_event)
    return got


def test_start_load_kv_fences_on_own_step_by_default():
    w = _make_bare_worker()
    fences = [object() for _ in range(3)]

    assert _queued_fences(w, fences) == fences


def test_start_load_kv_takes_no_fence_without_loads_by_default():
    """Without start_loads_early a step only takes a fence for its loads."""
    w = _make_bare_worker()
    empty = mooncake_store_worker.MooncakeStoreConnectorMetadata(set(), set())
    with patch.object(mooncake_store_worker.step_fence, "current_event") as current:
        w.start_load_kv(empty)

    current.assert_not_called()


def _early_worker() -> mooncake_store_worker.MooncakeStoreWorker:
    w = _make_bare_worker()
    w._early_loads = EarlyLoadStarter(None, w._queue_load, listen=False)
    return w


def _record_steps(worker, fences: dict[int, object]) -> None:
    """Run the pre-forward of one step per (sequence number, fence)."""
    for step_seq, fence in fences.items():
        meta = mooncake_store_worker.MooncakeStoreConnectorMetadata(set(), set())
        meta.step_seq = step_seq
        with patch.object(
            mooncake_store_worker.step_fence, "current_event", return_value=fence
        ):
            worker.record_step(meta)


def _start_one_load(
    worker,
    *,
    fence_step_seq: int | None,
    current: object = None,
    req_id: str = "req-a",
    load_seq: int | None = None,
):
    """Start a step's loads (one load); the queued load, if any."""
    req = _make_load_req(req_id, [b"h0", b"h1"], token_len=32)
    req.load_seq = load_seq
    req.fence_step_seq = fence_step_seq
    meta = mooncake_store_worker.MooncakeStoreConnectorMetadata(set(), set())
    meta.add_request(req)
    with patch.object(
        mooncake_store_worker.step_fence, "current_event", return_value=current
    ):
        worker.start_load_kv(meta)
    queue_ = worker.store_service.load_queue
    return None if queue_.empty() else queue_.get_nowait()


@pytest.mark.parametrize(
    ("fence_step_seq", "expected"),
    [
        # In flight when the load's step was scheduled: that step's fence.
        (3, "f3"),
        # Nothing else in flight: the load's own step's.
        (5, "f5"),
        # No longer kept: the oldest later one, which also covers it.
        (1, "f2"),
        # A step yet to run (a step without tokens, nothing in flight), or no
        # fence step: the current step's fence.
        (6, "current"),
        (None, "current"),
    ],
)
def test_start_loads_early_fences_on_oldest_unprocessed_step(fence_step_seq, expected):
    w = _early_worker()
    w._early_loads._MAX_STEPS = 4
    _record_steps(w, {seq: f"f{seq}" for seq in range(1, 6)})

    req = _start_one_load(w, fence_step_seq=fence_step_seq, current="current")

    assert req is not None
    assert req.current_event == expected
    assert req.load_spec.token_len == req.load_spec.kvpool_cached_tokens


def test_start_loads_early_records_only_steps_with_tokens():
    w = _early_worker()
    _record_steps(w, {1: "f1"})
    empty = mooncake_store_worker.MooncakeStoreConnectorMetadata(set(), set())
    with patch.object(
        mooncake_store_worker.step_fence, "current_event", return_value="later"
    ):
        w.record_step(empty)

    assert _start_one_load(w, fence_step_seq=1).current_event == "f1"


def test_start_loads_early_starts_each_load_once():
    """A load the load-start channel started is skipped by its step metadata,
    and the other way round; a later load of the request is a new one."""
    w = _early_worker()
    _record_steps(w, {1: "f1"})
    started_early = _make_load_req("req-a", [b"h0", b"h1"], token_len=32)
    started_early.load_seq = 7
    assert w._early_loads.claim(started_early)

    assert _start_one_load(w, fence_step_seq=1, load_seq=7) is None
    assert _start_one_load(w, fence_step_seq=1, load_seq=8).load_seq == 8

    started_by_step = _make_load_req("req-a", [b"h0", b"h1"], token_len=32)
    started_by_step.load_seq = 8
    assert not w._early_loads.claim(started_by_step)


def test_load_start_channel_starts_loads_once_fence_recorded(monkeypatch):
    """With pipeline parallelism the scheduler sends a step's loads as it builds
    the step; a worker starts them once it has recorded their fence step."""
    with _load_done_configs(monkeypatch, num_ranks=1) as configs:
        publisher = LoadStartPublisher(configs[0])
        started: queue.Queue = queue.Queue()
        leads: queue.Queue = queue.Queue()
        starter = EarlyLoadStarter(
            configs[0],
            lambda req, fence: started.put((req.req_id, fence)),
            listen=True,
            record_lead=leads.put,
        )
        try:
            recorder = _early_worker()
            recorder._early_loads = starter
            _record_steps(recorder, {1: "f1"})
            # Wait for the subscription to reach the publisher.
            deadline = time.monotonic() + 5.0
            while leads.empty() and time.monotonic() < deadline:
                publisher.publish(1, [])
                time.sleep(0.05)
            assert not leads.empty()

            req = _make_load_req("req-a", [b"h0", b"h1"], token_len=32)
            req.load_seq = 0
            publisher.publish(3, [req])
            time.sleep(0.2)
            _record_steps(recorder, {2: "f2"})
            time.sleep(0.2)
            assert started.empty()

            _record_steps(recorder, {3: "f3"})
            assert started.get(timeout=5.0) == ("req-a", "f3")
            # The step metadata does not start it again.
            assert not starter.claim(req)
        finally:
            starter.close()
            publisher.close()


def test_store_recving_thread_finishes_when_group_masks_select_no_keys(monkeypatch):
    store = MagicMock()
    thread = _make_store_recving_thread(store)
    monkeypatch.setattr(thread.coord, "load_mask", MagicMock(return_value=[[False]]))

    thread._handle_request(
        _make_load_req(
            "req-a",
            [b"a0"],
            token_len=16,
        )
    )

    assert thread.get_and_clear_finished_requests() == {"req-a"}
    assert thread.get_and_clear_block_ids_with_load_errors() == set()
    store.batch_get_into_multi_buffers.assert_not_called()


def test_store_worker_get_block_ids_with_load_errors_delegates_to_recv_thread():
    recv_thread = MagicMock()
    recv_thread.get_and_clear_block_ids_with_load_errors.return_value = {3, 4}
    w = _make_bare_worker()
    w.kv_recv_threads = [recv_thread]

    assert w.get_block_ids_with_load_errors() == {3, 4}
    recv_thread.get_and_clear_block_ids_with_load_errors.assert_called_once_with()


def test_store_sending_thread_passes_replicate_config_when_preferred_segment_set():
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.return_value = [256, 256]
    replicate_config = SimpleNamespace(preferred_segment="10.0.0.7:50053")
    thread = _make_store_sending_thread(store, replicate_config=replicate_config)

    _run_store_req(thread, _make_store_req("req-a", [b"a0", b"a1"]))

    assert store.batch_put_from_multi_buffers.call_count == 1
    call_args = store.batch_put_from_multi_buffers.call_args.args
    assert len(call_args) == 4
    assert call_args[3] is replicate_config


def test_store_sending_thread_passes_default_replicate_config_when_no_preferred_segment():  # noqa: E501
    """Without a preferred_segment the SendingThread still forwards a
    (default-constructed) ReplicateConfig so the C++ side always sees a
    well-defined config object."""
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.return_value = [256, 256]
    replicate_config = SimpleNamespace()
    thread = _make_store_sending_thread(store, replicate_config=replicate_config)

    _run_store_req(thread, _make_store_req("req-a", [b"a0", b"a1"]))

    assert store.batch_put_from_multi_buffers.call_count == 1
    call_args = store.batch_put_from_multi_buffers.call_args.args
    assert len(call_args) == 4
    assert call_args[3] is replicate_config


def test_group_id_detection_uses_class_attribute_without_instantiating():
    class ReplicateConfigWithClassGroupIdsAndRequiredInit:
        group_ids = None

        def __init__(self, required):
            self.group_ids = required

    assert worker._replicate_config_supports_group_ids(
        ReplicateConfigWithClassGroupIdsAndRequiredInit,
        object(),
    )


def test_group_id_detection_uses_instance_attribute_when_class_lacks_attribute():
    class ReplicateConfigWithInstanceGroupIds:
        def __init__(self) -> None:
            self.group_ids = None

    replicate_config = ReplicateConfigWithInstanceGroupIds()

    assert worker._replicate_config_supports_group_ids(
        ReplicateConfigWithInstanceGroupIds,
        replicate_config,
    )


def test_group_id_detection_rejects_old_replicate_config():
    class ReplicateConfigWithoutGroupIds:
        __slots__ = ()

    assert not worker._replicate_config_supports_group_ids(
        ReplicateConfigWithoutGroupIds,
        ReplicateConfigWithoutGroupIds(),
    )


def test_store_sending_thread_sets_group_ids_when_enabled():
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.return_value = [256, 256]
    replicate_config = SimpleNamespace(group_ids=None)
    thread = _make_store_sending_thread(
        store,
        replicate_config=replicate_config,
        enable_group_semantics=True,
        supports_group_ids=True,
    )

    _run_store_req(thread, _make_store_req("req-a", [b"a0", b"a1"]))

    assert store.batch_put_from_multi_buffers.call_count == 1
    keys, _addrs, _sizes, config = store.batch_put_from_multi_buffers.call_args.args
    assert config is replicate_config
    assert config.group_ids == [
        "vllm-mooncake-store:test-model@6130",
        "vllm-mooncake-store:test-model@6131",
    ]
    assert len(config.group_ids) == len(keys)


def test_store_sending_thread_leaves_group_ids_unchanged_when_flag_disabled():
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.return_value = [256, 256]
    replicate_config = SimpleNamespace(group_ids=["existing"])
    thread = _make_store_sending_thread(
        store,
        replicate_config=replicate_config,
        enable_group_semantics=False,
        supports_group_ids=True,
    )

    _run_store_req(thread, _make_store_req("req-a", [b"a0", b"a1"]))

    assert store.batch_put_from_multi_buffers.call_count == 1
    assert store.batch_put_from_multi_buffers.call_args.args[3] is replicate_config
    assert replicate_config.group_ids == ["existing"]


def test_store_sending_thread_leaves_group_ids_unchanged_when_unsupported():
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.return_value = [256, 256]
    replicate_config = SimpleNamespace(group_ids=["existing"])
    thread = _make_store_sending_thread(
        store,
        replicate_config=replicate_config,
        enable_group_semantics=True,
        supports_group_ids=False,
    )

    _run_store_req(thread, _make_store_req("req-a", [b"a0", b"a1"]))

    assert store.batch_put_from_multi_buffers.call_count == 1
    assert store.batch_put_from_multi_buffers.call_args.args[3] is replicate_config
    assert replicate_config.group_ids == ["existing"]


def test_mooncake_group_id_uses_logical_chunk_and_excludes_physical_ranks():
    group_id = worker._make_mooncake_group_id(
        KeyMetadata(
            "test-model",
            tp_rank=3,
            pcp_rank=5,
            dcp_rank=7,
            layer_range=(4, 11),
            group_id=13,
        ),
        "abcdef",
    )

    assert group_id == "vllm-mooncake-store:test-model@abcdef"
    assert "tp_rank" not in group_id
    assert "layers" not in group_id
    assert "pcp" not in group_id
    assert "dcp" not in group_id
    assert "group:" not in group_id


def test_mooncake_group_id_uses_cache_prefix_namespace():
    metadata_a = KeyMetadata("test-model", 0, 0, 0, (0, 2), cache_prefix="deployment-a")
    metadata_b = KeyMetadata("test-model", 0, 0, 0, (0, 2), cache_prefix="deployment-b")

    group_id_a = worker._make_mooncake_group_id(metadata_a, "abcdef")
    group_id_b = worker._make_mooncake_group_id(metadata_b, "abcdef")

    assert group_id_a == "vllm-mooncake-store:deployment-a@test-model@abcdef"
    assert group_id_b == "vllm-mooncake-store:deployment-b@test-model@abcdef"
    assert group_id_a != group_id_b


def test_store_sending_thread_group_id_excludes_physical_sharding():
    store = MagicMock()
    store.batch_is_exist.return_value = [0, 0]
    store.batch_put_from_multi_buffers.return_value = [256, 256]
    replicate_config = SimpleNamespace(group_ids=None)
    db = _rank_local_db(
        KeyMetadata(
            "test-model",
            tp_rank=2,
            pcp_rank=0,
            dcp_rank=0,
            layer_range=(0, 2),
            group_id=0,
        ),
        chunk_size=16,
    )
    thread = _make_store_sending_thread(
        store,
        token_databases=[db],
        tp_rank=2,
        replicate_config=replicate_config,
        enable_group_semantics=True,
        supports_group_ids=True,
    )

    _run_store_req(thread, _make_store_req("req-a", [b"a0", b"a1"]))

    keys, _addrs, _sizes, config = store.batch_put_from_multi_buffers.call_args.args
    assert keys == [
        "test-model@tp_rank:2@pcp0@dcp0@layers:0-2@group:0@6130",
        "test-model@tp_rank:2@pcp0@dcp0@layers:0-2@group:0@6131",
    ]
    assert config.group_ids == [
        "vllm-mooncake-store:test-model@6130",
        "vllm-mooncake-store:test-model@6131",
    ]


def test_store_sending_thread_multiple_segments_share_logical_group_id():
    store = MagicMock()
    store.batch_is_exist.return_value = [0, 0]
    store.batch_put_from_multi_buffers.return_value = [512, 512]
    replicate_config = SimpleNamespace(group_ids=None)
    db = _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2)), chunk_size=16, buffers=(0, 1)
    )
    thread = _make_store_sending_thread(
        store,
        token_databases=[db],
        replicate_config=replicate_config,
        enable_group_semantics=True,
        supports_group_ids=True,
    )

    _run_store_req(thread, _make_store_req("req-a", [b"a0", b"a1"]))

    keys, addrs, sizes, config = store.batch_put_from_multi_buffers.call_args.args
    assert keys == [
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6130",
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6131",
    ]
    assert addrs == [
        [_ADDR0 + 256, _ADDR1 + 256],
        [_ADDR0 + 2 * 256, _ADDR1 + 2 * 256],
    ]
    assert sizes == [[256, 256], [256, 256]]
    assert config.group_ids == [
        "vllm-mooncake-store:test-model@6130",
        "vllm-mooncake-store:test-model@6131",
    ]


def test_store_sending_thread_group_ids_share_across_kv_cache_groups():
    from vllm.v1.kv_cache_interface import AttentionSpec

    store = MagicMock()
    store.batch_is_exist.return_value = [0, 0, 0, 0]
    store.batch_put_from_multi_buffers.return_value = [256, 256, 256, 256]
    replicate_config = SimpleNamespace(group_ids=None)
    spec = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    coord = mooncake_store_worker.MooncakeStoreCoordinator(
        [
            make_kv_cache_group(["layer0"], spec),
            make_kv_cache_group(["layer1"], spec),
        ],
        scheduler_block_size=16,
        hash_block_size=16,
    )
    token_databases = []
    for group_id, buffer in enumerate([0, 2]):
        db = _rank_local_db(
            KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=group_id),
            chunk_size=16,
            buffers=(buffer,),
        )
        token_databases.append(db)
    thread = _make_store_sending_thread(
        store,
        coord=coord,
        token_databases=token_databases,
        replicate_config=replicate_config,
        enable_group_semantics=True,
        supports_group_ids=True,
    )

    _run_store_req(thread, _make_multi_group_store_req("req-a", [b"a0", b"a1"]))

    keys, addrs, sizes, config = store.batch_put_from_multi_buffers.call_args.args
    assert keys == [
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6130",
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6131",
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:1@6130",
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:1@6131",
    ]
    assert addrs == [
        [_ADDR0 + 256],
        [_ADDR0 + 2 * 256],
        [_ADDR2 + 3 * 256],
        [_ADDR2 + 4 * 256],
    ]
    assert sizes == [[256], [256], [256], [256]]
    # Different vLLM KV cache groups for the same prefix chunk share the
    # same Mooncake lifecycle group id.
    assert config.group_ids == [
        "vllm-mooncake-store:test-model@6130",
        "vllm-mooncake-store:test-model@6131",
        "vllm-mooncake-store:test-model@6130",
        "vllm-mooncake-store:test-model@6131",
    ]
    assert config.group_ids[0] == config.group_ids[2]
    assert config.group_ids[1] == config.group_ids[3]


@pytest.mark.parametrize(
    ("num_admitted_tokens", "drafter_keys"),
    [(0, ["6130", "6131"]), (16, ["6131"]), (20, [])],
)
def test_store_skips_drafter_blocks_a_sub_block_hit_left_partly_unwritten(
    num_admitted_tokens, drafter_keys
):
    """A DFlash/DSpark drafter hit inside a block backs that block fresh, so
    the store keeps only the drafter blocks the request wrote in full."""
    from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager
    from vllm.v1.kv_cache_interface import AttentionSpec

    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.side_effect = lambda keys, *_: [256] * len(keys)
    spec = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    coord = mooncake_store_worker.MooncakeStoreCoordinator(
        [
            make_kv_cache_group(["layer0"], spec),
            make_kv_cache_group(
                ["drafter"],
                DFlashSlidingWindowManager.layer_config(
                    spec, sliding_window=8, num_speculative_tokens=2
                ),
            ),
        ],
        scheduler_block_size=16,
        hash_block_size=16,
    )
    token_databases = []
    for group_id in range(2):
        db = _rank_local_db(
            KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=group_id),
            chunk_size=16,
            buffers=(group_id,),
        )
        token_databases.append(db)
    thread = _make_store_sending_thread(
        store, coord=coord, token_databases=token_databases
    )
    req_meta = _make_multi_group_store_req("req-a", [b"a0", b"a1"])
    req_meta.first_storable_blocks = tuple(
        coord.first_storable_block(group_id, num_admitted_tokens)
        for group_id in range(2)
    )

    _run_store_req(thread, req_meta)

    keys = store.batch_put_from_multi_buffers.call_args.args[0]
    assert [k[-4:] for k in keys if "@group:0@" in k] == ["6130", "6131"]
    assert [k[-4:] for k in keys if "@group:1@" in k] == drafter_keys


def test_store_sending_thread_group_ids_follow_missing_key_filter():
    store = MagicMock()
    store.batch_is_exist.return_value = [1, 0]
    store.batch_put_from_multi_buffers.return_value = [256]
    replicate_config = SimpleNamespace(group_ids=None)
    thread = _make_store_sending_thread(
        store,
        replicate_config=replicate_config,
        enable_group_semantics=True,
        supports_group_ids=True,
    )

    _run_store_req(thread, _make_store_req("req-a", [b"a0", b"a1"]))

    keys, _addrs, _sizes, config = store.batch_put_from_multi_buffers.call_args.args
    assert keys == ["test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6131"]
    assert config.group_ids == ["vllm-mooncake-store:test-model@6131"]


def test_estimate_disk_offload_staging_bytes_sums_multi_segment_sizes():
    assert worker._estimate_disk_offload_staging_bytes([256, 512]) == 12288


def test_recv_thread_uses_single_batch_when_no_disk_offload_budget(monkeypatch):
    monkeypatch.delenv("VLLM_MOONCAKE_STORE_TIER_LOG", raising=False)
    store = MagicMock()
    store.batch_get_into_multi_buffers.return_value = [256, 256, 256]
    thread = _make_store_recving_thread(store, disk_offload_buffer_budget_bytes=None)

    req = _make_load_req(
        "req-a",
        [b"a0", b"a1", b"a2"],
        token_len=48,
    )

    thread._handle_request(req)

    assert store.batch_get_into_multi_buffers.call_count == 1
    keys, addrs, sizes = store.batch_get_into_multi_buffers.call_args.args
    assert keys == [
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6130",
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6131",
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6132",
    ]
    assert sizes == [[256], [256], [256]]
    store.batch_get_replica_desc.assert_not_called()


def test_recv_thread_keys_chunk_by_lookup_selected_boundary():
    store = MagicMock()
    store.batch_get_into_multi_buffers.return_value = [256, 256]
    thread = _make_store_recving_thread(store)

    # 32-token hit over 16-token chunks: chunk 1 would default to the hash at
    # the 32-token boundary (a1); the lookup matched the 48-token one (a2).
    req = _make_load_req(
        "req-a",
        [b"a0", b"a1", b"a2"],
        token_len=32,
        tail_key_boundaries=(TailKeyBoundary(group_id=0, num_tokens=48),),
    )

    thread._handle_request(req)

    keys = store.batch_get_into_multi_buffers.call_args.args[0]
    assert keys == [
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6130",
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6132",
    ]


def test_recv_thread_logs_tier_summary_when_enabled(monkeypatch, caplog_vllm):
    monkeypatch.setenv("VLLM_MOONCAKE_STORE_TIER_LOG", "1")
    caplog_vllm.set_level(logging.INFO, logger=worker.logger.name)

    store = MagicMock()
    store.batch_get_into_multi_buffers.return_value = [256, 256, -10]
    thread = _make_store_recving_thread(store, disk_offload_buffer_budget_bytes=None)

    req = _make_load_req(
        "req-a",
        [b"a0", b"a1", b"a2"],
        token_len=48,
    )
    expected_keys = [
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6130",
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6131",
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6132",
    ]
    store.batch_get_replica_desc.return_value = {
        expected_keys[0]: [_ReplicaDesc("memory")],
        expected_keys[1]: [_ReplicaDesc("disk")],
        expected_keys[2]: [],
    }

    thread._handle_request(req)

    assert store.batch_get_replica_desc.call_args.args == (expected_keys,)
    assert store.method_calls[0][0] == "batch_get_replica_desc"
    assert store.method_calls[1][0] == "batch_get_into_multi_buffers"

    messages = [record.getMessage() for record in caplog_vllm.records]
    assert any(
        "Mooncake load tier summary" in message
        and "req_id=req-a" in message
        and "batch_keys=3" in message
        and "memory_keys=1" in message
        and "disk_keys=1" in message
        and "unknown_keys=1" in message
        and "success_keys=2" in message
        and "failed_keys=1" in message
        and "bytes_by_tier={'memory': 256, 'disk': 256, 'unknown': 0}" in message
        for message in messages
    )


def test_recv_thread_records_partial_failure_metrics(monkeypatch):
    monkeypatch.delenv("VLLM_MOONCAKE_STORE_TIER_LOG", raising=False)
    store = MagicMock()
    store.batch_get_into_multi_buffers.return_value = [256, -10]
    thread = _make_store_recving_thread(store, disk_offload_buffer_budget_bytes=None)
    stats = MooncakeStoreConnectorStats()
    thread._record_operation_cb = stats.record_operation

    req = _make_load_req(
        "req-a",
        [b"a0", b"a1"],
        token_len=32,
    )

    thread._handle_request(req)

    assert len(stats.data["load_get"]) == 1
    assert stats.data["load_get"][0]["num_keys"] == 2
    assert stats.data["load_get"][0]["num_bytes"] == 512
    assert stats.data["load_get"][0]["status"] == "partial_failure"
    assert stats.data["load_get"][0]["num_failed_keys"] == 1


def test_recv_thread_uses_ratio_scaled_budget_for_first_pass_split():
    store = MagicMock()
    store.batch_get_into_multi_buffers.side_effect = [
        [256],
        [256],
    ]
    thread = _make_store_recving_thread(
        store,
        disk_offload_buffer_budget_bytes=2 * _DISK_OFFLOAD_SINGLE_KEY_BYTES,
    )

    req = _make_load_req(
        "req-a",
        [b"a0", b"a1"],
        token_len=32,
    )

    thread._handle_request(req)

    assert store.batch_get_into_multi_buffers.call_count == 2
    first_keys = store.batch_get_into_multi_buffers.call_args_list[0].args[0]
    second_keys = store.batch_get_into_multi_buffers.call_args_list[1].args[0]
    assert first_keys == [
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6130",
    ]
    assert second_keys == [
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6131",
    ]


def test_recv_thread_splits_disk_offload_loads_by_budget():
    store = MagicMock()
    store.batch_get_into_multi_buffers.side_effect = [
        [256, 256],
        [256],
    ]
    thread = _make_store_recving_thread(
        store,
        disk_offload_buffer_budget_bytes=_DISK_OFFLOAD_BUDGET_FOR_SPLIT,
    )

    req = _make_load_req(
        "req-a",
        [b"a0", b"a1", b"a2"],
        token_len=48,
    )

    thread._handle_request(req)

    assert store.batch_get_into_multi_buffers.call_count == 2

    first_keys = store.batch_get_into_multi_buffers.call_args_list[0].args[0]
    second_keys = store.batch_get_into_multi_buffers.call_args_list[1].args[0]
    first_addrs = store.batch_get_into_multi_buffers.call_args_list[0].args[1]
    second_addrs = store.batch_get_into_multi_buffers.call_args_list[1].args[1]
    first_sizes = store.batch_get_into_multi_buffers.call_args_list[0].args[2]
    second_sizes = store.batch_get_into_multi_buffers.call_args_list[1].args[2]
    assert first_keys == [
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6130",
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6131",
    ]
    assert second_keys == [
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6132",
    ]
    assert first_addrs == [[_ADDR0], [_ADDR0 + 256]]
    assert second_addrs == [[_ADDR0 + 2 * 256]]
    assert first_sizes == [[256], [256]]
    assert second_sizes == [[256]]


def test_recv_thread_stops_after_first_failing_disk_offload_sub_batch():
    store = MagicMock()
    store.batch_get_into_multi_buffers.return_value = [-10, -10]
    thread = _make_store_recving_thread(
        store,
        disk_offload_buffer_budget_bytes=_DISK_OFFLOAD_BUDGET_FOR_SPLIT,
    )

    req = _make_load_req(
        "req-a",
        [b"a0", b"a1", b"a2"],
        token_len=48,
    )

    thread._handle_request(req)

    assert store.batch_get_into_multi_buffers.call_count == 1
    assert thread.get_and_clear_block_ids_with_load_errors() == {0, 1, 2}


def test_recv_thread_skips_split_when_budget_holds_all_keys():
    """PR-36 removed the count-based split trigger; with budget for 3 keys,
    all three should be requested in a single call."""
    store = MagicMock()
    store.batch_get_into_multi_buffers.return_value = [256, 256, 256]
    thread = _make_store_recving_thread(
        store,
        disk_offload_buffer_budget_bytes=_DISK_OFFLOAD_BUDGET_FOR_THREE_KEYS,
    )

    req = _make_load_req(
        "req-a",
        [b"a0", b"a1", b"a2"],
        token_len=48,
    )

    thread._handle_request(req)

    assert store.batch_get_into_multi_buffers.call_count == 1
    assert store.batch_get_into_multi_buffers.call_args_list[0].args[0] == [
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6130",
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6131",
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6132",
    ]


def test_recv_thread_reports_unsplittable_key_larger_than_budget():
    # Non-zero tp_rank exercises the rotation: the oversized key may not sit
    # at the original request's first block. Every block must still be marked
    # invalid, since none are loaded.
    store = MagicMock()
    thread = _make_store_recving_thread(
        store,
        tp_rank=2,
        disk_offload_buffer_budget_bytes=_DISK_OFFLOAD_BUDGET_TOO_SMALL,
    )

    req = _make_load_req(
        "req-a",
        [b"a0", b"a1", b"a2"],
        token_len=48,
    )

    thread._handle_request(req)

    assert store.batch_get_into_multi_buffers.call_count == 0
    assert thread.get_and_clear_block_ids_with_load_errors() == {0, 1, 2}


def test_recv_thread_partial_load_failure_reports_block_ids_without_hma():
    store = MagicMock()
    # First key fails, second succeeds.
    store.batch_get_into_multi_buffers.return_value = [-1, 0]
    thread = _make_store_recving_thread(store)

    thread._handle_request(_make_load_req("req-a", [b"h0", b"h1"], token_len=32))

    assert thread.get_and_clear_block_ids_with_load_errors() == {0}
    assert thread.get_and_clear_failed_requests() == {"req-a"}
    assert thread.get_and_clear_finished_requests() == {"req-a"}


def test_recv_thread_partial_load_failure_reports_request_with_hma():
    store = MagicMock()
    store.batch_get_into_multi_buffers.return_value = [-1, 0]
    thread = _make_store_recving_thread(store, is_hma_required=True)

    thread._handle_request(_make_load_req("req-a", [b"h0", b"h1"], token_len=32))

    assert thread.get_and_clear_block_ids_with_load_errors() == set()
    assert thread.get_and_clear_failed_requests() == {"req-a"}
    assert thread.get_and_clear_finished_requests() == {"req-a"}


def test_recv_thread_oversized_key_reports_request_with_hma():
    store = MagicMock()
    thread = _make_store_recving_thread(
        store,
        tp_rank=2,
        disk_offload_buffer_budget_bytes=_DISK_OFFLOAD_BUDGET_TOO_SMALL,
        is_hma_required=True,
    )

    thread._handle_request(_make_load_req("req-a", [b"a0", b"a1", b"a2"], token_len=48))

    assert store.batch_get_into_multi_buffers.call_count == 0
    assert thread.get_and_clear_block_ids_with_load_errors() == set()
    assert thread.get_and_clear_failed_requests() == {"req-a"}
    assert thread.get_and_clear_finished_requests() == {"req-a"}


def test_worker_init_excludes_nonprefix_cache_groups(monkeypatch):
    store = MagicMock()
    store.setup.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch)
    monkeypatch.setattr(
        worker.MooncakeStoreConfig,
        "load_from_config",
        staticmethod(lambda: _make_config()),
    )
    vllm_config = _make_vllm_config()
    vllm_config.cache_config.block_size = 800
    vllm_config.cache_config.enable_prefix_caching = True
    vllm_config.cache_config.prefix_match_unit = None

    store_worker = worker.MooncakeStoreWorker(
        vllm_config, _make_qsa_hybrid_kv_cache_config()
    )

    assert [group.block_size for group in store_worker._kv_cache_groups] == [800, 800]
    assert [db.chunk_size for db in store_worker.token_dbs] == [800, 800]


def _make_two_full_attention_groups_kv_cache_config():
    """Two full-attention groups with different block sizes: no hybrid
    layers, but block-level failure reporting is still unsupported."""
    kv_cache_config = KVCacheConfig(
        num_blocks=10,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["full0"],
                AttentionSpec(block_size=800, num_kv_heads=8, head_size=64, dtype=None),
            ),
            make_kv_cache_group(
                ["full1"],
                AttentionSpec(
                    block_size=1600, num_kv_heads=8, head_size=64, dtype=None
                ),
            ),
        ],
    )
    return as_single_stage(kv_cache_config)


@pytest.mark.parametrize(
    ("make_config", "expected_is_hma_required"),
    [
        (lambda: _make_qsa_hybrid_kv_cache_config(), True),
        (lambda: _make_two_full_attention_groups_kv_cache_config(), True),
        (lambda: _make_kv_cache_config(block_size=800), False),
    ],
    ids=["hybrid", "two-full-attention-groups", "single-group"],
)
def test_worker_is_hma_required_from_kv_cache_groups(
    monkeypatch, make_config, expected_is_hma_required
):
    store = MagicMock()
    store.setup.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch)
    monkeypatch.setattr(
        worker.MooncakeStoreConfig,
        "load_from_config",
        staticmethod(lambda: _make_config()),
    )
    vllm_config = _make_vllm_config()
    vllm_config.cache_config.block_size = 800
    vllm_config.cache_config.enable_prefix_caching = True
    vllm_config.cache_config.prefix_match_unit = None

    store_worker = worker.MooncakeStoreWorker(vllm_config, make_config())

    assert store_worker._is_hma_required is expected_is_hma_required


def test_requester_worker_init_uses_positional_setup(tmp_path, monkeypatch):
    store = MagicMock()
    store.setup.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "http://metadata/endpoint",
                "global_segment_size": "4gb",
                "local_buffer_size": "64mb",
                "protocol": "rdma",
                "device_name": "mlx5_0",
                "master_server_address": "10.0.0.7:50051",
                "enable_offload": True,
            },
        ),
    )
    w = worker.MooncakeStoreWorker(_make_vllm_config(), _make_kv_cache_config())

    assert not hasattr(w, "_isolate_offload_resources")
    assert store.setup.call_args.args == (
        "10.0.0.7",
        "http://metadata/endpoint",
        4 * 1024 * 1024 * 1024,  # global_segment_size: "4gb" honored
        64 * 1024 * 1024,
        "rdma",
        "mlx5_0",
        "10.0.0.7:50051",
    )
    assert w.coord.retention_interval == 0


def _p2p_store_config(**overrides: object) -> dict[str, object]:
    config: dict[str, object] = {
        "metadata_server": "P2PHANDSHAKE",
        "global_segment_size": "4gb",
        "local_buffer_size": "64mb",
        "protocol": "rdma",
        "device_name": "mlx5_0",
        "master_server_address": "10.0.0.7:50051",
    }
    config.update(overrides)
    return config


def test_worker_reuses_pd_transfer_engine(tmp_path, monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer_engine_registry import (  # noqa: E501
        clear_shared_transfer_engine,
        register_shared_transfer_engine,
    )

    class _Engine:
        def __init__(self) -> None:
            self.inner = object()

        def get_engine(self):
            return self.inner

    engine = _Engine()
    register_shared_transfer_engine(
        engine=engine,
        hostname="10.9.8.7",
        rpc_port=16000,
        protocol="rdma",
    )
    try:
        store = MagicMock()
        store.setup.return_value = 0
        _install_fake_mooncake(monkeypatch, store)
        _patch_worker_runtime(monkeypatch)
        monkeypatch.setenv("MOONCAKE_REQUESTER_LOCAL_HOSTNAME", "worker-a:50053")
        monkeypatch.setenv(
            "MOONCAKE_CONFIG_PATH",
            _write_mooncake_config(tmp_path, _p2p_store_config(protocol="tcp")),
        )
        worker.MooncakeStoreWorker(
            _make_vllm_config(
                extra_config={"reuse_pd_transfer_engine": True},
            ),
            _make_kv_cache_config(),
        )
        assert store.setup.call_args.args[0] == "10.9.8.7:16000"
        assert store.setup.call_args.args[1] == ""
        assert store.setup.call_args.args[4] == "rdma"
        assert store.setup.call_args.kwargs["engine"] is engine.inner
    finally:
        clear_shared_transfer_engine(engine)


def test_worker_reuse_requires_pd_engine(tmp_path, monkeypatch):
    store = MagicMock()
    store.setup.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(tmp_path, _p2p_store_config()),
    )
    with pytest.raises(RuntimeError, match="no MooncakeConnector TransferEngine"):
        worker.MooncakeStoreWorker(
            _make_vllm_config(extra_config={"reuse_pd_transfer_engine": True}),
            _make_kv_cache_config(),
        )
    store.setup.assert_not_called()


def test_supports_sleep_mode_with_reused_engine_ignores_store_json(
    tmp_path, monkeypatch
):
    from vllm.config import KVTransferConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.connector import (  # noqa: E501
        MooncakeStoreConnector,
    )

    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            _p2p_store_config(protocol="tcp", device_name=""),
        ),
    )
    reused = KVTransferConfig(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"reuse_pd_transfer_engine": True},
    )
    assert MooncakeStoreConnector.supports_sleep_mode(reused) is True
    plain = KVTransferConfig(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_both",
    )
    with pytest.raises(ValueError, match="sleep requires"):
        MooncakeStoreConnector.supports_sleep_mode(plain)


def test_requester_worker_init_prefers_local_hostname_override(
    tmp_path,
    monkeypatch,
):
    store = MagicMock()
    store.setup.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch)
    monkeypatch.setenv("MOONCAKE_REQUESTER_LOCAL_HOSTNAME", "worker-a:50053")
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "http://metadata/endpoint",
                "local_buffer_size": "64mb",
                "protocol": "tcp",
                "device_name": "",
                "master_server_address": "10.0.0.7:50051",
            },
        ),
    )
    worker.MooncakeStoreWorker(_make_vllm_config(rank=1), _make_kv_cache_config())

    assert store.setup.call_args.args[0] == "worker-a:50053"


def test_requester_worker_init_skips_disk_budget_when_offload_disabled(
    tmp_path,
    monkeypatch,
):
    """enable_offload=False zeroes out the disk budget so we don't generate
    redundant owner GET-RPCs."""
    store = MagicMock()
    store.setup.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "http://metadata/endpoint",
                "protocol": "tcp",
                "device_name": "",
                "master_server_address": "10.0.0.7:50051",
                "enable_offload": False,
            },
        ),
    )
    w = worker.MooncakeStoreWorker(_make_vllm_config(), _make_kv_cache_config())

    assert w.disk_offload_buffer_budget_bytes is None


@pytest.mark.parametrize(
    ("cache_layout", "layout_cls", "store_format"), _STORE_LAYOUT_CASES
)
def test_worker_enables_store_tp_layout(
    tmp_path, monkeypatch, cache_layout, layout_cls, store_format
):
    store = MagicMock()
    store.setup.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch, tp_size=2)
    monkeypatch.setattr(_FakeModelConfig, "get_total_num_kv_heads", lambda _self: 8)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "http://metadata/endpoint",
                "protocol": "tcp",
                "master_server_address": "10.0.0.7:50051",
            },
        ),
    )

    with patch.object(worker.logger, "warning_once") as warning_once:
        w = worker.MooncakeStoreWorker(
            _make_vllm_config(
                extra_config={"store_tp_size": 4}, kv_cache_layout=cache_layout
            ),
            _make_kv_cache_config(num_kv_heads=4),
        )

    if cache_layout in (KVCacheLayout.LBNHC, KVCacheLayout.BLNHC):
        warning_once.assert_called_once()
    else:
        warning_once.assert_not_called()

    assert w.store_tp_size == 4
    assert w.token_dbs[0].metadata.store_namespace.startswith(
        f"@store_tp:4@store_format:{store_format}@store_schema:"
    )
    assert isinstance(w.token_dbs[0].store_layout, layout_cls)
    assert w.token_dbs[0].store_layout.local_shard_ids == (0, 1)
    assert len(w._lookup_key_prefixes[0]) == 4


@pytest.mark.parametrize("with_scratch", [False, True])
@pytest.mark.parametrize("conv_layout", ["DS", "SD"])
def test_hybrid_gdn_workers_share_group_aware_store_tp_namespace(
    tmp_path, monkeypatch, conv_layout, with_scratch
):
    store = MagicMock()
    store.setup.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    monkeypatch.setattr(_FakeModelConfig, "get_total_num_kv_heads", lambda _self: 2)
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", conv_layout)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "http://metadata/endpoint",
                "protocol": "tcp",
                "master_server_address": "10.0.0.7:50051",
            },
        ),
    )

    workers = []
    for tp_size, tp_rank in ((2, 0), (4, 1)):
        _patch_worker_runtime(monkeypatch, tp_size=tp_size, tp_rank=tp_rank)
        config = _make_vllm_config(
            extra_config={"store_tp_size": 4},
            tensor_parallel_size=tp_size,
            prefix_match_unit=16,
        )
        kv_cache_config = _make_hybrid_gdn_kv_cache_config(tp_size, conv_layout)
        if with_scratch:
            kv_cache_config.kv_cache_groups.append(
                make_kv_cache_group(
                    ["scratch"],
                    circular_buffer_layer(
                        block_size=4,
                        num_kv_heads=1,
                        head_size=64,
                        head_size_v=0,
                        dtype=torch.bfloat16,
                    ),
                )
            )
        store_worker = worker.MooncakeStoreWorker(config, kv_cache_config)
        assert len(store_worker.token_dbs) == 2
        assert [group.layer_names for group in store_worker._kv_cache_groups] == [
            ["full"],
            ["gdn"],
        ]
        assert store_worker.store_tp_size == 4
        assert isinstance(store_worker.token_dbs[0].store_layout, HeadMajorStoreLayout)
        assert isinstance(store_worker.token_dbs[1].store_layout, MambaStoreLayout)
        assert store_worker.token_dbs[0].chunk_size == 16
        assert len(store_worker._lookup_key_prefixes[0]) == 2
        assert len(store_worker._lookup_key_prefixes[1]) == 4
        workers.append(store_worker)

    full_key_tp2 = workers[0].token_dbs[0].store_layout.key_for(0, BlockHash(b"h"))
    full_key_tp4 = workers[1].token_dbs[0].store_layout.key_for(0, BlockHash(b"h"))
    gdn_key_tp2 = workers[0].token_dbs[1].store_layout.key_for(1, BlockHash(b"h"))
    gdn_key_tp4 = workers[1].token_dbs[1].store_layout.key_for(1, BlockHash(b"h"))
    assert full_key_tp2 == full_key_tp4
    assert gdn_key_tp2 == gdn_key_tp4
    assert "@group:0" in full_key_tp2
    assert "@group:1" in gdn_key_tp2
    assert "@store_format:attention_head_major" in full_key_tp2
    assert "@store_format:mamba_state" in gdn_key_tp2


@pytest.mark.parametrize(("store_tp_size", "prefix_match_unit"), [(6, 16), (4, None)])
def test_hybrid_gdn_falls_back_from_incompatible_store_config(
    tmp_path, monkeypatch, store_tp_size, prefix_match_unit
):
    store = MagicMock()
    store.setup.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    monkeypatch.setattr(_FakeModelConfig, "get_total_num_kv_heads", lambda _self: 2)
    _patch_worker_runtime(monkeypatch, tp_size=2)
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", "DS")
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "http://metadata/endpoint",
                "protocol": "tcp",
                "master_server_address": "10.0.0.7:50051",
            },
        ),
    )

    config = _make_vllm_config(
        extra_config={"store_tp_size": store_tp_size},
        prefix_match_unit=prefix_match_unit,
    )
    kv_cache_config = _make_hybrid_gdn_kv_cache_config(tp_size=2)
    store_worker = worker.MooncakeStoreWorker(config, kv_cache_config)

    assert store_worker.store_tp_size is None
    assert all(
        isinstance(db.store_layout, RankLocalStoreLayout)
        for db in store_worker.token_dbs
    )
    assert "@store_format:rank_local_tp2" in store_worker.token_dbs[
        0
    ].store_layout.key_for(0, BlockHash(b"h"))


@pytest.mark.parametrize(
    ("extra_config", "expected"),
    [
        ({"store_tp_size": 4}, 4),
        (
            {
                "enable_store_tp_lcm": True,
                "prefill_tp_sizes": [3, 4, 6],
            },
            12,
        ),
        (
            {
                "enable_store_tp_lcm": False,
                "prefill_tp_sizes": [4, 2],
            },
            None,
        ),
        ({"enable_store_tp_lcm": True, "prefill_tp_sizes": []}, None),
        ({"enable_store_tp_lcm": True, "prefill_tp_sizes": [4, 0]}, None),
        ({"enable_store_tp_lcm": True, "prefill_tp_sizes": [4, 2.0]}, None),
        ({"store_tp_size": 0}, None),
        ({"store_tp_size": -1}, None),
        ({"store_tp_size": True}, None),
        ({"store_tp_size": 4.0}, None),
    ],
)
def test_resolve_store_tp_size(extra_config: dict[str, object], expected: int | None):
    assert worker.resolve_store_tp_size(extra_config) == expected


def test_lcm_store_tp_gives_prefill_and_decode_common_namespace(tmp_path, monkeypatch):
    store = MagicMock()
    store.setup.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    monkeypatch.setattr(_FakeModelConfig, "get_total_num_kv_heads", lambda _self: 8)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "http://metadata/endpoint",
                "protocol": "tcp",
                "master_server_address": "10.0.0.7:50051",
            },
        ),
    )
    lcm_config = {
        "enable_store_tp_lcm": True,
        "prefill_tp_sizes": [4, 2],
    }

    workers = []
    topologies = [
        (4, 2, "kv_both", (2,)),
        (2, 1, "kv_both", (2, 3)),
        (2, 1, "kv_consumer", (2, 3)),
    ]
    for tp_size, tp_rank, kv_role, expected_shards in topologies:
        _patch_worker_runtime(
            monkeypatch,
            tp_size=tp_size,
            tp_rank=tp_rank,
        )
        extra_config = dict(lcm_config)
        if kv_role == "kv_consumer":
            extra_config["save_decode_cache"] = True
        store_worker = worker.MooncakeStoreWorker(
            _make_vllm_config(extra_config=extra_config, kv_role=kv_role),
            _make_kv_cache_config(num_kv_heads=8 // tp_size),
        )
        assert store_worker.store_tp_size == 4
        assert isinstance(store_worker.token_dbs[0].store_layout, HeadMajorStoreLayout)
        assert store_worker.token_dbs[0].store_layout.local_shard_ids == expected_shards
        workers.append(store_worker)

    shard_keys = [
        store_worker.token_dbs[0].store_layout.key_for(2, BlockHash(b"h"))
        for store_worker in workers
    ]
    assert len(set(shard_keys)) == 1
    assert workers[-1].can_put


@pytest.mark.parametrize(
    ("tp_size", "prefill_tp_sizes"),
    [
        (3, [4, 2]),
        (2, [4, 3]),
        (2, []),
        (2, [4, 0]),
    ],
)
def test_lcm_store_tp_falls_back_when_topology_is_incompatible(
    tmp_path,
    monkeypatch,
    tp_size: int,
    prefill_tp_sizes: list[int],
):
    store = MagicMock()
    store.setup.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch, tp_size=tp_size)
    monkeypatch.setattr(_FakeModelConfig, "get_total_num_kv_heads", lambda _self: 8)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "http://metadata/endpoint",
                "protocol": "tcp",
                "master_server_address": "10.0.0.7:50051",
            },
        ),
    )

    store_worker = worker.MooncakeStoreWorker(
        _make_vllm_config(
            extra_config={
                "enable_store_tp_lcm": True,
                "prefill_tp_sizes": prefill_tp_sizes,
            }
        ),
        _make_kv_cache_config(num_kv_heads=max(1, 8 // tp_size)),
    )

    assert store_worker.store_tp_size is None
    assert type(store_worker.token_dbs[0]) is ChunkedTokenDatabase
    assert "@store_format:rank_local_tp" in store_worker.token_dbs[
        0
    ].store_layout.key_for(0, BlockHash(b"h"))


@pytest.mark.parametrize("store_tp_size", [1, 3, 6])
def test_worker_keeps_rank_local_layout_for_unsupported_store_tp(
    tmp_path,
    monkeypatch,
    store_tp_size: int,
):
    store = MagicMock()
    store.setup.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch, tp_size=2)
    monkeypatch.setattr(_FakeModelConfig, "get_total_num_kv_heads", lambda _self: 8)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "http://metadata/endpoint",
                "protocol": "tcp",
                "master_server_address": "10.0.0.7:50051",
            },
        ),
    )

    w = worker.MooncakeStoreWorker(
        _make_vllm_config(
            extra_config={"store_tp_size": store_tp_size},
            kv_cache_layout=KVCacheLayout.LBNHC,
        ),
        _make_kv_cache_config(num_kv_heads=4),
    )

    assert w.store_tp_size is None
    assert type(w.token_dbs[0]) is ChunkedTokenDatabase
    key = w.token_dbs[0].store_layout.key_for(0, BlockHash(b"h"))
    assert "@store_tp:" not in key
    assert "@layers:0-2@" in key
    assert "@store_format:rank_local_tp2_layout_LBNHC" in key


@pytest.fixture
def exchange_pp_prefixes(monkeypatch):
    """Collect each worker's local prefixes at startup, then replay the
    collective once all stages have been constructed in this process."""
    prefixes = []
    monkeypatch.setattr(worker, "get_pp_group", MagicMock())

    def collect(output, local, **kwargs):
        if local[0] is None or isinstance(local[0], str):
            # The PP-uniform Store layout agreement (reason, geometry): every
            # stage plans the same geometry.
            output[:] = [local] * len(output)
            return
        prefixes.append(local)
        output[:] = [local] * len(output)

    monkeypatch.setattr(torch.distributed, "all_gather_object", collect)

    def exchange(stages):
        def gather(output, local, **kwargs):
            output[:] = prefixes

        monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
        for stage in stages:
            stage._init_lookup_key_prefixes()
        return prefixes

    return exchange


def test_store_tp_opt_in_isolates_different_pp_sizes(
    tmp_path, monkeypatch, exchange_pp_prefixes
):
    store = MagicMock()
    store.setup.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch, tp_size=2)
    monkeypatch.setattr(_FakeModelConfig, "get_total_num_kv_heads", lambda _self: 8)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "http://metadata/endpoint",
                "protocol": "tcp",
                "master_server_address": "10.0.0.7:50051",
            },
        ),
    )

    keys = []
    for pp_size in (1, 2):
        w = worker.MooncakeStoreWorker(
            _make_vllm_config(
                extra_config={"store_tp_size": 4},
                pipeline_parallel_size=pp_size,
            ),
            (
                _make_kv_cache_config(num_kv_heads=4)
                if pp_size == 1
                else _make_pp2_kv_cache_config(0)
            ),
        )
        layout = w.token_dbs[0].store_layout
        keys.append(layout.key_for(layout.local_shard_ids[0], BlockHash(b"h")))

    assert "@layers:0-2@" in keys[0]
    assert "@layers:0-1@" in keys[1]


@pytest.mark.cpu_test
def test_pp_stages_write_distinct_keys_with_pcp(
    tmp_path, monkeypatch, exchange_pp_prefixes
):
    """Workers are laid out as PP x PCP x TP, so with PCP the first rank of
    each PP stage is 0 and tp_size * pcp_size, and the stages' keys differ."""
    store = MagicMock()
    store.setup.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch, tp_size=2, pcp_size=2)
    monkeypatch.setattr(_FakeModelConfig, "get_total_num_kv_heads", lambda _self: 8)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "http://metadata/endpoint",
                "protocol": "tcp",
                "master_server_address": "10.0.0.7:50051",
            },
        ),
    )

    keys = []
    for rank in (0, 4):
        w = worker.MooncakeStoreWorker(
            _make_vllm_config(
                rank=rank, pipeline_parallel_size=2, tensor_parallel_size=2
            ),
            _make_pp2_kv_cache_config(rank // 4),
        )
        layout = w.token_dbs[0].store_layout
        keys.append(layout.key_for(layout.local_shard_ids[0], BlockHash(b"h")))

    assert "@layers:0-1@" in keys[0]
    assert "@layers:1-2@" in keys[1]


_PP_ATTENTION = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)


@pytest.fixture
def pp_stage_worker(tmp_path, monkeypatch, exchange_pp_prefixes):
    """Build the worker of one PP stage."""
    store = MagicMock()
    store.setup.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch)
    monkeypatch.setattr(_FakeModelConfig, "get_total_num_kv_heads", lambda _self: 8)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "http://metadata/endpoint",
                "protocol": "tcp",
                "master_server_address": "10.0.0.7:50051",
            },
        ),
    )

    def build(
        pp_size: int,
        rank: int,
        extra_config: dict[str, object] | None = None,
        *,
        num_layers: int = 2,
        draft_layers: tuple[str, ...] = (),
        **config,
    ):
        """One attention group holds the model's layers. The draft model's
        layers run on the last stage, in that group."""
        monkeypatch.setattr(
            _FakeModelConfig, "get_total_num_hidden_layers", lambda _: num_layers
        )
        stage_layers = [
            [
                f"model.layers.{i}.self_attn.attn"
                for i in range(*worker.get_pp_indices(num_layers, stage, pp_size))
            ]
            for stage in range(pp_size)
        ]
        stage_layers[-1].extend(draft_layers)
        local_draft = frozenset(draft_layers) if rank == pp_size - 1 else frozenset()
        monkeypatch.setattr(worker, "draft_layer_names", lambda _: local_draft)
        group = make_kv_cache_group(
            [name for layers in stage_layers for name in layers], _PP_ATTENTION
        )
        kv_cache_config = KVCacheConfig(
            num_blocks=10,
            kv_cache_tensors=[],
            kv_cache_groups=[group.for_layers(stage_layers[rank])],
        )
        return worker.MooncakeStoreWorker(
            _make_vllm_config(
                rank=rank,
                pipeline_parallel_size=pp_size,
                extra_config=extra_config,
                **config,
            ),
            as_pipeline_stage(kv_cache_config, [group], stage_layers),
        )

    return build


@pytest.fixture
def pp_stage_layouts(pp_stage_worker):
    """Build the Store layouts of one PP stage."""
    return lambda *args, **kwargs: [
        db.store_layout for db in pp_stage_worker(*args, **kwargs).token_dbs
    ]


def _layout_keys(layout) -> list[str]:
    return [layout.key_for(shard, BlockHash(b"h")) for shard in layout.local_shard_ids]


@pytest.mark.cpu_test
@pytest.mark.parametrize("ratio", [1, 2])
def test_rank_local_component_transfer(pp_stage_worker, ratio):
    """Restoring an indexer must leave the other layer and page gaps intact."""
    w = pp_stage_worker(1, 0, {"store_pp_size": 2})
    w.store.register_buffer.return_value = 0
    raw = torch.arange(10 * ratio * 16, dtype=torch.uint8).view(-1, 16)
    caches = {
        "model.layers.0.self_attn.attn": (raw[:, :8],),
        "model.layers.1.self_attn.attn": [
            raw[:, 8:12],
            raw[:, 12:14].view(torch.float16),
        ],
    }
    _register_with_mocked_threads(w, caches)
    w.store.register_buffer.assert_called_once_with(raw.data_ptr(), raw.nbytes)

    layout = w.token_dbs[0].store_layout
    addrs, sizes, _ = layout.prepare_values([(0, 16), (16, 32)], [3, 1], [1, 1])
    assert sum(sizes[0]) == sum(sizes[1]) == 6 * ratio
    expected = raw.clone().view(10, ratio, 16)
    expected[1, :, 8:14] = expected[3, :, 8:14]
    for src, dst, size in zip(*addrs, sizes[0], strict=True):
        ctypes.memmove(dst, src, size)
    assert torch.equal(raw, expected.view_as(raw))


@pytest.mark.cpu_test
def test_sharded_store_rejects_components(pp_stage_worker):
    w = pp_stage_worker(1, 0, {"store_tp_size": 2}, num_layers=1)
    with pytest.raises(ValueError, match="rank-local"):
        w.register_kv_caches({"model.layers.0.self_attn.attn": (torch.zeros(10, 4),)})
    w.store.register_buffer.assert_not_called()


@pytest.mark.cpu_test
def test_pp_stage_keys_name_their_layers(pp_stage_layouts):
    """Keys name the layers each object holds. Without store_pp_size, a stage
    stores its own layers as one object, as with store_pp_size set to the
    instance's PP size."""
    stages = ((1, 0), (2, 0), (2, 1))
    default = [pp_stage_layouts(pp_size, rank)[0] for pp_size, rank in stages]
    shared = [
        pp_stage_layouts(pp_size, rank, {"store_pp_size": pp_size})[0]
        for pp_size, rank in stages
    ]

    assert all(type(layout) is RankLocalStoreLayout for layout in default)
    assert [_layout_keys(layout) for layout in default] == [
        [f"test-model@tp_rank:0@pcp0@dcp0@layers:{layers}@group:0@{b'h'.hex()}"]
        for layers in ("0-2", "0-1", "1-2")
    ]
    assert [_layout_keys(layout) for layout in shared] == [
        _layout_keys(layout) for layout in default
    ]


@pytest.mark.cpu_test
def test_store_pp_size_shares_keys_between_aligned_partitions(
    pp_stage_layouts, monkeypatch
):
    """Instances whose PP stage boundaries are layer range boundaries of
    store_pp_size store a block under the same keys, also with stages set by
    VLLM_PP_LAYER_PARTITION. An instance with another boundary refuses to
    start."""

    def keys(pp_size: int, store_pp_size: object) -> list[str]:
        config = {"store_pp_size": store_pp_size}
        return [
            key
            for rank in range(pp_size)
            for key in _layout_keys(
                pp_stage_layouts(pp_size, rank, config, num_layers=8)[0]
            )
        ]

    pp1 = keys(1, [3, 1, 4])
    pp2 = keys(2, [3, 1, 4])
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "3,5")
    pp2_custom = keys(2, [3, 1, 4])

    for layer_range, key in zip(("0-3", "3-4", "4-8"), pp1, strict=True):
        assert f"@layers:{layer_range}@" in key
    assert pp2 == pp1
    assert pp2_custom == pp1
    with pytest.raises(ValueError, match=r"PP stage boundaries \[3\]"):
        keys(2, 2)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "store_pp_size", ["2", 0, True, 9, [], [3, 4], [8, 0], [4, 4.0]]
)
def test_store_pp_size_rejects_invalid_values(store_pp_size):
    """store_pp_size is a PP size or per-stage layer counts that cover the
    model's layers."""
    with pytest.raises(ValueError, match="store_pp_size"):
        worker._store_pp_partition(store_pp_size, 8)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("store_config", "layout_cls"),
    [({}, RankLocalStoreLayout), ({"store_tp_size": 2}, HeadMajorStoreLayout)],
)
def test_store_pp_size_stores_draft_model_layers_with_the_last_range(
    pp_stage_layouts, store_config, layout_cls
):
    """A draft model runs whole on the last PP stage and numbers its layers
    from 0. With store_pp_size its layers belong to the last layer range at
    every PP size, and with Store TP that range's keys tell instances with and
    without the draft model apart."""
    config = {"store_pp_size": 2, **store_config}
    draft = tuple(f"draft_model.model.layers.{i}.self_attn.attn" for i in range(2))

    (pp1,) = pp_stage_layouts(1, 0, config, draft_layers=draft)
    stages = [
        pp_stage_layouts(2, rank, config, draft_layers=draft)[0] for rank in (0, 1)
    ]

    assert type(pp1) is layout_cls
    assert {pp1.range_objects.layers[name][0] for name in draft} == {1}
    assert _layout_keys(pp1) == _layout_keys(stages[0]) + _layout_keys(stages[1])
    if store_config:
        with_draft = _layout_keys(pp1)
        without_draft = _layout_keys(pp_stage_layouts(1, 0, config)[0])
        first_range = len(_layout_keys(stages[0]))
        assert without_draft[:first_range] == with_draft[:first_range]
        assert set(without_draft[first_range:]).isdisjoint(with_draft[first_range:])


@pytest.mark.cpu_test
@pytest.mark.parametrize("store_config", [{}, {"store_tp_size": 2}])
def test_every_pp_stage_looks_up_the_last_stage_with_its_draft_layers(
    pp_stage_worker, store_config, exchange_pp_prefixes
):
    """Every PP stage looks a block up under the keys of every stage's layer
    ranges, as a PP=1 instance does, also when the last stage stores several
    ranges and the draft model's layers with the last one."""
    config = {"store_pp_size": 4, **store_config}
    draft = tuple(f"draft_model.model.layers.{i}.self_attn.attn" for i in range(2))

    pp1 = pp_stage_worker(1, 0, config, num_layers=4, draft_layers=draft)
    stages = [
        pp_stage_worker(2, rank, config, num_layers=4, draft_layers=draft)
        for rank in (0, 1)
    ]
    exchange_pp_prefixes(stages)
    for stage in stages:
        assert stage._lookup_key_prefixes == pp1._lookup_key_prefixes


@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize("missing_group", [None, 0, 1])
def test_hybrid_lookup_uses_each_pp_stage_schema(
    tmp_path, monkeypatch, tp_size, missing_group, exchange_pp_prefixes
):
    store = MagicMock()
    store.setup.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch, tp_size=tp_size)
    monkeypatch.setattr(_FakeModelConfig, "get_total_num_kv_heads", lambda _self: 2)
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", "DS")
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "http://metadata/endpoint",
                "protocol": "tcp",
                "master_server_address": "10.0.0.7:50051",
            },
        ),
    )

    kv_config = _make_hybrid_gdn_kv_cache_config(tp_size)
    # Layers of each group on each stage.
    layer_counts = ((2, 1), (1, 2))
    groups = [
        replace(
            group,
            kv_cache_specs=dict.fromkeys(
                (
                    f"pp{pp_rank}_g{g}_l{i}"
                    for pp_rank, counts in enumerate(layer_counts)
                    for i in range(counts[g])
                ),
                replace(next(iter(group.kv_cache_specs.values())), block_size=16),
            ),
            block_size=16,
        )
        for g, group in enumerate(kv_config.kv_cache_groups)
    ]
    stage_layers = [
        {name for group in groups for name in group.layer_names if pp in name}
        for pp in ("pp0_", "pp1_")
    ]
    stages = [
        worker.MooncakeStoreWorker(
            _make_vllm_config(
                extra_config={"store_tp_size": 4},
                rank=pp_rank * tp_size,
                pipeline_parallel_size=2,
                tensor_parallel_size=tp_size,
                prefix_match_unit=16,
            ),
            as_pipeline_stage(
                replace(
                    kv_config,
                    kv_cache_groups=[g.for_layers(layers) for g in groups],
                ),
                groups,
                stage_layers,
            ),
        )
        for pp_rank, layers in enumerate(stage_layers)
    ]

    stage_prefixes = exchange_pp_prefixes(stages)
    for g in range(2):
        assert (
            stages[0].token_dbs[g].metadata.store_namespace
            != stages[1].token_dbs[g].metadata.store_namespace
        )
    hashes = _hashes(b"h0", b"h1")
    present = {
        PoolKey.build_key_string(prefix, block_hash.hex())
        for groups in stage_prefixes
        for group in groups
        for prefix in group
        for block_hash in hashes
    }
    if missing_group is not None:
        for block_hash in hashes:
            present.remove(
                PoolKey.build_key_string(
                    stage_prefixes[1][missing_group][-1], block_hash.hex()
                )
            )
    store.batch_is_exist.side_effect = lambda keys: [int(k in present) for k in keys]

    for stage in stages:
        assert stage._lookup_key_prefixes == tuple(
            tuple(prefix for groups in stage_prefixes for prefix in groups[g])
            for g in range(2)
        )
        assert _lookup(stage, 33, hashes).hit_length == (
            32 if missing_group is None else 0
        )


def _build_pp_stages_with_empty_group(tmp_path, monkeypatch):
    """Two PP stages: group 0 has layers on both stages, group 1 (a
    drafter's groups) only on the last. Blocks of 64
    tokens, Store chunks of 16, prefix hashes every 16 tokens. Each stage's
    startup collectives see every stage's contribution."""
    store = MagicMock()
    store.setup.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch, tp_size=1)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "http://metadata/endpoint",
                "protocol": "tcp",
                "master_server_address": "localhost:50051",
            },
        ),
    )
    pp_group = SimpleNamespace(cpu_group=object())
    monkeypatch.setattr(worker, "get_pp_group", lambda: pp_group)
    spec = AttentionSpec(block_size=64, num_kv_heads=1, head_size=64, dtype=None)
    global_groups = [
        make_kv_cache_group(["pp0_g0", "pp1_g0"], spec),
        make_kv_cache_group(["pp1_g1"], spec),
    ]
    stage_layers = (["pp0_g0"], ["pp1_g0", "pp1_g1"])

    def build(pp_rank: int):
        kv_config = as_pipeline_stage(
            KVCacheConfig(
                num_blocks=10,
                kv_cache_tensors=[],
                # A group with no layers on this stage holds none of them, as
                # planning projects it onto the stage.
                kv_cache_groups=[
                    group.for_layers(stage_layers[pp_rank]) for group in global_groups
                ],
            ),
            global_groups,
            stage_layers,
        )
        vllm_config = _make_vllm_config(
            extra_config={"store_tp_size": 1, "store_chunk_size": 16},
            rank=pp_rank,
            pipeline_parallel_size=2,
            prefix_match_unit=16,
            disable_hybrid_kv_cache_manager=False,
        )
        vllm_config.cache_config.block_size = 64
        return worker.MooncakeStoreWorker(vllm_config, kv_config)

    # The layout collective: a first pass records each stage's contribution.
    contributions: list[object] = [None, None]
    building = {"rank": 0}

    def record(output, local, *, group):
        assert group is pp_group.cpu_group
        contributions[building["rank"]] = local
        output[:] = [local] * len(output)

    with patch.object(worker.MooncakeStoreWorker, "_init_lookup_key_prefixes"):
        monkeypatch.setattr(torch.distributed, "all_gather_object", record)
        for pp_rank in range(2):
            building["rank"] = pp_rank
            build(pp_rank)

        def replay(output, local, *, group):
            output[:] = contributions

        monkeypatch.setattr(torch.distributed, "all_gather_object", replay)
        stages = [build(pp_rank) for pp_rank in range(2)]

    stage_prefixes = []
    for stage in stages:
        local: list[object] = []

        def keep(output, local_prefixes, *, group, _local=local):
            _local.append(local_prefixes)
            output[:] = [local_prefixes] * len(output)

        monkeypatch.setattr(torch.distributed, "all_gather_object", keep)
        stage._init_lookup_key_prefixes()
        stage_prefixes.append(local[0])

    def gather_prefixes(output, local, *, group):
        output[:] = stage_prefixes

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather_prefixes)
    for stage in stages:
        stage._init_lookup_key_prefixes()
    return store, stages


def _stage_get_keys(stage, block_hashes, token_len, tail_key_boundaries):
    """Keys the stage's real load path GETs for a hit of `token_len`."""
    store = MagicMock()
    thread = mooncake_store_worker.KVCacheStoreRecvingThread(
        store_service=mooncake_store_worker.MooncakeStoreService(store),
        token_databases=stage.token_dbs,
        block_size=stage.block_size,
        tp_rank=0,
        ready_event=threading.Event(),
        coord=stage.coord,
        group_participates=stage._group_store_participates(),
        is_hma_required=True,
    )
    thread.request_queue = _TestRequestQueue()
    for db in stage.token_dbs:
        db.store_layout.prepare_values = lambda chunks, block_ids, shard_ids: (
            [[0x1000]] * len(chunks),
            [[16]] * len(chunks),
            [0] * len(chunks),
        )
    store.batch_get_into_multi_buffers.side_effect = lambda keys, *_: [16] * len(keys)
    thread._handle_request(
        ReqMeta(
            req_id="req",
            token_len_chunk=token_len,
            block_ids=tuple(list(range(1, 4)) for _ in stage.token_dbs),
            block_hashes=block_hashes,
            num_prompt_tokens=len(block_hashes) * 16,
            load_spec=LoadSpec(
                vllm_cached_tokens=0,
                kvpool_cached_tokens=token_len,
                can_load=True,
                token_len=token_len,
                tail_key_boundaries=tail_key_boundaries,
                num_request_tokens=len(block_hashes) * 16,
            ),
        )
    )
    calls = store.batch_get_into_multi_buffers.call_args_list
    return [key for call in calls for key in call.args[0]]


def _stage_put_keys(stage, block_hashes, token_len):
    """Keys the stage stores for a computed prefix of `token_len` tokens."""
    keys = set()
    for db, participates in zip(
        stage.token_dbs, stage._group_store_participates(), strict=True
    ):
        if not participates:
            continue
        for _, _, block_hash in db.process_tokens(token_len, block_hashes):
            keys.update(
                db.store_layout.key_for(shard_id, block_hash)
                for shard_id in db.store_layout.local_shard_ids
            )
    return keys


@pytest.mark.cpu_test
def test_pp_lookup_hit_is_servable_by_every_stage(tmp_path, monkeypatch):
    """Under PP every stage keys per Store chunk, also for groups without local
    layers, so the lookup on stage 0 checks every chunk the stages' GETs read:
    after one intermediate chunk of the last stage is evicted, the hit stops
    before it and no GET misses."""
    store, stages = _build_pp_stages_with_empty_group(tmp_path, monkeypatch)
    formats = [
        {
            db.metadata.store_namespace.split("@store_format:")[1].split("@")[0]
            for db in stage.token_dbs
        }
        for stage in stages
    ]
    assert formats == [{"attention_head_major"}, {"attention_head_major"}]
    assert stages[0]._group_store_participates() == [True, False]

    hashes = [BlockHash(f"h{i}".encode()) for i in range(9)]
    present = set()
    for stage in stages:
        present |= _stage_put_keys(stage, hashes, 128)
    # Eviction drops one intermediate chunk (tokens 80-96) of block 1 on the
    # last stage, in group 0.
    last_db = stages[1].token_dbs[0]
    evicted = last_db.store_layout.key_for(
        last_db.store_layout.local_shard_ids[0], hashes[5]
    )
    assert evicted in present
    present.discard(evicted)
    store.batch_is_exist.side_effect = lambda keys: [int(k in present) for k in keys]

    hit = stages[0].lookup(144, hashes)
    gets = [
        _stage_get_keys(stage, hashes, hit.hit_length, hit.tail_key_boundaries)
        for stage in stages
    ]
    assert hit.hit_length == 64
    assert [
        key for stage_gets in gets for key in stage_gets if key not in present
    ] == []


def test_save_decode_cache_keeps_transfer_path_enabled(tmp_path, monkeypatch):
    store = MagicMock()
    store.setup.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "http://metadata/endpoint",
                "protocol": "tcp",
                "device_name": "",
                "master_server_address": "10.0.0.7:50051",
            },
        ),
    )

    w = worker.MooncakeStoreWorker(
        _make_vllm_config(
            kv_role="kv_consumer",
            extra_config={
                "enable_lookup": False,
                "save_decode_cache": True,
            },
        ),
        _make_kv_cache_config(),
    )

    assert w.can_put is True
    assert w._capacity_only is False


def test_requester_worker_init_builds_replicate_config_for_preferred_segment(
    tmp_path,
    monkeypatch,
):
    store = MagicMock()
    store.setup.return_value = 0
    fake_replicate_config_cls = _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "http://metadata/endpoint",
                "protocol": "tcp",
                "device_name": "",
                "master_server_address": "10.0.0.7:50051",
            },
        ),
    )
    w = worker.MooncakeStoreWorker(
        _make_vllm_config(
            extra_config={
                "preferred_segment": "10.0.0.7:50053",
            }
        ),
        _make_kv_cache_config(),
    )

    assert isinstance(w.store_replicate_config, fake_replicate_config_cls)
    assert w.store_replicate_config.preferred_segment == "10.0.0.7:50053"


def test_worker_scales_uniform_attention_group_under_dcp(tmp_path, monkeypatch):
    from vllm.v1.kv_cache_interface import (
        KVCacheConfig,
    )

    store = MagicMock()
    store.setup.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch, tp_size=4, dcp_size=4)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "http://metadata/endpoint",
                "protocol": "tcp",
                "device_name": "",
                "master_server_address": "10.0.0.7:50051",
            },
        ),
    )
    inner_specs = {
        "layer0": AttentionSpec(
            block_size=16, num_kv_heads=8, head_size=64, dtype=None
        ),
        "layer1": AttentionSpec(
            block_size=16, num_kv_heads=4, head_size=64, dtype=None
        ),
    }
    kv_cache_config = KVCacheConfig(
        num_blocks=10,
        kv_cache_tensors=[],
        kv_cache_groups=[make_kv_cache_group_from_specs(inner_specs)],
    )

    w = worker.MooncakeStoreWorker(
        _make_vllm_config(decode_context_parallel_size=4),
        as_single_stage(kv_cache_config),
    )

    assert w._kv_cache_groups[0].block_size == 64
    assert w.coord.attention_groups[0].block_size == 64
    assert w.token_dbs[0].chunk_size == 64


@pytest.mark.parametrize("dcp_size", [1, 4])
def test_worker_put_striding_covers_every_rank_get_namespace(
    tmp_path, monkeypatch, dcp_size
):
    """Every key a rank GETs must have been PUT by some rank.

    When num_kv_head < tp_size, ranks holding the same KV heads stripe
    their PUTs across one shared key namespace. That dedup is only valid
    when those ranks really share a namespace: with DCP > 1 each rank GETs
    every key from its own `@dcpN` namespace, so striding must be
    disabled.
    """
    tp_size = 4
    store = MagicMock()
    store.setup.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "http://metadata/endpoint",
                "protocol": "tcp",
                "device_name": "",
                "master_server_address": "10.0.0.7:50051",
            },
        ),
    )

    # _FakeModelConfig has num_kv_head=1 < tp_size, which enables striding.
    block_hashes = [f"hash-{i}".encode() for i in range(4)]
    put_keys: set[str] = set()
    get_keys_per_rank: dict[int, set[str]] = {}
    for tp_rank in range(tp_size):
        _patch_worker_runtime(
            monkeypatch, tp_rank=tp_rank, tp_size=tp_size, dcp_size=dcp_size
        )
        w = worker.MooncakeStoreWorker(
            _make_vllm_config(rank=tp_rank, decode_context_parallel_size=dcp_size),
            _make_kv_cache_config(),
        )
        db = w.token_dbs[0]
        token_len = len(block_hashes) * db.chunk_size
        keys = [
            PoolKey(db.metadata, block_hash.hex()).to_string()
            for _, _, block_hash in db.process_tokens(token_len, block_hashes)
        ]
        assert len(keys) == len(block_hashes)
        # PUT side: mirrors KVCacheStoreSendingThread's striding slice.
        put_step = w._group_tp_replication_factors[0]
        put_keys.update(keys[w.tp_rank % put_step :: put_step])
        # GET side: KVCacheStoreRecvingThread fetches every key.
        get_keys_per_rank[tp_rank] = set(keys)

    for tp_rank, rank_keys in get_keys_per_rank.items():
        missing = rank_keys - put_keys
        assert not missing, (
            f"tp_rank={tp_rank} would GET {len(missing)}/{len(rank_keys)} keys "
            f"that no rank PUT (Mooncake OBJECT_NOT_FOUND): {sorted(missing)}"
        )


def test_mqa_p4_to_d2_uses_shared_rank_zero_namespace(tmp_path, monkeypatch):
    store = MagicMock()
    store.setup.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "http://metadata/endpoint",
                "protocol": "tcp",
                "master_server_address": "10.0.0.7:50051",
            },
        ),
    )

    block_hash = BlockHash(b"hash")
    put_keys: set[str] = set()
    get_keys: set[str] = set()
    for tp_size, target in ((4, put_keys), (2, get_keys)):
        for tp_rank in range(tp_size):
            _patch_worker_runtime(monkeypatch, tp_rank=tp_rank, tp_size=tp_size)
            w = worker.MooncakeStoreWorker(
                _make_vllm_config(
                    rank=tp_rank,
                    extra_config={"store_tp_size": 4},
                ),
                _make_kv_cache_config(num_kv_heads=1),
            )

            assert w.store_tp_size == 4
            assert w.token_dbs[0].metadata.tp_rank == 0
            layout = w.token_dbs[0].store_layout
            key = layout.key_for(0, block_hash)
            if tp_size == 4:
                put_step = w._group_tp_replication_factors[0]
                if tp_rank % put_step == 0:
                    target.add(key)
            else:
                target.add(key)

    assert put_keys == get_keys
    assert len(put_keys) == 1
    key = next(iter(put_keys))
    assert "@store_tp:4@store_format:attention_head_major" in key
    assert "@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@68617368" in key


def test_requester_worker_group_semantics_falls_back_without_group_ids(
    tmp_path,
    monkeypatch,
):
    store = MagicMock()
    store.setup.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch)
    warning = MagicMock()
    monkeypatch.setattr(worker.logger, "warning", warning)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "http://metadata/endpoint",
                "protocol": "tcp",
                "device_name": "",
                "master_server_address": "10.0.0.7:50051",
            },
        ),
    )

    w = worker.MooncakeStoreWorker(
        _make_vllm_config(
            extra_config={
                "enable_group_semantics": True,
            }
        ),
        _make_kv_cache_config(),
    )

    assert w.enable_group_semantics is True
    assert w._supports_group_ids is False
    assert any(
        "does not support ReplicateConfig.group_ids" in call.args[0]
        for call in warning.call_args_list
    )


def test_requester_worker_group_semantics_string_false_does_not_enable(
    tmp_path,
    monkeypatch,
):
    store = MagicMock()
    store.setup.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch)
    warning = MagicMock()
    monkeypatch.setattr(worker.logger, "warning", warning)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "http://metadata/endpoint",
                "protocol": "tcp",
                "device_name": "",
                "master_server_address": "10.0.0.7:50051",
            },
        ),
    )

    w = worker.MooncakeStoreWorker(
        _make_vllm_config(
            extra_config={
                "enable_group_semantics": "false",
            }
        ),
        _make_kv_cache_config(),
    )

    assert w.enable_group_semantics is False
    assert not any(
        "does not support ReplicateConfig.group_ids" in call.args[0]
        for call in warning.call_args_list
    )


def test_requester_worker_group_semantics_string_true_enables(
    tmp_path,
    monkeypatch,
):
    store = MagicMock()
    store.setup.return_value = 0

    class FakeReplicateConfig:
        def __init__(self) -> None:
            self.group_ids = None

    fake_store_module = types.ModuleType("mooncake.store")
    fake_store_module.MooncakeDistributedStore = lambda: store  # type: ignore[attr-defined]
    fake_store_module.ReplicateConfig = FakeReplicateConfig  # type: ignore[attr-defined]
    fake_store_module.ObjectDataType = SimpleNamespace(TENSOR=1)  # type: ignore[attr-defined]
    fake_mooncake_module = types.ModuleType("mooncake")
    fake_mooncake_module.store = fake_store_module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mooncake", fake_mooncake_module)
    monkeypatch.setitem(sys.modules, "mooncake.store", fake_store_module)
    _patch_worker_runtime(monkeypatch)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "http://metadata/endpoint",
                "protocol": "tcp",
                "device_name": "",
                "master_server_address": "10.0.0.7:50051",
            },
        ),
    )

    w = worker.MooncakeStoreWorker(
        _make_vllm_config(
            extra_config={
                "enable_group_semantics": "true",
            }
        ),
        _make_kv_cache_config(),
    )

    assert w.enable_group_semantics is True
    assert w._supports_group_ids is True


# ---------------------------------------------------------------------------
# Helpers for register_kv_caches tests
# ---------------------------------------------------------------------------


def test_store_sending_thread_clamps_token_len_to_lcm():
    """Partial chunks past the last lcm boundary aren't stored — cache hits
    are always lcm-aligned (mirrors HybridKVCacheCoordinator)."""
    store = MagicMock()
    store.batch_is_exist.return_value = [0, 0]
    store.batch_put_from_multi_buffers.return_value = [256, 256]
    # Default coord: single full-attn block_size=16, lcm=16.
    # token_len_chunk=33 clamps to 32 → 2 chunks (not 3 with a partial 1-token chunk).
    thread = _make_store_sending_thread(store)

    _run_store_req(
        thread,
        ReqMeta(
            req_id="r0",
            token_len_chunk=33,
            block_ids=([1, 2, 3],),
            block_hashes=_hashes(b"a0", b"a1", b"a2"),
            can_save=True,
        ),
    )

    keys = store.batch_put_from_multi_buffers.call_args.args[0]
    assert len(keys) == 2


@pytest.mark.parametrize("failure", ["partial", "exception"])
def test_store_sending_thread_waits_for_hybrid_checkpoint_and_retries(
    failure, monkeypatch
):
    store = MagicMock()
    full = AttentionSpec(
        block_size=8,
        num_kv_heads=1,
        head_size=2,
        dtype=torch.float16,
    )
    mamba = mamba_layer(
        block_size=8,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        enable_prefix_caching=True,
    )
    coord = mooncake_store_worker.MooncakeStoreCoordinator(
        [
            make_kv_cache_group(["full"], full),
            make_kv_cache_group(["mamba"], mamba),
        ],
        scheduler_block_size=8,
        hash_block_size=4,
    )

    metadata = KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=0)
    layout = HeadMajorStoreLayout(
        metadata,
        block_size=8,
        hash_block_size=4,
        local_tp_size=2,
        store_tp_size=2,
        tp_rank=0,
        layer_specs=(full,),
        store_chunk_size=4,
    )
    tensor = torch.empty((3, 1, 8, 4), dtype=torch.float16)
    layout.register_kv_caches([tensor], num_blocks=3)
    full_db = ChunkedTokenDatabase(metadata, chunk_size=4, store_layout=layout)
    mamba_db = _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=1),
        chunk_size=8,
        hash_block_size=4,
        buffers=(1,),
    )

    thread = _make_store_sending_thread(
        store,
        coord=coord,
        token_databases=[full_db, mamba_db],
        block_size=8,
        enable_kv_event=True,
    )
    monkeypatch.setattr(thread, "update_kv_event", MagicMock())
    assert isinstance(thread.update_kv_event, MagicMock)
    thread._saved_offset["r0"] = 8
    stored_keys: set[str] = set()
    fail_put = True

    def put(keys, addrs, sizes, replicate_config):
        if fail_put and "@group:0" in keys[0]:
            if failure == "exception":
                raise RuntimeError("Store temporarily unavailable")
            stored_keys.update(keys[:-1])
            return [256] * (len(keys) - 1) + [-1]
        stored_keys.update(keys)
        return [256] * len(keys)

    store.batch_is_exist.side_effect = lambda keys: [
        int(key in stored_keys) for key in keys
    ]
    store.batch_put_from_multi_buffers.side_effect = put
    _run_store_req(
        thread,
        ReqMeta(
            req_id="r0",
            token_len_chunk=12,
            block_ids=([1, 2, 3], [4, 5, 6]),
            block_hashes=_hashes(b"a0", b"a1", b"a2"),
            can_save=True,
            token_ids=[8, 9, 10, 11],
            token_ids_start=8,
        ),
    )

    store.batch_is_exist.assert_not_called()
    store.batch_put_from_multi_buffers.assert_not_called()
    thread.update_kv_event.assert_not_called()
    assert thread._saved_offset["r0"] == 8
    _run_store_req(
        thread,
        ReqMeta(
            req_id="r0",
            token_len_chunk=16,
            block_ids=([1, 2, 3], [4, 5, 6]),
            block_hashes=_hashes(b"a0", b"a1", b"a2", b"a3"),
            can_save=True,
            token_ids=list(range(8, 16)),
            token_ids_start=8,
            boundary_puts=[BoundaryPut(1, 5, 16)],
        ),
    )

    keys = store.batch_put_from_multi_buffers.call_args.args[0]
    assert len(keys) == 2
    assert all("@group:0" in key for key in keys)
    assert any("@group:1" in key for key in stored_keys)
    assert thread._saved_offset["r0"] == 8
    assert thread._retry_token_ids["r0"] == (8, list(range(8, 16)))
    if failure == "partial":
        events = thread.update_kv_event.call_args.args[0]
        assert [event.token_ids for event in events] == [list(range(8, 12))]
    else:
        thread.update_kv_event.assert_not_called()

    fail_put = False
    store.batch_put_from_multi_buffers.reset_mock()
    thread.update_kv_event.reset_mock()
    _run_store_req(
        thread,
        ReqMeta(
            req_id="r0",
            token_len_chunk=24,
            block_ids=([1, 2, 3], [4, 5, 6]),
            block_hashes=_hashes(b"a0", b"a1", b"a2", b"a3", b"a4", b"a5"),
            can_save=True,
            token_ids=list(range(16, 24)),
            token_ids_start=16,
            boundary_puts=[BoundaryPut(1, 6, 24)],
        ),
    )
    keys = store.batch_put_from_multi_buffers.call_args.args[0]
    retry_start = 12 if failure == "partial" else 8
    assert len(keys) == (24 - retry_start) // 4
    assert all("@group:0" in key for key in keys)
    assert thread._saved_offset["r0"] == 24
    assert "r0" not in thread._retry_token_ids
    events = thread.update_kv_event.call_args.args[0]
    assert [event.token_ids for event in events] == [
        list(range(start, start + 4)) for start in range(retry_start, 24, 4)
    ]


@pytest.mark.parametrize("block_ids", [[1], [1, NULL_BLOCK_ID]])
@pytest.mark.parametrize("first_exists", [0, 1])
def test_store_sending_thread_missing_source_keeps_checkpoint(block_ids, first_exists):
    store = MagicMock()
    store.batch_is_exist.return_value = [first_exists]
    store.batch_put_from_multi_buffers.return_value = [256]
    thread = _make_store_sending_thread(store)

    req = _make_store_req("req-a", [b"a0", b"a1"])
    req.block_ids = (block_ids,)
    _run_store_req(thread, req)
    assert thread._saved_offset.get("req-a", 0) == 0

    store.batch_is_exist.return_value = [1, 0]
    store.batch_put_from_multi_buffers.reset_mock()
    _run_store_req(thread, _make_store_req("req-a", [b"a0", b"a1"]))

    keys = store.batch_put_from_multi_buffers.call_args.args[0]
    assert len(keys) == 1
    assert keys[0].endswith("@6131")
    assert thread._saved_offset["req-a"] == 32


def test_store_sending_thread_skips_when_token_len_below_lcm():
    """Requests shorter than lcm_block_size cannot produce any aligned chunk,
    so neither the existence check nor the put should be issued."""
    from vllm.v1.kv_cache_interface import AttentionSpec

    store = MagicMock()
    # lcm=64 via single full-attn block_size=64.
    spec = AttentionSpec(block_size=64, num_kv_heads=8, head_size=64, dtype=None)
    coord = mooncake_store_worker.MooncakeStoreCoordinator(
        [make_kv_cache_group(["L"], spec)],
        scheduler_block_size=64,
        hash_block_size=64,
    )
    db = _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=0),
        chunk_size=64,
        hash_block_size=64,
        block_len=1024,
    )
    thread = _make_store_sending_thread(
        store, coord=coord, token_databases=[db], block_size=64
    )

    _run_store_req(
        thread,
        ReqMeta(
            req_id="r0",
            token_len_chunk=32,
            block_ids=([1, 2],),
            block_hashes=_hashes(b"a0", b"a1"),
            can_save=True,
        ),
    )

    store.batch_is_exist.assert_not_called()
    store.batch_put_from_multi_buffers.assert_not_called()


def test_store_sending_thread_only_stores_swa_blocks_in_window():
    """For SWA groups, only blocks within `sliding_window` of an
    lcm-aligned boundary are stored — a block outside every such window
    can never participate in any future hit (mirrors recv-side masking).

    Setup: full-attn (block_size=32) + SWA (block_size=8, sliding_window=8)
    → lcm=32. With token_len=64 there are two LCM boundaries (32, 64);
    the SWA group should store exactly one block per boundary: the block
    ending at 32 and the block ending at 64.
    """
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
    )

    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)

    def successful_put(keys, addrs, sizes, *_args):
        return [256] * len(keys)

    store.batch_put_from_multi_buffers.side_effect = successful_put

    full_spec = AttentionSpec(block_size=32, num_kv_heads=8, head_size=64, dtype=None)
    swa_spec = sliding_window_layer(
        block_size=8,
        num_kv_heads=8,
        head_size=64,
        dtype=None,
        sliding_window=8,
    )
    coord = mooncake_store_worker.MooncakeStoreCoordinator(
        [make_kv_cache_group(["L0"], full_spec), make_kv_cache_group(["L1"], swa_spec)],
        scheduler_block_size=32,
        hash_block_size=8,
    )

    db_full = _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=0),
        chunk_size=32,
        hash_block_size=8,
        block_len=512,
    )
    db_swa = _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=1),
        chunk_size=8,
        hash_block_size=8,
        block_len=128,
        buffers=(1,),
    )

    thread = _make_store_sending_thread(
        store,
        coord=coord,
        token_databases=[db_full, db_swa],
        block_size=32,
    )

    hs = [bytes([i + 1]) * 4 for i in range(8)]
    _run_store_req(
        thread,
        ReqMeta(
            req_id="r0",
            token_len_chunk=64,
            block_ids=([1, 2], list(range(1, 9))),
            block_hashes=hs,
            can_save=True,
        ),
    )

    keys = store.batch_put_from_multi_buffers.call_args.args[0]
    full_keys = [k for k in keys if "@group:0" in k]
    swa_keys = [k for k in keys if "@group:1" in k]
    # Full-attn: 2 blocks (chunks ending at 32 and 64).
    assert len(full_keys) == 2
    # SWA: only the two blocks ending at lcm boundaries (32 and 64), i.e.
    # blocks covering tokens [24,32) and [56,64) — hashes hs[3] and hs[7].
    assert len(swa_keys) == 2
    swa_hashes = {k.rsplit("@", 1)[-1] for k in swa_keys}
    assert swa_hashes == {hs[3].hex(), hs[7].hex()}


def test_store_sending_thread_delta_saves_only_new_swa_boundary_chunks():
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
    )

    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.side_effect = (
        lambda keys, addrs, sizes, replicate_config: [256] * len(keys)
    )

    full_spec = AttentionSpec(block_size=32, num_kv_heads=8, head_size=64, dtype=None)
    swa_spec = sliding_window_layer(
        block_size=8,
        num_kv_heads=8,
        head_size=64,
        dtype=None,
        sliding_window=8,
    )
    coord = mooncake_store_worker.MooncakeStoreCoordinator(
        [make_kv_cache_group(["L0"], full_spec), make_kv_cache_group(["L1"], swa_spec)],
        scheduler_block_size=32,
        hash_block_size=8,
    )

    db_full = _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=0),
        chunk_size=32,
        hash_block_size=8,
        block_len=512,
    )
    db_swa = _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=1),
        chunk_size=8,
        hash_block_size=8,
        block_len=128,
        buffers=(1,),
    )

    thread = _make_store_sending_thread(
        store,
        coord=coord,
        token_databases=[db_full, db_swa],
        block_size=32,
    )

    hs = [bytes([i + 1]) * 4 for i in range(8)]
    thread._saved_offset["r0"] = 32
    _run_store_req(
        thread,
        ReqMeta(
            req_id="r0",
            token_len_chunk=64,
            block_ids=([1, 2], list(range(1, 9))),
            block_hashes=hs,
            can_save=True,
        ),
    )

    keys = store.batch_put_from_multi_buffers.call_args.args[0]
    full_hashes = [k.rsplit("@", 1)[-1] for k in keys if "@group:0" in k]
    swa_hashes = [k.rsplit("@", 1)[-1] for k in keys if "@group:1" in k]
    assert full_hashes == [hs[7].hex()]
    assert swa_hashes == [hs[7].hex()]


def test_store_sending_thread_kv_events_use_group_chunk_metadata():
    from vllm.v1.core.kv_cache_utils import BlockHash, maybe_convert_block_hash
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
    )

    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.return_value = [256, 256]

    full_spec = AttentionSpec(block_size=32, num_kv_heads=8, head_size=64, dtype=None)
    swa_spec = sliding_window_layer(
        block_size=8,
        num_kv_heads=8,
        head_size=64,
        dtype=None,
        sliding_window=8,
    )
    coord = mooncake_store_worker.MooncakeStoreCoordinator(
        [make_kv_cache_group(["L0"], full_spec), make_kv_cache_group(["L1"], swa_spec)],
        scheduler_block_size=32,
        hash_block_size=8,
    )

    db_full = _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=0),
        chunk_size=32,
        hash_block_size=8,
        block_len=512,
    )
    db_swa = _rank_local_db(
        KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=1),
        chunk_size=8,
        hash_block_size=8,
        block_len=128,
        buffers=(1,),
    )

    thread = _make_store_sending_thread(
        store,
        coord=coord,
        token_databases=[db_full, db_swa],
        block_size=32,
    )
    thread.enable_kv_event = True

    hs = [bytes([i + 1]) * 4 for i in range(4)]
    _run_store_req(
        thread,
        ReqMeta(
            req_id="r0",
            token_len_chunk=32,
            block_ids=([1], list(range(1, 5))),
            block_hashes=hs,
            can_save=True,
            token_ids=list(range(32)),
        ),
    )

    full_event, swa_event = thread.get_kv_events()
    assert full_event.group_idx == 0
    assert full_event.block_size == 32
    assert full_event.token_ids == list(range(32))
    # block_size=32 over hash_block_size=8 (scale 4): the chunk is keyed by its
    # last sub-hash, not the concatenation of all four.
    assert full_event.block_hashes == [maybe_convert_block_hash(BlockHash(hs[3]))]

    assert swa_event.group_idx == 1
    assert swa_event.block_size == 8
    assert swa_event.token_ids == list(range(24, 32))
    assert swa_event.block_hashes == [maybe_convert_block_hash(BlockHash(hs[3]))]


def _make_event_store_req(token_len: int, token_ids_start: int = 0) -> ReqMeta:
    num_blocks = token_len // 16
    return ReqMeta(
        req_id="r0",
        token_len_chunk=token_len,
        block_ids=(list(range(1, num_blocks + 1)),),
        block_hashes=[BlockHash(f"a{i}".encode()) for i in range(num_blocks)],
        can_save=True,
        token_ids=list(range(token_ids_start, token_len)),
        token_ids_start=token_ids_start,
    )


@pytest.mark.parametrize(
    ("saved_offset", "put_step", "exists", "stored_indices", "parent_indices"),
    [
        pytest.param(16, 1, [0, 0, 0], [1, 2, 3], [0, 1, 2], id="suffix"),
        pytest.param(0, 1, [1, 0, 1, 0], [1, 3], [0, 2], id="dedup-holes"),
        pytest.param(0, 2, [0, 0], [0, 2], [None, 1], id="tp-stride"),
    ],
)
def test_store_sending_thread_kv_events_use_request_chain_parents(
    saved_offset, put_step, exists, stored_indices, parent_indices
):
    store = MagicMock()
    store.batch_is_exist.return_value = exists
    store.batch_put_from_multi_buffers.return_value = [256] * len(stored_indices)
    thread = _make_store_sending_thread(store, put_step=put_step)
    thread.enable_kv_event = True

    thread._saved_offset["r0"] = saved_offset
    _run_store_req(thread, _make_event_store_req(64, saved_offset))

    events = thread.get_kv_events()
    assert [event.block_hashes for event in events] == [
        [maybe_convert_block_hash(BlockHash(f"a{i}".encode()))] for i in stored_indices
    ]
    assert [event.parent_block_hash for event in events] == [
        (None if i is None else maybe_convert_block_hash(BlockHash(f"a{i}".encode())))
        for i in parent_indices
    ]
    assert thread._retry_token_ids == {}


def test_store_sending_thread_kv_events_retry_without_covered_tokens():
    store = MagicMock()
    store.batch_is_exist.return_value = [0, 0]
    store.batch_put_from_multi_buffers.return_value = [256, 256]
    thread = _make_store_sending_thread(store)
    thread.enable_kv_event = True

    _run_store_req(thread, _make_event_store_req(32, 16))

    retry_event, suffix_event = thread.get_kv_events()
    assert retry_event.token_ids == []
    assert suffix_event.token_ids == list(range(16, 32))


@pytest.mark.parametrize("lookahead", [0, 5])
@pytest.mark.cpu_test
def test_store_sending_thread_kv_events_recover_suffix_after_put_failure(lookahead):
    store = MagicMock()
    store.batch_is_exist.side_effect = ([0], [0, 0])
    store.batch_put_from_multi_buffers.side_effect = ([-1], [256, 256])
    thread = _make_store_sending_thread(store)
    thread.enable_kv_event = True

    first = _make_event_store_req(16)
    first.num_hash_lookahead_tokens = lookahead
    first.token_ids = list(range(16 + lookahead))
    _run_store_req(thread, first)

    assert thread.get_kv_events() == []
    assert thread._retry_token_ids["r0"] == (0, list(range(16 + lookahead)))

    second = _make_event_store_req(32, 16)
    second.num_hash_lookahead_tokens = lookahead
    second.token_ids = list(range(16, 32 + lookahead))
    _run_store_req(thread, second)

    retry_event, suffix_event = thread.get_kv_events()
    assert retry_event.token_ids == list(range(16))
    assert suffix_event.token_ids == list(range(16, 32))
    assert retry_event.lookahead_token_ids == (
        [list(range(16, 16 + lookahead))] if lookahead else None
    )
    assert suffix_event.lookahead_token_ids == (
        [list(range(32, 32 + lookahead))] if lookahead else None
    )
    assert thread._retry_token_ids == {}
    assert thread._saved_offset["r0"] == 32


def _auto_set_ready_event(*args, **kwargs):
    """Side effect for mocked thread constructors that auto-sets ready_event."""
    for arg in args:
        if isinstance(arg, threading.Event):
            arg.set()
    for val in kwargs.values():
        if isinstance(val, threading.Event):
            val.set()
    return MagicMock()


def _register_with_mocked_threads(
    worker: mooncake_store_worker.MooncakeStoreWorker,
    kv_caches: "mooncake_store_worker.KVCacheMapping",
) -> None:
    """Call register_kv_caches with the I/O transfer threads mocked out."""
    prefix = "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker."
    with (
        patch(prefix + "KVCacheStoreSendingThread", side_effect=_auto_set_ready_event),
        patch(prefix + "KVCacheStoreRecvingThread", side_effect=_auto_set_ready_event),
    ):
        worker.register_kv_caches(kv_caches)


def _refresh_group_tp_replication_factors(
    worker: mooncake_store_worker.MooncakeStoreWorker,
) -> None:
    worker._kv_cache_config = as_single_stage(
        replace(
            worker._kv_cache_config,
            kv_cache_groups=list(worker._kv_cache_groups),
            pipeline_stages=(),
        )
    )
    worker._group_tp_replication_factors = (
        worker._compute_group_tp_replication_factors()
    )
    worker._init_lookup_key_prefixes()


def _rebuild_token_dbs(worker: mooncake_store_worker.MooncakeStoreWorker) -> None:
    """Rebuild the worker's rank-local token databases and lookup prefixes for
    its current KV cache groups."""
    worker._kv_cache_config = as_single_stage(
        replace(
            worker._kv_cache_config,
            kv_cache_groups=list(worker._kv_cache_groups),
            pipeline_stages=(),
        )
    )
    worker._group_tp_replication_factors = (
        worker._compute_group_tp_replication_factors()
    )
    worker.token_dbs = worker._build_token_databases(
        KeyMetadata("test-model", 0, 0, 0, (0, 2)), None
    )
    worker._init_lookup_key_prefixes()


def _make_bare_worker(
    *,
    num_gpu_blocks: int = 10,
    layer_names: tuple[str, ...] = ("layer0",),
    block_size: int = 16,
    kv_role: str = "kv_both",
    save_decode_cache: bool = False,
) -> mooncake_store_worker.MooncakeStoreWorker:
    """Construct a MooncakeStoreWorker via __new__, bypassing __init__.

    Sets only the attributes that register_kv_caches() reads so we can
    test the stride-based layout detection without a real
    MooncakeDistributedStore.
    """
    worker = object.__new__(mooncake_store_worker.MooncakeStoreWorker)
    worker.cache_config = MagicMock()
    worker.cache_config.num_gpu_blocks = num_gpu_blocks
    worker.store = MagicMock()
    worker.store_service = mooncake_store_worker.MooncakeStoreService(worker.store)
    worker.store.register_buffer.return_value = 0
    worker.kv_role = kv_role
    worker.can_put = kv_role in ("kv_producer", "kv_both") or save_decode_cache
    worker._capacity_only = False
    worker._selective_lease = None
    # __init__ reads these from the Mooncake extra config; none is set here.
    worker._store_ttls = (
        mooncake_store_worker._K31_SHORT_TAIL_TTL_S,
        mooncake_store_worker._K31_ALIGNED_STATE_TTL_S,
    )
    worker.block_size = block_size
    worker._is_hma_required = False
    worker.tp_rank = 0
    worker._tp_pcp_rank = 0
    worker.enable_kv_events = False
    worker.load_async = True
    worker._load_done = None
    worker._early_loads = None
    worker.kv_send_thread = None
    worker.kv_recv_threads = []
    worker.num_recv_threads = 1
    worker._device_regions = {}
    worker._released_regions = set()
    worker.finished_store_req = set()
    worker.tp_size = 1
    worker.store_tp_size = None
    worker.requested_store_chunk_size = None
    worker.num_kv_head = 1
    worker.pp_size = 1
    worker.pp_rank = 0
    # Minimal single-full-attention-group config so the coordinator-based
    # lookup path works (the connector no longer carries a legacy single-group
    # path; everything flows through the coordinator).
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheConfig,
        KVCacheTensor,
    )

    worker.disk_offload_buffer_budget_bytes = None
    worker.store_replicate_config = SimpleNamespace()
    worker.enable_group_semantics = False
    worker._supports_group_ids = False
    worker._kv_connector_stats_lock = threading.Lock()
    worker.kv_connector_stats = MooncakeStoreConnectorStats()

    spec = AttentionSpec(
        block_size=block_size, num_kv_heads=8, head_size=64, dtype=None
    )
    group = make_kv_cache_group(list(layer_names), spec)
    worker._kv_cache_config = KVCacheConfig(
        num_blocks=num_gpu_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=0,
                layers=group.layer_names,
                layer_stride=0,
                block_stride=0,
            )
        ],
        kv_cache_groups=[group],
    )
    worker._kv_cache_groups = [group]
    worker.pcp_size = 1
    worker.dcp_size = 1
    worker.hash_block_size = block_size
    worker.coord = mooncake_store_worker.MooncakeStoreCoordinator(
        worker._kv_cache_groups,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
    )
    # Pre-build a single-group token_dbs so lookup-only tests don't have to
    # call register_kv_caches.
    _rebuild_token_dbs(worker)
    return worker


@pytest.mark.parametrize("prefix_match_unit", [None, 8])
@pytest.mark.parametrize("dcp_world_size,mamba_block_size", [(1, 32), (8, 16)])
def test_mooncake_lookup_reuses_resolved_hash_checkpoint(
    prefix_match_unit, dcp_world_size, mamba_block_size
):
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
        coordinator as mooncake_coordinator,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.scheduler import (
        MooncakeStoreScheduler,
    )

    groups = [
        make_kv_cache_group(
            ["full"],
            AttentionSpec(
                block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
            ),
        ),
        make_kv_cache_group(
            ["mamba"],
            mamba_layer(
                block_size=mamba_block_size,
                shapes=(1, 1),
                dtypes=(torch.float32,),
                enable_prefix_caching=True,
            ),
        ),
    ]
    config = SimpleNamespace(
        num_hash_lookahead_tokens=0,
        speculative_config=None,
        kv_transfer_config=SimpleNamespace(
            kv_role="kv_both", kv_connector_extra_config={}
        ),
        kv_events_config=None,
        cache_config=SimpleNamespace(
            block_size=16,
            enable_prefix_caching=True,
            prefix_match_unit=prefix_match_unit,
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp_world_size, world_size=dcp_world_size
        ),
    )
    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
        "scheduler.LookupKeyClient"
    ):
        scheduler = MooncakeStoreScheduler(
            config,
            KVCacheConfig(
                num_blocks=128,
                kv_cache_tensors=[],
                kv_cache_groups=groups,
                # The hit alignment the engine core resolves for this config.
                cache_hit_alignment_tokens=prefix_match_unit or 16,
            ),
        )
    assert scheduler.enable_partial_hash_hits
    hash_block_size = prefix_match_unit or 16
    assert scheduler._hash_block_size == hash_block_size
    coordinator = mooncake_coordinator.MooncakeStoreCoordinator(
        groups,
        scheduler_block_size=math.lcm(16 * dcp_world_size, mamba_block_size),
        hash_block_size=hash_block_size,
        enable_partial_hash_hits=True,
    )
    hashes = [BlockHash(bytes([i]) * 16) for i in range(512 // hash_block_size)]
    pool = mooncake_coordinator.ExternalCachedBlockPool(
        hash_block_size=hash_block_size,
        exists={(group, bytes(h)) for group in range(2) for h in hashes},
    )
    _, hit = coordinator.find_longest_cache_hit(hashes, 511, pool)
    assert hit == 512 - hash_block_size


@pytest.mark.parametrize("alignment, expected", [(8, True), (32, False), (None, False)])
def test_scheduler_follows_core_hit_alignment(alignment, expected):
    """The store takes partial hits from core's resolved alignment, not from its
    own groups: these Mamba specs alone would allow them, but core may still
    keep hits on the block (e.g. for a sliding-window group it never sees)."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.scheduler import (
        MooncakeStoreScheduler,
    )

    groups = [
        make_kv_cache_group(
            ["full"],
            AttentionSpec(
                block_size=32, num_kv_heads=1, head_size=1, dtype=torch.float32
            ),
        ),
        make_kv_cache_group(
            ["mamba"],
            mamba_layer(
                block_size=32,
                shapes=(1, 1),
                dtypes=(torch.float32,),
                enable_prefix_caching=True,
            ),
        ),
    ]
    config = SimpleNamespace(
        num_hash_lookahead_tokens=0,
        speculative_config=None,
        kv_transfer_config=SimpleNamespace(
            kv_role="kv_both", kv_connector_extra_config={}
        ),
        kv_events_config=None,
        cache_config=SimpleNamespace(
            block_size=32, enable_prefix_caching=True, prefix_match_unit=8
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, world_size=1),
    )
    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
        "scheduler.LookupKeyClient"
    ):
        scheduler = MooncakeStoreScheduler(
            config,
            KVCacheConfig(
                num_blocks=128,
                kv_cache_tensors=[],
                kv_cache_groups=groups,
                cache_hit_alignment_tokens=alignment,
            ),
        )

    assert scheduler.enable_partial_hash_hits is expected
    assert scheduler._store_coord is not None
    assert scheduler._store_coord.enable_partial_hash_hits is expected


def test_lookup_key_prefixes_cover_dcp_rank_namespaces():
    worker = _make_bare_worker()
    worker.tp_size = 4
    worker.num_kv_head = 1
    worker.dcp_size = 4
    _refresh_group_tp_replication_factors(worker)

    assert worker._lookup_key_prefixes[0] == (
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0",
        "test-model@tp_rank:1@pcp0@dcp1@layers:0-2@group:0",
        "test-model@tp_rank:2@pcp0@dcp2@layers:0-2@group:0",
        "test-model@tp_rank:3@pcp0@dcp3@layers:0-2@group:0",
    )


def test_lookup_key_prefixes_cover_store_tp_shards():
    worker = _make_bare_worker()
    worker.store_tp_size = 4
    metadata = KeyMetadata(
        "test-model",
        0,
        0,
        0,
        (0, 2),
        group_id=0,
        store_namespace=_TP_SHARED_NAMESPACE,
    )
    worker.token_dbs = [
        ChunkedTokenDatabase(
            metadata,
            chunk_size=16,
            store_layout=HeadMajorStoreLayout(
                metadata,
                block_size=16,
                hash_block_size=16,
                local_tp_size=2,
                store_tp_size=4,
                tp_rank=0,
                layer_specs=(
                    AttentionSpec(
                        block_size=16,
                        num_kv_heads=4,
                        head_size=2,
                        dtype=torch.float16,
                    ),
                ),
            ),
        )
    ]
    worker._init_lookup_key_prefixes()

    assert worker._lookup_key_prefixes[0] == (
        *(_tp_shared_prefix(tp_rank) for tp_rank in range(4)),
    )


def test_lookup_key_prefixes_cover_pcp_rank_namespaces():
    worker = _make_bare_worker()
    worker.tp_size = 4
    worker.num_kv_head = 1
    worker.pcp_size = 2
    worker.dcp_size = 1
    _refresh_group_tp_replication_factors(worker)

    assert worker._lookup_key_prefixes[0] == (
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0",
        "test-model@tp_rank:0@pcp1@dcp0@layers:0-2@group:0",
    )


def test_lookup_key_prefixes_expand_tp_sharded_groups_per_rank():
    """Replicated attention needs one namespace; sharded Mamba needs every rank."""
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
    )

    worker = _make_bare_worker(block_size=16)
    worker.tp_size = 2
    worker.num_kv_head = 1
    fa = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    mamba = mamba_layer(
        block_size=16,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        enable_prefix_caching=True,
    )
    worker._kv_cache_groups = [
        make_kv_cache_group(["l0"], fa),
        make_kv_cache_group(["l1"], mamba),
    ]
    _rebuild_token_dbs(worker)

    assert worker._lookup_key_prefixes[0] == (
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0",
    )
    assert worker._lookup_key_prefixes[1] == (
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:1",
        "test-model@tp_rank:1@pcp0@dcp0@layers:0-2@group:1",
    )


def test_group_tp_replication_factors_mixed_mla_gqa_mamba():
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        MLAAttentionSpec,
    )

    worker = _make_bare_worker(block_size=16)
    worker.tp_size = 4
    worker.num_kv_head = 2
    mla = MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=None)
    gqa = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    mamba = mamba_layer(
        block_size=16,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        enable_prefix_caching=True,
    )
    worker._kv_cache_groups = [
        make_kv_cache_group(["l0"], mla),
        make_kv_cache_group(["l1"], gqa),
        make_kv_cache_group(["l2"], mamba),
    ]

    _rebuild_token_dbs(worker)
    assert worker._group_tp_replication_factors == (4, 2, 1)
    assert worker._lookup_key_prefixes[0] == (
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0",
    )
    assert worker._lookup_key_prefixes[1] == (
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:1",
        "test-model@tp_rank:1@pcp0@dcp0@layers:0-2@group:1",
    )
    assert worker._lookup_key_prefixes[2] == (
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:2",
        "test-model@tp_rank:1@pcp0@dcp0@layers:0-2@group:2",
        "test-model@tp_rank:2@pcp0@dcp0@layers:0-2@group:2",
        "test-model@tp_rank:3@pcp0@dcp0@layers:0-2@group:2",
    )


@pytest.mark.parametrize("spec_order", [("mla", "gqa"), ("gqa", "mla")])
def test_uniform_group_uses_common_inner_replication_factor(spec_order):
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        MLAAttentionSpec,
    )

    worker = _make_bare_worker(block_size=16)
    worker.tp_size = 4
    worker.num_kv_head = 2
    specs_by_name = {
        "mla": MLAAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=64, dtype=None
        ),
        "gqa": AttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=None),
    }
    inner_specs = {name: specs_by_name[name] for name in spec_order}
    worker._kv_cache_groups = [make_kv_cache_group_from_specs(inner_specs)]

    _refresh_group_tp_replication_factors(worker)

    assert worker._group_tp_replication_factors == (2,)
    assert worker._lookup_key_prefixes[0] == (
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0",
        "test-model@tp_rank:1@pcp0@dcp0@layers:0-2@group:0",
    )


def test_store_group_plans_cover_kimi_k3_and_deepseek_v4_specs(monkeypatch):
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    worker = _make_bare_worker(block_size=64)
    worker.tp_size = 4
    worker.tp_rank = 3
    worker.num_kv_head = 1
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", "DS")

    mla_specs = {
        name: MLAAttentionSpec(
            block_size=64,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.bfloat16,
            tokens_per_state=4,
            model_version="deepseek_v4",
        )
        for name in ("mla0", "mla1")
    }
    swa_specs = {
        name: MLAAttentionSpec(
            block_size=64,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.bfloat16,
            tokens_per_state=4,
            model_version="deepseek_v4",
        )
        for name in ("swa0", "swa1")
    }
    gdn = gdn_spec(
        block_size=64,
        shapes=((6, 3), (1, 2, 2)),
        dtypes=(torch.uint8, torch.uint8),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    groups = [
        make_kv_cache_group_from_specs(mla_specs),
        make_kv_cache_group_from_specs(
            swa_specs,
            SlidingWindowManager,
            SlidingWindowManager.config(sliding_window=128),
        ),
        make_kv_cache_group(["gdn"], gdn),
    ]

    plans = [
        worker._make_store_group_plan(
            group,
            requested_store_tp_size=4,
            attention_layout_cls=HeadMajorStoreLayout,
            replication_factor=worker._group_tp_replication_factor(group),
        )
        for group in groups
    ]

    assert all(plan is not None for plan in plans)
    assert [plan.layout_cls for plan in plans if plan is not None] == [
        HeadMajorStoreLayout,
        HeadMajorStoreLayout,
        MambaStoreLayout,
    ]
    assert [plan.store_shard_count for plan in plans if plan is not None] == [1, 1, 4]


def test_attention_store_plan_uses_value_schema():
    worker = _make_bare_worker(block_size=16)
    worker.tp_size = 2
    worker.tp_rank = 0
    worker.num_kv_head = 8

    def plan(dtype: torch.dtype, layout_cls):
        spec = AttentionSpec(
            block_size=16,
            num_kv_heads=4,
            head_size=64,
            dtype=dtype,
        )
        return worker._make_store_group_plan(
            make_kv_cache_group(["layer"], spec),
            requested_store_tp_size=4,
            attention_layout_cls=layout_cls,
            replication_factor=1,
        )

    head_major = plan(torch.bfloat16, HeadMajorStoreLayout)
    token_major = plan(torch.bfloat16, TokenMajorStoreLayout)
    fp8 = plan(torch.float8_e4m3fn, HeadMajorStoreLayout)

    assert head_major is not None and token_major is not None and fp8 is not None
    assert head_major.layout_cls.store_format == "attention_head_major"
    assert token_major.layout_cls.store_format == "attention_token_major"
    assert head_major.schema_fingerprint == token_major.schema_fingerprint
    assert head_major.schema_fingerprint != fp8.schema_fingerprint


def test_lookup_rejects_boundary_missing_one_mamba_shard():
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
    )

    worker = _make_bare_worker(block_size=16)
    worker.tp_size = 2
    worker.num_kv_head = 1
    fa = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    mamba = mamba_layer(
        block_size=16,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        enable_prefix_caching=True,
    )
    worker._kv_cache_groups = [
        make_kv_cache_group(["l0"], fa),
        make_kv_cache_group(["l1"], mamba),
    ]
    worker.coord = mooncake_store_worker.MooncakeStoreCoordinator(
        worker._kv_cache_groups,
        scheduler_block_size=16,
        hash_block_size=16,
    )
    _rebuild_token_dbs(worker)

    # 33 tokens for two 16-token blocks: the hit stops below the request end,
    # so the full-hit re-derivation stays out of the shard accounting.
    worker.store.batch_is_exist.side_effect = lambda keys: [1] * len(keys)
    assert _lookup(worker, 33, _hashes(b"h0", b"h1")).hit_length == 32

    worker.store.batch_is_exist.side_effect = lambda keys: [
        0 if "tp_rank:1" in k and "group:1" in k else 1 for k in keys
    ]
    assert _lookup(worker, 33, _hashes(b"h0", b"h1")).hit_length == 0


@pytest.mark.parametrize("mamba_block_size", [4, 16])
@pytest.mark.parametrize("missing_chunk, expected_hit", [(None, 32), (1, 0), (5, 16)])
def test_lookup_requires_all_attention_chunks_in_page(
    mamba_block_size, missing_chunk, expected_hit
):
    """A page-end key cannot hide an absent interior Store chunk."""
    worker = _make_bare_worker(block_size=16)
    worker.hash_block_size = 4
    worker._kv_cache_groups = [
        make_kv_cache_group(
            ["attention"],
            AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None),
        ),
        make_kv_cache_group(
            ["mamba"],
            mamba_layer(
                block_size=mamba_block_size,
                shapes=((1, 1),),
                dtypes=(torch.float32,),
                enable_prefix_caching=True,
            ),
        ),
    ]
    worker.token_dbs = [
        _rank_local_db(
            KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=group_id),
            chunk_size=chunk_size,
            hash_block_size=4,
        )
        for group_id, chunk_size in enumerate((4, mamba_block_size))
    ]
    worker.coord = mooncake_store_worker.MooncakeStoreCoordinator(
        worker._kv_cache_groups, scheduler_block_size=16, hash_block_size=4
    )
    _refresh_group_tp_replication_factors(worker)
    hashes = [BlockHash(f"h{i}".encode()) for i in range(8)]
    present = {
        f"@group:{group_id}@{block_hash.hex()}"
        for group_id in range(2)
        for index, block_hash in enumerate(hashes)
        if (group_id == 0 and index != missing_chunk)
        or (group_id == 1 and index in (3, 7))
    }
    worker.store.batch_is_exist.side_effect = lambda keys: [
        int(any(key.endswith(suffix) for suffix in present)) for key in keys
    ]

    assert _lookup(worker, 33, hashes).hit_length == expected_hit


def test_lookup_requires_all_dcp_rank_namespaces():
    worker = _make_bare_worker(block_size=16)
    worker.tp_size = 4
    worker.num_kv_head = 1
    worker.dcp_size = 4
    _refresh_group_tp_replication_factors(worker)
    worker.store.batch_is_exist.return_value = [1, 1, 0, 1]

    assert _lookup(worker, 16, _hashes(b"a0")).hit_length == 0
    assert worker.store.batch_is_exist.call_args.args[0] == [
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:0@6130",
        "test-model@tp_rank:1@pcp0@dcp1@layers:0-2@group:0@6130",
        "test-model@tp_rank:2@pcp0@dcp2@layers:0-2@group:0@6130",
        "test-model@tp_rank:3@pcp0@dcp3@layers:0-2@group:0@6130",
    ]


def test_lookup_partial_prefix_returns_first_hit_length():
    worker = _make_bare_worker()
    worker.store.batch_is_exist.return_value = [1, 1, 0]
    assert _lookup(worker, 48, _hashes(b"a0", b"a1", b"a2")).hit_length == 32


def test_lookup_partial_tail_uses_hash_alignment():
    """A stored sub-block tail can serve a request extending past it."""
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
    )

    worker = _make_bare_worker(block_size=16)
    full = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    mamba = mamba_layer(
        block_size=16,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        enable_prefix_caching=True,
    )
    worker._kv_cache_groups = [
        make_kv_cache_group(["full"], full),
        make_kv_cache_group(["mamba"], mamba),
    ]
    worker.hash_block_size = 4
    worker.coord = mooncake_store_worker.MooncakeStoreCoordinator(
        worker._kv_cache_groups,
        scheduler_block_size=16,
        hash_block_size=4,
        enable_partial_hash_hits=True,
    )
    _rebuild_token_dbs(worker)
    worker.store.batch_is_exist.return_value = [0, 0, 1, 0, 0, 1]

    assert _lookup(worker, 13, _hashes(b"h0", b"h1", b"h2")).hit_length == 12


def test_lookup_full_hit_reuses_existing_boundary():
    """A full hit is re-derived below the request end without another RPC."""
    worker = _make_bare_worker(block_size=16)
    worker.store.batch_is_exist.return_value = [1, 1]

    assert worker.lookup(32, _hashes(b"h0", b"h1")) == MooncakeLookupResult(
        hit_length=16,
        tail_key_boundaries=(TailKeyBoundary(group_id=0, num_tokens=16),),
    )
    assert worker.store.batch_is_exist.call_count == 1


def test_lookup_skips_tail_key_for_empty_chunked_local_window():
    from vllm.v1.core.single_type_kv_cache_manager import (
        ChunkedLocalAttentionManager,
    )

    worker = _make_bare_worker(block_size=16)
    worker._kv_cache_groups.append(
        make_kv_cache_group(
            ["local"],
            ChunkedLocalAttentionManager.layer_config(
                AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None),
                attention_chunk_size=32,
            ),
        )
    )
    worker.coord = mooncake_store_worker.MooncakeStoreCoordinator(
        worker._kv_cache_groups, scheduler_block_size=16, hash_block_size=16
    )
    _rebuild_token_dbs(worker)
    worker.store.batch_is_exist.side_effect = lambda keys: [
        int("@group:0@" in key) for key in keys
    ]

    result = _lookup(worker, 33, _hashes(b"h0", b"h1"))

    assert result.hit_length == 32
    assert result.tail_key_boundaries == (TailKeyBoundary(0, 32),)


@pytest.mark.parametrize(
    ("num_tokens", "drafter_pages"),
    [
        # (130 - 31) // 16 = 6: only the pages the first draft reads.
        (130, [6, 7]),
        # The first draft reads past the stored tokens: no drafter key.
        (200, []),
    ],
)
def test_lookup_asks_only_for_drafter_window_keys(num_tokens, drafter_pages):
    from vllm.v1.core.single_type_kv_cache_manager import (
        DFlashSlidingWindowManager,
    )

    worker = _make_bare_worker(block_size=16)
    worker._kv_cache_groups.append(
        make_kv_cache_group(
            ["drafter"],
            DFlashSlidingWindowManager.layer_config(
                AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None),
                sliding_window=32,
            ),
        )
    )
    worker.token_dbs = [
        _rank_local_db(
            KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=group_id),
            chunk_size=16,
            hash_block_size=16,
            buffers=(group_id,),
        )
        for group_id in range(2)
    ]
    worker.coord = mooncake_store_worker.MooncakeStoreCoordinator(
        worker._kv_cache_groups, scheduler_block_size=16, hash_block_size=16
    )
    _refresh_group_tp_replication_factors(worker)
    hashes = [BlockHash(f"h{i}".encode()) for i in range(8)]
    worker.store.batch_is_exist.side_effect = lambda keys: [1] * len(keys)

    result = worker.lookup(num_tokens, hashes)

    assert result.hit_length == 128
    keys = worker.store.batch_is_exist.call_args.args[0]
    assert [
        index
        for index, block_hash in enumerate(hashes)
        if any(key.endswith(f"@group:1@{block_hash.hex()}") for key in keys)
    ] == drafter_pages


def test_lookup_plan_resolves_group_tail_keys_from_existing_hashes():
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
    )

    worker = _make_bare_worker(block_size=16)
    full = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    mamba = mamba_layer(
        block_size=16,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        enable_prefix_caching=True,
    )
    worker._kv_cache_groups = [
        make_kv_cache_group(["full"], full),
        make_kv_cache_group(["mamba"], mamba),
    ]
    worker.hash_block_size = 4
    worker.coord = mooncake_store_worker.MooncakeStoreCoordinator(
        worker._kv_cache_groups,
        scheduler_block_size=16,
        hash_block_size=4,
        enable_partial_hash_hits=True,
    )
    _rebuild_token_dbs(worker)
    hashes = [BlockHash(f"h{i}".encode()) for i in range(6)]
    present = {
        (0, bytes(hashes[3])),
        (0, bytes(hashes[5])),
        (1, bytes(hashes[4])),
        # A later Mamba state also exists, but its exact hit-boundary hash
        # must win and therefore needs no override.
        (1, bytes(hashes[5])),
    }

    def exists(keys):
        return [
            int(
                any(
                    f"@group:{group_id}@{block_hash.hex()}" in key
                    for group_id, block_hash in present
                )
            )
            for key in keys
        ]

    worker.store.batch_is_exist.side_effect = exists

    result = _lookup(worker, 25, hashes)

    # Both groups load the exact key at the proven 24-token boundary.
    assert result.hit_length == 24
    assert result.tail_key_boundaries == (
        TailKeyBoundary(group_id=0, num_tokens=24),
        TailKeyBoundary(group_id=1, num_tokens=24),
    )


def test_lookup_plan_recovers_tail_key_after_multi_chunk_convergence():
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
    )

    worker = _make_bare_worker(block_size=16)
    full = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    mamba = mamba_layer(
        block_size=16,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        enable_prefix_caching=True,
    )
    worker._kv_cache_groups = [
        make_kv_cache_group(["full"], full),
        make_kv_cache_group(["mamba"], mamba),
    ]
    worker.hash_block_size = 4
    worker.coord = mooncake_store_worker.MooncakeStoreCoordinator(
        worker._kv_cache_groups,
        scheduler_block_size=16,
        hash_block_size=4,
        enable_partial_hash_hits=True,
    )
    _rebuild_token_dbs(worker)
    hashes = [BlockHash(f"h{i}".encode()) for i in range(12)]
    present = {
        (0, bytes(hashes[3])),
        (0, bytes(hashes[7])),
        (0, bytes(hashes[11])),
        (1, bytes(hashes[4])),
    }

    def exists(keys):
        return [
            int(
                any(
                    f"@group:{group_id}@{block_hash.hex()}" in key
                    for group_id, block_hash in present
                )
            )
            for key in keys
        ]

    worker.store.batch_is_exist.side_effect = exists

    result = _lookup(worker, 49, hashes)

    assert result.hit_length == 20
    assert result.tail_key_boundaries == (
        TailKeyBoundary(group_id=0, num_tokens=32),
        TailKeyBoundary(group_id=1, num_tokens=20),
    )


def test_lookup_full_hit_swa_degrades_when_no_stored_boundary_is_usable():
    """The motivating livelock: the producer of a 64-token prompt stored
    only its SWA tail window (blocks 2-3). The old arithmetic clamp turned
    the full hit into 48, whose SWA window needs the never-written block 1,
    so every load failed and the recompute re-entered the same lookup. The
    re-derivation must report that no stored boundary below the request end
    is usable."""
    worker = _make_bare_worker(block_size=16)
    swa = sliding_window_layer(
        block_size=16, num_kv_heads=8, head_size=64, dtype=None, sliding_window=32
    )
    worker._kv_cache_groups = [make_kv_cache_group(["layer0"], swa)]
    worker.coord = mooncake_store_worker.MooncakeStoreCoordinator(
        worker._kv_cache_groups,
        scheduler_block_size=worker.hash_block_size,
        hash_block_size=worker.hash_block_size,
    )
    worker.store.batch_is_exist.return_value = [0, 0, 1, 1]

    assert _lookup(worker, 64, _hashes(b"h0", b"h1", b"h2", b"h3")).hit_length == 0
    assert worker.store.batch_is_exist.call_count == 1


def test_lookup_swa_single_group_returns_full_when_tail_window_present():
    """Single-SWA, sliding_window=32 (= 2 blocks): producer stored only the
    tail. Coordinator-driven lookup returns full prefix even though the
    pre-window blocks are absent."""
    worker = _make_bare_worker(block_size=16)
    swa = sliding_window_layer(
        block_size=16, num_kv_heads=8, head_size=64, dtype=None, sliding_window=32
    )
    worker._kv_cache_groups = [make_kv_cache_group(["layer0"], swa)]
    worker.coord = mooncake_store_worker.MooncakeStoreCoordinator(
        worker._kv_cache_groups,
        scheduler_block_size=worker.hash_block_size,
        hash_block_size=worker.hash_block_size,
    )
    worker.store.batch_is_exist.return_value = [0, 0, 1, 1]
    assert _lookup(worker, 65, _hashes(b"h0", b"h1", b"h2", b"h3")).hit_length == 64


def test_lookup_checks_all_potential_swa_hit_boundaries():
    """Lookup should skip SWA chunks that can never validate a hit, but still
    check earlier aligned boundaries when sparse retention stores only the
    current request's replay boundary.
    """
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
    )

    worker = _make_bare_worker(block_size=8)
    full = AttentionSpec(block_size=32, num_kv_heads=8, head_size=64, dtype=None)
    swa = sliding_window_layer(
        block_size=8, num_kv_heads=8, head_size=64, dtype=None, sliding_window=8
    )
    worker._kv_cache_groups = [
        make_kv_cache_group(["full"], full),
        make_kv_cache_group(["swa"], swa),
    ]
    worker.coord = mooncake_store_worker.MooncakeStoreCoordinator(
        worker._kv_cache_groups,
        scheduler_block_size=32,
        hash_block_size=8,
        retention_interval=0,
    )
    _rebuild_token_dbs(worker)
    # Candidate order: 3 full-attention chunks, then SWA chunks 3, 7, 11.
    # Only the first full chunk and the SWA chunk ending at token 32 exist, so
    # lookup should recover a 32-token external prefix hit. A sparse
    # prompt-specific store mask for num_prompt_tokens=96 would only check SWA
    # chunk 7 and miss this earlier reusable prefix.
    worker.store.batch_is_exist.return_value = [1, 0, 0, 1, 0, 0]

    result = _lookup(
        worker,
        96,
        [BlockHash(f"h{i}".encode()) for i in range(12)],
    )

    assert result.hit_length == 32
    keys = worker.store.batch_is_exist.call_args.args[0]
    assert len(keys) == 6
    swa_keys = [key for key in keys if "@group:1@" in key]
    assert swa_keys == [
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:1@6833",
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:1@6837",
        "test-model@tp_rank:0@pcp0@dcp0@layers:0-2@group:1@683131",
    ]


def test_lookup_applies_swa_mask_before_accessing_hashes():
    """Lookup must apply the sparse SWA mask before touching group hashes, so
    false-mask chunks pay neither the hash access nor the key-construction cost.
    """
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
    )

    worker = _make_bare_worker(block_size=8)
    full = AttentionSpec(block_size=32, num_kv_heads=8, head_size=64, dtype=None)
    swa = sliding_window_layer(
        block_size=8, num_kv_heads=8, head_size=64, dtype=None, sliding_window=8
    )
    worker._kv_cache_groups = [
        make_kv_cache_group(["full"], full),
        make_kv_cache_group(["swa"], swa),
    ]
    worker.coord = mooncake_store_worker.MooncakeStoreCoordinator(
        worker._kv_cache_groups,
        scheduler_block_size=32,
        hash_block_size=8,
        retention_interval=0,
    )
    _rebuild_token_dbs(worker)

    block_hashes = _RecordingBlockHashes([f"h{i}".encode() for i in range(12)])
    accessed_before_rpc: list[int] = []

    def exists(keys):
        accessed_before_rpc.extend(block_hashes.accessed)
        return [0] * len(keys)

    worker.store.batch_is_exist.side_effect = exists

    worker.lookup(96, block_hashes)

    # Full-attention chunks (compact hashes at 3, 7, 11) plus only the reachable
    # SWA boundary tails (chunks 3, 7, 11) are hash-accessed. Every masked SWA
    # chunk in between is skipped before both the hash access and key build.
    assert accessed_before_rpc == [3, 7, 11, 3, 7, 11]


# ---------------------------------------------------------------------------
# register_kv_caches tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("save_decode_cache", [False, True])
def test_consumer_starts_send_thread_only_when_put_is_enabled(save_decode_cache):
    num_blocks = 10
    tensor = torch.zeros(num_blocks, 64, dtype=torch.float16)

    worker = _make_bare_worker(
        kv_role="kv_consumer", save_decode_cache=save_decode_cache
    )
    _register_with_mocked_threads(worker, {"layer0": tensor})
    assert (worker.kv_send_thread is not None) == save_decode_cache


def test_tp_shared_registration_follows_cache_group_layer_order():
    worker = _make_bare_worker(num_gpu_blocks=2)
    worker.store_tp_size = 2
    spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=8, dtype=torch.float16
    )
    worker._kv_cache_groups = [make_kv_cache_group(["second", "first"], spec)]
    db = MagicMock()
    worker.token_dbs = [db]
    first = torch.zeros((2, 1, 1, 8), dtype=torch.uint8)
    second = torch.ones_like(first)

    _register_with_mocked_threads(worker, {"first": first, "second": second})

    registered = db.store_layout.register_kv_caches.call_args.args[0]
    assert [cache.data_ptr() for cache in registered] == [
        second.data_ptr(),
        first.data_ptr(),
    ]


def test_start_load_kv_queues_async_load():
    w = _make_bare_worker()
    req = _make_load_req(
        "load-req",
        [b"h0", b"h1"],
        token_len=32,
    )
    assert req.load_spec is not None
    req.load_spec.token_len = 0
    meta = mooncake_store_worker.MooncakeStoreConnectorMetadata(set(), set())
    meta.add_request(req)

    w.start_load_kv(meta)

    assert req.load_spec.token_len == 32
    assert w.store_service.load_queue.get_nowait() is req


def test_putting_consumer_queues_decode_save():
    w = _make_bare_worker(kv_role="kv_consumer", save_decode_cache=True)
    send_thread = MagicMock()
    w.kv_send_thread = send_thread
    req = _make_store_req("decode-req", [b"h0", b"h1"])
    req.store_job_id = 1
    meta = mooncake_store_worker.MooncakeStoreConnectorMetadata(set(), set())
    meta.add_request(req)

    with patch.object(torch.cuda, "Event") as event_cls:
        event = event_cls.return_value
        w.wait_for_save(meta)

    event.record.assert_called_once_with()
    send_thread.add_request.assert_called_once_with(req)
    assert req.current_event is event


@pytest.mark.parametrize("layout", list(KVCacheLayout))
def test_register_kv_caches_shared_storage(layout: KVCacheLayout):
    num_blocks = 10
    num_layers = 2
    worker = _make_bare_worker(
        num_gpu_blocks=num_blocks, layer_names=("layer0", "__cross_layer__")
    )
    spec = AttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=8,
        dtype=torch.float16,
    )
    raw = torch.zeros(
        num_blocks * num_layers * spec.page_size_bytes,
        dtype=torch.int8,
    )
    caches = dense_kv_cache_views(raw, spec, num_blocks, num_layers, layout)

    _register_with_mocked_threads(
        worker,
        {"layer0": caches[0], "__cross_layer__": caches[1]},
    )

    addrs, sizes, _ = worker.token_dbs[0].store_layout.prepare_values(
        [(0, 16)], [3], [0]
    )
    if not layout.is_block_compact:
        # Each head group is its own segment, so a block spans L*H segments.
        heads = [cache[3, h] for cache in caches for h in range(cache.shape[1])]
        assert addrs == [[head.data_ptr() for head in heads]]
        assert sizes == [[head.nbytes for head in heads]]
    elif layout.is_layer_compact:
        assert addrs == [[cache[3].data_ptr() for cache in caches]]
        assert sizes == [[spec.page_size_bytes] * num_layers]
    else:
        # The layers of a block-outermost buffer are adjacent: one segment.
        assert addrs == [[caches[0][3].data_ptr()]]
        assert sizes == [[num_layers * spec.page_size_bytes]]
    worker.store.register_buffer.assert_called_once_with(raw.data_ptr(), raw.nbytes)


@pytest.mark.parametrize(
    "extra_config",
    [
        {},
        {"store_tp_size": 2},
        {"enable_store_tp_lcm": True, "prefill_tp_sizes": [1, 2]},
    ],
)
def test_register_kv_caches_uses_transfer_group_memory_domain(extra_config):
    """Host-source transfers address the host pool's blocks, with or without
    Store TP, whatever GPU caches are derived from them."""
    from vllm.v1.kv_cache_interface import (
        KVCacheConfig,
        KVCacheGroupRole,
        KVCacheTensor,
    )

    host_num_blocks = 4
    gpu_num_blocks = 2
    page_size = 32
    source_spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=1, dtype=torch.float16
    )
    indexer_spec = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float16
    )
    host_group = make_kv_cache_group(
        ["source"],
        source_spec,
        host_resident=True,
    )
    indexer_group = make_kv_cache_group(
        ["indexer"],
        indexer_spec,
        enable_kv_transfer=False,
        role=KVCacheGroupRole.HISPARSE_INDEXER,
    )
    host_bytes = host_num_blocks * source_spec.page_size_bytes
    config = KVCacheConfig(
        num_blocks=gpu_num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=host_bytes,
                layers=["source"],
                layer_stride=host_bytes,
                block_stride=source_spec.page_size_bytes,
                host_resident=True,
            ),
            KVCacheTensor(
                size=gpu_num_blocks * page_size,
                layers=["indexer"],
                layer_stride=gpu_num_blocks * page_size,
                block_stride=page_size,
            ),
        ],
        kv_cache_groups=[host_group, indexer_group],
        hisparse_host_num_blocks=host_num_blocks,
    )
    worker = _make_bare_worker(num_gpu_blocks=gpu_num_blocks)
    worker._kv_cache_config = as_single_stage(config)
    worker._kv_cache_groups = list(config.transfer_groups)
    worker.cache_config.prefix_match_unit = None
    assert isinstance(worker.cache_config.get_resolved_kv_cache_layout, MagicMock)
    worker.cache_config.get_resolved_kv_cache_layout.return_value = KVCacheLayout.BLNHC
    worker._group_tp_replication_factors = (
        worker._compute_group_tp_replication_factors()
    )
    worker.store_tp_size, _, plans = worker._select_store_layout(extra_config)
    worker.token_dbs = worker._build_token_databases(
        KeyMetadata("test-model", 0, 0, 0, (0, 2)), plans
    )
    layout = worker.token_dbs[0].store_layout
    if extra_config:
        assert worker.store_tp_size == 2
        assert isinstance(layout, TokenMajorStoreLayout)
    else:
        assert worker.store_tp_size is None
        assert isinstance(layout, RankLocalStoreLayout)
    # HiSparse keeps its host source layer by layer.
    raw = torch.zeros(host_bytes, dtype=torch.int8)
    (source,) = dense_kv_cache_views(
        raw, source_spec, host_num_blocks, 1, KVCacheLayout.LBNHC
    )
    indexer = torch.zeros(gpu_num_blocks, page_size, dtype=torch.uint8)

    _register_with_mocked_threads(
        worker,
        {"source": source, "indexer": indexer},
    )

    # The last host block lies beyond the GPU pool; its shards tile it.
    last = host_num_blocks - 1
    segments: list[tuple[int, int]] = []
    for shard in layout.local_shard_ids:
        addrs, sizes, _ = layout.prepare_values([(0, 16)], [last], [shard])
        segments += zip(addrs[0], sizes[0])
    end = source[last].data_ptr()
    for addr, size in sorted(segments):
        assert addr == end
        end += size
    assert end == source[last].data_ptr() + source_spec.page_size_bytes
    worker.store.register_buffer.assert_called_once_with(raw.data_ptr(), raw.nbytes)


def test_register_kv_caches_excludes_nonprefix_cacheable_layers():
    num_blocks = 2
    worker = _make_bare_worker(num_gpu_blocks=num_blocks)
    store_layout = MagicMock()
    worker.token_dbs[0].store_layout = store_layout
    full_cache = torch.zeros(num_blocks, 4, dtype=torch.float16)
    qsa_cache = torch.zeros(num_blocks, 4, dtype=torch.float16)

    _register_with_mocked_threads(
        worker,
        {"layer0": full_cache, "qsa": qsa_cache},
    )

    store_layout.register_kv_caches.assert_called_once()
    registered_caches, registered_num_blocks = (
        store_layout.register_kv_caches.call_args.args
    )
    assert registered_num_blocks == num_blocks
    assert len(registered_caches) == 1
    assert registered_caches[0] is full_cache
    worker.store.register_buffer.assert_called_once_with(
        full_cache.data_ptr(), full_cache.untyped_storage().nbytes()
    )


def test_register_kv_caches_uses_committed_block_count():
    """An extensible KV cache creates the connector with its committed block
    count while cache_config.num_gpu_blocks still holds the warmup size."""
    num_blocks = 6
    worker = _make_bare_worker(num_gpu_blocks=num_blocks)
    worker.cache_config.num_gpu_blocks = 16
    store_layout = MagicMock()
    worker.token_dbs[0].store_layout = store_layout
    cache = torch.zeros(num_blocks, 4, dtype=torch.float16)

    _register_with_mocked_threads(worker, {"layer0": cache})

    registered_caches, registered_num_blocks = (
        store_layout.register_kv_caches.call_args.args
    )
    assert registered_num_blocks == num_blocks
    assert registered_caches[0] is cache
    worker.store.register_buffer.assert_called_once_with(
        cache.data_ptr(), cache.untyped_storage().nbytes()
    )


def test_register_kv_caches_separate_head_groups():
    # LHBNC gives each head group its own region; the K/V split doubles heads.
    layout = KVCacheLayout.LHBNC
    num_blocks = 3
    num_layers = 2
    layer_names = ("layer0", "__cross_layer__")
    worker = _make_bare_worker(num_gpu_blocks=num_blocks, layer_names=layer_names)
    spec = AttentionSpec(
        block_size=4,
        num_kv_heads=2,
        head_size=8,
        dtype=torch.float16,
        num_head_slots=2,
        state_content_bytes=2 * 8 * 2,
    )
    raw = torch.zeros(
        num_blocks * num_layers * spec.page_size_bytes,
        dtype=torch.int8,
    )
    caches = dense_kv_cache_views(raw, spec, num_blocks, num_layers, layout)

    _register_with_mocked_threads(worker, dict(zip(layer_names, caches)))

    heads = [cache[1, h] for cache in caches for h in range(cache.shape[1])]
    addrs, sizes, _ = worker.token_dbs[0].store_layout.prepare_values(
        [(0, 16)], [1], [0]
    )
    assert addrs == [[head.data_ptr() for head in heads]]
    assert sizes == [[head.nbytes for head in heads]]
    worker.store.register_buffer.assert_called_once_with(raw.data_ptr(), raw.nbytes)


# ---------------------------------------------------------------------------
# Sleep mode: release / restore of the KV cache registration
# ---------------------------------------------------------------------------


class _FakeRegistrationStore:
    """Keeps the registered regions like the store; `fail` fails one region."""

    def __init__(self):
        self.registered: dict[int, int] = {}
        self.fail: tuple[str, int] | None = None

    def register_buffer(self, addr: int, length: int) -> int:
        if self.fail == ("register", addr) or addr in self.registered:
            return -1
        self.registered[addr] = length
        return 0

    def unregister_buffer(self, addr: int) -> int:
        if self.fail == ("unregister", addr) or addr not in self.registered:
            return -1
        del self.registered[addr]
        return 0


def _registered_worker(kind: str = "dense"):
    """A worker that registered its KV caches with a fake store, plus the device
    and host regions it registered."""
    layer_names = ("layer0", "__cross_layer__")
    worker = _make_bare_worker(num_gpu_blocks=2, layer_names=layer_names)
    if kind == "dense":  # two device regions
        worker.token_dbs[0].store_layout = MagicMock()
        caches = {n: torch.zeros(2, 4) for n in layer_names}
    else:  # one host region and one device region
        from vllm.v1.kv_cache_interface import KVCacheTensor

        spec = AttentionSpec(
            block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float16
        )
        config = KVCacheConfig(
            num_blocks=2,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=4 * 32,
                    layers=["source"],
                    layer_stride=4 * 32,
                    block_stride=32,
                    host_resident=True,
                ),
                KVCacheTensor(
                    size=2 * 32, layers=["layer0"], layer_stride=2 * 32, block_stride=32
                ),
            ],
            kv_cache_groups=[
                make_kv_cache_group(["source"], spec, host_resident=True),
                make_kv_cache_group(["layer0"], spec),
            ],
            hisparse_host_num_blocks=4,
        )
        worker._kv_cache_config = config
        worker._kv_cache_groups = list(config.transfer_groups)
        _rebuild_token_dbs(worker)
        caches = {
            "source": torch.zeros(4, 32, dtype=torch.uint8),
            "layer0": torch.zeros(2, 32, dtype=torch.uint8),
        }
    worker.store = _FakeRegistrationStore()
    _register_with_mocked_threads(worker, caches)
    worker.kv_send_thread = SimpleNamespace(request_queue=queue.Queue())
    host = {c.data_ptr(): c.nbytes for n, c in caches.items() if n == "source"}
    device = {c.data_ptr(): c.nbytes for n, c in caches.items() if n != "source"}
    return worker, device, host


def _enable_reuse(worker: mooncake_store_worker.MooncakeStoreWorker) -> None:
    worker._reuse_pd_transfer_engine = True


@pytest.mark.cpu_test
def test_reused_engine_skips_device_kv_registration():
    store_worker = _make_bare_worker(num_gpu_blocks=2)
    store_worker.token_dbs[0].store_layout = MagicMock()
    _enable_reuse(store_worker)
    _register_with_mocked_threads(store_worker, {"layer0": torch.zeros(2, 4)})
    store_worker.store.register_buffer.assert_not_called()
    assert store_worker._device_regions == {}


@pytest.mark.cpu_test
def test_reused_engine_registers_host_kv_only():
    from vllm.v1.kv_cache_interface import KVCacheTensor

    store_worker = _make_bare_worker(num_gpu_blocks=2)
    spec = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float16
    )
    config = KVCacheConfig(
        num_blocks=2,
        kv_cache_tensors=[
            KVCacheTensor(
                size=4 * 32,
                layers=["source"],
                layer_stride=4 * 32,
                block_stride=32,
                host_resident=True,
            ),
            KVCacheTensor(
                size=2 * 32, layers=["layer0"], layer_stride=2 * 32, block_stride=32
            ),
        ],
        kv_cache_groups=[
            make_kv_cache_group(["source"], spec, host_resident=True),
            make_kv_cache_group(["layer0"], spec),
        ],
        hisparse_host_num_blocks=4,
    )
    store_worker._kv_cache_config = config
    store_worker._kv_cache_groups = list(config.transfer_groups)
    _rebuild_token_dbs(store_worker)
    _enable_reuse(store_worker)
    caches = {
        "source": torch.zeros(4, 32, dtype=torch.uint8),
        "layer0": torch.zeros(2, 32, dtype=torch.uint8),
    }
    store_worker.store = _FakeRegistrationStore()
    _register_with_mocked_threads(store_worker, caches)
    assert store_worker.store.registered == {}
    assert store_worker._device_regions == {}


@pytest.mark.cpu_test
def test_reused_engine_sleep_cycle_is_noop():
    store_worker = _make_bare_worker(num_gpu_blocks=2)
    store_worker.token_dbs[0].store_layout = MagicMock()
    _enable_reuse(store_worker)
    _register_with_mocked_threads(store_worker, {"layer0": torch.zeros(2, 4)})
    store_worker.store.register_buffer.reset_mock()
    store_worker.unregister_kv_caches()
    store_worker.restore_kv_caches()
    store_worker.store.unregister_buffer.assert_not_called()
    store_worker.store.register_buffer.assert_not_called()


@pytest.mark.cpu_test
@pytest.mark.parametrize("kind", ["dense", "hisparse"])
def test_sleep_cycle_releases_and_restores_device_regions(kind: str):
    """Asleep, only host regions stay registered; waking registers the same
    device addresses and lengths again. Both calls are idempotent."""
    worker, device, host = _registered_worker(kind)
    assert device and worker.store.registered == device | host
    worker.restore_kv_caches()  # a wake-up without a sleep
    for _ in range(2):
        worker.unregister_kv_caches()
        worker.unregister_kv_caches()  # sleeping after a discard
        assert worker.store.registered == host
        worker.restore_kv_caches()
        worker.restore_kv_caches()  # a retried wake-up
        assert worker.store.registered == device | host


@pytest.mark.cpu_test
@pytest.mark.parametrize("op", ["unregister", "register"])
def test_failed_store_call_raises_and_retry_converges(op: str):
    """A failed region keeps its state and is the only one a retry touches."""
    worker, device, _ = _registered_worker()
    if op == "register":
        worker.unregister_kv_caches()
    step = worker.restore_kv_caches if op == "register" else worker.unregister_kv_caches
    _, failing = device
    worker.store.fail = (op, failing)
    with pytest.raises(RuntimeError, match=f"{op}_buffer failed"):
        step()
    assert (failing in worker.store.registered) == (op == "unregister")
    worker.store.fail = None
    step()
    assert worker.store.registered == (device if op == "register" else {})


@pytest.mark.cpu_test
def test_failed_kv_cache_registration_raises():
    """A region the store cannot register fails startup, as on wake-up."""
    worker = _make_bare_worker(num_gpu_blocks=2)
    worker.store = _FakeRegistrationStore()
    cache = torch.zeros(2, 4)
    worker.store.fail = ("register", cache.data_ptr())
    with pytest.raises(RuntimeError, match="register_buffer failed"):
        _register_with_mocked_threads(worker, {"layer0": cache})
    assert worker._device_regions == {}


# ---------------------------------------------------------------------------
# Dual-mode (embedded / standalone-store) config validation tests
# ---------------------------------------------------------------------------


def _make_config(**overrides):
    """Build a MooncakeStoreConfig with sensible defaults for validation tests.

    Required dataclass fields are populated; callers override only the field
    under test.
    """
    base = dict(
        metadata_server="http://metadata/endpoint",
        master_server_address="10.0.0.7:50051",
        protocol="rdma",
        device_name="mlx5_0",
    )
    base.update(overrides)
    return worker.MooncakeStoreConfig(**base)


@pytest.mark.cpu_test
@pytest.mark.parametrize("via_env", [False, True])
def test_config_load_preserves_subclass(tmp_path, monkeypatch, via_env):
    @dataclass
    class CustomConfig(mooncake_store.MooncakeStoreConfig):
        extension: str = "plugin"

    path = _write_mooncake_config(tmp_path, _p2p_store_config())
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", path)
    config = (
        CustomConfig.load_from_config() if via_env else CustomConfig.from_file(path)
    )
    assert isinstance(config, CustomConfig)
    assert config.extension == "plugin"
    assert config.global_segment_size == 4 * 1024**3


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "mode,segment,expected_size",
    [
        ("embedded", None, 4 * 1024**3),
        ("embedded", "512MB", 512 * 1024**2),
        ("standalone-store", "0", 0),
    ],
)
def test_config_environment_overrides(
    tmp_path, monkeypatch, mode, segment, expected_size
):
    monkeypatch.delenv("MOONCAKE_MASTER", raising=False)
    monkeypatch.delenv("MOONCAKE_GLOBAL_SEGMENT_SIZE", raising=False)
    path = _write_mooncake_config(tmp_path, _p2p_store_config(mode=mode))
    if segment is not None:
        monkeypatch.setenv("MOONCAKE_MASTER", "store.example:50051")
        monkeypatch.setenv("MOONCAKE_GLOBAL_SEGMENT_SIZE", segment)
    config = mooncake_store.MooncakeStoreConfig.from_file(path)
    assert config.master_server_address == (
        "store.example:50051" if segment is not None else "10.0.0.7:50051"
    )
    assert config.global_segment_size == expected_size
    assert config.local_buffer_size == 64 * 1024**2


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "segment,error", [("0", "embedded mode requires"), ("invalid", "Invalid format")]
)
def test_config_environment_override_validation(tmp_path, monkeypatch, segment, error):
    path = _write_mooncake_config(tmp_path, _p2p_store_config())
    monkeypatch.setenv("MOONCAKE_GLOBAL_SEGMENT_SIZE", segment)
    with pytest.raises(ValueError, match=error):
        mooncake_store.MooncakeStoreConfig.from_file(path)


@pytest.mark.cpu_test
@pytest.mark.parametrize("reuse_engine", [False, True])
def test_worker_setup_hook_preserves_transport(tmp_path, monkeypatch, reuse_engine):
    class CustomWorker(worker.MooncakeStoreWorker):
        def _setup_store(self, config):
            self.store = MagicMock(wraps=self.store)
            super()._setup_store(replace(config, local_buffer_size=128 * 1024**2))

    store = MagicMock()
    store.setup.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch)
    monkeypatch.delenv("MOONCAKE_REQUESTER_LOCAL_HOSTNAME", raising=False)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(tmp_path, _p2p_store_config(protocol="tcp")),
    )
    engine = MagicMock()
    inner_engine = engine.get_engine.return_value
    if reuse_engine:
        transfer_engine_registry.register_shared_transfer_engine(
            engine=engine, hostname="10.9.8.7", rpc_port=16000, protocol="rdma"
        )
    OPTConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        ffn_dim=128,
        word_embed_proj_dim=64,
    ).save_pretrained(tmp_path)
    config = create_vllm_config(
        model=str(tmp_path),
        kv_connector="MooncakeStoreConnector",
        kv_connector_extra_config={
            "cache_prefix": "",
            "reuse_pd_transfer_engine": reuse_engine,
        },
    )
    store_worker = CustomWorker(config, _make_kv_cache_config(num_kv_heads=4))
    assert store_worker.store is not store
    assert store_worker.store_service.store is store_worker.store
    assert store.setup.call_args.args == (
        "10.9.8.7:16000" if reuse_engine else "10.0.0.7",
        "" if reuse_engine else "P2PHANDSHAKE",
        4 * 1024**3,
        128 * 1024**2,
        "rdma" if reuse_engine else "tcp",
        "" if reuse_engine else "mlx5_0",
        "10.0.0.7:50051",
    )
    assert store.setup.call_args.kwargs == (
        {"engine": inner_engine} if reuse_engine else {}
    )


def test_config_defaults_to_embedded():
    """A JSON without explicit mode parses as embedded with 4 GiB segment."""
    cfg = _make_config()
    assert cfg.mode == "embedded"
    assert cfg.global_segment_size == mooncake_store.DEFAULT_GLOBAL_SEGMENT_SIZE
    assert cfg.local_buffer_size == mooncake_store.DEFAULT_LOCAL_BUFFER_SIZE
    assert cfg.enable_offload is False
    assert cfg.tenant_id == mooncake_store.DEFAULT_TENANT_ID


def test_config_pr40900_unchanged(tmp_path):
    """A literal PR-40900 config (no mode, no enable_offload, no preferred_segment)
    parses without raising and resolves to embedded mode."""
    config_path = _write_mooncake_config(
        tmp_path,
        {
            "metadata_server": "http://metadata/endpoint",
            "global_segment_size": "4GB",
            "local_buffer_size": "4GB",
            "protocol": "rdma",
            "device_name": "mlx5_0",
            "master_server_address": "10.0.0.7:50051",
        },
    )
    cfg = worker.MooncakeStoreConfig.from_file(config_path)
    assert cfg.mode == "embedded"
    assert cfg.global_segment_size == 4 * 1024**3
    assert cfg.local_buffer_size == 4 * 1024**3
    assert cfg.enable_offload is False
    assert cfg.tenant_id == mooncake_store.DEFAULT_TENANT_ID


def test_config_from_file_normalizes_tenant_id(tmp_path):
    config_path = _write_mooncake_config(
        tmp_path,
        {
            "metadata_server": "http://metadata/endpoint",
            "master_server_address": "10.0.0.7:50051",
            "tenant_id": "  tenant-a  ",
        },
    )

    cfg = worker.MooncakeStoreConfig.from_file(config_path)

    assert cfg.tenant_id == "tenant-a"


def test_config_from_file_normalizes_empty_tenant_id_to_default(tmp_path):
    config_path = _write_mooncake_config(
        tmp_path,
        {
            "metadata_server": "http://metadata/endpoint",
            "master_server_address": "10.0.0.7:50051",
            "tenant_id": "   ",
        },
    )

    cfg = worker.MooncakeStoreConfig.from_file(config_path)

    assert cfg.tenant_id == mooncake_store.DEFAULT_TENANT_ID


def test_config_from_file_rejects_non_string_tenant_id(tmp_path):
    config_path = _write_mooncake_config(
        tmp_path,
        {
            "metadata_server": "http://metadata/endpoint",
            "master_server_address": "10.0.0.7:50051",
            "tenant_id": False,
        },
    )

    with pytest.raises(TypeError, match="tenant_id must be a string or null"):
        worker.MooncakeStoreConfig.from_file(config_path)


def test_config_embedded_rejects_zero_segment():
    with pytest.raises(
        ValueError, match=r"embedded mode requires global_segment_size > 0"
    ):
        _make_config(mode="embedded", global_segment_size=0)


def test_config_standalone_store_rejects_nonzero_segment():
    with pytest.raises(
        ValueError,
        match=r"standalone-store mode requires global_segment_size == 0",
    ):
        _make_config(mode="standalone-store", global_segment_size=4 * 1024**3)


def test_config_standalone_store_accepts_zero_segment():
    cfg = _make_config(mode="standalone-store", global_segment_size=0)
    assert cfg.mode == "standalone-store"
    assert cfg.global_segment_size == 0


def test_config_unknown_mode():
    with pytest.raises(ValueError, match=r"unknown Mooncake mode"):
        _make_config(mode="something-else")


def test_config_zero_local_buffer():
    with pytest.raises(ValueError, match=r"local_buffer_size must be > 0"):
        _make_config(local_buffer_size=0)


# ---------------------------------------------------------------------------
# End-to-end topology tests
# Covers the two supported recipes:
#   (A) standalone-store mode + disk offload (mode="standalone-store",
#       segment=0, enable_offload=true, preferred_segment set)
#   (B) embedded mode + CPU only      (mode default, segment>0,
#       enable_offload=false, no preferred_segment)
# ---------------------------------------------------------------------------


def test_topology_standalone_store_with_disk_offload(tmp_path, monkeypatch):
    """standalone-store + disk: global_segment_size=0, enable_offload=True,
    preferred_segment set. Assert setup() positional args, ReplicateConfig
    wiring, and that the disk-offload buffer budget is allocated."""
    store = MagicMock()
    store.setup.return_value = 0
    fake_replicate_config_cls = _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "mode": "standalone-store",
                "metadata_server": "http://metadata/endpoint",
                "global_segment_size": 0,
                "local_buffer_size": "1GB",
                "protocol": "rdma",
                "device_name": "mlx5_0",
                "master_server_address": "10.0.0.7:50051",
                "enable_offload": True,
            },
        ),
    )

    w = worker.MooncakeStoreWorker(
        _make_vllm_config(extra_config={"preferred_segment": "10.0.0.7:50053"}),
        _make_kv_cache_config(),
    )

    # setup() receives global_segment_size=0 and the configured local buffer.
    assert store.setup.call_args.args == (
        "10.0.0.7",
        "http://metadata/endpoint",
        0,
        1024 * 1024 * 1024,
        "rdma",
        "mlx5_0",
        "10.0.0.7:50051",
    )
    assert store.setup.call_args.kwargs == {}
    # ReplicateConfig is built and carries the preferred_segment.
    assert isinstance(w.store_replicate_config, fake_replicate_config_cls)
    assert w.store_replicate_config.preferred_segment == "10.0.0.7:50053"
    # Disk-offload staging budget is allocated (enable_offload=True).
    assert w.disk_offload_buffer_budget_bytes is not None
    assert w.disk_offload_buffer_budget_bytes > 0


def test_topology_embedded_cpu_only(tmp_path, monkeypatch):
    """Embedded + CPU-only: no mode key (defaults to embedded),
    global_segment_size>0, enable_offload absent, no preferred_segment.
    This is the PR-40900 baseline recipe."""
    store = MagicMock()
    store.setup.return_value = 0
    fake_replicate_config_cls = _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "http://metadata/endpoint",
                "global_segment_size": "4GB",
                "local_buffer_size": "4GB",
                "protocol": "rdma",
                "device_name": "mlx5_0",
                "master_server_address": "10.0.0.7:50051",
            },
        ),
    )

    w = worker.MooncakeStoreWorker(_make_vllm_config(), _make_kv_cache_config())

    # setup() receives global_segment_size=4 GiB (rank contributes a segment).
    assert store.setup.call_args.args == (
        "10.0.0.7",
        "http://metadata/endpoint",
        4 * 1024 * 1024 * 1024,
        4 * 1024 * 1024 * 1024,
        "rdma",
        "mlx5_0",
        "10.0.0.7:50051",
    )
    assert store.setup.call_args.kwargs == {}
    # No preferred_segment — ReplicateConfig is default-constructed (so the
    # preferred_segment field keeps its default value).
    assert w.preferred_segment is None
    assert isinstance(w.store_replicate_config, fake_replicate_config_cls)
    assert w.store_replicate_config.preferred_segment == ""
    # No disk budget — enable_offload was absent (defaults to False).
    assert w.disk_offload_buffer_budget_bytes is None


def _create_store_client_for_tenant_test(consumer):
    if consumer == "ec":
        from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.store_client import (  # noqa: E501
            create_mooncake_embedding_store_client,
        )

        return create_mooncake_embedding_store_client()
    return worker.MooncakeStoreWorker(
        _make_vllm_config(rank=1), _make_kv_cache_config()
    )


@pytest.mark.parametrize("consumer", ["kv", "ec"])
def test_topology_forwards_non_default_tenant_id(tmp_path, monkeypatch, consumer):
    store = MagicMock()
    store.setup.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "http://metadata/endpoint",
                "global_segment_size": "4GB",
                "local_buffer_size": "4GB",
                "protocol": "rdma",
                "device_name": "mlx5_0",
                "master_server_address": "10.0.0.7:50051",
                "tenant_id": "  tenant-a  ",
            },
        ),
    )

    _create_store_client_for_tenant_test(consumer)

    assert store.setup.call_args.kwargs == {"tenant_id": "tenant-a"}


@pytest.mark.parametrize("consumer", ["kv", "ec"])
def test_non_default_tenant_preserves_setup_type_error(tmp_path, monkeypatch, consumer):
    store = MagicMock()
    setup_error = TypeError(
        "setup(): incompatible function arguments; "
        "supported signature includes tenant_id"
    )
    store.setup.side_effect = setup_error
    _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "http://metadata/endpoint",
                "global_segment_size": "4GB",
                "local_buffer_size": "4GB",
                "protocol": "rdma",
                "device_name": "mlx5_0",
                "master_server_address": "10.0.0.7:50051",
                "tenant_id": "tenant-a",
            },
        ),
    )

    with pytest.raises(TypeError) as exc_info:
        _create_store_client_for_tenant_test(consumer)

    assert exc_info.value is setup_error


# ---------------------------------------------------------------------------
# Stats/metrics tests (PR-35 port)
# ---------------------------------------------------------------------------


def test_mooncake_store_stats_aggregate_reduce():
    stats = MooncakeStoreConnectorStats()
    stats.record_operation("save_put", 0.01, 2, num_bytes=128)
    other = MooncakeStoreConnectorStats()
    other.record_operation(
        "save_put",
        0.03,
        1,
        num_bytes=64,
        status="error",
        num_failed_keys=1,
    )

    reduced = stats.aggregate(other).reduce()

    assert reduced["save_put_count"] == 2
    assert reduced["save_put_total_keys"] == 3
    assert reduced["save_put_total_bytes"] == 192
    assert reduced["save_put_failed_keys"] == 1
    assert reduced["save_put_error_count"] == 1


def test_worker_get_kv_connector_stats_resets_after_read():
    worker = _make_bare_worker()
    worker._record_kv_connector_operation(
        "save_put",
        0.01,
        2,
        num_bytes=128,
    )

    stats = worker.get_kv_connector_stats()

    assert isinstance(stats, MooncakeStoreConnectorStats)
    assert stats.data["save_put"][0]["num_bytes"] == 128
    assert worker.get_kv_connector_stats() is None


@pytest.mark.parametrize("results", [[1, 1], [-900, -900], [1, -901], []])
def test_lookup_records_results_and_failure_status(results):
    worker = _make_bare_worker()
    worker.store.batch_is_exist.return_value = results
    result = worker.lookup(33, _hashes(b"a0", b"a1"))
    stats = worker.get_kv_connector_stats()
    failed = len(results) != 2 or any(value < 0 for value in results)
    assert isinstance(stats, MooncakeStoreConnectorStats)
    if failed:
        assert result is None
        assert stats.data["lookup_exists"][0]["status"] != "ok"
    else:
        assert result is not None
        assert result.hit_length == 32
        assert stats.data["lookup_exists"][0]["status"] == "ok"
    assert stats.data["lookup_exists"][0]["num_keys"] == 2


def test_store_worker_close_releases_store():
    worker = _make_bare_worker()
    store = worker.store

    worker.close()

    store.close.assert_called_once_with()
    assert worker.store is None


def test_store_worker_close_is_idempotent():
    worker = _make_bare_worker()
    store = worker.store

    worker.close()
    worker.close()

    # Second call short-circuits because store was already released.
    store.close.assert_called_once_with()


def test_store_worker_close_swallows_store_errors():
    worker = _make_bare_worker()
    worker.store.close.side_effect = RuntimeError("boom")

    # A failure tearing down the store must not propagate out of close().
    worker.close()

    assert worker.store is None


def test_blob_block_hashes_wire_roundtrip():
    """The lookup wire format sends a `hash_len` frame plus the raw hashes
    concatenated back-to-back; the server rebuilds them through a zero-copy
    `BlobBlockHashes` view over the frame buffer."""
    hashes = [BlockHash(bytes([i]) * 16) for i in range(5)]
    hash_len = len(hashes[0])

    # Client side (LookupKeyClient._lookup): flat payload frame.
    blob = b"".join(hashes)

    # Server side (LookupKeyServer): view over the frame buffer (a memoryview),
    # never materializing the full hash list upfront.
    view = BlobBlockHashes(memoryview(blob), hash_len)

    assert len(view) == 5
    assert list(view) == hashes  # default Sequence iter terminates via IndexError
    assert [bytes(h) for h in view] == hashes
    assert bytes(view[-1]) == hashes[-1]
    assert [bytes(h) for h in view[1:3]] == hashes[1:3]
    with pytest.raises(IndexError):
        _ = view[5]


def test_blob_block_hashes_empty():
    """Empty lookups send hash_len=0 and an empty payload."""
    view = BlobBlockHashes(memoryview(b""), 0)
    assert len(view) == 0
    assert list(view) == []


@contextlib.contextmanager
def _blocked_sdk(
    store: MagicMock,
    method: str,
    result: list[int],
    run: Callable[[], object],
    *,
    keys: list[str] | None = None,
) -> Generator[None]:
    entered, release = threading.Event(), threading.Event()
    sdk_call = getattr(store, method)

    def blocked(requested_keys: list[str], *_: object) -> list[int]:
        if keys is not None and requested_keys != keys:
            return sdk_call.return_value
        entered.set()
        assert release.wait(5)
        return result

    sdk_call.side_effect = blocked
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(run)
        try:
            assert entered.wait(5)
            yield
        finally:
            release.set()
            future.result(timeout=5)


def _parked_load() -> tuple[
    Scheduler, Request, int, list[KVCacheBlock], SchedulerOutput
]:
    scheduler = create_scheduler(num_blocks=16, use_kv_connector=mock_kv(32, True))
    scheduler.recompute_kv_load_failures = True
    (request,) = create_requests(1, num_tokens=64, req_ids=["load"])
    scheduler.add_request(request)
    free_before = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    output = scheduler.schedule()
    blocks = list(scheduler.kv_cache_manager.get_blocks(request.request_id).blocks[0])
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    return scheduler, request, free_before, blocks, output


@pytest.mark.parametrize(
    "failure,request_level_errors",
    [("sdk_error", False), ("exception", True), ("planning_error", False)],
)
def test_failed_get_frees_hbm_and_request_recomputes(
    failure: str, request_level_errors: bool, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    scheduler, request, free_before, old_blocks, output = _parked_load()
    pool = scheduler.kv_cache_manager.block_pool
    store = MagicMock()
    if failure == "exception":
        store.batch_get_into_multi_buffers.side_effect = RuntimeError("unavailable")
    else:
        store.batch_get_into_multi_buffers.return_value = [-900, -900]
    receiver = _make_store_recving_thread(store, is_hma_required=request_level_errors)
    load = _make_load_req(request.request_id, [b"h0", b"h1"], token_len=32)
    load.block_ids = ([block.block_id for block in old_blocks],)
    if failure == "planning_error":
        monkeypatch.setattr(
            receiver.coord,
            "load_mask",
            MagicMock(side_effect=RuntimeError("invalid load plan")),
        )
    receiver._handle_request(load)
    aggregator = KVOutputAggregator(expected_finished_count=2)
    first_rank = create_model_runner_output(
        [],
        finished_recving=receiver.get_and_clear_finished_requests(),
        failed_recving=receiver.get_and_clear_failed_requests(),
        invalid_block_ids=receiver.get_and_clear_block_ids_with_load_errors(),
    )
    combined = aggregator.aggregate([first_rank, create_model_runner_output([])])
    scheduler.update_from_output(output, combined)
    assert all(block.ref_cnt > 0 for block in old_blocks)
    waiting_output = scheduler.schedule()
    combined = aggregator.aggregate(
        [
            create_model_runner_output([], finished_recving={request.request_id}),
            create_model_runner_output([]),
        ]
    )
    scheduler.update_from_output(waiting_output, combined)
    # Check promotion before recompute can reuse the released block IDs.
    assert scheduler.connector is not None
    assert scheduler._handle_blocked_waiting_request(request)
    assert request.status == RequestStatus.WAITING
    assert all(block.ref_cnt == 0 for block in old_blocks)
    assert pool.get_num_free_blocks() == free_before
    retried = scheduler.schedule()
    assert request.status == RequestStatus.RUNNING
    assert retried.num_scheduled_tokens[request.request_id] == 64
    assert retried.scheduled_new_reqs[0].num_computed_tokens == 0
    assert store.batch_get_into_multi_buffers.call_count == (
        0 if failure == "planning_error" else 1
    )


def test_aborted_request_keeps_hbm_until_native_get_returns(monkeypatch):
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    scheduler, request, free_before, blocks, output = _parked_load()
    store = MagicMock()
    receiver = _make_store_recving_thread(store)
    load = _make_load_req(request.request_id, [b"h0", b"h1"], token_len=32)
    load.block_ids = ([block.block_id for block in blocks],)
    with _blocked_sdk(
        store,
        "batch_get_into_multi_buffers",
        [-900, -900],
        lambda: receiver._handle_request(load),
    ):
        scheduler.finish_requests([request.request_id], RequestStatus.FINISHED_ABORTED)
        assert all(block.ref_cnt > 0 for block in blocks)
        assert receiver.get_and_clear_finished_requests() == set()
    scheduler.update_from_output(
        output,
        create_model_runner_output(
            [],
            finished_recving=receiver.get_and_clear_finished_requests(),
            failed_recving=receiver.get_and_clear_failed_requests(),
            invalid_block_ids=receiver.get_and_clear_block_ids_with_load_errors(),
        ),
    )
    assert all(block.ref_cnt == 0 for block in blocks)
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free_before


@pytest.fixture
def mla_store_worker_factory(tmp_path, monkeypatch):
    """Use real cache/config objects with the store and communication I/O stubbed."""
    import vllm.distributed as distributed
    from vllm.config import (
        CacheConfig,
        DeviceConfig,
        KVTransferConfig,
        ModelConfig,
        ParallelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed import parallel_state
    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    model_dir = tmp_path / "mla-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v2",
                "architectures": ["DeepseekV2ForCausalLM"],
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 8,
                "num_key_value_heads": 1,
                "vocab_size": 256,
                "max_position_embeddings": 65536,
                "kv_lora_rank": 32,
                "qk_nope_head_dim": 4,
                "qk_rope_head_dim": 4,
                "v_head_dim": 8,
                "intermediate_size": 128,
            }
        )
    )
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "P2PHANDSHAKE",
                "master_server_address": "127.0.0.1:50051",
                "protocol": "tcp",
                "global_segment_size": 1024,
                "local_buffer_size": 1024,
            },
        ),
    )
    store = MagicMock()
    store.setup.return_value = store.register_buffer.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda *args: "gloo")
    monkeypatch.setattr(
        torch.distributed, "new_group", lambda *args, **kwargs: object()
    )
    monkeypatch.setattr(worker, "make_zmq_socket", lambda *args, **kwargs: MagicMock())
    # Transfer and lookup objects are constructed; no transport threads run.
    monkeypatch.setattr(
        threading.Thread,
        "start",
        lambda t: t.ready_event.set() if hasattr(t, "ready_event") else None,
    )
    created = []

    def make(
        tp,
        pcp,
        dcp,
        rank,
        *,
        window=512,
        layout="LBNHC",
        interleave=1,
        store_options=None,
        register=False,
        window_sharded=False,
        mixed_full=False,
        mla=True,
    ):
        world_size = tp * pcp
        monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
        monkeypatch.setattr(
            torch.distributed, "get_world_size", lambda *args: world_size
        )
        dcp_order = [p * tp + t for t in range(tp) for p in range(pcp)]
        rank_sets = {
            "tp": [list(range(p * tp, (p + 1) * tp)) for p in range(pcp)],
            "pcp": [[p * tp + t for p in range(pcp)] for t in range(tp)],
            "dcp": [sorted(dcp_order[i : i + dcp]) for i in range(0, world_size, dcp)],
            "pp": [[i] for i in range(world_size)],
            "world": [list(range(world_size))],
        }
        groups = {
            name: GroupCoordinator(ranks, 0, "gloo", False)
            for name, ranks in rank_sets.items()
        }
        for module in (distributed, parallel_state, worker):
            for name, group in groups.items():
                getter = f"get_{name}_group"
                if hasattr(module, getter):
                    monkeypatch.setattr(module, getter, lambda g=group: g)
        monkeypatch.setattr(
            worker, "get_tensor_model_parallel_rank", lambda: groups["tp"].rank_in_group
        )
        monkeypatch.setattr(worker, "get_tensor_model_parallel_world_size", lambda: tp)
        cache_config = CacheConfig(block_size=128, enable_prefix_caching=True)
        cache_config.kv_cache_layout = layout
        selected_model = model_dir
        if not mla:
            selected_model = tmp_path / "gqa-model"
            selected_model.mkdir(exist_ok=True)
            (selected_model / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "llama",
                        "architectures": ["LlamaForCausalLM"],
                        "hidden_size": 128,
                        "intermediate_size": 128,
                        "num_hidden_layers": 2,
                        "num_attention_heads": 16,
                        "num_key_value_heads": 2,
                        "vocab_size": 256,
                        "max_position_embeddings": 65536,
                    }
                )
            )
        config = VllmConfig(
            model_config=ModelConfig(
                model=str(selected_model), dtype="bfloat16", enforce_eager=True
            ),
            cache_config=cache_config,
            device_config=DeviceConfig("cpu"),
            parallel_config=ParallelConfig(
                tensor_parallel_size=tp,
                prefill_context_parallel_size=pcp,
                decode_context_parallel_size=dcp,
                cp_kv_cache_interleave_size=interleave,
                rank=rank,
                distributed_executor_backend="mp",
            ),
            kv_transfer_config=KVTransferConfig(
                kv_connector="MooncakeStoreConnector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "cache_prefix": "shared",
                    **(store_options or {}),
                },
            ),
        )
        full = MLAAttentionSpec(
            block_size=128, num_kv_heads=1, head_size=36, dtype=torch.uint8
        )
        full_layers = {"model.layers.0.self_attn": full}
        if mixed_full:
            full_layers["model.layers.0.other"] = AttentionSpec(
                block_size=128, num_kv_heads=1, head_size=8, dtype=torch.uint8
            )
        groups_to_store = [make_kv_cache_group_from_specs(full_layers)]
        if mla:
            groups_to_store.append(
                make_kv_cache_group_from_specs(
                    {
                        "model.layers.1.self_attn": replace(
                            full, dcp_sharded=window_sharded
                        )
                    },
                    manager_config=SlidingWindowManager.config(sliding_window=window),
                )
            )
        else:
            gqa = AttentionSpec(
                block_size=128,
                num_kv_heads=max(1, 2 // tp),
                head_size=8,
                dtype=torch.uint8,
            )
            groups_to_store = [
                make_kv_cache_group_from_specs(
                    {f"model.layers.{layer}.self_attn": gqa for layer in range(2)}
                )
            ]
        cache = as_single_stage(
            KVCacheConfig(
                num_blocks=8, kv_cache_tensors=[], kv_cache_groups=groups_to_store
            )
        )
        store_connector.MooncakeStoreConnector._validate_kv_cache_config(config, cache)
        with set_current_vllm_config(config):
            result = worker.MooncakeStoreWorker(config, cache)
            if register:
                result.register_kv_caches(
                    {
                        name: torch.zeros((8, spec.page_size_bytes), dtype=torch.uint8)
                        for group in cache.kv_cache_groups
                        for name, spec in group.kv_cache_specs.items()
                    }
                )
        created.append(result)
        return result

    yield make
    for item in created:
        if item.lookup_server is not None:
            item.lookup_server.close()
            item.lookup_server.ctx.term()


@pytest.mark.parametrize("dcp", [4, 8])
@pytest.mark.parametrize(
    "store_options",
    [
        {},
        {"store_tp_size": 8},
        {"enable_store_tp_lcm": True, "prefill_tp_sizes": [1, 8]},
    ],
)
def test_hybrid_mla_disagg_keys_and_put_ownership(
    mla_store_worker_factory, dcp, store_options
):
    reference = None
    topologies = (
        [(1, 4), (2, 2), (4, 1), (2, 4)]
        if dcp == 4
        else [(1, 8), (2, 4), (4, 2), (8, 1)]
    )
    for tp, pcp in topologies:
        world_size = tp * pcp
        ranks = [
            mla_store_worker_factory(
                tp, pcp, dcp, rank, store_options=store_options, register=True
            )
            for rank in range(world_size)
        ]
        if dcp == world_size:
            assert [r.dcp_rank for r in ranks] == list(range(world_size))
        h = BlockHash(b"h" * 32)
        keys = [
            {r.token_dbs[group].store_layout.key_for(0, h) for r in ranks}
            for group in range(2)
        ]
        assert [len(group) for group in keys] == [dcp, 1]
        shard_keys = {
            r.dcp_rank: r.token_dbs[0].store_layout.key_for(0, h) for r in ranks
        }
        assert reference is None or (keys, shard_keys) == reference
        reference = keys, shard_keys
        normal = [Counter(), Counter()]
        boundary = [Counter(), Counter()]
        for rank in ranks:
            sender = rank.kv_send_thread
            assert sender is not None
            token_len = 8 * rank.coord.lcm_block_size
            hashes = [
                BlockHash(i.to_bytes(32, "little"))
                for i in range(token_len // rank.hash_block_size)
            ]
            for group, db in enumerate(rank.token_dbs):
                stride, phase = sender._put_stride_and_phase(group)
                normal[group].update(
                    db.store_layout.key_for(0, block_hash)
                    for _, _, block_hash in db.process_tokens(
                        token_len, hashes, put_step=stride, put_step_rank=phase
                    )
                )
            req = ReqMeta(
                "boundary",
                token_len,
                ([1], [1]),
                hashes,
                boundary_puts=[BoundaryPut(g, 1, token_len) for g in range(2)],
            )
            for key, _, _, metadata in sender._boundary_puts(req):
                boundary[metadata.group_id].update([key])
            rank.store.batch_is_exist.side_effect = lambda candidates: (
                [1] * len(candidates)
            )
            hit = rank.lookup(token_len, hashes)
            assert hit is not None and hit.hit_length > 0
            probed = {
                key.rsplit("@", 1)[0]
                for key in rank.store.batch_is_exist.call_args.args[0]
            }
            assert probed == {key.rsplit("@", 1)[0] for group in keys for key in group}
        assert [len(group) for group in normal] == [
            dcp * 8,
            token_len // ranks[0].token_dbs[1].chunk_size,
        ]
        assert [len(group) for group in boundary] == [dcp, 1]
        assert all(
            count == 1 for group in [*normal, *boundary] for count in group.values()
        )
        events = store_connector.MooncakeStoreKVEvents(
            world_size, ranks[0].group_tp_replication_factors
        )
        full_event, window_event = [_make_block_stored(group_idx=g) for g in range(2)]
        events.add_events([window_event, *([full_event] * (dcp - 1))])
        assert events.pop_common_events() == [window_event]
        events.add_events([full_event])
        assert events.pop_common_events() == [full_event]

    for rejected in ({"window_sharded": True}, {"mixed_full": True}):
        with pytest.raises(ValueError, match="PCP > 1"):
            mla_store_worker_factory(1, dcp, dcp, 0, **rejected)
    gqa_topologies = [(2, dcp), (2 * dcp, 1)]
    for tp, pcp in gqa_topologies:
        gqa_ranks = [
            mla_store_worker_factory(tp, pcp, dcp, rank, mla=False)
            for rank in range(tp * pcp)
        ]
        expected = {
            r.token_dbs[0].store_layout.key_for(0, h).rsplit("@", 1)[0]
            for r in gqa_ranks
        }
        for rank in gqa_ranks:
            token_len = 8 * rank.coord.lcm_block_size
            hashes = [h] * (token_len // rank.hash_block_size)
            rank.store.batch_is_exist.side_effect = lambda keys: [1] * len(keys)
            assert rank.lookup(token_len, hashes) is not None
            assert {
                key.rsplit("@", 1)[0]
                for key in rank.store.batch_is_exist.call_args.args[0]
            } == expected


@pytest.mark.parametrize(
    "change,changed_groups",
    [
        ({"layout": "BLNHC"}, {0, 1}),
        ({"window": 1024}, {1}),
        ({"interleave": 2}, {0}),
        ({"dcp": 4}, {0}),
    ],
)
def test_shared_mla_keys_isolate_incompatible_layouts(
    mla_store_worker_factory, change, changed_groups
):
    base = mla_store_worker_factory(8, 1, 8, 0)
    other = mla_store_worker_factory(
        8, 1, change.get("dcp", 8), 0, **{k: v for k, v in change.items() if k != "dcp"}
    )
    h = BlockHash(b"h" * 32)
    assert {
        g
        for g in range(2)
        if base.token_dbs[g].store_layout.key_for(0, h)
        != other.token_dbs[g].store_layout.key_for(0, h)
    } == changed_groups


def test_tail_collector_does_not_retry_not_found_and_counts_codes(
    _idle_tail_collector, monkeypatch
):
    # STORE-EVICT s5: -704 (NOT_FOUND) is final; -706 (HAS_LEASE) retries and
    # is counted as exhausted once MAX_ATTEMPTS refusals are made.
    monkeypatch.delenv("VLLM_K31_STORE_RM_STATS", raising=False)
    codes = {"k1": 0, "k2": -704, "k3": -706}
    store = MagicMock(spec=["batch_remove"])
    store.batch_remove.side_effect = lambda keys: [codes[k] for k in keys]
    collector = mooncake_store_worker._ConsumedTailCollector(
        mooncake_store_worker.MooncakeStoreService(store),
        lambda *a, **kw: None,
        delay_s=0.0,
    )
    logged = []
    monkeypatch.setattr(
        mooncake_store_worker.logger,
        "info",
        lambda msg, *args: logged.append(msg % args),
    )
    t0 = time.monotonic()
    collector.add(["k1", "k2", "k3"])
    collector.remove_due(t0 + 1.0)
    for attempt in range(1, collector.MAX_ATTEMPTS + 1):
        collector.remove_due(t0 + 1.0 + attempt * (collector.RETRY_INTERVAL_S + 1))

    assert [c.args[0] for c in store.batch_remove.call_args_list] == [
        ["k1", "k2", "k3"],
        ["k3"],
        ["k3"],
        ["k3"],
    ]
    assert collector._codes_first == {0: 1, -704: 1, -706: 1}
    assert collector._codes_retry == {-706: 3}
    assert collector._exhausted == {-706: 1}
    assert collector._not_retried == 1
    # 1 + 3 x 31 s > 60 s: one cumulative line was logged
    assert len(logged) == 1 and "tail_remove result codes" in logged[0]


def test_tail_collector_rm_stats_off_is_stock(_idle_tail_collector, monkeypatch):
    monkeypatch.setenv("VLLM_K31_STORE_RM_STATS", "0")
    store = MagicMock(spec=["batch_remove"])
    store.batch_remove.side_effect = lambda keys: [-704] * len(keys)
    collector = mooncake_store_worker._ConsumedTailCollector(
        mooncake_store_worker.MooncakeStoreService(store),
        lambda *a, **kw: None,
        delay_s=0.0,
    )
    t0 = time.monotonic()
    collector.add(["k1"])
    collector.remove_due(t0 + 1.0)
    for attempt in range(1, collector.MAX_ATTEMPTS + 1):
        collector.remove_due(t0 + 1.0 + attempt * (collector.RETRY_INTERVAL_S + 1))
    assert len(store.batch_remove.call_args_list) == collector.MAX_ATTEMPTS
    assert not collector._codes_first


class _PathMountStore:
    def mount_segment(self, path, size, offset=0, protocol="tcp", location=""):
        """Mounts a file: (path: str, size: int) -> dict."""
        raise AssertionError("a path mount must not be used for GPU memory")


class _BufferMountStore:
    def __init__(self):
        self.mounted = []

    def mount_segment(self, *, buffer_ptr, size, protocol, location):
        """Mounts a buffer: (buffer_ptr: int, size: int) -> dict."""
        self.mounted.append((buffer_ptr, size, protocol, location))
        return {"ret": 0, "segment_ids": ["seg0"]}

    def unmount_segment(self, segment_ids):
        assert segment_ids == ["seg0"]
        self.mounted.clear()
        return 0


class _ForkMountStore(_BufferMountStore):
    def mount_segment(self, path, size):
        """Mounts a file: (path: str, size: int) -> dict."""
        raise AssertionError("a path mount must not be used for GPU memory")

    def mount_buffer_segment(self, ptr, size, protocol, location):
        return _BufferMountStore.mount_segment(
            self, buffer_ptr=ptr, size=size, protocol=protocol, location=location
        )


@pytest.mark.parametrize("store_cls", [_BufferMountStore, _ForkMountStore])
def test_gpu_segment_mounts_an_aligned_window_and_keeps_the_guard(
    monkeypatch, store_cls
):
    """An "auto" segment takes the free memory beyond the guard and 1 GiB, at a
    2 MiB-aligned address inside a buffer that lives until the unmount."""
    monkeypatch.setenv("K31P_GPUSEG_GIB", "auto")
    monkeypatch.setenv("K31P_GPUSEG_GUARD_GIB", "2")
    align = 2 << 20
    size = 4 * align
    free = size + 3 * gpu_segment.GiB + 123
    empty = torch.empty
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.accelerator, "get_memory_info", lambda: (free, 2 * free))
    monkeypatch.setattr(torch, "empty", lambda n, dtype, device: empty(n, dtype=dtype))
    store = store_cls()
    segment = gpu_segment.GpuSegment()
    segment.mount(store, "rdma")

    ((ptr, mounted_size, protocol, location),) = store.mounted
    assert (mounted_size, protocol, location) == (size, "rdma", "*")
    assert ptr % align == 0
    base = segment.buffer.data_ptr()
    assert base <= ptr and ptr + size <= base + segment.buffer.numel()

    segment.unmount(store)
    assert store.mounted == [] and segment.buffer is None


def test_gpu_segment_needs_a_buffer_mount(monkeypatch):
    """A Mooncake that only mounts file paths gets no segment."""
    monkeypatch.setenv("K31P_GPUSEG_GIB", "auto")
    segment = gpu_segment.GpuSegment()
    segment.mount(_PathMountStore(), "rdma")
    assert segment.buffer is None
