# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading
from collections.abc import Callable
from unittest.mock import MagicMock

import pytest
import torch

from vllm.platforms import current_platform


@pytest.fixture(autouse=True)
def _mock_cpu_backend_block_sizes(monkeypatch):
    """Mock the CPU attention backend's kernel block-size declaration.

    Connector unit tests exercise transfer logic, never the attention
    kernel, and hard-code block_size=16. On CPU-only machines
    `CPUAttentionBackend` declares `MultipleOf(32)` (#54042), so every
    worker construction would fail in `select_common_block_size` before
    reaching the code under test.
    """
    if not current_platform.is_cpu():
        return
    from vllm.v1.attention.backend import MultipleOf
    from vllm.v1.attention.backends.cpu_attn import CPUAttentionBackend

    monkeypatch.setattr(
        CPUAttentionBackend,
        "get_supported_kernel_block_sizes",
        staticmethod(lambda kv_cache_spec=None: [MultipleOf(16)]),
    )


@pytest.fixture(autouse=True)
def _fake_remote_layer_meta_tensors(monkeypatch):
    """Remote metadata under test advertises no views, so stand in for them
    (see `fake_remote_layer_meta_tensors`)."""
    from tests.v1.kv_connector.unit.utils import fake_remote_layer_meta_tensors
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        NixlBaseConnectorWorker,
    )

    tp_byte_ranges = NixlBaseConnectorWorker._tp_byte_ranges

    def with_remote_views(self, meta, regions, remote_tp_size, *args, **kwargs):
        fake_remote_layer_meta_tensors(self, meta, regions, remote_tp_size)
        return tp_byte_ranges(self, meta, regions, remote_tp_size, *args, **kwargs)

    monkeypatch.setattr(NixlBaseConnectorWorker, "_tp_byte_ranges", with_remote_views)


@pytest.fixture
def _make_store_sending_thread():
    from tests.v1.kv_connector.unit.offloading_connector.utils import (
        make_kv_cache_group,
    )
    from tests.v1.kv_connector.unit.test_mooncake_store_layout import (
        _rank_local_layout,
    )
    from tests.v1.kv_connector.unit.utils import _TestRequestQueue
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
        worker as mooncake_store_worker,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
        ChunkedTokenDatabase,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (
        KeyMetadata,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec

    # Keep the backing storage alive for the lifetime of the fixture.
    cache = torch.zeros((256, 256), dtype=torch.uint8, device="cpu")

    def create(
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
            spec = AttentionSpec(
                block_size=16, num_kv_heads=8, head_size=64, dtype=None
            )
            coord = mooncake_store_worker.MooncakeStoreCoordinator(
                [make_kv_cache_group(["layer0"], spec)],
                scheduler_block_size=16,
                hash_block_size=16,
            )
        if token_databases is None:
            metadata = KeyMetadata("test-model", 0, 0, 0, (0, 2))
            layout = _rank_local_layout(
                [cache], len(cache), metadata=metadata, block_size=16
            )
            token_databases = [
                ChunkedTokenDatabase(metadata, chunk_size=16, store_layout=layout)
            ]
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

    return create
