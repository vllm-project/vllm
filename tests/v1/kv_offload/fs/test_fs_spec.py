# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for FSOffloadingSpec."""

import dataclasses
import os
from pathlib import Path
from typing import NamedTuple
from unittest.mock import MagicMock

import pytest
import torch

from tests.v1.kv_offload.conftest import make_offloading_config
from vllm.config.kv_transfer import KVCacheAccess, KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    TransferJob,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    GPULoadStoreSpec,
    ReqContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.config import OffloadAccessMode
from vllm.v1.kv_offload.factory import OffloadingSpecFactory
from vllm.v1.kv_offload.fs.common import FSLoadStoreSpec
from vllm.v1.kv_offload.fs.spec import FSOffloadingSpec
from vllm.v1.kv_offload.fs.worker import FSOffloadingWorker


def _make_spec(root_dir, **extra_config) -> FSOffloadingSpec:
    return FSOffloadingSpec(
        make_offloading_config(
            spec_name="FSOffloadingSpec",
            cpu_bytes_to_use=None,
            extra_config={"root_dir": str(root_dir), **extra_config},
        )
    )


@pytest.mark.parametrize(
    "access_mode, can_read, can_write",
    [
        (None, True, True),
        ("readwrite", True, True),
        ("read", True, False),
        ("write", False, True),
    ],
)
def test_access_mode_sets_direction(tmp_path, access_mode, can_read, can_write):
    """FSOffloadingSpec takes direction from access_mode alone, defaulting to
    readwrite, and exposes the flags the connector scheduler gates lookups
    and store jobs on."""
    extra_config = {} if access_mode is None else {"access_mode": access_mode}
    spec = _make_spec(tmp_path, **extra_config)

    assert spec.access_mode is OffloadAccessMode(access_mode or "readwrite")
    assert spec.access_mode.can_read is can_read
    assert spec.access_mode.can_write is can_write


def test_rejects_canonical_layout(tmp_path):
    """FS workers write local per-rank pages, so a canonical namespace shared
    by all TP ranks would let ranks load each other's KV; fail at startup."""
    config = dataclasses.replace(
        make_offloading_config(
            spec_name="FSOffloadingSpec",
            cpu_bytes_to_use=None,
            rank=1,
            world_size=2,
            canonical_layout=True,
            is_parallelism_agnostic=True,
            extra_config={"root_dir": str(tmp_path)},
        ),
        kv_cache_layout="LBHNC",
    )
    with pytest.raises(ValueError, match="canonical_layout is not supported"):
        OffloadingSpecFactory.create_spec(config)


@pytest.mark.parametrize("access_mode", ["both", "ro", ""])
def test_invalid_access_mode_raises_at_construction(tmp_path, access_mode):
    with pytest.raises(ValueError, match="Invalid access_mode"):
        _make_spec(tmp_path, access_mode=access_mode)


def test_read_mode_does_not_gate_the_manager(tmp_path):
    """Direction is enforced by the connector scheduler, which issues no store
    job for a manager that cannot write. The manager keeps no direction state
    of its own, so it still accepts a store if called directly."""
    spec = _make_spec(tmp_path, access_mode="read")
    manager = spec.get_manager(None)
    key = make_offload_key(b"block-hash", 0)

    output = manager.prepare_store(
        [key], ReqContext(req_id="r1"), trigger=StoreTrigger.ON_COMPUTE
    )

    assert output is not None
    assert output.keys_to_store == [key]


@pytest.mark.parametrize(
    "fs_backend, access",
    [("gds", KVCacheAccess.IN_PROCESS), ("hipfile", KVCacheAccess.REGISTERS)],
)
def test_backend_declares_its_kv_cache_access(tmp_path, fs_backend, access):
    """The hipFile backend cannot transfer the extensible KV cache, so it
    declares, through the connector, the access that turns it off on ROCm."""
    config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "spec_name": "FSOffloadingSpec",
            "fs_backend": fs_backend,
            "root_dir": str(tmp_path),
        },
    )

    assert config.kv_cache_access() is access


_STORE_JOB_ID = 1
_STORE_KEY = make_offload_key(b"mla-chunk", 0)


class _RankStore(NamedTuple):
    mapped_path: str
    payload: bytes
    attempts: list[str]
    early_acks: int
    late_acks: int


class _Done:
    def done(self) -> bool:
        return True

    def result(self, timeout: float | None = None) -> None:
        return None


class _PublishingFSWorker(FSOffloadingWorker):
    """Writes a store to the mapper path and counts every attempt.

    An existing file is left untouched, matching the direct FS worker: the
    attempt still counts, because that is the write the rank published.
    """

    def __init__(self, file_mapper, payload: bytes):
        super().__init__(
            file_mapper=file_mapper,
            blocks_per_file=file_mapper.fields["blocks_per_file"],
        )
        self._payload = payload
        self.attempts: list[str] = []

    def submit_io(self, file_ops, is_store, ready_event):
        if is_store:
            for path, _ops in file_ops:
                self.attempts.append(path)
                if os.path.exists(path):
                    continue
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as handle:
                    handle.write(self._payload)
        return [_Done() for _ in file_ops]


class _HostEvent:
    def record(self, stream=None) -> None:
        return None


def _ack_count(meta) -> int:
    if meta is None:
        return 0
    return meta.completed_jobs.get(_STORE_JOB_ID, 0)


def _fs_spec(root, *, rank: int, world_size: int, replicated: bool) -> FSOffloadingSpec:
    return FSOffloadingSpec(
        make_offloading_config(
            spec_name="FSOffloadingSpec",
            cpu_bytes_to_use=None,
            rank=rank,
            world_size=world_size,
            local_world_size=world_size,
            tp_size=world_size,
            replicated_layout=replicated,
            extra_config={"root_dir": str(root)},
        )
    )


def _run_store_group(
    root, *, world_size: int, replicated: bool, monkeypatch
) -> list[_RankStore]:
    """Each rank prepares one store and publishes whatever the connector queues."""
    monkeypatch.setattr(
        "vllm.v1.kv_offload.fs.worker.torch.Event",
        lambda *args, **kwargs: _HostEvent(),
    )
    page_size = 64
    tensor = torch.zeros(2, page_size, dtype=torch.int8)
    kv_caches = CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(tensor=tensor, page_size_bytes=page_size)],
        group_data_refs=[
            [CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=page_size)]
        ],
    )
    store = OffloadingConnectorMetadata(
        load_jobs={},
        store_jobs={
            _STORE_JOB_ID: TransferJob(
                req_id="req",
                src_spec=GPULoadStoreSpec([0], group_sizes=(1,), block_indices=(0,)),
                dst_spec=FSLoadStoreSpec([_STORE_KEY]),
            )
        },
    )
    outcomes: list[_RankStore] = []
    for rank in range(world_size):
        spec = _fs_spec(root, rank=rank, world_size=world_size, replicated=replicated)
        payload = bytes([rank + 1])
        publisher = _PublishingFSWorker(spec.file_mapper, payload)
        connector = OffloadingConnectorWorker(
            spec=spec,
            vllm_config=MagicMock(),
            kv_cache_config=KVCacheConfig(
                num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]
            ),
        )
        connector.worker = publisher
        connector._kv_caches = kv_caches
        try:
            connector.prepare_store_kv(store)
            early = connector.build_connector_worker_meta()
            connector.start_kv_transfers(
                OffloadingConnectorMetadata(load_jobs={}, store_jobs={})
            )
            connector.get_finished(set())
            late = connector.build_connector_worker_meta()
        finally:
            connector.shutdown()
        outcomes.append(
            _RankStore(
                mapped_path=spec.file_mapper.get_file_name(_STORE_KEY),
                payload=payload,
                attempts=list(publisher.attempts),
                early_acks=_ack_count(early),
                late_acks=_ack_count(late),
            )
        )
    return outcomes


@pytest.mark.parametrize("world_size", [2, 4])
def test_replicated_mla_tp_publishes_shared_file_from_one_rank(
    tmp_path, monkeypatch, world_size
):
    """MLA TP collapses onto one _r0 file. Only rank 0 publishes it.

    Other ranks still ack the store before that write finishes, so the
    scheduler's pending count, which starts at world size, reaches zero
    only after every rank has reported.
    """
    outcomes = _run_store_group(
        tmp_path, world_size=world_size, replicated=True, monkeypatch=monkeypatch
    )

    paths = [outcome.mapped_path for outcome in outcomes]
    assert len(set(paths)) == 1
    shared = paths[0]
    assert "_r0/" in shared
    attempts = [path for outcome in outcomes for path in outcome.attempts]
    assert attempts == [shared]
    assert Path(shared).read_bytes() == outcomes[0].payload
    assert outcomes[0].early_acks == 0
    assert outcomes[0].late_acks == 1
    assert all(
        outcome.attempts == [] and outcome.early_acks == 1 and outcome.late_acks == 0
        for outcome in outcomes[1:]
    )
    assert sum(outcome.early_acks for outcome in outcomes) == world_size - 1
    assert sum(outcome.early_acks + outcome.late_acks for outcome in outcomes) == (
        world_size
    )


def test_non_replicated_tp_publishes_per_rank_files(tmp_path, monkeypatch):
    """Without a replicated layout, each TP rank keeps and publishes its file."""
    world_size = 2
    outcomes = _run_store_group(
        tmp_path, world_size=world_size, replicated=False, monkeypatch=monkeypatch
    )

    paths = [outcome.mapped_path for outcome in outcomes]
    assert len(set(paths)) == world_size
    for rank, outcome in enumerate(outcomes):
        assert f"_r{rank}/" in outcome.mapped_path
        assert outcome.attempts == [outcome.mapped_path]
        assert Path(outcome.mapped_path).read_bytes() == outcome.payload
        assert outcome.early_acks == 0
        assert outcome.late_acks == 1
    assert sum(outcome.early_acks for outcome in outcomes) == 0
    assert sum(outcome.late_acks for outcome in outcomes) == world_size
