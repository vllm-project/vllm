# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for FSOffloadingSpec's access_mode configuration."""

import dataclasses

import pytest
import torch

from tests.v1.kv_offload.conftest import make_offloading_config
from vllm.config.kv_transfer import KVCacheAccess, KVTransferConfig
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    CanonicalPageMapping,
    CompletedTransfer,
    CopyRun,
    Locality,
    Medium,
    OffloadingEvent,
    ReqContext,
    StepEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.config import OffloadAccessMode
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.spec import FSOffloadingSpec, map_pages_as_is
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec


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


# slot_offset, num_ranks and rank_index of a rank that writes its file alone
_ALONE = (0, 1, 0)


@pytest.mark.parametrize(
    "changes, whole_row, layouts",
    [
        ({}, True, [(0, 2, 0), (2 * 4096, 2, 1)]),
        (
            {"replicated_layout": True, "worker_kv_bytes_per_block": 4096 + 512},
            True,
            [_ALONE] * 2,
        ),
        (
            {"canonical_layout": True, "canonical_kv_replicas": 2},
            True,
            [(0, 2, 0), (0, 2, 1)],
        ),
        ({"world_size": 1, "rank": 1, "per_rank_engine": True}, True, [_ALONE]),
        ({"worker_kv_bytes_per_block": 4096 + 512}, False, [_ALONE] * 2),
    ],
)
def test_ranks_write_the_tier_file_or_one_file_each(
    tmp_path, changes, whole_row, layouts
):
    """The tier loads any file that has its name and is as long as its row. A file with
    one rank's part must have neither."""
    kwargs = {
        "rank": 0,
        "world_size": 2,
        "single_host": True,
        "worker_kv_bytes_per_block": 4096,
        "blocks_per_chunk": 2,
        "extra_config": {"root_dir": str(tmp_path)},
    } | changes
    specs = [
        FSOffloadingSpec(make_offloading_config(**kwargs | {"rank": rank}))
        for rank in range(kwargs["rank"], kwargs["rank"] + kwargs["world_size"])
    ]
    tier = TieringOffloadingSpec(make_offloading_config(**kwargs))
    tier_mapper = FileMapper.from_offloading_spec(
        str(tmp_path), tier, tier.blocks_per_chunk, parallel_agnostic=True
    )
    key = make_offload_key(b"block-hash", 0)
    names = [spec.file_mapper.get_file_name(key) for spec in specs]

    actual = [spec.file_layout for spec in specs]
    assert [(x.slot_offset, x.num_ranks, x.rank_index) for x in actual] == layouts
    assert {x.min_size for x in actual} == {tier.kv_bytes_per_chunk if whole_row else 0}
    assert (tier_mapper.get_file_name(key) in names) is whole_row
    assert len(set(names)) == (1 if whole_row else 2)
    # A disk hit needs exactly the files that the ranks write.
    mapper = specs[0].file_mapper
    probed = [mapper.get_file_names([key], rank)[0] for rank in mapper.ranks]
    assert probed == list(dict.fromkeys(names))


@pytest.mark.parametrize("canonical_layout, slot", [(False, 4096), (True, 2 * 4096)])
def test_worker_must_fit_its_slot_in_a_shared_file(tmp_path, canonical_layout, slot):
    config = make_offloading_config(
        worker_kv_bytes_per_block=4096,
        world_size=2,
        single_host=True,
        canonical_layout=canonical_layout,
        extra_config={"root_dir": str(tmp_path)},
    )
    tensor = CanonicalKVCacheTensor(torch.empty(0), slot + 4096)
    kv_caches = CanonicalKVCaches([tensor], [[CanonicalKVCacheRef(0, slot + 4096)]])
    with pytest.raises(ValueError, match=f"room for {slot}"):
        FSOffloadingSpec(config).get_worker(map_pages_as_is(kv_caches))


def test_canonical_layout_needs_all_ranks_on_one_host(tmp_path):
    """All ranks write one file."""
    config = make_offloading_config(
        world_size=2, canonical_layout=True, extra_config={"root_dir": str(tmp_path)}
    )
    with pytest.raises(ValueError, match="on one host"):
        FSOffloadingSpec(config)


def test_canonical_layout_needs_portable_pages(tmp_path):
    """Files under the name that all TP sizes share must not depend on one."""
    config = make_offloading_config(
        canonical_layout=True,
        is_parallelism_agnostic=True,
        extra_config={"root_dir": str(tmp_path)},
    )
    mapping = CanonicalPageMapping(8, 8, (CopyRun(0, 0, 8, 1, 8, 8),), 1, 0, False)
    kv_caches = CanonicalKVCaches(
        [CanonicalKVCacheTensor(torch.empty(1, 8), 8)],
        [[CanonicalKVCacheRef(0, 8, mapping)]],
    )
    with pytest.raises(RuntimeError, match="could not certify every layer"):
        FSOffloadingSpec(config).get_worker(kv_caches)


@pytest.mark.parametrize(
    "budget,match",
    [
        (1 << 30, "sync_load_budget_bytes is not supported by FSOffloadingSpec"),
        ("1GiB", "sync_load_budget_bytes must be an integer, got '1GiB'"),
    ],
)
def test_rejects_sync_loads(tmp_path, budget, match):
    with pytest.raises(ValueError, match=match):
        _make_spec(tmp_path, sync_load_budget_bytes=budget)


def test_accepts_zero_sync_load_budget(tmp_path):
    _make_spec(tmp_path, sync_load_budget_bytes=0)


@pytest.mark.parametrize("access_mode", ["both", "ro", ""])
def test_invalid_access_mode_raises_at_construction(tmp_path, access_mode):
    with pytest.raises(ValueError, match="Invalid access_mode"):
        _make_spec(tmp_path, access_mode=access_mode)


def test_invalid_locality_raises_at_construction(tmp_path):
    with pytest.raises(ValueError, match="is not a valid Locality"):
        _make_spec(tmp_path, locality="NEARBY")


def test_read_mode_does_not_gate_the_manager(tmp_path):
    """Direction is enforced by the connector scheduler, which issues no store
    job for a manager that cannot write. The manager keeps no direction state
    of its own, so it still accepts a store if called directly."""
    spec = _make_spec(tmp_path, access_mode="read")
    manager = spec.get_manager(None)
    key = make_offload_key(b"block-hash", 0)

    output = manager.prepare_store(
        [key], [16], ReqContext(req_id="r1"), trigger=StoreTrigger.ON_COMPUTE
    )

    assert output is not None
    assert output.keys_to_store == [key]


@pytest.mark.parametrize(
    "global_events, tier_flag, reported",
    [
        (True, {"enable_kv_events": True}, True),
        (True, {}, False),
        (False, {"enable_kv_events": True}, False),
    ],
)
def test_store_events_need_the_global_and_tier_flags(
    tmp_path, global_events, tier_flag, reported
):
    spec = FSOffloadingSpec(
        dataclasses.replace(
            make_offloading_config(
                spec_name="FSOffloadingSpec",
                cpu_bytes_to_use=None,
                extra_config={
                    "root_dir": str(tmp_path),
                    "locality": "REMOTE",
                    **tier_flag,
                },
            ),
            enable_kv_cache_events=global_events,
        )
    )
    manager = spec.get_manager(None)
    stored, failed = make_offload_key(b"a", 0), make_offload_key(b"b", 0)
    ctx = ReqContext(req_id="r1")
    trigger = StoreTrigger.ON_COMPUTE
    manager.prepare_store([stored, failed], [16, 32], ctx, trigger=trigger)

    result = manager.on_step_end(
        StepEndContext(
            transfers=[
                CompletedTransfer([stored], [16], ctx, trigger=trigger),
                CompletedTransfer([failed], [32], ctx, trigger=trigger, success=False),
            ]
        )
    )

    event = OffloadingEvent(
        keys=[stored],
        medium=Medium.STORAGE,
        removed=False,
        locality=Locality.REMOTE,
        req_id="r1",
        positions=[16],
    )
    assert result.events == ([event] if reported else [])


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
