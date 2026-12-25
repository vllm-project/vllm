# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for FSOffloadingSpec."""

import dataclasses

import pytest

from tests.v1.kv_offload.conftest import make_offloading_config
from vllm.config.kv_transfer import KVCacheAccess, KVTransferConfig
from vllm.v1.kv_offload.base import ReqContext, StoreTrigger, make_offload_key
from vllm.v1.kv_offload.config import OffloadAccessMode
from vllm.v1.kv_offload.factory import OffloadingSpecFactory
from vllm.v1.kv_offload.fs.spec import FSOffloadingSpec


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


@pytest.mark.parametrize("world_size", [2, 4])
def test_replicated_ranks_share_one_file(tmp_path, world_size):
    """Each rank builds a real FS spec. Replicated MLA maps them all to _r0
    and the spec records that shared file."""
    key = make_offload_key(b"mla-chunk", 0)
    specs = [
        FSOffloadingSpec(
            make_offloading_config(
                spec_name="FSOffloadingSpec",
                cpu_bytes_to_use=None,
                rank=rank,
                world_size=world_size,
                tp_size=world_size,
                replicated_layout=True,
                extra_config={"root_dir": str(tmp_path)},
            )
        )
        for rank in range(world_size)
    ]

    paths = [spec.file_mapper.get_file_name(key) for spec in specs]
    assert len(set(paths)) == 1
    assert "_r0/" in paths[0]
    assert all(spec.replicated_layout for spec in specs)


def test_non_replicated_tp_keeps_per_rank_files(tmp_path):
    """Each rank builds a real FS spec. Without a replicated layout the two
    ranks map to distinct files and the spec does not mark a shared file."""
    key = make_offload_key(b"tp-chunk", 0)
    specs = [
        FSOffloadingSpec(
            make_offloading_config(
                spec_name="FSOffloadingSpec",
                cpu_bytes_to_use=None,
                rank=rank,
                world_size=2,
                tp_size=2,
                replicated_layout=False,
                extra_config={"root_dir": str(tmp_path)},
            )
        )
        for rank in range(2)
    ]

    paths = [spec.file_mapper.get_file_name(key) for spec in specs]
    assert paths[0] != paths[1]
    assert "_r0/" in paths[0]
    assert "_r1/" in paths[1]
    assert all(not spec.replicated_layout for spec in specs)
