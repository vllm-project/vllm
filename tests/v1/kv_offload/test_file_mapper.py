# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for FileMapper."""

from unittest.mock import MagicMock

import pytest

from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.kv_offload.base import OffloadingSpec, make_offload_key
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)
from vllm.v1.kv_offload.file_mapper import FileMapper

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def make_mapper_from_offloading_spec(**kwargs) -> FileMapper:
    """Build a FileMapper from a mocked spec carrying a hand-built config."""
    config = OffloadingConfig(
        groups=tuple(
            OffloadingGroupConfig(
                tokens_per_block=tokens_per_block,
                layer_names=(layer_name,),
                group_id=group_id,
            )
            for group_id, (tokens_per_block, layer_name) in enumerate(
                kwargs.get("groups", ())
            )
        ),
        worker_kv_bytes_per_block=0,
        enable_kv_cache_events=False,
        extra_config={},
        engine_id="test-engine",
        model=OffloadingModelConfig(
            name=kwargs.get("model_name", "test-model"),
            dtype=kwargs.get("dtype", "float16"),
        ),
        cache=OffloadingCacheConfig(
            tokens_per_hash=kwargs.get("tokens_per_hash", 16),
            blocks_per_chunk=kwargs.get("blocks_per_chunk", 1),
        ),
        parallel=OffloadingParallelConfig(
            rank=kwargs.get("rank", 0),
            world_size=kwargs.get("world_size", 1),
            local_world_size=kwargs.get("world_size", 1),
            tp_size=kwargs.get("tp_size", 1),
            pp_size=kwargs.get("pp_size", 1),
            pcp_size=kwargs.get("pcp_size", 1),
            dcp_size=kwargs.get("dcp_size", 1),
            data_parallel_index=0,
            data_parallel_size=1,
            data_parallel_rank_local=None,
            is_parallelism_agnostic=kwargs.get("is_parallelism_agnostic", False),
        ),
        replicated_layout=kwargs.get("replicated_layout", False),
        canonical_layout=kwargs.get("canonical_layout", False),
        canonical_gdn_rank_major=kwargs.get("canonical_gdn_rank_major", False),
        canonical_gdn_tp_candidates=kwargs.get("canonical_gdn_tp_candidates", ()),
        kv_cache_layout=kwargs.get("kv_cache_layout", "LBNHC"),
    )
    spec = MagicMock(spec=OffloadingSpec)
    spec.config = config
    spec.kv_bytes_per_chunk = kwargs.get("kv_bytes_per_chunk", 4096)
    return FileMapper.from_offloading_spec(
        root_dir=kwargs.get("root_dir", "/tmp/cache"),
        offloading_spec=spec,
        blocks_per_file=config.cache.blocks_per_chunk,
        parallel_agnostic=kwargs.get("parallel_agnostic", False),
        source_tp_namespace=kwargs.get("source_tp_namespace", False),
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_get_file_name_full_structure():
    """Path must match: <base_path>_r<rank>/<hhh>/<hh>_g<group_idx>/<hash_hex>.bin.

    Concretely:
      - The segment immediately after base_path must end with `_r3`
      - The next segment is the first 3 hex chars of the block hash
      - The next segment is <2 hex chars>_g<group_idx>
      - The final segment is <full hash hex>.bin
    """
    rank = 3
    group_idx = 2
    block_hash = bytes(range(8))  # deterministic, non-zero bytes
    fm = make_mapper_from_offloading_spec(rank=rank)
    key = make_offload_key(block_hash, group_idx)
    path = fm.get_file_name(key)

    expected_path = (
        "/tmp/cache/test-model_7009c7b2fce1_r3/000/10_g2/0001020304050607.bin"
    )
    assert path == expected_path


def test_get_run_config_fields():
    fm = make_mapper_from_offloading_spec(
        model_name="my-model",
        dtype="bfloat16",
        tp_size=4,
        pp_size=3,
        pcp_size=2,
        dcp_size=2,
        groups=((64, "layer0"),),
        tokens_per_hash=64,
        blocks_per_chunk=3,
    )
    cfg = fm.get_run_config()
    assert cfg == {
        "model_name": "my-model",
        "tokens_per_hash": 64,
        "blocks_per_file": 3,
        "tp_size": 4,
        "pp_size": 3,
        "pcp_size": 2,
        "dcp_size": 2,
        "dtype": "bfloat16",
        "kv_cache_layout": "LBNHC",
        "kv_cache_groups": [
            {
                "tokens_per_block": 64,
                "layer_names": ["layer0"],
            }
        ],
        "inference_engine": "vllm",
        "parallel_agnostic": False,
    }


def test_get_config_file_path():
    fm = make_mapper_from_offloading_spec()
    config_path = fm.get_config_file_path()
    assert config_path == f"{fm.base_path}/config.json"


def test_hybrid_file_identity_uses_resolved_tokens_per_hash():
    # For heterogeneous groups the namespace records the resolved hash
    # granularity (GCD of the group block sizes), which is the actual
    # granularity of the offload block hashes.
    fm = make_mapper_from_offloading_spec(
        groups=((12, "full_layer"), (16, "mla_layer")),
        tokens_per_hash=4,
    )
    assert fm.fields["tokens_per_hash"] == 4
    assert fm.fields["kv_cache_groups"] == [
        {"tokens_per_block": 12, "layer_names": ["full_layer"]},
        {"tokens_per_block": 16, "layer_names": ["mla_layer"]},
    ]


# ---------------------------------------------------------------------------
# parallel_agnostic: opt-in honored only when the config marks the layout
# parallelism-agnostic (predicate computation is covered in test_factory.py)
# ---------------------------------------------------------------------------


def test_parallel_agnostic_collapses_namespace_when_config_allows():
    fm = make_mapper_from_offloading_spec(
        tp_size=4,
        pp_size=3,
        pcp_size=2,
        dcp_size=2,
        rank=1,
        is_parallelism_agnostic=True,
        parallel_agnostic=True,
    )
    assert fm.fields["tp_size"] == 1
    assert fm.fields["pp_size"] == 1
    assert fm.fields["pcp_size"] == 1
    assert fm.fields["dcp_size"] == 1
    assert fm.rank == 0
    assert "parallel_agnostic" not in fm.fields


def test_parallel_agnostic_ignored_when_config_disallows():
    fm = make_mapper_from_offloading_spec(
        tp_size=2,
        rank=1,
        is_parallelism_agnostic=False,
        parallel_agnostic=True,
    )
    assert fm.fields["tp_size"] == 2
    assert fm.rank == 1
    assert fm.fields["parallel_agnostic"] is False


def test_namespace_kept_without_parallel_agnostic_opt_in():
    fm = make_mapper_from_offloading_spec(
        tp_size=2,
        rank=1,
        is_parallelism_agnostic=True,
        parallel_agnostic=False,
    )
    assert fm.fields["tp_size"] == 2
    assert fm.rank == 1
    assert fm.fields["parallel_agnostic"] is False


def test_parallel_agnostic_separates_persistent_layouts():
    agnostic = make_mapper_from_offloading_spec(
        is_parallelism_agnostic=True,
        parallel_agnostic=True,
    )
    specific = make_mapper_from_offloading_spec(
        is_parallelism_agnostic=False,
        parallel_agnostic=True,
    )

    assert agnostic.base_path != specific.base_path
    assert "parallel_agnostic" not in agnostic.fields
    assert specific.fields["parallel_agnostic"] is False


def test_canonical_layout_changes_storage_namespace():
    # Canonical bytes are not interchangeable with the direct layout, so the
    # format id must fork the storage namespace.
    direct = make_mapper_from_offloading_spec()
    canonical = make_mapper_from_offloading_spec(canonical_layout=True)
    assert "canonical_format" not in direct.fields
    assert canonical.fields["canonical_format"] == "v2-nhd"
    hnd = make_mapper_from_offloading_spec(
        canonical_layout=True, kv_cache_layout="LBHNC"
    )
    assert hnd.fields["canonical_format"] == "v2-hnd"
    assert len({direct.base_path, canonical.base_path, hnd.base_path}) == 3


def test_direct_layout_separates_persistent_namespaces():
    mappers = {
        layout: make_mapper_from_offloading_spec(kv_cache_layout=layout.name)
        for layout in KVCacheLayout
    }
    assert len({fm.base_path for fm in mappers.values()}) == len(KVCacheLayout)
    for layout, fm in mappers.items():
        assert fm.fields["kv_cache_layout"] == layout.name


def test_direct_layout_requires_resolved_layout():
    with pytest.raises(ValueError, match="KV cache layout has not been resolved"):
        make_mapper_from_offloading_spec(kv_cache_layout=None)


def test_canonical_namespace_does_not_repeat_the_layout():
    fm = make_mapper_from_offloading_spec(
        canonical_layout=True, kv_cache_layout="LBNHC"
    )
    assert fm.fields["canonical_format"] == "v2-nhd"
    assert "kv_cache_layout" not in fm.fields


# ---------------------------------------------------------------------------
# replicated_layout: OR'd into parallel-agnostic identity for compact rows
# ---------------------------------------------------------------------------


def test_replicated_layout_collapses_parallel_identity():
    shared = dict(
        model_name="mla-model",
        groups=((16, "mla_layer"),),
        replicated_layout=True,
        parallel_agnostic=True,
    )
    tp2 = make_mapper_from_offloading_spec(tp_size=2, world_size=2, rank=1, **shared)
    tp4 = make_mapper_from_offloading_spec(tp_size=4, world_size=4, rank=3, **shared)

    assert tp2.base_path == tp4.base_path
    for fm in (tp2, tp4):
        assert fm.fields["tp_size"] == 1
        assert fm.fields["pp_size"] == 1
        assert fm.fields["pcp_size"] == 1
        assert fm.fields["dcp_size"] == 1
        assert fm.rank == 0
        assert "parallel_agnostic" not in fm.fields
        assert fm.fields["replicated_layout"] is True
        assert fm.get_file_name(make_offload_key(b"\x01" * 8, 0)).startswith(
            f"{fm.base_path}_r0/"
        )


def test_replicated_layout_requires_caller_opt_in():
    fm = make_mapper_from_offloading_spec(
        tp_size=2,
        world_size=2,
        rank=1,
        replicated_layout=True,
        parallel_agnostic=False,
    )
    assert fm.fields["tp_size"] == 2
    assert fm.rank == 1
    assert fm.fields["parallel_agnostic"] is False
    assert "replicated_layout" not in fm.fields
    baseline = make_mapper_from_offloading_spec(
        tp_size=2,
        world_size=2,
        rank=1,
        replicated_layout=False,
        parallel_agnostic=False,
    )
    assert fm.base_path == baseline.base_path


def test_non_replicated_keeps_parallel_identity():
    fm = make_mapper_from_offloading_spec(
        tp_size=4,
        world_size=4,
        rank=2,
        replicated_layout=False,
        is_parallelism_agnostic=False,
        parallel_agnostic=True,
    )
    assert fm.fields["tp_size"] == 4
    assert fm.rank == 2
    assert fm.fields["parallel_agnostic"] is False
    assert fm.get_file_name(make_offload_key(b"\x02" * 8, 0)).startswith(
        f"{fm.base_path}_r2/"
    )


def test_replicated_and_parallelism_agnostic_separate_layouts():
    shared = dict(
        model_name="shared-model",
        groups=((16, "layer0"),),
        tp_size=2,
        world_size=2,
        rank=1,
        parallel_agnostic=True,
    )
    via_agnostic = make_mapper_from_offloading_spec(
        is_parallelism_agnostic=True,
        replicated_layout=False,
        **shared,
    )
    via_replicated = make_mapper_from_offloading_spec(
        is_parallelism_agnostic=False,
        replicated_layout=True,
        **shared,
    )
    assert via_agnostic.base_path != via_replicated.base_path
    assert "replicated_layout" not in via_agnostic.fields
    assert via_replicated.fields["replicated_layout"] is True


def test_replicated_layout_run_config_tp_invariant():
    shared = dict(
        model_name="mla-model",
        groups=((16, "mla_layer"),),
        replicated_layout=True,
        parallel_agnostic=True,
    )
    tp2 = make_mapper_from_offloading_spec(tp_size=2, world_size=2, rank=0, **shared)
    tp4 = make_mapper_from_offloading_spec(tp_size=4, world_size=4, rank=2, **shared)
    assert tp2.get_run_config() == tp4.get_run_config()


# ---------------------------------------------------------------------------
# Rank-major canonical pages (GDN): TP-tagged namespace
# ---------------------------------------------------------------------------


def test_source_tp_namespace_requires_matching_row_size():
    def mapper(size):
        return make_mapper_from_offloading_spec(
            tp_size=2,
            canonical_layout=True,
            canonical_gdn_rank_major=True,
            canonical_gdn_tp_candidates=(2, 4),
            source_tp_namespace=True,
            kv_bytes_per_chunk=size,
        )

    assert mapper(4096).base_path != mapper(8192).base_path
    with pytest.raises(ValueError, match="row size"):
        mapper(0)


def test_source_tp_namespace_shares_base_path_across_tp_sizes():
    """A rank-major canonical page is the same block at any TP: the namespace
    drops the topology and moves the writer TP into the file name."""
    key = make_offload_key(bytes(range(8)), 0)
    tp2 = make_mapper_from_offloading_spec(
        tp_size=2,
        canonical_layout=True,
        canonical_format="gdn",
        canonical_gdn_rank_major=True,
        canonical_gdn_tp_candidates=(1, 2, 4, 8),
        source_tp_namespace=True,
    )
    tp4 = make_mapper_from_offloading_spec(
        tp_size=4,
        canonical_layout=True,
        canonical_format="gdn",
        canonical_gdn_rank_major=True,
        canonical_gdn_tp_candidates=(1, 2, 4, 8),
        source_tp_namespace=True,
    )
    assert tp2.base_path == tp4.base_path
    assert tp2.fields["source_tp_namespace"] is True
    assert tp2.rank == 0 and tp2.fields["tp_size"] == 1
    assert "_tp2/" in tp2.get_file_name(key)
    assert "_tp4/" in tp4.get_file_name(key)
    # Any compatible writer TP is addressable from either engine.
    assert tp4.get_file_name(key, source_tp=2) == tp2.get_file_name(key)
    assert tp2.source_tp_candidates == (2, 1, 4, 8)
    assert tp4.source_tp_candidates == (4, 1, 2, 8)
    with pytest.raises(ValueError):
        tp4.get_file_name(key, source_tp=3)


def test_source_tp_namespace_opts_in_only_the_cross_tp_tier():
    """The topology is only collapsed when the tier can re-map another writer
    TP; a tier that cannot (p2p) keeps its exact-topology namespace."""
    kwargs = dict(
        canonical_layout=True,
        canonical_format="gdn",
        canonical_gdn_rank_major=True,
        canonical_gdn_tp_candidates=(1, 2, 4),
        parallel_agnostic=True,
    )
    opted_in = make_mapper_from_offloading_spec(
        tp_size=2, source_tp_namespace=True, **kwargs
    )
    opted_out = make_mapper_from_offloading_spec(tp_size=2, **kwargs)
    assert opted_in.base_path != opted_out.base_path
    assert opted_in.source_tp == 2
    assert opted_out.source_tp is None
    assert opted_out.fields["tp_size"] == 2
    assert opted_out.fields.get("parallel_agnostic") is False
    assert "_r0/" in opted_out.get_file_name(make_offload_key(bytes(range(8)), 0))
