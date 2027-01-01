# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for FileMapper."""

import ast
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tests.v1.kv_offload.conftest import TEST_HASH_ALGO
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.kv_offload.base import OffloadingSpec, make_offload_key
from vllm.v1.kv_offload.config import (
    OffloadingBatchInvarianceConfig,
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
            hash_algo=TEST_HASH_ALGO,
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
        canonical_format=kwargs.get("canonical_format"),
        kv_cache_layout=kwargs.get("kv_cache_layout", "LBNHC"),
        batch_invariance=kwargs.get("batch_invariance"),
    )
    spec = MagicMock(spec=OffloadingSpec)
    spec.config = config
    return FileMapper.from_offloading_spec(
        root_dir=kwargs.get("root_dir", "/tmp/cache"),
        offloading_spec=spec,
        blocks_per_file=config.cache.blocks_per_chunk,
        parallel_agnostic=kwargs.get("parallel_agnostic", False),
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
        "/tmp/cache/test-model_a469a92f9c3a_r3/000/10_g2/0001020304050607.bin"
    )
    assert path == expected_path


def test_batch_invariant_disabled_preserves_namespace():
    mapper = make_mapper_from_offloading_spec(batch_invariance=None)

    assert mapper.base_path == "/tmp/cache/test-model_a469a92f9c3a"
    assert "batch_invariant" not in mapper.fields
    assert "attn_backends" not in mapper.fields
    assert "device_identity" not in mapper.fields


def test_batch_invariant_namespace_records_run_identity():
    mapper = make_mapper_from_offloading_spec(
        batch_invariance=OffloadingBatchInvarianceConfig(
            attn_backends=("FLASH_ATTN", "TRITON_ATTN"),
            device_identity="cuda:9.0",
        )
    )
    default = make_mapper_from_offloading_spec()

    assert mapper.base_path != default.base_path
    assert mapper.get_run_config()["batch_invariant"] is True
    assert mapper.get_run_config()["attn_backends"] == [
        "FLASH_ATTN",
        "TRITON_ATTN",
    ]
    assert mapper.get_run_config()["device_identity"] == "cuda:9.0"


def test_batch_invariant_namespace_separates_backend_and_device():
    backend_a = make_mapper_from_offloading_spec(
        batch_invariance=OffloadingBatchInvarianceConfig(
            attn_backends=("FLASH_ATTN",),
            device_identity="cuda:8.0",
        )
    )
    backend_b = make_mapper_from_offloading_spec(
        batch_invariance=OffloadingBatchInvarianceConfig(
            attn_backends=("TRITON_ATTN",),
            device_identity="cuda:8.0",
        )
    )
    device_b = make_mapper_from_offloading_spec(
        batch_invariance=OffloadingBatchInvarianceConfig(
            attn_backends=("FLASH_ATTN",),
            device_identity="cuda:9.0",
        )
    )

    assert backend_a.base_path != backend_b.base_path
    assert backend_a.base_path != device_b.base_path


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
        "file_layout_version": 1,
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
    canonical = make_mapper_from_offloading_spec(
        canonical_layout=True, canonical_format="v3-nhd"
    )
    assert "canonical_format" not in direct.fields
    assert canonical.fields["canonical_format"] == "v3-nhd"
    hnd = make_mapper_from_offloading_spec(
        canonical_layout=True, canonical_format="v3-hnd", kv_cache_layout="LBHNC"
    )
    assert hnd.fields["canonical_format"] == "v3-hnd"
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
        canonical_layout=True, canonical_format="v3-nhd", kv_cache_layout="LBNHC"
    )
    assert fm.fields["canonical_format"] == "v3-nhd"
    assert "kv_cache_layout" not in fm.fields


def test_canonical_layout_requires_resolved_canonical_format():
    with pytest.raises(ValueError, match="Canonical format has not been resolved"):
        make_mapper_from_offloading_spec(canonical_layout=True, canonical_format=None)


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


def test_canonical_layout_unifies_tp_and_dcp_mla_namespaces():
    shared = dict(
        model_name="mla-model",
        groups=((64, "mla_layer"),),
        tokens_per_hash=64,
        canonical_layout=True,
        canonical_format="v3-hnd",
        replicated_layout=False,
        kv_cache_layout="LBHNC",
        is_parallelism_agnostic=True,
        parallel_agnostic=True,
    )
    dcp1 = make_mapper_from_offloading_spec(
        tp_size=4, dcp_size=1, world_size=4, **shared
    )
    dcp2 = make_mapper_from_offloading_spec(
        tp_size=4, dcp_size=2, world_size=4, **shared
    )
    assert dcp1.base_path == dcp2.base_path
    assert dcp1.get_run_config() == dcp2.get_run_config()
    assert "replicated_layout" not in dcp1.fields
    assert dcp1.fields["canonical_format"] == "v3-hnd"


def _find_forbidden_imports(source: str, label: str, forbidden: str) -> list[str]:
    prefix = forbidden + "."
    violations: list[str] = []
    tree = ast.parse(source, filename=label)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == forbidden or alias.name.startswith(prefix):
                    violations.append(f"{label}:{node.lineno}: {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            if node.module == forbidden or node.module.startswith(prefix):
                violations.append(f"{label}:{node.lineno}: {node.module}")
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                target = f"{node.module}.{alias.name}"
                if target == forbidden or target.startswith(prefix):
                    violations.append(f"{label}:{node.lineno}: {target}")
    return violations


def test_kv_offload_does_not_import_connector_adapter():
    """Enforce ARCHITECTURE.md: vllm/v1/kv_offload must stay adapter-independent."""
    root = Path(__file__).resolve().parents[3] / "vllm" / "v1" / "kv_offload"
    forbidden = "vllm.distributed.kv_transfer.kv_connector"
    violations: list[str] = []
    for path in sorted(root.rglob("*.py")):
        violations.extend(
            _find_forbidden_imports(
                path.read_text(encoding="utf-8"),
                str(path.relative_to(root)),
                forbidden,
            )
        )
    assert not violations, f"Forbidden connector adapter imports: {violations}"


def test_connector_boundary_guard_catches_parent_package_import():
    forbidden = "vllm.distributed.kv_transfer.kv_connector"
    assert _find_forbidden_imports(
        "from vllm.distributed.kv_transfer import kv_connector\n",
        "sample.py",
        forbidden,
    ) == [f"sample.py:1: {forbidden}"]
    assert _find_forbidden_imports(
        "from vllm.distributed.kv_transfer import kv_connector as kc\n",
        "sample.py",
        forbidden,
    ) == [f"sample.py:1: {forbidden}"]
    assert (
        _find_forbidden_imports(
            "from vllm.v1.kv_offload.base import OffloadKey\n",
            "sample.py",
            forbidden,
        )
        == []
    )
