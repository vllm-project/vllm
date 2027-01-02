# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tests for KV cache offloading configuration."""

import sys

import pytest

from vllm.config import (
    CacheConfig,
    KVTransferConfig,
    ParallelConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.kv_cache_interface import KVCacheConfig

pytestmark = pytest.mark.cpu_test


class _StubLMCacheMPConnector:
    """Stand-in for LMCacheMPConnector used in config-translation tests.

    The real connector module hard-imports the optional `lmcache` package
    at module load time, which is not installed in the cpu_test image. This
    test only asserts on the connector *name* and the `extra_config` dict
    produced by `VllmConfig`, never instantiates the connector, so a bare
    placeholder class is sufficient. Not subclassing `SupportsHMA` mirrors
    the real connector's HMA support (it does not support HMA either)."""


@pytest.fixture
def stub_lmcache_mp_connector(monkeypatch):
    """Replace the lazy loader so VllmConfig.__post_init__ does not import
    `lmcache_mp_connector` (and thus `lmcache`) during config tests."""
    monkeypatch.setitem(
        KVConnectorFactory._registry,
        "LMCacheMPConnector",
        lambda: _StubLMCacheMPConnector,
    )


@pytest.mark.parametrize(
    "kv_offloading_backend,kv_offloading_size,tp,pp,expected_backend,expected_bytes",
    [
        ("native", 4.0, 1, 1, "OffloadingConnector", 4.0 * (1 << 30)),
        # bytes per rank: 8.0 GiB / (2 * 2) = 2.0 GiB
        ("native", 8.0, 2, 2, "OffloadingConnector", 8.0 * (1 << 30)),
        # ``lmcache`` backend now defaults to LMCacheMPConnector. The KV
        # storage capacity is owned by the standalone LMCache server, so
        # ``kv_offloading_size`` is intentionally not propagated.
        ("lmcache", 4.0, 1, 1, "LMCacheMPConnector", None),
        ("lmcache", 8.0, 2, 2, "LMCacheMPConnector", None),
        # When kv_offloading_size is None, offloading is disabled (backend is ignored)
        ("native", None, 1, 1, None, None),
    ],
)
def test_kv_connector(
    stub_lmcache_mp_connector,
    kv_offloading_backend,
    kv_offloading_size,
    tp,
    pp,
    expected_backend,
    expected_bytes,
):
    kv_transfer_config = (
        KVTransferConfig(kv_connector_extra_config={"existing_key": "existing_value"})
        if expected_backend is not None
        else None
    )

    vllm_config = VllmConfig(
        cache_config=CacheConfig(
            kv_offloading_backend=kv_offloading_backend,
            kv_offloading_size=kv_offloading_size,
        ),
        kv_transfer_config=kv_transfer_config,
        parallel_config=ParallelConfig(
            tensor_parallel_size=tp, pipeline_parallel_size=pp
        ),
    )

    # No KV transfer config expected
    if expected_backend is None:
        assert vllm_config.kv_transfer_config is expected_backend
        return

    kv_transfer_config = vllm_config.kv_transfer_config
    assert kv_transfer_config is not None
    kv_connector_extra_config = kv_transfer_config.kv_connector_extra_config

    assert kv_transfer_config.kv_connector == expected_backend
    assert kv_transfer_config.kv_role == "kv_both"

    if kv_offloading_backend == "native":
        assert kv_connector_extra_config["cpu_bytes_to_use"] == expected_bytes
        # Existing config should be preserved
        assert kv_connector_extra_config["existing_key"] == "existing_value"
    elif kv_offloading_backend == "lmcache":
        # MP mode does not push lmcache.local_cpu / max_local_cpu_size into
        # extra config (the LMCache server owns capacity). Pre-existing
        # extra config entries are preserved as-is.
        assert "lmcache.local_cpu" not in kv_connector_extra_config
        assert "lmcache.max_local_cpu_size" not in kv_connector_extra_config
        assert kv_connector_extra_config["existing_key"] == "existing_value"


def _build_config(
    *,
    kv_connector: str | None,
    kv_connector_extra_config: dict | None = None,
    kv_connector_module_path: str | None = None,
    enable_sleep_mode: bool = False,
    enable_cumem_allocator: bool = False,
    checkpoint_prepare_on_startup: bool = False,
) -> VllmConfig:
    """Build a VllmConfig that exercises _verify_kv_transfer_compat without
    requiring a real model (avoids HF downloads in CI)."""
    from types import SimpleNamespace

    kv_transfer_config = (
        KVTransferConfig(
            kv_connector=kv_connector,
            kv_role="kv_both",
            kv_connector_extra_config=kv_connector_extra_config or {},
            kv_connector_module_path=kv_connector_module_path,
        )
        if kv_connector is not None
        else None
    )
    cfg = VllmConfig.__new__(VllmConfig)
    cfg.kv_transfer_config = kv_transfer_config
    cfg.model_config = SimpleNamespace(
        enable_sleep_mode=enable_sleep_mode,
        enable_cumem_allocator=(enable_cumem_allocator or enable_sleep_mode),
        checkpoint_prepare_on_startup=checkpoint_prepare_on_startup,
    )
    cfg._verify_kv_transfer_compat()
    return cfg


@pytest.mark.parametrize(
    "kv_connector", ["NixlConnector", "MooncakeConnectorV1", "SomeOOTConnector"]
)
def test_kv_connector_rejects_expandable_segments(monkeypatch, kv_connector):
    """KV connectors that pin KV cache memory (e.g. via ibv_reg_mr) are
    invalidated when expandable_segments lets the CUDA VMM allocator remap
    the underlying physical pages. We can't enumerate every connector that
    does this (especially OOT ones), so reject the combination whenever any
    connector is configured."""
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    with pytest.raises(ValueError, match="expandable_segments"):
        _build_config(kv_connector=kv_connector)


@pytest.mark.parametrize(
    "extra_config", [{}, {"kv_offload_backend": "disk"}], ids=["cpu", "disk"]
)
def test_simple_cpu_offload_allows_expandable_segments(
    monkeypatch, tmp_path, extra_config
):
    """Admission only: config validation accepts SimpleCPUOffloadConnector
    with expandable_segments. It copies by virtual address and pins only host
    memory, so a VMM remap of the device pages cannot leave it stale."""
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if extra_config.get("kv_offload_backend") == "disk":
        # The connector itself requires disk_path for the disk backend.
        extra_config = {**extra_config, "disk_path": str(tmp_path / "kv.bin")}
    _build_config(
        kv_connector="SimpleCPUOffloadConnector", kv_connector_extra_config=extra_config
    )


@pytest.mark.parametrize("use_simple", [True, False], ids=["simple", "offloading"])
def test_native_offloading_backend_with_expandable_segments(monkeypatch, use_simple):
    """`--kv-offloading-backend native` maps to SimpleCPUOffloadConnector only
    with VLLM_USE_SIMPLE_KV_OFFLOAD=1, and only that mapping passes the
    expandable_segments check. OffloadingConnector is still rejected."""
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.setenv("VLLM_USE_SIMPLE_KV_OFFLOAD", "1" if use_simple else "0")

    def build():
        return VllmConfig(
            cache_config=CacheConfig(
                kv_offloading_backend="native", kv_offloading_size=4.0
            ),
        )

    if not use_simple:
        with pytest.raises(ValueError, match="expandable_segments"):
            build()
        return
    kv_transfer_config = build().kv_transfer_config
    assert kv_transfer_config is not None
    assert kv_transfer_config.kv_connector == "SimpleCPUOffloadConnector"


@pytest.mark.parametrize(
    ("kv_connector", "extra_config", "module_path"),
    [
        (
            "MultiConnector",
            {
                "connectors": [
                    {"kv_connector": "SimpleCPUOffloadConnector", "kv_role": "kv_both"}
                ]
            },
            None,
        ),
        (
            "SimpleCPUOffloadConnector",
            {},
            "vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector",
        ),
    ],
    ids=["multi_connector", "module_path"],
)
def test_expandable_segments_exemption_is_builtin_simple_cpu_offload_only(
    monkeypatch, kv_connector, extra_config, module_path
):
    """Only the built-in SimpleCPUOffloadConnector is exempt, not a
    MultiConnector around it or a class loaded from a module path."""
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    with pytest.raises(ValueError, match="expandable_segments"):
        _build_config(
            kv_connector=kv_connector,
            kv_connector_extra_config=extra_config,
            kv_connector_module_path=module_path,
        )


def test_kv_connector_allows_expandable_segments_with_sleep_mode(monkeypatch):
    """Sleep mode routes KV allocations through CuMemAllocator's pool, which
    auto-disables expandable_segments (see #40812)."""
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    _build_config(kv_connector="MooncakeConnector", enable_sleep_mode=True)


def test_kv_connector_allows_expandable_segments_with_cumem_allocator(
    monkeypatch,
):
    """Manual CuMem allocation must also bypass expandable_segments."""
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    _build_config(kv_connector="NixlConnector", enable_cumem_allocator=True)


@pytest.mark.parametrize(
    ("kv_connector", "extra_config", "env"),
    [
        ("NixlConnector", {"backends": ["LIBFABRIC"]}, None),
        ("NixlPushConnector", {}, None),
        # Push mode, so process checkpoints, which need sleep mode, too.
        ("NixlConnector", {"transfer_mode": "push"}, None),
        ("MooncakeConnector", {"mooncake_protocol": "tcp"}, None),
        ("MooncakeConnector", {}, "MC_USE_TENT"),
    ],
)
def test_sleep_mode_refuses_unsupported_kv_connector(
    monkeypatch, kv_connector, extra_config, env
):
    if env:
        monkeypatch.setenv(env, "1")
    with pytest.raises(ValueError, match=f"^{kv_connector} does not support sleep"):
        _build_config(
            kv_connector=kv_connector,
            kv_connector_extra_config=extra_config,
            enable_sleep_mode=True,
        )


@pytest.mark.parametrize(
    "kv_connector", ["NixlConnector", "MooncakeConnector", "MoRIIOConnector"]
)
def test_kv_connectors_reject_mixed_dcp_sizes(kv_connector):
    """A connector that assumes one DCP size would load the wrong KV shards."""
    config = _build_config(kv_connector=kv_connector)
    config.parallel_config = ParallelConfig(
        distributed_executor_backend="mp",
        tensor_parallel_size=4,
        decode_context_parallel_group_sizes={"indexer": 4},
    )
    connector_cls = KVConnectorFactory.get_connector_class(config.kv_transfer_config)
    kv_cache_config = KVCacheConfig(
        num_blocks=1, kv_cache_tensors=[], kv_cache_groups=[]
    )
    with pytest.raises(ValueError, match=f"^{kv_connector} .* different DCP sizes"):
        connector_cls(config, KVConnectorRole.SCHEDULER, kv_cache_config)


@pytest.mark.parametrize(
    "kv_connector,extra_config,prepare_on_startup,supported",
    [
        ("NixlConnector", None, True, True),
        # UCX state from an agent created before capture breaks the restore.
        ("NixlConnector", None, False, False),
        ("MooncakeConnector", None, True, False),
        (
            "MultiConnector",
            {"connectors": [{"kv_connector": "NixlConnector", "kv_role": "kv_both"}]},
            True,
            False,
        ),
    ],
)
def test_kv_connectors_opt_in_to_process_checkpoints(
    kv_connector, extra_config, prepare_on_startup, supported
):
    """The engine prepares only with connectors whose checkpoint restores."""
    config = _build_config(
        kv_connector=kv_connector,
        kv_connector_extra_config=extra_config,
        enable_sleep_mode=True,
        checkpoint_prepare_on_startup=prepare_on_startup,
    )
    connector_cls = KVConnectorFactory.get_connector_class(config.kv_transfer_config)
    assert connector_cls.supports_checkpoint(config) == supported


def test_mooncake_store_supports_sleep_with_explicit_rdma(monkeypatch, tmp_path):
    """Disabling auto-discovery keeps explicit RDMA despite NVLink overrides."""
    monkeypatch.setitem(sys.modules, "mooncake", None)
    config_path = tmp_path / "mooncake.json"
    config_path.write_text('{"protocol": "rdma", "device_name": "mlx5_0"}')
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("MC_MS_AUTO_DISC", "0")
    monkeypatch.delenv("MC_USE_TENT", raising=False)
    monkeypatch.delenv("MC_USE_TEV1", raising=False)
    monkeypatch.setenv("MC_FORCE_MNNVL", "1")
    monkeypatch.setenv("MC_INTRANODE_NVLINK", "1")
    config = KVTransferConfig(kv_connector="MooncakeStoreConnector", kv_role="kv_both")
    connector_cls = KVConnectorFactory.get_connector_class(config)
    assert connector_cls.supports_sleep_mode(config)


def test_kv_connector_allows_other_alloc_conf(monkeypatch):
    """Other PYTORCH_CUDA_ALLOC_CONF values must not be rejected."""
    monkeypatch.setenv(
        "PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:512,expandable_segments:False"
    )
    _build_config(kv_connector="NixlConnector")


def test_no_kv_connector_ignores_expandable_segments(monkeypatch):
    """The expandable_segments check only applies when a KV connector is
    configured."""
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    _build_config(kv_connector=None)


def test_kv_offloading_size_only_uses_native_default():
    """Test that setting only kv_offloading_size enables native offloading."""
    vllm_config = VllmConfig(
        cache_config=CacheConfig(
            kv_offloading_size=4.0,
            # kv_offloading_backend not set, should default to "native"
        ),
    )

    kv_transfer_config = vllm_config.kv_transfer_config
    assert kv_transfer_config is not None
    kv_connector_extra_config = kv_transfer_config.kv_connector_extra_config
    assert kv_transfer_config.kv_connector == "OffloadingConnector"
    assert kv_transfer_config.kv_role == "kv_both"
    assert kv_connector_extra_config["cpu_bytes_to_use"] == 4.0 * (1 << 30)


@pytest.mark.parametrize(
    "mode,expected",
    [(None, "NixlPullConnector"), ("push", "NixlPushConnector"), ("Push", None)],
)
def test_nixl_connector_transfer_mode(mode, expected):
    """Frameworks that only accept "NixlConnector" select push via extra config."""
    ktc = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role="kv_both",
        kv_connector_extra_config={} if mode is None else {"transfer_mode": mode},
    )
    if expected is None:
        with pytest.raises(ValueError, match="transfer_mode"):
            KVConnectorFactory.get_connector_class(ktc)
    else:
        assert KVConnectorFactory.get_connector_class(ktc).__name__ == expected
