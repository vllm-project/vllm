# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for HiSparse transfers over NIXL."""

import ctypes
import time
from copy import deepcopy
from dataclasses import dataclass, replace

import msgspec
import numpy as np
import pytest
import torch

from vllm.config import HiSparseConfig, KVTransferConfig, ParallelConfig
from vllm.config.kv_transfer import hisparse_pd_enabled
from vllm.distributed.kv_transfer.kv_connector.utils import serialize_layer_meta_tensors
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.hisparse_pd import (
    _state_views,
    describe_regions,
    validate_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlAgentMetadata,
    NixlConnectorMetadata,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.hisparse.runtime import HiSparseCacheHandle
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayout,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
    create_kv_cache_views,
)

from .test_nixl_desc_geometry import _RecordingNixl
from .utils import as_single_stage, create_request, create_vllm_config, set_mtp_config


@pytest.fixture
def bridge_config(monkeypatch):
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "support_hybrid_kv_cache", lambda: True)
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", "DS")
    config = create_vllm_config(dtype="bfloat16", disable_hybrid_kv_cache_manager=False)
    config.parallel_config = ParallelConfig(
        tensor_parallel_size=2, distributed_executor_backend="mp"
    )
    assert config.kv_transfer_config is not None
    config.kv_transfer_config.kv_buffer_device = "cuda"
    config.kv_transfer_config.kv_connector_extra_config["hisparse_pd"] = True
    return config


def gdp_spec(
    block_size,
    tp_size=2,
    num_heads=4,
    head_v_dim=8,
    head_k_dim=16,
    num_householder=3,
    num_spec=0,
):
    from vllm.models.nemotron_shortcut.nvidia import gdp

    spec = MambaSpec(
        block_size=block_size,
        shapes=gdp.gdp_state_shape(
            tp_size,
            num_heads,
            num_heads,
            head_k_dim,
            head_v_dim,
            4,
            num_householder,
            num_spec,
        ),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    named = gdp.gdp_kv_cache_spec(
        spec,
        num_householder,
        num_heads * head_v_dim // tp_size,
        num_heads * head_k_dim // tp_size,
    )
    assert named.page_size_bytes == spec.page_size_bytes
    return named


@pytest.mark.parametrize(
    "field,value",
    [("method", "ngram"), ("parallel_drafting", True), ("kv_cache_dtype", "bfloat16")],
)
def test_hisparse_pd_rejects_unsupported_drafting(bridge_config, field, value):
    bridge_config.cache_config.cache_dtype = "fp8"
    set_mtp_config(bridge_config, 3)
    setattr(bridge_config.speculative_config, field, value)
    with pytest.raises(ValueError, match="sequential MTP.*same KV dtype"):
        validate_config(bridge_config)


def geometry_caches(
    dtype,
    host,
    block_size=640,
    index_block=1280,
    nvfp4=False,
    state=None,
    draft=False,
    num_spec=0,
):
    device_blocks, host_blocks, index_width = max(3, num_spec + 3), 5, 72
    core = AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=256, dtype=dtype
    )
    if nvfp4:
        from vllm.v1.kv_cache_interface import KVQuantMode

        core = replace(
            core,
            kv_quant_mode=KVQuantMode.NVFP4,
            num_head_slots=2,
            state_content_bytes=144,
        )
    index = MLAAttentionSpec(
        block_size=index_block,
        num_kv_heads=1,
        head_size=index_width,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
    )
    state = state or gdp_spec(block_size, num_spec=num_spec)
    full = FullAttentionManager.config()
    groups = [
        KVCacheGroup({"core": core}, full, block_size, host_resident=host),
        KVCacheGroup({"index": index}, full, index_block),
        KVCacheGroup(
            {"gdp": state},
            MambaManager.config(
                enable_prefix_caching=True, num_speculative_blocks=num_spec
            ),
            block_size,
        ),
    ]
    views = [
        (
            "core",
            core,
            host_blocks if host else device_blocks,
            64 if nvfp4 and not host else None,
            256 if host or not nvfp4 else 0,
        ),
        ("index", index, device_blocks, 64, 0),
        ("gdp", state, device_blocks, None, 128),
    ]
    if draft:
        for name, spec, capacity, kernel, padding in views[:2]:
            groups[0 if name == "core" else 1].kv_cache_specs[f"draft_{name}"] = spec
            views.append((f"draft_{name}", spec, capacity, kernel, padding))
    caches = {}
    for name, spec, capacity, kernel, padding in views:
        stride = spec.page_size_bytes + padding
        raw = torch.zeros(capacity * stride + 128, dtype=torch.int8)
        caches[name] = create_kv_cache_views(
            raw,
            spec,
            capacity,
            KVCacheLayout.BLNHC
            if name.endswith("core") and host and nvfp4
            else KVCacheLayout.BLHNC,
            KVCacheTensor(raw.nbytes, [name], stride, stride, 128),
            kernel,
        )[0]
    if host:
        raw = torch.full(
            (device_blocks * index_block // 128 * 192 * index_width,),
            0x5E,
            dtype=torch.uint8,
        )
        caches["index"] = raw.as_strided(
            (device_blocks * index_block // 128, 1, 128, index_width),
            (192 * index_width, 128 * index_width, index_width, 1),
        )
    return as_single_stage(
        KVCacheConfig(
            device_blocks, [], groups, hisparse_host_num_blocks=5 if host else None
        )
    ), caches


@pytest.mark.parametrize("tp_size", [1, 4])
def test_gdp_regions_cover_legacy_projection_bytes(tp_size, monkeypatch, request):
    """The transfer regions cover the original GDP projection bytes."""
    from vllm.distributed.kv_transfer.kv_connector.v1.ssm_conv_transfer_utils import (
        derive_mamba_conv_split,
    )
    from vllm.model_executor.layers.mamba.mamba_utils import (
        create_conv_temporal_state_spec,
        get_conv_state_layout,
    )

    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", "DS")
    get_conv_state_layout.cache_clear()
    request.addfinalizer(get_conv_state_layout.cache_clear)
    heads, value, key, steps = 40, 64, 128, 3
    spec = gdp_spec(640, tp_size, heads, value, key, steps)
    config, caches = geometry_caches(torch.bfloat16, False, state=spec)
    legacy = create_conv_temporal_state_spec(
        replace(spec, component_specs=()),
        {
            "v": steps * heads * value // tp_size,
            "k": steps * heads * key // tp_size,
            "q": heads * key // tp_size,
        },
    )
    split = derive_mamba_conv_split(legacy)
    conv, temporal = split.ssm_sizes
    expected = [*split.local_conv_offsets, (conv, temporal)]
    regions = [r for r in describe_regions(config, caches, 1024) if r.layer == "gdp"]
    assert [r.name for r in regions] == [
        *(f"gdp#conv/v{i}" for i in range(steps)),
        *(f"gdp#conv/k{i}" for i in range(steps)),
        "gdp#conv/q",
        "gdp#temporal",
    ]
    offset = 0
    for (start, length), count in zip(expected, [steps, steps, 1, 1]):
        parts = regions[offset : offset + count]
        assert parts[0].base == caches["gdp"].data_ptr() + start
        assert sum(r.length for r in parts) == length
        assert all(a.base + a.length == b.base for a, b in zip(parts, parts[1:]))
        assert all(r.block_stride == caches["gdp"].stride(0) for r in parts)
        offset += count


def bridge_worker(
    config,
    cache_config,
    caches,
    monkeypatch,
    nixl_cls=_RecordingNixl,
    engine_id="decoder",
    layout="BLHNC",
    tp_rank=0,
):
    from unittest.mock import MagicMock, patch

    from vllm.config import set_current_vllm_config
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker as bw
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
        NixlPullConnectorWorker,
    )

    class DeviceCache(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda", 0)

        def get_device(self):
            return 0

    backend = MagicMock()
    backend.get_name.return_value = "NEMOTRON_SHORTCUT_SDSA"
    backend.full_cls_name.return_value = (
        "vllm.models.nemotron_shortcut.nvidia.sdsa.backend.SdsaAttentionBackend"
    )
    backend.get_supported_kernel_block_sizes.return_value = [64]
    platform = MagicMock()
    platform.device_type = "cuda"
    platform.get_nixl_memory_type.return_value = "VRAM"
    config.cache_config.kv_cache_layout = layout
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", "DS")
    with (
        patch.object(bw, "NixlWrapper", nixl_cls),
        patch.object(bw, "get_tensor_model_parallel_rank", return_value=tp_rank),
        patch.object(
            bw,
            "get_tensor_model_parallel_world_size",
            return_value=config.parallel_config.tensor_parallel_size,
        ),
        patch.object(bw, "get_current_attn_backends", return_value=[backend]),
        patch.object(bw, "current_platform", platform),
        set_current_vllm_config(config),
    ):
        worker = NixlPullConnectorWorker(config, engine_id, cache_config)
        worker.register_kv_caches(
            {
                name: cache
                if cache_config.transfer_groups[
                    cache_config.transfer_group_index_by_layer[name]
                ].host_resident
                else cache.as_subclass(DeviceCache)
                for name, cache in caches.items()
            }
        )
    return worker


@dataclass
class HostRegistration:
    registered_host_pool: torch.Tensor


@dataclass
class HostLayer:
    hisparse_cache: HiSparseCacheHandle


def handshake_producer(worker, metadata, monkeypatch, tp_size=None):
    import contextlib
    import time
    from threading import Event
    from unittest.mock import MagicMock

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker as bw
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlHandshakePayload,
    )

    socket = MagicMock()
    ranks = metadata if isinstance(metadata, list) else [metadata]
    socket.recv_multipart.side_effect = [
        [
            msgspec.msgpack.encode(
                NixlHandshakePayload(worker.compat_hash, msgspec.msgpack.encode(peer))
            ),
            msgspec.msgpack.encode(time.perf_counter()),
        ]
        for peer in ranks
    ]
    monkeypatch.setattr(bw, "zmq_ctx", lambda *_: contextlib.nullcontext(socket))
    monkeypatch.setattr(bw.current_platform, "set_device", lambda *_: None)
    done = Event()
    future = worker._ensure_handshake(
        ranks[0].engine_id, "localhost", 1234, tp_size or worker.world_size
    )
    assert future is not None
    future.add_done_callback(lambda _: done.set())
    assert done.wait(10)
    future.result()


@pytest.fixture
def peers(bridge_config, monkeypatch):
    def make(
        cache_dtype="fp8",
        pages=11,
        manager=False,
        draft=False,
        num_spec=0,
        mtp=False,
        **worker_options,
    ):
        bridge_config.cache_config.cache_dtype = cache_dtype
        if mtp:
            set_mtp_config(bridge_config, num_spec)
        dtype = torch.bfloat16 if cache_dtype == "auto" else torch.uint8
        width = pages * 64
        host_config = deepcopy(bridge_config)
        host_config.attention_config.hisparse_config = HiSparseConfig()
        host_config.kv_transfer_config.kv_role = "kv_producer"
        hc, hv = geometry_caches(
            dtype,
            True,
            width,
            2 * width,
            nvfp4=cache_dtype == "nvfp4",
            draft=draft,
            num_spec=num_spec,
        )
        dc, dv = geometry_caches(
            dtype,
            False,
            width,
            width,
            nvfp4=cache_dtype == "nvfp4",
            draft=draft,
            num_spec=num_spec,
        )
        if draft:
            dc.kv_cache_groups.reverse()
        if manager:
            dv["core"] = dv["core"].view(3, 1, width, 288)
        for name in hc.kv_cache_groups[0].layer_names:
            host_config.compilation_config.static_forward_context[name] = HostLayer(
                HiSparseCacheHandle(HostRegistration(hv[name]))
            )
        host = bridge_worker(
            host_config, hc, hv, monkeypatch, engine_id="producer", layout="BLNHC"
        )
        device = bridge_worker(bridge_config, dc, dv, monkeypatch, **worker_options)
        workers.extend((host, device))
        metadata = msgspec.msgpack.decode(
            host.xfer_handshake_metadata.agent_metadata_bytes, type=NixlAgentMetadata
        )
        assert metadata == host.hisparse_pd.local
        assert host.compat_hash == device.compat_hash
        handshake_producer(device, metadata, monkeypatch)
        return host, device, hv, dv

    workers = []
    yield make
    for worker in workers:
        worker.shutdown()
        assert sorted(worker.nixl_wrapper.released_dlists) == sorted(
            worker.nixl_wrapper.dlists
        )


def incoming(
    tokens=700,
    local=([1], [1], [1]),
    remote=([2], [2], [2]),
    expiry=60,
    engine="producer",
    computed=(0, 0, 0),
):
    metadata = NixlConnectorMetadata()
    metadata.add_new_req_to_recv(
        "request",
        tuple(list(x) for x in local),
        dict(
            remote_block_ids=tuple(list(x) for x in remote),
            remote_engine_id=engine,
            remote_request_id="export",
            remote_host="localhost",
            remote_port=1234,
            remote_num_tokens=tokens,
            tp_size=2,
            remote_blocks_expiry_time=time.perf_counter() + expiry,
        ),
        local_num_computed_blocks=computed,
        awaiting_kvs=True,
    )
    return metadata


def copy_reads(worker):
    for _, lh, lids, rh, rids in worker.nixl_wrapper.xfers:
        dst, src = (
            worker.nixl_wrapper.dlists[lh][lids],
            worker.nixl_wrapper.dlists[rh][rids],
        )
        np.testing.assert_array_equal(dst[:, 1], src[:, 1])
        for d, r in zip(dst, src, strict=True):
            ctypes.memmove(int(d[0]), int(r[0]), int(d[1]))
    result = worker.get_transfer_results()
    assert result.finished_recving == {"request"} and not result.failed_recving
    worker.nixl_wrapper.xfers.clear()


def test_gdp_handoff_copies_running_state_leaves_scratch(peers):
    num_spec = 3
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
        NixlBaseConnectorScheduler,
    )

    host, device, hv, dv = peers(num_spec=num_spec, draft=True, mtp=True)
    hv["gdp"].copy_(
        (torch.arange(hv["gdp"].numel()) % 251).to(torch.uint8).reshape_as(hv["gdp"])
    )
    dv["gdp"].fill_(0x5E)

    def clipped(worker, running):
        config = worker.kv_cache_config
        scheduler = NixlBaseConnectorScheduler(worker.vllm_config, "test", config)
        return scheduler.get_exchange_clipped_blocks(
            tuple(
                [0, 3 - running, running, *range(3, 3 + num_spec)]
                if isinstance(group.manager_config.params, MambaManager.Params)
                else [running]
                for group in config.kv_cache_groups
            )
        )

    local, remote = clipped(device, 1), clipped(host, 2)
    device.start_load_kv(incoming(local=local, remote=remote))
    copy_reads(device)
    assert torch.equal(dv["gdp"][1], hv["gdp"][2])
    assert (dv["gdp"][[0, 2, *range(3, 3 + num_spec)]] == 0x5E).all()
    regions = describe_regions(device.kv_cache_config, dv, 512)
    state = [region for region in regions if region.layer == "gdp"]
    spec = device.kv_cache_config.transfer_groups[0].kv_cache_specs["gdp"]
    # Value and key per step (3 steps), query, and the recurrent state.
    assert len(state) == 8
    assert sum(region.length for region in state) == spec.page_size_bytes
    assert all(region.count == num_spec + 3 for region in state)
    assert all(region.pages_per_block == 1 for region in state)
    assert all(region.block_stride == spec.page_size_bytes + 128 for region in state)


@pytest.mark.parametrize("cache_dtype", ["fp8", "nvfp4"])
def test_draft_attention_pages_follow_target_handoff(peers, cache_dtype, monkeypatch):
    num_spec = 3
    from vllm.utils import torch_utils

    monkeypatch.setattr(
        torch_utils,
        "async_tensor_h2d",
        lambda data, **kw: torch.tensor(data, dtype=kw["dtype"]),
    )
    host, device, hv, dv = peers(cache_dtype, draft=True, num_spec=num_spec, mtp=True)
    for i, name in enumerate(hv):
        hv[name].fill_(i + 1)
        dv[name].fill_(0)
    local, remote = device.hisparse_pd.local, host.hisparse_pd.local
    for name in ("core", "index", "draft_core", "draft_index"):
        region = next(
            i for i, n in enumerate(local.region_names) if n.split("#")[0] == name
        )
        group = local.region_group_ids[region]
        assert group == device.kv_cache_config.transfer_group_index_by_layer[name]
        assert local.region_num_blocks[region] == (num_spec + 3) * 11
        assert remote.region_num_blocks[region] == (
            5 * 11 if name.endswith("core") else (num_spec + 3) * 22
        )
    device.start_load_kv(incoming(tokens=700, local=([1], [1], [1])))
    copy_reads(device)
    if cache_dtype == "nvfp4":
        assert torch.equal(
            dv["draft_core"][11:22], torch.full_like(dv["draft_core"][11:22], 4)
        )
    else:
        assert torch.equal(dv["draft_core"][1], hv["draft_core"][2])
    assert torch.equal(
        dv["draft_index"][11:22],
        hv["draft_index"][44:55],
    )
    assert not dv["draft_core"][: 11 if cache_dtype == "nvfp4" else 1].any()
    assert not dv["draft_index"][:11].any()
    if cache_dtype == "nvfp4":
        handshake_producer(host, local, monkeypatch)
        host.start_load_kv(
            incoming(
                tokens=700,
                local=([3], [1], [1]),
                remote=([1], [1], [1]),
                engine="decoder",
            )
        )
        copy_reads(host)
        assert torch.equal(hv["draft_core"][3], hv["draft_core"][2])


@pytest.mark.parametrize("name", ["NixlConnector", "NixlPullConnector"])
def test_hisparse_pd_opt_in_and_composition(name, bridge_config):
    child = dict(kv_connector=name, kv_connector_extra_config={"hisparse_pd": True})
    config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_producer",
        kv_connector_extra_config={
            "connectors": [child, {"kv_connector": "HiSparseConnector"}]
        },
    )
    assert not hisparse_pd_enabled(None)
    assert hisparse_pd_enabled(config)
    config.kv_connector_extra_config["connectors"].append(
        {"kv_connector": "OffloadingConnector"}
    )
    with pytest.raises(ValueError, match="requires only"):
        hisparse_pd_enabled(config)
    child["kv_connector_extra_config"]["hisparse_pd"] = "true"
    with pytest.raises(ValueError, match="boolean"):
        hisparse_pd_enabled(config)
    bridge_config.parallel_config.tensor_parallel_size = 3
    with pytest.raises(ValueError, match="hisparse_pd"):
        validate_config(bridge_config)


@pytest.mark.parametrize(
    "cache_dtype,pages,manager",
    [
        ("auto", 11, False),
        ("fp8", 11, False),
        ("nvfp4", 11, False),
        ("nvfp4", 257, True),
    ],
)
def test_prefill_export_decode_import_roundtrip(
    peers, monkeypatch, cache_dtype, pages, manager
):
    from vllm.utils import torch_utils
    from vllm.utils.torch_utils import nvfp4_split_data_scale

    monkeypatch.setattr(
        torch_utils,
        "async_tensor_h2d",
        lambda data, **kw: torch.tensor(data, dtype=kw["dtype"]),
    )
    host, device, hv, dv = peers(cache_dtype, pages, manager)
    for cache in hv.values():
        cache.copy_(
            (torch.arange(cache.numel()) % 251).to(cache.dtype).reshape_as(cache)
        )
    for cache in dv.values():
        cache.fill_(0x5E)
    source = hv["core"][2].clone()
    device.start_load_kv(
        incoming(
            2 * pages * 64 - 4,
            local=([1], [1, 2], [1]),
            remote=([1, 2], [2], [2]),
            computed=(1, 0, 0),
        )
    )
    copy_reads(device)
    torch.testing.assert_close(dv["gdp"][1], hv["gdp"][2])
    torch.testing.assert_close(
        dv["index"][pages : 3 * pages, 0],
        hv["index"].reshape(3, 2 * pages, 64, 72)[2],
    )
    if cache_dtype == "nvfp4":
        rows = source.transpose(0, 1).reshape(-1, 288)
        native = dv["core"].view(-1, 2, 64, 144)[pages : 2 * pages]
        for side in range(2):
            data, scales = nvfp4_split_data_scale(native[:, side : side + 1])
            assert torch.equal(
                data.reshape(-1, 128), rows[:, side * 144 : side * 144 + 128]
            )
            expected = rows[:, side * 144 + 128 : (side + 1) * 144].clone()
            if side:
                expected = (
                    expected.reshape(pages, 16, 4, 4, 4)
                    .permute(0, 1, 3, 4, 2)
                    .contiguous()
                )
            assert torch.equal(
                scales.view(torch.uint8).reshape(-1), expected.reshape(-1)
            )
        before = len(host.nixl_wrapper.dlists)
        with pytest.raises(ValueError, match="kv_cache_layout"):
            host.add_remote_agent(
                replace(device.hisparse_pd.local, kv_cache_layout="LBNHC"),
                remote_tp_size=2,
            )
        assert len(host.nixl_wrapper.dlists) == before
        handshake_producer(host, device.hisparse_pd.local, monkeypatch)
        host.start_load_kv(
            incoming(
                pages * 64 - 4,
                local=([3], [1], [1]),
                remote=([1], [1], [1]),
                engine="decoder",
            )
        )
        copy_reads(host)
        assert torch.equal(hv["core"][3], source)
    else:
        assert torch.equal(dv["core"][1], source)
    assert torch.equal(hv["core"][2], source)
    untouched = (
        dv["core"].view(-1, 2, 64, 144)[2 * pages :]
        if cache_dtype == "nvfp4"
        else dv["core"][2:]
    )
    assert (untouched == 0x5E).all()


@pytest.mark.parametrize(
    "field,value",
    [
        ("hisparse_pd", False),
        ("hisparse_host", False),
        ("region_names", []),
        ("block_lens", [1] * 6),
        ("region_block_sizes", [1] * 6),
        ("region_pages_per_block", [0] * 6),
        ("region_kernel_elements", [0] * 6),
        ("region_num_blocks", [0] * 6),
        ("region_page_strides", [1] * 6),
        ("region_kernel_strides", [1] * 6),
        ("region_mem_types", ["VRAM"] * 6),
    ],
)
def test_peer_geometry_rejected_before_registration(peers, field, value):
    host, device, _, _ = peers()
    if isinstance(value, list) and value:
        value = value[:1] * len(host.hisparse_pd.local.region_names)
    before = len(device.nixl_wrapper.dlists)
    with pytest.raises(ValueError, match="hisparse_pd"):
        device.add_remote_agent(
            replace(host.hisparse_pd.local, engine_id="invalid", **{field: value}),
            remote_tp_size=2,
        )
    assert len(device.nixl_wrapper.dlists) == before
    metadata = host.hisparse_pd.local
    assert device.add_remote_agent(metadata, remote_tp_size=2) == "remote-agent"
    assert len(device.nixl_wrapper.dlists) == before


@pytest.mark.parametrize("change", ["missing", "offset"])
def test_peer_state_views_rejected_before_registration(peers, change):
    host, device, _, _ = peers()
    metadata = deepcopy(host.hisparse_pd.local)
    metadata.engine_id = "invalid"
    views = metadata.layer_meta_tensors["gdp"]
    component = next(iter(views))
    offset, shape, stride = views[component]
    if change == "missing":
        metadata.layer_meta_tensors.clear()
    else:
        views[component] = (offset + 2, shape, stride)
    before = len(device.nixl_wrapper.dlists)
    with pytest.raises(ValueError, match="layer_meta_tensors"):
        device.add_remote_agent(metadata, remote_tp_size=2)
    assert len(device.nixl_wrapper.dlists) == before
    assert "invalid" not in device.hisparse_pd.remote


@pytest.mark.parametrize(
    "expiry,group,block",
    [
        (-60, None, None),
        (60, 0, -1),
        (60, 0, 0),
        (60, 0, 5),
        (60, 0, None),
        (60, 2, None),
    ],
)
def test_expiry_and_index_bounds_reject_reads(peers, expiry, group, block):
    _, device, _, _ = peers()
    request = incoming(expiry=expiry)
    if group is not None:
        request.reqs_to_recv["request"].remote.block_ids[group][:] = (
            [] if block is None else [block]
        )
    device.start_load_kv(request)
    assert device.nixl_wrapper.xfers == []
    assert device.get_transfer_results().failed_recving == {"request"}


@pytest.mark.parametrize("exported", [None, 0, -1, True, 701, 702, "700", 700])
def test_exact_prefix_metadata(bridge_config, exported):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_scheduler import (
        NixlPullConnectorScheduler,
    )

    cache_config, _ = geometry_caches(torch.bfloat16, False)
    consumer = NixlPullConnectorScheduler(bridge_config, "decoder", cache_config)
    request = create_request(num_tokens=701, do_remote_prefill=True)
    request.kv_transfer_params["remote_num_tokens"] = exported
    assert consumer.get_num_new_matched_tokens(request, 0) == (
        (700, True) if exported == 700 else (0, False)
    )


@pytest.mark.parametrize("failure", ["post", "poll", "conversion"])
def test_failed_reads_drain_before_retry(peers, monkeypatch, failure):
    from vllm.utils import torch_utils

    states, started, notifications = {}, [], []

    class Transport(_RecordingNixl):
        def make_prepped_xfer(self, *args, **kwargs):
            handle = super().make_prepped_xfer(*args, **kwargs)
            states[handle] = "PROC"
            return handle

        def transfer(self, handle):
            started.append(handle)
            if failure == "post" and len(started) == 2:
                raise RuntimeError("transfer failed")

        def check_xfer_state(self, handle):
            return states[handle]

        def release_xfer_handle(self, handle):
            if states[handle] == "PROC":
                raise RuntimeError("transfer is active")

        def send_notif(self, agent, notif_msg=None):
            notifications.append(notif_msg)

    monkeypatch.setattr(
        torch_utils,
        "async_tensor_h2d",
        lambda data, **kw: torch.tensor(data, dtype=kw["dtype"]),
    )
    _, worker, _, _ = peers("nvfp4", nixl_cls=Transport)
    worker.start_load_kv(incoming())
    handles = list(states)
    assert len(handles) == 2
    if failure == "poll":
        states[handles[0]] = "ERR"
    first = worker.get_transfer_results()
    assert not first.finished_recving and not first.failed_recving
    assert not notifications
    for handle in handles:
        states[handle] = "DONE"
    with monkeypatch.context() as patch:
        if failure == "conversion":

            def fail(*args, **kwargs):
                raise MemoryError("conversion buffer")

            patch.setattr(torch, "empty_like", fail)
        drained = worker.get_transfer_results()
    assert drained.finished_recving == drained.failed_recving == {"request"}
    assert not notifications
    worker.start_load_kv(incoming())
    for handle in states:
        states[handle] = "DONE"
    retried = worker.get_transfer_results()
    assert retried.finished_recving == {"request"} and not retried.failed_recving
    assert notifications == [b"export:1"]


def test_descriptor_indices_split_at_native_limit(peers, monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import hisparse_pd

    limit = np.iinfo(np.int8)
    monkeypatch.setattr(hisparse_pd.np, "iinfo", lambda _: limit)
    _, worker, _, _ = peers(pages=33)
    worker.start_load_kv(incoming(33 * 64 - 4))
    assert len(worker.nixl_wrapper.xfers) == 3
    result = worker.get_transfer_results()
    assert result.finished_recving == {"request"} and not result.failed_recving


def test_memory_release_preserves_registration(peers):
    _, worker, _, _ = peers()
    registrations, descriptors = (
        list(worker._registered_descs),
        dict(worker._local_desc_lists),
    )
    with pytest.raises(RuntimeError, match="memory release.*hisparse_pd"):
        worker.unregister_kv_caches()
    assert worker._registered_descs == registrations
    assert worker._local_desc_lists == descriptors


def test_hisparse_geometry_rejects_invalid_backing_view(monkeypatch):
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", "DS")
    config, caches = geometry_caches(torch.uint8, True)
    caches["core"] = caches["core"][:, :, :, ::2]
    with pytest.raises(ValueError, match="contiguous"):
        describe_regions(config, caches, 512)


def mixed_endpoint(tp, host):
    config, caches = geometry_caches(
        torch.uint8,
        host,
        128,
        256,
        state=gdp_spec(128, tp_size=tp, num_heads=8),
    )
    regions = describe_regions(config, caches, 512)
    metadata = dict(
        engine_id="producer",
        agent_metadata=b"rank0",
        device_id=0,
        num_blocks=config.num_blocks,
        block_size=64,
        kv_cache_layout="BLHNC",
        physical_blocks_per_group=[1, 4, 1],
        attn_backend_name="NEMOTRON_SHORTCUT_SDSA",
        kv_caches_base_addr=[r.base for r in regions],
        block_lens=[r.length for r in regions],
        block_strides=[r.block_stride for r in regions],
        region_names=[r.name for r in regions],
        region_num_blocks=[r.count for r in regions],
        region_group_ids=[r.group for r in regions],
        region_members=[[r.layer] for r in regions],
        region_mem_types=[r.memory for r in regions],
        region_block_sizes=[r.block_size for r in regions],
        region_pages_per_block=[r.pages_per_block for r in regions],
        region_page_strides=[r.page_stride for r in regions],
        region_token_sizes=[r.token_size for r in regions],
        region_kernel_elements=[
            r.kernel_elements or r.pages_per_block for r in regions
        ],
        region_kernel_strides=[r.kernel_stride or r.block_stride for r in regions],
        hisparse_pd=True,
        hisparse_host=host,
        layer_meta_tensors={
            "gdp": serialize_layer_meta_tensors(
                _state_views(
                    config.kv_cache_groups[2].kv_cache_specs["gdp"], caches["gdp"]
                )
            )
        },
    )
    return (
        config,
        caches,
        msgspec.msgpack.decode(
            msgspec.msgpack.encode(metadata), type=NixlAgentMetadata
        ),
    )


def head_coded_state(tp, rank):
    heads = 8 // tp
    parts = []
    for part, steps, width in [
        (0, 3, 8 * 3 * 2),
        (1, 3, 16 * 3 * 2),
        (2, 1, 16 * 3 * 2),
        (3, 1, 8 * 16 * 4),
    ]:
        for step in range(steps):
            for head in range(rank * heads, (rank + 1) * heads):
                parts.append(
                    (torch.arange(width) + part * 53 + step * 17 + head * 7).to(
                        torch.uint8
                    )
                )
    return torch.cat(parts)


class MixedTransport(_RecordingNixl):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.states = {}
        self.notifications = []

    def add_remote_agent(self, metadata):
        return metadata.decode()

    def make_prepped_xfer(self, *args, **kwargs):
        handle = super().make_prepped_xfer(*args, **kwargs)
        self.states[handle] = "PROC"
        return handle

    def check_xfer_state(self, handle):
        return self.states[handle]

    def send_notif(self, agent, notif_msg=None):
        self.notifications.append((agent, notif_msg))


def mixed_worker(bridge_config, monkeypatch, producer, decoder, tp_rank=0):
    bridge_config.parallel_config.tensor_parallel_size = decoder
    bridge_config.cache_config.cache_dtype = "fp8"
    config, caches, _ = mixed_endpoint(decoder, False)
    worker = bridge_worker(
        bridge_config,
        config,
        caches,
        monkeypatch,
        nixl_cls=MixedTransport,
        tp_rank=tp_rank,
    )
    sources = [mixed_endpoint(producer, True) for _ in range(producer)]
    for rank, (_, _, metadata) in enumerate(sources):
        metadata.agent_metadata = f"rank{rank}".encode()
    ranks = worker.transfer_topo.handshake_target_ranks(producer)
    handshake_producer(
        worker, [sources[rank][2] for rank in ranks], monkeypatch, producer
    )
    return worker, caches, sources


def mixed_request(producer, empty=False):
    metadata = incoming(124, local=([], [], []) if empty else ([1], [1], [1]))
    metadata.reqs_to_recv["request"].tp_size = producer
    return metadata


@pytest.mark.parametrize(
    "producer,decoder,tp_rank",
    [(2, 4, rank) for rank in range(4)] + [(4, 2, rank) for rank in range(2)],
)
def test_mixed_tp_descriptors_copy_global_heads_and_pages_once(
    bridge_config, monkeypatch, producer, decoder, tp_rank
):
    worker, caches, sources = mixed_worker(
        bridge_config, monkeypatch, producer, decoder, tp_rank=tp_rank
    )
    try:
        for rank, (_, views, _) in enumerate(sources):
            views["core"].fill_(31 + rank)
            views["core"][1].fill_(11 + rank)
            views["index"].fill_(61 + rank)
            views["gdp"][2].copy_(head_coded_state(producer, rank))
        caches["core"][2].fill_(77)
        metadata = incoming(252, remote=([1, 2], [2], [2]), computed=(1, 0, 0))
        metadata.reqs_to_recv["request"].tp_size = producer
        worker.start_load_kv(metadata)
        transport = worker.nixl_wrapper
        agents = {transport.dlist_sides[rh][0] for _, _, _, rh, _ in transport.xfers}
        ranks = worker.transfer_topo.handshake_target_ranks(producer)
        assert agents == {f"rank{r}" for r in ranks}
        for _, lh, lids, rh, rids in transport.xfers:
            for dst, src in zip(
                transport.dlists[lh][lids], transport.dlists[rh][rids], strict=True
            ):
                assert dst[1] == src[1]
                ctypes.memmove(int(dst[0]), int(src[0]), int(dst[1]))
        assert (caches["core"][1] == 31 + ranks[0]).all()
        assert (caches["core"][0] == 0).all()
        assert (caches["core"][2] == 77).all()
        end = 8
        assert (caches["index"][4:end] == 61 + ranks[0]).all()
        assert (caches["index"][:4] == 0).all()
        assert (caches["index"][end:] == 0).all()
        assert torch.equal(
            caches["gdp"][1].view(torch.uint8).reshape(-1),
            head_coded_state(decoder, tp_rank),
        )
        assert (caches["gdp"][[0, 2]] == 0).all()
        core_bytes = sum(
            int(d[1])
            for _, lh, lids, _, _ in transport.xfers
            for d in transport.dlists[lh][lids]
            if caches["core"][1].data_ptr() <= d[0] < caches["core"][2].data_ptr()
        )
        assert core_bytes == 2 * 64 * 512
        index_bytes = sum(
            int(d[1])
            for _, lh, lids, _, _ in transport.xfers
            for d in transport.dlists[lh][lids]
            if caches["index"].data_ptr()
            <= d[0]
            < caches["index"].data_ptr() + caches["index"].nbytes
        )
        assert index_bytes == 4 * 64 * 72
    finally:
        worker.shutdown()


@pytest.mark.parametrize("producer,decoder,tp_rank", [(2, 4, 1), (4, 2, 1)])
def test_mixed_tp_all_sources_complete_before_notification(
    bridge_config, monkeypatch, producer, decoder, tp_rank
):
    worker, _, _ = mixed_worker(
        bridge_config, monkeypatch, producer, decoder, tp_rank=tp_rank
    )
    try:
        transport = worker.nixl_wrapper
        ranks = worker.transfer_topo.handshake_target_ranks(producer)
        worker.start_load_kv(mixed_request(producer))
        if producer > decoder:
            for handle, (_, _, _, remote, _) in zip(
                transport.states, transport.xfers, strict=True
            ):
                if transport.dlist_sides[remote][0] == f"rank{ranks[0]}":
                    transport.states[handle] = "DONE"
        else:
            transport.states[next(iter(transport.states))] = "DONE"
        assert not worker.get_transfer_results().finished_recving
        assert not transport.notifications
        transport.states = dict.fromkeys(transport.states, "DONE")
        assert worker.get_transfer_results().finished_recving == {"request"}
        expected = [
            (f"rank{r}", f"export:{max(decoder // producer, 1)}".encode())
            for r in ranks
        ]
        assert transport.notifications == expected
        transport.notifications.clear()
        worker.start_load_kv(mixed_request(producer, empty=True))
        assert worker.get_transfer_results().finished_recving == {"request"}
        assert transport.notifications == expected
    finally:
        worker.shutdown()
        assert sorted(worker.nixl_wrapper.released_dlists) == sorted(
            worker.nixl_wrapper.dlists
        )
