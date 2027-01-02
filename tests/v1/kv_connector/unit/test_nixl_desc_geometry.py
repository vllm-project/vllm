# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end NIXL descriptor geometry invariants for hybrid MLA+SSM models
under heterogeneous P/D block geometry (TP-sharded KDA-style state, so
the mamba-aligned logical block size differs between P and D while the
kernel-granularity pages stay equal).

The invariant under test: every LOCAL byte range a request's READ transfers
into must lie within that request's own blocks. A violation means an
incoming transfer can overwrite a co-resident request's KV or mamba state
mid-decode (silent corruption of an unrelated request).
"""

import bisect
import contextlib
import dataclasses
import math
from collections import defaultdict
from dataclasses import dataclass, replace
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import msgspec
import numpy as np
import pytest
import torch

from tests.v1.kv_connector.unit.utils import (
    KVCacheGroupSpec,
    make_kv_cache_group_from_specs,
    remote_stage,
)
from vllm.config import ParallelConfig, set_current_vllm_config
from vllm.distributed.kv_transfer.kv_connector.utils import (
    KVOutputAggregator,
    serialize_layer_meta_tensors,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker as bw
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlAgentMetadata,
    NixlConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
    NixlPullConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker import (
    NixlPushConnectorWorker,
)
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache
from vllm.models.kimi_k3.common.dsa_cache import KimiK3IndexerBackend
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerBackend,
    Glm5NextIndexerBackend,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheLayout,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.request import RequestStatus
from vllm.v1.worker.utils import allocate_kv_cache

from .utils import (
    as_pipeline_stage,
    as_single_stage,
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    expand_strided_descs,
    gdn_spec,
    make_kv_cache_group,
    pair_groups,
    pair_locals,
    pair_remotes,
)


class _RecordingNixl:
    """Minimal NIXL wrapper stand-in that records descriptor lists and
    prepared transfers so tests can resolve desc ids to byte ranges."""

    def __init__(self, *args, **kwargs):
        self.dlists: dict[int, np.ndarray] = {}
        self.xfers: list[tuple] = []
        self.registered: list[tuple[list[tuple], object]] = []
        self._next_handle = 1

    def get_reg_descs(self, caches_data, mem_type):
        return caches_data

    def register_memory(self, descs, backends=None):
        self.registered.append((descs, backends))

    def deregister_memory(self, descs):
        pass

    def get_agent_metadata(self):
        return b"agent-meta"

    def get_xfer_descs(self, blocks_data, mem_type):
        return blocks_data

    def prep_xfer_dlist(self, agent, descs, mem_type=None):
        handle = self._next_handle
        self._next_handle += 1
        # Store per-block (addr, len, dev) rows so desc ids index directly.
        self.dlists[handle] = expand_strided_descs(np.asarray(descs, dtype=np.uint64))
        return handle

    def add_remote_agent(self, metadata):
        return "remote-agent"

    def make_prepped_xfer(
        self, op, local_handle, local_ids, remote_handle, remote_ids, notif_msg=None
    ):
        handle = self._next_handle
        self._next_handle += 1
        self.xfers.append(
            (
                op,
                local_handle,
                np.asarray(local_ids),
                remote_handle,
                np.asarray(remote_ids),
            )
        )
        return handle

    def transfer(self, handle):
        pass

    def check_xfer_state(self, handle):
        return "DONE"

    def get_xfer_telemetry(self, handle):
        from types import SimpleNamespace

        return SimpleNamespace(
            xferDuration=1.0, postDuration=1.0, totalBytes=1, descCount=1
        )

    def release_xfer_handle(self, handle):
        pass

    def release_dlist_handle(self, handle):
        pass

    def send_notif(self, agent, notif_msg=None):
        pass

    def get_new_notifs(self):
        return {}

    def remove_remote_agent(self, agent):
        pass


def _make_packed_mla_view_worker(
    layouts,
    block_stride,
    *,
    num_blocks=4,
    pp_size=1,
    backend_names=("FLASHMLA",),
    indexer_layer=None,
    mamba_layer=None,
    worker_cls=NixlPushConnectorWorker,
    one_group=False,
):
    """Register real strided views; only NIXL and distributed runtime are fake.

    Each layer is a cache group of its own unless `one_group`."""
    block_size = 16
    tensors, groups = [], []
    for name, (offset, page_size) in layouts.items():
        spec = (
            MambaSpec(
                block_size=block_size,
                shapes=((page_size,),),
                dtypes=(torch.uint8,),
                mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
            )
            if name == mamba_layer
            else MLAAttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=page_size // block_size,
                dtype=torch.uint8,
                cache_role=SparseCacheRole.INDEXER
                if name == indexer_layer
                else SparseCacheRole.SPARSE,
            )
        )
        tensor = KVCacheTensor(
            size=num_blocks * block_stride,
            layers=[name],
            layer_stride=page_size,
            block_stride=block_stride,
            offset=offset,
        )
        tensors.append(tensor)
        groups.append(KVCacheGroupSpec([name], spec))

    if one_group:
        groups = [KVCacheGroupSpec(list(layouts), spec)]
    kv_cache_config = KVCacheConfig(num_blocks, tensors, groups)
    caches = allocate_kv_cache(
        kv_cache_config, torch.device("cpu"), KVCacheLayout.BLHNC
    )
    config = create_vllm_config(block_size=block_size)
    config.parallel_config.pipeline_parallel_size = pp_size
    assert config.kv_transfer_config is not None
    config.kv_transfer_config.kv_role = "kv_producer"
    config.cache_config.kv_cache_layout = "BLHNC"
    if indexer_layer in layouts:
        # The cache layer registers itself in the config's forward context.
        with set_current_vllm_config(config):
            DeepseekV32IndexerCache(
                128, torch.uint8, indexer_layer, config.cache_config
            )
    if mamba_layer in layouts:
        config.compilation_config.static_forward_context[mamba_layer] = MagicMock(
            spec=MambaBase, **{"get_attn_backend.return_value": GDNAttentionBackend}
        )
    backends = []
    for name in backend_names:
        # A backend class is used as is.
        if isinstance(name, type):
            backends.append(name)
            continue
        backend = MagicMock()
        backend.get_supported_kernel_block_sizes.return_value = [block_size]
        backend.get_name.return_value = name
        backend.full_cls_name.return_value = f"fake.{name}"
        backends.append(backend)
    with (
        patch.object(bw, "NixlWrapper", _RecordingNixl),
        patch.object(bw, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(bw, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(bw, "get_current_attn_backends", return_value=backends),
        patch("threading.Thread"),
    ):
        worker = worker_cls(
            config,
            "producer" if pp_size > 1 else "consumer",
            as_single_stage(kv_cache_config),
        )
        worker.use_mla = True
        worker.register_kv_caches(caches)
    return worker, caches.memory.base_tensors[0]


def _stage_descs(worker, engine_id="remote", rank=0):
    """The local desc list of a remote engine's stage and remote `rank`'s."""
    stage, dlists = remote_stage(worker, engine_id), worker.nixl_wrapper.dlists
    local_descs = stage.local_descs
    assert local_descs is not None
    return dlists[local_descs.handle], dlists[stage.xfer_side_handles[rank]]


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "worker_cls", [NixlPullConnectorWorker, NixlPushConnectorWorker]
)
@pytest.mark.parametrize("num_layers", [1, 2])
@pytest.mark.parametrize("one_group", [True, False])
def test_interleaved_mla_layers_of_a_group_move_one_descriptor_per_block(
    num_layers, worker_cls, one_group
):
    # BLHNC interleaves every layer's page of a block. Each layer is a region;
    # the abutting pages of a cache group move as one descriptor per block.
    layouts = {f"L{i}": (i * 128, 128) for i in range(num_layers)}
    stride = num_layers * 128
    worker, raw = _make_packed_mla_view_worker(
        layouts, stride, worker_cls=worker_cls, one_group=one_group
    )
    assert worker.num_regions == num_layers
    assert worker._registered_descs == [[(raw.data_ptr(), raw.nbytes, 0, "")]]
    assert worker.region_members == [[name] for name in layouts]
    metadata = msgspec.msgpack.decode(
        worker.xfer_handshake_metadata.agent_metadata_bytes, type=NixlAgentMetadata
    )
    assert metadata.block_lens == [128] * num_layers
    assert metadata.block_strides == [stride] * num_layers
    metadata.engine_id = "remote"
    worker.add_remote_agent(metadata)
    local, remote = _stage_descs(worker)
    if one_group:
        expected = [[raw.data_ptr() + b * stride, stride, 0] for b in range(4)]
    else:
        # Cache groups move their own pages.
        expected = [
            [raw.data_ptr() + offset + b * stride, 128, 0]
            for offset, _ in layouts.values()
            for b in range(4)
        ]
    assert local.tolist() == remote.tolist() == expected


@pytest.mark.cpu_test
def test_layer_region_addresses_its_pages_inside_interleaved_blocks():
    worker, raw = _make_packed_mla_view_worker({"L0": (64, 128)}, 192)
    metadata = msgspec.msgpack.decode(
        worker.xfer_handshake_metadata.agent_metadata_bytes, type=NixlAgentMetadata
    )
    assert metadata.kv_caches_base_addr == [raw.data_ptr() + 64]
    assert metadata.block_lens == [128]
    assert metadata.block_strides == [192]
    assert metadata.region_members == [["L0"]]


@pytest.mark.cpu_test
def test_peers_placing_layers_differently_in_a_block_pair_by_layer():
    producer, p_raw = _make_packed_mla_view_worker(
        {"L0": (0, 128), "L1": (128, 64)}, 192
    )
    consumer, d_raw = _make_packed_mla_view_worker(
        {"L0": (64, 128), "L1": (0, 64)}, 192
    )
    metadata = msgspec.msgpack.decode(
        producer.xfer_handshake_metadata.agent_metadata_bytes, type=NixlAgentMetadata
    )
    metadata.engine_id = "remote"
    consumer.add_remote_agent(metadata)
    local, remote = _stage_descs(consumer)
    assert local.tolist() == [
        [d_raw.data_ptr() + offset + b * 192, num_bytes, 0]
        for offset, num_bytes in ((64, 128), (0, 64))
        for b in range(4)
    ]
    assert remote.tolist() == [
        [p_raw.data_ptr() + offset + b * 192, num_bytes, 0]
        for offset, num_bytes in ((0, 128), (128, 64))
        for b in range(4)
    ]


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "remote_backends, compatible",
    [
        (("FLASH_ATTN", "FLASHMLA"), True),
        (("FLASHMLA", "OTHER"), False),
        (("FLASHMLA",), False),
    ],
)
def test_packed_push_compatibility_hash_uses_all_backends_in_stable_order(
    remote_backends, compatible
):
    producer, _ = _make_packed_mla_view_worker(
        {"L0": (0, 128)},
        128,
        pp_size=2,
        backend_names=("FLASHMLA", "FLASH_ATTN"),
    )
    consumer, _ = _make_packed_mla_view_worker(
        {"L0": (0, 128)}, 128, backend_names=remote_backends
    )
    assert (producer.compat_hash == consumer.compat_hash) is compatible


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "worker_cls", [NixlPullConnectorWorker, NixlPushConnectorWorker]
)
@pytest.mark.parametrize(
    "layer_kind, backend",
    [
        ("indexer_layer", DeepseekV32IndexerBackend),
        ("mamba_layer", GDNAttentionBackend),
    ],
)
def test_compatibility_hash_ignores_non_attention_backends(
    worker_cls, layer_kind, backend
):
    """GLM-5.x builds an indexer on some layers only, and Mamba/SSM hybrids
    interleave SSM with attention layers, so a PP stage may start on such a
    layer, on an attention layer, or hold none of them. All must hash
    alike."""
    cases = [
        ({"X": (0, 64), "L0": (64, 128)}, (backend, "FLASHMLA_SPARSE")),
        ({"L0": (0, 128), "X": (128, 64)}, ("FLASHMLA_SPARSE", backend)),
        ({"L0": (0, 128)}, ("FLASHMLA_SPARSE",)),
    ]
    hashes = {
        _make_packed_mla_view_worker(
            layouts,
            192,
            backend_names=backends,
            worker_cls=worker_cls,
            **{layer_kind: "X"},
        )[0].compat_hash
        for layouts, backends in cases
    }
    assert len(hashes) == 1


@pytest.mark.cpu_test
@pytest.mark.parametrize("p_num_blocks, d_num_blocks", [(4, 4), (4, 6), (6, 4)])
def test_packed_mla_pp_pairs_asymmetric_strides_and_overlapping_layers(
    p_num_blocks, d_num_blocks
):
    # Different cache groups overlay pages of different sizes at the same address.
    # PP also changes both the placement and the stride of the matching D pages.
    producer, p_raw = _make_packed_mla_view_worker(
        {"L2": (0, 128), "L2.swa": (0, 64), "L3": (128, 64)},
        192,
        num_blocks=p_num_blocks,
        pp_size=2,
    )
    consumer, d_raw = _make_packed_mla_view_worker(
        {"L0": (0, 128), "L2": (128, 128), "L2.swa": (0, 64), "L3": (64, 64)},
        256,
        num_blocks=d_num_blocks,
    )
    assert producer.block_len_per_layer == [128, 64, 64]
    assert producer.region_members == [["L2"], ["L2.swa"], ["L3"]]
    # Each decoder TP rank receives the complete MLA page, without head slicing.
    for rank in (0, 1):
        metadata = msgspec.msgpack.decode(
            consumer.xfer_handshake_metadata.agent_metadata_bytes,
            type=NixlAgentMetadata,
        )
        producer.add_remote_agent(metadata, remote_tp_rank=rank, remote_tp_size=2)
        stage = remote_stage(producer, consumer.engine_id)
        # L0 is another stage's.
        assert pair_remotes(stage.pairs) == [1, 2, 3]
        local_ids, remote_ids = producer._compute_desc_ids(
            stage, rank, [[1], [2], [3]], [[3], [1], [2]]
        )
        local_descs, remote_descs = _stage_descs(producer, consumer.engine_id, rank)
        assert local_descs[local_ids].tolist() == [
            [p_raw.data_ptr() + 192, 128, 0],
            [p_raw.data_ptr() + 2 * 192, 64, 0],
            [p_raw.data_ptr() + 128 + 3 * 192, 64, 0],
        ]
        assert len(remote_descs) == 3 * d_num_blocks
        assert remote_descs[remote_ids].tolist() == [
            [d_raw.data_ptr() + 128 + 3 * 256, 128, 0],
            [d_raw.data_ptr() + 256, 64, 0],
            [d_raw.data_ptr() + 64 + 2 * 256, 64, 0],
        ]


@pytest.mark.cpu_test
@pytest.mark.parametrize("remote_block_size", [8, 32])
def test_packed_mla_rejects_unequal_block_sizes_before_peer_registration(
    remote_block_size,
):
    producer, _ = _make_packed_mla_view_worker({"L0": (0, 128)}, 128, pp_size=2)
    metadata = msgspec.msgpack.decode(
        producer.xfer_handshake_metadata.agent_metadata_bytes, type=NixlAgentMetadata
    )
    metadata.engine_id = "remote"
    metadata.block_size = remote_block_size
    with pytest.raises(NotImplementedError, match="identical P/D block sizes"):
        producer.add_remote_agent(metadata)
    assert not producer.nixl_wrapper.dlists  # No desc list was prepared.
    assert producer.source_ranks == {}
    assert "remote" not in producer.dst_num_blocks
    with pytest.raises(KeyError):
        producer.transfer_topo.get_engine_info("remote")


@pytest.mark.cpu_test
def test_local_descriptors_follow_each_region_pool_capacity():
    descs, starts, _ = bw.NixlBaseConnectorWorker._byte_range_descs(
        [(0, 0, 16, 1), (1, 0, 16, 1), (0, 0, 16, 1)],
        [(100, 16, 16, 2), (1000, 16, 16, 3)],
        device_id=0,
    )

    # One (addr, len, dev, stride, count) range per region, sized to its pool;
    # a range listed twice shares its descs.
    assert descs.tolist() == [[100, 16, 0, 16, 2], [1000, 16, 0, 16, 3]]
    assert starts == {(0, 0, 16, 1): 0, (1, 0, 16, 1): 2}


def _register_overlaid_mla_worker(*, push_pp: bool = False, tail_bytes: int = 0):
    """Register two MLA layers overlaid on one allocation.

    `tail_bytes` leaves spare bytes past the last block, the way an allocation
    rounded up to a page boundary does.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker as bw
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker import (
        NixlPushConnectorWorker,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )
    from vllm.v1.attention.backends.mla.flashmla import FlashMLABackend
    from vllm.v1.kv_cache_interface import (
        KVCacheConfig,
        KVCacheTensor,
        MLAAttentionSpec,
    )

    num_blocks = 4
    spec = MLAAttentionSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.uint8,
    )
    page_size = spec.page_size_bytes
    block_stride = 2 * page_size
    layer_names = ["layer.0", "layer.1"]
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=num_blocks * block_stride + tail_bytes,
                layers=[name],
                layer_stride=page_size,
                block_stride=block_stride,
            )
            for name in layer_names
        ],
        kv_cache_groups=[KVCacheGroupSpec([name], spec) for name in layer_names],
    )
    caches = allocate_kv_cache(
        kv_cache_config, torch.device("cpu"), KVCacheLayout.LBNHC
    )
    (allocation,) = caches.memory.base_tensors

    worker_cls = NixlPushConnectorWorker if push_pp else NixlConnectorWorker
    worker = object.__new__(worker_cls)
    if push_pp:
        assert isinstance(worker, NixlPushConnectorWorker)
        worker._push_writer_stop = Event()
        worker._push_writer_wake = Event()
        worker._push_writer_thread = MagicMock()
        worker._sending_transfers_lock = Lock()
        worker._sending_transfers = defaultdict(list)
    worker.tp_rank = 0
    worker.world_size = 1
    worker.transfer_tp_rank = 0
    worker.transfer_tp_size = 1
    worker.block_size = 4
    worker.engine_id = "local-engine"
    worker.use_mla = True
    worker.model_config = MagicMock()
    worker.model_config.get_total_num_kv_heads.return_value = 1
    worker.attn_backends = [FlashMLABackend]
    worker._has_mamba = False
    worker._is_csa_linear = False
    worker.vllm_config = MagicMock()
    worker.backend_name = "FLASHMLA"
    worker.num_blocks = num_blocks
    worker.nixl_memory_type = "VRAM"
    worker.nixl_backends = None
    worker.nixl_wrapper = _RecordingNixl()
    worker._has_agent = True
    worker._registered_descs = []
    worker.dst_num_blocks = {}
    worker._remote_stages = {}
    worker.kv_caches_base_addr = defaultdict(dict)
    worker.kv_cache_layout = "LBNHC"
    worker.host_buffer_kv_cache_layout = "LBNHC"
    worker._physical_blocks_per_logical_kv_block = 1
    worker._logical_num_blocks = num_blocks
    worker.region_mem_types = []
    worker.region_group_ids = []
    worker._mixed_mem_types = False
    worker.region_num_blocks = []
    worker.source_ranks = {}
    worker.block_len_per_layer = []
    worker.block_stride_per_layer = []
    worker.device_id = 0
    worker.use_host_buffer = False
    worker.host_xfer_buffers = {}
    worker.device_kv_caches = {}
    worker.pp_size = 2 if push_pp else 1
    worker._is_hma_required = True
    worker._has_packed_cache = False
    worker.dcp_size = 1
    worker.pcp_size = 1
    worker.kv_buffer_device = "cuda"
    worker._layer_specs = {name: spec for name in caches}
    worker._layer_views = {}
    worker.kv_cache_config = kv_cache_config

    with (
        patch.object(bw, "TransferTopology", return_value=MagicMock()),
        patch.object(bw, "compute_nixl_compatibility_hash", return_value="hash"),
    ):
        worker.register_kv_caches(caches)

    return SimpleNamespace(
        worker=worker,
        allocation=allocation,
        num_blocks=num_blocks,
        block_stride=block_stride,
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize("push_pp", [False, True])
def test_overlaid_transfer_groups_are_regions_of_the_same_blocks(push_pp):
    """Groups overlaid on one allocation are each a region of its blocks."""
    registered = _register_overlaid_mla_worker(push_pp=push_pp)
    worker = registered.worker
    allocation = registered.allocation
    num_blocks = registered.num_blocks
    block_stride = registered.block_stride

    assert worker.region_group_ids == [0, 1]
    assert worker.block_stride_per_layer == [block_stride] * 2
    assert worker.nixl_wrapper.registered[0][0] == [
        (allocation.data_ptr(), allocation.nbytes, 0, "")
    ]
    expected_addrs = [
        allocation.data_ptr() + block * block_stride for block in range(num_blocks)
    ]
    local_descs = _region_blocks(worker)
    assert local_descs[:, 0].tolist() == expected_addrs * 2
    assert worker.region_num_blocks == [num_blocks] * 2

    metadata = msgspec.msgpack.decode(
        worker.xfer_handshake_metadata.agent_metadata_bytes,
        type=NixlAgentMetadata,
    )
    assert metadata.region_group_ids == [0, 1]
    assert metadata.region_num_blocks == [num_blocks] * 2
    assert metadata.region_members == [["layer.0"], ["layer.1"]]


def _region_blocks(worker) -> np.ndarray:
    """One `(addr, len, dev)` row per block of each region, as moved whole."""
    regions = list(
        zip(
            worker.kv_caches_base_addr[worker.engine_id][worker.tp_rank],
            worker.block_len_per_layer,
            worker.block_stride_per_layer,
            worker.region_num_blocks,
        )
    )
    ranges = [(r, 0, length, 1) for r, length in enumerate(worker.block_len_per_layer)]
    descs, _, _ = bw.NixlBaseConnectorWorker._byte_range_descs(ranges, regions, 0)
    return expand_strided_descs(descs)


def _descriptor_geometry(registered) -> dict:
    """The geometry handed to NIXL, addressed relative to the allocation."""
    worker = registered.worker
    base = registered.allocation.data_ptr()
    descs = _region_blocks(worker)
    return {
        "block_len_per_layer": list(worker.block_len_per_layer),
        "block_stride_per_layer": list(worker.block_stride_per_layer),
        "desc_offsets": [addr - base for addr in descs[:, 0].tolist()],
        "desc_lens": descs[:, 1].tolist(),
    }


@pytest.mark.cpu_test
def test_registration_ignores_a_sub_block_padding_tail():
    """A tail shorter than one block must not move a single descriptor.

    An allocation rounded up to a page boundary keeps a few spare bytes past the
    last block, which cannot hold another block.
    """
    unpadded = _register_overlaid_mla_worker()
    # More spare bytes than blocks, so dividing the padded length by the block
    # count overshoots the stride and would shift every descriptor.
    padded = _register_overlaid_mla_worker(tail_bytes=2 * unpadded.num_blocks)

    assert _descriptor_geometry(padded) == _descriptor_geometry(unpadded)


@dataclass
class _MlaHybridWorkerFixture:
    worker: NixlPullConnectorWorker | NixlPushConnectorWorker
    tensors: list[torch.Tensor]
    tensors_2d: list[torch.Tensor]
    unified_page: int


def _make_mla_hybrid_worker(
    local_block_size,
    kernel_block_size,
    num_logical_blocks,
    worker_cls=None,
    kda_only_tensor=False,
):
    """Build a real worker (pull by default) with a hybrid MLA + 2xKDA HMA
    layout.

    `kda_only_tensor` adds a third layer to the first KDA group in a tensor
    no other group uses, as when a model has more SSM than MLA layers."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
        base_worker as bw,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.kv_cache_interface import (
        KVCacheConfig,
        KVCacheTensor,
        MLAAttentionSpec,
    )

    mla_spec = MLAAttentionSpec(
        block_size=local_block_size,
        num_kv_heads=1,
        head_size=6,
        dtype=torch.float16,
    )
    unified_page = mla_spec.page_size_bytes
    kda_spec = gdn_spec(
        block_size=local_block_size,
        # Q|K|V = 8|8|8 conv rows and 8 heads (48 + 64 bytes), so the state
        # shards evenly up to TP8.
        shapes=((24, 1), (8, 1, 2)),
        dtypes=(torch.float16, torch.float32),
        page_size_padded=unified_page,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    # The three groups overlay each other, so layer i of every group aliases the same
    # region: mla.i, kda_a.i and kda_b.i all live at i * layer_stride.
    layer_stride = num_logical_blocks * unified_page
    num_tensors = 3 if kda_only_tensor else 2
    layer_names = {
        prefix: [f"{prefix}.{i}" for i in range(num_layers)]
        for prefix, num_layers in (("mla", 2), ("kda_a", num_tensors), ("kda_b", 2))
    }
    kv_cache_config = KVCacheConfig(
        num_blocks=num_logical_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=num_tensors * layer_stride,
                layers=names,
                layer_stride=layer_stride,
                block_stride=unified_page,
            )
            for names in layer_names.values()
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(layer_names["mla"], mla_spec),
            KVCacheGroupSpec(layer_names["kda_a"], kda_spec),
            KVCacheGroupSpec(layer_names["kda_b"], kda_spec),
        ],
    )

    vllm_config = create_vllm_config(block_size=local_block_size)
    vllm_config.cache_config.enable_prefix_caching = False
    # kv_buffer_device defaults to the *real* platform's device type, which on
    # a CPU-only test host would make this a host-buffer worker: host xfer
    # buffers are per-layer, so the HMA shared-tensor regions this test builds
    # would not be deduplicated. Pin it to the faked device type.
    assert vllm_config.kv_transfer_config is not None
    vllm_config.kv_transfer_config.kv_buffer_device = "cuda"

    fake_backend = MagicMock()
    fake_backend.get_supported_kernel_block_sizes.return_value = [kernel_block_size]
    fake_backend.get_name.return_value = "FLASHMLA"
    fake_backend.full_cls_name.return_value = "fake.FLASHMLA"
    fake_platform = MagicMock()
    fake_platform.device_type = "cuda"
    fake_platform.get_nixl_memory_type.return_value = "VRAM"

    from vllm.config import set_current_vllm_config

    with (
        patch.object(bw, "NixlWrapper", _RecordingNixl),
        patch.object(bw, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(bw, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(bw, "get_current_attn_backends", return_value=[fake_backend]),
        patch.object(bw, "current_platform", fake_platform),
        patch(
            "vllm.model_executor.layers.mamba.mamba_utils.get_conv_state_layout",
            return_value="DS",
        ),
        set_current_vllm_config(vllm_config),
    ):
        worker = (worker_cls or NixlConnectorWorker)(
            vllm_config, "local-engine", as_single_stage(kv_cache_config)
        )
        worker.use_mla = True

        # Attention caches are kernel-block granular on dim 0, as the
        # receive post-process assumes.
        ppl = local_block_size // kernel_block_size
        caches = allocate_kv_cache(
            kv_cache_config,
            torch.device("cpu"),
            KVCacheLayout.LBNHC,
            [kernel_block_size, local_block_size, local_block_size],
        )
        worker.register_kv_caches(caches)
    # Layer i of every group: [B * ppl, page / ppl] kernel blocks.
    allocation = caches.memory.base_tensors[0].view(torch.uint8)
    tensors = [
        allocation[i * layer_stride : (i + 1) * layer_stride].view(
            num_logical_blocks * ppl, unified_page // ppl
        )
        for i in range(num_tensors)
    ]
    # `_make_remote_meta` derives an identical peer's page geometry from the
    # tensors this fixture allocated. They are test-only data, not worker state.
    worker._test_unified_page = unified_page  # type: ignore[union-attr]
    worker._test_tensors = tensors  # type: ignore[union-attr]
    # Keep tensors alive alongside the worker; flat views for byte checks.
    return _MlaHybridWorkerFixture(
        worker, [t.view(-1) for t in tensors], tensors, unified_page
    )


def _own_region_pairs(worker) -> list[bw.RegionPair]:
    """How a worker pairs its regions with an identical peer's."""
    metadata = msgspec.msgpack.decode(
        worker.xfer_handshake_metadata.agent_metadata_bytes, type=NixlAgentMetadata
    )
    pairs, _ = worker._pair_regions(metadata)
    return pairs


@pytest.mark.cpu_test
@pytest.mark.parametrize("kda_only_tensor", [False, True])
def test_mla_hybrid_groups_read_only_their_own_regions(kda_only_tensor):
    """A KDA-only tensor is a region without MLA pages: MLA reads of it would
    only re-read bytes aliased by other groups (e.g. GLM-5.3-Flash). Likewise a
    KDA group skips SSM regions holding none of its layers."""
    fixture = _make_mla_hybrid_worker(
        local_block_size=16,
        kernel_block_size=16,
        num_logical_blocks=4,
        kda_only_tensor=kda_only_tensor,
    )
    worker = fixture.worker
    assert worker.num_regions == (7 if kda_only_tensor else 6)
    assert all(len(names) == 1 for names in worker.region_members)

    # Each group's pairs read only the regions holding its layers.
    group_by_layer = worker.kv_cache_config.transfer_group_index_by_layer
    pairs = _own_region_pairs(worker)
    assert sorted(zip(pair_groups(pairs), pair_locals(pairs))) == sorted(
        {
            (group_by_layer[name], region)
            for region, names in enumerate(worker.region_members)
            for name in names
        }
    )
    regions_of_mla = {
        r for g, r in zip(pair_groups(pairs), pair_locals(pairs)) if g == 0
    }
    assert len(regions_of_mla) == 2


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("indexer_backend", "tokens_per_state"),
    [
        # GLM-5.3-Flash: a compressed kpool indexer.
        (Glm5NextIndexerBackend, 4),
        # Kimi-K3.1: a token indexer, written at kernel slots.
        (KimiK3IndexerBackend, 1),
    ],
)
def test_nixl_keeps_packed_sparse_mla_manager_block(indexer_backend, tokens_per_state):
    """Like the worker, NIXL keeps packed sparse MLA + indexer manager blocks."""
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
    from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseBackend

    specs = {
        "mla": MLAAttentionSpec(
            1152, num_kv_heads=1, head_size=512, dtype=torch.bfloat16
        ),
        "indexer": MLAAttentionSpec(
            1152,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.uint8,
            tokens_per_state=tokens_per_state,
        ),
    }
    backends = {"mla": FlashMLASparseBackend, "indexer": indexer_backend}
    layers = {
        name: MagicMock(spec=AttentionLayerBase, **{"get_attn_backend.return_value": b})
        for name, b in backends.items()
    }
    worker = object.__new__(bw.NixlBaseConnectorWorker)
    worker.block_size, worker.num_blocks, worker.attn_backends = 1152, 2, []
    worker._physical_blocks_per_logical_kv_block = 1
    worker.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC
        ),
        compilation_config=SimpleNamespace(static_forward_context=layers),
    )
    worker.kv_cache_config = KVCacheConfig(
        2, [], [make_kv_cache_group_from_specs(specs)]
    )

    worker._sync_block_size_with_kernel()

    assert worker.block_size == 1152
    assert worker._physical_blocks_per_logical_kv_block == 1


@pytest.mark.parametrize(
    "layout,kernel_block_size,raises",
    [
        (KVCacheLayout.LBHNC, 384, False),
        (KVCacheLayout.LBHNC, 64, True),
        (KVCacheLayout.BLHNC, 64, False),
    ],
)
def test_nixl_compressed_kernel_split(layout, kernel_block_size, raises):
    """NIXL keeps compressed pages whole or rejects a layer-outer split."""
    from vllm.config import set_current_vllm_config
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )

    spec = MLAAttentionSpec(
        384, num_kv_heads=1, head_size=128, dtype=torch.uint8, tokens_per_state=8
    )
    kv_cache_config = KVCacheConfig(2, [], [make_kv_cache_group(["summary"], spec)])
    vllm_config = create_vllm_config(block_size=384)
    vllm_config.cache_config.kv_cache_layout = layout.name
    assert vllm_config.kv_transfer_config is not None
    vllm_config.kv_transfer_config.kv_buffer_device = "cpu"
    backend = MagicMock()
    backend.get_name.return_value = "TEST"
    ctx = pytest.raises(NotImplementedError) if raises else contextlib.nullcontext()
    with (
        patch.object(bw, "NixlWrapper", _RecordingNixl),
        patch.object(bw, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(bw, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(bw, "get_current_attn_backends", return_value=[backend]),
        patch.object(bw, "select_common_block_size", return_value=kernel_block_size),
        set_current_vllm_config(vllm_config),
        ctx,
    ):
        worker = NixlConnectorWorker(
            vllm_config, "local-engine", as_single_stage(kv_cache_config)
        )
        worker.shutdown()


# Padded page bytes per token: 4 heads x 64 x K/V x bf16 = 1024, plus a pad.
_PADDED_ROW_PAGE_FACTOR = 1152


def _register_kernel_rows_worker(layer, layout, transfer_block_size):
    """Register HMA views whose kernel rows are `transfer_block_size` tokens,
    the way the allocator builds them when a backend picks a smaller kernel
    block than the manager's (e.g. for a drafter in another group)."""
    spec = layer.spec if isinstance(layer, KVCacheLayerConfig) else layer
    num_blocks, layer_names = 3, ["layer.0", "layer.1"]
    layer_stride = num_blocks * spec.page_size_bytes
    tensor = KVCacheTensor(
        size=len(layer_names) * layer_stride,
        layers=layer_names,
        layer_stride=layer_stride,
        block_stride=spec.page_size_bytes,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks, [tensor], [make_kv_cache_group(layer_names, layer)]
    )
    kv_caches = allocate_kv_cache(
        kv_cache_config, torch.device("cpu"), layout, [transfer_block_size]
    )
    vllm_config = create_vllm_config(block_size=spec.block_size)
    vllm_config.cache_config.kv_cache_layout = layout.name
    assert vllm_config.kv_transfer_config is not None
    vllm_config.kv_transfer_config.kv_buffer_device = "cpu"
    backend = MagicMock()
    backend.get_name.return_value = "TEST"
    with (
        patch.object(bw, "NixlWrapper", _RecordingNixl),
        patch.object(bw, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(bw, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(bw, "get_current_attn_backends", return_value=[backend]),
        patch.object(bw, "select_common_block_size", return_value=transfer_block_size),
        patch("threading.Thread"),
        set_current_vllm_config(vllm_config),
    ):
        worker = NixlPullConnectorWorker(
            vllm_config, "local-engine", as_single_stage(kv_cache_config)
        )
        worker.use_mla = isinstance(spec, MLAAttentionSpec)
        # Stage through host buffers as an accelerator does; a CPU platform
        # would not.
        worker.use_host_buffer = True
        worker.register_kv_caches(kv_caches)
    return worker, [kv_caches[name] for name in layer_names]


@pytest.mark.cpu_test
@pytest.mark.parametrize("kernel_block_size", [128, 256])
@pytest.mark.parametrize(
    "make_layer, layout",
    [
        (
            lambda bs: MLAAttentionSpec(
                block_size=bs, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
            ),
            KVCacheLayout.LBHNC,
        ),
        (
            lambda bs: SlidingWindowManager.layer_config(
                MLAAttentionSpec(
                    block_size=bs, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
                ),
                sliding_window=128,
            ),
            KVCacheLayout.LBHNC,
        ),
        (
            lambda bs: AttentionSpec(
                block_size=bs, num_kv_heads=4, head_size=64, dtype=torch.bfloat16
            ),
            KVCacheLayout.LBNHC,
        ),
        (
            # A drafter padded to a target's page size (e.g. Kimi K3 + DSpark).
            lambda bs: AttentionSpec(
                block_size=bs,
                num_kv_heads=4,
                head_size=64,
                dtype=torch.bfloat16,
                page_size_padded=_PADDED_ROW_PAGE_FACTOR * bs,
            ),
            KVCacheLayout.LBNHC,
        ),
    ],
    ids=["mla", "sliding-window-mla", "attention-lbnhc", "padded-attention-lbnhc"],
)
def test_token_major_kernel_rows_split_into_transfer_blocks(
    make_layer, layout, kernel_block_size
):
    """NIXL pages tile a token-major kernel row larger than NIXL's block."""
    transfer_block_size = 64
    worker, caches = _register_kernel_rows_worker(
        make_layer(kernel_block_size), layout, transfer_block_size
    )

    split = kernel_block_size // transfer_block_size
    # Host staging keeps blocks compact: a page holds the KV, not the spec's
    # padding, and every transfer block is one such page.
    layer = make_layer(kernel_block_size)
    spec = layer.spec if isinstance(layer, KVCacheLayerConfig) else layer
    page = spec.real_page_size_bytes // split
    assert worker.block_size == transfer_block_size
    assert worker.num_blocks == caches[0].shape[0] == 3 * split
    assert set(worker.block_len_per_layer) == {page}
    assert set(worker.block_stride_per_layer) == {page}


@pytest.mark.cpu_test
@pytest.mark.parametrize("peer", [{"remote_tp_size": 2}, {"remote_dcp_size": 2}])
def test_padded_kernel_rows_transfer_only_their_kv(peer):
    """A padded row's page is larger than the KV it holds. A peer holding other
    heads (TP) or tokens (DCP) pairs only the KV byte ranges its views cover,
    so the extra page bytes never leave the host block, and the peer is paired
    instead of refusing the handshake."""
    spec = AttentionSpec(
        block_size=128,
        num_kv_heads=4,
        head_size=64,
        dtype=torch.bfloat16,
        page_size_padded=_PADDED_ROW_PAGE_FACTOR * 128,
    )
    worker, caches = _register_kernel_rows_worker(spec, KVCacheLayout.LBNHC, 64)
    views, _ = worker._layer_views["layer.0"]
    used = next(iter(views.values()))[0].numel()
    # Host staging keeps blocks compact, so the block length is the KV extent.
    assert used == worker.block_len_per_layer[0] == worker.block_stride_per_layer[0]
    meta = msgspec.msgpack.decode(
        worker.xfer_handshake_metadata.agent_metadata_bytes, type=NixlAgentMetadata
    )
    meta = dataclasses.replace(meta, engine_id="remote-engine")
    worker.add_remote_agent(meta, remote_tp_rank=0, **peer)
    stage = remote_stage(worker, "remote-engine")
    for pair_ranges in stage.byte_ranges:
        for ranges in pair_ranges.values():
            assert all(offset + size <= used for offset, _, size in ranges)


def _pp_stage_kv_cache_config(
    num_blocks: int, tensors: list[KVCacheTensor], groups: list[KVCacheGroup]
) -> KVCacheConfig:
    """A PP stage worker's config of a model whose groups are `groups`; the
    stage holds the layers `tensors` place."""
    layers = {name for tensor in tensors for name in tensor.layers}
    stage_groups = [group.for_layers(layers) for group in groups]
    return as_pipeline_stage(
        KVCacheConfig(num_blocks, tensors, stage_groups), groups, [layers]
    )


# Kimi K3 with a FLASH_ATTN DSpark draft, scaled down: the MLA target takes
# 4-token kernel blocks, the draft keeps one 16-token row per block (2 heads x
# 5 B, token-major), padded from 160 B to the shared 192 B page.
_ROW_BLOCK, _ROW_KERNEL_BLOCK, _ROW_PAGE = 16, 4, 192
_ROW_DRAFT_HEADS, _ROW_DRAFT_WIDTH = 2, 5
# The draft keeps 2 heads x 16 tokens x 5 B = 160 B per row; the remaining
# 32 B of its 192 B page is padding shared with the target's page size.
_ROW_DRAFT_USED = _ROW_DRAFT_HEADS * _ROW_BLOCK * _ROW_DRAFT_WIDTH


def _row_used(name):
    """Bytes of a row that hold KV; the draft's page is padded to the target's."""
    return _ROW_PAGE if name == "target" else _ROW_DRAFT_USED


def _whole_row_draft_worker(
    engine_id, num_blocks=6, *, layers=("target", "draft"), pp_stage=None
):
    """Worker holding `layers`; `pp_stage=(pp_rank, pp_size)` makes it that
    prefill PP stage, which keeps both groups but only its own layers."""
    from vllm.config import set_current_vllm_config
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )

    target = MLAAttentionSpec(
        block_size=_ROW_BLOCK,
        num_kv_heads=1,
        head_size=_ROW_PAGE // _ROW_BLOCK,
        dtype=torch.uint8,
    )
    draft = AttentionSpec(
        block_size=_ROW_BLOCK,
        num_kv_heads=_ROW_DRAFT_HEADS,
        head_size=3,
        head_size_v=2,
        dtype=torch.uint8,
        page_size_padded=_ROW_PAGE,
    )
    # Each layer has a region of its own, so rows of the two groups never alias.
    layer_stride = num_blocks * _ROW_PAGE
    kv_cache_config = _pp_stage_kv_cache_config(
        num_blocks,
        [
            KVCacheTensor(
                size=len(layers) * layer_stride,
                layers=[name],
                layer_stride=layer_stride,
                block_stride=_ROW_PAGE,
                offset=index * layer_stride,
            )
            for index, name in enumerate(layers)
        ],
        [
            KVCacheGroup({name: spec}, FullAttentionManager.config(), _ROW_BLOCK)
            for name, spec in (("target", target), ("draft", draft))
        ],
    )
    vllm_config = create_vllm_config(
        block_size=_ROW_BLOCK, kv_role="kv_producer" if pp_stage else "kv_both"
    )
    vllm_config.cache_config.enable_prefix_caching = False
    assert vllm_config.kv_transfer_config is not None
    vllm_config.kv_transfer_config.kv_buffer_device = "cuda"
    if pp_stage:
        vllm_config.parallel_config.pipeline_parallel_size = pp_stage[1]
    backend = MagicMock()
    backend.get_name.return_value = "FLASHMLA"
    backend.full_cls_name.return_value = "fake.FLASHMLA"
    platform = MagicMock()
    platform.device_type = "cuda"
    platform.get_nixl_memory_type.return_value = "VRAM"
    with (
        patch.object(bw, "NixlWrapper", _RecordingNixl),
        patch.object(bw, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(bw, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(bw, "get_current_attn_backends", return_value=[backend]),
        patch.object(bw, "select_common_block_size", return_value=_ROW_KERNEL_BLOCK),
        patch.object(bw, "current_platform", platform),
        patch("threading.Thread"),
        set_current_vllm_config(vllm_config),
    ):
        worker = NixlConnectorWorker(vllm_config, engine_id, kv_cache_config)
        worker.use_mla = True
        caches = allocate_kv_cache(
            kv_cache_config,
            torch.device("cpu"),
            KVCacheLayout.LBNHC,
            [_ROW_KERNEL_BLOCK, _ROW_BLOCK],
        )
        worker.register_kv_caches(caches)
    allocation = caches.memory.base_tensors[0].view(torch.uint8)
    raw = {
        name: allocation[index * layer_stride : (index + 1) * layer_stride]
        for index, name in enumerate(layers)
    }
    return worker, raw


@pytest.mark.cpu_test
def test_whole_row_draft_next_to_split_target_pulls_every_row_byte():
    """The draft's rows are registered as byte ranges covering only their KV,
    so a pull lands every KV byte of both groups and moves no padding."""
    p, p_raw = _whole_row_draft_worker("P")
    d, d_raw = _whole_row_draft_worker("D")
    names = ["target", "draft"]
    p_ids, d_ids = [[1, 2], [3, 4]], [[5, 4], [1, 0]]
    for name, ids in zip(names, p_ids):
        for pos, block in enumerate(ids):
            row = p_raw[name][block * _ROW_PAGE : (block + 1) * _ROW_PAGE]
            used = _row_used(name)
            row[:used].copy_(_tag(row[:used], name, pos))

    meta = msgspec.msgpack.Decoder(NixlAgentMetadata).decode(
        p.xfer_handshake_metadata.agent_metadata_bytes
    )
    _register_remote_agents(d, meta, 1)
    metadata = NixlConnectorMetadata()
    metadata.add_new_req_to_recv(
        request_id="req",
        local_block_ids=tuple(d_ids),
        kv_transfer_params={
            "remote_block_ids": p_ids,
            "remote_engine_id": "P",
            "remote_request_id": "prefill-req",
            "remote_host": "remote-host",
            "remote_port": 1234,
            "tp_size": 1,
        },
    )
    req = metadata.reqs_to_recv["req"]
    req.local_physical_block_ids = d._logical_to_kernel_block_ids(
        req.local_block_ids, d._physical_blocks_per_group
    )
    d._recving_metadata["req"] = req
    d._read_blocks_for_req("req", req)
    _run_recorded_copies(d.nixl_wrapper)

    for name, ids in zip(names, d_ids):
        for pos, block in enumerate(ids):
            row = d_raw[name][block * _ROW_PAGE : (block + 1) * _ROW_PAGE]
            used = _row_used(name)
            assert torch.equal(row[:used], _tag(row[:used], name, pos)), (name, pos)
            assert not row[used:].any(), f"{name} block {pos}: padding moved"
            row.zero_()
    assert not any(t.any() for t in d_raw.values()), "bytes outside the rows changed"


@pytest.mark.cpu_test
def test_whole_row_draft_pulls_every_row_byte_from_prefill_pp_stages():
    """PP splits layers and leaves each row's layout alone, so a PP=1 decoder
    reads the target from stage 0 and the draft's KV from stage 1, and no
    stage moves the draft's padding."""
    d, d_raw = _whole_row_draft_worker("decode")
    stages, p_raw = zip(
        *(
            _whole_row_draft_worker("prefill", layers=(name,), pp_stage=(rank, 2))
            for rank, name in enumerate(("target", "draft"))
        )
    )
    names = ["target", "draft"]
    p_ids, d_ids = [[1, 2], [3, 4]], [[5, 4], [1, 0]]
    for raw, name, ids in zip(p_raw, names, p_ids):
        for pos, block in enumerate(ids):
            row = raw[name][block * _ROW_PAGE : (block + 1) * _ROW_PAGE]
            used = _row_used(name)
            row[:used].copy_(_tag(row[:used], name, pos))

    _pull_page_pairs(d, stages, tuple(d_ids), p_ids)
    _run_recorded_copies(d.nixl_wrapper)

    for name, ids in zip(names, d_ids):
        for pos, block in enumerate(ids):
            row = d_raw[name][block * _ROW_PAGE : (block + 1) * _ROW_PAGE]
            used = _row_used(name)
            assert torch.equal(row[:used], _tag(row[:used], name, pos)), (name, pos)
            assert not row[used:].any(), f"{name} block {pos}: padding moved"
            row.zero_()
    assert not any(t.any() for t in d_raw.values()), "bytes outside the rows changed"


@pytest.mark.cpu_test
def test_head_major_kernel_rows_larger_than_transfer_block_tile_densely():
    """A head-major row split into NIXL's smaller blocks is still one
    contiguous page per transfer block: a page holds whole tokens of every
    head, so no head is cut."""
    spec = AttentionSpec(
        block_size=128, num_kv_heads=4, head_size=64, dtype=torch.bfloat16
    )
    worker, caches = _register_kernel_rows_worker(spec, KVCacheLayout.LBHNC, 64)
    page = caches[0].stride(0) * caches[0].element_size()
    assert set(worker.block_len_per_layer) == {page}
    assert set(worker.block_stride_per_layer) == {page}
    assert all(contiguous for _, contiguous in worker._layer_views.values())


def _make_remote_meta(
    worker,
    remote_block_size,
    remote_kernel_block_size,
    remote_num_logical,
    region_group_ids=None,
    layer_group_ids=None,
):
    """The metadata of a remote MLA-hybrid worker at another block size: its
    MLA regions split into kernel blocks, its KDA regions whole blocks."""
    remote_ppl = remote_block_size // remote_kernel_block_size
    local_kernel = worker.block_size
    remote_page = (
        worker._test_unified_page  # type: ignore[union-attr]
        * remote_block_size
        // (local_kernel * worker._physical_blocks_per_logical_kv_block)
    )
    group_by_layer = worker.kv_cache_config.transfer_group_index_by_layer
    tensor_ranges = [
        (t.data_ptr(), t.data_ptr() + t.numel())
        for t in worker._test_tensors  # type: ignore[union-attr]
    ]
    base_addrs, block_lens, num_blocks = [], [], []
    for region, names in enumerate(worker.region_members):
        base = worker.kv_caches_base_addr[worker.engine_id][0][region]
        tensor = next(i for i, (lo, hi) in enumerate(tensor_ranges) if lo <= base < hi)
        base_addrs.append(0x10_000_000 * (tensor + 1))
        if not bw._is_ssm_spec(worker._group_spec_types[group_by_layer[names[0]]]):
            # Per-token block bytes are TP-independent for MLA hybrids.
            block_lens.append(
                worker.block_len_per_layer[region]
                * remote_kernel_block_size
                // local_kernel
            )
            num_blocks.append(remote_num_logical * remote_ppl)
        else:
            # A page holds at least its state.
            state = worker._layer_specs[names[0]].real_page_size_bytes
            block_lens.append(max(remote_page, state))
            num_blocks.append(remote_num_logical)
    if layer_group_ids is None:
        layer_group_ids = {
            name: group_by_layer[name]
            for names in worker.region_members
            for name in names
        }
    return NixlAgentMetadata(
        engine_id="remote-engine",
        agent_metadata=b"remote-agent-meta",
        device_id=0,
        kv_caches_base_addr=base_addrs,
        num_blocks=remote_num_logical * remote_ppl,
        block_lens=block_lens,
        # Non-interleaved remote: consecutive blocks abut, so stride == page length.
        block_strides=list(block_lens),
        kv_cache_layout=worker.kv_cache_layout,
        block_size=remote_kernel_block_size,
        attn_backend_name=worker.backend_name,
        physical_blocks_per_group=[remote_ppl, 1, 1],
        region_num_blocks=num_blocks,
        region_members=worker.region_members,
        region_group_ids=region_group_ids,
        layer_group_ids=layer_group_ids,
    )


def _register_remote_agents(worker, metadata, tp_size):
    """Mirror the async handshake callback that publishes prepared agents."""
    worker._remote_agents[metadata.engine_id] = {
        (0, rank): worker.add_remote_agent(
            metadata, remote_tp_rank=rank, remote_tp_size=tp_size
        )
        for rank in range(tp_size)
    }


def _owned_byte_ranges(fixture: _MlaHybridWorkerFixture, group_logical_ids):
    """Byte ranges owned by a request: for each HMA region tensor, every
    logical block id of every group maps to one unified page."""
    unified_page = fixture.unified_page
    bases = [t.data_ptr() for t in fixture.tensors]
    owned = []
    for base in bases:
        for ids in group_logical_ids:
            for b in ids:
                owned.append((base + b * unified_page, base + (b + 1) * unified_page))
    return owned


def _assert_local_writes_within(worker, owned_ranges):
    nixl = worker.nixl_wrapper
    assert nixl.xfers, "no transfers were posted"
    violations = []
    total_descs = 0
    for _op, local_handle, local_ids, _, remote_ids in nixl.xfers:
        assert len(local_ids) == len(remote_ids)
        desc_arr = nixl.dlists[local_handle]
        for i in local_ids:
            addr, length, _dev = desc_arr[int(i)]
            addr, length = int(addr), int(length)
            total_descs += 1
            if not any(lo <= addr and addr + length <= hi for lo, hi in owned_ranges):
                violations.append((int(i), hex(addr), length))
    assert not violations, (
        f"{len(violations)}/{total_descs} local descriptors write outside "
        f"the request's own blocks: {violations[:10]}"
    )
    return total_descs


@pytest.mark.cpu_test
def test_hetero_ppl_multi_read_writes_stay_within_request_blocks():
    """MLA-hybrid hetero geometry: local (D, TP1) logical blocks of 12 tokens
    (kernel 4, ppl=3) vs remote (P, TP2) logical blocks of 8 tokens (ppl=2),
    equal kernel pages, tp_ratio=-2 multi-read with replicated MLA and
    TP-sharded KDA state. Every local descriptor of the request's reads must
    stay within its own blocks."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlConnectorMetadata,
    )

    fixture = _make_mla_hybrid_worker(
        local_block_size=12, kernel_block_size=4, num_logical_blocks=8
    )
    worker = fixture.worker
    assert worker._physical_blocks_per_logical_kv_block == 3

    meta_r = _make_remote_meta(
        worker,
        remote_block_size=8,
        remote_kernel_block_size=4,
        remote_num_logical=12,
    )
    _register_remote_agents(worker, meta_r, 2)

    # Request B: 17 matched tokens. Local: 2 logical blocks (24 tok
    # capacity); remote: 16 prefilled tokens -> 2 remote logical blocks.
    # Sparse, non-contiguous ids so neighbor blocks exist on all sides.
    local_ids = ([2, 5], [1], [7])
    remote_ids = [[1, 4], [5], [2]]

    metadata = NixlConnectorMetadata()
    metadata.add_new_req_to_recv(
        request_id="req-b",
        local_block_ids=local_ids,
        kv_transfer_params={
            "remote_block_ids": remote_ids,
            "remote_engine_id": "remote-engine",
            "remote_request_id": "prefill-req-b",
            "remote_host": "remote-host",
            "remote_port": 1234,
            "tp_size": 2,
            "remote_num_tokens": 16,
        },
    )
    meta = metadata.reqs_to_recv["req-b"]
    meta.local_physical_block_ids = worker._logical_to_kernel_block_ids(
        meta.local_block_ids, worker._physical_blocks_per_group
    )
    worker._recving_metadata["req-b"] = meta

    assert isinstance(worker, NixlPullConnectorWorker)
    worker._read_blocks_for_req("req-b", meta)

    owned = _owned_byte_ranges(fixture, local_ids)
    total = _assert_local_writes_within(worker, owned)
    # Multi-read: rank 0 carries the replicated MLA + its SSM shard,
    # rank 1 carries only its SSM shard.
    assert len(worker.nixl_wrapper.xfers) == 2
    assert total > 0


@pytest.mark.cpu_test
def test_hetero_ppl_pull_without_remote_num_tokens_fails():
    """Without remote_num_tokens D cannot pair blocks across block sizes by
    token, so the pull fails instead of reading mismatched blocks."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlConnectorMetadata,
    )

    worker = _make_mla_hybrid_worker(
        local_block_size=12, kernel_block_size=4, num_logical_blocks=8
    ).worker
    meta_r = _make_remote_meta(
        worker,
        remote_block_size=8,
        remote_kernel_block_size=4,
        remote_num_logical=12,
    )
    _register_remote_agents(worker, meta_r, 2)

    metadata = NixlConnectorMetadata()
    metadata.add_new_req_to_recv(
        request_id="req-b",
        local_block_ids=([2, 5], [1], [7]),
        kv_transfer_params={
            "remote_block_ids": [[1, 4], [5], [2]],
            "remote_engine_id": "remote-engine",
            "remote_request_id": "prefill-req-b",
            "remote_host": "remote-host",
            "remote_port": 1234,
            "tp_size": 2,
        },
    )
    meta = metadata.reqs_to_recv["req-b"]
    worker._recving_metadata["req-b"] = meta

    assert isinstance(worker, NixlPullConnectorWorker)
    worker._read_blocks_for_req("req-b", meta)

    assert not worker.nixl_wrapper.xfers
    assert worker.get_transfer_results().failed_recving == {"req-b"}


@pytest.mark.cpu_test
def test_mla_hybrid_peer_with_other_cache_groups_is_refused():
    """A hybrid layer in another cache group on P would be read at the wrong
    group's blocks, and region-mapped reads cannot serve SSM state, so the
    handshake refuses the peer before any transfer."""
    fixture = _make_mla_hybrid_worker(
        local_block_size=16,
        kernel_block_size=16,
        num_logical_blocks=4,
        kda_only_tensor=True,
    )
    worker = fixture.worker
    layer_groups = dict(worker.kv_cache_config.transfer_group_index_by_layer)
    remote_groups = list(worker.region_group_ids)
    # The KDA-only region holds kda_a.2 alone, in group 1; P puts it in 2.
    remote_groups[remote_groups.index(1)] = 2
    layer_groups["kda_a.2"] = 2
    meta_r = _make_remote_meta(
        worker,
        remote_block_size=16,
        remote_kernel_block_size=16,
        remote_num_logical=4,
        region_group_ids=remote_groups,
        layer_group_ids=layer_groups,
    )

    with pytest.raises(NotImplementedError, match="cache groups"):
        _register_remote_agents(worker, meta_r, 1)


def _resolve(
    desc_arr,
    idx,
    bases,
    region_size,
    unified_page,
    desc_page,
    logical_ids_attn,
    block_tokens,
):
    """Resolve a desc id to (region, kind, token_start) where kind is 'attn'
    (desc-page sized, sub-block-aligned, in the request's attention blocks)
    or 'mamba'. token_start is the request-relative token offset, so local
    and remote are comparable even when their kernel blocks differ in size."""
    addr, length, _ = (int(x) for x in desc_arr[int(idx)])
    for region, base in enumerate(bases):
        off = addr - base
        if 0 <= off < region_size:
            b = off // unified_page
            rem = off % unified_page
            if length == desc_page and rem % desc_page == 0 and b in logical_ids_attn:
                pos = logical_ids_attn.index(b)
                tokens_per_desc = block_tokens * desc_page // unified_page
                sub = rem // desc_page
                return (region, "attn", pos * block_tokens + sub * tokens_per_desc)
            return (region, "mamba", None)
    raise AssertionError(f"desc {idx} addr {addr:#x} not in any region")


def _run_hetero_case(
    local_block, kernel, remote_block, num_tokens, tp_size=2, remote_kernel=None
):
    """Full pull-path run for one geometry; returns pairing records.

    `remote_kernel` defaults to the local kernel block size; a smaller
    value additionally exercises block_size_ratio > 1.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlConnectorMetadata,
    )

    remote_kernel = remote_kernel or kernel
    # Transfer unit: the remote kernel block when it divides the local one.
    unit = math.gcd(kernel, remote_kernel)
    remote_ppl = remote_block // remote_kernel
    matched = num_tokens - 1  # mamba N-1 rule
    # D allocates for the pulled tokens (matched), not the prompt length.
    n_local = -(-matched // local_block)
    n_remote = -(-matched // remote_block)

    fixture = _make_mla_hybrid_worker(
        local_block_size=local_block,
        kernel_block_size=kernel,
        num_logical_blocks=max(2 * n_local + 4, 8),
    )
    worker = fixture.worker
    # Local KDA state pages are (48, 64) bytes; the remote holds 1/tp_size
    # shards of each.
    meta_r = _make_remote_meta(
        worker,
        remote_block_size=remote_block,
        remote_kernel_block_size=remote_kernel,
        remote_num_logical=max(2 * n_remote + 4, 8),
    )
    _register_remote_agents(worker, meta_r, tp_size)

    # Sparse ids so neighbors exist between the request's blocks.
    local_attn = [2 * i + 1 for i in range(n_local)]
    remote_attn = [2 * i + 2 for i in range(n_remote)]
    local_ids = (local_attn, [0], [2 * n_local + 2])
    remote_ids = [remote_attn, [1], [0]]

    metadata = NixlConnectorMetadata()
    metadata.add_new_req_to_recv(
        request_id="req-b",
        local_block_ids=local_ids,
        kv_transfer_params={
            "remote_block_ids": remote_ids,
            "remote_engine_id": "remote-engine",
            "remote_request_id": "prefill-req-b",
            "remote_host": "remote-host",
            "remote_port": 1234,
            "tp_size": tp_size,
            "remote_num_tokens": matched,
        },
    )
    meta = metadata.reqs_to_recv["req-b"]
    meta.local_physical_block_ids = worker._logical_to_kernel_block_ids(
        meta.local_block_ids, worker._physical_blocks_per_group
    )
    worker._recving_metadata["req-b"] = meta

    # Sentinel-fill the local KV so untouched bytes are detectable.
    for t in fixture.tensors:
        t.fill_(0xAA)

    assert isinstance(worker, NixlPullConnectorWorker)
    worker._read_blocks_for_req("req-b", meta)

    # Invariant 1: all local writes within the request's own blocks.
    owned = _owned_byte_ranges(fixture, local_ids)
    _assert_local_writes_within(worker, owned)

    # Invariant 2: local<->remote attention pairs are token-aligned.
    nixl = worker.nixl_wrapper
    local_bases = [t.data_ptr() for t in fixture.tensors]
    remote_bases = [0x10_000_000, 0x20_000_000]
    local_unified = fixture.unified_page
    remote_unified = (local_unified // local_block) * remote_block
    # The local page is split into sub-descs of one transfer unit each.
    mla_page = local_unified // worker._physical_blocks_per_logical_kv_block
    desc_page = mla_page * unit // kernel
    meta_r_num_blocks_bytes = (meta_r.num_blocks // remote_ppl) * remote_unified
    covered_tokens = set()
    for _op, lh, lids, rh, rids in nixl.xfers:
        larr, rarr = nixl.dlists[lh], nixl.dlists[rh]
        for li, ri in zip(lids, rids):
            lreg, lkind, ltok = _resolve(
                larr,
                li,
                local_bases,
                len(fixture.tensors[0]),
                local_unified,
                desc_page,
                local_attn,
                local_block,
            )
            rreg, rkind, rtok = _resolve(
                rarr,
                ri,
                remote_bases,
                meta_r_num_blocks_bytes,
                remote_unified,
                desc_page,
                remote_attn,
                remote_block,
            )
            assert lkind == rkind, (
                f"pair kind mismatch: local {lkind} vs remote {rkind} "
                f"(local desc {li}, remote desc {ri})"
            )
            assert lreg == rreg, (
                f"region mismatch: local {lreg} vs remote {rreg} for "
                f"tokens {ltok} vs {rtok}"
            )
            if lkind == "attn":
                assert ltok == rtok, (
                    f"TOKEN MISALIGNMENT: local sub-block holds tokens "
                    f"[{ltok}..) but receives remote tokens [{rtok}..) "
                    f"(geometry local_block={local_block}, "
                    f"remote_block={remote_block}, N={num_tokens})"
                )
                covered_tokens.add(ltok)

    # Invariant 3: full coverage of the matched tokens, at the finest
    # transfer granularity.
    needed = {t for t in range(0, matched - matched % unit, unit)}
    missing = needed - covered_tokens
    assert not missing, (
        f"tokens never transferred: {sorted(missing)[:8]} "
        f"(geometry local_block={local_block}, remote_block={remote_block}, "
        f"N={num_tokens}, matched={matched})"
    )

    # Invariant 4: no stale bytes after receive completion. The scheduler
    # excludes the blocks covering the matched tokens from alloc-time KV
    # zeroing (the zeroing would race the RDMA write), so every byte of
    # those blocks must be either written by the transfer or zeroed by the
    # receive post-process. Stale bytes surface as mid-response garbage
    # once decode grows into the untransferred tail.
    for _op, lh, lids, _rh, _rids in nixl.xfers:
        larr = nixl.dlists[lh]
        for li in lids:
            addr, length, _ = (int(x) for x in larr[int(li)])
            for t in fixture.tensors:
                off = addr - t.data_ptr()
                if 0 <= off < t.numel():
                    t[off : off + length] = 0  # simulate the RDMA write
                    break
    done_sending, done_recving = worker.get_finished()
    assert "req-b" in done_recving
    n_excluded = -(-matched // local_block)
    stale = []
    for b in local_attn[:n_excluded]:
        for region, t in enumerate(worker._test_tensors):  # type: ignore[attr-defined]
            page = t[b * local_unified : (b + 1) * local_unified]
            n_stale = int((page == 0xAA).sum())
            if n_stale:
                stale.append((region, b, n_stale))
    assert not stale, (
        f"stale (unzeroed, untransferred) bytes in matched-range attention "
        f"blocks (region, block, bytes): {stale} "
        f"(geometry local_block={local_block}, remote_block={remote_block}, "
        f"N={num_tokens}, matched={matched})"
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "local_block,remote_block",
    [
        (12, 8),  # ppl 3 vs 2
        (36, 8),  # ppl 9 vs 2 (large ppl asymmetry, scaled)
        (24, 4),  # ppl 6 vs 1
        (16, 24),  # remote larger than local (D_TP > P_TP direction)
    ],
)
@pytest.mark.parametrize("num_tokens", list(range(2, 40)))
def test_hetero_ppl_token_alignment_sweep(local_block, remote_block, num_tokens):
    """Sweep prompt lengths across block-boundary residues for several
    hetero-ppl geometries; assert neighbor-safety, token alignment, and
    coverage of every transferred kernel block."""
    _run_hetero_case(
        local_block, kernel=4, remote_block=remote_block, num_tokens=num_tokens
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize("local_block,remote_block", [(36, 20), (20, 36)])
@pytest.mark.parametrize(
    "num_tokens", [2, 4, 5, 19, 20, 21, 36, 37, 40, 41, 72, 73, 80, 81]
)
def test_hetero_non_divisible_block_sizes(local_block, remote_block, num_tokens):
    """Hybrid MLA blocks follow the TP-sharded SSM page, so on backends that
    take any kernel block size P and D may have blocks neither of which
    divides the other; they pair in gcd-sized units."""
    _run_hetero_case(
        local_block,
        kernel=local_block,
        remote_block=remote_block,
        remote_kernel=remote_block,
        num_tokens=num_tokens,
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "worker_cls,local_block,remote_block",
    [(NixlPullConnectorWorker, 257, 256), (NixlPushConnectorWorker, 36, 20)],
)
def test_hetero_block_split_is_declined(worker_cls, local_block, remote_block):
    """Pull pairs whose gcd would split each block into very many transfers,
    and every push pair, fail the handshake instead of being split."""
    fixture = _make_mla_hybrid_worker(
        local_block_size=local_block,
        kernel_block_size=local_block,
        num_logical_blocks=8,
        worker_cls=worker_cls,
    )
    worker = fixture.worker
    meta_r = _make_remote_meta(
        worker,
        remote_block_size=remote_block,
        remote_kernel_block_size=remote_block,
        remote_num_logical=8,
    )
    with pytest.raises(AssertionError, match="not divisible"):
        _register_remote_agents(worker, meta_r, tp_size=2)
    assert meta_r.block_size == remote_block


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "num_tokens",
    # Residues around the remote kernel block (4), the local kernel block
    # (8), the remote logical block (8) and the local logical block (24).
    [2, 5, 8, 9, 13, 16, 17, 21, 24, 25, 29, 32, 33, 41, 48, 49],
)
def test_hetero_ppl_with_block_size_ratio(num_tokens):
    """Both hetero regimes at once: kernel blocks differ (local 8 / remote
    4, block_size_ratio=2) *and* physical_blocks_per_logical differs (3 vs
    2). The transfer is clipped at remote sub-block granularity by the
    pairing and front-trimmed by _apply_prefix_caching, so the
    untransferred tail can span both a partial block and whole blocks —
    the case each of the two former zeroing paths handled only half of."""
    _run_hetero_case(
        local_block=24,
        kernel=8,
        remote_block=8,
        remote_kernel=4,
        num_tokens=num_tokens,
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "num_tokens",
    # Residues around every geometric boundary: kernel block (64), remote
    # logical block (768), local logical block (5760), plus odd offsets.
    [
        2,
        63,
        64,
        65,
        127,
        128,
        300,
        640,
        767,
        768,
        769,
        831,
        832,
        1000,
        1535,
        1536,
        1537,
        2303,
        2304,
        2305,
        3001,
        5759,
        5760,
        5761,
        5824,
        6528,
        6529,
    ],
)
def test_mla_hybrid_large_ppl_geometry(num_tokens):
    """KimiLinear-scale MLA-hybrid geometry (TP8 prefill -> TP1 decode):
    decode (local) logical block 5760 / kernel 64 (ppl=90), prefill
    (remote) logical block 768 (ppl=12), tp_ratio=-8 multi-read with
    replicated MLA and 8-way TP-sharded KDA state."""
    _run_hetero_case(
        local_block=5760,
        kernel=64,
        remote_block=768,
        num_tokens=num_tokens,
        tp_size=8,
    )


@pytest.mark.cpu_test
def test_mismatched_mla_kernel_page_rejected_for_mla_hybrid():
    """The MLA per-token page is TP-independent, so a remote whose page is
    another size must fail the handshake loudly rather than transfer at
    mismatched geometry."""
    fixture = _make_mla_hybrid_worker(
        local_block_size=12, kernel_block_size=4, num_logical_blocks=8
    )
    worker = fixture.worker
    meta_r = _make_remote_meta(
        worker,
        remote_block_size=8,
        remote_kernel_block_size=4,
        remote_num_logical=12,
    )
    # Equal kernel block sizes (ratio 1), but a half-sized per-token page.
    meta_r.block_lens = [x // 2 for x in worker.block_len_per_layer]
    layout = KVCacheLayout[meta_r.kv_cache_layout].layer_view_order
    for (name, *_), block_len in zip(worker.region_members, meta_r.block_lens):
        spec = worker._layer_specs[name]
        if isinstance(spec, MLAAttentionSpec):
            half = replace(spec, head_size=spec.head_size // 2)
            group = worker.kv_cache_config.transfer_group_index_by_layer[name]
            block = worker._transfer_block(half, group, block_len, layout)
            meta_r.layer_meta_tensors[name] = serialize_layer_meta_tensors(
                half.slice_for_tp_transfer(block)
            )
    with pytest.raises(NotImplementedError, match="do not shard this layer"):
        worker.add_remote_agent(meta_r, remote_tp_rank=0, remote_tp_size=2)


@pytest.mark.cpu_test
def test_dcp_rejects_different_logical_block_sizes():
    worker = _make_mla_hybrid_worker(
        local_block_size=12, kernel_block_size=4, num_logical_blocks=8
    ).worker
    meta_r = _make_remote_meta(
        worker,
        remote_block_size=8,
        remote_kernel_block_size=4,
        remote_num_logical=12,
    )
    with pytest.raises(NotImplementedError, match="matching P/D logical block sizes"):
        worker.add_remote_agent(
            meta_r, remote_tp_rank=0, remote_tp_size=2, remote_dcp_size=2
        )


def _make_csa_linear_ple_worker(
    scratch_aliases: str = "compressed", ple_page_size: int = 256
):
    """`scratch_aliases` selects which pages the compressor ring overlays;
    `ple_page_size` widens the PLE page beyond the page it shares a region
    with (block-outer layout: both start at byte 0 of the block)."""
    from unittest.mock import MagicMock

    from vllm.config import set_current_vllm_config
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker as bw
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheConfig,
        KVCacheTensor,
        MambaSpec,
        MLAAttentionSpec,
    )

    main_kv_specs = {
        f"main_kv.{index}": AttentionSpec(
            block_size=4,
            num_kv_heads=1,
            head_size=16,
            dtype=torch.float16,
        )
        for index in range(2)
    }
    compressed_specs = {
        f"compressed.{index}": MLAAttentionSpec(
            block_size=4,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.float16,
            tokens_per_state=2,
        )
        for index in range(2)
    }
    compressor_state_specs = {
        f"compressor_state.{index}": AttentionSpec(
            block_size=2,
            num_kv_heads=1,
            head_size=32,
            dtype=torch.float16,
        )
        for index in range(2)
    }
    sharded_mamba_spec = gdn_spec(
        block_size=1,
        shapes=((8, 3), (2, 2, 4)),
        dtypes=(torch.float16, torch.float32),
        page_size_padded=256,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    ple_spec = MambaSpec(
        block_size=1,
        shapes=((6, 3),),
        dtypes=(torch.float16,),
        page_size_padded=ple_page_size,
        mamba_type=MambaAttentionBackendEnum.SHORT_CONV,
        tp_replicated=True,
    )
    compressed_sparse_specs = {
        name: spec
        for index in range(2)
        for name, spec in (
            (f"main_kv.{index}", main_kv_specs[f"main_kv.{index}"]),
            (f"compressed.{index}", compressed_specs[f"compressed.{index}"]),
        )
    }

    def group(specs, manager_cls=None):
        return make_kv_cache_group_from_specs(specs, manager_cls)

    tensor_regions: tuple[tuple[str, ...], ...]
    if scratch_aliases == "compressed":
        tensor_regions = (
            ("main_kv.0", "mamba.sharded", "mamba.ple"),
            ("main_kv.1",),
            ("compressed.0", "compressor_state.0"),
            ("compressed.1", "compressor_state.1"),
        )
    else:
        assert scratch_aliases == "main_kv"
        tensor_regions = (
            ("main_kv.0", "mamba.sharded", "mamba.ple", "compressor_state.0"),
            ("main_kv.1", "compressor_state.1"),
            ("compressed.0",),
            ("compressed.1",),
        )
    page_size = 256
    # Region 0 hosts the PLE page: its blocks are as wide as the widest page.
    block_strides = [max(page_size, ple_page_size)] + [page_size] * (
        len(tensor_regions) - 1
    )
    region_sizes = [2 * stride for stride in block_strides]
    region_offsets = [sum(region_sizes[:index]) for index in range(len(region_sizes))]
    kv_cache_config = KVCacheConfig(
        num_blocks=2,
        kv_cache_tensors=[
            KVCacheTensor(
                size=sum(region_sizes),
                layers=[layer_name],
                layer_stride=region_sizes[region_index],
                block_stride=block_strides[region_index],
                offset=region_offsets[region_index],
            )
            for region_index, layer_names in enumerate(tensor_regions)
            for layer_name in layer_names
        ],
        kv_cache_groups=[
            group(compressed_sparse_specs),
            group(compressor_state_specs),
            KVCacheGroupSpec(["mamba.sharded"], sharded_mamba_spec),
            KVCacheGroupSpec(["mamba.ple"], ple_spec),
        ],
    )

    vllm_config = create_vllm_config(block_size=4)
    vllm_config.cache_config.enable_prefix_caching = False
    assert vllm_config.kv_transfer_config is not None
    vllm_config.kv_transfer_config.kv_buffer_device = "cuda"
    fake_backend = MagicMock()
    fake_backend.get_supported_kernel_block_sizes.return_value = [4]
    fake_backend.get_name.return_value = "TEST_ATTN"
    fake_backend.full_cls_name.return_value = "test.AttentionBackend"
    fake_platform = MagicMock()
    fake_platform.device_type = "cuda"
    fake_platform.get_nixl_memory_type.return_value = "VRAM"

    with (
        patch.object(bw, "NixlWrapper", _RecordingNixl),
        patch.object(bw, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(bw, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(bw, "get_current_attn_backends", return_value=[fake_backend]),
        patch.object(bw, "current_platform", fake_platform),
        patch(
            "vllm.model_executor.layers.mamba.mamba_utils.get_conv_state_layout",
            return_value="DS",
        ),
        set_current_vllm_config(vllm_config),
    ):
        worker = NixlConnectorWorker(
            vllm_config, "local-engine", as_single_stage(kv_cache_config)
        )
        worker.register_kv_caches(
            allocate_kv_cache(kv_cache_config, torch.device("cpu"), KVCacheLayout.LBNHC)
        )
    return worker


def _regions_by_group(worker) -> dict[int, list[int]]:
    """The regions each cache group reads, paired with an identical remote."""
    pairs = _own_region_pairs(worker)
    regions: dict[int, list[int]] = defaultdict(list)
    for group, local in zip(pair_groups(pairs), pair_locals(pairs)):
        regions[group].append(local)
    return dict(regions)


def _region_of(worker, layer_name) -> int:
    return next(
        r for r, names in enumerate(worker.region_members) if layer_name in names
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize("scratch_aliases", ["compressed", "main_kv"])
def test_csa_linear_scratch_follows_the_pages_it_overlays(scratch_aliases):
    """The scratch ring is read in the regions it registered in, not by
    inferring that it must sit on the MLA blocks; the Mamba and PLE states are
    regions of their own blocks."""
    worker = _make_csa_linear_ple_worker(scratch_aliases=scratch_aliases)
    regions = _regions_by_group(worker)
    bases = worker.kv_caches_base_addr[worker.engine_id][worker.tp_rank]

    assert regions[1] == [
        _region_of(worker, f"compressor_state.{index}") for index in range(2)
    ]
    assert [bases[region] for region in regions[1]] == [
        bases[_region_of(worker, f"{scratch_aliases}.{index}")] for index in range(2)
    ]
    assert regions[2] == [_region_of(worker, "mamba.sharded")]
    assert regions[3] == [_region_of(worker, "mamba.ple")]


@pytest.mark.cpu_test
@pytest.mark.parametrize("ple_page_size", [256, 384])
def test_csa_linear_ple_moves_whole_from_one_rank(ple_page_size):
    """Pulling from two P ranks, the replicated PLE block is read whole from one
    of them, even when wider than the block it shares a base with, while the
    sharded Mamba state is read half from each."""
    worker = _make_csa_linear_ple_worker(ple_page_size=ple_page_size)
    metadata = msgspec.msgpack.decode(
        worker.xfer_handshake_metadata.agent_metadata_bytes, type=NixlAgentMetadata
    )
    # The worker's own metadata stands in for a TP 2 remote's, whose views
    # `fake_remote_layer_meta_tensors` supplies.
    metadata.layer_meta_tensors = {}
    pairs, _ = worker._pair_regions(metadata)
    regions = list(zip(pair_locals(pairs), pair_groups(pairs)))
    ranges = dict(
        zip(pair_groups(pairs), worker._tp_byte_ranges(metadata, regions, 2, 1, True))
    )

    assert worker.block_len_per_layer[_region_of(worker, "mamba.ple")] == (
        ple_page_size
    )
    assert ranges[3] == {0: [(0, 0, ple_page_size)]}
    sharded = ranges[2]
    assert sorted(sharded) == [0, 1]
    state_bytes = worker._layer_specs["mamba.sharded"].state_content_size_bytes
    assert sum(n for ranges in sharded.values() for *_, n in ranges) == state_bytes


def _make_ring_worker():
    """Paged MLA group plus a per-layer ring group, no Mamba: the shape of a
    model whose sliding-window KV lives in per-request rings."""
    from unittest.mock import MagicMock

    from vllm.config import set_current_vllm_config
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker as bw
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheConfig,
        KVCacheTensor,
        MLAAttentionSpec,
    )

    paged_specs = {
        f"paged.{index}": MLAAttentionSpec(
            block_size=4, num_kv_heads=1, head_size=64, dtype=torch.float16
        )
        for index in range(2)
    }
    ring_specs = {
        f"ring.{index}": AttentionSpec(
            block_size=6,
            num_kv_heads=1,
            head_size=32,
            head_size_v=0,
            dtype=torch.float16,
        )
        for index in range(2)
    }

    def group(specs, manager_cls=None):
        return make_kv_cache_group_from_specs(specs, manager_cls)

    # Both rings overlay the second paged region, so the scratch group must
    # address only that region while the paged group spans both. The rings'
    # distinct page geometry (384-byte pages in the 512-byte paged blocks)
    # keeps them in their own transfer region rather than folding into the
    # paged region they alias.
    tensor_regions = (("paged.0",), ("paged.1", "ring.0", "ring.1"))
    page_size = 512
    region_size = 2 * page_size
    kv_cache_config = KVCacheConfig(
        num_blocks=2,
        kv_cache_tensors=[
            KVCacheTensor(
                size=len(tensor_regions) * region_size,
                layers=[layer_name],
                layer_stride=region_size,
                block_stride=page_size,
                offset=region_index * region_size,
            )
            for region_index, layer_names in enumerate(tensor_regions)
            for layer_name in layer_names
        ],
        kv_cache_groups=[
            group(paged_specs),
            group(ring_specs, CircularBufferManager),
        ],
    )

    vllm_config = create_vllm_config(block_size=4)
    vllm_config.cache_config.enable_prefix_caching = False
    assert vllm_config.kv_transfer_config is not None
    vllm_config.kv_transfer_config.kv_buffer_device = "cuda"
    fake_backend = MagicMock()
    fake_backend.get_supported_kernel_block_sizes.return_value = [4]
    fake_backend.get_name.return_value = "TEST_ATTN"
    fake_backend.full_cls_name.return_value = "test.AttentionBackend"
    fake_platform = MagicMock()
    fake_platform.device_type = "cuda"
    fake_platform.get_nixl_memory_type.return_value = "VRAM"

    with (
        patch.object(bw, "NixlWrapper", _RecordingNixl),
        patch.object(bw, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(bw, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(bw, "get_current_attn_backends", return_value=[fake_backend]),
        patch.object(bw, "current_platform", fake_platform),
        set_current_vllm_config(vllm_config),
    ):
        worker = NixlConnectorWorker(
            vllm_config, "local-engine", as_single_stage(kv_cache_config)
        )
        worker.register_kv_caches(
            allocate_kv_cache(kv_cache_config, torch.device("cpu"), KVCacheLayout.LBNHC)
        )
    return worker


@pytest.mark.cpu_test
def test_ring_scratch_without_mamba_registers_and_addresses_its_own_regions():
    worker = _make_ring_worker()

    # Paged blocks in both paged regions; the ring only in its own scratch
    # region, which does not fold into the overlaid paged region.
    assert _regions_by_group(worker) == {0: [0, 1], 1: [2]}


def _make_shared_base_ring_worker():
    """MLA swa group plus a compressor ring group aliasing the same
    block-major allocation with a larger page: the DeepSeek-V4.1-Flash
    HMA shape where a compressor state cache shares its storage base with
    the swa cache it serves. The ring page is wider than the swa page, so
    folding it into the swa region truncates every transferred block."""
    from unittest.mock import MagicMock

    from vllm.config import set_current_vllm_config
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker as bw
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheConfig,
        KVCacheTensor,
        MLAAttentionSpec,
    )

    num_blocks = 2
    # Every 256-byte block holds one 128-byte MLA swa page (4 tokens x 32B)
    # and a 256-byte compressor ring page (8 tokens x 32B) aliased at the
    # same base address.
    block_stride = 256

    swa_spec = MLAAttentionSpec(
        block_size=4, num_kv_heads=1, head_size=32, dtype=torch.uint8
    )
    ring_spec = AttentionSpec(
        block_size=8,
        num_kv_heads=1,
        head_size=32,
        head_size_v=0,
        dtype=torch.uint8,
    )

    def group(specs, manager_cls=None):
        return make_kv_cache_group_from_specs(specs, manager_cls)

    swa_name, ring_name = "layers.0.swa", "layers.2.compressor"
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=num_blocks * block_stride,
                layers=[name],
                layer_stride=num_blocks * block_stride,
                block_stride=block_stride,
            )
            for name in (swa_name, ring_name)
        ],
        kv_cache_groups=[
            group({swa_name: swa_spec}),
            group({ring_name: ring_spec}, CircularBufferManager),
        ],
    )

    vllm_config = create_vllm_config(block_size=4)
    vllm_config.cache_config.enable_prefix_caching = False
    assert vllm_config.kv_transfer_config is not None
    vllm_config.kv_transfer_config.kv_buffer_device = "cuda"
    fake_backend = MagicMock()
    fake_backend.get_supported_kernel_block_sizes.return_value = [4]
    fake_backend.get_name.return_value = "TEST_ATTN"
    fake_backend.full_cls_name.return_value = "test.AttentionBackend"
    fake_platform = MagicMock()
    fake_platform.device_type = "cuda"
    fake_platform.get_nixl_memory_type.return_value = "VRAM"

    with (
        patch.object(bw, "NixlWrapper", _RecordingNixl),
        patch.object(bw, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(bw, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(bw, "get_current_attn_backends", return_value=[fake_backend]),
        patch.object(bw, "current_platform", fake_platform),
        set_current_vllm_config(vllm_config),
    ):
        worker = NixlConnectorWorker(
            vllm_config, "local-engine", as_single_stage(kv_cache_config)
        )
        worker.register_kv_caches(
            allocate_kv_cache(kv_cache_config, torch.device("cpu"), KVCacheLayout.LBNHC)
        )
    return worker


@pytest.mark.cpu_test
def test_shared_base_regions_with_distinct_block_lens_stay_separate():
    """A compressor ring aliasing an MLA region's base address must register
    its own region instead of collapsing into the MLA region and inheriting
    its block length, which truncated and misaligned its transferred state."""
    worker = _make_shared_base_ring_worker()

    base = worker.kv_caches_base_addr[worker.engine_id][0]
    assert base[0] == base[1]
    assert worker.num_regions == 2
    assert worker.block_len_per_layer == [128, 256]
    assert worker.block_stride_per_layer == [256, 256]
    assert _regions_by_group(worker) == {0: [0], 1: [1]}
    assert worker.region_group_ids == [0, 1]
    descs = _region_blocks(worker)
    assert descs[:, 1].tolist() == [128, 128, 256, 256]
    np.testing.assert_array_equal(
        descs[:, 0], [base[0], base[0] + 256, base[0], base[0] + 256]
    )


@pytest.mark.parametrize(
    ("layout", "transfer_block_size"),
    [(KVCacheLayout.BLHNC, 1024), (KVCacheLayout.LBNHC, 64)],
)
def test_packed_blocks_transfer_whole_for_small_kernel_block_drafts(
    monkeypatch, layout, transfer_block_size
):
    """A Kimi-K3.1 DSpark draft's FLASHINFER_MLA takes 32/64-token kernel
    blocks. In a packed layout it views them inside each block, so transfers
    keep whole blocks; otherwise its block size splits them."""
    from vllm.distributed.kv_transfer.kv_connector import utils as kv_utils
    from vllm.v1.worker.utils import select_common_block_size

    class _DraftBackend(TritonAttentionBackend):
        @staticmethod
        def get_supported_kernel_block_sizes(
            kv_cache_spec=None,
        ) -> list[int | MultipleOf]:
            return [32, 64]

    spec = MLAAttentionSpec(
        block_size=1024, num_kv_heads=1, head_size=576, dtype=torch.uint8
    )
    layer = SimpleNamespace(get_attn_backend=lambda: _DraftBackend)
    monkeypatch.setattr(
        kv_utils, "get_layers_from_vllm_config", lambda *_: {"draft": layer}
    )
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: layout)
    )
    kv_cache_config = SimpleNamespace(
        transfer_groups=[make_kv_cache_group(["draft"], spec)]
    )

    backends, specs, _ = kv_utils.get_current_attn_backends_and_specs(
        vllm_config, kv_cache_config, [_DraftBackend]
    )

    assert select_common_block_size(1024, backends, specs) == transfer_block_size


# Real model KV layouts, end to end on CPU: vLLM's planner and allocator build
# P's and D's caches, D reads one request from P, and the recorded descriptors
# are run as memory copies so every byte can be checked. Each case is the
# first layers of a model with that model's per-layer KV specs. Hybrid block
# sizes are the ones vLLM aligns to on CPU, where the attention page must hold
# the Mamba state.
_BF16 = torch.bfloat16


def _attn(heads, head, head_v=None, window=None):
    def make(block_size, _mamba_page):
        kwargs = dict(
            block_size=block_size,
            num_kv_heads=heads,
            head_size=head,
            head_size_v=head_v or head,
            dtype=_BF16,
        )
        if window is not None:
            return SlidingWindowManager.layer_config(
                AttentionSpec(**kwargs), sliding_window=window
            )
        return FullAttentionManager.layer_config(AttentionSpec(**kwargs))

    return make


def _mla(head=576, dtype=_BF16, **kwargs):
    def make(block_size, _mamba_page):
        return FullAttentionManager.layer_config(
            MLAAttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=head,
                dtype=dtype,
                **kwargs,
            )
        )

    return make


def _mamba(shapes, mamba_type):
    def make(block_size, mamba_page):
        return MambaManager.layer_config(
            MambaSpec(
                block_size=block_size,
                shapes=shapes,
                dtypes=(_BF16, torch.float32),
                page_size_padded=mamba_page,
                mamba_type=mamba_type,
            )
        )

    return make


def _layers(n, make):
    return [entry for i in range(n) for entry in make(i)]


_GDN = MambaAttentionBackendEnum.GDN_ATTN
# (block size, [(layer name, spec factory)]) per model.
_REAL_MODELS = {
    # GLM-4.5-Air and MiniMax-M2 have the same attention shape.
    "Qwen3-8B": (
        128,
        _layers(4, lambda i: [(f"model.layers.{i}.self_attn.attn", _attn(8, 128))]),
    ),
    "gpt-oss-20b": (
        128,
        _layers(
            4,
            lambda i: [
                (
                    f"model.layers.{i}.attn.attn",
                    _attn(8, 64, window=None if i % 2 else 128),
                )
            ],
        ),
    ),
    "gemma-3-1b": (
        128,
        _layers(
            12,
            lambda i: [
                (
                    f"model.layers.{i}.self_attn.attn",
                    _attn(1, 256, window=None if i % 6 == 5 else 512),
                )
            ],
        ),
    ),
    "MiMo-V2-Flash": (
        128,
        _layers(
            12,
            lambda i: [
                (
                    f"model.layers.{i}.self_attn.attn",
                    _attn(4, 192, 128)
                    if i in (0, 5, 11)
                    else _attn(8, 192, 128, window=128),
                )
            ],
        ),
    ),
    # Kimi-K2 has the same MLA cache.
    "DeepSeek-V3": (
        128,
        _layers(4, lambda i: [(f"model.layers.{i}.self_attn.attn", _mla())]),
    ),
    "DeepSeek-V3.2": (
        64,
        _layers(
            4,
            lambda i: [
                (
                    f"model.layers.{i}.self_attn.attn",
                    _mla(is_index_group_leader=True),
                ),
                (
                    f"model.layers.{i}.self_attn.indexer.k_cache",
                    _mla(132, torch.uint8, cache_role=SparseCacheRole.INDEXER),
                ),
            ],
        ),
    ),
    "Qwen3-Next-80B-A3B": (
        1152,
        _layers(
            8,
            lambda i: [
                (f"model.layers.{i}.self_attn.attn", _attn(2, 256))
                if i % 4 == 3
                else (
                    f"model.layers.{i}.linear_attn",
                    _mamba(((8192, 3), (32, 128, 128)), _GDN),
                )
            ],
        ),
    ),
    "NVIDIA-Nemotron-Nano-9B-v2": (
        1408,
        _layers(
            22,
            lambda i: (
                [
                    (
                        f"model.layers.{i}.mixer",
                        _mamba(
                            ((12288, 3), (128, 80, 128)),
                            MambaAttentionBackendEnum.MAMBA2,
                        ),
                    )
                ]
                if i in (0, 2, 4, 6, 7, 9, 11, 13, 16, 18, 20)
                else [(f"model.layers.{i}.mixer.attn", _attn(8, 128))]
                if i in (14, 21)
                else []
            ),
        ),
    ),
    # KDA at 1-based layers 1-3, 5-7; MLA at 4 and 8. A 1920-token MLA page
    # (64-token kernel blocks) is the first to hold the 2,170,880 B KDA state.
    "Kimi-Linear-48B-A3B": (
        1920,
        _layers(
            8,
            lambda i: [
                (f"model.layers.{i}.self_attn.attn", _mla())
                if i % 4 == 3
                else (
                    f"model.layers.{i}.self_attn",
                    _mamba(((12288, 3), (32, 128, 128)), _GDN),
                )
            ],
        ),
    ),
}
_LAYOUT_PREFERENCE = ["LBNHC", "LBHNC", "BLNHC", "BLHNC", "BHLNC", "LHBNC"]


def _real_model_side(model, layout, stage_starts=(0,)):
    """Plan and allocate one side's KV caches the way the engine does, with
    just enough blocks for one request of one or two blocks per group. Returns
    the config and a (KV cache config, caches) pair per PP stage; stage k holds
    the layers from index `stage_starts[k]` on."""
    from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
    from vllm.v1.core.kv_cache_planning import (
        get_global_kv_cache_groups,
        plan_kv_cache,
    )

    block_size, layers = _REAL_MODELS[model]
    pp_size = len(stage_starts)
    vllm_config = create_vllm_config(
        block_size=block_size,
        max_model_len=block_size,
        kv_role="kv_producer" if pp_size > 1 else "kv_both",
    )
    vllm_config.parallel_config.pipeline_parallel_size = pp_size
    vllm_config.model_config.max_model_len = block_size
    vllm_config.cache_config.enable_prefix_caching = False
    vllm_config.cache_config.kv_cache_layout = layout
    assert vllm_config.kv_transfer_config is not None
    vllm_config.kv_transfer_config.kv_buffer_device = "cuda"
    # A Mamba page is padded to the attention page, which holds it.
    layer_configs = {name: make(block_size, None) for name, make in layers}
    mamba_page = max(
        (
            lc.spec.page_size_bytes
            for lc in layer_configs.values()
            if not isinstance(lc.spec, MambaSpec)
        ),
        default=None,
    )
    layer_configs = {name: make(block_size, mamba_page) for name, make in layers}
    resolved = resolve_kv_cache_layout(
        vllm_config, [_LAYOUT_PREFERENCE], layer_configs.values()
    )
    stages: list[dict[str, KVCacheLayerConfig]] = [{} for _ in stage_starts]
    for name, layer_config in layer_configs.items():
        stage = bisect.bisect_right(stage_starts, int(name.split(".")[2])) - 1
        stages[stage][name] = layer_config
    groups = get_global_kv_cache_groups(vllm_config, stages)
    vllm_config.cache_config.num_gpu_blocks_override = 2 + sum(
        _blocks_per_request(g) for g in groups
    )
    _, worker_configs = plan_kv_cache(vllm_config, stages, [1 << 40] * pp_size, groups)
    sides = []
    for kv_cache_config in worker_configs:
        caches = allocate_kv_cache(
            kv_cache_config,
            torch.device("cpu"),
            resolved,
            [g.block_size for g in kv_cache_config.kv_cache_groups],
        )
        sides.append((kv_cache_config, caches))
    return vllm_config, sides


def _blocks_per_request(group):
    return 1 if issubclass(group.manager_cls, MambaManager) else 2


def _real_model_worker(engine_id, vllm_config, kv_cache_config, caches):
    from vllm.config import set_current_vllm_config
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )

    use_mla = any(
        isinstance(spec, MLAAttentionSpec)
        for g in kv_cache_config.kv_cache_groups
        for spec in g.kv_cache_specs.values()
    )
    fake_backend = MagicMock()
    fake_backend.get_name.return_value = "FLASHMLA" if use_mla else "FLASH_ATTN"
    fake_backend.full_cls_name.return_value = "fake.backend"
    fake_platform = MagicMock()
    fake_platform.device_type = "cuda"
    fake_platform.get_nixl_memory_type.return_value = "VRAM"
    with (
        patch.object(bw, "NixlWrapper", _RecordingNixl),
        patch.object(bw, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(bw, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(bw, "get_current_attn_backends", return_value=[fake_backend]),
        patch.object(bw, "select_common_block_size", lambda size, *_: size),
        patch.object(bw, "current_platform", fake_platform),
        patch(
            "vllm.model_executor.layers.mamba.mamba_utils.get_conv_state_layout",
            return_value="DS",
        ),
        set_current_vllm_config(vllm_config),
    ):
        worker = NixlConnectorWorker(vllm_config, engine_id, kv_cache_config)
        worker.use_mla = use_mla
        worker.register_kv_caches(caches)
    return worker


def _cache_pages(cache, block):
    """A layer's page(s) for one block: one tensor, or one per Mamba state."""
    return (
        [c[block] for c in cache]
        if isinstance(cache, (list, tuple))
        else [cache[block]]
    )


def _tag(page, *key):
    gen = torch.Generator().manual_seed(hash(key) & 0x7FFFFFFF)
    return torch.randint(1, 120, page.shape, generator=gen).to(page.dtype)


def _run_recorded_copies(nixl):
    """Run every recorded READ as memcpy: remote desc bytes -> local desc."""
    import ctypes

    for op, local_handle, local_ids, remote_handle, remote_ids in nixl.xfers:
        assert op == "READ" and len(local_ids) == len(remote_ids)
        for local_id, remote_id in zip(local_ids, remote_ids):
            dst, dst_len, _ = (int(x) for x in nixl.dlists[local_handle][local_id])
            src, src_len, _ = (int(x) for x in nixl.dlists[remote_handle][remote_id])
            assert dst_len == src_len
            ctypes.memmove(dst, src, dst_len)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "model,p_layout,d_layout,p_stage_starts",
    [(model, None, None, (0,)) for model in _REAL_MODELS]
    + [
        ("DeepSeek-V3", "BLNHC", "BLNHC", (0,)),
        ("DeepSeek-V3", "BLNHC", "LBNHC", (0,)),
        ("Qwen3-Next-80B-A3B", "BLHNC", "BLHNC", (0,)),
        ("NVIDIA-Nemotron-Nano-9B-v2", "BLHNC", "BLHNC", (0,)),
        ("Kimi-Linear-48B-A3B", "BLNHC", "BLNHC", (0,)),
        # Two prefill PP stages, each holding an attention layer.
        ("Qwen3-8B", None, None, (0, 2)),
        ("Qwen3-Next-80B-A3B", None, None, (0, 4)),
        ("NVIDIA-Nemotron-Nano-9B-v2", None, None, (0, 15)),
    ],
    ids=lambda value: f"pp{len(value)}" if isinstance(value, tuple) else None,
)
def test_real_model_layout_pull_copies_every_page(
    model, p_layout, d_layout, p_stage_starts
):
    """D pulls one request from P, one engine or its PP stages, with each
    model's real KV plan: every page of every layer arrives at D's block for
    the same layer and request position, and nothing else in D's caches
    changes."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlConnectorMetadata,
    )

    p_config, p_sides = _real_model_side(model, p_layout, p_stage_starts)
    d_config, [(d_kv_config, d_caches)] = _real_model_side(model, d_layout)
    p_stages = [_real_model_worker("P", p_config, *side) for side in p_sides]
    p_caches = {name: cache for _, caches in p_sides for name, cache in caches.items()}
    d = _real_model_worker("D", d_config, d_kv_config, d_caches)

    # Block ids run up from 1 on P and down from the last block on D.
    groups = d_kv_config.transfer_groups
    p_ids: list[list[int]] = []
    d_ids: list[list[int]] = []
    for g in groups:
        n = _blocks_per_request(g)
        p_ids.append([1 + sum(map(len, p_ids)) + k for k in range(n)])
        d_ids.append(
            [d_kv_config.num_blocks - 1 - sum(map(len, d_ids)) - k for k in range(n)]
        )
    for g, ids in zip(groups, p_ids):
        for layer in g.layer_names:
            for pos, block in enumerate(ids):
                for part, page in enumerate(_cache_pages(p_caches[layer], block)):
                    page.copy_(_tag(page, layer, pos, part))

    d._remote_agents["P"] = {
        (pp_rank, 0): d.add_remote_agent(
            msgspec.msgpack.Decoder(NixlAgentMetadata).decode(
                p.xfer_handshake_metadata.agent_metadata_bytes
            ),
            remote_pp_rank=pp_rank,
            remote_pp_size=len(p_stages),
        )
        for pp_rank, p in enumerate(p_stages)
    }
    metadata = NixlConnectorMetadata()
    metadata.add_new_req_to_recv(
        request_id="req",
        local_block_ids=tuple(d_ids),
        kv_transfer_params={
            "remote_block_ids": p_ids,
            "remote_engine_id": "P",
            "remote_request_id": "prefill-req",
            "remote_host": "remote-host",
            "remote_port": 1234,
            "tp_size": 1,
            "pp_size": len(p_stages),
        },
    )
    req = metadata.reqs_to_recv["req"]
    req.local_physical_block_ids = d._logical_to_kernel_block_ids(
        req.local_block_ids, d._physical_blocks_per_group
    )
    d._recving_metadata["req"] = req
    d._read_blocks_for_req("req", req)
    assert d.nixl_wrapper.xfers
    _run_recorded_copies(d.nixl_wrapper)

    wrong = []
    for g, ids in zip(groups, d_ids):
        for layer in g.layer_names:
            for pos, block in enumerate(ids):
                for part, page in enumerate(_cache_pages(d_caches[layer], block)):
                    if not torch.equal(page, _tag(page, layer, pos, part)):
                        wrong.append(f"{layer}[{pos}].{part}")
                    page.zero_()
    assert not wrong, wrong[:8]
    storages = {
        t.untyped_storage().data_ptr(): t
        for cache in d_caches.values()
        for t in (cache if isinstance(cache, (list, tuple)) else [cache])
    }
    for t in storages.values():
        raw = torch.empty(0, dtype=torch.uint8).set_(t.untyped_storage())
        assert not raw.any(), "D bytes outside the request's pages changed"


_PP_TARGET_LAYERS = [f"model.layers.{i}.self_attn.attn" for i in range(4)]
# A speculative draft's layer, held by the last prefill PP stage.
_PP_DRAFT_LAYER = "model.layers.4.self_attn.attn"


class _NotifyingNixl(_RecordingNixl):
    """Deliver completion notifications between simulated NIXL peers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.peers = {}
        self.notifications = []
        self.sent_notifications = []
        self.reads = {}
        self.states = {}
        self.default_state = "PROC"
        self.drop_notifications = set()
        self.notified = set()
        self.released = set()

    def make_prepped_xfer(
        self, op, local_handle, local_ids, remote_handle, remote_ids, notif_msg=None
    ):
        handle = super().make_prepped_xfer(
            op, local_handle, local_ids, remote_handle, remote_ids, notif_msg
        )
        self.reads[handle] = (remote_handle, notif_msg)
        return handle

    def check_xfer_state(self, handle):
        remote, message = self.reads[handle]
        state = self.states.get(remote, self.default_state)
        if state == "DONE" and handle not in self.notified:
            self.notified.add(handle)
            if remote not in self.drop_notifications:
                self.peers[remote].notifications.append(message)
        return state

    def release_xfer_handle(self, handle):
        self.released.add(handle)

    def send_notif(self, agent, notif_msg=None):
        self.sent_notifications.append(agent)
        self.peers[agent].notifications.append(notif_msg)

    def get_new_notifs(self):
        notifications, self.notifications = self.notifications, []
        return {"peer": notifications}

    def check_remote_metadata(self, agent):
        return agent in self.peers


def _make_pp_attn_worker(
    engine_id,
    layer_names,
    *,
    hma=True,
    shared=False,
    pp_stage=None,
    num_blocks=8,
    block_size=4,
    kernel_block_size=4,
    nixl_wrapper=_RecordingNixl,
    layout=KVCacheLayout.LBHNC,
):
    """Pull worker holding `layer_names` of a model with full-attention
    `_PP_TARGET_LAYERS` and a draft's `_PP_DRAFT_LAYER`.

    With `hma` the draft layer is sliding-window, in a cache group of its own
    that a PP stage keeps without layers. Each group's layers get their own
    region of the allocation, unless `shared` overlays the groups, as the
    planner does: the draft layer then aliases the first target layer the
    worker holds. Block-outermost layouts always overlay the groups in shared
    block slots. `pp_stage=(pp_rank, pp_size)` makes the worker that prefill
    PP stage.
    """
    kwargs = dict(
        block_size=block_size, num_kv_heads=1, head_size=8, dtype=torch.float16
    )
    spec = AttentionSpec(**kwargs)
    full = FullAttentionManager.config()

    def make_group(names, manager_config):
        return KVCacheGroup(dict.fromkeys(names, spec), manager_config, block_size)

    if hma:
        model_groups = [
            make_group(_PP_TARGET_LAYERS, full),
            make_group(
                [_PP_DRAFT_LAYER], SlidingWindowManager.config(sliding_window=8)
            ),
        ]
    else:
        model_groups = [make_group([*_PP_TARGET_LAYERS, _PP_DRAFT_LAYER], full)]
    groups = [group.for_layers(layer_names) for group in model_groups]
    page = spec.page_size_bytes
    placed = [list(group.layer_names) for group in groups if group.layer_names]
    if layout.is_block_outermost:
        block_stride = page * max(map(len, placed))
        offsets = [0] * len(placed)
        size = num_blocks * block_stride
    else:
        sizes = [num_blocks * page * len(names) for names in placed]
        offsets = [0 if shared else sum(sizes[:i]) for i in range(len(sizes))]
        size = max(sizes) if shared else sum(sizes)
    tensors = [
        KVCacheTensor(
            size=size,
            layers=names,
            layer_stride=page if layout.is_block_outermost else num_blocks * page,
            block_stride=block_stride if layout.is_block_outermost else page,
            offset=offset,
        )
        for names, offset in zip(placed, offsets)
    ]
    kv_cache_config = _pp_stage_kv_cache_config(num_blocks, tensors, model_groups)
    caches = allocate_kv_cache(
        kv_cache_config,
        torch.device("cpu"),
        layout,
        [kernel_block_size] * len(groups),
    )

    config = create_vllm_config(
        block_size=block_size, kv_role="kv_producer" if pp_stage else "kv_consumer"
    )
    config.cache_config.kv_cache_layout = layout.name
    config.scheduler_config.disable_hybrid_kv_cache_manager = not hma
    assert config.kv_transfer_config is not None
    config.kv_transfer_config.kv_buffer_device = "cuda"
    if pp_stage:
        config.parallel_config.pipeline_parallel_size = pp_stage[1]
    backend = MagicMock()
    backend.get_supported_kernel_block_sizes.return_value = [kernel_block_size]
    backend.get_name.return_value = "TEST_ATTN"
    backend.full_cls_name.return_value = "fake.TEST_ATTN"
    platform = MagicMock(device_type="cuda")
    platform.get_nixl_memory_type.return_value = "VRAM"
    with (
        patch.object(bw, "NixlWrapper", nixl_wrapper),
        patch.object(bw, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(bw, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(bw, "get_current_attn_backends", return_value=[backend]),
        patch.object(
            bw,
            "get_current_attn_backends_and_specs",
            return_value=([backend], [None], None),
        ),
        patch.object(bw, "current_platform", platform),
        patch("threading.Thread"),
    ):
        worker = NixlPullConnectorWorker(config, engine_id, kv_cache_config)
        worker.register_kv_caches(caches)
    return worker


def _pp_stage_metadata(stage, pp_rank):
    """The handshake metadata a prefill PP stage advertises."""
    metadata = msgspec.msgpack.decode(
        stage.xfer_handshake_metadata.agent_metadata_bytes, type=NixlAgentMetadata
    )
    metadata.agent_metadata = f"prefill-pp{pp_rank}".encode()
    return metadata


@pytest.mark.cpu_test
@pytest.mark.parametrize("layout", [KVCacheLayout.BLHNC, KVCacheLayout.BHLNC])
@pytest.mark.parametrize("hma", [False, True])
def test_pull_pp_rejects_packed_layout_before_registering(layout, hma):
    """Reject packed PP before cache registration, independently of HMA."""
    wrapper = _RecordingNixl()
    with pytest.raises(NotImplementedError, match="pull.*packed.*" + layout.name):
        _make_pp_attn_worker(
            "prefill",
            _PP_TARGET_LAYERS[:2],
            pp_stage=(0, 2),
            hma=hma,
            layout=layout,
            nixl_wrapper=lambda *args, **kwargs: wrapper,
        )

    assert wrapper.registered == []
    assert wrapper.dlists == {}
    assert wrapper.xfers == []


@pytest.mark.cpu_test
@pytest.mark.parametrize("layout", [KVCacheLayout.BLHNC, KVCacheLayout.BHLNC])
@pytest.mark.parametrize("packed_endpoint", ["local", "remote", "both"])
def test_pull_pp_rejects_packed_peer_before_pairing(layout, packed_endpoint):
    """A packed PP peer fails capability checks before descriptor setup.

    PP1 construction supplies real packed rows for a peer running older code;
    the advertised PP topology is a separate handshake argument.
    """
    decode = _make_pp_attn_worker(
        "decode",
        _PP_TARGET_LAYERS,
        hma=False,
        layout=layout if packed_endpoint in ("local", "both") else KVCacheLayout.LBHNC,
    )
    peer = _make_pp_attn_worker(
        "prefill",
        _PP_TARGET_LAYERS[:2],
        hma=False,
        layout=layout if packed_endpoint in ("remote", "both") else KVCacheLayout.LBHNC,
    )
    wrapper = decode.nixl_wrapper
    registrations = list(wrapper.registered)
    handles = set(wrapper.dlists)

    with pytest.raises(NotImplementedError, match="pull.*packed.*" + layout.name):
        decode.add_remote_agent(_pp_stage_metadata(peer, 0), remote_pp_size=2)

    assert wrapper.registered == registrations
    assert set(wrapper.dlists) == handles
    assert wrapper.xfers == []
    assert "prefill" not in decode._remote_stages


def _add_prefill_stages(decode, stages):
    """Register prefill `stages` (PP ranks in order; one stage is a PP=1
    prefill) with `decode`, as a handshake does."""
    decode.nixl_wrapper.add_remote_agent = bytes.decode
    decode._remote_agents["prefill"] = {
        (pp_rank, 0): decode.add_remote_agent(
            _pp_stage_metadata(stage, pp_rank),
            remote_pp_rank=pp_rank,
            remote_pp_size=len(stages),
        )
        for pp_rank, stage in enumerate(stages)
    }
    decode._engine_by_address["prefill-host", 1234] = "prefill"


def _pull_page_pairs(
    decode, stages, local_block_ids, remote_block_ids, *, remote_num_tokens=None
):
    """Pull one request, its blocks given per cache group, from prefill
    `stages` and resolve each READ descriptor pair to `(pp_rank, local page
    address, remote page address)`."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlConnectorMetadata,
    )

    _add_prefill_stages(decode, stages)
    metadata = NixlConnectorMetadata()
    metadata.add_new_req_to_recv(
        request_id="req",
        local_block_ids=local_block_ids,
        kv_transfer_params={
            "remote_block_ids": remote_block_ids,
            "remote_engine_id": "prefill",
            "remote_request_id": "prefill-req",
            "remote_host": "prefill-host",
            "remote_port": 1234,
            "tp_size": 1,
            "pp_size": len(stages),
            "remote_num_tokens": remote_num_tokens,
        },
    )
    decode.start_load_kv(metadata)

    nixl = decode.nixl_wrapper
    handles = [
        decode._remote_stages["prefill"][pp_rank].xfer_side_handles[0]
        for pp_rank in range(len(stages))
    ]
    pairs = set()
    for _, local_handle, local_descs, remote_handle, remote_descs in nixl.xfers:
        pp_rank = handles.index(remote_handle)
        for local_desc, remote_desc in zip(local_descs, remote_descs, strict=True):
            local_addr, length = nixl.dlists[local_handle][local_desc, :2].tolist()
            remote_addr, remote_length = nixl.dlists[remote_handle][
                remote_desc, :2
            ].tolist()
            assert length == remote_length
            pairs.add((pp_rank, local_addr, remote_addr))
    return pairs


def _page_addr(worker, name, block):
    """Address of `block` of layer `name`; layers sharing an allocation
    alias."""
    return worker.device_kv_caches[name][block].data_ptr()


def _expected_page_pairs(decode, stages, local_block_ids, remote_block_ids):
    """Each layer's pages, read from the stage holding it at the layer's own
    cache group's blocks."""
    group_of = decode.kv_cache_config.transfer_group_index_by_layer
    return {
        (
            pp_rank,
            _page_addr(decode, name, local_block),
            _page_addr(stage, name, remote_block),
        )
        for pp_rank, stage in enumerate(stages)
        for name in stage.device_kv_caches
        for local_block, remote_block in zip(
            local_block_ids[group_of[name]],
            remote_block_ids[group_of[name]],
            strict=True,
        )
    }


@pytest.mark.cpu_test
def test_pull_from_pp_stages_reads_each_layer_from_its_stage():
    """A PP=1 decoder reads each layer, the draft's included, from the prefill
    PP stage holding it into the same local layer and blocks."""
    decode = _make_pp_attn_worker(
        "decode", [*_PP_TARGET_LAYERS, _PP_DRAFT_LAYER], hma=False
    )
    stages = [
        _make_pp_attn_worker(
            "prefill", _PP_TARGET_LAYERS[:2], hma=False, pp_stage=(0, 2)
        ),
        _make_pp_attn_worker(
            "prefill",
            [*_PP_TARGET_LAYERS[2:], _PP_DRAFT_LAYER],
            hma=False,
            pp_stage=(1, 2),
        ),
    ]
    local_block_ids, remote_block_ids = ([1, 5],), ([2, 6],)
    pairs = _pull_page_pairs(decode, stages, local_block_ids, remote_block_ids)
    assert pairs == _expected_page_pairs(
        decode, stages, local_block_ids, remote_block_ids
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize("pp_size", [1, 2])
@pytest.mark.parametrize("shared", ["none", "decode", "prefill", "both"])
def test_pull_from_hma_pp_stages_reads_each_group_from_its_stage(shared, pp_size):
    """With HMA on both sides, a PP=1 decoder reads each layer from the prefill
    stage holding it, at that layer's cache-group blocks, into the local pages
    holding the layer. The draft's sliding-window group lives on the last
    stage only, so the first stage reads none of its blocks. Overlaying the
    groups, as one block pool does, makes the draft share a region with a
    different target layer on each side."""
    decode = _make_pp_attn_worker(
        "decode",
        [*_PP_TARGET_LAYERS, _PP_DRAFT_LAYER],
        shared=shared in ("decode", "both"),
    )
    stage_layers = (
        [[*_PP_TARGET_LAYERS, _PP_DRAFT_LAYER]]
        if pp_size == 1
        else [_PP_TARGET_LAYERS[:2], [*_PP_TARGET_LAYERS[2:], _PP_DRAFT_LAYER]]
    )
    stages = [
        _make_pp_attn_worker(
            "prefill",
            layers,
            shared=shared in ("prefill", "both"),
            pp_stage=(pp_rank, pp_size) if pp_size > 1 else None,
        )
        for pp_rank, layers in enumerate(stage_layers)
    ]
    # Requests carry the draft group's blocks on a stage without its layers.
    assert all(stage._is_hma_required for stage in stages)
    local_block_ids, remote_block_ids = ([1, 2], [3, 4]), ([6, 5], [7, 3])
    pairs = _pull_page_pairs(decode, stages, local_block_ids, remote_block_ids)
    assert pairs == _expected_page_pairs(
        decode, stages, local_block_ids, remote_block_ids
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "failure,policy",
    [
        pytest.param("notification", "fail", id="lost-notification"),
        pytest.param("read", "fail", id="read-error"),
        pytest.param("read", "recompute", id="read-error-recompute"),
        pytest.param("abort", "fail", id="abort-pending-read"),
    ],
)
def test_pull_pp_failure_releases_blocks_after_all_workers_finish(
    failure, policy, monkeypatch
):
    """Partial PP completion retains P blocks until the missing worker expires.

    D keeps destination blocks and renews P leases until sibling READs drain,
    or stops renewal on abort. Recompute consumes no second P transfer.
    """
    p_config = create_vllm_config(block_size=16, kv_role="kv_producer")
    p_config.parallel_config = ParallelConfig(pipeline_parallel_size=2)
    assert p_config.kv_transfer_config is not None
    p_config.kv_transfer_config.engine_id = "prefill"
    prefill = create_scheduler(p_config, num_blocks=16)
    decode = create_scheduler(
        create_vllm_config(block_size=16, kv_load_failure_policy=policy),
        num_blocks=16,
    )
    stages = [
        _make_pp_attn_worker(
            "prefill",
            layers,
            hma=False,
            pp_stage=(rank, 2),
            block_size=16,
            kernel_block_size=16,
            num_blocks=16,
            nixl_wrapper=_NotifyingNixl,
        )
        for rank, layers in enumerate([_PP_TARGET_LAYERS[:2], _PP_TARGET_LAYERS[2:]])
    ]
    worker = _make_pp_attn_worker(
        "decode",
        _PP_TARGET_LAYERS,
        hma=False,
        block_size=16,
        kernel_block_size=16,
        num_blocks=16,
        nixl_wrapper=_NotifyingNixl,
    )
    now = 100.0
    monkeypatch.setattr(bw.time, "perf_counter", lambda: now)
    p_manager = prefill.kv_cache_manager
    d_manager = decode.kv_cache_manager
    p_free, d_free = p_manager.get_num_free_blocks(), d_manager.get_num_free_blocks()
    p_req = create_request(request_id=1, num_tokens=32, do_remote_decode=True)
    prefill.add_request(p_req)
    step = prefill.schedule()
    for stage in stages:
        stage.start_load_kv(step.kv_connector_metadata)
    output = prefill.update_from_output(step, create_model_runner_output([p_req]))
    params = output[0].outputs[0].kv_transfer_params
    p_reserved = p_manager.get_num_free_blocks()
    assert p_reserved < p_free
    aggregator = KVOutputAggregator.from_connector(
        prefill.connector, p_config.parallel_config.world_size
    )

    def poll_prefill():
        step = prefill.schedule()
        reports = []
        for stage in stages:
            stage.start_load_kv(step.kv_connector_metadata)
            results = stage.get_transfer_results()
            reports.append(
                create_model_runner_output(
                    [], finished_sending=results.finished_sending
                )
            )
        output = aggregator.aggregate(reports)
        prefill.update_from_output(step, output)
        return output.kv_connector_output

    assert not poll_prefill().finished_sending
    _add_prefill_stages(worker, stages)
    nixl = worker.nixl_wrapper
    remote_handles = [
        worker._remote_stages["prefill"][rank].xfer_side_handles[0] for rank in range(2)
    ]
    for rank, (stage, handle) in enumerate(zip(stages, remote_handles)):
        nixl.peers[handle] = nixl.peers[f"prefill-pp{rank}"] = stage.nixl_wrapper
    nixl.states[remote_handles[0]] = "ERR" if failure == "read" else "DONE"
    if failure == "notification":
        nixl.drop_notifications.add(remote_handles[1])
    d_req = create_request(request_id=2, num_tokens=32, do_remote_prefill=True)
    d_req.kv_transfer_params = params
    decode.add_request(d_req)
    d_step = decode.schedule()
    worker.start_load_kv(d_step.kv_connector_metadata)
    d_reserved = d_manager.get_num_free_blocks()
    assert d_reserved < d_free
    assert len(nixl.reads) == 2
    results = worker.get_transfer_results()
    assert not results.finished_recving
    assert not results.failed_recving
    assert d_manager.get_num_free_blocks() == d_reserved
    assert not poll_prefill().finished_sending
    assert p_req.request_id in prefill.requests
    assert p_manager.get_num_free_blocks() == p_reserved

    # Even an observed error must keep renewing P while its sibling is in flight.
    decode.update_from_output(d_step, create_model_runner_output([]))
    now = 121.0
    d_step = decode.schedule()
    assert isinstance(d_step.kv_connector_metadata, NixlConnectorMetadata)
    assert d_step.kv_connector_metadata.heartbeat_by_engine["prefill"].req_ids == {
        p_req.request_id
    }
    worker.start_load_kv(d_step.kv_connector_metadata)
    assert not poll_prefill().finished_sending
    if failure == "abort":
        decode.finish_requests(d_req.request_id, RequestStatus.FINISHED_ABORTED)
        now = 127.0
        d_step = decode.schedule()
        assert isinstance(d_step.kv_connector_metadata, NixlConnectorMetadata)
        assert not d_step.kv_connector_metadata.heartbeat_by_engine
        assert d_req.request_id in decode.requests
        assert d_manager.get_num_free_blocks() == d_reserved
    nixl.states[remote_handles[1]] = "ERR" if failure == "abort" else "DONE"
    results = worker.get_transfer_results()
    assert results.finished_recving == {d_req.request_id}
    assert results.failed_recving == (
        set() if failure == "notification" else {d_req.request_id}
    )
    assert nixl.released == set(nixl.reads)
    assert not poll_prefill().finished_sending
    assert p_manager.get_num_free_blocks() == p_reserved
    decode.update_from_output(
        d_step,
        create_model_runner_output(
            [],
            finished_recving=results.finished_recving,
            failed_recving=results.failed_recving,
        ),
    )

    # Past the initial lease, but before the last heartbeat's extended deadline.
    now = 132.0
    d_step = decode.schedule()
    assert isinstance(d_step.kv_connector_metadata, NixlConnectorMetadata)
    assert not d_step.kv_connector_metadata.heartbeat_by_engine
    assert not d_step.kv_connector_metadata.reqs_to_recv
    worker.start_load_kv(d_step.kv_connector_metadata)
    assert len(nixl.reads) == 2
    if policy == "recompute":
        assert not d_req.is_finished()
        assert d_req.kv_transfer_params is not None
        assert not d_req.kv_transfer_params["do_remote_prefill"]
        assert d_step.num_scheduled_tokens[d_req.request_id] > 0
    elif failure != "notification":
        assert d_req.request_id not in decode.requests
        assert d_manager.get_num_free_blocks() == d_free
    assert not poll_prefill().finished_sending
    assert p_req.request_id in prefill.requests
    assert prefill.has_requests()
    assert p_manager.get_num_free_blocks() == p_reserved
    now = 142.0
    assert poll_prefill().finished_sending == {p_req.request_id}
    assert p_req.request_id not in prefill.requests
    assert p_manager.get_num_free_blocks() == p_free


@pytest.mark.cpu_test
@pytest.mark.parametrize("full_hit", [False, True])
def test_pull_from_hma_pp_stages_only_notifies_a_stage_without_blocks_to_read(
    full_hit, monkeypatch
):
    """Notify a stage without reading groups it holds no requested layers of.

    The notification completes that P worker's consumer count. The P scheduler
    frees the request's blocks after completion reports from all TP×PP workers,
    including reports from workers whose send leases expired. A full prefix
    hit notifies both stages without reading either.
    """
    decode = _make_pp_attn_worker(
        "decode", [*_PP_TARGET_LAYERS, _PP_DRAFT_LAYER], nixl_wrapper=_NotifyingNixl
    )
    stages = [
        _make_pp_attn_worker(
            "prefill",
            _PP_TARGET_LAYERS[:2],
            pp_stage=(0, 2),
            nixl_wrapper=_NotifyingNixl,
        ),
        _make_pp_attn_worker(
            "prefill",
            [*_PP_TARGET_LAYERS[2:], _PP_DRAFT_LAYER],
            pp_stage=(1, 2),
            nixl_wrapper=_NotifyingNixl,
        ),
    ]
    now = 100.0
    monkeypatch.setattr(bw.time, "perf_counter", lambda: now)
    metadata = NixlConnectorMetadata()
    metadata.reqs_in_batch = {"prefill-req"}
    metadata.reqs_to_send = {"prefill-req": now + 30}
    for rank, stage in enumerate(stages):
        stage.start_load_kv(metadata)
        decode.nixl_wrapper.peers[f"prefill-pp{rank}"] = stage.nixl_wrapper
    local_block_ids: tuple[list[int], ...] = ([], []) if full_hit else ([], [3, 4])
    remote_block_ids: tuple[list[int], ...] = ([], [7, 6])
    pairs = _pull_page_pairs(decode, stages, local_block_ids, remote_block_ids)
    assert decode.nixl_wrapper.sent_notifications == (
        ["prefill-pp0", "prefill-pp1"] if full_hit else ["prefill-pp0"]
    )
    aggregator = KVOutputAggregator(expected_finished_count=2)
    reports = [stage.get_transfer_results() for stage in stages]
    assert reports[0].finished_sending == {"prefill-req"}
    assert reports[1].finished_sending == ({"prefill-req"} if full_hit else set())
    output = aggregator.aggregate(
        [
            create_model_runner_output([], finished_sending=report.finished_sending)
            for report in reports
        ]
    )
    assert output is not None and output.kv_connector_output is not None
    assert output.kv_connector_output.finished_sending == (
        {"prefill-req"} if full_hit else None
    )
    if full_hit:
        assert not decode.nixl_wrapper.xfers
        assert not pairs
        return
    assert pairs == {
        (
            1,
            _page_addr(decode, _PP_DRAFT_LAYER, local),
            _page_addr(stages[1], _PP_DRAFT_LAYER, remote),
        )
        for local, remote in [(3, 7), (4, 6)]
    }
    assert not decode.get_transfer_results().finished_recving
    decode.nixl_wrapper.default_state = "ERR"
    results = decode.get_transfer_results()
    assert results.finished_recving == results.failed_recving == {"req"}
    now = 131.0
    for stage in stages:
        stage.start_load_kv(NixlConnectorMetadata())
    output = aggregator.aggregate(
        [
            create_model_runner_output(
                [], finished_sending=stage.get_transfer_results().finished_sending
            )
            for stage in stages
        ]
    )
    assert output is not None and output.kv_connector_output is not None
    assert output.kv_connector_output.finished_sending == {"prefill-req"}


@pytest.mark.cpu_test
def test_pull_from_hma_pp_stages_pairs_unequal_blocks_after_prefix_hit():
    """PP stages pair the uncached token suffix and leave no stale padding.

    D's 8-token manager blocks split into two 4-token kernel pages; P's
    manager blocks are 4 tokens. With 9 tokens and an 8-token D prefix hit,
    only the last P page belongs in the first half of D's uncached block.
    Its second half is allocation padding and must be zeroed on completion.
    """
    decode = _make_pp_attn_worker(
        "decode", [*_PP_TARGET_LAYERS, _PP_DRAFT_LAYER], block_size=8
    )
    stages = [
        _make_pp_attn_worker("prefill", _PP_TARGET_LAYERS[:2], pp_stage=(0, 2)),
        _make_pp_attn_worker(
            "prefill", [*_PP_TARGET_LAYERS[2:], _PP_DRAFT_LAYER], pp_stage=(1, 2)
        ),
    ]
    for cache in decode.device_kv_caches.values():
        cache.fill_(0.125)

    pairs = _pull_page_pairs(
        decode,
        stages,
        ([5], [3]),
        ([2, 4, 6], [1, 7]),
        remote_num_tokens=9,
    )
    assert pairs == _expected_page_pairs(decode, stages, ([10], [6]), ([6], [7]))
    assert decode._recving_metadata["req"].covered_sub_blocks == [range(1), range(1)]

    group_of = decode.kv_cache_config.transfer_group_index_by_layer
    for name, cache in decode.device_kv_caches.items():
        block = 10 if group_of[name] == 0 else 6
        cache[block].fill_(0.75)  # Simulate the recorded NIXL write.
    _, recved = decode.get_finished()
    assert recved == {"req"}
    for name, cache in decode.device_kv_caches.items():
        block = 10 if group_of[name] == 0 else 6
        expected = torch.full_like(cache, 0.125)
        expected[block].fill_(0.75)
        expected[block + 1].zero_()
        assert torch.equal(cache, expected), name


@pytest.mark.cpu_test
def test_pull_from_pp_stages_rejects_a_layer_no_stage_holds():
    """A local layer no prefill PP stage holds would keep stale KV."""
    decode = _make_pp_attn_worker("decode", _PP_TARGET_LAYERS, hma=False)
    stages = [
        _make_pp_attn_worker(
            "prefill", _PP_TARGET_LAYERS[:1], hma=False, pp_stage=(0, 2)
        ),
        _make_pp_attn_worker(
            "prefill", _PP_TARGET_LAYERS[2:], hma=False, pp_stage=(1, 2)
        ),
    ]
    decode.add_remote_agent(
        _pp_stage_metadata(stages[0], 0), remote_pp_rank=0, remote_pp_size=2
    )
    with pytest.raises(RuntimeError, match="exactly once"):
        decode.add_remote_agent(
            _pp_stage_metadata(stages[1], 1), remote_pp_rank=1, remote_pp_size=2
        )


def _make_padded_pull_side(
    engine_id: str,
    specs: dict[str, AttentionSpec],
    *,
    block_size: int,
    num_blocks: int,
    layout: KVCacheLayout,
    tp_rank: int = 0,
    tp_size: int = 1,
    enable_permute_local_kv: bool = False,
    fill_byte: int = 0xCC,
):
    """Allocate a real padded KV cache pool and register a NixlPullConnectorWorker."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )

    use_mla = any(isinstance(spec, MLAAttentionSpec) for spec in specs.values())
    block_stride = (
        sum(spec.page_size_bytes for spec in specs.values())
        if layout.is_block_outermost
        else next(iter(specs.values())).page_size_bytes
    )
    kv_cache_tensors: list[KVCacheTensor] = []
    if layout.is_block_outermost:
        offset = 0
        for name, spec in specs.items():
            kv_cache_tensors.append(
                KVCacheTensor(
                    size=num_blocks * block_stride,
                    layers=[name],
                    offset=offset,
                    block_stride=block_stride,
                    layer_stride=spec.page_size_bytes,
                )
            )
            offset += spec.page_size_bytes
    else:
        total_bytes = sum(num_blocks * spec.page_size_bytes for spec in specs.values())
        offset = 0
        for name, spec in specs.items():
            layer_bytes = num_blocks * spec.page_size_bytes
            kv_cache_tensors.append(
                KVCacheTensor(
                    size=total_bytes,
                    layers=[name],
                    offset=offset,
                    block_stride=spec.page_size_bytes,
                    layer_stride=layer_bytes,
                )
            )
            offset += layer_bytes

    kv_cache_config = as_single_stage(
        KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=kv_cache_tensors,
            kv_cache_groups=[
                KVCacheGroup(
                    specs,
                    FullAttentionManager.layer_config(
                        next(iter(specs.values()))
                    ).manager_config,
                    block_size=block_size,
                    dcp_sharded=True,
                )
            ],
        )
    )
    kv_caches = allocate_kv_cache(
        kv_cache_config,
        torch.device("cpu"),
        layout,
        [block_size],
    )
    raw_pools = kv_caches.memory.base_tensors
    for pool in raw_pools:
        pool.view(torch.uint8).fill_(fill_byte)

    vllm_config = create_vllm_config(block_size=block_size)
    vllm_config.parallel_config = ParallelConfig(tensor_parallel_size=tp_size)
    vllm_config.cache_config.kv_cache_layout = layout.name
    vllm_config.kv_transfer_config.kv_buffer_device = "cuda"
    vllm_config.kv_transfer_config.enable_permute_local_kv = enable_permute_local_kv
    vllm_config.kv_transfer_config.engine_id = engine_id
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = True

    fake_backend = MagicMock()
    fake_backend.get_name.return_value = "FLASHMLA" if use_mla else "FLASH_ATTN"
    fake_backend.full_cls_name.return_value = "fake.backend"
    fake_platform = MagicMock()
    fake_platform.device_type = "cuda"
    fake_platform.get_nixl_memory_type.return_value = "VRAM"
    with (
        patch.object(bw, "NixlWrapper", _RecordingNixl),
        patch.object(bw, "get_tensor_model_parallel_rank", return_value=tp_rank),
        patch.object(bw, "get_tensor_model_parallel_world_size", return_value=tp_size),
        patch.object(bw, "get_current_attn_backends", return_value=[fake_backend]),
        patch.object(bw, "select_common_block_size", lambda size, *_: size),
        patch.object(bw, "current_platform", fake_platform),
        set_current_vllm_config(vllm_config),
    ):
        worker = NixlConnectorWorker(vllm_config, engine_id, kv_cache_config)
        worker.use_mla = use_mla
        worker.register_kv_caches(kv_caches)
    return worker, kv_caches, raw_pools, kv_cache_config


def _raw_u8_view(kv_caches, name: str, cache: torch.Tensor) -> torch.Tensor:
    pool = kv_caches.memory.base_tensors[kv_caches.memory.layer_spans[name][0].pool]
    es = cache.element_size()
    shape = (*cache.shape[:-1], cache.shape[-1] * es)
    strides = (*(s * es for s in cache.stride()[:-1]), 1)
    return pool.view(torch.uint8).as_strided(
        shape, strides, cache.storage_offset() * es
    )


def _padding_slices_intact(
    kv_caches,
    num_blocks: int,
    specs: dict[str, AttentionSpec],
    expected_byte: int,
) -> bool:
    for name, spec in specs.items():
        if spec.page_size_padded is None:
            continue
        span = kv_caches.memory.layer_spans[name][0]
        raw_u8 = kv_caches.memory.base_tensors[span.pool].view(torch.uint8)
        unpadded = spec.unpadded_page_size_bytes
        padded = spec.page_size_bytes
        for b in range(num_blocks):
            start = span.offset + b * span.block_stride + unpadded
            end = span.offset + b * span.block_stride + padded
            if not bool((raw_u8[start:end] == expected_byte).all().item()):
                return False
    return True


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("layout_name", "p_bs", "d_bs", "p_tp", "d_tp", "num_tokens"),
    [
        ("LBHNC", 16, 32, 1, 1, 32),
        ("LBNHC", 16, 32, 1, 1, 32),
        ("BLHNC", 16, 32, 1, 1, 32),
        ("BLNHC", 16, 32, 1, 1, 32),
        ("LBHNC", 16, 64, 1, 1, 48),  # ratio=4 + partial tail block
        ("LBHNC", 16, 32, 2, 1, 32),  # hetero TP: P_tp > D_tp
        ("LBHNC", 16, 32, 1, 2, 32),  # hetero TP: P_tp < D_tp
        ("BLHNC", 16, 32, 2, 1, 48),  # block-major + hetero TP + partial tail
    ],
)
def test_pull_padded_attention_hetero_block_size(
    layout_name, p_bs, d_bs, p_tp, d_tp, num_tokens
):
    """Pulling padded GQA pages into larger D blocks must pack sub-blocks into
    D's unpadded prefix and never copy P's trailing padding bytes."""
    layout = KVCacheLayout[layout_name]
    total_heads, head_size = 4, 64
    pad_bytes_per_token_per_head = 2 * head_size * 2  # K+V bf16

    def _specs(bs: int, tp: int) -> dict[str, AttentionSpec]:
        heads = total_heads // tp
        # Pad by +1 head so padded_D // ratio == padded_P (triggers both
        # sub-block stride shift and whole-page P-padding copy if broken).
        pad_size = (heads + 1) * bs * pad_bytes_per_token_per_head
        return {
            "layer0": AttentionSpec(
                block_size=bs,
                num_kv_heads=heads,
                head_size=head_size,
                dtype=torch.bfloat16,
                page_size_padded=pad_size,
            ),
            "layer1": AttentionSpec(
                block_size=bs,
                num_kv_heads=heads,
                head_size=head_size,
                dtype=torch.bfloat16,
                page_size_padded=pad_size,
            ),
        }

    ratio = d_bs // p_bs
    n_p_blocks = math.ceil(num_tokens / p_bs)
    n_d_blocks = math.ceil(num_tokens / d_bs)
    p_ids = [1 + i for i in range(n_p_blocks)]
    d_ids = [2 + i for i in range(n_d_blocks)]

    p_workers, p_caches_list, p_raws = [], [], []
    for pr in range(p_tp):
        pw, pc, pr_raw, p_cfg = _make_padded_pull_side(
            "P",
            _specs(p_bs, p_tp),
            block_size=p_bs,
            num_blocks=n_p_blocks + 3,
            layout=layout,
            tp_rank=pr,
            tp_size=p_tp,
            fill_byte=0xA5,
        )
        p_heads = total_heads // p_tp
        for layer_idx, (name, cache) in enumerate(pc.items()):
            bv = _raw_u8_view(pc, name, cache)
            for pos, bid in enumerate(p_ids):
                for h in range(p_heads):
                    gh = pr * p_heads + h
                    for t in range(p_bs):
                        gtok = pos * p_bs + t
                        bv[bid, h, t, :] = (
                            (layer_idx * 53 + gh * 31 + gtok * 7 + 11) % 150
                        ) + 1
        p_workers.append(pw)
        p_caches_list.append(pc)
        p_raws.append(pr_raw)

    d_rank = d_tp - 1
    d_specs = _specs(d_bs, d_tp)
    dw, d_caches, d_raw, d_cfg = _make_padded_pull_side(
        "D",
        d_specs,
        block_size=d_bs,
        num_blocks=n_d_blocks + 4,
        layout=layout,
        tp_rank=d_rank,
        tp_size=d_tp,
        fill_byte=0xCC,
    )
    dw._remote_agents["P"] = {
        (0, pr): dw.add_remote_agent(
            msgspec.msgpack.Decoder(NixlAgentMetadata).decode(
                pw.xfer_handshake_metadata.agent_metadata_bytes
            ),
            remote_tp_rank=pr,
            remote_tp_size=p_tp,
        )
        for pr, pw in enumerate(p_workers)
    }

    metadata = NixlConnectorMetadata()
    metadata.add_new_req_to_recv(
        request_id="req",
        local_block_ids=(d_ids,),
        kv_transfer_params={
            "remote_block_ids": [p_ids],
            "remote_engine_id": "P",
            "remote_request_id": "p-req",
            "remote_host": "127.0.0.1",
            "remote_port": 5557,
            "remote_num_tokens": num_tokens,
            "tp_size": p_tp,
        },
        awaiting_kvs=True,
    )
    dw.start_load_kv(metadata)
    _run_recorded_copies(dw.nixl_wrapper)
    _, recved = dw.get_finished()
    assert recved == {"req"}

    d_heads = total_heads // d_tp
    for layer_idx, (name, cache) in enumerate(d_caches.items()):
        bv = _raw_u8_view(d_caches, name, cache)
        assert not bool((bv[d_ids] == 0xA5).any().item()), (
            f"{name}: P trailing padding leaked into D"
        )
        for pos, bid in enumerate(d_ids):
            for h in range(d_heads):
                gh = d_rank * d_heads + h
                for t in range(d_bs):
                    gtok = pos * d_bs + t
                    if gtok < n_p_blocks * p_bs:
                        expected = (
                            (layer_idx * 53 + gh * 31 + gtok * 7 + 11) % 150
                        ) + 1
                    else:
                        expected = 0
                    assert bool((bv[bid, h, t, :] == expected).all().item()), (
                        f"{name} bid={bid} h={h} t={t}: expected {expected}"
                    )
    assert _padding_slices_intact(d_caches, d_cfg.num_blocks, d_specs, 0xCC)
    # Keep p_raws alive until after _run_recorded_copies completes.
    assert len(p_raws) == p_tp and ratio >= 2


@pytest.mark.cpu_test
@pytest.mark.parametrize("layout_name", ["LBHNC", "LBNHC", "BLHNC", "BLNHC"])
def test_pull_padded_mla_alignment_hetero_block_size(layout_name):
    """Row-wise alignment-padded MLAAttentionSpec fixtures (alignment=576/512)
    must transfer bit-exactly across P_bs=64 -> D_bs=128 in all layouts.

    Note: this validates contiguous row-wise padded pages; planar per-page
    [data | scale] layouts (such as DeepSeek-V4 fp8_ds_mla) additionally
    require plane-aware repacking outside this stride fix.
    """
    layout = KVCacheLayout[layout_name]
    p_bs, d_bs, num_tokens = 64, 128, 150  # 3 P blocks -> 2 D blocks (partial tail)

    def _aligned_mla_specs(bs: int) -> dict[str, AttentionSpec]:
        return {
            # padded_D // 2 != padded_P (19008 vs 37440)
            "attn": MLAAttentionSpec(
                block_size=bs,
                num_kv_heads=1,
                max_tp_shards=1,
                head_size=512,
                dtype=torch.uint8,
                tokens_per_state=2,
                state_content_bytes=584,
                alignment=576,
            ),
            # padded_D // 2 == padded_P (37440 vs 74880)
            "swa_cache": MLAAttentionSpec(
                block_size=bs,
                num_kv_heads=1,
                max_tp_shards=1,
                head_size=512,
                dtype=torch.uint8,
                state_content_bytes=584,
                alignment=576,
            ),
            # Plain uint8 indexer with alignment=512 (padded_D // 2 == padded_P)
            "indexer.k_cache": MLAAttentionSpec(
                block_size=bs,
                num_kv_heads=1,
                max_tp_shards=1,
                head_size=132,
                dtype=torch.uint8,
                alignment=512,
            ),
        }

    p_ids = [1, 3, 5]
    d_ids = [2, 4]
    p_specs = _aligned_mla_specs(p_bs)
    d_specs = _aligned_mla_specs(d_bs)
    pw, p_caches, p_raw, p_cfg = _make_padded_pull_side(
        "P", p_specs, block_size=p_bs, num_blocks=7, layout=layout, fill_byte=0xA5
    )
    for layer_idx, (name, cache) in enumerate(p_caches.items()):
        bv = _raw_u8_view(p_caches, name, cache)
        states_per_p = cache.shape[2]
        for pos, bid in enumerate(p_ids):
            for s in range(states_per_p):
                gs = pos * states_per_p + s
                bv[bid, 0, s, :] = ((layer_idx * 41 + gs * 5 + 9) % 150) + 1

    dw, d_caches, d_raw, d_cfg = _make_padded_pull_side(
        "D", d_specs, block_size=d_bs, num_blocks=6, layout=layout, fill_byte=0xCC
    )
    dw._remote_agents["P"] = {
        (0, 0): dw.add_remote_agent(
            msgspec.msgpack.Decoder(NixlAgentMetadata).decode(
                pw.xfer_handshake_metadata.agent_metadata_bytes
            ),
            remote_tp_rank=0,
            remote_tp_size=1,
        )
    }

    metadata = NixlConnectorMetadata()
    metadata.add_new_req_to_recv(
        request_id="req",
        local_block_ids=(d_ids,),
        kv_transfer_params={
            "remote_block_ids": [p_ids],
            "remote_engine_id": "P",
            "remote_request_id": "p-req",
            "remote_host": "127.0.0.1",
            "remote_port": 5557,
            "remote_num_tokens": num_tokens,
            "tp_size": 1,
        },
        awaiting_kvs=True,
    )
    dw.start_load_kv(metadata)
    _run_recorded_copies(dw.nixl_wrapper)
    _, recved = dw.get_finished()
    assert recved == {"req"}

    for layer_idx, (name, cache) in enumerate(d_caches.items()):
        bv = _raw_u8_view(d_caches, name, cache)
        states_per_d = cache.shape[2]
        states_per_p = p_caches[name].shape[2]
        covered_states = len(p_ids) * states_per_p
        assert not bool((bv[d_ids] == 0xA5).any().item()), name
        for pos, bid in enumerate(d_ids):
            for s in range(states_per_d):
                gs = pos * states_per_d + s
                expected = (
                    ((layer_idx * 41 + gs * 5 + 9) % 150) + 1
                    if gs < covered_states
                    else 0
                )
                assert bool((bv[bid, 0, s, :] == expected).all().item()), (
                    f"{name} bid={bid} s={s}: expected {expected}"
                )
    assert _padding_slices_intact(d_caches, d_cfg.num_blocks, d_specs, 0xCC)
    assert len(p_raw) > 0


@pytest.mark.cpu_test
def test_pull_padded_attention_hetero_block_size_with_layout_permute():
    """P(LBHNC, bs=16, padded) -> D(LBNHC, bs=32, padded) with
    enable_permute_local_kv=True must preserve exact KV and leave D padding
    untouched."""
    p_bs, d_bs, heads, head_size = 16, 32, 4, 64
    p_spec = AttentionSpec(
        block_size=p_bs,
        num_kv_heads=heads,
        head_size=head_size,
        dtype=torch.bfloat16,
        page_size_padded=(heads + 1) * p_bs * 2 * head_size * 2,
    )
    d_spec = AttentionSpec(
        block_size=d_bs,
        num_kv_heads=heads,
        head_size=head_size,
        dtype=torch.bfloat16,
        page_size_padded=(heads + 1) * d_bs * 2 * head_size * 2,
    )
    pw, p_caches, p_raw, p_cfg = _make_padded_pull_side(
        "P",
        {"layer0": p_spec},
        block_size=p_bs,
        num_blocks=5,
        layout=KVCacheLayout.LBHNC,
        fill_byte=0xA5,
    )
    p_bv = _raw_u8_view(p_caches, "layer0", p_caches["layer0"])
    for pos, bid in enumerate([1, 2]):
        for h in range(heads):
            for t in range(p_bs):
                p_bv[bid, h, t, :] = ((h * 29 + (pos * p_bs + t) * 5 + 7) % 150) + 1

    dw, d_caches, d_raw, d_cfg = _make_padded_pull_side(
        "D",
        {"layer0": d_spec},
        block_size=d_bs,
        num_blocks=4,
        layout=KVCacheLayout.LBNHC,
        enable_permute_local_kv=True,
        fill_byte=0xCC,
    )
    dw._remote_agents["P"] = {
        (0, 0): dw.add_remote_agent(
            msgspec.msgpack.Decoder(NixlAgentMetadata).decode(
                pw.xfer_handshake_metadata.agent_metadata_bytes
            ),
            remote_tp_rank=0,
            remote_tp_size=1,
        )
    }
    metadata = NixlConnectorMetadata()
    metadata.add_new_req_to_recv(
        request_id="req",
        local_block_ids=([2],),
        kv_transfer_params={
            "remote_block_ids": [[1, 2]],
            "remote_engine_id": "P",
            "remote_request_id": "p-req",
            "remote_host": "127.0.0.1",
            "remote_port": 5557,
            "remote_num_tokens": 32,
            "tp_size": 1,
        },
        awaiting_kvs=True,
    )
    dw.start_load_kv(metadata)
    _run_recorded_copies(dw.nixl_wrapper)
    _, recved = dw.get_finished()
    assert recved == {"req"}

    d_bv = _raw_u8_view(d_caches, "layer0", d_caches["layer0"])
    for h in range(heads):
        for t in range(d_bs):
            expected = ((h * 29 + t * 5 + 7) % 150) + 1
            assert bool((d_bv[2, h, t, :] == expected).all().item())
    assert _padding_slices_intact(d_caches, d_cfg.num_blocks, {"layer0": d_spec}, 0xCC)
    assert len(p_raw) > 0


@pytest.mark.cpu_test
def test_pull_padded_equal_bs_keeps_whole_page_and_unpadded_hetero_collapses():
    """Guard regressions: equal-block-size padded BLHNC still transfers whole
    pages (preserving layer coalescing), and unpadded hetero block-size LBHNC
    still collapses into a single strided descriptor."""
    # 1. Equal block size, padded BLHNC -> whole page transferred per layer,
    #    coalesced into a single range across adjacent layers.
    p_bs = 16
    padded_spec = AttentionSpec(
        block_size=p_bs,
        num_kv_heads=4,
        head_size=64,
        dtype=torch.bfloat16,
        page_size_padded=5 * p_bs * 2 * 64 * 2,
    )
    pw, _, _, _ = _make_padded_pull_side(
        "P",
        {"layer0": padded_spec, "layer1": padded_spec},
        block_size=p_bs,
        num_blocks=4,
        layout=KVCacheLayout.BLHNC,
    )
    dw, _, _, _ = _make_padded_pull_side(
        "D",
        {"layer0": padded_spec, "layer1": padded_spec},
        block_size=p_bs,
        num_blocks=4,
        layout=KVCacheLayout.BLHNC,
    )
    dw.add_remote_agent(
        msgspec.msgpack.Decoder(NixlAgentMetadata).decode(
            pw.xfer_handshake_metadata.agent_metadata_bytes
        )
    )
    stage = remote_stage(dw, "P")
    assert stage.byte_ranges == [
        {0: [(0, 0, padded_spec.page_size_bytes)]},
        {0: [(0, 0, padded_spec.page_size_bytes)]},
    ]

    # 2. Unpadded hetero block size (16 -> 32) in LBHNC -> collapses to 1 desc.
    unpadded_p = AttentionSpec(
        block_size=16, num_kv_heads=4, head_size=64, dtype=torch.bfloat16
    )
    unpadded_d = AttentionSpec(
        block_size=32, num_kv_heads=4, head_size=64, dtype=torch.bfloat16
    )
    descs, _, _ = bw.NixlBaseConnectorWorker._byte_range_descs(
        [(0, 0, unpadded_p.page_size_bytes, 2)],
        [(0x1000, unpadded_d.page_size_bytes, unpadded_d.page_size_bytes, 4)],
        0,
    )
    assert len(descs) == 1
    assert int(descs[0, 3]) == unpadded_p.page_size_bytes
    assert int(descs[0, 4]) == 8


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("p_padded", "d_padded", "layout"),
    [
        pytest.param(True, False, KVCacheLayout.LBHNC, id="p-only-padded-LBHNC"),
        pytest.param(False, True, KVCacheLayout.BLHNC, id="d-only-padded-BLHNC"),
    ],
)
def test_pull_asymmetric_padded_attention_hetero_block_size(
    p_padded: bool,
    d_padded: bool,
    layout: KVCacheLayout,
):
    """Asymmetric padding (only P padded or only D padded) with ratio=2 must
    transfer exact live tokens, leak no P padding (0xA5), and leave D padding
    (0xCC) untouched."""
    p_bs, d_bs, heads, head_size = 16, 32, 4, 64
    p_spec = AttentionSpec(
        block_size=p_bs,
        num_kv_heads=heads,
        head_size=head_size,
        dtype=torch.bfloat16,
        page_size_padded=(heads + 1) * p_bs * 2 * head_size * 2 if p_padded else None,
    )
    d_spec = AttentionSpec(
        block_size=d_bs,
        num_kv_heads=heads,
        head_size=head_size,
        dtype=torch.bfloat16,
        page_size_padded=(heads + 1) * d_bs * 2 * head_size * 2 if d_padded else None,
    )
    pw, p_caches, p_raw, _ = _make_padded_pull_side(
        "P",
        {"layer0": p_spec},
        block_size=p_bs,
        num_blocks=5,
        layout=layout,
        fill_byte=0xA5,
    )
    p_bv = _raw_u8_view(p_caches, "layer0", p_caches["layer0"])
    for pos, bid in enumerate([1, 2]):
        for h in range(heads):
            for t in range(p_bs):
                p_bv[bid, h, t, :] = ((h * 31 + (pos * p_bs + t) * 7 + 5) % 150) + 1

    dw, d_caches, _, d_cfg = _make_padded_pull_side(
        "D",
        {"layer0": d_spec},
        block_size=d_bs,
        num_blocks=4,
        layout=layout,
        fill_byte=0xCC,
    )
    dw._remote_agents["P"] = {
        (0, 0): dw.add_remote_agent(
            msgspec.msgpack.Decoder(NixlAgentMetadata).decode(
                pw.xfer_handshake_metadata.agent_metadata_bytes
            ),
            remote_tp_rank=0,
            remote_tp_size=1,
        )
    }
    metadata = NixlConnectorMetadata()
    metadata.add_new_req_to_recv(
        request_id="req",
        local_block_ids=([2],),
        kv_transfer_params={
            "remote_block_ids": [[1, 2]],
            "remote_engine_id": "P",
            "remote_request_id": "p-req",
            "remote_host": "127.0.0.1",
            "remote_port": 5557,
            "remote_num_tokens": 32,
            "tp_size": 1,
        },
        awaiting_kvs=True,
    )
    dw.start_load_kv(metadata)
    _run_recorded_copies(dw.nixl_wrapper)
    _, recved = dw.get_finished()
    assert recved == {"req"}

    d_bv = _raw_u8_view(d_caches, "layer0", d_caches["layer0"])
    assert not bool((d_bv[2] == 0xA5).any().item())
    for h in range(heads):
        for t in range(d_bs):
            expected = ((h * 31 + t * 7 + 5) % 150) + 1
            assert bool((d_bv[2, h, t, :] == expected).all().item())
    if d_padded:
        assert _padding_slices_intact(
            d_caches, d_cfg.num_blocks, {"layer0": d_spec}, 0xCC
        )
    assert len(p_raw) > 0
