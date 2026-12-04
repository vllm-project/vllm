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

PP lifecycle tests also check request-level block retention until every P
worker completes or expires, and D-side retention while sibling READs drain.
"""

import contextlib
import dataclasses
import math
from collections import defaultdict
from dataclasses import dataclass
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import msgspec
import numpy as np
import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_kv_cache_group,
    make_kv_cache_group_from_specs,
)
from vllm.config import ParallelConfig, set_current_vllm_config
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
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
from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache
from vllm.models.kimi_k3.common.dsa_cache import KimiK3IndexerBackend
from vllm.v1.attention.backend import MultipleOf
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
    create_kv_cache_views,
)
from vllm.v1.request import RequestStatus

from .utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    expand_strided_descs,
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
    worker_cls=NixlPushConnectorWorker,
):
    """Register real strided views; only NIXL and distributed runtime are fake."""
    block_size = 16
    raw = torch.zeros(num_blocks * block_stride, dtype=torch.int8)
    tensors, groups, caches = [], [], {}
    for name, (offset, page_size) in layouts.items():
        spec = MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=page_size // block_size,
            dtype=torch.uint8,
            cache_role=SparseCacheRole.INDEXER
            if name == indexer_layer
            else SparseCacheRole.SPARSE,
        )
        tensor = KVCacheTensor(
            size=raw.nbytes,
            layers=[name],
            layer_stride=page_size,
            block_stride=block_stride,
            offset=offset,
        )
        tensors.append(tensor)
        groups.append(make_kv_cache_group([name], spec))
        (caches[name],) = create_kv_cache_views(
            raw, spec, num_blocks, KVCacheLayout.BLHNC, tensor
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
            KVCacheConfig(num_blocks, tensors, groups),
        )
        worker.use_mla = True
        worker.register_kv_caches(caches)
    return worker, raw


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "worker_cls", [NixlPullConnectorWorker, NixlPushConnectorWorker]
)
@pytest.mark.parametrize("num_layers", [1, 2])
def test_packed_mla_pp1_transfers_whole_rows(num_layers, worker_cls):
    # BLHNC packs every layer's page of a block in one row: register the row
    # once so a block is one descriptor, not one per layer.
    layouts = {f"L{i}": (i * 128, 128) for i in range(num_layers)}
    stride = num_layers * 128
    worker, raw = _make_packed_mla_view_worker(layouts, stride, worker_cls=worker_cls)
    assert worker.num_regions == 1
    assert worker.num_descs == 4
    assert worker._registered_descs == [[(raw.data_ptr(), raw.nbytes, 0, "")]]
    # One packed region -> one run of 4 whole rows.
    assert worker.src_blocks_data.tolist() == [[raw.data_ptr(), stride, 0, stride, 4]]
    assert worker.region_members == [list(layouts)]
    metadata = msgspec.msgpack.decode(
        worker.xfer_handshake_metadata.agent_metadata_bytes, type=NixlAgentMetadata
    )
    assert metadata.packed_member_layouts == layouts


@pytest.mark.cpu_test
def test_per_layer_peer_addresses_pages_inside_packed_rows():
    # E.g. a HiSparse decoder reading a BLHNC prefiller's whole-row region.
    remote, raw = _make_packed_mla_view_worker({"L0": (64, 128)}, 192)
    metadata = msgspec.msgpack.decode(
        remote.xfer_handshake_metadata.agent_metadata_bytes, type=NixlAgentMetadata
    )
    assert metadata.block_lens == [192]
    bw.NixlBaseConnectorWorker._expand_remote_packed_rows(metadata)
    assert metadata.kv_caches_base_addr == [raw.data_ptr() + 64]
    assert metadata.block_lens == [128]
    assert metadata.block_strides == [192]
    assert metadata.region_names == ["L0"]
    assert metadata.region_members == [["L0"]]
    assert metadata.packed_member_layouts == {}


@pytest.mark.cpu_test
def test_packed_rows_reject_a_peer_packing_rows_differently():
    producer, _ = _make_packed_mla_view_worker({"L0": (0, 128), "L1": (128, 64)}, 192)
    consumer, _ = _make_packed_mla_view_worker({"L0": (64, 128), "L1": (0, 64)}, 192)
    metadata = msgspec.msgpack.decode(
        producer.xfer_handshake_metadata.agent_metadata_bytes, type=NixlAgentMetadata
    )
    metadata.engine_id = "remote"
    with pytest.raises(RuntimeError, match="Packed KV block rows differ"):
        consumer.add_remote_agent(metadata)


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
def test_compatibility_hash_ignores_indexer_backends(worker_cls):
    """GLM-5.x builds an indexer on some layers only, so a PP stage starting
    on a layer without one lists the sparse MLA backend first, or holds no
    indexer at all, while its PP=1 peer starts with the indexer. All must
    hash alike."""
    indexer = DeepseekV32IndexerBackend
    cases = [
        ({"IDX": (0, 64), "L0": (64, 128)}, (indexer, "FLASHMLA_SPARSE")),
        ({"L0": (0, 128), "IDX": (128, 64)}, ("FLASHMLA_SPARSE", indexer)),
        ({"L0": (0, 128)}, ("FLASHMLA_SPARSE",)),
    ]
    hashes = {
        _make_packed_mla_view_worker(
            layouts,
            192,
            backend_names=backends,
            indexer_layer="IDX",
            worker_cls=worker_cls,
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
    assert producer.num_descs == 3 * p_num_blocks
    # Each decoder TP rank receives the complete MLA page, without head slicing.
    for rank in (0, 1):
        metadata = msgspec.msgpack.decode(
            consumer.xfer_handshake_metadata.agent_metadata_bytes,
            type=NixlAgentMetadata,
        )
        producer.add_remote_agent(metadata, remote_tp_rank=rank, remote_tp_size=2)
        assert metadata.region_num_blocks == [d_num_blocks] * 3
        assert metadata.region_names == ["L2", "L2.swa", "L3"]
        stage = producer._single_remote_stage(consumer.engine_id)
        pairs = stage.pairs
        local_ids = producer._compute_desc_ids(
            [[1], [2], [3]],
            producer.num_blocks,
            None,
            1,
            region_num_blocks=producer.region_num_blocks,
            pairs=(pairs.local, pairs.group),
        )
        local_descs = expand_strided_descs(producer.src_blocks_data)
        assert local_descs[local_ids].tolist() == [
            [p_raw.data_ptr() + 192, 128, 0],
            [p_raw.data_ptr() + 2 * 192, 64, 0],
            [p_raw.data_ptr() + 128 + 3 * 192, 64, 0],
        ]
        remote_ids = producer._compute_desc_ids(
            [[3], [1], [2]],
            metadata.num_blocks,
            None,
            1,
            region_num_blocks=stage.region_num_blocks,
            pairs=(pairs.remote, pairs.group),
        )
        handle = stage.xfer_side_handles[rank]
        remote_descs = producer.nixl_wrapper.dlists[handle]
        assert len(remote_descs) == 3 * d_num_blocks
        assert remote_descs[remote_ids].tolist() == [
            [d_raw.data_ptr() + 128 + 3 * 256, 128, 0],
            [d_raw.data_ptr() + 256, 64, 0],
            [d_raw.data_ptr() + 64 + 2 * 256, 64, 0],
        ]


@pytest.mark.cpu_test
def test_local_descriptors_follow_each_region_pool_capacity():
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )

    worker = object.__new__(NixlConnectorWorker)
    worker.transfer_topo = MagicMock()
    worker.device_id = 0
    worker.block_len_per_layer = [16, 16]
    worker.block_stride_per_layer = [16, 16]
    worker.region_num_blocks = [2, 3]

    descriptors = worker._build_fa_local([100, 1000], block_size_ratio=1)

    # One (addr, len, dev, stride, count) run per region, sized to its pool.
    assert descriptors.tolist() == [[100, 16, 0, 16, 2], [1000, 16, 0, 16, 3]]


def _register_overlaid_mla_worker(
    *, push_pp: bool = False, tail_bytes: int = 0, page_covers_view: bool = True
):
    """Register two MLA layers overlaid on one allocation.

    `tail_bytes` leaves spare bytes past the last block, the way an allocation
    rounded up to a page boundary does. Clearing `page_covers_view` narrows
    each layer's view below its page, leaving the block interior non-contiguous.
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
    view_size = page_size if page_covers_view else page_size - 8
    allocation = torch.zeros(num_blocks * block_stride + tail_bytes, dtype=torch.uint8)
    backing = allocation[: num_blocks * block_stride].view(num_blocks, block_stride)
    caches = {
        "layer.0": backing[:, :view_size],
        "layer.1": backing[:, :view_size],
    }
    groups = [make_kv_cache_group([layer_name], spec) for layer_name in caches]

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
    worker._desc_is_dram_by_block_size = {}
    worker._desc_pos_by_block_size = {}
    worker._dram_src_handles_by_block_size = {}
    worker.src_xfer_handles_by_block_size = {}
    worker.kv_caches_base_addr = defaultdict(dict)
    worker._mamba_ssm_size = (0, 0)
    worker.kv_cache_layout = "LBNHC"
    worker.host_buffer_kv_cache_layout = "LBNHC"
    worker._physical_blocks_per_logical_kv_block = 1
    worker._logical_num_blocks = num_blocks
    worker.region_mem_types = []
    worker.region_group_ids = []
    worker._mixed_mem_types = False
    worker.region_names = []
    worker.region_num_blocks = []
    worker._region_is_mla = []
    worker._head_sharded_draft_kv_heads = None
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
    worker.kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=allocation.nbytes,
                layers=[name],
                layer_stride=page_size,
                block_stride=block_stride,
            )
            for name in caches
        ],
        kv_cache_groups=groups,
    )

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
def test_overlaid_transfer_groups_share_region_geometry(push_pp):
    """Groups overlaid on one allocation share its transfer region."""
    import msgspec

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlAgentMetadata,
    )

    registered = _register_overlaid_mla_worker(push_pp=push_pp)
    worker = registered.worker
    allocation = registered.allocation
    num_blocks = registered.num_blocks
    block_stride = registered.block_stride

    assert worker.region_group_ids == [-1]
    assert worker.block_stride_per_layer == [block_stride]
    assert worker.nixl_wrapper.registered[0][0] == [
        (allocation.data_ptr(), allocation.nbytes, 0, "")
    ]
    expected_addrs = [
        allocation.data_ptr() + block * block_stride for block in range(num_blocks)
    ]
    # One descriptor list per region, whichever layers share it.
    local_descs = expand_strided_descs(worker.src_blocks_data)
    assert local_descs[:, 0].tolist() == expected_addrs
    assert worker.num_descs == num_blocks
    assert worker.region_num_blocks == [num_blocks]

    metadata = msgspec.msgpack.decode(
        worker.xfer_handshake_metadata.agent_metadata_bytes,
        type=NixlAgentMetadata,
    )
    assert metadata.region_group_ids == [-1]
    assert metadata.region_num_blocks == [num_blocks]
    assert metadata.region_members == [["layer.0", "layer.1"]]
    assert worker._block_ids_by_region(([0], [2]), worker.region_group_ids) == [[0, 2]]


def _descriptor_geometry(registered) -> dict:
    """The geometry handed to NIXL, addressed relative to the allocation."""
    worker = registered.worker
    base = registered.allocation.data_ptr()
    descs = expand_strided_descs(worker.src_blocks_data)
    return {
        "block_len_per_layer": list(worker.block_len_per_layer),
        "block_stride_per_layer": list(worker.block_stride_per_layer),
        "desc_offsets": [addr - base for addr in descs[:, 0].tolist()],
        "desc_lens": descs[:, 1].tolist(),
    }


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "page_covers_view", [True, False], ids=["dense-page", "narrow-view"]
)
def test_registration_ignores_a_sub_block_padding_tail(page_covers_view):
    """A tail shorter than one block must not move a single descriptor.

    An allocation rounded up to a page boundary keeps a few spare bytes past the
    last block, which cannot hold another block. The narrow view is the branch
    DeepSeek-V4-Flash's sliding-window cache lands in.
    """
    unpadded = _register_overlaid_mla_worker(page_covers_view=page_covers_view)
    # More spare bytes than blocks, so dividing the padded length by the block
    # count overshoots the stride and would shift every descriptor.
    padded = _register_overlaid_mla_worker(
        tail_bytes=2 * unpadded.num_blocks, page_covers_view=page_covers_view
    )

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
    mamba=True,
) -> _MlaHybridWorkerFixture:
    """Build a real worker (pull by default) with a hybrid MLA + 2xKDA HMA
    layout, or a pure MLA one without `mamba`.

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
        MambaSpec,
        MLAAttentionSpec,
    )

    mla_spec = MLAAttentionSpec(
        block_size=local_block_size,
        num_kv_heads=1,
        head_size=6,
        dtype=torch.float16,
    )
    unified_page = mla_spec.page_size_bytes
    kda_spec = MambaSpec(
        block_size=local_block_size,
        shapes=((8, 3), (1, 4, 4)),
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
        if mamba or prefix == "mla"
    }
    kv_cache_config = KVCacheConfig(
        num_blocks=num_logical_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=len(names) * layer_stride,
                layers=names,
                layer_stride=layer_stride,
                block_stride=unified_page,
            )
            for names in layer_names.values()
        ],
        kv_cache_groups=[
            make_kv_cache_group(names, mla_spec if prefix == "mla" else kda_spec)
            for prefix, names in layer_names.items()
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
            vllm_config, "local-engine", kv_cache_config
        )
        worker.use_mla = True

        # Attention caches are kernel-block granular on dim 0, as the
        # receive post-process assumes.
        ppl = local_block_size // kernel_block_size
        tensors = [
            torch.zeros(
                num_logical_blocks * ppl, unified_page // ppl, dtype=torch.uint8
            )
            for _ in range(num_tensors)
        ]
        # MLA caches are [B, 1, N, C] on device, tokens on dim 2.
        mla_views = [t.view(t.shape[0], 1, kernel_block_size, -1) for t in tensors]
        worker.register_kv_caches(
            {
                name: (mla_views if prefix == "mla" else tensors)[
                    int(name.rsplit(".", 1)[1])
                ]
                for prefix, names in layer_names.items()
                for name in names
            }
        )
    # Keep tensors alive alongside the worker; flat views for byte checks.
    return _MlaHybridWorkerFixture(
        worker, [t.view(-1) for t in tensors], tensors, unified_page
    )


def _own_region_pairs(worker) -> bw._RegionPairs:
    """How a worker pairs its regions with an identical peer's."""
    metadata = msgspec.msgpack.decode(
        worker.xfer_handshake_metadata.agent_metadata_bytes, type=NixlAgentMetadata
    )
    return worker._pair_regions(metadata)


def _own_pairs(worker) -> tuple[list[int], list[int]]:
    """The (regions, groups) a worker reads when paired with an identical peer."""
    pairs = _own_region_pairs(worker)
    return pairs.local, pairs.group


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
    num_regions = 3 if kda_only_tensor else 2
    assert worker.num_regions == num_regions

    desc_ids = worker._compute_desc_ids(
        block_ids=([1], [2], [3]),
        dst_num_blocks=4,
        block_size_ratio=None,
        physical_blocks_per_logical=1,
        pairs=_own_pairs(worker),
    )

    # 4 blocks per region; each SSM layer has 3 conv + 1 temporal regions.
    num_fa_descs = 4 * num_regions

    def ssm_descs(block, num_layers):
        return [num_fa_descs + 4 * r + block for r in range(4 * num_layers)]

    assert desc_ids.tolist() == [
        1,
        5,
        *ssm_descs(2, num_layers=num_regions),
        *ssm_descs(3, num_layers=2),
    ]
    # NIXL takes int32 ids without a conversion copy.
    assert desc_ids.dtype == np.int32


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
        worker = NixlConnectorWorker(vllm_config, "local-engine", kv_cache_config)
        worker.shutdown()


# Padded page bytes per token: 4 heads x 64 x K/V x bf16 = 1024, plus a pad.
_PADDED_ROW_PAGE_FACTOR = 1152


def _register_kernel_rows_worker(layer, layout, transfer_block_size):
    """Register views whose kernel rows are the manager block, while NIXL picks
    `transfer_block_size` (e.g. for a drafter in another group)."""
    spec = layer.spec if isinstance(layer, KVCacheLayerConfig) else layer
    num_blocks, layer_names = 3, ["layer.0", "layer.1"]
    layer_stride = num_blocks * spec.page_size_bytes
    tensor = KVCacheTensor(
        size=len(layer_names) * layer_stride,
        layers=layer_names,
        layer_stride=layer_stride,
        block_stride=spec.page_size_bytes,
    )
    caches = create_kv_cache_views(
        torch.zeros(tensor.size, dtype=torch.int8), spec, num_blocks, layout, tensor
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
            vllm_config,
            "local-engine",
            KVCacheConfig(
                num_blocks, [tensor], [make_kv_cache_group(layer_names, layer)]
            ),
        )
        worker.use_mla = isinstance(spec, MLAAttentionSpec)
        worker.register_kv_caches(dict(zip(layer_names, caches)))
    return worker, caches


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
    page = caches[0].stride(0) * caches[0].element_size() // split
    assert worker.block_size == transfer_block_size
    assert worker.num_blocks == caches[0].shape[0] * split
    assert worker._splits_padded_kernel_rows == (
        getattr(make_layer(kernel_block_size), "page_size_padded", None) is not None
    )
    expected_descs = [
        [cache.data_ptr() + block * page, page, 0]
        for cache in caches
        for block in range(worker.num_blocks)
    ]
    np.testing.assert_array_equal(
        expand_strided_descs(worker.src_blocks_data),
        np.asarray(expected_descs, dtype=np.uint64),
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize("peer", [{"remote_tp_size": 2}, {"remote_dcp_size": 2}])
def test_padded_kernel_rows_reject_a_peer_with_another_row_layout(peer):
    """Pages of a padded row cut through tokens, so a peer whose row holds
    other heads (TP) or tokens (DCP) would receive the wrong KV."""
    spec = AttentionSpec(
        block_size=128,
        num_kv_heads=4,
        head_size=64,
        dtype=torch.bfloat16,
        page_size_padded=_PADDED_ROW_PAGE_FACTOR * 128,
    )
    worker, _ = _register_kernel_rows_worker(spec, KVCacheLayout.LBNHC, 64)
    meta = msgspec.msgpack.decode(
        worker.xfer_handshake_metadata.agent_metadata_bytes, type=NixlAgentMetadata
    )
    meta = dataclasses.replace(meta, engine_id="remote-engine")
    with pytest.raises(NotImplementedError, match="ending in padding"):
        worker.add_remote_agent(meta, remote_tp_rank=0, **peer)


# Kimi K3 with a FLASH_ATTN DSpark draft, scaled down: the MLA target takes
# 4-token kernel blocks, the draft keeps one 16-token row per block (2 heads x
# 5 B, token-major), padded from 160 B to the shared 192 B page.
_ROW_BLOCK, _ROW_KERNEL_BLOCK, _ROW_PAGE = 16, 4, 192
_ROW_DRAFT_HEADS, _ROW_DRAFT_WIDTH = 2, 5


def _whole_row_draft_worker(
    engine_id, num_blocks=6, *, layers=("target", "draft"), pp_stage=None
):
    """Worker holding `layers`; `pp_stage=(pp_rank, pp_size)` makes it that
    prefill PP stage, which keeps both groups but only its own layers."""
    from vllm.config import set_current_vllm_config
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )

    ratio = _ROW_BLOCK // _ROW_KERNEL_BLOCK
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
    raw = {
        name: torch.zeros(num_blocks * _ROW_PAGE, dtype=torch.uint8) for name in layers
    }
    views = {
        "target": lambda t: t.view(num_blocks * ratio, 1, _ROW_KERNEL_BLOCK, -1),
        "draft": lambda t: t.as_strided(
            (num_blocks, _ROW_DRAFT_HEADS, _ROW_BLOCK, _ROW_DRAFT_WIDTH),
            (_ROW_PAGE, _ROW_DRAFT_WIDTH, _ROW_DRAFT_HEADS * _ROW_DRAFT_WIDTH, 1),
        ),
    }
    caches = {name: views[name](t) for name, t in raw.items()}
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=t.nbytes,
                layers=[name],
                layer_stride=t.nbytes,
                block_stride=_ROW_PAGE,
            )
            for name, t in raw.items()
        ],
        kv_cache_groups=[
            KVCacheGroup(
                {name: spec} if name in layers else {},
                FullAttentionManager.config(),
                _ROW_BLOCK,
                unprojected_specs=(spec,),
            )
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
        worker.register_kv_caches(caches)
    return worker, raw


@pytest.mark.cpu_test
def test_whole_row_draft_next_to_split_target_pulls_every_row_byte():
    """The draft's rows are registered as kernel-page-sized byte ranges, so
    a pull must still land each row whole, pad included, in both groups."""
    p, p_raw = _whole_row_draft_worker("P")
    d, d_raw = _whole_row_draft_worker("D")
    names = ["target", "draft"]
    p_ids, d_ids = [[1, 2], [3, 4]], [[5, 4], [1, 0]]
    for name, ids in zip(names, p_ids):
        for pos, block in enumerate(ids):
            row = p_raw[name][block * _ROW_PAGE : (block + 1) * _ROW_PAGE]
            row.copy_(_tag(row, name, pos))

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
        req.local_block_ids, d._physical_blocks_per_logical_kv_block
    )
    d._recving_metadata["req"] = req
    d._read_blocks_for_req("req", req)
    _run_recorded_copies(d.nixl_wrapper)

    for name, ids in zip(names, d_ids):
        for pos, block in enumerate(ids):
            row = d_raw[name][block * _ROW_PAGE : (block + 1) * _ROW_PAGE]
            assert torch.equal(row, _tag(row, name, pos)), (name, pos)
            row.zero_()
    assert not any(t.any() for t in d_raw.values()), "bytes outside the rows changed"


@pytest.mark.cpu_test
def test_whole_row_draft_pulls_every_row_byte_from_prefill_pp_stages():
    """PP splits layers and leaves each row's layout alone, so a PP=1 decoder
    reads the target from stage 0 and the whole draft row, pad included, from
    stage 1, which is the only stage that tiles."""
    d, d_raw = _whole_row_draft_worker("decode")
    stages, p_raw = zip(
        *(
            _whole_row_draft_worker("prefill", layers=(name,), pp_stage=(rank, 2))
            for rank, name in enumerate(("target", "draft"))
        )
    )
    assert [s._splits_padded_kernel_rows for s in stages] == [False, True]
    names = ["target", "draft"]
    p_ids, d_ids = [[1, 2], [3, 4]], [[5, 4], [1, 0]]
    for raw, name, ids in zip(p_raw, names, p_ids):
        for pos, block in enumerate(ids):
            row = raw[name][block * _ROW_PAGE : (block + 1) * _ROW_PAGE]
            row.copy_(_tag(row, name, pos))

    _pull_page_pairs(d, stages, tuple(d_ids), p_ids)
    _run_recorded_copies(d.nixl_wrapper)

    for name, ids in zip(names, d_ids):
        for pos, block in enumerate(ids):
            row = d_raw[name][block * _ROW_PAGE : (block + 1) * _ROW_PAGE]
            assert torch.equal(row, _tag(row, name, pos)), (name, pos)
            row.zero_()
    assert not any(t.any() for t in d_raw.values()), "bytes outside the rows changed"


@pytest.mark.cpu_test
def test_head_major_kernel_rows_larger_than_transfer_block_rejected():
    """A head-major row cannot be split into NIXL's smaller blocks."""
    spec = AttentionSpec(
        block_size=128, num_kv_heads=4, head_size=64, dtype=torch.bfloat16
    )
    with pytest.raises(NotImplementedError, match="cannot split"):
        _register_kernel_rows_worker(spec, KVCacheLayout.LBHNC, 64)


def _make_remote_meta(
    worker,
    remote_block_size,
    remote_kernel_block_size,
    remote_num_logical,
    remote_ssm_sizes,
    region_group_ids=None,
    layer_group_ids=None,
):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlAgentMetadata,
    )

    remote_ppl = remote_block_size // remote_kernel_block_size
    # Per-token page bytes are TP-independent for MLA hybrids and must match
    # the local ones for the handshake to pass.
    kernel_page = (
        worker.block_len_per_layer[0] * remote_kernel_block_size // worker.block_size
    )
    region_members = worker.region_members
    num_regions = len(region_members)
    if layer_group_ids is None:
        group_by_layer = worker.kv_cache_config.transfer_group_index_by_layer
        layer_group_ids = {
            name: group_by_layer[name] for names in region_members for name in names
        }
    return NixlAgentMetadata(
        engine_id="remote-engine",
        agent_metadata=b"remote-agent-meta",
        device_id=0,
        kv_caches_base_addr=[0x10_000_000 * (i + 1) for i in range(num_regions)],
        num_blocks=remote_num_logical * remote_ppl,
        block_lens=[kernel_page] * num_regions,
        # Non-interleaved remote: consecutive blocks abut, so stride == page length.
        block_strides=[kernel_page] * num_regions,
        kv_cache_layout=worker.kv_cache_layout,
        block_size=remote_kernel_block_size,
        ssm_sizes=remote_ssm_sizes,
        attn_backend_name=worker.backend_name,
        physical_blocks_per_logical_kv_block=remote_ppl,
        region_members=region_members,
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
    for _, local_handle, local_ids, _, remote_ids in nixl.xfers:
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
        remote_ssm_sizes=(24, 32),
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
        meta.local_block_ids, worker._physical_blocks_per_logical_kv_block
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
        remote_ssm_sizes=(24, 32),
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
        remote_ssm_sizes=worker._mamba_ssm_size,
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
    local_block,
    kernel,
    remote_block,
    num_tokens,
    tp_size=2,
    remote_kernel=None,
    mamba=True,
    cached=0,
):
    """Full pull-path run for one geometry; returns pairing records.

    `remote_kernel` defaults to the local kernel block size; a smaller
    value additionally exercises block_size_ratio > 1. Without `mamba` the
    model is pure MLA, whose local prefix hit of `cached` blocks is not
    pulled.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlConnectorMetadata,
    )

    remote_kernel = remote_kernel or kernel
    # Transfer unit: the remote kernel block when it divides the local one.
    unit = math.gcd(kernel, remote_kernel)
    remote_ppl = remote_block // remote_kernel
    matched = num_tokens - 1 if mamba else num_tokens  # mamba N-1 rule
    n_local = -(-matched // local_block)  # D allocates for the pulled tokens
    n_remote = -(-matched // remote_block)

    fixture = _make_mla_hybrid_worker(
        local_block_size=local_block,
        kernel_block_size=kernel,
        num_logical_blocks=max(2 * n_local + 4, 8),
        mamba=mamba,
    )
    worker = fixture.worker
    # Local KDA state pages are (48, 64) bytes; the remote holds 1/tp_size
    # shards of each.
    meta_r = _make_remote_meta(
        worker,
        remote_block_size=remote_block,
        remote_kernel_block_size=remote_kernel,
        remote_num_logical=max(2 * n_remote + 4, 8),
        remote_ssm_sizes=(48 // tp_size, 64 // tp_size),
    )
    _register_remote_agents(worker, meta_r, tp_size)

    # Sparse ids so neighbors exist between the request's blocks.
    local_attn = [2 * i + 1 for i in range(n_local)]
    remote_attn = [2 * i + 2 for i in range(n_remote)]
    if mamba:
        local_ids: tuple[list[int], ...] = (local_attn, [0], [2 * n_local + 2])
        remote_ids = [remote_attn, [1], [0]]
    else:
        local_ids = (local_attn[cached:],)
        remote_ids = [remote_attn]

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
        meta.local_block_ids, worker._physical_blocks_per_logical_kv_block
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
    desc_page = worker.block_len_per_layer[0] * unit // kernel
    meta_r_num_blocks_bytes = (meta_r.num_blocks // remote_ppl) * remote_unified
    covered_tokens = set()
    for _, lh, lids, rh, rids in nixl.xfers:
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
    needed = set(range(cached * local_block, matched - matched % unit, unit))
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
    for _, lh, lids, _, _ in nixl.xfers:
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
    for b in local_attn[cached:n_excluded]:
        for region, t in enumerate(fixture.tensors):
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
    "local_block,remote_block,mamba",
    [
        (12, 8, True),  # ppl 3 vs 2
        (36, 8, True),  # ppl 9 vs 2 (large ppl asymmetry, scaled)
        (24, 4, True),  # ppl 6 vs 1
        (16, 24, True),  # remote larger than local (D_TP > P_TP direction)
        (16, 24, False),  # pure MLA
    ],
)
@pytest.mark.parametrize("num_tokens", list(range(2, 40)))
def test_hetero_ppl_token_alignment_sweep(local_block, remote_block, num_tokens, mamba):
    """Sweep prompt lengths across block-boundary residues for several
    hetero-ppl geometries; assert neighbor-safety, token alignment, and
    coverage of every transferred kernel block."""
    _run_hetero_case(
        local_block,
        kernel=4,
        remote_block=remote_block,
        num_tokens=num_tokens,
        mamba=mamba,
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
        remote_ssm_sizes=(24, 32),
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
@pytest.mark.parametrize("mamba,cached", [(True, 0), (False, 2)])
def test_hetero_ppl_with_block_size_ratio(num_tokens, mamba, cached):
    """Both hetero regimes at once: kernel blocks differ (local 8 / remote
    4, block_size_ratio=2) *and* physical_blocks_per_logical differs (3 vs
    2). The transfer is clipped at remote sub-block granularity by the
    pairing, so the untransferred tail can span both a partial block and
    whole blocks — the case each of the two former zeroing paths handled
    only half of."""
    _run_hetero_case(
        local_block=24,
        kernel=8,
        remote_block=8,
        remote_kernel=4,
        num_tokens=num_tokens + cached * 24,
        mamba=mamba,
        cached=cached,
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
    """The MLA per-token page is TP-independent, so kernel block lengths
    differing by anything other than the block-size ratio must fail the
    handshake loudly rather than transfer at mismatched geometry."""
    fixture = _make_mla_hybrid_worker(
        local_block_size=12, kernel_block_size=4, num_logical_blocks=8
    )
    worker = fixture.worker
    meta_r = _make_remote_meta(
        worker,
        remote_block_size=8,
        remote_kernel_block_size=4,
        remote_num_logical=12,
        remote_ssm_sizes=(24, 32),
    )
    # Equal kernel block sizes (ratio 1), but a half-sized per-token page.
    meta_r.block_lens = [x // 2 for x in worker.block_len_per_layer]
    with pytest.raises((AssertionError, RuntimeError)):
        worker.add_remote_agent(meta_r, remote_tp_rank=0, remote_tp_size=2)


@pytest.mark.cpu_test
def test_dcp_rejects_different_logical_block_sizes():
    worker = _make_mla_hybrid_worker(
        local_block_size=12, kernel_block_size=4, num_logical_blocks=8, mamba=False
    ).worker
    meta_r = _make_remote_meta(
        worker,
        remote_block_size=8,
        remote_kernel_block_size=4,
        remote_num_logical=12,
        remote_ssm_sizes=(24, 32),
    )
    with pytest.raises(NotImplementedError, match="matching P/D logical block sizes"):
        worker.add_remote_agent(
            meta_r, remote_tp_rank=0, remote_tp_size=2, remote_dcp_size=2
        )


@pytest.mark.cpu_test
def test_dcp_pull_with_block_size_ratio_writes_stay_within_request_blocks():
    """DCP pairs blocks by position, which needs equal logical block sizes
    but not equal kernel blocks: with remote kernel blocks half the local
    ones, every local block is read as remote-sized sub-blocks."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlConnectorMetadata,
    )

    fixture = _make_mla_hybrid_worker(
        local_block_size=8, kernel_block_size=8, num_logical_blocks=8, mamba=False
    )
    worker = fixture.worker
    meta_r = _make_remote_meta(
        worker,
        remote_block_size=8,
        remote_kernel_block_size=4,
        remote_num_logical=8,
        remote_ssm_sizes=(24, 32),
    )
    worker._remote_agents[meta_r.engine_id] = {
        (0, rank): worker.add_remote_agent(
            meta_r, remote_tp_rank=rank, remote_tp_size=2, remote_dcp_size=2
        )
        for rank in range(2)
    }

    local_ids = ([2, 5],)
    metadata = NixlConnectorMetadata()
    metadata.add_new_req_to_recv(
        request_id="req-b",
        local_block_ids=local_ids,
        kv_transfer_params={
            "remote_block_ids": [[1, 4]],
            "remote_engine_id": "remote-engine",
            "remote_request_id": "prefill-req-b",
            "remote_host": "remote-host",
            "remote_port": 1234,
            "tp_size": 2,
            "dcp_size": 2,
        },
        local_num_computed_blocks=(0,),
    )
    meta = metadata.reqs_to_recv["req-b"]
    meta.local_physical_block_ids = worker._logical_to_kernel_block_ids(
        meta.local_block_ids, worker._physical_blocks_per_logical_kv_block
    )
    worker._recving_metadata["req-b"] = meta

    assert isinstance(worker, NixlPullConnectorWorker)
    worker._read_blocks_for_req("req-b", meta)

    _assert_local_writes_within(worker, _owned_byte_ranges(fixture, local_ids))
    assert worker.get_transfer_results().failed_recving == set()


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
    sharded_mamba_spec = MambaSpec(
        block_size=1,
        shapes=((8, 3), (1, 4, 4)),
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
            group(compressor_state_specs, CircularBufferManager),
            make_kv_cache_group(["mamba.sharded"], sharded_mamba_spec),
            make_kv_cache_group(["mamba.ple"], ple_spec),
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
        worker = NixlConnectorWorker(vllm_config, "local-engine", kv_cache_config)
        tensors = [
            torch.zeros((2, stride), dtype=torch.uint8) for stride in block_strides
        ]
        worker.register_kv_caches(
            {
                layer_name: tensors[region_index][
                    :, : (ple_page_size if layer_name == "mamba.ple" else page_size)
                ]
                for region_index, layer_names in enumerate(tensor_regions)
                for layer_name in layer_names
            }
        )
    return worker


@pytest.mark.cpu_test
def test_csa_linear_registration_discovers_shared_regions():
    worker = _make_csa_linear_ple_worker()

    assert worker._ssm_region_indices == [0]
    assert worker._ple_group_index == 3
    assert worker._ple_region_index == 0
    assert worker._region_is_mla == [False, False, True, True]
    assert worker._group_region_indices[1] == [2, 3]


@pytest.mark.cpu_test
def test_csa_linear_scratch_descs_follow_the_pages_they_overlay():
    """The scratch ring is addressed by the regions it actually registered in,
    not by inferring that it must sit on the MLA pages: overlaying the main KV
    pages instead moves its descriptors with it."""
    worker = _make_csa_linear_ple_worker(scratch_aliases="main_kv")

    # Same MLA regions as before, but the ring now lives in the non-MLA ones.
    assert worker._region_is_mla == [False, False, True, True]
    assert worker._group_region_indices[1] == [0, 1]

    desc_ids = worker._compute_desc_ids(
        block_ids=([1], [0], [1], [1]),
        dst_num_blocks=2,
        block_size_ratio=None,
        physical_blocks_per_logical=1,
        pairs=_own_pairs(worker),
    )
    # Scratch group (block 0) now maps to regions 0 and 1 -> descs 0 and 2,
    # where the compressed-page placement gave 4 and 6.
    assert desc_ids.tolist()[4:6] == [0, 2]


@pytest.mark.cpu_test
def test_csa_linear_selects_compressed_sparse_compressor_state_and_mamba_regions():
    worker = _make_csa_linear_ple_worker()

    desc_ids = worker._compute_desc_ids(
        block_ids=([1], [0], [1], [1]),
        dst_num_blocks=2,
        block_size_ratio=None,
        physical_blocks_per_logical=1,
        pairs=_own_pairs(worker),
    )
    assert desc_ids.tolist() == [
        1,
        3,
        5,
        7,
        4,
        6,
        9,
        11,
        13,
        15,
        17,
    ]

    mamba_only = worker._compute_desc_ids(
        block_ids=([], [], [1], [1]),
        dst_num_blocks=2,
        block_size_ratio=None,
        physical_blocks_per_logical=1,
        pairs=_own_pairs(worker),
    )
    assert mamba_only.tolist() == [9, 11, 13, 15, 17]


@pytest.mark.cpu_test
def test_csa_linear_ple_descriptor_is_not_split():
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import (
        TPMapping,
    )

    worker = _make_csa_linear_ple_worker()
    bases = [0x10000, 0x20000, 0x30000, 0x40000]
    attention = worker._build_fa_local(bases, block_size_ratio=1)
    mamba = worker._build_mamba_local(bases)
    # One (addr, len, dev, stride, count) run per region / sub-region.
    assert attention.shape == (4, 5)
    assert mamba.shape == (5, 5)
    # PLE run: 2 whole 256-byte pages at 0x10000, 0x10100.
    assert mamba[-1].tolist() == [0x10000, 256, 0, 256, 2]

    mapping = TPMapping(
        source_ranks_per_group=((0,), (0,), (0, 1), (0, 1)),
        all_source_ranks=(0, 1),
        rank_to_attention_slot={0: 0, 1: 0},
        rank_offset_factor=0,
    )
    splits = list(
        worker._build_local_splits_from_plan(
            mapping,
            np.concatenate([attention, mamba]),
            num_fa_descs=int(attention[:, 4].sum()),
        )
    )
    assert len(splits) == 2
    for split in splits:
        # The PLE run is copied whole to every source rank, while the sharded
        # SSM run right before it is halved per source.
        assert split[-1].tolist() == mamba[-1].tolist()
        assert split[-2, 1] * 2 == mamba[-2, 1]


@pytest.mark.cpu_test
def test_csa_linear_remote_ple_is_copied_whole():
    from types import SimpleNamespace

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlAgentMetadata,
    )

    worker = _make_csa_linear_ple_worker()
    # Every region pairs, so the peer's SSM and PLE regions keep their indices.
    pairs = _own_region_pairs(worker)
    assert pairs.remote_regions == list(range(worker.num_regions))
    metadata = NixlAgentMetadata(
        engine_id="remote",
        agent_metadata=b"agent",
        kv_caches_base_addr=[
            0x10000,
            0x20000,
            0x30000,
            0x40000,
        ],
        device_id=0,
        num_blocks=2,
        block_lens=[256] * 4,
        block_strides=[256] * 4,
        kv_cache_layout="HND",
        block_size=4,
        ssm_sizes=(24, 32),
        ple_block_len=256,
        attn_backend_name="test",
        physical_blocks_per_logical_kv_block=1,
    )
    descriptors = worker._build_mamba_remote(
        metadata,
        tp_ratio=-2,
        transfer_info=SimpleNamespace(remote_physical_blocks_per_logical=1),
        pairs=pairs,
    )
    assert descriptors.shape == (5, 5)
    # PLE run: 2 whole 256-byte pages at 0x10000, 0x10100.
    assert descriptors[-1].tolist() == [0x10000, 256, 0, 256, 2]

    metadata.ple_block_len = 128
    with pytest.raises(ValueError, match="PLE pages require identical"):
        worker._build_mamba_remote(
            metadata,
            tp_ratio=-2,
            transfer_info=SimpleNamespace(remote_physical_blocks_per_logical=1),
            pairs=pairs,
        )


@pytest.mark.cpu_test
def test_csa_linear_ple_page_wider_than_the_shared_region_page():
    """The PLE page shares its base address with the main KV page (both start
    at byte 0 of the block) but has a wider page, so it registers as its own
    region; its descriptors must still cover the whole PLE page."""
    worker = _make_csa_linear_ple_worker(ple_page_size=384)

    assert worker._ple_region_index == 1
    assert worker.block_len_per_layer[0] == 256
    assert worker.block_stride_per_layer[0] == 384
    assert worker.block_len_per_layer[1] == 384
    assert worker._ple_block_len == 384

    # Region 1 (the PLE page) aliases region 0's base with a wider block_len.
    bases = [0x10000, 0x10000, 0x20000, 0x30000, 0x40000]
    mamba = worker._build_mamba_local(bases)
    # PLE run: 2 whole 384-byte pages at 0x10000, 0x10000 + 384.
    assert mamba[-1].tolist() == [0x10000, 384, 0, 384, 2]

    metadata = msgspec.msgpack.decode(
        worker.xfer_handshake_metadata.agent_metadata_bytes, type=NixlAgentMetadata
    )
    assert metadata.ple_block_len == 384
    assert metadata.block_lens[0] == 256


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
    # distinct page geometry keeps them in their own transfer region rather
    # than folding into the paged region they alias.
    tensor_regions = (("paged.0",), ("paged.1", "ring.0", "ring.1"))
    region_size, page_size = 512, 256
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
        kv_cache_groups=[group(paged_specs), group(ring_specs, CircularBufferManager)],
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
        worker = NixlConnectorWorker(vllm_config, "local-engine", kv_cache_config)
        tensors = [torch.zeros((2, 256), dtype=torch.uint8) for _ in range(2)]
        worker.register_kv_caches(
            {
                layer_name: tensors[region_index]
                for region_index, layer_names in enumerate(tensor_regions)
                for layer_name in layer_names
            }
        )
    return worker


@pytest.mark.cpu_test
def test_ring_scratch_without_mamba_registers_and_addresses_its_own_regions():
    worker = _make_ring_worker()

    assert worker._ple_group_index is None
    assert worker._group_region_indices[1] == [2]

    group_by_layer = worker.kv_cache_config.transfer_group_index_by_layer
    regions, groups = zip(
        *dict.fromkeys(
            (region, group_by_layer[name])
            for region, names in enumerate(worker.region_members)
            for name in names
        )
    )
    desc_ids = worker._compute_desc_ids(
        block_ids=([1], [0]),
        dst_num_blocks=2,
        block_size_ratio=None,
        physical_blocks_per_logical=1,
        pairs=(regions, groups),
    )
    # Paged block 1 in both paged regions; ring block 0 only in its own
    # scratch region, which no longer folds into the overlaid paged region.
    assert sorted(desc_ids.tolist()) == sorted([0 * 2 + 1, 1 * 2 + 1, 2 * 2 + 0])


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
    block_stride, swa_page, ring_page = 256, 128, 256
    raw = torch.zeros(num_blocks * block_stride, dtype=torch.uint8)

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
                size=raw.nbytes,
                layers=[name],
                layer_stride=raw.nbytes,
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
        worker = NixlConnectorWorker(vllm_config, "local-engine", kv_cache_config)
        swa_cache = raw.as_strided((num_blocks, swa_page), (block_stride, 1))
        ring_cache = raw.as_strided(
            (num_blocks, 1, ring_page), (block_stride, block_stride, 1)
        )
        worker.register_kv_caches({swa_name: swa_cache, ring_name: ring_cache})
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
    assert worker._region_is_mla == [True, False]
    assert worker._group_region_indices[1] == [1]
    assert worker.region_group_ids == [0, 1]
    assert worker.num_descs == 4
    strided_descs = worker.src_blocks_data
    assert strided_descs.shape == (2, 5)
    assert strided_descs[:, 1].tolist() == [128, 256]
    assert strided_descs[:, 3].tolist() == [256, 256]
    assert strided_descs[:, 4].tolist() == [2, 2]
    descs = expand_strided_descs(strided_descs)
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


def _real_model_side(model, layout):
    """Plan and allocate one side's KV caches the way the engine does, with
    just enough blocks for one request of one or two blocks per group."""
    from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
    from vllm.v1.core.kv_cache_planning import (
        get_global_kv_cache_groups,
        get_kv_cache_configs,
    )
    from vllm.v1.worker.utils import allocate_kv_cache

    block_size, layers = _REAL_MODELS[model]
    vllm_config = create_vllm_config(
        block_size=block_size, max_model_len=block_size, kv_role="kv_both"
    )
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
    groups = get_global_kv_cache_groups(vllm_config, [layer_configs])
    vllm_config.cache_config.num_gpu_blocks_override = 2 + sum(
        _blocks_per_request(g) for g in groups
    )
    kv_cache_config = get_kv_cache_configs(
        vllm_config, [layer_configs], [1 << 40], groups
    )[0]
    kv_cache_config.kv_cache_layout = vllm_config.cache_config.kv_cache_layout
    caches = allocate_kv_cache(
        kv_cache_config,
        torch.device("cpu"),
        resolved,
        [g.block_size for g in kv_cache_config.kv_cache_groups],
    )
    return vllm_config, kv_cache_config, caches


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
    "model,p_layout,d_layout",
    [(model, None, None) for model in _REAL_MODELS]
    + [
        ("DeepSeek-V3", "BLNHC", "BLNHC"),
        ("DeepSeek-V3", "BLNHC", "LBNHC"),
        ("Qwen3-Next-80B-A3B", "BLHNC", "BLHNC"),
        ("NVIDIA-Nemotron-Nano-9B-v2", "BLHNC", "BLHNC"),
        ("Kimi-Linear-48B-A3B", "BLNHC", "BLNHC"),
    ],
)
def test_real_model_layout_pull_copies_every_page(model, p_layout, d_layout):
    """D pulls one request from P with each model's real KV plan: every page
    of every layer arrives at D's block for the same layer and request
    position, and nothing else in D's caches changes."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlConnectorMetadata,
    )

    p_config, p_kv_config, p_caches = _real_model_side(model, p_layout)
    d_config, d_kv_config, d_caches = _real_model_side(model, d_layout)
    p = _real_model_worker("P", p_config, p_kv_config, p_caches)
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
        req.local_block_ids, d._physical_blocks_per_logical_kv_block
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


class _FakeDeviceTensor(torch.Tensor):
    """A CPU tensor that NIXL registration treats as device memory."""

    @property
    def device(self):
        return torch.device("cuda", 0)

    def get_device(self):
        return 0


def _mla_kda_hisparse_side(engine_id, host_num_blocks):
    """Two MLA and two KDA layers. With `host_num_blocks`, MLA lives in a
    HiSparse host pool of that many blocks and KDA stays in device memory."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )

    gpu_num_blocks, logical_block_size, kernel_block_size = 6, 32, 16
    ppl = logical_block_size // kernel_block_size
    hisparse = host_num_blocks is not None
    mla_spec = MLAAttentionSpec(
        block_size=logical_block_size, num_kv_heads=1, head_size=6, dtype=torch.float16
    )
    page = mla_spec.page_size_bytes
    kda_spec = MambaSpec(
        block_size=logical_block_size,
        shapes=((8, 3), (1, 4, 4)),
        dtypes=(torch.float16, torch.float32),
        page_size_padded=page,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    num_blocks = {"mla": host_num_blocks if hisparse else gpu_num_blocks}
    num_blocks["kda"] = gpu_num_blocks
    names = {prefix: [f"{prefix}.{i}" for i in range(2)] for prefix in num_blocks}
    kv_cache_config = KVCacheConfig(
        num_blocks=gpu_num_blocks,
        hisparse_host_num_blocks=host_num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=num_blocks[prefix] * page,
                layers=[name],
                layer_stride=num_blocks[prefix] * page,
                block_stride=page,
                host_resident=hisparse and prefix == "mla",
            )
            for prefix, layer_names in names.items()
            for name in layer_names
        ],
        kv_cache_groups=[
            make_kv_cache_group(names["mla"], mla_spec, host_resident=hisparse),
            make_kv_cache_group(names["kda"], kda_spec),
        ],
    )
    vllm_config = create_vllm_config(block_size=logical_block_size)
    vllm_config.cache_config.enable_prefix_caching = False
    assert vllm_config.kv_transfer_config is not None
    vllm_config.kv_transfer_config.kv_buffer_device = "cuda"
    fake_backend = MagicMock()
    fake_backend.get_supported_kernel_block_sizes.return_value = [kernel_block_size]
    fake_backend.get_name.return_value = "FLASHMLA"
    fake_backend.full_cls_name.return_value = "fake.FLASHMLA"
    fake_platform = MagicMock()
    fake_platform.device_type = "cuda"
    fake_platform.get_nixl_memory_type.return_value = "VRAM"

    pages = {
        name: torch.zeros(num_blocks[prefix], page, dtype=torch.uint8)
        for prefix, layer_names in names.items()
        for name in layer_names
    }
    caches = {}
    for name, t in pages.items():
        kernel_view = t.view(-1, page // ppl)
        if not (hisparse and name.startswith("mla")):
            kernel_view = torch.Tensor._make_subclass(_FakeDeviceTensor, kernel_view)
        if name.startswith("mla"):
            kernel_view = kernel_view.view(-1, 1, kernel_block_size, page // ppl // 16)
        caches[name] = kernel_view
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
        worker = NixlConnectorWorker(vllm_config, engine_id, kv_cache_config)
        worker.use_mla = True
        worker.register_kv_caches(caches)
    return worker, pages, kda_spec


@pytest.mark.cpu_test
def test_pull_into_hisparse_host_pool_of_mla_kda_hybrid():
    """A HiSparse decoder of an MLA+KDA hybrid (GLM-5.3-Flash) keeps MLA in a
    host pool larger than its device pool and KDA state in device memory. D
    pulls one request from P into host blocks past the device pool: every MLA
    page and KDA state arrives intact, and nothing else in D changes."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlConnectorMetadata,
    )

    host_num_blocks = 12
    p, p_pages, kda_spec = _mla_kda_hisparse_side("P", host_num_blocks=None)
    d, d_pages, _ = _mla_kda_hisparse_side("D", host_num_blocks=host_num_blocks)
    assert d._mixed_mem_types
    p_ids = [[1, 2], [3]]
    d_ids = [[host_num_blocks - 1, host_num_blocks - 2], [4]]
    state_bytes = sum(
        math.prod(shape) * dtype.itemsize
        for shape, dtype in zip(kda_spec.shapes, kda_spec.dtypes)
    )

    def expected(name, pos, page):
        gen = torch.Generator().manual_seed(hash((name, pos)) & 0x7FFFFFFF)
        return torch.randint(1, 120, page.shape, generator=gen, dtype=torch.uint8)

    def request_pages(pages, ids):
        for name, t in pages.items():
            group_ids = ids[0] if name.startswith("mla") else ids[1]
            for pos, block in enumerate(group_ids):
                yield name, pos, t[block]

    for name, pos, page in request_pages(p_pages, p_ids):
        page.copy_(expected(name, pos, page))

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
        req.local_block_ids, d._physical_blocks_per_logical_kv_block
    )
    d._recving_metadata["req"] = req
    d._read_blocks_for_req("req", req)
    _run_recorded_copies(d.nixl_wrapper)

    wrong = []
    for name, pos, page in request_pages(d_pages, d_ids):
        # Only the KDA state is transferred, not the page padding past it.
        used = page.numel() if name.startswith("mla") else state_bytes
        if not torch.equal(page[:used], expected(name, pos, page)[:used]):
            wrong.append(f"{name}[{pos}]")
        page.zero_()
    assert not wrong, wrong
    assert not any(t.any() for t in d_pages.values()), "D bytes outside the request"


def _layout_paired_side(engine_id, hisparse):
    """GLM-5.3-Flash in miniature: two sparse MLA layers, their FP8 indexers
    (4 tokens per row: a page holds its rows' values, then their scales) and
    two KDA layers. P plans plain groups of 12-token blocks. D plans as
    HiSparse does: MLA in a host pool of 4-token blocks, indexers in 8-token
    blocks of two padded 4-token pages, and a group per KDA layer."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase

    mla_block, idx_block, idx_page = (4, 8, 4) if hisparse else (12, 12, 12)
    gpu_num_blocks, host_num_blocks = 6, 10
    mla_spec = MLAAttentionSpec(
        block_size=mla_block, num_kv_heads=1, head_size=4, dtype=torch.float16
    )
    num_pages = idx_block // idx_page
    idx_spec = MLAAttentionSpec(
        block_size=idx_block,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.uint8,
        tokens_per_state=4,
        cache_role=SparseCacheRole.INDEXER,
        page_size_padded=num_pages * 136 if hisparse else None,
    )
    kda_spec = MambaSpec(
        block_size=idx_block,
        shapes=((8, 3), (1, 4, 4)),
        dtypes=(torch.float16, torch.float32),
        page_size_padded=128,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    mla, idx, kda = (
        [f"{kind}.{i}" for i in range(2)] for kind in ("mla", "idx", "kda")
    )
    specs = {**dict.fromkeys(mla, mla_spec), **dict.fromkeys(idx, idx_spec)}
    specs |= dict.fromkeys(kda, kda_spec)
    num_blocks = {name: gpu_num_blocks for name in specs}
    if hisparse:
        num_blocks |= dict.fromkeys(mla, host_num_blocks)
        groups = [
            make_kv_cache_group(mla, mla_spec, host_resident=True),
            make_kv_cache_group(idx, idx_spec),
            *(make_kv_cache_group([name], kda_spec) for name in kda),
        ]
    else:
        full = FullAttentionManager.config()
        groups = [
            KVCacheGroup.from_layers(
                {name: KVCacheLayerConfig(full, specs[name]) for name in mla + idx}
            ),
            make_kv_cache_group(kda, kda_spec),
        ]
    kv_cache_config = KVCacheConfig(
        num_blocks=gpu_num_blocks,
        hisparse_host_num_blocks=host_num_blocks if hisparse else None,
        kv_cache_tensors=[
            KVCacheTensor(
                size=num_blocks[name] * spec.page_size_bytes,
                layers=[name],
                layer_stride=num_blocks[name] * spec.page_size_bytes,
                block_stride=spec.page_size_bytes,
                host_resident=hisparse and name in mla,
            )
            for name, spec in specs.items()
        ],
        kv_cache_groups=groups,
    )
    vllm_config = create_vllm_config(block_size=idx_block)
    vllm_config.cache_config.enable_prefix_caching = False
    assert vllm_config.kv_transfer_config is not None
    vllm_config.kv_transfer_config.kv_buffer_device = "cuda"
    mla_backend = MagicMock()
    mla_backend.get_name.return_value = "FLASHMLA"
    mla_backend.full_cls_name.return_value = "fake.FLASHMLA"
    mla_backend.get_kv_cache_page_segments.return_value = None
    for name in mla + idx:
        layer = MagicMock(spec=AttentionLayerBase)
        layer.get_attn_backend.return_value = (
            mla_backend if name in mla else DeepseekV32IndexerBackend
        )
        vllm_config.compilation_config.static_forward_context[name] = layer
    fake_platform = MagicMock()
    fake_platform.device_type = "cuda"
    fake_platform.get_nixl_memory_type.return_value = "VRAM"

    pages = {
        name: torch.zeros(num_blocks[name], spec.page_size_bytes, dtype=torch.uint8)
        for name, spec in specs.items()
    }
    caches = {
        name: t
        if hisparse and name in mla
        else torch.Tensor._make_subclass(_FakeDeviceTensor, t)
        for name, t in pages.items()
    }
    with (
        patch.object(bw, "NixlWrapper", _RecordingNixl),
        patch.object(bw, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(bw, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(bw, "get_current_attn_backends", return_value=[mla_backend]),
        patch.object(bw, "select_common_block_size", lambda size, *_: size),
        patch.object(
            bw,
            "prepare_kernel_block_sizes",
            lambda config, _: [
                idx_page if group.layer_names == idx else group.block_size
                for group in config.kv_cache_groups
            ],
        ),
        patch.object(bw, "current_platform", fake_platform),
        patch(
            "vllm.model_executor.layers.mamba.mamba_utils.get_conv_state_layout",
            return_value="DS",
        ),
        set_current_vllm_config(vllm_config),
    ):
        worker = NixlConnectorWorker(vllm_config, engine_id, kv_cache_config)
        worker.use_mla = True
        worker.register_kv_caches(caches)
    return worker, pages, kda_spec


@pytest.mark.cpu_test
def test_pull_by_token_layout_into_hisparse_decoder_of_mla_kda_hybrid():
    """A HiSparse decoder of GLM-5.3-Flash plans other cache groups and block
    sizes than its prefiller (8-token indexer blocks against 12-token ones), so
    D pairs each layer's blocks by token position: every token of every MLA
    and indexer layer (values and scales) and every KDA state arrives where D
    keeps it, and nothing else in D changes."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlConnectorMetadata,
    )

    p, p_pages, kda_spec = _layout_paired_side("P", hisparse=False)
    d, d_pages, _ = _layout_paired_side("D", hisparse=True)
    num_tokens = 22
    p_ids = [[1, 2], [3]]
    d_ids = [[9, 8, 7, 6, 5, 4], [5, 3, 1], [2], [4]]
    state_bytes = sum(
        math.prod(shape) * dtype.itemsize
        for shape, dtype in zip(kda_spec.shapes, kda_spec.dtypes)
    )

    def token_bytes(pages, name, token, ids, block_tokens, page_tokens, stride):
        """The byte ranges of `token` of layer `name`, per segment."""
        block, offset = divmod(token, block_tokens)
        page, offset = divmod(offset, page_tokens)
        row = pages[name][ids[block]]
        if name.startswith("mla"):
            return [row[offset * 8 : (offset + 1) * 8]]
        base = page * stride
        return [
            row[base + offset * 32 : base + (offset + 1) * 32],
            row[
                base + page_tokens * 32 + offset : base + page_tokens * 32 + offset + 1
            ],
        ]

    def tag(view, *key):
        gen = torch.Generator().manual_seed(hash(key) & 0x7FFFFFFF)
        return torch.randint(1, 120, view.shape, generator=gen, dtype=torch.uint8)

    p_geometry = {"mla": (12, 12, 96), "idx": (12, 12, 396)}
    d_geometry = {"mla": (4, 4, 32), "idx": (8, 4, 136)}
    d_group = {"mla.0": 0, "mla.1": 0, "idx.0": 1, "idx.1": 1}
    for name in d_group:
        for token in range(num_tokens):
            p_views = token_bytes(p_pages, name, token, p_ids[0], *p_geometry[name[:3]])
            for segment, view in enumerate(p_views):
                view.copy_(tag(view, name, token, segment))
    for name in ("kda.0", "kda.1"):
        state = p_pages[name][p_ids[1][0]][:state_bytes]
        state.copy_(tag(state, name))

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
            "remote_num_tokens": num_tokens,
            "tp_size": 1,
        },
    )
    req = metadata.reqs_to_recv["req"]
    req.local_physical_block_ids = req.local_block_ids
    d._recving_metadata["req"] = req
    d._read_blocks_for_req("req", req)
    _run_recorded_copies(d.nixl_wrapper)

    wrong = []
    for name, group in d_group.items():
        for token in range(num_tokens):
            d_views = token_bytes(
                d_pages, name, token, d_ids[group], *d_geometry[name[:3]]
            )
            for segment, view in enumerate(d_views):
                if not torch.equal(view, tag(view, name, token, segment)):
                    wrong.append(f"{name}[{token}].{segment}")
                view.zero_()
    for name, group in (("kda.0", 2), ("kda.1", 3)):
        state = d_pages[name][d_ids[group][0]][:state_bytes]
        if not torch.equal(state, tag(state, name)):
            wrong.append(name)
        state.zero_()
    assert not wrong, wrong[:8]
    assert not any(t.any() for t in d_pages.values()), "D bytes outside the request"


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
    allocation, unless `shared` overlays the groups on one, as one block pool
    does: the draft layer then aliases the first target layer the worker holds.
    `pp_stage=(pp_rank, pp_size)` makes the worker that prefill PP stage.
    """
    kwargs = dict(
        block_size=block_size, num_kv_heads=1, head_size=8, dtype=torch.float16
    )
    target = [name for name in _PP_TARGET_LAYERS if name in layer_names]
    draft = [_PP_DRAFT_LAYER] if _PP_DRAFT_LAYER in layer_names else []
    spec = AttentionSpec(**kwargs)
    full = FullAttentionManager.config()

    def make_group(names, manager_config):
        # As projected onto a PP stage: it keeps the whole group's specs, so a
        # stage holding none of the group's layers still knows its cache kind.
        return KVCacheGroup(
            dict.fromkeys(names, spec),
            manager_config,
            block_size,
            unprojected_specs=(spec,),
        )

    if hma:
        groups = [
            make_group(target, full),
            make_group(draft, SlidingWindowManager.config(sliding_window=8)),
        ]
    else:
        groups = [make_group(target + draft, full)]
    page = spec.page_size_bytes
    raw: torch.Tensor | None = None
    tensors: list[KVCacheTensor] = []
    caches: dict[str, torch.Tensor] = {}
    for group in groups:
        if not group.layer_names:
            continue
        if raw is None or not shared:
            raw = torch.zeros(
                num_blocks * page * len(group.layer_names), dtype=torch.int8
            )
        tensor = KVCacheTensor(
            size=raw.nbytes,
            layers=list(group.layer_names),
            layer_stride=page if layout.is_block_outermost else num_blocks * page,
            block_stride=page * len(group.layer_names)
            if layout.is_block_outermost
            else page,
        )
        tensors.append(tensor)
        views = create_kv_cache_views(
            raw,
            spec,
            num_blocks,
            layout,
            tensor,
            kernel_block_size,
        )
        caches.update(zip(group.layer_names, views))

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
        patch.object(bw, "current_platform", platform),
        patch("threading.Thread"),
    ):
        worker = NixlPullConnectorWorker(
            config, engine_id, KVCacheConfig(num_blocks, tensors, groups)
        )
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
    p_pool = prefill.kv_cache_manager.block_pool
    d_pool = decode.kv_cache_manager.block_pool
    p_free, d_free = p_pool.get_num_free_blocks(), d_pool.get_num_free_blocks()
    p_req = create_request(request_id=1, num_tokens=32, do_remote_decode=True)
    prefill.add_request(p_req)
    step = prefill.schedule()
    for stage in stages:
        stage.start_load_kv(step.kv_connector_metadata)
    output = prefill.update_from_output(step, create_model_runner_output([p_req]))
    params = output[0].outputs[0].kv_transfer_params
    p_reserved = p_pool.get_num_free_blocks()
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
    d_reserved = d_pool.get_num_free_blocks()
    assert d_reserved < d_free
    assert len(nixl.reads) == 2
    results = worker.get_transfer_results()
    assert not results.finished_recving
    assert not results.failed_recving
    assert d_pool.get_num_free_blocks() == d_reserved
    assert not poll_prefill().finished_sending
    assert p_req.request_id in prefill.requests
    assert p_pool.get_num_free_blocks() == p_reserved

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
        assert d_pool.get_num_free_blocks() == d_reserved
    nixl.states[remote_handles[1]] = "ERR" if failure == "abort" else "DONE"
    results = worker.get_transfer_results()
    assert results.finished_recving == {d_req.request_id}
    assert results.failed_recving == (
        set() if failure == "notification" else {d_req.request_id}
    )
    assert nixl.released == set(nixl.reads)
    assert not poll_prefill().finished_sending
    assert p_pool.get_num_free_blocks() == p_reserved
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
        assert d_pool.get_num_free_blocks() == d_free
    assert not poll_prefill().finished_sending
    assert p_req.request_id in prefill.requests
    assert prefill.has_requests()
    assert p_pool.get_num_free_blocks() == p_reserved
    now = 142.0
    assert poll_prefill().finished_sending == {p_req.request_id}
    assert p_req.request_id not in prefill.requests
    assert p_pool.get_num_free_blocks() == p_free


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
