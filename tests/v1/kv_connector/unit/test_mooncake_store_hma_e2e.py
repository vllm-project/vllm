# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end save->lookup test for MooncakeStoreConnector on a hybrid
(SWA + Full) attention config, using a dict-backed mock store."""

import ctypes
import sys
import threading
import types
import zlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from tests.v1.attention.utils import dense_kv_cache_views
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    circular_buffer_layer,
    make_kv_cache_group,
    make_kv_cache_group_from_specs,
    mamba_layer,
    sliding_window_layer,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    worker as mooncake_store_worker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.coordinator import (  # noqa: E501
    MooncakeStoreCoordinator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    BoundaryPut,
    ChunkedTokenDatabase,
    LoadSpec,
    ReqMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (  # noqa: E501
    KeyMetadata,
    PoolKey,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.scheduler import (  # noqa: E501
    _partial_tail_non_mamba_puts,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.store_service import (  # noqa: E501
    MooncakeStoreService,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (  # noqa: E501
    KVCacheStoreRecvingThread,
    KVCacheStoreSendingThread,
)
from vllm.distributed.utils import get_pp_indices
from vllm.v1.core.kv_cache_planning import (
    _project_kv_cache_groups_to_worker,
    get_kv_cache_config_from_groups,
)
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheLayerConfig,
    KVCacheSpec,
    KVCacheTensor,
    MLAAttentionSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import allocate_kv_cache


class _DictStore:
    """In-memory MooncakeDistributedStore stand-in."""

    def __init__(self):
        self._data: dict[str, bytes] = {}

    def setup(self, *_args, **_kwargs):
        return 0

    def register_buffer(self, addr, length):
        return 0

    def batch_is_exist(self, keys):
        return [1 if k in self._data else 0 for k in keys]

    def batch_put_from_multi_buffers(self, keys, addrs, sizes, *_args, **_kwargs):
        for k in keys:
            self._data[k] = b"x"
        return [0] * len(keys)

    def batch_get_into_multi_buffers(self, keys, addrs, sizes, *_args, **_kwargs):
        return [0 if k in self._data else -1 for k in keys]


def _minimal_vllm_config(cache_block_size=16):
    cfg = MagicMock()
    cfg.cache_config.block_size = cache_block_size
    cfg.cache_config.num_gpu_blocks = 4
    cfg.cache_config.hash_block_size = None
    cfg.cache_config.prefix_match_unit = None
    cfg.cache_config.enable_prefix_caching = True
    cfg.parallel_config.prefill_context_parallel_size = 1
    cfg.parallel_config.decode_context_parallel_size = 1
    cfg.parallel_config.pipeline_parallel_size = 1
    cfg.parallel_config.world_size = 1
    cfg.parallel_config.rank = 0
    cfg.parallel_config.data_parallel_rank_local = 0
    cfg.parallel_config.data_parallel_size_local = 1
    cfg.kv_transfer_config.kv_role = "kv_both"
    cfg.kv_transfer_config.kv_connector_extra_config = {}
    cfg.kv_events_config = None
    cfg.model_config.model = "/tmp/m"
    cfg.model_config.use_mla = False
    cfg.model_config.get_num_layers.return_value = 2
    cfg.model_config.get_total_num_hidden_layers.return_value = 2
    cfg.model_config.get_total_num_kv_heads.return_value = 8
    cfg.model_config.max_model_len = 4096
    cfg.scheduler_config.max_num_batched_tokens = 8192
    cfg.speculative_config = None
    cfg.num_hash_lookahead_tokens = 0
    return cfg


def _build_worker_with_dict_store(vllm_config, kv_cache_config, store):
    """Build a MooncakeStoreWorker patching all distributed dependencies."""
    fake_mooncake_store = types.ModuleType("mooncake.store")
    fake_mooncake_store.MooncakeDistributedStore = lambda: store  # type: ignore[attr-defined]
    fake_mooncake_store.ReplicateConfig = MagicMock  # type: ignore[attr-defined]
    with (
        patch.dict(sys.modules, {"mooncake.store": fake_mooncake_store}),
        patch.object(mooncake_store_worker, "MooncakeStoreConfig") as MCfg,
        patch.object(mooncake_store_worker, "LookupKeyServer"),
        patch.object(mooncake_store_worker, "get_pp_group"),
        patch(
            "torch.distributed.all_gather_object",
            side_effect=lambda output, local, **_: output.__setitem__(
                slice(None), [local] * len(output)
            ),
        ),
    ):
        sc = MCfg.load_from_config.return_value
        sc.metadata_server = ""
        sc.global_segment_size = 1 << 20
        sc.local_buffer_size = 1 << 20
        sc.protocol = "tcp"
        sc.device_name = ""
        sc.device_name_per_gpu = None
        sc.master_server_address = ""
        sc.mode = "embedded"
        sc.enable_offload = False
        with (
            patch(
                "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store"
                ".worker.get_tensor_model_parallel_rank",
                return_value=0,
            ),
            patch(
                "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store"
                ".worker.get_tensor_model_parallel_world_size",
                return_value=1,
            ),
            patch(
                "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store"
                ".worker.get_pcp_group"
            ) as mock_pcp,
            patch(
                "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store"
                ".worker.get_dcp_group"
            ) as mock_dcp,
            patch(
                "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store"
                ".worker.get_ip",
                return_value="127.0.0.1",
            ),
        ):
            mock_pcp.return_value.world_size = 1
            mock_dcp.return_value.world_size = 1
            worker = mooncake_store_worker.MooncakeStoreWorker(
                vllm_config, kv_cache_config=kv_cache_config
            )
    return worker


def _register_block_caches(worker, kv_cache_config):
    """Register one CPU tensor of whole blocks per layer."""
    _register_with_fake_threads(
        worker,
        {
            name: torch.zeros(
                kv_cache_config.num_blocks, tensor.block_stride, dtype=torch.int8
            )
            for tensor in kv_cache_config.kv_cache_tensors
            for name in tensor.layers
        },
    )


def _register_with_fake_threads(worker, kv_caches):
    """Register kv_caches without starting the transfer threads."""

    def _fake_thread_init(*args, **kwargs):
        """Mock thread that sets all threading.Event args so waits don't block."""
        for v in list(args) + list(kwargs.values()):
            if isinstance(v, threading.Event):
                v.set()
        m = MagicMock()
        m.start = lambda: None
        return m

    with (
        patch.object(
            mooncake_store_worker,
            "KVCacheStoreSendingThread",
            side_effect=_fake_thread_init,
        ),
        patch.object(
            mooncake_store_worker,
            "KVCacheStoreRecvingThread",
            side_effect=_fake_thread_init,
        ),
    ):
        worker.register_kv_caches(kv_caches)


def test_e2e_swa_plus_full_save_then_lookup_hits():
    """E2E: build a SWA+Full hybrid worker, save all blocks via the sending
    thread (synchronously), then verify lookup returns the full hit length.
    Also verify that evicting SWA's early blocks (outside its window) still
    allows a full hit because the window covers the tail.
    """
    full = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    swa = sliding_window_layer(
        block_size=16,
        num_kv_heads=8,
        head_size=64,
        dtype=None,
        sliding_window=32,
    )
    cfg = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[
            KVCacheTensor(
                size=4 * full.page_size_bytes,
                layers=["L0"],
                layer_stride=4 * full.page_size_bytes,
                block_stride=full.page_size_bytes,
            ),
            KVCacheTensor(
                size=4 * swa.spec.page_size_bytes,
                layers=["L1"],
                layer_stride=4 * swa.spec.page_size_bytes,
                block_stride=swa.spec.page_size_bytes,
            ),
        ],
        kv_cache_groups=[
            make_kv_cache_group(["L0"], full),
            make_kv_cache_group(["L1"], swa),
        ],
    )
    vllm_config = _minimal_vllm_config(cache_block_size=16)
    store = _DictStore()

    worker = _build_worker_with_dict_store(vllm_config, cfg, store)
    worker.tp_size = 1
    worker.pp_size = 1
    worker.num_kv_head = 8

    # Register kv_caches using mocked thread classes so register_kv_caches
    # doesn't try to start real background threads (which set ready_event).
    raw_full = torch.zeros(4 * full.page_size_bytes, dtype=torch.int8)
    raw_swa = torch.zeros(4 * swa.spec.page_size_bytes, dtype=torch.int8)
    kv_caches = {
        "L0": dense_kv_cache_views(raw_full, full, 4, 1, KVCacheLayout.LBNHC)[0],
        "L1": dense_kv_cache_views(raw_swa, swa.spec, 4, 1, KVCacheLayout.LBNHC)[0],
    }

    _register_with_fake_threads(worker, kv_caches)

    # Each group's store values hold only its own layer.
    assert [
        db.store_layout.prepare_values([(0, 16)], [0], [0])[0]
        for db in worker.token_dbs
    ] == [[[raw_full.data_ptr()]], [[raw_swa.data_ptr()]]]

    # Now build a real sending thread (no .start()) over the worker's token_dbs
    # and the dict-backed store, so _handle_request runs synchronously.
    ready = threading.Event()
    send_thread = KVCacheStoreSendingThread(
        store_service=MooncakeStoreService(store),
        token_databases=worker.token_dbs,
        block_size=worker.block_size,
        coord=worker.coord,
        tp_rank=worker.tp_rank,
        group_put_steps=worker._group_tp_replication_factors,
        kv_role=worker.kv_role,
        ready_event=ready,
        enable_kv_event=False,
    )

    hs = [BlockHash(bytes([i + 1]) * 4) for i in range(4)]
    # 1-based: block 0 is the reserved null block and the save skips it.
    save_req = ReqMeta(
        req_id="r0",
        token_len_chunk=64,
        # Block 0 is reserved as NULL_BLOCK_ID by the production block pool.
        block_ids=([1, 2, 3, 4], [1, 2, 3, 4]),
        block_hashes=hs,
        can_save=True,
        store_job_id=1,
    )
    # add_request also queues the job, so task_done() doesn't underflow.
    send_thread.add_request(save_req)
    send_thread._handle_request(send_thread.request_queue.get())

    # Point worker.store at the dict store (the worker constructor captured
    # the MagicMock; replace with the real dict store for lookup).
    worker.store = store

    # Both groups stored all 4 blocks -> full hit.
    assert worker.lookup(num_tokens=65, block_hashes=hs).hit_length == 64
    # Exact-multiple prompt: the full hit is re-derived one block lower,
    # where both groups' stored blocks still cover the SWA window.
    assert worker.lookup(num_tokens=64, block_hashes=hs).hit_length == 48

    # Evict SWA's first two blocks (outside its window of 32 tokens = 2 blocks).
    swa_keys_outside_window = [
        k
        for k in list(store._data.keys())
        if "@group:1" in k and (("@" + hs[0].hex()) in k or ("@" + hs[1].hex()) in k)
    ]
    for k in swa_keys_outside_window:
        del store._data[k]

    # SWA window=32 -> only last 2 blocks must be present in SWA group.
    # Full has all 4. Coordinator should still return 64.
    assert worker.lookup(num_tokens=65, block_hashes=hs).hit_length == 64
    # Exact-multiple prompt after eviction: the boundary one block lower
    # needs SWA block 1, which is gone — no usable stored boundary remains
    # (the pre-fix arithmetic clamp would have returned 48 and livelocked
    # on load failure -> recompute -> same lookup).
    assert worker.lookup(num_tokens=64, block_hashes=hs).hit_length == 0


def test_hybrid_mamba_values_hold_only_group_states():
    """Hybrid groups overlay one allocation. A Mamba group's values hold only
    its own layers' states: not the layer slot only attention uses, and not
    the padding of each state up to the attention page. Restoring the value
    brings back the states."""
    attn = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=16, dtype=torch.float16
    )
    page = attn.page_size_bytes
    mamba = mamba_layer(
        block_size=16,
        shapes=((4, 8), (2, 8)),
        dtypes=(torch.float32, torch.float16),
        page_size_padded=page,
        enable_prefix_caching=True,
    )
    assert mamba.spec.state_content_size_bytes == 160 < page
    num_layers, num_blocks = 3, 4

    def tensor(layers):
        return KVCacheTensor(
            size=num_layers * num_blocks * page,
            layers=layers,
            layer_stride=num_blocks * page,
            block_stride=page,
        )

    cfg = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[tensor(["A0", "A1", "A2"]), tensor(["M0", "M1"])],
        kv_cache_groups=[
            make_kv_cache_group(["A0", "A1", "A2"], attn),
            make_kv_cache_group(["M0", "M1"], mamba),
        ],
    )
    worker = _build_worker_with_dict_store(
        _minimal_vllm_config(cache_block_size=16), cfg, _DictStore()
    )
    kv_caches = allocate_kv_cache(cfg, torch.device("cpu"), KVCacheLayout.LBNHC)
    # Like a Mamba backend, view each layer's page as its two states, here
    # with a gap between them.
    for name in ("M0", "M1"):
        page_view = kv_caches[name]
        kv_caches[name] = [
            page_view[..., :128].view(torch.float32),
            page_view[..., 136:160].view(torch.float16),
        ]
    _register_with_fake_threads(worker, kv_caches)

    states = [state for name in ("M0", "M1") for state in kv_caches[name]]
    state_lens = [state[0].numel() * state.element_size() for state in states]
    attn_db, mamba_db = worker.token_dbs
    attn_layout, mamba_layout = attn_db.store_layout, mamba_db.store_layout
    assert attn_layout.prepare_values([(0, 16)], [2], [0])[1] == [[page] * num_layers]

    raw = torch.empty(0, dtype=torch.int8).set_(kv_caches["A0"].untyped_storage())
    raw.copy_(torch.randint(-128, 128, raw.shape, dtype=torch.int8))
    before = raw.clone()
    chunk_addrs, chunk_sizes, _ = mamba_layout.prepare_values([(0, 16)], [2], [0])
    addrs, sizes = chunk_addrs[0], chunk_sizes[0]
    saved = [ctypes.string_at(addr, size) for addr, size in zip(addrs, sizes)]
    # The value is each state of block 2 in turn.
    assert saved == [
        state[2].contiguous().view(torch.int8).numpy().tobytes() for state in states
    ]

    # Clobber block 2 of every layer slot, then load the saved value: only the
    # Mamba states come back; the gap, the padding and slot A2 keep the clobber.
    def block_2(addr, length):
        start = addr - raw.data_ptr() + 2 * page
        return slice(start, start + length)

    for name in ("A0", "A1", "A2"):
        raw[block_2(kv_caches[name].data_ptr(), page)] = 7
    expected = raw.clone()
    for state, length in zip(states, state_lens):
        expected[block_2(state.data_ptr(), length)] = before[
            block_2(state.data_ptr(), length)
        ]
    for addr, data in zip(addrs, saved):
        ctypes.memmove(addr, data, len(data))
    assert torch.equal(raw, expected)


_ATTN = AttentionSpec(block_size=16, num_kv_heads=2, head_size=16, dtype=torch.float16)
_MAMBA = mamba_layer(
    block_size=16,
    shapes=((4, 8), (2, 8)),
    dtypes=(torch.float32, torch.float16),
    page_size_padded=_ATTN.page_size_bytes,
    enable_prefix_caching=True,
)
# Model shapes as KV cache groups: each group is (layer names, spec).
_MODELS: dict[str, list[tuple[list[str], KVCacheSpec | KVCacheLayerConfig]]] = {
    "dense": [(["A0", "A1", "A2"], _ATTN)],
    "mla": [
        (
            ["A0", "A1", "A2"],
            MLAAttentionSpec(
                block_size=16, num_kv_heads=1, head_size=40, dtype=torch.float16
            ),
        )
    ],
    "full_swa": [
        (["A0", "A1"], _ATTN),
        (
            ["S0", "S1"],
            sliding_window_layer(
                block_size=16,
                num_kv_heads=2,
                head_size=16,
                dtype=torch.float16,
                sliding_window=32,
            ),
        ),
    ],
    # Like Kimi K3: Mamba groups with fewer layers, states padded to the page.
    "attn_mamba": [
        (["A0", "A1", "A2"], _ATTN),
        (["M0", "M1"], _MAMBA),
        (["M2", "M3"], _MAMBA),
    ],
    # Pages of different sizes are packed side by side within a block.
    "mixed_pages": [
        (["A0", "A1"], _ATTN),
        (
            ["B0", "B1", "B2"],
            AttentionSpec(
                block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float16
            ),
        ),
    ],
}


def _byte_mask(t: torch.Tensor, nbytes: int) -> torch.Tensor:
    """The bytes of the backing storage that `t` covers."""
    offsets = torch.tensor([t.storage_offset()])
    for size, stride in zip(t.shape, t.stride()):
        offsets = (offsets[:, None] + torch.arange(size) * stride).flatten()
    elem = t.element_size()
    mask = torch.zeros(nbytes, dtype=torch.bool)
    mask[(offsets[:, None] * elem + torch.arange(elem)).flatten()] = True
    return mask


def _span_mask(spans, nbytes: int) -> torch.Tensor:
    mask = torch.zeros(nbytes, dtype=torch.bool)
    for start, length in spans:
        mask[start : start + length] = True
    return mask


def _plan_kv_caches(groups, layout: KVCacheLayout, num_blocks: int, model: str):
    """KV cache config and tensors of `groups` in the planner's real layout."""
    planner_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: layout,
            prefix_cache_retention_interval=None,
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    try:
        cfg = get_kv_cache_config_from_groups(planner_config, groups, num_blocks)
        return cfg, allocate_kv_cache(cfg, torch.device("cpu"), layout)
    except (ValueError, AssertionError):
        pytest.skip(f"{layout.name} cannot express {model}")


@pytest.mark.parametrize("layout", list(KVCacheLayout), ids=lambda x: x.name)
@pytest.mark.parametrize("model", list(_MODELS))
def test_store_values_round_trip_every_layout(model, layout):
    """Through the planner's real layout, each group's value for a block holds
    every byte of its layers' views of that block, reads and writes only that
    block, and restores it exactly. Without padding the value is the group's
    whole block, as before; with Mamba padding it is exactly the states."""
    num_blocks, block = 4, 2
    groups = [make_kv_cache_group(names, spec) for names, spec in _MODELS[model]]
    cfg, kv_caches = _plan_kv_caches(groups, layout, num_blocks, model)
    worker = _build_worker_with_dict_store(
        _minimal_vllm_config(cache_block_size=16), cfg, _DictStore()
    )
    _register_with_fake_threads(worker, kv_caches)

    first = next(iter(kv_caches.values()))
    raw = torch.empty(0, dtype=torch.int8).set_(first.untyped_storage())
    nbytes = raw.numel()
    raw.copy_(torch.randint(-128, 128, raw.shape, dtype=torch.int8))
    before = raw.clone()
    base = raw.data_ptr()

    # The block of every byte that some layer's view uses (-1: none, e.g.
    # padding). A value must not reach another block's bytes.
    byte_block = torch.full((nbytes,), -1)
    for views in kv_caches.values():
        for view in views if isinstance(views, list) else [views]:
            for b in range(num_blocks):
                mask = _byte_mask(view[b], nbytes)
                if ((byte_block[mask] != -1) & (byte_block[mask] != b)).any():
                    pytest.skip(f"{layout.name} overlaps blocks of {model}")
                byte_block[mask] = b
    other_blocks = (byte_block != block) & (byte_block != -1)

    for group, db in zip(groups, worker.token_dbs, strict=True):
        store_layout = db.store_layout
        chunk_addrs, chunk_sizes, _ = store_layout.prepare_values(
            [(0, 16), (16, 32)], [block, block], [0, 0]
        )
        addrs, sizes = chunk_addrs[0], chunk_sizes[0]
        assert chunk_addrs[1] == addrs and chunk_sizes[1] == sizes

        value = _span_mask([(a - base, n) for a, n in zip(addrs, sizes)], nbytes)
        owned = torch.zeros(nbytes, dtype=torch.bool)
        for name in group.layer_names:
            views = kv_caches[name]
            for view in views if isinstance(views, list) else [views]:
                owned |= _byte_mask(view[block], nbytes)
        assert not (value & other_blocks).any(), "value reaches other blocks"
        assert not (owned & ~value).any(), "value misses bytes of the group"
        # Each piece ends at the last byte the group uses in it.
        assert all(owned[a - base + n - 1] for a, n in zip(addrs, sizes))
        if len(groups) == 1 and layout in (KVCacheLayout.BLHNC, KVCacheLayout.BLNHC):
            # A block-outermost buffer places a single group's layers side by
            # side, so its block moves as one segment.
            assert len(sizes) == 1
        if not layout.is_block_outermost:
            # Exactly the group's bytes: no padding, no other group's slots.
            assert torch.equal(value, owned) and sum(sizes) == owned.sum()

        # Clobber everything but the other blocks, then load the saved value.
        saved = [ctypes.string_at(a, n) for a, n in zip(addrs, sizes)]
        raw[~other_blocks] = 7
        for addr, data in zip(addrs, saved):
            ctypes.memmove(addr, data, len(data))
        assert torch.equal(raw[owned], before[owned])
        assert torch.equal(raw[other_blocks], before[other_blocks])
        raw.copy_(before)


_PP_NUM_LAYERS = 4
_INDEXER = AttentionSpec(
    block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float16
)
_PP_MODELS = ["dense", "two_specs", "attn_mamba", "longcat"]


def _pp_groups(model: str, layers: range) -> list:
    """KV cache groups of `model` on the PP stage holding `layers`. Groups are
    formed over the whole model, so every stage has each of them."""
    if model == "attn_last":
        # Like Nemotron-H at a large PP size: the attention group has no layers
        # on the stages that hold only Mamba layers.
        last = _PP_NUM_LAYERS - 1
        whole = [
            make_kv_cache_group([f"layers.{last}.attn"], _ATTN),
            make_kv_cache_group([f"layers.{i}.mamba" for i in range(last)], _MAMBA),
        ]
        stage = {
            name: KVCacheLayerConfig(group.manager_config, spec)
            for group in whole
            for name, spec in group.kv_cache_specs.items()
            if int(name.split(".")[1]) in layers
        }
        return _project_kv_cache_groups_to_worker(whole, stage)
    if model == "dense":
        return [make_kv_cache_group([f"layers.{i}.attn" for i in layers], _ATTN)]
    if model == "longcat":
        # Like LongCat-Flash: two MLA attention modules per decoder layer.
        mla = MLAAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=40, dtype=torch.float16
        )
        names = [
            f"model.layers.{i}.self_attn.{j}.attn" for i in layers for j in range(2)
        ]
        return [make_kv_cache_group(names, mla)]
    if model == "two_specs":
        # Like MLA with an indexer cache: two KV cache specs per layer.
        return [
            make_kv_cache_group_from_specs(
                {
                    f"layers.{i}.{module}": spec
                    for i in layers
                    for module, spec in (("attn", _ATTN), ("indexer", _INDEXER))
                }
            )
        ]
    return [
        make_kv_cache_group([f"layers.{i}.attn" for i in layers if i % 2], _ATTN),
        make_kv_cache_group([f"layers.{i}.mamba" for i in layers if not i % 2], _MAMBA),
    ]


def _pp_stage(
    model: str,
    layout: KVCacheLayout,
    pp_size: int,
    rank: int,
    store: _DictStore | None = None,
    num_blocks: int = 4,
):
    """Worker and KV caches of one PP stage of a `store_pp_size=2` instance,
    through the planner's real layout."""
    groups = _pp_groups(model, range(*get_pp_indices(_PP_NUM_LAYERS, rank, pp_size)))
    cfg, kv_caches = _plan_kv_caches(groups, layout, num_blocks, model)
    vllm_config = _minimal_vllm_config(cache_block_size=16)
    vllm_config.parallel_config.pipeline_parallel_size = pp_size
    vllm_config.parallel_config.rank = rank
    vllm_config.model_config.get_total_num_hidden_layers.return_value = _PP_NUM_LAYERS
    vllm_config.kv_transfer_config.kv_connector_extra_config = {"store_pp_size": 2}
    worker = _build_worker_with_dict_store(vllm_config, cfg, store or _DictStore())
    _register_with_fake_threads(worker, kv_caches)
    return worker, kv_caches


def _stored_objects(stage, block: int) -> dict[str, list[bytes]]:
    """Key and segments of every object a stage stores for `block`, with each
    layer holding the same KV at every PP size."""
    worker, kv_caches = stage
    objects = {}
    for group, db in zip(worker._kv_cache_groups, worker.token_dbs, strict=True):
        # Groups share memory, so fill one group's layers at a time.
        for name in group.layer_names:
            views = kv_caches[name]
            for index, view in enumerate(views if isinstance(views, list) else [views]):
                generator = torch.Generator().manual_seed(
                    zlib.crc32(f"{name}/{index}".encode())
                )
                view.copy_(
                    torch.randint(0, 100, view.shape, generator=generator).to(
                        view.dtype
                    )
                )
        layout = db.store_layout
        shards = layout.local_shard_ids
        addrs, sizes, _ = layout.prepare_values(
            [(0, 16)] * len(shards), [block], shards
        )
        for shard, shard_addrs, shard_sizes in zip(shards, addrs, sizes, strict=True):
            objects[layout.key_for(shard, BlockHash(b"h"))] = [
                ctypes.string_at(addr, size)
                for addr, size in zip(shard_addrs, shard_sizes, strict=True)
            ]
    return objects


@pytest.mark.parametrize(
    ("stage_layout", "whole_layout"),
    [(layout, layout) for layout in KVCacheLayout]
    + [
        (KVCacheLayout.BLHNC, KVCacheLayout.LBHNC),
        (KVCacheLayout.BLNHC, KVCacheLayout.LBNHC),
    ],
    ids=lambda x: x.name,
)
@pytest.mark.parametrize("model", _PP_MODELS)
def test_store_pp_size_objects_hold_the_same_bytes_at_every_pp_size(
    model, stage_layout, whole_layout
):
    """Through the planner's real layout, a PP=1 instance and the stages of a
    PP=2 instance with the same `store_pp_size` store a block as the same
    objects: the same keys holding the same bytes, also across KV cache
    layouts that order a layer's block the same way."""
    block = 2
    whole = _stored_objects(_pp_stage(model, whole_layout, 1, 0), block)
    stages: dict[str, list[bytes]] = {}
    for rank in range(2):
        stages |= _stored_objects(_pp_stage(model, stage_layout, 2, rank), block)

    assert len(whole) == 2 * len(_pp_groups(model, range(_PP_NUM_LAYERS)))
    assert {key: b"".join(value) for key, value in whole.items()} == {
        key: b"".join(value) for key, value in stages.items()
    }
    block_outermost = (KVCacheLayout.BLHNC, KVCacheLayout.BLNHC)
    if whole_layout in block_outermost:
        # A block-outermost buffer places the layers of one KV cache spec side
        # by side, so they move as one segment.
        num_specs = 2 if model == "two_specs" else 1
        assert all(len(segments) <= num_specs for segments in whole.values())
    if stage_layout in block_outermost:
        # A stage stored as one range moves each group's block as one segment.
        assert all(len(segments) == 1 for segments in stages.values())


def test_store_pp_size_stage_without_a_group_stores_no_object_for_it():
    """A stage can hold no layer of a KV cache group, like a Mamba-only stage of
    Nemotron-H, which holds no attention layer. That stage stores no object for
    the group, and the PP=2 stages together still store the PP=1 objects."""
    block = 2
    whole, stage0, stage1 = (
        _stored_objects(_pp_stage("attn_last", KVCacheLayout.LBHNC, pp, rank), block)
        for pp, rank in ((1, 0), (2, 0), (2, 1))
    )

    assert not any("@group:0@" in key for key in stage0)
    assert {key: b"".join(value) for key, value in whole.items()} == {
        key: b"".join(value) for key, value in (stage0 | stage1).items()
    }


def test_store_pp_size_lookup_hits_only_with_every_layer_range():
    """A PP=1 instance stores a block as one object per PP=2 stage, so it
    reuses a block a PP=2 instance wrote only once both stages stored it."""
    store = _DictStore()
    hashes = [BlockHash(bytes([i + 1]) * 4) for i in range(4)]
    reader, _ = _pp_stage("dense", KVCacheLayout.LBHNC, 1, 0, store, num_blocks=8)
    reader.store = store

    for rank, hit_length in ((0, 0), (1, 64)):
        writer, _ = _pp_stage(
            "dense", KVCacheLayout.LBHNC, 2, rank, store, num_blocks=8
        )
        send_thread = KVCacheStoreSendingThread(
            store_service=MooncakeStoreService(store),
            token_databases=writer.token_dbs,
            block_size=writer.block_size,
            coord=writer.coord,
            tp_rank=writer.tp_rank,
            group_put_steps=writer._group_tp_replication_factors,
            kv_role=writer.kv_role,
            ready_event=threading.Event(),
            enable_kv_event=False,
        )
        send_thread.add_request(
            ReqMeta(
                req_id=f"r{rank}",
                token_len_chunk=64,
                block_ids=([1, 2, 3, 4],),
                block_hashes=hashes,
                can_save=True,
                store_job_id=rank + 1,
            )
        )
        send_thread._handle_request(send_thread.request_queue.get())
        assert reader.lookup(num_tokens=65, block_hashes=hashes).hit_length == (
            hit_length
        )


def test_recv_skips_swa_blocks_before_window():
    """Producer stored every block for both groups; consumer must only fetch
    SWA blocks within the sliding window, not the head."""
    full = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    # sliding_window=32, block_size=16 → 2 contiguous blocks within window.
    swa = sliding_window_layer(
        block_size=16,
        num_kv_heads=8,
        head_size=64,
        dtype=None,
        sliding_window=32,
    )
    groups = [
        make_kv_cache_group(["L0"], full),
        make_kv_cache_group(["L1"], swa),
    ]
    md0 = KeyMetadata("m", 0, 0, 0, (0, 1), group_id=0)
    md1 = KeyMetadata("m", 0, 0, 0, (0, 1), group_id=1)
    db_full = ChunkedTokenDatabase(md0, chunk_size=16, hash_block_size=16)
    db_swa = ChunkedTokenDatabase(md1, chunk_size=16, hash_block_size=16)
    db_full.set_kv_caches_base_addr([0])
    db_full.set_block_len([1024])
    db_swa.set_kv_caches_base_addr([1 << 20])
    db_swa.set_block_len([1024])

    requested_keys: list[str] = []

    class _CapturingStore:
        def batch_get_into_multi_buffers(self, keys, addrs, sizes):
            requested_keys.extend(keys)
            return [0] * len(keys)

    ready = threading.Event()
    coord = MooncakeStoreCoordinator(
        groups, scheduler_block_size=16, hash_block_size=16
    )
    recv = KVCacheStoreRecvingThread(
        store_service=MooncakeStoreService(_CapturingStore()),
        token_databases=[db_full, db_swa],
        block_size=16,
        tp_rank=0,
        ready_event=ready,
        coord=coord,
    )

    hs = [BlockHash(bytes([i + 1]) * 4) for i in range(4)]
    req = ReqMeta(
        req_id="r0",
        token_len_chunk=64,
        block_ids=([0, 1, 2, 3], [0, 1, 2, 3]),
        block_hashes=hs,
        load_spec=LoadSpec(
            vllm_cached_tokens=0, kvpool_cached_tokens=64, can_load=True, token_len=64
        ),
    )
    recv.request_queue.put(req)
    recv._handle_request(recv.request_queue.get())

    full_keys = [k for k in requested_keys if "@group:0" in k]
    swa_keys = [k for k in requested_keys if "@group:1" in k]
    # Full attention: load every block (4).
    assert len(full_keys) == 4
    # SWA: only the 2 tail-window blocks (hashes hs[2], hs[3]).
    assert len(swa_keys) == 2
    swa_hashes = {k.rsplit("@", 1)[-1] for k in swa_keys}
    assert swa_hashes == {hs[2].hex(), hs[3].hex()}


def test_chunked_token_database_hash_block_size_smaller_than_block_size():
    """DSv4-style: hash_block_size=4, group block_size=16 — process_tokens
    keys each chunk by its ending fine hash, including a partial tail."""
    md = KeyMetadata("m", 0, 0, 0, (0, 1), group_id=3)
    db = ChunkedTokenDatabase(md, chunk_size=16, hash_block_size=4)
    db.set_kv_caches_base_addr([0])
    db.set_block_len([512])
    fine_hashes = [BlockHash(bytes([i + 1]) * 4) for i in range(8)]

    # 8 fine-grained hashes (32 tokens at hash_block_size=4) → 2 group chunks.
    out = list(db.process_tokens(token_len=32, block_hashes=fine_hashes))
    assert len(out) == 2
    assert out[0][0] == 0 and out[0][1] == 16
    assert out[1][0] == 16 and out[1][1] == 32
    # Each chunk's hash is its last (4th) fine hash, which already chains the
    # prior three.
    assert out[0][2].hex() == fine_hashes[3].hex()
    assert out[1][2].hex() == fine_hashes[7].hex()

    # Sub-block hit: emit the partial chunk under its ending fine hash.
    out = list(db.process_tokens(token_len=12, block_hashes=fine_hashes[:3]))
    assert [(s, e) for s, e, _ in out] == [(0, 12)]
    assert out[0][2].hex() == fine_hashes[2].hex()

    # Cross-block hit: emit both the full chunk and its partial tail.
    out = list(db.process_tokens(token_len=28, block_hashes=fine_hashes[:7]))
    assert [(s, e) for s, e, _ in out] == [(0, 16), (16, 28)]
    assert out[0][2].hex() == fine_hashes[3].hex()
    assert out[1][2].hex() == fine_hashes[6].hex()

    # Loading a suffix can use a stored boundary beyond the reusable tail.
    out = list(
        db.process_tokens(
            token_len=28,
            block_hashes=fine_hashes,
            mask_num=16,
            tail_key_boundary=32,
        )
    )
    assert out == [(16, 28, fine_hashes[7])]


def _resolve_partial_tail(thread, req: ReqMeta) -> ReqMeta:
    """Add the tail's non-Mamba puts as the scheduler does before the worker."""
    req.boundary_puts = [BoundaryPut(*put) for put in req.boundary_puts or []]
    req.boundary_puts[:0] = _partial_tail_non_mamba_puts(
        thread.coord, req, [db.store_layout.block_size for db in thread.token_databases]
    )
    return req


def test_sub_block_partial_tail_offload_reads_cow_block():
    """Sub-block prompt (the 900/128/1536 shape, scaled to 12/4/16): the
    partial tail is offloaded for both groups under the boundary sub-hash. The
    full-attention block is read from the request block table; the mamba block
    is the core-provided CoW target, not block_ids."""
    full = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    mamba = mamba_layer(
        block_size=16,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        enable_prefix_caching=True,
    )
    groups = [
        make_kv_cache_group(["L0"], full),
        make_kv_cache_group(["L1"], mamba),
    ]
    coord = MooncakeStoreCoordinator(
        groups,
        scheduler_block_size=16,
        hash_block_size=4,
        enable_partial_hash_hits=True,
    )
    assert coord.enable_partial_hash_hits

    class _RecordingStore(_DictStore):
        def __init__(self):
            super().__init__()
            self.puts: dict[str, list[int]] = {}

        def batch_put_from_multi_buffers(self, keys, addrs, sizes, *a, **k):
            for key, addr in zip(keys, addrs):
                self.puts[key] = addr
            return super().batch_put_from_multi_buffers(keys, addrs, sizes, *a, **k)

    store = _RecordingStore()
    token_dbs = []
    for g_idx in range(2):
        db = ChunkedTokenDatabase(
            KeyMetadata("m", 0, 0, 0, (0, 1), group_id=g_idx),
            chunk_size=16,
            hash_block_size=4,
        )
        db.set_kv_caches_base_addr([g_idx * 10_000])
        db.set_block_len([512])
        token_dbs.append(db)

    send = KVCacheStoreSendingThread(
        store_service=MooncakeStoreService(store),
        coord=coord,
        token_databases=token_dbs,
        block_size=16,
        tp_rank=0,
        group_put_steps=[1, 1],
        kv_role="kv_both",
        ready_event=threading.Event(),
        replicate_config=MagicMock(),
    )

    # The surrounding metadata may describe a longer resumed replay, but the
    # handoff identifies the exact state boundary to persist.
    hs = [BlockHash(bytes([i + 1]) * 4) for i in range(5)]
    mamba_cow_block = 7
    req = ReqMeta(
        req_id="r0",
        token_len_chunk=0,
        block_ids=([1], [2]),
        block_hashes=hs,
        can_save=True,
        num_prompt_tokens=13,
        prefill_end_tokens=20,
        completed_token_len=20,
        boundary_puts=[BoundaryPut(1, mamba_cow_block, 12)],
    )

    send._maybe_offload_boundary_states(_resolve_partial_tail(send, req))

    # boundary = 12 // 4 * 4 = 12 -> keyed by hs[12 // 4 - 1] = hs[2].
    partial_hash = hs[2]
    fa_key = token_dbs[0].store_layout.key_for(0, partial_hash)
    mamba_key = token_dbs[1].store_layout.key_for(0, partial_hash)
    assert set(store.puts) == {fa_key, mamba_key}
    # FA reads block_ids[0][0] = block 1: addr = base(0) + 1 * 512.
    assert store.puts[fa_key] == [512]
    # Mamba reads the CoW block 7, not block_ids[1][0]=2.
    assert store.puts[mamba_key] == [10_000 + mamba_cow_block * 512]


def test_offload_syncs_event_before_put():
    """An offload-carrying meta synchronizes its CoW-fence event before the
    store put reads the blocks, then completes in one pass and drains the
    completion counter."""
    full = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    mamba = mamba_layer(
        block_size=16,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        enable_prefix_caching=True,
    )
    groups = [
        make_kv_cache_group(["L0"], full),
        make_kv_cache_group(["L1"], mamba),
    ]
    coord = MooncakeStoreCoordinator(
        groups,
        scheduler_block_size=16,
        hash_block_size=4,
        enable_partial_hash_hits=True,
    )
    event = MagicMock()

    class _FencedStore(_DictStore):
        def batch_put_from_multi_buffers(self, keys, addrs, sizes, *a, **k):
            assert event.synchronize.called, "put must run after the event sync"
            return super().batch_put_from_multi_buffers(keys, addrs, sizes, *a, **k)

    store = _FencedStore()
    token_dbs = []
    for g_idx in range(2):
        db = ChunkedTokenDatabase(
            KeyMetadata("m", 0, 0, 0, (0, 1), group_id=g_idx),
            chunk_size=16,
            hash_block_size=4,
        )
        db.set_kv_caches_base_addr([g_idx * 10_000])
        db.set_block_len([512])
        token_dbs.append(db)

    send = KVCacheStoreSendingThread(
        store_service=MooncakeStoreService(store),
        coord=coord,
        token_databases=token_dbs,
        block_size=16,
        tp_rank=0,
        group_put_steps=[1, 1],
        kv_role="kv_both",
        ready_event=threading.Event(),
        replicate_config=MagicMock(),
    )

    hs = [BlockHash(bytes([i + 1]) * 4) for i in range(3)]
    req = ReqMeta(
        req_id="r1",
        token_len_chunk=0,
        block_ids=([1], [2]),
        block_hashes=hs,
        can_save=True,
        num_prompt_tokens=12,
        completed_token_len=12,
        store_job_id=1,
        boundary_puts=[BoundaryPut(1, 7, 8)],
    )
    req.current_event = event

    send.add_request(_resolve_partial_tail(send, req))
    send._handle_request(send.request_queue.get())
    assert send.request_queue.qsize() == 0
    assert store._data
    assert send.stored_requests["r1"] == set()
    event.synchronize.assert_called_once()


def test_sub_block_partial_tail_offload_covers_smaller_group_blocks():
    """The K3-shaped 900/128/1536 scenario scaled to 12/4/16, with a
    full-attention group whose block (4) is smaller than the lcm (16): the
    offload must persist every FA block up to the boundary — the normal save
    floors to the lcm, so those blocks are otherwise never written and the
    consumer's per-group lookup would miss. The mamba boundary block still
    reads the core-provided CoW target. The 12-token prompt's resend-safe
    checkpoint is 8, leaving two attention blocks to save."""
    full = AttentionSpec(block_size=4, num_kv_heads=8, head_size=64, dtype=None)
    mamba = mamba_layer(
        block_size=16,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        enable_prefix_caching=True,
    )
    groups = [
        make_kv_cache_group(["L0"], full),
        make_kv_cache_group(["L1"], mamba),
    ]
    coord = MooncakeStoreCoordinator(
        groups,
        scheduler_block_size=16,
        hash_block_size=4,
        enable_partial_hash_hits=True,
    )
    assert coord.enable_partial_hash_hits

    class _RecordingStore(_DictStore):
        def __init__(self):
            super().__init__()
            self.puts: dict[str, list[int]] = {}

        def batch_put_from_multi_buffers(self, keys, addrs, sizes, *a, **k):
            for key, addr in zip(keys, addrs):
                self.puts[key] = addr
            return super().batch_put_from_multi_buffers(keys, addrs, sizes, *a, **k)

    store = _RecordingStore()
    token_dbs = []
    for g_idx, block_size in enumerate([4, 16]):
        db = ChunkedTokenDatabase(
            KeyMetadata("m", 0, 0, 0, (0, 1), group_id=g_idx),
            chunk_size=block_size,
            hash_block_size=4,
        )
        db.set_kv_caches_base_addr([g_idx * 10_000])
        db.set_block_len([512])
        token_dbs.append(db)

    send = KVCacheStoreSendingThread(
        store_service=MooncakeStoreService(store),
        coord=coord,
        token_databases=token_dbs,
        block_size=16,
        tp_rank=0,
        group_put_steps=[1, 1],
        kv_role="kv_both",
        ready_event=threading.Event(),
        replicate_config=MagicMock(),
    )

    hs = [BlockHash(bytes([i + 1]) * 4) for i in range(3)]  # 3 hash units = 12 tok
    mamba_cow_block = 7
    req = ReqMeta(
        req_id="r2",
        token_len_chunk=0,
        block_ids=([1, 2, 3], [4]),
        block_hashes=hs,
        can_save=True,
        num_prompt_tokens=12,
        completed_token_len=12,
        boundary_puts=[BoundaryPut(1, mamba_cow_block, 8)],
    )

    send._maybe_offload_boundary_states(_resolve_partial_tail(send, req))

    # FA (block 4): full blocks ending at 4 and 8, keyed by their normal
    # block-end hashes; mamba (block 16): the partial boundary block under
    # the boundary sub-hash, read from the CoW target.
    expected = {
        token_dbs[0].store_layout.key_for(0, hs[0]): [1 * 512],
        token_dbs[0].store_layout.key_for(0, hs[1]): [2 * 512],
        token_dbs[1].store_layout.key_for(0, hs[1]): [10_000 + mamba_cow_block * 512],
    }
    assert store.puts == expected


@pytest.mark.cpu_test
@pytest.mark.parametrize("num_lookahead", [0, 1, 5])
def test_worker_lookup_hits_sub_block_partial_tail(num_lookahead):
    """worker.lookup must query sub-block keys when partial hash hits are on.

    Regression test: `lookup` hard-coded `fine_grained = False`, so the
    partial tail's sub-block keys were never probed and partial prefix hits
    silently returned 0 while the store side kept writing them. Here the
    mamba block (16) exceeds the hash unit (4), so `enable_partial_hash_hits`
    is on and the lookup must find the stored boundary at 8.
    """
    full = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    mamba = mamba_layer(
        block_size=16,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        enable_prefix_caching=True,
    )
    cfg = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[
            KVCacheTensor(
                size=4 * full.page_size_bytes,
                layers=["L0"],
                layer_stride=4 * full.page_size_bytes,
                block_stride=full.page_size_bytes,
            ),
            KVCacheTensor(
                size=4 * mamba.spec.page_size_bytes,
                layers=["L1"],
                layer_stride=4 * mamba.spec.page_size_bytes,
                block_stride=mamba.spec.page_size_bytes,
            ),
        ],
        kv_cache_groups=[
            make_kv_cache_group(["L0"], full),
            make_kv_cache_group(["L1"], mamba),
        ],
        # The hit alignment the engine core resolves for this config.
        cache_hit_alignment_tokens=4,
    )
    vllm_config = _minimal_vllm_config(cache_block_size=16)
    vllm_config.num_hash_lookahead_tokens = num_lookahead
    # Hash unit 4 < mamba block 16 -> partial hash hits are enabled.
    vllm_config.cache_config.prefix_match_unit = 4
    store = _DictStore()

    worker = _build_worker_with_dict_store(vllm_config, cfg, store)
    worker.tp_size = 1
    worker.pp_size = 1
    worker.num_kv_head = 8
    assert worker.coord.num_hash_lookahead_tokens == num_lookahead
    assert worker.coord.enable_partial_hash_hits

    _register_block_caches(worker, cfg)

    send_thread = KVCacheStoreSendingThread(
        store_service=MooncakeStoreService(store),
        token_databases=worker.token_dbs,
        block_size=worker.block_size,
        coord=worker.coord,
        tp_rank=0,
        group_put_steps=[1, 1],
        kv_role="kv_both",
        ready_event=threading.Event(),
        replicate_config=MagicMock(),
    )

    # Keep checkpoint 8 while moving the prompt beyond its lookahead window.
    prompt_len = max(12, 8 + num_lookahead)
    hs = [
        BlockHash(bytes([i + 1]) * 4) for i in range((prompt_len - num_lookahead) // 4)
    ]
    req = ReqMeta(
        req_id="r0",
        token_len_chunk=0,
        block_ids=([1], [2]),
        block_hashes=hs,
        can_save=True,
        num_prompt_tokens=prompt_len,
        completed_token_len=prompt_len,
        boundary_puts=[BoundaryPut(1, 7, 8)],
    )
    send_thread._maybe_offload_boundary_states(_resolve_partial_tail(send_thread, req))

    worker.store = store

    assert worker.lookup(num_tokens=prompt_len + 1, block_hashes=hs).hit_length == 8


def test_worker_setup_tolerates_finer_scratch_group():
    """Setup and lookup must tolerate a non-prefix-cacheable scratch group.

    Regression: GLM-5.3-Flash carries a kpool-tail scratch group whose block
    size (`index_kpool` tokens) is finer than the hash unit, so the
    coordinator's divisibility assert and the scratch group's
    `ChunkedTokenDatabase` both rejected worker setup for any hash unit the
    scratch block does not divide. Scratch groups never participate in
    store/load/lookup, so setup must skip them and lookup must still hit
    stored sub-block boundaries on the participating groups.
    """
    full = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    mamba = mamba_layer(
        block_size=16,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        enable_prefix_caching=True,
    )
    # Scratch block 4 is not divisible by the hash unit 8 below.
    scratch = circular_buffer_layer(
        block_size=4,
        num_kv_heads=2,
        head_size=64,
        head_size_v=0,
        dtype=torch.bfloat16,
    )
    cfg = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[
            KVCacheTensor(
                size=4 * full.page_size_bytes,
                layers=["L0"],
                layer_stride=4 * full.page_size_bytes,
                block_stride=full.page_size_bytes,
            ),
            KVCacheTensor(
                size=4 * mamba.spec.page_size_bytes,
                layers=["L1"],
                layer_stride=4 * mamba.spec.page_size_bytes,
                block_stride=mamba.spec.page_size_bytes,
            ),
            KVCacheTensor(
                size=4 * scratch.spec.page_size_bytes,
                layers=["L2"],
                layer_stride=4 * scratch.spec.page_size_bytes,
                block_stride=scratch.spec.page_size_bytes,
            ),
        ],
        kv_cache_groups=[
            make_kv_cache_group(["L0"], full),
            make_kv_cache_group(["L1"], mamba),
            make_kv_cache_group(["L2"], scratch),
        ],
        # The hit alignment the engine core resolves for this config.
        cache_hit_alignment_tokens=8,
    )
    vllm_config = _minimal_vllm_config(cache_block_size=16)
    # Hash unit 8 divides the participating groups (16) but not the scratch
    # group (4); mamba block 16 > 8 keeps partial hash hits on.
    vllm_config.cache_config.prefix_match_unit = 8
    store = _DictStore()

    worker = _build_worker_with_dict_store(vllm_config, cfg, store)
    worker.tp_size = 1
    worker.pp_size = 1
    worker.num_kv_head = 8
    assert worker.coord.enable_partial_hash_hits
    # Only the participating full-attention and Mamba groups are registered.
    assert len(worker.token_dbs) == 2
    assert all(db.hash_block_size == 8 for db in worker.token_dbs)

    _register_block_caches(worker, cfg)

    send_thread = KVCacheStoreSendingThread(
        store_service=MooncakeStoreService(store),
        token_databases=worker.token_dbs,
        block_size=worker.block_size,
        coord=worker.coord,
        tp_rank=0,
        group_put_steps=[1, 1],
        kv_role="kv_both",
        ready_event=threading.Event(),
        replicate_config=MagicMock(),
        group_participates=[True, True],
    )

    # Persist a hash-aligned tail within the 16-token physical block.
    hs = [BlockHash(bytes([i + 1]) * 8) for i in range(3)]
    req = ReqMeta(
        req_id="r0",
        token_len_chunk=0,
        block_ids=([1], [2]),
        block_hashes=hs,
        can_save=True,
        num_prompt_tokens=12,
        completed_token_len=12,
        boundary_puts=[BoundaryPut(1, 7, 8)],
    )
    send_thread._maybe_offload_boundary_states(_resolve_partial_tail(send_thread, req))

    worker.store = store

    # A 13-token prompt sharing the prefix must hit the first hash unit.
    assert worker.lookup(num_tokens=13, block_hashes=hs).hit_length == 8
    # The scratch group's namespace never enters the store.
    assert not any("@group:2" in key for key in store._data)


def test_ring_scratch_group_is_never_stored_and_does_not_block_hits():
    """A per-request ring group (CircularBufferManager, capacity as block_size)
    sits beside the paged group: worker setup tolerates its block size (the
    DeepSeek-V4.1 compressor ring is 8 rows), saving a request stores paged
    blocks only, and lookup hits on the paged group alone."""
    full = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    ring = circular_buffer_layer(
        block_size=8, num_kv_heads=1, head_size=64, head_size_v=0, dtype=torch.uint8
    )
    cfg = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[
            KVCacheTensor(
                size=4 * full.page_size_bytes,
                layers=["L0"],
                layer_stride=4 * full.page_size_bytes,
                block_stride=full.page_size_bytes,
            ),
            KVCacheTensor(
                size=4 * ring.spec.page_size_bytes,
                layers=["L1"],
                layer_stride=4 * ring.spec.page_size_bytes,
                block_stride=ring.spec.page_size_bytes,
            ),
        ],
        kv_cache_groups=[
            make_kv_cache_group(["L0"], full),
            make_kv_cache_group(["L1"], ring),
        ],
    )
    vllm_config = _minimal_vllm_config(cache_block_size=16)
    store = _DictStore()

    worker = _build_worker_with_dict_store(vllm_config, cfg, store)
    worker.tp_size = 1
    worker.pp_size = 1
    worker.num_kv_head = 8
    assert len(worker.token_dbs) == 1
    assert worker.token_dbs[0].hash_block_size == 16

    raw_full = torch.zeros(4 * full.page_size_bytes, dtype=torch.int8)
    raw_ring = torch.zeros(4 * ring.spec.page_size_bytes, dtype=torch.int8)
    kv_caches = {
        "L0": dense_kv_cache_views(raw_full, full, 4, 1, KVCacheLayout.LBNHC)[0],
        "L1": dense_kv_cache_views(raw_ring, ring.spec, 4, 1, KVCacheLayout.LBNHC)[0],
    }

    def _fake_thread_init(*args, **kwargs):
        for v in list(args) + list(kwargs.values()):
            if isinstance(v, threading.Event):
                v.set()
        m = MagicMock()
        m.start = lambda: None
        return m

    with (
        patch.object(
            mooncake_store_worker,
            "KVCacheStoreSendingThread",
            side_effect=_fake_thread_init,
        ),
        patch.object(
            mooncake_store_worker,
            "KVCacheStoreRecvingThread",
            side_effect=_fake_thread_init,
        ),
    ):
        worker.register_kv_caches(kv_caches)

    send_thread = KVCacheStoreSendingThread(
        store_service=MooncakeStoreService(store),
        token_databases=worker.token_dbs,
        block_size=worker.block_size,
        coord=worker.coord,
        tp_rank=worker.tp_rank,
        group_put_steps=worker._group_tp_replication_factors,
        kv_role=worker.kv_role,
        ready_event=threading.Event(),
        enable_kv_event=False,
        group_participates=[True],
    )
    hs = [BlockHash(bytes([i + 1]) * 4) for i in range(4)]
    save_req = ReqMeta(
        req_id="r0",
        token_len_chunk=64,
        # Scheduler metadata is projected to the participating store groups.
        block_ids=([1, 2, 3, 4],),
        block_hashes=hs,
        can_save=True,
        store_job_id=1,
    )
    send_thread.add_request(save_req)
    send_thread._handle_request(send_thread.request_queue.get())
    worker.store = store

    assert worker.lookup(num_tokens=65, block_hashes=hs).hit_length == 64
    assert not any("@group:1" in key for key in store._data)


class _LeaseTrackingStore(_DictStore):
    """Dict store that tells lease-free probes from leasing existence checks.

    `batch_probe_key` grants no lease; `batch_is_exist` leases every key it
    finds. Each leasing call is recorded separately, and `evictions` holds
    keys to drop just before each successive leasing call, as evictions between
    probe and lease would.
    """

    def __init__(self):
        super().__init__()
        self.probed: list[str] = []
        self.lease_calls: list[list[str]] = []
        self.evictions: list[set[str]] = []

    def batch_probe_key(self, keys):
        self.probed.extend(keys)
        return [1 if k in self._data else 0 for k in keys]

    def batch_is_exist(self, keys):
        if self.evictions:
            for key in self.evictions.pop(0):
                self._data.pop(key, None)
        self.lease_calls.append(list(keys))
        return super().batch_is_exist(keys)


def _full_plus_mamba_worker(store, *, partial_hash_hits=False):
    """Full-attention + align-mode Mamba worker on `store`."""
    full = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    mamba = mamba_layer(
        block_size=16,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        enable_prefix_caching=True,
    )
    cfg = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[
            KVCacheTensor(
                size=8 * full.page_size_bytes,
                layers=["L0"],
                layer_stride=8 * full.page_size_bytes,
                block_stride=full.page_size_bytes,
            ),
            KVCacheTensor(
                size=8 * mamba.spec.page_size_bytes,
                layers=["L1"],
                layer_stride=8 * mamba.spec.page_size_bytes,
                block_stride=mamba.spec.page_size_bytes,
            ),
        ],
        kv_cache_groups=[
            make_kv_cache_group(["L0"], full),
            make_kv_cache_group(["L1"], mamba),
        ],
        # The hit alignment the engine core resolves for 4-token hash units.
        **({"cache_hit_alignment_tokens": 4} if partial_hash_hits else {}),
    )
    vllm_config = _minimal_vllm_config(cache_block_size=16)
    if partial_hash_hits:
        # Hash unit 4 < Mamba block 16 enables partial hash hits.
        vllm_config.cache_config.prefix_match_unit = 4
    worker = _build_worker_with_dict_store(vllm_config, cfg, store)
    _register_block_caches(worker, cfg)
    return worker


def _store_keys(worker, g_idx, block_hash):
    return [
        PoolKey.build_key_string(prefix, block_hash.hex())
        for prefix in worker._lookup_key_prefixes[g_idx]
    ]


def _store_full_history(worker, store):
    """Store every block and every block-boundary Mamba state of a 64-token
    prefix, as earlier turns of a conversation would."""
    hs = [BlockHash(bytes([i + 1]) * 4) for i in range(4)]
    for g_idx in range(2):
        for h in hs:
            for key in _store_keys(worker, g_idx, h):
                store._data[key] = b"x"
    return hs


@pytest.mark.parametrize("earlier_state", [False, True])
def test_exact_end_hit_keeps_attention_page_for_earlier_state(earlier_state):
    """Storing the Mamba state at the prompt end must not hide an earlier
    state whose attention is stored only under the end page's hash."""
    store = _DictStore()
    worker = _full_plus_mamba_worker(store, partial_hash_hits=True)
    hs = [BlockHash(bytes([i + 1]) * 4) for i in range(4)]
    for key in _store_keys(worker, 0, hs[-1]):
        store._data[key] = b"x"
    if earlier_state:
        for key in _store_keys(worker, 1, hs[1]):
            store._data[key] = b"x"
    before = worker.lookup(16, hs)
    for key in _store_keys(worker, 1, hs[-1]):
        store._data[key] = b"x"
    after = worker.lookup(16, hs)

    assert before == after
    assert after.hit_length == (8 if earlier_state else 0)
    if earlier_state:
        assert [(b.group_id, b.num_tokens) for b in after.tail_key_boundaries] == [
            (0, 16),
            (1, 8),
        ]


def test_lookup_leases_every_probed_key_by_default():
    """Without the flag, the lookup leases every candidate it finds, including
    the Mamba states at earlier block boundaries."""
    store = _LeaseTrackingStore()
    worker = _full_plus_mamba_worker(store)
    hs = _store_full_history(worker, store)

    assert worker.lookup(num_tokens=65, block_hashes=hs).hit_length == 64

    assert not store.probed
    assert set(_store_keys(worker, 1, hs[0])) <= set(store.lease_calls[0])


def test_selective_lease_leases_only_loaded_keys(monkeypatch):
    """The lookup probes the whole prefix lease-free and leases only what the
    hit loads: every full-attention block and the Mamba state at the tail."""
    monkeypatch.setenv("VLLM_MOONCAKE_STORE_SELECTIVE_LEASE", "1")
    store = _LeaseTrackingStore()
    worker = _full_plus_mamba_worker(store)
    hs = _store_full_history(worker, store)

    assert worker.lookup(num_tokens=65, block_hashes=hs).hit_length == 64

    full_keys = [k for h in hs for k in _store_keys(worker, 0, h)]
    mamba_keys = [k for h in hs for k in _store_keys(worker, 1, h)]
    assert set(full_keys + mamba_keys) <= set(store.probed)
    assert len(store.lease_calls) == 1
    assert sorted(store.lease_calls[0]) == sorted(
        full_keys + _store_keys(worker, 1, hs[-1])
    )
    stats = worker.get_kv_connector_stats().reduce()
    assert stats["lookup_lease_count"] == 1
    assert stats["lookup_lease_error_count"] == 0


def test_selective_lease_leases_shorter_hit_after_eviction(monkeypatch):
    """A tail state evicted between probe and lease shortens the hit, and the
    shorter hit is leased in a second call."""
    monkeypatch.setenv("VLLM_MOONCAKE_STORE_SELECTIVE_LEASE", "1")
    store = _LeaseTrackingStore()
    worker = _full_plus_mamba_worker(store)
    hs = _store_full_history(worker, store)
    store.evictions = [set(_store_keys(worker, 1, hs[3]))]

    assert worker.lookup(num_tokens=65, block_hashes=hs).hit_length == 48

    assert len(store.lease_calls) == 2
    assert sorted(store.lease_calls[1]) == sorted(
        [k for h in hs[:3] for k in _store_keys(worker, 0, h)]
        + _store_keys(worker, 1, hs[2])
    )


def test_selective_lease_returns_no_hit_while_evictions_continue(monkeypatch):
    """When every lease round finds an eviction, the lookup reports no hit
    rather than a hit whose tail was never leased."""
    monkeypatch.setenv("VLLM_MOONCAKE_STORE_SELECTIVE_LEASE", "1")
    store = _LeaseTrackingStore()
    worker = _full_plus_mamba_worker(store)
    hs = _store_full_history(worker, store)
    store.evictions = [
        set(_store_keys(worker, 1, hs[3])),
        set(_store_keys(worker, 1, hs[2])),
    ]

    assert worker.lookup(num_tokens=65, block_hashes=hs).hit_length == 0


def test_selective_lease_treats_error_results_as_failed_lease(monkeypatch):
    """Per-key error codes from the lease RPC report no hit and an error,
    instead of shortening the hit as evictions would."""
    monkeypatch.setenv("VLLM_MOONCAKE_STORE_SELECTIVE_LEASE", "1")
    store = _LeaseTrackingStore()
    worker = _full_plus_mamba_worker(store)
    hs = _store_full_history(worker, store)
    monkeypatch.setattr(store, "batch_is_exist", lambda keys: [-900] * len(keys))

    assert worker.lookup(num_tokens=65, block_hashes=hs).hit_length == 0
    assert worker.get_kv_connector_stats().reduce()["lookup_lease_error_count"] == 1


def test_selective_lease_reports_no_hit_when_lease_raises(monkeypatch):
    """A lease RPC that raises reports no hit, as a failed lookup does."""
    monkeypatch.setenv("VLLM_MOONCAKE_STORE_SELECTIVE_LEASE", "1")
    store = _LeaseTrackingStore()
    worker = _full_plus_mamba_worker(store)
    hs = _store_full_history(worker, store)

    def _fail(_keys):
        raise RuntimeError("master unreachable")

    monkeypatch.setattr(store, "batch_is_exist", _fail)

    assert worker.lookup(num_tokens=65, block_hashes=hs).hit_length == 0


def test_selective_lease_covers_every_key_the_load_reads(monkeypatch):
    """Every key the receive thread reads for the hit was leased by the
    lookup, so the two key walks cannot drift apart."""
    monkeypatch.setenv("VLLM_MOONCAKE_STORE_SELECTIVE_LEASE", "1")
    store = _LeaseTrackingStore()
    worker = _full_plus_mamba_worker(store)
    hs = _store_full_history(worker, store)
    hit = worker.lookup(num_tokens=65, block_hashes=hs)

    read_keys: list[str] = []

    class _CapturingStore:
        def batch_get_into_multi_buffers(self, keys, addrs, sizes):
            read_keys.extend(keys)
            return [0] * len(keys)

    recv = KVCacheStoreRecvingThread(
        store_service=MooncakeStoreService(_CapturingStore()),
        token_databases=worker.token_dbs,
        block_size=worker.block_size,
        tp_rank=0,
        ready_event=threading.Event(),
        coord=worker.coord,
    )
    recv.request_queue.put(
        ReqMeta(
            req_id="r0",
            token_len_chunk=hit.hit_length,
            block_ids=([0, 1, 2, 3], [0, 1, 2, 3]),
            block_hashes=hs,
            load_spec=LoadSpec(
                vllm_cached_tokens=0,
                kvpool_cached_tokens=hit.hit_length,
                can_load=True,
                token_len=hit.hit_length,
                tail_key_boundaries=hit.tail_key_boundaries,
            ),
        )
    )
    recv._handle_request(recv.request_queue.get())

    assert read_keys
    assert set(read_keys) <= set(store.lease_calls[0])


def test_selective_lease_with_partial_hash_hits(monkeypatch):
    """With sub-block hash units, the lease keys the partial tail chunk by its
    stored boundary, exactly as it was saved."""
    monkeypatch.setenv("VLLM_MOONCAKE_STORE_SELECTIVE_LEASE", "1")
    store = _LeaseTrackingStore()
    worker = _full_plus_mamba_worker(store, partial_hash_hits=True)
    assert worker.coord.enable_partial_hash_hits

    send_thread = KVCacheStoreSendingThread(
        store_service=MooncakeStoreService(store),
        token_databases=worker.token_dbs,
        block_size=worker.block_size,
        coord=worker.coord,
        tp_rank=0,
        group_put_steps=[1, 1],
        kv_role="kv_both",
        ready_event=threading.Event(),
        replicate_config=MagicMock(),
    )
    # A 12-token prompt leaves a resend-safe sub-block checkpoint at 8.
    hs = [BlockHash(bytes([i + 1]) * 4) for i in range(5)]
    req = ReqMeta(
        req_id="r0",
        token_len_chunk=0,
        block_ids=([1], [2]),
        block_hashes=hs,
        can_save=True,
        num_prompt_tokens=12,
        completed_token_len=12,
        boundary_puts=[BoundaryPut(1, 7, 8)],
    )
    send_thread._maybe_offload_boundary_states(_resolve_partial_tail(send_thread, req))
    store.lease_calls.clear()

    assert worker.lookup(num_tokens=13, block_hashes=hs).hit_length == 8
    assert sorted(store.lease_calls[0]) == sorted(store._data)


def test_selective_lease_requires_probe_support(monkeypatch):
    """Enabling the flag on a Mooncake without `batch_probe_key` fails at
    startup instead of silently leasing every key."""
    monkeypatch.setenv("VLLM_MOONCAKE_STORE_SELECTIVE_LEASE", "1")
    with pytest.raises(RuntimeError, match="batch_probe_key"):
        _full_plus_mamba_worker(_DictStore())
