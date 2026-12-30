# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generic KVP: layers see every rank's pages; only new writes persist."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import vllm.v1.worker.gpu.generic_kvp as kvp
from vllm.config import CUDAGraphMode, ParallelConfig
from vllm.config.parallel import ParallelGroup
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.kv_cache_interface import MLAAttentionSpec

SIZE = 2
RANK = 1
NUM_BLOCKS = 8
PAGE_TOKENS = 4
NAMES = ["model.layers.0.self_attn.attn", "model.layers.1.self_attn.attn"]
SPEC = MLAAttentionSpec(
    block_size=PAGE_TOKENS, num_kv_heads=1, head_size=8, dtype=torch.uint8
)
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")


class _Layer(SimpleNamespace):
    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        self.kv_cache = kv_cache


def _build(monkeypatch, layers: dict[str, _Layer]):
    """A rank-RANK runtime over a 2-layer cache whose page (b, r) holds
    [r, layer, b]. Requests 2 and 0 share block 3 (a full prefix block) and
    append to blocks 5 and 6."""
    # Like the real KV cache: every layer's cache is a view into one allocation.
    backing = torch.zeros(NUM_BLOCKS, len(NAMES), 4, 8, dtype=torch.uint8).cuda()
    kv_caches = {name: backing[:, i] for i, name in enumerate(NAMES)}
    for i, name in enumerate(NAMES):
        kv_caches[name][:, 0, 1] = i
        kv_caches[name][:, 0, 2] = torch.arange(NUM_BLOCKS, device="cuda")
    # Peers hold copies of this rank's allocation, tagged by their rank.
    peers = [backing if r == RANK else backing.clone() for r in range(SIZE)]
    for r, peer in enumerate(peers):
        peer[:, :, 0, 0] = r
    handle = SimpleNamespace(
        buffer_ptrs=[p.data_ptr() for p in peers],
        buffer_size=backing.nbytes,
        rank=RANK,
        barrier=lambda: None,
    )
    monkeypatch.setattr(kvp.torch.distributed, "get_rank", lambda: RANK)
    monkeypatch.setattr(kvp.torch.distributed, "new_group", lambda *a, **k: None)
    monkeypatch.setattr(kvp.symm_mem, "rendezvous", lambda *a: handle)
    group = SimpleNamespace(
        layer_names=NAMES, dcp_sharded=True, kv_cache_specs=dict.fromkeys(NAMES, SPEC)
    )
    config = SimpleNamespace(kv_cache_groups=[group], num_blocks=NUM_BLOCKS)
    # Block tables hold each block's kernel blocks b * SIZE + r.
    tables = torch.zeros(4, 8, dtype=torch.int32, device="cuda")
    num_blocks = np.zeros((1, 4), dtype=np.int32)
    for req, blocks in {2: [3, 5], 0: [3, 6]}.items():
        kernel_blocks = [b * SIZE + r for b in blocks for r in range(SIZE)]
        tables[req, : len(kernel_blocks)] = torch.tensor(kernel_blocks)
        num_blocks[0, req] = len(kernel_blocks)
    block_tables = SimpleNamespace(
        block_tables=[SimpleNamespace(gpu=tables)],
        num_blocks=SimpleNamespace(np=num_blocks),
        block_sizes=[PAGE_TOKENS * SIZE],
        blocks_per_kv_block=[SIZE],
    )
    runtime = kvp.GenericKVP(config, kv_caches, layers, block_tables, 0, set(), SIZE)
    num_computed = np.zeros(4, dtype=np.int32)
    num_computed[[2, 0]] = PAGE_TOKENS * SIZE
    batch = SimpleNamespace(
        idx_mapping_np=np.array([2, 0]), num_scheduled_tokens=np.array([3, 2])
    )
    runtime.prepare(batch, num_computed)
    return runtime, kv_caches


def _assert_pages(
    cache: torch.Tensor, layer: int, blocks: tuple[int, ...] = (3, 5, 6)
) -> None:
    for block in blocks:
        for rank in range(SIZE):
            assert cache[block * SIZE + rank, 0, :3].tolist() == [rank, layer, block]


@requires_cuda
@pytest.mark.parametrize("copy_ctas", [1, 64])
def test_layers_see_all_pages_and_persist_new_writes(monkeypatch, copy_ctas):
    monkeypatch.setattr(kvp, "_COPY_CTAS", copy_ctas)
    layers = {name: _Layer() for name in NAMES}
    runtime, kv_caches = _build(monkeypatch, layers)
    scratch = layers[NAMES[0]].kv_cache
    assert scratch is layers[NAMES[1]].kv_cache
    assert scratch.shape == (NUM_BLOCKS * SIZE, 4, 8)
    for index, name in enumerate(NAMES):
        runtime.acquire(name)
        # Only already-computed block 3 is pulled; uncomputed blocks 5 and 6 are
        # written by this step before attention reads them.
        _assert_pages(scratch, index, blocks=(3,))
        # The layer writes every page of its new blocks; only new blocks' own
        # pages persist.
        for block in (3, 5, 6):
            if block != 3:
                for rank in range(SIZE):
                    scratch[block * SIZE + rank, 0, :3] = torch.tensor(
                        [rank, index, block], dtype=torch.uint8, device="cuda"
                    )
            scratch[block * SIZE : (block + 1) * SIZE, 1] = 7
        runtime.release(name)
        # Releasing a layer starts pulling the next; the last ends the forward.
        assert runtime.index == (1 if index == 0 else None)
        assert kvp.get_generic_kvp() is (runtime if index == 0 else None)
    torch.accelerator.synchronize()
    for name in NAMES:
        persistent = kv_caches[name]
        assert (persistent[[5, 6], 1] == 7).all()
        assert (persistent[3, 1] == 0).all()
        assert (persistent[:, 0, 0] == RANK).all()


@requires_cuda
def test_block_tables_kernel_block_size_expansion() -> None:
    from vllm.v1.worker.gpu.block_table import BlockTables

    bt = BlockTables(
        block_sizes=[256],
        kernel_block_sizes=[64],
        max_num_reqs=4,
        max_num_batched_tokens=512,
        max_num_blocks_per_group=[4],
        device=torch.device("cuda"),
    )
    assert bt.blocks_per_kv_block == [4]
    assert bt.block_tables[0].gpu.shape == (4, 16)
    bt.append_block_ids(req_index=1, new_block_ids=([3, 7],), overwrite=True)
    bt.apply_staged_writes()
    assert bt.block_tables[0].gpu[1, :8].tolist() == [12, 13, 14, 15, 28, 29, 30, 31]
    slots = bt.compute_slot_mappings(
        torch.tensor([1], dtype=torch.int32, device="cuda"),
        torch.tensor([0, 5], dtype=torch.int32, device="cuda"),
        torch.tensor([0, 63, 64, 255, 256], dtype=torch.int32, device="cuda"),
        num_tokens_padded=5,
    )
    assert slots[0, :5].tolist() == [
        12 * 64,
        12 * 64 + 63,
        13 * 64,
        15 * 64 + 63,
        28 * 64,
    ]


def test_scratch_bytes_count_each_sharded_cache_shape_once() -> None:
    """Groups that share storage and a cache shape share one scratch cache of `N`
    pages per block; replicated caches (e.g. a sliding window) need none."""
    page = kvp._page_stride(SPEC)
    replicated = replace(SPEC, dcp_sharded=False)
    groups = [
        SimpleNamespace(dcp_sharded=True, kv_cache_specs={NAMES[0]: SPEC}),
        SimpleNamespace(dcp_sharded=True, kv_cache_specs={NAMES[1]: SPEC}),
        SimpleNamespace(dcp_sharded=False, kv_cache_specs={"swa": replicated}),
    ]
    assert kvp.generic_kvp_scratch_bytes_per_block(groups, SIZE) == SIZE * page


def test_scratch_pages_keep_the_padded_page_stride() -> None:
    """DeepSeek-V4's compressed cache pads pages to 576 B for FlashMLA; a block
    alignment of whole kernel blocks must not pad the scratch page further."""
    spec = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=584,
        dtype=torch.uint8,
        tokens_per_state=4,
        alignment=576,
        block_stride_alignment=MultipleOf(256),
    )
    assert kvp._page_stride(spec) == spec.page_size_bytes == 37440


def test_gather_runs_layers_as_dcp_1_on_the_original_tp() -> None:
    """The gather keeps DCP's sharded KV cache layout only: per-group DCP sizes
    and queries replicated across the DCP group must not survive."""
    parallel = ParallelConfig(
        tensor_parallel_size=2,
        decode_context_parallel_size=2,
        decode_context_parallel_group_sizes={ParallelGroup.INDEXER: 2},
        tensor_parallel_group_sizes={ParallelGroup.Q_PROJ: 1},
        dcp_gather=True,
    )
    config = SimpleNamespace(
        parallel_config=parallel,
        model_config=SimpleNamespace(enable_sleep_mode=False),
        speculative_config=None,
        kv_transfer_config=None,
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.PIECEWISE),
    )
    kvp.maybe_enter_generic_kvp_mode(config)
    assert parallel.dcp_gather_size == parallel.kv_cache_dcp_size == 2
    assert parallel.max_dcp_size == 1
    for group in ParallelGroup:
        sizes = parallel.for_group(group)
        assert sizes.tensor_parallel_size == 2
        assert sizes.decode_context_parallel_size == 1
