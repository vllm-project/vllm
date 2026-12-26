# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generic KVP: layers see every rank's pages; only new writes persist."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import vllm.v1.worker.gpu.generic_kvp as kvp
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
    monkeypatch.setattr(kvp, "_size", SIZE)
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
    runtime = kvp.GenericKVP(config, kv_caches, layers, block_tables, 0, set())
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


def test_kv_cache_fraction_reserves_sharded_scratch_only(monkeypatch) -> None:
    """Each sharded cache shape costs `N` pages of scratch per block; a
    replicated cache (e.g. a sliding window) shares blocks but needs none."""
    monkeypatch.setattr(kvp, "_size", SIZE)
    page = SPEC.page_size_bytes
    specs = dict.fromkeys(NAMES, SPEC)
    assert kvp.generic_kvp_kv_cache_fraction(specs) == pytest.approx(
        2 * page / (2 * page + SIZE * page)
    )
    replicated = SPEC.__class__(
        block_size=PAGE_TOKENS,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.uint8,
        dcp_sharded=False,
    )
    mixed = {NAMES[0]: SPEC, NAMES[1]: replicated}
    assert kvp.generic_kvp_kv_cache_fraction(mixed) == pytest.approx(
        page / (page + SIZE * page)
    )
