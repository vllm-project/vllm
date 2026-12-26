# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The KV exchange between PCP ranks, on the Triton interpreter."""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

BLOCKS, BLOCK_SIZE, HEAD_DIM, ROWS = 5, 32, 128, 3
_IN_CHILD = os.environ.get("TRITON_INTERPRET") == "1"


def test_exchange_on_interpreter():
    """Triton reads TRITON_INTERPRET on import, so run the cases in a child."""
    if _IN_CHILD:
        pytest.skip("already in the child")
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__]
    result = subprocess.run(command, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-4000:]


def _attns(tiled: bool, mla_bytes: int):
    attns = []
    for layer in range(3):
        indexer = None
        if layer != 1:
            k_cache = torch.zeros(BLOCKS, BLOCK_SIZE, HEAD_DIM + 4, dtype=torch.uint8)
            indexer = SimpleNamespace(
                head_dim=HEAD_DIM,
                k_cache=SimpleNamespace(kv_cache=k_cache, uses_shuffled_layout=tiled),
            )
        attns.append(
            SimpleNamespace(
                layer_name=f"layers.{layer}",
                kv_cache=torch.zeros(BLOCKS, BLOCK_SIZE, mla_bytes, dtype=torch.uint8),
                indexer=indexer,
                skip_topk=False,
            )
        )
    return attns


def _caches(attns) -> list[torch.Tensor]:
    return [attn.kv_cache for attn in attns] + [
        attn.indexer.k_cache.kv_cache for attn in attns if attn.indexer is not None
    ]


def _index_row(cache: torch.Tensor, slot: int, tiled: bool) -> torch.Tensor:
    """A view-free reference of where the fused kernel stores one row."""
    block = cache[slot // BLOCK_SIZE].flatten()
    offset = slot % BLOCK_SIZE
    byte = torch.arange(HEAD_DIM)
    if tiled:
        at = (
            offset // 16 * 16 * HEAD_DIM
            + offset % 16 * 16
            + byte // 16 * 256
            + byte % 16
        )
    else:
        at = offset * HEAD_DIM + byte
    scale = BLOCK_SIZE * HEAD_DIM + offset * 4 + torch.arange(4)
    return torch.cat((at, scale)) + slot // BLOCK_SIZE * block.numel()


@pytest.mark.skipif(not _IN_CHILD, reason="needs the Triton interpreter")
@pytest.mark.parametrize("ranks", [2, 4])
@pytest.mark.parametrize("tiled", [False, True])
@pytest.mark.parametrize("mla_bytes", [656, 1152])
def test_every_rank_gets_every_row(monkeypatch, ranks, tiled, mla_bytes):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.models.glm_loop.amd import pcp_exchange

    slots = torch.randperm(BLOCKS * BLOCK_SIZE)[: ranks * ROWS]
    slots[1] = slots[-1] = -1  # masked rows
    names = [f"layers.{i}" for i in range(3)]
    context = SimpleNamespace(
        slot_mapping=dict.fromkeys(names, slots),
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    )
    group = SimpleNamespace(world_size=ranks, rank_in_group=0)
    monkeypatch.setattr(pcp_exchange, "get_forward_context", lambda: context)
    monkeypatch.setattr(pcp_exchange, "get_pcp_group", lambda: group)

    replicas = [_attns(tiled, mla_bytes) for _ in range(ranks)]
    exchanges = [pcp_exchange.PCPExchange(attns) for attns in replicas]
    expected = _attns(tiled, mla_bytes)

    def write_own_rows():
        for rank, (attns, exchange) in enumerate(zip(replicas, exchanges)):
            group.rank_in_group = rank
            local = exchange.local_slots(slots, ROWS)
            assert torch.equal(local, slots[rank * ROWS : (rank + 1) * ROWS])
            # Replicated rows stay as they are.
            assert exchange.local_slots(slots[:ROWS], ROWS).shape[0] == ROWS
            for attn, reference in zip(attns, expected):
                for slot in local[local >= 0].tolist():
                    row = torch.randint(1, 256, (mla_bytes,), dtype=torch.uint8)
                    for x in (attn, reference):
                        x.kv_cache[slot // BLOCK_SIZE, slot % BLOCK_SIZE] = row
                    if attn.indexer is None:
                        continue
                    row = torch.randint(1, 256, (HEAD_DIM + 4,), dtype=torch.uint8)
                    for x in (attn, reference):
                        cache = x.indexer.k_cache.kv_cache
                        cache.view(-1)[_index_row(cache, slot, tiled)] = row

    def run_ranks(call):
        """First what each rank sends, then what each receives."""
        sent = []

        def record(packed, dim):
            sent.append(packed.clone())
            # Not what a rank receives: undone below.
            return packed.repeat(ranks, 1)

        for gather in (record, lambda packed, dim: torch.cat(sent)):
            saved = [[t.clone() for t in _caches(attns)] for attns in replicas]
            group.all_gather = gather
            for rank, exchange in enumerate(exchanges):
                group.rank_in_group = rank
                call(exchange)
            if gather is record:
                for attns, tensors in zip(replicas, saved):
                    for cache, before in zip(_caches(attns), tensors):
                        cache.copy_(before)
        return len(sent)

    def check(layers):
        for attns in replicas:
            for i in layers:
                for cache, reference in zip(
                    _caches(attns[i : i + 1]), _caches(expected[i : i + 1])
                ):
                    assert torch.equal(cache, reference)

    # An eager step exchanges each layer on its own, and nothing at its end.
    write_own_rows()
    for i in range(3):
        assert not torch.equal(replicas[0][i].kv_cache, expected[i].kv_cache)
        assert (
            run_ranks(lambda x, i=i: x.exchange_layer(names[i], slots, ROWS)) == ranks
        )
        check(range(i + 1))
    assert run_ranks(lambda x: x.exchange_step(ROWS)) == 0
    assert run_ranks(lambda x: x.exchange_layer(names[0], slots[:ROWS], ROWS)) == 0

    # A decode graph exchanges all layers at its end.
    context.cudagraph_runtime_mode = CUDAGraphMode.FULL
    write_own_rows()
    assert run_ranks(lambda x: x.exchange_layer(names[0], slots, ROWS)) == 0
    assert run_ranks(lambda x: x.exchange_step(ROWS)) == ranks
    check(range(3))
