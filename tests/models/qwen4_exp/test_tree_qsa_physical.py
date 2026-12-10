# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tree QSA must select ancestor rows on the request's own physical pages."""

import pytest
import torch

from vllm.models.qwen4_exp.nvidia.ops.qsa_tree import qsa_tree_expand_block_indices


def test_qsa_static_tables_belong_to_the_runner_tree():
    from vllm.models.qwen4_exp.nvidia.qsa_indexer import qsa_tree_tensors
    from vllm.v1.worker.gpu.spec_decode.tree import SpecTree

    device = torch.device("cpu")
    first, second = (SpecTree.parse([(0,), (1,)]) for _ in range(2))
    first_tables = first.tensors(device)
    second_tables = second.tensors(device)
    assert qsa_tree_tensors(first, device) is first_tables
    assert qsa_tree_tensors(second, device) is second_tables
    assert first_tables["depth"].data_ptr() != second_tables["depth"].data_ptr()


def check_ancestor_slots(device: str, width: int, dynamic: bool) -> None:
    ratio = 4
    page_size = 8
    # The physical row stride includes storage padding in the backing pages.
    stride = 24
    topk = 12
    tables = [[8, 3, 10, 6, 1, 9, 2, 12, 13, 14], list(range(15, 25))]
    contexts = [7, 12]
    parents = []
    for request in range(2):
        if dynamic and request:
            parents.append([-1] + [(i - 1) // 3 for i in range(1, width)])
        else:
            parents.append([-1] + [(i - 1) // 2 for i in range(1, width)])
    paths = []
    for row in parents:
        paths.append([])
        for node in range(width):
            parent = row[node]
            path = paths[-1][parent] if parent >= 0 else []
            paths[-1].append([*path, node])
    max_depth = max(len(path) for row in paths for path in row)
    tensor = lambda x: torch.tensor(x, dtype=torch.int32, device=device)
    depth = tensor([[len(path) - 1 for path in row] for row in paths])
    ancestors = tensor(
        [[path + [-1] * (max_depth - len(path)) for path in row] for row in paths]
    )
    positions, visibility, blocks, want = [], [], [], []
    for request, ctx in enumerate(contexts):
        for node, path in enumerate(paths[request]):
            end = ctx + len(path)
            visible, extra = divmod(end, ratio)
            ranks = list(reversed(range(visible)))[: topk // ratio]
            logical = [block * ratio + i for block in ranks for i in range(ratio)]
            logical += list(range(end - extra, end))
            flattened = [pos if pos < ctx else ctx + path[pos - ctx] for pos in logical]
            physical = [
                tables[request][pos // page_size] * stride + pos % page_size
                for pos in flattened
            ]
            want.append(
                physical + [-1] * (topk + ratio - 1 - len(physical)) + [len(physical)]
            )
            blocks.append(ranks + [-1] * (topk // ratio - len(ranks)))
            positions.append(ctx + node)
            visibility.append(visible)
    out = torch.empty((2 * width, topk + ratio), dtype=torch.int32, device=device)
    qsa_tree_expand_block_indices(
        tensor(blocks),
        tensor(positions).long(),
        tensor(visibility),
        tensor(visibility),
        2 * width,
        depth if dynamic else depth[0],
        ancestors if dynamic else ancestors[0],
        ratio,
        topk,
        out,
        main_table=tensor(tables),
        token_to_req=tensor([0] * width + [1] * width),
        page_size=page_size,
        physical_stride=stride,
    )
    torch.testing.assert_close(out, tensor(want), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
@pytest.mark.parametrize("width", [8, 16, 32, 64])
@pytest.mark.parametrize("dynamic", [False, True])
def test_tree_qsa_ancestor_slots(width: int, dynamic: bool) -> None:
    check_ancestor_slots("cuda", width, dynamic)


def check_compact_paths(device: str, width: int, entry: str = "raw") -> None:
    from vllm.models.qwen4_exp.nvidia.ops.qsa_tree import qsa_tree_compact_caches

    ratio, page, comp_page, channels = 4, 8, 2, 8
    ring_size = 2 ** (width + ratio - 2).bit_length()
    contexts = [6, 9]
    accepted = [[2, 5, -1], [1, 4, -1]]
    main_table = [[6, 2, 4], [5, 3, 1]]
    comp_table = [[3, 1, 4], [5, 2, 6]]
    ring_table = [[2], [1]]
    i32 = lambda data: torch.tensor(data, dtype=torch.int32, device=device)

    def rows(blocks, capacity):
        return torch.arange(
            blocks * capacity * channels, device=device, dtype=torch.int32
        ).reshape(blocks, capacity, 1, channels)

    main = rows(7, page)
    ring = rows(3, ring_size)
    comp = rows(7, comp_page)
    scratch = (
        torch.arange(2 * width * channels, device=device, dtype=torch.int32).reshape(
            2 * width, channels
        )
        + 20000
    )
    main_ref, ring_ref, comp_ref = (t.clone() for t in (main, ring, comp))
    for req, (ctx, path) in enumerate(zip(contexts, accepted)):
        for depth, node in enumerate(path, 1):
            if node < 0 or node == depth:
                continue
            src, dst = ctx + node, ctx + depth
            main_ref[main_table[req][dst // page], dst % page] = main[
                main_table[req][src // page], src % page
            ]
            ring_ref[ring_table[req][0], dst % ring_size] = ring[
                ring_table[req][0], src % ring_size
            ]
            if (dst + 1) % ratio == 0:
                col = (dst + 1) // ratio - 1
                comp_ref[comp_table[req][col // comp_page], col % comp_page, 0] = (
                    scratch[req * width + node]
                )
    lengths = i32([ctx + width for ctx in contexts])
    path = i32(accepted)
    if entry == "raw":
        qsa_tree_compact_caches(
            [main],
            [ring],
            [comp],
            [scratch],
            [i32(main_table)],
            [i32(ring_table)],
            [i32(comp_table)],
            lengths,
            path,
            width,
            3,
            ratio,
        )
    else:
        from types import SimpleNamespace

        from vllm.models.qwen4_exp.nvidia.ops.qsa_tree import (
            qsa_tree_compact,
            qsa_tree_compaction_for,
        )

        layers = []
        metadata = {}
        # The second main cache has a different dtype, as with a per-layer override.
        clean = [main.clone().short(), ring.clone(), comp.clone(), scratch.clone()]
        for layer_id, (mk, rk, ck, sk) in enumerate(
            ([main, ring, comp, scratch], clean)
        ):
            key = str(layer_id)
            raw = SimpleNamespace(prefix=key + ".raw", kv_cache=rk)
            compressed = SimpleNamespace(prefix=key + ".compressed", kv_cache=ck)
            layers.append(
                SimpleNamespace(
                    layer_name=key,
                    kv_cache=mk.transpose(1, 2),
                    indexer=SimpleNamespace(
                        raw_key_cache=raw,
                        compressed_key_cache=compressed,
                        tree_scratch=sk,
                        compress_ratio=ratio,
                    ),
                )
            )
            for name, table in [
                (key, main_table),
                (raw.prefix, ring_table),
                (compressed.prefix, comp_table),
            ]:
                metadata[name] = SimpleNamespace(
                    block_table=i32(table), seq_lens=lengths
                )
        tree = SimpleNamespace(num_nodes=width, max_depth=3)
        if entry == "prepared":
            compact = qsa_tree_compaction_for(layers, metadata, tree)
            assert compact is not None
            compact(lengths, path)
        else:
            qsa_tree_compact(layers, metadata, tree, path)
        for got, expected in zip(clean[:3], (main_ref.short(), ring_ref, comp_ref)):
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
    for got, expected in zip((main, ring, comp), (main_ref, ring_ref, comp_ref)):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
@pytest.mark.parametrize("width", [8, 16, 32, 64])
@pytest.mark.parametrize("entry", ["raw", "grouped", "prepared"])
def test_tree_qsa_compact_caches(width: int, entry: str) -> None:
    check_compact_paths("cuda", width, entry)
