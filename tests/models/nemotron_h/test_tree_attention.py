# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LiteTree attention: on trtllm-gen decode (compute capability 10.x) the
stock call over the prefix plus the window kernel, on XQA decode (12.x) the
stock call with the tree as its row mask.

A tree row is not bit-identical to a chain row: the kernel is compared with a
float32 torch form of its formula, tree rows with chain rows and with exact
float64 attention, and one test counts how often a key at the seam is used.
"""

import math

import pytest
import torch

from tests.models.nemotron_h.utils import (
    BLOCK_TOKENS,
    BMM1,
    BMM2,
    BUSHY,
    CHAIN,
    CONV_HISTORY,
    DEVICE,
    FP8,
    HAS_TREE_KERNELS,
    HEAD_SIZE,
    LARGEST_TREE,
    NUM_HEADS,
    NUM_KV_HEADS,
    OTHER_SIZE_TREES,
    PAGE_TOKENS,
    PAGES_PER_BLOCK,
    SKIP_REASON,
    SPLIT,
    STAR,
    XQA_DECODE,
    VerifyStep,
    assert_within_bf16_rounding,
    differing,
    make_impl,
    prepare_step,
    prepared_tree,
    random_fp8,
    rel_rms,
    root_path,
    tree_server_config,
)

if not HAS_TREE_KERNELS:
    pytest.skip(SKIP_REASON, allow_module_level=True)

from vllm.models.nemotron_h.nvidia.ops.cute_dsl.tree_attention_window import (  # noqa: E402
    _TREE_ATTENTION_WINDOW_KERNEL,
)
from vllm.v1.attention.backends.flashinfer import (  # noqa: E402
    _make_xqa_draft_block_mask,
    _pack_draft_block_bool_mask,
)
from vllm.v1.worker.gpu.spec_decode.tree_utils.tree import TreeState  # noqa: E402

trtllm_gen_only = pytest.mark.skipif(
    XQA_DECODE, reason="the window kernel serves trtllm-gen decode (10.x) only"
)

# (tree, committed tokens), each with what it is there for.
CASES = [
    # Contexts shorter than the 8 rows: the prefix part is not used.
    pytest.param(STAR, 1, id="star-1-token"),
    pytest.param(SPLIT, 5, id="split-5-tokens"),
    # The shortest context whose prefix part is used: row 0 sees one key in it.
    pytest.param(CHAIN, 8, id="chain-8-tokens"),
    # The window, positions 53..67, lies across the page boundary at 64.
    pytest.param(SPLIT, 60, id="split-across-pages"),
    # The stock call reads 62 pages.
    pytest.param(STAR, 4000, id="star-many-pages"),
    # The window lies across the request's first and second block, which are
    # neighbours in the cache (pages 842 and 843).
    pytest.param(BUSHY, BLOCK_TOKENS - 4, id="bushy-across-blocks"),
]


def window_merge_reference(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    ancestors: torch.Tensor,
    prefix_rows: torch.Tensor,
    prefix_lse: torch.Tensor,
    bmm1: float,
    bmm2: float,
) -> torch.Tensor:
    """The formula of the window kernel in float32 torch ops, on its inputs."""
    num_nodes = ancestors.shape[1]
    head_size = query.shape[2]
    num_kv_heads, page_size = kv_cache.shape[1:3]
    column = torch.arange(2 * num_nodes - 1, device=DEVICE)
    node = torch.arange(num_nodes, device=DEVICE)
    merged = []
    for request, seq_len in enumerate(seq_lens.tolist()):
        prefix_len = seq_len - num_nodes
        short = prefix_len < num_nodes
        position = prefix_len - (num_nodes - 1) + column
        tree_column = (column - (num_nodes - 1)).clamp_min(0)
        on_path = ((ancestors[request][:, None] >> tree_column) & 1) != 0
        from_column = (column >= node[:, None]) | short
        usable = torch.where(column < num_nodes - 1, from_column, on_path)
        usable = (usable & (position >= 0))[:, None, None]
        # A column before the request is read at position 0, then masked.
        position = position.clamp_min(0)
        pages = block_tables[request, position // page_size].long()
        tokens = kv_cache[pages, :, position % page_size].float()
        keys, values = tokens[..., :head_size], tokens[..., head_size:]
        rows = slice(request * num_nodes, (request + 1) * num_nodes)
        q = query[rows].float().unflatten(1, (num_kv_heads, -1))
        logits = math.log2(math.e) * bmm1 * torch.einsum("jgad,cgd->jgac", q, keys)
        logits = logits.masked_fill(~usable, float("-inf"))
        prefix_logit = prefix_lse[rows].unflatten(1, (num_kv_heads, -1))
        prefix_value = prefix_rows[rows].float().unflatten(1, (num_kv_heads, -1))
        if short:
            prefix_logit = torch.full_like(prefix_logit, float("-inf"))
            prefix_value = torch.zeros_like(prefix_value)
        top = torch.maximum(prefix_logit, logits.amax(-1))
        prefix_weight = torch.exp2(prefix_logit - top)
        weights = torch.exp2(logits - top[..., None]).masked_fill(~usable, 0.0)
        out = prefix_weight[..., None] * prefix_value
        out = out + bmm2 * torch.einsum("jgac,cgd->jgad", weights, values)
        out = out / (prefix_weight + weights.sum(-1))[..., None]
        merged.append(out.masked_fill(top.isinf()[..., None], 0.0).flatten(1, 2))
    return torch.cat(merged)


def exact_rows(step: VerifyStep) -> torch.Tensor:
    """Attention of every node over the committed context and its root path,
    in float64 from the cached fp8 bytes."""
    num_nodes = step.num_nodes
    num_tokens = step.prefix_len + num_nodes
    visible = torch.ones((num_nodes, num_tokens), dtype=torch.bool, device=DEVICE)
    visible[:, step.prefix_len :] = False
    for node in range(num_nodes):
        path = torch.tensor(root_path(step.parent, node), device=DEVICE)
        visible[node, step.prefix_len + path] = True
    tokens = step.read(torch.arange(num_tokens, device=DEVICE))
    keys, values = tokens[..., :HEAD_SIZE], tokens[..., HEAD_SIZE:]
    q = step.query.double().unflatten(1, (NUM_KV_HEADS, -1))
    logits = BMM1 * torch.einsum("jgad,tgd->jgat", q, keys.view(FP8).double())
    masked = logits.flatten(1, 2).masked_fill(~visible[:, None], float("-inf"))
    weights = masked.softmax(-1).unflatten(1, (NUM_KV_HEADS, -1))
    rows = BMM2 * torch.einsum("jgat,tgd->jgad", weights, values.view(FP8).double())
    return rows.flatten(1, 2)


def _assert_kernel_matches_torch_form(
    num_heads: int,
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: list[int],
    parents: list[tuple[int, ...]],
) -> None:
    """The kernel alone, on random queries, prefix rows and prefix LSE; a
    request per tree of `parents`, which have one size."""
    head_size = kv_cache.shape[3] // 2
    rows = len(seq_lens) * len(parents[0])
    query = random_fp8((rows, num_heads, head_size), 1.0, seed=0)
    lens = torch.tensor(seq_lens, dtype=torch.int32, device=DEVICE)
    ancestors = prepared_tree(parents).ancestors
    prefix_rows = random_fp8((rows, num_heads, head_size), 1.0, seed=3)
    prefix_rows = prefix_rows.float().bfloat16()
    prefix_lse = random_fp8((rows, num_heads), 3.0, seed=4).float()
    # Head 0 of row 0: the prefix outweighs the window beyond float32's range.
    # Head 0 of row 1: the reverse.
    prefix_lse[0, 0], prefix_lse[1, 0] = 320.0, -320.0
    bmm1, bmm2 = 0.03, 0.7
    expected = window_merge_reference(
        query,
        kv_cache,
        block_tables,
        lens,
        ancestors,
        prefix_rows,
        prefix_lse,
        bmm1,
        bmm2,
    )
    output = prefix_rows.clone()
    _TREE_ATTENTION_WINDOW_KERNEL(
        query=query,
        kv_cache=kv_cache,
        block_tables=block_tables,
        seq_lens=lens,
        ancestors=ancestors,
        prefix_lse=prefix_lse,
        output=output,
        bmm1_scale=bmm1,
        bmm2_scale=bmm2,
    )
    # Both sides evaluate one float32 formula and differ in the order of its
    # sums, by about 1e-6: a few 1e-4 of the elements at most land on the
    # neighbouring bf16 value.
    assert_within_bf16_rounding(output, expected.to(torch.bfloat16), 1e-3)


@trtllm_gen_only
@torch.inference_mode()
def test_window_kernel_other_geometry() -> None:
    """The kernel takes its head counts, head size, page size and number of
    requests from its arguments: 12 query heads on 4 key/value heads of size
    256, 16-token pages, two requests (one with a short context)."""
    num_kv_heads, head_size, page_size, num_pages = 4, 256, 16, 64
    kv_cache = random_fp8(
        (num_pages, num_kv_heads, page_size, 2 * head_size), 1.0, seed=1
    )
    generator = torch.Generator().manual_seed(2)
    block_tables = torch.stack(
        [torch.randperm(num_pages, generator=generator) for _ in range(2)]
    ).to(device=DEVICE, dtype=torch.int32)
    _assert_kernel_matches_torch_form(
        12, kv_cache, block_tables, [300, 13], [SPLIT, BUSHY]
    )


@trtllm_gen_only
@pytest.mark.parametrize(
    "parent",
    [
        *(pytest.param(tree, id=name) for name, tree in OTHER_SIZE_TREES.items()),
        pytest.param(LARGEST_TREE, id="31_nodes-largest"),
    ],
)
@torch.inference_mode()
def test_window_kernel_other_tree_sizes(parent: tuple[int, ...]) -> None:
    """The kernel takes the number of nodes from `ancestors`: trees of 5, 12
    and 31 nodes in Super's geometry, for two requests. The first has a long
    context. The context of the second has 3 tokens fewer than the tree has
    nodes: its prefix part is not used, and the first 2 columns of its window
    lie before the request."""
    num_nodes, num_pages = len(parent), 8
    kv_cache = random_fp8(
        (num_pages, NUM_KV_HEADS, PAGE_TOKENS, 2 * HEAD_SIZE), 1.0, seed=1
    )
    generator = torch.Generator().manual_seed(2)
    block_tables = torch.stack(
        [torch.randperm(num_pages, generator=generator) for _ in range(2)]
    ).to(device=DEVICE, dtype=torch.int32)
    _assert_kernel_matches_torch_form(
        NUM_HEADS, kv_cache, block_tables, [300, 2 * num_nodes - 3], [parent, parent]
    )


@trtllm_gen_only
@torch.inference_mode()
def test_window_kernel_reads_pages_beyond_32_bit_offsets() -> None:
    """A cache larger than 2^31 bytes with the request's pages at its end: the
    offset of a page needs 64 bits."""
    page_bytes = NUM_KV_HEADS * PAGE_TOKENS * 2 * HEAD_SIZE
    first_page, num_pages = 2**31 // page_bytes, 4
    shape = (num_pages, NUM_KV_HEADS, PAGE_TOKENS, 2 * HEAD_SIZE)
    kv_cache = torch.zeros(
        (first_page + num_pages, *shape[1:]), dtype=torch.uint8, device=DEVICE
    )
    kv_cache[first_page:] = random_fp8(shape, 1.0, seed=1).view(torch.uint8)
    block_tables = first_page + torch.arange(num_pages, device=DEVICE)[None]
    # The window lies across the first two pages of the request.
    _assert_kernel_matches_torch_form(
        NUM_HEADS,
        kv_cache.view(FP8),
        block_tables.int(),
        [PAGE_TOKENS + len(BUSHY)],
        [BUSHY],
    )


@trtllm_gen_only
@pytest.mark.parametrize(("parent", "prefix_len"), CASES)
@torch.inference_mode()
def test_tree_rows_are_as_exact_as_chain_rows(
    parent: tuple[int, ...], prefix_len: int
) -> None:
    """On each root path the tree rows are no farther from exact attention
    than the rows of a chain step, and within 3e-2 rms of them.

    The window part of a tree row is exact up to float32, so its error is 0.15
    to 0.56 of the chain row's on these data and up to 1.003 of it where the
    window has no weight; hence 2 % of slack. Tree and chain rows are the
    stock fp8 kernel's result for two splits of the keys: 1.1e-2 rms apart on
    these data, 2.3e-2 where the window has less weight.
    """
    step = VerifyStep(parent, prefix_len)
    step_rows, step_exact = step.tree_rows(), exact_rows(step)
    for leaf in sorted(set(range(len(parent))) - set(parent)):
        path = root_path(parent, leaf)
        tree_rows, exact = step_rows[path], step_exact[path]
        chain_rows = step.chain_rows(path)
        assert rel_rms(tree_rows, exact) <= 1.02 * rel_rms(chain_rows, exact)
        assert rel_rms(tree_rows, chain_rows) <= 3e-2


# Committed tokens of the seam test: 7 and 8 (the prefix part is used from 8
# on), the window across a page boundary with its tree nodes (60), and a long
# context whose window lies across two blocks that are not neighbours in the
# cache.
SEAM_PREFIX_LENS = [7, 8, 60, 2 * BLOCK_TOKENS + 3]
SEAM_TREES = {"bushy": BUSHY}


def fp8_bytes(values: torch.Tensor) -> torch.Tensor:
    return values.to(DEVICE).to(FP8).view(torch.uint8)


@pytest.mark.parametrize("prefix_len", SEAM_PREFIX_LENS)
@pytest.mark.parametrize("parent", list(SEAM_TREES.values()), ids=list(SEAM_TREES))
@torch.inference_mode()
def test_every_visible_key_is_counted_once(
    parent: tuple[int, ...], prefix_len: int
) -> None:
    """Behind `P` committed tokens a row attends once to every position below
    `P` and to `P + n` for every node `n` on its root path, and to no other.

    Two equal keys hold the whole weight of a row (every other key is 34 below
    them): position 0, which every row sees, and a position `p` that runs over
    the nodes and the context around the seam. Their values are two unit
    vectors, so a row holds their weights, `1 / (1 + c)` and `c / (1 + c)`,
    where `c` is how often it counted the key at `p`. A key dropped or counted
    twice moves `c` by 1 or more, the prefix weight merged twice moves `c` or
    the sum of the weights by a third or more; the other keys add below 1e-10.
    """
    step = VerifyStep(parent, prefix_len)
    num_nodes = len(parent)
    # Every query and the two keys are one vector; every other key of the
    # request is its negative.
    hot = fp8_bytes(torch.ones(HEAD_SIZE))
    step.kv_cache[PAGES_PER_BLOCK:, :, :, :HEAD_SIZE] = fp8_bytes(
        -torch.ones(HEAD_SIZE)
    )
    step.set_query(hot.view(FP8))
    tokens = [torch.cat([hot, fp8_bytes(unit)]) for unit in torch.eye(HEAD_SIZE)[:2]]
    step.write(torch.tensor([0], device=DEVICE), tokens[0])
    for p in range(max(prefix_len - num_nodes - 1, 1), prefix_len + num_nodes):
        position = torch.tensor([p], device=DEVICE)
        cold = step.read(position)
        step.write(position, tokens[1])
        weights = step.tree_rows()[..., :2].float() / BMM2
        step.write(position, cold)
        visible = [
            p < prefix_len or p - prefix_len in root_path(parent, node)
            for node in range(num_nodes)
        ]
        expected = torch.tensor(visible, device=DEVICE)[:, None].float()
        count = weights[..., 1] / weights[..., 0]
        assert ((count - expected).abs() <= 0.15).all()
        assert ((weights.sum(-1) - 1).abs() <= 0.15).all()


@trtllm_gen_only
@torch.inference_mode()
def test_step_without_usable_keys_stores_zeros() -> None:
    """A capture or dummy run has no request behind it: zero lengths and page
    tables that point to the null block. Every window column then lies before
    the request and the prefix is not used, so the rows are zero."""
    step = VerifyStep(CHAIN, 4000)
    step.block_tables.zero_()
    step.seq_lens.zero_()
    step.tree.prepare_step(step.seq_lens)
    assert not step.tree_rows().any()


@torch.inference_mode()
def test_cuda_graph_replay_equals_eager() -> None:
    """One graph of a tree step serves every later step: a replay reads the
    tree, the lengths, the queries and the cache of its own step. On XQA
    decode the tree is the row mask of the call."""
    step = VerifyStep(CHAIN, 4000)
    # The first eager call sets the scales that the decode call takes from the
    # host.
    step.tree_rows()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step.forward()
    # Another tree behind a short context, then a context longer than the
    # capture's.
    for parent, prefix_len in [(BUSHY, 5), (CHAIN, BLOCK_TOKENS - 4)]:
        step.prepare(parent, prefix_len)
        step.output.zero_()
        graph.replay()
        replayed = step.output.clone()
        assert differing(replayed, step.tree_rows()) == 0


@pytest.mark.skipif(not XQA_DECODE, reason="XQA decode (12.x) only")
@pytest.mark.parametrize("parent", [CHAIN, BUSHY, *OTHER_SIZE_TREES.values()])
@torch.inference_mode()
def test_xqa_mask_is_the_packing_of_the_root_paths(parent: tuple[int, ...]) -> None:
    """On XQA decode a tree step passes the tree as the row mask: row `j` sets
    bit `n` iff node `n` is on the root path of node `j`, in the packing of the
    stock builder. A chain gives the bytes of the stock causal mask."""
    num_nodes = len(parent)
    impl = make_impl(tree_server_config(num_nodes))
    tree = TreeState(1, DEVICE, num_nodes, CONV_HISTORY)
    impl.bind_tree(tree)
    prepare_step(tree, [parent])

    visible = torch.zeros((num_nodes, 32), dtype=torch.bool, device=DEVICE)
    for node in range(num_nodes):
        visible[node, root_path(parent, node)] = True
    assert torch.equal(impl.tree_mask[0], _pack_draft_block_bool_mask(visible, 1))
    if parent == CHAIN:
        stock_mask = _make_xqa_draft_block_mask(num_nodes, True, DEVICE)
        assert torch.equal(impl.tree_mask[0], stock_mask)
