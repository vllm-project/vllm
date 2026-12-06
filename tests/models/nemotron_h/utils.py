# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Helpers of the LiteTree tests of Nemotron-H. FlashInfer and cutlass are
imported inside the functions that need them: the module is also imported
where they are absent."""

import itertools
import math
import random
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any, NamedTuple

import pytest
import torch
import torch.nn.functional as F
from transformers import NemotronHConfig

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.models.nemotron_h.nvidia.tree_head import TreeHeadConfig
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_cutedsl
from vllm.v1.worker.gpu.spec_decode.tree_utils.tree import TreeState

# The tree kernels are CuTe DSL kernels for compute capability 10.x and 12.x.
HAS_TREE_KERNELS = (
    current_platform.is_cuda()
    and (
        current_platform.is_device_capability_family(100)
        or current_platform.is_device_capability_family(120)
    )
    and has_cutedsl()
)
SKIP_REASON = "requires CUDA compute capability 10.x or 12.x and CuTe DSL"
# Tree attention on compute capability 12.x: FlashInfer's XQA decode kernel
# with the tree as its row mask, not trtllm-gen decode and the window kernel.
XQA_DECODE = HAS_TREE_KERNELS and current_platform.is_device_capability_family(120)
requires_tree_kernels = pytest.mark.skipif(not HAS_TREE_KERNELS, reason=SKIP_REASON)
requires_cuda = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Triton kernels require CUDA"
)

DEVICE = torch.device("cuda")
FP8 = torch.float8_e4m3fn

# The defaults of the config of Nemotron-H, for the Mamba2, attention and
# vocabulary sizes of the tests. A row of the causal conv reads the kernel
# size - 1 rows before it, the conv history of the tree state of its server.
HF_CONFIG = NemotronHConfig()
CONV_KERNEL = HF_CONFIG.conv_kernel
CONV_HISTORY = CONV_KERNEL - 1

# Draft trees of 8 nodes, the tree of a LiteTree step, as the parent of every
# node; node 0 is the root.
CHAIN = (-1, 0, 1, 2, 3, 4, 5, 6)
# Every draft is a child of the root: one saved state, loaded six times.
STAR = (-1, 0, 0, 0, 0, 0, 0, 0)
# Root paths 0-1, 0-2-3, 0-2-4-5-6 and 0-7. Nodes 2, 4 and 7 are not the row
# after their parent: the state of node 0 is loaded twice, the second time
# after node 2 saved its own.
NON_ADJACENT_CHILD = (-1, 0, 0, 2, 2, 4, 5, 0)
# Four states are saved at once, the most a tree of 8 nodes can need.
FOUR_CARRIES = (-1, 0, 1, 2, 0, 3, 1, 2)
# Two interleaved chains, 0-1-3-5-7 and 0-2-4-6: carry slots are reused.
INTERLEAVED_CHAINS = (-1, 0, 0, 1, 2, 3, 4, 5)
# Root paths 0-1-2-3-6 and 0-1-2-3-4-5-7.
SPLIT = (-1, 0, 1, 2, 3, 4, 3, 5)
BUSHY = (-1, 0, 0, 1, 3, 3, 0, 4)
# The state slots of a request of 8 rows, in an order that is not the order of
# the rows. Block 0 is the null block.
SLOTS = [5, 2, 7, 1, 8, 3, 6, 4]

# The most nodes of a tree state: one bit per node in its int32 `ancestors`.
MAX_NUM_NODES = 31


def chain(num_nodes: int) -> tuple[int, ...]:
    """The tree of `num_nodes` nodes whose every node follows the one before."""
    return tuple(range(-1, num_nodes - 1))


def random_tree(seed: int, num_nodes: int) -> tuple[int, ...]:
    rng = random.Random(seed)
    return (-1, *(rng.randrange(node) for node in range(1, num_nodes)))


def full_carry_tree(num_nodes: int) -> tuple[int, ...]:
    """A chain of the first half of the nodes, then a child of each of them
    in the same order; an odd last node is a child of the root. Every node of
    the chain saves its state until that child loads it: `num_nodes // 2`
    states at once, the most a tree of 3 or more nodes can need."""
    half = num_nodes // 2
    return (-1, *range(half - 1), *range(half), *([0] * (num_nodes % 2)))


# Trees of other sizes than 8, by test id, for the tests of a tree kernel
# against its reference: one seeded random tree per size. With 5 nodes, an
# odd number, a Triton kernel leaves 3 of its 8 vector lanes unused and the
# tree state update stages in one partial pass; with 12 nodes the lanes are
# 16, the staging passes two and the carry slots 6, of which the tree uses 3.
OTHER_SIZE_TREES = {
    f"{num_nodes}_nodes-random_0": random_tree(0, num_nodes) for num_nodes in (5, 12)
}
# A tree of the most nodes, for one case of a tree kernel.
LARGEST_TREE = random_tree(0, MAX_NUM_NODES)

# Tree sizes of the tests of `TreeState.prepare_step` and `accept_path`. Up to
# 8 nodes every tree is checked (1, 2, 24 and 5040 trees), of 12 and of 31
# nodes a sample of 200.
ENUMERATED_NUM_NODES = (2, 3, 5, 8)
SAMPLED_NUM_NODES = (12, MAX_NUM_NODES)


def trees_of(num_nodes: int) -> list[tuple[int, ...]]:
    """The trees of `num_nodes` nodes that `TreeState.prepare_step` and
    `accept_path` are checked on. Enumerated: every tree in node order,
    `parent[i] < i`, (N - 1)! trees. Sampled: the chain, the tree that saves
    most states and seeded random trees."""
    if num_nodes in ENUMERATED_NUM_NODES:
        choices = (range(node) for node in range(1, num_nodes))
        return [(-1, *parents) for parents in itertools.product(*choices)]
    trees = [chain(num_nodes), full_carry_tree(num_nodes)]
    return trees + [random_tree(seed, num_nodes) for seed in range(200 - len(trees))]


def state_slots(num_nodes: int) -> list[int]:
    """The state slots 1..N of a request of N rows, in an order that is not
    the order of the rows: `SLOTS` for 8 rows, a seeded shuffle otherwise."""
    if num_nodes == len(SLOTS):
        return list(SLOTS)
    return random.Random(num_nodes).sample(range(1, num_nodes + 1), num_nodes)


def root_path(parent: Sequence[int], node: int) -> list[int]:
    path = [node]
    while parent[path[0]] >= 0:
        path.insert(0, parent[path[0]])
    return path


def prepare_step(
    tree: TreeState,
    parents: Sequence[Sequence[int]],
    seq_lens: torch.Tensor | None = None,
) -> None:
    """Write one draft tree per request and call `TreeState.prepare_step`,
    which `tests/v1/spec_decode/test_tree_utils_tree.py` checks against a
    reference."""
    tree.parent.copy_(torch.tensor(parents, dtype=torch.int32))
    tree.active = True
    if seq_lens is None:
        seq_lens = torch.full_like(tree.prefix_lens, 2 * tree.num_nodes)
    tree.prepare_step(seq_lens)


def prepared_tree(
    parents: Sequence[Sequence[int]], conv_history: int = CONV_HISTORY
) -> TreeState:
    """The tree state of one tree per request after `prepare_step`, all of one
    size."""
    tree = TreeState(len(parents), DEVICE, len(parents[0]), conv_history)
    prepare_step(tree, parents)
    return tree


def differing(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Share of the elements whose bf16 bits differ."""
    actual_bits = actual.contiguous().view(torch.int16)
    expected_bits = expected.contiguous().view(torch.int16)
    return (actual_bits != expected_bits).float().mean().item()


def assert_within_bf16_rounding(
    actual: torch.Tensor, expected: torch.Tensor, max_differing: float
) -> None:
    """Every element within `2^-7 |expected| + 1e-5 rms(expected)` (one bf16
    step; the absolute term is for cancellation near zero), and at most
    `max_differing` of them with other bits."""
    atol = 1e-5 * expected.float().square().mean().sqrt().item()
    torch.testing.assert_close(actual.float(), expected.float(), rtol=2**-7, atol=atol)
    assert differing(actual, expected) <= max_differing


# An attention layer of Nemotron-H with an fp8 cache: the heads and their size
# from the defaults of its config.
NUM_HEADS = HF_CONFIG.num_attention_heads
# The key/value heads of the Nemotron 3.5 Super checkpoint; the config's default is 8.
NUM_KV_HEADS = 2
HEAD_SIZE = HF_CONFIG.head_dim
PAGE_TOKENS = 64
# Blocks of the cache manager hold 281 kernel pages; block 0 is the null block.
PAGES_PER_BLOCK = 281
BLOCK_TOKENS = PAGES_PER_BLOCK * PAGE_TOKENS
# The request's blocks, in the order of its positions.
BLOCKS = [2, 3, 1]
# The host bound of the decode call.
MAX_SEQ_LEN = 49152
# Scales other than 1, so that a scale applied in the wrong place shows.
Q_SCALE, K_SCALE, V_SCALE = 2.0, 0.75, 0.5
BMM1 = HEAD_SIZE**-0.5 * Q_SCALE * K_SCALE
BMM2 = V_SCALE


def tree_server_config(num_nodes: int, **fields: Any) -> VllmConfig:
    """A server configuration whose tree steps have `num_nodes` rows. The tree
    layers and the tree state take the number from its
    `num_speculative_tokens`: a tree has the root and a node per draft token."""
    vllm_config = VllmConfig(**fields)
    vllm_config.speculative_config = SimpleNamespace(
        num_speculative_tokens=num_nodes - 1
    )
    return vllm_config


def make_impl(vllm_config: VllmConfig):
    """The tree impl of the attention layer of a server with this
    configuration."""
    from vllm.models.nemotron_h.nvidia.tree_attention import (
        TreeVerifyFlashInferBackend,
    )

    args = {
        "num_heads": NUM_HEADS,
        "head_size": HEAD_SIZE,
        "scale": HEAD_SIZE**-0.5,
        "num_kv_heads": NUM_KV_HEADS,
        "alibi_slopes": None,
        "sliding_window": None,
        "kv_cache_dtype": "fp8",
    }
    # The impl takes fp8 queries only when it is built under a config, which
    # is also where it takes the number of nodes from.
    with set_current_vllm_config(vllm_config):
        return TreeVerifyFlashInferBackend.get_impl_cls()(**args)


def random_fp8(shape: tuple[int, ...], std: float, seed: int) -> torch.Tensor:
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    return (std * torch.randn(shape, device=DEVICE, generator=generator)).to(FP8)


def rel_rms(rows: torch.Tensor, expected: torch.Tensor) -> float:
    """Root mean square of the difference, relative to that of `expected`."""
    rows, expected = rows.double(), expected.double()
    return ((rows - expected).square().mean() / expected.square().mean()).sqrt().item()


class VerifyStep:
    """A verify step of one request on the attention layer: `prefix_len`
    committed tokens in the request's blocks, then the rows of the tree
    `parent` in node order. The layer is built under `vllm_config`, by default
    a server configuration for trees of the size of `parent`. The decode call
    is the one of this GPU, as the layer selects it: trtllm-gen with fp8
    queries (compute capability 10.x), or XQA with queries in the model dtype
    and the stock causal row mask, which a tree step replaces (12.x). Every
    tensor a step reads keeps its address."""

    def __init__(
        self,
        parent: tuple[int, ...],
        prefix_len: int,
        vllm_config: VllmConfig | None = None,
    ) -> None:
        from vllm.v1.attention.backends.flashinfer import (
            FlashInferDecodeKernel,
            FlashInferMetadata,
            FlashInferTrtllmAPIDecode,
            _make_xqa_draft_block_mask,
        )
        from vllm.v1.kv_cache_interface import KVCacheLayout

        self.num_nodes = num_nodes = len(parent)
        num_pages = (len(BLOCKS) + 1) * PAGES_PER_BLOCK
        shape = (num_pages, NUM_KV_HEADS, PAGE_TOKENS, 2 * HEAD_SIZE)
        self.kv_cache = random_fp8(shape, 0.5, seed=0).view(torch.uint8)
        # The null block of a server holds stale bytes, NaN when read as fp8.
        self.kv_cache[:PAGES_PER_BLOCK] = 0xFF
        pages = torch.arange(len(BLOCKS) * PAGES_PER_BLOCK, device=DEVICE)
        blocks = torch.tensor(BLOCKS, device=DEVICE)
        self.block_tables = torch.zeros(
            (1, num_pages), dtype=torch.int32, device=DEVICE
        )
        self.block_tables[0, : len(pages)] = (
            blocks[pages // PAGES_PER_BLOCK] * PAGES_PER_BLOCK + pages % PAGES_PER_BLOCK
        )
        self.seq_lens = torch.zeros(1, dtype=torch.int32, device=DEVICE)
        self.tree = TreeState(1, DEVICE, num_nodes, CONV_HISTORY)
        self.impl = make_impl(vllm_config or tree_server_config(num_nodes))
        self.impl.bind_tree(self.tree)
        xqa = self.impl.use_xqa
        query_dtype = torch.bfloat16 if xqa else FP8
        self.query = torch.zeros(
            (num_nodes, NUM_HEADS, HEAD_SIZE), dtype=query_dtype, device=DEVICE
        )
        self.output = torch.zeros_like(self.query, dtype=torch.bfloat16)
        self.layer = SimpleNamespace(
            _q_scale=torch.tensor(Q_SCALE, device=DEVICE),
            _q_scale_float=Q_SCALE,
            _k_scale_float=K_SCALE,
            _v_scale_float=V_SCALE,
        )
        self.metadata = FlashInferMetadata(
            kv_cache_layout=KVCacheLayout.LBHNC,
            num_actual_tokens=num_nodes,
            slot_mapping=torch.zeros(num_nodes, dtype=torch.int64, device=DEVICE),
            q_data_type_prefill=query_dtype,
            q_data_type_decode=query_dtype,
            num_decodes=1,
            num_decode_tokens=num_nodes,
            num_prefills=0,
            num_prefill_tokens=0,
            causal=True,
            prefill=None,
            decode=FlashInferTrtllmAPIDecode(
                kernel=(
                    FlashInferDecodeKernel.XQA
                    if xqa
                    else FlashInferDecodeKernel.TRTLLM_GEN
                ),
                block_tables=self.block_tables,
                seq_lens=self.seq_lens,
                max_seq_len=MAX_SEQ_LEN,
                q_len_per_req=num_nodes,
                # As the metadata builder: the causal mask of the request.
                mask=(
                    _make_xqa_draft_block_mask(num_nodes, True, DEVICE)[None]
                    if xqa
                    else None
                ),
            ),
        )
        self.prepare(parent, prefix_len)

    def prepare(self, parent: tuple[int, ...], prefix_len: int) -> None:
        """Set the step's tree, lengths, cache slots, queries and window
        tokens. The window competes with a long prefix: its share of a row's
        attention spreads from 0 to 1 over the heads."""
        num_nodes = self.num_nodes
        self.parent = parent
        self.prefix_len = prefix_len
        self.seq_lens.fill_(prefix_len + num_nodes)
        prepare_step(self.tree, [parent], self.seq_lens)
        self.positions = prefix_len + torch.arange(num_nodes, device=DEVICE)
        pages, offsets = self.slots(self.positions)
        self.metadata.slot_mapping.copy_(pages * PAGE_TOKENS + offsets)
        self.set_query(random_fp8(tuple(self.query.shape), 2.0, seed=prefix_len))
        window = torch.arange(
            max(prefix_len - num_nodes + 1, 0), prefix_len + num_nodes, device=DEVICE
        )
        shape = (len(window), NUM_KV_HEADS, HEAD_SIZE)
        key_std = max(0.5, (math.log(max(prefix_len, 2)) + 0.5) / 3)
        keys = random_fp8(shape, key_std, seed=prefix_len + 1)
        values = random_fp8(shape, 1.0, seed=prefix_len + 2)
        self.write(window, torch.cat([keys, values], dim=-1).view(torch.uint8))

    def set_query(self, query: torch.Tensor) -> None:
        """Write the fp8 `query` in place. XQA takes the values that the fp8
        query stands for, in the model dtype."""
        if self.query.dtype == FP8:
            self.query.view(torch.uint8).copy_(query.view(torch.uint8))
        else:
            self.query.copy_(query.float() * Q_SCALE)

    def slots(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pages = self.block_tables[0, positions // PAGE_TOKENS].long()
        return pages, positions % PAGE_TOKENS

    def read(self, positions: torch.Tensor) -> torch.Tensor:
        pages, offsets = self.slots(positions)
        return self.kv_cache[pages, :, offsets]

    def write(self, positions: torch.Tensor, tokens: torch.Tensor) -> None:
        pages, offsets = self.slots(positions)
        self.kv_cache[pages, :, offsets] = tokens

    def forward(self) -> None:
        self.impl.forward(
            self.layer,
            self.query,
            None,
            None,
            self.kv_cache,
            self.metadata,
            self.output,
        )

    def tree_rows(self) -> torch.Tensor:
        """The rows of the tree step."""
        self.tree.active = True
        self.forward()
        return self.output.clone()

    def chain_rows(self, path: list[int]) -> torch.Tensor:
        """The rows of `path` from a chain step: the stock call, once the keys
        and values of `path` are committed at `P .. P + len(path) - 1`."""
        nodes = self.read(self.positions)
        query = self.query.view(torch.uint8).clone()
        # The rows behind the path are filler.
        order = path + [0] * (self.num_nodes - len(path))
        self.write(self.positions[: len(path)], nodes[path])
        self.query.view(torch.uint8).copy_(query[order])
        self.tree.active = False
        self.forward()
        self.write(self.positions, nodes)
        self.query.view(torch.uint8).copy_(query)
        return self.output[: len(path)].clone()


# The tree head network on a small target: the widths of the target's token
# embedding and of the drafter rows, and the sizes of the served head
# (projection rank, MLP hidden width, hidden-feature width).
HEAD_EMBED_DIM, HEAD_HIDDEN_SIZE = 64, 48
HEAD_SERVED_SIZES = (512, 512, 32)
# What the served head was trained with: the `litetree_*` entries of its draft
# checkpoint.
HEAD_SERVED_CONFIG = TreeHeadConfig(
    num_drafts=7,
    num_candidates=20,
    bigram_entries_per_token=8,
    nucleus_top_p=0.95,
    sampled_token_weight=0.5,
)
# The kernel and torch add the same fp32 products in different orders. With
# the weight scales of `head_state` the partial sums of a score stay below
# about 16: a few hundred roundings of at most 16 * 2^-24 = 1e-6 add up to
# about 1e-5 at worst, a decade below the bound.
HEAD_SCORE_ATOL = 1e-4


def head_state(
    generator: torch.Generator,
    config: TreeHeadConfig,
    rank: int,
    hidden: int,
    feat: int,
) -> dict[str, torch.Tensor]:
    """A random state dict of a head trained with `config`, of the projection
    rank, MLP hidden width and hidden-feature width given."""
    d, k = config.num_drafts, config.num_candidates
    # A row's parent is one of the previous row's candidates or the root.
    s = k + 1
    # (shape, scale, offset): small layers, and wide ones scaled by their
    # fan-in, keep the scores well conditioned.
    spec = {
        "log_a": ((d,), 0.1, 0.0),
        "bn": ((d,), 0.1, 0.0),
        "eq": ((d,), 0.1, 0.0),
        "alpha": ((d,), 0.1, 0.0),
        "T": ((d, s, k), 0.1, 0.0),
        "g": ((d, rank), 0.1, 1.0),
        "gh": ((d, rank), 0.1, 1.0),
        "q.weight": ((1, 2 * (k + 1)), 0.1, 0.0),
        "w.weight": ((1, HEAD_EMBED_DIM), 0.02, 0.0),
        "Wv.weight": ((rank, HEAD_EMBED_DIM), 0.05, 0.0),
        "Wu.weight": ((rank, HEAD_EMBED_DIM), 0.05, 0.0),
        "Wh.weight": ((rank, HEAD_HIDDEN_SIZE), 0.05, 0.0),
        "Wm.weight": ((feat, rank), 0.5 / math.sqrt(rank), 0.0),
        "M.weight": ((rank, rank), 0.25 / math.sqrt(rank), 0.0),
        "mlp.0.weight": ((hidden, 3 * k + s + 3 + d + feat), 0.05, 0.0),
        "mlp.0.bias": ((hidden,), 0.05, 0.0),
        "mlp.2.weight": ((k + 2, hidden), 0.4 / math.sqrt(hidden), 0.0),
        "mlp.2.bias": ((k + 2,), 0.05, 0.0),
        "mk_in.weight": ((hidden, k), 0.1, 0.0),
    }
    return {
        name: offset + scale * torch.randn(shape, generator=generator)
        for name, (shape, scale, offset) in spec.items()
    }


class HeadStep(NamedTuple):
    """The inputs of one forward, in its argument order, and its output."""

    ids: torch.Tensor
    lp: torch.Tensor
    root: torch.Tensor
    hidden: torch.Tensor
    in_nucleus: torch.Tensor
    noise: torch.Tensor
    markov: list[torch.Tensor]
    out: torch.Tensor


def _rms_normalize(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)


def _parent_tokens(ids: torch.Tensor, root: torch.Tensor) -> torch.Tensor:
    """Token of every parent slot of the rows `ids`, [d, K]: a candidate of
    the previous row for slots 0..K - 1 of rows 1.., the root otherwise."""
    d, k = ids.shape
    parent = root.expand(d, k + 1).clone()
    parent[1:, :k] = ids[:-1]
    return parent


def _rank_one_hot(tokens: torch.Tensor, row: torch.Tensor) -> torch.Tensor:
    """One-hot of the rank of `tokens[j, m]` in `row[j]`; the last class is
    "absent"."""
    eq = tokens[:, :, None] == row[:, None, :]
    num_candidates = row.shape[1]
    rank = torch.where(eq.any(-1), eq.float().argmax(-1), num_candidates)
    return F.one_hot(rank, num_candidates + 1).float()


def _head_feature(markov, ids: torch.Tensor, root: torch.Tensor) -> torch.Tensor:
    """Markov feature of every (parent slot, candidate): the candidate's share
    of the parent token's bigram counts and transition probabilities."""
    bigram_ids, bigram_counts, _, transition_ids, transition_probs = markov
    parent = _parent_tokens(ids, root)
    cand = ids[:, None, :, None]
    counts = (bigram_ids[parent][:, :, None] == cand) * bigram_counts[parent][
        :, :, None
    ]
    probs = (transition_ids[parent][:, :, None] == cand) * transition_probs[parent][
        :, :, None
    ]
    counts, probs = counts.sum(-1).double(), probs.double().sum(-1)
    sn, st = counts.sum(-1, keepdim=True), probs.sum(-1, keepdim=True)
    count_share = torch.where(sn > 0, counts / sn, 0.0)
    prob_share = torch.where(st > 0, probs / st, 0.0)
    both = (sn > 0) & (st > 0)
    m = torch.where(both, 0.5 * (count_share + prob_share), count_share + prob_share)
    return torch.log1p(m / 1e-3).float().half().float().bfloat16().float()


def _head_tables(state, embedding: torch.Tensor) -> list[torch.Tensor]:
    """`Wv`, `Wu` and `w` of every token's normalised embedding, in bf16.

    The vocabulary of the tests fits one chunk of the network's table build,
    so these products have the rounding of its tables.
    """
    x = _rms_normalize(embedding).bfloat16()
    names = ("Wv.weight", "Wu.weight", "w.weight")
    weights = (state[name].cuda().bfloat16() for name in names)
    cand_v, cand_u, cand_w = (F.linear(x, weight) for weight in weights)
    return [cand_v, cand_u, cand_w[:, 0]]


def _head_scores(state, tables, step: HeadStep, feature: torch.Tensor):
    """The head network: log-probability of every candidate under every parent
    slot, [d, K + 1, K] for the d rows of K candidates of `step`."""
    ids, lp, root = step.ids, step.lp, step.root
    d, k = ids.shape
    s = k + 1
    w = {name: value.cuda() for name, value in state.items()}
    cand_v, cand_u, bias = tables
    rank = cand_v.shape[1]

    x = _rms_normalize(step.hidden)
    hp = (x.bfloat16() @ w["Wh.weight"].bfloat16().t()).float()
    hp = F.layer_norm(hp, (rank,))
    hm = hp @ w["Wm.weight"].t()

    mass = lp.logsumexp(-1).clamp(max=0.0)
    none0 = torch.log(torch.clamp(-torch.expm1(mass), min=1e-6))
    lp_prev = torch.cat([torch.zeros_like(lp[:1]), lp[:-1]])
    context = torch.cat([lp, lp_prev, none0[:, None], torch.eye(d).cuda()], -1)
    parent = _parent_tokens(ids, root)
    parent_lp = torch.zeros(d, s).cuda()
    parent_lp[1:, :k] = lp[:-1]
    features = torch.cat(
        [
            context[:, None].expand(d, s, -1),
            torch.eye(s).cuda().expand(d, s, s),
            parent_lp[..., None],
            _rank_one_hot(parent, ids),
            hm[:, None].expand(d, s, -1),
        ],
        -1,
    )
    pre = features @ w["mlp.0.weight"].t() + w["mlp.0.bias"]
    act = F.silu(pre + feature @ w["mk_in.weight"].t())
    out = act @ w["mlp.2.weight"].t() + w["mlp.2.bias"]

    temp = torch.exp(w["log_a"][:, None] + out[..., k + 1])
    z = temp[..., None] * lp[:, None, :] + out[..., :k] + w["T"]
    z = z + w["alpha"][:, None, None] * feature
    absent = torch.full_like(ids[:1], -1)
    in_next = _rank_one_hot(ids, torch.cat([ids[1:], absent]))
    in_prev = _rank_one_hot(ids, torch.cat([absent, ids[:-1]]))
    cross = torch.cat([in_next, in_prev], -1) @ w["q.weight"][0]
    z = z + (bias[ids].float() + cross)[:, None, :]
    z = z + w["eq"][:, None, None] * (parent[..., None] == ids[:, None, :])
    u = F.layer_norm(cand_u[root[0]].float(), (rank,)).expand(d, s, rank).clone()
    u[1:, :k] = F.layer_norm(cand_u[ids[:-1]].float(), (rank,))
    q = u * w["g"][:, None, :] + u * (hp @ w["M.weight"].t())[:, None, :]
    q = q + (w["gh"] * hp)[:, None, :]
    z = z + torch.einsum("jsr,jcr->jsc", q, cand_v[ids].float()) / math.sqrt(rank)
    zn = none0[:, None] + w["bn"][:, None] + out[..., k]
    return torch.cat([z, zn[..., None]], -1).log_softmax(-1)[..., :k]


def _head_mix(scores, in_nucleus, noise, weight: float):
    """Mix the candidates inside the nucleus with the token that the sampler
    picks among them: with q = exp(S) and w = `weight`, the sampled-token
    weight of the head's config,
    log((1 - w) q + w sum(q) softmax(S + noise)); float64."""
    in_nucleus = in_nucleus.bool()[:, None, :].expand_as(scores)
    q = scores.exp()
    mass = torch.where(in_nucleus, q, 0.0).sum(-1, keepdim=True)
    noised = torch.where(in_nucleus, scores + noise[:, None, :], -math.inf)
    mixed = (1 - weight) * q + weight * mass * noised.softmax(-1)
    return torch.where(in_nucleus, mixed.log(), scores)


def head_reference(
    state, config: TreeHeadConfig, embedding: torch.Tensor, step: HeadStep
) -> torch.Tensor:
    """What the network of a head trained with `config` computes for one
    forward, by the readable definitions above: the mixed scores, float64
    [d, K + 1, K] for the d rows of K candidates of `step`."""
    feature = _head_feature(step.markov, step.ids, step.root)
    tables = _head_tables(state, embedding)
    scores = _head_scores(state, tables, step, feature)
    weight = config.sampled_token_weight
    return _head_mix(scores.double(), step.in_nucleus, step.noise, weight)
