# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Helpers of the TreeFlash tests of Nemotron-H. FlashInfer and cutlass are
imported inside the functions that need them: the module is also imported
where they are absent."""

import math
import random
from collections.abc import Sequence
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch
import torch.nn.functional as F

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.models.nemotron_h.nvidia.tree_head import NUM_CANDIDATES, NUM_PARENT_SLOTS
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_cutedsl
from vllm.v1.worker.gpu.spec_decode.treeflash.tree import TreeState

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
# Decode attention runs on XQA (12.x), with bf16 queries and a row mask, or
# on trtllm-gen (10.x), with fp8 queries and the window kernel.
XQA_DECODE = HAS_TREE_KERNELS and current_platform.is_device_capability_family(120)
requires_tree_kernels = pytest.mark.skipif(not HAS_TREE_KERNELS, reason=SKIP_REASON)
requires_cuda = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Triton kernels require CUDA"
)

DEVICE = torch.device("cuda")
FP8 = torch.float8_e4m3fn
# The trees of the LiLiCorr heads: the root and 7 draft nodes, the hedge of
# their training.
N_NODES = 8
NUM_DRAFTS = N_NODES - 1
HEDGE_WEIGHT = 0.5

# Draft trees as the parent of every node; node 0 is the root.
CHAIN = (-1, 0, 1, 2, 3, 4, 5, 6)
# Every draft is a child of the root: one parked state, loaded six times.
STAR = (-1, 0, 0, 0, 0, 0, 0, 0)
# Root paths 0-1, 0-2-3, 0-2-4-5-6 and 0-7: the state of node 0 is loaded
# twice, the second time after node 2 parked its own.
LATE_CHILD = (-1, 0, 0, 2, 2, 4, 5, 0)
# Four states are parked at once, the most a tree of 8 nodes can need.
FOUR_CARRIES = (-1, 0, 1, 2, 0, 3, 1, 2)
# Two interleaved chains, 0-1-3-5-7 and 0-2-4-6: carry slots are reused.
INTERLEAVED_CHAINS = (-1, 0, 0, 1, 2, 3, 4, 5)
# Root paths 0-1-2-3-6 and 0-1-2-3-4-5-7.
SPLIT = (-1, 0, 1, 2, 3, 4, 3, 5)
BUSHY = (-1, 0, 0, 1, 3, 3, 0, 4)
# 12 nodes (11 drafts): nodes 0-5 are parked at once, the most a tree of
# 12 nodes can need.
SIX_CARRIES = (-1, 0, 1, 2, 3, 4, 0, 5, 1, 2, 3, 4)


def random_tree(seed: int, num_nodes: int = N_NODES) -> tuple[int, ...]:
    rng = random.Random(seed)
    return (-1, *(rng.randrange(node) for node in range(1, num_nodes)))


def state_slots(num_nodes: int) -> list[int]:
    """State slots of a request, in an order that is not the order of the
    rows; block 0 is the null block."""
    return [5 * i % num_nodes + 1 for i in range(num_nodes)]


def root_path(parent: Sequence[int], node: int) -> list[int]:
    path = [node]
    while parent[path[0]] >= 0:
        path.insert(0, parent[path[0]])
    return path


def stage(
    tree: TreeState,
    parents: Sequence[Sequence[int]],
    seq_lens: torch.Tensor | None = None,
) -> None:
    """Stage one draft tree per request with the stage kernel, which
    `tests/v1/spec_decode/test_treeflash_tree.py` checks on every tree."""
    tree.parent.copy_(torch.tensor(parents, dtype=torch.int32))
    tree.active = True
    if seq_lens is None:
        seq_lens = torch.full_like(tree.prefix_lens, 2 * tree.num_nodes)
    tree.stage(seq_lens)


def staged_tree(parents: Sequence[Sequence[int]]) -> TreeState:
    tree = TreeState(len(parents), DEVICE, len(parents[0]))
    stage(tree, parents)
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


# Bounds of an fp32 state against the stock kernel's: of the value, and of the
# rms of the state (on the test inputs at most 5.6e-6 of the rms differ).
FP32_STATE_RTOL, FP32_STATE_ATOL = 1e-4, 1e-5


def assert_state_matches(
    actual: torch.Tensor, expected: torch.Tensor, max_differing: float
) -> None:
    """A bf16 state within bf16 rounding; an fp32 state, never rounded, within
    the fp32 rounding of the two kernels' `exp`, `log` and sums."""
    if actual.dtype == torch.bfloat16:
        assert_within_bf16_rounding(actual, expected, max_differing)
    else:
        atol = FP32_STATE_ATOL * expected.square().mean().sqrt().item()
        torch.testing.assert_close(actual, expected, rtol=FP32_STATE_RTOL, atol=atol)


# An attention layer in Super's geometry with an fp8 cache.
NUM_HEADS = 32
NUM_KV_HEADS = 2
HEAD_SIZE = 128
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
# Queries are fp8 with the layer's q scale, or bf16 (XQA) without one.
QUERY_DTYPE = torch.bfloat16 if XQA_DECODE else FP8
BMM1 = HEAD_SIZE**-0.5 * (1.0 if XQA_DECODE else Q_SCALE) * K_SCALE
BMM2 = V_SCALE


def make_impl(
    vllm_config: VllmConfig | None = None, num_nodes: int = N_NODES, **layer_args
):
    """The tree impl of the attention layer, for trees of `num_nodes`."""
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
    # The impl takes fp8 queries only when it is built under a config.
    vllm_config = vllm_config or VllmConfig()
    vllm_config.speculative_config = speculative_config(num_nodes)
    with set_current_vllm_config(vllm_config):
        return TreeVerifyFlashInferBackend.get_impl_cls()(**(args | layer_args))


def speculative_config(num_nodes: int) -> SimpleNamespace:
    """The field of a speculative configuration that sizes the tree layers."""
    return SimpleNamespace(num_speculative_tokens=num_nodes - 1)


def random_fp8(shape: tuple[int, ...], std: float, seed: int) -> torch.Tensor:
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    return (std * torch.randn(shape, device=DEVICE, generator=generator)).to(FP8)


def rel_rms(rows: torch.Tensor, expected: torch.Tensor) -> float:
    """Root mean square of the difference, relative to that of `expected`."""
    rows, expected = rows.double(), expected.double()
    return ((rows - expected).square().mean() / expected.square().mean()).sqrt().item()


class VerifyStep:
    """A verify step of one request on the attention layer: `prefix_len`
    committed tokens in the request's blocks, then the N rows of the tree
    `parent` in node order. Every tensor a step reads keeps its address."""

    def __init__(self, parent: tuple[int, ...], prefix_len: int) -> None:
        from vllm.v1.attention.backends.flashinfer import (
            FlashInferDecodeKernel,
            FlashInferMetadata,
            FlashInferTrtllmAPIDecode,
            _make_xqa_draft_block_mask,
        )
        from vllm.v1.kv_cache_interface import KVCacheLayout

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
        self.num_nodes = num_nodes = len(parent)
        self.query = torch.zeros(
            (num_nodes, NUM_HEADS, HEAD_SIZE), dtype=QUERY_DTYPE, device=DEVICE
        )
        self.output = torch.zeros_like(self.query, dtype=torch.bfloat16)
        self.layer = SimpleNamespace(
            _q_scale=torch.tensor(Q_SCALE, device=DEVICE),
            _q_scale_float=Q_SCALE,
            _k_scale_float=K_SCALE,
            _v_scale_float=V_SCALE,
        )
        self.tree = TreeState(1, DEVICE, num_nodes)
        self.impl = make_impl(num_nodes=num_nodes)
        self.impl.bind_tree(self.tree)
        self.metadata = FlashInferMetadata(
            kv_cache_layout=KVCacheLayout.LBHNC,
            num_actual_tokens=num_nodes,
            slot_mapping=torch.zeros(num_nodes, dtype=torch.int64, device=DEVICE),
            q_data_type_prefill=FP8,
            q_data_type_decode=QUERY_DTYPE,
            num_decodes=1,
            num_decode_tokens=num_nodes,
            num_prefills=0,
            num_prefill_tokens=0,
            causal=True,
            prefill=None,
            decode=FlashInferTrtllmAPIDecode(
                kernel=FlashInferDecodeKernel.XQA
                if XQA_DECODE
                else FlashInferDecodeKernel.TRTLLM_GEN,
                block_tables=self.block_tables,
                seq_lens=self.seq_lens,
                max_seq_len=MAX_SEQ_LEN,
                q_len_per_req=num_nodes,
                # The causal mask of the stock builder.
                mask=_make_xqa_draft_block_mask(num_nodes, True, DEVICE)[None]
                if XQA_DECODE
                else None,
            ),
        )
        self.stage(parent, prefix_len)

    def stage(self, parent: tuple[int, ...], prefix_len: int) -> None:
        """Set the step's tree, lengths, cache slots, queries and window
        tokens. The window competes with a long prefix: its share of a row's
        attention spreads from 0 to 1 over the heads."""
        self.parent = parent
        self.prefix_len = prefix_len
        self.seq_lens.fill_(prefix_len + self.num_nodes)
        stage(self.tree, [parent], self.seq_lens)
        self.positions = prefix_len + torch.arange(self.num_nodes, device=DEVICE)
        pages, offsets = self.slots(self.positions)
        self.metadata.slot_mapping.copy_(pages * PAGE_TOKENS + offsets)
        self.query.copy_(random_fp8(tuple(self.query.shape), 2.0, seed=prefix_len))
        window = torch.arange(
            max(prefix_len - self.num_nodes + 1, 0),
            prefix_len + self.num_nodes,
            device=DEVICE,
        )
        shape = (len(window), NUM_KV_HEADS, HEAD_SIZE)
        key_std = max(0.5, (math.log(max(prefix_len, 2)) + 0.5) / 3)
        keys = random_fp8(shape, key_std, seed=prefix_len + 1)
        values = random_fp8(shape, 1.0, seed=prefix_len + 2)
        self.write(window, torch.cat([keys, values], dim=-1).view(torch.uint8))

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
# The kernel and torch add the same fp32 products in different orders. With
# the weight scales of `head_state` the partial sums of a score stay below
# about 16: a few hundred roundings of at most 16 * 2^-24 = 1e-6 add up to
# about 1e-5 at worst, a decade below the bound.
HEAD_SCORE_ATOL = 1e-4


def head_state(
    generator: torch.Generator,
    rank: int,
    hidden: int,
    feat: int,
    num_drafts: int = NUM_DRAFTS,
    embed_dim: int = HEAD_EMBED_DIM,
    hidden_size: int = HEAD_HIDDEN_SIZE,
) -> dict[str, torch.Tensor]:
    """A random head; `embed_dim` and `hidden_size` are the widths of the
    target's token embedding and of the drafter rows."""
    d, k, s = num_drafts, NUM_CANDIDATES, NUM_PARENT_SLOTS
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
        "w.weight": ((1, embed_dim), 0.02, 0.0),
        "Wv.weight": ((rank, embed_dim), 0.05, 0.0),
        "Wu.weight": ((rank, embed_dim), 0.05, 0.0),
        "Wh.weight": ((rank, hidden_size), 0.05, 0.0),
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
    kept: torch.Tensor
    noise: torch.Tensor
    markov: list[torch.Tensor]
    out: torch.Tensor


def _rms_normalize(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)


def _parent_tokens(ids: torch.Tensor, root: torch.Tensor) -> torch.Tensor:
    """Token of every parent slot: a candidate of the previous row for slots
    0..19 of rows 1.., the root otherwise."""
    parent = root.expand(len(ids), NUM_PARENT_SLOTS).clone()
    parent[1:, :NUM_CANDIDATES] = ids[:-1]
    return parent


def _rank_one_hot(tokens: torch.Tensor, row: torch.Tensor) -> torch.Tensor:
    """One-hot of the rank of `tokens[j, m]` in `row[j]`; the last class is
    "absent"."""
    eq = tokens[:, :, None] == row[:, None, :]
    rank = torch.where(eq.any(-1), eq.float().argmax(-1), NUM_CANDIDATES)
    return F.one_hot(rank, NUM_CANDIDATES + 1).float()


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
    slot, [K, 21, 20]."""
    d, k, s = len(step.ids), NUM_CANDIDATES, NUM_PARENT_SLOTS
    ids, lp, root = step.ids, step.lp, step.root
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


def _head_hedge(scores, kept, noise, hedge_weight):
    """Mix the kept candidates with the sampler's draw among them: with
    q = exp(S), log((1 - w) q + w sum(q) softmax(S + noise)); float64."""
    kept = kept.bool()[:, None, :].expand_as(scores)
    q = scores.exp()
    mass = torch.where(kept, q, 0.0).sum(-1, keepdim=True)
    noised = torch.where(kept, scores + noise[:, None, :], -math.inf)
    mixed = (1 - hedge_weight) * q + hedge_weight * mass * noised.softmax(-1)
    return torch.where(kept, mixed.log(), scores)


def head_reference(
    state, embedding: torch.Tensor, step: HeadStep, hedge_weight: float = HEDGE_WEIGHT
) -> torch.Tensor:
    """What the head network computes for one forward, by the readable
    definitions above: the hedged scores, float64 [K, 21, 20]."""
    feature = _head_feature(step.markov, step.ids, step.root)
    tables = _head_tables(state, embedding)
    scores = _head_scores(state, tables, step, feature)
    return _head_hedge(scores.double(), step.kept, step.noise, hedge_weight)
