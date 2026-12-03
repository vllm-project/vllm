# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime of the TreeFlash tree head: from the drafter's K mask-slot rows to
a tree of K + 1 nodes, K being the depth of the head's checkpoint.

A draft step is the lattice (the 20 best tokens of each drafter row, logit
descending then token id ascending, with their log-probabilities and
nucleus), the sampler noise at each candidate, the head network's scores and
the best-first builder. The Markov tables that the network reads are kept
here. `draft` has no host sync and is recorded in the drafter's CUDA graph.
"""

from typing import Any

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noise

# Logits that one program of `_block_top_k_kernel` scans.
_BLOCK_SIZE = 2048
# Score of an offer that is not finite: below every sum of log-probabilities.
_LOWEST_SCORE = -3.0e38
# (dtype, value of an empty entry) of the Markov tables: bigram ids, counts and
# last-seen stamps, then transition ids and probabilities.
_MARKOV_TABLES = (
    (torch.int32, -1),
    (torch.int32, 0),
    (torch.int32, -1),
    (torch.int32, -1),
    (torch.float32, 0.0),
)


@triton.jit
def _block_top_k_kernel(
    logits_ptr,
    logits_stride,
    vocab_size,
    block_values_ptr,
    block_ids_ptr,
    block_sums_ptr,
    num_blocks,
    TOP_K: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """First half of a top-k over the vocabulary: the `TOP_K` largest logits
    of one block of one row in descending order (the smaller token id first
    among equals, `-inf` padding) and `sum(exp(logit - block maximum))`.
    Logits that are not finite are never selected and carry no mass."""
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    offsets = tl.arange(0, BLOCK_SIZE)
    token_ids = block * BLOCK_SIZE + offsets
    logits = tl.load(
        logits_ptr + row * logits_stride + token_ids,
        mask=token_ids < vocab_size,
        other=float("-inf"),
    ).to(tl.float32)
    logits = tl.where(tl.abs(logits) < float("inf"), logits, float("-inf"))

    out = (row * num_blocks + block) * TOP_K
    remaining = logits
    for k in tl.static_range(TOP_K):
        # Among equal values `tl.max` returns the leftmost, the smaller id.
        value, best = tl.max(remaining, axis=0, return_indices=True)
        tl.store(block_values_ptr + out + k, value)
        tl.store(block_ids_ptr + out + k, block * BLOCK_SIZE + best)
        remaining = tl.where(offsets == best, float("-inf"), remaining)

    block_max = tl.max(logits, axis=0)
    terms = tl.where(logits > float("-inf"), tl.exp(logits - block_max), 0.0)
    tl.store(
        block_sums_ptr + row * num_blocks + block,
        tl.sum(terms.to(tl.float64), axis=0),
    )


@triton.jit
def _merge_block_top_k(
    block_values_ptr,
    block_ids_ptr,
    block_sums_ptr,
    row,
    num_blocks,
    lane,
    TOP_K: tl.constexpr,
    BLOCK_LANES: tl.constexpr,
):
    """Second half of a top-k over the vocabulary: a merge of the sorted
    lists of a row's blocks.

    Returns the row's `TOP_K` largest logits and their token ids in the lanes
    `0..TOP_K - 1` of vectors shaped like `lane` (the smaller token id first
    among equals, `-inf` behind the finite logits), and the row's log-sum-exp
    as an fp64 scalar.
    """
    block = tl.arange(0, BLOCK_LANES)
    is_block = block < num_blocks
    lists = row * num_blocks * TOP_K
    heads = tl.full([BLOCK_LANES], 0, tl.int32)
    # Position in the row's lists of the entry that each lane takes.
    taken = tl.full(lane.shape, 0, tl.int32)
    for k in tl.static_range(TOP_K):
        head_values = tl.load(
            block_values_ptr + lists + block * TOP_K + heads,
            mask=is_block & (heads < TOP_K),
            other=float("-inf"),
        )
        # The leftmost of equal heads: blocks are in token order.
        _, best = tl.max(head_values, axis=0, return_indices=True)
        head = tl.sum(tl.where(block == best, heads, 0), axis=0)
        taken = tl.where(lane == k, best * TOP_K + head, taken)
        heads = tl.where(block == best, heads + 1, heads)
    is_top = lane < TOP_K
    values = tl.load(block_values_ptr + lists + taken, mask=is_top, other=float("-inf"))
    ids = tl.load(block_ids_ptr + lists + taken, mask=is_top, other=0)

    # Each block summed relative to its own maximum, its first list entry.
    block_max = tl.load(
        block_values_ptr + lists + block * TOP_K, mask=is_block, other=float("-inf")
    )
    block_sum = tl.load(
        block_sums_ptr + row * num_blocks + block, mask=is_block, other=0.0
    )
    row_max = tl.max(block_max, axis=0)
    shares = block_sum * tl.exp(block_max.to(tl.float64) - row_max)
    partition = tl.sum(tl.where(block_max > float("-inf"), shares, 0.0), axis=0)
    return values, ids, row_max + tl.log(partition)


@triton.jit
def _lattice_kernel(
    block_values_ptr,
    block_ids_ptr,
    block_sums_ptr,
    num_blocks,
    ids_ptr,
    lp_ptr,
    kept_ptr,
    TOP_K: tl.constexpr,
    TOP_P: tl.constexpr,
    LANES: tl.constexpr,
    BLOCK_LANES: tl.constexpr,
):
    """Lattice row of one drafter row. A candidate is `kept` while the mass
    before it, in the softmax over the row's candidates, is below `TOP_P`; an
    entry without a finite logit is token 0 at `-inf`, not kept."""
    row = tl.program_id(0)
    lane = tl.arange(0, LANES)
    values, ids, log_partition = _merge_block_top_k(
        block_values_ptr,
        block_ids_ptr,
        block_sums_ptr,
        row,
        num_blocks,
        lane,
        TOP_K=TOP_K,
        BLOCK_LANES=BLOCK_LANES,
    )
    valid = values > float("-inf")
    lp = values - log_partition.to(tl.float32)

    weights = tl.exp(values.to(tl.float64) - tl.max(values, axis=0))
    weights = tl.where(valid, weights, 0.0)
    probs = weights / tl.sum(weights, axis=0)
    # A Python float in a comparison is rounded to fp32 first.
    top_p = tl.full((), TOP_P, tl.float64)
    kept = valid & (tl.cumsum(probs) - probs < top_p)

    out = row * TOP_K + lane
    is_candidate = lane < TOP_K
    tl.store(ids_ptr + out, tl.where(valid, ids, 0), mask=is_candidate)
    tl.store(lp_ptr + out, tl.where(valid, lp, float("-inf")), mask=is_candidate)
    tl.store(kept_ptr + out, kept.to(tl.uint8), mask=is_candidate)


@triton.jit
def _candidate_noise_kernel(
    noise_ptr,
    noise_stride,
    ids_ptr,
    ids_stride,
    seeds_ptr,
    temperature_ptr,
    sample_pos_ptr,
    req_state_ptr,
    num_candidates,
    BLOCK_K: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    """noise[row, k] = the Gumbel noise the target's sampler adds at ids[row, k].

    Zero unless the request samples at temperature 1.0: the head does not
    model the scaled logits of another temperature.
    """
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < num_candidates
    # -1 marks an inert sampling row (graph capture, dummy batches).
    req_state = tl.load(req_state_ptr + row).to(tl.int64)
    live = req_state >= 0
    req_state = tl.maximum(req_state, 0)
    seed = tl.load(seeds_ptr + req_state)
    temperature = tl.load(temperature_ptr + req_state)
    # A draw is keyed by the position before the sampled token.
    pos = tl.load(sample_pos_ptr + row) - 1
    ids = tl.load(ids_ptr + row * ids_stride + offsets, mask=mask, other=0).to(tl.int32)
    noise = gumbel_noise(seed, pos, ids, USE_FP64=USE_FP64).to(tl.float64)
    noise = tl.where(live & (temperature == 1.0), noise, 0.0)
    tl.store(noise_ptr + row * noise_stride + offsets, noise, mask=mask)


@triton.jit
def _tree_builder_kernel(
    scores_ptr,
    ids_ptr,
    parent_ptr,
    drafts_ptr,
    NUM_NODES: tl.constexpr,
    NUM_CANDIDATES: tl.constexpr,
    NUM_PARENT_SLOTS: tl.constexpr,
    LOWEST_SCORE: tl.constexpr,
    BLOCK_OFFERS: tl.constexpr,
    SPINE_SLOTS: tl.constexpr,
):
    """Best-first tree over the network's scores; one program.

    Node 0 is the root (the last parent slot, score 0). A node at depth `d`
    offers the candidates of drafter row `d`, each at the node's score plus
    its score under the node's parent slot; candidate `c` of a row is parent
    slot `c` of the next row. Offer `NUM_CANDIDATES * n + c` is candidate `c`
    as a child of node `n`. `NUM_NODES - 1` times the best open offer, the
    earliest among equals, becomes the next node, so `parent[i] < i` and
    `drafts` holds the tokens of the nodes `1..` in node order.

    With `SPINE_SLOTS`, a node off the spine (the chain of first candidates
    below the root) is parent slot `NUM_CANDIDATES + c` instead.
    """
    offer = tl.arange(0, BLOCK_OFFERS)
    # -inf: closed, i.e. not offered yet or already a node.
    frontier = tl.full([BLOCK_OFFERS], float("-inf"), tl.float64)
    # Drafter row of each offered candidate, and 1 if its parent is on the
    # spine.
    offer_row = tl.full([BLOCK_OFFERS], 0, tl.int32)
    offer_spine = tl.full([BLOCK_OFFERS], 0, tl.int32)
    tl.store(parent_ptr, -1)
    # The newest node: the row and the parent slot of its children, its score
    # and 1 if it is on the spine.
    row = 0
    slot = NUM_PARENT_SLOTS - 1
    score = 0.0
    spine = 1
    for node in tl.static_range(1, NUM_NODES):
        candidate = offer - (node - 1) * NUM_CANDIDATES
        offered = (candidate >= 0) & (candidate < NUM_CANDIDATES)
        children = score + tl.load(
            scores_ptr + (row * NUM_PARENT_SLOTS + slot) * NUM_CANDIDATES + candidate,
            mask=offered,
            other=0.0,
        )
        # An open offer outranks every closed one whatever the network wrote.
        children = tl.where(children > LOWEST_SCORE, children, LOWEST_SCORE)
        frontier = tl.where(offered, children, frontier)
        offer_row = tl.where(offered, row, offer_row)
        if SPINE_SLOTS:
            offer_spine = tl.where(offered, spine, offer_spine)

        # Among equal scores `tl.max` returns the leftmost, the earliest offer.
        score, best = tl.max(frontier, axis=0, return_indices=True)
        frontier = tl.where(offer == best, float("-inf"), frontier)
        best_row = tl.sum(tl.where(offer == best, offer_row, 0), axis=0)
        slot = best % NUM_CANDIDATES
        tl.store(parent_ptr + node, best // NUM_CANDIDATES)
        token = tl.load(ids_ptr + best_row * NUM_CANDIDATES + slot)
        tl.store(drafts_ptr + node - 1, token)
        row = best_row + 1
        if SPINE_SLOTS:
            parent_spine = tl.sum(tl.where(offer == best, offer_spine, 0), axis=0)
            spine = parent_spine * (slot == 0).to(tl.int32)
            slot += (1 - spine) * NUM_CANDIDATES


def build_tree(
    scores: torch.Tensor,  # fp64 [K, parent slots, candidates]
    ids: torch.Tensor,  # int64 [K, candidates]
    parent: torch.Tensor,  # out, int32 [K + 1]
    drafts: torch.Tensor,  # out, int64 [K]
    spine_slots: bool = False,
) -> None:
    """Launch the best-first builder (`_tree_builder_kernel`) over `scores`."""
    num_drafts, num_parent_slots, num_candidates = scores.shape
    _tree_builder_kernel[(1,)](
        scores,
        ids,
        parent,
        drafts,
        NUM_NODES=num_drafts + 1,
        NUM_CANDIDATES=num_candidates,
        NUM_PARENT_SLOTS=num_parent_slots,
        LOWEST_SCORE=_LOWEST_SCORE,
        # Every node but the last offers its candidates.
        BLOCK_OFFERS=triton.next_power_of_2(num_drafts * num_candidates),
        SPINE_SLOTS=spine_slots,
        num_warps=1,
    )


@triton.jit
def _count_successor(ids, counts, stamps, lane, successor, stamp, apply):
    """One more `successor` on a bigram row held in registers, if `apply`. A
    new successor replaces the least recently seen entry, the first among
    equals: empty entries carry the stamp -1."""
    known = ids == successor
    is_known = tl.max(known.to(tl.int32), axis=0) > 0
    _, oldest = tl.min(stamps, axis=0, return_indices=True)
    entry = tl.where(is_known, known, lane == oldest) & apply
    counts = tl.where(entry, tl.where(is_known, counts, 0) + 1, counts)
    ids = tl.where(entry, successor.to(tl.int32), ids)
    stamps = tl.where(entry, stamp.to(tl.int32), stamps)
    return ids, counts, stamps


@triton.jit(do_not_specialize=["num_pairs"])
def _markov_prompt_kernel(
    tokens_ptr,
    order_ptr,
    num_pairs,
    vocab_size,
    bigram_ids_ptr,
    bigram_counts_ptr,
    bigram_stamps_ptr,
    SLOTS: tl.constexpr,
):
    """Bigram rows of a request's text so far, on cleared tables.

    Pair `i` is `(tokens[i], tokens[i + 1])` with the stamp `i + 1`; `order`
    is the stable argsort of the pairs' first tokens. The program of a token's
    first sorted pair replays all pairs of that token on its row, in text
    order. Tokens outside the vocabulary count nowhere.
    """
    pair = tl.program_id(0).to(tl.int64)
    token = tl.load(tokens_ptr + tl.load(order_ptr + pair))
    previous = tl.load(tokens_ptr + tl.load(order_ptr + tl.maximum(pair - 1, 0)))
    is_repeat = (pair > 0) & (previous == token)
    if (token < 0) | (token >= vocab_size) | is_repeat:
        return

    lane = tl.arange(0, SLOTS)
    row = token * SLOTS + lane
    ids = tl.load(bigram_ids_ptr + row)
    counts = tl.load(bigram_counts_ptr + row)
    stamps = tl.load(bigram_stamps_ptr + row)
    current = token
    while current == token:
        position = tl.load(order_ptr + pair)
        successor = tl.load(tokens_ptr + position + 1)
        in_vocabulary = (successor >= 0) & (successor < vocab_size)
        ids, counts, stamps = _count_successor(
            ids, counts, stamps, lane, successor, position + 1, in_vocabulary
        )
        pair += 1
        more = pair < num_pairs
        following = tl.load(order_ptr + pair, mask=more, other=0)
        current = tl.load(tokens_ptr + following, mask=more, other=-1)
    tl.store(bigram_ids_ptr + row, ids)
    tl.store(bigram_counts_ptr + row, counts)
    tl.store(bigram_stamps_ptr + row, stamps)


@triton.jit(do_not_specialize=["clock"])
def _markov_update_kernel(
    block_values_ptr,
    block_ids_ptr,
    block_sums_ptr,
    num_blocks,
    tokens_ptr,
    path_ptr,
    count_ptr,
    sampled_ptr,
    clock,
    vocab_size,
    bigram_ids_ptr,
    bigram_counts_ptr,
    bigram_stamps_ptr,
    transition_ids_ptr,
    transition_probs_ptr,
    NUM_NODES: tl.constexpr,
    NODE_LANES: tl.constexpr,  # NUM_NODES rounded up to a power of two
    SLOTS: tl.constexpr,
    TOP_P: tl.constexpr,
    BLOCK_LANES: tl.constexpr,
):
    """Markov tables after a verified tree; program `i` has node `i` and
    depth `i` of the accepted path.

    Transition row of the node's token: the target's `SLOTS` most probable
    next tokens after node `i`, a probability being zero once the mass before
    it reaches `TOP_P`; the latest node wins among nodes with one token.
    Bigram rows: the pairs of the committed text (the accepted path, then the
    bonus token) with the stamps `clock + 1..`; the program of a token's
    first pair replays all pairs of that token.
    """
    node = tl.program_id(0)
    lane = tl.arange(0, SLOTS)
    nodes = tl.arange(0, NODE_LANES)
    is_node = nodes < NUM_NODES
    tokens = tl.load(tokens_ptr + nodes, mask=is_node, other=-1)
    token = tl.load(tokens_ptr + node)

    values, ids, log_partition = _merge_block_top_k(
        block_values_ptr,
        block_ids_ptr,
        block_sums_ptr,
        node,
        num_blocks,
        lane,
        TOP_K=SLOTS,
        BLOCK_LANES=BLOCK_LANES,
    )
    valid = values > float("-inf")
    probs = tl.where(valid, tl.exp(values.to(tl.float64) - log_partition), 0.0)
    # A Python float in a comparison is rounded to fp32 first.
    top_p = tl.full((), TOP_P, tl.float64)
    probs = tl.where(tl.cumsum(probs) - probs < top_p, probs, 0.0)
    held_later = tl.max(((tokens == token) & (nodes > node)).to(tl.int32), axis=0)
    write = (held_later == 0) & (token >= 0) & (token < vocab_size)
    row = token * SLOTS + lane
    tl.store(transition_ids_ptr + row, tl.where(valid, ids, -1), mask=write)
    tl.store(transition_probs_ptr + row, probs.to(tl.float32), mask=write)

    # The committed text: tokens[path[k]] for k <= count, then the bonus token.
    count = tl.load(count_ptr)
    text = tl.load(
        tokens_ptr + tl.load(path_ptr + nodes, mask=is_node, other=0),
        mask=nodes <= count,
        other=-1,
    )
    source = tl.load(
        tokens_ptr + tl.load(path_ptr + node), mask=node <= count, other=-1
    )
    seen_before = tl.max(((text == source) & (nodes < node)).to(tl.int32), axis=0)
    if (source < 0) | (source >= vocab_size) | (seen_before != 0):
        return

    row = source * SLOTS + lane
    ids = tl.load(bigram_ids_ptr + row)
    counts = tl.load(bigram_counts_ptr + row)
    stamps = tl.load(bigram_stamps_ptr + row)
    bonus = tl.load(sampled_ptr + count)
    current = tl.load(tokens_ptr + tl.load(path_ptr))
    for depth in tl.static_range(NUM_NODES):
        following = bonus
        if depth + 1 < NUM_NODES:
            on_path = tl.load(
                tokens_ptr + tl.load(path_ptr + depth + 1),
                mask=depth < count,
                other=-1,
            )
            following = tl.where(depth == count, bonus, on_path)
        is_pair = (depth <= count) & (current == source)
        in_vocabulary = (following >= 0) & (following < vocab_size)
        ids, counts, stamps = _count_successor(
            ids,
            counts,
            stamps,
            lane,
            following,
            clock + depth + 1,
            is_pair & in_vocabulary,
        )
        current = following
    tl.store(bigram_ids_ptr + row, ids)
    tl.store(bigram_counts_ptr + row, counts)
    tl.store(bigram_stamps_ptr + row, stamps)


class TreeHead:
    """Lattice, sampler noise, tree builder and Markov tables of one request."""

    def __init__(self, network: Any, device: torch.device) -> None:
        """Allocate the buffers of one request for `network`, which is called
        as `network(ids, lp, root, hidden, kept, noise, markov, out)` and
        whose `num_drafts`, `num_candidates`, `num_parent_slots`,
        `markov_slots`, `nucleus_top_p` and `vocab_size` size them. A tree
        has one node per draft row and the root."""
        self.network = network
        self.vocab_size: int = network.vocab_size
        self.num_drafts: int = network.num_drafts
        self.num_nodes = self.num_drafts + 1
        self.num_candidates: int = network.num_candidates
        self.num_parent_slots: int = network.num_parent_slots
        self.markov_slots: int = network.markov_slots
        self.nucleus_top_p: float = network.nucleus_top_p
        self._num_blocks = triton.cdiv(self.vocab_size, _BLOCK_SIZE)

        def zeros(*shape: int, dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(*shape, dtype=dtype, device=device)

        def block_lists(rows: int, top_k: int) -> tuple[torch.Tensor, ...]:
            # Values, token ids and partition share of every block of a row.
            return (
                zeros(rows, self._num_blocks, top_k, dtype=torch.float32),
                zeros(rows, self._num_blocks, top_k, dtype=torch.int32),
                zeros(rows, self._num_blocks, dtype=torch.float64),
            )

        d, k = self.num_drafts, self.num_candidates
        self._root = zeros(1, dtype=torch.int64)
        self._lattice_blocks = block_lists(d, k)
        # Per drafter row [K, 20]: the candidate tokens, their log-probabilities,
        # 1 for those in the nucleus of the row, the sampler's noise at each.
        self.ids = zeros(d, k, dtype=torch.int64)
        self.lp = zeros(d, k, dtype=torch.float32)
        self.kept = zeros(d, k, dtype=torch.uint8)
        self.noise = zeros(d, k, dtype=torch.float64)
        # [K, 21, 20]: the network's log-probability of each candidate under
        # each parent slot.
        self.scores = zeros(d, self.num_parent_slots, k, dtype=torch.float64)
        # [vocab, 8] each: the successors seen after a token in the request's
        # text, and the target's top next tokens at the latest verified node
        # holding the token.
        self.markov = [
            torch.full(
                (self.vocab_size, self.markov_slots), empty, dtype=dtype, device=device
            )
            for dtype, empty in _MARKOV_TABLES
        ]
        # Last stamp given to a pair of the request's text.
        self._clock = 0
        self._transition_blocks = block_lists(self.num_nodes, self.markov_slots)

    def _block_top_k(
        self, logits: torch.Tensor, blocks: tuple[torch.Tensor, ...]
    ) -> None:
        """Launch the per-block half of a top-k over the rows of `blocks`."""
        num_rows, _, top_k = blocks[0].shape
        _block_top_k_kernel[(num_rows, self._num_blocks)](
            logits,
            logits.stride(0),
            self.vocab_size,
            *blocks,
            self._num_blocks,
            TOP_K=top_k,
            BLOCK_SIZE=_BLOCK_SIZE,
        )

    def draft(
        self,
        hidden: torch.Tensor,  # [K, hidden_size], the drafter's mask-slot rows
        logits: torch.Tensor,  # [K, vocab], their LM-head logits
        root: torch.Tensor,  # [1], the pending token
        seeds: torch.Tensor,  # int64 [max_num_reqs]
        temperature: torch.Tensor,  # fp32 [max_num_reqs]
        sample_pos: torch.Tensor,  # int64 [K], position of each draft slot
        sample_idx_mapping: torch.Tensor,  # [K], request slot, -1 if inert
        use_fp64_gumbel: bool,
        parent: torch.Tensor,  # out, int32 [K + 1]: parent of each node, root -1
        drafts: torch.Tensor,  # out, int64 [K]: tokens of nodes 1..K
    ) -> None:
        """Build the next tree. Device work only, with no host sync."""
        # Graph capture and dummy batches feed arbitrary ids.
        self._root.copy_(root).clamp_(0, self.vocab_size - 1)
        self._candidates(
            logits, seeds, temperature, sample_pos, sample_idx_mapping, use_fp64_gumbel
        )
        self.network(
            self.ids,
            self.lp,
            self._root,
            hidden,
            self.kept,
            self.noise,
            self.markov,
            self.scores,
        )
        build_tree(self.scores, self.ids, parent, drafts)

    def _candidates(
        self,
        logits: torch.Tensor,
        seeds: torch.Tensor,
        temperature: torch.Tensor,
        sample_pos: torch.Tensor,
        sample_idx_mapping: torch.Tensor,
        use_fp64_gumbel: bool,
    ) -> None:
        """The lattice of the drafter rows and the sampler noise at each
        candidate, into `ids`, `lp`, `kept` and `noise`."""
        self._block_top_k(logits, self._lattice_blocks)
        num_candidates = self.num_candidates
        _lattice_kernel[(self.num_drafts,)](
            *self._lattice_blocks,
            self._num_blocks,
            self.ids,
            self.lp,
            self.kept,
            TOP_K=num_candidates,
            TOP_P=self.nucleus_top_p,
            LANES=triton.next_power_of_2(num_candidates),
            BLOCK_LANES=triton.next_power_of_2(self._num_blocks),
            num_warps=1,
        )
        _candidate_noise_kernel[(self.num_drafts,)](
            self.noise,
            self.noise.stride(0),
            self.ids,
            self.ids.stride(0),
            seeds,
            temperature,
            sample_pos,
            sample_idx_mapping,
            num_candidates,
            BLOCK_K=triton.next_power_of_2(num_candidates),
            USE_FP64=use_fp64_gumbel,
            num_warps=1,
        )

    def start_request(self, tokens: torch.Tensor) -> None:
        """Rebuild the Markov tables from `tokens`, int64 [L + 1]: the prompt,
        then the first sampled token."""
        for table, (_, empty) in zip(self.markov, _MARKOV_TABLES):
            table.fill_(empty)
        num_pairs = tokens.numel() - 1
        self._clock = num_pairs
        if num_pairs == 0:
            return
        # A stable sort groups the pairs by their first token, in text order.
        order = torch.argsort(tokens[:-1], stable=True)
        _markov_prompt_kernel[(num_pairs,)](
            tokens,
            order,
            num_pairs,
            self.vocab_size,
            *self.markov[:3],
            SLOTS=self.markov_slots,
            num_warps=1,
        )

    def update(
        self,
        logits: torch.Tensor,  # [K + 1, vocab], the target's rows in node order
        tokens: torch.Tensor,  # int64 [1, K + 1], the token of each node
        path: torch.Tensor,  # int32 [K + 1], the accepted node at each depth
        count: torch.Tensor,  # int32 [1], the accepted draft nodes
        sampled: torch.Tensor,  # int64 [1, K + 1], accepted tokens, then the bonus
    ) -> None:
        """Fold a verified tree into the Markov tables."""
        self._block_top_k(logits, self._transition_blocks)
        _markov_update_kernel[(self.num_nodes,)](
            *self._transition_blocks,
            self._num_blocks,
            tokens,
            path,
            count,
            sampled,
            self._clock,
            self.vocab_size,
            *self.markov,
            NUM_NODES=self.num_nodes,
            NODE_LANES=triton.next_power_of_2(self.num_nodes),
            SLOTS=self.markov_slots,
            TOP_P=self.nucleus_top_p,
            BLOCK_LANES=triton.next_power_of_2(self._num_blocks),
            num_warps=1,
        )
        # The accepted count is on the device: a tree takes K + 1 stamps.
        self._clock += self.num_nodes
