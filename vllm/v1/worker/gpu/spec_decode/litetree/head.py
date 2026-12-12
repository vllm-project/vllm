# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime of the LiteTree tree head: from the drafter's mask-slot rows to
a draft tree of the root and one node per row.

A mask-slot row is the drafter's hidden state at one of its masked input
positions, one per draft token. A draft step is the candidate table (the best
tokens of each drafter row, as many as the head has candidates per row, logit
descending then token id ascending, with their log-probabilities and a flag
for those inside the top-p nucleus of the row), the sampler noise at each
candidate, the head network's scores and the best-first tree builder. The
Markov tables that the network reads are kept here: for each token, the
tokens that followed it in the request's text (the bigram tables) and the
target's most probable next tokens after it (the transition tables). `draft`
has no host sync and is recorded in the drafter's CUDA graph. Every size is
the head network's, from the config of its checkpoint.
"""

from typing import Any

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noise

# Logits that one program of `_block_top_k_kernel` scans.
_BLOCK_SIZE = 2048
# Lowest score that the tree builder gives an offer (a candidate token proposed
# as a child of a node of the tree): a score that is NaN or not above it
# becomes it. Below every sum of log-probabilities.
_LOWEST_SCORE = -3.0e38
# (dtype, value of an empty entry) of the Markov tables: bigram ids, counts and
# last seen (the number of the token pair that last counted an entry), then
# transition ids and probabilities.
_MARKOV_TABLES = (
    (torch.int32, -1),
    (torch.int32, 0),
    (torch.int32, -1),
    (torch.int32, -1),
    (torch.float32, 0.0),
)


@triton.jit
def _block_top_k_kernel(
    logits_ptr,  # [rows, vocab] float, in: logits, `logits_stride` per row
    logits_stride,
    vocab_size,
    block_values_ptr,  # [rows, num_blocks, TOP_K] fp32, out: largest logits
    block_ids_ptr,  # [rows, num_blocks, TOP_K] int32, out: their token ids
    block_sums_ptr,  # [rows, num_blocks] fp64, out: sum of exp, see below
    num_blocks,
    TOP_K: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """First half of a top-k over the vocabulary, per block of token ids.

    A row of logits is cut into `num_blocks` blocks of `BLOCK_SIZE`
    consecutive token ids. For one block of one row the kernel writes the
    `TOP_K` largest logits in descending order with their token ids (the
    smaller token id first among equals, `-inf` padding) and
    `sum(exp(logit - block maximum))` over the block. Logits that are not
    finite are never selected and carry no mass. `_merge_block_top_k` merges
    the lists of a row's blocks into the row's top-k and its log-sum-exp.

    Grid `(rows, num_blocks)`: one program per row and block.

    Constexpr: `TOP_K`, the entries written per block; `BLOCK_SIZE`, the
    token ids of a block.
    """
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
    # The three outputs of `_block_top_k_kernel`, with `TOP_K` entries per
    # block; read.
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

    A helper that a program calls for one `row`. `lane` is the number of
    each element of the caller's vectors, `tl.arange` over a power of two
    from `TOP_K` up; `BLOCK_LANES` is the power of two from `num_blocks` up,
    the length of the vectors over the blocks.

    Returns the row's `TOP_K` largest logits and their token ids in the
    elements `0..TOP_K - 1` of vectors shaped like `lane` (the smaller token
    id first among equals, `-inf` behind the finite logits), and the row's
    log-sum-exp as an fp64 scalar.
    """
    block = tl.arange(0, BLOCK_LANES)
    is_block = block < num_blocks
    lists = row * num_blocks * TOP_K
    heads = tl.full([BLOCK_LANES], 0, tl.int32)
    # Position in the row's lists of the entry that each vector element takes.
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
def _candidates_kernel(
    # The three outputs of `_block_top_k_kernel` for the drafter's logits,
    # with `TOP_K` entries per block; read.
    block_values_ptr,
    block_ids_ptr,
    block_sums_ptr,
    num_blocks,
    ids_ptr,  # [num_drafts, TOP_K] int64, out: candidate tokens, best first
    lp_ptr,  # [num_drafts, TOP_K] fp32, out: their log-probabilities
    in_nucleus_ptr,  # [num_drafts, TOP_K] uint8, out: 1 inside the nucleus
    TOP_K: tl.constexpr,
    TOP_P: tl.constexpr,
    LANES: tl.constexpr,
    BLOCK_LANES: tl.constexpr,
):
    """Candidates of one drafter row: its `TOP_K` most probable tokens, best
    first, with their log-probabilities and a flag for those inside the
    top-p nucleus.

    A log-probability is over the whole vocabulary. A candidate is inside
    the nucleus (`in_nucleus`) while the mass before it, in the softmax over
    the row's candidates, is below `TOP_P`. An entry without a finite logit
    is token 0 at `-inf`, outside the nucleus.

    Grid `(num_drafts,)`: one program per drafter row.

    Constexpr: `TOP_K`, the candidates per row; `TOP_P`, the mass of the
    nucleus; `LANES` and `BLOCK_LANES`, the powers of two from `TOP_K` and
    from `num_blocks` up, the lengths of the program's vectors.
    """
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
    in_nucleus = valid & (tl.cumsum(probs) - probs < top_p)

    out = row * TOP_K + lane
    is_candidate = lane < TOP_K
    tl.store(ids_ptr + out, tl.where(valid, ids, 0), mask=is_candidate)
    tl.store(lp_ptr + out, tl.where(valid, lp, float("-inf")), mask=is_candidate)
    tl.store(in_nucleus_ptr + out, in_nucleus.to(tl.uint8), mask=is_candidate)


@triton.jit
def _candidate_noise_kernel(
    noise_ptr,  # [num_drafts, num_candidates] fp64, out: the noise
    noise_stride,
    ids_ptr,  # [num_drafts, num_candidates] int64, in: candidate tokens
    ids_stride,
    seeds_ptr,  # [max_num_reqs] int64, in: the seed of each request
    temperature_ptr,  # [max_num_reqs] fp32, in: its temperature
    sample_pos_ptr,  # [num_drafts] int64, in: position of each draft token
    req_state_ptr,  # [num_drafts] int64, in: request of each row, or -1
    num_candidates,
    BLOCK_K: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    """Noise of the target's sampler at each candidate: `noise[row, k]` is
    the Gumbel noise that the sampler adds at token `ids[row, k]` when it
    samples the token at the position of drafter row `row`.

    Zero for an unused row (`req_state` -1) and unless the request samples
    at temperature 1.0: the head does not model the scaled logits of another
    temperature. `noise_stride` and `ids_stride` are the row strides of
    `noise` and `ids`.

    Grid `(num_drafts,)`: one program per drafter row.

    Constexpr: `BLOCK_K`, the power of two from `num_candidates` up, the
    length of the program's vectors; `USE_FP64`, whether the sampler
    computes its noise in fp64.
    """
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < num_candidates
    # -1 marks an unused sampling row (graph capture, dummy batches).
    req_state = tl.load(req_state_ptr + row).to(tl.int64)
    live = req_state >= 0
    req_state = tl.maximum(req_state, 0)
    seed = tl.load(seeds_ptr + req_state)
    temperature = tl.load(temperature_ptr + req_state)
    # The sampler keys its noise by the position before the sampled token.
    pos = tl.load(sample_pos_ptr + row) - 1
    ids = tl.load(ids_ptr + row * ids_stride + offsets, mask=mask, other=0).to(tl.int32)
    noise = gumbel_noise(seed, pos, ids, USE_FP64=USE_FP64).to(tl.float64)
    noise = tl.where(live & (temperature == 1.0), noise, 0.0)
    tl.store(noise_ptr + row * noise_stride + offsets, noise, mask=mask)


@triton.jit
def _tree_builder_kernel(
    # [num_drafts, NUM_PARENT_SLOTS, NUM_CANDIDATES] fp64, in: the network's
    # score (a log-probability) of each candidate of a drafter row under each
    # parent slot.
    scores_ptr,
    ids_ptr,  # [num_drafts, NUM_CANDIDATES] int64, in: candidate tokens
    parent_ptr,  # [NUM_NODES] int32, out: parent of each node, root -1
    drafts_ptr,  # [NUM_NODES - 1] int64, out: tokens of the nodes 1..
    NUM_NODES: tl.constexpr,
    NUM_CANDIDATES: tl.constexpr,
    NUM_PARENT_SLOTS: tl.constexpr,
    LOWEST_SCORE: tl.constexpr,
    BLOCK_OFFERS: tl.constexpr,
):
    """Builds the draft tree: the root and, best first, the `NUM_NODES - 1`
    draft nodes with the highest scores.

    The score of a node is the sum of the network's scores along its root
    path. An offer is a candidate token proposed as a child of a node that
    is already in the tree, and the frontier is the set of open offers. A
    parent slot says which candidate the parent of a row's token is:
    candidate `c` of a drafter row is parent slot `c` of the next row, and
    the root is the last parent slot.

    Node 0 is the root, with score 0. A node at depth `d` offers the
    candidates of drafter row `d`, each at the node's score plus its score
    under the node's parent slot. Offer `NUM_CANDIDATES * n + c` is candidate
    `c` as a child of node `n`. `NUM_NODES - 1` times the best open offer,
    the earliest among equals, becomes the next node, so `parent[i] < i` and
    `drafts` holds the tokens of the nodes `1..` in node order.

    Grid `(1,)`: one program, for the one request. Its vectors have one
    element per offer.

    Constexpr: `NUM_NODES`, the nodes of the tree; `NUM_CANDIDATES`, the
    candidates of a drafter row; `NUM_PARENT_SLOTS`, `NUM_CANDIDATES + 1`;
    `LOWEST_SCORE`, the score that an offer gets when its own is NaN or not
    above it (`-inf` too); `BLOCK_OFFERS`, the power of two from the number
    of offers up, the length of the program's vectors.
    """
    offer = tl.arange(0, BLOCK_OFFERS)
    # -inf: closed, i.e. not offered yet or already a node.
    frontier = tl.full([BLOCK_OFFERS], float("-inf"), tl.float64)
    # Drafter row of each offered candidate.
    offer_row = tl.full([BLOCK_OFFERS], 0, tl.int32)
    tl.store(parent_ptr, -1)
    # The newest node: the row and the parent slot of its children, its score.
    row = 0
    slot = NUM_PARENT_SLOTS - 1
    score = 0.0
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

        # Among equal scores `tl.max` returns the leftmost, the earliest offer.
        score, best = tl.max(frontier, axis=0, return_indices=True)
        frontier = tl.where(offer == best, float("-inf"), frontier)
        best_row = tl.sum(tl.where(offer == best, offer_row, 0), axis=0)
        slot = best % NUM_CANDIDATES
        tl.store(parent_ptr + node, best // NUM_CANDIDATES)
        token = tl.load(ids_ptr + best_row * NUM_CANDIDATES + slot)
        tl.store(drafts_ptr + node - 1, token)
        row = best_row + 1


@triton.jit
def _count_successor(
    ids, counts, last_seen, lane, is_entry, successor, pair_number, apply
):
    """Counts one more occurrence of the token `successor` in a bigram row
    that the calling program holds in vectors, if `apply`.

    A helper of the two Markov kernels, with no pointer argument. `ids`,
    `counts` and `last_seen` are the entries of the row: a token that
    followed the row's token, how often it did, and the number of the token
    pair that last counted it (-1 for an empty entry). `pair_number` is the
    number of the pair that is counted now. A known successor gets its count
    raised; a new one replaces the least recently seen entry, the first
    among equals, with a count of 1. Either way `pair_number` becomes the
    entry's `last_seen`. `lane` is the number of each vector element and
    `is_entry` marks the elements that are entries of the row: an element
    outside it is padding, neither found nor replaced. Returns the three
    vectors.
    """
    known = is_entry & (ids == successor)
    is_known = tl.max(known.to(tl.int32), axis=0) > 0
    # Padding takes the largest int32, later than the `last_seen` of every
    # entry.
    _, oldest = tl.min(
        tl.where(is_entry, last_seen, 0x7FFFFFFF), axis=0, return_indices=True
    )
    entry = tl.where(is_known, known, lane == oldest) & apply
    counts = tl.where(entry, tl.where(is_known, counts, 0) + 1, counts)
    ids = tl.where(entry, successor.to(tl.int32), ids)
    last_seen = tl.where(entry, pair_number.to(tl.int32), last_seen)
    return ids, counts, last_seen


@triton.jit(do_not_specialize=["num_pairs"])
def _markov_prompt_kernel(
    tokens_ptr,  # [num_pairs + 1] int64, in: the text
    order_ptr,  # [num_pairs] int64, in: stable argsort of `tokens[:-1]`
    num_pairs,
    vocab_size,
    # [vocab, SLOTS] int32 each, in/out: the entries of every token's row. A
    # token that followed it (-1: empty entry), how often it did, and the
    # number of the pair that last counted it (-1: empty entry).
    bigram_ids_ptr,
    bigram_counts_ptr,
    bigram_last_seen_ptr,
    SLOTS: tl.constexpr,
):
    """Fills the bigram tables from the text of a request so far, on cleared
    tables: for every token, which tokens followed it, how often, and when
    last.

    Pair `i` is `(tokens[i], tokens[i + 1])` and has the number `i + 1`,
    which becomes the `last_seen` of the entry it counts. `order` is the
    stable argsort of the pairs' first tokens: the pairs of one token are
    consecutive in it, in text order. Tokens outside the vocabulary count
    nowhere.

    Grid `(num_pairs,)`: one program per pair, in sorted order. The program
    of a token's first sorted pair counts all pairs of that token into the
    token's row, in text order; the other programs do nothing.

    Constexpr: `SLOTS`, the entries per token.
    """
    # A Triton vector has a power-of-two length: the vector elements (lanes)
    # from SLOTS on are padding, which holds no entry of the row.
    ENTRY_LANES: tl.constexpr = triton.next_power_of_2(SLOTS)
    pair = tl.program_id(0).to(tl.int64)
    token = tl.load(tokens_ptr + tl.load(order_ptr + pair))
    previous = tl.load(tokens_ptr + tl.load(order_ptr + tl.maximum(pair - 1, 0)))
    is_repeat = (pair > 0) & (previous == token)
    if (token < 0) | (token >= vocab_size) | is_repeat:
        return

    lane = tl.arange(0, ENTRY_LANES)
    is_entry = lane < SLOTS
    row = token * SLOTS + lane
    ids = tl.load(bigram_ids_ptr + row, mask=is_entry, other=-1)
    counts = tl.load(bigram_counts_ptr + row, mask=is_entry, other=0)
    last_seen = tl.load(bigram_last_seen_ptr + row, mask=is_entry, other=-1)
    current = token
    while current == token:
        position = tl.load(order_ptr + pair)
        successor = tl.load(tokens_ptr + position + 1)
        in_vocabulary = (successor >= 0) & (successor < vocab_size)
        ids, counts, last_seen = _count_successor(
            ids,
            counts,
            last_seen,
            lane,
            is_entry,
            successor,
            position + 1,
            in_vocabulary,
        )
        pair += 1
        more = pair < num_pairs
        following = tl.load(order_ptr + pair, mask=more, other=0)
        current = tl.load(tokens_ptr + following, mask=more, other=-1)
    tl.store(bigram_ids_ptr + row, ids, mask=is_entry)
    tl.store(bigram_counts_ptr + row, counts, mask=is_entry)
    tl.store(bigram_last_seen_ptr + row, last_seen, mask=is_entry)


@triton.jit(do_not_specialize=["num_pairs_seen"])
def _markov_update_kernel(
    # The three outputs of `_block_top_k_kernel` for the target's logits of
    # the `NUM_NODES` rows, with `SLOTS` entries per block; read.
    block_values_ptr,
    block_ids_ptr,
    block_sums_ptr,
    num_blocks,
    tokens_ptr,  # [1, NUM_NODES] int64, in: the token of each node
    accepted_path_ptr,  # [NUM_NODES] int32, in: accepted node by depth
    num_accepted_drafts_ptr,  # [1] int32, in: accepted draft nodes
    sampled_ptr,  # [1, NUM_NODES] int64, in: the tokens the step emits
    num_pairs_seen,
    vocab_size,
    # [vocab, SLOTS] int32 each, in/out: the bigram tables, as in
    # `_markov_prompt_kernel`.
    bigram_ids_ptr,
    bigram_counts_ptr,
    bigram_last_seen_ptr,
    transition_ids_ptr,  # [vocab, SLOTS] int32, out: next tokens, -1: none
    transition_probs_ptr,  # [vocab, SLOTS] fp32, out: their probabilities
    NUM_NODES: tl.constexpr,
    SLOTS: tl.constexpr,
    TOP_P: tl.constexpr,
    BLOCK_LANES: tl.constexpr,
):
    """Updates the Markov tables of the request from a verified tree.

    Transition tables: the row of a node's token gets the target's `SLOTS`
    most probable next tokens after that node with their probabilities, a
    probability being zero once the mass before it reaches `TOP_P`; the
    latest node wins among nodes that hold the same token.
    Bigram tables: the token pairs of the text that the step commits (the
    tokens of the accepted path, then the bonus token, which the target
    sampled after the last accepted node) are counted as
    `_markov_prompt_kernel` counts those of the prompt, with the pair
    numbers `num_pairs_seen + 1..`. `num_pairs_seen` is at least the number
    of every pair counted before this step: `TreeHead.update` advances it by
    `NUM_NODES` per tree, the most pairs that a tree can commit.

    Grid `(NUM_NODES,)`. Program `i` writes the transition row of the token
    of node `i`. It also takes the token at depth `i` of the accepted path:
    if no earlier depth of the path holds that token, the program counts all
    pairs of the committed text that start with it, into the token's bigram
    row.

    Constexpr: `NUM_NODES`, the nodes of the tree; `SLOTS`, the entries per
    token; `TOP_P`, the mass of the nucleus of a transition row;
    `BLOCK_LANES`, the power of two from `num_blocks` up.
    """
    # A Triton vector has a power-of-two length: the vector elements (lanes)
    # of the node vectors from NUM_NODES on are padding, which holds no token,
    # and those of the entry vectors from SLOTS on are padding, which holds no
    # entry of a row.
    NODE_LANES: tl.constexpr = triton.next_power_of_2(NUM_NODES)
    ENTRY_LANES: tl.constexpr = triton.next_power_of_2(SLOTS)
    node = tl.program_id(0)
    lane = tl.arange(0, ENTRY_LANES)
    is_entry = lane < SLOTS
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
    held_later = tl.max(
        ((tokens == token) & (nodes > node) & is_node).to(tl.int32), axis=0
    )
    write = is_entry & (held_later == 0) & (token >= 0) & (token < vocab_size)
    row = token * SLOTS + lane
    tl.store(transition_ids_ptr + row, tl.where(valid, ids, -1), mask=write)
    tl.store(transition_probs_ptr + row, probs.to(tl.float32), mask=write)

    # The committed text: tokens[accepted_path[k]] for
    # k <= num_accepted_drafts, then the bonus token.
    num_accepted_drafts = tl.load(num_accepted_drafts_ptr)
    text = tl.load(
        tokens_ptr + tl.load(accepted_path_ptr + nodes, mask=is_node, other=0),
        mask=is_node & (nodes <= num_accepted_drafts),
        other=-1,
    )
    source = tl.load(
        tokens_ptr + tl.load(accepted_path_ptr + node),
        mask=node <= num_accepted_drafts,
        other=-1,
    )
    seen_before = tl.max(((text == source) & (nodes < node)).to(tl.int32), axis=0)
    if (source < 0) | (source >= vocab_size) | (seen_before != 0):
        return

    row = source * SLOTS + lane
    ids = tl.load(bigram_ids_ptr + row, mask=is_entry, other=-1)
    counts = tl.load(bigram_counts_ptr + row, mask=is_entry, other=0)
    last_seen = tl.load(bigram_last_seen_ptr + row, mask=is_entry, other=-1)
    bonus = tl.load(sampled_ptr + num_accepted_drafts)
    current = tl.load(tokens_ptr + tl.load(accepted_path_ptr))
    for depth in tl.static_range(NUM_NODES):
        following = bonus
        if depth + 1 < NUM_NODES:
            on_path = tl.load(
                tokens_ptr + tl.load(accepted_path_ptr + depth + 1),
                mask=depth < num_accepted_drafts,
                other=-1,
            )
            following = tl.where(depth == num_accepted_drafts, bonus, on_path)
        is_pair = (depth <= num_accepted_drafts) & (current == source)
        in_vocabulary = (following >= 0) & (following < vocab_size)
        ids, counts, last_seen = _count_successor(
            ids,
            counts,
            last_seen,
            lane,
            is_entry,
            following,
            num_pairs_seen + depth + 1,
            is_pair & in_vocabulary,
        )
        current = following
    tl.store(bigram_ids_ptr + row, ids, mask=is_entry)
    tl.store(bigram_counts_ptr + row, counts, mask=is_entry)
    tl.store(bigram_last_seen_ptr + row, last_seen, mask=is_entry)


def build_tree(
    scores: torch.Tensor,  # fp64 [d, num_candidates + 1, num_candidates]
    ids: torch.Tensor,  # int64 [d, num_candidates], the candidate tokens
    parent: torch.Tensor,  # out, int32 [d + 1]: parent of each node, root -1
    drafts: torch.Tensor,  # out, int64 [d]: tokens of the nodes 1..d
) -> None:
    """Build the tree of the root and `d` draft nodes from the log-probability
    of each candidate of a drafter row under each parent slot (see
    `_tree_builder_kernel`). Device work only, with no host sync."""
    num_drafts, num_candidates = ids.shape
    _tree_builder_kernel[(1,)](
        scores,
        ids,
        parent,
        drafts,
        NUM_NODES=num_drafts + 1,
        NUM_CANDIDATES=num_candidates,
        NUM_PARENT_SLOTS=num_candidates + 1,
        LOWEST_SCORE=_LOWEST_SCORE,
        # Every node but the last offers its candidates.
        BLOCK_OFFERS=triton.next_power_of_2(num_drafts * num_candidates),
        num_warps=1,
    )


def correlator_tree_scores(transitions: torch.Tensor) -> torch.Tensor:
    """Parent-slot scores of `build_tree` from the LiLiCorr correlator's
    transition logits `transitions[s, i, j]`, fp32 [d, k, k]: candidate `i`
    of slot `s - 1` (the anchor for `s = 0`, the same in every `i`) to
    candidate `j` of slot `s`. A score is the log-probability of the
    correlator's walk, a softmax over the `k` children; the root takes the
    anchor's row. Returns fp64 [d, k + 1, k]."""
    scores = torch.cat((transitions, transitions[:, :1]), dim=1)
    return scores.to(torch.float64).log_softmax(dim=-1)


class TreeHead:
    """Candidate table, sampler noise, tree builder and Markov tables of one
    request."""

    def __init__(self, network: Any, device: torch.device) -> None:
        """Allocate the buffers of one request for `network`, which is called
        as `network(ids, lp, root, hidden, in_nucleus, noise, markov, out)`.
        Its `num_drafts`, `num_candidates`, `num_parent_slots` and `vocab_size`
        size them, with the entries per token of the Markov tables and the
        nucleus top-p of its `config` (a `TreeHeadConfig`). The tree has
        `num_drafts + 1` nodes: the root and one node per draft row."""
        self.network = network
        self.vocab_size: int = network.vocab_size
        self.num_drafts: int = network.num_drafts
        self.num_nodes: int = network.num_drafts + 1
        self.num_candidates: int = network.num_candidates
        self.num_parent_slots: int = network.num_parent_slots
        self.bigram_entries_per_token: int = network.config.bigram_entries_per_token
        self.nucleus_top_p: float = network.config.nucleus_top_p
        self._num_blocks = triton.cdiv(self.vocab_size, _BLOCK_SIZE)

        def zeros(*shape: int, dtype: torch.dtype) -> torch.Tensor:
            """A zero tensor on the head's device."""
            return torch.zeros(*shape, dtype=dtype, device=device)

        def block_lists(rows: int, top_k: int) -> tuple[torch.Tensor, ...]:
            """The outputs of `_block_top_k_kernel` for `rows` rows: values,
            token ids and `sum(exp(logit - block maximum))` of every block of
            a row."""
            return (
                zeros(rows, self._num_blocks, top_k, dtype=torch.float32),
                zeros(rows, self._num_blocks, top_k, dtype=torch.int32),
                zeros(rows, self._num_blocks, dtype=torch.float64),
            )

        d, k = self.num_drafts, self.num_candidates
        self._root = zeros(1, dtype=torch.int64)
        self._candidates_blocks = block_lists(d, k)
        # Per drafter row [num_drafts, num_candidates]: the candidate tokens,
        # their log-probabilities, 1 for those in the nucleus of the row, the
        # sampler's noise at each.
        self.ids = zeros(d, k, dtype=torch.int64)
        self.lp = zeros(d, k, dtype=torch.float32)
        self.in_nucleus = zeros(d, k, dtype=torch.uint8)
        self.noise = zeros(d, k, dtype=torch.float64)
        # [num_drafts, num_parent_slots, num_candidates]: the network's
        # log-probability of each candidate under each parent slot.
        self.scores = zeros(d, self.num_parent_slots, k, dtype=torch.float64)
        # [vocab, bigram_entries_per_token] each: the successors seen after a
        # token in the request's text, and the target's top next tokens at the
        # latest verified node holding the token.
        self.markov = [
            torch.full(
                (self.vocab_size, self.bigram_entries_per_token),
                empty,
                dtype=dtype,
                device=device,
            )
            for dtype, empty in _MARKOV_TABLES
        ]
        # Upper bound of the numbers given to the token pairs of the request's
        # text so far; the next pair that is counted gets a larger number.
        self._num_pairs_seen = 0
        self._transition_blocks = block_lists(
            self.num_nodes, self.bigram_entries_per_token
        )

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
        hidden: torch.Tensor,  # [d, hidden_size], the drafter's mask-slot rows
        logits: torch.Tensor,  # [d, vocab], their LM-head logits
        root: torch.Tensor,  # [1], the pending token
        seeds: torch.Tensor,  # int64 [max_num_reqs]
        temperature: torch.Tensor,  # fp32 [max_num_reqs]
        sample_pos: torch.Tensor,  # int64 [d], position of each draft slot
        sample_idx_mapping: torch.Tensor,  # [d], request slot, -1 if unused
        use_fp64_gumbel: bool,
        parent: torch.Tensor,  # out, int32 [d + 1]: parent of each node, root -1
        drafts: torch.Tensor,  # out, int64 [d]: tokens of the nodes 1..d
    ) -> None:
        """Build the next tree for the `d = num_drafts` drafter rows. Device
        work only, with no host sync."""
        # Graph capture and dummy batches feed arbitrary ids.
        self._root.copy_(root).clamp_(0, self.vocab_size - 1)
        self._block_top_k(logits, self._candidates_blocks)
        num_candidates = self.num_candidates
        _candidates_kernel[(self.num_drafts,)](
            *self._candidates_blocks,
            self._num_blocks,
            self.ids,
            self.lp,
            self.in_nucleus,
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
        self.network(
            self.ids,
            self.lp,
            self._root,
            hidden,
            self.in_nucleus,
            self.noise,
            self.markov,
            self.scores,
        )
        build_tree(self.scores, self.ids, parent, drafts)

    def start_request(self, tokens: torch.Tensor) -> None:
        """Rebuild the Markov tables from `tokens`, int64 [L + 1]: the prompt,
        then the first sampled token."""
        for table, (_, empty) in zip(self.markov, _MARKOV_TABLES):
            table.fill_(empty)
        num_pairs = tokens.numel() - 1
        self._num_pairs_seen = num_pairs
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
            SLOTS=self.bigram_entries_per_token,
            num_warps=1,
        )

    def update(
        self,
        logits: torch.Tensor,  # [N, vocab], the target's rows in node order
        tokens: torch.Tensor,  # int64 [1, N], the token of each node
        accepted_path: torch.Tensor,  # int32 [N], the accepted node at each depth
        num_accepted_drafts: torch.Tensor,  # int32 [1], the accepted draft nodes
        sampled: torch.Tensor,  # int64 [1, N], accepted tokens, then the bonus
    ) -> None:
        """Fold a verified tree of `N = num_nodes` nodes into the Markov
        tables."""
        self._block_top_k(logits, self._transition_blocks)
        _markov_update_kernel[(self.num_nodes,)](
            *self._transition_blocks,
            self._num_blocks,
            tokens,
            accepted_path,
            num_accepted_drafts,
            sampled,
            self._num_pairs_seen,
            self.vocab_size,
            *self.markov,
            NUM_NODES=self.num_nodes,
            SLOTS=self.bigram_entries_per_token,
            TOP_P=self.nucleus_top_p,
            BLOCK_LANES=triton.next_power_of_2(self._num_blocks),
            num_warps=1,
        )
        # The number of accepted drafts is on the device: every tree advances
        # the pair numbers by one per node, the most pairs it can commit.
        self._num_pairs_seen += self.num_nodes
