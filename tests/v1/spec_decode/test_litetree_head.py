# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime of the LiteTree tree head: the candidate table, the sampler noise,
the best-first builder and the Markov tables against readable definitions,
through `TreeHead.draft`, `start_request` and `update` only. All tests but the
last replace the network by a stand-in with its sizes and its call signature."""

import heapq
import itertools
import math
from dataclasses import replace

import pytest
import torch

from tests.models.nemotron_h.utils import (
    HEAD_EMBED_DIM,
    HEAD_HIDDEN_SIZE,
    HEAD_SCORE_ATOL,
    HEAD_SERVED_CONFIG,
    HEAD_SERVED_SIZES,
    HF_CONFIG,
    HeadStep,
    head_reference,
    head_state,
    requires_cuda,
    requires_tree_kernels,
    root_path,
)
from vllm.models.nemotron_h.nvidia.tree_head import TreeHeadNetwork
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.spec_decode.litetree.head import (
    TreeHead,
    build_tree,
    correlator_tree_scores,
)

pytestmark = requires_cuda

# Unless a test gives other sizes, its head is trained with the config of the
# served head: its draft rows, its candidates per row, the entries per token
# of its Markov tables and its nucleus top-p.
NUM_DRAFTS = HEAD_SERVED_CONFIG.num_drafts
NUM_CANDIDATES = HEAD_SERVED_CONFIG.num_candidates
BIGRAM_ENTRIES_PER_TOKEN = HEAD_SERVED_CONFIG.bigram_entries_per_token
NUCLEUS_TOP_P = HEAD_SERVED_CONFIG.nucleus_top_p
# The tree of the head: the root and a node per draft row.
NUM_NODES = NUM_DRAFTS + 1
# The vocabulary of Nemotron-H, from the defaults of its config, less a few
# tokens: the last block that the top-k kernel scans is partial.
VOCAB = HF_CONFIG.vocab_size - 5
HIDDEN_SIZE = 16
# Tokens that the random logits favour, so that the candidate table, the tree
# and the Markov tables keep meeting the same tokens.
COMMON = 64


def _reference_candidates(logits: torch.Tensor, num_candidates: int):
    """The `num_candidates` top candidates of every row, logit descending
    then token id ascending, their log-probabilities and the nucleus of the
    softmax over them, in fp64. Logits that are not finite are no candidates
    and carry no mass; an entry without a candidate is token 0 at
    log-probability -inf."""
    logits = logits.double()
    logits = torch.where(logits.isfinite(), logits, -math.inf)
    ids = logits.sort(dim=-1, descending=True, stable=True).indices
    ids = ids[:, :num_candidates]
    values = logits.gather(1, ids)
    valid = values > -math.inf
    lp = values - logits.logsumexp(dim=-1, keepdim=True)
    p = values.softmax(dim=-1)
    in_nucleus = valid & ((p.cumsum(-1) - p) < NUCLEUS_TOP_P)
    return ids * valid, torch.where(valid, lp, -math.inf), in_nucleus


def _reference_tree(ids, scores):
    """Best-first tree over nested lists `ids[row][c]`, `scores[row][slot][c]`.

    The root (the last parent slot, score 0) offers its children, one per
    candidate; once per draft row the best offer, the earliest among equals,
    becomes the next node and offers its own children. An offer whose score
    is NaN ranks last. Returns the tokens of the nodes after the root and the
    parents.
    """
    num_candidates, num_nodes = len(ids[0]), len(ids) + 1
    tokens, parent, depth, score = [], [-1], [0], [0.0]
    slot = [len(scores[0]) - 1]
    heap: list = []
    offers = itertools.count()

    def offer(node):
        row = scores[depth[node]][slot[node]]
        for c in range(num_candidates):
            value = score[node] + row[c]
            value = -math.inf if math.isnan(value) else value
            heapq.heappush(heap, (-value, next(offers), node, c))

    offer(0)
    while len(parent) < num_nodes:
        neg_score, _, node, c = heapq.heappop(heap)
        tokens.append(ids[depth[node]][c])
        parent.append(node)
        depth.append(depth[node] + 1)
        score.append(-neg_score)
        slot.append(c)
        if len(parent) < num_nodes:
            offer(len(parent) - 1)
    return tokens, parent


class _MarkovReference:
    """The Markov tables of a head with trees of `num_nodes` nodes and
    `entries` entries per token, one pair at a time."""

    def __init__(self, num_nodes: int, entries: int):
        self.num_nodes = num_nodes
        self.entries = entries
        self.bigram: dict = {}
        self.transition: dict = {}
        self.num_pairs_seen = 0

    def _put(self, source, successor, pair_number):
        empty = ([-1] * self.entries, [0] * self.entries, [-1] * self.entries)
        ids, counts, last_seen = self.bigram.setdefault(source, empty)
        if successor in ids:
            k = ids.index(successor)
        else:
            # Replace the least recently seen entry.
            k = last_seen.index(min(last_seen))
            ids[k], counts[k] = successor, 0
        counts[k] += 1
        last_seen[k] = pair_number

    def _count(self, text):
        for i in range(len(text) - 1):
            self._put(text[i], text[i + 1], self.num_pairs_seen + i + 1)

    def prompt(self, tokens):
        self.bigram, self.transition, self.num_pairs_seen = {}, {}, 0
        self._count(tokens)
        self.num_pairs_seen = len(tokens) - 1

    def update(self, node_tokens, top_ids, top_probs, path_tokens, bonus):
        for node, token in enumerate(node_tokens):
            # A token held by several nodes keeps the row of the latest one.
            if token not in node_tokens[node + 1 :]:
                self.transition[token] = (top_ids[node], top_probs[node])
        self._count([*path_tokens, bonus])
        # Pair numbers only order the entries of a row: a tree takes the
        # numbers of all its depths, however many of them it commits.
        self.num_pairs_seen += self.num_nodes


def _reference_top_rows(logits: torch.Tensor, entries: int):
    """The `entries` top next tokens of every row with their probabilities,
    zeroed once the mass before an entry reaches the nucleus."""
    logits = logits.float()
    ids = logits.sort(dim=-1, descending=True, stable=True).indices
    ids = ids[:, :entries]
    p = logits.double().softmax(-1).gather(1, ids).float()
    return ids, torch.where(p.cumsum(-1) - p < NUCLEUS_TOP_P, p, 0.0)


class _FixedScores(torch.nn.Module):
    """Has the sizes, the config and the call signature of `TreeHeadNetwork`,
    writes the scores it is given and keeps the root and the drafter rows of
    its call. The draft rows, the entries per token of the Markov tables and
    the candidates per row are those of the trained head unless given."""

    vocab_size = VOCAB

    def __init__(
        self,
        num_drafts: int = NUM_DRAFTS,
        entries: int = BIGRAM_ENTRIES_PER_TOKEN,
        num_candidates: int = NUM_CANDIDATES,
    ):
        super().__init__()
        self.num_drafts = num_drafts
        self.num_candidates = num_candidates
        # A row's parent is one of the previous row's candidates or the root.
        self.num_parent_slots = num_candidates + 1
        # The runtime takes the entries per token of its Markov tables and
        # its nucleus top-p from the config.
        self.config = replace(
            HEAD_SERVED_CONFIG,
            num_drafts=num_drafts,
            num_candidates=num_candidates,
            bigram_entries_per_token=entries,
        )
        shape = (num_drafts, self.num_parent_slots, num_candidates)
        self.register_buffer("scores", torch.zeros(shape, dtype=torch.float64))
        self.register_buffer("root", torch.zeros(1, dtype=torch.int64))
        self.register_buffer("hidden", torch.zeros(num_drafts, HIDDEN_SIZE))

    def forward(self, ids, lp, root, hidden, in_nucleus, noise, markov, out):
        out.copy_(self.scores)
        self.root.copy_(root)
        self.hidden.copy_(hidden)


def _random_logits(
    num_rows: int, generator: torch.Generator, vocab: int = VOCAB
) -> torch.Tensor:
    logits = 2 * torch.randn(num_rows, vocab, generator=generator)
    logits[:, :COMMON] += 6
    # bf16 logits tie often, also across the candidate boundary.
    return logits.to("cuda", torch.bfloat16)


def _random_hidden(
    generator: torch.Generator,
    hidden_size: int = HIDDEN_SIZE,
    num_drafts: int = NUM_DRAFTS,
) -> torch.Tensor:
    hidden = torch.randn(num_drafts, hidden_size, generator=generator)
    return hidden.to("cuda", torch.bfloat16)


class _Request:
    """Sampling buffers of one request, as the drafter keeps them."""

    def __init__(
        self,
        num_drafts: int = NUM_DRAFTS,
        temperature: float = 1.0,
        use_fp64: bool = False,
    ):
        dev = "cuda"
        # The tree: the root and a node per draft row.
        num_nodes = num_drafts + 1
        self.seeds = torch.tensor([1234], device=dev)
        self.temperature = torch.tensor([temperature], device=dev)
        self.sample_pos = 100 + torch.arange(1, num_nodes, device=dev)
        self.mapping = torch.zeros(num_drafts, dtype=torch.int32, device=dev)
        self.use_fp64 = use_fp64
        self.parent = torch.zeros(num_nodes, dtype=torch.int32, device=dev)
        self.drafts = torch.zeros(num_drafts, dtype=torch.int64, device=dev)

    def draft(self, head, hidden, logits, root):
        head.draft(
            hidden,
            logits,
            root,
            self.seeds,
            self.temperature,
            self.sample_pos,
            self.mapping,
            self.use_fp64,
            self.parent,
            self.drafts,
        )


def _root(token: int) -> torch.Tensor:
    return torch.tensor([token], dtype=torch.int32, device="cuda")


def _random_path(parent, generator: torch.Generator) -> list[int]:
    """The root path of a random node of the tree `parent`."""
    node = int(torch.randint(len(parent), (1,), generator=generator))
    return root_path(parent, node)


def _update_tables(head, reference, node_tokens, path, logits):
    """Fold a verified tree into the head's Markov tables and, if given, the
    reference's: `path` is the accepted node at each depth, `logits` the
    target's rows."""
    num_nodes = head.num_nodes
    num_accepted_drafts = len(path) - 1
    top_ids, top_probs = _reference_top_rows(logits, head.bigram_entries_per_token)
    accepted = [node_tokens[node] for node in path]
    bonus = int(top_ids[path[-1], 0])
    sampled = accepted[1:] + [bonus] + [-1] * (num_nodes - num_accepted_drafts - 1)
    path = path + list(range(num_accepted_drafts + 1, num_nodes))
    head.update(
        logits,
        torch.tensor([node_tokens], device="cuda"),
        torch.tensor(path, dtype=torch.int32, device="cuda"),
        torch.tensor([num_accepted_drafts], dtype=torch.int32, device="cuda"),
        torch.tensor([sampled], device="cuda"),
    )
    if reference is not None:
        reference.update(node_tokens, top_ids.tolist(), top_probs, accepted, bonus)


def _assert_noise_is_the_target_samplers(head, request):
    """`gumbel_sample`, restricted to the candidates of each row, picks the
    candidate with the largest noise. The sampler keys its noise by the
    position before the sampled token: for the candidates, the position of
    their parent row."""
    winners = head.ids.gather(1, head.noise.argmax(-1, keepdim=True))[:, 0]
    flat = torch.full((head.num_drafts, head.vocab_size), -math.inf, device="cuda")
    flat.scatter_(1, head.ids, 0.0)
    sampled_tokens = gumbel_sample(
        flat,
        request.mapping,
        request.temperature,
        request.seeds,
        request.sample_pos - 1,
        apply_temperature=False,
        is_drafting=False,
        use_fp64=request.use_fp64,
    )
    assert torch.equal(sampled_tokens, winners)


def _assert_markov_tables(head, reference):
    """The head holds the rows of the reference, and no other row."""
    tables = (table.cpu() for table in head.markov)
    bigram_ids, bigram_counts, bigram_last_seen, transition_ids, transition_probs = (
        tables
    )
    assert int((bigram_ids != -1).any(-1).sum()) == len(reference.bigram)
    for token, (ids, counts, last_seen) in reference.bigram.items():
        assert bigram_ids[token].tolist() == ids
        assert bigram_counts[token].tolist() == counts
        assert bigram_last_seen[token].tolist() == last_seen
    assert int((transition_ids != -1).any(-1).sum()) == len(reference.transition)
    for token, (ids, probs) in reference.transition.items():
        assert transition_ids[token].tolist() == ids
        # One rounding of a probability to fp32, 2e-7 at most; a row of
        # another node or a wrong partition is off by 1e-3 or more.
        torch.testing.assert_close(
            transition_probs[token], probs.cpu(), atol=1e-6, rtol=0
        )


def _assert_candidates(head, logits):
    """Exact but for the log-probabilities: the candidates are an order of
    bf16 values, and only a mass within fp64 rounding of the nucleus bound
    could flip a nucleus flag."""
    ids, lp, in_nucleus = _reference_candidates(logits, head.num_candidates)
    assert torch.equal(head.ids, ids)
    assert torch.equal(head.in_nucleus.bool(), in_nucleus)
    # Values below 32 in magnitude, rounded to fp32 by the kernel: 2.1e-6 in
    # all. A block missing from the partition moves a row by 1e-2 or more.
    torch.testing.assert_close(head.lp.double(), lp, atol=1e-5, rtol=0)


# The heads of the tests of the candidate table, the tree builder and the
# noise, as (draft rows, candidates per row): the trained head, and one of 4
# draft rows and 9 candidates. Its tree has 5 nodes, and its candidates fill 9
# of the 16 lanes of a vector.
DRAFT_HEADS = [
    pytest.param(NUM_DRAFTS, NUM_CANDIDATES, id=f"{NUM_DRAFTS}_drafts"),
    pytest.param(4, 9, id="4_drafts-9_candidates"),
]


@pytest.mark.parametrize(("num_drafts", "num_candidates"), DRAFT_HEADS)
def test_candidates_match_reference(num_drafts, num_candidates):
    network = _FixedScores(num_drafts, num_candidates=num_candidates)
    head = TreeHead(network.cuda(), torch.device("cuda"))
    generator = torch.Generator().manual_seed(1)
    request = _Request(num_drafts)
    # Several steps: the candidate table reuses its scratch.
    for step in range(4):
        logits = _random_logits(num_drafts, generator)
        if step == 0:
            # The best token of a row in the partial last block; a row with
            # fewer finite logits than candidates (two thirds, rounded down)
            # and a row with none; logits that are no candidates.
            logits[0, VOCAB - 1] = 30.0
            logits[1, 2 * num_candidates // 3 :] = -math.inf
            logits[2] = math.nan
            logits[3, 5] = math.inf
            logits[3, 6] = math.nan
        hidden = _random_hidden(generator, num_drafts=num_drafts)
        request.draft(head, hidden, logits, _root(0))
        _assert_candidates(head, logits)


@pytest.mark.parametrize(("num_drafts", "num_candidates"), DRAFT_HEADS)
def test_builder_matches_reference(num_drafts, num_candidates):
    """Exact: the builder only adds and compares the fp64 scores it is given."""
    network = _FixedScores(num_drafts, num_candidates=num_candidates).cuda()
    head = TreeHead(network, torch.device("cuda"))
    generator = torch.Generator().manual_seed(2)
    request = _Request(num_drafts)
    hidden = _random_hidden(generator, num_drafts=num_drafts)
    logits = _random_logits(num_drafts, generator)
    request.draft(head, hidden, logits, _root(0))
    # The candidate table does not depend on the scores.
    ids = head.ids.tolist()

    def build(scores):
        network.scores.copy_(scores)
        request.draft(head, hidden, logits, _root(0))
        tokens, parent = _reference_tree(ids, scores.tolist())
        assert request.parent.tolist() == parent
        assert request.drafts.tolist() == tokens

    shape = (num_drafts, network.num_parent_slots, num_candidates)
    # Random scores: mixed trees, a few levels deep.
    for _ in range(8):
        build(-torch.rand(shape, generator=generator, dtype=torch.float64))
    # One candidate ahead of the others under every parent: the chain, one of
    # the two extreme trees, which reads every draft row.
    scores = -torch.ones(shape, dtype=torch.float64)
    scores[..., 3] = 0.0
    build(scores)
    assert request.parent.tolist() == list(range(-1, num_drafts))
    assert request.drafts.tolist() == [row[3] for row in ids]
    # Scores on a coarse grid: offers of different nodes tie.
    for _ in range(8):
        scores = torch.rand(shape, generator=generator, dtype=torch.float64)
        build(-torch.round(4 * scores) / 4)
    # Whatever the network writes, the result is a tree: offers at -inf and
    # NaN rank last, in the order they were made.
    scores = -torch.rand(shape, generator=generator, dtype=torch.float64)
    scores[torch.rand(shape, generator=generator) < 0.4] = -math.inf
    scores[torch.rand(shape, generator=generator) < 0.4] = math.nan
    build(scores)
    # All NaN: equal offers go to the earliest, so the tree is the other
    # extreme, the root's first children in candidate order, one per draft
    # row.
    build(torch.full(shape, math.nan, dtype=torch.float64))
    assert request.parent.tolist() == [-1] + [0] * num_drafts
    assert request.drafts.tolist() == ids[0][:num_drafts]


def test_correlator_tree_is_scored_by_its_walk():
    """The correlator scorer: a node's children get the log-softmax of the
    transition row of its candidate, the root's children that of the anchor
    (row 0). With one sure transition per row the tree is the greedy walk."""
    num_drafts, k = NUM_DRAFTS, 8
    generator = torch.Generator().manual_seed(3)
    ids = torch.randint(VOCAB, (num_drafts, k), generator=generator)
    transitions = 4 * torch.randn(num_drafts, k, k, generator=generator)
    # The correlator writes the anchor's scores under every parent of row 0.
    transitions[0] = transitions[0, :1]
    parent = torch.zeros(num_drafts + 1, dtype=torch.int32, device="cuda")
    drafts = torch.zeros(num_drafts, dtype=torch.int64, device="cuda")

    def build(transitions):
        scores = correlator_tree_scores(transitions.cuda())
        build_tree(scores, ids.cuda(), parent, drafts)
        return parent.tolist(), drafts.tolist()

    def log_softmax(row):
        top = max(row)
        log_partition = top + math.log(sum(math.exp(x - top) for x in row))
        return [x - log_partition for x in row]

    # Parent slot k is the root, which takes the anchor's row.
    rows = transitions.double().tolist()
    scores = [
        [log_softmax(row[0 if slot == k else slot]) for slot in range(k + 1)]
        for row in rows
    ]
    tokens, expected_parent = _reference_tree(ids.tolist(), scores)
    assert build(transitions) == (expected_parent, tokens)

    walk = torch.randint(k, (num_drafts,), generator=generator)
    sure = transitions.clone()
    sure[torch.arange(num_drafts), :, walk] += 100
    assert build(sure) == (
        list(range(-1, num_drafts)),
        ids.gather(1, walk[:, None])[:, 0].tolist(),
    )


@pytest.mark.parametrize(("num_drafts", "num_candidates"), DRAFT_HEADS)
def test_noise_is_the_target_samplers(num_drafts, num_candidates):
    """With fp64 noise; the fp32 noise is checked on every replay of
    `test_draft_in_a_cuda_graph_follows_its_inputs`."""
    network = _FixedScores(num_drafts, num_candidates=num_candidates)
    head = TreeHead(network.cuda(), torch.device("cuda"))
    generator = torch.Generator().manual_seed(3)
    hidden = _random_hidden(generator, num_drafts=num_drafts)
    logits = _random_logits(num_drafts, generator)
    request = _Request(num_drafts, use_fp64=True)
    request.draft(head, hidden, logits, _root(0))
    _assert_noise_is_the_target_samplers(head, request)

    # No noise unless the request samples at temperature 1.0.
    _Request(num_drafts, temperature=0.7, use_fp64=True).draft(
        head, hidden, logits, _root(0)
    )
    assert not head.noise.any()


# The draft rows of the trained head, and 4: with their tree of 5 nodes the
# update kernel has vector lanes that are no nodes. And 5 entries per token:
# both Markov kernels then have vector lanes that are no entries of a row.
@pytest.mark.parametrize(
    ("num_drafts", "entries"),
    [
        pytest.param(NUM_DRAFTS, BIGRAM_ENTRIES_PER_TOKEN, id=f"{NUM_DRAFTS}_drafts"),
        pytest.param(4, BIGRAM_ENTRIES_PER_TOKEN, id="4_drafts"),
        pytest.param(NUM_DRAFTS, 5, id="5_entries"),
    ],
)
def test_markov_tables_match_reference(num_drafts, entries):
    """A request update by update, then the start of the next one. The tables
    are updated in place: a recorded draft reads them at their addresses."""
    head = TreeHead(_FixedScores(num_drafts, entries).cuda(), torch.device("cuda"))
    num_nodes = num_drafts + 1
    addresses = [table.data_ptr() for table in head.markov]
    generator = torch.Generator().manual_seed(4)
    reference = _MarkovReference(num_nodes, entries)
    # Long enough that every bigram row of the common tokens overflows.
    prompt = torch.randint(COMMON, (2000,), generator=generator)
    head.start_request(prompt.cuda())
    reference.prompt(prompt.tolist())
    _assert_markov_tables(head, reference)
    for step in range(8):
        parent = [-1] + [
            int(torch.randint(node, (1,), generator=generator))
            for node in range(1, num_nodes)
        ]
        node_tokens = torch.randint(COMMON, (num_nodes,), generator=generator).tolist()
        logits = _random_logits(num_nodes, generator)
        # The target's logits come in the model dtype or in fp32.
        logits = logits if step % 2 else logits.float()
        path = _random_path(parent, generator)
        _update_tables(head, reference, node_tokens, path, logits)
    _assert_markov_tables(head, reference)

    # The next request keeps nothing of this one. Its two trees hold what
    # random steps may miss: accepted pairs with one source token (hits, and
    # an eviction in a full row), a first pair in an empty row and in a row
    # the previous request used, tokens held by several nodes, and a target
    # row whose nucleus is a single token. The first is accepted along a path
    # that is not a row prefix, the second whole.
    next_prompt = COMMON + torch.randint(COMMON, (2000,), generator=generator)
    head.start_request(next_prompt.cuda())
    reference.prompt(next_prompt.tolist())
    full, empty, used = int(next_prompt[0]), VOCAB - 1, int(prompt[0])
    logits = _random_logits(num_nodes, generator)
    logits[-1, 0] = 30.0
    node_tokens = [full, full, full, empty, used, full, empty, used][:num_nodes]
    for path in ([0, 3, 4], list(range(num_nodes))):
        _update_tables(head, reference, node_tokens, path, logits)
    _assert_markov_tables(head, reference)
    assert [table.data_ptr() for table in head.markov] == addresses


def test_draft_in_a_cuda_graph_follows_its_inputs():
    """The draft, recorded once and replayed on a new root, new drafter rows,
    new logits, new sampling state and new scores: the network is handed the
    root and the rows of each replay, and the candidate table, the noise and
    the tree are those of each replay. That the network reads its own inputs
    on a replay is tested with the network
    (`tests/models/nemotron_h/test_tree_head_network.py`)."""
    network = _FixedScores().cuda()
    head = TreeHead(network, torch.device("cuda"))
    generator = torch.Generator().manual_seed(5)
    request = _Request()
    hidden = _random_hidden(generator)
    logits = _random_logits(NUM_DRAFTS, generator)
    root = _root(0)
    # The first call compiles the kernels.
    request.draft(head, hidden, logits, root)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        request.draft(head, hidden, logits, root)

    shape = network.scores.shape
    for step in range(5):
        logits.copy_(_random_logits(NUM_DRAFTS, generator))
        hidden.copy_(_random_hidden(generator))
        root.fill_(step + 1)
        request.seeds.fill_(step)
        request.sample_pos.add_(NUM_NODES)
        scores = -torch.rand(shape, generator=generator, dtype=torch.float64)
        network.scores.copy_(scores)
        graph.replay()

        assert network.root.item() == step + 1
        assert torch.equal(network.hidden, hidden.float())
        _assert_candidates(head, logits)
        _assert_noise_is_the_target_samplers(head, request)
        tokens, parent = _reference_tree(head.ids.tolist(), scores.tolist())
        assert request.parent.tolist() == parent
        assert request.drafts.tolist() == tokens


@requires_tree_kernels
def test_draft_with_the_head_network():
    """The runtime with the real `TreeHeadNetwork`, whose launch checks the
    dtype, shape and contiguity of the runtime's buffers: the scores are the
    network's reference on the runtime's own candidate table, noise and
    Markov tables, and the tree is the builder's on those scores."""
    # A vocabulary of three top-k blocks, the last one partial.
    vocab = 5000
    generator = torch.Generator().manual_seed(6)
    state = head_state(generator, HEAD_SERVED_CONFIG, *HEAD_SERVED_SIZES)
    embedding = torch.randn(vocab, HEAD_EMBED_DIM, generator=generator)
    embedding = embedding.cuda().bfloat16()
    network = TreeHeadNetwork(
        state, HEAD_SERVED_CONFIG, embedding, torch.device("cuda")
    )
    head = TreeHead(network, torch.device("cuda"))
    request = _Request()
    head.start_request(torch.randint(COMMON, (2000,), generator=generator).cuda())

    # The last root is not a token: dummy batches feed arbitrary ids.
    for token in (3, 7, vocab + 7):
        hidden = _random_hidden(generator, HEAD_HIDDEN_SIZE)
        logits = _random_logits(NUM_DRAFTS, generator, vocab)
        request.draft(head, hidden, logits, _root(token))

        root = torch.tensor([min(token, vocab - 1)], device="cuda")
        step = HeadStep(
            head.ids,
            head.lp,
            root,
            hidden,
            head.in_nucleus,
            head.noise,
            head.markov,
            None,
        )
        expected = head_reference(state, HEAD_SERVED_CONFIG, embedding, step)
        torch.testing.assert_close(head.scores, expected, atol=HEAD_SCORE_ATOL, rtol=0)
        tokens, parent = _reference_tree(head.ids.tolist(), head.scores.tolist())
        assert request.parent.tolist() == parent
        assert request.drafts.tolist() == tokens

        # The next draft reads the tables as this verified tree leaves them.
        node_tokens = [int(root), *tokens]
        path = _random_path(parent, generator)
        _update_tables(
            head, None, node_tokens, path, _random_logits(NUM_NODES, generator, vocab)
        )
