# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime of the TreeFlash tree head: the lattice, the sampler noise, the
best-first builder and the Markov tables against readable definitions, through
`TreeHead.draft`, `start_request` and `update` only. All tests but the last
replace the network by a stand-in with its sizes and its call signature."""

import heapq
import itertools
import math

import pytest
import torch

from tests.models.nemotron_h.utils import (
    HEAD_EMBED_DIM,
    HEAD_HIDDEN_SIZE,
    HEAD_SCORE_ATOL,
    HEAD_SERVED_SIZES,
    HEDGE_WEIGHT,
    NUM_DRAFTS,
    HeadStep,
    head_reference,
    head_state,
    requires_cuda,
    requires_tree_kernels,
    root_path,
)
from vllm.models.nemotron_h.nvidia.tree_head import (
    MARKOV_SLOTS,
    NUCLEUS_TOP_P,
    NUM_CANDIDATES,
    NUM_PARENT_SLOTS,
    TreeHeadNetwork,
)
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.spec_decode.treeflash.head import TreeHead

pytestmark = requires_cuda

# The served vocabulary less a few tokens: the last block that the lattice
# kernel scans is partial.
VOCAB = 131072 - 5
HIDDEN_SIZE = 16
# Tokens that the random logits favour, so that the lattice, the tree and the
# Markov tables keep meeting the same tokens.
COMMON = 64


def _reference_lattice(logits: torch.Tensor):
    """Top candidates of every row, logit descending then token id ascending,
    their log-probabilities and the nucleus of the softmax over them, in
    fp64. Logits that are not finite are no candidates and carry no mass; an
    entry without a candidate is token 0 at log-probability -inf."""
    logits = logits.double()
    logits = torch.where(logits.isfinite(), logits, -math.inf)
    ids = logits.sort(dim=-1, descending=True, stable=True).indices
    ids = ids[:, :NUM_CANDIDATES]
    values = logits.gather(1, ids)
    valid = values > -math.inf
    lp = values - logits.logsumexp(dim=-1, keepdim=True)
    p = values.softmax(dim=-1)
    kept = valid & ((p.cumsum(-1) - p) < NUCLEUS_TOP_P)
    return ids * valid, torch.where(valid, lp, -math.inf), kept


def _reference_tree(ids, scores):
    """Best-first tree over nested lists `ids[row][c]`, `scores[row][slot][c]`.

    The root (slot 20, score 0) offers its 20 children; K (the rows) times the
    best offer, the earliest among equals, becomes the next node and offers
    its own children. An offer whose score is NaN ranks last. Returns the
    tokens of nodes 1..K and the parents.
    """
    num_nodes = len(ids) + 1
    tokens, parent, depth, score = [], [-1], [0], [0.0]
    slot = [NUM_PARENT_SLOTS - 1]
    heap: list = []
    offers = itertools.count()

    def offer(node):
        row = scores[depth[node]][slot[node]]
        for c in range(NUM_CANDIDATES):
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
    """The Markov tables, one pair at a time."""

    def __init__(self):
        self.bigram: dict = {}
        self.transition: dict = {}
        self.clock = 0

    def _put(self, source, successor, stamp):
        empty = ([-1] * MARKOV_SLOTS, [0] * MARKOV_SLOTS, [-1] * MARKOV_SLOTS)
        ids, counts, stamps = self.bigram.setdefault(source, empty)
        if successor in ids:
            k = ids.index(successor)
        else:
            # Replace the least recently seen entry.
            k = stamps.index(min(stamps))
            ids[k], counts[k] = successor, 0
        counts[k] += 1
        stamps[k] = stamp

    def _count(self, text):
        for i in range(len(text) - 1):
            self._put(text[i], text[i + 1], self.clock + i + 1)

    def prompt(self, tokens):
        self.bigram, self.transition, self.clock = {}, {}, 0
        self._count(tokens)
        self.clock = len(tokens) - 1

    def update(self, node_tokens, top_ids, top_probs, path_tokens, bonus):
        for node, token in enumerate(node_tokens):
            # A token held by several nodes keeps the row of the latest one.
            if token not in node_tokens[node + 1 :]:
                self.transition[token] = (top_ids[node], top_probs[node])
        self._count([*path_tokens, bonus])
        # Stamps only order the entries of a row: a tree takes the stamps of
        # all its depths, however many of them it commits.
        self.clock += len(node_tokens)


def _reference_top_rows(logits: torch.Tensor):
    """Top next tokens of every row with their probabilities, zeroed once the
    mass before an entry reaches the nucleus."""
    logits = logits.float()
    ids = logits.sort(dim=-1, descending=True, stable=True).indices
    ids = ids[:, :MARKOV_SLOTS]
    p = logits.double().softmax(-1).gather(1, ids).float()
    return ids, torch.where(p.cumsum(-1) - p < NUCLEUS_TOP_P, p, 0.0)


class _FixedScores(torch.nn.Module):
    """Has the sizes and the call signature of `TreeHeadNetwork`, writes the
    scores it is given and keeps the root and the drafter rows of its call."""

    vocab_size = VOCAB
    num_candidates = NUM_CANDIDATES
    num_parent_slots = NUM_PARENT_SLOTS
    markov_slots = MARKOV_SLOTS
    nucleus_top_p = NUCLEUS_TOP_P

    def __init__(self, num_drafts: int = NUM_DRAFTS):
        super().__init__()
        self.num_drafts = num_drafts
        shape = (num_drafts, NUM_PARENT_SLOTS, NUM_CANDIDATES)
        self.register_buffer("scores", torch.zeros(shape, dtype=torch.float64))
        self.register_buffer("root", torch.zeros(1, dtype=torch.int64))
        self.register_buffer("hidden", torch.zeros(num_drafts, HIDDEN_SIZE))

    def forward(self, ids, lp, root, hidden, kept, noise, markov, out):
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
        temperature: float = 1.0,
        use_fp64: bool = False,
        num_drafts: int = NUM_DRAFTS,
    ):
        dev = "cuda"
        self.seeds = torch.tensor([1234], device=dev)
        self.temperature = torch.tensor([temperature], device=dev)
        self.sample_pos = 100 + torch.arange(1, num_drafts + 1, device=dev)
        self.mapping = torch.zeros(num_drafts, dtype=torch.int32, device=dev)
        self.use_fp64 = use_fp64
        self.parent = torch.zeros(num_drafts + 1, dtype=torch.int32, device=dev)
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
    count, num_nodes = len(path) - 1, len(node_tokens)
    top_ids, top_probs = _reference_top_rows(logits)
    accepted = [node_tokens[node] for node in path]
    bonus = int(top_ids[path[-1], 0])
    sampled = accepted[1:] + [bonus] + [-1] * (num_nodes - count - 1)
    path = path + list(range(count + 1, num_nodes))
    head.update(
        logits,
        torch.tensor([node_tokens], device="cuda"),
        torch.tensor(path, dtype=torch.int32, device="cuda"),
        torch.tensor([count], dtype=torch.int32, device="cuda"),
        torch.tensor([sampled], device="cuda"),
    )
    if reference is not None:
        reference.update(node_tokens, top_ids.tolist(), top_probs, accepted, bonus)


def _assert_noise_is_the_target_samplers(head, request):
    """`gumbel_sample`, restricted to the candidates of each row, draws the
    candidate with the largest noise. A draw is keyed by the position before
    the sampled token: for the candidates, the position of their parent row."""
    winners = head.ids.gather(1, head.noise.argmax(-1, keepdim=True))[:, 0]
    flat = torch.full((head.num_drafts, head.vocab_size), -math.inf, device="cuda")
    flat.scatter_(1, head.ids, 0.0)
    draws = gumbel_sample(
        flat,
        request.mapping,
        request.temperature,
        request.seeds,
        request.sample_pos - 1,
        apply_temperature=False,
        is_drafting=False,
        use_fp64=request.use_fp64,
    )
    assert torch.equal(draws, winners)


def _assert_markov_tables(head, reference):
    """The head holds the rows of the reference, and no other row."""
    tables = (table.cpu() for table in head.markov)
    bigram_ids, bigram_counts, bigram_stamps, transition_ids, transition_probs = tables
    assert int((bigram_ids != -1).any(-1).sum()) == len(reference.bigram)
    for token, (ids, counts, stamps) in reference.bigram.items():
        assert bigram_ids[token].tolist() == ids
        assert bigram_counts[token].tolist() == counts
        assert bigram_stamps[token].tolist() == stamps
    assert int((transition_ids != -1).any(-1).sum()) == len(reference.transition)
    for token, (ids, probs) in reference.transition.items():
        assert transition_ids[token].tolist() == ids
        # One rounding of a probability to fp32, 2e-7 at most; a row of
        # another node or a wrong partition is off by 1e-3 or more.
        torch.testing.assert_close(
            transition_probs[token], probs.cpu(), atol=1e-6, rtol=0
        )


def _assert_lattice(head, logits):
    """Exact but for the log-probabilities: the candidates are an order of
    bf16 values, and only a mass within fp64 rounding of the nucleus bound
    could flip the keep set."""
    ids, lp, kept = _reference_lattice(logits)
    assert torch.equal(head.ids, ids)
    assert torch.equal(head.kept.bool(), kept)
    # Values below 32 in magnitude, rounded to fp32 by the kernel: 2.1e-6 in
    # all. A block missing from the partition moves a row by 1e-2 or more.
    torch.testing.assert_close(head.lp.double(), lp, atol=1e-5, rtol=0)


def test_lattice_matches_reference():
    head = TreeHead(_FixedScores().cuda(), torch.device("cuda"))
    generator = torch.Generator().manual_seed(1)
    request = _Request()
    # Several steps: the lattice reuses its scratch.
    for step in range(4):
        logits = _random_logits(NUM_DRAFTS, generator)
        if step == 0:
            # The best token of a row in the partial last block; rows with 13
            # finite logits and with none; logits that are no candidates.
            logits[0, VOCAB - 1] = 30.0
            logits[1, 13:] = -math.inf
            logits[2] = math.nan
            logits[3, 5] = math.inf
            logits[3, 6] = math.nan
        request.draft(head, _random_hidden(generator), logits, _root(0))
        _assert_lattice(head, logits)


@pytest.mark.parametrize("num_drafts", [NUM_DRAFTS, 11])
def test_builder_matches_reference(num_drafts: int):
    """Exact: the builder only adds and compares the fp64 scores it is given."""
    network = _FixedScores(num_drafts).cuda()
    head = TreeHead(network, torch.device("cuda"))
    generator = torch.Generator().manual_seed(2)
    request = _Request(num_drafts=num_drafts)
    hidden = _random_hidden(generator, num_drafts=num_drafts)
    logits = _random_logits(num_drafts, generator)
    request.draft(head, hidden, logits, _root(0))
    # The lattice does not depend on the scores.
    ids = head.ids.tolist()

    def build(scores):
        network.scores.copy_(scores)
        request.draft(head, hidden, logits, _root(0))
        tokens, parent = _reference_tree(ids, scores.tolist())
        assert request.parent.tolist() == parent
        assert request.drafts.tolist() == tokens

    shape = (num_drafts, NUM_PARENT_SLOTS, NUM_CANDIDATES)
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
    # extreme, the root's first K children in candidate order.
    build(torch.full(shape, math.nan, dtype=torch.float64))
    assert request.parent.tolist() == [-1] + [0] * num_drafts
    assert request.drafts.tolist() == ids[0][:num_drafts]


def test_noise_is_the_target_samplers():
    """With fp64 noise; the fp32 noise is checked on every replay of
    `test_draft_in_a_cuda_graph_follows_its_inputs`."""
    head = TreeHead(_FixedScores().cuda(), torch.device("cuda"))
    generator = torch.Generator().manual_seed(3)
    hidden = _random_hidden(generator)
    logits = _random_logits(NUM_DRAFTS, generator)
    request = _Request(use_fp64=True)
    request.draft(head, hidden, logits, _root(0))
    _assert_noise_is_the_target_samplers(head, request)

    # No noise unless the request samples at temperature 1.0.
    _Request(temperature=0.7, use_fp64=True).draft(head, hidden, logits, _root(0))
    assert not head.noise.any()


@pytest.mark.parametrize("num_drafts", [NUM_DRAFTS, 11])
def test_markov_tables_match_reference(num_drafts: int):
    """A request update by update, then the start of the next one. The tables
    are updated in place: a recorded draft reads them at their addresses."""
    num_nodes = num_drafts + 1
    head = TreeHead(_FixedScores(num_drafts).cuda(), torch.device("cuda"))
    addresses = [table.data_ptr() for table in head.markov]
    generator = torch.Generator().manual_seed(4)
    reference = _MarkovReference()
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
    node_tokens = ([full, full, full, empty, used, full, empty, used] * 2)[:num_nodes]
    for path in ([0, 3, 4], list(range(num_nodes))):
        _update_tables(head, reference, node_tokens, path, logits)
    _assert_markov_tables(head, reference)
    assert [table.data_ptr() for table in head.markov] == addresses


def test_draft_in_a_cuda_graph_follows_its_inputs():
    """The draft, recorded once and replayed on a new root, new drafter rows,
    new logits, new sampling state and new scores: the network is handed the
    root and the rows of each replay, and the lattice, the noise and the tree
    are those of each replay. That the network reads its own inputs on a
    replay is tested with the network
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
        request.sample_pos.add_(NUM_DRAFTS + 1)
        scores = -torch.rand(shape, generator=generator, dtype=torch.float64)
        network.scores.copy_(scores)
        graph.replay()

        assert network.root.item() == step + 1
        assert torch.equal(network.hidden, hidden.float())
        _assert_lattice(head, logits)
        _assert_noise_is_the_target_samplers(head, request)
        tokens, parent = _reference_tree(head.ids.tolist(), scores.tolist())
        assert request.parent.tolist() == parent
        assert request.drafts.tolist() == tokens


@requires_tree_kernels
@pytest.mark.parametrize(
    ("num_drafts", "hedge_weight"), [(NUM_DRAFTS, HEDGE_WEIGHT), (11, 0.7)]
)
def test_draft_with_the_head_network(num_drafts: int, hedge_weight: float):
    """The runtime with the real `TreeHeadNetwork`, whose launch checks the
    dtype, shape and contiguity of the runtime's buffers: the scores are the
    network's reference on the runtime's own lattice, noise and Markov
    tables, and the tree is the builder's on those scores. The LiLiCorr
    heads' depth and hedge, then 11 drafts with hedge weight 0.7."""
    # A vocabulary of three lattice blocks, the last one partial.
    vocab = 5000
    generator = torch.Generator().manual_seed(6)
    state = head_state(generator, *HEAD_SERVED_SIZES, num_drafts=num_drafts)
    embedding = torch.randn(vocab, HEAD_EMBED_DIM, generator=generator)
    embedding = embedding.cuda().bfloat16()
    network = TreeHeadNetwork(state, embedding, torch.device("cuda"), hedge_weight)
    head = TreeHead(network, torch.device("cuda"))
    request = _Request(num_drafts=num_drafts)
    head.start_request(torch.randint(COMMON, (2000,), generator=generator).cuda())

    # The last root is not a token: dummy batches feed arbitrary ids.
    for token in (3, 7, vocab + 7):
        hidden = _random_hidden(generator, HEAD_HIDDEN_SIZE, num_drafts)
        logits = _random_logits(num_drafts, generator, vocab)
        request.draft(head, hidden, logits, _root(token))

        root = torch.tensor([min(token, vocab - 1)], device="cuda")
        step = HeadStep(
            head.ids, head.lp, root, hidden, head.kept, head.noise, head.markov, None
        )
        expected = head_reference(state, embedding, step, hedge_weight)
        torch.testing.assert_close(head.scores, expected, atol=HEAD_SCORE_ATOL, rtol=0)
        tokens, parent = _reference_tree(head.ids.tolist(), head.scores.tolist())
        assert request.parent.tolist() == parent
        assert request.drafts.tolist() == tokens

        # The next draft reads the tables as this verified tree leaves them.
        node_tokens = [int(root), *tokens]
        path = _random_path(parent, generator)
        logits = _random_logits(num_drafts + 1, generator, vocab)
        _update_tables(head, None, node_tokens, path, logits)
