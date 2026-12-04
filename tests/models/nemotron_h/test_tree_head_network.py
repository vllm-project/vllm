# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LiteTree tree head network against `head_reference` of `utils.py`, the
readable definition of what it computes, on random heads; and the build of its
token tables."""

import pytest
import torch
from safetensors.torch import save_file

from tests.models.nemotron_h.utils import (
    HEAD_EMBED_DIM,
    HEAD_HIDDEN_SIZE,
    HEAD_SCORE_ATOL,
    HEAD_SERVED_CONFIG,
    HEAD_SERVED_SIZES,
    HeadStep,
    assert_within_bf16_rounding,
    head_reference,
    head_state,
    requires_tree_kernels,
)
from vllm.models.nemotron_h.nvidia import tree_head
from vllm.models.nemotron_h.nvidia.tree_head import (
    TREE_HEAD_WEIGHTS,
    TreeHeadConfig,
    TreeHeadNetwork,
)

VOCAB = 2048
# (projection rank, MLP hidden width, hidden-feature width) that are no
# multiples of a warp (32 lanes), with more hidden units than a kernel block
# has threads (1024).
UNEVEN_SIZES = (80, 1100, 5)
# A head trained with other values than the served head's, every one of them:
# the kernel is built for the config of its head. Its 9 candidates make 10
# parent slots, two kernel blocks of 5 per draft row where the served head has
# three of 7.
OTHER_CONFIG = TreeHeadConfig(
    num_drafts=4,
    num_candidates=9,
    bigram_entries_per_token=5,
    nucleus_top_p=0.8,
    sampled_token_weight=0.25,
)
# The heads of the scores test, as (config, sizes): the served head, the
# served config with the uneven sizes, and the other config with the served
# sizes. Each is one build of the kernel.
HEADS = [
    pytest.param((HEAD_SERVED_CONFIG, HEAD_SERVED_SIZES), id=str(HEAD_SERVED_SIZES)),
    pytest.param((HEAD_SERVED_CONFIG, UNEVEN_SIZES), id=str(UNEVEN_SIZES)),
    pytest.param((OTHER_CONFIG, HEAD_SERVED_SIZES), id="4_drafts-9_candidates"),
]
# Tokens that the candidate rows, the root and the Markov tables draw from, so
# that rows share tokens with their neighbours, their parents and the tables.
COMMON = 48


def _random_step(generator: torch.Generator, config: TreeHeadConfig) -> HeadStep:
    """Random inputs of one forward of a head trained with `config`."""
    d, k = config.num_drafts, config.num_candidates
    entries = config.bigram_entries_per_token
    ids = torch.stack(
        [torch.randperm(COMMON, generator=generator)[:k] for _ in range(d)]
    )
    # The best K of a 64-token distribution: they hold most of the mass, not
    # all of it.
    logits = 2 * torch.randn(d, 64, generator=generator)
    lp = logits.log_softmax(-1).sort(-1, descending=True).values[:, :k]
    p = lp.double().softmax(-1)
    in_nucleus = (p.cumsum(-1) - p) < config.nucleus_top_p
    uniform = torch.rand(d, k, generator=generator, dtype=torch.float64)
    # Markov rows of the common tokens: some hold counts and probabilities,
    # some one of the two, some neither, and every row has empty entries.
    shape = (COMMON, entries)
    tables = []
    for part in range(2):
        successors = torch.randint(COMMON, shape, generator=generator)
        used = torch.rand(shape, generator=generator) < 0.7
        used &= torch.randint(4, (COMMON, 1), generator=generator) != part
        tables.append(torch.where(used, successors, -1))
    bigram_ids, transition_ids = tables
    bigram_counts = torch.randint(1, 6, shape, generator=generator) * (bigram_ids >= 0)
    transition_probs = torch.rand(shape, generator=generator) * (transition_ids >= 0)
    markov = []
    for values, dtype, fill in (
        (bigram_ids, torch.int32, -1),
        (bigram_counts, torch.int32, 0),
        # Last seen: not read by the network.
        (bigram_ids, torch.int32, -1),
        (transition_ids, torch.int32, -1),
        (transition_probs, torch.float32, 0),
    ):
        table = torch.full((VOCAB, entries), fill, dtype=dtype)
        table[:COMMON] = values
        markov.append(table.cuda())
    return HeadStep(
        ids=ids.cuda(),
        lp=lp.cuda(),
        root=torch.randint(COMMON, (1,), generator=generator).cuda(),
        hidden=torch.randn(d, HEAD_HIDDEN_SIZE, generator=generator).cuda().bfloat16(),
        in_nucleus=in_nucleus.to(torch.uint8).cuda(),
        noise=(-torch.log(-torch.log(uniform))).cuda(),
        markov=markov,
        out=torch.zeros(d, k + 1, k, dtype=torch.float64, device="cuda"),
    )


@requires_tree_kernels
def test_token_tables_do_not_depend_on_the_chunking(monkeypatch):
    """The table build takes the embedding in chunks of rows. With chunks
    smaller than the vocabulary, the last one partial, every table stays
    within bf16 rounding, with at most 2e-3 of its elements in other bits
    (on GB300 the `Wv` and `Wu` tables keep their bits)."""
    generator = torch.Generator().manual_seed(3)
    state = head_state(generator, HEAD_SERVED_CONFIG, *HEAD_SERVED_SIZES)
    embedding = torch.randn(VOCAB, HEAD_EMBED_DIM, generator=generator)
    names = ("Wv.weight", "Wu.weight", "w.weight")
    args = [x.cuda().bfloat16() for x in (embedding, *(state[n] for n in names))]
    whole = tree_head._build_token_tables(*args)
    monkeypatch.setattr(tree_head, "_TABLE_CHUNK_ROWS", 600)
    chunked = tree_head._build_token_tables(*args)
    assert_within_bf16_rounding(chunked.cand_v, whole.cand_v, max_differing=2e-3)
    assert_within_bf16_rounding(chunked.cand_u, whole.cand_u, max_differing=2e-3)
    assert_within_bf16_rounding(chunked.cand_w, whole.cand_w, max_differing=2e-3)


@pytest.fixture(scope="module")
def head(request, tmp_path_factory):
    """A random head of the requested config and sizes on a small vocabulary,
    loaded from a draft checkpoint that ships it, with its config, its state
    dict and the token embedding."""
    config, sizes = request.param
    generator = torch.Generator().manual_seed(0)
    state = head_state(generator, config, *sizes)
    # The draft checkpoint, as far as the head reads it: the file of its
    # weights.
    checkpoint = tmp_path_factory.mktemp("litetree")
    weights = checkpoint / TREE_HEAD_WEIGHTS
    weights.parent.mkdir()
    save_file(state, str(weights))
    embedding = (
        torch.randn(VOCAB, HEAD_EMBED_DIM, generator=generator).cuda().bfloat16()
    )
    network = TreeHeadNetwork.from_checkpoint(
        str(checkpoint), None, config, embedding, HEAD_HIDDEN_SIZE, torch.device("cuda")
    )
    return network, config, state, embedding


@requires_tree_kernels
@pytest.mark.parametrize("head", HEADS, indirect=True)
def test_scores_match_reference(head):
    """The forward against the reference, eagerly and replayed from a CUDA
    graph with the inputs of later steps. The rows of a step share tokens with
    their neighbours, their parents and the Markov tables."""
    network, config, state, embedding = head
    generator = torch.Generator().manual_seed(1)
    step = _random_step(generator, config)
    network(*step)
    expected = head_reference(state, config, embedding, step)
    torch.testing.assert_close(step.out, expected, atol=HEAD_SCORE_ATOL, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        network(*step)
    for _ in range(2):
        other = _random_step(generator, config)
        for buffer, value in zip(step[:6], other[:6]):
            buffer.copy_(value)
        for buffer, value in zip(step.markov, other.markov):
            buffer.copy_(value)
        graph.replay()
        expected = head_reference(state, config, embedding, other)
        torch.testing.assert_close(step.out, expected, atol=HEAD_SCORE_ATOL, rtol=0)
