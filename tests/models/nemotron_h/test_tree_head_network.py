# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TreeFlash tree head network against `head_reference` of `utils.py`, the
readable definition of what it computes, on random heads; the build of its
token tables; and what it refuses at load."""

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
    assert_within_bf16_rounding,
    head_reference,
    head_state,
    requires_tree_kernels,
)
from vllm.models.nemotron_h.nvidia import tree_head
from vllm.models.nemotron_h.nvidia.tree_head import (
    MARKOV_SLOTS,
    NUCLEUS_TOP_P,
    NUM_CANDIDATES,
    NUM_PARENT_SLOTS,
    TreeHeadNetwork,
    load_head_checkpoint,
)

VOCAB = 2048
# ((projection rank, MLP hidden width, hidden-feature width), draft rows,
# hedge weight): the sizes of the served head, then sizes that are no
# multiples of a warp (32 lanes), with more hidden units than a kernel block
# has threads (1024), then the served sizes at 11 drafts and hedge weight 0.7.
HEADS = [
    (HEAD_SERVED_SIZES, NUM_DRAFTS, HEDGE_WEIGHT),
    ((80, 1100, 5), NUM_DRAFTS, HEDGE_WEIGHT),
    (HEAD_SERVED_SIZES, 11, 0.7),
]
# Tokens that the lattice rows, the root and the Markov tables draw from, so
# that rows share tokens with their neighbours, their parents and the tables.
COMMON = 48


def _random_step(generator: torch.Generator, num_drafts: int) -> HeadStep:
    d, k = num_drafts, NUM_CANDIDATES
    ids = torch.stack(
        [torch.randperm(COMMON, generator=generator)[:k] for _ in range(d)]
    )
    # The best 20 of a 64-token distribution: they hold most of the mass, not
    # all of it.
    logits = 2 * torch.randn(d, 64, generator=generator)
    lp = logits.log_softmax(-1).sort(-1, descending=True).values[:, :k]
    p = lp.double().softmax(-1)
    kept = (p.cumsum(-1) - p) < NUCLEUS_TOP_P
    uniform = torch.rand(d, k, generator=generator, dtype=torch.float64)
    # Markov rows of the common tokens: some hold counts and probabilities,
    # some one of the two, some neither, and every row has empty entries.
    shape = (COMMON, MARKOV_SLOTS)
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
        # The stamps: not read by the network.
        (bigram_ids, torch.int32, -1),
        (transition_ids, torch.int32, -1),
        (transition_probs, torch.float32, 0),
    ):
        table = torch.full((VOCAB, MARKOV_SLOTS), fill, dtype=dtype)
        table[:COMMON] = values
        markov.append(table.cuda())
    return HeadStep(
        ids=ids.cuda(),
        lp=lp.cuda(),
        root=torch.randint(COMMON, (1,), generator=generator).cuda(),
        hidden=torch.randn(d, HEAD_HIDDEN_SIZE, generator=generator).cuda().bfloat16(),
        kept=kept.to(torch.uint8).cuda(),
        noise=(-torch.log(-torch.log(uniform))).cuda(),
        markov=markov,
        out=torch.zeros(d, NUM_PARENT_SLOTS, k, dtype=torch.float64, device="cuda"),
    )


def test_checkpoint_validation(tmp_path):
    """Each refusal of a head checkpoint and of the target's embedding, once."""
    state = head_state(torch.Generator().manual_seed(0), *HEAD_SERVED_SIZES)
    path = str(tmp_path / "head.pt")

    def load(state=state, embed_dim=HEAD_EMBED_DIM, num_drafts=NUM_DRAFTS):
        torch.save({"state": state}, path)
        return load_head_checkpoint(path, embed_dim, HEAD_HIDDEN_SIZE, num_drafts)

    assert load().keys() == state.keys()
    with pytest.raises(ValueError, match="7 draft rows, num_speculative_tokens is 11"):
        load(num_drafts=11)
    # A head with other parts has other tensors.
    other = {k: v for k, v in state.items() if k != "alpha"} | {"beta": state["bn"]}
    with pytest.raises(ValueError, match=r"missing \['alpha'\], unexpected \['beta'\]"):
        load(state=other)
    with pytest.raises(ValueError, match="'w.weight'"):
        load(embed_dim=HEAD_EMBED_DIM + 1)
    torch.save(state, path)
    with pytest.raises(ValueError, match="requires a tree-head checkpoint"):
        load_head_checkpoint(path, HEAD_EMBED_DIM, HEAD_HIDDEN_SIZE, NUM_DRAFTS)
    # Raised before the checkpoint is read (the path does not exist): nothing
    # later checks the dtype of the embedding the token tables are built from.
    embedding = torch.zeros(VOCAB, HEAD_EMBED_DIM)
    with pytest.raises(ValueError, match="requires a bfloat16 target"):
        TreeHeadNetwork.from_checkpoint(
            "unread.pt",
            embedding,
            HEAD_HIDDEN_SIZE,
            torch.device("cpu"),
            NUM_DRAFTS,
            HEDGE_WEIGHT,
        )


@requires_tree_kernels
def test_head_beyond_shared_memory_is_refused():
    """The kernel bounds a head's sizes by the shared memory of a block only."""
    from vllm.models.nemotron_h.nvidia.ops.cute_dsl.tree_head_network import (
        TreeHeadNetworkKernel,
    )

    with pytest.raises(ValueError, match="bytes of shared memory per block"):
        TreeHeadNetworkKernel().warmup(
            rank=16384,
            hidden_width=512,
            feature_width=32,
            num_drafts=NUM_DRAFTS,
            hedge_weight=HEDGE_WEIGHT,
        )


@requires_tree_kernels
def test_token_tables_do_not_depend_on_the_chunking(monkeypatch):
    """The table build takes the embedding in chunks of rows. With chunks
    smaller than the vocabulary, the last one partial, every table stays
    within bf16 rounding, with at most 2e-3 of its elements in other bits
    (on GB300 the `Wv` and `Wu` tables keep their bits)."""
    generator = torch.Generator().manual_seed(3)
    state = head_state(generator, *HEAD_SERVED_SIZES)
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
    """A random head of the requested sizes, depth and hedge on a small
    vocabulary, with its state dict and the token embedding."""
    (rank, hidden, feat), num_drafts, hedge_weight = request.param
    generator = torch.Generator().manual_seed(0)
    state = head_state(generator, rank, hidden, feat, num_drafts)
    path = tmp_path_factory.mktemp("treeflash") / "head.pt"
    torch.save({"state": state}, path)
    embedding = (
        torch.randn(VOCAB, HEAD_EMBED_DIM, generator=generator).cuda().bfloat16()
    )
    network = TreeHeadNetwork.from_checkpoint(
        str(path),
        embedding,
        HEAD_HIDDEN_SIZE,
        torch.device("cuda"),
        num_drafts,
        hedge_weight,
    )
    return network, state, embedding


@requires_tree_kernels
@pytest.mark.parametrize("head", HEADS, indirect=True, ids=str)
def test_scores_match_reference(head):
    """The forward against the reference, eagerly and replayed from a CUDA
    graph with the inputs of later steps. The rows of a step share tokens with
    their neighbours, their parents and the Markov tables."""
    network, state, embedding = head
    generator = torch.Generator().manual_seed(1)
    step = _random_step(generator, network.num_drafts)
    network(*step)
    expected = head_reference(state, embedding, step, network.hedge_weight)
    torch.testing.assert_close(step.out, expected, atol=HEAD_SCORE_ATOL, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        network(*step)
    for _ in range(2):
        other = _random_step(generator, network.num_drafts)
        for buffer, value in zip(step[:6], other[:6]):
            buffer.copy_(value)
        for buffer, value in zip(step.markov, other.markov):
            buffer.copy_(value)
        graph.replay()
        expected = head_reference(state, embedding, other, network.hedge_weight)
        torch.testing.assert_close(step.out, expected, atol=HEAD_SCORE_ATOL, rtol=0)
