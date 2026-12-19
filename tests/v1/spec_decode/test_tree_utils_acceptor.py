# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sample-and-match acceptance of a draft tree: `accept_path`, the acceptor and
the steps that `TreeVerifyMixin` makes tree steps. Results are node indices,
token ids and recorded calls, so they are compared exactly. The tree kernels
of the target are tested with the model (`tests/models/nemotron_h`)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from tests.models.nemotron_h.utils import (
    CHAIN,
    CONV_HISTORY,
    ENUMERATED_NUM_NODES,
    SAMPLED_NUM_NODES,
    chain,
    prepare_step,
    prepared_tree,
    random_tree,
    requires_cuda,
    root_path,
    trees_of,
)
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.attention import Attention
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.tree_utils.acceptor import TreeAcceptor, accept_path
from vllm.v1.worker.gpu.spec_decode.tree_utils.commit import KeyValueCommit, MambaCommit
from vllm.v1.worker.gpu.spec_decode.tree_utils.tree import (
    TreeState,
    chain_structure,
)
from vllm.v1.worker.gpu.spec_decode.tree_utils.verify_state import TreeVerifyMixin
from vllm.v1.worker.gpu.states import RequestState

VOCAB = 64
# Its deepest root path, 0-2-3-5-7, is not a prefix of the node order.
TREE = (-1, 0, 0, 2, 2, 3, 3, 5)
# The acceptor and the model state are tested on trees of this size: the
# server of their tests drafts 7 tokens.
NUM_NODES = len(TREE)


def accept_path_reference(parent, tokens, target_tokens):
    """Accepted root path and emitted tokens of the rows `tokens`."""
    accepted = [0]
    for node in range(1, len(tokens)):
        if parent[node] in accepted and tokens[node] == target_tokens[parent[node]]:
            accepted.append(node)
    # The deepest accepted node, the lowest index among equals.
    path = max((root_path(parent, node) for node in accepted), key=len)
    return path, [tokens[node] for node in path[1:]] + [target_tokens[path[-1]]]


def make_acceptor(sampling_params=None, use_fp64_gumbel=False):
    """A `TreeAcceptor` over the stock `Sampler` of one request."""
    device = torch.device("cuda")
    req_states = RequestState(
        max_num_reqs=1,
        max_model_len=1024,
        max_num_batched_tokens=NUM_NODES,
        num_speculative_steps=NUM_NODES - 1,
        vocab_size=VOCAB,
        device=device,
    )
    sampler = Sampler(
        vllm_config=SimpleNamespace(reasoning_config=None, speculative_config=None),
        max_num_reqs=1,
        vocab_size=VOCAB,
        device=device,
        req_states=req_states,
        num_speculative_tokens=NUM_NODES - 1,
        use_fp64_gumbel=use_fp64_gumbel,
    )
    sampler.add_request(0, sampling_params or SamplingParams())
    sampler.apply_staged_writes()
    # A tree state as `prepared_tree` makes it; the acceptor reads no
    # `conv_src`.
    tree = TreeState(1, device, NUM_NODES, CONV_HISTORY)
    return TreeAcceptor(sampler, make_speculative_config(), device, tree), tree


def make_speculative_config():
    return SimpleNamespace(
        num_speculative_tokens=NUM_NODES - 1,
        enable_adaptive_verification=False,
        rejection_sample_method="standard",
        fly_entropy_threshold=0.3,
        fly_entropy_top_k=3,
    )


def make_input_batch(
    tokens,
    context_len,
    device,
    has_prefill=False,
    decode_graph_eligible=True,
    num_draft_tokens=None,
):
    """InputBatch fields of one request whose rows are `tokens`."""
    num_rows = len(tokens)
    seq_lens = torch.full((1,), context_len + num_rows, dtype=torch.int32)
    if num_draft_tokens is None:
        num_draft_tokens = num_rows - 1
    return SimpleNamespace(
        num_reqs=1,
        num_tokens=num_rows,
        num_scheduled_tokens=np.full(1, num_rows, dtype=np.int32),
        num_draft_tokens=num_draft_tokens,
        has_prefill=has_prefill,
        decode_graph_eligible=decode_graph_eligible,
        input_ids=torch.tensor(tokens, dtype=torch.int32, device=device),
        positions=context_len + torch.arange(num_rows, device=device),
        logits_indices=torch.arange(num_rows, device=device),
        idx_mapping=torch.zeros(1, dtype=torch.int64, device=device),
        idx_mapping_np=np.zeros(1, dtype=np.intp),
        expanded_idx_mapping=torch.zeros(num_rows, dtype=torch.int64, device=device),
        expanded_local_pos=torch.arange(num_rows, dtype=torch.int32, device=device),
        cu_num_logits=torch.tensor([0, num_rows], dtype=torch.int32, device=device),
        seq_lens=seq_lens.to(device),
        seq_lens_cpu_upper_bound=seq_lens,
    )


class StandInMixer(nn.Module):
    """A Mamba2 mixer as `TreeVerifyMixin` sees it: a tree layer with a
    conv-state and an SSM-state cache."""

    def __init__(self):
        super().__init__()
        self.kv_cache = (torch.zeros(1), torch.zeros(1))

    def bind_tree(self, tree):
        pass


class StandInAttention(Attention):
    """An attention layer whose backend implementation is a tree layer."""

    def __init__(self):
        nn.Module.__init__(self)
        self.kv_cache = torch.zeros(1)
        self.impl = SimpleNamespace(bind_tree=lambda tree: None)


LAYERS = ("mixer", "attn")


def make_server():
    """Server configuration and target model of one Mamba2 and one attention
    layer, named `LAYERS`, as the fields that the tree verification of the
    model state reads."""
    model = nn.Module()
    model.mixer = StandInMixer()
    model.attn = StandInAttention()
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        speculative_config=make_speculative_config(),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            static_forward_context={"mixer": model.mixer, "attn": model.attn},
        ),
    )
    return vllm_config, model


def make_model_state(model_state_cls=TreeVerifyMixin):
    """A model state of the server of `make_server`, without its constructor:
    the fields that its tree verification reads."""
    model_state = object.__new__(model_state_cls)
    model_state.vllm_config, model_state.model = make_server()
    model_state.device = torch.device("cpu")
    model_state.bind_tree_layers()
    return model_state


@requires_cuda
@pytest.mark.parametrize(
    ("num_nodes", "num_rows"),
    [
        # A tree step, a row per node: the trees of each size, one request each.
        *(
            pytest.param(num_nodes, num_nodes, id=f"{num_nodes}_nodes")
            for num_nodes in (*ENUMERATED_NUM_NODES, *SAMPLED_NUM_NODES)
        ),
        # Fewer rows than nodes: a short step, verified and accepted as a chain.
        pytest.param(NUM_NODES, 5, id=f"{NUM_NODES}_nodes-5_rows"),
    ],
)
def test_accept_path_matches_reference(num_nodes, num_rows):
    """The accepted path and the emitted tokens of every request of one
    launch, for random node tokens and target tokens."""
    device = torch.device("cuda")
    if num_rows == num_nodes:
        trees = trees_of(num_nodes)
        # The structure as `TreeState.prepare_step` derives it, which
        # `test_tree_utils_tree.py` checks on the same trees.
        structure = prepared_tree(trees).structure
    else:
        trees = [chain(num_nodes)] * 256
        structure = chain_structure(len(trees), num_nodes, device)
    vocab = 3  # small, so that many drafts match
    generator = torch.Generator().manual_seed(num_rows)
    shape = (len(trees), num_rows)
    tokens = torch.randint(vocab, shape, generator=generator, dtype=torch.int32)
    target_tokens = torch.randint(vocab, shape, generator=generator)
    accepted_path = torch.zeros(len(trees), num_nodes, dtype=torch.int32, device=device)
    num_accepted_drafts = torch.zeros(len(trees), dtype=torch.int32, device=device)
    node_tokens = torch.zeros(len(trees), num_nodes, dtype=torch.int64, device=device)

    sampled, num_sampled = accept_path(
        target_tokens.flatten().to(device),
        tokens.flatten().to(device),
        num_rows * torch.arange(len(trees) + 1, dtype=torch.int32, device=device),
        structure,
        accepted_path,
        num_accepted_drafts,
        node_tokens,
    )

    tokens, target_tokens = tokens.tolist(), target_tokens.tolist()
    assert node_tokens[:, :num_rows].tolist() == tokens
    results = zip(
        sampled.tolist(),
        num_sampled.tolist(),
        accepted_path.tolist(),
        num_accepted_drafts.tolist(),
    )
    for i, (got_sampled, got_num, got_path, got_count) in enumerate(results):
        want_path, want_sampled = accept_path_reference(
            trees[i], tokens[i], target_tokens[i]
        )
        assert got_num == len(want_sampled)
        assert got_count == len(want_path) - 1
        assert got_sampled[:got_num] == want_sampled
        assert got_path[:got_num] == want_path


@requires_cuda
def test_accept_path_of_a_request_without_rows_reads_its_own_tables():
    """A request without a row accepts no draft, and its path stays the root's.

    With 5 nodes the kernel has 3 vector lanes that are no nodes. A program
    that took such a lane for an accepted node, which only that of a request
    without a row could, would read its path behind the request's own rows of
    `ancestor_at_depth`. Those are here the rows of a third tree, which is no
    request of the launch, overwritten with another node."""
    device = torch.device("cuda")
    num_nodes = 5
    trees = [random_tree(seed, num_nodes) for seed in range(3)]
    tree = prepared_tree(trees)
    tree.ancestor_at_depth[2] = num_nodes - 1
    generator = torch.Generator().manual_seed(0)
    tokens = torch.randint(3, (num_nodes,), generator=generator, dtype=torch.int32)
    target_tokens = torch.randint(3, (num_nodes,), generator=generator)
    accepted_path = torch.zeros(2, num_nodes, dtype=torch.int32, device=device)
    num_accepted_drafts = torch.zeros(2, dtype=torch.int32, device=device)
    node_tokens = torch.zeros(2, num_nodes, dtype=torch.int64, device=device)

    # Request 0 has the rows of a tree step, request 1 none.
    sampled, num_sampled = accept_path(
        target_tokens.to(device),
        tokens.to(device),
        torch.tensor([0, num_nodes, num_nodes], dtype=torch.int32, device=device),
        tree.structure,
        accepted_path,
        num_accepted_drafts,
        node_tokens,
    )

    want_path, want_sampled = accept_path_reference(
        trees[0], tokens.tolist(), target_tokens.tolist()
    )
    assert num_sampled[0].item() == len(want_sampled)
    assert sampled[0, : len(want_sampled)].tolist() == want_sampled
    assert accepted_path[0, : len(want_path)].tolist() == want_path
    assert num_accepted_drafts.tolist() == [len(want_path) - 1, 0]
    assert accepted_path[1].tolist() == list(range(num_nodes))


@requires_cuda
@pytest.mark.parametrize(
    ("num_rows", "sampling_params", "use_fp64_gumbel"),
    [
        pytest.param(NUM_NODES, SamplingParams(seed=20), False, id="temperature_1"),
        pytest.param(NUM_NODES, SamplingParams(top_p=0.5, seed=20), False, id="top_p"),
        pytest.param(NUM_NODES, SamplingParams(top_k=20, seed=20), False, id="top_k"),
        pytest.param(
            NUM_NODES,
            SamplingParams(temperature=0.7, top_p=0.9, top_k=20, seed=20),
            True,
            id="all_fp64_noise",
        ),
        pytest.param(
            4, SamplingParams(temperature=0.7, seed=20), False, id="short_step"
        ),
    ],
)
def test_acceptor_emits_the_tokens_of_the_stock_sampler(
    num_rows, sampling_params, use_fp64_gumbel
):
    """Lossless: every emitted token is the token that `Sampler.sample` samples
    from the same logits at the position of that token, whatever the drafts.
    A tree step accepts a path of its tree, a short step a path of its rows as
    a chain.

    Token identity for the stock sampler's own seeds and positions implies
    its distribution, which has its own tests."""
    device = torch.device("cuda")
    acceptor, tree = make_acceptor(sampling_params, use_fp64_gumbel)
    sampler = acceptor.sampler
    is_tree_step = num_rows == NUM_NODES
    verified = TREE if is_tree_step else CHAIN
    context_len = 500
    torch.manual_seed(0)
    logits = torch.randn(num_rows, VOCAB, device=device)

    # Plain sampling of every row, at the position that the row's token has
    # on its own root path. The parameters tested here do not read the tokens.
    # The depths are not read from the tree state, which the acceptor reads.
    depth = [len(root_path(verified, node)) - 1 for node in range(num_rows)]
    batch = make_input_batch([0] * num_rows, context_len, device)

    def stock_sampled_tokens(pos):
        sampled, _ = sampler.sample(
            logits.clone(),
            batch.expanded_idx_mapping,
            batch.idx_mapping,
            batch.idx_mapping_np,
            pos,
            batch.input_ids,
            batch.expanded_local_pos,
            batch.seq_lens_cpu_upper_bound.numpy(),
        )
        return sampled.tolist()

    sample_positions = context_len + torch.tensor(depth, device=device)
    target_tokens = stock_sampled_tokens(sample_positions)
    # The comparison below can fail: other positions give other tokens.
    assert stock_sampled_tokens(sample_positions + 1) != target_tokens
    # Every draft is the target token of its parent's row, except node 4.
    tokens = [0] + [target_tokens[verified[node]] for node in range(1, num_rows)]
    if is_tree_step:
        tokens[4] = (tokens[4] + 1) % VOCAB
    input_batch = make_input_batch(tokens, context_len, device)
    # The drafter's tree and its tables, which a short step must not read.
    prepare_step(tree, [TREE])
    tree.active = is_tree_step
    accepts = []
    tree.on_accept = lambda *args: accepts.append(args)

    output = acceptor(logits, input_batch)

    want_path, _ = accept_path_reference(verified, tokens, target_tokens)
    want_sampled = [target_tokens[node] for node in want_path]
    num_sampled = len(want_sampled)
    assert output.sampled_token_ids[0, :num_sampled].tolist() == want_sampled
    assert output.num_sampled.tolist() == [num_sampled]
    assert output.num_rejected.tolist() == [num_rows - num_sampled]
    assert tree.accepted_path[0, :num_sampled].tolist() == want_path
    assert tree.num_accepted_drafts.tolist() == [num_sampled - 1]
    # Only a tree step is committed and reported to the speculator.
    assert tree.commit_pending == is_tree_step
    assert len(accepts) == is_tree_step
    if is_tree_step:
        accepted_logits, node_tokens, accepted_sampled = accepts[0]
        assert accepted_logits is logits
        assert node_tokens.tolist() == [tokens]
        assert accepted_sampled is output.sampled_token_ids


@pytest.mark.parametrize(
    ("num_rows", "batch", "layers_with_metadata", "prepared"),
    [
        # The batches the runner sends to the uniform 8-row decode graph.
        pytest.param(NUM_NODES, {}, LAYERS, TREE, id="decode"),
        # The tree kernels also verify these two: they must not run in the
        # tree that the step before left behind.
        pytest.param(
            NUM_NODES, {"has_prefill": True}, LAYERS, CHAIN, id="padded_prompt_tail"
        ),
        # Graph capture and other dummy batches.
        pytest.param(NUM_NODES, {"num_draft_tokens": 0}, LAYERS, CHAIN, id="no_drafts"),
        # An 8-token prompt chunk has the shape of a decode step, and the
        # attention metadata builder counts it as one.
        pytest.param(
            NUM_NODES,
            {"has_prefill": True, "decode_graph_eligible": False},
            LAYERS,
            None,
            id="prompt_chunk",
        ),
        pytest.param(5, {}, LAYERS, None, id="short_step"),
        # Memory profiling builds no metadata for the Mamba layers.
        pytest.param(NUM_NODES, {}, ("attn",), None, id="memory_profiling"),
    ],
)
def test_tree_step_is_the_uniform_decode_of_one_request(
    monkeypatch, num_rows, batch, layers_with_metadata, prepared
):
    """`active` is the one flag the tree layers and the acceptor read. A
    replay of the decode graph runs the tree kernels whatever the flag says,
    so it is set with the runner's rule for that graph, and a tree step
    without a draft tree is verified as the chain. `prepared` is the tree
    handed to `TreeState.prepare_step`, None on a step that is no tree step."""
    model_state = make_model_state()
    tree = model_state.tree
    tree.parent.copy_(torch.tensor([TREE]))
    tree.commit_pending = True
    # Per call of `TreeState.prepare_step`: the tree and the argument.
    prepared_calls = []
    monkeypatch.setattr(
        TreeState,
        "prepare_step",
        lambda self, seq_lens: prepared_calls.append((self.parent.tolist(), seq_lens)),
    )
    input_batch = make_input_batch([0] * num_rows, 500, torch.device("cpu"), **batch)

    # The slot mappings of the step, as for a cache group per layer.
    slot_mappings = torch.zeros((len(LAYERS), num_rows), dtype=torch.int64)
    model_state.record_tree_step(
        input_batch, dict.fromkeys(layers_with_metadata), slot_mappings
    )

    assert tree.active == (prepared is not None)
    # A commit that an earlier step left pending is never carried over.
    assert not tree.commit_pending
    assert prepared_calls == (
        [([list(prepared)], input_batch.seq_lens)] if prepared else []
    )


def test_hooks_record_the_step_and_commit_it_before_the_base(monkeypatch):
    """The hooks of the mixin that call the model state behind it.
    `prepare_attn` returns the metadata that the base built and records the
    tree step. `postprocess_state` then runs the commits of a pending step
    before the base, with that metadata and with the slot mappings that
    `prepare_attn` was given: the commit reads the slots at the address of
    that tensor."""
    base_metadata = dict.fromkeys(LAYERS)
    # The commits and the base's `postprocess_state`, in the order they run.
    events = []

    class BaseState(DefaultModelState):
        """The model state that the mixin is placed before, as far as the
        two hooks in which the mixin calls it."""

        def prepare_attn(self, *args, **kwargs):
            return base_metadata

        def postprocess_state(self, *args, **kwargs):
            events.append(("postprocess_state",))

    class ModelState(TreeVerifyMixin, BaseState):
        """The bases in the order of those of the model state of Nemotron-H."""

    model_state = make_model_state(ModelState)
    tree = model_state.tree
    # The tables of the tree and the moves of the commits are kernels.
    monkeypatch.setattr(TreeState, "prepare_step", lambda self, seq_lens: None)
    for commit_cls in (KeyValueCommit, MambaCommit):
        monkeypatch.setattr(
            commit_cls,
            "commit",
            lambda self, *step: events.append((type(self).__name__, *step)),
        )
    input_batch = make_input_batch([0] * NUM_NODES, 500, torch.device("cpu"))
    slot_mappings = torch.zeros((len(LAYERS), NUM_NODES), dtype=torch.int64)

    attn_metadata = model_state.prepare_attn(
        input_batch, CUDAGraphMode.FULL, (), slot_mappings, [], SimpleNamespace()
    )

    assert attn_metadata is base_metadata
    assert tree.active
    # Nothing is committed before the acceptor accepted a path.
    assert not events

    # What the acceptor does when it accepted a path of the tree.
    tree.commit_pending = True
    model_state.postprocess_state(
        input_batch.idx_mapping, torch.ones(1, dtype=torch.int32)
    )

    assert not tree.commit_pending
    # The key/value rows, then the Mamba2 states, then the base.
    assert [name for name, *_ in events] == [
        "KeyValueCommit",
        "MambaCommit",
        "postprocess_state",
    ]
    for _, *step in events[:2]:
        assert step[0] is base_metadata
        assert step[1] is slot_mappings
