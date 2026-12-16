# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`LiteTreeSpeculator` on the tree hooks of the runner: the parents table
that the runner verifies along, what a verified tree feeds the tree head, and
the positions that the drafter gets after one. The drafter is neither loaded
nor run: the hooks that LiteTree extends are recorded where it inherits them,
at the LiLiCorr speculator. The tree head is tested in
`test_litetree_head.py`, the model state that verifies the tree in
`test_tree_utils_verify_state.py`."""

from dataclasses import fields, replace
from types import SimpleNamespace

import pytest
import torch

from tests.models.nemotron_h.utils import CHAIN, root_path
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.lilicorr.speculator import LiLiCorrSpeculator
from vllm.v1.worker.gpu.spec_decode.litetree import speculator as litetree_speculator
from vllm.v1.worker.gpu.spec_decode.litetree.speculator import LiteTreeSpeculator
from vllm.v1.worker.gpu.spec_decode.tree_utils.tree import TreeState
from vllm.v1.worker.gpu.spec_decode.tree_utils.verify_state import TreeVerifyMixin

# The tree of a LiteTree step: the root and 7 draft nodes.
NUM_NODES = len(CHAIN)
# Its deepest root path, 0-2-3-5-7, is not a prefix of the node order.
TREE = (-1, 0, 0, 2, 2, 3, 3, 5)
# The most tokens of a step of the server.
MAX_NUM_TOKENS = 32
# The committed context of the request before the step.
CONTEXT_LEN = 500


@pytest.fixture
def speculator(monkeypatch):
    """A `LiteTreeSpeculator` of one request on the host. Its own constructor
    and those of LiLiCorr and DFlash2 run; that of `DFlashSpeculator`, which
    reads the server configuration and allocates the drafter's buffers, is
    replaced by the fields that the three read. The check of the server's
    shape is skipped."""
    hf_config = SimpleNamespace(
        hidden_size=4, dflash_config={"lilicorr_candidate_topk": 4}
    )

    def init_base(self, vllm_config, device):
        self.draft_model_config = SimpleNamespace(hf_config=hf_config)
        self.device = device
        self.dtype = torch.float32
        self.max_num_reqs = 1
        self.max_num_tokens = MAX_NUM_TOKENS
        self.num_speculative_steps = NUM_NODES - 1

    monkeypatch.setattr(DFlashSpeculator, "__init__", init_base)
    monkeypatch.setattr(litetree_speculator, "check_requirements", lambda config: None)
    req_states = SimpleNamespace(
        last_sampled_tokens=torch.zeros(1, 1, dtype=torch.int64)
    )
    return LiteTreeSpeculator(None, torch.device("cpu"), req_states)


def record_base(monkeypatch, name, result=None):
    """Replace the hook `name` that `LiteTreeSpeculator` calls through
    `super()`, which loads or runs the drafter. Returns its calls, each as
    its positional and its keyword arguments; a call returns `result`."""
    calls = []

    def hook(self, *args, **kwargs):
        calls.append((args, kwargs))
        return result

    monkeypatch.setattr(LiLiCorrSpeculator, name, hook)
    return calls


def make_model_state():
    """The model state of the target as the speculator reads it: a
    `TreeVerifyMixin` with its tree state and no parents table yet, without
    its constructor, which binds the layers of a model."""
    model_state = object.__new__(TreeVerifyMixin)
    model_state.tree = TreeState(1, torch.device("cpu"), NUM_NODES)
    model_state._tree_parents = None
    return model_state


def make_input_batch() -> InputBatch:
    """The batch of a tree step as the runner hands it to the speculator
    after the step: the rows of the pending token and its drafts, each at the
    position of its depth in `TREE`."""
    input_buffers = InputBuffers(1, MAX_NUM_TOKENS, torch.device("cpu"))
    input_batch = InputBatch.make_dummy(1, NUM_NODES, input_buffers)
    depth = [len(root_path(TREE, node)) - 1 for node in range(NUM_NODES)]
    return replace(
        input_batch,
        positions=CONTEXT_LEN + torch.tensor(depth),
        num_draft_tokens=NUM_NODES - 1,
    )


def test_parents_table_starts_as_the_chain_and_is_written_through_one_row(speculator):
    """`spec_tree_parents` is what turns the tree hooks of the runner on. The
    runner takes the table once and verifies the drafts of every step along
    its rows, so the constructor allocates it: int32, a row per request-state
    slot and a column per verify row, the chain until a tree is proposed.
    `_parent`, into which the tree head writes the parents of a proposed
    tree, is the row of the one request and no copy of it."""
    parents = speculator.spec_tree_parents

    assert parents.dtype == torch.int32
    assert parents.tolist() == [list(CHAIN)]
    speculator._parent.copy_(torch.tensor(TREE, dtype=torch.int32))
    assert parents.tolist() == [list(TREE)]
    # The chain drafter that LiteTree extends has no table.
    assert LiLiCorrSpeculator.spec_tree_parents is None


def test_set_attn_takes_the_tree_state_and_hands_over_the_parents_table(
    monkeypatch, speculator
):
    """`set_attn` runs after the runner took the parents table, so the table
    stays the same tensor. The speculator binds the tree state of the model
    state, where a verified tree is left for the head, and hands the table to
    the model state, which makes it the chain before a step with drafts that
    is no tree step. The hook of the base runs with the arguments of the
    runner."""
    base_calls = record_base(monkeypatch, "set_attn")
    parents, parent_row = speculator.spec_tree_parents, speculator._parent
    model_state = make_model_state()
    args = (model_state, *(object() for _ in range(5)))

    speculator.set_attn(*args)

    assert base_calls == [(args, {})]
    assert speculator.tree is model_state.tree
    assert speculator.spec_tree_parents is parents
    assert speculator._parent is parent_row
    assert model_state._tree_parents is parents


def test_set_attn_refuses_a_model_state_that_verifies_no_trees(monkeypatch, speculator):
    """The runner verifies along the parents table whatever the model state
    is, so a target whose model state is no `TreeVerifyMixin` is refused."""
    record_base(monkeypatch, "set_attn")
    args = (SimpleNamespace(), *(object() for _ in range(5)))

    with pytest.raises(ValueError, match="is no TreeVerifyMixin"):
        speculator.set_attn(*args)

    assert speculator.tree is None


def test_prepare_propose_feeds_the_head_once_per_verified_tree(monkeypatch, speculator):
    """After a tree step the model state leaves the logits of the nodes in
    the tree state. `prepare_propose` takes them and updates the Markov
    tables of the head once: with the tensor that was sampled from, the node
    tokens, the accepted path, the number of accepted drafts and, as the
    bonus token, the last sampled token of the request. The rows of the
    accepted path are noted for the drafter's context. A step that verified
    no tree leaves no logits and feeds nothing. The hook of the base runs
    with the arguments of the runner."""
    base_calls = record_base(monkeypatch, "prepare_propose")
    tree = speculator.tree = make_model_state().tree
    head_calls = []
    speculator.head = SimpleNamespace(update=lambda *args: head_calls.append(args))
    # What the model state leaves when the request accepted the path 0-2-3.
    logits = torch.randn(NUM_NODES, 16)
    path = [0, 2, 3, 3, 4, 5, 6, 7]
    tokens = [7, 11, 13, 17, 19, 23, 29, 31]
    tree.logits = logits
    tree.accepted_path.copy_(torch.tensor([path]))
    tree.num_accepted_drafts.fill_(2)
    tree.node_tokens.copy_(torch.tensor([tokens]))
    # The token that the target sampled behind node 3.
    speculator.req_states.last_sampled_tokens.fill_(42)
    args = (make_input_batch(), object(), object(), object())

    speculator.prepare_propose(*args)

    assert base_calls == [(args, {})]
    assert tree.logits is None
    assert speculator._tree_verified
    assert len(head_calls) == 1
    head_logits, node_tokens, accepted_path, num_accepted_drafts, bonus = head_calls[0]
    assert head_logits is logits
    assert node_tokens.dtype == torch.int64
    assert node_tokens.tolist() == [tokens]
    assert accepted_path.dtype == torch.int32
    assert accepted_path.tolist() == path
    assert num_accepted_drafts.tolist() == [2]
    assert bonus.dtype == torch.int64
    assert bonus.tolist() == [42]
    assert speculator._accepted_rows.tolist() == path

    # The next step verifies no tree.
    speculator.prepare_propose(*args)

    assert base_calls == [(args, {})] * 2
    assert len(head_calls) == 1
    assert not speculator._tree_verified


@pytest.mark.parametrize(
    ("tree_verified", "dummy_run", "chain_positions"),
    [
        pytest.param(True, False, True, id="verified_tree"),
        pytest.param(False, False, False, id="other_step"),
        # Graph capture and warm-up between a verified tree and its propose.
        pytest.param(True, True, False, id="dummy_run"),
    ],
)
def test_propose_hands_the_drafter_chain_positions_after_a_verified_tree(
    monkeypatch, speculator, tree_verified, dummy_run, chain_positions
):
    """The runner moved the verify rows of a tree step to the positions of
    their depths. The drafter's context is the accepted path in chain order,
    so after a verified tree the propose of the base gets a copy of the batch
    whose verify rows are at the root's position + row, once. The batch of
    the runner, which it still reads after the propose, is not written. Any
    other step, and a dummy run, hands the base the runner's batch as it is.
    The other arguments and the result pass through."""
    draft_tokens = torch.zeros(1, NUM_NODES - 1, dtype=torch.int64)
    base_calls = record_base(monkeypatch, "propose", draft_tokens)
    speculator._tree_verified = tree_verified
    input_batch = make_input_batch()
    batch_fields = {
        field.name: getattr(input_batch, field.name) for field in fields(input_batch)
    }
    tree_positions = input_batch.positions.tolist()
    args = tuple(object() for _ in range(10))
    kwargs = {
        "dp_sync_state": object(),
        "dummy_run": dummy_run,
        "skip_attn_for_dummy_run": True,
        "mm_inputs": object(),
        "is_profile": True,
        "num_speculative_tokens": NUM_NODES - 1,
    }

    result = speculator.propose(input_batch, *args, **kwargs)

    assert result is draft_tokens
    assert len(base_calls) == 1
    (handed_batch, *handed_args), handed_kwargs = base_calls[0]
    assert handed_args == list(args)
    assert handed_kwargs == kwargs
    for name, value in batch_fields.items():
        assert getattr(input_batch, name) is value
    assert input_batch.positions.tolist() == tree_positions
    if chain_positions:
        assert handed_batch is not input_batch
        chain = list(range(CONTEXT_LEN, CONTEXT_LEN + NUM_NODES))
        assert handed_batch.positions.tolist() == chain
        for name, value in batch_fields.items():
            if name != "positions":
                assert getattr(handed_batch, name) is value
        assert not speculator._tree_verified
    else:
        assert handed_batch is input_batch
        assert speculator._tree_verified == tree_verified
