# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`LiteTreeSpeculator` on the tree verification of the runner: the server
shapes it refuses at start-up, the parents table that the runner verifies
along, when the tables of the tree head are rebuilt, the commit of the
accepted path that the runner asks it for (`commit_spec_tree`), what a
verified tree feeds the head, and the positions and hidden rows that the
drafter gets after one. The drafter is neither loaded nor run: the hooks that
LiteTree extends are recorded where it inherits them, at the LiLiCorr
speculator. The tree head is tested in `test_litetree_head.py`, the model
state that verifies the tree in `test_tree_utils_verify_state.py`."""

from dataclasses import fields, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.models.nemotron_h.utils import CHAIN, root_path
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.sample.logits_processor.loader import LOGITSPROCS_GROUP
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.lilicorr.speculator import LiLiCorrSpeculator
from vllm.v1.worker.gpu.spec_decode.litetree import speculator as litetree_speculator
from vllm.v1.worker.gpu.spec_decode.litetree.speculator import (
    LiteTreeSpeculator,
    check_requirements,
)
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
# Rows of a batch behind the verify rows, and the position of the first.
NUM_ROWS_BEHIND = 4
POSITION_BEHIND = 900
# What the tree sampler leaves for a request that accepts the path 0-2-3 of
# `TREE`: the verify rows of the path, then the identity.
ACCEPTED_ROWS = [0, 2, 3, 3, 4, 5, 6, 7]
# The hidden rows of a step by their indices: as the step of the target left
# them, and once the rows of that path are in front.
STORED_ROWS = list(range(MAX_NUM_TOKENS))
GATHERED_ROWS = [*ACCEPTED_ROWS, *range(NUM_NODES, MAX_NUM_TOKENS)]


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
    `TreeVerifyMixin` with its tree state, no parents table yet and no tree
    step in flight, without its constructor, which binds the layers of a
    model."""
    model_state = object.__new__(TreeVerifyMixin)
    model_state.tree = TreeState(1, torch.device("cpu"), NUM_NODES)
    model_state._tree_parents = None
    model_state._tree_batch = None
    model_state._tree_commits = []
    model_state._tree_attn_metadata = {}
    model_state._tree_slot_mappings = None
    return model_state


def bind_model_state(speculator):
    """Give the speculator a model state, as `set_attn` and its base do, and
    a tree head. The commit of the model state moves rows of the caches of
    the target and the update of the head is a kernel: both are recorded.
    Returns the model state, the calls of its commit, each as its arguments
    and the path and the number of accepted drafts that the tree state held,
    and the calls of the head's update."""
    model_state = speculator.model_state = make_model_state()
    tree = speculator.tree = model_state.tree
    commits, head_calls = [], []

    def commit(*step):
        commits.append(
            (step, tree.accepted_path.tolist(), tree.num_accepted_drafts.tolist())
        )

    model_state._tree_commits = [(SimpleNamespace(commit=commit), ["layer"])]
    speculator.head = SimpleNamespace(update=lambda *args: head_calls.append(args))
    return model_state, commits, head_calls


def make_input_batch(num_rows: int = NUM_NODES) -> InputBatch:
    """The batch of a tree step as the runner hands it to the speculator
    after the step: the rows of the pending token and its drafts, each at the
    position of its depth in `TREE`. Rows behind them, if the batch has any,
    are at the positions from `POSITION_BEHIND` on."""
    input_buffers = InputBuffers(1, MAX_NUM_TOKENS, torch.device("cpu"))
    input_batch = InputBatch.make_dummy(1, num_rows, input_buffers)
    depth = [len(root_path(TREE, node)) - 1 for node in range(NUM_NODES)]
    behind = POSITION_BEHIND + torch.arange(num_rows - NUM_NODES)
    return replace(
        input_batch,
        positions=torch.cat([CONTEXT_LEN + torch.tensor(depth), behind]),
        num_draft_tokens=NUM_NODES - 1,
    )


def make_server_config():
    """A server of the shape that LiteTree starts in, as the fields that
    `check_requirements` reads, and the draft model that its error names."""
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        compilation_config=SimpleNamespace(
            splitting_ops=None, splitting_ops_contain_attention=lambda: False
        ),
        model_config=SimpleNamespace(
            logits_processors=None, return_sampling_mask=False
        ),
        aux_output_config=SimpleNamespace(enabled=False),
        kv_transfer_config=None,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(model="org/drafter")
        ),
    )


@pytest.fixture
def no_plugins(monkeypatch):
    """No logits processor plugin is installed, whatever the machine has."""
    monkeypatch.setattr(litetree_speculator, "entry_points", lambda group: [])


def test_check_requirements_accepts_the_server_shape_of_tree_steps(no_plugins):
    """The shape that tree steps are validated in passes the check, with the
    default splitting ops and with a list of them that holds the attention
    ops."""
    check_requirements(make_server_config())

    config = make_server_config()
    config.compilation_config.splitting_ops = ["attention_op"]
    config.compilation_config.splitting_ops_contain_attention = lambda: True
    check_requirements(config)


PARALLEL_SIZES = "tensor, pipeline, data and context parallel sizes of 1"


@pytest.mark.parametrize(
    ("field", "value", "requirement"),
    [
        pytest.param(
            "scheduler_config.max_num_seqs", 2, "--max-num-seqs 1", id="max_num_seqs"
        ),
        # Splitting ops without the attention ops.
        pytest.param(
            "compilation_config.splitting_ops",
            ["other_op"],
            "the attention ops among compilation_config.splitting_ops",
            id="splitting_ops",
        ),
        pytest.param(
            "model_config.logits_processors",
            ["package.Processor"],
            "no custom logits processors (--logits-processors, installed plugins)",
            id="logits_processors",
        ),
        pytest.param(
            "model_config.return_sampling_mask",
            True,
            "no sampling-mask output (return_sampling_mask)",
            id="return_sampling_mask",
        ),
        # Routed experts or hidden states.
        pytest.param(
            "aux_output_config.enabled",
            True,
            "no auxiliary outputs "
            "(--enable-return-routed-experts, --aux-output-config)",
            id="aux_outputs",
        ),
        pytest.param(
            "kv_transfer_config",
            SimpleNamespace(),
            "no KV connector (kv_transfer_config)",
            id="kv_transfer_config",
        ),
        *(
            pytest.param(f"parallel_config.{name}_size", 2, PARALLEL_SIZES, id=name)
            for name in (
                "tensor_parallel",
                "pipeline_parallel",
                "data_parallel",
                "decode_context_parallel",
                "prefill_context_parallel",
            )
        ),
    ],
)
def test_check_requirements_names_the_unmet_requirement(
    no_plugins, field, value, requirement
):
    """A server that differs in one field from the shape that LiteTree starts
    in is refused: the error names the requirement that the field breaks, and
    no other, and the draft model that turned LiteTree on."""
    config = make_server_config()
    *owners, name = field.split(".")
    owner = config
    for part in owners:
        owner = getattr(owner, part)
    setattr(owner, name, value)

    with pytest.raises(ValueError) as error:
        check_requirements(config)

    message = str(error.value)
    assert message.startswith(f"LiteTree requires {requirement}. The draft model ")
    assert "'org/drafter'" in message


def test_check_requirements_names_every_unmet_requirement(no_plugins):
    """Requirements that are not met are named together, in the order of the
    check."""
    config = make_server_config()
    config.scheduler_config.max_num_seqs = 4
    config.kv_transfer_config = SimpleNamespace()

    with pytest.raises(ValueError) as error:
        check_requirements(config)

    assert str(error.value).startswith(
        "LiteTree requires --max-num-seqs 1; no KV connector (kv_transfer_config). "
    )


def test_check_requirements_refuses_an_installed_logits_processor(monkeypatch):
    """A logits processor plugin that is installed on the machine is a custom
    logits processor, also when the server is started without one: the check
    asks for the entry points of the group of vLLM's logits processors."""
    groups = []

    def installed_plugins(group):
        groups.append(group)
        return [SimpleNamespace(name="plugin")]

    monkeypatch.setattr(litetree_speculator, "entry_points", installed_plugins)

    with pytest.raises(ValueError) as error:
        check_requirements(make_server_config())

    assert groups == [LOGITSPROCS_GROUP]
    assert str(error.value).startswith(
        "LiteTree requires no custom logits processors "
        "(--logits-processors, installed plugins). "
    )


def test_constructor_checks_the_server_before_it_builds_anything(
    monkeypatch, no_plugins
):
    """The speculator checks the shape of the server first: a server outside
    it stops before the constructors of the drafter run, which allocate its
    buffers, and so before any weights load."""
    built = []
    monkeypatch.setattr(
        DFlashSpeculator, "__init__", lambda self, *args: built.append(args)
    )
    config = make_server_config()
    config.scheduler_config.max_num_seqs = 2

    with pytest.raises(ValueError, match="LiteTree requires --max-num-seqs 1"):
        LiteTreeSpeculator(config, torch.device("cpu"), SimpleNamespace())

    assert built == []


def test_parents_table_starts_as_the_chain_and_is_written_through_one_row(speculator):
    """With a `spec_tree_parents` table the runner verifies trees: it takes
    the table once and verifies the drafts of every step along its rows, so
    the constructor allocates it: int32, a row per request-state slot and a
    column per verify row, the chain until a tree is proposed. `_parent`,
    into which the tree head writes the parents of a proposed tree, is the
    row of the one request and no copy of it."""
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


def test_commit_spec_tree_hands_every_step_to_the_commit_of_the_model_state(
    monkeypatch, speculator
):
    """The runner calls `commit_spec_tree` behind its sampler on every step
    of a server that drafts trees, whether the step verified a tree or not,
    and the hook of the base speculator raises. LiteTree's hook hands each
    call to the commit of the target's model state
    (`TreeVerifyMixin.commit_tree_step`), once, with the runner's count of
    sampled tokens: that model state recorded the step and knows whether it
    verified a tree."""
    committed = []
    monkeypatch.setattr(
        TreeVerifyMixin,
        "commit_tree_step",
        lambda self, num_sampled: committed.append((self, num_sampled)),
    )
    # What the `set_attn` of the base speculator keeps.
    model_state = speculator.model_state = make_model_state()
    input_batch = make_input_batch()
    # A verified tree, a step that samples one token, a prompt chunk.
    steps = [torch.tensor([count], dtype=torch.int32) for count in (3, 1, 0)]

    for num_sampled in steps:
        assert speculator.commit_spec_tree(input_batch, num_sampled) is None

    assert len(committed) == len(steps)
    for (state, handed), num_sampled in zip(committed, steps):
        assert state is model_state
        assert handed is num_sampled


def test_commit_spec_tree_commits_a_verified_tree_once_and_leaves_it_for_the_head(
    monkeypatch, speculator
):
    """A tree step from the runner's sampler to the head, through the commit
    of the model state itself. The model state holds the batch of the tree
    step, its attention metadata, its slot mappings and its logits, and the
    tree sampler left the accepted path 0-2-3 in the batch.
    `commit_spec_tree` commits the path once, with the metadata and the slot
    mappings of the step, when the tree state holds the path and the number
    of accepted drafts. `prepare_propose`, which the runner calls after it
    post-processed the step, feeds the head what the commit left: the logits
    that were sampled from, the node tokens, the path and the number of
    accepted drafts. On the next call, without a new tree step, nothing is
    committed and the head is fed nothing."""
    base_calls = record_base(monkeypatch, "prepare_propose")
    model_state, commits, head_calls = bind_model_state(speculator)
    tree = model_state.tree
    tokens = [7, 11, 13, 17, 19, 23, 29, 31]
    input_batch = replace(
        make_input_batch(),
        input_ids=torch.tensor(tokens, dtype=torch.int32),
        logits_indices=torch.arange(NUM_NODES),
    )
    # What the hooks of the model state leave of a tree step.
    metadata = {"layer": object()}
    slot_mappings = torch.zeros((1, NUM_NODES), dtype=torch.int64)
    logits = torch.randn(NUM_NODES, 16)
    model_state._tree_batch = input_batch
    model_state._tree_attn_metadata = metadata
    model_state._tree_slot_mappings = slot_mappings
    tree.logits = logits
    # What the tree sampler leaves.
    input_batch.spec_tree_path = torch.tensor([ACCEPTED_ROWS], dtype=torch.int32)
    num_sampled = torch.tensor([3], dtype=torch.int32)

    speculator.commit_spec_tree(input_batch, num_sampled)

    assert len(commits) == 1
    step, committed_path, num_committed_drafts = commits[0]
    assert len(step) == 2
    assert step[0] is metadata
    assert step[1] is slot_mappings
    assert committed_path == [ACCEPTED_ROWS]
    assert num_committed_drafts == [2]
    assert model_state._tree_batch is None
    assert tree.logits is logits

    # The token that the target sampled behind node 3, which the runner
    # notes when it post-processes the step.
    speculator.req_states.last_sampled_tokens.fill_(42)
    args = (input_batch, num_sampled, object(), object())
    speculator.prepare_propose(*args)

    assert len(base_calls) == 1
    assert speculator._tree_verified
    assert len(head_calls) == 1
    head_logits, node_tokens, accepted_path, num_accepted_drafts, bonus = head_calls[0]
    assert head_logits is logits
    assert node_tokens.tolist() == [tokens]
    assert accepted_path.tolist() == ACCEPTED_ROWS
    assert num_accepted_drafts.tolist() == [2]
    assert bonus.tolist() == [42]
    assert speculator._accepted_rows.tolist() == ACCEPTED_ROWS

    # The batch still carries the path, and the step was committed.
    speculator.commit_spec_tree(input_batch, num_sampled)
    speculator.prepare_propose(*args)

    assert len(commits) == 1
    assert len(head_calls) == 1
    assert not speculator._tree_verified


@pytest.mark.parametrize(
    ("tree_step", "path"),
    [
        # A tree step on which the plain sampler ran, which leaves no path.
        pytest.param(True, None, id="no_path"),
        # A step with drafts that is no tree step: the tree sampler leaves a
        # path of its rows as a chain.
        pytest.param(False, list(range(NUM_NODES)), id="no_tree_step"),
        # A step without drafts: no tree step and no path.
        pytest.param(False, None, id="no_drafts"),
    ],
)
def test_commit_spec_tree_commits_nothing_without_a_verified_tree(
    monkeypatch, speculator, tree_step, path
):
    """The runner calls the hook with whatever its sampler left. Unless the
    model state holds the batch of a tree step and the tree sampler left a
    path in it, nothing is committed, the tree state keeps no logits, and
    `prepare_propose` feeds the head nothing."""
    record_base(monkeypatch, "prepare_propose")
    model_state, commits, head_calls = bind_model_state(speculator)
    tree = model_state.tree
    input_batch = make_input_batch()
    if tree_step:
        # The model state keeps the batch and the logits of a tree step.
        model_state._tree_batch = input_batch
        tree.logits = torch.randn(NUM_NODES, 16)
    if path is not None:
        input_batch.spec_tree_path = torch.tensor([path], dtype=torch.int32)
    num_sampled = torch.ones(1, dtype=torch.int32)

    speculator.commit_spec_tree(input_batch, num_sampled)

    assert commits == []
    assert model_state._tree_batch is None
    assert tree.logits is None
    # As a tree state starts.
    assert tree.accepted_path.tolist() == [list(range(NUM_NODES))]
    assert tree.num_accepted_drafts.tolist() == [0]
    assert not tree.node_tokens.any()

    speculator.prepare_propose(input_batch, num_sampled, object(), object())

    assert head_calls == []
    assert not speculator._tree_verified
    assert speculator._accepted_rows.tolist() == list(range(NUM_NODES))


def test_commit_spec_tree_refuses_a_batch_other_than_the_recorded_one(speculator):
    """The model state reads the accepted path from the batch that it kept
    when it recorded the tree step, and the runner hands the hook that same
    batch. A call with another batch while a tree step is in flight, here a
    copy in which the tree sampler left the accepted path, is an error: the
    model state would find no path in the batch it kept and commit nothing,
    while the runner goes on with the accepted tokens. Nothing is committed
    and the step stays in flight."""
    model_state, commits, _ = bind_model_state(speculator)
    tree = model_state.tree
    input_batch = make_input_batch()
    # The model state keeps the batch and the logits of a tree step.
    model_state._tree_batch = input_batch
    logits = tree.logits = torch.randn(NUM_NODES, 16)
    other_batch = replace(
        input_batch, spec_tree_path=torch.tensor([ACCEPTED_ROWS], dtype=torch.int32)
    )
    num_sampled = torch.tensor([3], dtype=torch.int32)

    with pytest.raises(AssertionError):
        speculator.commit_spec_tree(other_batch, num_sampled)

    assert commits == []
    assert model_state._tree_batch is input_batch
    assert tree.logits is logits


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
    ("is_prefill", "num_computed", "dummy_run", "starts"),
    [
        # 4 computed and 5 scheduled tokens end the prompt of 9 tokens.
        pytest.param(True, 4, False, True, id="last_prompt_chunk"),
        # 3 and 5 tokens leave its last token to a later step.
        pytest.param(True, 3, False, False, id="earlier_prompt_chunk"),
        # The prompt was computed before the step.
        pytest.param(False, 9, False, False, id="decode_step"),
        # Graph capture and warm-up, on the batch of a last prompt chunk.
        pytest.param(True, 4, True, False, id="dummy_run"),
    ],
)
def test_propose_rebuilds_the_markov_tables_when_the_prompt_ends(
    monkeypatch, speculator, is_prefill, num_computed, dummy_run, starts
):
    """A request starts decoding with the draft of its last prompt chunk.
    In the step that ends the prompt, and in no other, `propose` rebuilds
    the Markov tables of the head before the drafter runs: from the tokens of
    the prompt and the first sampled token of the request, as int64."""
    base_calls = record_base(monkeypatch, "propose")
    started = []
    speculator.head = SimpleNamespace(
        start_request=lambda tokens: started.append((tokens, len(base_calls)))
    )
    prompt = [3, 1, 4, 1, 5, 9, 2, 6, 5]
    # The token buffer of the request is longer than its prompt.
    all_token_ids = torch.tensor([prompt + [8, 8, 8]], dtype=torch.int32)
    speculator.req_states.all_token_ids = SimpleNamespace(gpu=all_token_ids)
    # The token that the target sampled behind the prompt.
    speculator.req_states.last_sampled_tokens.fill_(42)
    input_buffers = InputBuffers(1, MAX_NUM_TOKENS, torch.device("cpu"))
    input_batch = replace(
        InputBatch.make_dummy(1, 5, input_buffers, is_prefill=is_prefill),
        prefill_len_np=np.array([len(prompt)], dtype=np.int32),
        num_computed_prefill_tokens_np=np.array([num_computed], dtype=np.int32),
    )
    args = tuple(object() for _ in range(10))

    speculator.propose(input_batch, *args, dummy_run=dummy_run)

    assert len(base_calls) == 1
    if starts:
        ((tokens, num_base_calls),) = started
        # The tables were rebuilt before the propose of the base.
        assert num_base_calls == 0
        assert tokens.dtype == torch.int64
        assert tokens.tolist() == [*prompt, 42]
    else:
        assert started == []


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
    whose verify rows are at the root's position + row, once. The rows of
    the batch behind the verify rows keep their positions. The batch of the
    runner, which it still reads after the propose, is not written. Any other
    step, and a dummy run, hands the base the runner's batch as it is. The
    other arguments and the result pass through."""
    draft_tokens = torch.zeros(1, NUM_NODES - 1, dtype=torch.int64)
    base_calls = record_base(monkeypatch, "propose", draft_tokens)
    speculator._tree_verified = tree_verified
    input_batch = make_input_batch(NUM_NODES + NUM_ROWS_BEHIND)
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
        chain = range(CONTEXT_LEN, CONTEXT_LEN + NUM_NODES)
        behind = range(POSITION_BEHIND, POSITION_BEHIND + NUM_ROWS_BEHIND)
        assert handed_batch.positions.tolist() == [*chain, *behind]
        for name, value in batch_fields.items():
            if name != "positions":
                assert getattr(handed_batch, name) is value
        assert not speculator._tree_verified
    else:
        assert handed_batch is input_batch
        assert speculator._tree_verified == tree_verified


def record_context_writes(monkeypatch, speculator):
    """Give the speculator the hidden rows of the drafter, each filled with
    the index of its row, and the verify rows of an accepted path as
    `prepare_propose` notes them. The context K/V write of the base, which
    runs the drafter, is replaced: returns its calls, each as its arguments
    and the order in which it finds the hidden rows."""
    row_ids = torch.arange(MAX_NUM_TOKENS, dtype=torch.float32)
    speculator.hidden_states = row_ids[:, None].repeat(1, 4)
    speculator._accepted_rows.copy_(torch.tensor(ACCEPTED_ROWS, dtype=torch.int32))
    writes = []

    def write(self, *args):
        writes.append((args, self.hidden_states[:, 0].tolist()))

    monkeypatch.setattr(LiLiCorrSpeculator, "_precompute_context_kv", write)
    return writes


def test_accepted_rows_are_gathered_once_before_the_context_write(
    monkeypatch, speculator
):
    """After a verified tree the hidden rows of the drafter's context are in
    node order. `prepare_context_anchor` brings the rows of the accepted path
    to the front, where the context K/V write expects the accepted rows, and
    makes the accepted rows the chain again: the write that follows finds the
    rows gathered and moves nothing more. Rows behind those of the tree stay
    where they are."""
    writes = record_context_writes(monkeypatch, speculator)

    speculator.prepare_context_anchor(1, torch.zeros(2, dtype=torch.int32), None)

    assert speculator.hidden_states[:, 0].tolist() == GATHERED_ROWS
    assert speculator._accepted_rows.tolist() == list(range(NUM_NODES))
    assert writes == []

    speculator._precompute_context_kv(0, NUM_NODES)

    assert writes == [((0, NUM_NODES, False), GATHERED_ROWS)]
    assert speculator.hidden_states[:, 0].tolist() == GATHERED_ROWS


def test_context_write_without_an_anchor_gathers_the_accepted_rows(
    monkeypatch, speculator
):
    """A propose without drafts writes the context K/V of its rows and calls
    no `prepare_context_anchor`: the write that starts at row 0 gathers the
    accepted rows itself, before the write of the base. A write of later rows
    moves nothing and leaves the accepted rows to that write."""
    writes = record_context_writes(monkeypatch, speculator)

    speculator._precompute_context_kv(NUM_NODES, MAX_NUM_TOKENS)

    assert writes == [((NUM_NODES, MAX_NUM_TOKENS, False), STORED_ROWS)]
    assert speculator._accepted_rows.tolist() == ACCEPTED_ROWS

    speculator._precompute_context_kv(0, NUM_NODES, True)

    assert writes[1:] == [((0, NUM_NODES, True), GATHERED_ROWS)]
    assert speculator._accepted_rows.tolist() == list(range(NUM_NODES))
